"""
Does the from-scratch model grow induction heads? Let's actually check.

This script runs the standard repeated-random-sequence test from the mechanistic
interpretability literature (Elhage et al., "A Mathematical Framework for
Transformer Circuits", and Olsson et al., "In-context Learning and Induction
Heads") against the model you trained in Part 1.

THE TEST
--------
Build a sequence of uniformly random tokens of length L, then concatenate it with
itself:  [t_0 ... t_{L-1}, t_0 ... t_{L-1}]  (total length 2L).

Because the tokens are uniformly random, there is no bigram or n-gram statistic
that can help predict the second half. The ONLY way to do better than chance
there is to notice "I have seen this exact prefix before" and copy what followed.
That is exactly what an induction head does, via a two-head circuit:

    1. A *previous-token head* in an early layer writes information about token
       t_{i-1} into the residual stream at position i.
    2. An *induction head* in a later layer forms a query at position i that
       matches keys written by step 1, so it attends from the second copy of a
       token back to the position immediately AFTER the first copy -- and its OV
       circuit copies that token's identity to the output.

METRICS COMPUTED
----------------
* induction_score[layer, head]
      Mean attention from query position i (in the second half) to key position
      i - L + 1. That offset is "one after the matching token in the first copy".
      Chance level is roughly 1/i, so anything above ~0.1 is a real signal and
      >0.3 is a strong induction head.

* prev_token_score[layer, head]
      Mean attention from position i to position i-1. Identifies the early-layer
      previous-token heads that induction heads depend on.

* in_context_learning_score
      mean loss on the first copy minus mean loss on the second copy. A model
      with no induction ability scores ~0 (both halves are equally unpredictable).
      A positive score means the model got better at predicting tokens purely
      because it had seen them earlier in the same context -- which is in-context
      learning, measured directly.

HONEST EXPECTATION
------------------
A 6-layer character-level model trained on ~1M characters of Shakespeare is far
smaller and trained on far less data than the models in the Olsson et al. paper.
Induction heads may be weak, partial, or distributed across several heads rather
than appearing as one or two crisp specialists. Report what you actually find.
The point of this script is to make the claim checkable, not to guarantee a
particular answer.

Usage:
    .venv\\Scripts\\python.exe part1_scratch_gpt\\induction_probe.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from part1_scratch_gpt.model import GPT, GPTConfig  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "part1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe for induction heads.")
    p.add_argument("--ckpt", type=str, default=str(RESULTS_DIR / "ckpt.pt"))
    p.add_argument("--seq-len", type=int, default=100, help="L; total length is 2L")
    p.add_argument("--batch-size", type=int, default=16, help="sequences to average over")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    p.add_argument(
        "--modes", type=str, nargs="*", default=["random", "natural"],
        choices=["random", "natural"],
        help="'random' = uniform random tokens (the textbook test). 'natural' = a "
             "real text window, repeated. See build_tokens() for why both are run.",
    )
    return p.parse_args()


def build_tokens(mode: str, config: GPTConfig, args: argparse.Namespace):
    """Construct a batch of sequences that consist of a length-L block repeated twice.

    TWO MODES, AND WHY BOTH ARE NEEDED
    ----------------------------------
    `random`  -- uniformly random token ids. This is the textbook test: no n-gram
                 statistic can predict the second copy, so beating chance there
                 requires genuine copy-from-context behaviour.

                 The catch for a small char-level model: uniformly random
                 characters are *wildly* off-distribution for something trained
                 only on Shakespeare. The model may produce garbage losses (well
                 above the uniform-random baseline of log(vocab_size)) simply
                 because the input looks like nothing it has ever seen. A null
                 result in this mode is therefore ambiguous -- it could mean "no
                 induction heads", or it could mean "the probe pushed the model so
                 far off-distribution that its normal machinery is not engaging".

    `natural` -- a real window of Shakespeare, repeated twice. This is
                 in-distribution, so the model behaves normally. n-gram statistics
                 now help on both copies, which is why the *attention-offset*
                 metric matters more than the loss metric here: attending from
                 position i to i-L+1 is a structural signature that bigram
                 statistics cannot produce.

    Running both distinguishes "the circuit is absent" from "the probe was
    off-distribution". If neither mode shows an induction offset, the conclusion
    is solid.
    """
    L = args.seq_len
    g = torch.Generator(device="cpu").manual_seed(args.seed)

    if mode == "random":
        first = torch.randint(
            0, config.vocab_size, (args.batch_size, L), generator=g, dtype=torch.long
        )
    else:
        from part1_scratch_gpt.data import prepare_data

        _, val_ids, _ = prepare_data()
        starts = torch.randint(
            0, len(val_ids) - L - 1, (args.batch_size,), generator=g
        )
        first = torch.stack([
            torch.from_numpy(val_ids[s : s + L].astype("int64")) for s in starts
        ])

    return torch.cat([first, first], dim=1).to(args.device)


def load_model(ckpt_path: Path, device: str) -> tuple[GPT, GPTConfig]:
    """Load the Part 1 checkpoint with the *explicit* attention path enabled, so
    the (B, nh, T, T) probability matrices are materialised and readable."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["dropout"] = 0.0  # deterministic evaluation
    cfg_dict["explicit_attention"] = True
    config = GPTConfig(**cfg_dict)

    model = GPT(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, config


@torch.no_grad()
def run_probe(
    model: GPT, config: GPTConfig, args: argparse.Namespace, mode: str = "random"
) -> dict:
    L = args.seq_len
    T = 2 * L
    if T > config.block_size:
        raise SystemExit(
            f"2*seq_len ({T}) exceeds model block_size ({config.block_size}). "
            f"Use --seq-len {config.block_size // 2} or lower."
        )

    tokens = build_tokens(mode, config, args)  # (B, 2L)

    n_layer, n_head = config.n_layer, config.n_head
    induction = np.zeros((n_layer, n_head))
    prev_token = np.zeros((n_layer, n_head))

    # Forward pass with store_attn so every block caches its attention matrix.
    logits_full, _ = model(tokens, targets=tokens, store_attn=True)

    for layer_idx, block in enumerate(model.transformer.h):
        attn = block.attn.last_attn_probs  # (B, nh, T, T)
        if attn is None:
            continue
        attn = attn.float().cpu().numpy()

        for h in range(n_head):
            A = attn[:, h]  # (B, T, T)

            # --- induction: query i in [L, 2L) attends to key i - L + 1 --------
            # We start at i = L (the first position of the second copy). For i = L
            # the target key is index 1, which is valid and causal.
            ind_vals = []
            for i in range(L, T):
                ind_vals.append(A[:, i, i - L + 1])
            induction[layer_idx, h] = float(np.mean(ind_vals))

            # --- previous-token: query i attends to key i-1 --------------------
            prev_vals = [A[:, i, i - 1] for i in range(1, T)]
            prev_token[layer_idx, h] = float(np.mean(prev_vals))

    # --- in-context learning score ----------------------------------------
    # Per-position next-token loss, so we can compare copy 1 against copy 2.
    logits, _ = model(tokens, targets=tokens)  # recompute without attn storage
    # Predict token t+1 from position t.
    shift_logits = logits[:, :-1, :]
    shift_targets = tokens[:, 1:]
    per_pos_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).view(tokens.size(0), -1)  # (B, 2L-1)
    per_pos = per_pos_loss.float().cpu().numpy()

    # Skip the very first few positions of each half where there is no context.
    warmup = 5
    first_copy_loss = float(np.mean(per_pos[:, warmup : L - 1]))
    second_copy_loss = float(np.mean(per_pos[:, L + warmup :]))
    icl_score = first_copy_loss - second_copy_loss

    uniform_loss = float(np.log(config.vocab_size))
    chance_attn = 1.0 / T

    return {
        "mode": mode,
        "chance_level_attention": chance_attn,
        "max_induction_score": float(induction.max()),
        "induction_over_chance": float(induction.max() / chance_attn),
        "max_prev_token_score": float(prev_token.max()),
        "seq_len_L": L,
        "total_len": T,
        "batch_size": args.batch_size,
        "vocab_size": config.vocab_size,
        "induction_score": induction.tolist(),
        "prev_token_score": prev_token.tolist(),
        "first_copy_loss": first_copy_loss,
        "second_copy_loss": second_copy_loss,
        "in_context_learning_score": icl_score,
        "uniform_random_baseline_loss": uniform_loss,
        "per_position_loss_mean": per_pos.mean(axis=0).tolist(),
    }


def report(res: dict, out_dir: Path) -> None:
    ind = np.array(res["induction_score"])
    prev = np.array(res["prev_token_score"])
    n_layer, n_head = ind.shape

    print("\n" + "=" * 72)
    print("INDUCTION HEAD PROBE")
    print("=" * 72)
    print(
        f"Random repeated sequences: L={res['seq_len_L']}, total length "
        f"{res['total_len']}, batch {res['batch_size']}, vocab {res['vocab_size']}"
    )
    print(
        f"\nChance-level attention to any single key is roughly "
        f"1/position ~ {1.0/res['total_len']:.4f}"
    )

    print("\n--- Induction score per (layer, head) ---")
    header = "        " + "".join(f"  head{h}" for h in range(n_head))
    print(header)
    for l in range(n_layer):
        row = "".join(f"  {ind[l, h]:5.3f}" for h in range(n_head))
        print(f"layer{l} {row}")

    print("\n--- Previous-token score per (layer, head) ---")
    print(header)
    for l in range(n_layer):
        row = "".join(f"  {prev[l, h]:5.3f}" for h in range(n_head))
        print(f"layer{l} {row}")

    # Top heads by each metric.
    flat_ind = [(ind[l, h], l, h) for l in range(n_layer) for h in range(n_head)]
    flat_ind.sort(reverse=True)
    flat_prev = [(prev[l, h], l, h) for l in range(n_layer) for h in range(n_head)]
    flat_prev.sort(reverse=True)

    print("\nTop 5 induction heads:")
    for score, l, h in flat_ind[:5]:
        print(f"  L{l}H{h}: {score:.4f}")
    print("Top 5 previous-token heads:")
    for score, l, h in flat_prev[:5]:
        print(f"  L{l}H{h}: {score:.4f}")

    print("\n--- In-context learning ---")
    print(f"  loss on 1st copy (unpredictable) : {res['first_copy_loss']:.4f}")
    print(f"  loss on 2nd copy (repeat)        : {res['second_copy_loss']:.4f}")
    print(f"  ICL score (1st - 2nd)            : {res['in_context_learning_score']:+.4f}")
    print(f"  uniform-random baseline loss     : {res['uniform_random_baseline_loss']:.4f}")

    # --- verdict ---------------------------------------------------------
    # The ATTENTION metric is the primary evidence, not the loss delta. A positive
    # ICL score with both losses far above the uniform baseline means the model is
    # simply off-distribution and flailing, not that it is copying from context.
    ratio = res["induction_over_chance"]
    off_distribution = res["first_copy_loss"] > res["uniform_random_baseline_loss"]

    if ratio > 20:
        verdict = "STRONG induction heads present"
    elif ratio > 5:
        verdict = "moderate induction behaviour"
    elif ratio > 2:
        verdict = "weak induction behaviour, above chance"
    else:
        verdict = "NO induction heads detected (attention at ~chance level)"

    print(f"\n  peak induction attention : {res['max_induction_score']:.4f}")
    print(f"  chance level             : {res['chance_level_attention']:.4f}")
    print(f"  ratio over chance        : {ratio:.2f}x")
    print(f"  VERDICT: {verdict}")

    if off_distribution:
        print(
            "\n  [!] Loss on the FIRST copy exceeds the uniform-random baseline "
            f"({res['first_copy_loss']:.2f} > {res['uniform_random_baseline_loss']:.2f}).\n"
            "      This input is far off-distribution for the model, so the ICL "
            "score is NOT\n      reliable evidence either way -- a model flailing on "
            "unfamiliar input can post a\n      positive score without doing any real "
            "copying. Trust the attention metric here,\n      and compare against the "
            "'natural' mode, which is in-distribution."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{res['mode']}" if res.get("mode") else ""
    (out_dir / f"induction_probe{suffix}.json").write_text(json.dumps(res, indent=2))

    _plot(ind, prev, res, out_dir, suffix)
    print(f"\nWrote {out_dir / f'induction_probe{suffix}.json'}")


def _plot(ind: np.ndarray, prev: np.ndarray, res: dict, out_dir: Path,
          suffix: str = "") -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping heatmaps)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    mode = res.get("mode", "")
    for ax, data, title in (
        (axes[0], ind, f"Induction score ({mode})"),
        (axes[1], prev, f"Previous-token score ({mode})"),
    ):
        im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_title(title)
        ax.set_xticks(range(data.shape[1]))
        ax.set_yticks(range(data.shape[0]))
        for l in range(data.shape[0]):
            for h in range(data.shape[1]):
                ax.text(
                    h, l, f"{data[l, h]:.2f}", ha="center", va="center",
                    color="w" if data[l, h] < data.max() * 0.6 else "k", fontsize=8,
                )
        fig.colorbar(im, ax=ax)

    # Per-position loss: the tell-tale drop at the repeat boundary.
    ax = axes[2]
    loss = res["per_position_loss_mean"]
    L = res["seq_len_L"]
    ax.plot(loss, lw=1.2)
    ax.axvline(L - 1, color="r", ls="--", label="repeat starts")
    ax.axhline(
        res["uniform_random_baseline_loss"], color="grey", ls=":", label="uniform baseline"
    )
    ax.set_xlabel("position")
    ax.set_ylabel("next-token loss")
    ax.set_title("Loss across the repeated sequence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / f"induction_probe{suffix}.png", dpi=140)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise SystemExit(
            f"Checkpoint not found at {ckpt}.\nTrain the model first:\n"
            f"  .venv\\Scripts\\python.exe part1_scratch_gpt\\train.py"
        )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    model, config = load_model(ckpt, args.device)
    for mode in args.modes:
        print("\n" + "#" * 72)
        print(f"# MODE: {mode}")
        print("#" * 72)
        res = run_probe(model, config, args, mode=mode)
        report(res, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
