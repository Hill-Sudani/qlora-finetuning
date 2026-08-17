"""
Train the from-scratch GPT on TinyShakespeare.

Run from the repo root:
    .venv\\Scripts\\python.exe part1_scratch_gpt\\train.py

Everything is checkpointed into results/part1/ : loss history as JSON, a loss
curve PNG, sample generations captured at several points during training, and
the final model weights.

DESIGN NOTES
------------
* bf16 autocast, not fp16. The RTX 3050 is Ampere (SM 8.6), which has native
  bfloat16. bf16 has the same exponent range as fp32, so it cannot overflow the
  way fp16 does -- which means no GradScaler and no loss-scaling bookkeeping.
  On pre-Ampere hardware you would need fp16 + GradScaler instead.
* Gradient accumulation is supported so you can decouple the *effective* batch
  size (what the optimiser sees) from the *micro* batch size (what has to fit in
  VRAM at once). This same trick is the main lever in Part 2.
* The LR schedule is linear warmup then cosine decay, which is what GPT-2/nanoGPT
  use. Warmup matters: Adam's second-moment estimate is garbage for the first few
  steps, so a full-size LR at step 0 can wreck the initialisation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.memory import VRAMTracker, device_info  # noqa: E402
from part1_scratch_gpt.data import CharTokenizer, get_batch, prepare_data  # noqa: E402
from part1_scratch_gpt.model import GPT, GPTConfig  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "part1"

# Prompt used for every sample generation, so that samples at different training
# stages are directly comparable.
SAMPLE_PROMPT = "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a small GPT from scratch.")
    # Model
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    # Optimisation
    p.add_argument("--batch-size", type=int, default=32, help="micro-batch size")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-iters", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Evaluation / logging
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument(
        "--sample-at",
        type=int,
        nargs="*",
        default=[0, 250, 500, 1000, 2000, 3500, 5000],
        help="iterations at which to save a text sample",
    )
    p.add_argument("--sample-tokens", type=int, default=400)
    # System
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    p.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the model. Often unavailable on Windows (needs triton); "
        "off by default.",
    )
    return p.parse_args()


def get_lr(it: int, args: argparse.Namespace) -> float:
    """Linear warmup, then cosine decay from lr to min_lr."""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / max(args.warmup_iters, 1)
    if it > args.max_iters:
        return args.min_lr
    ratio = (it - args.warmup_iters) / max(args.max_iters - args.warmup_iters, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    splits: dict[str, np.ndarray],
    args: argparse.Namespace,
    autocast_ctx,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Average loss over `eval_iters` random batches from each split.

    A single batch's loss is noisy enough to be misleading, which is why we
    average. model.eval() matters here: it disables dropout, so the reported
    numbers reflect the model's actual predictive distribution.
    """
    model.eval()
    out = {}
    for split, data in splits.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, args.device, rng)
            with autocast_ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def generate_sample(
    model: GPT, tokenizer: CharTokenizer, args: argparse.Namespace, autocast_ctx
) -> str:
    """Produce one deterministic-seeded text sample for qualitative comparison."""
    model.eval()
    # Re-seed right before sampling so that two checkpoints see the same random
    # draws; any difference in output is then attributable to the weights alone.
    torch.manual_seed(args.seed + 999)
    ctx = torch.tensor(
        [tokenizer.encode(SAMPLE_PROMPT)], dtype=torch.long, device=args.device
    )
    with autocast_ctx:
        out = model.generate(ctx, args.sample_tokens, temperature=0.8, top_k=200)
    model.train()
    return tokenizer.decode(out[0].tolist())


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # TF32 lets Ampere use tensor cores for fp32 matmuls at ~no accuracy cost for
    # training. Free speedup; there is no reason not to enable it.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.", file=sys.stderr)
        args.device = "cpu"

    info = device_info()
    print("=" * 72)
    print("PART 1: training a GPT from scratch on TinyShakespeare")
    print("=" * 72)
    for k, v in info.items():
        print(f"  {k}: {v}")

    # bf16 on Ampere+, otherwise fp32. No GradScaler needed for bf16.
    use_bf16 = args.device.startswith("cuda") and info.get("bf16_supported", False)
    if use_bf16:
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        print("  precision: bf16 autocast")
    else:
        autocast_ctx = torch.autocast(device_type="cpu", enabled=False)
        print("  precision: fp32")

    print("\nPreparing data...")
    train_ids, val_ids, tokenizer = prepare_data()
    splits = {"train": train_ids, "val": val_ids}
    tokenizer.save(out_dir / "tokenizer.json")

    config = GPTConfig(
        block_size=args.block_size,
        vocab_size=tokenizer.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=True,
        explicit_attention=False,  # fast path for training
    )
    model = GPT(config).to(args.device)
    n_params = model.num_parameters()
    print(f"\nModel: {n_params/1e6:.2f}M parameters (non-embedding)")
    print(
        f"  n_layer={config.n_layer} n_head={config.n_head} "
        f"n_embd={config.n_embd} block_size={config.block_size}"
    )
    tokens_per_step = args.batch_size * args.grad_accum * args.block_size
    print(f"  tokens per optimizer step: {tokens_per_step:,}")

    if args.compile:
        print("  compiling model (this can take a minute)...")
        try:
            model = torch.compile(model)
        except Exception as e:  # pragma: no cover - platform dependent
            print(f"  torch.compile failed ({e}); continuing uncompiled.")

    optimizer = model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.99))

    history: list[dict] = []
    samples: list[dict] = []
    sample_at = sorted(set(args.sample_at))
    t_start = time.time()

    print("\nTraining...")
    with VRAMTracker(enabled=args.device.startswith("cuda")) as tracker:
        for it in range(args.max_iters + 1):
            lr = get_lr(it, args)
            for g in optimizer.param_groups:
                g["lr"] = lr

            # --- periodic evaluation ---------------------------------------
            if it % args.eval_interval == 0 or it == args.max_iters:
                losses = estimate_loss(model, splits, args, autocast_ctx, rng)
                elapsed = time.time() - t_start
                print(
                    f"  iter {it:5d} | train {losses['train']:.4f} "
                    f"| val {losses['val']:.4f} | lr {lr:.2e} | {elapsed:6.1f}s"
                )
                history.append(
                    {
                        "iter": it,
                        "train_loss": losses["train"],
                        "val_loss": losses["val"],
                        "lr": lr,
                        "elapsed_s": elapsed,
                    }
                )

            # --- periodic sampling -----------------------------------------
            if it in sample_at:
                text = generate_sample(model, tokenizer, args, autocast_ctx)
                samples.append({"iter": it, "text": text})
                preview = text[:220].replace("\n", "\\n")
                print(f"    sample@{it}: {preview}...")

            if it == args.max_iters:
                break

            # --- one optimizer step (with gradient accumulation) -----------
            optimizer.zero_grad(set_to_none=True)
            for micro in range(args.grad_accum):
                x, y = get_batch(
                    splits["train"], args.batch_size, args.block_size, args.device, rng
                )
                with autocast_ctx:
                    _, loss = model(x, y)
                    # Scale so accumulated gradients equal the mean over the full
                    # effective batch, not the sum over micro-batches.
                    loss = loss / args.grad_accum
                loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            if it % args.log_interval == 0 and it > 0:
                print(
                    f"    step {it:5d} loss {loss.item()*args.grad_accum:.4f}",
                    end="\r",
                )

    total_time = time.time() - t_start
    print(f"\nTraining finished in {total_time/60:.1f} min")
    print(tracker.report.summary())

    # --- persist everything -------------------------------------------------
    raw_model = getattr(model, "_orig_mod", model)  # unwrap torch.compile
    torch.save(
        {
            "model_state_dict": raw_model.state_dict(),
            "config": config.__dict__,
            "vocab": tokenizer.chars,
            "args": vars(args),
        },
        out_dir / "ckpt.pt",
    )

    tokens_seen = args.max_iters * tokens_per_step
    result = {
        "device_info": info,
        "config": config.__dict__,
        "args": vars(args),
        "n_params_non_embedding": n_params,
        "n_params_total": raw_model.num_parameters(non_embedding=False),
        "total_train_time_s": total_time,
        "tokens_seen": tokens_seen,
        "tokens_per_second": tokens_seen / total_time if total_time > 0 else 0.0,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "memory": tracker.report.as_dict(),
        "history": history,
    }
    (out_dir / "train_results.json").write_text(json.dumps(result, indent=2))
    (out_dir / "samples.json").write_text(json.dumps(samples, indent=2))

    # Human-readable sample log -- the artefact you actually read to see progress.
    with (out_dir / "samples.md").open("w", encoding="utf-8") as f:
        f.write("# Sample generations during from-scratch training\n\n")
        f.write(
            "All samples use the same prompt (a single newline), the same sampling "
            "seed, temperature 0.8 and top-k 200. The only thing that differs "
            "between them is the number of training iterations, so differences are "
            "attributable to the weights alone.\n\n"
        )
        loss_by_iter = {h["iter"]: h for h in history}
        for s in samples:
            h = loss_by_iter.get(s["iter"])
            loss_note = (
                f" (val loss {h['val_loss']:.4f})" if h else ""
            )
            f.write(f"## Iteration {s['iter']}{loss_note}\n\n```\n{s['text']}\n```\n\n")

    _plot_curves(history, out_dir)

    print(f"\nWrote results to {out_dir}")
    return 0


def _plot_curves(history: list[dict], out_dir: Path) -> None:
    """Save the loss curve. Matplotlib is optional -- skip cleanly if absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless backend; no display needed
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping loss curve plot)")
        return

    iters = [h["iter"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iters, [h["train_loss"] for h in history], label="train", lw=2)
    ax.plot(iters, [h["val_loss"] for h in history], label="val", lw=2)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss (nats/char)")
    ax.set_title("From-scratch GPT on TinyShakespeare")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
