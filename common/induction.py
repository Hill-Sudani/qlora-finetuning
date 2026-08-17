"""
Induction-head measurement for Hugging Face causal LMs.

This is the Part 1 <-> Part 2 bridge, and it turns a claim that is usually made
hand-wavily into a measurement.

THE QUESTION
------------
Induction heads are a *pretrained* capability. GPT-2 has them; they are a large
part of why it can do in-context learning at all. Fine-tuning changes the weights
that implement them. So:

    Does fine-tuning damage the pretrained induction circuits, and does the
    method (full vs LoRA vs QLoRA) change how much damage is done?

There is a specific reason to expect a difference. Full fine-tuning can move every
one of the 124M weights, including the exact W_Q/W_K entries that implement the
induction QK circuit. LoRA constrains the update to rank r per adapted matrix --
with r=8 on a 768x2304 matrix, the update lives in an 8-dimensional subspace out
of 768 possible directions. It is *structurally* harder for LoRA to overwrite a
pretrained circuit, because it simply does not have the degrees of freedom to do
so. That is a hypothesis this file tests rather than assumes.

QLoRA adds a second question: does 4-bit quantisation of the base weights damage
the circuits before training even starts? NF4 quantisation error is small but not
zero, and attention patterns depend on fine differences between logits.

THE METRIC
----------
Identical to `part1_scratch_gpt/induction_probe.py`: feed a random token sequence
repeated twice, and measure mean attention from query position i in the second
copy to key position i - L + 1 (the token following the match in the first copy).
See that file for the full explanation of why this isolates induction behaviour.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def induction_scores(
    model,
    seq_len: int = 96,
    batch_size: int = 4,
    vocab_size: int = 50257,
    device: str = "cuda",
    seed: int = 0,
    # GPT-2 BPE has many rare/unused ids; sampling from the common range keeps the
    # sequences closer to the token distribution the model was actually trained on.
    max_token_id: int = 10000,
) -> dict:
    """Compute per-head induction scores and the in-context learning score.

    Works on plain HF models, peft-wrapped models, and 4-bit quantised models.
    Returns a dict of numpy-free (JSON-serialisable) values.
    """
    model.eval()

    L = seq_len
    T = 2 * L

    g = torch.Generator().manual_seed(seed)
    hi = min(max_token_id, vocab_size)
    first = torch.randint(0, hi, (batch_size, L), generator=g, dtype=torch.long)
    tokens = torch.cat([first, first], dim=1).to(device)  # (B, 2L)

    # peft wraps the model; `output_attentions` is forwarded through to the base.
    # eager attention is required -- fused SDPA/flash kernels never materialise the
    # attention matrix, so they cannot return it.
    out = model(tokens, output_attentions=True)
    attns = out.attentions  # tuple of (B, n_head, T, T), one per layer

    if attns is None or attns[0] is None:
        raise RuntimeError(
            "Model returned no attentions. Load it with attn_implementation='eager'."
        )

    n_layer = len(attns)
    n_head = attns[0].shape[1]
    induction = np.zeros((n_layer, n_head))
    prev_token = np.zeros((n_layer, n_head))

    # Offsets into the second copy. Query i attends to key i - L + 1.
    q_idx = torch.arange(L, T, device=device)
    k_idx = q_idx - L + 1

    for li, A in enumerate(attns):
        A = A.float()  # (B, nh, T, T)
        # Advanced indexing: pick A[b, h, q_idx[j], k_idx[j]] for all j.
        ind = A[:, :, q_idx, k_idx]  # (B, nh, len(q_idx))
        induction[li] = ind.mean(dim=(0, 2)).cpu().numpy()

        prev_q = torch.arange(1, T, device=device)
        prev = A[:, :, prev_q, prev_q - 1]
        prev_token[li] = prev.mean(dim=(0, 2)).cpu().numpy()

        del A

    # --- in-context learning score ---------------------------------------
    logits = model(tokens).logits
    shift_logits = logits[:, :-1, :].float()
    shift_targets = tokens[:, 1:]
    per_pos = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).view(batch_size, -1).cpu().numpy()

    warmup = 5
    first_copy = float(np.mean(per_pos[:, warmup : L - 1]))
    second_copy = float(np.mean(per_pos[:, L + warmup :]))

    flat = [(induction[l, h], l, h) for l in range(n_layer) for h in range(n_head)]
    flat.sort(reverse=True)

    return {
        "n_layer": n_layer,
        "n_head": n_head,
        "seq_len_L": L,
        "induction_score": induction.tolist(),
        "prev_token_score": prev_token.tolist(),
        # Headline numbers: the strongest head, and the mean of the top 5. The mean
        # of ALL heads is a poor summary because most heads are not induction heads
        # and their near-zero scores swamp the signal.
        "max_induction_score": float(flat[0][0]),
        "max_induction_head": f"L{flat[0][1]}H{flat[0][2]}",
        "top5_mean_induction": float(np.mean([s for s, _, _ in flat[:5]])),
        "top5_heads": [f"L{l}H{h}" for _, l, h in flat[:5]],
        "mean_induction_score": float(induction.mean()),
        "first_copy_loss": first_copy,
        "second_copy_loss": second_copy,
        "in_context_learning_score": first_copy - second_copy,
    }


def summarise(res: dict) -> str:
    return (
        f"    strongest induction head : {res['max_induction_head']} "
        f"= {res['max_induction_score']:.4f}\n"
        f"    top-5 mean induction     : {res['top5_mean_induction']:.4f}\n"
        f"    top-5 heads              : {', '.join(res['top5_heads'])}\n"
        f"    in-context learning score: {res['in_context_learning_score']:+.4f} "
        f"(1st copy {res['first_copy_loss']:.3f} -> 2nd copy "
        f"{res['second_copy_loss']:.3f})"
    )
