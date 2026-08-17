"""
Sample text from a trained Part 1 checkpoint.

Usage:
    .venv\\Scripts\\python.exe part1_scratch_gpt\\generate.py
    .venv\\Scripts\\python.exe part1_scratch_gpt\\generate.py --prompt "ROMEO:" --tokens 500
    .venv\\Scripts\\python.exe part1_scratch_gpt\\generate.py --temperature 0.5 --top-k 40

SAMPLING PARAMETERS, BRIEFLY
----------------------------
`temperature` divides the logits before the softmax.
    < 1.0  sharpens the distribution -> more repetitive, more "confident", and at
           very low values the model gets stuck in loops.
    = 1.0  samples from the model's true predictive distribution.
    > 1.0  flattens it -> more diverse, and past ~1.3 a small model starts
           producing non-words.

`top_k` truncates to the k most likely tokens before sampling, so the long tail of
implausible characters can never be drawn. This matters more than it sounds: the
tail holds thousands of tokens each with tiny probability, but collectively enough
mass that you will hit one eventually, and one bad character derails the rest of
the sample.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from part1_scratch_gpt.data import CharTokenizer  # noqa: E402
from part1_scratch_gpt.model import GPT, GPTConfig  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "part1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate from a trained GPT.")
    p.add_argument("--ckpt", type=str, default=str(RESULTS_DIR / "ckpt.pt"))
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(
            f"No checkpoint at {ckpt_path}.\nTrain one first:\n"
            f"  .venv\\Scripts\\python.exe part1_scratch_gpt\\train.py"
        )

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    cfg = dict(ckpt["config"])
    cfg["dropout"] = 0.0  # no dropout at inference
    config = GPTConfig(**cfg)

    model = GPT(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(args.device).eval()

    tokenizer = CharTokenizer(ckpt["vocab"])

    # Any character outside the training vocabulary has no embedding and would
    # raise an opaque CUDA index error, so fail early with a readable message.
    unknown = sorted(set(args.prompt) - set(tokenizer.chars))
    if unknown:
        raise SystemExit(
            f"Prompt contains characters not in the training vocabulary: {unknown}\n"
            f"This is a character-level model trained on TinyShakespeare; the "
            f"vocabulary is only {tokenizer.vocab_size} characters."
        )

    idx = torch.tensor(
        [tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device
    )

    print(f"Model: {model.num_parameters()/1e6:.2f}M params, "
          f"block_size={config.block_size}")
    print(f"Sampling: temperature={args.temperature}, top_k={args.top_k}\n")

    for i in range(args.num_samples):
        out = model.generate(
            idx, args.tokens, temperature=args.temperature, top_k=args.top_k
        )
        print("=" * 72)
        if args.num_samples > 1:
            print(f"SAMPLE {i+1}/{args.num_samples}")
            print("=" * 72)
        print(tokenizer.decode(out[0].tolist()))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
