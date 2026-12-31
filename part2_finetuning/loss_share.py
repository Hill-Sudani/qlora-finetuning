"""
Where does the fine-tuning gain come from?

Splits each model's validation loss into three kinds of response token: the first one,
the end-of-text token that stops the answer, and everything in between. Uses the stored
adapters, so nothing is trained. Full fine-tuning is missing: its weights were not kept.

    .venv\\Scripts\\python.exe part2_finetuning\\loss_share.py      # about a minute, needs a GPU
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "part2_finetuning")]
RECORDS = ROOT / "results" / "part2"
OUT = ROOT / "results" / "part2_loss_share" / "loss_share.json"
KINDS = ("first", "stop", "rest")


def split_loss(model, loader, eos: int, device: str = "cuda") -> dict:
    """Summed cross-entropy and token count per kind of response token."""
    loss, count = dict.fromkeys(KINDS, 0.0), dict.fromkeys(KINDS, 0)
    model.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        labels = batch["labels"][:, 1:]
        each = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none",
        ).view_as(labels)
        scored = labels != -100
        first = scored & (scored.cumsum(1) == 1)
        stop = scored & ~first & (labels == eos)
        for kind, chosen in zip(KINDS, (first, stop, scored & ~first & ~stop)):
            loss[kind] += each[chosen].sum().item()
            count[kind] += int(chosen.sum())
    return {"loss_sum": loss, "tokens": count}


def shares(runs: dict) -> dict:
    """Percent of the total loss reduction that each kind of token accounts for."""
    out = {}
    for tag, run in runs.items():
        base = runs[tag.split("_")[0] + "_base"]
        if run is base:
            continue
        drop = {k: base["loss_sum"][k] - run["loss_sum"][k] for k in KINDS}
        out[tag] = {k: 100 * drop[k] / sum(drop.values()) for k in KINDS}
    return out


def main() -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    import finetune
    from common.ft_data import build_datasets, make_collator

    torch.backends.cuda.matmul.allow_tf32 = True
    runs = {}
    for tag in ("gpt2_base", "gpt2_lora", "gpt2_qlora",
                "gpt2-medium_base", "gpt2-medium_lora", "gpt2-medium_qlora"):
        args = argparse.Namespace(**json.loads((RECORDS / f"{tag}.json").read_text(encoding="utf-8"))["args"])
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        with contextlib.redirect_stdout(io.StringIO()):
            _, val = build_datasets(tokenizer, args.n_train, args.n_val, args.max_length, args.seed)
        loader = DataLoader(val, batch_size=args.eval_batch_size, collate_fn=make_collator(tokenizer.eos_token_id))
        model, _ = finetune.build_model(args)
        if args.method != "base":
            set_peft_model_state_dict(model, load_file(RECORDS / f"{tag}_adapter" / "adapter_model.safetensors"))
        runs[tag] = split_loss(model, loader, tokenizer.eos_token_id)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    result = {"runs": runs, "share_of_gain_pct": shares(runs)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
