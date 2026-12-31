"""
Why is QLoRA slower per step than LoRA? Two things differ between the two runs, so
this script switches them on one at a time:

  lora          blocks bf16,  embeddings/norms/LM head bf16      (the LoRA run)
  lora_fp32     blocks bf16,  embeddings/norms/LM head fp32
  nf4           blocks 4-bit, embeddings/norms/LM head bf16
  qlora         blocks 4-bit, embeddings/norms/LM head fp32      (the QLoRA run)

Every variant trains on the same batches in the same order, in a fresh process. The
variants are interleaved over the repeats, so a slow drift of the laptop (heat, other
programs) does not land on one of them. Peak reserved memory is compared with the memory
free at the start: a run that does not fit is paged through system RAM by the Windows
driver, and its time says nothing about the method.

    .venv\\Scripts\\python.exe part2_finetuning\\slowdown_cause.py

Takes about 10 minutes and writes results/part2_slowdown/slowdown_cause.json.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "part2_slowdown" / "slowdown_cause.json"

VARIANTS = ("lora", "lora_fp32", "nf4", "qlora")
SETUPS = (("gpt2", 2), ("gpt2-medium", 1))  # model, micro-batch that fits in 4 GB
WARMUP, MEASURED, REPEATS = 15, 80, 3


def run_one(model_id: str, batch_size: int, variant: str) -> dict:
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from common.ft_data import build_datasets, make_collator

    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    count = (WARMUP + MEASURED) * batch_size
    train, _ = build_datasets(tokenizer, count + 20, 10)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True,
                        collate_fn=make_collator(tokenizer.pad_token_id),
                        generator=torch.Generator().manual_seed(1337))
    batches = [b for b, _ in zip(loader, range(WARMUP + MEASURED))]
    free_mb = torch.cuda.mem_get_info()[0] / 2**20

    quantised = variant in ("nf4", "qlora")
    kwargs = {}
    if quantised:
        kwargs = dict(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    model.to("cuda") if not quantised else None
    if variant == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    elif variant == "lora_fp32":
        # The same tensors QLoRA upcasts: everything that is not a block weight matrix.
        for name, p in model.named_parameters():
            if not (".h." in name and name.endswith(".weight") and ".ln_" not in name):
                p.data = p.data.float()
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["c_attn"], bias="none",
        task_type="CAUSAL_LM", fan_in_fan_out=True))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4)
    model.train()

    dtypes: dict[str, int] = {}
    for p in model.parameters():
        if not p.requires_grad:
            key = "nf4" if type(p).__name__ == "Params4bit" else str(p.dtype).split(".")[-1]
            dtypes[key] = dtypes.get(key, 0) + 1

    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for batch in batches:
        batch = {k: v.cuda() for k, v in batch.items()}
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        losses.append(loss.item())

    result = {
        "model": model_id, "micro_batch": batch_size, "variant": variant,
        "ms_per_micro_step": statistics.mean(times[WARMUP:]),
        "median_ms": statistics.median(times[WARMUP:]),
        "mean_loss": statistics.mean(losses[WARMUP:]),
        "frozen_tensors_by_dtype": dtypes,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "free_mb_at_start": free_mb,
    }
    if quantised:
        # Unpack every 4-bit matrix once. Training needs it twice per micro-step:
        # once in the forward pass and once in the backward pass.
        matrices = [p for p in model.parameters() if type(p).__name__ == "Params4bit"]
        rounds = []
        for _ in range(30):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for p in matrices:
                bnb.functional.dequantize_4bit(p.data, p.quant_state)
            torch.cuda.synchronize()
            rounds.append(1000 * (time.perf_counter() - start))
        result["dequantise_all_once_ms"] = statistics.median(rounds[5:])
        result["quantised_matrices"] = len(matrices)
    return result


def summarise(runs: list[dict]) -> list[dict]:
    rows = []
    for model_id, batch_size in SETUPS:
        times = {v: [r["ms_per_micro_step"] for r in runs
                     if r["model"] == model_id and r["variant"] == v] for v in VARIANTS}
        mean = {v: statistics.mean(times[v]) for v in VARIANTS}
        extra = mean["qlora"] - mean["lora"]
        dequant = statistics.mean(r["dequantise_all_once_ms"] for r in runs
                                  if r["model"] == model_id and r["variant"] == "qlora")
        rows.append({
            "model": model_id, "micro_batch": batch_size,
            "mean_ms": mean,
            "min_ms": {v: min(times[v]) for v in VARIANTS},
            "max_ms": {v: max(times[v]) for v in VARIANTS},
            "slowdown_vs_lora_pct": {v: 100 * (mean[v] / mean["lora"] - 1) for v in VARIANTS},
            "qlora_extra_ms": extra,
            "extra_ms_from_4bit_alone": mean["nf4"] - mean["lora"],
            "extra_ms_from_fp32_alone": mean["lora_fp32"] - mean["lora"],
            "dequantise_twice_ms": 2 * dequant,
            "all_runs_fit": all(r["peak_reserved_mb"] < r["free_mb_at_start"] for r in runs
                                if r["model"] == model_id),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", nargs=3, metavar=("MODEL", "BATCH", "VARIANT"))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if args.one:
        result = run_one(args.one[0], int(args.one[1]), args.one[2])
        print("RESULT " + json.dumps(result))
        return

    runs = []
    for repeat in range(args.repeats):
        for model_id, batch_size in SETUPS:
            # Rotate the order, so no variant always runs first on a cool GPU.
            for variant in VARIANTS[repeat % 4:] + VARIANTS[: repeat % 4]:
                done = subprocess.run(
                    [sys.executable, __file__, "--one", model_id, str(batch_size), variant],
                    capture_output=True, text=True, encoding="utf-8",
                    env=os.environ | {"PYTHONIOENCODING": "utf-8"})
                lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
                if not lines:
                    raise SystemExit(done.stdout[-2000:] + done.stderr[-4000:])
                run = json.loads(lines[0][7:]) | {"repeat": repeat}
                runs.append(run)
                print(f"{repeat} {model_id:12s} {variant:10s} {run['ms_per_micro_step']:7.1f} ms "
                      f"reserved {run['peak_reserved_mb']:5.0f} of {run['free_mb_at_start']:5.0f} MB free",
                      flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"warmup": WARMUP, "measured": MEASURED, "runs": runs,
                               "summary": summarise(runs)}, indent=2), encoding="utf-8")
    print(json.dumps(summarise(runs), indent=2))


if __name__ == "__main__":
    main()
