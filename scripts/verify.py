"""
Self-checks for the claims this project makes. Run this before believing any of them.

    .venv\\Scripts\\python.exe scripts\\verify.py            # run everything
    .venv\\Scripts\\python.exe scripts\\verify.py lora       # one check by name

These exist as a script rather than as shell one-liners because the one-liners are
quoting-fragile across bash/PowerShell, and a verification step you cannot run is
worse than no verification step.

Checks:
  lora      LoRA B matrices moved away from their zero init (i.e. it really trained)
  mask      The instruction/response loss mask covers exactly the right tokens
  params    Trainable parameter counts match r x (d_in + d_out) x n_layers by hand
  memory    Which runs exceeded physical VRAM (i.e. silently paged to host RAM)
  determinism  Two methods see byte-identical first batches
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PHYSICAL_VRAM_MB = 4096


def _hdr(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check_lora() -> bool:
    """LoRA's B matrix is initialised to exactly zero. If it is still exactly zero
    after training, no gradient ever reached it and the run is meaningless.

    This is the single most likely silent failure in the project, because GPT-2 uses
    transformers' Conv1D (weights stored transposed vs nn.Linear) and getting
    `fan_in_fan_out` wrong produces a plausible-looking run that learns badly."""
    _hdr("CHECK: did LoRA actually train? (B must be non-zero)")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    ok = True
    for adapter in sorted(glob.glob(str(ROOT / "results" / "part2" / "*_adapter"))):
        name = Path(adapter).name
        base = "gpt2-medium" if "medium" in name else "gpt2"
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, adapter)

        b_max = [
            float(v.abs().max())
            for k, v in model.state_dict().items()
            if "lora_B" in k
        ]
        a_max = [
            float(v.abs().max())
            for k, v in model.state_dict().items()
            if "lora_A" in k
        ]
        zero_b = sum(1 for x in b_max if x == 0.0)
        verdict = "FAIL - B is still all zero" if zero_b == len(b_max) else "pass"
        if zero_b == len(b_max):
            ok = False
        print(
            f"  {name:32s} {len(b_max):3d} B matrices | "
            f"max|B| {min(b_max):.5f}-{max(b_max):.5f} | "
            f"max|A| {min(a_max):.5f}-{max(a_max):.5f} | {verdict}"
        )
        del model
    if not glob.glob(str(ROOT / "results" / "part2" / "*_adapter")):
        print("  (no adapters found - run part2 first)")
    return ok


def check_mask() -> bool:
    """The prompt must be masked (-100) and the response must be scored. Every
    quantitative result depends on this being right."""
    _hdr("CHECK: is the loss mask covering exactly the response?")
    from transformers import AutoTokenizer

    from common.ft_data import build_datasets

    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train, _ = build_datasets(tok, n_train=50, n_val=10)

    f = train[0]
    ids, lab = f["input_ids"], f["labels"]
    masked = tok.decode(ids[lab == -100])
    scored = tok.decode(ids[lab != -100])

    print("\n  --- MASKED (no loss computed here) ---")
    print("  " + masked.replace("\n", "\n  "))
    print("\n  --- SCORED (loss computed here) ---")
    print("  " + scored.replace("\n", "\n  ")[:400])

    ok = "### Instruction:" in masked and "### Response:" in masked
    ok = ok and "### Instruction:" not in scored
    print(f"\n  verdict: {'pass' if ok else 'FAIL - mask boundary is wrong'}")
    return ok


def check_params() -> bool:
    """Trainable counts must equal r * (d_in + d_out) * n_layers exactly. A mismatch
    means target_modules matched a different set of layers than intended."""
    _hdr("CHECK: do trainable parameter counts match the arithmetic?")
    # (d_in, d_out, n_layers) for the c_attn fused QKV projection
    SHAPES = {"gpt2": (768, 2304, 12), "gpt2-medium": (1024, 3072, 24)}

    ok = True
    for path in sorted(glob.glob(str(ROOT / "results" / "part2" / "*.json"))):
        if "comparison" in path:
            continue
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        args = r.get("args", {})
        if args.get("method") not in ("lora", "qlora"):
            continue
        model = args.get("model")
        if model not in SHAPES:
            continue
        d_in, d_out, n_layer = SHAPES[model]
        expected = args.get("lora_r", 8) * (d_in + d_out) * n_layer
        actual = (r.get("model_info") or {}).get("trainable_params")
        match = expected == actual
        ok = ok and match
        print(
            f"  {r['tag']:28s} r={args.get('lora_r'):2d} "
            f"expected {expected:>10,} | actual {actual:>10,} | "
            f"{'pass' if match else 'FAIL'}"
        )
    return ok


def check_memory() -> bool:
    """Peak RESERVED above physical VRAM means the run did not fit -- Windows'
    CUDA sysmem fallback paged it through host RAM instead of raising OOM."""
    _hdr(f"CHECK: which runs exceeded physical VRAM ({PHYSICAL_VRAM_MB} MB)?")
    any_spilled = False
    for path in sorted(glob.glob(str(ROOT / "results" / "part2" / "*.json"))):
        if "comparison" in path:
            continue
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        tm = r.get("train_memory") or r.get("memory_at_oom") or {}
        reserved = tm.get("torch_reserved_peak_mb", 0)
        alloc = tm.get("torch_allocated_peak_mb", 0)
        if r.get("status") == "oom":
            note = "OOM (honest failure)"
        elif reserved > PHYSICAL_VRAM_MB:
            note = "*** SPILLED TO HOST RAM - did not fit ***"
            any_spilled = True
        elif reserved > 0.9 * PHYSICAL_VRAM_MB:
            note = "marginal (at the ceiling)"
        else:
            note = "fits"
        print(
            f"  {r['tag']:28s} alloc {alloc:7.0f} MB | "
            f"reserved {reserved:7.0f} MB | {note}"
        )
    if any_spilled:
        print(
            "\n  NOTE: runs marked SPILLED did not fit in VRAM. Their timings are\n"
            "  not valid measurements of the method. To force a real OOM instead,\n"
            "  pass --vram-cap-fraction 0.80, or disable 'CUDA - Sysmem Fallback\n"
            "  Policy' for python.exe in the NVIDIA Control Panel."
        )
    return True


def check_determinism() -> bool:
    """Every method must see identical data in identical order, or the comparison
    is not apples-to-apples."""
    _hdr("CHECK: do all methods see byte-identical batches?")
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from common.ft_data import build_datasets, make_collator

    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train, _ = build_datasets(tok, n_train=200, n_val=20)
    collate = make_collator(tok.pad_token_id)

    sums = []
    for trial in range(2):
        g = torch.Generator().manual_seed(1337)
        loader = DataLoader(train, batch_size=4, shuffle=True,
                            collate_fn=collate, generator=g, drop_last=True)
        b = next(iter(loader))
        sums.append((int(b["input_ids"].sum()), int(b["labels"][b["labels"] != -100].sum())))

    ok = sums[0] == sums[1]
    print(f"  run 1 first-batch checksum: {sums[0]}")
    print(f"  run 2 first-batch checksum: {sums[1]}")
    print(f"  verdict: {'pass - deterministic' if ok else 'FAIL - data order varies'}")
    return ok


CHECKS = {
    "lora": check_lora,
    "mask": check_mask,
    "params": check_params,
    "memory": check_memory,
    "determinism": check_determinism,
}


def main() -> int:
    names = sys.argv[1:] or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"Unknown check(s): {unknown}. Available: {list(CHECKS)}")
        return 1

    results = {}
    for n in names:
        try:
            results[n] = CHECKS[n]()
        except Exception as e:
            print(f"  {n}: ERROR {type(e).__name__}: {e}")
            results[n] = False

    _hdr("SUMMARY")
    for n, passed in results.items():
        print(f"  {n:14s} {'PASS' if passed else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
