"""
Recompute the published numbers from the stored records, weights and logits.

    .venv\\Scripts\\python.exe scripts\\verify.py            # run everything
    .venv\\Scripts\\python.exe scripts\\verify.py phase2     # one check by name

Checks:
  tables    COMPARISON.md rebuilds from the run records, and the README and
            ARCHITECTURE tables say what the records say
  params    Trainable counts equal r x (d_in + d_out) x n_layers
  settings  Runs that are compared used the same data, seed and schedule
  memory    Which runs went past physical VRAM, and which ran out of it
  slowdown  The step-time breakdown follows from its raw timings
  loss_share The split of the tuning gain follows from the stored sums
  phase2    Logit files match their hashes; F1, calibration error and temperature
            recompute from the logits; the report tables rebuild
  mask      On every example, exactly the response is scored
  lora      The stored adapters are trained (B is no longer zero)
  quality   The stored adapters reach the published validation loss again (needs a GPU)

Not recomputable, because the weights or records were never saved: the loss of full
fine-tuning, wall-clock times, and the readings the README marks as unrecorded.
A check that cannot run here is reported as SKIP, never as PASS.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "part2_finetuning"))

PART2 = ROOT / "results" / "part2"
PHASE2 = ROOT / "phase2_colab" / "results"
PHYSICAL_VRAM_MB = 4096
RANKS = {1: "gpt2_lora_r1", 4: "gpt2_lora_r4", 8: "gpt2_lora", 16: "gpt2_lora_r16", 32: "gpt2_lora_r32"}


class Skip(Exception):
    pass


def _text(path: Path) -> str:
    """Whitespace collapsed, so a wrapped line or a CRLF checkout still matches."""
    return " ".join(path.read_text(encoding="utf-8").split())


def _records() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(PART2.glob("*.json")) if p.name != "comparison.json"}


def _report(label: str, good: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if good else 'FAIL'}] {label}{': ' + detail if detail else ''}")
    return good


def _contains(path: str, statements: list[str]) -> bool:
    text = _text(ROOT / path)
    missing = [s for s in statements if " ".join(s.split()) not in text]
    for s in missing:
        print(f"  [FAIL] {path} does not say: {s}")
    return _report(f"{path}: {len(statements) - len(missing)} of {len(statements)} statements match", not missing)


def check_tables() -> bool:
    import run_all

    r = _records()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for path in PART2.glob("*.json"):
            if path.name != "comparison.json":
                shutil.copy(path, tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            run_all.build_table(Path(tmp))
        for name in ("COMPARISON.md", "comparison.json"):
            same = _text(Path(tmp) / name) == _text(PART2 / name)
            ok &= _report(f"{name} rebuilds from {len(r)} run records", same)

    loss = {k: v["final_metrics"]["val_loss"] for k, v in r.items() if v["status"] == "ok"}
    for tag, value in loss.items():
        if not math.isclose(math.exp(value), r[tag]["final_metrics"]["val_ppl"], rel_tol=1e-9):
            ok = _report(f"{tag}: perplexity is not exp(loss)", False)

    def gain(tag: str) -> float:
        return 100 * (loss["gpt2_base"] - loss[tag]) / (loss["gpt2_base"] - loss["gpt2_full"])

    readme, architecture = [], []
    for rank, tag in RANKS.items():
        info, ppl = r[tag]["model_info"], math.exp(loss[tag])
        percent = f"{gain(tag):.1f} %"
        bold = f"**{percent}**" if rank in (1, 32) else percent
        readme.append(f"| {rank} | {info['trainable_params']:,} | {info['trainable_pct']:.3f} % | {ppl:.2f} | {bold} |")
        share = f"{info['trainable_pct']:.3f} %"
        architecture.append(
            f"| **r = {rank}** | {info['trainable_params']:,} | {'**' + share + '**' if rank == 1 else share} "
            f"| {r[tag]['adapter_size_bytes'] / 1024:.0f} KB | {loss[tag]:.4f} | {ppl:.2f} | **{percent}** |")
    for tag, cells in {
        "gpt2_base": "| `base` | {a:.0f} MB | {v:.0f} MB | ~1 min | — | {p:.2f} |",
        "gpt2_full": "| `full` | {a:.0f} MB | **{v:.0f} MB — exceeds VRAM** | {m:.1f} min | {s:.2f} | {p:.2f} |",
        "gpt2_lora": "| `lora` | {a:.0f} MB | {v:.0f} MB | {m:.1f} min | {s:.2f} | {p:.2f} |",
        "gpt2_qlora": "| `qlora` | {a:.0f} MB | {v:.0f} MB | {m:.1f} min | {s:.2f} | {p:.2f} |",
        "gpt2-medium_base": "| `base` | {a:.0f} MB | {v:.0f} MB | ~1 min | — | {p:.2f} |",
        "gpt2-medium_lora": "| `lora` | {a:.0f} MB | {v:.0f} MB | **{m:.1f} min** | **{s:.2f}** | **{p:.2f}** |",
        "gpt2-medium_qlora": "| `qlora` | {a:.0f} MB | {v:.0f} MB | {m:.1f} min | {s:.2f} | {p:.2f} |",
    }.items():
        memory = r[tag]["train_memory"]
        readme.append(cells.format(
            a=memory["torch_allocated_peak_mb"], v=memory["torch_reserved_peak_mb"],
            m=(r[tag].get("train_time_s") or 0) / 60, s=r[tag].get("steady_state_s_per_step") or 0,
            p=math.exp(loss[tag])))
    for tag in ("gpt2_base", "gpt2_full", "gpt2_lora", "gpt2_qlora", "gpt2-medium_lora", "gpt2-medium_qlora"):
        before, after = r[tag]["induction_before"], r[tag]["induction_after"]
        row = [f"{before['max_induction_score']:.4f}", f"{after['max_induction_score']:.4f}",
               f"{before['in_context_learning_score']:+.3f}", f"{after['in_context_learning_score']:+.3f}"]
        architecture.append(f"| `{tag}` | " + " | ".join(row) + " |")

    # How many of the five sample answers ended before the 100-token limit. The
    # completions are stripped text, so allow for a few tokens of lost whitespace.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    for tag in ("gpt2_base", "gpt2_full", "gpt2_lora", "gpt2_qlora", "gpt2-medium_base",
                "gpt2-medium_lora", "gpt2-medium_qlora"):
        lengths = [len(tokenizer(s["completion"])["input_ids"]) for s in r[tag]["samples"]]
        architecture.append(f"| `{tag}` | {sum(n < 97 for n in lengths)} of {len(lengths)} |")

    probe = json.loads((ROOT / "results/part1/induction_probe_natural.json").read_text(encoding="utf-8"))
    train = json.loads((ROOT / "results/part1/train_results.json").read_text(encoding="utf-8"))
    readme += [
        f"attention **{probe['max_prev_token_score']:.2f}**; peak induction attention **{probe['max_induction_score']:.4f}**",
        f"{train['n_params_non_embedding'] / 1e6:.2f}M-parameter",
        f"(**PPL {math.exp(loss['gpt2-medium_lora']):.2f}**, {r['gpt2-medium_lora']['model_info']['trainable_pct']:.2f} % of parameters trained)",
        f"*full* fine-tuning (**PPL {math.exp(loss['gpt2_full']):.2f}**)",
    ]
    ok &= _contains("README.md", readme)
    # Bold marks differ from row to row in this document, so compare without them.
    plain = _text(ROOT / "ARCHITECTURE.md").replace("**", "")
    missing = [s for s in architecture if s.replace("**", "") not in plain]
    for s in missing:
        print(f"  [FAIL] ARCHITECTURE.md does not say: {s}")
    return ok & _report(f"ARCHITECTURE.md: {len(architecture) - len(missing)} of {len(architecture)} rows match", not missing)


def check_params() -> bool:
    # d_in, d_out, layers of the fused query/key/value projection c_attn
    shapes = {"gpt2": (768, 2304, 12), "gpt2-medium": (1024, 3072, 24)}
    ok = True
    for tag, r in _records().items():
        args = r["args"]
        if args["method"] not in ("lora", "qlora"):
            continue
        d_in, d_out, layers = shapes[args["model"]]
        expected, actual = args["lora_r"] * (d_in + d_out) * layers, r["model_info"]["trainable_params"]
        share = 100 * actual / r["model_info"]["total_params"]
        good = expected == actual and math.isclose(share, r["model_info"]["trainable_pct"], rel_tol=1e-9)
        ok &= _report(tag, good, f"r={args['lora_r']}: expected {expected:,}, recorded {actual:,} ({share:.3f} %)")
    return ok


def check_settings() -> bool:
    keys = ("n_train", "n_val", "max_length", "max_steps", "batch_size", "grad_accum",
            "warmup_steps", "seed", "weight_decay", "grad_clip")
    ok = True
    for model in ("gpt2", "gpt2-medium"):
        runs = {t: r for t, r in _records().items()
                if r["args"]["model"] == model and r["args"]["method"] != "base" and r["status"] == "ok"}
        used = {json.dumps([r["args"][k] for k in keys]) for r in runs.values()}
        ok &= _report(f"{model}: {len(runs)} training runs share one setup", len(used) == 1)
    return ok


def check_memory() -> bool:
    expected = {"gpt2_full": "paged", "gpt2_qlora": "paged", "gpt2_full_realcap": "oom",
                "gpt2-medium_full": "oom", "gpt2-medium_full_realcap": "oom"}
    ok = True
    for tag, r in _records().items():
        memory = r.get("train_memory") or r["memory_at_oom"]
        reserved = memory["torch_reserved_peak_mb"]
        state = "oom" if r["status"] == "oom" else "paged" if reserved > PHYSICAL_VRAM_MB else "fits"
        free = r["device_info"]["free_vram_mb_at_startup"]
        note = " (more than was free: step time is not reliable)" if state != "oom" and reserved > free else ""
        ok &= _report(tag, state == expected.get(tag, "fits"), f"{state}, reserved {reserved:.0f} of {free:.0f} MB free{note}")
    return ok


def check_slowdown() -> bool:
    import slowdown_cause as s

    stored = json.loads(s.OUT.read_text(encoding="utf-8"))
    runs, summary = stored["runs"], s.summarise(stored["runs"])
    ok = _report(f"summary follows from {len(runs)} timed runs", summary == stored["summary"])
    ok &= _report("no timed run used more memory than was free", all(x["all_runs_fit"] for x in summary))
    rows = []
    for x in summary:
        m = x["mean_ms"]
        rows.append(f"| {x['model']} | {m['lora']:.0f} | {m['lora_fp32']:.0f} | {m['nf4']:.0f} | {m['qlora']:.0f} "
                    f"| +{x['slowdown_vs_lora_pct']['qlora']:.0f} % |")
    return ok & _contains("README.md", rows) & _contains("ARCHITECTURE.md", rows)


def check_loss_share() -> bool:
    import loss_share as s

    stored, records = json.loads(s.OUT.read_text(encoding="utf-8")), _records()
    share = s.shares(stored["runs"])
    ok = _report("shares follow from the stored sums", share == stored["share_of_gain_pct"])
    for tag, run in stored["runs"].items():
        mean = sum(run["loss_sum"].values()) / sum(run["tokens"].values())
        recorded = records[tag]["final_metrics"]["val_loss"]
        ok &= _report(tag, abs(mean - recorded) < 5e-4, f"parts add up to {mean:.4f}, recorded {recorded:.4f}")
    rows = [f"| `{t}` | {v['first']:.0f} % | {v['stop']:.0f} % | {v['rest']:.0f} % |" for t, v in share.items()]
    return ok & _contains("ARCHITECTURE.md", rows)


def check_phase2() -> bool:
    import numpy as np

    from phase2_colab import notebook_code

    nb = notebook_code.load(notebook_code.REPORT, OUT_DIR=PHASE2)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((PHASE2 / "runs").glob("*.json"))]
    ok, compared, absent = True, 0, []

    def close(a, b) -> bool:
        return abs(a - b) < 1e-9

    def logits(r, method, split, digest):
        path = PHASE2 / "logits" / f"{r['model_key']}_{method}_seed{r['seed']}_{split}.npz"
        if not path.exists() or nb["sha256_file"](path) != digest:
            return None
        data = np.load(path)
        return data["logits"], data["labels"]

    for r in records:
        name = f"{r['model_key']} {r['method']} seed {r['seed']}"
        for who, split, key in (("base", "test", "logits_sha256"), ("tuned", "test", "logits_sha256"),
                                ("tuned", "val", "val_logits_sha256")):
            block = r[who]
            data = logits(r, who if who == "base" else r["method"], split, block[key])
            if data is None:
                absent.append(f"{name} {who} {split}")
                continue
            for suffix, temperature in (("uncal", 1.0), ("cal", block["temperature"])):
                again, stored = nb["evaluate_from_logits"](*data, temperature), block[f"{split}_{suffix}"]
                for metric in ("macro_f1", "accuracy", "ece", "nll"):
                    compared += 1
                    if not close(again[metric], stored[metric]):
                        ok = _report(f"{name} {who} {split} {suffix} {metric}", False, f"{again[metric]} vs {stored[metric]}")
            if split == "val":
                compared += 1
                fitted = nb["fit_temperature"](*data)
                if abs(fitted - block["temperature"]) > 1e-4:
                    ok = _report(f"{name}: temperature", False, f"{fitted} vs {block['temperature']}")
    _report(f"{compared} metrics recomputed from the logits", ok)
    # Known gap, stated in PHASE2_RESULTS.md: the LoRA session overwrote these files.
    expected = [f"qwen2.5-3b qlora seed {s} base test" for s in (1337, 2024, 7)]
    ok &= _report("only the three 3B QLoRA base files are missing, as the report says", sorted(absent) == sorted(expected))

    report = (PHASE2 / "PHASE2_RESULTS.md").read_text(encoding="utf-8")
    rows = [x for x in nb["build_report"]().splitlines() if x.startswith("| ") or x.startswith("**Seed")]
    missing = [x for x in rows if x not in report]
    for x in missing:
        print(f"  [FAIL] PHASE2_RESULTS.md does not contain: {x[:150]}")
    ok &= _report(f"{len(rows) - len(missing)} of {len(rows)} report rows rebuild from the records", not missing)

    def spread(method, value, digits):
        values = [value(r) for r in records if r["model_key"] == "qwen2.5-3b" and r["method"] == method]
        mean, sd = statistics.mean(values), statistics.stdev(values)
        return f"{mean:,.{digits}f} ± {sd:,.{digits}f}", mean

    rows = []
    for method, label in (("lora", "LoRA"), ("qlora", "QLoRA")):
        f1 = spread(method, lambda r: r["tuned"]["test_uncal"]["macro_f1"], 4)[0]
        peak = spread(method, lambda r: r["train_memory"]["torch_allocated_peak_mb"], 0)[0]
        held = spread(method, lambda r: r["train_memory"]["torch_reserved_peak_mb"], 0)[0]
        pace = spread(method, lambda r: r["steady_state_s_per_step"], 3)[1]
        rows.append(f"| Qwen2.5-3B {label} | 3 | {f1} | {peak} MB | {held} MB | {pace:.3f} |")
    big = next(r for r in records if r["model_key"] == "qwen2.5-7b")
    memory = big["train_memory"]
    rows.append(f"| Qwen2.5-7B QLoRA | 1 | {big['tuned']['test_uncal']['macro_f1']:.4f} | "
                f"{memory['torch_allocated_peak_mb']:,.0f} MB | {memory['torch_reserved_peak_mb']:,.0f} MB | "
                f"{big['steady_state_s_per_step']:.3f} |")
    return ok & _contains("README.md", rows)


def check_mask() -> bool:
    from transformers import AutoTokenizer

    from common.ft_data import PROMPT_TEMPLATE, build_datasets, load_examples

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    train, val = build_datasets(tokenizer)
    features = train.features + val.features
    rows = load_examples(2200)
    # A prompt that fills all 256 tokens leaves nothing to score, so it is dropped.
    fits = [r for r in rows
            if len(tokenizer(PROMPT_TEMPLATE.format(instruction=r["instruction"]))["input_ids"]) < 256]
    if len(features) != len(fits):
        return _report("only over-long prompts are dropped", False, f"{len(features)} kept, {len(fits)} fit")
    _report("only over-long prompts are dropped", True, f"{len(rows) - len(fits)} of {len(rows):,}")
    rows = fits
    bad = cut = 0
    for f, row in zip(features, rows):
        scored = f["labels"] != -100
        prompt = tokenizer.decode(f["input_ids"][~scored])
        answer = tokenizer.decode(f["input_ids"][scored])
        full = row["response"] + tokenizer.eos_token
        cut += answer != full
        bad += prompt != PROMPT_TEMPLATE.format(instruction=row["instruction"]) or not (
            answer == full or (len(f["input_ids"]) == 256 and full.startswith(answer.rstrip("\ufffd"))))
    return _report(f"{len(features):,} examples: the prompt is masked and the response is scored", bad == 0,
                   f"{cut} long responses are cut at 256 tokens")


def check_lora() -> bool:
    from safetensors.torch import load_file

    ok = True
    for folder in sorted(PART2.glob("*_adapter")):
        weights = load_file(folder / "adapter_model.safetensors")
        b = [float(v.abs().max()) for k, v in weights.items() if "lora_B" in k]
        ok &= _report(folder.name, bool(b) and min(b) > 0, f"{len(b)} B matrices, max |B| {min(b):.4f} to {max(b):.4f}")
    return ok


def check_quality() -> bool:
    import torch

    if not torch.cuda.is_available():
        raise Skip("no CUDA GPU")
    import argparse
    import gc

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    import finetune
    from common.ft_data import build_datasets, make_collator

    torch.backends.cuda.matmul.allow_tf32 = True
    ok = True
    for tag, r in _records().items():
        if r["status"] != "ok" or r["args"]["method"] == "full":
            continue
        args = argparse.Namespace(**r["args"])
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        with contextlib.redirect_stdout(io.StringIO()):
            _, val = build_datasets(tokenizer, args.n_train, args.n_val, args.max_length, args.seed)
        loader = DataLoader(val, batch_size=args.eval_batch_size, collate_fn=make_collator(tokenizer.eos_token_id))
        model, _ = finetune.build_model(args)
        if args.method != "base":
            set_peft_model_state_dict(model, load_file(PART2 / f"{tag}_adapter" / "adapter_model.safetensors"))
        again, stored = finetune.evaluate(model, loader, "cuda")["val_loss"], r["final_metrics"]["val_loss"]
        ok &= _report(tag, abs(again - stored) < 5e-4, f"validation loss {again:.4f}, recorded {stored:.4f}")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return ok


CHECKS = {name[6:]: function for name, function in list(globals().items()) if name.startswith("check_")}


def main() -> int:
    names = sys.argv[1:] or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"Unknown check(s): {unknown}. Available: {list(CHECKS)}")
        return 1
    results = {}
    for name in names:
        print(f"\n== {name}")
        try:
            results[name] = "PASS" if CHECKS[name]() else "FAIL"
        except Skip as reason:
            print(f"  [SKIP] {reason}")
            results[name] = "SKIP"
        except Exception as error:
            print(f"  [FAIL] {type(error).__name__}: {error}")
            results[name] = "FAIL"
    print("\n== summary")
    for name, result in results.items():
        print(f"  {name:10s} {result}")
    return int("FAIL" in results.values())


if __name__ == "__main__":
    raise SystemExit(main())
