"""
Run the full Part 2 comparison and build the results table.

WHY EACH RUN IS A SEPARATE SUBPROCESS
-------------------------------------
This is the single most important methodological detail in Part 2.

PyTorch's caching allocator does not return memory to the driver when tensors are
freed -- it keeps the blocks for reuse. It also fragments over time. If all three
methods ran inside one Python process:

  * The second and third runs would start with the allocator already holding
    memory from the first, so `mem_get_info` would report inflated baselines.
  * Fragmentation from full fine-tuning would make LoRA look worse than it is.
  * A run that OOMs leaves the process in a degraded state; anything measured
    afterwards is untrustworthy.
  * Worst of all, whichever method ran FIRST would pay the ~250-400 MB CUDA
    context cost and the others would appear to get it free.

`torch.cuda.empty_cache()` helps but does not release the CUDA context or fully
undo fragmentation. Spawning a fresh interpreter per run is the only way to give
every method an identical starting condition. It costs a few seconds of process
startup per run and buys measurement validity.

Usage:
    python part2_finetuning/run_all.py                 # the standard suite
    python part2_finetuning/run_all.py --quick         # tiny run, sanity check
    python part2_finetuning/run_all.py --table-only    # rebuild table from JSON
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "part2"
FINETUNE = ROOT / "part2_finetuning" / "finetune.py"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Part 2 comparison suite.")
    p.add_argument("--quick", action="store_true",
                   help="tiny run (20 steps, 200 examples) to verify plumbing")
    p.add_argument("--table-only", action="store_true",
                   help="skip training, rebuild the table from existing JSON")
    p.add_argument("--models", type=str, nargs="*", default=["gpt2", "gpt2-medium"])
    p.add_argument("--methods", type=str, nargs="*",
                   default=["base", "full", "lora", "qlora"])
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--rank-ablation", action="store_true",
                   help="also sweep LoRA rank on the small model")
    p.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    return p.parse_args()


# Per-model overrides. GPT-2 medium does not fit at micro-batch 4 on a 4 GB card:
# crossing the VRAM ceiling turns a compute-bound job into a PCIe-bound one and step
# time goes from 179 ms to 6427 ms, a 36x cliff. Micro-batch 1 with 16x accumulation
# keeps the EFFECTIVE batch at 16, so the optimisation is identical -- only the
# memory footprint changes. The induction probe is also shrunk, because its
# `output_attentions` tensors (24 layers x 16 heads) are large enough on this model
# to leave the allocator near the ceiling before training even begins.
MODEL_OVERRIDES: dict[str, list[str]] = {
    "gpt2-medium": [
        "--batch-size", "1",
        "--grad-accum", "16",
        "--eval-batch-size", "1",
        "--induction-batch", "1",
        "--induction-seq-len", "64",
    ],
}

# Steps per model. Medium is ~7x slower per step, so it gets fewer steps to keep the
# suite tractable. Comparisons are valid WITHIN a model, not across models.
MODEL_STEPS: dict[str, int] = {"gpt2-medium": 150}


def run_one(model: str, method: str, args: argparse.Namespace,
            extra: list[str] | None = None, tag: str | None = None) -> dict:
    """Launch one fine-tuning run in a clean subprocess."""
    tag = tag or f"{model.replace('/', '_')}_{method}"
    steps = MODEL_STEPS.get(model, args.max_steps)
    cmd = [
        sys.executable, str(FINETUNE),
        "--method", method,
        "--model", model,
        "--max-steps", str(steps),
        "--n-train", str(args.n_train),
        "--tag", tag,
        "--out-dir", args.out_dir,
    ]
    cmd += MODEL_OVERRIDES.get(model, [])

    if extra:
        cmd += extra

    print("\n" + "#" * 72)
    print(f"# RUN: {tag}")
    print("#" * 72)
    print("  " + " ".join(cmd[1:]))

    t0 = time.time()
    # Stream output live rather than capturing: these runs take minutes and you
    # want to see progress (and any OOM) as it happens.
    proc = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0

    print(f"# exit code {proc.returncode} after {elapsed/60:.1f} min")

    result_path = Path(args.out_dir) / f"{tag}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    return {
        "tag": tag,
        "status": "no_output",
        "args": {"model": model, "method": method},
        "error_message": f"subprocess exited {proc.returncode} with no result file",
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        args.max_steps = 20
        args.n_train = 200

    if not args.table_only:
        for model in args.models:
            for method in args.methods:
                # Full fine-tuning gets run twice, because the two runs answer two
                # different questions and neither alone is honest:
                #
                #   1. Uncapped -- Windows' sysmem fallback lets it complete by
                #      paging to host RAM, which is the only way to get quality
                #      numbers for it. The reserved-vs-physical check in the table
                #      flags that it did not really fit.
                #   2. Capped at 0.80 -- PyTorch's allocator refuses to exceed
                #      genuinely-available VRAM, producing the real OOM that any
                #      machine without sysmem fallback would hit.
                #
                # GPT-2 medium skips (1): uncapped it does not error, it just runs
                # at 28 s/step (~2.4 h for the suite) and reports nothing useful.
                if method == "full":
                    if model != "gpt2-medium":
                        run_one(model, method, args)
                    run_one(model, method, args,
                            extra=["--vram-cap-fraction", "0.80"],
                            tag=f"{model.replace('/', '_')}_full_realcap")
                else:
                    run_one(model, method, args)

        if args.rank_ablation:
            # r=1 and r=2 are included deliberately. The interesting question is not
            # "does rank 32 beat rank 8" but "how far down can you go before the
            # low-rank assumption breaks?" -- and the answer is the empirical test of
            # the claim that fine-tuning updates are intrinsically low-rank.
            # The probe is skipped here; these runs are about rank, not circuits.
            for r in (1, 2, 4, 16, 32):
                run_one(
                    "gpt2", "lora", args,
                    extra=["--lora-r", str(r), "--lora-alpha", str(2 * r),
                           "--skip-induction-probe"],
                    tag=f"gpt2_lora_r{r}",
                )

    build_table(out_dir)
    return 0


# ==========================================================================
# TABLE BUILDING
# ==========================================================================
def _fmt(v, spec: str = ".2f", dash: str = "--"):
    if v is None:
        return dash
    if isinstance(v, float) and (v != v or v == float("inf")):
        return "inf"
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def build_table(out_dir: Path) -> None:
    """Assemble every result JSON in the directory into markdown tables."""
    results = []
    for path in sorted(out_dir.glob("*.json")):
        if path.name == "comparison.json":
            continue
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            print(f"  (skipping unreadable {path.name})")

    if not results:
        print("No result files found; nothing to tabulate.")
        return

    # Group by model, preserving a sensible method order.
    order = {"base": 0, "full": 1, "lora": 2, "qlora": 3}
    results.sort(
        key=lambda r: (
            r.get("args", {}).get("model", ""),
            order.get(r.get("args", {}).get("method", ""), 99),
            r.get("tag", ""),
        )
    )

    lines: list[str] = []
    lines.append("# Part 2 results: full fine-tuning vs LoRA vs QLoRA\n")

    dev = next((r.get("device_info") for r in results if r.get("device_info")), {})
    if dev:
        lines.append(
            f"Hardware: **{dev.get('name')}**, {dev.get('total_vram_mb')} MB total VRAM "
            f"(~{dev.get('free_vram_mb_at_startup')} MB free with the Windows desktop "
            f"running). PyTorch {dev.get('torch_version')}, CUDA "
            f"{dev.get('cuda_version')}.\n"
        )

    models = []
    for r in results:
        m = r.get("args", {}).get("model", "?")
        if m not in models:
            models.append(m)

    for model in models:
        rows = [r for r in results if r.get("args", {}).get("model") == model]
        lines.append(f"\n## {model}\n")
        lines.append(
            "| Run | Status | Trainable params | % of model | Peak alloc | "
            "Peak reserved | Fits in VRAM? | Time | s/step | Val loss | Val PPL |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")

        physical = dev.get("total_vram_mb", 4096) or 4096

        for r in rows:
            tag = r.get("tag", "?")
            status = r.get("status", "?")
            mi = r.get("model_info", {})
            fm = r.get("final_metrics", {})
            tm = r.get("train_memory", {})

            if status == "oom":
                mem_at = r.get("memory_at_oom", {})
                lines.append(
                    f"| `{tag}` | **OOM** | {_fmt(mi.get('trainable_params'), ',d')} | "
                    f"{_fmt(mi.get('trainable_pct'), '.3f')}% | "
                    f"{_fmt(mem_at.get('torch_allocated_peak_mb'), '.0f')} MB | "
                    f"{_fmt(mem_at.get('torch_reserved_peak_mb'), '.0f')} MB | "
                    f"**NO - OOM** | -- | -- | -- | -- |"
                )
                continue
            if status not in ("ok",):
                lines.append(
                    f"| `{tag}` | {status} | -- | -- | -- | -- | -- | -- | -- | -- | -- |"
                )
                continue

            # A run whose reserved peak exceeds physical VRAM only completed because
            # Windows' CUDA sysmem fallback spilled it into system RAM over PCIe.
            # It did NOT fit; it was paged.
            #
            # The 90% band matters: reserved includes the periodic evaluation spike
            # (the (B, T, 50257) logits tensor is the largest single allocation in
            # the run) and fluctuates with whatever else is on the desktop. Calling
            # 4036 MB "fits" and 4126 MB "does not" would be reading noise as signal,
            # so anything within 90-100% of physical is reported as marginal.
            reserved = tm.get("torch_reserved_peak_mb") or 0
            if reserved > physical:
                fits = "**NO - spilled to host RAM**"
            elif reserved > 0.90 * physical:
                fits = "marginal (at the ceiling)"
            else:
                fits = "yes"

            t = r.get("train_time_s")
            lines.append(
                f"| `{tag}` | ok | {_fmt(mi.get('trainable_params'), ',d')} | "
                f"{_fmt(mi.get('trainable_pct'), '.3f')}% | "
                f"{_fmt(tm.get('torch_allocated_peak_mb'), '.0f')} MB | "
                f"{_fmt(reserved, '.0f')} MB | {fits} | "
                f"{_fmt(t/60 if t else None, '.1f')} min | "
                f"{_fmt(r.get('steady_state_s_per_step'), '.3f')} | "
                f"{_fmt(fm.get('val_loss'), '.4f')} | "
                f"{_fmt(fm.get('val_ppl'), '.2f')} |"
            )

        lines.append(
            f"\n> Physical VRAM is {physical:.0f} MB, of which only ~3300 MB is free "
            f"with a desktop session running. **Peak reserved** is the figure that "
            f"has to fit; a run whose reserved peak exceeds physical VRAM did not "
            f"fit - Windows' CUDA system-memory fallback silently paged it through "
            f"host RAM instead of raising OOM. 'Marginal' means within 90-100% of "
            f"physical, which is within the noise of the evaluation memory spike.\n"
        )

        # Adapter sizes -- the deployment argument for LoRA.
        ad = [(r["tag"], r["adapter_size_bytes"]) for r in rows
              if r.get("adapter_size_bytes")]
        if ad:
            lines.append("\n**Adapter sizes on disk**\n")
            lines.append("| Run | Adapter size |")
            lines.append("|---|---|")
            for tag, size in ad:
                lines.append(f"| `{tag}` | {size/1024:.0f} KB |")

        # Induction-head preservation: the Part 1 <-> Part 2 bridge.
        ind_rows = [r for r in rows if r.get("induction_after")]
        if ind_rows:
            lines.append(
                "\n**Induction-head strength before and after fine-tuning**\n\n"
                "`before` is measured after the model is built but before any "
                "training step, so for `qlora` it isolates the effect of 4-bit "
                "quantisation alone. ICL score is (loss on 1st copy - loss on 2nd "
                "copy) of a repeated random sequence; higher means more in-context "
                "copying.\n"
            )
            lines.append(
                "| Run | Max head (before) | Max head (after) | Top-5 mean (before) "
                "| Top-5 mean (after) | ICL (before) | ICL (after) |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            for r in ind_rows:
                b = r.get("induction_before") or {}
                a = r.get("induction_after") or {}
                lines.append(
                    f"| `{r['tag']}` | "
                    f"{_fmt(b.get('max_induction_score'), '.4f')} "
                    f"({b.get('max_induction_head', '--')}) | "
                    f"{_fmt(a.get('max_induction_score'), '.4f')} "
                    f"({a.get('max_induction_head', '--')}) | "
                    f"{_fmt(b.get('top5_mean_induction'), '.4f')} | "
                    f"{_fmt(a.get('top5_mean_induction'), '.4f')} | "
                    f"{_fmt(b.get('in_context_learning_score'), '+.3f')} | "
                    f"{_fmt(a.get('in_context_learning_score'), '+.3f')} |"
                )

    # ---- qualitative samples --------------------------------------------
    lines.append("\n\n# Sample generations\n")
    lines.append(
        "Greedy decoding (`do_sample=False`), identical prompts and identical "
        "decoding settings for every run, so differences come from the weights "
        "alone.\n"
    )
    by_prompt: dict[str, list[tuple[str, str]]] = {}
    for r in results:
        for s in r.get("samples", []) or []:
            by_prompt.setdefault(s["prompt"], []).append(
                (r.get("tag", "?"), s["completion"])
            )

    for prompt, entries in by_prompt.items():
        lines.append(f"\n### Prompt: {prompt}\n")
        for tag, completion in entries:
            snippet = (completion or "").strip()
            if len(snippet) > 600:
                snippet = snippet[:600] + " ..."
            lines.append(f"**`{tag}`**\n\n```\n{snippet}\n```\n")

    md = "\n".join(lines)
    (out_dir / "COMPARISON.md").write_text(md, encoding="utf-8")
    (out_dir / "comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("COMPARISON TABLE")
    print("=" * 72)
    # Print just the tables, not the (long) sample section.
    print(md.split("# Sample generations")[0])
    print(f"Wrote {out_dir / 'COMPARISON.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
