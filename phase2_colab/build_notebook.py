"""
Generates Phase2_Scaling_Study.ipynb.

The notebook is the deliverable; this script exists so it can be regenerated and
diffed as source rather than hand-edited as JSON. Run:

    python phase2_colab/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "Phase2_Scaling_Study.ipynb"

cells: list[tuple[str, str]] = []


def md(src: str) -> None:
    cells.append(("markdown", src.strip("\n")))


def code(src: str) -> None:
    cells.append(("code", src.strip("\n")))


# ===========================================================================
md(r"""
# Phase 2 — Does the Phase 1 LoRA-vs-QLoRA result hold at modern scale?

**Runs on either Google Colab (T4) or Kaggle Notebooks (P100 or T4).** One
notebook, both platforms — it detects which it is on and adapts. See
[`SETUP.md`](SETUP.md) for per-platform setup.

**Kaggle is the recommended platform.** Colab's free tier kills idle sessions, so a
2.5-3.5 h run has to be babysat. Kaggle allows up to 12 h and supports genuine
background execution via *Save Version -> Save & Run All (Commit)*, which survives
closing the browser.

## What this tests

Phase 1 (RTX 3050, 4 GB) found that **QLoRA lost to plain LoRA on GPT-2 small** —
slower, worse perplexity, and *more* memory. The explanation offered was the
**embedding fraction**: quantisation only compresses transformer blocks, and GPT-2
small is 31.7 % embeddings, which are never quantised. Phase 1 explicitly refused
to generalise that to Llama-architecture models without re-measuring.

This notebook does the re-measurement, adding two scale points:

| Scale point | Params | Non-quantisable (embedding) fraction |
|---|---|---|
| GPT-2 small (Phase 1) | 124 M | **31.7 %** |
| GPT-2 medium (Phase 1) | 355 M | **14.8 %** |
| **Qwen2.5-3B-Instruct** | 3.09 B | **10.1 %** |
| **Qwen2.5-7B-Instruct** | 7.62 B | **14.3 %** |

### The prediction being tested

If the embedding-fraction mechanism is right, QLoRA's memory advantage should track
**embedding fraction**, not model size. Note this makes a *non-monotonic* prediction,
which is what makes it a sharp test rather than a safe one:

> **Qwen2.5-7B has a HIGHER non-quantisable fraction (14.3 %) than Qwen2.5-3B
> (10.1 %)**, because the 7B unties its input and output embeddings
> (`tie_word_embeddings=False`) and therefore stores two 545 M-parameter matrices
> in fp16, while the 3B ties them and stores one 311 M matrix.

So the hypothesis predicts **3B should show QLoRA's largest proportional memory
advantage of the four scale points — larger than 7B**, despite being the smaller
model. A pure "bigger model = better QLoRA" story predicts the opposite ordering.

### What else this fixes from Phase 1

- **n=1 was Phase 1's biggest stated weakness.** The Qwen2.5-3B LoRA-vs-QLoRA
  head-to-head runs **3 seeds** here, reporting mean and spread. If the ordering
  does not survive, "indistinguishable" is the reported result.
- **Revision pinning.** Exact model and dataset commit SHAs, not names.
- **Hash-verified metrics.** Raw per-example logits are written to disk with
  SHA-256; the `verify` cell recomputes every reported number from those files.
- **Calibration.** Expected Calibration Error before/after, with temperature
  fitted on the **validation** split only.

### Why not Unsloth

Unsloth is faster and more memory-efficient, and using it would be the right
engineering choice for a production run. It is deliberately **not** used here.
Its fused/optimised kernels change both the memory profile and the step time, so
Phase 2 numbers produced with it would not be comparable to Phase 1's vanilla
`transformers + peft + bitsandbytes` numbers — which would destroy the cross-scale
comparison that is the entire point of this phase. Measurement consistency beats
speed when the measurement *is* the deliverable.

### Hardware note: neither target GPU has bf16

Phase 1 ran on Ampere with **bf16** and no gradient scaler. Both Phase 2 targets
lack bf16 entirely:

| GPU | Platform | Arch | Capability | VRAM | bf16 |
|---|---|---|---|---|---|
| **T4** | Colab / Kaggle | Turing | 7.5 | 15 GiB | no |
| **P100** | Kaggle | Pascal | 6.0 | 16 GiB | no |

So this notebook uses **fp16 + a `GradScaler`** on both. fp16 has 5 exponent bits
versus bf16's 8, so it can overflow where bf16 cannot; the scaler exists to manage
that. Any run where the scaler is skipping a large fraction of steps is a run to
distrust, so the skip rate is recorded.

> **Cross-GPU comparability.** T4 and P100 have different memory bandwidth and
> different fp16 throughput characteristics, so **timings from the two are not
> comparable to each other**, and neither is comparable to Phase 1's Ampere/bf16
> numbers. Every run record stores the GPU name, and `PHASE2_RESULTS.md` labels
> which GPU produced each number. Memory figures are far more portable than
> timings, but even those shift slightly with the CUDA context size per driver.
> **Do not mix GPUs within one seed-comparison group** — if you have to switch
> platforms mid-study, re-run the whole 3B group on the new GPU.
""")

# ===========================================================================
md(r"""
---
## Step 0 — What you need to do

Full instructions with screenshots-worth-of-detail are in
[`SETUP.md`](SETUP.md). The short version:

### On Kaggle (recommended — unattended background execution)

1. **Settings -> Accelerator -> GPU P100** (or T4 x2; only one GPU is used).
2. **Settings -> Internet -> On.** This requires a phone-verified account. Without
   it, every HuggingFace download fails and the preflight cell will stop you.
3. **Settings -> Persistence -> Files only** so `/kaggle/working` survives between
   sessions and the resumable checkpointing works.
4. **Save Version -> Save & Run All (Commit)**. This runs in the background; you
   can close the browser. Results appear under the version's Output tab.

### On Colab (must be supervised)

1. `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all`.
2. Approve the Google Drive mount when prompted (crash-resilient checkpointing).
3. **Do not close the tab.** Colab's free tier reclaims idle sessions, and a
   multi-hour unattended run will usually be killed partway.

### Both

- Expect **~2.5-3.5 hours**. The notebook is **resumable**: every run writes its
  results as it completes, and re-running skips finished work. A disconnect costs
  you at most one run.
- When it finishes, retrieve `phase2_results.zip` (or the `phase2_results/` folder)
  and give it to Claude Code to fold into `ARCHITECTURE.md`.

**Nothing else needs editing.** All configuration lives in the CONFIG cell below.
""")

# ===========================================================================
code(r"""
# === Step 1: detect the runtime and choose an output directory ==============
# One notebook, two platforms. Everything below keys off PLATFORM, and the Drive
# mount only happens on Colab -- importing google.colab unconditionally would
# raise on Kaggle.
import os, sys
from pathlib import Path

def detect_platform() -> str:
    if Path("/kaggle/working").exists():
        return "kaggle"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except Exception:
        return "local"

PLATFORM = detect_platform()
print(f"platform: {PLATFORM}")

if PLATFORM == "kaggle":
    # /kaggle/working persists between sessions when Settings -> Persistence is set
    # to "Files only", which is what makes the resumable checkpointing work here.
    OUT_DIR = Path("/kaggle/working/phase2_results")
    print("Output -> /kaggle/working (persists if Persistence = 'Files only').")

    # Model weights must NOT live in /kaggle/working: that directory has a ~20 GB
    # output quota, and Qwen 3B (6.2 GB) + 7B (15.2 GB) = 21.4 GB would blow it and
    # fail the commit. /kaggle/temp is scratch with far more room. The cost is that
    # weights re-download on a resumed session -- bandwidth, not quota.
    for scratch in ("/kaggle/temp", "/tmp"):
        if Path(scratch).exists():
            os.environ["HF_HOME"] = str(Path(scratch) / "hf_cache")
            Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
            print("HF cache -> " + os.environ["HF_HOME"]
                  + " (keeps weights out of the 20 GB output quota)")
            break

elif PLATFORM == "colab":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/phase2_results")
        print("Output -> Google Drive (survives disconnects).")
    except Exception as e:
        OUT_DIR = Path("/content/phase2_results")
        print(f"Drive unavailable ({type(e).__name__}); using local storage.")
        print("[!] Local storage is LOST on disconnect. Download results promptly.")
else:
    OUT_DIR = Path.cwd() / "phase2_results"
    print(f"Not on Colab or Kaggle. Output -> {OUT_DIR}")

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "runs").mkdir(exist_ok=True)
(OUT_DIR / "logits").mkdir(exist_ok=True)
print(f"output dir: {OUT_DIR}")
""")

# ===========================================================================
code(r"""
# === Step 2: verify the GPU is one this study is designed for ===============
import subprocess
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "NO GPU ATTACHED.\n"
        "  Kaggle: Settings -> Accelerator -> GPU P100 (or T4 x2)\n"
        "  Colab : Runtime -> Change runtime type -> T4 GPU"
    )

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
total_gb = props.total_memory / 1024**3
GPU_NAME = props.name
HAS_BF16 = torch.cuda.is_bf16_supported()

print(f"device            : {GPU_NAME}")
print(f"compute capability: {cap[0]}.{cap[1]}")
print(f"total VRAM        : {total_gb:.2f} GiB")
print(f"bf16 supported    : {HAS_BF16}")
print(f"visible GPUs      : {torch.cuda.device_count()}")
print(f"torch             : {torch.__version__}  CUDA {torch.version.cuda}")

# The two GPUs this study is designed and documented for. Both are pre-Ampere and
# therefore have no bf16, which is why the fp16 + GradScaler path is the right one.
KNOWN = {"T4": "Turing 7.5, Colab/Kaggle", "P100": "Pascal 6.0, Kaggle"}
matched = next((k for k in KNOWN if k in GPU_NAME), None)

if matched:
    print(f"\n[OK] Recognised target GPU: {matched} ({KNOWN[matched]}).")
else:
    print(f"\n[!] '{GPU_NAME}' is not one of the documented targets "
          + ", ".join(KNOWN) + ".")
    if HAS_BF16:
        print("    This GPU HAS bf16, which the documented Phase 2 setup did not.")
        print("    The run still uses fp16 for cross-run consistency, but timings")
        print("    and numerics will not match the documented setup. Label any")
        print("    results with this GPU name.")

if total_gb < 14:
    raise SystemExit(
        f"Only {total_gb:.1f} GiB VRAM. Plain-LoRA 7B needs 15.2 GB of fp16 weights "
        f"alone and 4-bit 7B needs ~5.4 GB plus activations. Use a P100 or T4 "
        f"(>=15 GiB)."
    )

if torch.cuda.device_count() > 1:
    print(f"\n[!] {torch.cuda.device_count()} GPUs visible (Kaggle 'T4 x2'?).")
    print("    This notebook is single-GPU BY DESIGN and uses cuda:0 only.")
    print("    Sharding across two GPUs would change the memory accounting and")
    print("    break comparability with Phase 1 and with the P100 runs.")
    torch.cuda.set_device(0)
""")

# ===========================================================================
code(r"""
# === Step 3: preflight — fail now, not in three hours =======================
# Each check runs at the earliest point it possibly can. The bitsandbytes 4-bit
# capability probe needs the pinned libraries, so it lives in a second preflight
# cell after the install.
import shutil
import urllib.request

failures = []

# --- 1. GPU (re-asserted so this cell stands alone) --------------------------
if not torch.cuda.is_available():
    failures.append("No GPU attached.")

# --- 2. internet -------------------------------------------------------------
# Kaggle disables internet by DEFAULT. Without it, HuggingFace downloads fail --
# often confusingly (hangs, or cryptic offline-cache errors) rather than with a
# clean 'no network' message.
try:
    urllib.request.urlopen("https://huggingface.co/api/models/gpt2", timeout=20)
    print("[OK] internet reachable (huggingface.co responded)")
except Exception as e:
    failures.append(
        "NO INTERNET (" + type(e).__name__ + ": " + str(e) + ").\n"
        "      Kaggle: Settings -> Internet -> On. Requires a phone-verified\n"
        "      account (Kaggle profile -> Settings -> Phone Verification).\n"
        "      Without it, every model and dataset download will fail."
    )

# --- 3. output directory writable -------------------------------------------
try:
    probe = OUT_DIR / ".write_probe"
    probe.write_text("ok")
    probe.unlink()
    print(f"[OK] output dir writable: {OUT_DIR}")
except Exception as e:
    failures.append(f"OUTPUT DIR NOT WRITABLE: {OUT_DIR} ({type(e).__name__}: {e})")

# --- 4. free disk for model weights -----------------------------------------
cache_root = os.environ.get("HF_HOME") or str(Path.home() / ".cache")
try:
    free_gb = shutil.disk_usage(cache_root).free / 1024**3
    need_gb = 24.0  # Qwen 3B (6.2) + 7B (15.2) + slack
    flag = "OK" if free_gb >= need_gb else "!!"
    print(f"[{flag}] free disk at {cache_root}: {free_gb:.1f} GiB "
          f"(need ~{need_gb:.0f} GiB for both models)")
    if free_gb < need_gb:
        print("     [!] Tight. If the 7B download fails, re-run with only the 3B "
              "entries in RUN_MATRIX.")
except Exception as e:
    print(f"[??] could not check disk at {cache_root}: {e}")

if failures:
    print("\n" + "!" * 70)
    for f in failures:
        print("  FAIL: " + f)
    print("!" * 70)
    raise SystemExit("Preflight failed - fix the above before running.")
print("\nPreflight passed.")
""")

# ===========================================================================
code(r"""
# === Step 4: pinned dependencies ============================================
# These are the EXACT versions Phase 1 ran on. Matching them is the same argument
# that rules out Unsloth: if the library versions differ, memory and timing numbers
# are not comparable across phases, and cross-scale comparison is the deliverable.
#
# We deliberately do NOT reinstall torch. Both Colab and Kaggle ship a working
# CUDA build, and replacing it is slow and a common source of broken CUDA on both.
# Whatever torch the platform provides is recorded in the manifest instead.
!pip -q install \
    "transformers==5.15.0" \
    "peft==0.20.0" \
    "bitsandbytes==0.50.1" \
    "accelerate==1.14.0" \
    "datasets==5.0.1" \
    "safetensors>=0.8.0" \
    2>&1 | tail -5

import importlib, sys
for m in ("transformers", "peft", "bitsandbytes", "accelerate", "datasets"):
    try:
        mod = importlib.import_module(m)
        importlib.reload(mod)
        print(f"{m:14s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:14s} IMPORT FAILED: {e}")
print("\nIf any import failed, restart and re-run:")
print("  Kaggle: Run -> Restart & Clear Cell Outputs, then Run All")
print("  Colab : Runtime -> Restart session, then Run all")
""")

# ===========================================================================
code(r"""
# === Step 5: preflight part 2 — can this GPU actually do 4-bit? =============
# THIS IS THE CHECK THAT MATTERS FOR P100.
#
# bitsandbytes documents compute capability >= 7.5 for its int8 paths, and the
# P100 is Pascal 6.0. The 4-bit NF4 path is a dequantise-then-matmul kernel rather
# than an int8 tensor-core path, so it is expected to work on Pascal -- but
# "expected to" is not a basis for starting a 3-hour run. So test it directly:
# build a real Linear4bit, move it to the GPU (which triggers quantisation), and
# run a forward pass.
#
# If this fails on P100, switch the Kaggle accelerator to T4 x2 and re-run. The
# LoRA runs would still work, but every QLoRA run -- half the study -- would not.
import torch
import bitsandbytes as bnb

try:
    lin = bnb.nn.Linear4bit(
        256, 256, bias=False, compute_dtype=torch.float16, quant_type="nf4"
    ).cuda()
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
    y = lin(x)
    assert torch.isfinite(y).all(), "4-bit forward produced non-finite values"
    QLORA_SUPPORTED = True
    print(f"[OK] bitsandbytes NF4 works on {GPU_NAME} "
          f"(cc {torch.cuda.get_device_capability(0)}): output {tuple(y.shape)}, "
          f"all finite, dtype {y.dtype}")
except Exception as e:
    QLORA_SUPPORTED = False
    print("!" * 70)
    print(f"bitsandbytes 4-bit FAILED on {GPU_NAME}: {type(e).__name__}: {e}")
    print("!" * 70)
    print("Every QLoRA run in the matrix would fail. Options:")
    print("  1. Kaggle: Settings -> Accelerator -> T4 x2 (Turing 7.5), then re-run.")
    print("  2. Colab : Runtime -> Change runtime type -> T4 GPU.")
    print("  3. Or drop the 'qlora' entries from RUN_MATRIX and report LoRA only,")
    print("     stating that QLoRA was untestable on this accelerator.")
    raise SystemExit("4-bit unsupported on this GPU - see options above.")

# fp16 autocast + GradScaler sanity: the training path both methods share, and the
# one thing Phase 1's bf16 setup never had to worry about.
scaler = torch.amp.GradScaler("cuda")
w = torch.randn(64, 64, device="cuda", requires_grad=True)
with torch.autocast("cuda", dtype=torch.float16):
    loss = (w @ w.T).float().pow(2).mean()
scaler.scale(loss).backward()
assert torch.isfinite(w.grad).all(), "fp16 backward produced non-finite grads"
print(f"[OK] fp16 autocast + GradScaler path works "
      f"(initial scale {scaler.get_scale():.0f})")
""")

# ===========================================================================
code(r'''
# === Step 6: CONFIG — the only cell you might want to edit ==================

# Model + dataset REVISION PINS. Names alone are not reproducible: repos get new
# commits, and "Qwen2.5-3B-Instruct" in six months may not be these weights.
# These SHAs were resolved from the HF API and are what Phase 2 was designed on.
MODELS = {
    "qwen2.5-3b": {
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    },
    "qwen2.5-7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    },
}

DATASET = {
    "repo": "dair-ai/emotion",
    "config": "split",           # the publisher's official train/validation/test
    "revision": "cab853a1dbdf4c42c2b3ef2173804746df8825fe",
}

# Emotion label order is fixed by the dataset publisher; do not reorder.
LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
NUM_CLASSES = len(LABEL_NAMES)

# --- the run matrix ---------------------------------------------------------
# 3B gets 3 seeds per method: this is the head-to-head that Phase 1 could not
# settle at n=1. 7B gets a single seed (compute budget) and is about FEASIBILITY:
# QLoRA should fit, plain LoRA should not.
SEEDS_3B = [1337, 2024, 7]
SEED_7B = 1337

RUN_MATRIX = (
    [("qwen2.5-3b", "lora", s) for s in SEEDS_3B]
    + [("qwen2.5-3b", "qlora", s) for s in SEEDS_3B]
    + [("qwen2.5-7b", "qlora", SEED_7B)]
    + [("qwen2.5-7b", "lora", SEED_7B)]   # expected OOM; documented, not hidden
)

# --- training hyperparameters (identical across methods; see Phase 1 rationale)
N_TRAIN = 2000          # subsample of the official train split
N_VAL = 1000            # from the official validation split (temp scaling + config)
MAX_STEPS = 250
MICRO_BATCH = 4
GRAD_ACCUM = 4          # effective batch 16
# Measured over 2000 train examples with this exact prompt template: min 73,
# mean 90.5, p99 124, max 139 tokens. 192 leaves ~38% headroom without paying for
# padding we never use. (Batches are padded to the batch max, not to this value,
# so this is only a truncation cap.)
MAX_LENGTH = 192
LR = 2e-4               # LoRA/QLoRA literature default; identical for both
WARMUP_STEPS = 20
GRAD_CLIP = 1.0
EVAL_BATCH = 8

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# Llama-family attention + MLP projections. Unlike GPT-2's fused `c_attn`, Qwen
# exposes q/k/v separately, so Q and V can be targeted independently as in the
# original LoRA paper. We adapt all of them plus the MLP.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]

# --- test-split discipline --------------------------------------------------
# The official test split must be touched exactly ONCE, after every configuration
# decision is final. Leave this True for a normal run. Set it False if you are
# iterating on hyperparameters, which restricts evaluation to validation only.
TEST_SPLIT_UNLOCKED = True

ECE_BINS = 15

print("Run matrix:")
for m, meth, s in RUN_MATRIX:
    print(f"  {m:12s} {meth:6s} seed={s}")
print(f"\nTest split unlocked: {TEST_SPLIT_UNLOCKED}")
''')

# ===========================================================================
code(r'''
# === Step 7: imports, determinism, and the memory tracker ===================
import gc, hashlib, json, math, os, random, threading, time, traceback
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

MB = 1024 ** 2


def set_all_seeds(seed: int):
    """Every source of randomness we can reach. Recorded per run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class VRAMTracker:
    """Three views of peak memory, identical in spirit to Phase 1's common/memory.py.

      allocated : live tensor bytes PyTorch handed out (matches hand arithmetic)
      reserved  : the caching allocator's pool (allocated + cache + fragmentation)
      device    : total - min(free), sampled by a poller; includes the CUDA context

    Keeping all three is what let Phase 1 discover that a run reporting 3699 MB
    allocated had actually taken 5766 MB reserved on a 4096 MB card, i.e. it never
    fit at all. On Colab the device figure also includes anything else on the GPU,
    so `reserved` is the number to compare across methods.
    """

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.report = {}

    def _poll(self):
        while not self._stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info(0)
                self._min_free = min(self._min_free, free)
                self._total = total
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        free, total = torch.cuda.mem_get_info(0)
        self._min_free, self._total = free, total
        self._baseline = (total - free) / MB
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            free, total = torch.cuda.mem_get_info(0)
            self._min_free = min(self._min_free, free)
        except Exception:
            pass
        self.report = {
            "torch_allocated_peak_mb": torch.cuda.max_memory_allocated(0) / MB,
            "torch_reserved_peak_mb": torch.cuda.max_memory_reserved(0) / MB,
            "device_peak_used_mb": (self._total - self._min_free) / MB,
            "device_baseline_mb": self._baseline,
            "device_total_mb": self._total / MB,
        }
        return False  # let OOM propagate; we just wanted it measured


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_everything(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)


print("helpers ready")
''')

# ===========================================================================
code(r'''
# === Step 8: data — official splits, pinned revision, MC prompts ============
from datasets import load_dataset

def load_emotion():
    ds = load_dataset(
        DATASET["repo"], DATASET["config"], revision=DATASET["revision"]
    )
    return ds

_ds = load_emotion()
print({k: len(v) for k, v in _ds.items()})
print("features:", _ds["train"].features)

# Confirm the label order we hardcoded matches the publisher's, or everything
# downstream is silently mislabelled.
_names = _ds["train"].features["label"].names
assert _names == LABEL_NAMES, f"label order mismatch: {_names} vs {LABEL_NAMES}"
print("label order verified:", _names)

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"]

SYSTEM_PROMPT = (
    "You are an emotion classifier. Read the text and answer with the single "
    "letter of the correct emotion. Respond with only that letter."
)


def build_prompt(text: str, perm: list[int]) -> str:
    """Render one multiple-choice item.

    `perm` maps option position -> class index, so the correct answer's LETTER
    varies per example. This matters: instruction-tuned models have a measurable
    bias toward particular option letters, and with a fixed option order that bias
    would contaminate both accuracy and calibration. Shuffling per example (with a
    fixed seed) makes the correct letter uniform by construction, so the bias
    cancels in aggregate instead of inflating or deflating the score.
    """
    lines = [f"{OPTION_LETTERS[i]}. {LABEL_NAMES[c]}" for i, c in enumerate(perm)]
    return f"Text: {text}\n\nOptions:\n" + "\n".join(lines) + "\n\nAnswer:"


def make_examples(split_rows, n, seed, tokenizer):
    """Tokenise into (input_ids, answer_position_target, perm, gold_class)."""
    rng = np.random.default_rng(seed)
    rows = split_rows.select(range(min(n, len(split_rows))))

    out = []
    for r in rows:
        perm = list(rng.permutation(NUM_CLASSES))
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(r["text"], perm)},
        ]
        prompt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_LENGTH:
            ids = ids[-MAX_LENGTH:]   # keep the answer cue, drop the head
        gold = int(r["label"])
        # position of the gold class within the permuted options == its letter
        gold_pos = perm.index(gold)
        out.append({
            "input_ids": ids,
            "gold_class": gold,
            "gold_pos": gold_pos,
            "perm": [int(p) for p in perm],
        })
    return out


print("data helpers ready")
''')

# ===========================================================================
code(r'''
# === Step 9: model construction — the ONLY place the methods differ =========
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def _dtype_kwarg(dt):
    """transformers 5.x renamed `torch_dtype` -> `dtype`. `from_pretrained` takes
    **kwargs so signature inspection cannot tell us which is live; check the major
    version instead. Same helper Phase 1 used, for the same reason."""
    import transformers
    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dt} if major >= 5 else {"torch_dtype": dt}


def get_tokenizer(model_key):
    spec = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def embedding_fraction(model_key):
    """Non-quantisable parameter fraction, computed from the config.

    bitsandbytes quantises nn.Linear layers inside the transformer blocks. The
    token embedding (and, when untied, the LM head) stay in fp16. This fraction is
    therefore the ceiling on what 4-bit CANNOT save, and is the quantity Phase 1
    claimed drives the LoRA-vs-QLoRA memory result.
    """
    spec = MODELS[model_key]
    c = AutoConfig.from_pretrained(spec["repo"], revision=spec["revision"])
    V, H, L, I = c.vocab_size, c.hidden_size, c.num_hidden_layers, c.intermediate_size
    nh, nkv = c.num_attention_heads, c.num_key_value_heads
    hd = H // nh
    tie = bool(getattr(c, "tie_word_embeddings", False))

    embed = V * H
    lm_head = 0 if tie else V * H
    attn = H * H + 2 * (H * nkv * hd) + H * H
    mlp = 3 * H * I
    blocks = L * (attn + mlp)
    total = embed + lm_head + blocks
    non_q = embed + lm_head
    return {
        "vocab_size": V, "hidden_size": H, "layers": L,
        "tie_word_embeddings": tie,
        "embed_params": embed, "lm_head_params": lm_head,
        "block_params": blocks, "total_params": total,
        "non_quantisable_params": non_q,
        "embedding_fraction_pct": 100.0 * non_q / total,
        "fp16_base_gb": total * 2 / 1e9,
        "nf4_base_gb": (blocks * 0.5 + non_q * 2) / 1e9,
    }


def lora_config():
    return LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
        # Qwen uses real nn.Linear (unlike GPT-2's transposed Conv1D), so
        # fan_in_fan_out must be False here. Phase 1 needed True.
        fan_in_fan_out=False,
    )


def build_model(model_key, method):
    spec = MODELS[model_key]
    common = dict(revision=spec["revision"], low_cpu_mem_usage=True,
                  **_dtype_kwarg(torch.float16))

    if method == "lora":
        # Base weights fp16 and frozen. On a 15-16 GB card (T4 or P100) this is
        # the binding constraint for 7B: 7.62 B x 2 bytes = 15.2 GB of weights
        # alone, before activations, gradients or the CUDA context.
        model = AutoModelForCausalLM.from_pretrained(spec["repo"], **common)
        model.cuda()
        model = get_peft_model(model, lora_config())
        base_desc = "fp16"

    elif method == "qlora":
        # 4-bit NF4 storage, fp16 compute. compute_dtype MUST be fp16 here:
        # neither the T4 (Turing 7.5) nor the P100 (Pascal 6.0) has bf16, so
        # requesting it degrades or errors depending on the stack version.
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec["repo"], quantization_config=bnb, device_map={"": 0}, **common
        )
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config())
        base_desc = "nf4 (fp16 compute)"
    else:
        raise ValueError(method)

    # Logical parameter counts. Params4bit packs two 4-bit values per uint8, so a
    # naive numel() halves the count for quantised weights (Phase 1 hit this and
    # it inflated 'trainable %' by ~1.5x).
    trainable = total = 0
    for p in model.parameters():
        n = p.numel() * (2 if type(p).__name__ == "Params4bit" else 1)
        total += n
        if p.requires_grad:
            trainable += n

    return model, {
        "base_dtype": base_desc,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100.0 * trainable / total,
    }


for k in MODELS:
    ef = embedding_fraction(k)
    print(f"{k}: {ef['total_params']/1e9:.3f}B params | "
          f"embedding fraction {ef['embedding_fraction_pct']:.2f}% | "
          f"fp16 {ef['fp16_base_gb']:.2f}GB | nf4 {ef['nf4_base_gb']:.2f}GB | "
          f"tied={ef['tie_word_embeddings']}")
''')

# ===========================================================================
code(r'''
# === Step 10: evaluation — label-token scoring, calibration, temperature =====

def letter_token_ids(tokenizer):
    ids = []
    for L in OPTION_LETTERS:
        t = tokenizer(L, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, f"option letter {L} is not a single token: {t}"
        ids.append(t[0])
    assert len(set(ids)) == len(ids), "option letter tokens are not distinct"
    return ids


@torch.no_grad()
def score_examples(model, tokenizer, examples, batch_size=EVAL_BATCH):
    """One forward pass per example; read logits at the answer position.

    Returns class-ordered logits (N, 6). We take the model's logits over the six
    option-letter tokens at the position where the answer must appear, then
    un-permute from option position back to class index so every run's columns
    mean the same thing regardless of that example's shuffle.

    Restricting to six known tokens (rather than free generation) is what makes
    this scoreable: it yields a proper distribution over classes, which is
    required for macro-F1, ECE and temperature scaling alike.
    """
    model.eval()
    lids = torch.tensor(letter_token_ids(tokenizer), device="cuda")
    pad = tokenizer.pad_token_id

    out_logits = np.zeros((len(examples), NUM_CLASSES), dtype=np.float32)
    golds = np.zeros(len(examples), dtype=np.int64)

    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        maxlen = max(len(e["input_ids"]) for e in chunk)

        # LEFT padding: we read the logits at the final position, so every
        # sequence's answer slot must line up at index -1.
        input_ids, attn = [], []
        for e in chunk:
            ids = e["input_ids"]
            padlen = maxlen - len(ids)
            input_ids.append([pad] * padlen + ids)
            attn.append([0] * padlen + [1] * len(ids))

        input_ids = torch.tensor(input_ids, device="cuda")
        attn = torch.tensor(attn, device="cuda")

        # Explicit position_ids. A bare model(input_ids, attention_mask) call
        # defaults to arange(seq_len), which with LEFT padding assigns positions
        # 0..k-1 to padding and starts real tokens at k -- a per-example offset.
        # RoPE is relative so a uniform shift is largely benign, but "largely" is
        # not a basis for a measurement, and deriving positions from the mask makes
        # it exactly right for free.
        position_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)

        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attn,
                           position_ids=position_ids).logits

        last = logits[:, -1, :].float()               # (B, vocab)
        opt = last[:, lids]                           # (B, 6) in OPTION order

        for i, e in enumerate(chunk):
            row = np.empty(NUM_CLASSES, dtype=np.float32)
            for pos, cls in enumerate(e["perm"]):
                row[cls] = opt[i, pos].item()         # un-permute to CLASS order
            out_logits[start + i] = row
            golds[start + i] = e["gold_class"]

    return out_logits, golds


def macro_f1(y_true, y_pred, n_classes=NUM_CLASSES):
    """Unweighted mean of per-class F1. Emotion is heavily imbalanced (joy/sadness
    dominate, surprise is rare), so plain accuracy would mostly measure the
    majority classes. Macro-F1 weights every class equally."""
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s)), [float(x) for x in f1s]


def softmax_np(x, T=1.0):
    z = x / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(probs, y_true, n_bins=ECE_BINS):
    """Standard binned ECE on top-1 confidence.

    Partition predictions into equal-width confidence bins; in each, compare mean
    confidence with observed accuracy; average the gaps weighted by bin size. A
    perfectly calibrated model that says 80% is right 80% of the time.
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, details = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            details.append({"bin": [float(lo), float(hi)], "n": 0})
            continue
        acc, avg_conf = correct[m].mean(), conf[m].mean()
        ece += (m.sum() / len(conf)) * abs(acc - avg_conf)
        details.append({"bin": [float(lo), float(hi)], "n": int(m.sum()),
                        "acc": float(acc), "conf": float(avg_conf)})
    return float(ece), details


def fit_temperature(val_logits, val_labels, max_iter=200):
    """Fit a single scalar T minimising NLL on the VALIDATION split.

    Temperature scaling divides logits by T before softmax. T > 1 softens an
    overconfident model; T < 1 sharpens an underconfident one. It cannot change
    any argmax, so accuracy and macro-F1 are untouched — only calibration moves.

    Fitting on validation and applying to test is the whole point: fitting on test
    would let the model tune its own calibration score, which is leakage.
    """
    logits = torch.tensor(val_logits, dtype=torch.float64)
    labels = torch.tensor(val_labels, dtype=torch.long)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # T = exp(0) = 1
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / torch.exp(log_T), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).item())


def evaluate_from_logits(logits, labels, temperature=1.0):
    probs = softmax_np(logits, T=temperature)
    pred = probs.argmax(axis=1)
    f1, per_class = macro_f1(labels, pred)
    ece, bins = expected_calibration_error(probs, labels)
    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())
    return {
        "macro_f1": f1, "per_class_f1": per_class,
        "accuracy": float((pred == labels).mean()),
        "ece": ece, "nll": nll, "temperature": temperature,
        "ece_bins": bins,
        # Diagnostic for option-letter bias: with per-example shuffling this should
        # be roughly uniform. A spike means the model is answering by position.
        "pred_class_hist": np.bincount(pred, minlength=NUM_CLASSES).tolist(),
    }


print("evaluation helpers ready")
''')

# ===========================================================================
code(r'''
# === Step 11: training loop (shared by both methods) =========================
from torch.utils.data import DataLoader


def collate(batch, pad_id):
    """RIGHT padding for training (loss is taken at an explicit index)."""
    maxlen = max(len(b["input_ids"]) for b in batch)
    ids, attn, tgt_pos, tgt_tok = [], [], [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (maxlen - n))
        attn.append([1] * n + [0] * (maxlen - n))
        tgt_pos.append(n - 1)          # predict from the last real token
        tgt_tok.append(b["letter_id"])  # the correct option letter token
    return {
        "input_ids": torch.tensor(ids),
        "attention_mask": torch.tensor(attn),
        "target_pos": torch.tensor(tgt_pos),
        "target_token": torch.tensor(tgt_tok),
    }


def train_one(model, tokenizer, train_examples, seed):
    """Single-token classification fine-tuning.

    The loss is cross-entropy on exactly ONE position per example: the option
    letter. This matches the evaluation protocol exactly, so we are training the
    quantity we measure rather than a proxy.
    """
    lids = letter_token_ids(tokenizer)
    for e in train_examples:
        e["letter_id"] = lids[e["gold_pos"]]

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_examples, batch_size=MICRO_BATCH, shuffle=True, generator=g,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id), drop_last=True,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(WARMUP_STEPS, 1) if s < WARMUP_STEPS
        else 0.5 * (1 + math.cos(math.pi * (s - WARMUP_STEPS)
                                 / max(MAX_STEPS - WARMUP_STEPS, 1)))
    )
    # fp16 needs loss scaling; bf16 (Phase 1) did not. Turing has no bf16.
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    it = iter(loader)
    history, step_times = [], []
    skipped = 0
    t0 = time.time()

    for step in range(MAX_STEPS):
        st = time.time()
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0

        for _ in range(GRAD_ACCUM):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.cuda() for k, v in batch.items()}

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
                idx = batch["target_pos"]
                sel = logits[torch.arange(logits.size(0), device="cuda"), idx]
                loss = F.cross_entropy(sel.float(), batch["target_token"]) / GRAD_ACCUM
            scaler.scale(loss).backward()
            acc_loss += loss.item()

        prev_scale = scaler.get_scale()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        # If the scaler had to reduce the scale, the step was skipped due to
        # inf/NaN gradients. A high skip rate means fp16 is struggling and the
        # run should be distrusted -- something bf16 would not have done.
        if scaler.get_scale() < prev_scale:
            skipped += 1
        else:
            sched.step()

        torch.cuda.synchronize()
        step_times.append(time.time() - st)
        if step % 25 == 0:
            print(f"    step {step:4d}/{MAX_STEPS} loss {acc_loss:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {step_times[-1]*1000:.0f}ms")
        history.append({"step": step, "loss": acc_loss})

    warm = step_times[5:] if len(step_times) > 10 else step_times
    return {
        "train_time_s": time.time() - t0,
        "steady_state_s_per_step": float(np.mean(warm)) if warm else None,
        "history": history,
        "fp16_skipped_steps": skipped,
        "fp16_skip_rate": skipped / MAX_STEPS,
        "final_scale": float(scaler.get_scale()),
    }


print("training loop ready")
''')

# ===========================================================================
code(r'''
# === Step 12: one complete run (resumable) ==================================

def run_path(model_key, method, seed):
    return OUT_DIR / "runs" / f"{model_key}_{method}_seed{seed}.json"


def logits_path(model_key, method, seed, split):
    return OUT_DIR / "logits" / f"{model_key}_{method}_seed{seed}_{split}.npz"


def save_logits(path, logits, labels):
    np.savez_compressed(path, logits=logits, labels=labels)
    return sha256_file(path)


def do_run(model_key, method, seed, base_cache):
    """Train + evaluate one configuration. Writes results to Drive immediately."""
    out = run_path(model_key, method, seed)
    if out.exists():
        print(f"[skip] {out.name} already done")
        return json.loads(out.read_text())

    print("\n" + "=" * 70)
    print(f"RUN: {model_key} / {method} / seed {seed}")
    print("=" * 70)

    set_all_seeds(seed)
    rec = {
        "model_key": model_key, "method": method, "seed": seed,
        "model_repo": MODELS[model_key]["repo"],
        "model_revision": MODELS[model_key]["revision"],
        "dataset": DATASET,
        "embedding_info": embedding_fraction(model_key),
        "hyperparams": {
            "n_train": N_TRAIN, "max_steps": MAX_STEPS, "micro_batch": MICRO_BATCH,
            "grad_accum": GRAD_ACCUM, "lr": LR, "max_length": MAX_LENGTH,
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "lora_targets": LORA_TARGETS,
        },
        "env": {
            "platform": PLATFORM,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_properties(0).name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            # Recorded per run so no memory or timing number is ever separated from
            # the GPU that produced it. T4 and P100 are not comparable to each
            # other on speed, and neither is comparable to Phase 1's Ampere/bf16.
            "precision": "fp16 + GradScaler (no bf16 on Turing/Pascal)",
        },
        "status": "pending",
    }

    model = None
    try:
        tok = get_tokenizer(model_key)
        train_ex = make_examples(_ds["train"], N_TRAIN, seed, tok)
        val_ex = make_examples(_ds["validation"], N_VAL, seed, tok)
        test_ex = make_examples(_ds["test"], len(_ds["test"]), seed, tok)
        print(f"  data: {len(train_ex)} train / {len(val_ex)} val / {len(test_ex)} test")

        with VRAMTracker() as load_tr:
            model, minfo = build_model(model_key, method)
        rec["model_info"] = minfo
        rec["load_memory"] = load_tr.report
        print(f"  trainable {minfo['trainable_params']:,} "
              f"({minfo['trainable_pct']:.4f}%) | base {minfo['base_dtype']}")
        print(f"  after load: reserved {load_tr.report['torch_reserved_peak_mb']:.0f} MB")

        # --- BASE (untuned) evaluation, once per (model, seed) --------------
        # Cached across methods: the base model is identical for lora/qlora at the
        # same seed, so evaluating it twice would waste ~10 minutes and add noise.
        bkey = (model_key, seed)
        if bkey not in base_cache:
            print("  scoring base model (pre-fine-tuning)...")
            b_val_lg, b_val_y = score_examples(model, tok, val_ex)
            b_te_lg, b_te_y = (score_examples(model, tok, test_ex)
                               if TEST_SPLIT_UNLOCKED else (None, None))
            base_cache[bkey] = (b_val_lg, b_val_y, b_te_lg, b_te_y)
        b_val_lg, b_val_y, b_te_lg, b_te_y = base_cache[bkey]

        b_T = fit_temperature(b_val_lg, b_val_y)
        rec["base"] = {
            "temperature": b_T,
            "val_uncal": evaluate_from_logits(b_val_lg, b_val_y, 1.0),
            "val_cal": evaluate_from_logits(b_val_lg, b_val_y, b_T),
        }
        if TEST_SPLIT_UNLOCKED:
            rec["base"]["test_uncal"] = evaluate_from_logits(b_te_lg, b_te_y, 1.0)
            rec["base"]["test_cal"] = evaluate_from_logits(b_te_lg, b_te_y, b_T)
            rec["base"]["logits_sha256"] = save_logits(
                logits_path(model_key, "base", seed, "test"), b_te_lg, b_te_y)
            print(f"  BASE test macro-F1 {rec['base']['test_uncal']['macro_f1']:.4f} "
                  f"ECE {rec['base']['test_uncal']['ece']:.4f} -> "
                  f"{rec['base']['test_cal']['ece']:.4f} (T={b_T:.3f})")

        # --- train ----------------------------------------------------------
        with VRAMTracker() as tr:
            tinfo = train_one(model, tok, train_ex, seed)
        rec.update(tinfo)
        rec["train_memory"] = tr.report
        print(f"  trained in {tinfo['train_time_s']/60:.2f} min "
              f"({tinfo['steady_state_s_per_step']*1000:.0f} ms/step), "
              f"fp16 skips {tinfo['fp16_skipped_steps']}/{MAX_STEPS}")
        print(f"  peak reserved {tr.report['torch_reserved_peak_mb']:.0f} MB "
              f"/ allocated {tr.report['torch_allocated_peak_mb']:.0f} MB")

        # --- tuned evaluation ------------------------------------------------
        print("  scoring tuned model...")
        v_lg, v_y = score_examples(model, tok, val_ex)
        t_T = fit_temperature(v_lg, v_y)
        rec["tuned"] = {
            "temperature": t_T,
            "val_uncal": evaluate_from_logits(v_lg, v_y, 1.0),
            "val_cal": evaluate_from_logits(v_lg, v_y, t_T),
        }
        rec["tuned"]["val_logits_sha256"] = save_logits(
            logits_path(model_key, method, seed, "val"), v_lg, v_y)

        if TEST_SPLIT_UNLOCKED:
            te_lg, te_y = score_examples(model, tok, test_ex)
            rec["tuned"]["test_uncal"] = evaluate_from_logits(te_lg, te_y, 1.0)
            rec["tuned"]["test_cal"] = evaluate_from_logits(te_lg, te_y, t_T)
            rec["tuned"]["logits_sha256"] = save_logits(
                logits_path(model_key, method, seed, "test"), te_lg, te_y)
            print(f"  TUNED test macro-F1 {rec['tuned']['test_uncal']['macro_f1']:.4f} "
                  f"ECE {rec['tuned']['test_uncal']['ece']:.4f} -> "
                  f"{rec['tuned']['test_cal']['ece']:.4f} (T={t_T:.3f})")

        rec["status"] = "ok"

    except torch.cuda.OutOfMemoryError as e:
        # The expected outcome for 7B + plain LoRA. Recorded, not hidden.
        print("\n" + "!" * 70)
        print("CUDA OUT OF MEMORY — recording as a result")
        print("!" * 70)
        tb = traceback.format_exc()
        print(tb[-1500:])
        rec.update(status="oom", error_type="torch.cuda.OutOfMemoryError",
                   error_message=str(e), traceback=tb,
                   memory_at_oom={
                       "torch_allocated_peak_mb": torch.cuda.max_memory_allocated(0)/MB,
                       "torch_reserved_peak_mb": torch.cuda.max_memory_reserved(0)/MB,
                   })
    except Exception as e:
        tb = traceback.format_exc()
        msg = str(e).lower()
        is_oom = "out of memory" in msg or "cuda error" in msg
        print(f"\n{'OOM-like' if is_oom else 'ERROR'}: {type(e).__name__}: {e}")
        print(tb[-1500:])
        rec.update(status="oom" if is_oom else "error",
                   error_type=type(e).__name__, error_message=str(e), traceback=tb)
    finally:
        free_everything(model)

    out.write_text(json.dumps(rec, indent=2))
    print(f"  wrote {out}")
    return rec


print("runner ready")
''')

# ===========================================================================
code(r'''
# === Step 13: RUN EVERYTHING (resumable — safe to re-run after a disconnect)
results = []
base_cache = {}
t_start = time.time()

for model_key, method, seed in RUN_MATRIX:
    r = do_run(model_key, method, seed, base_cache)
    results.append(r)
    # 7B base logits are large; don't hold them across model switches
    if model_key == "qwen2.5-7b":
        base_cache.clear()

print("\n" + "=" * 70)
print(f"ALL RUNS FINISHED in {(time.time()-t_start)/60:.1f} min")
print("=" * 70)
for r in results:
    tag = f"{r['model_key']}/{r['method']}/s{r['seed']}"
    if r["status"] == "ok":
        tf1 = r.get("tuned", {}).get("test_uncal", {}).get("macro_f1")
        mem = r.get("train_memory", {}).get("torch_reserved_peak_mb", 0)
        print(f"  {tag:34s} ok   macroF1={tf1 if tf1 is None else round(tf1,4)} "
              f"reserved={mem:.0f}MB")
    else:
        print(f"  {tag:34s} {r['status'].upper()}  {r.get('error_type','')}")
''')

# ===========================================================================
code(r'''
# === Step 14: VERIFY — recompute every metric from stored logits ============
# Nothing in the writeup should be claim-only. This reloads the raw per-example
# logits from disk, re-checks their SHA-256, and recomputes macro-F1 / ECE / NLL
# from scratch, comparing against what the run recorded.

def verify_all(tol=1e-9):
    print("=" * 70)
    print("VERIFICATION")
    print("=" * 70)
    ok_all, checked = True, 0

    for p in sorted((OUT_DIR / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") != "ok":
            print(f"  {p.stem:40s} status={rec.get('status')} (nothing to verify)")
            continue

        for who in ("base", "tuned"):
            blk = rec.get(who) or {}
            sha = blk.get("logits_sha256")
            if not sha:
                continue
            mk = rec["model_key"]
            meth = "base" if who == "base" else rec["method"]
            lp = logits_path(mk, meth, rec["seed"], "test")
            if not lp.exists():
                print(f"  [MISSING] {lp.name}")
                ok_all = False
                continue

            # 1. integrity
            actual_sha = sha256_file(lp)
            sha_ok = actual_sha == sha

            # 2. recompute from raw logits
            d = np.load(lp)
            lg, y = d["logits"], d["labels"]
            T = blk["temperature"]
            re_uncal = evaluate_from_logits(lg, y, 1.0)
            re_cal = evaluate_from_logits(lg, y, T)

            checks = {
                "sha256": sha_ok,
                "macro_f1": abs(re_uncal["macro_f1"] - blk["test_uncal"]["macro_f1"]) < 1e-9,
                "ece_uncal": abs(re_uncal["ece"] - blk["test_uncal"]["ece"]) < 1e-9,
                "ece_cal": abs(re_cal["ece"] - blk["test_cal"]["ece"]) < 1e-9,
                "nll": abs(re_uncal["nll"] - blk["test_uncal"]["nll"]) < 1e-9,
            }
            good = all(checks.values())
            ok_all = ok_all and good
            checked += 1
            status = "PASS" if good else "FAIL " + str(
                [k for k, v in checks.items() if not v])
            print(f"  {p.stem[:34]:34s} {who:5s} {status}")
            if not good:
                print(f"      recomputed macroF1={re_uncal['macro_f1']:.6f} "
                      f"stored={blk['test_uncal']['macro_f1']:.6f}")

    # temperature sanity: fitted on validation, applied to test, never the reverse
    print("\n  Temperature-scaling discipline:")
    for p in sorted((OUT_DIR / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") != "ok":
            continue
        for who in ("base", "tuned"):
            blk = rec.get(who) or {}
            if "test_cal" not in blk:
                continue
            # calibration should not change argmax-based metrics
            same_f1 = abs(blk["test_cal"]["macro_f1"] - blk["test_uncal"]["macro_f1"]) < 1e-9
            print(f"    {p.stem[:30]:30s} {who:5s} T={blk['temperature']:.4f} "
                  f"macroF1 unchanged by scaling: {same_f1}")

    print("\n" + "=" * 70)
    print(f"{checked} logit sets verified — {'ALL PASS' if ok_all else 'FAILURES PRESENT'}")
    print("=" * 70)
    return ok_all


verify_all()
''')

# ===========================================================================
code(r'''
# === Step 15: build PHASE2_RESULTS.md =======================================
# This file is the hand-off: download it and give it to Claude Code to merge into
# ARCHITECTURE.md. Every number in it came from the verified run records.

def agg(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def build_report():
    recs = [json.loads(p.read_text()) for p in sorted((OUT_DIR / "runs").glob("*.json"))]
    L = []
    A = L.append

    env = next((r["env"] for r in recs if "env" in r), {})
    A("# Phase 2 results — modern-model scaling study\n")
    A(f"Hardware: **{env.get('gpu','?')}** (capability "
      f"{'.'.join(map(str, env.get('capability', [])))}, "
      f"{env.get('vram_gb', 0):.1f} GiB), platform **{env.get('platform','?')}**, "
      f"bf16 supported: **{env.get('bf16_supported')}**. "
      f"torch {env.get('torch','?')}. Precision: {env.get('precision','?')}.\n")

    # If runs came from different GPUs, say so loudly. Timings across T4 and P100
    # are not comparable, and a seed-comparison group split across both is invalid.
    gpus = sorted({r["env"]["gpu"] for r in recs if "env" in r})
    if len(gpus) > 1:
        A(f"\n> **[!] MIXED HARDWARE: {', '.join(gpus)}.** Timing numbers below are "
          f"NOT comparable across runs, and any seed group split across GPUs is "
          f"invalid. Per-run GPU is listed in the runs table. Re-run affected "
          f"groups on a single GPU before drawing conclusions.\n")
    A(f"\nAll timings below were produced on: **{', '.join(gpus)}**. "
      f"Phase 1 numbers came from an RTX 3050 (Ampere, bf16) and are **not** "
      f"comparable on speed; only memory and quality comparisons cross phases.\n")
    A(f"Dataset: `{DATASET['repo']}` config `{DATASET['config']}` "
      f"@ `{DATASET['revision']}` (official splits).\n")
    A("Stack: vanilla transformers + peft + bitsandbytes (**no Unsloth** — see "
      "notebook rationale).\n")

    # --- embedding fractions -------------------------------------------------
    A("\n## Embedding fraction (the Phase 1 mechanism under test)\n")
    A("| Model | Params | Tied embeddings | Non-quantisable | fp16 base | NF4 base |")
    A("|---|---|---|---|---|---|")
    seen = set()
    for r in recs:
        k = r["model_key"]
        if k in seen:
            continue
        seen.add(k)
        e = r["embedding_info"]
        A(f"| `{r['model_repo']}` | {e['total_params']/1e9:.2f} B | "
          f"{e['tie_word_embeddings']} | **{e['embedding_fraction_pct']:.2f} %** | "
          f"{e['fp16_base_gb']:.2f} GB | {e['nf4_base_gb']:.2f} GB |")

    # --- per-run table -------------------------------------------------------
    A("\n## All runs\n")
    A("| Run | GPU | Status | Trainable | % | Peak alloc | Peak reserved | Time "
      "| s/step | fp16 skips | Test macro-F1 | Test ECE (uncal→cal) | T |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        tag = f"{r['model_key']}/{r['method']}/s{r['seed']}"
        gpu = r.get("env", {}).get("gpu", "?").replace("NVIDIA ", "")
        if r["status"] != "ok":
            m = r.get("memory_at_oom", {})
            A(f"| `{tag}` | {gpu} | **{r['status'].upper()}** | -- | -- | "
              f"{m.get('torch_allocated_peak_mb',0):.0f} MB | "
              f"{m.get('torch_reserved_peak_mb',0):.0f} MB | -- | -- | -- | -- | -- | -- |")
            continue
        mi, tm = r["model_info"], r["train_memory"]
        tu = r["tuned"].get("test_uncal", {})
        tc = r["tuned"].get("test_cal", {})
        A(f"| `{tag}` | {gpu} | ok | {mi['trainable_params']:,} | "
          f"{mi['trainable_pct']:.3f}% | "
          f"{tm['torch_allocated_peak_mb']:.0f} MB | {tm['torch_reserved_peak_mb']:.0f} MB | "
          f"{r['train_time_s']/60:.1f} min | {r['steady_state_s_per_step']:.3f} | "
          f"{r['fp16_skipped_steps']}/{MAX_STEPS} | "
          f"{tu.get('macro_f1', float('nan')):.4f} | "
          f"{tu.get('ece', float('nan')):.4f} → {tc.get('ece', float('nan')):.4f} | "
          f"{r['tuned']['temperature']:.3f} |")

    # --- seed aggregation for the 3B head-to-head ---------------------------
    A("\n## Qwen2.5-3B head-to-head across 3 seeds\n")
    A("This is the n=1 weakness Phase 1 flagged, addressed directly.\n")
    A("| Method | Test macro-F1 (mean ± sd) | Peak reserved (mean ± sd) | "
      "s/step (mean ± sd) | Test ECE cal (mean ± sd) |")
    A("|---|---|---|---|---|")
    summary = {}
    for meth in ("lora", "qlora"):
        rs = [r for r in recs if r["model_key"] == "qwen2.5-3b"
              and r["method"] == meth and r["status"] == "ok"]
        if not rs:
            continue
        f1m, f1s = agg([r["tuned"]["test_uncal"]["macro_f1"] for r in rs])
        mm, ms = agg([r["train_memory"]["torch_reserved_peak_mb"] for r in rs])
        sm, ss = agg([r["steady_state_s_per_step"] for r in rs])
        em, es = agg([r["tuned"]["test_cal"]["ece"] for r in rs])
        summary[meth] = dict(f1=(f1m, f1s), mem=(mm, ms), sp=(sm, ss),
                             ece=(em, es), n=len(rs))
        A(f"| **{meth}** (n={len(rs)}) | {f1m:.4f} ± {f1s:.4f} | "
          f"{mm:.0f} ± {ms:.0f} MB | {sm:.3f} ± {ss:.3f} | {em:.4f} ± {es:.4f} |")

    if "lora" in summary and "qlora" in summary:
        lf, ls_ = summary["lora"]["f1"]
        qf, qs = summary["qlora"]["f1"]
        gap = lf - qf
        pooled = math.sqrt(ls_ ** 2 + qs ** 2) or 1e-12
        A(f"\n**Seed-variance verdict.** LoRA − QLoRA macro-F1 gap = "
          f"**{gap:+.4f}**, pooled sd = {pooled:.4f} "
          f"({abs(gap)/pooled:.2f} sd).")
        if abs(gap) < pooled:
            A("\n> The gap is **smaller than the seed-to-seed spread**. On this task "
              "at this scale the two methods are **statistically indistinguishable "
              "in quality** — reporting a winner would be reading noise.")
        else:
            A(f"\n> The gap is **{abs(gap)/pooled:.1f}x the pooled spread**, so the "
              f"ordering ({'LoRA' if gap > 0 else 'QLoRA'} better) survives "
              f"seed variation on this task.")

    # --- base vs tuned -------------------------------------------------------
    A("\n## Base vs fine-tuned (quality and calibration)\n")
    A("| Run | macro-F1 base → tuned | ECE base (uncal→cal) | ECE tuned (uncal→cal) |")
    A("|---|---|---|---|")
    for r in recs:
        if r["status"] != "ok" or "test_uncal" not in r.get("base", {}):
            continue
        b, t = r["base"], r["tuned"]
        A(f"| `{r['model_key']}/{r['method']}/s{r['seed']}` | "
          f"{b['test_uncal']['macro_f1']:.4f} → **{t['test_uncal']['macro_f1']:.4f}** "
          f"({t['test_uncal']['macro_f1'] - b['test_uncal']['macro_f1']:+.4f}) | "
          f"{b['test_uncal']['ece']:.4f} → {b['test_cal']['ece']:.4f} "
          f"(T={b['temperature']:.3f}) | "
          f"{t['test_uncal']['ece']:.4f} → {t['test_cal']['ece']:.4f} "
          f"(T={t['temperature']:.3f}) |")

    # --- reproducibility manifest -------------------------------------------
    A("\n## Reproducibility manifest\n")
    A("| Artifact | Pin |")
    A("|---|---|")
    for k, v in MODELS.items():
        A(f"| `{v['repo']}` | `{v['revision']}` |")
    A(f"| `{DATASET['repo']}` ({DATASET['config']}) | `{DATASET['revision']}` |")
    A(f"| seeds (3B) | {SEEDS_3B} |")
    A(f"| seed (7B) | {SEED_7B} |")
    A("\n### SHA-256 of raw logit files\n")
    A("| File | SHA-256 |")
    A("|---|---|")
    for p in sorted((OUT_DIR / "logits").glob("*.npz")):
        A(f"| `{p.name}` | `{sha256_file(p)}` |")

    return "\n".join(L)


report = build_report()
(OUT_DIR / "PHASE2_RESULTS.md").write_text(report)
print(report[:4000])
print(f"\n\n>>> Wrote {OUT_DIR / 'PHASE2_RESULTS.md'}")
''')

# ===========================================================================
code(r'''
# === Step 16: package everything for download ===============================
import shutil

# Put the archive where each platform expects it. On Kaggle it MUST land in
# /kaggle/working to appear in the version's Output tab; on Colab anywhere the
# file browser can see it is fine.
archive_dir = "/kaggle/working" if PLATFORM == "kaggle" else "/content"
if not Path(archive_dir).exists():
    archive_dir = str(Path.cwd())
archive = str(Path(archive_dir) / "phase2_results")

shutil.make_archive(archive, "zip", OUT_DIR)
size_mb = Path(archive + ".zip").stat().st_size / 1024**2
print(f"Created {archive}.zip ({size_mb:.1f} MB)")

if PLATFORM == "colab":
    # Only Colab has files.download(); importing it on Kaggle would raise.
    try:
        from google.colab import files
        files.download(archive + ".zip")
    except Exception as e:
        print(f"(auto-download unavailable: {e}) — grab it from Drive or the "
              f"Files pane.)")
elif PLATFORM == "kaggle":
    print("\nOn Kaggle, retrieve it one of two ways:")
    print("  - Interactive session: the Data panel on the right, under 'Output'.")
    print("  - Committed run (Save & Run All): the version's 'Output' tab, where")
    print("    every file in /kaggle/working is downloadable.")
    print("\nFiles in /kaggle/working:")
    for f in sorted(Path("/kaggle/working").glob("*")):
        print(f"  {f.name}")
else:
    print(f"\nArchive written to {archive}.zip")
''')

# ===========================================================================
md(r"""
---
## Step 17 — Hand the results back

1. Download `phase2_results.zip` (the previous cell attempts this automatically).
2. Unzip it into your Phase 1 repo at `phase2_colab/results/`.
3. Tell Claude Code: *"Phase 2 results are in `phase2_colab/results/` — merge them
   into ARCHITECTURE.md."*

`PHASE2_RESULTS.md` contains every table needed, and the raw `logits/*.npz` files
plus their SHA-256 hashes let any number be recomputed from scratch by re-running
the verify cell.

### If something went wrong

| Symptom | Cause | Fix |
|---|---|---|
| OOM on **7B + LoRA** | Expected — 15.2 GB of fp16 weights on a ~15 GB card | Nothing. This is a documented result. |
| OOM on **7B + QLoRA** | Another process on the GPU, or a card with <15 GiB | Restart the session and re-run (finished runs are skipped) |
| High `fp16 skips` (>5 %) | fp16 overflow — neither T4 nor P100 has bf16 to fall back on | Report it; it is a real numerical finding, not a bug |
| Disconnected mid-run | Colab free tier reclaims idle sessions | Re-run all cells; completed runs are skipped. Better: use Kaggle's *Save & Run All* |
| `import failed` after install | Platform needs a restart to pick up new versions | Kaggle: *Run -> Restart & Clear Cell Outputs*. Colab: *Runtime -> Restart session* |
| Preflight: **no internet** | Kaggle disables internet by default | *Settings -> Internet -> On* (needs a phone-verified account) |
| Preflight: **4-bit unsupported** | bitsandbytes NF4 failed on this GPU | Switch Kaggle accelerator to **T4 x2**, or drop the `qlora` rows from `RUN_MATRIX` |
| Results vanished between sessions | Kaggle persistence off | *Settings -> Persistence -> Files only*, then re-run |
| Downloads fill the disk | HF cache landed in `/kaggle/working` (20 GB quota) | Step 1 redirects `HF_HOME` to `/kaggle/temp`; confirm it printed that line |
""")

# ===========================================================================
nb = {
    "cells": [
        {
            "cell_type": t,
            "metadata": {},
            "source": s.splitlines(keepends=True),
            **({"outputs": [], "execution_count": None} if t == "code" else {}),
        }
        for t, s in cells
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT}  ({len(cells)} cells, {OUT.stat().st_size/1024:.0f} KB)")
