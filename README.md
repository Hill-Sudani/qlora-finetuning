# From-scratch GPT + full fine-tuning vs LoRA vs QLoRA, from 124 M to 7 B

**Phase 1 — RTX 3050 Laptop GPU, 4 GB VRAM.** Complete. Two
slow readings were never saved, and are marked where they appear.

1. **Part 1** — a GPT-style transformer written from scratch in PyTorch and
   trained from random initialisation on TinyShakespeare, then probed for
   induction heads.
2. **Part 2** — full fine-tuning vs LoRA vs QLoRA on real pretrained GPT-2
   models, measured for memory, speed, quality, **and** whether each method
   damages the pretrained attention circuits.

The design constraint is real, not decorative. The card has 4096 MB, but with the
Windows desktop running **only ~3300 MB is free**, and the CUDA context takes
another ~250-400 MB on top. Every sizing decision assumes a real budget of ~3.0 GB.

**[Phase 2](#phase-2--modern-model-scaling-study-kaggle-or-colab) — Kaggle P100
or Colab T4, ~16 GB.** Run on a Colab T4 in August 2026, except LoRA on 7B. Extends the comparison
to **Qwen2.5-3B / 7B**, giving four scale points (124 M → 355 M → 3 B → 7 B) to test
whether Phase 1's conclusions survive at modern scale — and adds 3-seed runs,
commit-SHA pinning, hash-verified metrics, and calibration measurement.

> Full derivations, results analysis, and **40 interview questions** with model
> answers live in **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Headline findings

**1. Full fine-tuning does not fit in 4 GB — and Windows hides that from you.**
GPT-2 small full fine-tuning *appeared* to succeed, but its peak **reserved**
memory was **5766 MB on a 4096 MB card**. It was silently paged through system RAM
by NVIDIA's CUDA sysmem-fallback. GPT-2 medium was worse: no error, just **28,140
ms/step**, against 681 ms/step for the same method on GPT-2 small, a model a third the
size — **41x slower**. Cap the allocator below the card's size and both produce a real `torch.cuda.OutOfMemoryError`, exactly as
`355M × 16 bytes = 5.68 GB` predicts.

> **Evidence status:** the 5766 MB figure, the 681 ms/step baseline and both
> `OutOfMemoryError` runs are recorded in `results/part2/*.json`. The **28,140
> ms/step** figure is not — that run was killed after 20 minutes rather than
> left to finish, so no JSON was written and it appears in no stored artifact.
> Treat it as a logged observation of a run that was abandoned, not as a
> reproducible measurement.

**2. QLoRA was slower than LoRA on both models, for one reason, and used more memory
on the small one, for another.**

*Speed: the 4-bit blocks.* QLoRA differs from LoRA in two ways: the blocks are stored
in 4 bits, and everything else is upcast to fp32. Switching these on one at a time
([slowdown_cause.py](part2_finetuning/slowdown_cause.py)) shows which one costs time:

| ms per micro-step (mean of 3 runs) | LoRA | + fp32 upcast only | + 4-bit blocks only | QLoRA (both) | QLoRA slower by |
|---|---|---|---|---|---|
| gpt2 | 56 | 53 | 75 | 76 | +35 % |
| gpt2-medium | 96 | 99 | 146 | 144 | +49 % |

The fp32 upcast costs nothing measurable. The weights must be unpacked again for every
forward and every backward pass, and unpacking alone takes 12 of the 20 ms extra on GPT-2 small and 26 of the 47 ms on
GPT-2 medium. The rest is other overhead of the 4-bit layers, which was not broken down.

*Memory: the embeddings.* 31.7 % of GPT-2 small is embeddings, which are never
quantised, and the upcast to fp32 doubles them, so QLoRA peaked at 1838 MB against
1699 MB. On GPT-2 medium (14.8 % embeddings) QLoRA does win on memory.

Perplexity was slightly worse with QLoRA on both, from one seed each. **If your model
fits in bf16, use LoRA.**

> An earlier version of this page gave +31 % and +67 % and blamed the embeddings and the
> LM head for both effects. The +31 % came from two runs that had filled the card and
> were paging, so it is not a clean measurement.

**3. Scale beats method.** GPT-2 medium + LoRA (**PPL 12.74**, 0.22 % of parameters
trained) beat GPT-2 small + *full* fine-tuning (**PPL 15.53**) on the same card.
(The full fine-tuning run only finished by paging.) The argument for PEFT is not that it
is a cheaper way to do full fine-tuning — it is that it lets you use a base model you otherwise could not touch.

**4. The from-scratch model grew previous-token heads but no induction heads.**
Peak previous-token attention **0.95**; peak induction attention **0.0124** against
a 0.0050 chance level, and an in-context-learning score of **−0.005**. GPT-2 small
scores **0.93** and **+11.31** on the same measure, but with random tokens instead of
repeated Shakespeare, which is the fair test for each vocabulary. The architecture is of
the same kind; size, tokeniser, data and training length all differ. A likely reason is
that TinyShakespeare contains little exact repetition, so nothing rewarded an induction
circuit. That was not tested.

**5. Fine-tuning bought format, not knowledge.** On five sample prompts the base models
always ran to the 100-token limit. Tuned GPT-2 medium stopped by itself on all five;
tuned GPT-2 small on 4 (full) or 3 (LoRA, QLoRA). None of them learned why the sky is
blue. Most of the measured gain is in just two tokens per answer: the first one accounts
for 50-66 % of the drop in loss and the stop token for 15-22 %
([loss_share.py](part2_finetuning/loss_share.py)).

**6. A rank-1 adapter — 36,864 parameters, 0.03 % of the model — recovers 80 % of
what full fine-tuning achieves.** Rank 32 (0.94 %) recovers 95.4 %. The curve
saturates quickly, as the low-rank hypothesis predicts. This is one task, one seed and
one learning rate per method, and the full fine-tuning it is compared with was not tuned,
so read it as consistent with the hypothesis, not as proof.

| Rank | Trainable | % of model | Val PPL | % of full-FT gain |
|---|---|---|---|---|
| base | — | — | 26.40 | 0 % |
| 1 | 36,864 | 0.030 % | 17.27 | **80.0 %** |
| 4 | 147,456 | 0.118 % | 16.61 | 87.3 % |
| 8 | 294,912 | 0.236 % | 16.34 | 90.5 % |
| 16 | 589,824 | 0.472 % | 16.09 | 93.3 % |
| 32 | 1,179,648 | 0.939 % | 15.91 | **95.4 %** |
| full FT | 124,439,808 | 100 % | 15.53 | 100 % |

`% of full-FT gain` is measured in **log-loss space**, not on the perplexity
column beside it: `(ln PPL_base − ln PPL_rank) / (ln PPL_base − ln PPL_full)`.
That is the right basis, because validation loss is what training minimises and
perplexity is its exponential. Recomputing the column straight from the PPL
values gives 84.0 % for rank 1 instead of 80.0 % — a different question, not an
arithmetic error. `% of model` is trainable parameters over the adapted model's
total, which includes the adapter itself.

**7. A 36x speed cliff from a batch-size change.** GPT-2 medium + LoRA: **179 ms**
per micro-step at batch 1, **6427 ms** at batch 4. Same method, same model — one
side of the VRAM ceiling, one side over it. Batch 4 also does
4x the work, so per example it is about 9x slower.

> **Evidence status:** both numbers come from an ad-hoc benchmark run while
> debugging why GPT-2 medium was slow, not from the orchestrated sweep. Neither
> appears in `results/`, and no step timing in any stored log exceeds 1113 ms.
> The cliff is real and it is why every GPT-2 medium run uses micro-batch 1, but
> these two figures are an unrecorded one-off measurement.

---

## Setup

Requires an NVIDIA GPU with a recent driver. Verified on Python 3.14 + CUDA 12.6.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
.venv\Scripts\python.exe -m pip install transformers peft accelerate datasets bitsandbytes matplotlib numpy safetensors
```

**Install `torch` from the PyTorch index first.** If you `pip install -r
requirements.txt` against plain PyPI you will silently get the CPU-only build and
everything will run ~50x slower with no error message.

Verify CUDA is live before doing anything else:

```bash
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); print(torch.cuda.mem_get_info(0))"
```

Expected: `True NVIDIA GeForce RTX 3050 Laptop GPU` and a free/total pair like
`(3466133504, 4294508544)`. **If the free number is much below ~3.2 GB, close
Chrome and any other GPU-accelerated apps before benchmarking** — see
[Measurement caveats](#measurement-caveats).

---

## Part 1 — train a GPT from scratch

### Train

```bash
.venv\Scripts\python.exe part1_scratch_gpt\train.py
```

Downloads TinyShakespeare (1.1 MB) on first run, builds a 65-token character
vocabulary, and trains a 10.67M-parameter 6-layer transformer for 5000 iterations.

**Expected on an RTX 3050 4 GB:**

| | Value |
|---|---|
| Wall-clock | **~9 min** |
| Peak VRAM (torch allocated) | **~915 MB** |
| Loss at iter 0 | ~4.30 (just above `ln(65)` = 4.174, i.e. near-uniform over the vocabulary) |
| Val loss at iter 1000 | ~1.62 |
| Best val loss (~iter 2500) | **~1.46** |
| Train loss at iter 5000 | ~0.91 |

**Sanity checks:**
- Iteration 0 loss must be ≈ `ln(vocab_size)` = 4.17-4.30. Much higher means the
  initialisation is broken; much lower means you have a data leak.
- Val loss should bottom out around iter 2500 and then **rise** while train loss
  keeps falling. That divergence is real overfitting, and it is expected — see
  [ARCHITECTURE.md](ARCHITECTURE.md#results).
- If VRAM exceeds ~1.5 GB, something is wrong; drop `--batch-size`.

Outputs land in `results/part1/`: `loss_curve.png`, `samples.md` (generations at
iterations 0/250/500/1000/2000/3500/5000), `train_results.json`, `ckpt.pt`.

### Probe for induction heads

```bash
.venv\Scripts\python.exe part1_scratch_gpt\induction_probe.py
```

Runs the repeated-random-sequence test in two modes (`random` and `natural`) and
reports per-head induction and previous-token scores, plus an in-context-learning
score. Takes seconds. See [the bridge section](ARCHITECTURE.md#the-bridge) for what
the metrics mean.

### Generate from a checkpoint

```bash
.venv\Scripts\python.exe part1_scratch_gpt\generate.py --prompt "ROMEO:" --tokens 500
```

---

## Part 2 — the fine-tuning comparison

### Run everything

```bash
.venv\Scripts\python.exe part2_finetuning\run_all.py --rank-ablation
```

Runs 14 configurations (the stored results lack rank 2, which was added later), each in
a **fresh subprocess** so memory measurements are
not contaminated by allocator state from the previous run. Downloads GPT-2 (0.5 GB)
and GPT-2 medium (1.4 GB) on first use, plus Dolly-15k (13 MB).

**Total expected wall-clock: ~45-55 minutes.**

Full fine-tuning is run twice per model where possible — once uncapped (which
completes only by paging to host RAM, but yields quality numbers) and once with the
allocator capped at genuinely-available VRAM (which produces the honest
`OutOfMemoryError`). GPT-2 medium skips the uncapped variant because it does not
error, it just runs for hours (28 s per step).

### Run one method at a time

```bash
.venv\Scripts\python.exe part2_finetuning\finetune.py --method lora --model gpt2
```

`--method` is one of `base` (no training, reference), `full`, `lora`, `qlora`.

### Expected VRAM and time on an RTX 3050 4 GB

These are measured, not estimated. If your memory numbers differ by more than ~20 %,
something is wrong — check [Measurement caveats](#measurement-caveats) first.

**GPT-2 small** (`--model gpt2`, micro-batch 4 x accum 4, 300 steps):

| Method | Peak allocated | Peak reserved | Time | s/step | Val PPL |
|---|---|---|---|---|---|
| `base` | 821 MB | 1650 MB | ~1 min | — | 26.40 |
| `full` | 3699 MB | **5766 MB — exceeds VRAM** | 3.6 min | 0.68 | 15.53 |
| `lora` | 1699 MB | 4036 MB | 1.9 min | 0.32 | 16.34 |
| `qlora` | 1838 MB | 4126 MB | 2.5 min | 0.42 | 16.83 |

> **Don't compare the times in this table.** All three training runs reserved more than
> the ~3300 MB that was free, so all three were paging to some degree. Finding 2 has
> times measured with room to spare.

**GPT-2 medium** (`--model gpt2-medium`, **micro-batch 1 x accum 16**, 150 steps):

```bash
.venv\Scripts\python.exe part2_finetuning\finetune.py --method lora --model gpt2-medium --max-steps 150 --batch-size 1 --grad-accum 16 --eval-batch-size 1 --induction-batch 1 --induction-seq-len 64
```

| Method | Peak allocated | Peak reserved | Time | s/step | Val PPL |
|---|---|---|---|---|---|
| `base` | 1753 MB | 2564 MB | ~1 min | — | 17.92 |
| `full` | — | — | **OOM** | — | — |
| `lora` | 1379 MB | 1908 MB | **6.1 min** | **2.22** | **12.74** |
| `qlora` | 1220 MB | 1348 MB | 10.2 min | 3.71 | 13.03 |

> Timing varies more than memory or loss on this hardware. QLoRA on medium
> measured 2.98 s/step on one run and 3.71 s/step on a repeat — same memory
> (1220 MB) and same perplexity (13.03) both times. The 2.98 run was not saved. Expect
> ±25 % on wall-clock depending on what else is using the GPU.

> **Micro-batch 1 is required for GPT-2 medium.** At batch 4 it crosses the VRAM
> ceiling and slows from 179 ms to 6427 ms per micro-step — 36x longer
> for 4x the data (an unrecorded one-off benchmark). The effective batch stays 16 via
> gradient accumulation, so the optimisation is unchanged.

### See full fine-tuning fail honestly

By default, Windows' CUDA sysmem fallback prevents a clean OOM — full fine-tuning
just runs very slowly. Until December 2026 the default `--vram-cap-fraction 1.0`
claimed to cap the memory but did nothing, because PyTorch treats 1.0 as no limit. To get
the real error:

```bash
.venv\Scripts\python.exe part2_finetuning\finetune.py --method full --model gpt2-medium --vram-cap-fraction 0.80 --tag medium_full_oom
```

Expect `torch.cuda.OutOfMemoryError` within ~2 minutes, recorded to
`results/part2/medium_full_oom.json` with the full traceback and the memory state
at failure. This is the intended outcome, not a bug.

### Rebuild the results table without retraining

```bash
.venv\Scripts\python.exe part2_finetuning\run_all.py --table-only
```

### Verify the plumbing quickly (~2 min)

```bash
.venv\Scripts\python.exe part2_finetuning\run_all.py --quick
```

20 steps on 200 examples. Loss will barely move — this only checks that nothing
crashes.

---

## Measurement caveats

**Read this before trusting any VRAM number you produce.**

1. **Close other GPU applications.** Under Windows' WDDM driver model,
   `nvidia-smi` cannot report per-process VRAM (it prints `N/A`), so the
   device-level peak is measured as `total − min(free)` across the whole card.
   **A browser or Electron app grabbing VRAM mid-run inflates this number.** The
   `torch_allocated_peak` and `torch_reserved_peak` figures are per-process and
   immune to this — prefer them when comparing methods, and treat
   `device_peak_used` as "what the card had to give up in total".

2. **Three numbers, not one.** Every run reports allocated / reserved / device
   peak. They differ by hundreds of MB and mean different things. See
   [ARCHITECTURE.md](ARCHITECTURE.md#three-memory-numbers-not-one).

3. **n = 1 per configuration.** These are single-seed runs. Small quality
   differences between LoRA and QLoRA are plausibly within seed noise, and the
   results are reported with that caveat rather than over-claimed.

---

## Phase 2 — modern-model scaling study (Kaggle or Colab)

> **Status: run on a Colab T4, 19 and 24 August 2026. Seven of eight runs are recorded.**
> The missing one is LoRA on 7B, which was expected to run out of memory; no record of
> it exists, so nothing is claimed about it.

| Run (Tesla T4) | Seeds | Test macro-F1 | Peak allocated | Peak reserved | s/step |
|---|---|---|---|---|---|
| Qwen2.5-3B LoRA | 3 | 0.8404 ± 0.0008 | 10,203 ± 6 MB | 11,188 ± 362 MB | 1.856 |
| Qwen2.5-3B QLoRA | 3 | 0.8283 ± 0.0171 | 5,076 ± 791 MB | 5,473 ± 796 MB | 3.664 |
| Qwen2.5-7B QLoRA | 1 | 0.8615 | 11,076 MB | 11,482 MB | 7.107 |

At 3B, QLoRA halved peak memory and took twice as long per step. The quality gap (0.012)
is smaller than the seed-to-seed spread (pooled sd 0.017), so the two are statistically
indistinguishable on this task. Values are mean ± sample sd over seeds 1337, 2024 and 7.
Macro-F1 here does not compare with Phase 1's perplexity: the task is different.

Full tables: [`PHASE2_RESULTS.md`](phase2_colab/results/PHASE2_RESULTS.md). Run records
and raw logits sit beside it.

Phase 1 concluded that QLoRA loses to LoRA on GPT-2 small, and blamed the
**embedding fraction** — quantisation compresses only transformer blocks, and GPT-2
small is 31.7 % embeddings. Phase 1 then refused to generalise that to modern
architectures without re-measuring. Phase 2 is the re-measurement, adding two scale
points on **Qwen2.5-3B-Instruct** and **Qwen2.5-7B-Instruct**.

### The prediction being tested

| Scale point | Params | Non-quantisable | NF4 compression (derived) |
|---|---|---|---|
| GPT-2 small | 124 M | 31.65 % | 2.05x |
| GPT-2 medium | 355 M | 14.80 % | 2.77x |
| **Qwen2.5-3B** | 3.09 B | **10.08 %** | **3.07x** |
| **Qwen2.5-7B** | 7.62 B | **14.31 %** | **2.80x** |

Qwen2.5-7B **unties its embeddings**, so its non-quantisable fraction is *higher*
than 3B's despite being 2.5x larger. The embedding-fraction hypothesis therefore
predicts **3B shows the largest QLoRA memory advantage of all four points — larger
than 7B**. A simple "bigger model, better QLoRA" story predicts the opposite. They
cannot both be right, which is what makes it worth running.

(The compression column is arithmetic from published configs, not a measurement.)

**Outcome: half tested.** QLoRA did win clearly on memory at 3B, as the hypothesis needs.
The deciding comparison, 3B's advantage against 7B's, needs the missing 7B LoRA run.

### How to run it

One notebook — [`phase2_colab/Phase2_Scaling_Study.ipynb`](phase2_colab/Phase2_Scaling_Study.ipynb)
— runs on **both Kaggle and Colab**. It detects the platform and adapts the output
directory, Drive mount, HF cache location and result packaging automatically. Full
instructions: **[`phase2_colab/SETUP.md`](phase2_colab/SETUP.md)**.

**Kaggle is recommended**, because the run takes 2.5-3.5 h and Colab's free tier
kills idle sessions — so a Colab run has to be supervised the whole way. Kaggle
allows up to 12 h and genuine background execution.

| | Kaggle | Colab (free) |
|---|---|---|
| GPU | P100 16 GB (or T4 x2) | T4 15 GB |
| **Unattended** | **yes** — *Save & Run All (Commit)*, close the browser | **no** — must stay open |
| Persistence | `/kaggle/working` (set Persistence = *Files only*) | Google Drive |
| Internet | **off by default — must be enabled** | on |

**Kaggle, in short:** upload the notebook → *Settings*: Accelerator **GPU P100**,
Internet **On** (needs phone verification), Persistence **Files only** → *Save
Version → Save & Run All (Commit)*.

**Colab, in short:** upload → *Runtime → Change runtime type → T4 GPU* → *Run all*
→ approve the Drive mount → **leave the tab open**.

Either way it is **resumable** — every run writes results as it finishes and
re-running skips completed work, so a disconnect costs at most one run. Afterwards,
unzip `phase2_results.zip` into `phase2_colab/results/` and ask Claude Code to merge
`PHASE2_RESULTS.md` into `ARCHITECTURE.md`.

Nothing needs editing — all knobs are in one CONFIG cell.

The notebook preflights before doing any real work, and fails with actionable
messages on: no GPU, GPU under 14 GiB, no internet (Kaggle default), unwritable
output dir, insufficient disk, and — the one that matters for the P100 —
**whether bitsandbytes 4-bit actually works on the attached GPU.**

### What it does differently from Phase 1

| | Phase 1 | Phase 2 |
|---|---|---|
| Seeds | **n=1** (its stated biggest weakness) | **3 seeds** on the 3B head-to-head, mean ± sd |
| Versioning | library versions | **+ model & dataset commit SHAs** |
| Metric provenance | numbers in JSON | **+ raw logits on disk, SHA-256, `verify` recomputes everything** |
| Calibration | not measured | **ECE before/after, temperature fitted on validation only** |
| Precision | bf16 (Ampere) | **fp16 + GradScaler** (neither T4 nor P100 has bf16) |
| Task | instruction tuning, perplexity | 6-class emotion, **macro-F1** (classes are 9.4x imbalanced) |

If the LoRA-vs-QLoRA gap at 3B is smaller than the seed spread, the notebook
reports **"statistically indistinguishable"** rather than picking a winner.

### Deliberately not using Unsloth

Unsloth is faster and lighter and would be the right call for a production
fine-tune. It is refused here because its fused kernels change both the memory
profile and the step time, so Phase 2 numbers produced with it would not be
comparable to Phase 1's vanilla `transformers + peft + bitsandbytes` numbers — and
the cross-scale comparison is the only reason this phase exists. Library versions
are pinned to Phase 1's set for the same reason, except PyTorch itself: Colab supplied
2.11.0, against 2.13.0 in Phase 1.

---

## Repository layout

```
part1_scratch_gpt/
  model.py            GPT implementation. Heavily commented, two attention paths.
  data.py             TinyShakespeare download + char tokenizer.
  train.py            Training loop, loss curves, checkpoint sampling.
  generate.py         Sample from a trained checkpoint.
  induction_probe.py  Repeated-sequence induction-head test.

part2_finetuning/
  finetune.py         ONE training loop; methods differ only in build_model().
  run_all.py          Subprocess orchestration + comparison table generation.
  slowdown_cause.py   Which part of QLoRA costs the time (finding 2).
  loss_share.py       Which tokens the fine-tuning gain comes from (finding 5).

common/
  memory.py           Three-way VRAM measurement with a polling thread.
  ft_data.py          Dolly-15k loading, prompt template, loss masking.
  induction.py        Induction-head metric for Hugging Face models.

scripts/
  verify.py           Recomputes the published numbers from records, weights and logits.

tests/                Unit tests; no GPU and no downloads needed.

phase2_colab/
  Phase2_Scaling_Study.ipynb   Standalone notebook, runs on Kaggle OR Colab.
  SETUP.md                     Per-platform setup, preflight, comparability notes.
  notebook_code.py             Lets the tests and verify.py run the notebook's own metrics.
  build_notebook.py            Generates the .ipynb, so it can be diffed as source.
  results/                     Phase 2 output: PHASE2_RESULTS.md, runs/, logits/.

results/
  part1/              Loss curve, samples, induction probe output.
  part2/              Per-run JSON, COMPARISON.md, LoRA adapters.
  part2_slowdown/     Raw timings behind finding 2.
  part2_loss_share/   Loss by kind of token, behind finding 5.
  part2_sysmem_fallback/   The same runs WITHOUT the allocator cap, kept because
                           the difference between the two is itself the finding.
```

## Check the results yourself

```bash
.venv\Scripts\python.exe scripts\verify.py
.venv\Scripts\python.exe -m unittest discover tests
```

`verify.py` recomputes the published numbers and prints PASS, FAIL or SKIP for each check:

| Check | What it does |
|---|---|
| `tables` | Rebuilds `COMPARISON.md` from the run records and compares the README and ARCHITECTURE tables with them |
| `params` | Trainable counts against `r × (d_in + d_out) × n_layers` |
| `settings` | Compared runs used the same data, seed and schedule |
| `memory` | Which runs went past physical VRAM, and which ran out |
| `slowdown` | The breakdown in finding 2 follows from its raw timings |
| `loss_share` | The shares in finding 5 follow from the stored sums |
| `phase2` | Hashes the logit files; recomputes F1, calibration error and temperature from them; rebuilds the report tables |
| `mask` | On every example, exactly the response is scored |
| `lora` | The adapters were really trained (B is no longer zero) |
| `quality` | Loads every stored adapter and measures its validation loss again (needs a GPU) |

It can't recompute the loss of full fine-tuning (those weights were not kept), wall-clock
times, or the two readings marked as unrecorded.

Run one at a time with e.g. `scripts\verify.py memory`.

---

## What to read first

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the LoRA derivation, what NF4 and double
  quantisation actually do, the results table with honest analysis, and 40
  interview questions with model answers.
- `results/part2/COMPARISON.md` — auto-generated tables and side-by-side generations.
- `results/part1/samples.md` — watch a model learn English from nothing.
