# ARCHITECTURE.md

Design notes, derivations, measured results, and interview preparation for a
two-part project: a GPT trained from scratch, and a full-fine-tuning vs LoRA vs
QLoRA comparison run entirely on a 4 GB laptop GPU.

**Hardware this was actually run on:** NVIDIA GeForce RTX 3050 Laptop GPU, Ampere
(compute capability 8.6), 4096 MB VRAM, Windows 11 with the WDDM driver model.
PyTorch 2.13.0+cu126, Python 3.14.

> **The number that shaped every decision in this project:** the card has 4096 MB,
> but with the Windows desktop running, **only ~3300 MB is actually free**. The
> display, the compositor, and the browser take ~790 MB before Python starts. Then
> the CUDA context itself takes another ~250-300 MB the moment you touch the GPU.
> The real budget for tensors is closer to **3.0 GB**, not 4 GB. Every "will it
> fit?" calculation below uses the real number.

---

## Table of contents

**Phase 1 — RTX 3050, 4 GB, GPT-2** (complete; all numbers measured)

1. [Part 1: the from-scratch GPT](#part-1-the-from-scratch-gpt)
2. [The bridge: attention here vs attention in the induction-heads project](#the-bridge)
3. [Part 2: what LoRA actually does, mathematically](#part-2-what-lora-actually-does-mathematically)
4. [What the Q in QLoRA adds](#what-the-q-in-qlora-adds)
5. [Experimental design](#experimental-design)
6. [Results](#results)
7. [Honest analysis of trade-offs](#honest-analysis-of-trade-offs)

**Phase 2 — Kaggle P100 / Colab T4, ~16 GB, Qwen2.5-3B/7B** (run on a Colab T4, August 2026; no 7B LoRA record)

8. [Phase 2: does any of this hold at modern scale?](#phase-2--does-any-of-this-hold-at-modern-scale)

**Both phases**

9. [Likely interview questions](#likely-interview-questions) — 40, with model answers
10. [What you should manually verify](#what-you-should-manually-verify)

---

## Part 1: the from-scratch GPT

### Architecture

A decoder-only transformer in the nanoGPT mould, implemented in
[`part1_scratch_gpt/model.py`](part1_scratch_gpt/model.py):

| Component | Choice | Why |
|---|---|---|
| Layers | 6 | Enough depth for multi-step circuits (an induction head needs at least two layers to compose with a previous-token head) |
| Heads | 6 | Head size 64, the standard per-head width |
| Embedding dim | 384 | 6 x 64 |
| Context | 256 chars | Fits comfortably in VRAM; long enough for the repeated-sequence probe |
| Vocab | 65 | Character-level; the whole vocabulary is the set of distinct chars in the file |
| Params | 10.67 M (non-embedding) | Trains to convergence in minutes on this GPU |
| Positional encoding | Learned absolute (`wpe`) | What GPT-2 uses; simplest thing that works |
| Norm placement | Pre-norm | Keeps a clean identity path through the residual stream |
| Precision | bf16 autocast | Ampere has native bf16, so no GradScaler needed |

### Why character-level

Removing the tokenizer removes a whole class of "is my data pipeline wrong?"
questions — the vocabulary is inspectable by eye. It also makes progress
*legible*: a char-level model has to learn spelling and word boundaries from
nothing, so the difference between iteration 0 and iteration 5000 is obvious in
the samples rather than requiring a metric to detect.

Part 2 uses GPT-2's real BPE tokenizer, so the project covers both.

### Design details worth knowing

**Weight tying.** `wte.weight` and `lm_head.weight` are the same tensor. The map
from token id to embedding is reused, transposed, as the map from final hidden
state to logits. Saves `vocab_size x n_embd` parameters and empirically helps
small models. It also means the output layer's "what does this token look like"
representation is forced to agree with the input layer's.

**Scaled residual init.** Every `c_proj` weight (the output projection of both
attention and MLP) is initialised with std `0.02 / sqrt(2 * n_layer)` instead of
`0.02`. With `n_layer` blocks each adding into the residual stream, the stream's
variance grows linearly in depth. Scaling the writes keeps it stable at
initialisation. Without this, deep stacks start with a badly-conditioned residual
stream.

**Two attention implementations.** `CausalSelfAttention` has an `explicit_attention`
flag. Off (training default), it calls `F.scaled_dot_product_attention`, which
fuses the whole operation and never materialises the `(B, nh, T, T)` matrix. On,
it computes `softmax(QK^T/sqrt(d) + mask) @ V` step by step and caches the
probabilities. They are mathematically identical; the explicit path exists so the
induction probe can read the attention patterns, and so the code shows the actual
math rather than hiding it in a kernel call.

---

## The bridge

### Attention here vs attention in the induction-heads project

The `CausalSelfAttention` module in Part 1 is *the same mechanism* studied in the
induction-heads reproduction. The mapping is exact:

| Interpretability framing | Code |
|---|---|
| `W_Q`, `W_K`, `W_V` | `c_attn`, one fused `(C -> 3C)` projection, then `.split()`. Three separate matrices, stored together for one efficient GEMM instead of three. |
| Attention pattern `A` | `softmax(QK^T / sqrt(head_size) + causal_mask)` |
| `W_O` | `c_proj` |
| QK circuit ("where do I read from") | `q @ k.transpose(-2,-1)` and its softmax |
| OV circuit ("what do I copy") | `attn @ v` followed by `c_proj` |
| Residual stream | the variable `x` threaded through `Block.forward` |

The `Block.forward` body is literally `x = x + attn(ln(x)); x = x + mlp(ln(x))` —
each sub-layer *reads* from the residual stream and *writes* an update back. That
is the residual-stream picture from the interpretability literature, in code.

### What is genuinely different from the induction-heads work

In the interpretability project the model was a fixed object to be analysed. Here
it is trained from random init, which surfaces things analysis alone does not:

- **Induction heads are not built in — they have to emerge.** Nothing in
  `model.py` encodes "attend to the token after the previous copy of me". If that
  behaviour appears, training put it there.
- **The objective is next-token prediction over natural text**, not a synthetic
  pattern-completion task. Induction is one of many circuits competing to reduce
  loss.
- **Scale changes what forms.** A 6-layer, 10.7M-parameter char model trained on
  1M characters is far below the scale where Olsson et al. observed a sharp
  induction-head phase change.

### So this project *measures* it rather than asserting it

Two scripts turn the connection into an experiment:

**[`part1_scratch_gpt/induction_probe.py`](part1_scratch_gpt/induction_probe.py)** —
runs the standard test on the from-scratch model. Feed a random token sequence
repeated twice, `[t_0 ... t_{L-1}, t_0 ... t_{L-1}]`. Because the tokens are
uniformly random, no n-gram statistic helps predict the second half; the only way
to beat chance is to notice the repeat and copy. It reports, per `(layer, head)`:

- `induction_score` — mean attention from query `i` in the second copy to key
  `i - L + 1`, the position immediately after the match in the first copy.
- `prev_token_score` — mean attention from `i` to `i-1`, identifying the early
  previous-token heads that induction heads compose with.
- `in_context_learning_score` — loss on the first copy minus loss on the second.
  Positive means the model got better purely from having seen the tokens earlier
  in the same context. This is in-context learning, measured directly.

**[`common/induction.py`](common/induction.py)** — the same metric applied to
GPT-2 in Part 2, run *before and after* each fine-tuning method. This asks a
question the two halves of the project combine to make answerable:

> Does fine-tuning damage pretrained induction circuits, and does the method
> change how much damage is done?

There is a concrete reason to expect a difference. Full fine-tuning can move any
of the 124M weights, including the exact `W_Q`/`W_K` entries implementing an
induction head's QK circuit. LoRA constrains each update to rank `r`: with `r=8`
on a `768 x 2304` matrix, the update is confined to an 8-dimensional subspace out
of 768. It is *structurally* harder for LoRA to overwrite a pretrained circuit,
because it lacks the degrees of freedom. Whether that shows up at this scale and
step count is an empirical question — see [Results](#results).

Running the probe on QLoRA *before* any training step also isolates a separate
question: does 4-bit quantisation alone damage the circuits? Attention patterns
depend on small differences between logits, so this is not obviously safe.

---

## Part 2: what LoRA actually does, mathematically

### The setup

Take one pretrained linear layer with weight `W_0`, mapping `R^k -> R^d`:

```
h = W_0 x                     W_0 in R^{d x k}
```

Fine-tuning learns an update `ΔW` so the adapted layer is:

```
h = (W_0 + ΔW) x
```

**Full fine-tuning** lets `ΔW` be any `d x k` matrix: `d * k` free parameters, and
in practice it just overwrites `W_0` in place.

**LoRA** constrains `ΔW` to be low rank by writing it as a product of two thin
matrices:

```
ΔW = (α / r) · B A          B in R^{d x r},  A in R^{r x k},  r << min(d, k)
```

so the forward pass becomes:

```
h = W_0 x  +  (α / r) · B (A x)
     ↑                    ↑
   frozen            trainable
```

### Why the parentheses matter

Never form `BA` explicitly. Computing `B(Ax)` costs `O(kr + dr)`; forming the
`d x k` product `BA` first costs `O(dkr)` and allocates a matrix as large as the
original weight — throwing away the entire point. `A x` maps down to `r`
dimensions, then `B` maps back up. The information bottleneck is the `r`-dim
intermediate.

### The parameter count, concretely

GPT-2 small's fused QKV projection (`c_attn`) has `k = 768` in, `d = 2304` out:

| | Parameters |
|---|---|
| Full `ΔW` for one `c_attn` | `768 × 2304` = **1,769,472** |
| LoRA `r=8` for one `c_attn` | `8 × (768 + 2304)` = **24,576** |
| Ratio | **1.39 %** |

Across all 12 layers: `12 × 24,576` = **294,912** trainable parameters, against
124,439,808 total. That is **0.237 %** of the model.

> **A counting trap this project hit and fixed.** `bitsandbytes` packs two 4-bit
> weights per `uint8`, so `p.numel()` on a `Params4bit` tensor reports *half* the
> true count. Counting naively makes GPT-2 small look like an 82M model and
> inflates "trainable %" by ~1.5x. `count_logical_params()` in
> [`finetune.py`](part2_finetuning/finetune.py) doubles `Params4bit` counts.
> Verified: 12 blocks × 7,077,888 quantised weights = 84,934,656 logical, stored
> as 42,467,328 `uint8`; adding unquantised embeddings and norms recovers exactly
> 124,439,808.

### Initialisation: `A` random, `B` zero

```
A ~ N(0, σ²)        B = 0        =>   ΔW = BA = 0  at step 0
```

So **the adapted model at initialisation is exactly the pretrained model.** No
random perturbation of a good solution, no warmup needed to recover from damage
you inflicted yourself.

Why not both zero? Then the gradients are

```
∂L/∂A ∝ Bᵀ (…) = 0          ∂L/∂B ∝ (…) Aᵀ = 0
```

— an exact saddle point, and training never leaves it. Why not both random? Then
`BA ≠ 0` and you have injected noise into a carefully pretrained function before
the first step. Exactly one must be zero; the convention is `B`.

### The `α / r` scaling

The output is scaled by `α / r`. As `r` grows, `BA` is a sum of more rank-1 terms
and its typical magnitude grows with `r`, so dividing by `r` keeps the update's
scale roughly constant. The practical payoff: **you can change `r` without
re-tuning the learning rate.** Common settings are `α = 2r` (used here) or
`α = r`.

### Why low rank captures useful adaptation

Three arguments, increasing in strength:

**1. Conceptual.** Pretraining learned the features. Fine-tuning on a narrow task
mostly *re-weights and recombines* features that already exist — amplify these
directions, suppress those, sharpen an output format. Those are low-dimensional
operations. Learning genuinely *new* features would need high rank, and that is
precisely the regime where LoRA underperforms.

**2. Measured intrinsic dimension.** Aghajanyan et al. (2020) asked: what is the
smallest random subspace you can restrict optimisation to and still reach ~90 % of
full fine-tuning performance? For RoBERTa across many GLUE tasks the answer is in
the hundreds to low thousands of dimensions, out of 355M parameters. The
fine-tuning solution manifold near the pretrained point really is low-dimensional.

**3. The spectrum of `ΔW` from *full* fine-tuning.** The LoRA paper examined the
singular values of the update that unconstrained full fine-tuning actually
produces, and found them heavily concentrated in a few directions. By the
Eckart–Young theorem the error of the best rank-`r` approximation is

```
|| ΔW − ΔW_r ||_F²  =  Σ_{i > r} σ_i²
```

so if the spectrum decays quickly, a small `r` loses very little. **LoRA imposes as
a constraint the structure that full fine-tuning discovers on its own.**

### Where the memory actually goes — and what LoRA does *not* save

This is the part most write-ups get wrong, and it is directly measurable here.

Training memory has four components:

```
weights  +  gradients  +  optimizer state  +  activations
```

Per parameter, for AdamW:

| | Full FT (fp32) | LoRA (bf16 frozen base) |
|---|---|---|
| Weights | 4 bytes | 2 bytes |
| Gradients | 4 bytes | 0 for frozen base |
| AdamW `exp_avg` + `exp_avg_sq` | 8 bytes | 0 for frozen base |
| **Total per base param** | **16 bytes** | **2 bytes** |

For GPT-2 small (124M): full fine-tuning needs **~1.99 GB** before a single
activation exists. Against a real budget of ~3.0 GB, that leaves ~1 GB for
activations, the CUDA context, and cuBLAS workspaces. For GPT-2 medium (355M):
`355e6 × 16` = **5.68 GB**, which exceeds the card's total physical memory. It
cannot fit, at any batch size, with any amount of cleverness that preserves
AdamW + fp32.

**But: LoRA does not meaningfully reduce activation memory.** To compute `∂L/∂A`
for an adapter in layer 1, gradients must propagate back from the loss through
layers 12, 11, ... 2. That requires the stored forward activations of every layer.
Freezing weights removes *parameter*-associated memory; it does not remove the
activation graph.

The consequences are worth internalising:

- At small batch and short sequence, parameter memory dominates -> LoRA looks
  spectacular.
- At large batch or long sequence, activation memory dominates -> LoRA's *relative*
  advantage shrinks, and you still need gradient checkpointing.
- "LoRA fixes OOM" is false in general. It fixes *optimizer-state* OOM.

---

## What the Q in QLoRA adds

QLoRA (Dettmers et al., 2023) = **frozen base weights stored in 4-bit** + ordinary
LoRA adapters on top. Three ingredients.

### 1. NF4 — 4-bit NormalFloat

Plain `int4` places its 16 quantisation levels at evenly spaced intervals. But
trained neural network weights are not uniformly distributed — they are
approximately zero-centred Gaussian. Evenly spaced levels waste most of their
resolution on the tails, where almost no weights live, and are too coarse near
zero, where almost all of them are.

NF4 instead places the 16 levels at the **quantiles of a standard normal**, so
each level carries roughly equal probability mass. For normally distributed data
this is information-theoretically optimal in the sense of minimising expected
quantisation error per level.

Two details that matter:

- **Zero is exactly representable.** The level set is constructed asymmetrically to
  include exact 0, so zero weights stay exactly zero rather than drifting.
- **Quantisation is block-wise, in blocks of 64.** Each block stores its own
  `absmax` scale `c`, and weights are normalised into `[-1, 1]` before lookup:

  ```
  store:      w_q   = NF4_quantize(w / c),     c = max(|w|) over the block
  reconstruct: ŵ    = c · NF4_lookup(w_q)
  ```

  Block-wise scaling is what makes outliers survivable: one enormous weight ruins
  the resolution of its own 64-element block and nothing else. A single global
  scale would let one outlier destroy the whole tensor.

### 2. Double quantisation

The per-block scales are themselves fp32 — one 32-bit number per 64 weights:

```
32 bits / 64 weights = 0.5 bits per weight
```

That is a **12.5 % overhead on top of a 4-bit format**, which is embarrassing. So
QLoRA quantises the scales too: the fp32 scales are quantised to 8-bit in blocks
of 256, with one fp32 scale-of-scales per block.

```
new overhead = 8/64  +  32/(64 × 256)  =  0.125 + 0.002  ≈  0.127 bits per weight
saving       ≈ 0.5 − 0.127 ≈ 0.373 bits per weight
```

Effective storage: **~4.127 bits per parameter** instead of ~4.5.

### 3. Paged optimizers

NVIDIA unified memory is used to page optimizer state to CPU RAM when a spike
would otherwise OOM. Mostly relevant for very large models; with LoRA the
optimizer state is tiny to begin with, so it does little in this project.

### The key question: why doesn't quantising the base destroy training?

This is the crux, and there are five distinct reasons.

**1. The base is frozen, so quantisation error is a fixed perturbation, not noise.**
The error does not resample each step. You are simply fine-tuning a slightly
different function `f_q` instead of `f`, and `f_q` is *constant* for the entire
run. Gradient descent finds adapters appropriate to `f_q` — including adapters
that partially *compensate* for the quantisation error. Contrast quantisation-aware
training of *trainable* weights, where the error moves as the weights move and the
optimisation problem is genuinely harder.

**2. 4-bit is a storage format, not a compute format.** In the forward pass, each
block is dequantised to bf16 immediately before its matmul:

```
W_bf16 = c · NF4_lookup(W_nf4)        # dequantise
h      = W_bf16 @ x                    # ordinary bf16 GEMM
```

The arithmetic is bf16 throughout. There is no 4-bit multiplication happening.

**3. Gradients reach the adapters in bf16.** The backward pass computes
`∂L/∂x = W_deqᵀ · ∂L/∂h` using the dequantised weights, in bf16. Since the base is
frozen we never compute `∂L/∂W` for it, so **no gradient ever has to be
represented in 4 bits.**

**4. The adapters are never quantised — and this is what makes it work.** They stay
in bf16/fp32. If they were 4-bit, the optimizer update `w ← w − lr · g` would
round straight back to `w` for any update smaller than a quantisation step, and
training would stall completely. High precision is required exactly where values
*change*, and 4-bit is tolerable exactly where they *don't*. Keeping adapters in
full precision costs almost nothing because they are ~0.2 % of the parameters.

**5. Empirically it holds.** Dettmers et al. report 4-bit NF4 + LoRA matching
16-bit full fine-tuning across their benchmark suite. The adapters have enough
capacity to recover the small capability lost to quantisation.

> **One-line summary:** the quantisation error is absorbed into the thing being
> *adapted*, never into the *adaptation*.

### What QLoRA costs

- **Speed.** Unpacking the weights is real work on every forward and backward matmul.
  QLoRA is typically *slower per step* than plain LoRA despite using less memory.
- **A small quality floor** from the residual quantisation error.
- **Complexity**, and a hard dependency on `bitsandbytes` kernels.

QLoRA is the right choice when the base model does not fit in bf16. When it does
fit, plain LoRA is usually faster for the same quality — which is exactly what this
project set out to test rather than assume.

---

## Experimental design

### Fairness controls

The comparison is only meaningful if the methods differ and nothing else does.
[`part2_finetuning/finetune.py`](part2_finetuning/finetune.py) contains **one**
training loop; the three methods differ **only** in `build_model()`.

Held identical across every run:

- Dataset, filtering, and train/val split (same seed)
- Batch composition and order (`DataLoader` with a seeded generator)
- Micro-batch size 4, gradient accumulation 4 -> effective batch 16
- Optimizer steps (300), warmup (20), cosine decay, grad clip 1.0
- Max sequence length 256, dynamic padding
- Loss masking (response tokens only)
- Evaluation protocol and generation settings (greedy, fixed prompts)

### What legitimately differs, and why

| | Full FT | LoRA | QLoRA |
|---|---|---|---|
| Learning rate | 2e-5 | 2e-4 | 2e-4 |
| Base weight dtype | fp32 | bf16 | NF4 (bf16 compute) |
| Trainable | all | adapters | adapters |

**The learning rate difference is not a fudge.** Full fine-tuning moves 124M
weights that are already near a good solution; a large LR destroys pretrained
features. LoRA starts from an exact zero-function and must travel much further in
the same number of steps. Forcing both to one LR would not be fair — it would
cripple one of them. These are the standard values from the respective papers, and
both are recorded in every result JSON.

### Each run is a separate process

`run_all.py` launches every configuration as a fresh subprocess. This is not
incidental:

- PyTorch's caching allocator does not return freed memory to the driver, so a
  second run in the same process starts with an inflated baseline.
- Fragmentation left by full fine-tuning would make LoRA look worse than it is.
- Whichever method ran first would absorb the ~250-400 MB CUDA context cost and
  the rest would appear to get it free.
- After an OOM the process is in a degraded state and nothing measured afterwards
  is trustworthy.

`torch.cuda.empty_cache()` is not sufficient — it does not release the CUDA
context or fully undo fragmentation.

### Three memory numbers, not one

[`common/memory.py`](common/memory.py) reports all three, because the gaps matter:

1. **`torch_allocated_peak`** — peak bytes in live tensors. Matches back-of-envelope
   math. Excludes the CUDA context, cuBLAS workspaces, and fragmentation.
2. **`torch_reserved_peak`** — peak size of the caching allocator's pool. The gap
   over (1) is fragmentation and cached-but-unused blocks.
3. **`device_peak_used`** — what the card actually gave up, sampled by a polling
   thread via `torch.cuda.mem_get_info()`. Includes everything.

**(3) is the number that determines whether you OOM.** Quoting only (1) is how
people convince themselves something fits when it does not. On a 4 GB card the gap
is a large fraction of the budget.

*Windows note:* under WDDM, `nvidia-smi` cannot report per-process VRAM — it prints
`N/A`. Hence `mem_get_info()` plus a recorded baseline rather than parsing
`nvidia-smi`.

### The task

Instruction following on **Databricks Dolly-15k** (human-written, CC-BY-SA,
ungated), filtered to context-free instruction/response pairs so sequences stay
short and the task is purely "follow the instruction".

Format:

```
### Instruction:
{instruction}

### Response:
{response}<|endoftext|>
```

**Loss is masked to the response tokens** (`labels = -100` on the prompt). Two
reasons:

1. *Training* — we want "given this instruction, produce this response", not
   "get better at generating instructions".
2. *Evaluation* — perplexity is only comparable if measured on the same tokens.
   Whole-sequence perplexity is diluted by prompt tokens that every method models
   about equally well, compressing exactly the differences we are trying to see.

Base GPT-2 saw no instruction data during pretraining, so there is real headroom:
given `### Instruction: ...` it will happily continue generating more
instruction-shaped text instead of answering.

---

## Results

All numbers below were measured on the RTX 3050 4 GB described at the top. Nothing
here is estimated or copied from a paper.

### Part 1 — the from-scratch GPT

10.67 M non-embedding parameters, 6 layers, 6 heads, `n_embd` 384, context 256,
character-level vocabulary of 65.

| | Value |
|---|---|
| Training time | **9.2 min** (5000 iterations) |
| Peak VRAM (torch allocated) | **913 MB** |
| Loss at iteration 0 | 4.3026 (`ln(65)` = 4.174, so initialisation is correct) |
| Best validation loss | **1.4640** at iteration 2500 |
| Validation loss at 5000 | 1.5048 |
| Train loss at 5000 | 0.9127 |

**The model overfits, and the run was not stopped early to hide it.** Validation
loss bottoms out at iteration 2500 and then *rises* for the remaining 2500
iterations while training loss keeps falling from 1.15 to 0.91. That gap is the
textbook signature of a 10.7 M-parameter model memorising a 1 M-character corpus.
The right fix is early stopping at ~2500, or more data; the reason it is reported
rather than fixed is that the divergence is the most instructive thing in the
curve.

Sample quality over training (same prompt, same sampling seed, temperature 0.8,
top-k 200 — only the weights differ):

| Iteration | Sample |
|---|---|
| 0 | `Yneqqdb-KwknBqvNjv$$BkklJaff?H,b;n-nOklYWBqJvvY&` |
| 500 | `YORK:` / `Sir, no stains prection my lords.` |
| 2000 | `You must will stay to sleep my brother's brother / Shall be confess'd to excuse against him:` |
| 5000 | `Yet mis-sworn stains are at my brother's breast, / And stand before the heavens of his molehill.` |

By iteration 500 it has learned the speaker-name convention, line breaks, and
mostly-real words. By 2000 the syntax is largely valid English. Semantics never
arrive — this is a 10.7 M-parameter character model, and it is producing
plausible-sounding Shakespeare-shaped text without meaning.

### Part 1 — does it grow induction heads?

**No. And that is the interesting part.**

| Metric | `random` mode | `natural` mode |
|---|---|---|
| Strongest **previous-token** head | **0.9075** (L0H2) | **0.9494** (L0H0) |
| Strongest **induction** head | 0.0060 (L1H0) | 0.0124 (L5H3) |
| Chance level | 0.0050 | 0.0050 |
| Induction / chance | **1.2x** | **2.5x** |
| In-context learning score | +0.239 (unreliable, see below) | **−0.005** |

Reading this honestly:

- **Previous-token heads formed strongly and unambiguously.** L0H0 and L0H2 put
  0.90-0.95 of their attention mass on the immediately preceding token. Half of
  the induction circuit is present.
- **Induction heads did not form.** Peak induction attention is 1.2-2.5x chance,
  which is not a circuit — it is noise.
- **The in-context learning score confirms it.** In `natural` mode, where the model
  is in-distribution (loss 1.48, well below the 4.17 uniform baseline), the ICL
  score is **−0.005**: seeing the exact same 100 characters earlier in the context
  gave the model *no* measurable advantage.

The `random` mode initially reported a *positive* ICL score of +0.239, which looks
like evidence of induction. It is not: both losses in that mode are ~11.2, far
*above* the 4.17 uniform-random baseline, meaning the model was so far
off-distribution it was doing worse than guessing. A model flailing on unfamiliar
input can post a positive score without doing any copying. This is why the probe
runs both modes and why the verdict logic keys on the attention metric rather than
the loss delta.

**Why no induction heads?** TinyShakespeare contains essentially no exact repeated
token sequences, so nothing in the objective rewards copy-from-context. The model
is also 6 layers and 10.7 M parameters trained on 1 M characters — orders of
magnitude below the scale at which Olsson et al. observed the induction phase
change. The circuit is not absent because the architecture cannot express it; it
is absent because nothing paid for it.

### The contrast that makes the point

The same metric, on real pretrained models:

| Model | Params | Strongest induction head | ICL score |
|---|---|---|---|
| From-scratch GPT (this project) | 10.7 M | **0.0124** | **−0.005** |
| GPT-2 small | 124 M | **0.9308** (L5H1) | **+11.31** |
| GPT-2 medium | 355 M | **0.9713** (L9H9) | **+11.20** |

GPT-2's L5H1 puts **93 %** of its attention exactly on the induction offset, and
its loss on the repeated half drops from 11.3 to 0.15 — it essentially memorises
the sequence on sight. Identical architecture, identical probe, identical metric.
The only differences are scale and training data, and they are the difference
between "no circuit" and "textbook circuit".

### Part 2 — GPT-2 small (124 M)

Micro-batch 4 x gradient accumulation 4 (effective batch 16), 300 optimizer steps,
max sequence 256, LoRA `r=8` / `α=16` on `c_attn`.

| Method | Trainable params | % of model | Peak alloc | Peak reserved | Fits in 4 GB? | Time | s/step | Val loss | Val PPL |
|---|---|---|---|---|---|---|---|---|---|
| Base (untuned) | — | — | 821 MB | 1650 MB | yes | — | — | 3.2734 | **26.40** |
| **Full fine-tune** | 124,439,808 | 100 % | 3699 MB | **5766 MB** | **NO — spilled to host RAM** | 3.63 min | 0.681 | 2.7427 | **15.53** |
| **LoRA** | 294,912 | **0.236 %** | 1699 MB | 4036 MB | marginal | **1.85 min** | **0.322** | 2.7934 | **16.34** |
| **QLoRA** | 294,912 | **0.236 %** | 1838 MB | 4126 MB | marginal | 2.52 min | 0.422 | 2.8230 | **16.83** |
| Full FT @ realistic cap | 124,439,808 | 100 % | 3060 MB | 3250 MB | **NO — clean OOM** | — | — | — | — |

### Rank ablation — testing the low-rank claim directly

The theory section argues that fine-tuning updates are intrinsically low-rank. That
is a testable claim, so here it is tested. Same task, same 300 steps, same
everything except `r` (with `α = 2r` throughout):

| Rank | Trainable params | % of model | Adapter size | Val loss | Val PPL | **% of full-FT gain recovered** |
|---|---|---|---|---|---|---|
| — (base) | — | — | — | 3.2734 | 26.40 | 0 % |
| **r = 1** | 36,864 | **0.030 %** | 153 KB | 2.8487 | 17.27 | **80.0 %** |
| **r = 4** | 147,456 | 0.118 % | 585 KB | 2.8102 | 16.61 | **87.3 %** |
| **r = 8** | 294,912 | 0.236 % | 1161 KB | 2.7934 | 16.34 | **90.5 %** |
| **r = 16** | 589,824 | 0.472 % | 2313 KB | 2.7781 | 16.09 | **93.3 %** |
| **r = 32** | 1,179,648 | 0.939 % | 4617 KB | 2.7672 | 15.91 | **95.4 %** |
| Full fine-tune | 124,439,808 | 100 % | ~500 MB | 2.7427 | 15.53 | 100 % |

("% of full-FT gain recovered" is measured in loss, not perplexity, since loss is
the quantity being optimised: `(loss_base − loss_method) / (loss_base − loss_full)`.)

One task, one seed, one learning rate per method, and the full fine-tuning in the last
row only finished by paging. Within those limits:

- **Rank 1 — a single direction per weight matrix, 36,864 parameters, 0.03 % of the
  model — recovers 80 % of what full fine-tuning achieves.** A rank-1 update is the
  most constrained non-trivial adaptation that exists, and it still captures most
  of the benefit.
- **Rank 32, at under 1 % of parameters, recovers 95.4 %**, landing within 2.4 %
  perplexity of full fine-tuning.
- The curve shows sharp diminishing returns: going 1 → 4 buys 7.3 points of
  recovered gain, while 8 → 32 buys only 4.9 points for **4x** the parameters.
  Each doubling of `r` past 8 yields roughly 2-3 points.

This is the shape the intrinsic-dimensionality hypothesis predicts: if the useful update
needed full rank, rank 1 should do badly. It is indirect evidence. The singular values of
the full fine-tuning update were not inspected, because those weights were not kept, and
rank 1 in every layer is still 12 separate directions.

> **Do not read the `s/step` column for these runs.** The ablation ran while the
> desktop's VRAM baseline had drifted upward, so several runs were intermittently
> paging: r=1 recorded 5.38 s/step and r=4 recorded 1.52 s/step, which is a memory
> artefact and not a property of rank (rank barely affects compute — the adapter
> matmuls are tiny next to the frozen base). The r=1 run started with only 2068 MB free,
> the others with 3306 MB. The r=8 figure of 0.322 s/step is the fastest, but that run
> also reserved more than was free (4036 MB), so it isn't clean either. **The quality numbers are unaffected**, since
> validation loss does not depend on how fast the steps ran.

### Part 2 — GPT-2 medium (355 M)

**Different configuration:** micro-batch 1 x accumulation 16 (same effective batch
16), 150 steps. Micro-batch 4 does not fit at this model size — see [the paging
cliff](#the-paging-cliff-that-nearly-invalidated-the-timings). Compare rows
*within* this table, not across the two model tables.

| Method | Trainable params | % of model | Peak alloc | Peak reserved | Fits in 4 GB? | Time | s/step | Val loss | Val PPL |
|---|---|---|---|---|---|---|---|---|---|
| Base (untuned) | — | — | 1753 MB | 2564 MB | yes | — | — | 2.8862 | **17.92** |
| **Full fine-tune** | 354,823,168 | 100 % | 3143 MB at OOM | 3216 MB at OOM | **NO — clean OOM** | — | — | — | — |
| **LoRA** | 786,432 | **0.221 %** | 1379 MB | 1908 MB | yes | **6.09 min** | **2.216** | 2.5451 | **12.74** |
| **QLoRA** | 786,432 | **0.221 %** | **1220 MB** | **1348 MB** | yes | 10.16 min | 3.706 | 2.5671 | **13.03** |

> **On timing variance.** GPT-2 medium QLoRA was run twice (the first result file
> was clobbered by a concurrent job and had to be regenerated). Memory and quality
> reproduced essentially exactly — 1220 MB allocated, 1348 MB reserved, PPL 13.03
> both times — but **wall-clock did not**: 8.29 min / 2.983 s per step on the first
> run versus 10.16 min / 3.706 s on the second, a 24 % swing from nothing but
> ambient desktop VRAM pressure. The table reports the second (current artifact).
>
> The direction of the LoRA-vs-QLoRA speed result is stable across both
> measurements — QLoRA was slower every time — but treat the *magnitude* as
> 35-67 % rather than a precise figure. Memory and loss are far more reproducible
> than timing on a machine that is also driving a display.

**Adapter sizes on disk:** 1161 KB (small), 3084 KB (medium) — against ~500 MB and
~1.4 GB for the corresponding full checkpoints.

### The full fine-tuning failure, documented properly

Full fine-tuning of GPT-2 medium fails, and it fails in two different ways
depending on how the machine is configured. Both are recorded because the
difference between them is a trap.

**With Windows' CUDA system-memory fallback active (the default):** no error at
all. The run proceeds at **28,140 ms per step**, against 681 ms/step for the same
method on GPT-2 small, which is a third the size and was itself paging — **41x slower**
(seen before the run was stopped, not saved in any file), projecting to ~2.4 hours for 300
steps. It was killed after 20 minutes. Nothing in the output says "you are out of
memory"; it just crawls.

**With the allocator hard-capped at genuinely-available VRAM
(`--vram-cap-fraction 0.80`):** a real error, immediately.

```
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 94.00 MiB.
GPU 0 has a total capacity of 4.00 GiB of which 0 bytes is free.
```

recorded at 3143 MB allocated / 3216 MB reserved.

The arithmetic predicted this exactly: `355e6 params × 16 bytes/param` = **5.68 GB**
of weights, gradients and AdamW moments, on a card with 4.00 GB total and ~3.3 GB
actually free. No batch size fixes it, because parameter memory does not depend on
batch size.

**And the same is true of GPT-2 small, which only *appeared* to succeed.** Its peak
*reserved* was **5766 MB on a 4096 MB card** — 1.4x the physical memory. It did not
fit either; Windows paged it over PCIe. Under a realistic cap it OOMs at 3060 MB.
Reporting "full fine-tuning of GPT-2 small works on 4 GB" would have been wrong,
and the only reason to know otherwise is that the reserved figure was recorded
alongside the allocated one.

### The paging cliff that nearly invalidated the timings

While debugging why GPT-2 medium was inexplicably slow, an isolated benchmark
(identical model, identical method, only batch size changed):

| Config | ms per micro-step | Device VRAM used |
|---|---|---|
| GPT-2 medium + LoRA, batch 1 | **179 ms** | 3472 MB |
| GPT-2 medium + LoRA, batch 4 | **6427 ms** | 4096 MB (saturated) |

**36x longer for 4x the data**, so about 9x slower per example, with no algorithmic
difference. (A one-off benchmark; its output was not saved.) Crossing the VRAM ceiling converts a compute-bound job into a
PCIe-bound one. The signature to watch for is **high memory + low GPU utilisation**
(29 % here) + step times an order of magnitude off.

This is the reason the GPT-2 medium runs use micro-batch 1. The GPT-2 small runs did not
stay on the safe side of that cliff: they reserved more than was free, so their step times
are not a clean comparison.

### Induction-head preservation

Measured before and after training. For QLoRA, "before" is after quantisation but
before any gradient step, which isolates the effect of 4-bit quantisation alone.

| Run | Max induction (before) | Max induction (after) | ICL (before) | ICL (after) |
|---|---|---|---|---|
| `gpt2_base` | 0.9308 | 0.9308 | +11.312 | +11.312 |
| `gpt2_full` | 0.9308 | **0.9645** | +11.312 | +11.382 |
| `gpt2_lora` | 0.9316 | **0.9525** | +11.302 | +11.322 |
| `gpt2_qlora` | **0.9084** | 0.9354 | +11.285 | +11.351 |
| `gpt2-medium_lora` | 0.9751 | 0.9765 | +11.694 | +11.756 |
| `gpt2-medium_qlora` | **0.9521** | 0.9610 | +11.500 | +11.411 |

Two findings, one of which contradicts my prior:

**1. The hypothesis that LoRA preserves circuits better than full fine-tuning was
not confirmed.** All three methods left the induction heads intact — every one
slightly *increased* the strongest head's score, and ICL scores moved by less than 1 %.
Full fine-tuning, which had the most freedom, also moved it the most on GPT-2 small
(+0.034, against +0.021 for LoRA and +0.027 for QLoRA), but upwards.

The honest reading is that **300 steps at LR 2e-5 on 2000 examples is simply not
enough training to damage anything**, so the experiment does not discriminate
between the methods. It is a null result driven by insufficient training, not
evidence that full fine-tuning is safe in general. Testing the hypothesis properly
needs far more steps, a higher LR, or a more distant target domain.

**2. Quantisation alone measurably degrades the circuit — slightly.** Comparing the
"before" column of `qlora` against `base` isolates NF4 quantisation with zero
training:

- GPT-2 small: 0.9308 → **0.9084** (−2.4 %)
- GPT-2 medium: 0.9713 → **0.9521** (−2.0 %)

Small, consistent, and in the expected direction on both models. Training then
recovers most of it (0.9084 → 0.9354 and 0.9521 → 0.9610). This is a concrete instance of the argument in [the
QLoRA section](#the-key-question-why-doesnt-quantising-the-base-destroy-training):
quantisation perturbs the function, and the adapters compensate.

### Output quality — the part where perplexity flatters everyone

Same prompt, greedy decoding, identical settings:

> **Prompt:** `Why is the sky blue?`

| Run | Completion |
|---|---|
| `gpt2_base` | *"The sky blue is a color that is used to represent the color of the sky. It is a color that is used to represent the color of the sky. It is a color that is used to..."* (repeats until it hits the token limit — **never stops**) |
| `gpt2_full` | *"The sky blue is a color that is associated with the sun. It is a color that is associated with the sun."* (**stops**) |
| `gpt2_lora` | *"The sky blue is a color that is associated with the sky. It is a color that is associated with the sky..."* (**stops**) |
| `gpt2_qlora` | *"The sky blue is a color that is associated with the sky... It is associated with the sun, moon, and stars."* (**stops**) |
| `gpt2-medium_lora` | *"The sky blue is a color that is associated with the sun, the moon, and the stars."* (**stops**) |
| `gpt2-medium_qlora` | *"The sky blue sky is due to the sun's energy being absorbed by the atmosphere."* (**stops**, and is at least gesturing at physics) |

This prompt flatters them. Over all five sample prompts, answers that ended by
themselves before the 100-token limit:

| Run | Stopped by itself |
|---|---|
| `gpt2_base` | 0 of 5 |
| `gpt2_full` | 4 of 5 |
| `gpt2_lora` | 3 of 5 |
| `gpt2_qlora` | 3 of 5 |
| `gpt2-medium_base` | 0 of 5 |
| `gpt2-medium_lora` | 5 of 5 |
| `gpt2-medium_qlora` | 5 of 5 |

**What fine-tuning actually bought: format, not knowledge.** The base models never
stopped; the tuned ones often do, and the medium ones always did here. The others got
stuck repeating a line. Splitting the loss by token
([`loss_share.py`](part2_finetuning/loss_share.py)) shows how much of the gain is format:

| Run | First token of the answer | Stop token | All other tokens |
|---|---|---|---|
| `gpt2_lora` | 50 % | 15 % | 35 % |
| `gpt2_qlora` | 53 % | 16 % | 31 % |
| `gpt2-medium_lora` | 62 % | 21 % | 17 % |
| `gpt2-medium_qlora` | 66 % | 22 % | 12 % |

The first and last token of each answer are 4 % of the scored tokens and 65-88 % of the
gain. That behavioural change is real and worth having, but perplexity mostly measures it,
not better answers. Full fine-tuning is missing because its weights were not kept.

**None of them learned the answer.** Not one mentions Rayleigh scattering. The
correct summary is: *300 steps of instruction tuning on 2000 examples taught
124M-355M parameter models the shape of an answer, not its content.* Perplexity
improved a lot; factual quality barely moved. Anyone reporting only the perplexity
table would be overselling this.

---

## Honest analysis of trade-offs

### 1. Full fine-tuning wins on quality — where it can run at all

On GPT-2 small, full fine-tuning reached **PPL 15.53** against LoRA's 16.34 and
QLoRA's 16.83. LoRA gives up **5.2 %** relative perplexity; QLoRA gives up **8.4 %**.

So the usual claim that "LoRA matches full fine-tuning" is not quite what was
measured here. LoRA got *close*, not equal. Two caveats in both directions:

- Neither method's LR was swept. Full FT at 2e-5 and LoRA at 2e-4 are literature
  defaults, and a proper sweep could narrow or widen the gap.
- **n = 1.** A 5 % perplexity difference from a single seed is suggestive, not
  conclusive.

And it is moot on this hardware, because full fine-tuning **did not actually fit**
for either model. Its "win" on GPT-2 small was purchased with 5766 MB of reserved
memory on a 4096 MB card.

### 2. LoRA's real win is speed and headroom, not just memory

| | Full FT | LoRA | Ratio |
|---|---|---|---|
| Trainable params | 124,439,808 | 294,912 | **422x fewer** |
| Peak allocated | 3699 MB | 1699 MB | **2.2x less** |
| Time (300 steps) | 3.63 min | 1.85 min | **2.0x faster** |
| Checkpoint size | ~500 MB | **1.1 MB** | **440x smaller** |
| Perplexity | 15.53 | 16.34 | 5.2 % worse |

**Don't read the 2.0x as a property of LoRA.** The full fine-tuning run needed 5766 MB
on this card and was paging, and LoRA was near the limit too. LoRA does save the gradients
of 124M frozen weights and their AdamW updates, but how much time that saves when both
fit was not measured. What was measured is the practical case: on this card, LoRA took
half as long.

The 440x smaller checkpoint is the deployment argument. 100 task-specific variants
of GPT-2 small = 50 GB of full checkpoints, or 500 MB of base plus 110 MB of
adapters.

### 3. QLoRA did **not** beat LoRA here — and the reason is instructive

This is the result I most expected to go the other way.

| | GPT-2 small | GPT-2 medium |
|---|---|---|
| LoRA — peak allocated | **1699 MB** | 1379 MB |
| QLoRA — peak allocated | 1838 MB (**worse**) | **1220 MB** (better) |
| LoRA — s/step in the study | 0.322 (paging) | **2.216** |
| QLoRA — s/step in the study | 0.422 (paging) | 3.706 (**+67 %**) |
| LoRA — PPL | **16.34** | **12.74** |
| QLoRA — PPL | 16.83 (worse) | 13.03 (worse) |

**QLoRA was slower on both models and worse on quality on both.** On GPT-2 small it
also used *more* memory, which sounds impossible for a 4-bit method.

**Speed: the 4-bit blocks cause it.** The study's own times can't show this: both small
runs were paging, and the medium penalty was +35 % on one run and +67 % on a repeat. So
[`slowdown_cause.py`](part2_finetuning/slowdown_cause.py) measured it again with memory to
spare, switching on one difference at a time, on the same batches, three times each:

| ms per micro-step (mean of 3 runs) | LoRA | + fp32 upcast only | + 4-bit blocks only | QLoRA (both) | QLoRA slower by |
|---|---|---|---|---|---|
| gpt2 | 56 | 53 | 75 | 76 | +35 % |
| gpt2-medium | 96 | 99 | 146 | 144 | +49 % |

The fp32 upcast costs nothing measurable; the 4-bit blocks account for the whole
penalty. Unpacking every matrix twice, once forward and once backward, takes
12 ms on GPT-2 small and 26 ms on GPT-2 medium, out of 20 and 47 ms extra. What
the rest is (for example more and smaller GPU calls) was not broken down.

**Memory: the embedding fraction.** Quantisation only applies to the transformer
block weights; embeddings and the LM head are not quantised, and
`prepare_model_for_kbit_training` additionally upcasts LayerNorms and the head to
**fp32**.

| | GPT-2 small | GPT-2 medium |
|---|---|---|
| Embedding params | 39.4 M | 52.5 M |
| Total params | 124.4 M | 354.8 M |
| **Embeddings as % of model** | **31.7 %** | **14.8 %** |

On GPT-2 small, nearly a third of the model is un-quantisable, and the fp32 upcast
of a 38.6 M-parameter tied head costs more than 4-bit saves on the blocks — so
QLoRA comes out behind. On GPT-2 medium, only 15 % is un-quantisable and QLoRA
wins on memory as advertised (1220 MB vs 1379 MB), while still being slower.

**The honest generalisation:** QLoRA's benefit scales with the fraction of your
model that is quantisable transformer blocks. It is designed for 7B-70B models
where embeddings are a rounding error and the base model *cannot* fit in bf16 at
all. At 124M-355M on GPT-2's architecture, it solves a problem you do not have and
makes each step 35-49 % longer.

**If your model fits in bf16, use LoRA.** That is what these numbers say, and it is
the opposite of the impression you would get from the QLoRA paper's headline
result — which is about 65B models, where the calculus is completely different.

### 3b. The low-rank hypothesis held up under direct test

The [rank ablation](#rank-ablation--testing-the-low-rank-claim-directly) is the
closest this project comes to testing it: **rank 1 recovers 80 % of full fine-tuning's
gain with 0.03 % of the parameters**, and the curve saturates so fast that rank 32
(0.94 %) reaches 95.4 %.

That is what the hypothesis predicts. It is one task and one seed, compared with a full
fine-tuning run at a single learning rate, so it supports the claim and does not settle it.

### 4. The strongest practical result: scale beats method

| Configuration | Val PPL |
|---|---|
| GPT-2 small, **full** fine-tune | 15.53 |
| GPT-2 medium, **LoRA** | **12.74** |

**Fine-tuning a 3x larger model with 0.22 % of its parameters beat fully
fine-tuning a smaller model** — on the same 4 GB card and the same task, though it took
longer (6.1 min against 3.6), and the full fine-tuning did not really fit. The untuned
medium model already scores 17.92 against 26.40, so most of the lead was there before
any training.

This is the practical argument for parameter-efficient methods, stated the right
way round. It is not "LoRA is a cheaper way to do what full fine-tuning does". It
is **"LoRA lets you use a bigger base model than you could otherwise touch, and
base model quality dominates"**. Full fine-tuning of GPT-2 medium is impossible
here at any batch size; LoRA on it is routine, and it wins.

### 5. What none of the methods delivered

Every method learned *format* and none learned *content* (see the generation table
above). A 41 % perplexity improvement bought "answer the question and then stop",
which the base model could not do at all. It did not buy correct answers.

That ceiling is set by model scale and training budget, not by the choice among
full/LoRA/QLoRA. If the goal were an actually useful instruction-following model,
the right move is not a better PEFT method — it is a stronger base model
(Qwen2.5-0.5B, SmolLM2-360M) and more steps. The comparison here is valid *as a
comparison of methods*; it is not a demonstration that any of them produce a good
assistant at this scale.

### 6. Summary decision table

| Situation | Use | Why |
|---|---|---|
| Base fits in bf16, want max quality, have VRAM | **Full FT** | Best perplexity — 5 % better than LoRA here |
| Base fits in bf16, limited VRAM or fast iteration | **LoRA** | 2.2x less memory, ~5 % quality cost |
| Base does **not** fit in bf16 | **QLoRA** | The only option; each step took 35-49 % longer here, and twice as long at 3B |
| Many tasks, one base model | **LoRA/QLoRA** | 1-3 MB adapters, hot-swappable |
| Small model (<1 B) that already fits | **Not QLoRA** | Measured *worse* on memory, speed and quality |
| You can afford a bigger base model via PEFT | **Bigger base + LoRA** | Scale beat method by a wide margin |

---

## Phase 2 — does any of this hold at modern scale?

> **Naming.** Everything above is **Phase 1** (RTX 3050, 4 GB, GPT-2). Its two
> halves are called "Part 1" (from-scratch GPT) and "Part 2" (the fine-tuning
> comparison). **Phase 2** is a separate study on a **Kaggle P100 or Colab T4**
> (one notebook, both platforms), adding two modern scale points. Phase 1 is
> unchanged by it.

> ### STATUS: RUN ON A COLAB T4, 19 AND 24 AUGUST 2026
>
> Seven of the eight planned runs are recorded. The missing one is plain LoRA on 7B,
> which was expected to run out of memory; no record of it exists, so nothing below
> claims a result for it. The design, pinned revisions and prediction that follow were
> written before the runs and are left as they were.
>
> Source: [`phase2_colab/results/`](phase2_colab/results/PHASE2_RESULTS.md).

### What Phase 1 left unresolved

Phase 1 found that **QLoRA lost to LoRA on GPT-2 small** — slower, worse
perplexity, and *more* memory — and attributed it to the **embedding fraction**:
quantisation compresses only transformer-block `nn.Linear` weights, and GPT-2
small is 31.7 % embeddings, which stay in fp16. Phase 1 then explicitly refused to
generalise:

> *"Do not generalise that number to Llama-architecture models without
> re-measuring."*

Phase 2 is that re-measurement. It also fixes Phase 1's two self-identified
weaknesses: **n=1 seeds**, and a **2019-era architecture**.

### The four-point scale curve

| Scale point | Params | Non-quantisable | Tied embeddings? | Phase |
|---|---|---|---|---|
| GPT-2 small | 124 M | **31.65 %** | yes | 1 (measured) |
| GPT-2 medium | 355 M | **14.80 %** | yes | 1 (measured) |
| Qwen2.5-3B-Instruct | 3.09 B | **10.08 %** | yes | 2 (measured) |
| Qwen2.5-7B-Instruct | 7.62 B | **14.31 %** | **no** | 2 (QLoRA only) |

### The prediction — and why it is a sharp one

The interesting fact fell out of reading the configs: **Qwen2.5-7B unties its input
and output embeddings** (`tie_word_embeddings=False`), so it stores *two*
545 M-parameter fp16 matrices. Qwen2.5-3B ties them and stores one 311 M matrix.

The consequence is that the non-quantisable fraction is **not monotonic in model
size**: 7B (14.31 %) is *higher* than 3B (10.08 %).

That makes the embedding-fraction hypothesis falsifiable in a way a monotone
prediction would not be. Two stories that both explain Phase 1 diverge here:

- **"Embedding fraction drives it"** predicts **3B shows the largest QLoRA memory
  advantage of all four points — larger than 7B.**
- **"Bigger model, better QLoRA"** predicts 7B > 3B.

They cannot both be right.

#### Derived, not measured: theoretical base-weight compression

From published config arithmetic alone (`fp16 = 2 bytes/param`; NF4 ≈ 0.5
bytes/param on blocks, embeddings staying fp16):

| Model | Non-quantisable | fp16 base | NF4 base | **Compression** |
|---|---|---|---|---|
| GPT-2 small | 31.65 % | 0.249 GB | 0.121 GB | **2.05x** |
| GPT-2 medium | 14.80 % | 0.710 GB | 0.256 GB | **2.77x** |
| **Qwen2.5-3B** | 10.08 % | 6.172 GB | 2.010 GB | **3.07x** |
| **Qwen2.5-7B** | 14.31 % | 15.231 GB | 5.443 GB | **2.80x** |

Compression is **monotonically decreasing in embedding fraction**, and 7B
(14.31 % → 2.80x) lands almost exactly on GPT-2 medium (14.80 % → 2.77x) despite
being 21x larger. If measured peak memory tracks this ordering rather than model
size, the mechanism is confirmed.

> These are ceilings on base-weight storage, not predictions of peak training
> memory — activations, gradients, optimizer state and the CUDA context all sit on
> top, and Phase 1 showed those can dominate. The prediction under test is the
> **ordering**, not the absolute numbers.

### The 7B feasibility test

`7.62 B x 2 bytes = 15.23 GB` of fp16 base weights, against ~14.6 GiB usable on a
T4 (15 GB) or ~15.5 GiB on a P100 (16 GB). **Plain LoRA on 7B should OOM before training starts.** It is attempted
anyway and the failure recorded, exactly as Phase 1 did with full fine-tuning —
same reasoning: a documented failure with a real traceback is a result, and the
arithmetic that predicts it is the lesson.

### Design decisions

**Task: `dair-ai/emotion`, the publisher's official split** (16 000 / 2 000 / 2 000).
Verified locally: the label order in the dataset matches the hardcoded order, and
the classes are **9.4x imbalanced** (joy 33.5 %, surprise 3.6 %) — which is why the
headline metric is **macro-F1**, not accuracy. Accuracy would largely report how
well the model does on `joy` and `sadness`.

**Scoring: MMLU-style multiple choice with single-token answers.** Options are
presented as `A.`-`F.` and the model's logits over the six letter tokens at the
answer position give a proper distribution over classes in **one forward pass**.
Verified: `A`-`F` are single, distinct tokens with **identical ids (32-37) in both
Qwen tokenizers**.

The alternative — scoring the label words themselves — was tested and rejected.
`fear` tokenises to `['f', 'ear']`, so its class representative would be the
single letter `f`, a wildly generic token that would contaminate the base-model
baseline; and `surprise` has no single-token synonym at all in this vocabulary.

**Per-example option shuffling.** Instruction-tuned models have a measurable bias
toward particular option letters. With a fixed option order that bias would sit
directly inside the accuracy and calibration numbers. Shuffling per example with a
recorded seed makes the correct letter uniform by construction, so the bias
cancels in aggregate. The predicted-class histogram is recorded as a diagnostic.

**Calibration.** ECE (15 equal-width bins on top-1 confidence) before and after
fine-tuning, with a temperature fitted by LBFGS on **validation only** and applied
to test. Fitting temperature on test would let the model tune its own calibration
score. Note that temperature scaling cannot change any argmax, so macro-F1 is
invariant under it — the verify step asserts exactly that as a correctness check.

**3 seeds for the 3B head-to-head** (1337 / 2024 / 7), reported as mean ± sd. This
is Phase 1's stated biggest weakness, addressed. If the LoRA-QLoRA gap is smaller
than the pooled seed spread, the notebook reports **"statistically
indistinguishable"** rather than a winner.

**Test-split discipline.** The official test split is touched once, after all
configuration is final. The notebook has a `TEST_SPLIT_UNLOCKED` flag so
hyperparameter iteration can be restricted to validation.

**Revision pinning and hash verification.** Model and dataset **commit SHAs**, not
names — a repo name is not a reproducibility guarantee. Raw per-example logits are
written to disk, SHA-256'd, and a `verify` cell recomputes macro-F1, ECE and NLL
from those files, so no reported number is claim-only.

| Artifact | Pinned revision |
|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `dair-ai/emotion` (`split`) | `cab853a1dbdf4c42c2b3ef2173804746df8825fe` |

### Why not Unsloth — deliberately choosing the slower option

Unsloth would make these runs substantially faster and lighter, and for a
production fine-tune it would be the correct choice. It is **not** used here.

Its fused kernels and custom autograd change both the memory profile and the step
time. Phase 2 exists to place two new points on a curve whose other two points were
measured with vanilla `transformers + peft + bitsandbytes`. Swapping the
implementation would mean the Phase 2 numbers measure *Unsloth versus
bitsandbytes* as much as *QLoRA versus LoRA*, and the cross-scale comparison — the
only reason this phase exists — would be meaningless.

**When the measurement is the deliverable, consistency beats speed.** The same
logic pins the library versions to Phase 1's set, except PyTorch: Colab supplied 2.11.0,
Phase 1 used 2.13.0.

### fp16 versus Phase 1's bf16 — a real numerical difference

Phase 1 ran on Ampere and used **bf16**, which has fp32's 8 exponent bits and
therefore cannot overflow in the way fp16 does; no `GradScaler` was ever needed.

Both Phase 2 targets lack bf16 entirely — the **T4 is Turing (7.5)** and the
**P100 is Pascal (6.0)**. Phase 2 therefore uses **fp16 + `GradScaler`**, and
`bnb_4bit_compute_dtype=torch.float16`, on either platform. Consequences that must
be stated rather than buried:

- fp16 has 5 exponent bits (max ~65504). Gradients can overflow to inf, and the
  scaler responds by *skipping* the step and halving the scale.
- **The notebook records `fp16_skipped_steps` and the skip rate.** A run skipping a
  meaningful fraction of steps has effectively trained for fewer steps than its
  peers and its comparison is compromised. This is a failure mode Phase 1 could
  not have, and it would be invisible without instrumenting for it.
- fp16 has *more* mantissa precision than bf16 (10 bits vs 7), so this is a
  trade of range for precision, not a strict downgrade.

Any Phase 2 vs Phase 1 timing comparison is therefore confounded by GPU generation
**and** precision, and is not made. Comparisons are within-phase.

### Results

Tesla T4, fp16, 250 steps, `dair-ai/emotion` test split (2,000 examples). Full tables,
hashes and gaps: [`PHASE2_RESULTS.md`](phase2_colab/results/PHASE2_RESULTS.md).

#### All runs

| Run | Macro-F1 untuned → tuned | ECE tuned, uncal → cal | Peak allocated | s/step | fp16 skips |
|---|---|---|---|---|---|
| qwen2.5-3b lora s7 | 0.4588 → **0.8412** | 0.0510 → 0.0241 | 10,199 MB | 1.854 | 3/250 |
| qwen2.5-3b lora s1337 | 0.4718 → **0.8402** | 0.0460 → 0.0239 | 10,211 MB | 1.867 | 4/250 |
| qwen2.5-3b lora s2024 | 0.4668 → **0.8397** | 0.0582 → 0.0291 | 10,201 MB | 1.848 | 4/250 |
| qwen2.5-3b qlora s7 | 0.4467 → **0.8138** | 0.0576 → 0.0283 | 5,529 MB | 3.665 | 4/250 |
| qwen2.5-3b qlora s1337 | 0.4473 → **0.8238** | 0.0476 → 0.0270 | 4,162 MB | 3.666 | 2/250 |
| qwen2.5-3b qlora s2024 | 0.4448 → **0.8472** | 0.0423 → 0.0283 | 5,535 MB | 3.661 | 3/250 |
| qwen2.5-7b qlora s1337 | 0.4713 → **0.8615** | 0.0544 → 0.0300 | 11,076 MB | 7.107 | 1/250 |

#### Qwen2.5-3B head-to-head across 3 seeds

| Run (Tesla T4) | Seeds | Test macro-F1 | Peak allocated | Peak reserved | s/step |
|---|---|---|---|---|---|
| Qwen2.5-3B LoRA | 3 | 0.8404 ± 0.0008 | 10,203 ± 6 MB | 11,188 ± 362 MB | 1.856 |
| Qwen2.5-3B QLoRA | 3 | 0.8283 ± 0.0171 | 5,076 ± 791 MB | 5,473 ± 796 MB | 3.664 |
| Qwen2.5-7B QLoRA | 1 | 0.8615 | 11,076 MB | 11,482 MB | 7.107 |

The macro-F1 gap is 0.0121 against a pooled sd of 0.0171 (0.71 sd): **statistically
indistinguishable in quality**. QLoRA used half the memory and took twice as long per step.
Its memory varied by seed (4,162 MB for seed 1337, about 5,530 MB for the other two), and
so did its peak while loading; the cause has not been investigated.

#### Does the embedding-fraction mechanism predict the results?

**Partly tested.** QLoRA's saving in peak allocated memory was -8 % on GPT-2 small (it used
more), 12 % on GPT-2 medium and 50 % on Qwen2.5-3B, the order the embedding fraction
predicts. But model size predicts that order too. The two stories only separate at 7B, and
without a 7B LoRA run there is no baseline to compute its saving from. The mechanism is
consistent with these results, not confirmed by them.

---

## Likely interview questions

40 questions with model answers. The ones marked **[trap]** are questions where
the obvious answer is wrong or incomplete, and getting them right signals you have
actually run this rather than read about it.

---

### 1. Why does low-rank decomposition work for fine-tuning adaptation specifically?

Because the *update* is low-rank even though the *weights* are not.

Pretraining learns a rich, full-rank feature basis. Fine-tuning on a narrow
downstream task rarely needs new features — it needs to re-weight, recombine, and
sharpen features that already exist, plus lock in an output format. Those are
low-dimensional operations.

Three levels of evidence:

- **Measured intrinsic dimension.** Aghajanyan et al. (2020) restricted
  optimisation to a random `d`-dimensional subspace and asked how small `d` could
  be while still reaching ~90 % of full fine-tuning performance. For RoBERTa on
  GLUE the answer was hundreds to low thousands of dimensions out of 355M
  parameters.
- **The spectrum of the unconstrained update.** The LoRA paper took `ΔW` produced
  by *full* fine-tuning and looked at its singular values — heavily concentrated in
  a few directions. By Eckart–Young, the best rank-`r` approximation error is
  `Σ_{i>r} σ_i²`, so a fast-decaying spectrum means small `r` loses little. LoRA
  imposes as a constraint the structure full fine-tuning finds anyway.
- **It only works in this regime.** LoRA is not a general claim that low-rank
  matrices are good. It is a claim about *updates to an already-good solution*. If
  you tried to train from scratch with LoRA-shaped parameterisation you would do
  badly, because then you genuinely need full-rank capacity.

The crisp version: **`W_0` is high-rank because it stores a lot of knowledge;
`ΔW` is low-rank because adapting that knowledge to one task is a small ask.**

---

### 2. What is the difference between LoRA and full fine-tuning in terms of what is actually being updated?

Full fine-tuning updates `W_0` in place — every entry of every matrix is free to
move, and after training the original weights are gone.

LoRA leaves `W_0` bit-for-bit frozen and learns a *separate*, additive, rank-`r`
term:

```
full:  W_0  ->  W_0 + ΔW        (ΔW dense, d·k parameters, W_0 destroyed)
LoRA:  h    =   W_0 x + (α/r)·B(Ax)   (W_0 untouched, r(d+k) parameters)
```

Consequences that follow from "the base is preserved":

- The adapter is a small standalone artefact (hundreds of KB here vs ~500 MB).
- One base model can serve many adapters, swapped per request.
- You can revert by deleting the adapter.
- You can merge `W_0 + (α/r)BA` into a single matrix for zero-overhead inference.
- The update is *structurally constrained*, so it is much harder to catastrophically
  overwrite pretrained circuits — which this project measures directly via the
  induction-head probe.

---

### 3. Why does quantising the base model not require quantising the LoRA adapters?

Because precision is only needed where values *change*.

The frozen base never changes, so a lossy but fixed 4-bit reconstruction is fine —
you are simply adapting a slightly different function `f_q`, held constant for the
whole run, and the adapters can partly compensate for the difference.

The adapters *do* change, every step, by amounts far smaller than a 4-bit
quantisation step. If they were quantised, `w ← w − lr·g` would round straight back
to `w` and training would stall at exactly zero progress. So they stay in bf16/fp32.

And it is free: adapters are ~0.2 % of parameters, so keeping them in high
precision costs nothing measurable.

Also note: no gradient is ever *represented* in 4 bits. The base is frozen, so
`∂L/∂W_base` is never computed. The backward pass uses **dequantised** bf16 weights
for `∂L/∂x = W_deqᵀ ∂L/∂h`.

**One line:** quantisation error is absorbed into the thing being adapted, never
into the adaptation.

---

### 4. When would you choose full fine-tuning over LoRA if you had the hardware?

- **Large domain shift.** Adapting to a language, modality, or notation the base
  model barely saw needs *new* features, not re-weighted ones — that is a
  high-rank change.
- **Continued pretraining** on billions of tokens. LoRA's constraint is a
  liability when you have enough data to justify moving everything.
- **You need maximum quality and can afford it.** LoRA is usually very close, not
  always exactly equal.
- **Distillation into a smaller architecture**, where you are changing the model,
  not adapting it.
- **The base is small enough that LoRA's savings do not matter.** Below ~1B
  params on a big GPU, the complexity is not worth it.
- **You want to change tokenizer/vocabulary or add tokens** — embedding surgery is
  not what LoRA is for.

Conversely LoRA wins for: many tasks sharing one base, limited VRAM, fast
iteration, style/format adaptation, and anywhere you need to preserve the base
model's general capabilities.

---

### 5. What are the failure modes of LoRA — when does it underperform full fine-tuning?

1. **Rank too low for the task.** If the true update needs rank 64 and you give it
   8, you underfit. Symptom: training loss plateaus above full FT's and raising `r`
   helps.
2. **Wrong target modules.** Adapting only `q`/`v` when the task needs MLP capacity
   is a common miss. Knowledge-heavy adaptation lives disproportionately in MLPs.
3. **Large distribution shift / new knowledge.** LoRA is good at *re-weighting*
   existing features and bad at *installing new ones*.
4. **Long training on lots of data.** LoRA's advantage is sample-efficiency at low
   step counts; with enough data full FT pulls ahead.
5. **LR mis-set.** LoRA needs ~10x the LR of full FT. Run it at full-FT LR and it
   will look broken — and this is a very common way people "prove" LoRA is bad.
6. **`fan_in_fan_out` wrong on Conv1D-style layers.** GPT-2 stores weights
   transposed relative to `nn.Linear`. Get this wrong and you silently train a
   transposed adapter that cannot learn properly. **[trap]**
7. **Quantisation floor (QLoRA specifically)** on tasks needing fine numerical
   precision.
8. **Merged-adapter interference.** Merging several adapters into one base is not
   generally additive; they interfere.

---

### 6. **[trap]** Does LoRA reduce activation memory?

**Essentially no, and this is the most common misconception about it.**

Training memory is `weights + gradients + optimizer state + activations`. LoRA
attacks the first three and barely touches the fourth.

To compute `∂L/∂A` for an adapter in layer 1, gradients must flow back from the
loss through every later layer, which requires their stored forward activations.
Freezing weights does not remove the activation graph.

What follows:

- Small batch / short sequence -> parameter memory dominates -> LoRA looks
  spectacular.
- Large batch / long sequence -> activation memory dominates -> LoRA's *relative*
  advantage shrinks, and you still need gradient checkpointing.
- "LoRA fixes OOM" is false in general. It fixes **optimizer-state** OOM.

(There is a modest second-order saving: for a frozen linear layer you do not need
`∂L/∂W = ∂L/∂y · xᵀ`, so the saved input `x` is not required for that purpose. But
the dominant activation costs — attention outputs, GELU inputs, LayerNorm
statistics — are unchanged.)

---

### 7. Walk me through the memory math for full fine-tuning a 124M model with AdamW.

Per parameter, in fp32:

| Component | Bytes |
|---|---|
| Weight | 4 |
| Gradient | 4 |
| AdamW `exp_avg` (first moment) | 4 |
| AdamW `exp_avg_sq` (second moment) | 4 |
| **Total** | **16** |

`124e6 × 16 bytes ≈ 1.99 GB` — before a single activation exists.

Then add: activations (batch × seq × hidden × layers, plus attention matrices),
the CUDA context (~250-400 MB), cuBLAS workspaces, and allocator fragmentation.

On a 4 GB card with ~3.3 GB free at the desktop and ~3.0 GB usable after the CUDA
context, that is tight but survivable at small batch.

Now scale to GPT-2 medium (355M): `355e6 × 16 = 5.68 GB` **> 4 GB total physical
VRAM**. No batch size fixes this — batch size 1 does not change parameter memory
at all. That is the whole reason parameter-efficient methods exist, and this
project demonstrates it with a real traceback rather than an assertion.

Mitigations if you must full-fine-tune: 8-bit optimizer (16 -> 10 bytes/param),
SGD-momentum instead of Adam (16 -> 12), pure SGD (16 -> 8), ZeRO/offload, or
gradient checkpointing (helps activations only, not the 5.68 GB).

---

### 8. Why is QLoRA often *slower* than LoRA despite using less memory?

Because its 4-bit layers do work that plain LoRA does not. Measured here: turning on
4-bit blocks alone reproduces the whole slowdown, and the fp32 upcast alone none of it.
Unpacking the weights takes 12 ms on GPT-2 small and 26 ms on GPT-2 medium, out of 20 and 47 ms extra.

Every forward matmul on a quantised layer must first reconstruct bf16 weights from
NF4 storage: read `uint8`, unpack two 4-bit values, look up the NF4 level, multiply
by the block scale (and with double quantisation, first dequantise the scale
itself). Then the same weights are needed again in the backward pass for
`∂L/∂x = W_deqᵀ ∂L/∂h`.

So you pay for unpacking once per matrix and direction. Its cost doesn't depend on the
batch size, so it should weigh less with larger batches; that was not tested here.

**This is the central trade:** QLoRA buys memory with time. Choose it when the
model does not fit otherwise; choose plain LoRA when it does.

---

### 9. What is NF4 and why is it better than int4?

`int4` places its 16 levels at evenly spaced intervals. Trained weights are
approximately zero-centred Gaussian, so uniform spacing wastes resolution on the
tails (nearly empty) and is too coarse near zero (where nearly all weights are).

**NF4 (4-bit NormalFloat)** places the 16 levels at the **quantiles of a standard
normal**, so each level carries roughly equal probability mass — information-
theoretically optimal for normally distributed data.

Two details:

- **Zero is exactly representable** (the level set is constructed asymmetrically to
  include it), so zeros stay exactly zero.
- **Quantisation is block-wise in blocks of 64**, each with its own `absmax` scale.
  This is what makes outliers survivable: one huge weight degrades only its own
  64-element block. A single global scale would let one outlier wreck the tensor.

---

### 10. What is double quantisation and how much does it actually save?

The per-block scales are fp32 — one 32-bit value per 64 weights = **0.5 bits per
weight**, a 12.5 % overhead on a 4-bit format.

Double quantisation quantises those scales to 8-bit in blocks of 256, with one
fp32 scale-of-scales per block:

```
8/64 + 32/(64 × 256) = 0.125 + 0.002 ≈ 0.127 bits/weight
saving ≈ 0.5 − 0.127 ≈ 0.373 bits/weight
```

Effective storage drops from ~4.5 to **~4.127 bits/param**. On GPT-2 small that is
a few MB — negligible. On a 65B model it is ~3 GB, which is the difference between
fitting on one 48 GB card and not. **It is a technique whose value scales with
model size**, and honestly reporting that it barely matters at 124M is more useful
than pretending it is a headline win.

---

### 11. Why is `B` initialised to zero and `A` randomly? Why not both random, or both zero?

`ΔW = BA`, so `B = 0` gives `ΔW = 0` and the adapted model at step 0 is **exactly**
the pretrained model. You start from a known-good function with no self-inflicted
damage.

- **Both zero** is an exact saddle: `∂L/∂A ∝ Bᵀ(…) = 0` and `∂L/∂B ∝ (…)Aᵀ = 0`.
  Gradients are identically zero and training never starts.
- **Both random** gives `ΔW ≠ 0`, injecting noise into a carefully pretrained
  function before the first step.

Exactly one must be zero for the product to vanish while gradients stay alive. The
convention is `B = 0`, `A ~ N(0, σ²)`.

---

### 12. What is the `α/r` scaling for?

The adapter output is scaled by `α/r`. As `r` increases, `BA` is a sum of more
rank-1 terms so its typical magnitude grows with `r`. Dividing by `r` keeps the
update's effective scale roughly constant.

The practical payoff: **you can sweep `r` without re-tuning the learning rate.**
Without it, doubling `r` would effectively double your step size and you would
have to compensate. Common choices: `α = 2r` (used here) or `α = r`.

---

### 13. How do you choose `r`?

Empirically, by sweeping — but with priors:

- `r = 4-8` is usually enough for style, tone, and format adaptation.
- `r = 16-64` for harder tasks or larger distribution shift.
- Very large `r` approaches full fine-tuning's capacity while keeping the frozen-
  base benefits, but loses the memory advantage.

**Measured in this project** (GPT-2 small, instruction tuning, 300 steps), as
percentage of the full-fine-tuning loss improvement recovered:

| r | Trainable | % of model | Val PPL | % of gain recovered |
|---|---|---|---|---|
| 1 | 36,864 | 0.030 % | 17.27 | **80.0 %** |
| 4 | 147,456 | 0.118 % | 16.61 | 87.3 % |
| 8 | 294,912 | 0.236 % | 16.34 | 90.5 % |
| 16 | 589,824 | 0.472 % | 16.09 | 93.3 % |
| 32 | 1,179,648 | 0.939 % | 15.91 | **95.4 %** |

Two things to take from that shape: **rank 1 already recovers 80 %**, and the
returns diminish sharply — 8 → 32 costs 4x the parameters for 5 points. So the
practical answer is "start at 8, go up only if the loss plateaus above full FT's".

Diagnostics: if training loss plateaus above what full FT achieves and raising `r`
helps, you were rank-limited. If raising `r` only increases overfitting, you were
not. In practice **which modules you adapt often matters more than `r`** — going
from `q,v`-only to including MLPs typically beats doubling `r`.

---

### 14. Which modules should LoRA target, and why does it matter?

The original paper adapted only `W_q` and `W_v`, finding that better than spending
the same budget on fewer matrices at higher rank. Current practice usually adapts
all linear layers (`q,k,v,o` plus MLP up/down), which generally works better when
you can afford it.

The interpretability framing is useful here:

- LoRA on `W_q`/`W_k` modifies the **QK circuit** — *where* heads attend.
- LoRA on `W_v`/`W_o` modifies the **OV circuit** — *what* they write out.
- LoRA on MLPs modifies per-position feature computation, which is where a lot of
  factual knowledge lives.

**GPT-2 specific:** `c_attn` is a *fused* `(768 -> 2304)` projection producing Q, K
and V together, so a single adapter on it necessarily adapts all three at once. You
cannot target Q and V separately without slicing the fused matrix.

---

### 15. **[trap]** If LoRA is rank 8, is the fine-tuned model's weight matrix rank 8?

**No.** The *update* is rank ≤ 8. The resulting matrix is

```
W = W_0 + (α/r)·BA
```

`W_0` is full rank (768 or 2304 here), so `W` is essentially full rank too. Adding
a rank-8 matrix to a full-rank matrix does not make it rank 8 — it perturbs it
within an 8-dimensional subspace of possible directions.

This distinction is the whole idea: you keep all of the pretrained model's
representational capacity and only *steer* it in a few directions.

---

### 16. Why can LoRA adapters be merged at inference, and what do you give up?

Because the adaptation is additive and linear in the same space as the weight:

```
W_merged = W_0 + (α/r)·B·A
```

Compute that once and you have an ordinary weight matrix. Inference then has
**exactly zero** overhead versus the base model — no extra matmuls, no extra
latency. This is a real advantage over adapter-layer methods, which insert modules
into the forward pass and add latency permanently.

What you give up by merging:

- **Swappability** — one merged model serves one task; the whole point of keeping
  many small adapters is gone.
- **The small artefact** — you are back to a full-size checkpoint.
- **Reversibility** — you would have to subtract to undo it.
- **Merging into a quantised base is lossy.** `W_0` is NF4; `W_0 + BA` generally is
  not representable in NF4, so merging a QLoRA adapter requires dequantising to
  bf16 (giving up the memory win) or re-quantising (adding error). This is a real
  practical gotcha. **[trap]**

Typical pattern: keep adapters separate while iterating and serving many tasks;
merge for a single-task high-throughput deployment.

---

### 17. Can you serve many LoRA adapters from one base model?

Yes, and it is one of the strongest arguments for LoRA in production. Keep one copy
of the base in VRAM and swap adapters per request — each is hundreds of KB to a few
MB. Serving stacks (S-LoRA, vLLM's multi-LoRA, Punica) batch requests using
*different* adapters together by computing the shared `W_0 x` once and applying the
per-request `B(Ax)` terms in a batched way.

Economics: 100 fine-tuned variants of a 7B model = ~1.4 TB of full checkpoints, or
one 14 GB base plus 100 × ~20 MB ≈ 16 GB total.

---

### 18. How does LoRA compare to prompt tuning, prefix tuning, and adapter layers?

| Method | What is trained | Inference cost | Notes |
|---|---|---|---|
| **LoRA** | Low-rank update to existing weights | **Zero if merged** | Modifies the computation itself |
| **Adapter layers** (Houlsby) | New bottleneck MLPs inserted between layers | Permanent added latency | Cannot be merged away; sequential ops hurt |
| **Prefix tuning** | Trained key/value vectors prepended at every layer | Consumes context, adds K/V | Harder to optimise |
| **Prompt tuning** | Trained embeddings prepended to input only | Consumes context window | Very few params; needs scale to work well |
| **BitFit** | Only bias terms | Zero | Extremely cheap, limited capacity |

LoRA's distinguishing property is being **mergeable**: zero inference overhead
while still modifying the model's actual transformation, not just its input.

---

### 19. Why bf16 rather than fp16 on this hardware? What breaks with fp16?

bf16 has the **same 8 exponent bits as fp32** but only 7 mantissa bits; fp16 has 5
exponent bits and 10 mantissa. So bf16 trades precision for *range*.

That matters because the failure mode in mixed-precision training is
**overflow/underflow in gradients**, not lack of mantissa precision. fp16's maximum
is ~65504 and small gradients underflow to zero, which is why fp16 training needs a
`GradScaler` that multiplies the loss, checks for inf/NaN, and dynamically adjusts
the scale — extra state, extra failure modes, and skipped steps.

bf16 has fp32's range, so **no loss scaling is needed at all**. The RTX 3050 is
Ampere (SM 8.6) with native bf16, so this project uses bf16 everywhere and never
instantiates a `GradScaler`. On pre-Ampere hardware (e.g. a GTX 1080) you would
have no bf16 and would need fp16 + GradScaler.

---

### 20. What is gradient checkpointing and how does it interact with LoRA?

Normally every intermediate activation is stored during the forward pass for reuse
in backward. Gradient checkpointing stores only a subset and **recomputes** the
rest during backward. Activation memory drops roughly from `O(n_layers)` to
`O(sqrt(n_layers))`, at the cost of roughly one extra forward pass (~30 % slower).

Interaction with LoRA: they are **complementary, not redundant**, because they
target different memory. LoRA removes gradient and optimizer-state memory; gradient
checkpointing removes activation memory. Since LoRA does *not* reduce activations
(see Q6), long-context LoRA training still needs checkpointing. QLoRA in the
original paper uses both plus paged optimizers.

Gotcha: with LoRA + checkpointing you often need
`model.enable_input_require_grads()`. If the frozen embedding output does not
require grad, the checkpointed segment has no grad-requiring input, and PyTorch
silently produces no gradients for the adapters. **[trap]**

---

### 21. **[trap]** How would you know your LoRA is actually training and not silently a no-op?

This is a real failure mode — `fan_in_fan_out` set wrong, targeting module names
that match nothing, or the frozen-input problem above all produce a run that
*looks* fine and learns nothing or very little.

Checks, cheapest first:

1. **Print trainable parameter count.** `print_trainable_parameters()` or the
   count computed manually. If it is 0, or if the module list matched nothing, you
   find out immediately.
2. **Confirm the target names matched.** Print the names of modules peft actually
   wrapped, not the ones you asked for.
3. **Watch training loss.** It should fall meaningfully. Flat loss = something is
   disconnected.
4. **Check `B` moved away from zero.** It starts at exactly 0; if `B.abs().max()`
   is still 0 after training, no gradient reached it.
5. **Compare against the base model on held-out data.** If tuned == base to many
   decimal places, the adapter is doing nothing.
6. **Check gradient norms per adapter**, not just the global norm.

This project does (1), (3), and (5): the `base` run gives an untuned reference, so
a LoRA run that failed to train would be obvious as an identical validation loss.

---

### 22. Why mask the loss on the prompt tokens in instruction tuning?

Two separate reasons.

**Training.** The objective should be "given this instruction, produce this
response". Computing loss on instruction tokens spends a large fraction of the
gradient signal teaching the model to *generate instructions*, which is not the
target behaviour and competes for capacity.

**Evaluation.** Perplexity is only comparable across methods if computed over the
same tokens. Prompt tokens are modelled about equally well by every method (they
are ordinary English), so including them dilutes the metric and **compresses
exactly the differences you are trying to measure**.

Implementation: set `labels = -100` on prompt positions; `F.cross_entropy` ignores
that index by default.

A related subtlety: accumulate `sum(loss)` and `sum(tokens)` and divide at the end,
rather than averaging per-batch means. Responses have different lengths, so a
mean-of-means silently over-weights short responses.

---

### 23. How do you evaluate fine-tuning quality beyond validation loss?

Loss/perplexity is necessary but weak — it measures likelihood of the reference
answer, not usefulness. Layer on:

- **Held-out perplexity on response tokens only** (what this project uses as its
  quantitative anchor).
- **Fixed-prompt greedy generations**, identical across methods, inspected
  side by side. Greedy removes sampling noise from the comparison.
- **Format compliance** — does it answer after the marker, and does it emit EOS
  and stop? For instruction tuning, learning to *stop* is a large part of the win.
- **Capability retention** — has general ability degraded? This project uses the
  induction-head probe and the in-context-learning score as a mechanistic
  regression test.
- **Win-rate judging** (human or LLM-as-judge) on paired outputs, for anything
  going to production.
- **Task-specific metrics** where they exist.

The honest framing: perplexity is the cheap comparable number; generations are
where you notice the model learned the *format* but not the *content*, which is a
very common outcome for small models on small budgets.

---

### 24. Why does the learning rate differ so much between full FT and LoRA?

They are solving different optimisation problems.

**Full FT** starts at `W_0`, which is already near a good solution. Large steps
destroy pretrained features (catastrophic forgetting). Typical LR: 1e-5 to 5e-5.

**LoRA** starts at `ΔW = 0` — the adapter is the *exact zero function* and must
travel a real distance in a limited number of steps. It also has ~400x fewer
parameters, so each one must carry more of the update. And the `α/r` scaling
further attenuates the effective step. Typical LR: 1e-4 to 3e-4.

**Interview trap:** if someone says "we benchmarked LoRA against full FT at the
same LR and LoRA was much worse", the benchmark is broken. Running LoRA at 2e-5
will badly under-train it in 300 steps. Any fair comparison tunes the LR per
method and says so.

---

### 25. What are paged optimizers in QLoRA for?

They use NVIDIA unified memory to automatically page optimizer state between GPU
and CPU RAM when a memory spike would otherwise OOM — conceptually like OS virtual
memory paging, applied to optimizer buffers. The motivating case is a long-sequence
batch causing a transient spike that would kill a run hours in.

Honest caveat for this project: with LoRA the optimizer state is a few hundred
thousand parameters, so paging it saves almost nothing. It matters for *full*
fine-tuning of very large models, and its inclusion in the QLoRA paper is about the
65B-on-one-GPU headline result, not about the LoRA part.

---

### 26. Explain the relationship between attention and LoRA in circuit terms.

A head's behaviour factors into two circuits:

- **QK circuit** (`W_Q`, `W_K`) determines the attention pattern — *where* each
  position reads from.
- **OV circuit** (`W_V`, `W_O`) determines what gets written to the residual stream
  given that pattern — *what* is copied.

An induction head is a specific learned configuration: a QK circuit matching "the
token after the previous copy of me" composed with a previous-token head, and an OV
circuit that copies the attended token's identity forward.

LoRA on `W_Q`/`W_K` is a rank-`r` steer of *where heads look*. LoRA on `W_V`/`W_O`
is a rank-`r` steer of *what they copy*. With `r=8` on a `768 x 2304` matrix, the
update is confined to an 8-dimensional subspace out of 768 — which is why you would
predict LoRA to disturb pretrained circuits less than unconstrained full
fine-tuning, and why this project measures induction-head strength before and after
each method instead of just asserting it.

GPT-2 caveat: `c_attn` is fused, so one adapter necessarily steers Q, K and V
together.

---

### 27. What is catastrophic forgetting, and how do these methods compare?

Catastrophic forgetting is losing previously-learned capabilities while training on
a new task — the classic case being a model fine-tuned narrowly that becomes worse
at everything else.

Expected ordering, weakest forgetting first:

1. **QLoRA / LoRA** — the base is frozen *and* the update is rank-constrained, so
   there is limited capacity to overwrite existing circuits. Deleting the adapter
   restores the original model exactly.
2. **Full FT with a small LR and few steps** — moderate risk.
3. **Full FT with a large LR or many steps** — highest risk.

Mitigations for full FT: lower LR, fewer epochs, mixing in general-domain data,
KL-regularisation toward the base model's outputs, or freezing lower layers.

The mechanistic version of the question — *which* capabilities are lost — is
exactly what an induction-head probe measures, and is a more informative answer
than a benchmark delta because it identifies the damaged circuit rather than just
the score drop.

---

### 28. You had 4 GB. What would you do differently with 80 GB?

Scope changes, method choices mostly do not:

- **Model scale.** GPT-2 small/medium exists here because of VRAM. On an A100 the
  same comparison on a 7B model would be far more informative, since LoRA-vs-full
  differences grow with scale and 4-bit quantisation error matters more.
- **Full FT becomes the baseline everywhere**, so every cell in the table is
  populated and "does LoRA match full FT?" gets a real answer at every scale.
- **Bigger batches** -> less gradient noise -> smaller confidence intervals on the
  quality comparison. At 4 GB, effective batch 16 means noisy loss estimates.
- **Multiple seeds per configuration.** The single biggest weakness of these
  results is n=1 per cell; with headroom I would run 3-5 seeds and report variance,
  because the LoRA-vs-QLoRA quality gap here is plausibly within seed noise.
- **Longer sequences**, where the activation-memory story (Q6) dominates and the
  conclusions change.
- **Proper eval**: a real held-out benchmark suite plus win-rate judging, not just
  perplexity.

What would *not* change: the fairness controls, the separate-process memory
measurement, reporting three memory numbers, and reporting failures honestly.

---

### 29. What is expected calibration error, and why measure it at all if accuracy is fine?

Accuracy asks "is the top prediction right?". Calibration asks "when the model says
85 %, is it right 85 % of the time?". A model can be accurate and badly calibrated,
and that combination is dangerous anywhere the confidence is *used* — routing to a
human reviewer, abstaining, thresholding, or feeding a downstream decision.

**ECE** partitions predictions into confidence bins, and in each bin compares mean
confidence with observed accuracy:

```
ECE = Σ_b (n_b / N) · | acc(b) − conf(b) |
```

Practical caveats worth raising unprompted:

- It depends on binning (15 equal-width bins here); equal-mass binning gives
  different numbers.
- It only looks at top-1 confidence, ignoring the rest of the distribution.
- It is not a proper scoring rule — you can game it. Report NLL or Brier alongside,
  which this project does.

**Why it matters for fine-tuning specifically:** supervised fine-tuning on hard
labels systematically pushes models toward overconfidence, because the target is
always a one-hot distribution. A model can gain macro-F1 and get *worse* calibrated
at the same time, and you will not see that unless you measure it.

---

### 30. What is temperature scaling, and why must it be fitted on validation rather than test?

Divide the logits by a single learned scalar `T` before the softmax. `T > 1`
softens an overconfident distribution; `T < 1` sharpens an underconfident one. `T`
is fitted by minimising NLL on held-out data (LBFGS here).

Two properties make it the standard first thing to try:

- **One parameter**, so it essentially cannot overfit.
- **It cannot change any argmax.** Dividing every logit by the same positive number
  preserves their order, so accuracy and macro-F1 are *provably unchanged*; only
  calibration moves. This project asserts that invariance in its verify step — if
  macro-F1 shifts after scaling, there is a bug.

**Why not fit on test:** you would be choosing a parameter to minimise a loss on
the set you then report, which is leakage. The reported ECE would flatter itself
and would not predict behaviour on genuinely new data. The rule is that the test
split is for *measuring*, never for *choosing*, and temperature is a choice.

Fitting separately for base and tuned models is also required, not optional: they
have different confidence profiles, and sharing a `T` would confound
"fine-tuning changed calibration" with "the temperature no longer fits".

---

### 31. Why pin commit SHAs instead of model and dataset names?

Because a name is not a version. `Qwen/Qwen2.5-3B-Instruct` is a *pointer to a
branch*. Repos get new commits: re-uploaded weights, fixed configs, changed chat
templates, corrected tokenizers. Six months from now that name may not resolve to
the weights you measured, and your results become unreproducible without any error
being raised — the run just silently uses different weights.

The same applies to datasets, and arguably more so: split boundaries, label
ordering, and de-duplication all get revised.

Pinning `revision="aa8e7253..."` makes the artifact immutable. It costs one string
and it is the difference between "we ran Qwen2.5-3B" and a statement someone else
can actually check.

The related discipline in this project: **verify the label order at load time**
rather than trusting it. The notebook asserts the dataset's declared label names
match the hardcoded list, because a silent reordering would mislabel everything
downstream while every metric still computed happily.

---

### 32. Why save raw logits and hash them, rather than just reporting the metrics?

Because a metric in a README is an unverifiable claim. Saving per-example logits
plus a SHA-256 means:

1. **Every number can be recomputed from scratch** — the verify step reloads the
   logits and rederives macro-F1, ECE and NLL, comparing to what was recorded. A
   transcription error, a changed metric implementation, or an accidentally edited
   result file all get caught.
2. **The hash detects mutation.** If a file changed after the fact, the recomputed
   digest will not match.
3. **New metrics can be computed later** without re-running the GPU work. Want
   per-class calibration or a Brier score after the fact? The raw outputs are there.
4. **Someone else can audit it** without trusting you or owning a GPU.

The general principle: separate the *expensive, non-deterministic* part (running
the model) from the *cheap, deterministic* part (computing statistics), persist the
boundary between them, and make the cheap part re-runnable.

---

### 33. Why does this project use fp16 in Phase 2 but bf16 in Phase 1? What actually changes?

The RTX 3050 is Ampere (SM 8.6) and has native bf16. Both Phase 2 targets predate
it — the T4 is Turing (SM 7.5) and the P100 is Pascal (SM 6.0) — and **neither has
bf16 at all**, so fp16 is forced.

| | bf16 | fp16 |
|---|---|---|
| Exponent bits | 8 (same as fp32) | 5 |
| Mantissa bits | 7 | 10 |
| Max magnitude | ~3.4e38 | ~65504 |
| Needs loss scaling? | **No** | **Yes** |

The failure mode in mixed precision is **dynamic range**, not precision. fp16's
narrow exponent means gradients can overflow to inf or underflow to zero, so fp16
training needs a `GradScaler`: multiply the loss by a large factor, check for
inf/NaN, and if found *skip the step* and halve the scale.

What changes concretely:

- **Steps can be silently skipped.** A run that skips 10 % of its steps has trained
  for 10 % fewer updates than a peer that did not — a confound invisible unless
  instrumented. This project records `fp16_skipped_steps` for exactly that reason.
- **bnb compute dtype must match.** `bnb_4bit_compute_dtype=torch.float16` on
  Turing; asking for bf16 there is wrong.
- fp16 has *more* mantissa bits, so it is a trade, not a strict downgrade.

And the honest consequence: **Phase 1 and Phase 2 timings are not comparable**,
being confounded by both GPU generation and precision. The same applies *within*
Phase 2 across its two supported GPUs — a T4 and a P100 differ in architecture and
memory bandwidth, so the notebook records the GPU on every run and the report emits
a loud warning if results were mixed. A 3-seed group split across two GPUs would be
measuring hardware variance, not seed variance. Conclusions are drawn within a
phase and within a GPU.

---

### 34. When do parameter-efficient methods actually pay off as you scale?

The clean way to think about it is *what is the binding constraint*.

- **Small models (~100 M).** Everything fits. PEFT's savings are real but the
  problem is not hard, and Phase 1 measured QLoRA actively *losing* here — more
  memory, slower, slightly worse. Complexity with no payoff.
- **Mid models (~1-7 B).** LoRA is the sweet spot: base fits in bf16/fp16, so you
  skip quantisation overhead entirely while eliminating gradient and optimizer
  memory. Full fine-tuning is possible on big hardware but rarely worth it.
- **Large models (~13 B+ on one device).** The base no longer fits in 16-bit, so
  QLoRA stops being an optimisation and becomes *the enabling technology*. Phase 2
  is built around exactly this boundary: 7B in fp16 needs 15.2 GB and does not fit
  a 15-16 GB card (T4 or P100), while 4-bit needs ~5.4 GB and does.
- **Very large / multi-node.** The conversation shifts to sharding (FSDP, ZeRO) and
  PEFT composes with those rather than replacing them.

Two crossings matter and they are different: **"does the base fit in 16-bit?"**
decides LoRA vs QLoRA, and **"can I afford optimizer state for all parameters?"**
decides full FT vs PEFT. Phase 1's GPT-2 medium crossed the second at 355 M on 4 GB;
Phase 2's Qwen 7B crosses the first at 7.6 B on 16 GB.

---

### 35. Why macro-F1 rather than accuracy, and when would you use something else?

Macro-F1 averages per-class F1 with **equal weight per class**, regardless of class
frequency. Accuracy weights per *example*, so it is dominated by common classes.

Measured on this dataset: joy is 33.5 % of the data and surprise is 3.6 % — a
**9.4x imbalance**. A model that never predicted `surprise` at all would lose ~3.6
points of accuracy while losing a *sixth* of macro-F1. Macro-F1 forces the rare
classes to count.

When to use something else:

- **Weighted-F1 / accuracy** when the deployment distribution really is the class
  distribution and errors on rare classes genuinely matter less.
- **Per-class F1** always, alongside the average — this project stores it, because
  the aggregate hides which class collapsed.
- **Micro-F1** for multi-label problems.
- **AUC / average precision** when you will threshold a score rather than take an
  argmax.
- **Cohen's kappa / MCC** when you want chance-corrected agreement.

The general point: pick the metric from the decision the model will feed, then
report the distribution too so nobody has to trust a single scalar.

---

### 36. How do you evaluate a *generative* model on a classification task without free-form generation?

Free generation is a bad instrument here: the model may answer "Joy!", "the emotion
is joy", or refuse, and you end up measuring your string parser as much as the
model. It also gives you no calibrated probabilities.

Instead, **restrict the output space and read logits directly**. Present the classes
as lettered options and take the model's logits over exactly those option-letter
tokens at the answer position, then softmax over that set. One forward pass, a
proper distribution over classes, no parsing.

That distribution is what makes macro-F1, ECE and temperature scaling all
well-defined on the same object.

Details that matter, all of which bit during design here:

- **The class tokens must be single tokens and distinct.** Verified `A`-`F` are
  ids 32-37 in both Qwen tokenizers. Scoring label *words* was rejected because
  `fear` tokenises to `['f','ear']` — the class representative would be the bare
  letter `f` — and `surprise` had no single-token synonym.
- **Option order must be randomised per example**, because instruction-tuned models
  are biased toward particular letters; otherwise the bias lands inside the metric.
- **Left-pad and pass explicit `position_ids`** when reading the final position, or
  padding consumes position indices.

The alternative when labels are genuinely multi-token is to score the full
sequence log-likelihood of each label — correct, but N forward passes per example
and it needs length normalisation.

---

### 37. Your two methods differ by 0.4 % on the metric. Is that a result?

Almost certainly not, and this is the single most common way ML comparisons mislead.

The question is whether the gap is large relative to the noise, and the dominant
noise source in fine-tuning is the **random seed** — it moves initialisation, data
order, and dropout together. Phase 1 ran n=1 everywhere and said so explicitly:
a ~5 % perplexity gap between LoRA and QLoRA from a single seed is suggestive, not
conclusive.

Phase 2 fixes this for the head-to-head: **3 seeds, reported as mean ± sd**, with
the gap compared against the pooled spread. If `|gap| < pooled sd`, the notebook
reports **"statistically indistinguishable"** rather than declaring a winner.

The professional framing: *"the ordering did not survive seed variation, so I am
reporting them as equivalent on this task at this scale"* is a stronger answer than
a confident ranking built on n=1. Knowing which of your results are robust is worth
more than having more results.

(Caveats to volunteer: 3 seeds gives a very rough sd; sd is not a significance
test; and paired comparisons on identical data are more sensitive than the
independent-sample framing this uses.)

---

### 38. Why would you deliberately choose the slower library?

Because in this project the measurement *is* the product.

Unsloth would make Phase 2 meaningfully faster and lighter. It is refused because
Phase 2's job is to add two points to a curve whose other two points were measured
with vanilla `transformers + peft + bitsandbytes`. Change the implementation and
the new points measure "Unsloth vs bitsandbytes" as much as "QLoRA vs LoRA" — the
cross-scale comparison, which is the entire deliverable, becomes uninterpretable.

The same reasoning pins library *versions* to Phase 1's set (except PyTorch), and it is why
Phase 1 kept one shared training loop with the methods differing in exactly one
function.

The generalisable principle: **when you are benchmarking, hold the implementation
fixed and vary one thing; when you are shipping, take the fastest correct
implementation.** Knowing which mode you are in is the actual skill, and the answer
flips completely between them — for a production fine-tune I would use Unsloth.

---

### 39. What is the risk in a "the model only fits in 4-bit" claim, and how would you check it?

The risk is that "fits" is ambiguous and the ambiguity hides failures.

Phase 1 hit this concretely. Full fine-tuning of GPT-2 small reported 3699 MB
*allocated* and looked fine — but 5766 MB **reserved on a 4096 MB card**. It had
not fit at all; Windows' CUDA system-memory fallback had silently paged it through
host RAM over PCIe. The same configuration at 355 M ran 41x slower with *no error
message*.

How to check:

1. **Report allocated, reserved, and device-level peak**, not one number. Reserved
   is what must fit.
2. **Compare reserved against physical VRAM.** Above it, you did not fit.
3. **Watch for high memory + low GPU utilisation** — the signature of PCIe paging.
4. **Force real failures**: `torch.cuda.set_per_process_memory_fraction`, or disable
   sysmem fallback in the driver, so OOM raises instead of degrading.
5. **Sanity-check against arithmetic.** `params × bytes/param` should roughly
   predict what you see; a large gap means something is being hidden.

The meta-lesson: **a silent slowdown is worse than a crash.** A crash tells you the
method does not fit; paging lets you publish "it works on 4 GB" and be wrong.

---

### 40. Phase 1 concluded QLoRA is worse than LoRA. How much do you believe it, and what would change your mind?

I believe the *measurement* and hold the *generalisation* loosely — which is why
Phase 2 exists.

**What is solid:** on GPT-2 small, on that hardware, QLoRA was slower (+31 %),
slightly worse (16.83 vs 16.34 PPL) and used more memory (1838 vs 1699 MB
allocated). The memory result has a mechanism: 31.7 % of GPT-2 small is embeddings
that are never quantised, and `prepare_model_for_kbit_training` upcasts the tied LM
head to fp32, costing more than 4-bit saves on the blocks.

**What is weak:** n=1 seeds; one task; one architecture family; a model old enough
that its embedding fraction is unrepresentative. The quality gap in particular may
be seed noise.

**What would change my mind**, and is exactly what Phase 2 tests:

- If Qwen2.5-3B (10.1 % embeddings) shows QLoRA winning clearly on memory, the
  mechanism is confirmed and the GPT-2 result is a small-model artefact rather than
  a general property.
- If the LoRA-QLoRA quality gap vanishes inside seed variance at 3B, the honest
  conclusion becomes "indistinguishable in quality; choose on memory and speed".
- If 7B (14.3 % embeddings, *higher* than 3B because it unties them) shows a
  *smaller* proportional advantage than 3B, the embedding-fraction mechanism
  survives a non-monotonic test it could easily have failed.
- If instead the advantage just grows with model size regardless of embedding
  fraction, my explanation is wrong even though the Phase 1 numbers were right.

The last one is the point worth making: **a correct measurement and a correct
explanation of it are different claims**, and Phase 1 only established the first.

---

## What you should manually verify

Do not take any of the above on trust — including from me. These are the checks
that would catch a real error, ordered by how much they would change the
conclusions. Each is something you can run yourself.

### Tier 1 — would invalidate the headline results

**1. That LoRA actually trained, and is not a silent no-op.**
The `fan_in_fan_out=True` setting for GPT-2's `Conv1D` layers is the single most
likely silent failure in this repo. Check that `B` has moved away from its zero
initialisation:

```bash
.venv\Scripts\python.exe -c "from peft import PeftModel; from transformers import AutoModelForCausalLM; import torch; m=AutoModelForCausalLM.from_pretrained('gpt2',dtype=torch.bfloat16); m=PeftModel.from_pretrained(m,'results/part2/gpt2_lora_adapter'); ss={k:v for k,v in m.state_dict().items() if 'lora_B' in k}; print({k: float(v.abs().max()) for k,v in list(ss.items())[:4]})"
```

Every value must be **non-zero**. If any is exactly 0.0, no gradient reached that
adapter and the corresponding result is meaningless.

**2. That the loss mask is masking the right tokens.**
Everything quantitative depends on this. Decode one example and confirm the `-100`
region covers exactly the prompt and the answer region covers exactly the response:

```bash
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'.'); from transformers import AutoTokenizer; from common.ft_data import build_datasets; t=AutoTokenizer.from_pretrained('gpt2'); t.pad_token=t.eos_token; tr,_=build_datasets(t,50,10); f=tr[0]; ids=f['input_ids']; lab=f['labels']; print('--- PROMPT (masked) ---'); print(t.decode(ids[lab==-100])); print('--- RESPONSE (scored) ---'); print(t.decode(ids[lab!=-100]))"
```

**3. That the three methods really saw identical data.**
Fairness rests on this. Set `--max-steps 2` for two methods and confirm the
step-0 batch is byte-identical, e.g. by printing `batch["input_ids"].sum()`.

**4. Re-run with 2-3 different seeds.**
This is the weakest point of the results as they stand — **every number is n=1**.
The LoRA-vs-QLoRA perplexity gap in particular is small enough that it may be
within seed noise. Run `--seed 1`, `--seed 2`, `--seed 3` and see whether the
ordering survives. If it does not, the honest conclusion is "indistinguishable at
this scale", and you should say so.

### Tier 2 — would change the interpretation

**5. That your GPU is actually being used.** `nvidia-smi` should show ~100 %
utilisation during training. If utilisation is low but memory is high, you are
paging (see Tier 3).

**6. The parameter-count arithmetic**, by hand:
`r × (d_in + d_out) × n_layers` = `8 × (768 + 2304) × 12` = `294,912`. This should
match the printed trainable count exactly. If it does not, your `target_modules`
matched a different set of layers than you think.

**7. That the base-model comparison is real.** The `base` run should be clearly
worse than every tuned run. If a "tuned" run matches base exactly, it did not
train.

**8. The induction-head numbers, against a known reference.** GPT-2 small should
show a strong induction head (this project finds L5H1/L5H5 at ~0.93). If your
probe reports near-zero for GPT-2, the probe is broken, not the model — which is
exactly why it is worth running on a model *known* to have induction heads before
trusting it on one that may not.

### Tier 3 — environment-specific, and the thing most likely to mislead you

**9. Whether your run silently spilled into system RAM.**
This is the trap this project fell into, and the check is simple: compare
`torch_reserved_peak_mb` against your physical VRAM.

```bash
.venv\Scripts\python.exe -c "import json,glob; [print(f\"{json.load(open(p))['tag']:28s} reserved={json.load(open(p)).get('train_memory',{}).get('torch_reserved_peak_mb',0):7.0f} MB\") for p in sorted(glob.glob('results/part2/*.json')) if 'comparison' not in p]"
```

Anything above ~4096 MB **did not fit** — it was paged over PCIe by Windows' CUDA
system-memory fallback, and its timing number is meaningless as a measure of the
method. Watch for the signature: high memory, low GPU utilisation, and a step time
an order of magnitude worse than a configuration that fits.

To get true OOM behaviour instead of silent spilling, either disable
**CUDA – Sysmem Fallback Policy** for `python.exe` in the NVIDIA Control Panel, or
pass `--vram-cap-fraction 0.75`, which makes PyTorch's own allocator enforce a
hard ceiling.

**10. That timing comparisons are not contaminated by the memory cliff.**
Verified here: GPT-2 medium + LoRA runs at **179 ms** per micro-step at batch 1 and
**6427 ms** at batch 4 — about 9x slower per example, caused by crossing the VRAM ceiling,
not by anything about the method. Always confirm two configurations are on the
same side of that cliff before comparing their speed.

### Tier 4 — Phase 2 specific (after you run the notebook)

**11. That the fp16 loss scaler was not eating your training.**
Phase 1 used bf16 and could not have this problem; neither the T4 nor the P100
has bf16. Check
`fp16_skipped_steps` in every run record. A run that skipped a meaningful fraction
of its 250 steps trained for fewer effective updates than its peers, and comparing
it to them is unfair. This is recorded precisely so it cannot hide.

**12. That the option-letter shuffling actually removed letter bias.**
Each run stores `pred_class_hist`. With per-example shuffling the correct answer is
uniform across letters by construction, so a strong spike toward one *class* is a
real finding about the model, but you should also confirm the base model is not
simply always answering "A". If it is, the base-model baseline is measuring letter
bias rather than task ability.

**13. That temperature scaling did not change macro-F1.**
Dividing logits by a positive scalar cannot reorder them, so macro-F1 must be
*identical* before and after calibration. The verify cell asserts this. If it ever
fails, there is a bug in the scaling path — this is a free, exact correctness check
and worth knowing as a general trick.

**14. That the test split really was touched once.**
Search the run records for how many distinct configurations were evaluated on test.
If you iterated on hyperparameters with `TEST_SPLIT_UNLOCKED = True`, your test
numbers are contaminated by selection and should be described as validation
numbers instead.

**15. Re-run the verify cell after any edit to the results.**
It recomputes macro-F1, ECE and NLL from the stored logits and re-checks SHA-256.
Any number in the writeup that the verify cell cannot reproduce should be deleted,
not explained.

### What I would treat as unresolved

- **n=1 everywhere.** No error bars. Stated repeatedly above because it matters.
- **300 steps is short.** Conclusions about final quality may not extrapolate to a
  converged run, and the induction-preservation result in particular may simply
  reflect "not enough steps to damage anything".
- **One task, one dataset, two model sizes, one architecture family.** GPT-2 is an
  old model with an unusually large embedding fraction (32 % of its parameters),
  which materially affects the QLoRA memory result. Do not generalise that number
  to Llama-architecture models without re-measuring.
- **Perplexity is a weak proxy for instruction-following quality.** Read the
  generations in `results/part2/COMPARISON.md` before believing the ranking.
- **Every Phase 2 number is currently unmeasured.** The design, the pinned
  revisions and the config arithmetic are real; the results tables are empty. Treat
  the embedding-fraction mechanism as an untested hypothesis with a falsifiable
  prediction attached, not as an established finding, until the notebook has run.
- **Phase 1 and Phase 2 timings are not comparable to each other** — different GPU
  generation (Turing vs Ampere) and different precision (fp16 vs bf16). Comparisons
  are only made within a phase.
