# Phase 2 results — modern-model scaling study

Hardware: **Tesla T4** (capability 7.5), platform **Google Colab**, runs saved 19 and 24 August 2026. PyTorch reports bf16 as supported, but the T4 has no native bf16, so it was not used. torch 2.11.0+cu128. Precision: fp16 + GradScaler (T4 is Turing; no bf16).


All timings below were produced on: **Tesla T4**. Phase 1 numbers came from an RTX 3050 (Ampere, bf16) and are **not** comparable on speed; only memory and quality comparisons cross phases.

Dataset: `dair-ai/emotion` config `split` @ `cab853a1dbdf4c42c2b3ef2173804746df8825fe` (official splits).

Stack: vanilla transformers + peft + bitsandbytes (**no Unsloth** — see notebook rationale).


## Embedding fraction (the Phase 1 mechanism under test)

| Model | Params | Tied embeddings | Non-quantisable | fp16 base | NF4 base |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | 3.09 B | True | **10.08 %** | 6.17 GB | 2.01 GB |
| `Qwen/Qwen2.5-7B-Instruct` | 7.62 B | False | **14.31 %** | 15.23 GB | 5.44 GB |

## All runs

| Run | GPU | Status | Trainable | % | Peak alloc | Peak reserved | Time | s/step | fp16 skips | Test macro-F1 | Test ECE (uncal→cal) | T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `qwen2.5-3b/lora/s1337` | Tesla T4 | ok | 29,933,568 | 0.961% | 10211 MB | 10770 MB | 7.8 min | 1.867 | 4/250 | 0.8402 | 0.0460 → 0.0239 | 1.236 |
| `qwen2.5-3b/lora/s2024` | Tesla T4 | ok | 29,933,568 | 0.961% | 10201 MB | 11394 MB | 7.7 min | 1.848 | 4/250 | 0.8397 | 0.0582 → 0.0291 | 1.331 |
| `qwen2.5-3b/lora/s7` | Tesla T4 | ok | 29,933,568 | 0.961% | 10199 MB | 11400 MB | 7.7 min | 1.854 | 3/250 | 0.8412 | 0.0510 → 0.0241 | 1.241 |
| `qwen2.5-3b/qlora/s1337` | Tesla T4 | ok | 29,933,568 | 0.961% | 4162 MB | 4554 MB | 15.3 min | 3.666 | 2/250 | 0.8238 | 0.0476 → 0.0270 | 1.217 |
| `qwen2.5-3b/qlora/s2024` | Tesla T4 | ok | 29,933,568 | 0.961% | 5535 MB | 5906 MB | 15.2 min | 3.661 | 3/250 | 0.8472 | 0.0423 → 0.0283 | 1.151 |
| `qwen2.5-3b/qlora/s7` | Tesla T4 | ok | 29,933,568 | 0.961% | 5529 MB | 5958 MB | 15.3 min | 3.665 | 4/250 | 0.8138 | 0.0576 → 0.0283 | 1.218 |
| `qwen2.5-7b/qlora/s1337` | Tesla T4 | ok | 40,370,176 | 0.527% | 11076 MB | 11482 MB | 29.6 min | 7.107 | 1/250 | 0.8615 | 0.0544 → 0.0300 | 1.414 |

## Qwen2.5-3B head-to-head across 3 seeds

This is the n=1 weakness Phase 1 flagged, addressed directly.

| Method | Test macro-F1 (mean ± sd) | Peak reserved (mean ± sd) | s/step (mean ± sd) | Test ECE cal (mean ± sd) |
|---|---|---|---|---|
| **lora** (n=3) | 0.8404 ± 0.0008 | 11188 ± 362 MB | 1.856 ± 0.010 | 0.0257 ± 0.0030 |
| **qlora** (n=3) | 0.8283 ± 0.0171 | 5473 ± 796 MB | 3.664 ± 0.003 | 0.0279 ± 0.0007 |

**Seed-variance verdict.** LoRA − QLoRA macro-F1 gap = **+0.0121**, pooled sd = 0.0171 (0.71 sd).

> The gap is **smaller than the seed-to-seed spread**. On this task at this scale the two methods are **statistically indistinguishable in quality** — reporting a winner would be reading noise.

## Base vs fine-tuned (quality and calibration)

| Run | macro-F1 base → tuned | ECE base (uncal→cal) | ECE tuned (uncal→cal) |
|---|---|---|---|
| `qwen2.5-3b/lora/s1337` | 0.4718 → **0.8402** (+0.3684) | 0.4057 → 0.0395 (T=8.950) | 0.0460 → 0.0239 (T=1.236) |
| `qwen2.5-3b/lora/s2024` | 0.4668 → **0.8397** (+0.3729) | 0.4097 → 0.0172 (T=8.371) | 0.0582 → 0.0291 (T=1.331) |
| `qwen2.5-3b/lora/s7` | 0.4588 → **0.8412** (+0.3825) | 0.4174 → 0.0220 (T=8.674) | 0.0510 → 0.0241 (T=1.241) |
| `qwen2.5-3b/qlora/s1337` | 0.4473 → **0.8238** (+0.3765) | 0.4225 → 0.0296 (T=8.250) | 0.0476 → 0.0270 (T=1.217) |
| `qwen2.5-3b/qlora/s2024` | 0.4448 → **0.8472** (+0.4024) | 0.4209 → 0.0200 (T=7.983) | 0.0423 → 0.0283 (T=1.151) |
| `qwen2.5-3b/qlora/s7` | 0.4467 → **0.8138** (+0.3671) | 0.4254 → 0.0226 (T=8.036) | 0.0576 → 0.0283 (T=1.218) |
| `qwen2.5-7b/qlora/s1337` | 0.4713 → **0.8615** (+0.3902) | 0.3882 → 0.0223 (T=7.007) | 0.0544 → 0.0300 (T=1.414) |

## Reproducibility manifest

| Artifact | Pin |
|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `dair-ai/emotion` (split) | `cab853a1dbdf4c42c2b3ef2173804746df8825fe` |
| seeds (3B) | [1337, 2024, 7] |
| seed (7B) | 1337 |

### SHA-256 of raw logit files

| File | SHA-256 |
|---|---|
| `qwen2.5-3b_base_seed1337_test.npz` | `ececd90dc414dca671ee0d2336cf7ae9306ffe4dea2f5b12bb8c1a5f5f849ac7` |
| `qwen2.5-3b_base_seed2024_test.npz` | `4893b6934c3a95782a34a43a95b1a2fba63e936d8535fcb8790734748ae7b7ae` |
| `qwen2.5-3b_base_seed7_test.npz` | `0aa023816499d7e38c6bbda503dbd279c298bd1b9e3660a05efff4ab125d5ecd` |
| `qwen2.5-3b_lora_seed1337_test.npz` | `3265e553d68f6db57daeeb2c4f6b130f15b297ee2e7c2741a301d264292d329a` |
| `qwen2.5-3b_lora_seed1337_val.npz` | `376ef71e646bd0e971223ffaebf6fff6a9e52dc64758637489a003848782d872` |
| `qwen2.5-3b_lora_seed2024_test.npz` | `7a1e74a5881ae2bdd8e20dd4c4c3b0b238eed6e078d475e6a1c52dc247775f2c` |
| `qwen2.5-3b_lora_seed2024_val.npz` | `0dd097c741201c0be6c2f37f976ba9de2067637110f81b9fec0967d7e3efcd6f` |
| `qwen2.5-3b_lora_seed7_test.npz` | `6c880918081ab4c5dcb9a363eb49b3e263a8c4f200efee19b963e366d4ec6531` |
| `qwen2.5-3b_lora_seed7_val.npz` | `c8d8105763543bea7ffd22765b8b037eb30a1100b95fbe9f16f19c6b8a829d59` |
| `qwen2.5-3b_qlora_seed1337_test.npz` | `1a02db8308efab41b050c6e1f02f912a72cf034fd58616f941a61b8d106ffd96` |
| `qwen2.5-3b_qlora_seed1337_val.npz` | `1b0a50eb1431d670c7aa6eb64766aee619edbd15f255507da8e216f42ae422d2` |
| `qwen2.5-3b_qlora_seed2024_test.npz` | `c77ee9def0ba6d5a23e6e3dc94ae155e86531a84c31d7c32f385113388d68d89` |
| `qwen2.5-3b_qlora_seed2024_val.npz` | `1e0b2ddb417f542ed1478ff8c48d72b0e74fea6594cca2a13360a618fb3f44bb` |
| `qwen2.5-3b_qlora_seed7_test.npz` | `bc2285d9296cc700b77988ef17e3d61f366bb85b022a386cc0412c9776ed2171` |
| `qwen2.5-3b_qlora_seed7_val.npz` | `e008505445599d61d2dfce642bcd110f525b3e16f47c1e84a4fa74be45cc3db4` |
| `qwen2.5-7b_base_seed1337_test.npz` | `2ad898414631c2fa022b98fa97e71c73d953592ac944a0759487a5ac1cd9c019` |
| `qwen2.5-7b_qlora_seed1337_test.npz` | `034e79d5bc13793ee44af2b7e1c809b828657c865d0a7616471ea0add050c652` |
| `qwen2.5-7b_qlora_seed1337_val.npz` | `9ee267df646b11e118ca241bb75ce7763300f3e8f52edf71dbf7ad501c6d16b5` |

## Gaps in this record

- **Older notebook.** These runs match the first, Colab-only version of the notebook (commit
  `dba7d5d`), which did not record the platform or VRAM size. Colab is inferred from that
  version and from the Google Drive folder it wrote to. This report was generated later by
  the current notebook's report code.
- **No 7B LoRA run.** The run matrix includes one, expected to run out of memory, but no
  record of it exists, so nothing is claimed about it.
- **3B QLoRA base logits are missing.** The later LoRA session wrote its own base logits to
  the same filenames. The three 3B `base` files here belong to the LoRA runs; the QLoRA
  runs' base scores survive only in their JSON. All tuned logits are present, their hashes
  match, and macro-F1 recomputes exactly from them.
