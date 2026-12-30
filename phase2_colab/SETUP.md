# Phase 2 setup — Kaggle and Colab

One notebook, [`Phase2_Scaling_Study.ipynb`](Phase2_Scaling_Study.ipynb), runs on
both platforms. It detects which one it is on and adapts: output directory, Drive
mount, HuggingFace cache location, and result packaging all switch automatically.
There is no Kaggle fork to keep in sync.

**Kaggle is recommended.** The run takes 2.5-3.5 hours, and Colab's free tier
reclaims idle sessions — so on Colab you have to sit and watch it. Kaggle gives up
to 12 hours and real background execution.

| | Kaggle | Colab (free) |
|---|---|---|
| GPU | P100 16 GB, or T4 x2 | T4 15 GB |
| Session limit | up to 12 h | ~12 h, but idle-killed much sooner |
| **Unattended runs** | **yes** — *Save & Run All (Commit)* | **no** — closing the tab usually kills it |
| Output persistence | `/kaggle/working`, if persistence enabled | Google Drive |
| Internet | **off by default** — must be enabled | on |

---

## Kaggle (recommended)

### 1. Create the notebook

<https://www.kaggle.com/code> → **New Notebook** → **File → Import Notebook** →
upload `Phase2_Scaling_Study.ipynb`.

### 2. Settings (right-hand panel — all three matter)

| Setting | Value | Why |
|---|---|---|
| **Accelerator** | **GPU P100** | 16 GB, Pascal 6.0, faster than a T4. `T4 x2` also works — only one GPU is used. |
| **Internet** | **On** | Needed for every model and dataset download. **Off by default.** |
| **Persistence** | **Files only** | Keeps `/kaggle/working` between sessions so resuming works. |

**Internet requires a phone-verified account.** If the toggle is greyed out:
Kaggle profile → **Settings → Phone Verification**. Without internet the preflight
cell stops the run immediately with a message saying exactly this — it does not
fail three hours in.

### 3. Run it in the background

**Save Version → Save & Run All (Commit) → Save.**

You can now close the browser. The notebook executes on Kaggle servers from a clean
state. When it finishes, open the version and use the **Output** tab to download
`phase2_results.zip`.

> For a quick interactive check first, just **Run All** in the editor and watch the
> preflight cells pass — then commit for the real run.

### Kaggle specifics worth knowing

- **`/kaggle/working` has a ~20 GB output quota.** Qwen 3B (6.2 GB) + 7B (15.2 GB)
  = 21.4 GB of weights would blow it and fail the commit. The notebook therefore
  redirects `HF_HOME` to `/kaggle/temp`, which is scratch space with far more room.
  Step 1 prints the path it chose. The trade-off: weights re-download on a resumed
  session — bandwidth, not quota.
- **Only `/kaggle/working` is preserved**, and only with persistence set to
  *Files only*. That is where results and checkpoints go.
- **T4 x2 is single-GPU here by design.** Sharding across two GPUs would change the
  memory accounting and break comparability with Phase 1 and with the P100 runs, so
  the notebook pins `cuda:0` and says so.

---

## Colab

### 1. Open it

<https://colab.research.google.com> → **File → Upload notebook** →
`Phase2_Scaling_Study.ipynb`.

### 2. Select the GPU

**Runtime → Change runtime type → T4 GPU → Save.**

### 3. Run

**Runtime → Run all.** Approve the Google Drive mount when prompted — results go to
`MyDrive/phase2_results/` so a disconnect does not lose completed runs.

> **Do not close the tab, and check on it periodically.** Colab's free tier
> reclaims idle sessions, and a 3-hour unattended run will usually be killed
> partway. The notebook is resumable — re-running skips finished work — but you have
> to be there to restart it. This is the reason Kaggle is recommended.

The final cell triggers a browser download of `phase2_results.zip`; the folder also
remains in Drive.

---

## What the preflight checks catch

The notebook fails fast, with actionable messages, rather than dying mid-run:

| Check | Failure message tells you to |
|---|---|
| GPU attached | Kaggle: *Settings → Accelerator*. Colab: *Runtime → Change runtime type* |
| GPU is T4/P100 | Warns on anything else; **hard-fails under 14 GiB VRAM** |
| Internet reachable | Kaggle: *Settings → Internet → On* (needs phone verification) |
| Output dir writable | Shows the path it tried |
| Free disk >= 24 GB | Suggests running only the 3B rows if tight |
| **bitsandbytes 4-bit works on this GPU** | Switch to T4, or drop the `qlora` rows |

That last one exists specifically because of the P100. bitsandbytes documents
compute capability **>= 7.5** for its int8 paths, and the P100 is Pascal **6.0**.
The 4-bit NF4 path is a dequantise-then-matmul kernel rather than an int8
tensor-core path, so it is *expected* to work on Pascal — but "expected to" is not a
basis for starting a three-hour run. The notebook therefore builds a real
`Linear4bit`, quantises it on the actual GPU, and runs a forward pass before doing
anything else. If that fails, half the study (every QLoRA run) would have failed,
and you find out in ten seconds instead of ninety minutes.

---

## Comparability warnings

These are measurement caveats, not setup steps, but they decide whether your
numbers mean anything.

- **T4 and P100 timings are not comparable to each other.** Different architecture,
  different memory bandwidth. Every run record stores its GPU, and
  `PHASE2_RESULTS.md` prints a loud warning if results came from more than one.
- **Do not split a seed group across GPUs.** The 3-seed Qwen2.5-3B head-to-head is
  the whole point of the seed work; if two seeds ran on P100 and one on T4, the
  spread measures hardware, not seed variance. Re-run the whole group on one GPU.
- **Phase 2 timings are not comparable to Phase 1.** Phase 1 used an RTX 3050
  (Ampere) with **bf16**; Phase 2 uses fp16 + `GradScaler` because neither T4 nor
  P100 has bf16. Two confounds at once — GPU generation and precision. Memory and
  quality comparisons cross phases; **speed comparisons do not**.
- **Watch `fp16_skipped_steps`.** A run that skipped many steps to loss-scaler
  overflow trained for fewer effective updates than its peers. Phase 1's bf16 setup
  could not have this failure mode, which is why it is recorded.

---

## Getting results back

1. Retrieve `phase2_results.zip` (Kaggle: version **Output** tab. Colab:
   auto-download, or from Drive).
2. Unzip into `phase2_colab/results/`.
3. Tell Claude Code: *"Phase 2 results are in `phase2_colab/results/` — merge them
   into ARCHITECTURE.md."*

The zip contains `PHASE2_RESULTS.md` (all tables), per-run JSON, and the raw
per-example logits with SHA-256 hashes so every reported number can be recomputed.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Preflight: no internet | Kaggle default | *Settings → Internet → On* (phone-verify first) |
| Preflight: 4-bit unsupported | bitsandbytes NF4 failed on this GPU | Switch to **T4 x2**, or drop `qlora` rows from `RUN_MATRIX` |
| OOM on **7B + LoRA** | **Expected** — 15.2 GB of fp16 weights on a ~15 GB card | Nothing. This is a documented result of the study. |
| OOM on **7B + QLoRA** | Something else on the GPU, or a card under 15 GiB | Restart the session and re-run; finished runs are skipped |
| Results gone after reopening | Kaggle persistence off | *Settings → Persistence → Files only* |
| Commit fails on disk quota | HF cache landed in `/kaggle/working` | Confirm Step 1 printed `HF cache -> /kaggle/temp/...` |
| `import failed` after install | Needs a restart to pick up pinned versions | Kaggle: *Run → Restart & Clear Cell Outputs*. Colab: *Runtime → Restart session* |
| Disconnected mid-run | Colab idle timeout | Re-run all cells (completed runs skip). Better: use Kaggle |
| High `fp16 skips` (>5 %) | fp16 overflow; no bf16 on either GPU | Report it — a real numerical finding, not a bug |
