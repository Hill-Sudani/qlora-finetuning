"""
Part 2: full fine-tuning vs LoRA vs QLoRA, on identical data with an identical
training loop.

THE ONE DESIGN DECISION THAT MATTERS
------------------------------------
There is exactly ONE training loop in this file, and exactly one place where the
three methods differ: `build_model()`. Everything downstream -- data order, batch
composition, number of optimizer steps, LR schedule shape, evaluation, generation,
seeds -- is byte-for-byte identical.

If each method had its own script, any difference in the results could be an
artefact of some incidental difference in the loop. Sharing the loop means the
measured differences are attributable to the method.

The one thing that legitimately DOES differ is the learning rate, and this is not
a fudge. Full fine-tuning updates a 124M-parameter matrix that is already near a
good solution, so it needs a small LR (~2e-5) or it destroys the pretrained
features. LoRA updates a freshly-initialised low-rank adapter starting from an
exact zero-function, so it needs a much larger LR (~2e-4) to move at all in a
comparable number of steps. Forcing both to the same LR would not be "fair", it
would just cripple one of them. The defaults below are the standard values from
the respective literature, and both are reported in the results.

THE WINDOWS TRAP: WHY `--vram-cap-fraction` EXISTS
--------------------------------------------------
On Windows, recent NVIDIA drivers enable **CUDA system-memory fallback** by
default. When VRAM runs out, allocations silently spill into system RAM over PCIe
instead of raising `OutOfMemoryError`.

This was measured here, not assumed. Full fine-tuning of GPT-2 small on this 4 GB
card reported a *peak reserved* of **6158 MB** -- 1.5x the card's entire physical
memory -- and completed anyway, at roughly half the speed of LoRA. GPT-2 medium
full fine-tuning (needing ~5.7 GB of optimizer state alone) did not error either;
it simply thrashed, running for over 20 minutes without finishing 300 steps that
take under 4 minutes when they fit.

That is arguably worse than an OOM. An OOM tells you immediately that the method
does not fit. Silent spilling tells you nothing and just makes everything slow, so
you conclude "full fine-tuning works on 4 GB" when it emphatically does not.

`--vram-cap-fraction 0.80` makes PyTorch's own allocator stop at 80 % of the card,
about what was free here, and raise a real `torch.cuda.OutOfMemoryError` where a card
without sysmem fallback (any Linux box, or Windows with the fallback policy disabled in
the NVIDIA Control Panel) would fail.

There is no cap by default. Until December 2026 the default was 1.0, described as the
card's real capacity. PyTorch treats 1.0 as no limit, so it did nothing: the stored
`gpt2_full` run says it was capped at 4096 MB and reserved 5766 MB. A fraction of 1 or
more is now refused.

Usage:
    python part2_finetuning/finetune.py --method full  --model gpt2
    python part2_finetuning/finetune.py --method lora  --model gpt2
    python part2_finetuning/finetune.py --method qlora --model gpt2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.ft_data import (  # noqa: E402
    EVAL_PROMPTS,
    PROMPT_TEMPLATE,
    build_datasets,
    make_collator,
)
from common.memory import VRAMTracker, device_info  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "part2"


# --------------------------------------------------------------------------
# transformers 5.x renamed `torch_dtype` to `dtype` (the old name still works but
# emits a deprecation warning). `from_pretrained` takes **kwargs, so signature
# inspection can't tell us which is live -- check the library version instead.
# --------------------------------------------------------------------------
def _dtype_kwarg(dtype) -> dict:
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def count_logical_params(model) -> tuple[int, int]:
    """Return (trainable, total) parameter counts in *logical* units.

    bitsandbytes stores 4-bit weights packed two-per-uint8, so `p.numel()` on a
    `Params4bit` tensor reports HALF the true parameter count. Counting naively
    makes a 124M-parameter GPT-2 look like an 82M-parameter model and inflates
    the reported "trainable %" by roughly 1.5x.

    Verified against GPT-2 small: 12 blocks x 7,077,888 quantised weights =
    84,934,656 logical, stored as 42,467,328 uint8 elements. Adding the
    unquantised embeddings/norms recovers exactly 124,439,808.
    """
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        if type(p).__name__ == "Params4bit":
            n *= 2  # two 4-bit values packed per uint8
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune with full / LoRA / QLoRA.")
    p.add_argument(
        "--method", required=True, choices=["full", "lora", "qlora", "base"],
        help="'base' evaluates the untuned pretrained model (no training).",
    )
    p.add_argument("--model", type=str, default="gpt2",
                   help="HF model id, e.g. gpt2, gpt2-medium")
    # Data
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--max-length", type=int, default=256)
    # Optimisation (shared across methods)
    p.add_argument("--batch-size", type=int, default=4, help="micro-batch size")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=300, help="optimizer steps")
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None,
                   help="override the per-method default LR")
    p.add_argument("--grad-checkpointing", action="store_true",
                   help="trade compute for memory by recomputing activations")
    # LoRA
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, nargs="*", default=["c_attn"],
                   help="module name suffixes to adapt. GPT-2: c_attn (fused QKV), "
                        "c_proj (attn out + MLP out), c_fc (MLP in)")
    # Eval / logging
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--gen-tokens", type=int, default=100)
    p.add_argument("--skip-induction-probe", action="store_true",
                   help="skip the before/after induction-head measurement")
    p.add_argument("--induction-seq-len", type=int, default=96)
    p.add_argument("--induction-batch", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=2,
                   help="smaller than train batch; the (B, T, 50257) logits tensor "
                        "is the single largest allocation in the whole run")
    # System
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument(
        "--vram-cap-fraction", type=float, default=0.0,
        help="Cap PyTorch's allocator at this fraction of physical VRAM (below 1). "
             "Default 0 = no cap, so Windows may page to system RAM. See the note in "
             "the module docstring.",
    )
    p.add_argument("--tag", type=str, default=None, help="suffix for the result file")
    p.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    return p.parse_args()


DEFAULT_LR = {
    # Small LR: we are moving 124M pretrained weights that are already good.
    "full": 2e-5,
    # Larger LR: adapters start at exactly zero and must travel further.
    "lora": 2e-4,
    "qlora": 2e-4,
    "base": 0.0,
}


# ==========================================================================
# MODEL CONSTRUCTION -- the only place the three methods differ
# ==========================================================================
def build_model(args: argparse.Namespace) -> tuple[torch.nn.Module, dict]:
    from transformers import AutoModelForCausalLM

    info: dict = {"method": args.method, "model_id": args.model}

    if args.method in ("full", "base"):
        # ------------------------------------------------------------------
        # FULL FINE-TUNING
        # Weights in fp32. Every parameter gets a gradient and two AdamW moment
        # buffers, so the optimiser state alone is 2x the model size:
        #     4 bytes  weights
        #   + 4 bytes  gradients
        #   + 8 bytes  AdamW exp_avg + exp_avg_sq
        #   = 16 bytes per parameter, before a single activation exists.
        # For GPT-2 small (124M) that is ~1.98 GB. For GPT-2 medium (355M),
        # ~5.7 GB -- more than the card physically has.
        # ------------------------------------------------------------------
        model = AutoModelForCausalLM.from_pretrained(
            args.model, **_dtype_kwarg(torch.float32)
        )
        model.to(args.device)
        info["base_dtype"] = "float32"
        info["quantized"] = False

    elif args.method == "lora":
        # ------------------------------------------------------------------
        # LoRA
        # Base weights in bf16 and FROZEN: no gradients, no optimiser state, so
        # they cost 2 bytes/param and nothing else. Only the small adapter
        # matrices are trainable.
        # bf16 (not fp16) because Ampere supports it natively and its fp32-range
        # exponent means no loss scaling is required.
        # ------------------------------------------------------------------
        from peft import LoraConfig, get_peft_model

        model = AutoModelForCausalLM.from_pretrained(
            args.model, **_dtype_kwarg(torch.bfloat16)
        )
        model.to(args.device)

        model = get_peft_model(model, _lora_config(args))
        info["base_dtype"] = "bfloat16"
        info["quantized"] = False

    elif args.method == "qlora":
        # ------------------------------------------------------------------
        # QLoRA = 4-bit NF4 base + LoRA adapters
        #
        #   load_in_4bit          : store frozen base weights as 4-bit NF4
        #   bnb_4bit_quant_type   : "nf4" = NormalFloat4, quantisation levels
        #                           placed at the quantiles of a normal
        #                           distribution (which is how trained weights
        #                           are actually distributed), rather than the
        #                           evenly-spaced levels of plain int4.
        #   bnb_4bit_use_double_quant : quantise the per-block scale constants
        #                           too. Saves ~0.4 bits/param more.
        #   bnb_4bit_compute_dtype: weights are DEQUANTISED to this dtype on the
        #                           fly for each matmul. The 4-bit form is a
        #                           storage format, not a compute format -- the
        #                           actual arithmetic is bf16.
        # ------------------------------------------------------------------
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map={"": 0} if args.device.startswith("cuda") else None,
            **_dtype_kwarg(torch.bfloat16),
        )

        # Casts LayerNorms and the LM head to fp32 and enables input grads.
        # LayerNorm in 4-bit/bf16 is numerically fragile and is a tiny fraction
        # of the parameters, so keeping it in fp32 costs almost nothing and
        # avoids instability.
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.grad_checkpointing
        )
        model = get_peft_model(model, _lora_config(args))
        info["base_dtype"] = "nf4 (4-bit) / bf16 compute"
        info["quantized"] = True

    else:  # pragma: no cover
        raise ValueError(args.method)

    if args.grad_checkpointing and args.method in ("full", "lora"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # --- parameter accounting ---------------------------------------------
    # Logical counts, so the 4-bit run is comparable with the others.
    trainable, total = count_logical_params(model)
    info["trainable_params"] = trainable
    info["total_params"] = total
    info["trainable_pct"] = 100.0 * trainable / total if total else 0.0
    info["raw_numel_total"] = sum(p.numel() for p in model.parameters())
    info["grad_checkpointing"] = args.grad_checkpointing
    return model, info


def _set_attn(model, impl: str) -> bool:
    """Switch attention implementation at runtime.

    Training uses `sdpa` (fused, fast, low memory) but SDPA never materialises the
    attention matrix, so `output_attentions=True` raises. The induction probe needs
    those matrices, so we flip to `eager` for the probe and back afterwards.
    Measuring the probe under eager while timing training under sdpa keeps the
    speed numbers honest -- eager attention is meaningfully slower.

    peft wraps the model, so try the wrapper first and then the inner base model.
    """
    for target in (model, getattr(model, "base_model", None),
                   getattr(getattr(model, "base_model", None), "model", None)):
        if target is None:
            continue
        fn = getattr(target, "set_attn_implementation", None)
        if callable(fn):
            try:
                fn(impl)
                return True
            except Exception:
                continue
    return False


def run_induction_probe(model, args: argparse.Namespace, when: str) -> dict | None:
    """Measure induction-head strength. See common/induction.py for the method."""
    if args.skip_induction_probe:
        return None
    from common.induction import induction_scores, summarise

    if not _set_attn(model, "eager"):
        print(f"  ({when}) could not switch to eager attention; skipping probe")
        return None
    try:
        vocab = getattr(model.config, "vocab_size", 50257)
        res = induction_scores(
            model,
            seq_len=args.induction_seq_len,
            batch_size=args.induction_batch,
            vocab_size=vocab,
            device=args.device,
            seed=0,
        )
        print(f"  induction probe ({when}):")
        print(summarise(res))
        return res
    except Exception as e:
        print(f"  ({when}) induction probe failed: {type(e).__name__}: {e}")
        return None
    finally:
        _set_attn(model, "sdpa")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _lora_config(args: argparse.Namespace):
    """Shared LoRA config for both `lora` and `qlora` -- identical adapters, so
    the only difference between those two runs is the base weight precision."""
    from peft import LoraConfig

    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(args.lora_targets),
        bias="none",
        task_type="CAUSAL_LM",
        # GPT-2's Linear layers are actually transformers.Conv1D, whose weight is
        # stored transposed (in_features, out_features) rather than the nn.Linear
        # convention. fan_in_fan_out tells peft to account for that; getting it
        # wrong silently trains a transposed adapter that cannot learn properly.
        fan_in_fan_out=True,
    )


# ==========================================================================
# EVALUATION
# ==========================================================================
@torch.no_grad()
def evaluate(model, loader, device: str) -> dict:
    """Mean cross-entropy over RESPONSE tokens only, plus perplexity.

    We accumulate sum-of-loss and token-count rather than averaging per-batch
    means. Batches have different numbers of unmasked label tokens (responses
    vary in length), so a mean-of-means would silently weight short responses
    more heavily than long ones.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["labels"]

        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        logits = out.logits

        # Causal LM shift: position t predicts token t+1.
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]

        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_tok = (shift_labels != -100).sum()

        total_loss += loss.item()
        total_tokens += int(n_tok.item())

    model.train()
    mean_loss = total_loss / max(total_tokens, 1)
    # Perplexity can overflow float for an untuned model on an unfamiliar format.
    ppl = math.exp(mean_loss) if mean_loss < 20 else float("inf")
    return {"val_loss": mean_loss, "val_ppl": ppl, "val_tokens": total_tokens}


@torch.no_grad()
def generate_samples(model, tokenizer, args: argparse.Namespace) -> list[dict]:
    """Greedy decoding on a fixed prompt set, identical for every method."""
    model.eval()
    samples = []
    for prompt in EVAL_PROMPTS:
        text = PROMPT_TEMPLATE.format(instruction=prompt)
        enc = tokenizer(text, return_tensors="pt").to(args.device)
        try:
            out = model.generate(
                **enc,
                max_new_tokens=args.gen_tokens,
                do_sample=False,  # greedy: removes sampling noise from the comparison
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            completion = tokenizer.decode(
                out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
            )
        except Exception as e:
            completion = f"<generation failed: {type(e).__name__}: {e}>"
        samples.append({"prompt": prompt, "completion": completion.strip()})
    model.train()
    return samples


# ==========================================================================
# MAIN
# ==========================================================================
def main() -> int:
    args = parse_args()
    if args.lr is None:
        args.lr = DEFAULT_LR[args.method]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.model.replace('/', '_')}_{args.method}"

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU.", file=sys.stderr)
        args.device = "cpu"

    info = device_info()
    print("=" * 72)
    print(f"METHOD: {args.method.upper()}   MODEL: {args.model}")
    print("=" * 72)
    print(f"  GPU: {info.get('name')}  total VRAM {info.get('total_vram_mb')} MB")
    print(f"  free at startup: {info.get('free_vram_mb_at_startup')} MB")

    # With a cap, "does not fit" is a real OOM instead of mysterious slowness on
    # Windows. PyTorch ignores a fraction of 1. See the module docstring.
    if not 0 <= args.vram_cap_fraction < 1:
        raise SystemExit("--vram-cap-fraction must be at least 0 and below 1 (0 = no cap)")
    if args.vram_cap_fraction and args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.vram_cap_fraction, 0)
        cap = info.get("total_vram_mb", 0) * args.vram_cap_fraction
        print(f"  allocator hard-capped at {cap:.0f} MB "
              f"({args.vram_cap_fraction:.2f} x physical VRAM)")
        info["vram_cap_fraction"] = args.vram_cap_fraction
        info["vram_cap_mb"] = cap

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # GPT-2 has no pad token. Reusing EOS is standard; the attention mask and
    # -100 labels mean pad positions are ignored either way, so this is safe.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\nBuilding datasets...")
    train_ds, val_ds = build_datasets(
        tokenizer, args.n_train, args.n_val, args.max_length, args.seed
    )
    collate = make_collator(tokenizer.pad_token_id)

    # Fixed generator => identical batch order for every method.
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate, generator=g, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate
    )

    result: dict = {
        "tag": tag,
        "args": vars(args),
        "device_info": info,
        "status": "pending",
    }

    # ---------------------------------------------------------------------
    # Everything from here is wrapped so an OOM is RECORDED, not just crashed.
    # The failure of full fine-tuning on this hardware is a result, and it needs
    # the same rigour as a success: real traceback, real memory numbers.
    # ---------------------------------------------------------------------
    try:
        print(f"\nBuilding model ({args.method})...")
        with VRAMTracker(enabled=args.device.startswith("cuda")) as load_tracker:
            model, minfo = build_model(args)
        result["model_info"] = minfo
        result["load_memory"] = load_tracker.report.as_dict()

        print(f"  trainable params : {minfo['trainable_params']:,}")
        print(f"  total params     : {minfo['total_params']:,}")
        print(f"  trainable %      : {minfo['trainable_pct']:.4f}%")
        print(f"  base dtype       : {minfo['base_dtype']}")
        print(f"  after load, VRAM : {load_tracker.report.device_peak_used_mb:.0f} MB")

        # Probe BEFORE training. For `qlora` this is the interesting one: the model
        # has been quantised but not trained, so any drop versus the `base` run
        # isolates the damage done by 4-bit quantisation alone.
        result["induction_before"] = run_induction_probe(model, args, "before training")

        # ---------------- base: evaluate only, no training -----------------
        if args.method == "base":
            print("\nEvaluating untuned base model (no training)...")
            with VRAMTracker(enabled=args.device.startswith("cuda")) as tracker:
                metrics = evaluate(model, val_loader, args.device)
            samples = generate_samples(model, tokenizer, args)
            result.update(
                status="ok",
                train_memory=tracker.report.as_dict(),
                final_metrics=metrics,
                samples=samples,
                history=[],
                train_time_s=0.0,
                steady_state_s_per_step=None,
                trainable_params=minfo["trainable_params"],
                induction_after=result.get("induction_before"),
            )
            print(f"  val loss {metrics['val_loss']:.4f} | ppl {metrics['val_ppl']:.2f}")
            _write(result, out_dir, tag)
            return 0

        # ---------------- optimiser ----------------------------------------
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999)
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: (
                (s + 1) / max(args.warmup_steps, 1)
                if s < args.warmup_steps
                else 0.5 * (1 + math.cos(math.pi * (s - args.warmup_steps)
                                         / max(args.max_steps - args.warmup_steps, 1)))
            ),
        )

        # bf16 autocast for `full`. LoRA/QLoRA already hold the base in bf16, and
        # peft handles adapter dtype internally, so wrapping them in autocast too
        # keeps the compute dtype consistent across all three.
        use_amp = args.device.startswith("cuda") and info.get("bf16_supported", False)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else torch.autocast("cpu", enabled=False)
        )

        print(f"\nTraining: {args.max_steps} steps, lr {args.lr:g}, "
              f"batch {args.batch_size} x accum {args.grad_accum} "
              f"= {args.batch_size * args.grad_accum} effective")

        history: list[dict] = []
        step_times: list[float] = []
        data_iter = iter(train_loader)
        model.train()

        t0 = time.time()
        with VRAMTracker(enabled=args.device.startswith("cuda")) as tracker:
            for step in range(args.max_steps):
                step_t0 = time.time()
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                for _ in range(args.grad_accum):
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        data_iter = iter(train_loader)
                        batch = next(data_iter)

                    batch = {k: v.to(args.device) for k, v in batch.items()}
                    with autocast:
                        out = model(**batch)
                        loss = out.loss / args.grad_accum
                    loss.backward()
                    accum_loss += loss.item()

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                optimizer.step()
                scheduler.step()

                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                step_times.append(time.time() - step_t0)

                if step % args.log_every == 0:
                    print(f"  step {step:4d}/{args.max_steps} | loss {accum_loss:.4f} "
                          f"| lr {scheduler.get_last_lr()[0]:.2e} "
                          f"| {step_times[-1]*1000:.0f} ms/step")

                if (step + 1) % args.eval_every == 0 or step == args.max_steps - 1:
                    m = evaluate(model, val_loader, args.device)
                    print(f"    eval @ {step+1}: val_loss {m['val_loss']:.4f} "
                          f"ppl {m['val_ppl']:.2f}")
                    history.append({"step": step + 1, "train_loss": accum_loss, **m})

        train_time = time.time() - t0

        # Steady-state timing: drop the first 5 steps, which include CUDA kernel
        # autotuning and allocator warmup and are not representative.
        warm = step_times[5:] if len(step_times) > 10 else step_times
        steady = sum(warm) / len(warm) if warm else 0.0

        print(f"\nTrained in {train_time/60:.2f} min "
              f"({steady*1000:.0f} ms/step steady state)")
        print(tracker.report.summary())

        # Probe AFTER training: how much did this method disturb the pretrained
        # induction circuits?
        result["induction_after"] = run_induction_probe(model, args, "after training")

        print("\nGenerating samples...")
        samples = generate_samples(model, tokenizer, args)

        final = history[-1] if history else evaluate(model, val_loader, args.device)
        result.update(
            status="ok",
            train_memory=tracker.report.as_dict(),
            train_time_s=train_time,
            steady_state_s_per_step=steady,
            final_metrics={"val_loss": final["val_loss"], "val_ppl": final["val_ppl"]},
            history=history,
            samples=samples,
            trainable_params=minfo["trainable_params"],
        )

        # Save adapters (small) but not full fine-tuned weights (500 MB+).
        if args.method in ("lora", "qlora"):
            adapter_dir = out_dir / f"{tag}_adapter"
            model.save_pretrained(str(adapter_dir))
            size = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file())
            result["adapter_size_bytes"] = size
            print(f"  adapter saved to {adapter_dir} ({size/1024:.0f} KB)")

    except torch.cuda.OutOfMemoryError as e:
        # THE IMPORTANT BRANCH. Record the real error verbatim.
        print("\n" + "!" * 72)
        print("CUDA OUT OF MEMORY -- recording as a result, not swallowing it")
        print("!" * 72)
        tb = traceback.format_exc()
        print(tb)
        alloc = reserved = 0.0
        if torch.cuda.is_available():
            alloc = torch.cuda.max_memory_allocated() / (1024**2)
            reserved = torch.cuda.max_memory_reserved() / (1024**2)
        result.update(
            status="oom",
            error_type="torch.cuda.OutOfMemoryError",
            error_message=str(e),
            traceback=tb,
            memory_at_oom={
                "torch_allocated_peak_mb": alloc,
                "torch_reserved_peak_mb": reserved,
            },
        )
        _write(result, out_dir, tag)
        return 2

    except Exception as e:
        tb = traceback.format_exc()
        # Not every out-of-memory surfaces as torch.cuda.OutOfMemoryError -- cuBLAS
        # and cuDNN workspace failures come through as plain RuntimeErrors. Classify
        # by message so a genuine OOM is never mislabelled as an unrelated crash.
        msg = str(e).lower()
        is_oom = isinstance(e, RuntimeError) and (
            "out of memory" in msg or "cuda error: out of memory" in msg
            or "cublas_status_alloc_failed" in msg
        )
        if is_oom:
            print("\n" + "!" * 72)
            print("OUT OF MEMORY (reported as "
                  f"{type(e).__name__}) -- recording as a result")
            print("!" * 72)
            print(tb)
            alloc = reserved = 0.0
            if torch.cuda.is_available():
                alloc = torch.cuda.max_memory_allocated() / (1024**2)
                reserved = torch.cuda.max_memory_reserved() / (1024**2)
            result.update(
                status="oom", error_type=type(e).__name__,
                error_message=str(e), traceback=tb,
                memory_at_oom={
                    "torch_allocated_peak_mb": alloc,
                    "torch_reserved_peak_mb": reserved,
                },
            )
            _write(result, out_dir, tag)
            return 2

        print(f"\nFAILED: {type(e).__name__}: {e}\n{tb}")
        result.update(
            status="error", error_type=type(e).__name__,
            error_message=str(e), traceback=tb,
        )
        _write(result, out_dir, tag)
        return 1

    _write(result, out_dir, tag)
    return 0


def _write(result: dict, out_dir: Path, tag: str) -> None:
    path = out_dir / f"{tag}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    code = main()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raise SystemExit(code)
