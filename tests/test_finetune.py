"""LoRA setup, parameter counting, evaluation and the results table."""

import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "part2_finetuning"))
import finetune  # noqa: E402
import run_all  # noqa: E402
from common.induction import induction_scores  # noqa: E402


def lora_model(rank=4):
    from peft import get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=32, n_embd=24, n_layer=3, n_head=2))
    args = argparse.Namespace(lora_r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                              lora_targets=["c_attn"])
    tokens = torch.arange(10)[None]
    before = base.eval()(tokens).logits.detach()
    return get_peft_model(base, finetune._lora_config(args)), tokens, before


class LoraTest(unittest.TestCase):
    def test_trainable_count_is_rank_times_inputs_plus_outputs(self):
        for rank in (1, 4):
            model, _, _ = lora_model(rank)
            trainable, total = finetune.count_logical_params(model)
            self.assertEqual(trainable, rank * (24 + 72) * 3)
            self.assertGreater(total, trainable)

    def test_a_new_adapter_changes_nothing_and_training_moves_only_the_adapter(self):
        model, tokens, before = lora_model()
        torch.testing.assert_close(model.eval()(tokens).logits, before)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        self.assertTrue(all("lora_" in n for n, p in model.named_parameters() if p.requires_grad))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(3):
            model(tokens, labels=tokens).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(p, frozen[name]), name)
        self.assertTrue(all(p.abs().max() > 0 for n, p in model.named_parameters() if "lora_B" in n))
        self.assertFalse(torch.allclose(model.eval()(tokens).logits, before))

    def test_packed_4bit_weights_count_as_two_parameters_per_byte(self):
        class Params4bit(torch.nn.Parameter):
            pass

        module = torch.nn.Module()
        module.packed = Params4bit(torch.zeros(50, dtype=torch.uint8), requires_grad=False)
        module.plain = torch.nn.Parameter(torch.zeros(7))
        self.assertEqual(finetune.count_logical_params(module), (7, 107))


class EvaluateTest(unittest.TestCase):
    def test_loss_is_per_token_and_shifted_by_one(self):
        class Fixed(torch.nn.Module):
            """Puts log-odds 2 on token 1 at every position."""

            def forward(self, input_ids, attention_mask):
                logits = torch.zeros(*input_ids.shape, 4)
                logits[..., 1] = 2.0
                return types.SimpleNamespace(logits=logits)

        def batch(labels):
            t = torch.tensor([labels])
            return {"input_ids": t.clamp(min=0), "attention_mask": torch.ones_like(t), "labels": t}

        # Batch one scores three tokens (1, 1, 1), batch two scores one token (2).
        # The first label of a sequence has no prediction and must not count.
        batches = [batch([3, 1, 1, 1]), batch([-100, -100, 2])]
        hit = -math.log(math.exp(2) / (math.exp(2) + 3))
        miss = -math.log(1 / (math.exp(2) + 3))
        result = finetune.evaluate(Fixed(), batches, "cpu")
        self.assertEqual(result["val_tokens"], 4)
        self.assertAlmostEqual(result["val_loss"], (3 * hit + miss) / 4, places=5)
        self.assertAlmostEqual(result["val_ppl"], math.exp(result["val_loss"]), places=5)


class InductionProbeTest(unittest.TestCase):
    def test_a_perfect_induction_head_scores_one(self):
        length = 8

        class Perfect(torch.nn.Module):
            def forward(self, tokens, output_attentions=False):
                batch, size = tokens.shape
                attention = torch.zeros(batch, 2, size, size)
                for q in range(size):
                    attention[:, 0, q, max(q - length + 1, 0)] = 1.0  # induction head
                    attention[:, 1, q, max(q - 1, 0)] = 1.0  # previous-token head
                logits = torch.zeros(batch, size, 50)
                logits[:, length:].scatter_(2, tokens[:, 1:length + 1, None], 20.0)
                return types.SimpleNamespace(attentions=(attention,), logits=logits)

        scores = induction_scores(Perfect(), seq_len=length, batch_size=2, vocab_size=50, device="cpu")
        self.assertEqual(scores["induction_score"], [[1.0, 0.0]])
        # At the first scored position the token to copy from is also the previous token,
        # so the perfect head earns 1 of the 15 previous-token points.
        torch.testing.assert_close(torch.tensor(scores["prev_token_score"]), torch.tensor([[1 / 15, 1.0]]))
        self.assertEqual(scores["max_induction_head"], "L0H0")
        self.assertGreater(scores["in_context_learning_score"], 0)


class TableTest(unittest.TestCase):
    def test_paged_marginal_and_failed_runs_are_labelled(self):
        def run(tag, method, reserved, status="ok"):
            memory = {"torch_allocated_peak_mb": 100.0, "torch_reserved_peak_mb": reserved}
            return {"tag": tag, "status": status, "args": {"model": "gpt2", "method": method},
                    "device_info": {"name": "GPU", "total_vram_mb": 4000.0},
                    "model_info": {"trainable_params": 1234, "trainable_pct": 0.5},
                    "train_memory": memory, "memory_at_oom": memory, "train_time_s": 90.0,
                    "steady_state_s_per_step": 0.25,
                    "final_metrics": {"val_loss": 1.0, "val_ppl": math.e}}

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for r in (run("fits", "lora", 1000.0), run("edge", "lora", 3900.0),
                      run("paged", "full", 5000.0), run("failed", "full", 3200.0, "oom")):
                (folder / f"{r['tag']}.json").write_text(json.dumps(r), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                run_all.build_table(folder)
            lines = (folder / "COMPARISON.md").read_text(encoding="utf-8").splitlines()
        row = {t: next(x for x in lines if x.startswith(f"| `{t}`")) for t in
               ("fits", "edge", "paged", "failed")}
        self.assertIn("| yes | 1.5 min | 0.250 | 1.0000 | 2.72 |", row["fits"])
        self.assertIn("marginal", row["edge"])
        self.assertIn("NO - spilled to host RAM", row["paged"])
        self.assertIn("**NO - OOM** | -- | -- | -- | -- |", row["failed"])


if __name__ == "__main__":
    unittest.main()
