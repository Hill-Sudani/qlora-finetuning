"""
The fine-tuning task: instruction following on Databricks Dolly-15k.

WHY THIS TASK
-------------
The comparison in Part 2 is only meaningful if the task is (a) something the base
model is genuinely bad at, so there is headroom to measure, and (b) scoreable
with a number, not just vibes.

Instruction following on Dolly fits both. Base GPT-2 was trained on raw web text
with no instruction data at all, so given "### Instruction: Explain photosynthesis"
it will happily continue with more instruction-looking text rather than answering.
Fine-tuning has to teach it the *format* (answer after the marker, then stop) and
some of the *content* style. That is a real, visible behaviour change.

Dolly-15k is human-written (Databricks employees), CC-BY-SA licensed, ungated, and
small enough to download in seconds.

THE LOSS MASK -- the single most important detail in this file
--------------------------------------------------------------
Each example is rendered as:

    ### Instruction:
    <instruction>

    ### Response:
    <response><|endoftext|>

and we set `labels = -100` for every token in the prompt portion. PyTorch's
cross_entropy ignores index -100, so **no loss is computed on the instruction
tokens**. Only the response is scored.

This matters for two reasons:
  1. Training: we want the model to learn "given this instruction, produce this
     response", not to get better at generating instructions. Without the mask a
     large fraction of the gradient signal is spent modelling the prompt.
  2. Evaluation: "perplexity" is only comparable across methods if it is measured
     on the same tokens. Response-only perplexity is a direct measure of "how well
     does this model produce the kind of answer we fine-tuned toward". Whole-
     sequence perplexity would be diluted by the prompt tokens, which every method
     models about equally well, compressing the differences we are trying to see.

Downloading is done with urllib against the HF resolve URL rather than through the
`datasets` library, so the pipeline does not break when that library changes its
API between major versions.
"""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import Dataset

DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
    "resolve/main/databricks-dolly-15k.jsonl"
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

# Fixed prompts used for qualitative generation across every method, so the
# side-by-side samples in the README differ only by the training method.
EVAL_PROMPTS = [
    "Why is the sky blue?",
    "Give me three tips for staying focused while studying.",
    "What is the difference between a list and a tuple in Python?",
    "Write a short poem about the ocean.",
    "Explain what a neural network is to a ten year old.",
]


def download_dolly(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "databricks-dolly-15k.jsonl"
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    print(f"Downloading Dolly-15k from HuggingFace ...")
    req = urllib.request.Request(DOLLY_URL, headers={"User-Agent": "qlora-project/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    path.write_bytes(data)
    print(f"  saved {len(data)/1e6:.1f} MB to {path}")
    return path


def load_examples(
    max_examples: int | None = None,
    seed: int = 1337,
    data_dir: Path = DATA_DIR,
) -> list[dict]:
    """Load Dolly, keep only context-free instruction/response pairs, shuffle.

    Dropping examples that have a `context` field keeps sequences short (so they
    fit in a 256-token window without truncating away the answer) and makes the
    task purely "follow the instruction" rather than "do reading comprehension".
    """
    path = download_dolly(data_dir)

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("context", "").strip():
                continue  # skip context-dependent examples
            instr = obj.get("instruction", "").strip()
            resp = obj.get("response", "").strip()
            if not instr or not resp:
                continue
            # Drop pathologically long responses; they would be truncated anyway
            # and truncation mid-answer teaches the model to never emit EOS.
            if len(resp) > 900:
                continue
            rows.append({"instruction": instr, "response": resp})

    random.Random(seed).shuffle(rows)
    if max_examples is not None:
        rows = rows[:max_examples]
    return rows


class InstructionDataset(Dataset):
    """Tokenized, loss-masked instruction examples.

    Returns dicts of `input_ids`, `attention_mask`, `labels`, all length
    `max_length` after padding by the collator.
    """

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.features = [self._encode(ex) for ex in examples]
        # Drop any example whose response was entirely truncated away -- it would
        # contribute zero unmasked labels and produce a NaN loss.
        self.features = [f for f in self.features if (f["labels"] != -100).any()]

    def _encode(self, ex: dict) -> dict:
        prompt = PROMPT_TEMPLATE.format(instruction=ex["instruction"])
        # eos_token terminates the answer. Without it the fine-tuned model never
        # learns to stop and will ramble until it hits max_new_tokens.
        answer = ex["response"] + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + answer_ids)[: self.max_length]

        # -100 on the prompt: cross_entropy's ignore_index. See module docstring.
        labels = ([-100] * len(prompt_ids) + answer_ids)[: self.max_length]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "n_response_tokens": int(sum(1 for t in labels if t != -100)),
        }

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict:
        return self.features[idx]


def make_collator(pad_token_id: int):
    """Pad a batch to its longest member (dynamic padding).

    Dynamic padding rather than padding everything to max_length is a real memory
    win: activation memory scales with the padded sequence length, so batches of
    short examples cost proportionally less. Attention mask is 0 on pad positions
    and labels are -100 there, so padding contributes to neither attention nor loss.
    """

    def collate(batch: list[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)

        input_ids, attention_mask, labels = [], [], []
        for b in batch:
            ids = b["input_ids"]
            lab = b["labels"]
            pad_len = max_len - len(ids)

            input_ids.append(
                torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            )
            attention_mask.append(
                torch.cat(
                    [torch.ones(len(ids), dtype=torch.long),
                     torch.zeros(pad_len, dtype=torch.long)]
                )
            )
            labels.append(
                torch.cat([lab, torch.full((pad_len,), -100, dtype=torch.long)])
            )

        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

    return collate


def build_datasets(
    tokenizer,
    n_train: int = 2000,
    n_val: int = 200,
    max_length: int = 256,
    seed: int = 1337,
) -> tuple[InstructionDataset, InstructionDataset]:
    """Build train/val splits. Identical across every fine-tuning method, given
    the same seed -- this is what makes the comparison apples-to-apples."""
    rows = load_examples(max_examples=n_train + n_val, seed=seed)
    if len(rows) < n_train + n_val:
        raise SystemExit(
            f"Only {len(rows)} usable examples after filtering; "
            f"requested {n_train + n_val}."
        )

    train = InstructionDataset(rows[:n_train], tokenizer, max_length)
    val = InstructionDataset(rows[n_train : n_train + n_val], tokenizer, max_length)

    print(
        f"  dataset: {len(train)} train / {len(val)} val examples, "
        f"max_length={max_length}"
    )
    avg_resp = sum(f["n_response_tokens"] for f in train.features) / len(train)
    print(f"  mean response length: {avg_resp:.0f} tokens (loss is computed on these only)")
    return train, val
