"""
TinyShakespeare loading and a character-level tokenizer.

Why character-level? Two reasons:
  1. It removes the tokenizer from the list of things you have to trust. The
     vocabulary is just "the set of distinct characters in the file" (65 of them),
     so you can verify encode/decode by eye.
  2. It makes the model's job legibly hard. A char-level model has to learn
     spelling, word boundaries, and Shakespearean formatting conventions from
     scratch, so the qualitative improvement over training is very visible --
     which is exactly what Part 1 is meant to demonstrate.

Part 2 uses GPT-2's real BPE tokenizer instead, which is a useful contrast to
have seen both of.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_tinyshakespeare(data_dir: Path = DATA_DIR) -> Path:
    """Fetch input.txt if we don't already have it. Returns the path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "tinyshakespeare.txt"
    if path.exists() and path.stat().st_size > 0:
        return path

    print(f"Downloading TinyShakespeare from {TINY_SHAKESPEARE_URL} ...")
    with urllib.request.urlopen(TINY_SHAKESPEARE_URL, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    path.write_text(text, encoding="utf-8")
    print(f"  saved {len(text):,} characters to {path}")
    return path


class CharTokenizer:
    """Maps characters <-> integer ids. The entire vocabulary is the sorted set
    of unique characters in the training text."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"chars": self.chars}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])


def prepare_data(
    data_dir: Path = DATA_DIR, val_fraction: float = 0.1
) -> tuple[np.ndarray, np.ndarray, CharTokenizer]:
    """Download, tokenize, and split into train/val as flat uint16 arrays.

    We keep the whole corpus as one long 1-D array of token ids rather than as
    discrete examples. Training batches are then random windows into that array.
    This is standard for language modelling: there are no natural "examples", just
    a stream of text, and every position is a training signal.

    The split is a *contiguous* tail, not a random shuffle, so validation text is
    genuinely unseen rather than interleaved with training text.
    """
    path = download_tinyshakespeare(data_dir)
    text = path.read_text(encoding="utf-8")

    tokenizer = CharTokenizer.from_text(text)
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)

    n_val = int(len(ids) * val_fraction)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]

    print(
        f"  vocab_size={tokenizer.vocab_size}  "
        f"train={len(train_ids):,} tokens  val={len(val_ids):,} tokens"
    )
    return train_ids, val_ids, tokenizer


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: str,
    generator: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of random (context, next-token) windows.

    x is data[i : i+block_size] and y is data[i+1 : i+1+block_size], i.e. y is x
    shifted left by one. So at every position t, the model sees x[:t+1] and must
    predict y[t] == x[t+1]. One forward pass therefore produces block_size
    prediction targets per sequence, not just one -- this is why causal masking
    matters, and it is what makes LM pretraining so sample-efficient.
    """
    ix = generator.integers(0, len(data) - block_size - 1, size=batch_size)

    # .astype(np.int64) because embedding lookups need int64 indices, and the
    # stored uint16 saves memory on disk/RAM but is not a valid index dtype.
    x = torch.from_numpy(
        np.stack([data[i : i + block_size].astype(np.int64) for i in ix])
    )
    y = torch.from_numpy(
        np.stack([data[i + 1 : i + 1 + block_size].astype(np.int64) for i in ix])
    )

    if device.startswith("cuda"):
        # pin_memory + non_blocking lets the H2D copy overlap with compute.
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)

    return x, y
