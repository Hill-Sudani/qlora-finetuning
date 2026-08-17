"""
A small GPT-style decoder-only transformer, written from scratch in PyTorch.

This is deliberately written to be *readable* rather than maximally fast. Every
tensor shape is annotated. If you built a NumPy neural net with manual backprop,
the only thing that is really new here is that autograd computes the backward
pass for you -- the forward pass below is the same kind of explicit math.

Shape notation used throughout:
    B = batch size
    T = time / sequence length (number of tokens)
    C = channels / embedding dimension (n_embd)
    nh = number of attention heads
    hs = head size = C // nh

CONNECTION TO YOUR INDUCTION HEADS PROJECT
------------------------------------------
The `CausalSelfAttention` module below is the *same mechanism* you studied when
reproducing Anthropic's induction-head results. Concretely:

  - Q/K/V are produced by a single fused linear projection (`c_attn`) and then
    split. That is purely an efficiency trick; mathematically it is three
    separate linear maps W_Q, W_K, W_V exactly as in the interpretability
    literature.
  - The attention pattern A = softmax(QK^T / sqrt(hs) + causal_mask) is the
    "where does this token read from" matrix you were visualising.
  - The output is A @ V followed by an output projection (`c_proj`), which is
    the W_O of the QK/OV circuit decomposition.

An induction head is a specific *learned* pattern in this exact machinery: a
head whose QK circuit matches "the token after the previous copy of me" and
whose OV circuit copies that token forward. Nothing in the code below builds
that in -- it emerges from training, which is the whole point. See
`induction_probe.py` in this directory, which runs the standard repeated-random-
sequence test against this from-scratch model to check whether induction heads
actually formed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """Hyperparameters defining the model architecture."""

    block_size: int = 256  # maximum context length (T can never exceed this)
    vocab_size: int = 65  # set by the tokenizer; 65 for TinyShakespeare chars
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = True  # use bias in Linear/LayerNorm? nanoGPT finds False is fine
    # If True, use the explicit einsum/softmax attention implementation so you can
    # read (and hook into) the raw attention probabilities. If False, use PyTorch's
    # fused scaled_dot_product_attention, which is much faster and uses far less
    # memory but does not materialise the T x T attention matrix.
    explicit_attention: bool = False


class LayerNorm(nn.Module):
    """LayerNorm with an optional bias. PyTorch's built-in doesn't allow bias=False."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention.

    This is the heart of the model and the direct analogue of the attention you
    analysed in the induction-heads work.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.explicit_attention = config.explicit_attention

        # One fused projection producing Q, K and V at once: (C) -> (3C).
        # Equivalent to three separate (C -> C) matrices W_Q, W_K, W_V.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # The W_O of the OV circuit: mixes the concatenated head outputs back to C.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: a lower-triangular matrix of ones. Registered as a buffer so
        # it moves with .to(device) but is not a trainable parameter.
        # Shape (1, 1, block_size, block_size) so it broadcasts over (B, nh, T, T).
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
            persistent=False,
        )

        # Set by forward() when explicit_attention is on, so probes can read it.
        # Shape (B, nh, T, T). Kept off the graph via .detach() to avoid leaks.
        self.last_attn_probs: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, store_attn: bool = False) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V and split. Each is (B, T, C).
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape each into per-head views: (B, T, C) -> (B, nh, T, hs).
        # The transpose puts the head dimension next to batch so the matmuls below
        # are batched over (B, nh) independent attention computations.
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        if self.explicit_attention or store_attn:
            # ---- The explicit, inspectable path -------------------------------
            # scores[b, h, i, j] = how much token i wants to read from token j
            # (B, nh, T, hs) @ (B, nh, hs, T) -> (B, nh, T, T)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)

            # Causal masking: token i may not attend to any j > i. We set those
            # entries to -inf *before* the softmax so they receive exactly zero
            # probability. Slicing to [:T, :T] handles sequences shorter than
            # block_size (e.g. during generation).
            scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

            # Softmax over the *key* dimension: each query row sums to 1.
            attn = F.softmax(scores, dim=-1)

            if store_attn:
                self.last_attn_probs = attn.detach()

            attn = self.attn_dropout(attn)

            # Weighted sum of value vectors: (B, nh, T, T) @ (B, nh, T, hs)
            y = attn @ v
        else:
            # ---- The fast path -------------------------------------------------
            # Mathematically identical to the block above, but fused into a single
            # kernel that never materialises the (B, nh, T, T) matrix. This is what
            # makes long contexts tractable in memory.
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )

        # Re-assemble heads side by side: (B, nh, T, hs) -> (B, T, C).
        # .contiguous() is required because transpose only changes strides.
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network. Applied to each token independently.

    Widens to 4x the embedding dimension, applies a nonlinearity, projects back.
    Attention moves information *between* positions; the MLP does per-position
    computation on whatever attention gathered.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer block: pre-norm attention, then pre-norm MLP, both residual.

    Note the *pre-norm* structure (LayerNorm inside the residual branch, not after
    the addition). This is what GPT-2 and essentially every modern transformer use,
    because it keeps a clean identity path from input to output and makes deep
    stacks trainable without careful warmup tricks.

    The "residual stream" framing from the interpretability literature you worked
    in is literally this: `x` is the residual stream, and each block *reads* from
    it and *writes* an update back into it.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, store_attn: bool = False) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), store_attn=store_attn)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """A small decoder-only GPT."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
                wpe=nn.Embedding(config.block_size, config.n_embd),  # learned positions
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the matrix that maps token id -> embedding is reused
        # (transposed) to map final hidden state -> logits over tokens. Saves
        # vocab_size * n_embd parameters and empirically helps small models.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

        # GPT-2's scaled init for residual projections: with n_layer blocks each
        # adding into the residual stream, variance grows like n_layer. Scaling
        # these by 1/sqrt(2*n_layer) keeps the stream's variance stable at init.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = True) -> int:
        """Count parameters. By convention the positional embeddings are excluded
        from the headline 'model size' number, following the GPT-2 paper."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        store_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        idx:     (B, T) int64 token ids
        targets: (B, T) int64 token ids, shifted by one by the *caller*
        returns: (logits, loss)
        """
        device = idx.device
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.config.block_size}"
        )

        pos = torch.arange(0, T, dtype=torch.long, device=device)  # (T,)

        tok_emb = self.transformer.wte(idx)  # (B, T, C)
        pos_emb = self.transformer.wpe(pos)  # (T, C), broadcasts over batch

        # This addition is the start of the residual stream.
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x, store_attn=store_attn)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)  # (B, T, vocab_size)
            # cross_entropy wants (N, vocab) and (N,), so flatten batch and time.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        else:
            # Inference shortcut: we only need logits for the final position, so
            # skip the lm_head matmul on all the earlier ones.
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab_size)
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` continuations of `idx` (B, T).

        Note this is the naive O(T^2) implementation with no KV cache: every step
        re-runs the whole context. Fine at this scale; a KV cache is the standard
        optimisation and is what production inference stacks do.
        """
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            # Crop the context to the last block_size tokens -- the model has no
            # positional embeddings beyond that and would index out of range.
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)  # (B, vocab)

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                # Mask everything below the k-th best logit.
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)

        if was_training:
            self.train()
        return idx

    def configure_optimizers(
        self, weight_decay: float, learning_rate: float, betas: tuple[float, float]
    ) -> torch.optim.Optimizer:
        """AdamW with weight decay applied only to matmul weights.

        Biases and LayerNorm gains are 1-D tensors; decaying them toward zero has
        no useful regularising effect and slightly hurts. This split is standard.
        """
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)

        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)
