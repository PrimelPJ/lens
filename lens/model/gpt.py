"""
lens.model.gpt
~~~~~~~~~~~~~~

A clean, from-scratch GPT implementation. Every operation is annotated
with the tensor shapes involved so the code doubles as a reference.

Architecture:
    tokens → embedding → N × TransformerBlock → LayerNorm → unembed → logits

Each TransformerBlock contains:
    - Pre-norm multi-head causal self-attention
    - Residual connection
    - Pre-norm feed-forward MLP (4× hidden width)
    - Residual connection
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Configuration ─────────────────────────────────────────────────────

@dataclass
class GPTConfig:
    """All the knobs for a GPT model."""
    vocab_size: int = 50_257        # GPT-2 BPE vocabulary
    context_len: int = 256          # maximum sequence length
    d_model: int = 384              # residual stream width
    n_heads: int = 6                # attention heads
    n_layers: int = 6               # transformer blocks
    dropout: float = 0.1
    bias: bool = True               # biases in Linear / LayerNorm

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


# ── Attention ─────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Input shape:  (B, T, C)  where C == d_model
    Output shape: (B, T, C)
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        # Q, K, V projections packed into one matrix for efficiency.
        # Shape: (C, 3C)
        self.c_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        # Output projection: (C, C)
        self.c_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask: upper triangle is -inf so future tokens are invisible.
        # Registered as a buffer so it moves with the model to GPU/CPU.
        mask = torch.triu(
            torch.ones(cfg.context_len, cfg.context_len, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", mask)

        # Will be populated by the hook system.
        self.attn_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, d_model
        H = self.cfg.n_heads
        D = self.cfg.d_head  # per-head dimension

        # Project to Q, K, V — each (B, T, C)
        q, k, v = self.c_attn(x).split(C, dim=2)

        # Reshape to (B, H, T, D) for batched head-wise operations
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        # Scaled dot-product: (B, H, T, T)
        scale = 1.0 / math.sqrt(D)
        attn = (q @ k.transpose(-2, -1)) * scale

        # Apply causal mask: future positions → -inf → softmax → 0
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Stash weights for visualisation / probing
        self.attn_weights = attn.detach()

        # Weighted sum of values: (B, H, T, D) → (B, T, C)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(out))


# ── MLP ───────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """Position-wise feed-forward network.

    Expands d_model by 4×, applies GELU, projects back.
    Input/output shape: (B, T, C)
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1   = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.act   = nn.GELU()
        self.fc2   = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.drop  = nn.Dropout(cfg.dropout)

        # Pre-activation hook point
        self.pre_act: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        self.pre_act = h.detach()   # neuron activations before nonlinearity
        return self.drop(self.fc2(self.act(h)))


# ── Transformer block ─────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """Single GPT-style transformer block with pre-norm.

    residual_out = x + Attn(LN1(x))
    output       = residual_out + MLP(LN2(residual_out))
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.d_model, elementwise_affine=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.d_model, elementwise_affine=cfg.bias)
        self.mlp  = MLP(cfg)

        # Residual stream after this block — populated during forward pass
        # and read by the logit lens and activation patcher.
        self.residual_out: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        self.residual_out = x  # not detached — patcher may want gradients
        return x


# ── Full GPT ──────────────────────────────────────────────────────────

class GPT(nn.Module):
    """GPT language model.

    forward(idx) → logits  shape (B, T, vocab_size)
    forward(idx, targets)  → (logits, loss)
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb  = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb  = nn.Embedding(cfg.context_len, cfg.d_model)
        self.drop     = nn.Dropout(cfg.dropout)
        self.blocks   = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model, elementwise_affine=cfg.bias)
        self.unembed  = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: the embedding and unembedding matrices share weights.
        # This is standard in GPT-2 and halves the parameter count.
        self.tok_emb.weight = self.unembed.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Scale down residual projections by 1/sqrt(n_layers) to keep the
        # residual stream variance stable at init (GPT-2 paper, §2.3).
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.cfg.n_layers))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,                # (B, T) token indices
        targets: Optional[torch.Tensor] = None,  # (B, T) for training
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        assert T <= self.cfg.context_len, (
            f"Sequence length {T} exceeds context_len {self.cfg.context_len}"
        )

        # Build the initial residual stream: token + positional embeddings
        pos   = torch.arange(T, device=idx.device)           # (T,)
        x     = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)

        # Run through all transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)                          # (B, T, C)
        logits = self.unembed(x)                      # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy loss; reshape to (B*T, vocab) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive generation. Returns idx with max_new_tokens appended."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx

    def residual_stream(self, layer: int) -> Optional[torch.Tensor]:
        """Return the residual stream tensor after `layer` (0-indexed)."""
        return self.blocks[layer].residual_out
