"""
lens.interp
~~~~~~~~~~~

Two core mechanistic interpretability techniques:

LogitLens
    Projects the residual stream at every layer through the final
    LayerNorm + unembed matrix. Reveals how the model's implicit
    prediction evolves through the forward pass.

ActivationPatcher
    Systematically runs (clean, corrupted) forward pass pairs, patching
    one site at a time and measuring the effect on the output. This is
    causal tracing, as introduced in "Locating and Editing Factual
    Associations in GPT" (Meng et al., 2022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lens.model.gpt import GPT
from lens.hooks.registry import HookRegistry


# ── LogitLens ─────────────────────────────────────────────────────────

@dataclass
class LogitLensResult:
    """Collected output of a logit lens pass."""
    # Layer index → top-k (token_id, probability) at each sequence position
    layer_topk: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Layer index → full probability distribution (B, T, vocab)
    layer_probs: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Final layer output for reference
    final_probs: Optional[torch.Tensor] = None


class LogitLens:
    """Decode the residual stream at every layer.

    The key insight: if we apply the same LayerNorm + unembed that sits
    at the very end of the model to the residual stream *after each
    layer*, we get a probability distribution over the vocabulary that
    tells us what the model would predict if it had to commit right now.

    This lets us see *when* the model "decides" on a prediction and which
    layers are responsible for injecting factual knowledge.
    """

    def __init__(self, model: GPT):
        self.model = model
        self.registry = HookRegistry(model)

    @torch.no_grad()
    def run(
        self,
        tokens: torch.Tensor,   # (B, T) integer token ids
        top_k: int = 5,
    ) -> LogitLensResult:
        """Run a forward pass and decode every layer's residual stream.

        Args:
            tokens: token indices, shape (B, T).
            top_k:  number of top predictions to record per (layer, position).

        Returns:
            LogitLensResult with layer_topk and layer_probs populated.
        """
        n_layers = self.model.cfg.n_layers
        result = LogitLensResult()

        with self.registry.capture_residuals(n_layers) as residuals:
            logits, _ = self.model(tokens)

        result.final_probs = F.softmax(logits, dim=-1).cpu()

        for layer_idx in range(n_layers):
            res = residuals.get(layer_idx)
            if res is None:
                continue
            # Apply the final LayerNorm and unembedding to this residual.
            # This is the "lens" — we use the model's own output projection.
            normed = self.model.ln_final(res.to(tokens.device))
            layer_logits = self.model.unembed(normed)          # (B, T, vocab)
            probs = F.softmax(layer_logits, dim=-1).cpu()
            result.layer_probs[layer_idx] = probs
            result.layer_topk[layer_idx] = torch.topk(probs, k=top_k, dim=-1)

        return result

    def top_tokens(
        self,
        result: LogitLensResult,
        decode_fn: Callable[[int], str],
        position: int = -1,
        layer: Optional[int] = None,
    ) -> List[Tuple[int, str, str]]:
        """Return (layer, token_string, probability) tuples for inspection.

        Args:
            result:    output of run().
            decode_fn: maps token id → string (e.g. tokenizer.decode).
            position:  sequence position to inspect (-1 = last token).
            layer:     if given, only return results for this layer.
        """
        layers = [layer] if layer is not None else sorted(result.layer_topk.keys())
        rows = []
        for l in layers:
            topk = result.layer_topk[l]
            # topk.values / topk.indices: (B, T, k) — take batch 0
            probs_at_pos = topk.values[0, position]    # (k,)
            ids_at_pos   = topk.indices[0, position]   # (k,)
            for tid, prob in zip(ids_at_pos.tolist(), probs_at_pos.tolist()):
                rows.append((l, decode_fn(tid), f"{prob:.4f}"))
        return rows


# ── ActivationPatcher ─────────────────────────────────────────────────

@dataclass
class PatchResult:
    """Result of one activation patching experiment."""
    layer: int
    # How much does patching this layer move the output toward the clean answer?
    # Defined as (patched_prob - corrupted_prob) / (clean_prob - corrupted_prob)
    # Range: 0 = no effect, 1 = fully restored, >1 = overshoot
    normalized_effect: float
    clean_prob: float
    corrupted_prob: float
    patched_prob: float


class ActivationPatcher:
    """Causal tracing via activation patching.

    For each layer (optionally each position), run:
        1. Clean forward pass on the clean input.
        2. Corrupted forward pass on the corrupted input.
        3. For each candidate site (layer, position):
               a. Run the corrupted input but replace the site's activation
                  with the one from the clean run.
               b. Measure how much the output probability of the clean
                  answer is restored.

    High normalized_effect at site S means S is causally important for
    the clean behaviour.

    Reference: Meng et al. (2022) "Locating and Editing Factual
    Associations in GPT-2" — https://arxiv.org/abs/2202.05262
    """

    def __init__(self, model: GPT):
        self.model = model
        self.registry = HookRegistry(model)

    @torch.no_grad()
    def run(
        self,
        clean_tokens: torch.Tensor,      # (1, T)
        corrupted_tokens: torch.Tensor,  # (1, T)
        answer_token_id: int,
        answer_position: int = -1,
        layers: Optional[List[int]] = None,
    ) -> List[PatchResult]:
        """Run full layer-by-layer patching experiment.

        Args:
            clean_tokens:      tokens for the clean (factually correct) input.
            corrupted_tokens:  tokens for the corrupted (e.g. subject replaced) input.
            answer_token_id:   the token id we track (e.g. "Paris").
            answer_position:   sequence position where the answer appears.
            layers:            list of layer indices to patch; defaults to all.

        Returns:
            List of PatchResult, one per layer.
        """
        n_layers = self.model.cfg.n_layers
        if layers is None:
            layers = list(range(n_layers))

        device = next(self.model.parameters()).device
        clean_tokens = clean_tokens.to(device)
        corrupted_tokens = corrupted_tokens.to(device)

        # ── Step 1: clean run ──────────────────────────────────────
        with self.registry.capture_residuals(n_layers) as clean_res:
            clean_logits, _ = self.model(clean_tokens)
        clean_prob = self._prob(clean_logits, answer_token_id, answer_position)

        # ── Step 2: corrupted run ──────────────────────────────────
        corrupted_logits, _ = self.model(corrupted_tokens)
        corrupted_prob = self._prob(corrupted_logits, answer_token_id, answer_position)

        # ── Step 3: patch each layer ───────────────────────────────
        results = []
        for layer_idx in layers:
            saved = clean_res.get(layer_idx)
            if saved is None:
                continue
            saved = saved.to(device)

            with self.registry.patch({f"blocks.{layer_idx}": saved}):
                patched_logits, _ = self.model(corrupted_tokens)
            patched_prob = self._prob(patched_logits, answer_token_id, answer_position)

            denom = clean_prob - corrupted_prob
            norm = (patched_prob - corrupted_prob) / denom if abs(denom) > 1e-8 else 0.0

            results.append(PatchResult(
                layer=layer_idx,
                normalized_effect=float(norm),
                clean_prob=float(clean_prob),
                corrupted_prob=float(corrupted_prob),
                patched_prob=float(patched_prob),
            ))

        return results

    def _prob(
        self,
        logits: torch.Tensor,
        token_id: int,
        position: int,
    ) -> float:
        probs = F.softmax(logits[0, position], dim=-1)
        return probs[token_id].item()
