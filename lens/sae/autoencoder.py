"""
lens.sae
~~~~~~~~

Sparse Autoencoder (SAE) for decomposing superposition in transformer
residual streams.

Background
----------
A major challenge in interpreting transformers is *superposition*: a
single neuron can represent multiple unrelated features simultaneously
(Elhage et al., 2022, "Toy Models of Superposition"). The residual stream
is therefore polysemantic — a d-dimensional vector packs far more than d
concepts.

An SAE addresses this by learning a dictionary of n >> d directions such
that:
  1. The residual stream can be approximately reconstructed as a *sparse*
     linear combination of dictionary atoms.
  2. Each atom corresponds to one interpretable concept.

The SAE is an autoencoder with a ReLU bottleneck and an L1 sparsity
penalty on the hidden code:

    z = ReLU(W_e @ x + b_e)          encoder
    x̂ = W_d @ z + b_d               decoder (W_d columns are unit-normed)
    L = ||x - x̂||² + λ||z||₁         reconstruction + sparsity

After training, z is the sparse "feature activation" vector. The
top-activating inputs for each feature index are the feature's "exemplars".

Reference: Bricken et al. (2023) "Towards Monosemanticity: Decomposing
Language Models With Dictionary Learning"
https://transformer-circuits.pub/2023/monosemantic-features/index.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ── SAE config ────────────────────────────────────────────────────────

@dataclass
class SAEConfig:
    d_model: int = 384          # residual stream width (input/output dim)
    n_features: int = 4096      # dictionary size (>> d_model)
    l1_coeff: float = 1e-3      # sparsity penalty weight (λ)
    lr: float = 1e-4
    batch_size: int = 512
    n_epochs: int = 5
    device: str = "cpu"


# ── Sparse Autoencoder ────────────────────────────────────────────────

class SparseAutoencoder(nn.Module):
    """Sparse autoencoder for a single residual stream layer.

    Attributes:
        W_enc:  encoder weight matrix,  shape (d_model, n_features)
        b_enc:  encoder bias,           shape (n_features,)
        W_dec:  decoder weight matrix,  shape (n_features, d_model)
                — columns are L2-normalised during training
        b_dec:  decoder bias,           shape (d_model,)
        b_pre:  pre-encoder bias,       shape (d_model,)
                Subtracted before encoding, added back after decoding.
                Lets the SAE learn a centred dictionary (following Anthropic
                usage).
    """

    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg

        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.n_features))
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_features))
        self.W_dec = nn.Parameter(torch.empty(cfg.n_features, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))
        self.b_pre = nn.Parameter(torch.zeros(cfg.d_model))

        nn.init.kaiming_uniform_(self.W_enc, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.W_dec, nonlinearity="linear")
        self._normalize_decoder_()

    def _normalize_decoder_(self) -> None:
        """Normalise decoder columns to unit L2 norm (in-place)."""
        with torch.no_grad():
            norms = self.W_dec.norm(dim=1, keepdim=True).clamp(min=1e-8)
            self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode residual stream activations to sparse codes.

        Args:
            x: shape (..., d_model)

        Returns:
            z: shape (..., n_features), ReLU-sparse
        """
        x_c = x - self.b_pre                           # centre
        z = F.relu(x_c @ self.W_enc + self.b_enc)      # (..., n_features)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct residual stream from sparse codes.

        Args:
            z: shape (..., n_features)

        Returns:
            x̂: shape (..., d_model)
        """
        return z @ self.W_dec + self.b_dec + self.b_pre

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full autoencoder pass.

        Returns:
            (x_hat, z, loss) where loss = mse + l1_coeff * L1(z)
        """
        z = self.encode(x)
        x_hat = self.decode(z)
        mse  = F.mse_loss(x_hat, x, reduction="mean")
        l1   = self.cfg.l1_coeff * z.abs().mean()
        loss = mse + l1
        return x_hat, z, loss

    def top_activating(
        self,
        feature_idx: int,
        activations: torch.Tensor,  # (N, n_features)
        inputs: Optional[List[str]] = None,
        k: int = 10,
    ) -> List[Tuple[float, Optional[str]]]:
        """Return the k highest-activating examples for a given feature.

        Args:
            feature_idx:  which dictionary atom to inspect.
            activations:  precomputed sparse codes for a dataset.
            inputs:       optional list of input strings, same length as N.
            k:            how many top examples to return.

        Returns:
            List of (activation_value, input_string_or_None) tuples.
        """
        vals = activations[:, feature_idx]
        top_idx = torch.topk(vals, k=min(k, len(vals))).indices
        out = []
        for i in top_idx.tolist():
            txt = inputs[i] if inputs is not None else None
            out.append((float(vals[i]), txt))
        return out

    def feature_sparsity(self, activations: torch.Tensor) -> torch.Tensor:
        """Fraction of inputs on which each feature fires (> 0).

        Args:
            activations: (N, n_features) precomputed codes.

        Returns:
            (n_features,) tensor of fractions in [0, 1].
        """
        return (activations > 0).float().mean(dim=0)

    def dead_features(
        self,
        activations: torch.Tensor,
        threshold: float = 1e-4,
    ) -> torch.Tensor:
        """Return indices of features that almost never fire.

        Features that are dead (never activated) contribute nothing to
        reconstruction and waste dictionary capacity. They can be
        reinitialised during training.
        """
        sparsity = self.feature_sparsity(activations)
        return (sparsity < threshold).nonzero(as_tuple=False).squeeze(1)


# ── Trainer ───────────────────────────────────────────────────────────

class SAETrainer:
    """Trains a SparseAutoencoder on collected residual stream activations.

    Usage::

        trainer = SAETrainer(cfg)
        sae = trainer.train(activation_tensor)
        # activation_tensor: (N, d_model) collected by lens.hooks
    """

    def __init__(self, cfg: SAEConfig):
        self.cfg = cfg

    def train(
        self,
        activations: torch.Tensor,      # (N, d_model)
        callback=None,                  # optional fn(epoch, loss) for logging
    ) -> SparseAutoencoder:
        device = torch.device(self.cfg.device)
        sae = SparseAutoencoder(self.cfg).to(device)
        optimizer = torch.optim.Adam(sae.parameters(), lr=self.cfg.lr)

        dataset = TensorDataset(activations.to(device))
        loader  = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            drop_last=True,
        )

        for epoch in range(self.cfg.n_epochs):
            total_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                _, _, loss = sae(batch)
                loss.backward()
                # Clip gradients to avoid exploding in early training
                nn.utils.clip_grad_norm_(sae.parameters(), max_norm=1.0)
                optimizer.step()
                # Re-normalise decoder columns after each gradient step
                sae._normalize_decoder_()
                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            if callback:
                callback(epoch, avg_loss)
            else:
                print(f"  epoch {epoch+1}/{self.cfg.n_epochs}  loss={avg_loss:.4f}")

        return sae
