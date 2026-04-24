"""tests/test_lens.py — core correctness tests for Lens."""

import pytest
import torch

from lens.model.gpt import GPT, GPTConfig
from lens.hooks.registry import HookRegistry
from lens.interp.analysis import LogitLens, ActivationPatcher
from lens.sae.autoencoder import SparseAutoencoder, SAEConfig


# ── fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def tiny_cfg():
    return GPTConfig(
        vocab_size=64,
        context_len=16,
        d_model=64,
        n_heads=4,
        n_layers=3,
        dropout=0.0,
        bias=True,
    )


@pytest.fixture
def tiny_model(tiny_cfg):
    model = GPT(tiny_cfg)
    model.eval()
    return model


@pytest.fixture
def tokens(tiny_cfg):
    return torch.randint(0, tiny_cfg.vocab_size, (1, 8))


# ── model ─────────────────────────────────────────────────────────────

class TestGPT:
    def test_forward_shape(self, tiny_model, tiny_cfg, tokens):
        logits, loss = tiny_model(tokens)
        assert logits.shape == (1, 8, tiny_cfg.vocab_size)
        assert loss is None

    def test_forward_with_targets(self, tiny_model, tiny_cfg, tokens):
        logits, loss = tiny_model(tokens, targets=tokens)
        assert loss is not None
        assert loss.item() > 0

    def test_generate(self, tiny_model, tiny_cfg, tokens):
        out = tiny_model.generate(tokens, max_new_tokens=4, top_k=5)
        assert out.shape == (1, 12)

    def test_weight_tying(self, tiny_model):
        assert tiny_model.tok_emb.weight is tiny_model.unembed.weight

    def test_residual_stream_populated(self, tiny_model, tiny_cfg, tokens):
        tiny_model(tokens)
        for i in range(tiny_cfg.n_layers):
            rs = tiny_model.residual_stream(i)
            assert rs is not None
            assert rs.shape == (1, 8, tiny_cfg.d_model)


# ── hooks ─────────────────────────────────────────────────────────────

class TestHookRegistry:
    def test_capture_returns_tensor(self, tiny_model, tiny_cfg, tokens):
        registry = HookRegistry(tiny_model)
        with registry.capture("blocks.0") as store:
            tiny_model(tokens)
        assert "blocks.0" in store
        assert store["blocks.0"].shape == (1, 8, tiny_cfg.d_model)

    def test_capture_all_layers(self, tiny_model, tiny_cfg, tokens):
        registry = HookRegistry(tiny_model)
        with registry.capture_residuals(tiny_cfg.n_layers) as residuals:
            tiny_model(tokens)
        for i in range(tiny_cfg.n_layers):
            assert residuals[i] is not None

    def test_patch_changes_output(self, tiny_model, tiny_cfg, tokens):
        registry = HookRegistry(tiny_model)
        with registry.capture("blocks.1") as store:
            logits_orig, _ = tiny_model(tokens)
        saved = store["blocks.1"]
        # Replace block 1 output with zeros — output should change
        zeros = torch.zeros_like(saved)
        with registry.patch({"blocks.1": zeros}):
            logits_patched, _ = tiny_model(tokens)
        assert not torch.allclose(logits_orig, logits_patched)

    def test_hooks_removed_after_context(self, tiny_model, tiny_cfg, tokens):
        registry = HookRegistry(tiny_model)
        with registry.capture("blocks.0"):
            pass
        assert "blocks.0" not in registry._handles


# ── logit lens ────────────────────────────────────────────────────────

class TestLogitLens:
    def test_run_returns_all_layers(self, tiny_model, tiny_cfg, tokens):
        lens = LogitLens(tiny_model)
        result = lens.run(tokens, top_k=3)
        assert len(result.layer_probs) == tiny_cfg.n_layers
        assert len(result.layer_topk) == tiny_cfg.n_layers

    def test_probs_sum_to_one(self, tiny_model, tiny_cfg, tokens):
        lens = LogitLens(tiny_model)
        result = lens.run(tokens, top_k=5)
        for layer, probs in result.layer_probs.items():
            sums = probs.sum(dim=-1)
            assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4), \
                f"Layer {layer} probs don't sum to 1"


# ── activation patcher ────────────────────────────────────────────────

class TestActivationPatcher:
    def test_returns_one_result_per_layer(self, tiny_model, tiny_cfg, tokens):
        corrupted = torch.randint(0, tiny_cfg.vocab_size, tokens.shape)
        patcher = ActivationPatcher(tiny_model)
        answer_id = 0
        results = patcher.run(tokens, corrupted, answer_id)
        assert len(results) == tiny_cfg.n_layers

    def test_clean_equals_corrupted_when_same_input(self, tiny_model, tiny_cfg, tokens):
        patcher = ActivationPatcher(tiny_model)
        with torch.no_grad():
            logits, _ = tiny_model(tokens)
        answer_id = int(logits[0, -1].argmax().item())
        results = patcher.run(tokens, tokens, answer_id)
        for r in results:
            assert abs(r.clean_prob - r.corrupted_prob) < 1e-5


# ── sparse autoencoder ────────────────────────────────────────────────

class TestSAE:
    def test_reconstruction_shape(self, tiny_cfg):
        cfg = SAEConfig(d_model=tiny_cfg.d_model, n_features=128, l1_coeff=1e-3)
        sae = SparseAutoencoder(cfg)
        x = torch.randn(32, tiny_cfg.d_model)
        x_hat, z, loss = sae(x)
        assert x_hat.shape == x.shape
        assert z.shape == (32, 128)
        assert loss.item() > 0

    def test_decoder_columns_unit_normed(self, tiny_cfg):
        cfg = SAEConfig(d_model=tiny_cfg.d_model, n_features=128)
        sae = SparseAutoencoder(cfg)
        norms = sae.W_dec.norm(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_sparse_codes_nonneg(self, tiny_cfg):
        cfg = SAEConfig(d_model=tiny_cfg.d_model, n_features=128)
        sae = SparseAutoencoder(cfg)
        x = torch.randn(16, tiny_cfg.d_model)
        _, z, _ = sae(x)
        assert (z >= 0).all()

    def test_feature_sparsity_range(self, tiny_cfg):
        cfg = SAEConfig(d_model=tiny_cfg.d_model, n_features=64)
        sae = SparseAutoencoder(cfg)
        acts = torch.rand(100, 64).abs()  # fake sparse codes
        sp = sae.feature_sparsity(acts)
        assert ((sp >= 0) & (sp <= 1)).all()
