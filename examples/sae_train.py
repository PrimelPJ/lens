"""
examples/sae_train.py
~~~~~~~~~~~~~~~~~~~~~

Collect residual stream activations from a trained GPT and train a
Sparse Autoencoder on them to find monosemantic features.

Usage:
    python examples/sae_train.py --checkpoint out/shakespeare.pt \
                                 --layer 3 --n-features 2048
"""

import argparse
import os
import torch
import matplotlib.pyplot as plt

from lens.model.gpt import GPT
from lens.hooks.registry import HookRegistry
from lens.sae.autoencoder import SparseAutoencoder, SAEConfig, SAETrainer
from lens.viz.plots import plot_feature_activations


def load_checkpoint(path: str):
    ckpt  = torch.load(path, map_location="cpu")
    cfg   = ckpt["cfg"]
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    vocab  = ckpt["vocab"]
    encode = lambda s: [vocab["stoi"][c] for c in s if c in vocab["stoi"]]
    decode = lambda ids: "".join(vocab["itos"].get(i, "?") for i in ids)
    return model, cfg, encode, decode


def collect_activations(
    model,
    layer: int,
    text: str,
    encode,
    context_len: int,
    n_samples: int = 2000,
) -> torch.Tensor:
    """Run the model on sliding windows of text and collect layer activations."""
    ids  = encode(text)
    registry = HookRegistry(model)
    collected = []

    for start in range(0, min(len(ids) - context_len, n_samples * 64), 64):
        chunk = ids[start:start + context_len]
        if len(chunk) < context_len:
            break
        tokens = torch.tensor([chunk], dtype=torch.long)
        with registry.capture(f"blocks.{layer}") as store:
            with torch.no_grad():
                model(tokens)
        res = store.get(f"blocks.{layer}")   # (1, T, d_model)
        if res is not None:
            # flatten (1, T, d_model) → (T, d_model)
            collected.append(res.squeeze(0))
        if len(collected) * context_len >= n_samples:
            break

    return torch.cat(collected, dim=0)[:n_samples]  # (N, d_model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="out/shakespeare.pt")
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--n-features", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=4000)
    args = parser.parse_args()

    model, cfg, encode, decode = load_checkpoint(args.checkpoint)

    # Collect activations
    print(f"Collecting {args.n_samples} activation vectors from layer {args.layer}...")
    import urllib.request
    text_path = "data/shakespeare.txt"
    if not os.path.exists(text_path):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            text_path,
        )
    with open(text_path) as f:
        text = f.read()

    activations = collect_activations(
        model, args.layer, text, encode, cfg.context_len, args.n_samples
    )
    print(f"Collected activations: {activations.shape}")

    # Train SAE
    sae_cfg = SAEConfig(
        d_model=cfg.d_model,
        n_features=args.n_features,
        l1_coeff=1e-3,
        lr=1e-4,
        batch_size=256,
        n_epochs=args.epochs,
    )
    print(f"\nTraining SAE: {cfg.d_model}d → {args.n_features} features")
    trainer = SAETrainer(sae_cfg)
    sae = trainer.train(activations)

    # Analyse features
    with torch.no_grad():
        _, codes, _ = sae(activations)

    sparsity = sae.feature_sparsity(codes)
    dead = sae.dead_features(codes)
    print(f"\nFeature statistics:")
    print(f"  Total features:     {args.n_features}")
    print(f"  Dead features:      {len(dead)} ({100*len(dead)/args.n_features:.1f}%)")
    print(f"  Avg firing rate:    {sparsity.mean().item():.4f}")
    print(f"  L0 (avg nonzero):   {(codes > 0).float().sum(dim=1).mean().item():.1f}")

    # Plot top 3 most-active features
    os.makedirs("out", exist_ok=True)
    top_features = sparsity.topk(3).indices.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feat_idx in zip(axes, top_features):
        top_acts = sae.top_activating(feat_idx, codes)
        top_vals = [str(round(v, 3)) for v, _ in top_acts[:5]]
        plot_feature_activations(codes, feat_idx, top_tokens=top_vals, ax=ax)
    fig.suptitle(f"Top 3 most active SAE features (layer {args.layer})", fontsize=12)
    fig.tight_layout()
    out = f"out/sae_features_layer{args.layer}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nFeature plots saved to {out}")

    # Save SAE
    sae_out = f"out/sae_layer{args.layer}.pt"
    torch.save({"sae_state": sae.state_dict(), "cfg": sae_cfg}, sae_out)
    print(f"SAE checkpoint saved to {sae_out}")


if __name__ == "__main__":
    main()
