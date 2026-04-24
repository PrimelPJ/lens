"""
examples/logit_lens.py
~~~~~~~~~~~~~~~~~~~~~~

Visualise how the model's top prediction evolves layer-by-layer.

Usage:
    python examples/logit_lens.py --checkpoint out/shakespeare.pt \
                                  --prompt "To be or not"
"""

import argparse
import torch
from lens.model.gpt import GPT, GPTConfig
from lens.interp.analysis import LogitLens
from lens.viz.plots import plot_logit_lens
import matplotlib.pyplot as plt


def load_checkpoint(path: str):
    ckpt = torch.load(path, map_location="cpu")
    cfg  = ckpt["cfg"]
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    vocab = ckpt["vocab"]
    encode = lambda s: [vocab["stoi"][c] for c in s if c in vocab["stoi"]]
    decode = lambda ids: "".join(vocab["itos"].get(i, "?") for i in ids)
    return model, encode, decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="out/shakespeare.pt")
    parser.add_argument("--prompt", default="To be or not to be")
    args = parser.parse_args()

    model, encode, decode = load_checkpoint(args.checkpoint)

    tokens = torch.tensor([encode(args.prompt)], dtype=torch.long)
    token_strings = [decode([t]) for t in tokens[0].tolist()]

    lens = LogitLens(model)
    result = lens.run(tokens, top_k=5)

    print(f"\nLogit lens on prompt: {repr(args.prompt)}")
    print(f"Last token: {repr(token_strings[-1])}\n")
    print(f"{'Layer':<8}  {'Rank 1':<20}  {'Rank 2':<20}  {'Rank 3':<20}")
    print("-" * 70)
    for layer in sorted(result.layer_topk.keys()):
        topk  = result.layer_topk[layer]
        probs = topk.values[0, -1].tolist()
        ids   = topk.indices[0, -1].tolist()
        row = [f"{repr(decode([i]))}: {p:.4f}" for i, p in zip(ids[:3], probs[:3])]
        print(f"  {layer:<6}  {'  '.join(row)}")

    fig = plot_logit_lens(result, decode_fn=decode, position=-1, top_k=3)
    out = "out/logit_lens.png"
    fig.savefig(out, dpi=150)
    print(f"\nPlot saved to {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
