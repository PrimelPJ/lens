"""
examples/patch.py
~~~~~~~~~~~~~~~~~

Causal tracing demo: determine which layers are responsible for a
specific output token.

We construct a clean prompt and a corrupted prompt (one character
changed), run the activation patcher, and visualise which layers
causally carry the clean information.

Usage:
    python examples/patch.py --checkpoint out/shakespeare.pt
"""

import argparse
import torch
import matplotlib.pyplot as plt
from lens.model.gpt import GPT, GPTConfig
from lens.interp.analysis import ActivationPatcher
from lens.viz.plots import plot_patching_effects


def load_checkpoint(path: str):
    ckpt  = torch.load(path, map_location="cpu")
    cfg   = ckpt["cfg"]
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    vocab  = ckpt["vocab"]
    encode = lambda s: [vocab["stoi"][c] for c in s if c in vocab["stoi"]]
    decode = lambda ids: "".join(vocab["itos"].get(i, "?") for i in ids)
    return model, encode, decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="out/shakespeare.pt")
    args = parser.parse_args()

    model, encode, decode = load_checkpoint(args.checkpoint)

    # Pick a clean prompt and a corrupted version where one token is changed.
    clean_str    = "To be or not to be, that is the"
    corrupted_str = "To be or not to be, that is xxx"

    clean_ids    = encode(clean_str)
    corrupted_ids = encode(corrupted_str)

    # Pad or trim to same length
    min_len = min(len(clean_ids), len(corrupted_ids))
    clean_ids    = clean_ids[:min_len]
    corrupted_ids = corrupted_ids[:min_len]

    clean_tokens    = torch.tensor([clean_ids],    dtype=torch.long)
    corrupted_tokens = torch.tensor([corrupted_ids], dtype=torch.long)

    # The answer token is the space after "the" in Shakespeare's text
    # (first character of the word that follows)
    with torch.no_grad():
        logits, _ = model(clean_tokens)
    answer_id = int(logits[0, -1].argmax().item())
    answer_str = decode([answer_id])

    print(f"Clean prompt:     {repr(clean_str)}")
    print(f"Corrupted prompt: {repr(corrupted_str)}")
    print(f"Tracking answer token: {repr(answer_str)} (id={answer_id})\n")

    patcher = ActivationPatcher(model)
    results = patcher.run(
        clean_tokens=clean_tokens,
        corrupted_tokens=corrupted_tokens,
        answer_token_id=answer_id,
        answer_position=-1,
    )

    print(f"{'Layer':<8}  {'Effect':>8}  {'Clean p':>9}  {'Corr p':>9}  {'Patched p':>10}")
    print("-" * 50)
    for r in results:
        print(f"  {r.layer:<6}  {r.normalized_effect:>8.3f}  "
              f"{r.clean_prob:>9.4f}  {r.corrupted_prob:>9.4f}  {r.patched_prob:>10.4f}")

    fig = plot_patching_effects(results)
    out = "out/patching.png"
    import os; os.makedirs("out", exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nPlot saved to {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
