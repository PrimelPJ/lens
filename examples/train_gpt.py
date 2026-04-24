"""
examples/train_gpt.py
~~~~~~~~~~~~~~~~~~~~~

Train a tiny GPT on the Tiny Shakespeare dataset.

After training, the checkpoint at out/shakespeare.pt can be used by the
other example scripts.

Usage:
    python examples/train_gpt.py [--iters 5000] [--out out/shakespeare.pt]
"""

import argparse
import os
import urllib.request

import torch

from lens.model.gpt import GPT, GPTConfig


def get_shakespeare(path: str = "data/shakespeare.txt") -> str:
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"Downloading Tiny Shakespeare to {path}...")
        urllib.request.urlretrieve(url, path)
    with open(path) as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=5000)
    parser.add_argument("--out", default="out/shakespeare.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # Use a character-level tokenizer (no external deps needed)
    text = get_shakespeare()
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: "".join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    cfg = GPTConfig(
        vocab_size=vocab_size,
        context_len=256,
        d_model=256,
        n_heads=4,
        n_layers=4,
        dropout=0.1,
    )
    model = GPT(cfg).to(args.device)
    print(f"Model: {model.num_parameters:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - cfg.context_len, (32,))
        x = torch.stack([d[i:i+cfg.context_len] for i in ix]).to(args.device)
        y = torch.stack([d[i+1:i+cfg.context_len+1] for i in ix]).to(args.device)
        return x, y

    model.train()
    for step in range(args.iters):
        x, y = get_batch("train")
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 500 == 0:
            model.eval()
            with torch.no_grad():
                xv, yv = get_batch("val")
                _, val_loss = model(xv, yv)
            print(f"step {step:5d}  train={loss.item():.4f}  val={val_loss.item():.4f}")
            model.train()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "cfg": cfg,
        "vocab": {"stoi": stoi, "itos": itos},
    }, args.out)
    print(f"\nCheckpoint saved to {args.out}")

    # Quick generation sample
    model.eval()
    prompt = encode("To be or not to be")
    idx = torch.tensor([prompt], dtype=torch.long, device=args.device)
    out = model.generate(idx, max_new_tokens=100, temperature=0.8, top_k=20)
    print("\n--- Sample generation ---")
    print(decode(out[0].tolist()))


if __name__ == "__main__":
    main()
