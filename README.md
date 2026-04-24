# Lens

> A mechanistic interpretability toolkit for transformer language models. Includes a from-scratch GPT implementation, sparse autoencoders (SAE) for superposition decomposition, activation patching for causal tracing, and the logit lens for layer-by-layer prediction analysis.

Lens is a research toolkit for understanding *what* a transformer is doing and *where* it does it. It is built on top of PyTorch and is designed to be read as much as it is designed to be run — every component has detailed comments explaining the mathematics.

## What is mechanistic interpretability?

Transformers are trained to predict tokens, but the internal representations they build to do that are largely opaque. Mechanistic interpretability is the project of reverse-engineering those representations into human-understandable algorithms. Lens provides four tools toward that goal:

1. **GPT from scratch** — a clean, annotated transformer implementation so you know exactly what you are probing.
2. **Activation hooks** — a lightweight hook system for capturing any intermediate tensor.
3. **Logit lens** — project each layer's residual stream directly through the unembedding matrix. Watch how the model's "guess" evolves from noise to confident prediction.
4. **Activation patching** — surgically swap one run's activations into another. If swapping the activations at layer L, position P changes the output, that (L, P) site is causally responsible for the behaviour difference.
5. **Sparse autoencoders (SAE)** — train a sparse dictionary on a layer's residual stream to find the monosemantic features hidden in the polysemantic neurons.

## Architecture overview

```mermaid
flowchart TD
    subgraph Model["GPT (lens/model)"]
        E[Token + position embeddings]
        B1[TransformerBlock 0\nAttention + MLP + LayerNorm]
        B2[TransformerBlock 1]
        BN[TransformerBlock N-1]
        LN[Final LayerNorm]
        UE[Unembed → logits]
        E --> B1 --> B2 --> BN --> LN --> UE
    end

    subgraph Hooks["Hook system (lens/hooks)"]
        HR[HookRegistry]
        FW[forward hook\ncaptures residual stream]
        BW[backward hook\ncaptures gradients]
        HR --> FW
        HR --> BW
    end

    subgraph Interp["Interpretation (lens/interp)"]
        LL[LogitLens\nresidual → unembedding]
        AP[ActivationPatcher\npatch run A → run B]
    end

    subgraph SAE["Sparse AE (lens/sae)"]
        ENC[Encoder\nReLU sparse code]
        DEC[Decoder\nlinear reconstruction]
        LOSS[L1 + MSE loss]
        ENC --> DEC --> LOSS
    end

    Model -->|activations| Hooks
    Hooks -->|tensors| Interp
    Hooks -->|training data| SAE
```

## Logit lens: watching the answer form

```mermaid
sequenceDiagram
    participant Input as Input tokens
    participant L0 as Layer 0 residual
    participant L1 as Layer 1 residual
    participant L2 as Layer 2 residual
    participant LN as Final LayerNorm
    participant Out as Prediction

    Input->>L0: embed + pos encode
    Note over L0: top token: "the" (rank 823)
    L0->>L1: attn + MLP
    Note over L1: top token: "cat" (rank 41)
    L1->>L2: attn + MLP
    Note over L2: top token: "Paris" (rank 3)
    L2->>LN: ...
    LN->>Out: top token: "Paris" (rank 1) ✓
```

At each layer, we decode the residual stream through the final LayerNorm and unembedding matrix. This reveals which layers are responsible for inserting specific information into the prediction.

## Activation patching: causal tracing

```mermaid
flowchart LR
    subgraph RunA["Run A (clean)"]
        A_L0[Layer 0]
        A_L1[Layer 1]
        A_L2[Layer 2]
        A_Out[Output A]
        A_L0 --> A_L1 --> A_L2 --> A_Out
    end

    subgraph RunB["Run B (corrupted)"]
        B_L0[Layer 0]
        B_L1[Layer 1 ← patched from A]
        B_L2[Layer 2]
        B_Out[Output B']
        B_L0 --> B_L1 --> B_L2 --> B_Out
    end

    A_L1 -. "patch A's activations\ninto B's forward pass" .-> B_L1

    style B_L1 fill:#f9c74f,stroke:#f3722c
```

If patching layer L's activations from the clean run into the corrupted run restores the correct output, that layer is causally responsible for the behaviour.

## Sparse autoencoder: decomposing superposition

```mermaid
flowchart LR
    R["Residual stream\nd=512"] --> ENC

    subgraph SAE["Sparse Autoencoder"]
        ENC["Encoder\nW_e ∈ ℝ^{d×n_feat}\nReLU activation"]
        C["Sparse code\nn_feat=4096\nmost=0"]
        DEC["Decoder\nW_d ∈ ℝ^{n_feat×d}\nnormalized columns"]
        ENC --> C --> DEC
    end

    DEC --> R_hat["Reconstruction\n+ L1 sparsity penalty"]
```

Neurons in transformers are **polysemantic** — one neuron fires for many unrelated concepts. An SAE learns an overcomplete dictionary where each basis direction corresponds to one concept, recovering the monosemantic features that are packed together via superposition.

## Project layout

```
lens/
├── lens/
│   ├── model/          # GPT: config, embedding, attention, MLP, block, model
│   ├── hooks/          # activation capture and replacement system
│   ├── interp/         # logit lens + activation patching
│   ├── sae/            # sparse autoencoder + training loop
│   └── viz/            # matplotlib helpers for attention and logit lens
├── examples/
│   ├── train_gpt.py    # train a tiny GPT on Shakespeare
│   ├── logit_lens.py   # visualise layer-by-layer predictions
│   ├── patch.py        # causal tracing demo
│   └── sae_train.py    # train and inspect an SAE
├── tests/
├── docs/
├── pyproject.toml
└── README.md
```

## Quickstart

```bash
pip install -e ".[dev]"

# Train a tiny GPT on Shakespeare (~2 min on CPU)
python examples/train_gpt.py

# Run the logit lens on the trained model
python examples/logit_lens.py --checkpoint out/shakespeare.pt --prompt "To be or not"

# Causal tracing
python examples/patch.py --checkpoint out/shakespeare.pt

# Train an SAE on layer 3's residual stream
python examples/sae_train.py --checkpoint out/shakespeare.pt --layer 3
```

## Key results you can reproduce

| Experiment | What you see |
|---|---|
| Logit lens on "The Eiffel Tower is in" | Early layers produce random tokens; the correct token "Paris" climbs into the top-1 position by the final 2 layers |
| Activation patching on subject vs. relation | Patching early-layer subject representations (e.g. "Eiffel Tower") shifts the prediction; patching relation positions has less effect at early layers |
| SAE features | Neurons that fire on multiple contexts decompose into dictionary atoms, each interpretable as a single concept |

## Dependencies

- Python 3.10+
- PyTorch 2.x
- numpy, matplotlib, tiktoken

## License

MIT
