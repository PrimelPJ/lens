"""
lens.viz
~~~~~~~~

Matplotlib helpers for visualising attention patterns, logit lens
results, and activation patching effects.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch

from lens.interp.analysis import LogitLensResult, PatchResult


def plot_attention(
    attn_weights: torch.Tensor,     # (H, T, T)  or (T, T)
    tokens: List[str],
    layer: int = 0,
    head: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
) -> plt.Figure:
    """Render an attention weight matrix as a heatmap.

    Args:
        attn_weights: attention probabilities. If (H, T, T) and head is
                      None, averages over heads.
        tokens:       list of token strings for axis labels.
        layer:        layer number (used in default title).
        head:         if given, plot only this head.
        ax:           existing axes to draw into.
        title:        custom title.

    Returns:
        matplotlib Figure.
    """
    w = attn_weights.cpu().float()
    if w.dim() == 3:
        if head is not None:
            w = w[head]
        else:
            w = w.mean(dim=0)

    T = w.shape[0]
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, T * 0.5), max(4, T * 0.5)))
    else:
        fig = ax.figure

    im = ax.imshow(w.numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(T))
    ax.set_yticks(range(T))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tokens, fontsize=8)
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    head_str = f" head {head}" if head is not None else " (avg)"
    ax.set_title(title or f"Layer {layer}{head_str} attention")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_logit_lens(
    result: LogitLensResult,
    decode_fn: Callable[[int], str],
    position: int = -1,
    top_k: int = 1,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Show how the top predicted token changes across layers.

    Draws a table: rows = layers, columns = top-k predictions with their
    probability.

    Args:
        result:    output of LogitLens.run().
        decode_fn: maps token id → readable string.
        position:  sequence position to visualise (-1 = last token).
        top_k:     number of predictions per layer to display.
        ax:        existing axes.

    Returns:
        matplotlib Figure.
    """
    layers = sorted(result.layer_topk.keys())
    n_layers = len(layers)

    fig, ax = plt.subplots(figsize=(max(6, top_k * 2.5), max(4, n_layers * 0.5)))
    ax.axis("off")

    col_labels = [f"Rank {r+1}" for r in range(top_k)]
    row_labels = [f"Layer {l}" for l in layers]

    table_data = []
    cell_colours = []
    cmap = plt.cm.YlGn

    for layer in layers:
        topk = result.layer_topk[layer]
        probs_row = topk.values[0, position].tolist()   # (k,)
        ids_row   = topk.indices[0, position].tolist()
        row_text = []
        row_colours = []
        for r in range(top_k):
            if r < len(probs_row):
                tok  = decode_fn(ids_row[r])
                prob = probs_row[r]
                row_text.append(f"{repr(tok)}\n{prob:.3f}")
                row_colours.append(cmap(prob))
            else:
                row_text.append("")
                row_colours.append((1, 1, 1, 1))
        table_data.append(row_text)
        cell_colours.append(row_colours)

    tbl = ax.table(
        cellText=table_data,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellColours=cell_colours,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.6)
    ax.set_title(f"Logit lens — position {position}", pad=20, fontsize=11)
    fig.tight_layout()
    return fig


def plot_patching_effects(
    results: List[PatchResult],
    ax: Optional[plt.Axes] = None,
    title: str = "Activation patching: normalized causal effect by layer",
) -> plt.Figure:
    """Bar chart of normalized_effect across layers.

    Higher bars = patching that layer restores more of the clean behaviour
    → that layer is causally important.
    """
    layers  = [r.layer for r in results]
    effects = [r.normalized_effect for r in results]

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, len(layers) * 0.6), 4))
    else:
        fig = ax.figure

    colours = ["#e63946" if e > 0.5 else "#457b9d" for e in effects]
    ax.bar(layers, effects, color=colours, edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, label="0.5 threshold")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Normalized effect")
    ax.set_title(title)
    ax.set_xticks(layers)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_feature_activations(
    feature_activations: torch.Tensor,   # (N, n_features)
    feature_idx: int,
    top_tokens: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Histogram of activation values for a single SAE feature.

    Most activations should be 0 (the L1 penalty enforces sparsity). The
    non-zero tail is where the feature fires.
    """
    vals = feature_activations[:, feature_idx].cpu().numpy()
    nonzero = vals[vals > 0]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3))
    else:
        fig = ax.figure

    ax.hist(vals, bins=60, color="#e9c46a", edgecolor="none", log=True)
    ax.set_xlabel("Activation value")
    ax.set_ylabel("Count (log scale)")
    ax.set_title(
        f"Feature {feature_idx} — "
        f"{100 * len(nonzero)/len(vals):.1f}% of inputs fire"
    )
    if top_tokens:
        subtitle = "Top tokens: " + ", ".join(repr(t) for t in top_tokens[:5])
        ax.text(0.98, 0.95, subtitle, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#333")
    fig.tight_layout()
    return fig
