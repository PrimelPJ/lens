"""
lens.hooks
~~~~~~~~~~

A lightweight PyTorch hook system designed for mechanistic interpretability.

The key abstractions are:

HookPoint
    A named location in the computation graph. Call ``register()`` to
    attach a function that fires every time the tensor passes through.

HookRegistry
    Manages all hook points on a model. Provides context managers for
    capturing activations and for patching (replacing) activations.

Usage example::

    registry = HookRegistry(model)

    # Capture residual stream at layer 2
    with registry.capture("blocks.2.residual_out") as store:
        model(tokens)
    residual = store["blocks.2.residual_out"]  # tensor

    # Patch layer 1's residual with a stored value
    with registry.patch({"blocks.1.residual_out": saved_tensor}):
        logits, _ = model(corrupted_tokens)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Generator, List, Optional

import torch
import torch.nn as nn


# ── HookPoint ────────────────────────────────────────────────────────

class HookPoint(nn.Module):
    """A thin nn.Module wrapper that acts as a named hook site.

    Insert one into your model wherever you want to intercept tensors::

        self.hook_resid = HookPoint()
        # ...
        x = self.hook_resid(x)

    Hooks registered here receive (tensor, hook_name) → tensor.
    """

    def __init__(self):
        super().__init__()
        self._hooks: List[Callable[[torch.Tensor, str], torch.Tensor]] = []
        self.name: str = ""

    def add_hook(self, fn: Callable[[torch.Tensor, str], torch.Tensor]) -> None:
        self._hooks.append(fn)

    def remove_all(self) -> None:
        self._hooks.clear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for hook in self._hooks:
            x = hook(x, self.name)
        return x


# ── HookRegistry ─────────────────────────────────────────────────────

class HookRegistry:
    """Manages activation capture and patching across a whole model.

    All hooks are temporary — they are installed for the duration of a
    context manager and removed cleanly on exit, even if an exception
    occurs.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        # Map dotted attribute path → list of PyTorch hook handles
        self._handles: Dict[str, List[torch.utils.hooks.RemovableHook]] = {}

    # ── low-level PyTorch hook attachment ────────────────────────────

    def _add_forward_hook(
        self,
        module_path: str,
        fn: Callable,
    ):
        module = self._get_module(module_path)
        handle = module.register_forward_hook(fn)
        self._handles.setdefault(module_path, []).append(handle)

    def _remove_hooks(self, module_path: str) -> None:
        for h in self._handles.pop(module_path, []):
            h.remove()

    def _remove_all_hooks(self) -> None:
        for path in list(self._handles.keys()):
            self._remove_hooks(path)

    def _get_module(self, path: str) -> nn.Module:
        parts = path.split(".")
        m = self.model
        for p in parts:
            if p.isdigit():
                m = m[int(p)]   # type: ignore[index]
            else:
                m = getattr(m, p)
        return m

    # ── capture context manager ──────────────────────────────────────

    @contextmanager
    def capture(
        self,
        *module_paths: str,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """Capture the output of one or more modules during a forward pass.

        Usage::

            with registry.capture("blocks.0", "blocks.1") as store:
                model(tokens)
            layer0_out = store["blocks.0"]

        The stored tensors are detached from the computation graph.
        """
        store: Dict[str, torch.Tensor] = {}

        def make_hook(path: str):
            def hook(module, input, output):
                # output may be a tensor or a tuple; we want the primary tensor
                t = output[0] if isinstance(output, tuple) else output
                store[path] = t.detach().clone()
            return hook

        try:
            for path in module_paths:
                self._add_forward_hook(path, make_hook(path))
            yield store
        finally:
            for path in module_paths:
                self._remove_hooks(path)

    # ── patch context manager ────────────────────────────────────────

    @contextmanager
    def patch(
        self,
        replacements: Dict[str, torch.Tensor],
    ) -> Generator[None, None, None]:
        """Replace the output of modules with provided tensors.

        This is the core of activation patching / causal tracing.

        Usage::

            with registry.patch({"blocks.2": clean_residual}):
                patched_logits, _ = model(corrupted_tokens)
        """

        def make_patch_hook(tensor: torch.Tensor):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    return (tensor,) + output[1:]
                return tensor
            return hook

        try:
            for path, tensor in replacements.items():
                self._add_forward_hook(path, make_patch_hook(tensor))
            yield
        finally:
            for path in replacements:
                self._remove_hooks(path)

    # ── convenience: capture residual stream ─────────────────────────

    @contextmanager
    def capture_residuals(
        self,
        n_layers: int,
    ) -> Generator[Dict[int, torch.Tensor], None, None]:
        """Capture the residual stream output of every TransformerBlock.

        Returns a dict mapping layer index → tensor of shape (B, T, d_model).
        """
        paths = [f"blocks.{i}" for i in range(n_layers)]
        with self.capture(*paths) as store:
            yield {i: store.get(f"blocks.{i}") for i in range(n_layers)}
