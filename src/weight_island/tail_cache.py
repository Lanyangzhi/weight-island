"""TailCacheRunner: model-agnostic prefix-cached tail-only forward/backward engine.

When optimizing low-rank or delta updates attached at ``layer_idx`` with all backbone
parameters frozen, layers ``0..layer_idx-1`` produce the exact same hidden states on
every optimizer step.

``TailCacheRunner`` runs Hugging Face's native ``model(...)`` **once** per micro-batch
under ``torch.no_grad()`` using ``register_forward_pre_hook(..., with_kwargs=True)`` to
capture:
  1. The exact input tensor entering ``layers[layer_idx]``;
  2. The exact per-layer keyword arguments (e.g., hybrid linear/full attention masks on
     Qwen3.5, rotary ``position_embeddings``, ``position_ids``, etc.).

During the optimization loop, only ``layers[layer_idx:] -> final_norm -> lm_head`` runs
with ``0.000e+00`` numerical diff. Measured speedup depends on workload regime:
~1.2x–1.25x on short 6-prompt ROME loops that already fit in VRAM, and up to ~5.7x on
24-sequence full-sentence welding where eliminating prefix activations avoids Windows
WDDM VRAM spillover.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch

from .island import PrecisionIsland


class _StopForward(Exception):
    """Internal control-flow signal to abort forward passes right after a target layer."""


def _detach_value(val):
    """Recursively detach tensors in captured layer kwargs without duplicating shared buffers."""
    if isinstance(val, torch.Tensor):
        return val.detach()
    if isinstance(val, tuple):
        return tuple(_detach_value(v) for v in val)
    if isinstance(val, list):
        return [_detach_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _detach_value(v) for k, v in val.items()}
    return val


def resolve_tail_heads(model):
    """Locate ``(final_norm, lm_head)`` across standard HF CausalLM / VLM wrappers."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        body = lm if (lm is not None and hasattr(lm, "norm")) else inner
    else:
        body = model
    final_norm = getattr(body, "norm", None) or getattr(body, "final_layernorm", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if final_norm is None or lm_head is None:
        return None, None
    return final_norm, lm_head


@dataclass
class TailChunk:
    """Cached prefix output and exact per-layer kwargs for one micro-batch."""

    hidden_in: torch.Tensor
    layer_kwargs: list[dict]


class TailCacheRunner:
    """Reusable prefix-cached tail runner shared by AnchorWeld, IslandROME, and IslandMEMIT."""

    def __init__(
        self,
        island: PrecisionIsland,
        layer_idx: int,
        chunks: list[TailChunk],
        final_norm,
        lm_head,
    ) -> None:
        self.island = island
        self.layer_idx = layer_idx
        self.chunks = chunks
        self.final_norm = final_norm
        self.lm_head = lm_head

    @classmethod
    def build(
        cls,
        island: PrecisionIsland,
        layer_idx: int,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        micro_batch: int = 2,
    ) -> "TailCacheRunner | None":
        """Build cached prefix chunks for ``(input_ids, attention_mask)`` starting at ``layer_idx``."""
        final_norm, lm_head = resolve_tail_heads(island.model)
        if final_norm is None or lm_head is None:
            warnings.warn(
                "TailCacheRunner could not locate final_norm / lm_head; falling back to full-forward.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

        tail_layers = island.layers[layer_idx:]
        n_total = len(input_ids)
        mb = max(1, micro_batch)
        chunks: list[TailChunk] = []

        for s0 in range(0, n_total, mb):
            sl = slice(s0, min(s0 + mb, n_total))
            pos_ids = (attention_mask[sl].cumsum(-1) - 1).clamp_min(0)
            captured_in: list[torch.Tensor] = []
            captured_kw: list[dict | None] = [None] * len(tail_layers)
            hooks = []

            def make_pre_hook(rel_idx: int):
                def _pre(_mod, args, kwargs):
                    if rel_idx == 0:
                        h_tensor = args[0] if args else kwargs["hidden_states"]
                        captured_in.append(h_tensor.detach())
                    kw_clean = {}
                    for k, v in kwargs.items():
                        if k == "hidden_states":
                            continue
                        if k == "past_key_values":
                            kw_clean[k] = None
                        elif k == "use_cache":
                            kw_clean[k] = False
                        else:
                            kw_clean[k] = _detach_value(v)
                    captured_kw[rel_idx] = kw_clean

                return _pre

            try:
                for rel_idx, layer in enumerate(tail_layers):
                    hooks.append(layer.register_forward_pre_hook(make_pre_hook(rel_idx), with_kwargs=True))
                with torch.no_grad():
                    island.model(
                        input_ids=input_ids[sl],
                        attention_mask=attention_mask[sl],
                        position_ids=pos_ids,
                        logits_to_keep=1,
                        use_cache=False,
                    )
            except Exception as exc:
                warnings.warn(
                    f"TailCacheRunner.build failed ({type(exc).__name__}: {exc}); falling back to full-forward.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
            finally:
                for h in hooks:
                    h.remove()

            if not captured_in or any(k is None for k in captured_kw):
                warnings.warn(
                    "TailCacheRunner.build did not capture all tail layer inputs/kwargs; falling back to full-forward.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
            chunks.append(TailChunk(hidden_in=captured_in[0], layer_kwargs=captured_kw))  # type: ignore[arg-type]

        return cls(
            island=island,
            layer_idx=layer_idx,
            chunks=chunks,
            final_norm=final_norm,
            lm_head=lm_head,
        )

    def forward_logits(self, chunk_idx: int, keep: int = 0) -> torch.Tensor:
        """Run ``layers[layer_idx:] -> final_norm -> lm_head`` for micro-batch ``chunk_idx``."""
        chunk = self.chunks[chunk_idx]
        h = chunk.hidden_in
        for layer, kw in zip(self.island.layers[self.layer_idx :], chunk.layer_kwargs):
            out = layer(h, **kw)
            h = out[0] if isinstance(out, tuple) else out
        h = self.final_norm(h)
        h_slice = h[:, -keep:, :] if keep > 0 else h
        return self.lm_head(h_slice).float()
