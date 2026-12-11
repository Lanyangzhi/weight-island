"""WeightIsland — mixed-precision 4-bit + bf16 island weight-editing toolkit for consumer GPUs."""
from __future__ import annotations

import importlib

__version__ = "0.3.2"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "safetensors_io": (".safetensors_io", None),
    "PrecisionIsland": (".island", "PrecisionIsland"),
    "get_backbone_layers": (".island", "get_backbone_layers"),
    "make_bf16_linear": (".island", "make_bf16_linear"),
    "read_down_proj_weight": (".island", "read_down_proj_weight"),
    "read_vocab_rows": (".island", "read_vocab_rows"),
    "TailCacheRunner": (".tail_cache", "TailCacheRunner"),
    "TailChunk": (".tail_cache", "TailChunk"),
    "AnchorWeld": (".anchor_weld", "AnchorWeld"),
    "WeldResult": (".anchor_weld", "WeldResult"),
    "find_entity_token_pos": (".anchor_weld", "find_entity_token_pos"),
    "pack_sentence_batch": (".anchor_weld", "pack_sentence_batch"),
    "IslandROME": (".rome_memit", "IslandROME"),
    "IslandMEMIT": (".rome_memit", "IslandMEMIT"),
    "EditSpec": (".rome_memit", "EditSpec"),
    "CovarianceStats": (".rome_memit", "CovarianceStats"),
    "estimate_covariance": (".rome_memit", "estimate_covariance"),
    "evaluate_edit_spec": (".rome_memit", "evaluate_edit_spec"),
    "ResetWindow": (".reset_window", "ResetWindow"),
    "MemorySlot": (".reset_window", "MemorySlot"),
    "GateBridge": (".gate_bridge", "GateBridge"),
    "detect_entities": (".gate_bridge", "detect_entities"),
    "GlobalPriorShift": (".prior_shift", "GlobalPriorShift"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name, __name__)
    return mod if attr_name is None else getattr(mod, attr_name)
