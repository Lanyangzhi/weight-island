"""PrecisionIsland: 4-bit NF4 frozen backbone + single- or multi-layer bf16 editable islands.

Algorithm-agnostic substrate for consumer 8 GiB GPUs (e.g., 4B models):
1. Read one or more target layers' ``mlp.down_proj.weight`` (and optional vocab rows) into
   CPU memory via ``safetensors_io`` **before** initializing ``bitsandbytes`` 4-bit
   quantization. (Reading large shards after bnb initialization can trigger native crashes
   on Windows.)
2. Load the backbone in 4-bit NF4 (double quant, ``bf16`` compute) with ``lm_head`` kept
   unquantized (``llm_int8_skip_modules=["lm_head"]``).
3. Replace ``layers[L].mlp.down_proj`` for each island layer ``L`` with a native ``bf16``
   ``nn.Linear`` initialized from the pre-read exact weights, and keep immutable CPU
   snapshots for zero-drift rollback and base-reset editing.

Supports both single-island editors (AnchorWeld, ROME, GlobalPriorShift) and multi-island
batch editors (e.g., 5-layer MEMIT at ~235 MB extra VRAM on 4B models).
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import safetensors_io


def get_backbone_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve the transformer decoder layer list across common CausalLM / VLM wrappers."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return lm.layers
        if hasattr(inner, "layers"):
            return inner.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"Cannot locate decoder layers on model of type {type(model).__name__}"
    )


def read_down_proj_weight(model_dir: str | Path, layer_idx: int) -> torch.Tensor:
    """Extract ``layers.{layer_idx}.mlp.down_proj.weight`` into CPU memory via pure-byte I/O."""
    shard, key = safetensors_io.resolve_shard_and_key(
        model_dir,
        (
            f"model.layers.{layer_idx}.mlp.down_proj.weight",
            f"layers.{layer_idx}.mlp.down_proj.weight",
        ),
    )
    return safetensors_io.read_tensor(shard, key).clone()


def read_vocab_rows(
    model_dir: str | Path,
    tokenizer,
    tokens: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Read selected ``lm_head`` (or tied ``embed_tokens``) rows before 4-bit quantization."""
    shard, key = safetensors_io.resolve_shard_and_key(
        model_dir,
        ("lm_head.weight", "embed_tokens.weight"),
    )
    token_ids: list[int] = []
    for tok_str in tokens:
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Token string {tok_str!r} encoded to empty token list")
        token_ids.append(ids[0])
    rows = safetensors_io.read_rows(shard, key, token_ids).float()
    return {tok_str: rows[i].clone() for i, tok_str in enumerate(tokens)}


def make_bf16_linear(weight: torch.Tensor, device: str = "cuda") -> nn.Linear:
    """Build a bias-free ``bf16`` linear layer from a 2D weight matrix ``[out, in]``."""
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(weight.to(dtype=torch.bfloat16))
    return lin.to(device)


def _normalize_layer_indices(layer_idx: int | None, layer_indices: int | Sequence[int] | None) -> tuple[int, ...]:
    if layer_indices is not None:
        if isinstance(layer_indices, int):
            return (int(layer_indices),)
        out = tuple(dict.fromkeys(int(i) for i in layer_indices))
        if not out:
            raise ValueError("layer_indices must not be empty")
        return out
    return (14 if layer_idx is None else int(layer_idx),)


class PrecisionIsland:
    """Container holding a frozen CausalLM backbone and one or more editable ``bf16`` islands."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        model_dir: Path | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        island_layers: Sequence[int] = (14,),
        quantized: bool = True,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.device = device
        self.dtype = dtype
        self.quantized = quantized
        self.layers = get_backbone_layers(model)
        self.num_layers = len(self.layers)
        self.island_layers = tuple(i for i in island_layers if 0 <= i < self.num_layers)
        if not self.island_layers:
            self.island_layers = (min(14, self.num_layers - 2),)
        self.default_layer = self.island_layers[0]
        self.snapshots: dict[int, torch.Tensor] = {}

        for p in self.model.parameters():
            p.requires_grad_(False)

        for idx in self.island_layers:
            self.snapshot_layer(idx)

    @property
    def hidden_dim(self) -> int:
        return int(self.layers[self.default_layer].mlp.down_proj.out_features)

    @property
    def intermediate_dim(self) -> int:
        return int(self.layers[self.default_layer].mlp.down_proj.in_features)

    def target_module(self, layer_idx: int | None = None) -> nn.Linear:
        idx = self.default_layer if layer_idx is None else layer_idx
        return self.layers[idx].mlp.down_proj

    def snapshot_layer(self, layer_idx: int) -> torch.Tensor:
        """Capture an immutable CPU ``float32`` snapshot of ``layers[layer_idx].mlp.down_proj``."""
        w = self.layers[layer_idx].mlp.down_proj.weight.detach().float().cpu().clone()
        self.snapshots[layer_idx] = w
        return w

    def reset_layer(self, layer_idx: int | None = None) -> None:
        """Restore one editable island layer exactly to its unmodified base snapshot."""
        idx = self.default_layer if layer_idx is None else layer_idx
        if idx not in self.snapshots:
            raise KeyError(f"No base snapshot recorded for layer {idx}")
        mod = self.layers[idx].mlp.down_proj
        with torch.no_grad():
            mod.weight.copy_(self.snapshots[idx].to(device=mod.weight.device, dtype=mod.weight.dtype))

    def reset_all_islands(self) -> None:
        """Restore all mounted island layers cleanly to their base snapshots."""
        for idx in self.snapshots:
            self.reset_layer(idx)

    def apply_delta(self, delta_w: torch.Tensor, layer_idx: int | None = None, reset_first: bool = True) -> float:
        """Apply a weight delta ``[out, in]`` to the editable island and return relative L2 norm (%)."""
        idx = self.default_layer if layer_idx is None else layer_idx
        if reset_first:
            self.reset_layer(idx)
        mod = self.layers[idx].mlp.down_proj
        base = self.snapshots[idx].float()
        with torch.no_grad():
            mod.weight.copy_(
                (mod.weight.float() + delta_w.to(device=mod.weight.device, dtype=torch.float32)).to(mod.weight.dtype)
            )
        cur = mod.weight.detach().float().cpu()
        return round(float((cur - base).norm() / base.norm().clamp_min(1e-8) * 100.0), 3)

    def current_delta(self, layer_idx: int | None = None) -> torch.Tensor:
        """Return ``W_current - W_base`` on CPU in ``bfloat16``."""
        idx = self.default_layer if layer_idx is None else layer_idx
        mod = self.layers[idx].mlp.down_proj
        return (mod.weight.detach().float().cpu() - self.snapshots[idx].float()).to(torch.bfloat16)

    def base_weight_hash(self, layer_idx: int | None = None) -> str:
        """Return a deterministic SHA-256 digest of the unmodified base snapshot for ``layer_idx``."""
        idx = self.default_layer if layer_idx is None else layer_idx
        if idx not in self.snapshots:
            raise KeyError(f"No base snapshot recorded for layer {idx}")
        return safetensors_io.tensor_sha256(self.snapshots[idx].to(self.dtype))

    def save_patch(
        self,
        path: str | Path,
        layer_indices: Sequence[int] | None = None,
        metadata: dict | None = None,
    ) -> Path:
        """Persist edited island weights losslessly as a safe ``.safetensors`` file (zero pickle).

        Stores the exact edited ``bf16`` island weight matrices (guaranteeing bit-for-bit
        ``0.0`` restoration with no double-rounding) together with per-layer base-weight
        SHA-256 digests and optional model identifier metadata to reject mismatched models.
        """
        import json

        out_path = Path(path)
        targets = tuple(self.island_layers if layer_indices is None else layer_indices)
        tensors: dict[str, torch.Tensor] = {}
        base_hashes: dict[str, str] = {}
        for idx in targets:
            mod = self.layers[idx].mlp.down_proj
            tensors[f"layer.{idx}.weight"] = mod.weight.detach().cpu().to(self.dtype)
            base_hashes[str(idx)] = self.base_weight_hash(idx)

        meta_str: dict[str, str] = {
            "format": "weight_island_patch_v2",
            "model_name": self.model_dir.name if self.model_dir is not None else "",
            "island_layers": json.dumps(list(targets)),
            "base_hashes": json.dumps(base_hashes, sort_keys=True),
            "user_metadata": json.dumps(dict(metadata) if metadata else {}, ensure_ascii=False),
        }
        return safetensors_io.write_safetensors(out_path, tensors, metadata=meta_str)

    def load_patch(self, path: str | Path, verify_base: bool = True) -> dict:
        """Load a ``.safetensors`` island patch and restore exact edited ``bf16`` weights (zero pickle).

        Raises:
            KeyError: If the patch targets a layer not currently mounted as a ``bf16`` island.
            ValueError: If ``verify_base=True`` and any layer's unmodified base weight hash
                does not match the model the patch was created for.
        """
        import json

        tensors, meta = safetensors_io.read_all_tensors(path)
        if meta.get("format") != "weight_island_patch_v2":
            raise ValueError(f"Unsupported patch format: {meta.get('format')!r}")

        base_hashes: dict[str, str] = json.loads(meta.get("base_hashes", "{}"))
        applied: dict[int, float] = {}
        for key, edited_w in tensors.items():
            if not (key.startswith("layer.") and key.endswith(".weight")):
                continue
            idx = int(key.split(".")[1])
            if idx not in self.snapshots:
                raise KeyError(
                    f"Patch targets layer {idx}, which is not mounted as a bf16 island "
                    f"(mounted: {sorted(self.snapshots.keys())})."
                )
            if verify_base and str(idx) in base_hashes:
                actual_hash = self.base_weight_hash(idx)
                if actual_hash != base_hashes[str(idx)]:
                    raise ValueError(
                        f"Base weight hash mismatch for layer {idx}: patch expects "
                        f"{base_hashes[str(idx)][:12]} (model={meta.get('model_name', '')!r}), "
                        f"current model has {actual_hash[:12]}."
                    )
            mod = self.layers[idx].mlp.down_proj
            with torch.no_grad():
                mod.weight.copy_(edited_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
            base = self.snapshots[idx].float()
            cur = mod.weight.detach().float().cpu()
            applied[idx] = round(float((cur - base).norm() / base.norm().clamp_min(1e-8) * 100.0), 3)

        return {
            "applied_rel_norm_pct": applied,
            "model_name": meta.get("model_name", ""),
            "metadata": json.loads(meta.get("user_metadata", "{}")),
        }

    @torch.inference_mode()
    def perplexity(self, sentences: Sequence[str]) -> float:
        """Compute token-weighted perplexity across a list of evaluation sentences."""
        total_nll = 0.0
        total_tokens = 0
        for sent in sentences:
            ids = self.tok(sent, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            if ids.shape[1] < 2:
                continue
            logits = self.model(input_ids=ids, use_cache=False).logits[0, :-1].float().cpu()
            total_nll += float(F.cross_entropy(logits, ids[0, 1:].cpu(), reduction="sum"))
            total_tokens += int(ids.shape[1] - 1)
        if total_tokens == 0:
            return float("nan")
        return round(float(torch.exp(torch.tensor(total_nll / total_tokens))), 3)

    @torch.inference_mode()
    def score_continuation(self, prompt: str, continuation: str, prepend_space: bool = True) -> float:
        """Compute average log-probability of ``continuation`` given ``prompt``."""
        p_ids = self.tok.encode(prompt, add_special_tokens=False)
        c_text = (" " + continuation) if (prepend_space and not continuation.startswith(" ")) else continuation
        c_ids = self.tok.encode(c_text, add_special_tokens=False)
        ids = torch.tensor([p_ids + c_ids], device=self.device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        score = sum(float(log_probs[len(p_ids) - 1 + i, tid]) for i, tid in enumerate(c_ids))
        return score / max(1, len(c_ids))

    def choose_binary(self, prompt: str, options: tuple[str, str], prepend_space: bool = True) -> dict:
        """Score two candidate continuations and return choice, log-prob margin, and raw scores."""
        s0 = round(self.score_continuation(prompt, options[0], prepend_space=prepend_space), 4)
        s1 = round(self.score_continuation(prompt, options[1], prepend_space=prepend_space), 4)
        return {
            "choice": options[0] if s0 >= s1 else options[1],
            "margin": round(s0 - s1, 3),
            "scores": [s0, s1],
        }

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        layer_idx: int | None = None,
        layer_indices: int | Sequence[int] | None = None,
        quant_4bit: bool = True,
        device: str = "cuda",
        skip_modules: Sequence[str] = ("lm_head",),
        drop_vision_tower: bool = False,
        offline: bool = True,
        verbose: bool = True,
    ) -> "PrecisionIsland":
        """Load a Hugging Face model with one or more editable ``bf16`` islands.

        Args:
            model_dir: Local Hugging Face checkpoint directory.
            layer_idx: Single editable layer index (kept for backward compatibility; default 14).
            layer_indices: Optional list/tuple of multiple island layer indices (e.g. ``(11, 12, 13, 14, 15)``
                for multi-layer MEMIT). Overrides ``layer_idx`` if provided.
            quant_4bit: If True, load backbone in 4-bit NF4 and graft the ``bf16`` island(s).
                If False, load the full backbone in ``bf16`` (for >=24 GiB VRAM or small models).
            device: Target device (default ``"cuda"``; works for ROCm via PyTorch CUDA API).
            skip_modules: Modules excluded from 4-bit quantization (keep ``"lm_head"`` skipped).
            drop_vision_tower: Remove multimodal vision modules if present to save VRAM.
            offline: Set ``HF_HUB_OFFLINE=1`` and pass ``use_kernels=False`` when supported.
        """
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import transformers
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        targets = _normalize_layer_indices(layer_idx, layer_indices)
        t0 = time.time()

        # Critical ordering: read all raw bf16 island tensors BEFORE initializing bitsandbytes.
        island_weights: dict[int, torch.Tensor] = (
            {idx: read_down_proj_weight(model_dir, idx) for idx in targets} if quant_4bit else {}
        )
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

        load_kwargs: dict = dict(
            dtype=torch.bfloat16,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        if quant_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=list(skip_modules),
            )

        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                use_kernels=False,
                **load_kwargs,
            ).eval()
        except TypeError:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                **load_kwargs,
            ).eval()

        if drop_vision_tower:
            for attr in ("visual", "vision_tower", "multi_modal_projector"):
                if hasattr(model, attr):
                    delattr(model, attr)
            if hasattr(model, "model") and hasattr(model.model, "visual"):
                delattr(model.model, "visual")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        layers = get_backbone_layers(model)
        if quant_4bit:
            for idx, w in island_weights.items():
                layers[idx].mlp.down_proj = make_bf16_linear(w, device=device)

        instance = cls(
            model=model,
            tokenizer=tokenizer,
            model_dir=model_dir,
            device=device,
            dtype=torch.bfloat16,
            island_layers=targets,
            quantized=quant_4bit,
        )

        if verbose:
            layer_str = ",".join(f"L{i}" for i in targets)
            mode = f"4-bit NF4 + [{layer_str}] bf16 island" if quant_4bit else f"bf16 full (islands [{layer_str}])"
            mem_info = ""
            if torch.cuda.is_available() and device.startswith("cuda"):
                free, total = torch.cuda.mem_get_info()
                mem_info = f" | free {free / 2**30:.2f}/{total / 2**30:.2f} GiB"
            print(
                f"[PrecisionIsland] {mode} | layers={instance.num_layers} | "
                f"{time.time() - t0:.1f}s{mem_info}",
                flush=True,
            )
        return instance
