"""PrecisionIsland: 4-bit NF4 frozen backbone + single-layer bf16 editable weight island.

Loading strategy for consumer 8 GiB GPUs (e.g. 4B models):
1. Read target layer's ``mlp.down_proj.weight`` (and optional vocab rows) into CPU memory
   via ``safetensors_io`` **before** initializing ``bitsandbytes`` 4-bit quantization.
   (Reading large shards after bnb initialization can trigger native crashes on Windows.)
2. Load the backbone in 4-bit NF4 (double quant, ``bf16`` compute) with ``lm_head`` kept
   unquantized (``llm_int8_skip_modules=["lm_head"]``).
3. Replace ``layers[layer_idx].mlp.down_proj`` with a standard ``bf16`` ``nn.Linear``
   initialized from the pre-read exact weights and keep an immutable CPU snapshot for
   drift-free base-reset edits.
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
        self.default_layer = min(island_layers[0], self.num_layers - 2) if island_layers else min(14, self.num_layers - 2)
        self.snapshots: dict[int, torch.Tensor] = {}

        for p in self.model.parameters():
            p.requires_grad_(False)

        for idx in island_layers:
            if 0 <= idx < self.num_layers:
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
        """Restore the editable layer exactly to its unmodified base snapshot (zero drift)."""
        idx = self.default_layer if layer_idx is None else layer_idx
        if idx not in self.snapshots:
            raise KeyError(f"No base snapshot recorded for layer {idx}")
        mod = self.layers[idx].mlp.down_proj
        with torch.no_grad():
            mod.weight.copy_(self.snapshots[idx].to(device=mod.weight.device, dtype=mod.weight.dtype))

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
        layer_idx: int = 14,
        quant_4bit: bool = True,
        device: str = "cuda",
        skip_modules: Sequence[str] = ("lm_head",),
        drop_vision_tower: bool = False,
        offline: bool = True,
        verbose: bool = True,
    ) -> "PrecisionIsland":
        """Load a Hugging Face model with an editable ``bf16`` island at ``layer_idx``.

        Args:
            model_dir: Local Hugging Face checkpoint directory.
            layer_idx: Decoder layer whose ``mlp.down_proj`` is mounted in editable ``bf16``.
            quant_4bit: If True, load backbone in 4-bit NF4 and graft the ``bf16`` island.
                If False, load the full backbone in ``bf16`` (for >=24 GiB VRAM).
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
        t0 = time.time()

        # Critical ordering: read raw bf16 island tensor BEFORE initializing bitsandbytes.
        island_weight = read_down_proj_weight(model_dir, layer_idx) if quant_4bit else None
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
        if quant_4bit and island_weight is not None:
            layers[layer_idx].mlp.down_proj = make_bf16_linear(island_weight, device=device)

        instance = cls(
            model=model,
            tokenizer=tokenizer,
            model_dir=model_dir,
            device=device,
            dtype=torch.bfloat16,
            island_layers=(layer_idx,),
            quantized=quant_4bit,
        )

        if verbose:
            mode = f"4-bit NF4 + L{layer_idx} bf16 island" if quant_4bit else f"bf16 full (island L{layer_idx})"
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
