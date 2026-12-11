"""Pure-byte safetensors tensor and row reader.

Bypasses ``safetensors.safe_open().get_tensor()`` storage materialization to avoid
native access violations observed on Windows with ``safetensors>=0.8`` on shards
larger than 4 GiB, and allows extracting individual weight matrices or vocabulary
rows before loading a 4-bit quantized model via ``bitsandbytes``.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

_DTYPE_MAP: dict[str, tuple[type, torch.dtype]] = {
    "F64": (np.float64, torch.float64),
    "F32": (np.float32, torch.float32),
    "F16": (np.float16, torch.float16),
    "BF16": (np.uint16, torch.bfloat16),
    "I64": (np.int64, torch.int64),
    "I32": (np.int32, torch.int32),
    "I16": (np.int16, torch.int16),
    "I8": (np.int8, torch.int8),
    "U8": (np.uint8, torch.uint8),
    "BOOL": (np.bool_, torch.bool),
}


def dtype_itemsize(dtype_name: str) -> int:
    """Return byte size of a single element for a safetensors dtype tag."""
    if dtype_name not in _DTYPE_MAP:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_name}")
    return int(np.dtype(_DTYPE_MAP[dtype_name][0]).itemsize)


def read_header(path: str | Path) -> tuple[dict, int]:
    """Read and parse the JSON header of a ``.safetensors`` file.

    Returns:
        ``(header_dict, data_start_offset)`` where ``data_start_offset`` is the
        byte offset from the start of the file where raw tensor payloads begin.
    """
    with open(path, "rb") as fh:
        n_bytes = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n_bytes).decode("utf-8"))
    return header, 8 + n_bytes


def tensor_keys(path: str | Path) -> list[str]:
    """List all tensor names stored inside a ``.safetensors`` shard."""
    header, _ = read_header(path)
    return [k for k in header if k != "__metadata__"]


def read_tensor(path: str | Path, key: str) -> torch.Tensor:
    """Load a single tensor from a ``.safetensors`` file directly into CPU memory."""
    path = Path(path)
    header, base = read_header(path)
    if key not in header:
        raise KeyError(f"Tensor '{key}' not found in {path.name}")
    entry = header[key]
    start, end = entry["data_offsets"]
    expected = end - start
    with open(path, "rb") as fh:
        fh.seek(base + start)
        raw = fh.read(expected)
    if len(raw) != expected:
        raise IOError(f"Short read for '{key}' in {path.name}: got {len(raw)} bytes, expected {expected}")

    np_dt, torch_dt = _DTYPE_MAP[entry["dtype"]]
    arr = np.frombuffer(raw, dtype=np_dt).reshape(entry["shape"])
    tensor = torch.from_numpy(arr.copy())
    if tensor.dtype != torch_dt:
        tensor = tensor.view(torch_dt) if torch_dt == torch.bfloat16 else tensor.to(torch_dt)
    return tensor


def read_rows(path: str | Path, key: str, rows: Sequence[int]) -> torch.Tensor:
    """Read only selected leading-dimension rows of a 2D+ tensor without loading the full matrix."""
    path = Path(path)
    header, base = read_header(path)
    if key not in header:
        raise KeyError(f"Tensor '{key}' not found in {path.name}")
    entry = header[key]
    shape = entry["shape"]
    start, _end = entry["data_offsets"]
    np_dt, torch_dt = _DTYPE_MAP[entry["dtype"]]
    row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    row_bytes = row_elems * dtype_itemsize(entry["dtype"])

    out: list[torch.Tensor] = []
    with open(path, "rb") as fh:
        for row_idx in rows:
            if row_idx < 0 or row_idx >= shape[0]:
                raise IndexError(f"Row index {row_idx} out of bounds for shape {shape}")
            fh.seek(base + start + int(row_idx) * row_bytes)
            raw = fh.read(row_bytes)
            if len(raw) != row_bytes:
                raise IOError(f"Short row read at index {row_idx} in {path.name}")
            arr = np.frombuffer(raw, dtype=np_dt).reshape(shape[1:])
            t = torch.from_numpy(arr.copy())
            if t.dtype != torch_dt:
                t = t.view(torch_dt) if torch_dt == torch.bfloat16 else t.to(torch_dt)
            out.append(t)
    return torch.stack(out, dim=0)


def resolve_shard_and_key(
    model_dir: str | Path,
    suffix_candidates: Iterable[str],
) -> tuple[Path, str]:
    """Locate the shard path and exact tensor key matching any suffix in a HF checkpoint directory.

    Supports both sharded checkpoints (``model.safetensors.index.json``) and
    single-file checkpoints (``model.safetensors``).
    """
    model_dir = Path(model_dir)
    suffixes = tuple(suffix_candidates)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for suffix in suffixes:
            for key, shard_name in weight_map.items():
                if key == suffix or key.endswith(suffix):
                    return model_dir / shard_name, key
        raise KeyError(f"None of {suffixes} found in {index_path}")

    single_file = model_dir / "model.safetensors"
    if single_file.exists():
        keys = tensor_keys(single_file)
        for suffix in suffixes:
            for key in keys:
                if key == suffix or key.endswith(suffix):
                    return single_file, key
        raise KeyError(f"None of {suffixes} found in {single_file}")

    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found in {model_dir}"
    )
