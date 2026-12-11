#!/usr/bin/env python3
"""GPU / VRAM / bf16 throughput preflight checker (supports CUDA and ROCm)."""
from __future__ import annotations

import time
import torch


def main() -> None:
    print(
        f"PyTorch {torch.__version__} | CUDA build: {torch.version.cuda} | "
        f"HIP build: {getattr(torch.version, 'hip', None)}"
    )
    if not torch.cuda.is_available():
        raise SystemExit("No GPU detected by torch.cuda.is_available().")

    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / 2**30
    print(f"GPU: {props.name} | VRAM: {gb:.1f} GiB | SMs/CUs: {props.multi_processor_count}")

    if gb >= 30:
        print("Tier: >=30 GiB -> fits 9B full bf16 editing directly.")
    elif gb >= 16:
        print("Tier: 16-24 GiB -> fits 4B full bf16 or 9B 4-bit + island.")
    elif gb >= 7.5:
        print("Tier: 8 GiB consumer GPU -> fits 0.8B/2B bf16 and 4B 4-bit + bf16 island (~3.7 GiB peak).")
    else:
        print("Tier: <8 GiB -> recommended for 0.8B/2B models.")

    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        _ = x @ x
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 20
    print(f"bf16 2048^3 GEMM: {dt * 1000:.2f} ms ({2 * 2048**3 / dt / 1e12:.1f} TFLOPS)")


if __name__ == "__main__":
    main()
