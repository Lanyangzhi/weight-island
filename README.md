# WeightIsland

**Lightweight single-layer native weight editing on consumer 8 GiB GPUs.**

[中文文档 (README_CN.md)](README_CN.md) · [Benchmarks](docs/BENCHMARKS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

---

## Why WeightIsland?

Standard model-editing frameworks (e.g., ROME / MEMIT in full `bf16`) either require high-VRAM datacenter GPUs or force an *"edit in fp16 -> re-quantize to 4-bit"* pipeline where small parameter updates get rounded away by NF4 quantization bins.

**WeightIsland** takes a practical engineering shortcut:

1. **Frozen 4-bit NF4 Backbone + Single `bf16` Island (`PrecisionIsland`)**: Load a 4B LLM in 4-bit NF4 (~3.7 GiB peak VRAM on an 8 GiB consumer GPU), while keeping **one** target MLP projection (`layers[14].mlp.down_proj`, ~47 MB) mounted in native `bf16`. No post-edit re-quantization required.
2. **Multi-Template Ridge Keys + Half-Backward Value Optimization (`AnchorWeld`)**: Extract entity-specific keys without gradients, then optimize a tiny low-rank value matrix `V` via autograd starting from the island layer (layers `0..13` stay frozen and compute zero gradients). Supports **arbitrary short natural-language sentences**, not just single-token class labels.
3. **Drift-Free Base-Reset Window (`ResetWindow`)**: Re-solves active slots cleanly from an immutable `W_base` snapshot to support clean reversals, updates, and evictions without sequential weight drift.
4. **Activation-Gated Recall Bridge (`GateBridge`)**: Calibrates a threshold on `max(a @ K)` to separate memorized entities (including same-suffix names like Chinese `王妈 / 李妈 / 刘妈`) from unseen controls (`陈妈`) before decoding.
5. **Zero-Backprop Rank-1 Prior Shift (`GlobalPriorShift`)**: Shifts category-wide default attitude/reputation priors in one rank-1 outer product under a strict perplexity guard, composable underneath specific entity overrides.
6. **Pure-Byte Safetensors Reader (`safetensors_io`)**: Reads exact tensors and vocabulary rows directly from `.safetensors` shards without triggering Windows `safetensors>=0.8` >4 GiB access violations or `bitsandbytes` load-order crashes.

---

## Honest Hardware & Capability Boundaries

WeightIsland is **not** an infinite-memory database and **not** a closed-form zero-backward editor for arbitrary sentences. Please check these measured limits before adopting:

| Model | Precision Mode | Tested GPU | Peak VRAM | Editing Status | Typical Weld Time |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.5-0.8B / 2B** | Full `bf16` | RTX 3070 **8 GiB** | < 5 GiB | Supported | 7 – 15 s |
| **Qwen3.5-4B** | **4-bit NF4 + L14 `bf16` island** | RTX 3070 **8 GiB** | **3.68 GiB** (binary) / **6.07 GiB** (8-sent tail-cache) | **Supported** | **32 – 38 s** (5.68× faster in v0.2) |
| **Qwen3.5-9B** | 4-bit NF4 + L14 `bf16` island | RTX 3070 **8 GiB** | OOM (CPU offload reclaims only 0.11 GiB) | Not supported on 8 GiB | Needs >= 16 GiB |
| **Qwen3.5-9B** | Full `bf16` | AMD **48 GiB** (ROCm) | ~22 GiB | **Supported** | 57 – 84 s (K=2..12) |
| **Qwen3.5-27B** | Full `bf16` + offload | AMD **48 GiB** (ROCm) | OOM | Not supported | Needs >= 80 GiB |

- **v0.2 Prefix-Cached Tail-Only Acceleration (`5.68×` speedup, `0.000e+00` diff)**:
  - Key capture aborts forward execution immediately after `layer_idx` (`24.2 s -> 11.3 s`, **2.14×**).
  - Value optimization caches frozen layers `0..layer_idx-1` once (`0.4 s`) and replays only `layers[layer_idx:] -> norm -> lm_head` during Adam (`192.3 s -> 26.4 s`, **7.28×**), cutting peak sentence-weld VRAM by **1.94 GiB** (`8008 -> 6073 MiB`) with **bit-for-bit identical** logits, gradients, `ΔW`, PPL, and decoded sentences.
- **Empirical capacity rule of thumb & ceiling**: Following standard linear associative-memory SNR scaling (a practical rule of thumb with an empirically fitted constant `α`, not a new theoretical theorem), single-layer recall across `2B` and `9B` fits:
  $$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}} \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$
  - **Measured**: `2B` (`inter=6144`, `α≈0.116` -> predicted `~21`, measured `16/16` at 100%, `31/32` at 97%); `9B` (`inter=12288`, `α≈0.167` -> predicted `~86`, measured `62/64` at 97%, `73/96` at 76%).
  - **Formula extrapolation (untested upper estimates)**: `4B` (`inter=9216`) maps to ~`45–65` single-layer slots; `27B/32B`-class dense models (`inter≈17k–25k`) extrapolate to ~`120–180` single-layer slots (and ~`2–3×` with explicit key orthogonalization, bounded by the effective activation subspace `d90–d99`). Single-layer editing tops out in the **tens to low hundreds**, not millions — use RAG for bulk knowledge and WeightIsland for prompt-free active working memory.
- **Why single-layer instead of editing every MLP layer?**
  - We benchmarked naive sequential 4-layer sharding (`L6, L10, L14, L18`, 16 items/layer = 64 total on `2B`) and got **48/64 (75%)** vs **45/64 (70%)** in a single layer — independent writes across layers interfere along the shared residual stream rather than multiplying capacity by layer count.
  - **Joint multi-layer optimization** (optimizing all layers' values together under one loss) has **not** yet been benchmarked here and remains open future work. Note also that on 8 GiB consumer GPUs, unquantizing every MLP `down_proj` to `bf16` and backpropagating all the way to Layer 0 would defeat the 4-bit VRAM savings of a single-layer island.
- **Backward requirement**: Because arbitrary multi-token sentence optimization passes gradients through the **tail layers** (`layer_idx..end`), activation VRAM scales with tail depth and `--micro` batch size.

---

## Installation

```bash
git clone https://github.com/Lanyangzhi/weight-island.git
cd weight-island
pip install -e ".[quant]"
```

> **Offline / Restricted Proxy Tip**: `PrecisionIsland.from_pretrained(..., offline=True)` automatically sets `HF_HUB_OFFLINE=1` and passes `use_kernels=False` for `transformers>=5.x` compatibility. See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for Windows-specific notes.

---

## Quick Start

### 1. Minimal Fact Editing (Python / CLI)

```bash
python examples/quickstart_fact_edit.py --model-dir /path/to/Qwen3.5-4B
```

### 2. Companion RPG NPC Demo (Chinese Natural-Language Sentences)

Run the 4-stage blind evaluation suite (8 sentences + same-suffix `王妈/李妈/刘妈` vs held-out `陈妈` + world reversal + PPL):

```bash
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --eval
```

Launch interactive terminal chat with live `/remember <entity> <sentence>` editing:

```bash
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --chat
```

### 3. Rank-1 Global Prior Shift Demo (Zero Backprop Prior + Entity Overrides)

```bash
python examples/global_prior_shift_demo.py --model-dir /path/to/Qwen3.5-4B
```

### 4. Reproducing Capacity & Subspace Benchmarks

```bash
python benchmarks/hw_check.py
python -m benchmarks.capacity_sweep --model-dir /path/to/Qwen3.5-2B-Base --ks 8,16,32,64 --bf16
python -m benchmarks.subspace_rank --model-dir /path/to/Qwen3.5-2B-Base --bf16
```

---

## Architecture Overview

```text
src/weight_island/
├── safetensors_io.py   # Pure-byte shard header, tensor, and row reader (>4 GiB Windows safe)
├── island.py           # PrecisionIsland: 4-bit NF4 base + bf16 MLP down_proj island + W_base snapshot
├── anchor_weld.py      # AnchorWeld: early-stop ridge keys + prefix-cached tail-only V solver
├── reset_window.py     # ResetWindow: bounded priority/LRU slot cache for drift-free re-solves
├── gate_bridge.py      # GateBridge: activation-calibrated gate separating known vs unseen entities
└── prior_shift.py      # GlobalPriorShift: zero-backprop rank-1 category prior shift with PPL guard
```

---

## Highlights from Measured Benchmarks

Full tables, capacity-law derivations, and negative results are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md):

- **Natural-language Chinese RPG NPC (4B, 4-bit + L14 island, RTX 3070 8 GiB)**:
  - **38.1 s** total weld time at `target_loss=0.08` (**5.68×** faster than full-forward `216.5 s`; **32.3 s** at `target_loss=0.35`), peak VRAM **6073 MiB** (`-1935 MiB`).
  - **8/8** memorized entities triggered (5/8 verbatim, 3/8 semantic paraphrase at `0.08`; 4/8 verbatim + 4/8 paraphrase at `0.35`).
  - **0/4** false triggers on held-out controls — unseen same-suffix `陈妈` scored `0.491` vs auto-calibrated gate `0.775` (37% below threshold), while `王妈 / 李妈 / 刘妈` all scored `0.923 – 1.016`.
- **Single-layer capacity scaling**:
  - `2B`: `16/16` (100%) -> `31/32` (97%) -> `45/64` (70%).
  - `9B`: `31/32` (97%) -> `62/64` (97%, PPL `-0.91%`) -> `73/96` (76%).
- **Rank-1 `GlobalPriorShift` (4B, 4-bit + L14 island)**:
  - Shifted unseen category probes from `0/8` to `6/8` positive with pure rank-1 update and PPL within `±1.5%`, zero prompt tokens.

---

## Main Contributors

This project is an **Auto Research** project. The main contributors are:

- **Gemini 4 Argon & Neon** — architecture design, algorithm audit, tail-cache refactoring, and documentation
- **GPT 6.2 Astra (family)** — ridge-key / value-space weight-editing methodology and scaling probes
- **DeepSeek v4.1 Flash** — local GPU engineering, Windows/ROCm debugging, and full benchmark execution

---

## License

MIT License. See [LICENSE](LICENSE).
