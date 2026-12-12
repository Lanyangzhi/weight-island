# WeightIsland

[![CI](https://github.com/Lanyangzhi/weight-island/actions/workflows/ci.yml/badge.svg)](https://github.com/Lanyangzhi/weight-island/actions/workflows/ci.yml)

**Mixed-precision 4-bit backbone + `bf16` island weight-editing toolkit for consumer 8 GiB GPUs.**

[中文文档 (README_CN.md)](README_CN.md) · [Benchmarks](docs/BENCHMARKS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

---

## Why WeightIsland?

Standard locate-and-edit frameworks (ROME / MEMIT / EasyEdit) assume full-precision `bf16` weights on high-VRAM GPUs. Running them directly on 4-bit `bitsandbytes` models fails because packed `uint8` quantized weights cannot be edited in place, while keeping all `down_proj` layers unquantized via `llm_int8_skip_modules=["down_proj"]` skips *every* decoder layer (~1.5 GiB extra VRAM on 4B).

**WeightIsland (v0.3.3)** uses a **mixed-precision substrate** — the frozen backbone stays in 4-bit NF4 while only the **1–5 edited `mlp.down_proj` layers** are mounted in native `bf16` — cleanly decoupled from the editing algorithm on top:

### Layer 1 — Reusable Mixed-Precision Editing Substrate
1. **`PrecisionIsland` (4-Bit NF4 Frozen Backbone + 1–N `bf16` Editable Islands)**: Mounts only the selected `1–5` target `mlp.down_proj` layers (~47 MB each on 4B) in native `bf16`, with immutable CPU `W_base` snapshots for zero-drift rollback and **zero-pickle `.safetensors` `save_patch(path)` / `load_patch(path)`** storing exact edited `bf16` weights (bit-for-bit `0.0` lossless restoration) plus per-layer base-weight SHA-256 verification to reject mismatched models.
2. **`TailCacheRunner` (Model-Agnostic Prefix-Cached Tail Engine)**: Captures frozen layers `0..layer_idx-1` and architecture-specific masks/RoPE once via `register_forward_pre_hook(..., with_kwargs=True)`, then replays only `layers[layer_idx:] -> norm -> lm_head` during value optimization with **0.000e+00 numerical diff** (`cos = 1.000000`). Emits an explicit `RuntimeWarning` if falling back to full-forward.
3. **`safetensors_io` (Pure-Byte Tensor & Row Reader/Writer)**: Reads exact `bf16` tensors and vocabulary rows before `bitsandbytes` initialization (bypassing Windows `safetensors>=0.8` >4 GiB access violations) and writes safe zero-pickle `.safetensors` patches and caches.

### Layer 2 — Pluggable Editors Built on Top
- **`IslandROME` & `IslandMEMIT`**: Classic single-layer ROME and 5-layer batch MEMIT with a **fixed-memory streaming Cholesky covariance solver** (`C += X^T X` in `O(d_inter^2)` CPU RAM — ~0.68 GiB for 4B regardless of 100k+ tokens — with `.safetensors` disk caching), KL essence preservation (`λ_KL = 0.0625`), and `TailCacheRunner`.
- **`AnchorWeld`**: Covariance-free ridge-regression keys + half-backward autoregressive solver for **arbitrary multi-token natural-language sentences** (e.g., Chinese RPG NPC memories), with safe `.safetensors` weld caching.
- **`ResetWindow` & `GateBridge`**: Bounded priority/LRU slot cache for drift-free re-solves + activation-calibrated entity gate separating known entities (including same-suffix names like `王妈 / 李妈 / 刘妈`) from unseen controls (`陈妈`).
- **`GlobalPriorShift`**: Zero-backprop rank-1 category prior shift under a perplexity ceiling, composable underneath specific entity overrides.

---

## Small-Scale ROME & MEMIT Feasibility Check (v0.3, Single RTX 3070 8 GiB)

Controlled **small-scale** comparison on `Qwen3.5-2B` (18 pre-screened CounterFact-style facts, 10-fact batch for 5-layer MEMIT, binary forced-choice scoring) and 8 GiB validation on `Qwen3.5-4B` (where full `bf16` OOMs):

| Model & Precision Arm | Method | Edit Success (ES) | Paraphrase Gen. (PG) | Locality (LS) | PPL Delta | Time | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `2B` Full `bf16` (baseline) | ROME (L12, n=18) | `1.00` | `1.00` | `0.444` | `-0.36%` | `41.4 s` | `4089 MiB` |
| `2B` **4-bit + 1 Island** | **IslandROME (L12, n=18)** | **`1.00`** | **`1.00`** | **`0.500`** | **`-0.68%`** | **`36.6 s`** | **`2265 MiB` (-45%)** |
| `2B` Full `bf16` (baseline) | MEMIT×5 (L8–12, n=10) | `1.00` | `1.00` | `0.900` | `+1.52%` | `32.2 s` | `4081 MiB` |
| `2B` **4-bit + 5 Islands** | **IslandMEMIT (L8–12, n=10)** | **`1.00`** | **`1.00`** | **`0.900`** | **`+0.29%`** | **`34.6 s`** | **`2255 MiB` (-45%)** |
| `4B` Full `bf16` | ROME / MEMIT | *OOM on 8 GiB* | — | — | — | — | > 9.3 GiB |
| `4B` **4-bit + 1 Island** | **IslandROME (L14, n=18)** | **`1.00`** | **`0.917`** | **`0.722`** | **`+0.53%`** | **`61.7 s`** | **`4470 MiB`** |
| `4B` **4-bit + 5 Islands** | **IslandMEMIT (L11–15, n=10)** | **`1.00`** | **`0.900`** | **`0.900`** | **`-0.33%`** | **`55.3 s`** | **`4415 MiB`** |

*Caveats & honest interpretation*:
- This is a **small-sample feasibility check** (`n=18` ROME, `n=10` MEMIT, binary old-vs-new scoring), not a full-scale CounterFact statistical benchmark.
- **Why was 2B single-layer ROME `LS` only `0.44–0.50`?** Tested empirically via `benchmarks/cov_locality_sweep.py` on `Qwen3.5-2B` (4-bit + L10 island, `n=18`, WikiText-2, `2226 MiB` peak VRAM): both corpus size (`T < d_inter=6144`) and tight condition-number capping (`cond <= 100`) were simultaneously binding. Raising `T` alone (`1.5k -> 50k` at `cond=100`) barely moved `LS` (`0.444 -> 0.500`), and relaxing `cond` alone (`100 -> 5000` at `T=1.5k`) stayed at `0.444`; relaxing **both** (`T=50k`, `ridge=0.01`, `cond=5000`, `28.9 s` streaming / `0.7 s` cached) lifted `LS` from **`0.444` → `0.667`** (+22.3 pp, `ES=1.00 / PG=1.00`, PPL `75.86 -> 75.69`). Even so, 2B single-layer ROME still trails 5-layer `IslandMEMIT` (`LS=0.900`), confirming that distributing edits across multiple layers gives stronger locality on small models.
- On `4B`, 5-layer MEMIT runs 10 simultaneous edits in **4.31 GiB** VRAM on an 8 GiB consumer GPU (`ES=1.00 / PG=0.90 / LS=0.90`, PPL `-0.33%`), and edits can be persisted losslessly via `island.save_patch("edit.safetensors")` / `island.load_patch("edit.safetensors")`.

---

## Honest Hardware & Capability Boundaries

| Model | Precision Mode | Tested GPU | Peak VRAM | Editing Status | Typical Edit Time |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.5-0.8B / 2B** | Full `bf16` or 4-bit + Islands | RTX 3070 **8 GiB** | `2.3 – 4.1 GiB` | Supported | `7 – 41 s` |
| **Qwen3.5-4B** | **4-bit NF4 + 1–5 `bf16` Islands** | RTX 3070 **8 GiB** | **`4.4 GiB`** (ROME/MEMIT) / **`6.1 GiB`** (8-sent AnchorWeld) | **Supported** | **`32 – 62 s`** |
| **Qwen3.5-9B** | 4-bit NF4 + Island | RTX 3070 **8 GiB** | OOM (CPU offload reclaims only `0.11 GiB`) | Not supported on 8 GiB | Needs >= 16 GiB |
| **Qwen3.5-9B** | Full `bf16` | AMD **48 GiB** (ROCm) | `~22 GiB` | **Supported** | `57 – 84 s` |
| **Qwen3.5-27B** | Full `bf16` + offload | AMD **48 GiB** (ROCm) | OOM | Not supported | Needs >= 80 GiB |

- **Honest `TailCacheRunner` speedup regimes**:
  - **24-sequence full-sentence welding (`AnchorWeld` on 4B)**: **`5.68×`** total speedup (`216.5 s -> 38.1 s`) and **`-1.94 GiB`** peak VRAM (`8008 -> 6073 MiB`), because caching eliminated Windows WDDM VRAM spillover.
  - **Short 6-prompt ROME optimization (4B / 2B, already fits in VRAM)**: **`1.25×`** (4B, `2.58 s -> 2.07 s`) / **`1.20×`** (2B) with exact `0.000e+00` diff (`cos = 1.000000`), since prefix capture amortizes over fewer short prompts and tail layers are ~half the network.
- **Empirical capacity rule of thumb & ceiling**: Following standard linear associative-memory SNR scaling (a practical rule of thumb with an empirically fitted constant `α`, not a new theoretical theorem), single-layer binary recall across `2B` and `9B` fits:
  $$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}} \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$
  - **Measured**: `2B` (`inter=6144`, `α≈0.116` -> `~21`, measured `16/16` 100%, `31/32` 97%); `9B` (`inter=12288`, `α≈0.167` -> `~86`, measured `62/64` 97%, `73/96` 76%).
  - **Formula extrapolation (untested)**: `4B` (`inter=9216`) ~`45–65` single-layer slots; `27B/32B`-class dense models (`inter≈17k–25k`) ~`120–180` slots (~`2–3×` with explicit key orthogonalization, bounded by effective subspace `d90–d99`). Use RAG for thousands of documents; use WeightIsland for prompt-free active working memory.
- **Multi-layer trade-off**: Naive sequential independent writes across 4 layers (`L6, L10, L14, L18` on `2B`) did *not* multiply capacity (`48/64 = 75%` vs `45/64 = 70%` single-layer), whereas **coupled residual-distributed MEMIT across 5 adjacent islands** cleanly achieved `ES=1.00 / PG=0.90 / LS=0.90` with `-0.33%` PPL on 4B.
- **Model coverage**: Code is architecture-agnostic; empirical benchmarks to date are on **Qwen3.5** dense checkpoints (`0.8B / 2B / 4B / 9B`).

---

## Installation

```bash
git clone https://github.com/Lanyangzhi/weight-island.git
cd weight-island
pip install -e ".[quant]"
```

> **Offline / Windows Notes**: `PrecisionIsland.from_pretrained(..., offline=True)` sets `HF_HUB_OFFLINE=1` and `use_kernels=False` automatically. See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for Windows `safetensors` and `bitsandbytes` notes.

---

## Quick Start

### 1. Classic ROME, 5-Layer MEMIT & Streaming Covariance Sweep on 8 GiB GPU

```bash
python -m benchmarks.rome_memit_benchmark --model-4b /path/to/Qwen3.5-4B --out runs/rome_memit_4b.json

# Test whether larger streaming covariance + weaker ridge improves single-layer ROME locality
python -m benchmarks.cov_locality_sweep \
    --model-dir /path/to/Qwen3.5-2B \
    --corpus-file /path/to/wikitext.txt \
    --token-budgets 1500,10000,50000 \
    --configs 0.5:100,0.05:1000,0.01:5000 \
    --out runs/cov_locality_sweep_2b.json
```

### 2. Minimal Natural-Language Fact Editing

```bash
python examples/quickstart_fact_edit.py --model-dir /path/to/Qwen3.5-4B
```

### 3. Companion RPG NPC Demo (Chinese Natural-Language Sentences)

```bash
# Full 4-stage blind evaluation (8 sentences + same-suffix 王妈/李妈/刘妈 vs held-out 陈妈 + reversal + PPL)
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --eval

# Interactive terminal chat with live `/remember <entity> <sentence>`
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --chat
```

### 4. Rank-1 Global Prior Shift Demo (Zero Backprop Prior + Entity Overrides)

```bash
python examples/global_prior_shift_demo.py --model-dir /path/to/Qwen3.5-4B
```

### 5. CPU Tests, Hardware Check & Capacity Benchmarks

```bash
pytest -v
python benchmarks/hw_check.py
python -m benchmarks.capacity_sweep --model-dir /path/to/Qwen3.5-2B --ks 8,16,32,64 --bf16
python -m benchmarks.subspace_rank --model-dir /path/to/Qwen3.5-2B --bf16
```

---

## Architecture Overview

```text
src/weight_island/
├── safetensors_io.py   # Pure-byte shard reader/writer & SHA-256 hashing (zero pickle, >4 GiB Windows safe)
├── island.py           # PrecisionIsland: 4-bit NF4 base + 1..N bf16 MLP islands + lossless .safetensors patches
├── tail_cache.py       # TailCacheRunner: model-agnostic prefix-cached tail forward/backward engine
├── rome_memit.py       # IslandROME & IslandMEMIT: streaming O(d^2) Cholesky covariance + disk cache + KL guard
├── anchor_weld.py      # AnchorWeld: covariance-free ridge keys + natural-language sentence solver
├── reset_window.py     # ResetWindow: bounded priority/LRU slot cache for drift-free re-solves
├── gate_bridge.py      # GateBridge: activation-calibrated gate separating known vs unseen entities
└── prior_shift.py      # GlobalPriorShift: zero-backprop rank-1 category prior shift with PPL guard
```

---

## Main Contributors

This project is an **Auto Research** project. The main contributors are:

- **Gemini 4 Argon & Neon** — architecture design, algorithm audit, multi-island / TailCache / streaming Cholesky refactoring, and documentation
- **GPT 6.2 Astra (family)** — ridge-key / value-space weight-editing methodology and scaling probes
- **DeepSeek v4.1 Flash** — local GPU engineering, Windows/ROCm debugging, independent code audit, and full benchmark execution

---

## Acknowledgments

Thanks to **AMD Developer Cloud** for providing free ROCm GPU compute used for our `9B` and `27B` scaling and memory-boundary benchmarks.

---

## License

MIT License. See [LICENSE](LICENSE).
