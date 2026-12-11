# WeightIsland Benchmarks & Empirical Limits

All numbers below come directly from controlled GPU runs on **RTX 3070 8 GiB** (CUDA, Windows) and **AMD 48 GiB** (ROCm, Linux) using Qwen3.5 dense checkpoints (`0.8B`, `2B`, `4B`, `9B`, `27B`). Negative results are reported verbatim so users know exact boundaries.

---

## 1. Consumer 8 GiB GPU Footprint (`PrecisionIsland` 4-bit NF4 + L14 `bf16`)

Measured on `Qwen3.5-4B` (32 layers, `hidden=2560`, `inter=9216`) with `K=12` binary entity-attribute slots (`micro_batch=2`, `lm_head` kept unquantized):

| Metric | Measured Value |
| :--- | :--- |
| Peak GPU VRAM | **3678 MiB (~3.68 GiB)** on 8 GiB RTX 3070 |
| Recall (12 slots, unseen template) | **11 / 12** (91.7%) |
| Solve time (`steps=4..5`) | **85.5 s** |
| Perplexity (neutral corpus) | `66.32` (stable within ~1–2% of baseline) |

---

## 2. Chinese Natural-Language Sentence Editing & v0.2 Tail-Cache A/B (4B on RTX 3070 8 GiB)

Measured on idle **RTX 3070 8 GiB** with `Qwen3.5-4B` (`4-bit NF4 + L14 bf16`, 8 Chinese entities × 3 value templates = 24 sequences, `micro_batch=2`):

| Mode (`target_loss`) | Total Time | Key Capture | V Solve | Prefix Cache | Peak VRAM | `ΔW` | Steps | Recall | Spillover | Chinese PPL (`base=60.30`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Full-forward (`0.08`) | `216.5 s` | `24.2 s` | `192.3 s` | `0.0 s` | `8008 MiB` | `63.31%` | 17 | **8 / 8** | **0 / 4** | `62.576` (+3.78%) |
| **v0.2 Early-Stop + Tail-Cache (`0.08`)** | **`38.1 s` (5.68×)** | **`11.3 s` (2.14×)** | **`26.4 s` (7.28×)** | `0.4 s` | **`6073 MiB` (-1.94 GiB)** | **`63.31%`** | 17 | **8 / 8** | **0 / 4** | **`62.576`** (+3.78%) |
| **v0.2 Early-Stop + Tail-Cache (`0.35`)** | **`32.3 s`** | `11.5 s` | `20.4 s` | `0.4 s` | `6073 MiB` | `54.25%` | 13 | **8 / 8** | **0 / 4** | `62.239` (+3.22%) |

- **Bit-for-bit numerical equivalence**: `logits max_abs_diff = 0.000e+00`, `V.grad max_abs_diff = 0.000e+00`, `cosine_sim = 1.000000`, identical `ΔW = 63.31%`, identical `PPL = 62.576`, and all 8 decoded Chinese sentences identical character-for-character.
- **Why 5.68× (beyond the 2× FLOPs cut)?** Full-forward sentence welding peaked at `8008 MiB`, spilling into Windows WDDM shared memory; Tail-Cache dropped peak VRAM to `6073 MiB`, eliminating PCIe thrashing entirely.
- **Same-suffix coexistence & held-out control isolation**:
  - Memorized same-suffix entities `王妈 / 李妈 / 刘妈` achieved key responses **`0.957 / 1.016 / 0.923`**.
  - Strictly held-out same-suffix control **`陈妈`** scored **`0.491`** vs auto-calibrated gate **`0.775`** (37% below gate).
  - Overall control spillover: **0 / 4** (`陈妈 0.491`, `木匠老李 0.650`, `青石渡 0.404`, `白玉菇 0.348`).
- **PPL vs verbatim trade-off**:
  - `target_loss=0.08`: 5/8 verbatim + 3/8 semantic paraphrase (`+3.78%` PPL).
  - `target_loss=0.35`: 4/8 verbatim + 4/8 paraphrase (`+3.22%` PPL, `32.3 s`). To stay strictly under `±2.5%` PPL on 8 full sentences, raise `--target-loss` to `0.8–1.0`.
- **Negative result — Prefix CPU Offload for 9B on 8 GiB**: Moving `layers[0..13]` (`Params4bit`, 782.5M params) to CPU via `.to("cpu")` is lossless (`max_abs_diff = 0.000e+00` on round-trip) but reclaims only **`0.11 GiB`** VRAM under `bitsandbytes` (~28% of theoretical), insufficient to fit 9B on 8 GiB cards.

---

## 3. Single-Layer Capacity Scaling (`AnchorWeld` Binary Recall)

### Qwen3.5-2B-Base (`bf16`, `inter=6144`, Layer 14)

| K (slots) | Recall | Mean `\|margin\|` | `ΔW` Rel. Norm | PPL (`base=165.59`) | Weld Time |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 8 | **8 / 8 (100%)** | 5.04 | 38.5% | 177.95 (+7.5%) | 13.3 s |
| 16 | **16 / 16 (100%)** | 3.72 | 47.0% | 208.74 (+26.1%) | 24.5 s |
| 32 | **31 / 32 (97%)** | 1.52 | 61.8% | 190.98 (+15.3%) | 49.4 s |
| 64 | **45 / 64 (70%)** | 0.56 | 102.7% | 186.61 (+12.7%) | 144.8 s |

### Qwen3.5-9B-Base (`bf16`, `inter=12288`, Layer 14, AMD 48 GiB)

| K (slots) | Recall | Mean `\|margin\|` | `ΔW` Rel. Norm | PPL (`base=116.99`) | Weld Time |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 32 | **31 / 32 (97%)** | 3.41 | 39.2% | 115.56 (-1.2%) | 133.6 s |
| 64 | **62 / 64 (97%)** | 2.38 | 61.1% | 115.93 (-0.9%) | 211.2 s |
| 96 | **73 / 96 (76%)** | 1.82 | 75.2% | 112.75 (-3.6%) | 300.0 s |

### Empirical Capacity Fit & Extrapolations (Engineering Rule of Thumb)

Using standard linear associative-memory SNR scaling as an empirical fit across `2B` and `9B` (`α` is a model-dependent empirical constant, not a formal theorem):

$$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}}\,(\text{margin}\ge 2) \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$

| Model | `d_inter` | Fitted `α` | Predicted `n_reliable` | Empirical Status |
| :--- | ---: | :---: | :---: | :--- |
| **Qwen3.5-2B** | 6,144 | `0.116` (decays as `ΔW` hits 102%) | **~21** | **Measured**: 16→100%, 32→97%, 64→70% |
| **Qwen3.5-4B** | 9,216 | *(interpolated 0.14–0.167)* | **~45 – 65** | *Formula extrapolation (binary sweep not run)* |
| **Qwen3.5-9B** | 12,288 | **`0.167`** (stable across K=32/64/96) | **~86** | **Measured**: 32→97%, 64→97%, 96→76% |
| **Dense 27B–32B** | ~17k–25k | *(extrapolated ~0.167)* | **~120 – 180** | *Formula extrapolation (untested due to 48 GiB OOM)* |

*Notes*:
- Explicit key orthogonalization can push capacity roughly `2–3×` toward the effective activation subspace bound (`d90–d99`), reaching the **low hundreds** per layer — still orders of magnitude below million-fact storage (which would require $d_{\text{inter}} \sim 10^8$).
- **Takeaway**: Larger `d_inter` width scales reliable single-layer capacity roughly linearly while sharply reducing collateral PPL drift on larger models.

---

## 4. Subspace Rank & Negative Results (What Did *Not* Work)

### Effective Anchor Subspace (`subspace_rank.py` on 2B, `inter=6144`, 130 entities × 9 templates)

| Entity Pool | All-Act PR / `d90` / `d99` | Entity-Mean PR / `d90` / `d99` | Between-Entity Variance |
| :--- | :---: | :---: | ---: |
| Homogeneous adjectives | `16.7 / 69 / 438` | `8.9 / 44 / 106` | `31.5%` |
| Diverse cross-domain nouns | `16.1 / 57 / 384` | `11.5 / 44 / 103` | `27.9%` |

Even though `inter = 6144`, entity representations at a shared category anchor concentrate inside a **`~44`-dimensional** (`d90`) subspace. This explains why single-layer capacity saturates in the tens-to-hundreds rather than thousands.

### Independent Multi-Layer Writing (`multilayer_capacity.py` on 2B)

Splitting 64 items across 4 layers (`L6, L10, L14, L18`, 16 items each) and writing each layer sequentially yielded **48 / 64 (75%)** total recall (`12/16, 13/16, 12/16, 11/16`) vs **45 / 64 (70%)** in a single layer — confirming that naive independent multi-layer writes interfere across downstream residual streams rather than multiplying capacity by layer count. **Joint multi-layer optimization** (optimizing values across multiple layers simultaneously under one shared loss) has not been benchmarked here and remains open future work (noting that on 8 GiB 4-bit GPUs, unquantizing all MLP layers to `bf16` would sacrifice the VRAM advantage of a single-layer island).

### Pure Closed-Form Values (`lm_head` Rows Only)

Replacing gradient-optimized `V` with direct closed-form `lm_head` token vectors dropped 4B binary recall to `1/3`, confirming that half-backward value optimization through the tail layers is necessary for reliable multi-template / multi-token recall.

---

## 5. Zero-Backprop Rank-1 `GlobalPriorShift` (4B, 4-bit + L14 Island)

Measured on `Qwen3.5-4B` (`beta=1.7414`, baseline PPL `65.31`, PPL at unit shift `66.01` = `+1.08%`):

| Profile | Prior Score | Pure Rank-1 Unseen Positive Probes | Pure Rank-1 PPL | Stacked Window Counter-Example Preserved |
| :--- | ---: | :---: | ---: | :---: |
| Baseline (unmodified) | `0.00` | `0 / 8` | `65.31` | — |
| Positive-skewed profile | `-0.81` | **6 / 8** | `64.54` (-1.2%) | **Yes** |
| Negative-skewed profile | `+0.82` | **0 / 8** | `65.90` (+0.9%) | **Yes** |

*Note*: Stacking heavy gradient-fitted entity edits sharing the exact same category suffix on top of a rank-1 prior can partially pull unseen probes back toward the dominant window class (`6/8 -> 2/8`), so keep window overrides balanced or use distinct entity anchors.
