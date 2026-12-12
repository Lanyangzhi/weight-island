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

Measured on `Qwen3.5-4B` (`4-bit NF4 + L14 bf16`, RTX 3070 8 GiB):

- **Neutralized merchant-reputation demo (`examples/global_prior_shift_demo.py`, clean-room v0.2.0 verification)**:
  - Calibrated `beta = 1.5417`, PPL delta **`-1.91%`**.
  - Pure rank-1 prior shifted unseen merchant `trustworthy` predictions from **`8 / 8` → `1 / 8`** (zero prompt tokens, zero backprop).
  - Stacking 12 specific entity overrides on top preserved **`12 / 12` (100%)** seen entity accuracy.
- **Original binary prior calibration sweep** (`beta = 1.7414`, baseline PPL `65.31`, PPL at unit shift `66.01` = `+1.08%`):

| Profile | Prior Score | Pure Rank-1 Unseen Positive Probes | Pure Rank-1 PPL | Stacked Window Counter-Example Preserved |
| :--- | ---: | :---: | ---: | :---: |
| Baseline (unmodified) | `0.00` | `0 / 8` | `65.31` | — |
| Positive-skewed profile | `-0.81` | **6 / 8** | `64.54` (-1.2%) | **Yes** |
| Negative-skewed profile | `+0.82` | **0 / 8** | `65.90` (+0.9%) | **Yes** |

*Note*: Stacking heavy gradient-fitted entity edits sharing the exact same category suffix on top of a rank-1 prior can partially pull unseen probes back toward the dominant window class (`6/8 -> 2/8`), so keep window overrides balanced or use distinct entity anchors.

---

## 6. Clean-Room End-to-End Verification (`v0.2.0`, Fresh `.venv` on RTX 3070 8 GiB)

Verified from a clean checkout (`torch 2.11.0+cu128`, `transformers 5.27.0`, `bitsandbytes 0.50.2`):

- `pytest tests/` -> **2 passed** (`11.5 s`).
- `examples/quickstart_fact_edit.py` (`4B`, 4-bit + L14) -> **11.8 s** weld (`loss 0.3247`), `2/2` hits, `2/2` controls gated (`0.38 / 0.34`), clean rollback.
- `examples/rpg_npc_demo.py --eval` (`4B`, `--target-loss 0.35`, model-agnostic `pre_hook` Tail-Cache) -> **37.1 s** weld (`keys 12.9 s`, `prefix cache 1.3 s`, `ΔW 54.17%`), **8/8** triggered (`5` verbatim + `3` paraphrase), **0/4** spillover (`陈妈 0.487` vs gate `0.774`), full bidirectional world reversal verified, Chinese PPL `60.31 -> 62.19 (+3.12%) -> 60.99 (+1.13%)`.
- `examples/global_prior_shift_demo.py` (`4B`) -> `beta 1.5417`, PPL `-1.91%`, unseen shift `8/8 -> 1/8`, stacked window `12/12`.

---

## 7. Small-Scale ROME & 5-Layer MEMIT Feasibility Check on `PrecisionIsland` (`v0.3`, RTX 3070 8 GiB)

Controlled **small-sample** benchmark using `benchmarks/rome_memit_benchmark.py` (`18/18` pre-screened CounterFact-style facts, binary old-vs-new scoring; `N=10` simultaneous batch for 5-layer MEMIT; lightweight built-in Woodbury covariance with `1,270` neutral tokens and `cond(C + λI) = 100.0`; `λ_KL = 0.0625`; `clamp_factor = 4.0`; `mom2_weight = 50.0`):

### Experiment 1 — Same-GPU Feasibility Comparison (`Qwen3.5-2B`, RTX 3070 8 GiB)

| Arm | Method | ES | PG | LS | `ΔW` Rel. Norm | PPL (`base -> after`) | Time | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: | ---: |
| `1A` Full `bf16` | ROME (L12, 18×1) | `1.00` | `1.00` | `0.444` | `5.61%` | `64.54 -> 64.31` (`-0.36%`) | `41.4 s` | `4089 MiB` |
| `1B` `1A` -> NF4 round-trip | ROME (L12) | `1.00` | `1.00` | `0.444` | — | — | — | — |
| `1C` **4-bit + 1 Island** | **IslandROME (L12)** | **`1.00`** | **`1.00`** | **`0.500`** | **`5.61%`** | `76.62 -> 76.10` (`-0.68%`) | **`36.6 s`** | **`2265 MiB`** |
| `1A` Full `bf16` | MEMIT×5 (L8–12, N=10) | `1.00` | `1.00` | `0.900` | `3.8–5.9%`/layer | `64.54 -> 65.53` (`+1.52%`) | `32.2 s` | `4081 MiB` |
| `1B` `1A` -> NF4 round-trip | MEMIT×5 (L8–12) | `1.00` | `1.00` | `0.900` | — | — | — | — |
| `1C` **4-bit + 5 Islands** | **IslandMEMIT (L8–12)** | **`1.00`** | **`1.00`** | **`0.900`** | **`3.7–5.9%`/layer** | `76.62 -> 76.84` (`+0.29%`) | **`34.6 s`** | **`2255 MiB`** |

*Honest caveats*:
- **Sample size & scoring**: `n=18` (ROME) and `n=10` (MEMIT) with binary forced-choice scoring is a feasibility check, not a statistically large CounterFact benchmark.
- **ROME locality (`LS = 0.44–0.50` on 2B in both `bf16` and `4-bit + Island`)**: Driven jointly by small corpus size (`T < d_inter`) and tight condition-number capping (`cond <= 100`). See Section 8 below for the controlled 3×3 streaming-covariance sweep (`LS` rises from `0.444` to `0.667` when both are relaxed, though single-layer ROME still trails 5-layer MEMIT's `0.900`).
- **`1B` (NF4 round-trip)**: Under `ΔW ≈ 3.7–5.9%`, binary forced-choice metrics did not drop on `1B` (whereas an earlier unregularized `ΔW ≈ 12%` run saw ROME LS drop from `0.25` to `0.12`). We report `1B` neutrally as measured.

### Experiment 2 — 8 GiB Validation (`Qwen3.5-4B`, Full `bf16` OOMs on 8 GiB)

| Method (`4-bit NF4 + Islands`) | ES | PG | LS | `ΔW` Rel. Norm | PPL (`base=50.323`) | Time | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :--- | ---: | ---: |
| **IslandROME (1 island L14, 18×1)** | **`1.00`** | **`0.917`** | **`0.722`** | `5.37%` | `50.588` (`+0.53%`) | `61.7 s` | `4470 MiB` |
| **IslandMEMIT (5 islands L11–15, N=10)** | **`1.00`** | **`0.900`** | **`0.900`** | `2.67–5.04%`/layer | `50.155` (`-0.33%`) | `55.3 s` | `4415 MiB` |

### `TailCacheRunner` Equivalence & Regime-Dependent Speedup (ROME Short Prompts vs Sentence Welding)

- **Exact equivalence on ROME `delta` optimization**: `delta_max_abs_diff = 0.0`, `delta_cosine = 1.000000` on both `2B` and `4B`.
- **Measured wall-clock speedup on short 6-prompt ROME**: **`1.20×`** on `2B` (`1.01 s -> 0.84 s`) and **`1.25×`** on `4B` (`2.58 s -> 2.07 s`) — smaller than the **`5.68×`** gain on 24-sequence Chinese sentence welding (`Section 2`) because short 6-prompt ROME fits comfortably inside 8 GiB VRAM (`4.4 GiB`, no WDDM spillover) and prefix capture amortizes over fewer/shorter steps.

---

## 8. Streaming Covariance & Regularization Sweep (`v0.3.2`, `Qwen3.5-2B` on RTX 3070 8 GiB)

Controlled 3×3 sweep via `benchmarks/cov_locality_sweep.py` on `Qwen3.5-2B` (`4-bit NF4 + L10 bf16 island`, `d_inter=6144`, `18/18` prefiltered facts, `Salesforce/wikitext` `wikitext-2-raw-v1`, base PPL `75.855`, peak VRAM **`2225.6 MiB`**):

| Corpus Tokens `T` | Streaming Cov Time (Cache Hit) | `cond=100` (`ridge=0.5`) | `cond=1000` (`ridge=0.05`) | `cond=5000` (`ridge=0.01`) |
| ---: | :---: | :---: | :---: | :---: |
| `1,500` | `2.3 s` (`0.7 s`) | `LS 0.444` (`ΔW 6.01%`) | `LS 0.444` (`ΔW 6.94%`) | `LS 0.444` (`ΔW 7.58%`) |
| `10,000` | `7.2 s` (`0.7 s`) | `LS 0.444` (`ΔW 6.27%`) | `LS 0.611` (`ΔW 7.76%`) | `LS 0.611` (`ΔW 9.65%`) |
| `50,000` | `28.9 s` (`0.7 s`) | `LS 0.500` (`ΔW 6.31%`) | `LS 0.611` (`ΔW 7.82%`) | **`LS 0.667`** (`ΔW 9.34%`) |

- **ES / PG / PPL across all 9 grid points**: `ES = 1.000`, `PG = 1.000`, last-edit PPL `74.85 – 76.06` (`base = 75.855`, within `±0.3%`).
- **Key finding (dual bottleneck)**: Neither increasing `T` alone (`1.5k -> 50k` at `cond=100`: `0.444 -> 0.500`) nor relaxing `cond` alone (`100 -> 5000` at `T=1.5k < d_inter`: `0.444 -> 0.444`) is sufficient. Relaxing **both** simultaneously lifts 2B single-layer ROME `LS` from **`0.444` → `0.667`** (+22.3 pp, +50% relative) without degrading PPL, though single-layer ROME on 2B still trails 5-layer `IslandMEMIT` (`LS = 0.900`).

---

## 9. Scaling Up to 27B on a Single 48 GiB AMD GPU (`Qwen3.5-27B`, ROCm 7.2)

Measured on **AMD Radeon Pro W7900D (48 GiB)** (`torch 2.10.0+rocm7.2.4`, `transformers 5.27.1`, `bitsandbytes 0.51.0`), where full `bf16` `Qwen3.5-27B` (`55.6 GiB` weights) OOMed across all 4 settings. Mounting **4-bit NF4 + 5 `bf16` islands (`L24–L28` out of 64 layers, `hidden=5120`, `inter=17408`)** with `drop_vision_tower=True`:

| Method (`4-bit NF4 + Islands`) | ES | PG | LS | `ΔW` Rel. Norm | PPL (`base=49.076`) | Time | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :--- | ---: | ---: |
| **IslandROME (1 island L28, 18×1)** | **`1.000`** | **`0.833`** | **`0.944`** | `3.48%` | `49.326` (`+0.51%`) | `168.9 s` | **`21954 MiB`** (`21.44 GiB`) |
| **IslandMEMIT (5 islands L24–28, N=10)** | **`1.000`** | **`0.900`** | **`1.000`** | `1.78–3.17%`/layer | `49.290` (`+0.44%`) | `169.8 s` | **`21954 MiB`** (`21.44 GiB`) |

- **Model load & headroom**: `62.7 s`, leaving **`29.85 / 47.98 GiB`** free VRAM (peak `21.44 GiB`, fitting inside a 24–48 GiB single-GPU envelope).
- **`TailCacheRunner` A/B on 27B (`L28`)**: `delta_max_abs_diff = 0.00e+00`, `delta_cosine = 1.000000`, wall-clock speedup **`1.44×`** (`6.14 s -> 4.27 s`).
- **Lossless `.safetensors` patch**: `170.0 MB` for one 27B island layer, bit-exact restoration (`torch.equal == True`).
- **Locality scaling with `d_inter`**: Under the exact same default 90-sentence covariance (`cond <= 100`), single-layer ROME `LS` scales cleanly with MLP width: `0.500 (2B, inter=6144)` → `0.722 (4B, inter=9216)` → **`0.944 (27B, inter=17408)`**.


