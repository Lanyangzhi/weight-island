# WeightIsland

[![CI](https://github.com/Lanyangzhi/weight-island/actions/workflows/ci.yml/badge.svg)](https://github.com/Lanyangzhi/weight-island/actions/workflows/ci.yml)

**面向消费级 8GB 显卡的混合精度（4-bit 底座 + `bf16` 孤岛）权重编辑工具包。**

[English README](README.md) · [基准实测数据](docs/BENCHMARKS.md) · [常见排坑指南](docs/TROUBLESHOOTING.md)

---

## 核心思路：混合精度底座与上层算法解耦（v0.3.3）

传统定位-编辑框架（ROME / MEMIT / EasyEdit）默认要求全精度 `bf16` 大显存；直接套在 4-bit `bitsandbytes` 量化模型上会因为压缩后的 `uint8` 权重不可原位修改而报错，而用 `llm_int8_skip_modules=["down_proj"]` 按模块名跳过又会把**全部 32 层 `down_proj` 一次性解除量化**（4B 多吃约 1.5 GB 显存）。

**WeightIsland (v0.3.3)** 采用 **混合精度孤岛底座**——冻结主体保持 4-bit NF4，仅将要编辑的 **1～5 层 `mlp.down_proj`** 替换为原生 `bf16`（并非直接修改量化比特），并与上层编辑算法解耦：

### 第一层：可复用混合精度编辑底座
1. **`PrecisionIsland`（4-bit NF4 冻结底座 + 1～N 层 `bf16` 可写孤岛）**：仅在目标 1～5 层保持原生 `bf16`（4B 每层约 47 MB），保留不可变 CPU 快照 `W_base` 支持零漂移回滚，并提供**零 pickle `.safetensors` 格式的 `save_patch(path)` / `load_patch(path)`**——直接保存精确编辑后的 `bf16` 权重（无二次舍入，逐位 `0.0` 还原），并附带每层原始基座权重的 SHA-256 校验，防止误载到不同基座模型。
2. **`TailCacheRunner`（模型无关前缀缓存半程引擎）**：通过 `register_forward_pre_hook(..., with_kwargs=True)` 一次性捕获冻结前段 `0..layer_idx-1` 的输出及混合架构 mask / RoPE，优化循环内仅重放 `layers[layer_idx:] → norm → lm_head`，数值误差 **`0.000e+00`**（`cos = 1.000000`）；若回退至全前向会显式发出 `RuntimeWarning`。
3. **`safetensors_io`（纯字节分片读写器）**：在 `bitsandbytes` 初始化前安全直读 `bf16` 张量与词表行（避开 Windows 下 `safetensors>=0.8` 对 >4GB 分片的原生崩溃），并负责无 pickle 的补丁与协方差磁盘缓存写入。

### 第二层：可插拔上层编辑器
- **`IslandROME` 与 `IslandMEMIT`**：原生承载经典单层 ROME 与 5 层批量 MEMIT，内置**定长内存流式 Cholesky 协方差求解器**（在 CPU 上以 `O(d_inter^2)` 固定内存流式累加 `C += X^T X`，4B 无论统计 1k 还是 100k+ token 均只占约 0.68 GB 内存，并支持 `.safetensors` 磁盘缓存）、标准 KL 本质分布保持项（`λ_KL = 0.0625`）并直连 `TailCacheRunner`。
- **`AnchorWeld`**：免协方差预统计的岭回归建键 + 后半程自回归短句求解器，支持写入**任意中文/英文自然语言短句**，并内置无 pickle `.safetensors` 焊接缓存。
- **`ResetWindow` 与 `GateBridge`**：定长基底重置槽位表 + 激活阈值门控，支持同尾字实体共存（`王妈 / 李妈 / 刘妈`）与陌生对照（`陈妈`）零串台隔离。
- **`GlobalPriorShift`**：零反向传播的秩-1 类别声望/态度先验偏移，带 PPL 门禁且支持上方叠加个体特例覆盖。

---

## 小样本 ROME / MEMIT 跨规格实测对照（8GB CUDA 与 48GB AMD ROCm）

在 `Qwen3.5-2B` 上做同卡**小样本可行性对照**（18 条通过预筛的 CounterFact 风格事实，MEMIT 一次批量写入 10 条，采用新旧答案二选一打分），并在 `Qwen3.5-4B`（RTX 3070 8GB，全 `bf16` 必 OOM）以及 **`Qwen3.5-27B`（AMD Radeon Pro W7900D 48GB / ROCm 7.2，全 `bf16` 权重 55.6 GB 必 OOM）**上完成越级验证：

| 模型与精度组 | 编辑方法 | 改写成功率 (ES) | 换句式泛化 (PG) | 邻域保持 (LS) | PPL 变化 | 耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `2B` 全精度 `bf16`（基线） | ROME (L12, n=18) | `1.00` | `1.00` | `0.444` | `-0.36%` | `41.4 s` | `4089 MiB` |
| `2B` **4-bit + 单岛** | **IslandROME (L12, n=18)** | **`1.00`** | **`1.00`** | **`0.500`** | **`-0.68%`** | **`36.6 s`** | **`2265 MiB` (-45%)** |
| `2B` 全精度 `bf16`（基线） | MEMIT×5 (L8–12, n=10) | `1.00` | `1.00` | `0.900` | `+1.52%` | `32.2 s` | `4081 MiB` |
| `2B` **4-bit + 5 岛** | **IslandMEMIT (L8–12, n=10)** | **`1.00`** | **`1.00`** | **`0.900`** | **`+0.29%`** | **`34.6 s`** | **`2255 MiB` (-45%)** |
| `4B` 全精度 `bf16` | ROME / MEMIT | *8GB 必 OOM* | — | — | — | — | > 9.3 GiB |
| `4B` **4-bit + 单岛** | **IslandROME (L14, n=18)** | **`1.00`** | **`0.917`** | **`0.722`** | **`+0.53%`** | **`61.7 s`** | **`4470 MiB`** |
| `4B` **4-bit + 5 岛** | **IslandMEMIT (L11–15, n=10)** | **`1.00`** | **`0.900`** | **`0.900`** | **`-0.33%`** | **`55.3 s`** | **`4415 MiB`** |
| `27B` 全精度 `bf16` | ROME / MEMIT | *48GB 必 OOM* | — | — | — | — | > 55.6 GiB |
| `27B` **4-bit + 单岛** | **IslandROME (L28, n=18)** | **`1.00`** | **`0.833`** | **`0.944`** | **`+0.51%`** | **`168.9 s`** | **`21954 MiB`** |
| `27B` **4-bit + 5 岛** | **IslandMEMIT (L24–28, n=10)** | **`1.00`** | **`0.900`** | **`1.000`** | **`+0.44%`** | **`169.8 s`** | **`21954 MiB`** |

**重要说明与局限（诚实标注）**：
- 上表属于**小样本二选一可行性验证**（ROME `n=18`、MEMIT `n=10`），不构成完整 CounterFact 大样本统计证明。
- **单层 ROME 局部性（`LS`）的两点实证**：（1）在 `2B`（`d_inter=6144`）上用 `benchmarks/cov_locality_sweep.py`（WikiText-2，峰值 `2226 MiB`）验证了小语料与 `cond <= 100` 的双瓶颈——两者同时放开（`T=50k, ridge=0.01, cond=5000`，流式建协方差 `28.9 s` / 缓存命中 `0.7 s`）可将 `LS` 从 **`0.444` 提升至 `0.667`**（+22.3pp，PPL `75.86 → 75.69`）；（2）随着模型 MLP 宽度增长，几何拥挤显著缓解——使用完全相同的 90 句默认小协方差，单层 ROME 的 `LS` 从 **`0.500 (2B)` → `0.722 (4B)` → `0.944 (27B)`**（`ΔW` 降至 `3.48%`）。
- **跨显存越级**：4B 5 岛 MEMIT 在 8GB 显卡上仅吃 **4.31 GiB**（`LS=0.900`）；**27B 5 岛 MEMIT 在 48GB AMD W7900D (ROCm 7.2) 上仅吃 `21.44 GiB`**（`ES=1.00 / PG=0.90 / LS=1.00`，单层 `ΔW 1.8–3.2%`，PPL `+0.44%`），27B 单层无损 `.safetensors` 补丁仅 **170 MB**（逐位 `0.0` 还原）。

---

## 诚实的硬件门槛与能力边界

| 模型规模 | 运行模式 | 实测硬件 | 实测峰值显存 | 是否可编辑 | 典型耗时 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.5-0.8B / 2B** | 全精度 `bf16` 或 4-bit+孤岛 | RTX 3070 **8GB** | `2.3 – 4.1 GB` | 支持 | `7 – 41 秒` |
| **Qwen3.5-4B** | **4-bit NF4 + 1～5 层 `bf16` 孤岛** | RTX 3070 **8GB** | **`4.4 GB`**（ROME/MEMIT）/ **`6.1 GB`**（8 句短句） | **支持** | **`32 – 62 秒`** |
| **Qwen3.5-9B** | 4-bit NF4 + 孤岛 | RTX 3070 **8GB** | OOM（CPU 卸载仅回收 `0.11 GB`） | 8GB 装不下 | 需 >= 16 GB |
| **Qwen3.5-9B** | 全精度 `bf16` | AMD **48GB** (ROCm) | `~22 GB` | **支持** | `57 – 84 秒` |
| **Qwen3.5-27B** | 全精度 `bf16` + offload | AMD **48GB** (ROCm) | OOM（仅权重 55.6 GB） | 全 `bf16` 48GB 不可编 | `bf16` 需 >= 80 GB |
| **Qwen3.5-27B** | **4-bit NF4 + 1～5 层 `bf16` 孤岛** | **AMD W7900D 48GB (ROCm 7.2)** | **`21.44 GiB`**（`21954 MiB`） | **支持** | **`169 – 170 秒`**（18×ROME / 10×MEMIT） |

- **`TailCacheRunner` 的真实加速口径（按场景区分，不混用）**：
  - **24 条中文自然语言整句焊接（4B `AnchorWeld`）**：总耗时 **`216.5 s → 38.1 s`（5.68×）**，峰值显存 **`8008 → 6073 MiB`（-1.94 GB）**——主要收益来自消除 8GB 显卡的 WDDM 共享内存换页；
  - **单条 6 句短 prompt 的 ROME 优化（本就在显存内）**：实测提速 **`1.20×`（2B）/ `1.25×`（4B，`2.58 → 2.07 s`）/ `1.44×`（27B ROCm 7.2，`6.14 → 4.27 s`）**，误差恒为 `0.000e+00`（`cos = 1.000000`）。
- **经验容量速算公式与上限**：按经典的线性联想记忆信噪比缩放形式拟合（其中 $\alpha$ 为模型相关的经验常数，仅作工程速算参考，并非新数学定理），`2B` 与 `9B` 实测符合：
  $$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}} \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$
  - **实测点**：`2B`（`inter=6144`，`α≈0.116` → 约 `21` 条，实测 `16/16=100%`、`31/32=97%`）；`9B`（`inter=12288`，`α≈0.167` → 约 `86` 条，实测 `62/64=97%`、`73/96=76%`）。
  - **公式外推（Base 未实测）**：`4B` 约 `45–65` 条，`27B/32B` 级稠密单层约 `120–180` 条（配合显式键正交化可达 `2–3×` 即数百条量级）。海量文档请用 RAG，本工具专攻零上下文开销的紧凑活跃记忆。
- **多层编辑差异**：在 `2B` 上朴素顺序独立写 4 层（`L6/10/14/18`）无法倍增容量（`48/64=75%` vs 单层 `70%`），而使用 **残差耦合分摊的 5 岛 MEMIT** 在 4B 上达成 `ES=1.00 / PG=0.90 / LS=0.90`，在 27B 上达成 `ES=1.00 / PG=0.90 / LS=1.00`。
- **模型与平台实测覆盖范围**：代码保持架构无关，目前实测覆盖 **Qwen3.5** 稠密系列（`0.8B / 2B / 4B / 9B / 27B`），涵盖 **NVIDIA CUDA** 与 **AMD ROCm 7.2**。一键运行 Notebook：[notebooks/amd_radeon_cloud_demo.ipynb](notebooks/amd_radeon_cloud_demo.ipynb)。

---

## 安装与快速上手

```bash
git clone https://github.com/Lanyangzhi/weight-island.git
cd weight-island
pip install -e ".[quant]"
```

### 1. 在 8GB 显卡上跑经典 ROME、5 层 MEMIT 与流式协方差扫参

```bash
python -m benchmarks.rome_memit_benchmark --model-4b /path/to/Qwen3.5-4B --out runs/rome_memit_4b.json

# 实测大语料流式协方差 + 放宽正则对单层 ROME 局部性（LS）的影响
python -m benchmarks.cov_locality_sweep \
    --model-dir /path/to/Qwen3.5-2B \
    --corpus-file /path/to/wikitext.txt \
    --token-budgets 1500,10000,50000 \
    --configs 0.5:100,0.05:1000,0.01:5000 \
    --out runs/cov_locality_sweep_2b.json
```

### 2. 最小自然语言事实写入示例

```bash
python examples/quickstart_fact_edit.py --model-dir /path/to/Qwen3.5-4B
```

### 3. 配套中文 RPG 游戏 NPC Demo（「阿青」）

```bash
# 完整 4 关盲测（8 条自然语言短句 + 同尾字「王妈/李妈/刘妈」与陌生对照「陈妈」+ 双向反转 + 中文 PPL）
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --eval

# 启动终端交互聊天（支持实时 /remember <实体名> <任意一句话> 热写入）
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --chat
```

### 4. 秩-1 全局声望先验偏移 Demo

```bash
python examples/global_prior_shift_demo.py --model-dir /path/to/Qwen3.5-4B
```

### 5. CPU 端到端测试、硬件预检与容量/子空间基准

```bash
pytest -v
python benchmarks/hw_check.py
python -m benchmarks.capacity_sweep --model-dir /path/to/Qwen3.5-2B --ks 8,16,32,64 --bf16
python -m benchmarks.subspace_rank --model-dir /path/to/Qwen3.5-2B --bf16
```

---

## 主要贡献者

本项目为 **Auto Research** 项目，主要贡献者如下：

- **Gemini 4 Argon & Neon** — 架构设计、算法审计、多岛/TailCache/流式 Cholesky 重构与文档编写
- **GPT 6.2 Astra (family)** — 岭回归建键与权重空间写入方法设计、缩放规律探针
- **DeepSeek v4.1 Flash** — 本地 GPU 工程实现、Windows / ROCm 排坑、独立代码审计与全量基准实测

---

## 鸣谢

感谢 **AMD Developer Cloud** 提供的免费 ROCm GPU 算力，支持完成了本项目的 `9B` 与 `27B` 容量缩放及显存边界基准测试。

---

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
