# WeightIsland

**面向消费级 8GB 显卡的算法无关 4-bit 原生权重编辑底座。**

[English README](README.md) · [基准实测数据](docs/BENCHMARKS.md) · [常见排坑指南](docs/TROUBLESHOOTING.md)

---

## 核心思路：底座与算法彻底解耦（v0.3）

传统定位-编辑框架（ROME / MEMIT / EasyEdit）默认要求全精度 `bf16` 大显存；直接套在 4-bit `bitsandbytes` 量化模型上要么无法原位写压缩权重，要么绕到外部 LoRA 子空间导致泛化精度大幅下滑。

**WeightIsland (v0.3)** 将 **硬件运行时底座** 与 **上层编辑算法** 拆分为清晰的两层：

### 第一层：可复用 4-bit 编辑底座
1. **`PrecisionIsland`（4-bit NF4 冻结底座 + 1～N 层 `bf16` 可写孤岛）**：主体 4-bit 常驻显存，仅将目标 1～5 层 `mlp.down_proj`（4B 模型每层约 47 MB）保持为原生 `bf16` 可写状态，并保留不可变 CPU 快照 `W_base` 支持零漂移回滚。同时支撑单层编辑器（AnchorWeld、ROME）与多层批量编辑器（5 层 MEMIT 仅多占 ~235 MB）。
2. **`TailCacheRunner`（模型无关前缀缓存半程引擎）**：通过 `register_forward_pre_hook(..., with_kwargs=True)` 一次性捕获冻结前段 `0..layer_idx-1` 的输出及混合架构 mask / RoPE，优化循环内仅重放 `layers[layer_idx:] → norm → lm_head`，数值误差 **`0.000e+00`**（`cos = 1.000000`）。
3. **`safetensors_io`（纯字节分片读取器）**：在 `bitsandbytes` 初始化前安全直读 `bf16` 张量与词表行，避开 Windows 下 `safetensors>=0.8` 对 >4GB 分片的原生崩溃。

### 第二层：可插拔上层编辑器
- **`IslandROME` 与 `IslandMEMIT`**：原生承载经典单层 ROME 与 5 层批量 MEMIT，内置精确 **Woodbury** 低秩协方差求逆（`cond(C + λI) <= 100`）、标准 KL 本质分布保持项（`λ_KL = 0.0625`）并直连 `TailCacheRunner`。
- **`AnchorWeld`**：免协方差预统计的岭回归建键 + 后半程自回归短句求解器，支持写入**任意中文/英文自然语言短句**。
- **`ResetWindow` 与 `GateBridge`**：定长基底重置槽位表 + 激活阈值门控，支持同尾字实体共存（`王妈 / 李妈 / 刘妈`）与陌生对照（`陈妈`）零串台隔离。
- **`GlobalPriorShift`**：零反向传播的秩-1 类别声望/态度先验偏移，带 PPL 门禁且支持上方叠加个体特例覆盖。

---

## 跨算法通用性实测（v0.3，单张 RTX 3070 8GB）

在 `Qwen3.5-2B` 上做同卡严谨对照（18 条通过预筛的 CounterFact 风格事实，MEMIT 一次批量写入 10 条），并在 `Qwen3.5-4B` 上做 8GB 越级实测（全 `bf16` 在 8GB 必 OOM）：

| 模型与精度组 | 编辑方法 | 改写成功率 (ES) | 换句式泛化 (PG) | 邻域保持 (LS) | PPL 变化 | 耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `2B` 全精度 `bf16`（金标准） | ROME (L12) | `1.00` | `1.00` | `0.444` | `-0.36%` | `41.4 s` | `4089 MiB` |
| `2B` **4-bit + 单岛** | **IslandROME (L12)** | **`1.00`** | **`1.00`** | **`0.500`** | **`-0.68%`** | **`36.6 s`** | **`2265 MiB` (-45%)** |
| `2B` 全精度 `bf16`（金标准） | MEMIT×5 (L8–12) | `1.00` | `1.00` | `0.900` | `+1.52%` | `32.2 s` | `4081 MiB` |
| `2B` **4-bit + 5 岛** | **IslandMEMIT (L8–12)** | **`1.00`** | **`1.00`** | **`0.900`** | **`+0.29%`** | **`34.6 s`** | **`2255 MiB` (-45%)** |
| `4B` 全精度 `bf16` | ROME / MEMIT | *8GB 必 OOM* | — | — | — | — | > 9.3 GiB |
| `4B` **4-bit + 单岛** | **IslandROME (L14)** | **`1.00`** | **`0.917`** | **`0.722`** | **`+0.53%`** | **`61.7 s`** | **`4470 MiB`** |
| `4B` **4-bit + 5 岛** | **IslandMEMIT (L11–15, N=10)** | **`1.00`** | **`0.900`** | **`0.900`** | **`-0.33%`** | **`55.3 s`** | **`4415 MiB`** |

**核心结论**：在 2B 上，`4-bit NF4 + PrecisionIsland` 在 ROME 和 5 层 MEMIT 上与全精度 `bf16` **逐项持平**，峰值显存直降 **45%**；在 4B 上，单张 8GB 显卡仅用 **4.31 GB** 显存即可 55 秒完成 5 层 10 条事实批量 MEMIT，拿到 **`ES=1.00 / PG=0.90 / LS=0.90`** 且 PPL 仅 `-0.33%`。

---

## 诚实的硬件门槛与能力边界

| 模型规模 | 运行模式 | 实测硬件 | 实测峰值显存 | 是否可编辑 | 典型耗时 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.5-0.8B / 2B** | 全精度 `bf16` 或 4-bit+孤岛 | RTX 3070 **8GB** | `2.3 – 4.1 GB` | 支持 | `7 – 41 秒` |
| **Qwen3.5-4B** | **4-bit NF4 + 1～5 层 `bf16` 孤岛** | RTX 3070 **8GB** | **`4.4 GB`**（ROME/MEMIT）/ **`6.1 GB`**（8 句短句） | **支持** | **`32 – 62 秒`** |
| **Qwen3.5-9B** | 4-bit NF4 + 孤岛 | RTX 3070 **8GB** | OOM（CPU 卸载仅回收 `0.11 GB`） | 8GB 装不下 | 需 >= 16 GB |
| **Qwen3.5-9B** | 全精度 `bf16` | AMD **48GB** (ROCm) | `~22 GB` | **支持** | `57 – 84 秒` |
| **Qwen3.5-27B** | 全精度 `bf16` + offload | AMD **48GB** (ROCm) | OOM | 48GB 不可编 | 需 >= 80 GB |

- **`TailCacheRunner` 的真实加速口径（按场景区分，不混用）**：
  - **24 条中文自然语言整句焊接（4B `AnchorWeld`）**：总耗时 **`216.5 s → 38.1 s`（5.68×）**，峰值显存 **`8008 → 6073 MiB`（-1.94 GB）**——主要收益来自消除 8GB 显卡的 WDDM 共享内存换页；
  - **单条 6 句短 prompt 的 ROME 优化（本就在显存内）**：实测提速 **`1.25×`（4B，`2.58 → 2.07 s`） / `1.20×`（2B）**，误差 `0.000e+00`（`cos = 1.000000`），受限于前缀仅缓存 1 次的固定开销与尾部约占一半层数。
- **经验容量速算公式与上限**：按经典的线性联想记忆信噪比缩放形式拟合（其中 $\alpha$ 为模型相关的经验常数，仅作工程速算参考，并非新数学定理），`2B` 与 `9B` 实测符合：
  $$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}} \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$
  - **实测点**：`2B`（`inter=6144`，`α≈0.116` → 约 `21` 条，实测 `16/16=100%`、`31/32=97%`）；`9B`（`inter=12288`，`α≈0.167` → 约 `86` 条，实测 `62/64=97%`、`73/96=76%`）。
  - **公式外推（未实测）**：`4B` 约 `45–65` 条，`27B/32B` 级稠密单层约 `120–180` 条（配合显式键正交化可达 `2–3×` 即数百条量级）。海量文档请用 RAG，本工具专攻零上下文开销的紧凑活跃记忆。
- **多层编辑差异**：在 `2B` 上朴素顺序独立写 4 层（`L6/10/14/18`）无法倍增容量（`48/64=75%` vs 单层 `70%`），而使用 **残差耦合分摊的 5 岛 MEMIT** 在 4B 上实测达成 `ES=1.00 / PG=0.90 / LS=0.90` 且 PPL `-0.33%`。
- **模型实测覆盖范围**：代码保持架构无关，目前实测数据覆盖 **Qwen3.5** 稠密系列（`0.8B / 2B / 4B / 9B`）。

---

## 安装与快速上手

```bash
git clone https://github.com/Lanyangzhi/weight-island.git
cd weight-island
pip install -e ".[quant]"
```

### 1. 在 8GB 显卡上跑经典 ROME 与 5 层 MEMIT

```bash
python -m benchmarks.rome_memit_benchmark --model-4b /path/to/Qwen3.5-4B --out runs/rome_memit_4b.json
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

### 5. 硬件预检与容量/子空间基准

```bash
python benchmarks/hw_check.py
python -m benchmarks.capacity_sweep --model-dir /path/to/Qwen3.5-2B --ks 8,16,32,64 --bf16
python -m benchmarks.subspace_rank --model-dir /path/to/Qwen3.5-2B --bf16
```

---

## 主要贡献者

本项目为 **Auto Research** 项目，主要贡献者如下：

- **Gemini 4 Argon & Neon** — 架构设计、算法审计、多岛/TailCache/Woodbury 重构与文档编写
- **GPT 6.2 Astra (family)** — 岭回归建键与权重空间写入方法设计、缩放规律探针
- **DeepSeek v4.1 Flash** — 本地 GPU 工程实现、Windows / ROCm 排坑、独立代码审计与全量基准实测

---

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
