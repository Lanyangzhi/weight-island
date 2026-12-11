# WeightIsland

**面向消费级 8GB 显卡的轻量级单层原生权重编辑工具包。**

[English README](README.md) · [基准实测数据](docs/BENCHMARKS.md) · [常见排坑指南](docs/TROUBLESHOOTING.md)

---

## 核心思路

传统模型权重编辑框架（如全精度 ROME / MEMIT）通常需要 24GB–80GB 数据中心显卡；若先在全精度编辑再压缩为 4-bit，小幅参数改动又容易被 NF4 量化步长直接抹零。

**WeightIsland** 采用“**冻结 4-bit 底座 + 单层 `bf16` 可写权重孤岛**”的实用工程路径：

1. **`PrecisionIsland`（精度孤岛加载器）**：将 4B 模型主体以 4-bit NF4 加载进显存（RTX 3070 8GB 实测峰值仅 **~3.68 GB**），仅将目标单层 `layers[14].mlp.down_proj`（约 47 MB）保持为原生 `bf16` 可写状态，并保留不可变底座快照 `W_base`。编完直接推理，无需二次量化。
2. **`AnchorWeld`（锚点建键 + 后半程焊接）**：
   - **建键（`no_grad`）**：在多条模板下抓取实体末 token 激活，连同负样本与中性语料做 `float64` 岭回归，得到实体专属键矩阵 `K`；
   - **算值（后半程反向）**：底座参数全冻结，仅在目标层挂入低秩小矩阵 `V`，PyTorch 只从输出层反向传到目标层（第 `0..13` 层不存激活、不算梯度）。支持**任意中文/英文自然语言短句**，不再局限于固定分类标签。
3. **`ResetWindow`（基底重置窗口）**：维护定长记忆槽位表，每次增删改或淘汰均从 `W_base` 一次性联合重解，彻底消除连续叠写带来的权重漂移与 PPL 恶化。
4. **`GateBridge`（激活门控桥）**：在未见过的读取句式上自动校准 `max(a @ K)` 阈值，有效隔离“真记住的实体（含同尾字如王妈/李妈/刘妈）”与“陌生对照（如陈妈）”。
5. **`GlobalPriorShift`（零反向秩-1 全局先验偏移）**：直接读取词表方向构造秩-1 更新，在严格 PPL 门禁（默认 `<= 2%`）下微调某一类别的全局态度/声望底色，且支持在上方叠加具体实体特例覆盖。
6. **`safetensors_io`（纯字节安全读取器）**：绕开 Windows 下 `safetensors>=0.8` 对 >4GB 分片的原生崩溃与 `bitsandbytes` 加载顺序陷阱。

---

## 诚实的硬件门槛与能力边界

本工具**不是**无限容量记忆库，也**不是**无反向传播的纯闭式编辑器。请先了解以下实测边界：

| 模型规模 | 运行模式 | 实测硬件 | 实测峰值显存 | 是否可编辑 | 典型焊接耗时 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.5-0.8B / 2B** | 全精度 `bf16` | RTX 3070 **8GB** | < 5 GB | 支持 | 7 – 15 秒 |
| **Qwen3.5-4B** | **4-bit NF4 + L14 `bf16` 孤岛** | RTX 3070 **8GB** | **3.68 GB**（二分类）/ **6.07 GB**（8句短句 Tail-Cache） | **支持** | **32 – 38 秒**（v0.2 提速 **5.68×**） |
| **Qwen3.5-9B** | 4-bit NF4 + L14 `bf16` 孤岛 | RTX 3070 **8GB** | OOM（卸载前 14 层仅回收 0.11 GB） | 8GB 装不下 | 需 >= 16 GB |
| **Qwen3.5-9B** | 全精度 `bf16` | AMD **48GB** (ROCm) | ~22 GB | **支持** | 57 – 84 秒 (K=2..12) |
| **Qwen3.5-27B** | 全精度 `bf16` + offload | AMD **48GB** (ROCm) | OOM | 48GB 不可编 | 需 >= 80 GB |

- **v0.2 前缀缓存半程加速（实测提速 `5.68×`，误差 `0.000e+00` 逐位一致）**：
  - 键采集阶段拿到目标层输入后立即早停（`24.2 s → 11.3 s`，**2.14×**）；
  - 算值阶段对冻结的前 `0..layer_idx-1` 层仅跑一次前缀缓存（仅 `0.4 s`），优化循环中只跑后半段 `layers[layer_idx:] → norm → lm_head`（`192.3 s → 26.4 s`，**7.28×**），并将 8 条自然语言短句焊接的峰值显存直降 **1.94 GB**（`8008 → 6073 MiB`），ΔW、PPL 与 8 条召回文本与原版**一字不差**。
- **经验容量速算公式与上限**：按经典的线性联想记忆信噪比缩放形式拟合（其中 $\alpha$ 为模型相关的经验常数，仅作工程速算参考，并非新数学定理），`2B` 与 `9B` 实测符合：
  $$\text{margin}(n) \approx \alpha \sqrt{\frac{d_{\text{inter}}}{n - 1}}, \qquad n_{\text{reliable}} \approx d_{\text{inter}} \cdot \left(\frac{\alpha}{2}\right)^2$$
  - **实测点**：`2B`（`inter=6144`，`α≈0.116` → 拟合约 `21` 条，实测 `16/16=100%`、`31/32=97%`）；`9B`（`inter=12288`，`α≈0.167` → 拟合约 `86` 条，实测 `62/64=97%`、`73/96=76%`）。
  - **按公式外推的理论可能性（未实测）**：`4B`（`inter=9216`）约 `45–65` 条；`27B/32B` 级稠密模型（`inter≈17k–25k`）单层外推约 `120–180` 条；若进一步引入显式键正交化，上限有望再扩约 `2–3×`（受实体激活有效子空间 `d90–d99` 约束，2B 实测 `d90=44`）。整体天花板在**数十至数百条**，而非百万条；海量检索请用 RAG，本工具专攻**零上下文开销的紧凑活跃工作记忆**。
- **为什么只改单层，而不在每一层上都做改动？**
  - **已实测（独立多层拆分）**：我们在 `2B` 上测过把 64 条拆到 4 层（`L6, L10, L14, L18`，每层 16 条）顺序独立写入，总召回仅 **`48/64 (75%)`**，相比单层写 64 条的 **`45/64 (70%)`** 几乎没有翻倍——因为后层写入会覆盖/干扰前层写入残差流中的信号。
  - **尚未测试（开放方向）**：**多层联合优化**（像 MEMIT 那样在同一个损失下同时求解多层 `V`）尚未在本工具中实测。同时需要注意显存约束：在 8GB 消费卡的 4-bit 模式下，如果把全部 32 层都拆成 `bf16` 并反传回第 0 层，会直接失去单层孤岛的显存优势；但在 16GB–24GB+ 显卡上联合优化相邻 2–4 层仍是值得继续探索的方向。
- **反向传播开销**：自由自然语言短句写入依赖从写入层到输出层的后半程反向传播，因此受微批大小与后半段激活显存约束。

---

## 安装与快速上手

```bash
git clone https://github.com/Lanyangzhi/weight-island.git
cd weight-island
pip install -e ".[quant]"
```

### 1. 最小事实写入示例

```bash
python examples/quickstart_fact_edit.py --model-dir /path/to/Qwen3.5-4B
```

### 2. 配套中文 RPG 游戏 NPC Demo（「阿青」）

运行完整 4 关盲测（8 条自然语言短句 + 同尾字「王妈/李妈/刘妈」与陌生对照「陈妈」+ 双向反转 + 中文 PPL）：

```bash
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --eval
```

启动终端交互聊天（支持实时 `/remember <实体名> <任意一句话>` 热写入）：

```bash
python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --chat
```

### 3. 秩-1 全局声望先验偏移 Demo（零反向先验 + 个体特例覆盖）

```bash
python examples/global_prior_shift_demo.py --model-dir /path/to/Qwen3.5-4B
```

### 4. 复现容量与子空间基准

```bash
python benchmarks/hw_check.py
python -m benchmarks.capacity_sweep --model-dir /path/to/Qwen3.5-2B-Base --ks 8,16,32,64 --bf16
python -m benchmarks.subspace_rank --model-dir /path/to/Qwen3.5-2B-Base --bf16
```

---

## 主要贡献者

本项目为 **Auto Research** 项目，主要贡献者如下：

- **Gemini 4 Argon & Neon** — 架构设计、算法审计、前缀缓存重构与文档编写
- **GPT 6.2 Astra (family)** — 岭回归建键与权重空间写入方法设计、缩放规律探针
- **DeepSeek v4.1 Flash** — 本地 GPU 工程实现、Windows / ROCm 排坑与全量基准实测

---

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
