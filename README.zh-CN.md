# Seed — 态极（Taiji）在线自生长字节级架构运行时

[English](README.md) · [项目主页](https://taij-seed-liulang.traesite.cn/) · [V8 设计文档](plans/reference/DESIGN-TAIJI-V8_20261212.md) · [文档地图](docs/README.md) · [参与贡献](CONTRIBUTING.md)

**态极（Taiji）** 是本项目正在研发的原生认知模型：一个从零构建、无分词器的**字节级神经网络架构**，将多时间尺度连续时间事件图、Chunkwise-WY GatedDeltaNet 与**训练中在线动态结构生长**结合在一起。**Seed** 提供围绕该模型的运行时、训练协议、因果评测套件与交互接口。

与每次扩大规模都推倒重训一个固定静态模型不同，态极探索的是：**单一个体能否在持续训练中像“成长型生命体”一样在线扩增异构容量**（总线宽度、事件组单元、工作记忆窗口、串行深度），在保留既有记忆的同时，让新长出的结构真正承重并突破上一阶段的规模上限。

![态极 V8 260k 因果消融验证](design/v8_260k_causal_ablation.svg)

## 547k 主线发布：持续在线生长至 8.35M

从零反向传播的语料解析种子（**1.21M** 参数）出发，单一连续谱系（`taiji/v8`）历经本地 CPU 训练（**3.66M** @ `231,845` 步）、Colab L4 续训（**4.84M** @ `260,160` 步）、Colab T4（`v12.1` 均衡中文续训）以及魔搭 A10/ROCm Stage 3 冷却，自然生长至 **8.35M**（`8,352,068` 参数 @ `547,217` 步，`best_v8.pt`）：期间累计完成 **50 次在线结构生长**（覆盖 7 个轴：`units: 29, expr_layer: 4, serial_stage: 4, bus_dim: 4, window: 3, evidence_head: 4, cog_dim: 2`），**0 轴锁定**（`axis_ineffective.evidence_head = 1`）。

- **当前拓扑（`8,352,068` 参数 @ `547,217`）**：`d_model = 224`（`7` 头 × `32`，`d_ref = 224.0`），`d_cog = 112`，`group_units = [31, 45, 55, 71]`（共 `202` 单元），`n_serial_stages = 5`（`gates = [1.0, 1.0, 1.0, 1.0, 0.6776]`），`n_expr_layers = 5`，`n_evidence_heads = 3`，`work_buffer_cap = 128`（`window_tail_start = 96`，`window_tail_gate = 1.0`）。

### 6 标尺基准读数（`best_v8.pt`，`8.35M @ 547,217`）

- **验证集 BPB**：`val_primary (v12.1) = 1.8218`（`seq 128→256→512→1024: 2.0311 → 1.9104 → 1.8401 → 1.7919`），`val_v12 = 1.8442`，`val_v11 = 1.8383`，`val_v10 = 1.7042`（较 `260k` 的 `1.8244` 下降 `-0.1202`），`val_v9_clean = 1.8118`（`seq 128→1024: 2.0649 → 1.9772 → 1.9083 → 1.8275`），`val_v7 = 2.1334`（较 `260k` 的 `2.1769` 下降 `-0.0435`）。
- **上下文精确复制增益（BPB）**：`gap_75 = +0.8375`，`gap_147 = +0.7035`，`gap_219 = +0.6733`（窗口扩至 `128` 后较 `260k` 的 `+0.1880` 跃升 `+0.4853`）。
- **6 领域探针（BPB）**：`modern_zh = 1.3011`，`qa_dialogue = 1.8563`，`math_logic = 1.3760`，`python_code = 0.7075`，`english = 1.3894`，`classical_zh = 2.5174`。
- **子系统读数**：证据检索 `cross_topic_margin = 0.5688`（`discrimination_margin = 0.2138`）；世界预测 `cos_next = 0.8718`（`mse_next = 0.00681`，`mse_copy_u0 = 0.00454`）。

## 历史 260k 里程碑：在线生长的因果消融验证

在早期的 **4.84M** 里程碑（`4,836,336` 参数 @ `260,160` 步，历史归档 Release [`v8-260k-4.84m`](https://github.com/liulang5945-netizen/Seed/releases/tag/v8-260k-4.84m)）上，期间完成 **3 次在线结构生长**（`bus_dim: 160→192`、`group_units: 176→182`、`work_buffer_cap: 64→96`），**0 次无效罚分 / 0 轴锁定**，且 **182/182 全部单元保持未饱和**（`mean tanh' = 0.802–0.882`）。

### 归档 `260k` 检查点（`4.84M @ 260,160`）核心因果消融

| 消融操作 | 改动内容 | `val_v10` ΔBPB | `val_v9_clean` ΔBPB | 功能实测影响 |
| --- | --- | ---: | ---: | --- |
| `bus_head[5] → 0` | 置零新长出的第 6 个总线头（`160→192`） | **+0.2642** | **+0.2195** | 证实新长出的总线宽度承担核心语言负载 |
| `window_tail (64→96) → 0` | 截断新扩出的工作记忆尾部窗口 | +0.0052 | +0.0044 | **`gap_147` 精确复制增益由 `+0.6866` 骤降至 `+0.1952`（`-71.6%`）** |
| `expr_layer[3] → 0` | 置零第 4 层 GatedDeltaNet 表达层 | **+0.4567** | **+0.3128** | 证实顶层表达平面高度承重 |
| `serial_stage[3] → 0 / 1` | 扰动学到的门控值（`0.3438`） | +0.0364 / +0.1051 | +0.0250 / +0.1018 | 双向扰动均变差，处于严格内部最优点 |

### 归档 `260k` 基准读数（`4.84M @ 260,160`）

- **验证集 BPB**：`val_v10 = 1.8244`（`seq 128→1024: 1.9841 → 1.8083 → 1.7528 → 1.7482`），`val_v9_clean = 1.8043`，`val_v9_old = 1.7171`，`val_v7 = 2.1769`。
- **上下文精确复制增益（BPB）**：`gap_75 = +0.6913`，`gap_147 = +0.6866`，`gap_219 = +0.1880`，`gap_363 = +0.1379`，`gap_507 = +0.0927`。
- **子系统读数**：证据检索 `cross_topic_margin = 0.7802`（`discrimination_margin = 0.2137`）；`val_v9_clean` 世界预测 `mean32_cos_z = 0.9206`（`mse = 0.02667`）。

### 踩坑记录（近期反面实证）

在 `260k` 基础上进行的 6,056 步 `Route A` 隔离微调（`@266,215`）证实：混入约 10% 干净代码可将 `python_code` 探针 BPB 大幅压低 **`-0.4540`**（`2.1550 → 1.7010`），但重复摄入模板化合成算术题导致严重的模板过拟合（`math_logic` BPB 从 `1.4821` 恶化至 `2.0205`）并引起 `val_v10` 遗忘（`1.8244 → 1.8804`）。因此后续 `v11`/`v12.1` 扩训语料彻底清除了模板化合成算术数据。

## 设计理念与明确的非目标（Non-Goals）

- **单一个体持续演进，而非固定终点省算力**：主流模型生长研究（如 Gstack）瞄准的是固定目标规模下的预训练 FLOPs 提速；态极刻意**不以“比静态大初始化从零训练更省算力”为目标**，核心验证的是单一个体在不重启、不丢弃记忆的前提下，能否持续长出新容量并突破上一阶段的表达上限。
- **当前能力边界**：`8.35M` 字节级权重是用于研究在线结构生长与多时间尺度动力学的研究型检查点，**不是**可用的通用对话模型。开放域中文对话、稳定多步推理、超出 `1024` 字节窗口的长程泛化，以及跨数量级生长（`10M–30M+`）仍在进行中。

## 快速开始（1 分钟复现评测）

环境要求：**Python 3.12+** 与 **PyTorch**。

```bash
git clone https://github.com/liulang5945-netizen/Seed.git
cd Seed
python -m pip install -e ".[dev]"
python -m pytest tests/seed/test_project_identity.py -q
```

### 1. 下载并复现 `547k`（`8.35M`）公开发布权重

从 [`v8-547k-8.35m` GitHub Release](https://github.com/liulang5945-netizen/Seed/releases/tag/v8-547k-8.35m) 下载 `best_v8.pt`（`90.09 MiB` / `94.46 MB`），无需私有训练语料即可直接在 CPU 上运行内置的复制增益、6 领域探针、证据检索与字节级生成评测：

```bash
mkdir -p data/v8_stage1_ms_s3_cool
curl -L -o data/v8_stage1_ms_s3_cool/best_v8.pt \
  https://github.com/liulang5945-netizen/Seed/releases/download/v8-547k-8.35m/best_v8.pt

python -m scripts.training.eval_v8_capability_suite \
  --ckpt data/v8_stage1_ms_s3_cool/best_v8.pt \
  --seed 42
```

### 2. 在 Python 中加载 `TaijiEventGraphV8`

```python
import torch
from taiji.v8 import TaijiEventGraphV8

ck = torch.load("data/v8_stage1_ms_s3_cool/best_v8.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu").eval()
print(model.topology_summary())
```

### 3. 从零启动 V8 Stage-1 在线生长训练

```bash
python -m scripts.training.train_v8_stage1 \
  --r2-protocol \
  --enable-equal-prune \
  --train-bin path/to/train.bin \
  --val-bin path/to/val.bin \
  --out-dir data/v8_stage1_run
```

## 核心架构速览（`taiji/v8/`）

当前活跃主线集中在 [`taiji/v8/`](taiji/v8/) 目录：

- **多时间尺度事件图（[`event_core.py`](taiji/v8/event_core.py)）**：4 个异构连续时间事件组（`taus = [0.1, 1.0, 10.0, 100.0]`）配合 `CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet` 表达平面，直接处理原始 UTF-8 字节流。
- **零扰动在线生长（[`growth_controller.py`](taiji/v8/growth_controller.py)）**：在训练过程中无缝扩展总线头（`d_model`）、事件组单元（P 侧反对称分裂 + 抗拥挤白化 + 孪生毕业/无损合并生命周期）、工作记忆窗口与串行阶段，并自动承接优化器状态。
- **语料解析种子（[`analytic_seed.py`](taiji/v8/analytic_seed.py)）**：在 step 0 之前直接由语料多滞后谱构造未饱和初始拓扑（初始 `val = 4.30 bpb`，显著低于随机初始化的 `8.07 bpb`）。
- **稳态与作用量时钟（[`homeostasis.py`](taiji/v8/homeostasis.py)）**：以累计优化作用量（$\Lambda = \sum \eta_{\text{eff}}$）统一调度生长、剪枝与评测节奏，配合零额外开销的 `dL/dg_k` 稳态门控。

完整数学推导、红队证明与 V0–V8 演进记录见 [DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md) 与 [历代设计档案](plans/reference/designs/README.md)。

## 仓库目录导览

| 路径 | 职责 |
| --- | --- |
| [`taiji/v8/`](taiji/v8/) | **当前活跃核心**：自包含 V8 模型、事件核、生长控制器、稳态与解析种子 |
| [`scripts/training/`](scripts/training/) | V8 Stage-1 训练脚本、能力与消融评测脚本、语料构建工具 |
| [`tests/`](tests/) | 单元测试、数值等价测试、身份契约与吞吐回归套件 |
| [`seed/`](seed/)、[`seed_platform/`](seed_platform/)、[`api/`](api/) | 运行时 API、持久化、谱系管理与后端服务 |
| [`taiji-harness/`](taiji-harness/) | TypeScript Web / 桌面客户端工作区 |
| [`plans/`](plans/)、[`reports/`](reports/)、[`docs/`](docs/) | 架构设计规范、阶段总账与工程纪律文档 |
| [`taiji/v7/`](taiji/v7/)、[`neuroplex/`](neuroplex/) | 冻结的 V7 对照臂与早期兼容基线代码 |

## 延伸阅读

- [项目主页](https://taij-seed-liulang.traesite.cn/)：态极与 Seed 架构交互总览。
- [V8 架构与 R2 规范](plans/reference/DESIGN-TAIJI-V8_20261212.md)：核心算子推导、红队验证与 R2 协议。
- [历代设计档案（V0–V8）](plans/reference/designs/README.md)：各代架构规格与演化脉络。
- [阶段总账（Consolidation）](plans/reference/CONSOLIDATION_20261211.md)：`v6 → v7 → v8` 基线与未决风险。
- [核心需求](plans/active/TAIJI_CORE_REQUIREMENTS.md) · [原生架构 V1](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md) · [代码百科](TAIJI_CODE_WIKI.md) · [文档地图](docs/README.md)。

## 许可证

[MIT + NO CLAUDE 协议（MITNC-1.0）](LICENSE)（源码可用，排除 Anthropic / Claude）。
