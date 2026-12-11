# Seed — 态极原生认知模型的运行时

[English](README.md) · [项目站点](https://taij-seed-liulang.traesite.cn/) · [项目地图](docs/README.md) · [贡献指南](CONTRIBUTING.md)

**态极（Taiji）是本项目正在研发的原生认知模型。** 它的架构研究如何让感知、记忆、世界模型、推理和行动协同工作，使模型在与环境交互中逐步发展。**Seed** 为态极提供运行时、实验工具、API 和产品界面。

项目的长期目标是让模型在多次交互之间延续知识和内部状态，从行动后果中学习，并在保留已有能力的同时获得新技能。这个仓库同时承载认知机制的实现，以及验证和使用这些机制所需的工程设施。

## Taiji 在探索什么

Taiji 的设计围绕五个相互关联的方向展开：

- **持续性**：保留内部状态，并根据新观察修订对世界的认识。
- **分工明确的记忆**：用工作记忆维持当前任务，用情景记忆保存经历，用语义记忆提取共同知识，用程序记忆积累技能。
- **专门化与协作**：让具有不同表征和学习规则的异质群体共同处理问题，并按任务、不确定性和资源预算选择计算路径。
- **从行动中学习**：把语言、工具和环境交互连接到可观察的结果，让真实反馈影响后续决策。
- **长期发展**：通过学习、重放、巩固和结构适应获得新能力，同时保持已有能力。这是研究目标，尚未被实验证明。

这些是正在研究的架构目标。当前实现包含实验内核和限定范围的原型，完整架构及通用对话能力仍有待实现和验证。[核心需求](plans/active/TAIJI_CORE_REQUIREMENTS.md)说明项目动机，[架构设计](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md)定义目标机制与接口。

## 项目如何组成

**Taiji 负责认知**：学习型表征、状态、记忆、目标、推理和行动选择。**Seed 负责承载**：进程、设备、数据集、实验、checkpoint 管理、API 和环境适配。**Taiji Harness 负责产品交互**：web 与桌面客户端、交互界面及打包分发。

目标交互闭环如下：

```text
观察输入 → 感知 → 状态、记忆与推理 → 行动
   ↑                                 │
   └──────── 环境反馈与学习 ──────────┘
```

当前活跃研究主线是 **`taiji-native-event-graph-v6`（`TaijiEventGraphV6`）原生事件图架构**，核心实现见 [event_graph_v6.py](taiji/event_graph_v6.py)、[event_v6_runtime.py](taiji/event_v6_runtime.py) 与 [v6_growth_controller.py](taiji/v6_growth_controller.py)：

- **共享加法事件总线与字节器官**：原始 UTF-8 字节输入（259 个基础符号）、因果卷积与 4 字节 patch，接入共享 `d_model` 加法总线，并用锚定 `d_ref` 的 `scale_floor_norm_v6` 消除 `v5` 中 `8d+5` 宽拼接瓶颈。
- **多尺度递归事件图与可扩展滑窗上下文**：四个时间常数分层事件群（`taus = [0.1, 1.0, 10.0, 100.0]`）、低秩递归、串联 SwiGLU 残差阶段（`serial_stages` / `expr_layers`）及可扩展工作记忆滑窗注意力（`work_buffer_cap`），配合支持作用域隔离、精确撤销与对象绑定的岭回归证据记忆。
- **抗噪五轴零扰动自然生长与等权修剪**：通过固定权重分半梯度相干探针（`_probe_fixed_weight_coherence_v6`）过滤步间噪声，按由轻到重顺序（`units → rec_rank → serial_stage / expr_layer → bus_dim → window / evidence_head`）在线零扰动按需生长，并配套局部轴防跨级门控、无效生长熔断器与基于 Taylor EMA 的等权修剪（验证回退自动回滚）。
- **22 条运行时合同全对齐**：[V6SubjectSession](taiji/event_v6_runtime.py) 完整对齐 §41.16 持久化状态、证据溯源、依赖传播与跨事件微步语义；早期 `taiji-native-event-graph-v5`（[event_graph_v5.py](taiji/event_graph_v5.py)）、`taiji-native-byte-group-v4`（[native_cognitive_backbone.py](taiji/native_cognitive_backbone.py)）与 `TSK-v8` 保留为前代与兼容路径（历史文档见 [代码 Wiki](TAIJI_CODE_WIKI.md)）。

## 仓库里有什么

| 位置 | 用途 |
| --- | --- |
| [`taiji/`](taiji/) | 原生认知机制与研究原型 |
| [`seed/`](seed/)、[`seed_platform/`](seed_platform/) | Python API、运行时服务、持久化与谱系管理 |
| [`api/`](api/) | 产品集成所用的后端接口 |
| [`taiji-harness/`](taiji-harness/) | 独立 TypeScript workspace 中的 web 与桌面客户端 |
| [`scripts/`](scripts/)、[`instruments/`](instruments/)、[`tests/`](tests/) | 实验执行器、测量工具与验证 |
| [`plans/`](plans/)、[`reports/`](reports/) | 研究设计、决策与实验证据 |
| [`docs/`](docs/)、[`design/`](design/) | 开发文档与视觉资产 |
| [`neuroplex/`](neuroplex/) | 冻结的历史对照与兼容代码 |

## 快速开始

在仓库根目录执行以下命令，需要 **Python 3.12+**。基础包依赖 PyTorch；客户端有独立的安装流程。

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/seed/test_project_identity.py -q
```

### 训练、评测或加载当前 v6 事件图

本地/云端 checkpoint 与二进制语料存放在 Git 之外的 `data/` 目录。使用 Python 3.12+ 与 PyTorch：

```powershell
# 本地 Windows CPU 阶段一退火蒸馏 / 无缝续训 / 四支柱能力评测
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode continue -ContinueLrSchedule -Steps 14800 -MaxHours 3 -GrowMaxParams 20000000
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode eval -UseBest
```

```python
import torch
from taiji.event_graph_v6 import TaijiEventGraphV6
from taiji.event_v6_runtime import V6SubjectSession

ck = torch.load("data/v6_stage1_local/best_v6.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV6.from_capsule(ck["capsule"], device="cpu")
session = V6SubjectSession(model)
reply = session.feed_text_stream("清晨的阳光洒在湖面上，", max_new_bytes=64)
print(reply["generated_text"])
```

这是有状态字节级事件图研究入口，不是已通过通用对话验收的聊天模型。

### 兼容路径：加载早期 v4 骨干

需要先准备本地 v4 训练 checkpoint；模型权重和训练语料不随 Git 仓库分发。下面的路径对应当前 L4 权重归位位置，也可以替换为自己的同类 checkpoint：

```python
from seed import Seed

runtime = Seed.open_native_runtime(
    "data/n38_native_zh_v4_l4/checkpoints/best.pt",
    state_dir="data/native_runtime",
    device="cpu",
)
response = runtime.observe_and_respond("清晨的阳光洒在湖面上，", max_new_bytes=64)
print(response["text"])
runtime.save("data/native_runtime/runtime.pt")
```

这是有状态字节续写入口，不是已确认的通用聊天模型。运行时另提供 `hot_swap_backbone_checkpoint()` 接口，用于同谱系兼容拓扑的权重换入；新权重的能力与状态语义保持仍需验证。

### 兼容路径与服务

下面的小型 Python 示例使用默认 `Seed()` 的早期 TSK-v8 路径，展示字节学习与内存中的 checkpoint 恢复，而非训练上述 v4 骨干：

```python
from seed import Seed

model = Seed()
model.learn_bytes(b"abcdabcdabcdabcd", epochs=200)
checkpoint = model.checkpoint()
restored = Seed.from_checkpoint(checkpoint)
print(restored.generate(b"a", length=8))
```

这是一个小型研究示例，展示的是字节学习接口，不能据此推断通用语言理解能力。

开发后端时：

```bash
python -m pip install -e ".[dev,legacy]"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

使用有界 `N36 / N37` 交付运行时与 `§15` 运营状态机 CLI：

```bash
python scripts/taiji_n36_takeover.py build --bundle-dir ./taiji_bundle --seed 6801
python scripts/taiji_n36_takeover.py chat --bundle-dir ./taiji_bundle --utterance "请把红色杯子放到桌上。"
python scripts/taiji_n37_ops.py init-ops --bundle-dir ./taiji_bundle --initial-state Qualified
```

客户端安装与构建见 [Taiji Harness 贡献指南](taiji-harness/CONTRIBUTING.md)。开发检查和贡献方式见 [Seed 贡献指南](CONTRIBUTING.md)。

## 近期成果

截至 **2026-12-11**，项目主线已从 `v4` / `N38–N39` 演进至 **`v5` 验证闭环、`v6` 真实多轴自主生长，以及正在进行的 `TaijiEventGraphV7` 模块化重写**（[distill_v5_to_v6_stage1.py](scripts/training/distill_v5_to_v6_stage1.py)、[eval_v6_capability_suite.py](scripts/training/eval_v6_capability_suite.py)；v7 位于 `taiji/v7` 包与 `distill_v6_to_v7_stage1.py`，尚未提交）：

- **`v5` 基线与在线等权修剪验证（`2026-12-04 – 2026-12-08`）**：Colab L4 上的 `v5_r11`（`20,836,059` 总参数 / 阶段一 `10,343,165` 活跃参数，跑至 `step=220,301`）跑通了在线等权单元修剪（`step=215,801` 从 `20,853,192` 精简至 `20,836,059` 而不损验证集），在 1.0B 字节 `v9` 课程语料（[build_v9_curriculum_zh_bin.py](scripts/training/build_v9_curriculum_zh_bin.py)）同口径验证集达到 `val_select=1.4307`（`2.0640 bpb`）。
- **`v6` 架构、22 条运行时对齐与 `v5 → v6` 退火蒸馏（`2026-12-08 – 2026-12-10`）**：去除 `v5` 的 `8d+5` 总线拼接瓶颈后，`8,078,173` 参数的 `v6_seed_small`（阶段一仅 `2,892,227` 活跃参数，不到 `v5_r11` 活跃参数的 1/3.5）在本地 CPU（`B=32, L=512`，前 3k 步退火蒸馏 + 纯 `v6` 续训）于 `step=50,200` 正式反超 `v5_r11`：`val_select=1.4028`（`2.0238 bpb`）、`val_v9_16x8x512=1.9325 bpb`、六大领域探针全线下降；V6+V5 全套共 `87` 项单测全部通过。
- **首次真实训练零扰动自然生长里程碑（`2026-12-10`）**：以固定权重分半梯度相干探针替代易受 AdamW 步间振荡影响的滑动 EMA 后，`8.08M` 的 `v6` 种子于 `step=64,000` 自主识别验证集确认平台期（`val_slope=-6.2e-5, t=-0.453, bus_coh=0.254`），在线触发零扰动全局总线扩宽 `bus_dim`（`d_model: 192 → 224`，参数 `8,078,173 → 10,785,277`）并无损迁移 AdamW 动量（迁移前后 `val: 1.3757 → 1.3758` 无抖动）；仅 1,200 步后即于 `step=65,200` 打破旧天花板跌至 `val_select=1.3723`（`1.9798 bpb`, `ctrl=1.3860`）。随后控制器微调为严格“由轻到重”升级链条（`units → rec_rank → serial_stage / expr_layer → bus_dim(step=16) → window / evidence_head`，`pressure_threshold=0.45`），已从 `step=65,200` 无缝恢复长训。
- **`v6` 首轮生长后的收束（`2026-12-10 – 2026-12-11`）**：续训到 `step=75,310` 触发 `10,800 s` 墙钟后**干净停止**，唯一一次零扰动 `bus_dim` 扩宽保留、未触发等权修剪。收尾 scorecard（`10,785,277` 参数）读数：`val_v9_16x8x512=1.8633 bpb`、上下文 `128/256/512 = 2.0573/2.0175/1.9599 bpb`、in-context 复制 `gap75 +0.6273 bpb`、世界预测 `cos_next=0.9342`、六域 `bpb` 为 `modern_zh 1.3837 / qa 1.9537 / math 1.6017 / python 2.2881 / english 1.7363 / classical 2.7335`。随后实现了**与修剪解耦的连续稳态自校准**（`g∈[0,1]` 连续门控、resting equilibrium 保留、零扰动物理切除冗余块）与**设备激活 profile**，尚未提交。
- **`v7` 模块化重写与阶段一蒸馏（`2026-12-10 – 2026-12-11`，在飞、未提交）**：认知拆到 `taiji/v7` 包——表达面改为 causal depthwise conv + gated-DeltaNet 递归、Matryoshka 弹性投影与**前缀能量守恒**、稳态 gate bank、Newey–West 生长检验、12 个运行时端口，以及同一权重上的临时**设备激活 profile**。表达后端基准选定 `gated_deltanet`（`v7_seed_224`，`6.08M` 参数，600 步上界语料 `val_v9=3.2646 bpb`、`305 ms/step`、无 NaN）。阶段一 `v6 → v7` 退火蒸馏跑至 `step=15,200`、两次等权修剪（`6,076,199 → 5,938,035` 参数），随后纯 `v7` 续训到 `step=12,800` 时进程退出（未落日志；续跑点 `latest_v7.pt` 已留）；`opt_step=11,800` 处 `val_v9=2.1066 bpb` 属**中间态读数，不是能力判词**。
- **历史有界主线（`N31–N37`）与 `v4 / N38–N39` 谱系沉淀**：前期有界范围确认（`N31–N37`）、[N36 交付接管包](plans/reference/CLOSEOUT-N36_20261126.md)（`5/5`）、[N37 运营状态机](plans/reference/CLOSEOUT-N37_20261126.md)（`6/6`）、`N38` v4 L4 快照（`22,693,675` 参数，`opt_step=3750`）与 `N39` 运行时桥接代码完整保留用于回归对照（[N39–N42 路线](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)）。

开放词表通用中文对话、稳定多步算术/逻辑推理、超越本地训练窗口的超长上下文泛化、真实多模态/真机控制及完整自主发展仍**未确认**；当前小容量阶段模型在局部推理与记忆提示上仍有贪心复读，尚需上云放大训练、多轮生长以及阶段二/三闭环训练验证。历史阶段边界见 [CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md)；`v6 → v7` 的账本状态、2026-12-10 质量基线与开放风险见 [CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md)。

## 进一步了解

- [项目站点](https://taij-seed-liulang.traesite.cn/)：态极与 Seed 架构原理与真实源码地图交互概览。
- [项目地图](docs/README.md)：按目的查找文档。
- [核心需求](plans/active/TAIJI_CORE_REQUIREMENTS.md)：长期目标与设计原则。
- [架构设计](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md)：认知组件及其合同。
- [活动计划](plans/active/PLAN_INDEX.md)与[研究报告](reports/README.md)：当前工作和实验证据。
- [2026-12-11 收束总账](plans/reference/CONSOLIDATION_20261211.md)：`v6` 收束、`v7` 开题与 2026-12-10 质量基线。
- [目录规范](docs/FOLDER_STRUCTURE_RULES.md)与[仓库卫生规则](docs/REPO_HYGIENE_RULES.md)：贡献和产物的存放约定。

## 许可证

[Apache License 2.0](LICENSE)。
