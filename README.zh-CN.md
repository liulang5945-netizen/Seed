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

当前研究主线是 **`taiji-native-byte-group-v4` 原生字节组骨干**，实现见 [native_cognitive_backbone.py](taiji/native_cognitive_backbone.py)：

- **字节编码与生成**：原始 UTF-8 字节输入（259 个基础符号）、三层因果卷积、每 4 字节一个 patch；结合前一 patch 上下文与当前字节特征，输出 257 类下一字节分布，并约束生成结果为合法 UTF-8。
- **分层持久状态**：默认两阶段、六个不同时间尺度的神经群，输入条件化门控与低秩递归；层间使用 [RoPE 窗口工作注意力](taiji/native_working_attention.py) 和 SwiGLU 残差变换，而非标准 Transformer 层堆叠。
- **快记忆与原文复制**：逐 patch 的 Delta 误差修正快记忆、范数约束与逐字节读取，以及 U2 §7 生成/复制头；通用 FP1/KKT 求解器另保留在 [u2_operators.py](taiji/u2_operators.py)，不是 v4 热路径每步调用的求解器。
- **继承式生长**：SVD 信用方向、中性单元出生、五态生命周期与 [影子生长验证](taiji/native_growth_controller.py)；出生中性、适应后保持和生长净收益分别检验，工程触发器不等于已学得的自主成长。

[TaijiNativeRuntime](taiji/native_runtime.py) 托管骨干和持续状态，并接入条件价值头、九态外部行动台账与五平面反馈治理；真实反馈学习和联合决策闭环仍在推进。早期 `TSK-v8` 保留为兼容路径，默认 `Seed()` 仍使用该适配器；[代码 Wiki](TAIJI_CODE_WIKI.md)主要记录这条历史路径，不是当前 v4 的完整规格。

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

### 加载当前 v4 骨干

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

截至 **2026-12-02**，**`N38` 云端预训练与 `N39` 运行时配套工程并行推进**；当前队首为 `N39.1.01`，后续顺序为 `N39 → N40 → N41 → N42`，见 [主线总纲 §0.3′](plans/MAINLINE.md) 与 [N39–N42 路线](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)。

- **有界主线已收口（`N31–N37`）**：范围仍为 `bounded_closed_vocab_and_multimodule_v1`；包括百会话多模块耐久、封闭词表中文指代、合成物理因果迁移、可信度学习及不确定性校准，`N35.1.91` 为 8/9 门、3/3 种子通过的有界部分确认，不代表完整认知能力。
- **有界交付与运营（`N36 / N37`）**：[接管包](plans/reference/CLOSEOUT-N36_20261126.md) `D1..D5` 5/5 过，[运营状态机](plans/reference/CLOSEOUT-N37_20261126.md) `O1..O6` 6/6 过；这些历史范围的结果不自动转移为 v4 的能力证明。
- **`N38` 原生 v4 预训练**：已归位的 L4 checkpoint 快照为 `opt_step=3750`、`22,693,675` 参数，含两次 SVD 单元生长；保留集 `val_bpb=1.6708`、独立清洗验证集 `bpb=1.7866`（[基线记录](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md#0-衔接基线n38-当前资产与约束)），不是实时云端进度或通用对话评分。[训练入口](scripts/training/n38_2_02_pretrain_native_zh.py)支持连续状态、截断反向传播、AdamW、混合精度、预取与 CUDA Graph；Transformer 仅保留为外部对照。
- **`N39` 算法与运行时闭环**：已加入训练 checkpoint 加载、身份/逻辑时间保存恢复、热替换及 `Seed.open_native_runtime()` 托管入口，并有[桥接回归测试](tests/test_n39_1_01_native_runtime_bridge_20261202.py)；真实反馈驱动的在线学习、快慢巩固、价值联合训练/校准和非文本观测接入仍待推进，未宣称整个阶段完成。
- **语料配套**：[预算实测](plans/reference/CORPUS-BUDGET_20261202.md)记录策展集 361 万条、14.48 GB 文本 UTF-8 字节，其中工具转录约占 76.6%，须与自然文本预训练料分账；已加入 Ultra-FineWeb 下载/筛选工具，[单分片试导入](reports/ultrafineweb_import_20261202.json)保留 91,336 条，不等于这些新增语料已训练进当前权重。
- **后续规划**：`N40` 持续活动与清醒–睡眠巩固、`N41` 快慢反射弧、`N42` 新基底热替换后的联合确认，均按路线逐阶段验证，不作为现有能力发布。

开放词表通用中文对话、真实多模态/真机控制、24 小时现场运行及完整自主发展仍**未确认**；上述主线接续保持 **`check` / `final` 零读取**，工程接口、局部测试和预训练指标不替代能力验收。历史阶段边界见 [CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md)。

## 进一步了解

- [项目站点](https://taij-seed-liulang.traesite.cn/)：态极与 Seed 架构原理与真实源码地图交互概览。
- [项目地图](docs/README.md)：按目的查找文档。
- [核心需求](plans/active/TAIJI_CORE_REQUIREMENTS.md)：长期目标与设计原则。
- [架构设计](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md)：认知组件及其合同。
- [活动计划](plans/active/PLAN_INDEX.md)与[研究报告](reports/README.md)：当前工作和实验证据。
- [目录规范](docs/FOLDER_STRUCTURE_RULES.md)与[仓库卫生规则](docs/REPO_HYGIENE_RULES.md)：贡献和产物的存放约定。

## 许可证

[Apache License 2.0](LICENSE)。
