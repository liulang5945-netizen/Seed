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

当前活跃研究主线是 **`taiji-native-event-graph-v8`（`TaijiEventGraphV8`，[DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md)）自含原生事件图架构**（以冻结的 `v7` 为对照组，零补丁自含抽取并从零训练），核心实现位于 [`taiji/v8/`](taiji/v8/)（[model.py](taiji/v8/model.py)、[event_core.py](taiji/v8/event_core.py)、[growth_controller.py](taiji/v8/growth_controller.py)、[homeostasis.py](taiji/v8/homeostasis.py)、[analytic_seed.py](taiji/v8/analytic_seed.py)）：

- **自含多尺度事件图与 DeltaNet 混合表达面**：继承 V5 五算子连续时间内核（22 条运行时规则全对齐）、3D 向量化事件群（`taus = [0.1, 1.0, 10.0, 100.0]`）＋独立旁路 `W_w`、`CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet` 混合表达层，以及 `d_ref` 锚定缩放、Matryoshka 前缀能量对齐与零开销 autograd `dL/dg_k` 连续稳态门。
- **Theorem-1 P 侧信用反对称分裂、抗拥挤 `d_p` 与三态 `merge_dval` 生命周期**：唯一微单元生长算子 `grow_units_split_p_` 在奇偶滞后信用方向 `M_eff` 上结合广义 Rayleigh 商抗拥挤白化（`twin_dp_crowding_beta=2.0`）分裂出对称孪生对（`W_out`/`P` 对半、精确零前向扰动、R 侧继承 `(½m, ¼v)`、局部 `3×` 助推），配合活跃切片边界合页 `P` 余弦去相关正则（`compute_event_core_p_decorr_loss`，R2 下默认 `weight=1e-3 / margin=0.25`）与批级配对 `merge_dval` / `M34` 无损回并（支持 `keep`、`defer` 免剪保护、`graduate_neutral` 共训毕业及 `merge`/`merge_undiff` 时让位宏观轴）。
- **语料直构 Stage-A 闭式种子与 R2 优化作用量统一协议（`--r2-protocol`）**：[analytic_seed.py](taiji/v8/analytic_seed.py)（`build_v8_corpus_seed_model`）直接基于去噪多滞后 Hellinger 与多尺度 patch Hankel CCA 谱零预设推导紧凑小拓扑并纯前向构造低冗余初始权重；R2 默认启用 `--corpus-seed`，以优化作用量 $\Lambda=\sum\eta_{\text{eff}}$ 统一节拍（开放平台门限 `0.030/0.025/0.10`）、连续 `0~1` `homing` 软归位与比例软回弹稳态门（`min_gate_tol=0.03`）、自适应地板一阶死单元退避修剪、真实容量上限门控与前后向等价 CPU/GPU 吞吐优化。
- **对照组、全代际档案与前代兼容性**：`taiji/v7`（阶段一 R3 跑至 `step=58,081`，`best_v7.pt val=1.3299 / 1.9187 bpb`）冻结作为平行对照臂；早期 [taiji/event_graph_v6.py](taiji/event_graph_v6.py)、[event_graph_v5.py](taiji/event_graph_v5.py)、`v4` 与 `TSK-v8` 保留为前代与兼容路径（详见[全代际设计档案 V0–V8](plans/reference/designs/README.md)与[代码 Wiki](TAIJI_CODE_WIKI.md)）。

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

### 训练或加载当前 v8 事件图（与兼容 v6 路径）

本地/云端 checkpoint 与二进制语料存放在 Git 之外的 `data/` 目录。使用 Python 3.12+ 与 PyTorch：

```bash
# V8 阶段一 R2 统一协议冷启（语料直构紧凑小种子 + Λ 作用量时钟 + 自适应一阶死单元退避修剪 + 容量上限门控）
python -m scripts.training.train_v8_stage1 --r2-protocol --enable-equal-prune --train-bin data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin --val-bin data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin --out-dir data/v8_stage1_r2
```

```python
import torch
from taiji.v8 import TaijiEventGraphV8

ck = torch.load("data/v8_stage1_r1/best_v8.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")
```

```powershell
# 兼容路径：前代 v6 阶段一本地继续与能力评测
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode continue -ContinueLrSchedule -Steps 14800 -MaxHours 3 -GrowMaxParams 20000000
```

以上均为有状态字节级事件图研究入口，不是已通过通用对话验收的聊天模型。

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

截至 **2026-12-18**，项目主线已完成 `v5 → v6 → v7` 阶段一冻结收束与 V8 R1 完整曲线，建立[全代际架构设计档案（V0–V8）与同步规约](plans/reference/designs/README.md)，并将 **`taiji/v8/` 推进至 `v1.10 / R49`（六轴宏观均衡、扩窗平滑解冻、跨事件对齐与 `world_up` 唤醒、防切除死循环、Colab L4 交接加固与首轮 `4.84M` 真卡实训收官）**（[DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md)、[CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md) §9）：

- **`v5` → `v6` → `v7` 对照基线冻结（`2026-12-04 – 2026-12-13`）**：`v6_seed_small` 首次完成零扰动 `bus_dim 192→224` 生长并收至 `val_v9_16x8x512=1.8633 bpb`；`taiji/v7` 经 R1/R2/R3 跑满 `step=58,081`（`best_v7.pt` @57,881 `val=1.3299 / 1.9187 bpb`，`9.20M` 参，宏观四次生长均留存、微单元零初始化 cohort 留存 `0/201=0.0%`）后冻结归档，与 `v8` 彻底切割。
- **`v8` R1 完整收官与 CPU/GPU 无损吞吐加速（`2026-12-13 – 2026-12-14`）**：A0 四臂验证在梯度层直接测得 `v7_split_R`（`SNR_a=-0.095`）与 `v8_split_P_lr`（`SNR_a=+0.452`）的锁芯差异；R1 自由曲线（`data/v8_stage1_r1/`）以 `step=58,081` 完赛收于 `val=1.3377 / 1.9298 bpb`（`best=1.3374 @57.2k`，`6.72M` 参较 V7 R3 少 `-27%`，6 生长 + 7 修剪，完整实测五通道孪生生命周期）。无损吞吐优化在本机 4 线程 CPU 上实测提升 `R2_1.2M` **`+41.0% (1.41×)`**（`10,664.8→15,040.8 bps`）、`R1_6.4M` **`+43.0% (1.43×)`**（`3,044.0→4,351.6 bps`）（`test_v8_throughput_parity_20261213.py`；CUDA fused/TF32/`compile` 路径完成代码校验与单测）。
- **语料直构紧凑小种子、本地 R2–R4 收官与 Colab L4 首轮 `v10` 突破（`2026-12-13 – 2026-12-18`）**：[analytic_seed.py](taiji/v8/analytic_seed.py) 在 `v9` 中文上直接推导 `1.21M` 小种子（Step 0 `2.9820 / 4.3022 bpb` vs 随机 `5.5940 / 8.0704`）。合入 R2–R48 升级与 R49 Colab L4 交接加固（`2a0b84127`，10 套 V8 回归共 **`79` 项**全绿）后：本地零泄漏 `v9_clean` Round 4 收于 `3.66M @231,845`（`val_v9_clean=1.7935 bpb`、`val_v9_old=1.7198`、`val_v7=2.2099`）；随后上 Colab L4（`B=64, L=1024, bf16+tf32`）切入全局去重 `v10` 课程语料并推至 **`4.84M @260,160`**（`data/v8_stage1_l4_v10/best_v8.pt`，当前主线首选底座），自然完成 3 轴有效生长（`bus_dim 160→192`、`units 176→182` 全分化毕业、`window 64→96`，0 罚分 0 锁轴），独立评测确认 `val_v10` 从零样本 `2.1286` 大降至 **`1.8244 bpb`**（`seq 128→1024` 单调降至 `1.7482`），`val_v7=2.1769` / `val_v9_old=1.7171` 再创新低、`val_v9_clean=1.8043` 基本守住，`copy gap_147` 翻倍至 **`+0.6866`** 且 `gap_363/507` 首次全正（`+0.1379/+0.0927`），`evidence cross_topic=0.7802`、`world_pred v9 mse` 砍半至 `0.0267`；因果消融实锤 `bus_head[5]→0` 退化 `+0.1831 CE (+0.2642 bpb)`、`window_tail(64→96)→0` 致 `gap_147` 崩跌 `-0.4914 bpb`、`serial_stage[3]@0.3438` 呈 `+0.0252@0 / +0.0728@1` 更深内点最优，182 单元无饱和（`tanh'=0.802–0.882`）。二阶段 6k 步 `route_a` A/B 对照（`@266,215`）证实 ~10% 真实干净代码可再降 `python_code` `-0.4540` 至 `1.7010`，但旧底包 + 30% 固定模板算术连刷 2 轮引发 `val_v10` 遗忘（`1.8804`）与 `math_logic` 模板过拟合（`2.0205`），故主线保留 `260k` `v10` 底座；依据 R47 裁决，阶段 B 以纵向破顶、因果真承重与全器官同步成长为主判据。
- **历史有界主线（`N31–N37`）与 `v4 / N38–N39` 谱系沉淀**：前期有界范围确认（`N31–N37`）、[N36 交付接管包](plans/reference/CLOSEOUT-N36_20261126.md)（`5/5`）、[N37 运营状态机](plans/reference/CLOSEOUT-N37_20261126.md)（`6/6`）、`N38` v4 L4 快照与 `N39` 运行时桥接代码完整保留用于回归对照（[N39–N42 路线](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)）。

开放词表通用中文对话、稳定多步算术/逻辑推理、超越 `1024` 字节训练窗口的超长上下文泛化、真实多模态/真机控制、更大参数规模（`10M–20M+` / `bus_dim 224+`）下的 `v8` 阶段 B 续进验证（同参数预分配对照臂按 R47 降为可选效率参考）及完整自主发展仍**未确认**；尚需在后续阶段完成去模板干净代码混入 / 离线字节软标签蒸馏、更大规模阶段 B 推进及阶段二/三闭环验证。历史边界与完整演化账本见 [DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md)、[全代际设计档案（V0–V8）](plans/reference/designs/README.md)、[CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md) 与 [CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md)。

## 进一步了解

- [项目站点](https://taij-seed-liulang.traesite.cn/)：态极与 Seed 架构原理与真实源码地图交互概览。
- [项目地图](docs/README.md)：按目的查找文档。
- [核心需求](plans/active/TAIJI_CORE_REQUIREMENTS.md)：长期目标与设计原则。
- [架构设计](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md)：认知组件及其合同。
- [全代际架构设计档案（V0–V8）](plans/reference/designs/README.md)：历代设计存档索引与每次改动同步维护硬规约。
- [V8 设计定稿（v1.10）](plans/reference/DESIGN-TAIJI-V8_20261212.md)：`taiji/v8/` 架构原理、红队验证与 R2 协议。
- [活动计划](plans/active/PLAN_INDEX.md)与[研究报告](reports/README.md)：当前工作和实验证据。
- [2026-12-11 算法演进总账](plans/reference/CONSOLIDATION_20261211.md)：`v6 → v7 → v8` 完整实验台账与开放风险。
- [目录规范](docs/FOLDER_STRUCTURE_RULES.md)与[仓库卫生规则](docs/REPO_HYGIENE_RULES.md)：贡献和产物的存放约定。

## 许可证

[Apache License 2.0](LICENSE)。
