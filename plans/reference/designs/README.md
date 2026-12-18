# 态极（Taiji）全代际架构与算法设计总档案（V0–V8）

> **建立日期**：`2026-12-14`  
> **维护原则**：**每一代架构都必须保留独立、完整、与源码同步的设计存档；任何架构、算子、控制器或训练/评估协议改动，都必须同步更新对应代际设计档与本总索引。**

本目录为 `plans/reference/designs/`，作为态极（Taiji）历代演进脉络的**唯一集中式代际设计索引**，在不破坏既有冻结合同与历史报告原位身份（[plans/MAINLINE.md](../../MAINLINE.md)、[plans/reference/README.md](../README.md)）的前提下，为从底层基板到最新自含原生事件图提供清晰、可追溯、逐代衔接的设计存档。

---

## 一、代际总览表（V0 → V8）

| 代际 | 名称 / 定位 | Schema / 代码承载 | 状态 | 本目录存档 | 权威规范 / 总账 |
|---|---|---|---|---|---|
| **V0 (`TSK-v8`)** | 态极底层基板内核（3 皮层区 + 稀疏局部突触 + 情景场 + 字节马达，默认 `Seed()`） | `taiji-native-v7` / [taiji/fabric.py](../../../taiji/fabric.py)、[memory.py](../../../taiji/memory.py)、[sparse.py](../../../taiji/sparse.py) | 兼容保留（产品 3D 基座视图所指） | [V0 (TSK-v8)](DESIGN-TAIJI-V0_TSK_SUBSTRATE_ARCHIVE.md) | [TSK-v8 规范](../../archive/implementation/TAIJI_SUBSTRATE_KERNEL_V8_SPEC.md)、[代码 Wiki](../../../TAIJI_CODE_WIKI.md) |
| **V1** | 态极原生目标架构 v1（纠偏认知所有权、四类记忆与认知合同、P1/P2 关系门） | —（目标规范 + 纵切片适配器） | 目标规范 / 长期约束 | [V1 档案](DESIGN-TAIJI-V1_ARCHIVE.md) | [TAIJI_NATIVE_ARCHITECTURE_V1.md](../../active/TAIJI_NATIVE_ARCHITECTURE_V1.md) |
| **V2** | 继承式成长架构 v2（M4 复盘：慢父代 + 快状态 + 重放 + 零门影子 + 学得路由） | —（M4.R0–R12 路线重构） | 历史架构基准 | [V2 档案](DESIGN-TAIJI-V2_ARCHIVE.md) | [TAIJI_CONTINUAL_DEVELOPMENT_V2.md](../../active/architecture/TAIJI_CONTINUAL_DEVELOPMENT_V2.md) |
| **V3 / U2 / N31–N37** | 内容核心与神经单位路线（`new_core_v1–v3`、`u2` Route A/B、`selective_units`、`gru_rt` 交付） | `taiji-living-core-r021-v1` / [u2_neural_units.py](../../../taiji/u2_neural_units.py)、[u2_selective_units.py](../../../taiji/u2_selective_units.py)、[gru_rt.py](../../../taiji/gru_rt.py) | 已冻结收口（`≤N37` 有界交付） | [V3 / U2 档案](DESIGN-TAIJI-V3_U2_ARCHIVE.md) | [CONSOLIDATION_20261126.md](../CONSOLIDATION_20261126.md)、[DECISION-LEDGER](../DECISION-LEDGER_20261109.md) |
| **V4 (`N38–N44`)** | 开放中文原生字节组骨干（2×3 频带锁定群 + RoPE 工作缓冲 + Delta-KKT + 反射弧 + `N44` 全池修剪） | `taiji-native-byte-group-v4` / [native_cognitive_backbone.py](../../../taiji/native_cognitive_backbone.py) | 已完成探索收口（兼容权重保留） | [V4 档案](DESIGN-TAIJI-V4_ARCHIVE.md) | [MEMO-N38](../MEMO-N38-STAGE0-PREFLIGHT_20261126.md)、[PLAN-N39-N42](../PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)、[RESULT-N44-1-01](../RESULT-N44-1-01_FULL_POOL_UTILITY_PRUNING_20261203.md) |
| **V5 (`N45`)** | 五算子连续时间事件神经图（`op_flow / evidence_edit / event_jump / work_step / option_step` + 22 规则） | `taiji-native-event-graph-v5` / [event_graph_v5.py](../../../taiji/event_graph_v5.py)、[v5_pressure_growth.py](../../../taiji/v5_pressure_growth.py) | 数学底盘（被 V8 复用） | [V5 档案](DESIGN-TAIJI-V5_ARCHIVE.md) | [主稿 §41](../TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md#native-algorithm-v5)、[RESULT-V5-AUDIT22](../RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md) |
| **V6** | 命名加法事件总线 + `d_ref` 锚定缩放 + 五轴零扰动生长 + 连续稳态自校准与跨轴解锁 | `taiji-native-event-graph-v6` / [event_graph_v6.py](../../../taiji/event_graph_v6.py)、[v6_growth_controller.py](../../../taiji/v6_growth_controller.py)、[v6_self_calibration.py](../../../taiji/v6_self_calibration.py) | 阶段一收官（Stage-1 `1.8633 bpb`） | [V6 档案](DESIGN-TAIJI-V6_ARCHIVE.md) | [CONSOLIDATION_20261211.md](../CONSOLIDATION_20261211.md) §2–§3 |
| **V7 (`v7-frozen`)** | 3D 向量化事件群 + GatedDeltaNet 表达面 + Matryoshka + `dL/dg` 稳态门 + Newey–West 控制器 | `taiji-native-event-graph-v7` / [taiji/v7/](../../../taiji/v7/__init__.py) | **冻结对照组（`step=58,081`）** | [V7 档案](DESIGN-TAIJI-V7_ARCHIVE.md) | [CONSOLIDATION_20261211.md](../CONSOLIDATION_20261211.md) §4 & §9 |
| **V8（当前活跃主线）** | 自含净切 + Theorem-1 分裂 + 语料直构种子 + $\Lambda$ 时钟 + `0~1` 软校准 + 六轴均衡与 L4 扩展 | `taiji-native-event-graph-v7`（[taiji/v8/](../../../taiji/v8/__init__.py) 独立自含包，`TaijiEventGraphV8`） | **活跃研发（v1.10，R49，Colab L4 `4.84M` 实训与 3 轴自然生长收官）** | [V8 索引页](DESIGN-TAIJI-V8_CURRENT.md) | [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md)（v1.10 主规范） |

---

## 二、同名与谱系消歧（读档必看）

1. **`TSK-v8`（基板内核 `taiji/fabric.py`） vs `TaijiEventGraphV8`（[taiji/v8/](../../../taiji/v8/__init__.py)）**：
   - `TSK-v8` 是 2026-08 起存在于仓库顶层的底层脉冲/稀疏突触/情景场实验内核（三皮层区 + 本地三因子学习，无反向传播与事件图引擎，对应 `Seed()` 默认小示例及产品站交互 3D 原理视图）；
   - `V8`（`TaijiEventGraphV8`）是 `V5 → V6 → V7 → V8` 演进主线的最新一代**连续时间事件神经图**（四时间尺度事件群 + 五算子 + DeltaNet 表达面 + Theorem-1 动态生长）。二者命名均含 `v8`，但属完全不同层级的系统，切勿混称。
2. **`taiji/v8/` 的内部 `V7*` 类名说明**：
   - `taiji/v8/` 在 R31（`2026-12-13`）从已冻结 `taiji/v7/` 执行**自含净切抽取**建包，刻意沿用了 `V7EventGraphCore`、`V7GrowthController`、`V7HomeostasisController`、`V7GraphConfig`、`SCHEMA="taiji-native-event-graph-v7"` 等底层引擎类名与配置 schema（见 [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md) R38），但与 `taiji/v7/` 无任何运行时 import 耦合，顶层模型类为 `TaijiEventGraphV8`。

---

## 三、设计文档同步维护硬规约（每次改动必执行）

为杜绝前代曾出现的「代码/阈值/开关已经改了、设计文档或前代边界却停在旧版本」问题（见 `V7 → V8` 多轮对账教训），所有后续开发均执行下列同步清单：

1. **改代码 / 改算子 / 改控制器 / 改训练协议时（同次提交前必须同步）**：
   - 若改动当前活跃代（现为 `V8`）：必须同步更新 [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md) 的修订记录表（新增 `R<n>`）、受影响的正文公式/默认参数表、§7.1 实测锚点与 §7.2 验收清单，并在 [taiji/v8/__init__.py](../../../taiji/v8/__init__.py) 模块 docstring 与 [DESIGN-TAIJI-V8_CURRENT.md](DESIGN-TAIJI-V8_CURRENT.md) 中保持版本号与核心能力摘要一致。
   - 若改动涉及前代兼容路径（仅允许修补回归，严禁修改冻结 `taiji/v7/`）：必须同步在对应代际存档中追加勘误说明，并在 `CONSOLIDATION_*.md` 登记原因与回归依据。
2. **重要训练里程碑 / 实验判定落地时**：
   - 先核对真实 `.jsonl` / `.log` / 诊断输出（遵循 [CLAIM_DISCIPLINE_RULES.md](../../../docs/CLAIM_DISCIPLINE_RULES.md)，严格区分「本机读数」「进行中读数」「预注册三臂终局」与「CUDA 代码已验 vs 实机已测」）；
   - 将精确数值、拓扑变化与归因同步入 `DESIGN-TAIJI-V8_20261212.md` §6 / §7.1、[CONSOLIDATION_20261211.md](../CONSOLIDATION_20261211.md) §9 与顶层 [README.md](../../../README.md) / [README.zh-CN.md](../../../README.zh-CN.md) / [MAINLINE.md](../../MAINLINE.md)。
3. **冻结当前代并开启新一代（如未来开启 `V9`）时**：
   - 将活跃代际主设计稿的最终完整版本快照固化为 `plans/reference/designs/DESIGN-TAIJI-V8_ARCHIVE.md`（标注冻结 commit SHA 与对照组终态）；
   - 新建 `plans/reference/DESIGN-TAIJI-V9_<DATE>.md` 与本目录下 `DESIGN-TAIJI-V9_CURRENT.md`，在本文件总表新增一行并更新 [plans/MAINLINE.md](../../MAINLINE.md) 顶部状态指针及 [plans/reference/README.md](../README.md) §5。
4. **提交前校验**：
   - `python scripts/training/audit_plan_single_mainline.py` 必须返回 `status: ok`；
   - `python -m pytest tests/test_repo_secret_guard.py tests/seed/test_project_identity.py` 与当前代际全套单测必须全绿；
   - 确认所有跨文档相对链接指向磁盘真实存在的文件，且无 `.pt` / 密钥 / 未定稿暂存目录混入提交。
