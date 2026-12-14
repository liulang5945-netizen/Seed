# Seed 项目地图

本页是目录与阅读导航。当前工作顺序只由 [03 当前执行](../plans/active/roadmap/03_CURRENT_EXECUTION.md) 决定；本页不复制动态实验状态。

## 按目的找内容

| 目的 | 入口 |
| --- | --- |
| 了解整个项目及成熟度 | [全项目评估](../plans/reference/PROJECT_WIDE_ASSESSMENT_20261014.md)（2026-10-14 快照） |
| 理解长期目标 | [核心需求](../plans/active/TAIJI_CORE_REQUIREMENTS.md) |
| 理解认知架构 | [原生架构](../plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md)、[V8 设计定稿（v1.9）](../plans/reference/DESIGN-TAIJI-V8_20261212.md)、[全代际设计档案（V0–V8）](../plans/reference/designs/README.md)、[代码 Wiki](../TAIJI_CODE_WIKI.md) |
| 查看当前主线与下一步 | [主线总纲](../plans/MAINLINE.md)、[2026-12-11 算法演进总账](../plans/reference/CONSOLIDATION_20261211.md)、[2026-11-26 全局收束](../plans/reference/CONSOLIDATION_20261126.md)、[当前执行](../plans/active/roadmap/03_CURRENT_EXECUTION.md) |
| 查看详细计划与旧计划去向 | [10详细计划](../plans/active/roadmap/10_CONTINUOUS_CAPABILITY_EXECUTION_PLAN.md)、[17衔接矩阵](../plans/reference/delivery-runs/20261021-n-mainline/artifacts/17-plan-transition-and-reconciliation.md) |
| 查实验规格、裁决和评估 | [参考件索引](../plans/reference/README.md)、[研究完成度](../plans/reference/N_MAINLINE_COMPLETION_AUDIT_20261011.md)（含后继追加） |
| 查产品收官范围及遗留 | [阶段收束](../plans/reference/M0_M7_PROJECT_CONSOLIDATION_20261006.md)、[M6 批准书](../plans/reference/M6_SCOPE_EXCLUSION_APPROVAL_20261006.md) |
| 查上游重放与历史登记 | [08手册/登记标题](../plans/active/roadmap/08_UPSTREAM_SYNC_PLAYBOOK.md)；全文按Git恢复 |
| 查失效路线与旧阶段 | [归档索引](../plans/archive/README.md) |
| 查整理、删除和恢复 | [当前整理记录](../plans/reference/PROJECT_HISTORY_CONSOLIDATION_20261023.md)、[20261014旧记录](../plans/reference/PROJECT_ORGANIZATION_20261014.md) |
| 恢复已冷归档的实验 | [本地产物与恢复说明](../outputs/README.md) |

## 目录归属

| 目录 | 放什么 | 维护方式 |
| --- | --- | --- |
| `taiji/` | 原生认知内核 | 活动研究代码 |
| `seed/`、`seed_platform/`、`api/` | 产品运行时、平台路径和接口 | 与内核分层维护 |
| `taiji-harness/` | web/桌面产品及打包，独立 pnpm workspace | 遵循内部 AGENTS.md |
| `neuroplex/` | 历史兼容实现及回归涉及的代码 | 保留兼容，不因旧名称批量删除 |
| `instruments/`、`scripts/`、`tests/` | 仪器、可复用任务与测试 | 活跃 `N31–N38` 脚本留在 `scripts/training/`，`≤N30` 历史脚本归入 `scripts/archive/legacy_n1_n30/` |
| `plans/active/` | 根需求、架构、活动调度 | 当前执行以 03 为准 |
| `plans/reference/` | 预注册、批准书、判读、专题评估 | 文件日期是证据时点，不自动等于失效 |
| `plans/archive/` | 历史计划与被替代设计 | 保留追溯，旧下一步不生效 |
| `reports/` | 活跃 `N31–N38` 机器报告与 `_gate_*.log` | `≤N30` 历史报告归入 `reports/archive/legacy_n1_n30/` 与 `reports/legacy/` |
| `design/` | 品牌资产及生成工具 | 与研究报告分开 |
| `artifacts/` | 历史本地诊断状态 | 不新增入库报告，现有数据保留 |
| `output/` | 历史运行输出、截图和人工验收资产 | 不再新增入库机器报告 |
| `outputs/` | 历史实验目录、冷归档及恢复导航 | 不再新开实验，归档不搬动 |
| `checkpoints/`、`data/`、`taiji_data/` | 权重、训练及运行数据 | 清理前确认恢复与引用关系 |
| `security/`、`.local/`、`.workbuddy/` | 凭据、会话与项目记忆 | 保留，不作为普通缓存清理 |

目录规范的权威清单见 [FOLDER_STRUCTURE_RULES](FOLDER_STRUCTURE_RULES.md)，凭据及 Git 卫生见 [REPO_HYGIENE_RULES](REPO_HYGIENE_RULES.md)。

## 2026-10-16 职责收敛

三个历史输出根的7份已跟踪JSON统一归入reports，内容逐字节保留。[迁移清单](../plans/reference/PROJECT_LAYOUT_MIGRATION_20261016.json)用于解析历史路径。源码模块名称相近但职责不同：seed是API边界、seed_platform是平台服务、taiji是认知实现；docs负责用法，plans负责决策，design负责视觉资产。按职责分层保留这些模块，避免引入跨层依赖。
