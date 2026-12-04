# 研究证据

本目录是机器可读、需要入库的实验报告唯一入口。预注册、判读和开发决策放在 `plans/`，开发说明放在 `docs/`，图片与品牌资产放在 `design/`。运行时中间件不因存入本目录而成为证据。

## 历史迁移

2026-10-16 将三个历史输出根中已跟踪的7份JSON报告统一移到 `legacy/`，其后保留原路径层级。逐文件路径、字节数和SHA-256见[迁移清单](../plans/reference/PROJECT_LAYOUT_MIGRATION_20261016.json)。报告内容未改写。历史记录中的旧路径通过该清单解析；训练数据和检查点未迁移。

## 项目整理审计

[2026-10-30整理清单](project_consolidation_20261030.json)记录实际删除/归档、哈希与恢复身份，属于仓库维护证据，不是模型能力或训练通过报告。

## 2026-12-04 扁平堆分诊与归档

对 `reports/` 根 2529 个文件逐一定档，台账见 [reports_triage_20261204.json](../plans/manifests/reports_triage_20261204.json)（逐文件 bucket/引用数/理由）：

- **保留在根**（intake 入口）：2026-11/12 与 `N31–N44` 编号证据、`_gate_*.log`、本 README 与 `.gitattributes`。
- **已归档 491 个** → `archive/legacy_n1_n30/by-month/<YYYY-MM>/`：183 个零引用件 + 308 个
  “只被 `plans/` 文档引用、无任何 tests/scripts 代码引用”的历史报告。文件名与字节不变，
  逐条哈希见 [迁移清单](../plans/reference/PROJECT_LAYOUT_MIGRATION_20261204.json)。
- **已删除 13 个**：12 个未跟踪运行日志 + 1 个字节重复件。
- **仍留在根的 1158 个 ≤2026-10 报告**：被 `tests/`/`scripts/` 代码引用；仓库的冻结字节守卫把历史
  脚本字节钉死，搬迁需先引入路径间接层（见 [归档迁移报告](REPORTS_ARCHIVE_MIGRATION_20261204.md)）。

新报告仍只进本目录根（唯一入口）；归档只做“移动 + 台账”，不改写正文；冻结记录里的旧路径由迁移清单解析。
