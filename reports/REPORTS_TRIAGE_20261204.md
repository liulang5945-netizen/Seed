---
title: reports 扁平堆分诊报告（2026-12-04）
summary: 对 reports/ 根 2529 个文件逐一定档：846 个 N31+ 留在入口、183 个零引用历史报告归档、12 个运行日志与 1 个字节重复件删除、1466 个被引用报告列入待迁移（附引用成本）。
read_when: 需要知道 reports/ 根某个文件为什么保留/归档/删除，或准备做历史报告整体迁移时。
---

# reports 扁平堆分诊报告（2026-12-04）

> 本文是 `reports/` 根目录 2529 个文件的**逐文件处置结论**与执行记录。
> 逐文件台账：[plans/manifests/reports_triage_20261204.json](../plans/manifests/reports_triage_20261204.json)
> （每行含 bucket、引用数、引用文件、理由）。规则侧见 [规范 S8](../docs/FOLDER_STRUCTURE_RULES.md)。

## 1. 结论总表

| 处置 | 文件数 | 体积 | 含义 |
|---|---:|---:|---|
| 保留在根（intake） | 846 | 75.1 MB | 2026-11/12 报告、`N31–N44` 编号证据 |
| 保留（根自身文件） | 4 | ≈0 | `README.md`、`.gitattributes`、2 个 `_gate_*.log` |
| **已归档** | **183** | **0.37 MB** | ≤2026-10 且**零外部引用** → `archive/legacy_n1_n30/by-month/2026-10/` |
| **已删除** | **13** | **5.57 MB** | 12 个未跟踪运行日志 + 1 个字节重复件 |
| **待迁移（被引用）** | **1466** | **471.2 MB** | ≤2026-10 但被台账/脚本/测试/文档引用 |
| 待裁定 | 17 | 0.08 MB | 3 个未跟踪本地记录 + 14 个世代判不出的文件 |
| 合计 | 2529 | 552.4 MB | — |

判定口径：日期取文件名中**最后一个合法** `YYYYMMDD`（`seed20261301` 这类 seed 编号不会被误判）；
"世代"用编号族判定（`n31–n44`/`nch_`/`corpus_`/`curriculum_` 视为 N31+）。
"引用"= `git grep` 在 `plans/ docs/ tests/ scripts/` 里的命中（不含 `reports/` 内部引用；
内部引用单独记录在台账 `internal_refs`，属冻结文本，不据此动文件）。

## 2. 已执行

1. **归档 183 个**：全部是 `taiji_r2_daily_dialogue_recovery_v2_20261021_extension_v1_*`
   证据组（零外部引用），用 `git mv` 移入 `reports/archive/legacy_n1_n30/by-month/2026-10/`，
   原文件名不变、正文未改写。审前确认：现有测试只对 `reports/` 根做两处 glob
   （`_g17_` 面与 `taiji_r2_target_update_resume_warm_start_*`），与这批文件均不匹配。
2. **删除 12 个运行日志**（未跟踪、`*.jsonl` 进度流与 `*.log`）：`taiji_n1_plan157/159/160/161*_progress_*.jsonl`、
   `taiji_n1_c2_*_events.jsonl`、`corpus_clean_run_20261201.log`、`agent_curate_run_20261201.log`、`curate_run_20261201.log`。
   S9 把"操作流水"列为可蒸馏删除项；结论已在对应报告里。
3. **删除 1 个字节重复件**：`n33_1_01_sim_v3.json`（SHA-256 与 `n33_1_01_sim.json` 相同，
   后者被 4 处引用）。另两组同哈希文件（`admission_002_*` 与 `formal_001_*`）**未删**——
   文件名代表不同评审门的证据身份，删除会破坏引用语义。

## 3. 为什么 1466 个没有一起归档（迁移成本实测）

它们都满足"≤2026-10"，但被引用。按目录的引用分布（同一文件可被多处引用）：

| 引用来源 | 命中次数 | 性质 |
|---|---:|---|
| `plans/manifests/*.json` | 1961 | 机器台账里记的输出路径 |
| `scripts/training/*.py` | 1066 | 脚本默认读/写路径 |
| `plans/reference/*.md` | ≈700 | 结果卡、结项卡里的证据链接 |
| `plans/active/*.md` | 少量 | 活动主线引用 |
| `tests/*.py` | 205（35 个文件） | 多数是 `REPORTS / "name.json"` 常量、`Path("reports/...")`，运行时读取 |

迁移不是 `git mv` 一次就完：至少要做
① 建 `reports/archive/legacy_n1_n30/by-month/<YYYY-MM>/` 分桶；
② 写迁移清单（旧路径→新路径 + blob SHA + 行尾语义）；
③ 改写 `scripts/` 里**读取**路径（写入路径应改为写新报告到根，不能指向 archive）；
④ 把 35 个测试的路径常量改成解析器（建议新增 `report_path(name)` 帮助函数，按名在根与 archive 查找）；
⑤ 跑受影响测试与结构守卫。
冻结证据正文（`plans/archive`、`reports/archive` 里的历史文本）按 S9 不改写，靠清单解析。

## 4. 待裁定 17 个

- 3 个 `taiji_r2_daily_dialogue_recovery_v2_..._source_revision_v1_{1,2,3}.json`：
  未入库（被 `.gitignore` 的本地续跑源记录规则排除），各被引用 1 处；建议保持本地、不入库。
- 14 个世代判不出的文件（日期与编号都不匹配现有规则）：需 owner 逐个人工判，未动。

## 5. 多代重复与"还能删多少"（结论：不值得删）

对 1466 个 blocked 文件做族归并（去掉尾部 `_vN/_rN/_final/日期` 后同名）：

- 29 个族、75 个文件存在多代并存；**若每族只留最新代，总计只省 2.7 MB**。
- 其中"多代"多数根本不是冗余：如 `taiji_r2_h3_6b_*_dev_20260916_seed2026091{6,7,8}`
  是**三个 seed 三次运行**，删任一等于销毁一个 seed 的证据。
- 真正的前后版本（`_v2` vs v1、`_final` vs 原版）多数两份都被引用（例如
  `taiji_n1_c2_padding_placement_final` 被 7 处引用、原版 2 处）。
- 最大的 10 个文件（≈225 MB，如 74 MB 的 `taiji_n1_group_relative_paired_train_20261015.json`）
  都是**单次训练/校准读数**，引用 3–7 处，属证据而非冗余垃圾。

结论：flat 堆的问题是"没归类"，不是"有垃圾"；**不按代删**。若确实要省空间，
可行方向是对 >5 MB 的 JSON 做"带 SHA 台账的 gzip 冷归档"（约可省 200 MB+），
但那会改变读取方约定，需单独决策，本轮不做。

## 6. 验证

```bash
git status --porcelain        # 仅本批次的 rename/delete + 文档改动
python -m pytest tests/test_folder_structure_guard.py -q
```
