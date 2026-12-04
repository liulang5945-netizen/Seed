---
title: 项目整理执行报告（2026-12-04）
summary: 一次会话内清掉约 30.1 GB / 26 万个过期文件与垃圾，修好 21 个目录的 Windows 权限继承，完成未入库证据分拣；历史报告整体归档因 1409 处引用受阻，已给出专门迁移方案后延期。
read_when: 需要复查 2026-12-04 清理范围、恢复身份，或安排下一轮目录重整时。
---

# 项目整理执行报告（2026-12-04）

> 本文是 2026-12-04 整理批次的结项记录：**删了什么、修了什么、为什么有些没动、怎么恢复**。
> 规则侧改动见 [docs/FOLDER_STRUCTURE_RULES.md](../docs/FOLDER_STRUCTURE_RULES.md) 的 S2/S8/S10；
> 机器清单见 [plans/manifests/project_cleanup_20261204.json](../plans/manifests/project_cleanup_20261204.json)。

## 1. 结果摘要

| 指标 | 整理前 | 整理后 |
|---|---|---|
| 仓库根合计（不含 `data/` 训练数据） | ≈37.7 GB | ≈9.9 GB |
| `taiji-harness/` | 8.76 GB | 2.27 GB |
| `output/` | 11.21 GB | 6.37 GB |
| `reports/` | 2.49 GB | 1.33 GB |
| `.workbuddy/` | 13.14 GB | 0.6 MB（只剩 `memory/`） |
| `.mimosa/` | 288 MB | 已删除 |
| 根级目录数 | 41 | 37 |
| `git status` 中的假删除 | 9 条 ` D ` | 0 条 |

**本轮回收约 30.1 GB / 259,041 个文件**（A 档 21.8 GB + `.seed_test_tmp` 测试残骸 2.19 GB + 过期权重 6.11 GB），
另有 63 个空目录被清掉。全程未删除任何被 git 跟踪的文件。

## 2. A 档：垃圾清理（≈21.8 GB）

| 目标 | 体积 | 判定依据 |
|---|---|---|
| `.workbuddy/tmp` | 13.45 GB / 179,533 文件 | 2026-10-26 一次性 CI 镜像副本（12 份 `cimirror-*`，各约 1.4 GB 且自带 `.git`）与 CRLF 探针 |
| `taiji-harness/apps/desktop/.desktop-build` | 6.49 GB | harness 桌面打包产物，含 3 份重复的 win-x64 安装包；打包链可重建 |
| `.mimosa` + `taiji-harness/.mimosa` + `.artifacts` | 442 MB | 编码工具 hook 遥测、会话基线与本机评测遗留 |
| `output/ci_verify` | 195 MB | `.gitignore:200` 明示运行产物，可重跑 |
| `output/a_pixel_*`、`s2_*`、`a_gate_*`、`a_parent_package_*`、`a_readout_repair_*` 等 | 171 MB | 探针落点/脚本默认输出，无冻结读数引用 |
| `outputs/project-audit-20260914`、`artifacts/diag_ckpt`、`artifacts/verify` | 7 MB | 零引用旧快照与已迁空壳 |
| 全树 `__pycache__/`（239 个目录）+ `.mypy_cache`/`.ruff_cache`/`.black_cache` | 234 MB | 字节码与工具缓存，重建成本为零 |

执行方式：把上述路径作为 **命名族** 登记进 `scripts/clean_worktree.py` 的 `JUNK_GLOBS`，
逐项断言 `git ls-files -- <path>` 为空后删除（dry-run 清单 138 项，全部 0 跟踪文件、0 跳过）。
以后同类残留按命名族自动命中，不依赖人记得。

## 3. B 档：Windows 权限修复与 git 清零

**病症**：21 个目录被旧沙箱会话以「阻止继承」的 DACL 锁死（`SYSTEM` + `Administrators` + `OWNER RIGHTS`），
当前会话的仓库授权进不去。后果是 `git status` 把 `output/pytest_n118_*`×3、`pytest_n120_*`×2、
`reports/taiji_n1_plan175_v3_review_20261026` 里的 9 个**已跟踪证据误判为已删除**；
`.seed_test_tmp` 下 15 个测试残骸目录完全读不出来。

**修复**：先把每个目录的 SDDL 原文备份到 `.acl-recovery/inherit-repair-20261204/`，
再逐目录 `icacls <dir> /inheritance:e` 恢复继承（只改权限继承，不改文件内容、不改所有者）。
修完 `git status` 的 9 条假删除自动消失；`.seed_test_tmp` 下 16 个测试临时目录（2.19 GB，仅 `.pt`/`.json`，
无源码 overlay）已清空，父目录保留。

## 4. C 档：证据分拣与工具归位

- **入库 30 份未跟踪证据**进 `reports/` 根（唯一入口）：14 份已被台账引用（`corpus_repair_safety_*`、
  `legacy_clean_*`、`*_inline_strip_probe_*`、`repair_edge_policy_check_*`、`mojibake_probe2_*`、
  `corpus_audit_v2_samples.md`、`wikipedia_categories_20261203`、`curriculum_*_20261203`），
  16 份 N43 语料机器报告。此前它们既是未跟踪文件，又被计划文档引用——属于"悬空引用"。
- **删除 16 份一次性探针/样本转储**（`category_probe.txt`、`curriculum_*_samples.txt`、
  `legacy_*check*.txt`、`furniture_drop_audit.md` 等，合计约 0.1 MB），结论已在上面入库的报告里。
- **工具归位**：`output/` 根 3 个评测脚本（`bench_v4_1to5.py`、`eval_v7_1_step16500.py`、
  `verify_v5_math_and_closed_loop.py`）→ `scripts/training/`；4 个 Colab 训练 notebook →
  `scripts/training/colab/`。`output/` 是运行产物区，工具放在那里迟早被当垃圾清掉。

## 5. D 档：过期实验权重（6.11 GB）

`output/taiji_training_window_v2_checkpoints`（2.37 GB）、`output/taiji_package20_4c_r2_checkpoints`
（2.37 GB，已被 20261107 superseded 清单标记）、`reports/` 内 394 个未入库 `.pt`（1.22 GB）、
`outputs/` 三份退役 `foundation-seed`（0.15 GB）。全部 `git ls-files` 为空；
**实验报告与冻结读数全部保留**，只影响本地旧实验复跑。

## 6. 为什么历史报告没有整体归档（重要）

原计划把 `reports/` 根 8–10 月的 1593 个历史文件（445 MB）迁入 `reports/archive/legacy_n1_n30/by-month/`。
实测引用面后停止：

- 1409 / 1593 个文件被 **7152 处**引用：`plans/reference` 309 个文件、`scripts/training` 270 个、
  `plans/archive` 54 个、`reports/archive` 57 个，且 **35 个 `tests/` 文件按路径读取**（不是注释）。
- 冻结证据文本按 S9 纪律「旧证据文本不回写」，直接搬会让这些引用悬空。

因此本轮**不搬**，改为把方案与阻塞写进 [规范 S8](../docs/FOLDER_STRUCTURE_RULES.md)；
真正迁移需要独立一轮：建 `by-month` 分桶 → 写迁移清单（旧路径→新路径 + blob SHA）→ 改写活动引用 →
跑测试回归。孤儿仅 184 件 / 0.4 MB，单独搬只会制造"半归档"状态。

## 7. 未动项（等 owner 决定）

| 项 | 体积 | 待决原因 |
|---|---|---|
| `scripts/training/` 里 564 个 N≤30 旧脚本、`archive/legacy_n1_n30/` 里 27 个 N31/N32 脚本 | 12 MB | 与 S8 台账倒挂；搬迁需逐条修引用，本轮未获批准 |
| `plans/` 四份巨型只追加日志（`03_CURRENT_EXECUTION` 1.06 MB 等） | 2.4 MB | 切卷需保留索引与恢复身份，本轮未获批准 |
| `.fork-sync/` 88 MB、`.local/` 52 MB、`.dsh-sbx/` 2 MB | 142 MB | 台账记为外部工具落点/所有者裁定 |
| `taiji-harness/.agents/` 3559 个跟踪文件、`.oxlintrc.staged.json` | 17 MB | 疑似误提交，需判断是否该入库 |

## 8. 验证与恢复

```bash
python scripts/clean_worktree.py          # dry-run：应只剩需 owner 裁定的目录，0 项待删
python -m pytest tests/test_folder_structure_guard.py -q
git status --porcelain                    # 应无 ' D ' 条目
```

- 删除清单与体积：`.seed_test_tmp/cleanup-20261204/apply-log*.txt`（本机临时，可随时丢弃）
  与本文 §2/§5 的表格等价；机器清单见 `plans/manifests/project_cleanup_20261204.json`。
- 权限回滚：`.acl-recovery/inherit-repair-20261204/sddl-before*.json` 存有 21 个目录改前的 SDDL 原文。
- 误删恢复：只有 `.git` 能恢复的东西才真正可恢复——本轮删除项全部是 ignored/未跟踪文件，
  其中构建产物、缓存、测试残骸可重建；旧实验权重与一次性 CI 镜像**不可恢复**（已确认无需）。

## 9. 后续建议（按性价比排序）

1. **修同类残留的源头**：给 `output/_tmp_*`、`reports/probes/` 这类一次性落点定命名族并写进 `.gitignore`，
   让"下一次"不靠人记得清理。
2. **权限根因**：旧沙箱目录的 DACL 会在下一次会话复现同样问题，建议把 `icacls /inheritance:e`
   的诊断收进 `scripts/`（现有 ACL 修复脚本是外部技能，不随仓）。
3. **reports 归档**：按 §6 的迁移清单方案单开一轮（预估改动 600+ 文件引用、35 个测试）。
4. **scripts 台账归位**与 **plans 日志切卷**：各自需要一轮独立回归。
