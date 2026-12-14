# 目录结构规范（Folder Structure Rules）

> 本文件管「**什么东西放在哪**」；仓库内容卫生（密钥/历史/守卫）见
> [REPO_HYGIENE_RULES.md](REPO_HYGIENE_RULES.md)（R1–R10）。两份互补，规则编号不重叠
> （本文件用 S1–S9）。
>
> 起因同样不是假想敌：2026-09-21 一次清理删掉 **15,754 个文件 / 135 个空目录（约 3.5 GB）**——
> `build/`、`dist/`、`win-unpacked/`、三处 pytest 临时根、一批 `.tmp-*` 实验草稿。根因是
> **没有约定**：临时目录随手起名、实验工作区散在仓库根、构建产物与源码混在同一层。
> 本文件把分类学固化下来，并配套可重复执行的清理工具
> [`scripts/clean_worktree.py`](../scripts/clean_worktree.py)。

---

## S1 六类目录（先分类，再谈位置）

| 类 | 定义 | git | 删除代价 |
|---|---|---|---|
| **A 源码** | 手写、入库、丢了靠 git 恢复 | tracked | 默认保留；确认退役且迁移消费者后可按S9删除 |
| **B 账本与证据** | 计划、报告、验收证据、设计稿 | tracked | 冻结/唯一证据保留；重复过程文本按S9蒸馏后可删，`!`白名单不可误删 |
| **C 运行时产物** | 程序跑出来的：日志、缓存、检查点、用户数据 | ignored | 随时，程序会自建 |
| **D 构建产物** | 编译/打包输出 | ignored | 随时，构建会重建 |
| **E 工具缓存与状态** | mypy/ruff/black/npm/IDE | ignored | 随时 |
| **F 实验草稿** | 一次性的实验工作区、探针输出 | ignored | 用完即删 |

**判据**：一个目录只能属于一类。说不清它属于哪类，说明它不该存在。

---

## S2 顶层目录台账（唯一权威清单；新增/删除目录必须改这张表）

### A 源码（tracked，不可删）
`api/` · `instruments/` · `neuroplex/` · `seed/` · `seed_platform/` ·
`taiji/` · `tests/` · `scripts/` ·
`taiji-harness/`（dsh fork：Taiji Harness 主线，兼产品界面与打包；node_modules/lib 等构建输出由其内嵌 .gitignore 排除）

### 仓库配置（tracked，不可删）
`.github/`（CI workflow）· `.devcontainer/`（容器配置）

### B 账本与证据（tracked，不可删）
`plans/`（活动文档实时维护，历史过程按S9蒸馏）· `docs/` · `reports/`（注意 `!reports/_gate_*.log` 白名单例外，见 R4）·
`design/` · `eval-r5b-s1-20260830/` · `.playwright-mcp/` · `.workbuddy/`（memory 随仓库保留）·
`seed-logo_assets/`（Seed 品牌 logo 定稿资产，2026-09-28 owner 认可；路径已被记忆/物料锚定，不挪动）

### C 运行时产物（ignored；**可删 ≠ 全都可删**）
- `artifacts/`：历史本地诊断状态；唯一已跟踪报告迁至 `reports/legacy/artifacts/`。不新增入库报告，不据此删除本地文件。
- 随时可删：`logs/` · `rag_data/` · `user_data/` · `agent_workspace/` ·
  `.seed_test_tmp/` · `_pytest_*/` · 仓库根的 `.pytest-tmp-*/`、`.pytest-final-*/` ·
  `update_frontend/`（空的前端热替换层）· `.workbuddy/tmp/`（助手侧一次性工作区；
  2026-10-26 的 13.45 GB CI 镜像副本已在 2026-12-04 清空，`memory/` 不在此列也不删）
- **不删**：`data/` —— dev 模式的运行数据根（S6），实测 **63.5 GB**，内含训练数据
- **不删**：`security/` —— 运行凭据在内部（文件本体已被 `**/security/*` 覆盖，见 R3）
- **谨慎**：`checkpoints/`（实测 767 MB）—— `*.pt` 按 R3 不入库，但**产品基座在此**
- **谨慎**：`taiji_data/` —— 训练/检查点侧的数据根，体积大（旧桌面打包规格曾以此为 datas 来源，该规格已随 2026-09-23 旧线退役）
- **单一写入职责**：`reports/` 是新入库机器报告唯一入口；`output/` 仅承接历史运行输出和已钉住的截图/人工验收资产；`outputs/` 保留历史实验目录和冷归档恢复入口，停止新增实验写入。两者不再作为新报告存储根，也不新增近义根。
- **历史兼容例外**：`output/` 与 `outputs/` 仍有本地实验状态和冻结记录中的旧路径，不能整体忽略、删除或批量改名。7份已跟踪JSON按摘要迁入 `reports/legacy/`，映射见[迁移清单](../plans/reference/PROJECT_LAYOUT_MIGRATION_20261016.json)；旧证据文本不回写。历史资产例外不授权新增混放。

### D 构建产物（ignored，随时可删）
`build/` · `dist/` · `taiji-harness/apps/desktop/.desktop-build/`（harness 桌面端打包工作区，
2026-12-04 清理 6.49 GB，含三份重复的 win-x64 安装包；由 harness 打包链自建，本仓不手工放置）

2026-09-23（G3 通过后）旧线整体退役：`frontend/`（Vue 界面）、`desktop/`（PyQt6 壳）、
`desktop-electron/`（Electron 壳）三个源码目录被删，随之消失的还有它们的产物目录
`frontend/dist/`（Vite）、`desktop-electron/dist/`（tsc）、`desktop-electron/release/`
（electron-builder 安装包）。本仓不再有任何前端/桌面构建产物；界面与分发改由
`taiji-harness/` 自带机制承担（见 S7）。

### E 工具缓存与状态（ignored，随时可删）
`.black_cache/` · `.mypy_cache/` · `.ruff_cache/` · `.npm-cache/` · `.vscode/` ·
`__pycache__/` · `neuroplex.egg-info/` · `_libs/` · `node_modules/`（各处依赖树）·
`.electron-cache/`（harness 侧的 Electron 二进制） · `.zcode/`（本机插件启用配置，保留本地、不入库）· `.dsh-sbx*/`（harness 起服用的沙箱
HOME，内含其会话日志与凭据，全为本机运行态）

2026-12-04 整理批次新登记的「工具状态/构建缓存」（均已进 `scripts/clean_worktree.py`
的 `JUNK_GLOBS`，按命名族自动命中）：`.mimosa/`（编码工具 hook 遥测与会话基线）·
`taiji-harness/.mimosa/` · `taiji-harness/.artifacts/` · `taiji-harness/.dsh-build/` ·
`taiji-harness/.doc-typecheck-*` · `taiji-harness/.node-next-types-*` ·
`taiji-harness/*.tsbuildinfo` · `taiji-harness/.coverage-times.json`。

**两个例外不在此列**：`.codex/`（含 git worktree 副本，删它等于销毁 worktree）、
`.local/`（opencode/copilot 会话状态）——两者在清理工具里归入「需所有者裁定」。

### F 实验草稿（ignored，用完即删）
`.tmp-<主题>/`（命名约定见 S3）· `.m0-checkpoint-*/`

### 特殊（不在六类里，动前先问）
`direct-*/`：历史实验工作区，**部分文件已被 tracked**（含 `w3-loop.pt` 检查点）——
删除前必须逐个 `git ls-files` 确认，不能当普通草稿清。`.git/` 永不清理。
`.workbuddy/` 自 2026-12-04 起只保留 `memory/`（随仓库入库，砍 `/.workbuddy/` 忽略规则时
必须在其后写 `!/.workbuddy/memory/`，否则放行被覆盖——这正是 memory 在 2026-10-09 后漏网的原因）；
其 `tmp/` 属 C 类临时物（13.45 GB 一次性 CI 镜像副本已清空，规则见 `JUNK_GLOBS`）。

---

## S3 临时/实验目录的命名约定

1. **仓库根的实验草稿目录一律 `.tmp-<主题>/`**，例如 `.tmp-r2-language-manual/`。
   根级锚定（前导 `/` 的 ignore 规则）+ 主题后缀，满足 R1（按命名约定写，不按实例名）。
2. **用完即删**。跨会话还要用的实验，把结论写进 `plans/` 或 `reports/`，把可复用的代码
   挪进 `scripts/`，然后删目录——**目录本身不是结论的存放地**。
3. **不得**在根目录新造第四种前缀（`.scratch-`、`work-`、`新建文件夹`）。
   看到不在台账里的根级目录，按 S5 清理或按本条改名。
4. Pytest 的 `tmp_path` / `tmp_path_factory` 默认使用系统临时目录。不要把 `--basetemp`
   指向仓库根，也不要创建 `pytest_tmp_*` 根目录；确需仓库内的隔离临时区时，统一放在
   `.seed_test_tmp/<用途>/`。`tests/conftest.py` 会拒绝仓库内的其他 `--basetemp` 路径。
   历史遗留的 `.pytest-tmp-*` 与 `.pytest-final-*` 由清理工具识别。

---

## S4 构建产物只能出现在构建系统的输出目录

| 构建 | 输出目录 | 由谁产出 |
|---|---|---|
| PyInstaller（历史） | `dist/` + `build/` | 旧发布脚本 `scripts/release.py`（2026-09-23 随旧线退役，本仓已无发布入口） |

**规则**：不要手工往这些目录里放/改任何东西；不要把构建产物拷到仓库其他位置。
旧线另有三条构建链（Vite → `frontend/dist/`、tsc → `desktop-electron/dist/`、
electron-builder → `desktop-electron/release/`），已随目录本身一并退役。

---

## S5 空目录 = 运行残留，不是需要保留的结构

git 不跟踪空目录，所以**空目录不可能有版本价值**。运行时需要的目录由程序在启动时
`makedirs` 自建（`seed_platform/paths.py::get_external_path` 就是这么做的），
因此**见到空目录直接删，不需要请示**——除非它在 S2 的"不可删"清单里。

---

## S6 运行时可写数据一律走 `get_external_path()`，不进仓库

检查点、用户数据、多模态上传、`agent_workspace` 的落盘位置由
`seed_platform/paths.py::get_writable_base_dir()` 决定（frozen 下首选
`%LOCALAPPDATA%\Taiji`，可用 `SEED_DATA_ROOT` 覆盖）。**新代码不得把可写数据
写到仓库根或源码树里**——那正是 S1 分类被打破的第一步。

---

## S7 打包产物（本仓自 2026-09-23 起不再承担打包）

旧发布入口 `scripts/release.py`（前端构建 + PyInstaller + 后处理 + NSIS + electron-builder
分支）与 `desktop-electron/scripts/clean-release.mjs` 随旧线退役一并删除；产品界面与
分发改由 `taiji-harness/` 自带机制承担（web 先行，客户端版见 G5 裁决）。因此本仓不再
有"打包产物目录"这一说：`dist/`、`build/` 若出现，只可能是外部/临时流程留下的，
按 D 类随时可删，也不再有任何增量假设需要保护。

---

## S8 模块内部的存放约定（一句话版）

- `api/`、`neuroplex/`、`taiji/`、`seed/`、`seed_platform/`、`instruments/`：产品源码；
  运行期生成的文件一律走 S6 的数据根，不落模块目录
- `tests/`：只放测试与其 fixture；运行期临时目录默认进系统 temp，需要仓库内临时区时放
  `.seed_test_tmp/`，不得在根目录自建 pytest 临时目录
- `scripts/`：可复用脚本；活跃 `N31–N38` 脚本留在 `scripts/training/`，`≤N30` 历史脚本归入 `scripts/archive/legacy_n1_n30/`；一次性数据修复脚本按既有约定 `scripts/download_*` 忽略或归档
- `docs/`：治理与规范文档（`REPO_HYGIENE_RULES.md`、本文件）
- `plans/`：活动计划随项目现状重编，维护当前职责、依赖、证据与唯一队首；冻结合同、原始结案与失败证据按各自冻结纪律保留，重复历史按 S9 蒸馏并登记精确恢复身份，不把逐轮对话持续追加到活动正文（全代际架构设计存档与同步维护规约集中于 `plans/reference/designs/`，每次架构/算子/协议改动必须同步更新）。
- `reports/`：活跃 `N31–N38` 验收证据与报告；`_gate_*.log` 白名单随仓库走；`≤N30` 历史报告归入 `reports/archive/legacy_n1_n30/` 与 `reports/legacy/`
  - **2026-12-04 分诊与归档结果**：`reports/` 根 2529 个文件逐一定档（台账 `plans/manifests/reports_triage_20261204.json`）：
    **491 个已归档** `reports/archive/legacy_n1_n30/by-month/<YYYY-MM>/`（183 个零引用 + 308 个只被
    `plans/` 文档引用、无 tests/scripts 代码引用；文件名与字节不变，逐条哈希见
    `plans/reference/PROJECT_LAYOUT_MIGRATION_20261204.json`，守卫测试逐条核验）；
    12 个未跟踪运行日志与 1 个字节重复件已删。根目录降到 2026 个文件。
  - **仍留在根的 1158 个 ≤2026-10 报告**：被 `tests/`/`scripts/` 代码引用。实测把它们搬走必须批量
    改写历史脚本的路径字面量，而仓库的**冻结字节守卫**（`test_frozen_marker_formatter_conflict_contract`
    等）把历史脚本字节钉死，改脚本等于篡改冻结证据（S9 禁止）⇒ 该批保持原位。
    下一轮若要搬，必须先在生产侧引入 `report_path(name)` 路径间接层并做一次“守卫期望值重取”的
    评审事件；见 `reports/REPORTS_ARCHIVE_MIGRATION_20261204.md`。
  - **新报告仍只进 `reports/` 根**；归档只做"移动 + 台账"，不改写正文；冻结记录里的旧路径由迁移清单解析。
- `design/`：设计稿与候选方案（如 `logo-candidates/`），选定后原候选保留作决策记录
- `taiji-harness/`：dsh fork，自成 pnpm workspace（`apps/`、`packages/`、`vendor/` 等）；
  其内部约定见该目录的 `AGENTS.md` 与 `CONTRIBUTING.md`，根仓规则不越界管它

---

## 清理工具：`scripts/clean_worktree.py`

把 2026-09-21 那次手工清理固化成可重复执行的工具：

```bash
python scripts/clean_worktree.py            # 默认 dry-run：只列出将删项
python scripts/clean_worktree.py --apply    # 实际删除
```

安全带（与手工清理一致，逐条 fail-closed）：
1. 只删 **S2 表中标注 ignored** 的目录、其下的空目录，以及 `JUNK_GLOBS` 显式登记项；
2. `JUNK_GLOBS` 的每一项都先断言 `git ls-files -- <path>` 为空——**含任何被跟踪文件即拒删**；
3. 豁免清单硬编码：`.m0-checkpoint-*`（名字像实验标记，保守保留）、
   `direct-*`（tracked，须人工逐个确认）；
4. `DELETABLE_DIRS` 仍逐个断言 `git check-ignore`，不满足即跳过并报告；
5. 全树 `__pycache__/` 单独一趟清除（纯字节码，解释器重建）；
6. 需 `CODEBUDDY_SAFE_DELETE_ENABLED=0`（本机批删守卫会拦截，见该环境教训）；
7. 单个目标删除失败不中断整轮，结尾列出未删项（ACL 锁死的旧沙箱文件需一次提权重跑）。

---

## 提交前检查清单（追加到 REPO_HYGIENE_RULES 的清单之后）

```bash
# 5) 工作区结构：有没有不在台账里的根级目录 / 空目录
python scripts/clean_worktree.py            # 默认 dry-run，只看不动

# 6) 结构守卫（会响的门）：台账外目录即红
CODEBUDDY_SAFE_DELETE_ENABLED=0 python -m pytest tests/test_folder_structure_guard.py -q
```

## S9 历史留存、蒸馏与实际删除

2026-10-23用户明确授权对整个项目历史整理收束、该删就删。历史材料按依赖和独有价值处理，不按日期或“tracked/ignored”单一标志判断。

- **必须在位**：当前/冻结合同与来源SHA绑定、原始能力/失败结果、唯一设计依据、尚未完成的独有改动、被消费者逐字读取的内容。运行中的源码、账本、语料、checkpoint、凭据/用户数据及发布会话格式同样保留；真实Hash绑定不靠改名或墓碑替代。
- **可以蒸馏删除**：重复快照、操作流水、过时推送清单等，先保存当前结论/失败/排除，迁移引用，并验证指定Git提交/路径/blob可精确恢复；记录SHA、行尾语义和删除清单。全文已在Git时不再为同一文本复制一层归档。
- **可再生残留**：已结束的测试/coverage/缓存按精确白名单，检查仓内绝对路径、无tracked子项、忽略规则及链接边界后实际删除。`.seed_test_tmp`可能含源码overlay，不能整根删除；用户数据、日志/检索状态、依赖根不由默认清理器删除或递归盘点。
- **执行与结案**：不使用`git clean -fdx`、不重写Git历史或prune；清理和恢复分别限定路径。机器清单记录真实删除状态和逻辑字节，不重复计算早已移除的原件；权重/数据冷归档需独立验证，不据“旧”删除。

本轮实际范围及恢复方法见[整理记录](../plans/reference/PROJECT_HISTORY_CONSOLIDATION_20261023.md)。旧S1/S2的默认保留规则按本节解释，独有源码/冻结证据不因此自动成为删除对象。

## S10 2026-12-04 整理批次（执行记录，规则追溯用）

owner 当场批准「垃圾清理 + 权限修复 + 报告目录重整」三档；实测回收约 **30.1 GB / 26 万个文件**。
逐项清单与恢复身份见 [PROJECT_CLEANUP_20261204.md](../reports/PROJECT_CLEANUP_20261204.md)
与机器清单 [project_cleanup_20261204.json](../plans/manifests/project_cleanup_20261204.json)。

1. **垃圾清理（≈21.8 GB）**：`.workbuddy/tmp` 13.45 GB（2026-10-26 十二份 CI 镜像副本）、
   `taiji-harness/apps/desktop/.desktop-build` 6.49 GB、`.mimosa` + harness `.mimosa` 442 MB、
   `output/` 零引用产物 ≈1.0 GB（`ci_verify` 195 MB 与 `a_pixel_*`/`s2_*`/`a_gate_*` 等探针落点）、
   `outputs/project-audit-20260914`、`artifacts/` 零引用探针、239 个 `__pycache__/` 112 MB。
2. **权限修复（21 个目录）**：`output/pytest_n118_*`×3、`pytest_n120_*`×2、
   `reports/taiji_n1_plan175_v3_review_20261026` 及 `.seed_test_tmp/` 下 15 个测试残骸目录，
   均被旧沙箱以「阻止继承」的 DACL 锁死，导致 9 个已跟踪证据在 git 里被误判为已删除。
   修复方式：备份原 SDDL 到 `.acl-recovery/inherit-repair-20261204/`，再逐目录恢复继承；文件内容与所有者未动。
   `.seed_test_tmp` 下 16 个测试残留（2.19 GB，仅 `.pt`/`.json`，无源码 overlay）已清空，父目录保留。
3. **过期实验权重（6.11 GB）**：`output/` 两个 2026-11-05/06 checkpoint 目录（4.73 GB）、
   `reports/` 内 394 个未入库 `.pt`（1.22 GB）、`outputs/` 三份退役 `foundation-seed`。
   全部 `git ls-files` 为空；相关报告与冻结读数未动。
4. **报告与工具归位**：`output/` 根 3 个评测脚本 + 4 个训练 notebook 迁入 `scripts/training/`
   （notebook 单独入 `scripts/training/colab/`）；`reports/` 根 30 份未入库证据入库
   （14 份已被台账引用、16 份 N43 语料机器报告），16 份一次性探针/样本转储删除。
   `reports/` 扁平堆另行分诊与归档（见 S8、`plans/manifests/reports_triage_20261204.json`、
   `plans/reference/PROJECT_LAYOUT_MIGRATION_20261204.json`）：491 个历史报告已归档、
   12 个运行日志与 1 个字节重复件已删；1158 个被代码引用的报告留在根（冻结字节守卫阻断搬迁）。
5. **未动项（owner 未批或超出本轮）**：`.fork-sync/`、`.local/`、`.dsh-sbx/`（外部工具落点）；
   `scripts/training/` 中 564 个 N≤30 旧脚本与 `scripts/archive/legacy_n1_n30/` 中 27 个 N31/N32 脚本的
   台账倒挂；`plans/` 四份巨型只追加日志切卷；`taiji-harness/.agents/` 3559 个跟踪文件。
