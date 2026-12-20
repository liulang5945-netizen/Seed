# CI 契约规则（CI CONTRACT RULES）

> 本文档回答一个问题：**怎样让一次 push 不把 CI 推红**。
> 每条规则后面括注催生它的真实事故——它们都发生过，且都花了 2.5 小时级的
> CI 周期与本机返工才定位。CI 绿的真实含义是「**可测面全绿**」；
> deselect 是登记债（每条带重启条件），不是豁免。

## 0. 推送前最小义务

1. **改动面相关测试本机必须跑过**。跑不了（训练占用 CPU）就缩小改动面。
2. **新测试必须在 LF worktree（runner 同构判据）验证过**，或明确写出它
   依赖本机产物的哪一条。判据做法：
   `git worktree add --detach <tmp> HEAD` → 删
   `E:/Seed/.git/worktrees/<name>/index` → `git -c core.autocrlf=false reset --hard`
   （本地全局 autocrlf=true 会把 worktree 也落成 CRLF，必须强制 LF）。
3. `ruff check .` + `black --check .` + B/SIM 棘轮（基线 0）过。
4. R2 训练运行期间，本机一切 pytest/python 消耗的宿主 CPU 秒**计入训练账本**
   （psutil host 口径）——先查
   `reports/*aggregate_cpu_ledger.latest.json` 的预留余量，一次跑全，不反复小跑。
5. **新增或改动 `plans/reference/PLAN-*.md` 时，推送前必须跑**
   `pytest tests/taiji_native/test_prereg_wording_corpus_ratchet_contract.py -q`。
   这一条已第三次被违反（run 40024125106 / 40166946185 / 47085843629），
   前两次只在 §2.2 写了义务，没有写进推送前清单，所以复发了。
   现在由本机 `.git/hooks/pre-commit` 强制：暂存任何
   `plans/reference/PLAN-*.md` 时先跑该测试，红则拒绝提交。
   2026-12-03 已做双向验证：不合格文档 rc=1、合规文档 rc=0。
6. **新增或改动 workflow 文件后，推送完立刻查一次 run 列表**：有没有**名字显示为
   工作流文件路径的 failure 伪 run**——那是 GitHub 报"工作流文件无效"的方式。
   每个键能用的 `${{ }}` 上下文有白名单（例：`jobs.<id>.env` 不含 `runner`，
   要临时目录就用 `$RUNNER_TEMP` 环境变量）。本机 PyYAML 与干跑都拦不住这类错。
   （事故：2026-12-20 `relation-gate-forensics.yml` 首推，提交上留了一个红叉。）

## 1. 新测试的平台纪律

1. **禁止导入期绑定 Windows-only API**。runner 模块在 import 时构造
   `_WindowsDurabilityApi` 之类平台绑定的话，消费它的测试必须
   `sys.platform != "win32": pytest.skip(..., allow_module_level=True)`。
   （事故：run 40066946185 Ubuntu 腿收集即炸 ×2——v4 快速续跑契约、
   worker namespace 集成。）
2. **引用仓库文件必须用仓库相对路径**。封存记录里的绝对路径键
   （`E:\Seed\...`）在任何非本机上都 fail-closed。
   （事故：n02_c4、plan142_face 等 12 条 deselect 的根因。）
3. **路径分隔符不得参与摘要与计数**（`\` vs `/` 在 Linux/Windows 不同）。
   （事故：n5_17_j、n5_20、n4_05。）
4. **Windows 行为契约测试**（断言 CR 产生等）必须 `skipif(sys.platform != "win32")`。
   （事故：n6_10/12。）
5. **平台敏感的阈值/浮点比较必须带容差**：admission 类判定用
   `math.isclose`（先例：`taiji/interaction_group_online.py` 的
   `ADMISSION_FLOAT_TOLERANCE`，owner 2026-10-25 裁定方案乙）。
   **放宽门必须走 rebaseline 记账**：在 `plans/manifests/` 新增一次性写入、
   不回写的记账件（带 `run_conditions`，否则运行条件门会判红）并在台账记一条；
   能拆开「构造上必相等」与「含舍入噪声」两半的就拆开，只给后者容差
   （先例：D-20261220-706 relation 两测前 16 列逐位、末 2 列 `4·eps·max(1, |值|)`）。
   （事故：relation 两测同提交三次两红一绿；D-20261111-08 曾因"未走正式
   rebaseline manifest"撤回未经实测的 8 ULP 容差。）structural-gain 门族的翻红
   **不是**浮点，加容差治不了——真因见第 6 条。
6. **新评测与新测试一律显式传代价，不得依赖 tick 跨度默认值**：凡经
   `project_native_adapter_episode` 投影回合，都传 `resource_cost_by_event_id`
   （先例：一次执行的 Workbench 动作记 1 单位，
   `test_workbench_action_cost_is_stated_not_perceived`）。默认投影取感知
   事件的 tick 跨度，而 assembly 边界由工具结果的感觉哈希
   （`sha256(工具名 + 返回内容)`）驱动：仓库内容或平台一变，跨度就在 1 与 2
   个 tick 之间跳，回合代价在预算刀锋上翻转。判别签名：换腿随机的红，且
   紧跟改动仓库内容的提交。owner 2026-12-19 裁定（D-20261219-704）：旧核心
   的这层耦合暂不解耦、记为已知边界。
   （事故：族 A 六门 2026-09 至 12-19 反复翻红，三轮误归因为浮点与 runner
   机型；定案 D-20261219-703。）

## 2. 新消费面/新文档的登记义务

1. **新文件消费 stop_reason**（写 payload、断言 reason、聚合 reason）：
   必须当天登记进
   `scripts/training/audit_taiji_b0_n2_stop_reason_disposition.py` 的
   `EXPECTED_CONSUMERS`（已处置）或 `PENDING_FRONTIER_CONSUMERS`（R2 前沿），
   并同步 `test_b0_n2_stop_reason_disposition_contract.py` 的钉数与冻结报告。
   （事故：run 40166946185 b0_n2 红——worker 测试未登记。）
2. **新建 `plans/reference/PLAN-*.md`**：判据段必须有含「判据/出口/验收」的
   二级标题（过措辞门），或显式加进
   `test_prereg_wording_corpus_ratchet_contract.py` 的 `FROZEN_INVISIBLE`
   并在注释里留理由。
   （事故：run 40024125106 预注册棘轮红；run 40166946185 又红——3 份新
   R2 收口文档未处理；run 47085843629 第三次红——
   `PLAN-N43_REFLEX_ROBUSTNESS_AND_CONFIRMATION_20261203.md` 的 §4 标题
   不含「判据/出口/验收」，已改为「出口与停止条件」，见 §0.5。）
3. **文档引用 `reports/*.json`**：引用已入库读数时确保该文件在 git 里；
   「计划产出」引用按 n5_38 census 的 planned_output 口径书写。

## 3. 哈希封印纪律

1. 分辨口径：`sha256(path) == 常量` 是**当前值口径**（改文件必须重冻结）；
   `seal_ast.verify_path_pin` 是**历史口径**（旧值留在 git 历史即有效，勿多改）。
   **`.py` 的 AST 哈希钉没有历史回退**——改 .py 后必须把新旧 `ast_hash` 对
   并入重冻结映射。（事故：N1-144 manifest 两枚失败、N1-121 链。）
2. manifest 重冻结只动**活跃钉**（字面量前方 450 字节内出现目标文件
   basename 的路径键钉）；扁平溯源字段（`exclusion_sources.*_sha256`）
   与被字节钉住的结案文档不动。（事故：首轮粗替换引发 104 枚钉上钉级联。）
3. 封存记录引用产物时确认产物已入库；未入库产物（checkpoints、在飞
   jsonl）的哈希钉在任何 runner 上都无法核验。
4. **遗留证据的绝对路径字段**（本规则设立前写入的 runner_path、
   boot_audit_path、boot_accounting_sources 等）：校验方接
   `seal_ast.resolve_recorded_path` 跨机归位＋`seal_ast.verify_path_pin`
   历史取证＋`seal_ast.rendering_tolerant_match` 渲染容忍（先例：R2
   source_revision 链，2026-10-25 owner 裁定）；**不要**重写已入库证据
   文件本身（哈希链会级联）。新证据一律仓库相对路径（§1.2）。
5. **训练治理面文件**（run_taiji_r2_*、taiji_r2_dialogue_continuation_
   extension.py 等）默认冻结；R2 结案后的owner 授权例外修改须在代码
   注释里写明裁定出处与语义转变（部署面活校验→来源出处核验）。

## 4. deselect 清单纪律

1. 清单在 `ci.yml` **两处 env（test 与 test-windows）必须逐条一致**；
   改动后必须跑 `scripts/training/verify_ci_deselect_list.py` 全命中。
2. **摘除**一条须「本机 + CI 双绿」证据；**新增**一条须写明族属与重启条件。
3. 判别「本机绿/CI 红」用 LF worktree，不用本机（本机 E:\Seed 的存在会
   骗过路径映射与产物判定）。
4. 训练治理面（`run_taiji_r2_*`、`taiji_r2_resume_ledger_anchor.py`、
   `taiji_r2_dialogue_continuation_extension.py` 及其契约测试）不改、
   不代提交其证据（reports/ 在飞读数归收口流程）。
5. **清单旁的说明只能写在块标量之外**：`DSH_CI_DESELECT: >-` 里以 `#`
   开头的行是值、不是 YAML 注释——它会被折叠进同一条命令行，shell 把从
   `#` 到行尾当注释，其后的 `--deselect` 全部丢失，而命令照常成功退出。
   `verify_ci_deselect_list.py` 现对块标量内嵌注释判 exit 2。**验收 deselect
   看 run 日志里的实际命令行与 `N deselected` 计数**，不能只看 YAML 文本
   或守卫的条数。（事故：2026-12-11 新增的六条 Windows 侧 deselect 从未
   生效，八天后才发现——D-20261211-702、D-20261219-703。）

## 5. 并行会话纪律

1. 提交只圈自己的文件（`git add <具体路径>`），他人未提交的在飞改动
   （taiji-harness、roadmap 等）不捎带。
   **共享 index 危险（2026-10-25 实际发生）**：并行会话可能已把它的文件
   `git add` 进共享暂存区——`git commit` 会把整个 index 一起带走（事故：
   e3d0ef588 把我的 b0 收口与他人的 plan173 7144 行卷进同一提交，提交
   信息还归属了对方）。防御：commit 前必须 `git diff --cached --stat`
   复核暂存区，或用 `git commit -- <自己的路径>` 只提交指定路径。
2. 推送前 `git log origin/main..HEAD` 过一眼——并行会话可能已推进 main；
   自己的修复不覆盖别人的漂移，别人的漂移按第 2 节登记义务收口或留言交回。
3. 并行会话停机前：worktree/临时目录清干净（每次残留 ≈2–3G）。

## 6. 违规的真实成本

一次 CI 红的修复周期 = 2.5 小时级 runner 等待 + 定位 + 返工 + 再一轮验证。
2026-10-23～25 的修绿轮共消耗 **12 个 CI run、约 30 小时墙钟**，其中约
三分之一的红来自「新测试/新文档未按第 1、2 节登记义务执行」。这些义务
单条成本分钟级——按本文件执行就是把小时级返工换成分钟级预检。

**2026-12-03 修绿账（两笔，均已收口）**：

| run | 红因 | 定因方式 | 修法 |
|---|---|---|---|
| 47085843629 | `PLAN-N43_...20261203.md` 缺判据/出口级标题（§2.2 第三次） | 日志断言原文 | 改标题为「出口与停止条件」 |
| 47116754069 | 中性出生断言 `== 0.0` 实测 3.725e-09（BLAS 归约顺序变） | 下载 junit artifact 解析唯一失败用例 | 拆成零通路结构断言 + 8 ULP 容差 |

收口证据：`ff4555fa2` 上 `CI`（2h9m）、`CI fast lint`、`m7-ci` 三线全绿。
教训：**红因定位不要靠猜日志尾部**——`--log-failed` 只给 summary step，
真正的失败用例在 artifact 的 junit 里（`test-results-3.12`），下载解析一次
就能拿到唯一失败名，比翻 4 小时日志快一个数量级。

**2026-12-19 修绿账（已收口，D-20261219-703／704）**：

| run | 红因 | 定因方式 | 修法 |
|---|---|---|---|
| 50247220157 | README 改版换掉命名契约守护的身份句（两腿，确定性） | 两腿都红，与平台无关 | 首句并回身份句；规范文档与测试不动 |
| 50229988007／50247220157 | 族 A 六门换腿随机翻红：动作代价取自感觉哈希驱动的 tick 跨度 | 逐环实读代价来源；线程数 1／2／4 对照读数逐位相同 | 评估侧显式记单位代价＋回归钉；阈值与断言未放宽 |

收口证据：`3c7edd8dc` 上 `CI`（Linux 6138 passed、Windows 6161 passed，0 failed）、
`CI fast lint`、`m7-ci` 三线全绿。教训：**刀锋型翻红先追"这个量从哪来"，
不要叠容差**（第 1 节第 6 条）。三轮误归因（浮点噪声、池机型异质、上游数值
差异）累计叠了 ULP 容差、isclose、预算上调与一侧 deselect 四层补丁，都没
碰到真正会动的量。
