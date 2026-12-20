# CI 浮点判侧证据包（族 A 第五例）——供 owner 裁定

> 文档状态：[证据] — 只作机器读数；不发布当前队首。

> 2026-12-19 **根因定案**：族 A 六门的翻红既不是浮点噪声、也不是 runner 机型——动作的
> `resource_cost` 取自感知事件的 tick 跨度，而跨度由工具结果的感觉哈希驱动；已在评估侧
> 改为显式单位代价。§二、§三的归因自此被取代，定案见 §六与
> [D-20261219-703](../../reference/DECISION-LEDGER_20261109.md)。owner 已于同日对 §六
> 留下的三点作出裁定，见 [D-20261219-704](../../reference/DECISION-LEDGER_20261109.md)。
> 2026-12-20：§一的 relation 两测与六门**不同因**，仍在两腿 deselect；其"先取证再定
> 容差"因 deselect 而取不到读数，已另建按需取证工作流，见 §七与
> [D-20261220-705](../../reference/DECISION-LEDGER_20261109.md)。

状态：**owner 已于 2026-10-25 裁定方案乙并实施**（admission 阈值判定改
`math.isclose` 相对容差，`taiji/interaction_group_online.py` 的
`ADMISSION_FLOAT_TOLERANCE = 1e-12`；族 A 全部 8 条 deselect 同日摘除，
红绿语义钉在 `test_interaction_group_online` 的
`test_online_admission_thresholds_absorb_cross_platform_float_noise`）。
本文件保留为裁定留痕与实施依据。
背景：2026-10-24/25 CI 修绿期间，8 条测试因跨 runner 浮点判侧翻转入 deselect
（ci.yml 批次三「族 A 第五例」），按批次一⑤先例「不修核心库＝不动研究语义」搁置。

## 一、翻转记录（同一提交、不同 runner、结论相反）

### relation 两测（Ubuntu 腿）

| run（同一提交 ad12c2e02） | 腿 | 结果 |
|---|---|---|
| 40024125106 attempt 1 | Ubuntu | **红**×2（`assert False`） |
| 40024125106 attempt 4 | Ubuntu | 绿×2 |
| 40075515421 attempt 2 | Ubuntu | **红**×2（`assert False`） |

- `test_native_local_relation_contract.py::test_relation_credit_cut_terminal_sources_and_reuse`
- `test_native_relation_confirmation_contract.py::test_each_seed_terminal_and_cut_observation_branch`

同提交的 Windows 腿（1h22m／1h24m／1h34m／1h50m 四轮）与本机（torch 2.13.0+cpu，
7/7 通过、3.88s）稳定绿。三次 Ubuntu 两红一绿＝公开 runner 池硬件轮换下约五五开。

### structural-gain 门族 5 条（Windows 腿）

| run（同一提交 a3ce9beb8） | 腿 | 结果 |
|---|---|---|
| 40087142025 | Windows | **红**×5 |
| 40096384119 | Windows | 绿×5 |

- `test_cross_domain_structural_gain.py::test_cross_domain_structural_gain_gate`
- `test_interaction_group_multifamily.py::test_interaction_group_multifamily_leave_one_out_gate`
- `test_online_interaction_structural_bridge.py::test_online_interaction_structural_bridge_gate`
- `test_structural_workspace_net_gain.py::test_structural_workspace_net_gain_gate`
- `test_terminal_three_domain_governance.py::test_terminal_three_domain_governance_gate`

报错签名：五条中的四条同报 `online structural bridge requires two applied feedbacks`，
multifamily 报 `selector did not choose a group for held-out complement`。
本机 5/5 绿（146s）。两轮绿后第三轮翻红＝runner 池内 CPU/BLAS 差异。

## 二、代码位点与机制

`taiji/interaction_group_online.py:311` 与 `:550`：`minimum_interaction` 默认 0.0
配**严格 `<`** 比较。跨平台浮点（不同 CPU 的 SUMM 顺序／BLAS 内核）在阈值附近
算出任何微小负值（哪怕 1e-18）即被判到另一侧——批次一⑤已登记此机制（族 A 第四例
`test_continuous_structural_growth` 同根）。

历史判例一：H19c（2026-09-30）放弃 3.10 腿，直接原因即
`test_interaction_group_multifamily` 在 3.10 与 3.12 因「浮点/容器迭代边界」判到
不同侧且本机无法复现。
历史判例二：⑤（㊵-469）当时裁定「不修核心库：那会动研究语义（接纳阈值本身）」。

## 三、待取证据（裁定后实施阶段的第一步）

现有 CI 失败只出断言消息、无浮点读数。需在 runner 上插桩复测取到：
1. `minimum_interaction` 判侧处的实际浮点差值与符号（预期量级 1e-16～1e-18）；
2. 翻转发生在 `< 0` 边界还是 `< threshold` 边界（决定容差写法）；
3. multifamily 的容器迭代顺序敏感性是否独立于浮点（3.10 判例提示可能双因）。

**2026-10-25 插桩读数到位（run 40185913504，Ubuntu）**：
`reason=feedback_resource_cost_exceeds_admission_budget, realized_interaction=0.6000000000000001,
uncertainty=1.165359456941537, resource_cost=3.0`——与静态分析吻合（interaction 门 0.6 vs 0.1
余量巨大、uncertainty 1.165 < 1.25 均安全），拒绝来自 **resource_cost 门：第二个 episode
(d,e) 的资源消耗 3.0 精确超过 admission 预算 2.0**。而 40171918472 的 Ubuntu 绿过同一测——
机制＝上游模型数值的平台差异改变 `select` 结果 → 不同候选 → episode 资源消耗不同（有时
≤2.0 有时 =3.0），量级型发散而非渲染噪声，isclose 容差不适用。**归 owner 二次裁定**：
（i）该 eval 的 `maximum_resource_cost` 2.0 提到覆盖 (d,e) 家族固有消耗（参数级修正，
不改结构增益判据）；或（ii）`_extend_online_feedbacks` 的两轮 select 确定化（钉住与
第一轮一致的候选路径）。裁定前该测保持 deselect。

**2026-10-25 二次裁定落地**：owner 裁 (i)——该 eval 扩展相 admission 资源预算
2.0→4.0（eval_taiji_continuous_structural_growth.py 的 evaluate()，判据本身
不变，本机绿 47.65s），deselect 条目摘除。
另：本轮 b0_n2 又接两次登记（N1-167/168 收口脚本，registry 94/pending 12/live 106）——
并行会话结案波仍在落盘，按 CI_CONTRACT_RULES §2.1 逐波收口。
**2026-10-25 静态分析更新（continuous_structural_growth 专属）**：方案乙
（isclose 1e-12）实施后该测在 run 40166946185 Ubuntu 仍翻一次、在
499c3892f 又绿——但静态分析**基本排除阈值门**：该 eval 的
`realized_interaction = derived_score − _single_score(first) − _single_score(second)`，
其中 derived_score 有 1e-12 护栏精确等于 1.0、`_single_score` 是纯常量函数
（0.2），realized ≈ 0.6 对 minimum 0.1 余量巨大，三道阈值门都在远离边界的
安全区。真因指向**candidate 生命周期语义**：第二个 second-cycle feedback
`(d,e)` 与第一个已准入的 `(a,e)` 共享成员 e，e 被观察后 `(d,e)` 候选的命运
取决于 learner 状态，而上游 torch 数值的平台差异会改变 select 的候选组成。
此层属研究语义（candidate 生命周期），归 owner 裁定；诊断插桩
（`eval_taiji_continuous_structural_growth.py:152`，断言携带
admission.reason 与三阈值读数）已在其树上，下次翻红直接读出确切 reason。
另注意：其「Linux 稳定红」旧认知已被推翻——isclose 前后各红绿交替一次，
实为间歇性（runner 池硬件轮换放大的上游数值差异）。

## 四、补丁草案（裁定同意后才实施）

- 方案甲（最小）：两处严格 `<` 改带绝对容差比较（如 `< -1e-12`），
  并在该处注释「跨平台容差，owner 2026-10-XX 裁准」；同时更新批次一⑤的
  deselect 重启条件并摘除族 A 全部 8 条。
- 方案乙：admission 判定改 `math.isclose`（相对容差）——语义更平滑但改动面大。
- 方案丙：不修库，把 8 条维持 deselect 至下次语义版本一并处理（现状）。

## 五、附带事项：预注册措辞棘轮的 224 份隐形文档（G74②）

批次三重冻后 `plans/reference/PLAN-*.md` 共 329 份＝105 ok／224 invisible／
0 ambiguous。G74② 的逐份措辞修复归人判；agent 只提供批次建议：
- 修法模板（已在该棘轮测试断言中）：给判据段加一个含「判据/出口/验收」的二级标题；
- 建议批次：①N1 训练链（PLAN-N1-0xx～1xx，约 120 份，模板化程度最高）；
  ②N1 run/N3/N5 面（约 80 份）；③C2/N02/N3 裁定书（约 24 份，需逐份语义核）。
  每修一份即从 FROZEN_INVISIBLE 白名单删除对应名（棘轮只许单向收紧）。

## 六、2026-12-19 根因定案：代价取自感觉哈希驱动的 tick 跨度

**现象**：`08589cca5`（纯文档提交）使 Linux 腿六门红、Windows 腿绿；`b651a3400`
（README 改版）使 Windows 腿五门红、Linux 腿绿。相邻两个提交换腿换方向，且都
刚好改动了仓库里的文件。

**链路（逐环实读，不是推断）**：

| 环 | 位点 | 事实 |
|---|---|---|
| 感觉字节 | `seed_platform/workbench.py::_sensation` | `sha256(工具名 + 完整返回结果)[:2] % N`；`workspace.search`／`read`／`stat` 的返回结果就是工作区的真实文件列表与内容 |
| 边界判定 | `taiji/perception.py::_predictive_signal` | `boundary_score >= boundary_threshold_state`；分数是余弦变化量、惊讶、新颖度的加权和 |
| 事件跨度 | `LearnedPerception.observe` → `adapter._record_percept_lineage` | `duration = _assembly_duration`（自上一边界以来的观察次数），`start_tick = tick − duration + 1` |
| 迹代价 | `taiji/interaction_groups.py::project_native_adapter_episode` | 未显式给代价时取 `max(1, end_tick − start_tick + 1)` |
| 准入 | `InteractionGroupOnlineLearner._rejection_reason` | `resource_cost > 2.0` 即拒 ⇒ `_run_online_feedbacks` 报 `requires two applied feedbacks` |

本机 (b,e) 回合的读数：边界分数 0.130／0.629／0.707／0.576，阈值 0.550／0.550／
0.573／0.594，事件跨度 `[1-1] [1-2] [3-3] [4-4]`——被归属的两个动作事件各跨 1 tick，
合计恰好 `2.0 == 2.0`。最近的一次判定差 0.018，**不是浮点噪声**；torch 线程数取
1／2／4，全部读数逐位相同。

**对既有归因的裁定**：

- §二「跨平台浮点在阈值附近算出微小负值」——不成立。三个阈值门的真实边距分别是
  interaction 0.5、uncertainty 0.04–0.06、cost 0.0；容差 1e-12 碰不到真正会动的量。
- §三「resource_cost=3.0 精确超预算 2.0」——读数正确，是本轮定案的起点；但
  「上游模型数值的平台差异改变 select 候选致 episode 消耗摆动」不成立：候选没变，
  变的是某个事件多跨了 1 tick。
- [D-20261211-702](../../reference/DECISION-LEDGER_20261109.md)「池机型异质」——被取代：
  12-18 的 Linux 腿也红，且两次翻红都紧跟改动仓库内容的提交。
- 2026-09-15 的诊断（9/9 case 边距为 0）——刀锋找对了，只是把移动量估成了 ±1e-12；
  实际移动是整一个 tick。

**修复**：`scripts/training/eval_taiji_interaction_groups.py::_run_workbench_episode` 经
`project_native_adapter_episode(resource_cost_by_event_id=…)` 给每次执行的 Workbench
动作记 1 个资源单位。阈值、比较符、契约测试与 owner 2026-10-25 的预算裁定 (i) 均未改动。
回归钉：`tests/taiji_native/test_interaction_group_workbench.py::test_workbench_action_cost_is_stated_not_perceived`
（未修复代码上实跑 `[3.0, 4.0]` 红）。

**留给 owner 的两点**：

1. 裁定 (i)（`controller.maximum_resource_cost = 4.0`）的前提已不存在：扩展相两轮
   回合的代价现在恒为 2.0。收回 2.0 会改变该报告的 checkpoint 摘要字段，故本轮未动。
2. 核心层的耦合未动：`percept.duration` 既是"这段感知持续了多久"，又经默认投影成了
   "这个动作花了多少资源"。任何把 tick 跨度当资源量的消费者，都会继承工作区内容哈希
   带来的不确定性。是否在核心层把两者解耦，归 owner。

**owner 裁定（2026-12-19，[D-20261219-704](../../reference/DECISION-LEDGER_20261109.md)）**：

- 第 1 点——4.0 维持、不收回 2.0，理由是避免无谓改动历史封存报告的 checkpoint 摘要。
- 第 2 点——核心层暂不解耦，记为冻结旧核心的已知边界；**后续新评测一律显式传代价**。
- 另：D-20261211-702 的处置（移除从未生效的六条 Windows 侧 deselect，两腿清单恒等
  149＝149）批准保留，该条就此关闭。

## 七、relation 两测：取证死锁、取证工具与读数（2026-12-20，[D-20261220-705](../../reference/DECISION-LEDGER_20261109.md)）

§一的 relation 两测与 §六的六门**不同因**：它们不走 Workbench／感知／迹投影，门是
`torch.equal`——`relation_inputs(terminal_per_source=True)` 的各行逐位相等
（[D-20261111-08](../../reference/DECISION-LEDGER_20261109.md) 撤回了未经校准的 8 ULP
容差，定的是"先取证，再定容差"）。

**死锁**：D-08 把读数来源写成"下一次 CI 若这两条红"。两条测试在两腿都是 deselect
条目，CI 上不跑，红不会发生，读数自 11-11 起取不到。

**机理（读码）**：终局门把末行 `expand` 成 L 行再做矩阵乘与行内函数。行间逐位相等
因此依赖数值内核对所有行走同一条求和路径——这是内核实现性质，不是机制的数学性质。
块形状 18×18＝16 个 embedding 列（同一行的展开）＋`confidence`＋`expected` 两列（来自矩阵乘）。

**取证工具**：`.github/workflows/relation-gate-forensics.yml`（`workflow_dispatch`，
不进 CI 门，job 级 `continue-on-error`）。Actions → relation-gate-forensics → Run
workflow：五种 runner（`ubuntu-latest`／`24.04`／`22.04`／`24.04-arm`／`windows-latest`）
各跑 6 条内核路径（x86；ARM 只跑 native）× N 遍。日志里读 `PROBE` 行（分项探针：
不设种子的块、三个固定种子的块各自的行间偏差）与 `READING` 行（两条用例的退出码），
断言载荷在 `--- assertion payloads ---` 之后，原始日志在产物
`relation-gate-forensics-<os>`（保留 90 天）。多跑几次可采到 runner 池里的不同机型。

**本机读数（AMD／Windows／torch 2.13.0+cpu MKL）**：`ATEN_CPU_CAPABILITY` ×
`MKL_ENABLE_INSTRUCTIONS` 9 组开关下行间偏差全部为 0，复现不出 Ubuntu 的红；同一行按
1 行对 18 行 GEMM 计算相差 2.98e-08–1.79e-07——逐位结果确实随内核路径变。

**runner 读数（run `50510308566` 每路径 1 遍；run `50511609360` 每路径 5 遍）**：

| runner | CPU | 不设种子的一条：红／跑 | 种子固定的一条：红／跑 | 偏差签名 |
|---|---|---|---|---|
| ubuntu-latest | 首轮 Intel Xeon 8573C；次轮 AMD EPYC 9V45 | 19／31 | 1／31（首轮落在 Intel 机） | 行 16、17 |
| ubuntu-24.04 | AMD EPYC 9V45 | 20／31 | 0／31 | 首轮探针 1.19e-07，行 16、17 |
| ubuntu-22.04 | AMD EPYC 9V45（首轮）／9V74（次轮） | 19／32 | 0／32 | 行 16、17 |
| ubuntu-24.04-arm | Neoverse（SVE128） | 0／8 | 0／8 | 0 |
| windows-latest | x64（两轮分别报 AVX2、AVX512 能力） | 0／45 | 0／45 | 0（6 条内核路径全 0） |

Linux x86 合计 104 次里 59 次红，58 次是不设种子的一条、1 次是种子固定的一条（首轮
Intel 机）。每一次失败的载荷完全同型：`spread` 只取 2.98e-08 或 5.96e-08（float32 在
0.25–0.5、0.5–1 两个区间的 1 个 ULP），`flat_index = 305`（第 16 行、`expected` 列）。
次轮探针里三个固定种子的块在 AMD 机上逐次为 0，非零读数全部来自不设种子的块——
差不差最后一位取决于操作数数值。`ATEN_CPU_CAPABILITY`、`MKL_ENABLE_INSTRUCTIONS`
的 6 组开关都不改变结论：它是 Linux x86_64 构建上的普遍性质，不是某一个指令集内核独有。

**定性（依 D-08 §4 的判别规则）**：**浮点归约噪声**——偏差是 1 个 ULP、只落在矩阵乘
M 维的尾部两行、随操作数数值与平台构建而现、Windows 与 ARM64 上为 0；行间没有任何
结构性依赖。"行间确有依赖 ⇒ 判真错"一支被排除。

**裁定（归 owner）**：

- **甲（推荐）**：给门设与 dtype 相关的容差并走 rebaseline 记账，随后摘除两条
  deselect（清单 149→147，须本机与 CI 双绿）。建议把门拆成两半：前 16 列是同一行的
  展开，保持逐位相等；末两列来自矩阵乘，要求 `|Δ| ≤ 4·eps·max(1, |值|)`（float32 下
  4.77e-07；实测最大 5.96e-08，探针里最大 1.19e-07，余量 ≥ 4 倍）。零核心改动。
- **乙**：改 `relation_inputs`，终局行只算一次再 expand 结果——行间相等由构造保证，
  数学语义不变；但现机上的逐位输出会差最后一位（1 行对 18 行 GEMM 实测相差最高
  1.79e-07），属动冻结旧核心与封存证据的可比性。
- **丙**：维持 deselect，只更正归因。代价是两条用例里的 credit-cut 梯度断言在 CI 上
  继续不被验证。

## 八、relation 两测：owner 裁定甲与落地（2026-12-20，[D-20261220-706](../../reference/DECISION-LEDGER_20261109.md)）

**裁定**：owner 2026-12-20 选**甲**（§七的三个选项）——给门设与 dtype 相关的容差并走
rebaseline 记账，随后摘除两条 deselect（清单 149→147，须本机与 CI 双绿）。

**落地**（只改测试，零核心改动）：`tests/taiji_native/_native_relation_fixtures.py`
新增 `assert_terminal_gate(block, embedding_columns)`，两条契约测试改为调用它：

- 前 `model.config.embedding`＝16 列（同一终局观察按行展开）保持**逐位相等**；
- 末 2 列（`confidence`／`expected`，矩阵乘来）`|Δ| ≤ 4·eps(dtype)·max(1, max|derived|)`；
- 红绿语义钉 `test_terminal_gate_is_dtype_relative_and_keeps_embedded_rows_exact`：
  4·eps 放行、5·eps 拒、embedding 列差 4·eps 拒、量级放大使 12·eps 放行；
- rebaseline 记账：`plans/manifests/relation_terminal_gate_rebaseline_20261220.json`
  （一次性写入、不回写；`torch_intraop_threads=1`，运行条件门零违规）。

**故障注入（证明新门能拒）**：Linux runner 签名（16–17 行、`expected` 列、+1 ULP）
旧门拒／新门放行；16–17 行、`embedding` 列、+1 ULP 新门仍拒；16–17 行、`expected` 列、
+6·eps 新门仍拒。

**验证（干净 LF worktree，HEAD `93234c4bb` + 3 个测试文件）**：共用夹具模块的 11 个
测试文件 **40 passed**；ruff／black 通过；控制台字形普查 17 passed＋1 个既有 deselect 红
（只扫 `scripts/`／`taiji/`／`seed/`／`api/`，与本次无关）；deselect 守卫 149 条全命中。

**完成（CI 验收）**：第一步改门 + 记账（`9dc5cead2`，主 CI run `50575408444`：Linux 6139
passed／149 deselected，Windows 6162 passed／152 deselected，全绿）；第二步从 `ci.yml`
两个 env 块摘除两条 relation deselect（`ac9f0b946`，主 CI run `50596701766`：Linux 6141
passed／157 skipped／147 deselected，Windows 6164 passed／141 skipped／150 deselected，
全绿）。两腿 junit 产物中两条 relation 契约与红绿语义钉均 ok；D-20261111-08 的"先取证
再定容差"至此结案，清单 147 条×两腿。
