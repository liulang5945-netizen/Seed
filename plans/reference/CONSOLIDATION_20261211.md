# Taiji / Seed 推进收束与阶段盘点（2026-12-11）

> [收束·阶段总账] — 2026-12-11。总结 `2026-12-08 → 2026-12-11` 的推进：**`v6` 主线已落地提交并在首轮真实零扰动自然生长后按墙钟收训**；**`v6` 自校准/设备激活与 `TaijiEventGraphV7` 模块化重写已在工作树完成并通过本地门禁（尚未提交）**；**`v7` 阶段一蒸馏 → 纯 v7 续训已跑过 A/B 两段（B 段在 `step=12,800` 进程退出、续跑点已留）**；同期完成一次全量质量审计，5 项 P0 修复已合入主线（`16bf3aae2`）。本页只做收束与指针，不改变任何已提交契约；历史阶段边界见 [CONSOLIDATION_20261126](CONSOLIDATION_20261126.md)。

## 1. 提交面与时间线

| 时间（+08:00） | 提交 | 内容 |
|---|---|---|
| 2026-12-08 20:48 | `64d692624` | `v5` 生长：SVD credit-rank 阈值跨平台确定化（本次收束的基线） |
| 2026-12-10 16:14 | `3d6c64897` | **`v6` 落地**：`TaijiEventGraphV6`、五轴自然生长、22 条运行时对齐、`v5→v6` 蒸馏/评测/启动器、2 个 v6 测试文件、README 里程碑（14 文件） |
| 2026-12-10 17:31 | `a182a8ce1` | 产品官网按 `TaijiEventGraphV6` 事实重写内容（`design/seed-product-site/`） |
| 2026-12-10 17:57 | `615bac231` | 官网新增原理图与中英双语（`content.js` 单文案源 + 漂移检测） |
| 2026-12-11 13:0x | `16bf3aae2` | **质量修复合入**：认证中间件异常透传、会话 id 校验、恢复后 dynamics 归整、N36 build 一次性、R2 归档读取回退（12 文件，+411/−40；详见 [QA 报告](../../reports/QA_FULL_TEST_20261210.md)） |

> 时点提醒：`plans/MAINLINE.md` §0.3′ 的 `N31–N37` 队列写于 2026-11-26；`v5 / v6 / v7` 是其后以 `README`＋`plans/reference` 报告承载的算法主线，**不是** N 队列的延续编号。

## 2. `v6` 收束（训练与证据）

- **训练形态**：`scripts/training/distill_v5_to_v6_stage1.py`，`v6_seed_small`（`d_model=192` 起点），`B=32 / L=512`，CPU `threads=12`，`--continue-lr-schedule --no-warmstart-organ --enable-equal-prune --prune-every-evals 16 --grow-pressure-threshold 0.45 --grow-bus-step 16 --grow-max-units-delta 16 --max-wall-s 10800`，从 `step=65,200` 续训。
- **终止方式**：`step=75,310` 触发 `--max-wall-s 10800`（3h）**干净停止**（不是崩溃、不是能力门）；`data/v6_stage1_local/` 在 2026-12-10 18:54 生成本轮 scorecard。
- **结构变化**：全程 **1 次**生长——`step=64,000` `bus_dim 192→224`、参数 `8,078,173 → 10,785,277`（零扰动，`val 1.3757 → 1.3758`，见 `data/v6_stage1_local/growth_receipts.jsonl`）；**0 次**等权修剪（该目录无 `prune_receipts.jsonl`）。
- **收尾读数**（`opt_step=75,000`，`total_params=10,785,277`，`d_model=224 / d_ref=192`，4 组 × `u=96` / `rank=24`，1 serial stage / 1 expr layer / 3 evidence heads / `work_buffer=64`）：
  - 语言：`val_v9_16x8x512 bpb=1.8633`（ce `1.2916`）、`val_v7_8x8x512 bpb=2.3522`、上下文 `128/256/512 bpb=2.0573/2.0175/1.9599`；
  - 复制/世界：in-context `gap75 +0.6273 bpb`（`gap147 −0.0797 / gap219 −0.1272`），`world_pred cos_next=0.9342 / mse=0.01181`，证据读出 `discrimination=0.1589 / cross_topic=0.6338`；
  - 六域 `bpb`：`modern_zh 1.3837 / qa 1.9537 / math 1.6017 / python 2.2881 / english 1.7363 / classical 2.7335`；
  - 生成：greedy UTF-8 合法率 `0.97–1.0`（`zh_math/en_prose/py_code = 1.0`），`dist3` 仍为局部复读（`py 0.36 / incontext_mem 0.47`）。
  - 与 `opt_step=50,200` 的旧 scorecard 相比：`val_v9 1.9325→1.8633`、`gap75 0.5291→0.6273`、`modern_zh 1.4614→1.3837`、`world cos 0.9263→0.9342` 均改善；`math_logic 1.5300→1.6017`、`cross_topic 0.7427→0.6338` 变差（后者是证据读出跨话题分离度，非能力门）。
- **口径提醒（沿用 `.workbuddy/memory/2026-12-10.md` 工作日志）**：`ctrl_val_loss` 是同一验证流按 7:3 切出的**后 30% 控制器切片**，不是独立对照臂，对外材料不得写成「对照模型」。
- **证据边界**：`data/` 被 `.gitignore` 整目录忽略（CI 契约 §2.3），以上均为**本机读数**，不可作为跨机复现证据；可跨机的只有提交里的代码/测试与 [QA 报告](../../reports/QA_FULL_TEST_20261210.md) 的复现口径。

## 3. `v6` 生长后自校准与设备激活（工作树未提交）

- `taiji/v6_self_calibration.py`（444 行，新增）：**与等权修剪解耦的连续稳态自校准 `g∈[0,1]`**——新生长块先 `settling`（默认 4 次 eval，`g=1.0`）→ 逐步下探（`probe_step=0.25`）→ 在线联合 eval 检出承重阻力即停在 `resting_equilibrium`（不 rollback、保留已学记忆）→ 一路零阻力到 `g=0` 才**物理切除**该冗余子块；后续容量压力按 `0.5→0.75→1.0` 先唤醒储备，再用观测到的保留率调整生长步幅。
- 未提交的配套改动（`git diff --stat`）：`taiji/event_graph_v6.py +1,676`（稳态 gate bank、旧 capsule 默认 `g=1.0` 严格加载、serial/expr 结构面、GRU gate 扩宽等）、`v6_growth_controller.py +33`、`event_v6_runtime.py +14`、`distill_v5_to_v6_stage1.py +353`（含 `_rebuild_adamw_preserving_state_v6` 扩展）、`plans/reference/CURRICULUM-CORPUS-PLAN_20261203.md +71`。
- 验证：`tests/test_v6_self_calibration_and_device_activation_20261210.py`（367 行）与 v7 测试合计 **16/16 passed（6.2s）**；`ruff` / `black --check` 对 17 个新增文件全绿。
- 风险：这些改动与**已提交** `event_graph_v6.py` 同文件，建议作为独立的 `feat(v6-growth)` 提交并附「旧 capsule 仍严格加载、action 档恢复语义不变」的回归读数；训练进程当时已加载旧代码，未受污染。

## 4. `v7` 开题：模块化事件图 + 表达面弹性（工作树未提交）

- **包结构** `taiji/v7/`（约 8,600 行）：`config`（473）、`model`（2,409）、`event_core`（1,211）、`expr_plane`（895）、`elastic`（392）、`growth_controller`（821）、`homeostasis`（814）、`cognitive_ports`（1,358）、`runtime`（148）、`__init__`（123）。
- **架构要点**（`SCHEMA="taiji-native-event-graph-v7"`）：
  - 表达面改为 **causal depthwise conv + Gated-DeltaNet 递归**（`expr_recurrence` 只有 `"gated_deltanet"`，由 `__post_init__` 强制）；
  - **Matryoshka 弹性投影 + `PrefixEnergyTracker`**：按经验前缀能量比 `ρ` 而不是朴素 `d/d_ref` 缩放，保证「加宽总线 = 零扰动」，并为生长后的 prefix 计算守恒提供判据；
  - **`V7HomeostasisController` + `V7HomeostaticGateBank`**：把 v6 的自校准 `g∈[0,1]` 做成结构性 gate；
  - **生长控制器**：Newey–West HAC 斜率检验 + Bonferroni 临界 t（替代 v6 的固定窗口 t 检验）+ 参数组 warmup 管理器；
  - **12 个运行时端口**（`runtime` + `cognitive_ports`）：时钟域转换、事件时间调度、派生结论存储、证据质量元组、目标树、增量输入流、区间奖励账、内存预算、策略链修订、安全段预算、类型化动作提案、`V7SubjectSession`；
  - 预设：`v7_seed_tiny / v7_seed_small / v7_seed_224 / v7_base`；配置含 `head_dim=32`、`d_cog`、`p_drives=5`、259 字节词表、`patch=4`、`τ={0.1,1,10,100}s`、`δ={0,0.05,0.5}`、`work_buffer_cap=64`、`n_obj_slots=4`、`max_imagine_steps=4`。
  - `V7DeviceActivationProfile`：**设备自适应计算覆盖层**（`compute_budget` / 降宽 `active_d_model` / 组宽 / stage·layer·head 缩放 / `active_wb_cap`），为后续「同一权重、不同算力预算」的部署形态留口。
- **训练/评测/启动器**：`scripts/training/distill_v6_to_v7_stage1.py`（1,419 行：v6 teacher → v7 学生退火字节蒸馏 + cross-event + 弹性正则 + 6 轴生长 + 等权修剪）、`eval_v7_capability_suite.py`（288 行：四支柱 + 域探针，复用 `eval_v5` 的 `DEFAULT_PROMPTS/DOMAIN_PROBES`）、`run_local_v7_stage1.ps1`（`distill/continue`，默认 `v7_seed_224`，teacher `data/v6_stage1_local/best_v6.pt`，v9 课程）。
- **表达后端选型证据**（`data/v7_expr_backend_bench|v7_expr_upper_bound_bench{,_v2,_option_a}/report.json`，`v7_seed_224` / fp32 / CPU / 12 线程）：
  1. 300 步三臂：`diag_real` 237ms/step、`val_v9 3.639`；`diag_complex` 241ms、`3.581`；`block_gru` 434ms、`3.716` ⇒ 对角递归系 **1.80–1.83×** 步速且验证更优；
  2. 600 步上界对比加入 `gated_deltanet`：`diag_complex 3.297` / `block_gru 3.313` / `gated_deltanet 3.524`（首轮），v2 两层探针后差距收敛（`3.308/3.313/3.329`）；
  3. Option A 单跑 `gated_deltanet` 600 步：`val_v9 3.2646`、`copy_recall 3.0007`、305ms/step、`max_grad_norm 4.75`、无 NaN ⇒ 选定 `gated_deltanet`（让步速换长程表达与复制召回）。
- **本机阶段一进展（两段式）**：
  - **A 段（v6→v7 退火蒸馏，`α: 0.35→~1.0`）**：跑至 `step=15,200`（`val_bpb 2.2382`，`kl_loss 0.4563`）；期间两次等权修剪——`step=6,400`：`6,076,199→5,958,331` 参数（−146 units / −29 ranks，`group_fisher_ema`，`post_ctrl_bpb 2.3057`）；`step=15,200`：`5,958,331→5,938,035`（−33 units / −15 ranks，`2.2514`）。
  - **B 段（纯 v7 续训，`--alpha-start 0.0`）**：2026-12-11 12:56 从 `best_v7.pt`（`opt_step=11,800`）resume，`--steps 18200`（目标 `step=30,000`）、v9 课程、`--enable-equal-prune`、`threads=12`、BelowNormal；跑到 **`step=12,800`（`val_bpb 2.2262`，13:21:54）后进程退出**——启动器**未落任何日志**、没有 error 文本与 stop 行，退出原因无法从现场追溯（非本机质量测试所致：同期 CPU 侧仅有限线程的 pytest，且在 13:15 前已结束）。当前 `latest_v7.pt` 停在 `step=12,800`，`best_v7.pt` 仍是 03:27 的 `opt_step=11,800`；续跑可用 `run_local_v7_stage1.ps1 -Mode continue`（从 latest 恢复）。截至 13:30 无 v7 生长 receipt。
  - **该退出的工程结论**：`run_local_v7_stage1.ps1` / `distill_v6_to_v7_stage1.py` 需要「控制台日志落盘（`Tee-Object` 到 `data/v7_stage1_local/train.log`）+ 每 200 步写 `stop_reason`/`elapsed` 收尾行 + 退出码登记」，否则训练中断只能靠猜（本次即如此）。建议与 P0-6 的写端加固一并处理。
  - 本地 scorecard（2026-12-11 10:16，`opt_step=11,800`）：`total_params=5,958,331`、组宽 `58/61/60/59`、秩 `17/17/18/15`、`val_v9 bpb 2.1066`、`ctx512 2.1869`、`gap75 +0.2521`、`world cos 0.5912`、六域 `bpb 1.5667/2.2230/1.5091/2.8276/1.9505/2.9678`。
- **判读（如实）**：v7 当前 `val_v9 2.1066` **落后** v6 收尾的 `1.8633`，原因是换了更小的种子（5.96M vs 10.79M 参数）且只到 `step=12,800`，属**阶段一中间态**，不是与 v6 的可比终点；v7 的增量价值目前体现在表达面弹性、自校准 gate、设备激活覆盖层与运行时端口化，需继续训练与正式能力评测才能给能力判词。
- **未验证/未提交**：`taiji/v7/`、3 个训练/评测脚本、2 个测试、2 个 bench 脚本均为 **untracked**；22 条 v7 运行时合同目前只有测试级保证（`tests/test_v7_math_and_closed_loop_20261210.py` 841 行 / v6 侧 367 行，合计 16 项）。

## 5. 工作树未提交清单（2026-12-11 13:10 时点）

| 类别 | 文件 | 规模 | 建议 |
|---|---|---|---|
| 修改 | `taiji/event_graph_v6.py` / `v6_growth_controller.py` / `event_v6_runtime.py` / `scripts/training/distill_v5_to_v6_stage1.py` | `+1676 / +33 / +14 / +353` 行 | 与 §3 一起作 `feat(v6-growth)` 提交，附回归 |
| 修改 | `plans/reference/CURRICULUM-CORPUS-PLAN_20261203.md` | `+71/−?` 行 | 随 v6/v7 语料定量更新一并提交 |
| 新增 | `taiji/v6_self_calibration.py`＋`tests/test_v6_self_calibration_and_device_activation_20261210.py` | 444 / 367 行 | 同上 |
| 新增 | `taiji/v7/`（10 模块）＋`distill_v6_to_v7_stage1.py`＋`eval_v7_capability_suite.py`＋`run_local_v7_stage1.ps1`＋`tests/test_v7_math_and_closed_loop_20261210.py` | ≈8.6k / 1.4k / 288 / — / 841 行 | 作 `feat(v7)` 提交（v7 主线开题） |
| 新增 | `scripts/archive/bench_v7_expr_backends_fp32.py`、`bench_v7_expr_upper_bound_fp32.py` | — | 随 v7 提交（复现 §4 选型证据） |
| 报告 | `reports/QA_FULL_TEST_20261210.md` | 34KB | **本次已入库** |
| 本地 | `.workbuddy/memory/2026-12-10.md`、`data/v6_stage1_local/`、`data/v7_stage1_local/`、`data/v7_expr_*_bench/` | — | 留本机（`data/` 与 agent 记忆不入库） |

## 6. 质量收束（2026-12-10 全量审计）

- **范围**：主分片 **6,086 项**（root 912 / platform 244 / native 4,930）、9 个 CI 原生验证门（`native_v7 / N7 / N8 / N9 / N10 / N11 / M5 / M6 / internalization` 全 pass）、548 个包内模块导入冒烟、E2E 7 类流程、安全专项与 4 份 `reports/` 证据。
- **红项归因（105）**：Ⓐ R2 归档误伤 20（**本机开发环境触发，非 CI**——干净检出 6,301 项 / 0 收集错误）｜Ⓑ CI deselect 登记的布局迁移/冻结哈希债 65｜Ⓒ 本机工作树残留 2｜Ⓓ 本机环境差异 7｜Ⓔ 测试脚手架缺陷 9｜Ⓕ 需本机训练产物 2。
- **已修复并入主线（`16bf3aae2`）**：P0-2 恢复后 dynamics 未归整导致 Workbench/MCP 首调 503；P0-3 认证中间件把路由异常统一伪装成 503；P0-4 `POST /api/chat/sessions` 未鉴权路径穿越写；P0-1 R2 归档读取回退（本机可完整收集）；P1-5 N36 `build` 非幂等。新增 14 条回归，修复面回归 **128 passed / 0 failed**（无本地 checkpoint 时 1 项按产物缺失失败，补齐后通过）。详见 [QA 报告](../../reports/QA_FULL_TEST_20261210.md) §8。
- **仍开放（按影响排序）**：P0-6 训练写端未捕获 `PermissionError`（外部读 checkpoint 可打死训练）——**v7 训练器同构**（`distill_v6_to_v7_stage1.py:52-55` + 启动器无锁），是当前在飞训练的首要风险；P0-5 不安全反序列化（v7 teacher 加载 `distill_v6_to_v7_stage1.py:59` 仍 `weights_only=False`）；P1-1..P1-4（认证默认策略、首启接管、SSRF、路径护栏）；P1-6（v6 未提交 8 文件 black——本次新增 17 文件已全绿）；P1-7（AST 审计准二次）；P1-9（v6 语义漂移确认）。
- **训练并发纪律（本机实测）**：`python -m pytest` 用 `OMP/MKL/OPENBLAS=2` + Idle 优先级 + 单进程串行；**训练写盘窗口内禁止 `torch.load`/复制读取** `latest_*/best_*`（Windows `os.replace` 会抛 `WinError 5` 打断训练）；只读 `metrics.jsonl`/`growth_diag.jsonl` 安全。

## 7. 风险与下一步（建议顺序）

1. **提交 `v6` 收尾包**（§3）：`v6_self_calibration` + 同文件 diff + 测试；先跑 `pytest tests/test_v6_*` 与 `ruff/black/mypy`，并在提交信息里写清「旧 capsule 严格加载、零扰动」。
2. **提交 `v7` 开题包**（§4）：`taiji/v7/` + 训练/评测/启动器 + 2 测试 + 2 bench 脚本；README 里程碑与 `plans/active/PLAN_INDEX.md` 同步。
3. **修训练写端原子性**（P0-6 延伸）：`distill_v6_to_v7_stage1.py` 的 `_atomic_torch_save` 加 retry/`PermissionError` 捕获，或改「新文件名 + 指针」发布；`run_local_v7_stage1.ps1` 加 `.trainer.lock`/PID 检查。
4. **`v7` 安全加载**：`_load_v6_teacher` 改 `weights_only=True` 或白名单。
5. **续跑 `v7` B 段到 `step=30,000` 并出 `v7_local_scorecard.json`**（从 `latest_v7.pt` 恢复；先给启动器补日志落盘），与 v6 收尾同口径对比，再决定是否进 `eval_v7_capability_suite` 正式评测。
6. **修 README v6 快速开始示例**（`V6SubjectSession.feed_text_stream` 无 `max_new_bytes`、返回体无 `generated_text`；逐字节生成走 `decode_next_byte_logits + op_event_jump`）。见 `.workbuddy/memory/2026-12-10.md` 工作日志。
7. 历史入口：`plans/MAINLINE.md` §0.3′ 与 `MASTER-PLAN.md` 的 `N31–N37` 队列保持 2026-11-26 时点状态，不再改写；v5/v6/v7 的推进以 README＋本页＋`plans/reference` 报告承载。

## 8. 证据索引

- 提交：`3d6c64897`（v6）、`a182a8ce1` / `615bac231`（官网）、`16bf3aae2`（质量修复）；分支 `fix-qa-p0-20261210` 已 ff 合入、worktree `E:\Seed\.agents\worktrees\fix-qa-p0-20261210` 保留。
- v6 本机读数：`data/v6_stage1_local/{metrics,growth_diag,growth_receipts}.jsonl`、`v6_local_scorecard.json`、`best_v6.pt`。
- v7 本机读数：`data/v7_stage1_local/{metrics,growth_diag,prune_receipts}.jsonl`、`v7_local_scorecard.json`、`best_v7.pt/latest_v7.pt`；选型 bench：`data/v7_expr_backend_bench/report.json`、`data/v7_expr_upper_bound_bench{,_v2,_option_a}/report.json`。
- 测试/门禁：`tests/test_v6_event_graph_and_growth_20261208.py`、`tests/test_v6_full_22_live_wiring_audit_20261209.py`、`tests/test_v6_self_calibration_and_device_activation_20261210.py`、`tests/test_v7_math_and_closed_loop_20261210.py`（16 passed）；质量证据见 [QA 报告](../../reports/QA_FULL_TEST_20261210.md)。
- 历史：`plans/reference/CONSOLIDATION_20261126.md`、`CLOSEOUT-N36/N37`、`RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md`。

## 9. 2026-12-11 深夜追加：`v7` 阶段一 L4 R1 收官 → 均衡生长三刀 → R2 本地开跑

- **L4 R1 腿（Colab，已归档）**：`step≈15,162→26,081`（约 11k 步 / 5.2h / ~56k bps），收尾训练口径 `val_bpb 2.1061`（scorecard 16 批口径 `val_v9_16x8x512 bpb 1.9916`）；终态拓扑 `d_model=224`、组宽 `[90,237,68,75]`、秩 `[17,17,18,15]`、`serial=1/expr=1`——**长胖不长深**（group1 61→237，宏观轴零生长）。产物归档 `data/v7_stage1_l4_r1_26k/`（best/latest/scorecard/4×jsonl）。
- **根因三层（`growth_receipts.jsonl` 实证）**：① `evaluate_and_plan` 中 `units` 轴压力独占短路（任一组压力 `>0.45` 且 `<512` 直接 return，宏观轴不可达）；② 宏观瀑布固定堆满顺序（serial 堆满 8 → expr 堆满 6 → 才轮 bus）；③ `settle_steps=4` 过早 probe-down——R1 仅有的两次 `serial_stage` 尝试（`step 17,765/18,395`）皆在宽限内判无效**回滚并锁轴**（两回执 before/after 相同、第 6 号回执又从 `6,061,883` 起步）。
- **三刀修复（全绿入库，v7 套件 13/13）**：`2a9ce5907`（`max_units_per_d_model=1.0` 单组随 `d_model` 封顶 + `max_consecutive_unit_growths=2` 连长让位 + 宏观短板轮转 expr→serial→bus，同台阶按优先级）；`9a281d73d`（`--calib-settle-evals 16`：新生长块 16 eval 宽限后才开始 probe-down）；`17aa21eb6`（**rec_rank 计入连庄计数器**——过 cap 组解锁 rank 无需压力信号，不修则 rank 会独占 R2 开头数个窗口；新增 `test_v7_rank_growth_joins_consecutive_unit_yield`）。
- **RESET_LR 裁定**：无需新开关——脚本默认即「resume＝新 cosine 周期」（`--continue-lr-schedule` 才续旧周期），本地启动器 `-Mode continue` 不加 `-ContinueLrSchedule` 天然满足；Colab 侧同样直接传 `--lr/--min-lr` 即可。
- **R2 本地腿（在飞）**：`data/v7_stage1_r2_local_16k/`，从 R1 `best_v7.pt`（`opt_step=26,081`；60 步 smoke 实证 resume 载入、新周期生效、checkpoint 原子保存、CPU 净吞吐 8.5–9.5k bps）起，16,000 步新 cosine `1.5e-4→2e-5`（warmup 300）、CPU 12 线程 / b32 / L512 / eval-100（val 8/8/6）/ equal-prune on / `--max-wall-s 46800`，**console.log 落盘**（吸收 §4 写端教训）。预期节奏：首个生长窗 ~1.5–3k 步（8 eval warmup window + 平台检验），此后微生长:宏观 ≈ 2:1 轮转，目标三连 `expr 1→2`、`serial 1→2`、`d_model 224→256`。
- **Mimosa 注记（更新）**：补跑的深度审计已封印（`scan-2026-12-11T13-13-54.378Z-497aa4a29d45`，seal `sha256:85b2d9a9…`），覆盖状态 `partial/inconclusive`（威胁建模 0 入口、验证阶段 investigated=0）；全仓 1845 条**未验证静态候选**（high 1190 / medium 348 / low 307），**本次改动的两个文件零命中**。不构成项目安全面结论，候选池待单独分诊。

### 9.1 生长机制全链梳理与机制层缺口（2026-12-11 23:30，R2 在飞，零代码改动）

- **全链（按执行顺序）**：① 信号采集——`observe_step` 每 10 步：逐单元无偏 Group-Fisher `(Σ w·g)²`、梯度范数、饱和度、权重利用率（EMA β=0.85）；每次 eval 做 split-half 固定权重梯度相干性（β=0.65）。② 平台判定——8-eval Newey–West/Bonferroni：val/train 斜率与 LCB、残差、LR 下限、参数预算。③ 轴选择——`units`/`rec_rank`（连长 2 次让位）→ 宏观短板轮转 → 回退。④ 落地——零扰动生长（新单元取随机正交方向，新层输出投影零初始化）＋ 新切片 300 步 LR warmup ＋ 清空平台窗口与 6-eval 冷却。⑤ 验证——宏观轴走自校准门（settle→逐 eval 降门 0.25→`resting_equilibrium` 或切除）；**微观轴（units/rec_rank）控制器内无任何有效性验证**。⑥ 回收——等权修剪（Fisher < 0.15×组中位数，组下限 48 单元、秩下限 8，ctrl val 回归 >0.005 整刀回滚；显著修剪清空平台窗口并把需求系数 ×0.75/×0.9，下限 0.25）。
- **压力公式**：`p_g = sat_g·(½+½·max(0,coh_g))·clamp(rel_g,0.5,1.5)`，`rel_g` 为组均梯度范数相对跨组均值；`util<0.85` 或 `coh<0.15` 则置 0。饱和度在实践中≈1，判别力主要来自 `rel` 与 `coh`——度量的是「被推的力度」，不是容量饱和度。
- **R1 宏观死因实证**（`data/v7_stage1_l4_r1_26k/calibration_receipts.jsonl`）：R1 调度 peak 2.5e-4→2.5e-5／14,000 步；两次 `serial_stage`（opt 17,765 / 18,395，当时 LR≈1.6e-4）都在 settle 4 eval＝168 步后三连降门并切除，`sens_ema` 8.3e-05/5e-06/0 与 6.3e-05/2.5e-05/5e-06（抵抗门限 −1e-4），`retained_ratio=0` 两次 → `zero_retention_excised(2)` 锁轴，存活 294 步。零扰动新层的门敏感度在学会之前按定义≈0，「降门不疼」平凡成立。
- **死旋钮（v7 控制器内定义、全仓零读取）**：`min_post_growth_gain`／`--grow-min-post-gain`、`unlock_val_shift`／`--grow-unlock-val-shift`、`pending_growth_eval`、`consecutive_ineffective_units/rank`；`units_locked`/`rank_locked` 无生产置位点。后果：微观轴没有「生长是否有效」的闭环，回收只靠可选的等权修剪（R1 归档无 `prune_receipts`，即整轮无单元被回收）；宏观轴一旦锁死永不解锁；`axis_ineffective` 成功后不清零。**本轮不动控制器**（保持实验变量干净），R2 出证后再定处置。
- **时基缺口**：宽限/冷却/窗口全部按 eval 计数（settle 16、prune grace 20、cooldown 6、window 8）；R1 eval 间隔≈42 步、R2 为 100 步，同一参数两轮相差 2.4× 步数。新容量的验证时域应挂优化器工作量（步数或累计 LR），不应挂采样节奏。
- **R2 中途读数（step 31,081，31%）**：val 1.4277 / ctrl 1.4128 持续下降；生长 0；等权修剪 3 刀——units `[90,237,68,75]→[48,100,48,48]`、秩 `[17,17,18,15]→[9,8,10,8]`、参数 6,527,867→6,078,135，ctrl 回归均 ≤0.0005；group 0/2/3 已到 48 单元下限。R1 在 group 1 增生的 176 个单元已回收 137 个。
- **调度层观察**：余弦退火下「下降相位」按设计禁止生长，而平台到来时 LR 已偏低；恒 LR 平台段（`--lr`＝`--min-lr` 即可）＋末端短退火可把预算让给生长窗——留作 R3 调度候选，待 owner 裁定。

### 9.2 验证闭环补丁与原地接训（2026-12-12 00:20，`435ec7ce7`）

- **触发**：owner 裁定「直接补然后接训」；旧代码腿在 step 32,481 挨第四刀修剪再次清空平台窗口，恰在 val 斜率逼近 −3e-4 走平门时。
- **补丁四刀（v7 套件 18/18；ruff/black 过；mypy 改动文件零新增）**：
  1. **val 中性修剪平移平台窗口**：按实测 ctrl 阶跃重定基线、保留趋势（差分不变），仅 |Δ| ≥ 5e-3 才清空（`--prune-window-reset-tol`）。
  2. **微观轴验证闭环**：新单元/秩出生满 `cohort_verify_steps`（默认 2,000 优化器步）后按 Group-Fisher 留存判决（与修剪同尺：≥ 0.15×组中位数）；连续两批留存 <50% → 该组 `units_locked` 并转入 rank 加深，rank 同理锁死；判决失败或修剪删到新单元 → 下一生长窗让位宏观；判决经谱系跨续训携带。**不挂在周期修剪上**——修剪触发要求 `evals_since_growth ≥ 20`，而生长窗间隔约 14 eval，生长一旦活跃修剪就停摆。
  3. **settle 改按优化器步数**：最少 1,500 步；零扰动新层若门敏感度仍 |dL/dg| < 1e-4 则延长到最多 3,000 步再探测（`--calib-settle-min/max-steps`）。
  4. **锁轴公平性**：留存成功清零连败；val 改善 ≥ `unlock_val_shift` 解锁。移除死旋钮 `--grow-min-post-gain`（v6 的 5e-4 val 增益检查未移植：阈值低于 val 噪声）。
- **冒烟实证**（`--prune-on-resume`，新代码）：group 1 237→51，val 回归 ≤ +0.0006——R1 增生的 176 个单元近乎全灭。
- **原地接训**：旧腿止于 `opt_step=32,881`（`sched 6,800/16,000`，best_val 1.4165），`--continue-lr-schedule` 续余弦、同目录追加日志、`--grow-max-consecutive-units 1`（微:宏观＝1:1）、`--max-wall-s 25200`，剩余 9,200 步，终点 42,081。预期首窗＝宏观 `expr_layer`（谱系判决带入）。
- **未动项**：压力公式（无验证数据的替代信号）；余弦调度（owner 未裁，R3 候选恒 LR 平台段）。Mimosa：提交前扫描仍 `scanner_enobufs`，已补跑（job `scan-job-mxj6yo6p`）。

### 9.3 出生质量：信用对齐落地、继承初始化证伪、配对微基准（2026-12-12 02:40，`ad919563b`→`1078a41b1` 四提交）

- **触发**：owner 指出核心是「生长增益」，并列出四个硬缺陷（`credit_directions` 从未接线、零输入初始化下输出侧 Fisher 二阶盲、判据打架）。落地顺序＝先建仪器，再落出生质量算子，由读数决定取舍。
- **算子（保留，默认开）**：
  1. **信用对齐出生**：新单元输出行取旁路梯度 `grad W_w` 的右奇异向量（相干阈 0.1·s₁；`--no-unit-credit-init` 关）。v5→v7 移植时 `credit_directions` 通道丢了，且 v5/v6 取的是左奇异向量。
  2. **p_scale 对齐**：新生行范数对齐组内活跃单元中位数（实测 1.447；旧出生恒为 1.0）。`--no-unit-p-scale-align` 关。
  3. **修剪年龄豁免**：未满 `cohort_verify_steps` 的单元/秩不进等权修剪；cohort 随修剪按保留索引重映射（旧实现一遇同组修剪就丢弃）；续训时由谱系（出生事件带 `step`）重建未到期 cohort。
- **出生梯度公式（两次更正后的终稿）**：`grad R_new = (1−c)(Σₖ hₖ Mₖ) p`，`M₀ = grad W_w`（`[input, output]`），`Mₖ` 为滞后 k 的输入/输出梯度互相关，`h(z) = (1−(1−η)z)/(1−az+bz²)`，`a = 1−η+c−η·b_s(1−c)`，`b = c(1−η)`。出生时（c=½、b_s=1、η=σ(−1)）极点半径 0.605、周期约 14 步；`Σhₖ = 1/((1−c)(1+b_s)) = 1`，**滞后项零和、不放大直流分量**。**实证**：测试用探针抓逐位置 `xb`／`∂L/∂cand_pre` 构造 Mₖ，对真实 step 的 autograd 复现到 1e-4；活体网络三种出生方式下 cos=1.0、范数比 1.000002。**教训**：第一版把适应态当成一步泄漏（`ρ=c−b_s·η(1−c)`），第二版把 `D` 的移位写错（`h₁` 写成 `c`）——两处都是被「对着 autograd 实测」的测试当场抓出的，不是靠复算。
- **证伪并清理（`6fadd138c`）**：特征继承中性初始化（新块复制兄弟块隐藏通路、输出边置零；`ad919563b` 曾默认开）。原因是结构性的：兄弟块的特征正是它自己的输出边已被训练到的方向，`E[δ·φᵀ]` 就是兄弟块的近驻点梯度——**复制一个处于驻点的块，一阶上不携带新信息**（与「复制＋减半」同病，只是换了保函数的形式）。读数：serial 最优步持平（−1.45e-4 对 −1.5e-4）但需约 3× 大的步；expr 最优步差 1.8×。已从库／控制器／脚本／测试整体移除。
- **仪器** `scripts/training/bench_v7_growth_birth.py`（`1078a41b1`，只读活体 checkpoint）：A 出生梯度的相干能量与批间 SNR；B 固定范数最速下降探针（`−mean_grad` 与 Adam 首步方向 `−m/√v`，附一阶预测与步后门灵敏度）；C 信用结构（谱、滞后范数、`M₀` 与 `ΣhₖMₖ` 子空间对齐、公式实证）。信用方向在前半批拟合、全部梯度在后半批测量。证据在树外：`data/v7_bench_birth_20261212/bench_birth.{jsonl,log}`。
- **正式读数**（step 37,081，val 1.3987，LR 4.99e-5，units `[48,48,48,48]`；20 拟合／20 测量／16 验证批，b8×L256；同一轮同一留出集）：

  | 出生方式 | ‖E[g]‖ | 批间 SNR | Δval@α=0.03（Adam 方向／梯度方向） |
  |---|---|---|---|
  | units 旧版（随机） | 4.96e-3 | 0.236 | −4.2e-5 ／ −5.8e-5 |
  | units 随机＋p_scale | 7.17e-3 | 0.236 | −5.9e-5 ／ −8.0e-5 |
  | units **信用对齐** | 1.93e-2 | 0.282 | **−1.98e-4 ／ −2.48e-4** |
  | serial_stage 新零扰动块 | 5.57e-2 | 0.250 | −1.36e-4 ／ −8.3e-5 |
  | expr_layer 新零扰动块 | 3.11e-2 | 0.239 | −5.1e-5 ／ −4.9e-5 |

- **结论**：① 信用对齐≈3.4–3.8× 随机方向、≈4.5× 旧版（两次独立 20 批测量一致）；② **「长胖没用」很大程度上是出生方向问题**——旧版加宽与 expr 同档、约 serial 的 1/3，信用对齐后与 serial 同档；③ 新块出生时门敏感度恰为 0，沿梯度走 0.03 后 `|dL/dg|≈1.3e-3–1.5e-3`（抵抗门限 1e-4、回弹门限 5e-4），公平 settle 下应当「醒得来」；④ 线性区很窄：units 与 serial 在 α=0.1 即过冲。
- **信用结构**：top-8 方向占 `M₀` 能量 0.825，集中度 `[132, 17.6, 12.6, 5.6, …]`；`‖Mₖ‖/‖M₀‖ = [1, 0.954, 0.901, 0.871, 0.830, 0.815]`（梯度信号时间自相关强）；`‖M_eff‖/‖M₀‖ = 1.10`、top-8 子空间重合 0.938 ⇒ **算子直接用 `grad W_w` 即可**，探针无需抓滞后项；拟合集谱在 8 批与 20 批下几乎不变 ⇒ **不加信用矩阵 EMA**。
- **仪器教训**：① 方向由少数批平均时自身带噪，随机方向受害最大——8 批测量下信用/随机比 7.7×，20 批下 3.1–3.8×；只在同一轮内比臂，不跨轮。② 首版三个 bug（无梯度参数被当成梯度、`sens` 索引取在生长前、探针 `xb` 被先清空）均由读数异常（Δval=+7.8）当场抓出并重跑。③ 宏观臂跨轮波动大（expr −1.6e-4→−5.1e-5），单轮不给轴排序。
- **四组残差谱**（`credit_groups.jsonl`，step 37,681，每组 6 批拟合，旁路梯度 `M₀ = grad W_w`；压力取 37,281 那一行生长诊断）：

  | 组 | 压力 p | s₁ | s₂ | s₃ | sₖ²/s₁²（k=2…8，%） | 全谱能量 Σs² | 前 8 方向占全谱 |
  |---|---|---|---|---|---|---|---|
  | 1 | 1.09 | 0.0578 | 0.0209 | 0.0194 | 13.1, 11.2, 7.5, 5.5, 4.2, 3.7, 3.3 | 6.3e-3 | 0.78 |
  | 0 | 0.64 | 0.0271 | 0.0068 | 0.0059 | 6.4, 4.7, 3.7, 3.0, 2.4, 1.9, 1.9 | 1.1e-3 | 0.86 |
  | 3 | 0.31 | 0.0031 | 0.0018 | 0.0014 | 36.7, 21.9, 13.3, 7.9, 7.2, 5.3, 4.3 | 2.1e-5 | 0.85 |
  | 2 | 0.33 | 0.0012 | 0.0006 | 0.0004 | 30.7, 13.8, 12.6, 5.4, 4.7, 3.0, 2.4 | 2.5e-6 | 0.92 |

  谱高度集中（224 维里前 8 个方向占全谱能量的 78–92%）。**绝对能量在组间相差三个数量级**：group 1 是 group 0 的 6.0 倍、group 3 的 295 倍、group 2 的 2500 倍。压力的分层（1 > 0 ≫ 3 ≈ 2）与此一致，但底层两名次序相反（压力 2 > 3 只差 6%，能量 3 > 2 差 8.5 倍）——压力是相对量，**不携带绝对残差大小**；这正是 owner 第 ② 步「按残差奇异能量触发」要补的量，触发公式本轮未改。
- **出生规模扫描**（`birth_size_sweep.jsonl`，快照 step 37,781，group 1，20 批拟合／20 批测量／16 批 val，信用对齐，每单元位移恒定即探针步长 ∝ √k；Adam 方向的 Δval）：k=1 −7.5e-5；k=2 −9.8e-5；k=4 −1.65e-4；k=8 −2.16e-4；k=16 −2.81e-4。折成「相对第 1 个单元的边际价值」：第 2 个 30%、第 3–4 个 45%、第 5–8 个 **17%**、第 9–16 个 **11%**；随机方向出生的单单元价值也是 ≈10%（正式轮 8 个单元共 −5.9e-5）。同快照的谱 sₖ²/s₁² = 1, .145, .100, .050, .043, .040, .031, .029, …, .013（k=16）。**第 9 个以后的信用单元并不比随机单元好**，固定一次生 16 个有一半在浪费上限预算与验证负担；R1「176 个单元只留下十几个」与此一致。噪声提示：第 3–4 个（45%）高于第 2 个（30%），说明段间差异带噪，可信的只有「≥3% 的一段 17–45%」对「<3% 的一段 ≈11%」这个台阶。
- **落地（谱自适应出生规模）**：`credit_energy_floor=0.03`（`--grow-credit-energy-floor`，置 0 关闭）——一次出生的单元数不超过谱中能量 ≥ 3%·s₁² 的方向数，再与 `max_units_per_group_delta`、剩余上限一起取最小；随机出生（`--no-unit-credit-init`）、无信用矩阵或零矩阵时不设限；`unit_birth["birth_cap"]` 入生长收据。按上表：group 1 = 8（37,781 快照上为 7）、group 0 = 4、group 2 = 6、group 3 = 8（后两组只录了前 8 个奇异值，是下界）。这是 owner 第 ② 步「按残差奇异能量定规模」的首个可测落地；阈值只在 group 1 一个快照上标定，判据留待 cohort 留存按出生位次复核。**已知缺口**：这是相对阈值，不给出生设绝对门——group 2/3 的绝对信用比 group 1 小 300–2500 倍，却同样放行 6–8 个；这两组的信用出生价值尚未用基准测过。
- **边界**：以上全是**出生时、线性区内、单位参数位移**的价值，不是 2,000 步后的留存收益；后者由 cohort 验证与自校准在训练中裁决。R2 进程仍跑旧代码（其出生即对照组），新算子在下一次续训生效。**训练脚本的新接线已有端到端回归**（`test_v7_stage1_growth_glue_shields_credit_births_through_prunes_and_resumes`：信用出生→出生步数盖章→切片 warmup 注册→AdamW 矩重建→capsule 往返（带新谱系字段的 checkpoint 读写）→续训重建 cohort→真实等权修剪函数里的保护、重映射与收据落盘）；真实 checkpoint 上的首次续训仍须核对启动日志的 `cohorts_seeded`。
- **质量门**：v7 套件 25/25（含训练脚本接线回归、谱自适应出生规模）、v6 回归 9/9、ruff/black 过、mypy 改动文件零新增（脚本 201–204 行 3 条既有）。Mimosa：各次提交均 `scanner_enobufs`，无完整结论，不构成安全面结论。
- **记账教训**：写台账时凭记忆填的数必须回原始证据文件核对——本节初稿里 group 2/3 的全谱能量、出生上限、「压力排序与能量排序一致」三处是错的（前两处算错，第三处漏了底层两名次序相反），对着 `credit_groups.jsonl` 重算后改正。

### 9.4 出生价值的组间分布、R2 首个宏观生长存活（2026-12-12 03:40，`176875064`）

- **R2 首个宏观生长存活（对照腿，旧版随机出生）**：37,281 `expr_layer` 1→2（5,912,423→6,417,564 参数），38,881 校准判决 **`hold_equilibrium`**（`sens_ema=−1.77e-4`，抵抗门限 1e-4；保留率 1.0、零切除、任务完结）。验证闭环补丁（`435ec7ce7`）之后**第一次有宏观生长在公平 settle 下活下来**——R1 的两次 serial_stage 都是 168 步后切除。门敏感度只有门限的 1.8 倍，属于「活着但弱」。
- **val**：生长前 37,081→37,281 走平（1.3987→1.3996）；生长后 37,281→38,881 降 −5.6e-3（→1.3940，LR 4.4e-5→3.3e-5）。按 500 步间隔看斜率，生长后（37,581→38,581）约 −2.6e-3/千步，生长前（36,081→37,081）约 −4.3e-3/千步，但后者 LR 更高——**机制层成功、能力层未证**，以终点探针为准。
- **R2 第二次生长（39,181）**：`pressure_plateau_confirmed`，轴 `units`，**group 0 与 group 1 各 8 个**（`[48,48,48,48]→[56,56,48,48]`，6,417,564→6,442,812 参数，LR 3.1e-5）。旧版随机出生＝对照 cohort，留存判决约在 41,181（出生后 2,000 步）。余弦尾段（LR<5e-5）约每 1,900 步一次生长，一轮 16k 步共两次（expr→units）。选中的正是绝对残差能量最大的两组，与下面的出生价值表一致。
- **四组信用出生价值**（`credit_value_by_group.jsonl`，快照 37,781，20 拟合／20 测量／16 val 批，b8×L256；每臂按新规则的出生规模 k、每单元位移恒定；Adam 方向 Δval÷k）：

  | 组 | k | s₁ | 信用对齐 | 随机＋p_scale | 信用／随机 |
  |---|---|---|---|---|---|
  | 1 | 7 | 0.0373 | **−3.02e-5** | −5.73e-6 | 5.3 |
  | 0 | 4 | 0.0194 | **−2.58e-5** | +2.12e-6 | 随机臂为正 |
  | 3 | 8 | 0.00244 | −8.86e-7 | −4.09e-7 | 2.2 |
  | 2 | 6 | 0.00103 | −1.15e-6 | −1.58e-7 | 7.3 |

  **单位价值由绝对残差能量决定**：group 1 与 0 相当（差 15%），group 3/2 低 26–34 倍；group 0 的随机出生甚至让 val 变差。相对阈值（`credit_energy_floor`、压力里的 `rel`）看不到这一点——`rel` 是「本组梯度／跨组均值」再夹到 [0.5, 1.5]，只保留 3 倍以内的组间差异。此刻不发作，是因为 group 2/3 的 p≈0.31–0.33 < 0.45：它们卡在夹持下沿，并非机制知道其残差绝对值小 300–2500 倍。
- **处置**：**不**在单快照上加绝对门。候选规则是「全局相干」——方向能量 ≥ 0.1×全组最强方向才算数（把现有组内相干阈搬到全局，不引入新阈值），在此快照上给 g1 ≥7、g0 4、g3 0、g2 0，与价值表吻合。但随后查明（§9.5）：这两组梯度小**不是容量够了，而是输出非线性饱和把梯度压掉了**——加这道门等于把一个可修的通路故障永久固化成「不许长」。门不加，先修通路。

### 9.5 饱和态：group 2/3 的输出非线性把梯度压掉约 7 倍（2026-12-12 03:55，只读诊断＋离线干预）

- **触发**：§9.4 发现出生价值由绝对残差能量决定、group 2/3 低 26–34 倍，而压力信号不知道。追问「这两组的残差梯度为什么小」。
- **单元方程**（`event_core.step_patch_batched`；四组**并行**、组间注意力耦合，每 4 字节一步）：`cand = xb·W_w + W_bias + Z_next·P`，`H_next = (1−ell)·H_in + ell·tanh(cand)`；`Z_next = c·Z + (1−c)·tanh(v)`。输出 tanh 之前没有归一化。
- **工作区普查**（快照 37,781，4 个 val 批 b8×L256，每组 512 个核步）：

  | 组 | 单元态 mean\|Z\| | \|Z\|>0.9 | 门 c 均值 | c>0.8 | 预激活中位 \|cand\| | \|cand\|>2 | **mean tanh′(cand)** |
  |---|---|---|---|---|---|---|---|
  | 0 | 0.19 | 0.00 | 0.49 | 0.02 | 0.50 | 0.01 | **0.71** |
  | 1 | 0.39 | 0.05 | 0.54 | 0.29 | 0.60 | 0.07 | **0.63** |
  | 2 | 0.83 | 0.64 | 0.32 | 0.22 | 3.57 | 0.82 | **0.09** |
  | 3 | 0.50 | 0.26 | 0.65 | 0.51 | 3.31 | 0.79 | **0.10** |

  两个事实。① **group 2/3 的输出 tanh 处于饱和**：梯度在出口处被衰减约 7 倍（0.09–0.10 对 0.63–0.71），这两组的压力、相干性、出生价值、Fisher 同比例被压低。② **group 0 的单元基本在线性区**：无饱和、门停在出生默认值 0.49、78% 的 |Z|<0.3。小信号下单元 ≈ 秩‑1 线性滤波器 `(1−c)·r pᵀ`，与旁路功能类重合——owner 第 ③ 条「旁路冗余」的实测形态；单元路径与旁路的逐位置余弦 +0.42…+0.58（同向加强，不是补充）。
- **饱和的来源**：偏置可排除（RMS 0.03–0.04）；是输入驱动的 `xb·W_w`（RMS 3.3–3.8 对 0.6–0.8），而四组 `‖W_w‖_F/√d` 相同（0.57–0.63）——**差在输入幅度**：`RMS(xb)`＝1.67／1.88 对 0.42／0.72。四组归一化后的隐状态 RMS 都是 0.99、静态项都小；大的是 `H_n·W_ph`（group 2：1.44）与注意力项 `m_all·W_pm`（group 3：1.08），而 `‖W_ph‖`、`‖W_pm‖` 四组相同 ⇒ 这两组的隐状态高度各向异性，集中在投影增益最大的少数方向上，形成自持的饱和态。
- **离线干预**（`W_w`、`W_bias`、`P` 同除以 s，`cand` 精确缩为 1/s；16 个 val 批）：

  | 干预 | Δval | 该组 mean tanh′ |
  |---|---|---|
  | group 2 ÷2 | **+1.6e-4** | 0.088 → 0.223 |
  | group 3 ÷2 | +8.5e-4 | 0.101 → 0.260 |
  | 2、3 同 ÷2 | +1.05e-3 | → 0.222／0.260 |
  | group 2 ÷3 | +8.2e-4 | → 0.385 |
  | 2、3 同 ÷3 | +3.8e-3 | → 0.383／0.434 |

  **解饱和几乎不掉 val**（group 2 ÷2 的代价＝一次信用出生的收益量级），却把梯度通路恢复 2.5–4.4 倍。
- **历史对照**：同一普查在 R1 终点（`data/v7_stage1_l4_r1_26k/best_v7.pt`，26,081）上——group 3 已是静态码（93% 坐标符号固定、输入 94% 静态），group 2 已饱和（梯度因子 0.12）。经 R2 的 13,300 步（含 1.5e-4 热重启）两组几乎不变：**训练自己出不去的长期吸引子**，不是 R2 造成的。
- **因果链闭合（`soften_birth_value.jsonl`，同快照、同批，梯度方向每单元 Δval）**：

  | 组 | 未解饱和：s₁ ／ 每单元价值 | 2、3 组 ÷2 后：s₁ ／ 每单元价值 | 价值倍数 | 出生梯度批间 SNR |
  |---|---|---|---|---|
  | 3 | 0.00244 ／ −1.47e-6 | 0.01549 ／ **−1.31e-5** | **8.9×** | 0.29 → 0.62 |
  | 2 | 0.00103 ／ −1.48e-6 | 0.00604 ／ **−6.95e-6** | **4.7×** | 0.30 → 0.52 |
  | 1（参照） | 0.03730 ／ −3.68e-5 | 0.03939 ／ −4.96e-5 | 1.35× | 0.29 → 0.30 |

  解饱和后残差 top 奇异值涨 5.9–6.4 倍，出生价值涨 4.7–8.9 倍：group 3 从 group 1 的 4% 回到 26–36%，且梯度不再被噪声主导。「饱和 ⇒ 残差能量低 ⇒ 出生无价值」这条链在探针层面成立；反向（解饱和后训练能否收回 +1e-3 并低于对照）见短程读数。
- **剂量–响应**（2、3 组同除以 s）：Δval＝+1.05e-3（÷2）、+3.8e-3（÷3）、+8.1e-3（÷4）、+1.3e-2（÷5）、+1.9e-2（÷6），即 **Δval ≈ 1.05e-3·(s−1)²**——一阶项为零、二阶曲率很小：饱和坐标的符号码在缩放下不变，模型对这条扰动方向近似二阶不敏感。梯度因子：÷3→0.38／0.43，÷4→0.53／0.57，÷5→0.64／0.67（健康组 0.71／0.63）。恢复到健康水平需 ÷4–5，代价与一次热重启自身的瞬态（R2 开头 +2e-2…+3e-2）同量级。
- **证伪：候选池满范数出生**（`candidate_pool.jsonl`）。动机：活单元的输入边范数中位数 0.91–1.01，与初始化范数（≈1.0）相差不到一成（方向是否转动未测）——训练近 4 万步，单元输入边的尺度基本没动，读出侧 P 则从初始化的 ≈2.16 降到 1.42–1.47；而中性出生的新生儿输入边从 0 起步，走完 300 步预热才到 ‖r‖≈0.10。于是试「像活单元一样满范数出生，用缓存的 `(xb, ∂L/∂cand)` 在 256 个候选里按一阶收益挑」。**在拟合批上挑出的最好 8 个，在未见批上的一阶价值全为正（+1.8e-4…+2.8e-4）**——挑的是噪声；真装进去的 val 变化：单个 +1.9e-3、4 个 +4.2e-2、8 个 +0.119（中位数候选单个 +6.5e-4）。满范数扰动远在线性区外，一阶外推连符号都不可靠。**结论：中性出生这个安全属性是对的，问题不在「出生太小」。** 仪器教训：第一遍打印时用评估批自己给每个候选选输出方向，才得出「稳定、不过拟合」的假象——选择与评估必须用不相交的批，连「方向」也算选择。
- **沿残差的输入增益扫描**（`saturated_gain_sweep.jsonl`，group 1，p 行＝首右奇异向量，r 列＝±κu₁，真实 val）：一阶有用的窗口很窄——κ=0.02 → −1.5e-4、κ=0.05 → **−1.9e-4（最好）**、κ=0.1 起转正（+2.3e-4）、κ≥1 → +2.2e-2。**把残差方向推入非线性（饱和）区是有害的**：单元的价值只在很小的线性增量范围内（与「线性区很窄」的探针读数一致）。注：P 行的 QR 符号不受控，也不影响生产出生（出生时 R=0，学习方向与符号无关），但任何「直接安装」式出生必须显式控制符号。

### 9.6 R2 收官、短程读数、R3 开跑（2026-12-12 11:00）

- **R2 收官**（42,081，val 1.3881 / bpb 2.0026，16k 步 −4.84e-2）。三次生长：37,281 `expr` 1→2（38,881 `hold_equilibrium`）；39,181 `units` g0/g1 各 8（旧版随机出生）；41,281 `serial` 1→2（+301k 参数）。
  - **units cohort 判决（41,181，满 2,000 步）：两组 retention 0.0、`ineffective`（streak 1）**——旧版单元出生在训练时验证下零留存；与 R1 的 176 个死单元、与下面的短程读数一致。
  - serial 的 settle 只走了 800/1,500 步，判决随 `active_calibration` 进 checkpoint，在 R3 开头继续。
  - val 曲线没有可归因于生长的加速：生长前约 −4.3e-3/千步（LR 6.6e-5 附近），生长后约 −2.4e-3/千步（LR 3.1e-5→2e-5）——形状由余弦调度决定。
  - 修剪：37,681 之后无新修剪（`evals_since_growth ≥ 20` 未满足）；R1 增生的 176 个单元在 27,681–36,081 六刀里全部收回。
- **短程读数 D 定稿**（`short_horizon.jsonl`，快照 37,781，group 1，k=7，b32×L512，真实续训 200 步，5 臂；`remove_dval` 为同轨迹内剪掉 cohort 的 val 代价）：

  | 臂 | val 路径 50／100／150／200（相对出生时） | remove_dval 50／100／150／200 |
  |---|---|---|
  | 对照 | −3.5e-4／−1.16e-3／−1.0e-3／−4.6e-4 | n/a |
  | 旧版 seed0 | −3.4e-4／−1.16e-3／−1.01e-3／−4.7e-4 | −4.1e-6／−3.4e-6／−8.5e-6／−1.4e-5 |
  | 旧版 seed1 | −3.5e-4／−1.16e-3／−0.99e-3／−4.7e-4 | −2.7e-6／−2.5e-7／−7.0e-6／−3.0e-6 |
  | **信用 seed0** | −3.3e-4／−1.15e-3／−0.99e-3／−4.8e-4 | −1.3e-5／−1.0e-5／−9.0e-6／**−3.1e-5** |

  **200 步内两种出生的新生儿都是死重**（`remove_dval` ≤ 0：剪掉反而更好），值在 ±3e-5、远小于轨迹抖动 ±5e-4；信用臂输出边更大（p_scale 1.45）、略差。→ **出生时的一阶优势不等于在场价值**：新生儿预热 200 步只长到 ‖r‖≈0.04（活单元 ≈1.0），而它沿梯度学到的正是 `W_w` 自己的秩‑1 增量方向。
- **短程解饱和**（`soften_short_horizon.jsonl`，5 臂）：÷2 对照起点 +1.02e-3，前 100 步降 −2.06e-3（未解饱和对照同期 −1.16e-3）→ 收回偏移、200 步差 +9e-5；÷4 对照起点 +8.0e-3，前 50 步 −9.6e-3、200 步差 +2.8e-4。解饱和后的信用出生仍 ±2e-6（新生儿惰性与解饱和无关）。→ 解饱和是「瞬态扰动＋更陡下降」，尾段 LR 下 100–200 步收回，热重启下更快。
- **R3 开跑**（10:53，`data/v7_stage1_r3_local_16k/`）：从 R2 终点接训，**起点一次性解饱和（g2/3 的 `W_w`/`W_bias`/`P` ÷4）**，新 cosine 16k `1.5e-4→2e-5`（与 R2 同调度＝孪生），新出生算子（信用对齐＋谱自适应规模＋修剪年龄豁免）首次生效。预检：κ 0.096/0.111 → **0.505/0.599**，Δval +7.4e-3（瞬态）；checkpoint 载入与首存验证通过（42,181 写入并载入、`W_w[2]` 范数 9.27→2.34、优化器矩与采样器状态完整）。**首个 eval（42,181）：group 2/3 压力从 ≈0 变为 0.34/0.33，相干性 0.367/0.306（group 2 为四组最高）**——解饱和立刻让这两组重新发声。
- **R3 的读法**：(a) g2/3 是否保持可塑（κ、动态能量占比 vs R2 的冻结态）；(b) 单元出生的 cohort 留存（对照 R2 的 0.0）；(c) serial 1→2 的 settle 判决（R2 带入）；(d) 16k 步终点 val 与 R2 的趋势（−4.8e-2/轮）比较。注：模型每 4 字节一步（`patch_size=4`），基准里的「位置」＝核步。

### 9.7 出生后训练对等性修复、仪器补齐与 R3 重启（2026-12-12 12:10，`3f78270a4`）

- **owner 提交 `3f78270a4`（三项修复，29/29 测试）**：
  1. **追赶 LR**：`V7ParamGroupWarmupManager.compute_catchup_boost`（目标 `0.5·peak_lr`，上限 4×）＋两段式调度（短爬坡→boost→余弦回落 1×）；主循环不再用全局 `cur_lr` 覆盖 `_v7_warmup` 组，改由 `apply_group_lrs` 在 `optimizer.step()` 前写入；`_register_growth_warmup_v7` 由 `clear()` 改为 `prune_invalid(...)`，不抹掉未跑完的追赶；单元 2D 参数（`c_bias/b_raw/eta_raw/gamma_z_raw/gamma_a_raw`）纳入切片覆盖。
  2. **AdamW 切片清洗 + 新宏观层独立组**：`reset_unit_ranges`/`reset_rank_ranges` 显式清零新激活槽位的 `exp_avg/exp_avg_sq`（无论形状是否变化）；品牌新张量进 `param_groups[1]`（`_v7_new_group`），原生 `step=0` 偏置校正＋独立追赶。
  3. **全量入+出 Group-Fisher**：单元 Fisher 从 `P, W_out` 扩到 `P, W_out, R, W_in`（秩同补 `W_in, W_out`），消除新生单元在 `Z_new` 尚小时的评估盲区。
- **复核**：black/ruff/mypy 干净、v7 套件 29/29。**仪器缺口已补**：基准 `_train_steps` 原来不调 `apply_group_lrs`、注册时不传 `optimizer/cur_lr/peak_lr`——读数 D 会低估修复；已补（`--no-catchup` 可回退旧行为）并加测试（boost 计算与出生保函数断言）。
- **A/B（`catchup_ab.jsonl`，快照 37,781，group 1，k=7，120 步，b32×L512；boost=1.76）**：

  | 步 | catch-up | 无 catch-up |
  |---|---|---|
  | 40 | −1.03e-5 | −7.4e-7 |
  | 80 | −3.37e-5 | −5.18e-6 |
  | 120 | −1.34e-5 | −1.65e-5 |

  追赶让 cohort 更快走过同一条（略有害的）轨迹——前 80 步代价大 1–14 倍、120 步后两臂收敛；**加速不创造在场价值**，与 §9.5 的窄窗口读数一致（κ≈0.05 最佳、再大有害）。无 catch-up 臂复现了记录值（无漂移）。**注意**：追赶只在 `cur_lr < 0.5·peak_lr` 时启用，余弦前 2/3 的出生 `boost=1.0`（按设计），真正吃到追赶的是尾段出生（如 R2 的 39,181，boost 2.42×）。
- **旧代码 R3 归档**（`data/v7_stage1_r3_oldcode_42081_43581/`）：跑到 43,681，其中 **43,381 的第一例信用出生接线正确**——group 0 +2、group 1 +3，`credit_source=w_w_grad`、`credit_rank` 2/3、`credit_energy_explained` 0.90/0.93、`p_scale` 1.39/1.42、`birth_cap` 2/3（解饱和后谱更集中，出生规模自动缩小），事件带 `step` 戳。这批新生儿跑在旧代码上，其 2,000 步 cohort 判定不构成对新路径的检验。
- **R3（parity）重启**（12:05，`data/v7_stage1_r3_local_16k/`）：从同一 `resume_desat.pt` 接训，孪生余弦 16k（终点 58,081），新代码全量生效。启动核对：`resume_baseline` 1.3970、拓扑 `[56,56,48,48]/serial2/expr2`、warmup 5e-7 起。**读法**：首个生长（预计仍在 ~43k，高 LR → boost 1.0）只看 Adam 清洗＋全量 Fisher；尾段出生才考追赶；cohort 判定在出生后 2,000 步。
- **静态占比普查**（同快照，6 个 val 批；`‖位置均值‖² / 平均‖x‖²`，1＝处处同一个向量）：

  | 组 | 隐状态 H_n | 预激活 cand | 单元态 Z | 输入 xb | 符号固定的坐标占比（\|mean sign\|>0.95） |
  |---|---|---|---|---|---|
  | 1 | 0.63 | 0.56 | 0.41 | 0.23 | 8% |
  | 0 | 0.92 | 0.80 | 0.51 | 0.44 | 40% |
  | 2 | 0.75 | 0.51 | 0.63 | 0.56 | 40% |
  | 3 | **0.96** | **0.97** | **0.91** | **0.94** | **94%** |

  **group 3 实质是一个静态码**：94% 的输出坐标符号几乎处处不变（|mean sign|>0.95），97% 至少九成位置不变；输入／单元态／输出 94–97% 的能量是常量——几乎不处理依赖输入的信息（同一份数据上 group 1 只有 63% 静态、8% 符号固定，所以不是数据同质造成的）。group 2 的动态成分被饱和 tanh 压成符号翻转。四路并行流里真正在动态处理信息的主要是 group 1（group 0 次之）——R1 把 176 个单元全灌进 group 1，是往唯一可塑的流里灌。
- **归因（架构层）**：「只有 group 1 想长」不是容量分布的如实反映，而是两段通路状态的结果：group 2/3 被自己的旁路推进饱和、梯度失声；group 0/1 的单元在线性区里只是旁路的低秩增量，出生时的一阶价值会被 `W_w` 自己的移动吸收。只改「触发判据」碰不到这两层。
