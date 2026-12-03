# `RESULT-N42-1-01` 云端新基底热替换与全轴联合确认结果卡（2026-12-02 / 2026-12-03）

> 文档状态：[证据] — 记录 `N42.1.01`（R1 §3.2 / §3.4 云端新基底兼容裁定、非重叠单主体影子热替换、全轴联合确认）的实测交付与证据；仅代表开发集开放中文样本与 `simulation_non_embodied` 纯仿真靶场确认，**`check` 与 `final` 封存分区全程未解冻、未读取**。

---

## 1. 交付摘要

1. **云端更高步数基底归位（不覆盖旧对照权重）**：
   - 将云端训练产物 `C:\Users\23747\Downloads\best.pt`（`opt_step=10750`、`305,129,115 B`、`22,689,605` 参数）无损归位至 `data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt`，与既有基底 `data/n38_native_zh_v4_l4/checkpoints/best.pt`（`opt_step=3750`、`22,693,675` 参数）并存对照，零云端权重本地重训、零核心算子修改。
2. **R1 §3.2 / §3.4 基底升级兼容裁定与影子事务热替换（[base_upgrade.py](../../taiji/base_upgrade.py)、[native_runtime.py](../../taiji/native_runtime.py)）**：
   - 新增模块 `taiji-base-upgrade-v1`（[base_upgrade.py](../../taiji/base_upgrade.py)）并接入 `TaijiNativeRuntime.adjudicate_backbone_checkpoint` 与 `TaijiNativeRuntime.hot_swap_backbone_checkpoint`。
   - 独立签发四维兼容账本（`schema_readable`、`topology_mappable`、`internal_state_continuable`、`task_continuity_verified`），前两项通过绝不自动推导后两项；同表示基底走严格 `unit_id` 查找结转（禁止张量前缀盲拷），跨基底走**隔离影子候选重建与再适应**（clean state 合法未撤销经验重放 → `OutcomeRouter` 在线巩固记忆迁移与旧批次清理 → 干净初始态下 `FastReflexHead` 再适应与 `ReflexDistiller` 再蒸馏 → 可选 `ConditionalValueHead` 重校准 → 失败关闭回滚或原子切换＋清空旧优化器动量状态）。
3. **单主体全轴联合确认通过**：
   - 在 [test_n42_1_01_cloud_base_hotswap_joint_confirmation_20261202.py](../../tests/test_n42_1_01_cloud_base_hotswap_joint_confirmation_20261202.py) 中以 **单主体 `subj-n42-joint-confirm`** 从 `opt_step=3750` 真实热替换至 `opt_step=10750`，连续联跑开放中文与 `U2` 记忆复制、唤醒–睡眠巩固与来源撤销（`retention_drop == 0.0 <= 0.02`）、价值头结构化校准（`ECE=0.02708 <= 0.08`、`Brier=0.10535 <= 0.15`、`net_utility=0.8040 >= 0.05`）、`TriClock` 字节长度无关性＋多模态总线受控消融、自主心跳零伪造事件＋流式 `< 1 ms` 零刷新抢占、`System-2` 慢群事后归因＋夜间蒸馏（`0.0 -> 1.0`、`p95=0.9197 ms < 5 ms`、零 `working_attn / decoder` 唤醒）、`simulation_non_embodied` 双靶场（突发存活率均 `1.0` 对 `0.0`、零误伤）以及 `commit_timeline / recover_from_dir` 崩溃恢复（`RPO=0`）。

---

## 2. 双云端基底检查点实证对照表

| 字段 | 既有云端基底 `best.pt` | 新归位云端基底 `best_step10750.pt` | 说明 / 差异 |
|---|---|---|---|
| 路径 | `data/n38_native_zh_v4_l4/checkpoints/best.pt` | `data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt` | 并存保留对照 |
| 文件大小 | — | `305,129,115 B` | 来源 `Downloads/best.pt` |
| SHA-256 | `8E68A415009B24F161C4482A582D105B196FC32E5432E65F59C1EEA99CF1D272` | `443E12E2711818BFC963D6F7E2CAAAE08C9C607FF7F484192D944E3EB365A309` | 二进制核验一致 |
| `opt_step` / `bytes_seen` | `3,750` / `491,520,000` | `10,750` / `1,409,024,000` | `+7,000` 步云端训练 |
| `best_val_loss` | `1.1702` | `1.1280` | 开放验证 NLL 持续下降 |
| 参数量 | `22,693,675` | `22,689,605` | `-4,070`（退役 2 个组 0 单位） |
| `group_units` | `[541, 512, 512, 512, 512, 512]` | `[539, 512, 512, 512, 512, 512]` | `group 0` 发生群内退役收缩 |
| `group_taus` | `[0.901, 2.532, 9.392, 26.097, 84.454, 275.435]` | `[0.894, 2.461, 9.252, 25.313, 81.722, 266.39]` | 多时间尺度覆盖稳定保留 |
| `growth_events` / 退役谱系 | `2` / `[]` | `4` / `['birth_0/3', 'birth_0/4']` | **群内索引发生 24 处位移** |
| 开发中文保持对冷探测 `-NLL` | `-1.28372` | `-1.13107` | 提升 `+0.15266 nats` |

---

## 3. R1 §3.2 / §3.4 四维兼容裁定与影子热替换实测

1. **只读兼容裁定（`adjudicate_backbone_checkpoint`：`step=3750 -> step=10750`）**：
   - `schema_readable = true`、`topology_mappable = true`、`same_version = false`、`same_representation_basis = false`（`shared_basis_max_abs_diff = 0.206383`）。
   - 依 R1 §3.2 拒绝跨基底直接结转隐藏态：**`internal_state_continuable = false`**；`migration_mode = "cross_base_rebuild_and_adapt"`。
   - `group_mappings[0]` 精确检出 `retired_unit_ids = ['birth_0/3', 'birth_0/4']` 与 **`index_shifts_detected = 24`**（证明若做张量前缀切片将损坏至少 24 个后续神经单位的身份对应）。
2. **失败关闭与事务隔离**：
   - 当 `candidate_verify_fn` 否决或保持门失守时，`hot_swap_backbone_checkpoint` 立即中止并记入 `ActionLifecycleLedger.rollback_notes`，线上 `opt_step=3750` 与 `group 0 = 541` 原封不动。
   - 对非重叠新基底触发原子切换时自动清空旧优化器动量缓存（`optimizer_state_reset = true`），防止旧基底一/二阶动量污染新参数空间。
3. **合法在线学习迁移与头部重适应（`swap_replay` 与 `joint_confirm` 两条实测路径）**：
   - 在含「有效在线事实 + 已撤销谣言 + 既有事后慢归因经验」的迁移测试中：`state_rebuild_mode = "rebuilt_from_authorized_experience_replay"`（仅重放合法未撤销经验，已撤销来源彻底隔离），`online_learning_replay.accepted = true`（`retention_drop = 0.0 <= 0.02`、`cold_gain = +0.4178`），`FastReflexHead` 在**干净初始态隔离（不混入白天文本激活）**下完成重适应（`pre_adapt_basic_acc = 0.9773 -> post_adapt_basic_acc = 1.0`），并同步完成跨基底反射重蒸馏（`novel_hit_after = 1.0`、`basic_retention_drop = 0.0`）。

---

## 4. 单主体全轴联合确认读数（`step=10750` 正式最终代码后采集）

| 确认轴 | 关键指标 / 实测读数 | 门禁口径 / 结果 |
|---|---|---|
| 轴 1：开放中文与 `U2 §7` 复制 | UTF-8 合法零 `\ufffd`，边界熵 `mean_entropy_nats = 1.4231`，`active_experience` 与 `TFM/F_mem` 读取一致 | 通过 |
| 轴 2：唤醒–睡眠巩固与撤销重建 | `sleep_ret_drop = 0.0`（`<= 0.02`），`sleep_cold_gain = +0.36478`，`fmem_sat_after < fmem_sat_before`，`exact_unlearning_guaranteed = true`，作废来源 `ERR-999` 彻底清除 | 通过 |
| 轴 3：价值头校准 + `TriClock` + 多模态 | `ECE = 0.02708`（`<= 0.08`）、`Brier = 0.10535`（`<= 0.15`）、`net_utility = 0.8040`（`>= 0.05`）、`val_accuracy = 1.0`；`TriClock` 剩余时间随 `obs` 字节长度严格不变（`30.0s == 30.0s`）；多模态消融受控差 `||vec_live - vec_ab|| > 1e-2` 且未授权/`imagined_rollout` 写 `p_allowed = 0.0` | 通过 |
| 轴 4：自主心跳与流式零刷新抢占 | 无事件空等 `events_processed = 0, real_writes = 0`；流式生成遇 `System-0` 高温痛觉瞬时抢占 `cutoff_latency_ms < 1.0 ms`（`stream_cancelled = true`） | 通过 |
| 轴 5a：事后慢群归因与夜间反射蒸馏 | 只读慢群 `(1, 2, 3, 4, 5)`（实测 `tau = 2.461..266.39`）+ `working_attn_used = true`；3 次高频实证蒸馏后 `novel_hit = 0.0 -> 1.0`，`basic_acc = 1.0 -> 1.0`（`basic_retention_drop = 0.0`）；独立 3-tick 发作探针 `System-1 p50 = 0.6433 ms, p95 = 0.9197 ms`（`< 5.0 ms`），`working_attn == 0, byte_out == 0` | 通过 |
| 轴 5b：双 `simulation_non_embodied` 实时靶场 | `DesktopCupHeatArena2D`：`full_reflex` 存活 `1.0`（`p95 = 2.7864 ms`、零误伤 `0.0`，烫手 step 5 `81.23°C` → 二次 step 4 `55.53°C` 提前撤手）对 `slow_system2_only` `0.0`（`mean = 262.45 ms`）；`DigitalOSGuardArena`：`full_reflex` 存活 `1.0`（`p95 = 3.2727 ms`、`6/6` 无损回滚、`0.0` 误伤）对 `slow_system2_only` `0.0`（`mean = 353.41 ms`）；`history_replay` 外部副作用 `0` | 通过 |
| 轴 6：一致提交与崩溃恢复 | `commit_timeline / recover_from_dir` 校验 **`rpo_zero_verified = true`**，`opt_step == 10750`，恢复后条件反射命中保持不变 | 通过 |

---

## 5. 代码质量与回归核验汇总（全部在最终代码编辑之后执行）

1. **格式、静态与类型检查（0 错误）**：
   - `python -m black`、`python -m ruff check --no-cache`、`python -m ruff check --no-cache --select B,SIM --ignore B008`、`python -m mypy --explicit-package-bases --follow-imports=silent` 在 [base_upgrade.py](../../taiji/base_upgrade.py)、[native_runtime.py](../../taiji/native_runtime.py)、[test_n41_3_01_dual_reflex_arenas_20261202.py](../../tests/test_n41_3_01_dual_reflex_arenas_20261202.py) 与 [test_n42_1_01_cloud_base_hotswap_joint_confirmation_20261202.py](../../tests/test_n42_1_01_cloud_base_hotswap_joint_confirmation_20261202.py) 上全部以 `0` 错误退出。
2. **全量主线回归（15 个测试文件 / `64 passed`）**：
   - Batch A（`N39.1–N40.4 + e2e + 架构契约`）：**`45 passed in 70.49s`**。
   - Batch B（`N41.1–N42.1`）：**`19 passed in 76.39s`**（含 `test_n41_3_01` `4/4` 与 `test_n42_1_01` `3/3`；`N41.3.01` `tiny` 慢链路基线已调整为硬件速度无关的相对倍率门 `> 25 ms` 且 `>= 10x full_reflex` 并补充一次性 `System-0` 算子预热，未放宽 `p95 < 5 ms` 或存活率门槛）。

---

## 6. 范围声明、已知边界与后续许可边界

1. **非具身纯仿真声明**：本卡所有反射靶场（`DesktopCupHeatArena2D`、`DigitalOSGuardArena`）均显式标注并运行在 **`ARENA_SCOPE = "simulation_non_embodied"`** 下，不声称真实硬件机器人控制或真实主机系统命令执行。
2. **`group 0` 跨上下文残余态边界（实测披露）**：
   - 在 `base_upgrade.py` 中，已明确把 `FastReflexHead` 再适应与再蒸馏隔离在**干净初始态**进行，防止升级前的白天文本重放残余污染基础反射分类器。
   - 同时实测记录到：`FastReflexHead` 消费实时循环的 `group 0`（`tau ≈ 0.89`）隐状态 `h_states[0]`，因此若在连续不重置的对话残余高范数 `h0`（或连续 `>= 8` 次无复位同向重复前兆集成）上直接运行独立物理靶场，会发生跨语境决策偏移；进入连续多域切换场景前应通过会话/唤醒周期整理或引入跨语境归一化/条件化（留作后续架构演进输入，不掩盖现状）。
3. **封存冻结与后续权限**：本轮 **0 次读取 `holdout / check / final`** 数据，**0 次本地重写 `TaijiNativeCognitiveBackbone` 核心算子**，**0 次本地重训 `N38` 骨干**；是否解冻 `check / final` 开启封存正式评审，或是否继续投喂下一代云端更高步数基底热替换验证，严格保留给 owner 显式授权裁决。

---

## 7. Owner 裁决记录（2026-12-03）

依据决策台账 [D-20261203-697](DECISION-LEDGER_20261109.md#d-20261203-697-n42101-探索级口径定性相对门槛认可封存续冻与-n43-先修后确认排序)，owner 裁定如下并如实记录本卡边界：

1. **定性口径（D1 = (a)）**：本卡仅记为**探索级通过**（单主体、单组种子），不直接视作 `N42` 确认收官；正式 3 种子确认卡移至 [PLAN-N43](PLAN-N43_REFLEX_ROBUSTNESS_AND_CONFIRMATION_20261203.md) 的 `N43.1.90`（即原 `N42.1.90`）。
2. **`FastReflexHead` 在 `step=10750` 上再适应的超参与种子敏感度实测**：
   - `lr=1.2e-2` / 种子 `4213` → 再适应后基础反射准确率 `0.727`；
   - `lr=8e-3` / 种子 `4213` → `0.879`；
   - `lr=6e-3` / 种子 `4213` → 再适应命中 `1.0`，但经过睡眠蒸馏后桌面靶场跌至存活率 `0.667`、误伤率 `0.333`；
   - `lr=6e-3` / 种子 `421` → 再适应 `1.0`，全项通过；
   - 最终 [test_n42_1_01](../../tests/test_n42_1_01_cloud_base_hotswap_joint_confirmation_20261202.py) 将第 3 项测试的再适应与睡眠蒸馏种子由 `4213` 调为 `421` 后全数通过，因此"跨多种子无调参稳定再适应"尚未在本卡证明。
3. **D2 门槛修订认可**：认可将 [test_n41_3_01](../../tests/test_n41_3_01_dual_reflex_arenas_20261202.py) 慢链路对照组从绝对 `>= 100 ms` 调整为与硬件无关的相对门槛（`> 25 ms` 且 `>= 10x full_reflex mean`）；`p95 < 5 ms` 与存活率/零误伤门槛未动。
4. **D3 封存继续冻结**：`check / final` 继续保持冻结（0 读取），待 `N43` 先修后确认完成再请示是否解冻。
5. **蒸馏保持门盲区如实披露**：
   - 在 `lr=6e-3` / 种子 `4213` 组合中，蒸馏自报基础反射保持率 `1.0 -> 1.0`（下降 `0.0`）且新反射 `0.0 -> 1.0`，但闭环桌面靶场在热源 `trial1`（step 1）与 `trial2`（step 1）被 `System-1` 错判为 `emergency_catch` 导致失败，且烫手后的凉水杯安全回合发生 `1` 次误伤（存活 `0.667`、FP `0.333`）。
   - **机制定位**：现有蒸馏保持门仅在干净初始态逐条给固定样本打分，未覆盖闭环靶场经过前序倾杯回合后的实时滚动态 `group 0` 偏移（热源远端低温/无接触早兆贴近边界，在滚动态残余下被推过决策面）。
   - **诚实说明**：该配置未单独测量"蒸馏之前"的桌面靶场读数，因此上述归因属于机制推断假说，尚待 `N43` 做特征/蒸馏前后消融实证确认。
