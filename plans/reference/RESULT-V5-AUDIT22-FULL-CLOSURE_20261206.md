# RESULT-V5-AUDIT22-FULL-CLOSURE_20261206

- **主线编号**: `N45`（探索推进中，`0 check / 0 final`；`check / final` 继续保持严格冻结）
- **状态**: §41.16 22 项规则 + 3 轮静态/架构审计全闭环；Stage-1 本地预训练持续推进中
- **规格基线**: `plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md` §41（含 §41.12 & §41.16）
- **主实现与验证文件**:
  - [event_graph_v5.py](../../taiji/event_graph_v5.py)
  - [event_v5_runtime.py](../../taiji/event_v5_runtime.py)
  - [v5_pressure_growth.py](../../taiji/v5_pressure_growth.py)
  - [distill_v4_to_v5_stage1.py](../../scripts/training/distill_v4_to_v5_stage1.py)
  - [test_v5_pressure_growth_20261205.py](../../tests/test_v5_pressure_growth_20261205.py)
  - [test_v5_full_22_live_wiring_audit_20261206.py](../../tests/test_v5_full_22_live_wiring_audit_20261206.py)
  - [test_v5_alignment_and_saliency_20261206.py](../../tests/test_v5_alignment_and_saliency_20261206.py)

---

## 一、22 项显性规则闭环映射表

| 编号 | 规则主题 | 核心实现符号 | 闭环验证要点 |
| --- | --- | --- | --- |
| #1 | 多群/残差群/记忆共同读出 | `TaijiEventGraphV5.readout_q`, `readout_v`, `readout_res`, `mem_readout_proj`, `common_group_readout`, `forward_stage1_byte_lm` | 空输入零向量、群体增长接口不变、残差与证据读出零初始化中性接入、Stage-1 同步训练 `readout_*` |
| #2 | 对象绑定与指代不确定性 | `TaijiEventGraphV5.bind_objects(..., n_iters=2)`, `read_object_relations`, `V5SubjectState.last_identity_*`, `op_event_jump`, `op_work_step`, `op_option_step` | 多轮竞争 slot attention 绑定多实体、不确定度上传至策略 `uncertainty` |
| #3 | 多目标与子目标状态机 | `GoalTreeManager`, `V5SubjectSession.admit_and_step_event`, `settle_receipt` | 资源锁互斥、父子取消级联、`model_believed_done != env_confirmed_done`、已取消/完成目标自动屏蔽 `act`/`speak` |
| #4 | 派生结论隔离导出与级联失效 | `DerivedConclusionStore`, `V5SubjectSession.revoke_or_delete_evidence`, `_run_core_step_` | `origin="derived_conclusion"` 且 `external_evidence_weight=0.0`；撤回/删除源证据自动级联作废或物理删除派生结论 |
| #5 | 长输入增量切块与控制抢占 | `IncrementalInputStream`, `V5SubjectSession.feed_text_stream` | 增量 `StreamSegment` 编码与完结去重；`control_kind="cancel"/"stop"` 在块边界立即抢占并取消目标 |
| #6 | 迟到、同步到达与跨时钟域 | `ClockDomainConverter`, `EventTimeScheduler`, `V5SubjectSession.admit_and_step_event` | `(t_observed, arrival_seq, event_id)` 确定性排序、容忍窗内基于快照回滚重放、超时迟到降权并强制触发 `verify` |
| #7 | 世界模型 `0s` 时长定义域与视距 | `world_duration_target_and_loss`, `TaijiEventGraphV5.predict_world` | `log1p(duration / time_unit_s)` 在 `0.0s` 有定义且梯度有限；显式区分输入 `horizon_dt` 与预测 `pred_log1p_duration`/`pred_duration_s` |
| #8 | 类型化动作输出与全非法兜底 | `TypedActionProposal`, `TaijiEventGraphV5.op_option_step`, `V5SubjectSession._run_core_step_` | 带参数、单位、对象引用、前后置/终止条件；全非法掩码显式进入 `wait`/`verify` 安全退出，避免全 `-inf` softmax |
| #9 | 混合记忆物理权限桶隔离 | `V5SubjectState.A_by_scope`, `B_by_scope`, `work_buffer_scopes`, `op_evidence_edit`, `read_evidence` | `secret` 统计物理写入独立作用域桶，严禁混入 `public`；删除/撤回作用域同步清理 `work_buffer` 对应缓存 |
| #10 | 可信度与相关性/可学性解耦 | `EvidenceQualityTuple`, `V5SubjectSession.calibrated_credibility`, `update_source_credibility` | 未核验取中性先验 `0.5`，依据 `settle_receipt` 实证反馈校准可信度，不被高相关性/可学性污染 |
| #11 | 同源转载/自摘要零重复支持 | `op_evidence_edit` (`origin_source_id`, `self_summary`, `history_replay`) | 仅现役正权重同源记录抑制同源转载，避免与有效同源 `fact_update` 冲突 |
| #12 | 事实更新 vs 来源撤回 vs 硬删除 | `op_evidence_edit`, `V5SubjectSession.revoke_or_delete_evidence` | 先执行 `supersedes_record_id` 替换再检重；硬删除清零 `k`/`v`/`raw_vec`、清 `seen_event_keys` 并记录 `param_unlearning_required` |
| #13 | `enc_rev` 完整边界与在线重编码迁移 | `encoder_param_names`, `check_and_bump_enc_rev_`, `migrate_enc_rev_` | 纳入 `Q_heads`、`r_e_out`、`mem_readout_proj` 等编码/读写参数；版本递进时重编码保留原文并重建矩阵 |
| #14 | 岭记忆数值尺度预算与保真缩放 | `V5GraphConfig.max_weight_mass`, `V5SubjectState.ridge_scales`, `_apply_ridge_mass_scaling_`, `solve_F` | 超预算自动执行 `(alpha*A, alpha*B, alpha*lam)` 同方程缩放，保持 `F` 解不变且条件数可控 |
| #15 | 有限存储与诚实撤销边界承诺 | `V5GraphConfig.max_contributions`, `MemoryBudgetManager`, `can_guarantee_exact_revocation` | 超限淘汰旧记录及快照后主动撤销 `exact_revocation_guaranteed` 并推进 `exact_revocation_horizon_seq` |
| #16 | `V / Q / risk / pi / beta_term` 目标闭环 | `TaijiEventGraphV5.op_option_step`, `compute_v5_option_losses` | 统一输出 `q_selected`、`q_advantage`、`policy_expected_q`、`risk_probs`、`risk_horizon_s`、`beta_term_all` 并全部接入损失 |
| #17 | 候选与参数联合生成策略概率 | `arg_discrete_head`, `arg_cont_head`, `joint_behavior_log_prob`, `op_option_step` | 记录模板概率与离散/连续参数完整联合对数概率 `joint_log_prob` 供优化与重要性采样 |
| #18 | 区间唯一归属延迟回执 | `OptionIntervalRecord`, `IntervalRewardLedger.claim_incremental_reward_delta`, `V5SubjectSession.settle_receipt` | 回执去重且仅兑现 `direct_reward - settled_reward_applied` 增量，严禁跨区间或重复记分 |
| #19 | 全决策链版本冻结与跨版本纠偏 | `PolicyChainRevision`, `TaijiEventGraphV5.policy_chain_digest`, `V5SubjectSession.update_policy_on_trajectories` | 编码器/拓扑/合法掩码/权重任一变化即变更 `chain_id`，按开关拒绝或使用截断 IS 比率纠偏 |
| #20 | 跨事件联合训练窗口 | `TaijiEventGraphV5.forward_cross_event_window` | 串行微分化 `op_flow -> op_event_jump -> read_evidence -> predict_world -> decode_next_byte_logits`，直训全部核心支路 |
| #21 | 结构化生长信用、等地位修剪与胶囊兼容 | `compute_group_growth_credit`, `grow_units_v5_neutral_`, `prune_units_equal_standing_`, `align_state_after_unit_pruning`, `align_state_after_evidence_head_growth`, `from_capsule` | SVD 方向生长保持双中性；**老单位与新单位同等参与低分淘汰**；胶囊精确序列化/反序列化 |
| #22 | 安全分段阻塞预算与预提交校验 | `SafeSegmentBudget`, `V5SubjectSession.run_shadow_rebuild_or_migration` | 绑定实时 `event_seq` 与 `cancelled` 状态，超时让渡并在事件推进/取消时中止提交 |

---

## 二、3 轮架构 / 数值 / 运行时深度收敛（2026-12-06）

在完成 22 项实线闭环后，又完成 Stage-1/运行时对齐与 3 轮逐行代码/数学审计并全部补齐回归测试：

1. **Stage-1 训练与压力生长主干精修**
   - 打通 `forward_stage1_byte_lm` 与逐 patch 运行时 `op_event_jump + decode_next_byte_logits` 的严格对齐（含 `wb_*` 因果滑动窗口注意力、`readout_*` 与残差组 `rg.out_proj` 注入 `h_cand`）；
   - 实现不重复窗口遍历采样器 `_NonRepeatingWindowSampler`、70/30 不相交 `val_select / val_ctrl` 切分、跨续训连续平滑退火的学习率状态 `lr_schedule_state`，以及基于一阶泰勒显著性 `|w * dL/dw|` 与回退保护的老新单位等权优胜劣汰剪枝；
   - 新增 `--cross-event-every` 跨事件混合训练窗口支持，并与无噪统计趋势门控按需生长协同工作。
2. **第 1 轮（6 处梯度/记忆/RL/重放漏洞）**
   - 贯通 `forward_cross_event_window` 全链路梯度（保留 `cur`/证据在线写入/滑动历史 `event_h_history`/残差流动衰减/`work_microsteps`），并在 Stage-1 混合窗口写入两条差异化证据；
   - 修复动态扩展证据头后 `init_state`/`op_flow`/`encode_record` 使用 `len(self.K_heads)` 同步；
   - 补齐 `V5SubjectSession` 探索采样、`op_option_step` 离散/连续参数原值重放与真实 `term_action`；
   - 补齐 `late_within_tolerance` 对 `reward_ledger`/`trajectory_buffer`/`action_log`/`conclusions` 的事务性回滚与回执重归因；
   - 激活 `W_init_work`、可微 `op_work_step` 与零初始化 `work_readout_proj`；
   - 修复 `read_evidence` 空记忆泄漏 `r_e_out.bias` 并对齐 `op_option_step` 与 `predict_world` 的上下文读出。
3. **第 2 轮（6 处数学符号/因果/作用域/生命周期问题）**
   - 修正 `compute_v5_option_losses` 中 Option-Critic 终止损失符号 `(1 - 2 * b_t) * (Q_cont - V)`，并由 `V5SubjectSession` 对 `prev_option_idx` 正确归因；
   - 将 `forward_cross_event_window` 中的 `predict_world` 移至 `op_event_jump` 之后（严格因果 `pred_horizon_dt`），并启用多头高斯 NLL + `outcome_logits` 监督，保持多事件 `expr_state` 连续性；
   - 为 `revoke_or_delete_evidence` 加入持久化撤销/删除屏障与快照/重放日志清洗，防止迟到回滚导致已删除证据复活；
   - 改由 `feed_text_stream` 将整段均值向量写入证据库、将前缀 patch 纳入 `replay_log`，并对 `replay_log`/`action_log`/`scheduler.queue` 施加有界上限；
   - `grow_units_v5_neutral_` 继承所属组的 `gamma_z_raw` / `gamma_a_raw` 中位数 logit，避免慢组时间常数退化；
   - 修复 `read_evidence_support_sets` 空集零返回，对齐 Stage-1 `_forward_stage1_impl` 与运行时对 `rg.out_proj` 的贡献。
4. **第 3 轮（5 处混合精度/闭环/边界与 `from_capsule` 摘要刷新）**
   - `solve_F` 在 Cholesky 求解时对 BF16/FP16 自动升维 `float32`，防止 `--bf16` autocast 报错；
   - `IntervalRewardLedger.compute_discounted_returns` 支持 `next_value` 尾端自举，且 `update_policy_on_trajectories` 在 `optimizer.step()` 后自动触发 `migrate_enc_rev_`；
   - `imagine_rollout` 透传 `allowed_scopes` 隔离隐私域并对齐先预测后流动的时序，消除 `dt` 双重计算；
   - 迟到事件若早于已被 `max_snapshots` 淘汰的最老快照，自动降级为 `late_requires_reverify`（强制 `verify` + 降权）；
   - 修复满块流式终结伪造 `0x00` NUL 字节事件、`op_work_step` 的 `work_buffer` 聚合全组 `common_group_readout(nxt.w_work)`、补齐 `align_state_after_residual_group_growth`，以及 `from_capsule` 恢复后刷新 `_last_enc_digest`。

---

## 三、Stage-1 本地探索训练账本（`taiji-v5-stage1-checkpoint-v1`，`0 check / 0 final`）

| 阶段 | Checkpoint 目录（本地 gitignored 路径，纯文本登记） | 核心参数 / 步数 | 验证指标（同尺对照 `8×8×512`） | 验证集全量 / 说明 |
| --- | --- | --- | --- | --- |
| `r3` | `data/v5_stage1_local_512_r3` | `step=85,801` | `val_loss=1.8369 / val_bpb=2.6501` | 较起点 `1.8440 / 2.6603` 下降 `-0.0102 bpb` |
| `r4` | `data/v5_stage1_local_512_r4` | `step=110,801` | `val_loss=1.8194 / val_bpb=2.6249` | 首轮启用不重复采样与泰勒剪枝基线续训 |
| `r5` | `data/v5_stage1_local_512_r5` | `step=135,801` | `val_loss=1.8075 / val_bpb=2.6077` | 连续稳定下降 `-0.0172 bpb` |
| `r6` | `data/v5_stage1_local_512_r6` | `best @ step=159,051` | `val_loss=1.7997 / val_bpb=2.5965` | `val_select 24×8×512` 达 `1.7649 / 2.5462` |
| `r7` | `data/v5_stage1_local_512_r7` | 运行中（从 `r6 best` 续跑 25k 步） | 运行日志截至 `step=164,551`: `val=1.7652 / bpb=2.5466` | 启用 `--cross-event-every 10 --zero-init-aux-cols` 与按需增长；Stage-2 多能力/联合确认尚未签署 |

---

## 四、最新验证命令与实测结果（全部于末次定稿后通过）

1. **格式与静态检查**：
   - 单文件 `python -m black` 全通过（0 未格式化残留）
   - `python -m ruff check --no-cache` 与 `python -m ruff check --no-cache --select B,SIM --ignore B008`：`All checks passed!`
   - `python -m mypy --explicit-package-bases --follow-imports=silent`：`Success: no issues found`
2. **全量态极 v5 测试套件（5 个测试文件）**：
   - `python -m pytest tests/test_v5_event_graph_20261204.py tests/test_v5_audit22_closure_20261204.py tests/test_v5_pressure_growth_20261205.py tests/test_v5_full_22_live_wiring_audit_20261206.py tests/test_v5_alignment_and_saliency_20261206.py -q`：**`60 passed`（0 failed，0 skipped）**
3. **单一主线文档审计**：
   - `python scripts/training/audit_plan_single_mainline.py --json`：`status: "ok"`，`rc: 0`
