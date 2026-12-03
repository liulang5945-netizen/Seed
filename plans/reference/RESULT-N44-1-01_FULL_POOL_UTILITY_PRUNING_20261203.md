# `RESULT-N44-1-01`：全池老新等权代谢、实用价值汰弱除害与反射头全可塑化（2026-12-03）

> 文档状态：[证据] — 记录依 owner 裁决完成的 `N44.1.01`（取消主干网对初始 `base` 老单位的淘汰豁免特权、升级实测激活度 × 出边范数实用价值与隔离除害验旧、并将 `FastReflexHead` 统一为全可塑可生长/可淘汰单元池）。全量回归绿灯，`check / final / holdout` 全程 `0` 读取。

---

## 1. 改进背景与架构改动摘要

此前系统虽已彻底移除 `F.kl_div` 蒸馏，但「不利剔除」仍存在两处架构不对等：① [`NativeGrowthController.run_shadow_recycle_cycle`](../../taiji/native_growth_controller.py) 第 2 档分位数淘汰写死 `unit_branches[j] != "base"`，使初始 `base` 老单位事实上免于修剪；② 仅静态查看出边权重范数而未联合真实激活利用率与逐群除害净收益隔离；③ [`FastReflexHead`](../../taiji/fast_reflex.py) 仅支持对新增 `habit_*` 单元做模式淘汰，原有 `mlp_hidden` 基础隐藏层只可调参而不可增删。

本次在**不改动 `TaijiNativeCognitiveBackbone` 前向公式与 `state_dict` 格式（完全兼容既有 `best.pt` / `best_step10750.pt` 与 CUDA Graph）**的前提下完成三项统一升级：

1. **主干网老新同权全池竞争（[`taiji/native_growth_controller.py`](../../taiji/native_growth_controller.py)、`data/taiji_ops/growth_policy.json`）**：
   - `NativeGrowthPolicy` 新增 `recycle_include_base_units`、`recycle_weak_ratio` 与 `recycle_pool_quantile`（实训策略配置 `recycle_include_base_units=true, recycle_weak_ratio=0.55, recycle_pool_quantile=0.05`；数据类默认值保持 `0.0` 以兼容历史纯权重合成单测），将所有 `mature` 老/新单位放进同一竞争池，同时继续保护尚在适应期的 `immature` 新生单位与每群最小存活下限 `min_units_per_group=64`。
2. **实用价值打分与逐群影子除害隔离（[`taiji/native_growth_controller.py`](../../taiji/native_growth_controller.py)、[`scripts/training/n38_2_02_pretrain_native_zh.py`](../../scripts/training/n38_2_02_pretrain_native_zh.py)、[`taiji/wake_sleep.py`](../../taiji/wake_sleep.py)）**：
   - 新增 `measure_group_unit_activity`，联合实时探针激活 `0.5 * (|z| + |a|)` 与出边范数 `||unit_p|| + ||unit_w_out||` 计算综合实用价值 `utility`（`scoring_mode="utility_norm_x_activity"`）；当全网合批触发保持门超限时自动退回逐群/半批影子试删，优先保留 `net_gain >= 0`（删后验证集 `-NLL` 反而上升的有害单位）并隔离回滚受损群，回执新增 `retired_base_count`、`retired_grown_count`、`used_activity_probe` 与 `net_gain`。
   - [`scripts/training/n38_2_02_pretrain_native_zh.py`](../../scripts/training/n38_2_02_pretrain_native_zh.py) 的定期 `recycle_every` 与 [`taiji/wake_sleep.py`](../../taiji/wake_sleep.py) 的睡眠期巩固回收均已接入真实验证张量 `probe_inputs`。
3. **`FastReflexHead` 统一全可塑单元池（[`taiji/fast_reflex.py`](../../taiji/fast_reflex.py)、[`taiji/native_runtime.py`](../../taiji/native_runtime.py)）**：
   - 新增基于中性诞生的 `grow_base_units_neutral_`（`action_logits` 新列精确 `0.0`，出生偏移严格为 `0.0`）、`retire_base_units_`、`recycle_retired_base_units_`（受 `min_base_units` 保护）、统一打分 `score_all_units` 及带半批回退的影子修剪 `prune_weak_units_shadow_`；更新 `export_meta / load_from_state_dict_and_meta` 支持变宽 `mlp_hidden / action_logits` 与既有历史检查点无损加载。
   - [`TaijiNativeRuntime`](../../taiji/native_runtime.py) 新增 `prune_weak_reflex_units`，同时受静态锚点保持门（`<= 0.02`）与双仿真靶场闭环门（`evaluate_closed_loop_arena_gate`）双重护航，失守即回滚并记入 `ActionLifecycleLedger`。

---

## 2. 实测数据与全量回归核验（均在最终代码改动后执行）

1. **静态格式与类型检查（0 错误）**：
   - 单文件顺序 `black`、`ruff check --no-cache`、`ruff check --no-cache --select B,SIM --ignore B008` 与 `mypy --explicit-package-bases --follow-imports=silent` 在全部 `6` 个新建/改动 `.py` 文件上均 **0 错误**。
2. **云端实权重只读探针（`data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt`）**：
   - 启用 `growth_policy.json` 全池竞争＋中文验证探针实测：`accepted=True`、`include_base_units=True`、`used_activity_probe=True`、`scoring_mode="utility_norm_x_activity"`，跨 `6` 群联合回收 **`96` 个弱贡献成熟单元（含 `94` 个初始 `base` 老单位＋`2` 个新生长单位）**，结构由 `[539, 512, 512, 512, 512, 512]` 压实为 `[523, 496, 496, 496, 496, 496]`（参数由 `22,689,605` 减至 `22,494,245`），验证 `-NLL` **`retention_drop=0.0`、净收益 `net_gain=+0.015591 nats`**。
3. **`FastReflexHead` 统一全池修剪闭环实测（[`tests/test_n44_1_01_full_pool_utility_pruning_20261203.py`](../../tests/test_n44_1_01_full_pool_utility_pruning_20261203.py)）**：
   - `grow_base_units_neutral_` 出生前后 logit 偏移严格 `0.0`；`prune_weak_reflex_units` 在带闭环双靶场门禁下将基础反射隐单元从 `102` 精简至 `86`（剔除 **`16` 个弱旧基础单元**），`retention_drop=0.0`、`closed_loop_gate.passed=True`（桌面/数字防护均 `1.0` 存活、`0.0` 误伤）；人工制造保持跌落时精确回滚；`commit_timeline / recover_from_dir` 跨进程完整恢复已修剪维度。
4. **无争用回归测试总览（100% 通过，0 跳过）**：
   - 骨干网 + 全池代谢专项（[`test_native_cognitive_backbone_20261127.py`](../../tests/test_native_cognitive_backbone_20261127.py) + [`test_n44_1_01_full_pool_utility_pruning_20261203.py`](../../tests/test_n44_1_01_full_pool_utility_pruning_20261203.py)）：**`25 passed in 36.52s`**。
   - `N41–N43` 反射与确认套（`7` 个测试文件）：**`23 passed in 121.37s`**（原有探索/确认合同全数保持通过）。
   - 合计：**`48 / 48 passed`**。

---

## 3. 对 Colab L4 `v7` 续训的衔接确认

- 新逻辑与既有云端权重 `data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt` 及 `data/colab_l4_bundle/train_v7_clean.bin` / `val_v7_clean.bin` 完全兼容；下轮使用此前核对好的 [`scripts/training/n38_2_02_pretrain_native_zh.py`](../../scripts/training/n38_2_02_pretrain_native_zh.py) 启动云端 L4 续训时，`recycle_every`（默认每 `2000` 步）将自动携带真实中文 `val` 探针并对全池老新单位一视同仁地优胜劣汰。
