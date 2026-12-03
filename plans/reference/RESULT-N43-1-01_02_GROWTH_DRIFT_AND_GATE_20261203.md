# RESULT-N43-1-01_02：零蒸馏习惯自生长、跨语境漂移修复与闭环保持门验证（2026-12-03）

**状态**：已完成（本地 16 套全量回归 67/67 通过，探索阶段；未动用 `check / final`）  
**对应主线决策**：[DECISION-LEDGER](DECISION-LEDGER_20261109.md)（`D-20261203-697`、`D-20261203-698`）  
**所属节点**：[PLAN-N43](PLAN-N43_REFLEX_ROBUSTNESS_AND_CONFIRMATION_20261203.md)（`N43.1.01`、`N43.1.02`）

---

## 1. 核心裁决落实（`D-20261203-698`：彻底去除一切蒸馏）

按 owner 裁决，**全面取消外部模型蒸馏及内部 `F.kl_div` / `teacher_probs` 教师对齐损失**，由**结构化零扰动自生长（Neutral Birth）与淘汰回收（Retirement & Recycling）**原生承担夜间习惯固化与抗遗忘职责：

- `Select-String` 与单测静态断言验证：[`taiji/fast_reflex.py`](../../taiji/fast_reflex.py)、[`taiji/reflex_distillation.py`](../../taiji/reflex_distillation.py)、[`taiji/base_upgrade.py`](../../taiji/base_upgrade.py)、[`taiji/native_runtime.py`](../../taiji/native_runtime.py) 中 **`F.kl_div` 与 `teacher_probs` 出现次数均为 `0`**。

---

## 2. 架构与算法改动摘要

1. **中性诞生 + 局部化习惯单元与结构化淘汰回收**（[`taiji/fast_reflex.py`](../../taiji/fast_reflex.py)、[`taiji/reflex_distillation.py`](../../taiji/reflex_distillation.py)）：
   - `FastReflexHead` 新增局部化习惯单元组（`habit_w_in` 输入维度 `hidden_dim + aux_dim`、`habit_b_in`、`habit_w_out`、`ReLU([fused, aux])` 激活）。
   - `grow_habit_units_neutral_` 在诞生瞬间将 `habit_w_out` 精确置 `0.0`，使新单元出生前后任意输入上的 logit 增量严格等于 `0.0`（实测 `max |(post_logits - pre_logits)| == 0.0`）。
   - `run_sleep_habit_growth` 冻结主干与旧习惯切片 `[:old_n]`，仅在局部 `ReLU([fused, aux])` 正半空间训练新习惯切片，并配合 `silence_reg` 防止无关锚点误触发。
   - 新增 `retire_habit_pattern_` / `recycle_retired_habit_units_` 与 `revoke_source` 闭环，支持对失活/撤回习惯模式进行结构剔除与槽位复用，并通过 `export_meta` / `load_from_state_dict_and_meta` 与 [`taiji/native_runtime.py`](../../taiji/native_runtime.py) 的 `sleep_grow_reflex_habits`、`fast_reflex_head_meta` 完成断点持久化。
2. **`group 0` 跨语境漂移免疫**（[`taiji/fast_reflex.py`](../../taiji/fast_reflex.py)）：
   - 为 `FastReflexHead` 引入 `g0_context_gate`，并在 `train_fast_reflex_head` 中加入多语境高范数残留增强（multi-context high-norm residual augmentation）、`CosineAnnealingLR` 与梯度裁剪，使反射通路在长期中文对话状态残留（`h0_residual_norm = 9.57`）下不发生假阴性漏报或误触发漂移。
3. **双竞技场闭环保持门与多尺度升级稳健化**（[`taiji/reflex_distillation.py`](../../taiji/reflex_distillation.py)、[`taiji/base_upgrade.py`](../../taiji/base_upgrade.py)）：
   - 新增 `evaluate_closed_loop_arena_gate`，在底座热替换与夜间习惯固化验收阶段直接联合检验 `DesktopCupHeatArena2D` 与 `DigitalOSGuardArena` 的生存率与误触发率（`survival == 1.0, fp == 0.0`）以及基础反射保持率；不通过则自动回滚（`rolled_back=True`）。
   - 为底座升级后的反射头再适应引入确定性 3-offset 种子选择与固定超参机制。

---

## 3. 实测数据（本地云端 Checkpoint `step=3750` / `step=10750`）

来自 [`tests/test_n43_1_01_reflex_growth_and_drift_fix_20261203.py`](../../tests/test_n43_1_01_reflex_growth_and_drift_fix_20261203.py) 及独立探针测算（`best.pt` `step=3750` 与 `best_step10750.pt` `step=10750`）：

### 3.1 `N43.1.01`：零蒸馏习惯生长与连续中文残留漂移免疫（`best_step10750.pt`）

| 指标 | 实测值 | 说明 |
| :--- | :--- | :--- |
| 中性诞生 logit 偏移 | `0.0` | `grow_habit_units_neutral_` 前后严格零扰动 |
| 夜间生长准入与新增单元 | `sleep_grow_accepted=True`，`n_habit_units=8` | 撤回 `src_bad_habit` 后结构淘汰/回收，保留合法模式 |
| 基础反射与文本保持跌落 | `basic_retention_drop=0.0`，`text_ret_drop=0.0` | 无 `F.kl_div` 条件下零保持损失 |
| 白天中文推理残留范数 | `h0_residual_norm=9.57` | `observe_and_respond` 长中文输入后**不重置状态** |
| 14 tick 连续反射端到端时延 | `p50=0.8572 ms`，`p95=1.2023 ms` | 远低于 `< 5.0 ms` 门限，慢路零调用（`wa_calls==0`） |
| 物理桌面竞技场 `DesktopCupHeatArena2D` | `full=1.0`，`slow_only=0.0`，`fp=0.0` | 相对慢路基准稳定零误伤全救 |
| 数字防护竞技场 `DigitalOSGuardArena` | `full=1.0`，`slow_only=0.0`，`fp=0.0` | 相对慢路基准稳定零误伤全救 |

### 3.2 `N43.1.02`：投毒拒绝回滚与 5 种子再适应稳健性（`step=3750 -> step=10750`）

- **投毒拒绝验证**：向 `best_step10750.pt` 注入低温误报样本（`poison_cool_cup`, `25.0℃`）后触发 `sleep_grow_reflex_habits`，闭环/保持门判定 **`accepted=False`、`rolled_back=True`**，`n_habit_units` 精确恢复到生长前状态。
- **5 种子固定超参热替换**（`step=3750 -> step=10750`，`epochs=200, lr=6e-3, weight_decay=2e-3`）：

| Seed | `accepted` | `post_adapt_basic_acc` | `chosen_adapt_seed` | `cl_passed` | `desk_surv` / `fp` | `os_surv` / `fp` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `421` | `True` | `1.0` | `421` | `True` | `1.0` / `0.0` | `1.0` / `0.0` |
| `1001` | `True` | `1.0` | `1001` | `True` | `1.0` / `0.0` | `1.0` / `0.0` |
| `2026` | `True` | `1.0` | `2026` | `True` | `1.0` / `0.0` | `1.0` / `0.0` |
| `4213` | `True` | `1.0` | `4213` | `True` | `1.0` / `0.0` | `1.0` / `0.0` |
| `9999` | `True` | `1.0` | `9999` | `True` | `1.0` / `0.0` | `1.0` / `0.0` |

---

## 4. 代码质量与全量回归验证

- `black`、`ruff check --no-cache`、`ruff check --select B,SIM`、`mypy`：改动模块与测试文件均 **0 错误**。
- 无争用全量 16 套主线测试回归（最终代码改动后执行）：
  - Batch A（`N39.1–N40.4 + e2e + contract`）：**`45 passed in 57.77s`**。
  - Batch B（`N41.1–N43.1`）：**`22 passed in 114.75s`**。
  - 合计：**`67 / 67 passed`**。

---

## 5. 结论与待批边界

- `N43.1.01` 与 `N43.1.02` 目标全部达成且全量回归绿灯；`check / final` 与 `N43.1.90` 多种子确认测试均未越界运行，等待 owner 批准后进入 `N43.1.90`。
