# 态极 V3 / U2 / N31–N37 演进设计存档

> **时间跨度**：`2026-10-30 → 2026-11-26`（`09–20`、`22.1–22.8`、RouteB、`S0/S1-RT` 与 `N31–N37` 唯一执行阶梯）  
> **代际定位**：以受控测试床探索「可学习内容核心 + 目标条件读取 + 选择性门控单元 + 分裂/合并生命周期 + 多能力闭环」，并在 `N36/N37` 完成首个有界交付runtime与8态运营状态机收口。  
> **状态**：**历史已冻结收口（`≤N37` 保持零改动与既有范围标签）**  
> **权威总账**：[CONSOLIDATION_20261126.md](../CONSOLIDATION_20261126.md) · [MAINLINE.md](../../MAINLINE.md) · [DECISION-LEDGER_20261109.md](../DECISION-LEDGER_20261109.md) · [INVARIANT-LEDGER_20261103.md](../INVARIANT-LEDGER_20261103.md)

---

## 一、三条主要代码演化支路

1. **内容与关系核心（`new_core_v1..v3` / LivingCore `R021`）**：
   - [native_content_core.py](../../../taiji/native_content_core.py)、[native_content_core_v3.py](../../../taiji/native_content_core_v3.py)、[living_core.py](../../../taiji/living_core.py)（`SCHEMA="taiji-living-core-r021-v1"`）：确立可学习内容记录状态、`query + time` 条件化读取、逐步字节解码及 `OP2` 记录优先复制指针辅助监督。
   - **沉淀结论**：发现仅用「新生儿份额门槛（`newborn_share`）」无法区分随机方向，确立了必须使用**绝对净贡献门槛**（LivingCore `09.6.8`）与 `M34`（非复制单元不可任意函数中性合并）命题。
2. **Route A / B 神经单位与分裂-合并研究（`u2_neural_units` & `u2_selective_units`）**：
   - [taiji/u2_neural_units.py](../../../taiji/u2_neural_units.py) + [taiji/u2_neural_birth.py](../../../taiji/u2_neural_birth.py) + [taiji/u2_split_merge.py](../../../taiji/u2_split_merge.py)：在 `22.5.1 check②` 挣得 `b_parent_earned`；同时产出三项跨代关键发现：
     - **`D-45`（证伪双零出生）**：`r_new=0` 且 `p_new=0` 导致梯度恒零永久死单元；改为活入口初始化 + 存活门；
     - **`D-120` 关轴登记**：在共享读出（`p_+ = p_- = 0.5p_*`）下分裂 `r`，输入一阶梯度完全一致，pair 相关性达 `0.985/0.992/0.979`，判为 **`unit_split_merge_absent`**（该结构锁直到 V8 的 `P` 侧反对称分裂才被正式打破）；
     - **`22.7` 等算力终局**：即使信用方向有效，若未胜过同参数量预分配对照臂，仍诚实判 `growth_benefit_not_established`（成为 V8 阶段 B 强制设立同参数对照臂的直接依据）。
   - [taiji/u2_selective_units.py](../../../taiji/u2_selective_units.py)（`S0`，`D-225 / D-227 / D-228`）与 [D-329](../../../taiji/gru_rt.py)：用等 FLOPs 配平发现选择性 `S0` 相对 GRU 的优势几乎全部来自末端 `multiplicative read_gate`（效应量 `+0.484 / +0.470`），而选择性门本身增益接近 `0`（`+21%` 参数、`1.76×` CPU 开销），裁定切换轻量化 `GRU + read_gate`（`REPLACE-STANDARD`）。
3. **`taiji-gru-rt` 与 `N31–N37` 有界闭环收口（`gru_rt.py` / `operational_state_machine.py`）**：
   - [taiji/gru_rt.py](../../../taiji/gru_rt.py) 诚实标记外部任务路由，支撑 `N31`（路由/泛化/生长/动力学）→ `N32` → `N33`（原地可塑性与生长决策学习）→ `N34`（百会话持久 + 崩溃恢复 + 六轴全过）→ `N35`（B1 8/9 门部分确认）→ `N36`（可运行交付接管包 `D1..D5`）→ `N37`（8 态运营状态机 + 6 步影子升级 + 三层变更分流 `O1..O6`）。

## 二、向 V4 过渡的动因

`N31–N37` 在**封闭词汇与受控合成环境**中验证了持续状态、崩溃恢复、可信度纠正、物理因果迁移与工程交付壳；但面对**开放自然中文连续字节流**时，仍受限于任务列路由与小闭集表示。于是 `2026-11-26` 开启 `N38` 原生字节组骨干 **`V4`**，转向大规模真实语料端到端表征建设。
