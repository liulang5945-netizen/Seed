# 态极 V5（`taiji-native-event-graph-v5` / `N45`）设计存档

> **设计日期**：`2026-12-04 → 2026-12-08`  
> **Schema**：`taiji-native-event-graph-v5`  
> **状态**：**核心数学底盘（5 算子 + 22 条运行时规则完整保留于 V6 / V7 / V8）**  
> **主实现与权威档案**：[taiji/event_graph_v5.py](../../../taiji/event_graph_v5.py)、[taiji/v5_pressure_growth.py](../../../taiji/v5_pressure_growth.py)、[TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md §41](../TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md#native-algorithm-v5)、[RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md](../RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md)

---

## 一、核心突破：五算子连续时间事件神经图与 22 项运行时规则

V5 彻底分离**外部物理时间流**、**同步观测事件跳变**、**可撤销来源证据记忆**、**无污染工作思维**与**半马尔可夫选项策略**：

1. **`op_flow`**：无事件区间按真实 `Δt >= 0` 做封闭锚点指数弛豫（`μ_g + exp(-γ_g Δt) ⊙ (h_g⁺ - μ_g)`），内部思考与跨主机断点恢复不伪造环境时间。
2. **`op_evidence_edit`**：可加可减的岭回归充分统计 `(A_j, B_j)` 配合权限作用域隔离（`secret` vs `public`）、来源可信度校准、`enc_rev` 编码演化重迁移及有限预算诚实撤销承诺（`exact_revocation_horizon_seq`）。
3. **`op_event_jump`**：各异质群（`taus = (0.1, 1.0, 10.0, 100.0)`）同步读取跳变前快照与群体间注意力消息 `m_g`，更新单元 `z_g⁺`、适应迹 `a_g⁺` 与群稳态 `h_g⁺`（门 `ℓ_g` 不乘 `Δt`）。
4. **`op_work_step`**：隔离在 `(w_g, M_W, buffer)` 内的 GRU 工作迭代与有限想象推演（`imagine_rollout`），严禁将自身未核验陈述或裸想象注入事实证据 `M_E`。
5. **`op_option_step`**：条件化 11-选项策略（`read_memory / think / imagine / verify / act / speak / consolidate / grow / prune / rest / wait`）与 `(1 - 2β_t)(Q - V)` 终止/SMDP 信用。

22 项显性静态规则审计与 3 轮梯度/记忆/RL 修补通过 **`60/60`** 回归测试（[RESULT-V5-AUDIT22](../RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md)）。

## 二、噪声免疫平台检测与自适应生长控制器（[taiji/v5_pressure_growth.py](../../../taiji/v5_pressure_growth.py)）

- **OLS 平台期门控 + 奇偶微批余弦相干检验**（`min_grad_coherence = 0.15`，过滤零均值语料熵噪）；
- **`float64` 确定性 SVD 信用出生**（提交 `64d692624` 修复 `float32` 舍入导致的 CI 平台掷硬币问题）+ 全 4 矩阵 Taylor 显著度 + 修剪抖动追责。
- **Stage-1 L4 实测锚点**：`v5_base`（约 `20.85M` 参）续训至 `step=220,301` 达 `val=1.4031 / bpb=2.0242`（`ctrl=0.9175`）。

## 三、向 V6 过渡的结构瓶颈

V5 在真实长训后暴露了三点限制：① 拼接总线 `x_g ∈ R^(8d+p)` 引入宽拼接瓶颈，难以零扰动自由扩展总线维度；② 全局只有微单元/证据头局部扩缩，缺少系统性五轴零扰动扩展与连续稳态自校准门 `g ∈ [0,1]`；③ 逐群孤立循环在 Stage-1 吞吐与长程序列复制上仍不够灵活。遂开启 `taiji-native-event-graph-v6`（[V6 档案](DESIGN-TAIJI-V6_ARCHIVE.md)）。
