# 态极 V6（`taiji-native-event-graph-v6`）设计存档

> **时间跨度**：`2026-12-08 → 2026-12-11`（提交 `3d6c64897`，生长后自校准 `taiji/v6_self_calibration.py`）  
> **Schema**：`taiji-native-event-graph-v6`  
> **状态**：**阶段一收官完成（`v5 → v6` 蒸馏后本地续训至 `step=75,310`，`val_v9 bpb=1.8633`）**  
> **主实现与权威档案**：[event_graph_v6.py](../../../taiji/event_graph_v6.py)、[v6_growth_controller.py](../../../taiji/v6_growth_controller.py)、[v6_self_calibration.py](../../../taiji/v6_self_calibration.py)、[CONSOLIDATION_20261211.md](../CONSOLIDATION_20261211.md) §2–§3

---

## 一、核心架构革新（V5 → V6）

1. **命名加法事件总线 + `d_ref` 锚定缩放**：
   - 将 V5 的 `8d+p` 宽拼接改造为共享**命名加法事件总线**（全局维度 `d_model`），并使用 `scale_floor_norm_v6(x, d_ref=d_ref)` 使分子归一化分母锚定在参考维度 `d_ref`（追加零通道时保持 `[scale_floor_norm(x), 0]` 逐位等价，这是 `bus_dim` 零扰动扩容的数学基础）。
2. **五轴开放式零扰动生长（[taiji/v6_growth_controller.py](../../../taiji/v6_growth_controller.py)）**：
   - 统一协同五条生长轴：`units`（`u_g`）、`rec_rank`（`r_g`）、`bus_dim`（`d_model`）、`depth`（`serial_stage / expr_layer / residual_group`）、`window / evidence_head`；
   - **跨轴解锁机制**（`v6_growth_controller.py`）：当深度轴（`serial_stage` / `expr_layer`）或总线扩宽被证实有效时，自动清除各组 `units` 锁定状态，允许局部群继续扩展。
3. **生长后连续稳态自校准门 `g ∈ [0, 1]`（[taiji/v6_self_calibration.py](../../../taiji/v6_self_calibration.py)）**：
   - 与等权质量修剪解耦：新长出的宏观子块在 `g = 1.0` 经历短暂适应期后沿 `probe_step=0.25` 向下探测；若在验证集检出承重阻力（`loss > baseline + resist_tol`, `5e-4`）即停在 `resting_equilibrium` 保留记忆而不粗暴回滚；仅零阻力触底 `g = 0.0` 时才物理切除；后续出现新容量压力时先从 `0.5 → 0.75 → 1.0` 唤醒储备再开辟全新参数。

## 二、Stage-1 关键实测锚点（[CONSOLIDATION_20261211.md §2](../CONSOLIDATION_20261211.md#2-v6-收束训练与证据)）

- **首次真实零扰动 `bus_dim` 扩宽**：`step=64,000` 触发 `bus_dim 192 → 224`（`8,078,173 → 10,785,277` 参数），切换瞬间验证损失 **`1.3757 → 1.3758`**（近似零扰动）。
- **`step=75,310`（wall-clock 3h 干净停止，主评 `75,000`）**：`val_v9_16x8x512 bpb=1.8633`（CE `1.2916`），`world_pred cos_next=0.9342`，`in-context gap75=+0.6273 bpb`。

## 三、向 V7 过渡的原因

1. V6 组间注意力缩放与固定 `d_ref` 随 `d_model` 持续拉宽会让总线单通道能量被稀释（需要平滑 `d_ref` 退火、多头固定 `head_dim=32` 注意力与 Matryoshka 前缀能量追踪）；
2. `V6` 的微批梯度与三矩阵循环在 CPU/GPU 吞吐、渐近稳定性检验（OLS vs 自相关）与 Taylor 梯度噪声偏置方面存在优化空间；
3. 需要把庞大单体 `event_graph_v6.py`（5,445 行）拆分为干净、支持设备按预算激活（`DeviceActivationProfile`）的模块化架构 → 由此演进至 `V7`（[V7 档案](DESIGN-TAIJI-V7_ARCHIVE.md)）。
