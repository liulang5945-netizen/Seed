# 态极 V7（`taiji-native-event-graph-v7`）设计存档〔冻结对照组 `v7-frozen`〕

> **时间跨度**：`2026-12-10 → 2026-12-13`（Stage-1 R1 → R2 → R3 至 `step=58,081` 封卷）  
> **Schema**：`taiji-native-event-graph-v7`（[taiji/v7/](../../../taiji/v7/__init__.py)）  
> **状态**：**彻底冻结作为 V8 端到端对照臂（`v7-frozen` 标签；代码与权重不再改动）**  
> **权威总账**：[CONSOLIDATION_20261211.md](../CONSOLIDATION_20261211.md) §4 & §9 · [DESIGN-TAIJI-V8_20261212.md §1–§2](../DESIGN-TAIJI-V8_20261212.md#2-核心问题谱系与已证伪的七大死路)

---

## 一、模块化引擎架构（10 模块重构，已被 V8 干净抽取继承）

| 模块（`taiji/v7/`） | 核心工程与数学贡献 |
|---|---|
| `event_core.py` | 全 3D 向量化事件群核，消除逐群 Python 循环 |
| `expr_plane.py` | 经实证对比后选定 **CausalDepthwiseConv1d + Chunkwise-WY `GatedDeltaNet`** 替换对角递归/块 GRU，换取更强长程表达与复制召回（`copy_recall=3.0007` vs 600 步上界 `3.2646`） |
| `elastic.py` | **Matryoshka 弹性投影 + `PrefixEnergyTracker`**（按实测前缀能量比 $\rho_b$ 校准而非线性 $d_a/d$）、光滑 `d_ref` 退火及冲突梯度投影 |
| `homeostasis.py` | **零开销 autograd 稳态门 `V7HomeostaticGateBank`**（直接读 `dL/dg_k`）、`V7HomeostasisController` 基于优化器步数收敛 |
| `growth_controller.py` | **Newey–West HAC 斜率检验 + Bonferroni 临界 `t` 校正** + 无偏组级二阶 Fisher `E[(Σ w·g)²]` + 新生长切片局部 warmup |
| `cognitive_ports.py` / `config.py` | 12 项 V5 运行时接口端口化 + `V7DeviceActivationProfile`（按算力预算裁切激活宽度/层数/缓冲，不改同一权重） |

## 二、R1 → R3 完整终局实测记录（V8 平行基准线）

- **L4 R1（`26,081` 步）**：暴露 units 压力独占短路、宏观瀑布固定顺序与 `settle=4` 过早回滚问题，后续以三刀均衡修复与验证闭环四刀解决（[CONSOLIDATION §9](../CONSOLIDATION_20261211.md#9-2026-12-11-深夜追加v7-阶段一-l4-r1-收官--均衡生长三刀--r2-本地开跑)）。
- **本地 R2 收官（`42,081` 步）**：`expr 1→2` 首次在公平 settle 下 `hold_equilibrium` 存活（`val=1.3881 / bpb=2.0026`），同时揭露 Group 2/3 输入各向异性导致 **tanh 永久饱和吸引子**（`mean tanh'=0.09/0.10`，Group 3 94% 静态码）与 R 零初始化 2% 噪声墙。
- **本地 R3 终局（`step=58,081`，`v6` 蒸馏热启 + 起点 `÷4` 解饱和）**：
  - 终点 `val=1.3302 / bpb=1.9190`（`best_v7.pt` @`57,881` **`val=1.3299 / bpb=1.9187`**）；
  - 终态拓扑：`9,196,093` 参数（`d_model=256 / serial=3 / expr=3 / evidence=3 / units=[51,56,48,48]`）；
  - **宏观 4 次生长全数存活，但微单元零初始化 cohort 三轮判定全为 `0/201 = 0.0%` 留存**。

## 三、V7 专项诊断定案与向 V8 净切演进的原因

V7 晚期专项红队诊断系统性证伪了七条死路（详见 [DESIGN-TAIJI-V8 §2](../DESIGN-TAIJI-V8_20261212.md#2-核心问题谱系与已证伪的七大死路)），其中最核心的是：**① `R_new=0` 在 Adam 逐坐标归一化下卡死在 `~2%` SNR 噪声墙；② 小尺度 `r_scale` 被旁路 `W_w` 共线吸收；③ `R` 侧对称分裂在 $P_+=P_-$ 共享读出下一阶输入梯度完全一致（`cos=0.9984` 恒定锁死，`SNR_a = −0.095`）**；叠加早先为补救零出生而堆积的补丁链与刚性锁轴逻辑已混合归因。  
因此 `2026-12-13` 凌晨 owner 裁定 **`v7` 彻底冻结封卷**，将底层经实证有效的物理引擎（3D 向量化群核 + DeltaNet + Matryoshka + `dL/dg` 稳态门）自含抽取为 `taiji/v8/`，全面切换至 **Theorem-1 P 侧信用反对称分裂**与宽松弹性闭环（[DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md)）。
