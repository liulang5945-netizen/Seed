# 态极 V8（`TaijiEventGraphV8`）设计主档索引页

> **状态**：**活跃研发主线（`v1.10`，2026-12-17）**  
> **单一权威主设计规范**：👉 **[DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md)**（R1–R48 全修订保留；本页仅作 `plans/reference/designs/` 目录下的导航与版本速览，**正文不复制、不双写**，以免产生规范漂移）。

---

## 一、快速索引

| 项目 | 位置 |
|---|---|
| **V8 完整设计定稿（v1.10）** | [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md) |
| **自含源码包** | [taiji/v8/\_\_init\_\_.py](../../../taiji/v8/__init__.py)（含 `analytic_seed` / `event_core` / `elastic` / `expr_plane` / `homeostasis` / `growth_controller` / `model` / `config` / `cognitive_ports`） |
| **Stage-1 训练与基准脚本** | [train_v8_stage1.py](../../../scripts/training/train_v8_stage1.py)、[bench_v8_throughput.py](../../../scripts/training/bench_v8_throughput.py)、[bench_v8_analytic_seed_zh.py](../../../scripts/training/bench_v8_analytic_seed_zh.py) |
| **V8 全套回归测试（9 文件 76 项）** | `tests/test_v8_*.py` |
| **阶段演进总账** | [CONSOLIDATION_20261211.md §9](../CONSOLIDATION_20261211.md) |
| **冻结对照组（V7）** | [DESIGN-TAIJI-V7_ARCHIVE.md](DESIGN-TAIJI-V7_ARCHIVE.md) |

## 二、当前版本（v1.10）相对 V7 的核心跃迁摘要

1. **核心数学与微观生长范式切换**：砍除 V7 零初始化/`r_scale`/`R` 侧分裂与刚性锁轴补丁链；唯一微生长采用 **Theorem-1 P 侧信用反对称分裂**（`grow_units_split_p_`，R 侧精确克隆 + `P/W_out` 对半 + `±αd_p` 正交破缺 + 广义 Rayleigh 商抗拥挤 `d_p` + `(½m, ¼v)` 输入动量继承 + 3× 助推），配合 **`M34` 孪生专用无损回并**与 `merge_dval` 三态宽进共训结算。
2. **语料直构紧凑小参数闭式种子（Stage-A）**：[analytic_seed.py](../../../taiji/v8/analytic_seed.py) 按去噪多滞后 Hellinger 与多尺度 patch Hankel CCA 谱零预设推导小拓扑（`v9` 中文上为 `1.21M`），纯前向闭式构造高 `tanh'`、正交低冗余初态。
3. **优化作用量时钟 $\Lambda$、六轴宏观均衡与软校准体系**：$\Lambda = \sum \eta_{\text{eff}}$ 统一节拍、开放平台阈值（`0.030 / 0.025 / 0.10`）与 `merge`/`merge_undiff` 宏轴让位、`_plan_macro_axis` 六轴分级均衡（纳入 `window` / `evidence_head(delta=0.5)` / `cog_dim`，结合校准保护撤防 `pending_growth_eval`、切除后 `axis_ineffective` 降级与 `locked_axes` 可见性消除防死循环，R45/R48）+ 扩窗 `-14.0` 偏置 800 步平滑解冻（R45）、`forward_cross_event_window` 逐事件 `goal/horizon` 对齐与 `world_up` 唤醒锚（R46）、连续 `0~1` `homing` 软校准与活跃切片边界合页 `P` 去相关（R43/R44）。
4. **阶段性实测进度（遵循 R47 纵向突破判据与能力声明纪律）**：
   - **R1 从零完整曲线（已收官 `e5f6661aa`）**：`58,081` 步 `val=1.3377 / bpb=1.9298 @6.72M`（比 V7 R3 少 `27%` 参数，五通道全闭环）；
   - **CPU 无损吞吐加速（本机 4 线程实测）**：`R2_1.2M` **`+41.0% (1.41×)`**，`R1_6.4M` **`+43.0% (1.43×)`**；CUDA 路径完成代码校验与单测覆盖；
   - **R2 本机纵向突破与 Round 4 全器官实测收官（非通用能力终局）**：`1.21M` 紧凑种子在 R2–R3 推进至 `step=173,063`（`3.48M`, `wb=64`, `val_v9_old=1.7610 / val_v9_clean=1.8575 bpb`）；合入 R48 修复后于零泄漏去重 `v9_clean` 跑满 Round 4（`step=231,845`, `3.66M`, `serial=4, expr=4, ev=3, wb=64, u=[27,42,50,57]`），实现 **`val=1.2598 / bpb=1.8175`**（`ctrl=1.3040`）、独立重测 **`val_v9_clean_16x8x512 = 1.2432 / 1.7935 bpb`**（`val_v9_old=1.7198`、`val_v7=2.2099`）；四支柱与门控消融证实全器官同步变强（`copy gap_75/147/219 = +0.5431/+0.3728/+0.2507` 且 `window_tail→0` 后 `gap_147/219` 崩塌至 `+0.0858/-0.0352`；`world_pred mean32_cos_u=0.8516 / cos_z=0.9461 / world_up_new_norm=0.5089`；`evidence cross_topic=0.7354`、`evidence_head[2]→0` 退化 `-0.0264`；`serial_stage[3]@0.3438` 呈严格内点最优 `+0.0053@0.0 / +0.0100@1.0`）。按 R47 裁决以「纵向破顶 + 因果承重 + 全器官共成长」为核心判据（同参数预分配对照臂降为可选参考），开放通用对话与多步推理能力仍未签字。
