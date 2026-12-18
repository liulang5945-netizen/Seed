# 态极 V8（`TaijiEventGraphV8`）设计主档索引页

> **状态**：**活跃研发主线（`v1.10`，2026-12-18）**  
> **单一权威主设计规范**：👉 **[DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md)**（R1–R49 全修订保留；本页仅作 `plans/reference/designs/` 目录下的导航与版本速览，**正文不复制、不双写**，以免产生规范漂移）。

---

## 一、快速索引

| 项目 | 位置 |
|---|---|
| **V8 完整设计定稿（v1.10）** | [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md) |
| **自含源码包** | [taiji/v8/\_\_init\_\_.py](../../../taiji/v8/__init__.py)（含 `analytic_seed` / `event_core` / `elastic` / `expr_plane` / `homeostasis` / `growth_controller` / `model` / `config` / `cognitive_ports`） |
| **Stage-1 训练与基准脚本** | [train_v8_stage1.py](../../../scripts/training/train_v8_stage1.py)、[run_colab_l4_v8.sh](../../../scripts/training/run_colab_l4_v8.sh)、[bench_v8_throughput.py](../../../scripts/training/bench_v8_throughput.py)、[bench_v8_analytic_seed_zh.py](../../../scripts/training/bench_v8_analytic_seed_zh.py) |
| **V8 全套回归测试（10 文件 79 项）** | `tests/test_v8_*.py` |
| **阶段演进总账** | [CONSOLIDATION_20261211.md §9](../CONSOLIDATION_20261211.md) |
| **冻结对照组（V7）** | [DESIGN-TAIJI-V7_ARCHIVE.md](DESIGN-TAIJI-V7_ARCHIVE.md) |

## 二、当前版本（v1.10）相对 V7 的核心跃迁摘要

1. **核心数学与微观生长范式切换**：砍除 V7 零初始化/`r_scale`/`R` 侧分裂与刚性锁轴补丁链；唯一微生长采用 **Theorem-1 P 侧信用反对称分裂**（`grow_units_split_p_`，R 侧精确克隆 + `P/W_out` 对半 + `±αd_p` 正交破缺 + 广义 Rayleigh 商抗拥挤 `d_p` + `(½m, ¼v)` 输入动量继承 + 3× 助推），配合 **`M34` 孪生专用无损回并**与 `merge_dval` 三态宽进共训结算。
2. **语料直构紧凑小参数闭式种子（Stage-A）**：[analytic_seed.py](../../../taiji/v8/analytic_seed.py) 按去噪多滞后 Hellinger 与多尺度 patch Hankel CCA 谱零预设推导小拓扑（`v9` 中文上为 `1.21M`），纯前向闭式构造高 `tanh'`、正交低冗余初态。
3. **优化作用量时钟 $\Lambda$、六轴宏观均衡与软校准体系**：$\Lambda = \sum \eta_{\text{eff}}$ 统一节拍、开放平台阈值（`0.030 / 0.025 / 0.10`）与 `merge`/`merge_undiff` 宏轴让位、`_plan_macro_axis` 六轴分级均衡（纳入 `window` / `evidence_head(delta=0.5)` / `cog_dim`，结合校准保护撤防 `pending_growth_eval`、切除后 `axis_ineffective` 降级与 `locked_axes` 可见性消除防死循环，R45/R48）+ 扩窗 `-14.0` 偏置 800 步平滑解冻（R45）、`forward_cross_event_window` 逐事件 `goal/horizon` 对齐与 `world_up` 唤醒锚（R46）、连续 `0~1` `homing` 软校准与活跃切片边界合页 `P` 去相关（R43/R44）。
4. **阶段性实测进度（遵循 R47 纵向突破判据与能力声明纪律）**：
   - **R1 从零完整曲线（已收官 `e5f6661aa`）**：`58,081` 步 `val=1.3377 / bpb=1.9298 @6.72M`（比 V7 R3 少 `27%` 参数，五通道全闭环）；
   - **CPU 无损吞吐加速（本机 4 线程实测）**：`R2_1.2M` **`+41.0% (1.41×)`**，`R1_6.4M` **`+43.0% (1.43×)`**；CUDA 路径完成代码校验与单测覆盖；
   - **R2 本机 R2–R4 收官 → Colab L4 首轮 `v10` 里程碑（`4.84M` 主线底座）与 `route_a` A/B 诊断（非通用能力终局）**：`1.21M` 紧凑种子在本地完成 R2–R4 收官（`step=231,845`, `3.66M`, `val_v9_clean=1.7935 bpb` / `val_v9_old=1.7198` / `val_v7=2.2099`）。经 R49 交接加固后上 Colab L4（`B=64, L=1024, bf16+tf32`）切入全局去重 `v10` 推至 **`step=260,160`（`4.84M`, `d=192, wb=96, u=[29,42,52,59], serial=4(g3=0.3438), expr=4, ev=3`）**：自然完成 3 轴有效生长（`bus_dim 160→192`、`units 176→182` 全分化毕业、`window 64→96`）且 0 罚分 0 锁轴，`val_v10` 从零样本 `2.1286` 降至 **`1.8244 bpb`**（`seq 128→1024` 单调降至 `1.7482`），`val_v7=2.1769` / `val_v9_old=1.7171` 再创新低，`copy gap_147` 翻倍至 **`+0.6866`** 且 `gap_363/507` 首正（`+0.1379/+0.0927`），`evidence cross_topic=0.7802`、`world_pred v9 mse` 砍半至 `0.0267`；因果消融证实 `bus_head[5]→0` 退化 `+0.1831 CE (+0.2642 bpb)`、`window_tail(64→96)→0` 致 `gap_147` 崩跌 `-0.4914 bpb`、`serial_stage[3]@0.3438` 呈 `+0.0252@0 / +0.0728@1` 更深内点最优，182 单元无饱和（`tanh'=0.802–0.882`、`er_P [19.35,20.62,9.45,21.81]`）。二阶段 `route_a`（`266k`）A/B 证实高占比干净代码可将 `python_code` 再压至 `1.7010`（`-0.4540 bpb`），但固定模板算术与旧底包连刷 2 轮引发 `val_v10` 遗忘（`1.8804`）与 `math_logic` 模板过拟合（`2.0205`），故主线底座保留 `260k` `v10` 版。按 R47 裁决以「纵向破顶 + 因果承重 + 全器官共成长」为核心判据，开放通用对话与多步推理仍未签字。
