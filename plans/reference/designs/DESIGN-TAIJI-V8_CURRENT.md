# 态极 V8（`TaijiEventGraphV8`）设计主档索引页

> **状态**：**活跃研发主线（`v1.9`，2026-12-14）**  
> **单一权威主设计规范**：👉 **[DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md)**（R1–R44 全修订保留；本页仅作 `plans/reference/designs/` 目录下的导航与版本速览，**正文不复制、不双写**，以免产生规范漂移）。

---

## 一、快速索引

| 项目 | 位置 |
|---|---|
| **V8 完整设计定稿（v1.9）** | [DESIGN-TAIJI-V8_20261212.md](../DESIGN-TAIJI-V8_20261212.md) |
| **自含源码包** | [taiji/v8/\_\_init\_\_.py](../../../taiji/v8/__init__.py)（含 `analytic_seed` / `event_core` / `elastic` / `expr_plane` / `homeostasis` / `growth_controller` / `model` / `config` / `cognitive_ports`） |
| **Stage-1 训练与基准脚本** | [train_v8_stage1.py](../../../scripts/training/train_v8_stage1.py)、[bench_v8_throughput.py](../../../scripts/training/bench_v8_throughput.py)、[bench_v8_analytic_seed_zh.py](../../../scripts/training/bench_v8_analytic_seed_zh.py) |
| **V8 全套回归测试（8 文件 72 项）** | `tests/test_v8_*.py` |
| **阶段演进总账** | [CONSOLIDATION_20261211.md §9](../CONSOLIDATION_20261211.md) |
| **冻结对照组（V7）** | [DESIGN-TAIJI-V7_ARCHIVE.md](DESIGN-TAIJI-V7_ARCHIVE.md) |

## 二、当前版本（v1.9）相对 V7 的核心跃迁摘要

1. **核心数学与微观生长范式切换**：砍除 V7 零初始化/`r_scale`/`R` 侧分裂与刚性锁轴补丁链；唯一微生长采用 **Theorem-1 P 侧信用反对称分裂**（`grow_units_split_p_`，R 侧精确克隆 + `P/W_out` 对半 + `±αd_p` 正交破缺 + 广义 Rayleigh 商抗拥挤 `d_p` + `(½m, ¼v)` 输入动量继承 + 3× 助推），配合 **`M34` 孪生专用无损回并**与 `merge_dval` 三态宽进共训结算。
2. **语料直构紧凑小参数闭式种子（Stage-A）**：[analytic_seed.py](../../../taiji/v8/analytic_seed.py) 按去噪多滞后 Hellinger 与多尺度 patch Hankel CCA 谱零预设推导小拓扑（`v9` 中文上为 `1.21M`），纯前向闭式构造高 `tanh'`、正交低冗余初态。
3. **优化作用量时钟 $\Lambda$ 与 R2 统一协议**：$\Lambda = \sum \eta_{\text{eff}}$ 统一节拍、开放平台阈值（`0.030 / 0.025 / 0.10`）与 `merge`/`merge_undiff` 宏轴让位、一阶死单元指数退避修剪、真实容量上限门控，以及连续 `0~1` 软归位/比例软回弹稳态门（`homing`）与活跃切片边界合页 `P` 去相关正则。
4. **阶段性实测进度（严格遵守能力声明纪律）**：
   - **R1 从零完整曲线（已收官 `e5f6661aa`）**：`58,081` 步 `val=1.3377 / bpb=1.9298 @6.72M`（比 V7 R3 少 `27%` 参数，五通道全闭环）；
   - **CPU 无损吞吐加速（本机 4 线程实测）**：`R2_1.2M` **`+41.0% (1.41×)`**，`R1_6.4M` **`+43.0% (1.43×)`**；CUDA 路径已完成代码校验与单测覆盖；
   - **R2 本机曲线（进行中，非终局）**：`1.21M` 紧凑小种子接训放开阈值后实现 **4 轴 11 次自然生长**（`1.21M → 2.30M`，`1.5745/2.2715 → 1.4133/2.0390`，因果消融证实非表面堆参），热重启续训已合入 `0~1` 软归位、`P` 去相关与抗拥挤 `d_p`；完整阶段 B 仍需补齐同参数量预分配对照臂，开放通用对话/推理能力尚未签字。
