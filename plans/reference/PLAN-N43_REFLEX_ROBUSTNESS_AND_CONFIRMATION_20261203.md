# `PLAN-N43`：零蒸馏反射自生长、稳健性修复、语料重构与多种子联合确认（2026-12-03）

> 文档状态：[证据/已闭合] — 依据 owner 裁决 [D-20261203-697](DECISION-LEDGER_20261109.md#d-20261203-697-n42101-探索级口径定性相对门槛认可封存续冻与-n43-先修后确认排序)、[D-20261203-698](DECISION-LEDGER_20261109.md#d-20261203-698-彻底废除一切蒸馏含内部-kl以自生长与退役替代双线并行语料重构-train_v7_cleanbin) 与 [D-20261203-699](DECISION-LEDGER_20261109.md) 完成双线全部工作与 `N43.1.90` `3×2=6/6` 多种子确认（`status="confirm_positive"`），**`0` 次读取 `check / final / holdout`、0 本地云端骨干重训**；阶段 C（是否解冻 `check / final`）待 owner 另行签批启动。

---

## 1. 立项背景与原则定调

1. **废除一切蒸馏（外部大模型蒸馏＋内部 `F.kl_div` 自蒸馏）**：
   - **自生长与退役本身就是态极替代蒸馏的原生架构**。此前 `N41.4.01` 为保护旧反射在 `FastReflexHead` 固定参数上使用 `F.kl_div` 自蒸馏，与态极谱系设计理念相悖；自 `N43` 起彻底删除 `taiji/` 下全部 `kl_div` 代码，改由 `FastReflexHead` **出生零扰动（`w_out == 0.0`）中性新增习惯单元 + 局部梯度隔离训练 + 撤销即结构退役回收（`retire / recycle`）** 原生实现。
2. **修复 `N42.1.01` 暴露的两项运行稳健性缺陷**：
   - `group 0` 跨语境残余态漂移与连续同前兆评估（`×12` 次）范数累积退化；
   - 再适应种子敏感及保持门只测干净初始态单条考卷、漏检双靶场闭环滚动态的盲区。
3. **并行重构 `train_v7_clean.bin` 语料分布（`step=10750` 实测反馈）**：
   - 实测 `best_step10750.pt` 已具备合法中文流利度，但生成强烈滑向“小朋友们/小明小丽”儿童故事腔，且训练流充斥 `\n\n` 双空行碎片与低知识密度文本；并行启动 `N43.2.01` 清洗重构本地存量高分百科/推理/代码语料并由当前智能体编写高密度中文核心包。

---

## 2. 双线执行队列总览

| 工作卡 | 名称 | 路线 / 状态 | 硬验收判据摘要 |
|---|---|---|---|
| **`N43.1.01`** | **零蒸馏习惯自生长与 `group 0` 跨语境漂移修复** | 线 1（**已完成**｜[RESULT-N43-1-01_02](RESULT-N43-1-01_02_GROWTH_DRIFT_AND_GATE_20261203.md)） | `taiji/` 下 `kl_div == 0`；习惯单元中性出生（`0.0`）＋撤销结构退役回收；文本残余态（`h0=9.57`）＋14 tick 连续评估后双靶场存活 `1.0` / FP `0.0` / `p95=1.2023 ms`；骨干零改动 |
| **`N43.1.02`** | **保持门闭环化与再适应 5 种子稳健化** | 线 1（**已完成**｜[RESULT-N43-1-01_02](RESULT-N43-1-01_02_GROWTH_DRIFT_AND_GATE_20261203.md)） | 双靶场滚动态闭环门投毒回滚通过（`rolled_back=True`）；零 KL 固定超参 5/5 种子 `post_adapt_basic_acc=1.0` 且闭环门 5/5 全通过；全量回归 `67/67` 通过 |
| **`N43.2.01`** | **本地语料去 `\n\n` 清洗重构与核心包打包 `train_v7_clean.bin`** | 线 2（**已完成**｜[RESULT-CORPUS-V7](RESULT-CORPUS-V7-RECONSTRUCTION_20261203.md)） | 零 `check/final/holdout`；`lf2_count == 0`、自编写核心包 `215` 条；打包 `1,024 MB train_v7_clean.bin`（`536.87M` tokens）＋ disjoint `val_v7_clean.bin`（`999,811` tokens） |
| **`N43.1.90`** | **云端新基底全轴联合确认（即原 `N42.1.90`）** | 线 1（**已完成｜`confirm_positive` 6/6**｜[RESULT-N43-1-90](RESULT-N43-1-90_MULTISEED_JOINT_CONFIRMATION_20261203.md)） | 冻结 `criteria_sha256`（`cebeb782f01e94a06bea1e3cfb2486caa826a68a146dbb3b4002815b544084eb`）＋固定超参；全新确认种子 `[20264304, 20264305, 20264306]` `3/3 × 2` 主体全轴通过、`0` `check/final` |

---

## 3. 各卡实施规范

### 3.1 `N43.1.01`：零蒸馏自生长与 `group 0` 跨语境漂移修复

1. **`FastReflexHead` 结构扩充（B 类加性改动，不修改 `TaijiNativeCognitiveBackbone`）**：
   - 引入感官事件门控上下文投影 `g0_context_gate(local_feat, aux)` 调节 `group 0` 隐状态贡献，防止高范数语言对话残余或连续重复脉冲把基础动作边界推偏移；
   - 增加可生长习惯单元参数 `habit_w_in` / `habit_b_in` / `habit_w_out`（出生时 `habit_w_out == 0.0` 严格中性），配备 `grow_habit_units_neutral_`、`retire_habit_pattern_`、`recycle_retired_habit_units_` 与完整持久化元数据；
   - 在 `ReflexDistiller`（原睡眠反射习惯固化模块）中彻底删除 `F.kl_div` 与教师软目标计算，改为冻结主体分支、仅开放新生 `[old_n:]` 习惯单元、以原生真实经验 CE ＋ 既有基础锚点 CE 及新生单元静音正则进行精确增量生长；来源撤销时直接结构退役并回收对应 `habit_pattern` 单元。
2. **多语境残余态增强**：
   - 在 `train_fast_reflex_head` 与习惯单元生长中混入高范数随机方向残余 `h0`（模拟长对话后及 `>= 12` 连续脉冲平衡态），确保泛化到跨语境与连续多步触发场景。

### 3.2 `N43.1.02`：保持门闭环化与再适应稳健化

1. **闭环双靶场保持门**：
   - 在隔离影子拷贝上运行 `DesktopCupHeatArena2D`（检查 `survival == 1.0`、`fp == 0.0` 及 `trial2.reaction_env_step < trial1.reaction_env_step`），作为习惯生长与跨基底升级的硬闸门；失守立即回滚并记录账本。
2. **再适应稳健化（无 KL）**：
   - 为 `train_fast_reflex_head` 配备余弦退火调度、梯度裁剪及多语境增强；在 `taiji/base_upgrade.py` 中对主种子同时执行静态基础集与闭环靶场门验证（必要时在固定确定性备选偏移中由闭环门自动择优，绝不事后人工挑种子）。

### 3.3 `N43.2.01`：本地语料清洗重构与 `train_v7_clean.bin` 构建

1. **打包器升级（[pack_native_zh_bin.py](../../scripts/training/pack_native_zh_bin.py)）**：
   - 默认把字面转义 `\n` 与所有 `\n{2,}` 规整折叠为单个 `\n`（使 `lf2 == 0`），拦截外部模型身份词，并在 `.meta.json` 中审计 `lf_count` / `lf2_count`。
2. **存量清洗重构（`reconstruct_taiji_corpus_v7.py`）＋ 自编核心知识包（`build_authored_core_zh_v7.py`）**：
   - 从 `clean_ultrafineweb/zh_v2` 筛选高分（优先 `score >= 0.93`）百科/理工/史地/财经文章，从 `taiji_curated_v1_clean/zh`、`shared_core` 与去身份剥离后的纯工具代码流筛选推理与 Python 代码片段；强力过滤“小朋友/小明/小红/老师：”等低龄剧本腔与玄幻言情网文；全局精确去重并严格隔离 `train` 与 `val`；
   - 直接编写高密度中文核心知识包（中国与世界地理/首都、历史文史、理化生基础事实与定律、计算机/AI/UTF-8/崩溃恢复原理、日常因果安全常识、Python 实用函数与算法）混入训练流；打包输出 `data/colab_l4_bundle/train_v7_clean.bin`（`1,024 MB`）与 `val_v7_clean.bin`（`2 MB`）。

### 3.4 `N43.1.90`：多种子联合确认（待 owner 另行签批启动）

- 执行前冻结 `criteria_sha256` 与固定超参；独立确认种子 `3/3 × >= 2` 主体全轴通过，用完即作废，仍 `0` 读取 `check / final`。

---

## 4. 后续与停止条件

- **阶段 C–F**：`check / final` 封存评审（C）、云端 `N38` 续训接入 `N37`（D）、真实运行数据替代合成评测（E）、具身安全合同（F）均需 owner 单独授权后启动。
- **停止条件**：单卡最多 2 次架构修订；若未过硬门禁则立即停下上报，绝不放宽门槛或挑选种子。
