# RESULT-CORPUS-V7-RECONSTRUCTION：去 `\n\n` 语料清洗重构与 `train_v7_clean.bin` 打包验收（2026-12-03）

**状态**：已完成（语料重构、`authored_core_zh.jsonl` 自编写、`train_v7_clean.bin` + `val_v7_clean.bin` 打包与全项审计通过；仅执行了纯语料工程，未运行任何 `N38` 本地预训练，未读取任何 `holdout / check / final`）  
**对应主线决策**：[DECISION-LEDGER](DECISION-LEDGER_20261109.md)（`D-20261203-698` 线 2）  
**所属节点**：[PLAN-N43](PLAN-N43_REFLEX_ROBUSTNESS_AND_CONFIRMATION_20261203.md)（`N43.2.01`）

---

## 1. `\n\n` 根因定位与前后对比

此前云端 L4 `best_step10750.pt` 生成频繁出现连续 `\n\n` 与儿童故事套话，核查旧版 [`scripts/training/pack_native_zh_bin.py`](../../scripts/training/pack_native_zh_bin.py) 及原语料得出以下直接原因：

1. 旧版 `pack_native_zh_bin.py` 仅将 `3` 个以上连续换行压缩为 `\n\n`（`re.sub(r"\n{3,}", "\n\n", ...)`），不仅未消除双换行，反而在清洗时显式制造了 `\n\n`；同时未解码文本中遗留的字面转义序列 `\\n` / `\\r\\n`。
2. 原始采样分布存在明显噪点：`train_v4_colab_clean.bin` 首 80 KB 含 **`lf=1201, lf2=588`**；`train_v6_curated.bin` 首 80 KB 含 **`lf=1024, lf2=512`**；`zh/train.jsonl` 与 `simple_zh_texts.jsonl` 200 条抽样中 `has_lf2 = 200/200`、儿童套话占比高达 `187/200` 与 `184/200`；`clean_ultrafineweb/zh_v2/train.jsonl` 前 5000 条中 `novel_cue = 2207/5000`。

**本次修复与前后量化对比**：

| 指标 | 旧版 `v4` / `v6`（抽样实测） | 新版 `train_v7_clean.bin` / `val_v7_clean.bin` |
| :--- | :--- | :--- |
| `\n\n` 双换行 | `v4` 首 80 KB `588`；`v6` 首 80 KB `512` | **`train` 536.87M tokens `lf2_count=0`；`val` 999,811 tokens `lf2_count=0`** |
| 字面 `\\n` 残留 | 未解码 | **抽样 20M tokens `literal_bslash_n_docs=0`；`val` 全量 `0`** |
| 幼儿套话占比 | `zh/train` `187/200 (93.5%)` | **抽样 6,042 docs 中 `86 (1.42%)`** |
| 网文线索占比 | `zh_v2` `2207/5000 (44.14%)` | **抽样 6,042 docs 中 `112 (1.85%)`** |

---

## 2. 语料清洗重构与直接编写明细

### 2.1 高密度中文核心知识自编写包（[`scripts/training/build_authored_core_zh_v7.py`](../../scripts/training/build_authored_core_zh_v7.py)）

- 产出 `data/taiji_corpus_v7/authored_core_zh.jsonl`：共 **`215` 条、`27,224` 字符、`lf2_count=0`**，无儿童故事口吻、无外部模型人设。
- 覆盖范围：中国与世界首都/地理、历史与经典诗词常识、自然科学与物理化学基础（如标准大气压水沸点 `100℃` 等）、计算机系统/编码（UTF-8）/数据库（ACID）基础、日常热电与操作系统安全操作规范、清晰无模板的 Python 算法短片。

### 2.2 本地语料去重与分级清洗重构（[`scripts/training/reconstruct_taiji_corpus_v7.py`](../../scripts/training/reconstruct_taiji_corpus_v7.py)）

- 优先为验证集建立哈希集合（保证零泄漏与训练集 0 重合），严禁读取任何 `holdout / check / final` 路径。
- 产出 `data/taiji_corpus_v7/manifest.json`，共 **`236,689` 条唯一哈希文档**：
  - `zh_knowledge_train.jsonl`：`540.0 MB`（`139,681` 条，覆盖 Tele/CCI3/ChineseWebText/SkyPile/IndustryCorpus/WanJuan/WuDao/MiChao；剔除 `low_score=245,915` 与 `filtered=102,747`）
  - `zh_reasoning_code_train.jsonl`：`161.98 MB`（`93,388` 条 = `75,764` 条净化 `simple_zh` + `17,624` 条去除外部人设后的纯 `agent` Python 代码块）
  - `zh_knowledge_val.jsonl`：`6.0 MB`（`1,562` 条）
  - `zh_reasoning_code_val.jsonl`：`3.0 MB`（`2,058` 条）

### 2.3 二进制打包与全量审计（[`scripts/training/pack_native_zh_bin.py`](../../scripts/training/pack_native_zh_bin.py)）

- 升级支持：字面 `\\n` / `\\r\\n` 还原、`single_newline=True`（所有 `\n+ -> \n`）、外部人设正则拒绝（`_EXTERNAL_PERSONA_PATTERNS`）、`--val-source-spec` 及已切分验证集 `already_val_split=True` 开关（修复此前对预切分 `val.jsonl` 二次 `1/16` 下采样导致验证集过小的问题）。
- 打包结果元信息（`data/colab_l4_bundle/train_v7_clean.bin.meta.json`）：
  - **训练集 `data/colab_l4_bundle/train_v7_clean.bin`**：
    - 规模：**`536,869,758` 个 `uint16` tokens**（`1,073,739,516 B` = **`1,024 MB`**），`161,587` docs
    - 配比：`zh_knowledge_train` `119,828` docs / `468,760,736` tokens（`0.74`）；`zh_reasoning_code_train` `35,401` docs / `66,106,395` tokens（`0.22`）；`authored_core_zh` `6,358` docs / `2,002,627` tokens（`0.04`）
    - 全包计数：`bad_utf8_docs=0`，`lf_count=3,432,741`，**`lf2_count=0`**，`filtered_template_docs=0`
    - 20M-token 头/中/尾抽样审计（`6,042` docs）：`lf2_docs=0`，`literal_bslash_n_docs=0`，`train_sample_vs_val_overlap=0`，`ext_persona=1`，`bad_utf8=2`（20M 切片跨多字节 UTF-8 字符边界截断所致，全包记录 `bad_utf8_docs=0`）
  - **验证集 `data/colab_l4_bundle/val_v7_clean.bin`**：
    - 规模：**`999,811` 个 `uint16` tokens**（`1,999,622 B`），`313` docs（覆盖预训练验证窗口 `131,328` tokens 绰绰有余）
    - 全量审计：`lf_count=5,904`，**`lf2_count=0`**，`lf2_docs=0`，`literal_bslash_n_docs=0`，`bad_utf8=0`，`ext_persona=1`（正文提及模型名称，非人设提示），`train_sample_vs_val_overlap=0`

### 2.4 实包抽样文本摘录（`↵` 表示单 `\n`）

- 训练集样片 `[1510]`：`深圳卫健委指出某花清瘟:不如某桃罐头实用,还损伤肝脏 ↵ 这张图把某中成药(某花清瘟胶囊)与黄桃罐头作比较...`
- 训练集样片 `[3021]`：`如何解释智慧文学--四十天学读经/第三十五天 ↵ 智慧文学是圣经中最常见的一种文学体裁...`
- 验证集样片 `[0]`：`二次量子化1---全同粒子希尔伯特空间 ↵ 这是一个关于二次量子化的笔记，内容主要强调结果即公式的物理含义...`
- 验证集样片 `[312]`：`醋酸钠溶液是混合物，故没有化学式，不过其主要有效成分是CH3COONa...`

---

## 3. 已核对的 Colab L4 续训命令

已核查 [`scripts/training/n38_2_02_pretrain_native_zh.py`](../../scripts/training/n38_2_02_pretrain_native_zh.py) 参数与 `best_step10750.pt` 预设（`preset=native_byte_mid`，`dtype=uint16` 匹配 `--train-bin-path` 与 `--val-bytes-path`）。在 Colab L4 上继续训练可直接执行：

```bash
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --preset native_byte_mid \
  --device cuda \
  --dtype bfloat16 \
  --batch-size 16 \
  --train-bin-path data/colab_l4_bundle/train_v7_clean.bin \
  --val-bytes-path data/colab_l4_bundle/val_v7_clean.bin \
  --init-from data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt \
  --adamw-fused
```

> [!TIP]
> 在 Colab 持久化环境中可按需追加 `--ckpt-dir`、`--drive-sync-dir` 与 `--max-hours`（如 `--max-hours 8.0`），以配合 Google Drive 自动同步断点。
