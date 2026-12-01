> **空间清理（D-20261201-696）**：`data/ultradata`（56.74 GB）原始语料已删除（开源来源可再获取）；`data/clean_utf8` 中间镜像、策展分片亦已清理。当前策展产物 `data/taiji_curated_v1/` 与 `train_v6_curated.bin` 为最终交付，不依赖原始语料。

# Taiji 训练语料策展报告（`taiji-curated-v1`）

> [记录·数据治理] — 2026-12-01（D-20261201-692）。基于 [清洗镜像](CORPUS-CLEANING_20261201.md)（`data/clean_utf8/`，58.6 GB）做结构化审计、记录修复、去重与确定性划分，产出 **2,003,587 条**可训练记录与干净打包 bin。原始语料与清洗镜像均保留。

## 1. 审计（修正后的真实数据）

| 来源组 | 行数（抽样） | JSON 失败 | 非法 UTF-8 | U+FFFD | 重复率 | 空内容率 | HTML | 连续重复 |
|---|---|---|---|---|---|---|---|---|
| `SFT-2605`（150 文件） | 922,880 | 0 | 0 | 0 | 2.1% | 0 | 140 | 337 |
| `SFT-Agent-2609`（50 文件） | 293,239 | 0 | 0 | 0 | **43.4%** | **24.8%** | **25,894** | **231,597** |
| `RL-2609`（8 文件） | 45,142 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `simple_zh` / `p3b` / `derived` | 30,132 | 0 | 0 | 0 | ≤10% | 0 | 0 | 0 |

结论：清洗后语料**无 JSON/编码/替换符问题**；真正需要整理的是 **SFT-Agent-2609 的大量重复消息（43%）、空内容（25%）与 HTML 模板**，以及 SFT-2605 的多语言混合。

## 2. 策展规则（`scripts/training/curate_corpus.py`）

1. **记录修复**：截断 JSON 用 `raw_decode` 恢复最长合法前缀（标记 `repaired_truncated`）；无法恢复的丢弃并计数。
2. **Schema 归一**：`messages` 角色映射（human/gpt/bot/model → user/assistant/system）；`content` 多段合并为文本；空消息丢弃；相邻完全重复消息合并；无有效 assistant 回复的会话丢弃；`prompt/response`、`question/answer` 自动转 chat；`text/content/document` 归一为 `text`。
3. **质量门**：prose ≥24 字符、assistant 回复 ≥8 字符；丢弃仍含 U+FFFD/控制字符、连续同字符 ≥60、HTML 标签 >3 的记录。
4. **语言分桶**：CJK 占比 ≥0.5 → `zh`；≤0.05 → `en`；其余 → `mixed`（分开存放，不混入中文训练）。
5. **去重**：全局精确哈希（payload 的 blake2b-64）＋ 前缀近重复（规范化前 160 字符哈希）。
6. **划分**：`hash % 1000 < 980 → train`，否则 `val`（确定性、可复现）。
7. **补齐字段**：每条记录补 `id`（内容哈希）、`source`、`lang`、`kind`（prose/chat）。

## 3. 结果

| 桶 | 输入 | train | val | 保留 | 主要丢弃原因 |
|---|---|---|---|---|---|
| **zh** | 1,555,231 | **1,195,927** | **24,596** | 1,220,523 | 精确重复 304,788、近重复 29,920、解析/空记录等 |
| **en** | 1,434,285 | 614,301 | 12,422 | 626,723 | **近重复 807,499**（Agent 语料模板重复）、精确 63 |
| **mixed** | 166,853 | 153,213 | 3,128 | 156,341 | 近重复 8,631、精确 1,881 |
| **合计** | 3,156,369 | 1,963,441 | 40,146 | **2,003,587** | 去重合计 1,152,782 |

- zh：prose 858,694 / chat 337,233（train）；干净中文为主，p50 518 字、p90 1,021 字；
- en：chat 598,920 / prose 15,381（train）；
- **完整性验证**：所有 split 的 `id` 全局唯一、无空记录、无 U+FFFD；行数守恒。

## 4. 产物

| 产物 | 说明 |
|---|---|
| `data/taiji_curated_v1/zh/{train,val}.jsonl` | 平铺格式（`text` 或 `messages`＋`id/source/lang/kind`），2,152 MB / 44 MB |
| `data/taiji_curated_v1/en/…`、`mixed/…` | 英文 / 混合桶（1,363 MB / 231 MB） |
| `data/colab_l4_bundle/train_v6_curated.bin` | **1,024 MB、536,869,513 tokens、372,505 docs、`bad_utf8_docs=0`**（模板过滤 219,336） |
| `data/colab_l4_bundle/val_v6_curated.bin` | 418,352 tokens（取自 zh/val） |
| `reports/corpus_audit_20261201.json` | 逐文件审计 |
| `reports/taiji_curate_{shard,flat}_20261201.json`、`reports/taiji_curate_manifest_20261201.json` | 策展账本 |

另修复 `pack_native_zh_bin.py` 的一个工程 bug：原「连续 2048 条被模板过滤即放弃整个来源」会导致策展语料提前截断（首次只打出 49.5 M tokens），已改为 50,000 并重新打包得到完整 512 MB。

## 5. 使用

```bash
# 直接用打包好的干净 bin（推荐，Taiji 原生字节骨干）
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --train-bin-path data/colab_l4_bundle/train_v6_curated.bin \
  --val-bytes-path data/colab_l4_bundle/val_v6_curated.bin --resume

# 或让 packer 从策展 JSONL 重新打包
python scripts/training/pack_native_zh_bin.py \
  --source-spec data/taiji_curated_v1/zh/train.jsonl:1.0 \
  --min-zh-ratio 0.55 --clean-pretrain --max-train-mb 512 \
  --out-train data/colab_l4_bundle/train_v6_curated.bin
```

## 6. 注意

1. 原始语料与 `data/clean_utf8/` 均未删除，可回滚；策展数据 `data/taiji_curated_v1/` 与 bin 在 `data/` 下（gitignored，不入库）。
2. `en`/`mixed` 桶保留但未进训练包；Taiji 当前目标为中文底座。
3. 策展是"保守修复"：只修可确定的 JSON 截断/角色/空记录；无法还原的内容直接丢弃并计数，不臆造。
