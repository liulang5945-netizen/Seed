> **更新（2026-12-03）**：本文交付的语料已再做一轮质量审计与修复，最终可用版本为 `data/clean_ultrafineweb/{zh,en}_v2`（25.21 GB，含 train/val 切分），详见 [CORPUS-QUALITY-PASS](CORPUS-QUALITY-PASS_20261202.md)。本节及以下的体积为修复前的 `_dedup` 版本。

> [记录·数据治理] — 2026-12-02。把 Ultra-FineWeb 的中英文精筛层引入本仓：**下载 76.8 GB → 清洗出 25.6 GB → 交叉去重后与已训语料零重叠**。语料从 **14.48 GB（中文 2.21 GB）** 扩到 **40.08 GB（中文 15.01 GB）**，记录数 1,078 万。中文支撑能力从 24M 参数提到 **94–188M**。

# 语料扩充：Ultra-FineWeb 中英文精筛层引入

> 承接 [CORPUS-BUDGET](CORPUS-BUDGET_20261202.md) 的结论（"瓶颈是算力，不是数据；中文只有 2.21 GB"）。本次补齐中文语料，并用自然英文网页替换掉原来的合成式英文 SFT 语料。工具：[download_ultrafineweb.py](../../scripts/training/download_ultrafineweb.py)、[import_ultrafineweb.py](../../scripts/training/import_ultrafineweb.py)、[dedup_against_reference.py](../../scripts/training/dedup_against_reference.py)。本文所有字节数按十进制 GB 计。

## 1. 数据来源

`openbmb/Ultra-FineWeb`（UltraData L2 精筛层，字段 `content / score / source`）：

| split | 全量分片 | 全量规模 | 本次取用 | 下载体积 |
|---|---:|---|---:|---:|
| `zh` | 256 片 × 1.27 GB | 131,006,462 篇 / 324 GB | 前 40 片 | 50.8 GB |
| `en` | 2048 片 × 1.30 GB | 1,159,254,991 篇 / 2.66 TB | 前 20 片 | 26.0 GB |

**网络路径**：直连 huggingface.co 的文件 CDN（`cas-bridge.xethub.hf.co`）在当前网络被掐断（API 通、文件不通），`hf-mirror.com` 也不通；改走 **ModelScope 镜像**（`OpenBMB/Ultra-FineWeb`，文件大小与 HF 逐字节一致）。实测并发吞吐：4 路 1.9 MB/s、8 路 2.1、12 路 6.3、14 路 6.5、16 路 7.4 —— 下载器按 4 MB 分块 + 14 路并发 + 断点续传取数。

**结果：60 个分片（合计 76.8 GB）全部下载并逐片校验 Content-Length，零失败、零 `.part` 残留。**

## 2. 清洗流水线

五道过滤，全部自动化（`import_ultrafineweb.py`）：

1. **上游质量分**：`score >= 0.85`（Ultra-FineWeb 分类器分数）
2. **语言复判**：剔除数字串/URL/代码围栏后再算 CJK 占比——这是原 `_cjk_ratio` 被长数字串骗过、把中文放进 `en` 桶的根因
3. **表层质量**：长度 400–20000 字、U+FFFD、字符重复跑、整行重复、HTML 残留、符号占比
4. **二级内容类型**（因"读起来通顺 ≠ 有知识"而加）：短行占比 > 75% 判为诗歌/歌词/语录；短行 + 数字 > 35% 判为行情表；整句重复 ≥3 次判为复制粘贴块
5. **全局去重**：精确哈希 + 首 160 字符前缀哈希，跨全部分片

| | 中文 | 英文 |
|---|---:|---:|
| 输入记录 | 20,469,243 | 11,320,366 |
| **保留** | **3,592,979（17.6%）** | **3,577,472（31.6%）** |
| 字符数 | 57.59 亿 | 107.03 亿 |
| 内容字节 | **14.85 GB** | **10.75 GB** |
| 主导丢弃原因 | `low_score` 73.4% | `low_score` 60.7% |
| 结构性丢弃 | `too_short` 4.8%、`lang_mismatch` 1.6%、`list_verse` 1.1% | `too_short` 4.2%、跨分片重复 2.8% |

英文的跨分片精确/近似重复占 **2.8%**——印证了官方 README 写的"去重仅在单个 Common Crawl 快照内部进行，没有做全量去重"；本次全局去重把这部分抓掉了。

## 3. 交叉去重（与已训语料）

`dedup_against_reference.py` 用与 `curate_corpus.py` 完全相同的判据（payload JSON 精确哈希 + 前 160 字前缀哈希），对着 `taiji_curated_v1` 的 **3,610,298 条**逐条比对：

| 语料 | 输入 | 命中删除 | 比例 |
|---|---:|---:|---:|
| 中文 | 3,592,979 | 1 | 0.00% |
| 英文 | 3,577,472 | 1 | 0.00% |

**结论：新语料与现有 SFT/对话语料几乎完全无重叠**——它们是 CC 网页，不是 SFT 复述，不存在"复习"风险。

去重机制做过自测：把 3 条 `taiji_curated_v1` 原记录混进 1 条新记录，正确删掉 3 条、保留 1 条。（过程中发现并修掉一个 bug：`--reference` 参数未传入加载函数，一直读默认全量参考集。）

## 4. 扩充后的语料总量

| | 现有 | 新增 | 合计 |
|---|---:|---:|---:|
| 字节 | 14.48 GB | 25.60 GB | **40.08 GB** |
| 记录 | 3,610,298 | 7,170,451 | **10,780,749** |
| 中文内容字节 | 2.21 GB | 12.80 GB | **15.01 GB（37.5%）** |
| 英文/ASCII | 12.27 GB | 12.80 GB | 25.07 GB |

中文内容从 **2.21 GB → 15.01 GB（5.8 倍）**，且新增的这部分是自然网页说明文（新闻/百科/教程/论坛），正好补上原中文语料"剧本 34% + 散文 22%、问答百科仅 14%"的知识密度缺口。

## 5. 支撑的模型规模（按 CORPUS-BUDGET 口径，1 byte = 1 token）

| 目标 | 中文 15.01 GB | 全部 40.08 GB |
|---|---:|---:|
| 80 B/param（计算最优） | **188 M** | 501 M |
| 160 B/param（质量优先） | **94 M** | 250 M |
| 320 B/param（强过训练） | 47 M | 125 M |

对比扩充前（中文 2.21 GB）：质量优先 12–24 M → 现在 **94 M**，提升约 4–8 倍。

## 6. 打包

复用仓库既有 `scripts/training/pack_native_zh_bin.py`（UTF-8 → uint16 memmap `.bin`，与 `n38_*` 训练流一致），不另写打包器：

```bash
python scripts/training/pack_native_zh_bin.py \
  --source-spec "data/clean_ultrafineweb/zh_v2:0.45" \
  --source-spec "data/taiji_curated_v1/zh:0.15" \
  --min-zh-ratio 0.5 \
  --max-train-mb 15000 \
  --out-train data/n39/train_bytes_zh.bin \
  --out-val data/n39/val_bytes_zh.bin
```

英文需单独打包并设 `--min-zh-ratio 0`（默认 0.5 会把英文全部过滤掉）。

## 7. 磁盘清理（2026-12-02）

按"只保留可直接训练的数据"原则清掉过程产物，释放 **96.12 GiB**：

| 已删除 | 体积 | 为何可删 |
|---|---:|---|
| `data/raw/ultrafineweb_zh`、`data/raw/ultrafineweb_en` | 71.42 GiB | 原始 parquet，可用第 1 节的下载命令重建（约 5 小时） |
| `data/clean_ultrafineweb/zh`、`.../en` | 24.70 GiB | 去重前的清洗结果，与最终版只差 1 条记录 |

保留：最终交付为 `data/clean_ultrafineweb/zh_v2`、`en_v2`（含 train/val）。见 [CORPUS-QUALITY-PASS](CORPUS-QUALITY-PASS_20261202.md)。

> **更新（2026-12-03）**：修复前基线 `zh_dedup`/`en_dedup`（24.70 GiB）已在"只留最好版本"收敛中删除，现仅存 `zh_v2`/`en_v2`。原文提到的 `_dedup` 路径已不存在。

**注意**：原始分片已删，若之后要调清洗参数（`score` 阈值、语言复判、二级过滤规则），必须先用 `download_ultrafineweb.py` 重下对应分片再重跑 `import_ultrafineweb.py`。

## 8. 遗留事项

- 中文只取了全量 256 片中的 40 片（15.6%）。要上 250M+ 参数，按同一流水线扩到 100–160 片即可（约 10 小时下载 + 6 小时清洗）。
- 英文取了 2048 片中的 20 片（1%）。`ultrafineweb_en` 的 `score` 中位比中文高，扩量时优先扩英文性价比更高。
- 许可证：Apache-2.0，但上游声明**禁止未经授权原样转载/镜像克隆**；本地训练可用，不要二次分发。


