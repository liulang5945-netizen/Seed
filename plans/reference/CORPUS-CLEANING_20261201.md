> **空间清理（D-20261201-696）**：`data/ultradata` 原始开源语料（56.74 GB）已按 owner 指示删除（来源可再获取，且策展产物已落盘）；保留 `data/simple_zh`（1.79 GB）与 `p3b`（0.62 GB）作小体量兜底。若需重跑清洗/策展，先从来源重新下载 `ultradata` 再执行脚本。

# 训练语料清洗与乱码转化报告（`taiji-mojibake-clean-v1`）

> [记录·数据治理] — 2026-12-01（D-20261201-691）。对 `data/ultradata`（56.7 GB）＋`data/simple_zh`（1.8 GB）＋`p3b` 三个训练语料来源做全量清洗，产出**独立镜像** `data/clean_utf8/`（原语料未改动）与可直接训练的打包 bin。工具：`taiji/mojibake_clean.py`、`scripts/data/{scan_mojibake,byte_scan_mojibake,clean_mojibake_corpus}.py`（8/8 单测通过）。

## 1. 结论先行

| 问题 | 实测结论 |
|---|---|
| 中文语料是否存在经典“UTF-8→GBK”乱码（如 `鏉ヨ`、`涓€`、`鐨`） | **不存在**：全量字节扫描中这些序列计数为 **0**；`gb18030_lines = 0`，所有文件均为合法 UTF-8 |
| 训练日志/状态里的“乱码” | 是**终端/控制台显示问题**（UTF-8 文件被按 GBK 解码显示），不是语料问题。已核实 `data/n38_native_zh_v4*/native_backbone_status.json` 中 `sample_generation` 的真实字符串是正常中文（如“在这个过程中起着自身的自然界略。”），模型生成的字节是合法 UTF-8 |
| 真实存在的污染 | ① **Latin-1/CP1252 mojibake 297 处**（`cafÃ©`→`café`、`Governmentâ€™s`→`Government’s`），集中在 `SFT-Agent-2609` 与 `RL-2609`；② **U+FFFD 替换符 10,372,323 个**（99.9% 在 `SFT-Agent-2609/General_Agent`，多为媒体/二进制内容的占位符） |
| 处理 | 已全部转化/清除，产出干净镜像 215 文件、58.6 GB；另打包 `train_v5_clean.bin`（1,024 MB、536.9 M tokens、385,171 docs、`bad_utf8_docs=0`） |

## 2. 诊断过程

1. **JSONL 抽样扫描**（`scripts/training/corpus_scan_mojibake.py`，226 个 >0.5 MB 文件、3 段 ×400 KB）：初版标记集把法语重音字母（`Ã©` 等单字符）误判为乱码，已修正为“多字符 mojibake 序列 + 派生的中文 mojibake 片段”检测。
2. **全量字节扫描**（`scripts/training/corpus_byte_scan_mojibake.py`，215 个文本文件 + 2 个 packed bin）：`鏉ヨ/鏉ュ線/涓€/鐨/鎴/銆/鈥/鍙/鐢/閿/锟斤拷` 全部 **0**；命中的 `浜`（横浜/浜松）、`锛`（“木工锛子”）等是**合法字符**（日文、中文工具名），不是乱码。
3. **状态文件复核**：用 Python 直接读取 JSON 并以 `ensure_ascii=True` 校验，`sample_generation` 的真实文本均为正常中文；此前在 PowerShell 中看到的“鏉ヨ…”是控制台按 GBK 解码 UTF-8 的显示假象。
4. **逐行统计**：训练来源中 U+FFFD 稀疏（`simple_zh` 33、`shared_core` 13、`dialogue_extended_clean` 1、`derived` 1）；U+FFFD 主要来自 Agent 语料。

## 3. 清洗工具

| 文件 | 作用 |
|---|---|
| [`taiji/mojibake_clean.py`](../../taiji/mojibake_clean.py) | 检测（标记/假名/Latin mojibake 正则/CJK 稀有度）＋保守修复（GB18030/GBK/Big5/CP1252/Latin-1 → UTF-8，最多 2 轮；质量不提升则不修改）＋控制字符/零宽/替换符规范化 |
| [`scripts/training/corpus_scan_mojibake.py`](../../scripts/training/corpus_scan_mojibake.py) | JSONL 抽样诊断，输出 `reports/mojibake_scan_20261201.json` |
| [`scripts/training/corpus_byte_scan_mojibake.py`](../../scripts/training/corpus_byte_scan_mojibake.py) | 全量字节级扫描（含 packed bin），输出 `reports/mojibake_byte_scan_20261201.json` |
| [`scripts/training/corpus_clean_mojibake.py`](../../scripts/training/corpus_clean_mojibake.py) | 可恢复的镜像转换器：逐行解码（UTF-8，失败回退 GB18030）→ JSON 字符串叶子修复 → 规范化 → 镜像写出；断点续跑，manifest 记账 |
| [`tests/test_mojibake_clean_20261201.py`](../../tests/test_mojibake_clean_20261201.py) | 8/8 通过（GBK/Latin-1/CP1252 修复、干净文本不动、替换符标记、控制字符、嵌套 JSON、统计） |

## 4. 清洗结果（`reports/corpus_clean_manifest_20261201.json`）

- 范围：`data/ultradata`（全部子集）＋`data/simple_zh`＋`data/p3b_*.jsonl`，共 **215 个文件、3,291,092 行、172,389,400 个字符串**；
- 检测到污染字符串 **14,323** 个，**成功修复 297** 个（其余 14,026 为误报或不可逆替换符：保守策略不强行改写）；
- 移除 **U+FFFD 10,372,323 个**；`gb18030_lines = 0`、`replace_lines = 0`（无原始 GBK 文件）；
- **0 个文件出错**；原始语料零改动；
- 干净镜像：`data/clean_utf8/`（215 文件、**58.6 GB**），行数与原文件一致，抽样 JSON 全部可解析，抽样中 U+FFFD/Latin mojibake 均为 **0**。

## 5. 训练侧产物

用清洗后来源重新打包（`pack_native_zh_bin.py`，`min_zh_ratio=0.55`、`--clean-pretrain`）：

| 产物 | 数值 |
|---|---|
| `data/colab_l4_bundle/train_v5_clean.bin` | **1,024 MB**（1,073,739,720 bytes），**536,869,860** tokens，**385,171** docs，`bad_utf8_docs=0`，过滤模板文档 519,393 |
| `data/colab_l4_bundle/val_v5_clean.bin` | 999,985 tokens |

训练可直接用：
`python scripts/training/n38_2_02_pretrain_native_zh.py --preset native_byte_mid --train-bin-path data/colab_l4_bundle/train_v5_clean.bin --val-bytes-path data/colab_l4_bundle/val_v5_clean.bin --resume`（其余超参与 v4 相同即可）。

> **空间清理（D-20261201-695）**：`data/clean_utf8/` 镜像（约 58.6 GB）已按 owner 指示删除以释放磁盘；原始语料 `data/ultradata`、`data/simple_zh`、`p3b` 均保留，运行 `python scripts/training/corpus_clean_mojibake.py --roots data/ultradata data/simple_zh` 可随时重建同一镜像；策展产物 `data/taiji_curated_v1/` 与 `train_v6_curated.bin` 不受影响。

## 6. 注意事项

1. **旧语料保留**：`data/ultradata`、`data/simple_zh`、`p3b` 原样未动，可随时回滚；训练要使用干净数据时请显式指向 `data/clean_utf8/...` 或上面的 v5 bin。
2. **“乱码”再出现时先查显示链路**：PowerShell 5.1 / 部分编辑器默认按 ANSI（GBK）显示 UTF-8 文件，会产生与中文 mojibake 一模一样的假象；建议 `Get-Content -Encoding UTF8` 或 Python 读文件确认。
3. 未被修复的 14,026 条：绝大多数是古文/日文生僻字触发的保守跳过；如需要可对特定文件放宽阈值重跑。
4. 本轮未纳入 `data/conversation`、`data/course`、`data/rag_data` 等非 N38 训练来源；如需同样处理，把根目录加进 `clean_mojibake_corpus.py --roots` 即可（脚本支持断点续跑）。
