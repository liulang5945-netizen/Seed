> [记录·数据治理] — 2026-12-02/03。对扩充后的语料做了一次逐类审计与修复：**编码乱码、HTML 实体、装饰符号、公众号导流、联系方式、尾部导航、重复行**七类缺陷全部处理；保留正文**逐字未改**，正文字符保留率中文 98.16%、英文 99.9%。修复前后缺陷计数见正文对照表。

# 语料质量审计与修复（`*_v2`）

> 承接 [CORPUS-EXPANSION](CORPUS-EXPANSION_20261202.md)。审计工具 [audit_corpus_quality.py](../../scripts/training/audit_corpus_quality.py)、修复工具 [repair_corpus_text.py](../../scripts/training/repair_corpus_text.py)、安全验证 [verify_repair_safety.py](../../scripts/training/verify_repair_safety.py)。

## 1. 方法：审计判据先自我证伪

第一版审计判据有三处不可信，抽样核对后推翻：

| 缺陷类 | v1 判据 | 问题（实测样本） | v2 修正 |
|---|---|---|---|
| `mojibake_gbk` | 字符集合匹配 | **误报**：部编语文、数学卷子等正常中文全被命中 | 只认强特征序列（`鐨勪`/`銆傝`/`锟斤拷`），阈值 ≥2 |
| `truncated_tail` | 结尾无标点即算 | **误报**：把"尾部导航块"当截断（41%→11%） | 拆成 `trailing_nav` / `true_truncation` |
| `punct_only_line` | 符号行 | 基本准确 | 保留，并补"无文字字符行"判据 |

审计样本全部带命中上下文，落盘于 [corpus_audit_v2_samples.md](../../reports/corpus_audit_v2_samples.md)，可逐条复核。

## 2. 缺陷分布：修复前后（同一抽样口径）

### 中文

| 缺陷 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| `wechat_funnel` | 20.95% | 5.91% | ↓72% |
| `punct_only_line` | 14.02% | 0.01% | ↓100% |
| `true_truncation` | 11.36% | 11.14% | ↓2% |
| `contact_info` | 9.81% | 3.04% | ↓69% |
| `promo_line` | 2.92% | 2.87% | ↓2% |
| `noise_ratio` | 1.83% | 1.17% | ↓36% |
| `trailing_nav` | 1.83% | 0.24% | ↓87% |
| `md_residue` | 1.70% | 0.23% | ↓86% |
| `link_line` | 1.63% | 0% | 归零 |
| `tab_or_double_ws` | 1.59% | 0% | 归零 |
| `trailing_junk` | 1.16% | 0.93% | ↓20% |
| `dup_line_ratio` | 1.14% | 0.75% | ↓34% |
| `long_run` | 0.72% | 0% | 归零 |
| `html_entity` | 0.30% | 0.01% | ↓97% |
| `mojibake_pua` | 0.27% | 0% | 归零 |
| `html_tag` | 0.11% | 0.02% | ↓82% |
| `mojibake_gbk` | 0.07% | 0% | 归零 |
| `zw_chars` / `ctrl_chars` | 0.06% | 0% | 归零 |

### 英文

| 缺陷 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| `true_truncation` | 19.87% | 19.66% | ↓1% |
| `wechat_funnel` | 5.55% | 3.88% | ↓30% |
| `contact_info` | 1.63% | 0.90% | ↓45% |
| `noise_ratio` | 0.62% | 0.49% | ↓21% |
| `trailing_junk` | 0.64% | 0.63% | ↓2% |
| `md_residue` | 0.41% | 0.10% | ↓76% |
| `mojibake_latin1` | 0.20% | 0% | 归零 |
| `punct_only_line` | 0.12% | 0.03% | ↓75% |
| `html_tag` | 0.12% | 0.01% | ↓92% |
| `long_run` / `tab_or_double_ws` | 0.13% | 0% | 归零 |

## 3. 修复了什么

| 类别 | 动作 | 依据 |
|---|---|---|
| HTML 实体 | `html.unescape`（`&quot;` `&#8217;` `&nbsp;`） | 实测样本确认未解转义 |
| 不可见字符 | 删除 PUA（U+E000-F8FF）、零宽、软连字符、控制符 | 无显示意义 |
| 残留标签 | 删短标签形 `<div …>`、`</span>` | 不影响 `a<b` 这类正文 |
| Markdown | 去 `**bold**`、行首 `#` 标题标记 | 保留正文文字 |
| 装饰符号行 | 整行删除 | **无 `\w` 且无汉字的行不含词汇信息**，删除零风险（中文删 492,371 行，英文 1,289 行） |
| 导流/联系/推广行 | 整行删除（≤60 字命中关键词，或 ≤160 字命中 ≥2 个） | 逐类抽样确认 |
| 边缘导流 | 只切行首短语（`点击上方关注我们CKD患者…`）与行尾括号（`…(文末开奖)`） | 正文不动 |
| 重复行 | 相邻重复去重 | |
| 空白 | tab→空格、3+ 连续空格压缩、3+ 连续换行压缩 | |

**乱码处理**：
- **latin-1 双重编码可逆**，成功修复 **841 条**（英文侧，`mÃ¥`→`må`）。
- **GBK 双重编码不可修**：gbk/gb18030/cp936 三种回退全部失败。取证见 [mojibake_probe2_20261202.txt](../../reports/mojibake_probe2_20261202.txt)——上游已用 `?` 顶替字节，字节流断裂，UTF-8 解码必然失败。共丢弃中文 2,681 条（0.07%）。

## 4. 安全保证：两道可证伪的约束

**约束一 · 保留行必须是原文的连续子串**（只允许裁边缘，不允许改写）。实测：

| | 逐字相同 | 边缘裁剪 | **正文损坏** |
|---|---:|---:|---:|
| 中文 | 685,955 行 | 183 行 | **0** |
| 英文 | 324,077 行 | 8 行 | **0** |

**约束二 · 每一行丢弃都必须能归类**（家具行 / 重复行 / 尾部裁剪）：

| | 家具行 | 重复行 | 尾部 | **无法解释** |
|---|---:|---:|---:|---:|
| 中文 | 34,961 | 558 | 0 | **0** |
| 英文 | 1,160 | 58 | 0 | **0** |

正文字符保留率：**中文 98.16%、英文 99.9%**。丢弃的 1.84% 全部是导航/导流/重复。
安全报告：[corpus_repair_safety_zh_20261202.json](../../reports/corpus_repair_safety_zh_20261202.json)、[corpus_repair_safety_en_20261202.json](../../reports/corpus_repair_safety_en_20261202.json)。

## 5. 一次真实的返工（保留记录）

第一版修复器采用"行内抠短语"，产出中文 98.92%/英文 99.71% 保留率，但抽样对比发现**把正文啃坏了**：

| 原文 | 第一版输出 | 原因 |
|---|---|---|
| `can be easily downloaded` | `can be easily ed` | `download` 被当作子串从单词中间删除 |
| `记作（），那么5根…` | `记作，那么5根…` | 空括号被当成噪声删除 |
| `free download if you want` | `free if you want` | 正文通用词被删 |

**该批输出（24.86 GB）全部作废**，改为"只动边缘、不碰正文"策略后重跑。取证：[en_inline_strip_probe_20261202.md](../../reports/en_inline_strip_probe_20261202.md)、[zh_inline_strip_probe_20261202.md](../../reports/zh_inline_strip_probe_20261202.md)、回归断言 [repair_edge_policy_check_20261202.md](../../reports/repair_edge_policy_check_20261202.md)。

## 6. 最终规模

| | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| 中文记录 | 3,592,978 | **3,563,222** | -0.83% |
| 中文字节 | 14.85 GB | **14.52 GB** | -2.2% |
| 英文记录 | 3,577,471 | **3,567,311** | -0.28% |
| 英文字节 | 10.75 GB | **10.69 GB** | -0.6% |
| 合计 | 7,170,449 / 25.60 GB | **7,130,533 / 25.21 GB** | -0.56% / -1.5% |

精确重复：中文 0、英文 0（修复后复查）。train/val 已按 `digest % 1000 >= 980 → val` 切分（补齐了原语料缺失的验证集）。

## 7. 已知残留（未修，且说明原因）

| 残留 | 比例 | 为什么不修 |
|---|---:|---|
| `true_truncation` | 中 11.14% / 英 19.66% | 绝大多数是"结尾无句末标点"（末尾是 URL、标题、列表），**不是内容缺失**；真截断无法补全 |
| `wechat_funnel` | 中 5.91% / 英 3.88% | 关键词出现在长正文句内（如正文讨论"公众号运营"），整行删会伤正文；只切边缘已尽力 |
| `promo_line` | 中 2.87% | 正文里的"淘宝/京东"等正常提及 |
| `contact_info` | 中 3.04% | 正文含邮箱/电话的长文（如论文通讯作者），行级删除有风险 |

## 8. 版本收敛与回滚现状

2026-12-03 按 owner 指示「只留最好版本」，已删除全部冗余版本，释放 **39.34 GiB**：

| 已删除 | 体积 | 原因 |
|---|---:|---|
| `data/clean_ultrafineweb/zh_dedup` | 14.33 GiB | 修复前基线，被 `zh_v2` 取代 |
| `data/clean_ultrafineweb/en_dedup` | 10.37 GiB | 修复前基线，被 `en_v2` 取代 |
| `data/taiji_curated_v1` | 14.65 GiB | 旧版未清理，被 `taiji_curated_v1_clean` 取代 |

现存唯一版本：

| 目录 | 内容 | 验证 |
|---|---|---|
| `data/clean_ultrafineweb/zh_v2` | 3,563,222 条 / 14.52 GB | 安全约束 PASS，精确重复 0 |
| `data/clean_ultrafineweb/en_v2` | 3,567,311 条 / 10.69 GB | 安全约束 PASS，精确重复 0 |
| `data/taiji_curated_v1_clean` | 3,610,298 条 | 只删不增 PASS，不变量违规 0 |

**回滚不再可行**：基线已删，且原始 parquet 也已删除。若需重建，路径为 `download_ultrafineweb.py`（约 5 小时）→ `import_ultrafineweb.py`（约 2 小时）→ `dedup_against_reference.py`（约 25 分钟）→ `repair_corpus_text.py`（约 1 小时）。因此 `repair_corpus_text.py`、`verify_repair_safety.py`、`clean_legacy_corpus.py` 的默认输入路径现已不存在，它们是本次流水线的历史记录，重跑需先重建输入。

## 9. 追加：旧版语料（`taiji_curated_v1`）的安全清理

2026-12-01 的旧策展（`curate_corpus.py` / `curate_agent_corpus.py`）**没有**"句中删词"的缺陷，但体检发现三类残留，已用只删不增的方式清理到 `data/taiji_curated_v1_clean/`（原目录保留）：

| 项目 | 实测 | 处理 |
|---|---:|---|
| agent 记录含字段截断标记 | **95.09%**（平均 3.16 个/条） | **无法修复**（源文件已删），仅记录该风险：模型可能学到"…［已截断］"模式 |
| `<` > 8 触发全量标签删除（旧脚本行为） | 5.32% 的 agent 记录 | **无法恢复**被删内容；仅证据留档 |
| 遗留 HTML 实体 | 32,135 条 / 774,605 字符 | `html.unescape` 解码 |
| 遗留 HTML 标签 | 45,955 条 / 5,860,231 字符 | 按固定元素名白名单删除（不动 `<frame at 0x…>`、`Map<String>`） |
| PUA / 零宽 / 控制符 | 2,114 条 / 6,749 字符 | 删除 |

约束：**输出必须是 `html.unescape(input)` 的子序列**（不新增、不改序、不替换）。首轮实现用 `\t\t → " "` 做了空白归一，被该不变量抓出 297,182 条违规并移除该步骤。终轮 **违规 0，PASS**。

清理后复测：中文残留实体/标签/PUA 全部为 0；英文残留标签 0.006%；agent 残留标签 1.68%→**0.31%**、实体 0.41%→**0.04%**。剩余部分是不在白名单内的罕见标签，属保守策略的代价。

报告：[legacy_clean_20261203.json](../../reports/legacy_clean_20261203.json)、[legacy_clean_verify.txt](../../reports/legacy_clean_verify.txt)。工具：[clean_legacy_corpus.py](../../scripts/training/clean_legacy_corpus.py)。
