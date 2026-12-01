> **空间清理（D-20261201-696）**：`data/ultradata`（含 `SFT-Agent-2609` 源文件，56.74 GB）已删除；Agent 策展产物 `data/taiji_curated_v1/agent/` 已落盘，不依赖原始文件。

# Agent / 工具调用语料策展报告（`taiji-agent-curated-v1`）

> [记录·数据治理] — 2026-12-01（D-20261201-694）。针对“文本预训练之后必需的 Agent/工具调用数据”，把 `SFT-Agent-2609`（General / Code / Tool_Use / Search 四域，50 文件）的完整对话结构清洗、渲染、去重，产出 **1,606,711 条**结构化代理轨迹（10.66 B 字符 / 11.9 GB，gzip 2.4 GB），保留 **792.6 万次工具调用**，**零截断**。

## 1. 为什么需要单独策展

普通文本策展（[CORPUS-CURATION](CORPUS-CURATION_20261201.md)）只抽取 `messages[].content` 字符串，会丢掉：
- `assistant.tool_calls`（工具名 + JSON 参数）与 `function_call`；
- `role=tool` 的工具返回结果；
- system 提示中的工具使用规范。

这些正是 Agent 任务（规划、调用、观察结果、继续推理）的核心结构，因此单独保留为可读文本轨迹，供文本预训练后的 SFT/继续预训练阶段使用。

## 2. 渲染格式（每段轨迹一个 `text`）

```
【系统】<system prompt>
【用户】<user 问句>
【助手】<assistant 文本（若有）>
【工具调用】shell({"command": "rg -n TODO src/"})
【工具结果】<工具输出>
【助手】<继续推理>
...
【续·承接上文】<超过 8000 字符时在消息边界切出的后续片段>
```

字段：`uuid`、`part`（分块序号）、`domain`、`source`、`kind="agent"`、`text`、`n_tool_calls`、`tools`、`lang`。

## 3. 清洗与修复规则（`scripts/training/curate_agent_corpus.py`）

| 规则 | 说明 |
|---|---|
| JSON 修复 | 解析失败的记录丢弃并计数（本次 0 条失败） |
| 角色归一 | 保留 system/user/assistant/tool/function；空消息（无文本且无工具调用）丢弃 |
| 工具调用 | 提取 `tool_calls[].function.name/arguments` 与旧式 `function_call`，序列化为可读 JSON |
| 工具结果 | 保留 `role=tool` 的返回内容，base64 图片/二进制替换为 `[base64]`，HTML 标签清洗 |
| 长度上限 | system 1,200 / user 3,000 / assistant 4,000 / 工具参数 800 / 工具结果 1,500 字符（超出标记） |
| 分块 | 按**消息边界**切成 ≤8,000 字符片段，续块加 `【续·承接上文】` 标记——**不截断内容** |
| 去重 | 精确哈希（blake2b-64）全局去重 |
| 划分 | `hash % 1000 < 980 → train`，否则 val |

## 4. 结果统计

| 指标 | 数值 |
|---|---:|
| 输入会话 | 483,661 段（50 文件，四域） |
| 渲染后片段 | 2,188,832 |
| 去重丢弃 | 582,121（重复片段） |
| **保留记录** | **1,606,711**（train 1,574,342 / val 32,369） |
| 字符数 | **10,658,750,411**（约 106.6 亿） |
| 保留工具调用 | **7,925,591** 次 |
| 平均片段长度 | 6,633 字符 |
| 磁盘 | `train.jsonl` 11.67 GB / `val.jsonl` 0.24 GB；gzip 2.36 GB / 0.06 GB |

**分域（去重前片段）**：General_Agent 1,335,092；Code_Agent 648,201；Tool_Use 136,003；Search_Agent 69,536。

**工具调用 Top**：`run_shell` 496,674、`read_file` 324,353、`bash` 267,635、`shell` 240,677、`finish` 124,332、`read` 123,846、`rg` 123,467、`write` 102,008、`web_search` 99,259、`exec` 89,595、`run_terminal_cmd` 81,620、`apply_patch` 56,936。

## 5. 产物与用法

| 产物 | 说明 |
|---|---|
| `data/taiji_curated_v1/agent/train.jsonl` | 1,574,342 条，11.67 GB |
| `data/taiji_curated_v1/agent/val.jsonl` | 32,369 条，0.24 GB |
| `data/taiji_curated_v1/agent/train.jsonl.gz` / `val.jsonl.gz` | 压缩归档 2.36 GB / 0.06 GB |
| `reports/taiji_agent_curate_manifest_20261201.json` | 统计与工具分布 |
| `reports/taiji_agent_tools_catalog_20261201.json` | 工具名频次表 |

SFT/继续预训练阶段按行读取 JSONL，使用 `text` 字段作为训练序列；若走既有 packer，可直接把 `text` 当作普通文本打包（注意 packer 的 Markdown/模板过滤会剔除部分含大量 Markdown 的代码轨迹，如需全量请用无 `--clean-pretrain` 的模式或专用 SFT 加载器）。

## 6. 说明

1. 该版本**保留全部工具调用与结果**（只做长度上限与消息边界分块，无整段截断）；重复片段已去重 58.2 万条；
2. 原始 Agent 语料与清洗镜像均保留，可回溯；
3. 本轮仅处理 `SFT-Agent-2609` 四域；`RL-2609`（Math/Long_Context/Code）与其余文本桶已在 `taiji_curated_v1` 的 en/mixed 中，如需把 RL 的代码/数学推理也渲染为轨迹可另开一卡。
