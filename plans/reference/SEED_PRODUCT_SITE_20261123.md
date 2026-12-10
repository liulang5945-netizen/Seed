---
title: Seed 产品官网与部署记录
summary: 记录 Seed 中文静态产品官网、技术内容、GitHub 入口、源码位置和部署身份。
read_when: 需要维护、重新部署或核对 Seed 中文产品官网时阅读。
---

# Seed 产品官网与部署记录

## 结论

2026-11-23 新增 Seed 中文产品官网并完成静态部署；同日补入真实 GitHub 仓库入口、TSK-v8 单步算法流程、稀疏学习公式、学习/生成/恢复调用链和源码深链。该网站是项目技术与研究展示入口，不改变训练主线、认知架构合同、实验状态或能力边界。

2026-12-10 完成一次内容升级：官网叙述从「V2 字节组底座 / N31–N38」整体对齐到当前主线 `taiji-native-event-graph-v6`，并补齐项目介绍深度（见文末「2026-12-10 内容升级」）。本次只改源码，未重新部署，线上站点仍是 11-27 的版本。

## 源码与内容

- 应用目录：`design/seed-product-site/`
- 主入口：`design/seed-product-site/index.html`
- 品牌资产：`design/seed-product-site/seed-mark-color.svg`，来自既有 `design/logo/seed-mark-color.svg`
- 技术形态：无构建依赖的 StaticWeb，包含响应式布局、移动导航、认知架构选项卡、算法单步解说、滚动呈现与代码复制交互
- 技术资源：`technical.css` 与 `technical.js` 独立承载新增技术区域，避免继续扩大单文件页面
- GitHub 仓库：https://github.com/liulang5945-netizen/Seed
- 技术依据：`TAIJI_CODE_WIKI.md`、`seed/model.py`、`taiji/model.py`、`taiji/sparse.py`、`taiji/organs.py` 与 `plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md`
- 内容边界：明确区分当前 TSK-v8 可执行实验内核与完整 Taiji 长期研究目标，不宣称已经实现完整通用认知能力

## 当前部署身份

| 项目 | 值 |
|---|---|
| Site 名称 | Seed-产品官网 |
| Site ID | `37lghjpm5rwqclfynjb` |
| 最新 Deployment ID | `dep_6b03efba7d046a344f160e25` |
| URL | https://taiji-seed-liulang.traesite.cn |
| 状态 | 技术版发布成功，截图已刷新 |
| 可见性 | 所有人可见 |

首次展示版 Deployment 为 `dep_6b03eb61e8b851344a8c7afd`；技术原理与 GitHub 源码版 Deployment 为 `dep_6b03efba7d046a344f160e25`。后续重新部署应复用上述 Site，并从当前源码重新准备静态发布文件；不得通过本记录推断训练或模型能力发生任何变化。

## 2026-12-10 内容升级

**范围**：`design/seed-product-site/`（`index.html` / `technical.css` / `technical.js`），未新增文件，未改部署身份。

**改了什么**

| 区块 | 变化 |
|---|---|
| 首屏 | 副标题、示意图节点、feed 行与四个统计数字改为 V6 事实（259 字节基元 / 四时间尺度事件群 / 22 条合同 / 5 个生长轴） |
| 新增「01 · 项目定位」 | 三层分工（Taiji / Seed / Harness）、三个研究问题、三条设计取向及其代价 |
| 「02 · 原生内核」 | 六步全部改写为 V6（字节器官与加法总线、四时间尺度事件群、五个显式算子、可撤销证据记忆、五轴生长与等权修剪、22 条合同运行时）；方程卡改为「扩宽不变归一化 / 岭记忆按方程缩放 / 零扰动出生与信用」；调用链与源码地图换成 V6 文件 |
| 新增「03 · 研究进展」 | 12-04→12-10 四条里程碑，全部为仓库内训练/评测读数 |
| 新增「04 · 22 条运行时合同」 | §41.16 的 22 条按四簇渲染（记忆权限 7 / 时间事件 5 / 行动信用 7 / 结构版本 3），高优红线编号高亮 |
| 认知架构 / 记忆四分工 | 由通用描述改为绑定真实机制（对象槽、派生结论、区间奖励账、策略链版本等） |
| 边界 / 快速开始 | 边界改为四条当前口径；示例改为 `V6SubjectSession.feed_text_stream` 的真实签名 |

**事实来源**：`README.md` / `README.zh-CN.md`（2026-12-10 里程碑）、`taiji/event_graph_v6.py`、`taiji/event_v6_runtime.py`、`taiji/v6_growth_controller.py`、`scripts/training/{distill_v5_to_v6_stage1,eval_v6_capability_suite}.py`、`plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md` §41 / §41.16，以及只读取证 `data/v6_stage1_local/{metrics,growth_receipts,growth_diag}.jsonl`。

**校验**：类名双向核对（HTML/JS 引用集 vs CSS 定义集）零缺失；JS 引用的 id 与页内锚点全部存在；标签平衡；无头 Chromium 渲染零控制台错误，1440px 与 390px 整页截图逐段人工核对。一次性校验脚本与截图放在 `.tmp-site-check/`，核完即删。

**口径提醒**

- 「进行中」里程碑里的 `step≈69,200 / val≈1.9698 bpb` 是 2026-12-10 的取证时刻，训练继续推进后会过期；重新发布前应按 `data/v6_stage1_local/metrics.jsonl` 的最新行更新，或改为不写具体步数。
- `ctrl` 在训练脚本里是验证集按 7:3 切分后的**留出控制器切片**（`_split_val_memmap`：前 70% 选优、后 30% 控制器），不是独立训练的对照臂；页面按此口径表述。
- 仓库 `README` 的 V6 快速开始示例与实际签名不符（`feed_text_stream(stream_id, chunk: bytes, *, is_final, control_kind, access_scope, allowed_scopes, goal_id)` 没有 `max_new_bytes`，返回体也没有 `generated_text`）。官网未沿用该写法；README 本身的修正另立任务。
