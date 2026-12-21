---
title: Seed 产品官网与部署记录
summary: 记录 Seed 中文静态产品官网、技术内容、GitHub 入口、源码位置和部署身份。
read_when: 需要维护、重新部署或核对 Seed 中文产品官网时阅读。
---

# Seed 产品官网与部署记录

## 结论

2026-11-23 新增 Seed 中文产品官网并完成静态部署；同日补入真实 GitHub 仓库入口、TSK-v8 单步算法流程、稀疏学习公式、学习/生成/恢复调用链和源码深链。该网站是项目技术与研究展示入口，不改变训练主线、认知架构合同、实验状态或能力边界。

2026-12-10 完成一次内容升级：官网叙述从「V2 字节组底座 / N31–N38」整体对齐到当前主线 `taiji-native-event-graph-v6`，并补齐项目介绍深度（见文末「2026-12-10 内容升级」）。当时只改源码、未重新部署。

2026-12-14 将本地多轮迭代（V6 事件图解说、双语、3D 原理视图）一次性同步上线，线上站点与仓库源码重新一致。

2026-12-21 按仓库最新状态把站点内容从 V6 事件图整体改写为当前主线 **V8**（见文末「2026-12-21 V8 主线改写」），并重新部署上线。

## 源码与内容

- 应用目录：`design/seed-product-site/`
- 主入口：`design/seed-product-site/index.html`
- 品牌资产：`design/seed-product-site/seed-mark-color.svg`，来自既有 `design/logo/seed-mark-color.svg`
- 技术形态：无构建依赖的 StaticWeb，包含响应式布局、移动导航、认知架构选项卡、算法单步解说、滚动呈现与代码复制交互
- 技术资源：`content.js`（唯一双语文案源）、`technical.css` / `technical.js`（技术区域与交互）、`lens.js`（自包含零依赖 WebGL1 的 3D 原理视图）
- 当前发布内容：V8 六个部件解说、260k 里程碑与因果消融、中英双语切换、3D 底座内核原理视图（标注为上一代产品基座）、V8 快速开始与公开权重
- GitHub 仓库：https://github.com/liulang5945-netizen/Seed
- 技术依据：`README.zh-CN.md`、`plans/reference/DESIGN-TAIJI-V8_20261212.md`、`taiji/v8/*`、`plans/MAINLINE.md` 与 `LICENSE`
- 内容边界：明确区分当前 V8 可执行实现、已封存的 V7 对照臂与完整 Taiji 长期研究目标，不宣称已经实现完整通用认知能力

## 当前部署身份

| 项目 | 值 |
|---|---|
| Site 名称 | Seed-产品官网 |
| Site ID | `37lghjpm5rwqclfynjb` |
| 最新 Deployment ID | `dep_6b28d2d3679299426d64bf43` |
| URL | https://taij-seed-liulang.traesite.cn |
| 状态 | 2026-12-21 V8 主线版发布成功 |
| 可见性 | 所有人可见 |

历史 Deployment：首次展示版 `dep_6b03eb61e8b851344a8c7afd`；技术原理与 GitHub 源码版 `dep_6b03efba7d046a344f160e25`；V6 事件图与 3D 示意图版 `dep_6b1fc6b539c929ef9a93d44a`；移动端适配修复版 `dep_6b1fd08e1cb57a3875eece16`；当前 V8 主线版 `dep_6b28d2d3679299426d64bf43`（6 个文件 / 256,267 字节）。后续重新部署应复用上述 Site，并从当前源码重新准备静态发布文件；不得通过本记录推断训练或模型能力发生任何变化。

## 2026-12-21 V8 主线改写

**范围**：`design/seed-product-site/` 的 `index.html` 与 `content.js`（中英双语同步），未新增文件。

**改了什么**

| 区块 | 变化 |
|---|---|
| 元信息 / 首屏 | 描述、许可证（Apache 2.0 → MIT + NO CLAUDE / MITNC-1.0）、主线（`taiji-native-event-graph-v6` → `taiji/v8`）；统计数字改为 4.84M @ 260,160 步、3 次在线生长、182/182 未饱和、val_v10 1.82 bpb |
| 原生内核 | 六步全部改写为 V8 真实代码路径：语料解析种子、事件核（P 侧信用反对称分裂）、混合表达平面（CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet）、稳态与作用量时钟、弹性生长控制器、胶囊与全状态持久化 |
| 数学不变量 | 由「扩宽不变归一化 / 岭记忆 / 零扰动出生」改为 V8 的两条硬底线 INV-1（分裂与扩宽中性）与 INV-2（数值安全与可续训），并补入定理 1 的 P 侧分裂构造 |
| 研究进展 | 由 v5→V6 叙事改为 R1 从零曲线收官、语料解析种子与本地 R2–R4、Colab L4 260k 里程碑、因果消融四项读数 |
| 源码地图 | 8 条链接全部换成 `taiji/v8/*` 与 V8 训练/评测入口 |
| 快速开始 | 改为加载公开的 `best_v8.pt`（`v8-260k-4.84m` Release，56.77 MB）并打印拓扑摘要 |
| 诚实边界 | 改为 260k 消融口径、4.84M 非通用对话模型、Route A 失败回退记录 |
| 原理图 | 3D 视图（底座内核 TSK-v8）保留并在导语中明确标注为上一代产品基座；结构图改称「事件图结构图」，标注为 V5→V8 骨架 |

**事实来源**：`README.zh-CN.md`（260k 里程碑、因果消融表、Route A 踩坑、非目标与快速开始）、`plans/reference/DESIGN-TAIJI-V8_20261212.md`（v1.10 架构规格与硬底线/软空间分层）、`taiji/v8/__init__.py`（自含包与各引擎职责）、`plans/MAINLINE.md`（2026-12-18 状态指针）、`LICENSE`（MITNC-1.0）。

**维护约定**：本次同时改动了 `index.html` 的中文文案与 `content.js` 对应键的 `zh`/`en`；后续改中文文案必须同步 `content.js`，否则运行时会报 `stale translation`。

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

## 2026-12-10 原理图与英文支持

**范围**：`design/seed-product-site/`，新增 `content.js`（唯一文案来源），改造 `technical.js`（交互与语言切换），`index.html` / `technical.css` 增补原理图与切换样式。未改部署身份。

**模型原理图（新增 `02 · HOW THE MODEL WORKS`）**

- 内联 SVG（`viewBox 1200×760`），放在「项目定位」与「原生内核」之间，章节编号顺延（内核 03 / 进展 04 / 合同 05 / 愿景 06 / 架构 07 / 记忆 08 / 生态 09 / 边界 10 / 快速开始 11）。
- 表达路径：原始 UTF-8 字节 → 字节器官（因果卷积）→ 4 字节 patch 事件 `u_n` → 共享加法事件总线（四个 τ 分层事件群 + 工作缓冲滑窗）→ 共同读出 → 三个读出头（世界预测 / 证据记忆 / 选项策略）→ 类型化动作提案 → 环境真实回执 → 区间奖励账；底部为五轴零扰动生长，图例区分「必经路径 / 生长轴 / 回执后结算」。
- 标签全部走 `data-i18n`，随语言切换；移动端容器内横向滚动并显示滑动提示。

**英文支持**

- `content.js` 持有全部中英文案：`strings[key] = { zh, en }`（`zh` 为 HTML 节点的归一化文本，用于匹配与漂移检测）、`kernel` / `rules` 双语数据、`meta` / `aria`。
- `technical.js` 启动时先快照 HTML 原文，再按 `?lang=` → `localStorage` → 默认中文 判定语言；切换时中文侧逐字还原，英文侧写入词典。内核六步与 22 条合同按语言重渲染。
- 页面共 240+ 节点带 `data-i18n` / `data-i18n-html`；`<noscript>` 兜底文案不参与双语。
- 导航新增语言切换按钮（移动端同样可见）。

**校验**：中英两种语言下无控制台错误与警告；英文模式除切换按钮自身的「中文」外零中文残留；22 条规则在两种语言下均完整渲染；1440px 与 390px 截图逐段人工核对（含英文标题溢出与原理图标签溢出修正）。

**维护约定**：改 `index.html` 里的中文文案，必须同步改 `content.js` 对应键的 `zh`，否则启动时控制台报 `[i18n] stale translation`；新增文案先加键再写 HTML。

**已知事项**：移动端原理图需横向滑动查看（已加提示）；390px 下 `documentElement.scrollWidth = 590` 为既存现象（`HEAD` 同样），`body { overflow-x: hidden }` 下无实际横向滚动，本轮未改动。

> **2026-12-14 更正**：上面这条判断是错的。实测 `window.scrollTo(300,0)` 后 `scrollX = 199px`，**页面真的能横向滚动**（不是"无实际横向滚动"）。根因是 `.hero::after` 装饰圆 `right: -200px`，桌面端同样存在（1440 视口下 `scrollWidth = 1640`）。已在 `technical.css` 用 `html { overflow-x: clip }` 一次性截断，实测 360 / 390 / 768 / 1024 / 1440 五档 `scrollWidth == 视口宽`、`scrollX == 0`。

## 2026-12-14 3D 原理视图（改造自 taiji-lens，按底座内核）

**来源**：`.dsh-plugins/taiji-lens/src/scene.js`（零依赖 WebGL1：点/线两个着色器、环形与斐波那契球面布点、轨道相机）。新增 `design/seed-product-site/lens.js`（自包含，无外部依赖、无构建）。

**口径裁决（owner，2026-12-14）**：3D 视图画**底座内核（TSK-v8）**——即产品默认基座那一代，中间是**三个皮层区**。第一版曾按 V6 事件图重排成四个事件群，被判定与项目原理不符后已整体改回；`结构图` 标签页保留 V6/V8 事件图的 SVG，两代结构在页面上分别标注。

**结构与常量**（取自 `taiji/config.py` 与 `.dsh-plugins/taiji-lens/docs/KERNEL-NOTES.md`）：受体环 `alphabet_size = 257` 的 one-hot → 三个皮层区 R0/R1/R2（`region_sizes = (128, 96, 64)`，绘制按 0.5 缩放）→ 受体折叠 `motor_context_dim = 48` 通道 → 情节场 `memory_units = 192` → 字节马达环 257 维分布。连线按内核的突触库方向采样：`D_i` 快译码（本区→下层）、`C_i` 慢巩固（稠密、零初始化、只在睡眠重放写入，只画最强接触）、`R_i` 递归、`L_i` 侧向、受体库折叠、通道→马达、情节场↔皮层（线索进、反馈延迟一拍回）、情节场→马达（门控动作证据）。

**九阶段**（`TaijiFabric.step` 的一拍因果顺序，fabric.py:249-490）：感受器编码 → 稀疏快预测 + 慢巩固 → 误差反投影 → 递归下一状态预测 → 延迟自上而下输入 → 膜电位/抑制/阈值/痕迹 → 情节场共振读出 → 受体折叠 + 字节马达 → 原子安装下一状态。演示驱动按此顺序逐阶段推进亮度。

**交互**：默认进入 3D 视图（`结构图` 标签页保留 SVG，WebGL 不可用或未启用脚本时自动回退）；十个按钮（全貌 + 九阶段）移动相机、压暗无关结构并切换讲解文案；七个标签分左右两列并用引线连到锚点，同列纵向去重叠；移动端标签改为画布下方的两列图例。拖动可旋转，`touch-action: pan-y` 保证纵向滚动不被劫持；`prefers-reduced-motion` 下只渲染静帧，元素离屏时暂停动画。

**口径**：页面明确标注这是**示意动画**（固定种子演示序列驱动，用来讲数据流方向），不是模型实时读数；算子形状与顺序取自 `taiji/` 源码。

**校验**：中英双语零控制台错误与警告、英文模式除切换按钮外零中文残留、画布与 7 个标签全部就位、视图切换与十个阶段按钮正常、1440px 与 390px 截图人工核对。

## 2026-12-14 移动端优化

**范围**：`design/seed-product-site/technical.css`（新增移动端规则与根级裁剪）、`lens.js`（窄画布相机自适应）。未改文案与结构。

**实测发现并修复**（360 / 390 / 414 × 中英，共 6 组 + 桌面回归）：

| 问题 | 根因 | 修复 |
|---|---|---|
| 整页可横向滚动 199px（桌面同样有） | `.hero::after` 装饰圆 `right: -200px`；`body { overflow-x: hidden }` 在本布局下不传导到视口 | `html { overflow-x: clip }`；移动端把装饰圆改为 `right: 0` 并缩小 |
| 首屏标题把整列撑破 | `.hero h1 em { white-space: nowrap }` + 移动端 13.2vw 字号，8 个汉字超过容器 | 移动端 `font-size: clamp(32px, 10vw, 44px)` 且允许换行 |
| 源码地图卡片 457px 宽（超出 324px 容器） | 长路径 `code` 不可断，网格项 `min-width: auto` | `min-width: 0` + `overflow-wrap: anywhere` |
| 3D 结构在竖屏被裁 | 相机距离按宽画布调校 | `lens.js` 按宽高比放大距离（上限 1.7×） |
| 字号 9–10px | 标签/徽标/代码类小字 | 移动端统一抬到 11px |
| 点击热区 15–31px | 页脚链接、阶段按钮、语言按钮、复制按钮 | 移动端最小 40px |

**口径**：移动端 3D 视图的标签改为画布下方的两列图例（竖屏左右分列会盖住结构）；`touch-action: pan-y` 保证纵向滚动不被画布劫持。

**校验**：6 组移动端组合均为「小字 0 / 热区 0 / `scrollWidth` 等于视口宽」；360–1440 五档 `scrollX` 实测为 0；桌面双语回归画布 1170×580、7 标签、22 条规则、10 个阶段按钮、零控制台错误。
