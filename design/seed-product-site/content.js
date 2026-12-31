/* Seed 产品官网内容词典（唯一文案来源）。
 *
 * - `strings[key] = { zh, en }`：`zh` 是 index.html 里该节点的归一化文本，用于匹配与漂移检测；
 *   `en` 是英文译文。节点若含子元素，`en` 必须是完整的 innerHTML。
 * - `kernel` / `rules`：内核六步与 22 条合同的数据，中英各一份。
 * - `meta` / `aria`：页面标题、描述与 aria-label。
 *
 * 维护约定：改了 index.html 里的中文文案，必须同步改这里的 `zh`，否则运行时会在控制台报
 * `stale translation`，英文侧也会与中文侧脱节。
 */
window.SITE_CONTENT = {
  meta: {
    zh: {
      title: "Seed × 态极 — 让智能继续生长",
      description:
        "Seed 为态极（Taiji）原生字节级认知模型提供运行时、训练协议与因果评测套件。V8 事件图在 547k 步自然生长到 8.35M 参数，累计 50 次在线结构生长、0 轴锁定，并已公开权重。",
    },
    en: {
      title: "Seed × Taiji — Let intelligence keep growing",
      description:
        "Seed provides the runtime, training protocols and causal evaluation suite for the Taiji native byte-level cognitive model. The V8 event graph grew on its own to 8.35M parameters over 547k steps, with 50 online structural growths, 0 locked axes, and public weights.",
    },
  },

  aria: {
    zh: {
      "aria.living": "纯字节感知、共享加法事件总线、可撤销证据记忆与在线零扰动生长循环示意图",
      "aria.kernel": "态极 V8 事件图核心执行流程",
      "aria.arch": "认知架构环节",
      "aria.schematic": "态极事件图原理图",
      "aria.tabs": "原理图视图",
      "aria.rail": "讲解阶段",
      "aria.lens": "态极底座内核的三维示意动画",
    },
    en: {
      "aria.living":
        "Diagram of the byte organ, shared additive event bus, revocable evidence memory and online zero-perturbation growth loop",
      "aria.kernel": "Taiji V8 event graph core execution flow",
      "aria.arch": "Cognitive architecture stages",
      "aria.schematic": "Schematic of the Taiji event graph",
      "aria.tabs": "Schematic views",
      "aria.rail": "Guided stages",
      "aria.lens": "3D illustrative animation of the Taiji substrate kernel",
    },
  },

  strings: {
    /* ---- 导航与页脚 ---- */
    "nav.kernel": { zh: "原生内核", en: "Native core" },
    "nav.schematic": { zh: "原理图", en: "Schematic" },
    "nav.progress": { zh: "研究进展", en: "Research progress" },
    "nav.contracts": { zh: "22 条合同", en: "22 contracts" },
    "nav.sourcemap": { zh: "源码地图", en: "Source map" },
    "nav.cta": {
      zh: "GitHub 仓库 ↗",
      en: 'GitHub repository <span aria-hidden="true">↗</span>',
    },
    "ftr.brand": {
      zh: "态极原生认知模型的运行时 · © 2026 Seed · 内容对应仓库 2026-12-31 状态",
      en: 'Runtime for the Taiji native cognitive model · © <span id="year">2026</span> Seed · content matches the repository as of 2026-12-31',
    },
    "ftr.positioning": { zh: "项目定位", en: "What this is" },
    "ftr.top": { zh: "回到顶部 ↑", en: "Back to top ↑" },

    /* ---- 首屏 ---- */
    "hero.eyebrow": {
      zh: "SEED × 态极 TAIJI · 原生认知研究",
      en: "SEED × TAIJI · NATIVE COGNITION RESEARCH",
    },
    "hero.h1": {
      zh: "不只是回应。让智能继续生长。",
      en: "Beyond answering.<br><em>Let intelligence keep growing.</em>",
    },
    "hero.intro": {
      zh: "从纯 UTF-8 原始字节，到会在训练中自己长出结构的事件图。Seed 承载态极（Taiji）原生认知模型：多时间尺度连续时间事件图、Chunkwise-WY GatedDeltaNet 表达平面，以及在训练过程中在线扩增容量的动态结构生长。",
      en: "From raw UTF-8 bytes to an event graph that grows its own structure during training. <strong>Seed</strong> hosts the native cognitive model of <strong>Taiji</strong>: a multi-timescale continuous-time event graph, a Chunkwise-WY GatedDeltaNet expression plane, and dynamic structural growth that expands capacity online while training runs.",
    },
    "hero.btn1": {
      zh: "查看 GitHub 仓库 ↗",
      en: 'View the GitHub repository <span class="arrow" aria-hidden="true">↗</span>',
    },
    "hero.btn2": {
      zh: "这个项目在做什么 →",
      en: 'What this project is <span aria-hidden="true">→</span>',
    },
    "hero.note": {
      zh: "MIT + NO CLAUDE（MITNC-1.0）· 主线 taiji/v8 · 547k 步自然生长至 8.35M 参数，权重已公开",
      en: '<span class="status-dot"></span>MIT + NO CLAUDE (MITNC-1.0) · mainline <code>taiji/v8</code> · grew on its own to 8.35M parameters over 547k steps, weights released',
    },
    "hero.node.a": { zh: "字节器官", en: "Byte organ" },
    "hero.node.b": { zh: "事件核", en: "Event core" },
    "hero.node.c": { zh: "表达平面", en: "Expression plane" },
    "hero.node.d": { zh: "在线生长", en: "Online growth" },
    "hero.feed.1": {
      zh: "原始 UTF-8 字节流直接进入模型 · 无分词器",
      en: "Raw UTF-8 byte stream straight into the model · no tokenizer",
    },
    "hero.feed.2": {
      zh: "四个连续时间事件组 τ ∈ {0.1, 1, 10, 100} · 跨事件持久状态",
      en: "Four continuous-time event groups τ ∈ {0.1, 1, 10, 100} · state persists across events",
    },
    "hero.feed.3": {
      zh: "因果深度卷积 + Chunkwise-WY GatedDeltaNet 表达平面",
      en: "Causal depthwise convolution + Chunkwise-WY GatedDeltaNet expression plane",
    },
    "hero.feed.4": {
      zh: "训练中在线生长 50 次 · 覆盖 7 轴 · 0 轴锁定",
      en: "50 online growths during training · 7 axes · 0 locked axes",
    },
    "hero.stat.1": {
      zh: "参数 @ 547,217 步（1.21M 语料解析种子起步）",
      en: "parameters @ step 547,217 (grown from a 1.21M corpus-analytic seed)",
    },
    "hero.stat.2": {
      zh: "次在线结构生长（7 轴扩增 · 0 轴锁定）",
      en: "online structural growths (7 axes expanded · 0 locked axes)",
    },
    "hero.stat.3": {
      zh: "工作记忆窗口（gap_219 复制增益 +0.6733）",
      en: "working-memory window (gap_219 copy gain +0.6733)",
    },
    "hero.stat.4": {
      zh: "val_v10 bpb（较 260k 的 1.8244 降至 1.7042）",
      en: "val_v10 bpb (down from 1.8244 at 260k to 1.7042)",
    },

    /* ---- 01 项目定位 ---- */
    "pos.h2": {
      zh: "一个模型、一套运行时，和一条可核验的研究线。",
      en: "One model, one runtime,<br>and one verifiable research line.",
    },
    "pos.lead": {
      zh: "态极（Taiji）是被研发的原生认知模型；Seed 是承载它的运行时、实验平台与产品入口；Taiji Harness 是 Web 与桌面客户端。三者职责不重叠：模型负责认知，运行时负责持久与治理，界面负责交互。",
      en: "Taiji is the native cognitive model under development; Seed is the runtime, experiment platform and product entry point that hosts it; Taiji Harness is the web and desktop client. The three do not overlap: the model owns cognition, the runtime owns persistence and governance, the interface owns interaction.",
    },
    "pos.l1.h3": { zh: "态极 Taiji", en: "Taiji" },
    "pos.l1.p": {
      zh: "原生认知机制本体：字节器官、事件图、可撤销证据记忆、世界预测与有界想象、学习式活动选择，以及结构自身的生长与修剪。",
      en: "The cognitive mechanisms themselves: byte organ, event graph, revocable evidence memory, world prediction and bounded imagination, learned activity selection, and the growth and pruning of its own structure.",
    },
    "pos.l1.i1": { zh: "事件图 V8（当前主线）", en: "Event graph V8 (current mainline)" },
    "pos.l1.i2": { zh: "六轴均衡分级生长控制器", en: "Balanced six-axis growth controller" },
    "pos.l1.i3": { zh: "22 条运行时合同", en: "22 runtime contracts" },
    "pos.l2.h3": { zh: "Seed", en: "Seed" },
    "pos.l2.p": {
      zh: "让认知机制能被持续运行、测量与恢复：进程与设备、数据集与课程语料、实验与 checkpoint 谱系、API 与环境适配。",
      en: "Keeps the cognitive mechanisms running, measurable and recoverable: processes and devices, datasets and curriculum corpora, experiments and checkpoint lineage, APIs and environment adapters.",
    },
    "pos.l2.i1": { zh: "持久化、谱系与崩溃恢复", en: "Persistence, lineage and crash recovery" },
    "pos.l2.i2": { zh: "训练 / 蒸馏 / 评测脚本", en: "Training / distillation / evaluation scripts" },
    "pos.l2.i3": { zh: "后端接口与安全门", en: "Backend interfaces and security gates" },
    "pos.l3.h3": { zh: "Taiji Harness", en: "Taiji Harness" },
    "pos.l3.p": {
      zh: "把研究能力接到真实使用场景：Web 与桌面客户端、交互界面与工作区、产品打包与分发。",
      en: "Connects research capability to real use: web and desktop clients, interaction surfaces and workspaces, packaging and distribution.",
    },
    "pos.l3.i1": { zh: "独立 TypeScript 工作区", en: "Separate TypeScript workspace" },
    "pos.l3.i2": { zh: "Web 与桌面双端", en: "Web and desktop targets" },
    "pos.l3.i3": { zh: "打包与更新链路", en: "Packaging and update pipeline" },
    "pos.q1.h4": { zh: "状态能否跨交互延续？", en: "Can state persist across interactions?" },
    "pos.q1.p": {
      zh: "不是把历史重新塞回上下文，而是让主体内部状态在事件之间真实地延续、衰减与修订。",
      en: "Not by stuffing history back into the context window, but by letting the subject's internal state genuinely continue, decay and revise between events.",
    },
    "pos.q2.h4": { zh: "后果能否真正回到学习？", en: "Do consequences actually reach learning?" },
    "pos.q2.p": {
      zh: "只有外部真实回执才计入信用；自生成、虚构与未授权的反馈被路由隔离，不污染参数。",
      en: "Only real external receipts count as credit; self-generated, fabricated and unauthorised feedback is routed away and never touches the parameters.",
    },
    "pos.q3.h4": {
      zh: "结构能否在保留旧能力的前提下生长？",
      en: "Can structure grow without losing what it already knows?",
    },
    "pos.q3.p": {
      zh: "新生结构必须零扰动接入：出生瞬间输出逐位不变，同时首步即有可用梯度。",
      en: "New structure must attach with zero perturbation: the output is bit-identical at birth, and a usable gradient is available from the first step.",
    },
    "pos.bets.h3": { zh: "三条设计取向", en: "Three design bets" },
    "pos.bet1.s": { zh: "事件驱动，而不是固定窗口", en: "Event-driven, not a fixed window" },
    "pos.bet1.p": {
      zh: "外部时间流与模型内部计算解耦：一次观察形成一次事件，世界不会因为模型多想了几个微步就“过去”得更快。",
      en: "External time and internal computation are decoupled: one observation forms one event, and the world does not move faster because the model thought for a few extra micro-steps.",
    },
    "pos.bet2.s": { zh: "记忆按来源记账，而不是混写", en: "Memory booked per source, not blended" },
    "pos.bet2.p": {
      zh: "每条记录以可减除的贡献进入统计，因此撤销、覆盖与删除是精确运算，而不是“再训练一遍”。",
      en: "Every record enters the statistics as a removable contribution, so revocation, supersession and deletion are exact operations rather than “train it again”.",
    },
    "pos.bet3.s": { zh: "拓扑可生长，而不是一次定型", en: "Growable topology, not fixed at design time" },
    "pos.bet3.p": {
      zh: "单元、递归秩、总线宽度、深度与记忆容量都留了中性扩展接口，结构变化被当作一等公民纳入训练与恢复。",
      en: "Units, recurrence rank, bus width, depth and memory capacity all keep neutral extension points; structural change is a first-class citizen of training and recovery.",
    },
    "pos.bets.note": {
      zh: "这三条是研究取向，不是已证明的优势：它们换来了可撤销性与可生长性，也带来了存储、求解与工程复杂度上的真实代价。",
      en: "These are research bets, not proven advantages: they buy revocability and growability, and they cost real storage, solver and engineering complexity.",
    },

    /* ---- 02 原理图 ---- */
    "sch.h2": {
      zh: "一张图看懂，一次 tick 的九个阶段。",
      en: "One picture:<br>the nine stages of one tick.",
    },
    "sch.lead": {
      zh: "这是产品默认基座（底座内核 TSK-v8）的一拍：257 维 one-hot 感知进入三个皮层区（R0/R1/R2），逐区做稀疏快预测、误差反投影、递归与侧向竞争，再由情节场共振读出，最后经受体折叠的 48 个通道出下一个字节的概率。「结构图」标签页画的是事件图骨架（V5→V8 演进）；当前主线 V8 的六个部件见下方「原生内核」。",
      en: "This is one tick of the product's default base (the TSK-v8 substrate kernel): a 257-wide one-hot enters three cortical regions (R0/R1/R2), each doing fast sparse prediction, error backprojection, recurrence and lateral competition, then the episodic field resonates, and finally 48 folded receptor channels produce the probability of the next byte. The “Structure map” tab draws the event-graph skeleton (V5→V8); the six parts of the current V8 mainline are in “Native core” below.",
    },
    "sch.caption": {
      zh: "实线是一次事件的必经路径；绿色块是按需触发的生长轴。灰色虚线是只有收到外部回执才会发生的结算回路。",
      en: "Solid lines are the path every event takes; green blocks are growth axes triggered on demand. The dashed loop only settles once an external receipt arrives.",
    },
    "sch.hint": {
      zh: "← 左右滑动查看完整原理图 →",
      en: "← Swipe horizontally for the full schematic →",
    },
    "sch.tab.lens": { zh: "3D 交互视图 · 底座内核", en: "3D view · substrate kernel" },
    "sch.tab.map": { zh: "结构图 · 事件图主线", en: "Structure map · event-graph mainline" },
    "lens.receptor": { zh: "受体环 · 257 维 one-hot", en: "Receptor ring · 257-wide one-hot" },
    "lens.region0": { zh: "R0 · 稀疏快预测", en: "R0 · fast sparse prediction" },
    "lens.region1": { zh: "R1 · 递归 + 侧向竞争", en: "R1 · recurrent + lateral competition" },
    "lens.region2": { zh: "R2 · 自上而下", en: "R2 · top-down" },
    "lens.channels": { zh: "受体折叠 · 48 通道", en: "Receptor fold · 48 channels" },
    "lens.memory": { zh: "情节场 · 192 单元", en: "Episodic field · 192 units" },
    "lens.motor": { zh: "字节马达环 · 257 维分布", en: "Byte motor ring · 257-wide distribution" },
    "lens.stage.all": { zh: "全貌", en: "Overview" },
    "lens.stage.sense": { zh: "① 感受器编码", en: "① Sensor encode" },
    "lens.stage.predict": { zh: "② 稀疏快预测 + 慢巩固", en: "② Fast sparse + slow consolidation" },
    "lens.stage.error": { zh: "③ 误差反投影", en: "③ Reciprocal error backprojection" },
    "lens.stage.recurrent": { zh: "④ 递归下一状态预测", en: "④ Recurrent next-state prediction" },
    "lens.stage.topdown": { zh: "⑤ 延迟自上而下输入", en: "⑤ Delayed top-down input" },
    "lens.stage.membrane": { zh: "⑥ 膜电位/抑制/阈值/痕迹", en: "⑥ Membrane / inhibition / threshold / trace" },
    "lens.stage.recall": { zh: "⑦ 情节场共振读出", en: "⑦ Episodic field recall" },
    "lens.stage.motor": { zh: "⑧ 受体折叠 + 字节马达", en: "⑧ Receptor bank + byte motor" },
    "lens.stage.install": { zh: "⑨ 原子安装下一状态", en: "⑨ Atomically install next state" },
    "lens.text.all": {
      zh: "整拍一次看完：感知从下方进入，三个皮层区自下而上逐区推进，情节场在上方共振，折叠通道再把皮层状态交给字节马达出分布。",
      en: "The whole tick at once: sensation enters from below, the three cortical regions advance bottom-up, the episodic field resonates above, and the folded channels hand the cortical state to the byte motor for a distribution.",
    },
    "lens.text.sense": {
      zh: "257 维 one-hot：只有当前字节对应的受体被置 1，其余全为 0。",
      en: "A 257-wide one-hot: only the receptor for the current byte is set.",
    },
    "lens.text.predict": {
      zh: "快译码器读上一拍痕迹做稀疏预测；慢译码器读「痕迹 − 痕迹基线」的符号方向。",
      en: "The fast decoder predicts from the previous trace; the slow decoder reads the sign of trace − baseline.",
    },
    "lens.text.error": {
      zh: "预测误差沿同一批物理突触散射回皮层（scatter-add），同一批权重、两个方向。",
      en: "The prediction error is scatter-added back through the same physical synapses: one weight, two directions.",
    },
    "lens.text.recurrent": {
      zh: "区自己的递归转移矩阵，用自己的痕迹预测自己的下一状态。",
      en: "A region predicts its own next state from its own trace through its recurrent bank.",
    },
    "lens.text.topdown": {
      zh: "上一拍上层区的译码结果，作为这一拍的下行输入进入驱动总和。",
      en: "The region above decodes its own trace as this tick's descending input.",
    },
    "lens.text.membrane": {
      zh: "膜电位泄漏累加 → 侧向竞争得逐单元抑制 → 自适应阈值 → 痕迹为活动的指数滑动平均。",
      en: "Leaky accumulation → per-unit lateral inhibition → adaptive threshold → the trace is an EMA of activity.",
    },
    "lens.text.recall": {
      zh: "分布式线索 → 递归补全 → 读出被熟悉度 × 共振 × 写入门控；反馈延迟一拍回到皮层。",
      en: "Distributed cue → recurrent completion → gated readout (familiarity × resonance × write gate); the feedback returns one tick later.",
    },
    "lens.text.motor": {
      zh: "皮层状态（各区 activity ‖ trace）经稀疏受体库折叠进共享通道，softmax 出下一个字节的概率。",
      en: "The cortical state (each region's activity ‖ trace) folds into shared channels, then a softmax over the next byte.",
    },
    "lens.text.install": {
      zh: "只有全部算完才安装新状态：一拍要么完整发生，要么完全不发生。",
      en: "Nothing becomes state until the whole tick is computed: a tick happens completely or not at all.",
    },
    "lens.note": {
      zh: "示意动画：由固定种子的演示序列按九阶段因果顺序推进，用来讲清数据流方向，不是模型实时读数；算子形状与顺序取自 taiji/ 源码（fabric.py / memory.py / organs.py）。",
      en: "Illustrative animation: a fixed-seed demo sequence advances through the nine stages in causal order to show the direction of data flow. It is not live model output; operator shapes and ordering come from the taiji/ sources (fabric.py / memory.py / organs.py).",
    },
    "lens.fallback": {
      zh: "当前环境没有可用的 WebGL，3D 视图已跳过；请切换到「结构图」。",
      en: "WebGL is unavailable here, so the 3D view is skipped; switch to “Structure map”.",
    },
    "sch.svgTitle": { zh: "态极事件图结构图", en: "Schematic of the Taiji event graph" },
    "sch.svgDesc": {
      zh: "从原始字节到动作提案的数据流：字节器官、共享加法事件总线、四个时间尺度事件群、工作缓冲滑窗、三个读出头、动作与回执回路，以及五轴零扰动生长。",
      en: "Data flow from raw bytes to action proposals: byte organ, shared additive event bus, four timescale event groups, working-buffer sliding window, three read-out heads, the action and receipt loop, and five-axis zero-perturbation growth.",
    },
    "d.bytes": { zh: "原始 UTF-8 字节", en: "Raw UTF-8 bytes" },
    "d.organ": { zh: "字节器官 · 因果卷积", en: "Byte organ · causal conv" },
    "d.patch": { zh: "4 字节 patch → 事件 u_n", en: "4-byte patch → event u_n" },
    "d.bus": {
      zh: "共享加法事件总线 d_model（每个端口都是可加项）",
      en: "Shared additive event bus d_model (every port is additive)",
    },
    "d.persist": { zh: "H / z / a 跨事件持久", en: "H / z / a persist across events" },
    "d.group": { zh: "事件群", en: "Event group" },
    "d.units": { zh: "单元 u_g · 低秩递归 r_g", en: "units u_g · low-rank recurrence r_g" },
    "d.buffer": {
      zh: "工作缓冲滑窗（近期上下文，可生长）",
      en: "Working-buffer sliding window (recent context, growable)",
    },
    "d.readout": { zh: "共同读出", en: "Common readout" },
    "d.world": { zh: "世界预测 · 有界想象", en: "World prediction & bounded imagination" },
    "d.memory": {
      zh: "证据记忆 · 岭回归 · 按来源可撤销",
      en: "Evidence memory · ridge · revocable",
    },
    "d.policy": { zh: "选项策略 · 合法掩码", en: "Option policy · legal mask" },
    "d.action": { zh: "动作提案（类型化）", en: "Typed action proposal" },
    "d.receipt": { zh: "环境真实回执", en: "Real environment receipt" },
    "d.ledger": { zh: "区间奖励账 → 策略更新", en: "Reward ledger → policy update" },
    "d.growth": {
      zh: "五轴零扰动生长：出生瞬间 Δy = 0",
      en: "Five-axis zero-perturbation growth: Δy = 0 at birth",
    },
    "d.axis.units": { zh: "单元", en: "units" },
    "d.axis.rank": { zh: "递归秩", en: "rec rank" },
    "d.axis.bus": { zh: "总线宽度", en: "bus width" },
    "d.axis.depth": { zh: "深度", en: "depth" },
    "d.axis.window": { zh: "窗口与记忆头", en: "window & heads" },
    "d.legend.core": { zh: "一次事件的必经路径", en: "Path every event takes" },
    "d.legend.growth": { zh: "按需触发的生长轴", en: "Growth axes, on demand" },
    "d.legend.loop": { zh: "收到回执后才结算", en: "Settles only on receipt" },

    /* ---- 03 原生内核 ---- */
    "ker.h2": {
      zh: "V8 的六个部件，各自实际在做什么？",
      en: "What each of V8's six parts<br>actually does",
    },
    "ker.lead": {
      zh: "下面不是概念草图，而是仓库中真实可跑的 V8 自含实现（taiji/v8/）：语料解析种子、多时间尺度事件核、混合表达平面、稳态与作用量时钟、弹性生长控制器，以及胶囊式全状态持久化。",
      en: 'This is not a sketch: it is the self-contained V8 implementation that runs in the repository (<code>taiji/v8/</code>): the corpus-analytic seed, the multi-timescale event core, the hybrid expression plane, homeostasis and the action clock, the elastic growth controller, and capsule-based full-state persistence.',
    },
    "ker.link": {
      zh: "阅读 V8 源码 ↗",
      en: "Read the V8 source <span>↗</span>",
    },
    "ker.step1": { zh: "语料解析种子", en: "Corpus-analytic seed" },
    "ker.step2": { zh: "多时间尺度事件核", en: "Multi-timescale event core" },
    "ker.step3": { zh: "混合表达平面", en: "Hybrid expression plane" },
    "ker.step4": { zh: "稳态与作用量时钟", en: "Homeostasis & action clock" },
    "ker.step5": { zh: "弹性生长与孪生生命周期", en: "Elastic growth & twin lifecycle" },
    "ker.step6": { zh: "胶囊与全状态持久化", en: "Capsule & full-state persistence" },
    "ker.source": { zh: "在 GitHub 查看 ↗", en: "View on GitHub ↗" },
    "ker.eq.h3": {
      zh: "让“在线生长”成立的两条硬底线",
      en: "The two hard floors that make online growth possible",
    },
    "ker.eq.lead": {
      zh: "V8 的控制哲学是“硬底线极少、软空间极大”：只有下面两条不可退让，其余探索参数都留给模型余地。",
      en: "V8's control philosophy is “very few hard floors, very large soft space”: only the two below are non-negotiable, everything else leaves the model room.",
    },
    "ker.eq1.h4": { zh: "INV-1：分裂与扩宽中性", en: "INV-1: split and widen neutrality" },
    "ker.eq2.code": {
      zh: "max|Δlogits| ≤ 1e-5 · max|logits| merge_dval(t=0) == 0",
      en: "max|Δlogits| ≤ 1e-5 · max|logits|\nmerge_dval(t=0) == 0",
    },
    "ker.eq3.code": {
      zh: "r_+ = r_- = r_* p_± = ½·p_* ± α·d_p W_out 对半",
      en: "r_+ = r_- = r_*\np_± = ½·p_* ± α·d_p\nW_out halved",
    },
    "ker.route3.code": {
      zh: 'op_evidence_edit(action="revoke") → 减去来源贡献 → 派生结论连带失效 → enc_rev 递增',
      en: 'op_evidence_edit(action="revoke") → subtract source contribution → derived conclusions invalidated → enc_rev increments',
    },
    "ker.eq1.p": {
      zh: "分裂（含 P 与 W_out 均对半）与总线扩宽的瞬间，输出相对变化必须落在 1e-5 量级；merge_dval(t=0) 必须为 0。这是逐事件的仪器测量，不是声明性主张——它只覆盖浮点舍入，不豁免代数误差。",
      en: "At the instant of a split (with both P and W_out halved) or a bus widening, the relative output change must stay at the 1e-5 level, and merge_dval(t=0) must be 0. This is a per-event instrument measurement, not a declarative claim — it covers floating-point rounding only and does not excuse algebraic error.",
    },
    "ker.eq2.h4": { zh: "INV-2：数值安全与可续训", en: "INV-2: numerical safety and resumability" },
    "ker.eq2.p": {
      zh: "全程零 NaN/Inf；全池修剪附带影子回滚以防遗忘；检查点完整序列化全部控制器状态（活跃孪生对、软退避计数、平台期统计、修剪账本），并有往返回归测试。",
      en: "No NaN/Inf anywhere; full-pool pruning carries a shadow rollback against forgetting; checkpoints serialise the complete controller state (active twin pairs, soft-backoff counters, plateau statistics, pruning ledger) and are covered by round-trip regression tests.",
    },
    "ker.eq3.h4": { zh: "P 侧信用反对称分裂", en: "P-side credit antisymmetric split" },
    "ker.eq3.p": {
      zh: "定理 1 指出：R 侧分裂会让两个子单元的一阶输入梯度恒等，分离力被微批噪声淹没，两代实测都锁死。V8 改为 R 侧精确克隆、读出沿滞后加权残差主方向 d_p 反对称偏移，从而在出生瞬间保持输出不变的同时打破对称。",
      en: "Theorem 1 shows that R-side splitting makes the first-order input gradients of the two children identical, so the separating force drowns in minibatch noise — measured as a lock in two generations. V8 instead clones R exactly and offsets the readout antisymmetrically along d_p, the leading direction of the lag-weighted residual, breaking symmetry while leaving the output unchanged at birth.",
    },
    "ker.call.h3": {
      zh: "从原始字节到动作提案，每一层都可核验。",
      en: "From raw bytes to action proposals,<br>every layer is verifiable.",
    },
    "ker.call.p": {
      zh: "V8 是一个自含包：其中的引擎是从谱系中提取并增强的副本，而不是从已封存的 taiji.v7 导入——V7 只作为纯端到端对照臂保留，既不提供代码路径也不提供检查点。",
      en: "V8 is a self-contained package: its engines are extracted and enhanced copies from the lineage, not imports from the sealed <code>taiji.v7</code> — V7 is kept purely as an end-to-end control arm and lends neither code paths nor checkpoints.",
    },
    "ker.call.link": { zh: "查看 V8 设计稿 ↗", en: "Read the V8 design doc <span>↗</span>" },
    "ker.route1": { zh: "一次事件", en: "One event" },
    "ker.route1.p": {
      zh: "V8 完整保留 V5 的 22 条运行时规则，经 cognitive_ports 在共享的 taiji.event_graph_v5 引擎上暴露五个算子；事件内流式缓存跨批保存，事件完成只提交一次。",
      en: "V8 keeps all 22 runtime rules of V5, exposing the five operators through cognitive_ports over the shared <code>taiji.event_graph_v5</code> engine; streaming caches live across batches inside an event and the event commits exactly once.",
    },
    "ker.route2": { zh: "一次生长", en: "One growth" },
    "ker.route2.p": {
      zh: "控制器按六轴均衡分级挑选生长轴，先做相干性探针与平台期判定，再零扰动扩宽；出生后孪生对按 merge_dval 结算，未分化可顺延或无损合并，分化成功则毕业进入全池共训。",
      en: "The controller picks a growth axis by balanced six-axis tiering, runs coherence probes and plateau detection first, then widens neutrally; afterwards twin pairs settle on merge_dval — undifferentiated pairs may defer or merge back losslessly, diverged ones graduate into the full pool for co-training.",
    },
    "ker.route3": { zh: "一次撤销", en: "One revocation" },
    "ker.route3.p": {
      zh: "撤销、覆盖与删除走三条不同路径；已撤销来源不会被重新写入，依赖它的派生结论一并失效，超出精确撤销窗口时显式降级为“不再保证精确”。",
      en: "Revocation, supersession and deletion take three different paths; a revoked source can never be written again, derived conclusions that depend on it are invalidated, and anything beyond the exact-revocation horizon is explicitly downgraded to “no longer exact”.",
    },
    "ker.map.h3": { zh: "GitHub 源码地图", en: "GitHub source map" },
    "ker.map.lead": {
      zh: "以下链接全部直指当前主线 taiji/v8 的真实源码：模型胶囊、事件核、表达平面、生长控制器、解析种子、稳态，以及训练与评测入口。设计推导见 DESIGN-TAIJI-V8。",
      en: "Every link points straight at real source of the current mainline <code>taiji/v8</code>: the model capsule, event core, expression plane, growth controller, analytic seed, homeostasis, and the training and evaluation entry points. Derivations live in DESIGN-TAIJI-V8.",
    },
    "ker.map.1": {
      zh: "TaijiEventGraphV8：胶囊式模型封装，完整状态持久化、孪生感知等权修剪、窗口尾部 EMA 解冻与跨事件对齐预测。",
      en: "TaijiEventGraphV8: the capsule model wrapper with full-state persistence, twin-aware equal-standing pruning, window-tail EMA thaw and per-event aligned cross-event prediction.",
    },
    "ker.map.2": {
      zh: "事件核：四时间尺度事件组、融合 GEMM 与 3D bmm 加速，唯一的 micro 出生是定理 1 的 P 侧信用反对称分裂。",
      en: "Event core: four timescale event groups, fused-GEMM and 3D-bmm acceleration, whose sole micro birth is the Theorem-1 P-side credit antisymmetric split.",
    },
    "ker.map.3": {
      zh: "表达平面：因果深度卷积 + Chunkwise-WY GatedDeltaNet，chunked 3D bmm、掩码缓存与零状态快速路径。",
      en: "Expression plane: causal depthwise convolution + Chunkwise-WY GatedDeltaNet with chunked 3D bmm, cached masks and zero-state fast paths.",
    },
    "ker.map.4": {
      zh: "生长控制器：六轴均衡分级、软退避冷却、孪生生命周期结算、作用量时钟与防切除死循环。",
      en: "Growth controller: balanced six-axis tiering, soft-backoff cooldown, twin lifecycle settlement, the action clock and excision-loop protection.",
    },
    "ker.map.5": {
      zh: "语料解析种子：由语料多滞后谱闭式合成未饱和初始拓扑，初始 val 4.30 bpb，显著优于随机初始化。",
      en: "Corpus-analytic seed: closed-form synthesis of an unsaturated initial topology from the corpus multi-lag spectrum, starting at val 4.30 bpb versus random initialisation.",
    },
    "ker.map.6": {
      zh: "稳态与作用量时钟：零开销 dL/dg 门控、连续 0~1 homing 校准、比例软回弹与向后兼容序列化。",
      en: "Homeostasis and action clock: zero-overhead dL/dg gating, continuous 0~1 homing calibration, proportional soft rebound and backward-compatible serialisation.",
    },
    "ker.map.7": {
      zh: "V8 Stage-1 训练主循环：R2 协议、等权修剪、在线生长触发、原子存档与指标流水。",
      en: "V8 Stage-1 training loop: the R2 protocol, equal-standing pruning, online growth triggering, atomic checkpoints and metric streams.",
    },
    "ker.map.8": {
      zh: "能力评测套件：语言 bpb、上下文精确复制、领域探针、证据检索与因果消融读数。",
      en: "Capability evaluation suite: language bpb, exact in-context copying, domain probes, evidence retrieval and causal ablation readings.",
    },
    "ker.cur.span": { zh: "当前已落位 / IMPLEMENTED", en: "Implemented today / IMPLEMENTED" },
    "ker.cur.h4": {
      zh: "V8 自含实现 · 547k 主线 · 公开权重",
      en: "Self-contained V8 · 547k mainline · public weights",
    },
    "ker.cur.p": {
      zh: "从 1.21M 语料解析种子出发，经本地 CPU（3.66M）、Colab L4（4.84M @ 260k）、Colab T4 与魔搭 Stage 3 冷却续训至 8.35M（547,217 步）：累计 50 次在线生长（覆盖 7 轴），0 轴锁定，val_v10 降至 1.7042 bpb，gap_219 复制增益升至 +0.6733。权重已作为 Latest Release 公开。",
      en: "Starting from a 1.21M corpus-analytic seed, continuing through local CPU (3.66M), Colab L4 (4.84M @ 260k), Colab T4 and ModelScope Stage 3 cooling to 8.35M (step 547,217): 50 online growths across 7 axes, 0 locked axes, val_v10 down to 1.7042 bpb, and gap_219 copy gain up to +0.6733. The weights are published as the Latest GitHub Release.",
    },
    "ker.tgt.span": { zh: "未竟目标 / RESEARCH TARGET", en: "Open target / RESEARCH TARGET" },
    "ker.tgt.h4": {
      zh: "开放对话泛化、可靠推理与跨数量级生长",
      en: "Open-domain dialogue, reliable reasoning and cross-order growth",
    },
    "ker.tgt.p": {
      zh: "8.35M 是用于研究在线结构生长与多时间尺度动力学的研究型检查点，不是可用的通用对话模型：开放域中文对话、稳定多步推理、超出 1024 字节窗口的长程泛化，以及 10M–30M+ 的跨数量级生长仍在进行中。",
      en: "The 8.35M checkpoint is a research checkpoint for studying online structural growth and multi-timescale dynamics, not a usable general chat model: open-domain Chinese dialogue, reliable multi-step reasoning, long-range generalisation beyond the 1024-byte window, and cross-order growth to 10M–30M+ are all still in progress.",
    },

    /* ---- 04 研究进展 ---- */
    "prog.h2": {
      zh: "从 1.21M 种子，到 8.35M 的在线生长。",
      en: "From a 1.21M seed<br>to 8.35M grown online.",
    },
    "prog.lead": {
      zh: "下面每个数字都来自仓库内的训练与评测记录，而不是能力宣称。V8 是一条单一连续谱系：不重启、不丢弃记忆，在持续训练中扩增异构容量。",
      en: "Every number below comes from training and evaluation records inside the repository, not from capability claims. V8 is one continuous lineage: no restarts, no discarded memory, capacity expanded during ongoing training.",
    },
    "prog.m1.t": { zh: "R1 从零自由曲线收官", en: "R1 from-zero free curve closed" },
    "prog.m1.p": {
      zh: "V8 先在完全从零的条件下跑满 58,081 步收于 val = 1.3377 / bpb = 1.9298，参数量 6.72M，比 V7 R3 同口径少约 27%。",
      en: "V8 first ran a fully from-zero curve to step 58,081, closing at val = 1.3377 / bpb = 1.9298 with 6.72M parameters — about 27% fewer than V7 R3 on the same footing.",
    },
    "prog.m1.i1": {
      zh: "58,081 步 · 6.72M 参数",
      en: "step 58,081 · 6.72M parameters",
    },
    "prog.m1.i2": { zh: "val = 1.3377 / bpb = 1.9298", en: "val = 1.3377 / bpb = 1.9298" },
    "prog.m1.i3": { zh: "同口径比 V7 R3 少约 27% 参数", en: "about 27% fewer parameters than V7 R3" },
    "prog.m2.t": { zh: "语料解析种子与本地纵向突破", en: "Corpus-analytic seed and local vertical breakthrough" },
    "prog.m2.p": {
      zh: "改用语料直构的解析种子（1.21M，初始 val 4.30 bpb）后，本地零泄漏 v9_clean 一路跑满 R4，在 231,845 步长到 3.66M，val_v9_clean = 1.7935 bpb。",
      en: "Switching to a corpus-direct analytic seed (1.21M, initial val 4.30 bpb), the local zero-leakage v9_clean run went through R4, reaching 3.66M at step 231,845 with val_v9_clean = 1.7935 bpb.",
    },
    "prog.m2.i1": {
      zh: "1.21M → 3.66M @ 231,845 步",
      en: "1.21M → 3.66M @ step 231,845",
    },
    "prog.m2.i2": {
      zh: "val_v9_clean = 1.7935 bpb",
      en: "val_v9_clean = 1.7935 bpb",
    },
    "prog.m2.i3": {
      zh: "4 线程 CPU 吞吐无损加速 +41.0%~43.0%",
      en: "lossless throughput gain +41.0%~43.0% on 4 CPU threads",
    },
    "prog.m3.t": {
      zh: "Colab L4 续训与 260k 里程碑",
      en: "Colab L4 continuation and the 260k milestone",
    },
    "prog.m3.p": {
      zh: "交接加固后上 Colab L4（B=64, L=1024, bf16+tf32），切入去重的 v10 课程语料自然触发 3 轴有效生长：总线 160→192、单元 176→182 全分化毕业、窗口 64→96，0 罚分 0 锁轴。",
      en: "After handover hardening the run moved to Colab L4 (B=64, L=1024, bf16+tf32) on the deduplicated v10 curriculum, naturally triggering three effective growths: bus 160→192, units 176→182 fully differentiated, window 64→96 — 0 penalties, 0 axis locks.",
    },
    "prog.m3.i1": {
      zh: "4.84M @ 260,160 步（best_v8.pt）",
      en: "4.84M @ step 260,160 (best_v8.pt)",
    },
    "prog.m3.i2": {
      zh: "val_v10：零样本 2.1286 → 1.8244 bpb",
      en: "val_v10: zero-shot 2.1286 → 1.8244 bpb",
    },
    "prog.m3.i3": {
      zh: "182/182 单元未饱和 · mean tanh′ = 0.802–0.882",
      en: "182/182 units unsaturated · mean tanh′ = 0.802–0.882",
    },
    "prog.m4.tag": { zh: "因果消融", en: "Causal ablation" },
    "prog.m4.t": { zh: "新长出的结构，真的在承重", en: "The newly grown structure really carries load" },
    "prog.m4.p": {
      zh: "对 best_v8.pt 做逐项消融：置零新长出的第 6 个总线头，val_v10 恶化 +0.2642；置零第 4 层表达层恶化 +0.4567；截断新扩出的窗口尾部，gap_147 复制增益由 +0.6866 骤降至 +0.1952（−71.6%）。",
      en: "Ablating best_v8.pt term by term: zeroing the newly grown 6th bus head worsens val_v10 by +0.2642; zeroing the 4th expression layer worsens it by +0.4567; truncating the newly widened window tail collapses the gap_147 copy gain from +0.6866 to +0.1952 (−71.6%).",
    },
    "prog.m4.i1": {
      zh: "bus_head[5] → 0：val_v10 +0.2642 · val_v9_clean +0.2195",
      en: "bus_head[5] → 0: val_v10 +0.2642 · val_v9_clean +0.2195",
    },
    "prog.m4.i2": {
      zh: "expr_layer[3] → 0：val_v10 +0.4567",
      en: "expr_layer[3] → 0: val_v10 +0.4567",
    },
    "prog.m4.i3": {
      zh: "serial_stage[3] 双向扰动均变差：+0.0364 / +0.1051",
      en: "serial_stage[3] worsens under both perturbations: +0.0364 / +0.1051",
    },
    "prog.m5.t": {
      zh: "547k 里程碑与 8.35M 公开权重",
      en: "547k milestone and 8.35M public weights",
    },
    "prog.m5.p": {
      zh: "延续同一谱系完成 Colab T4（v12.1 均衡中文续训）与魔搭 A10/ROCm Stage 3 冷却，累计完成 50 次在线结构生长（覆盖 7 轴，0 轴锁定）：总线 224、单元 202、表达层 5、串行阶段 5、工作记忆窗口 128。",
      en: "Continuing the same lineage through Colab T4 (v12.1 balanced Chinese continuation) and ModelScope A10/ROCm Stage 3 cooling reached 50 online structural growths across 7 axes with 0 locked axes: bus 224, units 202, expression layers 5, serial stages 5, and working-memory window 128.",
    },
    "prog.m5.i1": {
      zh: "8.35M @ 547,217 步（v8-547k-8.35m Release）",
      en: "8.35M @ step 547,217 (v8-547k-8.35m Release)",
    },
    "prog.m5.i2": {
      zh: "val_primary(v12.1) = 1.8218 · val_v10 = 1.7042 bpb",
      en: "val_primary(v12.1) = 1.8218 · val_v10 = 1.7042 bpb",
    },
    "prog.m5.i3": {
      zh: "gap_75 +0.8375 · gap_147 +0.7035 · gap_219 +0.6733",
      en: "gap_75 +0.8375 · gap_147 +0.7035 · gap_219 +0.6733",
    },
    "prog.note": {
      zh: "口径说明：以上为仓库 2026-12 的记录。生长收益目前只在语言建模损失与上下文复制上被确认，它证明的是“结构可以在线零扰动地长出来并真正承重”，不等于模型能力发生了可外推的跃升。",
      en: "Scope note: all of the above is recorded as of 2026-12. The growth benefit is confirmed only on language-modelling loss and in-context copying; it shows that structure can grow online with zero perturbation and really carry load, not that model capability made an extrapolatable leap.",
    },

    /* ---- 05 22 条合同 ---- */
    "con.h2": { zh: "22 条合同，让「能跑」可被审计。", en: "22 contracts that make<br>“it runs” auditable." },
    "con.lead": {
      zh: "V8 完整保留了 V5 冻结的 22 条计算图与执行规则，其中 5 项被标为高优红线。它们经 cognitive_ports 在共享的 taiji.event_graph_v5 引擎上逐条兑现，并由独立的 live-wiring 审计测试逐条覆盖。",
      en: "V8 keeps all 22 computation-graph and execution rules frozen in V5, five of them marked as high-priority red lines. They are honoured one by one through <code>cognitive_ports</code> over the shared <code>taiji.event_graph_v5</code> engine, and an independent live-wiring audit test covers them one by one.",
    },
    "con.note": {
      zh: "本区块由脚本渲染；完整原文见仓库 plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md 的 §41.16。",
      en: "This block is rendered by script; the full original text is §41.16 of <code>plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md</code> in the repository.",
    },

    /* ---- 06 研究愿景 ---- */
    "vis.marker": { zh: "06研究愿景 / VISION", en: "<span>06</span>Research vision / VISION" },
    "vis.h2": {
      zh: "今天的智能，常常困在此刻。我们想给它一条连续的时间线。",
      en: "Today's intelligence is stuck in the moment.<br>We want to give it a <em>continuous timeline.</em>",
    },
    "vis.p1": {
      zh: "真正的学习不只发生在训练结束之前。它也应该发生在每一次观察、每一个选择、每一个结果之后——这要求模型把时间当作外部给定的量，把“记住”与“撤销”都当作可执行的运算，而不是把历史重新塞进上下文窗口。",
      en: "Real learning does not only happen before training ends. It should also happen after every observation, every choice and every outcome — which requires the model to treat time as externally given, and to treat “remembering” and “revoking” as executable operations rather than re-stuffing history into a context window.",
    },
    "vis.p2": {
      zh: "态极探索三件事：内部状态如何跨越交互延续，行动后果如何回到学习，以及结构如何在保留旧能力的前提下生长。这不是一次无依据的能力承诺，而是一条正在被实现、被读数检验、也被明确标注边界的研究路线。",
      en: "Taiji explores three things: how internal state persists across interactions, how the consequences of action return to learning, and how structure can grow while preserving old abilities. This is not an unfounded capability promise; it is a research line being implemented, checked against readings, and explicitly bounded.",
    },

    /* ---- 07 认知架构 ---- */
    "arch.h2": { zh: "一个闭环，而非一串孤立模块。", en: "One loop, not a row of isolated modules." },
    "arch.lead": {
      zh: "认知不是单向流水线。观察改变状态，记忆提供上下文，推理形成选择，行动带来新反馈——循环由此继续。点击左侧，查看每个环节在 V8 里对应的真实机制。",
      en: "Cognition is not a one-way pipeline. Observation changes state, memory supplies context, reasoning forms a choice, action brings new feedback — and the loop continues. Pick a stage on the left to see the real mechanism behind it in V8.",
    },
    "arch.tab1": { zh: "感知与状态", en: "Perception & state" },
    "arch.tab2": { zh: "记忆体系", en: "Memory system" },
    "arch.tab3": { zh: "推理与规划", en: "Reasoning & planning" },
    "arch.tab4": { zh: "行动与学习", en: "Action & learning" },
    "arch.p1.h3": {
      zh: "把新的观察，放进正在延续的内部状态。",
      en: "Fold new observations into a state that is already continuing.",
    },
    "arch.p1.p": {
      zh: "一次观察就是一次事件：字节器官把 4 字节 patch 聚合成 u_n，事件跳变把它接到四个时间尺度的事件群上，工作缓冲滑窗提供可扩展的近期上下文。观察时间与到达时间分开记录，迟到事件按快照确定性回放，超出容差则降级为重新核验。",
      en: "One observation is one event: the byte organ aggregates 4-byte patches into u_n, the event jump attaches it to the four timescale event groups, and the working-buffer sliding window supplies an expandable recent context. Observed time and arrival time are recorded separately; late events replay deterministically from snapshots, and anything beyond tolerance is downgraded to re-verification.",
    },
    "arch.p1.s1": { zh: "环境观察", en: "Observation" },
    "arch.p1.s2": { zh: "字节器官与 patch", en: "Byte organ & patch" },
    "arch.p1.s3": { zh: "事件跳变与衰减", en: "Event jump & decay" },
    "arch.p1.cap": {
      zh: "机制：op_event_jump · op_flow · 工作缓冲滑窗 · 迟到与跨时钟域调度",
      en: "Mechanisms: op_event_jump · op_flow · working-buffer window · late and cross-clock-domain scheduling",
    },
    "arch.p2.h3": {
      zh: "记住经历，也提取经历背后的知识。",
      en: "Remember the experience, and extract the knowledge behind it.",
    },
    "arch.p2.p": {
      zh: "记忆不是一个大矩阵：每条记录以可减除的来源贡献进入岭回归充分统计，查询只汇总被授权的作用域桶；可学习的对象槽持续绑定实体与关系，身份熵超阈时显式标记“不确定”；模型自己推导的结论单独存放，依赖被撤销时连带失效。",
      en: "Memory is not one big matrix: every record enters ridge sufficient statistics as a removable per-source contribution, and queries only aggregate authorised scope buckets; learnable object slots keep binding entities and relations, flagging uncertainty when identity entropy exceeds a threshold; conclusions the model derives itself are stored separately and invalidated when their dependencies are revoked.",
    },
    "arch.p2.s1": { zh: "按来源写入贡献", en: "Write contribution per source" },
    "arch.p2.s2": { zh: "授权作用域查询", en: "Query authorised scopes" },
    "arch.p2.s3": { zh: "撤销 / 覆盖 / 删除", en: "Revoke / supersede / delete" },
    "arch.p2.cap": {
      zh: "机制：op_evidence_edit · 对象槽绑定 · 派生结论存储 · 内存预算与精确撤销窗口",
      en: "Mechanisms: op_evidence_edit · object slot binding · derived conclusion store · memory budget and exact revocation horizon",
    },
    "arch.p3.h3": {
      zh: "按任务、不确定性与资源，选择计算路径。",
      en: "Choose the computation path by task, uncertainty and budget.",
    },
    "arch.p3.p": {
      zh: "世界头先给出对当前观察的预测与误差基准，有界想象在预算内向前推演；目标树维护父子目标、重试上限与级联取消，并严格区分“模型认为完成”与“环境确认完成”；策略在合法活动集合里选一个选项，并决定投入多少工作微步。",
      en: "The world head first gives a prediction and error baseline for the current observation, and bounded imagination rolls forward within budget; the goal tree maintains parent and child goals, retry limits and cascading cancellation, strictly separating “the model believes it is done” from “the environment confirmed it”; the policy picks one option from the legal activity set and decides how many work micro-steps to spend.",
    },
    "arch.p3.s1": { zh: "状态与记忆", en: "State & memory" },
    "arch.p3.s2": { zh: "世界预测与有界想象", en: "World prediction & bounded imagination" },
    "arch.p3.s3": { zh: "选项与计算预算", en: "Option & compute budget" },
    "arch.p3.cap": {
      zh: "机制：世界预测头 · 有界想象 · 目标树 · 学习式选项策略",
      en: "Mechanisms: world prediction heads · bounded imagination · goal tree · learned option policy",
    },
    "arch.p4.h3": {
      zh: "让行动的后果，真正回到学习之中。",
      en: "Let the consequences of action actually reach learning.",
    },
    "arch.p4.p": {
      zh: "动作以类型化提案交付执行器（工具名、参数、单位、对象引用、前置/完成/中止条件）；当合法掩码全为假时禁止对全 −inf 做 softmax，显式退回等待、核验或拒绝。回报严格绑定唯一时间区间，迟到回执只修补原区间；策略链版本一变，旧轨迹即不可用于 on-policy 更新。",
      en: "Actions are delivered to the executor as typed proposals (tool name, arguments, units, object references, preconditions and done/abort conditions); when the legal mask is all false, softmax over all −inf is forbidden and the model falls back explicitly to wait, verify or refuse. Rewards are bound to a single time interval and late receipts only patch that interval; the moment the policy-chain revision changes, old trajectories can no longer be used for on-policy updates.",
    },
    "arch.p4.s1": { zh: "类型化动作提案", en: "Typed action proposal" },
    "arch.p4.s2": { zh: "真实回执与区间归属", en: "Real receipt & interval attribution" },
    "arch.p4.s3": { zh: "结算与策略更新", en: "Settlement & policy update" },
    "arch.p4.cap": {
      zh: "机制：类型化动作 · 合法掩码安全出口 · 区间奖励账 · 策略链版本冻结",
      en: "Mechanisms: typed actions · all-illegal safety exit · interval reward ledger · policy-chain revision freezing",
    },

    /* ---- 08 记忆四分工 ---- */
    "mem.h2": {
      zh: "记忆不是一种能力，而是四种不同的分工。",
      en: "Memory is not one ability but four different jobs.",
    },
    "mem.lead": {
      zh: "从眼前任务到长期技能，每种记忆都有自己的时间尺度与用途。在 V8 里，它们不是四段描述，而是四套各自可审计的机制。",
      en: "From the task at hand to long-term skill, each memory has its own timescale and purpose. In V8 they are not four descriptions but four separately auditable mechanisms.",
    },
    "mem.c1.h3": { zh: "工作记忆", en: "Working memory" },
    "mem.c1.p": {
      zh: "由工作缓冲滑窗注意力承载：窗口长度本身是一个可生长的轴，跨事件保留近期上下文。",
      en: "Carried by working-buffer sliding-window attention: the window length is itself a growable axis, keeping recent context across events.",
    },
    "mem.c2.h3": { zh: "情景记忆", en: "Episodic memory" },
    "mem.c2.p": {
      zh: "每条经历以“来源贡献”单独记账，因此可以按记录撤销、覆盖或删除，而不是整段历史一起遗忘。",
      en: "Every experience is booked as its own per-source contribution, so it can be revoked, superseded or deleted record by record instead of forgetting a whole stretch of history.",
    },
    "mem.c3.h3": { zh: "语义记忆", en: "Semantic memory" },
    "mem.c3.p": {
      zh: "岭回归充分统计把多次经历压缩成可查询的关联，可学习的对象槽负责把实体与关系绑定在一起。",
      en: "Ridge sufficient statistics compress many experiences into queryable associations, while learnable object slots bind entities to relations.",
    },
    "mem.c4.h3": { zh: "程序记忆", en: "Procedural memory" },
    "mem.c4.p": {
      zh: "策略链版本与生长出来的结构一起构成技能：结构一变版本即递增，旧轨迹不会被拿去更新新策略。",
      en: "Policy-chain revisions and grown structure together form skill: change the structure and the revision increments, so old trajectories are never used to update the new policy.",
    },

    /* ---- 09 生态 ---- */
    "eco.h2": {
      zh: "认知、承载与交互，各自清晰，共同生长。",
      en: "Cognition, hosting and interaction — distinct, growing together.",
    },
    "eco.b1": { zh: "研究内核", en: "Research core" },
    "eco.c1.p": {
      zh: "负责学习型表征、状态、记忆、目标、推理与行动选择，并把结构变化纳入同一套合同。",
      en: "Owns learned representations, state, memory, goals, reasoning and action selection, and folds structural change into the same set of contracts.",
    },
    "eco.c1.i1": { zh: "事件图 V8 与 22 条合同", en: "Event graph V8 and 22 contracts" },
    "eco.c1.i2": { zh: "V7 封存为端到端对照臂", en: "V7 sealed as an end-to-end control arm" },
    "eco.b2": { zh: "工程底座", en: "Engineering base" },
    "eco.c2.p": {
      zh: "为认知机制提供可持续运行、可测量、可恢复的工程承载。",
      en: "Provides engineering hosting that keeps cognitive mechanisms running, measurable and recoverable.",
    },
    "eco.c2.i1": { zh: "进程、设备、数据集与课程语料", en: "Processes, devices, datasets and curriculum corpora" },
    "eco.c2.i2": { zh: "实验、checkpoint 谱系与原子存档", en: "Experiments, checkpoint lineage and atomic saves" },
    "eco.c2.i3": { zh: "API、环境适配与安全门", en: "APIs, environment adapters and security gates" },
    "eco.b3": { zh: "产品界面", en: "Product surface" },
    "eco.c3.p": {
      zh: "把研究能力连接到真实使用场景，承载 Web 与桌面交互。",
      en: "Connects research capability to real use, hosting web and desktop interaction.",
    },
    "eco.c3.i1": { zh: "Web 与桌面客户端", en: "Web and desktop clients" },
    "eco.c3.i2": { zh: "交互界面与工作区", en: "Interaction surfaces and workspaces" },
    "eco.c3.i3": { zh: "产品打包与分发", en: "Product packaging and distribution" },
    "eco.note": {
      zh: "工程纪律同样是研究的一部分：架构边界由 AST 级契约测试强制，静态门禁与原生验证门在每次提交时重跑。2026-12-10 的本机全量审计中，548 个模块导入零失败，9 个原生验证门全部通过。",
      en: "Engineering discipline is part of the research: architecture boundaries are enforced by AST-level contract tests, and static gates and native verification gates re-run on every commit. In the 2026-12-10 local full audit, 548 modules imported with zero failures and all 9 native verification gates passed.",
    },

    /* ---- 10 诚实边界 ---- */
    "bnd.h2": { zh: "研究原型，而非完成时。", en: "A research prototype, not a finished product." },
    "bnd.lead": {
      zh: "清晰的边界不是退让，而是可靠研究的起点。Seed 将架构目标、当前实现与实验结论分开描述。",
      en: "A clear boundary is not a retreat; it is where reliable research starts. Seed describes architecture goals, current implementation and experimental conclusions separately.",
    },
    "bnd.1.s": { zh: "被证明的是“能长且承重”，不是“变强”", en: "What is proven is “it grows and carries load”, not “it got stronger”" },
    "bnd.1.p": {
      zh: "260k 的在线生长与逐项消融证明：新长出的总线头、表达层与窗口尾部都在真实承重，置零它们会让验证损失与复制增益显著恶化。它不构成能力跃升的证据，也不代表多轴生长在更大规模上必然有效。",
      en: "The 260k online growth and the term-by-term ablation show that the newly grown bus head, expression layer and window tail all really carry load — zeroing them significantly worsens validation loss and copy gain. It is not evidence of a capability leap, and it does not mean multi-axis growth necessarily works at larger scale.",
    },
    "bnd.2.s": { zh: "8.35M 不是通用对话模型", en: "The 8.35M checkpoint is not a general chat model" },
    "bnd.2.p": {
      zh: "它是用于研究在线结构生长与多时间尺度动力学的研究型检查点：开放域中文对话、稳定多步推理、超出 1024 字节窗口的长程泛化，以及 10M–30M+ 的跨数量级生长都仍在进行中。",
      en: "It is a research checkpoint for studying online structural growth and multi-timescale dynamics: open-domain Chinese dialogue, reliable multi-step reasoning, long-range generalisation beyond the 1024-byte window, and cross-order growth to 10M–30M+ are all still in progress.",
    },
    "bnd.3.s": { zh: "一次真实的失败也被完整记录", en: "A real failure is recorded in full too" },
    "bnd.3.p": {
      zh: "在 260k 基础上做 6,056 步 Route A 隔离微调：混入约 10% 干净代码把 python_code 探针压低 0.4540 bpb，但重复摄入模板化合成算术题导致 math_logic 由 1.4821 恶化到 2.0205，并让 val_v10 由 1.8244 回升到 1.8804。主线因此回退至 260k，并在 v11 长训语料中清除模板化算术数据。",
      en: "A 6,056-step Route A isolated fine-tune on top of 260k lowered the python_code probe by 0.4540 bpb with about 10% clean code mixed in, but repeated ingestion of templated synthetic arithmetic pushed math_logic from 1.4821 to 2.0205 and raised val_v10 from 1.8244 back to 1.8804. The mainline therefore rolled back to 260k and removed templated arithmetic from the v11 long-run corpus.",
    },
    "bnd.4.s": {
      zh: "世界事实不可逆，模型不能假装回滚",
      en: "World facts are irreversible; the model cannot pretend to roll back",
    },
    "bnd.4.p": {
      zh: "台账禁止对已执行的外部动作做伪回滚，迟到与超窗事件显式降级为重新核验；所有能力表述以实际源码与可复现读数为准。",
      en: "The ledger forbids pseudo-rollback of executed external actions, and late or out-of-window events are explicitly downgraded to re-verification; every capability statement is backed by actual source and reproducible readings.",
    },

    /* ---- 11 快速开始 ---- */
    "start.h2": {
      zh: "下载公开权重，一分钟复现评测。",
      en: "Download the public weights,<br><em>and reproduce the evaluation in a minute.</em>",
    },
    "start.p": {
      zh: "8.35M 的 best_v8.pt 已作为 GitHub Release 公开（90.09 MiB / 94.46 MB），无需私有训练语料即可在 CPU 上跑内置的复制增益、领域探针、证据检索与字节级生成评测。",
      en: "The 8.35M <code>best_v8.pt</code> is published as a GitHub Release (90.09 MiB / 94.46 MB); no private training corpus is needed to run the built-in copy-gain, domain-probe, evidence-retrieval and byte-level generation evaluation on CPU.",
    },
    "start.copy": { zh: "复制代码", en: "Copy code" },
    "manual.start.code": {
      zh: "torch taiji.v8 TaijiEventGraphV8 ck = torch.load(, map_location=, weights_only=) model = TaijiEventGraphV8.from_capsule(ck[], device=).eval() print(model.topology_summary()) # 8.35M @ 547,217：bus 224 / units 202 / window 128",
      en: 'import torch\nfrom taiji.v8 import TaijiEventGraphV8\n\nck = torch.load("data/v8_stage1_ms_s3_cool/best_v8.pt",\n                map_location="cpu", weights_only=False)\nmodel = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu").eval()\nprint(model.topology_summary())\n# 8.35M @ 547,217: bus 224 / units 202 / window 128',
    },
    "start.note": {
      zh: "需要 Python 3.12+ 与 PyTorch；权重从 v8-547k-8.35m Release 下载，语料不随 Git 分发。示例展示模型加载与拓扑摘要，不构成开放对话能力签署。",
      en: "Requires Python 3.12+ and PyTorch; weights come from the v8-547k-8.35m Release and corpora are not distributed with Git. The example shows model loading and the topology summary; it is not a sign-off on open-domain dialogue.",
    },
  },

  kernel: {
    zh: [
      {
        method: "create_v8_analytic_seeded_model(cfg, spec, device=\"cpu\")",
        stage: "STEP 01 / CORPUS-ANALYTIC SEED",
        title: "在 step 0 之前，先用语料本身构造一个未饱和的起点",
        description:
          "V8 不从随机初始化开始：analytic_seed 纯前向、闭式地由语料多滞后谱直接合成初始拓扑与数据初始化，得到结构化、良条件、未饱和的起始模型。实测初始验证损失 4.30 bpb，显著低于随机初始化的 8.07 bpb。",
        code: "# step 0 之前：语料多滞后谱 → 拓扑规格 → 闭式初始化\nspec = derive_v8_corpus_topology(corpus_path, cfg)\nmodel = create_v8_analytic_seeded_model(cfg, spec, device=\"cpu\")\n# 初始 val = 4.30 bpb（随机初始化为 8.07 bpb）",
        facts: ["step 0 之前完成", "纯前向闭式初始化", "4.30 bpb vs 随机 8.07"],
        source: "taiji/v8/analytic_seed.py",
      },
      {
        method: "V7EventGraphCore(n_groups, d_model, taus, u_per_group, rec_rank)",
        stage: "STEP 02 / MULTI-TIMESCALE EVENT CORE",
        title: "四个连续时间事件组，状态跨事件持续存在",
        description:
          "事件核按时间常数分层（τ = 0.1 / 1 / 10 / 100），每组单元持有跨事件持久的隐态。V8 砍掉了 V7 的 micro-birth 补丁链，只保留定理 1 的 P 侧信用反对称分裂作为唯一 micro 出生：R 侧精确克隆，读出对半并沿 d_p 反对称偏移，W_out 同步对半。",
        code: "# taus = [0.1, 1.0, 10.0, 100.0]；每组 u_per_group 个单元\ncore = V7EventGraphCore(n_groups=4, d_model=cfg.d_model, taus=taus,\n                        u_per_group=cfg.u_per_group, rec_rank=cfg.rec_rank)\n# 唯一 micro 出生：p_+- = 1/2 p_* +- alpha d_p，R 侧精确克隆，W_out 对半",
        facts: ["τ ∈ {0.1, 1, 10, 100}", "跨事件持久状态", "唯一 micro 出生 = P 侧分裂"],
        source: "taiji/v8/event_core.py",
      },
      {
        method: "CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet",
        stage: "STEP 03 / HYBRID EXPRESSION PLANE",
        title: "因果深度卷积接 GatedDeltaNet 的混合表达平面",
        description:
          "表达平面沿用 V7 实证最优的组合：因果深度卷积先做局部字节结构建模，再由 Head-blocked 的 Chunkwise-WY GatedDeltaNet 递归配合跨事件注意力。chunked 3D bmm 与掩码缓存带来无损吞吐加速，4 线程 CPU 实测提升 41.0%–43.0%。",
        code: "# 因果深度卷积：局部字节结构（expand_bus_ / shrink_bus_ 零扰动扩宽）\nh = self.conv.forward_seq(byte_emb)\n# Chunkwise-WY GatedDeltaNet：跨事件递归表达\nout = self.gdn.forward_chunked(h, state)   # chunked 3D bmm + 掩码缓存",
        facts: ["因果深度卷积", "Chunkwise-WY GatedDeltaNet", "吞吐 +41.0%~43.0%"],
        source: "taiji/v8/expr_plane.py",
      },
      {
        method: "gate_bank.settle(dL_dg, eval_fn) / lambda_clock.advance(eta_eff)",
        stage: "STEP 04 / HOMEOSTASIS & ACTION CLOCK",
        title: "用累计优化作用量，统一调度生长、剪枝与评测",
        description:
          "稳态门是零额外开销的 dL/dg 门控，不引入新的损失项；校准从离散阶梯升级为 0~1 连续的 homing 割线/二分收敛，需要恢复时按比例软回弹。作用量时钟以 Λ = Σ η_eff 计量“已经投入的优化量”，生长、剪枝与评测都按它排布，而不是按墙钟时间。",
        code: "# 零开销稳态门：直接读 dL/dg，收敛到任意连续 g* ∈ (0,1)\ngate = self.gate_bank.settle(dL_dg, eval_fn)\n# 作用量时钟：Λ = Σ η_eff，统一调度生长 / 剪枝 / 评测\nclock = self.lambda_clock.advance(eta_eff)",
        facts: ["零开销 dL/dg 门控", "连续 0~1 homing 校准", "Λ = Σ η_eff 作用量时钟"],
        source: "taiji/v8/homeostasis.py",
      },
      {
        method: "V8GrowthController.grow_bus_dim / settle_twin / prune_equal_standing",
        stage: "STEP 05 / ELASTIC GROWTH & TWIN LIFECYCLE",
        title: "生长是软的：宽进、延期、毕业共训，而不是一次定生死",
        description:
          "V8 取消了“失败一次就永久锁轴”的硬规则，改为软退避冷却加宏观主动让位。孪生对按 merge_dval 结算：未分化可顺延最多 2 窗，仍未分化则无损合并回收；分化成功则毕业进入全池，与老单元长期平权共训。出生方向用广义 Rayleigh 商右白化避开已拥挤的读出子空间。",
        code: "# 六轴均衡分级：expr / serial / bus / window / evidence_head / cog_dim\nctrl.grow_bus_dim(160, 192)          # 零扰动扩宽，Δlogits ≤ 1e-5·max|logits|\nverdict = ctrl.settle_twin(pair)     # merge_dval < -ε → keep；未分化 → defer → graduate_neutral\nctrl.prune_equal_standing(scores)    # 影子回滚防遗忘",
        facts: ["六轴均衡分级", "软退避冷却不锁轴", "孪生 defer → 毕业共训"],
        source: "taiji/v8/growth_controller.py",
      },
      {
        method: 'TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")',
        stage: "STEP 06 / CAPSULE & FULL-STATE PERSISTENCE",
        title: "检查点保存的不只是权重，而是全部控制器状态",
        description:
          "模型以胶囊形式整体存取：拓扑、参数、活跃孪生对注册表、软冷却计数、平台期统计与全池修剪账本全部序列化（INV-2）。恢复后可直接续训，优化器状态与生长节拍保持连续；窗口尾部按 EMA 逐步解冻，避免扩窗瞬间的读数跳变。",
        code: "ck = torch.load(\"best_v8.pt\", map_location=\"cpu\", weights_only=False)\nmodel = TaijiEventGraphV8.from_capsule(ck[\"capsule\"], device=\"cpu\").eval()\nprint(model.topology_summary())   # 8.35M @ 547,217：bus 224 / units 202 / window 128",
        facts: ["胶囊整体存取", "含孪生与冷却状态", "恢复后可直接续训"],
        source: "taiji/v8/model.py",
      },
    ],
    en: [
      {
        method: "create_v8_analytic_seeded_model(cfg, spec, device=\"cpu\")",
        stage: "STEP 01 / CORPUS-ANALYTIC SEED",
        title: "Before step 0, the corpus itself builds an unsaturated starting point",
        description:
          "V8 does not start from random initialisation: analytic_seed synthesises the initial topology and data initialisation in closed form, forward-only, straight from the corpus multi-lag spectrum, yielding a structured, well-conditioned, unsaturated start. Measured initial validation loss is 4.30 bpb, far below the 8.07 bpb of random initialisation.",
        code: "# before step 0: corpus multi-lag spectrum → topology spec → closed-form init\nspec = derive_v8_corpus_topology(corpus_path, cfg)\nmodel = create_v8_analytic_seeded_model(cfg, spec, device=\"cpu\")\n# initial val = 4.30 bpb (random initialisation gives 8.07 bpb)",
        facts: ["done before step 0", "forward-only closed form", "4.30 bpb vs random 8.07"],
        source: "taiji/v8/analytic_seed.py",
      },
      {
        method: "V7EventGraphCore(n_groups, d_model, taus, u_per_group, rec_rank)",
        stage: "STEP 02 / MULTI-TIMESCALE EVENT CORE",
        title: "Four continuous-time event groups, with state that persists across events",
        description:
          "The event core is banded by time constant (τ = 0.1 / 1 / 10 / 100), and units in each group hold hidden state that persists across events. V8 drops V7's micro-birth patch chain and keeps only the Theorem-1 P-side credit antisymmetric split as the sole micro birth: R cloned exactly, readout halved and offset antisymmetrically along d_p, W_out halved in step.",
        code: "# taus = [0.1, 1.0, 10.0, 100.0]; u_per_group units per group\ncore = V7EventGraphCore(n_groups=4, d_model=cfg.d_model, taus=taus,\n                        u_per_group=cfg.u_per_group, rec_rank=cfg.rec_rank)\n# sole micro birth: p_+- = 1/2 p_* +- alpha d_p, R cloned exactly, W_out halved",
        facts: ["τ ∈ {0.1, 1, 10, 100}", "state persists across events", "sole micro birth = P-side split"],
        source: "taiji/v8/event_core.py",
      },
      {
        method: "CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet",
        stage: "STEP 03 / HYBRID EXPRESSION PLANE",
        title: "A hybrid expression plane: causal depthwise convolution into GatedDeltaNet",
        description:
          "The expression plane keeps the combination V7 measured as best: a causal depthwise convolution models local byte structure first, then a head-blocked Chunkwise-WY GatedDeltaNet recurrence with cross-event attention carries it forward. Chunked 3D bmm and cached masks give lossless throughput gains, measured at +41.0%–43.0% on 4 CPU threads.",
        code: "# causal depthwise convolution: local byte structure (expand_bus_ / shrink_bus_ widen neutrally)\nh = self.conv.forward_seq(byte_emb)\n# Chunkwise-WY GatedDeltaNet: cross-event recurrent expression\nout = self.gdn.forward_chunked(h, state)   # chunked 3D bmm + cached masks",
        facts: ["causal depthwise conv", "Chunkwise-WY GatedDeltaNet", "throughput +41.0%~43.0%"],
        source: "taiji/v8/expr_plane.py",
      },
      {
        method: "gate_bank.settle(dL_dg, eval_fn) / lambda_clock.advance(eta_eff)",
        stage: "STEP 04 / HOMEOSTASIS & ACTION CLOCK",
        title: "One cumulative optimisation action schedules growth, pruning and evaluation",
        description:
          "The homeostatic gate is a zero-overhead dL/dg gate that adds no new loss term; calibration moved from discrete steps to a continuous 0~1 homing secant/bisection search, with proportional soft rebound when recovery is needed. The action clock measures optimisation already invested as Λ = Σ η_eff, and growth, pruning and evaluation are scheduled by it rather than by wall-clock time.",
        code: "# zero-overhead homeostatic gate: read dL/dg, converge to any continuous g* ∈ (0,1)\ngate = self.gate_bank.settle(dL_dg, eval_fn)\n# action clock: Λ = Σ η_eff schedules growth / pruning / evaluation\nclock = self.lambda_clock.advance(eta_eff)",
        facts: ["zero-overhead dL/dg gate", "continuous 0~1 homing calibration", "Λ = Σ η_eff action clock"],
        source: "taiji/v8/homeostasis.py",
      },
      {
        method: "V8GrowthController.grow_bus_dim / settle_twin / prune_equal_standing",
        stage: "STEP 05 / ELASTIC GROWTH & TWIN LIFECYCLE",
        title: "Growth is soft: wide admission, deferral and graduating co-training",
        description:
          "V8 removed the hard rule that one failure permanently locks an axis, replacing it with soft backoff cooling plus macro-axis yielding. Twin pairs settle on merge_dval: an undifferentiated pair may defer up to 2 windows, and if it still has not diverged it is merged back losslessly; a diverged pair graduates into the full pool and co-trains on equal standing with old units. Birth directions use a generalised Rayleigh right-whitening to avoid crowded readout subspaces.",
        code: "# balanced 6-axis tiering: expr / serial / bus / window / evidence_head / cog_dim\nctrl.grow_bus_dim(160, 192)          # neutral widening, Δlogits ≤ 1e-5·max|logits|\nverdict = ctrl.settle_twin(pair)     # merge_dval < -ε → keep; undifferentiated → defer → graduate_neutral\nctrl.prune_equal_standing(scores)    # shadow rollback against forgetting",
        facts: ["balanced 6-axis tiering", "soft backoff, no axis lock", "twin defer → graduating co-training"],
        source: "taiji/v8/growth_controller.py",
      },
      {
        method: 'TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")',
        stage: "STEP 06 / CAPSULE & FULL-STATE PERSISTENCE",
        title: "A checkpoint stores far more than weights: the whole controller state",
        description:
          "The model is stored and restored as one capsule: topology, parameters, the active twin-pair registry, soft-cooldown counters, plateau statistics and the full-pool pruning ledger are all serialised (INV-2). Restoring lets training resume directly, with optimiser state and growth cadence intact; the window tail thaws by EMA so widening never causes a reading jump.",
        code: "ck = torch.load(\"best_v8.pt\", map_location=\"cpu\", weights_only=False)\nmodel = TaijiEventGraphV8.from_capsule(ck[\"capsule\"], device=\"cpu\").eval()\nprint(model.topology_summary())   # 8.35M @ 547,217: bus 224 / units 202 / window 128",
        facts: ["stored as one capsule", "includes twin and cooldown state", "resumes training directly"],
        source: "taiji/v8/model.py",
      },
    ],
  },

  rules: {
    zh: [
      {
        title: "记忆、权限与撤销",
        rules: [
          { no: "09", redline: true, name: "混合记忆按访问范围隔离", gist: "统计按 access_scope 分桶维护，查询只汇总被授权的桶；权限撤销同步清除对应桶与派生工作缓存。" },
          { no: "10", name: "可信度、可学习性与相关性分账", gist: "可信度只来自核验校准（未核验取中性先验 0.5），相关性与可学习性各自独立，三者互不替代。" },
          { no: "11", name: "同源转载与相关证据去重", gist: "每条贡献记录根来源；同根转载、自身摘要与历史重放的额外写入权重置零，防止错误靠复读放大。" },
          { no: "12", name: "事实更新 / 来源撤销 / 内容删除三路径", gist: "覆盖保留历史并标记 superseded_by；撤销移出活跃统计；删除彻底清零，且不为重建而保留原文。" },
          { no: "13", redline: true, name: "逐参数 enc_rev 边界与迁移", gist: "编码相关参数任一更新即递增 enc_rev；迁移期支持双版查询，重编码完成后释放旧缓存。" },
          { no: "14", name: "岭记忆数值尺度与按方程缩放", gist: "记录权重质量预算与条件数监控；缩放 (A, B) 时必须同步缩放 λ，才能保证解严格不变。" },
          { no: "15", name: "有限存储与可兑现撤销契约", gist: "贡献与快照设硬上限；触发淘汰时显式推进精确撤销地平线，越界范围标记“不再保证精确”。" },
        ],
      },
      {
        title: "时间、事件与输入",
        rules: [
          { no: "01", name: "群数无关共同读出", gist: "策略、世界预测与表达头统一消费共同读出；群体生长后输出维度恒为 d_model，空群列表返回显式零向量。" },
          { no: "05", name: "长文本增量边界与优先控制通道", gist: "增量编码、分片提交、最终合并去重；取消与停止走高优先通道，在安全片段边界立即抢占。" },
          { no: "06", name: "迟到、同时到达与跨时钟域", gist: "观察时间与到达时间分开保留，同时间戳按确定性顺序排序；迟到超阈标记为需重新核验。" },
          { no: "07", name: "时长回归定义域与视距分离", gist: "预测目标改为有定义域的对数形式（合法支持零时长），并显式区分输入预测视距与输出持续时间。" },
          { no: "22", name: "安全片段最大阻塞边界", gist: "约束单次不可中断时长；重型重建在副本分片执行，提交前复核事件序号，取消时立即释放资源。" },
        ],
      },
      {
        title: "行动、目标与信用",
        rules: [
          { no: "02", name: "可学习对象绑定与关系读写", gist: "对象槽以竞争注意力在事件跳变与工作步中持续绑定实体与关系；身份熵超阈时输出“不确定”标记。" },
          { no: "03", name: "多目标与子目标状态机", gist: "目标树维护父子目标、重试上限与级联取消；只有外部真实回执才能置“环境确认完成”。" },
          { no: "04", name: "带依据派生结论出口", gist: "模型推导的结论强制标记来源与依赖，依赖被撤销时连带清除，且绝不计入外部证据权重。" },
          { no: "08", name: "动作类型化接口与全非法安全出口", gist: "动作以类型化提案交付执行器；合法掩码全为假时禁止对全 −inf 做 softmax，显式退回等待、核验或拒绝。" },
          { no: "16", redline: true, name: "输出头损失图闭合", gist: "值头、动作值、风险与终止项各有明确目标与基线；未选中的动作不参与更新。" },
          { no: "17", name: "候选生成与策略联合行为概率", gist: "记录模板与参数的完整联合对数概率，保证离线重要性采样的比值完整。" },
          { no: "18", redline: true, name: "延迟奖励区间归属防重复计分", gist: "每笔回报严格绑定唯一时间区间，迟到回执只修补原区间；超时未到置为未决。" },
        ],
      },
      {
        title: "结构、策略版本与生长",
        rules: [
          { no: "19", redline: true, name: "完整决策链版本冻结", gist: "策略链版本覆盖编码器、神经群、读出、对象槽、策略头、掩码与拓扑；任一变化即递增，旧轨迹不可用于 on-policy 更新。" },
          { no: "20", name: "损失到核心参数梯度路径闭合", gist: "跨事件损失必须验证非零梯度穿透字节器官、事件跳变、共同读出、对象槽与表达头，禁止信用只停留在末层。" },
          { no: "21", name: "生长信用与三类结构非死区启动", gist: "新单元、新残差群与新证据记忆头都必须零出生扰动且首步梯度非零，避免结构“生而不长”。" },
        ],
      },
    ],
    en: [
      {
        title: "Memory, permission and revocation",
        rules: [
          { no: "09", redline: true, name: "Mixed memory isolated by access scope", gist: "Statistics are kept in access_scope buckets and a query only aggregates authorised buckets; revoking permission clears the bucket and its derived working cache." },
          { no: "10", name: "Credibility, learnability and relevance kept apart", gist: "Credibility comes only from verification calibration (neutral prior 0.5 when unverified); relevance and learnability are tracked separately and never substitute for each other." },
          { no: "11", name: "Same-source reprints and related evidence deduplicated", gist: "Every contribution records its root source; reprints of the same root, self-summaries and historical replays carry zero extra write weight, so an error cannot be amplified by repetition." },
          { no: "12", name: "Three paths: fact update, source revocation, content deletion", gist: "Supersession keeps history and marks superseded_by; revocation removes the record from active statistics; deletion zeroes everything and keeps no original text for rebuilds." },
          { no: "13", redline: true, name: "Per-parameter enc_rev boundary and migration", gist: "Any update to an encoding parameter increments enc_rev; during migration both versions can be queried, and the old cache is released once re-encoding finishes." },
          { no: "14", name: "Ridge memory scaling follows the equation", gist: "Weight-mass budget and condition number are monitored; when (A, B) is scaled, λ must be scaled by the same equation for the solution to stay exactly invariant." },
          { no: "15", name: "Bounded storage and an honest revocation contract", gist: "Contributions and snapshots have hard caps; eviction explicitly advances the exact-revocation horizon and marks anything beyond it as no longer guaranteed exact." },
        ],
      },
      {
        title: "Time, events and input",
        rules: [
          { no: "01", name: "Group-count-independent common readout", gist: "Policy, world prediction and expression heads all consume one common readout; after group growth the output dimension stays d_model, and an empty group list returns an explicit zero vector." },
          { no: "05", name: "Incremental long-text boundaries and a priority control channel", gist: "Incremental encoding, fragment commits and final merge-with-dedup; cancel and stop take a high-priority channel and preempt at a safe segment boundary." },
          { no: "06", name: "Late, simultaneous and cross-clock-domain events", gist: "Observed time and arrival time are both kept, equal timestamps sort deterministically, and anything later than tolerance is marked as requiring re-verification." },
          { no: "07", name: "Duration regression domain and horizon separation", gist: "The prediction target becomes a log form with a defined domain (zero duration is legal), and input horizon is explicitly separated from output duration." },
          { no: "22", name: "Maximum blocking bound for safe segments", gist: "The longest uninterruptible span is bounded; heavy rebuilds run in shadow fragments, the expected event sequence is rechecked before commit, and resources are released immediately on cancel." },
        ],
      },
      {
        title: "Action, goals and credit",
        rules: [
          { no: "02", name: "Learnable object binding and relational read/write", gist: "Object slots keep binding entities and relations across event jumps and work steps through competitive attention, and flag identity uncertainty when entropy passes a threshold." },
          { no: "03", name: "Multi-goal and sub-goal state machine", gist: "The goal tree maintains parent/child goals, retry limits and cascading cancellation; only a real external receipt can set “environment confirmed done”." },
          { no: "04", name: "Derived conclusions with provenance", gist: "Conclusions the model derives are forced to carry origin and dependencies, are invalidated when a dependency is revoked, and never count as external evidence weight." },
          { no: "08", name: "Typed action interface and an all-illegal safety exit", gist: "Actions reach the executor as typed proposals; when the legal mask is all false, softmax over all −inf is forbidden and the model falls back to wait, verify or refuse." },
          { no: "16", redline: true, name: "Output-head loss graph closed", gist: "Value head, action values, risk and termination each have an explicit target and baseline; actions that were not chosen are not updated." },
          { no: "17", name: "Candidate generation and joint behaviour probability", gist: "The full joint log-probability of template and arguments is recorded so offline importance-sampling ratios stay complete." },
          { no: "18", redline: true, name: "Delayed reward interval attribution", gist: "Every reward is bound to exactly one time interval and a late receipt only patches that interval; anything that times out is marked unresolved." },
        ],
      },
      {
        title: "Structure, policy revision and growth",
        rules: [
          { no: "19", redline: true, name: "Full decision-chain revision freezing", gist: "The policy-chain revision covers encoder, groups, readout, object slots, policy heads, masks and topology; any change increments it, and old trajectories cannot be used for on-policy updates." },
          { no: "20", name: "Gradient path from loss to core parameters closed", gist: "Cross-event losses must show non-zero gradient reaching the byte organ, event jump, common readout, object slots and expression heads; credit may not stop at the last layer." },
          { no: "21", name: "Growth credit and non-dead start for three structure types", gist: "New units, new residual groups and new evidence heads must all be born with zero perturbation and a non-zero first-step gradient, so structure never grows and dies." },
        ],
      },
    ],
  },
};
