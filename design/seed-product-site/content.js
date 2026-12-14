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
        "Seed 为态极（Taiji）原生事件神经图认知模型提供运行时、治理机制与实验平台。V6 事件图、22 条运行时合同与五轴零扰动自然生长已在真实训练中跑通。",
    },
    en: {
      title: "Seed × Taiji — Let intelligence keep growing",
      description:
        "Seed provides the runtime, governance and experiment platform for the Taiji native event-graph cognitive model. The V6 event graph, its 22 runtime contracts and five-axis zero-perturbation growth have all run in real training.",
    },
  },

  aria: {
    zh: {
      "aria.living": "纯字节感知、共享加法事件总线、可撤销证据记忆与五轴零扰动生长循环示意图",
      "aria.kernel": "态极 V6 事件图核心执行流程",
      "aria.arch": "认知架构环节",
      "aria.schematic": "态极 V6 事件图原理图",
      "aria.tabs": "原理图视图",
      "aria.rail": "讲解阶段",
      "aria.lens": "态极底座内核的三维示意动画",
    },
    en: {
      "aria.living":
        "Diagram of the byte organ, shared additive event bus, revocable evidence memory and five-axis zero-perturbation growth loop",
      "aria.kernel": "Taiji V6 event graph core execution flow",
      "aria.arch": "Cognitive architecture stages",
      "aria.schematic": "Schematic of the Taiji V6 event graph",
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
      zh: "态极原生认知模型的运行时 · © 2026 Seed · 内容对应仓库 2026-12-10 状态",
      en: 'Runtime for the Taiji native cognitive model · © <span id="year">2026</span> Seed · content matches the repository as of 2026-12-10',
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
      zh: "从纯 UTF-8 原始字节，到会自己长出结构的事件图。Seed 承载态极（Taiji）原生认知底座：共享加法事件总线、可按来源撤销的证据记忆、五个各有合同的显式算子，以及已在真实训练中跑通的五轴零扰动自然生长。",
      en: "From raw UTF-8 bytes to an event graph that grows its own structure. <strong>Seed</strong> hosts the native cognitive core of <strong>Taiji</strong>: a shared additive event bus, evidence memory that can be revoked per source, five explicit operators with their own contracts, and five-axis zero-perturbation growth that has already run in real training.",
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
      zh: "Apache License 2.0 · 主线 taiji-native-event-graph-v6 · 2026-12-10 首次真实训练零扰动生长达成",
      en: '<span class="status-dot"></span>Apache License 2.0 · mainline <code>taiji-native-event-graph-v6</code> · first live zero-perturbation growth on 2026-12-10',
    },
    "hero.node.a": { zh: "字节器官", en: "Byte organ" },
    "hero.node.b": { zh: "事件总线", en: "Event bus" },
    "hero.node.c": { zh: "证据记忆", en: "Evidence memory" },
    "hero.node.d": { zh: "五轴生长", en: "5-axis growth" },
    "hero.feed.1": {
      zh: "259 个原始 UTF-8 字节 · 4 字节 patch 聚合成事件",
      en: "259 raw UTF-8 bytes · 4-byte patches become events",
    },
    "hero.feed.2": {
      zh: "四时间尺度事件群 τ ∈ {0.1, 1, 10, 100} · 低秩递归",
      en: "Four timescale event groups τ ∈ {0.1, 1, 10, 100} · low-rank recurrence",
    },
    "hero.feed.3": {
      zh: "岭回归证据记忆 · 按来源记账 · 作用域隔离 · 精确撤销",
      en: "Ridge evidence memory · per-source accounting · scope isolation · exact revocation",
    },
    "hero.feed.4": {
      zh: "五轴零扰动生长 · 等权修剪 · 动量无损迁移",
      en: "Five-axis zero-perturbation growth · equal-standing pruning · lossless momentum transfer",
    },
    "hero.stat.1": {
      zh: "纯 UTF-8 字节基元（零 BPE · 零 Transformer）",
      en: "Raw UTF-8 byte symbols (no BPE · no Transformer)",
    },
    "hero.stat.2": {
      zh: "时间尺度事件群（τ ∈ {0.1, 1, 10, 100}）",
      en: "Timescale event groups (τ ∈ {0.1, 1, 10, 100})",
    },
    "hero.stat.3": {
      zh: "条运行时合同（§41.16 全对齐 · V6SubjectSession）",
      en: "Runtime contracts (§41.16 fully aligned · V6SubjectSession)",
    },
    "hero.stat.4": {
      zh: "零扰动生长轴（单元 / 秩 / 总线 / 深度 / 窗口与记忆头）",
      en: "Zero-perturbation growth axes (units / rank / bus / depth / window & memory heads)",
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
    "pos.l1.i1": { zh: "事件神经图 v6（当前主线）", en: "Event neural graph v6 (current mainline)" },
    "pos.l1.i2": { zh: "五轴零扰动生长控制器", en: "Five-axis zero-perturbation growth controller" },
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
      zh: "这是产品默认基座（底座内核 TSK-v8）的一拍：257 维 one-hot 感知进入三个皮层区（R0/R1/R2），逐区做稀疏快预测、误差反投影、递归与侧向竞争，再由情节场共振读出，最后经受体折叠的 48 个通道出下一个字节的概率。「结构图」标签页画的是当前研究主线的事件图（V6/V8），两者是同一项目的两代结构。",
      en: "This is one tick of the product's default base (the TSK-v8 substrate kernel): a 257-wide one-hot enters three cortical regions (R0/R1/R2), each doing fast sparse prediction, error backprojection, recurrence and lateral competition, then the episodic field resonates, and finally 48 folded receptor channels produce the probability of the next byte. The “Structure map” tab draws the event-graph mainline (V6/V8) instead — two generations of the same project.",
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
    "sch.svgTitle": { zh: "态极 V6 事件图原理图", en: "Schematic of the Taiji V6 event graph" },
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
      zh: "一次事件，在 TaijiEventGraphV6 里实际发生什么？",
      en: "What actually happens<br>inside <code>TaijiEventGraphV6</code> for one event?",
    },
    "ker.lead": {
      zh: "下面不是概念草图，而是仓库中真实可跑的 V6 原生事件神经图（taiji/event_graph_v6.py）、五轴生长控制器（taiji/v6_growth_controller.py）与 22 条合同运行时 V6SubjectSession。",
      en: 'This is not a sketch: it is the V6 native event neural graph that runs in the repository (<code>taiji/event_graph_v6.py</code>), its five-axis growth controller (<code>taiji/v6_growth_controller.py</code>) and the 22-contract runtime <code>V6SubjectSession</code>.',
    },
    "ker.link": {
      zh: "阅读 V6 事件图源码 ↗",
      en: "Read the V6 event graph source <span>↗</span>",
    },
    "ker.step1": { zh: "字节器官与加法总线", en: "Byte organ & additive bus" },
    "ker.step2": { zh: "四时间尺度事件群", en: "Four timescale event groups" },
    "ker.step3": { zh: "五个显式算子", en: "Five explicit operators" },
    "ker.step4": { zh: "可撤销证据记忆", en: "Revocable evidence memory" },
    "ker.step5": { zh: "五轴生长与等权修剪", en: "5-axis growth & pruning" },
    "ker.step6": { zh: "22 条合同运行时", en: "22-contract runtime" },
    "ker.source": { zh: "在 GitHub 查看 ↗", en: "View on GitHub ↗" },
    "ker.eq.h3": {
      zh: "让“可生长”与“可撤销”成立的数学不变量",
      en: "The invariants that make growth and revocation possible",
    },
    "ker.eq.lead": {
      zh: "这三组约束不是包装，而是生长与撤销能够在线发生的前提：任何一条被破坏，结构变化就只能靠重训来吸收。",
      en: "These three constraints are not decoration; they are the precondition for growth and revocation happening online. Break any one and structural change can only be absorbed by retraining.",
    },
    "ker.eq1.h4": { zh: "扩宽总线不改变已有输出", en: "Widening the bus leaves existing outputs unchanged" },
    "ker.eq2.code": {
      zh: "F = (λI + A)⁻¹B F = (αλI + αA)⁻¹(αB) ⇒ 解严格不变",
      en: "F = (λI + A)⁻¹B\nF = (αλI + αA)⁻¹(αB)  ⇒  solution invariant",
    },
    "ker.eq3.code": {
      zh: "Δy_birth = 0 （新出边置零） δ_g = ∂L / ∂(W_proj x_g + P_g z_g⁺)",
      en: "Δy_birth = 0  (new out-edges zeroed)\nδ_g = ∂L / ∂(W_proj x_g + P_g z_g⁺)",
    },
    "ker.route3.code": {
      zh: 'op_evidence_edit(action="revoke") → 减去来源贡献 → 派生结论连带失效 → enc_rev 递增',
      en: 'op_evidence_edit(action="revoke") → subtract source contribution → derived conclusions invalidated → enc_rev increments',
    },
    "ker.eq1.p": {
      zh: "归一化分母锚定在固定参考维度 d_ref 上，因此给总线追加零通道时分母不变：生长瞬间的输出与生长前逐位相同。",
      en: "The normalisation denominator is anchored to a fixed reference dimension d_ref, so appending zero channels to the bus does not change it: the output at the moment of growth is bit-identical to the output before.",
    },
    "ker.eq2.h4": { zh: "按来源记账的记忆", en: "Memory booked per source" },
    "ker.eq2.p": {
      zh: "每条记录以可减除的贡献进入充分统计 (A, B)；缩放统计量时必须按方程同步缩放 λ 才能保证解不变。撤销、覆盖与删除因此是精确运算。",
      en: "Every record enters the sufficient statistics (A, B) as a removable contribution; when scaling them you must scale λ by the same equation for the solution to stay invariant. Revocation, supersession and deletion are therefore exact.",
    },
    "ker.eq3.h4": { zh: "零扰动出生，非零启动梯度", en: "Zero-perturbation birth, non-zero starting gradient" },
    "ker.eq3.p": {
      zh: "新生单元、残差群与证据记忆头的出边置零，保证出生瞬间输出零微扰；信用方向 δ_g 的左奇异向量给出首步即可用的梯度，避免新结构“生而不长”。",
      en: "The outgoing edges of new units, residual groups and evidence heads are zeroed, so birth adds no perturbation; the left singular directions of the credit δ_g give a usable gradient from the first step, so new structure does not die on arrival.",
    },
    "ker.call.h3": {
      zh: "从原始字节到动作提案，每一层都可核验。",
      en: "From raw bytes to action proposals,<br>every layer is verifiable.",
    },
    "ker.call.p": {
      zh: "Taiji 持有事件图、证据记忆、生长与动作评价；Seed 托管持久化、安全门与实验基准，二者通过零反向依赖的架构边界严格解耦（由 AST 级契约测试强制）。",
      en: "<strong>Taiji</strong> owns the event graph, evidence memory, growth and action evaluation; <strong>Seed</strong> owns persistence, security gates and experimental baselines. The two are strictly decoupled by a zero-reverse-dependency architecture boundary, enforced by AST-level contract tests.",
    },
    "ker.call.link": { zh: "查看 V6SubjectSession ↗", en: "View V6SubjectSession <span>↗</span>" },
    "ker.route1": { zh: "一次事件", en: "One event" },
    "ker.route1.p": {
      zh: "按 §41.12 的七步顺序执行：准入与时钟、先预测、消费与修订、共同读取、选择与执行、结算与学习、提交与等待；事件内流式缓存跨批保存，事件完成只提交一次。",
      en: "Runs the seven steps of §41.12: admission and clock, predict first, consume and revise, common read, select and execute, settle and learn, commit and wait. Streaming caches live across batches inside an event, and the event commits exactly once.",
    },
    "ker.route2": { zh: "一次生长", en: "One growth" },
    "ker.route2.p": {
      zh: "先用固定权重分半梯度相干探针过滤步间噪声，再按由轻到重的轴序在线生长；生长后主体状态与策略链版本同步对齐，AdamW 动量无损迁移。",
      en: "A fixed-weight split-half gradient coherence probe filters step-to-step noise, then growth happens online along the light-to-heavy axis order; afterwards the subject state and policy-chain revision are realigned and AdamW moments transfer losslessly.",
    },
    "ker.route3": { zh: "一次撤销", en: "One revocation" },
    "ker.route3.p": {
      zh: "撤销、覆盖与删除走三条不同路径；已撤销来源不会被重新写入，依赖它的派生结论一并失效，超出精确撤销窗口时显式降级为“不再保证精确”。",
      en: "Revocation, supersession and deletion take three different paths; a revoked source can never be written again, derived conclusions that depend on it are invalidated, and anything beyond the exact-revocation horizon is explicitly downgraded to “no longer exact”.",
    },
    "ker.map.h3": { zh: "GitHub 源码地图", en: "GitHub source map" },
    "ker.map.lead": {
      zh: "以下链接全部直指仓库核心源码：当前主线 `taiji-native-event-graph-v6`、它的运行时与生长控制器、训练与评测脚本，以及算法主稿原文。",
      en: "Every link points straight at core repository source: the current mainline `taiji-native-event-graph-v6`, its runtime and growth controller, the training and evaluation scripts, and the original algorithm draft.",
    },
    "ker.map.1": {
      zh: "V6 原生事件神经图：共享加法总线、四时间尺度事件群、五个显式算子、五轴零扰动生长与等权修剪。",
      en: "V6 native event neural graph: shared additive bus, four timescale event groups, five explicit operators, five-axis zero-perturbation growth and equal-standing pruning.",
    },
    "ker.map.2": {
      zh: "V6SubjectSession：22 条 §41.16 合同的有状态会话，含生长后的状态对齐与策略链版本冻结。",
      en: "V6SubjectSession: the stateful session that honours the 22 §41.16 contracts, including post-growth state alignment and policy-chain revision freezing.",
    },
    "ker.map.3": {
      zh: "五轴生长控制器：相干探针、由轻到重升级链、无效生长熔断与分布漂移解锁。",
      en: "Five-axis growth controller: coherence probes, light-to-heavy escalation chain, ineffective-growth circuit breakers and distribution-shift unlock.",
    },
    "ker.map.4": {
      zh: "前代事件图 v5：8d+5 拼接总线与 22 条合同的首个实线实现，现作对照与蒸馏教师。",
      en: "Predecessor event graph v5: the 8d+5 concatenated bus and the first live implementation of the 22 contracts; now used as a baseline and distillation teacher.",
    },
    "ker.map.5": {
      zh: "v5 → v6 退火蒸馏与长训主循环：评测、生长触发、原子存档与指标流水。",
      en: "v5 → v6 annealed distillation and long-run loop: evaluation, growth triggering, atomic checkpoints and metric streams.",
    },
    "ker.map.6": {
      zh: "四支柱能力评测：语言 bpb、上下文复制、领域探针与子系统读数。",
      en: "Four-pillar capability evaluation: language bpb, in-context copying, domain probes and subsystem readings.",
    },
    "ker.map.7": {
      zh: "算法主稿：§41 原生事件神经图与 §41.16 的 22 项计算图与执行规则原文。",
      en: "Algorithm draft: §41 native event neural graph and the original 22 computation-graph and execution rules of §41.16.",
    },
    "ker.map.8": {
      zh: "前代 v4 纯字节有状态神经群底座，保留为兼容与回归路径。",
      en: "Predecessor v4 raw-byte stateful neural group backbone, kept as a compatibility and regression path.",
    },
    "ker.cur.span": { zh: "当前已落位 / IMPLEMENTED", en: "Implemented today / IMPLEMENTED" },
    "ker.cur.h4": {
      zh: "V6 事件图 · 22 条运行时合同 · 首次真实零扰动生长",
      en: "V6 event graph · 22 runtime contracts · first live zero-perturbation growth",
    },
    "ker.cur.p": {
      zh: "V6 事件图、五轴生长控制器与 V6SubjectSession 已合龙；2026-12-10 在本地长训中完成第一次真实在线生长：总线 192 → 224、参数 8.08M → 10.79M、迁移前后验证损失无抖动，随后 1,200 步内突破旧平台期。",
      en: "The V6 event graph, the five-axis growth controller and V6SubjectSession are joined; on 2026-12-10 the first real online growth ran in local long training: bus 192 → 224, parameters 8.08M → 10.79M, validation loss undisturbed across the transfer, and the old plateau broken within 1,200 steps.",
    },
    "ker.tgt.span": { zh: "未竟目标 / RESEARCH TARGET", en: "Open target / RESEARCH TARGET" },
    "ker.tgt.h4": {
      zh: "开放对话泛化、可靠推理与真实闭环",
      en: "Open-domain dialogue, reliable reasoning and a real closed loop",
    },
    "ker.tgt.p": {
      zh: "开放词表通用中文对话、稳定多步算术与逻辑推理、超越训练窗口的长上下文泛化、真实多模态与真机控制、以及阶段二/三的闭环训练仍处于研发与验证阶段，绝不提前签署。",
      en: "Open-vocabulary general Chinese dialogue, reliable multi-step arithmetic and logical reasoning, long-context generalisation beyond the training window, real multimodal and physical control, and Stage-2/3 closed-loop training are all still under development and will not be signed off early.",
    },

    /* ---- 04 研究进展 ---- */
    "prog.h2": {
      zh: "从 v5 基线，到第一次真实生长。",
      en: "From the v5 baseline<br>to the first real growth.",
    },
    "prog.lead": {
      zh: "下面每个数字都来自仓库内的训练与评测记录，而不是能力宣称。验证集按 7:3 切成互不相交的两份：前 70% 用于选优，后 30% 留给生长控制器作对照切片。",
      en: "Every number below comes from training and evaluation records inside the repository, not from capability claims. The validation stream is split 7:3 into two disjoint slices: the first 70% selects the best checkpoint, the last 30% is held out for the growth controller.",
    },
    "prog.m1.t": { zh: "v5 基线与在线等权修剪", en: "v5 baseline and live equal-standing pruning" },
    "prog.m1.p": {
      zh: "Colab L4 上的 v5_r11 跑至 step=220,301；step=215,801 完成一次在线等权单元修剪（20,853,192 → 20,836,059 参数）而验证集不受损。",
      en: "<code>v5_r11</code> on Colab L4 ran to step=220,301; at step=215,801 it performed one live equal-standing unit prune (20,853,192 → 20,836,059 parameters) without hurting validation.",
    },
    "prog.m1.i1": {
      zh: "总参数 20,836,059 / 阶段一活跃 10,343,165",
      en: "20,836,059 total / 10,343,165 Stage-1 active parameters",
    },
    "prog.m1.i2": { zh: "1.0B 字节 v9 课程语料", en: "1.0B-byte v9 curriculum corpus" },
    "prog.m1.i3": { zh: "val_select = 1.4307（2.0640 bpb）", en: "val_select = 1.4307 (2.0640 bpb)" },
    "prog.m2.t": { zh: "V6 架构与退火蒸馏", en: "V6 architecture and annealed distillation" },
    "prog.m2.p": {
      zh: "去掉 v5 的 8d+5 总线拼接瓶颈后得到 v6_seed_small；本地 CPU（B=32, L=512）先做 3k 步退火蒸馏再纯 V6 续训，于 step=50,200 正式反超 v5_r11。",
      en: "Removing v5's <code>8d+5</code> bus concatenation bottleneck yielded <code>v6_seed_small</code>; on local CPU (B=32, L=512) it ran 3k annealed distillation steps and then pure V6 training, overtaking <code>v5_r11</code> at step=50,200.",
    },
    "prog.m2.i1": {
      zh: "总参数 8,078,173 / 阶段一活跃 2,892,227（约为 v5_r11 活跃参数的 1/3.58）",
      en: "8,078,173 total / 2,892,227 Stage-1 active parameters (about 1/3.58 of v5_r11's active parameters)",
    },
    "prog.m2.i2": {
      zh: "val_select = 1.4028（2.0238 bpb）· val_v9_16x8x512 = 1.9325 bpb",
      en: "val_select = 1.4028 (2.0238 bpb) · val_v9_16x8x512 = 1.9325 bpb",
    },
    "prog.m2.i3": {
      zh: "六大领域探针全线下降 · V6+V5 共 87 项单测通过",
      en: "All six domain probes improved · 87 V6+V5 unit tests pass",
    },
    "prog.m3.t": {
      zh: "首次真实训练零扰动自然生长",
      en: "First live zero-perturbation growth during training",
    },
    "prog.m3.p": {
      zh: "以固定权重分半梯度相干探针替代易受 AdamW 步间振荡影响的滑动 EMA 后，8.08M 的 V6 种子在 step=64,000 自主识别出确认的平台期，并在线触发总线扩宽。",
      en: "After fixed-weight split-half gradient coherence probes replaced the sliding EMA that AdamW step-to-step oscillation distorts, the 8.08M V6 seed detected a confirmed plateau at step=64,000 and triggered bus widening online.",
    },
    "prog.m3.i1": {
      zh: "平台期判据：val_slope = −6.2e-5，t = −0.453，bus_coh = 0.254",
      en: "Plateau criteria: val_slope = −6.2e-5, t = −0.453, bus_coh = 0.254",
    },
    "prog.m3.i2": {
      zh: "d_model 192 → 224，参数 8,078,173 → 10,785,277，动量无损迁移（val 1.3757 → 1.3758）",
      en: "d_model 192 → 224, parameters 8,078,173 → 10,785,277, lossless momentum transfer (val 1.3757 → 1.3758)",
    },
    "prog.m3.i3": {
      zh: "1,200 步后于 step=65,200 打破旧天花板：val_select = 1.3723（1.9798 bpb），对照切片 ctrl = 1.3860",
      en: "1,200 steps later, at step=65,200, the old ceiling broke: val_select = 1.3723 (1.9798 bpb), held-out slice ctrl = 1.3860",
    },
    "prog.m4.tag": { zh: "进行中", en: "In progress" },
    "prog.m4.t": { zh: "长训续跑与控制器收敛", en: "Long run resumed, controller converged" },
    "prog.m4.p": {
      zh: "控制器已收敛为严格的“由轻到重”升级链，并从 step=65,200 无缝恢复续训；截至 2026-12-10，本地长训已推进至 step≈69,200，控制器判定验证损失仍在下降，未触发新一轮生长。",
      en: "The controller has converged to a strict light-to-heavy escalation chain and resumed seamlessly from step=65,200; as of 2026-12-10 the local run had reached step≈69,200, with the controller judging validation loss still descending and no new growth triggered.",
    },
    "prog.m4.i1": {
      zh: "升级链：units → rec_rank → serial_stage / expr_layer → bus_dim(step=16) → window / evidence_head",
      en: "Escalation chain: units → rec_rank → serial_stage / expr_layer → bus_dim(step=16) → window / evidence_head",
    },
    "prog.m4.i2": {
      zh: "pressure_threshold = 0.45 · 无效生长熔断与分布漂移解锁",
      en: "pressure_threshold = 0.45 · ineffective-growth circuit breaker and distribution-shift unlock",
    },
    "prog.m4.i3": {
      zh: "当前读数：val ≈ 1.9698 bpb（step≈69,200）",
      en: "Current reading: val ≈ 1.9698 bpb (step≈69,200)",
    },
    "prog.note": {
      zh: "口径说明：以上全部为 2026-12-10 的记录。生长收益目前只在语言建模损失上被确认，它证明的是“结构可以在线零扰动地长出来并带来损失下降”，不等于模型能力发生了可外推的跃升。",
      en: "Scope note: all of the above is recorded as of 2026-12-10. The growth benefit is confirmed only on language-modelling loss; it shows that structure can grow online with zero perturbation and reduce loss, not that model capability made an extrapolatable leap.",
    },

    /* ---- 05 22 条合同 ---- */
    "con.h2": { zh: "22 条合同，让「能跑」可被审计。", en: "22 contracts that make<br>“it runs” auditable." },
    "con.lead": {
      zh: "§41.16 一次性冻结了 22 项计算图与执行规则，其中 5 项被标为高优红线。它们由 V6SubjectSession 在运行时逐条兑现，并由独立的 live-wiring 审计测试逐条覆盖。",
      en: "§41.16 froze 22 computation-graph and execution rules at once, five of them marked as high-priority red lines. <code>V6SubjectSession</code> honours them one by one at runtime, and an independent live-wiring audit test covers them one by one.",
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
      zh: "认知不是单向流水线。观察改变状态，记忆提供上下文，推理形成选择，行动带来新反馈——循环由此继续。点击左侧，查看每个环节在 V6 里对应的真实机制。",
      en: "Cognition is not a one-way pipeline. Observation changes state, memory supplies context, reasoning forms a choice, action brings new feedback — and the loop continues. Pick a stage on the left to see the real mechanism behind it in V6.",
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
      zh: "从眼前任务到长期技能，每种记忆都有自己的时间尺度与用途。在 V6 里，它们不是四段描述，而是四套各自可审计的机制。",
      en: "From the task at hand to long-term skill, each memory has its own timescale and purpose. In V6 they are not four descriptions but four separately auditable mechanisms.",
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
    "eco.c1.i1": { zh: "事件神经图 v6 与 22 条合同", en: "Event neural graph v6 and 22 contracts" },
    "eco.c1.i2": { zh: "前代 v4 / v5 保留为回归路径", en: "Predecessors v4 / v5 kept as regression paths" },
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
    "bnd.1.s": { zh: "被证明的是“能长”，不是“变强”", en: "What is proven is “it can grow”, not “it got stronger”" },
    "bnd.1.p": {
      zh: "2026-12-10 的在线生长证明结构可以零扰动扩展并让语言建模损失继续下降；它不构成能力跃升的证据，也不代表多轴生长在更大规模上必然有效。",
      en: "The 2026-12-10 online growth shows that structure can expand with zero perturbation and keep language-modelling loss descending; it is not evidence of a capability leap, and it does not mean multi-axis growth necessarily works at larger scale.",
    },
    "bnd.2.s": { zh: "当前模型不是通用对话模型", en: "The current model is not a general chat model" },
    "bnd.2.p": {
      zh: "小容量阶段模型在推理与记忆提示上仍有贪心复读；开放词表通用中文对话、可靠的多步算术与逻辑推理、超越训练窗口的长上下文泛化均未确认。",
      en: "Small-capacity stage models still repeat greedily on reasoning and memory prompts; open-vocabulary general Chinese dialogue, reliable multi-step arithmetic and logical reasoning, and long-context generalisation beyond the training window are all unconfirmed.",
    },
    "bnd.3.s": { zh: "闭环与自主仍以工程原型为主", en: "The closed loop and autonomy are still mostly engineering prototypes" },
    "bnd.3.p": {
      zh: "调度与触发器在实现中显式标注为工程原型；主体内学得的自主策略、真实多模态与真机控制、阶段二/三闭环训练都尚未验收。",
      en: "Scheduling and triggers are explicitly labelled as engineering prototypes in the implementation; learned autonomous policy inside the subject, real multimodal and physical control, and Stage-2/3 closed-loop training are all unaccepted.",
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
      zh: "从一条事件开始，观察智能如何延续。",
      en: "Start with one event,<br><em>and watch intelligence continue.</em>",
    },
    "start.p": {
      zh: "用 V6SubjectSession 把一段 UTF-8 文本作为事件喂进主体，再触发一次零扰动总线生长。逐字节生成走 decode_next_byte_logits 与 op_event_jump，评测脚本即如此。",
      en: "Feed a UTF-8 string into the subject as an event with <code>V6SubjectSession</code>, then trigger one zero-perturbation bus growth. Byte-by-byte generation goes through <code>decode_next_byte_logits</code> and <code>op_event_jump</code>, exactly as the evaluation script does.",
    },
    "start.copy": { zh: "复制代码", en: "Copy code" },
    "manual.start.code": {
      zh: "torch taiji.event_graph_v6 TaijiEventGraphV6 taiji.event_v6_runtime V6SubjectSession ck = torch.load(, map_location=, weights_only=) model = TaijiEventGraphV6.from_capsule(ck[], device=) session = V6SubjectSession(model) # 仅加载自己训练产出的 checkpoint # ① 一段 UTF-8 文本 → 一次事件（内部按 4 字节 patch 聚合） res = session.feed_text_stream(, .encode(), is_final=) print(res[], res[\"outputs\"][-][\"proposal\"].tool_name) # ② 零扰动在线生长：总线 192 → 224，主体状态随之对齐 model.grow_bus_dim_neutral_() session.align_after_bus_growth_()",
      en: 'import torch\nfrom taiji.event_graph_v6 import TaijiEventGraphV6\nfrom taiji.event_v6_runtime import V6SubjectSession\n\n# load only checkpoints you trained yourself\nck = torch.load("data/v6_stage1_local/best_v6.pt",\n                map_location="cpu", weights_only=False)\nmodel = TaijiEventGraphV6.from_capsule(ck["capsule"], device="cpu")\nsession = V6SubjectSession(model)\n\n# 1) one UTF-8 string -> one event (aggregated as 4-byte patches)\nres = session.feed_text_stream(\n    "demo", "The morning sun spills across the lake,".encode("utf-8"),\n    is_final=True)\nprint(res["segments_processed"], res["outputs"][-1]["proposal"].tool_name)\n\n# 2) zero-perturbation online growth: bus 192 -> 224, subject state realigned\nmodel.grow_bus_dim_neutral_(32)\nsession.align_after_bus_growth_(32)',
    },
    "start.note": {
      zh: "需要 Python 3.12+ 与 PyTorch；权重与语料不随 Git 分发。示例展示事件接口与零扰动生长，不构成开放对话能力签署。",
      en: "Requires Python 3.12+ and PyTorch; weights and corpora are not distributed with Git. The example shows the event interface and zero-perturbation growth; it is not a sign-off on open-domain dialogue.",
    },
  },

  kernel: {
    zh: [
      {
        method: "V6ByteTextOrgan.encode_patches(byte_ids, patch_size=4)",
        stage: "STEP 01 / RAW UTF-8 BYTE ORGAN & ADDITIVE BUS",
        title: "259 个字节基元，直接接到一条共享的加法事件总线",
        description:
          "文本不经过 BPE，也不经过 Transformer：0–255 原始 UTF-8 字节先嵌入、经因果卷积，再按 4 字节 patch 聚合成事件向量 u_n，投递到所有器官共享的 d_model 加法总线。总线上的每个端口都是可加项，因此扩宽总线时只需追加零通道。",
        code: "# 259 base symbols: 0..255 raw UTF-8 bytes + EOS/BOS/PAD\nu_patches = model.text_organ.encode_patches(byte_ids, patch_size=4)\n# 每个 patch 成为一次事件输入 u_n，投递到共享 d_model 加法总线\nstate = model.op_event_jump(state, u_n=u_patches[-1], goal_n=goal,\n                            action_n=action, time_emb=t_emb,\n                            source_emb=src_emb, drives=drives)",
        facts: ["259 纯字节基元", "4 字节 patch → 事件", "总线端口全部可加"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "V6EventGroup(d_model, u_g, rec_rank, tau_init)",
        stage: "STEP 02 / MULTI-TIMESCALE EVENT GROUPS",
        title: "四个时间尺度的事件群，各自保留跨事件的持久状态",
        description:
          "四个事件群按时间常数分层（τ = 0.1 / 1 / 10 / 100），群内单元持有持久隐态 H、膜电位 z 与自适应阈值 a，并通过低秩递归瓶颈在群内循环；群间以命名端口做加法消息传递，而不是把状态拼成一条长向量。",
        code: "# taus = (0.1, 1.0, 10.0, 100.0)；每群 u_g 个单元 + rec_rank 低秩递归\nh_norm = [scale_floor_norm_v6(hg, d_ref=self.d_ref) for hg in state.h]\nk_st = torch.stack([group.k_proj(h_norm[j]) for j, group in enumerate(self.groups)])\n# 外部时间推进：状态向各自基线指数衰减，不伪造“世界多过了时间”\nstate = model.op_flow(state, dt)",
        facts: ["τ ∈ {0.1, 1, 10, 100}", "低秩递归 rec_rank", "跨事件持久 H / z / a"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "op_flow / op_event_jump / op_work_step / op_evidence_edit / op_option_step",
        stage: "STEP 03 / FIVE EXPLICIT OPERATORS",
        title: "不用一个带隐式副作用的 forward()，而是五个各有合同的算子",
        description:
          "事件流、事件跳变、工作步、证据编辑与选项步各自声明输入、输出、版本与可写状态集合。事件内的流式缓存跨批保存，事件完成只提交一次；外执边界保持单写者与幂等，不因并行神经计算而取消事务限制。",
        code: "state = model.op_flow(state, dt)                      # 时间推进与衰减\nstate = model.op_event_jump(state, u_n=u_n, ...)      # 一次持久事件\nstate = model.op_work_step(state, goal=goal,\n                           source_mode=zero, n_microsteps=1)\nstate, info = model.op_evidence_edit(state, action=\"add\", record_id=rid)\nopt = model.op_option_step(state, drives=drives, legal_mask=mask,\n                           costs=costs, deadlines=deadlines)",
        facts: ["5 个显式算子", "事件只提交一次", "外执边界幂等"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: 'op_evidence_edit(state, action="add" | "fact_update" | "supersede" | "revoke" | "delete" | "reweight")',
        stage: "STEP 04 / REVOCABLE RIDGE EVIDENCE MEMORY",
        title: "记忆按来源记账，所以撤销是一次精确的减法",
        description:
          "每条记录以“来源贡献”写入岭回归充分统计 (A, B)，而不是混进一个共享矩阵。撤销、覆盖与删除走三条不同路径：撤销移出活跃统计，覆盖保留历史并标记 superseded_by，删除彻底清零且不保留原文。查询只汇总被授权的 access_scope 桶。",
        code: "state, info = model.op_evidence_edit(state, action=\"revoke\", record_id=rid,\n                                     source_kind=\"external_observation\")\n# 同一 (record_id, revision) 只接受一次；已撤销来源不会被重新写入\n# 依赖该来源的派生结论连带失效，enc_rev 递增",
        facts: ["按来源贡献记账", "作用域隔离查询", "同源转载零权重"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "grow_bus_dim_neutral_ / grow_units_neutral_ / prune_units_equal_standing_",
        stage: "STEP 05 / 5-AXIS NEUTRAL GROWTH & EQUAL-STANDING PRUNING",
        title: "结构可以在线长出来，而且出生那一刻输出不变",
        description:
          "生长沿五个轴发生：单元数、群内递归秩、全局总线宽度、串联阶段与表达层深度、工作窗口与证据记忆头。新增部分的出边置零，出生瞬间 Δy = 0；固定权重分半梯度相干探针过滤步间噪声，无效生长由熔断器锁轴，等权修剪在验证回退时自动回滚。",
        code: "model.grow_bus_dim_neutral_(32)        # d_model 192 -> 224，Δy = 0\nsession.align_after_bus_growth_(32)    # 主体状态与策略链版本同步对齐\nmodel.prune_units_equal_standing_(g, scores, prune_k=8)\n# 出生后若无效，熔断器锁定该轴，直到验证分布漂移才解锁",
        facts: ["5 个生长轴", "出生微扰 Δy = 0", "熔断 + 自动回滚"],
        source: "taiji/v6_growth_controller.py",
      },
      {
        method: "V6SubjectSession.admit_and_step_event(...)",
        stage: "STEP 06 / 22-RULE GOVERNED RUNTIME",
        title: "把架构接成可持久、可恢复、可审计的主体会话",
        description:
          "V6SubjectSession 按 §41.12 的七步顺序执行一次事件：准入与时钟、先预测、消费与修订、共同读取、选择与执行、结算与学习、提交与等待。迟到事件按快照确定性回放，超出撤销窗口则降级为重新核验，绝不伪造回执。",
        code: "res = session.admit_and_step_event(event_id=eid, t_observed=t0, t_received=t1,\n                                   u_n=u_n, source_id=\"sensor\",\n                                   access_scope=\"public\")\nprint(res[\"proposal\"].tool_name, res[\"chain_id\"], res[\"schedule_status\"])",
        facts: ["§41.12 七步时序", "迟到事件确定性回放", "策略链版本冻结"],
        source: "taiji/event_v6_runtime.py",
      },
    ],
    en: [
      {
        method: "V6ByteTextOrgan.encode_patches(byte_ids, patch_size=4)",
        stage: "STEP 01 / RAW UTF-8 BYTE ORGAN & ADDITIVE BUS",
        title: "259 byte symbols, wired straight into one shared additive event bus",
        description:
          "Text goes through neither BPE nor a Transformer: raw UTF-8 bytes 0–255 are embedded, passed through a causal convolution and aggregated into 4-byte patches that become the event vector u_n, delivered to the d_model additive bus shared by every organ. Every bus port is an additive term, so widening the bus only means appending zero channels.",
        code: "# 259 base symbols: 0..255 raw UTF-8 bytes + EOS/BOS/PAD\nu_patches = model.text_organ.encode_patches(byte_ids, patch_size=4)\n# each patch becomes one event input u_n on the shared d_model additive bus\nstate = model.op_event_jump(state, u_n=u_patches[-1], goal_n=goal,\n                            action_n=action, time_emb=t_emb,\n                            source_emb=src_emb, drives=drives)",
        facts: ["259 raw byte symbols", "4-byte patch → event", "every bus port additive"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "V6EventGroup(d_model, u_g, rec_rank, tau_init)",
        stage: "STEP 02 / MULTI-TIMESCALE EVENT GROUPS",
        title: "Four timescale event groups, each keeping state across events",
        description:
          "The four event groups are banded by time constant (τ = 0.1 / 1 / 10 / 100). Units inside a group hold persistent hidden state H, membrane potential z and adaptive threshold a, and recur through a low-rank bottleneck; groups exchange additive messages through named ports instead of concatenating state into one long vector.",
        code: "# taus = (0.1, 1.0, 10.0, 100.0); per group u_g units + rec_rank low-rank recurrence\nh_norm = [scale_floor_norm_v6(hg, d_ref=self.d_ref) for hg in state.h]\nk_st = torch.stack([group.k_proj(h_norm[j]) for j, group in enumerate(self.groups)])\n# external time advances: state decays toward its baseline, never faking elapsed time\nstate = model.op_flow(state, dt)",
        facts: ["τ ∈ {0.1, 1, 10, 100}", "low-rank recurrence", "H / z / a persist across events"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "op_flow / op_event_jump / op_work_step / op_evidence_edit / op_option_step",
        stage: "STEP 03 / FIVE EXPLICIT OPERATORS",
        title: "Not one forward() with hidden side effects, but five operators with contracts",
        description:
          "Event flow, event jump, work step, evidence edit and option step each declare their inputs, outputs, version and writable state set. Streaming caches live across batches inside an event and the event commits exactly once; the external-execution boundary stays single-writer and idempotent, whatever the parallel neural computation does.",
        code: "state = model.op_flow(state, dt)                      # time advance and decay\nstate = model.op_event_jump(state, u_n=u_n, ...)      # one persistent event\nstate = model.op_work_step(state, goal=goal,\n                           source_mode=zero, n_microsteps=1)\nstate, info = model.op_evidence_edit(state, action=\"add\", record_id=rid)\nopt = model.op_option_step(state, drives=drives, legal_mask=mask,\n                           costs=costs, deadlines=deadlines)",
        facts: ["5 explicit operators", "an event commits once", "idempotent execution boundary"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: 'op_evidence_edit(state, action="add" | "fact_update" | "supersede" | "revoke" | "delete" | "reweight")',
        stage: "STEP 04 / REVOCABLE RIDGE EVIDENCE MEMORY",
        title: "Memory is booked per source, so revocation is an exact subtraction",
        description:
          "Each record enters the ridge sufficient statistics (A, B) as a per-source contribution instead of being blended into one shared matrix. Revocation, supersession and deletion take three different paths: revocation removes the record from active statistics, supersession keeps history and marks superseded_by, deletion zeroes everything and keeps no original text. Queries only aggregate authorised access_scope buckets.",
        code: "state, info = model.op_evidence_edit(state, action=\"revoke\", record_id=rid,\n                                     source_kind=\"external_observation\")\n# the same (record_id, revision) is accepted once; a revoked source is never rewritten\n# derived conclusions that depend on it are invalidated and enc_rev increments",
        facts: ["per-source contributions", "scope-isolated queries", "zero weight for reprints"],
        source: "taiji/event_graph_v6.py",
      },
      {
        method: "grow_bus_dim_neutral_ / grow_units_neutral_ / prune_units_equal_standing_",
        stage: "STEP 05 / 5-AXIS NEUTRAL GROWTH & EQUAL-STANDING PRUNING",
        title: "Structure can grow online, and the output does not move at birth",
        description:
          "Growth happens along five axes: unit count, per-group recurrence rank, global bus width, serial stage and expression depth, working window and evidence heads. The outgoing edges of anything new are zeroed, so Δy = 0 at birth; fixed-weight split-half gradient coherence probes filter step-to-step noise, ineffective growth locks its axis through a circuit breaker, and equal-standing pruning rolls back automatically if validation regresses.",
        code: "model.grow_bus_dim_neutral_(32)        # d_model 192 -> 224, Δy = 0\nsession.align_after_bus_growth_(32)    # subject state and policy-chain revision realign\nmodel.prune_units_equal_standing_(g, scores, prune_k=8)\n# if a growth turns out ineffective, a circuit breaker locks the axis\n# until the validation distribution shifts",
        facts: ["5 growth axes", "Δy = 0 at birth", "circuit breaker + rollback"],
        source: "taiji/v6_growth_controller.py",
      },
      {
        method: "V6SubjectSession.admit_and_step_event(...)",
        stage: "STEP 06 / 22-RULE GOVERNED RUNTIME",
        title: "The architecture, wired into a persistent, recoverable, auditable session",
        description:
          "V6SubjectSession runs one event through the seven steps of §41.12: admission and clock, predict first, consume and revise, common read, select and execute, settle and learn, commit and wait. Late events replay deterministically from snapshots, anything past the revocation horizon is downgraded to re-verification, and no receipt is ever fabricated.",
        code: "res = session.admit_and_step_event(event_id=eid, t_observed=t0, t_received=t1,\n                                   u_n=u_n, source_id=\"sensor\",\n                                   access_scope=\"public\")\nprint(res[\"proposal\"].tool_name, res[\"chain_id\"], res[\"schedule_status\"])",
        facts: ["§41.12 seven-step order", "deterministic late replay", "policy-chain revision frozen"],
        source: "taiji/event_v6_runtime.py",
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
