const GITHUB_REPOSITORY = "https://github.com/liulang5945-netizen/Seed";

const kernelSteps = [
  {
    method: "V6ByteTextOrgan.encode_patches(byte_ids, patch_size=4)",
    stage: "STEP 01 / RAW UTF-8 BYTE ORGAN & ADDITIVE BUS",
    title: "259 个字节基元，直接接到一条共享的加法事件总线",
    description:
      "文本不经过 BPE，也不经过 Transformer：0–255 原始 UTF-8 字节先嵌入、经因果卷积，再按 4 字节 patch 聚合成事件向量 u_n，投递到所有器官共享的 d_model 加法总线。总线上的每个端口都是可加项，因此扩宽总线时只需追加零通道。",
    code: "# 259 base symbols: 0..255 raw UTF-8 bytes + EOS/BOS/PAD\nu_patches = model.text_organ.encode_patches(byte_ids, patch_size=4)\n# 每个 patch 成为一次事件输入 u_n，投递到共享 d_model 加法总线\nstate = model.op_event_jump(state, u_n=u_patches[-1], goal_n=goal,\n                            action_n=action, time_emb=t_emb,\n                            source_emb=src_emb, drives=drives)",
    facts: ["259 纯字节基元", "4 字节 patch → 事件", "总线端口全部可加"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/event_graph_v6.py`,
  },
  {
    method: "V6EventGroup(d_model, u_g, rec_rank, tau_init)",
    stage: "STEP 02 / MULTI-TIMESCALE EVENT GROUPS",
    title: "四个时间尺度的事件群，各自保留跨事件的持久状态",
    description:
      "四个事件群按时间常数分层（τ = 0.1 / 1 / 10 / 100），群内单元持有持久隐态 H、膜电位 z 与自适应阈值 a，并通过低秩递归瓶颈在群内循环；群间以命名端口做加法消息传递，而不是把状态拼成一条长向量。",
    code: "# taus = (0.1, 1.0, 10.0, 100.0)；每群 u_g 个单元 + rec_rank 低秩递归\nh_norm = [scale_floor_norm_v6(hg, d_ref=self.d_ref) for hg in state.h]\nk_st = torch.stack([group.k_proj(h_norm[j]) for j, group in enumerate(self.groups)])\n# 外部时间推进：状态向各自基线指数衰减，不伪造“世界多过了时间”\nstate = model.op_flow(state, dt)",
    facts: ["τ ∈ {0.1, 1, 10, 100}", "低秩递归 rec_rank", "跨事件持久 H / z / a"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/event_graph_v6.py`,
  },
  {
    method: "op_flow / op_event_jump / op_work_step / op_evidence_edit / op_option_step",
    stage: "STEP 03 / FIVE EXPLICIT OPERATORS",
    title: "不用一个带隐式副作用的 forward()，而是五个各有合同的算子",
    description:
      "事件流、事件跳变、工作步、证据编辑与选项步各自声明输入、输出、版本与可写状态集合。事件内的流式缓存跨批保存，事件完成只提交一次；外执边界保持单写者与幂等，不因并行神经计算而取消事务限制。",
    code: "state = model.op_flow(state, dt)                      # 时间推进与衰减\nstate = model.op_event_jump(state, u_n=u_n, ...)      # 一次持久事件\nstate = model.op_work_step(state, goal=goal,\n                           source_mode=zero, n_microsteps=1)\nstate, info = model.op_evidence_edit(state, action=\"add\", record_id=rid)\nopt = model.op_option_step(state, drives=drives, legal_mask=mask,\n                           costs=costs, deadlines=deadlines)",
    facts: ["5 个显式算子", "事件只提交一次", "外执边界幂等"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/event_graph_v6.py`,
  },
  {
    method: 'op_evidence_edit(state, action="add" | "fact_update" | "supersede" | "revoke" | "delete" | "reweight")',
    stage: "STEP 04 / REVOCABLE RIDGE EVIDENCE MEMORY",
    title: "记忆按来源记账，所以撤销是一次精确的减法",
    description:
      "每条记录以“来源贡献”写入岭回归充分统计 (A, B)，而不是混进一个共享矩阵。撤销、覆盖与删除走三条不同路径：撤销移出活跃统计，覆盖保留历史并标记 superseded_by，删除彻底清零且不保留原文。查询只汇总被授权的 access_scope 桶。",
    code: 'state, info = model.op_evidence_edit(state, action="revoke", record_id=rid,\n                                     source_kind="external_observation")\n# 同一 (record_id, revision) 只接受一次；已撤销来源不会被重新写入\n# 依赖该来源的派生结论连带失效，enc_rev 递增',
    facts: ["按来源贡献记账", "作用域隔离查询", "同源转载零权重"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/event_graph_v6.py`,
  },
  {
    method: "grow_bus_dim_neutral_ / grow_units_neutral_ / prune_units_equal_standing_",
    stage: "STEP 05 / 5-AXIS NEUTRAL GROWTH & EQUAL-STANDING PRUNING",
    title: "结构可以在线长出来，而且出生那一刻输出不变",
    description:
      "生长沿五个轴发生：单元数、群内递归秩、全局总线宽度、串联阶段与表达层深度、工作窗口与证据记忆头。新增部分的出边置零，出生瞬间 Δy = 0；固定权重分半梯度相干探针过滤步间噪声，无效生长由熔断器锁轴，等权修剪在验证回退时自动回滚。",
    code: "model.grow_bus_dim_neutral_(32)        # d_model 192 -> 224，Δy = 0\nsession.align_after_bus_growth_(32)    # 主体状态与策略链版本同步对齐\nmodel.prune_units_equal_standing_(g, scores, prune_k=8)\n# 出生后若无效，熔断器锁定该轴，直到验证分布漂移才解锁",
    facts: ["5 个生长轴", "出生微扰 Δy = 0", "熔断 + 自动回滚"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/v6_growth_controller.py`,
  },
  {
    method: "V6SubjectSession.admit_and_step_event(...)",
    stage: "STEP 06 / 22-RULE GOVERNED RUNTIME",
    title: "把架构接成可持久、可恢复、可审计的主体会话",
    description:
      "V6SubjectSession 按 §41.12 的七步顺序执行一次事件：准入与时钟、先预测、消费与修订、共同读取、选择与执行、结算与学习、提交与等待。迟到事件按快照确定性回放，超出撤销窗口则降级为重新核验，绝不伪造回执。",
    code: 'res = session.admit_and_step_event(event_id=eid, t_observed=t0, t_received=t1,\n                                   u_n=u_n, source_id="sensor",\n                                   access_scope="public")\nprint(res["proposal"].tool_name, res["chain_id"], res["schedule_status"])',
    facts: ["§41.12 七步时序", "迟到事件确定性回放", "策略链版本冻结"],
    source: `${GITHUB_REPOSITORY}/blob/main/taiji/event_v6_runtime.py`,
  },
];

const ruleClusters = [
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
];

const kernelButtons = Array.from(document.querySelectorAll(".kernel-step"));
const kernelMethod = document.getElementById("kernel-method");
const kernelStage = document.getElementById("kernel-stage");
const kernelTitle = document.getElementById("kernel-title");
const kernelDescription = document.getElementById("kernel-description");
const kernelCode = document.getElementById("kernel-code");
const kernelFacts = document.getElementById("kernel-facts");
const kernelSource = document.getElementById("kernel-source");

function activateKernelStep(index) {
  const step = kernelSteps[index];
  kernelButtons.forEach((button, buttonIndex) => {
    const selected = buttonIndex === index;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  kernelMethod.textContent = step.method;
  kernelStage.textContent = step.stage;
  kernelTitle.textContent = step.title;
  kernelDescription.textContent = step.description;
  kernelCode.textContent = step.code;
  kernelFacts.replaceChildren(...step.facts.map((fact) => {
    const item = document.createElement("li");
    item.textContent = fact;
    return item;
  }));
  kernelSource.href = step.source;
  document.getElementById("kernel-detail").setAttribute("aria-labelledby", `kernel-step-${index}`);
}

kernelButtons.forEach((button, index) => {
  button.addEventListener("click", () => activateKernelStep(index));
  button.addEventListener("keydown", (event) => {
    if (!["ArrowDown", "ArrowUp", "ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    let nextIndex = index;
    if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = kernelButtons.length - 1;
    else if (["ArrowDown", "ArrowRight"].includes(event.key)) nextIndex = (index + 1) % kernelButtons.length;
    else nextIndex = (index - 1 + kernelButtons.length) % kernelButtons.length;
    activateKernelStep(nextIndex);
    kernelButtons[nextIndex].focus();
  });
});

if (kernelButtons.length === kernelSteps.length && kernelButtons.length > 0) {
  activateKernelStep(0);
}

const ruleContainer = document.getElementById("rule-clusters");

function createRuleItem(rule) {
  const item = document.createElement("li");
  const number = document.createElement("span");
  number.className = rule.redline ? "rule-no is-redline" : "rule-no";
  number.textContent = `#${rule.no}`;
  const body = document.createElement("div");
  const name = document.createElement("strong");
  name.textContent = rule.name;
  const gist = document.createElement("p");
  gist.textContent = rule.gist;
  body.append(name, gist);
  item.append(number, body);
  return item;
}

function createRuleCluster(cluster) {
  const section = document.createElement("section");
  section.className = "rule-cluster";
  const heading = document.createElement("h3");
  heading.textContent = cluster.title;
  const count = document.createElement("span");
  count.textContent = `${cluster.rules.length} 条`;
  heading.append(count);
  const list = document.createElement("ol");
  list.className = "rule-list";
  list.append(...cluster.rules.map(createRuleItem));
  section.append(heading, list);
  return section;
}

if (ruleContainer) {
  ruleContainer.replaceChildren(...ruleClusters.map(createRuleCluster));
}
