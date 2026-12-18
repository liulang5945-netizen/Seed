# 态极 V8 架构与内生动态生长设计稿（`DESIGN-TAIJI-V8`）

**文档编号**：`DESIGN-TAIJI-V8_20261212`（v1.10 六轴宏观均衡、扩窗平滑解冻、跨事件对齐与 `world_up` 唤醒、宏观轴防切除死循环、Colab L4 交接加固及阶段 B 纵向自我突破判据升级版；保留 R1–R49 全部修订；归档于 `plans/reference/DESIGN-TAIJI-V8_20261212.md`，全代际总索引见 [designs/README.md](designs/README.md)）  
**基准基线**：`E:\Seed`（`main` 分支，整合 U2 / RouteB / N31–N44 / V5 / V6 / V7 全代际档案与 `2026-12-12` 实测日志）  
**核心命题**：内生动态神经生长（Endogenous Dynamic Neural Growth）——新生长的微单元无需出生即有即时损失增益，但必须能够与老单元**平等参与训练、自主分化、越训越强并真实留存**；宏观轴与微观轴协同演进、可逆回收。  
**两大总原则**：
1. **先做减法**：仅保留跨代实证有效机制，彻底剔除 V7 堆积的启发式补丁与已证伪路径；
2. **极少硬底线，极大演化空间**：只对物理/数学不变式（出生中性、防数值崩溃）设硬底线；对分化速度、预激活范围、结算留存与轴冷却全面**去死阈值化**，改为软连续过渡、相对/自适应基线与“宽进 + 全池自然竞争”，避免过严的青春期考核提前掐死慢熟好单元。

### v1.2 修订记录（对照 V7 `main` 实测复核，2026-12-12 20:10）

| # | 位置 | 修订内容 | 依据 |
|---|---|---|---|
| R1 | §4.1 | **`W_out` 必须与 `P` 一起对半**：`z_lat = Σ_u Z_u·W_out[u]` 是跨单元求和，孪生克隆不动会让 `z_lat` 翻倍、零扰动失效（有限偏差，非二阶）。`M_z` 经查为逐单元使用（不求和），克隆即精确。 | V7 `step_patch_batched` 的 `z_lat = bmm(Z, W_out_w)`；V7 `grow_units_split_` 前向实测 max\|Δlogits\|=5.4e-7 |
| R2 | §4.2 | 动量继承改为**缩放不变的写法**：Adam 只依赖 `m/√v`，故 `(m,v)` 与 `(αm,α²v)` 等价；删除 `v_{p_±} = ¼v_{p_*} + ε_floor·median(v)` 中的**加性 floor**（破坏不变性），改为对 `v` 下界做纯缩放式裁剪。 | Adam 逐坐标归一化；V7 R 侧分裂实测 `m/√v` 与父同尺度 |
| R3 | §4.2 | 局部 LR 助推首轮 **cap 2×**（原稿 2–3× 取上限），`T_boost=1000`。 | V7 catch-up 实测：4× 会在 b8 上加速越过有用区（§9.7 A/B） |
| R4 | §4.4 | **V8 v1 不上软 RMS 损失惩罚**，改用**分组一次性可逆解饱和**（`W_w/W_bias/P` 同除 4）；软气囊降为 ablation。 | V7 实测：÷4 解饱和 `Δval≈+8e-3`、100–200 步收回，梯度因子 0.10→0.57；加入损失项属未验证目标改写 |
| R5 | §4.3 | 明确 `merge_units_v8_` 的**精确还原条件**：`W_out,+ + W_out,- = W_out,*`、`P,+ + P,- = P,*`、`R` 取均值、逐单元参数（`c_bias/b_raw/eta_raw/M_z/gamma_*`）取均值（出生时即父值）。 | 本稿 R1 的对半规则；`M_z` 逐单元 |
| R6 | §4.3 | 记录**仪器要求**：V7 的 cohort 判决记录的是 `remove_dval`（对 P 侧分裂有 `±αd_p` 抵消假阳性），V8 必须记录 `merge_dval`。 | 本稿 §2 问题 6；V7 `2d9166d0a` |
| R7 | §6 | 新增 **阶段 A0**（bench 级 4 臂，先于 V8 建包）与 `--force-grow` 要求、控制器状态持久化验收。 | V7 R3：自然调度下 4–6k 步窗口可能零生长 |
| R8 | §1.2 | `split_R`（`ae1e31b97`）的判定由「证伪」精确为「**锁死、不可分化**」：实测孪生满尺度、`remove_cohort +1.6e-3`、`fisher_ratio 1.36`，只是 `cos` 恒 0.9984；它不是无价值，而是不能分化成两个功能单元。 | `split_vs_rscale.log` 500/1000/2000 步 |

### v1.3 修订记录（多轮数学推导复核 + 真实 checkpoint 数值对证，2026-12-12 20:40）

| # | 位置 | 修订内容 | 数值证据 |
|---|---|---|---|
| R9 | §5 INV-1 | 分裂中性的判据改为**相对量**：`max|Δlogits| ≤ 1e-5 · max|logits|`（原「<1e-6」在真实模型上过紧）。 | 真实 checkpoint（step 50,681，b8×L256）：`W_out` 对半时 `max|Δlogits|=5.7e-5`（相对 6e-6）；**不减半时 1.836e-1**（函数被破坏） |
| R10 | §4.1 | `d_p` 取**滞后加权残差** `M_eff = Σ_k h_k M_k` 的主方向（与出生梯度公式同一矩阵），正交化于 `p_*`；反对称梯度闭式 `g_{r+} − g_{r−} = 2α·M_eff·d_p`。原稿用瞬时 `(δᵀd_p)(1−z²)x` 是「静态 tanh」近似，欠了活单元的时变门控与迹核。 | 实测 `cos(实测差, 2α M_eff d_p)=0.8939`；幅值比 0.19（差在活单元 c/v 时变核）；对 α 严格线性（0.125→0.25 时差值 3.664e-3→7.328e-3） |
| R11 | §4.1 | `α` 首轮取**上限** `0.5‖p_*‖`（原文 0.15–0.35）：保中性对任意 α 恒成立，而分化速率 ∝ α。 | 推导 `g_+−g_− ∝ 2α`；实测线性成立 |
| R12 | §4.2 / §6 | 恢复局部 LR 助推 **2.0–3.0×**（v1.2 的 cap 2× 过保守），并把速率闭式写成设计依据：`|Δr|(t) ≈ lr·SNR_a·t`、`cos(t) = (|r|²−|Δr|²/4)/(|r|²+|Δr|²/4)`。 | 真实模型：`SNR_a = 0.731`（对称部分 0.324）；`lr=1e-4, t=2000 → cos≈0.991`；2× → 0.965；3× → 0.924。与稿子沙盒的 0.9912（1×）与 0.9136（3×）独立吻合 |
| R13 | §4.3 | `merge_dval` 的含义精确化：分化后 `r_merge = (r_++r_-)/2` 是**第三个函数**（不是父单元），因此它度量的是「秩‑2 双生对 vs 其秩‑1 平均」的价值；`t=0` 时因 `p_+ + p_- = p_*`、`W_out` 对半相加复原而严格为 0。 | 出生实测 `merge_dval = −1.49e-8`；`remove_dval = +1.19e-3`（假阳性量化） |
| R14 | §4.2 | 记录平权性实测：分裂后孪生的**读出梯度差恒为 0**（`‖gP_+−gP_-‖=0.0`）；**对称输入梯度之和恰等于拆分前父单元的梯度**（cos 1.0000、均值比 0.5000）⇒ Adam 下每个孪生与父同尺度。 | 真实 checkpoint，4 批均值 |

### v1.4 修订记录（历代档案考证 + 第二轮数学推导收束，2026-12-12 23:00）

四路只读考证（U2 线 / N33–N44 线 / V5–V6 线 / 治理与稳定性线）逐条对证 §1 世代清单的原始档案；下表 R15–R24 同时覆盖第二轮数学推导的四条新闭式。

| # | 位置 | 修订内容 | 依据 |
|---|---|---|---|
| R15 | §1.1 U2 行 / §4.1 | U2 线五处考证修正：① 证伪的是**双零出生**（`r_new=0` 且 `p_new=0` ⇒ 梯度全零、永久死单元，D-45），非单 `r_new=0`；修复为活入口出生（`p_new=0` + `r` 继承截断 ±0.3）+ 存活门（p 第 1 步 / r 第 2+ 步梯度非零）；② `split_unit`（`p` 对半 + `r` 继承）**未确立分化**——判决 `unit_split_merge_absent`，D-120 关轴「共享读出下的单元分裂→分化必然复制而非分化」，pair 相关系数 0.985/0.992/0.979，与 V7 `cos 0.9984` **两代同锁**；③ 确立的只有 `merge` 无损（实测 `merge_delta` 0.0/0.0/−0.03125、`merge_lossless=true`；「≤0.02」是预注册门，非测量值）；④ `birth_direction.py` 属 **09.6.4 LivingCore 线**非 U2/S0；⑤ `read_gate` **效应量** +0.484/+0.470（无门水位 0.5156/0.5299） | `MEMO-TAIJI_U2_22_7_0_LIFECYCLE` §8、`DECISION-LEDGER` D-119/D-120、`reports/archive/legacy_n1_n30/taiji_u2_split_merge_20261120.json`、`RESULT-TAIJI_U2_FAIR_BASELINE_M3_20261123.md` |
| R16 | §1.1 N33/N44/V5/V6 行 | 出处修正：N44 主实现 `012d98cc8`（`ddd595ee8` 为次日加固：取消 5% 强制配额 + `recycle_max_retention_drop` 门禁）；`N33.3.91 REQUIRED-INPLACE` 出自 `MEMO-N35-SCOPE-REEVAL_20261126.md`；`v6_self_calibration.py`（`resting_equilibrium`）随 `2cb0003c3` 入库（非 `3d6c64897`）；V5 奇偶相干 + Taylor + SVD 信用出生引入于 `1a8bcfd2a`（`64d692624` 为 float64 确定性修复：float32 奇异值与舍入噪声同阶 → CI 平台掷硬币） | 各档案 + git log 考证 |
| R17 | §4.3 | **merge 算子域收紧**（台账 M34 否定定理：「任意两个单位都可函数中性合并」的全称表述已证伪，仅完全等价的复制单位可逆合并）——`merge_units_v8_` 限定为注册双生对的专用算子，非孪生对不提供无损保证且默认禁用；**修剪-合并执行规则**：未分化对（`cos ≥ 0.99`）的单孪生修剪必须以 merge-into-sibling 执行（V7 `prune_units_equal_standing_` 的 `protected` 参数承载窗内保护），禁止裸切——裸切留下未抵消的 `±αd_p` 偏差（实测出生单切 `remove_dval +1.19e-3`）且随分化增长；merge-into-sibling 的代价恰好记在 `merge_dval` 上（未分化对在噪声带内） | `INVARIANT-LEDGER` M34；`taiji/v7/model.py:1769`（`protected` 参数考证） |
| R18 | §4.3 | **ε_noise 定标**：首轮锚定 **5e-4**（V6 `resting_equilibrium` 的 `resist_tol` 同型配对试探判据先例）；A0 中以批级配对 SE 重标定：逐批记 `d_b = L_b(merged) − L_b(current)`，`SE = std(d_b)/√n_batches`，取 `ε_noise = 2·SE`。出生时逐批 `d_b ≡ 0`（合并逐位还原父，实测均值 −1.49e-8）⇒ ε_noise 是**时变量**（浮点级起步、随分化增长），不写死常数 | `taiji/v6_self_calibration.py:38`；`_eval_val_v7` 逐批结构考证 |
| R19 | §4.3 | **merge_dval 轨迹闭式**：分化后对函数 = 父函数 + `α·(J_Z Δr)·d_pᵀ`（J_Z 为门控-迹核雅可比，与 M_eff 同核），合并后只剩父函数——**合并丢掉的恰是反对称分量**：`merge_dval(t) ≈ ⟨∂L/∂cand, α(J_ZΔr)d_pᵀ⟩ ∝ α·η_eff·SNR_a·t`，沿观察窗线性增长；三态判据的显现时间 `t* ≈ ε_noise/(α·η_eff·SNR_a·C_align)`。A0 可证伪预测：3× 助推下 merge_dval 应在窗内越过 +ε_noise 且斜率与 \|Δr\| 同步 | 本稿 §4.1 闭式 + R10 实测；U2 旁证：一 seed `merge_delta −0.03125`（合并收回对训练的伤害） |
| R20 | §4.2 | **动量继承升级为归纳恒等**：对称窗内（无助推、反对称项 ≪ 对称项）孪生梯度流 `g_± = ½g_父` ⇒ 继承 `(½m, ¼v)` 后由归纳法 `(m_t, v_t) ≡ (½m_父(t), ¼v_父(t))` 逐坐标恒成立——孪生轨迹 = 父反事实轨迹的**逐位续轨**（非仅出生时同量级，±10% 验收带随之升级）；台账 §10 两层继承判据的硬层（同 seed 同数据逐位恢复）由此成为无助推配置下的单元测试。Adam ε 对缩放不变性的破坏 ≤ ~(c−1)·ε/√v̂ ≈ 1e-6 相对（√v̂ 实测 ~2e-3），加性 floor 的破坏是 O(1) 级——R2 的删除定量成立；台账 M32「对称复制不增加独立功能；Adam 轨迹不必等价」的后半句由动量继承补齐为「可以等价」；助推对称施加于两孪生，保持孪生-孪生平权而**有意**打破孪生-父续轨 | 归纳证明 + §9.8 `exp_avg ≈ 2e-3` 实测；`INVARIANT-LEDGER` §10、M32 |
| R21 | §4.2 新增第 3 条 | **新宏观层追赶规格**（稿子此前缺失，V8 注册案有、稿子无）：独立 `param_group`（原生 step=0）+ 尾段追赶。统一速率律 `\|Δθ\|(t) ≈ η_eff·SNR·t` 表明：尾段出生（`cur_lr ≈ 0.1·peak`）无追赶 2,000 步位移仅 ~1e-2，低于输出门功能尺度（0.1–0.3）；注册案 target 0.20·peak 位移 ~2e-2 仍临界。**建议 v1 取 target 0.5·peak、cap 2×**（V7 实证存活的宏观轴出生均发生在 `cur_lr ≥ 0.5·peak` 高 LR 区段，深尾段尚无实证存活数据——此规格留 owner 裁定）。同一条速率律统一四个量程：零出生 2% 饱和墙（SNR≈0.01–0.02）、孪生分化（SNR_a=0.731、3× → cos 0.92）、宏观层追赶、wide-in 观察窗（须 ≥ t*） | §9.8 增长律 + §4.1 速率闭式 + V7 宏观存活记录考证 |
| R22 | §4.3 新增第 4 条 | **wide-in 安全护栏**：全池平权修剪对**结构化冗余盲视**（每孪生单独高效用，N44 教训在无孪生池上成立、在有孪生池上不自动成立）。三条软护栏（软退避、不硬锁）：① 每次生长事件分裂 ≤ 2 对；② 谱系守卫——不分裂仍处未分化态的孪生对成员（防克隆链）；③ 未分化孪生占比 > 25% 时下一次分裂顺延一个周期。结算按对调度、独立于生长日历 | N44 机制考证（影子试删三级回退：全网合批 → 逐群/半批隔离 → 超门整周期拒绝）+ fisher 1.04–1.36 实测 |
| R23 | §5 / §6 | **稳定性与治理边界**：稳定性证明为固定门 / 固定配置 / 不含训练 / 不含变维的有限时域扰动分析——分裂、合并、3× 助推均在其域外（台账 §107：改读取/出生接口需重推公式重签恢复）；V8 只主张**实测有界瞬态**，不从局部中性推出闭环稳定（M06 反例 `ρ(BA)=9/4+√5>1`）；台账 §106 克隆规则「循环复制须复制状态及所有关联边并**按源复制数分配出权**」——V8 分裂清单正是其精确实现；D16-56「只证明不启用即零扰动，不证明开启生长后无害」= 阶段 A/B 存在的登记理由；INV-1 为逐事件仪器测量，按 MATH-ADJUDICATION §10 原则「不能用行为容差消解错误等式」——此界只覆盖浮点舍入、不豁免代数误差（U2 教训：出生中性只在投影参数域内成立，D-42→D-44）；A0 四臂旋钮预注册后只读（D16-34⑧）、证据文件用新名不复用 `split_vs_rscale.*`（台账 §8 硬规则） | `PROOF-TAIJI_JOINT_FINITE_TIME_STABILITY_20261117`；`INVARIANT-LEDGER` §106/§107、D16-56、M06；`MATH-ADJUDICATION_CORE_GRAPH_20261104` §10 |
| R24 | §6 阶段 B | **同参数量预分配对照臂**（U2 等算力终局教训：信用出生 0.6425 输给预分配 0.6750、`growth_benefit_not_established_in_package_22`，尽管方向信用真实——胜盲选/置换/GradMax ~+0.12；「容量有用，但预分配同样容量更划算」）——没有此臂，即使 V8 > V7 也不构成生长收益成立；裁定档位沿用诚实三档（增益 / parity / absent，N34.9.90 `confirm_parity` 先例：「净收益未成立、亦无害」不是失败档）；判据只认绝对净贡献型（`merge_dval` / 终点 bpb 差），份额型门已被 LivingCore 判 non-discriminating（随机方向也过 `newborn_share ≥ 1e-4`；parts=5 时绝对净贡献门 +1.739e-4 NLL 才有效） | `RESULT-TAIJI_U2_22_7_WINDOW_20261120`、`MEMO-TAIJI_U2_GROWTH_BENEFIT_VERDICT_20261120`；`RESULT-N34-9-90`；`delivery-runs/20261101-n-goal-coverage` |

### v1.5 修订记录（owner 复核勘误：读出侧反例 + 内部同步 + 边界补丁 + 追赶定稿，2026-12-12 深夜）

| # | 位置 | 修订内容 | 依据 |
|---|---|---|---|
| R25 | §4.2 / §7.2 | **读出侧反例修正（owner 复核，硬伤）**：R20 的「逐位续轨」只在 **R 侧**成立——读出侧 $\partial L/\partial P_\pm = \partial L/\partial P_*$、$\partial L/\partial W_{\text{out},\pm} = \partial L/\partial W_{\text{out},*}$（**对半在权重不在梯度**，每支见父全量梯度），1.0/1.0 继承下各走 1× 父步长，**等效和以 2× 漂移**：$p_+(1)+p_-(1) = p_*(0) - 2\eta u_p \ne p_*(1)$，全网逐位等价不成立（第 1 步前向 logits 即偏离一个父步长）。修正采**修法一**：台账 §10 硬层测试精确限定为「**R 侧逐位恢复 + 读出侧每支与父同尺度（等效和 2×）**」；2× 是「两个活单元共享一份函数」的设计语义（注册案原文即孪生级平权），非缺陷；分化后 $Z_+ \ne Z_-$ 读出梯度自然解耦，2× 只是对称窗内的对偶性质；`--half-readout-lr` 仅记为未来隔离实验的仪器旗标、不作默认 | owner 反例推导（2026-12-12 深夜）；R14 实测输入侧梯度比 0.5 / 读出侧 1.0 相印证 |
| R26 | §4.2 | 读出侧动量继承**显式并列 `W_out`**：`∂L/∂W_out,± = ∂L/∂W_out,*`（`z_lat` 上游 delta 不减半、`Z_± = Z_*`）⇒ `P` 与 `W_out` 均 1.0/1.0 拷贝——避免实现漏接 `W_out` | owner 指示；`z_lat = Σ_u Z_u W_out[u]` 前向 |
| R27 | §5 破缺幅度行 | **同步残留旧值**：`κ_p = (0.15+0.20·coh)‖p_*‖`、`M_lr=2.0` → **`α = (0.15+0.35·coh)·‖p_*‖`、首轮取上限 `0.5‖p_*‖`（R11）**；**`M_lr` 首轮 3.0（R12）** | v1.2/v1.3 已改正文、§5 表漏改 |
| R28 | §7.2 第 1 条 / §3 第 2 点 / §4.5 Round 3B/4B | **同步残留**：INV-1 单测判据 `<1e-6` → **相对判据 `max\|Δlogits\| ≤ 1e-5·max\|logits\|`（R9，实测 5.7e-5 绝对 / 相对 6e-6）**；「定稿宽自由区软 RMS 安全气囊」→「宽自由区；v1 主用**可逆解饱和**、软 RMS 气囊降为 ablation（R4）」 | 同上 |
| R29 | §4.3 | **`ε_noise = max(ε_fp, 2·SE)`**，`ε_fp = 1e-5` 浮点保底——全程未分化对的 SE 停在 ~1e-8 舍入级，防 FP32 非结合律随机触发「明确有害」；既不卡死阈值又防舍入误判 | owner 边界补丁；R18 的 SE 公式在零分化处退化 |
| R30 | §4.2 第 3 条 | **owner 裁定（定稿）**：新宏观层追赶 **`target = 0.5·peak、cap 2×`**——「宽松但稳妥」：比 0.20·peak 合理（位移充足），cap 2× 不会像 4× 那样打飞主干 | owner 指示（2026-12-12 深夜） |
| R31 | §6（全局） | **owner 裁定（2026-12-13 凌晨）：V8 与 V7 彻底切割、从 step 0 干净开跑**。① A0 借 `best_v7.pt` 定性为「借旧车架的台架试车」——机制层结论保留（锁/破缺的 SNR 签名 −0.095 vs +0.452、速率闭式 3e-4、INV-1 9.9e-7），**处置性判决对微单元轴不绑定**（旧壳是 58k 步收敛、带 V7 全部历史包袱的定型态，本就难以公平测 V8 从 0 生长）；A0' 停跑、不再在旧底座上折腾。② V8 建包原则改为**自含抽取**：彻底扔掉 V7 微补丁链/硬锁控制器/零出生/r_scale/split_R/旧 checkpoint；只抽取底层引擎件——V5 五算子内核语义、V6 命名加法总线、V7 纯工程加速件（3D 向量化、DeltaNet 表达面、零开销稳态门、宏观零扰动扩宽）——抽出来是因为它们是态极自己跑通的引擎，重写也是写回一样的东西。③ 对照协议改为**端到端平行**：V7 彻底封存为纯对照组（不动、不再借底座），V8 从 step 0 按 P 侧分裂 + 宽进全池竞争 + 跨轴联动 + 软退避干跑完整曲线，与 V7 端到端对照。**力学注记**：A0 的终点 SNR 0.452（收敛态残差弱）反证 from-zero 协议的机械优势——生长事件发生在高残差的早中期态，孪生分化的 SNR 环境优于 A0 的旧壳终点 | owner 指示（2026-12-13 凌晨）；A0 机制层证据 `data/v8_a0_20261213/` |

### v1.6–v1.8 修订记录（建包落地、R1 自由曲线反馈、R2 统一协议与语料直构小种子，2026-12-13）

| # | 位置 | 修订内容 | 实测 / 实现依据 |
|---|---|---|---|
| R32 | §6 / §7.1 | **V8 自含包落地与 R1 自由曲线反馈**：完成 `taiji/v8/`、训练器 [train_v8_stage1.py](../../scripts/training/train_v8_stage1.py) 与单测落地（35/35）。R1（`v7_seed_224`，从零开训）实测：step 4,000 强制孪生出生（`M_eff top8 = 0.9948`）；对 1（`g1_u5 -> v8s/0`）于 step 6,800 触发 `merge`（`+1.12e-5 > ε_fp`）；对 2（`g1_u57 -> v8s/1`）持续分化至 `cos_r = 0.8805` 后于 step 12,800 等权修剪按站位裸切回收，两条退出路径均实测闭合且零未分化裸切。同时暴露前 19,200 步 `[96×4] → [48×4]` 持续慢瘦身、二次型 `0.15·med(F)` 移动中位数棘轮及微轴长窗口缺口；step 26,800 自然触发 `expr_layer 1→2`（`5.91M→6.42M`），step 27,600 `val=1.4290 / bpb=2.0616` 仍在续训。 | `data/v8_stage1_r1/`（`growth_receipts.jsonl` / `twin_settlements.jsonl` / `prune_receipts.jsonl`） |
| R33 | §4.6 | **Stage-A 纯前向数据闭式种子基座**：新增 [analytic_seed.py](../../taiji/v8/analytic_seed.py)（字节共现嵌入 → 多尺度事件核岭回归闭式解 → 残差 LM 岭回归/IRLS）与中文基准 [bench_v8_analytic_seed_zh.py](../../scripts/training/bench_v8_analytic_seed_zh.py)；初版借用 `v7_seed_224` 大骨架的旧 bench 产物现已按 R39 删除并重做为直接面向语料推导的紧凑小参数模型。 | [analytic_seed.py](../../taiji/v8/analytic_seed.py)、[test_v8_analytic_seed_20261213.py](../../tests/test_v8_analytic_seed_20261213.py) |
| R34 | §4.6 | **优化作用量时钟 $\Lambda = \sum_k \eta_{\text{eff}}(k)$ 统一节拍**：消除原始步数与字节吞吐节拍在余弦 LR 尾部产生假平台与跨 batch/LR 尺度漂移的缺陷。在 `opt_action_mode=True` 下，`Lambda` 统一驱动评估（`eval_action_budget=0.04`）、非均匀 `x_values` Newey–West 回归 $d(\text{val\_loss})/d\Lambda$（`min_val_slope_per_action=0.008`、`min_train_slope_per_action=0.005`、`plateau_lcb_margin_per_action=0.04`）、生长冷却（`0.20`）、预热（`0.06`）、孪生助推（`0.35`）、孪生结算窗（`0.40`）与稳态沉淀（`0.30–0.60`），连同 `r2_clock_state` / `calib_ctrl_state` 持久化进 checkpoint。 | [growth_controller.py](../../taiji/v8/growth_controller.py)、[homeostasis.py](../../taiji/v8/homeostasis.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py) |
| R35 | §4.6 | **一阶死单元修剪、最小批量前置预检与稳态指数退避**：用一阶重要性幅度判据 $\sqrt{F} < 0.10\cdot\mathrm{median}(\sqrt{F})$ 且 $\sqrt{F}/\sum\sqrt{F} < 0.15/u_g$（`select_dead_indices`）取代二次型 `0.15·med(F)`，消除健康小活单元误伤；`r2_prune_mode` 在 24 批验证与胶囊快照前预检全群候选总数，不足 `prune_min_batch=4` 零开销跳过；空检/跳过时按 `1×→2×→4×`（`prune_backoff_max_mult=4`）指数退避（实剪后复位 `1×`）。 | [growth_controller.py](../../taiji/v8/growth_controller.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py) |
| R36 | §4.6 | **真实容量上限门控 `capacity_ceiling_gate`**：微单元生长前校验高压力组满足 `dead_frac <= 0.05`（`max_dead_unit_frac_for_growth=0.05`）且当前观察窗内无批量冗余修剪（`last_prune_action < action_window[0]`），否则返回 `capacity_ceiling_unmet`，确保先出清真实冗余再扩容。 | [growth_controller.py](../../taiji/v8/growth_controller.py) |
| R37 | §4.3 / §4.6 | **R2 孪生生命周期与训练主循环修复**：① 修复 `settle_pair` 的 `"keep"` 分支未标记退出导致的无限重测（标记 `settled="keep"` 并退出复测/保护/backlog）；② 开启 `r2_twin_lifecycle` 后，`defer` 对由 `protected_twin_units` 保护免剪，满 `twin_max_defers=2`（3 个完整 $\Lambda$ 窗口）仍处中性带即升级 `"graduate_neutral"` 与老单元长期共训；③ `_verify_cohorts` 跳过 V7 `"unit"` 留存锁（保留 `"rank"`）；④ 修复 `train_v8_stage1.py` 定期评估误用 `args.eval_every`（改为 `is_scheduled_eval`）、修剪/切除由 `warmup_mgr.clear()` 改为 `prune_invalid(...)`、并固定 `latest_v8.pt` 在 eval 末尾落盘。 | [growth_controller.py](../../taiji/v8/growth_controller.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_r2_protocol_20261213.py](../../tests/test_v8_r2_protocol_20261213.py)（7/7） |
| R38 | §5 / §6 / §7 | **实现类名映射与门禁口径对齐**：代码中自含包沿 `V7EventGraphCore`、`V7GrowthController`、`V7HomeostasisController`、`TaijiEventGraphV8` 类名，全部 R2 能力均以 opt-in 开关与 CLI `--r2-protocol` 接入，保持既有 V8 单测 100% 向后兼容；§7.2 仅勾选已由代码与自动化回归锁死的条目。 | 6 套 V8 测试共 `51` 项全绿、`black/ruff/mypy` 全过 |
| R39 | §4.6 / §6 / §7 | **语料直构紧凑小参数拓扑与 R2 默认切轨**：删去 R2 对固定 `5.92M` `v7_seed_224` 预设的依赖；新增 `V8CorpusTopologySpec`、`analyze_v8_corpus_spectrum`（不重叠滑窗＋同 Unigram 随机置换零假设 Marchenko–Pastur 去噪门 `null_margin=1.10`，避免小语料重采样虚高信噪比）、`derive_v8_corpus_topology`、语料滞后能量自适应分配 `_allocate_head_lags` 与 `build_v8_corpus_seed_model`。`--r2-protocol` 未显式指定 `--preset` 时自动启用 `--corpus-seed`，并新增 `_resolve_prune_min_units` 自适应修剪地板（`u < 48` 取 `max(8, min_u // 2)` 并跨 `--resume` 持久化）。真实 `v9` 中文语料推出 **`1,210,426`（`1.21M`）** 紧凑拓扑（`d_model=96, d_cog=48, units=[24×4], rec_rank=[8×4], byte_emb=48, mem=24, wb=32`，滞后分配 `[9,8,8,7]`）；`bench_v8_analytic_seed_zh.py` (`v2`) 实测 Step 0 `r1_val=2.9820 / 4.3022 bpb`（同拓扑随机对照 `5.5940 / 8.0704`、`organ_bus_gain=+0.1813`、`tanh'_cand=0.914`、`|cosR|=0.00000`），100 步 AdamW 达 `r1_val=2.7463 / 3.9621 bpb`（随机 `4.0990 / 5.9137`、`fast_val 2.7824 vs 4.1788`）（**冷启/短程读数，长程收益留待阶段 B 曲线验证**）。 | [analytic_seed.py](../../taiji/v8/analytic_seed.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、`data/v8_analytic_seed_bench/report.json` (`v2`) |

### v1.9 修订记录（无损吞吐加速、R1 收官、R2 四轴生长与因果消融实测、0~1 连续软校准及 P 去相关/抗拥挤 d_p，2026-12-14）

| # | 位置 | 修订内容 | 实测 / 实现依据 |
|---|---|---|---|
| R40 | §3 / §7.1 / §7.2 | **CPU 与 GPU 无损吞吐加速**：围绕前/反向热点与主机/设备同步做数学等价重写——`rsqrt` 归一化、融合静态 GEMM + 3D `bmm` 组间注意力 + `_safe_lerp`、DeltaNet chunked 3D `bmm` + `_get_deltanet_masks` / `_get_ec_masks` 缓存 + `s0_is_zero` 快速路径、选择性 `V7HomeostaticGateBank` (`set_tracked_axes`)、单遍 `PrefixEnergyTracker.observe`、`observe_step(..., defer_sync=True)` 与单同步 `project_elastic_gradients_`、`_HostBatchBuffer`、以及 CUDA 可选 `_build_adamw_v8`（fused AdamW）/ TF32 / `_Stage1CompiledLM`。本机 4 线程 CPU 基准：`R2_1.2M` **10,664.8 → 15,040.8 bps（`+41.0%`，`1.41×`）**，`R1_6.4M` **3,044.0 → 4,351.6 bps（`+43.0%`，`1.43×`）**；CUDA 路径已完成代码校验与单测覆盖（尚待云端 GPU 实机吞吐实测）。 | `taiji/v8/{elastic,homeostasis,event_core,expr_plane,model,growth_controller}.py`、[bench_v8_throughput.py](../../scripts/training/bench_v8_throughput.py)、[test_v8_throughput_parity_20261213.py](../../tests/test_v8_throughput_parity_20261213.py)、`data/v8_throughput_bench/{baseline_before,after_opt}.json` |
| R41 | §4.6 / §6 / §7.1 | **R1 全程收官归因 + 放开 R2 平台阈值与微轴让位**：① R1（`e5f6661aa`，58,081 步完赛）收至 `val=1.3377 / bpb=1.9298`（`best=1.3374 @57,200`、`6.72M` 参，比 V7 R3 `9.20M` 少 `-27%`），6 生长 + 7 修剪，证明定理 1 五通道闭环但暴露过热 `units` 吸走宏观窗与深尾 `merge_undiff` 问题；② 首轮 `1.21M` R2 按严格阈值 `0.008 / 0.005 / 0.04` 跑完 58,081 步零生长零修剪（`val=1.5745 / bpb=2.2715`）；③ R2 协议随之将默认平台门限放开为 `min_val_slope_per_action=0.030`、`min_train_slope_per_action=0.025`、`plateau_lcb_margin_per_action=0.10`、`grow_max_consecutive_units=1`（`--r2-protocol`），并令 `settle_pair` 在 `merge` / `merge_undiff` 时置位 `micro_verification_failed=True` 将下一窗让位宏观轴。 | `data/v8_stage1_r1/`（`e5f6661aa`）、`data/v8_stage1_r2/metrics.jsonl:241`、[growth_controller.py](../../taiji/v8/growth_controller.py)、[test_v8_r2_protocol_20261213.py](../../tests/test_v8_r2_protocol_20261213.py) |
| R42 | §6 / §7.1 | **R2 接训四轴自然生长、因果深度消融与 117 单元全检实测**：从 `58,081` 新余弦（`3e-4→3e-5`）接训至 `step=94,175`（余弦约 62% 进程，进行中），实测触发 **11 次自然生长覆盖全部四条骨干轴**（`units@58287`、`expr 1→2@60036`、`units@61777`、`serial 1→2@63939`、`units@66276`、`bus_dim 96→128@67960` 且 `d_ref` 滑移退火 `96.0→128.0`、`units@71901`、`expr 2→3@73744`、`units@78547`、`serial 2→3@87553`、`units@91014`）与 2 次稳态回弹（`serial_stage[1]` `1.0→0.75→0.50→0.75@82085→1.00@84780`），参数 `1.21M → 2.30M`，`val/bpb` 从 `1.5745 / 2.2715` 降至 `1.4133 / 2.0390`（`best 1.4126 @93,832`）。专项因果消融证实非表面堆参：`expr_layer[1]` 置零 `dval` 从 `+0.05878` 升至 `+0.13692 (+0.1975 bpb)`、`bus_head[3]` `+0.09637 (+0.1390 bpb)`、`serial_stage[1]` 从 `+0.00065` 暴涨 13× 至 `+0.00853`，W1+2 成熟孪生 `cosR` 展宽到 `0.693–0.870`、`merge_dval +0.00046→+0.00067`；同时 117 单元体检在 `0/117` 死单元、`0/117` 饱和（`mean tanh'=0.785`）、`|cosR|=0.089–0.107` 之外，**揭露慢群 `P` 在老 96 维读出低秩集中**（G2 `er_P=4.7/32`、G3 `er_P=6.5/32`，而新 32 维 `er_P=17.4/16.3`），直接催生 R44。 | `data/v8_stage1_r2/{growth_receipts,calibration_receipts,twin_settlements,metrics}.jsonl`（本机进行中读数，非阶段 B 终局） |
| R43 | §3 / §4.6 / §5 / §7.2 | **连续 `0~1` 软归位与按需比例软回弹自校准**：在 `V7HomeostasisController`（[homeostasis.py](../../taiji/v8/homeostasis.py)）中将离散 `0.25` 阶梯改造成连续 `0~1` 软调节——新增 `"homing"` 状态与区间保护割线/二分求根（`_next_homing_gate`、`_step_homing`、`_finalize_homing_gate`，`min_gate_tol=0.03`、`--calib-min-gate-tol`）将门停在真实承重连续驻留点 $g^*\in(0,1)$；回弹改用 `soft_rebound=True` 按阻力梯度比例缓升 `clamp(|sens_ema|·100, 0.05, 0.15)` 并在距 `1.0 ≤ min_gate_tol` 时无缝贴合 `1.0`；双模（autograd + ABBA SPSA）及旧 checkpoint 兼容反序列化一并锁入单测。 | [homeostasis.py](../../taiji/v8/homeostasis.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_soft_calib_and_p_decorr_20261214.py](../../tests/test_v8_soft_calib_and_p_decorr_20261214.py) |
| R44 | §4.1 / §4.6 / §5 / §7.2 | **边界合页行归一化 `P` 去相关 + 定理 1 抗拥挤广义 Rayleigh 商 `d_p`**：针对 R42 检出的慢群 `P` 低秩集中，① 新增 [compute_event_core_p_decorr_loss](../../taiji/v8/event_core.py#L1477-L1506)（`--p-decorr-weight` 在 `--r2-protocol` 下默认 `1e-3`、非 R2 默认 `0.0`，`--p-decorr-margin 0.25`），仅在活跃切片 `core.P[g, :u_counts[g], :d_active]` 内惩罚 `|cos(p_i, p_j)| > margin` 的余弦对（宽容自由带内零惩罚、不扰填充槽），与 Round 4C 证伪的「强制双生排斥」不同；② 在 `_d_p_directions`（`twin_dp_crowding_beta=2.0`，`--twin-dp-crowding-beta`）按 $C_g = I_d + \frac{\beta}{U_g}\hat{P}_g^\top \hat{P}_g$ 对 $M_{\text{eff}}$ 右白化再回映正交化于 $p_*$，在不破坏精确 `P[s]+P[d]==p_*` INV-1 零扰动与高能方向性的前提下避免新孪生继续扎堆旧 `P` 少数主方向。热重启 R2（`step=94,175 ->`，新机制生效）已验证平稳起跑（`step=94,525 val=1.4109 / bpb=2.0355`）。 | [event_core.py](../../taiji/v8/event_core.py)、[growth_controller.py](../../taiji/v8/growth_controller.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_soft_calib_and_p_decorr_20261214.py](../../tests/test_v8_soft_calib_and_p_decorr_20261214.py) |

### v1.10 修订记录（六轴宏观均衡 + 扩窗平滑解冻 + 跨事件对齐与 `world_up` 唤醒 + 阶段 B 纵向自我突破判据 + 防切除死循环 + Colab L4 交接加固与实卡首轮收官，2026-12-15–2026-12-18）

| # | 位置 | 修订内容 | 实测 / 实现依据 |
|---|---|---|---|
| R45 | §3 / §4.6 / §7.2 | **六轴宏观均衡轮转 + 扩窗偏置平滑解冻**：解决 R2 前 `146k` 步评测揭露的 `window / evidence_head / cog_dim` 被 `expr / serial / bus` 长期饿死与新扩工作窗口 `-20.0` 偏置梯冻陷阱——① `_plan_macro_axis` 将 `window`（`win_tier = max(2, 1 + work_buffer_cap // w_step)`）、`evidence_head`（`ev_tier = max(2, len(K_heads))`）与总线宽度成比例受限的 `cog_dim`（`d_cog + c_step <= min(max_cog_dim, d_model // 2)`）纳入同一分级队列；`apply_growth_plan` 按 `_DEFAULT_EVIDENCE_DELTAS = (0.0, 0.05, 0.5, 0.01, 0.2, 1.0)` 为新增证据头分配多尺度衰减率（第 3 头为 `0.5`）；`train_v8_stage1.py` 按 `seq_len // patch_size`（`512 // 4 = 128`）封顶 `max_wb_cap`；② `expand_window_neutral_` / `V7ExpressionPlane.expand_window_` 默认尾部初始偏置由 `-20.0` 调整为 `-14.0`（`INV-1 <= 1e-5` 实测 `2.01e-6` 且尾部梯度提升约 400×），并新增 800 步单向 EMA 解冻 `step_window_tail_thaw_`（只将 `< -1.5` 槽位缓抬向 `-1.5`，经 capsule 持久化 `INV-2`）。 | [growth_controller.py](../../taiji/v8/growth_controller.py)、[expr_plane.py](../../taiji/v8/expr_plane.py)、[model.py](../../taiji/v8/model.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_macro_balance_and_world_pred_20261215.py](../../tests/test_v8_macro_balance_and_world_pred_20261215.py) |
| R46 | §3 / §7.1 / §7.2 | **跨事件逐事件 `goal / pred_horizon_dt` 对齐 + `world_up` 唤醒锚**：针对 `forward_cross_event_window` 忽略事件 `ev["goal"]` / `ev["pred_horizon_dt"]` 及 `bus_dim` 扩宽后 `world_up` 新行近零沉睡的问题——① 在循环内逐事件解析 `ev.get("goal")` 与 `ev.get("pred_horizon_dt", dt_ev)` 并传导至 `op_event_jump / op_work_step / predict_world / decode_next_byte_logits`（缺省向后兼容）；② 保留 `expand_bus_` 零初始化 `INV-1`，在 `target_u_next` 损失新增 `d_cog` 与总线双空间余弦对齐及 `world_up(z_tgt.detach()) -> u_tgt` 重构锚以无扭曲唤醒 `world_up` 新行；③ R2 从 `step=147,845`（`val=1.3111 / bpb=1.8915 @3.47M`，已反超 V7 R3）以 `--cross-event-every 10 --cross-event-pairs 2 --cross-event-weight 0.20` 无缝接力至 `174,243`。 | [model.py](../../taiji/v8/model.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_macro_balance_and_world_pred_20261215.py](../../tests/test_v8_macro_balance_and_world_pred_20261215.py) |
| R47 | §6 / §7.2 | **阶段 B 主判据定调：纵向自我突破 + 因果真承重 + 全器官同步成长（Owner 裁决 2026-12-15）**：确立「连续生长活体不必在固定参数单点上跑赢同参数量静态预分配模型，核心价值在于伴随生长不断拉高自身能力上限」；保留 R24 历史档案并将「同参数量预分配对照臂」降级为**可选效率参考（不再作为强制门禁或必须算力开销）**，改为以纵向三项硬标尺检验生长是否真实有效。 | Owner ruling (`2026-12-15`)、§6 阶段 B |
| R48 | §4.6 / §7.1 / §7.2 | **消除 `evidence_head` 切除-重生死循环与宏观轴饿死（2026-12-16）**：针对 R4 清洁集续训（`step=175,875 / 181,138` 两次切除 `178,084 / 184,704` 后 `@186,661` 第 3 次重生）暴露的「`pending_growth_eval` 在校准期间/切除后仍被全网 `val_loss` 下降误结算清零 `axis_ineffective`、且 `_plan_macro_axis` 按现存长度给 `evidence_head` 重置为 `ev_tier=2` 抢占 `serial_stage / bus_dim / window / cog_dim` 阶位」缺陷——① `V7HomeostasisController` 新增 `active_calibration_axes()`（仅统计 `settling / probing_down / homing` 活跃校准轴，不含 `resting_equilibrium` 储备轴）；② `record_calibration_feedback(axis, 0.0)` 全切除时若 `last_grown_axis == axis` 则同步撤防 `pending_growth_eval`，`evaluate_and_plan` 禁止在 `last_grown_axis in calibrating_axes` 时提前结算，并向所有返回分支及 `growth_diag.jsonl` 写入 `locked_axes`；③ `_plan_macro_axis` 跳过 `calibrating_axes` 中的轴，并为五条按现存规模计算层级的宏观轴（`expr_layer / serial_stage / window / evidence_head / cog_dim`）统一叠加 `+ axis_ineffective.get(axis, 0)` 降级惩罚（两次连续零留存切除自动锁定）。 | [homeostasis.py](../../taiji/v8/homeostasis.py)、[growth_controller.py](../../taiji/v8/growth_controller.py)、[train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[test_v8_macro_balance_and_world_pred_20261215.py](../../tests/test_v8_macro_balance_and_world_pred_20261215.py) |
| R49 | §6 / §7.1 / §7.2 | **Colab L4 交接工程加固、首轮 `v10` 真卡 `bf16/tf32` 生长里程碑与 `route_a` A/B 诊断（2026-12-17–2026-12-18，`2a0b84127`）**：① 在 [train_v8_stage1.py](../../scripts/training/train_v8_stage1.py) 落地 4 项 L4 运维加固——按参数名索引的多参数组 AdamW 断点动量无损恢复（`_collect_optimizer_param_names` / `_load_optimizer_state_preserving_moments`）、换语料/换长序列隔离标志 `--reset-corpus-state`（清滚动窗/`pending_growth_eval`/采样器而保留权重与稳态门控）、`_sync_out_dir` `.tmp→replace` 原子同步、`_Stage1CompiledLM` 前向作用域钩子，并新增自包含 Unix-LF 启动器 [run_colab_l4_v8.sh](../../scripts/training/run_colab_l4_v8.sh) 与 3 项回归测试（V8 10 套测试共 `79` 项全绿）；② 从 R4 `best_v8.pt`（`3.66M @231,845`）于 L4（`B=64, L=1024, bf16+tf32`）切入全局去重 `v10` 语料推至 `step=260,160`（`4.84M`），自然触发 3 轴有效生长（`bus_dim 160→192`、`units 176→182`、`window 64→96`）且 0 罚分 0 锁轴，`val_v10` 从零样本 `2.1286` 降至 **`1.8244 bpb`**、`val_v7` 降至 `2.1769`、`copy gap_147` 翻倍至 `+0.6866` 且 `gap_363/507` 首正，因果消融坐实 `bus_head[5]`（`+0.1831 CE`）与 `window_tail (64→96)`（关闭致 `gap_147` 跌 `-0.4914 bpb`）真承重；③ 后续 6k 步 `route_a`（`200M` 旧 `v9_clean` 底包 + `30%` 含固定模板算术的合成包）A/B 对比（`step=266,215`）证得高比例干净真实代码可把 `python_code` 从 `2.1550` 压至 `1.7010`（`-0.4540 bpb`），但暴露出 2 轮重复模板算术引发 `math_logic` 反升 `+0.5384 bpb`、遗忘 `v10`（`+0.0560 bpb`）与证据跨主题下滑 `-0.111`——确立主线底座保留 `v8_stage1_l4_v10/best_v8.pt`（`260k`），后续应将真实干净代码直接混入 `v10` 大底包并剔除低多样性模板算术。 | [train_v8_stage1.py](../../scripts/training/train_v8_stage1.py)、[run_colab_l4_v8.sh](../../scripts/training/run_colab_l4_v8.sh)、[test_v8_l4_handover_and_resume_20261217.py](../../tests/test_v8_l4_handover_and_resume_20261217.py)、`data/v8_stage1_l4_v10/v8_l4_260k_audit.json`、`data/v8_stage1_l4_route_a/v8_l4_route_a_audit.json` |


## 1. 全代际档案盘点与减法清单（U2 → N31–N44 → V5 → V6 → V7）

V7 暴露出的结构性问题之一，是在重构成 3D 张量内核与补丁迭代过程中，一方面堆积了过多互相掣肘的硬阈值和临时开关，另一方面遗失了前代（U2 / N44 / V5 / V6）已经用对照实验跑通的核心机制。V8 第一原则是**严格减法**：每一条保留机制必须有跨代实验档案支撑，每一条剔除项必须有明确证伪或冗余证据。

### 1.1 跨代保留机制总表（实证有效，V8 强制继承）

| 来源代际 | 机制名称 | 代码/文档出处 | 实证证据与关键数值 | V8 承接形态 |
|---|---|---|---|---|
| **U2 / RouteB** | **活态准入与分裂-合并对偶** | `taiji/u2_neural_birth.py` (D-45/D-46)、`taiji/u2_split_merge.py`、`DESIGN-TAIJI_U2_SPLIT_MERGE_20261120.md` | **v1.4 考证修正**：① 证伪的是**双零出生**（`r_new=0` 且 `p_new=0` ⇒ 梯度全零、永久死单元，D-45），非单 `r_new=0`；修复为活入口出生（`p_new=0` + `r` 继承截断 ±0.3）+ 存活门（p 第 1 步、r 第 2+ 步梯度非零）；② `split_unit`（`p` 列对半、`r` 继承、`c/eta/b` 克隆）**未确立分化**——判决 `unit_split_merge_absent`，D-120 关轴：「共享读出下的单元分裂→分化必然复制而非分化」，pair 相关系数 0.985/0.992/0.979；③ 确立的只有 **`merge_units` 无损**（实测 `merge_delta` 0.0/0.0/−0.03125、`merge_lossless=true`；「≤0.02」是预注册门，非测量值） | V8 **P 侧信用反对称分裂正是对 D-120 关轴登记的直接回答**（拆掉 `P_+=P_-` 的梯度恒等锁）；无损回并升级为**孪生对专用**算子（M34，见 §4.3）；存活门纳入验收清单 |
| **U2 / S0（方向机制属 09.6.4 LivingCore 线）** | **跨窗共识方向 + `read_gate` 读门** | `taiji/u2_selective_units.py` (D-225/329)；跨窗共识方向 `taiji/birth_direction.py`（**v1.4 考证：属 09.6.4 LivingCore 线**，`SPEC-TAIJI-CORE-DIRECTION_20261101`，非 U2/S0） | 跨不交监督窗 `agreement += outer(u,u)` + `eigh` 取共识方向；其**份额门**（`newborn_share ≥ 1e-4`）后被判 non-discriminating——随机方向也过，**只有绝对净贡献门有效**（parts=5 时 +1.739e-4 NLL）。`read_gate` 读数（D-329，等 FLOPs 公平基线）：selective / gru_gate 均 `1.000`，**去门效应量 +0.484/+0.470**（无门水位 0.5156/0.5299）——等 FLOPs 胜 GRU 的优势全部来自读门、非选择性单元动力学（selective − gru_gate = 0.000） | 保留读门与标准门控内核；**判决只用绝对净贡献型判据**（`merge_dval` 即此型）；方向提取沿用跨窗/奇偶共识思想 |
| **N33–N37** | **状态依赖生长决策 + 抗遗忘塑性** | `ANALYSIS-N33-3-GROWTH-BENEFIT_20261126.md`、`CONSOLIDATION_20261126.md` (N34.5.90 / N34.9.90)；`N33.3.91 REQUIRED-INPLACE` 出自 `MEMO-N35-SCOPE-REEVAL_20261126.md`（v1.4 考证修正） | `growth_plastic`（8→32）`P1 drop=0.0, P2=0.9990` vs `fixed_small 0.526–0.674`；100 会话 / 10,025 事件 / 10 次崩溃恢复 0 救援；简单任务 `1.0` 不长、难任务 `1.0` 长（`≥99.6%` oracle）；字节/Token 级注意力不可删（`NCH.3.04/05`：去 token 级注意力 0.5000–0.7222 vs 保留 0.7593–0.7778）；生长触发为**工程规则**（`GrowthPressureController`：`val_error` 高且 OLS 改善停滞——「生长决策本身尚未学得」，DESIGN-N34-3-01） | 保留状态依赖触发与字节/表达面注意力；保留跨会话持久化状态机；判决档位沿用诚实三档（`confirm_parity` 先例） |
| **N44** | **全池平权修剪 + 影子切除回滚** | `RESULT-N44-1-01_FULL_POOL_UTILITY_PRUNING_20261203.md`（主实现 `012d98cc8`；`ddd595ee8` 为次日加固：取消 5% 强制配额 + `recycle_max_retention_drop` 门禁——v1.4 考证修正） | 取消 base 单元免死金牌，全池按效用平权修剪 96 弱单元（94 base + 2 **grown**，成熟新生同样被剪、无豁免），`22.69M→22.49M`，`retention_drop=0.0`，**净增益 `+0.015591 nats`**；未成熟新生儿与每群下限 `min_units_per_group=64` 受保护；影子试删三级回退：全网合批 → 逐群/半批隔离 → 超门整周期拒绝回滚（`net_gain ≥ 0` 的有害单元优先保留删除） | V8 核心淘汰机制：新单元毕业后与老单元全池平权竞争，按相对排名自然淘汰，无需出生期严考；影子回滚结构照搬；**注意其前提是无孪生池**——有孪生池时需 §4.3 R17/R22 的修剪-合并与护栏 |
| **V5 (N45)** | **五算子连续时间事件图 + 22 条运行时规则** | `taiji/event_graph_v5.py`、`RESULT-V5-AUDIT22-FULL-CLOSURE_20261206.md` (60/60 tests) | 连续时间流 `op_flow`、可撤销岭回归证据记忆 `op_evidence_edit` (`A, B, lam` + `enc_rev` 迁移 + 质量缩放)、`op_event_jump`、`op_work_step`、`op_option_step`（Option-Critic 符号 `(1-2b_t)(Q_cont-V)`）、`gamma_z/a` 中位 logit 继承 | 作为 V8 事件图内核的不可变数学底盘，22 条规则全部纳入回归门禁 |
| **V5 (N45)** | **噪声免疫平台期 + 奇偶相干 + `float64` SVD 信用方向** | `taiji/v5_pressure_growth.py`（奇偶相干 + Taylor + SVD 信用出生引入于 `1a8bcfd2a`；`64d692624` 为 float64 确定性修复——float32 奇异值与舍入噪声同阶 → CI 平台掷硬币，run 47989014559） | OLS 平台期门控 + 奇偶微批方向余弦相干性（`min_grad_coherence=0.15`，低于阈值压力清零不可生长）+ `float64` 跨平台确定性 SVD + 全 4 矩阵 Taylor 显著度 + 修剪抖动追责（churn ≥ 0.5 → 需求 ×(1−0.4·churn) 且冷却延长） | 保留奇偶相干检验与 `float64` SVD，用于生成 V8 分裂的 `P` 侧正交信用方向 `d_p` 及其自适应幅度 |
| **V6** | **命名加法事件总线 + `d_ref` 锚定归一化 + 跨轴解锁** | `taiji/event_graph_v6.py`、`taiji/v6_growth_controller.py` (`3d6c64897`)；`taiji/v6_self_calibration.py`（`resting_equilibrium`）随 `2cb0003c3` 入库（v1.4 考证修正） | 首次零扰动 `bus_dim 192→224`（`val 1.3757→1.3758`，`8.08M→10.79M`）；Stage-1 终点 `val_v9 bpb=1.8633`；深度轴有效生长后自动解除 `units` 冷却限制（`v6_growth_controller.py:812-814`：`serial_stage`/`expr_layer` 验证有效 → 所有组 `units_locked` 清零）；连续稳态门 `resting_equilibrium`：同一 val 上配对试探差 > `resist_tol=5e-4` 即保持（**V8 `ε_noise` 的直接先例**）、休眠门 `rebound +0.25` 唤醒后才长新参数 | **完整恢复 V6 跨轴联动与连续稳态门思想**；延续命名加法总线与 `d_ref` 锚定归一化（归一化除以锚定 `d_ref` 而非生长后 `d_model`，零维追加逐位不变） |
| **V7** | **3D 向量化内核 + Matryoshka + DeltaNet 表达面 + 零开销 autograd 稳态门** | `taiji/v7/event_core.py`、`expr_plane.py`、`homeostasis.py`、`growth_controller.py` (`3f78270a4`) | `CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet` 600 步上界 `3.2646`；`expr 1→2`（`sens=-1.77e-4`）与 `bus 224→256`（`sens=-3.17e-4`）均达到 `hold_equilibrium`；Newey–West HAC 平台期检验；基于优化步的 settle；无偏 In+Out Group-Fisher | 保留全部经实证的 V7 宏观与基础设施组件，剔除所有微单元补丁与过严硬锁 |

### 1.2 V8 减法清单（明确砍除的机制与理由）

| 被砍除项 | 来源 | 实证证伪/冗余理由 |
|---|---|---|
| **Selective 慢变量写门单元动力学** | U2/S0 (`N31.4.90/91`) | 相比标准门控 RNN+`read_gate` 增益为 `0`，却增加 `+21%` 参数与 `1.76×` CPU 开销（已裁定 `REPLACE-STANDARD`）。 |
| **零初始化微单元出生 (`grow_units_neutral_`, `R_new=0`)** | V7 R1/R2/R3 | 实测 Adam 逐坐标 SNR 噪声地板将 `‖R_new‖` 锁死在 `0.0232`（活单元 `1.012` 的 `2%`），导致 R1(176u)/R2(16u)/R3(9u) 全部 `retention = 0.0`。 |
| **一阶小尺度 `r_scale` 出生 (`κ=0.05`, `ac9d2b6dd`)** | V7 §9.8 / `split_vs_rscale.log` | 虽在出生瞬间给 `-1.87e-4` 至 `-2.61e-4` 线性增益，但 2026-12-12 实测 500 步后停滞于 `‖R‖=[0.0515, 0.046]`、`rm_cohort=-8.65e-4`（切除反而变好）、`fisher_ratio` 从 `0.5744` 跌至 `0.2719`，退化为死重。 |
| **`R` 侧小扰动分裂 (`grow_units_split_`, `ae1e31b97`, `sym_eps=0.03`)** | V7 `split_vs_rscale.log` | `R_± = R* ± 0.03 d_r, P_± = 0.5 P*`：孪生满尺度（`‖R‖ = 1.111 / 1.279`）、有功能（`remove_cohort +1.59e-3 → +1.65e-3`、`remove_last +4.71e-4 → +9.99e-4`）、出生即留存（`fisher_ratio 1.84 → 1.04 → 1.36`），**但 `cos(parent, child)` 在 500/1000/2000 步恒为 0.9984**——一阶输入梯度严格相同，只能作为「父单元的 2× 参数复制品」，无法分化成两个功能单元。判定：**锁死、不可分化**（不是无价值）。 |
| **特征继承型宏观块中性初始化** | V7 (`6fadd138c`) | 拷贝同级稳态隐藏路径一阶信息增量为 0，`expr` 上表现差 `1.8×`；宏观新增层坚持正交/独立特征路径 + 零输出投影。 |
| **全范数候选池筛选 (`candidate_pool.jsonl`)** | V7 §9.5 | 选出的是单批高频噪声方向，安装后造成 `+1.9e-3` 至 `+0.119` 验证损失恶化。 |
| **新生儿 `1/300` 梯度/LR 扼杀预热** | V7 补丁 | 出生中性（`Δf ≡ 0`）下无需压制新生儿更新速率；压制反而剥夺分化窗口。 |
| **刚性轴锁死（`streak >= 1` 永久锁轴）与未持久化补丁开关** | V7 `growth_controller.py` | 一次短窗未达标即永久锁死整条轴过于苛刻，且 `units_locked` 未持久化；V8 全面改为**软退避冷却**并完整持久化。 |

## 2. 核心问题谱系与已证伪的七大死路

在 V7 Stage-1（R1/R2/R3）及 `2026-12-12` 专项诊断中，所有微单元生长失败并非孤立 bug，而是由**耦合的动力学瓶颈与过严门槛**共同导致的：

### 问题 1：零初始化的 Adam 逐坐标 SNR 饱和墙（已证伪死路 #1）
在 V7 step 50,681（`d=256`）真实状态上重演 `R_new = 0`（`k=7`，真实 Adam，2,000 步）：`‖R_new‖` 演化为 `0.0054 (100) → 0.0152 (300) → 0.0203 (500) → 0.0203 (1200) → 0.0232 (2000)`，而老单元 `‖R_old‖ = 1.012`。
**数学根因**：Adam 逐坐标归一化 $\Delta \theta_i \approx -\eta \cdot \mathrm{SNR}_i$，高维微批逐坐标 $\mathrm{SNR}_i \sim O(10^{-2})$，积分在 `~2%` 范数处撞上噪声地板即停滞。

### 问题 2：`r_scale` 的线性阴影陷阱（已证伪死路 #2）
`ac9d2b6dd`（`κ=0.05`）虽在出生瞬间给 `-1.87e-4` 至 `-2.61e-4` 线性增益，但 `split_vs_rscale.log` 实测：`‖R‖` 停在 `[0.0515, 0.046]`（2,000 步 `0.050/0.049`），`rm_cohort` 在 500/1000 步为 `−8.65e-4/−6.17e-4`（切除反而更好），2,000 步仅 `+1.57e-4`，`fisher_ratio` 0.574→0.272→0.124→**0.397**。判定（v1.2 精确化）：**弱且从未具备竞争力**（与 split 的 1.04–1.36 差一个身位），不是「完全死透」；根因是小尺度处于 `tanh(x)≈x` 线性区，与旁路 `W_w` 共线并被快速吸收。

### 问题 3：`R` 侧扰动分裂的对称锁死（已证伪死路 #3）
`ae1e31b97`（`R_± = R* ± 0.03 d_r`, `P_± = 0.5 P*`）在 `split_vs_rscale.log` 上虽达到满尺度（`‖R‖ = [1.1117, 1.2787]`、`fisher_ratio = 1.3567`），但 `cos(parent, child)` 全程锁死在 `0.9984`。根因是 $P_+ = P_-$ 导致一阶输入梯度完全一致。

### 问题 4：预激活无约束导致的永久饱和吸引子（已证伪死路 #4）
V7 `cand_pre = xb @ W_w + W_b + Z_next @ P` 无兜底约束，Group 2/3 长期漂移至 `mean tanh' = 0.09–0.10`（Group 3 有 94% 落入固定符号静态码），压缩梯度与 Fisher `7–10×`；离线除以 4 去饱和后，`mean tanh'` 立即恢复至 `0.505 / 0.599`，出生价值恢复 `4.7–8.9×`。

### 问题 5：天真 `scale_floor_norm(cand_pre)` 的 `1/rms` 雅可比衰减陷阱（第 3B/4B 轮红队证伪死路 #5）
直接在 `tanh` 前套 `scale_floor_norm` 虽把 `mean tanh'` 救回 `0.591`，但其归一化雅可比自带 $1/\mathrm{rms}(u)$ 全局缩减因子，将权重梯度 `‖g_W‖` 压缩至 `1.60`——比 V7 原始饱和 `tanh`（`5.32`）还差 `3.3×`。

### 问题 6：`rm_child` 指标在 `P` 侧分裂上的假阳性陷阱（第 2 轮红队证伪死路 #6）
对 `P_± = 0.5 P* ± α d_p` 单独切除子单元会打破 `±α d_p` 抵消，造成未训即报高正值的假阳性；必须改用无偏的 `merge_dval`。

### 问题 7：强制正交排斥项在零假设下的伪分裂伤害（第 4C 轮红队证伪死路 #7）
在秩-1 零假设（本不该分裂）测试中，强加双生余弦排斥项（`λ_orth = 1e-3`）会强行撕裂健康父单元（`cos_R = 0.7783`），导致验证损失恶化 `+4.26e-6`。V8 坚决默认关闭强制排斥项（`λ_orth = 0`）。

## 3. V8 整体架构规格（减法 + 宽松弹性闭环）

V8 以 V7 的 3D 向量化内核与 V6 的命名加法事件总线为骨架，剥离补丁并贯彻**“硬底线极少、软空间极大”**的弹性控制哲学：

1. **命名加法事件总线（Event Bus，$d_{\text{bus}}$ 动态可扩展）**
   - 继承 V6 `d_ref` 锚定 `scale_floor_norm` 与 V7 `MatryoshkaLinear` + `PrefixEnergyTracker`。
   - 通道扩宽严格零扰动：新增总线维对应的读取权重列置零、写出投影行零初始化（配正交预备子空间）。
2. **连续时间五算子事件图内核（`V8EventGraphCore`）**
   - 完整保留 V5 22 条运行时规则与 V7 3D 向量化批处理（含 R40 融合静态 GEMM + 3D `bmm` 无损加速）。
   - **预激活守卫（v1.5 R28 同步 §4.4）**：宽自由区 + 深饱和软托底；v1 主用**分组一次性可逆解饱和**（零新损失项），软 RMS 气囊降为 ablation（见第 4.4 节）。
   - **读出分布去相关与 `0~1` 连续稳态门（v1.9 R43/R44）**：保留零开销 `dL/dg` 稳态门并升级为 `homing` 区间割线/二分连续 `0~1` 驻留与按需比例软回弹；R2 默认开启活跃切片边界合页行归一化 `P` 余弦去相关正则（`margin=0.25`，自由带内零惩罚），防止慢群读出退化为低秩集中。
3. **混合表达面（`V8ExprPlane`）**
   - 保留 V7 实证最优的 `CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet` + 字节/Token 级注意力接口（R40 加持 chunked 3D `bmm` 与掩码缓存）。
   - 新增表达层采用**独立正交初始化 + 零输出残差门**。
4. **弹性五轴联动生长控制器（`V8GrowthController`）**
   - 五条可生长轴：`units`、`bus_dim`、`expr_layer`、`serial_stage`、`evidence_head / rec_rank`。
   - **去硬锁死 → 软退避冷却 + 宏观主动让位（v1.9 R41）**：取消 V7 `streak >= 1` 即永久锁轴的刚性做法。若某次尝试未显著留存，仅平滑退避并置位 `micro_verification_failed` 让下一平台窗轮转给宏观轴（`grow_max_consecutive_units=1`），宏观生长或验证压力重新抬头即重置冷却；孪生分化成功或稳定共训毕业同样释放微轴节拍。
   - **抗拥挤定向出生（v1.9 R44）**：`_d_p_directions` 采用广义 Rayleigh 商右白化 `C_g = I_d + (β/U_g) P̂_g^T P̂_g`，在不破坏精确 INV-1 的前提下避开已拥挤的读出主子空间。
   - **全状态持久化**：`state_dict()` 完整序列化所有软冷却计数、活跃双生对注册表 `active_twin_pairs`、平台期滑动统计与全池修剪账本。

## 4. V8 核心算法、数学推导与宽松弹性改造

### 4.1 定理 1：为什么 `R` 侧分裂锁死，而 `P` 侧信用反对称分裂必然破缺

设高活性父单元 $j^*$ 的输入权重为 $r_* \in \mathbb{R}^d$、读出权重为 $p_* \in \mathbb{R}^d$，前向贡献为 $z_*(x) p_*^\top = \tanh(x^\top r_*) p_*^\top$。

**U2 与 V7 两代同构的 `R` 侧分裂锁死（锁死根因，v1.4 考证）**：$r_\pm = r_* \pm \varepsilon d_r,\; p_\pm = \frac{1}{2} p_*$ 时，输入梯度一阶主项完全相等，分离力仅为 $O(\varepsilon)$ 三阶矩，在微批噪声下被淹没。**这不是实现事故而是结构锁**：U2 时代同一构型（`r` 继承截断 ±0.3 + `p` 列对半）已测出 pair 活动相关系数 0.985/0.992/0.979，并以 D-120 关轴——「共享读出下的单元分裂→分化必然复制而非分化」；V7 重演为 2,000 步 `cos = 0.9984` 恒定。两代同一把锁，锁芯是 $P_+ = P_-$ 的一阶输入梯度恒等——**V8 的 P 侧反对称分裂正是对该关轴登记的直接回答**。

**V8 `grow_units_split_v8_`（`P` 侧信用反对称分裂，$R$ 侧精确克隆）**：
方向 $d_p$ 取**滞后加权残差** $M_{\text{eff}} = \sum_k h_k M_k$（与出生梯度公式同一矩阵：$M_k$ 为滞后 $k$ 的输入/输出梯度互相关，$h$ 为单位自身的环核）的主特征方向，并 Gram-Schmidt 正交化于 $p_*$（$d_p^\top p_* = 0, \|d_p\|_2 = 1$）。**v1.3 R10**：原稿用瞬时 $(\delta^\top d_p)(1-z^2)x$ 是「静态 $\tanh$」近似，欠了活单元的时变门控与迹核；用 $M_{\text{eff}}$ 才能在真实模型上与实测梯度对上（见下）。构造：
$$r_+ = r_- = r_*, \qquad p_+ = \frac{1}{2} p_* + \alpha d_p, \qquad p_- = \frac{1}{2} p_* - \alpha d_p$$

**（v1.2 R1）完整的分裂清单——保零扰动还差 `W_out`**：V7/V8 的前向里
$$\text{z\_lat} = \sum_u Z_u\, W_{\text{out}}[u],\qquad v_\pm = r_*^\top xb + \text{z\_lat}\cdot W_{\text{in},\pm} - b_s A_\pm$$
`z_lat` 是**跨单元求和**。孪生若原样克隆 `W_out`，则 $\text{z\_lat} \leftarrow \frac{1}{2}Z_+ + \frac{1}{2}Z_-$ 对应的是 `2×` 的父单元贡献，零扰动立即失效。因此分裂必须：
- 克隆：$R,\; C_{\text{proj}},\; c_{\text{bias}},\; W_{\text{in}},\; b_{\text{raw}},\; \eta_{\text{raw}},\; \gamma_z,\; \gamma_a,\; M_z$（`M_z` 逐单元使用、不求和，克隆即精确）；
- 对半：$P$ **与** $W_{\text{out}}$ 的父子两行都 $\times\frac{1}{2}$（与 V7 `grow_units_split_` 的实现一致，前向实测 max|Δlogits| = 5.4e-7）。

- **严格零出生扰动（对任意 $\alpha$ 恒成立）**：在上述完整清单下 $Z_+ \equiv Z_- \equiv Z_*$（$v_\pm$ 相同、门控与迹相同），于是
  $$z_*(x) p_+^\top + z_*(x) p_-^\top = z_*(x)\left(\frac{1}{2}p_* + \alpha d_p + \frac{1}{2}p_* - \alpha d_p\right)^\top \equiv z_*(x) p_*^\top$$
  注：原稿把 $z$ 写成静态 $\tanh(x^\top r_*)$ 是简化；在 V7/V8 的漏积分＋迹动力学下结论仍成立，但**前提正是 `W_out` 对半**（否则 `z_lat` 翻倍，等式不成立）。
- **$O(1)$ 一阶反对称破缺梯度（v1.3 R10 精确化）**：
  $$g_{r_+} - g_{r_-} = 2\alpha\, M_{\text{eff}}\, d_p \;+\; O(\alpha^2)$$
  （原稿的「静态 $\tanh$」形式 $2\alpha\,\mathbb{E}[(\delta^\top d_p)(1-z_*^2)x]$ 是其在 $c\!\to\!0$、单步、无迹核时的特例。）
  **实测对证**（真实 checkpoint，6 批均值）：`cos(实测差, 2α·M_eff·d_p) = 0.8939`，幅值比 0.19（差异来自活单元 $c_{\text{proj}}$ 的时变门控与迹核，方向结构成立）；对 $\alpha$ 严格线性（α 加倍 → 差值 3.664e-3 → 7.328e-3）。
  **批间相干性（设计的关键量）**：`SNR_antisym = 0.731`，对称共模 `SNR_sym = 0.324`，`|反对称|/|对称| = 3.3`——分化力比共模力更相干、更大，这是 P 侧分裂能真正分化而 R 侧不能的根本原因。
  推论（v1.2）：$p_\pm$ 自身的梯度恒等（$\partial L/\partial p_+ = \partial L/\partial p_-$，实测 `‖gP_+ − gP_-‖ = 0.0`），故 $p_+ - p_- = 2\alpha d_p$ **保持不变**；分化只发生在 **$R$ 侧**。因此分化度指标必须是 $\cos(r_+, r_-)$（不是 $\cos(p_+, p_-)$）。
- **分化速率的闭式（v1.3 R12，设计依据）**：
  $$|\Delta r|(t)\approx \eta\cdot\mathrm{SNR}_a\cdot t,\qquad \cos(t)=\frac{\|r\|^2-\|\Delta r\|^2/4}{\|r\|^2+\|\Delta r\|^2/4}$$
  真实模型：`SNR_a = 0.731`，`lr = 1e-4`，`t = 2000` → `|Δr|≈0.146`、`cos≈0.991`；LR 助推 2× → 0.965；3× → 0.924。**同一式子独立复现了稿子沙盒的 0.9912（1×）与 0.9136（3×）**。
- **去死阈值改造（破缺幅度 $\alpha$）**：
  **v1.3 R11：首轮取 $\alpha = 0.5\|p_*\|_2$（上限）**——保中性对任意 α 恒成立，而分化速率 ∝ α；奇偶相干度 `coh` 仅作「方向可信度」选择器（`coh` 低时退回 0.15‖p_*‖ 温和破缺），不作为唯一幅度。
  $$\alpha = \left(0.15 + 0.35\cdot\mathrm{coh}\right)\|p_*\|_2,\qquad \alpha \le 0.5\|p_*\|_2$$
  上限 0.5 保证孪生读出仍以父方向为主（$\|p_\pm\| = \sqrt{0.25\|p_*\|^2+\alpha^2} \le 0.707\|p_*\|$）。

- **（v1.9 R44）广义 Rayleigh 商抗拥挤 $d_p$ 选择**：在群内已有活跃单位读出矩阵 $\hat{P}_g$（按行单位化）高度低秩集中时，若直接对 $M_{\text{eff}}$ 做普通 SVD，最高能量右奇异方向仍会贴近已被老单元挤满的子空间。R44（`twin_dp_crowding_beta = 2.0`）先构造拥挤度量矩阵
  $$C_g = I_d + \frac{\beta}{U_g} \hat{P}_g^\top \hat{P}_g, \qquad M_{\text{white}} = M_{\text{eff}} C_g^{-1/2}$$
  对 $M_{\text{white}}$ 取主右奇异方向 $v_j$，再回映 $C_g^{-1/2} v_j$、单位化并对目标父向量 $p_*$ 做 Gram–Schmidt 正交化得到 $d_p$。由于 $p_\pm = \frac{1}{2}p_* \pm \alpha d_p$ 仍严格满足 $p_+ + p_- \equiv p_*$，**INV-1 零扰动性质对任意 $\beta \ge 0$ 无条件保持**（$\beta=0$ 精确退化为普通 SVD）。

### 4.2 优化器状态继承与温和局部 LR 助推

1. **AdamW 一二阶矩尺度守恒继承（v1.2 R2 改写）**：
   Adam 的步长只依赖 $m/\sqrt{v}$，因此 $(m, v)$ 与 $(\alpha m, \alpha^2 v)$ **完全等价**。任一一致缩放的继承都不改变孪生的有效步长：
   - 输入侧（$g_{r_\pm}$ 的均值是父的一半，因读出对半）：$m_{r_\pm} = \frac{1}{2}m_{r_*},\; v_{r_\pm} = \frac{1}{4}v_{r_*}$；取 $1.0/1.0$ 亦可，二者等价。
   - 读出侧（**v1.5 R26：`P` 与 `W_out` 显式并列**——$\partial L/\partial p_\pm = \partial L/\partial p_*$、$\partial L/\partial W_{\text{out},\pm} = \partial L/\partial W_{\text{out},*}$，对半在权重不在梯度）：$m_\pm = m_{p_*},\; v_\pm = v_{p_*}$（两者均 1.0/1.0 拷贝）。**注意（v1.5 R25）**：每支各走 1× 父步长 ⇒ 等效和以 **2× 漂移**（设计语义，见下）；读出侧不满足「逐位续轨」。
   - **删除**原稿的加性 `+ ε_floor · median(v)`：它破坏缩放不变性、让孪生有效步长偏离父单元；若需防 `v` 过小，改用纯缩放式下界 $v \leftarrow \max(v,\; \tau \cdot \mathrm{median}(v))$（$\tau \ll 1$ 且两边同乘）。
   - **（v1.4 R20 → v1.5 R25 修正范围）归纳恒等——仅 R 侧逐位续轨**：对称窗内孪生**输入侧**梯度流 $g_{r_\pm} = \frac{1}{2}g_{r_*}$ ⇒ 继承 $(\frac{1}{2}m, \frac{1}{4}v)$ 后由归纳法 $(m_t, v_t) \equiv (\frac{1}{2}m_{r_*}(t), \frac{1}{4}v_{r_*}(t))$ 逐坐标恒成立——**R 侧**孪生轨迹 = 父反事实轨迹的逐位续轨。**读出侧反例（owner 复核，v1.5 R25）**：每支见父全量梯度、各走 1× 父步长，等效和 $p_+(1)+p_-(1) = p_*(0) - 2\eta u_p \ne p_*(1)$——**全网逐位等价不成立**，这是「两个活单元共享一份函数」的设计语义（孪生级平权即注册案原文），非缺陷；分化后 $Z_+ \ne Z_-$ 读出梯度自然解耦。台账 §10 硬层测试据此精确限定：**R 侧逐位恢复 + 读出侧每支与父同尺度**；如需全网逐位等价的隔离实验，加 `--half-readout-lr` 仪器旗标（非默认）。Adam $\varepsilon$ 对缩放不变性的破坏 $\le (c-1)\varepsilon/\sqrt{\hat v} \approx 10^{-6}$ 相对（$\sqrt{\hat v}$ 实测 ~2e-3），加性 floor 的破坏是 $O(1)$ 级——上文删除定量成立。
2. **平滑余弦局部 LR 助推（无硬折线截断）**：
   仅对活跃双生对参数施加平滑余弦回落的局部学习率倍率（**v1.3 R12：首轮 $M_{\text{lr}} = 3.0$**；速率闭式见 §4.1：我们的 `lr=1e-4` 下 1× 仅到 `cos≈0.991`、2× 到 0.965、3× 到 0.924，没有助推 2,000 步内看不出趋势；$T_{\text{boost}} = 1000$ 步平滑回落至 $1.0$）：
   $$\eta_{\text{twin}}(t) = \eta_{\text{base}} \cdot \left(1 + \frac{M_{\text{lr}} - 1}{2}\left(1 + \cos\!\left(\pi \min\!\left(1, \frac{t}{T_{\text{boost}}}\right)\right)\right)\right)$$
   主干其余参数保持原 $\eta_{\text{base}}$ 零干扰。
3. **（v1.4 R21）新宏观层独立组 + 温和追赶（稿子此前缺失此规格）**：新宏观层（独立正交特征 + 零输出残差门）进独立 `param_group`（原生 `step=0` 偏置校正），输出投影从零起按统一速率律 $|\Delta\theta|(t) \approx \eta_{\text{eff}}\cdot\mathrm{SNR}\cdot t$ 生长——尾段出生（`cur_lr ≈ 0.1·peak`）无追赶 2,000 步位移仅 ~1e-2，低于输出门功能尺度（0.1–0.3）；`cur_lr < target` 时追赶至 target。**owner 已裁（2026-12-12 深夜，v1.5 R30）：target = 0.5·peak、cap 2× 定稿**——「宽松但稳妥」：0.20·peak 的位移 ~2e-2 仍临界，0.5·peak 充足且 cap 2× 不会像 4× 那样打飞主干（V7 实证存活的宏观轴出生均发生在 `cur_lr ≥ 0.5·peak` 高 LR 区段，深尾段尚无实证存活数据）。**统一速率律**（一条律四个量程）：零出生 2% 饱和墙（$\mathrm{SNR}\approx 0.01$–$0.02$，§2 问题 1）、孪生分化（$\mathrm{SNR}_a=0.731$、3× → cos 0.92）、宏观层追赶（上文）、wide-in 观察窗（须 ≥ 判据显现时间 $t^* \approx \epsilon_{\text{noise}}/(\alpha\cdot\eta_{\text{eff}}\cdot\mathrm{SNR}_a\cdot C_{\text{align}})$）。

### 4.3 宽松三态结算与「宽进 + 全池自然竞争」（核心去死阈值改造）

定义**孪生对专用**无损合并算子 `merge_units_v8_(i, j)`（v1.4 R17：台账 M34 否定定理——「任意两个单位都可函数中性合并」的全称表述已证伪，仅完全等价的复制单位可逆合并；故本算子只对注册双生对保证无损，非孪生对的调用拒绝执行）与无偏分化价值 `merge_dval`：
$$r_{\text{merge}} = \frac{r_i + r_j}{2}, \qquad p_{\text{merge}} = p_i + p_j, \qquad \mathrm{merge\_dval}(i, j) \triangleq \mathcal{L}_{\text{val}}(\text{合并后}) - \mathcal{L}_{\text{val}}(\text{当前})$$
出生瞬间恒有 $\mathrm{merge\_dval} \equiv 0.0$。

**（v1.4 R19）merge_dval 的轨迹闭式**：分化后（一阶窗内）$r_\pm = \bar r \pm \Delta r/2$、$p_+ - p_- = 2\alpha d_p$ 保持，对函数 $= Z(\bar r)\,p_*^\top + \alpha\,(J_Z\Delta r)\,d_p^\top$（$J_Z$ 为门控-迹核雅可比、与 $M_{\text{eff}}$ 同核），合并后只剩 $Z(\bar r)\,p_*^\top$——**合并丢掉的恰是反对称分量**：
$$\mathrm{merge\_dval}(t) \approx \big\langle \partial L/\partial \mathrm{cand},\; \alpha\,(J_Z\Delta r)\,d_p^\top \big\rangle \;\propto\; \alpha\cdot\eta_{\text{eff}}\cdot\mathrm{SNR}_a\cdot t$$
即它度量的正是「分裂创造的反对称分量之价值」，且沿观察窗**线性增长**；三态判据的显现时间 $t^* \approx \epsilon_{\text{noise}}/(\alpha\cdot\eta_{\text{eff}}\cdot\mathrm{SNR}_a\cdot C_{\text{align}})$——观察窗/延期窗的长度据此设计。A0 可证伪预测：3× 助推下 `merge_dval` 应在窗内越过 $+\epsilon_{\text{noise}}$ 且斜率与 $|\Delta r|$ 同步。U2 旁证：一 seed 的 `merge_delta = −0.03125`（合并**收回**了对训练的伤害）与本闭式相容。

**（v1.2 R5）精确还原条件（对 R1 的对半规则做闭式核对）**：孪生按 §4.1 的清单分裂后，`merge_units_v8_` 必须满足
$$W_{\text{out},+} + W_{\text{out},-} = W_{\text{out},*},\quad P_+ + P_- = P_*,\quad R_{\text{merge}} = \tfrac{1}{2}(R_+ + R_-) = R_*,$$
以及逐单元参数（$c_{\text{bias}}, b_{\text{raw}}, \eta_{\text{raw}}, M_z, \gamma_z, \gamma_a$）取均值（出生时即父值）。这样合并后**前向逐位还原父单元**、`merge_dval(t=0) ≡ 0`；分化之后的合并不是恒等（均值是最近似），这正是它作为「分裂价值」度量的含义。

**（v1.2 R6）仪器要求**：V7 的 cohort 判决记录的是 `remove_dval`（单切一个孪生会打断 `±αd_p` 抵消 → 假阳性）；V8 的判决与账本**只认 `merge_dval`**，`remove_dval` 仅保留为诊断字段、不参与毕业/回并判定。

**去死阈值改造（废除“2,000 步一刀切 + `cos < 0.96` 硬考”）**：
真实训练中许多高阶特征属于“慢熟型”，在青春期（前 1,500–2,000 步）只刚刚开始张开角度，若按固定硬阈值一刀切会误杀潜力单元。V8 改为**宽松三态结算 + 全池自然选择**：

1. **默认毕业留存（宽进）**：观察窗结束时，只要双生对**不构成明确伤害**（$\mathrm{merge\_dval} \ge -\epsilon_{\text{noise}}$；**v1.4 R18：$\epsilon_{\text{noise}}$ 首轮锚定 5e-4**——V6 `resting_equilibrium` 同型配对试探判据 `resist_tol` 的先例——A0 中再以批级配对 SE 重标定：逐批记 $d_b$，$\mathrm{SE}=\mathrm{std}(d_b)/\sqrt{n_{\text{batches}}}$，取 $\epsilon_{\text{noise}}=\max(\epsilon_{\text{fp}},\,2\cdot\mathrm{SE})$（**v1.5 R29**：$\epsilon_{\text{fp}}=10^{-5}$ 浮点保底——全程未分化对的 SE 停在 ~1e-8 舍入级，防 FP32 非结合律随机触发「明确有害」；既不卡死阈值又防舍入误判）。出生时逐批 $d_b\equiv 0$（合并逐位还原父），故 $\epsilon_{\text{noise}}$ 是**时变量**：保底起步、随分化按上式增长，不写死大常数），即**解除双生保护，正式毕业进入全池**，与所有老单元平等参与后续训练与 N44 全池平权修剪。即使某个单元毕业时刚起步，只要后续越训越强就会站稳；若长期真的冗余，后续全池修剪会按相对效用排名自然回收。
2. **动态延期观察（给慢熟单元留余地）**：若观察窗末 `merge_dval` 仍在噪声带内，但 $\cos(r_+, r_-)$ 呈持续下降趋势（仍在分化途中），自动顺延 1 个观察窗（最多顺延 2 次），不急于结案。
3. **仅明确有害/长期零进展才无损回并**：仅当 $\mathrm{merge\_dval} < -\epsilon_{\text{noise}}$（合并回去验证损失反而显著变好，确认为过拟合噪声负担）或延期耗尽后仍完全停滞时，执行 `merge_units_v8_(i, j)` 无损回并，回收 1 个槽位且完整保住父单元。
4. **（v1.4 R22/R17）wide-in 安全护栏与修剪-合并执行规则**：全池平权修剪对**结构化冗余盲视**——每孪生单独高效用（fisher 实测 1.04–1.36），N44 教训在无孪生池上成立、在有孪生池上不自动成立。三条软护栏（软退避、不硬锁）：① 每次生长事件分裂 ≤ 2 对；② 谱系守卫——不分裂仍处未分化态（`cos ≥ 0.99`）的孪生对成员，防克隆链；③ 未分化孪生占比 > 25% 时下一次分裂顺延一个周期。结算按对调度、独立于生长日历。**修剪执行**：观察窗内双生经 `protected` 保护（V7 `prune_units_equal_standing_` 原生参数）；毕业后若全池修剪选中未分化对的单个孪生，**必须以 merge-into-sibling 执行**（槽位回收、函数近似保持，代价恰记在 `merge_dval` 上、未分化对在噪声带内），**禁止裸切**——裸切留下未抵消的 $\pm\alpha d_p$ 偏差（实测出生单切 `remove_dval +1.19e-3`）且随分化增长；已分化对（`cos < 0.99`）按普通单元裸剪、自负盈亏。

### 4.4 宽自由区安全气囊式预激活守卫（去紧箍咒改造）

第 3B/4B 轮红队证伪了天真 `scale_floor_norm`（`1/rms` 导致梯度衰减 `3.3–7.4×`）。进一步审视发现，原稿将软 RMS 门槛定在 `τ_sat = 1.5` 仍然偏紧——部分组在需要锐利门控特征时，合理工作区间可达 `rms ≈ 2.0`。

**（v1.2 R4）V8 v1 不引入软 RMS 损失项，改用分组一次性可逆解饱和**：
- **实测依据**（V7 快照 step 37,781）：group 2/3 的 `mean tanh'(cand)` = 0.09/0.10（group 0/1 为 0.71/0.63）；`W_w/W_bias/P` 同除 4 即可把梯度因子恢复到 0.505/0.599，代价 `Δval ≈ +8e-3` 且 **100–200 步内收回**（÷2 只 +1e-3），属于「零新损失项、可逆」的干预。
- **触发与幅度**：按组监测 `mean tanh'(cand_g)`（growth 评估时顺带统计）；低于 0.25 时把该组预激活整体除以 `s_g`，使恢复后 `≈ 0.5`（本快照 group 2/3 约需 4×）。
- **软气囊（`L_sat`）降为 ablation**：只有可逆解饱和在训练中不能维持时再引入，且必须给出 `λ_sat` 与实际 loss 代价的对照。原稿 `‖gW‖` 从 5.32→13.48 的读数不能直接当作改善——它把正则项梯度也计入了范数，不等于任务梯度的有效性。

### 4.5 四轮对抗式红队数值证伪汇总表

以下全部数据均在沙盒中用精确 AdamW 数值仿真独立复现（非估算）：

| 红队轮次 | 测试假设与极端压力条件 | 关键实测结果 | 证伪/修正结论 |
|---|---|---|---|
| **Round 1** | 复现 `split_vs_rscale.log` 锁死 + 初测 `P` 侧正交分裂 | `split_R_only` 2,000 步 `cos_R ≈ 0.988` 锁死；`split_P_credit` `birth_dval = 0.00e+00`，`cos_R` 自发降至 `0.936` | 验证定理 1：`P` 侧反对称破缺是分化必要条件 |
| **Round 2** | 审查 `rm_child` 指标有效性（`lr=1e-3`） | 抓出 `rm_child` 的 `±α d_p` 抵消假阳性；改用 `merge_dval` 后，`split_P_credit` 净 val 增益为 `split_R` 的 **1.58×**、`merge_dval` 为 **13.3×**、为 `zero_rscale` 的 **2.79×** | 确立 `merge_dval` 为 V8 唯一无偏分化观测指标 |
| **Round 3A** | 低 LR (`1.5e-4`) + 高噪 (`std=0.25`) 压力测试 | 纯 `split_P_credit` 在 2,000 步内仅移动至 `cos_R=0.9912`，慢熟特征需要更大空间 | 催生平滑局部 LR 助推 + 宽松三态延期结算 |
| **Round 3B / 4B** | 各向异性大输入（`raw_rms=9.76`）下预激活防饱和对比 | 原始 `tanh`: `tanh'=0.085, ‖gW‖=5.32`；天真 `scale_floor_norm`: `tanh'=0.591, ‖gW‖=1.60`（**反降 3.3×**）；软 RMS 守卫: `tanh'=0.512, ‖gW‖=13.48`（**+2.5× / +8.4×**），`bus_exp_err=0.0` | **当场证伪天真 pre-norm**，定稿宽自由区；v1 主用**可逆解饱和**、软 RMS 气囊降为 ablation（v1.2 R4，v1.5 R28 同步措辞——软 RMS 读数的 `‖gW‖` 含正则项梯度，不能直接当任务梯度有效性） |
| **Round 4A-Real** | 含线性旁路 `W_w` + 低信噪比（`amp=0.18, noise=0.25, lr=1.5e-4`） | `split_R_only`: `vs_ctrl=+1.90e-7, cos_R=0.9960, merge_dval=+3.85e-7`；`split_P_credit`: `vs_ctrl=-3.55e-6, merge_dval=+6.08e-6`；**`split_P_credit_lr3x`**: `vs_ctrl=-1.03e-5, cos_R=0.9136, merge_dval=+2.06e-5`（**53×** 优于 `split_R_only`） | 验证 `P` 侧反对称分裂 + 局部 LR 助推在低信噪比下稳定胜出 |
| **Round 4C** | **零假设对抗测试（秩-1 教师，本不该分裂）** | `lr3x + orth(1e-3)` 强行伪分裂（`cos_R=0.7783`，`vs_ctrl=+4.26e-6` 恶化）；而 **`split_P_credit_lr3x`（无排斥项）** `cos_R=0.9995, vs_ctrl=+7.33e-7, merge_dval=-1.25e-7` → 自动回并 | **当场证伪强制正交排斥项**；确认 `λ_orth = 0`（零伪分裂风险） |

### 4.6 V8 R2 统一协议与语料直构 Stage-A 小参数闭式种子（v1.8 工程定稿，R32–R39）

R1 自由曲线验证了定理 1 机制（`cos_r` 持续分化、`merge` 与站位裸切双路径闭合、零未分化裸切）并首次自然生长出 `expr_layer 1→2`；同时定位了步数/吞吐时钟在 LR 尾部误报、二次型 Fisher 移动中位数棘轮以及固定大骨架 `v7_seed_224` 冷启漫长瘦身三类结构摩擦。R2 统一协议彻底脱离 `5.92M` 预设，在保持 R1 向后兼容的前提下，提供四项协同机制与 CLI 总开关 `--r2-protocol`：

1. **语料直构紧凑拓扑与 Stage-A 纯前向闭式种子（[taiji/v8/analytic_seed.py](../../taiji/v8/analytic_seed.py)）**：
   - 先用 `analyze_v8_corpus_spectrum` 对真实语料在不重叠滑窗（避免小语料重采样失真）上提取与同 Unigram 随机置换零假设对照去噪后的多滞后字节 Hellinger 谱与多尺度 patch Hankel CCA 谱，`derive_v8_corpus_topology` 在 `V8CorpusTopologySpec` 紧凑界内自动定出最小够用结构（`v9` 中文语料直接给出 `d_model=96, d_cog=48, units=[24×4], rec_rank=[8×4], byte_emb=48, mem=24, wb=32`，仅 **`1.21M` 参数**；均匀白噪声则落回极小地板 `d_model=64, units=[16×4], rec_rank=[8×4]`）。
   - `build_v8_corpus_seed_model` 与三阶段纯前向闭式构造（不跑 `.backward()`）：① 按去噪滞后能量平方根自适应分配卷积头通道并置入 Hellinger 谱词嵌入；② 逐时间常数事件群 `taus` 提取局部感受野岭回归闭式解与低秩读出，保证 `mean|cos_R| = 0` 与高 `mean tanh'`；③ 在残差旁路上以岭回归 + Kronecker-Newton IRLS 求解主输出头。
   - 运行 `--r2-protocol` 且未显式指定 `--preset` 时自动开启 `--corpus-seed`，并由 `_resolve_prune_min_units` 自动将小种子修剪地板设为 `max(8, min_u // 2)`（如 `u=24→12`）且持久化进 checkpoint。

2. **优化作用量时钟 $\Lambda = \sum_{k} \eta_{\text{eff}}(k)$**：
   - 将训练节奏从“物理步数/字节数”统一改写为“优化作用量 $\Lambda$”：非均匀 `action_window` 上做 Newey–West HAC 线性回归 $d(\text{val\_loss})/d\Lambda$ 与半窗比较 $\Delta\Lambda_{\text{half}}$，并在 checkpoint（`growth_ctrl_state`、`calib_ctrl_state`、`r2_clock_state`）中完整序列化，保证不同 `batch_size` / `lr` / 余弦尾部阶段下尺度严格可比。

3. **一阶死单元修剪 + 最小批量前置预检 + 指数退避 + 容量上限门控**：
   - 一阶重要性幅度判据（`select_dead_indices`）：仅同时满足 $\sqrt{F_u} < 0.10\cdot\mathrm{median}(\sqrt{F})$ 且群能量份额 $\sqrt{F_u}/\sum_v \sqrt{F_v} < 0.15/u_g$ 才判定为真正死单元；前置预检全群候选总数 `< prune_min_batch`（默认 `4`）时免去 24-batch 评估与胶囊快照，并将定期修剪周期指数退避 `1× → 2× → 4×`。
   - `capacity_ceiling_gate=True` 强制只有在组内 `dead_frac ≤ 0.05` 且当前观察窗内无批量冗余修剪（`last_prune_action < action_window[0]`）时，才允许触发 `units` 扩张。

4. **R2 孪生生命周期、R41–R44 统一改造与最新默认参数表**：
   - `settle_pair`：`keep` 立即标定 `settled="keep"` 退出复测与保护；`defer` 期间通过 `protected_twin_units` 受保护，满 `twin_max_defers=2`（3 个完整 $\Lambda$ 窗）仍处中性带即升级为 `"graduate_neutral"` 并入全池与老单元长期共训；在 `merge` / `merge_undiff` 时同步置位 `micro_verification_failed=True` 让下一平台窗轮转给宏观轴；`r2_twin_lifecycle=True` 下 `_verify_cohorts` 不再对 `"unit"` 启用旧式留存硬锁。
   - 开放平台门限与慢群防退化：R2 协议定稿将 $d(\text{loss})/d\Lambda$ 平台门限由过严的 `0.008 / 0.005 / 0.04` 放宽至 `0.030 / 0.025 / 0.10`（实测使 `1.21M` 小种子跨四轴自然生长）；叠加无损 `P` 边界合页去相关（`margin=0.25`, `weight=1e-3`）、广义 Rayleigh `d_p`（`beta=2.0`）及连续 `0~1` 软归位/比例软回弹稳态门（`homing`, `min_gate_tol=0.03`, `rebound∈[0.05, 0.15]`）。

   | 参数 / CLI | 默认值（R2 v1.9 定稿） | 作用域 |
   |---|---|---|
   | `--r2-protocol` | `False`（总开关） | 同步开启 `opt_action_mode` / `r2_prune_mode` / `r2_twin_lifecycle` / `capacity_ceiling_gate` |
   | `eval_action_budget` (`--eval-action-budget`) | `0.04` | 每次计划评估对应的 $\Lambda$ 预算 |
   | `min_val_slope_per_action` / `min_train_slope_per_action` | `0.030` / `0.025`（R41 放宽） | 非均匀 NW $d(\text{loss})/d\Lambda$ 下降判定下限 |
   | `plateau_lcb_margin_per_action` (`--grow-lcb-margin-action`) | `0.10`（R41 放宽） | 经 Bonferroni + NW SE 调整后的 $d(\text{loss})/d\Lambda$ LCB 边界 |
   | `grow_max_consecutive_units` | `1`（`--r2-protocol`；非 R2 为 `2`） | 微单元连续扩张后强制让位宏观轴的上限 |
   | `cooldown_action_budget` / `warmup_action` | `0.20` / `0.06` | 生长后 $\Lambda$ 冷却期与新生参数局部预热预算 |
   | `twin_boost_action_budget` / `twin_merge_action_budget` | `0.35` / `0.40` | 孪生 `3×` 助推衰减与单轮 `merge_dval` 结算窗 $\Lambda$ 预算 |
   | `settle_min_action` / `settle_max_action` | `0.30` / `0.60` | 宏观自校准门 `V7HomeostasisController` 沉淀 $\Lambda$ 上下限 |
   | `min_gate_tol` (`--calib-min-gate-tol`) / `soft_rebound` | `0.03` / `True`（`[0.05, 0.15]`, `gain=100`） | 连续 `0~1` `homing` 收敛容差、近 `1.0` 贴合及比例软回弹步长 |
   | `--p-decorr-weight` / `--p-decorr-margin` | `1e-3`（`--r2-protocol`；否则 `0.0`）/ `0.25` | 活跃切片行归一化 `P` 边界合页余弦去相关权重与自由带上限 |
   | `twin_dp_crowding_beta` (`--twin-dp-crowding-beta`) | `2.0` | 定理 1 抗拥挤广义 Rayleigh 商右白化惩罚系数（`0.0` 退化为纯 SVD） |
   | `dead_rms_ratio` / `dead_share_ratio` / `prune_min_batch` | `0.10` / `0.15` / `4` | 一阶死单元幅度比 / 份额下限 / 前置预检最小批量与退避上限 `4×` |
   | `max_dead_unit_frac_for_growth` / `twin_max_defers` | `0.05` / `2` | 容量上限死单元容忍比例 / `defer` 最大顺延次数（3 窗毕业） |

## 5. 全链机制闭环：硬底线 vs 软空间分层表

V8 严格区分**「不可退让的物理/数学硬底线」**与**「给模型留足余地的软演化空间」**，避免把探索参数当成死规定：

| 层级 | 机制项 | 约束形态 | 具体规则 |
|---|---|---|---|
| **硬底线（极少）** | **INV-1 分裂与扩宽中性** | 代数恒等式（相对判据，v1.3 R9） | 分裂（含 **`P` 与 `W_out` 均对半**）与 `bus_dim` 扩宽瞬间 `max|Δlogits| ≤ 1e-5·max|logits|`；`merge_dval(t=0) == 0`（`|·| < 1e-6`）。实测：`W_out` 对半 5.7e-5（相对 6e-6）；不减半 1.8e-1。**v1.4 框定**：INV-1 是**逐事件的仪器测量**而非声明性主张；按 MATH-ADJUDICATION §10 登记原则「不能用行为容差消解错误等式」，此界只覆盖浮点舍入、**不豁免代数误差**（U2 教训：出生中性只在投影参数域内成立，D-42→D-44 实测 13.4–22.0 → 0.0） |
| **硬底线（极少）** | **INV-2 数值安全与可续训** | 工程不变式 | 零 `NaN/Inf`；全池修剪附影子回滚防遗忘；Checkpoint 完整序列化全部控制器状态（`active_twin_pairs`、软退避计数、平台期统计、修剪账本）并有往返回归测试 |
| **软空间（宽松）** | **双生分化与结算** | 宽进 + 延期 + 毕业共训（R37） | 不卡 `cos` 绝对值；`merge_dval < −ε_noise` → `keep` 永久退队；未分化对在护栏内顺延最多 `twin_max_defers=2`（3 窗）后升级 `graduate_neutral` 入全池与老单元长期平权共训；`cos ≥ 0.99` 未分化或有害退化走 `merge_units_pair_` 无损回收；判定只认 `merge_dval`（`remove_dval` 仅诊断） |
| **软空间（宽松）** | **预激活健康带** | 可逆解饱和（v1）+ 软气囊（ablation） | 按组监测 `mean tanh'`；`<0.25` 时该组预激活整体除以 `s_g` 使恢复至 `≈0.5`（零新损失项、可逆）；`L_sat` 仅在可逆方案不能维持时启用 |
| **软空间（宽松）** | **跨轴冷却与重启** | 软指数退避 + 宏观解锁 | 取消永久锁轴；单轴遇阻仅拉长退避间隔，宏观生长或压力回升即重置冷却 |
| **软空间（宽松）** | **破缺幅度与 LR 助推** | 相干自适应 + 平滑余弦 | `α = (0.15+0.35·coh)·‖p_*‖`、**首轮取上限 `0.5‖p_*‖`**（R11，v1.5 R27 同步）；局部 LR 助推**首轮 `M_lr=3.0`**（R12）、`T_boost=1000` 平滑回落 |
| **软空间（宽松）** | **连续 `0~1` 稳态门校准** | `homing` 割线/二分 + 比例软回弹（R43） | 放弃离散 `0.25` 固定阶梯；下探检出阻力即入 `homing` 并按 `grad`/`eval_fn` 收敛至任意连续 $g^*\in(0,1)$（`min_gate_tol=0.03`）；需恢复时按 `clamp(|sens|·100, 0.05, 0.15)` 比例回升并贴合 `1.0` |
| **软空间（宽松）** | **`P` 空间防低秩退化** | 边界合页去相关 + 抗拥挤 `d_p`（R44） | 活跃切片内仅惩罚 `|cos(p_i, p_j)| > 0.25` 的过挤读出对（自由带内零惩罚，区分于 Round 4C `λ_orth=0` 的无条件双生排斥），配合 $C_g = I_d + \frac{\beta}{U_g}\hat{P}_g^\top\hat{P}_g$ 引导新孪生避开旧方向堆叠 |

## 6. V7 vs V8 双阶段对照协议（重相对胜出与趋势，不卡死绝对数字）

对照实验以**「同一底座、相对 V7 明显改善、看清动力学趋势」**为核心，不设容易误杀慢熟特征的苛刻绝对数字墙：

### 阶段 A0（历史归档；v1.6 R31 已由从零协议取代）
- **历史底座与归档证据**：于 R3 终点 `best_v7.pt`（58,081 步，`val=1.3299 / bpb=1.9187`）完成四臂 bench 验证（`data/v8_a0_20261213/v8_a0_arms.jsonl`，`test_v8_a0_split_plr_bench_20261213.py`）：实测直接测得 `v7_split_R`（`SNR_a = −0.095`，cos 锁死 `0.9978`）与 `v8_split_P_lr`（`SNR_a = +0.452`，cos 破至 `0.9914`，与速率公式预测 `0.9917` 仅差 `3e-4`，出生 INV-1 `9.9e-7`）的锁芯签名；同时确定旧收敛壳残差弱且带 V7 历史包袱，按 R31 裁定 `A0'` 停跑、A0 对微轴处置不绑定，正式转入从 step 0 干净开跑的端到端阶段 B。

### 阶段 A：微单元分裂-结算自由曲线验证（R1 已兑现机制闭环）
- **强制生长仪表保留**：`train_v8_stage1.py` 已接入 `--force-grow units:<g>:<k> --force-grow-at <STEP>`（经 `growth_lineage` `forced` 戳保证跨 resume 仅发一次）。
- **R1 自由曲线机制兑现（2026-12-13）**：`data/v8_stage1_r1/`（`v7_seed_224` 从零，在飞）在 step 4,000 孪生出生后，对 1（`g1_u5`）于 step 6,800 触发 `merge`、对 2（`g1_u57`）持续分化至 `cos_r=0.8805` 后于 step 12,800 站位裸切回收，两条退出路径均实现零未分化误伤闭环，并在 step 26,800 自然生长出 `expr_layer 1→2`（`5.91M→6.42M`）。

### 阶段 B：连续活体纵向成长验证（同源自我突破 + 跨代对比，R47 修订）
- **历史对照基准 1（V7 冻结归档曲线）**：V7 R3 最终归档曲线（`step=58,081` 终点 `val=1.3302 / bpb=1.9190`；`best_v7.pt` @57,881 `val=1.3299 / bpb=1.9187`，总参 `9,196,093`，三次微单元 cohort 留存率 `0.0%`）。
- **可选效率参考（原 R24 同参数量预分配对照臂，R47 起不再列为强制门禁）**：与 V8 某档终态参数量从 step 0 直配、units 轴零生长事件的静态对照——保留 R24 历史教训档案以供未来离线效率评估，但依据 R47 裁决，连续生长活体的核心目标是在无固定天花板约束下伴随生长持续拉高自身能力上限，**不再强制要求跑赢或消耗算力补齐预分配静态臂**。
- **实验组 R1（已收官归档，`e5f6661aa`）**：`taiji/v8/` 初版步数/吞吐节拍（`[96×4]` 启、`58,081` 步完整曲线，`val=1.3377 / bpb=1.9298`，`best=1.3374 @57,200`，终态 `6.72M` 参 = `-27%` vs V7 R3，6 次生长 + 7 次修剪，全生命周期五通道闭环）。
- **实验组 R2（定稿推荐，`--r2-protocol --enable-equal-prune`，自动启用 `--corpus-seed`，本地 R2–R4 收官 → Colab L4 首轮 `v10` 突破）**：由语料频谱直构 `1.21M` 紧凑小种子（`d_model=96, u=[24×4], r=[8×4]`）。本机阶段完成 Round 1 静态基线（`1.5745 / 2.2715 @58k`）、Round 2–3 开放生长（`3.48M @173k`, `val_v9_clean=1.8575`）与零泄漏 `v9_clean` Round 4 收官（`step=231,845`, `3.66M`, `d=160, serial=4, expr=4, wb=64, ev=3, u=[27,42,50,57]`, `val_v9_clean=1.7935 / val_v9_old=1.7198 / val_v7=2.2099`）。随后以 R49 加固链路无缝迁入 Colab L4（`B=64, L=1024, bf16+tf32`）切入全局去重含对话/Agent 的 `v10` 课程语料并推至 **`step=260,160`（`data/v8_stage1_l4_v10/best_v8.pt`，`4,836,336` 参 `4.84M`，当前主线首选底座）**：全程 0 无效罚分、0 锁轴，自然完成 3 轴有效生长——`bus_dim 160→192 @235,548`（`gate=1.0`）、`units 176→182 @241,436`（6 对全分化 `cos_r=0.921–0.949` 并毕业，活跃未决 `0`）、`window 64→96 @244,244`（`seq_len=1024` 解锁后即刻触发，`gate=1.0`），`val_v10` 从零样本 `2.1286` 大降至 **`1.8244 bpb`**（长上下文单调 `128→1024: 1.9841→1.7482`），`val_v9_old=1.7171`、`val_v7=2.1769` 再创新低，`val_v9_clean=1.8043` 基本守住，6 项领域探针 5 项大进（`python_code 2.5146→2.1550`、`math_logic 1.6608→1.4821`、`english 1.5514→1.4470`），长距复制 `gap_147` 几乎翻倍至 **`+0.6866 bpb`** 且 `gap_363/507` 首次全正（`+0.1379/+0.0927`），182 单元无饱和且 `er_P` 四组全面走高。另实测 6k 步 `route_a` 二阶段对照（`step=266,215`，`4.84M`）：虽将 `python_code` 再压 `-0.4540` 至 `1.7010` 且显著缓解贪心复读，但因旧底包 + 30% 固定模板算术连刷 2 轮引发 `val_v10` 遗忘（`1.8804`）、`math_logic` 模板过拟合（`2.0205`）与 `evidence cross_topic` 掉至 `0.670`，故不替代 `260k` 主线底座。诚实边界：`4.84M` 贪心中文续写仍存重复环与事实/算术误差，开放词表通用对话与多步推理仍未签字。
- **核心裁定维度（R47 纵向自我突破三项硬标尺）**：
  1. **纵向破顶能力上限**：每当旧规模撞到自身平台后，新增规模必须在独立验证集与领域探针上持续打穿“过去的自己”（例如 `1.21M@58k 2.2715 → 2.30M@94k 2.0390 → 3.47M@147.8k 1.8915`），并在后续扩宽/扩深台阶保持有效下降而不陷入组级饱和死锁；
  2. **新增结构因果真承重**：新长出的层、通道、窗口与保留下来的微单元在训练后通过消融/`merge_dval`/子代再分裂验证真实贡献增长（非虚胖堆参，打破 V7 `0.0%` 零留存僵局）；
  3. **全器官随生长同步变强**：伴随参数与容量生长，语言 `bpb`、工作缓冲逐字复制、证据检索、世界预测与多域能力须同步提升，不偏科或以牺牲记忆/预测器官换取单一语言分数。

## 7. v1.2 增补：实测锚点与验收清单

### 7.1 真实 checkpoint 实测锚点（供设计对照，2026-12-12）

| 读数 | 数值 | 来源 |
|---|---|---|
| 零出生增长律 | `‖R_new‖` 100/300/500/1200/2000 步 = 0.0054/0.0152/0.0203/0.0203/0.0232；活单元 1.012 | `newborn_growth_law.json` |
| `r_scale=0.05` 出生 | `‖R‖` 500/1000/2000 步 = `[0.0515,0.046] / [0.0516,0.0462] / [0.0502,0.0485]`；`remove_dval` `−8.65e-4 / −6.17e-4 / +1.57e-4`；`fisher_ratio 0.574→0.272→0.124→0.397` | `split_vs_rscale.log` |
| 零出生（中性） | `R` 从 0 长到 `0.017–0.026`（500/1000 步，即活单元的 2%）；`remove_dval ±2e-5`；`fisher_ratio 0.0002–0.0015` | 同上 |
| `R` 侧分裂 | `‖R‖=[1.111,1.279]` 稳定；`remove_cohort +1.59e-3→+1.65e-3`；`remove_last +4.71e-4→+9.99e-4`；`fisher_ratio 1.84→1.04→0.92→1.36`；`cos(r_+,r_-)=0.9984` 恒定 | 同上 |
| 解饱和剂量 | `Δval ≈ 1.05e-3·(s−1)²`；÷4 后梯度因子 0.10→0.57 | 台账 §9.5 |
| 饱和态普查 | group 2/3 的 `mean tanh'` = 0.09/0.10；group 3 静态码 94% 坐标符号固定 | 台账 §9.5 |
| V8 A0 锁芯签名 | `v7_split_R` `SNR_a=-0.095`、`cos=0.9978` vs `v8_split_P_lr` `SNR_a=+0.452`、`cos=0.9914`（预测 `0.9917`）、INV-1 `9.9e-7` | `data/v8_a0_20261213/v8_a0_arms.jsonl` |
| V8 R1 自由曲线全周期 | 58,081 步 `val=1.3377 / bpb=1.9298`（best `1.3374 @57.2k`），`6.72M` 参（`-27%` vs V7 R3 `9.20M`）；`expr 1→2@26.8k`、`serial 1→2@54.4k`、`units@4k/47.4k/51.2k/57.2k`，五通道齐备，`best` 时 `twin_pairs=0` | `data/v8_stage1_r1/`（提交 `e5f6661aa` 归档） |
| Stage-A 语料直构小种子 | `corpus_seed`（`1.21M`, `d=96, u=24, r=8`）step 0 `val=2.9820 / 4.3022 bpb`（同拓扑随机 `5.5940 / 8.0704`）、`organ_bus_gain=+0.1813`、`tanh'_cand=0.914`、`|cosR|=0.0`；100 步 AdamW `r1_val=2.7463 / 3.9621 bpb` vs 随机 `4.0990`（冷启/短程读数） | `data/v8_analytic_seed_bench/report.json` (`v2`) |
| V8 CPU 无损吞吐加速 | 4 线程 CPU `b32×L512`：`R2_1.2M` `10,664.8 → 15,040.8 bps`（**`+41.0%` / `1.41×`**，`step_ms 1533.27 → 1087.18`）；`R1_6.4M` `3,044.0 → 4,351.6 bps`（**`+43.0%` / `1.43×`**，`step_ms 5371.88 → 3757.74`）；CUDA 路径仅代码/单测校验 | `data/v8_throughput_bench/{baseline_before,after_opt}.json`、[test_v8_throughput_parity_20261213.py](../../tests/test_v8_throughput_parity_20261213.py) |
| V8 R2 静态 58k vs 开放生长接训 R3/R4（本机收官） | `58k` 静态：`1.5745 / 2.2715`（`1.21M`, 0 生长）；`94k`：`2.30M, 1.4133 / 2.0390`；`147.8k`：`3.47M, 1.3111 / 1.8915`；**Round 3 收官 `@173,063`**：`3.48M`（`wb=64`）, `val=1.2799 / 1.8465`（`val_v9_old=1.7610 / val_v9_clean=1.8575 / val_v7=2.2491`）；**Round 4（`v9_clean` 零泄漏，`@231,845`）**：`3.66M`（`serial=4, expr=4, ev=3, wb=64, u=[27,42,50,57]`）, **`val=1.2598 / bpb=1.8175`**（`ctrl=1.3040`）、**`val_v9_clean_16x8x512=1.2432 / 1.7935`**、`val_v9_old=1.7198`、`val_v7=2.2099`；82 次孪生结算（`keep=5 / grad=21 / merge=5 / merge_undiff=2 / defer=49`），0 死单元堆积 | `data/v8_stage1_r2/{growth_receipts,metrics}.jsonl`、`data/v8_stage1_r2_clean/{metrics,growth_receipts,calibration_receipts,twin_settlements}.jsonl` |
| V8 R2 因果深度消融与 117 单元全检 | `expr_layer[1] +0.05878→+0.13692 (+0.1975 bpb)`、`bus_head[3] +0.09637 (+0.1390 bpb)`、`serial_stage[1]` 零消融跳升 13×（`+0.00065→+0.00853`）并在 live 中自然回弹 `0.50→0.75→1.00`；成熟 W1+2 孪生 `cosR 0.693–0.870`、`merge_dval +0.00067`；全检 `0/117` 死/饱和（`tanh'=0.785`），暴露 G2/G3 `P` 在 old96 上低秩（`er_P=4.7/6.5`）→ R44 修复 | 本机诊断记录 & R2 `calibration_receipts` / `growth_receipts`（非阶段 B 终局） |
| R45/R46/R48 宏观均衡、跨事件对齐与防切除死循环验证 | 六轴轮转解锁 `window (32→64)` → `evidence_head (2→3, delta=0.5)` → `cog_dim (48→80)`；`bias_init=-14.0` 通过 `INV-1 <= 1e-5` 且 800 步平滑解冻至 `>-2.0`；`bus_dim +32` 后 `forward_cross_event_window` 将 `world_up` 新行从 `0` 唤醒至 `norm>0.05` 并拉升双向余弦；`active_calibration_axes`、全切除撤防 `pending_growth_eval`、`+ axis_ineffective` 降级与 `locked_axes` 可见性锁定在单测中 | [test_v8_macro_balance_and_world_pred_20261215.py](../../tests/test_v8_macro_balance_and_world_pred_20261215.py)（全绿） |
| R4 终局全器官四支柱与因果消融（`step=231,845 @3.66M`） | **上下文/复制**：`context_bpb_v9_clean 128/256/512 = 1.8318/1.8339/1.7974`，`copy gap_75/147/219 = +0.5431/+0.3728/+0.2507`（vs V7 `-0.2238` @219）；`window_tail→0` 退化 `+0.0150 CE (+0.0216 bpb)` 且 `gap_147/219` 跌至 `+0.0858/-0.0352`；**世界预测/证据**：`world_pred slice0/mean32_cos_u = 0.8959/0.8516`、`cos_z=0.9461`、`world_up_new_norm=0.5089`、`evidence cross_topic=0.7354`（`evidence_head[2]→0` 致 `disc -0.0070` / `cross_topic -0.0264`）；**`homing` 内点最优与深层承重**：`serial_stage[3]@0.3438` 消融 `0.0→+0.0053 CE (+0.0077 bpb)` / `1.0→+0.0100 CE (+0.0144 bpb)`（严格内点最优），`serial_stage[2]→0` `+0.0402 CE`、`expr_layer[3]→0` `+0.1621 CE`、`bus_head[4]→0` `+0.3246 CE`；**单元健康**：`tanh'=0.681–0.794`、`|cosR|=0.096–0.105`、`er_P` `[17.65,19.64,8.39,17.28]`；**边界**：`qa_dialogue` 降到 `1.7845`，单样 `math_logic 1.6608 / python_code 2.5146` 略回落，贪心生成仍有重复环 | 本机四支柱与门控消融实测（`data/v8_stage1_r2_clean/best_v8.pt`） |
| **L4 首轮 `v10` 主线里程碑（`step=260,160 @4.84M`，当前主线底座）** | **拓扑与自然生长**：`3.66M→4.84M`（`d=192, wb=96, u=[29,42,52,59], serial=4(g3=0.3438), expr=4, ev=3`），3 轴生长（`bus@235.5k / units@241.4k / wb@244.2k`）0 罚分 0 锁轴；**四标尺语言**：`val_v10=1.2646/1.8244`（零样本 `2.1286` 降 `-0.3042`、`seq 128→1024: 1.9841→1.7482`）、`val_v9_clean=1.8043`、`val_v9_old=1.7171`、`val_v7=2.1769`；**探针**：`python_code 2.1550 (-0.360)`、`math_logic 1.4821 (-0.179)`、`english 1.4470 (-0.104)`、`qa_dialogue 1.7677`、`classical_zh 2.4609`、`modern_zh 1.3459`；**复制/子系统**：`copy gap_75/147/219/363/507 = +0.6913/+0.6866/+0.1880/+0.1379/+0.0927`，`evidence disc/cross_topic=0.2137/0.7802`，`world_pred v9 mse 0.0518→0.0267`（`cos_z=0.9206, cos_u=0.7087; v10 cos_u=0.7743`）；**因果消融**：`bus_head[5]→0` 致 `v10 +0.1831 CE (+0.2642 bpb)`、`window_tail(64→96)→0` 致 `gap_147` 崩跌 `-0.4914 bpb`（`+0.6866→+0.1952`）、`serial_stage[3]@0.3438` 呈 `+0.0252@0 / +0.0728@1` 更深内点最优、`expr_layer[3]→0` `+0.3166 CE`；**182 单元**：`tanh'=0.802–0.882`、`|cosR|=0.089–0.100`、`er_P [19.35,20.62,9.45,21.81]`；`py_code` 贪心摆脱死循环（`dist3=0.64`），但中文贪心仍有重复环且对话/推理未达标 | `data/v8_stage1_l4_v10/best_v8.pt`、`data/v8_stage1_l4_v10/v8_l4_260k_audit.json` |
| **L4 二阶段 `route_a` A/B 对照（`step=266,215 @4.84M`，配方诊断）** | 从 `260k` 在 `train_v8_route_a_mix.bin`（`200M` 旧 `v9_clean` + `30%` 含模板算术/干净代码）续跑 `6,056` 步（~1.98 Epoch，0 新生长）：**正向**——`python_code` 暴降 `-0.4540` 至 **`1.7010`**、`classical_zh 2.3661`、`modern_zh 1.3247`、`gap_507 +0.1096`、贪心复读显著缓解（`zh_fact/qa/commonsense/mem dist3` 升至 `0.76–1.00`）、`bus_head[5]` 承重升至 `+0.2020 CE`；**代价**——`val_v10` 遗忘 `+0.0560`（`1.8804`）、`val_v7` 略退（`2.1932`）、`math_logic` 因固定模板算术背诵反升 **`+0.5384`**（`2.0205`，采样吐出固定模板人名）、`evidence cross_topic` 跌至 `0.670`。结论：不替代 `260k` 主线，下轮应将真实干净代码（~8–10%）直接混入 `v10` 大底包并剔除低多样性模板算术 | `data/v8_stage1_l4_route_a/best_v8.pt`、`data/v8_stage1_l4_route_a/v8_l4_route_a_audit.json` |

### 7.2 验收清单（V8 建包、R2 协议与阶段 B 门禁）

- [x] **INV-1 分裂与合并恒等**：`grow_units_split_p_`（含 `W_out` 对半）相对判据 `max|Δlogits| ≤ 1e-5·max|logits|`（模型级实测约 `1.5e-6`）；`merge_dval(t=0) = 0`；`merge_units_pair_` 逐位还原 `W_out,+ + W_out,- = W_out,*`、`P,+ + P,- = P,*`、`R` 均值（已由 `test_v8_event_core_growth_20261213.py` / `test_v8_model_capsule_20261213.py` 覆盖）。
- [x] **INV-2 全状态持久化与续训**：`V7GrowthController`（`twin_pairs`、退避、账本、`cum_opt_action`、`action_window`、`cooldown_until_action`）、`V7HomeostasisController`（`tasks`、`created_action`、`homing` 区间状态）与 `r2_clock_state` 完整往返序列化并在冷启/续训冒烟验证无漂移。
- [x] **动量继承与读出 2× 硬层限定**：无助推下 **R 侧**孪生 (`0.5 m, 0.25 v`) 与父反事实轨迹逐位一致，**读出侧（`P` / `W_out`）每支 `1.0/1.0` 与父同尺度、等效和 2× 漂移**，无加性 floor（`test_v8_growth_controller_20261213.py` / `test_v8_a0_split_plr_bench_20261213.py`）。
- [x] **M34 merge 算子域与修剪-合并路由**：`merge_units_pair_` 仅接受注册双生对并拒绝未注册调用；`prune_units_equal_standing_` 对未分化对走 merge-into-sibling、对分化对走按站位裸切（`test_v8_model_capsule_20261213.py` + R1 全程双分支实测闭合）。
- [x] **ε_noise 批级配对 SE + FP 保底**：`ε_noise = max(ε_fp=1e-5, 2·SE)` 且 `settle_pair` 与 `twin_pairs_due` 门控在单元测试与 R1 实测中锁定。
- [x] **Stage-A 语料直构小参数种子 & R2 统一协议契约**：`analyze_v8_corpus_spectrum`、`derive_v8_corpus_topology`、`build_v8_corpus_seed_model`、`opt_action_mode` 非均匀 NW 检验与行动预算预热/助推、开放门限与 `merge`/`merge_undiff` 宏轴让位（R41）、一阶死单元 `select_dead_indices` + `prune_min_batch` 预检 + 指数退避 + 小种子自适应地板 `_resolve_prune_min_units`、`capacity_ceiling_gate` 及 `"keep"` 退出 / `"defer"` 保护 / `"graduate_neutral"` 毕业（`test_v8_analytic_seed_20261213.py` + `test_v8_r2_protocol_20261213.py`）。
- [x] **无损吞吐重写前后向等价与状态不变性（R40）**：`rsqrt`、3D `bmm` 事件核与 DeltaNet、缓存掩码、选择性叶节点敏感度跟踪、`defer_sync=True` 与 `_build_adamw_v8` 全数通过 `test_v8_throughput_parity_20261213.py`；CPU 实测 `1.41×–1.43×`。
- [x] **连续 `0~1` 软校准 + 边界合页 `P` 去相关 + 抗拥挤 `d_p`（R43/R44）**：非网格连续停点收敛（`0.63/0.37`、`eval-only` 阶跃屏障）、ABBA SPSA 与比例软回弹、`compute_event_core_p_decorr_loss` 严格活跃切片 + 自由带零惩罚、以及广义 Rayleigh 商 `_d_p_directions` 均通过 `test_v8_soft_calib_and_p_decorr_20261214.py`。
- [x] **六轴宏观均衡 + 扩窗平滑解冻 + 跨事件对齐与 `world_up` 唤醒 + 防切除死循环 + L4 交接加固（R45/R46/R48/R49）**：`window / evidence_head / cog_dim` 纳入 `_plan_macro_axis` 分级轮转（`max_wb_cap <= seq_len // patch_size`、第 3 证据头 `delta=0.5`）、`expand_window_neutral_(bias_init=-14.0)` + `step_window_tail_thaw_` 800 步解冻及 `INV-2` capsule 持久化、`forward_cross_event_window` 逐事件 `goal / pred_horizon_dt` 与 `world_up` 唤醒锚、`active_calibration_axes` 保护 / 全切除撤防 `pending_growth_eval` / `axis_ineffective` 降级与 `locked_axes` 可见性、以及多组 AdamW 名称映射断点续训 / `--reset-corpus-state` / Drive 原子同步 / 作用域编译钩子均通过 `test_v8_macro_balance_and_world_pred_20261215.py` 与 `test_v8_l4_handover_and_resume_20261217.py`（V8 10 套测试共 **79 项全绿**）。
- [x] **阶段 A0（历史台架试车，R31 归档取代）**：已在 R3 终点完成四臂读数与锁芯机制归因（`SNR_a −0.095 vs +0.452`），按 R31 归档不作微轴处置绑定。
- [ ] **阶段 B 连续活体纵向自我突破与全器官共成长验收（R47）**：V8 R1 已收官（`1.3377/1.9298 @6.72M`）；R2 已完成本地 Round 1–4 并首次在 Colab L4 `bf16/tf32` 上完成 `v10` 接力（`1.21M@58k 2.2715 → 2.30M@94k 2.0390 → 3.48M@173k 1.8575 → 3.66M@231.8k v9_clean 1.7935 → 4.84M@260.2k v10 1.8244 / v7 2.1769 / v9_old 1.7171`），证实 3 轴自然生长（`bus_dim 160→192`、`units 176→182`、`window 64→96`）均因果真承重、复制增益跨 500B 全正且 182 单元无饱和；尚待向更大参数规模（`10M–20M+` / `bus_dim 224+`）、去模板干净代码混入或离线字节软标签蒸馏与阶段二/三闭环推进，同参数预分配对照臂按 R47 降为可选参考，通用中文对话与多步推理仍未签字。