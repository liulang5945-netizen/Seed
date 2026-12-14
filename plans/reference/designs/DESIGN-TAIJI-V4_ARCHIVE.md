# 态极 V4（`taiji-native-byte-group-v4` / `N38–N44`）设计存档

> **时间跨度**：`2026-11-26 → 2026-12-03`（`N38` 原生字节组骨干、`N39` 运行时闭环、`N40` 持续生命体、`N41` 快慢反射弧、`N42–N44` 热替换确认与全池修剪）  
> **Schema**：`taiji-native-byte-group-v4`  
> **状态**：**探索收口完成（兼容权重 `data/n38_native_zh_v4_l4/` 保留，未签通用对话）**  
> **主实现与权威档案**：[native_cognitive_backbone.py](../../../taiji/native_cognitive_backbone.py)、[PLAN-N39-N42](../../reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)、[RESULT-N44-1-01](../RESULT-N44-1-01_FULL_POOL_UTILITY_PRUNING_20261203.md)

---

## 一、核心架构组件

1. **纯 UTF-8 原生字节与级联感受锥（[native_cognitive_backbone.py](../../../taiji/native_cognitive_backbone.py)）**：
   - 输入词表 `BYTE_VOCAB = 259`（`0..255` 字节 + `EOS=256 / BOS=257 / PAD=258`）、输出 `OUT_VOCAB = 257`（配 `utf8_mask` 合法字节掩码）；
   - 3 层因果 SiLU Conv1d（`k=3, d=1/2/4`）接 `patch_size=4` 位置感知压缩与 15B 流式感受野，严格在 `EOS_BYTE` 处做因果 episode 隔离。
2. **两级垂直多层加法总线 + 工作缓冲因果 RoPE 注意力**：
   - `2 stages × 3 groups = 6 groups` 频带锁定持续神经群（`scale_floor_norm`、`smooth_unit_ball`、`fast_read_norm`），含输入条件化群漏门 `ell_t(x)`、低秩选择性保持优先门 `c_t(x)`、`O(U * R)` 因子化递归与空心跨群消息（`k != g`）；
   - [native_working_attention.py](../../../taiji/native_working_attention.py)：bounded 因果 RoPE 工作缓冲 Patch 注意力（`O(P * W)`）。
3. **Delta-KKT 快记忆与 SwiGLU 表达解码**：
   - 零延迟查询 `q(H_{p-1}, u_p)` 驱动逐 tick 闭式近端误差修正 Delta-KKT 快记忆 `F_p`；乘法 SwiGLU 解码器协同 `U2 §7` 复制机制。
4. **运行时、持续生命体与全池代谢（`N39–N44`）**：
   - [native_runtime.py](../../../taiji/native_runtime.py)：接管 `Seed.open_native_runtime` 与 `hot_swap_backbone_checkpoint`；
   - [reflex_system.py](../../../taiji/reflex_system.py) & [fast_reflex.py](../../../taiji/fast_reflex.py)：分层快慢反射弧（`System-0/1/2`）；
   - `N44`（[RESULT-N44-1-01](../RESULT-N44-1-01_FULL_POOL_UTILITY_PRUNING_20261203.md)）：取消 `base` 单元淘汰特权，实测从 `best_step10750.pt` 联合裁剪 `96` 个弱单元（`94 base + 2 grown`，`22.69M→22.49M`），`retention_drop=0.0`，净收益 `+0.015591 nats`。

## 二、向 V5 过渡的结构原因

`V4` 将字节生成、时间流逝与工作思考耦在同一个逐 patch 递归里，且其 `Delta` 写回与范数投影会混写来源影响，难以按真实结果单独撤销/追溯或分离外部环境时间与内部思考微步。因此在 `2026-12-04` 决定开启**直接替换的新一代五算子连续时间事件图 `V5`**（见 [V5 档案](DESIGN-TAIJI-V5_ARCHIVE.md)）。
