# 态极 V1（`Taiji Native Architecture v1`）设计存档

> **决策日期**：`2026-08-25`（2026-09-17 增补机制与责任边界，2026-10-30 接入 N 主线重构指针）  
> **代际定位**：明确态极的**长期认知目标架构与认知所有权边界**，纠正早先「为反 Transformer 而自废注意力/可学习表征」的路线偏差。  
> **状态**：**长期目标规范（不冒称已实现）**  
> **权威全文**：[TAIJI_NATIVE_ARCHITECTURE_V1.md](../../active/TAIJI_NATIVE_ARCHITECTURE_V1.md) · [TAIJI_CORE_REQUIREMENTS.md](../../active/TAIJI_CORE_REQUIREMENTS.md)

---

## 一、五条核心纠偏（V0/TSK-v8 → V1）

V1 首要工作是在 §0 中明确指出先前路线把「原生」误解为排斥一切抽象所导致的五个结构偏差：
1. 原始 byte one-hot 只能是文本器官的边界编码，不应被强行当作完整内部概念表征；
2. 固定区域、固定 fan-in、固定群体与单 byte motor 不是完整架构；
3. 「不用 tokenizer / embedding / attention / optimizer」本身不是目标；
4. `N0–N11 / M5–M7` 等低层机制验证门槛不能被误用为通用智能能力门槛；
5. **认知所有权反转纠正**：Taiji 拥有表征、状态、记忆、目标、推理与行动选择；Seed 仅作调度、权限、时钟与持久化外壳（不可反客为主）。

## 二、目标组件与分层规划（P1–P2 纵切片）

- **四类分工记忆与持续状态**：工作记忆、情景记忆、语义记忆、程序记忆协同工作，并以 `Taiji-owned` 的版本化 `CognitiveState` / `NativeCheckpoint` 进行事务化恢复。
- **P1 兼容纵切片（已完成合同与适配器闭合）**：围绕 `TSK-v8` 建立版本化 v1 适配器与所有权门禁（证明恢复与契约闭环，不宣称智能）。
- **P2 局部特征与关系绑定探索**：引入 `LearnedPerception`（连续局部特征、可变时长 assembly）；后因连续目标负结果将关系定义收紧为 `AssemblyRelationCorpus`，在 `dialogue16` 与 `shared16` 上关闭结构性 A1 关系子门（仅结构子门通过，非自然语言能力）。

## 三、演进边界

V1 定义了**长期靶标与所有权宪法**，但尚未解决两项工程与训练核心命题：① 在真实连续分布变动下如何在保留旧技能的同时做继承式扩容（由 [V2 档案](DESIGN-TAIJI-V2_ARCHIVE.md) 接手）；② 用怎样的紧凑神经核心承接可学习内容读取、行动信用与字节级开放任务（由 [V3 / U2 档案](DESIGN-TAIJI-V3_U2_ARCHIVE.md) 接手）。
