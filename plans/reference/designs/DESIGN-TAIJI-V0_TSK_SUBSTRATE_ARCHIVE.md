# 态极 V0（`TSK-v8` Substrate Kernel）设计存档

> **代际定位**：Taiji 最初的可执行原生基板内核（Substrate Kernel，内部 checkpoint 格式 `taiji-native-v7`、`TSK-v8` 谱系），对应仓库默认轻量示例 `Seed()` 与官网 3D 交互原理视图所展示的三皮层区机制；**不是**后续 `V4/V5–V8` 字节事件图主线。  
> **状态**：**兼容保留（已归档定型）**  
> **规范全文**：[TAIJI_SUBSTRATE_KERNEL_V8_SPEC.md](../../archive/implementation/TAIJI_SUBSTRATE_KERNEL_V8_SPEC.md) · **源码地图**：[TAIJI_CODE_WIKI.md](../../../TAIJI_CODE_WIKI.md)

---

## 一、核心设计思想与数据流

`TSK-v8` 实现了一条完全脱离 Transformer、注意力权重与反向传播的**纯局部三因子神经动力学**链路：

```text
原始字节 (0..255 + 256=EOS)
  → ByteSensor（257 fixed one-hot 感受器，无 tokenizer / embedding）
  → TaijiFabric（3 个皮层区 R0/R1/R2，默认 region_sizes=(128, 96, 64)）
       ├─ SparseSynapses 固定入度（fan-in）稀疏快预测 + 慢速巩固解码
       ├─ 自上而下误差反投影（scatter-add）与区际局部循环转移
       ├─ 膜电位 / 自适应阈值 / 侧抑制 / 快慢资格迹更新
       └─ 清醒快通路更新 vs 睡眠门控慢通路巩固
  → EpisodicField（192 单元分布式情景场，cue-event 联想补全，非 KV slot 复制）
  → SparseReceptorBank（将皮层活动与迹折叠到 48 个共享感受器通道）
  → ByteMotor（257 字节动作单元，支持次字节局部 settle 与带运行基线的三因子奖赏学习）
```

## 二、核心源码与契约模块

| 模块 | 核心职责 |
|---|---|
| [taiji/config.py](../../../taiji/config.py) | `TaijiConfig` 与 `CapacityPolicy`（区域比例 `(1.0, 0.75, 0.50)`、突触入度比例、情景元素编码、边界容差） |
| [taiji/sparse.py](../../../taiji/sparse.py) | `SparseSynapses`（`pre_index[post, edge]` + `edge_weight[post, edge]`、`requires_grad=False`，gather-sum / scatter-add 与局部更新） |
| [taiji/state.py](../../../taiji/state.py) | `RegionState`、`MemoryState`、`TaijiState`、`PendingAction` / `PendingExperience` 不可变与原子状态契约 |
| [taiji/organs.py](../../../taiji/organs.py) | `ByteSensor`、`SparseReceptorBank`、`ByteMotor` |
| [taiji/memory.py](../../../taiji/memory.py) | `EpisodicField`：按新颖度与绝对奖赏门控写入，结合熟悉度与递归共振门控读出 |
| [taiji/fabric.py](../../../taiji/fabric.py) | `TaijiFabric.step(...)` 九阶段因果时步与多区快慢巩固调度 |
| [taiji/model.py](../../../taiji/model.py) | `Taiji` 主体封装：`observe / act / settle_action / learn_bytes / score_bytes / generate / checkpoint / restore` |

## 三、演进边界与向后续代际的过渡原因

1. **已证实的能力**：通过了 `N0–N11` 与 `M5` 基础机制反证门槛（确定性状态演化、稀疏算子与稠密等价、两类延迟迹消融、带奖赏反馈的主动环境交互、跨 episode 分布式情景写入与共振检索）。
2. **结构天花板（促成 V1/V2/U2 重构）**：固定入度随机稀疏图 + 纯局部三因子规则无法提供端到端跨层信用分配与复杂组合表征，长开放中文语料与跨目标绑定能力受限。因此 [TAIJI_NATIVE_ARCHITECTURE_V1.md](../../active/TAIJI_NATIVE_ARCHITECTURE_V1.md) 明确将 `TSK-v8` 定位为低层实验内核，并在后续转向可学习内容状态与原生神经元/事件图骨干。
