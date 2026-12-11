# Seed — Runtime for the Taiji Native Cognitive Model

[简体中文](README.zh-CN.md) · [Project Site](https://taij-seed-liulang.traesite.cn/) · [Project map](docs/README.md) · [Contributing](CONTRIBUTING.md)

**Taiji (态极) is the native cognitive model being developed in this project.** Its architecture explores how perception, memory, world models, reasoning and action can work together in a model that develops through experience. **Seed** provides the runtime, experiments, APIs and product interface around the model.

The long-term goal is a model that carries knowledge and internal state across interactions, learns from the consequences of its actions, and acquires new skills while retaining existing abilities. The repository brings the cognitive mechanisms and the infrastructure needed to study them into one place.

## What Taiji explores

Taiji's design centers on five connected ideas:

- **Continuity:** persistent internal state and a world model that can be revised as new observations arrive.
- **Memory with different roles:** working memory for the current task, episodic memory for experiences, semantic memory for shared knowledge, and procedural memory for skills.
- **Specialization and cooperation:** heterogeneous groups that contribute different representations and learning rules, with computation selected according to the task, uncertainty and resource budget.
- **Learning through action:** language, tools and environment interaction connected to observable outcomes that can inform later decisions.
- **Long-horizon development:** learning, replay, consolidation and structural adaptation that preserve useful prior capabilities. This is a research goal, not a demonstrated capability.

These are architecture goals under investigation. The current implementation contains research kernels and bounded prototypes; the complete architecture and general conversational ability remain open research goals. The [core requirements](plans/active/TAIJI_CORE_REQUIREMENTS.md) explain the motivation and the [architecture design](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md) defines the intended mechanisms and interfaces.

## How the project fits together

**Taiji owns cognition:** learned representations, state, memory, goals, reasoning and action selection. **Seed hosts it:** processes, devices, datasets, experiments, checkpoint management, APIs and environment adapters. **Taiji Harness presents it:** the web and desktop client, interaction surfaces and packaging.

The intended interaction loop is:

```text
Observations → Perception → State, memory and reasoning → Action
     ↑                                                    │
     └──────────── Environment feedback and learning ──────┘
```

The active research path is the **`taiji-native-event-graph-v6` (`TaijiEventGraphV6`) native event-graph architecture**, implemented in [event_graph_v6.py](taiji/event_graph_v6.py), [event_v6_runtime.py](taiji/event_v6_runtime.py) and [v6_growth_controller.py](taiji/v6_growth_controller.py):

- **Shared additive event bus and byte organ:** raw UTF-8 input (259 base symbols), causal convolutions and four-byte patches feeding a shared `d_model` additive bus with `d_ref`-anchored `scale_floor_norm_v6` (removing the `v5` `8d+5` concatenation bottleneck).
- **Multi-timescale recurrent event graph and sliding context:** four timescale-banded event groups (`taus = [0.1, 1.0, 10.0, 100.0]`), low-rank recurrence, serial SwiGLU residual transforms (`serial_stages` / `expr_layers`) and an expandable sliding working-buffer attention horizon (`work_buffer_cap`), paired with scoped ridge-regression evidence memory supporting exact revocation and object binding.
- **Noise-immune 5-axis zero-perturbation natural growth and equal-standing pruning:** fixed-weight split-half gradient coherence probes (`_probe_fixed_weight_coherence_v6`) trigger demand-driven online expansion along `units → rec_rank → serial_stage / expr_layer → bus_dim → window / evidence_head` with strict local-axis gating, AdamW moment preservation and ineffective-growth circuit breakers, while Taylor-EMA equal-standing pruning trims redundant units with automatic rollback.
- **22-rule live runtime parity:** [V6SubjectSession](taiji/event_v6_runtime.py) hosts `TaijiEventGraphV6` with full §41.16 persistent subject-state serialization, evidence lineage, dependency propagation and cross-event microstep semantics; earlier `taiji-native-event-graph-v5` ([event_graph_v5.py](taiji/event_graph_v5.py)), `taiji-native-byte-group-v4` ([native_cognitive_backbone.py](taiji/native_cognitive_backbone.py)) and `TSK-v8` remain predecessor and compatibility paths (see [code wiki](TAIJI_CODE_WIKI.md)).

## What is in this repository

| Location | Purpose |
| --- | --- |
| [`taiji/`](taiji/) | Native cognitive mechanisms and research prototypes |
| [`seed/`](seed/), [`seed_platform/`](seed_platform/) | Python API, runtime services, persistence and lineage |
| [`api/`](api/) | Backend interfaces for product integration |
| [`taiji-harness/`](taiji-harness/) | Web and desktop client in a separate TypeScript workspace |
| [`scripts/`](scripts/), [`instruments/`](instruments/), [`tests/`](tests/) | Experiment runners, measurement tools and verification |
| [`plans/`](plans/), [`reports/`](reports/) | Research designs, decisions and experimental evidence |
| [`docs/`](docs/), [`design/`](design/) | Contributor documentation and visual assets |
| [`neuroplex/`](neuroplex/) | Frozen legacy comparison and compatibility code |

## Quick start

Run these commands from the repository root with **Python 3.12+**. The base package depends on PyTorch; the client has its own setup.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/seed/test_project_identity.py -q
```

### Train, evaluate, or load the current v6 event graph

Prepared local/cloud checkpoints and binary datasets are stored outside Git under `data/`. Using Python 3.12+ and PyTorch:

```powershell
# Local Windows CPU Stage-1 annealed V5->V6 distillation / seamless resume / 4-pillar capability eval
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode continue -ContinueLrSchedule -Steps 14800 -MaxHours 3 -GrowMaxParams 20000000
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode eval -UseBest
```

```python
import torch
from taiji.event_graph_v6 import TaijiEventGraphV6
from taiji.event_v6_runtime import V6SubjectSession

ck = torch.load("data/v6_stage1_local/best_v6.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV6.from_capsule(ck["capsule"], device="cpu")
session = V6SubjectSession(model)
reply = session.feed_text_stream("清晨的阳光洒在湖面上，", max_new_bytes=64)
print(reply["generated_text"])
```

This is a stateful byte-level event-graph research interface, not a qualified general-purpose chat model.

### Compatibility: load the earlier v4 backbone

Prepare a local v4 training checkpoint first; model weights and training corpora are not distributed with the Git repository. The example uses the current local destination for the L4 checkpoint; replace it with your own compatible checkpoint if needed:

```python
from seed import Seed

runtime = Seed.open_native_runtime(
    "data/n38_native_zh_v4_l4/checkpoints/best.pt",
    state_dir="data/native_runtime",
    device="cpu",
)
response = runtime.observe_and_respond("清晨的阳光洒在湖面上，", max_new_bytes=64)
print(response["text"])
runtime.save("data/native_runtime/runtime.pt")
```

This is a stateful byte-continuation interface, not a qualified general-purpose chat model. The runtime also exposes `hot_swap_backbone_checkpoint()` for compatible topologies within the same lineage; capability and state-semantic retention under new weights still require validation.

### Compatibility path and services

The small Python API below uses the earlier TSK-v8 path behind the default `Seed()` to demonstrate byte learning and an in-memory checkpoint round trip; it does not train the v4 backbone above:

```python
from seed import Seed

model = Seed()
model.learn_bytes(b"abcdabcdabcdabcd", epochs=200)
checkpoint = model.checkpoint()
restored = Seed.from_checkpoint(checkpoint)
print(restored.generate(b"a", length=8))
```

This is a small research example. It exercises the byte-learning interface rather than demonstrating general language understanding.

For backend development:

```bash
python -m pip install -e ".[dev,legacy]"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

For the bounded `N36 / N37` delivery runtime and operational state machine CLI:

```bash
python scripts/taiji_n36_takeover.py build --bundle-dir ./taiji_bundle --seed 6801
python scripts/taiji_n36_takeover.py chat --bundle-dir ./taiji_bundle --utterance "请把红色杯子放到桌上。"
python scripts/taiji_n37_ops.py init-ops --bundle-dir ./taiji_bundle --initial-state Qualified
```

Client setup and build instructions are in [Taiji Harness contributing](taiji-harness/CONTRIBUTING.md). See [Seed contributing](CONTRIBUTING.md) for development checks and contribution guidance.

## Recent research

As of **2026-12-11**, development has progressed from the `v4` / `N38–N39` exploration into **`v5` validation, `v6` live multi-axis growth, and the in-progress `TaijiEventGraphV7` modular rewrite** ([distill_v5_to_v6_stage1.py](scripts/training/distill_v5_to_v6_stage1.py), [eval_v6_capability_suite.py](scripts/training/eval_v6_capability_suite.py); v7 lives in the `taiji/v7` package with `distill_v6_to_v7_stage1.py`, both not yet committed):

- **`v5` baseline and live equal-standing pruning (`2026-12-04 – 2026-12-08`):** `v5_r11` on Colab L4 (`20,836,059` total / `10,343,165` Stage-1 active parameters at `step=220,301`) verified live equal-standing unit pruning (`20,853,192 → 20,836,059` at `step=215,801`) and reached `val_select=1.4307` (`2.0640 bpb`) on the 1.0B-byte `v9` curriculum corpus ([build_v9_curriculum_zh_bin.py](scripts/training/build_v9_curriculum_zh_bin.py)).
- **`v6` architecture, 22-rule parity and annealed `v5 → v6` distillation (`2026-12-08 – 2026-12-10`):** removing `v5`'s `8d+5` bus bottleneck yielded an `8,078,173`-parameter `v6_seed_small` model (`2,892,227` Stage-1 active parameters, `3.58×` fewer active parameters than `v5_r11`). Trained locally on CPU (`B=32, L=512`, 3k annealed distillation steps followed by pure `v6`), it surpassed `v5_r11` by `step=50,200` (`val_select=1.4028 / 2.0238 bpb`, `val_v9_16x8x512=1.9325 bpb`, all six domain probes improved). Full V6+V5 suite stands at `87` passing unit tests.
- **First live zero-perturbation natural growth milestone (`2026-12-10`):** fixed-weight split-half coherence probes replaced AdamW step-to-step zigzag measurements, enabling the `8.08M` `v6` seed to detect a confirmed training plateau at `step=64,000` (`val_slope=-6.2e-5, t=-0.453, bus_coh=0.254`), execute online zero-perturbation `bus_dim` expansion (`d_model: 192 → 224`, `8,078,173 → 10,785,277` params) with preserved optimizer moments and zero loss disruption (`val: 1.3757 → 1.3758`), and break through the old ceiling within 1,200 steps to `val_select=1.3723` (`1.9798 bpb`, `ctrl=1.3860`) at `step=65,200`. The controller was then refined for strict light-to-heavy escalation (`units → rec_rank → serial_stage / expr_layer → bus_dim(step=16) → window / evidence_head`, `pressure_threshold=0.45`) and training resumed seamlessly from `step=65,200`.
- **`v6` closeout after its first natural growth (`2026-12-10 – 2026-12-11`):** the resumed run stopped cleanly at its wall-clock limit (`step=75,310`, `10,800 s`) with the single zero-perturbation `bus_dim` expansion kept and no unit pruning. The closing scorecard of the `10,785,277`-parameter model reports `val_v9_16x8x512=1.8633 bpb`, context `128/256/512 = 2.0573/2.0175/1.9599 bpb`, in-context copy `gap75 +0.6273 bpb`, world-prediction `cos_next=0.9342`, and six-domain `bpb` `modern_zh 1.3837 / qa 1.9537 / math 1.6017 / python 2.2881 / english 1.7363 / classical 2.7335`. Decoupled continuous homeostatic self-calibration (continuous `g in [0,1]` gating, resting-equilibrium retention, zero-perturbation excision of redundant blocks) and device-activation profiles were then implemented for `v6` but are not committed yet.
- **`v7` modular rewrite and stage-1 distillation (`2026-12-10 – 2026-12-11`, in progress, not yet committed):** cognition was split into the `taiji/v7` package: an expression plane with causal depthwise convolution plus gated-DeltaNet recurrence, Matryoshka elastic projections with prefix-energy conservation, homeostatic gate banks, a Newey–West growth controller, twelve runtime ports, and ephemeral device-activation profiles over one weight set. An expression-backend benchmark selected `gated_deltanet` (`v7_seed_224`, `6.08M` parameters, `val_v9=3.2646 bpb` on the 600-step upper-bound corpus, `305 ms/step` with no NaNs). Stage-1 annealed `v6 → v7` distillation ran to `step=15,200` with two equal-standing prunes (`6,076,199 → 5,938,035` parameters), and a pure-`v7` continuation reached `step=12,800` before the process exited without a persisted log (resume point `latest_v7.pt`). `val_v9=2.1066 bpb` at `opt_step=11,800` is an intermediate reading, not a capability verdict.
- **Bounded historical baselines (`N31–N37`) and `v4 / N38–N39` runtime lineage:** earlier bounded scopes (`N31–N37`), the [N36 takeover package](plans/reference/CLOSEOUT-N36_20261126.md) (`5/5`), [N37 operational state machine](plans/reference/CLOSEOUT-N37_20261126.md) (`6/6`), `N38` v4 L4 snapshot (`22,693,675` params, `opt_step=3750`) and `N39` runtime bridge remain preserved for regression traceability ([N39–N42 roadmap](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)).

Open-vocabulary general Chinese dialogue, reliable multi-step arithmetic/logical reasoning, long-context generalization beyond the local training sequence length, real multimodal/physical control and complete autonomous development remain **unconfirmed**; small-capacity checkpoints still exhibit greedy repetition on reasoning/memory prompts and require scaled cloud training, multi-round growth and Stage-2/3 closed-loop training. Historical scope boundaries are recorded in [CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md); the `v6 → v7` checkpoint state, the quality baseline of 2026-12-10, and the open risks are consolidated in [CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md).

## Read more

- [Project Site](https://taij-seed-liulang.traesite.cn/): interactive overview of Taiji (态极) & Seed architecture and live source map.
- [Project map](docs/README.md): find documentation by purpose.
- [Core requirements](plans/active/TAIJI_CORE_REQUIREMENTS.md): the long-term goals and design principles.
- [Architecture design](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md): cognitive components and their contracts.
- [Active plans](plans/active/PLAN_INDEX.md) and [research reports](reports/README.md): ongoing work and supporting evidence.
- [Consolidation 2026-12-11](plans/reference/CONSOLIDATION_20261211.md): `v6` closeout, `v7` opening and the 2026-12-10 quality baseline.
- [Folder structure](docs/FOLDER_STRUCTURE_RULES.md) and [repository hygiene](docs/REPO_HYGIENE_RULES.md): where contributions and artifacts belong.

## License

[Apache License 2.0](LICENSE).
