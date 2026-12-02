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

The active research path is the **`taiji-native-byte-group-v4` native byte-group backbone**, implemented in [native_cognitive_backbone.py](taiji/native_cognitive_backbone.py):

- **Byte encoding and generation:** raw UTF-8 input (259 base symbols), three causal convolution layers and four-byte patches; the decoder combines prior-patch context with current-byte features to predict 257 output classes, with UTF-8 validity constraints during generation.
- **Hierarchical persistent state:** two stages and six neural groups with distinct timescale bands by default, input-conditioned gates and low-rank recurrence; [RoPE working-buffer attention](taiji/native_working_attention.py) and SwiGLU residual transforms connect the stages rather than a standard Transformer layer stack.
- **Fast memory and verbatim copy:** per-patch Delta error-correcting memory updates with a norm bound, per-byte memory reads and the U2 §7 generate/copy head; the general FP1/KKT solver remains in [u2_operators.py](taiji/u2_operators.py), separate from the v4 per-tick hot path.
- **Inherited growth:** SVD credit directions, neutral unit birth, a five-stage lifecycle and [shadow growth verification](taiji/native_growth_controller.py); birth neutrality, post-adaptation retention and net growth benefit are evaluated separately, and engineering triggers are not evidence of learned autonomous growth.

[TaijiNativeRuntime](taiji/native_runtime.py) hosts the backbone and persistent state alongside a conditional value head, a nine-state external-action ledger and five-plane outcome governance; real-feedback learning and joint decision-making remain work in progress. The earlier `TSK-v8` remains a compatibility path and is still the default behind `Seed()`; the [code wiki](TAIJI_CODE_WIKI.md) primarily documents that historical path, not the complete current v4 specification.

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

### Load the current v4 backbone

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

As of **2026-12-02**, **`N38` cloud pretraining and `N39` runtime engineering proceed in parallel**; the current work item is `N39.1.01`, followed by the `N39 → N40 → N41 → N42` sequence in [MAINLINE §0.3′](plans/MAINLINE.md) and the [N39–N42 roadmap](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md).

- **Bounded mainline closed out (`N31–N37`):** the scope remains `bounded_closed_vocab_and_multimodule_v1`, covering 100-session multi-module durability, closed-vocabulary Chinese coreference, synthetic physical causal transfer, credibility learning and uncertainty calibration; `N35.1.91` is a bounded partial confirmation with 8/9 gates passing across 3/3 seeds, not confirmation of the complete cognitive architecture.
- **Bounded delivery and operations (`N36 / N37`):** the [takeover package](plans/reference/CLOSEOUT-N36_20261126.md) passed `D1..D5` 5/5 and the [operational state machine](plans/reference/CLOSEOUT-N37_20261126.md) passed `O1..O6` 6/6; evidence from these historical scopes does not automatically qualify v4 capabilities.
- **`N38` native v4 pretraining:** the locally restored L4 checkpoint snapshot is at `opt_step=3750` with `22,693,675` parameters and two SVD unit-growth events; retention-set `val_bpb=1.6708` and separate clean-validation `bpb=1.7866` are recorded in the [baseline](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md#0-衔接基线n38-当前资产与约束), not live cloud progress or general-chat scores. The [training entrypoint](scripts/training/n38_2_02_pretrain_native_zh.py) supports continuous state, truncated backpropagation, AdamW, mixed precision, prefetching and CUDA Graphs; the Transformer remains an external comparison only.
- **`N39` algorithm/runtime integration:** training-checkpoint loading, identity/logical-time persistence, hot-swap and the `Seed.open_native_runtime()` hosting entrypoint are implemented with [bridge regression tests](tests/test_n39_1_01_native_runtime_bridge_20261202.py); real-feedback online learning, fast/slow consolidation, joint value training/calibration and non-text observations remain upcoming work, not a completed-stage claim.
- **Corpus preparation:** the [budget measurement](plans/reference/CORPUS-BUDGET_20261202.md) records 3.61 million curated records and 14.48 GB of text UTF-8 bytes, approximately 76.6% of which are tool transcripts that must be accounted for separately from natural-text pretraining data; Ultra-FineWeb download/filter tools and a [single-shard trial import](reports/ultrafineweb_import_20261202.json) retaining 91,336 records are available, without implying that this new data has already trained the current checkpoint.
- **Planned stages:** `N40` continuous activity and wake/sleep consolidation, `N41` fast/slow reflex pathways, and `N42` joint confirmation after a new-backbone hot-swap remain staged research work rather than released capabilities.

Open-vocabulary general Chinese dialogue, real multimodal/physical control, 24-hour field operation and complete autonomous development remain **unconfirmed**; this mainline continuation maintains **0 `check` / 0 `final` reads**, and engineering interfaces, local tests and pretraining metrics do not replace capability acceptance. Historical scope boundaries are recorded in [CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md).

## Read more

- [Project Site](https://taij-seed-liulang.traesite.cn/): interactive overview of Taiji (态极) & Seed architecture and live source map.
- [Project map](docs/README.md): find documentation by purpose.
- [Core requirements](plans/active/TAIJI_CORE_REQUIREMENTS.md): the long-term goals and design principles.
- [Architecture design](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md): cognitive components and their contracts.
- [Active plans](plans/active/PLAN_INDEX.md) and [research reports](reports/README.md): ongoing work and supporting evidence.
- [Folder structure](docs/FOLDER_STRUCTURE_RULES.md) and [repository hygiene](docs/REPO_HYGIENE_RULES.md): where contributions and artifacts belong.

## License

[Apache License 2.0](LICENSE).
