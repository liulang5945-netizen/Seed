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

The active research path is the **`taiji-native-event-graph-v8` (`TaijiEventGraphV8`, [DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md)) self-contained native event-graph architecture** (cleanly decoupled from frozen `v7` and trained from zero), implemented under [`taiji/v8/`](taiji/v8/) ([model.py](taiji/v8/model.py), [event_core.py](taiji/v8/event_core.py), [growth_controller.py](taiji/v8/growth_controller.py), [homeostasis.py](taiji/v8/homeostasis.py), [analytic_seed.py](taiji/v8/analytic_seed.py)):

- **Self-contained multi-timescale event graph & DeltaNet expression plane:** retains the V5 five-operator continuous-time kernel (22-rule runtime parity), 3D vectorized event groups (`taus = [0.1, 1.0, 10.0, 100.0]`) with bypass `W_w`, `CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet`, `d_ref`-anchored normalization, Matryoshka prefix energy conservation, and zero-overhead `dL/dg_k` homeostatic gates.
- **Theorem-1 P-side credit antisymmetric split, anti-crowding `d_p`, & three-state `merge_dval` lifecycle:** `grow_units_split_p_` splits top-Fisher units along the `float64` SVD orthogonal residual credit direction `M_eff` (`P`/`W_out` halved for exact zero-perturbation birth, `(½m, ¼v)` input moment inheritance, local `3×` twin boost), with generalized Rayleigh anti-crowding whitening (`twin_dp_crowding_beta=2.0`) against crowded group `P` directions, active-slice margin-hinge `P` decorrelation (`compute_event_core_p_decorr_loss`, default `weight=1e-3` / `margin=0.25` under R2), and batch-paired `merge_dval` / `M34` twin-scoped lossless merge (`keep`, `defer` pruning shield, `graduate_neutral`, and macro-axis yield on `merge`/`merge_undiff`).
- **Corpus-direct Stage-A analytic seed & R2 Optimization Action protocol (`--r2-protocol`):** [analytic_seed.py](taiji/v8/analytic_seed.py) (`build_v8_corpus_seed_model`) derives a compact, zero-preset topology directly from null-denoised multi-lag Hellinger and multi-horizon patch Hankel CCA spectra and constructs unsaturated, orthogonal initial weights without backward passes; R2 auto-enables `--corpus-seed`, unifies cadence under Optimization Action $\Lambda = \sum \eta_{\text{eff}}$ (open NW slopes `0.030 / 0.025 / 0.10`), continuous `0~1` `homing` secant/bisect + proportional soft-rebound homeostasis (`min_gate_tol=0.03`), adaptive-floor 1st-order dead-unit backoff pruning (`select_dead_indices`, `prune_min_batch=4`), `capacity_ceiling_gate`, and lossless CPU/GPU throughput optimizations.
- **Frozen control arm, generation archive, & predecessor paths:** `taiji/v7` (`step=58,081`, `best_v7.pt val=1.3299 / 1.9187 bpb`) is frozen as the parallel control arm; earlier [event_graph_v6.py](taiji/event_graph_v6.py), [event_graph_v5.py](taiji/event_graph_v5.py), `v4`, and `TSK-v8` remain predecessor/compatibility paths (see [per-generation design archive V0–V8](plans/reference/designs/README.md) and [code wiki](TAIJI_CODE_WIKI.md)).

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

### Train or load the current v8 event graph (and legacy v6 compatibility)

Prepared local/cloud checkpoints and binary datasets are stored outside Git under `data/`. Using Python 3.12+ and PyTorch:

```bash
# V8 Stage-1 R2 unified protocol from zero (corpus-direct compact seed + Lambda action clock + 1st-order dead-unit backoff prune + capacity ceiling gate)
python -m scripts.training.train_v8_stage1 --r2-protocol --enable-equal-prune --train-bin data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin --val-bin data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin --out-dir data/v8_stage1_r2
```

```python
import torch
from taiji.v8 import TaijiEventGraphV8

ck = torch.load("data/v8_stage1_r1/best_v8.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")
```

```powershell
# Compatibility path: predecessor v6 Stage-1 local continuation and capability eval
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/training/run_local_v6_stage1.ps1 -Mode continue -ContinueLrSchedule -Steps 14800 -MaxHours 3 -GrowMaxParams 20000000
```

These are stateful byte-level event-graph research interfaces, not qualified general-purpose chat models.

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

As of **2026-12-18**, research has finalized the `v5 → v6 → v7` Stage-1 comparison baseline, closed V8 R1, established the [V0–V8 per-generation design archive](plans/reference/designs/README.md), and completed V8 R2's first Colab L4 GPU scaling milestone at `v1.10 / R49` ([DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md), [CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md) §9):

- **`v5 → v6 → v7` control baseline frozen (`2026-12-04 – 2026-12-13`):** `v6_seed_small` demonstrated zero-perturbation `bus_dim 192→224` expansion (`val_v9_16x8x512=1.8633 bpb`); `taiji/v7` completed R1–R3 through `step=58,081` (`best_v7.pt` at `step=57,881`, `val=1.3299 / 1.9187 bpb`, `9.20M` params, 4 surviving macro growths, `0/201=0.0%` zero-init micro retention) and is frozen as the Stage-B control arm.
- **`v8` self-contained R1 closure & lossless throughput pass (`2026-12-13 – 2026-12-14`):** four-arm A0 benchmarking directly separated `v7_split_R` (`SNR_a=-0.095, cos=0.9978`) from `v8_split_P_lr` (`SNR_a=+0.452, cos=0.9914`); the from-zero V8 R1 curve (`data/v8_stage1_r1/`) closed cleanly at `step=58,081` (`val=1.3377 / 1.9298 bpb`, `best=1.3374 @57.2k`, `6.72M` params = `−27%` vs V7 R3, 6 growths + 7 prunes, full 5-channel twin lifecycle). A lossless throughput optimization pass measured **`+41.0% (1.41×)`** on `R2_1.2M` (`10,664.8→15,040.8 bps`) and **`+43.0% (1.43×)`** on `R1_6.4M` (`3,044.0→4,351.6 bps`) on local 4-thread CPU (`test_v8_throughput_parity_20261213.py`; CUDA fused/TF32/`compile` paths code-verified and unit-tested).
- **Compact Stage-A corpus seed, local R2–R4 closure, & Colab L4 `v10` scaling milestone (`2026-12-13 – 2026-12-18`):** [analytic_seed.py](taiji/v8/analytic_seed.py) derives a `1,210,426` (`1.21M`) compact topology (`v9` Chinese bytes, step-0 `val=2.9820 / 4.3022 bpb` vs random `5.5940 / 8.0704`). Combining R2–R48 upgrades (`0~1` `homing` calibration, `P`-decorr / anti-crowding `d_p`, balanced 6-axis macro scheduling, `-14.0` window-bias tail thaw, per-event `world_up` alignment, R48 excision-loop guard) and R49 Colab L4 handover hardening (`2a0b84127`, `79` passing tests across `10` V8 suites): local Round 4 on zero-leakage `v9_clean` closed at `3.66M @231,845` (`val_v9_clean=1.7935 bpb`, `val_v9_old=1.7198`, `val_v7=2.2099`), and Colab L4 continuation (`B=64, L=1024, bf16+tf32`) on audited deduplicated `v10` reached **`4.84M @260,160`** (`data/v8_stage1_l4_v10/best_v8.pt`, current mainline base) with 3 natural growths (`bus_dim 160→192`, `units 176→182` all graduated, `window 64→96`, `0` strikes / `0` locks). Independent evaluation confirms `val_v10` dropped from zero-shot `2.1286` to **`1.8244 bpb`** (monotonically improving across `seq 128→1024: 1.9841→1.7482`), `val_v7=2.1769`, `val_v9_old=1.7171`, `val_v9_clean=1.8043`, `copy gap_147` nearly doubled to **`+0.6866`** with `gap_363/507` positive (`+0.1379/+0.0927`), `evidence cross_topic=0.7802`, `world_pred v9 mse` halved to `0.0267`, and causal ablations verify load-bearing `bus_head[5]` (`+0.1831 CE`), `window_tail(64→96)` (ablating drops `gap_147` by `-0.4914 bpb`), and interior optimum `serial_stage[3]@0.3438` (`+0.0252@0 / +0.0728@1 CE`), with all 182 units unsaturated (`tanh'=0.802–0.882`). A 6k-step `route_a` A/B polish (`@266,215`) showed ~10% clean code cuts `python_code` BPB by `-0.4540` to `1.7010`, but repeating template arithmetic on an older `v9_clean` base caused `val_v10` forgetting (`1.8804`) and `math_logic` template overfitting (`2.0205`), so `260k` remains the mainline base; per R47, Stage-B primary verification is longitudinal self-surpassing + causal load-bearing + full-organ co-growth.
- **Bounded historical baselines (`N31–N37`) and `v4 / N38–N39` runtime lineage:** earlier bounded scopes (`N31–N37`), the [N36 takeover package](plans/reference/CLOSEOUT-N36_20261126.md) (`5/5`), [N37 operational state machine](plans/reference/CLOSEOUT-N37_20261126.md) (`6/6`), `N38` v4 L4 snapshot (`22,693,675` params, `opt_step=3750`) and `N39` runtime bridge remain preserved for regression traceability ([N39–N42 roadmap](plans/reference/PLAN-N39-N42_NATIVE_CLOSED_LOOP_LIVING_REFLEX_20261202.md)).

Open-vocabulary general Chinese dialogue, reliable multi-step arithmetic/logical reasoning, long-context generalization beyond `1024`-byte training windows, real multimodal/physical control, larger-scale (`10M–20M+` / `bus_dim 224+`) `v8` Stage-B continuation (equal-parameter preallocated controls remain optional efficiency reference per R47), and complete autonomous development remain **unconfirmed**; larger-scale Stage-B runs (mixing clean real code directly into `v10` or offline byte-level soft-label distillation) and Stage-2/3 closed-loop training are still required. Historical scope boundaries and full consolidation ledgers are recorded in [DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md), [per-generation archive V0–V8](plans/reference/designs/README.md), [CONSOLIDATION_20261126](plans/reference/CONSOLIDATION_20261126.md) and [CONSOLIDATION_20261211](plans/reference/CONSOLIDATION_20261211.md).

## Read more

- [Project Site](https://taij-seed-liulang.traesite.cn/): interactive overview of Taiji (态极) & Seed architecture and live source map.
- [Project map](docs/README.md): find documentation by purpose.
- [Core requirements](plans/active/TAIJI_CORE_REQUIREMENTS.md): the long-term goals and design principles.
- [Architecture design](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md): cognitive components and their contracts.
- [Per-generation design archive (V0–V8)](plans/reference/designs/README.md): version-by-version architecture specs and sync maintenance rules.
- [V8 architecture & R2 design (v1.10)](plans/reference/DESIGN-TAIJI-V8_20261212.md): `taiji/v8/` specifications, red-team proofs and R2 protocol.
- [Active plans](plans/active/PLAN_INDEX.md) and [research reports](reports/README.md): ongoing work and supporting evidence.
- [Consolidation 2026-12-11](plans/reference/CONSOLIDATION_20261211.md): `v6 → v7 → v8` ledger, quality baselines and open risks.
- [Folder structure](docs/FOLDER_STRUCTURE_RULES.md) and [repository hygiene](docs/REPO_HYGIENE_RULES.md): where contributions and artifacts belong.

## License

[Apache License 2.0](LICENSE).
