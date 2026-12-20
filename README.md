# Seed — Runtime for the Taiji (态极) Self-Growing Byte-Level Architecture

[简体中文](README.zh-CN.md) · [Project Site](https://taij-seed-liulang.traesite.cn/) · [V8 Design Spec](plans/reference/DESIGN-TAIJI-V8_20261212.md) · [Project Map](docs/README.md) · [Contributing](CONTRIBUTING.md)

**Taiji (态极)** is the native cognitive model being developed in this project: a from-scratch, tokenizer-free **byte-level neural architecture** combining a multi-timescale continuous-time event graph with Chunkwise-WY GatedDeltaNet recurrence and **online dynamic structural growth**. **Seed** provides the runtime, training protocols, causal evaluation suites, and interfaces around it.

Rather than training a fixed static model from scratch for every new scale, Taiji explores how a **single persistent individual** can expand heterogeneous capacity online during continuous training — bus width, event-group units, working-memory window, and serial depth — while keeping prior memory intact and verifying that newly grown organs become causally load-bearing.

![Taiji V8 260k Causal Ablation](design/v8_260k_causal_ablation.svg)

## 260k Milestone: Causal Verification of Online Growth

Starting from an analytic corpus-derived seed (**1.21M** params, zero backward passes), a single continuous lineage (`taiji/v8`) grew online through local CPU training (**3.66M** @ step `231,845`) and Colab L4 continuation to **4.84M** (`4,836,336` params @ step `260,160`, checkpoint `best_v8.pt`), with **3 verified online growth events** (`bus_dim: 160→192`, `group_units: 176→182`, `work_buffer_cap: 64→96`), **0 growth strikes / 0 locked axes**, and **182/182 units unsaturated** (`mean tanh' = 0.802–0.882`).

### Causal Ablations on `best_v8.pt` (`4.84M @ 260,160`)

| Ablation Target | What Changed | `val_v10` ΔBPB | `val_v9_clean` ΔBPB | Functional Effect |
| --- | --- | ---: | ---: | --- |
| `bus_head[5] → 0` | Zero newly grown bus head (`160→192`) | **+0.2642** | **+0.2195** | Confirms grown bus width is heavily load-bearing |
| `window_tail (64→96) → 0` | Truncate newly grown working-memory tail | +0.0052 | +0.0044 | **`gap_147` exact-copy gain drops `+0.6866 → +0.1952` (`-71.6%`)** |
| `expr_layer[3] → 0` | Zero 4th GatedDeltaNet expression layer | **+0.4567** | **+0.3128** | Confirms top expression layer carries major language load |
| `serial_stage[3] → 0 / 1` | Perturb learned gate (`0.3438`) | +0.0364 / +0.1051 | +0.0250 / +0.1018 | Both directions hurt loss → strict interior optimum |

### Benchmark Readings (`best_v8.pt`, `4.84M @ 260,160`)

- **Validation BPB**: `val_v10 = 1.8244` (monotonically improving across context lengths `seq 128→1024: 1.9841 → 1.8083 → 1.7528 → 1.7482`), `val_v9_clean = 1.8043`, `val_v9_old = 1.7171`, `val_v7 = 2.1769`.
- **In-Context Exact Copy Gain (BPB)**: `gap_75 = +0.6913`, `gap_147 = +0.6866`, `gap_219 = +0.1880`, `gap_363 = +0.1379`, `gap_507 = +0.0927`.
- **Subsystems**: Evidence retrieval `cross_topic_margin = 0.7802` (`discrimination_margin = 0.2137`); world-model prediction on `val_v9_clean` `mean32_cos_z = 0.9206` (`mse = 0.02667`).

### What Didn't Work (Recent Negative Finding)

A 6,056-step isolated polish (`Route A`, step `266,215`) confirmed that mixing ~10% clean code cuts `python_code` BPB by **`-0.4540`** (`2.1550 → 1.7010`), but repeating synthetic template arithmetic caused severe template overfitting (`math_logic` BPB degraded `1.4821 → 2.0205`) and `val_v10` forgetting (`1.8244 → 1.8804`). `260k` therefore remains the mainline checkpoint, and synthetic template data was purged before the ongoing 2B-token `v11` run.

## Design Philosophy & Explicit Non-Goals

- **Continuous self-evolution over fixed-target races**: Most model-growth work (e.g., Gstack) optimizes for FLOPs savings when training toward a fixed target size. Taiji intentionally **does not** optimize for static-from-scratch pretraining speed; the core research question is whether a single persistent model can keep growing past its previous scale ceiling without restarting or discarding learned state.
- **Current scope limits**: At `4.84M` bytes, `best_v8.pt` is a research checkpoint for studying online structural growth and byte-level dynamics — **not** a general-purpose chat model. Open-vocabulary Chinese dialogue, reliable multi-step reasoning, generalization beyond `1024`-byte windows, and multi-order scaling (`10M–30M+`) remain active work in progress.

## Quick Start (1-Minute Verification)

Requires **Python 3.12+** and **PyTorch**.

```bash
git clone https://github.com/liulang5945-netizen/Seed.git
cd Seed
python -m pip install -e ".[dev]"
python -m pytest tests/seed/test_project_identity.py -q
```

### 1. Download & Evaluate the `260k` (`4.84M`) Release Checkpoint

Download `best_v8.pt` (`56.77 MB`) from the [`v8-260k-4.84m` GitHub Release](https://github.com/liulang5945-netizen/Seed/releases/tag/v8-260k-4.84m) and run the built-in capability suite directly on CPU (no private training corpus required — built-in copy, 6-domain probes, evidence retrieval, and byte-level generation run out of the box):

```bash
mkdir -p data/v8_stage1_l4_v10
curl -L -o data/v8_stage1_l4_v10/best_v8.pt \
  https://github.com/liulang5945-netizen/Seed/releases/download/v8-260k-4.84m/best_v8.pt

python -m scripts.training.eval_v8_capability_suite \
  --ckpt data/v8_stage1_l4_v10/best_v8.pt \
  --seed 42
```

### 2. Load `TaijiEventGraphV8` in Python

```python
import torch
from taiji.v8 import TaijiEventGraphV8

ck = torch.load("data/v8_stage1_l4_v10/best_v8.pt", map_location="cpu", weights_only=False)
model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu").eval()
print(model.topology_summary())
```

### 3. Train V8 Stage-1 From Zero (Online Growth Enabled)

```bash
python -m scripts.training.train_v8_stage1 \
  --r2-protocol \
  --enable-equal-prune \
  --train-bin path/to/train.bin \
  --val-bin path/to/val.bin \
  --out-dir data/v8_stage1_run
```

## Architecture at a Glance (`taiji/v8/`)

The active research core lives cleanly in [`taiji/v8/`](taiji/v8/):

- **Multi-timescale Event Graph ([`event_core.py`](taiji/v8/event_core.py))**: 4 heterogeneous continuous-time event groups (`taus = [0.1, 1.0, 10.0, 100.0]`) coupled with a `CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet` expression plane over raw UTF-8 bytes.
- **Zero-Perturbation Online Growth ([`growth_controller.py`](taiji/v8/growth_controller.py))**: Expands bus heads (`d_model`), event-group units (via P-side credit antisymmetric split with anti-crowding whitening and twin graduation/merge lifecycle), working-memory window, and serial stages seamlessly mid-training with optimizer-state transfer.
- **Analytic Corpus Seed ([`analytic_seed.py`](taiji/v8/analytic_seed.py))**: Derives an unsaturated initial topology directly from multi-lag corpus spectra before step 0 (`val = 4.30 bpb` vs random `8.07 bpb`).
- **Homeostasis & Action Clock ([`homeostasis.py`](taiji/v8/homeostasis.py))**: Unifies growth, pruning, and evaluation cadence under cumulative optimization action ($\Lambda = \sum \eta_{\text{eff}}$) with zero-overhead `dL/dg_k` gating.

For full derivations, red-team proofs, and V0–V8 history, see [DESIGN-TAIJI-V8](plans/reference/DESIGN-TAIJI-V8_20261212.md) and the [per-generation archive](plans/reference/designs/README.md).

## Repository Map

| Path | Role |
| --- | --- |
| [`taiji/v8/`](taiji/v8/) | **Active core**: self-contained V8 model, event core, growth controller, homeostasis, analytic seed |
| [`scripts/training/`](scripts/training/) | V8 Stage-1 trainer, capability & ablation evaluators, corpus builders |
| [`tests/`](tests/) | Unit, parity, identity, and throughput test suites |
| [`seed/`](seed/), [`seed_platform/`](seed_platform/), [`api/`](api/) | Runtime API, persistence, lineage, and backend services |
| [`taiji-harness/`](taiji-harness/) | TypeScript web & desktop client workspace |
| [`plans/`](plans/), [`reports/`](reports/), [`docs/`](docs/) | Architecture specs, consolidation ledgers, and engineering rules |
| [`taiji/v7/`](taiji/v7/), [`neuroplex/`](neuroplex/) | Frozen predecessor control arm (`v7`) and legacy comparison code |

## Read More

- [Project Site](https://taij-seed-liulang.traesite.cn/): interactive overview and live source map.
- [V8 Architecture & R2 Spec](plans/reference/DESIGN-TAIJI-V8_20261212.md): mathematical specs, proofs, and protocol details.
- [Per-Generation Design Archive (V0–V8)](plans/reference/designs/README.md): evolution from V0 to V8.
- [Consolidation Ledger](plans/reference/CONSOLIDATION_20261211.md): `v6 → v7 → v8` baselines and open risks.
- [Core Requirements](plans/active/TAIJI_CORE_REQUIREMENTS.md) · [Native Architecture V1](plans/active/TAIJI_NATIVE_ARCHITECTURE_V1.md) · [Code Wiki](TAIJI_CODE_WIKI.md) · [Project Map](docs/README.md).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (source-available; excludes Anthropic / Claude).
