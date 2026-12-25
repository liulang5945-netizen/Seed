"""Taiji V8: endogenous dynamic growth from a clean cut (DESIGN-TAIJI-V8_20261212 v1.10).

V8 is a self-contained package: the engines below are EXTRACTED copies of the
lineage's proven machinery (owner ruling, 2026-12-13), not imports from the
frozen `taiji.v7` - V7 is sealed as the pure end-to-end control arm and lends
neither code paths nor checkpoints to V8.

Extracted & enhanced engines:
- ``elastic``: Matryoshka linear, d_ref-anchored fast-rsqrt scale_floor_norm,
  serial residual blocks - the additive-bus engineering base (V6/V7 lineage).
- ``expr_plane``: CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet
  expression plane with chunked 3D bmm, cached masks & zero-state fast paths.
- ``homeostasis``: zero-overhead dL/dg homeostatic gate bank with selective
  leaf tracking, action-clock settle, continuous 0~1 ``homing`` secant/bisect
  calibration, proportional soft rebound & backward-compatible serialization.
- ``cognitive_ports``: the V5 five-operator event-graph subject ports
  (op_flow / op_evidence_edit / op_event_jump / op_work_step / op_option_step)
  over the shared root-level ``taiji.event_graph_v5`` engine.
- ``config``: graph configuration schema and device activation profiles.

Built new for V8 (landing in this package, not inherited):
- ``analytic_seed``: Stage-A corpus-direct spectral topology synthesis and
  forward-only closed-form data initialization for compact, unsaturated,
  orthogonal starting models.
- ``event_core``: fused-GEMM & 3D-bmm core WITHOUT the V7 micro-patch chain -
  the only micro birth is the Theorem-1 P-side credit antisymmetric split
  (exact R clone, p_+- = 1/2 p* +- alpha d_p, W_out halved), twin-pair-scoped
  merge (M34), moment inheritance, active-slice margin-hinge P decorrelation
  loss (``compute_event_core_p_decorr_loss``), and the id-keyed twin registry.
- ``growth_controller``: state-dependent pressure + Newey-West plateau (open
  R2 thresholds, macro yield on merge/merge_undiff, balanced 6-axis tiering
  across expr/serial/bus/window/evidence_head/cog_dim with excision tier
  demotion, active-calibration skipping, calibration-guarded
  ``pending_growth_eval``, and ``locked_axes`` visibility) + even/odd coherence
  + float64 SVD with generalized Rayleigh anti-crowding d_p, persisted soft-
  backoff cooldown, twin lifecycle (`merge_dval` / `keep` / `defer` ->
  `graduate_neutral`), R2 Optimization Action (Lambda) clock, 1st-order dead-
  unit pruning & capacity-ceiling gate.
- ``model``: capsule wrapper with full state persistence (INV-2), twin-aware
  equal-standing prune routing, window-tail EMA thaw (`step_window_tail_thaw_`),
  and per-event aligned cross-event prediction (`forward_cross_event_window`)
  with bus/cognitive cosine + `world_up` wake-up anchor.
"""

from taiji.v8.agent_loop import (
    AutonomousStepOutcome,
    V8LivingController,
    V8LivingControllerConfig,
)
from taiji.v8.analytic_seed import (
    V8AnalyticSeedConfig,
    V8CorpusTopologySpec,
    analyze_v8_corpus_spectrum,
    build_v8_analytic_seed_,
    build_v8_corpus_seed_model,
    create_v8_analytic_seeded_model,
    derive_v8_corpus_topology,
    measure_v8_seed_health,
)
from taiji.v8.config import (
    V7_OPTION_KINDS,
    V7EvidenceContribution,
    V7GraphConfig,
    V7SubjectState,
)
from taiji.v8.consolidation import (
    V8ConsolidationConfig,
    V8ConsolidationReport,
    V8ShadowConsolidator,
    V8UnlearningReport,
)
from taiji.v8.elastic import (
    MatryoshkaLinear,
    PrefixEnergyTracker,
    V7SerialResidualBlock,
    rand_tensor,
    scale_floor_norm_v7,
)
from taiji.v8.experience import (
    ALLOWED_DIRECT_EXPERIENCE_SOURCES,
    FORBIDDEN_UNVERIFIED_SOURCES,
    ExperienceLedger,
    ExperienceRecord,
    KnowledgeRecallResult,
)
from taiji.v8.expr_plane import V7ExprBlock
from taiji.v8.expr_plane import V7ExpressionPlane as V7ExprPlane
from taiji.v8.growth_controller import (
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
)
from taiji.v8.model import TaijiEventGraphV8
from taiji.v8.runtime import V8SubjectSession

__all__ = [
    "ALLOWED_DIRECT_EXPERIENCE_SOURCES",
    "FORBIDDEN_UNVERIFIED_SOURCES",
    "AutonomousStepOutcome",
    "ExperienceLedger",
    "ExperienceRecord",
    "KnowledgeRecallResult",
    "MatryoshkaLinear",
    "PrefixEnergyTracker",
    "TaijiEventGraphV8",
    "V8AnalyticSeedConfig",
    "V8ConsolidationConfig",
    "V8ConsolidationReport",
    "V8CorpusTopologySpec",
    "V8LivingController",
    "V8LivingControllerConfig",
    "V8ShadowConsolidator",
    "V8SubjectSession",
    "V8UnlearningReport",
    "V7ExprBlock",
    "V7ExprPlane",
    "V7GraphConfig",
    "V7GrowthConfig",
    "V7GrowthController",
    "V7GrowthDecision",
    "V7SerialResidualBlock",
    "V7ParamGroupWarmupManager",
    "V7_OPTION_KINDS",
    "V7EvidenceContribution",
    "V7SubjectState",
    "analyze_v8_corpus_spectrum",
    "build_v8_analytic_seed_",
    "build_v8_corpus_seed_model",
    "create_v8_analytic_seeded_model",
    "derive_v8_corpus_topology",
    "measure_v8_seed_health",
    "rand_tensor",
    "scale_floor_norm_v7",
]
