"""Taiji V8: endogenous dynamic growth from a clean cut (DESIGN-TAIJI-V8_20261212 v1.6).

V8 is a self-contained package: the engines below are EXTRACTED copies of the
lineage's proven machinery (owner ruling, 2026-12-13), not imports from the
frozen `taiji.v7` - V7 is sealed as the pure end-to-end control arm and lends
neither code paths nor checkpoints to V8.

Extracted engines (semantics unchanged from their proven versions):
- ``elastic``: Matryoshka linear, d_ref-anchored scale_floor_norm, serial
  residual blocks - the additive-bus engineering base (V6/V7 lineage).
- ``expr_plane``: CausalDepthwiseConv1d + Chunkwise-WY GatedDeltaNet
  expression plane - the verified V7 macro expression engine.
- ``homeostasis``: the zero-overhead dL/dg homeostatic gate bank.
- ``cognitive_ports``: the V5 five-operator event-graph subject ports
  (op_flow / op_evidence_edit / op_event_jump / op_work_step / op_option_step)
  over the shared root-level ``taiji.event_graph_v5`` engine.
- ``config``: the graph configuration schema (V8's own policy fields are
  adapted on it as the core build lands).

Built new for V8 (landing in this package, not inherited):
- ``event_core``: the 3D-vectorized core WITHOUT the V7 micro-patch chain -
  the only micro birth is the Theorem-1 P-side credit antisymmetric split
  (exact R clone, p_+- = 1/2 p* +- alpha d_p, W_out halved), twin-pair-scoped
  merge (M34), moment inheritance, and the twin registry.
- ``growth_controller``: state-dependent pressure + OLS plateau + even/odd
  coherence (V5 semantics), zero-perturbation macro axes (V6/V7 mechanics),
  cross-axis unlock, PERSISTED soft-backoff cooldown, the wide-in full-pool
  competition with the three-state merge_dval settlement and its guards.
- ``model``: the capsule wrapper with full state persistence (INV-2) - the
  twin registry rides the capsule's unit-ids channel, and the equal-standing
  prune routes undifferentiated twins through merge-into-sibling.
"""

from taiji.v8.config import (
    V7_OPTION_KINDS,
    V7EvidenceContribution,
    V7GraphConfig,
    V7SubjectState,
)
from taiji.v8.elastic import (
    MatryoshkaLinear,
    PrefixEnergyTracker,
    V7SerialResidualBlock,
    rand_tensor,
    scale_floor_norm_v7,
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

__all__ = [
    "MatryoshkaLinear",
    "PrefixEnergyTracker",
    "TaijiEventGraphV8",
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
    "rand_tensor",
    "scale_floor_norm_v7",
]
