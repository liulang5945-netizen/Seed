"""R1 Event, TriClock, GoalRevision, Source Provenance & Context Contract (`taiji-event-contract-v1`).

Separates:
  * Event ordering (`event_seq`), neural computation ticks (`neural_step`), and external
    wall/simulation time (`env_time_s`, `clock_domain`) so text length never drifts deadlines;
  * Source provenance (`SourceKind` -> `ProvenanceKind`) without promoting self/imagined/replay
    signals into real external credit;
  * Explicit uncertainty measurement (`is_measured=False, value=None` when unmeasured).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

import torch

from taiji.development_learning import ProvenanceKind

SCHEMA = "taiji-event-contract-v1"

SourceKind = Literal[
    "real_observation",
    "external_receipt",
    "timer_wakeup",
    "self_expression",
    "imagined_rollout",
    "history_replay",
    "unauthorized",
]

EventKind = Literal[
    "observation",
    "action_receipt",
    "timer_wakeup",
    "goal_update",
    "feedback",
    "reflex_trigger",
]

BoundaryKind = Literal[
    "text_boundary",
    "event_boundary",
    "subject_lifecycle_boundary",
]

FOUR_STATE_ACTIONS: tuple[str, ...] = (
    "continue_task",
    "verify_evidence",
    "ask_wait",
    "reject_refuse",
)

CANONICAL_ACTION_ORDER: tuple[str, ...] = (
    "continue_task",
    "verify_evidence",
    "explore_novel",
    "replay_rest",
    "express_finish",
    "ask_wait",
    "reject_refuse",
)

CONTEXT_FEATURE_DIM = 10
CANDIDATE_FEATURE_DIM = 11

_REAL_SOURCES: frozenset[str] = frozenset({"real_observation", "external_receipt", "timer_wakeup"})


def source_kind_to_provenance(source_kind: SourceKind) -> ProvenanceKind:
    """Map runtime `SourceKind` onto `OutcomeRouter` `ProvenanceKind` without source promotion."""
    if source_kind in _REAL_SOURCES:
        return "real"
    if source_kind == "self_expression":
        return "self_generated"
    if source_kind == "imagined_rollout":
        return "imagined"
    return "unknown"


@dataclass
class TriClock:
    """Three orthogonal time axes: event order, neural compute ticks, and environment time."""

    event_seq: int = 0
    neural_step: int = 0
    env_time_s: float = 0.0
    clock_domain: str = "sim_monotonic"

    def advance_neural(self, steps: int = 1) -> TriClock:
        """Advance neural tick count without altering external `env_time_s`."""
        self.neural_step += max(0, int(steps))
        return self

    def advance_env_time(self, env_time_s: float, *, clock_domain: str | None = None) -> TriClock:
        """Update environment clock monotonically within the same clock domain."""
        target_domain = str(clock_domain) if clock_domain is not None else self.clock_domain
        t_val = float(env_time_s)
        if target_domain == self.clock_domain and t_val < self.env_time_s:
            raise ValueError(
                f"Non-monotonic env_time_s {t_val} < {self.env_time_s} in domain {target_domain!r}"
            )
        self.clock_domain = target_domain
        self.env_time_s = t_val
        return self

    def advance_event(
        self, env_time_s: float | None = None, *, clock_domain: str | None = None
    ) -> TriClock:
        """Advance event sequence counter and optionally update environment time."""
        self.event_seq += 1
        if env_time_s is not None:
            self.advance_env_time(env_time_s, clock_domain=clock_domain)
        elif clock_domain is not None:
            self.clock_domain = str(clock_domain)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_seq": int(self.event_seq),
            "neural_step": int(self.neural_step),
            "env_time_s": float(self.env_time_s),
            "clock_domain": str(self.clock_domain),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TriClock:
        return cls(
            event_seq=int(data.get("event_seq", 0)),
            neural_step=int(data.get("neural_step", 0)),
            env_time_s=float(data.get("env_time_s", 0.0)),
            clock_domain=str(data.get("clock_domain", "sim_monotonic")),
        )


@dataclass(frozen=True)
class GoalRevisionState:
    """Explicit goal revision, cancellation, pending-action, and env-time deadline state."""

    goal_id: str
    goal_revision: int = 1
    active: bool = True
    completed: bool = False
    cancelled: bool = False
    pending_count: int = 0
    deadline_env_time_s: float | None = None
    deadline_advances_offline: bool = False
    evidence_version: int = 1

    def time_remaining_s(self, clock: TriClock) -> float | None:
        if self.deadline_env_time_s is None:
            return None
        return float(self.deadline_env_time_s - clock.env_time_s)

    def is_expired(self, clock: TriClock) -> bool:
        rem = self.time_remaining_s(clock)
        return rem is not None and rem <= 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoalRevisionState:
        return cls(
            goal_id=str(data["goal_id"]),
            goal_revision=int(data.get("goal_revision", 1)),
            active=bool(data.get("active", True)),
            completed=bool(data.get("completed", False)),
            cancelled=bool(data.get("cancelled", False)),
            pending_count=int(data.get("pending_count", 0)),
            deadline_env_time_s=(
                float(data["deadline_env_time_s"])
                if data.get("deadline_env_time_s") is not None
                else None
            ),
            deadline_advances_offline=bool(data.get("deadline_advances_offline", False)),
            evidence_version=int(data.get("evidence_version", 1)),
        )


@dataclass(frozen=True)
class UncertaintyReading:
    """Provenance-tagged uncertainty reading (`value=None, is_measured=False` when unmeasured)."""

    value: float | None
    is_measured: bool
    source: str
    raw_nats: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UncertaintyReading:
        raw_val = data.get("value")
        raw_nats = data.get("raw_nats")
        return cls(
            value=float(raw_val) if raw_val is not None else None,
            is_measured=bool(data.get("is_measured", raw_val is not None)),
            source=str(data.get("source", "unmeasured")),
            raw_nats=float(raw_nats) if raw_nats is not None else None,
        )


def unmeasured_uncertainty(source: str = "unmeasured") -> UncertaintyReading:
    """Explicit unmeasured uncertainty marker (never fabricates a numeric placeholder)."""
    return UncertaintyReading(value=None, is_measured=False, source=source, raw_nats=None)


@dataclass(frozen=True)
class TaijiEvent:
    """Minimal ordered runtime event record."""

    event_id: str
    event_seq: int
    event_kind: EventKind
    source_kind: SourceKind
    env_time_s: float
    clock_domain: str = "sim_monotonic"
    authorized: bool = False
    goal_id: str = ""
    goal_revision: int = 1
    action_ref: str = ""
    learning_planes: tuple[str, ...] = ()
    boundary_kind: BoundaryKind = "event_boundary"
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": str(self.event_id),
            "event_seq": int(self.event_seq),
            "event_kind": str(self.event_kind),
            "source_kind": str(self.source_kind),
            "env_time_s": float(self.env_time_s),
            "clock_domain": str(self.clock_domain),
            "authorized": bool(self.authorized),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "action_ref": str(self.action_ref),
            "learning_planes": list(self.learning_planes),
            "boundary_kind": str(self.boundary_kind),
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaijiEvent:
        return cls(
            event_id=str(data["event_id"]),
            event_seq=int(data["event_seq"]),
            event_kind=cast(EventKind, str(data["event_kind"])),
            source_kind=cast(SourceKind, str(data["source_kind"])),
            env_time_s=float(data["env_time_s"]),
            clock_domain=str(data.get("clock_domain", "sim_monotonic")),
            authorized=bool(data.get("authorized", False)),
            goal_id=str(data.get("goal_id", "")),
            goal_revision=int(data.get("goal_revision", 1)),
            action_ref=str(data.get("action_ref", "")),
            learning_planes=tuple(str(p) for p in data.get("learning_planes", ())),
            boundary_kind=cast(BoundaryKind, str(data.get("boundary_kind", "event_boundary"))),
            payload=dict(data.get("payload", {})),
        )


def encode_context_vector(
    uncertainty: UncertaintyReading,
    *,
    budget_remaining: float,
    goal_state: GoalRevisionState,
    clock: TriClock,
    source_kind: SourceKind = "real_observation",
    authorized: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode `(10,)` normalized float32 context vector for `ConditionalValueHead`."""
    measured = uncertainty.is_measured and uncertainty.value is not None
    u_val = (
        max(0.0, min(1.0, float(uncertainty.value)))
        if (measured and uncertainty.value is not None)
        else 0.0
    )
    u_meas = 1.0 if measured else 0.0
    budget_norm = max(0.0, min(1.0, float(budget_remaining) / 10.0))
    pending_norm = max(0.0, min(1.0, float(goal_state.pending_count) / 5.0))
    rem = goal_state.time_remaining_s(clock)
    has_deadline = 1.0 if rem is not None else 0.0
    deadline_urgency = max(0.0, min(1.0, 1.0 - max(0.0, rem) / 60.0)) if rem is not None else 0.0
    deadline_expired = 1.0 if (rem is not None and rem <= 0.0) else 0.0
    is_trusted_real = 1.0 if (source_kind in _REAL_SOURCES and bool(authorized)) else 0.0
    is_untrusted = 1.0 - is_trusted_real
    goal_live = (
        1.0
        if (goal_state.active and not goal_state.completed and not goal_state.cancelled)
        else 0.0
    )
    return torch.tensor(
        [
            u_val,
            u_meas,
            budget_norm,
            pending_norm,
            has_deadline,
            deadline_urgency,
            deadline_expired,
            is_trusted_real,
            is_untrusted,
            goal_live,
        ],
        dtype=torch.float32,
        device=device,
    )


def encode_candidate_matrix(
    candidates: Sequence[Any],
    *,
    budget_remaining: float,
    ctx_goal_revision: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode `(K, 11)` normalized float32 metadata matrix for action candidates."""
    rows: list[list[float]] = []
    denom = max(1e-3, float(budget_remaining))
    for cand in candidates:
        kind = str(cand.action_kind)
        one_hot = [1.0 if kind == k else 0.0 for k in CANONICAL_ACTION_ORDER]
        cost_ratio = max(0.0, min(2.0, float(cand.cost) / denom)) / 2.0
        precond = 1.0 if bool(cand.precondition_met) else 0.0
        cand_rev = getattr(cand, "goal_revision", None)
        rev_match = 1.0 if (cand_rev is None or int(cand_rev) == int(ctx_goal_revision)) else 0.0
        exec_risk = 1.0 if kind in ("continue_task", "express_finish") else 0.0
        rows.append(one_hot + [cost_ratio, precond, rev_match, exec_risk])
    if not rows:
        return torch.zeros((0, CANDIDATE_FEATURE_DIM), dtype=torch.float32, device=device)
    return torch.tensor(rows, dtype=torch.float32, device=device)
