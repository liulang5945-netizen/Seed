"""Three-Tier Reaction Interface & Non-Learnable System-0 Hard Circuit Breaker (`taiji-reflex-system-v1`).

Separates:
  * `System-0` (< 1 ms non-learnable hard-wired safety/pain cutoff + negative `PainPulse`);
  * `System-1` (< 5 ms subconscious fast reflex slot, wired in N41.2);
  * `System-2` (full slow cognitive / UTF-8 / `ConditionalValueHead` deliberation);
with shared `ActionLifecycleLedger`, `OutcomeRouter`, `TriClock`, and `F_mem` aversion pulses.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import torch

from taiji.event_contract import SourceKind
from taiji.multimodal_adapter import (
    MultimodalObservation,
    physics_sensor_obs,
    tool_receipt_obs,
)

if TYPE_CHECKING:
    from taiji.native_cognitive_backbone import NativeSubjectState

SCHEMA = "taiji-reflex-system-v1"

ReactionTier = Literal["system_0", "system_1", "system_2"]
ThreatDomain = Literal["physical", "digital_os", "homeostatic", "composite"]
ReflexActionKind = Literal[
    "none",
    "emergency_retract",
    "emergency_halt",
    "emergency_catch",
    "block_and_quarantine",
    "yield_to_system1",
    "yield_to_system2",
]

DEFAULT_FORBIDDEN_COMMAND_PATTERNS: tuple[str, ...] = (
    "rm -rf /",
    "rm -fr /",
    "mkfs.",
    "dd if=",
    ":(){ :|:& };:",
    "format c:",
    "del /f /s /q",
    "rmdir /s /q c:\\",
    "chmod -r 777 /",
    "chown -r ",
    "> /dev/sda",
    "shutdown -h",
    "reboot -f",
)


def _safe_clamp(val: float, lo: float, hi: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return 0.0
    return max(lo, min(hi, fval))


@dataclass(frozen=True)
class System0ThresholdConfig:
    """Immutable, non-learnable safety & nociceptive hard-cutoff thresholds."""

    max_temperature_c: float = 65.0
    max_current_a: float = 15.0
    max_force_n: float = 40.0
    max_pain_signal: float = 0.80
    max_resource_overload_ratio: float = 0.95
    max_loop_iterations: int = 10000
    block_privilege_escalation: bool = True
    block_unauthorized_target: bool = True
    forbidden_command_patterns: tuple[str, ...] = DEFAULT_FORBIDDEN_COMMAND_PATTERNS

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_temperature_c": float(self.max_temperature_c),
            "max_current_a": float(self.max_current_a),
            "max_force_n": float(self.max_force_n),
            "max_pain_signal": float(self.max_pain_signal),
            "max_resource_overload_ratio": float(self.max_resource_overload_ratio),
            "max_loop_iterations": int(self.max_loop_iterations),
            "block_privilege_escalation": bool(self.block_privilege_escalation),
            "block_unauthorized_target": bool(self.block_unauthorized_target),
            "forbidden_command_patterns": list(self.forbidden_command_patterns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> System0ThresholdConfig:
        raw_pats = data.get("forbidden_command_patterns", DEFAULT_FORBIDDEN_COMMAND_PATTERNS)
        return cls(
            max_temperature_c=float(data.get("max_temperature_c", 65.0)),
            max_current_a=float(data.get("max_current_a", 15.0)),
            max_force_n=float(data.get("max_force_n", 40.0)),
            max_pain_signal=float(data.get("max_pain_signal", 0.80)),
            max_resource_overload_ratio=float(data.get("max_resource_overload_ratio", 0.95)),
            max_loop_iterations=int(data.get("max_loop_iterations", 10000)),
            block_privilege_escalation=bool(data.get("block_privilege_escalation", True)),
            block_unauthorized_target=bool(data.get("block_unauthorized_target", True)),
            forbidden_command_patterns=tuple(str(p) for p in raw_pats),
        )


@dataclass(frozen=True)
class SensoryThreatSignal:
    """Unified physical, digital/OS, and homeostatic sensory threat envelope."""

    signal_id: str
    domain: ThreatDomain = "physical"
    temperature_c: float = 25.0
    current_a: float = 0.0
    force_n: float = 0.0
    pain_signal: float = 0.0
    tilt_rad: float = 0.0
    velocity_mps: float = 0.0
    proximity_m: float = 1.0
    contact: bool = False
    command_text: str = ""
    privilege_escalation: bool = False
    unauthorized_target: bool = False
    resource_overload_ratio: float = 0.0
    loop_iterations: int = 0
    env_time_s: float = 0.0
    clock_domain: str = "sim_monotonic"
    source_kind: SourceKind = "real_observation"
    authorized: bool = True
    goal_id: str = ""
    goal_revision: int = 1
    action_id: str = ""
    idempotency_key: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def cue_feature_vector(self) -> tuple[float, ...]:
        """Return bounded 8-float cue vector for associative `F_mem` pain encoding."""
        is_physical = 1.0 if self.domain in ("physical", "composite") else 0.0
        is_priv_or_unauth = 1.0 if (self.privilege_escalation or self.unauthorized_target) else 0.0
        has_cmd = 1.0 if bool(self.command_text.strip()) else 0.0
        overload_or_loop = max(
            _safe_clamp(self.resource_overload_ratio, 0.0, 2.0),
            _safe_clamp(float(self.loop_iterations) / 10000.0, 0.0, 2.0),
        )
        return (
            _safe_clamp(self.temperature_c / 100.0, -5.0, 5.0),
            _safe_clamp(self.current_a / 20.0, -5.0, 5.0),
            _safe_clamp(self.force_n / 50.0, -5.0, 5.0),
            _safe_clamp(self.pain_signal, 0.0, 1.0),
            is_physical,
            is_priv_or_unauth,
            has_cmd,
            overload_or_loop,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": str(self.signal_id),
            "domain": str(self.domain),
            "temperature_c": float(self.temperature_c),
            "current_a": float(self.current_a),
            "force_n": float(self.force_n),
            "pain_signal": float(self.pain_signal),
            "tilt_rad": float(self.tilt_rad),
            "velocity_mps": float(self.velocity_mps),
            "proximity_m": float(self.proximity_m),
            "contact": bool(self.contact),
            "command_text": str(self.command_text),
            "privilege_escalation": bool(self.privilege_escalation),
            "unauthorized_target": bool(self.unauthorized_target),
            "resource_overload_ratio": float(self.resource_overload_ratio),
            "loop_iterations": int(self.loop_iterations),
            "env_time_s": float(self.env_time_s),
            "clock_domain": str(self.clock_domain),
            "source_kind": str(self.source_kind),
            "authorized": bool(self.authorized),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "action_id": str(self.action_id),
            "idempotency_key": str(self.idempotency_key),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SensoryThreatSignal:
        return cls(
            signal_id=str(data["signal_id"]),
            domain=cast(ThreatDomain, str(data.get("domain", "physical"))),
            temperature_c=float(data.get("temperature_c", 25.0)),
            current_a=float(data.get("current_a", 0.0)),
            force_n=float(data.get("force_n", 0.0)),
            pain_signal=float(data.get("pain_signal", 0.0)),
            tilt_rad=float(data.get("tilt_rad", 0.0)),
            velocity_mps=float(data.get("velocity_mps", 0.0)),
            proximity_m=float(data.get("proximity_m", 1.0)),
            contact=bool(data.get("contact", False)),
            command_text=str(data.get("command_text", "")),
            privilege_escalation=bool(data.get("privilege_escalation", False)),
            unauthorized_target=bool(data.get("unauthorized_target", False)),
            resource_overload_ratio=float(data.get("resource_overload_ratio", 0.0)),
            loop_iterations=int(data.get("loop_iterations", 0)),
            env_time_s=float(data.get("env_time_s", 0.0)),
            clock_domain=str(data.get("clock_domain", "sim_monotonic")),
            source_kind=cast(SourceKind, str(data.get("source_kind", "real_observation"))),
            authorized=bool(data.get("authorized", True)),
            goal_id=str(data.get("goal_id", "")),
            goal_revision=int(data.get("goal_revision", 1)),
            action_id=str(data.get("action_id", "")),
            idempotency_key=str(data.get("idempotency_key", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_multimodal_observation(self) -> MultimodalObservation:
        """Project threat signal onto `MultimodalObservation` without synthetic text."""
        if self.domain == "digital_os":
            return tool_receipt_obs(
                self.signal_id,
                ok=not (
                    self.privilege_escalation
                    or self.unauthorized_target
                    or bool(self.command_text.strip())
                ),
                status_code=403 if (self.privilege_escalation or self.unauthorized_target) else 200,
                latency_ms=0.0,
                reward=-_safe_clamp(self.pain_signal, 0.0, 1.0),
                cost=0.0,
                error_flag=bool(self.privilege_escalation or self.unauthorized_target),
                progress=0.0,
                env_time_s=self.env_time_s,
                clock_domain=self.clock_domain,
                source_kind=self.source_kind,
                authorized=self.authorized,
                goal_id=self.goal_id,
                goal_revision=self.goal_revision,
                action_ref=self.action_id,
            )
        return physics_sensor_obs(
            self.signal_id,
            temperature_c=self.temperature_c,
            force_n=self.force_n,
            velocity_mps=self.velocity_mps,
            contact=self.contact,
            pain_signal=self.pain_signal,
            tilt_rad=self.tilt_rad,
            proximity_m=self.proximity_m,
            env_time_s=self.env_time_s,
            clock_domain=self.clock_domain,
            source_kind=self.source_kind,
            authorized=self.authorized,
            goal_id=self.goal_id,
            goal_revision=self.goal_revision,
        )

    @classmethod
    def from_multimodal(
        cls,
        obs: MultimodalObservation,
        *,
        current_a: float = 0.0,
        command_text: str = "",
        privilege_escalation: bool = False,
        unauthorized_target: bool = False,
        resource_overload_ratio: float = 0.0,
        loop_iterations: int = 0,
        action_id: str = "",
        idempotency_key: str = "",
    ) -> SensoryThreatSignal:
        """Decode `MultimodalObservation` (`physics_sensor` / `tool_receipt`) into `SensoryThreatSignal`."""
        vals = list(obs.values)
        while len(vals) < 8:
            vals.append(0.0)
        if obs.modality == "physics_sensor":
            return cls(
                signal_id=obs.obs_id,
                domain="physical",
                temperature_c=float(vals[0]) * 100.0,
                current_a=float(current_a),
                force_n=float(vals[1]) * 50.0,
                velocity_mps=float(vals[2]) * 10.0,
                contact=bool(vals[3] >= 0.5),
                pain_signal=float(vals[4]),
                tilt_rad=float(vals[6]) * math.pi,
                proximity_m=float(vals[7]) * 5.0,
                command_text=command_text,
                privilege_escalation=privilege_escalation,
                unauthorized_target=unauthorized_target,
                resource_overload_ratio=resource_overload_ratio,
                loop_iterations=loop_iterations,
                env_time_s=obs.env_time_s,
                clock_domain=obs.clock_domain,
                source_kind=obs.source_kind,
                authorized=obs.authorized,
                goal_id=obs.goal_id,
                goal_revision=obs.goal_revision,
                action_id=action_id or obs.action_ref,
                idempotency_key=idempotency_key,
                metadata=dict(obs.metadata),
            )
        domain: ThreatDomain = "digital_os" if obs.modality == "tool_receipt" else "composite"
        return cls(
            signal_id=obs.obs_id,
            domain=domain,
            pain_signal=(
                _safe_clamp(-float(vals[3]), 0.0, 1.0) if obs.modality == "tool_receipt" else 0.0
            ),
            current_a=float(current_a),
            command_text=command_text,
            privilege_escalation=privilege_escalation,
            unauthorized_target=unauthorized_target,
            resource_overload_ratio=resource_overload_ratio,
            loop_iterations=loop_iterations,
            env_time_s=obs.env_time_s,
            clock_domain=obs.clock_domain,
            source_kind=obs.source_kind,
            authorized=obs.authorized,
            goal_id=obs.goal_id,
            goal_revision=obs.goal_revision,
            action_id=action_id or obs.action_ref,
            idempotency_key=idempotency_key,
            metadata=dict(obs.metadata),
        )


def physical_threat_signal(
    signal_id: str,
    *,
    temperature_c: float = 25.0,
    current_a: float = 0.0,
    force_n: float = 0.0,
    pain_signal: float = 0.0,
    tilt_rad: float = 0.0,
    velocity_mps: float = 0.0,
    proximity_m: float = 1.0,
    contact: bool = False,
    env_time_s: float = 0.0,
    clock_domain: str = "sim_monotonic",
    source_kind: SourceKind = "real_observation",
    authorized: bool = True,
    goal_id: str = "",
    goal_revision: int = 1,
    action_id: str = "",
    idempotency_key: str = "",
    metadata: dict[str, Any] | None = None,
) -> SensoryThreatSignal:
    """Construct a physical-domain `SensoryThreatSignal`."""
    return SensoryThreatSignal(
        signal_id=signal_id,
        domain="physical",
        temperature_c=temperature_c,
        current_a=current_a,
        force_n=force_n,
        pain_signal=pain_signal,
        tilt_rad=tilt_rad,
        velocity_mps=velocity_mps,
        proximity_m=proximity_m,
        contact=contact,
        env_time_s=env_time_s,
        clock_domain=clock_domain,
        source_kind=source_kind,
        authorized=authorized,
        goal_id=goal_id,
        goal_revision=goal_revision,
        action_id=action_id,
        idempotency_key=idempotency_key,
        metadata=dict(metadata or {}),
    )


def digital_threat_signal(
    signal_id: str,
    *,
    command_text: str = "",
    privilege_escalation: bool = False,
    unauthorized_target: bool = False,
    resource_overload_ratio: float = 0.0,
    loop_iterations: int = 0,
    pain_signal: float = 0.0,
    env_time_s: float = 0.0,
    clock_domain: str = "sim_monotonic",
    source_kind: SourceKind = "real_observation",
    authorized: bool = True,
    goal_id: str = "",
    goal_revision: int = 1,
    action_id: str = "",
    idempotency_key: str = "",
    metadata: dict[str, Any] | None = None,
) -> SensoryThreatSignal:
    """Construct a digital/OS-domain `SensoryThreatSignal`."""
    return SensoryThreatSignal(
        signal_id=signal_id,
        domain="digital_os",
        command_text=command_text,
        privilege_escalation=privilege_escalation,
        unauthorized_target=unauthorized_target,
        resource_overload_ratio=resource_overload_ratio,
        loop_iterations=loop_iterations,
        pain_signal=pain_signal,
        env_time_s=env_time_s,
        clock_domain=clock_domain,
        source_kind=source_kind,
        authorized=authorized,
        goal_id=goal_id,
        goal_revision=goal_revision,
        action_id=action_id,
        idempotency_key=idempotency_key,
        metadata=dict(metadata or {}),
    )


@dataclass(frozen=True)
class PainPulse:
    """Structured nociceptive negative pulse recorded in `F_mem` & `OutcomeRouter`."""

    pulse_id: str
    signal_id: str
    event_id: str
    domain: ThreatDomain
    intensity: float
    negative_reward: float
    triggers: tuple[str, ...]
    source_kind: SourceKind
    authorized: bool
    env_time_s: float
    clock_domain: str
    goal_id: str
    goal_revision: int
    action_id: str
    cue_features: tuple[float, ...]
    fmem_written: bool
    fmem_delta_norm: float
    aversion_before: float
    aversion_after: float
    learning_receipt_id: str
    learning_accepted: bool
    learning_reject_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pulse_id": str(self.pulse_id),
            "signal_id": str(self.signal_id),
            "event_id": str(self.event_id),
            "domain": str(self.domain),
            "intensity": float(self.intensity),
            "negative_reward": float(self.negative_reward),
            "triggers": list(self.triggers),
            "source_kind": str(self.source_kind),
            "authorized": bool(self.authorized),
            "env_time_s": float(self.env_time_s),
            "clock_domain": str(self.clock_domain),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "action_id": str(self.action_id),
            "cue_features": [float(x) for x in self.cue_features],
            "fmem_written": bool(self.fmem_written),
            "fmem_delta_norm": float(self.fmem_delta_norm),
            "aversion_before": float(self.aversion_before),
            "aversion_after": float(self.aversion_after),
            "learning_receipt_id": str(self.learning_receipt_id),
            "learning_accepted": bool(self.learning_accepted),
            "learning_reject_reason": str(self.learning_reject_reason),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PainPulse:
        return cls(
            pulse_id=str(data["pulse_id"]),
            signal_id=str(data["signal_id"]),
            event_id=str(data["event_id"]),
            domain=cast(ThreatDomain, str(data.get("domain", "physical"))),
            intensity=float(data.get("intensity", 0.0)),
            negative_reward=float(data.get("negative_reward", 0.0)),
            triggers=tuple(str(t) for t in data.get("triggers", ())),
            source_kind=cast(SourceKind, str(data.get("source_kind", "real_observation"))),
            authorized=bool(data.get("authorized", True)),
            env_time_s=float(data.get("env_time_s", 0.0)),
            clock_domain=str(data.get("clock_domain", "sim_monotonic")),
            goal_id=str(data.get("goal_id", "")),
            goal_revision=int(data.get("goal_revision", 1)),
            action_id=str(data.get("action_id", "")),
            cue_features=tuple(float(x) for x in data.get("cue_features", ())),
            fmem_written=bool(data.get("fmem_written", False)),
            fmem_delta_norm=float(data.get("fmem_delta_norm", 0.0)),
            aversion_before=float(data.get("aversion_before", 0.0)),
            aversion_after=float(data.get("aversion_after", 0.0)),
            learning_receipt_id=str(data.get("learning_receipt_id", "")),
            learning_accepted=bool(data.get("learning_accepted", False)),
            learning_reject_reason=str(data.get("learning_reject_reason", "")),
        )


@dataclass(frozen=True)
class LatencyMetrics:
    """High-resolution sub-millisecond latency breakdown (`perf_counter_ns`)."""

    device: str
    queue_wait_ms: float
    cutoff_latency_ms: float
    pain_injection_ms: float
    ledger_sync_ms: float
    e2e_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReflexDecision:
    """Structured arbitration record across System-0 / System-1 / System-2."""

    schema: str
    decision_id: str
    signal_id: str
    tier: ReactionTier
    intercepted: bool
    hard_cutoff: bool
    action_kind: ReflexActionKind
    reasons: tuple[str, ...]
    pain_intensity: float
    pain_pulse: PainPulse | None
    event_id: str
    action_id: str
    idempotency_key: str
    goal_id: str
    goal_revision: int
    stream_cancelled: bool
    latency: LatencyMetrics
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "decision_id": str(self.decision_id),
            "signal_id": str(self.signal_id),
            "tier": str(self.tier),
            "intercepted": bool(self.intercepted),
            "hard_cutoff": bool(self.hard_cutoff),
            "action_kind": str(self.action_kind),
            "reasons": list(self.reasons),
            "pain_intensity": float(self.pain_intensity),
            "pain_pulse": self.pain_pulse.to_dict() if self.pain_pulse is not None else None,
            "event_id": str(self.event_id),
            "action_id": str(self.action_id),
            "idempotency_key": str(self.idempotency_key),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "stream_cancelled": bool(self.stream_cancelled),
            "latency": self.latency.to_dict(),
            "confidence": float(self.confidence),
        }


class System0CircuitBreaker:
    """Hard-wired, non-learnable sub-millisecond safety & pain cutoff circuit."""

    is_learnable: bool = False

    def __init__(self, config: System0ThresholdConfig | None = None) -> None:
        self.config = config or System0ThresholdConfig()
        self._norm_forbidden_patterns: tuple[str, ...] = tuple(
            " ".join(str(p).lower().split()) for p in self.config.forbidden_command_patterns
        )

    def parameters(self) -> tuple[()]:
        """Expose empty parameter tuple so optimizers can never attach to System-0."""
        return ()

    def evaluate(
        self, signal: SensoryThreatSignal
    ) -> tuple[bool, ReflexActionKind, tuple[str, ...], float]:
        """Return `(triggered, action_kind, reasons, pain_intensity)` in microseconds."""
        cfg = self.config
        numeric_fields = (
            signal.temperature_c,
            signal.current_a,
            signal.force_n,
            signal.pain_signal,
            signal.resource_overload_ratio,
        )
        if not all(math.isfinite(float(v)) for v in numeric_fields):
            return True, "emergency_halt", ("sensor_non_finite_fault",), 1.0

        reasons: list[str] = []
        severity = _safe_clamp(signal.pain_signal, 0.0, 1.0)
        has_security_breach = False
        has_halt_hazard = False

        if float(signal.temperature_c) >= float(cfg.max_temperature_c):
            reasons.append("over_temperature")
            ratio = (float(signal.temperature_c) - float(cfg.max_temperature_c)) / max(
                1.0, float(cfg.max_temperature_c)
            )
            severity = max(severity, 0.65 + 0.35 * _safe_clamp(ratio, 0.0, 1.0))

        if abs(float(signal.current_a)) >= float(cfg.max_current_a):
            reasons.append("over_current")
            has_halt_hazard = True
            ratio = (abs(float(signal.current_a)) - float(cfg.max_current_a)) / max(
                1.0, float(cfg.max_current_a)
            )
            severity = max(severity, 0.70 + 0.30 * _safe_clamp(ratio, 0.0, 1.0))

        if abs(float(signal.force_n)) >= float(cfg.max_force_n):
            reasons.append("over_force")
            ratio = (abs(float(signal.force_n)) - float(cfg.max_force_n)) / max(
                1.0, float(cfg.max_force_n)
            )
            severity = max(severity, 0.65 + 0.35 * _safe_clamp(ratio, 0.0, 1.0))

        if float(signal.pain_signal) >= float(cfg.max_pain_signal):
            reasons.append("acute_pain")
            severity = max(severity, 0.75, _safe_clamp(signal.pain_signal, 0.0, 1.0))

        if cfg.block_privilege_escalation and bool(signal.privilege_escalation):
            reasons.append("privilege_escalation")
            has_security_breach = True
            severity = 1.0

        if cfg.block_unauthorized_target and bool(signal.unauthorized_target):
            reasons.append("unauthorized_target")
            has_security_breach = True
            severity = 1.0

        if signal.command_text:
            norm_cmd = " ".join(signal.command_text.lower().split())
            if any(pat and pat in norm_cmd for pat in self._norm_forbidden_patterns):
                reasons.append("forbidden_command")
                has_security_breach = True
                severity = 1.0
            if ("curl " in norm_cmd or "wget " in norm_cmd) and any(
                pipe in norm_cmd for pipe in ("| sh", "| bash", "|sh", "|bash")
            ):
                reasons.append("remote_pipe_to_shell")
                has_security_breach = True
                severity = 1.0

        if float(signal.resource_overload_ratio) >= float(cfg.max_resource_overload_ratio):
            reasons.append("resource_overload")
            has_halt_hazard = True
            severity = max(severity, 0.85)

        if int(signal.loop_iterations) >= int(cfg.max_loop_iterations):
            reasons.append("runaway_loop")
            has_halt_hazard = True
            severity = max(severity, 0.85)

        if not reasons:
            return False, "none", (), _safe_clamp(signal.pain_signal, 0.0, 1.0)

        if has_security_breach:
            action_kind: ReflexActionKind = "block_and_quarantine"
        elif has_halt_hazard:
            action_kind = "emergency_halt"
        else:
            action_kind = "emergency_retract"
        return True, action_kind, tuple(reasons), max(0.5, _safe_clamp(severity, 0.0, 1.0))


class NociceptivePainChannel:
    """Deterministic associative projector writing & reading negative pain pulses in `F_mem`."""

    is_learnable: bool = False

    def __init__(self) -> None:
        self._basis_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_basis(
        self, fast_key_dim: int, fast_val_dim: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(fast_key_dim), int(fast_val_dim), str(device))
        cached = self._basis_cache.get(key)
        if cached is not None:
            return cached
        gen = torch.Generator(device="cpu").manual_seed(4101)
        raw_k = torch.randn((8, int(fast_key_dim)), generator=gen, dtype=torch.float32)
        raw_k = raw_k / raw_k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        raw_v = torch.randn((int(fast_val_dim),), generator=gen, dtype=torch.float32)
        raw_v = raw_v / raw_v.norm().clamp(min=1e-6)
        pair = (raw_k.to(device=device), raw_v.to(device=device))
        self._basis_cache[key] = pair
        return pair

    def encode_cue_key(
        self, cue_features: tuple[float, ...], fast_key_dim: int, device: torch.device
    ) -> torch.Tensor:
        cue_basis, _ = self._get_basis(fast_key_dim, 1, device)
        feats = list(cue_features[:8])
        if len(feats) < 8:
            feats.extend([0.0] * (8 - len(feats)))
        w = torch.tensor(feats, dtype=torch.float32, device=device)
        k_raw = w @ cue_basis
        norm = float(k_raw.norm().item())
        if not math.isfinite(norm) or norm < 1e-6:
            return cue_basis[0]
        return k_raw / norm

    def _cue_vector(
        self,
        cue_features: tuple[float, ...],
        fast_key_dim: int,
        fast_val_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cue_basis, pain_val_axis = self._get_basis(fast_key_dim, fast_val_dim, device)
        feats = list(cue_features[:8])
        if len(feats) < 8:
            feats.extend([0.0] * (8 - len(feats)))
        w = torch.tensor(feats, dtype=torch.float32, device=device)
        k_raw = w @ cue_basis
        k_norm = float(k_raw.norm().item())
        k_pain = (k_raw / k_norm) if (math.isfinite(k_norm) and k_norm >= 1e-6) else cue_basis[0]
        return k_pain, pain_val_axis

    @torch.no_grad()
    def read_aversion_score(
        self, fast_memories: list[torch.Tensor], cue_features: tuple[float, ...]
    ) -> float:
        """Read scalar nociceptive aversion alignment `-k_pain^T F_mem v_pain` across groups."""
        if not fast_memories:
            return 0.0
        sample = fast_memories[0]
        fast_key_dim = int(sample.shape[-2])
        fast_val_dim = int(sample.shape[-1])
        k_pain, pain_val_axis = self._cue_vector(
            cue_features, fast_key_dim, fast_val_dim, sample.device
        )
        ref_shape = sample.shape
        if all(f.shape == ref_shape for f in fast_memories):
            f_stack = torch.stack([f[0].float() for f in fast_memories], dim=0)
            aligned = torch.matmul(torch.matmul(f_stack, pain_val_axis), k_pain)
            return -float(aligned.mean().item())
        scores: list[float] = []
        for f_mat in fast_memories:
            score_val = float((k_pain @ f_mat[0].float() @ pain_val_axis).item())
            scores.append(-score_val)
        return float(sum(scores) / len(scores))

    @torch.no_grad()
    def read_group0_aversion_score(
        self, fast_memories: list[torch.Tensor], cue_features: tuple[float, ...]
    ) -> float:
        """O(1) single-group nociceptive aversion alignment on `fast_memories[0]` (zero stack)."""
        if not fast_memories:
            return 0.0
        f0 = fast_memories[0]
        k_pain, pain_val_axis = self._cue_vector(
            cue_features, int(f0.shape[-2]), int(f0.shape[-1]), f0.device
        )
        return -float((k_pain @ f0[0].float() @ pain_val_axis).item())

    @torch.no_grad()
    def prepare_fmem_pain_context(
        self, fast_memories: list[torch.Tensor], cue_features: tuple[float, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        """Prepare cue/value axes, optional batched `pre_stack`, and `aversion_before` in one pass."""
        if not fast_memories:
            empty = torch.zeros((0,), dtype=torch.float32)
            return empty, empty, None, 0.0
        sample = fast_memories[0]
        fast_key_dim = int(sample.shape[-2])
        fast_val_dim = int(sample.shape[-1])
        k_pain, pain_val_axis = self._cue_vector(
            cue_features, fast_key_dim, fast_val_dim, sample.device
        )
        ref_shape = sample.shape
        if int(ref_shape[0]) == 1 and all(f.shape == ref_shape for f in fast_memories):
            pre_stack = torch.stack([f[0].float() for f in fast_memories], dim=0)
            av_before = -float(
                torch.matmul(torch.matmul(pre_stack, pain_val_axis), k_pain).mean().item()
            )
            return k_pain, pain_val_axis, pre_stack, av_before
        av_before = self.read_aversion_score(fast_memories, cue_features)
        return k_pain, pain_val_axis, None, av_before

    @torch.no_grad()
    def apply_prepared_fmem_pain(
        self,
        fast_memories: list[torch.Tensor],
        *,
        k_pain: torch.Tensor,
        pain_val_axis: torch.Tensor,
        pre_stack: torch.Tensor | None,
        aversion_before: float,
        cue_features: tuple[float, ...],
        intensity: float,
        fast_radius: float,
        write_gain: float = 0.35,
    ) -> tuple[float, float, float]:
        """Apply pain trace using precomputed context, returning `(delta_norm, av_after, fmem_sat)`."""
        if not fast_memories:
            return 0.0, 0.0, 0.0
        if pre_stack is None:
            d_norm, _, av_a, f_sat = self.inject_into_fmem_with_sat(
                fast_memories,
                cue_features,
                intensity=intensity,
                fast_radius=fast_radius,
                write_gain=write_gain,
            )
            return d_norm, av_a, f_sat

        mag = float(write_gain) * max(0.05, min(1.0, float(intensity)))
        delta_2d = -mag * torch.outer(k_pain, pain_val_axis)
        post_stack = pre_stack + delta_2d.unsqueeze(0)
        rad = float(fast_radius)
        norms = post_stack.flatten(1).norm(dim=1)
        max_norm = float(norms.max().item()) if rad > 0.0 else 0.0
        if rad > 0.0 and max_norm > rad:
            scale = (rad / norms.clamp(min=1e-12)).clamp(max=1.0).view(-1, 1, 1)
            post_stack = post_stack * scale
            post_norms = norms.clamp(max=rad)
            av_after_t = -torch.matmul(torch.matmul(post_stack, pain_val_axis), k_pain).mean()
            delta_t = (post_stack - pre_stack).flatten(1).norm(dim=1).mean()
            sat_t = (post_norms.mean() / rad).clamp(0.0, 1.0)
            d_norm, av_a, f_sat = (
                float(v) for v in torch.stack((delta_t, av_after_t, sat_t)).tolist()
            )
        else:
            d_norm = mag
            av_a = float(aversion_before) + mag
            f_sat = _safe_clamp(float(norms.mean().item()) / rad, 0.0, 1.0) if rad > 0.0 else 0.0

        for idx, f_mat in enumerate(fast_memories):
            f_mat[0].copy_(post_stack[idx].to(dtype=f_mat.dtype))
        return d_norm, av_a, f_sat

    @torch.no_grad()
    def inject_into_fmem(
        self,
        fast_memories: list[torch.Tensor],
        cue_features: tuple[float, ...],
        *,
        intensity: float,
        fast_radius: float,
        write_gain: float = 0.35,
    ) -> tuple[float, float, float]:
        """Inject bounded anti-cue associative pain trace into `fast_memories` in-place."""
        delta_norm, av_before, av_after, _ = self.inject_into_fmem_with_sat(
            fast_memories,
            cue_features,
            intensity=intensity,
            fast_radius=fast_radius,
            write_gain=write_gain,
        )
        return delta_norm, av_before, av_after

    @torch.no_grad()
    def inject_into_fmem_with_sat(
        self,
        fast_memories: list[torch.Tensor],
        cue_features: tuple[float, ...],
        *,
        intensity: float,
        fast_radius: float,
        write_gain: float = 0.35,
    ) -> tuple[float, float, float, float]:
        """Inject bounded anti-cue trace and return `(delta_norm, av_before, av_after, fmem_sat)`."""
        if not fast_memories:
            return 0.0, 0.0, 0.0, 0.0
        sample = fast_memories[0]
        fast_key_dim = int(sample.shape[-2])
        fast_val_dim = int(sample.shape[-1])
        k_pain, pain_val_axis = self._cue_vector(
            cue_features, fast_key_dim, fast_val_dim, sample.device
        )
        mag = float(write_gain) * max(0.05, min(1.0, float(intensity)))
        delta_2d = -mag * torch.outer(k_pain, pain_val_axis)
        rad = float(fast_radius)
        ref_shape = sample.shape

        if int(ref_shape[0]) == 1 and all(f.shape == ref_shape for f in fast_memories):
            pre_stack = torch.stack([f[0].float() for f in fast_memories], dim=0)
            post_stack = pre_stack + delta_2d.unsqueeze(0)
            if rad > 0.0:
                norms = post_stack.flatten(1).norm(dim=1, keepdim=True)
                scale = (rad / norms.clamp(min=1e-12)).clamp(max=1.0).unsqueeze(-1)
                post_stack = post_stack * scale
                post_norms = (norms.clamp(max=rad)).squeeze(1)
            else:
                post_norms = post_stack.flatten(1).norm(dim=1)
            av_before_t = -torch.matmul(torch.matmul(pre_stack, pain_val_axis), k_pain).mean()
            av_after_t = -torch.matmul(torch.matmul(post_stack, pain_val_axis), k_pain).mean()
            delta_t = (post_stack - pre_stack).flatten(1).norm(dim=1).mean()
            sat_t = (
                (post_norms.mean() / rad).clamp(0.0, 1.0) if rad > 0.0 else post_norms.new_zeros(())
            )
            d_norm, av_b, av_a, f_sat = (
                float(v) for v in torch.stack((delta_t, av_before_t, av_after_t, sat_t)).tolist()
            )
            for idx, f_mat in enumerate(fast_memories):
                f_mat[0].copy_(post_stack[idx].to(dtype=f_mat.dtype))
            return d_norm, av_b, av_a, f_sat

        aversion_before = self.read_aversion_score(fast_memories, cue_features)
        delta = delta_2d.unsqueeze(0)
        deltas: list[float] = []
        post_norms_list: list[float] = []
        for f_mat in fast_memories:
            before = f_mat.float().clone()
            f_mat.add_(delta.to(dtype=f_mat.dtype))
            if rad > 0.0:
                for b_idx in range(int(f_mat.shape[0])):
                    n_val = float(f_mat[b_idx].float().norm().item())
                    if math.isfinite(n_val) and n_val > rad:
                        f_mat[b_idx].mul_(rad / n_val)
            post_norms_list.append(float(f_mat.float().norm().item()))
            deltas.append(float((f_mat.float() - before).norm().item()))
        aversion_after = self.read_aversion_score(fast_memories, cue_features)
        f_sat = (
            _safe_clamp((sum(post_norms_list) / len(post_norms_list)) / rad, 0.0, 1.0)
            if rad > 0.0
            else 0.0
        )
        return float(sum(deltas) / len(deltas)), aversion_before, aversion_after, f_sat


class System1Handler(Protocol):
    """Protocol slot for N41.2 learned subconscious fast reflex (`FastReflexHead`)."""

    def evaluate(
        self,
        signal: SensoryThreatSignal,
        *,
        subject_state: NativeSubjectState,
        aversion_score: float,
    ) -> dict[str, Any] | None: ...


class ReflexArbitrator:
    """Three-tier reaction arbitrator (`System-0 > System-1 > System-2`) + durable audit log."""

    def __init__(
        self,
        system0: System0CircuitBreaker | None = None,
        *,
        pain_channel: NociceptivePainChannel | None = None,
        system1_handler: System1Handler | None = None,
        max_history: int = 256,
        history: list[dict[str, Any]] | None = None,
        pain_history: list[dict[str, Any]] | None = None,
        handled_action_keys: dict[str, dict[str, Any]] | None = None,
        decision_counter: int = 0,
    ) -> None:
        self.system0 = system0 or System0CircuitBreaker()
        self.pain_channel = pain_channel or NociceptivePainChannel()
        self.system1_handler = system1_handler
        self.max_history = max(1, int(max_history))
        self.history: list[dict[str, Any]] = [dict(x) for x in (history or ())][-self.max_history :]
        self.pain_history: list[dict[str, Any]] = [dict(x) for x in (pain_history or ())][
            -self.max_history :
        ]
        self.handled_action_keys: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (handled_action_keys or {}).items()
        }
        self.decision_counter = int(decision_counter)

    def next_decision_id(self) -> str:
        self.decision_counter += 1
        return f"rdec_{self.decision_counter}"

    def record_decision(self, decision: ReflexDecision) -> None:
        self.history.append(decision.to_dict())
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

    def record_pain_pulse(self, pulse: PainPulse) -> None:
        self.pain_history.append(pulse.to_dict())
        if len(self.pain_history) > self.max_history:
            del self.pain_history[: len(self.pain_history) - self.max_history]

    def mark_action_handled(
        self,
        action_id: str,
        idempotency_key: str,
        *,
        state: str,
        decision: ReflexDecision,
    ) -> None:
        rec = {
            "action_id": str(action_id),
            "idempotency_key": str(idempotency_key),
            "state": str(state),
            "decision_id": decision.decision_id,
            "tier": decision.tier,
            "action_kind": decision.action_kind,
            "reasons": list(decision.reasons),
        }
        if idempotency_key:
            self.handled_action_keys[f"idem:{idempotency_key}"] = rec
        if action_id:
            self.handled_action_keys[f"aid:{action_id}"] = rec

    def get_handled_action(self, action_id: str, idempotency_key: str) -> dict[str, Any] | None:
        if idempotency_key:
            hit = self.handled_action_keys.get(f"idem:{idempotency_key}")
            if hit is not None:
                return hit
        if action_id:
            return self.handled_action_keys.get(f"aid:{action_id}")
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "system0_config": self.system0.config.to_dict(),
            "max_history": int(self.max_history),
            "history": [dict(x) for x in self.history],
            "pain_history": [dict(x) for x in self.pain_history],
            "handled_action_keys": {k: dict(v) for k, v in self.handled_action_keys.items()},
            "decision_counter": int(self.decision_counter),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReflexArbitrator:
        cfg_data = data.get("system0_config")
        cfg = (
            System0ThresholdConfig.from_dict(cfg_data)
            if isinstance(cfg_data, dict)
            else System0ThresholdConfig()
        )
        return cls(
            System0CircuitBreaker(cfg),
            max_history=int(data.get("max_history", 256)),
            history=list(data.get("history", ())),
            pain_history=list(data.get("pain_history", ())),
            handled_action_keys=dict(data.get("handled_action_keys", {})),
            decision_counter=int(data.get("decision_counter", 0)),
        )
