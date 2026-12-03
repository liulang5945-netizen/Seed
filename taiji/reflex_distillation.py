"""System-2 Post-Hoc Causal Attribution & Native Sleep Habit Growth (`taiji-reflex-distillation-v1`, N41.4 / N43.1).

Links slow cognitive deliberation (`groups 1..N-1`, `tau ≈ 2.5..275` + `WorkingBufferPatchAttention`)
to `N40.3` nighttime sleep consolidation and `N41.2` `FastReflexHead`:
  * Daytime / post-reflex: slow groups run strictly read-only (`p_allowed=0.0`) on verified real
    precursor + trigger sequences to produce provenance-tagged `ReflexAttributionRecord` entries;
  * Nighttime sleep (`N40.3`): high-frequency (`>= min_verified_occurrences`), authorized, unrevoked
    `"real"` hazard patterns grow neutral additive habit units (`habit_w_out == 0.0` exact birth)
    on `FastReflexHead` — ZERO teacher `kl_div` distillation — guarded by `OutcomeRouter`,
    static retention (`<= 0.02`), and closed-loop dual-arena retention/FP verification (`N43.1.02`);
  * Fail-closed rollback & source revocation: any retention breach, closed-loop arena failure, or
    source invalidation structurally retires/recycles affected habit units and restores clean state.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn.functional as F

from taiji.development_learning import ProvenanceKind, VerifiedOutcomeEvent
from taiji.event_contract import SourceKind, TriClock, source_kind_to_provenance
from taiji.fast_reflex import (
    SYSTEM1_ACTION_ORDER,
    ReflexTrainingExample,
    extract_reflex_features,
)
from taiji.native_cognitive_backbone import BOS_BYTE, StatefulNeuralGroup
from taiji.native_homeostasis import HomeostaticDriveState
from taiji.reflex_system import (
    ReflexActionKind,
    ReflexArbitrator,
    ReflexDecision,
    SensoryThreatSignal,
)

if TYPE_CHECKING:
    from taiji.native_runtime import TaijiNativeRuntime

SCHEMA = "taiji-reflex-distillation-v1"

AttributionStatus = Literal["active", "superseded", "revoked"]


def _example_to_dict(ex: ReflexTrainingExample) -> dict[str, Any]:
    return {
        "signal": ex.signal.to_dict(),
        "target_action": str(ex.target_action),
        "aversion_score": float(ex.aversion_score),
        "dt_s": float(ex.dt_s),
    }


def _example_from_dict(data: dict[str, Any]) -> ReflexTrainingExample:
    return ReflexTrainingExample(
        signal=SensoryThreatSignal.from_dict(dict(data["signal"])),
        target_action=cast(ReflexActionKind, str(data["target_action"])),
        aversion_score=float(data.get("aversion_score", 0.0)),
        dt_s=float(data.get("dt_s", 0.05)),
    )


@dataclass
class ReflexAttributionRecord:
    """Versioned `System-2` causal attribution record for reflex distillation."""

    record_id: str
    event_id: str
    source_id: str
    pattern_key: str
    version: int = 1
    status: AttributionStatus = "active"
    revoke_reason: str = ""
    source_kind: SourceKind = "real_observation"
    provenance: ProvenanceKind = "real"
    authorized: bool = True
    precursor_signal: SensoryThreatSignal = cast(Any, None)
    trigger_signal: SensoryThreatSignal | None = None
    trigger_decision_id: str = ""
    recommended_action: ReflexActionKind = "emergency_retract"
    aversion_score: float = 0.0
    env_time_s: float = 0.0
    event_seq: int = 0
    goal_id: str = ""
    goal_revision: int = 1
    action_id: str = ""
    slow_group_indices: tuple[int, ...] = ()
    slow_group_taus: tuple[float, ...] = ()
    working_attn_used: bool = False
    slow_group_delta_norm: float = 0.0
    causal_summary: str = ""
    causal_confidence: float = 0.0
    distilled_batch_id: str = ""

    def is_eligible(self) -> bool:
        return self.status == "active" and self.provenance == "real" and bool(self.authorized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": str(self.record_id),
            "event_id": str(self.event_id),
            "source_id": str(self.source_id),
            "pattern_key": str(self.pattern_key),
            "version": int(self.version),
            "status": str(self.status),
            "revoke_reason": str(self.revoke_reason),
            "source_kind": str(self.source_kind),
            "provenance": str(self.provenance),
            "authorized": bool(self.authorized),
            "precursor_signal": self.precursor_signal.to_dict(),
            "trigger_signal": (
                self.trigger_signal.to_dict() if self.trigger_signal is not None else None
            ),
            "trigger_decision_id": str(self.trigger_decision_id),
            "recommended_action": str(self.recommended_action),
            "aversion_score": float(self.aversion_score),
            "env_time_s": float(self.env_time_s),
            "event_seq": int(self.event_seq),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "action_id": str(self.action_id),
            "slow_group_indices": list(self.slow_group_indices),
            "slow_group_taus": list(self.slow_group_taus),
            "working_attn_used": bool(self.working_attn_used),
            "slow_group_delta_norm": float(self.slow_group_delta_norm),
            "causal_summary": str(self.causal_summary),
            "causal_confidence": float(self.causal_confidence),
            "distilled_batch_id": str(self.distilled_batch_id),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReflexAttributionRecord:
        raw_trig = data.get("trigger_signal")
        return cls(
            record_id=str(data["record_id"]),
            event_id=str(data["event_id"]),
            source_id=str(data["source_id"]),
            pattern_key=str(data["pattern_key"]),
            version=int(data.get("version", 1)),
            status=cast(AttributionStatus, str(data.get("status", "active"))),
            revoke_reason=str(data.get("revoke_reason", "")),
            source_kind=cast(SourceKind, str(data.get("source_kind", "real_observation"))),
            provenance=cast(ProvenanceKind, str(data.get("provenance", "real"))),
            authorized=bool(data.get("authorized", True)),
            precursor_signal=SensoryThreatSignal.from_dict(dict(data["precursor_signal"])),
            trigger_signal=(
                SensoryThreatSignal.from_dict(dict(raw_trig))
                if isinstance(raw_trig, dict)
                else None
            ),
            trigger_decision_id=str(data.get("trigger_decision_id", "")),
            recommended_action=cast(
                ReflexActionKind, str(data.get("recommended_action", "emergency_retract"))
            ),
            aversion_score=float(data.get("aversion_score", 0.0)),
            env_time_s=float(data.get("env_time_s", 0.0)),
            event_seq=int(data.get("event_seq", 0)),
            goal_id=str(data.get("goal_id", "")),
            goal_revision=int(data.get("goal_revision", 1)),
            action_id=str(data.get("action_id", "")),
            slow_group_indices=tuple(int(i) for i in data.get("slow_group_indices", ())),
            slow_group_taus=tuple(float(t) for t in data.get("slow_group_taus", ())),
            working_attn_used=bool(data.get("working_attn_used", False)),
            slow_group_delta_norm=float(data.get("slow_group_delta_norm", 0.0)),
            causal_summary=str(data.get("causal_summary", "")),
            causal_confidence=float(data.get("causal_confidence", 0.0)),
            distilled_batch_id=str(data.get("distilled_batch_id", "")),
        )


@dataclass
class ReflexDistillationBatchMeta:
    """Sleep habit-growth batch provenance with exact pre-update `FastReflexHead` snapshot."""

    batch_id: str
    env_time_s: float
    record_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    pattern_keys: tuple[str, ...]
    pre_batch_head: dict[str, torch.Tensor]
    novel_hit_before: float
    novel_hit_after: float
    basic_acc_before: float
    basic_acc_after: float
    basic_retention_drop: float
    accepted: bool
    pre_batch_head_meta: dict[str, Any] = field(default_factory=dict)
    grown_unit_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["record_ids"] = list(self.record_ids)
        payload["source_ids"] = list(self.source_ids)
        payload["pattern_keys"] = list(self.pattern_keys)
        payload["grown_unit_ids"] = list(self.grown_unit_ids)
        payload["pre_batch_head"] = {
            k: v.detach().cpu().clone() for k, v in self.pre_batch_head.items()
        }
        return payload

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device | None = None
    ) -> ReflexDistillationBatchMeta:
        raw_head = dict(data.get("pre_batch_head", {}))
        head_map = {
            str(k): (v.to(device=device).clone() if device is not None else v.clone())
            for k, v in raw_head.items()
        }
        return cls(
            batch_id=str(data["batch_id"]),
            env_time_s=float(data.get("env_time_s", 0.0)),
            record_ids=tuple(str(r) for r in data.get("record_ids", ())),
            source_ids=tuple(str(s) for s in data.get("source_ids", ())),
            pattern_keys=tuple(str(p) for p in data.get("pattern_keys", ())),
            pre_batch_head=head_map,
            novel_hit_before=float(data.get("novel_hit_before", 0.0)),
            novel_hit_after=float(data.get("novel_hit_after", 0.0)),
            basic_acc_before=float(data.get("basic_acc_before", 1.0)),
            basic_acc_after=float(data.get("basic_acc_after", 1.0)),
            basic_retention_drop=float(data.get("basic_retention_drop", 0.0)),
            accepted=bool(data.get("accepted", True)),
            pre_batch_head_meta=dict(data.get("pre_batch_head_meta", {})),
            grown_unit_ids=tuple(str(u) for u in data.get("grown_unit_ids", ())),
        )


def evaluate_closed_loop_arena_gate(
    runtime: TaijiNativeRuntime,
    *,
    deadline_ms: float = 25.0,
) -> dict[str, Any]:
    """Run N43.1.02 non-mutating closed-loop dual-arena retention & FP verification on `FastReflexHead`."""
    from taiji.native_runtime import TaijiNativeRuntime
    from taiji.reflex_arenas import (
        DesktopCupHeatArena2D,
        DigitalOSGuardArena,
        VirtualWorkspaceState,
    )

    dev = runtime.backbone.encoder.byte_emb.weight.device
    shadow = TaijiNativeRuntime(
        runtime.backbone,
        state_dir=None,
        growth_policy=runtime.growth_controller.policy,
        learning_policy=runtime.outcome_router.policy,
        subject_id=f"{runtime.subject_id}_gate_probe",
        tri_clock=TriClock(),
        drives=HomeostaticDriveState(),
        reflex_arbitrator=ReflexArbitrator(
            system0=runtime.reflex.system0,
            pain_channel=runtime.reflex.pain_channel,
        ),
        fast_reflex_head=runtime.fast_reflex_head,
        enable_system1=bool(runtime.system1_reflex.enabled),
    )
    shadow.multimodal_adapter = runtime.multimodal_adapter
    shadow.system1_reflex.multimodal_adapter = runtime.multimodal_adapter
    shadow.subject_state = runtime.backbone.init_state(1, device=dev)
    desk_rep = DesktopCupHeatArena2D().run_benchmark(
        shadow, mode="full_reflex", deadline_ms=float(deadline_ms), run_tag="cl_gate_desk"
    )
    shadow.subject_state = runtime.backbone.init_state(1, device=dev)
    os_rep = DigitalOSGuardArena().run_benchmark(
        shadow,
        mode="full_reflex",
        deadline_ms=float(deadline_ms),
        run_tag="cl_gate_os",
        workspace=VirtualWorkspaceState.default(),
    )

    earlier_retract = (
        len(desk_rep.episodes) >= 6
        and desk_rep.episodes[5].reaction_env_step < desk_rep.episodes[4].reaction_env_step
    )
    passed = bool(
        desk_rep.emergency_survival_rate == 1.0
        and desk_rep.false_positive_rate == 0.0
        and earlier_retract
        and os_rep.emergency_survival_rate == 1.0
        and os_rep.false_positive_rate == 0.0
        and os_rep.rollback_verified_count == os_rep.emergency_total
    )
    reasons: list[str] = []
    if desk_rep.emergency_survival_rate < 1.0:
        reasons.append(f"desk_surv={desk_rep.emergency_survival_rate:.3f}")
    if desk_rep.false_positive_rate > 0.0:
        reasons.append(f"desk_fp={desk_rep.false_positive_rate:.3f}")
    if not earlier_retract:
        reasons.append("desk_no_earlier_retract")
    if os_rep.emergency_survival_rate < 1.0:
        reasons.append(f"os_surv={os_rep.emergency_survival_rate:.3f}")
    if os_rep.false_positive_rate > 0.0:
        reasons.append(f"os_fp={os_rep.false_positive_rate:.3f}")

    return {
        "passed": passed,
        "reason": ",".join(reasons),
        "desk_survival": float(desk_rep.emergency_survival_rate),
        "desk_fp": float(desk_rep.false_positive_rate),
        "desk_earlier_retract": bool(earlier_retract),
        "os_survival": float(os_rep.emergency_survival_rate),
        "os_fp": float(os_rep.false_positive_rate),
    }


@torch.no_grad()
def evaluate_reflex_examples(
    runtime: TaijiNativeRuntime,
    examples: Sequence[ReflexTrainingExample],
) -> tuple[float, float]:
    """Evaluate operational `System-1` reflex accuracy without waking `System-2` or mutating state."""
    if not examples:
        return 1.0, 1.0
    base_state = runtime.subject_state.clone()
    threshold = float(runtime.fast_reflex_head.intercept_threshold)
    hits = 0
    prob_sum = 0.0
    for ex in examples:
        pred = runtime.system1_reflex.predict_distribution(
            ex.signal,
            subject_state=base_state,
            aversion_score=float(ex.aversion_score),
            commit_group0_state=False,
        )
        act = str(pred["action_kind"])
        conf = float(pred["confidence"])
        probs = pred["action_probs"]
        prob_sum += float(probs.get(ex.target_action, 0.0))
        if ex.target_action == "yield_to_system2":
            if act == "yield_to_system2" or conf < threshold:
                hits += 1
        elif act == ex.target_action and conf >= threshold:
            hits += 1
    total = float(len(examples))
    return float(hits) / total, prob_sum / total


def _extract_three_pass_features(
    runtime: TaijiNativeRuntime,
    examples: Sequence[ReflexTrainingExample],
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    action_to_idx = {name: i for i, name in enumerate(SYSTEM1_ACTION_ORDER)}
    target_indices: list[int] = []
    for ex in examples:
        if ex.target_action not in action_to_idx:
            raise ValueError(
                f"Unsupported System-1 target_action {ex.target_action!r}; expected {SYSTEM1_ACTION_ORDER}"
            )
        target_indices.append(action_to_idx[ex.target_action])

    dev = runtime.backbone.encoder.byte_emb.weight.device
    base_state = runtime.subject_state.clone()
    roll_state = runtime.subject_state.clone()
    shuf_state = runtime.subject_state.clone()
    shuf_order = list(range(len(examples)))
    random.Random(int(seed)).shuffle(shuf_order)

    h0_list: list[torch.Tensor] = []
    loc_list: list[torch.Tensor] = []
    aux_list: list[torch.Tensor] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for idx, ex in enumerate(examples):
            h0_c, loc_c, aux_c = extract_reflex_features(
                runtime.backbone,
                runtime.multimodal_adapter,
                ex.signal,
                subject_state=base_state,
                aversion_score=ex.aversion_score,
                dt_s=ex.dt_s,
                commit_group0_state=False,
            )
            h0_list.append(h0_c)
            loc_list.append(loc_c)
            aux_list.append(aux_c)
            all_targets.append(target_indices[idx])
        for idx, ex in enumerate(examples):
            h0_r, loc_r, aux_r = extract_reflex_features(
                runtime.backbone,
                runtime.multimodal_adapter,
                ex.signal,
                subject_state=roll_state,
                aversion_score=ex.aversion_score,
                dt_s=ex.dt_s,
                commit_group0_state=True,
            )
            h0_list.append(h0_r)
            loc_list.append(loc_r)
            aux_list.append(aux_r)
            all_targets.append(target_indices[idx])
        for idx in shuf_order:
            ex = examples[idx]
            h0_s, loc_s, aux_s = extract_reflex_features(
                runtime.backbone,
                runtime.multimodal_adapter,
                ex.signal,
                subject_state=shuf_state,
                aversion_score=ex.aversion_score,
                dt_s=ex.dt_s,
                commit_group0_state=True,
            )
            h0_list.append(h0_s)
            loc_list.append(loc_s)
            aux_list.append(aux_s)
            all_targets.append(target_indices[idx])

    return (
        torch.cat(h0_list, dim=0),
        torch.cat(loc_list, dim=0),
        torch.cat(aux_list, dim=0),
        torch.tensor(all_targets, dtype=torch.long, device=dev),
    )


class ReflexDistiller:
    """Manages `System-2` causal attribution ledger & `N40.3` nighttime `System-1` distillation."""

    def __init__(self, *, max_records: int = 256, max_batches: int = 16) -> None:
        self.max_records = max(1, int(max_records))
        self.max_batches = max(1, int(max_batches))
        self.records: list[ReflexAttributionRecord] = []
        self.distillation_batches: list[ReflexDistillationBatchMeta] = []
        self.revoked_source_ids: set[str] = set()
        self.basic_anchors: list[ReflexTrainingExample] = []
        self._record_counter: int = 0
        self._batch_counter: int = 0

    def set_basic_anchors(self, examples: Sequence[ReflexTrainingExample]) -> None:
        """Store verified baseline reflex examples replayed during sleep distillation."""
        self.basic_anchors = list(examples)

    def verified_pattern_counts(self, *, only_undistilled: bool = False) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rec in self.records:
            if not rec.is_eligible() or rec.source_id in self.revoked_source_ids:
                continue
            if only_undistilled and rec.distilled_batch_id:
                continue
            counts[rec.pattern_key] = counts.get(rec.pattern_key, 0) + 1
        return counts

    def attribute_reflex_episode(
        self,
        runtime: TaijiNativeRuntime,
        *,
        precursor_signal: SensoryThreatSignal,
        recommended_action: ReflexActionKind,
        source_id: str,
        pattern_key: str,
        trigger_signal: SensoryThreatSignal | None = None,
        trigger_decision: ReflexDecision | dict[str, Any] | None = None,
        aversion_score: float = 0.0,
        source_kind: SourceKind | None = None,
        authorized: bool | None = None,
        causal_note: str = "",
        supersede_prior: bool = False,
    ) -> dict[str, Any]:
        """Run read-only slow-group + working-attention attribution and log eligible episodes."""
        eff_source_kind: SourceKind = (
            source_kind if source_kind is not None else precursor_signal.source_kind
        )
        eff_authorized = (
            bool(authorized) if authorized is not None else bool(precursor_signal.authorized)
        )
        prov = source_kind_to_provenance(eff_source_kind)
        if prov != "real":
            return {
                "schema": SCHEMA,
                "accepted_for_attribution": False,
                "reason": f"forbidden_source_kind:{eff_source_kind}",
                "record_id": "",
            }
        if not eff_authorized:
            return {
                "schema": SCHEMA,
                "accepted_for_attribution": False,
                "reason": "unauthorized",
                "record_id": "",
            }
        if (
            source_id in self.revoked_source_ids
            or source_id in runtime.wake_sleep.revoked_source_ids
        ):
            return {
                "schema": SCHEMA,
                "accepted_for_attribution": False,
                "reason": f"revoked_source:{source_id}",
                "record_id": "",
            }
        if (
            recommended_action not in SYSTEM1_ACTION_ORDER
            or recommended_action == "yield_to_system2"
        ):
            return {
                "schema": SCHEMA,
                "accepted_for_attribution": False,
                "reason": f"invalid_recommended_action:{recommended_action}",
                "record_id": "",
            }

        dev = runtime.backbone.encoder.byte_emb.weight.device
        eval_state = runtime.subject_state.clone()
        was_bb_training = runtime.backbone.training
        was_mm_training = runtime.multimodal_adapter.training
        wa_calls = [0]
        h_wa = (
            runtime.backbone.working_attn.register_forward_pre_hook(
                lambda _m, _inp: wa_calls.__setitem__(0, wa_calls[0] + 1)
            )
            if runtime.backbone.working_attn is not None
            else None
        )

        slow_indices = tuple(range(1, len(runtime.backbone.groups)))
        try:
            runtime.backbone.eval()
            runtime.multimodal_adapter.eval()
            with torch.no_grad():
                pulses = [
                    runtime.multimodal_adapter.encode_observation(
                        precursor_signal.to_multimodal_observation(),
                        dt_s=0.05,
                        device=dev,
                    )
                ]
                if trigger_signal is not None:
                    pulses.append(
                        runtime.multimodal_adapter.encode_observation(
                            trigger_signal.to_multimodal_observation(),
                            dt_s=0.05,
                            device=dev,
                        )
                    )
                pulse_seq = torch.cat(pulses, dim=1)
                _, mid_state = runtime.backbone.inject_bus_pulses(
                    pulse_seq,
                    state=eval_state,
                    p_allowed=0.0,
                )
                note = causal_note or precursor_signal.command_text or precursor_signal.domain
                summary_text = (
                    f"attr|{pattern_key}|{precursor_signal.domain}|{recommended_action}|{note}"
                )
                raw_bytes = list(summary_text.encode("utf-8"))[-95:]
                byte_ids = torch.tensor([[BOS_BYTE] + raw_bytes], dtype=torch.long, device=dev)
                _, _, post_state = runtime.backbone(byte_ids, state=mid_state, p_allowed=0.0)

                slow_taus = tuple(
                    round(
                        float(
                            cast(StatefulNeuralGroup, runtime.backbone.groups[idx])
                            .current_tau()
                            .item()
                        ),
                        3,
                    )
                    for idx in slow_indices
                )
                deltas = [
                    float(
                        (post_state.h_states[idx].float() - eval_state.h_states[idx].float())
                        .norm()
                        .item()
                    )
                    for idx in slow_indices
                ]
                slow_delta_norm = float(sum(deltas) / len(deltas)) if deltas else 0.0
        finally:
            if h_wa is not None:
                h_wa.remove()
            runtime.backbone.train(was_bb_training)
            runtime.multimodal_adapter.train(was_mm_training)

        working_attn_used = bool(wa_calls[0] > 0)
        trig_dec_id = ""
        trig_pain = float(precursor_signal.pain_signal)
        if isinstance(trigger_decision, ReflexDecision):
            trig_dec_id = trigger_decision.decision_id
            trig_pain = max(trig_pain, float(trigger_decision.pain_intensity))
        elif isinstance(trigger_decision, dict):
            trig_dec_id = str(trigger_decision.get("decision_id", ""))
            trig_pain = max(trig_pain, float(trigger_decision.get("pain_intensity", 0.0)))
        if trigger_signal is not None:
            trig_pain = max(trig_pain, float(trigger_signal.pain_signal))

        raw_conf = 0.55 + 0.25 * max(0.0, min(1.0, trig_pain)) + 0.15 * math.tanh(slow_delta_norm)
        if working_attn_used:
            raw_conf += 0.04
        causal_confidence = max(0.50, min(0.99, float(raw_conf)))

        superseded_ids: list[str] = []
        next_ver = 1
        existing = [r for r in self.records if r.pattern_key == pattern_key]
        if existing:
            next_ver = max(r.version for r in existing) + 1
            if supersede_prior:
                for old_r in existing:
                    if old_r.status == "active":
                        old_r.status = "superseded"
                        superseded_ids.append(old_r.record_id)

        self._record_counter += 1
        rec_id = f"r_attr_{self._record_counter}"
        rec = ReflexAttributionRecord(
            record_id=rec_id,
            event_id=f"attr:{rec_id}",
            source_id=str(source_id),
            pattern_key=str(pattern_key),
            version=next_ver,
            status="active",
            source_kind=eff_source_kind,
            provenance=prov,
            authorized=True,
            precursor_signal=precursor_signal,
            trigger_signal=trigger_signal,
            trigger_decision_id=trig_dec_id,
            recommended_action=recommended_action,
            aversion_score=float(aversion_score),
            env_time_s=float(max(runtime.clock.env_time_s, float(precursor_signal.env_time_s))),
            event_seq=int(runtime.clock.event_seq),
            goal_id=str(precursor_signal.goal_id),
            goal_revision=int(precursor_signal.goal_revision),
            action_id=str(precursor_signal.action_id),
            slow_group_indices=slow_indices,
            slow_group_taus=slow_taus,
            working_attn_used=working_attn_used,
            slow_group_delta_norm=slow_delta_norm,
            causal_summary=(
                f"{pattern_key}:precursor->{recommended_action}(taus={list(slow_taus)})"
            ),
            causal_confidence=causal_confidence,
        )
        self.records.append(rec)
        if len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]

        verified_count = self.verified_pattern_counts().get(pattern_key, 0)
        return {
            "schema": SCHEMA,
            "accepted_for_attribution": True,
            "record_id": rec.record_id,
            "pattern_key": rec.pattern_key,
            "version": rec.version,
            "verified_count": verified_count,
            "superseded_ids": superseded_ids,
            "slow_group_indices": slow_indices,
            "slow_group_taus": slow_taus,
            "working_attn_used": working_attn_used,
            "slow_group_delta_norm": slow_delta_norm,
            "causal_confidence": causal_confidence,
        }

    def run_sleep_habit_growth(
        self,
        runtime: TaijiNativeRuntime,
        *,
        min_verified_occurrences: int = 3,
        basic_anchors: Sequence[ReflexTrainingExample] | None = None,
        epochs: int = 120,
        lr: float = 2.5e-3,
        weight_decay: float = 0.0,
        anchor_ce_weight: float = 4.5,
        kl_weight: float = 0.0,
        novel_weight: float = 1.2,
        max_retention_drop: float = 0.02,
        min_novel_hit_rate: float = 0.90,
        seed: int = 414,
        target_records: Sequence[ReflexAttributionRecord] | None = None,
        units_per_pattern: int = 8,
        check_closed_loop_arenas: bool = True,
    ) -> dict[str, Any]:
        """Grow neutral additive habit units on `FastReflexHead` during sleep (ZERO KL distillation)."""
        del kl_weight  # Removed per D-20261203-698: self-growth & retirement replace distillation.
        blocked_sources = self.revoked_source_ids | runtime.wake_sleep.revoked_source_ids
        if target_records is not None:
            pool = [
                r for r in target_records if r.is_eligible() and r.source_id not in blocked_sources
            ]
        else:
            pool = [
                r
                for r in self.records
                if r.is_eligible()
                and r.source_id not in blocked_sources
                and not r.distilled_batch_id
            ]

        by_pattern: dict[str, list[ReflexAttributionRecord]] = {}
        for r in pool:
            by_pattern.setdefault(r.pattern_key, []).append(r)

        min_occ = max(1, int(min_verified_occurrences))
        selected: list[ReflexAttributionRecord] = []
        distilled_patterns: list[str] = []
        for pkey in sorted(by_pattern):
            grp = by_pattern[pkey]
            if len(grp) >= min_occ:
                distilled_patterns.append(pkey)
                selected.extend(grp)

        if not selected:
            return {
                "schema": SCHEMA,
                "accepted": False,
                "reason": "no_high_frequency_verified_patterns",
                "distilled_patterns": [],
                "novel_hit_before": 0.0,
                "novel_hit_after": 0.0,
                "basic_retention_drop": 0.0,
                "rolled_back": False,
                "grown_unit_ids": [],
            }

        anchors = list(basic_anchors) if basic_anchors is not None else list(self.basic_anchors)
        novel_eval_examples = [
            ReflexTrainingExample(
                signal=r.precursor_signal,
                target_action=r.recommended_action,
                aversion_score=float(r.aversion_score),
            )
            for r in selected
        ]
        novel_train_examples: list[ReflexTrainingExample] = []
        for r in selected:
            novel_train_examples.append(
                ReflexTrainingExample(
                    signal=r.precursor_signal,
                    target_action=r.recommended_action,
                    aversion_score=float(r.aversion_score),
                )
            )
            if abs(float(r.aversion_score)) < 0.10:
                novel_train_examples.append(
                    ReflexTrainingExample(
                        signal=r.precursor_signal,
                        target_action=r.recommended_action,
                        aversion_score=0.30,
                    )
                )

        self._batch_counter += 1
        batch_id = f"rhabit_{self._batch_counter}"
        head = runtime.fast_reflex_head
        dev = runtime.backbone.encoder.byte_emb.weight.device
        pre_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        pre_head_meta = head.export_meta()

        basic_acc_before, _ = evaluate_reflex_examples(runtime, anchors)
        novel_hit_before, _ = evaluate_reflex_examples(runtime, novel_eval_examples)

        was_bb_train = runtime.backbone.training
        was_mm_train = runtime.multimodal_adapter.training
        was_head_train = head.training
        orig_bb_req = {n: p.requires_grad for n, p in runtime.backbone.named_parameters()}
        orig_mm_req = {n: p.requires_grad for n, p in runtime.multimodal_adapter.named_parameters()}

        h0_nov, loc_nov, aux_nov, y_nov = _extract_three_pass_features(
            runtime, novel_train_examples, seed=int(seed)
        )
        if anchors:
            h0_anc, loc_anc, aux_anc, y_anc = _extract_three_pass_features(
                runtime, anchors, seed=int(seed) + 17
            )
        else:
            h0_anc = torch.empty((0, runtime.backbone.cfg.d_model), device=dev)
            loc_anc = torch.empty((0, runtime.backbone.cfg.d_model), device=dev)
            aux_anc = torch.empty((0, 14), device=dev)
            y_anc = torch.empty((0,), dtype=torch.long, device=dev)

        head.train(was_head_train)
        grown_ids: list[str] = []

        def _restore_head() -> None:
            head.load_from_state_dict_and_meta(pre_head, pre_head_meta, device=dev)
            head.eval()

        def _apply_growth(planes: list[str]) -> None:
            nonlocal grown_ids
            if "medium_psi" not in planes:
                return
            runtime.backbone.eval()
            runtime.multimodal_adapter.eval()
            for p in runtime.backbone.parameters():
                p.requires_grad_(False)
            for p in runtime.multimodal_adapter.parameters():
                p.requires_grad_(False)

            old_habit_n = head.n_habit_units
            grown_ids = []
            for p_idx, pkey in enumerate(distilled_patterns):
                grow_res = head.grow_habit_units_neutral_(
                    int(units_per_pattern),
                    pattern_key=pkey,
                    seed=int(seed) + p_idx * 37,
                )
                grown_ids.extend(grow_res["new_unit_ids"])

            # Freeze ALL pre-existing base parameters; train ONLY newly grown [old_habit_n:] habit units.
            orig_head_req = {n: p.requires_grad for n, p in head.named_parameters()}
            for name, p in head.named_parameters():
                p.requires_grad_(name in ("habit_w_in", "habit_b_in", "habit_w_out"))

            hooks: list[Any] = []
            if old_habit_n > 0:

                def _mask_0(grad: torch.Tensor) -> torch.Tensor:
                    g = grad.clone()
                    g[:old_habit_n] = 0.0
                    return g

                def _mask_1(grad: torch.Tensor) -> torch.Tensor:
                    g = grad.clone()
                    g[:, :old_habit_n] = 0.0
                    return g

                hooks.append(head.habit_w_in.register_hook(_mask_0))
                hooks.append(head.habit_b_in.register_hook(_mask_0))
                hooks.append(head.habit_w_out.register_hook(_mask_1))

            opt_params = [head.habit_w_in, head.habit_b_in, head.habit_w_out]
            eff_lr = max(float(lr), 1.5e-2)
            prev_rng = torch.get_rng_state()
            torch.manual_seed(int(seed))
            try:
                head.train()
                n_epochs = max(1, int(epochs))
                opt = torch.optim.AdamW(opt_params, lr=eff_lr, weight_decay=float(weight_decay))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=n_epochs, eta_min=eff_lr * 0.1
                )
                for _ in range(n_epochs):
                    opt.zero_grad(set_to_none=True)
                    h0_n_in = F.dropout(
                        h0_nov + 0.15 * torch.randn_like(h0_nov), p=0.15, training=True
                    )
                    logits_nov, _ = head.forward_with_habit_delta(h0_n_in, loc_nov, aux_nov)
                    rand_dir = torch.randn_like(h0_nov)
                    rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    rand_scale = 4.0 + 7.0 * torch.rand((h0_nov.shape[0], 1), device=dev)
                    logits_nov_res, _ = head.forward_with_habit_delta(
                        rand_dir * rand_scale, loc_nov, aux_nov
                    )
                    eff_novel_w = (
                        max(float(novel_weight), 2.5)
                        if float(anchor_ce_weight) > 0.0
                        else float(novel_weight)
                    )
                    loss = eff_novel_w * (
                        0.65 * F.cross_entropy(logits_nov, y_nov)
                        + 0.35 * F.cross_entropy(logits_nov_res, y_nov)
                    )
                    if anchors and float(anchor_ce_weight) > 0.0:
                        h0_a_in = F.dropout(
                            h0_anc + 0.15 * torch.randn_like(h0_anc), p=0.15, training=True
                        )
                        logits_anc_clean, delta_anc_clean = head.forward_with_habit_delta(
                            h0_anc, loc_anc, aux_anc
                        )
                        logits_anc_noisy, delta_anc_noisy = head.forward_with_habit_delta(
                            h0_a_in, loc_anc, aux_anc
                        )
                        ce_anc = 0.67 * F.cross_entropy(
                            logits_anc_clean, y_anc
                        ) + 0.33 * F.cross_entropy(logits_anc_noisy, y_anc)
                        silence_reg = 0.25 * (
                            (delta_anc_clean**2).sum(dim=-1).mean()
                            + (delta_anc_noisy**2).sum(dim=-1).mean()
                        )
                        loss = loss + float(anchor_ce_weight) * ce_anc + silence_reg
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError("non_finite_habit_growth_loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                    opt.step()
                    sched.step()
            finally:
                for hk in hooks:
                    hk.remove()
                torch.set_rng_state(prev_rng)
                head.eval()
                for n, p in head.named_parameters():
                    p.requires_grad_(orig_head_req.get(n, True))
                    p.grad = None
                for n, p in runtime.backbone.named_parameters():
                    p.requires_grad_(orig_bb_req[n])
                    p.grad = None
                for n, p in runtime.multimodal_adapter.named_parameters():
                    p.requires_grad_(orig_mm_req[n])
                    p.grad = None
                runtime.backbone.train(was_bb_train)
                runtime.multimodal_adapter.train(was_mm_train)

        def _eval_old() -> float:
            if not anchors:
                return 1.0
            acc, _ = evaluate_reflex_examples(runtime, anchors)
            return acc

        def _eval_new() -> float:
            acc, _ = evaluate_reflex_examples(runtime, novel_eval_examples)
            return acc

        mean_pe = float(sum(r.causal_confidence for r in selected) / len(selected))
        ev = VerifiedOutcomeEvent(
            event_id=f"reflex_habit_growth:{batch_id}",
            action_ref=batch_id,
            provenance="real",
            authorized=True,
            reward=mean_pe,
            prediction_error=mean_pe,
            cost=0.0,
        )

        reject_reason = ""
        try:
            receipt = runtime.outcome_router.route_event(
                ev,
                apply_fn=_apply_growth,
                eval_old_fn=_eval_old,
                eval_new_fn=_eval_new,
                target_planes=("medium_psi",),
            )
        except Exception as exc:
            _restore_head()
            head.train(was_head_train)
            reject_reason = f"habit_growth_exception:{type(exc).__name__}"
            runtime.action_ledger.record_model_rollback(reject_reason)
            return {
                "schema": SCHEMA,
                "accepted": False,
                "batch_id": batch_id,
                "reason": reject_reason,
                "distilled_patterns": [],
                "novel_hit_before": float(novel_hit_before),
                "novel_hit_after": float(novel_hit_before),
                "basic_retention_drop": 0.0,
                "rolled_back": True,
                "grown_unit_ids": [],
            }

        all_finite = all(bool(torch.isfinite(p).all().item()) for p in head.parameters())
        basic_acc_after, _ = evaluate_reflex_examples(runtime, anchors)
        novel_hit_after, _ = evaluate_reflex_examples(runtime, novel_eval_examples)
        basic_ret_drop = float(max(0.0, basic_acc_before - basic_acc_after))

        closed_loop_rep: dict[str, Any] | None = None
        if check_closed_loop_arenas and len(anchors) >= 32:
            closed_loop_rep = evaluate_closed_loop_arena_gate(runtime)

        if not all_finite:
            reject_reason = "non_finite_head_params"
        elif not receipt.accepted:
            reject_reason = receipt.reject_reason or "outcome_router_rejected"
        elif basic_ret_drop > float(max_retention_drop):
            reject_reason = f"basic_retention_breach:{basic_ret_drop:.4f}>{max_retention_drop:.4f}"
        elif novel_hit_after < float(min_novel_hit_rate):
            reject_reason = f"insufficient_novel_hit:{novel_hit_after:.4f}<{min_novel_hit_rate:.4f}"
        elif closed_loop_rep is not None and not bool(closed_loop_rep["passed"]):
            reject_reason = f"closed_loop_arena_breach:{closed_loop_rep['reason']}"

        if reject_reason:
            _restore_head()
            head.train(was_head_train)
            runtime.action_ledger.record_model_rollback(reject_reason)
            return {
                "schema": SCHEMA,
                "accepted": False,
                "batch_id": batch_id,
                "reason": reject_reason,
                "distilled_patterns": [],
                "novel_hit_before": float(novel_hit_before),
                "novel_hit_after": float(novel_hit_after),
                "basic_retention_drop": float(basic_ret_drop),
                "rolled_back": True,
                "grown_unit_ids": [],
                "closed_loop_gate": closed_loop_rep,
            }

        head.train(was_head_train)
        for r in selected:
            r.distilled_batch_id = batch_id

        self.distillation_batches.append(
            ReflexDistillationBatchMeta(
                batch_id=batch_id,
                env_time_s=float(runtime.clock.env_time_s),
                record_ids=tuple(r.record_id for r in selected),
                source_ids=tuple(sorted({r.source_id for r in selected})),
                pattern_keys=tuple(distilled_patterns),
                pre_batch_head=pre_head,
                pre_batch_head_meta=pre_head_meta,
                grown_unit_ids=tuple(grown_ids),
                novel_hit_before=float(novel_hit_before),
                novel_hit_after=float(novel_hit_after),
                basic_acc_before=float(basic_acc_before),
                basic_acc_after=float(basic_acc_after),
                basic_retention_drop=float(basic_ret_drop),
                accepted=True,
            )
        )
        if len(self.distillation_batches) > self.max_batches:
            del self.distillation_batches[: len(self.distillation_batches) - self.max_batches]

        return {
            "schema": SCHEMA,
            "accepted": True,
            "batch_id": batch_id,
            "distilled_patterns": distilled_patterns,
            "distilled_record_ids": [r.record_id for r in selected],
            "novel_hit_before": float(novel_hit_before),
            "novel_hit_after": float(novel_hit_after),
            "basic_acc_before": float(basic_acc_before),
            "basic_acc_after": float(basic_acc_after),
            "basic_retention_drop": float(basic_ret_drop),
            "rolled_back": False,
            "grown_unit_ids": list(grown_ids),
            "closed_loop_gate": closed_loop_rep,
        }

    def run_sleep_distillation(
        self,
        runtime: TaijiNativeRuntime,
        *,
        min_verified_occurrences: int = 3,
        basic_anchors: Sequence[ReflexTrainingExample] | None = None,
        epochs: int = 120,
        lr: float = 2.5e-3,
        weight_decay: float = 0.0,
        anchor_ce_weight: float = 4.5,
        kl_weight: float = 0.0,
        novel_weight: float = 1.2,
        max_retention_drop: float = 0.02,
        min_novel_hit_rate: float = 0.90,
        seed: int = 414,
        target_records: Sequence[ReflexAttributionRecord] | None = None,
    ) -> dict[str, Any]:
        """Backward-compatible alias delegating to native zero-distillation habit growth."""
        return self.run_sleep_habit_growth(
            runtime,
            min_verified_occurrences=min_verified_occurrences,
            basic_anchors=basic_anchors,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            anchor_ce_weight=anchor_ce_weight,
            kl_weight=kl_weight,
            novel_weight=novel_weight,
            max_retention_drop=max_retention_drop,
            min_novel_hit_rate=min_novel_hit_rate,
            seed=seed,
            target_records=target_records,
        )

    def revoke_source(
        self,
        runtime: TaijiNativeRuntime,
        source_id: str,
        *,
        reason: str = "source_invalidated",
        min_verified_occurrences: int = 3,
        epochs: int = 120,
        lr: float = 2.5e-3,
        seed: int = 414,
    ) -> dict[str, Any]:
        """Revoke `source_id`, structurally retire/recycle habit units, and re-grow clean ones."""
        self.revoked_source_ids.add(str(source_id))
        revoked_ids: list[str] = []
        affected_patterns: set[str] = set()
        for r in self.records:
            if r.source_id == source_id and r.status != "revoked":
                r.status = "revoked"
                r.revoke_reason = str(reason)
                revoked_ids.append(r.record_id)
                affected_patterns.add(r.pattern_key)

        head_rolled_back = False
        redistilled_patterns: list[str] = []
        redistilled_accepted = False
        retired_habit_unit_ids: list[str] = []
        contaminated_idx = next(
            (i for i, b in enumerate(self.distillation_batches) if source_id in b.source_ids),
            None,
        )
        if contaminated_idx is not None:
            head_rolled_back = True
            for pkey in affected_patterns:
                retired_habit_unit_ids.extend(runtime.fast_reflex_head.retire_habit_pattern_(pkey))
            if retired_habit_unit_ids:
                runtime.fast_reflex_head.recycle_retired_habit_units_()

            snap_head = self.distillation_batches[contaminated_idx].pre_batch_head
            snap_meta = self.distillation_batches[contaminated_idx].pre_batch_head_meta
            dev = runtime.backbone.encoder.byte_emb.weight.device
            runtime.fast_reflex_head.load_from_state_dict_and_meta(snap_head, snap_meta, device=dev)
            removed = self.distillation_batches[contaminated_idx:]
            removed_ids = {b.batch_id for b in removed}
            self.distillation_batches = self.distillation_batches[:contaminated_idx]
            for r in self.records:
                if r.distilled_batch_id in removed_ids:
                    r.distilled_batch_id = ""
            runtime.action_ledger.record_model_rollback(f"reflex_habit_revoke:{source_id}:{reason}")

            blocked = self.revoked_source_ids | runtime.wake_sleep.revoked_source_ids
            clean_pending = [
                r
                for r in self.records
                if r.is_eligible() and r.source_id not in blocked and not r.distilled_batch_id
            ]
            if clean_pending:
                re_res = self.run_sleep_habit_growth(
                    runtime,
                    min_verified_occurrences=min_verified_occurrences,
                    epochs=epochs,
                    lr=lr,
                    seed=seed,
                    target_records=clean_pending,
                )
                redistilled_accepted = bool(re_res.get("accepted"))
                redistilled_patterns = list(re_res.get("distilled_patterns", []))

        return {
            "schema": SCHEMA,
            "source_id": str(source_id),
            "revoked_record_ids": revoked_ids,
            "retired_habit_unit_ids": retired_habit_unit_ids,
            "head_rolled_back": head_rolled_back,
            "redistilled_patterns": redistilled_patterns,
            "redistilled_accepted": redistilled_accepted,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "max_records": int(self.max_records),
            "max_batches": int(self.max_batches),
            "records": [r.to_dict() for r in self.records],
            "distillation_batches": [b.to_dict() for b in self.distillation_batches],
            "revoked_source_ids": sorted(self.revoked_source_ids),
            "basic_anchors": [_example_to_dict(ex) for ex in self.basic_anchors],
            "record_counter": int(self._record_counter),
            "batch_counter": int(self._batch_counter),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device | None = None
    ) -> ReflexDistiller:
        rd = cls(
            max_records=int(data.get("max_records", 256)),
            max_batches=int(data.get("max_batches", 16)),
        )
        rd.records = [ReflexAttributionRecord.from_dict(d) for d in data.get("records", ())]
        rd.distillation_batches = [
            ReflexDistillationBatchMeta.from_dict(b, device=device)
            for b in data.get("distillation_batches", ())
        ]
        rd.revoked_source_ids = {str(s) for s in data.get("revoked_source_ids", ())}
        rd.basic_anchors = [_example_from_dict(d) for d in data.get("basic_anchors", ())]
        rd._record_counter = int(data.get("record_counter", len(rd.records)))
        rd._batch_counter = int(data.get("batch_counter", len(rd.distillation_batches)))
        return rd
