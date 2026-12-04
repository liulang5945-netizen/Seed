"""Unified 态极 Native Cognitive Runtime (`taiji-native-runtime-v1`).

Wires the authoritative native modules into a single persistent, fail-closed,
crash-recoverable runtime without touching legacy closed-vocab bundles:
  * `TaijiNativeCognitiveBackbone` (pure UTF-8 byte-group dynamics, FP1 KKT, SVD birth, U2 §7 copy)
  * `NativeGrowthController` (pressure-triggered, pre-birth matured, shadow-verified growth)
  * `DynamicByteChunkEncoder` + `EntropyBoundaryChunker` (causal compute-allocation signal)
  * `ConditionalValueHead` (state x candidate Hadamard interaction + wait guards)
  * `ActionLifecycleLedger` (9-state fail-closed external action & 4-boundary crash recovery)
  * `OutcomeRouter` (5-plane isolation & provenance/authorization/retention gates)
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F

from taiji.action_lifecycle import ActionLifecycleLedger
from taiji.base_upgrade import (
    adjudicate_backbone_compatibility,
    upgrade_runtime_backbone,
)
from taiji.conditional_value import (
    ActionCandidate,
    ConditionalValueHead,
    DecisionTrace,
    TaskDecisionContext,
)
from taiji.development_learning import (
    SCHEMA as LEARNING_SCHEMA,
)
from taiji.development_learning import (
    LearningPermissionPolicy,
    LearningReceipt,
    OutcomeRouter,
    ProvenanceKind,
    VerifiedOutcomeEvent,
)
from taiji.dynamic_byte_chunker import (
    BOUNDARY_ROLE,
    DynamicByteChunkEncoder,
    DynamicByteVocab,
    EntropyBoundaryChunker,
)
from taiji.event_contract import (
    GoalRevisionState,
    SourceKind,
    TaijiEvent,
    TriClock,
    UncertaintyReading,
    source_kind_to_provenance,
    unmeasured_uncertainty,
)
from taiji.fast_reflex import (
    FastReflexHead,
    ReflexTrainingExample,
    System1FastReflexAdapter,
    train_fast_reflex_head,
)
from taiji.life_loop import (
    LifeMode,
    QueuedRuntimeEvent,
    StreamingGenerationSession,
    finalize_streaming_utf8,
    start_streaming_utf8,
    step_streaming_utf8,
)
from taiji.multimodal_adapter import (
    MultimodalObservation,
    MultimodalPulseAdapter,
    observation_to_event,
)
from taiji.native_cognitive_backbone import (
    BOS_BYTE,
    NATIVE_PRESETS,
    OUT_VOCAB,
    PAD_BYTE,
    NativeBackboneConfig,
    NativeSubjectState,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_growth_controller import (
    NativeGrowthController,
    NativeGrowthPolicy,
    load_growth_policy,
)
from taiji.native_homeostasis import HomeostaticDriveState, WakeupCondition
from taiji.native_working_attention import WorkingBufferCache
from taiji.reflex_distillation import ReflexDistiller
from taiji.reflex_system import (
    LatencyMetrics,
    PainPulse,
    ReflexActionKind,
    ReflexArbitrator,
    ReflexDecision,
    SensoryThreatSignal,
    System0CircuitBreaker,
    System0ThresholdConfig,
)
from taiji.subject_timeline import (
    SubjectCommitManifest,
    commit_subject_timeline,
    recover_subject_timeline,
)
from taiji.wake_sleep import WakeSleepConsolidator

SCHEMA = "taiji-native-runtime-v1"

_MEDIUM_PSI_PARAM_MARKERS: tuple[str, ...] = (
    "psi_u",
    "psi_v",
    "fast_",
    "byte_fast",
    "copy_head",
)


def _is_medium_psi_param(name: str) -> bool:
    return any(marker in name for marker in _MEDIUM_PSI_PARAM_MARKERS)


def _select_plane_parameters(
    backbone: TaijiNativeCognitiveBackbone,
    planes: Sequence[str],
    *,
    include_frozen: bool = False,
) -> list[tuple[str, torch.nn.Parameter]]:
    allow_medium = "medium_psi" in planes
    allow_slow = "slow_theta" in planes
    if not (allow_medium or allow_slow):
        return []
    selected: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in backbone.named_parameters():
        if not include_frozen and not param.requires_grad:
            continue
        is_medium = _is_medium_psi_param(name)
        if (is_medium and allow_medium) or ((not is_medium) and allow_slow):
            selected.append((name, param))
    return selected


def _encode_prompt_target(
    prompt: str,
    target: str,
    max_seq_bytes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_b = list(prompt.encode("utf-8"))
    target_b = list(target.encode("utf-8"))
    if not target_b:
        raise ValueError("feedback_target must encode to at least 1 UTF-8 byte")
    prefix = [BOS_BYTE] + prompt_b
    if len(target_b) > max_seq_bytes:
        target_b = target_b[:max_seq_bytes]
        prefix = [BOS_BYTE]
    elif len(prefix) + len(target_b) > max_seq_bytes + 1:
        keep_prefix = max(1, max_seq_bytes + 1 - len(target_b))
        prefix = prefix[-keep_prefix:]
    seq = prefix + target_b
    byte_ids = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    labels = torch.tensor(
        [[PAD_BYTE] * (len(prefix) - 1) + target_b], dtype=torch.long, device=device
    )
    return byte_ids, labels


@torch.no_grad()
def _score_prompt_target_neg_nll(
    backbone: TaijiNativeCognitiveBackbone,
    prompt: str,
    target: str,
    *,
    state: NativeSubjectState | None = None,
) -> float:
    dev = backbone.encoder.byte_emb.weight.device
    byte_ids, labels = _encode_prompt_target(prompt, target, backbone.cfg.max_seq_bytes, dev)
    was_training = backbone.training
    backbone.eval()
    try:
        eval_state = state.clone() if state is not None else backbone.init_state(1, device=dev)
        _, loss, _ = backbone(byte_ids, state=eval_state, labels=labels, p_allowed=0.0)
        assert loss is not None
        return -float(loss.item())
    finally:
        backbone.train(was_training)


@torch.no_grad()
def _score_retention_pairs(
    backbone: TaijiNativeCognitiveBackbone,
    retention_pairs: Sequence[tuple[str, str]],
    *,
    state: NativeSubjectState | None = None,
) -> float:
    if not retention_pairs:
        return 0.0
    scores = [
        _score_prompt_target_neg_nll(backbone, prompt, target, state=state)
        for prompt, target in retention_pairs
    ]
    return float(sum(scores) / len(scores))


def _apply_capsule_meta_to_backbone(
    backbone: TaijiNativeCognitiveBackbone, meta: dict[str, Any]
) -> None:
    dv = meta.get("dynamic_vocab")
    if isinstance(dv, dict):
        backbone.encoder.dynamic_vocab = DynamicByteVocab.from_dict(dv)
    saved_ids = meta.get("unit_ids")
    if isinstance(saved_ids, list):
        for grp_m, ids in zip(backbone.groups, saved_ids, strict=True):
            cast(StatefulNeuralGroup, grp_m).unit_ids = list(ids)
    saved_branches = meta.get("unit_branches")
    if isinstance(saved_branches, list):
        for grp_m, brs in zip(backbone.groups, saved_branches, strict=True):
            cast(StatefulNeuralGroup, grp_m).unit_branches = list(brs)
    saved_retired = meta.get("retired_unit_ids")
    if isinstance(saved_retired, list):
        for grp_m, rids in zip(backbone.groups, saved_retired, strict=True):
            cast(StatefulNeuralGroup, grp_m).retired_unit_ids = list(rids)


def _load_backbone_from_training_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> tuple[TaijiNativeCognitiveBackbone, dict[str, Any]]:
    """Load either an N38 `.pt` training checkpoint or a native `capsule` onto `device`."""
    resolved_path = Path(ckpt_path)
    payload = torch.load(resolved_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")

    if "capsule" in payload and "model" not in payload:
        backbone = TaijiNativeCognitiveBackbone.from_capsule(payload["capsule"])
        backbone = backbone.to(device)
        backbone.eval()
        meta: dict[str, Any] = {
            "checkpoint_path": str(resolved_path.resolve()),
            "format": "capsule",
            "opt_step": 0,
            "bytes_seen": 0,
            "best_val_loss": 0.0,
            "preset": "",
            "params": backbone.count_parameters(),
            "growth_events": len(backbone.growth_lineage),
        }
        return backbone, meta

    if "model" not in payload:
        raise ValueError(f"Unsupported backbone checkpoint format: {resolved_path}")

    if isinstance(payload.get("cfg"), dict):
        cfg = NativeBackboneConfig.from_dict(payload["cfg"])
    else:
        preset_name = str(payload.get("preset", "native_byte_mid"))
        cfg = NATIVE_PRESETS[preset_name]

    backbone = TaijiNativeCognitiveBackbone(cfg)
    capsule_meta = payload.get("capsule_meta")
    if isinstance(capsule_meta, dict):
        for _ in range(int(capsule_meta.get("n_residual", 0))):
            backbone.grow_group_neutral_()
        _apply_capsule_meta_to_backbone(backbone, capsule_meta)

    state_dict = payload["model"]
    macro_w = state_dict.get("encoder.macro_delta")
    if isinstance(macro_w, torch.Tensor) and macro_w.shape != backbone.encoder.macro_delta.shape:
        backbone.encoder.macro_delta = torch.nn.Parameter(torch.zeros_like(macro_w))
    backbone.load_state_dict(state_dict, strict=True)
    backbone.growth_lineage = list(payload.get("growth_lineage", []))
    backbone = backbone.to(device)
    backbone.eval()
    meta = {
        "checkpoint_path": str(resolved_path.resolve()),
        "format": "training_pt",
        "opt_step": int(payload.get("opt_step", 0)),
        "bytes_seen": int(payload.get("bytes_seen", 0)),
        "best_val_loss": float(payload.get("best_val_loss", 0.0)),
        "preset": str(payload.get("preset", "")),
        "params": backbone.count_parameters(),
        "growth_events": len(backbone.growth_lineage),
    }
    return backbone, meta


class TaijiNativeRuntime:
    """Unified persistent runtime over `TaijiNativeCognitiveBackbone` and governance planes."""

    def __init__(
        self,
        backbone: TaijiNativeCognitiveBackbone,
        *,
        state_dir: str | Path | None = None,
        growth_policy: NativeGrowthPolicy | None = None,
        learning_policy: LearningPermissionPolicy | None = None,
        boundary_entropy_threshold: float = 2.0,
        subject_id: str = "taiji-subject-0",
        logical_tick: int = 0,
        tri_clock: TriClock | None = None,
        drives: HomeostaticDriveState | None = None,
        goals: dict[str, GoalRevisionState] | None = None,
        wakeups: dict[str, WakeupCondition] | None = None,
        backbone_checkpoint_meta: dict[str, Any] | None = None,
        max_episodic_records: int = 256,
        episodic_buffer: Sequence[dict[str, Any]] | None = None,
        life_history: Sequence[dict[str, Any]] | None = None,
        self_expression_log: Sequence[dict[str, Any]] | None = None,
        max_life_history: int = 256,
        wake_sleep: WakeSleepConsolidator | None = None,
        commit_id: int = 0,
        reflex_arbitrator: ReflexArbitrator | None = None,
        system0_config: System0ThresholdConfig | None = None,
        fast_reflex_head: FastReflexHead | None = None,
        enable_system1: bool = True,
        reflex_distiller: ReflexDistiller | None = None,
    ) -> None:
        self.backbone = backbone
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.subject_id = str(subject_id)
        self.clock: TriClock = (
            tri_clock if tri_clock is not None else TriClock(neural_step=int(logical_tick))
        )
        self.drives: HomeostaticDriveState = (
            drives
            if drives is not None
            else HomeostaticDriveState(
                last_env_time_s=self.clock.env_time_s,
                last_neural_step=self.clock.neural_step,
            )
        )
        self.goals: dict[str, GoalRevisionState] = dict(goals or {})
        self.wakeups: dict[str, WakeupCondition] = dict(wakeups or {})
        self.backbone_checkpoint_meta: dict[str, Any] = dict(backbone_checkpoint_meta or {})
        self.subject_state: NativeSubjectState = backbone.init_state(1)
        self.growth_controller = NativeGrowthController(growth_policy or NativeGrowthPolicy())
        self.chunk_encoder = DynamicByteChunkEncoder(
            backbone.cfg.d_model, backbone.cfg.byte_emb_dim
        )
        self.chunker = EntropyBoundaryChunker(entropy_threshold=boundary_entropy_threshold)
        dev = backbone.encoder.byte_emb.weight.device
        self._device_str: str = str(dev)
        self.value_head = ConditionalValueHead(
            state_dim=backbone.cfg.d_model, action_dim=backbone.cfg.d_model
        ).to(dev)
        self.multimodal_adapter = MultimodalPulseAdapter(d_model=backbone.cfg.d_model).to(dev)
        ledger_path = (
            (self.state_dir / "action_ledger.json") if self.state_dir is not None else None
        )
        self.action_ledger = (
            ActionLifecycleLedger.open(ledger_path)
            if ledger_path is not None and ledger_path.exists()
            else ActionLifecycleLedger(ledger_path)
        )
        self.outcome_router = OutcomeRouter(learning_policy)
        self.completed_action_learning_ids: set[str] = set()
        self.max_episodic_records = max(1, int(max_episodic_records))
        self.episodic_buffer: list[dict[str, Any]] = [dict(r) for r in (episodic_buffer or ())][
            -self.max_episodic_records :
        ]
        self.max_life_history = max(1, int(max_life_history))
        self.life_history: list[dict[str, Any]] = [dict(r) for r in (life_history or ())][
            -self.max_life_history :
        ]
        self.self_expression_log: list[dict[str, Any]] = [
            dict(r) for r in (self_expression_log or ())
        ][-self.max_life_history :]
        self._event_queue: list[QueuedRuntimeEvent] = []
        self._active_stream: StreamingGenerationSession | None = None
        self._stream_counter: int = 0
        self.wake_sleep: WakeSleepConsolidator = (
            wake_sleep
            if wake_sleep is not None
            else WakeSleepConsolidator(max_records=self.max_episodic_records)
        )
        self.commit_id: int = int(commit_id)
        self.fast_reflex_head: FastReflexHead = (
            fast_reflex_head.to(dev)
            if fast_reflex_head is not None
            else FastReflexHead(d_model=backbone.cfg.d_model).to(dev)
        )
        self.system1_reflex = System1FastReflexAdapter(
            self.backbone,
            self.multimodal_adapter,
            self.fast_reflex_head,
            enabled=enable_system1,
        )
        self.reflex: ReflexArbitrator = (
            reflex_arbitrator
            if reflex_arbitrator is not None
            else ReflexArbitrator(
                System0CircuitBreaker(system0_config),
                system1_handler=self.system1_reflex,
            )
        )
        if self.reflex.system1_handler is None:
            self.reflex.system1_handler = self.system1_reflex
        self.reflex_distiller: ReflexDistiller = (
            reflex_distiller
            if reflex_distiller is not None
            else ReflexDistiller(max_records=self.max_episodic_records)
        )

    @classmethod
    def from_preset(
        cls,
        cfg: NativeBackboneConfig,
        *,
        state_dir: str | Path | None = None,
        growth_policy: NativeGrowthPolicy | None = None,
        learning_policy: LearningPermissionPolicy | None = None,
        subject_id: str = "taiji-subject-0",
    ) -> TaijiNativeRuntime:
        return cls(
            TaijiNativeCognitiveBackbone(cfg),
            state_dir=state_dir,
            growth_policy=growth_policy,
            learning_policy=learning_policy,
            subject_id=subject_id,
        )

    @classmethod
    def from_backbone_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        state_dir: str | Path | None = None,
        growth_policy: NativeGrowthPolicy | None = None,
        growth_policy_path: str | Path | None = None,
        learning_policy: LearningPermissionPolicy | None = None,
        device: torch.device | str = "cpu",
        subject_id: str = "taiji-subject-0",
    ) -> TaijiNativeRuntime:
        """Boot persistent `TaijiNativeRuntime` directly from a grown `v4` `.pt` checkpoint."""
        dev = torch.device(device)
        backbone, ckpt_meta = _load_backbone_from_training_checkpoint(Path(ckpt_path), device=dev)
        resolved_policy = growth_policy
        if resolved_policy is None and growth_policy_path is not None:
            resolved_policy = load_growth_policy(Path(growth_policy_path))
        return cls(
            backbone,
            state_dir=state_dir,
            growth_policy=resolved_policy,
            learning_policy=learning_policy,
            subject_id=subject_id,
            logical_tick=0,
            backbone_checkpoint_meta=ckpt_meta,
        )

    def adjudicate_backbone_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Inspect compatibility of a candidate `v4` checkpoint without modifying live state."""
        target_dev = (
            torch.device(device)
            if device is not None
            else self.backbone.encoder.byte_emb.weight.device
        )
        new_backbone, ckpt_meta = _load_backbone_from_training_checkpoint(
            Path(ckpt_path), device=target_dev
        )
        report = adjudicate_backbone_compatibility(self, new_backbone, ckpt_meta)
        return report.to_dict()

    def hot_swap_backbone_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        preserve_subject_state: bool = True,
        device: torch.device | str | None = None,
        reapply_online_learning: bool = True,
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        adapt_reflex_head: bool = True,
        reflex_epochs: int = 260,
        reflex_lr: float = 6e-3,
        reflex_seed: int = 421,
        redistill_reflexes: bool = True,
        distill_epochs: int = 200,
        value_calibration_fn: Callable[[TaijiNativeRuntime], dict[str, Any]] | None = None,
        candidate_verify_fn: (
            Callable[[TaijiNativeRuntime], tuple[bool, dict[str, Any]]] | None
        ) = None,
        optimizer: torch.optim.Optimizer | None = None,
        adapt_lr: float = 4e-4,
        adapt_steps: int = 8,
    ) -> dict[str, Any]:
        """Swap in a newer `v4` checkpoint via R1 compatibility checks & shadow verification."""
        target_dev = (
            torch.device(device)
            if device is not None
            else self.backbone.encoder.byte_emb.weight.device
        )
        new_backbone, ckpt_meta = _load_backbone_from_training_checkpoint(
            Path(ckpt_path), device=target_dev
        )
        receipt = upgrade_runtime_backbone(
            self,
            new_backbone,
            ckpt_meta,
            preserve_subject_state=preserve_subject_state,
            reapply_online_learning=reapply_online_learning,
            retention_pairs=retention_pairs,
            adapt_reflex_head=adapt_reflex_head,
            reflex_epochs=reflex_epochs,
            reflex_lr=reflex_lr,
            reflex_seed=reflex_seed,
            redistill_reflexes=redistill_reflexes,
            distill_epochs=distill_epochs,
            value_calibration_fn=value_calibration_fn,
            candidate_verify_fn=candidate_verify_fn,
            optimizer=optimizer,
            adapt_lr=adapt_lr,
            adapt_steps=adapt_steps,
        )
        out = receipt.to_dict()
        out["schema"] = SCHEMA
        out["preserve_subject_state"] = bool(preserve_subject_state)
        return out

    @torch.no_grad()
    def _prompt_entropy_stats(self, prompt: str) -> dict[str, Any]:
        raw = list(prompt.encode("utf-8")) or [BOS_BYTE]
        dev = self.backbone.encoder.byte_emb.weight.device
        x = torch.tensor([raw[-self.backbone.cfg.max_seq_bytes :]], dtype=torch.long, device=dev)
        self.backbone.eval()
        logits, _, _ = self.backbone(x, state=self.subject_state, p_allowed=0.0)
        probs = F.softmax(logits[0].float(), dim=-1).clamp(min=1e-9)
        ent = -(probs * probs.log()).sum(dim=-1)
        spans = self.chunker.segment([float(v) for v in ent.tolist()])
        lengths = [end - start for start, end in spans]
        return {
            "boundary_role": BOUNDARY_ROLE,
            "n_bytes": len(raw),
            "n_chunks": len(spans),
            "mean_chunk_len": round(sum(lengths) / max(1, len(lengths)), 3),
            "boundary_ratio": round(len(spans) / max(1, len(raw)), 4),
            "mean_entropy_nats": float(ent.mean().item()),
        }

    @torch.no_grad()
    def observe_and_respond(
        self,
        prompt: str,
        *,
        experience_records: Sequence[bytes | str] | None = None,
        max_new_bytes: int = 64,
        temperature: float = 0.8,
        revoked_indices: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Run native UTF-8 rollout with causal chunk diagnostics and optional U2 §7 copy head."""
        boundary_stats = self._prompt_entropy_stats(prompt)
        copy_meta: dict[str, Any] | None = None
        if experience_records:
            text, next_state, copy_meta = self.backbone.generate_utf8_with_records(
                prompt,
                experience_records,
                max_new_bytes=max_new_bytes,
                state=self.subject_state,
                temperature=temperature,
                revoked_indices=revoked_indices,
            )
            used_copy = True
        else:
            text, next_state = self.backbone.generate_utf8(
                prompt,
                max_new_bytes=max_new_bytes,
                state=self.subject_state,
                temperature=temperature,
            )
            used_copy = False
        self.subject_state = next_state.detach()
        self.logical_tick += 1
        self._sync_drives_interaction(
            prediction_error=float(boundary_stats["mean_entropy_nats"]) / math.log(OUT_VOCAB),
            neural_cost=0.04,
        )
        return {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "logical_tick": self.logical_tick,
            "text": text,
            "used_copy_head": used_copy,
            "copy_meta": copy_meta,
            "boundary_stats": boundary_stats,
            "topology": self.backbone.topology_summary(),
        }

    def unresolved_action_ids(self) -> list[str]:
        """Return sorted action IDs that have not reached a terminal settled/rejected state."""
        active_states = {"proposed", "prepared", "dispatched", "unknown", "observed"}
        return sorted(
            aid for aid, rec in self.action_ledger.records.items() if rec.state in active_states
        )

    def _sync_drives_interaction(
        self,
        *,
        prediction_error: float | None = None,
        neural_cost: float = 0.0,
        action_cost: float = 0.0,
        fmem_saturation: float | None = None,
    ) -> HomeostaticDriveState:
        fmem_sat = (
            float(fmem_saturation)
            if fmem_saturation is not None
            else HomeostaticDriveState.compute_fmem_saturation(
                self.subject_state.fast_memories, self.backbone.cfg.fast_radius
            )
        )
        return self.drives.update_from_interaction(
            prediction_error=prediction_error,
            fmem_saturation=fmem_sat,
            unresolved_count=len(self.unresolved_action_ids()),
            neural_cost=neural_cost,
            action_cost=action_cost,
            env_time_s=self.clock.env_time_s,
            neural_step=self.clock.neural_step,
        )

    def upsert_goal(self, goal: GoalRevisionState) -> GoalRevisionState:
        self.goals[goal.goal_id] = goal
        return goal

    def active_goals(self) -> list[GoalRevisionState]:
        return [g for g in self.goals.values() if g.active and not g.completed and not g.cancelled]

    def register_wakeup(self, wakeup: WakeupCondition) -> WakeupCondition:
        self.wakeups[wakeup.wakeup_id] = wakeup
        return wakeup

    def cancel_wakeup(self, wakeup_id: str) -> bool:
        return self.wakeups.pop(wakeup_id, None) is not None

    def check_triggered_wakeups(self) -> list[WakeupCondition]:
        unresolved = set(self.unresolved_action_ids())
        return [
            w
            for w in self.wakeups.values()
            if w.is_triggered(self.clock, self.drives, unresolved_action_ids=unresolved)
        ]

    def rest_or_wait(self, dt_env_s: float, *, is_sleep: bool = False) -> dict[str, Any]:
        """Advance environment time while resting/waiting without advancing neural steps."""
        dt = max(0.0, float(dt_env_s))
        self.clock.advance_env_time(self.clock.env_time_s + dt)
        fmem_sat = HomeostaticDriveState.compute_fmem_saturation(
            self.subject_state.fast_memories, self.backbone.cfg.fast_radius
        )
        unresolved = self.unresolved_action_ids()
        self.drives.update_from_wait_or_rest(
            dt_env_s=dt,
            fmem_saturation=fmem_sat,
            unresolved_count=len(unresolved),
            is_sleep=is_sleep,
            env_time_s=self.clock.env_time_s,
            neural_step=self.clock.neural_step,
        )
        triggered = self.check_triggered_wakeups()
        return {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "is_sleep": bool(is_sleep),
            "clock": self.clock.to_dict(),
            "drives": self.drives.to_dict(),
            "triggered_wakeups": [w.wakeup_id for w in triggered],
            "tendencies": self.drives.compute_activity_tendencies(
                has_active_goal=bool(self.active_goals()),
                has_unresolved_action=bool(unresolved),
            ),
        }

    def enqueue_event(
        self,
        event: TaijiEvent,
        *,
        multimodal_obs: MultimodalObservation | None = None,
        goal_update: GoalRevisionState | None = None,
        receipt_data: dict[str, Any] | None = None,
        text_prompt: str | None = None,
        threat_signal: SensoryThreatSignal | None = None,
    ) -> None:
        """Queue an incoming event envelope for single-writer processing in `advance_life_tick`."""
        self._event_queue.append(
            QueuedRuntimeEvent(
                event=event,
                multimodal_obs=multimodal_obs,
                goal_update=goal_update,
                receipt_data=dict(receipt_data) if receipt_data is not None else None,
                text_prompt=text_prompt,
                threat_signal=threat_signal,
                enqueued_ns=(time.perf_counter_ns() if threat_signal is not None else None),
            )
        )

    def start_streaming_response(
        self,
        prompt: str,
        *,
        goal_id: str = "",
        goal_revision: int = 1,
        max_new_bytes: int = 48,
        temperature: float = 0.5,
        seed: int | None = None,
    ) -> StreamingGenerationSession:
        """Start an interruptible streaming response without re-prefilling across chunks."""
        self._stream_counter += 1
        session = start_streaming_utf8(
            self.backbone,
            prompt,
            state=self.subject_state,
            session_id=f"stream_{self._stream_counter}",
            goal_id=goal_id,
            goal_revision=goal_revision,
            max_new_bytes=max_new_bytes,
            temperature=temperature,
            p_allowed=0.0,
            seed=seed,
        )
        self._active_stream = session
        return session

    def cancel_active_stream(
        self,
        reason: str = "goal_cancelled_or_superseded",
        *,
        flush_backbone: bool = True,
        deferred_releases: list[Any] | None = None,
    ) -> bool:
        """Interrupt active streaming session cleanly at chunk boundary (`flush_backbone=False` avoids slow pass)."""
        session = self._active_stream
        if session is None:
            return False
        session.cancelled = True
        session.done = True
        session.cancelled_reason = str(reason)
        if flush_backbone:
            self.subject_state = finalize_streaming_utf8(self.backbone, session)
        else:
            if deferred_releases is not None:
                deferred_releases.append(session)
                deferred_releases.append(self.subject_state)
            self.subject_state = session.run_state
        self._active_stream = None
        return True

    def set_system1_enabled(self, enabled: bool) -> None:
        """Enable or disable the `System-1` subconscious fast reflex bypass."""
        self.system1_reflex.enabled = bool(enabled)

    def train_system1_reflex(
        self,
        examples: Sequence[ReflexTrainingExample],
        *,
        epochs: int = 40,
        lr: float = 5e-3,
        weight_decay: float = 5e-3,
        seed: int = 412,
        register_as_anchors: bool = True,
    ) -> dict[str, Any]:
        """Train ONLY `fast_reflex_head` with frozen `v4` backbone weights."""
        summary = train_fast_reflex_head(
            self,
            examples,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        if register_as_anchors:
            self.reflex_distiller.set_basic_anchors(examples)
        return summary

    def attribute_reflex_episode(
        self,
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
        """Run read-only `System-2` slow-group (`1..N-1`) + `working_attn` causal attribution."""
        return self.reflex_distiller.attribute_reflex_episode(
            self,
            precursor_signal=precursor_signal,
            recommended_action=recommended_action,
            source_id=source_id,
            pattern_key=pattern_key,
            trigger_signal=trigger_signal,
            trigger_decision=trigger_decision,
            aversion_score=aversion_score,
            source_kind=source_kind,
            authorized=authorized,
            causal_note=causal_note,
            supersede_prior=supersede_prior,
        )

    def sleep_grow_reflex_habits(
        self,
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
        check_closed_loop_arenas: bool = True,
    ) -> dict[str, Any]:
        """Grow neutral habit units on `System-1` `FastReflexHead` during sleep (ZERO KL distillation)."""
        return self.reflex_distiller.run_sleep_habit_growth(
            self,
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
            check_closed_loop_arenas=check_closed_loop_arenas,
        )

    def sleep_distill_reflexes(
        self,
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
    ) -> dict[str, Any]:
        """Backward-compatible alias delegating to zero-KL native sleep habit growth."""
        return self.sleep_grow_reflex_habits(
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
        )

    def prune_weak_reflex_units(
        self,
        *,
        max_retention_drop: float = 0.02,
        weak_ratio: float = 0.50,
        quantile: float = 0.10,
        min_base_units: int = 16,
        max_prune_base: int = 16,
        max_prune_habit: int = 8,
        include_base: bool = True,
        include_habits: bool = True,
        check_closed_loop_arenas: bool = True,
        seed: int = 441,
    ) -> dict[str, Any]:
        """Shadow-verified unified utility pruning across ALL `FastReflexHead` base + habit units."""
        from taiji.reflex_arenas import build_dual_arena_training_examples
        from taiji.reflex_distillation import (
            _extract_three_pass_features,
            evaluate_closed_loop_arena_gate,
            evaluate_reflex_examples,
        )

        anchors = (
            list(self.reflex_distiller.basic_anchors)
            if self.reflex_distiller.basic_anchors
            else build_dual_arena_training_examples()
        )
        blocked = self.reflex_distiller.revoked_source_ids | self.wake_sleep.revoked_source_ids
        consolidated_nov = [
            ReflexTrainingExample(
                signal=r.precursor_signal,
                target_action=r.recommended_action,
                aversion_score=max(0.30, float(r.aversion_score)),
            )
            for r in self.reflex_distiller.records
            if r.is_eligible() and r.source_id not in blocked and bool(r.distilled_batch_id)
        ]
        eval_examples = anchors + consolidated_nov
        h0_probe, loc_probe, aux_probe, _ = _extract_three_pass_features(
            self, eval_examples, seed=int(seed)
        )

        head = self.fast_reflex_head
        dev = self.backbone.encoder.byte_emb.weight.device
        pre_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        pre_meta = head.export_meta()

        res = head.prune_weak_units_shadow_(
            h0_probe,
            loc_probe,
            aux_probe,
            eval_fn=lambda _h: evaluate_reflex_examples(self, eval_examples)[0],
            max_retention_drop=float(max_retention_drop),
            weak_ratio=float(weak_ratio),
            quantile=float(quantile),
            min_base_units=int(min_base_units),
            max_prune_base=int(max_prune_base),
            max_prune_habit=int(max_prune_habit),
            include_base=bool(include_base),
            include_habits=bool(include_habits),
        )
        if not bool(res.get("accepted")):
            if bool(res.get("rolled_back")):
                self.action_ledger.record_model_rollback("reflex_prune_static_retention_breach")
            return res

        cl_rep: dict[str, Any] | None = None
        if check_closed_loop_arenas and len(anchors) >= 32:
            cl_rep = evaluate_closed_loop_arena_gate(self)
            if not bool(cl_rep.get("passed")):
                head.load_from_state_dict_and_meta(pre_sd, pre_meta, device=dev)
                self.action_ledger.record_model_rollback("reflex_prune_closed_loop_gate_failed")
                res["accepted"] = False
                res["rolled_back"] = True
                res["reason"] = "closed_loop_arena_gate_failed"
                res["after_base_units"] = head.n_base_units
                res["after_habit_units"] = head.n_habit_units
                res["retired_base_unit_ids"] = []
                res["retired_habit_unit_ids"] = []
        res["closed_loop_gate"] = cl_rep
        return res

    def evaluate_reflex(
        self,
        signal: SensoryThreatSignal,
        *,
        enqueued_ns: int | None = None,
        advance_clock: bool = True,
        record_ledger_on_cutoff: bool = True,
        write_pain_pulse: bool = True,
        sync_drives: bool = True,
        allow_system1: bool = True,
        intent_digest: str = "",
        belief_revision: int = 1,
    ) -> ReflexDecision:
        """Arbitrate across System-0 (<1ms hard cutoff + pain pulse), System-1 slot, and System-2."""
        t_start = time.perf_counter_ns()
        queue_wait_ms = max(0.0, (t_start - enqueued_ns) / 1e6) if enqueued_ns is not None else 0.0
        dev_str = self._device_str
        triggered, action_kind, reasons, pain_intensity = self.reflex.system0.evaluate(signal)

        if triggered:
            deferred_releases: list[Any] = []
            stream_cancelled = self.cancel_active_stream(
                reason=f"system0_cutoff:{reasons[0]}",
                flush_backbone=False,
                deferred_releases=deferred_releases,
            )
            t_cutoff = time.perf_counter_ns()
            cutoff_latency_ms = queue_wait_ms + (t_cutoff - t_start) / 1e6
            deferred_releases.clear()

            event_id = f"s0:{signal.signal_id}"
            if advance_clock:
                ev = TaijiEvent(
                    event_id=event_id,
                    event_seq=self.clock.event_seq + 1,
                    event_kind="reflex_trigger",
                    source_kind=signal.source_kind,
                    env_time_s=max(self.clock.env_time_s, float(signal.env_time_s)),
                    clock_domain=signal.clock_domain,
                    authorized=bool(signal.authorized),
                    goal_id=signal.goal_id,
                    goal_revision=int(signal.goal_revision),
                    action_ref=signal.action_id,
                    learning_planes=("state", "episodic", "fast_f"),
                    payload={"tier": "system_0", "reasons": list(reasons)},
                )
                self.record_event(ev)

            t_pain0 = time.perf_counter_ns()
            cue_features = signal.cue_feature_vector()
            f_snapshot: list[torch.Tensor] | None = None
            ep_len = len(self.episodic_buffer)
            fmem_written = False
            fmem_delta_norm = 0.0
            aversion_before = 0.0
            aversion_after = 0.0
            precomputed_fmem_sat: float | None = None
            apply_called = False
            prep_k_pain: torch.Tensor | None = None
            prep_val_axis: torch.Tensor | None = None
            prep_stack: torch.Tensor | None = None

            v_event = VerifiedOutcomeEvent(
                event_id=f"pain:{signal.signal_id}",
                action_ref=signal.action_id or signal.signal_id,
                provenance=source_kind_to_provenance(signal.source_kind),
                authorized=bool(signal.authorized),
                reward=-float(pain_intensity),
                prediction_error=float(pain_intensity),
                cost=0.0,
            )

            def _apply_pain(planes: list[str]) -> None:
                nonlocal f_snapshot, fmem_written, fmem_delta_norm, aversion_after
                nonlocal precomputed_fmem_sat, apply_called
                apply_called = True
                if write_pain_pulse and "fast_f" in planes and self.subject_state.fast_memories:
                    if (
                        prep_stack is not None
                        and prep_k_pain is not None
                        and prep_val_axis is not None
                    ):
                        fmem_delta_norm, aversion_after, precomputed_fmem_sat = (
                            self.reflex.pain_channel.apply_prepared_fmem_pain(
                                self.subject_state.fast_memories,
                                k_pain=prep_k_pain,
                                pain_val_axis=prep_val_axis,
                                pre_stack=prep_stack,
                                aversion_before=aversion_before,
                                cue_features=cue_features,
                                intensity=pain_intensity,
                                fast_radius=self.backbone.cfg.fast_radius,
                            )
                        )
                    else:
                        f_snapshot = [f.detach().clone() for f in self.subject_state.fast_memories]
                        fmem_delta_norm, _, aversion_after, precomputed_fmem_sat = (
                            self.reflex.pain_channel.inject_into_fmem_with_sat(
                                self.subject_state.fast_memories,
                                cue_features,
                                intensity=pain_intensity,
                                fast_radius=self.backbone.cfg.fast_radius,
                            )
                        )
                    fmem_written = True
                else:
                    aversion_after = aversion_before
                if "episodic" in planes:
                    self.episodic_buffer.append(
                        {
                            "event_id": v_event.event_id,
                            "action_ref": v_event.action_ref,
                            "logical_tick": int(self.logical_tick),
                            "provenance": str(v_event.provenance),
                            "prompt": f"pain:{signal.domain}:{signal.signal_id}",
                            "target": f"cutoff:{','.join(reasons)}",
                            "reward": -float(pain_intensity),
                            "prediction_error": float(pain_intensity),
                            "cost": 0.0,
                            "updated_planes": [str(pl) for pl in planes],
                        }
                    )
                    if len(self.episodic_buffer) > self.max_episodic_records:
                        del self.episodic_buffer[
                            : len(self.episodic_buffer) - self.max_episodic_records
                        ]

            def _eval_new_aversion() -> float:
                nonlocal aversion_before, prep_k_pain, prep_val_axis, prep_stack
                if apply_called:
                    return aversion_after
                prep_k_pain, prep_val_axis, prep_stack, aversion_before = (
                    self.reflex.pain_channel.prepare_fmem_pain_context(
                        self.subject_state.fast_memories, cue_features
                    )
                )
                return aversion_before

            receipt = self.outcome_router.route_event(
                v_event,
                apply_fn=_apply_pain,
                eval_old_fn=lambda: 1.0,
                eval_new_fn=_eval_new_aversion,
                target_planes=("state", "episodic", "fast_f"),
            )
            if not receipt.accepted and apply_called:
                if prep_stack is not None:
                    with torch.no_grad():
                        for idx, f_mat in enumerate(self.subject_state.fast_memories):
                            f_mat[0].copy_(prep_stack[idx].to(dtype=f_mat.dtype))
                elif f_snapshot is not None:
                    with torch.no_grad():
                        for dst, src in zip(
                            self.subject_state.fast_memories, f_snapshot, strict=True
                        ):
                            dst.copy_(src)
                del self.episodic_buffer[ep_len:]
                fmem_written = False
                fmem_delta_norm = 0.0
                aversion_after = aversion_before

            if sync_drives:
                self._sync_drives_interaction(
                    prediction_error=pain_intensity,
                    neural_cost=0.0,
                    fmem_saturation=precomputed_fmem_sat,
                )
            t_pain1 = time.perf_counter_ns()
            pain_injection_ms = (t_pain1 - t_pain0) / 1e6

            t_led0 = time.perf_counter_ns()
            if record_ledger_on_cutoff and (signal.action_id or signal.idempotency_key):
                aid = signal.action_id or f"s0_{signal.signal_id}"
                ikey = signal.idempotency_key or f"idem:{aid}"
                self.action_ledger.propose_and_reject(
                    aid,
                    idempotency_key=ikey,
                    intent_digest=intent_digest or f"s0:{signal.domain}:{signal.signal_id}",
                    goal_revision=int(signal.goal_revision),
                    belief_revision=int(belief_revision),
                    reason="system0_cutoff:" + ",".join(reasons),
                )
            t_led1 = time.perf_counter_ns()
            ledger_sync_ms = (t_led1 - t_led0) / 1e6
            e2e_latency_ms = queue_wait_ms + (t_led1 - t_start) / 1e6

            dec_id = self.reflex.next_decision_id()
            pulse = PainPulse(
                pulse_id=f"pulse_{dec_id}",
                signal_id=signal.signal_id,
                event_id=event_id,
                domain=signal.domain,
                intensity=float(pain_intensity),
                negative_reward=-float(pain_intensity),
                triggers=reasons,
                source_kind=signal.source_kind,
                authorized=bool(signal.authorized),
                env_time_s=float(signal.env_time_s),
                clock_domain=signal.clock_domain,
                goal_id=signal.goal_id,
                goal_revision=int(signal.goal_revision),
                action_id=signal.action_id,
                cue_features=cue_features,
                fmem_written=fmem_written,
                fmem_delta_norm=float(fmem_delta_norm),
                aversion_before=float(aversion_before),
                aversion_after=float(aversion_after),
                learning_receipt_id=receipt.receipt_id,
                learning_accepted=bool(receipt.accepted),
                learning_reject_reason=receipt.reject_reason,
            )
            decision = ReflexDecision(
                schema=SCHEMA,
                decision_id=dec_id,
                signal_id=signal.signal_id,
                tier="system_0",
                intercepted=True,
                hard_cutoff=True,
                action_kind=action_kind,
                reasons=reasons,
                pain_intensity=float(pain_intensity),
                pain_pulse=pulse,
                event_id=event_id,
                action_id=signal.action_id,
                idempotency_key=signal.idempotency_key,
                goal_id=signal.goal_id,
                goal_revision=int(signal.goal_revision),
                stream_cancelled=stream_cancelled,
                latency=LatencyMetrics(
                    device=dev_str,
                    queue_wait_ms=float(queue_wait_ms),
                    cutoff_latency_ms=float(cutoff_latency_ms),
                    pain_injection_ms=float(pain_injection_ms),
                    ledger_sync_ms=float(ledger_sync_ms),
                    e2e_latency_ms=float(e2e_latency_ms),
                ),
                confidence=1.0,
            )
            self.reflex.record_pain_pulse(pulse)
            self.reflex.record_decision(decision)
            if signal.action_id or signal.idempotency_key:
                self.reflex.mark_action_handled(
                    signal.action_id or f"s0_{signal.signal_id}",
                    signal.idempotency_key or f"idem:{signal.action_id or signal.signal_id}",
                    state="rejected",
                    decision=decision,
                )
            return decision

        if allow_system1 and self.reflex.system1_handler is not None:
            cue_features = signal.cue_feature_vector()
            aversion = self.reflex.pain_channel.read_group0_aversion_score(
                self.subject_state.fast_memories, cue_features
            )
            s1_out = self.reflex.system1_handler.evaluate(
                signal, subject_state=self.subject_state, aversion_score=aversion
            )
            if s1_out is not None and bool(s1_out.get("intercept", True)):
                s1_deferred: list[Any] = []
                stream_cancelled = self.cancel_active_stream(
                    reason=f"system1_intercept:{s1_out.get('action_kind', 'emergency_catch')}",
                    flush_backbone=False,
                    deferred_releases=s1_deferred,
                )
                t_s1_cut = time.perf_counter_ns()
                s1_cut_ms = queue_wait_ms + (t_s1_cut - t_start) / 1e6
                s1_deferred.clear()
                s1_reasons = tuple(str(r) for r in s1_out.get("reasons", ("system1_reflex",)))
                event_id = f"s1:{signal.signal_id}"
                if advance_clock:
                    ev = TaijiEvent(
                        event_id=event_id,
                        event_seq=self.clock.event_seq + 1,
                        event_kind="reflex_trigger",
                        source_kind=signal.source_kind,
                        env_time_s=max(self.clock.env_time_s, float(signal.env_time_s)),
                        clock_domain=signal.clock_domain,
                        authorized=bool(signal.authorized),
                        goal_id=signal.goal_id,
                        goal_revision=int(signal.goal_revision),
                        action_ref=signal.action_id,
                        learning_planes=("state",),
                        payload={"tier": "system_1", "reasons": list(s1_reasons)},
                    )
                    self.record_event(ev)
                t_end = time.perf_counter_ns()
                lat_ms = queue_wait_ms + (t_end - t_start) / 1e6
                decision = ReflexDecision(
                    schema=SCHEMA,
                    decision_id=self.reflex.next_decision_id(),
                    signal_id=signal.signal_id,
                    tier="system_1",
                    intercepted=True,
                    hard_cutoff=False,
                    action_kind=cast(Any, str(s1_out.get("action_kind", "emergency_catch"))),
                    reasons=s1_reasons,
                    pain_intensity=float(pain_intensity),
                    pain_pulse=None,
                    event_id=event_id,
                    action_id=signal.action_id,
                    idempotency_key=signal.idempotency_key,
                    goal_id=signal.goal_id,
                    goal_revision=int(signal.goal_revision),
                    stream_cancelled=stream_cancelled,
                    latency=LatencyMetrics(
                        device=dev_str,
                        queue_wait_ms=float(queue_wait_ms),
                        cutoff_latency_ms=float(s1_cut_ms),
                        pain_injection_ms=0.0,
                        ledger_sync_ms=0.0,
                        e2e_latency_ms=float(lat_ms),
                    ),
                    confidence=float(s1_out.get("confidence", 0.9)),
                )
                self.reflex.record_decision(decision)
                if signal.action_id or signal.idempotency_key:
                    self.reflex.mark_action_handled(
                        signal.action_id or f"s1_{signal.signal_id}",
                        signal.idempotency_key or f"idem:{signal.action_id or signal.signal_id}",
                        state="reflex_handled",
                        decision=decision,
                    )
                return decision

        t_end = time.perf_counter_ns()
        lat_ms = queue_wait_ms + (t_end - t_start) / 1e6
        decision = ReflexDecision(
            schema=SCHEMA,
            decision_id=self.reflex.next_decision_id(),
            signal_id=signal.signal_id,
            tier="system_2",
            intercepted=False,
            hard_cutoff=False,
            action_kind="yield_to_system2",
            reasons=(),
            pain_intensity=float(pain_intensity),
            pain_pulse=None,
            event_id=f"s2:{signal.signal_id}",
            action_id=signal.action_id,
            idempotency_key=signal.idempotency_key,
            goal_id=signal.goal_id,
            goal_revision=int(signal.goal_revision),
            stream_cancelled=False,
            latency=LatencyMetrics(
                device=dev_str,
                queue_wait_ms=float(queue_wait_ms),
                cutoff_latency_ms=float(lat_ms),
                pain_injection_ms=0.0,
                ledger_sync_ms=0.0,
                e2e_latency_ms=float(lat_ms),
            ),
            confidence=1.0,
        )
        self.reflex.record_decision(decision)
        return decision

    def _is_stream_stale(self, session: StreamingGenerationSession) -> bool:
        if self.wake_sleep.requires_reverification:
            return True
        if not session.goal_id:
            return False
        goal = self.goals.get(session.goal_id)
        if goal is None:
            return False
        return bool(
            goal.cancelled
            or goal.completed
            or not goal.active
            or int(goal.goal_revision) != int(session.goal_revision)
            or goal.is_expired(self.clock)
        )

    def _queued_event_rejection(self, item: QueuedRuntimeEvent) -> str:
        event = item.event
        if (
            event.clock_domain == self.clock.clock_domain
            and event.env_time_s < self.clock.env_time_s
        ):
            return "late_environment_time"
        if event.event_seq < self.clock.event_seq:
            return "stale_event_sequence"
        if event.event_kind in ("goal_update", "action_receipt") and (
            not event.authorized
            or event.source_kind not in ("real_observation", "external_receipt")
        ):
            return "unauthorized_control_event"
        if event.event_kind == "goal_update" and item.goal_update is not None:
            update = item.goal_update
            if event.goal_id != update.goal_id or event.goal_revision != update.goal_revision:
                return "goal_envelope_mismatch"
            previous = self.goals.get(update.goal_id)
            if previous is not None:
                if update.goal_revision < previous.goal_revision:
                    return "stale_goal_revision"
                if update.goal_revision == previous.goal_revision and (
                    (previous.cancelled and not update.cancelled)
                    or (previous.completed and not update.completed)
                ):
                    return "terminal_goal_revision"
        return ""

    def advance_life_tick(
        self,
        dt_env_s: float = 1.0,
        *,
        max_stream_chunk_bytes: int = 8,
        goal_step_fn: Callable[[GoalRevisionState], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Single-writer autonomous heartbeat tick across idle wait, goal work, and streams."""
        dt = max(0.0, float(dt_env_s))
        target_env_time = self.clock.env_time_s + dt

        due = [item for item in self._event_queue if item.event.env_time_s <= target_env_time]
        due.sort(key=lambda item: (item.event.env_time_s, item.event.event_seq))
        processed_events = 0
        rejected_events: list[dict[str, Any]] = []

        cancelled_streams: list[str] = []
        actions_settled: list[str] = []
        duplicate_receipts: list[str] = []
        late_superseded_receipts: list[str] = []
        reflex_decisions: list[dict[str, Any]] = []
        system0_cutoffs: list[str] = []

        for item in due:
            ev = item.event
            rejection = self._queued_event_rejection(item)
            if rejection:
                rejected_events.append(
                    {"event_id": ev.event_id, "reason": rejection, "event": ev.to_dict()}
                )
                self._event_queue.remove(item)
                continue
            event_clock = replace(self.clock)
            try:
                if item.threat_signal is not None:
                    pre_sid = (
                        self._active_stream.session_id if self._active_stream is not None else None
                    )
                    dec = self.evaluate_reflex(item.threat_signal, enqueued_ns=item.enqueued_ns)
                    reflex_decisions.append(dec.to_dict())
                    if dec.hard_cutoff:
                        system0_cutoffs.append(dec.signal_id)
                    if dec.stream_cancelled and pre_sid is not None:
                        cancelled_streams.append(pre_sid)
                elif ev.event_kind == "goal_update" and item.goal_update is not None:
                    self.record_event(ev)
                    goal = self.upsert_goal(item.goal_update)
                    if (
                        self._active_stream is not None
                        and self._active_stream.goal_id == goal.goal_id
                        and self._is_stream_stale(self._active_stream)
                    ):
                        sid = self._active_stream.session_id
                        self.cancel_active_stream(
                            reason=f"goal_revision_change:{goal.goal_id}:rev{goal.goal_revision}"
                        )
                        cancelled_streams.append(sid)
                elif ev.event_kind == "action_receipt" and item.receipt_data is not None:
                    self.record_event(ev)
                    rd = item.receipt_data
                    aid = str(rd["action_id"])
                    rid = str(rd.get("receipt_id", f"rc_{aid}"))
                    payload = dict(rd.get("outcome_payload", {}))
                    if aid in self.action_ledger.records:
                        rec = self.action_ledger.records[aid]
                        if rec.settled_once:
                            duplicate_receipts.append(aid)
                        else:
                            if rec.state in ("dispatched", "unknown"):
                                self.action_ledger.observe(
                                    aid, receipt_id=rid, outcome_payload=payload
                                )
                            if rec.state == "observed":
                                self.action_ledger.settle(aid)
                                actions_settled.append(aid)
                            gid = str(rd.get("goal_id", ev.goal_id))
                            rc_goal = self.goals.get(gid) if gid else None
                            if rc_goal is not None:
                                if (
                                    rc_goal.cancelled
                                    or not rc_goal.active
                                    or int(rc_goal.goal_revision) != int(rec.goal_revision)
                                ):
                                    late_superseded_receipts.append(aid)
                                else:
                                    self.upsert_goal(
                                        GoalRevisionState(
                                            goal_id=rc_goal.goal_id,
                                            goal_revision=rc_goal.goal_revision,
                                            active=rc_goal.active,
                                            completed=bool(
                                                payload.get("goal_completed", rc_goal.completed)
                                            ),
                                            cancelled=rc_goal.cancelled,
                                            pending_count=max(0, rc_goal.pending_count - 1),
                                            deadline_env_time_s=rc_goal.deadline_env_time_s,
                                            deadline_advances_offline=rc_goal.deadline_advances_offline,
                                            evidence_version=rc_goal.evidence_version,
                                        )
                                    )
                            self._sync_drives_interaction(
                                prediction_error=float(rd.get("prediction_error", 0.0)),
                                action_cost=float(rd.get("cost", 0.0)),
                            )
                elif item.multimodal_obs is not None:
                    active_stream = self._active_stream
                    self.observe_multimodal(item.multimodal_obs)
                    if active_stream is not None and active_stream.cancelled:
                        cancelled_streams.append(active_stream.session_id)
                else:
                    self.record_event(ev)
            except Exception:
                self.clock = event_clock
                raise
            self._event_queue.remove(item)
            processed_events += 1

        if self.clock.env_time_s < target_env_time:
            self.clock.advance_env_time(target_env_time)

        unresolved = self.unresolved_action_ids()
        live_goals = [g for g in self.active_goals() if not g.is_expired(self.clock)]
        triggered_wakeups = [w.wakeup_id for w in self.check_triggered_wakeups()]
        fmem_sat = HomeostaticDriveState.compute_fmem_saturation(
            self.subject_state.fast_memories, self.backbone.cfg.fast_radius
        )

        mode: LifeMode = "wait"
        activity = "idle_wait"
        source_kind: SourceKind = "timer_wakeup"
        stream_chunk_text = ""
        real_writes = 0
        replay_audit_mean: float | None = None

        reflex_intercepted = any(bool(d.get("intercepted")) for d in reflex_decisions)

        if reflex_intercepted:
            mode = "observe"
            activity = "system0_reflex_cutoff" if system0_cutoffs else "system1_reflex_intercept"
            source_kind = "real_observation"
        elif self._active_stream is not None:
            if self._is_stream_stale(self._active_stream):
                sid = self._active_stream.session_id
                self.cancel_active_stream(reason="goal_stale_before_chunk")
                cancelled_streams.append(sid)
                mode = "observe"
                activity = "stream_cancelled"
                source_kind = "real_observation"
            else:
                chunk = step_streaming_utf8(
                    self.backbone,
                    self._active_stream,
                    max_chunk_bytes=max_stream_chunk_bytes,
                )
                stream_chunk_text = str(chunk["new_text"])
                if stream_chunk_text:
                    self.self_expression_log.append(
                        {
                            "session_id": self._active_stream.session_id,
                            "goal_id": self._active_stream.goal_id,
                            "goal_revision": self._active_stream.goal_revision,
                            "text": stream_chunk_text,
                            "source_kind": "self_expression",
                            "env_time_s": float(self.clock.env_time_s),
                            "neural_step": int(self.clock.neural_step),
                        }
                    )
                    if len(self.self_expression_log) > self.max_life_history:
                        del self.self_expression_log[
                            : len(self.self_expression_log) - self.max_life_history
                        ]
                self.subject_state = self._active_stream.run_state.detach()
                self.clock.advance_neural(1)
                self._sync_drives_interaction(neural_cost=0.02)
                if self._active_stream.done:
                    self.subject_state = finalize_streaming_utf8(self.backbone, self._active_stream)
                    self._active_stream = None
                mode = "observe"
                activity = "stream_chunk"
                source_kind = "self_expression"
        elif self.wake_sleep.requires_reverification:
            mode = "wait"
            activity = "await_memory_reverification"
        elif processed_events:
            mode = "observe"
            activity = "process_events"
            source_kind = "real_observation"
            if goal_step_fn is not None and live_goals:
                g = live_goals[0]
                if g.pending_count == 0 and not g.cancelled and g.active:
                    goal_step_fn(g)
        elif self.drives.fatigue_level >= 0.70 or self.drives.energy_budget_ratio <= 0.30:
            mode = "sleep"
            activity = "homeostatic_sleep"
            source_kind = "timer_wakeup"
            self.drives.update_from_wait_or_rest(
                dt_env_s=max(dt, 10.0),
                fmem_saturation=fmem_sat,
                unresolved_count=len(unresolved),
                is_sleep=True,
                env_time_s=self.clock.env_time_s,
                neural_step=self.clock.neural_step,
            )
        elif self.drives.fast_memory_saturation >= 0.55 and len(self.episodic_buffer) > 0:
            mode = "consolidate"
            activity = "replay_audit"
            source_kind = "history_replay"
            real_recs = [r for r in self.episodic_buffer if r.get("provenance") == "real"][-4:]
            if real_recs:
                scores = [
                    _score_prompt_target_neg_nll(
                        self.backbone,
                        str(r["prompt"]),
                        str(r["target"]),
                        state=self.subject_state,
                    )
                    for r in real_recs
                ]
                replay_audit_mean = float(sum(scores) / len(scores))
        elif unresolved:
            mode = "wait"
            activity = "await_unresolved_action"
            source_kind = "timer_wakeup"
            self.drives.update_from_wait_or_rest(
                dt_env_s=dt,
                fmem_saturation=fmem_sat,
                unresolved_count=len(unresolved),
                is_sleep=False,
                env_time_s=self.clock.env_time_s,
                neural_step=self.clock.neural_step,
            )
        elif live_goals:
            g = live_goals[0]
            if self.drives.prediction_error_tension >= 0.55:
                mode = "reflect"
                activity = "internal_reflection"
                source_kind = "imagined_rollout"
            elif goal_step_fn is not None and g.pending_count == 0:
                mode = "explore"
                activity = "goal_step_dispatch"
                source_kind = "real_observation"
                goal_step_fn(g)
            else:
                mode = "explore"
                activity = "internal_hypothesis"
                source_kind = "imagined_rollout"
        else:
            mode = "wait"
            activity = "idle_wait"
            source_kind = "timer_wakeup"
            self.drives.update_from_wait_or_rest(
                dt_env_s=dt,
                fmem_saturation=fmem_sat,
                unresolved_count=0,
                is_sleep=False,
                env_time_s=self.clock.env_time_s,
                neural_step=self.clock.neural_step,
            )

        record: dict[str, Any] = {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "mode": str(mode),
            "activity": activity,
            "source_kind": str(source_kind),
            "events_processed": processed_events,
            "rejected_events": rejected_events,
            "actions_settled": actions_settled,
            "duplicate_receipts": duplicate_receipts,
            "late_superseded_receipts": late_superseded_receipts,
            "cancelled_streams": cancelled_streams,
            "stream_cancelled": bool(cancelled_streams),
            "reflex_decisions": reflex_decisions,
            "system0_cutoffs": system0_cutoffs,
            "stream_chunk_text": stream_chunk_text,
            "triggered_wakeups": triggered_wakeups,
            "real_writes": real_writes,
            "replay_audit_mean": replay_audit_mean,
            "clock": self.clock.to_dict(),
            "drives": self.drives.to_dict(),
        }
        self.life_history.append(
            {
                "mode": str(mode),
                "activity": activity,
                "source_kind": str(source_kind),
                "events_processed": processed_events,
                "rejected_events": rejected_events,
                "env_time_s": float(self.clock.env_time_s),
                "neural_step": int(self.clock.neural_step),
            }
        )
        if len(self.life_history) > self.max_life_history:
            del self.life_history[: len(self.life_history) - self.max_life_history]
        return record

    def wake_record_experience(
        self,
        *,
        prompt: str,
        target: str,
        source_id: str,
        fact_key: str = "",
        source_kind: SourceKind = "real_observation",
        authorized: bool = True,
        reward: float = 0.0,
        prediction_error: float = 0.5,
        valid_until_env_time_s: float | None = None,
    ) -> dict[str, Any]:
        """Record verified daytime experience into volatile `F_mem` only."""
        return self.wake_sleep.record_wake_experience(
            self,
            prompt=prompt,
            target=target,
            source_id=source_id,
            fact_key=fact_key,
            source_kind=source_kind,
            authorized=authorized,
            reward=reward,
            prediction_error=prediction_error,
            valid_until_env_time_s=valid_until_env_time_s,
        )

    def sleep_consolidate(
        self,
        *,
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        max_replay_records: int = 8,
        adapt_lr: float = 4e-4,
        adapt_steps: int = 8,
        max_grad_norm: float = 1.0,
        fmem_decay: float = 0.15,
        sleep_env_s: float = 25.0,
        run_shadow_recycle: bool = False,
        distill_reflexes: bool = True,
        min_reflex_occurrences: int = 3,
        reflex_distill_epochs: int = 120,
        reflex_distill_lr: float = 2.5e-3,
        reflex_distill_seed: int = 414,
    ) -> dict[str, Any]:
        """Run nighttime prioritized sleep consolidation into `medium_psi`, release `F_mem`, and distill `System-1`."""
        ws_res = self.wake_sleep.run_sleep_consolidation(
            self,
            retention_pairs=retention_pairs,
            max_replay_records=max_replay_records,
            adapt_lr=adapt_lr,
            adapt_steps=adapt_steps,
            max_grad_norm=max_grad_norm,
            fmem_decay=fmem_decay,
            sleep_env_s=sleep_env_s,
            run_shadow_recycle=run_shadow_recycle,
        )
        if distill_reflexes:
            rd_res = self.reflex_distiller.run_sleep_distillation(
                self,
                min_verified_occurrences=min_reflex_occurrences,
                epochs=reflex_distill_epochs,
                lr=reflex_distill_lr,
                seed=reflex_distill_seed,
            )
            ws_res["reflex_distillation"] = rd_res
            if not ws_res.get("accepted") and rd_res.get("accepted"):
                decay = max(0.0, min(1.0, float(fmem_decay)))
                if decay < 1.0:
                    decayed_state = self.subject_state.clone()
                    for f_t in decayed_state.fast_memories:
                        f_t.mul_(decay)
                    self.subject_state = decayed_state.detach()
                dt_sleep = max(0.0, float(sleep_env_s))
                if dt_sleep > 0.0:
                    self.clock.advance_env_time(self.clock.env_time_s + dt_sleep)
                fmem_sat_after = HomeostaticDriveState.compute_fmem_saturation(
                    self.subject_state.fast_memories, self.backbone.cfg.fast_radius
                )
                self.drives.update_from_wait_or_rest(
                    dt_env_s=dt_sleep,
                    fmem_saturation=fmem_sat_after,
                    unresolved_count=len(self.unresolved_action_ids()),
                    is_sleep=True,
                    env_time_s=self.clock.env_time_s,
                    neural_step=self.clock.neural_step,
                )
                ws_res["sleep_reflex_distilled"] = True
        return ws_res

    def revoke_experience_source(
        self,
        source_id: str,
        *,
        reason: str = "source_invalidated",
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        adapt_lr: float = 4e-4,
        adapt_steps: int = 8,
    ) -> dict[str, Any]:
        """Revoke an invalidated source, roll back params & distilled reflexes, and rebuild state."""
        ws_res = self.wake_sleep.revoke_source(
            self,
            source_id,
            reason=reason,
            retention_pairs=retention_pairs,
            adapt_lr=adapt_lr,
            adapt_steps=adapt_steps,
        )
        ws_res["reflex_distillation_revocation"] = self.reflex_distiller.revoke_source(
            self, source_id, reason=reason
        )
        return ws_res

    def active_experience_texts(self) -> list[str]:
        """Return currently valid, non-superseded, unrevoked experience texts."""
        return self.wake_sleep.active_copy_records(self.clock.env_time_s)

    @property
    def logical_tick(self) -> int:
        return self.clock.neural_step

    @logical_tick.setter
    def logical_tick(self, value: int) -> None:
        self.clock.neural_step = int(value)

    def advance_env_time(self, env_time_s: float, *, clock_domain: str | None = None) -> TriClock:
        """Advance external environment clock monotonically without incrementing neural steps."""
        return self.clock.advance_env_time(env_time_s, clock_domain=clock_domain)

    def record_event(self, event: TaijiEvent) -> TaijiEvent:
        """Validate event sequence monotonicity and advance TriClock (never neural_step)."""
        if int(event.event_seq) < self.clock.event_seq:
            raise ValueError(
                f"Non-monotonic event_seq {event.event_seq} < current {self.clock.event_seq}"
            )
        next_seq = max(self.clock.event_seq + 1, int(event.event_seq))
        self.clock.advance_env_time(event.env_time_s, clock_domain=event.clock_domain)
        self.clock.event_seq = next_seq
        return event

    @torch.no_grad()
    def measure_prompt_uncertainty(self, prompt: str) -> UncertaintyReading:
        """Read-only next-byte Shannon entropy normalized over OUT_VOCAB (`p_allowed=0.0`)."""
        raw = list(prompt.encode("utf-8")) or [BOS_BYTE]
        dev = self.backbone.encoder.byte_emb.weight.device
        x = torch.tensor([raw[-self.backbone.cfg.max_seq_bytes :]], dtype=torch.long, device=dev)
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            eval_state = self.subject_state.clone()
            logits, _, _ = self.backbone(x, state=eval_state, p_allowed=0.0)
            probs = F.softmax(logits[0].float(), dim=-1).clamp(min=1e-9)
            ent = -(probs * probs.log()).sum(dim=-1)
            mean_ent = float(ent.mean().item())
            norm_ent = max(0.0, min(1.0, mean_ent / math.log(OUT_VOCAB)))
            return UncertaintyReading(
                value=norm_ent,
                is_measured=True,
                source="backbone_next_byte_entropy",
                raw_nats=mean_ent,
            )
        finally:
            self.backbone.train(was_training)

    def current_state_vector(self) -> torch.Tensor:
        return torch.stack(self.subject_state.h_states, dim=0).mean(dim=0)[0].detach().float()

    @torch.no_grad()
    def observe_multimodal(
        self,
        obs: MultimodalObservation,
        *,
        ablate: bool = False,
        write_fast_memory: bool = True,
        check_system0: bool = True,
    ) -> dict[str, Any]:
        """Inject non-text multimodal pulse directly into shared `v4` bus `u_cur`."""
        prev_env_time = self.clock.env_time_s
        next_seq = self.clock.event_seq + 1
        event = observation_to_event(obs, event_seq=next_seq)
        self.record_event(event)
        self.cancel_active_stream(reason="new_observation")
        dt_s = max(0.0, self.clock.env_time_s - prev_env_time)
        is_trusted_real = source_kind_to_provenance(obs.source_kind) == "real" and bool(
            obs.authorized
        )
        eff_p_allowed = (
            1.0
            if (
                write_fast_memory
                and is_trusted_real
                and self.outcome_router.policy.allow_fast_f
                and not ablate
            )
            else 0.0
        )
        dev = self.backbone.encoder.byte_emb.weight.device
        pre_vec = self.current_state_vector()
        pulse = self.multimodal_adapter.encode_observation(
            obs, dt_s=dt_s, device=dev, ablate=ablate
        )
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            u_out, next_state = self.backbone.inject_bus_pulses(
                pulse, state=self.subject_state, p_allowed=eff_p_allowed
            )
        finally:
            self.backbone.train(was_training)
        self.subject_state = next_state.detach()
        self.clock.advance_neural(1)
        reflex_decision: ReflexDecision | None = None
        if check_system0 and not ablate and obs.modality == "physics_sensor":
            reflex_decision = self.evaluate_reflex(
                SensoryThreatSignal.from_multimodal(obs),
                advance_clock=False,
                record_ledger_on_cutoff=False,
                write_pain_pulse=write_fast_memory,
                sync_drives=False,
                allow_system1=False,
            )
        self._sync_drives_interaction(
            prediction_error=(
                reflex_decision.pain_intensity
                if (reflex_decision is not None and reflex_decision.hard_cutoff)
                else None
            ),
            neural_cost=0.02,
        )
        post_vec = self.current_state_vector()
        state_delta_norm = float((post_vec - pre_vec).norm().item())
        return {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "boundary_kind": event.boundary_kind,
            "event": event.to_dict(),
            "modality": obs.modality,
            "source_kind": obs.source_kind,
            "p_allowed": float(eff_p_allowed),
            "ablated": bool(ablate),
            "bus_norm": float(u_out.detach().float().norm().item()),
            "state_delta_norm": state_delta_norm,
            "clock": self.clock.to_dict(),
            "reflex_decision": (reflex_decision.to_dict() if reflex_decision is not None else None),
        }

    def end_session(self, *, reset_subject: bool = False) -> dict[str, Any]:
        """Distinguish session boundary (state preserved) from explicit subject lifecycle reset."""
        if reset_subject:
            dev = self.backbone.encoder.byte_emb.weight.device
            self.subject_state = self.backbone.init_state(1, device=dev)
            boundary_kind = "subject_lifecycle_boundary"
        else:
            boundary_kind = "event_boundary"
        return {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "boundary_kind": boundary_kind,
            "state_preserved": not reset_subject,
            "clock": self.clock.to_dict(),
        }

    def evaluate_goal_action(
        self,
        candidates: Sequence[ActionCandidate],
        *,
        ctx: TaskDecisionContext | None = None,
        goal_id: str = "active_goal",
        decision_id: str = "dec_0",
        wait_budget_ok: bool = True,
        goal_active: bool = True,
        goal_completed: bool = False,
        budget_remaining: float = 5.0,
        goal_state: GoalRevisionState | None = None,
        uncertainty_reading: UncertaintyReading | None = None,
        prompt_for_uncertainty: str | None = None,
        source_kind: SourceKind = "real_observation",
        authorized: bool = True,
        use_structured_context: bool = False,
        apply_homeostatic_drives: bool = False,
    ) -> DecisionTrace:
        """Score action candidates via `ConditionalValueHead` against live subject state."""
        dev = self.backbone.encoder.byte_emb.weight.device
        if ctx is not None:
            decision_ctx = ctx
        else:
            u_read = uncertainty_reading
            if u_read is None and prompt_for_uncertainty is not None:
                u_read = self.measure_prompt_uncertainty(prompt_for_uncertainty)
            if use_structured_context and u_read is None:
                u_read = unmeasured_uncertainty()
            scalar_u = (
                float(u_read.value)
                if (u_read is not None and u_read.is_measured and u_read.value is not None)
                else 0.0
            )
            eff_goal_id = goal_state.goal_id if goal_state is not None else goal_id
            eff_active = goal_state.active if goal_state is not None else goal_active
            eff_completed = goal_state.completed if goal_state is not None else goal_completed
            eff_cancelled = goal_state.cancelled if goal_state is not None else False
            eff_rev = goal_state.goal_revision if goal_state is not None else 1
            eff_pending = goal_state.pending_count if goal_state is not None else 0
            eff_deadline = goal_state.deadline_env_time_s if goal_state is not None else None
            decision_ctx = TaskDecisionContext(
                goal_id=eff_goal_id,
                goal_active=eff_active,
                goal_completed=eff_completed,
                budget_remaining=float(budget_remaining) if wait_budget_ok else 0.0,
                uncertainty=scalar_u,
                state_vector=self.current_state_vector(),
                goal_revision=eff_rev,
                goal_cancelled=eff_cancelled,
                pending_count=eff_pending,
                deadline_env_time_s=eff_deadline,
                env_time_s=self.clock.env_time_s,
                clock_domain=self.clock.clock_domain,
                uncertainty_reading=u_read,
                source_kind=source_kind,
                authorized=authorized,
                drive_vector=self.drives.as_vector(device=dev),
            )
        use_struct = bool(use_structured_context or decision_ctx.uncertainty_reading is not None)
        biases = self.drives.action_affinity_bias() if apply_homeostatic_drives else None
        return self.value_head.score_candidates(
            decision_ctx,
            candidates,
            decision_id=decision_id,
            use_structured_context=use_struct,
            action_score_biases=biases,
        )

    def consolidate_verified_outcome(
        self,
        event: VerifiedOutcomeEvent,
        *,
        feedback_prompt: str,
        feedback_target: str,
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        eval_old_fn: Callable[[], float] | None = None,
        eval_new_fn: Callable[[], float] | None = None,
        adapt_lr: float = 3e-4,
        adapt_steps: int = 6,
        max_grad_norm: float = 1.0,
        retention_use_live_state: bool = False,
        apply_learning_fn: Callable[[list[str]], Any] | None = None,
    ) -> LearningReceipt:
        """Route a verified outcome across permitted planes with atomic rollback on rejection."""
        allowed_planes = self.outcome_router.policy.allowed_planes()
        mutable_params = _select_plane_parameters(self.backbone, allowed_planes)
        param_snapshot: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in mutable_params
        }
        state_snapshot = self.subject_state.clone()
        episodic_snapshot = [dict(r) for r in self.episodic_buffer]
        apply_ran = False

        def _default_old() -> float:
            if not retention_pairs:
                return 0.0
            return _score_retention_pairs(
                self.backbone,
                retention_pairs,
                state=(self.subject_state if retention_use_live_state else None),
            )

        def _default_new() -> float:
            return _score_prompt_target_neg_nll(
                self.backbone,
                feedback_prompt,
                feedback_target,
                state=self.subject_state,
            )

        resolved_old_fn = eval_old_fn if eval_old_fn is not None else _default_old
        resolved_new_fn = eval_new_fn if eval_new_fn is not None else _default_new

        def _apply_planes(planes: list[str]) -> None:
            nonlocal apply_ran
            apply_ran = True
            if apply_learning_fn is not None:
                apply_learning_fn(planes)
                return
            dev = self.backbone.encoder.byte_emb.weight.device
            byte_ids, labels = _encode_prompt_target(
                feedback_prompt, feedback_target, self.backbone.cfg.max_seq_bytes, dev
            )
            p_write = 1.0 if "fast_f" in planes else 0.0

            if ("medium_psi" in planes or "slow_theta" in planes) and int(adapt_steps) > 0:
                selected = _select_plane_parameters(self.backbone, planes, include_frozen=True)
                if selected:
                    orig_req_grad = {
                        name: p.requires_grad for name, p in self.backbone.named_parameters()
                    }
                    was_training = self.backbone.training
                    try:
                        for _, p in self.backbone.named_parameters():
                            p.requires_grad_(False)
                        opt_params = [p for _, p in selected]
                        for p in opt_params:
                            p.requires_grad_(True)
                        self.backbone.train()
                        opt = torch.optim.AdamW(opt_params, lr=float(adapt_lr), weight_decay=0.0)
                        for _ in range(int(adapt_steps)):
                            opt.zero_grad(set_to_none=True)
                            _, loss, _ = self.backbone(
                                byte_ids,
                                state=state_snapshot.clone(),
                                labels=labels,
                                p_allowed=p_write,
                            )
                            if loss is not None and bool(torch.isfinite(loss).item()):
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(opt_params, float(max_grad_norm))
                                opt.step()
                    finally:
                        self.backbone.train(was_training)
                        for name, p in self.backbone.named_parameters():
                            p.requires_grad_(orig_req_grad[name])
                            p.grad = None

            if "state" in planes or "fast_f" in planes:
                obs_bytes = (
                    [BOS_BYTE]
                    + list(feedback_prompt.encode("utf-8"))
                    + list(feedback_target.encode("utf-8"))
                )[-self.backbone.cfg.max_seq_bytes :]
                x_obs = torch.tensor([obs_bytes], dtype=torch.long, device=dev)
                was_training = self.backbone.training
                self.backbone.eval()
                try:
                    with torch.no_grad():
                        _, _, next_state = self.backbone(
                            x_obs, state=state_snapshot.clone(), p_allowed=p_write
                        )
                        if "state" in planes:
                            self.subject_state = next_state.detach()
                        else:
                            updated_state = state_snapshot.clone()
                            for dst, src in zip(
                                updated_state.fast_memories, next_state.fast_memories, strict=True
                            ):
                                dst.copy_(src.detach())
                            self.subject_state = updated_state.detach()
                finally:
                    self.backbone.train(was_training)

            if "episodic" in planes:
                self.episodic_buffer.append(
                    {
                        "event_id": str(event.event_id),
                        "action_ref": str(event.action_ref),
                        "logical_tick": int(self.logical_tick),
                        "provenance": str(event.provenance),
                        "prompt": str(feedback_prompt),
                        "target": str(feedback_target),
                        "reward": float(event.reward),
                        "prediction_error": float(event.prediction_error),
                        "cost": float(event.cost),
                        "updated_planes": [str(pl) for pl in planes],
                    }
                )
                if len(self.episodic_buffer) > self.max_episodic_records:
                    del self.episodic_buffer[
                        : len(self.episodic_buffer) - self.max_episodic_records
                    ]

        try:
            receipt = self.outcome_router.route_event(
                event,
                apply_fn=_apply_planes,
                eval_old_fn=resolved_old_fn,
                eval_new_fn=resolved_new_fn,
            )
        except Exception as exc:
            with torch.no_grad():
                for name, p in mutable_params:
                    p.copy_(param_snapshot[name])
            self.subject_state = state_snapshot.clone()
            self.episodic_buffer = episodic_snapshot
            reason = f"update_exception:{type(exc).__name__}"
            self.action_ledger.record_model_rollback(reason)
            return LearningReceipt(
                schema=LEARNING_SCHEMA,
                receipt_id=f"lr_err_{event.event_id}",
                event_id=event.event_id,
                accepted=False,
                reject_reason=reason,
                updated_planes=(),
                retention_drop=0.0,
                gain=0.0,
                cost=float(event.cost),
            )
        if not receipt.accepted:
            with torch.no_grad():
                for name, p in mutable_params:
                    p.copy_(param_snapshot[name])
            self.subject_state = state_snapshot.clone()
            self.episodic_buffer = episodic_snapshot
            if apply_ran:
                self.action_ledger.record_model_rollback(receipt.reject_reason)
        return receipt

    def propose_and_execute_action(
        self,
        action_id: str,
        *,
        idempotency_key: str,
        intent_digest: str,
        executor_fn: Callable[[], dict[str, Any]],
        goal_revision: int = 1,
        belief_revision: int = 1,
        reward: float = 0.0,
        prediction_error: float = 0.0,
        cost: float = 0.0,
        eval_old_fn: Callable[[], float] | None = None,
        eval_new_fn: Callable[[], float] | None = None,
        apply_learning_fn: Callable[[list[str]], Any] | None = None,
        provenance: ProvenanceKind | None = None,
        feedback_prompt: str | None = None,
        feedback_target: str | None = None,
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        adapt_lr: float = 3e-4,
        adapt_steps: int = 6,
        max_grad_norm: float = 1.0,
        retention_use_live_state: bool = False,
        threat_signal: SensoryThreatSignal | None = None,
    ) -> dict[str, Any]:
        """Execute an external action through 9-state ledger and route verified learning."""
        handled = self.reflex.get_handled_action(
            action_id=action_id, idempotency_key=idempotency_key
        )
        if handled is not None:
            return {
                "schema": SCHEMA,
                "action_id": str(handled.get("action_id", action_id)),
                "state": str(handled.get("state", "rejected")),
                "idempotent_replay": True,
                "blocked_by_reflex": True,
                "reflex_decision": dict(handled),
                "outcome_payload": None,
                "learning_receipt": None,
            }
        if threat_signal is not None:
            bound_signal = replace(
                threat_signal,
                action_id=threat_signal.action_id or action_id,
                idempotency_key=threat_signal.idempotency_key or idempotency_key,
                goal_revision=int(goal_revision),
            )
            decision = self.evaluate_reflex(
                bound_signal,
                record_ledger_on_cutoff=True,
                intent_digest=intent_digest,
                belief_revision=belief_revision,
            )
            if decision.intercepted:
                return {
                    "schema": SCHEMA,
                    "action_id": action_id,
                    "state": ("rejected" if decision.hard_cutoff else "reflex_handled"),
                    "idempotent_replay": False,
                    "blocked_by_reflex": True,
                    "reflex_decision": decision.to_dict(),
                    "outcome_payload": None,
                    "learning_receipt": None,
                }
        rec = self.action_ledger.propose(
            action_id,
            idempotency_key=idempotency_key,
            intent_digest=intent_digest,
            goal_revision=goal_revision,
            belief_revision=belief_revision,
        )
        if rec.state == "rejected":
            return {
                "schema": SCHEMA,
                "action_id": rec.action_id,
                "state": rec.state,
                "idempotent_replay": True,
                "blocked_by_reflex": True,
                "reject_reason": rec.reject_reason,
                "outcome_payload": rec.outcome_payload,
                "learning_receipt": None,
            }
        learning_event_id = f"ext:{rec.action_id}:{rec.receipt_id or f'rc_{rec.action_id}'}"
        if rec.settled_once and (
            learning_event_id in self.completed_action_learning_ids
            or learning_event_id in self.outcome_router.settled_event_ids
            or rec.learning_rejection is not None
        ):
            return {
                "schema": SCHEMA,
                "action_id": rec.action_id,
                "state": rec.state,
                "idempotent_replay": True,
                "outcome_payload": rec.outcome_payload,
                "learning_receipt": None,
            }
        if rec.state in ("dispatched", "unknown", "unresolved"):
            return {
                "schema": SCHEMA,
                "action_id": rec.action_id,
                "state": rec.state,
                "idempotent_replay": True,
                "blocked_reexecution": True,
                "outcome_payload": rec.outcome_payload,
                "learning_receipt": None,
            }
        if rec.state in ("proposed", "prepared") and self.wake_sleep.requires_reverification:
            return {
                "schema": SCHEMA,
                "action_id": rec.action_id,
                "state": rec.state,
                "idempotent_replay": False,
                "blocked_pending_reverification": True,
                "outcome_payload": None,
                "learning_receipt": None,
            }
        learning_input = self.action_ledger.record_learning_input(
            rec.action_id,
            {
                "feedback_prompt": feedback_prompt,
                "feedback_target": feedback_target,
                "provenance": provenance,
                "reward": float(reward),
                "prediction_error": float(prediction_error),
                "cost": float(cost),
                "retention_pairs": list(retention_pairs or ()),
                "adapt_lr": float(adapt_lr),
                "adapt_steps": int(adapt_steps),
                "max_grad_norm": float(max_grad_norm),
                "retention_use_live_state": bool(retention_use_live_state),
                "requires_apply_fn": apply_learning_fn is not None,
                "requires_eval_old_fn": eval_old_fn is not None,
                "requires_eval_new_fn": eval_new_fn is not None,
            },
        )
        if rec.state == "observed" or rec.settled_once:
            payload = dict(rec.outcome_payload or {})
            receipt_id = str(rec.receipt_id or f"rc_{rec.action_id}")
        else:
            if rec.state == "proposed":
                rec = self.action_ledger.prepare(rec.action_id)
            if rec.state == "prepared":
                rec = self.action_ledger.dispatch(rec.action_id)

            try:
                payload = dict(executor_fn())
            except Exception as exc:
                self.action_ledger.mark_unknown(rec.action_id, reason=f"dispatch_error:{exc}")
                self._sync_drives_interaction(prediction_error=1.0, action_cost=cost)
                return {
                    "schema": SCHEMA,
                    "action_id": rec.action_id,
                    "state": "unknown",
                    "error": str(exc),
                    "learning_receipt": None,
                }

            receipt_id = str(payload.get("receipt_id", f"rc_{rec.action_id}"))
            self.action_ledger.observe(
                rec.action_id, receipt_id=receipt_id, outcome_payload=payload
            )

        if not rec.settled_once:
            self.action_ledger.settle(rec.action_id)
        if (
            (learning_input["requires_apply_fn"] and apply_learning_fn is None)
            or (learning_input["requires_eval_old_fn"] and eval_old_fn is None)
            or (learning_input["requires_eval_new_fn"] and eval_new_fn is None)
        ):
            return {
                "schema": SCHEMA,
                "action_id": rec.action_id,
                "state": rec.state,
                "idempotent_replay": True,
                "learning_pending": True,
                "reason": "learning_callbacks_required",
                "outcome_payload": payload,
                "learning_receipt": None,
            }
        stored_provenance = learning_input["provenance"]
        resolved_provenance = cast(
            ProvenanceKind,
            (
                stored_provenance
                if stored_provenance is not None
                else payload.get("provenance", "real")
            ),
        )
        stored_prompt = learning_input["feedback_prompt"]
        stored_target = learning_input["feedback_target"]
        resolved_prompt = str(
            stored_prompt if stored_prompt is not None else payload.get("feedback_prompt", "")
        )
        resolved_target = str(
            stored_target if stored_target is not None else payload.get("feedback_target", "")
        )
        reward = float(learning_input["reward"])
        prediction_error = float(learning_input["prediction_error"])
        cost = float(learning_input["cost"])
        retention_pairs = [tuple(pair) for pair in learning_input["retention_pairs"]]
        adapt_lr = float(learning_input["adapt_lr"])
        adapt_steps = int(learning_input["adapt_steps"])
        max_grad_norm = float(learning_input["max_grad_norm"])
        retention_use_live_state = bool(learning_input["retention_use_live_state"])

        event = VerifiedOutcomeEvent(
            event_id=f"ext:{rec.action_id}:{receipt_id}",
            action_ref=rec.action_id,
            provenance=resolved_provenance,
            authorized=bool(payload.get("authorized", True)),
            reward=float(reward),
            prediction_error=float(prediction_error),
            cost=float(cost),
        )
        if apply_learning_fn is None and resolved_target:
            learning_receipt = self.consolidate_verified_outcome(
                event,
                feedback_prompt=resolved_prompt,
                feedback_target=resolved_target,
                retention_pairs=retention_pairs,
                eval_old_fn=eval_old_fn,
                eval_new_fn=eval_new_fn,
                adapt_lr=adapt_lr,
                adapt_steps=adapt_steps,
                max_grad_norm=max_grad_norm,
                retention_use_live_state=retention_use_live_state,
            )
        elif apply_learning_fn is not None:
            learning_receipt = self.consolidate_verified_outcome(
                event,
                feedback_prompt=resolved_prompt,
                feedback_target=resolved_target,
                apply_learning_fn=apply_learning_fn,
                eval_old_fn=eval_old_fn or (lambda: 1.0),
                eval_new_fn=eval_new_fn or (lambda: 1.0 + max(0.0, float(reward))),
            )
        else:
            learning_receipt = self.outcome_router.route_event(
                event,
                apply_fn=lambda _planes: None,
                eval_old_fn=eval_old_fn or (lambda: 1.0),
                eval_new_fn=eval_new_fn or (lambda: 1.0),
            )
        if not learning_receipt.reject_reason.startswith("update_exception:"):
            if not learning_receipt.accepted:
                self.action_ledger.record_learning_rejection(
                    rec.action_id, asdict(learning_receipt)
                )
            self.completed_action_learning_ids.add(event.event_id)
        self._sync_drives_interaction(
            prediction_error=abs(float(prediction_error)),
            action_cost=cost,
        )
        return {
            "schema": SCHEMA,
            "action_id": rec.action_id,
            "state": self.action_ledger.records[rec.action_id].state,
            "idempotent_replay": False,
            "outcome_payload": payload,
            "learning_receipt": learning_receipt,
        }

    def _sync_subject_state_after_growth(self, new_backbone: TaijiNativeCognitiveBackbone) -> None:
        bsz = self.subject_state.h_states[0].shape[0]
        dev = new_backbone.encoder.byte_emb.weight.device
        fresh = new_backbone.init_state(bsz, device=dev)
        for i, h in enumerate(self.subject_state.h_states):
            if i < len(fresh.h_states):
                fresh.h_states[i].copy_(h.to(device=dev, dtype=fresh.h_states[i].dtype))
        for i, f in enumerate(self.subject_state.fast_memories):
            if i < len(fresh.fast_memories):
                fresh.fast_memories[i].copy_(f.to(device=dev, dtype=fresh.fast_memories[i].dtype))
        for i, grp_m in enumerate(new_backbone.groups):
            grp = grp_m
            if isinstance(grp, StatefulNeuralGroup) and i < len(self.subject_state.unit_z):
                old_z = self.subject_state.unit_z[i]
                old_a = self.subject_state.unit_a[i]
                keep = min(int(old_z.shape[1]), int(fresh.unit_z[i].shape[1]))
                fresh.unit_z[i][:, :keep].copy_(
                    old_z[:, :keep].to(device=dev, dtype=fresh.unit_z[i].dtype)
                )
                fresh.unit_a[i][:, :keep].copy_(
                    old_a[:, :keep].to(device=dev, dtype=fresh.unit_a[i].dtype)
                )
        if self.subject_state.wb_cache is not None and fresh.wb_cache is not None:
            fresh.wb_cache = WorkingBufferCache(
                k_raw=self.subject_state.wb_cache.k_raw.detach().to(device=dev),
                v=self.subject_state.wb_cache.v.detach().to(device=dev),
                alive=self.subject_state.wb_cache.alive.detach().to(device=dev),
            )
        self.subject_state = fresh.detach()
        if hasattr(self, "system1_reflex") and self.system1_reflex is not None:
            self.system1_reflex.backbone = new_backbone
            self.system1_reflex._tick_cache = None
            self.system1_reflex._cached_grp0 = None
            self.system1_reflex._cached_key = None

    def governed_growth_step(
        self,
        val_loss: float,
        step: int,
        *,
        adapt_fn: Callable[[TaijiNativeCognitiveBackbone], None],
        eval_old_fn: Callable[[TaijiNativeCognitiveBackbone], float],
        eval_new_fn: Callable[[TaijiNativeCognitiveBackbone], float],
        sample_input: torch.Tensor | None = None,
        probe_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        policy_path: str | Path | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Propose, shadow-verify, route via `OutcomeRouter`, and commit iff gates pass."""
        if policy_path is not None:
            self.growth_controller.refresh_policy(policy_path)
        proposal = self.growth_controller.propose_action(self.backbone, val_loss, step=step)
        old_handles = self.backbone.snapshot_param_handles() if optimizer is not None else None
        next_backbone, receipt = self.growth_controller.run_shadow_growth_cycle(
            self.backbone,
            proposal,
            adapt_fn=adapt_fn,
            eval_old_fn=eval_old_fn,
            eval_new_fn=eval_new_fn,
            sample_input=sample_input,
            probe_batch=probe_batch,
            outcome_router=self.outcome_router,
            seed=seed,
        )
        if receipt.get("accepted"):
            self.backbone = next_backbone
            self._sync_subject_state_after_growth(next_backbone)
            if optimizer is not None and old_handles is not None:
                receipt["optimizer_migration"] = next_backbone.migrate_adamw_state_(
                    optimizer, old_handles
                )
        else:
            self.action_ledger.record_model_rollback(
                str(receipt.get("reject_reason", "shadow_rejected"))
            )
        return receipt

    def reconcile_observed_actions(self) -> list[str]:
        """Settle all durably observed actions without re-executing external executors."""
        settled_ids: list[str] = []
        for aid, rec in list(self.action_ledger.records.items()):
            if rec.state == "observed" and not rec.settled_once:
                self.action_ledger.settle(aid)
                settled_ids.append(aid)
        if settled_ids:
            self._sync_drives_interaction()
        return settled_ids

    def commit_timeline(
        self,
        *,
        state_dir: str | Path | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        save_rng: bool = True,
        fail_before_replace: bool = False,
    ) -> SubjectCommitManifest:
        """Atomically commit full subject timeline, ledger & optional RNG/optimizer state."""
        return commit_subject_timeline(
            self,
            state_dir=state_dir,
            optimizer=optimizer,
            save_rng=save_rng,
            fail_before_replace=fail_before_replace,
        )

    @classmethod
    def recover_from_dir(
        cls,
        state_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
        restore_rng: bool = True,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[TaijiNativeRuntime, dict[str, Any]]:
        """Recover consistent subject timeline & perform 4-boundary in-flight action recovery."""
        return recover_subject_timeline(
            cls,
            state_dir=state_dir,
            device=device,
            restore_rng=restore_rng,
            optimizer=optimizer,
        )

    def _build_save_payload(self, *, commit_id: int | None = None) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "commit_id": int(commit_id if commit_id is not None else self.commit_id),
            "subject_id": self.subject_id,
            "logical_tick": self.logical_tick,
            "tri_clock": self.clock.to_dict(),
            "drives": self.drives.to_dict(),
            "goals": {gid: g.to_dict() for gid, g in self.goals.items()},
            "wakeups": {wid: w.to_dict() for wid, w in self.wakeups.items()},
            "backbone_checkpoint_meta": dict(self.backbone_checkpoint_meta),
            "capsule": self.backbone.export_capsule(),
            "subject_state": self.subject_state.to_dict(),
            "growth_policy": self.growth_controller.policy.to_dict(),
            "learning_policy": asdict(self.outcome_router.policy),
            "completed_action_learning_ids": sorted(self.completed_action_learning_ids),
            "settled_event_ids": sorted(self.outcome_router.settled_event_ids),
            "max_episodic_records": self.max_episodic_records,
            "episodic_buffer": [dict(r) for r in self.episodic_buffer],
            "max_life_history": self.max_life_history,
            "life_history": [dict(r) for r in self.life_history],
            "self_expression_log": [dict(r) for r in self.self_expression_log],
            "wake_sleep": self.wake_sleep.to_dict(),
            "reflex_distiller": self.reflex_distiller.to_dict(),
            "reflex": self.reflex.to_dict(),
            "system1_enabled": bool(self.system1_reflex.enabled),
            "fast_reflex_head": {
                k: v.detach().cpu().clone() for k, v in self.fast_reflex_head.state_dict().items()
            },
            "fast_reflex_head_meta": self.fast_reflex_head.export_meta(),
            "value_head": {
                k: v.detach().cpu().clone() for k, v in self.value_head.state_dict().items()
            },
            "multimodal_adapter": {
                k: v.detach().cpu().clone() for k, v in self.multimodal_adapter.state_dict().items()
            },
        }

    def save(self, ckpt_path: str | Path) -> Path:
        """Atomically persist backbone capsule, subject state, policy, and router state."""
        target = Path(ckpt_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self._build_save_payload()
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)
        return target

    @classmethod
    def load(
        cls,
        ckpt_path: str | Path,
        *,
        state_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> TaijiNativeRuntime:
        """Restore `TaijiNativeRuntime` (`weights_only=True`) preserving identity & state."""
        dev = torch.device(device)
        payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported runtime checkpoint schema: {payload.get('schema')}")
        backbone = TaijiNativeCognitiveBackbone.from_capsule(payload["capsule"]).to(dev)
        policy = NativeGrowthPolicy.from_dict(payload.get("growth_policy", {}))
        raw_episodic = payload.get("episodic_buffer")
        raw_clock = payload.get("tri_clock")
        saved_tick = int(payload.get("logical_tick", 0))
        loaded_clock = (
            TriClock.from_dict(raw_clock)
            if isinstance(raw_clock, dict)
            else TriClock(neural_step=saved_tick)
        )
        raw_drives = payload.get("drives")
        loaded_drives = (
            HomeostaticDriveState.from_dict(raw_drives)
            if isinstance(raw_drives, dict)
            else HomeostaticDriveState(
                last_env_time_s=loaded_clock.env_time_s,
                last_neural_step=loaded_clock.neural_step,
            )
        )
        raw_goals = payload.get("goals")
        loaded_goals = (
            {str(gid): GoalRevisionState.from_dict(gd) for gid, gd in raw_goals.items()}
            if isinstance(raw_goals, dict)
            else {}
        )
        raw_wakeups = payload.get("wakeups")
        loaded_wakeups = (
            {str(wid): WakeupCondition.from_dict(wd) for wid, wd in raw_wakeups.items()}
            if isinstance(raw_wakeups, dict)
            else {}
        )
        rt = cls(
            backbone,
            state_dir=state_dir,
            growth_policy=policy,
            learning_policy=LearningPermissionPolicy(**payload.get("learning_policy", {})),
            subject_id=str(payload.get("subject_id", "taiji-subject-0")),
            logical_tick=saved_tick,
            tri_clock=loaded_clock,
            drives=loaded_drives,
            goals=loaded_goals,
            wakeups=loaded_wakeups,
            backbone_checkpoint_meta=(
                dict(payload["backbone_checkpoint_meta"])
                if isinstance(payload.get("backbone_checkpoint_meta"), dict)
                else {}
            ),
            max_episodic_records=int(payload.get("max_episodic_records", 256)),
            episodic_buffer=raw_episodic if isinstance(raw_episodic, list) else None,
            max_life_history=int(payload.get("max_life_history", 256)),
            life_history=(
                payload.get("life_history")
                if isinstance(payload.get("life_history"), list)
                else None
            ),
            self_expression_log=(
                payload.get("self_expression_log")
                if isinstance(payload.get("self_expression_log"), list)
                else None
            ),
            wake_sleep=(
                WakeSleepConsolidator.from_dict(payload["wake_sleep"], device=dev)
                if isinstance(payload.get("wake_sleep"), dict)
                else None
            ),
            commit_id=int(payload.get("commit_id", 0)),
            reflex_arbitrator=(
                ReflexArbitrator.from_dict(payload["reflex"])
                if isinstance(payload.get("reflex"), dict)
                else None
            ),
            enable_system1=bool(payload.get("system1_enabled", True)),
            reflex_distiller=(
                ReflexDistiller.from_dict(payload["reflex_distiller"], device=dev)
                if isinstance(payload.get("reflex_distiller"), dict)
                else None
            ),
        )
        if isinstance(payload.get("subject_state"), dict):
            rt.subject_state = NativeSubjectState.from_dict(payload["subject_state"], device=dev)
        if isinstance(payload.get("value_head"), dict):
            additive_vh_keys = {
                "context_proj.weight",
                "context_proj.bias",
                "candidate_proj.weight",
                "candidate_proj.bias",
                "prob_head.weight",
                "prob_head.bias",
                "log_temperature",
            }
            load_res = rt.value_head.load_state_dict(payload["value_head"], strict=False)
            if load_res.unexpected_keys:
                raise RuntimeError(f"Unexpected value_head keys: {load_res.unexpected_keys}")
            missing_core = [k for k in load_res.missing_keys if k not in additive_vh_keys]
            if missing_core:
                raise RuntimeError(f"Missing core value_head keys: {missing_core}")
        rt.value_head = rt.value_head.to(dev)
        if isinstance(payload.get("multimodal_adapter"), dict):
            rt.multimodal_adapter.load_state_dict(payload["multimodal_adapter"], strict=True)
        rt.multimodal_adapter = rt.multimodal_adapter.to(dev)
        if isinstance(payload.get("fast_reflex_head"), dict):
            raw_fh_meta = payload.get("fast_reflex_head_meta")
            rt.fast_reflex_head.load_from_state_dict_and_meta(
                payload["fast_reflex_head"],
                raw_fh_meta if isinstance(raw_fh_meta, dict) else None,
                device=dev,
            )
        rt.fast_reflex_head = rt.fast_reflex_head.to(dev)
        rt.system1_reflex.head = rt.fast_reflex_head
        rt.outcome_router.settled_event_ids.update(payload.get("settled_event_ids", []))
        rt.completed_action_learning_ids.update(payload.get("completed_action_learning_ids", []))
        return rt
