"""Wake-Sleep Consolidation & Versioned Experience Revision/Revocation (`taiji-wake-sleep-v1`).

Enforces daytime-vs-nighttime memory separation and R1 §3.4 revision/revocation rules:
  * Wake phase writes only into fast volatile state (`F_mem` + `H/z/a`) and the versioned
    experience ledger (`ExperienceRecord`), leaving slow/medium weights frozen;
  * Sleep phase consolidates prioritized verified `"real"` daytime facts into `medium_psi`
    under `OutcomeRouter` retention gates, releases `F_mem` saturation, and optionally runs
    `NativeGrowthController.run_shadow_recycle_cycle`;
  * Fact superseding (`superseded`) and source revocation (`revoked`) exclude invalid sources
    immediately, roll back contaminated `medium_psi` consolidation batches, and rebuild internal
    state from the clean base via replay (or honestly report degraded reset on eviction).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from taiji.development_learning import ProvenanceKind, VerifiedOutcomeEvent
from taiji.event_contract import SourceKind, source_kind_to_provenance
from taiji.native_cognitive_backbone import (
    BOS_BYTE,
    PAD_BYTE,
    NativeSubjectState,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_homeostasis import HomeostaticDriveState

if TYPE_CHECKING:
    from taiji.native_runtime import TaijiNativeRuntime

SCHEMA = "taiji-wake-sleep-v1"

RecordStatus = Literal["active", "superseded", "revoked"]

_MEDIUM_PSI_MARKERS: tuple[str, ...] = (
    "psi_u",
    "psi_v",
    "fast_",
    "byte_fast",
    "copy_head",
)


def _select_medium_psi(
    backbone: TaijiNativeCognitiveBackbone,
) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, param)
        for name, param in backbone.named_parameters()
        if any(m in name for m in _MEDIUM_PSI_MARKERS)
    ]


def _encode_pt(
    prompt: str,
    target: str,
    max_seq_bytes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_b = list(prompt.encode("utf-8"))
    target_b = list(target.encode("utf-8"))
    if not target_b:
        raise ValueError("Experience target must encode to at least 1 UTF-8 byte")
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
def _score_pairs_cold(
    backbone: TaijiNativeCognitiveBackbone,
    pairs: Sequence[tuple[str, str]],
) -> float:
    if not pairs:
        return 0.0
    dev = backbone.encoder.byte_emb.weight.device
    was_training = backbone.training
    backbone.eval()
    try:
        scores: list[float] = []
        for prompt, target in pairs:
            x, y = _encode_pt(prompt, target, backbone.cfg.max_seq_bytes, dev)
            cold = backbone.init_state(1, device=dev)
            _, loss, _ = backbone(x, state=cold, labels=y, p_allowed=0.0)
            assert loss is not None
            scores.append(-float(loss.item()))
        return float(sum(scores) / len(scores))
    finally:
        backbone.train(was_training)


@dataclass
class ExperienceRecord:
    """Versioned daytime experience record with provenance, validity window & consolidation tag."""

    record_id: str
    event_id: str
    source_id: str
    fact_key: str = ""
    version: int = 1
    status: RecordStatus = "active"
    superseded_by: str = ""
    revoke_reason: str = ""
    source_kind: SourceKind = "real_observation"
    provenance: ProvenanceKind = "real"
    authorized: bool = True
    prompt: str = ""
    target: str = ""
    reward: float = 0.0
    prediction_error: float = 0.0
    env_time_s: float = 0.0
    event_seq: int = 0
    valid_from_env_time_s: float = 0.0
    valid_until_env_time_s: float | None = None
    consolidated_batch_id: str = ""

    def priority_score(self) -> float:
        return abs(float(self.prediction_error)) + 0.5 * abs(float(self.reward)) + 0.1

    def is_valid_at(self, env_time_s: float) -> bool:
        if self.status != "active" or self.provenance != "real" or not self.authorized:
            return False
        return self.valid_until_env_time_s is None or float(env_time_s) <= float(
            self.valid_until_env_time_s
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperienceRecord:
        raw_until = data.get("valid_until_env_time_s")
        return cls(
            record_id=str(data["record_id"]),
            event_id=str(data["event_id"]),
            source_id=str(data["source_id"]),
            fact_key=str(data.get("fact_key", "")),
            version=int(data.get("version", 1)),
            status=cast(RecordStatus, str(data.get("status", "active"))),
            superseded_by=str(data.get("superseded_by", "")),
            revoke_reason=str(data.get("revoke_reason", "")),
            source_kind=cast(SourceKind, str(data.get("source_kind", "real_observation"))),
            provenance=cast(ProvenanceKind, str(data.get("provenance", "real"))),
            authorized=bool(data.get("authorized", True)),
            prompt=str(data.get("prompt", "")),
            target=str(data.get("target", "")),
            reward=float(data.get("reward", 0.0)),
            prediction_error=float(data.get("prediction_error", 0.0)),
            env_time_s=float(data.get("env_time_s", 0.0)),
            event_seq=int(data.get("event_seq", 0)),
            valid_from_env_time_s=float(data.get("valid_from_env_time_s", 0.0)),
            valid_until_env_time_s=float(raw_until) if raw_until is not None else None,
            consolidated_batch_id=str(data.get("consolidated_batch_id", "")),
        )


@dataclass
class ConsolidationBatchMeta:
    """Sleep consolidation provenance batch with exact pre-update `medium_psi` snapshot."""

    batch_id: str
    env_time_s: float
    record_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    pre_batch_psi: dict[str, torch.Tensor]
    gain: float
    retention_drop: float
    accepted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": str(self.batch_id),
            "env_time_s": float(self.env_time_s),
            "record_ids": list(self.record_ids),
            "source_ids": list(self.source_ids),
            "pre_batch_psi": {k: v.detach().cpu().clone() for k, v in self.pre_batch_psi.items()},
            "gain": float(self.gain),
            "retention_drop": float(self.retention_drop),
            "accepted": bool(self.accepted),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device | None = None
    ) -> ConsolidationBatchMeta:
        raw_psi = dict(data.get("pre_batch_psi", {}))
        psi_map = {
            str(k): (v.to(device=device).clone() if device is not None else v.clone())
            for k, v in raw_psi.items()
        }
        return cls(
            batch_id=str(data["batch_id"]),
            env_time_s=float(data.get("env_time_s", 0.0)),
            record_ids=tuple(str(r) for r in data.get("record_ids", ())),
            source_ids=tuple(str(s) for s in data.get("source_ids", ())),
            pre_batch_psi=psi_map,
            gain=float(data.get("gain", 0.0)),
            retention_drop=float(data.get("retention_drop", 0.0)),
            accepted=bool(data.get("accepted", True)),
        )


class WakeSleepConsolidator:
    """Daytime fast-memory intake, nighttime prioritized consolidation, and clean revocation."""

    def __init__(self, *, max_records: int = 256, max_batches: int = 8) -> None:
        self.max_records = max(1, int(max_records))
        self.max_batches = max(1, int(max_batches))
        self.records: list[ExperienceRecord] = []
        self.consolidation_batches: list[ConsolidationBatchMeta] = []
        # Evicted prefix contributions survive every retained rollback snapshot.
        self.param_recovery_gap_source_ids: set[str] = set()
        self.revoked_source_ids: set[str] = set()
        self.clean_state_base: NativeSubjectState | None = None
        self.clean_state_base_event_seq: int = 0
        self.evicted_any_since_clean_base: bool = False
        self.requires_reverification: bool = False
        self._record_counter: int = 0
        self._batch_counter: int = 0

    def record_wake_experience(
        self,
        runtime: TaijiNativeRuntime,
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
        """Record verified daytime experience into volatile `F_mem` only (zero param updates)."""
        prov = source_kind_to_provenance(source_kind)
        if prov != "real":
            return {
                "accepted_for_memory": False,
                "reason": f"forbidden_source_kind:{source_kind}",
                "record_id": "",
            }
        if not authorized:
            return {
                "accepted_for_memory": False,
                "reason": "unauthorized",
                "record_id": "",
            }
        if source_id in self.revoked_source_ids:
            return {
                "accepted_for_memory": False,
                "reason": f"revoked_source:{source_id}",
                "record_id": "",
            }

        if self.clean_state_base is None:
            self.clean_state_base = runtime.subject_state.clone()
            self.clean_state_base_event_seq = int(runtime.clock.event_seq)

        self._record_counter += 1
        rec_id = f"exp_{self._record_counter}"
        superseded_ids: list[str] = []
        next_ver = 1
        if fact_key:
            matching = [r for r in self.records if r.fact_key == fact_key]
            if matching:
                next_ver = max(r.version for r in matching) + 1
                for old_r in matching:
                    if old_r.status == "active":
                        old_r.status = "superseded"
                        old_r.superseded_by = rec_id
                        superseded_ids.append(old_r.record_id)

        runtime.clock.advance_event()
        rec = ExperienceRecord(
            record_id=rec_id,
            event_id=f"wake:{rec_id}",
            source_id=str(source_id),
            fact_key=str(fact_key),
            version=next_ver,
            status="active",
            source_kind=source_kind,
            provenance=prov,
            authorized=True,
            prompt=str(prompt),
            target=str(target),
            reward=float(reward),
            prediction_error=float(prediction_error),
            env_time_s=float(runtime.clock.env_time_s),
            event_seq=int(runtime.clock.event_seq),
            valid_from_env_time_s=float(runtime.clock.env_time_s),
            valid_until_env_time_s=valid_until_env_time_s,
        )

        # Daytime fast-only (`p_allowed=1.0`) state/F_mem write without EOS_BYTE or parameter grads.
        dev = runtime.backbone.encoder.byte_emb.weight.device
        obs_bytes = ([BOS_BYTE] + list(prompt.encode("utf-8")) + list(target.encode("utf-8")))[
            -runtime.backbone.cfg.max_seq_bytes :
        ]
        x_obs = torch.tensor([obs_bytes], dtype=torch.long, device=dev)
        was_training = runtime.backbone.training
        runtime.backbone.eval()
        try:
            with torch.no_grad():
                _, _, next_state = runtime.backbone(
                    x_obs, state=runtime.subject_state, p_allowed=1.0
                )
        finally:
            runtime.backbone.train(was_training)

        runtime.subject_state = next_state.detach()
        runtime.clock.advance_neural(1)
        runtime._sync_drives_interaction(
            prediction_error=abs(float(prediction_error)), neural_cost=0.03
        )

        self.records.append(rec)
        if len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]
            self.evicted_any_since_clean_base = True

        return {
            "accepted_for_memory": True,
            "record_id": rec.record_id,
            "version": rec.version,
            "superseded_ids": superseded_ids,
            "fmem_saturation": float(runtime.drives.fast_memory_saturation),
        }

    def active_copy_records(self, env_time_s: float) -> list[str]:
        """Return only active, unrevoked, non-superseded, non-expired texts for U2 copy."""
        return [f"{r.prompt}{r.target}" for r in self.records if r.is_valid_at(float(env_time_s))]

    def run_sleep_consolidation(
        self,
        runtime: TaijiNativeRuntime,
        *,
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        max_replay_records: int = 8,
        adapt_lr: float = 4e-4,
        adapt_steps: int = 8,
        max_grad_norm: float = 1.0,
        fmem_decay: float = 0.15,
        sleep_env_s: float = 25.0,
        run_shadow_recycle: bool = False,
        target_records: Sequence[ExperienceRecord] | None = None,
    ) -> dict[str, Any]:
        """Consolidate prioritized verified wake records into `medium_psi` and release `F_mem`."""
        now_t = float(runtime.clock.env_time_s)
        if target_records is not None:
            selected = [r for r in target_records if r.is_valid_at(now_t)]
        else:
            candidates = [
                r for r in self.records if r.is_valid_at(now_t) and not r.consolidated_batch_id
            ]
            candidates.sort(key=lambda r: r.priority_score(), reverse=True)
            selected = candidates[: max(1, int(max_replay_records))]

        if not selected:
            return {
                "accepted": False,
                "reason": "no_unconsolidated_active_records",
                "cold_gain": 0.0,
                "retention_drop": 0.0,
            }

        self._batch_counter += 1
        batch_id = f"sleep_b_{self._batch_counter}"
        selected_pairs = [(r.prompt, r.target) for r in selected]
        medium_params = _select_medium_psi(runtime.backbone)
        pre_batch_psi = {name: p.detach().clone() for name, p in medium_params}
        pre_state = runtime.subject_state.clone()
        fmem_sat_before = HomeostaticDriveState.compute_fmem_saturation(
            runtime.subject_state.fast_memories, runtime.backbone.cfg.fast_radius
        )

        def _eval_old() -> float:
            return _score_pairs_cold(runtime.backbone, retention_pairs or ())

        def _eval_new() -> float:
            return _score_pairs_cold(runtime.backbone, selected_pairs)

        def _apply_sleep_psi(planes: list[str]) -> None:
            if "medium_psi" not in planes or not medium_params or int(adapt_steps) <= 0:
                return
            dev = runtime.backbone.encoder.byte_emb.weight.device
            encoded = [
                _encode_pt(p, t, runtime.backbone.cfg.max_seq_bytes, dev) for p, t in selected_pairs
            ]
            orig_req = {name: p.requires_grad for name, p in runtime.backbone.named_parameters()}
            was_training = runtime.backbone.training
            try:
                for _, p in runtime.backbone.named_parameters():
                    p.requires_grad_(False)
                opt_params = [p for _, p in medium_params]
                for p in opt_params:
                    p.requires_grad_(True)
                runtime.backbone.train()
                opt = torch.optim.AdamW(opt_params, lr=float(adapt_lr), weight_decay=0.0)
                for _ in range(int(adapt_steps)):
                    opt.zero_grad(set_to_none=True)
                    loss_acc = torch.zeros((), device=dev)
                    valid_cnt = 0
                    for byte_ids, labels in encoded:
                        cold = runtime.backbone.init_state(1, device=dev)
                        _, loss, _ = runtime.backbone(
                            byte_ids, state=cold, labels=labels, p_allowed=0.0
                        )
                        if loss is not None and bool(torch.isfinite(loss).item()):
                            loss_acc = loss_acc + loss
                            valid_cnt += 1
                    if valid_cnt > 0:
                        (loss_acc / valid_cnt).backward()
                        torch.nn.utils.clip_grad_norm_(opt_params, float(max_grad_norm))
                        opt.step()
            finally:
                runtime.backbone.train(was_training)
                for name, p in runtime.backbone.named_parameters():
                    p.requires_grad_(orig_req[name])
                    p.grad = None

        mean_reward = float(sum(r.reward for r in selected) / len(selected))
        mean_pe = float(sum(abs(r.prediction_error) for r in selected) / len(selected))
        outcome_ev = VerifiedOutcomeEvent(
            event_id=f"sleep:{batch_id}",
            action_ref=batch_id,
            provenance="real",
            authorized=True,
            reward=mean_reward,
            prediction_error=mean_pe,
            cost=0.0,
        )
        receipt = runtime.outcome_router.route_event(
            outcome_ev,
            apply_fn=_apply_sleep_psi,
            eval_old_fn=_eval_old,
            eval_new_fn=_eval_new,
        )
        if not receipt.accepted:
            with torch.no_grad():
                for name, p in medium_params:
                    p.copy_(pre_batch_psi[name])
            runtime.subject_state = pre_state.clone()
            runtime.action_ledger.record_model_rollback(receipt.reject_reason)
            return {
                "accepted": False,
                "batch_id": batch_id,
                "reject_reason": receipt.reject_reason,
                "cold_gain": receipt.gain,
                "retention_drop": receipt.retention_drop,
                "fmem_sat_before": fmem_sat_before,
                "fmem_sat_after": fmem_sat_before,
            }

        for r in selected:
            r.consolidated_batch_id = batch_id

        self.consolidation_batches.append(
            ConsolidationBatchMeta(
                batch_id=batch_id,
                env_time_s=now_t,
                record_ids=tuple(r.record_id for r in selected),
                source_ids=tuple(sorted({r.source_id for r in selected})),
                pre_batch_psi={k: v.detach().cpu().clone() for k, v in pre_batch_psi.items()},
                gain=float(receipt.gain),
                retention_drop=float(receipt.retention_drop),
                accepted=True,
            )
        )
        if len(self.consolidation_batches) > self.max_batches:
            evicted_count = len(self.consolidation_batches) - self.max_batches
            for batch in self.consolidation_batches[:evicted_count]:
                self.param_recovery_gap_source_ids.update(batch.source_ids)
            del self.consolidation_batches[:evicted_count]

        # Release fast-memory saturation and recover sleep homeostatic drives.
        decay = max(0.0, min(1.0, float(fmem_decay)))
        if decay < 1.0:
            decayed_state = runtime.subject_state.clone()
            for f_t in decayed_state.fast_memories:
                f_t.mul_(decay)
            runtime.subject_state = decayed_state.detach()

        dt_sleep = max(0.0, float(sleep_env_s))
        if dt_sleep > 0.0:
            runtime.clock.advance_env_time(runtime.clock.env_time_s + dt_sleep)

        fmem_sat_after = HomeostaticDriveState.compute_fmem_saturation(
            runtime.subject_state.fast_memories, runtime.backbone.cfg.fast_radius
        )
        runtime.drives.update_from_wait_or_rest(
            dt_env_s=dt_sleep,
            fmem_saturation=fmem_sat_after,
            unresolved_count=len(runtime.unresolved_action_ids()),
            is_sleep=True,
            env_time_s=runtime.clock.env_time_s,
            neural_step=runtime.clock.neural_step,
        )

        rec_receipt: dict[str, Any] | None = None
        if run_shadow_recycle and retention_pairs:
            ret_pairs = list(retention_pairs)
            bb_dev = runtime.backbone.encoder.byte_emb.weight.device
            probe_xbs: list[torch.Tensor] = []
            for p_txt, t_txt in ret_pairs[:4]:
                if p_txt and t_txt:
                    xb_p, _ = _encode_pt(p_txt, t_txt, runtime.backbone.cfg.max_seq_bytes, bb_dev)
                    probe_xbs.append(xb_p)
            next_bb, rec_receipt = runtime.growth_controller.run_shadow_recycle_cycle(
                runtime.backbone,
                eval_old_fn=lambda m: _score_pairs_cold(m, ret_pairs),
                probe_inputs=probe_xbs,
                outcome_router=None,
            )
            if rec_receipt.get("accepted"):
                runtime.backbone = next_bb
                runtime._sync_subject_state_after_growth(next_bb)

        return {
            "accepted": True,
            "batch_id": batch_id,
            "cold_gain": float(receipt.gain),
            "retention_drop": float(receipt.retention_drop),
            "fmem_sat_before": float(fmem_sat_before),
            "fmem_sat_after": float(fmem_sat_after),
            "consolidated_record_ids": [r.record_id for r in selected],
            "shadow_recycle": rec_receipt,
        }

    def revoke_source(
        self,
        runtime: TaijiNativeRuntime,
        source_id: str,
        *,
        reason: str = "source_invalidated",
        retention_pairs: Sequence[tuple[str, str]] | None = None,
        adapt_lr: float = 4e-4,
        adapt_steps: int = 8,
    ) -> dict[str, Any]:
        """Revoke a source while preserving evidence gaps and unresolved reverification requirements."""
        self.revoked_source_ids.add(str(source_id))
        revoked_ids: list[str] = []
        for r in self.records:
            if r.source_id == source_id and r.status != "revoked":
                r.status = "revoked"
                r.revoke_reason = str(reason)
                revoked_ids.append(r.record_id)

        # 1. Roll back any consolidation batch that included `source_id`, then re-consolidate clean ones.
        param_rolled_back = False
        reconsolidated_clean_ids: list[str] = []
        contaminated_idx = next(
            (i for i, b in enumerate(self.consolidation_batches) if source_id in b.source_ids),
            None,
        )
        if contaminated_idx is not None:
            param_rolled_back = True
            snap_psi = self.consolidation_batches[contaminated_idx].pre_batch_psi
            medium_params = _select_medium_psi(runtime.backbone)
            with torch.no_grad():
                for name, p in medium_params:
                    if name in snap_psi:
                        p.copy_(snap_psi[name].to(device=p.device, dtype=p.dtype))
            removed_batches = self.consolidation_batches[contaminated_idx:]
            removed_ids = {b.batch_id for b in removed_batches}
            self.consolidation_batches = self.consolidation_batches[:contaminated_idx]
            for r in self.records:
                if r.consolidated_batch_id in removed_ids:
                    r.consolidated_batch_id = ""
            now_t = float(runtime.clock.env_time_s)
            clean_to_reapply = [
                r for r in self.records if not r.consolidated_batch_id and r.is_valid_at(now_t)
            ]
            if clean_to_reapply:
                re_res = self.run_sleep_consolidation(
                    runtime,
                    retention_pairs=retention_pairs,
                    adapt_lr=adapt_lr,
                    adapt_steps=adapt_steps,
                    fmem_decay=1.0,
                    sleep_env_s=0.0,
                    run_shadow_recycle=False,
                    target_records=clean_to_reapply,
                )
                if re_res.get("accepted"):
                    reconsolidated_clean_ids = list(re_res.get("consolidated_record_ids", []))

        # A retained rollback cannot remove this source's evicted prefix contributions.
        param_recovery_incomplete = source_id in self.param_recovery_gap_source_ids

        # 2. State-level reconstruction from clean base (or honest degraded reset if evicted).
        dev = runtime.backbone.encoder.byte_emb.weight.device
        if (
            self.clean_state_base is None
            or self.evicted_any_since_clean_base
            or param_recovery_incomplete
        ):
            runtime.subject_state = runtime.backbone.init_state(1, device=dev)
            self.requires_reverification = True
            runtime.action_ledger.record_model_rollback(f"degraded_revoke:{source_id}:{reason}")
            fmem_sat = HomeostaticDriveState.compute_fmem_saturation(
                runtime.subject_state.fast_memories, runtime.backbone.cfg.fast_radius
            )
            runtime.drives.fast_memory_saturation = fmem_sat
            return {
                "source_id": str(source_id),
                "recovery_mode": "degraded_reset_and_reverify_required",
                "exact_unlearning_guaranteed": False,
                "requires_reverification": True,
                "param_rolled_back": param_rolled_back,
                "param_recovery_incomplete": param_recovery_incomplete,
                "revoked_record_ids": revoked_ids,
                "replayed_record_ids": [],
                "reconsolidated_record_ids": reconsolidated_clean_ids,
            }

        now_t = float(runtime.clock.env_time_s)
        valid_to_replay = sorted(
            (r for r in self.records if r.is_valid_at(now_t)),
            key=lambda r: (r.event_seq, r.env_time_s),
        )
        rebuilt = self.clean_state_base.clone()
        replayed_ids: list[str] = []
        was_training = runtime.backbone.training
        runtime.backbone.eval()
        try:
            with torch.no_grad():
                for rec in valid_to_replay:
                    obs_bytes = (
                        [BOS_BYTE]
                        + list(rec.prompt.encode("utf-8"))
                        + list(rec.target.encode("utf-8"))
                    )[-runtime.backbone.cfg.max_seq_bytes :]
                    x_obs = torch.tensor([obs_bytes], dtype=torch.long, device=dev)
                    _, _, rebuilt = runtime.backbone(x_obs, state=rebuilt, p_allowed=1.0)
                    replayed_ids.append(rec.record_id)
        finally:
            runtime.backbone.train(was_training)

        runtime.subject_state = rebuilt.detach()
        fmem_sat = HomeostaticDriveState.compute_fmem_saturation(
            runtime.subject_state.fast_memories, runtime.backbone.cfg.fast_radius
        )
        runtime.drives.fast_memory_saturation = fmem_sat
        runtime.action_ledger.record_model_rollback(f"revoke_rebuild:{source_id}:{reason}")
        mode_name = "exact_param_and_state_rebuild" if param_rolled_back else "exact_state_rebuild"
        return {
            "source_id": str(source_id),
            "recovery_mode": mode_name,
            "exact_unlearning_guaranteed": True,
            "requires_reverification": bool(self.requires_reverification),
            "param_rolled_back": param_rolled_back,
            "param_recovery_incomplete": False,
            "revoked_record_ids": revoked_ids,
            "replayed_record_ids": replayed_ids,
            "reconsolidated_record_ids": reconsolidated_clean_ids,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "max_records": int(self.max_records),
            "max_batches": int(self.max_batches),
            "records": [r.to_dict() for r in self.records],
            "consolidation_batches": [b.to_dict() for b in self.consolidation_batches],
            "param_recovery_gap_source_ids": sorted(self.param_recovery_gap_source_ids),
            "revoked_source_ids": sorted(self.revoked_source_ids),
            "clean_state_base": (
                self.clean_state_base.to_dict() if self.clean_state_base is not None else None
            ),
            "clean_state_base_event_seq": int(self.clean_state_base_event_seq),
            "evicted_any_since_clean_base": bool(self.evicted_any_since_clean_base),
            "requires_reverification": bool(self.requires_reverification),
            "record_counter": int(self._record_counter),
            "batch_counter": int(self._batch_counter),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device | None = None
    ) -> WakeSleepConsolidator:
        ws = cls(
            max_records=int(data.get("max_records", 256)),
            max_batches=int(data.get("max_batches", 8)),
        )
        ws.records = [ExperienceRecord.from_dict(d) for d in data.get("records", ())]
        ws.consolidation_batches = [
            ConsolidationBatchMeta.from_dict(b, device=device)
            for b in data.get("consolidation_batches", ())
        ]
        ws.param_recovery_gap_source_ids = {
            str(s) for s in data.get("param_recovery_gap_source_ids", ())
        }
        ws.revoked_source_ids = {str(s) for s in data.get("revoked_source_ids", ())}
        raw_base = data.get("clean_state_base")
        if isinstance(raw_base, dict):
            ws.clean_state_base = NativeSubjectState.from_dict(raw_base, device=device)
        ws.clean_state_base_event_seq = int(data.get("clean_state_base_event_seq", 0))
        ws.evicted_any_since_clean_base = bool(data.get("evicted_any_since_clean_base", False))
        ws.requires_reverification = bool(data.get("requires_reverification", False))
        ws._record_counter = int(data.get("record_counter", len(ws.records)))
        ws._batch_counter = int(data.get("batch_counter", len(ws.consolidation_batches)))
        return ws
