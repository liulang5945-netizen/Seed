"""R1 Base Upgrade Compatibility Adjudication & Transactional Shadow Migration (`taiji-base-upgrade-v1`, N42.1.01).

Enforces R1 §3.2 & §3.4 backbone upgrade rules:
  * Records four separate compatibility dimensions (`schema_readable`, `topology_mappable`,
    `internal_state_continuable`, `task_continuity_verified`) — passing the first two never
    implies the latter two;
  * Uses exact `unit_id` mapping (not blind tensor prefix copy) when the representation basis
    is identical (`same_version_exact_carry` or `neutral_topology_carry`);
  * On shifted cloud training bases (`cross_base_rebuild_and_adapt`), refuses naive state carryover
    and raw cross-basis parameter deltas; instead builds an isolated shadow candidate, rebuilds
    internal state from clean base + authorized unrevoked experience replay (or honestly reports
    degraded reset on eviction), re-consolidates active online learning under `OutcomeRouter`,
    re-adapts `FastReflexHead` + re-distills `ReflexDistiller`, verifies all gates on the shadow
    candidate, and atomically swaps or fails closed leaving the live subject untouched.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from taiji.event_contract import GoalRevisionState, TriClock
from taiji.fast_reflex import FastReflexHead
from taiji.native_cognitive_backbone import (
    BOS_BYTE,
    NativeSubjectState,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_homeostasis import HomeostaticDriveState, WakeupCondition
from taiji.native_working_attention import WorkingBufferCache
from taiji.reflex_distillation import SCHEMA as DISTILL_SCHEMA
from taiji.reflex_distillation import (
    ReflexDistiller,
    evaluate_closed_loop_arena_gate,
    evaluate_reflex_examples,
)
from taiji.reflex_system import ReflexArbitrator
from taiji.wake_sleep import WakeSleepConsolidator

if TYPE_CHECKING:
    from taiji.native_runtime import TaijiNativeRuntime

SCHEMA = "taiji-base-upgrade-v1"

MigrationMode = Literal[
    "same_version_exact_carry",
    "neutral_topology_carry",
    "cross_base_rebuild_and_adapt",
    "incompatible_reject",
]


@dataclass(frozen=True)
class GroupUnitMapping:
    """Per-group `unit_id` correspondence between old and candidate backbones."""

    group_idx: int
    old_units: int
    new_units: int
    matched_unit_ids: tuple[str, ...]
    retired_unit_ids: tuple[str, ...]
    new_unit_ids: tuple[str, ...]
    index_shifts_detected: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_idx": int(self.group_idx),
            "old_units": int(self.old_units),
            "new_units": int(self.new_units),
            "matched_count": len(self.matched_unit_ids),
            "retired_unit_ids": list(self.retired_unit_ids),
            "new_unit_ids": list(self.new_unit_ids),
            "index_shifts_detected": int(self.index_shifts_detected),
        }


@dataclass(frozen=True)
class BaseCompatibilityReport:
    """Four-axis R1 §3.2 base compatibility adjudication report."""

    schema: str
    schema_readable: bool
    topology_mappable: bool
    internal_state_continuable: bool
    task_continuity_verified: bool
    migration_mode: MigrationMode
    same_version: bool
    same_representation_basis: bool
    shared_basis_max_abs_diff: float
    old_opt_step: int
    new_opt_step: int
    old_params: int
    new_params: int
    old_param_digest: str
    new_param_digest: str
    group_mappings: tuple[GroupUnitMapping, ...]
    incompatibility_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["group_mappings"] = [gm.to_dict() for gm in self.group_mappings]
        payload["incompatibility_reasons"] = list(self.incompatibility_reasons)
        return payload


@dataclass(frozen=True)
class BaseUpgradeReceipt:
    """Structured shadow-verified transactional receipt for a backbone upgrade."""

    schema: str
    accepted: bool
    reject_reason: str
    subject_id: str
    logical_tick: int
    migration_mode: MigrationMode
    state_rebuild_mode: str
    prev_params: int
    new_params: int
    checkpoint_meta: dict[str, Any]
    compatibility: BaseCompatibilityReport
    online_learning_replay: dict[str, Any]
    head_adaptation: dict[str, Any]
    optimizer_state_reset: bool
    candidate_verification: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "accepted": bool(self.accepted),
            "reject_reason": str(self.reject_reason),
            "subject_id": str(self.subject_id),
            "logical_tick": int(self.logical_tick),
            "migration_mode": str(self.migration_mode),
            "state_rebuild_mode": str(self.state_rebuild_mode),
            "prev_params": int(self.prev_params),
            "new_params": int(self.new_params),
            "checkpoint_meta": dict(self.checkpoint_meta),
            "compatibility": self.compatibility.to_dict(),
            "online_learning_replay": dict(self.online_learning_replay),
            "head_adaptation": dict(self.head_adaptation),
            "optimizer_state_reset": bool(self.optimizer_state_reset),
            "candidate_verification": dict(self.candidate_verification),
        }


def compute_backbone_param_digest(backbone: TaijiNativeCognitiveBackbone) -> str:
    """Compute deterministic SHA-256 identity over backbone config, `unit_ids`, and tensors."""
    hasher = hashlib.sha256()
    topo = backbone.topology_summary()
    meta_json = json.dumps(
        {
            "schema": topo.get("schema", ""),
            "cfg": backbone.cfg.to_dict(),
            "unit_ids": [list(cast(StatefulNeuralGroup, g).unit_ids) for g in backbone.groups],
        },
        sort_keys=True,
    )
    hasher.update(meta_json.encode("utf-8"))
    for name, param in sorted(backbone.named_parameters(), key=lambda kv: kv[0]):
        hasher.update(name.encode("utf-8"))
        arr = param.detach().cpu().contiguous()
        hasher.update(str(tuple(arr.shape)).encode("utf-8"))
        hasher.update(arr.float().numpy().tobytes())
    return hasher.hexdigest()


def adjudicate_backbone_compatibility(
    runtime: TaijiNativeRuntime,
    new_backbone: TaijiNativeCognitiveBackbone,
    new_meta: dict[str, Any],
) -> BaseCompatibilityReport:
    """Adjudicate structural, representation-basis, and state continuity between bases."""
    old_bb = runtime.backbone
    new_bb = new_backbone
    old_topo = old_bb.topology_summary()
    new_topo = new_bb.topology_summary()

    reasons: list[str] = []
    schema_readable = str(new_topo.get("schema", "")) == str(old_topo.get("schema", ""))
    if not schema_readable:
        reasons.append(f"schema_mismatch:{old_topo.get('schema')}!={new_topo.get('schema')}")

    topology_mappable = schema_readable
    if old_bb.cfg.d_model != new_bb.cfg.d_model:
        topology_mappable = False
        reasons.append(f"d_model_mismatch:{old_bb.cfg.d_model}!={new_bb.cfg.d_model}")
    if old_bb.cfg.patch_size != new_bb.cfg.patch_size:
        topology_mappable = False
        reasons.append(f"patch_size_mismatch:{old_bb.cfg.patch_size}!={new_bb.cfg.patch_size}")
    if len(old_bb.groups) != len(new_bb.groups):
        topology_mappable = False
        reasons.append(f"group_count_mismatch:{len(old_bb.groups)}!={len(new_bb.groups)}")
    if old_bb.cfg.fast_key_dim != new_bb.cfg.fast_key_dim:
        topology_mappable = False
        reasons.append(
            f"fast_key_dim_mismatch:{old_bb.cfg.fast_key_dim}!={new_bb.cfg.fast_key_dim}"
        )
    if old_bb.cfg.fast_val_dim != new_bb.cfg.fast_val_dim:
        topology_mappable = False
        reasons.append(
            f"fast_val_dim_mismatch:{old_bb.cfg.fast_val_dim}!={new_bb.cfg.fast_val_dim}"
        )

    mappings: list[GroupUnitMapping] = []
    n_common_groups = min(len(old_bb.groups), len(new_bb.groups))
    any_unit_change = False
    for g_idx in range(n_common_groups):
        og = cast(StatefulNeuralGroup, old_bb.groups[g_idx])
        ng = cast(StatefulNeuralGroup, new_bb.groups[g_idx])
        old_pos = {uid: i for i, uid in enumerate(og.unit_ids)}
        new_pos = {uid: i for i, uid in enumerate(ng.unit_ids)}
        matched = tuple(uid for uid in ng.unit_ids if uid in old_pos)
        retired = tuple(uid for uid in og.unit_ids if uid not in new_pos)
        added = tuple(uid for uid in ng.unit_ids if uid not in old_pos)
        shifts = sum(1 for uid in matched if old_pos[uid] != new_pos[uid])
        if retired or added or shifts > 0:
            any_unit_change = True
        mappings.append(
            GroupUnitMapping(
                group_idx=g_idx,
                old_units=og.n_units,
                new_units=ng.n_units,
                matched_unit_ids=matched,
                retired_unit_ids=retired,
                new_unit_ids=added,
                index_shifts_detected=shifts,
            )
        )

    old_digest = compute_backbone_param_digest(old_bb)
    new_digest = compute_backbone_param_digest(new_backbone)
    old_step = int(runtime.backbone_checkpoint_meta.get("opt_step", 0))
    new_step = int(new_meta.get("opt_step", 0))

    max_diff = float("inf")
    if topology_mappable:
        diffs: list[float] = []
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
            (old_bb.encoder.byte_emb.weight, new_backbone.encoder.byte_emb.weight),
            (old_bb.byte_out.weight, new_backbone.byte_out.weight),
        ]
        for g_idx in range(n_common_groups):
            og = cast(StatefulNeuralGroup, old_bb.groups[g_idx])
            ng = cast(StatefulNeuralGroup, new_backbone.groups[g_idx])
            pairs.append((og.w_slow.weight, ng.w_slow.weight))
        for a, b in pairs:
            if a.shape == b.shape:
                d = float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item())
                diffs.append(d)
            else:
                diffs.append(float("inf"))
        max_diff = max(diffs) if diffs else 0.0

    same_version = bool(topology_mappable and old_digest == new_digest and not any_unit_change)
    same_basis = bool(topology_mappable and max_diff <= 1e-6)

    if not topology_mappable:
        mode: MigrationMode = "incompatible_reject"
        internal_continuable = False
    elif same_version:
        mode = "same_version_exact_carry"
        internal_continuable = True
    elif same_basis:
        mode = "neutral_topology_carry"
        internal_continuable = True
    else:
        mode = "cross_base_rebuild_and_adapt"
        internal_continuable = False

    return BaseCompatibilityReport(
        schema=SCHEMA,
        schema_readable=schema_readable,
        topology_mappable=topology_mappable,
        internal_state_continuable=internal_continuable,
        task_continuity_verified=False,
        migration_mode=mode,
        same_version=same_version,
        same_representation_basis=same_basis,
        shared_basis_max_abs_diff=float(max_diff),
        old_opt_step=old_step,
        new_opt_step=new_step,
        old_params=old_bb.count_parameters(),
        new_params=new_backbone.count_parameters(),
        old_param_digest=old_digest,
        new_param_digest=new_digest,
        group_mappings=tuple(mappings),
        incompatibility_reasons=tuple(reasons),
    )


def map_subject_state_by_unit_id(
    old_state: NativeSubjectState,
    old_backbone: TaijiNativeCognitiveBackbone,
    new_backbone: TaijiNativeCognitiveBackbone,
    *,
    device: torch.device,
) -> NativeSubjectState:
    """Carry `NativeSubjectState` onto compatible same-basis backbone via exact `unit_id` lookup."""
    bsz = int(old_state.h_states[0].shape[0])
    fresh = new_backbone.init_state(bsz, device=device)
    for i, h in enumerate(old_state.h_states):
        if i < len(fresh.h_states) and h.shape == fresh.h_states[i].shape:
            fresh.h_states[i].copy_(h.detach().to(device=device, dtype=fresh.h_states[i].dtype))
    for i, f in enumerate(old_state.fast_memories):
        if i < len(fresh.fast_memories) and f.shape == fresh.fast_memories[i].shape:
            fresh.fast_memories[i].copy_(
                f.detach().to(device=device, dtype=fresh.fast_memories[i].dtype)
            )
    for i, (og_m, ng_m) in enumerate(zip(old_backbone.groups, new_backbone.groups, strict=True)):
        og = cast(StatefulNeuralGroup, og_m)
        ng = cast(StatefulNeuralGroup, ng_m)
        if i >= len(old_state.unit_z):
            continue
        old_pos = {uid: idx for idx, uid in enumerate(og.unit_ids)}
        old_z = old_state.unit_z[i].detach().to(device=device, dtype=fresh.unit_z[i].dtype)
        old_a = old_state.unit_a[i].detach().to(device=device, dtype=fresh.unit_a[i].dtype)
        for new_idx, uid in enumerate(ng.unit_ids):
            src_idx = old_pos.get(uid)
            if src_idx is not None and src_idx < int(old_z.shape[1]):
                fresh.unit_z[i][:, new_idx].copy_(old_z[:, src_idx])
                fresh.unit_a[i][:, new_idx].copy_(old_a[:, src_idx])
    if old_state.wb_cache is not None and fresh.wb_cache is not None:
        fresh.wb_cache = WorkingBufferCache(
            k_raw=old_state.wb_cache.k_raw.detach().to(device=device),
            v=old_state.wb_cache.v.detach().to(device=device),
            alive=old_state.wb_cache.alive.detach().to(device=device),
        )
    return fresh.detach()


def _clone_shadow_candidate(
    runtime: TaijiNativeRuntime,
    new_backbone: TaijiNativeCognitiveBackbone,
    new_meta: dict[str, Any],
    *,
    device: torch.device,
) -> TaijiNativeRuntime:
    runtime_cls = type(runtime)
    candidate = runtime_cls(
        new_backbone,
        state_dir=None,
        growth_policy=runtime.growth_controller.policy,
        learning_policy=runtime.outcome_router.policy,
        subject_id=runtime.subject_id,
        logical_tick=runtime.logical_tick,
        tri_clock=TriClock.from_dict(runtime.clock.to_dict()),
        drives=HomeostaticDriveState.from_dict(runtime.drives.to_dict()),
        goals={gid: GoalRevisionState.from_dict(g.to_dict()) for gid, g in runtime.goals.items()},
        wakeups={wid: WakeupCondition.from_dict(w.to_dict()) for wid, w in runtime.wakeups.items()},
        backbone_checkpoint_meta=dict(new_meta),
        max_episodic_records=runtime.max_episodic_records,
        episodic_buffer=runtime.episodic_buffer,
        life_history=runtime.life_history,
        self_expression_log=runtime.self_expression_log,
        max_life_history=runtime.max_life_history,
        wake_sleep=WakeSleepConsolidator.from_dict(runtime.wake_sleep.to_dict(), device=device),
        commit_id=runtime.commit_id,
        reflex_arbitrator=ReflexArbitrator.from_dict(runtime.reflex.to_dict()),
        enable_system1=bool(runtime.system1_reflex.enabled),
        reflex_distiller=ReflexDistiller.from_dict(
            runtime.reflex_distiller.to_dict(), device=device
        ),
    )
    if candidate.value_head.state_dict().keys() == runtime.value_head.state_dict().keys():
        old_vh = runtime.value_head.state_dict()
        if all(candidate.value_head.state_dict()[k].shape == v.shape for k, v in old_vh.items()):
            candidate.value_head.load_state_dict(
                {k: v.detach().to(device=device).clone() for k, v in old_vh.items()},
                strict=True,
            )
    if (
        candidate.multimodal_adapter.state_dict().keys()
        == runtime.multimodal_adapter.state_dict().keys()
    ):
        old_mm = runtime.multimodal_adapter.state_dict()
        if all(
            candidate.multimodal_adapter.state_dict()[k].shape == v.shape for k, v in old_mm.items()
        ):
            candidate.multimodal_adapter.load_state_dict(
                {k: v.detach().to(device=device).clone() for k, v in old_mm.items()},
                strict=True,
            )
    if candidate.fast_reflex_head.d_model == runtime.fast_reflex_head.d_model:
        candidate.fast_reflex_head.load_from_state_dict_and_meta(
            runtime.fast_reflex_head.state_dict(),
            runtime.fast_reflex_head.export_meta(),
            device=device,
        )
    candidate.outcome_router.settled_event_ids.update(runtime.outcome_router.settled_event_ids)
    candidate.outcome_router.receipts.extend(runtime.outcome_router.receipts)
    return candidate


def _replay_authorized_state_into_candidate(
    candidate: TaijiNativeRuntime,
    *,
    device: torch.device,
) -> tuple[str, int]:
    now_t = float(candidate.clock.env_time_s)
    ws = candidate.wake_sleep
    valid_recs = sorted(
        (
            r
            for r in ws.records
            if r.is_valid_at(now_t) and r.source_id not in ws.revoked_source_ids
        ),
        key=lambda r: (r.event_seq, r.env_time_s),
    )
    fresh = candidate.backbone.init_state(1, device=device)
    was_training = candidate.backbone.training
    candidate.backbone.eval()
    replayed = 0
    try:
        with torch.no_grad():
            for rec in valid_recs:
                obs_bytes = (
                    [BOS_BYTE] + list(rec.prompt.encode("utf-8")) + list(rec.target.encode("utf-8"))
                )[-candidate.backbone.cfg.max_seq_bytes :]
                x_obs = torch.tensor([obs_bytes], dtype=torch.long, device=device)
                _, _, fresh = candidate.backbone(x_obs, state=fresh, p_allowed=1.0)
                replayed += 1
    finally:
        candidate.backbone.train(was_training)

    candidate.subject_state = fresh.detach()
    ws.clean_state_base = candidate.backbone.init_state(1, device=device)
    ws.clean_state_base_event_seq = int(candidate.clock.event_seq)
    if ws.evicted_any_since_clean_base:
        ws.requires_reverification = True
        return "degraded_reset_evicted_records", replayed
    if replayed > 0:
        return "rebuilt_from_authorized_experience_replay", replayed
    return "clean_reset_no_active_replay", 0


def _all_params_finite(runtime: TaijiNativeRuntime) -> tuple[bool, str]:
    for label, mod in (
        ("backbone", runtime.backbone),
        ("fast_reflex_head", runtime.fast_reflex_head),
        ("value_head", runtime.value_head),
        ("multimodal_adapter", runtime.multimodal_adapter),
    ):
        for name, param in mod.named_parameters():
            if not bool(torch.isfinite(param).all().item()):
                return False, f"non_finite:{label}:{name}"
    return True, ""


def _prepare_optimizer_migration(
    optimizer: torch.optim.Optimizer,
    old_backbone: TaijiNativeCognitiveBackbone,
    new_backbone: TaijiNativeCognitiveBackbone,
    *,
    same_version: bool,
) -> tuple[list[list[torch.Tensor]], dict[torch.Tensor, Any], bool]:
    """Stage name-based parameter rebinding, retaining moments only for identical versions/layouts."""
    old_names = {param: name for name, param in old_backbone.named_parameters()}
    new_params = dict(new_backbone.named_parameters())
    param_map: dict[torch.Tensor, torch.Tensor] = {}
    new_groups: list[list[torch.Tensor]] = []
    seen_new: set[torch.Tensor] = set()
    reset_state = not same_version
    for group in optimizer.param_groups:
        mapped_group: list[torch.Tensor] = []
        for old_param in group["params"]:
            name = old_names.get(old_param)
            if name is None:
                raise ValueError("optimizer_parameter_not_in_live_backbone")
            new_param = new_params.get(name)
            if new_param is None:
                raise ValueError(f"optimizer_parameter_missing_in_candidate:{name}")
            if old_param in param_map or new_param in seen_new:
                raise ValueError(f"optimizer_parameter_mapping_not_unique:{name}")
            param_map[old_param] = new_param
            seen_new.add(new_param)
            mapped_group.append(new_param)
            if (
                old_param.shape != new_param.shape
                or old_param.device != new_param.device
                or old_param.dtype != new_param.dtype
            ):
                reset_state = True
        new_groups.append(mapped_group)

    if any(param not in param_map for param in optimizer.state):
        raise ValueError("optimizer_state_parameter_not_in_mapped_groups")
    # Clone only the values: deepcopy of the full mapping would clone Parameter keys.
    new_state = (
        {}
        if reset_state
        else {param_map[param]: deepcopy(state) for param, state in optimizer.state.items()}
    )
    return new_groups, new_state, reset_state


def upgrade_runtime_backbone(
    runtime: TaijiNativeRuntime,
    new_backbone: TaijiNativeCognitiveBackbone,
    new_meta: dict[str, Any],
    *,
    preserve_subject_state: bool = True,
    reapply_online_learning: bool = True,
    retention_pairs: Sequence[tuple[str, str]] | None = None,
    adapt_reflex_head: bool = True,
    reflex_epochs: int = 260,
    reflex_lr: float = 6e-3,
    reflex_seed: int = 421,
    redistill_reflexes: bool = True,
    distill_epochs: int = 200,
    value_calibration_fn: Callable[[TaijiNativeRuntime], dict[str, Any]] | None = None,
    candidate_verify_fn: Callable[[TaijiNativeRuntime], tuple[bool, dict[str, Any]]] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    adapt_lr: float = 4e-4,
    adapt_steps: int = 8,
) -> BaseUpgradeReceipt:
    """Apply guarded engineering migration; only an explicit task probe certifies task continuity."""
    prev_params = runtime.backbone.count_parameters()
    compat = adjudicate_backbone_compatibility(runtime, new_backbone, new_meta)

    if compat.migration_mode == "incompatible_reject":
        reason = ",".join(compat.incompatibility_reasons) or "incompatible_backbone"
        runtime.action_ledger.record_model_rollback(f"base_upgrade_rejected:{reason}")
        return BaseUpgradeReceipt(
            schema=SCHEMA,
            accepted=False,
            reject_reason=reason,
            subject_id=runtime.subject_id,
            logical_tick=runtime.logical_tick,
            migration_mode=compat.migration_mode,
            state_rebuild_mode="rejected_pre_migration",
            prev_params=prev_params,
            new_params=new_backbone.count_parameters(),
            checkpoint_meta=dict(new_meta),
            compatibility=compat,
            online_learning_replay={"attempted": False, "accepted": False},
            head_adaptation={"status": "skipped_incompatible"},
            optimizer_state_reset=False,
            candidate_verification={"passed": False, "reason": reason},
        )

    dev = new_backbone.encoder.byte_emb.weight.device
    candidate = _clone_shadow_candidate(runtime, new_backbone, new_meta, device=dev)
    online_replay: dict[str, Any] = {"attempted": False, "accepted": True, "replayed_records": 0}
    head_adapt: dict[str, Any] = {
        "fast_reflex_status": "preserved",
        "value_head_status": "preserved",
    }

    try:
        if compat.migration_mode in ("same_version_exact_carry", "neutral_topology_carry"):
            if preserve_subject_state:
                candidate.subject_state = map_subject_state_by_unit_id(
                    runtime.subject_state,
                    runtime.backbone,
                    new_backbone,
                    device=dev,
                )
                state_rebuild_mode = "exact_unit_id_carry"
            else:
                candidate.subject_state = new_backbone.init_state(1, device=dev)
                state_rebuild_mode = "clean_reset_requested"
        else:
            state_rebuild_mode, replayed_cnt = _replay_authorized_state_into_candidate(
                candidate, device=dev
            )
            online_replay["replayed_state_records"] = replayed_cnt
            candidate.wake_sleep.consolidation_batches.clear()

            now_t = float(candidate.clock.env_time_s)
            active_valid = [
                r
                for r in candidate.wake_sleep.records
                if r.is_valid_at(now_t)
                and r.source_id not in candidate.wake_sleep.revoked_source_ids
            ]
            if reapply_online_learning and active_valid:
                for rec in active_valid:
                    rec.consolidated_batch_id = ""
                online_replay["attempted"] = True
                ws_res = candidate.wake_sleep.run_sleep_consolidation(
                    candidate,
                    retention_pairs=retention_pairs,
                    adapt_lr=adapt_lr,
                    adapt_steps=adapt_steps,
                    fmem_decay=1.0,
                    sleep_env_s=0.0,
                    run_shadow_recycle=False,
                    target_records=active_valid,
                )
                online_replay["accepted"] = bool(ws_res.get("accepted"))
                online_replay["retention_drop"] = float(ws_res.get("retention_drop", 0.0))
                online_replay["cold_gain"] = float(ws_res.get("cold_gain", 0.0))
                online_replay["consolidated_record_ids"] = list(
                    ws_res.get("consolidated_record_ids", [])
                )
                if not online_replay["accepted"]:
                    online_replay["reject_reason"] = str(
                        ws_res.get("reject_reason") or ws_res.get("reason") or "replay_rejected"
                    )
                    raise RuntimeError(
                        f"online_learning_replay_failed:{online_replay['reject_reason']}"
                    )

            anchors = list(candidate.reflex_distiller.basic_anchors)
            if anchors:
                # Fit/distill FastReflexHead from canonical clean origin so daytime text state
                # does not bias base-level reflexes; restore replayed state immediately afterward.
                replayed_live_state = candidate.subject_state.clone()
                candidate.subject_state = candidate.backbone.init_state(1, device=dev)
                try:
                    pre_acc, _ = evaluate_reflex_examples(candidate, anchors)
                    head_adapt["pre_adapt_basic_acc"] = float(pre_acc)
                    if adapt_reflex_head:
                        seed_offsets = (0, 101, 202)
                        use_closed_loop = len(anchors) >= 32
                        best_pack: (
                            tuple[FastReflexHead, dict[str, Any], float, dict[str, Any] | None, int]
                            | None
                        ) = None
                        for off in seed_offsets:
                            try_seed = int(reflex_seed) + off
                            prev_rng = torch.get_rng_state()
                            torch.manual_seed(try_seed)
                            try:
                                fresh_head = FastReflexHead(d_model=new_backbone.cfg.d_model).to(
                                    dev
                                )
                            finally:
                                torch.set_rng_state(prev_rng)
                            candidate.fast_reflex_head = fresh_head
                            candidate.system1_reflex.head = fresh_head
                            train_sum = candidate.train_system1_reflex(
                                anchors,
                                epochs=reflex_epochs,
                                lr=reflex_lr,
                                weight_decay=2e-3,
                                seed=try_seed,
                                register_as_anchors=True,
                            )
                            post_acc, _ = evaluate_reflex_examples(candidate, anchors)
                            cl_gate = (
                                evaluate_closed_loop_arena_gate(candidate)
                                if use_closed_loop
                                else None
                            )
                            cl_ok = True if cl_gate is None else bool(cl_gate["passed"])
                            best_pack = (fresh_head, train_sum, post_acc, cl_gate, try_seed)
                            if post_acc >= 0.95 and cl_ok:
                                break

                        assert best_pack is not None
                        chosen_head, train_sum, post_acc, cl_gate, chosen_seed = best_pack
                        candidate.fast_reflex_head = chosen_head
                        candidate.system1_reflex.head = chosen_head
                        cl_ok_final = True if cl_gate is None else bool(cl_gate["passed"])
                        if post_acc < 0.95 or not cl_ok_final:
                            raise RuntimeError(
                                f"reflex_adapt_closed_loop_failed:acc={post_acc:.3f},gate={cl_gate}"
                            )
                        head_adapt["fast_reflex_status"] = "re_adapted"
                        head_adapt["post_adapt_basic_acc"] = float(post_acc)
                        head_adapt["train_accuracy"] = float(train_sum.get("train_accuracy", 0.0))
                        head_adapt["chosen_adapt_seed"] = int(chosen_seed)
                        if cl_gate is not None:
                            head_adapt["closed_loop_gate"] = cl_gate

                        eligible_attr = [
                            r
                            for r in candidate.reflex_distiller.records
                            if r.is_eligible()
                            and r.source_id not in candidate.reflex_distiller.revoked_source_ids
                            and r.source_id not in candidate.wake_sleep.revoked_source_ids
                        ]
                        if redistill_reflexes and eligible_attr:
                            candidate.reflex_distiller.distillation_batches.clear()
                            for r in eligible_attr:
                                r.distilled_batch_id = ""
                            dist_res = candidate.sleep_grow_reflex_habits(
                                epochs=distill_epochs,
                                seed=chosen_seed,
                            )
                            head_adapt["distillation"] = {
                                "schema": DISTILL_SCHEMA,
                                "accepted": bool(dist_res.get("accepted")),
                                "novel_hit_after": float(dist_res.get("novel_hit_after", 0.0)),
                                "basic_retention_drop": float(
                                    dist_res.get("basic_retention_drop", 0.0)
                                ),
                                "distilled_patterns": list(dist_res.get("distilled_patterns", [])),
                                "grown_unit_ids": list(dist_res.get("grown_unit_ids", [])),
                            }
                            if not head_adapt["distillation"]["accepted"]:
                                reason = str(
                                    dist_res.get("reject_reason")
                                    or dist_res.get("reason")
                                    or "habit_migration_rejected"
                                )
                                head_adapt["distillation"]["reject_reason"] = reason
                                raise RuntimeError(f"reflex_habit_migration_failed:{reason}")
                    else:
                        head_adapt["fast_reflex_status"] = (
                            "kept_unadapted_mismatch" if pre_acc < 0.90 else "kept_unadapted"
                        )
                finally:
                    candidate.subject_state = replayed_live_state
            else:
                head_adapt["fast_reflex_status"] = (
                    "no_anchors_registered"
                    if candidate.fast_reflex_head.d_model == runtime.fast_reflex_head.d_model
                    else "reset_for_new_dim"
                )

            if value_calibration_fn is not None:
                val_res = dict(value_calibration_fn(candidate))
                head_adapt["value_head_status"] = "recalibrated"
                head_adapt["value_head_details"] = val_res
            else:
                head_adapt["value_head_status"] = "requires_recalibration"

        finite_ok, finite_err = _all_params_finite(candidate)
        if not finite_ok:
            runtime.action_ledger.record_model_rollback(f"base_upgrade_rejected:{finite_err}")
            return BaseUpgradeReceipt(
                schema=SCHEMA,
                accepted=False,
                reject_reason=finite_err,
                subject_id=runtime.subject_id,
                logical_tick=runtime.logical_tick,
                migration_mode=compat.migration_mode,
                state_rebuild_mode=state_rebuild_mode,
                prev_params=prev_params,
                new_params=new_backbone.count_parameters(),
                checkpoint_meta=dict(new_meta),
                compatibility=compat,
                online_learning_replay=online_replay,
                head_adaptation=head_adapt,
                optimizer_state_reset=False,
                candidate_verification={"passed": False, "reason": finite_err},
            )

        task_verified = False
        cand_verify_meta: dict[str, Any] = {
            "passed": True,
            "scope": "engineering_migration",
            "task_verification_attempted": False,
        }
        if candidate_verify_fn is not None:
            v_ok, v_info = candidate_verify_fn(candidate)
            cand_verify_meta = {
                **dict(v_info),
                "passed": bool(v_ok),
                "scope": "functional_task",
                "task_verification_attempted": True,
            }
            task_verified = bool(v_ok)
            if not v_ok:
                rej = str(v_info.get("reason", "candidate_verification_failed"))
                runtime.action_ledger.record_model_rollback(f"base_upgrade_rejected:{rej}")
                return BaseUpgradeReceipt(
                    schema=SCHEMA,
                    accepted=False,
                    reject_reason=rej,
                    subject_id=runtime.subject_id,
                    logical_tick=runtime.logical_tick,
                    migration_mode=compat.migration_mode,
                    state_rebuild_mode=state_rebuild_mode,
                    prev_params=prev_params,
                    new_params=new_backbone.count_parameters(),
                    checkpoint_meta=dict(new_meta),
                    compatibility=compat,
                    online_learning_replay=online_replay,
                    head_adaptation=head_adapt,
                    optimizer_state_reset=False,
                    candidate_verification=cand_verify_meta,
                )

        # All mapping/allocation checks precede either live-model or optimizer mutation.
        opt_reset = False
        opt_groups: list[list[torch.Tensor]] = []
        opt_state: dict[torch.Tensor, Any] = {}
        if optimizer is not None:
            opt_groups, opt_state, opt_reset = _prepare_optimizer_migration(
                optimizer, runtime.backbone, candidate.backbone, same_version=compat.same_version
            )
        new_state = candidate.subject_state.detach()
        fmem_saturation = HomeostaticDriveState.compute_fmem_saturation(
            new_state.fast_memories, candidate.backbone.cfg.fast_radius
        )
    except Exception as exc:
        err = f"upgrade_exception:{type(exc).__name__}:{exc}"
        runtime.action_ledger.record_model_rollback(f"base_upgrade_rejected:{err}")
        return BaseUpgradeReceipt(
            schema=SCHEMA,
            accepted=False,
            reject_reason=err,
            subject_id=runtime.subject_id,
            logical_tick=runtime.logical_tick,
            migration_mode=compat.migration_mode,
            state_rebuild_mode="exception_aborted",
            prev_params=prev_params,
            new_params=new_backbone.count_parameters(),
            checkpoint_meta=dict(new_meta),
            compatibility=compat,
            online_learning_replay=online_replay,
            head_adaptation=head_adapt,
            optimizer_state_reset=False,
            candidate_verification={"passed": False, "reason": err},
        )

    # Atomic switch onto live runtime after candidate verification passes.
    runtime.backbone = candidate.backbone
    runtime._device_str = str(dev)
    runtime.subject_state = new_state
    runtime.backbone_checkpoint_meta = dict(new_meta)
    runtime.fast_reflex_head = candidate.fast_reflex_head
    runtime.system1_reflex = candidate.system1_reflex
    runtime.reflex.system1_handler = runtime.system1_reflex
    runtime.value_head = candidate.value_head
    runtime.multimodal_adapter = candidate.multimodal_adapter
    runtime.wake_sleep = candidate.wake_sleep
    runtime.reflex_distiller = candidate.reflex_distiller
    runtime.outcome_router.settled_event_ids.update(candidate.outcome_router.settled_event_ids)
    runtime.drives.fast_memory_saturation = fmem_saturation

    if optimizer is not None:
        for group, params in zip(optimizer.param_groups, opt_groups, strict=True):
            group["params"] = params
        optimizer.state.clear()
        optimizer.state.update(opt_state)

    verified_compat = BaseCompatibilityReport(
        schema=compat.schema,
        schema_readable=compat.schema_readable,
        topology_mappable=compat.topology_mappable,
        internal_state_continuable=compat.internal_state_continuable,
        task_continuity_verified=task_verified,
        migration_mode=compat.migration_mode,
        same_version=compat.same_version,
        same_representation_basis=compat.same_representation_basis,
        shared_basis_max_abs_diff=compat.shared_basis_max_abs_diff,
        old_opt_step=compat.old_opt_step,
        new_opt_step=compat.new_opt_step,
        old_params=compat.old_params,
        new_params=compat.new_params,
        old_param_digest=compat.old_param_digest,
        new_param_digest=compat.new_param_digest,
        group_mappings=compat.group_mappings,
        incompatibility_reasons=compat.incompatibility_reasons,
    )
    return BaseUpgradeReceipt(
        schema=SCHEMA,
        accepted=True,
        reject_reason="",
        subject_id=runtime.subject_id,
        logical_tick=runtime.logical_tick,
        migration_mode=compat.migration_mode,
        state_rebuild_mode=state_rebuild_mode,
        prev_params=prev_params,
        new_params=new_backbone.count_parameters(),
        checkpoint_meta=dict(new_meta),
        compatibility=verified_compat,
        online_learning_replay=online_replay,
        head_adaptation=head_adapt,
        optimizer_state_reset=opt_reset,
        candidate_verification=cand_verify_meta,
    )
