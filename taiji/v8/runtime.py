"""Live §41.16 closed-loop runtime, persistence & knowledge loop for Taiji V8."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F

from taiji.event_graph_v5 import V5_OPTION_KINDS
from taiji.event_v5_runtime import (
    ClockDomainConverter,
    DerivedConclusion,
    DerivedConclusionStore,
    EventTimeScheduler,
    EvidenceQualityTuple,
    GoalTreeManager,
    IncrementalInputStream,
    IntervalRewardLedger,
    MemoryBudgetManager,
    OptionIntervalRecord,
    PolicyChainRevision,
    SafeSegmentBudget,
    TypedActionProposal,
    V5GoalNode,
    V5SubjectSession,
    joint_behavior_log_prob,
)
from taiji.v8.config import V7SubjectState
from taiji.v8.consolidation import (
    V8ConsolidationConfig,
    V8ConsolidationReport,
    V8ShadowConsolidator,
    V8UnlearningReport,
)
from taiji.v8.experience import ExperienceLedger, KnowledgeRecallResult
from taiji.v8.model import TaijiEventGraphV8

__all__ = [
    "ClockDomainConverter",
    "DerivedConclusionStore",
    "EventTimeScheduler",
    "EvidenceQualityTuple",
    "GoalTreeManager",
    "IncrementalInputStream",
    "IntervalRewardLedger",
    "MemoryBudgetManager",
    "PolicyChainRevision",
    "SafeSegmentBudget",
    "TypedActionProposal",
    "V8SubjectSession",
    "joint_behavior_log_prob",
]

SESSION_SCHEMA = "taiji-v8-session-v1"


def _goal_tree_to_dict(tree: GoalTreeManager) -> dict[str, Any]:
    return {
        "goals": {
            gid: {
                "goal_id": g.goal_id,
                "description": g.description,
                "parent_id": g.parent_id,
                "priority": float(g.priority),
                "max_retries": int(g.max_retries),
                "retries_used": int(g.retries_used),
                "resource_lock": g.resource_lock,
                "model_believed_done": bool(g.model_believed_done),
                "env_confirmed_done": bool(g.env_confirmed_done),
                "cancelled": bool(g.cancelled),
                "failed": bool(g.failed),
                "completion_evidence_ids": list(g.completion_evidence_ids),
                "children_ids": list(g.children_ids),
            }
            for gid, g in tree.goals.items()
        },
        "resource_locks": dict(tree.resource_locks),
    }


def _goal_tree_from_dict(data: dict[str, Any] | None) -> GoalTreeManager:
    tree = GoalTreeManager()
    if not isinstance(data, dict):
        return tree
    raw_goals = data.get("goals", {})
    if isinstance(raw_goals, dict):
        for gid, gd in raw_goals.items():
            tree.goals[str(gid)] = V5GoalNode(
                goal_id=str(gd["goal_id"]),
                description=str(gd.get("description", "")),
                parent_id=gd.get("parent_id"),
                priority=float(gd.get("priority", 1.0)),
                max_retries=int(gd.get("max_retries", 3)),
                retries_used=int(gd.get("retries_used", 0)),
                resource_lock=gd.get("resource_lock"),
                model_believed_done=bool(gd.get("model_believed_done", False)),
                env_confirmed_done=bool(gd.get("env_confirmed_done", False)),
                cancelled=bool(gd.get("cancelled", False)),
                failed=bool(gd.get("failed", False)),
                completion_evidence_ids=[str(x) for x in gd.get("completion_evidence_ids", [])],
                children_ids=[str(x) for x in gd.get("children_ids", [])],
            )
    raw_locks = data.get("resource_locks", {})
    if isinstance(raw_locks, dict):
        tree.resource_locks = {str(k): str(v) for k, v in raw_locks.items()}
    return tree


def _conclusions_to_dict(store: DerivedConclusionStore) -> dict[str, Any]:
    return {
        did: {
            "derivation_id": c.derivation_id,
            "content": c.content,
            "source_deps": list(c.source_deps),
            "created_t_env": float(c.created_t_env),
            "origin": c.origin,
            "external_evidence_weight": float(c.external_evidence_weight),
            "active": bool(c.active),
        }
        for did, c in store.items.items()
    }


def _conclusions_from_dict(data: dict[str, Any] | None) -> DerivedConclusionStore:
    store = DerivedConclusionStore()
    if not isinstance(data, dict):
        return store
    for did, cd in data.items():
        store.items[str(did)] = DerivedConclusion(
            derivation_id=str(cd["derivation_id"]),
            content=str(cd.get("content", "")),
            source_deps=tuple(str(x) for x in cd.get("source_deps", ())),
            created_t_env=float(cd.get("created_t_env", 0.0)),
            origin="derived_conclusion",
            external_evidence_weight=0.0,
            active=bool(cd.get("active", True)),
        )
    return store


def _reward_ledger_to_dict(ledger: IntervalRewardLedger) -> dict[str, Any]:
    return {
        "receipt_timeout_s": float(ledger.receipt_timeout_s),
        "seen_receipts": sorted(ledger._seen_receipts),
        "receipt_history": [
            [str(rid), float(t_occ), float(rew)] for rid, t_occ, rew in ledger._receipt_history
        ],
        "intervals": [
            {
                "interval_id": iv.interval_id,
                "t_start": float(iv.t_start),
                "t_end": float(iv.t_end),
                "compute_cost": float(iv.compute_cost),
                "chain_id": iv.chain_id,
                "direct_reward": float(iv.direct_reward),
                "settled_reward_applied": float(iv.settled_reward_applied),
                "bootstrapped": bool(iv.bootstrapped),
                "status": iv.status,
                "receipt_ids": sorted(iv.receipt_ids),
            }
            for iv in ledger.intervals
        ],
    }


def _reward_ledger_from_dict(
    data: dict[str, Any] | None, *, default_timeout_s: float = 30.0
) -> IntervalRewardLedger:
    if not isinstance(data, dict):
        return IntervalRewardLedger(receipt_timeout_s=default_timeout_s)
    ledger = IntervalRewardLedger(
        receipt_timeout_s=float(data.get("receipt_timeout_s", default_timeout_s))
    )
    ledger._seen_receipts = {str(x) for x in data.get("seen_receipts", [])}
    ledger._receipt_history = [
        (str(entry[0]), float(entry[1]), float(entry[2]))
        for entry in data.get("receipt_history", [])
        if isinstance(entry, (list, tuple)) and len(entry) >= 3
    ]
    for ivd in data.get("intervals", []):
        raw_st = str(ivd.get("status", "open"))
        status_val: Literal["open", "settled", "unresolved_timeout"]
        if raw_st == "settled":
            status_val = "settled"
        elif raw_st == "unresolved_timeout":
            status_val = "unresolved_timeout"
        else:
            status_val = "open"
        ledger.intervals.append(
            OptionIntervalRecord(
                interval_id=str(ivd["interval_id"]),
                t_start=float(ivd["t_start"]),
                t_end=float(ivd["t_end"]),
                compute_cost=float(ivd["compute_cost"]),
                direct_reward=float(ivd.get("direct_reward", 0.0)),
                receipt_ids={str(x) for x in ivd.get("receipt_ids", [])},
                status=status_val,
                bootstrapped=bool(ivd.get("bootstrapped", False)),
                settled_reward_applied=float(ivd.get("settled_reward_applied", 0.0)),
                chain_id=str(ivd["chain_id"]),
            )
        )
    return ledger


class V8SubjectSession(V5SubjectSession):
    """Unified persistent live session for `TaijiEventGraphV8` with verbatim experience loop."""

    model: Any
    state: Any

    def __init__(
        self,
        model: TaijiEventGraphV8,
        *,
        subject_id: str = "taiji-v8-subject",
        max_contributions: int | None = None,
        max_snapshots: int = 16,
        late_tolerance_s: float = 2.0,
        receipt_timeout_s: float = 30.0,
        max_blocking_ms: float = 15.0,
        max_chunk_bytes: int = 256,
        legal_mask_version: str = "v8-mask-1",
        default_sample_action: bool = True,
        max_replay_log: int = 256,
        max_action_log: int = 1024,
    ) -> None:
        self.experience_ledger = ExperienceLedger()
        self.consolidation_history: list[dict[str, Any]] = []
        self.rollback_anchors: list[dict[str, Any]] = []
        self.max_rollback_anchors: int = 4
        super().__init__(
            cast(Any, model),
            subject_id=subject_id,
            max_contributions=max_contributions,
            max_snapshots=max_snapshots,
            late_tolerance_s=late_tolerance_s,
            receipt_timeout_s=receipt_timeout_s,
            max_blocking_ms=max_blocking_ms,
            max_chunk_bytes=max_chunk_bytes,
            legal_mask_version=legal_mask_version,
            default_sample_action=default_sample_action,
            max_replay_log=max_replay_log,
            max_action_log=max_action_log,
        )

    def current_policy_chain(self) -> PolicyChainRevision:
        rev = PolicyChainRevision(
            enc_rev=int(self.state.enc_rev),
            topology_sig=str(sorted(self.model.topology_summary().items())),
            legal_mask_version=self.legal_mask_version,
            weights_digest=self.model.policy_chain_digest(
                legal_mask_version=self.legal_mask_version
            ),
        )
        self.active_chain = rev
        return rev

    def _reset_aligned_snapshots_(self) -> None:
        self.snapshots = [
            (
                int(self.state.event_seq),
                float(self.state.t_env),
                self.state.clone_detached(),
                self._capture_rollback_meta((-float("inf"), 0, "")),
            )
        ]
        self.replay_log.clear()

    # =========================================================================
    # Full 6-Axis V8 Topology Alignment Hooks
    # =========================================================================
    def align_after_unit_growth_(self, g_idx: int, k_new: int) -> PolicyChainRevision:
        self.state = self.model.align_state_after_unit_growth(self.state, g_idx, k_new)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_unit_pruning_(
        self, g_idx: int, keep_indices: Sequence[int]
    ) -> PolicyChainRevision:
        self.state = self.model.align_state_after_unit_pruning(self.state, g_idx, keep_indices)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_unit_reorder_(self, g_idx: int, perm: Sequence[int]) -> PolicyChainRevision:
        self.state = self.model.align_state_after_unit_reorder(self.state, g_idx, perm)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_bus_growth_(self, k_dim: int) -> PolicyChainRevision:
        self.state = self.model.align_state_after_bus_growth(self.state, k_dim)
        for item in self.trajectory_buffer:
            item["state_snapshot"] = self.model.align_state_after_bus_growth(
                item["state_snapshot"], k_dim
            )
            gv = item.get("goal_vec")
            if gv is not None and gv.shape[-1] < self.model.cfg.d_model:
                item["goal_vec"] = self.model._fit_bus_vec(gv, self.model.cfg.d_model)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_bus_pruning_(self, keep_bus_indices: Sequence[int]) -> PolicyChainRevision:
        self.state = self.model.align_state_after_bus_pruning(self.state, keep_bus_indices)
        kt = torch.tensor(list(keep_bus_indices), device=self.model.device, dtype=torch.long)
        for item in self.trajectory_buffer:
            item["state_snapshot"] = self.model.align_state_after_bus_pruning(
                item["state_snapshot"], keep_bus_indices
            )
            gv = item.get("goal_vec")
            if gv is not None:
                item["goal_vec"] = gv.index_select(-1, kt.to(gv.device)).clone()
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_cog_growth_(self, k_cog: int) -> PolicyChainRevision:
        self.state = self.model.align_state_after_cog_growth(self.state, k_cog)
        for item in self.trajectory_buffer:
            item["state_snapshot"] = self.model.align_state_after_cog_growth(
                item["state_snapshot"], k_cog
            )
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_evidence_head_growth_(self, n_added: int = 1) -> PolicyChainRevision:
        self.state = self.model.align_state_after_evidence_head_growth(self.state, n_added=n_added)
        for item in self.trajectory_buffer:
            item["state_snapshot"] = self.model.align_state_after_evidence_head_growth(
                item["state_snapshot"], n_added=n_added
            )
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_evidence_head_pruning_(
        self, keep_head_indices: Sequence[int]
    ) -> PolicyChainRevision:
        self.state = self.model.align_state_after_evidence_head_pruning(
            self.state, keep_head_indices
        )
        for item in self.trajectory_buffer:
            item["state_snapshot"] = self.model.align_state_after_evidence_head_pruning(
                item["state_snapshot"], keep_head_indices
            )
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_residual_group_growth_(self, n_added: int = 1) -> PolicyChainRevision:
        self.state = self.model.align_state_after_residual_group_growth(self.state, n_added=n_added)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_expr_layer_growth_(self, n_added: int = 1) -> PolicyChainRevision:
        self.state = self.model.align_state_after_expr_layer_growth(self.state, n_added=n_added)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_expr_layer_pruning_(self, removed_idx: int) -> PolicyChainRevision:
        self.state = self.model.align_state_after_expr_layer_pruning(self.state, removed_idx)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_window_change_(self) -> PolicyChainRevision:
        self.state = self.model.align_state_after_window_change(self.state)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    # =========================================================================
    # Event Loop Overrides Forwarding Verbatim `evidence_raw_bytes`
    # =========================================================================
    def _run_core_step_(
        self,
        *,
        event_id: str,
        t_observed: float,
        u_n: torch.Tensor,
        goal_id: str | None,
        goal_vec: torch.Tensor,
        action_vec: torch.Tensor,
        drives: torch.Tensor,
        source_id: str,
        source_kind: str,
        access_scope: str,
        allowed_scopes: set[str] | None,
        eff_conf: float,
        entity_obs: torch.Tensor | None,
        evidence_action: Literal["add", "fact_update", "revoke", "delete", "reweight"] | None,
        supersedes_record_id: str,
        n_work_microsteps: int,
        object_refs: tuple[str, ...],
        force_verify_only: bool,
        save_derived_conclusion: bool,
        sample_action: bool | None = None,
        arrival_seq: int = 0,
        prefix_u_patches: list[torch.Tensor] | None = None,
        evidence_raw_vec: torch.Tensor | None = None,
        evidence_raw_bytes: bytes | None = None,
        evidence_value_vec: torch.Tensor | None = None,
        evidence_value_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        m = cast(TaijiEventGraphV8, self.model)
        dt = max(0.0, float(t_observed) - float(self.state.t_env))
        t_start = float(self.state.t_env)
        if dt > 0.0:
            self.state = m.op_flow(self.state, dt)
        self.reward_ledger.expire_timed_out(self.state.t_env)

        edit_info: dict[str, Any] = {"op": "noop"}
        if evidence_action is not None:
            ev_raw = u_n if evidence_raw_vec is None else evidence_raw_vec
            self.state, edit_info = m.op_evidence_edit(
                self.state,
                action=evidence_action,
                record_id=event_id,
                source_kind=(
                    None if evidence_action in ("revoke", "delete", "reweight") else source_kind
                ),
                raw_vec=ev_raw if evidence_action in ("add", "fact_update") else None,
                raw_bytes=evidence_raw_bytes if evidence_action in ("add", "fact_update") else None,
                value_vec=evidence_value_vec if evidence_action in ("add", "fact_update") else None,
                value_bytes=(
                    evidence_value_bytes if evidence_action in ("add", "fact_update") else None
                ),
                confidence=eff_conf,
                access_scope=(
                    None if evidence_action in ("revoke", "delete", "reweight") else access_scope
                ),
                origin_source_id=source_id,
                supersedes_record_id=supersedes_record_id,
            )
            if evidence_action in ("revoke", "delete"):
                self.conclusions.invalidate_by_dependency(
                    event_id, hard_delete=(evidence_action == "delete")
                )

        zero_emb = torch.zeros(
            self.model.cfg.d_model, device=self.model.device, dtype=self.model.lambdas.dtype
        )
        zero_drv = torch.zeros(
            self.model.cfg.p_drives, device=self.model.device, dtype=self.model.lambdas.dtype
        )
        c_before = self.state.compute_step
        if prefix_u_patches:
            for p_u in prefix_u_patches:
                with torch.no_grad():
                    self.state = m.op_event_jump(
                        self.state,
                        u_n=p_u,
                        goal_n=zero_emb,
                        action_n=zero_emb,
                        time_emb=zero_emb,
                        source_emb=zero_emb,
                        drives=zero_drv,
                        allowed_scopes=allowed_scopes,
                    )
        self.state = m.op_event_jump(
            self.state,
            u_n=u_n,
            goal_n=goal_vec,
            action_n=action_vec,
            time_emb=zero_emb,
            source_emb=zero_emb,
            drives=drives,
            allowed_scopes=allowed_scopes,
            entity_obs=entity_obs,
        )

        if n_work_microsteps > 0:
            self.state = m.op_work_step(
                self.state,
                goal=goal_vec,
                source_mode=zero_emb,
                n_microsteps=n_work_microsteps,
                dep_sources=(source_id, event_id),
                dep_scopes=(access_scope,),
                allowed_scopes=allowed_scopes,
            )
            if save_derived_conclusion:
                self.conclusions.save_conclusion(
                    f"deriv_{event_id}_{self.state.compute_step}",
                    f"derived_from:{event_id}",
                    source_deps=(event_id,),
                    t_env=self.state.t_env,
                )

        legal_mask = torch.ones(
            self.model.cfg.n_options, device=self.model.device, dtype=torch.bool
        )
        goal_active = True
        if goal_id is not None and goal_id in self.goal_tree.goals:
            goal_active = self.goal_tree.goals[goal_id].is_active
        if not goal_active:
            for k_name in ("act", "speak"):
                legal_mask[V5_OPTION_KINDS.index(k_name)] = False
        if force_verify_only:
            legal_mask.zero_()
            legal_mask[V5_OPTION_KINDS.index("verify")] = True

        costs = torch.zeros(
            self.model.cfg.n_options, device=self.model.device, dtype=self.model.lambdas.dtype
        )
        deadlines = torch.ones(
            self.model.cfg.n_options, device=self.model.device, dtype=self.model.lambdas.dtype
        )
        eff_sample = self.default_sample_action if sample_action is None else bool(sample_action)
        eff_uncertainty = 0.5 if force_verify_only else 0.0
        eff_mem_pressure = min(
            1.0, len(self.state.contributions) / max(1, self.model.cfg.max_contributions)
        )
        opt_out = m.op_option_step(
            self.state,
            drives=drives,
            legal_mask=legal_mask,
            costs=costs,
            deadlines=deadlines,
            uncertainty=eff_uncertainty,
            memory_pressure=eff_mem_pressure,
            goal=goal_vec,
            allowed_scopes=allowed_scopes,
            sample_action=eff_sample,
        )
        chosen_idx = int(opt_out["chosen_idx"].item())
        prev_opt_idx = self.last_option_idx
        term_action = 0.0 if (prev_opt_idx is not None and chosen_idx == prev_opt_idx) else 1.0
        self.last_option_idx = chosen_idx
        opt_name = V5_OPTION_KINDS[chosen_idx]
        is_fb = bool(opt_out["all_illegal_fallback"].item()) or force_verify_only
        proposal = TypedActionProposal(
            action_id=f"act_{self.state.event_seq}_{event_id}",
            tool_name=opt_name,
            args={
                "discrete_slot": int(opt_out["arg_discrete_idx"].item()),
                "budget_ratio": float(opt_out["arg_cont_budget"].item()),
            },
            units={"budget_ratio": "fraction", "dt": "s"},
            object_refs=tuple(object_refs),
            preconditions=(f"goal_active:{goal_active}", f"enc_rev:{self.state.enc_rev}"),
            done_condition=f"env_receipt_confirmed:{goal_id or event_id}",
            abort_condition="priority_control_cancel_or_timeout",
            is_fallback=is_fb,
        )
        self.action_log.append(proposal)

        compute_cost = float(max(1, self.state.compute_step - c_before))
        interval_id = f"iv_{self.state.event_seq}_{event_id}"
        chain_id = self.current_policy_chain().chain_id
        self.reward_ledger.register_interval(
            interval_id, t_start, max(t_start, self.state.t_env), compute_cost, chain_id=chain_id
        )
        joint_lp_val = joint_behavior_log_prob(
            float(opt_out["log_p_template"].detach().item()),
            float(opt_out["log_p_args"].detach().item()),
        )
        self.trajectory_buffer.append(
            {
                "interval_id": interval_id,
                "chain_id": chain_id,
                "chosen_idx": chosen_idx,
                "prev_option_idx": prev_opt_idx,
                "arg_disc_idx": int(opt_out["arg_discrete_idx"].item()),
                "arg_cont_raw_sample": float(opt_out["arg_cont_raw_sample"].detach().item()),
                "term_action": term_action,
                "uncertainty": eff_uncertainty,
                "memory_pressure": eff_mem_pressure,
                "joint_log_prob_old": joint_lp_val,
                "value_old": float(opt_out["value"].detach().item()),
                "drives": drives.detach().clone(),
                "legal_mask": legal_mask.detach().clone(),
                "costs": costs.detach().clone(),
                "deadlines": deadlines.detach().clone(),
                "goal_vec": goal_vec.detach().clone(),
                "allowed_scopes": None if allowed_scopes is None else set(allowed_scopes),
                "state_snapshot": self.state.clone_detached(),
            }
        )
        self._save_snapshot_((float(t_observed), int(arrival_seq), str(event_id)))
        return {
            "event_id": event_id,
            "edit_info": edit_info,
            "proposal": proposal,
            "opt_out": opt_out,
            "interval_id": interval_id,
            "chain_id": chain_id,
            "t_env": self.state.t_env,
        }

    def admit_and_step_event(
        self,
        *,
        event_id: str,
        t_observed: float,
        t_received: float,
        u_n: torch.Tensor,
        clock_domain: str = "sim_env_s",
        goal_id: str | None = None,
        goal_vec: torch.Tensor | None = None,
        action_vec: torch.Tensor | None = None,
        drives: torch.Tensor | None = None,
        source_id: str = "external_sensor",
        source_kind: str = "external_observation",
        access_scope: str = "public",
        allowed_scopes: set[str] | None = None,
        quality: EvidenceQualityTuple | None = None,
        entity_obs: torch.Tensor | None = None,
        evidence_action: (
            Literal["add", "fact_update", "revoke", "delete", "reweight"] | None
        ) = "add",
        supersedes_record_id: str = "",
        n_work_microsteps: int = 1,
        object_refs: tuple[str, ...] = (),
        save_derived_conclusion: bool = False,
        sample_action: bool | None = None,
        prefix_u_patches: list[torch.Tensor] | None = None,
        evidence_raw_vec: torch.Tensor | None = None,
        evidence_raw_bytes: bytes | None = None,
        evidence_value_vec: torch.Tensor | None = None,
        evidence_value_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        if self.input_stream.has_priority_control():
            ctrl = self.input_stream.pop_control()
            return {"preempted": True, "control": ctrl, "t_env": self.state.t_env}

        sched_ev = self.scheduler.admit(
            event_id,
            t_observed=t_observed,
            t_received=t_received,
            clock_domain=clock_domain,
            payload={},
        )
        dev, dt_type = self.model.device, self.model.lambdas.dtype
        g_vec = (
            torch.zeros(self.model.cfg.d_model, device=dev, dtype=dt_type)
            if goal_vec is None
            else goal_vec.to(device=dev, dtype=dt_type)
        )
        a_vec = (
            torch.zeros(self.model.cfg.d_model, device=dev, dtype=dt_type)
            if action_vec is None
            else action_vec.to(device=dev, dtype=dt_type)
        )
        drv = (
            torch.zeros(self.model.cfg.p_drives, device=dev, dtype=dt_type)
            if drives is None
            else drives.to(device=dev, dtype=dt_type)
        )
        u_dev = u_n.to(device=dev, dtype=dt_type)
        eff_prefix = (
            None
            if prefix_u_patches is None
            else [p.to(device=dev, dtype=dt_type) for p in prefix_u_patches]
        )
        eff_ev_raw = (
            None if evidence_raw_vec is None else evidence_raw_vec.to(device=dev, dtype=dt_type)
        )
        eff_ev_val = (
            None if evidence_value_vec is None else evidence_value_vec.to(device=dev, dtype=dt_type)
        )
        eff_conf = self.calibrated_credibility(source_id, quality)

        step_args: dict[str, Any] = {
            "event_id": event_id,
            "t_observed": sched_ev.t_observed,
            "u_n": u_dev,
            "goal_id": goal_id,
            "goal_vec": g_vec,
            "action_vec": a_vec,
            "drives": drv,
            "source_id": source_id,
            "source_kind": source_kind,
            "access_scope": access_scope,
            "allowed_scopes": allowed_scopes,
            "eff_conf": (
                0.25 * eff_conf if sched_ev.status == "late_requires_reverify" else eff_conf
            ),
            "entity_obs": entity_obs,
            "evidence_action": evidence_action,
            "supersedes_record_id": supersedes_record_id,
            "n_work_microsteps": n_work_microsteps,
            "object_refs": object_refs,
            "force_verify_only": sched_ev.status == "late_requires_reverify",
            "save_derived_conclusion": save_derived_conclusion,
            "sample_action": sample_action,
            "arrival_seq": sched_ev.arrival_seq,
            "prefix_u_patches": eff_prefix,
            "evidence_raw_vec": eff_ev_raw,
            "evidence_raw_bytes": None if evidence_raw_bytes is None else bytes(evidence_raw_bytes),
            "evidence_value_vec": eff_ev_val,
            "evidence_value_bytes": (
                None if evidence_value_bytes is None else bytes(evidence_value_bytes)
            ),
        }

        if sched_ev.status == "late_within_tolerance":
            if not self.snapshots or self.snapshots[0][1] > sched_ev.t_observed:
                step_args["eff_conf"] = 0.25 * eff_conf
                step_args["force_verify_only"] = True
                self.replay_log.append(
                    {
                        "seq": sched_ev.arrival_seq,
                        "t_observed": sched_ev.t_observed,
                        "event_id": event_id,
                        "kwargs": step_args,
                    }
                )
                res = self._run_core_step_(**step_args)
                res["replayed_events"] = 0
                res["schedule_status"] = "late_requires_reverify"
                res["downgraded_from_snapshot_eviction"] = True
                return res
            rollback_idx = 0
            for idx, snap in enumerate(self.snapshots):
                if snap[1] <= sched_ev.t_observed:
                    rollback_idx = idx
            _snap_seq, _snap_t, snap_state, snap_meta = self.snapshots[rollback_idx]
            del self.snapshots[rollback_idx + 1 :]
            self.state = snap_state.clone_detached()
            displaced_receipts = self.reward_ledger.rollback_to(int(snap_meta["n_intervals"]))
            del self.trajectory_buffer[int(snap_meta["n_trajs"]) :]
            del self.action_log[int(snap_meta["n_actions"]) :]
            keep_cids: set[str] = snap_meta["conclusion_ids"]
            for cid in list(self.conclusions.items.keys()):
                if cid not in keep_cids:
                    del self.conclusions.items[cid]
            for cid, active_flag in snap_meta["conclusion_active"].items():
                if cid in self.conclusions.items:
                    self.conclusions.items[cid].active = bool(active_flag)
            self.last_option_idx = snap_meta["last_option_idx"]

            snap_sort_key: tuple[float, int, str] = snap_meta["sort_key"]
            pending = [
                r
                for r in self.replay_log
                if (r["t_observed"], r["seq"], r["event_id"]) > snap_sort_key
            ]
            entry = {
                "seq": sched_ev.arrival_seq,
                "t_observed": sched_ev.t_observed,
                "event_id": event_id,
                "kwargs": step_args,
            }
            self.replay_log.append(entry)
            pending.append(entry)
            pending.sort(key=lambda r: (r["t_observed"], r["seq"], r["event_id"]))
            last_res: dict[str, Any] = {}
            for item in pending:
                last_res = self._run_core_step_(**item["kwargs"])
            for rid, t_occ, rew in displaced_receipts:
                iv_id = self.reward_ledger.attribute_receipt(rid, t_occ, rew)
                if iv_id is not None:
                    self.reward_ledger.claim_incremental_reward_delta(iv_id)
            for barrier in self.revocation_barriers:
                self.state, _ = cast(TaijiEventGraphV8, self.model).op_evidence_edit(
                    self.state,
                    action=barrier["action"],
                    record_id=barrier["record_id"],
                    source_kind=barrier["source_kind"],
                    access_scope=barrier["access_scope"],
                )
                if barrier["record_id"]:
                    self.conclusions.invalidate_by_dependency(
                        barrier["record_id"], hard_delete=(barrier["action"] == "delete")
                    )
            last_res["replayed_events"] = len(pending)
            last_res["schedule_status"] = sched_ev.status
            return last_res

        self.replay_log.append(
            {
                "seq": sched_ev.arrival_seq,
                "t_observed": sched_ev.t_observed,
                "event_id": event_id,
                "kwargs": step_args,
            }
        )
        res = self._run_core_step_(**step_args)
        res["replayed_events"] = 0
        res["schedule_status"] = sched_ev.status
        return res

    def feed_text_stream(
        self,
        stream_id: str,
        chunk: bytes,
        *,
        is_final: bool = False,
        control_kind: str | None = None,
        access_scope: str = "public",
        allowed_scopes: set[str] | None = None,
        goal_id: str | None = None,
    ) -> dict[str, Any]:
        if control_kind is not None:
            self.input_stream.push_control(control_kind, stream_id)
            ctrl = self.input_stream.pop_control()
            if control_kind in ("cancel", "stop"):
                self.cancelled = True
                if goal_id is not None and goal_id in self.goal_tree.goals:
                    self.goal_tree.cancel_subtree(goal_id)
            return {"preempted": True, "control": ctrl, "segments_processed": 0}

        segments = self.input_stream.feed_bytes(stream_id, chunk, is_final=is_final)
        outputs: list[dict[str, Any]] = []
        for seg in segments:
            if not seg.raw_bytes:
                continue
            b_ids = torch.tensor(list(seg.raw_bytes), device=self.model.device, dtype=torch.long)
            with torch.no_grad():
                u_patches = self.model.text_organ.encode_patches(
                    b_ids, patch_size=self.model.cfg.patch_size
                )
            n_patches = int(u_patches.shape[0])
            seg_summary = u_patches.mean(dim=0).detach()
            prefix_patches = [u_patches[p_idx].detach() for p_idx in range(max(0, n_patches - 1))]
            res = self.admit_and_step_event(
                event_id=f"{seg.stream_id}#seg{seg.segment_idx}",
                t_observed=self.state.t_env + 0.01,
                t_received=self.state.t_env + 0.01,
                u_n=u_patches[-1].detach(),
                goal_id=goal_id,
                source_id=stream_id,
                access_scope=access_scope,
                allowed_scopes=allowed_scopes,
                prefix_u_patches=prefix_patches,
                evidence_raw_vec=seg_summary,
                evidence_raw_bytes=seg.raw_bytes,
            )
            res["patches_stepped"] = n_patches
            outputs.append(res)
        return {
            "preempted": self.input_stream.has_priority_control(),
            "segments_processed": len(outputs),
            "outputs": outputs,
        }

    # =========================================================================
    # High-Level Verbatim Experience & Knowledge APIs
    # =========================================================================
    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        raw = str(text or "").encode("utf-8")
        if not raw:
            return torch.zeros(
                self.model.cfg.d_model, device=self.model.device, dtype=self.model.lambdas.dtype
            )
        b_ids = torch.tensor(list(raw), device=self.model.device, dtype=torch.long)
        return cast(torch.Tensor, self.model.text_organ.encode_bytes(b_ids).detach())

    def record_experience(
        self,
        *,
        record_id: str,
        source_kind: str,
        raw_text: str,
        query_text: str = "",
        answer_text: str = "",
        topic_key: str = "",
        source_id: str = "user",
        origin_source_id: str = "",
        access_scope: str = "public",
        supersedes_record_id: str = "",
        dependencies: Sequence[str] = (),
        verified: bool = True,
        verifier_receipt_id: str = "",
        reward: float | None = None,
        t_observed: float | None = None,
        goal_id: str | None = None,
        allowed_scopes: set[str] | None = None,
        save_derived_conclusion: bool = False,
    ) -> dict[str, Any]:
        """Admit a direct experience record into the ledger and fast `M_E` atomically."""
        t_obs = float(self.state.t_env + 0.1) if t_observed is None else float(t_observed)
        eff_cred = self.calibrated_credibility(source_id)
        rec, admit_info = self.experience_ledger.admit(
            record_id=record_id,
            source_kind=source_kind,
            raw_text=raw_text,
            source_id=source_id,
            origin_source_id=origin_source_id,
            access_scope=access_scope,
            query_text=query_text,
            answer_text=answer_text,
            topic_key=topic_key,
            t_observed=t_obs,
            dependencies=dependencies,
            supersedes_record_id=supersedes_record_id,
            credibility=eff_cred,
            reward=reward,
            verified=verified,
            verifier_receipt_id=verifier_receipt_id,
        )
        if not admit_info.get("admitted") or rec is None:
            return admit_info

        u_n = self.encode_text(raw_text)
        zero_emb = torch.zeros(
            self.model.cfg.d_model, device=self.model.device, dtype=self.model.lambdas.dtype
        )
        with torch.no_grad():
            wp = self.model.predict_world(
                self.state,
                u_n,
                zero_emb,
                max(0.0, t_obs - float(self.state.t_env)),
                allowed_scopes=allowed_scopes,
            )
            unc = float(wp["epistemic_uncertainty"].item())
        rec.epistemic_uncertainty = unc

        ev_action: Literal["add", "fact_update"] = "fact_update" if supersedes_record_id else "add"
        # Hetero-associative query -> answer binding in M_E when both query and answer exist
        if rec.query_text and rec.answer_text:
            ev_key_vec = self.encode_text(rec.query_text)
            ev_key_bytes = rec.query_text.encode("utf-8")
            ev_val_vec: torch.Tensor | None = self.encode_text(rec.answer_text)
            ev_val_bytes: bytes | None = rec.answer_text.encode("utf-8")
        else:
            ev_key_vec = u_n
            ev_key_bytes = rec.raw_bytes
            ev_val_vec = None
            ev_val_bytes = None
        entity_obs = self.encode_text(rec.topic_key).unsqueeze(0) if rec.topic_key else None

        # Ensure event-level credibility matches ledger (e.g. repost suppression -> 0.0)
        quality = EvidenceQualityTuple(
            credibility=rec.credibility,
            task_relevance=1.0,
            learnability=min(1.0, max(0.0, unc)),
        )
        step_res = self.admit_and_step_event(
            event_id=rec.record_id,
            t_observed=t_obs,
            t_received=t_obs,
            u_n=u_n,
            goal_id=goal_id,
            source_id=rec.origin_source_id,
            source_kind=rec.source_kind,
            access_scope=rec.access_scope,
            allowed_scopes=allowed_scopes,
            quality=quality,
            entity_obs=entity_obs,
            evidence_action=ev_action,
            supersedes_record_id=supersedes_record_id,
            save_derived_conclusion=save_derived_conclusion,
            evidence_raw_vec=ev_key_vec,
            evidence_raw_bytes=ev_key_bytes,
            evidence_value_vec=ev_val_vec,
            evidence_value_bytes=ev_val_bytes,
        )
        return {
            **admit_info,
            "epistemic_uncertainty": unc,
            "event_result": step_res,
        }

    def record_user_fact(
        self,
        *,
        record_id: str,
        raw_text: str,
        query_text: str = "",
        answer_text: str = "",
        topic_key: str = "",
        source_id: str = "user",
        origin_source_id: str = "",
        access_scope: str = "public",
        dependencies: Sequence[str] = (),
        t_observed: float | None = None,
        goal_id: str | None = None,
        save_derived_conclusion: bool = False,
    ) -> dict[str, Any]:
        return self.record_experience(
            record_id=record_id,
            source_kind="user_fact",
            raw_text=raw_text,
            query_text=query_text,
            answer_text=answer_text,
            topic_key=topic_key,
            source_id=source_id,
            origin_source_id=origin_source_id,
            access_scope=access_scope,
            dependencies=dependencies,
            verified=True,
            t_observed=t_observed,
            goal_id=goal_id,
            save_derived_conclusion=save_derived_conclusion,
        )

    def record_user_correction(
        self,
        *,
        record_id: str,
        supersedes_record_id: str,
        raw_text: str,
        query_text: str = "",
        answer_text: str = "",
        topic_key: str = "",
        source_id: str = "user",
        access_scope: str = "public",
        t_observed: float | None = None,
        goal_id: str | None = None,
    ) -> dict[str, Any]:
        return self.record_experience(
            record_id=record_id,
            source_kind="user_correction",
            raw_text=raw_text,
            query_text=query_text,
            answer_text=answer_text,
            topic_key=topic_key,
            source_id=source_id,
            origin_source_id=record_id,
            access_scope=access_scope,
            supersedes_record_id=supersedes_record_id,
            verified=True,
            t_observed=t_observed,
            goal_id=goal_id,
        )

    def record_tool_receipt(
        self,
        *,
        record_id: str,
        raw_text: str,
        tool_id: str = "local_tool",
        query_text: str = "",
        answer_text: str = "",
        topic_key: str = "",
        access_scope: str = "public",
        reward: float = 1.0,
        verified_correct: bool = True,
        goal_id: str | None = None,
        t_observed: float | None = None,
    ) -> dict[str, Any]:
        res = self.record_experience(
            record_id=record_id,
            source_kind="tool_receipt",
            raw_text=raw_text,
            query_text=query_text,
            answer_text=answer_text,
            topic_key=topic_key,
            source_id=tool_id,
            origin_source_id=record_id,
            access_scope=access_scope,
            reward=reward,
            verified=True,
            verifier_receipt_id=f"receipt:{record_id}",
            goal_id=goal_id,
            t_observed=t_observed,
        )
        if res.get("admitted"):
            if self.reward_ledger.intervals:
                latest_iv = self.reward_ledger.intervals[-1]
                t_occ = latest_iv.t_start
            else:
                t_occ = float(self.state.t_env)
            receipt_info = self.settle_receipt(
                receipt_id=f"receipt:{record_id}",
                t_occurred=t_occ,
                reward=float(reward),
                goal_id=goal_id,
                source_id=tool_id,
                verified_correct=verified_correct,
            )
            res["receipt_settlement"] = receipt_info
        return res

    def revoke_or_delete_knowledge(
        self,
        *,
        action: Literal["revoke", "delete"],
        record_id: str = "",
        source_kind: str | None = None,
        access_scope: str | None = None,
    ) -> dict[str, Any]:
        """Atomically revoke/delete across `M_E`, snapshots, replay log, conclusions & ledger."""
        # Record any already-consolidated targets for post-consolidation parameter unlearning
        pre_targets = self.experience_ledger._collect_cascade_targets(
            record_id=record_id, source_kind=source_kind, access_scope=access_scope
        )
        consolidated_tainted = [
            tid
            for tid in sorted(pre_targets)
            if tid in self.experience_ledger.records
            and self.experience_ledger.records[tid].status == "consolidated"
        ]
        prev_unlearn = set(self.state.param_unlearning_required)
        consolidated_set = set(consolidated_tainted)
        ev_info = self.revoke_or_delete_evidence(
            action=action,
            record_id=record_id,
            source_kind=source_kind,
            access_scope=access_scope,
        )
        self.state.param_unlearning_required = [
            rid
            for rid in self.state.param_unlearning_required
            if rid in prev_unlearn
            or rid in consolidated_set
            or rid not in self.experience_ledger.records
        ]
        for tid in consolidated_tainted:
            if tid not in self.state.param_unlearning_required:
                self.state.param_unlearning_required.append(tid)
        if action == "revoke":
            led_info = self.experience_ledger.revoke(
                record_id=record_id,
                source_kind=source_kind,
                access_scope=access_scope,
            )
        else:
            led_info = self.experience_ledger.delete(
                record_id=record_id,
                source_kind=source_kind,
                access_scope=access_scope,
            )
        # Scrub replay_log raw bytes on delete (§41.16 #12)
        if action == "delete":
            target_set = set(led_info.get("deleted_ids", []))
            for r in self.replay_log:
                kw = r["kwargs"]
                if (
                    (record_id and r["event_id"] == record_id)
                    or r["event_id"] in target_set
                    or (source_kind and kw.get("source_kind") == source_kind)
                    or (
                        access_scope
                        and not record_id
                        and not source_kind
                        and kw.get("access_scope") == access_scope
                    )
                ):
                    kw["evidence_raw_bytes"] = None
                    kw["evidence_raw_vec"] = None
                    kw["evidence_value_bytes"] = None
                    kw["evidence_value_vec"] = None
        return {
            "evidence": ev_info,
            "ledger": led_info,
            "param_unlearning_queued": consolidated_tainted,
        }

    def resolve_conflict(
        self,
        *,
        topic_key: str,
        winning_record_id: str,
        verifier_receipt_id: str,
        losing_action: Literal["revoke", "supersede", "reweight"] = "supersede",
        losing_weight_scale: float = 0.2,
    ) -> dict[str, Any]:
        """Resolve a conflict across ledger, `M_E`, and source credibility calibration."""
        res = self.experience_ledger.resolve_conflict(
            topic_key=topic_key,
            winning_record_id=winning_record_id,
            verifier_receipt_id=verifier_receipt_id,
            losing_action=losing_action,
            losing_credibility_scale=losing_weight_scale,
        )
        if not res.get("resolved"):
            return res
        win_src = str(res["winning_source_id"])
        self.update_source_credibility(win_src, verified_correct=True)
        for loser_id, loser_src in res["losing_records"]:
            self.update_source_credibility(str(loser_src), verified_correct=False)
            if losing_action == "revoke":
                self.revoke_or_delete_evidence(action="revoke", record_id=str(loser_id))
            elif losing_action == "reweight":
                self.state, _ = cast(TaijiEventGraphV8, self.model).op_evidence_edit(
                    self.state,
                    action="reweight",
                    record_id=str(loser_id),
                    new_weight_scale=float(losing_weight_scale),
                )
            else:
                self.state, _ = cast(TaijiEventGraphV8, self.model).op_evidence_edit(
                    self.state,
                    action="supersede",
                    record_id=str(winning_record_id),
                    supersedes_record_id=str(loser_id),
                )
        res["updated_source_credibility"] = dict(self.source_credibility)
        return res

    @torch.no_grad()
    def query_knowledge(
        self,
        query_text: str,
        *,
        allowed_scopes: set[str] | None = None,
        max_candidates: int = 32,
        include_consolidated: bool = True,
    ) -> KnowledgeRecallResult:
        """Query both fast associative `M_E` and verbatim `ExperienceLedger` with conflict sets."""
        q_vec = self.encode_text(query_text)
        ev_vec = self.model.read_evidence(self.state, q_vec, allowed_scopes=allowed_scopes)
        matched = self.experience_ledger.retrieve_candidates(
            query_text,
            allowed_scopes=allowed_scopes,
            max_candidates=max_candidates,
            include_consolidated=include_consolidated,
        )
        has_conflict, raw_sets = self.experience_ledger.partition_conflict_support_sets(
            matched, max_support_sets=self.model.cfg.max_support_sets
        )
        support_sets: list[dict[str, Any]] = []
        if has_conflict and raw_sets:
            raw_reads = self.model.read_evidence_support_sets(
                self.state, q_vec, raw_sets, allowed_scopes=allowed_scopes
            )
            by_id = {r.record_id: r for r in matched}
            for item in raw_reads:
                rids: list[str] = list(item["support_record_ids"])
                support_sets.append(
                    {
                        "support_record_ids": rids,
                        "read_vec": item["read_vec"],
                        "records": [
                            {
                                "record_id": rid,
                                "source_id": by_id[rid].source_id,
                                "answer_text": by_id[rid].answer_text or by_id[rid].raw_text,
                                "credibility": by_id[rid].credibility,
                            }
                            for rid in rids
                            if rid in by_id
                        ],
                    }
                )
        return KnowledgeRecallResult(
            query_text=query_text,
            evidence_vec_cog=ev_vec,
            matched_records=matched,
            has_conflict=has_conflict,
            support_sets=support_sets,
            abstain_or_verify_recommended=has_conflict,
        )

    @torch.no_grad()
    def generate_response(
        self,
        prompt_text: str,
        *,
        max_new_bytes: int = 96,
        temp: float = 0.0,
        top_p: float = 0.9,
        allowed_scopes: set[str] | None = None,
        goal_text: str | None = None,
        update_state: bool = False,
        ground_with_knowledge: bool = True,
        lesion_memory: bool = False,
    ) -> dict[str, Any]:
        """Generate UTF-8 bytes grounded in `M_E`/ledger without auto-admitting outputs."""
        eff_scopes: set[str] | None = set() if lesion_memory else allowed_scopes
        cited_record_ids: list[str] = []
        if ground_with_knowledge and not lesion_memory and str(prompt_text).strip():
            recall = self.query_knowledge(prompt_text, allowed_scopes=eff_scopes)
            if recall.has_conflict:
                options = [
                    f"{rec['source_id']}: {rec['answer_text']}"
                    for ss in recall.support_sets
                    for rec in ss.get("records", [])
                ]
                return {
                    "text": "",
                    "bytes": b"",
                    "utf8_valid_ratio": 1.0,
                    "dist3": 1.0,
                    "has_conflict": True,
                    "abstained_for_verification": True,
                    "support_sets": recall.support_sets,
                    "cited_record_ids": [r.record_id for r in recall.matched_records],
                    "verification_prompt": (
                        "检测到未解决冲突，请核验后再回答：" + " | ".join(options)
                    ),
                }
            cited_record_ids = [r.record_id for r in recall.matched_records]

        p_bytes = list(str(prompt_text).encode("utf-8"))
        dev, dt = self.model.device, self.model.lambdas.dtype
        zero_v = torch.zeros(self.model.cfg.d_model, device=dev, dtype=dt)
        zero_drv = torch.zeros(self.model.cfg.p_drives, device=dev, dtype=dt)
        eff_goal_text = prompt_text if goal_text is None else goal_text
        goal_v = self.encode_text(eff_goal_text) if eff_goal_text else zero_v
        st = self.state if update_state else self.state.clone_detached()
        p_sz = self.model.cfg.patch_size

        if not p_bytes:
            return {
                "text": "",
                "bytes": b"",
                "utf8_valid_ratio": 1.0,
                "dist3": 1.0,
                "has_conflict": False,
                "abstained_for_verification": False,
                "cited_record_ids": cited_record_ids,
            }

        all_bytes = list(p_bytes)
        logits: torch.Tensor | None = None
        for idx, b in enumerate(p_bytes):
            logits, st.expr_state = self.model.decode_next_byte_logits(
                st, b, goal_v, allowed_scopes=eff_scopes
            )
            if (idx + 1) % p_sz == 0:
                u_all = self.model.text_organ.encode_patches(
                    torch.tensor(all_bytes[: idx + 1], device=dev, dtype=torch.long),
                    patch_size=p_sz,
                )
                st = self.model.op_event_jump(
                    st,
                    u_n=u_all[-1],
                    goal_n=goal_v,
                    action_n=zero_v,
                    time_emb=zero_v,
                    source_emb=zero_v,
                    drives=zero_drv,
                    allowed_scopes=eff_scopes,
                )

        out_bytes: list[int] = []
        for _ in range(max(0, int(max_new_bytes))):
            assert logits is not None
            l_valid = logits[:256].float()
            if temp <= 0.0:
                nxt = int(torch.argmax(l_valid).item())
            else:
                probs = F.softmax(l_valid / float(temp), dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_p, dim=0)
                keep = cum - sorted_p < float(top_p)
                keep[0] = True
                filt = sorted_p * keep.to(sorted_p.dtype)
                filt = filt / filt.sum()
                nxt = int(sorted_idx[int(torch.multinomial(filt, 1).item())].item())
            if nxt == 256:
                break
            out_bytes.append(nxt)
            all_bytes.append(nxt)
            logits, st.expr_state = self.model.decode_next_byte_logits(
                st, nxt, goal_v, allowed_scopes=eff_scopes
            )
            if len(all_bytes) % p_sz == 0:
                u_all = self.model.text_organ.encode_patches(
                    torch.tensor(all_bytes, device=dev, dtype=torch.long), patch_size=p_sz
                )
                st = self.model.op_event_jump(
                    st,
                    u_n=u_all[-1],
                    goal_n=goal_v,
                    action_n=zero_v,
                    time_emb=zero_v,
                    source_emb=zero_v,
                    drives=zero_drv,
                    allowed_scopes=eff_scopes,
                )

        raw_out = bytes(out_bytes)
        text = raw_out.decode("utf-8", errors="replace")
        utf8_ratio = 1.0 - (text.count("\ufffd") / max(1, len(text))) if text else 1.0
        chars = list(text)
        if len(chars) >= 3:
            trigrams = [tuple(chars[i : i + 3]) for i in range(len(chars) - 2)]
            dist3 = len(set(trigrams)) / max(1, len(trigrams))
        else:
            dist3 = 1.0
        if update_state:
            self.state = st
        return {
            "text": text,
            "bytes": raw_out,
            "utf8_valid_ratio": float(utf8_ratio),
            "dist3": float(dist3),
            "has_conflict": False,
            "abstained_for_verification": False,
            "cited_record_ids": cited_record_ids,
        }

    def run_consolidation(
        self,
        *,
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
        config: V8ConsolidationConfig | None = None,
    ) -> V8ConsolidationReport:
        """Run shadow-copy sleep consolidation on eligible verified experiences."""
        return V8ShadowConsolidator().consolidate(
            self,
            retention_byte_batches=retention_byte_batches,
            eval_retention_batches=eval_retention_batches,
            config=config,
        )

    def unlearn_revoked_knowledge(
        self,
        *,
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
        config: V8ConsolidationConfig | None = None,
    ) -> V8UnlearningReport:
        """Remove revoked/deleted consolidated facts via exact anchor replay or bounded fallback."""
        return V8ShadowConsolidator().unlearn_revoked(
            self,
            retention_byte_batches=retention_byte_batches,
            eval_retention_batches=eval_retention_batches,
            config=config,
        )

    # =========================================================================
    # Atomic Session Persistence
    # =========================================================================
    def save_session(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SESSION_SCHEMA,
            "capsule": self.model.export_capsule(),
            "state": self.state.to_dict(),
            "experience_ledger": self.experience_ledger.to_dict(),
            "source_credibility": dict(self.source_credibility),
            "revocation_barriers": [dict(b) for b in self.revocation_barriers],
            "goal_tree": _goal_tree_to_dict(self.goal_tree),
            "conclusions": _conclusions_to_dict(self.conclusions),
            "reward_ledger": _reward_ledger_to_dict(self.reward_ledger),
            "last_option_idx": self.last_option_idx,
            "legal_mask_version": self.legal_mask_version,
            "consolidation_history": [dict(h) for h in self.consolidation_history],
            "rollback_anchors": [dict(a) for a in self.rollback_anchors],
            "max_rollback_anchors": int(self.max_rollback_anchors),
            "max_contributions": int(self.memory_budget.max_contributions),
            "max_snapshots": int(self.memory_budget.max_snapshots),
            "late_tolerance_s": float(self.scheduler.late_tolerance_s),
            "max_blocking_ms": float(self.safe_segment_budget.max_blocking_ms),
            "max_chunk_bytes": int(self.input_stream.max_chunk_bytes),
            "default_sample_action": bool(self.default_sample_action),
        }
        tmp = p.with_name(f"{p.name}.tmp")
        torch.save(payload, tmp)
        tmp.replace(p)
        return p

    @classmethod
    def load_session(
        cls, path: str | Path, *, device: torch.device | str = "cpu"
    ) -> V8SubjectSession:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("schema") != SESSION_SCHEMA:
            raise ValueError(f"Unsupported V8 session schema: {payload.get('schema')}")
        model = TaijiEventGraphV8.from_capsule(payload["capsule"], device=device)
        state = V7SubjectState.from_dict(
            payload["state"], device=model.device, dtype=model.lambdas.dtype
        )
        rl_data = payload.get("reward_ledger") or {}
        session = cls(
            model,
            subject_id=state.subject_id,
            max_contributions=int(payload.get("max_contributions", model.cfg.max_contributions)),
            max_snapshots=int(payload.get("max_snapshots", 16)),
            late_tolerance_s=float(payload.get("late_tolerance_s", 2.0)),
            receipt_timeout_s=float(rl_data.get("receipt_timeout_s", 30.0)),
            max_blocking_ms=float(payload.get("max_blocking_ms", 15.0)),
            max_chunk_bytes=int(payload.get("max_chunk_bytes", 256)),
            legal_mask_version=str(payload.get("legal_mask_version", "v8-mask-1")),
            default_sample_action=bool(payload.get("default_sample_action", True)),
        )
        session.state = state
        session.experience_ledger = ExperienceLedger.from_dict(
            payload.get("experience_ledger") or {}
        )
        session.source_credibility = {
            str(k): float(v) for k, v in (payload.get("source_credibility") or {}).items()
        }
        session.revocation_barriers = [dict(b) for b in (payload.get("revocation_barriers") or [])]
        session.goal_tree = _goal_tree_from_dict(payload.get("goal_tree"))
        session.conclusions = _conclusions_from_dict(payload.get("conclusions"))
        session.reward_ledger = _reward_ledger_from_dict(rl_data)
        raw_last_opt = payload.get("last_option_idx")
        session.last_option_idx = None if raw_last_opt is None else int(raw_last_opt)
        session.consolidation_history = [
            dict(h) for h in (payload.get("consolidation_history") or [])
        ]
        session.rollback_anchors = [dict(a) for a in (payload.get("rollback_anchors") or [])]
        session.max_rollback_anchors = int(payload.get("max_rollback_anchors", 4))
        session._reset_aligned_snapshots_()
        session.current_policy_chain()
        return session
