"""Live §41.16 22-rule closed-loop runtime & topology-alignment session for Taiji v7."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from taiji.event_v5_runtime import (
    ClockDomainConverter,
    DerivedConclusionStore,
    EventTimeScheduler,
    EvidenceQualityTuple,
    GoalTreeManager,
    IncrementalInputStream,
    IntervalRewardLedger,
    MemoryBudgetManager,
    PolicyChainRevision,
    SafeSegmentBudget,
    TypedActionProposal,
    V5SubjectSession,
    joint_behavior_log_prob,
)
from taiji.v7.model import TaijiEventGraphV7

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
    "V7SubjectSession",
    "joint_behavior_log_prob",
]


class V7SubjectSession(V5SubjectSession):
    """Unified 22-rule live session for `TaijiEventGraphV7` across 6 growth/calibration axes."""

    model: Any
    state: Any

    def __init__(
        self,
        model: TaijiEventGraphV7,
        *,
        subject_id: str = "taiji-v7-subject",
        max_contributions: int | None = None,
        max_snapshots: int = 16,
        late_tolerance_s: float = 2.0,
        receipt_timeout_s: float = 30.0,
        max_blocking_ms: float = 15.0,
        max_chunk_bytes: int = 256,
        legal_mask_version: str = "v7-mask-1",
        default_sample_action: bool = True,
        max_replay_log: int = 256,
        max_action_log: int = 1024,
    ) -> None:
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
        import torch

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
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_evidence_head_growth_(self, n_added: int = 1) -> PolicyChainRevision:
        self.state = self.model.align_state_after_evidence_head_growth(self.state, n_added=n_added)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_evidence_head_pruning_(
        self, keep_head_indices: Sequence[int]
    ) -> PolicyChainRevision:
        self.state = self.model.align_state_after_evidence_head_pruning(
            self.state, keep_head_indices
        )
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_residual_group_growth_(self, n_added: int = 1) -> PolicyChainRevision:
        self.state = self.model.align_state_after_residual_group_growth(self.state, n_added=n_added)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()
