"""Live closed-loop runtime & growth-alignment session wrapper for Taiji Event Graph v6."""

from __future__ import annotations

from collections.abc import Sequence

from taiji.event_graph_v6 import TaijiEventGraphV6, V6SubjectState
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


class V6SubjectSession(V5SubjectSession):
    """Unified §41.16 22-rule live session for `TaijiEventGraphV6` + 5-axis topology alignment."""

    model: TaijiEventGraphV6
    state: V6SubjectState

    def __init__(
        self,
        model: TaijiEventGraphV6,
        *,
        subject_id: str = "taiji-v6-subject",
        max_contributions: int | None = None,
        max_snapshots: int = 16,
        late_tolerance_s: float = 2.0,
        receipt_timeout_s: float = 30.0,
        max_blocking_ms: float = 15.0,
        max_chunk_bytes: int = 256,
        legal_mask_version: str = "v6-mask-1",
        default_sample_action: bool = True,
        max_replay_log: int = 256,
        max_action_log: int = 1024,
    ) -> None:
        super().__init__(
            model,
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

    def align_after_bus_growth_(self, k_dim: int) -> PolicyChainRevision:
        self.state = self.model.align_state_after_bus_growth(self.state, k_dim)
        self._reset_aligned_snapshots_()
        return self.current_policy_chain()

    def align_after_bus_pruning_(self, keep_bus_indices: Sequence[int]) -> PolicyChainRevision:
        self.state = self.model.align_state_after_bus_pruning(self.state, keep_bus_indices)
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
    "V6SubjectSession",
    "joint_behavior_log_prob",
]
