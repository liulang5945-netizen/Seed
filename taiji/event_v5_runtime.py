"""Execution, Scheduling, Goal, Memory-Budget & Credit Contracts for Taiji v5 (§41.16).

Implements items #3, #4, #5, #6, #8 (typed action), #10, #15, #17, #18, #19, #22
from the §41.16 static audit closure. Zero imports from `seed/`, `neuroplex/`,
or `transformers/`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import torch

from taiji.event_graph_v5 import (
    V5_OPTION_KINDS,
    TaijiEventGraphV5,
    V5SubjectState,
    compute_v5_option_losses,
)
from taiji.event_graph_v6 import TaijiEventGraphV6, V6SubjectState

SubjectGraphModel = TaijiEventGraphV5 | TaijiEventGraphV6
SubjectGraphState = V5SubjectState | V6SubjectState


# =============================================================================
# #3: Multi-Goal & Subgoal State Machine (`GoalTreeManager`)
# =============================================================================
@dataclass
class V5GoalNode:
    goal_id: str
    description: str
    parent_id: str | None = None
    priority: float = 1.0
    max_retries: int = 3
    retries_used: int = 0
    resource_lock: str | None = None
    model_believed_done: bool = False
    env_confirmed_done: bool = False
    cancelled: bool = False
    failed: bool = False
    completion_evidence_ids: list[str] = field(default_factory=list)
    children_ids: list[str] = field(default_factory=list)

    @property
    def is_active(self) -> bool:
        return not (self.env_confirmed_done or self.cancelled or self.failed)


class GoalTreeManager:
    """#3: Parent-child goal decomposition, cancellation propagation, and env-confirmed completion."""

    def __init__(self) -> None:
        self.goals: dict[str, V5GoalNode] = {}
        self.resource_locks: dict[str, str] = {}  # resource_key -> goal_id

    def add_goal(
        self,
        goal_id: str,
        description: str,
        *,
        parent_id: str | None = None,
        priority: float = 1.0,
        max_retries: int = 3,
        resource_lock: str | None = None,
    ) -> V5GoalNode:
        if resource_lock is not None:
            holder = self.resource_locks.get(resource_lock)
            if holder is not None and holder != goal_id and self.goals[holder].is_active:
                raise RuntimeError(f"Resource '{resource_lock}' already locked by goal '{holder}'")
            self.resource_locks[resource_lock] = goal_id
        node = V5GoalNode(
            goal_id=goal_id,
            description=description,
            parent_id=parent_id,
            priority=float(priority),
            max_retries=int(max_retries),
            resource_lock=resource_lock,
        )
        self.goals[goal_id] = node
        if parent_id is not None and parent_id in self.goals:
            self.goals[parent_id].children_ids.append(goal_id)
        return node

    def mark_model_believed_done(self, goal_id: str) -> None:
        """Model believes goal is done; does NOT set `env_confirmed_done`."""
        self.goals[goal_id].model_believed_done = True

    def confirm_env_done(self, goal_id: str, evidence_id: str) -> None:
        """Only verified external receipt/evidence may confirm environmental completion."""
        g = self.goals[goal_id]
        g.env_confirmed_done = True
        g.model_believed_done = True
        g.completion_evidence_ids.append(str(evidence_id))
        if g.resource_lock and self.resource_locks.get(g.resource_lock) == goal_id:
            del self.resource_locks[g.resource_lock]

    def record_failure_or_retry(self, goal_id: str) -> dict[str, Any]:
        g = self.goals[goal_id]
        g.retries_used += 1
        if g.retries_used > g.max_retries:
            g.failed = True
            if g.resource_lock and self.resource_locks.get(g.resource_lock) == goal_id:
                del self.resource_locks[g.resource_lock]
            return {"goal_id": goal_id, "replan_required": True, "exhausted": True}
        return {"goal_id": goal_id, "replan_required": True, "exhausted": False}

    def cancel_subtree(self, goal_id: str) -> list[str]:
        """Propagate cancellation to `goal_id` and all descendants, releasing resource locks."""
        cancelled: list[str] = []
        stack = [goal_id]
        while stack:
            gid = stack.pop()
            g = self.goals.get(gid)
            if g is None or g.cancelled:
                continue
            g.cancelled = True
            if g.resource_lock and self.resource_locks.get(g.resource_lock) == gid:
                del self.resource_locks[g.resource_lock]
            cancelled.append(gid)
            stack.extend(g.children_ids)
        return cancelled


# =============================================================================
# #4: Derived Conclusion Store (Persistent Reasoning Output, Non-External-Evidence)
# =============================================================================
@dataclass
class DerivedConclusion:
    derivation_id: str
    content: str
    source_deps: tuple[str, ...]
    created_t_env: float
    origin: Literal["derived_conclusion"] = "derived_conclusion"
    external_evidence_weight: float = 0.0
    active: bool = True


class DerivedConclusionStore:
    """#4: Stores traceable derived conclusions without inflating external evidence counts."""

    def __init__(self) -> None:
        self.items: dict[str, DerivedConclusion] = {}

    def save_conclusion(
        self,
        derivation_id: str,
        content: str,
        *,
        source_deps: tuple[str, ...],
        t_env: float,
    ) -> DerivedConclusion:
        item = DerivedConclusion(
            derivation_id=derivation_id,
            content=content,
            source_deps=tuple(source_deps),
            created_t_env=float(t_env),
            origin="derived_conclusion",
            external_evidence_weight=0.0,
            active=True,
        )
        self.items[derivation_id] = item
        return item

    def invalidate_by_dependency(self, dep_id: str, *, hard_delete: bool = False) -> list[str]:
        affected: list[str] = []
        for did, item in list(self.items.items()):
            if item.active and dep_id in item.source_deps:
                affected.append(did)
                if hard_delete:
                    del self.items[did]
                else:
                    item.active = False
        return affected

    def active_conclusions(self) -> list[DerivedConclusion]:
        return [c for c in self.items.values() if c.active]


# =============================================================================
# #5: Incremental Input Stream & Priority Control Channel
# =============================================================================
@dataclass
class StreamSegment:
    stream_id: str
    segment_idx: int
    raw_bytes: bytes
    is_final: bool


class IncrementalInputStream:
    """#5: Chunked incremental encoding, final merge dedup, and high-priority control preemption."""

    def __init__(self, *, max_chunk_bytes: int = 256) -> None:
        self.max_chunk_bytes = int(max_chunk_bytes)
        self._buffers: dict[str, bytearray] = {}
        self._seg_counts: dict[str, int] = {}
        self._finalized: set[str] = set()
        self.control_queue: list[dict[str, Any]] = []

    def push_control(self, kind: str, target_stream_id: str | None = None) -> None:
        """Priority control channel (cancel/stop) preempts ongoing long-text encoding."""
        self.control_queue.append({"kind": str(kind), "target_stream_id": target_stream_id})

    def has_priority_control(self) -> bool:
        return len(self.control_queue) > 0

    def pop_control(self) -> dict[str, Any] | None:
        return self.control_queue.pop(0) if self.control_queue else None

    def feed_bytes(
        self, stream_id: str, chunk: bytes, *, is_final: bool = False
    ) -> list[StreamSegment]:
        if stream_id in self._finalized:
            return []  # Dedup already-finalized stream
        buf = self._buffers.setdefault(stream_id, bytearray())
        buf.extend(chunk)
        emitted: list[StreamSegment] = []
        while len(buf) >= self.max_chunk_bytes:
            if self.has_priority_control():
                break  # Preempt immediately at segment boundary!
            seg_bytes = bytes(buf[: self.max_chunk_bytes])
            del buf[: self.max_chunk_bytes]
            idx = self._seg_counts.get(stream_id, 0)
            self._seg_counts[stream_id] = idx + 1
            emitted.append(StreamSegment(stream_id, idx, seg_bytes, is_final=False))
        if is_final and not self.has_priority_control():
            self._finalized.add(stream_id)
            rem = bytes(buf)
            buf.clear()
            if rem:
                idx = self._seg_counts.get(stream_id, 0)
                self._seg_counts[stream_id] = idx + 1
                emitted.append(StreamSegment(stream_id, idx, rem, is_final=True))
            elif emitted:
                emitted[-1].is_final = True
        return emitted


# =============================================================================
# #6: Late, Simultaneous & Cross-Clock-Domain Event Scheduler
# =============================================================================
class ClockDomainConverter:
    """#6: Explicit linear conversion between clock domains (`sim_env_s`, `monotonic_s`, `wall_utc_s`)."""

    def __init__(self, offsets_to_env: dict[str, float] | None = None) -> None:
        self.offsets_to_env: dict[str, float] = dict(
            offsets_to_env or {"sim_env_s": 0.0, "monotonic_s": 0.0, "wall_utc_s": 0.0}
        )

    def to_env_time(self, t_val: float, domain: str) -> float:
        if domain not in self.offsets_to_env:
            raise ValueError(f"Unknown clock domain: {domain}")
        return float(t_val + self.offsets_to_env[domain])


@dataclass
class ScheduledEvent:
    event_id: str
    t_observed: float
    t_received: float
    clock_domain: str
    arrival_seq: int
    payload: dict[str, Any]
    status: Literal["on_time", "late_within_tolerance", "late_requires_reverify"] = "on_time"


class EventTimeScheduler:
    """#6: Deterministic simultaneous ordering & bounded late-event handling."""

    def __init__(
        self,
        *,
        late_tolerance_s: float = 2.0,
        converter: ClockDomainConverter | None = None,
    ) -> None:
        self.late_tolerance_s = float(late_tolerance_s)
        self.converter = converter if converter is not None else ClockDomainConverter()
        self.watermark_t_env: float = 0.0
        self._seq: int = 0
        self.queue: list[ScheduledEvent] = []

    def admit(
        self,
        event_id: str,
        *,
        t_observed: float,
        t_received: float,
        clock_domain: str = "sim_env_s",
        payload: dict[str, Any] | None = None,
    ) -> ScheduledEvent:
        t_obs_env = self.converter.to_env_time(t_observed, clock_domain)
        t_rec_env = self.converter.to_env_time(t_received, clock_domain)
        self._seq += 1
        lag = self.watermark_t_env - t_obs_env
        if lag <= 0.0:
            status: Literal["on_time", "late_within_tolerance", "late_requires_reverify"] = (
                "on_time"
            )
            self.watermark_t_env = t_obs_env
        elif lag <= self.late_tolerance_s:
            status = "late_within_tolerance"
        else:
            status = "late_requires_reverify"
        ev = ScheduledEvent(
            event_id=str(event_id),
            t_observed=t_obs_env,
            t_received=t_rec_env,
            clock_domain=clock_domain,
            arrival_seq=self._seq,
            payload=dict(payload or {}),
            status=status,
        )
        self.queue.append(ev)
        self.queue.sort(key=lambda e: (e.t_observed, e.arrival_seq, e.event_id))
        return ev


# =============================================================================
# #8: Typed Action Proposal Interface
# =============================================================================
@dataclass(frozen=True)
class TypedActionProposal:
    """#8: Structured executable action with units, object refs, and explicit guard conditions."""

    action_id: str
    tool_name: str
    args: dict[str, Any]
    units: dict[str, str]
    object_refs: tuple[str, ...]
    preconditions: tuple[str, ...]
    done_condition: str
    abort_condition: str
    is_fallback: bool = False


# =============================================================================
# #10: Separation of Credibility, Task Relevance, and Learnability
# =============================================================================
@dataclass(frozen=True)
class EvidenceQualityTuple:
    """#10: Strictly separates calibrated credibility, task relevance, and learnability."""

    credibility: float | None  # None when unverified -> neutral prior 0.5
    task_relevance: float
    learnability: float

    def effective_credibility(self) -> float:
        return 0.5 if self.credibility is None else float(min(max(self.credibility, 0.0), 1.0))


# =============================================================================
# #15: Bounded Storage & Honest Revocation Horizon (`MemoryBudgetManager`)
# =============================================================================
class MemoryBudgetManager:
    """#15: Enforces storage caps and tracks exact revocation horizon honestly."""

    def __init__(self, *, max_contributions: int = 2048, max_snapshots: int = 16) -> None:
        self.max_contributions = int(max_contributions)
        self.max_snapshots = int(max_snapshots)
        self.exact_revocation_horizon_seq: int = 0
        self.evicted_count: int = 0

    def enforce_contributions_cap(self, contributions: list[Any], current_event_seq: int) -> int:
        overflow = len(contributions) - self.max_contributions
        if overflow <= 0:
            return 0
        del contributions[:overflow]
        self.evicted_count += overflow
        self.exact_revocation_horizon_seq = max(
            self.exact_revocation_horizon_seq, current_event_seq
        )
        return overflow

    def can_guarantee_exact_revocation(self, target_event_seq: int) -> bool:
        return int(target_event_seq) >= self.exact_revocation_horizon_seq

    def enforce_snapshots_cap(self, snapshots: list[Any]) -> int:
        overflow = len(snapshots) - self.max_snapshots
        if overflow <= 0:
            return 0
        oldest_seq = int(snapshots[overflow - 1][0])
        del snapshots[:overflow]
        self.evicted_count += overflow
        self.exact_revocation_horizon_seq = max(self.exact_revocation_horizon_seq, oldest_seq)
        return overflow


# =============================================================================
# #17: Joint Behavior Log-Probability (Template + Args)
# =============================================================================
def joint_behavior_log_prob(log_p_template: float, log_p_args: float) -> float:
    """#17: Complete behavior log-probability for unbiased off-policy / IS correction."""
    return float(log_p_template) + float(log_p_args)


# =============================================================================
# #18: Interval-Owned Delayed Reward Ledger (Zero Double-Counting)
# =============================================================================
@dataclass
class OptionIntervalRecord:
    interval_id: str
    t_start: float
    t_end: float
    compute_cost: float
    direct_reward: float = 0.0
    receipt_ids: set[str] = field(default_factory=set)
    status: Literal["open", "settled", "unresolved_timeout"] = "open"
    bootstrapped: bool = False
    settled_reward_applied: float = 0.0
    chain_id: str = ""


class IntervalRewardLedger:
    """#18: Maps every receipt to its unique owning `[t_start, t_end)` interval (no double counting)."""

    def __init__(self, *, receipt_timeout_s: float = 30.0) -> None:
        self.receipt_timeout_s = float(receipt_timeout_s)
        self.intervals: list[OptionIntervalRecord] = []
        self._seen_receipts: set[str] = set()
        self._receipt_history: list[tuple[str, float, float]] = []

    def rollback_to(self, n_intervals: int) -> list[tuple[str, float, float]]:
        """Truncate intervals back to `n_intervals` and return displaced receipts for re-attribution."""
        keep = max(0, min(int(n_intervals), len(self.intervals)))
        removed = self.intervals[keep:]
        del self.intervals[keep:]
        removed_rids: set[str] = set()
        for rec in removed:
            removed_rids.update(rec.receipt_ids)
        if not removed_rids:
            return []
        self._seen_receipts.difference_update(removed_rids)
        displaced: list[tuple[str, float, float]] = []
        kept_hist: list[tuple[str, float, float]] = []
        for entry in self._receipt_history:
            if entry[0] in removed_rids:
                displaced.append(entry)
            else:
                kept_hist.append(entry)
        self._receipt_history = kept_hist
        return displaced

    def register_interval(
        self,
        interval_id: str,
        t_start: float,
        t_end: float,
        compute_cost: float,
        *,
        chain_id: str = "",
    ) -> OptionIntervalRecord:
        rec = OptionIntervalRecord(
            interval_id,
            float(t_start),
            float(t_end),
            float(compute_cost),
            chain_id=chain_id,
        )
        self.intervals.append(rec)
        return rec

    def get_interval(self, interval_id: str) -> OptionIntervalRecord | None:
        for rec in self.intervals:
            if rec.interval_id == interval_id:
                return rec
        return None

    def mark_bootstrapped(self, interval_id: str) -> None:
        rec = self.get_interval(interval_id)
        if rec is not None:
            rec.bootstrapped = True

    def claim_incremental_reward_delta(self, interval_id: str) -> float:
        """Return only newly arrived reward delta for `interval_id` so late receipts never double-count."""
        rec = self.get_interval(interval_id)
        if rec is None:
            return 0.0
        delta = rec.direct_reward - rec.settled_reward_applied
        rec.settled_reward_applied = rec.direct_reward
        return float(delta)

    def attribute_receipt(self, receipt_id: str, t_occurred: float, reward: float) -> str | None:
        """Assign receipt strictly once to its owning interval; never duplicates across intervals."""
        if receipt_id in self._seen_receipts:
            return None
        for rec in self.intervals:
            if rec.t_start <= t_occurred < rec.t_end or (
                rec.t_start == rec.t_end and abs(t_occurred - rec.t_start) < 1e-9
            ):
                self._seen_receipts.add(receipt_id)
                self._receipt_history.append((receipt_id, float(t_occurred), float(reward)))
                rec.receipt_ids.add(receipt_id)
                rec.direct_reward += float(reward)
                rec.status = "settled"
                return rec.interval_id
        return None

    def expire_timed_out(self, now_t_env: float) -> list[str]:
        timed_out: list[str] = []
        for rec in self.intervals:
            if rec.status == "open" and (now_t_env - rec.t_end) > self.receipt_timeout_s:
                rec.status = "unresolved_timeout"
                timed_out.append(rec.interval_id)
        return timed_out

    def compute_discounted_returns(
        self, *, beta_time: float = 0.05, beta_compute: float = 0.01, next_value: float = 0.0
    ) -> list[float]:
        """Propagate credit backwards strictly through the SMDP return chain (no double-counting)."""
        n = len(self.intervals)
        returns = [0.0] * n
        running = float(next_value)
        for i in range(n - 1, -1, -1):
            rec = self.intervals[i]
            dt = max(0.0, rec.t_end - rec.t_start)
            gamma = math.exp(-beta_time * dt - beta_compute * max(0.0, rec.compute_cost))
            running = rec.direct_reward + gamma * running
            returns[i] = running
        return returns


# =============================================================================
# #19: Full Decision-Chain Policy Version Freeze (`PolicyChainRevision`)
# =============================================================================
@dataclass(frozen=True)
class PolicyChainRevision:
    """#19: Captures complete decision-chain digest; any change invalidates on-policy reuse."""

    enc_rev: int
    topology_sig: str
    legal_mask_version: str
    weights_digest: str

    @property
    def chain_id(self) -> str:
        raw = json.dumps(
            {
                "enc_rev": self.enc_rev,
                "topology_sig": self.topology_sig,
                "legal_mask_version": self.legal_mask_version,
                "weights_digest": self.weights_digest,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def is_on_policy_compatible(self, trajectory_chain_id: str) -> bool:
        return self.chain_id == str(trajectory_chain_id)


# =============================================================================
# #22: Safe-Segment Maximum Blocking Budget (`SafeSegmentBudget`)
# =============================================================================
class SafeSegmentBudget:
    """#22: Bounds uninterruptible blocking time and verifies pre-commit event version."""

    def __init__(self, *, max_blocking_ms: float = 15.0, rebuild_chunk_size: int = 64) -> None:
        self.max_blocking_ms = float(max_blocking_ms)
        self.rebuild_chunk_size = int(rebuild_chunk_size)

    def run_chunked_shadow_op(
        self,
        items: list[Any],
        step_fn: Callable[[Any], None],
        *,
        expected_event_seq: int,
        get_current_event_seq: Callable[[], int],
        is_cancelled: Callable[[], bool],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        processed = 0
        for idx in range(0, len(items), self.rebuild_chunk_size):
            if is_cancelled():
                return {"committed": False, "reason": "cancelled", "processed": processed}
            if get_current_event_seq() != expected_event_seq:
                return {"committed": False, "reason": "stale_event_seq", "processed": processed}
            for item in items[idx : idx + self.rebuild_chunk_size]:
                step_fn(item)
                processed += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self.max_blocking_ms and processed < len(items):
                return {
                    "committed": False,
                    "reason": "yield_budget_exceeded",
                    "processed": processed,
                    "elapsed_ms": elapsed_ms,
                }
        if get_current_event_seq() != expected_event_seq or is_cancelled():
            return {
                "committed": False,
                "reason": "pre_commit_version_mismatch",
                "processed": processed,
            }
        return {
            "committed": True,
            "reason": "ok",
            "processed": processed,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


# =============================================================================
# §41.12 Live Closed-Loop Runtime Session (`V5SubjectSession`)
# =============================================================================
class V5SubjectSession:
    """Unified live runtime wiring all 22 §41.16 rules into the §41.12 7-step loop."""

    def __init__(
        self,
        model: SubjectGraphModel,
        *,
        subject_id: str = "taiji-v5-subject",
        max_contributions: int | None = None,
        max_snapshots: int = 16,
        late_tolerance_s: float = 2.0,
        receipt_timeout_s: float = 30.0,
        max_blocking_ms: float = 15.0,
        max_chunk_bytes: int = 256,
        legal_mask_version: str = "v5-mask-1",
        default_sample_action: bool = True,
        max_replay_log: int = 256,
        max_action_log: int = 1024,
    ) -> None:
        self.model: SubjectGraphModel = model
        self.default_sample_action = bool(default_sample_action)
        self.max_replay_log = max(1, int(max_replay_log))
        self.max_action_log = max(1, int(max_action_log))
        eff_max_contrib = (
            int(max_contributions)
            if max_contributions is not None
            else int(model.cfg.max_contributions)
        )
        self.state: SubjectGraphState = model.init_state(subject_id=subject_id)
        self.goal_tree = GoalTreeManager()
        self.conclusions = DerivedConclusionStore()
        self.input_stream = IncrementalInputStream(max_chunk_bytes=max_chunk_bytes)
        self.scheduler = EventTimeScheduler(late_tolerance_s=late_tolerance_s)
        self.memory_budget = MemoryBudgetManager(
            max_contributions=eff_max_contrib, max_snapshots=max_snapshots
        )
        self.reward_ledger = IntervalRewardLedger(receipt_timeout_s=receipt_timeout_s)
        self.safe_segment_budget = SafeSegmentBudget(max_blocking_ms=max_blocking_ms)
        self.legal_mask_version = str(legal_mask_version)
        self.active_chain: PolicyChainRevision = self.current_policy_chain()
        self.source_credibility: dict[str, float] = {}
        self.replay_log: list[dict[str, Any]] = []
        self.trajectory_buffer: list[dict[str, Any]] = []
        self.action_log: list[TypedActionProposal] = []
        self.revocation_barriers: list[dict[str, Any]] = []
        self.last_option_idx: int | None = None
        self.cancelled: bool = False
        self.snapshots: list[tuple[int, float, SubjectGraphState, dict[str, Any]]] = [
            (
                0,
                0.0,
                self.state.clone_detached(),
                self._capture_rollback_meta((-float("inf"), 0, "")),
            )
        ]

    def current_policy_chain(self) -> PolicyChainRevision:
        """#19: Snapshot complete decision-chain revision across enc_rev, topology, mask, weights."""
        if isinstance(self.model, TaijiEventGraphV6):
            topo_sig = str(sorted(self.model.topology_summary().items()))
        else:
            topo_sig = (
                str([cast(Any, g).u_g for g in self.model.groups])
                + f":r{len(self.model.residual_groups)}"
            )
        rev = PolicyChainRevision(
            enc_rev=int(self.state.enc_rev),
            topology_sig=topo_sig,
            legal_mask_version=self.legal_mask_version,
            weights_digest=self.model.policy_chain_digest(
                legal_mask_version=self.legal_mask_version
            ),
        )
        self.active_chain = rev
        return rev

    def calibrated_credibility(
        self, source_id: str, quality: EvidenceQualityTuple | None = None
    ) -> float:
        """#10: Strict separation of credibility (empirical/verified) from relevance/learnability."""
        if quality is not None and quality.credibility is not None:
            return quality.effective_credibility()
        if source_id in self.source_credibility:
            return float(self.source_credibility[source_id])
        return 0.5

    def update_source_credibility(
        self, source_id: str, *, verified_correct: bool, lr: float = 0.25
    ) -> float:
        cur = self.source_credibility.get(source_id, 0.5)
        target = 1.0 if verified_correct else 0.0
        updated = (1.0 - float(lr)) * cur + float(lr) * target
        self.source_credibility[source_id] = float(min(max(updated, 0.0), 1.0))
        return self.source_credibility[source_id]

    def _capture_rollback_meta(self, sort_key: tuple[float, int, str]) -> dict[str, Any]:
        return {
            "sort_key": sort_key,
            "n_intervals": len(self.reward_ledger.intervals),
            "n_trajs": len(self.trajectory_buffer),
            "n_actions": len(self.action_log),
            "conclusion_ids": set(self.conclusions.items.keys()),
            "conclusion_active": {k: bool(v.active) for k, v in self.conclusions.items.items()},
            "last_option_idx": self.last_option_idx,
        }

    def _save_snapshot_(self, sort_key: tuple[float, int, str]) -> None:
        self.snapshots.append(
            (
                int(self.state.event_seq),
                float(self.state.t_env),
                self.state.clone_detached(),
                self._capture_rollback_meta(sort_key),
            )
        )
        evicted_snaps = self.memory_budget.enforce_snapshots_cap(self.snapshots)
        if evicted_snaps > 0 and self.snapshots:
            oldest_key: tuple[float, int, str] = self.snapshots[0][3]["sort_key"]
            self.replay_log = [
                r
                for r in self.replay_log
                if (r["t_observed"], r["seq"], r["event_id"]) > oldest_key
            ]
        if len(self.replay_log) > self.max_replay_log:
            del self.replay_log[: len(self.replay_log) - self.max_replay_log]
        if len(self.action_log) > self.max_action_log:
            act_overflow = len(self.action_log) - self.max_action_log
            del self.action_log[:act_overflow]
            for snap in self.snapshots:
                snap[3]["n_actions"] = max(0, int(snap[3]["n_actions"]) - act_overflow)
        if len(self.scheduler.queue) > self.max_action_log:
            del self.scheduler.queue[: len(self.scheduler.queue) - self.max_action_log]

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
    ) -> dict[str, Any]:
        # §41.12 Step 1: Analytical Flow `op_flow`
        m = cast(Any, self.model)
        dt = max(0.0, float(t_observed) - float(self.state.t_env))
        t_start = float(self.state.t_env)
        if dt > 0.0:
            self.state = m.op_flow(self.state, dt)
        self.reward_ledger.expire_timed_out(self.state.t_env)

        # §41.12 Step 2: Transactional Evidence Edit `op_evidence_edit`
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

        # §41.12 Step 3: Synchronous Event Jump `op_event_jump`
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

        # §41.12 Step 4: Isolated Working Microsteps `op_work_step` + Derived Conclusion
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

        # §41.12 Step 5: Goal-aware legal mask + OptionStep + TypedActionProposal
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

        # §41.12 Step 6 & 7: SMDP Interval + Replay & Policy Chain Ledger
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
    ) -> dict[str, Any]:
        """Execute §41.12 loop with #5 preemption, #6 late replay/reverify, #8 typed actions, #10/#15/#18/#19."""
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
        }

        if sched_ev.status == "late_within_tolerance":
            if not self.snapshots or self.snapshots[0][1] > sched_ev.t_observed:
                # Snapshot strictly before t_observed was evicted -> downgrade cleanly to reverify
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
            # Deterministic rollback & sorted replay from snapshot strictly <= sched_ev.t_observed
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
                self.state, _ = cast(Any, self.model).op_evidence_edit(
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
        """#5: Incremental chunk encoding & high-priority control preemption."""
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
            b_ids = torch.tensor(
                list(seg.raw_bytes),
                device=self.model.device,
                dtype=torch.long,
            )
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
            )
            res["patches_stepped"] = n_patches
            outputs.append(res)
        return {
            "preempted": self.input_stream.has_priority_control(),
            "segments_processed": len(outputs),
            "outputs": outputs,
        }

    def revoke_or_delete_evidence(
        self,
        *,
        action: Literal["revoke", "delete"],
        record_id: str = "",
        source_kind: str | None = None,
        access_scope: str | None = None,
    ) -> dict[str, Any]:
        """#4/#9/#12: Revoke/delete evidence, scrub snapshots/replay log & record barriers."""
        m = cast(Any, self.model)
        self.state, raw_info = m.op_evidence_edit(
            self.state,
            action=action,
            record_id=record_id,
            source_kind=source_kind,
            access_scope=access_scope,
        )
        invalidated_conclusions = (
            self.conclusions.invalidate_by_dependency(record_id, hard_delete=(action == "delete"))
            if record_id
            else []
        )
        self.revocation_barriers.append(
            {
                "action": action,
                "record_id": str(record_id),
                "source_kind": source_kind,
                "access_scope": access_scope,
            }
        )
        if action == "delete":
            scrubbed_snaps: list[tuple[int, float, SubjectGraphState, dict[str, Any]]] = []
            for s_seq, s_t, s_state, s_meta in self.snapshots:
                clean_st, _ = m.op_evidence_edit(
                    s_state,
                    action="delete",
                    record_id=record_id,
                    source_kind=source_kind,
                    access_scope=access_scope,
                )
                scrubbed_snaps.append((s_seq, s_t, clean_st, s_meta))
            self.snapshots = scrubbed_snaps
            for r in self.replay_log:
                kw = r["kwargs"]
                match_id = bool(record_id) and r["event_id"] == record_id
                match_kind = bool(source_kind) and kw.get("source_kind") == source_kind
                match_scope = (
                    bool(access_scope)
                    and not record_id
                    and not source_kind
                    and kw.get("access_scope") == access_scope
                )
                if match_id or match_kind or match_scope:
                    kw["evidence_action"] = None
                    kw["evidence_raw_vec"] = None
        info: dict[str, Any] = cast(dict[str, Any], raw_info)
        info["invalidated_conclusions"] = invalidated_conclusions
        return info

    def settle_receipt(
        self,
        *,
        receipt_id: str,
        t_occurred: float,
        reward: float,
        goal_id: str | None = None,
        source_id: str | None = None,
        verified_correct: bool | None = None,
    ) -> dict[str, Any]:
        """#3/#10/#18: Attribute delayed receipt once, claim incremental delta, confirm env goal."""
        interval_id = self.reward_ledger.attribute_receipt(receipt_id, t_occurred, reward)
        delta_reward = (
            self.reward_ledger.claim_incremental_reward_delta(interval_id)
            if interval_id is not None
            else 0.0
        )
        env_confirmed = False
        if (
            goal_id is not None
            and goal_id in self.goal_tree.goals
            and verified_correct is not False
        ):
            self.goal_tree.confirm_env_done(goal_id, receipt_id)
            env_confirmed = True
        new_cred = (
            self.update_source_credibility(source_id, verified_correct=verified_correct)
            if source_id is not None and verified_correct is not None
            else None
        )
        return {
            "attributed_interval_id": interval_id,
            "incremental_reward_delta": delta_reward,
            "env_confirmed": env_confirmed,
            "updated_credibility": new_cred,
        }

    def update_policy_on_trajectories(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        next_value: float = 0.0,
        off_policy_clip: float = 1.5,
        allow_off_policy_is: bool = True,
        beta_time: float = 0.05,
        beta_compute: float = 0.01,
    ) -> dict[str, Any]:
        """#16/#17/#19: Update `V/Q/risk/pi/beta` rejecting or IS-reweighting stale chain samples."""
        if not self.trajectory_buffer:
            return {"updated": 0, "rejected_off_policy": 0, "used_is": 0}
        cur_chain = self.current_policy_chain()
        returns = self.reward_ledger.compute_discounted_returns(
            beta_time=beta_time, beta_compute=beta_compute, next_value=next_value
        )
        iv_to_ret = {
            rec.interval_id: returns[idx] for idx, rec in enumerate(self.reward_ledger.intervals)
        }
        dev, dt_type = self.model.device, self.model.lambdas.dtype
        losses: list[torch.Tensor] = []
        rejected = 0
        used_is = 0
        updated = 0
        m = cast(Any, self.model)
        for item in self.trajectory_buffer:
            is_on_policy = cur_chain.is_on_policy_compatible(item["chain_id"])
            if not is_on_policy and not allow_off_policy_is:
                rejected += 1
                continue
            cur_out = m.op_option_step(
                item["state_snapshot"],
                drives=item["drives"],
                legal_mask=item["legal_mask"],
                costs=item["costs"],
                deadlines=item["deadlines"],
                uncertainty=float(item.get("uncertainty", 0.0)),
                memory_pressure=float(item.get("memory_pressure", 0.0)),
                goal=item["goal_vec"],
                allowed_scopes=item["allowed_scopes"],
                forced_option_idx=item["chosen_idx"],
                forced_arg_discrete_idx=item.get("arg_disc_idx"),
                forced_arg_cont_sample=item.get("arg_cont_raw_sample"),
            )
            if is_on_policy:
                imp_w: torch.Tensor | float = 1.0
            else:
                old_lp = torch.tensor(item["joint_log_prob_old"], device=dev, dtype=dt_type)
                imp_w = torch.exp((cur_out["joint_log_prob"] - old_lp).clamp(-4.0, 4.0)).clamp(
                    max=off_policy_clip
                )
                used_is += 1
            ret_val = iv_to_ret.get(item["interval_id"], float(next_value))
            iv_rec = self.reward_ledger.get_interval(item["interval_id"])
            failed_flag = (
                1.0 if (iv_rec is not None and iv_rec.status == "unresolved_timeout") else 0.0
            )
            self.reward_ledger.mark_bootstrapped(item["interval_id"])
            td_tgt = torch.tensor(float(ret_val), device=dev, dtype=dt_type)
            term_act = float(item.get("term_action", 1.0))
            prev_opt = item.get("prev_option_idx")
            term_opt_idx = int(prev_opt) if prev_opt is not None else int(item["chosen_idx"])
            cont_ret = cur_out["q"][term_opt_idx].detach()
            step_losses = compute_v5_option_losses(
                opt_out=cur_out,
                chosen_idx=int(item["chosen_idx"]),
                td_target_detached=td_tgt,
                failed_within_horizon=failed_flag,
                term_action=term_act,
                cont_return_detached=cont_ret,
                importance_weight=imp_w,
                term_option_idx=term_opt_idx,
            )
            losses.append(step_losses["loss"])
            updated += 1
        if not losses:
            return {"updated": 0, "rejected_off_policy": rejected, "used_is": used_is}
        total_loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        self.trajectory_buffer.clear()
        self.state, enc_mig = m.migrate_enc_rev_(self.state, bump_if_changed=True)
        self.current_policy_chain()
        return {
            "updated": updated,
            "rejected_off_policy": rejected,
            "used_is": used_is,
            "loss": float(total_loss.item()),
            "enc_rev_bumped": bool(enc_mig["bumped"]),
            "enc_rev": int(enc_mig["enc_rev"]),
        }

    def run_shadow_rebuild_or_migration(
        self, items: list[Any], step_fn: Callable[[Any], None]
    ) -> dict[str, Any]:
        """#22: Bound shadow rebuild / migration inside `SafeSegmentBudget`."""
        expected_seq = int(self.state.event_seq)
        return self.safe_segment_budget.run_chunked_shadow_op(
            items,
            step_fn,
            expected_event_seq=expected_seq,
            get_current_event_seq=lambda: int(self.state.event_seq),
            is_cancelled=lambda: bool(self.cancelled),
        )
