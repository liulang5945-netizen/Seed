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
from typing import Any, Literal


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
            rem = bytes(buf)
            buf.clear()
            idx = self._seg_counts.get(stream_id, 0)
            self._seg_counts[stream_id] = idx + 1
            self._finalized.add(stream_id)
            emitted.append(StreamSegment(stream_id, idx, rem, is_final=True))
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


class IntervalRewardLedger:
    """#18: Maps every receipt to its unique owning `[t_start, t_end)` interval (no double counting)."""

    def __init__(self, *, receipt_timeout_s: float = 30.0) -> None:
        self.receipt_timeout_s = float(receipt_timeout_s)
        self.intervals: list[OptionIntervalRecord] = []
        self._seen_receipts: set[str] = set()

    def register_interval(
        self, interval_id: str, t_start: float, t_end: float, compute_cost: float
    ) -> OptionIntervalRecord:
        rec = OptionIntervalRecord(interval_id, float(t_start), float(t_end), float(compute_cost))
        self.intervals.append(rec)
        return rec

    def attribute_receipt(self, receipt_id: str, t_occurred: float, reward: float) -> str | None:
        """Assign receipt strictly once to its owning interval; never duplicates across intervals."""
        if receipt_id in self._seen_receipts:
            return None
        for rec in self.intervals:
            if rec.t_start <= t_occurred < rec.t_end or (
                rec.t_start == rec.t_end and abs(t_occurred - rec.t_start) < 1e-9
            ):
                self._seen_receipts.add(receipt_id)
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
        self, *, beta_time: float = 0.05, beta_compute: float = 0.01
    ) -> list[float]:
        """Propagate credit backwards strictly through the SMDP return chain (no double-counting)."""
        n = len(self.intervals)
        returns = [0.0] * n
        running = 0.0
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
