"""Verbatim traceable experience ledger & conflict-aware recall for Taiji V8.

Implements the strict direct-experience admission boundary:
- Admitted direct sources: explicit user facts/corrections/interactions,
  local tool receipts, and verified environment observations.
- Forbidden unverified sources: model generations, self summaries, history
  replays, and imagination (unless explicitly backed by external verification
  plus a non-empty `verifier_receipt_id`).

Supports superseding (`fact_update`/`supersede`), conflict partitioning into
mutually compatible support sets (§41.6), transitive revocation, and full
content deletion scrubbing (§41.16 #12).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

__all__ = [
    "ALLOWED_DIRECT_EXPERIENCE_SOURCES",
    "FORBIDDEN_UNVERIFIED_SOURCES",
    "ExperienceLedger",
    "ExperienceRecord",
    "KnowledgeRecallResult",
]

ALLOWED_DIRECT_EXPERIENCE_SOURCES: frozenset[str] = frozenset(
    {
        "user_fact",
        "user_correction",
        "user_interaction",
        "tool_receipt",
        "env_observation",
    }
)

FORBIDDEN_UNVERIFIED_SOURCES: frozenset[str] = frozenset(
    {
        "model_generation",
        "self_summary",
        "history_replay",
        "imagination",
    }
)

ExperienceStatus = Literal["active", "superseded", "revoked", "deleted", "consolidated"]


def _normalize_text(text: str) -> str:
    return "".join(str(text or "").strip().lower().split())


def _char_ngrams(text: str, n: int = 2) -> set[str]:
    norm = _normalize_text(text)
    if not norm:
        return set()
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ExperienceRecord:
    """One verbatim, provenance-tagged experience entry for Taiji V8."""

    record_id: str
    revision: int
    source_kind: str
    source_id: str
    origin_source_id: str
    access_scope: str
    raw_text: str
    raw_bytes: bytes
    query_text: str = ""
    answer_text: str = ""
    topic_key: str = ""
    t_observed: float = 0.0
    created_seq: int = 0
    dependencies: tuple[str, ...] = ()
    supersedes_record_id: str = ""
    superseded_by: str = ""
    credibility: float = 0.5
    epistemic_uncertainty: float = 0.0
    reward: float | None = None
    verified: bool = False
    verifier_receipt_id: str = ""
    status: ExperienceStatus = "active"
    consolidated_at_step: int | None = None
    content_sha256: str = ""

    def __post_init__(self) -> None:
        if self.status != "deleted" and not self.content_sha256:
            self.content_sha256 = _sha256_bytes(self.raw_bytes)

    def training_text(self) -> str:
        """Canonical byte string used for slow-weight evaluation and consolidation."""
        if self.query_text and self.answer_text:
            return f"{self.query_text}{self.answer_text}"
        return self.raw_text

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "revision": int(self.revision),
            "source_kind": self.source_kind,
            "source_id": self.source_id,
            "origin_source_id": self.origin_source_id,
            "access_scope": self.access_scope,
            "raw_text": self.raw_text,
            "raw_bytes": bytes(self.raw_bytes),
            "query_text": self.query_text,
            "answer_text": self.answer_text,
            "topic_key": self.topic_key,
            "t_observed": float(self.t_observed),
            "created_seq": int(self.created_seq),
            "dependencies": list(self.dependencies),
            "supersedes_record_id": self.supersedes_record_id,
            "superseded_by": self.superseded_by,
            "credibility": float(self.credibility),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "reward": None if self.reward is None else float(self.reward),
            "verified": bool(self.verified),
            "verifier_receipt_id": self.verifier_receipt_id,
            "status": self.status,
            "consolidated_at_step": (
                None if self.consolidated_at_step is None else int(self.consolidated_at_step)
            ),
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperienceRecord:
        raw_b = data.get("raw_bytes", b"")
        if isinstance(raw_b, (bytes, bytearray, memoryview)):
            parsed_bytes = bytes(raw_b)
        else:
            parsed_bytes = str(raw_b).encode("utf-8")
        raw_status = str(data.get("status", "active"))
        status: ExperienceStatus
        if raw_status == "superseded":
            status = "superseded"
        elif raw_status == "revoked":
            status = "revoked"
        elif raw_status == "deleted":
            status = "deleted"
        elif raw_status == "consolidated":
            status = "consolidated"
        else:
            status = "active"
        raw_reward = data.get("reward")
        raw_step = data.get("consolidated_at_step")
        return cls(
            record_id=str(data["record_id"]),
            revision=int(data.get("revision", 1)),
            source_kind=str(data["source_kind"]),
            source_id=str(data.get("source_id", "")),
            origin_source_id=str(data.get("origin_source_id", "")),
            access_scope=str(data.get("access_scope", "public")),
            raw_text=str(data.get("raw_text", "")),
            raw_bytes=parsed_bytes,
            query_text=str(data.get("query_text", "")),
            answer_text=str(data.get("answer_text", "")),
            topic_key=str(data.get("topic_key", "")),
            t_observed=float(data.get("t_observed", 0.0)),
            created_seq=int(data.get("created_seq", 0)),
            dependencies=tuple(str(x) for x in data.get("dependencies", ())),
            supersedes_record_id=str(data.get("supersedes_record_id", "")),
            superseded_by=str(data.get("superseded_by", "")),
            credibility=float(data.get("credibility", 0.5)),
            epistemic_uncertainty=float(data.get("epistemic_uncertainty", 0.0)),
            reward=None if raw_reward is None else float(raw_reward),
            verified=bool(data.get("verified", False)),
            verifier_receipt_id=str(data.get("verifier_receipt_id", "")),
            status=status,
            consolidated_at_step=None if raw_step is None else int(raw_step),
            content_sha256=str(data.get("content_sha256", "")),
        )


@dataclass
class KnowledgeRecallResult:
    """Result of querying both fast `M_E` and the verbatim `ExperienceLedger`."""

    query_text: str
    evidence_vec_cog: torch.Tensor
    matched_records: list[ExperienceRecord] = field(default_factory=list)
    has_conflict: bool = False
    support_sets: list[dict[str, Any]] = field(default_factory=list)
    abstain_or_verify_recommended: bool = False


class ExperienceLedger:
    """Verbatim, provenance-enforced experience store for Taiji V8."""

    def __init__(self) -> None:
        self.records: dict[str, ExperienceRecord] = {}
        self.seen_keys: set[tuple[str, int]] = set()
        self.revoked_ids: set[str] = set()
        self.deleted_ids: set[str] = set()
        self.rejected_count: int = 0
        self.rejection_counts: dict[str, int] = {}
        self._seq: int = 0

    def _note_rejection(self, reason: str) -> None:
        self.rejected_count += 1
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1

    def admit(
        self,
        *,
        record_id: str,
        source_kind: str,
        raw_text: str,
        revision: int = 1,
        source_id: str = "user",
        origin_source_id: str = "",
        access_scope: str = "public",
        query_text: str = "",
        answer_text: str = "",
        topic_key: str = "",
        t_observed: float | None = None,
        dependencies: Sequence[str] = (),
        supersedes_record_id: str = "",
        credibility: float = 0.8,
        epistemic_uncertainty: float = 0.0,
        reward: float | None = None,
        verified: bool = True,
        externally_verified: bool | None = None,
        verifier_receipt_id: str = "",
    ) -> tuple[ExperienceRecord | None, dict[str, Any]]:
        """Validate source policy and admit one verbatim experience record."""
        rec_id = str(record_id).strip()
        src_kind = str(source_kind).strip()
        if not rec_id:
            self._note_rejection("empty_record_id")
            return None, {"admitted": False, "reason": "empty_record_id"}

        receipt = str(verifier_receipt_id).strip()
        is_ext_verified = bool(verified if externally_verified is None else externally_verified)

        # Strict boundary: forbid unverified self-generated text
        if src_kind in FORBIDDEN_UNVERIFIED_SOURCES and not (is_ext_verified and receipt):
            self._note_rejection("unverified_self_generated_forbidden")
            return None, {
                "admitted": False,
                "reason": "unverified_self_generated_forbidden",
                "record_id": rec_id,
                "source_kind": src_kind,
            }
        if src_kind not in ALLOWED_DIRECT_EXPERIENCE_SOURCES and not (is_ext_verified and receipt):
            self._note_rejection("disallowed_source_kind")
            return None, {
                "admitted": False,
                "reason": "disallowed_source_kind",
                "record_id": rec_id,
                "source_kind": src_kind,
            }

        eff_supersede = str(supersedes_record_id).strip()
        if (rec_id in self.revoked_ids or rec_id in self.deleted_ids) and not (
            eff_supersede and eff_supersede != rec_id
        ):
            self._note_rejection("previously_revoked_or_deleted")
            return None, {
                "admitted": False,
                "reason": "previously_revoked_or_deleted",
                "record_id": rec_id,
            }

        key = (rec_id, int(revision))
        if key in self.seen_keys:
            existing = self.records.get(rec_id)
            return existing, {
                "admitted": False,
                "deduplicated": True,
                "reason": "duplicate_record_revision",
                "record_id": rec_id,
                "revision": int(revision),
            }

        body = str(raw_text)
        raw_bytes = body.encode("utf-8")
        digest = _sha256_bytes(raw_bytes)
        origin = str(origin_source_id).strip() or rec_id

        # Same-origin / identical-content repost suppression (§41.16 #11)
        is_repost = any(
            r.status in ("active", "consolidated")
            and r.record_id != rec_id
            and r.record_id != eff_supersede
            and (r.origin_source_id == origin or r.content_sha256 == digest)
            and r.content_sha256 == digest
            for r in self.records.values()
        )
        eff_cred = 0.0 if is_repost else max(0.0, min(1.0, float(credibility)))

        superseded_ids: list[str] = []
        if eff_supersede:
            for prev in self.records.values():
                if prev.record_id == eff_supersede and prev.status in ("active", "consolidated"):
                    prev.status = "superseded"
                    prev.superseded_by = rec_id
                    superseded_ids.append(prev.record_id)

        self._seq += 1
        rec = ExperienceRecord(
            record_id=rec_id,
            revision=int(revision),
            source_kind=src_kind,
            source_id=str(source_id).strip() or "user",
            origin_source_id=origin,
            access_scope=str(access_scope).strip() or "public",
            raw_text=body,
            raw_bytes=raw_bytes,
            query_text=str(query_text),
            answer_text=str(answer_text),
            topic_key=str(topic_key).strip(),
            t_observed=time.time() if t_observed is None else float(t_observed),
            created_seq=self._seq,
            dependencies=tuple(str(d) for d in dependencies),
            supersedes_record_id=eff_supersede,
            superseded_by="",
            credibility=eff_cred,
            epistemic_uncertainty=max(0.0, float(epistemic_uncertainty)),
            reward=None if reward is None else float(reward),
            verified=is_ext_verified,
            verifier_receipt_id=receipt,
            status="active",
            consolidated_at_step=None,
            content_sha256=digest,
        )
        self.records[rec_id] = rec
        self.seen_keys.add(key)
        return rec, {
            "admitted": True,
            "deduplicated": False,
            "repost_suppressed": is_repost,
            "superseded_ids": superseded_ids,
            "record_id": rec_id,
            "revision": int(revision),
            "effective_credibility": eff_cred,
        }

    def _collect_cascade_targets(
        self,
        *,
        record_id: str = "",
        source_kind: str | None = None,
        access_scope: str | None = None,
    ) -> set[str]:
        seed: set[str] = {record_id} if record_id else set()
        has_id_or_kind = bool(record_id) or bool(source_kind)
        for rec in self.records.values():
            match_id = bool(record_id) and (
                rec.record_id == record_id or record_id in rec.dependencies
            )
            match_kind = bool(source_kind) and rec.source_kind == source_kind
            match_scope = bool(access_scope) and rec.access_scope == access_scope
            if has_id_or_kind:
                matched = (match_id or match_kind) and (match_scope if access_scope else True)
            else:
                matched = match_scope
            if matched:
                seed.add(rec.record_id)

        targets = set(seed)
        changed = True
        while changed:
            changed = False
            for rec in self.records.values():
                if rec.record_id not in targets and any(d in targets for d in rec.dependencies):
                    targets.add(rec.record_id)
                    changed = True
        return targets

    def revoke(
        self,
        record_id: str = "",
        *,
        source_kind: str | None = None,
        access_scope: str | None = None,
    ) -> dict[str, Any]:
        """Transitively revoke matching records and their dependents."""
        targets = self._collect_cascade_targets(
            record_id=record_id, source_kind=source_kind, access_scope=access_scope
        )
        revoked: list[str] = []
        for tid in sorted(targets):
            self.revoked_ids.add(tid)
            rec = self.records.get(tid)
            if rec is not None and rec.status not in ("revoked", "deleted"):
                rec.status = "revoked"
                revoked.append(tid)
        return {"op": "revoke", "revoked_ids": sorted(targets), "updated_records": revoked}

    def delete(
        self,
        record_id: str = "",
        *,
        source_kind: str | None = None,
        access_scope: str | None = None,
    ) -> dict[str, Any]:
        """Transitively delete matching records and scrub all verbatim payloads."""
        targets = self._collect_cascade_targets(
            record_id=record_id, source_kind=source_kind, access_scope=access_scope
        )
        deleted: list[str] = []
        for tid in sorted(targets):
            self.deleted_ids.add(tid)
            self.revoked_ids.add(tid)
            rec = self.records.get(tid)
            if rec is not None:
                self.seen_keys.discard((rec.record_id, rec.revision))
                rec.raw_text = ""
                rec.raw_bytes = b""
                rec.query_text = ""
                rec.answer_text = ""
                rec.topic_key = ""
                rec.content_sha256 = ""
                rec.status = "deleted"
                deleted.append(tid)
        return {"op": "delete", "deleted_ids": sorted(targets), "scrubbed_records": deleted}

    def retrieve_candidates(
        self,
        query_text: str,
        *,
        allowed_scopes: set[str] | None = None,
        max_candidates: int = 32,
        include_consolidated: bool = True,
    ) -> list[ExperienceRecord]:
        """Retrieve relevant valid verbatim records ranked by overlap, topic, credibility, recency."""
        valid_statuses = {"active", "consolidated"} if include_consolidated else {"active"}
        q_norm = _normalize_text(query_text)
        q_grams = _char_ngrams(query_text, n=2)
        scored: list[tuple[float, int, ExperienceRecord]] = []
        for rec in self.records.values():
            if rec.status not in valid_statuses:
                continue
            if rec.record_id in self.revoked_ids or rec.record_id in self.deleted_ids:
                continue
            if allowed_scopes is not None and rec.access_scope not in allowed_scopes:
                continue
            topic_norm = _normalize_text(rec.topic_key)
            topic_match = bool(
                topic_norm and q_norm and (topic_norm in q_norm or q_norm in topic_norm)
            )
            haystack = f"{rec.query_text} {rec.raw_text}"
            h_norm = _normalize_text(haystack)
            h_grams = _char_ngrams(haystack, n=2)
            if q_norm:
                overlap = (
                    len(q_grams & h_grams) / max(1, len(q_grams))
                    if q_grams
                    else (1.0 if q_norm in h_norm else 0.0)
                )
                substr_bonus = 0.35 if (q_norm in h_norm or (h_norm and h_norm in q_norm)) else 0.0
                if overlap <= 0.0 and substr_bonus <= 0.0 and not topic_match:
                    continue
                score = (
                    0.6 * overlap
                    + substr_bonus
                    + (0.5 if topic_match else 0.0)
                    + 0.2 * rec.credibility
                    + 0.05 * math.log1p(max(0, rec.created_seq))
                )
            else:
                score = 0.7 * rec.credibility + 0.3 * math.log1p(max(0, rec.created_seq))
            scored.append((score, rec.created_seq, rec))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[: max(1, int(max_candidates))]]

    def partition_conflict_support_sets(
        self,
        candidates: Sequence[ExperienceRecord],
        *,
        max_support_sets: int = 4,
    ) -> tuple[bool, list[set[str]]]:
        """Group incompatible records into distinct conflict-free support sets (§41.6)."""
        valid = [
            r
            for r in candidates
            if r.status in ("active", "consolidated")
            and r.record_id not in self.revoked_ids
            and r.record_id not in self.deleted_ids
        ]
        if len(valid) <= 1:
            return False, ([{valid[0].record_id}] if valid else [])

        def _group_key(r: ExperienceRecord) -> str:
            if r.topic_key:
                return f"topic:{_normalize_text(r.topic_key)}"
            if r.query_text:
                return f"query:{_normalize_text(r.query_text)}"
            return ""

        def _claim_value(r: ExperienceRecord) -> str:
            return _normalize_text(r.answer_text if r.answer_text else r.raw_text)

        def _are_supersede_related(a: ExperienceRecord, b: ExperienceRecord) -> bool:
            return (
                a.supersedes_record_id == b.record_id
                or b.supersedes_record_id == a.record_id
                or a.superseded_by == b.record_id
                or b.superseded_by == a.record_id
            )

        incompatible: dict[str, set[str]] = {r.record_id: set() for r in valid}
        by_key: dict[str, list[ExperienceRecord]] = {}
        for r in valid:
            gk = _group_key(r)
            if gk:
                by_key.setdefault(gk, []).append(r)

        has_conflict = False
        for recs in by_key.values():
            if len(recs) < 2:
                continue
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    a, b = recs[i], recs[j]
                    if _are_supersede_related(a, b):
                        continue
                    if _claim_value(a) != _claim_value(b):
                        incompatible[a.record_id].add(b.record_id)
                        incompatible[b.record_id].add(a.record_id)
                        has_conflict = True

        if not has_conflict:
            return False, [{r.record_id for r in valid}]

        # Greedy graph coloring so mutually incompatible records never share a support set.
        ordered = sorted(valid, key=lambda r: (r.credibility, r.created_seq), reverse=True)
        sets: list[set[str]] = []
        for rec in ordered:
            placed = False
            for s in sets:
                if not (s & incompatible[rec.record_id]):
                    s.add(rec.record_id)
                    placed = True
                    break
            if not placed and len(sets) < max(1, int(max_support_sets)):
                sets.append({rec.record_id})
                # Beyond max_support_sets we deliberately drop excess conflicting candidates
                # rather than mixing incompatible facts into the same support set.
        return True, sets

    def select_consolidation_batch(
        self,
        *,
        max_new: int = 16,
        max_old_anchors: int = 8,
    ) -> dict[str, Any]:
        """Select verified, non-revoked direct experiences + retained consolidated anchors."""
        eligible_new: list[ExperienceRecord] = []
        old_anchors: list[ExperienceRecord] = []
        excluded_audit = {
            "unverified_or_self_gen": 0,
            "revoked": 0,
            "deleted": 0,
            "superseded": 0,
            "repost_zero_cred": 0,
            "unresolved_conflict": 0,
        }
        for rec in self.records.values():
            if rec.status == "deleted" or rec.record_id in self.deleted_ids:
                excluded_audit["deleted"] += 1
                continue
            if rec.status == "revoked" or rec.record_id in self.revoked_ids:
                excluded_audit["revoked"] += 1
                continue
            if rec.status == "superseded":
                excluded_audit["superseded"] += 1
                continue
            if (
                not rec.verified
                or rec.source_kind in FORBIDDEN_UNVERIFIED_SOURCES
                or rec.source_kind not in ALLOWED_DIRECT_EXPERIENCE_SOURCES
            ):
                excluded_audit["unverified_or_self_gen"] += 1
                continue
            if rec.credibility <= 0.0:
                excluded_audit["repost_zero_cred"] += 1
                continue
            if rec.status == "active":
                eligible_new.append(rec)
            elif rec.status == "consolidated":
                old_anchors.append(rec)

        # Exclude unresolved conflicting records from slow-weight consolidation;
        # they stay active in the ledger and fast M_E for conflict-preserving recall.
        def _conflict_group_key(r: ExperienceRecord) -> str:
            if r.topic_key:
                return f"topic:{_normalize_text(r.topic_key)}"
            if r.query_text:
                return f"query:{_normalize_text(r.query_text)}"
            return ""

        def _conflict_claim_value(r: ExperienceRecord) -> str:
            return _normalize_text(r.answer_text if r.answer_text else r.raw_text)

        def _conflict_supersede_related(a: ExperienceRecord, b: ExperienceRecord) -> bool:
            return (
                a.supersedes_record_id == b.record_id
                or b.supersedes_record_id == a.record_id
                or a.superseded_by == b.record_id
                or b.superseded_by == a.record_id
            )

        by_key: dict[str, list[ExperienceRecord]] = {}
        for rec in eligible_new:
            gk = _conflict_group_key(rec)
            if gk:
                by_key.setdefault(gk, []).append(rec)
        conflicting_ids: set[str] = set()
        for group_recs in by_key.values():
            if len(group_recs) < 2:
                continue
            for i in range(len(group_recs)):
                for j in range(i + 1, len(group_recs)):
                    a, b = group_recs[i], group_recs[j]
                    if _conflict_supersede_related(a, b):
                        continue
                    if _conflict_claim_value(a) != _conflict_claim_value(b):
                        conflicting_ids.add(a.record_id)
                        conflicting_ids.add(b.record_id)
        if conflicting_ids:
            excluded_audit["unresolved_conflict"] = len(conflicting_ids)
            eligible_new = [r for r in eligible_new if r.record_id not in conflicting_ids]

        eligible_new.sort(
            key=lambda r: (
                1 if r.source_kind == "user_correction" else 0,
                r.epistemic_uncertainty,
                abs(r.reward) if r.reward is not None else 0.0,
                r.credibility,
                r.created_seq,
            ),
            reverse=True,
        )
        old_anchors.sort(key=lambda r: (r.credibility, r.created_seq), reverse=True)
        return {
            "new_records": eligible_new[: max(0, int(max_new))],
            "old_anchor_records": old_anchors[: max(0, int(max_old_anchors))],
            "excluded_audit": excluded_audit,
        }

    def find_active_by_topic(self, topic_key: str) -> list[ExperienceRecord]:
        """Return valid active/consolidated records sharing normalized `topic_key`."""
        norm_t = _normalize_text(topic_key)
        if not norm_t:
            return []
        out = [
            r
            for r in self.records.values()
            if r.status in ("active", "consolidated")
            and r.record_id not in self.revoked_ids
            and r.record_id not in self.deleted_ids
            and _normalize_text(r.topic_key) == norm_t
        ]
        out.sort(key=lambda r: r.created_seq, reverse=True)
        return out

    def resolve_conflict(
        self,
        *,
        topic_key: str,
        winning_record_id: str,
        verifier_receipt_id: str,
        losing_action: Literal["revoke", "supersede", "reweight"] = "supersede",
        losing_credibility_scale: float = 0.2,
    ) -> dict[str, Any]:
        """Resolve an active conflict on `topic_key` using verified external adjudication."""
        win_id = str(winning_record_id).strip()
        receipt = str(verifier_receipt_id).strip()
        if not receipt:
            return {"resolved": False, "reason": "missing_verifier_receipt_id"}
        winner = self.records.get(win_id)
        if (
            winner is None
            or winner.status not in ("active", "consolidated")
            or win_id in self.revoked_ids
            or win_id in self.deleted_ids
        ):
            return {
                "resolved": False,
                "reason": "winning_record_unavailable",
                "winning_record_id": win_id,
            }

        norm_topic = _normalize_text(topic_key or winner.topic_key)
        win_query = _normalize_text(winner.query_text)
        win_claim = _normalize_text(winner.answer_text if winner.answer_text else winner.raw_text)

        winner.verified = True
        winner.verifier_receipt_id = receipt
        winner.credibility = min(1.0, max(winner.credibility, 0.85))

        losers: list[tuple[str, str]] = []
        for rec in list(self.records.values()):
            if rec.record_id == win_id:
                continue
            if rec.status not in ("active", "consolidated"):
                continue
            if rec.record_id in self.revoked_ids or rec.record_id in self.deleted_ids:
                continue
            same_group = (bool(norm_topic) and _normalize_text(rec.topic_key) == norm_topic) or (
                bool(win_query) and _normalize_text(rec.query_text) == win_query
            )
            if not same_group:
                continue
            rec_claim = _normalize_text(rec.answer_text if rec.answer_text else rec.raw_text)
            if rec_claim == win_claim:
                continue
            losers.append((rec.record_id, rec.source_id))
            if losing_action == "revoke":
                self.revoke(rec.record_id)
            elif losing_action == "reweight":
                rec.credibility = max(0.0, rec.credibility * float(losing_credibility_scale))
                rec.superseded_by = win_id
                rec.status = "superseded"
            else:
                rec.status = "superseded"
                rec.superseded_by = win_id

        return {
            "resolved": True,
            "topic_key": topic_key or winner.topic_key,
            "winning_record_id": win_id,
            "winning_source_id": winner.source_id,
            "losing_action": losing_action,
            "losing_records": losers,
            "verifier_receipt_id": receipt,
        }

    def mark_consolidated(self, record_ids: Sequence[str], *, step: int) -> int:
        count = 0
        for rid in record_ids:
            rec = self.records.get(str(rid))
            if (
                rec is not None
                and rec.status == "active"
                and rec.record_id not in self.revoked_ids
                and rec.record_id not in self.deleted_ids
            ):
                rec.status = "consolidated"
                rec.consolidated_at_step = int(step)
                count += 1
        return count

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": {rid: rec.to_dict() for rid, rec in self.records.items()},
            "seen_keys": [[rid, int(rev)] for rid, rev in sorted(self.seen_keys)],
            "revoked_ids": sorted(self.revoked_ids),
            "deleted_ids": sorted(self.deleted_ids),
            "rejected_count": int(self.rejected_count),
            "rejection_counts": dict(self.rejection_counts),
            "seq": int(self._seq),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperienceLedger:
        ledger = cls()
        raw_recs = data.get("records", {})
        if isinstance(raw_recs, dict):
            for rid, rec_d in raw_recs.items():
                ledger.records[str(rid)] = ExperienceRecord.from_dict(rec_d)
        for item in data.get("seen_keys", []):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                ledger.seen_keys.add((str(item[0]), int(item[1])))
        ledger.revoked_ids = {str(x) for x in data.get("revoked_ids", [])}
        ledger.deleted_ids = {str(x) for x in data.get("deleted_ids", [])}
        ledger.rejected_count = int(data.get("rejected_count", 0))
        raw_rej = data.get("rejection_counts", {})
        if isinstance(raw_rej, dict):
            ledger.rejection_counts = {str(k): int(v) for k, v in raw_rej.items()}
        ledger._seq = int(data.get("seq", len(ledger.records)))
        return ledger
