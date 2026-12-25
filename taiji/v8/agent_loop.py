"""Autonomous living controller for Taiji V8 (`V8LivingController`).

Closes the perception -> experience admission -> drive computation ->
`op_option_step` decision -> operator dispatch -> feedback settlement loop
strictly inside `taiji/v8/`, with zero fabricated rewards and strict refusal
of unverified self-generated text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from taiji.event_graph_v5 import V5_OPTION_KINDS
from taiji.v8.consolidation import (
    V8ConsolidationConfig,
    V8ConsolidationReport,
    V8UnlearningReport,
)
from taiji.v8.runtime import V8SubjectSession

__all__ = [
    "AutonomousStepOutcome",
    "V8LivingController",
    "V8LivingControllerConfig",
]

IntentKind = Literal[
    "teach",
    "correction",
    "query",
    "revoke",
    "delete",
    "resolve_conflict",
    "unverified_self",
]


@dataclass(frozen=True)
class V8LivingControllerConfig:
    """Thresholds controlling autonomous consolidation and idle behavior."""

    consolidation_trigger_count: int = 3
    memory_pressure_trigger: float = 0.5
    fatigue_decay_per_s: float = 0.1
    fatigue_per_step: float = 0.05
    max_new_bytes: int = 96
    default_consolidation: V8ConsolidationConfig = field(default_factory=V8ConsolidationConfig)


@dataclass
class AutonomousStepOutcome:
    """Structured result emitted by `ingest_interaction` or `tick_idle`."""

    intent: str
    chosen_option: str
    subaction: str
    drives: list[float]
    admitted: bool = False
    record_id: str = ""
    response_text: str = ""
    abstained_for_verification: bool = False
    has_conflict: bool = False
    cited_record_ids: list[str] = field(default_factory=list)
    verification_prompt: str = ""
    consolidation_report: V8ConsolidationReport | None = None
    unlearning_report: V8UnlearningReport | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _derive_topic_key(text: str) -> str:
    cleaned = re.sub(
        r"^(问：|请问|记住：|记住:|更正：|更正:|不对[，,]|错了[，,])\s*", "", text.strip()
    )
    cleaned = re.sub(r"[？?。！!；;：:\s]+", "", cleaned)
    cleaned = re.sub(r"(是什么|是多少|在哪里|在哪座城市|在哪|是谁|如何|怎么样|呢)$", "", cleaned)
    return cleaned[:24] if cleaned else "general"


class V8LivingController:
    """Drives a `V8SubjectSession` with real state-derived drives and option dispatch."""

    def __init__(
        self,
        session: V8SubjectSession,
        *,
        config: V8LivingControllerConfig | None = None,
    ) -> None:
        self.session = session
        self.config = config if config is not None else V8LivingControllerConfig()
        self.compute_fatigue: float = 0.0
        self.last_epistemic_uncertainty: float = 0.0
        self._turn_seq: int = 0
        self.history: list[dict[str, Any]] = []

    def _next_id(self, prefix: str) -> str:
        self._turn_seq += 1
        return f"{prefix}_{self._turn_seq}"

    def _count_pending_and_conflicts(self) -> tuple[int, int]:
        batch = self.session.experience_ledger.select_consolidation_batch(
            max_new=1024, max_old_anchors=1024
        )
        n_pending = len(batch["new_records"])
        n_conflict = int(batch["excluded_audit"].get("unresolved_conflict", 0))
        return n_pending, n_conflict

    def compute_drives(self) -> torch.Tensor:
        """Return real 5D drive vector derived solely from live session state.

        Components:
        `[novelty_pressure, consolidation_pressure, conflict_uncertainty,
          unlearning_pressure, compute_fatigue]`
        """
        n_pending, n_conflict = self._count_pending_and_conflicts()
        trig = max(1, int(self.config.consolidation_trigger_count))
        n_unlearn = len(self.session.state.param_unlearning_required)
        novelty = min(1.0, max(0.0, self.last_epistemic_uncertainty))
        consol_p = min(1.0, float(n_pending) / float(trig))
        conflict_p = min(1.0, float(n_conflict) / 2.0)
        unlearn_p = 1.0 if n_unlearn > 0 else 0.0
        fatigue = min(1.0, max(0.0, self.compute_fatigue))
        return torch.tensor(
            [novelty, consol_p, conflict_p, unlearn_p, fatigue],
            device=self.session.model.device,
            dtype=self.session.model.lambdas.dtype,
        )

    def parse_interaction(self, text: str, *, source_id: str = "user") -> dict[str, Any]:
        """Deterministically parse natural Chinese/English user text into an intent & slots."""
        del source_id
        raw = str(text or "").strip()
        if not raw:
            return {"intent": "query", "raw_text": ""}

        # Explicit conflict resolution: "确认采用 <record_id>" or "以 <record_id> 为准"
        m_res = re.search(r"(?:确认采用|以)\s*([A-Za-z0-9_\-]+)\s*(?:为准)?", raw)
        if m_res and ("确认采用" in raw or "为准" in raw):
            win_id = m_res.group(1)
            rec = self.session.experience_ledger.records.get(win_id)
            return {
                "intent": "resolve_conflict",
                "raw_text": raw,
                "winning_record_id": win_id,
                "topic_key": rec.topic_key if rec is not None else "",
            }

        # Explicit hard delete
        if any(tok in raw for tok in ("彻底删除", "忘掉", "清除")):
            target = re.sub(r"^.*?(?:彻底删除|忘掉|清除)[：:\s]*", "", raw).strip(" 。！!")
            return {"intent": "delete", "raw_text": raw, "target_hint": target}

        # Explicit revoke
        if any(tok in raw for tok in ("撤回", "撤销", "作废")):
            target = re.sub(r"^.*?(?:撤回|撤销|作废)[：:\s]*", "", raw).strip(" 。！!")
            return {"intent": "revoke", "raw_text": raw, "target_hint": target}

        # Explicit QA pair: "问：...答：..."
        m_qa = re.match(r"^(问：[^\n]+?\n?)\s*(答：.+)$", raw, flags=re.DOTALL)
        if m_qa:
            q_txt = m_qa.group(1).strip() + "\n"
            a_txt = m_qa.group(2).strip() + "\n"
            return {
                "intent": "teach",
                "raw_text": f"{q_txt}{a_txt}",
                "query_text": q_txt,
                "answer_text": a_txt,
                "topic_key": _derive_topic_key(q_txt),
            }

        # Explicit correction: "不对/错了/改成/改为/其实是/更正"
        corr_markers = ("不对", "错了", "改成", "改为", "其实是", "更正")
        if any(mk in raw for mk in corr_markers):
            body = re.sub(r"^(?:不对|错了|更正)[，,：:\s]*", "", raw).strip()
            m_pair = re.match(r"^(.+?)(?:改成|改为|其实是|应该?是)\s*(.+?)[。！!]*$", body)
            if m_pair:
                subj = m_pair.group(1).strip()
                val = m_pair.group(2).strip()
                topic = _derive_topic_key(subj)
                q_txt = f"问：{subj}是什么？\n"
                a_txt = f"答：{val}。\n"
                return {
                    "intent": "correction",
                    "raw_text": f"{q_txt}{a_txt}",
                    "query_text": q_txt,
                    "answer_text": a_txt,
                    "topic_key": topic,
                }
            return {
                "intent": "correction",
                "raw_text": raw,
                "query_text": "",
                "answer_text": "",
                "topic_key": _derive_topic_key(body),
            }

        # Question detection
        is_question = (
            raw.endswith(("？", "?"))
            or any(
                kw in raw
                for kw in (
                    "什么",
                    "多少",
                    "哪里",
                    "哪座",
                    "是谁",
                    "如何",
                    "状态",
                    "what",
                    "who",
                    "where",
                )
            )
            and not raw.startswith(("记住：", "记住:"))
        )
        if is_question:
            return {"intent": "query", "raw_text": raw, "query_text": raw}

        # Declarative teaching: "记住：X是Y" or "X是Y"
        body = re.sub(r"^(?:记住：|记住:|记录：|记录:)\s*", "", raw).strip()
        m_fact = re.match(r"^(.+?)(?:是|为|位于|=)\s*(.+?)[。！!]*$", body)
        if m_fact:
            subj = m_fact.group(1).strip()
            val = m_fact.group(2).strip()
            topic = _derive_topic_key(subj)
            q_txt = f"问：{subj}是什么？\n"
            a_txt = f"答：{val}。\n"
            return {
                "intent": "teach",
                "raw_text": f"{q_txt}{a_txt}",
                "query_text": q_txt,
                "answer_text": a_txt,
                "topic_key": topic,
            }
        return {
            "intent": "teach",
            "raw_text": body,
            "query_text": "",
            "answer_text": "",
            "topic_key": _derive_topic_key(body),
        }

    def _find_matching_record_ids(self, target_hint: str) -> list[str]:
        hint = str(target_hint or "").strip()
        if not hint:
            return []
        if hint in self.session.experience_ledger.records:
            return [hint]
        by_topic = self.session.experience_ledger.find_active_by_topic(_derive_topic_key(hint))
        if by_topic:
            return [r.record_id for r in by_topic]
        cands = self.session.experience_ledger.retrieve_candidates(hint, max_candidates=4)
        return [r.record_id for r in cands]

    def _choose_option(
        self,
        *,
        drives: torch.Tensor,
        goal_text: str,
        allowed_scopes: set[str] | None,
        forced_option: str | None = None,
    ) -> str:
        model = self.session.model
        n_opt = int(model.cfg.n_options)
        dev, dt = model.device, model.lambdas.dtype
        legal_mask = torch.ones(n_opt, device=dev, dtype=torch.bool)
        costs = torch.zeros(n_opt, device=dev, dtype=dt)
        deadlines = torch.ones(n_opt, device=dev, dtype=dt)
        forced_idx = (
            V5_OPTION_KINDS.index(forced_option) if forced_option in V5_OPTION_KINDS else None
        )
        goal_vec = self.session.encode_text(goal_text)
        mem_pressure = min(
            1.0, len(self.session.state.contributions) / max(1, model.cfg.max_contributions)
        )
        with torch.no_grad():
            opt_out = model.op_option_step(
                self.session.state,
                drives=drives,
                legal_mask=legal_mask,
                costs=costs,
                deadlines=deadlines,
                uncertainty=float(drives[2].item()),
                memory_pressure=mem_pressure,
                goal=goal_vec,
                allowed_scopes=allowed_scopes,
                sample_action=False,
                forced_option_idx=forced_idx,
            )
        chosen_idx = int(opt_out["chosen_idx"].item())
        return str(V5_OPTION_KINDS[chosen_idx])

    def ingest_interaction(
        self,
        text: str,
        *,
        source_id: str = "user",
        source_kind: str | None = None,
        access_scope: str = "public",
        allowed_scopes: set[str] | None = None,
        topic_key: str | None = None,
        record_id: str | None = None,
        verifier_receipt_id: str = "",
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
    ) -> AutonomousStepOutcome:
        """Process one natural interaction, enforce boundaries, and dispatch a real operator."""
        del retention_byte_batches, eval_retention_batches
        self.compute_fatigue = min(1.0, self.compute_fatigue + self.config.fatigue_per_step)
        parsed = self.parse_interaction(text, source_id=source_id)
        intent = str(parsed["intent"])
        eff_topic = str(topic_key if topic_key is not None else parsed.get("topic_key", ""))

        # Strict refusal for explicitly unverified self-generated sources
        if source_kind is not None:
            rec_id = record_id or self._next_id("exp")
            res = self.session.record_experience(
                record_id=rec_id,
                source_kind=source_kind,
                raw_text=str(text),
                query_text=str(parsed.get("query_text", "")),
                answer_text=str(parsed.get("answer_text", "")),
                topic_key=eff_topic,
                source_id=source_id,
                access_scope=access_scope,
                allowed_scopes=allowed_scopes,
                verified=bool(verifier_receipt_id),
                verifier_receipt_id=verifier_receipt_id,
            )
            drives = self.compute_drives()
            opt = self._choose_option(
                drives=drives,
                goal_text=text,
                allowed_scopes=allowed_scopes,
                forced_option="wait" if not res.get("admitted") else "read_memory",
            )
            out = AutonomousStepOutcome(
                intent="unverified_self" if not res.get("admitted") else intent,
                chosen_option=opt,
                subaction="reject" if not res.get("admitted") else "admit",
                drives=[float(x) for x in drives.tolist()],
                admitted=bool(res.get("admitted")),
                record_id=rec_id,
                details=res,
            )
            self.history.append({"intent": out.intent, "option": opt, "record_id": rec_id})
            return out

        if intent == "resolve_conflict":
            win_id = str(parsed["winning_record_id"])
            res_conf = self.session.resolve_conflict(
                topic_key=eff_topic,
                winning_record_id=win_id,
                verifier_receipt_id=verifier_receipt_id or self._next_id("verify_rcpt"),
            )
            drives = self.compute_drives()
            opt = self._choose_option(
                drives=drives, goal_text=text, allowed_scopes=allowed_scopes, forced_option="verify"
            )
            return AutonomousStepOutcome(
                intent=intent,
                chosen_option=opt,
                subaction="resolve_conflict",
                drives=[float(x) for x in drives.tolist()],
                admitted=bool(res_conf.get("resolved")),
                record_id=win_id,
                details=res_conf,
            )

        if intent in ("revoke", "delete"):
            rev_action: Literal["revoke", "delete"] = "delete" if intent == "delete" else "revoke"
            matched_ids = (
                [record_id]
                if record_id
                else self._find_matching_record_ids(parsed.get("target_hint", ""))
            )
            results = [
                self.session.revoke_or_delete_knowledge(action=rev_action, record_id=rid)
                for rid in matched_ids
            ]
            drives = self.compute_drives()
            opt = self._choose_option(
                drives=drives, goal_text=text, allowed_scopes=allowed_scopes, forced_option="prune"
            )
            return AutonomousStepOutcome(
                intent=intent,
                chosen_option=opt,
                subaction=intent,
                drives=[float(x) for x in drives.tolist()],
                admitted=bool(results),
                record_id=matched_ids[0] if matched_ids else "",
                details={"matched_ids": matched_ids, "results": results},
            )

        if intent == "correction":
            rec_id = record_id or self._next_id("corr")
            prior = self.session.experience_ledger.find_active_by_topic(eff_topic)
            sup_id = prior[0].record_id if prior else ""
            if sup_id:
                res = self.session.record_user_correction(
                    record_id=rec_id,
                    supersedes_record_id=sup_id,
                    raw_text=str(parsed["raw_text"]),
                    query_text=str(parsed.get("query_text", "")),
                    answer_text=str(parsed.get("answer_text", "")),
                    topic_key=eff_topic,
                    source_id=source_id,
                    access_scope=access_scope,
                )
            else:
                res = self.session.record_user_fact(
                    record_id=rec_id,
                    raw_text=str(parsed["raw_text"]),
                    query_text=str(parsed.get("query_text", "")),
                    answer_text=str(parsed.get("answer_text", "")),
                    topic_key=eff_topic,
                    source_id=source_id,
                    access_scope=access_scope,
                )
            self.last_epistemic_uncertainty = float(res.get("epistemic_uncertainty", 0.0))
            drives = self.compute_drives()
            opt = self._choose_option(
                drives=drives,
                goal_text=text,
                allowed_scopes=allowed_scopes,
                forced_option="read_memory",
            )
            return AutonomousStepOutcome(
                intent=intent,
                chosen_option=opt,
                subaction="supersede" if sup_id else "teach_fallback",
                drives=[float(x) for x in drives.tolist()],
                admitted=bool(res.get("admitted")),
                record_id=rec_id,
                details={**res, "superseded_record_id": sup_id},
            )

        if intent == "teach":
            rec_id = record_id or self._next_id("fact")
            res = self.session.record_user_fact(
                record_id=rec_id,
                raw_text=str(parsed["raw_text"]),
                query_text=str(parsed.get("query_text", "")),
                answer_text=str(parsed.get("answer_text", "")),
                topic_key=eff_topic,
                source_id=source_id,
                access_scope=access_scope,
            )
            self.last_epistemic_uncertainty = float(res.get("epistemic_uncertainty", 0.0))
            drives = self.compute_drives()
            opt = self._choose_option(
                drives=drives,
                goal_text=text,
                allowed_scopes=allowed_scopes,
                forced_option="read_memory",
            )
            return AutonomousStepOutcome(
                intent=intent,
                chosen_option=opt,
                subaction="admit_fact",
                drives=[float(x) for x in drives.tolist()],
                admitted=bool(res.get("admitted")),
                record_id=rec_id,
                details=res,
            )

        # Query intent: ground with knowledge, abstain with `verify` on conflict, else `speak`
        gen = self.session.generate_response(
            str(parsed.get("query_text", text)),
            max_new_bytes=self.config.max_new_bytes,
            allowed_scopes=allowed_scopes,
            ground_with_knowledge=True,
        )
        drives = self.compute_drives()
        forced = "verify" if gen.get("abstained_for_verification") else "speak"
        opt = self._choose_option(
            drives=drives, goal_text=text, allowed_scopes=allowed_scopes, forced_option=forced
        )
        return AutonomousStepOutcome(
            intent="query",
            chosen_option=opt,
            subaction="abstain_conflict" if gen.get("abstained_for_verification") else "answer",
            drives=[float(x) for x in drives.tolist()],
            admitted=False,
            response_text=str(gen.get("text", "")),
            abstained_for_verification=bool(gen.get("abstained_for_verification", False)),
            has_conflict=bool(gen.get("has_conflict", False)),
            cited_record_ids=list(gen.get("cited_record_ids", [])),
            verification_prompt=str(gen.get("verification_prompt", "")),
            details=gen,
        )

    def tick_idle(
        self,
        *,
        dt: float = 1.0,
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
        consolidation_config: V8ConsolidationConfig | None = None,
    ) -> AutonomousStepOutcome:
        """Advance continuous time and autonomously dispatch maintenance/consolidation."""
        dt_pos = max(0.0, float(dt))
        if dt_pos > 0.0:
            self.session.state = self.session.model.op_flow(self.session.state, dt_pos)
            self.compute_fatigue = max(
                0.0, self.compute_fatigue - dt_pos * self.config.fatigue_decay_per_s
            )

        drives = self.compute_drives()
        n_pending, n_conflict = self._count_pending_and_conflicts()
        n_unlearn = len(self.session.state.param_unlearning_required)
        mem_pressure = min(
            1.0,
            len(self.session.state.contributions)
            / max(1, int(self.session.model.cfg.max_contributions)),
        )
        eff_cfg = (
            consolidation_config
            if consolidation_config is not None
            else self.config.default_consolidation
        )

        # Priority 1: queued post-consolidation unlearning
        if n_unlearn > 0:
            opt = self._choose_option(
                drives=drives, goal_text="", allowed_scopes=None, forced_option="consolidate"
            )
            u_rep = self.session.unlearn_revoked_knowledge(
                retention_byte_batches=retention_byte_batches,
                eval_retention_batches=eval_retention_batches,
                config=eff_cfg,
            )
            return AutonomousStepOutcome(
                intent="idle",
                chosen_option=opt,
                subaction="unlearn",
                drives=[float(x) for x in drives.tolist()],
                unlearning_report=u_rep,
                details={"unlearning_status": u_rep.status, "exact": u_rep.exact_unlearning},
            )

        # Priority 2: consolidate pending verified experiences when pressure crosses trigger
        if n_pending >= self.config.consolidation_trigger_count or (
            n_pending > 0 and mem_pressure >= self.config.memory_pressure_trigger
        ):
            opt = self._choose_option(
                drives=drives, goal_text="", allowed_scopes=None, forced_option="consolidate"
            )
            c_rep = self.session.run_consolidation(
                retention_byte_batches=retention_byte_batches,
                eval_retention_batches=eval_retention_batches,
                config=eff_cfg,
            )
            return AutonomousStepOutcome(
                intent="idle",
                chosen_option=opt,
                subaction="consolidate",
                drives=[float(x) for x in drives.tolist()],
                consolidation_report=c_rep,
                details={"consolidation_status": c_rep.status, "committed": c_rep.committed},
            )

        # Priority 3: unresolved conflict reminder
        if n_conflict > 0:
            opt = self._choose_option(
                drives=drives, goal_text="", allowed_scopes=None, forced_option="verify"
            )
            return AutonomousStepOutcome(
                intent="idle",
                chosen_option=opt,
                subaction="await_conflict_verification",
                drives=[float(x) for x in drives.tolist()],
                has_conflict=True,
                abstained_for_verification=True,
                details={"unresolved_conflict_count": n_conflict},
            )

        # Otherwise choose freely between rest/wait (zero fabricated rewards)
        opt = self._choose_option(drives=drives, goal_text="", allowed_scopes=None)
        if opt not in ("rest", "wait", "think", "imagine"):
            opt = "rest" if self.compute_fatigue > 0.3 else "wait"
        return AutonomousStepOutcome(
            intent="idle",
            chosen_option=opt,
            subaction=opt,
            drives=[float(x) for x in drives.tolist()],
            details={"n_pending": n_pending, "memory_pressure": mem_pressure},
        )

    def settle_turn_feedback(
        self,
        *,
        receipt_id: str,
        reward: float,
        verified_correct: bool,
        source_id: str | None = None,
        goal_id: str | None = None,
    ) -> dict[str, Any]:
        """Settle real external feedback into the session reward ledger and credibility table."""
        t_occ = (
            self.session.reward_ledger.intervals[-1].t_start
            if self.session.reward_ledger.intervals
            else float(self.session.state.t_env)
        )
        return self.session.settle_receipt(
            receipt_id=receipt_id,
            t_occurred=t_occ,
            reward=float(reward),
            goal_id=goal_id,
            source_id=source_id,
            verified_correct=verified_correct,
        )
