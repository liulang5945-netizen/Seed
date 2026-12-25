"""Shadow consolidation / sleep internalization engine for Taiji V8.

Turns the `consolidate` option into an executable, gated slow-weight update:
1. Selects only verified, non-revoked, non-deleted, non-superseded direct
   experiences from `ExperienceLedger` (plus previously consolidated facts as
   old-fact retention anchors).
2. Clones the live model and state into an isolated shadow copy.
3. Optimizes the shadow copy on:
   - answer-span byte CE for new experiences (`l_exp_lang`),
   - differentiable `M_E` retrieval + cross-record margin (`l_exp_mem`),
   - Stage-1 anchor batches + old consolidated facts (`l_retention`),
   - optional SMDP option losses from `session.trajectory_buffer` (`l_option`).
4. Runs `migrate_enc_rev_` on the shadow copy to re-encode active `M_E`
   contributions from verbatim `raw_bytes` under the updated encoder.
5. Verifies finiteness, preemption, retention gates, and new-fact gain gate
   before atomically committing; on any failure, live weights/state/ledger
   remain bit-for-bit untouched.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F

from taiji.event_graph_v5 import compute_v5_option_losses
from taiji.v8.experience import (
    ALLOWED_DIRECT_EXPERIENCE_SOURCES,
    FORBIDDEN_UNVERIFIED_SOURCES,
    ExperienceRecord,
)
from taiji.v8.model import TaijiEventGraphV8

if TYPE_CHECKING:
    from taiji.v8.runtime import V8SubjectSession

__all__ = [
    "V8ConsolidationConfig",
    "V8ConsolidationReport",
    "V8ShadowConsolidator",
    "V8UnlearningReport",
]

ConsolidationStatus = Literal[
    "committed",
    "skipped_no_eligible_experience",
    "rejected_retention_breach",
    "rejected_old_fact_breach",
    "rejected_insufficient_gain",
    "rejected_non_finite",
    "aborted_preempted",
]

TrainableScope = Literal["full_slow", "cognitive_and_expr", "cognitive_only"]


@dataclass(frozen=True)
class V8ConsolidationConfig:
    """Hyperparameters and acceptance gates for V8 shadow sleep consolidation."""

    steps: int = 24
    min_steps: int = 4
    lr: float = 4e-5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    retention_weight: float = 4.0
    old_fact_weight: float = 1.0
    param_anchor_weight: float = 2.0
    early_stop_ce: float = 0.25
    experience_lang_weight: float = 1.0
    experience_mem_weight: float = 0.5
    live_mem_decode_weight: float = 0.25
    option_weight: float = 0.25
    unlearn_target_bpb: float = 4.5
    max_new_experiences: int = 16
    max_old_fact_anchors: int = 8
    max_retention_bpb_increase: float = 0.03
    max_old_fact_bpb_increase: float = 0.05
    min_new_fact_bpb_gain: float = 0.05
    trainable_scope: TrainableScope = "full_slow"
    max_blocking_ms: float = 0.0
    clear_consolidated_from_fast_memory: bool = False
    seed: int = 42


@dataclass
class V8ConsolidationReport:
    """Structured audit report produced by one shadow consolidation attempt."""

    status: ConsolidationStatus
    committed: bool
    steps_run: int
    elapsed_ms: float
    consolidated_record_ids: list[str] = field(default_factory=list)
    old_anchor_record_ids: list[str] = field(default_factory=list)
    excluded_audit: dict[str, int] = field(default_factory=dict)
    before_anchor_bpb: float | None = None
    after_anchor_bpb: float | None = None
    anchor_bpb_delta: float | None = None
    before_new_fact_bpb: float | None = None
    after_new_fact_bpb: float | None = None
    new_fact_bpb_gain: float | None = None
    before_old_fact_bpb: float | None = None
    after_old_fact_bpb: float | None = None
    old_fact_bpb_delta: float | None = None
    before_enc_rev: int = 0
    after_enc_rev: int = 0
    reencoded_contributions: int = 0
    option_trajectories_updated: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class V8UnlearningReport:
    """Structured audit report produced by post-consolidation unlearning."""

    status: Literal[
        "committed_exact_replay",
        "committed_approximate_unlearn",
        "skipped_nothing_to_unlearn",
        "rejected_retention_breach",
        "rejected_non_finite",
    ]
    committed: bool
    exact_unlearning: bool
    unlearned_record_ids: list[str] = field(default_factory=list)
    replayed_valid_ids: list[str] = field(default_factory=list)
    before_tainted_bpb: float | None = None
    after_tainted_bpb: float | None = None
    before_valid_bpb: float | None = None
    after_valid_bpb: float | None = None
    before_anchor_bpb: float | None = None
    after_anchor_bpb: float | None = None
    anchor_bpb_delta: float | None = None
    before_enc_rev: int = 0
    after_enc_rev: int = 0
    elapsed_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _record_byte_span(rec: ExperienceRecord) -> tuple[list[int], int, int] | None:
    """Return `(full_bytes, target_start, target_end)` for answer-span CE scoring."""
    if rec.query_text and rec.answer_text:
        q_bytes = list(rec.query_text.encode("utf-8"))
        a_bytes = list(rec.answer_text.encode("utf-8"))
        full = q_bytes + a_bytes
        if len(full) < 2 or len(a_bytes) == 0:
            return None
        start = max(0, len(q_bytes) - 1)
        end = len(full) - 1
        if end <= start:
            return None
        return full, start, end
    full = list(rec.training_text().encode("utf-8"))
    if len(full) < 2:
        return None
    return full, 0, len(full) - 1


def _record_lang_ce_loss(
    model: TaijiEventGraphV8,
    records: Sequence[ExperienceRecord],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    losses: list[torch.Tensor] = []
    for rec in records:
        span = _record_byte_span(rec)
        if span is None:
            continue
        full, start, end = span
        xb = torch.tensor(full, device=device, dtype=torch.long).unsqueeze(0)
        logits = model.forward_stage1_byte_lm(xb[:, :-1])
        pred_slice = logits[:, start:end, :]
        tgt_slice = xb[:, start + 1 : end + 1]
        if tgt_slice.numel() == 0:
            continue
        losses.append(
            F.cross_entropy(pred_slice.reshape(-1, pred_slice.shape[-1]), tgt_slice.reshape(-1))
        )
    if not losses:
        return None
    return torch.stack(losses).mean()


@torch.no_grad()
def _eval_records_slow_bpb(
    model: TaijiEventGraphV8,
    records: Sequence[ExperienceRecord],
) -> float | None:
    if not records:
        return None
    was_training = model.training
    model.eval()
    try:
        loss = _record_lang_ce_loss(model, records, device=model.device)
        if loss is None:
            return None
        return float(loss.item()) / math.log(2.0)
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _eval_anchor_bpb(
    model: TaijiEventGraphV8,
    retention_byte_batches: Sequence[torch.Tensor],
) -> float | None:
    if not retention_byte_batches:
        return None
    was_training = model.training
    model.eval()
    try:
        ce_vals: list[float] = []
        for batch in retention_byte_batches:
            xb = batch.to(device=model.device, dtype=torch.long)
            if xb.ndim == 1:
                xb = xb.unsqueeze(0)
            if xb.shape[1] < 2:
                continue
            logits = model.forward_stage1_byte_lm(xb[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
            ce_vals.append(float(ce.item()))
        if not ce_vals:
            return None
        return (sum(ce_vals) / len(ce_vals)) / math.log(2.0)
    finally:
        if was_training:
            model.train()


def _select_trainable_params(
    model: TaijiEventGraphV8, scope: TrainableScope
) -> list[torch.nn.Parameter]:
    if scope == "full_slow":
        return [p for p in model.parameters() if p.requires_grad]
    prefixes: tuple[str, ...]
    if scope == "cognitive_only":
        prefixes = ("cognitive.",)
    else:
        prefixes = ("cognitive.", "expr_plane.", "serial_stages.", "readout_", "wb_")
    selected: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in prefixes):
            p.requires_grad_(True)
            selected.append(p)
        else:
            p.requires_grad_(False)
    return selected


def _all_params_finite(model: TaijiEventGraphV8) -> bool:
    return all(bool(torch.isfinite(p).all().item()) for p in model.parameters())


def _compute_diff_mem_loss(
    model: TaijiEventGraphV8,
    records: Sequence[ExperienceRecord],
) -> torch.Tensor | None:
    """Differentiable hetero-associative (`query -> answer`) or auto-associative `M_E` loss."""
    device = model.device
    key_vecs: list[torch.Tensor] = []
    val_vecs: list[torch.Tensor | None] = []
    target_bus_vecs: list[torch.Tensor] = []
    confs: list[float] = []
    for rec in records:
        if rec.query_text and rec.answer_text:
            qb = torch.tensor(list(rec.query_text.encode("utf-8")), device=device, dtype=torch.long)
            ab = torch.tensor(
                list(rec.answer_text.encode("utf-8")), device=device, dtype=torch.long
            )
            kv = model.text_organ.encode_bytes(qb)
            vv = model.text_organ.encode_bytes(ab)
            key_vecs.append(kv)
            val_vecs.append(vv)
            target_bus_vecs.append(vv)
            confs.append(max(0.1, float(rec.credibility)))
        elif rec.raw_bytes:
            b_t = torch.tensor(list(rec.raw_bytes), device=device, dtype=torch.long)
            rv = model.text_organ.encode_bytes(b_t)
            key_vecs.append(rv)
            val_vecs.append(None)
            target_bus_vecs.append(rv)
            confs.append(max(0.1, float(rec.credibility)))
    if not key_vecs:
        return None
    targets = [model.cognitive.bus_to_cog(tv).detach() for tv in target_bus_vecs]
    n_recs = len(key_vecs)
    losses: list[torch.Tensor] = []
    for i in range(n_recs):
        mr_i = model.differentiable_evidence_read(
            key_vecs, key_vecs[i], value_vecs=val_vecs, confidences=confs
        )
        tgt_i = targets[i]
        rec_loss = F.mse_loss(mr_i, tgt_i)
        if n_recs >= 2:
            j = (i + 1) % n_recs
            tgt_j = targets[j]
            cos_ii = F.cosine_similarity(mr_i.unsqueeze(0), tgt_i.unsqueeze(0), eps=1e-6).squeeze(0)
            cos_ij = F.cosine_similarity(mr_i.unsqueeze(0), tgt_j.unsqueeze(0), eps=1e-6).squeeze(0)
            rec_loss = rec_loss + 0.5 * F.relu(0.35 + cos_ij - cos_ii)
        losses.append(rec_loss)
    return torch.stack(losses).mean()


def _compute_live_mem_decode_loss(
    model: TaijiEventGraphV8,
    records: Sequence[ExperienceRecord],
    *,
    max_ans_bytes: int = 24,
) -> torch.Tensor | None:
    """Wake up `mem_up -> expr_plane` end-to-end via differentiable `M_E` reads."""
    qa_recs = [r for r in records if r.query_text and r.answer_text]
    if not qa_recs:
        return None
    device = model.device
    key_vecs: list[torch.Tensor] = []
    val_vecs: list[torch.Tensor | None] = []
    confs: list[float] = []
    for rec in qa_recs:
        qb = torch.tensor(list(rec.query_text.encode("utf-8")), device=device, dtype=torch.long)
        ab = torch.tensor(list(rec.answer_text.encode("utf-8")), device=device, dtype=torch.long)
        key_vecs.append(model.text_organ.encode_bytes(qb))
        val_vecs.append(model.text_organ.encode_bytes(ab))
        confs.append(max(0.1, float(rec.credibility)))

    losses: list[torch.Tensor] = []
    for i, rec in enumerate(qa_recs):
        q_bytes = list(rec.query_text.encode("utf-8"))
        a_bytes = list(rec.answer_text.encode("utf-8"))[: max(1, int(max_ans_bytes))]
        if not a_bytes:
            continue
        mem_cog_i = model.differentiable_evidence_read(
            key_vecs, key_vecs[i], value_vecs=val_vecs, confidences=confs
        )
        tmp_st = model.init_state(subject_id="mem-decode-shadow")
        prev_b = q_bytes[-1] if q_bytes else a_bytes[0]
        step_losses: list[torch.Tensor] = []
        for tgt_b in a_bytes:
            logits, next_expr = model.decode_next_byte_logits(
                tmp_st, prev_b, key_vecs[i], override_mem_cog=mem_cog_i
            )
            tmp_st.expr_state = next_expr
            step_losses.append(
                F.cross_entropy(
                    logits.unsqueeze(0),
                    torch.tensor([int(tgt_b)], device=device, dtype=torch.long),
                )
            )
            prev_b = tgt_b
        if step_losses:
            losses.append(torch.stack(step_losses).mean())
    if not losses:
        return None
    return torch.stack(losses).mean()


def _compute_option_traj_loss(
    model: TaijiEventGraphV8,
    session: V8SubjectSession,
    *,
    beta_time: float = 0.05,
    beta_compute: float = 0.01,
) -> tuple[torch.Tensor | None, int]:
    if not session.trajectory_buffer:
        return None, 0
    cur_chain = session.current_policy_chain()
    returns = session.reward_ledger.compute_discounted_returns(
        beta_time=beta_time, beta_compute=beta_compute, next_value=0.0
    )
    iv_to_ret = {
        rec.interval_id: returns[idx] for idx, rec in enumerate(session.reward_ledger.intervals)
    }
    dev, dt_type = model.device, model.lambdas.dtype
    losses: list[torch.Tensor] = []
    used = 0
    for item in session.trajectory_buffer:
        if not cur_chain.is_on_policy_compatible(item["chain_id"]):
            old_lp = torch.tensor(item["joint_log_prob_old"], device=dev, dtype=dt_type)
            is_on_policy = False
        else:
            old_lp = None
            is_on_policy = True
        cur_out = model.op_option_step(
            item["state_snapshot"],
            drives=item["drives"].to(device=dev, dtype=dt_type),
            legal_mask=item["legal_mask"].to(device=dev),
            costs=item["costs"].to(device=dev, dtype=dt_type),
            deadlines=item["deadlines"].to(device=dev, dtype=dt_type),
            uncertainty=float(item.get("uncertainty", 0.0)),
            memory_pressure=float(item.get("memory_pressure", 0.0)),
            goal=item["goal_vec"].to(device=dev, dtype=dt_type),
            allowed_scopes=item["allowed_scopes"],
            forced_option_idx=item["chosen_idx"],
            forced_arg_discrete_idx=item.get("arg_disc_idx"),
            forced_arg_cont_sample=item.get("arg_cont_raw_sample"),
        )
        if is_on_policy or old_lp is None:
            imp_w: torch.Tensor | float = 1.0
        else:
            imp_w = torch.exp((cur_out["joint_log_prob"] - old_lp).clamp(-4.0, 4.0)).clamp(max=1.5)
        ret_val = iv_to_ret.get(item["interval_id"], 0.0)
        iv_rec = session.reward_ledger.get_interval(item["interval_id"])
        failed_flag = 1.0 if (iv_rec is not None and iv_rec.status == "unresolved_timeout") else 0.0
        td_tgt = torch.tensor(float(ret_val), device=dev, dtype=dt_type)
        term_act = float(item.get("term_action", 1.0))
        prev_opt = item.get("prev_option_idx")
        term_opt_idx = int(prev_opt) if prev_opt is not None else int(item["chosen_idx"])
        cont_ret = cur_out["q"][term_opt_idx].detach()
        step_l = compute_v5_option_losses(
            opt_out=cur_out,
            chosen_idx=int(item["chosen_idx"]),
            td_target_detached=td_tgt,
            failed_within_horizon=failed_flag,
            term_action=term_act,
            cont_return_detached=cont_ret,
            importance_weight=imp_w,
            term_option_idx=term_opt_idx,
        )
        losses.append(step_l["loss"])
        used += 1
    if not losses:
        return None, 0
    return torch.stack(losses).mean(), used


class V8ShadowConsolidator:
    """Executes gated shadow-copy sleep consolidation on a `V8SubjectSession`."""

    def consolidate(
        self,
        session: V8SubjectSession,
        *,
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
        config: V8ConsolidationConfig | None = None,
    ) -> V8ConsolidationReport:
        t0 = time.perf_counter()
        cfg = config if config is not None else V8ConsolidationConfig()
        before_enc_rev = int(session.state.enc_rev)

        batch_info = session.experience_ledger.select_consolidation_batch(
            max_new=cfg.max_new_experiences,
            max_old_anchors=cfg.max_old_fact_anchors,
        )
        new_records: list[ExperienceRecord] = list(batch_info["new_records"])
        old_anchors: list[ExperienceRecord] = list(batch_info["old_anchor_records"])
        excluded_audit: dict[str, int] = dict(batch_info["excluded_audit"])

        # Hard admission check: no forbidden/revoked/deleted/superseded record may enter.
        for rec in (*new_records, *old_anchors):
            assert rec.status in ("active", "consolidated")
            assert rec.record_id not in session.experience_ledger.revoked_ids
            assert rec.record_id not in session.experience_ledger.deleted_ids
            assert rec.verified
            assert rec.source_kind in ALLOWED_DIRECT_EXPERIENCE_SOURCES
            assert rec.source_kind not in FORBIDDEN_UNVERIFIED_SOURCES

        if not new_records:
            return V8ConsolidationReport(
                status="skipped_no_eligible_experience",
                committed=False,
                steps_run=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                old_anchor_record_ids=[r.record_id for r in old_anchors],
                excluded_audit=excluded_audit,
                before_enc_rev=before_enc_rev,
                after_enc_rev=before_enc_rev,
                reason="no eligible verified active experience records",
            )

        expected_event_seq = int(session.state.event_seq)
        new_ids = [r.record_id for r in new_records]
        old_ids = [r.record_id for r in old_anchors]

        gate_retention_batches = (
            retention_byte_batches if eval_retention_batches is None else eval_retention_batches
        )
        before_anchor_bpb = _eval_anchor_bpb(session.model, gate_retention_batches)
        before_new_bpb = _eval_records_slow_bpb(session.model, new_records)
        before_old_bpb = _eval_records_slow_bpb(session.model, old_anchors)

        # Build isolated shadow model and state copy
        shadow_model = TaijiEventGraphV8.from_capsule(
            session.model.export_capsule(), device=session.model.device
        )
        shadow_state = session.state.clone_detached()
        trainable = _select_trainable_params(shadow_model, cfg.trainable_scope)
        dev = shadow_model.device

        # Snapshot parent distributions & trainable weights for functional KL trust region
        train_anchor_batches: list[torch.Tensor] = []
        parent_probs: list[torch.Tensor] = []
        shadow_model.eval()
        if cfg.retention_weight > 0.0 and retention_byte_batches:
            with torch.no_grad():
                for raw_batch in retention_byte_batches:
                    xb_a = raw_batch.to(device=dev, dtype=torch.long)
                    if xb_a.ndim == 1:
                        xb_a = xb_a.unsqueeze(0)
                    if xb_a.shape[1] < 2:
                        continue
                    train_anchor_batches.append(xb_a)
                    parent_probs.append(
                        F.softmax(
                            shadow_model.forward_stage1_byte_lm(xb_a[:, :-1]), dim=-1
                        ).detach()
                    )
        parent_params: dict[str, torch.Tensor] = (
            {n: p.detach().clone() for n, p in shadow_model.named_parameters() if p.requires_grad}
            if cfg.param_anchor_weight > 0.0
            else {}
        )

        shadow_model.train()
        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        steps_run = 0
        opt_used_count = 0
        n_kl = len(parent_probs)

        for step_idx in range(max(1, int(cfg.steps))):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if session.cancelled:
                return V8ConsolidationReport(
                    status="aborted_preempted",
                    committed=False,
                    steps_run=steps_run,
                    elapsed_ms=elapsed_ms,
                    consolidated_record_ids=new_ids,
                    old_anchor_record_ids=old_ids,
                    excluded_audit=excluded_audit,
                    before_anchor_bpb=before_anchor_bpb,
                    before_new_fact_bpb=before_new_bpb,
                    before_old_fact_bpb=before_old_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    reason="session cancelled before consolidation step",
                )
            if int(session.state.event_seq) != expected_event_seq:
                return V8ConsolidationReport(
                    status="aborted_preempted",
                    committed=False,
                    steps_run=steps_run,
                    elapsed_ms=elapsed_ms,
                    consolidated_record_ids=new_ids,
                    old_anchor_record_ids=old_ids,
                    excluded_audit=excluded_audit,
                    before_anchor_bpb=before_anchor_bpb,
                    before_new_fact_bpb=before_new_bpb,
                    before_old_fact_bpb=before_old_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    reason="event_seq changed during consolidation",
                )
            if cfg.max_blocking_ms > 0.0 and elapsed_ms > cfg.max_blocking_ms:
                return V8ConsolidationReport(
                    status="aborted_preempted",
                    committed=False,
                    steps_run=steps_run,
                    elapsed_ms=elapsed_ms,
                    consolidated_record_ids=new_ids,
                    old_anchor_record_ids=old_ids,
                    excluded_audit=excluded_audit,
                    before_anchor_bpb=before_anchor_bpb,
                    before_new_fact_bpb=before_new_bpb,
                    before_old_fact_bpb=before_old_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    reason=f"max_blocking_ms={cfg.max_blocking_ms:.1f} exceeded",
                )

            total_loss = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
            if cfg.experience_lang_weight > 0.0:
                l_lang = _record_lang_ce_loss(shadow_model, new_records, device=dev)
                if l_lang is not None:
                    if (
                        cfg.early_stop_ce > 0.0
                        and step_idx >= max(0, int(cfg.min_steps))
                        and float(l_lang.item()) <= float(cfg.early_stop_ce)
                    ):
                        break
                    total_loss = total_loss + float(cfg.experience_lang_weight) * l_lang

            if cfg.experience_mem_weight > 0.0:
                l_mem = _compute_diff_mem_loss(shadow_model, new_records)
                if l_mem is not None:
                    total_loss = total_loss + float(cfg.experience_mem_weight) * l_mem

            if cfg.live_mem_decode_weight > 0.0:
                l_mdec = _compute_live_mem_decode_loss(shadow_model, new_records)
                if l_mdec is not None:
                    total_loss = total_loss + float(cfg.live_mem_decode_weight) * l_mdec

            if cfg.retention_weight > 0.0 and n_kl > 0:
                kl_idx = step_idx % n_kl
                xb_a = train_anchor_batches[kl_idx]
                lg_a = shadow_model.forward_stage1_byte_lm(xb_a[:, :-1])
                l_kl = F.kl_div(
                    F.log_softmax(lg_a, dim=-1),
                    parent_probs[kl_idx],
                    reduction="batchmean",
                ) / max(1, int(xb_a.shape[1]) - 1)
                total_loss = total_loss + float(cfg.retention_weight) * l_kl

            if cfg.old_fact_weight > 0.0 and old_anchors:
                l_old = _record_lang_ce_loss(shadow_model, old_anchors, device=dev)
                if l_old is not None:
                    total_loss = total_loss + float(cfg.old_fact_weight) * l_old

            if cfg.param_anchor_weight > 0.0 and parent_params:
                l_l2 = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
                for p_name, p_param in shadow_model.named_parameters():
                    ref_p = parent_params.get(p_name)
                    if ref_p is not None:
                        l_l2 = l_l2 + (p_param - ref_p).pow(2).sum()
                l_l2 = l_l2 / max(1, len(parent_params))
                total_loss = total_loss + float(cfg.param_anchor_weight) * l_l2

            if cfg.option_weight > 0.0 and session.trajectory_buffer:
                l_opt, n_opt = _compute_option_traj_loss(shadow_model, session)
                if l_opt is not None:
                    total_loss = total_loss + float(cfg.option_weight) * l_opt
                    opt_used_count = max(opt_used_count, n_opt)

            if not bool(torch.isfinite(total_loss).item()):
                return V8ConsolidationReport(
                    status="rejected_non_finite",
                    committed=False,
                    steps_run=steps_run,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    consolidated_record_ids=new_ids,
                    old_anchor_record_ids=old_ids,
                    excluded_audit=excluded_audit,
                    before_anchor_bpb=before_anchor_bpb,
                    before_new_fact_bpb=before_new_bpb,
                    before_old_fact_bpb=before_old_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    reason="non-finite consolidation loss",
                )

            optimizer.zero_grad()
            total_loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(cfg.grad_clip))
            optimizer.step()
            steps_run += 1

        shadow_model.eval()
        if not _all_params_finite(shadow_model):
            return V8ConsolidationReport(
                status="rejected_non_finite",
                committed=False,
                steps_run=steps_run,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                consolidated_record_ids=new_ids,
                old_anchor_record_ids=old_ids,
                excluded_audit=excluded_audit,
                before_anchor_bpb=before_anchor_bpb,
                before_new_fact_bpb=before_new_bpb,
                before_old_fact_bpb=before_old_bpb,
                before_enc_rev=before_enc_rev,
                after_enc_rev=before_enc_rev,
                reason="non-finite parameter detected in shadow model",
            )

        # Re-encode active fast-memory contributions under updated text_organ + cognitive encoder
        shadow_state, mig_info = shadow_model.migrate_enc_rev_(shadow_state, bump_if_changed=True)
        after_enc_rev = int(mig_info["enc_rev"])
        reencoded = int(mig_info["reencoded"])

        after_anchor_bpb = _eval_anchor_bpb(shadow_model, gate_retention_batches)
        after_new_bpb = _eval_records_slow_bpb(shadow_model, new_records)
        after_old_bpb = _eval_records_slow_bpb(shadow_model, old_anchors)

        anchor_delta = (
            None
            if (before_anchor_bpb is None or after_anchor_bpb is None)
            else after_anchor_bpb - before_anchor_bpb
        )
        new_gain = (
            None
            if (before_new_bpb is None or after_new_bpb is None)
            else before_new_bpb - after_new_bpb
        )
        old_delta = (
            None
            if (before_old_bpb is None or after_old_bpb is None)
            else after_old_bpb - before_old_bpb
        )

        # Pre-commit version/cancel re-check
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if session.cancelled or int(session.state.event_seq) != expected_event_seq:
            return V8ConsolidationReport(
                status="aborted_preempted",
                committed=False,
                steps_run=steps_run,
                elapsed_ms=elapsed_ms,
                consolidated_record_ids=new_ids,
                old_anchor_record_ids=old_ids,
                excluded_audit=excluded_audit,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_new_fact_bpb=before_new_bpb,
                after_new_fact_bpb=after_new_bpb,
                new_fact_bpb_gain=new_gain,
                before_old_fact_bpb=before_old_bpb,
                after_old_fact_bpb=after_old_bpb,
                old_fact_bpb_delta=old_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=after_enc_rev,
                reencoded_contributions=reencoded,
                option_trajectories_updated=opt_used_count,
                reason="session cancelled or event_seq changed before commit",
            )

        # Hard acceptance gates
        if anchor_delta is not None and anchor_delta > cfg.max_retention_bpb_increase:
            return V8ConsolidationReport(
                status="rejected_retention_breach",
                committed=False,
                steps_run=steps_run,
                elapsed_ms=elapsed_ms,
                consolidated_record_ids=new_ids,
                old_anchor_record_ids=old_ids,
                excluded_audit=excluded_audit,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_new_fact_bpb=before_new_bpb,
                after_new_fact_bpb=after_new_bpb,
                new_fact_bpb_gain=new_gain,
                before_old_fact_bpb=before_old_bpb,
                after_old_fact_bpb=after_old_bpb,
                old_fact_bpb_delta=old_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=after_enc_rev,
                reencoded_contributions=reencoded,
                option_trajectories_updated=opt_used_count,
                reason=(
                    f"anchor_bpb_delta={anchor_delta:.4f} > "
                    f"max_retention_bpb_increase={cfg.max_retention_bpb_increase:.4f}"
                ),
            )

        if old_delta is not None and old_delta > cfg.max_old_fact_bpb_increase:
            return V8ConsolidationReport(
                status="rejected_old_fact_breach",
                committed=False,
                steps_run=steps_run,
                elapsed_ms=elapsed_ms,
                consolidated_record_ids=new_ids,
                old_anchor_record_ids=old_ids,
                excluded_audit=excluded_audit,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_new_fact_bpb=before_new_bpb,
                after_new_fact_bpb=after_new_bpb,
                new_fact_bpb_gain=new_gain,
                before_old_fact_bpb=before_old_bpb,
                after_old_fact_bpb=after_old_bpb,
                old_fact_bpb_delta=old_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=after_enc_rev,
                reencoded_contributions=reencoded,
                option_trajectories_updated=opt_used_count,
                reason=(
                    f"old_fact_bpb_delta={old_delta:.4f} > "
                    f"max_old_fact_bpb_increase={cfg.max_old_fact_bpb_increase:.4f}"
                ),
            )

        if new_gain is not None and new_gain < cfg.min_new_fact_bpb_gain:
            return V8ConsolidationReport(
                status="rejected_insufficient_gain",
                committed=False,
                steps_run=steps_run,
                elapsed_ms=elapsed_ms,
                consolidated_record_ids=new_ids,
                old_anchor_record_ids=old_ids,
                excluded_audit=excluded_audit,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_new_fact_bpb=before_new_bpb,
                after_new_fact_bpb=after_new_bpb,
                new_fact_bpb_gain=new_gain,
                before_old_fact_bpb=before_old_bpb,
                after_old_fact_bpb=after_old_bpb,
                old_fact_bpb_delta=old_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=after_enc_rev,
                reencoded_contributions=reencoded,
                option_trajectories_updated=opt_used_count,
                reason=(
                    f"new_fact_bpb_gain={new_gain:.4f} < "
                    f"min_new_fact_bpb_gain={cfg.min_new_fact_bpb_gain:.4f}"
                ),
            )

        # Snapshot pre-consolidation rollback anchor before overwriting live weights
        pre_consol_capsule = session.model.export_capsule()
        already_consolidated_ids = sorted(
            r.record_id
            for r in session.experience_ledger.records.values()
            if r.status == "consolidated"
            and r.record_id not in session.experience_ledger.revoked_ids
            and r.record_id not in session.experience_ledger.deleted_ids
        )

        # Atomic commit into live session
        with torch.no_grad():
            session.model.load_state_dict(shadow_model.state_dict(), strict=True)
            session.model._last_enc_digest = session.model.encoder_param_digest()

        session.rollback_anchors.append(
            {
                "anchor_id": f"anc_{len(session.consolidation_history) + 1}_{int(session.state.event_seq)}",
                "capsule": pre_consol_capsule,
                "already_consolidated_ids": already_consolidated_ids,
                "committed_record_ids": list(new_ids),
            }
        )
        max_anc = max(1, int(getattr(session, "max_rollback_anchors", 4)))
        if len(session.rollback_anchors) > max_anc:
            del session.rollback_anchors[: len(session.rollback_anchors) - max_anc]

        if cfg.clear_consolidated_from_fast_memory:
            id_set = set(new_ids)
            kept_contribs = []
            for c in shadow_state.contributions:
                if c.record_id in id_set:
                    if c.active:
                        session.model.cognitive._subtract_contribution_(shadow_state, c)
                    continue
                kept_contribs.append(c)
            shadow_state.contributions = kept_contribs
            session.model.cognitive.rebuild_evidence_stats_(shadow_state)

        session.state = shadow_state
        session.experience_ledger.mark_consolidated(new_ids, step=int(session.state.event_seq))
        if opt_used_count > 0:
            for item in session.trajectory_buffer:
                session.reward_ledger.mark_bootstrapped(item["interval_id"])
            session.trajectory_buffer.clear()
        session._reset_aligned_snapshots_()
        session.current_policy_chain()

        report = V8ConsolidationReport(
            status="committed",
            committed=True,
            steps_run=steps_run,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            consolidated_record_ids=new_ids,
            old_anchor_record_ids=old_ids,
            excluded_audit=excluded_audit,
            before_anchor_bpb=before_anchor_bpb,
            after_anchor_bpb=after_anchor_bpb,
            anchor_bpb_delta=anchor_delta,
            before_new_fact_bpb=before_new_bpb,
            after_new_fact_bpb=after_new_bpb,
            new_fact_bpb_gain=new_gain,
            before_old_fact_bpb=before_old_bpb,
            after_old_fact_bpb=after_old_bpb,
            old_fact_bpb_delta=old_delta,
            before_enc_rev=before_enc_rev,
            after_enc_rev=after_enc_rev,
            reencoded_contributions=reencoded,
            option_trajectories_updated=opt_used_count,
            reason="all retention and gain gates passed",
        )
        session.consolidation_history.append(report.to_dict())
        return report

    def unlearn_revoked(
        self,
        session: V8SubjectSession,
        *,
        retention_byte_batches: Sequence[torch.Tensor] = (),
        eval_retention_batches: Sequence[torch.Tensor] | None = None,
        config: V8ConsolidationConfig | None = None,
    ) -> V8UnlearningReport:
        """Remove revoked/deleted consolidated facts via exact anchor replay or bounded ascent."""
        t0 = time.perf_counter()
        cfg = config if config is not None else V8ConsolidationConfig()
        before_enc_rev = int(session.state.enc_rev)
        tainted_ids = list(dict.fromkeys(session.state.param_unlearning_required))
        if not tainted_ids:
            return V8UnlearningReport(
                status="skipped_nothing_to_unlearn",
                committed=False,
                exact_unlearning=True,
                before_enc_rev=before_enc_rev,
                after_enc_rev=before_enc_rev,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason="no consolidated records queued for parameter unlearning",
            )

        tainted_set = set(tainted_ids)
        gate_batches = (
            retention_byte_batches if eval_retention_batches is None else eval_retention_batches
        )
        tainted_recs = [
            session.experience_ledger.records[rid]
            for rid in tainted_ids
            if rid in session.experience_ledger.records
            and session.experience_ledger.records[rid].raw_text
        ]
        surviving_recs = [
            r
            for r in session.experience_ledger.records.values()
            if r.status == "consolidated"
            and r.record_id not in tainted_set
            and r.record_id not in session.experience_ledger.revoked_ids
            and r.record_id not in session.experience_ledger.deleted_ids
        ]

        before_anchor_bpb = _eval_anchor_bpb(session.model, gate_batches)
        before_tainted_bpb = _eval_records_slow_bpb(session.model, tainted_recs)
        before_valid_bpb = _eval_records_slow_bpb(session.model, surviving_recs)

        # Find newest clean pre-taint rollback anchor
        bad_ids = tainted_set | {
            r.record_id
            for r in session.experience_ledger.records.values()
            if r.status in ("revoked", "deleted")
        }
        chosen_anchor_idx: int | None = None
        for idx in range(len(session.rollback_anchors) - 1, -1, -1):
            anc_ids = set(session.rollback_anchors[idx].get("already_consolidated_ids", []))
            if anc_ids.isdisjoint(bad_ids):
                chosen_anchor_idx = idx
                break

        if chosen_anchor_idx is not None:
            anchor = session.rollback_anchors[chosen_anchor_idx]
            anc_already = set(anchor.get("already_consolidated_ids", []))
            replay_recs = [r for r in surviving_recs if r.record_id not in anc_already]
            shadow_model = TaijiEventGraphV8.from_capsule(
                anchor["capsule"], device=session.model.device
            )
            shadow_state = session.state.clone_detached()
            dev = shadow_model.device
            trainable = _select_trainable_params(shadow_model, cfg.trainable_scope)

            if replay_recs:
                train_anc: list[torch.Tensor] = []
                parent_probs: list[torch.Tensor] = []
                shadow_model.eval()
                if cfg.retention_weight > 0.0 and retention_byte_batches:
                    with torch.no_grad():
                        for raw_b in retention_byte_batches:
                            xb_a = raw_b.to(device=dev, dtype=torch.long)
                            if xb_a.ndim == 1:
                                xb_a = xb_a.unsqueeze(0)
                            if xb_a.shape[1] < 2:
                                continue
                            train_anc.append(xb_a)
                            parent_probs.append(
                                F.softmax(
                                    shadow_model.forward_stage1_byte_lm(xb_a[:, :-1]), dim=-1
                                ).detach()
                            )
                parent_params: dict[str, torch.Tensor] = (
                    {
                        n: p.detach().clone()
                        for n, p in shadow_model.named_parameters()
                        if p.requires_grad
                    }
                    if cfg.param_anchor_weight > 0.0
                    else {}
                )
                shadow_model.train()
                optimizer = torch.optim.AdamW(
                    trainable, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
                )
                n_kl = len(parent_probs)
                for step_idx in range(max(1, int(cfg.steps))):
                    total_loss = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
                    l_lang = _record_lang_ce_loss(shadow_model, replay_recs, device=dev)
                    if l_lang is not None:
                        if (
                            cfg.early_stop_ce > 0.0
                            and step_idx >= max(0, int(cfg.min_steps))
                            and float(l_lang.item()) <= float(cfg.early_stop_ce)
                        ):
                            break
                        total_loss = total_loss + float(cfg.experience_lang_weight) * l_lang
                    if cfg.experience_mem_weight > 0.0:
                        l_mem = _compute_diff_mem_loss(shadow_model, replay_recs)
                        if l_mem is not None:
                            total_loss = total_loss + float(cfg.experience_mem_weight) * l_mem
                    if cfg.retention_weight > 0.0 and n_kl > 0:
                        kl_idx = step_idx % n_kl
                        xb_a = train_anc[kl_idx]
                        lg_a = shadow_model.forward_stage1_byte_lm(xb_a[:, :-1])
                        l_kl = F.kl_div(
                            F.log_softmax(lg_a, dim=-1),
                            parent_probs[kl_idx],
                            reduction="batchmean",
                        ) / max(1, int(xb_a.shape[1]) - 1)
                        total_loss = total_loss + float(cfg.retention_weight) * l_kl
                    if cfg.param_anchor_weight > 0.0 and parent_params:
                        l_l2 = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
                        for p_name, p_param in shadow_model.named_parameters():
                            ref_p = parent_params.get(p_name)
                            if ref_p is not None:
                                l_l2 = l_l2 + (p_param - ref_p).pow(2).sum()
                        l_l2 = l_l2 / max(1, len(parent_params))
                        total_loss = total_loss + float(cfg.param_anchor_weight) * l_l2
                    if not bool(torch.isfinite(total_loss).item()):
                        return V8UnlearningReport(
                            status="rejected_non_finite",
                            committed=False,
                            exact_unlearning=True,
                            unlearned_record_ids=tainted_ids,
                            replayed_valid_ids=[r.record_id for r in replay_recs],
                            before_tainted_bpb=before_tainted_bpb,
                            before_valid_bpb=before_valid_bpb,
                            before_anchor_bpb=before_anchor_bpb,
                            before_enc_rev=before_enc_rev,
                            after_enc_rev=before_enc_rev,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            reason="non-finite replay loss",
                        )
                    optimizer.zero_grad()
                    total_loss.backward()
                    if cfg.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(cfg.grad_clip))
                    optimizer.step()

            shadow_model.eval()
            if not _all_params_finite(shadow_model):
                return V8UnlearningReport(
                    status="rejected_non_finite",
                    committed=False,
                    exact_unlearning=True,
                    unlearned_record_ids=tainted_ids,
                    replayed_valid_ids=[r.record_id for r in replay_recs],
                    before_tainted_bpb=before_tainted_bpb,
                    before_valid_bpb=before_valid_bpb,
                    before_anchor_bpb=before_anchor_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="non-finite parameter after exact replay",
                )

            shadow_state, mig_info = shadow_model.migrate_enc_rev_(
                shadow_state, bump_if_changed=True
            )
            after_anchor_bpb = _eval_anchor_bpb(shadow_model, gate_batches)
            after_tainted_bpb = _eval_records_slow_bpb(shadow_model, tainted_recs)
            after_valid_bpb = _eval_records_slow_bpb(shadow_model, surviving_recs)
            # Measure retention delta relative to the clean anchor's own held-out baseline
            anc_model_bpb = _eval_anchor_bpb(
                TaijiEventGraphV8.from_capsule(anchor["capsule"], device=session.model.device),
                gate_batches,
            )
            anchor_delta = (
                None
                if (anc_model_bpb is None or after_anchor_bpb is None)
                else after_anchor_bpb - anc_model_bpb
            )
            if anchor_delta is not None and anchor_delta > cfg.max_retention_bpb_increase:
                return V8UnlearningReport(
                    status="rejected_retention_breach",
                    committed=False,
                    exact_unlearning=True,
                    unlearned_record_ids=tainted_ids,
                    replayed_valid_ids=[r.record_id for r in replay_recs],
                    before_tainted_bpb=before_tainted_bpb,
                    after_tainted_bpb=after_tainted_bpb,
                    before_valid_bpb=before_valid_bpb,
                    after_valid_bpb=after_valid_bpb,
                    before_anchor_bpb=before_anchor_bpb,
                    after_anchor_bpb=after_anchor_bpb,
                    anchor_bpb_delta=anchor_delta,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=int(mig_info["enc_rev"]),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    reason=(
                        f"exact replay anchor_bpb_delta={anchor_delta:.4f} > "
                        f"{cfg.max_retention_bpb_increase:.4f}"
                    ),
                )

            with torch.no_grad():
                session.model.load_state_dict(shadow_model.state_dict(), strict=True)
                session.model._last_enc_digest = session.model.encoder_param_digest()
            shadow_state.param_unlearning_required = [
                rid for rid in shadow_state.param_unlearning_required if rid not in tainted_set
            ]
            session.state = shadow_state
            session.rollback_anchors[chosen_anchor_idx]["committed_record_ids"] = [
                r.record_id for r in replay_recs
            ]
            del session.rollback_anchors[chosen_anchor_idx + 1 :]
            session._reset_aligned_snapshots_()
            session.current_policy_chain()
            return V8UnlearningReport(
                status="committed_exact_replay",
                committed=True,
                exact_unlearning=True,
                unlearned_record_ids=tainted_ids,
                replayed_valid_ids=[r.record_id for r in replay_recs],
                before_tainted_bpb=before_tainted_bpb,
                after_tainted_bpb=after_tainted_bpb,
                before_valid_bpb=before_valid_bpb,
                after_valid_bpb=after_valid_bpb,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=int(mig_info["enc_rev"]),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason="restored clean pre-taint anchor and replayed valid consolidated records",
            )

        # Path B: bounded shadow negative-unlearning fallback (no clean anchor available)
        shadow_model = TaijiEventGraphV8.from_capsule(
            session.model.export_capsule(), device=session.model.device
        )
        shadow_state = session.state.clone_detached()
        dev = shadow_model.device
        trainable = _select_trainable_params(shadow_model, cfg.trainable_scope)
        train_anc_b: list[torch.Tensor] = []
        parent_probs_b: list[torch.Tensor] = []
        shadow_model.eval()
        if cfg.retention_weight > 0.0 and retention_byte_batches:
            with torch.no_grad():
                for raw_b in retention_byte_batches:
                    xb_a = raw_b.to(device=dev, dtype=torch.long)
                    if xb_a.ndim == 1:
                        xb_a = xb_a.unsqueeze(0)
                    if xb_a.shape[1] < 2:
                        continue
                    train_anc_b.append(xb_a)
                    parent_probs_b.append(
                        F.softmax(
                            shadow_model.forward_stage1_byte_lm(xb_a[:, :-1]), dim=-1
                        ).detach()
                    )
        parent_params_b: dict[str, torch.Tensor] = (
            {n: p.detach().clone() for n, p in shadow_model.named_parameters() if p.requires_grad}
            if cfg.param_anchor_weight > 0.0
            else {}
        )
        shadow_model.train()
        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        target_ce = float(cfg.unlearn_target_bpb) * math.log(2.0)
        n_kl_b = len(parent_probs_b)
        for step_idx in range(max(1, int(cfg.steps))):
            total_loss = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
            if tainted_recs:
                l_taint = _record_lang_ce_loss(shadow_model, tainted_recs, device=dev)
                if l_taint is not None:
                    total_loss = total_loss + F.relu(target_ce - l_taint)
            if surviving_recs and cfg.old_fact_weight > 0.0:
                l_valid = _record_lang_ce_loss(shadow_model, surviving_recs, device=dev)
                if l_valid is not None:
                    total_loss = total_loss + float(cfg.old_fact_weight) * l_valid
            if cfg.retention_weight > 0.0 and n_kl_b > 0:
                kl_idx = step_idx % n_kl_b
                xb_a = train_anc_b[kl_idx]
                lg_a = shadow_model.forward_stage1_byte_lm(xb_a[:, :-1])
                l_kl = F.kl_div(
                    F.log_softmax(lg_a, dim=-1),
                    parent_probs_b[kl_idx],
                    reduction="batchmean",
                ) / max(1, int(xb_a.shape[1]) - 1)
                total_loss = total_loss + float(cfg.retention_weight) * l_kl
            if cfg.param_anchor_weight > 0.0 and parent_params_b:
                l_l2 = torch.zeros((), device=dev, dtype=shadow_model.lambdas.dtype)
                for p_name, p_param in shadow_model.named_parameters():
                    ref_p = parent_params_b.get(p_name)
                    if ref_p is not None:
                        l_l2 = l_l2 + (p_param - ref_p).pow(2).sum()
                l_l2 = l_l2 / max(1, len(parent_params_b))
                total_loss = total_loss + float(cfg.param_anchor_weight) * l_l2
            if not bool(torch.isfinite(total_loss).item()):
                return V8UnlearningReport(
                    status="rejected_non_finite",
                    committed=False,
                    exact_unlearning=False,
                    unlearned_record_ids=tainted_ids,
                    before_tainted_bpb=before_tainted_bpb,
                    before_valid_bpb=before_valid_bpb,
                    before_anchor_bpb=before_anchor_bpb,
                    before_enc_rev=before_enc_rev,
                    after_enc_rev=before_enc_rev,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="non-finite approximate unlearning loss",
                )
            optimizer.zero_grad()
            total_loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(cfg.grad_clip))
            optimizer.step()

        shadow_model.eval()
        shadow_state, mig_info = shadow_model.migrate_enc_rev_(shadow_state, bump_if_changed=True)
        after_anchor_bpb = _eval_anchor_bpb(shadow_model, gate_batches)
        after_tainted_bpb = _eval_records_slow_bpb(shadow_model, tainted_recs)
        after_valid_bpb = _eval_records_slow_bpb(shadow_model, surviving_recs)
        anchor_delta = (
            None
            if (before_anchor_bpb is None or after_anchor_bpb is None)
            else after_anchor_bpb - before_anchor_bpb
        )
        if anchor_delta is not None and anchor_delta > cfg.max_retention_bpb_increase:
            return V8UnlearningReport(
                status="rejected_retention_breach",
                committed=False,
                exact_unlearning=False,
                unlearned_record_ids=tainted_ids,
                before_tainted_bpb=before_tainted_bpb,
                after_tainted_bpb=after_tainted_bpb,
                before_valid_bpb=before_valid_bpb,
                after_valid_bpb=after_valid_bpb,
                before_anchor_bpb=before_anchor_bpb,
                after_anchor_bpb=after_anchor_bpb,
                anchor_bpb_delta=anchor_delta,
                before_enc_rev=before_enc_rev,
                after_enc_rev=int(mig_info["enc_rev"]),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason=(
                    f"approx unlearn anchor_bpb_delta={anchor_delta:.4f} > "
                    f"{cfg.max_retention_bpb_increase:.4f}"
                ),
            )

        with torch.no_grad():
            session.model.load_state_dict(shadow_model.state_dict(), strict=True)
            session.model._last_enc_digest = session.model.encoder_param_digest()
        shadow_state.param_unlearning_required = [
            rid for rid in shadow_state.param_unlearning_required if rid not in tainted_set
        ]
        session.state = shadow_state
        session._reset_aligned_snapshots_()
        session.current_policy_chain()
        return V8UnlearningReport(
            status="committed_approximate_unlearn",
            committed=True,
            exact_unlearning=False,
            unlearned_record_ids=tainted_ids,
            before_tainted_bpb=before_tainted_bpb,
            after_tainted_bpb=after_tainted_bpb,
            before_valid_bpb=before_valid_bpb,
            after_valid_bpb=after_valid_bpb,
            before_anchor_bpb=before_anchor_bpb,
            after_anchor_bpb=after_anchor_bpb,
            anchor_bpb_delta=anchor_delta,
            before_enc_rev=before_enc_rev,
            after_enc_rev=int(mig_info["enc_rev"]),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reason="no clean anchor available; applied bounded shadow negative unlearning",
        )
