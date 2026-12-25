"""9-stage end-to-end verification harness for the Taiji V8 living experience system.

Runs on either a real 4.84M V8 checkpoint (read-only; never modifies `--ckpt`)
or a tiny synthetic model (`--tiny-smoke`):
1. Online direct experience admission (hetero-associative Q->A + tool receipt),
   strict rejection of unverified self-generation, and immediate `M_E` margin.
2. User correction (`fact_update`), conflict support-set separation, transitive
   `revoke` (with derived conclusion invalidation), and full `delete` scrub.
3. Atomic `save_session` / `load_session` round-trip bit-exact parity.
4. Retention gate rollback negative test (bit-exact unchanged weights).
5. Conflict resolution (`resolve_conflict`) + source credibility calibration.
6. Round-1 consolidation (with `live_mem_decode_weight` wake-up + KL trust-region
   + held-out gate) and causal fast-memory ablation on an unseen fact.
7. Post-consolidation exact unlearning (`unlearn_revoked_knowledge`) via clean
   pre-taint rollback anchor replay.
8. `V8LivingController` natural-language multi-turn lifecycle (teach, correct,
   conflict abstain, autonomous idle consolidate & unlearn).
9. 4-round cumulative consolidation stress test measuring held-out `val_v10` drift
   and old-fact retention.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from taiji.v8 import (  # noqa: E402
    TaijiEventGraphV8,
    V7GraphConfig,
    V8ConsolidationConfig,
    V8LivingController,
    V8LivingControllerConfig,
    V8SubjectSession,
)
from taiji.v8.consolidation import _eval_anchor_bpb  # noqa: E402


def _load_anchor_batches(
    val_bin: Path | None,
    *,
    n_batches: int = 8,
    seq_len: int = 128,
    offset_bytes: int = 0,
) -> list[torch.Tensor]:
    if val_bin is not None and val_bin.is_file():
        data = np.memmap(val_bin, dtype=np.uint16, mode="r")
        total = len(data) - seq_len - 1
        if total > 0:
            usable = max(1, total - offset_bytes)
            stride = max(1, usable // max(1, n_batches))
            batches: list[torch.Tensor] = []
            for i in range(n_batches):
                start = (offset_bytes + i * stride) % total
                arr = np.asarray(data[start : start + seq_len], dtype=np.int64)
                batches.append(torch.from_numpy(arr).unsqueeze(0))
            return batches
    gen = torch.Generator().manual_seed(20261221 + int(offset_bytes))
    return [
        torch.randint(0, 256, (1, seq_len), generator=gen, dtype=torch.long)
        for _ in range(n_batches)
    ]


def _build_tiny_model() -> TaijiEventGraphV8:
    torch.manual_seed(2026)
    cfg = V7GraphConfig(
        n_groups=2,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=12,
        rec_rank=8,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        p_drives=5,
        work_buffer_cap=8,
        patch_size=4,
    )
    return TaijiEventGraphV8(cfg)


def _measure_fast_mem_margin(
    session: V8SubjectSession,
    q_a: str,
    a_a: str,
    q_b: str,
    a_b: str,
) -> float:
    qa = session.encode_text(q_a)
    aa = session.encode_text(a_a)
    qb = session.encode_text(q_b)
    ab = session.encode_text(a_b)
    with torch.no_grad():
        ra = session.model.read_evidence(session.state, qa, allowed_scopes={"public"})
        rb = session.model.read_evidence(session.state, qb, allowed_scopes={"public"})
        ta = session.model.cognitive.bus_to_cog(aa)
        tb = session.model.cognitive.bus_to_cog(ab)
        cos_aa = float(F.cosine_similarity(ra.unsqueeze(0), ta.unsqueeze(0)).item())
        cos_ab = float(F.cosine_similarity(ra.unsqueeze(0), tb.unsqueeze(0)).item())
        cos_bb = float(F.cosine_similarity(rb.unsqueeze(0), tb.unsqueeze(0)).item())
        cos_ba = float(F.cosine_similarity(rb.unsqueeze(0), ta.unsqueeze(0)).item())
    return 0.5 * ((cos_aa - cos_ab) + (cos_bb - cos_ba))


@torch.no_grad()
def _measure_mem_decode_ablation(
    session: V8SubjectSession, q_text: str, a_text: str
) -> dict[str, float]:
    q_bytes = list(q_text.encode("utf-8"))
    a_bytes = list(a_text.encode("utf-8"))
    goal_v = session.encode_text(q_text)
    dev = session.model.device

    def _score(allowed: set[str] | None) -> float:
        st = session.state.clone_detached()
        prev_b = q_bytes[-1]
        ces: list[float] = []
        for tgt_b in a_bytes:
            lg, nxt_expr = session.model.decode_next_byte_logits(
                st, prev_b, goal_v, allowed_scopes=allowed
            )
            st.expr_state = nxt_expr
            ces.append(
                float(
                    F.cross_entropy(
                        lg.unsqueeze(0), torch.tensor([int(tgt_b)], device=dev, dtype=torch.long)
                    ).item()
                )
            )
            prev_b = tgt_b
        return sum(ces) / max(1, len(ces))

    ce_on = _score({"public"})
    ce_lesion = _score(set())
    return {
        "ce_with_mem": round(ce_on, 6),
        "ce_lesioned_mem": round(ce_lesion, 6),
        "abs_diff": round(abs(ce_lesion - ce_on), 6),
    }


def run_verification(
    *,
    ckpt_path: Path | None,
    val_bin: Path | None,
    tiny_smoke: bool,
    steps: int,
    lr: float,
    threads: int,
    max_retention_bpb_increase: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if threads > 0:
        torch.set_num_threads(threads)

    if tiny_smoke:
        model = _build_tiny_model()
        source_label = "tiny_smoke"
        eff_lr = max(lr, 3e-3)
        eff_seq = 64
        eff_ret_tol = max(max_retention_bpb_increase, 5.0)
        min_gain = 0.05
        cum_tol = 6.0
        unlearn_gain_floor = 0.1
    else:
        assert ckpt_path is not None and ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")
        source_label = str(ckpt_path)
        eff_lr = float(lr)
        eff_seq = 128
        eff_ret_tol = float(max_retention_bpb_increase)
        min_gain = 0.5
        cum_tol = 0.06
        unlearn_gain_floor = 1.0

    model.eval()
    anchors = _load_anchor_batches(
        val_bin if not tiny_smoke else None, n_batches=8, seq_len=eff_seq, offset_bytes=0
    )
    heldout_anchors = _load_anchor_batches(
        val_bin if not tiny_smoke else None,
        n_batches=8,
        seq_len=eff_seq,
        offset_bytes=16384,
    )
    session = V8SubjectSession(model, subject_id="taiji-v8-e2e-verify", default_sample_action=False)
    session.goal_tree.add_goal("verify_loop", "Verify V8 living experience accumulation")

    # Stage 1: hetero-associative Q->A + tool receipt + reject unverified self-gen + M_E margin
    f_ship = session.record_user_fact(
        record_id="fact_ship",
        raw_text="问：Seed飞船的指挥官是谁？\n答：林远舟。\n",
        query_text="问：Seed飞船的指挥官是谁？\n",
        answer_text="答：林远舟。\n",
        topic_key="seed_commander",
    )
    f_lab = session.record_user_fact(
        record_id="fact_lab",
        raw_text="问：太极实验室位于哪座城市？\n答：杭州余杭区。\n",
        query_text="问：太极实验室位于哪座城市？\n",
        answer_text="答：杭州余杭区。\n",
        topic_key="taiji_lab_city",
    )
    f_tool = session.record_tool_receipt(
        record_id="tool_build",
        raw_text="问：上次核心校验返回码是多少？\n答：EXIT_OK_0。\n",
        query_text="问：上次核心校验返回码是多少？\n",
        answer_text="答：EXIT_OK_0。\n",
        tool_id="local_ci",
        reward=1.0,
        verified_correct=True,
        goal_id="verify_loop",
    )
    bad_self = session.record_experience(
        record_id="bad_self_gen",
        source_kind="model_generation",
        raw_text="问：随便猜一个答案？\n答：我猜是火星。\n",
        verified=True,
        verifier_receipt_id="",
    )
    fast_margin = _measure_fast_mem_margin(
        session,
        "问：Seed飞船的指挥官是谁？\n",
        "答：林远舟。\n",
        "问：太极实验室位于哪座城市？\n",
        "答：杭州余杭区。\n",
    )
    stage1_ok = bool(
        f_ship.get("admitted")
        and f_lab.get("admitted")
        and f_tool.get("admitted")
        and not bad_self.get("admitted")
        and bad_self.get("reason") == "unverified_self_generated_forbidden"
        and fast_margin > 0.0
    )

    # Stage 2: correction, conflict separation, transitive revoke, full delete
    session.record_user_fact(
        record_id="cfg_port_v1",
        raw_text="问：本地网关端口是多少？\n答：7070。\n",
        query_text="问：本地网关端口是多少？\n",
        answer_text="答：7070。\n",
        topic_key="gateway_port",
        save_derived_conclusion=True,
    )
    session.record_user_correction(
        record_id="cfg_port_v2",
        supersedes_record_id="cfg_port_v1",
        raw_text="问：本地网关端口是多少？\n答：8088。\n",
        query_text="问：本地网关端口是多少？\n",
        answer_text="答：8088。\n",
        topic_key="gateway_port",
    )
    session.record_user_fact(
        record_id="conf_a",
        raw_text="问：主节点状态如何？\n答：在线。\n",
        query_text="问：主节点状态如何？\n",
        answer_text="答：在线。\n",
        topic_key="primary_status",
        source_id="probe_a",
    )
    session.record_user_fact(
        record_id="conf_b",
        raw_text="问：主节点状态如何？\n答：维护中。\n",
        query_text="问：主节点状态如何？\n",
        answer_text="答：维护中。\n",
        topic_key="primary_status",
        source_id="probe_b",
    )
    conflict_recall = session.query_knowledge("主节点状态如何")

    session.record_user_fact(
        record_id="rev_root",
        raw_text="旧缓存路由为legacy-cache-1。",
        topic_key="legacy_cache",
        save_derived_conclusion=True,
    )
    session.record_user_fact(
        record_id="rev_child",
        raw_text="依赖legacy-cache-1的配置项。",
        topic_key="legacy_cache_dep",
        dependencies=("rev_root",),
    )
    rev_info = session.revoke_or_delete_knowledge(action="revoke", record_id="rev_root")

    session.record_user_fact(
        record_id="del_secret",
        raw_text="一次性测试口令SECRET-4821。",
        topic_key="one_time_secret",
    )
    del_info = session.revoke_or_delete_knowledge(action="delete", record_id="del_secret")
    del_rec = session.experience_ledger.records["del_secret"]
    stage2_ok = bool(
        session.experience_ledger.records["cfg_port_v1"].status == "superseded"
        and conflict_recall.has_conflict
        and len(conflict_recall.support_sets) == 2
        and "rev_child" in rev_info["ledger"]["revoked_ids"]
        and session.experience_ledger.records["rev_child"].status == "revoked"
        and del_rec.status == "deleted"
        and del_rec.raw_text == ""
        and del_rec.raw_bytes == b""
        and "del_secret" in del_info["ledger"]["deleted_ids"]
        and all(c.record_id != "del_secret" for c in session.state.contributions)
    )

    # Stage 3: atomic save_session / load_session round-trip parity
    with tempfile.TemporaryDirectory() as td:
        snap_path = Path(td) / "v8_e2e_session.pt"
        session.save_session(snap_path)
        reloaded = V8SubjectSession.load_session(snap_path, device="cpu")
        probe_x = anchors[0][:, : min(32, anchors[0].shape[1])]
        with torch.no_grad():
            max_diff = float(
                (
                    session.model.forward_stage1_byte_lm(probe_x)
                    - reloaded.model.forward_stage1_byte_lm(probe_x)
                )
                .abs()
                .max()
                .item()
            )
    stage3_ok = bool(
        max_diff <= 1e-6
        and reloaded.state.event_seq == session.state.event_seq
        and set(reloaded.experience_ledger.records.keys())
        == set(session.experience_ledger.records.keys())
    )

    # Stage 4: retention gate rollback negative test (bit-exact unchanged weights)
    weights_before = {k: v.clone() for k, v in session.model.state_dict().items()}
    rb_report = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=heldout_anchors,
        config=V8ConsolidationConfig(
            steps=min(4, max(1, steps)),
            lr=eff_lr,
            early_stop_ce=0.0,
            max_retention_bpb_increase=-100.0,
        ),
    )
    weights_exact = all(
        torch.equal(v, weights_before[k]) for k, v in session.model.state_dict().items()
    )
    stage4_ok = bool(
        not rb_report.committed
        and rb_report.status == "rejected_retention_breach"
        and weights_exact
    )

    # Stage 5: conflict resolution + source credibility calibration
    res_conf = session.resolve_conflict(
        topic_key="primary_status",
        winning_record_id="conf_a",
        verifier_receipt_id="vr_primary_online",
        losing_action="supersede",
    )
    stage5_ok = bool(
        res_conf.get("resolved")
        and session.source_credibility.get("probe_a", 0.5) > 0.5
        and session.source_credibility.get("probe_b", 0.5) < 0.5
        and session.experience_ledger.records["conf_b"].status == "superseded"
    )

    # Stage 6: Round-1 consolidation (with live_mem_decode_weight wake-up) + causal M_E ablation
    heldout_before_bpb = _eval_anchor_bpb(session.model, heldout_anchors)
    consol_cfg = V8ConsolidationConfig(
        steps=steps,
        lr=eff_lr,
        retention_weight=4.0,
        param_anchor_weight=2.0,
        old_fact_weight=1.0,
        live_mem_decode_weight=0.25 if not tiny_smoke else 0.1,
        early_stop_ce=0.25 if not tiny_smoke else 0.0,
        experience_lang_weight=1.0,
        experience_mem_weight=0.5,
        max_retention_bpb_increase=eff_ret_tol,
        max_old_fact_bpb_increase=max(0.05, eff_ret_tol),
        min_new_fact_bpb_gain=min_gain,
    )
    r1_report = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=heldout_anchors,
        config=consol_cfg,
    )
    r1_ids = list(r1_report.consolidated_record_ids)
    # Causal fast-memory ablation on a brand-new unseen fact (0 weight updates!)
    session.record_user_fact(
        record_id="unseen_mem_probe",
        raw_text="问：新实验舱温度是多少？\n答：二十三度。\n",
        query_text="问：新实验舱温度是多少？\n",
        answer_text="答：二十三度。\n",
        topic_key="cabin_temp",
    )
    ablation = _measure_mem_decode_ablation(
        session, "问：新实验舱温度是多少？\n", "答：二十三度。\n"
    )
    # Remove the probe before unlearning stage so it doesn't interfere with counts
    session.revoke_or_delete_knowledge(action="delete", record_id="unseen_mem_probe")
    forbidden_in_r1 = set(r1_ids) & {
        "bad_self_gen",
        "cfg_port_v1",
        "conf_b",
        "rev_root",
        "rev_child",
        "del_secret",
    }
    stage6_ok = bool(
        r1_report.committed
        and "conf_a" in r1_ids
        and not forbidden_in_r1
        and r1_report.after_enc_rev > r1_report.before_enc_rev
        and r1_report.new_fact_bpb_gain is not None
        and r1_report.new_fact_bpb_gain >= min_gain
        and r1_report.anchor_bpb_delta is not None
        and r1_report.anchor_bpb_delta <= eff_ret_tol
        and ablation["abs_diff"] > 0.0
    )

    # Stage 7: Post-consolidation exact unlearning of `fact_ship`
    session.revoke_or_delete_knowledge(action="revoke", record_id="fact_ship")
    u_report = session.unlearn_revoked_knowledge(
        retention_byte_batches=anchors,
        eval_retention_batches=heldout_anchors,
        config=consol_cfg,
    )
    tainted_revert = (
        0.0
        if (u_report.before_tainted_bpb is None or u_report.after_tainted_bpb is None)
        else (u_report.after_tainted_bpb - u_report.before_tainted_bpb)
    )
    stage7_ok = bool(
        u_report.committed
        and u_report.exact_unlearning
        and u_report.status == "committed_exact_replay"
        and "fact_ship" not in session.state.param_unlearning_required
        and tainted_revert >= unlearn_gain_floor
        and (u_report.anchor_bpb_delta is None or u_report.anchor_bpb_delta <= eff_ret_tol)
    )

    # Stage 8: V8LivingController natural-language autonomous lifecycle
    ctrl = V8LivingController(
        session,
        config=V8LivingControllerConfig(
            consolidation_trigger_count=2,
            max_new_bytes=32,
            default_consolidation=consol_cfg,
        ),
    )
    c_bad = ctrl.ingest_interaction("我随便猜一个值。", source_kind="model_generation")
    c_t1 = ctrl.ingest_interaction("记住：中继轨道是同步轨道。", record_id="ctrl_orbit_1")
    c_c1 = ctrl.ingest_interaction("不对，中继轨道改成低地球轨道。", record_id="ctrl_orbit_2")
    c_t2 = ctrl.ingest_interaction("记住：备份节点位于北京。", record_id="ctrl_bak")
    c_idle = ctrl.tick_idle(
        dt=1.0,
        retention_byte_batches=anchors,
        eval_retention_batches=heldout_anchors,
        consolidation_config=consol_cfg,
    )
    c_rev = ctrl.ingest_interaction("撤回：ctrl_bak")
    c_unlearn = ctrl.tick_idle(
        dt=1.0,
        retention_byte_batches=anchors,
        eval_retention_batches=heldout_anchors,
        consolidation_config=consol_cfg,
    )
    stage8_ok = bool(
        not c_bad.admitted
        and c_t1.admitted
        and c_c1.admitted
        and c_c1.intent == "correction"
        and session.experience_ledger.records["ctrl_orbit_1"].status == "superseded"
        and c_t2.admitted
        and c_idle.subaction == "consolidate"
        and c_idle.consolidation_report is not None
        and c_idle.consolidation_report.committed
        and c_rev.admitted
        and c_unlearn.subaction == "unlearn"
        and c_unlearn.unlearning_report is not None
        and c_unlearn.unlearning_report.committed
        and c_unlearn.unlearning_report.exact_unlearning
    )

    # Stage 9: 4-round cumulative long-horizon consolidation stress test
    stress_rounds: list[dict[str, Any]] = []
    stress_base_bpb = _eval_anchor_bpb(session.model, heldout_anchors)
    stress_facts = [
        ("stress_r1", "问：核心协议版本是？\n", "答：V8.4。\n", "proto_ver"),
        ("stress_r2", "问：主存储卷名称是？\n", "答：太极一号。\n", "vol_name"),
        ("stress_r3", "问：校验周期是多久？\n", "答：十五分钟。\n", "check_period"),
        ("stress_r4", "问：默认告警通道是？\n", "答：本地终端。\n", "alert_chan"),
    ]
    stress_all_committed = True
    for rid, q_t, a_t, t_k in stress_facts:
        session.record_user_fact(
            record_id=rid,
            raw_text=f"{q_t}{a_t}",
            query_text=q_t,
            answer_text=a_t,
            topic_key=t_k,
        )
        sr = session.run_consolidation(
            retention_byte_batches=anchors,
            eval_retention_batches=heldout_anchors,
            config=consol_cfg,
        )
        stress_all_committed = stress_all_committed and sr.committed
        stress_rounds.append(
            {
                "record_id": rid,
                "committed": sr.committed,
                "steps_run": sr.steps_run,
                "anchor_delta": (
                    None if sr.anchor_bpb_delta is None else round(sr.anchor_bpb_delta, 4)
                ),
                "old_fact_delta": (
                    None if sr.old_fact_bpb_delta is None else round(sr.old_fact_bpb_delta, 4)
                ),
                "new_fact_gain": (
                    None if sr.new_fact_bpb_gain is None else round(sr.new_fact_bpb_gain, 4)
                ),
            }
        )
    stress_end_bpb = _eval_anchor_bpb(session.model, heldout_anchors)
    cum_stress_delta = (
        None
        if (stress_base_bpb is None or stress_end_bpb is None)
        else stress_end_bpb - stress_base_bpb
    )
    total_heldout_delta = (
        None
        if (heldout_before_bpb is None or stress_end_bpb is None)
        else stress_end_bpb - heldout_before_bpb
    )
    stage9_ok = bool(
        stress_all_committed and cum_stress_delta is not None and cum_stress_delta <= cum_tol
    )

    overall_pass = bool(
        stage1_ok
        and stage2_ok
        and stage3_ok
        and stage4_ok
        and stage5_ok
        and stage6_ok
        and stage7_ok
        and stage8_ok
        and stage9_ok
    )
    return {
        "overall_pass": overall_pass,
        "source": source_label,
        "params": model.count_parameters(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stages": {
            "stage1_online_admission_and_recall": {
                "pass": stage1_ok,
                "fast_mem_margin": round(fast_margin, 4),
                "self_gen_rejected_reason": bad_self.get("reason"),
            },
            "stage2_correction_conflict_revoke_delete": {
                "pass": stage2_ok,
                "has_conflict": conflict_recall.has_conflict,
                "n_support_sets": len(conflict_recall.support_sets),
                "revoked_ids": rev_info["ledger"]["revoked_ids"],
                "deleted_ids": del_info["ledger"]["deleted_ids"],
            },
            "stage3_session_persistence": {
                "pass": stage3_ok,
                "max_logit_diff": max_diff,
            },
            "stage4_retention_rollback": {
                "pass": stage4_ok,
                "status": rb_report.status,
                "weights_bit_exact": weights_exact,
            },
            "stage5_conflict_resolution": {
                "pass": stage5_ok,
                "resolved": res_conf.get("resolved"),
                "cred_probe_a": session.source_credibility.get("probe_a"),
                "cred_probe_b": session.source_credibility.get("probe_b"),
            },
            "stage6_round1_consolidation_and_mem_ablation": {
                "pass": stage6_ok,
                "report": r1_report.to_dict(),
                "causal_mem_ablation": ablation,
            },
            "stage7_post_consolidation_exact_unlearning": {
                "pass": stage7_ok,
                "tainted_bpb_revert": round(tainted_revert, 4),
                "report": u_report.to_dict(),
            },
            "stage8_living_controller_lifecycle": {
                "pass": stage8_ok,
                "self_gen_admitted": c_bad.admitted,
                "correction_intent": c_c1.intent,
                "idle_consolidation_committed": (
                    False
                    if c_idle.consolidation_report is None
                    else c_idle.consolidation_report.committed
                ),
                "idle_consolidation_status": (
                    None
                    if c_idle.consolidation_report is None
                    else c_idle.consolidation_report.status
                ),
                "idle_consolidation_reason": (
                    ""
                    if c_idle.consolidation_report is None
                    else c_idle.consolidation_report.reason
                ),
                "idle_anchor_bpb_delta": (
                    None
                    if (
                        c_idle.consolidation_report is None
                        or c_idle.consolidation_report.anchor_bpb_delta is None
                    )
                    else round(c_idle.consolidation_report.anchor_bpb_delta, 4)
                ),
                "idle_old_fact_bpb_delta": (
                    None
                    if (
                        c_idle.consolidation_report is None
                        or c_idle.consolidation_report.old_fact_bpb_delta is None
                    )
                    else round(c_idle.consolidation_report.old_fact_bpb_delta, 4)
                ),
                "idle_unlearn_exact": (
                    False
                    if c_unlearn.unlearning_report is None
                    else c_unlearn.unlearning_report.exact_unlearning
                ),
                "idle_unlearn_status": (
                    None
                    if c_unlearn.unlearning_report is None
                    else c_unlearn.unlearning_report.status
                ),
                "idle_unlearn_reason": (
                    ""
                    if c_unlearn.unlearning_report is None
                    else c_unlearn.unlearning_report.reason
                ),
            },
            "stage9_four_round_stress": {
                "pass": stage9_ok,
                "stress_base_bpb": None if stress_base_bpb is None else round(stress_base_bpb, 4),
                "stress_end_bpb": None if stress_end_bpb is None else round(stress_end_bpb, 4),
                "cum_stress_delta": (
                    None if cum_stress_delta is None else round(cum_stress_delta, 4)
                ),
                "total_heldout_delta_from_init": (
                    None if total_heldout_delta is None else round(total_heldout_delta, 4)
                ),
                "rounds": stress_rounds,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="9-stage end-to-end verification of Taiji V8 living experience system"
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("data/v8_stage1_l4_v10/best_v8.pt"),
    )
    parser.add_argument(
        "--val-bin",
        type=Path,
        default=Path("data/colab_l4_bundle_v10/val_v10_curriculum_zh.bin"),
    )
    parser.add_argument("--tiny-smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-retention-bpb-increase", type=float, default=0.03)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = run_verification(
        ckpt_path=args.ckpt,
        val_bin=args.val_bin,
        tiny_smoke=bool(args.tiny_smoke),
        steps=int(args.steps),
        lr=float(args.lr),
        threads=int(args.threads),
        max_retention_bpb_increase=float(args.max_retention_bpb_increase),
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if result["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
