"""Tests for hetero-associative M_E, conflict resolution, unlearning, and V8LivingController."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from taiji.v8 import (
    TaijiEventGraphV8,
    V7GraphConfig,
    V8ConsolidationConfig,
    V8LivingController,
    V8LivingControllerConfig,
    V8SubjectSession,
)


def _tiny_cfg(**overrides: object) -> V7GraphConfig:
    base: dict[str, object] = {
        "n_groups": 2,
        "d_model": 64,
        "head_dim": 32,
        "d_cog": 32,
        "u_per_group": 12,
        "rec_rank": 8,
        "n_serial_stages": 1,
        "n_expr_layers": 1,
        "n_evidence_heads": 2,
        "mem_k": 16,
        "mem_v": 16,
        "p_drives": 5,
        "work_buffer_cap": 8,
        "patch_size": 4,
        "expr_recurrence": "gated_deltanet",
    }
    base.update(overrides)
    return V7GraphConfig(**base)  # type: ignore[arg-type]


def _tiny_session(seed: int = 101) -> V8SubjectSession:
    torch.manual_seed(seed)
    return V8SubjectSession(
        TaijiEventGraphV8(_tiny_cfg()), subject_id="test-living-v8", default_sample_action=False
    )


def _utf8_anchors(n: int = 2) -> list[torch.Tensor]:
    texts = [
        "问：天气如何？\n答：晴朗。\n",
        "问：会议在几楼？\n答：四楼。\n",
    ]
    return [torch.tensor(list(t.encode("utf-8")), dtype=torch.long).unsqueeze(0) for t in texts[:n]]


def test_hetero_associative_me_and_live_mem_decode_gradient_flow() -> None:
    session = _tiny_session(seed=7)
    res = session.record_user_fact(
        record_id="qa_1",
        raw_text="问：主城叫什么？\n答：晨曦城。\n",
        query_text="问：主城叫什么？\n",
        answer_text="答：晨曦城。\n",
        topic_key="main_city",
    )
    assert res["admitted"] is True
    contrib = next(c for c in session.state.contributions if c.record_id == "qa_1")
    assert contrib.raw_bytes == "问：主城叫什么？\n".encode()
    assert contrib.value_bytes == "答：晨曦城。\n".encode()
    assert contrib.value_vec is not None

    # Mutating text_organ must re-encode BOTH raw_vec and value_vec on migrate_enc_rev_
    old_val_vec = contrib.value_vec.clone()
    with torch.no_grad():
        session.model.text_organ.byte_emb.weight.add_(0.05)
    migrated, mig_info = session.model.migrate_enc_rev_(session.state, bump_if_changed=True)
    assert mig_info["bumped"] is True
    contrib_after = next(c for c in migrated.contributions if c.record_id == "qa_1")
    assert contrib_after.value_vec is not None
    assert not torch.allclose(old_val_vec, contrib_after.value_vec)

    # Full delete must wipe value_bytes and value_vec
    session.revoke_or_delete_knowledge(action="delete", record_id="qa_1")
    assert all(c.record_id != "qa_1" for c in session.state.contributions)

    # Differentiable hetero-associative read -> mem_up -> expr_plane gradient flow
    # Step A: on zero-init mem_up, gradient reaches mem_up immediately (waking it up)
    m = session.model
    m.zero_grad()
    q_b = torch.tensor(list("问：主城叫什么？\n".encode()), dtype=torch.long)
    a_b = torch.tensor(list("答：晨曦城。\n".encode()), dtype=torch.long)
    q_v = m.text_organ.encode_bytes(q_b)
    a_v = m.text_organ.encode_bytes(a_b)
    mem_cog = m.differentiable_evidence_read([q_v], q_v, value_vecs=[a_v], confidences=[1.0])
    tmp_st = m.init_state(subject_id="grad-probe")
    logits, _ = m.decode_next_byte_logits(tmp_st, int(q_b[-1]), q_v, override_mem_cog=mem_cog)
    loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([int(a_b[0])], dtype=torch.long))
    loss.backward()
    assert m.cognitive.mem_up.weight.grad is not None
    assert float(m.cognitive.mem_up.weight.grad.abs().sum().item()) > 0.0

    # Step B: once mem_up is non-zero (post-wakeup), gradients flow back into V_heads & K_heads
    with torch.no_grad():
        m.cognitive.mem_up.weight.add_(0.01)
    m.zero_grad()
    q_v2 = m.text_organ.encode_bytes(q_b)
    a_v2 = m.text_organ.encode_bytes(a_b)
    mem_cog2 = m.differentiable_evidence_read([q_v2], q_v2, value_vecs=[a_v2], confidences=[1.0])
    logits2, _ = m.decode_next_byte_logits(tmp_st, int(q_b[-1]), q_v2, override_mem_cog=mem_cog2)
    loss2 = F.cross_entropy(logits2.unsqueeze(0), torch.tensor([int(a_b[0])], dtype=torch.long))
    loss2.backward()
    assert m.cognitive.V_heads[0].weight.grad is not None
    assert float(m.cognitive.V_heads[0].weight.grad.abs().sum().item()) > 0.0
    assert m.cognitive.K_heads[0].weight.grad is not None
    assert float(m.cognitive.K_heads[0].weight.grad.abs().sum().item()) > 0.0


def test_conflict_resolution_and_credibility_reweighting() -> None:
    session = _tiny_session(seed=11)
    session.record_user_fact(
        record_id="c_win",
        raw_text="问：节点模式？\n答：主备。\n",
        query_text="问：节点模式？\n",
        answer_text="答：主备。\n",
        topic_key="node_mode",
        source_id="sensor_ok",
    )
    session.record_user_fact(
        record_id="c_lose",
        raw_text="问：节点模式？\n答：单机。\n",
        query_text="问：节点模式？\n",
        answer_text="答：单机。\n",
        topic_key="node_mode",
        source_id="sensor_bad",
    )
    # Conflict blocks both from consolidation before adjudication
    pre_batch = session.experience_ledger.select_consolidation_batch()
    assert pre_batch["excluded_audit"]["unresolved_conflict"] == 2
    assert len(pre_batch["new_records"]) == 0

    res = session.resolve_conflict(
        topic_key="node_mode",
        winning_record_id="c_win",
        verifier_receipt_id="vr_node_mode_1",
        losing_action="supersede",
    )
    assert res["resolved"] is True
    assert session.source_credibility["sensor_ok"] > 0.5
    assert session.source_credibility["sensor_bad"] < 0.5
    assert session.experience_ledger.records["c_lose"].status == "superseded"
    assert session.experience_ledger.records["c_lose"].superseded_by == "c_win"

    # Winner is now unblocked for consolidation
    post_batch = session.experience_ledger.select_consolidation_batch()
    assert post_batch["excluded_audit"]["unresolved_conflict"] == 0
    assert [r.record_id for r in post_batch["new_records"]] == ["c_win"]


def test_post_consolidation_exact_unlearning_and_approximate_fallback() -> None:
    session = _tiny_session(seed=13)
    anchors = _utf8_anchors(2)
    session.record_user_fact(
        record_id="f_keep",
        raw_text="问：项目名是什么？\n答：太极八号。\n",
        query_text="问：项目名是什么？\n",
        answer_text="答：太极八号。\n",
        topic_key="proj_name",
    )
    session.record_user_fact(
        record_id="f_drop",
        raw_text="问：临时暗号是什么？\n答：蓝鲸九号。\n",
        query_text="问：临时暗号是什么？\n",
        answer_text="答：蓝鲸九号。\n",
        topic_key="temp_code",
    )
    session.record_user_fact(
        record_id="f_tmp_unconsolidated",
        raw_text="问：未巩固记录？\n答：临时。\n",
        query_text="问：未巩固记录？\n",
        answer_text="答：临时。\n",
        topic_key="tmp_unconsol",
    )
    del_tmp = session.revoke_or_delete_knowledge(action="delete", record_id="f_tmp_unconsolidated")
    assert del_tmp["param_unlearning_queued"] == []
    assert "f_tmp_unconsolidated" not in session.state.param_unlearning_required

    init_weights = {k: v.detach().cpu().clone() for k, v in session.model.state_dict().items()}
    rep = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=anchors,
        config=V8ConsolidationConfig(
            steps=14,
            lr=3e-3,
            retention_weight=2.0,
            param_anchor_weight=1.0,
            live_mem_decode_weight=0.1,
            early_stop_ce=0.0,
            max_retention_bpb_increase=5.0,
            min_new_fact_bpb_gain=0.1,
        ),
    )
    assert rep.committed is True, rep.reason
    assert len(session.rollback_anchors) == 1
    anc_sd = session.rollback_anchors[0]["capsule"]["state_dict"]
    assert all(torch.equal(anc_sd[k], init_weights[k]) for k in init_weights)

    # Revoke already-consolidated f_drop -> queued for param unlearning
    rev = session.revoke_or_delete_knowledge(action="revoke", record_id="f_drop")
    assert "f_drop" in rev["param_unlearning_queued"]
    assert "f_drop" in session.state.param_unlearning_required

    # Path A: exact rollback-anchor replay
    u_exact = session.unlearn_revoked_knowledge(
        retention_byte_batches=anchors,
        eval_retention_batches=anchors,
        config=V8ConsolidationConfig(
            steps=14,
            lr=3e-3,
            retention_weight=2.0,
            param_anchor_weight=1.0,
            early_stop_ce=0.0,
            max_retention_bpb_increase=5.0,
        ),
    )
    assert u_exact.committed is True, u_exact.reason
    assert u_exact.status == "committed_exact_replay"
    assert u_exact.exact_unlearning is True
    assert u_exact.replayed_valid_ids == ["f_keep"]
    assert "f_drop" not in session.state.param_unlearning_required
    assert len(session.rollback_anchors) == 1
    assert session.rollback_anchors[0]["committed_record_ids"] == ["f_keep"]
    assert u_exact.before_tainted_bpb is not None and u_exact.after_tainted_bpb is not None
    assert u_exact.after_tainted_bpb > u_exact.before_tainted_bpb

    # Path B: approximate fallback when no clean rollback anchor exists
    session.rollback_anchors.clear()
    rev2 = session.revoke_or_delete_knowledge(action="revoke", record_id="f_keep")
    assert "f_keep" in rev2["param_unlearning_queued"]
    u_approx = session.unlearn_revoked_knowledge(
        retention_byte_batches=anchors,
        eval_retention_batches=anchors,
        config=V8ConsolidationConfig(
            steps=8,
            lr=3e-3,
            retention_weight=2.0,
            param_anchor_weight=1.0,
            max_retention_bpb_increase=5.0,
        ),
    )
    assert u_approx.committed is True, u_approx.reason
    assert u_approx.status == "committed_approximate_unlearn"
    assert u_approx.exact_unlearning is False
    assert "f_keep" not in session.state.param_unlearning_required


def test_entity_slot_binding_and_memory_grounded_generation() -> None:
    session = _tiny_session(seed=17)
    slots_before = None if session.state.obj_slots is None else session.state.obj_slots.clone()
    session.record_user_fact(
        record_id="cup_1",
        raw_text="问：红杯子在哪？\n答：桌上。\n",
        query_text="问：红杯子在哪？\n",
        answer_text="答：桌上。\n",
        topic_key="red_cup",
        source_id="eye_1",
    )
    assert session.state.obj_slots is not None
    if slots_before is not None:
        assert not torch.allclose(slots_before, session.state.obj_slots)

    # Conflicting claim -> grounded generation abstains for verification
    session.record_user_fact(
        record_id="cup_2",
        raw_text="问：红杯子在哪？\n答：柜子里。\n",
        query_text="问：红杯子在哪？\n",
        answer_text="答：柜子里。\n",
        topic_key="red_cup",
        source_id="eye_2",
    )
    resp = session.generate_response("红杯子在哪", max_new_bytes=16, ground_with_knowledge=True)
    assert resp["abstained_for_verification"] is True
    assert resp["has_conflict"] is True
    assert resp["text"] == ""
    assert resp["verification_prompt"]

    # Causal memory lesion bypasses conflict abstention and zeroes M_E
    lesioned = session.generate_response(
        "红杯子在哪", max_new_bytes=8, ground_with_knowledge=True, lesion_memory=True
    )
    assert lesioned["abstained_for_verification"] is False


def test_living_controller_autonomous_lifecycle() -> None:
    session = _tiny_session(seed=29)
    anchors = _utf8_anchors(2)
    ctrl = V8LivingController(
        session,
        config=V8LivingControllerConfig(
            consolidation_trigger_count=2,
            max_new_bytes=16,
            default_consolidation=V8ConsolidationConfig(
                steps=12,
                lr=3e-3,
                retention_weight=2.0,
                param_anchor_weight=1.0,
                live_mem_decode_weight=0.1,
                early_stop_ce=0.0,
                max_retention_bpb_increase=5.0,
                min_new_fact_bpb_gain=0.1,
            ),
        ),
    )

    # Unverified self-generation is refused
    bad = ctrl.ingest_interaction("我猜答案是火星。", source_kind="model_generation")
    assert bad.admitted is False
    assert bad.subaction == "reject"

    # Natural teaching + automatic correction
    o1 = ctrl.ingest_interaction("记住：默认端口是8080。", record_id="port_1")
    assert o1.intent == "teach" and o1.admitted is True
    o2 = ctrl.ingest_interaction("不对，默认端口改成9090。", record_id="port_2")
    assert o2.intent == "correction" and o2.admitted is True
    assert session.experience_ledger.records["port_1"].status == "superseded"

    # Teach second fact to reach consolidation trigger count = 2
    o3 = ctrl.ingest_interaction("记住：舰长是林远舟。", record_id="cap_1")
    assert o3.admitted is True

    # Idle tick autonomously dispatches consolidation
    idle_c = ctrl.tick_idle(dt=1.0, retention_byte_batches=anchors, eval_retention_batches=anchors)
    assert idle_c.chosen_option == "consolidate"
    assert idle_c.subaction == "consolidate"
    assert idle_c.consolidation_report is not None
    assert idle_c.consolidation_report.committed is True

    # Post-consolidation revoke -> idle tick autonomously dispatches unlearning
    o_rev = ctrl.ingest_interaction("撤回：cap_1")
    assert o_rev.intent == "revoke" and o_rev.admitted is True
    idle_u = ctrl.tick_idle(dt=1.0, retention_byte_batches=anchors, eval_retention_batches=anchors)
    assert idle_u.subaction == "unlearn"
    assert idle_u.unlearning_report is not None
    assert idle_u.unlearning_report.committed is True
    assert idle_u.unlearning_report.exact_unlearning is True

    # Conflicting natural claims -> query triggers autonomous verify abstention
    ctrl.ingest_interaction("记住：灯色是红色。", record_id="lamp_r", source_id="s1")
    ctrl.ingest_interaction("记住：灯色是绿色。", record_id="lamp_g", source_id="s2")
    q_conf = ctrl.ingest_interaction("灯色是什么？")
    assert q_conf.abstained_for_verification is True
    assert q_conf.chosen_option == "verify"
