"""Unit & integration tests for the Taiji V8 self-accumulating experience closed loop."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from taiji.v8 import (
    FORBIDDEN_UNVERIFIED_SOURCES,
    TaijiEventGraphV8,
    V7GraphConfig,
    V8ConsolidationConfig,
    V8SubjectSession,
)
from taiji.v8.consolidation import _eval_records_slow_bpb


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


def _tiny_session(seed: int = 17) -> V8SubjectSession:
    torch.manual_seed(seed)
    model = TaijiEventGraphV8(_tiny_cfg())
    return V8SubjectSession(model, subject_id="test-v8-subject", default_sample_action=False)


def _retention_batches(n: int = 2, length: int = 32, seed: int = 29) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (1, length), generator=gen, dtype=torch.long) for _ in range(n)]


# 1. encoder_param_digest bus-growth invariance + text_organ enc_rev bump + raw_bytes re-encoding
def test_encoder_digest_bus_growth_invariant_and_text_organ_reencode() -> None:
    session = _tiny_session(seed=3)
    res = session.record_user_fact(
        record_id="f_enc",
        raw_text="北京是中国的首都。",
        query_text="问：中国的首都是哪里？\n",
        answer_text="答：北京。\n",
        topic_key="capital_cn",
    )
    assert res["admitted"] is True
    assert any(
        c.raw_bytes == "问：中国的首都是哪里？\n".encode() for c in session.state.contributions
    )
    assert any(c.value_bytes == "答：北京。\n".encode() for c in session.state.contributions)

    dig_before = session.model.encoder_param_digest()
    session.model.grow_bus_dim_neutral_(32, seed=41)
    session.align_after_bus_growth_(32)
    assert session.model.encoder_param_digest() == dig_before

    # Mutate text_organ -> encoder_param_digest MUST change and migrate_enc_rev_ must re-encode
    old_rev = session.state.enc_rev
    old_vec = next(c.raw_vec.clone() for c in session.state.contributions if c.raw_vec is not None)
    with torch.no_grad():
        session.model.text_organ.byte_emb.weight.add_(0.05)
    assert session.model.encoder_param_digest() != dig_before
    migrated_state, mig_info = session.model.migrate_enc_rev_(session.state, bump_if_changed=True)
    assert mig_info["bumped"] is True
    assert migrated_state.enc_rev == old_rev + 1
    assert mig_info["reencoded"] >= 1
    new_vec = next(c.raw_vec for c in migrated_state.contributions if c.raw_vec is not None)
    assert not torch.allclose(old_vec, new_vec)


# 2. V8SubjectSession save/load round-trip + full 6-axis topology alignment
def test_v8_session_persistence_and_six_axis_alignment(tmp_path: Path) -> None:
    session = _tiny_session(seed=5)
    session.goal_tree.add_goal("g1", "learn user facts")
    session.record_user_fact(
        record_id="f1",
        raw_text="太极实验代号是TJ-900。",
        query_text="问：实验代号是什么？\n",
        answer_text="答：TJ-900。\n",
        topic_key="code_name",
        save_derived_conclusion=True,
    )
    session.record_tool_receipt(
        record_id="t1",
        raw_text="工具回执：pytest 全绿。",
        tool_id="pytest_runner",
        reward=1.0,
        verified_correct=True,
        goal_id="g1",
    )
    assert session.goal_tree.goals["g1"].env_confirmed_done is True

    ckpt_path = tmp_path / "session.pt"
    session.save_session(ckpt_path)
    loaded = V8SubjectSession.load_session(ckpt_path, device="cpu")
    assert loaded.state.subject_id == session.state.subject_id
    assert loaded.state.event_seq == session.state.event_seq
    assert loaded.state.enc_rev == session.state.enc_rev
    assert set(loaded.experience_ledger.records.keys()) == {"f1", "t1"}
    assert loaded.source_credibility == session.source_credibility
    assert loaded.goal_tree.goals["g1"].env_confirmed_done is True
    assert len(loaded.conclusions.active_conclusions()) >= 1
    assert loaded.current_policy_chain().chain_id == session.current_policy_chain().chain_id

    # Check raw logits parity after reload
    xb = torch.randint(0, 256, (1, 16), dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(
            session.model.forward_stage1_byte_lm(xb),
            loaded.model.forward_stage1_byte_lm(xb),
            atol=1e-6,
        )

    # Full 6-axis alignment hooks on loaded session
    loaded.model.event_core.grow_unit_slots_(0, 2)
    loaded.align_after_unit_growth_(0, 2)
    assert loaded.state.z[0].shape[0] == 14

    loaded.model.grow_bus_dim_neutral_(32, seed=41)
    loaded.align_after_bus_growth_(32)
    assert loaded.state.h[0].shape[0] == 96

    loaded.model.grow_cog_dim_neutral_(8, seed=53)
    loaded.align_after_cog_growth_(8)
    assert loaded.state.w_work[0].shape[0] == 40

    loaded.model.grow_evidence_head_neutral_(delta_init=0.5)
    loaded.align_after_evidence_head_growth_(1)
    assert len(loaded.state.A) == 3

    loaded.model.grow_expr_layer_neutral_()
    loaded.align_after_expr_layer_growth_(1)
    loaded.align_after_expr_layer_pruning_(len(loaded.state.expr_state.layer_states) - 1)

    loaded.model.expand_window_neutral_(12)
    loaded.align_after_window_change_()
    loaded.model.shrink_window_exact_(6, min_cap=4)
    loaded.align_after_window_change_()
    assert len(loaded.state.event_h_history) <= 6


# 3. Strict admission boundary & repost suppression
def test_strict_experience_admission_boundary_and_repost() -> None:
    session = _tiny_session(seed=7)
    n_contrib_before = len(session.state.contributions)
    for bad_kind in sorted(FORBIDDEN_UNVERIFIED_SOURCES):
        out = session.record_experience(
            record_id=f"bad_{bad_kind}",
            source_kind=bad_kind,
            raw_text="模型自行猜测的内容。",
            verified=True,
            verifier_receipt_id="",
        )
        assert out["admitted"] is False
        assert out["reason"] == "unverified_self_generated_forbidden"
    assert len(session.state.contributions) == n_contrib_before
    assert len(session.experience_ledger.records) == 0

    # Disallowed unknown source refused
    unk = session.record_experience(
        record_id="bad_unk",
        source_kind="rumor_blog",
        raw_text="未知来源传闻。",
    )
    assert unk["admitted"] is False
    assert unk["reason"] == "disallowed_source_kind"

    # Externally verified WITH receipt ID IS allowed
    ext_ok = session.record_experience(
        record_id="verified_self",
        source_kind="model_generation",
        raw_text="经工具验证的推导。",
        verified=True,
        verifier_receipt_id="vr_001",
    )
    assert ext_ok["admitted"] is True

    # Valid fact + repost with identical content -> repost_suppressed, cred=0
    f1 = session.record_user_fact(
        record_id="orig_1",
        raw_text="火星有一颗卫星叫火卫一。",
        origin_source_id="src_a",
    )
    assert f1["admitted"] is True
    assert f1["repost_suppressed"] is False
    f2 = session.record_user_fact(
        record_id="repost_1",
        raw_text="火星有一颗卫星叫火卫一。",
        origin_source_id="src_a",
    )
    assert f2["admitted"] is True
    assert f2["repost_suppressed"] is True
    assert f2["effective_credibility"] == 0.0


# 4. Correction, conflict support sets, transitive revoke, full delete scrubbing
def test_correction_conflict_revoke_and_delete_scrub() -> None:
    session = _tiny_session(seed=11)
    session.record_user_fact(
        record_id="port_old",
        raw_text="服务端口是8000。",
        query_text="问：服务端口是多少？\n",
        answer_text="答：8000。\n",
        topic_key="svc_port",
        save_derived_conclusion=True,
    )
    session.record_user_correction(
        record_id="port_new",
        supersedes_record_id="port_old",
        raw_text="服务端口已改为9000。",
        query_text="问：服务端口是多少？\n",
        answer_text="答：9000。\n",
        topic_key="svc_port",
    )
    assert session.experience_ledger.records["port_old"].status == "superseded"
    assert session.experience_ledger.records["port_old"].superseded_by == "port_new"

    # Conflicting un-superseded sources on the same topic
    session.record_user_fact(
        record_id="color_a",
        raw_text="盒子A是红色的。",
        query_text="问：盒子A是什么颜色？\n",
        answer_text="答：红色。\n",
        topic_key="box_a_color",
        source_id="alice",
    )
    session.record_user_fact(
        record_id="color_b",
        raw_text="盒子A是蓝色的。",
        query_text="问：盒子A是什么颜色？\n",
        answer_text="答：蓝色。\n",
        topic_key="box_a_color",
        source_id="bob",
    )
    recall = session.query_knowledge("盒子A是什么颜色")
    assert recall.has_conflict is True
    assert recall.abstain_or_verify_recommended is True
    assert len(recall.support_sets) == 2
    for ss in recall.support_sets:
        assert not ({"color_a", "color_b"} <= set(ss["support_record_ids"]))

    # Transitive revoke invalidates dependent records and derived conclusions
    session.record_user_fact(
        record_id="base_fact",
        raw_text="数据库地址是db-secret.local。",
        topic_key="db_host",
        save_derived_conclusion=True,
    )
    session.record_user_fact(
        record_id="dep_fact",
        raw_text="连接池指向db-secret.local。",
        topic_key="db_pool",
        dependencies=("base_fact",),
    )
    rev_res = session.revoke_or_delete_knowledge(action="revoke", record_id="base_fact")
    assert "base_fact" in rev_res["ledger"]["revoked_ids"]
    assert "dep_fact" in rev_res["ledger"]["revoked_ids"]
    assert session.experience_ledger.records["dep_fact"].status == "revoked"
    assert all("base_fact" not in c.source_deps for c in session.conclusions.active_conclusions())

    # Full delete scrubs verbatim bytes, text, k/v/raw_vec, snapshots & replay log
    session.record_user_fact(
        record_id="secret_rec",
        raw_text="临时密钥TOKEN-XYZ-999。",
        topic_key="temp_secret",
    )
    del_res = session.revoke_or_delete_knowledge(action="delete", record_id="secret_rec")
    assert "secret_rec" in del_res["ledger"]["deleted_ids"]
    srec = session.experience_ledger.records["secret_rec"]
    assert srec.status == "deleted"
    assert srec.raw_text == ""
    assert srec.raw_bytes == b""
    assert srec.query_text == ""
    assert srec.answer_text == ""
    assert all(c.record_id != "secret_rec" for c in session.state.contributions)
    for _seq, _t, snap_st, _meta in session.snapshots:
        assert all(c.record_id != "secret_rec" for c in snap_st.contributions)
    for item in session.replay_log:
        if item["event_id"] == "secret_rec":
            assert item["kwargs"]["evidence_raw_bytes"] is None
            assert item["kwargs"]["evidence_raw_vec"] is None


# 5. Differentiable evidence read gradient flow
def test_differentiable_evidence_read_gradient_flow() -> None:
    session = _tiny_session(seed=13)
    m = session.model
    m.zero_grad()
    b0 = torch.tensor(list("甲是红色物体。".encode()), dtype=torch.long)
    b1 = torch.tensor(list("乙是蓝色物体。".encode()), dtype=torch.long)
    r0 = m.text_organ.encode_bytes(b0)
    r1 = m.text_organ.encode_bytes(b1)
    read0 = m.differentiable_evidence_read([r0, r1], r0, confidences=[1.0, 1.0])
    tgt0 = m.cognitive.bus_to_cog(r0).detach()
    loss = F.mse_loss(read0, tgt0)
    loss.backward()

    def _has_nonzero_grad(param: torch.nn.Parameter) -> bool:
        return param.grad is not None and float(param.grad.abs().sum().item()) > 0.0

    assert _has_nonzero_grad(m.text_organ.byte_emb.weight)
    assert _has_nonzero_grad(m.cognitive.e_down.weight)
    assert _has_nonzero_grad(m.cognitive.phi_enc.weight)
    assert _has_nonzero_grad(m.cognitive.K_heads[0].weight)
    assert _has_nonzero_grad(m.cognitive.V_heads[0].weight)
    assert _has_nonzero_grad(m.cognitive.Q_heads[0].weight)
    assert _has_nonzero_grad(m.cognitive.write_heads[0].weight)
    assert _has_nonzero_grad(m.cognitive.r_e_out.weight)
    assert _has_nonzero_grad(m.cognitive.lambdas)


# 6. Shadow consolidation rollback, preemption, commit & 2-round retention
def test_shadow_consolidation_rollback_preempt_and_two_round_commit() -> None:
    session = _tiny_session(seed=19)
    anchors = _retention_batches(n=2, length=32, seed=31)
    # Use a distinct held-out byte tensor from the same UTF-8 byte range as the taught facts
    eval_anchors = [
        torch.tensor(list("问：今天天气如何？\n答：晴天。\n".encode()), dtype=torch.long).unsqueeze(
            0
        ),
        torch.tensor(list("问：实验室几楼？\n答：三楼。\n".encode()), dtype=torch.long).unsqueeze(
            0
        ),
    ]
    session.record_user_fact(
        record_id="r1_a",
        raw_text="问：星舰代号是什么？\n答：北极星。\n",
        query_text="问：星舰代号是什么？\n",
        answer_text="答：北极星。\n",
        topic_key="ship_code",
    )
    session.record_user_fact(
        record_id="r1_b",
        raw_text="问：港口城市是哪座？\n答：青岛。\n",
        query_text="问：港口城市是哪座？\n",
        answer_text="答：青岛。\n",
        topic_key="port_city",
    )
    # Unresolved conflicting pair MUST be excluded from slow-weight consolidation
    session.record_user_fact(
        record_id="conf_x",
        raw_text="问：传感器状态？\n答：正常。\n",
        query_text="问：传感器状态？\n",
        answer_text="答：正常。\n",
        topic_key="sensor_state",
        source_id="src_x",
    )
    session.record_user_fact(
        record_id="conf_y",
        raw_text="问：传感器状态？\n答：异常。\n",
        query_text="问：传感器状态？\n",
        answer_text="答：异常。\n",
        topic_key="sensor_state",
        source_id="src_y",
    )
    # Add forbidden & revoked records that MUST be excluded from consolidation
    session.record_experience(
        record_id="unver_gen",
        source_kind="model_generation",
        raw_text="这是未核验的自生成文本。",
    )
    session.record_user_fact(record_id="to_revoke", raw_text="已作废信息。")
    session.revoke_or_delete_knowledge(action="revoke", record_id="to_revoke")

    live_sd_before = {k: v.clone() for k, v in session.model.state_dict().items()}

    # 6a. Tight retention gate forces rollback (bit-exact unchanged live model & ledger)
    rej = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=eval_anchors,
        config=V8ConsolidationConfig(
            steps=6, lr=3e-3, early_stop_ce=0.0, max_retention_bpb_increase=-100.0
        ),
    )
    assert rej.committed is False
    assert rej.status == "rejected_retention_breach"
    for k, v in session.model.state_dict().items():
        assert torch.equal(v, live_sd_before[k])
    assert session.experience_ledger.records["r1_a"].status == "active"

    # 6b. Preemption abort when cancelled=True
    session.cancelled = True
    aborted = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=eval_anchors,
        config=V8ConsolidationConfig(steps=6, lr=3e-3, early_stop_ce=0.0),
    )
    assert aborted.committed is False
    assert aborted.status == "aborted_preempted"
    session.cancelled = False

    # 6c. Real Round-1 consolidation commit (generous held-out cap for random tiny init;
    # real <=0.03 held-out retention gate is enforced on the converged 4.84M checkpoint)
    rep1 = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=eval_anchors,
        config=V8ConsolidationConfig(
            steps=18,
            lr=3e-3,
            retention_weight=2.0,
            param_anchor_weight=1.0,
            early_stop_ce=0.0,
            max_retention_bpb_increase=5.0,
            min_new_fact_bpb_gain=0.1,
            clear_consolidated_from_fast_memory=True,
        ),
    )
    assert rep1.committed is True, rep1.reason
    assert rep1.status == "committed"
    assert rep1.after_enc_rev > rep1.before_enc_rev
    assert set(rep1.consolidated_record_ids) == {"r1_a", "r1_b"}
    assert rep1.excluded_audit["revoked"] >= 1
    assert rep1.excluded_audit["unresolved_conflict"] == 2
    assert session.experience_ledger.records["conf_x"].status == "active"
    assert session.experience_ledger.records["conf_y"].status == "active"
    assert rep1.new_fact_bpb_gain is not None and rep1.new_fact_bpb_gain >= 0.1
    assert session.experience_ledger.records["r1_a"].status == "consolidated"
    # Fast memory cleared consolidated items while ledger retained them as consolidated anchors
    assert all(c.record_id not in {"r1_a", "r1_b"} for c in session.state.contributions)

    # Pure slow-weight check (empty fast memory)
    empty_model = TaijiEventGraphV8.from_capsule(session.model.export_capsule(), device="cpu")
    r1_slow_bpb = _eval_records_slow_bpb(
        empty_model,
        [session.experience_ledger.records["r1_a"], session.experience_ledger.records["r1_b"]],
    )
    assert r1_slow_bpb is not None and rep1.before_new_fact_bpb is not None
    assert r1_slow_bpb < rep1.before_new_fact_bpb

    # 6d. Round-2 incremental consolidation keeps Round-1 facts intact
    session.record_user_fact(
        record_id="r2_a",
        raw_text="问：新实验楼在几层？\n答：五层。\n",
        query_text="问：新实验楼在几层？\n",
        answer_text="答：五层。\n",
        topic_key="lab_floor",
    )
    rep2 = session.run_consolidation(
        retention_byte_batches=anchors,
        eval_retention_batches=eval_anchors,
        config=V8ConsolidationConfig(
            steps=18,
            lr=3e-3,
            retention_weight=2.0,
            param_anchor_weight=1.0,
            old_fact_weight=1.0,
            early_stop_ce=0.0,
            max_retention_bpb_increase=5.0,
            max_old_fact_bpb_increase=0.5,
            min_new_fact_bpb_gain=0.1,
        ),
    )
    assert rep2.committed is True, rep2.reason
    assert set(rep2.old_anchor_record_ids) == {"r1_a", "r1_b"}
    assert rep2.consolidated_record_ids == ["r2_a"]
    assert rep2.old_fact_bpb_delta is not None and rep2.old_fact_bpb_delta <= 0.5


# 7. Tool receipt settlement + SMDP option policy update during consolidation
def test_tool_receipt_settlement_and_option_update_in_consolidation() -> None:
    session = _tiny_session(seed=23)
    session.goal_tree.add_goal("g_tool", "verify calculator")
    res = session.record_tool_receipt(
        record_id="tool_calc_1",
        raw_text="问：12乘以12等于多少？\n答：144。\n",
        query_text="问：12乘以12等于多少？\n",
        answer_text="答：144。\n",
        tool_id="calc_tool",
        reward=1.0,
        verified_correct=True,
        goal_id="g_tool",
    )
    assert res["admitted"] is True
    assert res["receipt_settlement"]["env_confirmed"] is True
    assert session.source_credibility["calc_tool"] > 0.5
    assert len(session.trajectory_buffer) == 1

    rep = session.run_consolidation(
        retention_byte_batches=_retention_batches(n=1, length=32, seed=41),
        config=V8ConsolidationConfig(
            steps=10,
            lr=3e-3,
            option_weight=0.25,
            max_retention_bpb_increase=0.5,
            min_new_fact_bpb_gain=0.05,
        ),
    )
    assert rep.committed is True, rep.reason
    assert rep.option_trajectories_updated == 1
    assert len(session.trajectory_buffer) == 0
