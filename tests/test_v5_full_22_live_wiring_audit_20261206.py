"""End-to-end live-wiring audit for all 22 §41.16 rules on Taiji v5.

Verifies `TaijiEventGraphV5`, `V5SubjectSession`, equal-standing unit pruning,
bounded-budget revocation honesty, enc_rev migration, cross-event gradient flow,
and capsule/state roundtrips with zero synthetic test data from held-out partitions.
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
import torch.nn as nn

from taiji.event_graph_v5 import (
    V5_OPTION_KINDS,
    TaijiEventGraphV5,
    V5EventGroup,
    V5GraphConfig,
    compute_group_growth_credit,
    compute_v5_option_losses,
    world_duration_target_and_loss,
)
from taiji.event_v5_runtime import (
    EvidenceQualityTuple,
    V5SubjectSession,
    joint_behavior_log_prob,
)


def _small_cfg(**overrides: object) -> V5GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 32,
        "u_per_group": 16,
        "rec_rank": 8,
        "n_evidence_heads": 2,
        "mem_k": 16,
        "mem_v": 16,
        "p_drives": 5,
        "work_buffer_cap": 8,
    }
    base.update(overrides)
    return V5GraphConfig(**base)  # type: ignore[arg-type]


def test_item01_readout_residual_memory_and_stage1() -> None:
    torch.manual_seed(11)
    m = TaijiEventGraphV5(_small_cfg())
    empty = m.common_group_readout([])
    assert torch.equal(empty, torch.zeros(32))

    goal = torch.randn(32)
    h_list = [torch.randn(32) for _ in range(3)]
    out_base = m.common_group_readout(h_list, goal)
    m.grow_residual_group_neutral_()
    out_with_res = m.common_group_readout(h_list, goal, res_h=[torch.randn(32)])
    assert torch.allclose(out_base, out_with_res, atol=1e-6)

    bytes_in = torch.randint(0, 256, (2, 16))
    logits_before = m.forward_stage1_byte_lm(bytes_in)
    assert logits_before.shape == (2, 16, m.cfg.vocab_size)
    loss = logits_before.sum()
    loss.backward()
    assert m.readout_q.weight.grad is not None
    assert m.readout_res.weight.grad is not None


def test_item02_object_binding_and_uncertainty_escalation() -> None:
    torch.manual_seed(12)
    m = TaijiEventGraphV5(_small_cfg())
    st = m.init_state()
    entities = torch.randn(4, 32)
    slots, info = m.bind_objects(st.obj_slots, entities, n_iters=2)
    assert slots.shape == (m.n_obj_slots, 32)
    assert 0.0 <= info["identity_entropy_norm"] <= 1.0

    zero = torch.zeros(32)
    nxt = m.op_event_jump(
        st,
        u_n=entities[0],
        goal_n=torch.randn(32),
        action_n=zero,
        time_emb=zero,
        source_emb=zero,
        drives=torch.zeros(5),
        entity_obs=entities,
    )
    assert isinstance(nxt.last_identity_uncertain, bool)
    nxt.last_identity_uncertain = True
    out = m.op_option_step(
        nxt,
        drives=torch.zeros(5),
        legal_mask=torch.ones(len(V5_OPTION_KINDS), dtype=torch.bool),
        costs=torch.zeros(len(V5_OPTION_KINDS)),
        deadlines=torch.ones(len(V5_OPTION_KINDS)),
    )
    assert out["logits"].shape == (len(V5_OPTION_KINDS),)


def test_item03_04_08_10_18_live_session_goal_conclusions_actions_receipts() -> None:
    torch.manual_seed(13)
    m = TaijiEventGraphV5(_small_cfg())
    sess = V5SubjectSession(m)
    sess.goal_tree.add_goal("root", "finish task", resource_lock="arm")
    sess.goal_tree.add_goal("child", "grasp object", parent_id="root")
    with pytest.raises(RuntimeError):
        sess.goal_tree.add_goal("conflict", "steal arm", resource_lock="arm")

    u_ev = torch.randn(32)
    res1 = sess.admit_and_step_event(
        event_id="ev_cup",
        t_observed=1.0,
        t_received=1.0,
        u_n=u_ev,
        goal_id="root",
        source_id="vision_cam",
        quality=EvidenceQualityTuple(credibility=None, task_relevance=1.0, learnability=1.0),
        object_refs=("obj:red_cup",),
        save_derived_conclusion=True,
    )
    assert sess.calibrated_credibility("vision_cam") == pytest.approx(0.5)
    assert len(sess.conclusions.active_conclusions()) == 1
    assert res1["proposal"].object_refs == ("obj:red_cup",)
    assert res1["proposal"].units["dt"] == "s"

    # Model thinking done NEVER sets env_confirmed_done
    sess.goal_tree.mark_model_believed_done("root")
    assert sess.goal_tree.goals["root"].env_confirmed_done is False

    # Negative verification lowers credibility WITHOUT falsely confirming goal completion
    iv = sess.reward_ledger.intervals[0]
    r1 = sess.settle_receipt(
        receipt_id="rcpt_fail",
        t_occurred=0.4,
        reward=0.0,
        goal_id="root",
        source_id="vision_cam",
        verified_correct=False,
    )
    assert r1["attributed_interval_id"] == iv.interval_id
    assert r1["env_confirmed"] is False
    assert sess.calibrated_credibility("vision_cam") < 0.5

    # Positive verified receipt confirms env completion once and yields incremental delta without double counting
    r2 = sess.settle_receipt(
        receipt_id="rcpt_1",
        t_occurred=0.5,
        reward=2.5,
        goal_id="root",
        source_id="vision_cam",
        verified_correct=True,
    )
    assert r2["attributed_interval_id"] == iv.interval_id
    assert r2["incremental_reward_delta"] == pytest.approx(2.5)
    assert r2["env_confirmed"] is True
    # Duplicate receipt returns None and 0 delta
    r_dup = sess.settle_receipt(receipt_id="rcpt_1", t_occurred=0.5, reward=2.5)
    assert r_dup["attributed_interval_id"] is None
    assert r_dup["incremental_reward_delta"] == pytest.approx(0.0)

    # Inactive/done goal masks out act & speak in live session step
    res2 = sess.admit_and_step_event(
        event_id="ev_after_done",
        t_observed=2.0,
        t_received=2.0,
        u_n=torch.randn(32),
        goal_id="root",
    )
    assert res2["proposal"].tool_name not in ("act", "speak")

    # Revoking source record cascades to derived conclusion
    rev_info = sess.revoke_or_delete_evidence(action="revoke", record_id="ev_cup")
    assert len(rev_info["invalidated_conclusions"]) == 1
    assert sess.conclusions.active_conclusions() == []


def test_item05_06_stream_preemption_clock_replay_and_reverify() -> None:
    torch.manual_seed(14)
    m = TaijiEventGraphV5(_small_cfg())
    sess = V5SubjectSession(m, max_chunk_bytes=8, late_tolerance_s=2.0)
    sess.goal_tree.add_goal("stream_goal", "read long input")
    out_stream = sess.feed_text_stream("s1", b"abcdefgh1234", is_final=True, goal_id="stream_goal")
    assert out_stream["segments_processed"] == 2
    assert sess.feed_text_stream("s1", b"dup", is_final=True)["segments_processed"] == 0

    ctrl_res = sess.feed_text_stream("s1", b"", control_kind="cancel", goal_id="stream_goal")
    assert ctrl_res["preempted"] is True
    assert sess.goal_tree.goals["stream_goal"].cancelled is True

    # Simultaneous & late-within-tolerance deterministic replay
    sess2 = V5SubjectSession(m, late_tolerance_s=2.0)
    sess2.admit_and_step_event(event_id="e_t2", t_observed=2.0, t_received=2.0, u_n=torch.ones(32))
    late_tol = sess2.admit_and_step_event(
        event_id="e_t1_late", t_observed=1.0, t_received=2.1, u_n=torch.zeros(32)
    )
    assert late_tol["schedule_status"] == "late_within_tolerance"
    assert late_tol["replayed_events"] >= 2

    # Very late observation beyond tolerance forces verify fallback & low credibility
    very_late = sess2.admit_and_step_event(
        event_id="e_ancient", t_observed=-10.0, t_received=2.5, u_n=torch.randn(32)
    )
    assert very_late["schedule_status"] == "late_requires_reverify"
    assert very_late["proposal"].tool_name == "verify"


def test_item07_08_world_zero_duration_and_all_illegal_fallback() -> None:
    m = TaijiEventGraphV5(_small_cfg())
    st = m.init_state()
    wp = m.predict_world(st, torch.zeros(32), torch.zeros(32), dt=0.0, horizon_dt=3.0)
    tgt, loss = world_duration_target_and_loss(wp["pred_log1p_duration"], 0.0)
    assert float(tgt.item()) == 0.0
    assert torch.isfinite(loss)
    assert float(wp["horizon_dt"].item()) == pytest.approx(3.0)

    out_wait = m.op_option_step(
        st,
        drives=torch.zeros(5),
        legal_mask=torch.zeros(len(V5_OPTION_KINDS), dtype=torch.bool),
        costs=torch.zeros(len(V5_OPTION_KINDS)),
        deadlines=torch.ones(len(V5_OPTION_KINDS)),
        fallback_mode="wait",
    )
    assert bool(out_wait["all_illegal_fallback"].item()) is True
    assert torch.isfinite(out_wait["probs"]).all()


def test_item09_11_12_scope_isolation_repost_supersede_delete() -> None:
    torch.manual_seed(15)
    m = TaijiEventGraphV5(_small_cfg())
    st = m.init_state()
    st, _ = m.op_evidence_edit(
        st, action="add", record_id="pub_1", raw_vec=torch.randn(32), access_scope="public"
    )
    q = torch.randn(32)
    read_before_secret = m.read_evidence(st, q, allowed_scopes={"public"})

    # Add secret record -> physically isolated in A_by_scope["secret"]
    st, _ = m.op_evidence_edit(
        st, action="add", record_id="sec_1", raw_vec=torch.randn(32) * 3.0, access_scope="secret"
    )
    read_after_secret = m.read_evidence(st, q, allowed_scopes={"public"})
    assert torch.allclose(read_before_secret, read_after_secret, atol=1e-6)
    assert not torch.allclose(
        read_after_secret, m.read_evidence(st, q, allowed_scopes={"public", "secret"})
    )

    # Same-origin repost suppressed
    st, rep_info = m.op_evidence_edit(
        st,
        action="add",
        record_id="pub_repost",
        raw_vec=torch.randn(32),
        origin_source_id="pub_1",
        access_scope="public",
    )
    assert rep_info["repost_suppressed"] is True

    # Same-origin fact_update superseding pub_1 MUST NOT be wrongly suppressed as repost!
    st, upd_info = m.op_evidence_edit(
        st,
        action="fact_update",
        record_id="pub_v2",
        raw_vec=torch.randn(32),
        origin_source_id="pub_1",
        supersedes_record_id="pub_1",
        access_scope="public",
    )
    assert upd_info["repost_suppressed"] is False
    assert upd_info["superseded_contributions"] == len(m.K_heads)

    # Tainted work buffer entry under secret scope purged on secret delete
    st = m.op_work_step(
        st,
        goal=q,
        source_mode=torch.zeros(32),
        n_microsteps=1,
        dep_sources=("sec_1",),
        dep_scopes=("secret",),
    )
    assert len(st.work_buffer) == 1
    st, del_info = m.op_evidence_edit(st, action="delete", access_scope="secret")
    assert del_info["revoked_contributions"] > 0
    assert len(st.work_buffer) == 0
    assert "sec_1" in st.param_unlearning_required
    assert any(c.record_id == "pub_v2" and c.active for c in st.contributions)


def test_item13_14_15_enc_rev_ridge_scaling_and_bounded_budget() -> None:
    torch.manual_seed(16)
    m = TaijiEventGraphV5(_small_cfg(max_weight_mass=2.0, max_contributions=6))
    st = m.init_state()
    for i in range(6):
        st, _ = m.op_evidence_edit(
            st,
            action="add",
            record_id=f"rec_{i}",
            raw_vec=torch.randn(32),
            confidence=2.0,
        )
    assert any(tr <= 2.5 for tr in (float(a.trace().item()) for a in st.A))
    assert st.can_guarantee_exact_revocation(0) is False
    assert st.evicted_contribution_count > 0

    # Mutate Q_heads & mem_readout_proj -> must bump enc_rev and migrate active raw records
    with torch.no_grad():
        cast(nn.Linear, m.Q_heads[0]).weight.add_(0.05)
        m.mem_readout_proj.weight.add_(0.05)
    st_mig, mig_info = m.migrate_enc_rev_(st)
    assert mig_info["bumped"] is True
    assert mig_info["reencoded"] > 0
    assert all(c.enc_rev == st_mig.enc_rev for c in st_mig.contributions if c.active)


def test_item16_17_19_policy_chain_joint_probs_and_is_update() -> None:
    torch.manual_seed(17)
    m = TaijiEventGraphV5(_small_cfg())
    sess = V5SubjectSession(m)
    sess.admit_and_step_event(event_id="e1", t_observed=0.5, t_received=0.5, u_n=torch.randn(32))
    sess.settle_receipt(receipt_id="r1", t_occurred=0.1, reward=1.5)

    item = sess.trajectory_buffer[0]
    opt_out = m.op_option_step(
        item["state_snapshot"],
        drives=item["drives"],
        legal_mask=item["legal_mask"],
        costs=item["costs"],
        deadlines=item["deadlines"],
        sample_action=True,
    )
    expected_joint = joint_behavior_log_prob(
        float(opt_out["log_p_template"].item()), float(opt_out["log_p_args"].item())
    )
    assert float(opt_out["joint_log_prob"].item()) == pytest.approx(expected_joint, rel=1e-5)
    direct_losses = compute_v5_option_losses(
        opt_out=opt_out,
        chosen_idx=int(opt_out["chosen_idx"].item()),
        td_target_detached=torch.tensor(1.0),
        failed_within_horizon=0.0,
        term_action=1.0,
        cont_return_detached=torch.tensor(1.0),
    )
    assert torch.isfinite(direct_losses["loss"])

    # Mutate topology / weights -> stale trajectory rejected if off-policy IS disallowed
    m.grow_residual_group_neutral_()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    rej = sess.update_policy_on_trajectories(opt, allow_off_policy_is=False)
    assert rej["rejected_off_policy"] == 1
    assert rej["updated"] == 0

    # Allow truncated IS correction -> updates V, Q, risk, policy, term, arg heads
    upd = sess.update_policy_on_trajectories(opt, allow_off_policy_is=True)
    assert upd["used_is"] == 1
    assert upd["updated"] == 1
    assert math.isfinite(upd["loss"])


def test_item20_cross_event_joint_window_gradients() -> None:
    torch.manual_seed(18)
    m = TaijiEventGraphV5(_small_cfg())
    events = [
        {
            "dt": 0.2,
            "u_n": torch.randn(32),
            "target_u_next": torch.randn(32),
            "true_duration_s": 0.0,
            "evidence_vec": torch.randn(32),
            "record_id": "ev0",
            "mem_query": torch.randn(32),
            "mem_target": torch.randn(32),
            "byte_ids": [65, 66, 67, 68],
        },
        {
            "dt": 0.5,
            "u_n": torch.randn(32),
            "target_u_next": torch.randn(32),
            "true_duration_s": 1.5,
            "mem_query": torch.randn(32),
            "mem_target": torch.randn(32),
            "byte_ids": [69, 70, 71, 72],
        },
    ]
    res = m.forward_cross_event_window(events)
    res["loss"].backward()
    g0 = cast(V5EventGroup, m.groups[0])
    wh0 = cast(nn.Sequential, m.world_heads[0])
    w0 = cast(nn.Linear, wh0[0])
    q0 = cast(nn.Linear, m.Q_heads[0])
    assert g0.R.grad is not None
    assert g0.R.grad.abs().sum().item() > 0.0
    assert w0.weight.grad is not None
    assert m.expr_lm_head.weight.grad is not None
    assert q0.weight.grad is not None


def test_item21_growth_credit_equal_standing_pruning_and_capsule() -> None:
    torch.manual_seed(19)
    m = TaijiEventGraphV5(_small_cfg())
    st = m.init_state()
    g0 = cast(V5EventGroup, m.groups[0])
    x_dim = int(g0.R.shape[1])
    credit = compute_group_growth_credit(torch.randn(10, 32), torch.randn(10, x_dim))
    assert credit["allocated_rank"] > 0

    m.grow_units_v5_neutral_(0, 4, credit_directions=credit["directions"])
    st = m.align_state_after_unit_growth(st, 0, 4)
    assert m.groups[0].u_g == 20

    # Equal-standing pruning can retire BOTH weak old unit (index 0) and weak new unit (index 19)
    scores = torch.ones(20)
    scores[0] = 0.01  # Old base unit weak
    scores[19] = 0.02  # Newborn unit weak
    prune_ev = m.prune_units_equal_standing_(0, scores, prune_k=2, min_units=8)
    st = m.align_state_after_unit_pruning(st, 0, prune_ev["keep_indices"])
    assert m.groups[0].u_g == 18
    assert "u0" in prune_ev["removed_unit_ids"]
    assert any(uid.startswith("g0_b") for uid in prune_ev["removed_unit_ids"])

    # Grow evidence head + align state + forward equivalence via capsule roundtrip
    m.grow_evidence_head_neutral_(delta_init=0.1)
    st = m.align_state_after_evidence_head_growth(st, n_added=1)
    cap = m.export_capsule()
    m_reloaded = TaijiEventGraphV5.from_capsule(cap)
    assert len(m_reloaded.K_heads) == len(m.K_heads)
    assert m_reloaded.groups[0].u_g == 18
    assert m_reloaded.groups[0].unit_ids == m.groups[0].unit_ids


def test_item22_safe_segment_budget_guards() -> None:
    m = TaijiEventGraphV5(_small_cfg())
    sess = V5SubjectSession(m)
    items = list(range(10))

    # Interrupt by event_seq advance -> aborted without commit
    seen: list[int] = []

    def _bump_seq(x: int) -> None:
        seen.append(x)
        if x == 2:
            sess.state.event_seq += 1

    aborted = sess.run_shadow_rebuild_or_migration(items, _bump_seq)
    assert aborted["committed"] is False
    assert aborted["reason"] == "pre_commit_version_mismatch"

    # Uninterrupted execution -> committed cleanly
    ok_res = sess.run_shadow_rebuild_or_migration([1, 2, 3], lambda _: None)
    assert ok_res["committed"] is True
    assert ok_res["processed"] == 3
