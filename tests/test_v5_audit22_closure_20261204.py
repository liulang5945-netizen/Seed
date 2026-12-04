"""Exhaustive Verification of All 22 Static-Audit Items (§41.16) for Taiji v5."""

from __future__ import annotations

from typing import cast

import torch

from taiji.event_graph_v5 import (
    V5_OPTION_KINDS,
    TaijiEventGraphV5,
    V5EventGroup,
    V5GraphConfig,
    compute_group_growth_credit,
    compute_v5_option_losses,
    ridge_condition_number,
    scale_ridge_stats,
    world_duration_target_and_loss,
)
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
    joint_behavior_log_prob,
)


def _tiny_v5(dtype: torch.dtype = torch.float64) -> TaijiEventGraphV5:
    cfg = V5GraphConfig(
        n_groups=4,
        d_model=32,
        u_per_group=16,
        rec_rank=8,
        n_evidence_heads=3,
        mem_k=12,
        mem_v=12,
        p_drives=5,
        byte_emb_dim=64,
    )
    return TaijiEventGraphV5(cfg, dtype=dtype)


def test_audit_01_common_group_readout_empty_and_growth_invariant() -> None:
    torch.manual_seed(2201)
    m = _tiny_v5()
    # Empty group list returns explicit zero vector
    z = m.common_group_readout([])
    assert z.shape == (m.cfg.d_model,) and float(z.abs().max().item()) == 0.0
    # Works for G=4 and G=6 without shape change
    h4 = [torch.randn(m.cfg.d_model, dtype=torch.float64) for _ in range(4)]
    h6 = [
        *h4,
        torch.randn(m.cfg.d_model, dtype=torch.float64),
        torch.randn(m.cfg.d_model, dtype=torch.float64),
    ]
    assert m.common_group_readout(h4).shape == (m.cfg.d_model,)
    assert m.common_group_readout(h6).shape == (m.cfg.d_model,)


def test_audit_02_learnable_object_binding_and_relation_readout() -> None:
    torch.manual_seed(2202)
    m = _tiny_v5()
    # "Red cup on table", "Blue cup in cabinet" encoded as two distinct entity observations
    entities = torch.randn(2, m.cfg.d_model, dtype=torch.float64)
    slots, info = m.bind_objects(None, entities)
    assert slots.shape == (m.n_obj_slots, m.cfg.d_model)
    assert 0.0 <= info["identity_entropy_norm"] <= 1.0 + 1e-6
    # Zero-init outgoing projection guarantees neutral birth before relation training
    rel = m.read_object_relations(slots, torch.randn(m.cfg.d_model, dtype=torch.float64))
    assert float(rel.abs().max().item()) == 0.0


def test_audit_03_04_goal_tree_and_derived_conclusions() -> None:
    gt = GoalTreeManager()
    gt.add_goal("root", "brew tea", resource_lock="arm0")
    gt.add_goal("sub1", "boil water", parent_id="root")
    gt.mark_model_believed_done("sub1")
    assert gt.goals["sub1"].model_believed_done is True
    assert gt.goals["sub1"].env_confirmed_done is False
    gt.confirm_env_done("sub1", "receipt_001")
    assert gt.goals["sub1"].env_confirmed_done is True
    cancelled = gt.cancel_subtree("root")
    assert set(cancelled) == {"root", "sub1"}
    assert "arm0" not in gt.resource_locks

    dc = DerivedConclusionStore()
    c = dc.save_conclusion("d1", "water is hot", source_deps=("obs_temp_1",), t_env=2.0)
    assert c.origin == "derived_conclusion" and c.external_evidence_weight == 0.0
    assert len(dc.active_conclusions()) == 1
    inv = dc.invalidate_by_dependency("obs_temp_1", hard_delete=True)
    assert inv == ["d1"] and len(dc.items) == 0


def test_audit_05_06_incremental_stream_and_late_clock_events() -> None:
    stream = IncrementalInputStream(max_chunk_bytes=8)
    segs = stream.feed_bytes("s1", b"0123456789abcdef", is_final=False)
    assert len(segs) == 2
    stream.push_control("cancel", target_stream_id="s1")
    assert stream.has_priority_control() is True
    # Priority control preempts further chunking immediately
    assert stream.feed_bytes("s1", b"zzzzzzzz", is_final=True) == []
    ctrl = stream.pop_control()
    assert ctrl is not None and ctrl["kind"] == "cancel"

    conv = ClockDomainConverter({"sim_env_s": 0.0, "monotonic_s": -100.0})
    sched = EventTimeScheduler(late_tolerance_s=2.0, converter=conv)
    e1 = sched.admit("e1", t_observed=110.0, t_received=110.0, clock_domain="monotonic_s")
    e2 = sched.admit("e2", t_observed=109.0, t_received=110.5, clock_domain="monotonic_s")
    e3 = sched.admit("e3", t_observed=102.0, t_received=110.6, clock_domain="monotonic_s")
    assert e1.status == "on_time"
    assert e2.status == "late_within_tolerance"
    assert e3.status == "late_requires_reverify"
    assert [e.event_id for e in sched.queue] == ["e3", "e2", "e1"]


def test_audit_07_08_duration_domain_and_all_illegal_fallback() -> None:
    torch.manual_seed(2207)
    pred_dur = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    tgt, loss = world_duration_target_and_loss(pred_dur, true_duration_s=0.0, time_unit_s=1.0)
    assert float(tgt.item()) == 0.0 and torch.isfinite(loss)

    m = _tiny_v5()
    st = m.init_state("subj-2208")
    all_false = torch.zeros(m.cfg.n_options, dtype=torch.bool)
    out = m.op_option_step(
        st,
        drives=torch.zeros(m.cfg.p_drives, dtype=torch.float64),
        legal_mask=all_false,
        costs=torch.zeros(m.cfg.n_options, dtype=torch.float64),
        deadlines=torch.ones(m.cfg.n_options, dtype=torch.float64),
    )
    assert bool(out["all_illegal_fallback"].item()) is True
    assert torch.isfinite(out["probs"]).all()
    assert int(out["chosen_idx"].item()) == V5_OPTION_KINDS.index("wait")

    prop = TypedActionProposal(
        action_id="a1",
        tool_name="wait",
        args={"duration": 1.0},
        units={"duration": "s"},
        object_refs=(),
        preconditions=(),
        done_condition="timer_elapsed",
        abort_condition="new_event",
        is_fallback=True,
    )
    assert prop.is_fallback is True


def test_audit_09_10_11_12_scope_isolation_credibility_repost_and_three_paths() -> None:
    torch.manual_seed(2209)
    m = _tiny_v5()
    st = m.init_state("subj-2209")
    d = m.cfg.d_model
    v_pub = torch.randn(d, dtype=torch.float64)
    v_sec = torch.randn(d, dtype=torch.float64)
    q = torch.randn(d, dtype=torch.float64)

    # #9: Access scope isolation in ridge matrix reads
    st, _ = m.op_evidence_edit(
        st,
        action="add",
        record_id="pub1",
        raw_vec=v_pub,
        access_scope="public",
        origin_source_id="orig_a",
    )
    r_pub_only_before = m.read_evidence(st, q, allowed_scopes={"public"})
    st, _ = m.op_evidence_edit(
        st,
        action="add",
        record_id="sec1",
        raw_vec=v_sec,
        access_scope="secret",
        origin_source_id="orig_b",
    )
    r_pub_only_after = m.read_evidence(st, q, allowed_scopes={"public"})
    r_both = m.read_evidence(st, q, allowed_scopes={"public", "secret"})
    assert torch.allclose(r_pub_only_before, r_pub_only_after, atol=1e-12)
    assert float((r_both - r_pub_only_after).norm().item()) > 1e-4

    # #10: Credibility / relevance / learnability separated
    eq = EvidenceQualityTuple(credibility=None, task_relevance=0.9, learnability=0.1)
    assert eq.effective_credibility() == 0.5

    # #11: Same-origin repost gets 0.0 extra weight
    st_rep, rep_info = m.op_evidence_edit(
        st,
        action="add",
        record_id="pub1_repost",
        raw_vec=v_pub,
        access_scope="public",
        origin_source_id="orig_a",
    )
    assert rep_info["repost_suppressed"] is True
    assert torch.allclose(st_rep.A[0], st.A[0], atol=1e-12)

    # #12: fact_update preserves history (superseded_by) vs delete hard-erases
    st_upd, _ = m.op_evidence_edit(
        st_rep,
        action="fact_update",
        record_id="pub2",
        raw_vec=torch.randn(d, dtype=torch.float64),
        supersedes_record_id="pub1",
        access_scope="public",
    )
    old_pub1 = [c for c in st_upd.contributions if c.record_id == "pub1"]
    assert all((not c.active) and c.superseded_by == "pub2" for c in old_pub1)

    st_del, _ = m.op_evidence_edit(st_upd, action="delete", record_id="sec1")
    assert not any(c.record_id == "sec1" for c in st_del.contributions)


def test_audit_13_14_15_enc_rev_ridge_scaling_and_budget_horizon() -> None:
    torch.manual_seed(2213)
    m = _tiny_v5()
    st = m.init_state("subj-2213")
    names = m.encoder_param_names()
    assert any(n.startswith("text_organ.") for n in names)
    assert any(n.startswith("phi_enc.") for n in names)
    assert m.check_and_bump_enc_rev_(st) is False
    with torch.no_grad():
        m.text_organ.byte_emb.weight[0, 0] += 0.1
    assert m.check_and_bump_enc_rev_(st) is True and st.enc_rev == 2

    # #14: Equation-preserving ridge scaling keeps F invariant
    A0 = torch.eye(m.cfg.mem_k, dtype=torch.float64) * 0.5
    B0 = torch.randn(m.cfg.mem_k, m.cfg.mem_v, dtype=torch.float64)
    lam0 = torch.tensor(0.25, dtype=torch.float64)
    F_orig = torch.linalg.solve(lam0 * torch.eye(m.cfg.mem_k, dtype=torch.float64) + A0, B0)
    As, Bs, lams = scale_ridge_stats(A0, B0, lam0, alpha=0.1)
    F_scaled = torch.linalg.solve(lams * torch.eye(m.cfg.mem_k, dtype=torch.float64) + As, Bs)
    assert torch.allclose(F_orig, F_scaled, atol=1e-12)
    assert ridge_condition_number(A0, lam0) >= 1.0

    # #15: Storage cap updates exact_revocation_horizon_seq honestly
    bm = MemoryBudgetManager(max_contributions=3)
    dummy = [1, 2, 3, 4, 5]
    evicted = bm.enforce_contributions_cap(dummy, current_event_seq=10)
    assert evicted == 2 and len(dummy) == 3
    assert bm.can_guarantee_exact_revocation(5) is False
    assert bm.can_guarantee_exact_revocation(10) is True


def test_audit_16_17_18_19_20_21_22_losses_credit_policy_rev_growth_and_budget() -> None:
    torch.manual_seed(2216)
    m = _tiny_v5()
    st = m.init_state("subj-2216")
    legal = torch.ones(m.cfg.n_options, dtype=torch.bool)
    out = m.op_option_step(
        st,
        drives=torch.zeros(m.cfg.p_drives, dtype=torch.float64),
        legal_mask=legal,
        costs=torch.zeros(m.cfg.n_options, dtype=torch.float64),
        deadlines=torch.ones(m.cfg.n_options, dtype=torch.float64),
    )
    # #16: Closed losses for V, Q, risk, pi, A_term
    losses = compute_v5_option_losses(
        opt_out=out,
        chosen_idx=0,
        td_target_detached=torch.tensor(1.0, dtype=torch.float64),
        failed_within_horizon=0.0,
        term_action=1.0,
        cont_return_detached=torch.tensor(0.5, dtype=torch.float64),
    )
    m.zero_grad(set_to_none=True)
    losses["loss"].backward()
    assert m.value_head[0].weight.grad is not None  # type: ignore[union-attr]
    assert m.term_head[0].weight.grad is not None  # type: ignore[union-attr]

    # #17: Joint behavior log-prob
    assert abs(joint_behavior_log_prob(-0.5, -1.2) - (-1.7)) < 1e-12

    # #18: Interval reward ledger prevents double-counting
    led = IntervalRewardLedger(receipt_timeout_s=5.0)
    led.register_interval("iv0", 0.0, 2.0, compute_cost=1.0)
    led.register_interval("iv1", 2.0, 4.0, compute_cost=1.0)
    assert led.attribute_receipt("rcpt_1", t_occurred=2.5, reward=1.0) == "iv1"
    assert led.attribute_receipt("rcpt_1", t_occurred=2.5, reward=1.0) is None
    rets = led.compute_discounted_returns(beta_time=0.0, beta_compute=0.0)
    assert rets == [
        1.0,
        1.0,
    ]  # Propagated via return chain without duplicating into iv0 direct_reward
    assert led.intervals[0].direct_reward == 0.0

    # #19: PolicyChainRevision detects any change in decision chain
    rev1 = PolicyChainRevision(1, "4x16", "mask-v1", m.policy_chain_digest())
    with torch.no_grad():
        m.opt_P.weight[0, 0] += 0.05
    rev2 = PolicyChainRevision(1, "4x16", "mask-v1", m.policy_chain_digest())
    assert rev1.is_on_policy_compatible(rev2.chain_id) is False

    # #20: Cross-event byte LM loss delivers non-zero gradient to text_organ AND groups (EventJump)
    m32 = _tiny_v5(torch.float32)
    xb = torch.randint(32, 128, (2, 16), dtype=torch.long)
    logits = m32.forward_stage1_byte_lm(xb[:, :-1])
    loss_lm = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)
    )
    m32.zero_grad(set_to_none=True)
    loss_lm.backward()
    assert m32.text_organ.to_event.weight.grad is not None
    assert float(m32.text_organ.to_event.weight.grad.norm().item()) > 0.0
    g0 = cast(V5EventGroup, m32.groups[0])
    assert g0.R.grad is not None
    assert float(g0.R.grad.norm().item()) > 0.0

    # #21: Explicit growth credit & neutral evidence head growth
    cred = compute_group_growth_credit(
        torch.randn(10, 32, dtype=torch.float64), torch.randn(10, 40, dtype=torch.float64)
    )
    assert cred["allocated_rank"] >= 1
    ev_h = m.grow_evidence_head_neutral_(delta_init=0.1)
    assert ev_h["n_evidence_heads"] == 4

    # #22: SafeSegmentBudget aborts on stale event_seq or cancel
    sb = SafeSegmentBudget(max_blocking_ms=100.0, rebuild_chunk_size=2)
    res_ok = sb.run_chunked_shadow_op(
        [1, 2, 3],
        lambda _: None,
        expected_event_seq=5,
        get_current_event_seq=lambda: 5,
        is_cancelled=lambda: False,
    )
    assert res_ok["committed"] is True
    res_stale = sb.run_chunked_shadow_op(
        [1, 2, 3],
        lambda _: None,
        expected_event_seq=5,
        get_current_event_seq=lambda: 6,
        is_cancelled=lambda: False,
    )
    assert res_stale["committed"] is False and res_stale["reason"] == "stale_event_seq"
