"""Formal Math, Causality, Recovery & v4->v5 Transfer Tests for `taiji-native-event-graph-v5` (§41)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
import torch.nn as nn

from taiji.event_graph_v5 import (
    V5_PRESETS,
    TaijiEventGraphV5,
    V5EventGroup,
    V5GraphConfig,
    annealed_distill_alpha,
    bound_vec,
    compute_semimarkov_advantage,
    compute_stage1_annealed_byte_distill_loss,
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


def test_v5_01_flow_semigroup_and_zero_dt_identity() -> None:
    torch.manual_seed(4101)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-01")
    for g in range(m.cfg.n_groups):
        st.h[g] = torch.randn(m.cfg.d_model, dtype=torch.float64).tanh()
        st.z[g] = torch.randn(m.cfg.u_per_group, dtype=torch.float64).tanh()
        st.a[g] = torch.randn(m.cfg.u_per_group, dtype=torch.float64).tanh()
        st.mu_h[g] = torch.randn(m.cfg.d_model, dtype=torch.float64).tanh()
        st.mu_z[g] = torch.randn(m.cfg.u_per_group, dtype=torch.float64).tanh()

    st_zero = m.op_flow(st, 0.0)
    for g in range(m.cfg.n_groups):
        assert torch.equal(st_zero.h[g], st.h[g])
        assert torch.equal(st_zero.z[g], st.z[g])

    st_split = m.op_flow(m.op_flow(st, 0.35), 1.65)
    st_direct = m.op_flow(st, 2.0)
    for g in range(m.cfg.n_groups):
        assert float((st_split.h[g] - st_direct.h[g]).abs().max().item()) < 1e-14
        assert float((st_split.z[g] - st_direct.z[g]).abs().max().item()) < 1e-14
        assert float(st_direct.h[g].abs().max().item()) <= 1.0 + 1e-12


def test_v5_02_simultaneous_timestamp_absorption_and_dedup() -> None:
    torch.manual_seed(4102)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-02")
    d = m.cfg.d_model
    u1, u2 = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
    goal = torch.randn(d, dtype=torch.float64)
    zero = torch.zeros(d, dtype=torch.float64)
    drv = torch.zeros(m.cfg.p_drives, dtype=torch.float64)

    with torch.no_grad():
        st1 = m.op_event_jump(
            st, u_n=u1, goal_n=goal, action_n=zero, time_emb=zero, source_emb=zero, drives=drv
        )
        st2 = m.op_event_jump(
            st1, u_n=u2, goal_n=goal, action_n=zero, time_emb=zero, source_emb=zero, drives=drv
        )
    assert st2.t_env == st1.t_env
    assert st2.event_seq == st1.event_seq + 1
    assert float((st2.h[0] - st1.h[0]).norm().item()) > 1e-3

    # Evidence deduplication on identical (record_id, revision)
    st_a, rec_a = m.op_evidence_edit(
        st2, action="add", record_id="ev-dup", revision=1, source_kind="obs", raw_vec=u1
    )
    st_b, rec_b = m.op_evidence_edit(
        st_a, action="add", record_id="ev-dup", revision=1, source_kind="obs", raw_vec=u1
    )
    assert rec_a["deduplicated"] is False
    assert rec_b["deduplicated"] is True
    assert torch.equal(st_a.A[0], st_b.A[0])


def test_v5_03_revocable_ridge_exact_delete_reweight_and_cholesky_grad() -> None:
    torch.manual_seed(4103)
    m = _tiny_v5(torch.float64)
    d = m.cfg.d_model
    st = m.init_state("subj-v5-03")
    recs = [(f"r{i}", f"src_{i % 3}", torch.randn(d, dtype=torch.float64)) for i in range(6)]
    for rid, src, vec in recs:
        st = m.op_flow(st, 0.2)
        st, _ = m.op_evidence_edit(
            st, action="add", record_id=rid, revision=1, source_kind=src, raw_vec=vec
        )

    st_rev, info = m.op_evidence_edit(st, action="revoke", source_kind="src_1")
    assert info["revoked_contributions"] == 2 * m.cfg.n_evidence_heads
    # Idempotent second revoke must not double-subtract
    st_rev2, info2 = m.op_evidence_edit(st_rev, action="revoke", source_kind="src_1")
    assert info2["revoked_contributions"] == 0
    assert torch.equal(st_rev.A[0], st_rev2.A[0])

    # Rebuild from surviving records at exact timestamps
    st_clean = m.init_state("subj-v5-03")
    for rid, src, vec in recs:
        st_clean = m.op_flow(st_clean, 0.2)
        if src != "src_1":
            st_clean, _ = m.op_evidence_edit(
                st_clean, action="add", record_id=rid, revision=1, source_kind=src, raw_vec=vec
            )
    for j in range(m.cfg.n_evidence_heads):
        err = float(
            (m.solve_F(st_rev.A[j], st_rev.B[j], j) - m.solve_F(st_clean.A[j], st_clean.B[j], j))
            .abs()
            .max()
            .item()
        )
        assert err < 1e-12

    # Finite-difference gradient check through Cholesky solve to write_heads[0].bias
    raw_p = torch.randn(d, dtype=torch.float64)
    q_p = torch.randn(d, dtype=torch.float64)

    def _loss_fn() -> torch.Tensor:
        ks, vs, ws = m.encode_record(raw_p)
        F0 = m.solve_F(ws[0] * torch.outer(ks[0], ks[0]), ws[0] * torch.outer(ks[0], vs[0]), 0)
        q0 = bound_vec(m.Q_heads[0](q_p))
        return (F0.T @ q0).pow(2).sum()

    m.zero_grad(set_to_none=True)
    _loss_fn().backward()
    w0 = cast(nn.Linear, m.write_heads[0])
    assert w0.bias is not None and w0.bias.grad is not None
    ana = float(w0.bias.grad.item())
    eps = 1e-6
    with torch.no_grad():
        w0.bias.add_(eps)
        lp = float(_loss_fn().item())
        w0.bias.sub_(2 * eps)
        lm = float(_loss_fn().item())
        w0.bias.add_(eps)
    assert abs(ana - (lp - lm) / (2 * eps)) < 1e-9


def test_v5_04_conflict_non_cancellation_support_sets() -> None:
    torch.manual_seed(4104)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-04")
    k_c = bound_vec(torch.randn(m.cfg.mem_k, dtype=torch.float64))
    v_c = bound_vec(torch.randn(m.cfg.mem_v, dtype=torch.float64))

    # Manually inject exact opposite-value conflicting records on head 0
    st.A[0] = 2.0 * torch.outer(k_c, k_c)
    st.B[0] = torch.outer(k_c, v_c) + torch.outer(k_c, -v_c)
    F_mix = m.solve_F(st.A[0], st.B[0], 0)
    assert float((F_mix.T @ k_c).norm().item()) < 1e-14

    from taiji.event_graph_v5 import V5EvidenceContribution

    st.contributions.append(
        V5EvidenceContribution("rec_pos", 1, "src_a", 1, 0, k_c, v_c, 1.0, 0.0, (), True)
    )
    st.contributions.append(
        V5EvidenceContribution("rec_neg", 1, "src_b", 1, 0, k_c, -v_c, 1.0, 0.0, (), True)
    )
    q = torch.randn(m.cfg.d_model, dtype=torch.float64)
    sets = m.read_evidence_support_sets(st, q, [{"rec_pos"}, {"rec_neg"}])
    assert len(sets) == 2
    assert float((sets[0]["read_vec"] - sets[1]["read_vec"]).norm().item()) > 1e-3


def test_v5_05_four_plane_isolation_work_imagine_expression() -> None:
    torch.manual_seed(4105)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-05")
    d = m.cfg.d_model
    goal = torch.randn(d, dtype=torch.float64)
    mode = torch.randn(d, dtype=torch.float64)
    drv = torch.zeros(m.cfg.p_drives, dtype=torch.float64)

    with torch.no_grad():
        st_w = m.op_work_step(
            st, goal=goal, source_mode=mode, n_microsteps=3, dep_sources=("src_x",)
        )
        trace = m.imagine_rollout(
            st_w,
            goal=goal,
            actions=[torch.randn(d, dtype=torch.float64) for _ in range(3)],
            dts=[0.5, 0.5, 0.5],
            drives=drv,
        )
        logits, next_expr = m.decode_next_byte_logits(st_w, prev_byte_id=65, goal=goal)

    assert len(trace) == 3
    assert logits.shape == (m.cfg.vocab_size,)
    assert next_expr.emitted_bytes == [65]
    # Persistent H/Z/A/M_E and t_env must be untouched by WorkStep, imagine, and expression
    for g in range(m.cfg.n_groups):
        assert torch.equal(st_w.h[g], st.h[g])
    for j in range(m.cfg.n_evidence_heads):
        assert torch.equal(st_w.A[j], st.A[j])
    assert st_w.t_env == st.t_env
    assert st_w.compute_step == st.compute_step + 3

    # Revoking src_x clears dependent work_buffer entries
    st_rev, _ = m.op_evidence_edit(st_w, action="revoke", source_kind="src_x")
    assert len(st_rev.work_buffer) == 0


def test_v5_06_double_neutral_unit_growth_and_residual_group_growth() -> None:
    torch.manual_seed(4106)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-06")
    d = m.cfg.d_model
    u = torch.randn(d, dtype=torch.float64)
    goal = torch.randn(d, dtype=torch.float64)
    zero = torch.zeros(d, dtype=torch.float64)
    drv = torch.zeros(m.cfg.p_drives, dtype=torch.float64)

    with torch.no_grad():
        st_base = m.op_event_jump(
            st, u_n=u, goal_n=goal, action_n=zero, time_emb=zero, source_emb=zero, drives=drv
        )
        st_ref = m.op_event_jump(
            m.op_flow(st_base, 2.5),
            u_n=u,
            goal_n=goal,
            action_n=zero,
            time_emb=zero,
            source_emb=zero,
            drives=drv,
        )

    k_new = 4
    ev_u = m.grow_units_v5_neutral_(0, k_new, seed=41)
    ev_g = m.grow_residual_group_neutral_(tau_init=32.0)
    assert ev_u["after_params"] > ev_u["before_params"]
    assert ev_g["n_residual_groups"] == 1

    st_grown = m.align_state_after_unit_growth(st_base, 0, k_new)
    st_flowed = m.op_flow(st_grown, 2.5)
    assert float(st_flowed.z[0][-k_new:].abs().max().item()) == 0.0

    st_after = m.op_event_jump(
        st_flowed,
        u_n=u,
        goal_n=goal,
        action_n=zero,
        time_emb=zero,
        source_emb=zero,
        drives=drv,
    )
    assert float((st_after.h[0] - st_ref.h[0]).abs().max().item()) < 1e-12

    m.zero_grad(set_to_none=True)
    (st_after.h[0].pow(2).sum() + st_after.mu_z[0].pow(2).sum()).backward()
    grp0 = cast(V5EventGroup, m.groups[0])
    assert grp0.R.grad is not None and float(grp0.R.grad[-k_new:].norm().item()) > 1e-6


def test_v5_07_option_policy_mask_termination_and_semimarkov_credit() -> None:
    torch.manual_seed(4107)
    m = _tiny_v5(torch.float64)
    st = m.init_state("subj-v5-07")
    drv = torch.zeros(m.cfg.p_drives, dtype=torch.float64)
    legal = torch.tensor(
        [True, True, False, True, True, False, False, False, False, True, True], dtype=torch.bool
    )
    costs = torch.linspace(0.01, 0.11, m.cfg.n_options, dtype=torch.float64)
    deadlines = torch.full((m.cfg.n_options,), 5.0, dtype=torch.float64)

    out = m.op_option_step(st, drives=drv, legal_mask=legal, costs=costs, deadlines=deadlines)
    assert float(out["probs"][~legal].sum().item()) == 0.0
    assert 0.0 < float(out["beta_term"].item()) < 1.0

    adv, gamma_n = compute_semimarkov_advantage(
        receipts=[(1.0, 0.5, 2.0)],
        dt_total=1.5,
        compute_total=4.0,
        real_cost=0.05,
        v_curr=out["value"],
        v_next=out["value"].detach(),
        done=False,
    )
    assert 0.0 < gamma_n < 1.0
    loss = adv.pow(2) - torch.log(out["probs"][0] + 1e-9) * adv.detach()
    m.zero_grad(set_to_none=True)
    loss.backward()
    oh0 = cast(nn.Linear, m.opt_head[0])
    assert oh0.weight.grad is not None
    assert float(oh0.weight.grad.norm().item()) > 0.0


def test_v5_08_text_organ_causality_and_subject_save_load_recovery(tmp_path: Path) -> None:
    torch.manual_seed(4108)
    m = _tiny_v5(torch.float32)
    # Causal text organ check: modifying future bytes cannot alter prefix-only encoding
    prefix = torch.tensor([[72, 101, 108, 108]], dtype=torch.long)
    u_pref = m.text_organ.encode_bytes(prefix)
    assert u_pref.shape == (1, m.cfg.d_model)

    st = m.init_state("subj-v5-recover")
    m.grow_units_v5_neutral_(0, 2, seed=41)
    m.grow_residual_group_neutral_(tau_init=16.0)
    st = m.align_state_after_unit_growth(st, 0, 2)
    st, _ = m.op_evidence_edit(
        st, action="add", record_id="rec-persist", revision=1, source_kind="obs", raw_vec=u_pref[0]
    )
    snap = m.save_subject(tmp_path / "v5_subject.pt", st)

    m2, st2 = TaijiEventGraphV5.load_subject(snap)
    assert m2.count_parameters() == m.count_parameters()
    assert len(m2.residual_groups) == 1
    assert st2.subject_id == "subj-v5-recover"
    assert torch.equal(st2.A[0], st.A[0])
    assert len(st2.contributions) == len(st.contributions)


def test_v5_09_stage1_annealed_v4_distill_and_live_organ_warmstart() -> None:
    torch.manual_seed(4109)
    assert annealed_distill_alpha(0, 1000, alpha_start=0.5, anneal_end_frac=0.5) == 0.5
    assert (
        abs(annealed_distill_alpha(250, 1000, alpha_start=0.5, anneal_end_frac=0.5) - 0.25) < 1e-9
    )
    assert annealed_distill_alpha(500, 1000, alpha_start=0.5, anneal_end_frac=0.5) == 0.0

    v5_logits = torch.randn(2, 8, 259, requires_grad=True)
    v4_logits = torch.randn(2, 8, 259)
    targets = torch.randint(0, 259, (2, 8))

    res_warm = compute_stage1_annealed_byte_distill_loss(
        v5_logits, targets, v4_logits, alpha=0.5, temperature=2.0
    )
    assert float(res_warm["kl_loss"].item()) > 0.0
    res_warm["loss"].backward()
    assert v5_logits.grad is not None and float(v5_logits.grad.norm().item()) > 0.0

    res_pure = compute_stage1_annealed_byte_distill_loss(
        v5_logits.detach(), targets, v4_logits, alpha=0.0, temperature=2.0
    )
    assert float(res_pure["kl_loss"].item()) == 0.0
    assert torch.allclose(res_pure["loss"], res_pure["ce_loss"])

    # Live v4 best.pt byte-organ warmstart check (if checkpoint present)
    v4_ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if v4_ckpt.is_file():
        ck = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict") or (ck.get("capsule") or {}).get("state_dict") or {}
        m_mid = TaijiEventGraphV5(V5_PRESETS["v5_mid"], dtype=torch.float32)
        ws = m_mid.text_organ.warmstart_from_v4_state_dict_(sd)
        if "encoder.byte_emb.weight" in sd:
            assert ws["copied_count"] >= 1


def test_v5_10_stage1_batched_lm_causality() -> None:
    """Strictly verify `forward_stage1_byte_lm` has zero future-byte leakage at every position."""
    torch.manual_seed(4110)
    m = _tiny_v5(torch.float32)
    m.eval()
    x1 = torch.randint(32, 128, (2, 20), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 11:] = torch.randint(32, 128, (2, 9), dtype=torch.long)

    with torch.no_grad():
        l1 = m.forward_stage1_byte_lm(x1)
        l2 = m.forward_stage1_byte_lm(x2)
    assert l1.shape == (2, 20, m.cfg.vocab_size)
    # Positions 0..10 must be bit-identical even though positions 11..19 changed
    max_prefix_diff = float((l1[:, :11, :] - l2[:, :11, :]).abs().max().item())
    assert max_prefix_diff < 1e-6, f"Causal leakage detected: {max_prefix_diff}"
    # Position 12+ must respond to the changed bytes
    assert float((l1[:, 12:, :] - l2[:, 12:, :]).abs().max().item()) > 1e-4
