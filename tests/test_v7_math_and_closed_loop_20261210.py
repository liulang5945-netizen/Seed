"""Mathematical invariant, architectural parity & 22-rule closed-loop suite for Taiji v7."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from taiji.v7 import (
    V7_OPTION_KINDS,
    V7_PRESETS,
    EvidenceQualityTuple,
    GatedDeltaNetRecurrence,
    PrefixEnergyTracker,
    TaijiEventGraphV7,
    V7ExprBlock,
    V7GraphConfig,
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7HomeostasisController,
    V7ParamGroupWarmupManager,
    V7SelfCalibrationConfig,
    V7SerialResidualBlock,
    V7SubjectSession,
    birth_loop_kernel,
    bonferroni_critical_t,
    compute_newey_west_slope_test,
    compute_v5_option_losses,
    joint_behavior_log_prob,
    project_elastic_gradients_,
    scale_floor_norm_v7,
    world_duration_target_and_loss,
)


def _tiny_v7_cfg(**overrides: object) -> V7GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 64,
        "head_dim": 32,
        "d_cog": 32,
        "u_per_group": 16,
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


def test_v7_sfn_growth_invariance_and_empirical_energy_ratio_conservation() -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    padded = torch.cat([x, torch.zeros(4, 32)], dim=-1)
    y_base = scale_floor_norm_v7(x, d_ref=64.0, energy_ratio=1.0)
    y_padded = scale_floor_norm_v7(padded, d_ref=64.0, energy_ratio=1.0)
    assert torch.allclose(y_padded[:, :64], y_base, atol=1e-6)
    assert torch.equal(y_padded[:, 64:], torch.zeros(4, 32))

    # Non-uniform energy: 90% in first 64 dims, 10% in trailing 64 dims
    pref = torch.randn(128, 64) * 3.0
    tail = torch.randn(128, 64) * 1.0
    x_nu = torch.cat([pref, tail], dim=-1)
    tracker = PrefixEnergyTracker()
    tracker.observe(x_nu, [64, 128], ema_beta=0.0)
    rho_64 = tracker.get_ratio(64, 128)
    assert 0.80 < rho_64 < 0.96
    assert tracker.get_ratio(128, 128) == 1.0

    # Empirical RMS norm on prefix should preserve full-bus normalized amplitude scale
    n_full = scale_floor_norm_v7(x_nu, d_ref=128.0, energy_ratio=1.0)
    n_emp = scale_floor_norm_v7(x_nu[:, :64], d_ref=128.0, energy_ratio=rho_64)
    n_naive = scale_floor_norm_v7(x_nu[:, :64], d_ref=128.0, energy_ratio=0.5)
    emp_diff = float((n_emp - n_full[:, :64]).abs().mean().item())
    naive_diff = float((n_naive - n_full[:, :64]).abs().mean().item())
    assert emp_diff < 0.05
    assert emp_diff < naive_diff * 0.25

    # Fix #4: d_ref locked at zero-perturbation bus growth, smoothly annealed thereafter
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    assert m.d_ref == 64.0
    m.grow_bus_dim_neutral_(32)
    assert m.d_ref == 64.0
    for _ in range(50):
        m.step_d_ref_anneal_(0.1)
    assert 90.0 < m.d_ref <= 96.0


def test_v7_conflict_projected_elastic_gradient_non_degradation() -> None:
    # 1. Exact first-order inner-product check & quadratic loss non-degradation
    w = torch.nn.Parameter(torch.tensor([3.0, 2.0]))
    full_g = torch.tensor([1.0, 1.0])
    conflicting_el = torch.tensor([-2.0, 0.5])  # dot = -1.5 < 0
    stats = project_elastic_gradients_([w], [full_g], [conflicting_el], lambda_el=0.8)
    assert stats["projected"] is True
    assert stats["dot_before"] < 0.0
    assert stats["dot_after"] == pytest.approx(0.0, abs=1e-5)
    assert w.grad is not None
    # Because projected elastic gradient is orthogonal to full_g, moving along w.grad lowers full loss!
    l_before = float((w.detach() * full_g).sum().item())
    l_after = float(((w.detach() - 0.1 * w.grad) * full_g).sum().item())
    assert l_after < l_before

    # 1b. Preconditioned per-tensor projection (Fix #A4a): handles AdamW metric P^{-1} even when Euclidean dot > 0
    p_aniso = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    opt_aniso = torch.optim.AdamW([p_aniso], lr=1e-2)
    opt_aniso.state[p_aniso] = {
        "step": torch.tensor(100),
        "exp_avg": torch.zeros(2),
        "exp_avg_sq": torch.tensor([100.0, 1e-4]),  # inv_P ~ [0.1, 100.0]
    }
    fg_a = torch.tensor([2.0, 1.0])
    eg_a = torch.tensor([1.0, -0.5])  # Euclidean dot = +1.5, but P^{-1} dot = 0.1*2 - 100*0.5 < 0!
    assert float((fg_a * eg_a).sum().item()) > 0.0
    st_a = project_elastic_gradients_(
        [p_aniso], [fg_a], [eg_a], lambda_el=0.5, optimizer=opt_aniso, per_tensor=True
    )
    assert st_a["projected"] is True and st_a["n_projected_tensors"] == 1
    assert st_a["dot_before"] < 0.0
    assert st_a["dot_after"] >= -1e-5
    inv_p = torch.tensor([1.0 / (10.0 + 1e-8), 1.0 / (0.01 + 1e-8)])
    assert p_aniso.grad is not None
    el_comp = (p_aniso.grad - fg_a) / 0.5
    assert float((inv_p * fg_a * el_comp).sum().item()) >= -1e-4

    # 2. Integrated Stage-1 elastic self-distillation step on V7 with preconditioned per-tensor projection
    torch.manual_seed(2)
    m = TaijiEventGraphV7(_tiny_v7_cfg(d_model=64, head_dim=32))
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    xb = torch.randint(0, 256, (2, 16))
    inp, tgt = xb[:, :-1], xb[:, 1:]

    m.zero_grad(set_to_none=True)
    full_logits = m.forward_stage1_byte_lm(inp, d_active=64, observe_energies=True)
    l_full = F.cross_entropy(full_logits.reshape(-1, 259), tgt.reshape(-1))
    l_full.backward()
    full_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]

    m.zero_grad(set_to_none=True)
    half_logits = m.forward_stage1_byte_lm(inp, d_active=32)
    t_probs = F.softmax(full_logits.detach(), dim=-1)
    l_el = F.cross_entropy(half_logits.reshape(-1, 259), tgt.reshape(-1)) + F.kl_div(
        F.log_softmax(half_logits, dim=-1), t_probs, reduction="batchmean"
    )
    l_el.backward()
    el_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]

    res = project_elastic_gradients_(
        params, full_grads, el_grads, lambda_el=0.25, optimizer=opt, per_tensor=True
    )
    assert res["dot_after"] >= -1e-4
    opt.step()
    with torch.no_grad():
        post_loss = float(
            F.cross_entropy(
                m.forward_stage1_byte_lm(inp, d_active=64).reshape(-1, 259), tgt.reshape(-1)
            ).item()
        )
    assert math.isfinite(post_loss)


def test_v7_expr_plane_gated_deltanet_bibo_bounded_and_stream_parity() -> None:
    torch.manual_seed(3)
    # 1. BIBO stability on T=512 extreme driven inputs + WY vs single-step parity
    x_extreme = torch.randn(1, 512, 64) * 25.0
    rec_dn = GatedDeltaNetRecurrence(64, head_dim=32, chunk_size=8)
    s0_dn = rec_dn.init_batch_state(1, 64, device=x_extreme.device, dtype=x_extreme.dtype)
    out_dn = rec_dn.forward_seq(x_extreme, s0_dn)
    assert float(out_dn.abs().max().item()) <= 1.0 + 1e-6
    for d_sub in (64, 32):
        for t_len in (1, 7, 16, 25):
            xdn = torch.randn(1, t_len, d_sub) * 2.0
            s_seq = rec_dn.init_batch_state(1, d_sub, device=xdn.device, dtype=xdn.dtype)
            y_wy = rec_dn.forward_seq(xdn, s_seq, d_active=d_sub)[0]
            s_step = rec_dn.init_single_state(device=xdn.device, dtype=xdn.dtype)
            ys_step = []
            for t in range(t_len):
                yt, s_step = rec_dn.step_single_with_state(xdn[0, t], s_step, d_active=d_sub)
                ys_step.append(yt)
            assert torch.allclose(y_wy, torch.stack(ys_step, dim=0), atol=1e-5, rtol=1e-5)

    # 2. Adversarial negative Householder eigenvalue (beta ~ 1.905, ||k||^2 > 0.95) & WY parity
    rec_dn_neg = GatedDeltaNetRecurrence(64, head_dim=32, chunk_size=8)
    with torch.no_grad():
        assert rec_dn_neg.w_beta.bias is not None and rec_dn_neg.w_alpha.bias is not None
        rec_dn_neg.w_beta.bias.fill_(3.0)
        rec_dn_neg.w_alpha.bias.fill_(4.0)
        x_probe = torch.randn(25, 64) * 2.0
        _, k_hat_p, _, _, beta_p, _ = rec_dn_neg._project_qkv_abg(
            x_probe, d_a=64, bus_gate_vec=None, dead_mask=None
        )
        k_norm_sq = k_hat_p.pow(2).sum(dim=-1)
        assert float(k_norm_sq.min().item()) > 0.95
        eig = 1.0 - beta_p * k_norm_sq
        assert float(eig.max().item()) < -0.10
        assert float(eig.mean().item()) < -0.75

        k0 = k_hat_p[0]  # (2, 32)
        b0 = beta_p[0]  # (2,)
        e0 = torch.zeros(2, 32)
        e0[:, 0] = 1.0
        s_init = torch.einsum("hi,hj->hij", e0, k0)
        sk0 = torch.einsum("hij,hj->hi", s_init, k0)
        s_flip = s_init - torch.einsum("hi,hj->hij", b0.unsqueeze(-1) * sk0, k0)
        sk1 = torch.einsum("hij,hj->hi", s_flip, k0)
        dot_flip = (sk1 * sk0).sum(dim=-1)
        assert float(dot_flip.max().item()) < -0.75

        y_wy_neg = rec_dn_neg.forward_seq(
            x_probe.unsqueeze(0),
            rec_dn_neg.init_batch_state(1, 64, device=x_probe.device, dtype=x_probe.dtype),
            d_active=64,
        )[0]
        s_step_neg = rec_dn_neg.init_single_state(device=x_probe.device, dtype=x_probe.dtype)
        ys_step_neg = []
        for t in range(25):
            yt_neg, s_step_neg = rec_dn_neg.step_single_with_state(
                x_probe[t], s_step_neg, d_active=64
            )
            ys_step_neg.append(yt_neg)
        assert torch.allclose(y_wy_neg, torch.stack(ys_step_neg, dim=0), atol=1e-5, rtol=1e-5)

    # 3. Full TaijiEventGraphV7 stage-1 vs runtime parity + trained bus growth/excision
    m = TaijiEventGraphV7(_tiny_v7_cfg(expr_recurrence="gated_deltanet"))
    with torch.no_grad():
        cast(V7ExprBlock, m.expr_plane.expr_layers[0]).w_down.weight.add_(
            torch.randn_like(cast(V7ExprBlock, m.expr_plane.expr_layers[0]).w_down.weight) * 0.05
        )
        m.expr_plane.conv.weight.add_(torch.randn_like(m.expr_plane.conv.weight) * 0.05)
    m.eval()
    for d_act in (64, 32):
        m.set_device_activation_profile(None)
        if d_act < 64:
            m.configure_for_device(0.5)
        x = torch.randint(0, 256, (1, 12), dtype=torch.long)
        goal = torch.randn(1, 64)
        zero_d = torch.zeros(64)
        zero_drv = torch.zeros(5)
        with torch.no_grad():
            s1 = m.forward_stage1_byte_lm(x, goal_vec=goal)[0]
            up = m.text_organ.encode_patches(x[0], patch_size=4)
            st = m.init_state()
            rt: list[torch.Tensor] = []
            for t in range(12):
                if t > 0 and t % 4 == 0:
                    st = m.op_event_jump(
                        st,
                        u_n=up[(t // 4) - 1],
                        goal_n=goal[0],
                        action_n=zero_d,
                        time_emb=zero_d,
                        source_emb=zero_d,
                        drives=zero_drv,
                    )
                lg, st.expr_state = m.decode_next_byte_logits(st, int(x[0, t].item()), goal[0])
                rt.append(lg)
            assert torch.allclose(s1, torch.stack(rt, dim=0), atol=1e-5, rtol=1e-5)

    m.set_device_activation_profile(None)
    st_pre = m.init_state()
    m.train()
    opt_b = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xb_t = torch.randint(0, 256, (2, 16))
    opt_b.zero_grad(set_to_none=True)
    m.forward_stage1_byte_lm(xb_t).sum().backward()
    opt_b.step()
    m.eval()
    with torch.no_grad():
        pre_b = m.forward_stage1_byte_lm(xb_t)
    m.grow_bus_dim_neutral_(32, seed=71)
    st_g = m.align_state_after_bus_growth(st_pre, 32)
    assert st_g.expr_state.conv_buf.shape[1] == 96
    assert st_g.expr_state.layer_states[0].shape == (3, 32, 32)
    with torch.no_grad():
        post_b = m.forward_stage1_byte_lm(xb_t)
    assert torch.allclose(pre_b, post_b, atol=1e-5, rtol=1e-5)
    m.train()
    m.zero_grad(set_to_none=True)
    m.forward_stage1_byte_lm(xb_t).sum().backward()
    wv_grad = m.expr_plane.recurrence.w_v.weight.grad
    assert wv_grad is not None and float(wv_grad[64:, :64].abs().sum().item()) > 0.0
    m.zero_grad(set_to_none=True)
    m.eval()
    m.set_homeostatic_gate_("bus_dim", 2, 0.0)
    with torch.no_grad():
        pre_e = m.forward_stage1_byte_lm(xb_t)
    keep_d = list(range(64))
    m.prune_bus_heads_exact_([2], min_heads=2)
    st_p = m.align_state_after_bus_pruning(st_g, keep_d)
    assert st_p.expr_state.conv_buf.shape[1] == 64
    assert st_p.expr_state.layer_states[0].shape == (2, 32, 32)
    with torch.no_grad():
        post_e = m.forward_stage1_byte_lm(xb_t)
    assert torch.allclose(pre_e, post_e, atol=1e-5, rtol=1e-5)
    cap = m.export_capsule()
    assert isinstance(m.expr_plane.recurrence, GatedDeltaNetRecurrence)
    assert torch.allclose(
        TaijiEventGraphV7.from_capsule(cap).forward_stage1_byte_lm(xb_t),
        post_e,
        atol=1e-5,
    )


def test_v7_all_axes_zero_perturbation_growth_fixed_hd32_and_exact_excision() -> None:
    torch.manual_seed(4)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    m.eval()
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    st = m.init_state()
    st, _ = m.op_evidence_edit(st, action="add", record_id="e0", raw_vec=torch.randn(64))
    q = torch.randn(64)

    with torch.no_grad():
        base_lg = m.forward_stage1_byte_lm(x)
        base_ev = m.read_evidence(st, q)

    # Grow all 6 axes (bus_dim appends 1 whole head_dim=32 head without changing d_cog)
    m.grow_units_neutral_(0, 4, seed=11)
    m.grow_rec_rank_neutral_(1, 4, seed=12)
    ev_bus = m.grow_bus_dim_neutral_(32, seed=13)
    assert ev_bus["before_heads"] == 2 and ev_bus["after_heads"] == 3
    assert m.cfg.d_cog == 32
    m.grow_cog_dim_neutral_(16, seed=14)
    assert m.cfg.d_cog == 48
    m.grow_serial_stage_neutral_(seed=15)
    m.grow_expr_layer_neutral_(seed=16)
    m.grow_residual_group_neutral_(tau_init=12.0)
    m.grow_evidence_head_neutral_(delta_init=0.1)
    m.expand_window_neutral_(8, bias_init=-20.0)

    with torch.no_grad():
        grown_lg = m.forward_stage1_byte_lm(x)
        grown_ev = m.read_evidence(st, torch.cat([q, torch.zeros(32)]))
    assert torch.allclose(base_lg, grown_lg, atol=1e-5, rtol=1e-5)
    assert torch.allclose(base_ev, grown_ev[:32], atol=1e-5, rtol=1e-5)

    # Step-1 gradients flow immediately into newly grown units/ranks/new bus rows (and Step-2 updates LM head)
    m.train()
    opt_g = torch.optim.SGD(m.parameters(), lr=0.05)
    m.zero_grad(set_to_none=True)
    m.forward_stage1_byte_lm(x).sum().backward()
    assert (
        m.event_core.R.grad is not None
        and float(m.event_core.R.grad[0, :, 16:].abs().sum().item()) > 0.0
    )
    assert (
        m.event_core.W_out.grad is not None
        and float(m.event_core.W_out.grad[1, :, 8:].abs().sum().item()) > 0.0
    )
    e_l0 = cast(V7ExprBlock, m.expr_plane.expr_layers[0])
    e_l1 = cast(V7ExprBlock, m.expr_plane.expr_layers[1])
    assert (
        e_l0.w_down.weight.grad is not None
        and float(e_l0.w_down.weight.grad[64:, :].abs().sum().item()) > 0.0
    )
    assert isinstance(e_l1.rec, GatedDeltaNetRecurrence)
    assert (
        e_l1.rec.w_v.weight.grad is not None
        and float(e_l1.rec.w_v.weight.grad.abs().sum().item()) > 0.0
    )
    assert (
        e_l1.ffn.w_down.weight.grad is not None
        and float(e_l1.ffn.w_down.weight.grad.abs().sum().item()) > 0.0
    )
    opt_g.step()
    m.zero_grad(set_to_none=True)
    m.forward_stage1_byte_lm(x).sum().backward()
    assert (
        m.expr_plane.expr_lm_head.weight.grad is not None
        and float(m.expr_plane.expr_lm_head.weight.grad[:, 64:].abs().sum().item()) > 0.0
    )

    # Gate newly grown redundant sub-components to 0.0 & verify exact physical excision
    m.eval()
    m.set_homeostatic_gate_("bus_dim", 2, 0.0)
    m.set_homeostatic_gate_("serial_stage", 1, 0.0)
    m.set_homeostatic_gate_("expr_layer", 1, 0.0)
    m.set_homeostatic_gate_("evidence_head", 2, 0.0)
    m.set_homeostatic_gate_("window", None, 0.0)
    with torch.no_grad():
        pre_exc = m.forward_stage1_byte_lm(x)
    st_two = m.init_state()
    assert len(st_two.expr_state.layer_states) == 2
    m.prune_bus_heads_exact_([2], min_heads=2)
    m.prune_expr_layer_exact_(1, min_layers=1)
    st_pr = m.align_state_after_bus_pruning(st_two, list(range(64)))
    st_pr = m.align_state_after_expr_layer_pruning(st_pr, 1)
    assert len(st_pr.expr_state.layer_states) == 1
    assert st_pr.expr_state.layer_states[0].shape == (2, 32, 32)
    m.prune_serial_stage_exact_(1, min_stages=1)
    m.prune_evidence_head_exact_(2, min_heads=2)
    m.shrink_window_exact_(8, min_cap=8)
    with torch.no_grad():
        post_exc = m.forward_stage1_byte_lm(x)
    assert torch.allclose(pre_exc, post_exc, atol=5e-5, rtol=5e-5)

    cap = m.export_capsule()
    restored = TaijiEventGraphV7.from_capsule(cap)
    with torch.no_grad():
        assert torch.allclose(post_exc, restored.forward_stage1_byte_lm(x), atol=1e-6)
    assert restored.topology_summary() == m.topology_summary()


def test_v7_unit_saliency_reordering_exact_permutation_invariance() -> None:
    torch.manual_seed(5)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    m.grow_units_neutral_(0, 4, seed=21)
    m.eval()
    x = torch.randint(0, 256, (2, 12), dtype=torch.long)
    with torch.no_grad():
        lg_before = m.forward_stage1_byte_lm(x)

    # Give highest scores to units at tail indices [16..19] and lowest to [0..3]
    scores = torch.arange(20, dtype=torch.float32) + 1.0
    perm = m.reorder_units_by_saliency_(0, scores)
    assert perm[:4] == [19, 18, 17, 16]
    with torch.no_grad():
        lg_after = m.forward_stage1_byte_lm(x)
    assert torch.allclose(lg_before, lg_after, atol=1e-5, rtol=1e-5)

    # Live state alignment under unit reorder also preserves exact jump trajectory
    st0 = m.init_state()
    st_pre = m.align_state_after_unit_growth(st0, 0, 0)
    assert st_pre.z[0].shape[0] == 20
    st_re = m.align_state_after_unit_reorder(st_pre, 0, perm)
    assert st_re.z[0].shape[0] == 20


def test_v7_stage1_vs_runtime_exact_parity_across_budgets_and_gates() -> None:
    torch.manual_seed(6)
    m = TaijiEventGraphV7(_tiny_v7_cfg(d_model=64, head_dim=32, n_serial_stages=2, n_expr_layers=2))
    with torch.no_grad():
        cast(V7SerialResidualBlock, m.serial_stages[-1]).w_down.weight.add_(
            torch.randn_like(cast(V7SerialResidualBlock, m.serial_stages[-1]).w_down.weight) * 0.05
        )
        el_last = cast(V7ExprBlock, m.expr_plane.expr_layers[-1])
        el_last.w_down.weight.add_(torch.randn_like(el_last.w_down.weight) * 0.05)
        assert isinstance(el_last.rec, GatedDeltaNetRecurrence)
        el_last.rec.w_v.weight.add_(torch.randn_like(el_last.rec.w_v.weight) * 0.05)
    m.set_homeostatic_gate_("serial_stage", 1, 0.5)
    m.set_homeostatic_gate_("bus_dim", 0, 0.75)

    observed_widths: list[int] = []
    skipped_stage_calls: list[int] = []
    h_lin = m.wb_q.register_forward_hook(
        lambda _mod, inp, _out: observed_widths.append(int(inp[0].shape[-1]))
    )
    h_stg = m.serial_stages[-1].register_forward_hook(
        lambda _m, _i, _o: skipped_stage_calls.append(1)
    )
    try:
        m.eval()
        # Under compute_budget=0.5: serial_stages[1] is skipped AND wb_q truly receives width 32 (< 64)!
        prof = m.configure_for_device(0.5, min_bus_heads=1)
        assert prof.active_d_model == 32
        x = torch.randint(0, 256, (1, 12), dtype=torch.long)
        goal = torch.randn(1, 64)
        zero_d = torch.zeros(64)
        zero_drv = torch.zeros(5)
        with torch.no_grad():
            s1 = m.forward_stage1_byte_lm(x, goal_vec=goal)[0]
            assert observed_widths and all(w == 32 for w in observed_widths)
            assert len(skipped_stage_calls) == 0

            up = m.text_organ.encode_patches(x[0], patch_size=4)
            st = m.init_state()
            rt = []
            for t in range(12):
                if t > 0 and t % 4 == 0:
                    st = m.op_event_jump(
                        st,
                        u_n=up[(t // 4) - 1],
                        goal_n=goal[0],
                        action_n=zero_d,
                        time_emb=zero_d,
                        source_emb=zero_d,
                        drives=zero_drv,
                    )
                lg, st.expr_state = m.decode_next_byte_logits(st, int(x[0, t].item()), goal[0])
                rt.append(lg)
            assert torch.allclose(s1, torch.stack(rt, dim=0), atol=1e-5, rtol=1e-5)

        # Restoring budget=1.0 recovers full width=64 and runs stage 1 losslessly
        observed_widths.clear()
        m.configure_for_device(1.0)
        with torch.no_grad():
            m.forward_stage1_byte_lm(x, goal_vec=goal)
        assert observed_widths[-1] == 64
        assert len(skipped_stage_calls) > 0
    finally:
        h_lin.remove()
        h_stg.remove()


def test_v7_decoupled_d_cog_invariance_and_stage1_active_param_ratio() -> None:
    torch.manual_seed(7)
    m224 = TaijiEventGraphV7(V7_PRESETS["v7_seed_224"])
    tot = m224.count_parameters()
    act = m224.count_stage1_active_parameters()
    ratio = float(act) / float(tot)
    assert (
        ratio >= 0.58
    ), f"Expected Stage-1 active param ratio >= 0.58, got {ratio:.3f} ({act}/{tot})"

    # Growing bus_dim keeps d_cog encoders and evidence A_h/B_h/enc_rev 100% invariant
    m = TaijiEventGraphV7(_tiny_v7_cfg(d_model=64, d_cog=32))
    st = m.init_state()
    raw_u = torch.randn(64)
    q = torch.randn(64)
    st, _ = m.op_evidence_edit(
        st, action="add", record_id="pub_ev", raw_vec=raw_u, access_scope="public"
    )
    r_before = m.read_evidence(st, q)
    dig_before = m.encoder_param_digest()

    ev = m.grow_bus_dim_neutral_(32, seed=21)
    st = m.align_state_after_bus_growth(st, 32)
    assert m.encoder_param_digest() == dig_before
    assert m.check_and_bump_enc_rev_(st) is False
    r_after = m.read_evidence(st, torch.cat([q, torch.zeros(32)]))
    assert torch.allclose(r_before, r_after, atol=1e-6)
    assert ev["after_params"] - ev["before_params"] > 0

    # Cognitive dimension itself can grow independently when cognitive complexity demands
    ev_cog = m.grow_cog_dim_neutral_(16, seed=22)
    assert ev_cog["after_d_cog"] == 48
    st = m.align_state_after_cog_growth(st, 16)
    assert st.obj_slots is not None and st.obj_slots.shape[1] == 48


def test_v7_group_fisher_saliency_newey_west_bonferroni_and_param_warmup() -> None:
    # 1. Fix #7 + #A1: Newey-West HAC & Bonferroni LOWER conservative LCB and BLOCK premature growth
    autocorr_vals = [2.00 - 0.005 * i + (0.015 if i < 4 else -0.015) for i in range(8)]
    nw = compute_newey_west_slope_test(autocorr_vals, max_lag=2)
    assert nw["rho1"] > 0.0
    assert nw["n_eff"] < 8.0
    assert abs(nw["t_nw"]) < abs(nw["t_ols"])
    assert bonferroni_critical_t(2.0, 5) > bonferroni_critical_t(2.0, 1)

    m_nw = TaijiEventGraphV7(_tiny_v7_cfg())
    for gs_ctrl, vals, n_ax in (
        (
            V7GrowthController(
                m_nw.event_core.n_groups,
                V7GrowthConfig(window_size=6, n_test_axes=1, plateau_lcb_margin=1.5e-3),
            ),
            [2.0] * 6,
            1,
        ),
        (
            V7GrowthController(
                m_nw.event_core.n_groups,
                V7GrowthConfig(window_size=6, n_test_axes=5, plateau_lcb_margin=1.5e-3),
            ),
            [2.005, 2.004, 2.003, 1.997, 1.996, 1.995],
            5,
        ),
    ):
        for gi in range(m_nw.event_core.n_groups):
            gs_ctrl.group_stats[gi].observations = 5
            gs_ctrl.group_stats[gi].ema_saturation = 0.9
            gs_ctrl.group_stats[gi].ema_unit_util = 0.95
            gs_ctrl.group_stats[gi].static_obs = 2
            gs_ctrl.group_stats[gi].static_coh = 0.9
            gs_ctrl.group_stats[gi].ema_grad_mean = 1.0
        for v in vals[:-1]:
            gs_ctrl.evaluate_and_plan(
                m_nw, val_loss=v, cur_lr=1e-3, peak_lr=1e-3, fallback_train_ce=2.0
            )
        dec = gs_ctrl.evaluate_and_plan(
            m_nw, val_loss=vals[-1], cur_lr=1e-3, peak_lr=1e-3, fallback_train_ce=2.0
        )
        if n_ax == 1:
            assert dec.should_grow is True
            assert dec.val_lcb >= -1.5e-3
        else:
            # High autocorrelation + Bonferroni crit_t strictly lowers LCB & confirms conservative block
            assert dec.val_lcb < -1.5e-3
            assert dec.should_grow is False
            assert dec.reason in ("val_still_descending", "val_plateau_unconfirmed_nw")

    # 2. Fix #A3: Outgoing-edge Group Fisher (`P`, `W_out`) excludes `C_proj`/`R` & matches unit output gate
    torch.manual_seed(8)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig(window_size=6))
    x = torch.randint(0, 256, (2, 12))
    loss = m.forward_stage1_byte_lm(x).sum()
    loss.backward()
    ctrl.observe_step(m, float(loss.item()))
    scores, src = ctrl.get_unit_fisher_scores(m, 0)
    assert src == "group_fisher_ema" and scores.shape == (16,)
    assert float(scores.min().item()) >= 0.0

    # Verify C_proj/R gradient perturbation leaves outgoing Group Fisher untouched while matching P+W_out sq
    m.zero_grad(set_to_none=True)
    m.forward_stage1_byte_lm(x).sum().backward()
    assert (
        m.event_core.P.grad is not None
        and m.event_core.W_out.grad is not None
        and m.event_core.W_in.grad is not None
    )
    assert m.event_core.R.grad is not None
    expected_u = (
        (m.event_core.P.data[0, :16, :] * m.event_core.P.grad[0, :16, :]).sum(dim=1)
        + (m.event_core.W_out.data[0, :16, :8] * m.event_core.W_out.grad[0, :16, :8]).sum(dim=1)
        + (m.event_core.R.data[0, :, :16] * m.event_core.R.grad[0, :, :16]).sum(dim=0)
        + (m.event_core.W_in.data[0, :8, :16] * m.event_core.W_in.grad[0, :8, :16]).sum(dim=0)
    ).pow(2)
    expected_r = (
        (m.event_core.W_in.data[0, :8, :16] * m.event_core.W_in.grad[0, :8, :16]).sum(dim=1)
        + (m.event_core.W_out.data[0, :16, :8] * m.event_core.W_out.grad[0, :16, :8]).sum(dim=0)
    ).pow(2)
    if m.event_core.C_proj.grad is not None:
        m.event_core.C_proj.grad.add_(50.0)
    ctrl_ex = V7GrowthController(m.event_core.n_groups, V7GrowthConfig(window_size=6))
    ctrl_ex.observe_step(m, float(loss.item()))
    s_u_exact, _ = ctrl_ex.get_unit_fisher_scores(m, 0)
    s_r_exact, _ = ctrl_ex.get_rank_fisher_scores(m, 0)
    assert torch.allclose(s_u_exact, expected_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_r_exact, expected_r, atol=1e-5, rtol=1e-5)

    # 3. Fix #A2: AdamW-invariant slice update warmup via post-step coordinate interpolation
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    m.grow_serial_stage_neutral_(seed=31)
    s_new = cast(V7SerialResidualBlock, m.serial_stages[-1])
    warmup = V7ParamGroupWarmupManager(default_warmup_steps=4)
    g_idx = warmup.register_new_param_group(
        opt, list(s_new.parameters()), base_lr=0.05, weight_decay=0.0, warmup_steps=4
    )
    assert opt.param_groups[g_idx]["lr"] == pytest.approx(0.0125)

    p_r = m.event_core.R
    sl_mask = torch.zeros_like(p_r)
    sl_mask[0, :, 8:] = 1.0
    warmup.register_slice_mask(p_r, sl_mask, warmup_steps=4)
    r_before = p_r.detach().clone()
    opt.zero_grad(set_to_none=True)
    # Feed uniform gradient under AdamW: unwarmed update magnitude would be ~0.05 on both slices
    (p_r * torch.ones_like(p_r)).sum().backward()
    warmup.snapshot_pre_step()
    opt.step()
    warmup.step(0.05)
    delta_old = float((p_r.detach()[0, :, :8] - r_before[0, :, :8]).abs().mean().item())
    delta_new = float((p_r.detach()[0, :, 8:] - r_before[0, :, 8:]).abs().mean().item())
    assert delta_old > 0.01
    assert (delta_new / delta_old) == pytest.approx(0.25, rel=0.05)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        (p_r * torch.ones_like(p_r)).sum().backward()
        opt.step()
        warmup.step(0.05)
    assert warmup.active_count() == 0


def test_v7_endogenous_homeostatic_gates_autograd_and_paired_spsa() -> None:
    # 1. Training mode: exact autograd dL/dg_k matches finite differences & holds load-bearing at 0.5
    torch.manual_seed(9)
    m = TaijiEventGraphV7(_tiny_v7_cfg(d_model=64, head_dim=32, n_serial_stages=1, n_expr_layers=1))
    m.grow_serial_stage_neutral_(seed=41)
    s1 = cast(V7SerialResidualBlock, m.serial_stages[1])
    with torch.no_grad():
        s1.w_down.weight.uniform_(-0.2, 0.2)

    target = torch.randn(2, 12, 259) * 0.2
    x = torch.randint(0, 256, (2, 12))

    m.set_homeostatic_gate_("serial_stage", 1, 0.5)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m.zero_grad(set_to_none=True)
    lg_mid = m.forward_stage1_byte_lm(x)
    loss_mid = F.mse_loss(lg_mid, target)
    loss_mid.backward()
    sens = m.collect_sensitivity_grads()
    assert ("serial_stage", 1) in sens
    # Central finite-difference check at g=0.5 BEFORE mutating weights via opt.step()
    eps = 1e-3
    with torch.no_grad():
        m.set_homeostatic_gate_("serial_stage", 1, 0.5 + eps)
        l_plus = float(F.mse_loss(m.forward_stage1_byte_lm(x), target).item())
        m.set_homeostatic_gate_("serial_stage", 1, 0.5 - eps)
        l_minus = float(F.mse_loss(m.forward_stage1_byte_lm(x), target).item())
        m.set_homeostatic_gate_("serial_stage", 1, 0.5)
    fd_grad = (l_plus - l_minus) / (2.0 * eps)
    assert sens[("serial_stage", 1)] == pytest.approx(fd_grad, abs=1e-4, rel=1e-2)
    opt.step()
    # Non-parameter gates must remain untouched by AdamW!
    assert m.get_homeostatic_gates()["serial_stage_gates"][1] == pytest.approx(0.5)

    # Calibration controller driven by dL/dg holds at 0.5 on negative sens, rebounds on pressure
    cal = V7HomeostasisController(
        V7SelfCalibrationConfig(settle_steps=0, probe_step=0.25, resist_sens_thresh=1e-4)
    )
    cal.register_growth(
        m, "serial_stage", {"events": [{"new_idx": 1}]}, step=10, pre_growth_val=1.0
    )
    cal.tasks[0].components[0].gate = 0.5
    cal.tasks[0].components[0].sens_ema = -0.05
    cal.tasks[0].components[0].sens_obs = 1
    m.set_homeostatic_gate_("serial_stage", 1, 0.5)
    res_hold = cal.step_training_calibration(m, step=11)
    assert res_hold["transitions"][0]["action"] == "hold_equilibrium"
    assert m.get_homeostatic_gates()["serial_stage_gates"][1] == pytest.approx(0.5)
    reb = cal.try_rebound_resting_(m, force_pressure=True, step=12)
    assert reb["rebounded"] is True
    assert reb["to_gate"] == pytest.approx(0.75)

    # 2. Deployed living-entity ABBA paired SPSA (`+,-,-,+`) + multi-cycle threshold & high-risk abort (#A4b)
    m2 = TaijiEventGraphV7(_tiny_v7_cfg())
    m2.grow_expr_layer_neutral_(seed=42)  # index 1 (redundant neutral layer)
    spsa_ctrl = V7HomeostasisController(
        V7SelfCalibrationConfig(
            settle_steps=0,
            probe_step=0.5,
            resist_sens_thresh=1e-4,
            spsa_eta=0.05,
            min_spsa_cycles=2,
        )
    )
    spsa_ctrl.register_growth(
        m2, "expr_layer", {"events": [{"new_idx": 1}]}, step=1, pre_growth_val=1.0
    )

    # High-risk event before start is skipped without perturbing gate
    skip_res = spsa_ctrl.step_online_paired_spsa(
        m2, surprise=10.0, is_low_risk_or_idle=False, step=2
    )
    assert skip_res["skipped_high_risk"] is True
    assert m2.get_homeostatic_gates()["expr_layer_gates"][1] == pytest.approx(1.0)

    # Mid-cycle high-risk interruption cleanly aborts perturbation and restores base gate 1.0
    spsa_ctrl.step_online_paired_spsa(m2, surprise=0.0, is_low_risk_or_idle=True, step=3)
    spsa_ctrl.step_online_paired_spsa(m2, surprise=0.0, is_low_risk_or_idle=True, step=4)
    assert m2.get_homeostatic_gates()["expr_layer_gates"][1] != pytest.approx(1.0)
    abort_res = spsa_ctrl.step_online_paired_spsa(
        m2, surprise=9.0, is_low_risk_or_idle=False, step=5
    )
    assert abort_res["aborted_high_risk"] is True
    assert abort_res["spsa_stage"] == 0
    assert m2.get_homeostatic_gates()["expr_layer_gates"][1] == pytest.approx(1.0)

    # Single ABBA cycle (< min_spsa_cycles=2) collects estimate without premature step-down
    def _run_abba_cycle(base_step: int, offset: float) -> dict[str, object]:
        spsa_ctrl.step_online_paired_spsa(
            m2, surprise=0.0, is_low_risk_or_idle=True, step=base_step
        )
        out_r: dict[str, object] = {}
        for k_s in range(4):
            out_r = spsa_ctrl.step_online_paired_spsa(
                m2,
                surprise=offset + 0.4 * float(k_s),
                is_low_risk_or_idle=True,
                step=base_step + 1 + k_s,
            )
        return out_r

    r1 = _run_abba_cycle(10, 1.5)
    assert abs(cast(float, r1["beta_hat"])) < 1e-4
    assert r1["cycles_collected"] == 1 and r1["transitions"] == []
    assert m2.get_homeostatic_gates()["expr_layer_gates"][1] == pytest.approx(1.0)

    # Second ABBA cycle reaches min_spsa_cycles=2 and steps down 1.0 -> 0.5
    r2 = _run_abba_cycle(20, 2.5)
    assert cast(list[dict[str, object]], r2["transitions"])[0]["action"] == "spsa_step_down"
    assert m2.get_homeostatic_gates()["expr_layer_gates"][1] == pytest.approx(0.5)

    # Fresh 2 ABBA cycles at 0.5 descend 0.5 -> 0.0 and physically excise redundant expr_layer
    assert len(m2.expr_plane.expr_layers) == 2
    _run_abba_cycle(30, 3.0)
    r_ex = _run_abba_cycle(40, 4.0)
    assert len(cast(list[dict[str, object]], r_ex["excisions"])) == 1
    assert len(m2.expr_plane.expr_layers) == 1


def test_v7_full_22_rule_live_closed_loop_audit(tmp_path: Path) -> None:
    torch.manual_seed(10)
    m = TaijiEventGraphV7(_tiny_v7_cfg(max_contributions=6, max_weight_mass=3.0))
    sess = V7SubjectSession(m, max_chunk_bytes=8, late_tolerance_s=2.0)

    # #3, #4, #8, #10, #18 + compute-budget awareness in op_option_step
    sess.goal_tree.add_goal("root", "solve task", resource_lock="arm")
    with pytest.raises(RuntimeError):
        sess.goal_tree.add_goal("conflict", "steal arm", resource_lock="arm")
    m.configure_for_device(0.5)
    res1 = sess.admit_and_step_event(
        event_id="ev_1",
        t_observed=1.0,
        t_received=1.0,
        u_n=torch.randn(64),
        goal_id="root",
        source_id="cam",
        quality=EvidenceQualityTuple(credibility=None, task_relevance=1.0, learnability=1.0),
        object_refs=("obj:box",),
        save_derived_conclusion=True,
    )
    assert len(sess.conclusions.active_conclusions()) == 1
    assert res1["proposal"].object_refs == ("obj:box",)
    m.configure_for_device(1.0)
    sess.settle_receipt(
        receipt_id="rc1",
        t_occurred=0.5,
        reward=2.0,
        goal_id="root",
        source_id="cam",
        verified_correct=True,
    )
    assert sess.goal_tree.goals["root"].env_confirmed_done is True

    # #5 & #6: streaming + preemption + late replay / verify
    st_res = sess.feed_text_stream("s1", b"abcdefgh1234", is_final=True)
    assert st_res["segments_processed"] == 2
    sess2 = V7SubjectSession(m, late_tolerance_s=2.0)
    sess2.admit_and_step_event(event_id="t2", t_observed=2.0, t_received=2.0, u_n=torch.randn(64))
    late_ok = sess2.admit_and_step_event(
        event_id="t1", t_observed=1.0, t_received=2.1, u_n=torch.randn(64)
    )
    assert late_ok["replayed_events"] >= 2
    very_late = sess2.admit_and_step_event(
        event_id="old", t_observed=-10.0, t_received=2.5, u_n=torch.randn(64)
    )
    assert very_late["proposal"].tool_name == "verify"

    # #9, #11, #12 + write-side dormant head skip & wake-up
    st = m.init_state()
    m.set_homeostatic_gate_("evidence_head", 1, 0.0)
    st, ed_info = m.op_evidence_edit(
        st, action="add", record_id="dormant_rec", raw_vec=torch.randn(64), access_scope="public"
    )
    assert ed_info["skipped_dormant_heads"] == [1]
    assert torch.equal(st.A[1], torch.zeros_like(st.A[1]))
    m.set_homeostatic_gate_("evidence_head", 1, 1.0)
    st, wk_info = m.migrate_enc_rev_(st, bump_if_changed=False)
    assert wk_info["woken_dormant"] == 1
    assert float(st.A[1].abs().sum().item()) > 0.0

    # #7, #8 fallback, #16, #17, #19 IS update across structural growth
    wp = m.predict_world(st, torch.zeros(64), torch.zeros(64), dt=0.0)
    tgt_d, l_d = world_duration_target_and_loss(wp["pred_log1p_duration"], 0.0)
    assert float(tgt_d.item()) == 0.0 and torch.isfinite(l_d)
    assert (
        len(
            m.imagine_rollout(
                st,
                goal=torch.randn(64),
                actions=[torch.randn(64)],
                dts=[0.1],
                drives=torch.zeros(5),
            )
        )
        == 1
    )

    out_fb = m.op_option_step(
        st,
        drives=torch.zeros(5),
        legal_mask=torch.zeros(len(V7_OPTION_KINDS), dtype=torch.bool),
        costs=torch.zeros(len(V7_OPTION_KINDS)),
        deadlines=torch.ones(len(V7_OPTION_KINDS)),
    )
    assert bool(out_fb["all_illegal_fallback"].item()) is True
    assert float(out_fb["joint_log_prob"].item()) == pytest.approx(
        joint_behavior_log_prob(
            float(out_fb["log_p_template"].item()), float(out_fb["log_p_args"].item())
        ),
        rel=1e-5,
    )
    comp_opt = compute_v5_option_losses(
        opt_out=out_fb,
        chosen_idx=int(out_fb["chosen_idx"].item()),
        td_target_detached=torch.tensor(1.0),
        failed_within_horizon=0.0,
        term_action=1.0,
        cont_return_detached=torch.tensor(1.0),
    )
    assert torch.isfinite(comp_opt["loss"])

    m.grow_bus_dim_neutral_(32, seed=51)
    sess.align_after_bus_growth_(32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    upd = sess.update_policy_on_trajectories(opt, allow_off_policy_is=True)
    assert upd["updated"] == 3 and upd["used_is"] == 3 and math.isfinite(upd["loss"])

    # #20 cross-event joint window + #22 safe segment budget + #21 save/load subject
    cw = m.forward_cross_event_window(
        [
            {
                "dt": 0.2,
                "u_n": torch.randn(96),
                "target_u_next": torch.randn(96),
                "true_duration_s": 0.5,
                "evidence_vec": torch.randn(96),
                "mem_query": torch.randn(96),
                "mem_target": torch.randn(96),
                "byte_ids": [65, 66, 67, 68],
                "work_microsteps": 1,
            }
        ]
    )
    cw["loss"].backward()
    assert m.event_core.R.grad is not None and m.expr_plane.expr_lm_head.weight.grad is not None

    safe_abort = sess.run_shadow_rebuild_or_migration(
        [1, 2, 3],
        lambda idx: setattr(sess.state, "event_seq", sess.state.event_seq + (1 if idx == 2 else 0)),
    )
    assert safe_abort["committed"] is False
    sub_path = tmp_path / "v7_subject.pt"
    m.save_subject(sub_path, sess.state)
    m_re, st_re = TaijiEventGraphV7.load_subject(sub_path)
    assert m_re.cfg.d_model == 96 and st_re.subject_id == sess.state.subject_id


def test_v7_stage1_byte_budget_cadence_and_multipair_cross_event() -> None:
    from scripts.training.distill_v6_to_v7_stage1 import (
        _compute_cross_event_window_loss_v7,
        _resolve_byte_budget_cadence,
    )

    c_ref = _resolve_byte_budget_cadence(
        batch_size=32, seq_len=512, eval_every=200, cross_event_every=20, elastic_every=25
    )
    assert c_ref["eval_every"] == 200
    assert c_ref["cross_event_every"] == 20
    assert c_ref["cross_event_pairs"] == 1
    assert c_ref["elastic_every"] == 25
    assert c_ref["observe_every"] == 10

    # 4x batch size keeps byte budget per eval/cross-event/elastic/observe invariant
    c_4x = _resolve_byte_budget_cadence(
        batch_size=128, seq_len=512, eval_every=200, cross_event_every=20, elastic_every=25
    )
    assert c_4x["eval_every"] == 50
    assert c_4x["cross_event_every"] == 5
    assert c_4x["cross_event_pairs"] == 1
    assert c_4x["elastic_every"] == 6
    assert c_4x["observe_every"] == 2
    assert c_4x["val_select_batches"] == 3
    assert c_4x["val_ctrl_batches"] == 3
    assert c_4x["grow_probe_batches"] == 2

    # Very large batch (>= 20x ref rate) triggers every step and scales pairs automatically
    c_big = _resolve_byte_budget_cadence(
        batch_size=512, seq_len=1024, eval_every=200, cross_event_every=10, elastic_every=25
    )
    assert c_big["cross_event_every"] == 1
    assert c_big["cross_event_pairs"] == 3

    torch.manual_seed(7)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    inp = torch.randint(0, 256, (6, 24), dtype=torch.long)
    out = _compute_cross_event_window_loss_v7(m, inp, n_pairs=3)
    assert out["n_pairs"] == 3 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in m.cognitive.parameters()
    )


def test_v7_balanced_growth_cap_and_macro_rotation() -> None:
    torch.manual_seed(11)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    cfg = V7GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        max_units_per_d_model=1.0,
        max_consecutive_unit_growths=2,
        bus_dim_step=32,
    )
    ctrl = V7GrowthController(m.event_core.n_groups, cfg)

    def _prime_plateau() -> None:
        ctrl.val_window = [2.0, 2.0, 2.0]
        ctrl.train_window = [2.0, 2.0, 2.0]
        ctrl.bus_static_coh = 0.8
        ctrl.bus_static_obs = 2
        for st in ctrl.group_stats:
            st.observations = 10
            st.ema_grad_mean = 1.0
            st.ema_saturation = 1.0
            st.ema_unit_util = 1.0
            st.static_coh = 0.8
            st.static_obs = 2

    # Two consecutive unit growths trigger, then the 3rd yields to macro (expr_layer)
    axes_seen: list[str] = []
    for i in range(5):
        _prime_plateau()
        dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
        assert dec.should_grow, f"step {i} failed: {dec.reason}"
        axes_seen.append(dec.axis)
        ctrl.apply_growth_plan(m, dec, seed=100 + i)

    assert axes_seen[:3] == ["units", "units", "expr_layer"], axes_seen
    assert len(m.expr_plane.expr_layers) == 2

    # When all groups hit the d_model-relative unit cap, macro axes rotate: serial_stage -> bus_dim
    for gi in range(m.event_core.n_groups):
        m.event_core.u_counts[gi] = m.cfg.d_model
        ctrl.group_stats[gi].rank_locked = True
    macro_axes: list[str] = []
    for i in range(2):
        _prime_plateau()
        dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
        assert dec.should_grow, f"macro step {i} failed: {dec.reason}"
        macro_axes.append(dec.axis)
        ctrl.apply_growth_plan(m, dec, seed=200 + i)
    assert macro_axes == ["serial_stage", "bus_dim"], macro_axes
    assert len(m.serial_stages) == 2
    assert m.cfg.d_model == _tiny_v7_cfg().d_model + 32


def test_v7_rank_growth_joins_consecutive_unit_yield() -> None:
    torch.manual_seed(12)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    cfg = V7GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        max_units_per_d_model=0.25,
        max_consecutive_unit_growths=2,
        max_rec_rank_ratio=4.0,
        bus_dim_step=32,
    )
    ctrl = V7GrowthController(m.event_core.n_groups, cfg)

    def _prime_plateau() -> None:
        ctrl.val_window = [2.0, 2.0, 2.0]
        ctrl.train_window = [2.0, 2.0, 2.0]
        ctrl.bus_static_coh = 0.8
        ctrl.bus_static_obs = 2
        for st in ctrl.group_stats:
            st.observations = 10
            st.ema_grad_mean = 1.0
            st.ema_saturation = 1.0
            st.ema_unit_util = 1.0
            st.static_coh = 0.8
            st.static_obs = 2

    # The d_model-relative cap (0.25 * 64) pins every group at its initial
    # u_per_group=16, so rec_rank is the only micro axis left. It must yield to
    # the macro rotation after two windows, even though its rank headroom
    # (ratio=4.0 -> r_cap=64) is far from exhausted.
    axes_seen: list[str] = []
    for i in range(3):
        _prime_plateau()
        dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
        assert dec.should_grow, f"step {i} failed: {dec.reason}"
        axes_seen.append(dec.axis)
        ctrl.apply_growth_plan(m, dec, seed=300 + i)
    assert axes_seen == ["rec_rank", "rec_rank", "expr_layer"], axes_seen
    assert len(m.expr_plane.expr_layers) == 2


def _prime_v7_plateau(ctrl: V7GrowthController) -> None:
    ctrl.val_window = [2.0, 2.0, 2.0]
    ctrl.train_window = [2.0, 2.0, 2.0]
    ctrl.bus_static_coh = 0.8
    ctrl.bus_static_obs = 2
    for st in ctrl.group_stats:
        st.observations = 10
        st.ema_grad_mean = 1.0
        st.ema_saturation = 1.0
        st.ema_unit_util = 1.0
        st.static_coh = 0.8
        st.static_obs = 2


def test_v7_prune_feedback_rebases_windows_and_seeds_from_lineage() -> None:
    ctrl = V7GrowthController(3, V7GrowthConfig(unlock_val_shift=0.05))

    # A val-neutral prune rebases the plateau windows and keeps their trend exactly.
    ctrl.val_window = [2.0, 1.9, 1.8, 1.7]
    ctrl.train_window = [2.1, 2.0, 1.9, 1.8]
    ctrl.shift_windows(0.0005)
    prev = ctrl.val_window[:-1]
    deltas = [b - a for a, b in zip(prev, ctrl.val_window[1:], strict=True)]
    assert deltas == pytest.approx([-0.1, -0.1, -0.1])
    assert ctrl.val_window[-1] == pytest.approx(1.7005)
    assert ctrl.train_window[0] == pytest.approx(2.1005)

    # Only original units dropped: not a verdict on growth. Grown units dropped: it is.
    assert ctrl.record_prune_feedback({0: ["g0_u1", "g0_u4"]}) == {0: {"grown_removed": 0}}
    assert ctrl.micro_verification_failed is False
    grown_prune = {1: ["g1_u3", "g1_b12/0", "g1_b12/7"]}
    assert ctrl.record_prune_feedback(grown_prune, {1: 2}) == {1: {"grown_removed": 2}}
    assert ctrl.micro_verification_failed is True

    # The verdict survives a resume through the persisted lineage ...
    assert V7GrowthController(3).seed_micro_yield_from_lineage(
        [
            {"op": "grow_units_neutral", "group_idx": 1},
            {"op": "prune_units_equal_standing", "group_idx": 3, "removed_unit_ids": ["g3_u1"]},
            {"op": "prune_units_equal_standing", "group_idx": 1, "removed_unit_ids": ["g1_b7/2"]},
        ]
    )
    # ... unless a growth happened after the prune, or only original units were dropped.
    assert not V7GrowthController(3).seed_micro_yield_from_lineage(
        [
            {"op": "prune_units_equal_standing", "group_idx": 1, "removed_unit_ids": ["g1_b7/2"]},
            {"op": "grow_serial_stage_neutral"},
        ]
    )
    assert not V7GrowthController(3).seed_micro_yield_from_lineage(
        [{"op": "prune_units_equal_standing", "group_idx": 1, "removed_unit_ids": ["g1_u0"]}]
    )


def test_v7_failed_micro_verification_yields_to_macro_once() -> None:
    torch.manual_seed(13)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    ctrl = V7GrowthController(
        m.event_core.n_groups, V7GrowthConfig(window_size=4, cooldown_evals=0)
    )
    ctrl.micro_verification_failed = True
    _prime_v7_plateau(ctrl)
    dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
    assert dec.should_grow and dec.axis == "expr_layer"
    ctrl.apply_growth_plan(m, dec, seed=301)
    assert ctrl.micro_verification_failed is False
    assert len(m.expr_plane.expr_layers) == 2

    # The yield is consumed by that window: pressure-driven width growth is back next.
    _prime_v7_plateau(ctrl)
    dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
    assert dec.should_grow and dec.axis == "units"


def test_v7_cohort_fisher_retention_locks_width_then_deepens_rank() -> None:
    torch.manual_seed(14)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    cfg = V7GrowthConfig(window_size=4, cooldown_evals=0, cohort_verify_steps=100)
    ctrl = V7GrowthController(m.event_core.n_groups, cfg)
    g = 0
    st = ctrl.group_stats[g]

    def _grow_cohort(born: int, seed: int, live: bool) -> None:
        ev = m.grow_units_neutral_(g, 8, seed=seed)
        dec = V7GrowthDecision(should_grow=True, reason="t", axis="units", deltas={g: 8})
        ctrl.register_cohorts(m, dec, {"events": [ev]}, step=born)
        assert ctrl._verify_cohorts(m, born + 99) == []  # not of age yet: no verdict
        n = int(m.event_core.u_counts[g])
        st.ema_unit_fisher = torch.ones(n)
        if not live:
            st.ema_unit_fisher[n - 8 :] = 1e-6  # far below the group's live floor

    _grow_cohort(1000, seed=7, live=False)
    v = ctrl._verify_cohorts(m, 1100)
    assert [(x["kind"], x["retention"], x["ineffective"]) for x in v] == [("unit", 0.0, True)]
    assert st.consecutive_ineffective_units == 1 and not st.units_locked
    assert ctrl.micro_verification_failed is True

    _grow_cohort(2000, seed=8, live=False)
    ctrl._verify_cohorts(m, 2100)
    assert st.consecutive_ineffective_units == 2 and st.units_locked is True
    assert st.units_lock_reason == "cohort_retention(2)"

    # Locked width escalates to rank deepening: no pressure needed, only `u_blocked`.
    ctrl.micro_verification_failed = False
    _prime_v7_plateau(ctrl)
    for other in ctrl.group_stats[1:]:
        other.ema_unit_util = 0.0  # silence the remaining groups
    dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
    assert dec.should_grow and dec.axis == "rec_rank"
    assert set(dec.deltas) == {g} and dec.group_pressures[g] == 0.0

    # A rank cohort that never reaches the live floor starts the rank streak too.
    r_ev = m.grow_rec_rank_neutral_(g, dec.deltas[g], seed=9)
    ctrl.register_cohorts(m, dec, {"events": [r_ev]}, step=3000)
    n_r = int(m.event_core.r_counts[g])
    st.ema_rank_fisher = torch.ones(n_r)
    st.ema_rank_fisher[n_r - dec.deltas[g] :] = 0.0
    v = ctrl._verify_cohorts(m, 3100)
    assert [(x["kind"], x["ineffective"]) for x in v] == [("rank", True)]
    assert st.consecutive_ineffective_rank == 1 and not st.rank_locked

    # A live cohort clears the streak and lets the demand scale recover.
    st.consecutive_ineffective_units = 1
    st.effective_demand_scale = 0.5
    _grow_cohort(4000, seed=10, live=True)
    v = ctrl._verify_cohorts(m, 4100)
    assert v[0]["ineffective"] is False
    assert st.consecutive_ineffective_units == 0
    assert st.effective_demand_scale == pytest.approx(0.575)


def test_v7_step_based_settle_waits_for_measurable_gate_sensitivity() -> None:
    torch.manual_seed(15)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    m.grow_serial_stage_neutral_(seed=41)
    cfg = V7SelfCalibrationConfig(settle_steps=1, settle_min_steps=1000, settle_max_steps=2000)

    # Awake and load-bearing once the minimum horizon is reached: probe starts and holds.
    cal = V7HomeostasisController(cfg)
    cal.register_growth(
        m, "serial_stage", {"events": [{"new_idx": 1}]}, step=500, pre_growth_val=1.0
    )
    comp = cal.tasks[0].components[0]
    assert comp.status == "settling"
    for s in (501, 1000, 1499):
        cal.step_training_calibration(m, step=s)
        assert comp.status == "settling"
    comp.sens_ema, comp.sens_obs = -0.05, 3
    res = cal.step_training_calibration(m, step=1500)
    assert res["transitions"][0]["action"] == "hold_equilibrium"
    assert comp.status == "resting_equilibrium" and comp.gate == pytest.approx(1.0)

    # Still a no-op at the minimum: keeps settling (never probes a block that cannot resist)
    # up to the cap, where it is probed like any other block.
    cal2 = V7HomeostasisController(cfg)
    cal2.register_growth(
        m, "serial_stage", {"events": [{"new_idx": 1}]}, step=0, pre_growth_val=1.0
    )
    comp2 = cal2.tasks[0].components[0]
    assert cal2.step_training_calibration(m, step=1500)["transitions"] == []
    assert comp2.status == "settling"
    res = cal2.step_training_calibration(m, step=2000)
    assert res["transitions"][0]["action"] == "step_down"
    assert m.get_homeostatic_gates()["serial_stage_gates"][1] == pytest.approx(0.75)


def test_v7_axis_lock_resets_on_success_and_unlocks_on_val_shift() -> None:
    ctrl = V7GrowthController(3, V7GrowthConfig(unlock_val_shift=0.05))
    ctrl.record_calibration_feedback("serial_stage", 0.0)
    ctrl.record_calibration_feedback("serial_stage", 1.0)  # a retained growth clears the streak
    ctrl.record_calibration_feedback("serial_stage", 0.0)
    assert "serial_stage" not in ctrl.axis_locked
    ctrl.last_val_loss = 1.50
    ctrl.record_calibration_feedback("serial_stage", 0.0)
    assert ctrl.axis_locked.get("serial_stage", "").startswith("zero_retention_excised(2)")
    ctrl._unlock_axes_on_val_shift(1.46)  # 0.04 better: same regime, stays locked
    assert "serial_stage" in ctrl.axis_locked
    ctrl._unlock_axes_on_val_shift(1.45)  # 0.05 better: the axis may be retried
    assert "serial_stage" not in ctrl.axis_locked


def test_v7_unit_credit_birth_directions_maximise_first_step_gradient() -> None:
    torch.manual_seed(21)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g, d = 0, int(m.cfg.d_model)
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig())
    # Synthetic bypass gradient with a known spectrum: 10, 5, 2, then a noise floor.
    gen = torch.Generator().manual_seed(5)
    q_u, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    q_v, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    spec = torch.zeros(d)
    spec[:3] = torch.tensor([10.0, 5.0, 2.0])
    spec[3:] = torch.linspace(0.4, 0.1, d - 3)
    credit = (q_u * spec) @ q_v.T
    ctrl.group_stats[g].static_credit_mat = credit

    dirs, meta = ctrl.get_credit_directions(m, g, max_rank=2)
    assert dirs is not None
    assert meta["credit_source"] == "w_w_grad" and meta["credit_rank"] == 2
    total = float(spec.pow(2).sum())
    assert meta["credit_energy_explained"] == pytest.approx(125.0 / total, abs=1e-4)
    # A newborn's first-step gradient norm is `||grad W_w @ p|| / 2`: the top two directions.
    assert (credit @ dirs).norm(dim=0).tolist() == pytest.approx([10.0, 5.0], rel=1e-3)
    random_dirs = torch.linalg.qr(torch.randn(d, 4, generator=gen)).Q
    assert float((credit @ random_dirs).norm(dim=0).max()) < 4.0
    # Only coherent directions carry credit (s >= 0.1 * s_max); the rest fall back to random.
    assert ctrl.get_credit_directions(m, g, max_rank=8)[1]["credit_rank"] == 3
    assert ctrl.get_credit_directions(m, g + 5, max_rank=2)[0] is None
    ctrl.group_stats[1].static_credit_mat = torch.zeros(d, d)
    assert ctrl.get_credit_directions(m, 1, max_rank=2)[0] is None
    # A narrower active band (device profile) is embedded, not discarded.
    ctrl.group_stats[2].static_credit_mat = credit[: 2 * d // 3, : 2 * d // 3]
    narrow = ctrl.get_credit_directions(m, 2, max_rank=1)[0]
    assert narrow is not None and narrow.shape == (d, 1)
    assert float(narrow[2 * d // 3 :].abs().max()) == 0.0

    # Real model: the birth is function-preserving, at the live output scale, on the credit axes.
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    core = m.event_core
    u0 = int(core.u_counts[g])
    p_scale = V7GrowthController.live_unit_p_scale(m, g)
    with torch.no_grad():
        base_lg = m.forward_stage1_byte_lm(x)
    ev = m.grow_units_neutral_(g, 2, seed=5, credit_directions=dirs, p_scale=p_scale)
    assert ev["p_scale"] == pytest.approx(p_scale)
    with torch.no_grad():
        assert torch.allclose(base_lg, m.forward_stage1_byte_lm(x), atol=1e-6, rtol=1e-6)
    assert core.P.data[g, u0:, :].norm(dim=1).tolist() == pytest.approx(
        [p_scale, p_scale], rel=1e-5
    )
    aligned = (core.P.data[g, u0:, :] / p_scale) @ dirs  # QR may flip signs, never directions
    assert torch.allclose(aligned.abs(), torch.eye(2), atol=1e-4)

    # The controller wires it end to end; the opt-outs restore the legacy birth exactly.
    dec = V7GrowthDecision(should_grow=True, reason="t", axis="units", deltas={g: 1})
    applied = ctrl.apply_growth_plan(m, dec, seed=77)
    birth = cast(dict[str, Any], applied["unit_birth"][str(g)])
    assert birth["credit_source"] == "w_w_grad" and birth["credit_rank"] == 1
    u1 = int(core.u_counts[g])
    assert float(core.P.data[g, u1 - 1].norm()) == pytest.approx(birth["p_scale"], abs=1e-4)
    legacy = V7GrowthController(
        core.n_groups, V7GrowthConfig(unit_credit_init=False, unit_p_scale_align=False)
    )
    legacy.group_stats[g].static_credit_mat = credit
    off = legacy.apply_growth_plan(m, dec, seed=78)
    assert off["unit_birth"][str(g)]["credit_source"] == "disabled"
    assert float(core.P.data[g, int(core.u_counts[g]) - 1].norm()) == pytest.approx(1.0, abs=1e-5)


def test_v7_young_cohorts_survive_prunes_and_resumes() -> None:
    torch.manual_seed(22)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    cfg = V7GrowthConfig(cohort_verify_steps=2000)
    ctrl = V7GrowthController(m.event_core.n_groups, cfg)
    g = 0
    core = m.event_core
    u0, r0 = int(core.u_counts[g]), int(core.r_counts[g])
    dec = V7GrowthDecision(should_grow=True, reason="t", axis="units", deltas={g: 6})
    ctrl.apply_growth_plan(m, dec, seed=3)
    ctrl.register_cohorts(m, dec, {"events": m.growth_lineage[-1:]}, step=10_000)
    r_dec = V7GrowthDecision(should_grow=True, reason="t", axis="rec_rank", deltas={g: 2})
    ctrl.register_cohorts(
        m, r_dec, {"events": [m.grow_rec_rank_neutral_(g, 2, seed=4)]}, step=10_000
    )
    for ev in m.growth_lineage[-2:]:
        ev["step"] = 10_000  # the training script stamps the optimizer step on every birth
    young = list(range(u0, u0 + 6))
    assert ctrl.protected_units(g, 11_999) == young
    assert ctrl.protected_units(g, 12_000) == []  # of age: judged like everyone else
    assert ctrl.protected_ranks(g, 11_999) == [r0, r0 + 1]
    assert ctrl.protected_ranks(g, 12_000) == []

    # The newborns score lowest, but the equal-prune cannot touch them before they are of age.
    scores = torch.cat([torch.arange(1, u0 + 1, dtype=torch.float32), torch.zeros(6)])
    ev = m.prune_units_equal_standing_(
        g, scores, prune_k=8, protected=ctrl.protected_units(g, 10_500)
    )
    assert len(ev["removed_unit_ids"]) == 2  # only old units go; the six newborns stay
    assert all(uid.startswith(f"g{g}_u") for uid in ev["removed_unit_ids"])
    assert int(core.u_counts[g]) == u0 + 4

    # The prune only moved older units: the cohort is rebased, not dropped.
    fb = ctrl.record_prune_feedback(
        {g: ev["removed_unit_ids"]},
        {},
        keep_units_by_group={g: list(ev["keep_indices"])},
    )
    assert fb == {g: {"grown_removed": 0}} and ctrl.micro_verification_failed is False
    u_now = int(core.u_counts[g])
    young = list(range(u_now - 6, u_now))
    assert ctrl.protected_units(g, 10_600) == young
    assert ctrl.protected_ranks(g, 10_600) == [r0, r0 + 1]  # the other axis is untouched
    ctrl.group_stats[g].ema_unit_fisher = torch.ones(u_now)
    verdicts = ctrl._verify_cohorts(m, 12_000)
    assert len(verdicts) == 1
    assert {k: verdicts[0][k] for k in ("step", "group", "kind", "age_steps")} == {
        "step": 12_000,
        "group": g,
        "kind": "unit",
        "age_steps": 2000,
    }
    assert verdicts[0]["retention"] == 1.0 and verdicts[0]["ineffective"] is False
    assert (verdicts[0]["lo"], verdicts[0]["hi"]) == (u_now - 6, u_now)
    assert verdicts[0]["median_r_norm"] == 0.0  # neutral births leave the input edges at zero
    assert verdicts[0]["live_r_norm"] > 0.0
    # Without the keep list the range is no longer addressable: the verdict is dropped.
    ctrl.register_cohorts(m, dec, {"events": [{"group_idx": g, "k_new": 1}]}, step=12_100)
    assert ctrl.record_prune_feedback({g: ["g0_u1"]}) == {g: {"grown_removed": 0}}
    assert ctrl.group_stats[g].cohorts == []

    # A resume loses controller state: still-young births are rebuilt from the lineage ...
    fresh = V7GrowthController(core.n_groups, cfg)
    assert fresh.seed_cohorts_from_lineage(m, m.growth_lineage, step=10_700) == 1
    assert fresh.protected_ranks(g, 10_700) == [r0, r0 + 1]
    assert fresh.seed_cohorts_from_lineage(m, m.growth_lineage, step=12_000) == 0
    # ... but a birth followed by a prune of the same axis is no longer addressable.
    assert fresh.protected_units(g, 10_700) == []
    m2 = TaijiEventGraphV7(_tiny_v7_cfg())
    fresh2 = V7GrowthController(m2.event_core.n_groups, cfg)
    d2 = V7GrowthDecision(should_grow=True, reason="t", axis="units", deltas={g: 4})
    fresh2.apply_growth_plan(m2, d2, seed=9)
    assert fresh2.seed_cohorts_from_lineage(m2, m2.growth_lineage, step=18_000) == 0  # un-stamped
    for ev2 in m2.growth_lineage:
        ev2["step"] = 17_000
    assert fresh2.seed_cohorts_from_lineage(m2, m2.growth_lineage, step=18_000) == 1
    assert fresh2.protected_units(g, 18_999) == [16, 17, 18, 19]
    assert fresh2.protected_units(g, 19_000) == []


def test_v7_unit_birth_gradient_leads_with_bypass_credit_then_lag_terms() -> None:
    """`grad R_new = (1 - c) (sum_k h_k M_k) p`: `M_0` is the bypass gradient `grad W_w`,
    `M_k` the lag-k input/output gradient cross-correlation and `h` the response of the
    newborn's own loop (`Z_next = c Z + (1 - c) tanh(v - b_s A)`, `A_next = (1 - eta) A +
    eta Z_next`; see `birth_loop_kernel`). The leading term is `(grad W_w) @ p / 2`.
    """
    torch.manual_seed(24)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g = 0
    core = m.event_core
    u0 = int(core.u_counts[g])
    m.grow_units_neutral_(g, 2, seed=6)
    m.train()
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)

    def _birth_grad(one_minus_c: float) -> tuple[torch.Tensor, torch.Tensor]:
        m.zero_grad(set_to_none=True)
        logits = m.forward_stage1_byte_lm(x[:, :-1])
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)).backward()
        assert core.W_w.grad is not None and core.R.grad is not None
        assert core.P.grad is not None
        return (
            core.R.grad[g][:, u0:],
            one_minus_c * (core.W_w.grad[g] @ core.P.data[g, u0:, :].T),
        )

    # In the loop-intact model the leading term dominates; the lag terms are the remainder.
    got, want = _birth_grad(0.5)
    assert float(F.cosine_similarity(got.flatten(), want.flatten(), dim=0)) > 0.99
    assert core.P.grad is not None
    assert float(core.P.grad[g, u0:, :].abs().max()) == 0.0  # own output edge: 2nd order

    # Per step, exactly: `dL/dr_new = (g_c . p + G_in) / 2`. Only the first term depends on `p`.
    d = int(m.cfg.d_model)
    u_m, r_m = int(max(core.u_counts)), int(max(core.r_counts))
    names = (
        "KVQP_w",
        "Pm_w",
        "RCLW_w",
        "W_out_w",
        "W_in_w",
        "P_w",
        "c_b",
        "L_b",
        "W_b",
        "b_s",
        "eta_s",
    )
    kw = dict(zip(names, core.prepare_packed_weights(d_a=d, u_m=u_m, r_m=r_m), strict=True))
    h0 = torch.randn(core.n_groups, 3, d)
    z0 = torch.zeros(core.n_groups, 3, u_m)
    a0 = torch.zeros(core.n_groups, 3, u_m)
    q0, x0 = torch.randn(core.n_groups, 3, d), torch.randn(core.n_groups, 3, d)
    g_h, g_a = torch.randn_like(h0), torch.randn_like(a0)
    g_z = torch.zeros_like(z0)
    g_z[g, :, u0] = torch.linspace(-1.0, 1.0, 3)  # arbitrary upstream state gradient

    def _residual(p_row: torch.Tensor) -> torch.Tensor:
        core.P.data[g, u0] = p_row
        h_n, z_n, a_n = core.step_patch_batched(
            h0, z0, a0, q0, x0, u_m=u_m, d_a=d, d_ref=1.0, energy_ratio=1.0, **kw
        )
        r_grad, w_grad = torch.autograd.grad(
            [h_n, z_n, a_n], [core.R, core.W_w], grad_outputs=[g_h, g_z, g_a]
        )
        return r_grad[g][:, u0] - 0.5 * (w_grad[g] @ p_row)

    res = [_residual(torch.eye(d)[3]), _residual(torch.eye(d)[11] * 2.0)]
    assert float(res[0].norm()) > 0.0
    assert torch.allclose(res[0], res[1], atol=1e-5, rtol=1e-4)

    # Cut the loop (c -> 0, eta -> 0): `1 - c -> 1` and the bypass term is the whole gradient.
    core.c_bias.data[g, u0:] = -30.0
    core.eta_raw.data[g, u0:] = -30.0
    got, want = _birth_grad(1.0)
    assert float(F.cosine_similarity(got.flatten(), want.flatten(), dim=0)) > 1 - 1e-5
    assert float(got.norm() / want.norm()) == pytest.approx(1.0, rel=1e-4)


def test_v7_birth_loop_kernel_is_a_zero_sum_second_order_response() -> None:
    h = birth_loop_kernel(64)
    eta = 1.0 / (1.0 + math.e)
    assert h[0] == 1.0  # the leading term ...
    assert h[1] == pytest.approx(0.5 - eta * 0.5)  # ... then the retained state less the adaptation
    assert sum(h) == pytest.approx(1.0, abs=1e-9)  # 1 / ((1 - c) (1 + b_s)): no DC gain
    a, b = 1.0 - eta + 0.5 - eta * 0.5, 0.5 * (1.0 - eta)
    for k in range(2, 24):
        assert h[k] == pytest.approx(a * h[k - 1] - b * h[k - 2])
    assert math.sqrt(b) == pytest.approx(0.6046, abs=1e-3)  # pole radius: ~14-step ringing
    # A frozen loop is the bare leading term.
    assert birth_loop_kernel(4, c=0.0, eta=0.0) == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert birth_loop_kernel(0) == [1.0]


def test_v7_unit_birth_size_follows_the_residual_spectrum() -> None:
    torch.manual_seed(27)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g, d = 0, 64
    cfg = V7GrowthConfig(window_size=4, cooldown_evals=0, credit_energy_floor=0.03)
    ctrl = V7GrowthController(m.event_core.n_groups, cfg)
    # Residual spectrum: a dominant direction, one strong, one right at the energy floor
    # (0.18^2 = 0.0324), then a tail far below it.
    q_u, _ = torch.linalg.qr(torch.randn(d, d))
    q_v, _ = torch.linalg.qr(torch.randn(d, d))
    spec = torch.full((d,), 0.05)
    spec[:4] = torch.tensor([1.0, 0.4, 0.18, 0.1])
    credit = (q_u * spec) @ q_v.T
    ctrl.group_stats[g].static_credit_mat = credit
    assert ctrl.credit_birth_cap(g) == 3
    assert ctrl.credit_birth_cap(g + 1) > 16  # no credit matrix yet: no cap
    ctrl.group_stats[g].static_credit_mat = torch.zeros(d, d)
    assert ctrl.credit_birth_cap(g) > 16  # a dead matrix must not starve the group
    open_ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig(credit_energy_floor=0.0))
    open_ctrl.group_stats[g].static_credit_mat = credit
    assert open_ctrl.credit_birth_cap(g) > 16  # floor 0 opts out
    random_ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig(unit_credit_init=False))
    random_ctrl.group_stats[g].static_credit_mat = credit
    assert random_ctrl.credit_birth_cap(g) > 16  # a random birth has no ordering to cap
    ctrl.group_stats[g].static_credit_mat = credit

    # The plan honours it: a pressed group asks for its usual share and gets the credit rank.
    _prime_v7_plateau(ctrl)
    for other in ctrl.group_stats[1:]:
        other.ema_unit_util = 0.0  # silence the remaining groups
    dec = ctrl.evaluate_and_plan(m, val_loss=2.0, cur_lr=1e-3, peak_lr=1e-3)
    assert dec.should_grow and dec.axis == "units"
    assert dec.deltas == {g: 3}
    applied = ctrl.apply_growth_plan(m, dec, seed=11)
    assert applied["unit_birth"][str(g)]["birth_cap"] == 3
    assert applied["events"][0]["k_new"] == 3


def test_v7_unit_birth_gradient_is_the_loop_weighted_lag_sum_end_to_end() -> None:
    """The full formula, checked against autograd on the real step (not a re-implementation)."""
    torch.manual_seed(25)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g = 0
    core = m.event_core
    u0, d = int(core.u_counts[g]), int(m.cfg.d_model)
    m.grow_units_neutral_(g, 2, seed=8)
    u_m = int(max(core.u_counts))
    m.train()
    x = torch.randint(0, 256, (2, 64), dtype=torch.long)
    xbs: list[torch.Tensor] = []
    outs: list[torch.Tensor] = []
    real_bmm = torch.bmm

    def spy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = real_bmm(a, b)
        if b.ndim == 3 and b.shape[1] == d and b.shape[2] == 2 * u_m + 2 * d:
            xbs.append(a.detach()[g])  # rclw = xb @ [R | C_proj | W_l | W_w]
        elif b.ndim == 3 and tuple(b.shape[1:]) == (u_m, d) and a.shape[2] == u_m:
            out.retain_grad()  # cand_pre = w_proj + W_b + Z_next @ P_w
            outs.append(out)
        return out

    torch.bmm = spy  # type: ignore[assignment]
    try:
        m.zero_grad(set_to_none=True)
        logits = m.forward_stage1_byte_lm(x[:, :-1])
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)).backward()
    finally:
        torch.bmm = real_bmm  # type: ignore[assignment]
    assert len(xbs) == len(outs) > 4
    xb = [t.double() for t in xbs]
    assert all(o.grad is not None for o in outs)
    gc = [o.grad[g].double() for o in outs if o.grad is not None]
    assert len(gc) == len(outs)
    m_loop = torch.zeros(d, d, dtype=torch.float64)
    for k, h_k in enumerate(birth_loop_kernel(2 * len(xb))):
        m_k = torch.zeros(d, d, dtype=torch.float64)
        for t in range(len(xb) - k):
            m_k += xb[t].T @ gc[t + k]
        m_loop += h_k * m_k
    assert core.R.grad is not None
    got = core.R.grad[g][:, u0:].double()
    want = 0.5 * (m_loop @ core.P.data[g, u0:, :].double().T)
    assert float(F.cosine_similarity(got.flatten(), want.flatten(), dim=0)) > 1 - 1e-4
    assert float(got.norm() / want.norm()) == pytest.approx(1.0, rel=1e-3)
    # ... and explains strictly more of the birth gradient than the bare leading term.
    m_lead = torch.zeros(d, d, dtype=torch.float64)
    for t in range(len(xb)):
        m_lead += xb[t].T @ gc[t]
    lead = 0.5 * (m_lead @ core.P.data[g, u0:, :].double().T)
    cos_lead = float(F.cosine_similarity(got.flatten(), lead.flatten(), dim=0))
    assert cos_lead < float(F.cosine_similarity(got.flatten(), want.flatten(), dim=0))


def test_v7_stage1_growth_glue_shields_credit_births_through_prunes_and_resumes(
    tmp_path: Path,
) -> None:
    """The training script's growth / prune glue on every path the next resume will take."""
    import argparse

    from scripts.training.distill_v6_to_v7_stage1 import (
        _rebuild_adamw_preserving_state_v7,
        _record_growth_applied_v7,
        _register_growth_warmup_v7,
        _try_equal_standing_prune_v7,
    )

    torch.manual_seed(26)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g = 0
    core = m.event_core
    cfg = V7GrowthConfig(cohort_verify_steps=2000, cooldown_evals=0)
    ctrl = V7GrowthController(core.n_groups, cfg)
    ctrl.group_stats[g].static_credit_mat = torch.randn(64, 64)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    xb = torch.randint(0, 256, (2, 24), dtype=torch.long)
    logits = m.forward_stage1_byte_lm(xb[:, :-1])
    F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)).backward()
    opt.step()  # moments to preserve
    old_named = list(m.named_parameters())
    old_shapes = {n: tuple(p.shape) for n, p in old_named}
    old_p_moments = opt.state[core.P]["exp_avg"].clone()

    # (a) A credit birth through the controller and the script's bookkeeping.
    decision = V7GrowthDecision(
        should_grow=True, reason="pressure_plateau_confirmed", axis="units", deltas={g: 6}
    )
    applied = ctrl.apply_growth_plan(m, decision, seed=5)
    birth = cast(dict[str, Any], applied["unit_birth"][str(g)])
    assert birth["credit_source"] == "w_w_grad" and 1 <= birth["credit_rank"] <= 6
    _record_growth_applied_v7(ctrl, decision, val_loss=2.0, model=m, applied=applied, step=10_000)
    assert m.growth_lineage[-1]["step"] == 10_000
    young = list(range(16, 22))
    assert ctrl.protected_units(g, 10_500) == young
    warmup = V7ParamGroupWarmupManager(default_warmup_steps=300)
    assert (
        _register_growth_warmup_v7(warmup, old_shapes, m, decision, applied, warmup_steps=300) > 0
    )
    opt = _rebuild_adamw_preserving_state_v7(opt, old_named, m, lr=1e-3, weight_decay=0.0)
    moments = opt.state[core.P]["exp_avg"]
    assert torch.allclose(moments[g, :16], old_p_moments[g, :16])
    assert float(moments[g, 16:].abs().max()) == 0.0
    new_rows = core.P.data[g, 16:].clone()

    # The capsule carries the stamped birth: a resume rebuilds the still-young cohort.
    restored = TaijiEventGraphV7.from_capsule(m.export_capsule(), device=torch.device("cpu"))
    assert restored.growth_lineage[-1]["step"] == 10_000
    fresh = V7GrowthController(core.n_groups, cfg)
    assert fresh.seed_cohorts_from_lineage(restored, restored.growth_lineage, step=10_500) == 1
    assert fresh.protected_units(g, 10_500) == young

    # (b) The equal-prune itself: the newborns score lowest, yet only old units go.
    for gi, st in enumerate(ctrl.group_stats):
        st.ema_unit_fisher = torch.ones(int(core.u_counts[gi]))
    ctrl.group_stats[g].ema_unit_fisher = torch.tensor([0.01] * 4 + [1.0] * 12 + [0.01] * 6)
    args = argparse.Namespace(
        batch_size=2,
        seq_len=16,
        prune_thresh_ratio=0.15,
        prune_min_units=8,
        prune_max_val_regress=1e9,  # accept the prune: this test is about who was eligible
        prune_window_reset_tol=5e-3,
        weight_decay=0.0,
    )
    val = np.random.default_rng(0).integers(0, 256, size=4096).astype(np.uint16)
    receipt = tmp_path / "prune_receipts.jsonl"
    m2, opt2, pruned = _try_equal_standing_prune_v7(
        model=m,
        optimizer=opt,
        growth_ctrl=ctrl,
        warmup_mgr=warmup,
        val_ctrl_data=val,
        val_ctrl_batches=2,
        args=args,
        device=torch.device("cpu"),
        use_bf16=False,
        step=10_500,
        cur_lr=1e-3,
        prune_receipts_path=receipt,
        trigger="test",
    )
    assert pruned is True and list(m2.event_core.u_counts) == [18, 16, 16]
    assert torch.allclose(m2.event_core.P.data[g, 12:], new_rows)
    assert ctrl.protected_units(g, 10_600) == list(range(12, 18))
    assert opt2.state[m2.event_core.P]["exp_avg"].shape == m2.event_core.P.shape
    rec = json.loads(receipt.read_text(encoding="utf-8").strip())
    assert rec["grown_feedback"] == {"0": {"grown_removed": 0}}
    assert rec["removed_new"] == 0 and rec["removed_old"] == 4


def test_v7_bench_short_horizon_resumes_and_reads_the_cohort_inside_its_trajectory() -> None:
    """Reading D of the birth benchmark on a tiny model: what it claims to hold, holds."""
    from scripts.training.bench_v7_growth_birth import _backward_once, _short_horizon

    torch.manual_seed(31)
    base = TaijiEventGraphV7(_tiny_v7_cfg())
    base_optimizer = torch.optim.AdamW(base.parameters(), lr=1e-3, weight_decay=0.01)
    _backward_once(base, torch.randint(0, 200, (2, 33)))
    base_optimizer.step()  # the base now carries Adam moments, as a resumed checkpoint does
    batches = [torch.randint(0, 200, (2, 33)) for _ in range(4)]
    common: dict[str, Any] = {
        "group": 0,
        "k_new": 2,
        "batches": batches,
        "val_batches": [torch.randint(0, 200, (2, 33)) for _ in range(2)],
        "lr": 1e-3,
        "weight_decay": 0.01,
        "warmup_steps": 3,
        "read_every": 2,
    }
    control = _short_horizon(
        base, base_optimizer, axis=None, mode="control", cfg={}, seed=0, m0=None, **common
    )
    credit = _short_horizon(
        base,
        base_optimizer,
        axis="units",
        mode="credit_scaled",
        cfg={"unit_credit_init": True, "unit_p_scale_align": True},
        seed=0,
        m0=torch.randn(64, 64),
        **common,
    )
    assert control["warmup_registered"] == 0 and credit["warmup_registered"] > 0
    assert control["steps"] == credit["steps"] == [0, 2, 4]
    assert credit["params_with_moments"] == control["params_with_moments"] > 0
    assert credit["val"][0] == pytest.approx(control["val"][0], abs=1e-6)  # a neutral birth
    assert credit["remove_dval"][0] == pytest.approx(
        0.0, abs=1e-6
    )  # costs nothing to undo at birth
    assert control["remove_dval"] == [None, None, None]
    assert credit["val"][-1] != credit["val"][0] and all(
        v is not None for v in credit["remove_dval"]
    )
    assert credit["boost_mult"] == 1.0  # no peak LR given: the classic ramp, no catch-up

    # With a peak 4x the live LR the arm must run the catch-up boost, and the birth stays neutral.
    boosted = _short_horizon(
        base,
        base_optimizer,
        axis="units",
        mode="credit_scaled",
        cfg={"unit_credit_init": True, "unit_p_scale_align": True},
        seed=0,
        m0=torch.randn(64, 64),
        peak_lr=4e-3,
        **common,
    )
    assert boosted["catchup"] is True and boosted["boost_mult"] == pytest.approx(2.0, abs=1e-6)
    assert boosted["warmup_registered"] > 0
    assert boosted["val"][0] == pytest.approx(control["val"][0], abs=1e-6)


def test_v7_newborn_catchup_lr_boost_and_decay() -> None:
    """Late-born param groups and slices get catch-up LR boost when cur_lr << peak_lr."""
    boost = V7ParamGroupWarmupManager.compute_catchup_boost(
        cur_lr=2.0e-5, peak_lr=1.5e-4, target_frac=0.5, max_boost=4.0
    )
    assert boost == pytest.approx(3.75, rel=1e-5)
    assert (
        V7ParamGroupWarmupManager.compute_catchup_boost(
            cur_lr=1.0e-4, peak_lr=1.5e-4, target_frac=0.5, max_boost=4.0
        )
        == 1.0
    )

    p_old = torch.nn.Parameter(torch.zeros(4))
    p_new = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW(
        [
            {"params": [p_old], "lr": 2.0e-5},
            {"params": [p_new], "lr": 2.0e-5, "_v7_new_group": True},
        ],
        lr=2.0e-5,
    )
    mgr = V7ParamGroupWarmupManager(default_warmup_steps=12)
    mgr.attach_param_group(opt, 1, base_lr=2.0e-5, warmup_steps=12, boost_mult=3.75, ramp_steps=3)

    lrs: list[float] = []
    for _ in range(12):
        for pg in opt.param_groups:
            if not pg.get("_v7_warmup", False):
                pg["lr"] = 2.0e-5
        mgr.apply_group_lrs(2.0e-5)
        lrs.append(float(opt.param_groups[1]["lr"]))
        mgr.step(2.0e-5)

    assert lrs[0] < lrs[2]
    assert lrs[2] == pytest.approx(2.0e-5 * 3.75, rel=1e-5)
    assert lrs[-1] == pytest.approx(2.0e-5, rel=1e-5)
    assert opt.param_groups[1]["_v7_warmup"] is False
    assert mgr.active_count() == 0


def test_v7_adamw_rebuild_zeros_activated_unit_slices_and_isolates_new_macro_group() -> None:
    """AdamW rebuild zeroes stale moments in newly activated unit slices & isolates new layers."""
    from scripts.training.distill_v6_to_v7_stage1 import (
        _rebuild_adamw_preserving_state_v7,
        _register_growth_warmup_v7,
    )

    torch.manual_seed(17)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    m.grow_units_neutral_(1, 4, seed=1)  # u_counts=[16, 20, 16], u_max=20
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-5, weight_decay=0.0)

    xb = torch.randint(0, 256, (2, 24), dtype=torch.long)
    logits = m.forward_stage1_byte_lm(xb[:, :-1])
    F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)).backward()
    opt.step()

    # Inject stale non-zero moments in padded slots [16:20] of group 0 (u_max=20 won't change)
    opt.state[m.event_core.P]["exp_avg"][0, 16:20, :] = 7.5
    opt.state[m.event_core.P]["exp_avg_sq"][0, 16:20, :] = 9.0
    opt.state[m.event_core.c_bias]["exp_avg"][0, 16:20] = 3.25
    old_p_live = opt.state[m.event_core.P]["exp_avg"][0, :16, :].clone()

    old_named = list(m.named_parameters())
    old_shapes = {n: tuple(p.shape) for n, p in old_named}
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig())
    dec = V7GrowthDecision(should_grow=True, reason="test", axis="units", deltas={0: 4})
    ctrl.apply_growth_plan(m, dec, seed=3)
    assert tuple(m.event_core.P.shape) == old_shapes["event_core.P"]  # u_max stayed 20

    opt2 = _rebuild_adamw_preserving_state_v7(
        opt,
        old_named,
        m,
        lr=2.0e-5,
        weight_decay=0.0,
        reset_unit_ranges={0: (16, 20)},
    )
    assert torch.allclose(opt2.state[m.event_core.P]["exp_avg"][0, :16, :], old_p_live)
    assert float(opt2.state[m.event_core.P]["exp_avg"][0, 16:20, :].abs().max()) == 0.0
    assert float(opt2.state[m.event_core.P]["exp_avg_sq"][0, 16:20, :].abs().max()) == 0.0
    assert float(opt2.state[m.event_core.c_bias]["exp_avg"][0, 16:20].abs().max()) == 0.0

    # Now grow expr_layer: brand-new params get isolated into param_groups[1] with catch-up boost
    old_named2 = list(m.named_parameters())
    old_shapes2 = {n: tuple(p.shape) for n, p in old_named2}
    dec_e = V7GrowthDecision(should_grow=True, reason="test", axis="expr_layer", scalar_delta=1)
    applied_e = ctrl.apply_growth_plan(m, dec_e, seed=4)
    opt3 = _rebuild_adamw_preserving_state_v7(opt2, old_named2, m, lr=2.0e-5, weight_decay=0.0)
    assert len(opt3.param_groups) == 2
    assert opt3.param_groups[1].get("_v7_new_group") is True
    for p in opt3.param_groups[1]["params"]:
        assert p not in opt3.state  # clean step=0 AdamW bias correction

    mgr = V7ParamGroupWarmupManager(default_warmup_steps=10)
    reg = _register_growth_warmup_v7(
        mgr,
        old_shapes2,
        m,
        dec_e,
        applied_e,
        warmup_steps=10,
        optimizer=opt3,
        cur_lr=2.0e-5,
        peak_lr=1.5e-4,
    )
    assert reg >= 1
    assert opt3.param_groups[1]["_v7_warmup"] is True
    mgr.apply_group_lrs(2.0e-5)
    assert opt3.param_groups[1]["lr"] > 0.0


def test_v7_inout_group_fisher_nonzero_for_newborn_unit() -> None:
    """In+Out Group-Fisher gives nonzero saliency to a newborn unit via R*R.grad even if P.grad=0."""
    torch.manual_seed(23)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig())
    dec = V7GrowthDecision(should_grow=True, reason="test", axis="units", deltas={0: 2})
    ctrl.apply_growth_plan(m, dec, seed=7)

    # Simulate step-1 after birth: R has moved slightly and has nonzero gradient, while P.grad=0
    u_g = int(m.event_core.u_counts[0])
    with torch.no_grad():
        m.event_core.R.data[0, :, u_g - 2 : u_g].fill_(0.05)
    m.event_core.R.grad = torch.zeros_like(m.event_core.R)
    m.event_core.R.grad[0, :, u_g - 2 : u_g].fill_(0.1)
    m.event_core.P.grad = torch.zeros_like(m.event_core.P)
    m.event_core.W_in.grad = torch.zeros_like(m.event_core.W_in)
    m.event_core.W_out.grad = torch.zeros_like(m.event_core.W_out)

    ctrl.observe_step(m, train_ce=2.0)
    fisher = ctrl.group_stats[0].ema_unit_fisher
    assert fisher is not None
    assert float(fisher[u_g - 2].item()) > 0.0
    assert float(fisher[u_g - 1].item()) > 0.0


def test_v7_credit_birth_can_carry_the_residual_into_the_input_edge() -> None:
    """`unit_r_scale` installs R = kappa * u_i paired with P = v_i: an improving rank-1 map."""
    torch.manual_seed(33)
    g, d = 0, 64
    q_u, _ = torch.linalg.qr(torch.randn(d, d))
    q_v, _ = torch.linalg.qr(torch.randn(d, d))
    spec = torch.full((d,), 0.01)
    spec[:3] = torch.tensor([1.0, 0.5, 0.2])
    credit = (q_u * spec) @ q_v.T
    u, _, vh = torch.linalg.svd(credit)
    dec = V7GrowthDecision(should_grow=True, reason="test", axis="units", deltas={g: 3})

    plain = TaijiEventGraphV7(_tiny_v7_cfg())
    ctrl = V7GrowthController(plain.event_core.n_groups, V7GrowthConfig())
    ctrl.group_stats[g].static_credit_mat = credit
    ctrl.apply_growth_plan(plain, dec, seed=5)
    assert torch.allclose(
        plain.event_core.R.data[g, :, 16:19], torch.zeros(d, 3), atol=1e-9
    )  # the neutral birth leaves R at zero

    m = TaijiEventGraphV7(_tiny_v7_cfg())
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig(unit_r_scale=0.05))
    ctrl.group_stats[g].static_credit_mat = credit
    applied = ctrl.apply_growth_plan(m, dec, seed=5)
    core = m.event_core
    r_new = core.R.data[g, :, 16:19].double()
    p_new = core.P.data[g, 16:19, :].double()
    assert torch.allclose(r_new.norm(dim=0), torch.full((3,), 0.05, dtype=torch.float64), atol=1e-6)
    for i in range(3):
        # the improving map runs opposite the bypass gradient, so the paired sides must have
        # opposite signs on their singular vectors (r_i * p_i contributes -kappa u_i v_i^T)
        assert float((r_new[:, i] @ u[:, i].double()) * (p_new[i] @ vh[i].double())) < 0.0
    p_scale = float(applied["unit_birth"][str(g)]["p_scale"])
    m_map = sum(r_new[:, i : i + 1] * p_new[i : i + 1, :] for i in range(3))
    target = -0.05 * sum(u[:, i : i + 1].double() * vh[i : i + 1, :].double() for i in range(3))
    assert torch.allclose(m_map, p_scale * target, atol=1e-6)
    assert applied["unit_birth"][str(g)]["r_scale"] == 0.05


def test_v7_cohort_remove_dval_annotates_unit_cohorts_only() -> None:
    """The verdict carries what losing the cohort costs right now, measured on a copy."""
    from scripts.training.distill_v6_to_v7_stage1 import (
        _cohort_remove_dval_v7,
        _eval_val_v7,
    )

    torch.manual_seed(35)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    g = 0
    ctrl = V7GrowthController(m.event_core.n_groups, V7GrowthConfig())
    dec = V7GrowthDecision(should_grow=True, reason="t", axis="units", deltas={g: 2})
    ctrl.apply_growth_plan(m, dec, seed=2)
    u = int(m.event_core.u_counts[g])
    val = np.random.default_rng(0).integers(0, 200, size=2048).astype(np.uint16)
    kwargs = dict(n_batches=2, batch_size=4, seq_len=32)
    intact, _ = _eval_val_v7(m, val, device=torch.device("cpu"), use_bf16=False, **kwargs)
    verdicts = [
        {"step": 100, "group": g, "kind": "unit", "lo": u - 2, "hi": u},
        {"step": 100, "group": g, "kind": "rank", "lo": 0, "hi": 1},
    ]
    out = _cohort_remove_dval_v7(
        m,
        verdicts,
        val,
        device=torch.device("cpu"),
        use_bf16=False,
        intact_loss=intact,
        **kwargs,
    )
    assert len(out) == 2 and "remove_dval" in out[0] and "remove_dval" not in out[1]
    assert abs(out[0]["remove_dval"]) < 1e-4  # a neutral cohort costs nothing at birth
    assert out[0]["lo"] == u - 2 and out[0]["hi"] == u  # the input verdicts are untouched


def test_v7_unit_split_is_function_preserving_and_starts_at_live_scale() -> None:
    """A split clones the unit's whole dynamics, halves both output edges, and breaks symmetry."""
    torch.manual_seed(37)
    m = TaijiEventGraphV7(_tiny_v7_cfg())
    m.eval()
    xb = torch.randint(0, 200, (2, 33))
    core = m.event_core
    with torch.no_grad():
        pre = m.forward_stage1_byte_lm(xb[:, :-1])
    p_pre = core.P.data[0, 0].detach().clone()
    w_pre = core.W_out.data[0, 0].detach().clone()
    r_pre = core.R.data[0, :, 0].detach().clone()
    ev = m.grow_units_split_(0, 2, source_indices=[0, 1], sym_eps=0.0, seed=3)
    with torch.no_grad():
        post = m.forward_stage1_byte_lm(xb[:, :-1])
    assert float((pre - post).abs().max()) < 1e-5  # function preserving to float precision
    assert torch.allclose(core.P.data[0, 0], p_pre / 2)
    assert torch.allclose(core.P.data[0, 16], p_pre / 2)  # both twins carry half the output
    assert torch.allclose(core.W_out.data[0, 0], w_pre / 2)
    assert torch.allclose(core.W_out.data[0, 16], w_pre / 2)
    assert torch.allclose(core.R.data[0, :, 16], r_pre)  # full live-scale input at birth
    assert ev["source_unit_ids"] == ["g0_u0", "g0_u1"]

    # a nonzero symmetry break perturbs the pair only to second order and mirrors around the parent
    m2 = TaijiEventGraphV7(_tiny_v7_cfg())
    m2.eval()
    core2 = m2.event_core
    with torch.no_grad():
        pre2 = m2.forward_stage1_byte_lm(xb[:, :-1])
    r2_pre = core2.R.data[0, :, 0].detach().clone()
    m2.grow_units_split_(0, 1, source_indices=[0], sym_eps=0.03, seed=3)
    with torch.no_grad():
        post2 = m2.forward_stage1_byte_lm(xb[:, :-1])
    assert float((pre2 - post2).abs().max()) < 1e-4
    pair = (core2.R.data[0, :, 0] + core2.R.data[0, :, 16]) / 2
    assert torch.allclose(pair, r2_pre, atol=1e-6)
    assert 0.05 < float((core2.R.data[0, :, 0] - core2.R.data[0, :, 16]).norm()) < 0.07
