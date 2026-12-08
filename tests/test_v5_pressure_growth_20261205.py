"""Regression tests for noise-immune, per-group demand-driven v5 pressure growth."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn.functional as F

from scripts.training.distill_v4_to_v5_stage1 import (
    _NonRepeatingWindowSampler,
    _rebuild_adamw_preserving_state,
)
from taiji.event_graph_v5 import (
    V5_PRESETS,
    TaijiEventGraphV5,
    V5EventGroup,
    V5GraphConfig,
    scale_floor_norm,
)
from taiji.v5_pressure_growth import (
    PressureGrowthConfig,
    V5PressureGrowthController,
    _estimate_unit_growth_params,
)


def _inject_saturated_group_grads(
    model: TaijiEventGraphV5,
    ctrl: V5PressureGrowthController,
    *,
    group_scales: dict[int, float],
    sparse_groups: set[int] | None = None,
    steps: int = 8,
    train_ce: float = 1.75,
) -> None:
    """Populate synthetic deterministic gradients on `R` and `P` to test pressure scoring."""
    sparse = sparse_groups or set()
    for _ in range(steps):
        for g_idx in range(model.cfg.n_groups):
            grp = cast(V5EventGroup, model.groups[g_idx])
            scale = group_scales.get(g_idx, 1.0)
            r_g = torch.zeros_like(grp.R)
            p_g = torch.zeros_like(grp.P)
            if g_idx in sparse:
                # Only 2 units active -> very low participation ratio / saturation
                r_g[:2].fill_(scale)
                p_g[:, :2].fill_(scale)
            else:
                # All units carrying uniform load -> high saturation (~1.0)
                r_g.fill_(scale)
                p_g.fill_(scale)
            grp.R.grad = r_g
            grp.P.grad = p_g
        ctrl.observe_step(model, train_ce)


def test_warm_restart_recovery_curve_zero_false_triggers() -> None:
    """Replay the real r2 warm-restart recovery curve: must produce 0 growth triggers."""
    torch.manual_seed(0)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    ctrl = V5PressureGrowthController(
        model.cfg.n_groups,
        PressureGrowthConfig(window_size=8, cooldown_evals=6),
    )
    # Real r2 val trajectory from step 32301 -> 42301 (old logic fired 4 times on this!)
    val_seq = [
        1.8629,
        1.8648,
        1.8668,
        1.8663,
        1.8649,
        1.8675,
        1.8623,
        1.8632,
        1.8666,
        1.8625,
        1.8637,
        1.8607,
        1.8613,
        1.8610,
        1.8608,
        1.8626,
        1.8638,
        1.8622,
        1.8638,
        1.8602,
        1.8596,
        1.8616,
        1.8586,
        1.8601,
        1.8597,
        1.8606,
        1.8597,
        1.8592,
        1.8598,
        1.8590,
        1.8593,
        1.8585,
        1.8589,
        1.8571,
        1.8558,
    ]
    triggers = 0
    for i, v in enumerate(val_seq):
        _inject_saturated_group_grads(
            model,
            ctrl,
            group_scales={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
            steps=4,
            train_ce=1.80 - 0.002 * i,
        )
        dec = ctrl.evaluate_and_plan(model, val_loss=v, cur_lr=9e-5, peak_lr=1e-4)
        if dec.should_grow:
            triggers += 1
    assert triggers == 0


def test_high_noise_oscillation_blocked() -> None:
    """Wild eval jitter must be rejected as noise rather than capacity plateau."""
    torch.manual_seed(1)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    ctrl = V5PressureGrowthController(
        model.cfg.n_groups,
        PressureGrowthConfig(window_size=8, max_val_residual_std=0.015),
    )
    noisy_vals = [1.85, 1.91, 1.84, 1.92, 1.85, 1.90, 1.84, 1.91]
    dec = None
    for v in noisy_vals:
        _inject_saturated_group_grads(
            model, ctrl, group_scales={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, steps=4, train_ce=1.75
        )
        dec = ctrl.evaluate_and_plan(model, val_loss=v, cur_lr=8e-5, peak_lr=1e-4)
    assert dec is not None
    assert not dec.should_grow
    assert dec.reason == "val_noise_too_high"


def test_train_still_descending_blocks_growth() -> None:
    """Flat val while train_ce is still dropping means optimization is active, not capacity-bound."""
    torch.manual_seed(2)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    ctrl = V5PressureGrowthController(
        model.cfg.n_groups,
        PressureGrowthConfig(window_size=8),
    )
    dec = None
    for i in range(8):
        _inject_saturated_group_grads(
            model,
            ctrl,
            group_scales={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
            steps=4,
            train_ce=2.00 - 0.02 * i,
        )
        dec = ctrl.evaluate_and_plan(model, val_loss=1.8500, cur_lr=8e-5, peak_lr=1e-4)
    assert dec is not None
    assert not dec.should_grow
    assert dec.reason == "train_still_descending"


def test_demand_driven_selective_group_growth_and_zero_perturbation() -> None:
    """Only saturated bottleneck groups grow, with unit count proportional to excess pressure."""
    torch.manual_seed(3)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    # Simulate unabsorbed newly-born units in group 2 (30% zero rows -> util=0.70 < 0.85)
    grp2 = cast(V5EventGroup, model.groups[2])
    with torch.no_grad():
        n_zero = int(0.30 * grp2.u_g)
        grp2.R[-n_zero:].zero_()
        grp2.W_in[-n_zero:].zero_()

    cfg = PressureGrowthConfig(
        window_size=6,
        cooldown_evals=4,
        pressure_threshold=0.70,
        min_unit_util=0.85,
        demand_gain=0.20,
        min_units_per_group=4,
        max_units_per_group=32,
        unit_align=4,
        max_params=20_000_000,
    )
    ctrl = V5PressureGrowthController(model.cfg.n_groups, cfg)

    dec = None
    for _ in range(6):
        # Group 0: sparse (unsaturated) -> should NOT grow
        # Group 1: heavy uniform load (high pressure) -> largest delta
        # Group 2: unabsorbed units (low util) -> should NOT grow
        # Group 3: moderate uniform load (moderate excess pressure) -> smaller delta than Group 1
        _inject_saturated_group_grads(
            model,
            ctrl,
            group_scales={0: 1.0, 1: 2.2, 2: 1.5, 3: 0.95},
            sparse_groups={0},
            steps=6,
            train_ce=1.70,
        )
        dec = ctrl.evaluate_and_plan(model, val_loss=1.8500, cur_lr=8e-5, peak_lr=1e-4)

    assert dec is not None
    assert dec.should_grow
    assert dec.reason == "pressure_plateau_confirmed"
    assert 0 not in dec.deltas
    assert 2 not in dec.deltas
    assert 1 in dec.deltas
    assert 3 in dec.deltas
    assert dec.deltas[1] > dec.deltas[3] >= 4
    assert all(v % cfg.unit_align == 0 for v in dec.deltas.values())

    # Apply growth and verify exact parameter accounting + zero-perturbation forward output
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits_before = model.forward_stage1_byte_lm(x)
    before_p = model.count_parameters()
    expected_added = sum(
        _estimate_unit_growth_params(cast(V5EventGroup, model.groups[g]), k)
        for g, k in dec.deltas.items()
    )
    for g_idx, k_new in sorted(dec.deltas.items()):
        model.grow_units_v5_neutral_(g_idx, k_new, seed=100 + g_idx)
    assert model.count_parameters() - before_p == expected_added
    with torch.no_grad():
        logits_after = model.forward_stage1_byte_lm(x)
    assert float((logits_before - logits_after).abs().max().item()) < 1e-5

    # Post-growth cooldown must pause history accumulation completely
    ctrl.record_growth_applied(dec.deltas)
    for _ in range(cfg.cooldown_evals):
        cd_dec = ctrl.evaluate_and_plan(model, val_loss=1.8500, cur_lr=8e-5, peak_lr=1e-4)
        assert not cd_dec.should_grow
        assert cd_dec.reason.startswith("cooldown")
    assert len(ctrl.val_window) == 0


def test_parameter_budget_strictly_respected() -> None:
    """Growth must shrink or skip groups rather than exceeding `max_params`."""
    torch.manual_seed(4)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    grp0 = cast(V5EventGroup, model.groups[0])
    cost_4 = _estimate_unit_growth_params(grp0, 4)
    # Allow budget for at most 4 units in 1 group (plus a tiny margin)
    max_p = model.count_parameters() + cost_4 + 10
    ctrl = V5PressureGrowthController(
        model.cfg.n_groups,
        PressureGrowthConfig(
            window_size=4,
            pressure_threshold=0.50,
            min_units_per_group=4,
            max_units_per_group=32,
            unit_align=4,
            max_params=max_p,
        ),
    )
    dec = None
    for _ in range(4):
        _inject_saturated_group_grads(
            model, ctrl, group_scales={0: 2.0, 1: 1.5, 2: 1.0, 3: 1.0}, steps=4, train_ce=1.70
        )
        dec = ctrl.evaluate_and_plan(model, val_loss=1.85, cur_lr=8e-5, peak_lr=1e-4)

    assert dec is not None
    assert dec.should_grow
    assert dec.deltas == {0: 4}
    for g_idx, k_new in dec.deltas.items():
        model.grow_units_v5_neutral_(g_idx, k_new, seed=42)
    assert model.count_parameters() <= max_p


def _reference_unequal_stage1(model: TaijiEventGraphV5, byte_ids: torch.Tensor) -> torch.Tensor:
    """Explicit unpadded per-group loop reference for verifying vectorized unequal-u_g parity."""
    bsz, seq_len = byte_ids.shape
    dev = byte_ids.device
    dt = model.lambdas.dtype
    c = model.cfg
    p_sz = c.patch_size
    emb = model.text_organ.byte_emb(byte_ids)
    conv_feat = F.silu(model.text_organ.conv1(F.pad(emb.transpose(1, 2), (2, 0)))).transpose(1, 2)
    n_patches = (seq_len + p_sz - 1) // p_sz
    pad_len = n_patches * p_sz - seq_len
    conv_padded = F.pad(conv_feat, (0, 0, 0, pad_len)) if pad_len > 0 else conv_feat
    patch_means = conv_padded.reshape(bsz, n_patches, p_sz, c.byte_emb_dim).mean(dim=2)
    u_patches = model.text_organ.to_event(patch_means)

    d, G = c.d_model, c.n_groups
    d3 = 3 * d
    scale = 1.0 / math.sqrt(d)
    h_list = [torch.zeros(bsz, d, device=dev, dtype=dt) for _ in range(G)]
    z_list = [
        torch.zeros(bsz, cast(V5EventGroup, g).u_g, device=dev, dtype=dt) for g in model.groups
    ]
    a_list = [
        torch.zeros(bsz, cast(V5EventGroup, g).u_g, device=dev, dtype=dt) for g in model.groups
    ]
    h_agg_steps = []
    for p_idx in range(n_patches):
        u_p = u_patches[:, p_idx, :]
        h_norm = [scale_floor_norm(hg) for hg in h_list]
        k_st = torch.stack(
            [cast(V5EventGroup, model.groups[j]).k_proj(h_norm[j]) for j in range(G)], dim=1
        )
        v_st = torch.stack(
            [cast(V5EventGroup, model.groups[j]).v_proj(h_norm[j]) for j in range(G)], dim=1
        )
        new_h, new_z, new_a = [], [], []
        for gi, gm in enumerate(model.groups):
            grp = cast(V5EventGroup, gm)
            b_g = 2.0 * torch.sigmoid(grp.b_raw)
            eta_g = torch.sigmoid(grp.eta_raw)
            q_g = F.linear(torch.cat([h_norm[gi], u_p], dim=-1), grp.q_proj.weight[:, : 2 * d])
            attn = F.softmax(torch.einsum("bgd,bd->bg", k_st, q_g) * scale, dim=1)
            m_g = torch.einsum("bg,bgd->bd", attn, v_st)
            x3 = torch.cat([h_norm[gi], u_p, m_g], dim=-1)
            v_g = (
                F.linear(x3, grp.R[:, :d3])
                + F.linear(F.linear(z_list[gi], grp.W_out), grp.W_in)
                - b_g * a_list[gi]
            )
            c_g = torch.sigmoid(F.linear(x3, grp.C_proj[:, :d3], grp.c_bias))
            z_p = c_g * z_list[gi] + (1.0 - c_g) * torch.tanh(v_g)
            a_p = (1.0 - eta_g) * a_list[gi] + eta_g * z_p
            ell_g = torch.sigmoid(F.linear(x3, grp.L_proj.weight[:, :d3], grp.L_proj.bias))
            h_p = (1.0 - ell_g) * h_list[gi] + ell_g * torch.tanh(
                F.linear(x3, grp.W_proj.weight[:, :d3], grp.W_proj.bias) + F.linear(z_p, grp.P)
            )
            new_h.append(h_p)
            new_z.append(z_p)
            new_a.append(a_p)
        h_list, z_list, a_list = new_h, new_z, new_a
        h_st = torch.stack(h_list, dim=1)
        r_scores = model.readout_v(
            torch.tanh(model.readout_q(torch.cat([h_st, torch.zeros_like(h_st)], dim=-1)))
        ).squeeze(-1)
        r_w = F.softmax(r_scores, dim=1).unsqueeze(-1)
        h_agg_steps.append((r_w * h_st).sum(dim=1))
    h_seq = torch.stack(h_agg_steps, dim=1)
    h_shifted = torch.cat([torch.zeros(bsz, 1, d, device=dev, dtype=dt), h_seq[:, :-1, :]], dim=1)
    nh = model.wb_n_heads
    hd = d // nh
    h_wb = scale_floor_norm(h_shifted)
    q_wb = model.wb_q(h_wb).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
    k_wb = model.wb_k(h_wb).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
    v_wb = model.wb_v(h_wb).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
    idx = torch.arange(n_patches, device=dev)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    wb_ctx = (
        F.scaled_dot_product_attention(
            q_wb, k_wb, v_wb, attn_mask=(diff >= 0) & (diff < c.work_buffer_cap)
        )
        .transpose(1, 2)
        .reshape(bsz, n_patches, d)
    )
    h_per = (h_shifted + model.wb_out(wb_ctx)).repeat_interleave(p_sz, dim=1)[:, :seq_len, :]
    b_embs = model.expr_byte_emb(byte_ids)
    gru_in = torch.cat([b_embs, h_per, torch.zeros(bsz, seq_len, d, device=dev, dtype=dt)], dim=-1)
    dec_seq, _ = torch._VF.gru(
        gru_in,
        torch.zeros(1, bsz, d, device=dev, dtype=dt),
        (
            model.expr_gru.weight_ih,
            model.expr_gru.weight_hh,
            model.expr_gru.bias_ih,
            model.expr_gru.bias_hh,
        ),
        True,
        1,
        0.0,
        model.training,
        False,
        True,
    )
    return cast(torch.Tensor, model.expr_lm_head(dec_seq))


def test_vectorized_unequal_group_forward_and_gradient_parity() -> None:
    """Padded vectorized forward matches exact per-group forward and gradients when u_g differs."""
    torch.manual_seed(7)
    cfg = V5GraphConfig(n_groups=4, d_model=32, u_per_group=16, rec_rank=8, mem_k=16, mem_v=16)
    m_vec = TaijiEventGraphV5(cfg)
    m_vec.grow_units_v5_neutral_(0, 6, seed=11)
    m_vec.grow_units_v5_neutral_(3, 2, seed=12)
    with torch.no_grad():
        for gm in m_vec.groups:
            grp = cast(V5EventGroup, gm)
            grp.R.add_(torch.randn_like(grp.R) * 0.05)
            grp.W_in.add_(torch.randn_like(grp.W_in) * 0.05)
            grp.W_out.add_(torch.randn_like(grp.W_out) * 0.05)

    m_ref = TaijiEventGraphV5.from_capsule(m_vec.export_capsule())
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)

    out_vec = m_vec.forward_stage1_byte_lm(x)
    out_ref = _reference_unequal_stage1(m_ref, x)
    assert torch.allclose(out_vec, out_ref, atol=1e-5, rtol=1e-5)

    out_vec.sum().backward()
    out_ref.sum().backward()
    for gi in range(4):
        gv = cast(V5EventGroup, m_vec.groups[gi])
        gr = cast(V5EventGroup, m_ref.groups[gi])
        for pname in ("R", "P", "W_out", "b_raw", "eta_raw"):
            pv = getattr(gv, pname).grad
            pr = getattr(gr, pname).grad
            assert pv is not None and pr is not None
            assert torch.allclose(pv, pr, atol=1e-5, rtol=1e-5)


def test_rebuild_adamw_preserves_surviving_moments_after_equal_prune() -> None:
    """Pruning weakest units slices AdamW moments for surviving units exactly."""
    torch.manual_seed(9)
    cfg = V5GraphConfig(n_groups=4, d_model=32, u_per_group=16, rec_rank=8, mem_k=16, mem_v=16)
    model = TaijiEventGraphV5(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    for _ in range(2):
        opt.zero_grad()
        model.forward_stage1_byte_lm(x).sum().backward()
        opt.step()

    grp0 = cast(V5EventGroup, model.groups[0])
    old_named = list(model.named_parameters())
    old_r_avg = opt.state[grp0.R]["exp_avg"].clone()
    old_p_sq = opt.state[grp0.P]["exp_avg_sq"].clone()
    old_c_avg = opt.state[grp0.c_bias]["exp_avg"].clone()

    scores = torch.ones(grp0.u_g)
    scores[1] = 0.01
    scores[5] = 0.02
    ev = model.prune_units_equal_standing_(0, scores, prune_k=2, min_units=8)
    keep = list(ev["keep_indices"])
    keep_t = torch.tensor(keep, dtype=torch.long)

    new_opt = _rebuild_adamw_preserving_state(
        opt,
        old_named,
        model,
        lr=1e-3,
        weight_decay=0.01,
        keep_indices_by_group={0: keep},
    )
    assert torch.equal(new_opt.state[grp0.R]["exp_avg"], old_r_avg.index_select(0, keep_t))
    assert torch.equal(new_opt.state[grp0.P]["exp_avg_sq"], old_p_sq.index_select(1, keep_t))
    assert torch.equal(new_opt.state[grp0.c_bias]["exp_avg"], old_c_avg.index_select(0, keep_t))


def test_non_repeating_window_sampler_coverage_and_resume() -> None:
    """Sampler guarantees full-epoch non-repeating coverage, resume continuity, and distinct seeds."""
    s1 = _NonRepeatingWindowSampler(data_len=400, seq_len=16, seed=20261204)
    seen: list[int] = []
    # Draw half epoch, snapshot, continue rest of epoch -> zero duplicates across entire epoch
    half = s1.n_windows // 2
    seen.extend(s1.next_starts(half))
    snap = s1.state_dict()

    s2 = _NonRepeatingWindowSampler(data_len=400, seq_len=16, seed=999)
    s2.load_state_dict(snap)
    rem = s1.n_windows - half
    rest_s1 = s1.next_starts(rem)
    rest_s2 = s2.next_starts(rem)
    assert rest_s1 == rest_s2
    seen.extend(rest_s1)
    assert len(seen) == s1.n_windows
    assert len(set(seen)) == s1.n_windows
    assert all(0 <= pos < 400 - 16 - 1 for pos in seen)

    # Crossing into epoch 1 advances phase/stride cleanly
    next_ep = s1.next_starts(4)
    assert s1.epoch == 1
    assert len(set(next_ep)) == 4

    # Resuming from different start_steps on legacy checkpoints yields distinct window orders
    sa = _NonRepeatingWindowSampler(
        data_len=1_000_000, seq_len=512, seed=20261204 + 110801 * 1_000_003
    )
    sb = _NonRepeatingWindowSampler(
        data_len=1_000_000, seq_len=512, seed=20261204 + 135801 * 1_000_003
    )
    assert sa.next_starts(16) != sb.next_starts(16)


def test_incoherent_entropy_noise_blocked_while_coherent_signal_grows() -> None:
    """Zero-mean entropy noise gradients fail directional coherence; systematic underfitting grows."""
    torch.manual_seed(2026)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    cfg = PressureGrowthConfig(
        window_size=6,
        cooldown_evals=2,
        pressure_threshold=0.55,
        min_grad_coherence=0.15,
    )
    ctrl = V5PressureGrowthController(model.cfg.n_groups, cfg)

    dec = None
    for _ in range(6):
        for _ in range(12):
            for gm in model.groups:
                grp = cast(V5EventGroup, gm)
                grp.R.grad = torch.randn_like(grp.R)
                grp.P.grad = torch.randn_like(grp.P)
                grp.W_proj.weight.grad = torch.randn_like(grp.W_proj.weight)
            ctrl.observe_step(model, 1.80)
        dec = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=8e-5, peak_lr=1e-4)

    assert dec is not None
    assert not dec.should_grow
    assert dec.reason == "incoherent_grad_noise"
    assert all(coh < cfg.min_grad_coherence for coh in dec.group_coherences.values())

    # Now inject systematic signal + noise on the same plateau -> coherence rises & growth triggers
    sig_dirs = [torch.randn_like(cast(V5EventGroup, gm).W_proj.weight) for gm in model.groups]
    for _ in range(6):
        for _ in range(12):
            for g_idx, gm in enumerate(model.groups):
                grp = cast(V5EventGroup, gm)
                grp.R.grad = torch.ones_like(grp.R) + 0.2 * torch.randn_like(grp.R)
                grp.P.grad = torch.ones_like(grp.P) + 0.2 * torch.randn_like(grp.P)
                grp.W_proj.weight.grad = sig_dirs[g_idx] + 0.5 * torch.randn_like(grp.W_proj.weight)
            ctrl.observe_step(model, 1.80)
        dec = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=8e-5, peak_lr=1e-4)

    assert dec is not None
    assert dec.should_grow
    assert dec.reason == "pressure_plateau_confirmed"
    assert all(coh >= cfg.min_grad_coherence for coh in dec.group_coherences.values())


def test_ineffective_growth_circuit_breaker_churn_no_gain_and_unlock() -> None:
    """Consecutive high-churn or zero-gain growths lock groups; val shift or real gain unlocks/resets."""
    torch.manual_seed(2027)
    model = TaijiEventGraphV5(V5_PRESETS["v5_ref_small"])
    cfg = PressureGrowthConfig(
        window_size=4,
        cooldown_evals=0,
        pressure_threshold=0.50,
        min_post_growth_gain=1e-3,
        max_consecutive_ineffective_growths=2,
        unlock_val_shift=0.05,
    )

    # Part A: High prune churn locks after 2 consecutive occurrences (1 churn does NOT lock)
    ctrl_churn = V5PressureGrowthController(model.cfg.n_groups, cfg)
    ctrl_churn.record_growth_applied({0: 4}, val_loss=1.85)
    ctrl_churn.record_prune_feedback({0: [0, 1]}, {0: 3})
    assert not ctrl_churn.group_stats[0].growth_locked
    assert ctrl_churn.group_stats[0].consecutive_ineffective_growths == 1

    ctrl_churn.record_growth_applied({0: 4}, val_loss=1.85)
    ctrl_churn.record_prune_feedback({0: [0, 1]}, {0: 4})
    assert ctrl_churn.group_stats[0].growth_locked
    assert ctrl_churn.group_stats[0].lock_reason.startswith("consecutive_high_churn")

    # Part B: Zero post-growth val gain locks groups before a 3rd growth, and val shift unlocks them
    ctrl = V5PressureGrowthController(model.cfg.n_groups, cfg)

    def _run_plateau(v_loss: float) -> object:
        res = None
        for _ in range(cfg.window_size):
            _inject_saturated_group_grads(
                model, ctrl, group_scales={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, steps=4, train_ce=v_loss
            )
            res = ctrl.evaluate_and_plan(model, val_loss=v_loss, cur_lr=8e-5, peak_lr=1e-4)
        return res

    # Growth #1 at 1.850
    dec1 = _run_plateau(1.850)
    assert dec1.should_grow  # type: ignore[attr-defined]
    ctrl.record_growth_applied(dec1.deltas, val_loss=1.850)  # type: ignore[attr-defined]

    # Growth #2 at 1.850 (0 gain from #1 -> ineffective=1), but real drop afterwards resets counter
    dec2 = _run_plateau(1.850)
    assert dec2.should_grow  # type: ignore[attr-defined]
    assert all(st.consecutive_ineffective_growths == 1 for st in ctrl.group_stats)
    ctrl.record_growth_applied(dec2.deltas, val_loss=1.850)  # type: ignore[attr-defined]

    # Real drop to 1.845 (>= min_post_growth_gain=1e-3) resets consecutive_ineffective_growths -> 0
    dec_gain = _run_plateau(1.845)
    assert dec_gain.should_grow  # type: ignore[attr-defined]
    assert all(st.consecutive_ineffective_growths == 0 for st in ctrl.group_stats)
    ctrl.record_growth_applied(dec_gain.deltas, val_loss=1.845)  # type: ignore[attr-defined]

    # Now two consecutive zero-gain plateaus at 1.845 -> 2nd must lock all groups immediately
    dec_fail1 = _run_plateau(1.845)
    assert dec_fail1.should_grow  # type: ignore[attr-defined]
    assert all(st.consecutive_ineffective_growths == 1 for st in ctrl.group_stats)
    ctrl.record_growth_applied(dec_fail1.deltas, val_loss=1.845)  # type: ignore[attr-defined]

    dec_locked = _run_plateau(1.845)
    assert not dec_locked.should_grow  # type: ignore[attr-defined]
    assert dec_locked.reason == "all_groups_growth_locked"  # type: ignore[attr-defined]
    assert all(st.growth_locked for st in ctrl.group_stats)
    assert all(st.lock_reason.startswith("no_val_gain") for st in ctrl.group_stats)

    # Upward distribution shift (> 1.845 + 0.05) auto-unlocks and allows growth again
    dec_unlocked = _run_plateau(1.920)
    assert dec_unlocked.should_grow  # type: ignore[attr-defined]
    assert all(not st.growth_locked for st in ctrl.group_stats)


def test_w_proj_svd_credit_directions_align_birth_and_stay_neutral() -> None:
    """`get_credit_directions` extracts SVD subspace from W_proj grad and preserves birth neutrality."""
    torch.manual_seed(2028)
    model = TaijiEventGraphV5(_tiny_cfg_for_credit())
    ctrl = V5PressureGrowthController(model.cfg.n_groups)
    grp0 = cast(V5EventGroup, model.groups[0])
    d = grp0.d_model
    x_dim = grp0.W_proj.weight.shape[1]

    u_raw = torch.randn(d, 2)
    u_true, _ = torch.linalg.qr(u_raw)
    v_true = torch.randn(x_dim, 2)
    rank2_grad = u_true @ v_true.T

    for _ in range(4):
        grp0.R.grad = torch.ones_like(grp0.R)
        grp0.P.grad = torch.ones_like(grp0.P)
        grp0.W_proj.weight.grad = rank2_grad.clone()
        ctrl.observe_step(model, 1.80)

    dirs, meta = ctrl.get_credit_directions(model, 0, max_rank=4)
    assert dirs is not None
    assert meta["credit_source"] == "w_proj"
    assert meta["credit_rank"] == 2
    assert meta["credit_energy_explained"] > 0.99
    # Subspace alignment: ||U_true^T dirs||_F^2 / 2 == 1.0
    align = float((u_true.T @ dirs).pow(2).sum().item()) / 2.0
    assert align > 0.99

    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits_before = model.forward_stage1_byte_lm(x)
    model.grow_units_v5_neutral_(0, 4, seed=77, credit_directions=dirs)
    with torch.no_grad():
        logits_after = model.forward_stage1_byte_lm(x)
    assert float((logits_before - logits_after).abs().max().item()) < 1e-5
    # First 2 newborn columns of P span u_true
    p_new_sub = grp0.P[:, -4:-2].detach().float()
    p_align = float((u_true.T @ p_new_sub).pow(2).sum().item()) / 2.0
    assert p_align > 0.99


def _tiny_cfg_for_credit() -> V5GraphConfig:
    return V5GraphConfig(
        n_groups=3,
        d_model=32,
        u_per_group=16,
        rec_rank=8,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        p_drives=5,
        work_buffer_cap=16,
        patch_size=4,
    )
