"""Regression tests for noise-immune, per-group demand-driven v5 pressure growth."""

from __future__ import annotations

from typing import cast

import torch

from taiji.event_graph_v5 import V5_PRESETS, TaijiEventGraphV5, V5EventGroup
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
