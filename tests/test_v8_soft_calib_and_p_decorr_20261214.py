"""Tests for continuous 0~1 soft calibration, P decorrelation, and anti-crowding d_p."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from taiji.v8.config import V7GraphConfig
from taiji.v8.event_core import V7EventGraphCore, compute_event_core_p_decorr_loss
from taiji.v8.growth_controller import V7GrowthConfig, V7GrowthController, V7GrowthDecision
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig
from taiji.v8.model import TaijiEventGraphV8


def _small_model(seed: int = 7) -> TaijiEventGraphV8:
    torch.manual_seed(seed)
    cfg = V7GraphConfig(
        n_groups=2,
        d_model=32,
        head_dim=16,
        d_cog=16,
        u_per_group=10,
        rec_rank=4,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=1,
        mem_k=16,
        mem_v=16,
        n_world_heads=1,
        taus=(4.0, 8.0),
        vocab_size=256,
        work_buffer_cap=32,
    )
    return TaijiEventGraphV8(cfg)


def test_soft_homing_converges_off_grid_and_preserves_checkpoint_state() -> None:
    # Target minima far off the old 0.25 grid (0.63 and 0.37) both with & without eval_fn.
    for g_star in (0.63, 0.37):
        for use_eval in (False, True):
            model = _small_model(seed=13)
            ev = model.grow_serial_stage_neutral_(seed=13)
            hcfg = V7SelfCalibrationConfig(settle_steps=0, min_gate_tol=0.03)
            hctrl = V7HomeostasisController(hcfg)
            task = hctrl.register_growth(
                model, "serial_stage", {"events": [ev]}, step=10, pre_growth_val=2.0
            )
            assert task is not None
            comp = task.components[0]

            saw_homing = False
            did_roundtrip = False
            for step in range(20, 45):
                comp = hctrl.tasks[0].components[0]
                if comp.status == "resting_equilibrium":
                    break
                if comp.status == "homing":
                    saw_homing = True
                    if not did_roundtrip:
                        sd = hctrl.state_dict()
                        hctrl = V7HomeostasisController(hcfg)
                        hctrl.load_state_dict(sd)
                        did_roundtrip = True
                        comp = hctrl.tasks[0].components[0]
                        assert comp.status == "homing"
                        assert hctrl.has_active_calibration() is True
                        assert hctrl.active_tracked_axes() == frozenset(["serial_stage"])
                comp.sens_obs = 5
                comp.sens_ema = 2.0 * (comp.gate - g_star)
                eval_fn = (
                    (lambda m=model, tgt=g_star: (m.gates.serial_stage_gates[1] - tgt) ** 2)
                    if use_eval
                    else None
                )
                hctrl.step_training_calibration(model, step=step, eval_fn=eval_fn)

            final_comp = hctrl.tasks[0].components[0]
            assert saw_homing is True
            assert did_roundtrip is True
            assert final_comp.status == "resting_equilibrium"
            assert abs(final_comp.gate - g_star) <= 0.03
            assert model.gates.serial_stage_gates[1] == pytest.approx(final_comp.gate, abs=1e-4)

    # Pure eval-only step barrier (sens_obs == 0): never leave model on a degraded gate.
    model_bar = _small_model(seed=19)
    ev_b = model_bar.grow_serial_stage_neutral_(seed=19)
    hctrl_b = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=0, min_gate_tol=0.03))
    hctrl_b.register_growth(
        model_bar, "serial_stage", {"events": [ev_b]}, step=10, pre_growth_val=2.0
    )
    g_floor = 0.61

    def _bar_eval() -> float:
        return 0.0 if model_bar.gates.serial_stage_gates[1] >= g_floor else 0.05

    for step in range(20, 45):
        c_b = hctrl_b.tasks[0].components[0]
        if c_b.status == "resting_equilibrium":
            break
        hctrl_b.step_training_calibration(
            model_bar,
            step=step,
            eval_fn=_bar_eval,
        )
        assert model_bar.gates.serial_stage_gates[1] >= g_floor
    c_final = hctrl_b.tasks[0].components[0]
    assert c_final.status == "resting_equilibrium"
    assert g_floor <= c_final.gate <= g_floor + 0.03

    # Immediate load-bearing at 1.0 still locks in 1 step; useless block still excises to 0.0.
    m_imm = _small_model(seed=23)
    ev_imm = m_imm.grow_serial_stage_neutral_(seed=23)
    h_imm = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=0))
    t_imm = h_imm.register_growth(
        m_imm, "serial_stage", {"events": [ev_imm]}, step=1, pre_growth_val=2.0
    )
    assert t_imm is not None
    t_imm.components[0].sens_obs = 5
    t_imm.components[0].sens_ema = -1e-2
    h_imm.step_training_calibration(m_imm, step=2)
    assert t_imm.components[0].status == "resting_equilibrium"
    assert t_imm.components[0].gate == pytest.approx(1.0)

    m_dead = _small_model(seed=29)
    ev_dead = m_dead.grow_serial_stage_neutral_(seed=29)
    h_dead = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=0))
    t_dead = h_dead.register_growth(
        m_dead, "serial_stage", {"events": [ev_dead]}, step=1, pre_growth_val=2.0
    )
    assert t_dead is not None
    for s in range(2, 10):
        if t_dead.components[0].status == "excised":
            break
        h_dead.step_training_calibration(m_dead, step=s, eval_fn=lambda: 1.5)
    assert t_dead.components[0].status == "excised"
    assert len(m_dead.serial_stages) == 1


def test_soft_rebound_proportional_delta_and_near_one_snap() -> None:
    model = _small_model(seed=31)
    ev = model.grow_serial_stage_neutral_(seed=31)
    hcfg = V7SelfCalibrationConfig(
        settle_steps=0,
        min_gate_tol=0.03,
        soft_rebound=True,
        rebound_min_step=0.05,
        rebound_max_step=0.15,
        rebound_sens_gain=100.0,
    )
    hctrl = V7HomeostasisController(hcfg)
    task = hctrl.register_growth(
        model, "serial_stage", {"events": [ev]}, step=1, pre_growth_val=2.0
    )
    assert task is not None
    comp = task.components[0]
    comp.status = "resting_equilibrium"
    comp.gate = 0.52
    comp.last_comfortable_gate = 0.52
    model.set_homeostatic_gate_("serial_stage", 1, 0.52)

    # Weak sensitivity (-6e-4 -> delta=0.06)
    comp.sens_obs = 5
    comp.sens_ema = -6e-4
    r1 = hctrl.try_rebound_resting_(model, axis="serial_stage", step=10)
    assert r1["rebounded"] is True
    assert r1["to_gate"] == pytest.approx(0.58)
    assert comp.sens_obs == 0 and comp.sens_ema == 0.0

    # Strong sensitivity (-5e-3 -> capped at max_step=0.15)
    comp.sens_obs = 5
    comp.sens_ema = -5e-3
    r2 = hctrl.try_rebound_resting_(model, axis="serial_stage", step=20)
    assert r2["rebounded"] is True
    assert r2["to_gate"] == pytest.approx(0.73)

    # Force pressure without grads -> smooth 0.10 delta (0.73 -> 0.83), not coarse 0.25
    r3 = hctrl.try_rebound_resting_(model, axis="serial_stage", force_pressure=True, step=30)
    assert r3["rebounded"] is True
    assert r3["to_gate"] == pytest.approx(0.83)

    # Near 1.0 snaps cleanly when 1.0 - new_g <= min_gate_tol
    comp.gate = 0.90
    model.set_homeostatic_gate_("serial_stage", 1, 0.90)
    comp.sens_obs = 5
    comp.sens_ema = -8e-4  # +0.08 -> 0.98 -> within 0.03 of 1.0 -> snap to 1.0
    r4 = hctrl.try_rebound_resting_(model, axis="serial_stage", step=40)
    assert r4["rebounded"] is True
    assert r4["to_gate"] == pytest.approx(1.0)
    assert model.gates.serial_stage_gates[1] == pytest.approx(1.0)

    # Online paired ABBA SPSA rebound uses soft step too:
    # sens_ema updates via 0.7 * (-6e-4) + 0.3 * (-1e-3) = -7.2e-4 => delta = 0.072
    comp.gate = 0.50
    comp.sens_obs = 8
    comp.sens_ema = -6e-4
    model.set_homeostatic_gate_("serial_stage", 1, 0.50)
    spsa = None
    for s in range(50, 56):
        spsa = hctrl.step_online_paired_spsa(
            model,
            surprise=float(model.gates.serial_stage_gates[1]) * -1e-3,
            is_low_risk_or_idle=True,
            step=s,
        )
        if spsa.get("transitions"):
            break
    assert spsa is not None and spsa["transitions"]
    assert spsa["transitions"][0]["action"] == "spsa_rebound"
    assert spsa["transitions"][0]["to_gate"] == pytest.approx(0.572, abs=1e-4)


def test_legacy_homeostasis_checkpoint_loads_without_bracket_keys() -> None:
    legacy_sd = {
        "next_task_id": 3,
        "last_eval_baseline": 1.6,
        "tasks": [
            {
                "task_id": 2,
                "axis": "serial_stage",
                "total_subblocks": 1,
                "created_step": 100,
                "created_action": 2.0,
                "pre_growth_val": 1.7,
                "completed": True,
                "components": [
                    {
                        "axis": "serial_stage",
                        "index": 1,
                        "gate": 0.5,
                        "status": "resting_equilibrium",
                        "settle_rem": 0,
                        "last_comfortable_gate": 0.5,
                        "base_cap": 0,
                        "sens_ema": -2e-4,
                        "sens_obs": 12,
                    }
                ],
            }
        ],
    }
    ctrl = V7HomeostasisController(V7SelfCalibrationConfig())
    ctrl.load_state_dict(legacy_sd)
    c = ctrl.tasks[0].components[0]
    assert c.gate == pytest.approx(0.5)
    assert c.bracket_lo is None and c.bracket_hi is None and c.last_free_gate is None
    assert ctrl.has_resting_capacity() is True


def test_event_core_p_decorr_loss_margin_and_padding_isolation() -> None:
    core = V7EventGraphCore(
        n_groups=2,
        d_model=16,
        head_dim=8,
        d_cog=8,
        u_per_group=6,
        rec_rank=4,
        p_drives=5,
        taus=(4.0, 8.0),
    )
    core.retire_and_compact_units_(0, [4, 5], min_units=4)
    assert core.u_counts == [4, 6]

    # Case A: orthogonal rows across all active slots -> loss is identically 0.0.
    with torch.no_grad():
        core.P.zero_()
        for i in range(4):
            core.P[0, i, i] = 2.0
        for i in range(6):
            core.P[1, i, i] = 1.5
    core.zero_grad(set_to_none=True)
    loss_orth = compute_event_core_p_decorr_loss(core, margin=0.25)
    assert float(loss_orth.item()) == 0.0
    loss_orth.backward()
    assert core.P.grad is not None and float(core.P.grad.abs().max().item()) == 0.0

    # Case B: crowded rows in group 0 + garbage inside padded slots P[0, 4:6].
    with torch.no_grad():
        core.P[0, 0, :] = 0.0
        core.P[0, 1, :] = 0.0
        core.P[0, 0, 0] = 1.0
        core.P[0, 1, 0] = 0.99
        core.P[0, 1, 1] = 0.10
        core.P[0, 4, 0] = 9.0
        core.P[0, 5, 0] = 9.0
    core.zero_grad(set_to_none=True)
    loss_crowd = compute_event_core_p_decorr_loss(core, margin=0.25)
    assert float(loss_crowd.item()) > 0.0
    loss_crowd.backward()
    assert core.P.grad is not None
    assert float(core.P.grad[0, 4:, :].abs().max().item()) == 0.0

    # Gradient descent decreases max off-diagonal |cos| in group 0 toward margin.
    opt = torch.optim.SGD([core.P], lr=0.5)
    with torch.no_grad():
        p0_init = F.normalize(core.P[0, :4, :], dim=-1)
        cos_init = float((p0_init[0] @ p0_init[1]).abs().item())
    for _ in range(25):
        opt.zero_grad()
        compute_event_core_p_decorr_loss(core, margin=0.25).backward()
        opt.step()
    with torch.no_grad():
        p0_end = F.normalize(core.P[0, :4, :], dim=-1)
        cos_end = float((p0_end[0] @ p0_end[1]).abs().item())
    assert cos_end < cos_init - 0.15


def test_anti_crowding_dp_avoids_crowded_subspace_and_keeps_theorem1_sum() -> None:
    torch.manual_seed(41)
    core = V7EventGraphCore(
        n_groups=2,
        d_model=16,
        head_dim=8,
        d_cog=8,
        u_per_group=6,
        rec_rank=4,
        p_drives=5,
        taus=(4.0, 8.0),
    )

    class _StubModel:
        def __init__(self, c: V7EventGraphCore) -> None:
            self.event_core = c

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.event_core.parameters())

        def topology_summary(self) -> dict[str, object]:
            return {}

    m = _StubModel(core)
    with torch.no_grad():
        core.P.zero_()
        # Source unit 0 lies along e_0; all 5 other units crowd along e_1.
        core.P[0, 0, 0] = 1.0
        core.P[0, 1:6, 1] = 1.0

    # Credit matrix has slightly larger SV on crowded e_1 (2.0) than uncrowded e_2 (1.95).
    m_eff = torch.zeros(16, 16, dtype=torch.float64)
    m_eff[0, 0] = 0.40
    m_eff[1, 1] = 2.00
    m_eff[2, 2] = 1.95

    ctrl_plain = V7GrowthController(2, V7GrowthConfig(twin_dp_crowding_beta=0.0))
    ctrl_plain.group_stats[0].static_credit_mat = m_eff.clone()
    dirs_plain, _ = ctrl_plain._d_p_directions(m, 0, [0])
    assert abs(float(dirs_plain[0][1])) > 0.99

    ctrl_anti = V7GrowthController(2, V7GrowthConfig(twin_dp_crowding_beta=2.0))
    ctrl_anti.group_stats[0].static_credit_mat = m_eff.clone()
    dirs_anti, meta_anti = ctrl_anti._d_p_directions(m, 0, [0])
    assert meta_anti["dp_crowding_beta"] == pytest.approx(2.0)
    assert abs(float(dirs_anti[0][2])) > 0.99
    assert abs(float(dirs_anti[0][1])) < 0.05

    # Rank-1 degenerate P (all rows strictly identical along e_0) produces finite d_p + exact Theorem-1 sum.
    with torch.no_grad():
        core.P[0, :, :] = 0.0
        core.P[0, :, 0] = 1.5
    p_pre = core.P.data[0, 0].clone()
    applied = ctrl_anti.apply_growth_plan(
        m,
        V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas={0: 1}),
        step=50,
    )
    assert applied["events"]
    s_slot = core.unit_ids[0].index(str(core.twin_pairs[-1]["src_id"]))
    d_slot = core.unit_ids[0].index(str(core.twin_pairs[-1]["dst_id"]))
    assert torch.isfinite(core.P.data[0, s_slot]).all()
    assert torch.isfinite(core.P.data[0, d_slot]).all()
    if s_slot == 0:
        assert torch.allclose(core.P.data[0, s_slot] + core.P.data[0, d_slot], p_pre, atol=1e-6)
