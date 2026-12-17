"""Tests for V8 6-axis macro balance, window thaw, and cross-event world_pred alignment."""

from __future__ import annotations

import copy
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from taiji.v8.config import V7GraphConfig
from taiji.v8.elastic import MatryoshkaLinear
from taiji.v8.growth_controller import V7GrowthConfig, V7GrowthController
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig
from taiji.v8.model import TaijiEventGraphV8


def _make_model(
    *,
    d_model: int = 96,
    head_dim: int = 32,
    d_cog: int = 48,
    n_groups: int = 4,
    u_per_group: int = 16,
    rec_rank: int = 8,
    n_serial_stages: int = 1,
    n_expr_layers: int = 1,
    n_evidence_heads: int = 2,
    work_buffer_cap: int = 32,
    n_world_heads: int = 2,
    seed: int = 17,
) -> TaijiEventGraphV8:
    torch.manual_seed(seed)
    taus = tuple(0.1 * (10.0**i) for i in range(n_groups))
    deltas = tuple([0.0, 0.05, 0.5][:n_evidence_heads])
    cfg = V7GraphConfig(
        n_groups=n_groups,
        d_model=d_model,
        head_dim=head_dim,
        d_cog=d_cog,
        u_per_group=u_per_group,
        rec_rank=rec_rank,
        n_serial_stages=n_serial_stages,
        n_expr_layers=n_expr_layers,
        n_evidence_heads=n_evidence_heads,
        mem_k=16,
        mem_v=16,
        n_world_heads=n_world_heads,
        taus=taus,
        deltas=deltas,
        vocab_size=259,
        work_buffer_cap=work_buffer_cap,
    )
    return TaijiEventGraphV8(cfg)


def test_plan_macro_axis_balanced_6axis_and_evidence_deltas() -> None:
    tiny = _make_model(
        d_model=96,
        d_cog=48,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        work_buffer_cap=32,
    )
    gcfg = V7GrowthConfig(max_d_model=256, max_wb_cap=128, max_cog_dim=128)
    ctrl_tiny = V7GrowthController(tiny.event_core.n_groups, gcfg)

    dec1 = ctrl_tiny._plan_macro_axis(tiny, {})
    assert dec1 is not None and dec1.axis == "expr_layer"

    ctrl_tiny.axis_locked["expr_layer"] = "test"
    dec2 = ctrl_tiny._plan_macro_axis(tiny, {})
    assert dec2 is not None and dec2.axis == "serial_stage"

    ctrl_tiny.axis_locked["serial_stage"] = "test"
    dec3 = ctrl_tiny._plan_macro_axis(tiny, {})
    assert dec3 is not None and dec3.axis == "bus_dim"

    # With d_model=96, cog_dim (48+32=80 > 96//2) must stay held back.
    for ax in ("bus_dim", "window", "evidence_head"):
        ctrl_tiny.axis_locked[ax] = "test"
    assert ctrl_tiny._plan_macro_axis(tiny, {}) is None

    # R2 mid-run topology: un-starves window -> evidence_head (with delta=0.5) -> cog_dim.
    r2_like = _make_model(
        d_model=160,
        d_cog=48,
        n_serial_stages=3,
        n_expr_layers=4,
        n_evidence_heads=2,
        work_buffer_cap=32,
    )
    ctrl_r2 = V7GrowthController(r2_like.event_core.n_groups, gcfg)
    ctrl_r2.axis_growth_counts["bus_dim"] = 2

    dec_win = ctrl_r2._plan_macro_axis(r2_like, {})
    assert dec_win is not None and dec_win.axis == "window" and dec_win.scalar_delta == 32
    ctrl_r2.apply_growth_plan(r2_like, dec_win, step=10)
    assert r2_like.cfg.work_buffer_cap == 64

    dec_ev = ctrl_r2._plan_macro_axis(r2_like, {})
    assert dec_ev is not None and dec_ev.axis == "evidence_head"
    ctrl_r2.apply_growth_plan(r2_like, dec_ev, step=20)
    assert len(r2_like.cognitive.K_heads) == 3
    assert r2_like.cognitive.deltas[-1] == pytest.approx(0.5)

    # Now d_model=160 allows cog_dim 48->80 (<= 160 // 2).
    for ax in ("expr_layer", "serial_stage", "bus_dim", "window", "evidence_head"):
        ctrl_r2.axis_locked[ax] = "test"
    dec_cog = ctrl_r2._plan_macro_axis(r2_like, {})
    assert dec_cog is not None and dec_cog.axis == "cog_dim" and dec_cog.scalar_delta == 32


def test_expand_window_inv1_thaw_and_capsule_roundtrip() -> None:
    model = _make_model(d_model=64, head_dim=32, d_cog=32, n_groups=2, work_buffer_cap=32, seed=23)
    model.eval()
    torch.manual_seed(5)
    xb = torch.randint(32, 127, (2, 256), dtype=torch.long)
    with torch.no_grad():
        lg0 = model.forward_stage1_byte_lm(xb[:, :-1])
        denom = max(float(lg0.abs().max().item()), 1e-12)

    ev = model.expand_window_neutral_(32)
    assert ev["before_cap"] == 32 and ev["work_buffer_cap"] == 64
    assert model._window_thaw_start == 32
    assert model._window_thaw_remaining == 800
    assert torch.allclose(
        model.wb_rel_bias[:, 32:], torch.full_like(model.wb_rel_bias[:, 32:], -14.0)
    )
    assert torch.allclose(
        model.expr_plane.ctx_rel_bias[:, 32:],
        torch.full_like(model.expr_plane.ctx_rel_bias[:, 32:], -14.0),
    )

    with torch.no_grad():
        lg1 = model.forward_stage1_byte_lm(xb[:, :-1])
    rel = float((lg1 - lg0).abs().max().item()) / denom
    assert rel <= 1e-5

    # Simulate an entry already warmed above target (-1.5): thaw must never pull it down.
    with torch.no_grad():
        model.wb_rel_bias[0, 40] = -0.5
    rem_mid = model.step_window_tail_thaw_()
    assert rem_mid == 799
    assert float(model.wb_rel_bias[0, 40].item()) == pytest.approx(-0.5)
    assert float(model.wb_rel_bias[0, 32].item()) > -14.0

    # INV-2 round-trip preserves thaw state, and complete thaw settles smoothly near -1.5.
    cap = model.export_capsule()
    restored = TaijiEventGraphV8.from_capsule(cap, device="cpu")
    assert restored._window_thaw_start == 32
    assert restored._window_thaw_remaining == 799
    for _ in range(799):
        restored.step_window_tail_thaw_()
    assert restored._window_thaw_remaining == 0
    assert float(restored.wb_rel_bias[0, 32].item()) > -2.0
    assert float(restored.expr_plane.ctx_rel_bias[0, 32].item()) > -2.0

    # Shrink resets thaw window cleanly.
    restored.expand_window_neutral_(16)
    assert restored._window_thaw_remaining == 800
    shrink_ev = restored.shrink_window_exact_(32)
    assert shrink_ev["removed"] is True
    assert restored._window_thaw_start == 32
    assert restored._window_thaw_remaining == 0


def test_forward_cross_event_window_goal_horizon_and_world_up_wakeup() -> None:
    base = _make_model(
        d_model=64,
        head_dim=32,
        d_cog=32,
        n_groups=2,
        u_per_group=16,
        rec_rank=8,
        work_buffer_cap=32,
        seed=31,
    )
    torch.manual_seed(99)
    s0 = torch.randint(32, 127, (64,), dtype=torch.long)
    s1 = torch.randint(32, 127, (64,), dtype=torch.long)
    with torch.no_grad():
        u0 = base.text_organ.encode_bytes(s0)
        u1 = base.text_organ.encode_bytes(s1)

    # Backward compatibility when optional goal / pred_horizon_dt are omitted vs provided.
    m_plain = copy.deepcopy(base).train()
    out_plain = m_plain.forward_cross_event_window(
        [{"dt": 0.0, "u_n": u0, "target_u_next": u1, "work_microsteps": 1}]
    )
    out_plain["l_world"].backward()
    wg_plain = cast(MatryoshkaLinear, m_plain.cognitive.world_in_g[0]).weight
    assert wg_plain.grad is None or float(wg_plain.grad.abs().sum().item()) == 0.0

    m_goal = copy.deepcopy(base).train()
    out_goal = m_goal.forward_cross_event_window(
        [
            {
                "dt": 0.0,
                "u_n": u0,
                "goal": u0,
                "target_u_next": u1,
                "pred_horizon_dt": 0.75,
                "work_microsteps": 1,
            }
        ]
    )
    out_goal["l_world"].backward()
    wg_goal = cast(MatryoshkaLinear, m_goal.cognitive.world_in_g[0]).weight
    assert wg_goal.grad is not None
    assert float(wg_goal.grad.abs().sum().item()) > 1e-6
    assert abs(float(out_goal["l_world"].item()) - float(out_plain["l_world"].item())) > 1e-4

    # Bus expansion zeroes new world_up rows [64:]; short training wakes them up & raises cos.
    model = copy.deepcopy(base).train()
    model.grow_bus_dim_neutral_(32, seed=41)
    assert model.cfg.d_model == 96
    assert float(model.cognitive.world_up.weight[64:].abs().sum().item()) == 0.0

    torch.manual_seed(123)
    with torch.no_grad():
        # Force meaningful energy on new bus dims [64:96] to mimic live widened text_organ.
        model.text_organ.to_event.weight[64:].normal_(std=0.25)
        u_a = model.text_organ.encode_bytes(torch.randint(32, 90, (64,), dtype=torch.long))
        u_b = model.text_organ.encode_bytes(torch.randint(90, 127, (64,), dtype=torch.long))
        u_c = model.text_organ.encode_bytes(torch.randint(48, 110, (64,), dtype=torch.long))
    assert float(u_b[64:].norm().item()) > 0.05

    def _measure_cos() -> tuple[float, float]:
        with torch.no_grad():
            st = model.init_state()
            ze = torch.zeros(model.cfg.d_model)
            st = model.op_event_jump(
                st,
                u_n=u_a,
                goal_n=u_a,
                action_n=ze,
                time_emb=ze,
                source_emb=ze,
                drives=torch.zeros(model.cfg.p_drives),
            )
            wp = model.predict_world(st, u_a, ze, 0.5)
            z_b = model.cognitive.bus_to_cog(u_b)
            recon_b = model.cognitive.world_up(z_b, out_dim=model.cfg.d_model)
            cos_wp = float(F.cosine_similarity(wp["u_next_mean"].unsqueeze(0), u_b.unsqueeze(0)))
            cos_rc = float(F.cosine_similarity(recon_b.unsqueeze(0), u_b.unsqueeze(0)))
            return cos_wp, cos_rc

    cos_wp0, cos_rc0 = _measure_cos()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    events = [
        {
            "dt": 0.0,
            "u_n": u_a,
            "goal": u_a,
            "target_u_next": u_b,
            "pred_horizon_dt": 0.5,
            "work_microsteps": 1,
        },
        {
            "dt": 0.5,
            "u_n": u_b,
            "goal": u_a,
            "target_u_next": u_c,
            "pred_horizon_dt": 0.25,
            "work_microsteps": 1,
        },
    ]
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        res = model.forward_cross_event_window(events)
        res["loss"].backward()
        opt.step()

    cos_wp1, cos_rc1 = _measure_cos()
    new_rows_norm = float(model.cognitive.world_up.weight[64:].norm().item())
    assert new_rows_norm > 0.05
    assert cos_rc1 > cos_rc0 + 0.25 and cos_rc1 > 0.5
    assert cos_wp1 > cos_wp0 + 0.25 and cos_wp1 > 0.5


def test_excised_macro_axis_demotes_locks_and_cannot_starve_siblings() -> None:
    # 1. V7HomeostasisController.active_calibration_axes distinguishes active tasks from resting/excised.
    m_cal = _make_model(d_model=96, d_cog=48, n_evidence_heads=2, work_buffer_cap=32, seed=41)
    hctrl = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=1, probe_step=0.25))
    ev_cal = m_cal.grow_evidence_head_neutral_(delta_init=0.5)
    hctrl.register_growth(
        m_cal,
        "evidence_head",
        {"events": [ev_cal]},
        step=10,
        pre_growth_val=1.35,
    )
    assert hctrl.active_calibration_axes() == frozenset({"evidence_head"})
    assert hctrl.active_tracked_axes() == frozenset({"evidence_head"})

    hctrl.step_training_calibration(m_cal, step=11, eval_fn=lambda: 1.0)
    assert hctrl.active_calibration_axes() == frozenset({"evidence_head"})

    comp = hctrl.tasks[0].components[0]
    comp.sens_obs = 1
    comp.sens_ema = -1e-2
    hctrl.step_training_calibration(m_cal, step=12)
    assert comp.status == "homing"
    assert hctrl.active_calibration_axes() == frozenset({"evidence_head"})

    comp.sens_obs = 1
    comp.sens_ema = 0.0
    hctrl.step_training_calibration(m_cal, step=13)
    assert comp.status == "resting_equilibrium"
    assert 0.0 < comp.gate < 1.0
    assert hctrl.active_calibration_axes() == frozenset()
    assert hctrl.active_tracked_axes() == frozenset({"evidence_head"})

    m_ex = _make_model(d_model=96, d_cog=48, n_evidence_heads=2, work_buffer_cap=32, seed=43)
    hctrl_ex = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=0, probe_step=0.25))
    ev_ex = m_ex.grow_evidence_head_neutral_(delta_init=0.5)
    hctrl_ex.register_growth(
        m_ex,
        "evidence_head",
        {"events": [ev_ex]},
        step=10,
        pre_growth_val=1.35,
    )
    for step_idx in range(11, 15):
        hctrl_ex.step_training_calibration(m_ex, step=step_idx, eval_fn=lambda: 1.0)
    assert len(m_ex.cognitive.K_heads) == 2
    assert hctrl_ex.active_calibration_axes() == frozenset()

    # 2. On R2-like topology, active-calibrating guard protects pending_growth_eval & skips calibrating axis.
    r2_like = _make_model(
        d_model=160,
        d_cog=48,
        n_serial_stages=3,
        n_expr_layers=4,
        n_evidence_heads=2,
        work_buffer_cap=64,
        seed=47,
    )
    gcfg = V7GrowthConfig(
        window_size=4,
        cooldown_evals=6,
        max_d_model=256,
        max_wb_cap=128,
        max_cog_dim=128,
        max_consecutive_ineffective_growths=2,
    )
    ctrl = V7GrowthController(r2_like.event_core.n_groups, gcfg)
    ctrl.axis_growth_counts["bus_dim"] = 2
    ctrl.last_val_loss = 1.35

    dec0 = ctrl._plan_macro_axis(r2_like, {})
    assert dec0 is not None and dec0.axis == "evidence_head"
    ctrl.apply_growth_plan(r2_like, dec0, step=10)
    assert len(r2_like.cognitive.K_heads) == 3
    assert ctrl.pending_growth_eval is True

    ctrl.cooldown_rem = 0
    ctrl.axis_ineffective["evidence_head"] = 1
    ctrl.val_window = [1.35, 1.35, 1.35, 1.35]
    ctrl.train_window = [1.35, 1.35, 1.35, 1.35]
    ctrl.evaluate_and_plan(
        r2_like,
        val_loss=1.34,
        cur_lr=1e-3,
        peak_lr=1e-3,
        step=20,
        calibrating_axes=frozenset({"evidence_head"}),
    )
    assert ctrl.pending_growth_eval is True
    assert ctrl.axis_ineffective.get("evidence_head") == 1
    dec_skip = ctrl._plan_macro_axis(r2_like, {}, calibrating_axes=frozenset({"evidence_head"}))
    assert dec_skip is not None and dec_skip.axis == "serial_stage"

    # 3. 1st excision disarms pending_growth_eval, keeps count=1, and demotes evidence_head below tier-3 siblings.
    ctrl.axis_ineffective.pop("evidence_head", None)
    r2_like.prune_evidence_head_exact_(2, min_heads=1)
    ctrl.record_calibration_feedback("evidence_head", 0.0)
    assert ctrl.pending_growth_eval is False
    assert ctrl.axis_ineffective.get("evidence_head") == 1
    assert "evidence_head" not in ctrl.axis_locked

    ctrl.val_window = [1.35, 1.35, 1.35, 1.35]
    ctrl.train_window = [1.35, 1.35, 1.35, 1.35]
    ctrl.evaluate_and_plan(r2_like, val_loss=1.34, cur_lr=1e-3, peak_lr=1e-3, step=30)
    assert ctrl.axis_ineffective.get("evidence_head") == 1

    dec_t3_serial = ctrl._plan_macro_axis(r2_like, {})
    assert dec_t3_serial is not None and dec_t3_serial.axis == "serial_stage"
    ctrl_probe = copy.deepcopy(ctrl)
    ctrl_probe.axis_locked["serial_stage"] = "test"
    dec_t3_bus = ctrl_probe._plan_macro_axis(r2_like, {})
    assert dec_t3_bus is not None and dec_t3_bus.axis == "bus_dim"
    ctrl_probe.axis_locked["bus_dim"] = "test"
    dec_t3_win = ctrl_probe._plan_macro_axis(r2_like, {})
    assert dec_t3_win is not None and dec_t3_win.axis == "window"
    ctrl_probe.axis_locked["window"] = "test"
    dec_t3_ev = ctrl_probe._plan_macro_axis(r2_like, {})
    assert dec_t3_ev is not None and dec_t3_ev.axis == "evidence_head"

    # 4. 2nd excision locks evidence_head and populates decision.locked_axes across returns.
    ctrl.apply_growth_plan(r2_like, dec_t3_ev, step=35)
    r2_like.prune_evidence_head_exact_(2, min_heads=1)
    ctrl.record_calibration_feedback("evidence_head", 0.0)
    assert ctrl.axis_locked.get("evidence_head") == "zero_retention_excised(2)"

    dec_cd = ctrl.evaluate_and_plan(r2_like, val_loss=1.34, cur_lr=1e-3, peak_lr=1e-3, step=36)
    assert dec_cd.locked_axes == {"evidence_head": "zero_retention_excised(2)"}

    ctrl.cooldown_rem = 0
    ctrl.bus_static_obs = 1
    ctrl.bus_static_coh = 0.5
    ctrl.val_window = [1.34, 1.34, 1.34, 1.34]
    ctrl.train_window = [1.34, 1.34, 1.34, 1.34]
    dec_eval = ctrl.evaluate_and_plan(r2_like, val_loss=1.34, cur_lr=1e-3, peak_lr=1e-3, step=40)
    assert dec_eval.locked_axes == {"evidence_head": "zero_retention_excised(2)"}
    assert dec_eval.axis == "serial_stage"

    for ax in ("expr_layer", "serial_stage", "bus_dim", "window", "cog_dim"):
        ctrl.axis_locked[ax] = "test"
    assert ctrl._plan_macro_axis(r2_like, {}) is None
