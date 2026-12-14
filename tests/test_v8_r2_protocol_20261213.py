"""V8 R2 Unified Protocol contract tests (2026-12-13).

Verifies:
1. Optimization Action (Lambda = sum eta_eff) non-uniform Newey-West slope test &
   LR cosine-tail false-plateau immunity.
2. Action-based LR warmup & twin catch-up boost schedules + prune_invalid retention.
3. 1st-order dead-unit pruning (preserving small live units) + min-batch pre-check
   skipping unnecessary eval passes & capsule snapshots.
4. Capacity-ceiling gate blocking premature growth while dead capacity / recent
   batch pruning exists, then unblocking once redundancy clears.
5. R2 twin lifecycle: `keep` permanently exits `twin_pairs_due` & protection,
   `defer` stays protected through `twin_max_defers` and graduates as
   `graduate_neutral`, and `r2_twin_lifecycle` skips V7 unit cohort locks.
6. Homeostasis action-horizon settle & `state_dict`/`load_state_dict` persistence.
7. Growth controller R2 clock/prune state persistence round-trip.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from scripts.training import train_v8_stage1
from taiji.v8.config import V7GraphConfig
from taiji.v8.event_core import V7EventGraphCore
from taiji.v8.growth_controller import (
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
    compute_newey_west_slope_test,
)
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig
from taiji.v8.model import TaijiEventGraphV8

CORE_KW: dict[str, Any] = {
    "n_groups": 3,
    "d_model": 32,
    "head_dim": 16,
    "d_cog": 16,
    "u_per_group": 12,
    "rec_rank": 8,
    "p_drives": 5,
    "taus": (4.0, 8.0, 16.0),
}


class _StubModel:
    def __init__(self, core: V7EventGraphCore) -> None:
        self.event_core = core
        self.cfg = SimpleNamespace(d_model=int(core.d_model))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.event_core.parameters())

    def topology_summary(self) -> dict[str, Any]:
        return {}


def _stub_model(seed: int = 11) -> _StubModel:
    torch.manual_seed(seed)
    return _StubModel(V7EventGraphCore(**CORE_KW))


def _with_probe(ctrl: V7GrowthController, g: int, seed: int = 17) -> None:
    gen = torch.Generator().manual_seed(seed)
    ctrl.group_stats[g].static_credit_mat = torch.randn(32, 32, generator=gen, dtype=torch.float64)


def test_r2_newey_west_nonuniform_x_and_lr_tail_plateau_immunity() -> None:
    # Linear loss drop vs Optimization Action Lambda: exact slope & length mismatch guard.
    xs = [0.0, 0.05, 0.08, 0.09, 0.095, 0.098, 0.100, 0.101]
    ys = [2.0 - 0.5 * x for x in xs]
    res = compute_newey_west_slope_test(ys, x_values=xs, max_lag=2)
    assert res["slope"] == pytest.approx(-0.5, rel=1e-6, abs=1e-6)

    with pytest.raises(ValueError, match="x_values length"):
        compute_newey_west_slope_test([1.0, 2.0, 3.0], x_values=[0.0, 1.0])

    # Cosine LR tail scenario: tiny dVal per eval (-1.2e-4), but tiny dLambda (0.004) =>
    # dVal/dLambda = -0.03 << -0.008 => R2 sees still-descending, whereas step-mode false-plateaus.
    vals = [1.8000 - i * 1.2e-4 for i in range(8)]
    actions = [1.0 + i * 0.004 for i in range(8)]
    for mode_action, expect_grow in ((False, True), (True, False)):
        m = _stub_model(seed=21)
        cfg = V7GrowthConfig(
            window_size=8,
            cooldown_evals=0,
            opt_action_mode=mode_action,
            min_val_slope=3e-4,
            min_train_slope=2e-4,
            min_lr_frac=0.0,
            min_val_slope_per_action=0.008,
            min_train_slope_per_action=0.005,
            plateau_lcb_margin_per_action=0.04,
            pressure_threshold=0.45,
        )
        ctrl = V7GrowthController(3, cfg)
        _with_probe(ctrl, 0)
        ctrl.group_stats[0].ema_saturation = 0.9
        ctrl.group_stats[0].ema_unit_util = 1.0
        ctrl.group_stats[0].ema_grad_mean = 1.0
        ctrl.group_stats[0].static_coh = 0.6
        ctrl.group_stats[0].static_obs = 5
        ctrl.group_stats[0].observations = 20
        dec: V7GrowthDecision | None = None
        for v, a in zip(vals, actions, strict=True):
            ctrl.cum_opt_action = a
            dec = ctrl.evaluate_and_plan(
                m,
                val_loss=v,
                cur_lr=2e-5,
                peak_lr=3e-4,
                fallback_train_ce=v,
                cur_action=a,
            )
        assert dec is not None
        assert dec.should_grow is expect_grow
        if mode_action:
            assert dec.reason == "val_still_descending"


def test_r2_warmup_manager_action_budget_and_twin_boost_parity() -> None:
    p_slow = torch.nn.Parameter(torch.zeros(4))
    p_fast = torch.nn.Parameter(torch.zeros(4))
    opt_slow = torch.optim.SGD([p_slow], lr=1.5e-4)
    opt_fast = torch.optim.SGD([p_fast], lr=3.0e-4)

    mgr_slow = V7ParamGroupWarmupManager()
    mgr_fast = V7ParamGroupWarmupManager()
    mgr_slow.attach_param_group(opt_slow, 0, base_lr=1.5e-4, warmup_steps=100, action_budget=0.03)
    mgr_fast.attach_param_group(opt_fast, 0, base_lr=3.0e-4, warmup_steps=100, action_budget=0.03)

    # Half the LR over twice the steps yields identical cumulative action & retires identically.
    for _ in range(99):
        assert mgr_slow.step(1.5e-4) == 1
    assert mgr_slow.step(1.5e-4) == 1  # action = 100 * 1.5e-4 = 0.015 < 0.03
    for _ in range(50):
        mgr_fast.step(3.0e-4)  # action = 50 * 3.0e-4 = 0.015 < 0.03
    assert mgr_slow._group_schedules[0]["action_done"] == pytest.approx(0.015, abs=1e-9)
    assert mgr_fast._group_schedules[0]["action_done"] == pytest.approx(0.015, abs=1e-9)
    mgr_slow.apply_group_lrs(3.0e-4)
    mgr_fast.apply_group_lrs(3.0e-4)
    assert opt_slow.param_groups[0]["lr"] == pytest.approx(opt_fast.param_groups[0]["lr"], rel=1e-6)

    # Complete remaining 0.015 budget on both -> both retire & restore base LR.
    for _ in range(100):
        mgr_slow.step(1.5e-4)
    for _ in range(50):
        mgr_fast.step(3.0e-4)
    assert mgr_slow.active_count() == 0
    assert mgr_fast.active_count() == 0
    assert opt_slow.param_groups[0]["lr"] == pytest.approx(1.5e-4)
    assert opt_fast.param_groups[0]["lr"] == pytest.approx(3.0e-4)

    # Twin slice mask with ramp_steps=1 gets immediate boost_mult=3.0 on step 1, decays by action.
    w = torch.nn.Parameter(torch.zeros(4))
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
    mgr_slice = V7ParamGroupWarmupManager()
    mgr_slice.register_slice_mask(
        w, mask, warmup_steps=100, boost_mult=3.0, ramp_steps=1, action_budget=0.01
    )
    mgr_slice.snapshot_pre_step()
    with torch.no_grad():
        w.add_(0.1)
    assert mgr_slice.step(0.002) == 1  # step 1 before decay: prev_action=0 -> mult=3.0
    assert w[:2].tolist() == pytest.approx([0.3, 0.3], abs=1e-6)
    assert w[2:].tolist() == pytest.approx([0.1, 0.1], abs=1e-6)


def test_r2_dead_unit_selection_and_min_batch_precheck(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Small live units (sqrtF = 0.32 * med -> F = 0.1024 * med < 0.15 * med old) are spared.
    amps = torch.tensor([0.32, 0.45, 0.80, 1.00, 1.05, 1.20, 1.40, 1.60], dtype=torch.float32)
    assert V7GrowthController.select_dead_indices(amps.pow(2)) == []

    # True dead units (< 10% median amp AND < 15%/u_g share) are flagged.
    amps_dead = amps.clone()
    amps_dead[0] = 0.03
    amps_dead[1] = 0.04
    assert V7GrowthController.select_dead_indices(amps_dead.pow(2)) == [0, 1]

    # Extreme sparse zero tensor does not fail on med_amp == 0.
    sparse_scores = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert V7GrowthController.select_dead_indices(sparse_scores) == [1, 2, 3]

    # End-to-end _try_equal_standing_prune_v7 min-batch pre-check avoids evals when < min_batch.
    cfg = V7GraphConfig(
        n_groups=2,
        d_model=32,
        head_dim=16,
        d_cog=16,
        u_per_group=16,
        rec_rank=10,
        n_serial_stages=1,
        n_expr_layers=1,
        taus=(4.0, 8.0),
        vocab_size=256,
        work_buffer_cap=64,
    )
    model = TaijiEventGraphV8(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    gcfg = V7GrowthConfig(r2_twin_lifecycle=True, dead_rms_ratio=0.10, dead_share_ratio=0.15)
    gctrl = V7GrowthController(2, gcfg)
    for gi in range(2):
        gctrl.group_stats[gi].ema_unit_fisher = torch.ones(16, dtype=torch.float32)
        gctrl.group_stats[gi].ema_rank_fisher = torch.ones(10, dtype=torch.float32)
        gctrl.group_stats[gi].observations = 20
    # Inject 2 dead units total (< min_batch=4).
    assert gctrl.group_stats[0].ema_unit_fisher is not None
    gctrl.group_stats[0].ema_unit_fisher[:2] = 1e-6

    eval_calls = 0

    def _counting_eval(*_a: Any, **_kw: Any) -> tuple[float, float]:
        nonlocal eval_calls
        eval_calls += 1
        return 2.0, 2.885

    monkeypatch.setattr(train_v8_stage1, "_eval_val_v7", _counting_eval)
    dummy_val = np.zeros(256, dtype=np.uint16)
    warmup = V7ParamGroupWarmupManager()
    keep_param = model.expr_plane.expr_lm_head.weight
    warmup.register_slice_mask(keep_param, torch.ones_like(keep_param), warmup_steps=50)
    args = argparse.Namespace(
        r2_prune_mode=True,
        r2_twin_lifecycle=True,
        prune_dead_rms_ratio=0.10,
        prune_dead_share_ratio=0.15,
        prune_min_batch=4,
        prune_min_units=8,
        prune_thresh_ratio=0.15,
        prune_max_val_regress=0.005,
        prune_window_reset_tol=5e-3,
        batch_size=2,
        seq_len=32,
        weight_decay=0.01,
    )
    receipts = tmp_path / "prune.jsonl"
    model, opt, did_prune = train_v8_stage1._try_equal_standing_prune_v7(
        model=model,
        optimizer=opt,
        growth_ctrl=gctrl,
        warmup_mgr=warmup,
        val_ctrl_data=dummy_val,
        val_ctrl_batches=2,
        args=args,
        device=torch.device("cpu"),
        use_bf16=False,
        step=100,
        cur_lr=3e-4,
        prune_receipts_path=receipts,
        trigger="periodic",
    )
    assert did_prune is False
    assert eval_calls == 0
    assert gctrl.group_stats[0].last_prune_removed_units == 0
    assert warmup.active_count() == 1

    # Inject 4 dead units total (>= min_batch=4) -> executes prune AND preserves unrelated warmup.
    gctrl.group_stats[1].ema_unit_fisher = torch.ones(16, dtype=torch.float32)
    assert gctrl.group_stats[1].ema_unit_fisher is not None
    gctrl.group_stats[1].ema_unit_fisher[:2] = 1e-6
    model, opt, did_prune = train_v8_stage1._try_equal_standing_prune_v7(
        model=model,
        optimizer=opt,
        growth_ctrl=gctrl,
        warmup_mgr=warmup,
        val_ctrl_data=dummy_val,
        val_ctrl_batches=2,
        args=args,
        device=torch.device("cpu"),
        use_bf16=False,
        step=200,
        cur_lr=3e-4,
        prune_receipts_path=receipts,
        trigger="periodic",
    )
    assert did_prune is True
    assert eval_calls == 2  # pre + post ctrl eval ran once min_batch met
    assert model.event_core.u_counts == [14, 14]
    assert gctrl.group_stats[0].last_prune_removed_units == 2
    assert gctrl.group_stats[1].last_prune_removed_units == 2
    assert warmup.active_count() == 1  # unrelated slice warmup survived prune!


def test_r2_capacity_ceiling_gate_blocks_until_redundancy_clears() -> None:
    model = _stub_model(seed=31)
    cfg = V7GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        opt_action_mode=True,
        eval_action_budget=0.04,
        min_val_slope_per_action=0.05,
        min_train_slope_per_action=0.05,
        plateau_lcb_margin_per_action=0.05,
        min_lr_frac=0.0,
        capacity_ceiling_gate=True,
        max_dead_unit_frac_for_growth=0.05,
        dead_rms_ratio=0.10,
        dead_share_ratio=0.15,
    )
    ctrl = V7GrowthController(3, cfg)
    _with_probe(ctrl, 0)
    for gi in range(3):
        ctrl.group_stats[gi].observations = 20
        ctrl.group_stats[gi].ema_unit_fisher = torch.ones(12, dtype=torch.float32)
        ctrl.group_stats[gi].static_obs = 4
        ctrl.group_stats[gi].static_coh = 0.7 if gi == 0 else 0.05
        ctrl.group_stats[gi].ema_saturation = 0.9 if gi == 0 else 0.1
        ctrl.group_stats[gi].ema_unit_util = 1.0 if gi == 0 else 0.2
        ctrl.group_stats[gi].ema_grad_mean = 1.0 if gi == 0 else 0.1
    # 2/12 = 16.7% > 5% dead in group 0 -> blocked!
    assert ctrl.group_stats[0].ema_unit_fisher is not None
    ctrl.group_stats[0].ema_unit_fisher[:2] = 1e-8

    dec: V7GrowthDecision | None = None
    for i in range(4):
        ctrl.cum_opt_action = (i + 1) * 0.04
        dec = ctrl.evaluate_and_plan(
            model, val_loss=2.0, cur_lr=3e-4, peak_lr=3e-4, fallback_train_ce=2.0
        )
    assert dec is not None
    assert dec.should_grow is False
    assert dec.reason == "capacity_ceiling_unmet"

    # Now Fisher is clean (0% dead), BUT recent batch prune falls inside the current action_window!
    ctrl.group_stats[0].ema_unit_fisher[:2] = 1.0
    ctrl.group_stats[0].last_prune_removed_units = 2
    ctrl.group_stats[0].last_prune_action = ctrl.cum_opt_action
    dec = ctrl.evaluate_and_plan(
        model,
        val_loss=2.0,
        cur_lr=3e-4,
        peak_lr=3e-4,
        fallback_train_ce=2.0,
        cur_action=ctrl.cum_opt_action + 0.04,
    )
    assert dec.should_grow is False
    assert dec.reason == "capacity_ceiling_unmet"

    # Once window_size clean evals advance action_window[0] past last_prune_action -> unblocked!
    for _ in range(cfg.window_size):
        ctrl.cum_opt_action += 0.04
        dec = ctrl.evaluate_and_plan(
            model, val_loss=2.0, cur_lr=3e-4, peak_lr=3e-4, fallback_train_ce=2.0
        )
    assert dec.should_grow is True
    assert dec.axis == "units"


def test_r2_twin_lifecycle_keep_exit_defer_protection_graduate_and_cohort_skip() -> None:
    model = _stub_model(seed=43)
    cfg = V7GrowthConfig(
        opt_action_mode=True,
        r2_twin_lifecycle=True,
        twin_merge_action_budget=0.20,
        twin_max_defers=2,
        cohort_verify_steps=100,
    )
    ctrl = V7GrowthController(3, cfg)
    _with_probe(ctrl, 0)
    ctrl.cum_opt_action = 0.0
    applied = ctrl.apply_growth_plan(
        model,
        V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas={0: 1}),
        step=10,
        cur_action=0.0,
    )
    recs = applied["events"][0]["pairs"]
    assert len(recs) == 1
    assert model.event_core.twin_pairs[0]["born_action"] == pytest.approx(0.0)
    # Before horizon: protected, not due
    assert len(ctrl.protected_twin_units(model, 0)) == 2
    assert ctrl.twin_pairs_due(model, 50, cur_action=0.10) == []

    # Perturb R so cos_r < lineage guard (simulating functional differentiation for parity/keep tests)
    core = model.event_core
    s0 = core.unit_ids[0].index(recs[0]["src_id"])
    d0 = core.unit_ids[0].index(recs[0]["dst_id"])
    with torch.no_grad():
        core.R.data[0, :, d0] = -core.R.data[0, :, s0]

    # Window 1 -> defer #1 (stays protected!)
    ctrl.cum_opt_action = 0.20
    due1 = ctrl.twin_pairs_due(model, 100, cur_action=0.20)
    assert len(due1) == 1
    probe1 = ctrl.probe_pair_merged_(model, 0, due1[0]["src_id"], due1[0]["dst_id"])
    assert probe1 is not None
    v1 = ctrl.settle_pair(model, probe1, [0.0, 0.0, 0.0], step=100, cur_action=0.20)
    assert v1["verdict"] == "defer"
    assert model.event_core.twin_pairs[0]["settle_defers"] == 1
    assert len(ctrl.protected_twin_units(model, 0)) == 2
    assert ctrl.twin_pairs_due(model, 120, cur_action=0.25) == []

    # Window 2 -> defer #2 (stays protected!)
    due2 = ctrl.twin_pairs_due(model, 200, cur_action=0.40)
    assert len(due2) == 1
    probe2 = ctrl.probe_pair_merged_(model, 0, due2[0]["src_id"], due2[0]["dst_id"])
    assert probe2 is not None
    v2 = ctrl.settle_pair(model, probe2, [0.0, 0.0, 0.0], step=200, cur_action=0.40)
    assert v2["verdict"] == "defer"
    assert model.event_core.twin_pairs[0]["settle_defers"] == 2
    assert len(ctrl.protected_twin_units(model, 0)) == 2

    # Window 3 -> still parity band -> graduates neutrally and exits protection + due queue!
    ctrl.micro_verification_failed = True
    due3 = ctrl.twin_pairs_due(model, 300, cur_action=0.60)
    assert len(due3) == 1
    probe3 = ctrl.probe_pair_merged_(model, 0, due3[0]["src_id"], due3[0]["dst_id"])
    assert probe3 is not None
    v3 = ctrl.settle_pair(model, probe3, [0.0, 0.0, 0.0], step=300, cur_action=0.60)
    assert v3["verdict"] == "graduate_neutral"
    assert v3["structural"] is False
    assert model.event_core.twin_pairs[0]["settled"] == "graduate_neutral"
    assert ctrl.protected_twin_units(model, 0) == []
    assert ctrl.twin_pairs_due(model, 400, cur_action=1.00) == []
    assert ctrl.micro_verification_failed is False

    # Now birth a 2nd pair and test "keep" verdict stops re-probing and removes from protection.
    _with_probe(ctrl, 1)
    ctrl.apply_growth_plan(
        model,
        V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas={1: 1}),
        step=410,
        cur_action=1.00,
    )
    due_k = ctrl.twin_pairs_due(model, 500, cur_action=1.20)
    assert len(due_k) == 1
    assert len(ctrl.protected_twin_units(model, 1)) == 2
    probe_k = ctrl.probe_pair_merged_(model, 1, due_k[0]["src_id"], due_k[0]["dst_id"])
    assert probe_k is not None
    vk = ctrl.settle_pair(model, probe_k, [-0.01, -0.01, -0.01], step=500, cur_action=1.20)
    assert vk["verdict"] == "keep"
    assert len(core.twin_pairs) == 2
    assert core.twin_pairs[-1]["settled"] == "keep"
    assert ctrl.protected_twin_units(model, 1) == []
    assert ctrl.twin_pairs_due(model, 600, cur_action=2.00) == []

    # Unit cohorts do NOT fail/lock when r2_twin_lifecycle=True, while rank cohorts still verify.
    ctrl.group_stats[2].cohorts.append({"kind": "unit", "lo": 8, "hi": 12, "born_step": 0})
    ctrl.group_stats[2].cohorts.append({"kind": "rank", "lo": 4, "hi": 8, "born_step": 0})
    ctrl.group_stats[2].ema_unit_fisher = torch.ones(int(core.u_counts[2]))
    ctrl.group_stats[2].ema_unit_fisher[8:12] = 0.0
    ctrl.group_stats[2].ema_rank_fisher = torch.ones(int(core.r_counts[2]))
    ctrl.group_stats[2].ema_rank_fisher[4:8] = 0.0
    verdicts = ctrl._verify_cohorts(model, step=500)
    assert [v["kind"] for v in verdicts] == ["rank"]
    assert ctrl.group_stats[2].units_locked is False


def test_r2_homeostasis_action_horizon_and_state_roundtrip() -> None:
    cfg = V7GraphConfig(
        n_groups=2,
        d_model=32,
        head_dim=16,
        d_cog=16,
        u_per_group=8,
        rec_rank=4,
        n_serial_stages=1,
        n_expr_layers=1,
        taus=(4.0, 8.0),
        vocab_size=256,
        work_buffer_cap=64,
    )
    model = TaijiEventGraphV8(cfg)
    ev = model.grow_serial_stage_neutral_(seed=7)
    hcfg = V7SelfCalibrationConfig(settle_min_action=0.30, settle_max_action=0.60)
    hctrl = V7HomeostasisController(hcfg)
    task = hctrl.register_growth(
        model, "serial_stage", {"events": [ev]}, step=100, pre_growth_val=2.0, opt_action=1.0
    )
    assert task is not None
    assert task.created_action == pytest.approx(1.0)
    assert task.components[0].status == "settling"

    # Below settle_min_action=0.30 (delta=0.25) -> stays settling even with strong grad sensitivity.
    task.components[0].sens_obs = 5
    task.components[0].sens_ema = -1e-2
    hctrl.step_training_calibration(model, step=150, opt_action=1.25)
    assert task.components[0].status == "settling"

    # State dict round-trip preserves tasks, created_action, sensitivity EMA.
    sd = hctrl.state_dict()
    hctrl2 = V7HomeostasisController(hcfg)
    hctrl2.load_state_dict(sd)
    assert len(hctrl2.tasks) == 1
    assert hctrl2.tasks[0].created_action == pytest.approx(1.0)
    assert hctrl2.tasks[0].components[0].sens_ema == pytest.approx(-1e-2)

    # At delta=0.30 >= settle_min_action -> wakes into probing_down & resists due to strong sens_ema.
    res = hctrl2.step_training_calibration(model, step=200, opt_action=1.30)
    assert res["transitions"]
    assert hctrl2.tasks[0].components[0].status == "resting_equilibrium"


def test_r2_growth_controller_state_dict_roundtrip() -> None:
    cfg = V7GrowthConfig(opt_action_mode=True, capacity_ceiling_gate=True)
    ctrl = V7GrowthController(2, cfg)
    ctrl.cum_opt_action = 1.2345
    ctrl.action_window = [0.8, 0.9, 1.0]
    ctrl.cooldown_until_action = 1.4345
    ctrl.group_stats[0].last_prune_removed_units = 4
    ctrl.group_stats[0].last_prune_action = 1.12

    ctrl2 = V7GrowthController(2, cfg)
    ctrl2.load_state_dict(ctrl.state_dict())
    assert ctrl2.cum_opt_action == pytest.approx(1.2345)
    assert ctrl2.action_window == pytest.approx([0.8, 0.9, 1.0])
    assert ctrl2.cooldown_until_action == pytest.approx(1.4345)
    assert ctrl2.group_stats[0].last_prune_removed_units == 4
    assert ctrl2.group_stats[0].last_prune_action == pytest.approx(1.12)


def test_r2_compact_seed_auto_prune_min_units_and_resume_persistence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    small_cfg = V7GraphConfig(
        n_groups=2,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=24,
        rec_rank=8,
        n_serial_stages=1,
        n_expr_layers=1,
        taus=(4.0, 8.0),
        vocab_size=256,
        work_buffer_cap=32,
    )
    small_m = TaijiEventGraphV8(small_cfg)
    resolved_small = train_v8_stage1._resolve_prune_min_units(
        small_m, cli_prune_min_units=None, resumed_ck=None
    )
    assert resolved_small == 12
    assert (
        train_v8_stage1._resolve_prune_min_units(small_m, cli_prune_min_units=16, resumed_ck=None)
        == 16
    )

    tiny_m = TaijiEventGraphV8(V7GraphConfig(**{**small_cfg.to_dict(), "u_per_group": 16}))
    assert (
        train_v8_stage1._resolve_prune_min_units(tiny_m, cli_prune_min_units=None, resumed_ck=None)
        == 8
    )

    grown_m = TaijiEventGraphV8(V7GraphConfig(**{**small_cfg.to_dict(), "u_per_group": 64}))
    # Resuming from a compact seed checkpoint preserves prune_min_units=12 even after growth > 48
    assert (
        train_v8_stage1._resolve_prune_min_units(
            grown_m, cli_prune_min_units=None, resumed_ck={"prune_min_units": resolved_small}
        )
        == 12
    )
    assert (
        train_v8_stage1._resolve_prune_min_units(grown_m, cli_prune_min_units=None, resumed_ck=None)
        == 48
    )

    # Confirm equal-standing pruning actually removes dead units on u=24 (old 48 floor blocked this!)
    opt = torch.optim.AdamW(small_m.parameters(), lr=3e-4)
    gcfg = V7GrowthConfig(r2_twin_lifecycle=True, dead_rms_ratio=0.10, dead_share_ratio=0.15)
    gctrl = V7GrowthController(2, gcfg)
    for gi in range(2):
        u_f = torch.ones(24, dtype=torch.float32)
        u_f[:2] = 1e-6
        gctrl.group_stats[gi].ema_unit_fisher = u_f
        gctrl.group_stats[gi].ema_rank_fisher = torch.ones(8, dtype=torch.float32)
        gctrl.group_stats[gi].observations = 20

    monkeypatch.setattr(train_v8_stage1, "_eval_val_v7", lambda *_a, **_kw: (2.0, 2.885))
    args = argparse.Namespace(
        r2_prune_mode=True,
        r2_twin_lifecycle=True,
        prune_dead_rms_ratio=0.10,
        prune_dead_share_ratio=0.15,
        prune_min_batch=4,
        prune_min_units=resolved_small,
        prune_thresh_ratio=0.15,
        prune_max_val_regress=0.005,
        prune_window_reset_tol=5e-3,
        batch_size=2,
        seq_len=32,
        weight_decay=0.01,
    )
    warmup = V7ParamGroupWarmupManager()
    dummy_val = np.zeros(256, dtype=np.uint16)
    small_m, opt, did_prune = train_v8_stage1._try_equal_standing_prune_v7(
        model=small_m,
        optimizer=opt,
        growth_ctrl=gctrl,
        warmup_mgr=warmup,
        val_ctrl_data=dummy_val,
        val_ctrl_batches=2,
        args=args,
        device=torch.device("cpu"),
        use_bf16=False,
        step=100,
        cur_lr=3e-4,
        prune_receipts_path=tmp_path / "prune_compact.jsonl",
        trigger="periodic",
    )
    assert did_prune is True
    assert small_m.event_core.u_counts == [22, 22]


def test_r2_merge_undiff_yields_next_window_to_macro() -> None:
    def_cfg = V7GrowthConfig()
    assert def_cfg.min_val_slope_per_action == pytest.approx(0.030)
    assert def_cfg.min_train_slope_per_action == pytest.approx(0.025)
    assert def_cfg.plateau_lcb_margin_per_action == pytest.approx(0.10)

    cfg = V7GraphConfig(
        n_groups=2,
        d_model=32,
        head_dim=16,
        d_cog=16,
        u_per_group=16,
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

    for verdict_mode in ("merge_undiff", "merge"):
        torch.manual_seed(101)
        model = TaijiEventGraphV8(cfg)
        gcfg = V7GrowthConfig(
            window_size=8,
            cooldown_evals=0,
            opt_action_mode=True,
            r2_twin_lifecycle=True,
            capacity_ceiling_gate=False,
            min_lr_frac=0.0,
            pressure_threshold=0.45,
            min_grad_coherence=0.15,
            twin_merge_action_budget=0.10,
        )
        ctrl = V7GrowthController(2, gcfg)
        ctrl.group_stats[0].static_credit_mat = torch.randn(32, 32, dtype=torch.float64)
        ctrl.apply_growth_plan(
            model,
            V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas={0: 1}),
            step=10,
            cur_action=0.0,
        )
        due = ctrl.twin_pairs_due(model, step=100, cur_action=0.15)
        assert len(due) == 1
        probe = ctrl.probe_pair_merged_(model, 0, due[0]["src_id"], due[0]["dst_id"])
        assert probe is not None
        d_b = [0.0, 0.0, 0.0] if verdict_mode == "merge_undiff" else [3e-3, 3e-3, 3e-3]
        out = ctrl.settle_pair(model, probe, d_b, step=100, cur_action=0.15)
        assert out["verdict"] == verdict_mode
        assert ctrl.micro_verification_failed is True

        # Next confirmed plateau window has both high units pressure and high bus coherence:
        # must yield to a macro axis instead of picking `units` again.
        ctrl.group_stats[0].ema_saturation = 0.95
        ctrl.group_stats[0].ema_unit_util = 1.0
        ctrl.group_stats[0].ema_grad_mean = 1.0
        ctrl.group_stats[0].static_coh = 0.70
        ctrl.group_stats[0].static_obs = 5
        ctrl.group_stats[0].observations = 20
        ctrl.bus_static_coh = 0.70
        ctrl.bus_static_obs = 5

        dec: V7GrowthDecision | None = None
        for idx in range(8):
            a_val = 0.20 + idx * 0.04
            ctrl.cum_opt_action = a_val
            dec = ctrl.evaluate_and_plan(
                model,
                val_loss=1.600,
                cur_lr=1e-4,
                peak_lr=3e-4,
                fallback_train_ce=1.600,
                step=120 + idx * 10,
                cur_action=a_val,
            )
        assert dec is not None
        assert dec.should_grow is True
        assert dec.axis in ("expr_layer", "serial_stage", "bus_dim")

        applied = ctrl.apply_growth_plan(model, dec, step=200, cur_action=0.50)
        assert applied["events"]
        assert ctrl.micro_verification_failed is False
