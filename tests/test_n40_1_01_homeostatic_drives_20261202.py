"""Tests for N40.1.01: HomeostaticDriveState, Persistent Goals/Wakeups & Continuous Identity."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from seed import Seed
from taiji.conditional_value import ActionCandidate, ConditionalValueHead
from taiji.event_contract import GoalRevisionState
from taiji.multimodal_adapter import physics_sensor_obs
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_homeostasis import HomeostaticDriveState, WakeupCondition
from taiji.native_runtime import TaijiNativeRuntime


def _zero_value_head(head: ConditionalValueHead) -> None:
    out_layer = cast(torch.nn.Linear, head.mlp[2])
    with torch.no_grad():
        out_layer.weight.zero_()
        out_layer.bias.zero_()


def _five_action_candidates(d_model: int, *, goal_id: str = "goal_homeo") -> list[ActionCandidate]:
    actions = ("continue_task", "verify_evidence", "ask_wait", "replay_rest", "explore_novel")
    return [
        ActionCandidate(
            candidate_id=f"c_{kind}",
            action_kind=kind,
            cost=0.2,
            precondition_met=True,
            feature_vector=torch.zeros(d_model, dtype=torch.float32),
            parent_goal_id=goal_id,
        )
        for kind in actions
    ]


def test_homeostatic_drives_smooth_evolution_and_exact_persistence(tmp_path: Path) -> None:
    torch.manual_seed(4011)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_homeo",
        subject_id="subj-n40-1",
    )
    goal = GoalRevisionState(
        goal_id="goal_env",
        goal_revision=2,
        pending_count=0,
        deadline_env_time_s=100.0,
    )
    rt.upsert_goal(goal)
    rt.register_wakeup(WakeupCondition("wk_timer", kind="env_timer", due_env_time_s=15.0))
    rt.register_wakeup(
        WakeupCondition(
            "wk_fatigue", kind="drive_threshold", drive_name="fatigue_level", threshold=0.9
        )
    )

    prev_fatigue = rt.drives.fatigue_level
    prev_energy = rt.drives.energy_budget_ratio
    assert prev_fatigue == pytest.approx(0.0)
    assert prev_energy == pytest.approx(1.0)

    for step in range(4):
        rt.observe_and_respond(f"第{step}轮交互记录：", max_new_bytes=6, temperature=0.3)
        assert rt.drives.fatigue_level > prev_fatigue
        assert rt.drives.energy_budget_ratio < prev_energy
        prev_fatigue = rt.drives.fatigue_level
        prev_energy = rt.drives.energy_budget_ratio
        rt.observe_multimodal(
            physics_sensor_obs(f"mm_{step}", temperature_c=35.0 + step, env_time_s=float(step + 1))
        )
        assert rt.drives.fatigue_level > prev_fatigue
        assert rt.drives.energy_budget_ratio < prev_energy
        prev_fatigue = rt.drives.fatigue_level
        prev_energy = rt.drives.energy_budget_ratio

    assert 0.0 < rt.drives.fast_memory_saturation <= 1.0
    assert 0.0 < rt.drives.prediction_error_tension <= 1.0
    assert rt.drives.last_neural_step == rt.clock.neural_step
    assert [w.wakeup_id for w in rt.check_triggered_wakeups()] == []

    pre_rest_neural = rt.clock.neural_step
    wait_res = rt.rest_or_wait(dt_env_s=20.0, is_sleep=False)
    assert rt.clock.neural_step == pre_rest_neural
    assert rt.clock.env_time_s == pytest.approx(24.0)
    assert "wk_timer" in wait_res["triggered_wakeups"]
    assert rt.drives.fatigue_level < prev_fatigue
    assert rt.drives.energy_budget_ratio > prev_energy

    mid_fatigue = rt.drives.fatigue_level
    mid_energy = rt.drives.energy_budget_ratio
    rt.rest_or_wait(dt_env_s=30.0, is_sleep=True)
    assert rt.clock.neural_step == pre_rest_neural
    assert rt.clock.env_time_s == pytest.approx(54.0)
    assert rt.drives.fatigue_level < mid_fatigue
    assert rt.drives.energy_budget_ratio > mid_energy

    ckpt = tmp_path / "homeo_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_homeo")
    assert rt2.subject_id == "subj-n40-1"
    assert rt2.clock.to_dict() == rt.clock.to_dict()
    assert rt2.drives.to_dict() == rt.drives.to_dict()
    assert rt2.goals["goal_env"] == rt.goals["goal_env"]
    assert rt2.wakeups["wk_timer"] == rt.wakeups["wk_timer"]
    assert rt2.wakeups["wk_fatigue"] == rt.wakeups["wk_fatigue"]


def test_drive_perturbation_predictably_shifts_behavior_tendencies_and_action_choice(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4012)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_perturb"
    )
    _zero_value_head(rt.value_head)
    cands = _five_action_candidates(rt.backbone.cfg.d_model)
    goal = GoalRevisionState(goal_id="goal_homeo", goal_revision=1)

    # 1. Healthy rested state prefers continue_task.
    rt.drives = HomeostaticDriveState(
        prediction_error_tension=0.05,
        fast_memory_saturation=0.10,
        unresolved_outcome_tension=0.0,
        fatigue_level=0.05,
        energy_budget_ratio=0.95,
    )
    tr_healthy = rt.evaluate_goal_action(cands, goal_state=goal, apply_homeostatic_drives=True)
    assert tr_healthy.selected_action == "continue_task"

    # 2. High prediction-error tension shifts decisively to verify_evidence.
    rt.drives.perturb(prediction_error_tension=0.90)
    ten_pe = rt.drives.compute_activity_tendencies(has_active_goal=True)
    tr_pe = rt.evaluate_goal_action(cands, goal_state=goal, apply_homeostatic_drives=True)
    assert tr_pe.selected_action == "verify_evidence"
    assert ten_pe["verify_evidence"] > ten_pe["continue_task"]

    # 3. High fatigue + high F_mem saturation + depleted energy shifts to replay_rest.
    rt.drives = HomeostaticDriveState(
        prediction_error_tension=0.10,
        fast_memory_saturation=0.92,
        unresolved_outcome_tension=0.05,
        fatigue_level=0.95,
        energy_budget_ratio=0.15,
    )
    ten_rest = rt.drives.compute_activity_tendencies(has_active_goal=True)
    tr_rest = rt.evaluate_goal_action(cands, goal_state=goal, apply_homeostatic_drives=True)
    assert tr_rest.selected_action == "replay_rest"
    assert ten_rest["replay_rest"] > ten_rest["continue_task"]

    # 4. High unresolved-outcome tension with moderate energy/fatigue shifts to ask_wait.
    rt.drives = HomeostaticDriveState(
        prediction_error_tension=0.10,
        fast_memory_saturation=0.10,
        unresolved_outcome_tension=0.95,
        fatigue_level=0.15,
        energy_budget_ratio=0.70,
    )
    ten_wait = rt.drives.compute_activity_tendencies(
        has_active_goal=True, has_unresolved_action=True
    )
    tr_wait = rt.evaluate_goal_action(cands, goal_state=goal, apply_homeostatic_drives=True)
    assert tr_wait.selected_action == "ask_wait"
    assert ten_wait["ask_wait"] > ten_wait["continue_task"]


def test_unresolved_action_tension_and_wakeup_tracking(tmp_path: Path) -> None:
    torch.manual_seed(4013)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_unres"
    )
    rt.register_wakeup(
        WakeupCondition(
            "wk_act_timeout",
            kind="pending_action_receipt",
            action_id="act_timeout",
            due_env_time_s=10.0,
        )
    )

    def _fail_exec() -> dict[str, object]:
        raise TimeoutError("simulated external timeout")

    res = rt.propose_and_execute_action(
        "act_timeout",
        idempotency_key="idem_timeout",
        intent_digest="dig_timeout",
        executor_fn=_fail_exec,
    )
    assert res["state"] == "unknown"
    assert rt.unresolved_action_ids() == ["act_timeout"]
    assert rt.drives.unresolved_outcome_tension > 0.0
    assert rt.check_triggered_wakeups() == []

    # Timeout deadline expires while waiting in env time.
    wait_out = rt.rest_or_wait(dt_env_s=12.0)
    assert "wk_act_timeout" in wait_out["triggered_wakeups"]

    # Once observed & settled, action drops out of unresolved_action_ids and wakeup fires on resolution.
    rt.action_ledger.observe(
        "act_timeout", receipt_id="rc_late", outcome_payload={"authorized": True, "ok": True}
    )
    rt.action_ledger.settle("act_timeout")
    assert rt.unresolved_action_ids() == []

    rt.register_wakeup(
        WakeupCondition(
            "wk_act_resolved_now",
            kind="pending_action_receipt",
            action_id="act_timeout",
            due_env_time_s=999.0,
        )
    )
    assert any(w.wakeup_id == "wk_act_resolved_now" for w in rt.check_triggered_wakeups())


def test_live_cloud_best_pt_homeostatic_drives_and_persistence(tmp_path: Path) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_n40_1",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n40-1",
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    goal = GoalRevisionState(goal_id="live_goal", goal_revision=1, deadline_env_time_s=60.0)
    rt.upsert_goal(goal)
    rt.register_wakeup(WakeupCondition("live_timer", kind="env_timer", due_env_time_s=10.0))

    rt.observe_and_respond("实时状态追踪：检查内稳态驱力。", max_new_bytes=6, temperature=0.3)
    rt.observe_multimodal(
        physics_sensor_obs("live_phys", temperature_c=72.0, pain_signal=0.4, env_time_s=3.0)
    )
    assert 0.0 < rt.drives.fast_memory_saturation <= 1.0
    assert rt.drives.fatigue_level > 0.0
    assert rt.drives.energy_budget_ratio < 1.0

    rt.rest_or_wait(dt_env_s=8.0, is_sleep=False)
    assert rt.clock.env_time_s == pytest.approx(11.0)
    assert any(w.wakeup_id == "live_timer" for w in rt.check_triggered_wakeups())

    # Causal perturbation shifts action preference when drive modulation is enabled.
    _zero_value_head(rt.value_head)
    cands = _five_action_candidates(rt.backbone.cfg.d_model, goal_id="live_goal")
    rt.drives.perturb(fatigue_level=0.95, fast_memory_saturation=0.90, energy_budget_ratio=-0.70)
    tr_sleep = rt.evaluate_goal_action(cands, goal_state=goal, apply_homeostatic_drives=True)
    assert tr_sleep.selected_action == "replay_rest"

    saved = tmp_path / "live_homeo.pt"
    rt.save(saved)
    rt2 = TaijiNativeRuntime.load(saved, state_dir=tmp_path / "live_n40_1")
    assert rt2.drives.to_dict() == rt.drives.to_dict()
    assert rt2.goals["live_goal"] == rt.goals["live_goal"]
    assert rt2.wakeups["live_timer"] == rt.wakeups["live_timer"]

    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)
