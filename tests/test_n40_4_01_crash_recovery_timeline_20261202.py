"""Tests for N40.4.01: Autobiographical Continuity, Consistent Commit & 4-Boundary Recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from seed import Seed
from taiji.development_learning import VerifiedOutcomeEvent
from taiji.event_contract import GoalRevisionState, TaijiEvent
from taiji.multimodal_adapter import physics_sensor_obs
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_homeostasis import WakeupCondition
from taiji.native_runtime import TaijiNativeRuntime
from taiji.subject_timeline import COMMIT_CKPT_NAME


def test_four_boundary_crash_recovery_rpo_zero_and_zero_duplicate_execution(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4041)
    state_dir = tmp_path / "subj_tl"
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=state_dir,
        subject_id="subj-n40-4-cont",
    )
    rt.upsert_goal(GoalRevisionState(goal_id="g_cont", goal_revision=2, deadline_env_time_s=90.0))
    rt.register_wakeup(WakeupCondition("wk_cont", kind="env_timer", due_env_time_s=20.0))
    rt.observe_and_respond("自传体连续性记录：", max_new_bytes=6, temperature=0.3)
    rt.wake_record_experience(
        prompt="日志条目：",
        target="阶段起点已确认。",
        source_id="src_timeline",
        fact_key="tl_start",
    )

    m1 = rt.commit_timeline()
    assert m1.commit_id == 1

    # Boundary 1: Prepared (pre-dispatch crash).
    rt.action_ledger.propose(
        "act_b1",
        idempotency_key="idem_b1",
        intent_digest="dig_b1",
        goal_revision=2,
        belief_revision=1,
    )
    rt.action_ledger.prepare("act_b1")
    m2 = rt.commit_timeline()
    assert m2.commit_id == 2

    rt_b1, rep_b1 = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert rep_b1["rpo_zero_verified"] is True
    assert "act_b1" in rep_b1["in_flight_recovery"]["prepared_ready_or_cancel"]
    assert rt_b1.clock.to_dict() == rt.clock.to_dict()
    assert rt_b1.drives.unresolved_outcome_tension == pytest.approx(0.25)
    assert rt_b1.drives.fatigue_level == pytest.approx(rt.drives.fatigue_level)
    assert rt_b1.drives.energy_budget_ratio == pytest.approx(rt.drives.energy_budget_ratio)
    assert rt_b1.drives.fast_memory_saturation == pytest.approx(rt.drives.fast_memory_saturation)

    # Boundary 2: Dispatched (pre-receipt crash without new checkpoint commit).
    rt_b1.action_ledger.propose(
        "act_b2",
        idempotency_key="idem_b2",
        intent_digest="dig_b2",
        goal_revision=2,
        belief_revision=1,
    )
    rt_b1.action_ledger.prepare("act_b2")
    rt_b1.action_ledger.dispatch("act_b2")

    rt_b2, rep_b2 = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert "act_b2" in rep_b2["in_flight_recovery"]["dispatched_moved_to_unknown"]
    assert rt_b2.action_ledger.records["act_b2"].state == "unknown"

    exec_calls = {"n": 0}

    def _counted_exec() -> dict[str, Any]:
        exec_calls["n"] += 1
        return {"receipt_id": "rc_should_not_run", "authorized": True, "ok": True}

    blocked = rt_b2.propose_and_execute_action(
        "act_b2_retry",
        idempotency_key="idem_b2",
        intent_digest="dig_b2",
        executor_fn=_counted_exec,
    )
    assert exec_calls["n"] == 0
    assert blocked["blocked_reexecution"] is True
    assert blocked["state"] == "unknown"

    # Boundary 3: Observed (pre-settle crash).
    rt_b2.action_ledger.propose(
        "act_b3",
        idempotency_key="idem_b3",
        intent_digest="dig_b3",
        goal_revision=2,
        belief_revision=1,
    )
    rt_b2.action_ledger.prepare("act_b3")
    rt_b2.action_ledger.dispatch("act_b3")
    rt_b2.action_ledger.observe(
        "act_b3",
        receipt_id="rc_b3_real",
        outcome_payload={"authorized": True, "ok": True},
    )

    rt_b3, rep_b3 = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert "act_b3" in rep_b3["in_flight_recovery"]["observed_ready_to_settle"]

    settled_b3 = rt_b3.propose_and_execute_action(
        "act_b3",
        idempotency_key="idem_b3",
        intent_digest="dig_b3",
        executor_fn=_counted_exec,
        reward=0.2,
        feedback_prompt="边界三恢复核验：",
        feedback_target="回执rc_b3_real已确认完成。",
        adapt_lr=3e-3,
        adapt_steps=16,
    )
    assert exec_calls["n"] == 0
    assert settled_b3["state"] == "settled"
    assert settled_b3["idempotent_replay"] is False
    assert settled_b3["learning_receipt"].accepted is True

    replay_b3 = rt_b3.propose_and_execute_action(
        "act_b3_dup",
        idempotency_key="idem_b3",
        intent_digest="dig_b3",
        executor_fn=_counted_exec,
        reward=0.2,
    )
    assert exec_calls["n"] == 0
    assert replay_b3["idempotent_replay"] is True
    assert replay_b3["learning_receipt"] is None

    # Boundary 4: Crash right before os.replace during commit (staging .tmp left behind).
    m3 = rt_b3.commit_timeline()
    assert m3.commit_id == 3
    rt_b3.observe_and_respond("未提交前崩溃测试：", max_new_bytes=4, temperature=0.3)
    with pytest.raises(RuntimeError, match="simulated_crash_before_commit_replace"):
        rt_b3.commit_timeline(fail_before_replace=True)
    assert any(state_dir.glob(".*.*.tmp"))

    rt_b4, rep_b4 = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert rep_b4["commit_id"] == 3
    assert any(COMMIT_CKPT_NAME in name for name in rep_b4["cleaned_tmp_files"])
    assert not list(state_dir.glob(".*.*.tmp"))
    assert rt_b4.action_ledger.records["act_b1"].state == "prepared"
    assert rt_b4.action_ledger.records["act_b2"].state == "unknown"
    assert rt_b4.action_ledger.records["act_b3"].state == "settled"

    # Post-recovery event receives unique monotonic event_seq and commits cleanly as commit 4.
    rt_b4.enqueue_event(
        TaijiEvent(
            event_id="ev_post_recover",
            event_seq=rt_b4.clock.event_seq + 1,
            event_kind="observation",
            source_kind="real_observation",
            env_time_s=rt_b4.clock.env_time_s + 1.0,
            authorized=True,
        ),
        multimodal_obs=physics_sensor_obs(
            "mm_post", temperature_c=31.0, env_time_s=rt_b4.clock.env_time_s + 1.0
        ),
    )
    tick_res = rt_b4.advance_life_tick(dt_env_s=1.0)
    assert tick_res["events_processed"] == 1
    m4 = rt_b4.commit_timeline()
    assert m4.commit_id == 4


def test_learning_exception_and_rejection_no_half_commit_plus_post_recovery_event(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4042)
    state_dir = tmp_path / "rt_exc"
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=state_dir,
        subject_id="subj-n40-4-exc",
    )
    snap_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    snap_state = rt.subject_state.clone()
    assert rt.episodic_buffer == []

    calls = {"n": 0}

    def _boom_eval_new() -> float:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("boom_mid_eval")
        return -1.0

    rc = rt.consolidate_verified_outcome(
        VerifiedOutcomeEvent(
            event_id="ev_boom",
            action_ref="act_boom",
            provenance="real",
            authorized=True,
            reward=1.0,
            prediction_error=0.5,
            cost=0.1,
        ),
        feedback_prompt="异常回滚测试：",
        feedback_target="中途崩溃不得留下半提交状态。",
        eval_new_fn=_boom_eval_new,
        adapt_lr=2e-3,
        adapt_steps=4,
    )
    assert rc.accepted is False
    assert rc.reject_reason == "update_exception:RuntimeError"
    assert rt.episodic_buffer == []
    assert rt.outcome_router.settled_event_ids == set()
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(snap_params[name], p)
    for a, b in zip(snap_state.h_states, rt.subject_state.h_states, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(snap_state.fast_memories, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(a, b)
    assert rt.action_ledger.rollback_notes[-1]["reason"] == "update_exception:RuntimeError"

    rt.commit_timeline()
    rt2, _ = TaijiNativeRuntime.recover_from_dir(state_dir)
    rt2.enqueue_event(
        TaijiEvent(
            event_id="ev_after_exc",
            event_seq=rt2.clock.event_seq + 1,
            event_kind="timer_wakeup",
            source_kind="timer_wakeup",
            env_time_s=rt2.clock.env_time_s + 2.0,
            authorized=True,
        )
    )
    t_out = rt2.advance_life_tick(dt_env_s=2.0)
    assert t_out["events_processed"] == 1
    assert rt2.clock.event_seq >= 1


def test_rng_and_optimizer_state_consistent_commit_and_tamper_detection(tmp_path: Path) -> None:
    torch.manual_seed(4043)
    state_dir = tmp_path / "rt_opt"
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=state_dir,
        subject_id="subj-n40-4-opt",
    )
    opt = torch.optim.AdamW(rt.backbone.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (1, 16))
    y = torch.randint(0, 256, (1, 16))
    _, loss, _ = rt.backbone(x, labels=y)
    assert loss is not None
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    manifest = rt.commit_timeline(optimizer=opt, save_rng=True)
    assert manifest.has_rng_state is True
    assert manifest.has_optimizer_state is True
    expected_rand = torch.rand(4)
    orig_opt_state = opt.state_dict()

    # Mutate RNG & recreate fresh optimizer before recovering.
    _ = torch.rand(17)
    rt_fresh_tmp = TaijiNativeRuntime.from_preset(NATIVE_PRESETS["native_byte_tiny"])
    fresh_opt = torch.optim.AdamW(rt_fresh_tmp.backbone.parameters(), lr=1e-3)
    rt_rec, _ = TaijiNativeRuntime.recover_from_dir(
        state_dir, restore_rng=True, optimizer=fresh_opt
    )
    assert rt_rec.subject_id == "subj-n40-4-opt"
    recovered_rand = torch.rand(4)
    assert torch.equal(expected_rand, recovered_rand)

    rec_opt_state = fresh_opt.state_dict()
    assert len(rec_opt_state["state"]) == len(orig_opt_state["state"])
    first_pid = next(iter(orig_opt_state["state"]))
    assert torch.equal(
        orig_opt_state["state"][first_pid]["exp_avg"],
        rec_opt_state["state"][first_pid]["exp_avg"],
    )
    assert torch.equal(
        orig_opt_state["state"][first_pid]["exp_avg_sq"],
        rec_opt_state["state"][first_pid]["exp_avg_sq"],
    )

    # Tamper detection on commit checkpoint must fail closed.
    ckpt_file = state_dir / COMMIT_CKPT_NAME
    raw_bytes = bytearray(ckpt_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    ckpt_file.write_bytes(bytes(raw_bytes))
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        TaijiNativeRuntime.recover_from_dir(state_dir)


def test_live_cloud_best_pt_full_timeline_commit_and_4_boundary_recovery(tmp_path: Path) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    state_dir = tmp_path / "live_n40_4"
    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=state_dir,
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n40-4",
    )
    rt.observe_and_respond("长运行测试起点：记录状态。", max_new_bytes=4, temperature=0.3)
    rt.observe_multimodal(physics_sensor_obs("live_mm", temperature_c=36.5, env_time_s=1.0))
    rt.wake_record_experience(
        prompt="实时档案：",
        target="编号LIVE-404已登记。",
        source_id="src_live_tl",
        fact_key="live_404",
    )
    m1 = rt.commit_timeline()
    assert m1.commit_id == 1

    # Dispatch an action and simulate pre-commit crash (boundary 2 + boundary 4 combined).
    rt.action_ledger.propose(
        "live_act_disp",
        idempotency_key="idem_live_disp",
        intent_digest="dig_live_disp",
        goal_revision=1,
        belief_revision=1,
    )
    rt.action_ledger.prepare("live_act_disp")
    rt.action_ledger.dispatch("live_act_disp")
    with pytest.raises(RuntimeError, match="simulated_crash_before_commit_replace"):
        rt.commit_timeline(fail_before_replace=True)

    rt2, rep = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert rep["rpo_zero_verified"] is True
    assert rep["commit_id"] == 1
    assert "live_act_disp" in rep["in_flight_recovery"]["dispatched_moved_to_unknown"]
    assert rt2.subject_id == "subj-live-n40-4"
    assert rt2.clock.to_dict() == rt.clock.to_dict()
    assert rt2.drives.unresolved_outcome_tension == pytest.approx(0.25)
    assert rt2.drives.fatigue_level == pytest.approx(rt.drives.fatigue_level)
    assert rt2.drives.energy_budget_ratio == pytest.approx(rt.drives.energy_budget_ratio)
    assert rt2.drives.fast_memory_saturation == pytest.approx(rt.drives.fast_memory_saturation)
    assert any("LIVE-404" in t for t in rt2.active_experience_texts())

    exec_calls = {"n": 0}

    def _live_exec() -> dict[str, Any]:
        exec_calls["n"] += 1
        return {}

    res_block = rt2.propose_and_execute_action(
        "live_act_retry",
        idempotency_key="idem_live_disp",
        intent_digest="dig_live_disp",
        executor_fn=_live_exec,
    )
    assert exec_calls["n"] == 0
    assert res_block["blocked_reexecution"] is True
