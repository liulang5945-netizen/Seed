"""Tests for N40.2.01: Autonomous Life Heartbeat, Yieldable Streaming & Single-Writer Event Loop."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from seed import Seed
from taiji.event_contract import GoalRevisionState, TaijiEvent
from taiji.multimodal_adapter import physics_sensor_obs
from taiji.native_cognitive_backbone import NATIVE_PRESETS, NativeBackboneConfig
from taiji.native_homeostasis import HomeostaticDriveState
from taiji.native_runtime import TaijiNativeRuntime


def _boundary_runtime() -> TaijiNativeRuntime:
    rt = TaijiNativeRuntime.from_preset(
        NativeBackboneConfig(
            d_model=32,
            byte_emb_dim=8,
            n_stages=2,
            n_groups=2,
            group_units=8,
            rec_rank=4,
            unit_gate_rank=4,
            working_attn_heads=4,
            working_attn_window=8,
            fast_key_dim=4,
            fast_val_dim=4,
            psi_rank=4,
            max_seq_bytes=32,
        )
    )
    with torch.no_grad():
        rt.backbone.byte_out.weight.zero_()
        rt.backbone.byte_out.bias.fill_(-80)
        rt.backbone.byte_out.bias[65] = 0
    return rt


@pytest.mark.parametrize(
    ("source", "authorized", "revision"),
    [
        ("history_replay", False, 1),
        ("imagined_rollout", True, 3),
        ("real_observation", False, 3),
        ("real_observation", True, 1),
    ],
)
def test_replayed_or_older_goal_update_cannot_revive_cancelled_task(
    source: str,
    authorized: bool,
    revision: int,
) -> None:
    rt = _boundary_runtime()
    rt.upsert_goal(GoalRevisionState("g", goal_revision=2, active=False, cancelled=True))
    rt.enqueue_event(
        TaijiEvent(
            "old",
            1,
            "goal_update",
            source,
            0.5,
            authorized=authorized,
            goal_id="g",
            goal_revision=revision,
        ),  # type: ignore[arg-type]
        goal_update=GoalRevisionState("g", goal_revision=revision),
    )
    calls: list[str] = []
    result = rt.advance_life_tick(1, goal_step_fn=lambda g: calls.append(g.goal_id))
    assert rt.goals["g"].cancelled
    assert rt.goals["g"].goal_revision == 2
    assert calls == []
    assert result["rejected_events"][0]["event_id"] == "old"


def test_late_event_isolated_without_losing_later_valid_event() -> None:
    rt = _boundary_runtime()
    rt.advance_env_time(10)
    rt.enqueue_event(TaijiEvent("late", 1, "observation", "real_observation", 9, authorized=True))
    rt.enqueue_event(
        TaijiEvent(
            "good",
            2,
            "goal_update",
            "real_observation",
            11,
            authorized=True,
            goal_id="g",
            goal_revision=1,
        ),
        goal_update=GoalRevisionState("g"),
    )
    result = rt.advance_life_tick(1)
    assert rt.goals["g"].active
    assert result["events_processed"] == 1
    assert result["rejected_events"][0]["event_id"] == "late"
    assert rt.clock.event_seq == 2
    assert rt.clock.env_time_s == 11


def test_failed_event_handler_preserves_unprocessed_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = _boundary_runtime()
    for seq in (1, 2):
        rt.enqueue_event(
            TaijiEvent(str(seq), seq, "observation", "real_observation", seq, authorized=True)
        )
    original = rt.record_event

    def fail_first(event: TaijiEvent) -> TaijiEvent:
        raise RuntimeError("handler_failed")

    monkeypatch.setattr(rt, "record_event", fail_first)
    with pytest.raises(RuntimeError, match="handler_failed"):
        rt.advance_life_tick(2)
    assert len(rt._event_queue) == 2
    assert rt.clock.event_seq == 0
    monkeypatch.setattr(rt, "record_event", original)
    assert rt.advance_life_tick(2)["events_processed"] == 2


def test_receipt_retries_do_not_stale_their_own_event_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _boundary_runtime()
    rt.action_ledger.propose(
        "a", idempotency_key="i", intent_digest="d", goal_revision=1, belief_revision=1
    )
    rt.action_ledger.prepare("a")
    rt.action_ledger.dispatch("a")
    rt.enqueue_event(
        TaijiEvent("receipt", 1, "action_receipt", "external_receipt", 1, authorized=True),
        receipt_data={"action_id": "a", "receipt_id": "r", "outcome_payload": {"ok": True}},
    )
    observe = rt.action_ledger.observe
    monkeypatch.setattr(
        rt.action_ledger,
        "observe",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("receipt_failed")),
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="receipt_failed"):
            rt.advance_life_tick(1)
        assert rt.clock.event_seq == 0
        assert len(rt._event_queue) == 1
    monkeypatch.setattr(rt.action_ledger, "observe", observe)
    result = rt.advance_life_tick(1)
    assert result["actions_settled"] == ["a"]
    assert rt.clock.event_seq == 1


def test_invalid_clock_update_leaves_event_sequence_unchanged() -> None:
    rt = _boundary_runtime()
    rt.advance_env_time(10)
    with pytest.raises(ValueError, match="Non-monotonic"):
        rt.record_event(TaijiEvent("late", 1, "observation", "real_observation", 9))
    assert rt.clock.event_seq == 0
    assert rt.clock.env_time_s == 10


def test_observation_preempts_stream_without_overwriting_new_state() -> None:
    rt = _boundary_runtime()
    expected = copy.deepcopy(rt)
    for runtime in (rt, expected):
        runtime.start_streaming_response("abcdef", max_new_bytes=64, seed=11)
        runtime.advance_life_tick(1, max_stream_chunk_bytes=8)
    session = rt._active_stream
    obs = physics_sensor_obs("sensor", temperature_c=45, force_n=4, env_time_s=1.5)
    expected.cancel_active_stream(reason="new_observation")
    expected.observe_multimodal(obs)
    rt.enqueue_event(
        TaijiEvent("obs", 1, "observation", "real_observation", 1.5, authorized=True),
        multimodal_obs=obs,
    )
    result = rt.advance_life_tick(1, max_stream_chunk_bytes=8)
    assert session is not None and session.cancelled
    assert result["stream_cancelled"]
    assert result["stream_chunk_text"] == ""
    assert rt._active_stream is None
    for actual, wanted in zip(
        rt.subject_state.h_states, expected.subject_state.h_states, strict=True
    ):
        torch.testing.assert_close(actual, wanted)
    for actual, wanted in zip(
        rt.subject_state.fast_memories, expected.subject_state.fast_memories, strict=True
    ):
        torch.testing.assert_close(actual, wanted)


def test_memory_reverification_blocks_automatic_work_and_new_external_actions() -> None:
    rt = _boundary_runtime()
    rt.upsert_goal(GoalRevisionState("g"))
    rt.wake_sleep.requires_reverification = True
    dispatched: list[str] = []
    result = rt.advance_life_tick(1, goal_step_fn=lambda g: dispatched.append(g.goal_id))
    assert result["activity"] == "await_memory_reverification"
    assert dispatched == []
    action = rt.propose_and_execute_action(
        "a",
        idempotency_key="i",
        intent_digest="d",
        executor_fn=lambda: dispatched.append("external") or {},
    )
    assert action["blocked_pending_reverification"]
    assert dispatched == []


def test_expired_goal_cancels_active_stream_before_another_chunk() -> None:
    rt = _boundary_runtime()
    rt.upsert_goal(GoalRevisionState("deadline", deadline_env_time_s=0.5))
    session = rt.start_streaming_response("abcdef", goal_id="deadline", max_new_bytes=64, seed=11)
    result = rt.advance_life_tick(1, max_stream_chunk_bytes=8)
    assert result["stream_chunk_text"] == ""
    assert result["stream_cancelled"]
    assert session.cancelled


def test_idle_vs_active_goal_no_prompt_and_strict_provenance(tmp_path: Path) -> None:
    torch.manual_seed(4021)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_idle",
        subject_id="subj-n40-2-idle",
    )
    snap_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    snap_f = [f.detach().clone() for f in rt.subject_state.fast_memories]

    # Arm A: Idle (zero goals, zero pending actions, zero user prompts) -> safe wait, zero forgery.
    for _ in range(6):
        res = rt.advance_life_tick(dt_env_s=2.0)
        assert res["mode"] == "wait"
        assert res["activity"] == "idle_wait"
        assert res["real_writes"] == 0
    assert rt.clock.neural_step == 0
    assert rt.clock.env_time_s == pytest.approx(12.0)
    assert rt.episodic_buffer == []
    assert rt.self_expression_log == []
    assert rt.outcome_router.settled_event_ids == set()
    for a, b in zip(snap_f, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(a, b)
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(snap_params[name], p)

    # Arm B: Active goal + pending external action -> receipt drained and goal completed without prompt.
    rt.upsert_goal(
        GoalRevisionState(
            goal_id="g_auto",
            goal_revision=1,
            active=True,
            pending_count=1,
            deadline_env_time_s=100.0,
        )
    )
    rec = rt.action_ledger.propose(
        "act_auto",
        idempotency_key="idem_auto",
        intent_digest="dig_auto",
        goal_revision=1,
        belief_revision=1,
    )
    rt.action_ledger.prepare(rec.action_id)
    rt.action_ledger.dispatch(rec.action_id)
    rt.enqueue_event(
        TaijiEvent(
            event_id="ev_rc_auto",
            event_seq=1,
            event_kind="action_receipt",
            source_kind="external_receipt",
            env_time_s=15.0,
            authorized=True,
            goal_id="g_auto",
            goal_revision=1,
            action_ref="act_auto",
        ),
        receipt_data={
            "action_id": "act_auto",
            "receipt_id": "rc_auto_1",
            "goal_id": "g_auto",
            "outcome_payload": {"authorized": True, "ok": True, "goal_completed": True},
        },
    )

    t1 = rt.advance_life_tick(dt_env_s=2.0)  # env_time_s = 14.0 (< 15.0)
    assert t1["mode"] == "wait"
    assert t1["activity"] == "await_unresolved_action"
    assert rt.unresolved_action_ids() == ["act_auto"]

    t2 = rt.advance_life_tick(dt_env_s=2.0)  # env_time_s = 16.0 (>= 15.0)
    assert t2["mode"] == "observe"
    assert t2["actions_settled"] == ["act_auto"]
    assert rt.unresolved_action_ids() == []
    assert rt.active_goals() == []

    # Arm C: reflect / consolidate / sleep autonomous selection must never forge real writes.
    rt.episodic_buffer.append(
        {
            "event_id": "ep_real_1",
            "action_ref": "a1",
            "logical_tick": 1,
            "provenance": "real",
            "prompt": "今天",
            "target": "晴朗",
            "reward": 1.0,
            "prediction_error": 0.1,
            "cost": 0.1,
            "updated_planes": ["episodic"],
        }
    )
    rt.upsert_goal(GoalRevisionState(goal_id="g_ref", goal_revision=1, active=True))
    rt.drives = HomeostaticDriveState(
        prediction_error_tension=0.80,
        fast_memory_saturation=0.20,
        fatigue_level=0.10,
        energy_budget_ratio=0.80,
    )
    r_ref = rt.advance_life_tick(dt_env_s=1.0)
    assert r_ref["mode"] == "reflect"
    assert r_ref["source_kind"] == "imagined_rollout"
    assert r_ref["real_writes"] == 0

    rt.drives = HomeostaticDriveState(
        prediction_error_tension=0.10,
        fast_memory_saturation=0.75,
        fatigue_level=0.20,
        energy_budget_ratio=0.80,
    )
    r_con = rt.advance_life_tick(dt_env_s=1.0)
    assert r_con["mode"] == "consolidate"
    assert r_con["source_kind"] == "history_replay"
    assert r_con["replay_audit_mean"] is not None
    assert r_con["real_writes"] == 0

    rt.drives = HomeostaticDriveState(fatigue_level=0.90, energy_budget_ratio=0.15)
    r_slp = rt.advance_life_tick(dt_env_s=1.0)
    assert r_slp["mode"] == "sleep"
    assert r_slp["real_writes"] == 0

    assert len(rt.episodic_buffer) == 1
    assert rt.outcome_router.settled_event_ids == set()


def test_streaming_chunk_yield_goal_cancel_and_late_receipt(tmp_path: Path) -> None:
    torch.manual_seed(4022)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_stream",
        subject_id="subj-n40-2-stream",
    )
    # 1. Verify full uninterrupted chunked streaming emits clean UTF-8 without re-prefill or dupes.
    sess_full = rt.start_streaming_response(
        "请说明实验进度：",
        goal_id="g_full",
        goal_revision=1,
        max_new_bytes=20,
        temperature=0.4,
        seed=7,
    )
    chunks_full: list[str] = []
    for _ in range(6):
        out = rt.advance_life_tick(dt_env_s=0.5, max_stream_chunk_bytes=6)
        if out["stream_chunk_text"]:
            chunks_full.append(str(out["stream_chunk_text"]))
        if rt._active_stream is None:
            break
    assert sess_full.prefill_calls == 1
    assert len(chunks_full) >= 2
    joined = "".join(chunks_full)
    assert "\ufffd" not in joined
    assert len(joined.encode("utf-8")) == sess_full.emitted_cursor
    assert all(rec["source_kind"] == "self_expression" for rec in rt.self_expression_log)

    # 2. Mid-answer cancellation + late & duplicate receipt for stale revision 1.
    rt.upsert_goal(
        GoalRevisionState(
            goal_id="g_long",
            goal_revision=1,
            active=True,
            pending_count=1,
            deadline_env_time_s=100.0,
        )
    )
    rec = rt.action_ledger.propose(
        "act_rev1",
        idempotency_key="idem_rev1",
        intent_digest="dig_rev1",
        goal_revision=1,
        belief_revision=1,
    )
    rt.action_ledger.prepare(rec.action_id)
    rt.action_ledger.dispatch(rec.action_id)

    sess = rt.start_streaming_response(
        "请详细分析系统状态：", goal_id="g_long", goal_revision=1, max_new_bytes=32, seed=42
    )
    t1 = rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=8)
    t2 = rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=8)
    assert sess.prefill_calls == 1
    assert t1["stream_chunk_text"] != ""
    assert t2["stream_chunk_text"] != ""
    assert rt._active_stream is not None

    # Cancel g_long (revision 1 -> 2) and deliver late + duplicate receipt for act_rev1.
    rt.enqueue_event(
        TaijiEvent(
            event_id="ev_cancel_g",
            event_seq=rt.clock.event_seq + 1,
            event_kind="goal_update",
            source_kind="real_observation",
            env_time_s=rt.clock.env_time_s + 0.2,
            authorized=True,
            goal_id="g_long",
            goal_revision=2,
        ),
        goal_update=GoalRevisionState(
            goal_id="g_long",
            goal_revision=2,
            active=False,
            cancelled=True,
            pending_count=1,
        ),
    )
    rt.enqueue_event(
        TaijiEvent(
            event_id="ev_late_rc",
            event_seq=rt.clock.event_seq + 2,
            event_kind="action_receipt",
            source_kind="external_receipt",
            env_time_s=rt.clock.env_time_s + 0.4,
            authorized=True,
            goal_id="g_long",
            goal_revision=1,
            action_ref="act_rev1",
        ),
        receipt_data={
            "action_id": "act_rev1",
            "receipt_id": "rc_rev1_late",
            "goal_id": "g_long",
            "outcome_payload": {"authorized": True, "ok": True},
        },
    )
    rt.enqueue_event(
        TaijiEvent(
            event_id="ev_dup_rc",
            event_seq=rt.clock.event_seq + 3,
            event_kind="action_receipt",
            source_kind="external_receipt",
            env_time_s=rt.clock.env_time_s + 0.5,
            authorized=True,
            goal_id="g_long",
            goal_revision=1,
            action_ref="act_rev1",
        ),
        receipt_data={
            "action_id": "act_rev1",
            "receipt_id": "rc_rev1_late",
            "goal_id": "g_long",
            "outcome_payload": {"authorized": True, "ok": True},
        },
    )

    dispatched_after_cancel: list[str] = []

    def _record_dispatch(g: GoalRevisionState) -> dict[str, object] | None:
        dispatched_after_cancel.append(g.goal_id)
        return None

    t3 = rt.advance_life_tick(
        dt_env_s=1.0,
        max_stream_chunk_bytes=8,
        goal_step_fn=_record_dispatch,
    )
    assert t3["stream_cancelled"] is True
    assert t3["stream_chunk_text"] == ""
    assert rt._active_stream is None
    assert rt.action_ledger.records["act_rev1"].state == "settled"
    assert rt.action_ledger.records["act_rev1"].receipt_id == "rc_rev1_late"
    assert t3["actions_settled"] == ["act_rev1"]
    assert t3["late_superseded_receipts"] == ["act_rev1"]
    assert t3["duplicate_receipts"] == ["act_rev1"]
    assert dispatched_after_cancel == []


def test_life_loop_persistence_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(4023)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_life_save",
        subject_id="subj-n40-2-save",
    )
    rt.start_streaming_response("状态总结：", max_new_bytes=12, seed=9)
    rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=6)
    rt.advance_life_tick(dt_env_s=2.0)

    ckpt = tmp_path / "life_loop_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_life_save")
    assert rt2.life_history == rt.life_history
    assert rt2.self_expression_log == rt.self_expression_log
    assert rt2.clock.to_dict() == rt.clock.to_dict()


def test_live_cloud_best_pt_autonomous_heartbeat_and_chunked_streaming(
    tmp_path: Path,
) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_n40_2",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n40-2",
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}

    idle_res = rt.advance_life_tick(dt_env_s=2.0)
    assert idle_res["mode"] == "wait"
    assert idle_res["real_writes"] == 0
    assert rt.episodic_buffer == []

    rt.upsert_goal(GoalRevisionState(goal_id="live_zh", goal_revision=1, active=True))
    sess = rt.start_streaming_response(
        "中华人民共和国的首都是",
        goal_id="live_zh",
        goal_revision=1,
        max_new_bytes=18,
        temperature=0.35,
        seed=11,
    )
    c1 = rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=6)
    c2 = rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=6)
    assert sess.prefill_calls == 1
    assert "\ufffd" not in (c1["stream_chunk_text"] + c2["stream_chunk_text"])
    assert len(rt.self_expression_log) >= 1

    # Cancel live stream via goal update on next tick.
    rt.enqueue_event(
        TaijiEvent(
            event_id="ev_live_cancel",
            event_seq=rt.clock.event_seq + 1,
            event_kind="goal_update",
            source_kind="real_observation",
            env_time_s=rt.clock.env_time_s + 0.5,
            authorized=True,
            goal_id="live_zh",
            goal_revision=2,
        ),
        goal_update=GoalRevisionState(goal_id="live_zh", goal_revision=2, cancelled=True),
    )
    c3 = rt.advance_life_tick(dt_env_s=1.0, max_stream_chunk_bytes=6)
    assert c3["stream_cancelled"] is True
    assert rt._active_stream is None

    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)
