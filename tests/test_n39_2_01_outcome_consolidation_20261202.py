"""Tests for N39.2.01: OutcomeRouter real multi-plane consolidation, isolation & rollback."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from seed import Seed
from taiji.development_learning import (
    SCHEMA as LEARNING_SCHEMA,
)
from taiji.development_learning import (
    LearningPermissionPolicy,
    LearningReceipt,
    VerifiedOutcomeEvent,
)
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    NativeBackboneConfig,
    NativeSubjectState,
)
from taiji.native_runtime import (
    TaijiNativeRuntime,
    _is_medium_psi_param,
    _score_prompt_target_neg_nll,
)


def _recovery_runtime(state_dir: Path, **kwargs) -> TaijiNativeRuntime:
    return TaijiNativeRuntime.from_preset(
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
        ),
        state_dir=state_dir,
        **kwargs,
    )


def test_learning_policy_survives_checkpoint_without_reopening_permissions(tmp_path: Path) -> None:
    policy = LearningPermissionPolicy(
        allow_fast_f=False,
        allow_medium_psi=False,
        max_retention_drop=0.0,
        min_gain=0.1,
    )
    rt = _recovery_runtime(tmp_path / "policy", learning_policy=policy)
    path = tmp_path / "policy.pt"
    rt.save(path)
    restored = TaijiNativeRuntime.load(path, state_dir=rt.state_dir)
    assert asdict(restored.outcome_router.policy) == asdict(policy)


@pytest.mark.parametrize("crash_before_learning", [True, False])
def test_settled_action_replays_uncommitted_learning_without_reexecution(
    tmp_path: Path,
    crash_before_learning: bool,
) -> None:
    rt = _recovery_runtime(tmp_path / "learning")
    rt.commit_timeline()
    initial = rt.backbone.groups[0].psi_u.detach().clone()
    calls = {"executor": 0, "learn": 0}

    def execute():
        calls["executor"] += 1
        return {"receipt_id": "r1", "authorized": True}

    def learner(runtime):
        def learn(event, **kwargs):
            assert kwargs["feedback_prompt"] == "question"
            assert kwargs["feedback_target"] == "answer"
            assert event.reward == 0.8
            calls["learn"] += 1
            with torch.no_grad():
                runtime.backbone.groups[0].psi_u.add_(0.3)
            runtime.outcome_router.settled_event_ids.add(event.event_id)
            return LearningReceipt(
                schema=LEARNING_SCHEMA,
                receipt_id="lr1",
                event_id=event.event_id,
                accepted=True,
                reject_reason="",
                updated_planes=("medium_psi",),
                retention_drop=0.0,
                gain=0.3,
                cost=0.0,
            )

        return learn

    if crash_before_learning:
        with (
            patch.object(rt, "consolidate_verified_outcome", side_effect=RuntimeError("crash")),
            pytest.raises(RuntimeError, match="crash"),
        ):
            rt.propose_and_execute_action(
                "a",
                idempotency_key="i",
                intent_digest="d",
                executor_fn=execute,
                feedback_prompt="question",
                feedback_target="answer",
                reward=0.8,
            )
    else:
        with patch.object(rt, "consolidate_verified_outcome", side_effect=learner(rt)):
            rt.propose_and_execute_action(
                "a",
                idempotency_key="i",
                intent_digest="d",
                executor_fn=execute,
                feedback_prompt="question",
                feedback_target="answer",
                reward=0.8,
            )

    restored, _ = TaijiNativeRuntime.recover_from_dir(rt.state_dir)
    torch.testing.assert_close(restored.backbone.groups[0].psi_u, initial)
    with patch.object(restored, "consolidate_verified_outcome", side_effect=learner(restored)):
        result = restored.propose_and_execute_action(
            "a",
            idempotency_key="i",
            intent_digest="d",
            executor_fn=execute,
        )
    assert result["learning_receipt"] is not None and result["learning_receipt"].accepted
    assert calls["executor"] == 1
    torch.testing.assert_close(restored.backbone.groups[0].psi_u, initial + 0.3)
    restored.commit_timeline()
    twice, _ = TaijiNativeRuntime.recover_from_dir(rt.state_dir)
    with patch.object(
        twice, "consolidate_verified_outcome", side_effect=AssertionError("duplicate learning")
    ):
        duplicate = twice.propose_and_execute_action(
            "a",
            idempotency_key="i",
            intent_digest="d",
            executor_fn=execute,
        )
    assert duplicate["idempotent_replay"]
    assert calls["executor"] == 1


def test_callback_failure_rolls_back_before_retry(tmp_path: Path) -> None:
    rt = _recovery_runtime(tmp_path / "callback")
    calls = {"external": 0, "learning": 0}
    initial = rt.subject_state.h_states[0].clone()

    def execute():
        calls["external"] += 1
        return {"receipt_id": "callback_receipt", "authorized": True}

    def apply(_planes):
        calls["learning"] += 1
        rt.subject_state.h_states[0].add_(1)
        if calls["learning"] == 1:
            raise RuntimeError("partial_update")

    kwargs = dict(
        idempotency_key="callback",
        intent_digest="digest",
        executor_fn=execute,
        apply_learning_fn=apply,
        eval_new_fn=lambda: float(rt.subject_state.h_states[0].mean()),
    )
    first = rt.propose_and_execute_action("callback", **kwargs)
    assert first["learning_receipt"].reject_reason == "update_exception:RuntimeError"
    torch.testing.assert_close(rt.subject_state.h_states[0], initial)
    second = rt.propose_and_execute_action("callback", **kwargs)
    assert second["learning_receipt"].accepted
    assert calls == {"external": 1, "learning": 2}
    torch.testing.assert_close(rt.subject_state.h_states[0], initial + 1)


def test_rejected_learning_remains_terminal_after_recovery(tmp_path: Path) -> None:
    rt = _recovery_runtime(tmp_path / "rejected")
    rt.commit_timeline()
    rt.propose_and_execute_action(
        "rejected",
        idempotency_key="rejected",
        intent_digest="digest",
        executor_fn=lambda: {"receipt_id": "rejected_receipt", "authorized": False},
        feedback_prompt="Q",
        feedback_target="A",
    )
    recovered, _ = TaijiNativeRuntime.recover_from_dir(rt.state_dir)
    with patch.object(
        recovered, "consolidate_verified_outcome", side_effect=AssertionError("retry_rejected")
    ):
        result = recovered.propose_and_execute_action(
            "rejected",
            idempotency_key="rejected",
            intent_digest="digest",
            executor_fn=lambda: pytest.fail("duplicate execution"),
        )
    assert result["idempotent_replay"]
    assert result["learning_receipt"] is None


def _snapshot_all_params(rt: TaijiNativeRuntime) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in rt.backbone.named_parameters()}


def _assert_state_equal(a: NativeSubjectState, b: NativeSubjectState) -> None:
    for ta, tb in zip(a.h_states, b.h_states, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.unit_z, b.unit_z, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.unit_a, b.unit_a, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.fast_memories, b.fast_memories, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.residual_h, b.residual_h, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.residual_z, b.residual_z, strict=True):
        assert torch.equal(ta, tb)
    for ta, tb in zip(a.residual_a, b.residual_a, strict=True):
        assert torch.equal(ta, tb)
    if a.wb_cache is not None and b.wb_cache is not None:
        assert torch.equal(a.wb_cache.k_raw, b.wb_cache.k_raw)
        assert torch.equal(a.wb_cache.v, b.wb_cache.v)
        assert torch.equal(a.wb_cache.alive, b.wb_cache.alive)


def test_real_verified_consolidation_gain_plane_isolation_and_persistence(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261202)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_state",
        learning_policy=LearningPermissionPolicy(),
        subject_id="subj-n39-2-pos",
    )
    pre_params = _snapshot_all_params(rt)
    slow_names = [name for name in pre_params if not _is_medium_psi_param(name)]
    medium_names = [name for name in pre_params if _is_medium_psi_param(name)]
    assert slow_names and medium_names

    prompt = "项目代号查询："
    target = "编号TJ902，状态正常。"
    retention_pairs = [
        ("今天天气晴朗，", "适合出门散步。"),
        ("自然语言处理中，", "语义理解很关键。"),
    ]
    pre_score = _score_prompt_target_neg_nll(rt.backbone, prompt, target, state=rt.subject_state)

    res = rt.propose_and_execute_action(
        "act_real_1",
        idempotency_key="idem-real-1",
        intent_digest="digest-real-1",
        executor_fn=lambda: {"receipt_id": "rc_real_1", "ok": True, "authorized": True},
        reward=1.0,
        prediction_error=0.8,
        cost=0.1,
        feedback_prompt=prompt,
        feedback_target=target,
        retention_pairs=retention_pairs,
        adapt_lr=3e-3,
        adapt_steps=20,
    )
    receipt = res["learning_receipt"]
    assert receipt is not None
    assert receipt.accepted is True
    assert receipt.gain >= 0.10
    assert receipt.retention_drop <= 0.02
    assert "medium_psi" in receipt.updated_planes
    assert "fast_f" in receipt.updated_planes
    assert "episodic" in receipt.updated_planes
    assert "slow_theta" not in receipt.updated_planes

    post_score = _score_prompt_target_neg_nll(rt.backbone, prompt, target, state=rt.subject_state)
    assert (post_score - pre_score) >= 0.10

    post_params = _snapshot_all_params(rt)
    for name in slow_names:
        assert torch.equal(pre_params[name], post_params[name]), f"slow param {name} mutated!"
    assert any(not torch.equal(pre_params[name], post_params[name]) for name in medium_names)

    assert len(rt.episodic_buffer) == 1
    ep = rt.episodic_buffer[0]
    assert ep["event_id"] == "ext:act_real_1:rc_real_1"
    assert ep["provenance"] == "real"
    assert ep["prompt"] == prompt
    assert ep["target"] == target

    ckpt = tmp_path / "rt_persist.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_state")
    assert rt2.episodic_buffer == rt.episodic_buffer
    assert rt2.outcome_router.settled_event_ids == rt.outcome_router.settled_event_ids
    reloaded_score = _score_prompt_target_neg_nll(
        rt2.backbone, prompt, target, state=rt2.subject_state
    )
    assert abs(reloaded_score - post_score) <= 1e-5


def test_failable_retention_breach_triggers_atomic_rollback(tmp_path: Path) -> None:
    torch.manual_seed(77)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_rb",
        learning_policy=LearningPermissionPolicy(max_retention_drop=0.02),
    )
    pre_params = _snapshot_all_params(rt)
    pre_state = rt.subject_state.clone()
    assert rt.episodic_buffer == []

    # Simulate an old-skill evaluation that drops from 1.0 to 0.90 after apply (drop=0.10 > 0.02).
    calls = {"n": 0}

    def adversarial_eval_old() -> float:
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 0.90

    res = rt.propose_and_execute_action(
        "act_breach",
        idempotency_key="idem-breach",
        intent_digest="digest-breach",
        executor_fn=lambda: {"receipt_id": "rc_breach", "authorized": True},
        reward=1.0,
        prediction_error=0.5,
        cost=0.1,
        feedback_prompt="触发保持惩罚：",
        feedback_target="这一步更新必须完整回滚。",
        eval_old_fn=adversarial_eval_old,
        adapt_lr=5e-4,
        adapt_steps=6,
    )
    receipt = res["learning_receipt"]
    assert receipt is not None
    assert receipt.accepted is False
    assert receipt.reject_reason.startswith("retention_breach")

    post_params = _snapshot_all_params(rt)
    for name in pre_params:
        assert torch.equal(pre_params[name], post_params[name]), f"{name} was not rolled back!"
    _assert_state_equal(pre_state, rt.subject_state)
    assert rt.episodic_buffer == []
    assert len(rt.action_ledger.rollback_notes) >= 1
    assert rt.action_ledger.rollback_notes[-1]["reason"].startswith("retention_breach")


def test_governance_blocks_non_real_unauthorized_and_duplicate_events(tmp_path: Path) -> None:
    torch.manual_seed(99)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_gov",
    )
    pre_params = _snapshot_all_params(rt)
    pre_state = rt.subject_state.clone()

    for idx, bad_prov in enumerate(("imagined", "self_generated", "unknown")):
        ev = VerifiedOutcomeEvent(
            event_id=f"bad_prov_{idx}",
            action_ref=f"a_{idx}",
            provenance=bad_prov,  # type: ignore[arg-type]
            authorized=True,
            reward=1.0,
            prediction_error=0.5,
            cost=0.1,
        )
        rc = rt.consolidate_verified_outcome(
            ev,
            feedback_prompt="来源过滤测试：",
            feedback_target="非真实来源禁止入权重。",
        )
        assert rc.accepted is False
        assert rc.reject_reason == f"forbidden_provenance:{bad_prov}"

    unauth_ev = VerifiedOutcomeEvent(
        event_id="unauth_0",
        action_ref="a_unauth",
        provenance="real",
        authorized=False,
        reward=1.0,
        prediction_error=0.5,
        cost=0.1,
    )
    unauth_rc = rt.consolidate_verified_outcome(
        unauth_ev,
        feedback_prompt="未授权测试：",
        feedback_target="未授权事件禁止入权重。",
    )
    assert unauth_rc.accepted is False
    assert unauth_rc.reject_reason == "unauthorized_feedback"

    post_blocked_params = _snapshot_all_params(rt)
    for name in pre_params:
        assert torch.equal(pre_params[name], post_blocked_params[name])
    _assert_state_equal(pre_state, rt.subject_state)
    assert rt.episodic_buffer == []
    assert rt.action_ledger.rollback_notes == []

    # Valid event accepted once, then duplicate event_id is blocked without double write.
    ok_ev = VerifiedOutcomeEvent(
        event_id="dup_ev_1",
        action_ref="a_ok",
        provenance="real",
        authorized=True,
        reward=1.0,
        prediction_error=0.5,
        cost=0.1,
    )
    ok_rc = rt.consolidate_verified_outcome(
        ok_ev,
        feedback_prompt="去重测试：",
        feedback_target="首次真实写入应成功。",
        adapt_lr=5e-4,
        adapt_steps=8,
    )
    assert ok_rc.accepted is True
    after_ok_params = _snapshot_all_params(rt)
    after_ok_state = rt.subject_state.clone()
    assert len(rt.episodic_buffer) == 1

    dup_rc = rt.consolidate_verified_outcome(
        ok_ev,
        feedback_prompt="去重测试：",
        feedback_target="首次真实写入应成功。",
        adapt_lr=5e-4,
        adapt_steps=8,
    )
    assert dup_rc.accepted is False
    assert dup_rc.reject_reason == "duplicate_event"
    after_dup_params = _snapshot_all_params(rt)
    for name in after_ok_params:
        assert torch.equal(after_ok_params[name], after_dup_params[name])
    _assert_state_equal(after_ok_state, rt.subject_state)
    assert len(rt.episodic_buffer) == 1


def test_permuted_feedback_negative_control(tmp_path: Path) -> None:
    prompt = "实验代号确认："
    true_target = "Alpha-991-OK"
    permuted_target = "zzzz-xxxx-0000"

    torch.manual_seed(314)
    rt_true = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_true"
    )
    torch.manual_seed(314)
    rt_perm = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_perm"
    )

    pre_true = _score_prompt_target_neg_nll(rt_true.backbone, prompt, true_target)
    pre_perm = _score_prompt_target_neg_nll(rt_perm.backbone, prompt, true_target)
    assert abs(pre_true - pre_perm) <= 1e-6

    rc_true = rt_true.consolidate_verified_outcome(
        VerifiedOutcomeEvent(
            event_id="ev_true",
            action_ref="act_true",
            provenance="real",
            authorized=True,
            reward=1.0,
            prediction_error=0.5,
            cost=0.1,
        ),
        feedback_prompt=prompt,
        feedback_target=true_target,
        adapt_lr=3e-3,
        adapt_steps=20,
    )
    rt_perm.consolidate_verified_outcome(
        VerifiedOutcomeEvent(
            event_id="ev_perm",
            action_ref="act_perm",
            provenance="real",
            authorized=True,
            reward=1.0,
            prediction_error=0.5,
            cost=0.1,
        ),
        feedback_prompt=prompt,
        feedback_target=permuted_target,
        adapt_lr=3e-3,
        adapt_steps=20,
    )
    post_true = _score_prompt_target_neg_nll(
        rt_true.backbone, prompt, true_target, state=rt_true.subject_state
    )
    post_perm = _score_prompt_target_neg_nll(
        rt_perm.backbone, prompt, true_target, state=rt_perm.subject_state
    )
    assert rc_true.accepted is True
    assert (post_true - pre_true) - (post_perm - pre_perm) >= 0.10


def test_live_cloud_best_pt_verified_consolidation_and_rollback(tmp_path: Path) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_v4",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n39-2",
    )
    pre_params = _snapshot_all_params(rt)
    slow_names = [name for name in pre_params if not _is_medium_psi_param(name)]

    retention_pairs = [
        ("中华人民共和国的首都", "是北京。"),
        ("太阳每天从东方升起，", "给大地带来光明。"),
    ]
    res = rt.propose_and_execute_action(
        "live_consolidate_1",
        idempotency_key="idem-live-1",
        intent_digest="digest-live-1",
        executor_fn=lambda: {"receipt_id": "rc_live_1", "authorized": True},
        reward=1.0,
        prediction_error=0.6,
        cost=0.2,
        feedback_prompt="态极实验记录编号查询：",
        feedback_target="当前归档编号为TJ-3750，状态稳定。",
        retention_pairs=retention_pairs,
        adapt_lr=3e-4,
        adapt_steps=6,
    )
    receipt = res["learning_receipt"]
    assert receipt is not None
    assert receipt.accepted is True
    assert receipt.gain >= 0.10
    assert receipt.retention_drop <= 0.02
    assert len(rt.episodic_buffer) == 1

    post_params = _snapshot_all_params(rt)
    for name in slow_names:
        assert torch.equal(pre_params[name], post_params[name])

    # Verify rollback on live best.pt runtime when a retention threshold is violated.
    snap_params = _snapshot_all_params(rt)
    snap_state = rt.subject_state.clone()
    calls = {"n": 0}

    def live_breach_old() -> float:
        calls["n"] += 1
        return -1.0 if calls["n"] == 1 else -1.05

    rb_rc = rt.consolidate_verified_outcome(
        VerifiedOutcomeEvent(
            event_id="live_breach_ev",
            action_ref="live_breach_act",
            provenance="real",
            authorized=True,
            reward=1.0,
            prediction_error=0.5,
            cost=0.1,
        ),
        feedback_prompt="越界回滚验证：",
        feedback_target="不应保留这次更新。",
        eval_old_fn=live_breach_old,
        adapt_lr=3e-4,
        adapt_steps=4,
    )
    assert rb_rc.accepted is False
    assert rb_rc.reject_reason.startswith("retention_breach")
    for name in snap_params:
        assert torch.equal(snap_params[name], dict(rt.backbone.named_parameters())[name])
    _assert_state_equal(snap_state, rt.subject_state)
    assert len(rt.episodic_buffer) == 1
