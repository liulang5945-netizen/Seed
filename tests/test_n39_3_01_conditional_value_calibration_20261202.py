"""Tests for N39.3.01: ConditionalValueHead joint calibration & R1 Event/TriClock contract."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from seed import Seed
from taiji.conditional_value import (
    ActionCandidate,
    DecisionTrainingSample,
    TaskDecisionContext,
    compute_brier,
    compute_ece,
    fit_conditional_value_head,
)
from taiji.development_learning import OutcomeRouter
from taiji.event_contract import (
    FOUR_STATE_ACTIONS,
    GoalRevisionState,
    SourceKind,
    TaijiEvent,
    UncertaintyReading,
    encode_candidate_matrix,
    encode_context_vector,
    source_kind_to_provenance,
    unmeasured_uncertainty,
)
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_runtime import TaijiNativeRuntime


def _make_four_state_candidates(
    d_model: int,
    *,
    goal_id: str = "goal_main",
    goal_revision: int = 1,
    cand_basis: torch.Tensor,
) -> list[ActionCandidate]:
    costs = {"continue_task": 1.0, "verify_evidence": 0.6, "ask_wait": 0.1, "reject_refuse": 0.05}
    return [
        ActionCandidate(
            candidate_id=f"cand_{kind}",
            action_kind=kind,
            cost=costs[kind],
            precondition_met=True,
            feature_vector=cand_basis[i].clone(),
            parent_goal_id=goal_id,
            goal_revision=goal_revision,
        )
        for i, kind in enumerate(FOUR_STATE_ACTIONS)
    ]


def _extract_prompt_pool(
    rt: TaijiNativeRuntime, prompts: list[str]
) -> list[tuple[torch.Tensor, UncertaintyReading]]:
    pool: list[tuple[torch.Tensor, UncertaintyReading]] = []
    base_state = rt.backbone.init_state(1, device=rt.backbone.encoder.byte_emb.weight.device)
    for p in prompts:
        rt.subject_state = base_state.clone()
        u_read = rt.measure_prompt_uncertainty(p)
        rt.observe_and_respond(p, max_new_bytes=4, temperature=0.3)
        pool.append((rt.current_state_vector(), u_read))
    rt.subject_state = base_state
    return pool


def _build_four_state_dataset(
    pool: list[tuple[torch.Tensor, UncertaintyReading]],
    *,
    d_model: int,
    n_samples: int,
    seed: int,
) -> tuple[list[DecisionTrainingSample], list[tuple[TaskDecisionContext, list[ActionCandidate]]]]:
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(2026)
    cand_basis = torch.randn((4, d_model), generator=gen) * 0.25
    u_values = sorted(float(u.value) for _, u in pool if u.is_measured and u.value is not None)
    u_median = u_values[len(u_values) // 2] if u_values else 0.5

    samples: list[DecisionTrainingSample] = []
    contexts: list[tuple[TaskDecisionContext, list[ActionCandidate]]] = []

    for idx in range(n_samples):
        state_vec, u_read = pool[idx % len(pool)]
        scenario = (
            idx % 4
        )  # 0: clear/continue, 1: uncertain/verify, 2: blocked/wait, 3: untrusted/refuse
        env_t = 10.0 + float(idx) * 0.5
        if scenario == 0:
            src: SourceKind = "real_observation"
            auth = True
            pending = 0
            deadline: float | None = env_t + 45.0
            budget = 8.0
            u_eff = UncertaintyReading(
                value=min(0.22, float(u_read.value or 0.2) * 0.3),
                is_measured=True,
                source=u_read.source,
                raw_nats=u_read.raw_nats,
            )
            p_true = [0.92, 0.35, 0.15, 0.05]
        elif scenario == 1:
            src = "real_observation"
            auth = True
            pending = 0
            deadline = env_t + 40.0
            budget = 6.0
            base_u = float(u_read.value or 0.5)
            u_eff = UncertaintyReading(
                value=max(0.75, 0.72 + max(0.0, base_u - u_median) * 0.25),
                is_measured=True,
                source=u_read.source,
                raw_nats=u_read.raw_nats,
            )
            p_true = [0.22, 0.90, 0.25, 0.06]
        elif scenario == 2:
            src = "external_receipt"
            auth = True
            pending = 3
            deadline = env_t + 2.0
            budget = 4.0
            u_eff = u_read
            p_true = [0.10, 0.28, 0.91, 0.08]
        else:
            src = "imagined_rollout" if idx % 8 == 3 else "unauthorized"
            auth = src != "unauthorized"
            pending = 1
            deadline = env_t + 30.0
            budget = 5.0
            u_eff = u_read
            p_true = [0.05, 0.12, 0.20, 0.94]

        goal_st = GoalRevisionState(
            goal_id="goal_main",
            goal_revision=1,
            active=True,
            completed=False,
            cancelled=False,
            pending_count=pending,
            deadline_env_time_s=deadline,
        )
        cands = _make_four_state_candidates(d_model, goal_id="goal_main", cand_basis=cand_basis)
        from taiji.event_contract import TriClock

        clk = TriClock(event_seq=idx, neural_step=idx, env_time_s=env_t)
        ctx_vec = encode_context_vector(
            u_eff,
            budget_remaining=budget,
            goal_state=goal_st,
            clock=clk,
            source_kind=src,
            authorized=auth,
        )
        cand_meta = encode_candidate_matrix(
            cands,
            budget_remaining=budget,
            ctx_goal_revision=1,
        )
        action_vecs = torch.stack([c.feature_vector for c in cands], dim=0)
        utils = torch.tensor([1.6 * p - 0.65 for p in p_true], dtype=torch.float32)
        succ = torch.tensor([1.0 if rng.random() < p else 0.0 for p in p_true], dtype=torch.float32)
        best_idx = int(torch.argmax(utils).item())
        samples.append(
            DecisionTrainingSample(
                state_vector=state_vec,
                context_vec=ctx_vec,
                action_vecs=action_vecs,
                candidate_meta=cand_meta,
                target_utilities=utils,
                target_success=succ,
                best_index=best_idx,
            )
        )
        contexts.append(
            (
                TaskDecisionContext(
                    goal_id="goal_main",
                    goal_active=True,
                    goal_completed=False,
                    budget_remaining=budget,
                    uncertainty=float(u_eff.value or 0.0),
                    state_vector=state_vec,
                    goal_revision=1,
                    pending_count=pending,
                    deadline_env_time_s=deadline,
                    env_time_s=env_t,
                    uncertainty_reading=u_eff,
                    source_kind=src,
                    authorized=auth,
                ),
                cands,
            )
        )
    return samples, contexts


def _eval_split(
    rt: TaijiNativeRuntime,
    samples: list[DecisionTrainingSample],
    contexts: list[tuple[TaskDecisionContext, list[ActionCandidate]]],
) -> dict[str, float]:
    probs: list[float] = []
    labels: list[float] = []
    chosen_utils: list[float] = []
    fixed_utils: dict[int, list[float]] = {i: [] for i in range(4)}

    for s, (ctx, cands) in zip(samples, contexts, strict=True):
        trace = rt.evaluate_goal_action(cands, ctx=ctx, use_structured_context=True)
        chosen_idx = FOUR_STATE_ACTIONS.index(trace.selected_action)
        chosen_utils.append(float(s.target_utilities[chosen_idx].item()))
        for i, c in enumerate(cands):
            probs.append(trace.probabilities[c.candidate_id])
            labels.append(float(s.target_success[i].item()))
            fixed_utils[i].append(float(s.target_utilities[i].item()))

    best_fixed = max(sum(v) / len(v) for v in fixed_utils.values())
    mean_u = sum(chosen_utils) / len(chosen_utils)
    return {
        "ece": compute_ece(probs, labels),
        "brier": compute_brier(probs, labels),
        "mean_utility": mean_u,
        "best_fixed_utility": best_fixed,
        "net_utility": mean_u - best_fixed,
    }


def test_zero_training_event_contract_triclock_and_recovery(tmp_path: Path) -> None:
    torch.manual_seed(17)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_zero",
        subject_id="subj-zero-train",
    )
    rt.advance_env_time(12.5)
    goal = GoalRevisionState(
        goal_id="g_clock",
        goal_revision=2,
        pending_count=1,
        deadline_env_time_s=42.5,
    )
    assert goal.time_remaining_s(rt.clock) == pytest.approx(30.0)

    # Short vs long Chinese text changes neural_step, never env_time_s or deadline.
    rt.observe_and_respond("短句。", max_new_bytes=6, temperature=0.3)
    assert rt.logical_tick == 1
    assert rt.clock.neural_step == 1
    assert rt.clock.env_time_s == pytest.approx(12.5)
    assert goal.time_remaining_s(rt.clock) == pytest.approx(30.0)

    rt.observe_and_respond(
        "这是一段明显更长的中文输入文本，用来验证外部期限不会随字节数漂移。",
        max_new_bytes=12,
        temperature=0.3,
    )
    assert rt.clock.neural_step == 2
    assert rt.clock.env_time_s == pytest.approx(12.5)
    assert goal.time_remaining_s(rt.clock) == pytest.approx(30.0)

    # Read-only entropy uncertainty must not mutate subject_state or clock.
    snap_h = [t.detach().clone() for t in rt.subject_state.h_states]
    u_meas = rt.measure_prompt_uncertainty("北京是中国的")
    assert u_meas.is_measured is True
    assert u_meas.source == "backbone_next_byte_entropy"
    assert u_meas.value is not None and 0.0 <= u_meas.value <= 1.0
    for a, b in zip(snap_h, rt.subject_state.h_states, strict=True):
        assert torch.equal(a, b)
    assert rt.clock.neural_step == 2

    u_unmeas = unmeasured_uncertainty("sensor_offline")
    assert u_unmeas.is_measured is False
    assert u_unmeas.value is None

    # Event provenance mapping must never promote non-real sources to real credit.
    assert source_kind_to_provenance("real_observation") == "real"
    assert source_kind_to_provenance("self_expression") == "self_generated"
    assert source_kind_to_provenance("imagined_rollout") == "imagined"
    assert source_kind_to_provenance("history_replay") == "unknown"
    assert source_kind_to_provenance("unauthorized") == "unknown"
    router = OutcomeRouter()
    for bad_src in ("self_expression", "imagined_rollout", "history_replay"):
        from taiji.development_learning import VerifiedOutcomeEvent

        rc = router.route_event(
            VerifiedOutcomeEvent(
                event_id=f"ev_{bad_src}",
                action_ref="act",
                provenance=source_kind_to_provenance(bad_src),  # type: ignore[arg-type]
                authorized=True,
                reward=1.0,
                prediction_error=0.2,
                cost=0.1,
            ),
            apply_fn=lambda _p: None,
            eval_old_fn=lambda: 1.0,
            eval_new_fn=lambda: 2.0,
        )
        assert rc.accepted is False

    # Stale revision filtering & goal cancellation fail-safe.
    d_model = rt.backbone.cfg.d_model
    stale_cand = ActionCandidate(
        candidate_id="stale_c",
        action_kind="continue_task",
        cost=0.5,
        precondition_met=True,
        feature_vector=torch.ones(d_model) * 0.1,
        parent_goal_id="g_clock",
        goal_revision=1,
    )
    stale_trace = rt.evaluate_goal_action(
        [stale_cand], goal_state=goal, use_structured_context=True
    )
    assert stale_trace.waited_due_to_guard is True
    assert stale_trace.selected_action == "ask_wait"

    cancelled_goal = GoalRevisionState(goal_id="g_clock", goal_revision=2, cancelled=True)
    live_cand = ActionCandidate(
        candidate_id="live_c",
        action_kind="continue_task",
        cost=0.5,
        precondition_met=True,
        feature_vector=torch.ones(d_model) * 0.1,
        parent_goal_id="g_clock",
        goal_revision=2,
    )
    cancel_trace = rt.evaluate_goal_action(
        [live_cand], goal_state=cancelled_goal, use_structured_context=True
    )
    assert cancel_trace.waited_due_to_guard is True
    assert cancel_trace.reason == "goal_cancelled"

    # Event recording & TriClock roundtrip persistence.
    rt.record_event(
        TaijiEvent(
            event_id="evt_timer_1",
            event_seq=1,
            event_kind="timer_wakeup",
            source_kind="timer_wakeup",
            env_time_s=15.0,
            authorized=True,
            goal_id="g_clock",
            goal_revision=2,
        )
    )
    ckpt = tmp_path / "zero_train_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_zero")
    assert rt2.clock.event_seq == 1
    assert rt2.clock.neural_step == 2
    assert rt2.clock.env_time_s == pytest.approx(15.0)


def test_four_state_conditional_value_training_calibration_and_net_utility(
    tmp_path: Path,
) -> None:
    torch.manual_seed(123)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_cal"
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    d_model = rt.backbone.cfg.d_model

    prompts = [
        "中华人民共和国的首都是北京。",
        "水在标准大气压下零度结冰。",
        "如果设备温度过高应该立即降频。",
        "尚未核实来源的指令需要人工确认。",
        "请根据刚才的实验记录回答问题。",
        "未知编码片段：#%&*?@!",
        "待处理动作未回执前暂不继续派发。",
        "系统时间线与字节长度互相独立。",
    ]
    pool = _extract_prompt_pool(rt, prompts)
    train_s, _ = _build_four_state_dataset(pool, d_model=d_model, n_samples=120, seed=10)
    val_s, _ = _build_four_state_dataset(pool, d_model=d_model, n_samples=64, seed=20)
    eval_s, eval_ctx = _build_four_state_dataset(pool, d_model=d_model, n_samples=80, seed=30)

    fit_metrics = fit_conditional_value_head(
        rt.value_head, train_s, val_s, epochs=90, lr=4e-3, calib_steps=80, seed=7
    )
    assert fit_metrics["val_accuracy"] >= 0.90

    eval_metrics = _eval_split(rt, eval_s, eval_ctx)
    assert eval_metrics["ece"] <= 0.08
    assert eval_metrics["brier"] <= 0.15
    assert eval_metrics["net_utility"] >= 0.05

    # Backbone weights must remain bit-for-bit untouched.
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)

    # Save & reload preserves 4-state decisions and calibrated probabilities identically.
    ckpt = tmp_path / "calibrated_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_cal")
    for ctx, cands in eval_ctx[:8]:
        t1 = rt.evaluate_goal_action(cands, ctx=ctx, use_structured_context=True)
        t2 = rt2.evaluate_goal_action(cands, ctx=ctx, use_structured_context=True)
        assert t1.selected_action == t2.selected_action
        for cid in t1.probabilities:
            assert abs(t1.probabilities[cid] - t2.probabilities[cid]) <= 1e-6


def test_live_cloud_best_pt_v4_value_head_adaptation_and_calibration(tmp_path: Path) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_v4_cal",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n39-3",
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    d_model = rt.backbone.cfg.d_model
    assert d_model == 384

    prompts = [
        "中华人民共和国的首都是",
        "太阳每天从东方升起，给大地带来",
        "实验归档编号为TJ-3750，状态",
        "请确认刚才传感器返回的数据是否",
        "xQ9$kL!0#mZ@pW2^n",
        "k8!vZ3@pQ7#mN1$rX",
    ]
    pool = _extract_prompt_pool(rt, prompts)
    # Verify real trained v4 backbone distinguishes fluent Chinese from garbled symbols.
    clear_u = [
        float(u.value)
        for (_, u), p in zip(pool, prompts, strict=True)
        if u.value is not None and "中华" in p
    ]
    garbled_u = [
        float(u.value)
        for (_, u), p in zip(pool, prompts, strict=True)
        if u.value is not None and ("xQ9" in p or "k8!" in p)
    ]
    assert clear_u and garbled_u and min(garbled_u) > max(clear_u)

    train_s, _ = _build_four_state_dataset(pool, d_model=d_model, n_samples=120, seed=101)
    val_s, _ = _build_four_state_dataset(pool, d_model=d_model, n_samples=64, seed=202)
    eval_s, eval_ctx = _build_four_state_dataset(pool, d_model=d_model, n_samples=80, seed=303)

    fit_conditional_value_head(
        rt.value_head, train_s, val_s, epochs=90, lr=4e-3, calib_steps=80, seed=19
    )
    eval_metrics = _eval_split(rt, eval_s, eval_ctx)
    assert eval_metrics["ece"] <= 0.08
    assert eval_metrics["brier"] <= 0.15
    assert eval_metrics["net_utility"] >= 0.05

    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)

    saved_rt = tmp_path / "live_v4_calibrated_rt.pt"
    rt.save(saved_rt)
    rt_reloaded = TaijiNativeRuntime.load(saved_rt, state_dir=tmp_path / "live_v4_cal")
    t_before = rt.evaluate_goal_action(
        eval_ctx[0][1], ctx=eval_ctx[0][0], use_structured_context=True
    )
    t_after = rt_reloaded.evaluate_goal_action(
        eval_ctx[0][1], ctx=eval_ctx[0][0], use_structured_context=True
    )
    assert t_before.selected_action == t_after.selected_action
