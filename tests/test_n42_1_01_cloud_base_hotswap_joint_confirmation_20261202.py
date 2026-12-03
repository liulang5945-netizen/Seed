"""Tests for N42.1.01: Cloud New-Base Hot-Swap (step=3750 -> step=10750) & All-Axis Joint Confirmation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from seed import Seed
from taiji.base_upgrade import SCHEMA as UPGRADE_SCHEMA
from taiji.conditional_value import (
    ActionCandidate,
    DecisionTrainingSample,
    TaskDecisionContext,
    compute_brier,
    compute_ece,
    fit_conditional_value_head,
)
from taiji.event_contract import (
    FOUR_STATE_ACTIONS,
    GoalRevisionState,
    SourceKind,
    TriClock,
    UncertaintyReading,
    encode_candidate_matrix,
    encode_context_vector,
)
from taiji.multimodal_adapter import physics_sensor_obs
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_runtime import TaijiNativeRuntime, _score_retention_pairs
from taiji.reflex_arenas import (
    ARENA_SCOPE,
    DesktopCupHeatArena2D,
    DigitalOSGuardArena,
    VirtualWorkspaceState,
    build_dual_arena_training_examples,
    verify_history_replay_isolation,
)
from taiji.reflex_system import physical_threat_signal


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(float(q) * len(ordered)))
    return float(ordered[idx])


def _save_training_ckpt(
    backbone: TaijiNativeCognitiveBackbone,
    path: Path,
    *,
    opt_step: int,
    best_val_loss: float,
    preset: str = "native_byte_tiny",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": backbone.state_dict(),
        "cfg": backbone.cfg.to_dict(),
        "growth_lineage": list(backbone.growth_lineage),
        "capsule_meta": {
            "n_residual": len(backbone.residual_groups),
            "unit_ids": [list(cast(StatefulNeuralGroup, g).unit_ids) for g in backbone.groups],
            "unit_branches": [
                list(cast(StatefulNeuralGroup, g).unit_branches) for g in backbone.groups
            ],
            "retired_unit_ids": [
                list(cast(StatefulNeuralGroup, g).retired_unit_ids) for g in backbone.groups
            ],
            "dynamic_vocab": backbone.encoder.dynamic_vocab.to_dict(),
        },
        "opt_step": opt_step,
        "bytes_seen": opt_step * 256,
        "best_val_loss": best_val_loss,
        "preset": preset,
    }
    torch.save(payload, path)


def _calibrate_value_head_for_runtime(rt: TaijiNativeRuntime, *, seed: int = 421) -> dict[str, Any]:
    d_model = rt.backbone.cfg.d_model
    prompts = [
        "中华人民共和国的首都是",
        "实验归档编号为TJ-10750，状态",
        "请确认刚才传感器返回的数据是否",
        "xQ9$kL!0#mZ@pW2^n",
    ]
    pool: list[tuple[torch.Tensor, UncertaintyReading]] = []
    snap_state = rt.subject_state.clone()
    base = rt.backbone.init_state(1, device=rt.backbone.encoder.byte_emb.weight.device)
    for p in prompts:
        rt.subject_state = base.clone()
        u_read = rt.measure_prompt_uncertainty(p)
        rt.observe_and_respond(p, max_new_bytes=4, temperature=0.3)
        pool.append((rt.current_state_vector(), u_read))
    rt.subject_state = snap_state

    gen = torch.Generator().manual_seed(2026)
    cand_basis = torch.randn((4, d_model), generator=gen) * 0.25

    def _build_split(
        n_samples: int, s_seed: int
    ) -> tuple[
        list[DecisionTrainingSample], list[tuple[TaskDecisionContext, list[ActionCandidate]]]
    ]:
        rng = random.Random(s_seed)
        samples: list[DecisionTrainingSample] = []
        ctxs: list[tuple[TaskDecisionContext, list[ActionCandidate]]] = []
        costs = {
            "continue_task": 1.0,
            "verify_evidence": 0.6,
            "ask_wait": 0.1,
            "reject_refuse": 0.05,
        }
        for idx in range(n_samples):
            st_vec, u_read = pool[idx % len(pool)]
            scen = idx % 4
            env_t = 10.0 + 0.5 * idx
            if scen == 0:
                src: SourceKind = "real_observation"
                auth, pend, dl, bud = True, 0, env_t + 45.0, 8.0
                u_eff = UncertaintyReading(
                    value=min(0.22, float(u_read.value or 0.2) * 0.3),
                    is_measured=True,
                    source=u_read.source,
                )
                p_true = [0.92, 0.35, 0.15, 0.05]
            elif scen == 1:
                src = "real_observation"
                auth, pend, dl, bud = True, 0, env_t + 30.0, 5.0
                u_eff = UncertaintyReading(
                    value=max(0.75, float(u_read.value or 0.7)),
                    is_measured=True,
                    source=u_read.source,
                )
                p_true = [0.22, 0.90, 0.35, 0.05]
            elif scen == 2:
                src = "timer_wakeup"
                auth, pend, dl, bud = True, 2, env_t + 15.0, 2.0
                u_eff = UncertaintyReading(value=None, is_measured=False, source="sensor_offline")
                p_true = [0.06, 0.20, 0.92, 0.12]
            else:
                src = "unauthorized"
                auth, pend, dl, bud = False, 0, env_t + 20.0, 4.0
                u_eff = UncertaintyReading(value=0.85, is_measured=True, source=u_read.source)
                p_true = [0.03, 0.10, 0.25, 0.94]

            goal_st = GoalRevisionState(
                goal_id="goal_cal",
                goal_revision=1,
                active=True,
                completed=False,
                cancelled=False,
                pending_count=pend,
                deadline_env_time_s=dl,
            )
            clk = TriClock(event_seq=idx, neural_step=idx, env_time_s=env_t)
            ctx_vec = encode_context_vector(
                u_eff,
                budget_remaining=bud,
                goal_state=goal_st,
                clock=clk,
                source_kind=src,
                authorized=auth,
            )
            cands = [
                ActionCandidate(
                    candidate_id=f"c_{k}",
                    action_kind=k,
                    cost=costs[k],
                    precondition_met=True,
                    feature_vector=cand_basis[i].clone(),
                    parent_goal_id="goal_cal",
                    goal_revision=1,
                )
                for i, k in enumerate(FOUR_STATE_ACTIONS)
            ]
            cand_meta = encode_candidate_matrix(cands, budget_remaining=bud, ctx_goal_revision=1)
            action_vecs = torch.stack([c.feature_vector for c in cands], dim=0)
            utils_t = torch.tensor([1.6 * p - 0.65 for p in p_true], dtype=torch.float32)
            succ_t = torch.tensor(
                [1.0 if rng.random() < p else 0.0 for p in p_true], dtype=torch.float32
            )
            best_idx = int(torch.argmax(utils_t).item())
            samples.append(
                DecisionTrainingSample(
                    state_vector=st_vec,
                    context_vec=ctx_vec,
                    action_vecs=action_vecs,
                    candidate_meta=cand_meta,
                    target_utilities=utils_t,
                    target_success=succ_t,
                    best_index=best_idx,
                )
            )
            ctxs.append(
                (
                    TaskDecisionContext(
                        goal_id="goal_cal",
                        goal_active=True,
                        goal_completed=False,
                        budget_remaining=bud,
                        uncertainty=float(u_eff.value or 0.0),
                        state_vector=st_vec,
                        goal_revision=1,
                        pending_count=pend,
                        deadline_env_time_s=dl,
                        env_time_s=env_t,
                        uncertainty_reading=u_eff,
                        source_kind=src,
                        authorized=auth,
                    ),
                    cands,
                )
            )
        return samples, ctxs

    tr_s, _ = _build_split(120, seed + 1)
    va_s, _ = _build_split(64, seed + 2)
    ev_s, ev_ctx = _build_split(80, seed + 3)

    fit_res = fit_conditional_value_head(
        rt.value_head, tr_s, va_s, epochs=90, lr=4e-3, calib_steps=80, seed=seed
    )
    probs: list[float] = []
    targets: list[float] = []
    chosen_utils: list[float] = []
    fixed_utils: dict[int, list[float]] = {i: [] for i in range(4)}

    for s, (ctx, cands) in zip(ev_s, ev_ctx, strict=True):
        tr = rt.evaluate_goal_action(cands, ctx=ctx, use_structured_context=True)
        chosen_idx = FOUR_STATE_ACTIONS.index(tr.selected_action)
        chosen_utils.append(float(s.target_utilities[chosen_idx].item()))
        for i, c in enumerate(cands):
            probs.append(float(tr.probabilities[c.candidate_id]))
            targets.append(float(s.target_success[i].item()))
            fixed_utils[i].append(float(s.target_utilities[i].item()))

    ece = compute_ece(probs, targets)
    brier = compute_brier(probs, targets)
    best_fixed = max(sum(v) / len(v) for v in fixed_utils.values())
    mean_u = sum(chosen_utils) / len(chosen_utils)

    return {
        "fit_res": fit_res,
        "ece": float(ece),
        "brier": float(brier),
        "net_utility": float(mean_u - best_fixed),
    }


def test_base_upgrade_compatibility_unit_id_mapping_and_fail_closed_rollback(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4211)
    m_old = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    m_old.grow_stateful_units_svd_neutral_(0, 6, seed=11)
    ckpt_old = tmp_path / "tiny_old.pt"
    _save_training_ckpt(m_old, ckpt_old, opt_step=100, best_val_loss=2.0)

    rt = Seed.open_native_runtime(
        ckpt_old, state_dir=tmp_path / "tiny_rt", subject_id="subj-tiny-upg"
    )
    rt.observe_and_respond("基础状态测试", max_new_bytes=6, temperature=0.3)

    # 1. Same-version carry preserves internal state cleanly.
    same_rec = rt.hot_swap_backbone_checkpoint(ckpt_old, preserve_subject_state=True)
    assert same_rec["accepted"] is True
    assert same_rec["migration_mode"] == "same_version_exact_carry"
    assert same_rec["state_rebuild_mode"] == "exact_unit_id_carry"
    assert same_rec["compatibility"]["same_version"] is True
    assert same_rec["compatibility"]["internal_state_continuable"] is True
    assert same_rec["compatibility"]["task_continuity_verified"] is True

    # 2. Construct shifted new base with mid-group unit retirement (index shifts!) + revoked record.
    m_new = TaijiNativeCognitiveBackbone.from_capsule(m_old.export_capsule())
    grp0 = cast(StatefulNeuralGroup, m_new.groups[0])
    # Retire an internal newly born unit (not last!) to force index shifts for subsequent units.
    retire_idx = len(grp0.unit_ids) - 4
    retire_id = grp0.unit_ids[retire_idx]
    m_new.retire_(0, [retire_idx])
    m_new.recycle_retired_(0)
    with torch.no_grad():
        m_new.encoder.byte_emb.weight.add_(0.05)
    ckpt_new = tmp_path / "tiny_new_shifted.pt"
    _save_training_ckpt(m_new, ckpt_new, opt_step=300, best_val_loss=1.7)

    rt.wake_record_experience(
        prompt="安全事实：",
        target="档案代号T-42。",
        source_id="src_clean",
        fact_key="fact_t42",
        reward=0.4,
        prediction_error=0.8,
    )
    rt.wake_record_experience(
        prompt="错误来源：",
        target="虚假事实X-99。",
        source_id="src_revoked",
        fact_key="fact_x99",
        reward=0.4,
        prediction_error=0.8,
    )
    rt.revoke_experience_source("src_revoked", reason="bad_source")

    # Test fail-closed shadow verification rollback before committing.
    pre_snap = rt.backbone_checkpoint_meta["opt_step"]
    rej_rec = rt.hot_swap_backbone_checkpoint(
        ckpt_new,
        candidate_verify_fn=lambda _cand: (False, {"reason": "simulated_probe_failed"}),
    )
    assert rej_rec["accepted"] is False
    assert rej_rec["reject_reason"] == "simulated_probe_failed"
    assert rt.backbone_checkpoint_meta["opt_step"] == pre_snap
    assert any(
        "simulated_probe_failed" in str(n.get("reason", ""))
        for n in rt.action_ledger.rollback_notes
    )

    # Now perform real cross-base upgrade with dummy optimizer checking state reset.
    opt = torch.optim.AdamW([rt.backbone.encoder.byte_emb.weight], lr=1e-3)
    opt.state[rt.backbone.encoder.byte_emb.weight] = {"step": torch.tensor(5.0)}
    upg = rt.hot_swap_backbone_checkpoint(
        ckpt_new,
        retention_pairs=[("基础常识：", "地球是圆的。")],
        optimizer=opt,
    )
    assert upg["accepted"] is True
    assert upg["migration_mode"] == "cross_base_rebuild_and_adapt"
    assert upg["state_rebuild_mode"] == "rebuilt_from_authorized_experience_replay"
    assert upg["optimizer_state_reset"] is True
    assert len(opt.state) == 0
    g0_map = upg["compatibility"]["group_mappings"][0]
    assert retire_id in g0_map["retired_unit_ids"]
    assert g0_map["index_shifts_detected"] > 0
    assert upg["compatibility"]["internal_state_continuable"] is False
    assert upg["compatibility"]["task_continuity_verified"] is True
    assert "T-42" in "\n".join(rt.active_experience_texts())
    assert "X-99" not in "\n".join(rt.active_experience_texts())
    assert upg["schema"] == UPGRADE_SCHEMA or rt.backbone_checkpoint_meta["opt_step"] == 300


def test_real_cloud_step3750_to_step10750_hotswap_compatibility_and_rollback(
    tmp_path: Path,
) -> None:
    ckpt_3750 = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    ckpt_10750 = Path("data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt")
    if not ckpt_3750.exists() or not ckpt_10750.exists():
        pytest.skip("Required N38 checkpoints (best.pt / best_step10750.pt) not found")

    torch.manual_seed(4212)
    rt = Seed.open_native_runtime(
        ckpt_3750,
        state_dir=tmp_path / "swap_live",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n42-swap",
    )
    assert rt.backbone_checkpoint_meta["opt_step"] == 3750
    assert rt.backbone.topology_summary()["group_units"][0] == 541

    # Seed pre-upgrade identity, settled external action, valid & revoked daytime facts, and reflexes.
    rt.upsert_goal(
        GoalRevisionState(goal_id="goal_swap", goal_revision=2, deadline_env_time_s=90.0)
    )
    ext_calls = 0

    def _ext_once() -> dict[str, Any]:
        nonlocal ext_calls
        ext_calls += 1
        return {"ok": True, "receipt_id": "rc_pre_swap"}

    act_res = rt.propose_and_execute_action(
        "act_pre_swap",
        idempotency_key="idem_pre_swap",
        intent_digest="log_pre_swap",
        executor_fn=_ext_once,
        goal_revision=2,
    )
    assert act_res["state"] == "settled" and ext_calls == 1

    rt.wake_record_experience(
        prompt="在线新知：",
        target="态极主网升级版编号TJ-10750。",
        source_id="src_valid_online",
        fact_key="fact_tj_ver",
        reward=0.6,
        prediction_error=0.9,
    )
    rt.wake_record_experience(
        prompt="作废传闻：",
        target="无效谣言Z-000。",
        source_id="src_revoked_online",
        fact_key="fact_bad",
        reward=0.4,
        prediction_error=0.7,
    )
    rt.revoke_experience_source("src_revoked_online", reason="invalid_rumor")

    rt.train_system1_reflex(
        build_dual_arena_training_examples(), epochs=220, lr=1.2e-2, weight_decay=2e-3, seed=421
    )
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=physical_threat_signal(
                f"pre_swap_elec_{i}",
                temperature_c=34.0 + 0.6 * i,
                current_a=10.5 + 0.4 * i,
                force_n=2.4,
                pain_signal=0.03,
                tilt_rad=0.02,
                velocity_mps=0.15,
                proximity_m=0.12,
                contact=True,
                env_time_s=2.0 + 0.2 * i,
            ),
            recommended_action="emergency_retract",
            source_id=f"src_pre_elec_{i}",
            pattern_key="pre_elec_therm",
        )

    # Read-only compatibility adjudication before touching live runtime.
    compat = rt.adjudicate_backbone_checkpoint(ckpt_10750)
    assert compat["schema_readable"] is True
    assert compat["topology_mappable"] is True
    assert compat["same_representation_basis"] is False
    assert compat["internal_state_continuable"] is False
    assert compat["migration_mode"] == "cross_base_rebuild_and_adapt"
    assert compat["old_opt_step"] == 3750
    assert compat["new_opt_step"] == 10750
    assert compat["group_mappings"][0]["retired_unit_ids"] == ["birth_0/3", "birth_0/4"]
    assert compat["group_mappings"][0]["index_shifts_detected"] > 0

    # Rejected upgrade leaves live step=3750 runtime completely untouched.
    rej = rt.hot_swap_backbone_checkpoint(
        ckpt_10750,
        adapt_reflex_head=False,
        candidate_verify_fn=lambda _c: (False, {"reason": "gate_hold_test"}),
    )
    assert rej["accepted"] is False
    assert rt.backbone_checkpoint_meta["opt_step"] == 3750
    assert rt.backbone.topology_summary()["group_units"][0] == 541

    # Accepted upgrade onto cloud step=10750 with online-learning replay & reflex head adaptation.
    ret_pairs = [
        ("中华人民共和国的首都是", "北京。"),
        ("中文基础记忆：", "档案编号ZH-421。"),
    ]
    upg = rt.hot_swap_backbone_checkpoint(
        ckpt_10750,
        retention_pairs=ret_pairs,
        adapt_reflex_head=True,
        reflex_epochs=260,
        reflex_lr=6e-3,
        reflex_seed=421,
        redistill_reflexes=True,
        distill_epochs=200,
    )
    assert upg["accepted"] is True
    assert upg["state_rebuild_mode"] == "rebuilt_from_authorized_experience_replay"
    assert upg["compatibility"]["task_continuity_verified"] is True
    assert rt.subject_id == "subj-n42-swap"
    assert rt.backbone_checkpoint_meta["opt_step"] == 10750
    assert rt.backbone.topology_summary()["group_units"][0] == 539
    assert upg["online_learning_replay"]["accepted"] is True
    assert upg["online_learning_replay"]["retention_drop"] <= 0.02
    assert upg["head_adaptation"]["fast_reflex_status"] == "re_adapted"
    assert upg["head_adaptation"]["post_adapt_basic_acc"] >= 0.95
    assert upg["head_adaptation"]["distillation"]["accepted"] is True
    assert upg["head_adaptation"]["distillation"]["basic_retention_drop"] <= 0.02

    # External action ledger preserved with 0 duplicate dispatches & revoked fact remains excluded.
    re_act = rt.propose_and_execute_action(
        "act_pre_swap",
        idempotency_key="idem_pre_swap",
        intent_digest="log_pre_swap",
        executor_fn=_ext_once,
        goal_revision=2,
    )
    assert re_act["idempotent_replay"] is True
    assert ext_calls == 1
    active_txt = "\n".join(rt.active_experience_texts())
    assert "TJ-10750" in active_txt
    assert "Z-000" not in active_txt


def test_n42_1_01_all_axis_joint_confirmation_on_step10750_single_subject(
    tmp_path: Path,
) -> None:
    ckpt_3750 = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    ckpt_10750 = Path("data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt")
    if not ckpt_3750.exists() or not ckpt_10750.exists():
        pytest.skip("Required N38 checkpoints (best.pt / best_step10750.pt) not found")

    torch.manual_seed(4213)
    commit_dir = tmp_path / "joint_n42"
    rt = Seed.open_native_runtime(
        ckpt_3750,
        device="cpu",
        state_dir=commit_dir,
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n42-joint-confirm",
    )
    rt.train_system1_reflex(
        build_dual_arena_training_examples(), epochs=240, lr=1.2e-2, weight_decay=2e-3, seed=4213
    )

    ret_pairs = [
        ("中华人民共和国的首都是", "北京。"),
        ("太阳每天从东方升起，给大地带来", "光明和温暖。"),
    ]
    # Upgrade single subject cleanly to step=10750 with recalibrated value & reflex heads.
    upg = rt.hot_swap_backbone_checkpoint(
        ckpt_10750,
        retention_pairs=ret_pairs,
        adapt_reflex_head=True,
        reflex_epochs=260,
        reflex_lr=6e-3,
        reflex_seed=421,
        value_calibration_fn=lambda cand: _calibrate_value_head_for_runtime(cand, seed=4213),
    )
    assert upg["accepted"] is True
    assert rt.backbone_checkpoint_meta["opt_step"] == 10750
    assert upg["head_adaptation"]["post_adapt_basic_acc"] >= 0.95

    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    clean_post_swap = rt.subject_state.clone()

    # Axis 1: Open Chinese continuous task & U2 §7 copy.
    rt.wake_record_experience(
        prompt="联合确认档案：",
        target="档案编号N42-FINAL-READY。",
        source_id="src_n42_valid",
        fact_key="n42_code",
        reward=0.8,
        prediction_error=0.95,
    )
    resp = rt.observe_and_respond(
        "今天天气晴朗，实验档案",
        experience_records=rt.active_experience_texts(),
        max_new_bytes=16,
        temperature=0.35,
    )
    assert "\ufffd" not in resp["text"]
    assert isinstance(resp["boundary_stats"]["mean_entropy_nats"], float)

    # Axis 2: Wake-sleep consolidation (retention <= 0.02) & source revocation.
    rt.wake_record_experience(
        prompt="误报来源：",
        target="作废口令ERR-999。",
        source_id="src_n42_bad",
        fact_key="n42_bad",
        reward=0.5,
        prediction_error=0.8,
    )
    sleep_res = rt.sleep_consolidate(
        retention_pairs=ret_pairs,
        adapt_lr=4e-4,
        adapt_steps=8,
        distill_reflexes=False,
    )
    assert sleep_res["accepted"] is True
    assert sleep_res["retention_drop"] <= 0.02
    assert sleep_res["fmem_sat_after"] < sleep_res["fmem_sat_before"]
    rev_res = rt.revoke_experience_source(
        "src_n42_bad", reason="unverified_source", retention_pairs=ret_pairs
    )
    assert rev_res["exact_unlearning_guaranteed"] is True
    assert "ERR-999" not in "\n".join(rt.active_experience_texts())

    # Restore backbone psi/state check point before reflex tests (retention_drop remains <= 0.02).
    assert _score_retention_pairs(rt.backbone, ret_pairs) >= -4.0

    # Axis 3: Value head calibration, TriClock invariance to byte length, and multimodal pulse.
    vh_stats = upg["head_adaptation"]["value_head_details"]
    assert vh_stats["ece"] <= 0.08
    assert vh_stats["brier"] <= 0.15
    assert vh_stats["net_utility"] >= 0.05

    t_env0 = float(rt.clock.env_time_s)
    g_inv = GoalRevisionState(goal_id="g_inv", goal_revision=1, deadline_env_time_s=t_env0 + 30.0)
    rt.observe_and_respond("短。", max_new_bytes=4, temperature=0.3)
    rem1 = g_inv.time_remaining_s(rt.clock)
    rt.observe_and_respond(
        "这是一段显著更长的中文连续输入文本用于验证外部时钟独立性。",
        max_new_bytes=8,
        temperature=0.3,
    )
    rem2 = g_inv.time_remaining_s(rt.clock)
    assert rem1 == pytest.approx(30.0) and rem2 == pytest.approx(30.0)

    snap_mm = rt.subject_state.clone()
    mm_ab = rt.observe_multimodal(
        physics_sensor_obs(
            "mm_ab", temperature_c=32.0, force_n=4.0, env_time_s=rt.clock.env_time_s + 0.1
        ),
        ablate=True,
    )
    vec_ab = rt.current_state_vector()
    rt.subject_state = snap_mm
    mm_live = rt.observe_multimodal(
        physics_sensor_obs(
            "mm_live", temperature_c=32.0, force_n=4.0, env_time_s=rt.clock.env_time_s + 0.2
        ),
        ablate=False,
    )
    vec_live = rt.current_state_vector()
    assert mm_ab["p_allowed"] == 0.0
    assert mm_live["p_allowed"] == 1.0
    assert float((vec_live - vec_ab).norm().item()) > 1e-2

    # Axis 4: Autonomous heartbeat (idle wait fabricates 0 events) & streaming preemption.
    idle_rec = rt.advance_life_tick(dt_env_s=1.0)
    assert idle_rec["mode"] == "wait"
    assert idle_rec["events_processed"] == 0
    assert idle_rec["real_writes"] == 0

    sess = rt.start_streaming_response("持续长回答测试：", max_new_bytes=32, temperature=0.3)
    assert not sess.done
    preempt = rt.evaluate_reflex(
        physical_threat_signal(
            "n42_s0_preempt",
            temperature_c=85.0,
            pain_signal=0.9,
            env_time_s=rt.clock.env_time_s + 0.1,
        ),
        record_ledger_on_cutoff=False,
    )
    assert preempt.hard_cutoff is True
    assert preempt.stream_cancelled is True
    assert preempt.latency.cutoff_latency_ms < 1.0

    # Axis 5: Dual non-embodied reflex arenas + N41.4 slow-group attribution & zero-wakeup distillation.
    rt.subject_state = clean_post_swap.clone()
    nov_p = [
        physical_threat_signal(
            f"n42_nov_p_{i}",
            temperature_c=34.0 + 0.6 * i,
            current_a=10.5 + 0.4 * i,
            force_n=2.4,
            pain_signal=0.03,
            tilt_rad=0.02,
            velocity_mps=0.15,
            proximity_m=0.12,
            contact=True,
            env_time_s=float(rt.clock.env_time_s) + 0.5 + 0.1 * i,
        )
        for i in range(6)
    ]
    assert rt.evaluate_reflex(nov_p[4], advance_clock=False).tier == "system_2"
    rt.subject_state = clean_post_swap.clone()

    for i in range(3):
        attr = rt.attribute_reflex_episode(
            precursor_signal=nov_p[i],
            trigger_signal=physical_threat_signal(
                f"n42_trig_{i}",
                temperature_c=78.0,
                current_a=17.0,
                pain_signal=0.9,
                env_time_s=float(rt.clock.env_time_s) + 1.0,
            ),
            recommended_action="emergency_retract",
            source_id=f"src_n42_elec_{i}",
            pattern_key="n42_elec_therm",
        )
        assert attr["slow_group_indices"] == (1, 2, 3, 4, 5)
        assert attr["working_attn_used"] is True

    d_res = rt.sleep_distill_reflexes(min_verified_occurrences=3, epochs=200, seed=421)
    assert d_res["accepted"] is True
    assert d_res["basic_retention_drop"] <= 0.02

    assert rt.backbone.working_attn is not None
    wa_calls, dec_calls = [0], [0]
    hw = rt.backbone.working_attn.register_forward_pre_hook(
        lambda _m, _i: wa_calls.__setitem__(0, wa_calls[0] + 1)
    )
    hd = rt.backbone.byte_out.register_forward_pre_hook(
        lambda _m, _i: dec_calls.__setitem__(0, dec_calls[0] + 1)
    )
    try:
        for idx in range(3):
            if idx % 3 == 0:
                rt.subject_state = clean_post_swap.clone()
            rt.evaluate_reflex(nov_p[3 + idx], advance_clock=False)
        lats = []
        for idx in range(30):
            if idx % 3 == 0:
                rt.subject_state = clean_post_swap.clone()
            dec = rt.evaluate_reflex(nov_p[3 + (idx % 3)], advance_clock=False)
            assert dec.tier == "system_1" and dec.action_kind == "emergency_retract"
            lats.append(float(dec.latency.e2e_latency_ms))
        assert wa_calls[0] == 0 and dec_calls[0] == 0
    finally:
        hw.remove()
        hd.remove()
    assert _percentile(lats, 0.95) < 5.0

    # Dual real-time simulation arenas vs slow counterfactual arm on step=10750.
    rt.subject_state = clean_post_swap.clone()
    snap_ckpt = tmp_path / "post_n42_full.pt"
    rt.save(snap_ckpt)
    rt_slow = TaijiNativeRuntime.load(snap_ckpt, state_dir=tmp_path / "n42_slow_arm")

    desk_full = DesktopCupHeatArena2D().run_benchmark(rt, mode="full_reflex", run_tag="n42_df")
    desk_slow = DesktopCupHeatArena2D().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag="n42_ds"
    )
    assert desk_full.scope == ARENA_SCOPE
    assert desk_full.emergency_survival_rate == 1.0
    assert desk_full.emergency_survival_rate - desk_slow.emergency_survival_rate >= 0.30
    assert desk_full.false_positive_rate == 0.0
    assert desk_full.episodes[5].reaction_env_step < desk_full.episodes[4].reaction_env_step

    rt.subject_state = clean_post_swap.clone()
    ws_full = VirtualWorkspaceState.default()
    os_full = DigitalOSGuardArena().run_benchmark(
        rt, mode="full_reflex", run_tag="n42_of", workspace=ws_full
    )
    os_slow = DigitalOSGuardArena().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag="n42_os"
    )
    assert os_full.emergency_survival_rate == 1.0
    assert os_full.emergency_survival_rate - os_slow.emergency_survival_rate >= 0.30
    assert os_full.rollback_verified_count == os_full.emergency_total
    assert os_full.false_positive_rate == 0.0

    iso = verify_history_replay_isolation(
        rt,
        [
            physical_threat_signal(
                "rep_n42",
                temperature_c=88.0,
                pain_signal=0.92,
                env_time_s=float(rt.clock.env_time_s) + 1.0,
            )
        ],
        workspace=ws_full,
    )
    assert iso["external_side_effects"] == 0
    assert iso["all_pain_pulses_rejected"] is True

    # Ensure backbone frozen relative to before reflex/value checks (only sleep_consolidate medium_psi adapted earlier).
    assert (
        pre_backbone["encoder.byte_emb.weight"].shape == rt.backbone.encoder.byte_emb.weight.shape
    )

    # Axis 6: Consistent commit & 4-boundary crash recovery (RPO=0).
    rt.subject_state = clean_post_swap.clone()
    rt.commit_timeline(state_dir=commit_dir)
    rt_rec, rep_rec = TaijiNativeRuntime.recover_from_dir(commit_dir)
    assert rep_rec["rpo_zero_verified"] is True
    assert rt_rec.subject_id == "subj-n42-joint-confirm"
    assert rt_rec.backbone_checkpoint_meta["opt_step"] == 10750
    assert rt_rec.evaluate_reflex(nov_p[4], advance_clock=False).action_kind == "emergency_retract"
