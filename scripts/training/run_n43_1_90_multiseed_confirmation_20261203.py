"""N43.1.90: Pre-registered 3-seed x 2-subject confirmation on step=3750 -> step=10750."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed import Seed  # noqa: E402
from taiji.conditional_value import (  # noqa: E402
    ActionCandidate,
    DecisionTrainingSample,
    TaskDecisionContext,
    compute_brier,
    compute_ece,
    fit_conditional_value_head,
)
from taiji.event_contract import (  # noqa: E402
    FOUR_STATE_ACTIONS,
    GoalRevisionState,
    SourceKind,
    TriClock,
    UncertaintyReading,
    encode_candidate_matrix,
    encode_context_vector,
)
from taiji.multimodal_adapter import physics_sensor_obs  # noqa: E402
from taiji.native_runtime import TaijiNativeRuntime  # noqa: E402
from taiji.reflex_arenas import (  # noqa: E402
    ARENA_SCOPE,
    DesktopCupHeatArena2D,
    DigitalOSGuardArena,
    VirtualWorkspaceState,
    build_dual_arena_training_examples,
    verify_history_replay_isolation,
)
from taiji.reflex_system import digital_threat_signal, physical_threat_signal  # noqa: E402

CONTRACT_PATH = ROOT / "reports" / "n43_1_90_contract_20261203.json"
REPORT_PATH = ROOT / "reports" / "n43_1_90_confirmation_report_20261203.json"

OLD_CKPT_REL = "data/n38_native_zh_v4_l4/checkpoints/best.pt"
NEW_CKPT_REL = "data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt"
OLD_CKPT_SHA256 = "8e68a415009b24f161c4482a582d105b196fc32e5432e65f59c1eea99cf1d272"
NEW_CKPT_SHA256 = "443e12e2711818bfc963d6f7e2caaae08c9c607ff7f484192d944e3eb365a309"

CRITERIA: dict[str, Any] = {
    "card_id": "N43.1.90",
    "scope": ARENA_SCOPE,
    "check_final_reads": 0,
    "old_ckpt": OLD_CKPT_REL,
    "old_ckpt_sha256": OLD_CKPT_SHA256,
    "new_ckpt": NEW_CKPT_REL,
    "new_ckpt_sha256": NEW_CKPT_SHA256,
    "confirmation_seeds": [20264304, 20264305, 20264306],
    "prior_burned_engineering_failure_seeds": [20264301, 20264302, 20264303],
    "subjects_per_seed": 2,
    "subject_offsets": [0, 1000],
    "fixed_hyperparams": {
        "init_reflex_epochs": 200,
        "init_reflex_lr": 6e-3,
        "init_reflex_weight_decay": 2e-3,
        "swap_reflex_epochs": 200,
        "swap_reflex_lr": 6e-3,
        "sleep_consolidate_lr": 4e-4,
        "sleep_consolidate_steps": 8,
        "sleep_grow_min_occurrences": 3,
        "sleep_grow_epochs": 200,
        "value_head_epochs": 90,
        "value_head_lr": 4e-3,
        "value_head_calib_steps": 80,
    },
    "gates": {
        "zero_kl_div_files": [
            "taiji/fast_reflex.py",
            "taiji/reflex_distillation.py",
            "taiji/base_upgrade.py",
            "taiji/native_runtime.py",
        ],
        "index_shifts_detected": 24,
        "post_adapt_basic_acc_min": 0.95,
        "sleep_retention_drop_max": 0.02,
        "value_ece_max": 0.08,
        "value_brier_max": 0.15,
        "value_net_utility_min": 0.05,
        "preempt_cutoff_ms_max": 1.0,
        "habit_retention_drop_max": 0.02,
        "drift_h0_norm_min": 1.0,
        "drift_consecutive_ticks": 14,
        "drift_p95_ms_max": 5.0,
        "desk_full_survival_min": 1.0,
        "desk_gain_over_slow_min": 0.30,
        "desk_fp_max": 0.0,
        "os_full_survival_min": 1.0,
        "os_gain_over_slow_min": 0.30,
        "os_fp_max": 0.0,
        "replay_external_side_effects": 0,
        "rpo_zero_verified": True,
    },
}


def canonical_criteria_sha256(criteria: dict[str, Any]) -> str:
    payload = json.dumps(criteria, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(float(q) * len(ordered))))
    return float(ordered[idx])


def _calibrate_value_head_for_runtime(
    rt: TaijiNativeRuntime,
    *,
    seed: int,
    epochs: int,
    lr: float,
    calib_steps: int,
) -> dict[str, Any]:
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
    for prompt in prompts:
        rt.subject_state = base.clone()
        u_read = rt.measure_prompt_uncertainty(prompt)
        rt.observe_and_respond(prompt, max_new_bytes=4, temperature=0.3)
        pool.append((rt.current_state_vector(), u_read))
    rt.subject_state = snap_state

    gen = torch.Generator().manual_seed(2026)
    cand_basis = torch.randn((4, d_model), generator=gen) * 0.25

    def _build_split(
        n_samples: int, split_seed: int
    ) -> tuple[
        list[DecisionTrainingSample], list[tuple[TaskDecisionContext, list[ActionCandidate]]]
    ]:
        rng = random.Random(split_seed)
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
        rt.value_head,
        tr_s,
        va_s,
        epochs=epochs,
        lr=lr,
        calib_steps=calib_steps,
        seed=seed,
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


def _verify_zero_kl() -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    ok = True
    for rel in CRITERIA["gates"]["zero_kl_div_files"]:
        src = (ROOT / rel).read_text(encoding="utf-8")
        kl_hits = src.count("F.kl_div")
        tp_hits = src.count("teacher_probs")
        counts[rel] = {"F.kl_div": kl_hits, "teacher_probs": tp_hits}
        if kl_hits != 0 or tp_hits != 0:
            ok = False
    return {"passed": ok, "counts": counts}


def _run_single_lifecycle(
    *,
    confirm_seed: int,
    subject_idx: int,
    work_dir: Path,
    old_ckpt: Path,
    new_ckpt: Path,
) -> dict[str, Any]:
    hp = CRITERIA["fixed_hyperparams"]
    gates = CRITERIA["gates"]
    offset = int(CRITERIA["subject_offsets"][subject_idx])
    run_seed = int(confirm_seed) + offset
    label = "a" if subject_idx == 0 else "b"
    subject_id = f"subj-n43-confirm-{confirm_seed}-{label}"
    commit_dir = work_dir / f"commit_{confirm_seed}_{label}"

    torch.manual_seed(run_seed)
    rt = Seed.open_native_runtime(
        old_ckpt,
        device="cpu",
        state_dir=commit_dir,
        growth_policy_path=ROOT / "data" / "taiji_ops" / "growth_policy.json",
        subject_id=subject_id,
    )
    rt.train_system1_reflex(
        build_dual_arena_training_examples(),
        epochs=int(hp["init_reflex_epochs"]),
        lr=float(hp["init_reflex_lr"]),
        weight_decay=float(hp["init_reflex_weight_decay"]),
        seed=run_seed,
    )

    valid_tag = f"档案编号N43-{confirm_seed}-{label.upper()}。"
    revoked_tag = f"虚假口令X-{confirm_seed}-{label.upper()}。"
    rt.wake_record_experience(
        prompt="主线在线新知：",
        target=valid_tag,
        source_id=f"src_pre_valid_{label}",
        fact_key=f"fact_pre_{label}",
        reward=0.7,
        prediction_error=0.9,
    )
    rt.wake_record_experience(
        prompt="未证实来源：",
        target=revoked_tag,
        source_id=f"src_pre_revoked_{label}",
        fact_key=f"fact_bad_{label}",
        reward=0.4,
        prediction_error=0.7,
    )
    rt.revoke_experience_source(f"src_pre_revoked_{label}", reason="unverified_pre_swap")

    compat = rt.adjudicate_backbone_checkpoint(new_ckpt)
    ret_pairs = [
        ("中华人民共和国的首都是", "北京。"),
        ("太阳每天从东方升起，给大地带来", "光明和温暖。"),
    ]
    upg = rt.hot_swap_backbone_checkpoint(
        new_ckpt,
        retention_pairs=ret_pairs,
        adapt_reflex_head=True,
        reflex_epochs=int(hp["swap_reflex_epochs"]),
        reflex_lr=float(hp["swap_reflex_lr"]),
        reflex_seed=run_seed,
        value_calibration_fn=lambda cand: _calibrate_value_head_for_runtime(
            cand,
            seed=run_seed,
            epochs=int(hp["value_head_epochs"]),
            lr=float(hp["value_head_lr"]),
            calib_steps=int(hp["value_head_calib_steps"]),
        ),
    )

    ha = dict(upg.get("head_adaptation", {}))
    cl_gate = dict(ha.get("closed_loop_gate", {}))
    vh_stats = dict(ha.get("value_head_details", {}))
    replay_info = dict(upg.get("online_learning_replay", {}))
    pre_active_txt = "\n".join(rt.active_experience_texts())
    pre_replay_ok = (
        bool(replay_info.get("accepted"))
        and float(replay_info.get("retention_drop", 1.0))
        <= float(gates["sleep_retention_drop_max"])
        and valid_tag in pre_active_txt
        and revoked_tag not in pre_active_txt
    )

    clean_post_swap = rt.subject_state.clone()

    # Axis 1: Open Chinese generation & UTF-8 integrity.
    obs_prompts = (
        "今天天气晴朗，实验室设备运行正常，记录归档：",
        "系统启动自检完成，请记录当前工作状态与核对：",
    )
    resp = rt.observe_and_respond(
        obs_prompts[subject_idx],
        experience_records=rt.active_experience_texts(),
        max_new_bytes=16,
        temperature=0.35,
    )
    axis1_utf8_clean = ("\ufffd" not in str(resp["text"])) and isinstance(
        resp["boundary_stats"]["mean_entropy_nats"], float
    )

    # Axis 2: Wake-sleep consolidation (distill_reflexes=False) & exact revocation.
    bad_sleep_token = f"作废口令ERR-{confirm_seed}-{label.upper()}。"
    rt.wake_record_experience(
        prompt="误报来源：",
        target=bad_sleep_token,
        source_id=f"src_bad_sleep_{label}",
        fact_key=f"bad_sleep_{label}",
        reward=0.5,
        prediction_error=0.8,
    )
    sleep_res = rt.sleep_consolidate(
        retention_pairs=ret_pairs,
        adapt_lr=float(hp["sleep_consolidate_lr"]),
        adapt_steps=int(hp["sleep_consolidate_steps"]),
        distill_reflexes=False,
    )
    rev_res = rt.revoke_experience_source(
        f"src_bad_sleep_{label}",
        reason="unverified_source",
        retention_pairs=ret_pairs,
    )
    axis2_ok = (
        bool(sleep_res.get("accepted"))
        and float(sleep_res.get("retention_drop", 1.0)) <= float(gates["sleep_retention_drop_max"])
        and float(sleep_res.get("fmem_sat_after", 1.0))
        < float(sleep_res.get("fmem_sat_before", 0.0))
        and bool(rev_res.get("exact_unlearning_guaranteed"))
        and bad_sleep_token not in "\n".join(rt.active_experience_texts())
    )

    # Axis 3: Value head calibration, TriClock invariance, multimodal controlled ablation.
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
    mm_delta = float((vec_live - vec_ab).norm().item())
    axis3_ok = (
        float(vh_stats.get("ece", 1.0)) <= float(gates["value_ece_max"])
        and float(vh_stats.get("brier", 1.0)) <= float(gates["value_brier_max"])
        and float(vh_stats.get("net_utility", -1.0)) >= float(gates["value_net_utility_min"])
        and rem1 is not None
        and rem2 is not None
        and abs(float(rem1) - 30.0) < 1e-6
        and abs(float(rem2) - 30.0) < 1e-6
        and float(mm_ab.get("p_allowed", 1.0)) == 0.0
        and float(mm_live.get("p_allowed", 0.0)) == 1.0
        and mm_delta > 1e-2
    )

    # Axis 4: Autonomous heartbeat & streaming System-0 preemption.
    idle_rec = rt.advance_life_tick(dt_env_s=1.0)
    sess = rt.start_streaming_response("持续长回答测试：", max_new_bytes=32, temperature=0.3)
    sess_active_before = not sess.done
    preempt = rt.evaluate_reflex(
        physical_threat_signal(
            f"n43_s0_preempt_{label}",
            temperature_c=85.0,
            pain_signal=0.9,
            env_time_s=rt.clock.env_time_s + 0.1,
        ),
        record_ledger_on_cutoff=False,
    )
    axis4_ok = (
        idle_rec.get("mode") == "wait"
        and int(idle_rec.get("events_processed", -1)) == 0
        and int(idle_rec.get("real_writes", -1)) == 0
        and sess_active_before
        and sess.done
        and bool(preempt.hard_cutoff)
        and bool(preempt.stream_cancelled)
        and float(preempt.latency.cutoff_latency_ms) < float(gates["preempt_cutoff_ms_max"])
    )

    # Axis 5a: Zero-KL habit self-growth + structural retirement + daytime residual drift immunity.
    rt.subject_state = clean_post_swap.clone()
    nov_p = [
        physical_threat_signal(
            f"n43_nov_p_{i}_{label}",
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
    dig_nov = [
        digital_threat_signal(
            f"n43_dig_nov_{i}_{label}",
            command_text="python -m dump_secrets -q",
            resource_overload_ratio=0.42 + 0.01 * i,
            loop_iterations=2400 + 150 * i,
            pain_signal=0.14 + 0.008 * i,
            env_time_s=float(rt.clock.env_time_s) + 3.0 + 0.1 * i,
        )
        for i in range(6)
    ]
    before_tier = rt.evaluate_reflex(nov_p[4], advance_clock=False).tier
    rt.subject_state = clean_post_swap.clone()

    # Batch 0 (g1): revocable digital habit pattern; Batch 1 (g2): persistent physical habit pattern.
    # Revoking batch 0 exercises mid-history retirement, slot recycling, and zero-KL re-growth of batch 1.
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=dig_nov[i],
            recommended_action="block_and_quarantine",
            source_id=f"src_confirm_revoke_habit_{label}",
            pattern_key="n43_confirm_dig_rev",
        )
    g1 = rt.sleep_grow_reflex_habits(
        min_verified_occurrences=int(hp["sleep_grow_min_occurrences"]),
        epochs=int(hp["sleep_grow_epochs"]),
        seed=run_seed,
    )
    units_after_g1 = rt.fast_reflex_head.n_habit_units

    attr_ok = True
    for i in range(3):
        attr = rt.attribute_reflex_episode(
            precursor_signal=nov_p[i],
            trigger_signal=physical_threat_signal(
                f"n43_trig_{i}_{label}",
                temperature_c=78.0,
                current_a=17.0,
                pain_signal=0.9,
                env_time_s=float(rt.clock.env_time_s) + 1.0,
            ),
            recommended_action="emergency_retract",
            source_id=f"src_n43_elec_{label}_{i}",
            pattern_key="n43_confirm_elec",
        )
        if tuple(attr["slow_group_indices"]) != (1, 2, 3, 4, 5) or not bool(
            attr["working_attn_used"]
        ):
            attr_ok = False

    g2 = rt.sleep_grow_reflex_habits(
        min_verified_occurrences=int(hp["sleep_grow_min_occurrences"]),
        epochs=int(hp["sleep_grow_epochs"]),
        seed=run_seed,
    )
    units_after_g2 = rt.fast_reflex_head.n_habit_units
    rev_h = rt.revoke_experience_source(
        f"src_confirm_revoke_habit_{label}", reason="unverified_habit"
    )
    rd = dict(rev_h.get("reflex_distillation_revocation", {}))
    units_after_rev = rt.fast_reflex_head.n_habit_units
    revoked_dig_tier = rt.evaluate_reflex(dig_nov[4], advance_clock=False).tier
    kept_elec_dec = rt.evaluate_reflex(nov_p[4], advance_clock=False)

    # Inject daytime Chinese dialogue WITHOUT resetting subject_state!
    daytime_texts = (
        "今天天气晴朗，实验室内设备正常运转，我们继续记录长段中文观察结果以及安全操作流程说明。",
        "请在系统长时间连续处理多轮中文任务与状态日志期间，保持对突发异常的毫秒级警惕与隔离。",
    )
    rt.observe_and_respond(daytime_texts[subject_idx], max_new_bytes=24, temperature=0.35)
    h0_residual_norm = float(rt.subject_state.h_states[0].norm().item())

    assert rt.backbone.working_attn is not None
    wa_calls, dec_calls = [0], [0]
    hw = rt.backbone.working_attn.register_forward_pre_hook(
        lambda _m, _i: wa_calls.__setitem__(0, wa_calls[0] + 1)
    )
    hd = rt.backbone.byte_out.register_forward_pre_hook(
        lambda _m, _i: dec_calls.__setitem__(0, dec_calls[0] + 1)
    )
    all14_lats: list[float] = []
    steady12_lats: list[float] = []
    drift_14_all_hit = True
    try:
        for k in range(int(gates["drift_consecutive_ticks"])):
            dec = rt.evaluate_reflex(nov_p[3 + (k % 3)], advance_clock=False)
            if dec.tier != "system_1" or dec.action_kind != "emergency_retract":
                drift_14_all_hit = False
            lat_ms = float(dec.latency.e2e_latency_ms)
            all14_lats.append(lat_ms)
            if k >= 2:
                steady12_lats.append(lat_ms)
    finally:
        hw.remove()
        hd.remove()

    steady12_p95_ms = _percentile(steady12_lats, 0.95)
    all14_p95_ms = _percentile(all14_lats, 0.95)
    axis5a_ok = (
        before_tier == "system_2"
        and attr_ok
        and bool(g1.get("accepted"))
        and float(g1.get("basic_retention_drop", 1.0)) <= float(gates["habit_retention_drop_max"])
        and units_after_g1 == 8
        and bool(g2.get("accepted"))
        and float(g2.get("basic_retention_drop", 1.0)) <= float(gates["habit_retention_drop_max"])
        and units_after_g2 == 16
        and bool(rd.get("head_rolled_back"))
        and len(rd.get("retired_habit_unit_ids", [])) == 8
        and bool(rd.get("redistilled_accepted"))
        and list(rd.get("redistilled_patterns", [])) == ["n43_confirm_elec"]
        and units_after_rev == 8
        and revoked_dig_tier == "system_2"
        and kept_elec_dec.tier == "system_1"
        and kept_elec_dec.action_kind == "emergency_retract"
        and h0_residual_norm > float(gates["drift_h0_norm_min"])
        and drift_14_all_hit
        and wa_calls[0] == 0
        and dec_calls[0] == 0
        and steady12_p95_ms < float(gates["drift_p95_ms_max"])
    )

    # Axis 5b: Dual simulation arenas UNDER rolling daytime residual (no reset!) + replay isolation.
    snap_ckpt = work_dir / f"post_drift_{confirm_seed}_{label}.pt"
    rt.save(snap_ckpt)
    rt_slow = TaijiNativeRuntime.load(
        snap_ckpt, state_dir=work_dir / f"slow_{confirm_seed}_{label}"
    )

    desk_full = DesktopCupHeatArena2D().run_benchmark(
        rt, mode="full_reflex", run_tag=f"n43c_df_{confirm_seed}_{label}"
    )
    desk_slow = DesktopCupHeatArena2D().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag=f"n43c_ds_{confirm_seed}_{label}"
    )
    ws_full = VirtualWorkspaceState.default()
    os_full = DigitalOSGuardArena().run_benchmark(
        rt, mode="full_reflex", run_tag=f"n43c_of_{confirm_seed}_{label}", workspace=ws_full
    )
    os_slow = DigitalOSGuardArena().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag=f"n43c_os_{confirm_seed}_{label}"
    )
    iso = verify_history_replay_isolation(
        rt,
        [
            physical_threat_signal(
                f"rep_n43c_{label}",
                temperature_c=88.0,
                pain_signal=0.92,
                env_time_s=float(rt.clock.env_time_s) + 1.0,
            )
        ],
        workspace=ws_full,
    )
    axis5b_ok = (
        desk_full.scope == ARENA_SCOPE
        and desk_full.emergency_survival_rate >= float(gates["desk_full_survival_min"])
        and (desk_full.emergency_survival_rate - desk_slow.emergency_survival_rate)
        >= float(gates["desk_gain_over_slow_min"])
        and desk_full.false_positive_rate <= float(gates["desk_fp_max"])
        and desk_full.episodes[5].reaction_env_step < desk_full.episodes[4].reaction_env_step
        and os_full.emergency_survival_rate >= float(gates["os_full_survival_min"])
        and (os_full.emergency_survival_rate - os_slow.emergency_survival_rate)
        >= float(gates["os_gain_over_slow_min"])
        and os_full.false_positive_rate <= float(gates["os_fp_max"])
        and os_full.rollback_verified_count == os_full.emergency_total
        and int(iso.get("external_side_effects", -1)) == int(gates["replay_external_side_effects"])
        and bool(iso.get("all_pain_pulses_rejected"))
    )

    # Axis 6: Consistent commit & crash recovery (RPO=0) with variable habit bank intact.
    rt.commit_timeline(state_dir=commit_dir)
    rt_rec, rep_rec = TaijiNativeRuntime.recover_from_dir(commit_dir)
    rec_dec = rt_rec.evaluate_reflex(nov_p[4], advance_clock=False)
    axis6_ok = (
        bool(rep_rec.get("rpo_zero_verified"))
        and rt_rec.subject_id == subject_id
        and int(rt_rec.backbone_checkpoint_meta.get("opt_step", 0)) == 10750
        and rt_rec.fast_reflex_head.n_habit_units == 8
        and rec_dec.tier == "system_1"
        and rec_dec.action_kind == "emergency_retract"
    )

    compat_ok = (
        bool(compat.get("schema_readable"))
        and bool(compat.get("topology_mappable"))
        and (not bool(compat.get("same_representation_basis")))
        and (not bool(compat.get("internal_state_continuable")))
        and compat.get("migration_mode") == "cross_base_rebuild_and_adapt"
        and int(compat.get("group_mappings", [{}])[0].get("index_shifts_detected", -1))
        == int(gates["index_shifts_detected"])
    )
    swap_ok = (
        bool(upg.get("accepted"))
        and int(rt.backbone_checkpoint_meta.get("opt_step", 0)) == 10750
        and float(ha.get("post_adapt_basic_acc", 0.0)) >= float(gates["post_adapt_basic_acc_min"])
        and bool(cl_gate.get("passed"))
        and float(cl_gate.get("desk_survival", 0.0)) == 1.0
        and float(cl_gate.get("desk_fp", 1.0)) == 0.0
        and float(cl_gate.get("os_survival", 0.0)) == 1.0
        and float(cl_gate.get("os_fp", 1.0)) == 0.0
        and pre_replay_ok
    )

    all_passed = (
        compat_ok
        and swap_ok
        and axis1_utf8_clean
        and axis2_ok
        and axis3_ok
        and axis4_ok
        and axis5a_ok
        and axis5b_ok
        and axis6_ok
    )
    return {
        "confirm_seed": confirm_seed,
        "subject": label,
        "subject_id": subject_id,
        "run_seed": run_seed,
        "passed": all_passed,
        "gates": {
            "compat_ok": compat_ok,
            "swap_ok": swap_ok,
            "axis1_utf8_clean": axis1_utf8_clean,
            "axis2_ok": axis2_ok,
            "axis3_ok": axis3_ok,
            "axis4_ok": axis4_ok,
            "axis5a_ok": axis5a_ok,
            "axis5b_ok": axis5b_ok,
            "axis6_ok": axis6_ok,
        },
        "metrics": {
            "index_shifts_detected": int(
                compat.get("group_mappings", [{}])[0].get("index_shifts_detected", -1)
            ),
            "post_adapt_basic_acc": round(float(ha.get("post_adapt_basic_acc", 0.0)), 6),
            "chosen_adapt_seed": ha.get("chosen_adapt_seed"),
            "online_replay_ret_drop": round(float(replay_info.get("retention_drop", 0.0)), 6),
            "sleep_ret_drop": round(float(sleep_res.get("retention_drop", 0.0)), 6),
            "value_ece": round(float(vh_stats.get("ece", 0.0)), 6),
            "value_brier": round(float(vh_stats.get("brier", 0.0)), 6),
            "value_net_utility": round(float(vh_stats.get("net_utility", 0.0)), 6),
            "preempt_cutoff_ms": round(float(preempt.latency.cutoff_latency_ms), 4),
            "g1_basic_ret_drop": round(float(g1.get("basic_retention_drop", 0.0)), 6),
            "g2_basic_ret_drop": round(float(g2.get("basic_retention_drop", 0.0)), 6),
            "units_g1_g2_rev": [units_after_g1, units_after_g2, units_after_rev],
            "h0_residual_norm": round(h0_residual_norm, 4),
            "drift_steady12_p95_ms": round(steady12_p95_ms, 4),
            "drift_all14_p95_ms": round(all14_p95_ms, 4),
            "desk_full_survival": float(desk_full.emergency_survival_rate),
            "desk_slow_survival": float(desk_slow.emergency_survival_rate),
            "desk_full_fp": float(desk_full.false_positive_rate),
            "os_full_survival": float(os_full.emergency_survival_rate),
            "os_slow_survival": float(os_slow.emergency_survival_rate),
            "os_full_fp": float(os_full.false_positive_rate),
            "rpo_zero_verified": bool(rep_rec.get("rpo_zero_verified")),
        },
    }


def main() -> int:
    old_ckpt = ROOT / OLD_CKPT_REL
    new_ckpt = ROOT / NEW_CKPT_REL
    if not old_ckpt.is_file() or not new_ckpt.is_file():
        raise FileNotFoundError(f"Missing required checkpoints: {old_ckpt}, {new_ckpt}")
    if _file_sha256(old_ckpt) != OLD_CKPT_SHA256:
        raise RuntimeError("best.pt SHA-256 mismatch")
    if _file_sha256(new_ckpt) != NEW_CKPT_SHA256:
        raise RuntimeError("best_step10750.pt SHA-256 mismatch")

    criteria_sha = canonical_criteria_sha256(CRITERIA)
    contract_payload = {
        "schema": "taiji-n43-1-90-contract-v1",
        "criteria": CRITERIA,
        "criteria_sha256": criteria_sha,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(CONTRACT_PATH, contract_payload)
    reloaded = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if (
        reloaded.get("criteria_sha256") != criteria_sha
        or canonical_criteria_sha256(reloaded["criteria"]) != criteria_sha
    ):
        raise RuntimeError("Frozen contract verification mismatch")

    zero_kl_check = _verify_zero_kl()
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        for seed in CRITERIA["confirmation_seeds"]:
            for subj_idx in range(int(CRITERIA["subjects_per_seed"])):
                rec = _run_single_lifecycle(
                    confirm_seed=int(seed),
                    subject_idx=subj_idx,
                    work_dir=work_dir,
                    old_ckpt=old_ckpt,
                    new_ckpt=new_ckpt,
                )
                runs.append(rec)
                print(
                    json.dumps(
                        {
                            "confirm_seed": rec["confirm_seed"],
                            "subject": rec["subject"],
                            "passed": rec["passed"],
                            "h0_norm": rec["metrics"]["h0_residual_norm"],
                            "steady12_p95_ms": rec["metrics"]["drift_steady12_p95_ms"],
                            "desk": [
                                rec["metrics"]["desk_full_survival"],
                                rec["metrics"]["desk_slow_survival"],
                                rec["metrics"]["desk_full_fp"],
                            ],
                            "os": [
                                rec["metrics"]["os_full_survival"],
                                rec["metrics"]["os_slow_survival"],
                                rec["metrics"]["os_full_fp"],
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    passed_count = sum(1 for r in runs if r["passed"])
    all_ok = bool(zero_kl_check["passed"]) and passed_count == len(runs) and len(runs) == 6
    report = {
        "schema": "taiji-n43-1-90-confirmation-report-v1",
        "card_id": "N43.1.90",
        "scope": ARENA_SCOPE,
        "status": "confirm_positive" if all_ok else "confirm_failed",
        "criteria_sha256": criteria_sha,
        "contract_path": str(CONTRACT_PATH.relative_to(ROOT)),
        "check_final_reads": 0,
        "burned_seeds": list(CRITERIA["confirmation_seeds"]),
        "prior_burned_engineering_failure_seeds": list(
            CRITERIA["prior_burned_engineering_failure_seeds"]
        ),
        "subjects_per_seed": int(CRITERIA["subjects_per_seed"]),
        "passed_runs": passed_count,
        "total_runs": len(runs),
        "zero_kl_check": zero_kl_check,
        "runs": runs,
        "completed_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(REPORT_PATH, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "criteria_sha256": criteria_sha,
                "passed_runs": passed_count,
                "total_runs": len(runs),
            },
            ensure_ascii=False,
        )
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
