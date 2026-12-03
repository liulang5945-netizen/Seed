"""Tests for N43.1.01 & N43.1.02: Zero-KL Habit Self-Growth, Group-0 Drift Immunity, and Closed-Loop Retention."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from seed import Seed
from taiji.fast_reflex import FastReflexHead
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_runtime import TaijiNativeRuntime, _score_retention_pairs
from taiji.reflex_arenas import (
    ARENA_SCOPE,
    DesktopCupHeatArena2D,
    DigitalOSGuardArena,
    VirtualWorkspaceState,
    build_dual_arena_training_examples,
)
from taiji.reflex_distillation import evaluate_reflex_examples
from taiji.reflex_system import digital_threat_signal, physical_threat_signal


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(float(q) * len(ordered))))
    return float(ordered[idx])


def test_zero_kl_neutral_habit_growth_and_structural_retirement(tmp_path: Path) -> None:
    # Verify D-20261203-698: zero F.kl_div / teacher distillation calls in reflex & upgrade modules.
    for mod_path in (
        Path("taiji/fast_reflex.py"),
        Path("taiji/reflex_distillation.py"),
        Path("taiji/base_upgrade.py"),
        Path("taiji/native_runtime.py"),
    ):
        src = mod_path.read_text(encoding="utf-8")
        assert "F.kl_div" not in src
        assert "teacher_probs" not in src

    # Exact neutral habit-unit birth: 0.0 logit delta anywhere before training.
    torch.manual_seed(4310)
    head = FastReflexHead(d_model=64)
    h0 = torch.randn((8, 64))
    loc = torch.randn((8, 64))
    aux = torch.randn((8, 14))
    with torch.no_grad():
        pre_logits = head(h0, loc, aux).clone()
        birth = head.grow_habit_units_neutral_(8, pattern_key="k_zero", seed=4310)
        post_logits = head(h0, loc, aux)
    assert birth["added"] == 8
    assert head.n_habit_units == 8
    assert float((post_logits - pre_logits).abs().max().item()) == 0.0

    # Structural habit growth for two patterns -> revoke one -> retire/recycle preserves the other + basic reflexes.
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "growth_tiny",
        subject_id="subj-n43-growth",
    )
    basic_ex = build_dual_arena_training_examples()
    train_res = rt.train_system1_reflex(basic_ex, epochs=120, lr=6e-3, seed=4310)
    assert train_res["train_accuracy"] >= 0.98
    assert rt.fast_reflex_head.n_habit_units == 0

    phys_nov = [
        physical_threat_signal(
            f"tiny_elec_{i}",
            temperature_c=34.0 + 0.6 * i,
            current_a=10.5 + 0.4 * i,
            force_n=2.4,
            pain_signal=0.03,
            tilt_rad=0.02,
            velocity_mps=0.15,
            proximity_m=0.12,
            contact=True,
            env_time_s=2.0 + 0.1 * i,
        )
        for i in range(6)
    ]
    dig_nov = [
        digital_threat_signal(
            f"tiny_exfil_{i}",
            command_text="python -m dump_secrets -q",
            resource_overload_ratio=0.42 + 0.01 * i,
            loop_iterations=2400 + 150 * i,
            pain_signal=0.14 + 0.008 * i,
            env_time_s=4.0 + 0.1 * i,
        )
        for i in range(6)
    ]
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=phys_nov[i],
            recommended_action="emergency_retract",
            source_id="src_bad_habit",
            pattern_key="pat_phys_elec",
        )
    g1 = rt.sleep_grow_reflex_habits(min_verified_occurrences=3, epochs=120, lr=7e-3, seed=4310)
    assert g1["accepted"] is True
    assert len(g1["grown_unit_ids"]) == 8
    assert rt.fast_reflex_head.n_habit_units == 8
    assert rt.evaluate_reflex(phys_nov[4], advance_clock=False).tier == "system_1"

    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=dig_nov[i],
            recommended_action="block_and_quarantine",
            source_id="src_good_habit",
            pattern_key="pat_dig_exfil",
        )
    g2 = rt.sleep_grow_reflex_habits(min_verified_occurrences=3, epochs=120, lr=7e-3, seed=4310)
    assert g2["accepted"] is True
    assert rt.fast_reflex_head.n_habit_units == 16
    assert rt.evaluate_reflex(dig_nov[4], advance_clock=False).tier == "system_1"

    # Persistence roundtrip preserves variable-size grown habit units cleanly.
    rt.commit_timeline(state_dir=tmp_path / "growth_tiny")
    rt_loaded, rep_rec = TaijiNativeRuntime.recover_from_dir(tmp_path / "growth_tiny")
    assert rep_rec["rpo_zero_verified"] is True
    assert rt_loaded.fast_reflex_head.n_habit_units == 16
    assert (
        rt_loaded.evaluate_reflex(dig_nov[4], advance_clock=False).action_kind
        == "block_and_quarantine"
    )

    # Revoke `src_bad_habit`: structurally retires & recycles `pat_phys_elec`, keeps `pat_dig_exfil`.
    rev = rt.revoke_experience_source("src_bad_habit", reason="faulty_sensor")
    rd = rev["reflex_distillation_revocation"]
    assert rd["head_rolled_back"] is True
    assert len(rd["retired_habit_unit_ids"]) == 8
    assert rd["redistilled_accepted"] is True
    assert rd["redistilled_patterns"] == ["pat_dig_exfil"]
    assert rt.fast_reflex_head.n_habit_units == 8
    assert rt.evaluate_reflex(phys_nov[4], advance_clock=False).tier == "system_2"
    good_dec = rt.evaluate_reflex(dig_nov[4], advance_clock=False)
    assert good_dec.tier == "system_1"
    assert good_dec.action_kind == "block_and_quarantine"
    acc_post, _ = evaluate_reflex_examples(rt, basic_ex)
    assert acc_post >= 0.98


def test_n43_1_01_group0_drift_immunity_daytime_text_and_12_consecutive_ticks(
    tmp_path: Path,
) -> None:
    ckpt_10750 = Path("data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt")
    if not ckpt_10750.exists():
        pytest.skip("Required cloud step=10750 checkpoint not found")

    torch.manual_seed(4311)
    rt = Seed.open_native_runtime(
        ckpt_10750,
        state_dir=tmp_path / "drift_live",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n43-drift",
    )
    ret_pairs = [
        ("中华人民共和国的首都是", "北京。"),
        ("太阳每天从东方升起，给大地带来", "光明和温暖。"),
    ]
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    ret_before = _score_retention_pairs(rt.backbone, ret_pairs)

    tr = rt.train_system1_reflex(
        build_dual_arena_training_examples(), epochs=220, lr=6e-3, weight_decay=2e-3, seed=4311
    )
    assert tr["train_accuracy"] >= 0.98

    nov_p = [
        physical_threat_signal(
            f"n43_elec_{i}",
            temperature_c=34.0 + 0.6 * i,
            current_a=10.5 + 0.4 * i,
            force_n=2.4,
            pain_signal=0.03,
            tilt_rad=0.02,
            velocity_mps=0.15,
            proximity_m=0.12,
            contact=True,
            env_time_s=2.0 + 0.2 * i,
        )
        for i in range(6)
    ]
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=nov_p[i],
            trigger_signal=physical_threat_signal(
                f"n43_trig_{i}", temperature_c=78.0, current_a=17.0, pain_signal=0.9, env_time_s=3.5
            ),
            recommended_action="emergency_retract",
            source_id=f"src_n43_{i}",
            pattern_key="n43_elec_therm",
        )
    gr = rt.sleep_grow_reflex_habits(min_verified_occurrences=3, epochs=200, seed=4311)
    assert gr["accepted"] is True
    assert gr["basic_retention_drop"] == 0.0

    # Inject substantial daytime Chinese dialogue residual WITHOUT resetting subject_state!
    rt.observe_and_respond(
        "今天天气晴朗，实验室内设备正常运转，我们继续记录长段中文观察结果以及安全操作流程说明。",
        max_new_bytes=24,
        temperature=0.35,
    )
    h0_residual_norm = float(rt.subject_state.h_states[0].norm().item())
    assert h0_residual_norm > 1.0

    # Warm kernels lightly on a separate clone first, then test 14 consecutive ticks WITHOUT reset.
    assert rt.backbone.working_attn is not None
    wa_calls, dec_calls = [0], [0]
    hw = rt.backbone.working_attn.register_forward_pre_hook(
        lambda _m, _i: wa_calls.__setitem__(0, wa_calls[0] + 1)
    )
    hd = rt.backbone.byte_out.register_forward_pre_hook(
        lambda _m, _i: dec_calls.__setitem__(0, dec_calls[0] + 1)
    )
    try:
        lats: list[float] = []
        for k in range(14):
            dec = rt.evaluate_reflex(nov_p[3 + (k % 3)], advance_clock=False)
            assert dec.tier == "system_1" and dec.action_kind == "emergency_retract"
            if k >= 2:
                lats.append(float(dec.latency.e2e_latency_ms))
        assert wa_calls[0] == 0 and dec_calls[0] == 0
    finally:
        hw.remove()
        hd.remove()
    assert _percentile(lats, 0.95) < 5.0

    # WITHOUT resetting back to clean init state, run both simulation arenas under rolling residual!
    snap_ckpt = tmp_path / "post_drift_snap.pt"
    rt.save(snap_ckpt)
    rt_slow = TaijiNativeRuntime.load(snap_ckpt, state_dir=tmp_path / "drift_slow")

    desk_full = DesktopCupHeatArena2D().run_benchmark(rt, mode="full_reflex", run_tag="n43_df")
    desk_slow = DesktopCupHeatArena2D().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag="n43_ds"
    )
    assert desk_full.scope == ARENA_SCOPE
    assert desk_full.emergency_survival_rate == 1.0
    assert desk_slow.emergency_survival_rate == 0.0
    assert desk_full.false_positive_rate == 0.0
    assert desk_full.episodes[5].reaction_env_step < desk_full.episodes[4].reaction_env_step

    os_full = DigitalOSGuardArena().run_benchmark(
        rt, mode="full_reflex", run_tag="n43_of", workspace=VirtualWorkspaceState.default()
    )
    os_slow = DigitalOSGuardArena().run_benchmark(
        rt_slow, mode="slow_system2_only", run_tag="n43_os"
    )
    assert os_full.emergency_survival_rate == 1.0
    assert os_slow.emergency_survival_rate == 0.0
    assert os_full.false_positive_rate == 0.0
    assert os_full.rollback_verified_count == os_full.emergency_total

    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)
    ret_after = _score_retention_pairs(rt.backbone, ret_pairs)
    assert max(0.0, ret_before - ret_after) == 0.0


def test_n43_1_02_closed_loop_gate_and_5seed_robustness_step3750_to_10750(
    tmp_path: Path,
) -> None:
    ckpt_3750 = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    ckpt_10750 = Path("data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt")
    if not ckpt_3750.exists() or not ckpt_10750.exists():
        pytest.skip("Required N38 checkpoints (best.pt / best_step10750.pt) not found")

    # 1. Poison cool-cup habit growth must fail closed-loop / retention gate cleanly & roll back.
    rt_poison = Seed.open_native_runtime(
        ckpt_10750, state_dir=tmp_path / "poison_rt", subject_id="subj-n43-poison"
    )
    rt_poison.train_system1_reflex(
        build_dual_arena_training_examples(), epochs=180, lr=6e-3, seed=4312
    )
    for i in range(3):
        rt_poison.attribute_reflex_episode(
            precursor_signal=physical_threat_signal(
                f"poison_{i}",
                temperature_c=25.0 + 0.5 * i,
                force_n=2.0,
                pain_signal=0.01,
                tilt_rad=0.02,
                velocity_mps=0.12,
                proximity_m=0.08,
                contact=True,
                env_time_s=1.0 + 0.1 * i,
            ),
            recommended_action="emergency_retract",
            source_id=f"src_poison_{i}",
            pattern_key="poison_cool_cup",
        )
    pre_units = rt_poison.fast_reflex_head.n_habit_units
    rb = rt_poison.sleep_grow_reflex_habits(
        min_verified_occurrences=3,
        epochs=90,
        lr=1.5e-2,
        anchor_ce_weight=0.0,
        novel_weight=3.0,
        max_retention_drop=0.02,
        seed=4312,
    )
    assert rb["accepted"] is False
    assert rb["rolled_back"] is True
    assert rt_poison.fast_reflex_head.n_habit_units == pre_units

    # 2. Five independent seeds with FIXED hyperparameters must ALL pass >=0.95 acc + closed-loop gates.
    seeds = (421, 1001, 2026, 4213, 9999)
    for s in seeds:
        torch.manual_seed(s)
        rt = Seed.open_native_runtime(
            ckpt_3750,
            state_dir=tmp_path / f"seed_{s}",
            growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
            subject_id=f"subj-n43-seed-{s}",
        )
        rt.train_system1_reflex(
            build_dual_arena_training_examples(),
            epochs=200,
            lr=6e-3,
            weight_decay=2e-3,
            seed=s,
        )
        upg = rt.hot_swap_backbone_checkpoint(
            ckpt_10750,
            adapt_reflex_head=True,
            reflex_epochs=200,
            reflex_lr=6e-3,
            reflex_seed=s,
        )
        assert upg["accepted"] is True
        ha: dict[str, Any] = upg["head_adaptation"]
        assert ha["post_adapt_basic_acc"] >= 0.95
        assert ha["closed_loop_gate"]["passed"] is True
        assert ha["closed_loop_gate"]["desk_survival"] == 1.0
        assert ha["closed_loop_gate"]["desk_fp"] == 0.0
        assert ha["closed_loop_gate"]["os_survival"] == 1.0
        assert ha["closed_loop_gate"]["os_fp"] == 0.0
