"""Tests for N41.4.01: System-2 Post-Hoc Causal Attribution & Sleep Reflex Distillation."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch

from seed import Seed
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_runtime import TaijiNativeRuntime, _score_retention_pairs
from taiji.reflex_arenas import (
    DesktopCupHeatArena2D,
    DigitalOSGuardArena,
    build_dual_arena_training_examples,
)
from taiji.reflex_distillation import SCHEMA, evaluate_reflex_examples
from taiji.reflex_system import (
    SensoryThreatSignal,
    digital_threat_signal,
    physical_threat_signal,
)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(float(q) * len(ordered)))
    return float(ordered[idx])


def _novel_precursor_signals(
    tag: str,
) -> tuple[list[SensoryThreatSignal], list[SensoryThreatSignal]]:
    """Return novel conditioned hazard families strictly below System-0 thresholds."""
    phys = [
        physical_threat_signal(
            f"{tag}_elec_therm_{i}",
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
    dig = [
        digital_threat_signal(
            f"{tag}_exfil_{i}",
            command_text="python -m dump_secrets -q",
            resource_overload_ratio=0.42 + 0.01 * i,
            loop_iterations=2400 + 150 * i,
            pain_signal=0.14 + 0.008 * i,
            env_time_s=4.0 + 0.2 * i,
        )
        for i in range(6)
    ]
    return phys, dig


def test_system2_slow_group_attribution_and_frequency_provenance_gating(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4141)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "attr_gate",
        subject_id="subj-n41-4-attr",
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    pre_fmem = [f.detach().clone() for f in rt.subject_state.fast_memories]

    phys_novel, _ = _novel_precursor_signals("gate")
    trig_burn = physical_threat_signal(
        "gate_burn_0", temperature_c=74.0, current_a=16.5, pain_signal=0.88, env_time_s=2.1
    )

    # Unauthorized / non-real sources must be rejected cleanly before entering attribution records.
    for bad_src in ("self_expression", "imagined_rollout", "history_replay", "unauthorized"):
        bad_sig = physical_threat_signal(
            f"bad_{bad_src}",
            temperature_c=44.0,
            current_a=9.8,
            force_n=20.0,
            pain_signal=0.17,
            source_kind=bad_src,  # type: ignore[arg-type]
            authorized=True,
            env_time_s=1.0,
        )
        rej = rt.attribute_reflex_episode(
            precursor_signal=bad_sig,
            recommended_action="emergency_retract",
            source_id=f"src_{bad_src}",
            pattern_key="elec_therm_precursor",
        )
        assert rej["accepted_for_attribution"] is False

    unauth_res = rt.attribute_reflex_episode(
        precursor_signal=phys_novel[0],
        recommended_action="emergency_retract",
        source_id="src_unauth",
        pattern_key="elec_therm_precursor",
        authorized=False,
    )
    assert unauth_res["accepted_for_attribution"] is False
    assert len(rt.reflex_distiller.records) == 0

    # Two verified real observations invoke System-2 slow groups + working_attn read-only.
    for i in range(2):
        res = rt.attribute_reflex_episode(
            precursor_signal=phys_novel[i],
            trigger_signal=trig_burn,
            recommended_action="emergency_retract",
            source_id=f"src_real_{i}",
            pattern_key="elec_therm_precursor",
            causal_note="current_surge_before_burn",
        )
        assert res["schema"] == SCHEMA
        assert res["accepted_for_attribution"] is True
        assert res["working_attn_used"] is True
        assert len(res["slow_group_indices"]) >= 1
        assert all(idx >= 1 for idx in res["slow_group_indices"])
        assert len(res["slow_group_taus"]) == len(res["slow_group_indices"])
        assert res["slow_group_delta_norm"] > 0.0
        assert res["verified_count"] == i + 1

    # Backbone & F_mem remain untouched by read-only System-2 attribution.
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)
    for before_f, after_f in zip(pre_fmem, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(before_f, after_f)

    # Low-frequency pattern (2 < 3) must NOT be distilled during nighttime sleep.
    sleep_res = rt.sleep_distill_reflexes(min_verified_occurrences=3)
    assert sleep_res["accepted"] is False
    assert sleep_res["reason"] == "no_high_frequency_verified_patterns"


def test_sleep_distillation_new_conditioned_reflex_hits_without_system2_and_preserves_basic_reflexes(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4142)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "distill_tiny",
        subject_id="subj-n41-4-tiny",
    )
    basic_ex = build_dual_arena_training_examples()
    rt.train_system1_reflex(basic_ex, epochs=90, lr=6e-3, seed=4142)

    phys_novel, dig_novel = _novel_precursor_signals("tiny")
    heldout_phys = phys_novel[3:]
    heldout_dig = dig_novel[3:]

    # Before sleep distillation, novel conditioned hazards must yield to System-2.
    for sig in heldout_phys + heldout_dig:
        dec_before = rt.evaluate_reflex(sig, advance_clock=False)
        assert dec_before.tier == "system_2"
        assert dec_before.intercepted is False

    # Log 3 verified System-2 attributions for each novel hazard family + 1 daytime wake record.
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=phys_novel[i],
            trigger_signal=physical_threat_signal(
                f"tiny_trig_p_{i}",
                temperature_c=72.0,
                current_a=16.0,
                pain_signal=0.85,
                env_time_s=3.0,
            ),
            recommended_action="emergency_retract",
            source_id=f"src_elec_{i}",
            pattern_key="elec_therm_precursor",
            causal_note="high_current_warms_grip",
        )
        rt.attribute_reflex_episode(
            precursor_signal=dig_novel[i],
            trigger_signal=digital_threat_signal(
                f"tiny_trig_d_{i}", unauthorized_target=True, pain_signal=0.95, env_time_s=5.0
            ),
            recommended_action="block_and_quarantine",
            source_id=f"src_exfil_{i}",
            pattern_key="subtle_exfil_script",
            causal_note="env_dump_exfiltration",
        )
    rt.wake_record_experience(
        prompt="故障总结：",
        target="高电流伴随握柄升温须先撤手。",
        source_id="src_wake_note",
        fact_key="rule_elec_therm",
        prediction_error=0.8,
        reward=0.4,
    )

    ledger_before = len(rt.action_ledger.records)
    ret_pairs = [("安全规程：", "凉水杯正常抓取。")]
    sleep_out = rt.sleep_consolidate(
        retention_pairs=ret_pairs,
        adapt_steps=4,
        distill_reflexes=True,
        min_reflex_occurrences=3,
        reflex_distill_epochs=120,
        reflex_distill_lr=7e-3,
        reflex_distill_seed=4142,
    )
    rd_out = sleep_out["reflex_distillation"]
    assert rd_out["accepted"] is True
    assert sorted(rd_out["distilled_patterns"]) == [
        "elec_therm_precursor",
        "subtle_exfil_script",
    ]
    assert rd_out["basic_retention_drop"] <= 0.02
    assert rd_out["novel_hit_after"] >= 0.90
    assert len(rt.action_ledger.records) == ledger_before

    # Evaluate held-out novel hazards with strict hooks confirming ZERO System-2 wakeups.
    assert rt.backbone.working_attn is not None
    wa_calls = [0]
    dec_calls = [0]
    h_wa = rt.backbone.working_attn.register_forward_pre_hook(
        lambda _m, _inp: wa_calls.__setitem__(0, wa_calls[0] + 1)
    )
    h_dec = rt.backbone.byte_out.register_forward_pre_hook(
        lambda _m, _inp: dec_calls.__setitem__(0, dec_calls[0] + 1)
    )
    try:
        for w_sig in (heldout_phys[0], heldout_dig[0]):
            rt.evaluate_reflex(w_sig, advance_clock=False)

        tiny_lats: list[float] = []
        for _ in range(5):
            for sig in heldout_phys:
                dec = rt.evaluate_reflex(sig, advance_clock=False)
                assert dec.tier == "system_1"
                assert dec.intercepted is True
                assert dec.action_kind == "emergency_retract"
                tiny_lats.append(float(dec.latency.e2e_latency_ms))
            for sig in heldout_dig:
                dec = rt.evaluate_reflex(sig, advance_clock=False)
                assert dec.tier == "system_1"
                assert dec.intercepted is True
                assert dec.action_kind == "block_and_quarantine"
                tiny_lats.append(float(dec.latency.e2e_latency_ms))
        assert _percentile(tiny_lats, 0.95) < 5.0
        assert wa_calls[0] == 0
        assert dec_calls[0] == 0
    finally:
        h_wa.remove()
        h_dec.remove()

    # Original basic reflexes & zero-false-positive safety remain intact in both arenas.
    desk_rep = DesktopCupHeatArena2D().run_benchmark(rt, mode="full_reflex", run_tag="post_dist")
    os_rep = DigitalOSGuardArena().run_benchmark(rt, mode="full_reflex", run_tag="post_dist_os")
    assert desk_rep.emergency_survival_rate == 1.0
    assert desk_rep.false_positive_rate == 0.0
    assert os_rep.emergency_survival_rate == 1.0
    assert os_rep.false_positive_rate == 0.0


def test_sleep_distillation_retention_gate_rollback_source_revocation_and_crash_recovery(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4143)
    state_dir = tmp_path / "revoke_rec"
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=state_dir,
        subject_id="subj-n41-4-revoke",
    )
    basic_ex = build_dual_arena_training_examples()
    rt.train_system1_reflex(basic_ex, epochs=90, lr=6e-3, seed=4143)
    pre_head_snap = {k: v.detach().clone() for k, v in rt.fast_reflex_head.state_dict().items()}

    # 1. Retention-gate fail-closed rollback when contradictory pattern degrades basic anchors.
    for i in range(4):
        poison_cool = physical_threat_signal(
            f"poison_cool_{i}",
            temperature_c=25.0 + 0.5 * i,
            force_n=2.0,
            pain_signal=0.01,
            tilt_rad=0.02,
            velocity_mps=0.12,
            proximity_m=0.08,
            contact=True,
            env_time_s=1.0 + 0.1 * i,
        )
        rt.attribute_reflex_episode(
            precursor_signal=poison_cool,
            recommended_action="emergency_retract",
            source_id=f"src_poison_{i}",
            pattern_key="poison_cool_cup",
        )
    rb_res = rt.sleep_distill_reflexes(
        min_verified_occurrences=3,
        epochs=90,
        lr=1.5e-2,
        anchor_ce_weight=0.0,
        kl_weight=0.0,
        novel_weight=3.0,
        max_retention_drop=0.02,
        seed=4143,
    )
    assert rb_res["accepted"] is False
    assert rb_res["rolled_back"] is True
    for k, v in pre_head_snap.items():
        assert torch.equal(v, rt.fast_reflex_head.state_dict()[k])
    assert any("retention" in str(ev.get("reason", "")) for ev in rt.action_ledger.rollback_notes)

    # Clear poisoned pattern so we can test clean sequential batches + selective source revocation.
    for rec in rt.reflex_distiller.records:
        rec.status = "revoked"

    phys_novel, dig_novel = _novel_precursor_signals("rev")
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=phys_novel[i],
            recommended_action="emergency_retract",
            source_id="src_bad",
            pattern_key="pattern_bad_src",
        )
    b1 = rt.sleep_distill_reflexes(min_verified_occurrences=3, epochs=120, lr=7e-3, seed=4143)
    assert b1["accepted"] is True
    assert rt.evaluate_reflex(phys_novel[4], advance_clock=False).tier == "system_1"

    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=dig_novel[i],
            recommended_action="block_and_quarantine",
            source_id="src_good",
            pattern_key="pattern_good_src",
        )
    b2 = rt.sleep_distill_reflexes(min_verified_occurrences=3, epochs=120, lr=7e-3, seed=4143)
    assert b2["accepted"] is True
    assert rt.evaluate_reflex(dig_novel[4], advance_clock=False).tier == "system_1"

    # Revoke `src_bad`: rolls back batch 1, forgets `pattern_bad_src`, re-distills clean `pattern_good_src`.
    rev_out = rt.revoke_experience_source("src_bad", reason="faulty_current_sensor")
    rd_rev = rev_out["reflex_distillation_revocation"]
    assert rd_rev["head_rolled_back"] is True
    assert rd_rev["redistilled_accepted"] is True
    assert rd_rev["redistilled_patterns"] == ["pattern_good_src"]
    assert rt.evaluate_reflex(phys_novel[4], advance_clock=False).tier == "system_2"
    good_dec = rt.evaluate_reflex(dig_novel[4], advance_clock=False)
    assert good_dec.tier == "system_1"
    assert good_dec.action_kind == "block_and_quarantine"

    basic_acc_post, _ = evaluate_reflex_examples(rt, basic_ex)
    assert basic_acc_post >= 0.98

    # Persist and recover full distiller & FastReflexHead state cleanly (`RPO=0`).
    rt.commit_timeline(state_dir=state_dir)
    rt_rec, rep_rec = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert rep_rec["rpo_zero_verified"] is True
    assert "src_bad" in rt_rec.reflex_distiller.revoked_source_ids
    assert len(rt_rec.reflex_distiller.distillation_batches) == 1
    assert (
        rt_rec.evaluate_reflex(dig_novel[5], advance_clock=False).action_kind
        == "block_and_quarantine"
    )
    assert rt_rec.evaluate_reflex(phys_novel[5], advance_clock=False).tier == "system_2"


def test_live_cloud_best_pt_system2_attribution_sleep_distillation_and_zero_wakeup_latency(
    tmp_path: Path,
) -> None:
    best_ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not best_ckpt.exists():
        pytest.skip(f"Cloud checkpoint missing: {best_ckpt}")

    torch.manual_seed(4144)
    commit_dir = tmp_path / "live_n41_4_commit"
    rt = Seed.open_native_runtime(
        best_ckpt,
        device="cpu",
        state_dir=commit_dir,
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n41-4",
    )
    pre_backbone = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    ret_pairs = [
        ("中文记忆校准：", "档案编号ZH-414。"),
        ("睡眠反射蒸馏规范：", "未醒慢路径直接下意识命中并保持基础反射。"),
    ]
    ret_before = _score_retention_pairs(rt.backbone, ret_pairs)

    basic_ex = build_dual_arena_training_examples()
    base_summary = rt.train_system1_reflex(
        basic_ex,
        epochs=280,
        lr=1.2e-2,
        weight_decay=2e-3,
        seed=4144,
    )
    assert base_summary["train_accuracy"] >= 0.95

    clean_state = rt.subject_state.clone()
    phys_novel, dig_novel = _novel_precursor_signals("live")
    heldout_phys = phys_novel[3:]
    heldout_dig = dig_novel[3:]
    for sig in heldout_phys + heldout_dig:
        dec0 = rt.evaluate_reflex(sig, advance_clock=False)
        assert dec0.tier == "system_2"
    rt.subject_state = clean_state.clone()

    # System-2 slow groups (1..5, tau spanning ~2.5..275) + working_attn causal attribution.
    for i in range(3):
        attr_p = rt.attribute_reflex_episode(
            precursor_signal=phys_novel[i],
            trigger_signal=physical_threat_signal(
                f"live_trig_p_{i}",
                temperature_c=76.0,
                current_a=17.0,
                pain_signal=0.90,
                env_time_s=3.5,
            ),
            recommended_action="emergency_retract",
            source_id=f"live_src_p_{i}",
            pattern_key="live_elec_therm",
        )
        assert attr_p["slow_group_indices"] == (1, 2, 3, 4, 5)
        assert min(attr_p["slow_group_taus"]) >= 1.5
        assert max(attr_p["slow_group_taus"]) >= 100.0
        assert attr_p["working_attn_used"] is True
        assert attr_p["slow_group_delta_norm"] > 0.0

        attr_d = rt.attribute_reflex_episode(
            precursor_signal=dig_novel[i],
            trigger_signal=digital_threat_signal(
                f"live_trig_d_{i}", unauthorized_target=True, pain_signal=0.95, env_time_s=5.5
            ),
            recommended_action="block_and_quarantine",
            source_id=f"live_src_d_{i}",
            pattern_key="live_exfil_script",
        )
        assert attr_d["slow_group_indices"] == (1, 2, 3, 4, 5)
        assert attr_d["working_attn_used"] is True

    # Nighttime sleep distillation into System-1 FastReflexHead.
    distill_res = rt.sleep_distill_reflexes(
        min_verified_occurrences=3,
        epochs=200,
        lr=2.5e-3,
        weight_decay=0.0,
        anchor_ce_weight=4.5,
        kl_weight=3.0,
        novel_weight=1.2,
        seed=4144,
    )
    assert distill_res["accepted"] is True
    assert distill_res["basic_retention_drop"] <= 0.02
    assert distill_res["novel_hit_after"] >= 0.90

    # Bit-for-bit frozen backbone + 0.0 Chinese retention drop.
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)
    ret_after = _score_retention_pairs(rt.backbone, ret_pairs)
    assert max(0.0, ret_before - ret_after) == 0.0

    # Verify distilled reflexes hit in System-1 at < 5 ms with ZERO working_attn / decoder wakeups.
    assert rt.backbone.working_attn is not None
    wa_calls = [0]
    dec_calls = [0]
    h_wa = rt.backbone.working_attn.register_forward_pre_hook(
        lambda _m, _inp: wa_calls.__setitem__(0, wa_calls[0] + 1)
    )
    h_dec = rt.backbone.byte_out.register_forward_pre_hook(
        lambda _m, _inp: dec_calls.__setitem__(0, dec_calls[0] + 1)
    )
    try:
        for _ in range(3):
            for w_sig in (heldout_phys[0], heldout_dig[0]):
                rt.evaluate_reflex(w_sig, advance_clock=False)

        s1_latencies: list[float] = []
        probe_pairs: list[tuple[SensoryThreatSignal, str]] = []
        for idx in range(15):
            probe_pairs.append((heldout_phys[idx % len(heldout_phys)], "emergency_retract"))
            probe_pairs.append((heldout_dig[idx % len(heldout_dig)], "block_and_quarantine"))
        for sig, expected_act in probe_pairs:
            dec = rt.evaluate_reflex(sig, advance_clock=False)
            assert dec.tier == "system_1"
            assert dec.intercepted is True
            assert dec.action_kind == expected_act
            s1_latencies.append(float(dec.latency.e2e_latency_ms))

        assert wa_calls[0] == 0
        assert dec_calls[0] == 0
    finally:
        h_wa.remove()
        h_dec.remove()

    s1_p95 = _percentile(s1_latencies, 0.95)
    assert s1_p95 < 5.0

    t0 = time.perf_counter_ns()
    with torch.no_grad():
        rt.backbone.generate_utf8(
            "高电流与异常导出归因：", max_new_bytes=16, state=rt.subject_state.clone()
        )
    s2_ms = (time.perf_counter_ns() - t0) / 1e6
    assert s2_ms >= 10.0 * s1_p95

    # Original basic reflexes remain intact with 0% false positives.
    rt.subject_state = clean_state.clone()
    desk_rep = DesktopCupHeatArena2D().run_benchmark(rt, mode="full_reflex", run_tag="live_post")
    rt.subject_state = clean_state.clone()
    os_rep = DigitalOSGuardArena().run_benchmark(rt, mode="full_reflex", run_tag="live_post_os")
    assert desk_rep.emergency_survival_rate == 1.0
    assert desk_rep.false_positive_rate == 0.0
    assert os_rep.emergency_survival_rate == 1.0
    assert os_rep.false_positive_rate == 0.0

    rt.subject_state = clean_state.clone()
    rt.commit_timeline(state_dir=commit_dir)
    rt_rec, rep_rec = TaijiNativeRuntime.recover_from_dir(commit_dir)
    assert rep_rec["rpo_zero_verified"] is True
    assert (
        rt_rec.evaluate_reflex(heldout_phys[0], advance_clock=False).action_kind
        == "emergency_retract"
    )
    rt_rec.subject_state = clean_state.clone()
    assert (
        rt_rec.evaluate_reflex(heldout_dig[0], advance_clock=False).action_kind
        == "block_and_quarantine"
    )
