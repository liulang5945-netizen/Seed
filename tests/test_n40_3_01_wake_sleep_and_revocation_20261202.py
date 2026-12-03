"""Tests for N40.3.01: Wake-Sleep Consolidation, Fact Superseding & Source Revocation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from seed import Seed
from taiji.development_learning import LearningPermissionPolicy
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_runtime import TaijiNativeRuntime
from taiji.wake_sleep import WakeSleepConsolidator, _score_pairs_cold


def _is_medium(name: str) -> bool:
    return any(m in name for m in ("psi_u", "psi_v", "fast_", "byte_fast", "copy_head"))


def test_wake_sleep_consolidation_long_term_retention_and_fmem_release(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4031)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_ws",
        subject_id="subj-n40-3-ws",
    )
    pre_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    slow_names = [k for k in pre_params if not _is_medium(k)]

    # Non-real / unauthorized inputs must never enter wake memory or F_mem.
    rej_imag = rt.wake_record_experience(
        prompt="虚构测试：",
        target="不应写入快记忆。",
        source_id="src_imag",
        source_kind="imagined_rollout",
        authorized=True,
    )
    assert rej_imag["accepted_for_memory"] is False

    rej_unauth = rt.wake_record_experience(
        prompt="未授权测试：",
        target="不应写入快记忆。",
        source_id="src_unauth",
        source_kind="real_observation",
        authorized=False,
    )
    assert rej_unauth["accepted_for_memory"] is False
    assert rt.active_experience_texts() == []

    # Daytime wake intake writes only F_mem/state and ledger; ALL weights stay frozen.
    r1 = rt.wake_record_experience(
        prompt="昼间实验档案：",
        target="样本K88温度保持稳定。",
        source_id="src_day_1",
        fact_key="sample_k88",
        reward=0.8,
        prediction_error=0.9,
    )
    r2 = rt.wake_record_experience(
        prompt="昼间传感校验：",
        target="压力阀位B处于闭合。",
        source_id="src_day_2",
        fact_key="valve_b",
        reward=0.6,
        prediction_error=0.7,
    )
    assert r1["accepted_for_memory"] is True
    assert r2["accepted_for_memory"] is True
    assert rt.drives.fast_memory_saturation > 0.0
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_params[name], p), f"Wake phase mutated weight {name}!"

    day_pairs = [
        ("昼间实验档案：", "样本K88温度保持稳定。"),
        ("昼间传感校验：", "压力阀位B处于闭合。"),
    ]
    retention_pairs = [
        ("今天天气晴朗，", "适合户外活动。"),
        ("自然语言处理中，", "上下文关联重要。"),
    ]
    cold_before = _score_pairs_cold(rt.backbone, day_pairs)

    sleep_res = rt.sleep_consolidate(
        retention_pairs=retention_pairs,
        adapt_lr=3e-3,
        adapt_steps=18,
        fmem_decay=0.15,
        sleep_env_s=25.0,
        run_shadow_recycle=True,
    )
    assert sleep_res["accepted"] is True
    assert sleep_res["cold_gain"] >= 0.10
    assert sleep_res["retention_drop"] <= 0.02
    assert sleep_res["fmem_sat_after"] < 0.30 * sleep_res["fmem_sat_before"]
    assert sleep_res["shadow_recycle"] is not None

    cold_after = _score_pairs_cold(rt.backbone, day_pairs)
    assert (cold_after - cold_before) >= 0.10

    post_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    for name in slow_names:
        assert torch.equal(pre_params[name], post_params[name])

    ckpt = tmp_path / "ws_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_ws")
    assert rt2.active_experience_texts() == rt.active_experience_texts()
    assert len(rt2.wake_sleep.consolidation_batches) == 1


def test_fact_superseding_and_source_revocation_exact_rebuild_vs_degraded(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4032)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_rev",
        subject_id="subj-n40-3-rev",
    )

    # Record an external action first to verify revocation preserves world action history.
    act_res = rt.propose_and_execute_action(
        "act_keep_hist",
        idempotency_key="idem_keep",
        intent_digest="dig_keep",
        executor_fn=lambda: {"receipt_id": "rc_keep", "authorized": True, "ok": True},
        reward=0.2,
    )
    assert act_res["state"] == "settled"

    # 1. Fact superseding: newer fact supersedes old active fact for the same fact_key.
    rt.wake_record_experience(
        prompt="闸门密码查询：",
        target="旧密码111。",
        source_id="ops_v1",
        fact_key="gate_code",
    )
    sup_res = rt.wake_record_experience(
        prompt="闸门密码查询：",
        target="新密码999。",
        source_id="ops_v2",
        fact_key="gate_code",
    )
    assert len(sup_res["superseded_ids"]) == 1
    assert sup_res["version"] == 2
    texts_after_sup = rt.active_experience_texts()
    assert any("新密码999。" in t for t in texts_after_sup)
    assert all("旧密码111。" not in t for t in texts_after_sup)

    # 2. Source revocation after wake + sleep consolidation (rolls back medium_psi & rebuilds state).
    good_pair = ("安全标准查询：", "温度阈值40度。")
    poison_pair = ("错误传感记录：", "错误编号ERR-999。")
    poison_cold_pre = _score_pairs_cold(rt.backbone, [poison_pair])

    rt.wake_record_experience(
        prompt=good_pair[0],
        target=good_pair[1],
        source_id="src_good",
        fact_key="safety_thresh",
    )
    rt.wake_record_experience(
        prompt=poison_pair[0],
        target=poison_pair[1],
        source_id="src_poison",
        fact_key="poison_fact",
    )
    retention_pairs = [("今天天气晴朗，", "适合出门散步。")]
    slp = rt.sleep_consolidate(
        retention_pairs=retention_pairs,
        adapt_lr=3e-3,
        adapt_steps=18,
        fmem_decay=0.5,
    )
    assert slp["accepted"] is True
    poison_cold_consolidated = _score_pairs_cold(rt.backbone, [poison_pair])
    assert poison_cold_consolidated > poison_cold_pre

    rev = rt.revoke_experience_source(
        "src_poison",
        reason="sensor_calibration_fault",
        retention_pairs=retention_pairs,
        adapt_lr=3e-3,
        adapt_steps=18,
    )
    assert rev["recovery_mode"] == "exact_param_and_state_rebuild"
    assert rev["exact_unlearning_guaranteed"] is True
    assert rev["param_rolled_back"] is True
    assert rev["requires_reverification"] is False
    assert all("ERR-999" not in t for t in rt.active_experience_texts())
    assert any("温度阈值40度。" in t for t in rt.active_experience_texts())

    poison_cold_revoked = _score_pairs_cold(rt.backbone, [poison_pair])
    assert poison_cold_revoked < poison_cold_consolidated - 0.05
    assert rt.action_ledger.records["act_keep_hist"].state == "settled"

    # Re-ingesting from a revoked source stays permanently blocked.
    re_add = rt.wake_record_experience(
        prompt=poison_pair[0],
        target=poison_pair[1],
        source_id="src_poison",
    )
    assert re_add["accepted_for_memory"] is False
    assert re_add["reason"] == "revoked_source:src_poison"

    # 3. Honest degraded recovery when record buffer evicted records since clean base.
    rt_deg = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_deg",
    )
    rt_deg.wake_sleep = WakeSleepConsolidator(max_records=2)
    rt_deg.wake_record_experience(prompt="A：", target="1", source_id="s1")
    rt_deg.wake_record_experience(prompt="B：", target="2", source_id="s2")
    rt_deg.wake_record_experience(prompt="C：", target="3", source_id="s3")
    assert rt_deg.wake_sleep.evicted_any_since_clean_base is True
    deg_rev = rt_deg.revoke_experience_source("s2")
    assert deg_rev["recovery_mode"] == "degraded_reset_and_reverify_required"
    assert deg_rev["exact_unlearning_guaranteed"] is False
    assert deg_rev["requires_reverification"] is True


def test_sleep_consolidation_retention_breach_rolls_back_atomically(tmp_path: Path) -> None:
    torch.manual_seed(4033)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_rb",
        learning_policy=LearningPermissionPolicy(max_retention_drop=0.02),
    )
    # First consolidate an old skill on the exact same prompt so it has low initial NLL.
    rt.wake_record_experience(
        prompt="同一键值查询：",
        target="结果Alpha，旧值保持。",
        source_id="src_old_alpha",
        prediction_error=0.8,
    )
    init_sleep = rt.sleep_consolidate(
        retention_pairs=[("今天天气晴朗，", "适合散步。")],
        adapt_lr=1e-2,
        adapt_steps=24,
        fmem_decay=0.5,
    )
    assert init_sleep["accepted"] is True

    # Now wake-record a conflicting target for the exact same prompt and attempt sleep overwrite.
    rt.wake_record_experience(
        prompt="同一键值查询：",
        target="ZZZZ-9999-XXXX",
        source_id="src_rb",
        prediction_error=0.9,
    )
    snap_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    snap_f = [f.detach().clone() for f in rt.subject_state.fast_memories]

    res = rt.sleep_consolidate(
        retention_pairs=[("同一键值查询：", "结果Alpha，旧值保持。")],
        adapt_lr=2e-2,
        adapt_steps=24,
        fmem_decay=0.1,
    )
    assert res["accepted"] is False
    assert res["reject_reason"].startswith("retention_breach")
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(snap_params[name], p)
    for a, b in zip(snap_f, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(a, b)
    assert len(rt.action_ledger.rollback_notes) >= 1


def test_live_cloud_best_pt_wake_sleep_consolidation_and_source_revocation(
    tmp_path: Path,
) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_n40_3",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n40-3",
    )
    pre_params = {k: v.detach().clone() for k, v in rt.backbone.named_parameters()}
    slow_names = [k for k in pre_params if not _is_medium(k)]

    ok_pair = ("态极睡眠巩固测试：", "归档批次S-403正常通过。")
    bad_pair = ("失效来源记录：", "虚假读数X999。")

    rt.wake_record_experience(
        prompt=ok_pair[0],
        target=ok_pair[1],
        source_id="live_src_ok",
        fact_key="live_s403",
        reward=1.0,
        prediction_error=0.8,
    )
    rt.wake_record_experience(
        prompt=bad_pair[0],
        target=bad_pair[1],
        source_id="live_src_bad",
        fact_key="live_bad",
        reward=0.4,
        prediction_error=0.7,
    )
    assert rt.drives.fast_memory_saturation > 0.0
    for name, p in rt.backbone.named_parameters():
        assert torch.equal(pre_params[name], p)

    retention_pairs = [
        ("中华人民共和国的首都", "是北京。"),
        ("太阳每天从东方升起，", "给大地带来光明。"),
    ]
    slp = rt.sleep_consolidate(
        retention_pairs=retention_pairs,
        adapt_lr=4e-4,
        adapt_steps=8,
        fmem_decay=0.15,
        sleep_env_s=30.0,
    )
    assert slp["accepted"] is True
    assert slp["cold_gain"] >= 0.10
    assert slp["retention_drop"] <= 0.02
    assert slp["fmem_sat_after"] < 0.30 * slp["fmem_sat_before"]
    for name in slow_names:
        assert torch.equal(pre_params[name], dict(rt.backbone.named_parameters())[name])

    rev = rt.revoke_experience_source(
        "live_src_bad",
        reason="source_retracted",
        retention_pairs=retention_pairs,
        adapt_lr=4e-4,
        adapt_steps=8,
    )
    assert rev["recovery_mode"] == "exact_param_and_state_rebuild"
    assert rev["exact_unlearning_guaranteed"] is True
    assert all("虚假读数X999" not in t for t in rt.active_experience_texts())
    assert any("归档批次S-403" in t for t in rt.active_experience_texts())
    for name in slow_names:
        assert torch.equal(pre_params[name], dict(rt.backbone.named_parameters())[name])
