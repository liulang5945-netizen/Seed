"""Tests for N40.3.01: Wake-Sleep Consolidation, Fact Superseding & Source Revocation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from seed import Seed
from taiji.development_learning import LearningPermissionPolicy
from taiji.native_cognitive_backbone import NATIVE_PRESETS, NativeBackboneConfig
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


@pytest.fixture
def n42_controlled_sleep_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TaijiNativeRuntime, torch.nn.Parameter]:
    """Exercise real wake/sleep bookkeeping with deterministic updates and no training."""
    torch.manual_seed(4201)
    cfg = NativeBackboneConfig(
        d_model=16,
        byte_emb_dim=8,
        patch_size=2,
        n_stages=1,
        n_groups=2,
        group_units=8,
        rec_rank=2,
        unit_gate_rank=2,
        use_working_attn=False,
        fast_key_dim=4,
        fast_val_dim=4,
        fp1_chunk_patches=4,
        psi_rank=2,
        max_seq_bytes=32,
    )
    rt = TaijiNativeRuntime.from_preset(cfg, state_dir=tmp_path / "n42_rt")
    rt.wake_sleep = WakeSleepConsolidator(max_batches=1)
    param = next(p for name, p in rt.backbone.named_parameters() if "psi_u" in name)
    with torch.no_grad():
        param.zero_()

    def accept_with_controlled_update(*_args: object, **_kwargs: object) -> SimpleNamespace:
        with torch.no_grad():
            param.add_(0.1)
        return SimpleNamespace(accepted=True, gain=0.1, retention_drop=0.0)

    monkeypatch.setattr(rt.outcome_router, "route_event", accept_with_controlled_update)
    return rt, param


def _n42_record_and_consolidate(rt: TaijiNativeRuntime, source_id: str) -> str:
    rec = rt.wake_sleep.record_wake_experience(
        rt, prompt="P:", target=source_id, source_id=source_id
    )
    assert rec["accepted_for_memory"] is True
    sleep = rt.wake_sleep.run_sleep_consolidation(rt, adapt_steps=0, sleep_env_s=0.0)
    assert sleep["accepted"] is True
    assert sleep["consolidated_record_ids"] == [rec["record_id"]]
    return str(rec["record_id"])


@pytest.mark.parametrize("round_trip", [False, True])
def test_n42_evicted_batch_revocation_reports_missing_param_recovery(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
    round_trip: bool,
) -> None:
    rt, param = n42_controlled_sleep_runtime
    old_id = _n42_record_and_consolidate(rt, "old")
    _n42_record_and_consolidate(rt, "kept")
    assert len(rt.wake_sleep.consolidation_batches) == 1
    assert rt.wake_sleep.consolidation_batches[0].source_ids == ("kept",)
    assert torch.allclose(param, torch.full_like(param, 0.2))
    if round_trip:
        rt.wake_sleep = WakeSleepConsolidator.from_dict(rt.wake_sleep.to_dict())

    rev = rt.wake_sleep.revoke_source(rt, "old", adapt_steps=0)
    assert torch.allclose(param, torch.full_like(param, 0.2))
    assert rev["param_rolled_back"] is False
    assert rev["exact_unlearning_guaranteed"] is False
    assert rev["recovery_mode"].startswith("degraded_")
    assert rev["requires_reverification"] is True
    assert rev["param_recovery_incomplete"] is True
    assert rev["revoked_record_ids"] == [old_id]
    assert rt.wake_sleep.requires_reverification is True
    assert rt.wake_sleep.param_recovery_gap_source_ids == {"old"}
    assert rt.wake_sleep.to_dict()["param_recovery_gap_source_ids"] == ["old"]
    assert all("old" not in text for text in rt.wake_sleep.active_copy_records(0.0))


def test_n42_repeated_source_retained_rollback_does_not_clear_older_gap(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
) -> None:
    rt, param = n42_controlled_sleep_runtime
    first_id = _n42_record_and_consolidate(rt, "repeated")
    second_id = _n42_record_and_consolidate(rt, "repeated")
    rev = rt.wake_sleep.revoke_source(rt, "repeated", adapt_steps=0)
    assert rev["param_rolled_back"] is True
    assert torch.allclose(param, torch.full_like(param, 0.1))
    assert rev["exact_unlearning_guaranteed"] is False
    assert rev["requires_reverification"] is True
    assert rev["param_recovery_incomplete"] is True
    assert rev["revoked_record_ids"] == [first_id, second_id]
    assert rt.wake_sleep.consolidation_batches == []

    rt.wake_sleep = WakeSleepConsolidator.from_dict(rt.wake_sleep.to_dict())
    again = rt.wake_sleep.revoke_source(rt, "repeated", adapt_steps=0)
    assert again["param_rolled_back"] is False
    assert again["exact_unlearning_guaranteed"] is False
    assert again["requires_reverification"] is True
    assert again["param_recovery_incomplete"] is True
    assert torch.allclose(param, torch.full_like(param, 0.1))
    assert rt.wake_sleep.param_recovery_gap_source_ids == {"repeated"}


@pytest.mark.parametrize("revoke_gap_first", [False, True])
def test_n42_unrelated_source_remains_exact_after_batch_eviction(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
    revoke_gap_first: bool,
) -> None:
    rt, param = n42_controlled_sleep_runtime
    _n42_record_and_consolidate(rt, "old")
    kept_id = _n42_record_and_consolidate(rt, "kept")
    if revoke_gap_first:
        rt.wake_sleep.revoke_source(rt, "old", adapt_steps=0)

    rev = rt.wake_sleep.revoke_source(rt, "kept", adapt_steps=0)
    assert rev["exact_unlearning_guaranteed"] is True
    assert rev["recovery_mode"] == "exact_param_and_state_rebuild"
    assert rev["param_rolled_back"] is True
    assert rev["param_recovery_incomplete"] is False
    assert rev["revoked_record_ids"] == [kept_id]
    assert torch.allclose(param, torch.full_like(param, 0.1))
    assert rt.wake_sleep.param_recovery_gap_source_ids == {"old"}
    # Exact recovery for this source must not dismiss an earlier unresolved revocation.
    assert rev["requires_reverification"] is revoke_gap_first
    assert rt.wake_sleep.requires_reverification is revoke_gap_first

    rt.wake_sleep = WakeSleepConsolidator.from_dict(rt.wake_sleep.to_dict())
    old_rev = rt.wake_sleep.revoke_source(rt, "old", adapt_steps=0)
    assert old_rev["exact_unlearning_guaranteed"] is False
    assert old_rev["param_recovery_incomplete"] is True
    assert old_rev["requires_reverification"] is True
    assert torch.allclose(param, torch.full_like(param, 0.1))


def test_n42_retained_batches_revoke_and_reconsolidate_without_recovery_gap(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
) -> None:
    rt, param = n42_controlled_sleep_runtime
    rt.wake_sleep.max_batches = 2
    _n42_record_and_consolidate(rt, "bad")
    good_id = _n42_record_and_consolidate(rt, "good")
    rt.wake_sleep = WakeSleepConsolidator.from_dict(rt.wake_sleep.to_dict())

    rev = rt.wake_sleep.revoke_source(rt, "bad", adapt_steps=0)
    assert rev["exact_unlearning_guaranteed"] is True
    assert rev["recovery_mode"] == "exact_param_and_state_rebuild"
    assert rev["param_rolled_back"] is True
    assert rev["requires_reverification"] is False
    assert rev["param_recovery_incomplete"] is False
    assert rev["reconsolidated_record_ids"] == [good_id]
    assert torch.allclose(param, torch.full_like(param, 0.1))
    assert rt.wake_sleep.param_recovery_gap_source_ids == set()

    good_rev = rt.wake_sleep.revoke_source(rt, "good", adapt_steps=0)
    assert good_rev["exact_unlearning_guaranteed"] is True
    assert good_rev["requires_reverification"] is False
    assert torch.equal(param, torch.zeros_like(param))
    assert rt.wake_sleep.param_recovery_gap_source_ids == set()


def test_n42_record_eviction_still_requires_degraded_state_reset(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
) -> None:
    rt, _ = n42_controlled_sleep_runtime
    rt.wake_sleep.max_records = 1
    for source_id in ("old", "kept"):
        rt.wake_sleep.record_wake_experience(rt, prompt="P:", target=source_id, source_id=source_id)
    rt.wake_sleep = WakeSleepConsolidator.from_dict(rt.wake_sleep.to_dict())
    rev = rt.wake_sleep.revoke_source(rt, "kept", adapt_steps=0)
    assert rev["recovery_mode"] == "degraded_reset_and_reverify_required"
    assert rev["exact_unlearning_guaranteed"] is False
    assert rev["requires_reverification"] is True
    assert rev["param_rolled_back"] is False
    assert rt.wake_sleep.evicted_any_since_clean_base is True


def test_n42_sleep_preserves_n44_shadow_recycle_probe_inputs(
    n42_controlled_sleep_runtime: tuple[TaijiNativeRuntime, torch.nn.Parameter],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt, _ = n42_controlled_sleep_runtime
    captured_probes: list[torch.Tensor] = []

    def shadow_recycle(backbone, *, eval_old_fn, probe_inputs, outcome_router):
        assert backbone is rt.backbone
        assert outcome_router is None
        captured_probes.extend(probe_inputs)
        return backbone, {"accepted": False}

    monkeypatch.setattr(rt.growth_controller, "run_shadow_recycle_cycle", shadow_recycle)
    rt.wake_sleep.record_wake_experience(rt, prompt="P:", target="T", source_id="kept")
    res = rt.wake_sleep.run_sleep_consolidation(
        rt,
        retention_pairs=[("R:", "A"), ("", "skip")],
        adapt_steps=0,
        sleep_env_s=0.0,
        run_shadow_recycle=True,
    )
    assert res["accepted"] is True
    assert res["shadow_recycle"] == {"accepted": False}
    assert len(captured_probes) == 1
    assert captured_probes[0].dtype == torch.long
    assert captured_probes[0].shape[0] == 1
    assert captured_probes[0][0, -2:].tolist() == list(b"R:")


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
