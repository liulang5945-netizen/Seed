"""Tests for N44.1.01: Full-Pool Equal-Standing Growth & Pruning (Backbone + FastReflexHead)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from seed import Seed
from taiji.fast_reflex import FastReflexHead
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_growth_controller import (
    NativeGrowthController,
    NativeGrowthPolicy,
    load_growth_policy,
)
from taiji.native_runtime import TaijiNativeRuntime
from taiji.reflex_arenas import build_dual_arena_training_examples
from taiji.reflex_system import physical_threat_signal


def test_backbone_full_pool_equal_pruning_harmful_base_and_isolation() -> None:
    torch.manual_seed(4410)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.grow_stateful_units_svd_neutral_(group_idx=1, budget=4, seed=10)
    model.mark_all_mature_()
    # Add 4 immature units after mark_all_mature_: must stay protected from mature pruning.
    imm_ev = model.grow_stateful_units_svd_neutral_(group_idx=1, budget=4, seed=11)
    grp1 = cast(StatefulNeuralGroup, model.groups[1])
    immature_ids = set(grp1.unit_ids[-int(imm_ev["count"]) :])
    # Give base units [0, 1] weak outgoing weights (well ABOVE legacy 1e-4 dead threshold!).
    with torch.no_grad():
        grp1.unit_p[:, :2].fill_(0.004)
        grp1.unit_w_out[:, :2].fill_(0.004)
    weak_base_ids = [grp1.unit_ids[0], grp1.unit_ids[1]]

    probe_xb = torch.randint(32, 128, (2, 24))
    ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            recycle_activity_threshold=1e-4,
            recycle_include_base_units=True,
            recycle_weak_ratio=0.55,
            recycle_pool_quantile=0.05,
            min_units_per_group=48,
            max_recycle_per_group=8,
            max_retention_drop=0.05,
        )
    )
    compacted, rec = ctrl.run_shadow_recycle_cycle(
        model,
        eval_old_fn=lambda _m: 1.0,
        probe_inputs=[probe_xb],
    )
    assert rec["accepted"] is True
    assert rec["include_base_units"] is True
    assert rec["used_activity_probe"] is True
    assert rec["scoring_mode"] == "utility_norm_x_activity"
    assert rec["retired_base_count"] >= 2

    comp_g1 = cast(StatefulNeuralGroup, compacted.groups[1])
    for b_id in weak_base_ids:
        assert b_id in comp_g1.retired_unit_ids
        assert b_id not in comp_g1.unit_ids
    for i_id in immature_ids:
        assert i_id in comp_g1.unit_ids

    # Capsule roundtrip preserves pruned base + grown lineage cleanly.
    rt_cap = TaijiNativeCognitiveBackbone.from_capsule(compacted.export_capsule())
    assert rt_cap.topology_summary()["group_units"] == compacted.topology_summary()["group_units"]
    assert cast(StatefulNeuralGroup, rt_cap.groups[1]).retired_unit_ids == comp_g1.retired_unit_ids

    # Harmful base-unit pruning + AdamW moment migration + per-group isolation.
    torch.manual_seed(4411)
    harm_model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    harm_model.mark_all_mature_()
    opt_h = harm_model.build_optimizer(lr=1e-3, weight_decay=0.1)
    opt_h.zero_grad(set_to_none=True)
    _, loss_pre, _ = harm_model(probe_xb, labels=probe_xb)
    assert loss_pre is not None
    loss_pre.backward()
    opt_h.step()

    harm_g0 = cast(StatefulNeuralGroup, harm_model.groups[0])
    # Make base unit 0 in group 0 inactive/weak in utility or explicitly harmful vs validation loss:
    # We keep its utility low on probe (so it enters candidates) while injecting noisy out projection.
    with torch.no_grad():
        harm_g0.unit_r[0, :].zero_()
        harm_g0.unit_w_in[0, :].zero_()
        harm_g0.unit_b_raw[0].fill_(-12.0)
        harm_g0.unit_p[:, 0].fill_(0.002)
        harm_g0.unit_w_out[:, 0].fill_(0.002)
    harm_target_id = harm_g0.unit_ids[0]

    def _neg_ce(m: TaijiNativeCognitiveBackbone) -> float:
        m.eval()
        with torch.no_grad():
            _, l_v, _ = m(probe_xb, labels=probe_xb)
        assert l_v is not None
        return -float(l_v.item())

    iso_ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            recycle_activity_threshold=1e-4,
            recycle_include_base_units=True,
            recycle_weak_ratio=0.55,
            recycle_pool_quantile=0.05,
            min_units_per_group=48,
            max_recycle_per_group=4,
            max_retention_drop=0.02,
        )
    )
    old_handles = harm_model.snapshot_param_handles()
    # Force group 2 pruning to breach retention while group 0 stays clean -> isolation saves group 0!
    orig_g2_units = cast(StatefulNeuralGroup, harm_model.groups[2]).n_units
    pruned_h, h_rec = iso_ctrl.run_shadow_recycle_cycle(
        harm_model,
        eval_old_fn=lambda m: (
            -99.0 if cast(StatefulNeuralGroup, m.groups[2]).n_units != orig_g2_units else _neg_ce(m)
        ),
        probe_inputs=[probe_xb],
    )
    assert h_rec["accepted"] is True
    assert h_rec["retired_base_count"] >= 1
    assert cast(StatefulNeuralGroup, pruned_h.groups[0]).unit_ids[0] != harm_target_id
    assert harm_target_id in cast(StatefulNeuralGroup, pruned_h.groups[0]).retired_unit_ids
    assert cast(StatefulNeuralGroup, pruned_h.groups[2]).n_units == orig_g2_units
    mig = pruned_h.migrate_adamw_state_(opt_h, old_handles)
    assert mig["migrated"] > 0

    with torch.no_grad():
        la, _, _ = pruned_h(probe_xb, use_batched_fast_path=True)
        lb, _, _ = pruned_h(probe_xb, use_batched_fast_path=False)
    assert float((la - lb).abs().max().item()) < 1e-5


def test_real_cloud_step10750_full_pool_recycle_probe(tmp_path: Path) -> None:
    ckpt_10750 = Path("data/n38_native_zh_v4_l4/checkpoints/best_step10750.pt")
    if not ckpt_10750.exists():
        pytest.skip("Required cloud step=10750 checkpoint not found")

    rt = Seed.open_native_runtime(
        ckpt_10750,
        state_dir=tmp_path / "cloud_prune_probe",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n44-cloud-probe",
    )
    rt.backbone.mark_all_mature_()
    policy = load_growth_policy(Path("data/taiji_ops/growth_policy.json"))
    assert policy.recycle_include_base_units is True
    assert policy.recycle_weak_ratio > 0.0

    # Pure probe on 2 short Chinese prompts to verify full-pool equal competition + retention gate.
    text_ids = list("中华人民共和国的首都是北京，科学探索需要严谨的实验验证与回滚机制。".encode())
    xb = torch.tensor([text_ids[:64], text_ids[:64]], dtype=torch.long)

    def _eval_neg_loss(m: TaijiNativeCognitiveBackbone) -> float:
        m.eval()
        with torch.no_grad():
            _, loss_v, _ = m(xb, labels=xb)
        assert loss_v is not None
        return -float(loss_v.item())

    next_bb, rec = rt.growth_controller.run_shadow_recycle_cycle(
        rt.backbone,
        eval_old_fn=_eval_neg_loss,
        probe_inputs=[xb],
    )
    assert rec["include_base_units"] is True
    assert rec["used_activity_probe"] is True
    assert rec["scoring_mode"] == "utility_norm_x_activity"
    if rec["accepted"]:
        assert rec["retention_drop"] <= policy.max_retention_drop
        assert rec["retired_base_count"] + rec["retired_grown_count"] == rec["recycled_total"]
    for g in next_bb.groups:
        grp = cast(StatefulNeuralGroup, g)
        assert grp.n_units >= policy.min_units_per_group


def test_fast_reflex_head_unified_base_and_habit_plasticity(tmp_path: Path) -> None:
    # 1. Neutral base-unit birth invariant: zero outgoing path + ULP-level shift.
    #    原断言为 (post-pre).abs().max() == 0.0；CI run 47116754069 实测 3.725e-09。
    #    原因不是中性被破坏：mlp_hidden 由 96 增到 102 维后，BLAS 的归约顺序改变，
    #    浮点加法不满足结合律。中性本身用下面两条一起守：
    #      (a) 结构断言：新增列必须精确为零通路（做强断言，不受浮点影响）；
    #      (b) 数值断言：logit 差不超过 8 ULP 量级的容差。
    torch.manual_seed(4412)
    head = FastReflexHead(d_model=64)
    h0 = torch.randn((8, 64))
    loc = torch.randn((8, 64))
    aux = torch.randn((8, 14))
    with torch.no_grad():
        pre_logits = head(h0, loc, aux).clone()
        gb = head.grow_base_units_neutral_(6, branch="grown_base", seed=4412)
        post_logits = head(h0, loc, aux)
    assert gb["added"] == 6
    assert head.n_base_units == 102
    old_units = 96
    assert float(head.action_logits.weight[:, old_units:].abs().max().item()) == 0.0
    eps = float(torch.finfo(post_logits.dtype).eps)
    tolerance = 8 * eps * max(1.0, float(pre_logits.abs().max().item()))
    assert float((post_logits - pre_logits).abs().max().item()) <= tolerance

    # 2. End-to-end runtime unified pruning of BOTH weak base units & weak habit units + persistence.
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "reflex_unified",
        subject_id="subj-n44-reflex",
    )
    rt.train_system1_reflex(build_dual_arena_training_examples(), epochs=140, lr=6e-3, seed=4412)
    rt.fast_reflex_head.grow_base_units_neutral_(6, branch="grown_base", seed=4412)

    nov_p = [
        physical_threat_signal(
            f"n44_nov_{i}",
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
    for i in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=nov_p[i],
            recommended_action="emergency_retract",
            source_id=f"src_n44_{i}",
            pattern_key="n44_elec",
        )
    sg = rt.sleep_grow_reflex_habits(
        min_verified_occurrences=3, epochs=140, seed=4412, check_closed_loop_arenas=False
    )
    assert sg["accepted"] is True
    assert rt.fast_reflex_head.n_habit_units == 8

    # Set several old initial base units weak (tiny weight norm > 1e-4) to verify base pruning.
    with torch.no_grad():
        rt.fast_reflex_head.action_logits.weight.data[:, :6].fill_(0.0005)
        rt.fast_reflex_head.mlp_hidden.weight.data[:6, :].fill_(0.001)
    assert rt.fast_reflex_head.n_base_units == 102

    prune_res = rt.prune_weak_reflex_units(
        max_retention_drop=0.02,
        weak_ratio=0.55,
        quantile=0.12,
        min_base_units=64,
        max_prune_base=16,
        max_prune_habit=4,
        check_closed_loop_arenas=True,
        seed=4412,
    )
    assert prune_res["accepted"] is True
    assert prune_res["rolled_back"] is False
    assert prune_res["retention_drop"] <= 0.02
    assert len(prune_res["retired_base_unit_ids"]) >= 1
    assert rt.fast_reflex_head.n_base_units < 102
    assert prune_res["closed_loop_gate"]["passed"] is True
    assert prune_res["closed_loop_gate"]["desk_survival"] == 1.0
    assert prune_res["closed_loop_gate"]["os_survival"] == 1.0

    # Verify rollback on static retention breach leaves shrunk head untouched.
    saved_b = rt.fast_reflex_head.n_base_units
    rb = rt.fast_reflex_head.prune_weak_units_shadow_(
        torch.zeros((2, rt.backbone.cfg.d_model)),
        torch.zeros((2, rt.backbone.cfg.d_model)),
        torch.zeros((2, 14)),
        eval_fn=lambda h: 1.0 if h.n_base_units == saved_b else 0.5,
        quantile=0.25,
        min_base_units=16,
        max_prune_base=8,
        max_retention_drop=0.02,
    )
    assert rb["accepted"] is False and rb["rolled_back"] is True
    assert rt.fast_reflex_head.n_base_units == saved_b

    # Persistence roundtrip preserves pruned base + grown habit shapes verbatim.
    expected_b = rt.fast_reflex_head.n_base_units
    expected_h = rt.fast_reflex_head.n_habit_units
    expected_ret_b = list(rt.fast_reflex_head.retired_base_unit_ids)
    expected_dec = rt.evaluate_reflex(nov_p[4], advance_clock=False).action_kind
    rt.commit_timeline(state_dir=tmp_path / "reflex_unified")
    rt_rec, rep_rec = TaijiNativeRuntime.recover_from_dir(tmp_path / "reflex_unified")
    assert rep_rec["rpo_zero_verified"] is True
    assert rt_rec.fast_reflex_head.n_base_units == expected_b
    assert rt_rec.fast_reflex_head.n_habit_units == expected_h
    assert rt_rec.fast_reflex_head.retired_base_unit_ids == expected_ret_b
    assert rt_rec.evaluate_reflex(nov_p[4], advance_clock=False).action_kind == expected_dec


def test_recycle_no_forced_quota_and_strict_retention_gate() -> None:
    """When pool_quantile=0, healthy units are not pruned; harmful pruning is rejected by recycle_max_retention_drop."""
    torch.manual_seed(4415)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.mark_all_mature_()
    # Make all units uniformly healthy (no dead or <15% median outliers).
    with torch.no_grad():
        for g_m in model.groups:
            grp = cast(StatefulNeuralGroup, g_m)
            grp.unit_p.fill_(0.1)
            grp.unit_w_out.fill_(0.1)

    ctrl_no_quota = NativeGrowthController(
        NativeGrowthPolicy(
            recycle_include_base_units=True,
            recycle_weak_ratio=0.15,
            recycle_pool_quantile=0.0,
            recycle_max_retention_drop=0.0002,
            max_retention_drop=0.02,
            min_units_per_group=48,
            max_recycle_per_group=8,
        )
    )
    out_m, rec = ctrl_no_quota.run_shadow_recycle_cycle(
        model,
        eval_old_fn=lambda _m: 1.0,
        probe_inputs=None,
    )
    assert rec["accepted"] is False
    assert rec["action"] == "no_recycle"
    assert out_m.count_parameters() == model.count_parameters()

    # Now inject 1 genuinely weak unit, but simulate a 0.001 retention drop (> 0.0002 strict gate, < 0.02 growth gate).
    g0 = cast(StatefulNeuralGroup, model.groups[0])
    with torch.no_grad():
        g0.unit_p[:, 0].fill_(0.005)
        g0.unit_w_out[:, 0].fill_(0.005)
    orig_n0 = g0.n_units
    out_m2, rec2 = ctrl_no_quota.run_shadow_recycle_cycle(
        model,
        eval_old_fn=lambda m: (
            0.999 if cast(StatefulNeuralGroup, m.groups[0]).n_units != orig_n0 else 1.0
        ),
        probe_inputs=None,
    )
    assert rec2["accepted"] is False
    assert str(rec2["reject_reason"]).startswith("retention_breach:")
    assert out_m2.count_parameters() == model.count_parameters()
