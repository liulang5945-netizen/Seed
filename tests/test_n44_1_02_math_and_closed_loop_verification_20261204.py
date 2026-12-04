"""N44.1.02: Mathematical Invariants & Full Algorithm Closed-Loop Verification.

Verifies all mathematical properties and end-to-end closed-loop dynamics of the revised
architecture (zero-KL neutral growth, full-pool equal-footing utility pruning, strict
recycle_max_retention_drop guard, AdamW state conservation, and full lifecycle recovery)
on both controlled tiny models and the live cloud checkpoint (`best.pt`).
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from seed import Seed
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_growth_controller import (
    load_growth_policy,
    measure_group_unit_activity,
)
from taiji.native_runtime import TaijiNativeRuntime
from taiji.reflex_arenas import build_dual_arena_training_examples
from taiji.reflex_system import physical_threat_signal


def test_math_01_neutral_birth_zero_perturbation_and_nonzero_gradient() -> None:
    """Invariant 1: SVD neutral birth has exact zero outgoing weights, zero logit shift, and nonzero grad."""
    torch.manual_seed(44201)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.mark_all_mature_()
    xb = torch.randint(32, 128, (2, 32))

    model.eval()
    with torch.no_grad():
        logits_before, _, _ = model(xb)

    ev = model.grow_stateful_units_svd_neutral_(group_idx=0, budget=6, seed=44201)
    added = int(ev["count"])
    assert added > 0
    grp0 = cast(StatefulNeuralGroup, model.groups[0])

    assert float(grp0.unit_r[-added:].abs().max().item()) == 0.0
    assert float(grp0.unit_w_in[-added:].abs().max().item()) == 0.0
    assert float(grp0.unit_w_out[:, -added:].abs().max().item()) == 0.0
    assert float(grp0.unit_p[:, -added:].norm().item()) > 0.0

    with torch.no_grad():
        logits_after, _, _ = model(xb)
    max_diff = float((logits_after - logits_before).abs().max().item())
    assert max_diff < 1e-5, f"Non-neutral birth perturbation: {max_diff}"

    model.train()
    model.zero_grad(set_to_none=True)
    _, loss, _ = model(xb, labels=xb)
    assert loss is not None
    loss.backward()
    assert grp0.unit_r.grad is not None
    new_grad_norm = float(grp0.unit_r.grad[-added:].norm().item())
    assert new_grad_norm > 0.0, "Newborn units received zero gradient"


def test_math_02_utility_upper_bound_and_zero_activity_detection() -> None:
    """Invariant 2: utility = ||out|| * 0.5*(|z|+|a|) bounds unit contribution and catches silent large-norm units."""
    torch.manual_seed(44202)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.mark_all_mature_()
    xb = torch.randint(32, 128, (2, 32))
    grp0 = cast(StatefulNeuralGroup, model.groups[0])

    with torch.no_grad():
        grp0.unit_r[0, :].zero_()
        grp0.unit_w_in[0, :].zero_()
        grp0.unit_b_raw[0].fill_(-20.0)
        grp0.unit_p[:, 0].fill_(0.5)
        grp0.unit_w_out[:, 0].fill_(0.5)

    acts = measure_group_unit_activity(model, [xb])
    out_norm = grp0.unit_p.detach().float().norm(dim=0) + grp0.unit_w_out.detach().float().norm(
        dim=0
    )
    utility = out_norm * acts[0].clamp(min=1e-6)

    assert float(out_norm[0].item()) > float(torch.median(out_norm).item())
    assert float(utility[0].item()) < 0.05 * float(torch.median(utility).item())

    model.eval()
    with torch.no_grad():
        y_before, _, _ = model(xb)
    model.retire_(0, [0])
    model.recycle_retired_(0)
    with torch.no_grad():
        y_after, _, _ = model(xb)
    assert float((y_after - y_before).abs().max().item()) < 1e-4


def test_math_03_pruning_adamw_momentum_conservation_and_stream_equivalence() -> None:
    """Invariant 3: Mixed base+grown retirement preserves AdamW moments by unit_id and fast==streaming equivalence."""
    torch.manual_seed(44203)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.grow_stateful_units_svd_neutral_(group_idx=0, budget=4, seed=44203)
    model.mark_all_mature_()
    opt = model.build_optimizer(lr=1e-3, weight_decay=0.01)
    xb = torch.randint(32, 128, (2, 24))

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(xb, labels=xb)
        assert loss is not None
        loss.backward()
        opt.step()

    grp0 = cast(StatefulNeuralGroup, model.groups[0])
    survivor_id = grp0.unit_ids[3]
    old_handles = model.snapshot_param_handles()
    old_w_out_state = opt.state[grp0.unit_w_out]["exp_avg"][:, 3].detach().clone()

    model.retire_(0, [0, grp0.n_units - 1])
    model.recycle_retired_(0)
    mig = model.migrate_adamw_state_(opt, old_handles)
    assert mig["migrated"] > 0

    new_idx = grp0.unit_ids.index(survivor_id)
    new_w_out_state = opt.state[grp0.unit_w_out]["exp_avg"][:, new_idx].detach()
    assert torch.allclose(old_w_out_state, new_w_out_state, atol=1e-7)

    rt_model = TaijiNativeCognitiveBackbone.from_capsule(model.export_capsule())
    rt_model.eval()
    with torch.no_grad():
        la, _, _ = rt_model(xb, use_batched_fast_path=True)
        lb, _, _ = rt_model(xb, use_batched_fast_path=False)
    assert float((la - lb).abs().max().item()) < 1e-5


def test_math_04_zero_kl_and_strict_non_forced_pruning_guard() -> None:
    """Invariant 4: Zero F.kl_div in core modules & strict recycle_max_retention_drop prevents lossy pruning."""
    core_files = (
        Path("taiji/fast_reflex.py"),
        Path("taiji/reflex_distillation.py"),
        Path("taiji/base_upgrade.py"),
        Path("taiji/native_runtime.py"),
        Path("taiji/native_growth_controller.py"),
    )
    for fp in core_files:
        txt = fp.read_text(encoding="utf-8")
        assert "F.kl_div" not in txt
        assert "teacher_probs" not in txt

    policy = load_growth_policy(Path("data/taiji_ops/growth_policy.json"))
    assert policy.recycle_pool_quantile == 0.0
    assert 0.0 < policy.recycle_weak_ratio <= 0.25
    assert policy.recycle_max_retention_drop is not None
    assert policy.recycle_max_retention_drop <= 0.001


def test_closed_loop_05_full_lifecycle_growth_prune_reflex_revoke_recover(
    tmp_path: Path,
) -> None:
    """End-to-end closed loop: growth -> strict prune -> zero-KL habit -> revoke -> crash recover."""
    torch.manual_seed(44205)
    state_dir = tmp_path / "closed_loop_n44"
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=state_dir,
        growth_policy=load_growth_policy(Path("data/taiji_ops/growth_policy.json")),
        subject_id="subj-n44-closed-loop",
    )

    rt.train_system1_reflex(build_dual_arena_training_examples(), epochs=140, lr=6e-3, seed=44205)
    pre_units = rt.backbone.topology_summary()["group_units"]

    rt.backbone.mark_all_mature_()
    ev = rt.backbone.grow_stateful_units_svd_neutral_(group_idx=0, budget=4, seed=44205)
    assert int(ev["count"]) == 4
    assert rt.backbone.topology_summary()["group_units"][0] == pre_units[0] + 4

    rt.backbone.mark_all_mature_()
    g0 = cast(StatefulNeuralGroup, rt.backbone.groups[0])
    dead_id = g0.unit_ids[0]
    with torch.no_grad():
        g0.unit_r[0, :].zero_()
        g0.unit_w_in[0, :].zero_()
        g0.unit_b_raw[0].fill_(-20.0)
        g0.unit_p[:, 0].fill_(0.0001)
        g0.unit_w_out[:, 0].fill_(0.0001)

    xb = torch.randint(32, 128, (2, 32))

    def _neg_ce(m: TaijiNativeCognitiveBackbone) -> float:
        m.eval()
        with torch.no_grad():
            _, lv, _ = m(xb, labels=xb)
        assert lv is not None
        return -float(lv.item())

    next_bb, rec = rt.growth_controller.run_shadow_recycle_cycle(
        rt.backbone,
        eval_old_fn=_neg_ce,
        probe_inputs=[xb],
    )
    assert rec["accepted"] is True
    assert rec["retention_drop"] <= float(
        rt.growth_controller.policy.recycle_max_retention_drop or 0.0002
    )
    assert dead_id in cast(StatefulNeuralGroup, next_bb.groups[0]).retired_unit_ids
    rt.backbone = next_bb
    rt._sync_subject_state_after_growth(next_bb)
    assert rt.system1_reflex.backbone is next_bb
    assert (
        rt.subject_state.unit_z[0].shape[1] == cast(StatefulNeuralGroup, next_bb.groups[0]).n_units
    )

    sig = physical_threat_signal(
        "n44_cl_0",
        temperature_c=35.0,
        current_a=11.0,
        force_n=2.5,
        pain_signal=0.04,
        tilt_rad=0.02,
        velocity_mps=0.15,
        proximity_m=0.12,
        contact=True,
        env_time_s=1.0,
    )
    for _ in range(3):
        rt.attribute_reflex_episode(
            precursor_signal=sig,
            recommended_action="emergency_retract",
            source_id="src_cl_revocable",
            pattern_key="cl_elec_heat",
        )
    sg = rt.sleep_grow_reflex_habits(
        min_verified_occurrences=3, epochs=140, seed=44205, check_closed_loop_arenas=False
    )
    assert sg["accepted"] is True
    assert rt.fast_reflex_head.n_habit_units > 0

    rev = rt.revoke_experience_source("src_cl_revocable", reason="math_closed_loop_test")
    rd_rev = rev["reflex_distillation_revocation"]
    assert rd_rev["head_rolled_back"] is True
    assert len(rd_rev["retired_habit_unit_ids"]) > 0
    assert rt.fast_reflex_head.n_habit_units == 0

    rt.commit_timeline()
    recovered, rec_report = TaijiNativeRuntime.recover_from_dir(state_dir)
    assert rec_report["commit_id"] >= 1
    assert recovered.subject_id == "subj-n44-closed-loop"
    assert (
        recovered.backbone.topology_summary()["group_units"]
        == rt.backbone.topology_summary()["group_units"]
    )
    assert recovered.fast_reflex_head.n_habit_units == 0


def test_closed_loop_06_live_best_pt_math_and_strict_prune_safety(tmp_path: Path) -> None:
    """Verify the newly deployed 20.54M best.pt satisfies streaming equivalence and strict non-lossy pruning."""
    best_ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not best_ckpt.exists():
        pytest.skip("Live cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt = Seed.open_native_runtime(
        best_ckpt,
        state_dir=tmp_path / "live_best_math",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n44-live-math",
    )
    rt.backbone.eval()
    text_ids = list(
        "中华人民共和国的首都是北京，科学探索需要严谨的数学验证与闭环回滚机制。".encode()
    )
    xb = torch.tensor([text_ids[:64], text_ids[:64]], dtype=torch.long)

    with torch.no_grad():
        la, _, _ = rt.backbone(xb, use_batched_fast_path=True)
        lb, _, _ = rt.backbone(xb, use_batched_fast_path=False)
    assert float((la - lb).abs().max().item()) < 1e-4

    rt.backbone.mark_all_mature_()

    def _neg_ce(m: TaijiNativeCognitiveBackbone) -> float:
        m.eval()
        with torch.no_grad():
            _, lv, _ = m(xb, labels=xb)
        assert lv is not None
        return -float(lv.item())

    next_bb, rec = rt.growth_controller.run_shadow_recycle_cycle(
        rt.backbone,
        eval_old_fn=_neg_ce,
        probe_inputs=[xb],
    )
    if rec["accepted"]:
        assert rec["retention_drop"] <= float(
            rt.growth_controller.policy.recycle_max_retention_drop or 0.0002
        )
    else:
        assert next_bb.count_parameters() == rt.backbone.count_parameters()
