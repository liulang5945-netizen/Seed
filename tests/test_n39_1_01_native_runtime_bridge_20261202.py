"""Tests for N39.1.01: TaijiNativeRuntime checkpoint hosting, hot-swap & Seed entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from seed import Seed
from taiji.conditional_value import ActionCandidate
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_runtime import TaijiNativeRuntime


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


def test_native_runtime_from_grown_training_checkpoint_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    backbone = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    backbone.grow_stateful_units_svd_neutral_(0, 8, seed=11)
    ckpt_path = tmp_path / "grown_step100.pt"
    _save_training_ckpt(backbone, ckpt_path, opt_step=100, best_val_loss=2.1)

    state_dir = tmp_path / "rt_state"
    rt = Seed.open_native_runtime(
        ckpt_path,
        state_dir=state_dir,
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-n39-test",
    )
    assert rt.subject_id == "subj-n39-test"
    assert rt.backbone.count_parameters() == backbone.count_parameters()
    assert rt.backbone.topology_summary()["group_units"][0] == 72
    assert len(rt.backbone.growth_lineage) == 1
    assert rt.backbone_checkpoint_meta["opt_step"] == 100
    assert rt.growth_controller.policy.max_params == 40_000_000

    res = rt.observe_and_respond("今天我们一起", max_new_bytes=16, temperature=0.35)
    assert res["subject_id"] == "subj-n39-test"
    assert res["logical_tick"] == 1
    assert "\ufffd" not in res["text"]

    d_model = rt.backbone.cfg.d_model
    trace = rt.evaluate_goal_action(
        [
            ActionCandidate(
                candidate_id="cand_cont",
                action_kind="continue_task",
                cost=0.1,
                precondition_met=True,
                feature_vector=torch.ones(d_model) * 0.25,
                parent_goal_id="active_goal",
            ),
            ActionCandidate(
                candidate_id="cand_wait",
                action_kind="ask_wait",
                cost=0.05,
                precondition_met=True,
                feature_vector=torch.zeros(d_model),
                parent_goal_id="active_goal",
            ),
        ]
    )
    assert trace.selected_candidate_id in ("cand_cont", "cand_wait")

    learned_score = [1.0]

    def _apply_one(_planes: list[str]) -> None:
        learned_score[0] = 1.05

    act_out = rt.propose_and_execute_action(
        "act_001",
        idempotency_key="idem_001",
        intent_digest="digest_001",
        executor_fn=lambda: {"receipt_id": "rc_001", "authorized": True},
        reward=0.05,
        eval_old_fn=lambda: 1.0,
        eval_new_fn=lambda: learned_score[0],
        apply_learning_fn=_apply_one,
    )
    assert act_out["state"] == "settled"
    assert act_out["learning_receipt"].accepted is True

    saved = rt.save(tmp_path / "runtime_snapshot.pt")
    restored = TaijiNativeRuntime.load(saved, state_dir=state_dir)
    assert restored.subject_id == "subj-n39-test"
    assert restored.logical_tick == 1
    assert restored.backbone.count_parameters() == backbone.count_parameters()
    assert restored.backbone.topology_summary()["group_units"][0] == 72
    assert restored.backbone_checkpoint_meta["opt_step"] == 100
    assert "ext:act_001:rc_001" in restored.outcome_router.settled_event_ids
    assert torch.equal(restored.subject_state.h_states[0], rt.subject_state.h_states[0])


def test_native_runtime_hot_swap_preserves_identity_ledger_and_state(tmp_path: Path) -> None:
    torch.manual_seed(22)
    m1 = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    m1.grow_stateful_units_svd_neutral_(0, 8, seed=22)
    ckpt1 = tmp_path / "ckpt_v1.pt"
    _save_training_ckpt(m1, ckpt1, opt_step=100, best_val_loss=2.0)

    state_dir = tmp_path / "hotswap_state"
    rt = Seed.open_native_runtime(ckpt1, state_dir=state_dir, subject_id="subj-hotswap")
    hs_score = [1.0]

    def _apply_hs(_planes: list[str]) -> None:
        hs_score[0] = 1.04

    hs_out = rt.propose_and_execute_action(
        "act_hs_1",
        idempotency_key="idem_hs_1",
        intent_digest="dig_hs_1",
        executor_fn=lambda: {"receipt_id": "rc_hs_1", "authorized": True},
        reward=0.05,
        eval_old_fn=lambda: 1.0,
        eval_new_fn=lambda: hs_score[0],
        apply_learning_fn=_apply_hs,
    )
    assert hs_out["learning_receipt"].accepted is True
    rt.observe_and_respond("测试连续状态", max_new_bytes=12, temperature=0.3)
    h0 = rt.subject_state.h_states[0].clone()
    z0 = rt.subject_state.unit_z[0].clone()
    assert rt.logical_tick == 1

    # Second checkpoint grows group 0 by another 8 units
    m1.grow_stateful_units_svd_neutral_(0, 8, seed=33)
    ckpt2 = tmp_path / "ckpt_v2.pt"
    _save_training_ckpt(m1, ckpt2, opt_step=250, best_val_loss=1.8)

    swap_receipt = rt.hot_swap_backbone_checkpoint(ckpt2, preserve_subject_state=True)
    assert swap_receipt["subject_id"] == "subj-hotswap"
    assert swap_receipt["logical_tick"] == 1
    assert swap_receipt["new_params"] > swap_receipt["prev_params"]
    assert rt.backbone_checkpoint_meta["opt_step"] == 250
    assert rt.logical_tick == 1
    assert "ext:act_hs_1:rc_hs_1" in rt.outcome_router.settled_event_ids
    assert "act_hs_1" in rt.action_ledger.records
    assert torch.equal(rt.subject_state.h_states[0], h0)
    assert rt.subject_state.unit_z[0].shape[1] == z0.shape[1] + 8
    assert torch.equal(rt.subject_state.unit_z[0][:, : z0.shape[1]], z0)


def test_live_cloud_best_pt_boots_in_native_runtime(tmp_path: Path) -> None:
    live_ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not live_ckpt.is_file():
        pytest.skip("Migrated cloud best.pt not present in workspace")

    state_dir = tmp_path / "live_state"
    rt = Seed.open_native_runtime(
        live_ckpt,
        state_dir=state_dir,
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="taiji-v4-l4-live",
    )
    init_params = rt.backbone.count_parameters()
    assert init_params >= 20_000_000
    assert len(rt.backbone.growth_lineage) >= 2
    assert int(rt.backbone_checkpoint_meta["opt_step"]) >= 3750

    out = rt.observe_and_respond("清晨的阳光洒在湖面上，", max_new_bytes=48, temperature=0.35)
    assert isinstance(out["text"], str) and len(out["text"]) > 0
    assert "\ufffd" not in out["text"]
    assert out["logical_tick"] == 1

    snap = rt.save(tmp_path / "live_runtime_snap.pt")
    rt2 = TaijiNativeRuntime.load(snap, state_dir=state_dir)
    assert rt2.backbone.count_parameters() == init_params
    assert rt2.logical_tick == 1
    assert rt2.subject_id == "taiji-v4-l4-live"
    assert torch.equal(rt2.subject_state.h_states[0], rt.subject_state.h_states[0])
