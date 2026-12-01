"""Perturbation vs genuine capacity-pressure tests for Taiji autonomous growth."""

from __future__ import annotations

import torch

from taiji.native_cognitive_backbone import NativeBackboneConfig, TaijiNativeCognitiveBackbone
from taiji.native_growth_controller import NativeGrowthController, NativeGrowthPolicy
from taiji.plastic_growth import GrowthPressureController


def _tiny_model() -> TaijiNativeCognitiveBackbone:
    cfg = NativeBackboneConfig(
        d_model=32,
        patch_size=4,
        n_stages=1,
        n_groups=2,
        group_units=[16, 16],
        rec_rank=8,
        use_working_attn=False,
        use_fast_memory=False,
        max_seq_bytes=32,
    )
    return TaijiNativeCognitiveBackbone(cfg)


def test_ols_trend_rejects_endpoint_jitter_and_v4_decay() -> None:
    """Real v4 step 13000-14000 decay and single-point rebound must NOT trigger growth."""
    ctrl = GrowthPressureController(window=5, plateau_eps=0.005, error_threshold=0.25)
    v4_seq = [1.3630, 1.3587, 1.3530, 1.3491, 1.3497]
    assert [ctrl.observe(v) for v in v4_seq] == [0, 0, 0, 0, 0]
    assert ctrl.last_diagnostics["reason"] == "val_still_improving"

    # Single noisy spike at the end of a downward trend (endpoint diff = 0.002 < 0.005)
    ctrl_jitter = GrowthPressureController(window=5, plateau_eps=0.005, error_threshold=0.25)
    jitter_seq = [1.520, 1.510, 1.502, 1.495, 1.518]
    assert [ctrl_jitter.observe(v) for v in jitter_seq] == [0, 0, 0, 0, 0]
    assert ctrl_jitter.last_diagnostics["val_ols_improvement"] >= 0.005

    # Genuine flat plateau triggers cleanly
    ctrl_flat = GrowthPressureController(window=5, plateau_eps=0.005, error_threshold=0.25)
    flat_seq = [1.450, 1.449, 1.451, 1.449, 1.450]
    outs = [ctrl_flat.observe(v) for v in flat_seq]
    assert outs == [0, 0, 0, 0, 24]
    assert ctrl_flat.last_diagnostics["reason"] == "genuine_plateau"


def test_dual_plateau_blocks_overfitting_and_lr_tail_suppression() -> None:
    """Flat val_loss with dropping train_loss is overfitting/noise, not capacity pressure."""
    model = _tiny_model()
    policy = NativeGrowthPolicy(
        patience_evals=5,
        cooldown_evals=0,
        min_lr_ratio_for_growth=0.25,
    )
    ctrl = NativeGrowthController(policy, error_threshold=0.25, min_delta=0.005)

    # 1. Val flat, train still dropping -> blocked as train_still_improving
    for step, (vl, tl) in enumerate(
        [(1.45, 1.30), (1.45, 1.28), (1.45, 1.26), (1.45, 1.24), (1.45, 1.22)],
        start=1,
    ):
        prop = ctrl.propose_action(model, vl, step=step, train_loss=tl, lr_ratio=0.8)
        assert prop["action"] == "no_grow"
    assert prop["reason"] == "train_still_improving"

    # 2. Cosine LR tail (lr_ratio < 0.25) -> suppressed even on flat train & val
    ctrl_lr = NativeGrowthController(policy, error_threshold=0.25, min_delta=0.005)
    for step in range(1, 6):
        prop = ctrl_lr.propose_action(model, 1.45, step=step, train_loss=1.22, lr_ratio=0.15)
        assert prop["action"] == "no_grow"
    assert prop["reason"] == "lr_tail_suppressed"

    # 3. LR scaling: at lr_ratio=0.5, eff_eps=0.0025 so a 0.0035 drop is still improving
    ctrl_scale = NativeGrowthController(policy, error_threshold=0.25, min_delta=0.005)
    for step, v in enumerate([1.4500, 1.4491, 1.4482, 1.4473, 1.4465], start=1):
        prop = ctrl_scale.propose_action(model, v, step=step, train_loss=v, lr_ratio=0.5)
        assert prop["action"] == "no_grow"
    assert prop["reason"] == "train_still_improving"

    # 4. Both train and val genuinely plateaued at healthy lr_ratio -> triggers!
    ctrl_ok = NativeGrowthController(policy, error_threshold=0.25, min_delta=0.005)
    for step, (vl, tl) in enumerate(
        [(1.450, 1.220), (1.450, 1.220), (1.449, 1.219), (1.450, 1.220), (1.449, 1.219)],
        start=1,
    ):
        prop = ctrl_ok.propose_action(model, vl, step=step, train_loss=tl, lr_ratio=0.8)
    assert prop["action"] == "grow_stateful_units_svd"
    assert prop["pressure_diagnostics"]["reason"] == "genuine_plateau"


def test_cross_batch_coherence_rejects_perturbation_and_accepts_systematic_pressure() -> None:
    """Incoherent random noise across batches is rejected; coherent systematic error passes."""
    torch.manual_seed(42)
    model = _tiny_model()
    policy = NativeGrowthPolicy(
        patience_evals=1,
        cooldown_evals=0,
        min_credit_coherence=0.20,
        min_gain=-1.0,
        max_retention_drop=1.0,
    )

    # A. Pure random i.i.d. perturbation batches (independent random bytes & labels)
    gen = torch.Generator().manual_seed(123)
    noise_batches = [
        (
            torch.randint(0, 256, (2, 16), generator=gen),
            torch.randint(0, 256, (2, 16), generator=gen),
        )
        for _ in range(4)
    ]
    ctrl_noise = NativeGrowthController(policy, error_threshold=0.1, min_delta=0.005)
    prop_noise = ctrl_noise.propose_action(model, 1.5, step=1)
    assert prop_noise["action"] == "grow_stateful_units_svd"
    same_model, rec_noise = ctrl_noise.run_shadow_growth_cycle(
        model,
        prop_noise,
        adapt_fn=lambda m: None,
        eval_old_fn=lambda m: -1.0,
        eval_new_fn=lambda m: -1.0,
        probe_batches=noise_batches,
        seed=1,
    )
    assert same_model is model
    assert rec_noise["accepted"] is False
    assert rec_noise["reject_reason"].startswith("incoherent_perturbation:")
    assert rec_noise["selected_coherence"] < 0.20
    # Budget must be refunded on coherence rejection
    assert ctrl_noise.pressure.growth_events == 0

    # B. Systematic shared bottleneck across independent batches (consistent structured pattern)
    base_pattern = torch.tensor([65, 66, 67, 68, 69, 70, 71, 72] * 2, dtype=torch.long)
    sys_batches = []
    for _ in range(4):
        x_b = base_pattern.unsqueeze(0).repeat(2, 1)
        # Small position jitter / variation while keeping shared underlying rule
        y_b = torch.roll(x_b, shifts=-1, dims=1)
        sys_batches.append((x_b, y_b))

    ctrl_sys = NativeGrowthController(policy, error_threshold=0.1, min_delta=0.005)
    prop_sys = ctrl_sys.propose_action(model, 1.5, step=1)
    assert prop_sys["action"] == "grow_stateful_units_svd"
    grown_model, rec_sys = ctrl_sys.run_shadow_growth_cycle(
        model,
        prop_sys,
        adapt_fn=lambda m: None,
        eval_old_fn=lambda m: -1.0,
        eval_new_fn=lambda m: -0.9,
        sample_input=sys_batches[0][0][:1],
        probe_batches=sys_batches,
        seed=2,
    )
    assert rec_sys["accepted"] is True
    assert rec_sys["selected_coherence"] >= 0.20
    assert grown_model.count_parameters() > model.count_parameters()
    assert rec_sys["birth_max_abs_diff"] < 1e-4
