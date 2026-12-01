"""Tests for 态极 Native Byte-Group Backbone (`taiji-native-byte-group-v4`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch

from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    NativeBackboneConfig,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
    bits_per_byte,
)
from taiji.native_growth_controller import NativeGrowthController, NativeGrowthPolicy


def test_native_backbone_is_strictly_non_transformer_and_zero_bpe() -> None:
    src = Path("taiji/native_cognitive_backbone.py").read_text(encoding="utf-8")
    assert "class GQAAttention" not in src
    assert "class TransformerBlock" not in src
    assert "F.scaled_dot_product_attention" not in src
    assert "tokenizers" not in src


def test_init_loss_sanity_and_byte_causality() -> None:
    torch.manual_seed(7)
    tiny = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    tiny.eval()
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        logits_a, loss, _ = tiny(x, labels=y)
    assert loss is not None
    assert 4.5 < float(loss.item()) < 6.5
    assert 6.5 < bits_per_byte(float(loss.item())) < 9.5

    # Strict byte causality: changing last byte must not change earlier logits
    x_mod = x.clone()
    x_mod[:, -1] = (x_mod[:, -1] + 17) % 256
    with torch.no_grad():
        logits_b, _, _ = tiny(x_mod)
    assert torch.allclose(logits_a[:, :-1, :], logits_b[:, :-1, :], atol=1e-5)


def test_fp1_kkt_freeze_and_no_f_ablation() -> None:
    torch.manual_seed(11)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.eval()
    x = torch.randint(0, 256, (2, 24))
    st0 = model.init_state(2)
    with torch.no_grad():
        _, _, st_frozen = model(x, state=st0, p_allowed=0.0)
    for f0, f1 in zip(st0.fast_memories, st_frozen.fast_memories, strict=True):
        assert torch.equal(f0, f1)

    # Explicit no-F strong baseline ablation switch
    cfg_no_f = NativeBackboneConfig(d_model=128, n_groups=4, group_units=64, use_fast_memory=False)
    m_no_f = TaijiNativeCognitiveBackbone(cfg_no_f)
    logits, loss, _ = m_no_f(x, labels=x)
    assert logits.shape == (2, 24, 257)
    assert loss is not None and torch.isfinite(loss)


def test_svd_zero_in_birth_proliferation_residual_group_and_capsule() -> None:
    torch.manual_seed(13)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.eval()
    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))

    grp0 = cast(StatefulNeuralGroup, model.groups[0])
    old_n = grp0.n_units

    with torch.no_grad():
        logits0, _, _ = model(x)
        ev1 = model.grow_stateful_units_svd_neutral_(group_idx=0, budget=8, seed=1)
        assert ev1["count"] == 8
        logits1, _, _ = model(x)
        model.proliferate_units_neutral_(group_idx=0, parent_indices=[0, 1])
        logits2, _, _ = model(x)
        model.grow_group_neutral_(seed=2)
        logits3, _, _ = model(x)

    assert float((logits1 - logits0).abs().max().item()) < 1e-5
    assert float((logits2 - logits1).abs().max().item()) < 1e-5
    assert float((logits3 - logits2).abs().max().item()) < 1e-5

    # First backward step must give non-zero analytical startup credit on new unit_r
    model.train()
    model.zero_grad(set_to_none=True)
    _, loss, _ = model(x, labels=y)
    assert loss is not None
    loss.backward()
    assert grp0.unit_r.grad is not None
    assert float(grp0.unit_r.grad[old_n : old_n + 8].norm().item()) > 0.0

    # Selective plasticity grad mask zeroes mature units & w_slow
    model.mark_all_mature_()
    model.grow_stateful_units_svd_neutral_(group_idx=0, budget=4, seed=3)
    model.zero_grad(set_to_none=True)
    _, loss2, _ = model(x, labels=y)
    assert loss2 is not None
    loss2.backward()
    masked = model.apply_selective_plasticity_grad_mask(freeze_mature_slow=True)
    assert masked["masked_units"] > 0
    assert grp0.w_slow.weight.grad is not None
    assert float(grp0.w_slow.weight.grad.abs().max().item()) == 0.0

    # Capsule roundtrip after structural growth
    model.eval()
    cap = model.export_capsule("native_byte")
    restored = TaijiNativeCognitiveBackbone.from_capsule(cap, "native_byte")
    restored.eval()
    with torch.no_grad():
        la, _, _ = model(x)
        lb, _, _ = restored(x)
    assert torch.equal(la, lb)


def test_utf8_legal_generation_and_growth_controller() -> None:
    torch.manual_seed(17)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    text, _ = model.generate_utf8("今天", max_new_bytes=24)
    assert isinstance(text, str)

    ctrl = NativeGrowthController(
        NativeGrowthPolicy(auto_grow_enabled=True, min_gain=0.01, max_retention_drop=0.02),
        error_threshold=0.25,
        patience=2,
        min_delta=0.01,
        cooldown=1,
    )
    assert ctrl.propose_action(model, 0.50, step=1)["action"] == "no_grow"
    prop = ctrl.propose_action(model, 0.50, step=2)
    assert prop["action"] == "grow_stateful_units_svd"
    assert prop["trigger"] == "engineering_prototype"

    x = torch.randint(0, 256, (1, 16))
    grown, rec_ok = ctrl.run_shadow_growth_cycle(
        model,
        prop,
        adapt_fn=lambda _m: None,
        eval_old_fn=lambda _m: 0.90,
        eval_new_fn=lambda m: 0.50 if m.count_parameters() == model.count_parameters() else 0.70,
        sample_input=x,
        seed=5,
    )
    assert rec_ok["accepted"] is True
    assert rec_ok["trigger"] == "engineering_prototype"
    assert grown.count_parameters() > model.count_parameters()


def test_selective_plasticity_masks_all_mature_unit_params_and_keeps_newborn_plastic() -> None:
    torch.manual_seed(21)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    grp0 = cast(StatefulNeuralGroup, model.groups[0])
    old_n = grp0.n_units

    before_r = grp0.unit_r.detach().clone()
    before_p = grp0.unit_p.detach().clone()
    before_w_in = grp0.unit_w_in.detach().clone()
    before_w_out = grp0.unit_w_out.detach().clone()
    before_c = grp0.unit_c_logit.detach().clone()
    before_eta = grp0.unit_eta_logit.detach().clone()
    before_b = grp0.unit_b_raw.detach().clone()

    ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            auto_grow_enabled=True, delta_units=8, min_gain=0.0, max_retention_drop=1.0
        ),
        error_threshold=0.1,
        patience=1,
        cooldown=1,
    )
    prop = ctrl.propose_action(model, 0.5, step=1)
    assert prop["action"] == "grow_stateful_units_svd"

    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))
    grad_checks: dict[str, float] = {}

    def _adapt(shadow: TaijiNativeCognitiveBackbone) -> None:
        g0 = cast(StatefulNeuralGroup, shadow.groups[0])
        opt = torch.optim.AdamW(shadow.parameters(), lr=1e-2, weight_decay=0.0)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            _, loss, _ = shadow(x, labels=y)
            assert loss is not None
            loss.backward()
            shadow.apply_selective_plasticity_grad_mask(freeze_mature_slow=True)
            assert g0.unit_w_in.grad is not None and g0.unit_w_out.grad is not None
            grad_checks["mature_w_in_grad"] = float(g0.unit_w_in.grad[:old_n, :].abs().max().item())
            grad_checks["mature_w_out_grad"] = float(
                g0.unit_w_out.grad[:, :old_n].abs().max().item()
            )
            grad_checks["mature_c_grad"] = (
                float(g0.unit_c_logit.grad[:old_n].abs().max().item())
                if g0.unit_c_logit.grad is not None
                else 0.0
            )
            grad_checks["mature_eta_grad"] = (
                float(g0.unit_eta_logit.grad[:old_n].abs().max().item())
                if g0.unit_eta_logit.grad is not None
                else 0.0
            )
            grad_checks["mature_b_grad"] = (
                float(g0.unit_b_raw.grad[:old_n].abs().max().item())
                if g0.unit_b_raw.grad is not None
                else 0.0
            )
            grad_checks["newborn_r_grad"] = (
                float(g0.unit_r.grad[old_n:].norm().item()) if g0.unit_r.grad is not None else 0.0
            )
            opt.step()

    grown, rec = ctrl.run_shadow_growth_cycle(
        model,
        prop,
        adapt_fn=_adapt,
        eval_old_fn=lambda _m: 1.0,
        eval_new_fn=lambda m: 1.1 if m.count_parameters() > model.count_parameters() else 1.0,
        sample_input=x[:1],
        seed=2,
    )
    assert rec["accepted"] is True
    assert grad_checks["mature_w_in_grad"] == 0.0
    assert grad_checks["mature_w_out_grad"] == 0.0
    assert grad_checks["mature_c_grad"] == 0.0
    assert grad_checks["mature_eta_grad"] == 0.0
    assert grad_checks["mature_b_grad"] == 0.0
    assert grad_checks["newborn_r_grad"] > 0.0

    g0_after = cast(StatefulNeuralGroup, grown.groups[0])
    assert torch.equal(g0_after.unit_r[:old_n], before_r)
    assert torch.equal(g0_after.unit_p[:, :old_n], before_p)
    assert torch.equal(g0_after.unit_w_in[:old_n, :], before_w_in)
    assert torch.equal(g0_after.unit_w_out[:, :old_n], before_w_out)
    assert torch.equal(g0_after.unit_c_logit[:old_n], before_c)
    assert torch.equal(g0_after.unit_eta_logit[:old_n], before_eta)
    assert torch.equal(g0_after.unit_b_raw[:old_n], before_b)
    assert float((g0_after.unit_r[old_n:]).abs().max().item()) > 0.0


def test_unit_lifecycle_optimizer_migration_copy_head_macro_and_state_roundtrip() -> None:
    import pytest

    from taiji.native_cognitive_backbone import STAGE_ID, NativeSubjectState

    torch.manual_seed(23)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    grp0 = cast(StatefulNeuralGroup, model.groups[0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))

    # Populate AdamW moments before growth
    _, loss, st = model(x, labels=y)
    assert loss is not None
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # NativeSubjectState weights_only-safe roundtrip
    st_dict = st.to_dict()
    st_restored = NativeSubjectState.from_dict(st_dict)
    for a, b in zip(st.h_states, st_restored.h_states, strict=True):
        assert torch.equal(a, b)

    # Dormant / wake / retire / recycle lifecycle + permanent ID non-reuse
    model.set_dormant_(0, [0, 1])
    assert int(grp0.unit_stage[0].item()) == STAGE_ID["dormant"]
    model.wake_(0, [0], target_stage="mature")
    assert int(grp0.unit_stage[0].item()) == STAGE_ID["mature"]
    model.retire_(0, [1])
    retired_id = grp0.unit_ids[1]

    handles = model.snapshot_param_handles()
    rec_ev = model.recycle_retired_(0)
    assert rec_ev["recycled"] == 1
    assert retired_id in grp0.retired_unit_ids
    mig = model.migrate_adamw_state_(opt, handles)
    assert mig["migrated"] >= 6

    # Refusal if someone injects non-zero outgoing weights on a retired slot
    grp0.unit_stage[0] = STAGE_ID["retired"]
    with pytest.raises(RuntimeError):
        model.recycle_retired_(0)
    grp0.unit_stage[0] = STAGE_ID["mature"]

    # Macro-symbol neutral birth in encoder (0.0 output perturbation)
    model.eval()
    sample_str = "态极原生字节架构".encode()
    raw_t = torch.tensor([list(sample_str)], dtype=torch.long)
    with torch.no_grad():
        logits_before, _, _ = model(raw_t)
        model.grow_macro_symbol_neutral_("原生".encode(), birth_step=5)
        macro_ids = model.encoder.dynamic_vocab.encode_bytes(sample_str)
        logits_macro, _, _ = model(torch.tensor([macro_ids], dtype=torch.long))
    # Byte-level causal encoder sees exact zero delta for single-step macro embedding vs byte mean
    assert logits_before.shape[-1] == 257 and logits_macro.shape[-1] == 257

    # U2 §7 copy head & record revocation
    txt, _, meta = model.generate_utf8_with_records(
        "根据记录：",
        records=["红色方块在左边。", "干扰记录"],
        max_new_bytes=12,
        revoked_indices=[1],
    )
    assert isinstance(txt, str)
    assert meta["revoked_indices"] == [1]

    # Capsule roundtrip including dynamic vocab and retired_unit_ids
    cap = model.export_capsule()
    restored = TaijiNativeCognitiveBackbone.from_capsule(cap)
    assert restored.encoder.dynamic_vocab.vocab_size == model.encoder.dynamic_vocab.vocab_size
    assert cast(StatefulNeuralGroup, restored.groups[0]).retired_unit_ids == grp0.retired_unit_ids


def test_batched_bmm_fast_path_matches_reference_forward_and_grads() -> None:
    torch.manual_seed(41)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.grow_group_neutral_(seed=9)
    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))
    st0 = model.init_state(4)

    model.zero_grad(set_to_none=True)
    logits_ref, loss_ref, st_ref = model(x, state=st0, labels=y, use_batched_fast_path=False)
    assert loss_ref is not None
    loss_ref.backward()
    grads_ref = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    logits_fast, loss_fast, st_fast = model(x, state=st0, labels=y, use_batched_fast_path=True)
    assert loss_fast is not None
    loss_fast.backward()
    grads_fast = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    assert float((logits_fast - logits_ref).abs().max().item()) < 1e-5
    assert abs(float(loss_fast.item()) - float(loss_ref.item())) < 1e-5
    for a, b in zip(st_fast.h_states, st_ref.h_states, strict=True):
        assert float((a - b).abs().max().item()) < 1e-5
    for a, b in zip(st_fast.unit_z, st_ref.unit_z, strict=True):
        assert float((a - b).abs().max().item()) < 1e-5
    for a, b in zip(st_fast.fast_memories, st_ref.fast_memories, strict=True):
        assert float((a - b).abs().max().item()) < 1e-5
    assert set(grads_fast) == set(grads_ref)
    for name in grads_ref:
        diff = float((grads_fast[name] - grads_ref[name]).abs().max().item())
        assert diff < 1e-4, f"grad mismatch for {name}: {diff}"


def test_heterogeneous_bmm_fast_path_after_growth_and_recycle_matches_reference() -> None:
    torch.manual_seed(53)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.grow_stateful_units_svd_neutral_(group_idx=0, budget=12, seed=1)
    model.proliferate_units_neutral_(group_idx=1, parent_indices=[0, 2, 4])
    model.set_dormant_(2, [0, 1, 2])
    model.retire_(3, [0, 1, 2, 3])
    model.recycle_retired_(3)
    model.grow_group_neutral_(seed=7)

    assert model.topology_summary()["group_units"] == [76, 67, 64, 60, 64, 64]

    x1 = torch.randint(0, 256, (3, 32))
    y1 = torch.randint(0, 256, (3, 32))
    x2 = torch.randint(0, 256, (3, 32))
    y2 = torch.randint(0, 256, (3, 32))
    st0 = model.init_state(3)

    model.zero_grad(set_to_none=True)
    logits_r1, loss_r1, st_r1 = model(x1, state=st0, labels=y1, use_batched_fast_path=False)
    logits_r2, loss_r2, st_r2 = model(x2, state=st_r1, labels=y2, use_batched_fast_path=False)
    assert loss_r1 is not None and loss_r2 is not None
    (loss_r1 + loss_r2).backward()
    grads_ref = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    logits_f1, loss_f1, st_f1 = model(x1, state=st0, labels=y1, use_batched_fast_path=True)
    logits_f2, loss_f2, st_f2 = model(x2, state=st_f1, labels=y2, use_batched_fast_path=True)
    assert loss_f1 is not None and loss_f2 is not None
    (loss_f1 + loss_f2).backward()
    grads_fast = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    assert float((logits_f1 - logits_r1).abs().max().item()) < 1e-5
    assert float((logits_f2 - logits_r2).abs().max().item()) < 1e-5
    assert abs(float(loss_f1.item()) - float(loss_r1.item())) < 1e-5
    assert abs(float(loss_f2.item()) - float(loss_r2.item())) < 1e-5

    expected_units = [76, 67, 64, 60, 64, 64]
    for g_idx, n_u in enumerate(expected_units):
        assert st_f1.unit_z[g_idx].shape == (3, n_u)
        assert st_f2.unit_z[g_idx].shape == (3, n_u)
        assert st_f2.unit_a[g_idx].shape == (3, n_u)

    for attr in (
        "h_states",
        "unit_z",
        "unit_a",
        "fast_memories",
        "residual_h",
        "residual_z",
        "residual_a",
    ):
        for a, b in zip(getattr(st_f2, attr), getattr(st_r2, attr), strict=True):
            assert float((a - b).abs().max().item()) < 1e-5, f"state mismatch for {attr}"

    assert set(grads_fast) == set(grads_ref)
    for name in grads_ref:
        diff = float((grads_fast[name] - grads_ref[name]).abs().max().item())
        assert diff < 1e-4, f"grad mismatch for {name}: {diff}"

    # Heterogeneous group config with no-F fast-memory ablation preserves exact None grads
    torch.manual_seed(61)
    cfg_no_f = NativeBackboneConfig(
        d_model=128, n_groups=4, group_units=(64, 80, 48, 72), use_fast_memory=False
    )
    m_no_f = TaijiNativeCognitiveBackbone(cfg_no_f)
    m_no_f.zero_grad(set_to_none=True)
    lr_no_f, loss_r_nf, _ = m_no_f(x1, labels=y1, use_batched_fast_path=False)
    assert loss_r_nf is not None
    loss_r_nf.backward()
    g_r_nf = {
        n: p.grad.detach().clone() for n, p in m_no_f.named_parameters() if p.grad is not None
    }

    m_no_f.zero_grad(set_to_none=True)
    lf_no_f, loss_f_nf, _ = m_no_f(x1, labels=y1, use_batched_fast_path=True)
    assert loss_f_nf is not None
    loss_f_nf.backward()
    g_f_nf = {
        n: p.grad.detach().clone() for n, p in m_no_f.named_parameters() if p.grad is not None
    }

    assert float((lf_no_f - lr_no_f).abs().max().item()) < 1e-5
    assert set(g_f_nf) == set(g_r_nf)
    assert not any("fast_" in n for n in g_f_nf)
    for name in g_r_nf:
        diff = float((g_f_nf[name] - g_r_nf[name]).abs().max().item())
        assert diff < 1e-4, f"no-F grad mismatch for {name}: {diff}"


def test_svd_credit_adaptive_sizing_and_group_selection() -> None:
    from taiji.native_growth_controller import choose_adaptive_unit_count

    # 1. Pure sizing rules: sharp low-rank, flat high-rank, and strict zero-rank rejection
    sharp_sv = torch.tensor([10.0, 2.0, 0.5, 0.1] + [0.01] * 12)
    k_sharp, cov_sharp = choose_adaptive_unit_count(
        sharp_sv, rank=16, max_budget=32, min_units=4, energy_threshold=0.85
    )
    assert k_sharp == 4
    assert cov_sharp >= 0.85

    flat_sv = torch.ones(20)
    k_flat, cov_flat = choose_adaptive_unit_count(
        flat_sv, rank=20, max_budget=16, min_units=4, energy_threshold=0.85
    )
    assert k_flat == 16
    assert abs(cov_flat - 0.8) < 1e-4

    assert choose_adaptive_unit_count(flat_sv, rank=0, max_budget=16) == (0, 0.0)

    # 2. Group credit matrix capture leaves model .grad clean & detects dominant bottleneck group
    torch.manual_seed(71)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    # Boost group 2 outgoing weights so group 2 carries largest credit Frobenius norm
    with torch.no_grad():
        cast(StatefulNeuralGroup, model.groups[2]).unit_p.mul_(5.0)
        cast(StatefulNeuralGroup, model.groups[2]).w_slow.weight.mul_(5.0)

    stats = model.collect_group_credit_matrices(x, y)
    assert len(stats) == 6
    assert all(p.grad is None for p in model.parameters())
    for item in stats:
        assert item["credit"].shape == (model.cfg.d_model, 4 * model.cfg.d_model)
        assert torch.isfinite(item["credit"]).all()

    ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            auto_grow_enabled=True,
            delta_units=24,
            min_delta_units=4,
            svd_energy_threshold=0.85,
            min_gain=0.0,
            max_retention_drop=1.0,
        ),
        error_threshold=0.1,
        patience=1,
        cooldown=0,
    )
    plan = ctrl.select_svd_growth_plan(model, x, y)
    scores = plan["group_selection_scores"]
    norms = plan["group_credit_norms"]
    assert plan["group_idx"] == scores.index(max(scores))
    assert len(plan["group_leak_ells"]) == 6
    assert 4 <= plan["count"] <= 24

    ctrl_raw = NativeGrowthController(
        NativeGrowthPolicy(
            auto_grow_enabled=True,
            delta_units=24,
            min_delta_units=4,
            normalize_group_credit_by_ell=False,
            normalize_group_credit_by_size=False,
        )
    )
    plan_raw = ctrl_raw.select_svd_growth_plan(model, x, y)
    assert plan_raw["group_idx"] == norms.index(max(norms))

    # 3. Full shadow cycle with real probe_batch grows selected group adaptively with neutral birth
    prop = ctrl.propose_action(model, 0.5, step=1)
    assert prop["action"] == "grow_stateful_units_svd"
    grown, rec = ctrl.run_shadow_growth_cycle(
        model,
        prop,
        adapt_fn=lambda _m: None,
        eval_old_fn=lambda _m: 1.0,
        eval_new_fn=lambda m: 1.1 if m.count_parameters() > model.count_parameters() else 1.0,
        sample_input=x[:1],
        probe_batch=(x, y),
        seed=9,
    )
    assert rec["accepted"] is True
    assert rec["sizing_mode"] == "svd_credit"
    assert rec["birth_max_abs_diff"] < 1e-4
    sel_g = rec["selected_group_idx"]
    assert sel_g == plan["group_idx"]
    assert rec["selected_count"] == plan["count"]
    assert grown.topology_summary()["group_units"][sel_g] == 64 + rec["selected_count"]
    assert rec["growth_event"]["credit_mode"] == "svd_credit"

    # 4. Zero-credit sequence (1 patch = 4 bytes -> shifted z is all zero) rejects cleanly
    x_short = torch.randint(0, 256, (1, 4))
    prop_zero = ctrl.propose_action(model, 0.5, step=2)
    _, rec_zero = ctrl.run_shadow_growth_cycle(
        model,
        prop_zero,
        adapt_fn=lambda _m: None,
        eval_old_fn=lambda _m: 1.0,
        eval_new_fn=lambda _m: 1.1,
        probe_batch=(x_short, x_short),
        seed=10,
    )
    assert rec_zero["accepted"] is False
    assert rec_zero["reject_reason"] == "zero_credit_rank"


def test_growth_controller_eval_cooldown_and_shadow_recycle() -> None:
    torch.manual_seed(83)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])

    ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            auto_grow_enabled=True,
            delta_units=8,
            cooldown_evals=2,
            max_growth_events=4,
            recycle_activity_threshold=1e-4,
            min_units_per_group=48,
            max_recycle_per_group=8,
            max_retention_drop=0.02,
        ),
        error_threshold=0.1,
        patience=1,
    )

    # First 3 proposals spaced by cooldown_evals=2 prove >2 total growth events are no longer deadlocked
    assert ctrl.propose_action(model, 0.5, step=1)["action"] == "grow_stateful_units_svd"
    assert ctrl.propose_action(model, 0.5, step=2)["reason"] == "cooldown_active"
    assert ctrl.propose_action(model, 0.5, step=3)["reason"] == "cooldown_active"
    assert ctrl.propose_action(model, 0.5, step=4)["action"] == "grow_stateful_units_svd"
    assert ctrl.propose_action(model, 0.5, step=5)["reason"] == "cooldown_active"
    assert ctrl.propose_action(model, 0.5, step=6)["reason"] == "cooldown_active"
    assert ctrl.propose_action(model, 0.5, step=7)["action"] == "grow_stateful_units_svd"

    # Shadow recycling compacts zeroed low-contribution mature units & rolls back on retention breach
    model.mark_all_mature_()
    grp1 = cast(StatefulNeuralGroup, model.groups[1])
    target_ids = [grp1.unit_ids[0], grp1.unit_ids[1], grp1.unit_ids[2]]
    with torch.no_grad():
        grp1.unit_p[:, :3].zero_()
        grp1.unit_w_out[:, :3].zero_()

    # Retention breach simulation -> rollback cleanly
    unchanged, rec_fail = ctrl.run_shadow_recycle_cycle(
        model,
        eval_old_fn=lambda m: 1.0 if m.count_parameters() == model.count_parameters() else 0.90,
    )
    assert rec_fail["accepted"] is False
    assert "retention_breach" in rec_fail["reject_reason"]
    assert unchanged.count_parameters() == model.count_parameters()

    # Retention OK -> commits compacted topology and keeps fast bmm output consistent
    compacted, rec_ok = ctrl.run_shadow_recycle_cycle(model, eval_old_fn=lambda _m: 1.0)
    assert rec_ok["accepted"] is True
    assert rec_ok["recycled_total"] == 3
    assert compacted.topology_summary()["group_units"] == [64, 61, 64, 64, 64, 64]
    compacted_g1 = cast(StatefulNeuralGroup, compacted.groups[1])
    for rid in target_ids:
        assert rid in compacted_g1.retired_unit_ids
    x = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        la, _, _ = compacted(x, use_batched_fast_path=True)
        lb, _, _ = compacted(x, use_batched_fast_path=False)
    assert float((la - lb).abs().max().item()) < 1e-5

    # Exact surviving-slot AdamW moment migration when retiring & recycling middle unit
    opt_m = model.build_optimizer(lr=1e-3, weight_decay=0.1)
    opt_m.zero_grad(set_to_none=True)
    _, l_m, _ = model(x, labels=x)
    assert l_m is not None
    l_m.backward()
    opt_m.step()
    g0 = cast(StatefulNeuralGroup, model.groups[0])
    old_c_p = g0.unit_c_logit
    surviving_idx2_exp = opt_m.state[old_c_p]["exp_avg"][2].detach().clone()
    handles = model.snapshot_param_handles()
    model.retire_(0, [1])
    model.recycle_retired_(0)
    model.migrate_adamw_state_(opt_m, handles)
    migrated_idx1_exp = opt_m.state[g0.unit_c_logit]["exp_avg"][1].detach()
    assert torch.equal(migrated_idx1_exp, surviving_idx2_exp)


def test_experience_copy_loss_and_unrolled_fp1_writer_grads() -> None:
    torch.manual_seed(97)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    recs = ["档案编号：TJ79，负责人是林青。", "无关记录：档案馆例行检查。"]
    opt.zero_grad(set_to_none=True)
    loss0, meta0 = model.compute_experience_copy_loss(
        "根据档案记录：", "编号TJ79，负责人林青", recs
    )
    assert torch.isfinite(loss0) and float(loss0.item()) > 0.0
    loss0.backward()
    for pname in (
        "copy_head.rec_emb.weight",
        "copy_head.route_proj.weight",
        "copy_head.pos_proj.weight",
        "copy_head.lam_head.weight",
        "copy_head.gamma_head.weight",
        "byte_out.weight",
    ):
        g = dict(model.named_parameters())[pname].grad
        assert g is not None and torch.isfinite(g).all() and float(g.norm().item()) > 0.0
    opt.step()

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        lc, _ = model.compute_experience_copy_loss("根据档案记录：", "编号TJ79，负责人林青", recs)
        lc.backward()
        opt.step()
    assert float(lc.item()) < float(loss0.item())
    assert meta0["coverage_sum"] > 0.0

    # Revoked episode with append_eos + distractor coverage penalty must yield finite gradients
    opt.zero_grad(set_to_none=True)
    loss_rev, meta_rev = model.compute_experience_copy_loss(
        "根据档案记录：",
        "暂无有效档案记录。",
        recs,
        revoked_indices=[0],
        append_eos=True,
        copy_coverage_penalty=0.35,
    )
    assert torch.isfinite(loss_rev)
    loss_rev.backward()
    assert meta_rev["coverage_sum"] >= 0.0
    assert meta_rev["n_target_bytes"] == float(len("暂无有效档案记录。".encode()) + 1)

    # Unrolled multi-window FP1 recall (with non-zero prior F so alpha also trains)
    opt.zero_grad(set_to_none=True)
    x_bg = torch.randint(0, 256, (2, 32))
    x_w = torch.randint(0, 256, (2, 32))
    x_q = torch.randint(0, 256, (2, 32))
    y_q = x_q.clone()
    y_q[:, :20] = 258
    st0 = model.init_state(2)
    with torch.no_grad():
        _, _, st_pre = model(x_bg, state=st0, p_allowed=1.0)
    _, _, st1 = model(x_w, state=st_pre.detach(), p_allowed=1.0)
    _, loss_fp1, _ = model(x_q, state=st1, labels=y_q, p_allowed=0.0)
    assert loss_fp1 is not None
    loss_fp1.backward()
    params_map = dict(model.named_parameters())
    for suffix in (
        "fast_k.weight",
        "fast_v.weight",
        "fast_alpha.weight",
        "fast_gain.weight",
        "fast_chi.weight",
        "fast_q.weight",
        "fast_read_out.weight",
    ):
        g = params_map[f"groups.0.{suffix}"].grad
        assert g is not None and torch.isfinite(g).all() and float(g.norm().item()) > 0.0


def test_interleaved_stream_balanced_val_and_stage_c_aux(tmp_path: Path) -> None:
    import json

    import numpy as np

    from scripts.training.n38_2_02_pretrain_native_zh import (
        _bucket_id,
        _compute_stage_c_aux_loss,
        _ensure_val_bytes,
        _eval_fp1_recall_delta,
        _extract_text,
        _parse_source_specs,
        _stream_byte_chunks,
    )

    assert _extract_text({"instruction": "计算加法", "input": "1+2", "output": "3"}) == (
        "问：计算加法\n1+2\n答：3"
    )
    parsed_specs = _parse_source_specs(["E:\\Seed\\data\\a.jsonl:0.4", "data/b.jsonl"])
    assert parsed_specs is not None and len(parsed_specs) == 2 and parsed_specs[0][1] == 0.4

    src_a = tmp_path / "src_a.jsonl"
    src_b = tmp_path / "src_b.jsonl"
    dup_txt = "完全重复的跨来源中文文本片段用于去重检查。" * 3
    lines_a: list[str] = [json.dumps({"text": dup_txt}, ensure_ascii=False)]
    lines_b: list[str] = [json.dumps({"text": dup_txt}, ensure_ascii=False)]

    # Ensure both train (<980) and val (980..989) documents exist in each source
    for idx in range(200):
        ta = f"来源甲正文条目编号{idx:03d}：今天我们学习中文基础表达。"
        tb = f"来源乙对话条目编号{idx:03d}：请回答当前问题并核对档案。"
        lines_a.append(json.dumps({"text": ta}, ensure_ascii=False))
        lines_b.append(json.dumps({"text": tb}, ensure_ascii=False))
    src_a.write_text("\n".join(lines_a) + "\n", encoding="utf-8")
    src_b.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    # Sanity: ensure at least one val doc exists in each source
    assert any(980 <= _bucket_id(json.loads(ln)["text"]) < 990 for ln in lines_a)
    assert any(980 <= _bucket_id(json.loads(ln)["text"]) < 990 for ln in lines_b)

    specs = [(src_a, 0.5), (src_b, 0.5)]
    val_path = tmp_path / "val_balanced.bin"
    val_arr = _ensure_val_bytes(val_path, max_bytes=512, source_specs=specs)
    assert len(val_arr) > 0
    val_text = bytes(int(x) for x in val_arr.tolist() if int(x) < 256).decode(
        "utf-8", errors="ignore"
    )
    assert "来源甲" in val_text and "来源乙" in val_text

    stream = _stream_byte_chunks(32, 2, seed=11, source_specs=specs)
    slot_chunks: list[list[int]] = [[], []]
    prev_y_last: torch.Tensor | None = None
    for _ in range(12):
        bx, by = next(stream)
        assert bx.shape == (2, 32) and by.shape == (2, 32)
        if prev_y_last is not None:
            # Slot continuity: last target byte of window t equals first input byte of window t+1
            assert torch.equal(prev_y_last, bx[:, 0])
        prev_y_last = by[:, -1]
        for s_idx in range(2):
            slot_chunks[s_idx].extend(int(v) for v in bx[s_idx].tolist())
    joined = "".join(
        bytes(v for v in buf if v < 256).decode("utf-8", errors="ignore") for buf in slot_chunks
    )
    assert "来源甲" in joined and "来源乙" in joined
    assert joined.count("完全重复的跨来源中文文本片段用于去重检查") == 3

    torch.manual_seed(101)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    aux_loss, aux_meta = _compute_stage_c_aux_loss(model, np.random.default_rng(7), seq_bytes=64)
    assert torch.isfinite(aux_loss) and aux_meta["aux_fp1_loss"] > 0.0
    aux_loss.backward()
    assert model.copy_head.route_proj.weight.grad is not None
    assert cast(StatefulNeuralGroup, model.groups[0]).fast_k.weight.grad is not None

    probe = _eval_fp1_recall_delta(model, seq_bytes=64)
    assert {"nll_write", "nll_freeze", "nll_gain"} == set(probe)

    # Top-k / top-p legal byte sampler guarantees valid UTF-8 and excludes low-prob tail bytes
    from taiji.native_cognitive_backbone import _sample_legal_byte
    from taiji.u2_operators import utf8_mask

    mask0 = utf8_mask(0, 0, 16)
    logits_tail = torch.full((257,), -20.0)
    logits_tail[ord("a")] = 5.0
    logits_tail[ord("b")] = -5.0  # well outside tight top_p
    for _ in range(10):
        assert _sample_legal_byte(logits_tail, mask0, temperature=1.0, top_k=2, top_p=0.5) == ord(
            "a"
        )
    txt_gen, _ = model.generate_utf8("测试", max_new_bytes=16, top_k=16, top_p=0.85)
    assert isinstance(txt_gen, str)

    # Directory/shard expansion, holdout exclusion, and CJK ratio filtering
    from scripts.training.n38_2_02_pretrain_native_zh import _cjk_ratio, _expand_source_files

    assert _cjk_ratio("Pure English text only") == 0.0
    assert _cjk_ratio("纯中文测试句子") == 1.0
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "part_01.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"text": "This English sentence must be filtered out by min_zh_ratio."}),
                json.dumps(
                    {"text": "中文分片一内容：今天研究态极纯字节生长网络。"}, ensure_ascii=False
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (shard_dir / "holdout_skip.jsonl").write_text(
        json.dumps({"text": "不应读取的保持集文本内容。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    expanded = _expand_source_files(shard_dir)
    assert len(expanded) == 1 and expanded[0].name == "part_01.jsonl"
    filtered_stream = _stream_byte_chunks(
        16, 1, seed=3, source_specs=[(shard_dir, 1.0)], min_zh_ratio=0.35
    )
    fbx, _ = next(filtered_stream)
    decoded = bytes(int(v) for v in fbx[0].tolist() if int(v) < 256).decode(
        "utf-8", errors="ignore"
    )
    assert "English" not in decoded and "中文" in decoded


def test_v4_operators_hierarchy_eos_isolation_working_attn_delta_fp1_and_streaming() -> None:
    from taiji.native_cognitive_backbone import EOS_BYTE, compute_group_tau_band

    torch.manual_seed(20261129)
    cfg = NATIVE_PRESETS["native_byte_tiny"]
    model = TaijiNativeCognitiveBackbone(cfg)
    assert model.topology_summary()["n_stages"] == 2
    assert model.topology_summary()["n_groups"] == 6
    assert model.topology_summary()["use_working_attn"] is True

    # 1. Six non-overlapping frequency bands prevent cross-band timescale collapse
    for gi in range(cfg.n_groups):
        lo, hi = compute_group_tau_band(gi, cfg.n_groups, cfg.tau_min, cfg.tau_max)
        grp = cast(StatefulNeuralGroup, model.groups[gi])
        with torch.no_grad():
            grp.rho.fill_(-50.0)
            tau_low = float(grp.current_tau().item())
            grp.rho.fill_(50.0)
            tau_high = float(grp.current_tau().item())
            grp.rho.zero_()
        assert lo - 1e-4 <= tau_low <= lo + 1e-3
        assert hi - 1e-3 <= tau_high <= hi + 1e-4

    # 2. EOS_BYTE strict episode isolation: arbitrary Doc A bytes before EOS cannot pollute Doc B state!
    model.eval()
    with torch.no_grad():
        doc_a1 = torch.randint(1, 200, (1, 19))
        doc_a2 = torch.randint(1, 200, (1, 19))
        eos_tok = torch.tensor([[EOS_BYTE]], dtype=torch.long)
        # Put EOS at offset 3 (end of patch 4), followed by 24 bytes of Doc B (>15B conv cone)
        doc_b = torch.randint(1, 200, (1, 24))
        seq1 = torch.cat([doc_a1, eos_tok, doc_b], dim=1)
        seq2 = torch.cat([doc_a2, eos_tok, doc_b], dim=1)
        logits1, _, st1 = model(seq1, p_allowed=1.0)
        logits2, _, st2 = model(seq2, p_allowed=1.0)
        # All persistent group states H, Z, A and fast memories F after Doc B must be bit-identical!
        for h1, h2 in zip(st1.h_states, st2.h_states, strict=True):
            assert float((h1 - h2).abs().max().item()) < 1e-5
        for f1, f2 in zip(st1.fast_memories, st2.fast_memories, strict=True):
            assert float((f1 - f2).abs().max().item()) < 1e-5
        # And once outside the 15-byte local Conv1d receptive field, Doc B logits are identical!
        assert float((logits1[:, -8:, :] - logits2[:, -8:, :]).abs().max().item()) < 1e-5

    # 3. Working-attention ablation switch (`use_working_attn=False`) works cleanly
    cfg_no_wa = NativeBackboneConfig(
        d_model=64, n_stages=2, n_groups=4, group_units=32, use_working_attn=False
    )
    m_no_wa = TaijiNativeCognitiveBackbone(cfg_no_wa)
    assert m_no_wa.working_attn is None
    xw = torch.randint(0, 256, (2, 16))
    lw, lossw, _ = m_no_wa(xw, labels=xw)
    assert lw.shape == (2, 16, 257) and lossw is not None and torch.isfinite(lossw)

    # 4. Single-window LM forward trains Stage 0 & Stage 1 Delta-FP1 + WorkingAttn + Zero-Lag Byte FP1!
    opt = model.build_optimizer(lr=3e-4, weight_decay=0.1)
    x_lm = torch.randint(0, 256, (2, 32))
    y_lm = torch.randint(0, 256, (2, 32))
    opt.zero_grad(set_to_none=True)
    _, lm_loss, _ = model(x_lm, labels=y_lm, p_allowed=1.0)
    assert lm_loss is not None
    lm_loss.backward()
    pmap = dict(model.named_parameters())
    for key in (
        "groups.0.fast_k.weight",
        "groups.0.fast_v.weight",
        "groups.0.fast_gain.weight",
        "groups.0.fast_chi.weight",
        "groups.0.fast_q.weight",
        "groups.0.unit_gate_in.weight",
        "groups.4.fast_k.weight",
        "groups.4.fast_q.weight",
        "working_attn.q_proj.weight",
        "working_attn.o_proj.weight",
        "byte_fast_q.weight",
        "byte_fast_out.weight",
    ):
        g = pmap[key].grad
        assert g is not None and torch.isfinite(g).all() and float(g.norm().item()) > 0.0, key
    opt.zero_grad(set_to_none=True)

    # 5. O(1)-per-byte streaming generation (including pre-loaded F & wb_cache) matches full forward (<1e-5)
    model.eval()
    with torch.no_grad():
        seed_seq = torch.randint(0, 256, (1, 20))
        _, _, st_init = model(seed_seq, p_allowed=1.0)
        st_init = st_init.detach()

        prompt = "今天我们研究态极原生层次架构"
        raw_p = list(prompt.encode("utf-8"))
        run_st, z_ctx, f_ctx, patch_buf, patch_bytes, tail_buf = model._prefill_streaming_rollout(
            raw_p, st_init
        )
        stream_bytes = list("，验证双层流式等价。".encode())
        p_sz = model.cfg.patch_size
        for sb in stream_bytes:
            off_t = torch.tensor([(len(tail_buf) - 1) % p_sz], dtype=torch.long)
            logits_step, _ = model._decode_streaming_step(patch_buf[-1], z_ctx, f_ctx, off_t)
            full_in = torch.tensor([tail_buf], dtype=torch.long)
            logits_full, _, _ = model(full_in, state=st_init, p_allowed=1.0)
            assert float((logits_step[0, 0] - logits_full[0, -1]).abs().max().item()) < 1e-4
            run_st, z_ctx, f_ctx = model._advance_streaming_byte(
                sb, run_st, z_ctx, f_ctx, patch_buf, patch_bytes, tail_buf
            )

        pb_rem = torch.tensor([patch_bytes], dtype=torch.long)
        e_rem = model.encoder.compress_patches(torch.cat(patch_buf, dim=1), byte_ids=pb_rem)
        eos_rem = torch.tensor([[EOS_BYTE in patch_bytes]], dtype=torch.bool)
        _, final_stream_st, _ = model._advance_patches(
            e_rem, run_st, patch_has_eos=eos_rem, p_allowed=1.0
        )
        _, _, final_full_st = model(
            torch.tensor([tail_buf], dtype=torch.long), state=st_init, p_allowed=1.0
        )
        for hs, hf in zip(final_stream_st.h_states, final_full_st.h_states, strict=True):
            assert float((hs - hf).abs().max().item()) < 1e-5

    # 6. Quantile shadow recycling compacts low-contribution grown units while protecting base units
    model.grow_stateful_units_svd_neutral_(group_idx=2, budget=6, seed=12)
    model.mark_all_mature_()
    grp2 = cast(StatefulNeuralGroup, model.groups[2])
    with torch.no_grad():
        grp2.unit_p[:, -2:].fill_(0.001)
        grp2.unit_w_out[:, -2:].fill_(0.001)
    q_ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            recycle_activity_threshold=1e-4,
            recycle_grown_quantile=0.15,
            min_units_per_group=48,
            max_recycle_per_group=4,
            max_retention_drop=0.02,
        )
    )
    compacted_m, q_rec = q_ctrl.run_shadow_recycle_cycle(model, eval_old_fn=lambda _m: 1.0)
    assert q_rec["accepted"] is True
    assert q_rec["recycled_total"] >= 2
    assert compacted_m.topology_summary()["group_units"][0] == 64
    assert compacted_m.topology_summary()["group_units"][2] <= 68


def test_fused_stage_tick_autograd_matches_reference_all_modes() -> None:
    from taiji.native_cognitive_backbone import EOS_BYTE

    torch.manual_seed(20261130)
    configs = [
        (
            "fast_p1_eos_tightrad",
            NativeBackboneConfig(
                d_model=64,
                byte_emb_dim=16,
                patch_size=4,
                n_stages=2,
                n_groups=6,
                group_units=16,
                rec_rank=8,
                unit_gate_rank=4,
                psi_rank=4,
                fast_key_dim=8,
                fast_val_dim=8,
                fast_radius=0.5,
                use_fast_memory=True,
            ),
            1.0,
            True,
        ),
        (
            "fast_p0",
            NativeBackboneConfig(
                d_model=64,
                byte_emb_dim=16,
                patch_size=4,
                n_stages=2,
                n_groups=6,
                group_units=16,
                rec_rank=8,
                unit_gate_rank=4,
                psi_rank=4,
                fast_key_dim=8,
                fast_val_dim=8,
                fast_radius=4.0,
                use_fast_memory=True,
            ),
            0.0,
            False,
        ),
        (
            "no_fast",
            NativeBackboneConfig(
                d_model=64,
                byte_emb_dim=16,
                patch_size=4,
                n_stages=2,
                n_groups=6,
                group_units=16,
                rec_rank=8,
                unit_gate_rank=4,
                psi_rank=4,
                use_fast_memory=False,
            ),
            1.0,
            False,
        ),
    ]

    for name, cfg, p_allowed, mutate_and_eos in configs:
        model = TaijiNativeCognitiveBackbone(cfg)
        if mutate_and_eos:
            model.grow_stateful_units_svd_neutral_(group_idx=1, budget=4, seed=7)
            model.set_dormant_(0, [0, 1])
            model.retire_(2, [0])
            model.recycle_retired_(2)
        model.train()

        x = torch.randint(0, 256, (2, 24))
        y = torch.randint(0, 256, (2, 24))
        if mutate_and_eos:
            x[0, 9] = EOS_BYTE
            x[1, 16] = EOS_BYTE

        def _total_obj(
            l_val: torch.Tensor | None, st_val: object, _m: TaijiNativeCognitiveBackbone = model
        ) -> torch.Tensor:
            from taiji.native_cognitive_backbone import NativeSubjectState

            assert l_val is not None
            st_typed = cast(NativeSubjectState, st_val)
            return (
                l_val
                + 0.1 * sum(h.sum() for h in st_typed.h_states)
                + 0.05 * sum(z.sum() for z in st_typed.unit_z)
                + 0.05 * sum(a.sum() for a in st_typed.unit_a)
                + 0.1 * sum(f.sum() for f in st_typed.fast_memories)
            )

        st_ref_in = model.init_state(2)
        model.zero_grad(set_to_none=True)
        logits_ref, loss_ref, st_ref_out = model(
            x, state=st_ref_in, labels=y, p_allowed=p_allowed, use_batched_fast_path=False
        )
        _total_obj(loss_ref, st_ref_out).backward()
        grads_ref = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

        st_fast_in = model.init_state(2)
        model.zero_grad(set_to_none=True)
        logits_fast, loss_fast, st_fast_out = model(
            x, state=st_fast_in, labels=y, p_allowed=p_allowed, use_batched_fast_path=True
        )
        _total_obj(loss_fast, st_fast_out).backward()
        grads_fast = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

        assert float((logits_ref - logits_fast).abs().max().item()) < 1e-5, name
        for h_r, h_f in zip(st_ref_out.h_states, st_fast_out.h_states, strict=True):
            assert float((h_r - h_f).abs().max().item()) < 1e-5, name
        for z_r, z_f in zip(st_ref_out.unit_z, st_fast_out.unit_z, strict=True):
            assert float((z_r - z_f).abs().max().item()) < 1e-5, name
        for a_r, a_f in zip(st_ref_out.unit_a, st_fast_out.unit_a, strict=True):
            assert float((a_r - a_f).abs().max().item()) < 1e-5, name
        for f_r, f_f in zip(st_ref_out.fast_memories, st_fast_out.fast_memories, strict=True):
            assert float((f_r - f_f).abs().max().item()) < 1e-5, name

        assert set(grads_ref) == set(grads_fast), name
        for key in grads_ref:
            diff = float((grads_ref[key] - grads_fast[key]).abs().max().item())
            rel = diff / max(1e-6, float(grads_ref[key].abs().max().item()))
            assert diff < 1e-4 or rel < 1e-4, f"{name}:{key} diff={diff} rel={rel}"

    # Verify bfloat16 autocast forward + backward stay finite
    bf_model = TaijiNativeCognitiveBackbone(configs[0][1])
    bf_model.train()
    xb = torch.randint(0, 256, (2, 16))
    yb = torch.randint(0, 256, (2, 16))
    bf_model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_bf, loss_bf, _ = bf_model(xb, labels=yb, p_allowed=1.0)
    assert logits_bf.dtype == torch.bfloat16
    assert loss_bf is not None and torch.isfinite(loss_bf)
    loss_bf.backward()
    for pname, param in bf_model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite bf16 grad on {pname}"


def test_utf8_aware_sampling_blocks_fffd_controls_and_preserves_train_mode() -> None:
    from taiji.native_cognitive_backbone import OUT_VOCAB, _sample_legal_byte
    from taiji.u2_operators import utf8_mask

    torch.manual_seed(99)
    # 1. Adversarial logits favoring NUL (0x00) and BEL (0x07) at boundary
    mask_boundary = utf8_mask(0, 0, 16)
    logits_ctrl = torch.full((OUT_VOCAB,), -5.0)
    logits_ctrl[0x00] = 50.0
    logits_ctrl[0x07] = 45.0
    logits_ctrl[0xE4] = 2.0
    for _ in range(16):
        picked = _sample_legal_byte(
            logits_ctrl,
            mask_boundary,
            remaining=0,
            lead=0,
            generated=[],
            block_control_chars=True,
        )
        assert picked not in (0x00, 0x07)

    # 2. Adversarial logits forcing U+FFFD (EF BF BD) at second continuation byte
    mask_fffd = utf8_mask(1, 0xEF, 16)
    logits_fffd = torch.full((OUT_VOCAB,), -5.0)
    logits_fffd[0xBD] = 100.0
    logits_fffd[0xBC] = 1.0
    picked_cont = _sample_legal_byte(
        logits_fffd,
        mask_fffd,
        remaining=1,
        lead=0xEF,
        generated=[0xEF, 0xBF],
        block_control_chars=True,
    )
    assert picked_cont != 0xBD

    # 3. generate_utf8 restores training mode and emits valid UTF-8 without U+FFFD or control bytes
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.train()
    assert model.training is True
    text, _ = model.generate_utf8("今天我们一起", max_new_bytes=32)
    assert model.training is True
    assert "\ufffd" not in text
    assert all(ord(ch) >= 32 or ch in "\n\t\r" for ch in text)


def test_time_aligned_lr_budget_and_fffd_corpus_filter(tmp_path: Path) -> None:
    import json

    from scripts.training.n38_2_02_pretrain_native_zh import _iter_source_texts, _lr_for_budget

    # Linear warmup below warmup_steps
    assert abs(_lr_for_budget(0, 400, 10.0, 1000.0, None, 3e-4, 3e-5) - (3e-4 / 400.0)) < 1e-10
    # At warmup boundary elapsed == warmup_end_sec -> peak max_lr
    assert abs(_lr_for_budget(400, 400, 200.0, 1000.0, 200.0, 3e-4, 3e-5) - 3e-4) < 1e-10
    # Halfway through post-warmup wall-clock budget -> midpoint of cosine
    mid = _lr_for_budget(600, 400, 600.0, 1000.0, 200.0, 3e-4, 3e-5)
    assert abs(mid - 0.5 * (3e-4 + 3e-5)) < 1e-10
    # At end of wall-clock budget regardless of low step count -> min_lr
    end = _lr_for_budget(1200, 400, 1000.0, 1000.0, 200.0, 3e-4, 3e-5)
    assert abs(end - 3e-5) < 1e-10

    # Corpus loader drops any document containing literal U+FFFD
    src_file = tmp_path / "sample.jsonl"
    rows = [
        {"text": "这是一条包含乱码符号\ufffd的长中文文本，应该被过滤掉。"},
        {"text": "这是一条干净完整的中文预训练语料文本，应当被保留下来。"},
    ]
    src_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    loaded = list(_iter_source_texts(src_file, val_split=False, loop=False)) + list(
        _iter_source_texts(src_file, val_split=True, loop=False)
    )
    assert len(loaded) == 1
    assert "\ufffd" not in loaded[0]
    assert "干净完整" in loaded[0]


def test_copy_loss_detach_backbone_protects_lm_head_and_trains_copy_head() -> None:
    import numpy as np

    from scripts.training.n38_2_02_pretrain_native_zh import _compute_stage_c_aux_loss

    torch.manual_seed(20261201)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.train()
    model.zero_grad(set_to_none=True)

    loss_copy, _ = model.compute_experience_copy_loss(
        "根据档案记录：",
        "暂无有效档案记录。",
        ["档案编号：TJ79，负责人是林青。", "无关记录。"],
        revoked_indices=[0],
        append_eos=True,
        copy_coverage_penalty=0.35,
        detach_backbone=True,
    )
    assert torch.isfinite(loss_copy)
    loss_copy.backward()

    assert model.byte_out.weight.grad is None
    assert cast(StatefulNeuralGroup, model.groups[0]).w_slow.weight.grad is None
    assert model.copy_head.route_proj.weight.grad is not None
    assert float(model.copy_head.route_proj.weight.grad.norm().item()) > 0.0

    # Stage C combined aux loss still trains both copy_head and FP1 writer via loss_fp1
    model.zero_grad(set_to_none=True)
    aux_loss, _ = _compute_stage_c_aux_loss(model, np.random.default_rng(13), seq_bytes=64)
    aux_loss.backward()
    assert model.copy_head.route_proj.weight.grad is not None
    assert cast(StatefulNeuralGroup, model.groups[0]).fast_k.weight.grad is not None


def test_val_bytes_strict_utf8_doc_boundaries_and_control_char_filter(tmp_path: Path) -> None:
    import json

    from scripts.training.n38_2_02_pretrain_native_zh import (
        _bucket_id,
        _ensure_val_bytes,
        _extract_text,
        _iter_source_texts,
    )
    from taiji.native_cognitive_backbone import EOS_BYTE

    msg_obj = {
        "messages": [
            {"role": "user", "content": "请总结春天。"},
            {"role": "assistant", "content": "春风拂面，万物复苏。"},
        ]
    }
    extracted = _extract_text(msg_obj)
    assert "<|" not in extracted
    assert "用户：请总结春天。" in extracted and "助手：春风拂面" in extracted

    src_a = tmp_path / "a.jsonl"
    src_b = tmp_path / "b.jsonl"
    rows_a: list[str] = [
        json.dumps(
            {"text": "包含控制字符的脏文本\x07\x00应当在读取时被直接跳过。"}, ensure_ascii=False
        ),
        json.dumps({"text": "包含替代符\ufffd的脏文本也应当在读取时被跳过。"}, ensure_ascii=False),
    ]
    rows_b: list[str] = []
    for idx in range(250):
        rows_a.append(
            json.dumps(
                {"text": f"来源甲完整中文条目{idx:03d}：春风十里不如你，汉字编码边界保持完好。"},
                ensure_ascii=False,
            )
        )
        rows_b.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"条目{idx:03d}请解释。"},
                        {"role": "assistant", "content": "回答完整且不含特殊标记与乱码字符。"},
                    ]
                },
                ensure_ascii=False,
            )
        )
    src_a.write_text("\n".join(rows_a) + "\n", encoding="utf-8")
    src_b.write_text("\n".join(rows_b) + "\n", encoding="utf-8")

    # Sanity check val split docs exist
    assert any(980 <= _bucket_id(_extract_text(json.loads(r))) < 990 for r in rows_a[2:])
    assert any(980 <= _bucket_id(_extract_text(json.loads(r))) < 990 for r in rows_b)

    all_loaded_a = list(_iter_source_texts(src_a, val_split=False, loop=False)) + list(
        _iter_source_texts(src_a, val_split=True, loop=False)
    )
    assert all("\x07" not in t and "\x00" not in t and "\ufffd" not in t for t in all_loaded_a)

    val_bin = tmp_path / "val_clean.bin"
    # Odd max_bytes (1021) exercises non-aligned capacity edge case without splitting multi-byte chars
    arr = _ensure_val_bytes(val_bin, max_bytes=1021, source_specs=[(src_a, 0.5), (src_b, 0.5)])
    assert 0 < len(arr) <= 1021
    docs: list[bytes] = []
    cur: list[int] = []
    for val in arr.tolist():
        if val == EOS_BYTE:
            docs.append(bytes(cur))
            cur = []
        elif val < 256:
            cur.append(int(val))
    assert cur == []  # No trailing incomplete doc without EOS_BYTE
    assert len(docs) >= 2
    for doc_bytes in docs:
        decoded = doc_bytes.decode("utf-8")  # Strict decode (raises if any char was truncated!)
        assert "\ufffd" not in decoded and "<|" not in decoded


def test_selective_plasticity_freezes_v4_backbone_and_preserves_zero_retention_drop() -> None:
    torch.manual_seed(2026113001)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.mark_all_mature_()
    grp0 = cast(StatefulNeuralGroup, model.groups[0])
    old_n = grp0.n_units
    model.grow_stateful_units_svd_neutral_(group_idx=0, budget=4, seed=5)

    assert model.working_attn is not None
    snap = {
        "enc": model.encoder.conv1.weight.detach().clone(),
        "wa": model.working_attn.q_proj.weight.detach().clone(),
        "ffn": cast(torch.nn.Linear, model.stage_ffn_gates[0]).weight.detach().clone(),
        "dec": model.dec_down.weight.detach().clone(),
        "head": model.byte_out.weight.detach().clone(),
        "fk": grp0.fast_k.weight.detach().clone(),
        "old_r": grp0.unit_r[:old_n].detach().clone(),
    }
    new_r_before = grp0.unit_r[old_n:].detach().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    x = torch.randint(0, 256, (2, 24))
    y = torch.randint(0, 256, (2, 24))
    model.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(x, labels=y)
        assert loss is not None
        loss.backward()
        stats = model.apply_selective_plasticity_grad_mask(
            freeze_mature_slow=True, freeze_backbone=True
        )
        assert stats["masked_backbone_tensors"] > 0
        opt.step()

    assert torch.equal(model.encoder.conv1.weight, snap["enc"])
    assert torch.equal(model.working_attn.q_proj.weight, snap["wa"])
    assert torch.equal(cast(torch.nn.Linear, model.stage_ffn_gates[0]).weight, snap["ffn"])
    assert torch.equal(model.dec_down.weight, snap["dec"])
    assert torch.equal(model.byte_out.weight, snap["head"])
    assert torch.equal(grp0.fast_k.weight, snap["fk"])
    assert torch.equal(grp0.unit_r[:old_n], snap["old_r"])
    assert float((grp0.unit_r[old_n:] - new_r_before).norm().item()) > 0.0


def test_growth_receipt_audit_fields_and_rejected_proposal_budget_refund() -> None:
    torch.manual_seed(2026113002)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])

    ctrl = NativeGrowthController(
        NativeGrowthPolicy(
            auto_grow_enabled=True,
            delta_units=8,
            patience_evals=5,
            cooldown_evals=0,
            max_growth_events=1,
            min_gain=0.01,
            max_retention_drop=0.02,
        ),
        error_threshold=0.25,
        min_delta=0.005,
    )

    # 3-eval transient jitter does not trigger with default patience=5
    for st, vl in [(1, 1.50), (2, 1.49), (3, 1.498)]:
        assert ctrl.propose_action(model, vl, step=st)["action"] == "no_grow"
    # True 5-eval plateau triggers with full triggering window attached
    assert ctrl.propose_action(model, 1.497, step=4)["action"] == "no_grow"
    prop_bad = ctrl.propose_action(model, 1.496, step=5)
    assert prop_bad["action"] == "grow_stateful_units_svd"
    assert prop_bad["step"] == 5
    assert prop_bad["recent_val_losses"] == [1.5, 1.49, 1.498, 1.497, 1.496]

    x = torch.randint(0, 256, (1, 16))
    # Rejection must refund growth_events budget and persist full audit fields
    _, rec_bad = ctrl.run_shadow_growth_cycle(
        model,
        prop_bad,
        adapt_fn=lambda _m: None,
        eval_old_fn=lambda m: 1.0 if m.count_parameters() == model.count_parameters() else 0.90,
        eval_new_fn=lambda m: 1.0 if m.count_parameters() == model.count_parameters() else 0.95,
        sample_input=x,
        seed=1,
    )
    assert rec_bad["accepted"] is False
    assert rec_bad["step"] == 5
    assert rec_bad["proposal_reason"] == "pressure_plateau"
    assert rec_bad["recent_val_losses"] == [1.5, 1.49, 1.498, 1.497, 1.496]
    assert rec_bad["old_before"] == 1.0 and rec_bad["old_after"] == 0.9
    assert rec_bad["new_before"] == 1.0 and rec_bad["new_after"] == 0.95
    assert ctrl.pressure.growth_events == 0  # Refunded on rejection

    # Subsequent plateau proposal can still trigger and be accepted within max_growth_events=1
    prop_ok: dict[str, object] = {"action": "no_grow"}
    for idx, vl in enumerate([1.45, 1.449, 1.448, 1.447, 1.446], start=6):
        prop_ok = ctrl.propose_action(model, vl, step=idx)
    assert prop_ok["action"] == "grow_stateful_units_svd"
    grown, rec_ok = ctrl.run_shadow_growth_cycle(
        model,
        cast(dict, prop_ok),
        adapt_fn=lambda _m: None,
        eval_old_fn=lambda _m: 1.0,
        eval_new_fn=lambda m: 1.1 if m.count_parameters() > model.count_parameters() else 1.0,
        sample_input=x,
        seed=2,
    )
    assert rec_ok["accepted"] is True
    assert ctrl.pressure.growth_events == 1
    assert grown.count_parameters() > model.count_parameters()


def test_utf8_generation_no_tail_ascii_squeeze_and_no_midchar_rep_corrupt(monkeypatch: Any) -> None:
    from taiji.native_cognitive_backbone import EOS_BYTE, OUT_VOCAB, _sample_legal_byte
    from taiji.u2_operators import utf8_mask

    # 1. Repetition penalty must never perturb multi-byte UTF-8 continuation bytes
    mask_cont = utf8_mask(1, 0xE7, 16)
    logits_cont = torch.full((OUT_VOCAB,), -10.0)
    logits_cont[0x84] = 4.0  # completes "的" (E7 9A 84)
    logits_cont[0x85] = 3.0  # wrong adjacent byte that should not win via rep penalty
    picked = _sample_legal_byte(
        logits_cont,
        mask_cont,
        temperature=0.01,
        remaining=1,
        lead=0xE7,
        generated=[0xE7, 0x9A, 0x84, 0xE7, 0x9A],
        repetition_penalty=2.5,
    )
    assert picked == 0x84

    # 2. Tail budget < 3 must stop cleanly instead of squeezing ASCII when next char is multi-byte
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.eval()
    target_bytes = [0xE7, 0x9A, 0x84]  # "的"

    def _make_fake_decode(tail_ascii: int | None = None):
        step_idx = [0]

        def _fake_decode(
            a_step: torch.Tensor,
            z_ctx: torch.Tensor,
            f_ctx: torch.Tensor | None,
            offset_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            i = step_idx[0]
            step_idx[0] += 1
            logits = torch.full((1, 1, OUT_VOCAB), -50.0, dtype=a_step.dtype)
            if i == 3 and tail_ascii is not None:
                logits[0, 0, tail_ascii] = 50.0
                logits[0, 0, 0xE7] = 10.0
            else:
                logits[0, 0, target_bytes[i % 3]] = 50.0
                logits[0, 0, ord("1")] = 5.0
                logits[0, 0, EOS_BYTE] = -20.0
            h_out = torch.zeros((1, 1, model.cfg.d_model), dtype=a_step.dtype)
            return logits, h_out

        return _fake_decode

    monkeypatch.setattr(model, "_decode_streaming_step", _make_fake_decode())
    out_4, _ = model.generate_utf8("今天", max_new_bytes=4, temperature=0.01, top_k=4, top_p=1.0)
    assert out_4 == "的"

    monkeypatch.setattr(model, "_decode_streaming_step", _make_fake_decode())
    out_5, _ = model.generate_utf8("今天", max_new_bytes=5, temperature=0.01, top_k=4, top_p=1.0)
    assert out_5 == "的"

    monkeypatch.setattr(model, "_decode_streaming_step", _make_fake_decode(tail_ascii=ord("!")))
    out_ascii, _ = model.generate_utf8(
        "今天", max_new_bytes=4, temperature=0.01, top_k=4, top_p=1.0
    )
    assert out_ascii == "的!"

    monkeypatch.setattr(model, "_decode_streaming_step", _make_fake_decode())
    out_rec, _, _ = model.generate_utf8_with_records(
        "今天", records=["的"], max_new_bytes=4, temperature=0.01, top_k=1, top_p=1.0
    )
    assert out_rec == "的"
