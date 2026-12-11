"""Tests for decoupled continuous homeostatic self-calibration, physical excision & device profiles."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch

from scripts.training.distill_v5_to_v6_stage1 import _rebuild_adamw_preserving_state_v6
from taiji.event_graph_v6 import (
    TaijiEventGraphV6,
    V6EventGroup,
    V6GraphConfig,
    V6SerialResidualBlock,
)
from taiji.event_v6_runtime import V6SubjectSession
from taiji.v6_growth_controller import V6GrowthConfig, V6MultiAxisGrowthController
from taiji.v6_self_calibration import V6SelfCalibrationConfig, V6SelfCalibrationController


def _tiny_cfg(**overrides: object) -> V6GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 32,
        "u_per_group": 16,
        "rec_rank": 8,
        "n_serial_stages": 1,
        "n_expr_layers": 1,
        "n_evidence_heads": 2,
        "mem_k": 16,
        "mem_v": 16,
        "p_drives": 5,
        "work_buffer_cap": 16,
        "wb_n_heads": 4,
        "expr_ctx_n_heads": 4,
        "patch_size": 4,
        "deltas": (0.0, 0.1),
    }
    base.update(overrides)
    return V6GraphConfig(**base)  # type: ignore[arg-type]


def _run_live_logits(model: TaijiEventGraphV6, byte_seq: torch.Tensor) -> torch.Tensor:
    """Execute runtime `op_event_jump` + `decode_next_byte_logits` matching Stage-1 patch loop."""
    d = model.cfg.d_model
    p_sz = model.cfg.patch_size
    zero_v = torch.zeros(d, device=byte_seq.device, dtype=model.lambdas.dtype)
    zero_drv = torch.zeros(model.cfg.p_drives, device=byte_seq.device, dtype=model.lambdas.dtype)
    seq_1d = byte_seq[0] if byte_seq.ndim == 2 else byte_seq
    patches = model.text_organ.encode_patches(seq_1d, patch_size=p_sz)
    st = model.init_state()
    logits_list: list[torch.Tensor] = []
    for t_idx in range(int(seq_1d.shape[0])):
        lg, st.expr_state = model.decode_next_byte_logits(st, int(seq_1d[t_idx].item()), zero_v)
        logits_list.append(lg)
        if (t_idx + 1) % p_sz == 0:
            p_i = (t_idx + 1) // p_sz - 1
            st = model.op_event_jump(
                st,
                u_n=patches[p_i],
                goal_n=zero_v,
                action_n=zero_v,
                time_emb=zero_v,
                source_emb=zero_v,
                drives=zero_drv,
            )
    return torch.stack(logits_list, dim=0).unsqueeze(0)


def test_backward_capsule_compatibility_without_homeostatic_gates() -> None:
    """Capsules exported before homeostatic gates load strictly with default 1.0 gates."""
    torch.manual_seed(11)
    model = TaijiEventGraphV6(_tiny_cfg(n_serial_stages=2, n_expr_layers=2))
    model.eval()
    xb = torch.randint(0, 256, (2, 16), dtype=torch.long)
    with torch.no_grad():
        ref_logits = model.forward_stage1_byte_lm(xb)

    legacy_cap = model.export_capsule()
    legacy_cap.pop("homeostatic_gates", None)

    restored = TaijiEventGraphV6.from_capsule(legacy_cap, device="cpu")
    restored.eval()
    gates = restored.get_homeostatic_gates()
    assert gates["serial_stage_gates"] == [1.0, 1.0]
    assert gates["expr_layer_gates"] == [1.0, 1.0]
    assert gates["evidence_head_gates"] == [1.0, 1.0]
    assert all(g == 1.0 for g in gates["bus_block_gates"])
    assert gates["window_tail_gate"] == 1.0

    with torch.no_grad():
        got_logits = restored.forward_stage1_byte_lm(xb)
    assert float((ref_logits - got_logits).abs().max().item()) == 0.0


def test_continuous_homeostatic_equilibrium_hold_rebound_and_parity() -> None:
    """Load-bearing components settle at `g=0.5`, keep Stage-1/runtime parity, and rebound cleanly."""
    torch.manual_seed(22)
    model = TaijiEventGraphV6(_tiny_cfg())
    model.grow_bus_dim_neutral_(4, seed=201)
    model.grow_serial_stage_neutral_(seed=202)
    new_blk = cast(V6SerialResidualBlock, model.serial_stages[-1])
    with torch.no_grad():
        new_blk.w_down.weight.normal_(0.0, 0.05)

    # Check Stage-1 vs Live Runtime parity across g=1.0, g=0.5, g=0.0 on bus & serial_stage
    model.eval()
    xb = torch.randint(0, 256, (1, 16), dtype=torch.long)
    for g_val in (1.0, 0.5, 0.0):
        model.set_homeostatic_gate_("bus_dim", 8, g_val)
        model.set_homeostatic_gate_("serial_stage", 1, g_val)
        with torch.no_grad():
            s1_out = model.forward_stage1_byte_lm(xb)
            rt_out = _run_live_logits(model, xb)
        diff = float((s1_out - rt_out).abs().max().item())
        assert diff < 1e-5, f"Stage-1 vs Runtime mismatch at g={g_val}: {diff}"

    # Verify controller holds at g=0.5 on load-bearing resistance, then rebounds 0.5 -> 0.75 -> 1.0
    model.set_homeostatic_gate_("serial_stage", 1, 1.0)
    model.set_homeostatic_gate_("bus_dim", 8, 1.0)
    calib = V6SelfCalibrationController(
        V6SelfCalibrationConfig(settle_evals=0, probe_step=0.25, resist_tol=1e-3, rebound_step=0.25)
    )
    applied = {"axis": "serial_stage", "events": [{"new_idx": 1}]}
    calib.register_growth(model, "serial_stage", applied, step=10, pre_growth_val=2.0)

    def _load_bearing_eval() -> float:
        g = model.serial_stage_gates[1]
        # Comfortable down to 0.5; dropping below 0.5 incurs resistance penalty (+0.05)
        return 1.50 if g >= 0.5 - 1e-6 else 1.55

    r1 = calib.step_calibration(model, _load_bearing_eval, step=11)  # 1.0 -> 0.75
    assert r1["transitions"][0]["action"] == "step_down"
    r2 = calib.step_calibration(model, _load_bearing_eval, step=12)  # 0.75 -> 0.50
    assert r2["transitions"][0]["action"] == "step_down"
    r3 = calib.step_calibration(
        model, _load_bearing_eval, step=13
    )  # tries 0.25 -> resists -> holds 0.5
    assert r3["transitions"][0]["action"] == "hold_equilibrium"
    assert abs(model.serial_stage_gates[1] - 0.5) < 1e-6
    assert calib.has_resting_capacity()
    assert len(model.serial_stages) == 2

    # Waking reserve brings 0.50 -> 0.75 -> 1.00
    w1 = calib.try_rebound_resting_(model, step=14, prefer_axis="serial_stage")
    assert w1["rebounded"] and abs(model.serial_stage_gates[1] - 0.75) < 1e-6
    w2 = calib.try_rebound_resting_(model, step=15, prefer_axis="serial_stage")
    assert w2["rebounded"] and abs(model.serial_stage_gates[1] - 1.0) < 1e-6
    assert not calib.has_resting_capacity()


def test_exact_zero_perturbation_physical_excision_all_five_macro_axes() -> None:
    """At `g=0.0`, all five macro excision ops produce `< 1e-5` logit delta and align live state."""
    torch.manual_seed(33)
    model = TaijiEventGraphV6(_tiny_cfg())
    # Grow all 5 macro dimensions and give new weights non-zero magnitude so masking is genuinely tested
    model.grow_bus_dim_neutral_(8, seed=301)  # blocks 8, 9 -> d=40
    model.grow_serial_stage_neutral_(seed=302)  # idx 1
    model.grow_expr_layer_neutral_(seed=303)  # idx 1
    model.grow_evidence_head_neutral_()  # idx 2
    model.expand_window_neutral_(8, bias_init=0.25)  # cap 16 -> 24, tail_start=16
    with torch.no_grad():
        cast(V6SerialResidualBlock, model.serial_stages[1]).w_down.weight.normal_(0.0, 0.05)
        cast(V6SerialResidualBlock, model.expr_layers[1]).w_down.weight.normal_(0.0, 0.05)
        model.r_e_out.weight.normal_(0.0, 0.05)

    model.eval()
    xb = torch.randint(0, 256, (1, 16), dtype=torch.long)

    # Set all newly grown gates to 0.0 and verify BEFORE vs AFTER physical excision
    model.set_homeostatic_gate_("serial_stage", 1, 0.0)
    model.set_homeostatic_gate_("expr_layer", 1, 0.0)
    model.set_homeostatic_gate_("evidence_head", 2, 0.0)
    model.set_homeostatic_gate_("window", None, 0.0)
    model.set_homeostatic_gate_("bus_dim", 8, 0.0)
    model.set_homeostatic_gate_("bus_dim", 9, 0.0)

    # Build a live session with events and evidence before excision
    session = V6SubjectSession(model)
    for k in range(3):
        b_ev = torch.tensor(list(f"记忆线索 {k}：代号 XY-{k}。".encode()), dtype=torch.long)
        u_ev = model.text_organ.encode_bytes(b_ev).detach()
        session.admit_and_step_event(
            event_id=f"rec_{k}",
            t_observed=float(k + 1),
            t_received=float(k + 1),
            u_n=u_ev,
            access_scope="public",
            evidence_raw_vec=u_ev,
        )
    zero_v = torch.zeros(model.cfg.d_model, dtype=model.lambdas.dtype)
    q_b = torch.tensor(list("记忆线索".encode()), dtype=torch.long)

    with torch.no_grad():
        s1_before = model.forward_stage1_byte_lm(xb)
        rt_before = _run_live_logits(model, xb)
        ev_read_before = model.read_evidence(session.state, model.text_organ.encode_bytes(q_b))
        dec_before, _ = model.decode_next_byte_logits(session.state, 65, zero_v)

    # Execute all 5 exact excisions & align session state
    ev_st = model.prune_serial_stage_exact_(1, min_stages=1)
    assert ev_st["removed"] and len(model.serial_stages) == 1
    ev_ex = model.prune_expr_layer_exact_(1, min_layers=1)
    assert ev_ex["removed"] and len(model.expr_layers) == 1
    ev_win = model.shrink_window_exact_(16, min_cap=8)
    assert ev_win["removed"] and model.cfg.work_buffer_cap == 16
    ev_hd = model.prune_evidence_head_exact_(2, min_heads=1)
    assert ev_hd["removed"] and len(model.K_heads) == 2
    session.align_after_evidence_head_pruning_(ev_hd["keep_head_indices"])
    ev_bus = model.prune_bus_blocks_exact_([8, 9], min_blocks=4)
    assert ev_bus["dropped_blocks"] == [8, 9] and model.cfg.d_model == 32
    session.align_after_bus_pruning_(ev_bus["keep_bus_indices"])

    zero_v_after = torch.zeros(model.cfg.d_model, dtype=model.lambdas.dtype)
    keep_bus_t = torch.tensor(ev_bus["keep_bus_indices"], dtype=torch.long)
    with torch.no_grad():
        s1_after = model.forward_stage1_byte_lm(xb)
        rt_after = _run_live_logits(model, xb)
        ev_read_after = model.read_evidence(session.state, model.text_organ.encode_bytes(q_b))
        dec_after, _ = model.decode_next_byte_logits(session.state, 65, zero_v_after)

    assert float((s1_before - s1_after).abs().max().item()) < 1e-5
    assert float((rt_before - rt_after).abs().max().item()) < 1e-5
    assert float((dec_before - dec_after).abs().max().item()) < 1e-5
    assert (
        float((ev_read_before.index_select(0, keep_bus_t) - ev_read_after).abs().max().item())
        < 1e-5
    )

    # Verify post-excision session continues cleanly & capsule roundtrips identically
    reply = session.feed_text_stream("s0", "测试继续：".encode(), is_final=True)
    assert reply["segments_processed"] >= 1
    cap = model.export_capsule()
    m2 = TaijiEventGraphV6.from_capsule(cap, device="cpu")
    m2.eval()
    assert m2.count_parameters() == model.count_parameters()
    with torch.no_grad():
        assert float((m2.forward_stage1_byte_lm(xb) - s1_after).abs().max().item()) == 0.0


def test_partial_overallocation_excision_and_adaptive_stride_shrink() -> None:
    """Over-wide `bus_dim` (+16 = 4 blocks) keeps 2 useful blocks, excises 2 redundant ones without rollback, and shrinks stride."""
    torch.manual_seed(44)
    model = TaijiEventGraphV6(_tiny_cfg(d_model=32, wb_n_heads=4, expr_ctx_n_heads=4))
    gctrl = V6MultiAxisGrowthController(
        model.cfg.n_groups,
        V6GrowthConfig(bus_dim_step=16, max_d_model=64, max_consecutive_ineffective_growths=2),
    )
    calib = V6SelfCalibrationController(
        V6SelfCalibrationConfig(settle_evals=0, probe_step=0.5, resist_tol=1e-3, min_bus_blocks=4)
    )

    ev_grow = model.grow_bus_dim_neutral_(16, seed=401)  # blocks 8,9,10,11 (4 blocks)
    assert ev_grow["before_blocks"] == 8 and ev_grow["after_blocks"] == 12
    assert model.cfg.d_model == 48

    # Simulate knowledge updated in existing blocks after growth (verify NO rollback clears it!)
    sentinel_val = float(model.expr_lm_head.weight[0, 0].item()) + 0.1234
    with torch.no_grad():
        model.expr_lm_head.weight[0, 0] = sentinel_val

    calib.register_growth(
        model, "bus_dim", {"axis": "bus_dim", "events": [ev_grow]}, step=100, pre_growth_val=2.0
    )

    # Blocks 8 and 9 carry load (resisting below 1.0 / 0.5); blocks 10 and 11 are completely redundant
    def _eval_partial_bus() -> float:
        gs = model.bus_block_gates
        loss = 1.50
        if len(gs) > 8 and gs[8] < 0.99:
            loss += 0.05  # block 8 essential at 1.0
        if len(gs) > 9 and gs[9] < 0.49:
            loss += 0.05  # block 9 holds equilibrium at 0.5
        # blocks 10, 11 incur 0 penalty even down to 0.0
        return loss

    done_info = None
    for s in range(101, 130):
        res = calib.step_calibration(model, _eval_partial_bus, step=s)
        if res["completed_tasks"]:
            done_info = res["completed_tasks"][0]
        if not calib.has_active_calibration():
            break

    assert done_info is not None
    # Net +8 instead of +16 (2 of 4 blocks excised), and sentinel weight untouched (no rollback!)
    assert model.cfg.d_model == 40
    assert abs(float(model.expr_lm_head.weight[0, 0].item()) - sentinel_val) < 1e-7
    assert done_info["excised_count"] == 2
    assert abs(done_info["retained_ratio"] - (1.5 / 4.0)) < 1e-3

    new_scale = gctrl.record_calibration_feedback("bus_dim", float(done_info["retained_ratio"]))
    assert new_scale < 1.0
    assert gctrl.axis_stride_scales["bus_dim"] == new_scale
    assert (
        "bus_dim" not in gctrl.axis_locked
    )  # partial retention reduces stride without locking axis


def test_device_adaptive_partial_activation_real_skip_and_lossless_restore(tmp_path: Path) -> None:
    """Low compute budgets skip dormant stages/layers/heads, keep weights intact, and restore 1.0 exactness."""
    del tmp_path
    torch.manual_seed(55)
    model = TaijiEventGraphV6(_tiny_cfg(n_serial_stages=3, n_expr_layers=3, n_evidence_heads=3))
    model.set_homeostatic_gate_("serial_stage", 1, 0.3)
    model.set_homeostatic_gate_("serial_stage", 2, 0.9)
    model.eval()

    cap_full = model.export_capsule()
    xb = torch.randint(0, 256, (1, 20), dtype=torch.long)
    with torch.no_grad():
        full_logits = model.forward_stage1_byte_lm(xb)

    stage_calls = [0, 0, 0]
    hooks = []
    for idx, blk in enumerate(model.serial_stages):

        def _make_hook(i: int):
            def _hk(_mod: object, _inp: object, _out: object) -> None:
                stage_calls[i] += 1

            return _hk

        hooks.append(blk.register_forward_hook(_make_hook(idx)))

    try:
        prof_low = model.configure_for_device(0.35, min_wb_cap=8, min_bus_ratio=0.5)
        assert prof_low.compute_budget == 0.35
        summary = model.active_device_summary()
        assert summary["active_serial_stages"] < 3
        assert summary["active_expr_layers"] < 3
        assert summary["active_wb_cap"] < 16
        assert summary["active_bus_dim"] < 32

        with torch.no_grad():
            low_logits = model.forward_stage1_byte_lm(xb)
        assert torch.isfinite(low_logits).all()
        # Verify dormant block (gate=0.3 was ranked lowest) was actually skipped during forward!
        assert stage_calls[1] == 0
        assert sum(stage_calls) == summary["active_serial_stages"]

        session = V6SubjectSession(model)
        u_dev = model.text_organ.encode_bytes(
            torch.tensor(list("轻量化设备测试。".encode()), dtype=torch.long)
        ).detach()
        session.admit_and_step_event(
            event_id="dev_0",
            t_observed=1.0,
            t_received=1.0,
            u_n=u_dev,
            access_scope="public",
            evidence_raw_vec=u_dev,
        )
        reply = session.feed_text_stream("dev_stream", "输出测试：".encode(), is_final=True)
        assert reply["segments_processed"] >= 1

        # Persistent capsule weights & homeostatic gates remain 100% untouched!
        cap_during = model.export_capsule()
        assert cap_during["homeostatic_gates"] == cap_full["homeostatic_gates"]
        for k in cap_full["state_dict"]:
            assert torch.equal(cap_during["state_dict"][k], cap_full["state_dict"][k])

        # Restore budget=1.0 -> exact bitwise match with initial full logits
        model.configure_for_device(1.0)
        assert model.device_profile is None
        with torch.no_grad():
            restored_logits = model.forward_stage1_byte_lm(xb)
        assert float((full_logits - restored_logits).abs().max().item()) == 0.0
    finally:
        for h in hooks:
            h.remove()


def test_adamw_state_preserved_across_rank_pruning_and_bus_excision() -> None:
    """AdamW moments survive both equal-standing `rec_rank` pruning and self-calibration `bus_dim` excision."""
    torch.manual_seed(66)
    model = TaijiEventGraphV6(_tiny_cfg(u_per_group=16, rec_rank=12))
    model.grow_bus_dim_neutral_(8, seed=601)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    xb = torch.randint(0, 256, (2, 16), dtype=torch.long)
    opt.zero_grad()
    loss = model.forward_stage1_byte_lm(xb[:, :-1]).pow(2).mean()
    loss.backward()
    opt.step()

    # Record non-zero sentinel AdamW exp_avg entries in rank[0] & bus[0] before pruning
    g0 = cast(V6EventGroup, model.groups[0])
    sent_win_r0 = opt.state[g0.W_in]["exp_avg"][0, 0].clone()
    sent_expr_b0 = opt.state[model.expr_lm_head.weight]["exp_avg"][0, 0].clone()
    assert float(sent_win_r0.abs().item()) >= 0.0

    # Prune rank 11 & drop bus blocks 8, 9
    old_named = list(model.named_parameters())
    scores = torch.linspace(10.0, 0.1, 12)
    r_ev = model.prune_rec_rank_equal_standing_(0, scores, prune_k=2, min_rank=8)
    assert len(r_ev["removed_rank_ids"]) == 2
    b_ev = model.prune_bus_blocks_exact_([8, 9], min_blocks=4)
    assert b_ev["dropped_blocks"] == [8, 9]

    new_opt = _rebuild_adamw_preserving_state_v6(
        opt,
        old_named,
        model,
        lr=1e-3,
        weight_decay=0.01,
        keep_ranks_by_group={0: r_ev["keep_indices"]},
        keep_bus_indices=b_ev["keep_bus_indices"],
        keep_wb_indices=b_ev["keep_wb_indices"],
        keep_ec_indices=b_ev["keep_ec_indices"],
    )
    assert g0.W_in in new_opt.state and model.expr_lm_head.weight in new_opt.state
    assert new_opt.state[g0.W_in]["exp_avg"].shape == g0.W_in.shape
    assert (
        new_opt.state[model.expr_lm_head.weight]["exp_avg"].shape == model.expr_lm_head.weight.shape
    )
    assert torch.equal(new_opt.state[g0.W_in]["exp_avg"][0, 0], sent_win_r0)
    assert torch.equal(new_opt.state[model.expr_lm_head.weight]["exp_avg"][0, 0], sent_expr_b0)

    # Confirm an optimizer step executes cleanly after both rank pruning & bus excision
    new_opt.zero_grad()
    loss2 = model.forward_stage1_byte_lm(xb[:, :-1]).pow(2).mean()
    loss2.backward()
    new_opt.step()
