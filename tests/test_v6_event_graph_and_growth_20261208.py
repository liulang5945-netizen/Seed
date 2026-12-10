"""Comprehensive unit, parity, 5-axis neutral growth, controller & V5->V6 distill tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch

from scripts.training.eval_v6_capability_suite import evaluate_v6_checkpoint
from taiji.event_graph_v5 import TaijiEventGraphV5, V5GraphConfig
from taiji.event_graph_v6 import (
    TaijiEventGraphV6,
    V6AdditiveResidualGroup,
    V6EventGroup,
    V6GraphConfig,
    V6SerialResidualBlock,
    scale_floor_norm_v6,
)
from taiji.v6_growth_controller import V6GrowthConfig, V6MultiAxisGrowthController


def _tiny_v6_cfg(**overrides: object) -> V6GraphConfig:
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


def test_scale_floor_norm_v6_exact_expansion_invariance() -> None:
    """`scale_floor_norm_v6` with anchored `d_ref` is invariant to appending zero channels."""
    torch.manual_seed(1)
    x = torch.randn(3, 5, 32)
    d_ref = 32
    y_base = scale_floor_norm_v6(x, d_ref=d_ref)
    x_ext = torch.cat([x, torch.zeros(3, 5, 16)], dim=-1)
    y_ext = scale_floor_norm_v6(x_ext, d_ref=d_ref)
    assert torch.equal(y_ext[..., :32], y_base)
    assert torch.equal(y_ext[..., 32:], torch.zeros(3, 5, 16))


def test_all_five_growth_axes_zero_perturbation_nonzero_grad_and_capsule_roundtrip() -> None:
    """All 5 growth axes preserve forward logits to <1e-5, absorb gradients, and survive capsule."""
    torch.manual_seed(2)
    model = TaijiEventGraphV6(_tiny_v6_cfg())
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)

    def _logits() -> torch.Tensor:
        model.eval()
        with torch.no_grad():
            return model.forward_stage1_byte_lm(x)

    base_logits = _logits()

    # Axis 1: units (unequal across groups)
    model.grow_units_neutral_(0, 8, seed=11)
    assert torch.allclose(_logits(), base_logits, atol=1e-5, rtol=1e-5)

    # Axis 2: rec_rank (unequal across groups)
    model.grow_rec_rank_neutral_(1, 6, seed=12)
    assert torch.allclose(_logits(), base_logits, atol=1e-5, rtol=1e-5)

    # Axis 3: global bus_dim (d_model 32 -> 40)
    model.grow_bus_dim_neutral_(8, seed=13)
    assert model.cfg.d_model == 40 and model.d_ref == 32
    assert torch.allclose(_logits(), base_logits, atol=1e-5, rtol=1e-5)

    # Axis 4: serial depth (serial_stage, expr_layer, residual_group)
    model.grow_serial_stage_neutral_(seed=14)
    model.grow_expr_layer_neutral_(seed=15)
    model.grow_residual_group_neutral_(tau_init=16.0)
    assert torch.allclose(_logits(), base_logits, atol=1e-5, rtol=1e-5)

    # Axis 5: window & evidence_head
    model.expand_window_neutral_(16, bias_init=-30.0)
    model.grow_evidence_head_neutral_(delta_init=0.2)
    assert model.cfg.work_buffer_cap == 32
    assert len(model.K_heads) == 3
    assert torch.allclose(_logits(), base_logits, atol=1e-5, rtol=1e-5)

    # Step-1 gradient flow into downstream, newborn unit rows, & new output rows across all axes
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.zero_grad()
    out = model.forward_stage1_byte_lm(x)
    torch.nn.functional.cross_entropy(
        out[:, :-1].reshape(-1, out.shape[-1]), x[:, 1:].reshape(-1)
    ).backward()
    grp0 = cast(V6EventGroup, model.groups[0])
    grp1 = cast(V6EventGroup, model.groups[1])
    assert grp0.R.grad is not None and float(grp0.R.grad[-8:, :].abs().sum().item()) > 0.0
    assert grp0.P.grad is not None and float(grp0.P.grad[32:, :].abs().sum().item()) > 0.0
    assert grp0.W_proj.weight.grad is not None
    assert float(grp0.W_proj.weight.grad[32:, :32].abs().sum().item()) > 0.0
    assert grp1.W_out.grad is not None and float(grp1.W_out.grad[-6:, :].abs().sum().item()) > 0.0
    s_last = cast(V6SerialResidualBlock, model.serial_stages[-1])
    e_last = cast(V6SerialResidualBlock, model.expr_layers[-1])
    r_last = cast(V6AdditiveResidualGroup, model.residual_groups[-1])
    assert s_last.w_down.weight.grad is not None
    assert float(s_last.w_down.weight.grad.abs().sum().item()) > 0.0
    assert e_last.w_down.weight.grad is not None
    assert float(e_last.w_down.weight.grad.abs().sum().item()) > 0.0
    assert r_last.out_proj.weight.grad is not None
    assert float(r_last.out_proj.weight.grad.abs().sum().item()) > 0.0

    # Step-2 gradient flow wakes up newly added bus input cols & newborn unit input rows
    opt.step()
    opt.zero_grad()
    out2 = model.forward_stage1_byte_lm(x)
    torch.nn.functional.cross_entropy(
        out2[:, :-1].reshape(-1, out2.shape[-1]), x[:, 1:].reshape(-1)
    ).backward()
    assert model.expr_lm_head.weight.grad is not None
    assert float(model.expr_lm_head.weight.grad[:, 32:].abs().sum().item()) > 0.0
    assert grp0.R.grad is not None and float(grp0.R.grad[:, 32:].abs().sum().item()) > 0.0
    assert float(grp0.R.grad[-8:, :].abs().sum().item()) > 0.0

    # Capsule roundtrip preserves exact grown topology and outputs
    cap = model.export_capsule()
    restored = TaijiEventGraphV6.from_capsule(cap, device="cpu")
    restored.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(
            model.forward_stage1_byte_lm(x), restored.forward_stage1_byte_lm(x), atol=1e-6
        )
    assert restored.topology_summary() == model.topology_summary()


def test_stage1_vs_runtime_exact_parity_before_and_after_multi_axis_growth() -> None:
    """Batched Stage-1 matches patch-wise runtime step-by-step even after unequal multi-axis growth."""
    torch.manual_seed(3)
    model = TaijiEventGraphV6(_tiny_v6_cfg())
    with torch.no_grad():
        model.wb_out.weight.add_(torch.randn_like(model.wb_out.weight) * 0.15)
        model.expr_ctx_out.weight.add_(torch.randn_like(model.expr_ctx_out.weight) * 0.15)
    # Apply unequal growth across groups, bus dim, serial/expr depth, residual group, window
    model.grow_units_neutral_(0, 6, seed=21)
    model.grow_rec_rank_neutral_(2, 4, seed=22)
    model.grow_bus_dim_neutral_(8, seed=23)
    model.grow_serial_stage_neutral_(seed=24)
    model.grow_expr_layer_neutral_(seed=25)
    model.grow_residual_group_neutral_(tau_init=8.0)
    with torch.no_grad():
        s_last = cast(V6SerialResidualBlock, model.serial_stages[-1])
        e_last = cast(V6SerialResidualBlock, model.expr_layers[-1])
        r_last = cast(V6AdditiveResidualGroup, model.residual_groups[-1])
        s_last.w_down.weight.add_(torch.randn_like(s_last.w_down.weight) * 0.05)
        e_last.w_down.weight.add_(torch.randn_like(e_last.w_down.weight) * 0.05)
        r_last.out_proj.weight.add_(torch.randn_like(r_last.out_proj.weight) * 0.05)
    model.eval()

    x = torch.randint(0, 256, (1, 12), dtype=torch.long)
    d = model.cfg.d_model
    goal = torch.randn(1, d)
    zero_d = torch.zeros(d)
    zero_drv = torch.zeros(model.cfg.p_drives)
    with torch.no_grad():
        s1_logits = model.forward_stage1_byte_lm(x, goal_vec=goal)[0]
        u_patches = model.text_organ.encode_patches(x[0], patch_size=model.cfg.patch_size)
        st = model.init_state("v6-parity")
        rt_logits: list[torch.Tensor] = []
        for t in range(12):
            if t > 0 and t % model.cfg.patch_size == 0:
                p_idx = (t // model.cfg.patch_size) - 1
                st = model.op_event_jump(
                    st,
                    u_n=u_patches[p_idx],
                    goal_n=goal[0],
                    action_n=zero_d,
                    time_emb=zero_d,
                    source_emb=zero_d,
                    drives=zero_drv,
                )
            lg_t, ex_t = model.decode_next_byte_logits(st, int(x[0, t].item()), goal[0])
            st.expr_state = ex_t
            rt_logits.append(lg_t)
        rt_stack = torch.stack(rt_logits, dim=0)
    assert torch.allclose(s1_logits, rt_stack, atol=1e-5, rtol=1e-5)


def test_equal_standing_prune_and_state_alignment() -> None:
    """Pruning weakest units/ranks and aligning live subject state across growth/prune ops works cleanly."""
    torch.manual_seed(4)
    model = TaijiEventGraphV6(_tiny_v6_cfg())
    model.grow_units_neutral_(0, 4, seed=31)
    grp0 = cast(V6EventGroup, model.groups[0])
    scores = torch.ones(grp0.u_g)
    scores[0] = 0.01  # oldest base unit gets lowest score -> retired equally with new units
    ev = model.prune_units_equal_standing_(0, scores, prune_k=1, min_units=8)
    assert ev["removed_unit_ids"] == ["u0"]
    assert grp0.u_g == 19

    r_scores = torch.ones(grp0.rec_rank)
    r_scores[1] = 0.02
    r_ev = model.prune_rec_rank_equal_standing_(0, r_scores, prune_k=1, min_rank=4)
    assert r_ev["removed_rank_ids"] == ["r1"]
    assert grp0.rec_rank == 7

    # State alignment across unit growth, unit prune, bus growth, evidence head & residual group growth
    st = model.init_state("align")
    model.grow_units_neutral_(0, 2)
    st = model.align_state_after_unit_growth(st, 0, 2)
    model.grow_bus_dim_neutral_(8)
    st = model.align_state_after_bus_growth(st, 8)
    model.grow_evidence_head_neutral_()
    st = model.align_state_after_evidence_head_growth(st, n_added=1)
    model.grow_residual_group_neutral_()
    st = model.align_state_after_residual_group_growth(st, n_added=1)
    u_obs = torch.randn(model.cfg.d_model)
    zero = torch.zeros(model.cfg.d_model)
    st = model.op_event_jump(
        st,
        u_n=u_obs,
        goal_n=zero,
        action_n=zero,
        time_emb=zero,
        source_emb=zero,
        drives=torch.zeros(model.cfg.p_drives),
    )
    assert st.event_seq == 1


def test_five_operators_memory_scope_isolation_and_cross_event_window() -> None:
    """Test flow, evidence edit/revoke/scope isolation, work step, option fallback, and cross-event."""
    torch.manual_seed(5)
    model = TaijiEventGraphV6(_tiny_v6_cfg())
    st = model.init_state("ops-v6")
    d = model.cfg.d_model
    v_pub = torch.randn(d)
    v_sec = torch.randn(d)
    st, _ = model.op_evidence_edit(
        st, action="add", record_id="pub_1", raw_vec=v_pub, access_scope="public"
    )
    st, _ = model.op_evidence_edit(
        st, action="add", record_id="sec_1", raw_vec=v_sec, access_scope="secret"
    )
    r_pub_only = model.read_evidence(st, v_sec, allowed_scopes={"public"})
    r_with_sec = model.read_evidence(st, v_sec, allowed_scopes={"public", "secret"})
    assert not torch.allclose(r_pub_only, r_with_sec)

    st, rev = model.op_evidence_edit(st, action="delete", record_id="sec_1")
    assert "sec_1" in rev["revoked_records"]
    assert torch.allclose(
        model.read_evidence(st, v_sec, allowed_scopes={"public", "secret"}),
        r_pub_only,
        atol=1e-5,
    )

    st = model.op_flow(st, 0.5)
    assert st.t_env == 0.5
    st = model.op_work_step(st, goal=v_pub, source_mode=torch.zeros(d), n_microsteps=2)
    assert st.compute_step == 2

    opt_out = model.op_option_step(
        st,
        drives=torch.zeros(model.cfg.p_drives),
        legal_mask=torch.zeros(model.cfg.n_options, dtype=torch.bool),
        costs=torch.zeros(model.cfg.n_options),
        deadlines=torch.ones(model.cfg.n_options),
        fallback_mode="verify",
    )
    assert bool(opt_out["all_illegal_fallback"].item())

    wp = model.predict_world(st, v_pub, torch.zeros(d), 0.0)
    assert torch.isfinite(wp["pred_log1p_duration"])

    events = [
        {
            "dt": 0.0,
            "u_n": torch.randn(d),
            "goal": v_pub,
            "target_u_next": torch.randn(d),
            "true_duration_s": 0.25,
            "evidence_vec": v_pub,
            "work_microsteps": 1,
        },
        {
            "dt": 0.25,
            "u_n": torch.randn(d),
            "goal": v_pub,
            "mem_query": v_pub,
            "mem_target": v_pub,
            "byte_ids": [65, 66, 67, 68],
            "work_microsteps": 1,
        },
    ]
    model.zero_grad()
    cw = model.forward_cross_event_window(events, allowed_scopes={"public"})
    cw["loss"].backward()
    assert model.world_out_mean[0].weight.grad is not None
    assert model.mem_readout_proj.weight.grad is not None
    assert float(model.mem_readout_proj.weight.grad.abs().sum().item()) > 0.0


def test_v6_multiaxis_controller_noise_filter_and_hierarchical_escalation() -> None:
    """Controller rejects zero-mean noise and naturally escalates units -> rec_rank -> depth -> bus_dim."""
    torch.manual_seed(6)
    model = TaijiEventGraphV6(_tiny_v6_cfg(u_per_group=16, rec_rank=8))
    cfg = V6GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        pressure_threshold=0.55,
        min_grad_coherence=0.15,
        min_post_growth_gain=1e-3,
        max_consecutive_ineffective_growths=1,
        max_units_per_group_delta=4,
        unit_align=4,
        rec_rank_step=4,
        max_rec_rank=12,
        bus_dim_step=8,
        max_d_model=40,
        max_serial_stages=2,
        max_expr_layers=2,
        window_step=16,
        max_wb_cap=32,
        max_params=20_000_000,
    )
    ctrl = V6MultiAxisGrowthController(model.cfg.n_groups, cfg)

    # 1. Pure zero-mean noise -> blocked
    dec = None
    for _ in range(cfg.window_size):
        for _ in range(10):
            for gm in model.groups:
                grp = cast(V6EventGroup, gm)
                grp.R.grad = torch.randn_like(grp.R)
                grp.P.grad = torch.randn_like(grp.P)
                grp.W_proj.weight.grad = torch.randn_like(grp.W_proj.weight)
            model.expr_lm_head.weight.grad = torch.randn_like(model.expr_lm_head.weight)
            ctrl.observe_step(model, 1.8)
        dec = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)
    assert dec is not None and not dec.should_grow and dec.reason == "incoherent_grad_noise"

    def _step_coherent_plateau(v_loss: float) -> object:
        res = None
        for _ in range(cfg.window_size):
            for _ in range(6):
                for gm in model.groups:
                    grp = cast(V6EventGroup, gm)
                    grp.R.grad = torch.ones_like(grp.R)
                    grp.P.grad = torch.ones_like(grp.P)
                    grp.W_proj.weight.grad = torch.ones_like(grp.W_proj.weight)
                model.expr_lm_head.weight.grad = torch.ones_like(model.expr_lm_head.weight)
                ctrl.observe_step(model, v_loss)
            res = ctrl.evaluate_and_plan(model, val_loss=v_loss, cur_lr=1e-4, peak_lr=1e-4)
        return res

    # 2. Coherent signal -> grows units first
    d_units = _step_coherent_plateau(1.80)
    assert d_units.should_grow and d_units.axis == "units"  # type: ignore[attr-defined]
    ctrl.apply_growth_plan(model, d_units, seed=101)  # type: ignore[arg-type]
    ctrl.record_growth_applied(d_units, val_loss=1.80)  # type: ignore[arg-type]

    # 3. No val gain -> units lock -> escalates to rec_rank
    d_rank = _step_coherent_plateau(1.80)
    assert d_rank.should_grow and d_rank.axis == "rec_rank"  # type: ignore[attr-defined]
    ctrl.apply_growth_plan(model, d_rank, seed=102)  # type: ignore[arg-type]
    ctrl.record_growth_applied(d_rank, val_loss=1.80)  # type: ignore[arg-type]

    # 4. No val gain on rec_rank (now at max_rec_rank=12 and locked) -> escalates to lightweight depth first
    d_stage = _step_coherent_plateau(1.80)
    assert d_stage.should_grow and d_stage.axis in ("serial_stage", "expr_layer")  # type: ignore[attr-defined]
    ctrl.apply_growth_plan(model, d_stage, seed=103)  # type: ignore[arg-type]
    ctrl.record_growth_applied(d_stage, val_loss=1.80)  # type: ignore[arg-type]

    d_expr = _step_coherent_plateau(1.80)
    assert d_expr.should_grow and d_expr.axis in ("serial_stage", "expr_layer")  # type: ignore[attr-defined]
    ctrl.apply_growth_plan(model, d_expr, seed=104)  # type: ignore[arg-type]
    ctrl.record_growth_applied(d_expr, val_loss=1.80)  # type: ignore[arg-type]

    # 5. Once depth hits cap/locks, escalate to global bus_dim (which unlocks units, ranks, and depth axes)
    d_bus = _step_coherent_plateau(1.80)
    assert d_bus.should_grow and d_bus.axis == "bus_dim"  # type: ignore[attr-defined]
    ctrl.apply_growth_plan(model, d_bus, seed=105)  # type: ignore[arg-type]
    ctrl.record_growth_applied(d_bus, val_loss=1.80)  # type: ignore[arg-type]
    assert model.cfg.d_model == 40
    assert all(not st.units_locked and not st.rank_locked for st in ctrl.group_stats)
    assert "serial_stage" not in ctrl.axis_locked and "expr_layer" not in ctrl.axis_locked


def test_v5_to_v6_distill_cli_smoke_and_eval_suite(tmp_path: Path) -> None:
    """Run short V5->V6 annealed distill smoke + resume + capability scorecard suite."""
    rng = np.random.default_rng(1208)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    rng.integers(0, 256, size=4096, dtype=np.uint16).tofile(train_bin)
    rng.integers(0, 256, size=512, dtype=np.uint16).tofile(val_bin)

    v5_teacher = TaijiEventGraphV5(
        V5GraphConfig(n_groups=4, d_model=64, u_per_group=16, rec_rank=8, mem_k=16, mem_v=16)
    )
    teacher_ckpt = tmp_path / "teacher_v5.pt"
    torch.save({"capsule": v5_teacher.export_capsule(), "opt_step": 10}, teacher_ckpt)

    out_dir = tmp_path / "v6_out"
    cmd = [
        sys.executable,
        "-m",
        "scripts.training.distill_v5_to_v6_stage1",
        "--preset",
        "v6_seed_tiny",
        "--teacher-ckpt",
        str(teacher_ckpt),
        "--train-bin",
        str(train_bin),
        "--val-bin",
        str(val_bin),
        "--out-dir",
        str(out_dir),
        "--steps",
        "4",
        "--batch-size",
        "2",
        "--seq-len",
        "32",
        "--lr",
        "1e-3",
        "--alpha-start",
        "0.4",
        "--anneal-end-frac",
        "0.5",
        "--eval-every",
        "2",
        "--val-select-batches",
        "1",
        "--val-ctrl-batches",
        "1",
        "--cross-event-every",
        "2",
        "--cross-event-weight",
        "0.2",
        "--enable-equal-prune",
        "--prune-every-evals",
        "1",
        "--prune-grace-evals",
        "0",
        "--device",
        "cpu",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    assert "teacher unloaded at step=3" in res.stdout

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(m["step"] == 1 and m["kl_loss"] > 0.0 for m in metrics)
    assert any(m["step"] == 4 and m["kl_loss"] == 0.0 for m in metrics)
    assert (out_dir / "growth_diag.jsonl").is_file()
    diags = [
        json.loads(line)
        for line in (out_dir / "growth_diag.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert diags and all(d.get("coh_mode") == "static_probe" for d in diags)

    # Evaluate checkpoint using V6 capability suite
    card = evaluate_v6_checkpoint(out_dir / "best_v6.pt", val_v9_path=val_bin, threads=2)
    assert card["topology"]["d_model"] == 128
    assert "language_val" in card and "in_context_copy" in card and "generation" in card


def test_v6_static_coherence_probe_overrides_adamw_oscillation_and_rejects_noise() -> None:
    """Static split-half probe recovers true consensus across AdamW oscillation and still blocks noise."""
    torch.manual_seed(66)
    model = TaijiEventGraphV6(_tiny_v6_cfg(u_per_group=16, rec_rank=8))
    cfg = V6GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        pressure_threshold=0.55,
        min_grad_coherence=0.15,
        max_units_per_group_delta=4,
        unit_align=4,
    )
    ctrl = V6MultiAxisGrowthController(model.cfg.n_groups, cfg)

    # Simulate AdamW step-to-step oscillation (+1/-1 alternating across consecutive steps)
    step_idx = 0
    dec_zig = None
    for _ in range(cfg.window_size):
        for _ in range(4):
            sign = 1.0 if step_idx % 2 == 0 else -1.0
            for gm in model.groups:
                grp = cast(V6EventGroup, gm)
                grp.R.grad = torch.full_like(grp.R, sign)
                grp.P.grad = torch.full_like(grp.P, sign)
                grp.W_proj.weight.grad = torch.full_like(grp.W_proj.weight, sign)
            model.expr_lm_head.weight.grad = torch.full_like(model.expr_lm_head.weight, sign)
            ctrl.observe_step(model, 1.80)
            step_idx += 1
        dec_zig = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)

    assert not ctrl.has_static_probe()
    assert (
        dec_zig is not None
        and not dec_zig.should_grow
        and dec_zig.reason == "incoherent_grad_noise"
    )
    assert all(p == 0.0 for p in dec_zig.group_pressures.values())

    # Feed fixed-weight split-half coherent probe -> recovers positive coherence & SVD credit -> triggers units
    ga: dict[int, tuple[torch.Tensor, str]] = {}
    gb: dict[int, tuple[torch.Tensor, str]] = {}
    for g_idx, gm in enumerate(model.groups):
        grp = cast(V6EventGroup, gm)
        shared = torch.randn_like(grp.W_proj.weight)
        ga[g_idx] = (shared + 0.05 * torch.randn_like(shared), "w_proj")
        gb[g_idx] = (shared + 0.05 * torch.randn_like(shared), "w_proj")
    bus_shared = torch.randn_like(model.expr_lm_head.weight)
    probe_out = ctrl.observe_static_probe(
        ga,
        gb,
        bus_half_a=bus_shared + 0.05 * torch.randn_like(bus_shared),
        bus_half_b=bus_shared + 0.05 * torch.randn_like(bus_shared),
    )
    assert ctrl.has_static_probe()
    assert all(c > 0.15 for c in probe_out["group_coherences"].values())
    assert probe_out["bus_coherence"] > 0.15

    dec_coh = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)
    assert dec_coh.should_grow and dec_coh.axis == "units"
    assert all(c > 0.15 for c in dec_coh.group_coherences.values())
    assert dec_coh.bus_coherence > 0.15

    dirs, c_meta = ctrl.get_credit_directions(model, 0, 4)
    assert dirs is not None and c_meta["credit_source"] == "w_proj"
    assert c_meta["credit_energy_explained"] > 0.0

    ctrl.apply_growth_plan(model, dec_coh, seed=7)
    ctrl.record_growth_applied(dec_coh, val_loss=1.80)
    for g_idx in dec_coh.deltas:
        assert ctrl.group_stats[g_idx].static_obs == 0
        assert ctrl.group_stats[g_idx].static_coh is None

    # Feed zero-mean / orthogonal halves -> still blocked by min_grad_coherence
    ctrl_noise = V6MultiAxisGrowthController(model.cfg.n_groups, cfg)
    for _ in range(cfg.window_size):
        for gm in model.groups:
            grp = cast(V6EventGroup, gm)
            grp.R.grad = torch.ones_like(grp.R)
            grp.P.grad = torch.ones_like(grp.P)
            grp.W_proj.weight.grad = torch.ones_like(grp.W_proj.weight)
        model.expr_lm_head.weight.grad = torch.ones_like(model.expr_lm_head.weight)
        ctrl_noise.observe_step(model, 1.80)
        ctrl_noise.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)

    noise_a: dict[int, tuple[torch.Tensor, str]] = {}
    noise_b: dict[int, tuple[torch.Tensor, str]] = {}
    for g_idx, gm in enumerate(model.groups):
        grp = cast(V6EventGroup, gm)
        noise_a[g_idx] = (torch.randn_like(grp.W_proj.weight), "w_proj")
        noise_b[g_idx] = (-noise_a[g_idx][0], "w_proj")
    bus_rand = torch.randn_like(model.expr_lm_head.weight)
    ctrl_noise.observe_static_probe(noise_a, noise_b, bus_half_a=bus_rand, bus_half_b=-bus_rand)
    dec_noise = ctrl_noise.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)
    assert not dec_noise.should_grow and dec_noise.reason == "incoherent_grad_noise"


def test_v6_controller_does_not_bypass_unlocked_units_to_bus_dim() -> None:
    """Confirmed plateau with coherent unlocked groups below pressure_threshold holds rather than jumping to bus_dim."""
    torch.manual_seed(77)
    model = TaijiEventGraphV6(_tiny_v6_cfg(u_per_group=16, rec_rank=8))
    cfg = V6GrowthConfig(
        window_size=4,
        cooldown_evals=0,
        pressure_threshold=0.75,
        min_grad_coherence=0.15,
        min_unit_util=0.85,
        max_serial_stages=2,
        max_expr_layers=2,
        bus_dim_step=8,
        max_d_model=40,
    )
    ctrl = V6MultiAxisGrowthController(model.cfg.n_groups, cfg)

    dec_hold = None
    for _ in range(cfg.window_size):
        for _ in range(4):
            for gm in model.groups:
                grp = cast(V6EventGroup, gm)
                grp.R.grad = torch.zeros_like(grp.R)
                grp.R.grad[:4] = 1.0  # low saturation (4/16 -> p ~ 0.25 < 0.75) while coherent
                grp.P.grad = torch.ones_like(grp.P)
                grp.W_proj.weight.grad = torch.ones_like(grp.W_proj.weight)
            model.expr_lm_head.weight.grad = torch.ones_like(model.expr_lm_head.weight)
            ctrl.observe_step(model, 1.80)
        dec_hold = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)

    assert dec_hold is not None
    assert not dec_hold.should_grow and dec_hold.reason == "no_bottleneck_group"
    assert all(p <= cfg.pressure_threshold for p in dec_hold.group_pressures.values())
    assert model.cfg.d_model == 32

    # Once a group exhausts both units and rec_rank, escalation into serial depth is unlocked
    ctrl.group_stats[0].units_locked = True
    ctrl.group_stats[0].rank_locked = True
    dec_esc = ctrl.evaluate_and_plan(model, val_loss=1.80, cur_lr=1e-4, peak_lr=1e-4)
    assert dec_esc.should_grow and dec_esc.axis in ("serial_stage", "expr_layer")
