"""Verification tests for Stage-1 vs runtime alignment, Taylor saliency, and trainer fixes."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch

from scripts.training.build_v8_curriculum_zh_bin import (
    clean_curriculum_text,
    generate_synthetic_cognitive_doc,
)
from scripts.training.distill_v4_to_v5_stage1 import (
    _clear_non_graph_grads_,
    _compute_cross_event_window_loss,
    _compute_scheduled_lr,
    _needs_cuda_graph_invalidation,
    _split_val_memmap,
    repair_polluted_group_timescales_,
)
from taiji.event_graph_v5 import (
    TaijiEventGraphV5,
    V5AdditiveResidualGroup,
    V5EventGroup,
    V5GraphConfig,
    V5SubjectState,
    compute_v5_option_losses,
)
from taiji.event_v5_runtime import IntervalRewardLedger, V5SubjectSession
from taiji.v5_pressure_growth import PressureGrowthConfig, V5PressureGrowthController


def _tiny_cfg(**overrides: object) -> V5GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 32,
        "u_per_group": 16,
        "rec_rank": 8,
        "n_evidence_heads": 2,
        "mem_k": 16,
        "mem_v": 16,
        "p_drives": 5,
        "work_buffer_cap": 16,
        "patch_size": 4,
    }
    base.update(overrides)
    return V5GraphConfig(**base)  # type: ignore[arg-type]


def test_train_vs_runtime_decode_exact_parity() -> None:
    """`forward_stage1_byte_lm` and patch-wise `op_event_jump + decode_next_byte_logits` match."""
    torch.manual_seed(101)
    model = TaijiEventGraphV5(_tiny_cfg())
    with torch.no_grad():
        # Activate non-zero wb_out and readout_v so sliding attention & readout actually matter
        model.wb_out.weight.add_(torch.randn_like(model.wb_out.weight) * 0.2)
        model.readout_v.weight.add_(torch.randn_like(model.readout_v.weight) * 0.2)
    model.eval()

    x = torch.randint(0, 256, (1, 12), dtype=torch.long)

    def _run_runtime(goal_d: torch.Tensor, drv_d: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            u_patches = model.text_organ.encode_patches(x[0], patch_size=model.cfg.patch_size)
            st = model.init_state("parity-subj")
            zero_d = torch.zeros(model.cfg.d_model)
            runtime_logits: list[torch.Tensor] = []
            for t in range(12):
                if t > 0 and t % model.cfg.patch_size == 0:
                    p_idx = (t // model.cfg.patch_size) - 1
                    st = model.op_event_jump(
                        st,
                        u_n=u_patches[p_idx],
                        goal_n=goal_d,
                        action_n=zero_d,
                        time_emb=zero_d,
                        source_emb=zero_d,
                        drives=drv_d,
                    )
                logits_t, expr_t = model.decode_next_byte_logits(st, int(x[0, t].item()), goal_d)
                st.expr_state = expr_t
                runtime_logits.append(logits_t)
            return torch.stack(runtime_logits, dim=0)

    # Case A: Full-width path with non-zero R[:, 3d:], non-zero goal, drives & r_e_out.bias
    d = model.cfg.d_model
    goal_vec = torch.randn(1, d)
    drives = torch.randn(1, model.cfg.p_drives)
    with torch.no_grad():
        st0 = model.init_state("parity-subj")
        r_e0 = model.read_evidence(st0, goal_vec[0])  # empty memory -> r_e_out.bias
        zero_pad = torch.zeros(1, 3, 3 * d)  # action_n + time_emb + source_emb
        aux_x = torch.cat(
            [
                r_e0.view(1, 1, d).expand(1, 3, d),
                goal_vec.unsqueeze(1).expand(1, 3, d),
                zero_pad,
                drives.unsqueeze(1).expand(1, 3, model.cfg.p_drives),
            ],
            dim=-1,
        )
        s1_full = model.forward_stage1_byte_lm(x, aux_x=aux_x, goal_vec=goal_vec)[0]
    rt_full = _run_runtime(goal_vec[0], drives[0])
    assert torch.allclose(s1_full, rt_full, atol=1e-5, rtol=1e-5)

    # Case B: Zero-init Stage-1 checkpoint migration -> standard 3d Stage-1 matches runtime
    model.zero_init_untrained_auxiliary_columns_()
    with torch.no_grad():
        s1_std = model.forward_stage1_byte_lm(x)[0]
    rt_std = _run_runtime(torch.zeros(d), torch.zeros(model.cfg.p_drives))
    assert torch.allclose(s1_std, rt_std, atol=1e-5, rtol=1e-5)


def test_zero_init_auxiliary_columns_and_full_width_gradients() -> None:
    """Zeroing untrained auxiliary columns preserves Stage-1 & trains full `x_g` when provided."""
    torch.manual_seed(102)
    model = TaijiEventGraphV5(_tiny_cfg())
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits_before = model.forward_stage1_byte_lm(x)
    info = model.zero_init_untrained_auxiliary_columns_()
    assert info["groups_updated"] == model.cfg.n_groups
    assert info["elements_zeroed"] > 0
    with torch.no_grad():
        logits_after = model.forward_stage1_byte_lm(x)
    assert torch.equal(logits_before, logits_after)

    # With zeroed aux columns, step-0 op_event_jump is strictly invariant to auxiliary inputs
    st = model.init_state()
    u0 = torch.randn(model.cfg.d_model)
    z0 = torch.zeros(model.cfg.d_model)
    z_drv = torch.zeros(model.cfg.p_drives)
    with torch.no_grad():
        j_zero = model.op_event_jump(
            st, u_n=u0, goal_n=z0, action_n=z0, time_emb=z0, source_emb=z0, drives=z_drv
        )
        j_aux = model.op_event_jump(
            st,
            u_n=u0,
            goal_n=torch.randn(model.cfg.d_model),
            action_n=torch.randn(model.cfg.d_model),
            time_emb=torch.randn(model.cfg.d_model),
            source_emb=torch.randn(model.cfg.d_model),
            drives=torch.randn(model.cfg.p_drives),
        )
    assert torch.allclose(j_zero.h[0], j_aux.h[0], atol=1e-6)

    # Full-width Stage-1 forward receives gradients across auxiliary columns and carries state
    d = model.cfg.d_model
    aux_x = torch.randn(2, 4, 5 * d + model.cfg.p_drives)
    goal_vec = torch.randn(2, d)
    logits_full, (fh, fz, fa) = model.forward_stage1_with_state(x, aux_x=aux_x, goal_vec=goal_vec)
    logits_full.sum().backward()
    g0 = cast(V5EventGroup, model.groups[0])
    assert g0.R.grad is not None
    assert float(g0.R.grad[:, 3 * d :].abs().sum().item()) > 0.0
    assert g0.q_proj.weight.grad is not None
    assert float(g0.q_proj.weight.grad[:, 2 * d :].abs().sum().item()) > 0.0

    logits_cont, _ = model.forward_stage1_with_state(
        x, init_h=fh, init_z=fz, init_a=fa, aux_x=aux_x, goal_vec=goal_vec
    )
    assert logits_cont.shape == (2, 16, model.cfg.vocab_size)


def test_runtime_feed_text_stream_patch_granularity() -> None:
    """Runtime text stream advances `op_event_jump` per 4-byte patch rather than collapsing chunks."""
    torch.manual_seed(103)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(model, max_chunk_bytes=64)
    out = sess.feed_text_stream("s_patch", b"0123456789abcdef", is_final=True)
    assert out["segments_processed"] == 1
    assert out["outputs"][0]["patches_stepped"] == 4
    assert sess.state.event_seq == 4
    assert len(sess.state.event_h_history) == 5  # initial zero + 4 patch jumps


def test_taylor_saliency_retires_dead_old_unit_and_prune_feedback() -> None:
    """Taylor saliency (`|w * dL/dw|`) retires high-norm dead OLD unit over low-norm active NEW unit."""
    torch.manual_seed(104)
    model = TaijiEventGraphV5(_tiny_cfg())
    model.grow_units_v5_neutral_(0, 2, seed=99)
    grp0 = cast(V5EventGroup, model.groups[0])
    ctrl = V5PressureGrowthController(
        model.cfg.n_groups,
        PressureGrowthConfig(window_size=4, cooldown_evals=3, min_val_slope=1e-3),
    )

    with torch.no_grad():
        # Make old unit u0 large-norm (norm >> new units) and give newborn index -1 modest non-zero weights
        grp0.R[0].fill_(2.0)
        grp0.P[:, 0].fill_(2.0)
        grp0.R[-1].fill_(0.05)
        grp0.P[:, -1].fill_(0.05)
        grp0.W_in[-1].fill_(0.05)
        grp0.W_out[:, -1].fill_(0.05)

    for g_idx in range(model.cfg.n_groups):
        grp = cast(V5EventGroup, model.groups[g_idx])
        grp.R.grad = torch.ones_like(grp.R) * 0.1
        grp.P.grad = torch.ones_like(grp.P) * 0.1
        grp.W_in.grad = torch.ones_like(grp.W_in) * 0.1
        grp.W_out.grad = torch.ones_like(grp.W_out) * 0.1

    with torch.no_grad():
        # Zero out gradients specifically on high-norm old unit u0 -> zero loss contribution
        assert grp0.R.grad is not None and grp0.P.grad is not None
        assert grp0.W_in.grad is not None and grp0.W_out.grad is not None
        grp0.R.grad[0].zero_()
        grp0.P.grad[:, 0].zero_()
        grp0.W_in.grad[0].zero_()
        grp0.W_out.grad[:, 0].zero_()

    ctrl.observe_step(model, 1.8)
    scores, mode = ctrl.get_unit_saliency_scores(model, 0)
    assert mode == "taylor_ema"
    assert float(scores[0].item()) == 0.0
    assert float(scores[-1].item()) > 0.0

    ev = model.prune_units_equal_standing_(0, scores, prune_k=1, min_units=8)
    assert "u0" in ev["removed_unit_ids"]
    assert grp0.unit_ids[-1].startswith("g0_b")

    # Churn feedback dampens demand scale when recent births get heavily pruned, and recovers on 0-prune
    ctrl.record_growth_applied({0: 4})
    assert ctrl.group_stats[0].last_grown_count == 4
    dampened = ctrl.record_prune_feedback({0: list(ev["keep_indices"])}, {0: 3})
    assert dampened[0] < 1.0
    recovered = ctrl.record_prune_feedback({}, {})
    assert recovered[0] > dampened[0]


def test_disjoint_val_splits_and_monotonic_lr_schedule() -> None:
    """Validation memmap splits cleanly 70/30 and LR continues smoothly past resume."""
    arr = np.arange(1000, dtype=np.uint16)
    vs, vc = _split_val_memmap(cast(np.memmap, arr), seq_len=32)
    assert len(vs) == 700 and len(vc) == 300
    assert int(vs[-1]) < int(vc[0])

    lr_end_r1 = _compute_scheduled_lr(
        sched_step=100, total_sched_steps=200, warmup_steps=20, peak_lr=3e-4, min_lr=6e-5
    )
    lr_start_r2 = _compute_scheduled_lr(
        sched_step=101, total_sched_steps=200, warmup_steps=0, peak_lr=3e-4, min_lr=6e-5
    )
    assert lr_start_r2 < lr_end_r1


def test_trainer_cli_smoke_cross_event_and_taylor_prune(tmp_path: Path) -> None:
    """Run short CLI smoke verifying disjoint val logging, LR state, and cross-event gradients."""
    rng = np.random.default_rng(77)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    rng.integers(0, 256, size=4096, dtype=np.uint16).tofile(train_bin)
    rng.integers(0, 256, size=512, dtype=np.uint16).tofile(val_bin)
    out_dir = tmp_path / "out_smoke"

    cmd = [
        sys.executable,
        "-m",
        "scripts.training.distill_v4_to_v5_stage1",
        "--preset",
        "v5_ref_small",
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
        "0.0",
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
        "--zero-init-aux-cols",
        "--device",
        "cpu",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics) >= 3
    assert any(m["step"] == 2 and m["cw_loss"] > 0.0 for m in metrics)
    assert all("ctrl_val_loss" in m for m in metrics)
    ck = torch.load(out_dir / "latest_v5.pt", map_location="cpu", weights_only=False)
    assert "lr_schedule_state" in ck
    assert ck["lr_schedule_state"]["sched_step"] == 4
    assert "sampler_state" in ck


def _has_nonzero_grad(mod: torch.nn.Module) -> bool:
    return any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in mod.parameters()
    )


def test_cross_event_window_full_gradient_flow_and_dt_history() -> None:
    """Fix #1/#5/#6: Cross-event window keeps live evidence/work grads and event_h_history."""
    torch.manual_seed(201)
    model = TaijiEventGraphV5(_tiny_cfg())
    model.grow_residual_group_neutral_(tau_init=4.0)
    with torch.no_grad():
        model.work_readout_proj.weight.copy_(torch.eye(model.cfg.d_model) * 0.1)
        model.mem_readout_proj.weight.copy_(torch.eye(model.cfg.d_model) * 0.1)
        model.wb_out.weight.add_(torch.randn_like(model.wb_out.weight) * 0.1)
    model.train()

    u0 = torch.randn(model.cfg.d_model) * 0.5
    u1 = torch.randn(model.cfg.d_model) * 0.5
    u2 = torch.randn(model.cfg.d_model) * 0.5
    events = [
        {
            "dt": 0.5,
            "u_n": u0,
            "goal": u0.detach(),
            "target_u_next": u1.detach(),
            "true_duration_s": 0.25,
            "evidence_vec": u0.detach(),
            "record_id": "cw_ev0",
            "work_microsteps": 1,
        },
        {
            "dt": 0.5,
            "u_n": u1,
            "goal": u0.detach(),
            "target_u_next": u2.detach(),
            "true_duration_s": 0.25,
            "evidence_vec": u1.detach(),
            "record_id": "cw_ev1",
            "mem_query": u0.detach(),
            "mem_target": u0.detach(),
            "work_microsteps": 1,
        },
        {
            "dt": 0.25,
            "u_n": u2,
            "goal": u0.detach(),
            "mem_query": u0.detach(),
            "mem_target": u0.detach(),
            "byte_ids": [65, 66, 67, 68],
            "work_microsteps": 1,
        },
    ]
    out = model.forward_cross_event_window(events, allowed_scopes={"public"})
    loss = out["loss"]
    loss.backward()

    grp0 = cast(V5EventGroup, model.groups[0])
    assert _has_nonzero_grad(model.K_heads[0])
    assert _has_nonzero_grad(model.V_heads[0])
    assert _has_nonzero_grad(model.write_heads[0])
    assert _has_nonzero_grad(model.Q_heads[0])
    assert _has_nonzero_grad(model.phi_enc)
    assert _has_nonzero_grad(grp0.W_init_work)
    assert _has_nonzero_grad(grp0.work_v)
    assert grp0.M_h.grad is not None and grp0.M_h.grad.abs().sum() > 0
    assert grp0.M_z.grad is not None and grp0.M_z.grad.abs().sum() > 0
    assert _has_nonzero_grad(model.world_heads[0])
    assert float(out["l_mem"].item()) > 0.0
    # initial zero + 3 events = 4 history entries (dt > 0 and byte_ids no longer drop history)
    assert len(out["final_state"].event_h_history) == 4


def test_dynamic_evidence_heads_and_op_flow_res_decay() -> None:
    """Fix #2: Growing evidence heads stays in sync across init_state, op_flow, encode_record."""
    torch.manual_seed(202)
    model = TaijiEventGraphV5(_tiny_cfg())
    model.grow_evidence_head_neutral_(delta_init=0.05)
    model.grow_residual_group_neutral_(tau_init=1.0)
    assert len(model.K_heads) == 3

    st = model.init_state()
    assert len(st.A) == 3 and len(st.B) == 3 and len(st.res_h) == 1
    assert "public" in st.A_by_scope and len(st.A_by_scope["public"]) == 3

    # Populate res_h non-zero and encode record into all 3 heads
    with torch.no_grad():
        st.res_h[0].fill_(2.0)
    res_norm_before = float(st.res_h[0].norm().item())
    st_flow = model.op_flow(st, dt=1.0)
    assert float(st_flow.res_h[0].norm().item()) < res_norm_before
    ks, vs, ws = model.encode_record(torch.randn(model.cfg.d_model))
    assert len(ks) == 3 and len(vs) == 3 and len(ws) == 3


def test_empty_evidence_zero_and_work_readout_zero_init() -> None:
    """Fix #5/#6: Empty memory returns exact 0 (no r_e_out.bias leak) & zero-init work readout."""
    torch.manual_seed(203)
    model = TaijiEventGraphV5(_tiny_cfg())
    with torch.no_grad():
        model.r_e_out.bias.fill_(5.0)
    st = model.init_state()
    empty_r = model.read_evidence(st, torch.randn(model.cfg.d_model))
    assert float(empty_r.abs().max().item()) == 0.0

    # Zero-init work_readout_proj keeps decode & option outputs invariant to non-zero w_work
    model.eval()
    goal = torch.randn(model.cfg.d_model)
    st_reset = model.op_work_step(
        st,
        goal=goal,
        source_mode=torch.zeros(model.cfg.d_model),
        n_microsteps=1,
        differentiable=True,
        reset_work=True,
    )
    loss_w = st_reset.w_work[0].pow(2).sum()
    loss_w.backward()
    grp0 = cast(V5EventGroup, model.groups[0])
    assert grp0.W_init_work.weight.grad is not None and grp0.W_init_work.weight.grad.abs().sum() > 0

    with torch.no_grad():
        logits_a, _ = model.decode_next_byte_logits(st, 65, goal=goal)
        st_perturbed = st.clone_detached()
        for w in st_perturbed.w_work:
            w.fill_(3.0)
        logits_b, _ = model.decode_next_byte_logits(st_perturbed, 65, goal=goal)
        assert torch.allclose(logits_a, logits_b, atol=1e-6)

        model.work_readout_proj.weight.fill_(0.25)
        logits_c, _ = model.decode_next_byte_logits(st_perturbed, 65, goal=goal)
        assert not torch.allclose(logits_a, logits_c, atol=1e-4)


def test_runtime_rl_sampling_exact_is_replay_and_term_action() -> None:
    """Fix #3: Runtime supports exploration sampling, arg replay, and real term_action."""
    torch.manual_seed(204)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(model, default_sample_action=True)
    sess.goal_tree.add_goal("g_rl", "explore and update")

    r1 = sess.admit_and_step_event(
        event_id="rl_e1",
        t_observed=1.0,
        t_received=1.0,
        u_n=torch.randn(model.cfg.d_model),
        goal_id="g_rl",
        sample_action=True,
    )
    zero_u = torch.zeros(model.cfg.d_model)
    r2 = sess.admit_and_step_event(
        event_id="rl_e2",
        t_observed=2.0,
        t_received=2.0,
        u_n=zero_u,
        goal_id="g_rl",
        sample_action=False,
    )
    r3 = sess.admit_and_step_event(
        event_id="rl_e3",
        t_observed=3.0,
        t_received=3.0,
        u_n=zero_u,
        goal_id="g_rl",
        sample_action=False,
    )
    sess.settle_receipt(receipt_id="rc_1", t_occurred=r1["t_env"] - 1e-4, reward=1.0)
    sess.settle_receipt(receipt_id="rc_2", t_occurred=r2["t_env"] - 1e-4, reward=0.5)
    sess.settle_receipt(receipt_id="rc_3", t_occurred=r3["t_env"] - 1e-4, reward=0.25)

    assert len(sess.trajectory_buffer) == 3
    for item in sess.trajectory_buffer:
        assert "arg_disc_idx" in item and "arg_cont_raw_sample" in item and "term_action" in item
    assert any(float(it["term_action"]) == 0.0 for it in sess.trajectory_buffer) or (
        sess.trajectory_buffer[1]["chosen_idx"] != sess.trajectory_buffer[2]["chosen_idx"]
    )

    # Bump weights to force off-policy IS branch via policy chain digest change
    with torch.no_grad():
        model.opt_P.weight.add_(1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    upd = sess.update_policy_on_trajectories(opt, allow_off_policy_is=True)
    assert upd["updated"] == 3
    assert upd["used_is"] == 3
    assert upd["rejected_off_policy"] == 0
    assert upd["loss"] >= 0.0


def test_late_rollback_transactional_no_duplicates_and_receipts() -> None:
    """Fix #4: Late-within-tolerance rollback truncates intervals/trajs/actions and preserves receipts."""
    torch.manual_seed(205)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(model, late_tolerance_s=5.0, default_sample_action=False)
    sess.admit_and_step_event(
        event_id="ev_t1", t_observed=1.0, t_received=1.0, u_n=torch.ones(model.cfg.d_model) * 0.2
    )
    sess.admit_and_step_event(
        event_id="ev_t3", t_observed=3.0, t_received=3.0, u_n=torch.ones(model.cfg.d_model) * 0.6
    )
    sess.settle_receipt(receipt_id="rec_late_keep", t_occurred=1.5, reward=2.5)

    late_res = sess.admit_and_step_event(
        event_id="ev_t2_late",
        t_observed=2.0,
        t_received=3.2,
        u_n=torch.ones(model.cfg.d_model) * 0.4,
    )
    assert late_res["schedule_status"] == "late_within_tolerance"
    # Rolled back to snapshot at t=1.0, so only [ev_t2_late, ev_t3] replayed -> 3 total, zero duplicates
    assert late_res["replayed_events"] == 2
    assert len(sess.reward_ledger.intervals) == 3
    assert len(sess.trajectory_buffer) == 3
    assert len(sess.action_log) == 3
    total_settled_reward = sum(rec.direct_reward for rec in sess.reward_ledger.intervals)
    assert abs(total_settled_reward - 2.5) < 1e-6


def test_option_critic_termination_gradient_sign_and_prev_option() -> None:
    """Fix #1: Verify Option-Critic termination gradient sign and `prev_option_idx` tracking."""
    for term_action in (1.0, 0.0):
        for cont_q_val, expected_sign in ((2.0, 1.0), (0.0, -1.0)):
            beta = torch.tensor([0.4, 0.6, 0.5, 0.5], dtype=torch.float32, requires_grad=True)
            opt_out = {
                "value": torch.tensor(1.0),
                "q": torch.zeros(4),
                "risk": torch.zeros(4),
                "probs": torch.full((4,), 0.25),
                "beta_term_all": beta,
                "joint_log_prob": torch.tensor(math.log(0.25)),
            }
            out_losses = compute_v5_option_losses(
                opt_out=opt_out,
                chosen_idx=1,
                term_option_idx=0,
                td_target_detached=torch.tensor(1.0),
                failed_within_horizon=0.0,
                term_action=term_action,
                cont_return_detached=torch.tensor(cont_q_val),
            )
            out_losses["l_term"].backward()
            assert beta.grad is not None
            # When Q_cont > V (expected_sign=+1), gradient ascent on -l_term shrinks beta -> dL/dbeta > 0
            assert float(beta.grad[0].item()) * expected_sign > 0.0

    torch.manual_seed(301)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(model, default_sample_action=False)
    sess.admit_and_step_event(
        event_id="oc_1", t_observed=1.0, t_received=1.0, u_n=torch.randn(model.cfg.d_model)
    )
    sess.admit_and_step_event(
        event_id="oc_2", t_observed=2.0, t_received=2.0, u_n=torch.randn(model.cfg.d_model)
    )
    assert sess.trajectory_buffer[0]["prev_option_idx"] is None
    assert sess.trajectory_buffer[1]["prev_option_idx"] == sess.trajectory_buffer[0]["chosen_idx"]


def test_world_model_causal_post_jump_nll_and_outcome_grads() -> None:
    """Fix #2: Post-jump world prediction supervises mean, logvar, outcome, and duration."""
    torch.manual_seed(302)
    model = TaijiEventGraphV5(_tiny_cfg())
    d = model.cfg.d_model
    u0 = torch.randn(d)
    u1 = torch.randn(d)
    events = [
        {
            "dt": 0.0,
            "u_n": u0,
            "target_u_next": u1.detach(),
            "pred_horizon_dt": 0.5,
            "true_duration_s": 0.5,
            "outcome_target": 1,
        },
        {
            "dt": 0.5,
            "u_n": u1,
        },
    ]
    out = model.forward_cross_event_window(events)
    assert float(out["l_world"].item()) >= 0.0
    out["loss"].backward()

    for wh_mod in model.world_heads:
        wh_last = cast(torch.nn.Linear, cast(torch.nn.Sequential, wh_mod)[2])
        assert wh_last.weight.grad is not None
        g = wh_last.weight.grad
        assert float(g[:d].abs().sum().item()) > 0.0
        assert float(g[d : 2 * d].abs().sum().item()) > 0.0
        assert float(g[2 * d : 2 * d + 2].abs().sum().item()) > 0.0
        assert float(g[2 * d + 2].abs().sum().item()) > 0.0

    # Causal post-jump check: changing u_n on ev0 alters ev0's world loss immediately
    out_alt = model.forward_cross_event_window(
        [
            {
                "dt": 0.0,
                "u_n": u0 + 3.0,
                "target_u_next": u1.detach(),
                "pred_horizon_dt": 0.5,
                "true_duration_s": 0.5,
                "outcome_target": 1,
            },
            {"dt": 0.5, "u_n": u1},
        ]
    )
    assert abs(float(out["l_world"].item()) - float(out_alt["l_world"].item())) > 1e-4


def test_revoke_delete_no_resurrection_stream_summary_and_log_bounds() -> None:
    """Fix #3: Delete barriers prevent late resurrection, stream saves full summary, logs stay capped."""
    torch.manual_seed(303)
    model = TaijiEventGraphV5(_tiny_cfg())
    d = model.cfg.d_model

    # 1) Hard delete barrier survives late-within-tolerance rollback & scrubs snapshots
    sess = V5SubjectSession(model, late_tolerance_s=5.0, default_sample_action=False)
    sess.admit_and_step_event(
        event_id="sec_e1",
        t_observed=1.0,
        t_received=1.0,
        u_n=torch.randn(d),
        save_derived_conclusion=True,
    )
    sess.admit_and_step_event(event_id="pub_e3", t_observed=3.0, t_received=3.0, u_n=torch.randn(d))
    sess.revoke_or_delete_evidence(action="delete", record_id="sec_e1")
    assert all(c.record_id != "sec_e1" for c in sess.state.contributions)
    for _, _, snap_st, _ in sess.snapshots:
        assert all(c.record_id != "sec_e1" for c in snap_st.contributions)

    late_res = sess.admit_and_step_event(
        event_id="late_e2", t_observed=2.0, t_received=3.1, u_n=torch.randn(d)
    )
    assert late_res["schedule_status"] == "late_within_tolerance"
    assert all(c.record_id != "sec_e1" for c in sess.state.contributions)
    assert not any("sec_e1" in c.source_deps for c in sess.conclusions.active_conclusions())

    # 2) Streaming writes full-segment summary evidence and replays prefix patches on late arrival
    sess_s = V5SubjectSession(model, max_chunk_bytes=64, late_tolerance_s=5.0)
    raw_bytes = b"ABCD" * 4  # 4 patches of patch_size=4
    expected_b = torch.tensor(list(raw_bytes), dtype=torch.long)
    with torch.no_grad():
        expected_summary = model.text_organ.encode_patches(expected_b, patch_size=4).mean(dim=0)
    st_res = sess_s.feed_text_stream("st1", raw_bytes, is_final=True)
    assert st_res["segments_processed"] == 1
    assert sess_s.state.event_seq == 4
    rec_contribs = [c for c in sess_s.state.contributions if c.record_id == "st1#seg0"]
    assert rec_contribs and rec_contribs[0].raw_vec is not None
    assert torch.allclose(rec_contribs[0].raw_vec, expected_summary, atol=1e-5)

    # Trigger late replay starting before t=0.01 (rollback to snapshot 0 -> replays stream event)
    late_after_stream = sess_s.admit_and_step_event(
        event_id="earlier_ev", t_observed=0.005, t_received=0.02, u_n=torch.zeros(d)
    )
    assert late_after_stream["replayed_events"] == 2
    assert sess_s.state.event_seq == 5
    assert len(sess_s.state.event_h_history) == 6

    # 3) Runtime logs respect bounds
    sess_b = V5SubjectSession(model, max_snapshots=3, max_replay_log=3, max_action_log=4)
    for k in range(8):
        sess_b.admit_and_step_event(
            event_id=f"b_{k}", t_observed=float(k + 1), t_received=float(k + 1), u_n=torch.zeros(d)
        )
    assert len(sess_b.snapshots) <= 3
    assert len(sess_b.replay_log) <= 3
    assert len(sess_b.action_log) <= 4
    assert len(sess_b.scheduler.queue) <= 4


def test_grow_units_inherits_group_timescale() -> None:
    """Fix #4: Newborn units inherit their parent group's slow/fast timescale logit."""
    model = TaijiEventGraphV5(_tiny_cfg(n_groups=4, taus=(0.1, 1.0, 10.0, 100.0)))
    grp3 = cast(V5EventGroup, model.groups[3])
    orig_med_z = float(grp3.gamma_z_raw.detach().median().item())
    orig_med_a = float(grp3.gamma_a_raw.detach().median().item())
    assert orig_med_z < -5.0

    model.grow_units_v5_neutral_(3, 4, seed=304)
    assert torch.allclose(grp3.gamma_z_raw[-4:], torch.full((4,), orig_med_z), atol=1e-5)
    assert torch.allclose(grp3.gamma_a_raw[-4:], torch.full((4,), orig_med_a), atol=1e-5)
    _, gz, ga = grp3.rates()
    assert float(gz[-1].item()) < 0.05 and float(ga[-1].item()) < 0.05


def test_stage1_vs_runtime_residual_group_out_proj_parity() -> None:
    """Fix #5: Stage-1 forward includes `rg.out_proj` into `h_cand`, matching runtime decode."""
    torch.manual_seed(305)
    model = TaijiEventGraphV5(_tiny_cfg())
    model.grow_residual_group_neutral_(tau_init=8.0)
    rg0 = cast(V5AdditiveResidualGroup, model.residual_groups[0])
    with torch.no_grad():
        rg0.out_proj.weight.copy_(torch.randn_like(rg0.out_proj.weight) * 0.25)
        model.readout_res.weight.copy_(torch.randn_like(model.readout_res.weight) * 0.25)
        model.wb_out.weight.add_(torch.randn_like(model.wb_out.weight) * 0.15)
        model.readout_v.weight.add_(torch.randn_like(model.readout_v.weight) * 0.15)
    model.eval()

    byte_seq = torch.randint(0, 256, (1, 16), dtype=torch.long)
    with torch.no_grad():
        s1_logits = model.forward_stage1_byte_lm(byte_seq)[0]
        rt_state = model.init_state()
        zero_vec = torch.zeros(model.cfg.d_model)
        zero_drv = torch.zeros(model.cfg.p_drives)
        u_patches = model.text_organ.encode_patches(byte_seq[0], patch_size=model.cfg.patch_size)
        rt_logits = []
        p_sz = model.cfg.patch_size
        for p_idx in range(u_patches.shape[0]):
            for t_off in range(p_sz):
                t_pos = p_idx * p_sz + t_off
                if t_pos < 16:
                    logits_t, next_expr = model.decode_next_byte_logits(
                        rt_state, int(byte_seq[0, t_pos].item()), zero_vec
                    )
                    rt_state.expr_state = next_expr
                    rt_logits.append(logits_t)
            rt_state = model.op_event_jump(
                rt_state,
                u_n=u_patches[p_idx],
                goal_n=zero_vec,
                action_n=zero_vec,
                time_emb=zero_vec,
                source_emb=zero_vec,
                drives=zero_drv,
            )
        rt_tensor = torch.stack(rt_logits, dim=0)
    assert float((s1_logits - rt_tensor).abs().max().item()) < 1e-5

    model.train()
    model.zero_grad(set_to_none=True)
    model.forward_stage1_byte_lm(byte_seq).pow(2).mean().backward()
    assert rg0.out_proj.weight.grad is not None
    assert float(rg0.out_proj.weight.grad.abs().sum().item()) > 0.0


def test_support_sets_empty_zero_and_cross_event_expr_continuity() -> None:
    """Fix #6: Support-set empty query returns exact 0 & multi-event byte decoding persists expr."""
    torch.manual_seed(306)
    model = TaijiEventGraphV5(_tiny_cfg())
    with torch.no_grad():
        model.r_e_out.bias.fill_(4.0)
    st = model.init_state()
    res_sets = model.read_evidence_support_sets(
        st, torch.randn(model.cfg.d_model), [set(), {"missing_rec"}]
    )
    assert len(res_sets) == 2
    for entry in res_sets:
        assert float(cast(torch.Tensor, entry["read_vec"]).abs().max().item()) == 0.0

    out = model.forward_cross_event_window(
        [
            {"dt": 0.0, "u_n": torch.randn(model.cfg.d_model), "byte_ids": [65, 66, 67]},
            {"dt": 0.25, "u_n": torch.randn(model.cfg.d_model), "byte_ids": [68, 69]},
        ]
    )
    assert out["final_state"].expr_state.emitted_bytes == [65, 66, 68]
    assert len(out["final_state"].event_h_history) == 3


def test_solve_f_bf16_autocast_safe() -> None:
    """Fix #1 (round 3): `solve_F` promotes BF16 safely so Cholesky never throws under autocast."""
    torch.manual_seed(401)
    model = TaijiEventGraphV5(_tiny_cfg())
    k = model.cfg.mem_k
    v = model.cfg.mem_v
    d = model.cfg.d_model
    A_bf = (torch.eye(k) * 0.5).to(dtype=torch.bfloat16)
    B_bf = torch.randn(k, v).to(dtype=torch.bfloat16)
    sol_bf = model.solve_F(A_bf, B_bf, 0)
    assert sol_bf.dtype == torch.bfloat16
    assert torch.isfinite(sol_bf).all()

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model.forward_cross_event_window(
            [
                {
                    "dt": 0.0,
                    "u_n": torch.randn(d),
                    "target_u_next": torch.randn(d),
                    "pred_horizon_dt": 0.25,
                    "evidence_vec": torch.randn(d),
                },
                {
                    "dt": 0.25,
                    "u_n": torch.randn(d),
                    "mem_query": torch.randn(d),
                    "mem_target": torch.randn(d),
                },
            ]
        )
    out["loss"].backward()
    assert _has_nonzero_grad(model.K_heads[0])


def test_rl_next_value_bootstrap_and_enc_rev_migration() -> None:
    """Fix #2 (round 3): `next_value` bootstraps SMDP tail returns & policy step bumps `enc_rev`."""
    led = IntervalRewardLedger()
    led.register_interval("iv0", 0.0, 1.0, compute_cost=1.0)
    led.attribute_receipt("rc0", 0.5, 1.0)
    rets = led.compute_discounted_returns(beta_time=0.0, beta_compute=0.0, next_value=10.0)
    assert abs(rets[0] - 11.0) < 1e-6

    torch.manual_seed(402)
    model = TaijiEventGraphV5(_tiny_cfg())
    with torch.no_grad():
        model.mem_readout_proj.weight.fill_(0.25)
    sess = V5SubjectSession(model, default_sample_action=True)
    d = model.cfg.d_model
    r1 = sess.admit_and_step_event(
        event_id="ev_rl_mig",
        t_observed=1.0,
        t_received=1.0,
        u_n=torch.randn(d),
        evidence_action="add",
    )
    sess.settle_receipt(receipt_id="rc_mig", t_occurred=r1["t_env"] - 1e-4, reward=1.5)
    enc_before = sess.state.enc_rev
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    upd = sess.update_policy_on_trajectories(opt, next_value=5.0)
    assert upd["updated"] == 1
    assert upd["enc_rev_bumped"] is True
    assert upd["enc_rev"] == enc_before + 1
    assert sess.state.enc_rev == enc_before + 1


def test_imagine_rollout_scope_isolation_and_pre_flow_prediction() -> None:
    """Fix #3 (round 3): `imagine_rollout` isolates `allowed_scopes` and predicts pre-flow."""
    torch.manual_seed(403)
    model = TaijiEventGraphV5(_tiny_cfg())
    with torch.no_grad():
        model.mem_readout_proj.weight.copy_(torch.eye(model.cfg.d_model) * 0.5)
    d = model.cfg.d_model
    st_pub = model.init_state()
    st_pub, _ = model.op_evidence_edit(
        st_pub, action="add", record_id="r_pub", raw_vec=torch.ones(d), access_scope="public"
    )
    st_both, _ = model.op_evidence_edit(
        st_pub,
        action="add",
        record_id="r_priv",
        raw_vec=-3.0 * torch.ones(d),
        access_scope="private",
    )
    goal = torch.ones(d) * 0.5
    acts = [torch.randn(d), torch.randn(d)]
    dts = [1.5, 2.0]
    drv = torch.zeros(model.cfg.p_drives)

    tr_only_pub = model.imagine_rollout(
        st_pub, goal=goal, actions=acts, dts=dts, drives=drv, allowed_scopes={"public"}
    )
    tr_both_scoped = model.imagine_rollout(
        st_both, goal=goal, actions=acts, dts=dts, drives=drv, allowed_scopes={"public"}
    )
    tr_both_unscoped = model.imagine_rollout(
        st_both, goal=goal, actions=acts, dts=dts, drives=drv, allowed_scopes=None
    )

    for s_a, s_b in zip(tr_only_pub, tr_both_scoped, strict=True):
        assert torch.allclose(s_a["u_next_mean"], s_b["u_next_mean"], atol=1e-6)
    assert not torch.allclose(
        tr_both_scoped[0]["u_next_mean"], tr_both_unscoped[0]["u_next_mean"], atol=1e-4
    )

    direct_pre = model.predict_world(st_both, goal, acts[0], dts[0], allowed_scopes={"public"})
    assert torch.allclose(tr_both_scoped[0]["u_next_mean"], direct_pre["u_next_mean"], atol=1e-6)


def test_late_event_older_than_evicted_snapshots_downgrades_to_reverify() -> None:
    """Fix #4 (round 3): Late arrival before evicted oldest snapshot downgrades to verify."""
    torch.manual_seed(404)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(
        model, max_snapshots=2, late_tolerance_s=5.0, default_sample_action=False
    )
    d = model.cfg.d_model
    for t_val in (1.0, 2.0, 3.0, 4.0):
        sess.admit_and_step_event(
            event_id=f"ev_{t_val}", t_observed=t_val, t_received=t_val, u_n=torch.randn(d)
        )
    assert sess.snapshots[0][1] >= 3.0
    late_res = sess.admit_and_step_event(
        event_id="ev_too_old", t_observed=1.5, t_received=4.1, u_n=torch.randn(d)
    )
    assert late_res["schedule_status"] == "late_requires_reverify"
    assert late_res["downgraded_from_snapshot_eviction"] is True
    assert late_res["replayed_events"] == 0
    assert late_res["proposal"].tool_name == "verify"


def test_stream_exact_chunk_no_nul_event_and_work_buffer_multigroup() -> None:
    """Fix #5 (round 3): Exact chunk flush avoids phantom NUL & work_buffer uses all groups."""
    torch.manual_seed(405)
    model = TaijiEventGraphV5(_tiny_cfg())
    sess = V5SubjectSession(model, max_chunk_bytes=16)
    out = sess.feed_text_stream("exact16", b"0123456789abcdef", is_final=True)
    assert out["segments_processed"] == 1
    assert len(sess.state.contributions) == len(model.K_heads)
    assert sess.feed_text_stream("exact16", b"more", is_final=True)["segments_processed"] == 0

    d = model.cfg.d_model
    st_w = model.init_state()
    with torch.no_grad():
        st_w.w_work[0].zero_()
        st_w.w_work[1].fill_(2.5)
    st_w2 = model.op_work_step(
        st_w, goal=torch.zeros(d), source_mode=torch.zeros(d), n_microsteps=1
    )
    assert float(st_w2.work_buffer[-1].abs().sum().item()) > 0.0

    model.grow_residual_group_neutral_(tau_init=4.0)
    st_res = model.align_state_after_residual_group_growth(st_w2, n_added=1)
    assert len(st_res.res_h) == 1
    assert tuple(st_res.res_h[0].shape) == (d,)


def test_from_capsule_refreshes_enc_digest_no_false_bump() -> None:
    """`from_capsule` syncs `_last_enc_digest` so clean reload never triggers false `enc_rev`."""
    torch.manual_seed(406)
    model = TaijiEventGraphV5(_tiny_cfg())
    cap = model.export_capsule()
    reloaded = TaijiEventGraphV5.from_capsule(cap, device="cpu")
    st = reloaded.init_state()
    assert reloaded.check_and_bump_enc_rev_(st) is False
    assert st.enc_rev == 1

    with torch.no_grad():
        cast(torch.nn.Linear, reloaded.Q_heads[0]).weight.add_(0.1)
    assert reloaded.check_and_bump_enc_rev_(st) is True
    assert st.enc_rev == 2


def test_repair_polluted_group_timescales_and_v8_synthetic_drills() -> None:
    """Verify slow-group timescale repair is Stage-1 zero-perturbation and drills are clean."""
    torch.manual_seed(501)
    model = TaijiEventGraphV5(_tiny_cfg(n_groups=4, taus=(0.1, 1.0, 10.0, 100.0)))
    grp3 = cast(V5EventGroup, model.groups[3])
    with torch.no_grad():
        # Simulate polluted slow units from legacy 0.0 padding
        grp3.gamma_z_raw[-3:].zero_()
        grp3.gamma_a_raw[-3:].zero_()
    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits_before = model.forward_stage1_byte_lm(x)
    info = repair_polluted_group_timescales_(model)
    assert 3 in info["repaired_groups"]
    assert info["repaired_z_units"] == 3 and info["repaired_a_units"] == 3
    with torch.no_grad():
        logits_after = model.forward_stage1_byte_lm(x)
    assert torch.allclose(logits_before, logits_after, atol=1e-7)
    _, gz, ga = grp3.rates()
    assert float(gz.mean().item()) < 0.05 and float(ga.mean().item()) < 0.05

    rng_a = np.random.default_rng(1001)
    rng_b = np.random.default_rng(1002)
    docs_a = {generate_synthetic_cognitive_doc(rng_a, i)[1] for i in range(40)}
    docs_b = {generate_synthetic_cognitive_doc(rng_b, i)[1] for i in range(40)}
    assert len(docs_a) == 40 and docs_a.isdisjoint(docs_b)
    assert clean_curriculum_text("作者：匿名\n正常正文内容大于二十字节的测试文本。") is not None
    assert clean_curriculum_text("我是作为一个人工智能助手回答。") is None


def test_cross_event_contrastive_memory_loss_and_classroom_filter() -> None:
    """Verify batch contrastive retrieval loss wakes Q/K/V/write/phi grads & filters classroom."""
    torch.manual_seed(502)
    model = TaijiEventGraphV5(_tiny_cfg())
    inp = torch.randint(0, 256, (2, 48), dtype=torch.long)
    out = _compute_cross_event_window_loss(model, inp, torch.device("cpu"))
    assert "l_contrast" in out
    assert float(out["l_contrast"].item()) >= 0.0
    out["loss"].backward()
    assert _has_nonzero_grad(model.K_heads[0])
    assert _has_nonzero_grad(model.Q_heads[0])
    assert _has_nonzero_grad(model.V_heads[0])
    assert _has_nonzero_grad(model.write_heads[0])
    assert _has_nonzero_grad(model.phi_enc)

    assert clean_curriculum_text("老师：同学们，今天我们一起朗读课文并体会其中的道理。") is None
    assert clean_curriculum_text("课程过程：\n先介绍背景知识，再进行自由讨论。") is None
    assert clean_curriculum_text("从0数到400：0,1,2,3,4,5,6,7,8,9,10,11") is None
    assert clean_curriculum_text("杭州是浙江省省会，位于钱塘江下游与京杭大运河南端。") is not None


def test_exact_reference_wb_and_expr_ctx_neutral_parity_and_causality() -> None:
    """Verify legacy neutral load, Stage-1 vs runtime parity past window cap, causality, & grads."""
    torch.manual_seed(601)
    cfg = _tiny_cfg(work_buffer_cap=6)
    m = TaijiEventGraphV5(cfg)
    x_short = torch.randint(0, 256, (2, 16), dtype=torch.long)

    # 1. Legacy capsule warmstart (strip new keys) -> exact 0.0 logit delta
    cap = m.export_capsule()
    sd_legacy = {
        k: v
        for k, v in cap["state_dict"].items()
        if not (k.startswith(("wb_rel_bias", "wb_u_", "expr_ctx_")))
    }
    cap_legacy = {**cap, "state_dict": sd_legacy}
    m_legacy = TaijiEventGraphV5.from_capsule(cap_legacy, device="cpu")
    with torch.no_grad():
        assert torch.allclose(
            m.forward_stage1_byte_lm(x_short),
            m_legacy.forward_stage1_byte_lm(x_short),
            atol=0.0,
            rtol=0.0,
        )

    # 2. Step-1 & Step-2 nonzero gradient flow from zero-init
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m.forward_stage1_byte_lm(x_short).pow(2).mean().backward()
    assert m.wb_rel_bias.grad is None or float(m.wb_rel_bias.grad.abs().max().item()) == 0.0
    assert float(m.expr_ctx_out.weight.grad.abs().max().item()) > 0.0  # type: ignore[union-attr]
    # Also verify wb_rel_bias & wb_u_* wake immediately when wb_out is active, and expr_ctx QKV wake on step 2
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        m.wb_out.weight.add_(torch.randn_like(m.wb_out.weight) * 0.2)
    m.forward_stage1_byte_lm(x_short).pow(2).mean().backward()
    for p in (
        m.wb_rel_bias,
        m.wb_u_q.weight,
        m.wb_u_k.weight,
        m.wb_u_v.weight,
        m.expr_ctx_q.weight,
        m.expr_ctx_k.weight,
        m.expr_ctx_v.weight,
        m.expr_ctx_rel_bias,
    ):
        assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0
    opt.zero_grad()

    # 3. Full parity past work_buffer_cap=6 (seq_len=36 -> 9 patches > 6) with all new modules active
    m2 = TaijiEventGraphV5(cfg)
    with torch.no_grad():
        m2.readout_v.weight.add_(torch.randn_like(m2.readout_v.weight) * 0.2)
        m2.wb_out.weight.add_(torch.randn_like(m2.wb_out.weight) * 0.2)
        m2.wb_rel_bias.add_(torch.randn_like(m2.wb_rel_bias) * 0.15)
        m2.wb_u_q.weight.add_(torch.randn_like(m2.wb_u_q.weight) * 0.15)
        m2.wb_u_k.weight.add_(torch.randn_like(m2.wb_u_k.weight) * 0.15)
        m2.wb_u_v.weight.add_(torch.randn_like(m2.wb_u_v.weight) * 0.15)
        m2.expr_ctx_rel_bias.add_(torch.randn_like(m2.expr_ctx_rel_bias) * 0.15)
        m2.expr_ctx_out.weight.add_(torch.randn_like(m2.expr_ctx_out.weight) * 0.2)
    m2.eval()

    x_long = torch.randint(0, 256, (1, 36), dtype=torch.long)
    d = cfg.d_model
    zero_d = torch.zeros(d)
    zero_drv = torch.zeros(cfg.p_drives)
    with torch.no_grad():
        s1_logits = m2.forward_stage1_byte_lm(x_long)[0]
        u_patches = m2.text_organ.encode_patches(x_long[0], patch_size=cfg.patch_size)
        st = m2.init_state("parity-long")
        rt_logits: list[torch.Tensor] = []
        for t in range(36):
            if t > 0 and t % cfg.patch_size == 0:
                p_idx = (t // cfg.patch_size) - 1
                st = m2.op_event_jump(
                    st,
                    u_n=u_patches[p_idx],
                    goal_n=zero_d,
                    action_n=zero_d,
                    time_emb=zero_d,
                    source_emb=zero_d,
                    drives=zero_drv,
                )
            logits_t, expr_t = m2.decode_next_byte_logits(st, int(x_long[0, t].item()), zero_d)
            st.expr_state = expr_t
            rt_logits.append(logits_t)
        rt_stack = torch.stack(rt_logits, dim=0)
        assert float((s1_logits - rt_stack).abs().max().item()) < 1e-5

        # 4. Strict causality check across every prefix cutoff
        for cut in (1, 4, 7, 16, 25):
            x_pert = x_long.clone()
            x_pert[0, cut:] = (x_pert[0, cut:] + 77) % 256
            l_pert = m2.forward_stage1_byte_lm(x_pert)[0]
            assert torch.allclose(s1_logits[:cut], l_pert[:cut], atol=1e-6, rtol=1e-6)

    # 5. SubjectState round-trip & legacy state dict without event_u_history
    st_rt = V5SubjectState.from_dict(
        st.clone_detached().to_dict(), device=torch.device("cpu"), dtype=torch.float32
    )
    assert len(st_rt.event_u_history) == len(st.event_u_history)
    assert torch.allclose(st_rt.event_u_history[-1], st.event_u_history[-1])
    raw_old = st.to_dict()
    raw_old.pop("event_u_history", None)
    st_old = V5SubjectState.from_dict(raw_old, device=torch.device("cpu"), dtype=torch.float32)
    logits_old, _ = m2.decode_next_byte_logits(st_old, 65, zero_d)
    assert torch.isfinite(logits_old).all()


def test_cuda_graph_non_graph_grad_cleanup_and_prune_rollback_invalidation() -> None:
    """Verify non-graph cross-event grads clear to None without breaking graph buffer pointers."""
    torch.manual_seed(701)
    model = TaijiEventGraphV5(_tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    inp = torch.randint(0, 256, (2, 48), dtype=torch.long)

    # Simulate captured CUDA Graph step: Stage-1 forward + backward populates graph grads only
    opt.zero_grad(set_to_none=False)
    model.forward_stage1_byte_lm(inp).pow(2).mean().backward()
    cg_grad_params = {p for p in model.parameters() if p.grad is not None}
    grad_ptrs = {p: p.grad.data_ptr() for p in cg_grad_params if p.grad is not None}

    cross_params = (
        cast(torch.nn.Parameter, model.phi_enc[0].weight),
        cast(torch.nn.Parameter, model.K_heads[0].weight),
        cast(torch.nn.Parameter, cast(torch.nn.Sequential, model.world_heads[0])[0].weight),
        model.mem_readout_proj.weight,
    )
    for cp in cross_params:
        assert cp not in cg_grad_params

    # Simulate do_cross_event step: zero captured grads in-place (set_to_none=False), backward, step
    opt.zero_grad(set_to_none=False)
    l_s1 = model.forward_stage1_byte_lm(inp).pow(2).mean()
    l_cw = _compute_cross_event_window_loss(model, inp, torch.device("cpu"))["loss"]
    (l_s1 + 0.15 * l_cw).backward()
    opt.step()
    assert any(cp.grad is not None for cp in cross_params)

    cleared = _clear_non_graph_grads_(model, cg_grad_params)
    assert cleared > 0
    for p, ptr in grad_ptrs.items():
        assert p.grad is not None
        assert p.grad.data_ptr() == ptr
    for cp in cross_params:
        assert cp.grad is None

    # Next CUDA Graph replay zeroing only graph grads must leave cross_params strictly untouched
    snap = [cp.detach().clone() for cp in cross_params]
    for p in cg_grad_params:
        assert p.grad is not None
        p.grad.zero_()
    model.forward_stage1_byte_lm(inp).pow(2).mean().backward()
    opt.step()
    for prev, cp in zip(snap, cross_params, strict=True):
        assert torch.allclose(prev, cp.detach(), atol=0.0, rtol=0.0)

    # Prune rollback replaces model instance even when pruned_this_eval is False
    model_clone = TaijiEventGraphV5.from_capsule(model.export_capsule(), device="cpu")
    assert _needs_cuda_graph_invalidation(model, model, False) is False
    assert _needs_cuda_graph_invalidation(model, model, True) is True
    assert _needs_cuda_graph_invalidation(model, model_clone, False) is True
