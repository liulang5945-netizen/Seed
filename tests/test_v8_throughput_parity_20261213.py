"""Lossless throughput optimization parity and safety tests for Taiji V8 (2026-12-13).

Verifies mathematical equivalence (forward + backward gradients) and contract invariance
across all V8 CPU/GPU optimizations:
1. Fast `rsqrt` normalizers vs `pow(2)+sqrt+div`.
2. `V7EventGraphCore.forward_sequence` fused static GEMMs, 3D bmm cross-group attention,
   and `_safe_lerp` vs `step_single_event` & reference equations (incl. Matryoshka & masks).
3. `GatedDeltaNetRecurrence.forward_seq` chunked 3D `bmm` layout & zero-state fast path vs
   token-by-token `step_single_matrix` (both `s0_is_zero=True` and non-zero `s0`).
4. Full `TaijiEventGraphV8` Stage-1 forward+backward under BF16 autocast (no-leaf & gated modes).
5. Selective `V7HomeostaticGateBank` sensitivity leaf tracking vs full leaf tracking.
6. Single-pass `PrefixEnergyTracker.observe`.
7. `V7GrowthController.observe_step(..., defer_sync=True)` vs immediate sync (incl. NaN/Inf).
8. Single-sync `project_elastic_gradients_` (`per_tensor=True` / `False`, AdamW preconditioner).
9. `_HostBatchBuffer` determinism vs `_NonRepeatingWindowSampler.sample_batch` & `_build_adamw_v8`.
10. Checkpoint capsule & `state_dict()` schema invariance (zero cached-buffer pollution).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.training import train_v8_stage1
from scripts.training.distill_v4_to_v5_stage1 import _NonRepeatingWindowSampler
from taiji.v8 import (
    TaijiEventGraphV8,
    V7GraphConfig,
    V7GrowthController,
)
from taiji.v8.elastic import (
    PrefixEnergyTracker,
    bound_vec_2d,
    bound_vec_v7,
    project_elastic_gradients_,
    scale_floor_norm_v7,
)
from taiji.v8.event_core import V7EventGraphCore
from taiji.v8.expr_plane import GatedDeltaNetRecurrence
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig


@pytest.fixture(autouse=True)
def _limit_threads() -> None:
    torch.set_num_threads(4)


def _tiny_cfg() -> V7GraphConfig:
    return V7GraphConfig(
        n_groups=4,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=16,
        rec_rank=8,
        n_serial_stages=2,
        n_expr_layers=2,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        work_buffer_cap=16,
        n_world_heads=2,
    )


def _ref_scale_floor_norm(
    x: torch.Tensor, *, d_ref: float, energy_ratio: float = 1.0, floor: float = 1e-3
) -> torch.Tensor:
    eff_d = max(1.0, float(d_ref) * max(1e-3, min(1.0, float(energy_ratio))))
    rms = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) / eff_d + floor * floor)
    return x / rms


def _ref_event_core_step(
    core: V7EventGraphCore,
    H: torch.Tensor,
    Z: torch.Tensor,
    A: torch.Tensor,
    q_static_p: torch.Tensor,
    x_static_p: torch.Tensor,
    *,
    u_m: int,
    r_m: int,
    d_a: int,
    d_ref: float,
    energy_ratio: float,
    u_mask: torch.Tensor | None,
    bus_gate_vec: torch.Tensor | None,
    dead_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    G = core.n_groups
    bsz = int(H.shape[1])
    hd = core.head_dim
    nh = d_a // hd
    attn_scale = 1.0 / math.sqrt(float(hd))

    H_in = H if dead_mask is None else H * dead_mask
    H_n = _ref_scale_floor_norm(H_in, d_ref=d_ref, energy_ratio=energy_ratio)
    K_st = torch.bmm(H_n, core.W_k[:, :d_a, :d_a])
    V_st = torch.bmm(H_n, core.W_v[:, :d_a, :d_a])
    q_h = torch.bmm(H_n, core.W_qh[:, :d_a, :d_a])
    ph = torch.bmm(H_n, core.W_ph[:, :d_a, :d_a])
    q_all = q_h + q_static_p
    if bus_gate_vec is not None:
        K_st = K_st * bus_gate_vec
        V_st = V_st * bus_gate_vec
        q_all = q_all * bus_gate_vec

    k_mh = K_st.transpose(0, 1).reshape(bsz, G, nh, hd).permute(0, 2, 1, 3)
    v_mh = V_st.transpose(0, 1).reshape(bsz, G, nh, hd).permute(0, 2, 1, 3)
    q_mh = q_all.transpose(0, 1).reshape(bsz, G, nh, hd).permute(0, 2, 1, 3)
    attn = F.softmax(torch.matmul(q_mh, k_mh.transpose(-1, -2)) * attn_scale, dim=-1)
    m_all = torch.matmul(attn, v_mh).permute(0, 2, 1, 3).reshape(bsz, G, d_a).transpose(0, 1)

    xb = ph + torch.bmm(m_all, core.W_pm[:, :d_a, :d_a]) + x_static_p
    if bus_gate_vec is not None:
        xb = xb * bus_gate_vec

    r_proj = torch.bmm(xb, core.R[:, :d_a, :u_m])
    c_proj = torch.bmm(xb, core.C_proj[:, :d_a, :u_m])
    l_proj = torch.bmm(xb, core.W_l[:, :d_a, :d_a])
    w_proj = torch.bmm(xb, core.W_w[:, :d_a, :d_a])

    z_lat = torch.bmm(Z, core.W_out[:, :u_m, :r_m])
    b_s = (2.0 * torch.sigmoid(core.b_raw[:, :u_m])).unsqueeze(1)
    eta_s = torch.sigmoid(core.eta_raw[:, :u_m]).unsqueeze(1)
    v_all = r_proj + torch.bmm(z_lat, core.W_in[:, :r_m, :u_m]) - b_s * A
    c_g = torch.sigmoid(c_proj + core.c_bias[:, :u_m].unsqueeze(1))
    Z_next = c_g * Z + (1.0 - c_g) * torch.tanh(v_all)
    if u_mask is not None:
        Z_next = Z_next * u_mask
    A_next = (1.0 - eta_s) * A + eta_s * Z_next
    if u_mask is not None:
        A_next = A_next * u_mask

    ell = torch.sigmoid(l_proj + core.L_bias[:, :d_a].unsqueeze(1))
    cand_pre = w_proj + core.W_bias[:, :d_a].unsqueeze(1) + torch.bmm(Z_next, core.P[:, :u_m, :d_a])
    if bus_gate_vec is not None:
        cand_pre = cand_pre * bus_gate_vec
    H_next = (1.0 - ell) * H_in + ell * torch.tanh(cand_pre)
    if dead_mask is not None:
        H_next = H_next * dead_mask
    return H_next, Z_next, A_next


def test_rsqrt_norms_exact_parity() -> None:
    torch.manual_seed(11)
    x0 = torch.randn(4, 17, 64)
    re0 = torch.randn(4, 17, 32)
    im0 = torch.randn(4, 17, 32)

    # 1. scale_floor_norm_v7
    xa = x0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True)
    ya = scale_floor_norm_v7(xa, d_ref=96.0, energy_ratio=0.73, floor=1e-3)
    yb = _ref_scale_floor_norm(xb, d_ref=96.0, energy_ratio=0.73, floor=1e-3)
    ya.sum().backward()
    yb.sum().backward()
    assert torch.allclose(ya, yb, atol=1e-6, rtol=1e-6)
    assert xb.grad is not None and xa.grad is not None
    assert torch.allclose(xa.grad, xb.grad, atol=1e-6, rtol=1e-6)

    # 2. bound_vec_v7
    xa = x0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True)
    ya = bound_vec_v7(xa, energy_ratio=0.6)
    yb = xb / torch.sqrt(1.0 + (1.0 / 0.6) * xb.pow(2).sum(dim=-1, keepdim=True))
    ya.sum().backward()
    yb.sum().backward()
    assert torch.allclose(ya, yb, atol=1e-6, rtol=1e-6)
    assert xb.grad is not None and xa.grad is not None
    assert torch.allclose(xa.grad, xb.grad, atol=1e-6, rtol=1e-6)

    # 3. bound_vec_2d
    ra = re0.clone().requires_grad_(True)
    ia = im0.clone().requires_grad_(True)
    rb = re0.clone().requires_grad_(True)
    ib = im0.clone().requires_grad_(True)
    ora, oia = bound_vec_2d(ra, ia)
    den = torch.sqrt(1.0 + rb.pow(2) + ib.pow(2))
    orb, oib = rb / den, ib / den
    (ora + 2.0 * oia).sum().backward()
    (orb + 2.0 * oib).sum().backward()
    assert torch.allclose(ora, orb, atol=1e-6, rtol=1e-6)
    assert torch.allclose(oia, oib, atol=1e-6, rtol=1e-6)
    assert ra.grad is not None and rb.grad is not None
    assert ia.grad is not None and ib.grad is not None
    assert torch.allclose(ra.grad, rb.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ia.grad, ib.grad, atol=1e-6, rtol=1e-6)

    # 4. _l2_sphere & _rms_stabilize
    xa = x0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True)
    sa = GatedDeltaNetRecurrence._rms_stabilize(GatedDeltaNetRecurrence._l2_sphere(xa, eps=1e-4))
    sb_l2 = xb / torch.sqrt(xb.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
    sb = sb_l2 / torch.sqrt(1.0 + sb_l2.pow(2).mean(dim=-1, keepdim=True))
    sa.sum().backward()
    sb.sum().backward()
    assert torch.allclose(sa, sb, atol=1e-6, rtol=1e-6)
    assert xb.grad is not None and xa.grad is not None
    assert torch.allclose(xa.grad, xb.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("use_masks", [False, True])
def test_event_core_forward_sequence_and_single_event_parity(use_masks: bool) -> None:
    torch.manual_seed(23)
    core = V7EventGraphCore(
        n_groups=4,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=16,
        rec_rank=8,
        p_drives=5,
        taus=(0.1, 1.0, 10.0, 100.0),
    )
    bsz, n_patches = 3, 7
    d_a = 32 if use_masks else 64
    u0 = torch.randn(bsz, n_patches, d_a)
    g0 = torch.randn(bsz, n_patches, d_a)
    bus_gate = torch.linspace(0.3, 1.0, d_a) if use_masks else None
    if bus_gate is not None:
        bus_gate[:8] = 0.0
        dead_mask = (bus_gate > 0.0).to(torch.float32)
    else:
        dead_mask = None

    # Optimized forward_sequence + backward
    core.zero_grad(set_to_none=True)
    u_opt = u0.clone().requires_grad_(True)
    g_opt = g0.clone().requires_grad_(True)
    h_opt, _, (fh_opt, fz_opt, fa_opt) = core.forward_sequence(
        u_opt,
        d_active=d_a,
        d_ref=64.0,
        energy_ratio=0.8 if use_masks else 1.0,
        goal_seq=g_opt,
        bus_gate_vec=bus_gate,
        dead_mask=dead_mask,
    )
    h_opt.sum().backward()
    grads_opt = {
        k: p.grad.detach().clone() for k, p in core.named_parameters() if p.grad is not None
    }
    assert u_opt.grad is not None and g_opt.grad is not None
    ug_opt = u_opt.grad.detach().clone()
    gg_opt = g_opt.grad.detach().clone()

    # Reference equation loop + backward
    core.zero_grad(set_to_none=True)
    u_ref = u0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True)
    G = core.n_groups
    H = torch.zeros(G, bsz, d_a)
    Z = torch.zeros(G, bsz, 16)
    A = torch.zeros(G, bsz, 16)
    u_gb = u_ref.reshape(bsz * n_patches, d_a).unsqueeze(0).expand(G, -1, -1)
    g_gb = g_ref.reshape(bsz * n_patches, d_a).unsqueeze(0).expand(G, -1, -1)
    q_s = (
        (torch.bmm(u_gb, core.W_qu[:, :d_a, :d_a]) + torch.bmm(g_gb, core.W_qg[:, :d_a, :d_a]))
        .reshape(G, bsz, n_patches, d_a)
        .permute(2, 0, 1, 3)
    )
    x_s = (
        (torch.bmm(u_gb, core.W_pu[:, :d_a, :d_a]) + torch.bmm(g_gb, core.W_pg[:, :d_a, :d_a]))
        .reshape(G, bsz, n_patches, d_a)
        .permute(2, 0, 1, 3)
    )
    steps = []
    for p_idx in range(n_patches):
        H, Z, A = _ref_event_core_step(
            core,
            H,
            Z,
            A,
            q_s[p_idx],
            x_s[p_idx],
            u_m=16,
            r_m=8,
            d_a=d_a,
            d_ref=64.0,
            energy_ratio=0.8 if use_masks else 1.0,
            u_mask=None,
            bus_gate_vec=bus_gate,
            dead_mask=dead_mask,
        )
        steps.append(H)
    h_ref = torch.stack(steps, dim=0).permute(2, 0, 1, 3).contiguous()
    h_ref.sum().backward()
    assert u_ref.grad is not None and g_ref.grad is not None

    assert torch.allclose(h_opt, h_ref, atol=2e-5, rtol=1e-4)
    assert torch.allclose(ug_opt, u_ref.grad, atol=5e-5, rtol=1e-4)
    assert torch.allclose(gg_opt, g_ref.grad, atol=5e-5, rtol=1e-4)
    for k, gv in grads_opt.items():
        ref_g = dict(core.named_parameters())[k].grad
        assert ref_g is not None
        assert torch.allclose(gv, ref_g, atol=1e-4, rtol=1e-4), f"grad mismatch on {k}"

    # Single-event parity (bsz=1, zero aux inputs)
    with torch.no_grad():
        u1 = u0[:1]
        h_seq1, _, (fh_s, fz_s, fa_s) = core.forward_sequence(u1, d_active=d_a, d_ref=64.0)
        h_l = [torch.zeros(d_a) for _ in range(G)]
        z_l = [torch.zeros(16) for _ in range(G)]
        a_l = [torch.zeros(16) for _ in range(G)]
        z_cog = torch.zeros(core.d_cog)
        z_drv = torch.zeros(core.p_drives)
        z_bus = torch.zeros(d_a)
        for t in range(n_patches):
            h_l, z_l, a_l, _, _ = core.step_single_event(
                h_list=h_l,
                z_list=z_l,
                a_list=a_l,
                u_in=u1[0, t],
                goal_in=z_bus,
                action_in=z_bus,
                time_in=z_bus,
                source_in=z_bus,
                drives=z_drv,
                r_e_cog=z_cog,
                res_delta=None,
                u_cog_fn=lambda v: v[..., : core.d_cog],
                d_active=d_a,
                d_ref=64.0,
            )
            step_stack = torch.stack(h_l, dim=0)[:, :d_a]
            assert torch.allclose(h_seq1[0, t], step_stack, atol=2e-5, rtol=1e-5)
        for gi in range(G):
            assert torch.allclose(fh_s[gi][0, :d_a], h_l[gi][:d_a], atol=2e-5)
            assert torch.allclose(fz_s[gi][0], z_l[gi], atol=2e-5)
            assert torch.allclose(fa_s[gi][0], a_l[gi], atol=2e-5)


@pytest.mark.parametrize(
    "seq_len,s0_zero,d_active",
    [
        (37, True, 64),
        (11, False, 64),
        (37, False, 32),
    ],
)
def test_gated_deltanet_chunkwise_vs_step_single_parity(
    seq_len: int, s0_zero: bool, d_active: int
) -> None:
    torch.manual_seed(37)
    rec = GatedDeltaNetRecurrence(d_model=64, head_dim=32, chunk_size=16)
    bsz = 2
    x = torch.randn(bsz, seq_len, d_active, requires_grad=True)
    nh_a = d_active // 32
    s0 = (
        rec.init_batch_state(bsz, d_active, device=x.device, dtype=x.dtype)
        if s0_zero
        else torch.randn(bsz, nh_a, 32, 32) * 0.1
    )
    dead_mask = torch.ones(d_active) if d_active == 32 else None

    y_chunk = rec.forward_seq(x, s0, d_active=d_active, dead_mask=dead_mask, s0_is_zero=s0_zero)
    y_chunk.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    with torch.no_grad():
        for bi in range(bsz):
            st = s0[bi].clone()
            outs = []
            for t in range(seq_len):
                yt, st = rec.step_single_matrix(
                    x[bi, t], st, d_active=d_active, dead_mask=dead_mask
                )
                outs.append(yt)
            y_step = torch.stack(outs, dim=0)
            assert torch.allclose(y_chunk[bi].detach(), y_step, atol=1e-5, rtol=1e-4)


def test_stage1_model_bf16_autocast_safety() -> None:
    torch.manual_seed(41)
    model = TaijiEventGraphV8(_tiny_cfg())
    xb = torch.randint(0, 256, (2, 17), dtype=torch.long)

    # Case 1: steady-state trainer tracking off
    model.gates.set_tracked_axes(frozenset())
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model.forward_stage1_byte_lm(xb[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Case 2: active bus_dim + expr_layer sensitivity gates under BF16 autocast
    model.zero_grad(set_to_none=True)
    model.gates.set_gate("bus_dim", 1, 0.5)
    model.gates.set_gate("expr_layer", 0, 0.75)
    model.gates.set_tracked_axes(frozenset(["bus_dim", "expr_layer"]))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits2 = model.forward_stage1_byte_lm(xb[:, :-1])
        loss2 = F.cross_entropy(logits2.reshape(-1, logits2.shape[-1]), xb[:, 1:].reshape(-1))
    loss2.backward()
    sens = model.gates.collect_sensitivity_grads()
    assert any(ax == "bus_dim" for ax, _ in sens)
    assert ("expr_layer", 0) in sens
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_selective_homeostasis_leaf_tracking_parity() -> None:
    torch.manual_seed(53)
    model = TaijiEventGraphV8(_tiny_cfg())
    xb = torch.randint(0, 256, (2, 21), dtype=torch.long)

    # 1. Default full tracking (tracked_axes = None)
    model.gates.set_tracked_axes(None)
    model.zero_grad(set_to_none=True)
    logits_full = model.forward_stage1_byte_lm(xb[:, :-1])
    F.cross_entropy(
        logits_full.reshape(-1, logits_full.shape[-1]), xb[:, 1:].reshape(-1)
    ).backward()
    grads_full = {
        k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None
    }
    sens_full = model.gates.collect_sensitivity_grads()
    assert sens_full, "default None should emit sensitivity leaves"

    # 2. Steady-state empty tracked_axes = frozenset()
    model.gates.set_tracked_axes(frozenset())
    model.zero_grad(set_to_none=True)
    logits_fast = model.forward_stage1_byte_lm(xb[:, :-1])
    assert len(model.gates._pending_leaves) == 0
    F.cross_entropy(
        logits_fast.reshape(-1, logits_fast.shape[-1]), xb[:, 1:].reshape(-1)
    ).backward()
    grads_fast = {
        k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None
    }
    assert (logits_full.detach() - logits_fast.detach()).abs().max().item() < 2e-5
    for k, gf in grads_full.items():
        assert (gf - grads_fast[k]).abs().max().item() < 1e-5, f"param grad mismatch on {k}"

    # 3. Selective axis sync when calibration registers expr_layer growth
    ev = model.grow_expr_layer_neutral_(seed=7)
    hctrl = V7HomeostasisController(V7SelfCalibrationConfig(settle_steps=1))
    hctrl.register_growth(model, "expr_layer", {"events": [ev]}, step=10, pre_growth_val=3.0)
    axes = hctrl.sync_tracked_axes(model)
    assert axes == frozenset(["expr_layer"])

    model.zero_grad(set_to_none=True)
    _ = model.forward_stage1_byte_lm(xb[:, :-1]).sum().backward()
    sens_sel = model.gates.collect_sensitivity_grads()
    assert any(ax == "expr_layer" for ax, _ in sens_sel)
    assert all(ax == "expr_layer" for ax, _ in sens_sel)

    # Untracked bus_dim with gate < 1.0 returns non-leaf tensor without creating pending leaves
    model.set_homeostatic_gate_("bus_dim", 0, 0.5)
    bus_vec, _ = model._eff_bus_masks(torch.device("cpu"), torch.float32, d_a=64, emit_leaves=True)
    assert bus_vec is not None
    assert not bus_vec.requires_grad
    assert all(ax != "bus_dim" for ax, _ in model.gates._pending_leaves)


def test_prefix_energy_tracker_single_pass_parity() -> None:
    torch.manual_seed(61)
    x = torch.randn(4, 16, 64)
    widths = [16, 32, 48, 64]

    fast = PrefixEnergyTracker()
    out_fast = fast.observe(x, widths, ema_beta=0.9)

    ref_ratios: dict[int, float] = {}
    total_sq = float(x.float().pow(2).sum(dim=-1).mean().item())
    for da in widths:
        if da >= 64:
            ref_ratios[da] = 1.0
        else:
            pref_sq = float(x[..., :da].float().pow(2).sum(dim=-1).mean().item())
            ref_ratios[da] = max(1e-3, min(1.0, pref_sq / total_sq))
    for da in widths:
        assert out_fast[da] == pytest.approx(ref_ratios[da], abs=1e-6, rel=1e-6)


def test_growth_controller_observe_step_deferred_sync_parity() -> None:
    torch.manual_seed(71)
    m_imm = TaijiEventGraphV8(_tiny_cfg())
    m_def = TaijiEventGraphV8(_tiny_cfg())
    m_def.load_state_dict(m_imm.state_dict())

    gc_imm = V7GrowthController(m_imm.event_core.n_groups)
    gc_def = V7GrowthController(m_def.event_core.n_groups)

    losses = [2.4, 2.2, float("nan"), 2.0, float("inf"), 1.95, 1.90, 1.88]
    for step_i, ce_v in enumerate(losses):
        xb = torch.randint(0, 256, (2, 17), dtype=torch.long)
        for mod in (m_imm, m_def):
            mod.zero_grad(set_to_none=True)
            mod.gates.set_tracked_axes(frozenset())
            F.cross_entropy(
                mod.forward_stage1_byte_lm(xb[:, :-1]).reshape(-1, 259), xb[:, 1:].reshape(-1)
            ).backward()
        gc_imm.observe_step(m_imm, ce_v, defer_sync=False)
        gc_def.observe_step(m_def, torch.tensor(ce_v), defer_sync=True)
        if step_i == 4:
            # Verify mid-stream sync produces identical state and next deferred step continues cleanly
            gc_def.sync_device_stats()

    gc_def.sync_device_stats()
    assert gc_def._interval_train_count == gc_imm._interval_train_count
    assert gc_def._interval_train_sum == pytest.approx(gc_imm._interval_train_sum, abs=1e-6)
    for gi in range(m_imm.event_core.n_groups):
        sa = gc_imm.group_stats[gi]
        sb = gc_def.group_stats[gi]
        assert sb.observations == sa.observations
        assert sb.ema_grad_mean == pytest.approx(sa.ema_grad_mean, abs=1e-6, rel=1e-5)
        assert sb.ema_grad_max == pytest.approx(sa.ema_grad_max, abs=1e-6, rel=1e-5)
        assert sb.ema_saturation == pytest.approx(sa.ema_saturation, abs=1e-6, rel=1e-5)
        assert sb.ema_unit_util == pytest.approx(sa.ema_unit_util, abs=1e-6, rel=1e-5)
        assert sa.ema_unit_fisher is not None and sb.ema_unit_fisher is not None
        assert torch.allclose(sb.ema_unit_fisher, sa.ema_unit_fisher, atol=1e-6, rtol=1e-5)
        assert sa.ema_rank_fisher is not None and sb.ema_rank_fisher is not None
        assert torch.allclose(sb.ema_rank_fisher, sa.ema_rank_fisher, atol=1e-6, rtol=1e-5)
    assert gc_def.state_dict() == gc_imm.state_dict()


def _ref_project_elastic(
    params: list[torch.nn.Parameter],
    full_grads: list[torch.Tensor | None],
    el_grads: list[torch.Tensor | None],
    *,
    lambda_el: float,
    preconds: list[torch.Tensor | None],
    per_tensor: bool,
    eps: float = 1e-12,
) -> tuple[dict[str, Any], list[torch.Tensor | None]]:
    def dot(a: torch.Tensor, b: torch.Tensor, dp: torch.Tensor | None) -> float:
        p = a.float() * b.float() if dp is None else dp * a.float() * b.float()
        return float(p.sum().item())

    dot_b = full_sq = el_sq = 0.0
    for fg, eg, dp in zip(full_grads, el_grads, preconds, strict=True):
        if fg is not None:
            full_sq += dot(fg, fg, dp)
        if eg is not None:
            el_sq += dot(eg, eg, dp)
        if fg is not None and eg is not None:
            dot_b += dot(fg, eg, dp)
    cos_b = dot_b / max(math.sqrt(max(full_sq, eps) * max(el_sq, eps)), eps) if el_sq > 0.0 else 0.0
    g_proj = (not per_tensor) and dot_b < 0.0 and full_sq > eps
    g_coeff = dot_b / (full_sq + eps) if g_proj else 0.0
    dot_a = 0.0
    n_proj = 0
    out_grads: list[torch.Tensor | None] = []
    for fg, eg, dp in zip(full_grads, el_grads, preconds, strict=True):
        if fg is None and eg is None:
            out_grads.append(None)
        elif fg is not None and eg is not None:
            if per_tensor:
                td = dot(fg, eg, dp)
                tfs = dot(fg, fg, dp)
                if td < 0.0 and tfs > eps:
                    c = td / (tfs + eps)
                    adj = eg - c * fg
                    n_proj += 1
                else:
                    adj = eg
            else:
                adj = eg - g_coeff * fg if g_proj else eg
                if g_proj:
                    n_proj += 1
            dot_a += dot(fg, adj, dp)
            out_grads.append(fg + lambda_el * adj)
        elif fg is not None:
            out_grads.append(fg.clone())
        else:
            assert eg is not None
            out_grads.append(lambda_el * eg)
    return {
        "dot_before": dot_b,
        "dot_after": dot_a,
        "projected": n_proj > 0,
        "n_projected_tensors": n_proj,
        "cos_before": cos_b,
    }, out_grads


@pytest.mark.parametrize("per_tensor", [True, False])
def test_project_elastic_gradients_single_sync_parity(per_tensor: bool) -> None:
    torch.manual_seed(83)
    p1 = torch.nn.Parameter(torch.randn(16, 16))
    p2 = torch.nn.Parameter(torch.randn(16, 16))
    p3 = torch.nn.Parameter(torch.randn(16))
    p4 = torch.nn.Parameter(torch.randn(8))
    params = [p1, p2, p3, p4]

    opt = torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    for p in params:
        p.grad = torch.randn_like(p) * 0.1
    opt.step()
    opt.zero_grad(set_to_none=True)

    fg1 = torch.randn_like(p1)
    eg1 = -0.8 * fg1 + 0.1 * torch.randn_like(p1)
    fg2 = torch.randn_like(p2)
    eg2 = 0.5 * fg2 + 0.1 * torch.randn_like(p2)
    full_grads: list[torch.Tensor | None] = [fg1, fg2, torch.randn_like(p3), None]
    el_grads: list[torch.Tensor | None] = [eg1, eg2, None, torch.randn_like(p4)]

    preconds = []
    for p in params:
        st = opt.state[p]
        step_n = int(st["step"].item())
        bc2 = 1.0 - (0.999**step_n)
        v_hat = st["exp_avg_sq"].float() / bc2
        preconds.append(1.0 / (torch.sqrt(v_hat) + 1e-8))

    ref_info, ref_grads = _ref_project_elastic(
        params, full_grads, el_grads, lambda_el=0.25, preconds=preconds, per_tensor=per_tensor
    )
    info = project_elastic_gradients_(
        params,
        full_grads,
        el_grads,
        lambda_el=0.25,
        optimizer=opt,
        per_tensor=per_tensor,
    )

    assert info["projected"] == ref_info["projected"]
    assert info["n_projected_tensors"] == ref_info["n_projected_tensors"]
    assert info["dot_before"] == pytest.approx(ref_info["dot_before"], abs=1e-5, rel=1e-5)
    assert info["dot_after"] == pytest.approx(
        ref_info["dot_after"], abs=max(1e-4, 1e-5 * abs(ref_info["dot_before"])), rel=1e-4
    )
    assert info["cos_before"] == pytest.approx(ref_info["cos_before"], abs=1e-6, rel=1e-6)
    if per_tensor:
        assert info["dot_after"] >= -1e-6
    else:
        assert info["dot_after"] > info["dot_before"]

    for p, rg in zip(params, ref_grads, strict=True):
        if rg is None:
            assert p.grad is None
        else:
            assert p.grad is not None and torch.allclose(p.grad, rg, atol=1e-6, rtol=1e-6)

    if not per_tensor:
        # When every parameter with fg also has eg, global projection guarantees dot_after >= 0.
        all_eg: list[torch.Tensor | None] = [
            eg1,
            eg2,
            -0.4 * full_grads[2] if full_grads[2] is not None else None,
            torch.randn_like(p4),
        ]
        info_all = project_elastic_gradients_(
            params, full_grads, all_eg, lambda_el=0.25, optimizer=opt, per_tensor=False
        )
        assert info_all["dot_after"] >= -1e-4


def test_host_batch_buffer_and_build_adamw_determinism() -> None:
    data = np.arange(4096, dtype=np.uint16)
    s_ref = _NonRepeatingWindowSampler(len(data), seq_len=33, seed=20261213)
    s_opt = _NonRepeatingWindowSampler(len(data), seq_len=33, seed=20261213)
    dev = torch.device("cpu")
    buf = train_v8_stage1._HostBatchBuffer(batch_size=6, seq_len=33, device=dev)

    for _ in range(5):
        b_ref = s_ref.sample_batch(data, 6, dev)  # type: ignore[arg-type]
        b_opt = buf.sample_into(s_opt, data, 6, dev)
        assert torch.equal(b_ref, b_opt)
        assert b_opt.dtype == torch.long
    assert s_ref.state_dict() == s_opt.state_dict()

    model = TaijiEventGraphV8(_tiny_cfg())
    opt = train_v8_stage1._build_adamw_v8(
        model.parameters(), lr=3e-4, weight_decay=0.01, device=dev
    )
    assert isinstance(opt, torch.optim.AdamW)
    old_named = list(model.named_parameters())
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 1e-3
    opt.step()
    rebuilt = train_v8_stage1._rebuild_adamw_preserving_state_v7(
        opt, old_named, model, lr=3e-4, weight_decay=0.01
    )
    assert isinstance(rebuilt, torch.optim.AdamW)
    assert len(rebuilt.state) > 0


def test_state_dict_and_capsule_schema_unchanged() -> None:
    torch.manual_seed(97)
    m1 = TaijiEventGraphV8(_tiny_cfg())
    sd_before = set(m1.state_dict().keys())

    xb = torch.randint(0, 256, (2, 17), dtype=torch.long)
    m1.gates.set_tracked_axes(frozenset())
    _ = m1.forward_stage1_byte_lm(xb[:, :-1])
    sd_after = set(m1.state_dict().keys())
    assert sd_after == sd_before

    cap = m1.export_capsule()
    m2 = TaijiEventGraphV8.from_capsule(cap)
    assert set(m2.state_dict().keys()) == sd_before
    with torch.no_grad():
        o1 = m1.forward_stage1_byte_lm(xb[:, :-1])
        o2 = m2.forward_stage1_byte_lm(xb[:, :-1])
    assert torch.allclose(o1, o2, atol=1e-6, rtol=1e-6)


def test_inference_mode_then_autograd_cache_safety() -> None:
    """Populating mask caches inside inference_mode must not break subsequent autograd backward."""
    from taiji.v8 import expr_plane
    from taiji.v8 import model as v8_model

    v8_model._WB_MASK_CACHE.clear()
    expr_plane._EC_MASK_CACHE.clear()
    expr_plane._DELTANET_MASK_CACHE.clear()

    model = TaijiEventGraphV8(_tiny_cfg())
    model.gates.set_tracked_axes(frozenset())
    xb = torch.randint(0, 256, (2, 29), dtype=torch.long)

    with torch.inference_mode():
        _ = model.forward_stage1_byte_lm(xb[:, :-1])

    model.zero_grad(set_to_none=True)
    logits = model.forward_stage1_byte_lm(xb[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters())
