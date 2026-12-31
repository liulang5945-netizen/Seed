"""Regression tests ensuring Taiji V8 torch.compile hooks stay free of Dynamo recompiles."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

from scripts.training import train_v8_stage1 as tv8
from taiji.v8.config import V7GraphConfig
from taiji.v8.elastic import V7SerialResidualBlock
from taiji.v8.expr_plane import GatedDeltaNetRecurrence
from taiji.v8.model import TaijiEventGraphV8


def _make_grown_heterogeneous_v8(seed: int = 2026) -> TaijiEventGraphV8:
    """Build a grown V8 model with heterogeneous FFN widths, unequal units, and annealing d_ref."""
    torch.manual_seed(seed)
    cfg = V7GraphConfig(
        n_groups=4,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=8,
        rec_rank=8,
        n_serial_stages=2,
        n_expr_layers=2,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        n_world_heads=2,
        taus=(0.1, 1.0, 10.0, 100.0),
        deltas=(0.0, 0.05),
        vocab_size=259,
        work_buffer_cap=32,
    )
    model = TaijiEventGraphV8(cfg)
    model.grow_bus_dim_neutral_(32, seed=1)
    model.grow_serial_stage_neutral_(seed=2)
    model.grow_expr_layer_neutral_(seed=3)
    model.grow_bus_dim_neutral_(32, seed=4)
    model.grow_serial_stage_neutral_(seed=5)
    model.grow_expr_layer_neutral_(seed=6)
    # Force unequal hidden dims across stages/layers and unequal group units.
    model.event_core.grow_unit_slots_(3, 3, birth_tag="dynamo_test")
    # Simulate non-trivial trained residual branches so compiled FFN grads are exercised.
    with torch.no_grad():
        for stg in model.serial_stages:
            stg.w_down.weight.normal_(0.0, 0.02)
        for blk in model.expr_plane.expr_layers:
            blk.rec.w_g.weight.normal_(0.0, 0.02)
            blk.ffn.w_down.weight.normal_(0.0, 0.02)
    model.d_ref = float(model.cfg.d_model) - 0.125
    model.gates.set_tracked_axes(["serial_stage"])
    model.set_homeostatic_gate_("serial_stage", len(model.serial_stages) - 1, 0.6776)
    assert len({stg.hidden_dim for stg in model.serial_stages}) >= 3
    assert len({blk.ffn.hidden_dim for blk in model.expr_plane.expr_layers}) >= 3
    return model


def _make_eager_dynamo_wrapper(model: TaijiEventGraphV8) -> tv8._Stage1CompiledLM:
    """Attach real TorchDynamo compilation using backend='eager' to verify guards/recompiles."""
    wrapper = tv8._Stage1CompiledLM(model, enabled=False, mode="default")
    wrapper.enabled = True
    wrapper._step_patch_compiled = torch.compile(
        model.event_core.step_patch_batched, backend="eager"
    )
    wrapper._chunk_scan_compiled = torch.compile(
        model.expr_plane.recurrence._chunk_scan_step, backend="eager"
    )
    wrapper._post_scan_compiled = torch.compile(
        model.expr_plane.recurrence._post_scan_output, backend="eager"
    )
    wrapper._swiglu_compiled = torch.compile(V7SerialResidualBlock._swiglu_body, backend="eager")
    return wrapper


def test_v8_compile_zero_recompile_on_heterogeneous_grown_model_bf16_anneal() -> None:
    model = _make_grown_heterogeneous_v8(seed=17)
    model.train()

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    wrapper = _make_eager_dynamo_wrapper(model)

    xb = torch.randint(0, 256, (2, 128), dtype=torch.long)
    for step in range(10):
        model.zero_grad(set_to_none=True)
        model.gates.clear_pending_leaves()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            logits = wrapper(xb[:, :-1], observe_energies=(step % 2 == 0))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        loss.backward()
        sens = model.collect_sensitivity_grads()
        assert sens, "expected tracked serial_stage sensitivity gradients"
        assert all(torch.isfinite(torch.tensor(v)) for v in sens.values())
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        model.step_d_ref_anneal_(ema_rate=0.01)

    graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
    frames = dict(torch._dynamo.utils.counters["frames"])
    assert not graph_breaks, f"unexpected graph breaks: {graph_breaks}"
    assert frames.get("total", 0) <= 6, f"unexpected Dynamo recompile count: {frames}"


@pytest.mark.parametrize("grad_ckpt", [False, True])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_v8_compile_exact_forward_and_grad_parity_with_and_without_grad_ckpt(
    grad_ckpt: bool, use_bf16: bool
) -> None:
    base = _make_grown_heterogeneous_v8(seed=29)
    base.train()
    base.set_grad_checkpointing(grad_ckpt, event_core_chunk=4)

    compiled = copy.deepcopy(base)
    compiled.train()
    compiled.set_grad_checkpointing(grad_ckpt, event_core_chunk=4)

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    wrapper = _make_eager_dynamo_wrapper(compiled)

    xb = torch.randint(0, 256, (2, 128), dtype=torch.long)
    logits_tol = 1e-3 if use_bf16 else 1e-5
    grad_tol = 2e-3 if use_bf16 else 1e-4

    # Step 1: exact parity at initial d_ref; step 2: exact parity after annealing d_ref.
    for _step in range(2):
        base.zero_grad(set_to_none=True)
        base.gates.clear_pending_leaves()
        compiled.zero_grad(set_to_none=True)
        compiled.gates.clear_pending_leaves()

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            lg_ref = base.forward_stage1_byte_lm(xb[:, :-1])
            loss_ref = F.cross_entropy(lg_ref.reshape(-1, lg_ref.shape[-1]), xb[:, 1:].reshape(-1))
        loss_ref.backward()
        sens_ref = base.collect_sensitivity_grads()

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            lg_cmp = wrapper(xb[:, :-1])
            loss_cmp = F.cross_entropy(lg_cmp.reshape(-1, lg_cmp.shape[-1]), xb[:, 1:].reshape(-1))
        loss_cmp.backward()
        sens_cmp = compiled.collect_sensitivity_grads()

        diff_lg = float((lg_ref.float() - lg_cmp.float()).abs().max().item())
        assert diff_lg <= logits_tol, f"logits max diff {diff_lg} > {logits_tol}"
        assert set(sens_ref.keys()) == set(sens_cmp.keys())
        for key in sens_ref:
            assert (
                abs(sens_ref[key] - sens_cmp[key]) <= grad_tol
            ), f"sensitivity grad mismatch on {key}: {sens_ref[key]} vs {sens_cmp[key]}"
        for (n_r, p_r), (n_c, p_c) in zip(
            base.named_parameters(), compiled.named_parameters(), strict=True
        ):
            assert n_r == n_c
            assert (p_r.grad is None) == (p_c.grad is None), f"grad presence mismatch on {n_r}"
            if p_r.grad is not None and p_c.grad is not None:
                diff_g = float((p_r.grad.float() - p_c.grad.float()).abs().max().item())
                assert diff_g <= grad_tol, f"grad max diff on {n_r}: {diff_g} > {grad_tol}"

        base.step_d_ref_anneal_(ema_rate=0.01)
        compiled.step_d_ref_anneal_(ema_rate=0.01)


@pytest.mark.parametrize("s0_is_zero", [True, False])
def test_v8_compile_chunk_scan_state_dtype_invariant_under_mixed_dtype(
    monkeypatch: Any, s0_is_zero: bool
) -> None:
    torch.manual_seed(43)
    rec = GatedDeltaNetRecurrence(d_model=64, head_dim=32, chunk_size=16, dtype=torch.bfloat16)
    rec.train()

    seen_state_dtypes: list[torch.dtype] = []
    orig_step = rec._chunk_scan_step
    orig_exp = torch.exp

    def _recording_step(
        u_tilde_ci: torch.Tensor,
        w_ci: torch.Tensor,
        q_scaled_ci: torch.Tensor,
        k_scaled_ci: torch.Tensor,
        qk_tril_ci: torch.Tensor,
        exp_g_last_ci: torch.Tensor,
        s_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seen_state_dtypes.append(s_state.dtype)
        return orig_step(
            u_tilde_ci,
            w_ci,
            q_scaled_ci,
            k_scaled_ci,
            qk_tril_ci,
            exp_g_last_ci,
            s_state,
        )

    # Simulate CUDA autocast promotion where torch.exp on bfloat16 returns float32.
    def _fp32_exp(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.bfloat16:
            return orig_exp(t.float())
        return orig_exp(t)

    monkeypatch.setattr(torch, "exp", _fp32_exp)

    # 1. Verify eager state dtype remains strictly float32 across all chunks.
    rec._compiled_chunk_scan_fn = _recording_step
    x = torch.randn(2, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    s0 = rec.init_batch_state(2, 64, device=torch.device("cpu"), dtype=torch.bfloat16)
    out = rec.forward_seq(x, s0, s0_is_zero=s0_is_zero)
    out.float().mean().backward()

    assert len(seen_state_dtypes) >= 3
    assert set(seen_state_dtypes) == {torch.float32}, f"state dtype drifted: {seen_state_dtypes}"

    # 2. Verify compiled _chunk_scan_step has zero graph breaks and no dtype recompile.
    # s0_is_zero=False legitimately specializes once on ci=0 (requires_grad=False) vs ci>=1 (True).
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    rec._compiled_chunk_scan_fn = torch.compile(rec._chunk_scan_step, backend="eager")
    x2 = torch.randn(2, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    out2 = rec.forward_seq(x2, s0, s0_is_zero=s0_is_zero)
    out2.float().mean().backward()

    frames = dict(torch._dynamo.utils.counters["frames"])
    max_frames = 1 if s0_is_zero else 2
    assert (
        frames.get("total", 0) <= max_frames
    ), f"expected <= {max_frames} frames for _chunk_scan_step, got {frames}"
    assert not torch._dynamo.utils.counters["graph_break"]
