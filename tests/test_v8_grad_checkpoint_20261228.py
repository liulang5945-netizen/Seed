"""Tests for runtime-toggleable segmented gradient checkpointing on TaijiEventGraphV8."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from taiji.v8 import TaijiEventGraphV8, V7GraphConfig


def _make_small_v8(
    *,
    d_model: int = 64,
    u_per_group: int = 16,
    rec_rank: int = 8,
    n_serial_stages: int = 2,
    n_expr_layers: int = 2,
    work_buffer_cap: int = 16,
    seed: int = 20261228,
) -> TaijiEventGraphV8:
    torch.manual_seed(seed)
    cfg = V7GraphConfig(
        n_groups=4,
        d_model=d_model,
        head_dim=32,
        d_cog=32,
        u_per_group=u_per_group,
        rec_rank=rec_rank,
        n_serial_stages=n_serial_stages,
        n_expr_layers=n_expr_layers,
        work_buffer_cap=work_buffer_cap,
        patch_size=4,
    )
    model = TaijiEventGraphV8(cfg, dtype=torch.float32)
    # Give neutral blocks small non-zero weights so every gate sensitivity grad is non-trivial.
    gen = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        for stg in model.serial_stages:
            for p in stg.parameters():
                if float(p.abs().max().item()) == 0.0:
                    p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.03)
        for blk in model.expr_plane.expr_layers:
            for p in blk.parameters():
                if float(p.abs().max().item()) == 0.0:
                    p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.03)
        model.wb_rel_bias.add_(
            torch.randn(model.wb_rel_bias.shape, generator=gen, dtype=model.wb_rel_bias.dtype)
            * 0.05
        )
        model.expr_plane.ctx_rel_bias.add_(
            torch.randn(
                model.expr_plane.ctx_rel_bias.shape,
                generator=gen,
                dtype=model.expr_plane.ctx_rel_bias.dtype,
            )
            * 0.05
        )
    return model


def _measure_forward_saved_activation_bytes(
    model: TaijiEventGraphV8, inp: torch.Tensor, tgt: torch.Tensor
) -> tuple[int, torch.Tensor]:
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen: dict[int, int] = {}

    def _pack(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point():
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr not in param_ptrs and ptr not in seen:
                seen[ptr] = int(storage.nbytes())
        return tensor

    def _unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    model.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        logits = model.forward_stage1_byte_lm(inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
    loss.backward()
    model.gates.clear_pending_leaves()
    model.zero_grad(set_to_none=True)
    return sum(seen.values()), loss.detach()


@pytest.mark.parametrize("d_active", [None, 32])
def test_grad_checkpoint_forward_and_grad_parity(d_active: int | None) -> None:
    model_off = _make_small_v8(d_model=64, n_serial_stages=2, n_expr_layers=2, work_buffer_cap=16)
    model_on = _make_small_v8(d_model=64, n_serial_stages=2, n_expr_layers=2, work_buffer_cap=16)
    model_on.load_state_dict(model_off.state_dict())
    model_off.train()
    model_on.train()
    model_off.set_grad_checkpointing(False)
    model_on.set_grad_checkpointing(True, event_core_chunk=4)

    torch.manual_seed(77)
    batch = torch.randint(0, 256, (2, 65), dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]

    logits_off = model_off.forward_stage1_byte_lm(inp, d_active=d_active)
    loss_off = F.cross_entropy(logits_off.reshape(-1, logits_off.shape[-1]), tgt.reshape(-1))
    loss_off.backward()

    logits_on = model_on.forward_stage1_byte_lm(inp, d_active=d_active)
    loss_on = F.cross_entropy(logits_on.reshape(-1, logits_on.shape[-1]), tgt.reshape(-1))
    loss_on.backward()

    assert torch.allclose(logits_off, logits_on, atol=1e-5, rtol=1e-5)

    for (name_off, p_off), (name_on, p_on) in zip(
        model_off.named_parameters(), model_on.named_parameters(), strict=True
    ):
        assert name_off == name_on
        if p_off.grad is None:
            assert p_on.grad is None, f"unexpected grad on {name_on}"
            continue
        assert p_on.grad is not None, f"missing grad on {name_on}"
        assert torch.allclose(p_off.grad, p_on.grad, atol=1e-5, rtol=1e-4), (
            f"grad mismatch on {name_on}: "
            f"max_abs={(p_off.grad - p_on.grad).abs().max().item():.3e}"
        )


def test_grad_checkpoint_homeostatic_gate_sensitivity_parity() -> None:
    tracked = {"bus_dim", "serial_stage", "expr_layer", "window"}
    model_off = _make_small_v8(d_model=64, n_serial_stages=2, n_expr_layers=2, work_buffer_cap=16)
    model_on = _make_small_v8(d_model=64, n_serial_stages=2, n_expr_layers=2, work_buffer_cap=16)
    model_on.load_state_dict(model_off.state_dict())
    model_off.train()
    model_on.train()
    model_off.gates.set_tracked_axes(tracked)
    model_on.gates.set_tracked_axes(tracked)
    # Activate a window tail gate so the ("window", 0) sensitivity leaf is emitted.
    model_off.gates.window_tail_start = 8
    model_off.gates.window_tail_gate = 0.8
    model_on.gates.window_tail_start = 8
    model_on.gates.window_tail_gate = 0.8
    model_off.set_grad_checkpointing(False)
    model_on.set_grad_checkpointing(True, event_core_chunk=4)

    torch.manual_seed(91)
    batch = torch.randint(0, 256, (2, 65), dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]

    logits_off = model_off.forward_stage1_byte_lm(inp)
    F.cross_entropy(logits_off.reshape(-1, logits_off.shape[-1]), tgt.reshape(-1)).backward()
    n_leaves_off = len(model_off.gates._pending_leaves)
    grads_off = model_off.gates.collect_sensitivity_grads()

    logits_on = model_on.forward_stage1_byte_lm(inp)
    F.cross_entropy(logits_on.reshape(-1, logits_on.shape[-1]), tgt.reshape(-1)).backward()
    n_leaves_on = len(model_on.gates._pending_leaves)
    grads_on = model_on.gates.collect_sensitivity_grads()

    assert n_leaves_on == n_leaves_off
    assert set(grads_on.keys()) == set(grads_off.keys())
    present_axes = {axis for axis, _idx in grads_on}
    assert tracked.issubset(present_axes), f"missing axes in sensitivity grads: {present_axes}"
    assert any(abs(v) > 0.0 for v in grads_on.values())
    for key in sorted(grads_off):
        assert abs(grads_on[key] - grads_off[key]) <= 1e-5, (
            f"gate sensitivity mismatch for {key}: "
            f"off={grads_off[key]:.6e} on={grads_on[key]:.6e}"
        )


def test_grad_checkpoint_growth_inheritance_and_eval_bypass() -> None:
    model_on = _make_small_v8(d_model=64, n_serial_stages=1, n_expr_layers=1, work_buffer_cap=16)
    model_on.set_grad_checkpointing(True, event_core_chunk=4)
    model_on.grow_serial_stage_neutral_(seed=11)
    model_on.grow_expr_layer_neutral_(seed=13)
    model_on.grow_bus_dim_neutral_(32, seed=17)

    assert model_on.grad_checkpointing is True
    assert model_on.event_core.grad_checkpointing is True
    assert model_on.expr_plane.grad_checkpointing is True

    model_off = TaijiEventGraphV8.from_capsule(model_on.export_capsule(), device=model_on.device)
    assert model_off.grad_checkpointing is False

    torch.manual_seed(123)
    batch = torch.randint(0, 256, (2, 65), dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]

    model_off.train()
    model_on.train()
    out_off = model_off.forward_stage1_byte_lm(inp)
    F.cross_entropy(out_off.reshape(-1, out_off.shape[-1]), tgt.reshape(-1)).backward()

    out_on = model_on.forward_stage1_byte_lm(inp)
    F.cross_entropy(out_on.reshape(-1, out_on.shape[-1]), tgt.reshape(-1)).backward()
    assert torch.allclose(out_off, out_on, atol=1e-5, rtol=1e-5)

    for (name_off, p_off), (_name_on, p_on) in zip(
        model_off.named_parameters(), model_on.named_parameters(), strict=True
    ):
        if p_off.grad is None:
            assert p_on.grad is None, f"unexpected grad on {name_off}"
            continue
        assert p_on.grad is not None, f"missing grad on {name_off}"
        assert torch.allclose(
            p_off.grad, p_on.grad, atol=1e-5, rtol=1e-4
        ), f"grown grad mismatch on {name_off}"

    calls: list[str] = []

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        calls.append("called")
        raise AssertionError("checkpoint must not run in eval() or no_grad()")

    with (
        patch("taiji.v8.model.torch_checkpoint", _fail_if_called),
        patch("taiji.v8.expr_plane.torch_checkpoint", _fail_if_called),
        patch("taiji.v8.event_core.torch_checkpoint", _fail_if_called),
    ):
        model_on.eval()
        model_off.eval()
        eval_on = model_on.forward_stage1_byte_lm(inp)
        eval_off = model_off.forward_stage1_byte_lm(inp)
        assert torch.allclose(eval_on, eval_off, atol=1e-5, rtol=1e-5)

        model_on.train()
        with torch.no_grad():
            nograd_on = model_on.forward_stage1_byte_lm(inp)
            assert torch.allclose(nograd_on, eval_off, atol=1e-5, rtol=1e-5)

    assert calls == []


def test_grad_checkpoint_saved_activation_memory_reduction() -> None:
    model = _make_small_v8(
        d_model=128,
        u_per_group=24,
        rec_rank=8,
        n_serial_stages=3,
        n_expr_layers=3,
        work_buffer_cap=32,
        seed=20261229,
    )
    model.train()
    torch.manual_seed(55)
    batch = torch.randint(0, 256, (4, 129), dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]

    model.set_grad_checkpointing(False)
    bytes_off, loss_off = _measure_forward_saved_activation_bytes(model, inp, tgt)

    model.set_grad_checkpointing(True, event_core_chunk=16)
    bytes_on, loss_on = _measure_forward_saved_activation_bytes(model, inp, tgt)

    assert torch.allclose(loss_off, loss_on, atol=1e-5, rtol=1e-5)
    assert bytes_off > 0
    assert bytes_on < 0.45 * bytes_off, (
        f"expected >55% activation reduction: off={bytes_off} bytes, on={bytes_on} bytes "
        f"(ratio={bytes_on / bytes_off:.3f})"
    )


def test_train_v8_stage1_cli_grad_checkpoint_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261228)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    out_dir = tmp_path / "out"
    train_bin.write_bytes(rng.integers(32, 126, size=4096, dtype=np.uint16).tobytes())
    val_bin.write_bytes(rng.integers(32, 126, size=1024, dtype=np.uint16).tobytes())

    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scripts.training.train_v8_stage1",
            "--preset",
            "v7_seed_tiny",
            "--train-bin",
            str(train_bin),
            "--val-bin",
            str(val_bin),
            "--out-dir",
            str(out_dir),
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--seq-len",
            "64",
            "--eval-every",
            "10",
            "--val-batches",
            "1",
            "--cross-event-every",
            "0",
            "--elastic-every",
            "0",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--no-auto-grow",
            "--grad-checkpoint",
            "--grad-checkpoint-chunk",
            "4",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "grad_ckpt=True/4" in proc.stdout
    assert (out_dir / "latest_v8.pt").is_file()
