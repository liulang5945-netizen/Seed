"""Tests for V8 Colab L4 handover, multi-group AdamW resume, corpus reset & compiled hooks."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training import train_v8_stage1 as tv8
from taiji.v8.config import V7GraphConfig
from taiji.v8.elastic import V7SerialResidualBlock
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig
from taiji.v8.model import TaijiEventGraphV8


def _make_small_v8(seed: int = 19) -> TaijiEventGraphV8:
    torch.manual_seed(seed)
    cfg = V7GraphConfig(
        n_groups=4,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=8,
        rec_rank=8,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        n_world_heads=2,
        taus=(0.1, 1.0, 10.0, 100.0),
        deltas=(0.0, 0.05),
        vocab_size=259,
        work_buffer_cap=16,
    )
    return TaijiEventGraphV8(cfg)


def test_multi_group_adamw_resume_preserves_moments_across_macro_growth() -> None:
    model = _make_small_v8(seed=101)
    opt = tv8._build_adamw_v8(
        model.parameters(), lr=1e-3, weight_decay=0.01, device=torch.device("cpu")
    )
    xb = torch.randint(0, 256, (2, 32), dtype=torch.long)

    # Step 1-2: populate pre-growth AdamW moments.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
        loss.backward()
        opt.step()

    # Macro growth inserts `expr_layers.1` BEFORE `expr_lm_head` in model.named_parameters(),
    # causing a 2-group optimizer whose param_groups are out of model declaration order.
    old_named = list(model.named_parameters())
    model.grow_expr_layer_neutral_(seed=7)
    opt = tv8._rebuild_adamw_preserving_state_v7(opt, old_named, model, lr=1e-3, weight_decay=0.01)
    assert len(opt.param_groups) == 2

    # Step 3-4: populate moments for both old (group 0) and fresh (group 1) params.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
        loss.backward()
        opt.step()

    saved_sd = copy.deepcopy(opt.state_dict())
    saved_names = tv8._collect_optimizer_param_names(model, opt)
    assert any("expr_plane.expr_layers.1." in n for n in saved_names[1])
    assert "expr_plane.expr_lm_head.weight" in saved_names[0]

    expected_moments: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, p in model.named_parameters():
        st = opt.state.get(p)
        if st and "exp_avg" in st and "exp_avg_sq" in st:
            expected_moments[name] = (
                st["exp_avg"].detach().clone(),
                st["exp_avg_sq"].detach().clone(),
            )
    assert "expr_plane.expr_layers.1.ffn.w_down.weight" in expected_moments
    assert "expr_plane.expr_lm_head.weight" in expected_moments

    # Legacy single-group load would fail with ValueError when param_names is absent.
    fresh_model = TaijiEventGraphV8.from_capsule(model.export_capsule(), device="cpu")
    legacy_opt = tv8._build_adamw_v8(
        fresh_model.parameters(), lr=1e-3, weight_decay=0.01, device=torch.device("cpu")
    )
    ok_legacy, _ = tv8._load_optimizer_state_preserving_moments(
        fresh_model, legacy_opt, saved_sd, saved_param_names=None
    )
    assert ok_legacy is False

    # Name-indexed restore preserves ALL moments across both out-of-order groups.
    restored_opt = tv8._build_adamw_v8(
        fresh_model.parameters(), lr=1e-3, weight_decay=0.01, device=torch.device("cpu")
    )
    ok, restored_cnt = tv8._load_optimizer_state_preserving_moments(
        fresh_model, restored_opt, saved_sd, saved_param_names=saved_names
    )
    assert ok is True
    assert restored_cnt == len(expected_moments)

    for name, p in fresh_model.named_parameters():
        if name not in expected_moments:
            continue
        st_new = restored_opt.state.get(p)
        assert st_new is not None, f"Missing restored state for {name}"
        exp_m, exp_v = expected_moments[name]
        assert torch.allclose(st_new["exp_avg"], exp_m, atol=0.0, rtol=0.0)
        assert torch.allclose(st_new["exp_avg_sq"], exp_v, atol=0.0, rtol=0.0)

    # Resumed optimizer must step cleanly without shape or device mismatch.
    restored_opt.zero_grad(set_to_none=True)
    lg_resumed = fresh_model.forward_stage1_byte_lm(xb[:, :-1])
    loss_resumed = F.cross_entropy(
        lg_resumed.reshape(-1, lg_resumed.shape[-1]), xb[:, 1:].reshape(-1)
    )
    loss_resumed.backward()
    restored_opt.step()


def test_reset_corpus_state_clears_only_corpus_windows_and_sampler_on_cli_resume(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    out_init = tmp_path / "init_run"
    out_resumed = tmp_path / "resumed_run"
    sync_dir = tmp_path / "drive_sync"

    # Learnable repeating ASCII pattern so CE drops cleanly in 4 steps (saving best_v8.pt).
    pat = np.tile(np.arange(48, 80, dtype=np.uint16), 256)  # 8,192 tokens
    pat.tofile(train_bin)
    np.tile(np.arange(48, 80, dtype=np.uint16), 128).tofile(val_bin)  # 4,096 tokens

    init_cmd = [
        sys.executable,
        "-m",
        "scripts.training.train_v8_stage1",
        "--preset",
        "v7_seed_tiny",
        "--r2-protocol",
        "--train-bin",
        str(train_bin),
        "--val-bin",
        str(val_bin),
        "--out-dir",
        str(out_init),
        "--steps",
        "1",
        "--batch-size",
        "2",
        "--seq-len",
        "32",
        "--lr",
        "1e-3",
        "--min-lr",
        "1e-4",
        "--warmup-steps",
        "0",
        "--eval-action-budget",
        "0.0005",
        "--cross-event-every",
        "0",
        "--elastic-every",
        "0",
        "--grow-probe-batches",
        "0",
        "--val-batches",
        "2",
        "--no-byte-budget-scale",
        "--device",
        "cpu",
        "--threads",
        "2",
    ]
    res_init = subprocess.run(init_cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    assert res_init.returncode == 0, f"init failed:\n{res_init.stderr}\n{res_init.stdout}"

    # Inject stale previous-corpus rolling stats + sampler cursor + preserved homeostasis state.
    handover_ckpt = tmp_path / "handover_seed.pt"
    ck = torch.load(out_init / "latest_v8.pt", map_location="cpu", weights_only=False)
    ck["best_val_loss"] = 0.05  # impossibly low from previous corpus; must NOT block new best_v8.pt
    g_st = ck["growth_ctrl_state"]
    g_st["val_window"] = [1.25, 1.24, 1.23, 1.22]
    g_st["train_window"] = [1.20, 1.19, 1.18, 1.17]
    g_st["action_window"] = [10.0, 10.1, 10.2, 10.3]
    g_st["cum_opt_action"] = 10.5
    g_st["pending_growth_eval"] = True
    g_st["last_growth_val_loss"] = 1.25
    g_st["last_val_loss"] = 1.22
    g_st["axis_growth_counts"] = {"expr_layer": 3, "serial_stage": 2}
    ck["r2_clock_state"]["cum_opt_action"] = 10.5
    ck["r2_clock_state"]["next_eval_action"] = 10.5005
    ck["sampler_state"]["cursor"] = 50

    calib = V7HomeostasisController(V7SelfCalibrationConfig())
    calib._next_task_id = 9
    ck["calib_ctrl_state"] = calib.state_dict()
    torch.save(ck, handover_ckpt)

    resume_cmd = [
        sys.executable,
        "-m",
        "scripts.training.train_v8_stage1",
        "--r2-protocol",
        "--resume",
        str(handover_ckpt),
        "--reset-corpus-state",
        "--train-bin",
        str(train_bin),
        "--val-bin",
        str(val_bin),
        "--out-dir",
        str(out_resumed),
        "--sync-dir",
        str(sync_dir),
        "--steps",
        "4",
        "--batch-size",
        "2",
        "--seq-len",
        "32",
        "--lr",
        "1e-3",
        "--min-lr",
        "1e-4",
        "--warmup-steps",
        "0",
        "--eval-action-budget",
        "0.0005",
        "--cross-event-every",
        "0",
        "--elastic-every",
        "0",
        "--grow-probe-batches",
        "0",
        "--val-batches",
        "2",
        "--no-byte-budget-scale",
        "--device",
        "cpu",
        "--threads",
        "2",
    ]
    res_resume = subprocess.run(
        resume_cmd, cwd=repo_root, capture_output=True, text=True, check=False
    )
    assert res_resume.returncode == 0, f"resume failed:\n{res_resume.stderr}\n{res_resume.stdout}"
    assert "reset_corpus_state" in res_resume.stdout
    assert "optimizer state restored" in res_resume.stdout

    ck_after = torch.load(out_resumed / "latest_v8.pt", map_location="cpu", weights_only=False)
    g_after = ck_after["growth_ctrl_state"]
    assert g_after["pending_growth_eval"] is False
    assert all(v > 1.3 for v in g_after["val_window"]), g_after["val_window"]
    assert g_after["axis_growth_counts"] == {"expr_layer": 3, "serial_stage": 2}
    assert g_after["cum_opt_action"] > 10.5
    assert ck_after["calib_ctrl_state"]["next_task_id"] == 9
    assert ck_after["sampler_state"]["cursor"] == 8  # 4 steps * batch_size 2, NOT 50 + 8
    assert isinstance(ck_after.get("optimizer_param_names"), list)

    # Atomic sync must deliver latest_v8.pt, best_v8.pt, and metrics.jsonl with zero leftover .tmp.
    assert (sync_dir / "latest_v8.pt").is_file()
    assert (sync_dir / "best_v8.pt").is_file()
    assert (sync_dir / "metrics.jsonl").is_file()
    assert list(sync_dir.glob("*.tmp")) == []


def test_compiled_lm_wrapper_leaves_model_hooks_clean_outside_call(monkeypatch: Any) -> None:
    model = _make_small_v8(seed=33)
    observed_hooks_inside_step: list[bool] = []
    orig_step = model.event_core.step_patch_batched

    def _mock_compile(fn: Any, *, mode: str = "default") -> Any:
        del mode
        if getattr(fn, "__func__", None) is V7SerialResidualBlock._swiglu_body:
            return lambda *a, **kw: fn(*a, **kw)
        if fn == orig_step:

            def _wrapped_step(*a: Any, **kw: Any) -> Any:
                observed_hooks_inside_step.append(
                    getattr(model.event_core, "_compiled_step_patch_fn", None) is not None
                )
                return fn(*a, **kw)

            return _wrapped_step
        return lambda *a, **kw: fn(*a, **kw)

    monkeypatch.setattr(torch, "compile", _mock_compile)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)

    wrapper = tv8._Stage1CompiledLM(model, enabled=True, mode="default")

    def _assert_all_hooks_cleared() -> None:
        assert getattr(model.event_core, "_compiled_step_patch_fn", None) is None
        assert getattr(model.expr_plane.recurrence, "_compiled_chunk_scan_fn", None) is None
        assert getattr(model.expr_plane.recurrence, "_compiled_post_scan_fn", None) is None
        for stg in model.serial_stages:
            assert getattr(stg, "_compiled_ffn_fn", None) is None
        for blk in model.expr_plane.expr_layers:
            assert getattr(cast(Any, blk).rec, "_compiled_chunk_scan_fn", None) is None
            assert getattr(cast(Any, blk).rec, "_compiled_post_scan_fn", None) is None
            assert getattr(cast(Any, blk).ffn, "_compiled_ffn_fn", None) is None

    # After init/rebuild, hooks must remain cleared so eval / deepcopy stay eager & safe.
    _assert_all_hooks_cleared()

    xb = torch.randint(0, 256, (2, 16), dtype=torch.long)
    out_full = wrapper(xb)
    assert out_full.shape[:2] == (2, 16)
    assert observed_hooks_inside_step and all(observed_hooks_inside_step)
    _assert_all_hooks_cleared()

    # Sub-width Matryoshka call must bypass hooks and still keep them clean afterwards.
    observed_hooks_inside_step.clear()
    out_sub = wrapper(xb, d_active=32)
    assert out_sub.shape[:2] == (2, 16)
    assert observed_hooks_inside_step == []
    _assert_all_hooks_cleared()

    # Deepcopy after compiled forward succeeds cleanly (e.g. equal-standing prune rollback).
    cloned = copy.deepcopy(model)
    assert cloned.count_parameters() == model.count_parameters()
