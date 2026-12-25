"""Isolated non-destructive benchmark & parity suite for Taiji V4 speedups (Tests 1-5).

Does NOT touch or modify running training directories or checkpoints.
Writes temporary scratch files only under `output/_tmp_bench_v4_*` and cleans them up.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training.n38_2_02_pretrain_native_zh import (  # noqa: E402
    _atomic_save_pt,
    _stream_byte_chunks,
    evaluate_val,
)
from taiji.native_cognitive_backbone import (  # noqa: E402
    NATIVE_PRESETS,
    NativeBackboneConfig,
    TaijiNativeCognitiveBackbone,
)

V4_S2_DIR = ROOT / "data" / "n38_native_zh_v4_s2"
VAL_BIN = V4_S2_DIR / "val_bytes_v4_s2_zh.bin"
CKPT_LATEST = V4_S2_DIR / "checkpoints" / "latest.pt"
SCRATCH_REF = ROOT / "output" / "_tmp_bench_v4_ref.pt"
SCRATCH_SAVE = ROOT / "output" / "_tmp_bench_v4_save.pt"


def _pin_to_ccd(ccd: int) -> None:
    """Pin current Windows process to CCD 0 (CPUs 0..11) or CCD 1 (CPUs 12..23)."""
    if os.name != "nt":
        return
    mask = 0x000FFF if ccd == 0 else 0xFFF000
    k32 = ctypes.windll.kernel32
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(mask))


def _get_pid_affinity(pid: int) -> str:
    if os.name != "nt":
        return "n/a"
    k32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return "open_failed"
    try:
        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        ok = k32.GetProcessAffinityMask(h, ctypes.byref(proc_mask), ctypes.byref(sys_mask))
        if not ok:
            return "query_failed"
        return f"proc=0x{proc_mask.value:X} sys=0x{sys_mask.value:X}"
    finally:
        k32.CloseHandle(h)


def _make_fixed_batches(
    n_batches: int, bsz: int, seq_len: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if VAL_BIN.exists():
        arr = np.fromfile(VAL_BIN, dtype=np.uint16)
        stride = seq_len + 1
        batches = []
        for b in range(n_batches):
            xs, ys = [], []
            for k in range(bsz):
                st = (b * bsz + k) * stride
                seg = arr[st : st + stride].astype(np.int64)
                xs.append(seg[:-1])
                ys.append(seg[1:])
            batches.append((torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))))
        return batches
    g = torch.Generator().manual_seed(20261201)
    return [
        (
            torch.randint(0, 256, (bsz, seq_len), dtype=torch.long, generator=g),
            torch.randint(0, 256, (bsz, seq_len), dtype=torch.long, generator=g),
        )
        for _ in range(n_batches)
    ]


def _load_model_from_ckpt_or_fresh(use_ckpt: bool = True) -> TaijiNativeCognitiveBackbone:
    if use_ckpt and CKPT_LATEST.exists():
        st = torch.load(CKPT_LATEST, map_location="cpu", weights_only=True)
        cfg = NativeBackboneConfig.from_dict(st["cfg"])
        model = TaijiNativeCognitiveBackbone(cfg)
        model.load_state_dict(st["model"])
        return model
    torch.manual_seed(1234)
    return TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_mid"])


def _worker_single_precision(dtype_mode: str, steps: int, seq_len: int, bsz: int) -> dict[str, Any]:
    _pin_to_ccd(1)
    torch.set_num_threads(6)
    model = _load_model_from_ckpt_or_fresh(use_ckpt=True)
    model.train()
    opt = model.build_optimizer(lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))
    batches = _make_fixed_batches(steps + 1, bsz, seq_len)

    use_autocast = dtype_mode == "autocast_bf16"

    # Warmup step (not counted in loss trajectory; reload clean state after warmup)
    xw, yw = batches[0]
    opt.zero_grad(set_to_none=True)
    if use_autocast:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            _, lw, _ = model(xw, labels=yw, p_allowed=1.0)
    else:
        _, lw, _ = model(xw, labels=yw, p_allowed=1.0)
    assert lw is not None
    lw.backward()
    opt.step()

    # Reload clean weights for exact trajectory comparison
    model = _load_model_from_ckpt_or_fresh(use_ckpt=True)
    model.train()
    opt = model.build_optimizer(lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))

    losses: list[float] = []
    first_grad: torch.Tensor | None = None
    t0 = time.perf_counter()
    for i in range(steps):
        xb, yb = batches[i + 1]
        opt.zero_grad(set_to_none=True)
        if use_autocast:
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        else:
            _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        assert loss is not None
        loss.backward()
        if i == 0:
            first_grad = model.encoder.patch_proj.weight.grad.detach().float().clone()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    elapsed = time.perf_counter() - t0
    step_sec = elapsed / steps
    bps = (bsz * seq_len) / step_sec

    val_loss = 0.0
    if VAL_BIN.exists():
        val_arr = np.fromfile(VAL_BIN, dtype=np.uint16)
        val_loss, _ = evaluate_val(model, val_arr, seq_len, bsz, use_autocast, n_batches=4)

    grad_diff = 0.0
    if dtype_mode == "fp32":
        assert first_grad is not None
        torch.save({"grad": first_grad, "losses": losses, "val_loss": val_loss}, SCRATCH_REF)
    elif SCRATCH_REF.exists() and first_grad is not None:
        ref = torch.load(SCRATCH_REF, map_location="cpu", weights_only=True)
        grad_diff = float((ref["grad"] - first_grad).abs().max().item())

    return {
        "mode": dtype_mode,
        "dnnl_fpmath": os.environ.get("DNNL_DEFAULT_FPMATH_MODE", "STRICT"),
        "step_sec": round(step_sec, 4),
        "bytes_per_sec": round(bps, 1),
        "losses": [round(x, 5) for x in losses],
        "val_loss_4b": round(val_loss, 5),
        "first_step_grad_max_diff": grad_diff,
    }


def _worker_ddp_rank(
    rank: int, world_size: int, iters: int, seq_len: int, no_unused: bool, port: int
) -> None:
    _pin_to_ccd(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "Loopback Pseudo-Interface 1"
    torch.set_num_threads(6)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    model = _load_model_from_ckpt_or_fresh(use_ckpt=True)
    model.train()
    if no_unused:
        # Exclude copy_head from DDP buckets so find_unused_parameters=False works cleanly
        ignore_names = [n for n, _ in model.named_parameters() if n.startswith("copy_head.")]
        model._ddp_params_and_buffers_to_ignore = ignore_names  # type: ignore[attr-defined]
        ddp_model = DDP(model, find_unused_parameters=False)
    else:
        ddp_model = DDP(model, find_unused_parameters=True)

    batches = _make_fixed_batches(iters + 1, 16, seq_len)
    sl = slice(rank * 8, (rank + 1) * 8)

    # Parity check on batch 1 (same batch as _worker_single_precision i=0)
    ddp_model.zero_grad(set_to_none=True)
    xb1, yb1 = batches[1]
    _, loss_p, _ = ddp_model(xb1[sl], labels=yb1[sl], p_allowed=1.0)
    assert loss_p is not None
    loss_p.backward()
    grad_diff = 0.0
    if rank == 0 and SCRATCH_REF.exists():
        ref = torch.load(SCRATCH_REF, map_location="cpu", weights_only=True)
        grad_diff = float(
            (ref["grad"] - model.encoder.patch_proj.weight.grad.detach().float()).abs().max().item()
        )

    # Warmup
    xbw, ybw = batches[0]
    ddp_model.zero_grad(set_to_none=True)
    _, lw, _ = ddp_model(xbw[sl], labels=ybw[sl], p_allowed=1.0)
    assert lw is not None
    lw.backward()
    dist.barrier()

    opt = model.build_optimizer(lr=1e-4, weight_decay=0.1, betas=(0.9, 0.95))
    t0 = time.perf_counter()
    for i in range(iters):
        xb, yb = batches[i + 1]
        opt.zero_grad(set_to_none=True)
        _, loss, _ = ddp_model(xb[sl], labels=yb[sl], p_allowed=1.0)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    dist.barrier()
    step_sec = (time.perf_counter() - t0) / iters

    if rank == 0:
        res = {
            "dnnl_fpmath": os.environ.get("DNNL_DEFAULT_FPMATH_MODE", "STRICT"),
            "find_unused_parameters": not no_unused,
            "step_sec": round(step_sec, 4),
            "bytes_per_sec": round((16 * seq_len) / step_sec, 1),
            "grad_max_diff": grad_diff,
        }
        print("DDP_JSON:" + json.dumps(res), flush=True)
    dist.destroy_process_group()


def _run_ddp_case(fpmath_bf16: bool, no_unused: bool, port: int, iters: int = 3) -> dict[str, Any]:
    env = os.environ.copy()
    if fpmath_bf16:
        env["DNNL_DEFAULT_FPMATH_MODE"] = "BF16"
        env["ONEDNN_DEFAULT_FPMATH_MODE"] = "BF16"
    else:
        env.pop("DNNL_DEFAULT_FPMATH_MODE", None)
        env.pop("ONEDNN_DEFAULT_FPMATH_MODE", None)

    procs = []
    for rank in range(2):
        cmd = [
            sys.executable,
            __file__,
            "--mode",
            "ddp_rank",
            "--rank",
            str(rank),
            "--iters",
            str(iters),
            "--port",
            str(port),
        ]
        if no_unused:
            cmd.append("--no-unused")
        procs.append(
            subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        )

    out0, err0 = procs[0].communicate(timeout=180)
    out1, err1 = procs[1].communicate(timeout=180)
    if procs[0].returncode != 0 or procs[1].returncode != 0:
        return {
            "error": f"rc=({procs[0].returncode},{procs[1].returncode})",
            "err0": err0[-600:],
            "err1": err1[-600:],
        }
    for line in out0.splitlines():
        if line.startswith("DDP_JSON:"):
            return json.loads(line[len("DDP_JSON:") :])
    return {"error": "no_json", "out0": out0[-400:], "err0": err0[-400:]}


def _run_sub_precision(dtype_mode: str, fpmath_bf16: bool, steps: int = 4) -> dict[str, Any]:
    env = os.environ.copy()
    if fpmath_bf16:
        env["DNNL_DEFAULT_FPMATH_MODE"] = "BF16"
        env["ONEDNN_DEFAULT_FPMATH_MODE"] = "BF16"
    else:
        env.pop("DNNL_DEFAULT_FPMATH_MODE", None)
        env.pop("ONEDNN_DEFAULT_FPMATH_MODE", None)
    cmd = [
        sys.executable,
        __file__,
        "--mode",
        "single_prec",
        "--dtype-mode",
        dtype_mode,
        "--steps",
        str(steps),
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
    if p.returncode != 0:
        return {"error": f"rc={p.returncode}", "stderr": p.stderr[-600:]}
    for line in p.stdout.splitlines():
        if line.startswith("PREC_JSON:"):
            return json.loads(line[len("PREC_JSON:") :])
    return {"error": "no_json", "stdout": p.stdout[-400:], "stderr": p.stderr[-400:]}


def _test3_io_eval_save() -> dict[str, Any]:
    _pin_to_ccd(1)
    torch.set_num_threads(6)
    res: dict[str, Any] = {}

    # 3a: Live _stream_byte_chunks latency (30 batches)
    stream = _stream_byte_chunks(512, 16, seed=42)
    t0 = time.perf_counter()
    for _ in range(30):
        _ = next(stream)
    t_stream_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    res["stream_jsonl_ms_per_batch"] = round(t_stream_ms, 2)

    # 3b: np.memmap + background prefetch queue latency (30 batches)
    if VAL_BIN.exists():
        mm = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
        q: queue.Queue[tuple[torch.Tensor, torch.Tensor] | None] = queue.Queue(maxsize=8)
        stop_ev = threading.Event()

        def _producer() -> None:
            stride = 513
            max_i = max(1, (len(mm) - stride * 16) // stride)
            idx = 0
            while not stop_ev.is_set() and idx < 40:
                base = (idx % max_i) * stride
                arr = np.asarray(mm[base : base + stride * 16], dtype=np.int64).reshape(16, stride)
                q.put((torch.from_numpy(arr[:, :-1].copy()), torch.from_numpy(arr[:, 1:].copy())))
                idx += 1
            q.put(None)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        time.sleep(0.05)  # allow prefetch queue to fill
        t0 = time.perf_counter()
        got = 0
        for _ in range(30):
            item = q.get()
            if item is None:
                break
            got += 1
        t_mm_ms = (time.perf_counter() - t0) * 1000.0 / max(1, got)
        stop_ev.set()
        th.join(timeout=2.0)
        res["memmap_prefetch_ms_per_batch"] = round(t_mm_ms, 3)

        # 3c: evaluate_val (16 batches) overhead
        model = _load_model_from_ckpt_or_fresh(use_ckpt=True)
        val_arr = np.fromfile(VAL_BIN, dtype=np.uint16)
        t0 = time.perf_counter()
        vloss, vbpb = evaluate_val(model, val_arr, 512, 16, False, n_batches=16)
        res["eval_16b_sec"] = round(time.perf_counter() - t0, 2)
        res["eval_16b_val_loss"] = vloss
        res["eval_16b_val_bpb"] = vbpb

        # 3d: checkpoint save overhead (sync vs async handoff)
        opt = model.build_optimizer(lr=1e-4)
        payload = {"model": model.state_dict(), "opt": opt.state_dict(), "step": 1}
        t0 = time.perf_counter()
        _atomic_save_pt(SCRATCH_SAVE, payload)
        t_sync = time.perf_counter() - t0
        res["ckpt_sync_save_sec"] = round(t_sync, 3)
        res["ckpt_size_mb"] = round(SCRATCH_SAVE.stat().st_size / (1024 * 1024), 1)
        # Async handoff time (clone state_dict tensors on main thread, write in bg thread)
        t0 = time.perf_counter()
        snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
        t_snap = time.perf_counter() - t0
        bg_err: list[str] = []

        def _bg_save() -> None:
            try:
                _atomic_save_pt(SCRATCH_SAVE, {"model": snap})
            except Exception as e:
                bg_err.append(str(e))

        t_bg = threading.Thread(target=_bg_save)
        t_bg.start()
        res["ckpt_async_main_block_sec"] = round(t_snap, 3)
        t_bg.join(timeout=30.0)
        if SCRATCH_SAVE.exists():
            SCRATCH_SAVE.unlink()

    return res


def _test4_profile_and_toolchain() -> dict[str, Any]:
    _pin_to_ccd(1)
    torch.set_num_threads(6)
    # Check compilers
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    vs_info = ""
    if vswhere.exists():
        p = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        vs_info = p.stdout.strip()
    toolchain = {
        "cl": shutil.which("cl") or "",
        "ninja": shutil.which("ninja") or "",
        "g++": shutil.which("g++") or "",
        "clang++": shutil.which("clang++") or "",
        "vs_install": vs_info,
    }

    model = _load_model_from_ckpt_or_fresh(use_ckpt=True)
    model.train()
    xb, yb = _make_fixed_batches(1, 16, 512)[0]
    # Warmup
    _, l0, _ = model(xb, labels=yb, p_allowed=1.0)
    assert l0 is not None
    l0.backward()
    model.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        assert loss is not None
        loss.backward()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    avgs = prof.key_averages()
    gemm_keys = {
        "aten::bmm",
        "aten::mm",
        "aten::addmm",
        "aten::matmul",
        "aten::linear",
        "aten::mkldnn_convolution",
        "aten::convolution_backward",
        "aten::_convolution",
    }
    gemm_us = 0.0
    total_self_us = 0.0
    top_ops = []
    for ev in sorted(avgs, key=lambda e: e.self_cpu_time_total, reverse=True):
        total_self_us += ev.self_cpu_time_total
        if ev.key in gemm_keys:
            gemm_us += ev.self_cpu_time_total
        if len(top_ops) < 12:
            top_ops.append(
                {
                    "op": ev.key,
                    "self_ms": round(ev.self_cpu_time_total / 1000.0, 2),
                    "count": ev.count,
                }
            )
    non_gemm_us = max(0.0, total_self_us - gemm_us)
    return {
        "toolchain": toolchain,
        "profiled_wall_ms": round(wall_ms, 1),
        "total_self_cpu_ms": round(total_self_us / 1000.0, 1),
        "gemm_conv_ms": round(gemm_us / 1000.0, 1),
        "gemm_conv_pct": round(100.0 * gemm_us / max(1.0, total_self_us), 1),
        "non_gemm_ms": round(non_gemm_us / 1000.0, 1),
        "non_gemm_pct": round(100.0 * non_gemm_us / max(1.0, total_self_us), 1),
        "top_ops": top_ops,
    }


def _test5_alignment_and_foreach() -> dict[str, Any]:
    _pin_to_ccd(1)
    torch.set_num_threads(6)
    base_cfg = NATIVE_PRESETS["native_byte_mid"]
    xb, yb = _make_fixed_batches(1, 16, 512)[0]

    cases = [
        ("v4_s2_unaligned_541", (541, 512, 512, 512, 512, 512)),
        ("aligned16_hetero_544", (544, 512, 512, 512, 512, 512)),
        ("aligned16_uniform_544", (544, 544, 544, 544, 544, 544)),
        ("base_uniform_512", (512, 512, 512, 512, 512, 512)),
    ]
    align_results = {}
    for name, gu in cases:
        d = base_cfg.to_dict()
        d["group_units"] = list(gu)
        cfg = NativeBackboneConfig.from_dict(d)
        m = TaijiNativeCognitiveBackbone(cfg)
        m.train()
        # Warmup
        _, l0, _ = m(xb, labels=yb, p_allowed=1.0)
        assert l0 is not None
        l0.backward()
        m.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        for _ in range(3):
            m.zero_grad(set_to_none=True)
            _, l1, _ = m(xb, labels=yb, p_allowed=1.0)
            assert l1 is not None
            l1.backward()
        step_s = (time.perf_counter() - t0) / 3.0
        align_results[name] = {
            "params": m.count_parameters(),
            "step_sec": round(step_s, 4),
            "bytes_per_sec": round((16 * 512) / step_s, 1),
        }

    # AdamW foreach=False vs foreach=True timing & exact numerical parity
    torch.manual_seed(77)
    m_a = TaijiNativeCognitiveBackbone(base_cfg)
    m_b = TaijiNativeCognitiveBackbone(base_cfg)
    m_b.load_state_dict(m_a.state_dict())
    # Assign identical synthetic gradients
    g_gen = torch.Generator().manual_seed(88)
    for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True):
        grad = torch.randn(pa.shape, generator=g_gen, dtype=pa.dtype) * 0.01
        pa.grad = grad.clone()
        pb.grad = grad.clone()

    opt_a = torch.optim.AdamW(m_a.parameters(), lr=1e-4, weight_decay=0.1, foreach=False)
    opt_b = torch.optim.AdamW(m_b.parameters(), lr=1e-4, weight_decay=0.1, foreach=True)

    # First step parity check
    opt_a.step()
    opt_b.step()
    max_param_diff = max(
        float((pa.detach() - pb.detach()).abs().max().item())
        for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True)
    )

    # Benchmark 10 steps each
    t0 = time.perf_counter()
    for _ in range(10):
        opt_a.step()
    t_no_foreach_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    t0 = time.perf_counter()
    for _ in range(10):
        opt_b.step()
    t_foreach_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    return {
        "unit_alignment": align_results,
        "adamw_foreach_false_ms": round(t_no_foreach_ms, 2),
        "adamw_foreach_true_ms": round(t_foreach_ms, 2),
        "adamw_foreach_speedup": round(t_no_foreach_ms / max(1e-6, t_foreach_ms), 2),
        "adamw_max_param_diff": max_param_diff,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("all", "single_prec", "ddp_rank"))
    ap.add_argument("--dtype-mode", default="fp32")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--port", type=int, default=29531)
    ap.add_argument("--no-unused", action="store_true")
    args = ap.parse_args()

    if args.mode == "single_prec":
        res = _worker_single_precision(args.dtype_mode, args.steps, 512, 16)
        print("PREC_JSON:" + json.dumps(res), flush=True)
        return 0

    if args.mode == "ddp_rank":
        _worker_ddp_rank(args.rank, 2, args.iters, 512, args.no_unused, args.port)
        return 0

    report: dict[str, Any] = {
        "torch_version": torch.__version__,
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "cpu_count": os.cpu_count(),
        "pid_23256_affinity": _get_pid_affinity(23256),
        "ckpt_used": str(CKPT_LATEST) if CKPT_LATEST.exists() else "fresh",
    }

    print(
        "=== [Test 2] Precision: FP32 vs DNNL_BF16 vs autocast_bf16 (CCD1, 6T, bsz=16) ===",
        flush=True,
    )
    t2_fp32 = _run_sub_precision("fp32", fpmath_bf16=False, steps=4)
    print("  FP32:         ", t2_fp32, flush=True)
    t2_dnnl = _run_sub_precision("dnnl_bf16", fpmath_bf16=True, steps=4)
    print("  DNNL_BF16:    ", t2_dnnl, flush=True)
    t2_auto = _run_sub_precision("autocast_bf16", fpmath_bf16=False, steps=4)
    print("  autocast_bf16:", t2_auto, flush=True)
    report["test2_precision"] = {
        "fp32": t2_fp32,
        "dnnl_bf16": t2_dnnl,
        "autocast_bf16": t2_auto,
    }

    print("=== [Test 3] Data Stream / Memmap Prefetch / Eval / Checkpoint Save ===", flush=True)
    t3 = _test3_io_eval_save()
    print("  Test 3:", t3, flush=True)
    report["test3_io_eval_save"] = t3

    print("=== [Test 5] Growth Unit Alignment & AdamW(foreach=True) ===", flush=True)
    t5 = _test5_alignment_and_foreach()
    print("  Test 5:", t5, flush=True)
    report["test5_alignment_foreach"] = t5

    print("=== [Test 4] Profiler Breakdown & C++ Toolchain Check ===", flush=True)
    t4 = _test4_profile_and_toolchain()
    print("  Test 4:", json.dumps(t4, ensure_ascii=False), flush=True)
    report["test4_cpp_profile"] = t4

    print("=== [Test 1] Dual-CCD 2-Process Gloo DDP (2x6T, bsz=8x2=16) ===", flush=True)
    t1_fp32_unused = _run_ddp_case(fpmath_bf16=False, no_unused=False, port=29531, iters=3)
    print("  DDP FP32 (find_unused=True): ", t1_fp32_unused, flush=True)
    t1_fp32_fast = _run_ddp_case(fpmath_bf16=False, no_unused=True, port=29532, iters=3)
    print("  DDP FP32 (find_unused=False):", t1_fp32_fast, flush=True)
    t1_bf16_fast = _run_ddp_case(fpmath_bf16=True, no_unused=True, port=29533, iters=3)
    print("  DDP DNNL_BF16 (find_unused=False):", t1_bf16_fast, flush=True)
    report["test1_dual_ccd_ddp"] = {
        "ddp_fp32_find_unused_true": t1_fp32_unused,
        "ddp_fp32_find_unused_false": t1_fp32_fast,
        "ddp_dnnl_bf16_find_unused_false": t1_bf16_fast,
    }

    if SCRATCH_REF.exists():
        SCRATCH_REF.unlink()

    out_path = ROOT / "output" / "bench_v4_1to5_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full report to: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
