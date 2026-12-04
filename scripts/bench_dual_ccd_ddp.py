"""Benchmark & exact FP32 gradient parity for 2-process Dual-CCD Gloo DDP vs 1-process.

On AMD Ryzen 9 9900X (12 physical cores = 2 CCDs x 6 cores, 24 logical threads):
  - Rank 0 pinned to CCD 0 (logical CPUs 0..11, 6 threads, batch_size=8)
  - Rank 1 pinned to CCD 1 (logical CPUs 12..23, 6 threads, batch_size=8)
Effective total batch_size = 16, pure float32, mathematically identical to 1-proc bsz=16.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taiji._stage_groups_tick_cpp import StageGroupsTickCppFn, load_stage_groups_tick_cpp

import taiji.native_cognitive_backbone as ncb
from taiji.native_cognitive_backbone import (
    NATIVE_PRESETS,
    TaijiNativeCognitiveBackbone,
    _StageGroupsTickFn,
)


def _pin_to_ccd(rank: int) -> None:
    """Pin current Windows process to CCD 0 (CPUs 0..11) or CCD 1 (CPUs 12..23)."""
    if os.name != "nt":
        return
    # 12 logical CPUs per CCD on 24-thread Ryzen 9 9900X
    mask = 0x000FFF if rank == 0 else 0xFFF000
    k32 = ctypes.windll.kernel32
    handle = k32.GetCurrentProcess()
    k32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))


def _ddp_worker(
    rank: int,
    world_size: int,
    use_cpp: bool,
    iters: int,
    seq_len: int,
    out_q: mp.Queue,
) -> None:
    _pin_to_ccd(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29529"
    os.environ["GLOO_SOCKET_IFNAME"] = "Loopback Pseudo-Interface 1"
    torch.set_num_threads(6)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    if use_cpp:
        ext = load_stage_groups_tick_cpp()
        if ext is not None:
            ncb._StageGroupsTickFn = StageGroupsTickCppFn  # type: ignore[assignment]
    else:
        ncb._StageGroupsTickFn = _StageGroupsTickFn

    torch.manual_seed(1234)
    cfg = NATIVE_PRESETS["native_byte_mid"]
    model = TaijiNativeCognitiveBackbone(cfg)
    ddp_model = DDP(model, find_unused_parameters=True)

    # 1. Exact FP32 gradient parity check on shared 16-sample batch (rank 0 takes 0..7, rank 1 takes 8..15)
    g = torch.Generator().manual_seed(999)
    full_x = torch.randint(0, 256, (16, 128), dtype=torch.long, generator=g)
    full_y = torch.randint(0, 256, (16, 128), dtype=torch.long, generator=g)
    sl = slice(rank * 8, (rank + 1) * 8)
    ddp_model.zero_grad(set_to_none=True)
    _, loss_p, _ = ddp_model(full_x[sl], labels=full_y[sl], p_allowed=1.0)
    assert loss_p is not None
    loss_p.backward()
    if rank == 0:
        ref_g = torch.load(ROOT / "scripts" / "_tmp_ref_grad.pt", weights_only=True)
        grad_diff = float(
            (ref_g - model.encoder.patch_proj.weight.grad.detach()).abs().max().item()
        )
    else:
        grad_diff = 0.0

    # 2. Throughput benchmark (bsz=8 per rank -> 16 total, seq_len=512)
    xb = torch.randint(0, 256, (8, seq_len), dtype=torch.long)
    yb = torch.randint(0, 256, (8, seq_len), dtype=torch.long)

    # Warmup
    ddp_model.zero_grad(set_to_none=True)
    _, loss, _ = ddp_model(xb, labels=yb, p_allowed=1.0)
    assert loss is not None
    loss.backward()
    dist.barrier()

    t0 = time.perf_counter()
    for _ in range(iters):
        ddp_model.zero_grad(set_to_none=True)
        _, loss, _ = ddp_model(xb, labels=yb, p_allowed=1.0)
        assert loss is not None
        loss.backward()
    dist.barrier()
    elapsed = (time.perf_counter() - t0) / iters

    if rank == 0:
        out_q.put((float(elapsed), float(grad_diff)))
    dist.destroy_process_group()


def main() -> None:
    # Reference 1-process gradient for parity check
    torch.set_num_threads(6)
    torch.manual_seed(1234)
    cfg = NATIVE_PRESETS["native_byte_mid"]
    ref_model = TaijiNativeCognitiveBackbone(cfg)
    g = torch.Generator().manual_seed(999)
    full_x = torch.randint(0, 256, (16, 128), dtype=torch.long, generator=g)
    full_y = torch.randint(0, 256, (16, 128), dtype=torch.long, generator=g)
    _, ref_loss, _ = ref_model(full_x, labels=full_y, p_allowed=1.0)
    assert ref_loss is not None
    ref_loss.backward()
    ref_grad = ref_model.encoder.patch_proj.weight.grad.detach().clone()
    tmp_ref = ROOT / "scripts" / "_tmp_ref_grad.pt"
    torch.save(ref_grad, tmp_ref)

    seq_len = 512
    iters = 3
    total_bytes = 16 * seq_len

    # 1-proc baseline (pinned to CCD 0, 6 threads, bsz=16)
    _pin_to_ccd(0)
    xb16 = torch.randint(0, 256, (16, seq_len), dtype=torch.long)
    yb16 = torch.randint(0, 256, (16, seq_len), dtype=torch.long)
    ref_model.zero_grad(set_to_none=True)
    _, loss_w, _ = ref_model(xb16, labels=yb16, p_allowed=1.0)
    assert loss_w is not None
    loss_w.backward()
    t0 = time.perf_counter()
    for _ in range(iters):
        ref_model.zero_grad(set_to_none=True)
        _, loss_b, _ = ref_model(xb16, labels=yb16, p_allowed=1.0)
        assert loss_b is not None
        loss_b.backward()
    t_1p = (time.perf_counter() - t0) / iters
    print(
        f"  [{'1-proc CCD0 (Python, 6T, bsz=16)':34s}] step={t_1p:.3f}s  -> {total_bytes / t_1p:.1f} B/s  (baseline 1.00x)",
        flush=True,
    )

    for use_cpp, label in [(False, "2-proc Dual-CCD DDP (Python, 2x6T)")]:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_worker, args=(2, use_cpp, iters, seq_len, q), nprocs=2, join=True)
        elapsed, grad_diff = q.get()
        bps = total_bytes / elapsed
        print(
            f"  [{label:34s}] step={elapsed:.3f}s  -> {bps:.1f} B/s  (speedup={t_1p / elapsed:.2f}x, grad_diff={grad_diff:.3e})",
            flush=True,
        )
    if tmp_ref.exists():
        tmp_ref.unlink()


if __name__ == "__main__":
    main()
