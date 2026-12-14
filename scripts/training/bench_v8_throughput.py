"""Reproducible CPU/GPU throughput benchmark for Taiji V8 Stage-1 & core sub-kernels."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from taiji.v8 import TaijiEventGraphV8, V7GraphConfig, V7GrowthController


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn: Any, *, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(max(0, int(warmup))):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(max(1, int(iters))):
        fn()
    _sync(device)
    return ((time.perf_counter() - t0) * 1000.0) / float(max(1, int(iters)))


def _canonical_configs() -> dict[str, V7GraphConfig]:
    return {
        "R2_1.2M": V7GraphConfig(
            d_model=96,
            d_cog=48,
            u_per_group=24,
            rec_rank=8,
            n_serial_stages=1,
            n_expr_layers=1,
            work_buffer_cap=32,
        ),
        "R1_6.4M": V7GraphConfig(
            d_model=224,
            d_cog=96,
            u_per_group=48,
            rec_rank=8,
            n_serial_stages=1,
            n_expr_layers=2,
            work_buffer_cap=64,
        ),
    }


def _make_adamw(model: TaijiEventGraphV8, *, device: torch.device) -> torch.optim.AdamW:
    try:
        from scripts.training.train_v8_stage1 import _build_adamw_v8

        return _build_adamw_v8(model.parameters(), lr=3e-4, weight_decay=0.01, device=device)
    except ImportError:
        return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)


def _benchmark_topology(
    name: str,
    cfg: V7GraphConfig,
    *,
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
    simulate_trainer_gates: bool,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = TaijiEventGraphV8(cfg).to(device)
    if simulate_trainer_gates and hasattr(model.gates, "set_tracked_axes"):
        model.gates.set_tracked_axes(frozenset())

    n_params = model.count_parameters()
    optimizer = _make_adamw(model, device=device)
    growth_ctrl = V7GrowthController(model.event_core.n_groups)
    obs_sig = inspect.signature(growth_ctrl.observe_step)
    has_defer = "defer_sync" in obs_sig.parameters

    fwd_fn: Any = model.forward_stage1_byte_lm
    if use_compile and device.type == "cuda":
        from scripts.training.train_v8_stage1 import _Stage1CompiledLM

        compiled = _Stage1CompiledLM(model, enabled=True, mode="default")
        fwd_fn = compiled

    xb = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
    inp = xb[:, :-1]
    tgt = xb[:, 1:]

    # 1. Full training step with stage timing breakdown
    model.train()
    fwd_accum = 0.0
    bwd_accum = 0.0
    opt_accum = 0.0
    step_accum = 0.0

    def _run_train_step() -> tuple[float, float, float, float]:
        _sync(device)
        t_s0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = fwd_fn(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        _sync(device)
        t_s1 = time.perf_counter()

        loss.backward()
        model.gates.clear_pending_leaves()
        _sync(device)
        t_s2 = time.perf_counter()

        if has_defer:
            growth_ctrl.observe_step(model, loss.detach(), defer_sync=(device.type == "cuda"))
        else:
            growth_ctrl.observe_step(model, float(loss.detach().item()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _sync(device)
        t_s3 = time.perf_counter()
        return (
            (t_s1 - t_s0) * 1000.0,
            (t_s2 - t_s1) * 1000.0,
            (t_s3 - t_s2) * 1000.0,
            (t_s3 - t_s0) * 1000.0,
        )

    for _ in range(max(0, int(warmup))):
        _run_train_step()
    for _ in range(max(1, int(iters))):
        df, db, do, ds = _run_train_step()
        fwd_accum += df
        bwd_accum += db
        opt_accum += do
        step_accum += ds

    n_it = float(max(1, int(iters)))
    fwd_ms = fwd_accum / n_it
    bwd_ms = bwd_accum / n_it
    opt_ms = opt_accum / n_it
    step_ms = step_accum / n_it
    bps = float(batch_size * max(1, seq_len - 1)) / max(1e-6, step_ms / 1000.0)

    # 2. Standalone EventCore forward_sequence (fwd+bwd)
    d_m = cfg.d_model
    n_patches = (seq_len - 1 + cfg.patch_size - 1) // cfg.patch_size
    u_patch_in = torch.randn(batch_size, n_patches, d_m, device=device)

    def _run_event_core() -> None:
        model.event_core.zero_grad(set_to_none=True)
        u = u_patch_in.detach().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_all, _, _ = model.event_core.forward_sequence(u, d_active=d_m, d_ref=float(d_m))
        h_all.sum().backward()

    event_core_ms = _time_fn(_run_event_core, device=device, warmup=warmup, iters=iters)

    # 3. Standalone GatedDeltaNetRecurrence.forward_seq (fwd+bwd)
    rec = model.expr_plane.recurrence
    rec_x_in = torch.randn(batch_size, seq_len - 1, d_m, device=device)
    s0 = rec.init_batch_state(batch_size, d_m, device=device, dtype=rec_x_in.dtype)
    has_s0_flag = "s0_is_zero" in inspect.signature(rec.forward_seq).parameters

    def _run_deltanet() -> None:
        rec.zero_grad(set_to_none=True)
        x = rec_x_in.detach().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            y = rec.forward_seq(x, s0, s0_is_zero=True) if has_s0_flag else rec.forward_seq(x, s0)
        y.mean().backward()

    deltanet_ms = _time_fn(_run_deltanet, device=device, warmup=warmup, iters=iters)

    # 4. Eval / inference forward pass
    model.eval()

    @torch.inference_mode()
    def _run_eval() -> None:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_stage1_byte_lm(inp)
            _ = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))

    eval_ms = _time_fn(_run_eval, device=device, warmup=warmup, iters=iters)
    model.train()

    return {
        "name": name,
        "params": int(n_params),
        "topology": cfg.to_dict(),
        "step_ms": round(step_ms, 2),
        "fwd_ms": round(fwd_ms, 2),
        "bwd_ms": round(bwd_ms, 2),
        "opt_ms": round(opt_ms, 2),
        "bps": round(bps, 1),
        "event_core_ms": round(event_core_ms, 2),
        "deltanet_ms": round(deltanet_ms, 2),
        "eval_ms": round(eval_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Taiji V8 CPU/GPU training throughput")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--simulate-trainer-gates", action="store_true")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(int(args.threads))
    bf16_cpu_fn = getattr(torch.cpu, "is_bf16_supported", None)
    cpu_bf16_ok = bool(bf16_cpu_fn()) if callable(bf16_cpu_fn) else False
    use_bf16 = bool(args.bf16 and (device.type == "cuda" or cpu_bf16_ok))

    results: dict[str, Any] = {
        "torch_version": torch.__version__,
        "device": str(device),
        "threads": int(torch.get_num_threads()) if device.type == "cpu" else 0,
        "bf16": use_bf16,
        "compile": bool(args.compile and device.type == "cuda"),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "simulate_trainer_gates": bool(args.simulate_trainer_gates),
        "benchmarks": {},
    }

    for topo_name, cfg in _canonical_configs().items():
        res = _benchmark_topology(
            topo_name,
            cfg,
            device=device,
            use_bf16=use_bf16,
            use_compile=bool(args.compile),
            batch_size=int(args.batch_size),
            seq_len=int(args.seq_len),
            warmup=int(args.warmup),
            iters=int(args.iters),
            simulate_trainer_gates=bool(args.simulate_trainer_gates),
            seed=int(args.seed),
        )
        results["benchmarks"][topo_name] = res
        print(
            f"[v8_bench] {topo_name} params={res['params']} "
            f"step={res['step_ms']:.1f}ms (fwd={res['fwd_ms']:.1f} bwd={res['bwd_ms']:.1f} "
            f"opt={res['opt_ms']:.1f}) bps={res['bps']:.1f} "
            f"ec={res['event_core_ms']:.1f}ms dn={res['deltanet_ms']:.1f}ms eval={res['eval_ms']:.1f}ms",
            flush=True,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[v8_bench] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
