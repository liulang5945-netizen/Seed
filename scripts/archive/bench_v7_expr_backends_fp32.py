"""Controlled 300-step pure-FP32 comparison of Taiji v7 expr_plane recurrence backends."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _NonRepeatingWindowSampler,
)
from taiji.v7 import V7_PRESETS, TaijiEventGraphV7

BACKENDS: tuple[str, ...] = ("diag_real", "diag_complex", "block_gru")


def _load_strided_batches(
    data: np.memmap,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
) -> list[torch.Tensor]:
    win = seq_len + 1
    stride = max(1, (len(data) - win - 1) // max(1, n_batches * batch_size))
    out: list[torch.Tensor] = []
    for b in range(n_batches):
        starts = [
            ((b * batch_size + i) * stride) % (len(data) - win - 1) for i in range(batch_size)
        ]
        arr = np.stack([data[s : s + win] for s in starts], axis=0).astype(np.int64)
        out.append(torch.from_numpy(arr))
    return out


def _load_copy_recall_samples(
    jsonl_path: Path, *, limit: int = 40, max_len: int = 513
) -> list[tuple[torch.Tensor, int]]:
    marker = "答：".encode()
    samples: list[tuple[torch.Tensor, int]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(samples) >= limit:
                break
            row = json.loads(line)
            raw_b = str(row["text"]).encode("utf-8")[:max_len]
            pos = raw_b.find(marker)
            if pos < 0:
                continue
            ans_target_start = pos + len(marker) - 1
            if ans_target_start >= len(raw_b) - 1:
                continue
            samples.append(
                (torch.tensor(list(raw_b), dtype=torch.long).unsqueeze(0), ans_target_start)
            )
    return samples


@torch.no_grad()
def _eval_batches(
    model: TaijiEventGraphV7,
    batches: list[torch.Tensor],
    *,
    d_active: int | None = None,
    split_horizon_at: int | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    total_ce = 0.0
    first_ce = 0.0
    second_ce = 0.0
    for xb in batches:
        logits = model.forward_stage1_byte_lm(xb[:, :-1], d_active=d_active)
        targets = xb[:, 1:]
        ce_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape_as(targets)
        total_ce += float(ce_tok.mean().item())
        if split_horizon_at is not None and 0 < split_horizon_at < ce_tok.shape[1]:
            first_ce += float(ce_tok[:, :split_horizon_at].mean().item())
            second_ce += float(ce_tok[:, split_horizon_at:].mean().item())
    n = max(1, len(batches))
    ln2 = math.log(2.0)
    res: dict[str, float] = {
        "ce": total_ce / n,
        "bpb": (total_ce / n) / ln2,
    }
    if split_horizon_at is not None and first_ce > 0.0:
        f_bpb = (first_ce / n) / ln2
        s_bpb = (second_ce / n) / ln2
        res["first256_bpb"] = f_bpb
        res["second256_bpb"] = s_bpb
        res["horizon_gain_bpb"] = f_bpb - s_bpb
    model.train(was_training)
    return res


@torch.no_grad()
def _eval_copy_recall(
    model: TaijiEventGraphV7,
    samples: list[tuple[torch.Tensor, int]],
) -> float:
    was_training = model.training
    model.eval()
    total_ce = 0.0
    total_bytes = 0
    for xb, ans_start in samples:
        logits = model.forward_stage1_byte_lm(xb[:, :-1])
        targets = xb[:, 1:]
        ans_logits = logits[:, ans_start:, :]
        ans_targets = targets[:, ans_start:]
        n_tok = int(ans_targets.numel())
        if n_tok <= 0:
            continue
        ce_sum = F.cross_entropy(
            ans_logits.reshape(-1, ans_logits.shape[-1]),
            ans_targets.reshape(-1),
            reduction="sum",
        )
        total_ce += float(ce_sum.item())
        total_bytes += n_tok
    model.train(was_training)
    return (total_ce / max(1, total_bytes)) / math.log(2.0)


def _clone_shared_backbone_(
    dst: TaijiEventGraphV7,
    shared_sd: dict[str, torch.Tensor],
) -> None:
    dst_sd = dst.state_dict()
    with torch.no_grad():
        for k, v in shared_sd.items():
            if k.startswith("expr_plane.recurrence."):
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)


def _run_arm(
    backend: str,
    *,
    shared_sd: dict[str, torch.Tensor],
    train_batches: list[torch.Tensor],
    val_v9_batches: list[torch.Tensor],
    val_v7_batches: list[torch.Tensor],
    copy_samples: list[tuple[torch.Tensor, int]],
    probe_x: torch.Tensor,
    steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> dict[str, Any]:
    torch.manual_seed(100)
    cfg = replace(V7_PRESETS["v7_seed_224"], expr_recurrence=backend)  # type: ignore[arg-type]
    model = TaijiEventGraphV7(cfg, dtype=torch.float32)
    _clone_shared_backbone_(model, shared_sd)
    model.train()

    total_params = model.count_parameters()
    rec_params = sum(int(p.numel()) for p in model.expr_plane.recurrence.parameters())

    bibo_stats: dict[str, float] = {"max_abs_h": 0.0, "max_complex_mod": 0.0}
    orig_forward_seq = model.expr_plane.recurrence.forward_seq

    def _tracked_forward_seq(*f_args: Any, **f_kwargs: Any) -> torch.Tensor:
        out = orig_forward_seq(*f_args, **f_kwargs)
        if isinstance(out, torch.Tensor) and out.numel() > 0:
            t = out.detach()
            abs_max = float(t.abs().max().item())
            if abs_max > bibo_stats["max_abs_h"]:
                bibo_stats["max_abs_h"] = abs_max
            if backend == "diag_complex" and t.shape[-1] % 2 == 0:
                mod_c = float(
                    torch.sqrt(t.reshape(*t.shape[:-1], t.shape[-1] // 2, 2).pow(2).sum(dim=-1))
                    .max()
                    .item()
                )
                if mod_c > bibo_stats["max_complex_mod"]:
                    bibo_stats["max_complex_mod"] = mod_c
        return out

    model.expr_plane.recurrence.forward_seq = _tracked_forward_seq  # type: ignore[method-assign]

    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.01)

    eval_history: list[dict[str, Any]] = []
    try:
        v9_0 = _eval_batches(model, val_v9_batches)
        v7_0 = _eval_batches(model, val_v7_batches)
        eval_history.append({"step": 0, "val_v9_bpb": v9_0["bpb"], "val_v7_1_bpb": v7_0["bpb"]})

        nan_or_inf_steps = 0
        max_grad_norm = 0.0
        train_losses: list[float] = []
        total_train_bytes = 0

        t_start = time.perf_counter()
        for step_idx in range(1, steps + 1):
            lr = _compute_scheduled_lr(step_idx, steps, warmup_steps, peak_lr, min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            xb = train_batches[step_idx - 1]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_stage1_byte_lm(xb[:, :-1], observe_energies=True)
            targets = xb[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if not torch.isfinite(loss):
                nan_or_inf_steps += 1
                continue
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gnorm):
                max_grad_norm = max(max_grad_norm, gnorm)
            else:
                nan_or_inf_steps += 1
                continue
            opt.step()

            train_losses.append(float(loss.item()))
            total_train_bytes += int(targets.numel())

            if step_idx in (100, 200, steps):
                v9_m = _eval_batches(model, val_v9_batches)
                v7_m = _eval_batches(model, val_v7_batches)
                eval_history.append(
                    {
                        "step": step_idx,
                        "val_v9_bpb": v9_m["bpb"],
                        "val_v7_1_bpb": v7_m["bpb"],
                        "train_bpb": float(loss.item()) / math.log(2.0),
                    }
                )
                print(
                    f"[{backend:12s}] step={step_idx:3d}/{steps} "
                    f"train_bpb={float(loss.item()) / math.log(2.0):.4f} "
                    f"val_v9_bpb={v9_m['bpb']:.4f} val_v7_1_bpb={v7_m['bpb']:.4f}",
                    flush=True,
                )

        train_elapsed_s = time.perf_counter() - t_start

        v9_final = _eval_batches(model, val_v9_batches, split_horizon_at=256)
        v7_final = _eval_batches(model, val_v7_batches)
        v9_d128 = _eval_batches(model, val_v9_batches, d_active=128)
        copy_bpb = _eval_copy_recall(model, copy_samples)
        rho_128 = float(model.energy_tracker.get_ratio(128, model.cfg.d_model))
    finally:
        model.expr_plane.recurrence.forward_seq = orig_forward_seq  # type: ignore[method-assign]

    with torch.no_grad():
        model.eval()
        pre_g = model.forward_stage1_byte_lm(probe_x)
        model.grow_bus_dim_neutral_(32, seed=99)
        post_g = model.forward_stage1_byte_lm(probe_x)
        grow_bus_drift = float((pre_g - post_g).abs().max().item())
        grow_bus_drift_rel = grow_bus_drift / max(1.0, float(pre_g.abs().max().item()))

    return {
        "backend": backend,
        "total_params": total_params,
        "recurrence_params": rec_params,
        "steps": steps,
        "train_elapsed_s": train_elapsed_s,
        "mean_step_ms": (train_elapsed_s / max(1, steps)) * 1000.0,
        "train_bps": float(total_train_bytes) / max(1e-6, train_elapsed_s),
        "final_train_bpb_last20": (sum(train_losses[-20:]) / max(1, len(train_losses[-20:])))
        / math.log(2.0),
        "val_v9_bpb": v9_final["bpb"],
        "val_v7_1_bpb": v7_final["bpb"],
        "val_v9_first256_bpb": v9_final["first256_bpb"],
        "val_v9_second256_bpb": v9_final["second256_bpb"],
        "horizon_gain_bpb": v9_final["horizon_gain_bpb"],
        "copy_recall_bpb": copy_bpb,
        "val_v9_d128_bpb": v9_d128["bpb"],
        "prefix_gap_128_vs_224_bpb": v9_d128["bpb"] - v9_final["bpb"],
        "tracked_rho_128": rho_128,
        "nan_or_inf_steps": nan_or_inf_steps,
        "max_grad_norm": max_grad_norm,
        "max_abs_h": bibo_stats["max_abs_h"],
        "max_complex_mod": bibo_stats["max_complex_mod"] if backend == "diag_complex" else None,
        "grow_bus_dim_drift": grow_bus_drift,
        "grow_bus_dim_drift_rel": grow_bus_drift_rel,
        "eval_history": eval_history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled 300-step pure-FP32 benchmark of V7 expr_plane backends."
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=str, default="data/v7_expr_backend_bench")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = np.memmap(
        "data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin", dtype=np.uint16, mode="r"
    )
    val_v9 = np.memmap(
        "data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin", dtype=np.uint16, mode="r"
    )
    val_v7 = np.memmap("data/colab_l4_bundle_v9/val_v7_1_clean.bin", dtype=np.uint16, mode="r")

    sampler = _NonRepeatingWindowSampler(len(train_data), args.seq_len + 1, seed=20261210)
    cpu_dev = torch.device("cpu")
    train_batches = [
        sampler.sample_batch(train_data, args.batch_size, cpu_dev) for _ in range(args.steps)
    ]
    val_v9_batches = _load_strided_batches(
        val_v9, n_batches=16, batch_size=args.batch_size, seq_len=args.seq_len
    )
    val_v7_batches = _load_strided_batches(
        val_v7, n_batches=8, batch_size=args.batch_size, seq_len=args.seq_len
    )
    copy_samples = _load_copy_recall_samples(
        Path("data/colab_l4_bundle_v9/val_copy_recall.jsonl"),
        limit=40,
        max_len=args.seq_len + 1,
    )

    torch.manual_seed(42)
    template = TaijiEventGraphV7(V7_PRESETS["v7_seed_224"], dtype=torch.float32)
    shared_sd = copy.deepcopy({k: v.detach().clone() for k, v in template.state_dict().items()})
    del template

    torch.manual_seed(777)
    probe_x = torch.randint(0, 256, (2, 64), dtype=torch.long)

    print(
        f"[bench_v7_expr_fp32] preset=v7_seed_224 steps={args.steps} "
        f"batch={args.batch_size}x{args.seq_len} copy_samples={len(copy_samples)}",
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    for bk in BACKENDS:
        results[bk] = _run_arm(
            bk,
            shared_sd=shared_sd,
            train_batches=train_batches,
            val_v9_batches=val_v9_batches,
            val_v7_batches=val_v7_batches,
            copy_samples=copy_samples,
            probe_x=probe_x,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
        )

    gru_bps = max(1e-6, float(results["block_gru"]["train_bps"]))
    for bk in BACKENDS:
        results[bk]["speedup_vs_block_gru"] = float(results[bk]["train_bps"]) / gru_bps

    payload = {
        "preset": "v7_seed_224",
        "dtype": "float32",
        "device": "cpu",
        "torch_threads": int(torch.get_num_threads()),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "copy_samples": len(copy_samples),
        "arms": results,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Taiji v7 Pure-FP32 expr_plane Backend Comparison ===")
    print(
        f"{'backend':12s} {'params':>8s} {'val_v9':>8s} {'val_v7.1':>8s} "
        f"{'256->512':>9s} {'copy_bpb':>9s} {'d128_bpb':>9s} "
        f"{'bps':>8s} {'ms/step':>8s} {'speedup':>8s} {'max|h/z|':>9s} {'grow_drift':>10s}"
    )
    for bk in BACKENDS:
        r = results[bk]
        max_hz = r["max_complex_mod"] if r["max_complex_mod"] is not None else r["max_abs_h"]
        print(
            f"{bk:12s} {r['total_params']:8d} {r['val_v9_bpb']:8.4f} {r['val_v7_1_bpb']:8.4f} "
            f"{r['horizon_gain_bpb']:+9.4f} {r['copy_recall_bpb']:9.4f} {r['val_v9_d128_bpb']:9.4f} "
            f"{r['train_bps']:8.1f} {r['mean_step_ms']:8.1f} {r['speedup_vs_block_gru']:7.2f}x "
            f"{max_hz:9.5f} {r['grow_bus_dim_drift']:10.2e}"
        )
    print(f"\nReport written to: {report_path}")


if __name__ == "__main__":
    main()
