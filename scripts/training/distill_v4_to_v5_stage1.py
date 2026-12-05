"""Stage-1 Language Distillation & Pretraining (`v4` teacher -> `v5` student).

Supports both local CPU warmstart distillation and Colab L4 CUDA BF16 continuation.
Strictly distills ONLY byte output logits (with linear annealing `alpha -> 0`) plus
optional UTF-8 byte-organ warmstart; NEVER aligns hidden states `H`, `M_E`, or `W`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from taiji.event_graph_v5 import (
    V5_PRESETS,
    TaijiEventGraphV5,
    annealed_distill_alpha,
    compute_stage1_annealed_byte_distill_loss,
)
from taiji.native_cognitive_backbone import TaijiNativeCognitiveBackbone
from taiji.native_runtime import _load_backbone_from_training_checkpoint
from taiji.v5_pressure_growth import PressureGrowthConfig, V5PressureGrowthController


def _load_v4_teacher(
    ckpt_path: Path, device: torch.device
) -> tuple[TaijiNativeCognitiveBackbone, dict[str, Any]]:
    model, _ = _load_backbone_from_training_checkpoint(ckpt_path, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dict(model.state_dict())


def _sample_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    arr = np.stack([data[int(s) : int(s) + seq_len] for s in starts], axis=0).astype(np.int64)
    return torch.from_numpy(arr).to(device=device, dtype=torch.long)


@torch.no_grad()
def _eval_val(
    model: TaijiEventGraphV5,
    val_data: np.memmap,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    stride = max(1, (len(val_data) - seq_len - 1) // max(1, n_batches * batch_size))
    count = 0
    for b in range(n_batches):
        starts = [
            ((b * batch_size + i) * stride) % (len(val_data) - seq_len - 1)
            for i in range(batch_size)
        ]
        arr = np.stack([val_data[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
        xb = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_stage1_byte_lm(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        total_loss += float(loss.item())
        count += 1
    model.train()
    mean_loss = total_loss / max(1, count)
    return mean_loss, mean_loss / math.log(2.0)


def _rebuild_adamw_preserving_state(
    old_optimizer: torch.optim.Optimizer,
    old_named_params: list[tuple[str, torch.nn.Parameter]],
    model: TaijiEventGraphV5,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Rebuild AdamW after neutral growth while preserving moments for existing weights."""
    old_state_by_name: dict[str, dict[str, Any]] = {}
    for name, old_p in old_named_params:
        st = old_optimizer.state.get(old_p)
        if st:
            old_state_by_name[name] = st

    new_optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for name, new_p in model.named_parameters():
        old_st = old_state_by_name.get(name)
        if not old_st:
            continue
        is_gru_3gate = any(tag in name for tag in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
        new_st: dict[str, Any] = {}
        for k, v in old_st.items():
            if not isinstance(v, torch.Tensor):
                new_st[k] = v
            elif v.ndim == 0 or v.shape == new_p.shape:
                new_st[k] = v.clone()
            elif (
                v.ndim == new_p.ndim
                and all(o <= n for o, n in zip(v.shape, new_p.shape, strict=True))
                and is_gru_3gate
                and v.shape[0] % 3 == 0
                and new_p.shape[0] % 3 == 0
            ):
                c_old, c_new = v.shape[0] // 3, new_p.shape[0] // 3
                buf = torch.zeros_like(new_p, dtype=v.dtype)
                rest_slices = tuple(slice(0, o) for o in v.shape[1:])
                for gate_idx in range(3):
                    dst = (slice(gate_idx * c_new, gate_idx * c_new + c_old),) + rest_slices
                    src = (slice(gate_idx * c_old, (gate_idx + 1) * c_old),) + rest_slices
                    buf[dst] = v[src]
                new_st[k] = buf
            elif v.ndim == new_p.ndim and all(
                o <= n for o, n in zip(v.shape, new_p.shape, strict=True)
            ):
                buf = torch.zeros_like(new_p, dtype=v.dtype)
                slices = tuple(slice(0, o) for o in v.shape)
                buf[slices] = v
                new_st[k] = buf
            else:
                new_st = {}
                break
        if new_st:
            new_optimizer.state[new_p] = new_st
    return new_optimizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 v4->v5 annealed byte distillation & pretraining"
    )
    parser.add_argument("--preset", choices=sorted(V5_PRESETS.keys()), default="v5_base")
    parser.add_argument(
        "--teacher-ckpt", type=Path, default=Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    )
    parser.add_argument(
        "--train-bin", type=Path, default=Path("data/colab_l4_bundle/train_v7_1_clean.bin")
    )
    parser.add_argument(
        "--val-bin", type=Path, default=Path("data/colab_l4_bundle/val_v7_1_clean.bin")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/v5_stage1_distill"))
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--total-anneal-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha-start", type=float, default=0.5)
    parser.add_argument("--anneal-end-frac", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--no-auto-grow", action="store_true")
    parser.add_argument("--grow-window", type=int, default=8)
    parser.add_argument("--grow-patience", type=int, default=None)
    parser.add_argument("--grow-cooldown", type=int, default=6)
    parser.add_argument("--grow-min-gain", type=float, default=3e-4)
    parser.add_argument("--grow-min-units", type=int, default=4)
    parser.add_argument("--grow-max-units", type=int, default=32)
    parser.add_argument("--grow-unit-align", type=int, default=4)
    parser.add_argument("--grow-pressure-threshold", type=float, default=0.55)
    parser.add_argument("--grow-min-unit-util", type=float, default=0.85)
    parser.add_argument("--grow-delta-units", type=int, default=None)
    parser.add_argument("--grow-max-params", type=int, default=36000000)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    use_bf16 = bool(args.bf16 and (device.type == "cuda" or torch.cpu.is_bf16_supported()))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

    teacher: TaijiNativeCognitiveBackbone | None = None
    teacher_sd: dict[str, Any] = {}
    if args.alpha_start > 0.0 and args.teacher_ckpt.is_file():
        teacher, teacher_sd = _load_v4_teacher(args.teacher_ckpt, device)

    start_step = 0
    best_val = float("inf")
    resumed_ck: dict[str, Any] | None = None
    if args.resume is not None and args.resume.is_file():
        resumed_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = TaijiEventGraphV5.from_capsule(resumed_ck["capsule"], device=device)
        start_step = int(resumed_ck.get("opt_step", 0))
        warmstart_info: dict[str, Any] = {"resumed_from": str(args.resume)}
    else:
        model = TaijiEventGraphV5(V5_PRESETS[args.preset], dtype=torch.float32).to(device)
        warmstart_info = (
            model.text_organ.warmstart_from_v4_state_dict_(teacher_sd)
            if teacher_sd
            else {"copied_keys": [], "copied_count": 0}
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resumed_ck is not None:
        ck_opt = resumed_ck.get("optimizer_state_dict")
        if isinstance(ck_opt, dict):
            try:
                optimizer.load_state_dict(ck_opt)
            except ValueError:
                print(
                    "[v5_stage1] optimizer state skipped due to neutral module expansion; fresh AdamW initialized",
                    flush=True,
                )

    if resumed_ck is not None:
        init_val_loss, init_val_bpb = _eval_val(
            model,
            val_data,
            n_batches=args.val_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            use_bf16=use_bf16,
        )
        best_val = init_val_loss
        print(
            f"[v5_stage1] resume_baseline step={start_step} "
            f"val={init_val_loss:.4f} bpb={init_val_bpb:.4f} "
            f"(protocol={args.val_batches}x{args.batch_size}x{args.seq_len})",
            flush=True,
        )

    print(
        f"[v5_stage1] start device={device} bf16={use_bf16} preset={args.preset} "
        f"params={model.count_parameters()} start_step={start_step} target_steps={args.steps} "
        f"warmstart={warmstart_info}",
        flush=True,
    )

    metrics_path = args.out_dir / "metrics.jsonl"
    growth_receipts_path = args.out_dir / "growth_receipts.jsonl"
    t0 = time.perf_counter()
    bytes_done = 0
    grow_window = (
        int(args.grow_patience) if args.grow_patience is not None else int(args.grow_window)
    )
    grow_cfg = PressureGrowthConfig(
        window_size=max(4, grow_window),
        cooldown_evals=max(1, int(args.grow_cooldown)),
        min_val_slope=float(args.grow_min_gain),
        min_units_per_group=max(1, int(args.grow_min_units)),
        max_units_per_group=max(int(args.grow_min_units), int(args.grow_max_units)),
        unit_align=max(1, int(args.grow_unit_align)),
        pressure_threshold=float(args.grow_pressure_threshold),
        min_unit_util=float(args.grow_min_unit_util),
        max_params=int(args.grow_max_params),
    )
    growth_ctrl = V5PressureGrowthController(model.cfg.n_groups, grow_cfg)

    for local_idx in range(1, args.steps + 1):
        step = start_step + local_idx
        if args.warmup_steps > 0 and local_idx <= args.warmup_steps:
            cur_lr = args.lr * (local_idx / float(args.warmup_steps))
        else:
            prog = min(
                1.0,
                max(
                    0.0,
                    (local_idx - args.warmup_steps)
                    / max(1.0, float(args.steps - args.warmup_steps)),
                ),
            )
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        alpha = annealed_distill_alpha(
            step,
            args.total_anneal_steps,
            alpha_start=args.alpha_start,
            anneal_end_frac=args.anneal_end_frac,
        )
        xb = _sample_batch(train_data, args.batch_size, args.seq_len, rng, device)
        inp = xb[:, :-1]
        tgt = xb[:, 1:]

        teacher_logits: torch.Tensor | None = None
        if teacher is not None and alpha > 0.0:
            with (
                torch.no_grad(),
                torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16),
            ):
                t_out, _, _ = teacher(inp, use_batched_fast_path=True)
                teacher_logits = t_out.detach()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            v5_logits = model.forward_stage1_byte_lm(inp)
            losses = compute_stage1_annealed_byte_distill_loss(
                v5_logits,
                tgt,
                teacher_logits,
                alpha=alpha,
                temperature=args.temperature,
            )
        losses["loss"].backward()
        if not args.no_auto_grow:
            growth_ctrl.observe_step(model, float(losses["ce_loss"].item()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bytes_done += int(inp.numel())
        if local_idx == 1 or local_idx % args.eval_every == 0 or local_idx == args.steps:
            elapsed = max(1e-6, time.perf_counter() - t0)
            bps = bytes_done / elapsed
            val_loss, val_bpb = _eval_val(
                model,
                val_data,
                n_batches=args.val_batches,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                device=device,
                use_bf16=use_bf16,
            )
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "bps": round(bps, 1),
                "alpha": round(alpha, 4),
                "train_loss": round(float(losses["loss"].item()), 4),
                "ce_loss": round(float(losses["ce_loss"].item()), 4),
                "kl_loss": round(float(losses["kl_loss"].item()), 4),
                "val_loss": round(val_loss, 4),
                "val_bpb": round(val_bpb, 4),
            }
            print(
                f"[v5_stage1] step={step} bps={bps:.1f} elapsed={elapsed:.1f}s "
                f"lr={cur_lr:.2e} ce={rec['ce_loss']:.4f} kl={rec['kl_loss']:.4f} "
                f"val={val_loss:.4f} bpb={val_bpb:.4f} alpha={alpha:.3f}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ckpt_payload = {
                "schema": "taiji-v5-stage1-checkpoint-v1",
                "identity": "v5-warmstart-from-v4" if args.alpha_start > 0.0 else "v5-from-scratch",
                "preset": args.preset,
                "opt_step": step,
                "val_loss": val_loss,
                "val_bpb": val_bpb,
                "best_val_loss": min(best_val, val_loss),
                "distill_meta": {
                    "teacher_ckpt": str(args.teacher_ckpt) if teacher is not None else None,
                    "alpha_start": args.alpha_start,
                    "anneal_end_frac": args.anneal_end_frac,
                    "temperature": args.temperature,
                    "warmstart": warmstart_info,
                },
                "capsule": model.export_capsule(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(ckpt_payload, args.out_dir / "latest_v5.pt")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt_payload, args.out_dir / "best_v5.pt")

            # Noise-immune trend + per-group demand-driven double-neutral v5 growth
            if not args.no_auto_grow and local_idx > 1:
                decision = growth_ctrl.evaluate_and_plan(
                    model,
                    val_loss=val_loss,
                    cur_lr=cur_lr,
                    peak_lr=args.lr,
                    fallback_train_ce=float(losses["ce_loss"].item()),
                )
                if decision.should_grow and decision.deltas:
                    before_p = model.count_parameters()
                    old_named_params = list(model.named_parameters())
                    evs = [
                        model.grow_units_v5_neutral_(g_i, k_new, seed=args.seed + step + g_i)
                        for g_i, k_new in sorted(decision.deltas.items())
                        if k_new > 0
                    ]
                    after_p = model.count_parameters()
                    optimizer = _rebuild_adamw_preserving_state(
                        optimizer,
                        old_named_params,
                        model,
                        lr=cur_lr,
                        weight_decay=args.weight_decay,
                    )
                    growth_ctrl.record_growth_applied(decision.deltas)
                    g_rec = {
                        "step": step,
                        "val_loss": round(val_loss, 4),
                        "val_bpb": round(val_bpb, 4),
                        "before_params": before_p,
                        "after_params": after_p,
                        "deltas_by_group": {
                            str(k): int(v) for k, v in sorted(decision.deltas.items())
                        },
                        "group_pressures": {
                            str(k): round(v, 4) for k, v in sorted(decision.group_pressures.items())
                        },
                        "group_utils": {
                            str(k): round(v, 4) for k, v in sorted(decision.group_utils.items())
                        },
                        "val_slope": round(decision.val_slope, 6),
                        "val_t_stat": round(decision.val_t_stat, 3),
                        "val_residual_std": round(decision.val_residual_std, 5),
                        "train_slope": round(decision.train_slope, 6),
                        "train_t_stat": round(decision.train_t_stat, 3),
                        "events": len(evs),
                    }
                    print(
                        f"[v5_stage1] PRESSURE_GROWTH step={step} params={before_p}->{after_p} "
                        f"deltas={decision.deltas} val_t={decision.val_t_stat:.2f} "
                        f"train_t={decision.train_t_stat:.2f} (demand-driven, zero-perturbation)",
                        flush=True,
                    )
                    with growth_receipts_path.open("a", encoding="utf-8") as gh:
                        gh.write(json.dumps(g_rec, ensure_ascii=False) + "\n")

            if args.sync_dir is not None:
                args.sync_dir.mkdir(parents=True, exist_ok=True)
                for fname in (
                    "latest_v5.pt",
                    "best_v5.pt",
                    "metrics.jsonl",
                    "growth_receipts.jsonl",
                ):
                    src_f = args.out_dir / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, args.sync_dir / fname)


if __name__ == "__main__":
    main()
