"""Benchmark corpus-direct compact V8 seed vs matched random init on real Chinese UTF-8 bytes."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _NonRepeatingWindowSampler,
    _split_val_memmap,
)
from taiji.v8 import (
    TaijiEventGraphV8,
    V7GraphConfig,
    V8AnalyticSeedConfig,
    V8CorpusTopologySpec,
    build_v8_corpus_seed_model,
    measure_v8_seed_health,
)
from taiji.v8.analytic_seed import _extract_scan_windows


def _deterministic_val_batches(
    val_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
) -> list[torch.Tensor]:
    stride = max(1, (len(val_data) - seq_len - 1) // max(1, n_batches * batch_size))
    out: list[torch.Tensor] = []
    for b_idx in range(n_batches):
        starts = [
            ((b_idx * batch_size + i) * stride) % max(1, len(val_data) - seq_len - 1)
            for i in range(batch_size)
        ]
        arr = np.stack([val_data[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
        out.append(torch.from_numpy(arr))
    return out


@torch.no_grad()
def _eval_r1_loss(
    model: TaijiEventGraphV8,
    batches: list[torch.Tensor],
    *,
    d_active: int | None = None,
) -> dict[str, float]:
    was_tr = model.training
    model.eval()
    dev = model.device
    nll = 0.0
    tok = 0
    for xb_cpu in batches:
        xb = xb_cpu.to(device=dev, dtype=torch.long)
        logits = model.forward_stage1_byte_lm(xb[:, :-1], d_active=d_active)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1), reduction="sum"
        )
        nll += float(loss.item())
        tok += int(xb[:, 1:].numel())
    model.train(was_tr)
    mean_loss = nll / float(max(1, tok))
    return {
        "val_loss": round(mean_loss, 5),
        "val_bpb": round(mean_loss / math.log(2.0), 5),
    }


def _train_short_arm(
    name: str,
    model: TaijiEventGraphV8,
    train_batches: list[torch.Tensor],
    fast_val_batches: list[torch.Tensor],
    r1_batches: list[torch.Tensor],
    *,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    eval_every: int,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_batches)
    trajectory: list[dict[str, Any]] = []

    h0 = measure_v8_seed_health(model, fast_val_batches)
    r1_0 = _eval_r1_loss(model, r1_batches)
    trajectory.append(
        {
            "step": 0,
            "elapsed_s": 0.0,
            "fast_val_loss": h0["val_loss"],
            "fast_val_bpb": h0["val_bpb"],
            "mean_tanh_prime_z": h0["mean_tanh_prime_z"],
            "mean_tanh_prime_cand": h0["mean_tanh_prime_cand"],
            "mean_abs_cos_R": h0["mean_abs_cos_R"],
            "deltanet_tanh_prime_v": h0["deltanet_tanh_prime_v"],
        }
    )

    t0 = time.perf_counter()
    model.train()
    for step_idx, batch in enumerate(train_batches, start=1):
        cur_lr = _compute_scheduled_lr(step_idx, total_steps, warmup_steps, lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_stage1_byte_lm(inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step_idx % eval_every == 0 or step_idx == total_steps:
            elapsed = time.perf_counter() - t0
            h_cur = measure_v8_seed_health(model, fast_val_batches)
            rec = {
                "step": step_idx,
                "elapsed_s": round(elapsed, 2),
                "train_loss": round(float(loss.item()), 5),
                "fast_val_loss": h_cur["val_loss"],
                "fast_val_bpb": h_cur["val_bpb"],
                "mean_tanh_prime_z": h_cur["mean_tanh_prime_z"],
                "mean_tanh_prime_cand": h_cur["mean_tanh_prime_cand"],
                "mean_abs_cos_R": h_cur["mean_abs_cos_R"],
                "deltanet_tanh_prime_v": h_cur["deltanet_tanh_prime_v"],
            }
            trajectory.append(rec)
            print(
                f"[bench_zh:{name}] step={step_idx}/{total_steps} "
                f"fast_val={rec['fast_val_loss']:.4f} (bpb={rec['fast_val_bpb']:.4f}) "
                f"tanh'_z={rec['mean_tanh_prime_z']:.3f} "
                f"tanh'_cand={rec['mean_tanh_prime_cand']:.3f} "
                f"|cosR|={rec['mean_abs_cos_R']:.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    r1_end = _eval_r1_loss(model, r1_batches)
    return {
        "arm": name,
        "params": model.count_parameters(),
        "group_units": list(model.event_core.u_counts),
        "r1_step0": r1_0,
        "r1_end": r1_end,
        "trajectory": trajectory,
    }


def _build_arm_model(
    arm_kind: str,
    graph_cfg: V7GraphConfig,
    train_data: np.memmap,
    seed_cfg: V8AnalyticSeedConfig,
    topo_spec: V8CorpusTopologySpec,
    *,
    init_seed: int,
) -> tuple[TaijiEventGraphV8, dict[str, Any] | None]:
    if arm_kind == "corpus_seed":
        return build_v8_corpus_seed_model(
            train_data, seed_cfg=seed_cfg, topo_spec=topo_spec, dtype=torch.float32
        )
    torch.manual_seed(init_seed)
    model = TaijiEventGraphV8(graph_cfg, dtype=torch.float32)
    return model, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark corpus-direct compact V8 seed on real Chinese UTF-8 corpus"
    )
    parser.add_argument(
        "--train-bin", type=Path, default=Path("data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin")
    )
    parser.add_argument(
        "--val-bin", type=Path, default=Path("data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin")
    )
    parser.add_argument(
        "--out-json", type=Path, default=Path("data/v8_analytic_seed_bench/report.json")
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--train-seq-len", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    val_select, _ = _split_val_memmap(val_data, 512)

    r1_batches = _deterministic_val_batches(val_select, n_batches=12, batch_size=32, seq_len=512)
    fast_val_batches = _deterministic_val_batches(
        val_select,
        n_batches=8,
        batch_size=args.train_batch_size,
        seq_len=args.train_seq_len,
    )

    seed_cfg = V8AnalyticSeedConfig(seed=20261213)
    topo_spec = V8CorpusTopologySpec()
    seeded_probe, corpus_rep = build_v8_corpus_seed_model(
        train_data, seed_cfg=seed_cfg, topo_spec=topo_spec, dtype=torch.float32
    )
    derived_cfg = seeded_probe.cfg
    d_sub = max(
        derived_cfg.head_dim,
        ((derived_cfg.d_model // 2) // derived_cfg.head_dim) * derived_cfg.head_dim,
    )
    print(
        f"[corpus_topo] params={seeded_probe.count_parameters():,} d_model={derived_cfg.d_model} "
        f"d_cog={derived_cfg.d_cog} units={seeded_probe.event_core.u_counts} "
        f"rec_rank={seeded_probe.event_core.r_counts} byte_emb={derived_cfg.byte_emb_dim} "
        f"mem={derived_cfg.mem_k} wb={derived_cfg.work_buffer_cap} "
        f"head_lags={corpus_rep['expr_plane']['head_lags']}",
        flush=True,
    )

    # Empirical unigram & bigram log-prior bounds on exact R1 val_select
    stat_win = _extract_scan_windows(
        train_data,
        vocab_size=derived_cfg.vocab_size,
        min_len=8,
        window_len=seed_cfg.window_len,
        max_windows=min(
            max(1, len(train_data) // (seed_cfg.window_len + 1)),
            max(seed_cfg.max_windows, seed_cfg.scan_bytes // seed_cfg.window_len),
        ),
    )
    v_sz = derived_cfg.vocab_size
    uni_counts = np.bincount(stat_win.reshape(-1), minlength=v_sz).astype(np.float64)
    p_uni = (uni_counts + seed_cfg.unigram_alpha / v_sz) / (
        uni_counts.sum() + seed_cfg.unigram_alpha
    )
    pair_idx = stat_win[:, :-1].reshape(-1) * v_sz + stat_win[:, 1:].reshape(-1)
    bi_counts = np.bincount(pair_idx, minlength=v_sz * v_sz).reshape(v_sz, v_sz).astype(np.float64)
    p_bi = (bi_counts + seed_cfg.ngram_alpha * p_uni[None, :]) / (
        bi_counts.sum(axis=1, keepdims=True) + seed_cfg.ngram_alpha
    )
    vx = torch.cat([b[:, :-1] for b in r1_batches], dim=0).numpy().reshape(-1)
    vy = torch.cat([b[:, 1:] for b in r1_batches], dim=0).numpy().reshape(-1)
    emp_uni_ce = float(-np.log(np.maximum(p_uni[vy], 1e-12)).mean())
    emp_bi_ce = float(-np.log(np.maximum(p_bi[vx, vy], 1e-12)).mean())
    empirical_bounds = {
        "unigram_val_loss": round(emp_uni_ce, 5),
        "unigram_val_bpb": round(emp_uni_ce / math.log(2.0), 5),
        "bigram_val_loss": round(emp_bi_ce, 5),
        "bigram_val_bpb": round(emp_bi_ce / math.log(2.0), 5),
    }
    print(
        f"[empirical] unigram_val={emp_uni_ce:.4f} (bpb={empirical_bounds['unigram_val_bpb']:.4f}) | "
        f"bigram_val={emp_bi_ce:.4f} (bpb={empirical_bounds['bigram_val_bpb']:.4f})",
        flush=True,
    )

    log_p_uni = torch.from_numpy(np.log(np.maximum(p_uni, 1e-12))).float()
    log_p_uni = log_p_uni - log_p_uni.mean()

    step0_specs: list[tuple[str, str]] = [
        ("random_corpus_topo", "random"),
        ("unigram_corpus_topo", "unigram"),
        ("corpus_seed", "corpus_seed"),
    ]
    step0_results: dict[str, Any] = {}
    core_ablation: dict[str, Any] = {}
    half_key = f"half_width_d{d_sub}"
    for arm_name, kind in step0_specs:
        build_rep: dict[str, Any] | None
        if kind == "corpus_seed":
            model, build_rep = seeded_probe, corpus_rep
        else:
            model, build_rep = _build_arm_model(
                kind, derived_cfg, train_data, seed_cfg, topo_spec, init_seed=args.seed
            )
            if kind == "unigram":
                with torch.no_grad():
                    assert model.expr_plane.expr_lm_head.bias is not None
                    model.expr_plane.expr_lm_head.bias.data.copy_(log_p_uni)
        r1_health = measure_v8_seed_health(model, r1_batches)
        half_w = _eval_r1_loss(model, r1_batches, d_active=d_sub)
        entry: dict[str, Any] = {
            "r1_health": r1_health,
            half_key: half_w,
        }
        if build_rep is not None:
            entry["build_report"] = {
                k: build_rep[k]
                for k in (
                    "schema",
                    "elapsed_s",
                    "stat_tokens",
                    "text_organ",
                    "event_core",
                    "expr_plane",
                    "params",
                )
                if k in build_rep
            }
        step0_results[arm_name] = entry
        if arm_name == "corpus_seed":
            with torch.no_grad():
                w_bak = model.text_organ.to_event.weight.detach().clone()
                b_bak = (
                    model.text_organ.to_event.bias.detach().clone()
                    if model.text_organ.to_event.bias is not None
                    else None
                )
                try:
                    model.text_organ.to_event.weight.data.zero_()
                    if model.text_organ.to_event.bias is not None:
                        model.text_organ.to_event.bias.data.zero_()
                    abl_r1 = _eval_r1_loss(model, r1_batches)
                finally:
                    model.text_organ.to_event.weight.data.copy_(w_bak)
                    if model.text_organ.to_event.bias is not None and b_bak is not None:
                        model.text_organ.to_event.bias.data.copy_(b_bak)
            core_ablation = {
                "arm": "corpus_seed",
                "intact_r1_val_loss": r1_health["val_loss"],
                "no_organ_bus_r1_val_loss": abl_r1["val_loss"],
                "organ_bus_gain": round(
                    float(abl_r1["val_loss"]) - float(r1_health["val_loss"]), 5
                ),
            }
            print(
                f"[ablation:corpus_seed] intact={core_ablation['intact_r1_val_loss']:.4f} "
                f"no_organ_bus={core_ablation['no_organ_bus_r1_val_loss']:.4f} "
                f"gain={core_ablation['organ_bus_gain']:+.4f}",
                flush=True,
            )
        print(
            f"[step0:{arm_name}] params={r1_health['params']:,} r1_val={r1_health['val_loss']:.4f} "
            f"r1_bpb={r1_health['val_bpb']:.4f} d{d_sub}_val={half_w['val_loss']:.4f} "
            f"tanh'_z={r1_health['mean_tanh_prime_z']:.3f} "
            f"tanh'_cand={r1_health['mean_tanh_prime_cand']:.3f} "
            f"|cosR|={r1_health['mean_abs_cos_R']:.5f} "
            f"build={build_rep['elapsed_s'] if build_rep else 0.0:.2f}s",
            flush=True,
        )

    # Part 2: Short-horizon AdamW trajectory on identical pre-sampled training batches
    sampler = _NonRepeatingWindowSampler(len(train_data), args.train_seq_len, seed=args.seed)
    train_batches = [
        sampler.sample_batch(train_data, args.train_batch_size, torch.device("cpu"))
        for _ in range(args.train_steps)
    ]

    arm_configs = [
        ("random_corpus_topo", "random"),
        ("corpus_seed", "corpus_seed"),
    ]
    adamw_results: dict[str, Any] = {}
    for arm_name, kind in arm_configs:
        model, _ = _build_arm_model(
            kind, derived_cfg, train_data, seed_cfg, topo_spec, init_seed=args.seed
        )
        adamw_results[arm_name] = _train_short_arm(
            arm_name,
            model,
            train_batches,
            fast_val_batches,
            r1_batches,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            eval_every=args.eval_every,
        )

    payload = {
        "schema": "taiji-v8-corpus-seed-bench-zh-v2",
        "config": {
            "train_bin": str(args.train_bin),
            "val_bin": str(args.val_bin),
            "threads": args.threads,
            "train_steps": args.train_steps,
            "train_batch_size": args.train_batch_size,
            "train_seq_len": args.train_seq_len,
            "eval_every": args.eval_every,
            "lr": args.lr,
            "warmup_steps": args.warmup_steps,
            "seed_cfg": dataclasses.asdict(seed_cfg),
            "topo_spec": dataclasses.asdict(topo_spec),
        },
        "corpus_derived_topology": derived_cfg.to_dict(),
        "derivation": corpus_rep["derivation"],
        "corpus_spectrum": corpus_rep["corpus_spectrum"],
        "empirical_bounds": empirical_bounds,
        "core_ablation": core_ablation,
        "step0": step0_results,
        "adamw_comparison": adamw_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench_zh] Report saved to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
