"""Fair pure-FP32 upper-bound showdown of Taiji v7 expr_plane backends.

Part A: 600-step real uint16 curriculum LM comparison on `v7_seed_224` across
        `diag_complex`, full-input-mixing `block_gru`, and chunked-WY `gated_deltanet`.
Part B: Direct formal expressivity ceiling probes (1L + 2L residual stack, pure FP32 CPU):
        1. `s3_tracking_1L` / `s3_tracking_2L`: Non-Abelian `S_3` group state tracking (len=48, 6 classes).
        2. `bracket_stack_1L`: Multi-type bracket depth + top (`() [] {}`, len=64, 22 classes).
        3. `mqar_overwrite_2L`: `8 keys x 8 values` associative recall with overwrites (len=52, 8 classes).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _NonRepeatingWindowSampler,
)
from taiji.v7 import (
    V7_PRESETS,
    BlockMatryoshkaGRURecurrence,
    CausalDepthwiseConv1d,
    GatedDeltaNetRecurrence,
    ParallelDiagComplexRecurrence,
    TaijiEventGraphV7,
    V7ExprBlock,
)

BACKENDS: tuple[str, ...] = ("diag_complex", "block_gru", "gated_deltanet")

# Exact S_3 Cayley multiplication table for permutations of (0, 1, 2)
_S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
)
_S3_INDEX: dict[tuple[int, int, int], int] = {p: i for i, p in enumerate(_S3_PERMS)}
S3_MUL: list[list[int]] = [
    [_S3_INDEX[tuple(a[b[k]] for k in range(3))] for b in _S3_PERMS]  # type: ignore[index]
    for a in _S3_PERMS
]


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
    dst: nn.Module,
    shared_sd: dict[str, torch.Tensor],
    *,
    skip_prefix: str,
) -> None:
    dst_sd = dst.state_dict()
    with torch.no_grad():
        for k, v in shared_sd.items():
            if k.startswith(skip_prefix) or (
                k.startswith("expr_plane.expr_layers.") and ".rec." in k
            ):
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)


def _run_corpus_arm(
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
    _clone_shared_backbone_(model, shared_sd, skip_prefix="expr_plane.recurrence.")
    model.train()

    total_params = model.count_parameters()
    rec_params = sum(int(p.numel()) for p in model.expr_plane.recurrence.parameters()) + sum(
        int(p.numel())
        for blk in model.expr_plane.expr_layers
        for p in cast(V7ExprBlock, blk).rec.parameters()
    )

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
    log_steps = sorted({max(1, steps // 3), max(1, (2 * steps) // 3), steps})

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

            if step_idx in log_steps:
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
                    f"[PartA {backend:14s}] step={step_idx:3d}/{steps} "
                    f"train_bpb={float(loss.item()) / math.log(2.0):.4f} "
                    f"val_v9={v9_m['bpb']:.4f} val_v7_1={v7_m['bpb']:.4f}",
                    flush=True,
                )

        train_elapsed_s = time.perf_counter() - t_start

        v9_final = _eval_batches(model, val_v9_batches, split_horizon_at=256)
        v7_final = _eval_batches(model, val_v7_batches)
        copy_bpb = _eval_copy_recall(model, copy_samples)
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
        "nan_or_inf_steps": nan_or_inf_steps,
        "max_grad_norm": max_grad_norm,
        "max_abs_h": bibo_stats["max_abs_h"],
        "max_complex_mod": bibo_stats["max_complex_mod"] if backend == "diag_complex" else None,
        "grow_bus_dim_drift": grow_bus_drift,
        "grow_bus_dim_drift_rel": grow_bus_drift_rel,
        "eval_history": eval_history,
    }


# =========================================================================
# Part B: Direct Formal Expressivity Ceiling Probes
# =========================================================================
def _build_probe_recurrence(
    backend: str, d_model: int, head_dim: int
) -> ParallelDiagComplexRecurrence | BlockMatryoshkaGRURecurrence | GatedDeltaNetRecurrence:
    if backend == "diag_complex":
        return ParallelDiagComplexRecurrence(d_model)
    if backend == "block_gru":
        return BlockMatryoshkaGRURecurrence(d_model, head_dim=head_dim)
    if backend == "gated_deltanet":
        return GatedDeltaNetRecurrence(d_model, head_dim=head_dim, chunk_size=32)
    raise ValueError(f"Unsupported probe backend: {backend}")


class _FormalRecurrenceProbe(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        backend: str,
        *,
        d_model: int = 64,
        head_dim: int = 32,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        self.n_layers = max(1, int(n_layers))
        self.emb = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, n_classes)
        if self.n_layers == 1:
            self.conv = CausalDepthwiseConv1d(d_model, kernel_size=4)
            self.rec = _build_probe_recurrence(backend, d_model, head_dim)
        else:
            self.convs = nn.ModuleList(
                [CausalDepthwiseConv1d(d_model, kernel_size=4) for _ in range(self.n_layers)]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.n_layers)])
            self.recs = nn.ModuleList(
                [_build_probe_recurrence(backend, d_model, head_dim) for _ in range(self.n_layers)]
            )
            self.out_norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.n_layers == 1:
            x = self.conv.forward_seq(self.emb(tokens))
            s0 = self.rec.init_batch_state(x.shape[0], x.shape[-1], device=x.device, dtype=x.dtype)
            h = self.rec.forward_seq(x, s0)
            return cast(torch.Tensor, self.head(h))

        x = self.emb(tokens)
        for conv_m, norm_m, rec_m in zip(self.convs, self.norms, self.recs, strict=True):
            conv = cast(CausalDepthwiseConv1d, conv_m)
            norm = cast(nn.LayerNorm, norm_m)
            rec = cast(
                ParallelDiagComplexRecurrence
                | BlockMatryoshkaGRURecurrence
                | GatedDeltaNetRecurrence,
                rec_m,
            )
            h_in = conv.forward_seq(norm(x))
            s0 = rec.init_batch_state(
                h_in.shape[0], h_in.shape[-1], device=h_in.device, dtype=h_in.dtype
            )
            x = x + rec.forward_seq(h_in, s0)
        return cast(torch.Tensor, self.head(self.out_norm(x)))


def _sample_s3_batch(
    rng: np.random.Generator, batch_size: int, seq_len: int = 48
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = rng.integers(0, 6, size=(batch_size, seq_len), dtype=np.int64)
    ys = np.zeros_like(xs)
    for b in range(batch_size):
        state = 0
        for t in range(seq_len):
            state = S3_MUL[state][int(xs[b, t])]
            ys[b, t] = state
    mask = np.ones_like(xs, dtype=np.bool_)
    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(mask)


def _sample_mqar_overwrite_batch(
    rng: np.random.Generator, batch_size: int, seq_len: int = 52
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vocab: 0..7 keys, 8..15 values, 16=QUERY, 17..24 filler. Outputs: 0..7 values."""
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.zeros((batch_size, seq_len), dtype=np.int64)
    query_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    overwritten_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    n_keys = 8
    for b in range(batch_size):
        keys = rng.permutation(8)
        init_vals = rng.integers(0, 8, size=n_keys)
        latest: dict[int, int] = {}
        overwritten: set[int] = set()
        # 0..15: 8 initial KV pairs
        for i in range(n_keys):
            k, v = int(keys[i]), int(init_vals[i])
            xs[b, 2 * i] = k
            xs[b, 2 * i + 1] = 8 + v
            latest[k] = v
        # 16..23: 8 filler tokens
        xs[b, 16:24] = rng.integers(17, 25, size=8)
        # 24..31: 4 overwrites (guaranteed different value)
        ov_keys = rng.choice(keys, size=4, replace=False)
        for j, k_raw in enumerate(ov_keys):
            k = int(k_raw)
            v_new = (latest[k] + int(rng.integers(1, 8))) % 8
            xs[b, 24 + 2 * j] = k
            xs[b, 24 + 2 * j + 1] = 8 + v_new
            latest[k] = v_new
            overwritten.add(k)
        # 32..35: 4 filler tokens
        xs[b, 32:36] = rng.integers(17, 25, size=4)
        # 36..51: 8 queries (QUERY=16, key) -> target on key token position
        q_keys = rng.permutation(keys)
        for q_i, k_raw in enumerate(q_keys):
            k = int(k_raw)
            xs[b, 36 + 2 * q_i] = 16
            pos = 36 + 2 * q_i + 1
            xs[b, pos] = k
            ys[b, pos] = latest[k]
            query_mask[b, pos] = True
            overwritten_mask[b, pos] = k in overwritten
    return (
        torch.from_numpy(xs),
        torch.from_numpy(ys),
        torch.from_numpy(query_mask),
        torch.from_numpy(overwritten_mask),
    )


def _sample_bracket_stack_batch(
    rng: np.random.Generator, batch_size: int, seq_len: int = 64, max_depth: int = 7
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vocab: 0=(, 1=[, 2={, 3=), 4=], 5=}. Classes: 0 if empty, else 1+(depth-1)*3+top."""
    xs = np.zeros((batch_size, seq_len), dtype=np.int64)
    ys = np.zeros((batch_size, seq_len), dtype=np.int64)
    for b in range(batch_size):
        stack: list[int] = []
        for t in range(seq_len):
            d = len(stack)
            if d == 0:
                tok = int(rng.integers(0, 3))
                stack.append(tok)
            elif d >= max_depth:
                tok = 3 + stack.pop()
            elif rng.random() < 0.55:
                tok = int(rng.integers(0, 3))
                stack.append(tok)
            else:
                tok = 3 + stack.pop()
            xs[b, t] = tok
            ys[b, t] = 0 if not stack else 1 + (len(stack) - 1) * 3 + stack[-1]
    return torch.from_numpy(xs), torch.from_numpy(ys)


def _run_formal_probe_suite(
    steps: int,
    batch_size: int = 16,
    *,
    backends: Sequence[str] = BACKENDS,
) -> dict[str, Any]:
    task_specs = (
        ("s3_tracking_1L", 6, 6, 48, 1),
        ("s3_tracking_2L", 6, 6, 48, 2),
        ("bracket_stack_1L", 6, 22, 64, 1),
        ("mqar_overwrite_2L", 25, 8, 52, 2),
    )
    out: dict[str, dict[str, Any]] = {}
    for task_name, vocab_sz, n_cls, seq_len, n_layers in task_specs:
        # Shared non-recurrence template & deterministic train/eval batches
        torch.manual_seed(42)
        tmpl = _FormalRecurrenceProbe(
            vocab_sz, n_cls, "diag_complex", d_model=64, head_dim=32, n_layers=n_layers
        )
        shared_sd = copy.deepcopy({k: v.detach().clone() for k, v in tmpl.state_dict().items()})
        del tmpl

        tr_rng = np.random.default_rng(1000)
        ev_rng = np.random.default_rng(2000)
        if task_name.startswith("s3_tracking"):
            tr_batches = [_sample_s3_batch(tr_rng, batch_size, seq_len) for _ in range(steps)]
            ev_batches = [_sample_s3_batch(ev_rng, batch_size, seq_len) for _ in range(16)]
            ov_ev = None
        elif task_name.startswith("mqar_overwrite"):
            mq_tr = [
                _sample_mqar_overwrite_batch(tr_rng, batch_size, seq_len) for _ in range(steps)
            ]
            mq_ev = [_sample_mqar_overwrite_batch(ev_rng, batch_size, seq_len) for _ in range(16)]
            tr_batches = [(x, y, m) for x, y, m, _ in mq_tr]
            ev_batches = [(x, y, m) for x, y, m, _ in mq_ev]
            ov_ev = [o for _, _, _, o in mq_ev]
        else:
            tr_batches = [
                (xb, yb, torch.ones_like(xb, dtype=torch.bool))
                for xb, yb in (
                    _sample_bracket_stack_batch(tr_rng, batch_size, seq_len) for _ in range(steps)
                )
            ]
            ev_batches = [
                (xb, yb, torch.ones_like(xb, dtype=torch.bool))
                for xb, yb in (
                    _sample_bracket_stack_batch(ev_rng, batch_size, seq_len) for _ in range(16)
                )
            ]
            ov_ev = None

        skip_pfx = "rec." if n_layers == 1 else "recs."
        task_res: dict[str, Any] = {}
        for bk in backends:
            torch.manual_seed(100)
            probe = _FormalRecurrenceProbe(
                vocab_sz, n_cls, bk, d_model=64, head_dim=32, n_layers=n_layers
            )
            _clone_shared_backbone_(probe, shared_sd, skip_prefix=skip_pfx)
            opt = torch.optim.AdamW(
                probe.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0
            )
            t0 = time.perf_counter()
            probe.train()
            for s in range(1, steps + 1):
                lr = _compute_scheduled_lr(s, steps, max(1, steps // 10), 3e-3, 3e-4)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                xb, yb, mb = tr_batches[s - 1]
                opt.zero_grad(set_to_none=True)
                lg = probe(xb)
                loss = F.cross_entropy(lg[mb], yb[mb])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opt.step()
            elapsed = time.perf_counter() - t0

            probe.eval()
            tot_correct = 0
            tot_count = 0
            tail_correct = 0
            tail_count = 0
            ov_correct = 0
            ov_count = 0
            ev_loss_sum = 0.0
            with torch.no_grad():
                tail_start = seq_len // 2 if not task_name.startswith("s3_tracking") else 36
                for bi, (xb, yb, mb) in enumerate(ev_batches):
                    lg = probe(xb)
                    ev_loss_sum += float(F.cross_entropy(lg[mb], yb[mb]).item())
                    preds = lg.argmax(dim=-1)
                    hit = preds == yb
                    tot_correct += int(hit[mb].sum().item())
                    tot_count += int(mb.sum().item())
                    if ov_ev is not None:
                        om = ov_ev[bi]
                        ov_correct += int(hit[om].sum().item())
                        ov_count += int(om.sum().item())
                    else:
                        tm = mb[:, tail_start:]
                        tail_correct += int(hit[:, tail_start:][tm].sum().item())
                        tail_count += int(tm.sum().item())

            acc = float(tot_correct) / max(1, tot_count)
            sec_metric = (
                float(ov_correct) / max(1, ov_count)
                if ov_ev is not None
                else float(tail_correct) / max(1, tail_count)
            )
            rec_mods = probe.rec if probe.n_layers == 1 else probe.recs
            task_res[bk] = {
                "params": sum(int(p.numel()) for p in probe.parameters()),
                "rec_params": sum(int(p.numel()) for p in rec_mods.parameters()),
                "elapsed_s": elapsed,
                "eval_ce": ev_loss_sum / max(1, len(ev_batches)),
                "overall_acc": acc,
                "secondary_acc": sec_metric,
                "secondary_label": "overwrite_acc" if ov_ev is not None else "tail_acc",
            }
            print(
                f"[PartB {task_name:17s} | {bk:14s}] overall_acc={acc:.4f} "
                f"{task_res[bk]['secondary_label']}={sec_metric:.4f} eval_ce={task_res[bk]['eval_ce']:.4f}",
                flush=True,
            )
        out[task_name] = task_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair pure-FP32 upper-bound showdown of V7 expr_plane backends."
    )
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--probe-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument(
        "--backends",
        type=str,
        default=",".join(BACKENDS),
        help="Comma-separated subset of backends to benchmark.",
    )
    parser.add_argument(
        "--skip-part-b",
        action="store_true",
        help="Skip Part B synthetic formal expressivity probes.",
    )
    parser.add_argument("--out-dir", type=str, default="data/v7_expr_upper_bound_bench")
    args = parser.parse_args()

    selected_backends = tuple(b.strip() for b in str(args.backends).split(",") if b.strip())
    if not selected_backends or any(b not in BACKENDS for b in selected_backends):
        raise ValueError(f"Invalid --backends={args.backends!r}; expected subset of {BACKENDS}")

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
        f"[upper_bound_showdown] backends={selected_backends} Part A: steps={args.steps} "
        f"batch={args.batch_size}x{args.seq_len} | Part B: skip={args.skip_part_b} "
        f"probe_steps={args.probe_steps}",
        flush=True,
    )

    part_a: dict[str, dict[str, Any]] = {}
    for bk in selected_backends:
        part_a[bk] = _run_corpus_arm(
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

    part_b = (
        {}
        if args.skip_part_b
        else _run_formal_probe_suite(args.probe_steps, backends=selected_backends)
    )

    payload = {
        "preset": "v7_seed_224",
        "dtype": "float32",
        "device": "cpu",
        "torch_threads": int(torch.get_num_threads()),
        "backends": list(selected_backends),
        "part_a_steps": int(args.steps),
        "part_b_steps": 0 if args.skip_part_b else int(args.probe_steps),
        "part_a_corpus": part_a,
        "part_b_formal_probes": part_b,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Part A: Real uint16 Corpus LM Showdown ===")
    print(
        f"{'backend':14s} {'params':>8s} {'rec_p':>7s} {'val_v9':>8s} {'val_v7.1':>8s} "
        f"{'256->512':>9s} {'copy_bpb':>9s} {'bps':>8s} {'ms/step':>8s} {'max_g':>7s} {'grow_drift':>10s}"
    )
    for bk in selected_backends:
        r = part_a[bk]
        print(
            f"{bk:14s} {r['total_params']:8d} {r['recurrence_params']:7d} {r['val_v9_bpb']:8.4f} "
            f"{r['val_v7_1_bpb']:8.4f} {r['horizon_gain_bpb']:+9.4f} {r['copy_recall_bpb']:9.4f} "
            f"{r['train_bps']:8.1f} {r['mean_step_ms']:8.1f} {r['max_grad_norm']:7.2f} {r['grow_bus_dim_drift']:10.2e}"
        )

    if part_b:
        print("\n=== Part B: Formal Expressivity Ceiling Probes ===")
        for t_name, t_res in part_b.items():
            print(f"-- {t_name} --")
            for bk in selected_backends:
                m = t_res[bk]
                print(
                    f"  {bk:14s} rec_p={m['rec_params']:5d} overall={m['overall_acc']:.4f} "
                    f"{m['secondary_label']}={m['secondary_acc']:.4f} ce={m['eval_ce']:.4f}"
                )
    print(f"\nReport written to: {report_path}")


if __name__ == "__main__":
    main()
