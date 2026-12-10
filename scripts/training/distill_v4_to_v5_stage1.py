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
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from taiji.event_graph_v5 import (
    V5_PRESETS,
    TaijiEventGraphV5,
    V5EventGroup,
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


class _NonRepeatingWindowSampler:
    """O(1)-memory coprime-permutation window sampler with exact resume persistence."""

    def __init__(self, data_len: int, seq_len: int, *, seed: int) -> None:
        self.data_len = int(data_len)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.max_start = max(1, self.data_len - self.seq_len - 1)
        if self.max_start >= 2 * self.seq_len:
            self.n_windows = (self.max_start - self.seq_len) // self.seq_len
            self.window_step = self.seq_len
            self.max_phase = self.seq_len
        else:
            self.n_windows = self.max_start
            self.window_step = 1
            self.max_phase = 1
        self.epoch = 0
        self.cursor = 0
        self.stride_a = 1
        self.offset_b = 0
        self.phase = 0
        self._init_epoch_params()

    def _init_epoch_params(self) -> None:
        ep_rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        if self.n_windows <= 2:
            self.stride_a = 1
            self.offset_b = int(ep_rng.integers(0, self.n_windows)) if self.n_windows > 1 else 0
        else:
            lo = max(1, self.n_windows // 7)
            hi = max(lo + 1, self.n_windows - 1)
            a = int(ep_rng.integers(lo, hi))
            if a % 2 == 0 and self.n_windows % 2 == 0:
                a += 1
            while math.gcd(a, self.n_windows) != 1:
                a = (a + 1) % self.n_windows
                if a == 0:
                    a = 1
            self.stride_a = a
            self.offset_b = int(ep_rng.integers(0, self.n_windows))
        self.phase = int(ep_rng.integers(0, self.max_phase)) if self.max_phase > 1 else 0

    def next_starts(self, batch_size: int) -> list[int]:
        starts: list[int] = []
        for _ in range(batch_size):
            if self.cursor >= self.n_windows:
                self.epoch += 1
                self.cursor = 0
                self._init_epoch_params()
            win_idx = (self.stride_a * self.cursor + self.offset_b) % self.n_windows
            starts.append(win_idx * self.window_step + self.phase)
            self.cursor += 1
        return starts

    def sample_batch(self, data: np.memmap, batch_size: int, device: torch.device) -> torch.Tensor:
        starts = self.next_starts(batch_size)
        arr = np.stack([data[s : s + self.seq_len] for s in starts], axis=0).astype(np.int64)
        return torch.from_numpy(arr).to(device=device, dtype=torch.long)

    def state_dict(self) -> dict[str, int]:
        return {
            "seed": self.seed,
            "seq_len": self.seq_len,
            "n_windows": self.n_windows,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "stride_a": self.stride_a,
            "offset_b": self.offset_b,
            "phase": self.phase,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            int(state.get("n_windows", -1)) != self.n_windows
            or int(state.get("seq_len", -1)) != self.seq_len
        ):
            return
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.stride_a = int(state["stride_a"])
        self.offset_b = int(state["offset_b"])
        self.phase = int(state["phase"])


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
    keep_indices_by_group: dict[int, list[int]] | None = None,
) -> torch.optim.AdamW:
    """Rebuild AdamW after neutral growth/pruning while preserving surviving unit moments."""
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
        keep_idx: list[int] | None = None
        if keep_indices_by_group and name.startswith("groups."):
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                keep_idx = keep_indices_by_group.get(int(parts[1]))
        is_gru_3gate = any(tag in name for tag in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
        new_st: dict[str, Any] = {}
        for k, v in old_st.items():
            if not isinstance(v, torch.Tensor):
                new_st[k] = v
            elif v.ndim == 0 or v.shape == new_p.shape:
                new_st[k] = v.clone()
            elif (
                keep_idx is not None
                and v.ndim == new_p.ndim
                and len(keep_idx) == new_p.shape[0]
                and v.shape[0] > new_p.shape[0]
                and v.shape[1:] == new_p.shape[1:]
            ):
                kt = torch.tensor(keep_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(0, kt).clone()
            elif (
                keep_idx is not None
                and v.ndim == 2
                and new_p.ndim == 2
                and len(keep_idx) == new_p.shape[1]
                and v.shape[1] > new_p.shape[1]
                and v.shape[0] == new_p.shape[0]
            ):
                kt = torch.tensor(keep_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(1, kt).clone()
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


def _compute_scheduled_lr(
    sched_step: int,
    total_sched_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Monotonic warmup + cosine decay schedule supporting multi-run continuation."""
    if warmup_steps > 0 and sched_step <= warmup_steps:
        return float(peak_lr) * (float(sched_step) / float(warmup_steps))
    denom = max(1.0, float(total_sched_steps - warmup_steps))
    prog = min(1.0, max(0.0, float(sched_step - warmup_steps) / denom))
    return float(min_lr) + 0.5 * float(peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _split_val_memmap(val_data: np.memmap, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Split validation stream into disjoint 70% best-selection and 30% controller subsets."""
    n = int(len(val_data))
    split = int(n * 0.7)
    min_req = int(seq_len) + 2
    if split >= min_req and (n - split) >= min_req:
        return val_data[:split], val_data[split:]
    return val_data, val_data


def _compute_cross_event_window_loss(
    model: TaijiEventGraphV5, inp: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    """Construct a 3-event mini-episode with cross-doc contrastive retrieval, world & work."""
    seq = inp[0]
    t_len = int(seq.shape[0])
    c1 = max(4, t_len // 3)
    c2 = max(c1 + 4, (2 * t_len) // 3)
    s0 = seq[:c1]
    s1 = seq[c1:c2] if c2 <= t_len else seq[:c1]
    s2 = seq[c2:] if t_len - c2 >= 4 else seq[-min(16, t_len) :]

    u0 = model.text_organ.encode_bytes(s0)
    u1 = model.text_organ.encode_bytes(s1)
    u2 = model.text_organ.encode_bytes(s2)
    has_other = int(inp.shape[0]) >= 2
    u_other = model.text_organ.encode_bytes(inp[1, :c1]) if has_other else u1
    tail_bytes = s2[-min(16, int(s2.shape[0])) :].tolist()
    events: list[dict[str, Any]] = [
        {
            "dt": 0.0,
            "u_n": u0,
            "goal": u0.detach(),
            "target_u_next": u1.detach(),
            "pred_horizon_dt": 0.5,
            "true_duration_s": 0.5,
            "outcome_target": 1,
            "evidence_vec": u0,
            "record_id": "stage1_mix_ev0",
            "work_microsteps": 1,
        },
        {
            "dt": 0.5,
            "u_n": u1,
            "goal": u0.detach(),
            "target_u_next": u2.detach(),
            "pred_horizon_dt": 0.25,
            "true_duration_s": 0.25,
            "outcome_target": 1,
            "evidence_vec": u_other,
            "record_id": "stage1_mix_ev1",
            "mem_query": u0.detach(),
            "mem_target": u0.detach(),
            "work_microsteps": 1,
        },
        {
            "dt": 0.25,
            "u_n": u2,
            "goal": u0.detach(),
            "mem_query": u_other.detach(),
            "mem_target": u_other.detach(),
            "byte_ids": [int(b) for b in tail_bytes],
            "work_microsteps": 1,
        },
    ]
    cw_out = model.forward_cross_event_window(events, allowed_scopes={"public"})
    if has_other:
        final_st = cw_out["final_state"]
        u0_det = u0.detach()
        uo_det = u_other.detach()
        mr_a = model.read_evidence(final_st, u0_det, allowed_scopes={"public"})
        mr_b = model.read_evidence(final_st, uo_det, allowed_scopes={"public"})
        ka, _, _ = model.encode_record(u0_det)
        kb, _, _ = model.encode_record(uo_det)
        key_decorr = torch.stack(
            [
                F.cosine_similarity(ka[j].unsqueeze(0), kb[j].unsqueeze(0)).pow(2).squeeze(0)
                for j in range(len(ka))
            ]
        ).mean()
        cos_aa = F.cosine_similarity(mr_a.unsqueeze(0), u0_det.unsqueeze(0)).squeeze(0)
        cos_ab = F.cosine_similarity(mr_a.unsqueeze(0), uo_det.unsqueeze(0)).squeeze(0)
        cos_bb = F.cosine_similarity(mr_b.unsqueeze(0), uo_det.unsqueeze(0)).squeeze(0)
        cos_ba = F.cosine_similarity(mr_b.unsqueeze(0), u0_det.unsqueeze(0)).squeeze(0)
        margin_loss = 0.5 * (F.relu(0.35 + cos_ab - cos_aa) + F.relu(0.35 + cos_ba - cos_bb))
        contrast_loss = (
            0.5 * (F.mse_loss(mr_a, u0_det) + F.mse_loss(mr_b, uo_det))
            + 0.5 * margin_loss
            + 0.25 * key_decorr
        )
        cw_out["loss"] = cw_out["loss"] + contrast_loss
        cw_out["l_contrast"] = contrast_loss
    return cw_out


@torch.no_grad()
def repair_polluted_group_timescales_(model: TaijiEventGraphV5) -> dict[str, Any]:
    """Restore slow-group `gamma_z_raw`/`gamma_a_raw` entries polluted by old `0.0` birth padding."""
    taus = list(model.cfg.taus[: model.cfg.n_groups])
    while len(taus) < len(model.groups):
        taus.append(taus[-1] * 10.0 if taus else 10.0)
    repaired_groups: list[int] = []
    repaired_z = 0
    repaired_a = 0
    for g_idx, gm in enumerate(model.groups):
        grp = cast(V5EventGroup, gm)
        tau_i = float(taus[g_idx])
        init_rate = max(
            min(1.0 / max(tau_i, 1e-2), grp.gamma_max - 1e-4),
            grp.gamma_min + 1e-4,
        )
        frac = (init_rate - grp.gamma_min) / max(grp.gamma_max - grp.gamma_min, 1e-6)
        init_logit = math.log(max(frac, 1e-6) / max(1.0 - frac, 1e-6))
        if init_logit >= -2.0:
            continue
        z_mask = grp.gamma_z_raw > -0.5
        a_mask = grp.gamma_a_raw > -0.5
        n_z = int(z_mask.sum().item())
        n_a = int(a_mask.sum().item())
        if n_z > 0 or n_a > 0:
            if n_z > 0:
                grp.gamma_z_raw[z_mask] = init_logit
            if n_a > 0:
                grp.gamma_a_raw[a_mask] = init_logit
            repaired_groups.append(g_idx)
            repaired_z += n_z
            repaired_a += n_a
    return {
        "repaired_groups": repaired_groups,
        "repaired_z_units": repaired_z,
        "repaired_a_units": repaired_a,
    }


def _try_equal_standing_prune(
    *,
    model: TaijiEventGraphV5,
    optimizer: torch.optim.AdamW,
    growth_ctrl: V5PressureGrowthController,
    val_ctrl_data: np.ndarray,
    val_ctrl_batches: int,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    step: int,
    cur_lr: float,
    prune_receipts_path: Path,
    trigger: str,
) -> tuple[TaijiEventGraphV5, torch.optim.AdamW, bool]:
    """Prune weakest units equally across old/new units via Taylor saliency with val-ctrl guard."""
    before_p = model.count_parameters()
    before_units = [cast(V5EventGroup, g).u_g for g in model.groups]
    pre_ctrl_loss, _ = _eval_val(
        model,
        cast(np.memmap, val_ctrl_data),
        n_batches=val_ctrl_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
        use_bf16=use_bf16,
    )
    cap_snap = model.export_capsule()
    old_named_params = list(model.named_parameters())

    keep_indices_by_group: dict[int, list[int]] = {}
    removed_by_group: dict[int, int] = {}
    score_modes: list[str] = []
    old_removed = 0
    new_removed = 0
    for g_i in range(len(model.groups)):
        scores, s_mode = growth_ctrl.get_unit_saliency_scores(model, g_i)
        score_modes.append(s_mode)
        med = float(torch.median(scores).item())
        thresh = float(args.prune_thresh_ratio) * med
        ev = model.prune_units_equal_standing_(
            g_i,
            scores,
            threshold=thresh,
            min_units=int(args.prune_min_units),
        )
        rem_ids = list(ev["removed_unit_ids"])
        if rem_ids:
            removed_by_group[g_i] = len(rem_ids)
            keep_indices_by_group[g_i] = list(ev["keep_indices"])
            old_removed += sum(1 for uid in rem_ids if uid.startswith("u"))
            new_removed += sum(1 for uid in rem_ids if not uid.startswith("u"))

    total_removed = sum(removed_by_group.values())
    if total_removed == 0:
        growth_ctrl.record_prune_feedback({}, {})
        return model, optimizer, False

    post_ctrl_loss, post_ctrl_bpb = _eval_val(
        model,
        cast(np.memmap, val_ctrl_data),
        n_batches=val_ctrl_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
        use_bf16=use_bf16,
    )
    if post_ctrl_loss > pre_ctrl_loss + float(args.prune_max_val_regress):
        restored = TaijiEventGraphV5.from_capsule(cap_snap, device=device)
        restored_opt = _rebuild_adamw_preserving_state(
            optimizer,
            list(old_named_params),
            restored,
            lr=cur_lr,
            weight_decay=args.weight_decay,
        )
        print(
            f"[v5_stage1] EQUAL_PRUNE_ROLLBACK trigger={trigger} step={step} "
            f"pre_ctrl={pre_ctrl_loss:.4f} post_ctrl={post_ctrl_loss:.4f} removed={total_removed}",
            flush=True,
        )
        return restored, restored_opt, False

    after_p = model.count_parameters()
    after_units = [cast(V5EventGroup, g).u_g for g in model.groups]
    new_opt = _rebuild_adamw_preserving_state(
        optimizer,
        old_named_params,
        model,
        lr=cur_lr,
        weight_decay=args.weight_decay,
        keep_indices_by_group=keep_indices_by_group,
    )
    demand_scales = growth_ctrl.record_prune_feedback(keep_indices_by_group, removed_by_group)
    significant_prune = (total_removed >= 8) or (abs(post_ctrl_loss - pre_ctrl_loss) >= 5e-4)
    if significant_prune:
        growth_ctrl.val_window.clear()
        growth_ctrl.train_window.clear()
    for g_i in keep_indices_by_group:
        if 0 <= g_i < len(growth_ctrl.group_stats):
            st_g = growth_ctrl.group_stats[g_i]
            if significant_prune or st_g.dir_source != "w_proj":
                st_g.observations = 0

    mode_str = "taylor_ema" if "taylor_ema" in score_modes else "weight_norm_fallback"
    p_rec = {
        "step": int(step),
        "trigger": trigger,
        "score_mode": mode_str,
        "pre_ctrl_loss": round(pre_ctrl_loss, 4),
        "post_ctrl_loss": round(post_ctrl_loss, 4),
        "post_ctrl_bpb": round(post_ctrl_bpb, 4),
        "before_params": before_p,
        "after_params": after_p,
        "before_units": before_units,
        "after_units": after_units,
        "removed_total": total_removed,
        "removed_old": old_removed,
        "removed_new": new_removed,
        "removed_by_group": {str(k): v for k, v in removed_by_group.items()},
        "demand_scales": {str(k): round(v, 3) for k, v in demand_scales.items()},
    }
    print(
        f"[v5_stage1] EQUAL_PRUNE trigger={trigger} mode={mode_str} step={step} "
        f"params={before_p}->{after_p} units={before_units}->{after_units} "
        f"removed={total_removed} (old={old_removed}, new={new_removed}) "
        f"ctrl_val={pre_ctrl_loss:.4f}->{post_ctrl_loss:.4f} (bpb={post_ctrl_bpb:.4f})",
        flush=True,
    )
    with prune_receipts_path.open("a", encoding="utf-8") as ph:
        ph.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
    return model, new_opt, True


def _clear_non_graph_grads_(model: TaijiEventGraphV5, graph_params: set[torch.nn.Parameter]) -> int:
    """Reset `.grad = None` for params outside a captured CUDA Graph without touching graph buffers."""
    cleared = 0
    for p in model.parameters():
        if p not in graph_params and p.grad is not None:
            p.grad = None
            cleared += 1
    return cleared


def _needs_cuda_graph_invalidation(
    prev_model: TaijiEventGraphV5, cur_model: TaijiEventGraphV5, pruned: bool
) -> bool:
    """Invalidate CUDA Graph whenever pruning mutates shapes or rollback replaces `model`."""
    return bool(pruned or (cur_model is not prev_model))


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
    parser.add_argument("--val-select-batches", type=int, default=None)
    parser.add_argument("--val-ctrl-batches", type=int, default=None)
    parser.add_argument("--continue-lr-schedule", action="store_true")
    parser.add_argument("--total-lr-steps", type=int, default=None)
    parser.add_argument("--zero-init-aux-cols", action="store_true")
    parser.add_argument("--cross-event-every", type=int, default=0)
    parser.add_argument("--cross-event-weight", type=float, default=0.15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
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
    parser.add_argument("--grow-min-coherence", type=float, default=0.15)
    parser.add_argument("--grow-min-post-gain", type=float, default=5e-4)
    parser.add_argument("--grow-max-ineffective", type=int, default=2)
    parser.add_argument("--grow-unlock-val-shift", type=float, default=0.05)
    parser.add_argument("--enable-equal-prune", action="store_true")
    parser.add_argument("--prune-on-resume", action="store_true")
    parser.add_argument("--prune-thresh-ratio", type=float, default=0.15)
    parser.add_argument("--prune-min-units", type=int, default=128)
    parser.add_argument("--prune-every-evals", type=int, default=10)
    parser.add_argument("--prune-grace-evals", type=int, default=20)
    parser.add_argument("--prune-max-val-regress", type=float, default=0.005)
    parser.add_argument("--repair-group-timescales", action="store_true")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    bf16_cpu_fn = getattr(torch.cpu, "is_bf16_supported", None)
    cpu_bf16_ok = bool(bf16_cpu_fn()) if callable(bf16_cpu_fn) else False
    use_bf16 = bool(args.bf16 and (device.type == "cuda" or cpu_bf16_ok))

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    val_select, val_ctrl = _split_val_memmap(val_data, args.seq_len)
    val_select_batches = (
        int(args.val_select_batches)
        if args.val_select_batches is not None
        else int(args.val_batches)
    )
    val_ctrl_batches = (
        int(args.val_ctrl_batches)
        if args.val_ctrl_batches is not None
        else max(2, int(args.val_batches))
    )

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
    if args.zero_init_aux_cols:
        aux_info = model.zero_init_untrained_auxiliary_columns_()
        warmstart_info["zero_init_aux"] = aux_info
    if args.repair_group_timescales:
        warmstart_info["repair_timescales"] = repair_polluted_group_timescales_(model)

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
        torch.manual_seed(args.seed + start_step)
        init_val_loss, init_val_bpb = _eval_val(
            model,
            cast(np.memmap, val_select),
            n_batches=val_select_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            use_bf16=use_bf16,
        )
        best_val = init_val_loss
        print(
            f"[v5_stage1] resume_baseline step={start_step} "
            f"val={init_val_loss:.4f} bpb={init_val_bpb:.4f} "
            f"(select={val_select_batches}x{args.batch_size}x{args.seq_len}, "
            f"ctrl={val_ctrl_batches}x{args.batch_size}x{args.seq_len})",
            flush=True,
        )

    sampler = _NonRepeatingWindowSampler(
        len(train_data), args.seq_len, seed=args.seed + start_step * 1_000_003
    )
    if resumed_ck is not None and isinstance(resumed_ck.get("sampler_state"), dict):
        sampler.load_state_dict(resumed_ck["sampler_state"])

    sched_offset = 0
    sched_total = int(args.total_lr_steps) if args.total_lr_steps is not None else int(args.steps)
    eff_warmup = int(args.warmup_steps)
    eff_peak_lr = float(args.lr)
    eff_min_lr = float(args.min_lr)
    if args.continue_lr_schedule and resumed_ck is not None:
        lr_st = resumed_ck.get("lr_schedule_state")
        if isinstance(lr_st, dict):
            sched_offset = int(lr_st.get("sched_step", start_step))
            prev_total = int(lr_st.get("total_steps", sched_offset + args.steps))
            sched_total = (
                int(args.total_lr_steps)
                if args.total_lr_steps is not None
                else max(prev_total, sched_offset + int(args.steps))
            )
            eff_warmup = int(lr_st.get("warmup_steps", 0))
            eff_peak_lr = float(lr_st.get("peak_lr", args.lr))
            eff_min_lr = float(lr_st.get("min_lr", args.min_lr))
        else:
            sched_offset = start_step
            sched_total = (
                int(args.total_lr_steps)
                if args.total_lr_steps is not None
                else (start_step + int(args.steps))
            )
            eff_warmup = 0

    print(
        f"[v5_stage1] start device={device} bf16={use_bf16} preset={args.preset} "
        f"params={model.count_parameters()} start_step={start_step} target_steps={args.steps} "
        f"sched=(offset={sched_offset}/{sched_total} peak={eff_peak_lr:.2e}) "
        f"warmstart={warmstart_info} sampler=(epoch={sampler.epoch} cursor={sampler.cursor}/"
        f"{sampler.n_windows} phase={sampler.phase} stride={sampler.stride_a})",
        flush=True,
    )

    metrics_path = args.out_dir / "metrics.jsonl"
    growth_receipts_path = args.out_dir / "growth_receipts.jsonl"
    growth_diag_path = args.out_dir / "growth_diag.jsonl"
    prune_receipts_path = args.out_dir / "prune_receipts.jsonl"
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
        min_grad_coherence=float(args.grow_min_coherence),
        min_post_growth_gain=float(args.grow_min_post_gain),
        max_consecutive_ineffective_growths=int(args.grow_max_ineffective),
        unlock_val_shift=float(args.grow_unlock_val_shift),
    )
    growth_ctrl = V5PressureGrowthController(model.cfg.n_groups, grow_cfg)

    if resumed_ck is not None and args.prune_on_resume:
        model, optimizer, _ = _try_equal_standing_prune(
            model=model,
            optimizer=optimizer,
            growth_ctrl=growth_ctrl,
            val_ctrl_data=val_ctrl,
            val_ctrl_batches=val_ctrl_batches,
            args=args,
            device=device,
            use_bf16=use_bf16,
            step=start_step,
            cur_lr=_compute_scheduled_lr(
                max(1, sched_offset), sched_total, eff_warmup, eff_peak_lr, eff_min_lr
            ),
            prune_receipts_path=prune_receipts_path,
            trigger="on_resume",
        )

    eval_counter = 0
    evals_since_growth = int(args.prune_grace_evals)

    use_cuda_graph = bool(args.cuda_graph and device.type == "cuda")
    cg_graph: torch.cuda.CUDAGraph | None = None
    cg_static_inp: torch.Tensor | None = None
    cg_static_tgt: torch.Tensor | None = None
    cg_static_loss: torch.Tensor | None = None
    cg_static_ce: torch.Tensor | None = None
    cg_warmup_done = 0
    cg_grad_params: set[torch.nn.Parameter] = set()

    def _invalidate_cuda_graph() -> None:
        nonlocal cg_graph, cg_static_inp, cg_static_tgt, cg_static_loss, cg_static_ce
        nonlocal cg_warmup_done
        cg_warmup_done = 0
        cg_grad_params.clear()
        if cg_graph is not None:
            cg_graph = None
            cg_static_inp = None
            cg_static_tgt = None
            cg_static_loss = None
            cg_static_ce = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for local_idx in range(1, args.steps + 1):
        step = start_step + local_idx
        sched_step = sched_offset + local_idx
        cur_lr = _compute_scheduled_lr(sched_step, sched_total, eff_warmup, eff_peak_lr, eff_min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        alpha = annealed_distill_alpha(
            step,
            args.total_anneal_steps,
            alpha_start=args.alpha_start,
            anneal_end_frac=args.anneal_end_frac,
        )
        xb = sampler.sample_batch(train_data, args.batch_size, device)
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

        do_cross_event = (
            int(args.cross_event_every) > 0 and local_idx % int(args.cross_event_every) == 0
        )
        can_use_cg = use_cuda_graph and teacher is None and alpha == 0.0 and not do_cross_event
        cw_loss_val = 0.0
        ran_via_cg = False

        if can_use_cg and cg_graph is not None:
            assert cg_static_inp is not None and cg_static_tgt is not None
            assert cg_static_loss is not None and cg_static_ce is not None
            cg_static_inp.copy_(inp, non_blocking=True)
            cg_static_tgt.copy_(tgt, non_blocking=True)
            cg_graph.replay()
            losses = {
                "loss": cg_static_loss,
                "ce_loss": cg_static_ce,
                "kl_loss": torch.zeros((), device=device),
            }
            ran_via_cg = True
        elif can_use_cg and cg_warmup_done >= 2:
            try:
                cg_static_inp = inp.clone()
                cg_static_tgt = tgt.clone()
                # Run warmup + capture on a dedicated side stream so AccumulateGrad nodes bind cleanly
                override_fn = getattr(
                    torch.autograd.graph, "set_override_stale_capture_stream", None
                )
                if callable(override_fn):
                    override_fn(True)
                capture_stream = torch.cuda.Stream()
                capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        optimizer.zero_grad(set_to_none=False)
                        with torch.amp.autocast(
                            device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
                        ):
                            _w_logits = model.forward_stage1_byte_lm(cg_static_inp)
                            _w_losses = compute_stage1_annealed_byte_distill_loss(
                                _w_logits,
                                cg_static_tgt,
                                None,
                                alpha=0.0,
                                temperature=args.temperature,
                            )
                        _w_losses["loss"].backward()
                        del _w_logits, _w_losses
                torch.cuda.current_stream().wait_stream(capture_stream)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=capture_stream):
                    optimizer.zero_grad(set_to_none=False)
                    with torch.amp.autocast(
                        device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        cg_logits = model.forward_stage1_byte_lm(cg_static_inp)
                        cg_losses = compute_stage1_annealed_byte_distill_loss(
                            cg_logits,
                            cg_static_tgt,
                            None,
                            alpha=0.0,
                            temperature=args.temperature,
                        )
                    cg_losses["loss"].backward()
                cg_graph = g
                cg_static_loss = cg_losses["loss"]
                cg_static_ce = cg_losses["ce_loss"]
                cg_grad_params = {p for p in model.parameters() if p.grad is not None}
                cg_graph.replay()
                losses = {
                    "loss": cg_static_loss,
                    "ce_loss": cg_static_ce,
                    "kl_loss": torch.zeros((), device=device),
                }
                ran_via_cg = True
                print(
                    f"[v5_stage1] CUDA_GRAPH captured at step={step} "
                    f"(shape={tuple(inp.shape)}, bf16={use_bf16})",
                    flush=True,
                )
            except RuntimeError as exc:
                print(
                    f"[v5_stage1] CUDA_GRAPH capture failed ({exc}); falling back to eager",
                    flush=True,
                )
                use_cuda_graph = False
                _invalidate_cuda_graph()

        if not ran_via_cg:
            optimizer.zero_grad(set_to_none=not use_cuda_graph)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                v5_logits = model.forward_stage1_byte_lm(inp)
                losses = compute_stage1_annealed_byte_distill_loss(
                    v5_logits,
                    tgt,
                    teacher_logits,
                    alpha=alpha,
                    temperature=args.temperature,
                )
                total_loss = losses["loss"]
                if do_cross_event:
                    cw_res = _compute_cross_event_window_loss(model, inp, device)
                    total_loss = total_loss + float(args.cross_event_weight) * cw_res["loss"]
                    cw_loss_val = float(cw_res["loss"].detach().item())
            total_loss.backward()
            if can_use_cg:
                cg_warmup_done += 1

        if not args.no_auto_grow or args.enable_equal_prune:
            growth_ctrl.observe_step(model, float(losses["ce_loss"].item()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if use_cuda_graph and do_cross_event:
            if cg_graph is not None:
                _clear_non_graph_grads_(model, cg_grad_params)
            else:
                optimizer.zero_grad(set_to_none=True)

        bytes_done += int(inp.numel())
        if local_idx == 1 or local_idx % args.eval_every == 0 or local_idx == args.steps:
            elapsed = max(1e-6, time.perf_counter() - t0)
            bps = bytes_done / elapsed
            val_loss, val_bpb = _eval_val(
                model,
                cast(np.memmap, val_select),
                n_batches=val_select_batches,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                device=device,
                use_bf16=use_bf16,
            )
            ctrl_val_loss, _ = _eval_val(
                model,
                cast(np.memmap, val_ctrl),
                n_batches=val_ctrl_batches,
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
                "cw_loss": round(cw_loss_val, 4),
                "val_loss": round(val_loss, 4),
                "val_bpb": round(val_bpb, 4),
                "ctrl_val_loss": round(ctrl_val_loss, 4),
            }
            print(
                f"[v5_stage1] step={step} bps={bps:.1f} elapsed={elapsed:.1f}s "
                f"lr={cur_lr:.2e} ce={rec['ce_loss']:.4f} cw={cw_loss_val:.4f} "
                f"val={val_loss:.4f} bpb={val_bpb:.4f} ctrl={ctrl_val_loss:.4f}",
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
                "sampler_state": sampler.state_dict(),
                "lr_schedule_state": {
                    "sched_step": sched_step,
                    "total_steps": sched_total,
                    "warmup_steps": eff_warmup,
                    "peak_lr": eff_peak_lr,
                    "min_lr": eff_min_lr,
                },
            }
            torch.save(ckpt_payload, args.out_dir / "latest_v5.pt")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt_payload, args.out_dir / "best_v5.pt")

            # Equal-standing Taylor saliency pruning across old & newly grown units (guarded on val_ctrl)
            pruned_this_eval = False
            if local_idx % args.eval_every == 0:
                eval_counter += 1
                evals_since_growth += 1
                if (
                    args.enable_equal_prune
                    and eval_counter % max(1, int(args.prune_every_evals)) == 0
                    and evals_since_growth >= int(args.prune_grace_evals)
                    and growth_ctrl.cooldown_rem == 0
                ):
                    prev_model = model
                    model, optimizer, pruned_this_eval = _try_equal_standing_prune(
                        model=model,
                        optimizer=optimizer,
                        growth_ctrl=growth_ctrl,
                        val_ctrl_data=val_ctrl,
                        val_ctrl_batches=val_ctrl_batches,
                        args=args,
                        device=device,
                        use_bf16=use_bf16,
                        step=step,
                        cur_lr=cur_lr,
                        prune_receipts_path=prune_receipts_path,
                        trigger="periodic",
                    )
                    if _needs_cuda_graph_invalidation(prev_model, model, pruned_this_eval):
                        _invalidate_cuda_graph()

            # Noise-immune trend + per-group demand-driven double-neutral v5 growth (uses disjoint val_ctrl)
            if not args.no_auto_grow and local_idx > 1 and not pruned_this_eval:
                decision = growth_ctrl.evaluate_and_plan(
                    model,
                    val_loss=ctrl_val_loss,
                    cur_lr=cur_lr,
                    peak_lr=eff_peak_lr,
                    fallback_train_ce=float(losses["ce_loss"].item()),
                )
                p_summary = {
                    str(k): round(v, 4) for k, v in sorted(decision.group_pressures.items())
                }
                u_summary = {str(k): round(v, 4) for k, v in sorted(decision.group_utils.items())}
                c_summary = {
                    str(k): round(v, 4) for k, v in sorted(decision.group_coherences.items())
                }
                l_summary = {str(k): v for k, v in sorted(decision.locked_groups.items())}
                print(
                    f"[v5_stage1] grow_diag step={step} reason={decision.reason} "
                    f"p={p_summary} coh={c_summary} locked={l_summary}",
                    flush=True,
                )
                diag_rec = {
                    "step": step,
                    "ctrl_val_loss": round(ctrl_val_loss, 4),
                    "should_grow": bool(decision.should_grow),
                    "reason": str(decision.reason),
                    "group_pressures": p_summary,
                    "group_utils": u_summary,
                    "group_coherences": c_summary,
                    "locked_groups": l_summary,
                    "val_slope": round(decision.val_slope, 6),
                    "val_t_stat": round(decision.val_t_stat, 3),
                    "train_slope": round(decision.train_slope, 6),
                    "train_t_stat": round(decision.train_t_stat, 3),
                }
                with growth_diag_path.open("a", encoding="utf-8") as dh:
                    dh.write(json.dumps(diag_rec, ensure_ascii=False) + "\n")
                if decision.should_grow and decision.deltas:
                    _invalidate_cuda_graph()
                    before_p = model.count_parameters()
                    old_named_params = list(model.named_parameters())
                    evs: list[dict[str, Any]] = []
                    credit_meta_by_group: dict[str, dict[str, Any]] = {}
                    for g_i, k_new in sorted(decision.deltas.items()):
                        if k_new <= 0:
                            continue
                        credit_dirs, credit_meta = growth_ctrl.get_credit_directions(
                            model, g_i, k_new
                        )
                        credit_meta_by_group[str(g_i)] = credit_meta
                        evs.append(
                            model.grow_units_v5_neutral_(
                                g_i,
                                k_new,
                                seed=args.seed + step + g_i,
                                credit_directions=credit_dirs,
                            )
                        )
                    after_p = model.count_parameters()
                    optimizer = _rebuild_adamw_preserving_state(
                        optimizer,
                        old_named_params,
                        model,
                        lr=cur_lr,
                        weight_decay=args.weight_decay,
                    )
                    growth_ctrl.record_growth_applied(decision.deltas, val_loss=ctrl_val_loss)
                    evals_since_growth = 0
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
                        "group_coherences": {
                            str(k): round(v, 4)
                            for k, v in sorted(decision.group_coherences.items())
                        },
                        "locked_groups": {
                            str(k): v for k, v in sorted(decision.locked_groups.items())
                        },
                        "credit_meta": credit_meta_by_group,
                        "val_slope": round(decision.val_slope, 6),
                        "val_t_stat": round(decision.val_t_stat, 3),
                        "val_residual_std": round(decision.val_residual_std, 5),
                        "train_slope": round(decision.train_slope, 6),
                        "train_t_stat": round(decision.train_t_stat, 3),
                        "events": len(evs),
                    }
                    coh_summary = {
                        k: round(v, 3) for k, v in sorted(decision.group_coherences.items())
                    }
                    print(
                        f"[v5_stage1] PRESSURE_GROWTH step={step} params={before_p}->{after_p} "
                        f"deltas={decision.deltas} coh={coh_summary} "
                        f"val_t={decision.val_t_stat:.2f} "
                        f"train_t={decision.train_t_stat:.2f} (demand-driven, credit-aligned)",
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
                    "growth_diag.jsonl",
                    "prune_receipts.jsonl",
                ):
                    src_f = args.out_dir / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, args.sync_dir / fname)


if __name__ == "__main__":
    main()
