"""Stage-1 annealed V5 -> V6 language distillation, cross-event training & 5-axis natural growth."""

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

from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _NonRepeatingWindowSampler,
    _split_val_memmap,
)
from taiji.event_graph_v5 import (
    TaijiEventGraphV5,
    annealed_distill_alpha,
    compute_stage1_annealed_byte_distill_loss,
)
from taiji.event_graph_v6 import V6_PRESETS, TaijiEventGraphV6, V6EventGroup
from taiji.v6_growth_controller import V6GrowthConfig, V6MultiAxisGrowthController
from taiji.v6_self_calibration import V6SelfCalibrationConfig, V6SelfCalibrationController

_MHA_QKV_PREFIXES = (
    "wb_q.",
    "wb_k.",
    "wb_v.",
    "wb_u_q.",
    "wb_u_k.",
    "wb_u_v.",
    "expr_ctx_q.",
    "expr_ctx_k_h.",
    "expr_ctx_k_u.",
    "expr_ctx_v_h.",
    "expr_ctx_v_u.",
)
_MHA_OUT_PREFIXES = ("wb_out.", "expr_ctx_out.")


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _load_v5_teacher(ckpt_path: Path, device: torch.device) -> TaijiEventGraphV5:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    teacher = TaijiEventGraphV5.from_capsule(ck["capsule"], device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def _eval_val_v6(
    model: TaijiEventGraphV6,
    val_data: np.ndarray,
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


def _probe_fixed_weight_coherence_v6(
    model: TaijiEventGraphV6,
    train_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
    use_cuda_graph: bool,
) -> tuple[
    dict[int, tuple[torch.Tensor, str]],
    dict[int, tuple[torch.Tensor, str]],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Measure split-half gradient coherence at fixed weights to avoid AdamW step-to-step zigzag."""
    was_training = model.training
    model.train()
    eff_n = max(2, int(n_batches) + (int(n_batches) % 2))
    half = eff_n // 2
    max_start = max(1, len(train_data) - seq_len - 1)
    rng = np.random.default_rng(int(seed))

    group_a: dict[int, tuple[torch.Tensor, str]] = {}
    group_b: dict[int, tuple[torch.Tensor, str]] = {}
    bus_a: torch.Tensor | None = None
    bus_b: torch.Tensor | None = None

    for idx in range(eff_n):
        model.zero_grad(set_to_none=not use_cuda_graph)
        starts = rng.integers(0, max_start, size=int(batch_size))
        arr = np.stack([train_data[int(s) : int(s) + seq_len] for s in starts], axis=0).astype(
            np.int64
        )
        xb = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        inp, tgt = xb[:, :-1], xb[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_stage1_byte_lm(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss.backward()

        target_grp = group_a if idx < half else group_b
        for g_idx, gm in enumerate(model.groups):
            grp = cast(V6EventGroup, gm)
            if grp.W_proj.weight.grad is not None:
                g_vec = grp.W_proj.weight.grad.detach().float()
                src = "w_proj"
            elif grp.P.grad is not None:
                g_vec = grp.P.grad.detach().float()
                src = "p_grad"
            elif grp.R.grad is not None:
                g_vec = grp.R.grad.detach().float()
                src = "r_grad"
            else:
                continue
            if g_idx in target_grp and target_grp[g_idx][1] == src:
                target_grp[g_idx] = (target_grp[g_idx][0] + g_vec, src)
            else:
                target_grp[g_idx] = (g_vec.clone(), src)

        bus_g = None
        if model.expr_lm_head.weight.grad is not None:
            bus_g = model.expr_lm_head.weight.grad.detach().float()
        elif model.wb_out.weight.grad is not None:
            bus_g = model.wb_out.weight.grad.detach().float()
        if bus_g is not None:
            if idx < half:
                bus_a = bus_g.clone() if bus_a is None else (bus_a + bus_g)
            else:
                bus_b = bus_g.clone() if bus_b is None else (bus_b + bus_g)

    inv_half = 1.0 / float(half)
    for d in (group_a, group_b):
        for g_idx, (t_sum, src) in list(d.items()):
            d[g_idx] = (t_sum * inv_half, src)
    if bus_a is not None:
        bus_a = bus_a * inv_half
    if bus_b is not None:
        bus_b = bus_b * inv_half

    model.zero_grad(set_to_none=not use_cuda_graph)
    model.train(was_training)
    return group_a, group_b, bus_a, bus_b


def _rebuild_adamw_preserving_state_v6(
    old_optimizer: torch.optim.Optimizer,
    old_named_params: list[tuple[str, torch.nn.Parameter]],
    model: TaijiEventGraphV6,
    *,
    lr: float,
    weight_decay: float,
    keep_indices_by_group: dict[int, list[int]] | None = None,
    keep_ranks_by_group: dict[int, list[int]] | None = None,
    keep_bus_indices: list[int] | None = None,
    keep_wb_indices: list[int] | None = None,
    keep_ec_indices: list[int] | None = None,
) -> torch.optim.AdamW:
    """Rebuild AdamW preserving optimizer moments across 5-axis growth, pruning & self-calibration excision."""
    old_state_by_name: dict[str, dict[str, Any]] = {}
    for name, old_p in old_named_params:
        st = old_optimizer.state.get(old_p)
        if st:
            old_state_by_name[name] = st

    new_optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    bus_dim_target = len(keep_bus_indices) if keep_bus_indices is not None else None
    for name, new_p in model.named_parameters():
        old_st = old_state_by_name.get(name)
        if not old_st:
            continue
        keep_idx: list[int] | None = None
        keep_rank_idx: list[int] | None = None
        if name.startswith("groups."):
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                gi = int(parts[1])
                if keep_indices_by_group:
                    keep_idx = keep_indices_by_group.get(gi)
                if keep_ranks_by_group:
                    keep_rank_idx = keep_ranks_by_group.get(gi)

        is_gru_3gate = any(tag in name for tag in ("_w_ih", "_w_hh", "_b_ih", "_b_hh"))
        mha_heads = 0
        is_mha_qkv = name.startswith(_MHA_QKV_PREFIXES)
        is_mha_out = name.startswith(_MHA_OUT_PREFIXES)
        if is_mha_qkv or is_mha_out:
            mha_heads = model.expr_ctx_n_heads if name.startswith("expr_ctx_") else model.wb_n_heads

        new_st: dict[str, Any] = {}
        for k, v in old_st.items():
            if not isinstance(v, torch.Tensor):
                new_st[k] = v
            elif v.ndim == 0 or v.shape == new_p.shape:
                new_st[k] = v.clone()
            elif (
                keep_idx is not None
                and keep_rank_idx is not None
                and v.ndim == 2
                and new_p.ndim == 2
                and name.endswith(".W_in")
                and len(keep_idx) == new_p.shape[0]
                and len(keep_rank_idx) == new_p.shape[1]
            ):
                uk = torch.tensor(keep_idx, device=v.device, dtype=torch.long)
                rk = torch.tensor(keep_rank_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(0, uk).index_select(1, rk).clone()
            elif (
                keep_idx is not None
                and keep_rank_idx is not None
                and v.ndim == 2
                and new_p.ndim == 2
                and name.endswith(".W_out")
                and len(keep_rank_idx) == new_p.shape[0]
                and len(keep_idx) == new_p.shape[1]
            ):
                rk = torch.tensor(keep_rank_idx, device=v.device, dtype=torch.long)
                uk = torch.tensor(keep_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(0, rk).index_select(1, uk).clone()
            elif (
                keep_rank_idx is not None
                and v.ndim == 2
                and new_p.ndim == 2
                and name.endswith(".W_out")
                and len(keep_rank_idx) == new_p.shape[0]
                and v.shape[1] == new_p.shape[1]
            ):
                rk = torch.tensor(keep_rank_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(0, rk).clone()
            elif (
                keep_rank_idx is not None
                and v.ndim == 2
                and new_p.ndim == 2
                and name.endswith(".W_in")
                and len(keep_rank_idx) == new_p.shape[1]
                and v.shape[0] == new_p.shape[0]
            ):
                rk = torch.tensor(keep_rank_idx, device=v.device, dtype=torch.long)
                new_st[k] = v.index_select(1, rk).clone()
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
                keep_bus_indices is not None
                and bus_dim_target is not None
                and is_mha_qkv
                and v.ndim == 2
                and new_p.ndim == 2
                and new_p.shape[1] == bus_dim_target
                and v.shape[1] > new_p.shape[1]
            ):
                hk = keep_ec_indices if name.startswith("expr_ctx_") else keep_wb_indices
                if hk is not None and len(hk) == new_p.shape[0]:
                    rt = torch.tensor(hk, device=v.device, dtype=torch.long)
                    ct = torch.tensor(keep_bus_indices, device=v.device, dtype=torch.long)
                    new_st[k] = v.index_select(0, rt).index_select(1, ct).clone()
                else:
                    new_st = {}
                    break
            elif (
                keep_bus_indices is not None
                and bus_dim_target is not None
                and is_mha_out
                and v.ndim == 2
                and new_p.ndim == 2
                and new_p.shape[0] == bus_dim_target
                and v.shape[0] > new_p.shape[0]
            ):
                hk = keep_ec_indices if name.startswith("expr_ctx_") else keep_wb_indices
                if hk is not None and len(hk) == new_p.shape[1]:
                    rt = torch.tensor(keep_bus_indices, device=v.device, dtype=torch.long)
                    ct = torch.tensor(hk, device=v.device, dtype=torch.long)
                    new_st[k] = v.index_select(0, rt).index_select(1, ct).clone()
                else:
                    new_st = {}
                    break
            elif (
                keep_bus_indices is not None
                and bus_dim_target is not None
                and is_gru_3gate
                and v.ndim == new_p.ndim
                and v.shape[0] % 3 == 0
                and new_p.shape[0] == 3 * bus_dim_target
                and v.shape[0] > new_p.shape[0]
            ):
                c_old = v.shape[0] // 3
                bt = torch.tensor(keep_bus_indices, device=v.device, dtype=torch.long)
                chunks = v.split(c_old, dim=0)
                if v.ndim == 2 and new_p.shape[1] == bus_dim_target and v.shape[1] > bus_dim_target:
                    new_st[k] = torch.cat(
                        [ch.index_select(0, bt).index_select(1, bt) for ch in chunks], dim=0
                    ).clone()
                elif v.ndim == 1:
                    new_st[k] = torch.cat([ch.index_select(0, bt) for ch in chunks], dim=0).clone()
                else:
                    new_st = {}
                    break
            elif (
                keep_bus_indices is not None
                and bus_dim_target is not None
                and v.ndim == new_p.ndim
                and all(
                    (o == n) or (o > n and n == bus_dim_target)
                    for o, n in zip(v.shape, new_p.shape, strict=True)
                )
            ):
                bt = torch.tensor(keep_bus_indices, device=v.device, dtype=torch.long)
                res_t = v
                for ax, (o, n) in enumerate(zip(v.shape, new_p.shape, strict=True)):
                    if o > n and n == bus_dim_target:
                        res_t = res_t.index_select(ax, bt)
                new_st[k] = res_t.clone()
            elif (
                name in ("wb_rel_bias", "expr_ctx_rel_bias")
                and v.ndim == 2
                and new_p.ndim == 2
                and v.shape[0] == new_p.shape[0]
                and v.shape[1] > new_p.shape[1]
            ):
                new_st[k] = v[:, : new_p.shape[1]].clone()
            elif (
                is_mha_qkv
                and mha_heads > 0
                and v.ndim == 2
                and new_p.ndim == 2
                and v.shape[0] <= new_p.shape[0]
                and v.shape[1] <= new_p.shape[1]
                and v.shape[0] % mha_heads == 0
                and new_p.shape[0] % mha_heads == 0
            ):
                hd_old, hd_new = v.shape[0] // mha_heads, new_p.shape[0] // mha_heads
                buf = torch.zeros_like(new_p, dtype=v.dtype)
                b_v = buf.view(mha_heads, hd_new, new_p.shape[1])
                v_v = v.view(mha_heads, hd_old, v.shape[1])
                b_v[:, :hd_old, : v.shape[1]] = v_v
                new_st[k] = buf
            elif (
                is_mha_out
                and mha_heads > 0
                and v.ndim == 2
                and new_p.ndim == 2
                and v.shape[0] <= new_p.shape[0]
                and v.shape[1] <= new_p.shape[1]
                and v.shape[1] % mha_heads == 0
                and new_p.shape[1] % mha_heads == 0
            ):
                hd_old, hd_new = v.shape[1] // mha_heads, new_p.shape[1] // mha_heads
                buf = torch.zeros_like(new_p, dtype=v.dtype)
                b_v = buf.view(new_p.shape[0], mha_heads, hd_new)
                v_v = v.view(v.shape[0], mha_heads, hd_old)
                b_v[: v.shape[0], :, :hd_old] = v_v
                new_st[k] = buf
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


def _compute_cross_event_window_loss_v6(
    model: TaijiEventGraphV6, inp: torch.Tensor
) -> dict[str, Any]:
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


def _try_equal_standing_prune_v6(
    *,
    model: TaijiEventGraphV6,
    optimizer: torch.optim.AdamW,
    growth_ctrl: V6MultiAxisGrowthController,
    val_ctrl_data: np.ndarray,
    val_ctrl_batches: int,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    step: int,
    cur_lr: float,
    prune_receipts_path: Path,
    trigger: str,
) -> tuple[TaijiEventGraphV6, torch.optim.AdamW, bool]:
    before_p = model.count_parameters()
    before_units = [cast(V6EventGroup, g).u_g for g in model.groups]
    before_ranks = [cast(V6EventGroup, g).rec_rank for g in model.groups]
    pre_ctrl_loss, _ = _eval_val_v6(
        model,
        val_ctrl_data,
        n_batches=val_ctrl_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
        use_bf16=use_bf16,
    )
    cap_snap = model.export_capsule()
    old_named_params = list(model.named_parameters())

    keep_indices_by_group: dict[int, list[int]] = {}
    keep_ranks_by_group: dict[int, list[int]] = {}
    removed_by_group: dict[int, int] = {}
    removed_ranks_by_group: dict[int, int] = {}
    score_modes: list[str] = []
    old_removed = 0
    new_removed = 0
    for g_i in range(len(model.groups)):
        scores, s_mode = growth_ctrl.get_unit_saliency_scores(model, g_i)
        score_modes.append(s_mode)
        med = float(torch.median(scores).item())
        thresh = float(args.prune_thresh_ratio) * med
        ev = model.prune_units_equal_standing_(
            g_i, scores, threshold=thresh, min_units=int(args.prune_min_units)
        )
        rem_ids = list(ev["removed_unit_ids"])
        if rem_ids:
            removed_by_group[g_i] = len(rem_ids)
            keep_indices_by_group[g_i] = list(ev["keep_indices"])
            old_removed += sum(1 for uid in rem_ids if uid.startswith("u"))
            new_removed += sum(1 for uid in rem_ids if not uid.startswith("u"))

        r_scores, _ = growth_ctrl.get_rank_saliency_scores(model, g_i)
        r_med = float(torch.median(r_scores).item())
        r_thresh = float(args.prune_thresh_ratio) * r_med
        r_ev = model.prune_rec_rank_equal_standing_(g_i, r_scores, threshold=r_thresh, min_rank=8)
        r_rem = list(r_ev["removed_rank_ids"])
        if r_rem:
            removed_ranks_by_group[g_i] = len(r_rem)
            keep_ranks_by_group[g_i] = list(r_ev["keep_indices"])

    total_removed = sum(removed_by_group.values())
    total_ranks_removed = sum(removed_ranks_by_group.values())
    if total_removed + total_ranks_removed == 0:
        growth_ctrl.record_prune_feedback({}, {})
        return model, optimizer, False

    post_ctrl_loss, post_ctrl_bpb = _eval_val_v6(
        model,
        val_ctrl_data,
        n_batches=val_ctrl_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
        use_bf16=use_bf16,
    )
    if post_ctrl_loss > pre_ctrl_loss + float(args.prune_max_val_regress):
        restored = TaijiEventGraphV6.from_capsule(cap_snap, device=device)
        restored_opt = _rebuild_adamw_preserving_state_v6(
            optimizer, list(old_named_params), restored, lr=cur_lr, weight_decay=args.weight_decay
        )
        print(
            f"[v6_stage1] EQUAL_PRUNE_ROLLBACK trigger={trigger} step={step} "
            f"pre_ctrl={pre_ctrl_loss:.4f} post_ctrl={post_ctrl_loss:.4f} "
            f"removed={total_removed} ranks={total_ranks_removed}",
            flush=True,
        )
        return restored, restored_opt, False

    after_p = model.count_parameters()
    after_units = [cast(V6EventGroup, g).u_g for g in model.groups]
    after_ranks = [cast(V6EventGroup, g).rec_rank for g in model.groups]
    new_opt = _rebuild_adamw_preserving_state_v6(
        optimizer,
        old_named_params,
        model,
        lr=cur_lr,
        weight_decay=args.weight_decay,
        keep_indices_by_group=keep_indices_by_group,
        keep_ranks_by_group=keep_ranks_by_group,
    )
    demand_scales = growth_ctrl.record_prune_feedback(keep_indices_by_group, removed_by_group)
    significant_prune = (total_removed + total_ranks_removed >= 8) or (
        abs(post_ctrl_loss - pre_ctrl_loss) >= 5e-4
    )
    if significant_prune:
        growth_ctrl.val_window.clear()
        growth_ctrl.train_window.clear()
    for g_i in set(keep_indices_by_group) | set(keep_ranks_by_group):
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
        "before_ranks": before_ranks,
        "after_ranks": after_ranks,
        "removed_total": total_removed,
        "removed_ranks_total": total_ranks_removed,
        "removed_old": old_removed,
        "removed_new": new_removed,
        "removed_by_group": {str(k): v for k, v in removed_by_group.items()},
        "removed_ranks_by_group": {str(k): v for k, v in removed_ranks_by_group.items()},
        "demand_scales": {str(k): round(v, 3) for k, v in demand_scales.items()},
    }
    print(
        f"[v6_stage1] EQUAL_PRUNE trigger={trigger} mode={mode_str} step={step} "
        f"params={before_p}->{after_p} units={before_units}->{after_units} "
        f"ranks={before_ranks}->{after_ranks} "
        f"removed={total_removed}(+{total_ranks_removed}r) (old={old_removed}, new={new_removed}) "
        f"ctrl_val={pre_ctrl_loss:.4f}->{post_ctrl_loss:.4f} (bpb={post_ctrl_bpb:.4f})",
        flush=True,
    )
    with prune_receipts_path.open("a", encoding="utf-8") as ph:
        ph.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
    return model, new_opt, True


def _clear_non_graph_grads_v6(
    model: TaijiEventGraphV6, graph_params: set[torch.nn.Parameter]
) -> None:
    for p in model.parameters():
        if p not in graph_params and p.grad is not None:
            p.grad = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 V5->V6 annealed byte distillation & 5-axis natural growth"
    )
    parser.add_argument("--preset", choices=sorted(V6_PRESETS), default="v6_seed_small")
    parser.add_argument(
        "--teacher-ckpt", type=Path, default=Path("data/v5_stage1_l4_r11/best_v5.pt")
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--val-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/v6_stage1_l4"))
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--max-wall-s", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha-start", type=float, default=0.35)
    parser.add_argument("--anneal-end-frac", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--warmstart-organ", action="store_true", default=True)
    parser.add_argument("--no-warmstart-organ", action="store_false", dest="warmstart_organ")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--val-select-batches", type=int, default=None)
    parser.add_argument("--val-ctrl-batches", type=int, default=None)
    parser.add_argument("--continue-lr-schedule", action="store_true")
    parser.add_argument("--total-lr-steps", type=int, default=None)
    parser.add_argument("--cross-event-every", type=int, default=20)
    parser.add_argument("--cross-event-weight", type=float, default=0.15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261208)

    # 5-axis natural growth arguments
    parser.add_argument("--no-auto-grow", action="store_true")
    parser.add_argument("--grow-window", type=int, default=8)
    parser.add_argument("--grow-cooldown", type=int, default=6)
    parser.add_argument("--grow-min-gain", type=float, default=3e-4)
    parser.add_argument("--grow-pressure-threshold", type=float, default=0.45)
    parser.add_argument("--grow-min-unit-util", type=float, default=0.85)
    parser.add_argument("--grow-min-coherence", type=float, default=0.15)
    parser.add_argument("--grow-min-post-gain", type=float, default=5e-4)
    parser.add_argument("--grow-max-ineffective", type=int, default=2)
    parser.add_argument("--grow-unlock-val-shift", type=float, default=0.05)
    parser.add_argument("--grow-max-params", type=int, default=48000000)
    parser.add_argument("--grow-max-units-delta", type=int, default=16)
    parser.add_argument("--grow-max-d-model", type=int, default=768)
    parser.add_argument("--grow-bus-step", type=int, default=16)
    parser.add_argument("--grow-max-serial-stages", type=int, default=8)
    parser.add_argument("--grow-max-expr-layers", type=int, default=6)
    parser.add_argument("--grow-max-wb-cap", type=int, default=512)
    parser.add_argument("--grow-probe-batches", type=int, default=4)

    # Equal-standing pruning & decoupled self-calibration arguments
    parser.add_argument("--enable-equal-prune", action="store_true")
    parser.add_argument("--prune-on-resume", action="store_true")
    parser.add_argument("--prune-thresh-ratio", type=float, default=0.15)
    parser.add_argument("--prune-min-units", type=int, default=48)
    parser.add_argument("--prune-every-evals", type=int, default=16)
    parser.add_argument("--prune-grace-evals", type=int, default=20)
    parser.add_argument("--prune-max-val-regress", type=float, default=0.005)
    parser.add_argument("--no-self-calibration", action="store_true")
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
    val_select_batches = int(args.val_select_batches or args.val_batches)
    val_ctrl_batches = int(args.val_ctrl_batches or max(2, int(args.val_batches)))

    start_step = 0
    best_val = float("inf")
    resumed_ck: dict[str, Any] | None = None
    if args.resume is not None and args.resume.is_file():
        resumed_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = TaijiEventGraphV6.from_capsule(resumed_ck["capsule"], device=device)
        start_step = int(resumed_ck.get("opt_step", 0))
        warmstart_info: dict[str, Any] = {"resumed_from": str(args.resume)}
    else:
        model = TaijiEventGraphV6(V6_PRESETS[args.preset], dtype=torch.float32).to(device)
        warmstart_info = {"fresh_seed": args.preset}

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

    init_alpha = annealed_distill_alpha(
        sched_offset,
        sched_total,
        alpha_start=args.alpha_start,
        anneal_end_frac=args.anneal_end_frac,
    )
    teacher: TaijiEventGraphV5 | None = None
    if init_alpha > 0.0 or (resumed_ck is None and args.warmstart_organ):
        if args.teacher_ckpt.is_file():
            teacher = _load_v5_teacher(args.teacher_ckpt, device)
            if resumed_ck is None and args.warmstart_organ:
                warmstart_info["organ_warmstart"] = model.text_organ.warmstart_from_v5_organ_(
                    teacher.text_organ
                )
            if init_alpha <= 0.0:
                teacher = None
        elif init_alpha > 0.0:
            print(
                f"[v6_stage1] WARNING: alpha={init_alpha:.3f} > 0 but teacher checkpoint "
                f"not found at {args.teacher_ckpt}; training without teacher KL",
                flush=True,
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resumed_ck is not None and isinstance(resumed_ck.get("optimizer_state_dict"), dict):
        try:
            optimizer.load_state_dict(resumed_ck["optimizer_state_dict"])
        except ValueError:
            print(
                "[v6_stage1] optimizer state skipped due to shape change; fresh AdamW initialized",
                flush=True,
            )

    if resumed_ck is not None:
        torch.manual_seed(args.seed + start_step)
        init_val_loss, init_val_bpb = _eval_val_v6(
            model,
            val_select,
            n_batches=val_select_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            use_bf16=use_bf16,
        )
        best_val = init_val_loss
        ckpt_best = resumed_ck.get("best_val_loss")
        if (
            (args.out_dir / "best_v6.pt").is_file()
            and isinstance(ckpt_best, (int, float))
            and math.isfinite(float(ckpt_best))
        ):
            best_val = min(best_val, float(ckpt_best))
        print(
            f"[v6_stage1] resume_baseline step={start_step} val={init_val_loss:.4f} bpb={init_val_bpb:.4f}",
            flush=True,
        )

    sampler = _NonRepeatingWindowSampler(
        len(train_data), args.seq_len, seed=args.seed + start_step * 1_000_003
    )
    if resumed_ck is not None and isinstance(resumed_ck.get("sampler_state"), dict):
        sampler.load_state_dict(resumed_ck["sampler_state"])

    grow_cfg = V6GrowthConfig(
        window_size=max(4, int(args.grow_window)),
        cooldown_evals=max(1, int(args.grow_cooldown)),
        min_val_slope=float(args.grow_min_gain),
        pressure_threshold=float(args.grow_pressure_threshold),
        min_unit_util=float(args.grow_min_unit_util),
        min_grad_coherence=float(args.grow_min_coherence),
        min_post_growth_gain=float(args.grow_min_post_gain),
        max_consecutive_ineffective_growths=int(args.grow_max_ineffective),
        unlock_val_shift=float(args.grow_unlock_val_shift),
        max_params=int(args.grow_max_params),
        max_units_per_group_delta=max(4, int(args.grow_max_units_delta)),
        max_d_model=int(args.grow_max_d_model),
        bus_dim_step=int(args.grow_bus_step),
        max_serial_stages=int(args.grow_max_serial_stages),
        max_expr_layers=int(args.grow_max_expr_layers),
        max_wb_cap=int(args.grow_max_wb_cap),
    )
    growth_ctrl = V6MultiAxisGrowthController(len(model.groups), grow_cfg)

    print(
        f"[v6_stage1] start device={device} bf16={use_bf16} preset={args.preset} "
        f"topo={model.topology_summary()} start_step={start_step} target_steps={args.steps} "
        f"max_wall_s={args.max_wall_s:.0f} sched=(offset={sched_offset}/{sched_total} peak={eff_peak_lr:.2e}) "
        f"distill_alpha={init_alpha:.3f} teacher_loaded={teacher is not None} warmstart={warmstart_info}",
        flush=True,
    )

    metrics_path = args.out_dir / "metrics.jsonl"
    growth_receipts_path = args.out_dir / "growth_receipts.jsonl"
    growth_diag_path = args.out_dir / "growth_diag.jsonl"
    prune_receipts_path = args.out_dir / "prune_receipts.jsonl"
    calibration_receipts_path = args.out_dir / "calibration_receipts.jsonl"
    calib_ctrl: V6SelfCalibrationController | None = (
        None
        if (args.no_auto_grow or args.no_self_calibration)
        else V6SelfCalibrationController(
            V6SelfCalibrationConfig(cross_event_weight=float(args.cross_event_weight))
        )
    )
    cw_probe_bsz = max(2, min(4, int(args.batch_size)))
    cw_probe_rows = []
    for _bi in range(cw_probe_bsz):
        _s0 = (_bi * args.seq_len) % max(1, len(val_ctrl) - args.seq_len)
        cw_probe_rows.append(val_ctrl[_s0 : _s0 + args.seq_len].astype(np.int64))
    cw_probe_xb = torch.from_numpy(np.stack(cw_probe_rows, axis=0)).to(
        device=device, dtype=torch.long
    )

    @torch.no_grad()
    def _eval_joint_for_calibration() -> float:
        was_tr = model.training
        model.eval()
        v_loss, _ = _eval_val_v6(
            model,
            val_ctrl,
            n_batches=val_ctrl_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            use_bf16=use_bf16,
        )
        if float(args.cross_event_weight) > 0.0 and int(cw_probe_xb.shape[1]) > 4:
            cw_out = _compute_cross_event_window_loss_v6(model, cw_probe_xb[:, :-1])
            v_loss = v_loss + float(args.cross_event_weight) * float(cw_out["loss"].item())
        model.train(was_tr)
        return float(v_loss)

    if resumed_ck is not None and args.prune_on_resume:
        model, optimizer, _ = _try_equal_standing_prune_v6(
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

    def _build_ckpt_payload(
        step_val: int, sched_step_val: int, val_loss_val: float, val_bpb_val: float
    ) -> dict[str, Any]:
        return {
            "schema": "taiji-v6-stage1-checkpoint-v1",
            "preset": args.preset,
            "opt_step": step_val,
            "val_loss": val_loss_val,
            "val_bpb": val_bpb_val,
            "best_val_loss": min(best_val, val_loss_val),
            "distill_meta": {
                "teacher_ckpt": str(args.teacher_ckpt),
                "alpha_start": args.alpha_start,
                "anneal_end_frac": args.anneal_end_frac,
                "temperature": args.temperature,
                "warmstart": warmstart_info,
            },
            "capsule": model.export_capsule(),
            "optimizer_state_dict": optimizer.state_dict(),
            "sampler_state": sampler.state_dict(),
            "lr_schedule_state": {
                "sched_step": sched_step_val,
                "total_steps": sched_total,
                "warmup_steps": eff_warmup,
                "peak_lr": eff_peak_lr,
                "min_lr": eff_min_lr,
            },
        }

    def _sync_out_dir() -> None:
        if args.sync_dir is None:
            return
        args.sync_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "latest_v6.pt",
            "best_v6.pt",
            "metrics.jsonl",
            "growth_receipts.jsonl",
            "growth_diag.jsonl",
            "prune_receipts.jsonl",
            "calibration_receipts.jsonl",
        ):
            src_f = args.out_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, args.sync_dir / fname)

    t0 = time.perf_counter()
    bytes_done = 0
    eval_counter = 0
    evals_since_growth = int(args.prune_grace_evals)
    last_step = start_step
    last_sched_step = sched_offset
    last_val_loss = best_val
    last_val_bpb = (best_val / math.log(2.0)) if math.isfinite(best_val) else float("inf")

    use_cuda_graph = bool(args.cuda_graph and device.type == "cuda")
    cg_graph: torch.cuda.CUDAGraph | None = None
    cg_static_inp: torch.Tensor | None = None
    cg_static_tgt: torch.Tensor | None = None
    cg_static_loss: torch.Tensor | None = None
    cg_static_ce: torch.Tensor | None = None
    cg_grad_params: set[torch.nn.Parameter] = set()
    cg_warmup_done = 0

    def _invalidate_cuda_graph() -> None:
        nonlocal cg_graph, cg_static_inp, cg_static_tgt, cg_static_loss, cg_static_ce, cg_warmup_done
        cg_graph = None
        cg_static_inp = None
        cg_static_tgt = None
        cg_static_loss = None
        cg_static_ce = None
        cg_grad_params.clear()
        cg_warmup_done = 0

    model.train()
    try:
        for local_idx in range(1, args.steps + 1):
            step = start_step + local_idx
            sched_step = sched_offset + local_idx
            cur_lr = _compute_scheduled_lr(
                sched_step, sched_total, eff_warmup, eff_peak_lr, eff_min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            alpha = annealed_distill_alpha(
                sched_step - 1,
                sched_total,
                alpha_start=args.alpha_start,
                anneal_end_frac=args.anneal_end_frac,
            )
            if teacher is not None and alpha <= 0.0:
                teacher = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"[v6_stage1] teacher unloaded at step={step} (alpha annealed to 0.0)",
                    flush=True,
                )

            batch = sampler.sample_batch(train_data, args.batch_size, device)
            inp, tgt = batch[:, :-1], batch[:, 1:]

            teacher_logits: torch.Tensor | None = None
            if teacher is not None and alpha > 0.0:
                with (
                    torch.no_grad(),
                    torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ),
                ):
                    teacher_logits = teacher.forward_stage1_byte_lm(inp)

            do_cross_event = (
                int(args.cross_event_every) > 0 and local_idx % int(args.cross_event_every) == 0
            )
            cw_loss_val = 0.0
            can_use_cg = (
                use_cuda_graph and teacher_logits is None and alpha <= 0.0 and not do_cross_event
            )

            ran_via_cg = False
            if (
                can_use_cg
                and cg_graph is not None
                and cg_static_inp is not None
                and cg_static_tgt is not None
            ):
                cg_static_inp.copy_(inp)
                cg_static_tgt.copy_(tgt)
                cg_graph.replay()
                assert cg_static_loss is not None and cg_static_ce is not None
                losses = {
                    "loss": cg_static_loss,
                    "ce_loss": cg_static_ce,
                    "kl_loss": torch.zeros((), device=device),
                }
                ran_via_cg = True
            elif can_use_cg and cg_warmup_done >= 2:
                try:
                    capture_stream = torch.cuda.Stream()
                    cg_static_inp = inp.clone()
                    cg_static_tgt = tgt.clone()
                    torch.cuda.synchronize()
                    capture_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            optimizer.zero_grad(set_to_none=False)
                            with torch.amp.autocast(
                                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
                            ):
                                _wl = model.forward_stage1_byte_lm(cg_static_inp)
                                _wloss = compute_stage1_annealed_byte_distill_loss(
                                    _wl,
                                    cg_static_tgt,
                                    None,
                                    alpha=0.0,
                                    temperature=args.temperature,
                                )
                            _wloss["loss"].backward()
                            del _wl, _wloss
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
                        f"[v6_stage1] CUDA_GRAPH captured at step={step} (shape={tuple(inp.shape)})",
                        flush=True,
                    )
                except RuntimeError as exc:
                    print(f"[v6_stage1] CUDA_GRAPH capture failed ({exc}); using eager", flush=True)
                    use_cuda_graph = False
                    _invalidate_cuda_graph()

            if not ran_via_cg:
                optimizer.zero_grad(set_to_none=not use_cuda_graph)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    v6_logits = model.forward_stage1_byte_lm(inp)
                    losses = compute_stage1_annealed_byte_distill_loss(
                        v6_logits, tgt, teacher_logits, alpha=alpha, temperature=args.temperature
                    )
                    total_loss = losses["loss"]
                    if do_cross_event:
                        cw_res = _compute_cross_event_window_loss_v6(model, inp)
                        total_loss = total_loss + float(args.cross_event_weight) * cw_res["loss"]
                        cw_loss_val = float(cw_res["loss"].detach().item())
                total_loss.backward()
                if can_use_cg:
                    cg_warmup_done += 1

            if not args.no_auto_grow or args.enable_equal_prune:
                growth_ctrl.observe_step(model, float(losses["ce_loss"].item()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_step = step
            last_sched_step = sched_step
            if use_cuda_graph and do_cross_event:
                if cg_graph is not None:
                    _clear_non_graph_grads_v6(model, cg_grad_params)
                else:
                    optimizer.zero_grad(set_to_none=True)

            bytes_done += int(inp.numel())
            hit_wall_limit = args.max_wall_s > 0.0 and (time.perf_counter() - t0) >= float(
                args.max_wall_s
            )
            if (
                local_idx == 1
                or local_idx % args.eval_every == 0
                or local_idx == args.steps
                or hit_wall_limit
            ):
                elapsed = max(1e-6, time.perf_counter() - t0)
                bps = bytes_done / elapsed
                val_loss, val_bpb = _eval_val_v6(
                    model,
                    val_select,
                    n_batches=val_select_batches,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                    use_bf16=use_bf16,
                )
                ctrl_val_loss, _ = _eval_val_v6(
                    model,
                    val_ctrl,
                    n_batches=val_ctrl_batches,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                    use_bf16=use_bf16,
                )
                last_val_loss = val_loss
                last_val_bpb = val_bpb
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
                    f"[v6_stage1] step={step} bps={bps:.1f} lr={cur_lr:.2e} alpha={alpha:.3f} "
                    f"ce={rec['ce_loss']:.4f} kl={rec['kl_loss']:.4f} cw={cw_loss_val:.4f} "
                    f"val={val_loss:.4f} bpb={val_bpb:.4f} ctrl={ctrl_val_loss:.4f}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                ckpt_payload = _build_ckpt_payload(step, sched_step, val_loss, val_bpb)
                _atomic_torch_save(ckpt_payload, args.out_dir / "latest_v6.pt")
                if val_loss < best_val:
                    best_val = val_loss
                    _atomic_torch_save(ckpt_payload, args.out_dir / "best_v6.pt")

                pruned_this_eval = False
                grew_this_eval = False
                calibrated_excised_this_eval = False
                if local_idx % args.eval_every == 0 and not hit_wall_limit:
                    eval_counter += 1
                    evals_since_growth += 1
                    calib_active = calib_ctrl is not None and calib_ctrl.has_active_calibration()
                    if (
                        args.enable_equal_prune
                        and not calib_active
                        and eval_counter % max(1, int(args.prune_every_evals)) == 0
                        and evals_since_growth >= int(args.prune_grace_evals)
                        and growth_ctrl.cooldown_rem == 0
                    ):
                        prev_model = model
                        model, optimizer, pruned_this_eval = _try_equal_standing_prune_v6(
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
                        if pruned_this_eval or (model is not prev_model):
                            _invalidate_cuda_graph()

                if (
                    calib_ctrl is not None
                    and local_idx > 1
                    and not pruned_this_eval
                    and not hit_wall_limit
                    and calib_ctrl.has_active_calibration()
                ):
                    pre_cal_named = list(model.named_parameters())
                    cal_res = calib_ctrl.step_calibration(
                        model, _eval_joint_for_calibration, step=step
                    )
                    for exc_ev in cal_res.get("excisions", []):
                        calibrated_excised_this_eval = True
                        _invalidate_cuda_graph()
                        optimizer = _rebuild_adamw_preserving_state_v6(
                            optimizer,
                            pre_cal_named,
                            model,
                            lr=cur_lr,
                            weight_decay=args.weight_decay,
                            keep_bus_indices=exc_ev.get("keep_bus_indices"),
                            keep_wb_indices=exc_ev.get("keep_wb_indices"),
                            keep_ec_indices=exc_ev.get("keep_ec_indices"),
                        )
                        pre_cal_named = list(model.named_parameters())
                        print(
                            f"[v6_stage1] CALIBRATION_EXCISE axis={exc_ev.get('axis')} step={step} "
                            f"params={exc_ev.get('before_params')}->{exc_ev.get('after_params')}",
                            flush=True,
                        )
                    for done_t in cal_res.get("completed_tasks", []):
                        new_sc = growth_ctrl.record_calibration_feedback(
                            str(done_t["axis"]), float(done_t["retained_ratio"])
                        )
                        done_t["new_stride_scale"] = round(new_sc, 4)
                    if cal_res.get("transitions") or cal_res.get("completed_tasks"):
                        with calibration_receipts_path.open("a", encoding="utf-8") as ch:
                            ch.write(json.dumps(cal_res, ensure_ascii=False) + "\n")

                if (
                    not args.no_auto_grow
                    and local_idx > 1
                    and not pruned_this_eval
                    and not calibrated_excised_this_eval
                    and not hit_wall_limit
                ):
                    if int(args.grow_probe_batches) > 0:
                        g_half_a, g_half_b, bus_half_a, bus_half_b = (
                            _probe_fixed_weight_coherence_v6(
                                model,
                                train_data,
                                n_batches=int(args.grow_probe_batches),
                                batch_size=args.batch_size,
                                seq_len=args.seq_len,
                                device=device,
                                use_bf16=use_bf16,
                                seed=args.seed + step * 31 + 17,
                                use_cuda_graph=use_cuda_graph,
                            )
                        )
                        growth_ctrl.observe_static_probe(
                            g_half_a, g_half_b, bus_half_a=bus_half_a, bus_half_b=bus_half_b
                        )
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
                    c_summary = {
                        str(k): round(v, 4) for k, v in sorted(decision.group_coherences.items())
                    }
                    coh_mode = "static_probe" if growth_ctrl.has_static_probe() else "step_ema"
                    diag_rec = {
                        "step": step,
                        "ctrl_val_loss": round(ctrl_val_loss, 4),
                        "should_grow": bool(decision.should_grow),
                        "axis": decision.axis,
                        "reason": str(decision.reason),
                        "coh_mode": coh_mode,
                        "group_pressures": p_summary,
                        "group_coherences": c_summary,
                        "bus_coherence": round(decision.bus_coherence, 4),
                        "locked_axes": decision.locked_axes,
                        "val_slope": round(decision.val_slope, 6),
                        "val_t_stat": round(decision.val_t_stat, 3),
                    }
                    print(
                        f"[v6_stage1] grow_diag step={step} axis={decision.axis} reason={decision.reason} "
                        f"coh_mode={coh_mode} p={p_summary} coh={c_summary} "
                        f"bus_coh={decision.bus_coherence:.3f} locked={decision.locked_axes}",
                        flush=True,
                    )
                    with growth_diag_path.open("a", encoding="utf-8") as dh:
                        dh.write(json.dumps(diag_rec, ensure_ascii=False) + "\n")

                    if decision.should_grow:
                        rebounded = False
                        if calib_ctrl is not None and calib_ctrl.has_resting_capacity():
                            reb_res = calib_ctrl.try_rebound_resting_(
                                model, step=step, prefer_axis=decision.axis
                            )
                            if reb_res.get("rebounded"):
                                rebounded = True
                                growth_ctrl.val_window.clear()
                                growth_ctrl.train_window.clear()
                                growth_ctrl.cooldown_rem = growth_ctrl.cfg.cooldown_evals
                                grew_this_eval = True
                                print(
                                    f"[v6_stage1] CALIBRATION_REBOUND step={step} changes={reb_res['changes']}",
                                    flush=True,
                                )
                                with calibration_receipts_path.open("a", encoding="utf-8") as ch:
                                    ch.write(
                                        json.dumps({"step": step, **reb_res}, ensure_ascii=False)
                                        + "\n"
                                    )
                        if not rebounded:
                            _invalidate_cuda_graph()
                            old_named_params = list(model.named_parameters())
                            applied = growth_ctrl.apply_growth_plan(
                                model, decision, seed=args.seed + step
                            )
                            optimizer = _rebuild_adamw_preserving_state_v6(
                                optimizer,
                                old_named_params,
                                model,
                                lr=cur_lr,
                                weight_decay=args.weight_decay,
                            )
                            growth_ctrl.record_growth_applied(decision, val_loss=ctrl_val_loss)
                            if calib_ctrl is not None:
                                calib_ctrl.register_growth(
                                    model,
                                    decision.axis,
                                    applied,
                                    step=step,
                                    pre_growth_val=ctrl_val_loss,
                                )
                            evals_since_growth = 0
                            grew_this_eval = True
                            g_rec = {
                                "step": step,
                                "val_loss": round(val_loss, 4),
                                "val_bpb": round(val_bpb, 4),
                                **applied,
                                "deltas": {str(k): v for k, v in sorted(decision.deltas.items())},
                                "scalar_delta": int(decision.scalar_delta),
                                "group_pressures": p_summary,
                                "group_coherences": c_summary,
                                "bus_coherence": round(decision.bus_coherence, 4),
                            }
                            print(
                                f"[v6_stage1] NATURAL_GROWTH axis={decision.axis} step={step} "
                                f"params={applied['before_params']}->{applied['after_params']} "
                                f"topo={applied['topology']}",
                                flush=True,
                            )
                            with growth_receipts_path.open("a", encoding="utf-8") as gh:
                                gh.write(json.dumps(g_rec, ensure_ascii=False) + "\n")

                if pruned_this_eval or grew_this_eval or calibrated_excised_this_eval:
                    _atomic_torch_save(
                        _build_ckpt_payload(step, sched_step, val_loss, val_bpb),
                        args.out_dir / "latest_v6.pt",
                    )
                _sync_out_dir()
                if hit_wall_limit:
                    print(
                        f"[v6_stage1] wall_limit_reached step={step} "
                        f"elapsed={elapsed:.1f}s/{float(args.max_wall_s):.1f}s; stopping cleanly",
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        if last_step > start_step:
            _atomic_torch_save(
                _build_ckpt_payload(last_step, last_sched_step, last_val_loss, last_val_bpb),
                args.out_dir / "latest_v6.pt",
            )
            _sync_out_dir()
        print(f"[v6_stage1] interrupted at step={last_step}; saved latest_v6.pt", flush=True)
        return


if __name__ == "__main__":
    main()
