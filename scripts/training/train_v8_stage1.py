"""Stage-1 from-zero V8 training, cross-event training & multi-axis growth.

The schedule SHAPE mirrors the frozen v7 stage-1 vehicle (owner ruling
2026-12-13, design v1.6 R31): same data curriculum, same byte-budget cadence,
same loss stack (byte CE + cross-event pairs + Matryoshka elastic
self-distillation + option losses), same LR cosine, same eval/prune/calibration
cadence.  What is NOT inherited: the V6 teacher machinery (from-zero means
alpha == 0 from step 0 - no teacher logits, no organ warmstart, no old
checkpoints), the V7 newborn-slice warmup for units (a twin birth carries
inherited moments + its own boost from step 1), and the lineage-seeded
controller state (the controller is PERSISTED in the checkpoint).

V8 growth loop: evaluate_and_plan -> apply_growth_plan (Theorem-1 twin births
dispatch straight to event_core) -> optimizer rebuild -> inherit_twin_moments /
register_twin_boost -> receipts.  Settlement at eval cadence:
twin_pairs_due -> per-batch live losses -> in-place merged probe -> per-batch
merged losses -> settle_pair (keep / merge / merge_undiff / defer,
eps_noise = max(eps_fp, 2*SE)); a structural verdict rebuilds the optimizer.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import json
import math
import os
import shutil
import signal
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
from taiji.event_graph_v5 import compute_stage1_annealed_byte_distill_loss
from taiji.v8 import (
    TaijiEventGraphV8,
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
    V8AnalyticSeedConfig,
    V8CorpusTopologySpec,
    build_v8_analytic_seed_,
    build_v8_corpus_seed_model,
    derive_v8_corpus_topology,
)
from taiji.v8.config import V7_PRESETS
from taiji.v8.elastic import V7SerialResidualBlock, project_elastic_gradients_
from taiji.v8.event_core import compute_event_core_p_decorr_loss
from taiji.v8.homeostasis import V7HomeostasisController, V7SelfCalibrationConfig

_MHA_QKV_PREFIXES = (
    "wb_q.",
    "wb_k.",
    "wb_v.",
    "wb_u_q.",
    "wb_u_k.",
    "wb_u_v.",
    "expr_plane.ctx_q.",
    "expr_plane.ctx_k_h.",
    "expr_plane.ctx_k_u.",
    "expr_plane.ctx_v_h.",
    "expr_plane.ctx_v_u.",
)
_MHA_OUT_PREFIXES = ("wb_out.", "expr_plane.ctx_out.")


def _cuda_native_bf16_supported() -> bool:
    """Return True only when CUDA hardware natively accelerates BF16 (SM >= 8.0)."""
    if not torch.cuda.is_available():
        return False
    try:
        major = int(getattr(torch.cuda.get_device_properties(0), "major", 0))
    except Exception:
        return False
    if major < 8:
        return False
    bf16_cuda_fn = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(bf16_cuda_fn):
        return False
    try:
        return bool(bf16_cuda_fn(including_emulation=False))
    except TypeError:
        return bool(bf16_cuda_fn())


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


class _HostBatchBuffer:
    """Double-buffered preallocated (pinned on CUDA) host batch staging buffer."""

    def __init__(self, batch_size: int, seq_len: int, *, device: torch.device) -> None:
        self.batch_size = max(1, int(batch_size))
        self.seq_len = max(1, int(seq_len))
        self.pin_memory = bool(device.type == "cuda")
        self._slots: list[tuple[torch.Tensor, np.ndarray]] = []
        self._cursor = 0
        self._alloc(self.batch_size, self.seq_len)

    def _alloc(self, batch_size: int, seq_len: int) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self._slots.clear()
        for _ in range(2):
            if self.pin_memory:
                try:
                    t = torch.empty(
                        (self.batch_size, self.seq_len), dtype=torch.long, pin_memory=True
                    )
                except (RuntimeError, AssertionError):
                    self.pin_memory = False
                    t = torch.empty((self.batch_size, self.seq_len), dtype=torch.long)
            else:
                t = torch.empty((self.batch_size, self.seq_len), dtype=torch.long)
            self._slots.append((t, t.numpy()))
        self._cursor = 0

    def _ensure_shape(self, batch_size: int, seq_len: int) -> None:
        if batch_size != self.batch_size or seq_len != self.seq_len:
            self._alloc(batch_size, seq_len)

    def fill_starts(
        self,
        data: np.ndarray,
        starts: list[int] | tuple[int, ...],
        *,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        self._ensure_shape(len(starts), int(seq_len))
        buf_t, buf_np = self._slots[self._cursor]
        self._cursor ^= 1
        sl = self.seq_len
        for idx, s in enumerate(starts):
            s_i = int(s)
            buf_np[idx] = data[s_i : s_i + sl]
        if device.type == "cuda":
            return buf_t.to(device=device, dtype=torch.long, non_blocking=True)
        return buf_t

    def sample_into(
        self,
        sampler: _NonRepeatingWindowSampler,
        data: np.ndarray,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        starts = sampler.next_starts(batch_size)
        return self.fill_starts(data, starts, seq_len=sampler.seq_len, device=device)


def _build_adamw_v8(
    params_or_groups: Any,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    if device.type == "cuda":
        for use_fused, use_foreach in ((True, None), (None, True), (None, None)):
            try:
                return torch.optim.AdamW(
                    params_or_groups,
                    lr=lr,
                    weight_decay=weight_decay,
                    fused=use_fused,
                    foreach=use_foreach,
                )
            except (RuntimeError, TypeError, ValueError):
                continue
    return torch.optim.AdamW(params_or_groups, lr=lr, weight_decay=weight_decay)


def _collect_optimizer_param_names(
    model: TaijiEventGraphV8, optimizer: torch.optim.Optimizer
) -> list[list[str]]:
    """Map optimizer param groups to `model.named_parameters()` names for safe resume."""
    id_to_name = {id(p): name for name, p in model.named_parameters()}
    return [
        [id_to_name.get(id(p), "") for p in pg.get("params", [])] for pg in optimizer.param_groups
    ]


def _sync_adamw_state_devices(optimizer: torch.optim.Optimizer) -> None:
    """Ensure AdamW state tensors (especially `step` for CUDA fused=True) match param device."""
    for pg in optimizer.param_groups:
        need_cuda_step = bool(pg.get("fused", False)) or bool(pg.get("capturable", False))
        for p in pg.get("params", []):
            st = optimizer.state.get(p)
            if not isinstance(st, dict) or not st:
                continue
            dev = p.device
            for k, v in list(st.items()):
                if not isinstance(v, torch.Tensor):
                    continue
                if k == "step":
                    if (
                        need_cuda_step
                        and dev.type == "cuda"
                        and (v.device != dev or v.dtype != torch.float32)
                    ):
                        st[k] = v.to(device=dev, dtype=torch.float32)
                elif v.device != dev:
                    st[k] = v.to(device=dev)


def _load_optimizer_state_preserving_moments(
    model: TaijiEventGraphV8,
    optimizer: torch.optim.AdamW,
    saved_opt_state: dict[str, Any],
    saved_param_names: Any = None,
) -> tuple[bool, int]:
    """Restore AdamW moments on resume even after multi-group growth rebuilds."""
    saved_pgs = saved_opt_state.get("param_groups", [])
    saved_state = saved_opt_state.get("state", {})
    if not isinstance(saved_pgs, list) or not isinstance(saved_state, dict):
        return False, 0

    orig_pg_flags = [
        (pg.get("fused"), pg.get("foreach"), pg.get("capturable")) for pg in optimizer.param_groups
    ]

    if isinstance(saved_param_names, list) and len(saved_param_names) == len(saved_pgs):
        saved_by_name: dict[str, dict[str, Any]] = {}
        for pg_names, pg in zip(saved_param_names, saved_pgs, strict=True):
            if not isinstance(pg_names, list) or not isinstance(pg, dict):
                continue
            pg_pids = pg.get("params", [])
            if len(pg_names) != len(pg_pids):
                continue
            for p_name, pid in zip(pg_names, pg_pids, strict=True):
                if not isinstance(p_name, str) or not p_name:
                    continue
                st = saved_state.get(pid)
                if st is None:
                    st = saved_state.get(str(pid))
                if isinstance(st, dict) and st:
                    saved_by_name[p_name] = st

        named_params = list(model.named_parameters())
        new_state: dict[int, dict[str, Any]] = {}
        restored = 0
        for idx, (name, p) in enumerate(named_params):
            st = saved_by_name.get(name)
            if not st:
                continue
            valid = True
            cloned_st: dict[str, Any] = {}
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    if v.ndim > 0 and tuple(v.shape) != tuple(p.shape):
                        valid = False
                        break
                    cloned_st[k] = v.clone()
                else:
                    cloned_st[k] = v
            if valid:
                new_state[idx] = cloned_st
                restored += 1

        cur_sd = optimizer.state_dict()
        if not cur_sd.get("param_groups"):
            return False, 0
        base_pg = dict(cur_sd["param_groups"][0])
        base_pg["params"] = list(range(len(named_params)))
        try:
            optimizer.load_state_dict({"state": new_state, "param_groups": [base_pg]})
            for pg, (f_val, fe_val, cap_val) in zip(
                optimizer.param_groups, orig_pg_flags, strict=False
            ):
                if f_val is not None:
                    pg["fused"] = f_val
                if fe_val is not None:
                    pg["foreach"] = fe_val
                if cap_val is not None:
                    pg["capturable"] = cap_val
            _sync_adamw_state_devices(optimizer)
            return True, restored
        except (ValueError, RuntimeError):
            return False, 0

    if len(saved_pgs) != len(optimizer.param_groups):
        return False, 0
    try:
        optimizer.load_state_dict(saved_opt_state)
        for pg, (f_val, fe_val, cap_val) in zip(
            optimizer.param_groups, orig_pg_flags, strict=False
        ):
            if f_val is not None:
                pg["fused"] = f_val
            if fe_val is not None:
                pg["foreach"] = fe_val
            if cap_val is not None:
                pg["capturable"] = cap_val
        _sync_adamw_state_devices(optimizer)
        return True, len(saved_state)
    except (ValueError, RuntimeError):
        return False, 0


@torch.inference_mode()
def _eval_val_v7(
    model: TaijiEventGraphV8,
    val_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float]:
    was_tr = model.training
    model.eval()
    total_loss = 0.0
    stride = max(1, (len(val_data) - seq_len - 1) // max(1, n_batches * batch_size))
    count = 0
    batch_buf = _HostBatchBuffer(batch_size, seq_len, device=device)
    mod = max(1, len(val_data) - seq_len - 1)
    for b in range(n_batches):
        starts = [((b * batch_size + i) * stride) % mod for i in range(batch_size)]
        xb = batch_buf.fill_starts(val_data, starts, seq_len=seq_len, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_stage1_byte_lm(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        total_loss += float(loss.item())
        count += 1
    model.train(was_tr)
    mean_loss = total_loss / max(1, count)
    return mean_loss, mean_loss / math.log(2.0)


@torch.inference_mode()
def _per_batch_val_losses_v8(
    model: TaijiEventGraphV8,
    val_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
) -> list[float]:
    """Per-batch val losses over `_eval_val_v7`'s exact deterministic batches.

    The twin settlement pairs LIVE and MERGED readings batch-by-batch on the
    SAME batch stream, so the paired SE measures the merge's effect rather
    than batch-sampling noise (design v1.3 R13 / v1.4 R19).
    """
    was_tr = model.training
    model.eval()
    out: list[float] = []
    stride = max(1, (len(val_data) - seq_len - 1) // max(1, n_batches * batch_size))
    batch_buf = _HostBatchBuffer(batch_size, seq_len, device=device)
    mod = max(1, len(val_data) - seq_len - 1)
    for b in range(n_batches):
        starts = [((b * batch_size + i) * stride) % mod for i in range(batch_size)]
        xb = batch_buf.fill_starts(val_data, starts, seq_len=seq_len, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_stage1_byte_lm(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        out.append(float(loss.item()))
    model.train(was_tr)
    return out


def _parse_force_grow(entries: list[str]) -> tuple[str, dict[int, int]] | None:
    """Parse --force-grow entries like 'units:1:2' into (axis, {group: k_pairs})."""
    deltas: dict[int, int] = {}
    axis = ""
    for ent in entries:
        parts = [p.strip() for p in str(ent).split(":")]
        if len(parts) != 3:
            continue
        ax, g_s, k_s = parts
        axis = ax
        try:
            deltas[int(g_s)] = max(1, int(k_s))
        except ValueError:
            continue
    if not axis or not deltas:
        return None
    return axis, deltas


def _cohort_remove_dval_v7(
    model: TaijiEventGraphV8,
    verdicts: list[dict[str, Any]],
    val_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    intact_loss: float,
) -> list[dict[str, Any]]:
    """Annotate matured cohorts with what losing them would cost right now.

    `remove_dval` = val(without the cohort) - val(intact), measured on a copy through the
    training prune op: positive means the cohort still carries function at its verdict,
    negative means it is dead weight. Units only.
    """
    annotated: list[dict[str, Any]] = []
    for verdict in verdicts:
        rec = dict(verdict)
        lo, hi = rec.get("lo"), rec.get("hi")
        group = int(rec.get("group", -1))
        if rec.get("kind") == "unit" and lo is not None and hi is not None:
            hi = int(hi)
            lo = int(lo)
            in_group = 0 <= group < model.event_core.n_groups
            if in_group and hi > lo and hi <= int(model.event_core.u_counts[group]):
                pruned = copy.deepcopy(model)
                scores = torch.zeros(int(pruned.event_core.u_counts[group]))
                scores[lo:hi] = -1.0
                pruned.prune_units_equal_standing_(group, scores, prune_k=hi - lo, min_units=1)
                pruned_loss, _ = _eval_val_v7(
                    pruned,
                    val_data,
                    n_batches=n_batches,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    device=device,
                    use_bf16=use_bf16,
                )
                rec["remove_dval"] = round(float(pruned_loss) - float(intact_loss), 8)
        annotated.append(rec)
    return annotated


_REF_STEP_BYTES = 32 * 512


def _resolve_byte_budget_cadence(
    *,
    batch_size: int,
    seq_len: int,
    eval_every: int,
    eval_every_bytes: int = 0,
    cross_event_every: int = 20,
    cross_event_every_bytes: int = 0,
    cross_event_pairs: int = 0,
    elastic_every: int = 25,
    observe_every: int = 10,
    val_select_batches: int = 12,
    val_ctrl_batches: int = 12,
    grow_probe_batches: int = 4,
    scale_by_batch: bool = True,
) -> dict[str, int]:
    """Normalize step-based cadences and val batch counts to a batch-size-invariant byte budget."""
    bytes_per_step = max(1, int(batch_size) * max(1, int(seq_len)))
    scale = (float(bytes_per_step) / float(_REF_STEP_BYTES)) if scale_by_batch else 1.0
    bsz_scale = (float(batch_size) / 32.0) if (scale_by_batch and int(batch_size) > 32) else 1.0

    if int(eval_every_bytes) > 0:
        eff_eval = max(1, int(round(float(eval_every_bytes) / float(bytes_per_step))))
    elif int(eval_every) > 0:
        eff_eval = max(1, int(round(float(eval_every) / max(scale, 1e-6))))
    else:
        eff_eval = 200

    max_pairs = max(1, int(batch_size) // 2)
    if int(cross_event_every_bytes) > 0:
        cw_rate = float(bytes_per_step) / float(cross_event_every_bytes)
    elif int(cross_event_every) > 0:
        cw_rate = scale / float(cross_event_every)
    else:
        cw_rate = 0.0

    if cw_rate <= 0.0:
        eff_cw_every = 0
        eff_cw_pairs = 0
    elif cw_rate >= 1.0:
        eff_cw_every = 1
        auto_pairs = max(1, min(max_pairs, int(round(cw_rate))))
        eff_cw_pairs = (
            max(1, min(max_pairs, int(cross_event_pairs)))
            if int(cross_event_pairs) > 0
            else auto_pairs
        )
    else:
        eff_cw_every = max(1, int(round(1.0 / cw_rate)))
        eff_cw_pairs = (
            max(1, min(max_pairs, int(cross_event_pairs))) if int(cross_event_pairs) > 0 else 1
        )

    eff_elastic = (
        max(1, int(round(float(elastic_every) / max(scale, 1e-6)))) if int(elastic_every) > 0 else 0
    )
    eff_observe = (
        max(1, int(round(float(observe_every) / max(scale, 1e-6)))) if int(observe_every) > 0 else 1
    )
    eff_val_sel = max(2, int(round(float(val_select_batches) / max(bsz_scale, 1.0))))
    eff_val_ctrl = max(2, int(round(float(val_ctrl_batches) / max(bsz_scale, 1.0))))
    raw_probe = max(2, int(round(float(grow_probe_batches) / max(bsz_scale, 1.0))))
    eff_probe = raw_probe + (raw_probe % 2)
    return {
        "bytes_per_step": bytes_per_step,
        "eval_every": eff_eval,
        "cross_event_every": eff_cw_every,
        "cross_event_pairs": eff_cw_pairs,
        "elastic_every": eff_elastic,
        "observe_every": eff_observe,
        "val_select_batches": eff_val_sel,
        "val_ctrl_batches": eff_val_ctrl,
        "grow_probe_batches": eff_probe,
    }


class _Stage1CompiledLM:
    """Topology-aware sub-kernel torch.compile wrapper for V8 Stage-1 on CUDA.

    Compiles only the loop-free inner kernels (`event_core.step_patch_batched`,
    `GatedDeltaNetRecurrence._chunk_scan_step`, `GatedDeltaNetRecurrence._post_scan_output`,
    and `V7SerialResidualBlock._swiglu_body`) so Inductor fuses pointwise ops without
    unrolling the patch/chunk Python loops or breaking on `observe_prefix_energies_`.
    Automatically bypassed on Matryoshka sub-widths.
    """

    def __init__(self, model: TaijiEventGraphV8, *, enabled: bool, mode: str) -> None:
        self.model = model
        self.enabled = bool(enabled)
        self.mode = str(mode)
        self._step_patch_compiled: Any = None
        self._chunk_scan_compiled: Any = None
        self._post_scan_compiled: Any = None
        self._swiglu_compiled: Any = None
        if self.enabled:
            self.rebuild(model)

    def _set_hooks(self, active: bool) -> None:
        step_fn = self._step_patch_compiled if active else None
        scan_fn = self._chunk_scan_compiled if active else None
        post_fn = self._post_scan_compiled if active else None
        ffn_fn = self._swiglu_compiled if active else None
        cast(Any, self.model.event_core)._compiled_step_patch_fn = step_fn
        cast(Any, self.model.expr_plane.recurrence)._compiled_chunk_scan_fn = scan_fn
        cast(Any, self.model.expr_plane.recurrence)._compiled_post_scan_fn = post_fn
        for stg in self.model.serial_stages:
            cast(Any, stg)._compiled_ffn_fn = ffn_fn
        for blk in self.model.expr_plane.expr_layers:
            cast(Any, blk).rec._compiled_chunk_scan_fn = scan_fn
            cast(Any, blk).rec._compiled_post_scan_fn = post_fn
            cast(Any, blk).ffn._compiled_ffn_fn = ffn_fn

    def rebuild(self, model: TaijiEventGraphV8) -> None:
        self.model = model
        self._step_patch_compiled = None
        self._chunk_scan_compiled = None
        self._post_scan_compiled = None
        self._swiglu_compiled = None
        self._set_hooks(False)
        if not self.enabled:
            return
        try:
            torch._dynamo.reset()
            self._step_patch_compiled = torch.compile(
                model.event_core.step_patch_batched, mode=self.mode
            )
            self._chunk_scan_compiled = torch.compile(
                model.expr_plane.recurrence._chunk_scan_step, mode=self.mode
            )
            self._post_scan_compiled = torch.compile(
                model.expr_plane.recurrence._post_scan_output, mode=self.mode
            )
            self._swiglu_compiled = torch.compile(
                V7SerialResidualBlock._swiglu_body, mode=self.mode
            )
            self._set_hooks(False)
        except Exception as exc:  # pragma: no cover
            print(
                f"[v8_stage1] WARNING: torch.compile init failed ({exc}); falling back to eager",
                flush=True,
            )
            self.enabled = False
            self._step_patch_compiled = None
            self._chunk_scan_compiled = None
            self._post_scan_compiled = None
            self._swiglu_compiled = None
            self._set_hooks(False)

    def __call__(
        self,
        byte_ids: torch.Tensor,
        *,
        d_active: int | None = None,
        observe_energies: bool = False,
    ) -> torch.Tensor:
        if not self.enabled or self._step_patch_compiled is None or d_active is not None:
            self._set_hooks(False)
            return self.model.forward_stage1_byte_lm(
                byte_ids, d_active=d_active, observe_energies=observe_energies
            )
        self._set_hooks(True)
        try:
            return self.model.forward_stage1_byte_lm(byte_ids, observe_energies=observe_energies)
        except Exception as exc:  # pragma: no cover
            print(
                f"[v8_stage1] WARNING: torch.compile runtime fallback to eager ({exc})",
                flush=True,
            )
            self.enabled = False
            self._step_patch_compiled = None
            self._chunk_scan_compiled = None
            self._post_scan_compiled = None
            self._swiglu_compiled = None
            self._set_hooks(False)
            return self.model.forward_stage1_byte_lm(byte_ids, observe_energies=observe_energies)
        finally:
            self._set_hooks(False)


def _compute_cross_event_pair_loss_v7(
    model: TaijiEventGraphV8, seq: torch.Tensor, other_seq: torch.Tensor | None
) -> dict[str, Any]:
    t_len = int(seq.shape[0])
    c1 = max(4, t_len // 3)
    c2 = max(c1 + 4, (2 * t_len) // 3)
    s0 = seq[:c1]
    s1 = seq[c1:c2] if c2 <= t_len else seq[:c1]
    s2 = seq[c2:] if t_len - c2 >= 4 else seq[-min(16, t_len) :]

    u0 = model.text_organ.encode_bytes(s0)
    u1 = model.text_organ.encode_bytes(s1)
    u2 = model.text_organ.encode_bytes(s2)
    has_other = other_seq is not None
    u_other = model.text_organ.encode_bytes(other_seq[:c1]) if other_seq is not None else u1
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
        # V7 decoupled contract: read_evidence returns vectors in d_cog, not d_model
        u0_cog = model.cognitive.bus_to_cog(u0_det).detach()
        uo_cog = model.cognitive.bus_to_cog(uo_det).detach()
        ka, _, _ = model.encode_record(u0_det)
        kb, _, _ = model.encode_record(uo_det)
        key_decorr = torch.stack(
            [
                F.cosine_similarity(ka[j].unsqueeze(0), kb[j].unsqueeze(0)).pow(2).squeeze(0)
                for j in range(len(ka))
            ]
        ).mean()
        cos_aa = F.cosine_similarity(mr_a.unsqueeze(0), u0_cog.unsqueeze(0)).squeeze(0)
        cos_ab = F.cosine_similarity(mr_a.unsqueeze(0), uo_cog.unsqueeze(0)).squeeze(0)
        cos_bb = F.cosine_similarity(mr_b.unsqueeze(0), uo_cog.unsqueeze(0)).squeeze(0)
        cos_ba = F.cosine_similarity(mr_b.unsqueeze(0), u0_cog.unsqueeze(0)).squeeze(0)
        margin_loss = 0.5 * (F.relu(0.35 + cos_ab - cos_aa) + F.relu(0.35 + cos_ba - cos_bb))
        contrast_loss = (
            0.5 * (F.mse_loss(mr_a, u0_cog) + F.mse_loss(mr_b, uo_cog))
            + 0.5 * margin_loss
            + 0.25 * key_decorr
        )
        cw_out["loss"] = cw_out["loss"] + contrast_loss
        cw_out["l_contrast"] = contrast_loss
    return cw_out


def _compute_cross_event_window_loss_v7(
    model: TaijiEventGraphV8, inp: torch.Tensor, *, n_pairs: int = 1
) -> dict[str, Any]:
    bsz = int(inp.shape[0])
    max_pairs = max(1, bsz // 2)
    eff_pairs = max(1, min(int(n_pairs), max_pairs))
    if eff_pairs == 1:
        return _compute_cross_event_pair_loss_v7(model, inp[0], inp[1] if bsz >= 2 else None)
    pair_losses: list[torch.Tensor] = []
    last_out: dict[str, Any] = {}
    for pi in range(eff_pairs):
        i0 = 2 * pi
        i1 = i0 + 1
        out_i = _compute_cross_event_pair_loss_v7(model, inp[i0], inp[i1] if i1 < bsz else None)
        pair_losses.append(out_i["loss"])
        last_out = out_i
    last_out["loss"] = torch.stack(pair_losses, dim=0).mean()
    last_out["n_pairs"] = eff_pairs
    return last_out


def _probe_fixed_weight_coherence_v7(
    model: TaijiEventGraphV8,
    train_data: np.ndarray,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Measure split-half gradient coherence at fixed weights (`W_w` / `P` + `expr_lm_head`)."""
    was_training = model.training
    model.train()
    eff_n = max(2, int(n_batches) + (int(n_batches) % 2))
    half = eff_n // 2
    max_start = max(1, len(train_data) - seq_len - 1)
    rng = np.random.default_rng(int(seed))

    group_a: dict[int, torch.Tensor] = {}
    group_b: dict[int, torch.Tensor] = {}
    bus_a: torch.Tensor | None = None
    bus_b: torch.Tensor | None = None
    core = model.event_core
    d_a = model._eff_d_model()

    for idx in range(eff_n):
        model.zero_grad(set_to_none=True)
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
        model.gates.clear_pending_leaves()

        target_grp = group_a if idx < half else group_b
        for g_idx in range(core.n_groups):
            u_g = int(core.u_counts[g_idx])
            if core.W_w.grad is not None:
                g_vec = core.W_w.grad[g_idx, :d_a, :d_a].detach().float()
            elif core.P.grad is not None:
                g_vec = core.P.grad[g_idx, :u_g, :d_a].detach().float()
            elif core.R.grad is not None:
                g_vec = core.R.grad[g_idx, :d_a, :u_g].detach().float()
            else:
                continue
            if g_idx in target_grp and target_grp[g_idx].shape == g_vec.shape:
                target_grp[g_idx] = target_grp[g_idx] + g_vec
            else:
                target_grp[g_idx] = g_vec.clone()

        if model.expr_plane.expr_lm_head.weight.grad is not None:
            bus_g = model.expr_plane.expr_lm_head.weight.grad[:, :d_a].detach().float()
            if idx < half:
                bus_a = bus_g.clone() if bus_a is None else (bus_a + bus_g)
            else:
                bus_b = bus_g.clone() if bus_b is None else (bus_b + bus_g)

    inv_half = 1.0 / float(half)
    for d in (group_a, group_b):
        for g_idx, t_sum in list(d.items()):
            d[g_idx] = t_sum * inv_half
    if bus_a is not None:
        bus_a = bus_a * inv_half
    if bus_b is not None:
        bus_b = bus_b * inv_half

    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return group_a, group_b, bus_a, bus_b


def _slice_event_core_moment_v7(
    name: str,
    old_t: torch.Tensor,
    new_p: torch.Tensor,
    *,
    keep_units: dict[int, list[int]] | None,
    keep_ranks: dict[int, list[int]] | None,
) -> torch.Tensor | None:
    """Align `(G, ...)` optimizer moments when per-group units or ranks are pruned/compacted."""
    if old_t.ndim != new_p.ndim or old_t.shape[0] != new_p.shape[0]:
        return None
    suffix = name.rsplit(".", 1)[-1]
    g_cnt = int(new_p.shape[0])
    dev = new_p.device
    dt = old_t.dtype

    # Identify which trailing dims correspond to unit / rank counts
    if suffix in ("R", "C_proj", "M_z") and old_t.ndim == 3 and keep_units:
        out = torch.zeros_like(new_p, dtype=dt)
        if old_t.shape[1] != new_p.shape[1]:
            return None
        for g_i in range(g_cnt):
            k_u = keep_units.get(g_i)
            if k_u is not None:
                kt = torch.tensor(k_u, device=dev, dtype=torch.long)
                sel = old_t[g_i].index_select(1, kt)
                out[g_i, :, : len(k_u)].copy_(sel)
            else:
                u_c = min(int(old_t.shape[2]), int(new_p.shape[2]))
                out[g_i, :, :u_c].copy_(old_t[g_i, :, :u_c])
        return out

    if suffix == "P" and old_t.ndim == 3 and keep_units:
        out = torch.zeros_like(new_p, dtype=dt)
        if old_t.shape[2] != new_p.shape[2]:
            return None
        for g_i in range(g_cnt):
            k_u = keep_units.get(g_i)
            if k_u is not None:
                kt = torch.tensor(k_u, device=dev, dtype=torch.long)
                sel = old_t[g_i].index_select(0, kt)
                out[g_i, : len(k_u), :].copy_(sel)
            else:
                u_c = min(int(old_t.shape[1]), int(new_p.shape[1]))
                out[g_i, :u_c, :].copy_(old_t[g_i, :u_c, :])
        return out

    if suffix in ("c_bias", "b_raw", "eta_raw", "gamma_z_raw", "gamma_a_raw") and old_t.ndim == 2:
        if not keep_units:
            return None
        out = torch.zeros_like(new_p, dtype=dt)
        for g_i in range(g_cnt):
            k_u = keep_units.get(g_i)
            if k_u is not None:
                kt = torch.tensor(k_u, device=dev, dtype=torch.long)
                out[g_i, : len(k_u)].copy_(old_t[g_i].index_select(0, kt))
            else:
                u_c = min(int(old_t.shape[1]), int(new_p.shape[1]))
                out[g_i, :u_c].copy_(old_t[g_i, :u_c])
        return out

    if suffix == "W_out" and old_t.ndim == 3 and (keep_units or keep_ranks):
        out = torch.zeros_like(new_p, dtype=dt)
        for g_i in range(g_cnt):
            sub = old_t[g_i]
            k_u = keep_units.get(g_i) if keep_units else None
            k_r = keep_ranks.get(g_i) if keep_ranks else None
            if k_u is not None:
                sub = sub.index_select(0, torch.tensor(k_u, device=dev, dtype=torch.long))
            else:
                sub = sub[: int(new_p.shape[1]), :]
            if k_r is not None:
                sub = sub.index_select(1, torch.tensor(k_r, device=dev, dtype=torch.long))
            else:
                sub = sub[:, : int(new_p.shape[2])]
            out[g_i, : sub.shape[0], : sub.shape[1]].copy_(sub)
        return out

    if suffix == "W_in" and old_t.ndim == 3 and (keep_units or keep_ranks):
        out = torch.zeros_like(new_p, dtype=dt)
        for g_i in range(g_cnt):
            sub = old_t[g_i]
            k_r = keep_ranks.get(g_i) if keep_ranks else None
            k_u = keep_units.get(g_i) if keep_units else None
            if k_r is not None:
                sub = sub.index_select(0, torch.tensor(k_r, device=dev, dtype=torch.long))
            else:
                sub = sub[: int(new_p.shape[1]), :]
            if k_u is not None:
                sub = sub.index_select(1, torch.tensor(k_u, device=dev, dtype=torch.long))
            else:
                sub = sub[:, : int(new_p.shape[2])]
            out[g_i, : sub.shape[0], : sub.shape[1]].copy_(sub)
        return out

    return None


def _zero_event_core_new_slices_v7(
    name: str,
    tensor: torch.Tensor,
    *,
    reset_unit_ranges: dict[int, tuple[int, int]] | None = None,
    reset_rank_ranges: dict[int, tuple[int, int]] | None = None,
) -> None:
    """Zero stale AdamW moments in newly activated unit/rank slots even when u_max/r_max is unchanged."""
    if not name.startswith("event_core."):
        return
    suffix = name.split(".", 1)[1]
    if reset_unit_ranges:
        for gi, (u0, u1) in reset_unit_ranges.items():
            if gi < 0 or gi >= tensor.shape[0] or u1 <= u0:
                continue
            if suffix in ("P", "W_out") and tensor.ndim == 3:
                tensor[gi, u0:u1, :].zero_()
            elif suffix in ("R", "C_proj", "M_z", "W_in") and tensor.ndim == 3:
                tensor[gi, :, u0:u1].zero_()
            elif (
                suffix in ("c_bias", "b_raw", "eta_raw", "gamma_z_raw", "gamma_a_raw")
                and tensor.ndim == 2
            ):
                tensor[gi, u0:u1].zero_()
    if reset_rank_ranges:
        for gi, (r0, r1) in reset_rank_ranges.items():
            if gi < 0 or gi >= tensor.shape[0] or r1 <= r0:
                continue
            if suffix == "W_in" and tensor.ndim == 3:
                tensor[gi, r0:r1, :].zero_()
            elif suffix == "W_out" and tensor.ndim == 3:
                tensor[gi, :, r0:r1].zero_()


def _rebuild_adamw_preserving_state_v7(
    old_optimizer: torch.optim.Optimizer,
    old_named_params: list[tuple[str, torch.nn.Parameter]],
    model: TaijiEventGraphV8,
    *,
    lr: float,
    weight_decay: float,
    keep_indices_by_group: dict[int, list[int]] | None = None,
    keep_ranks_by_group: dict[int, list[int]] | None = None,
    keep_bus_indices: list[int] | None = None,
    keep_head_indices: list[int] | None = None,
    reset_unit_ranges: dict[int, tuple[int, int]] | None = None,
    reset_rank_ranges: dict[int, tuple[int, int]] | None = None,
) -> torch.optim.AdamW:
    """Rebuild AdamW preserving moments across 6-axis growth, pruning & homeostasis excision."""
    old_param_names = {name for name, _ in old_named_params}
    old_state_by_name: dict[str, dict[str, Any]] = {}
    for name, old_p in old_named_params:
        st = old_optimizer.state.get(old_p)
        if st:
            old_state_by_name[name] = st

    existing_params: list[torch.nn.Parameter] = []
    fresh_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name in old_param_names:
            existing_params.append(p)
        else:
            fresh_params.append(p)

    param_groups: list[dict[str, Any]] = [
        {"params": existing_params, "lr": lr, "weight_decay": weight_decay}
    ]
    if fresh_params:
        param_groups.append(
            {
                "params": fresh_params,
                "lr": lr,
                "weight_decay": weight_decay,
                "_v7_new_group": True,
                "_v7_warmup": False,
            }
        )
    new_optimizer = _build_adamw_v8(
        param_groups, lr=lr, weight_decay=weight_decay, device=model.device
    )
    bus_dim_target = len(keep_bus_indices) if keep_bus_indices is not None else None
    n_heads_target = len(keep_head_indices) if keep_head_indices is not None else None

    for name, new_p in model.named_parameters():
        old_st = old_state_by_name.get(name)
        if not old_st:
            continue

        new_st: dict[str, Any] = {}
        dev = new_p.device
        for k, v in old_st.items():
            if not isinstance(v, torch.Tensor):
                new_st[k] = v
                continue
            if v.ndim == 0 or v.shape == new_p.shape:
                cloned = v.to(device=dev).clone() if v.ndim > 0 else v.clone()
                if (
                    v.ndim > 0
                    and k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                    and (reset_unit_ranges or reset_rank_ranges)
                ):
                    _zero_event_core_new_slices_v7(
                        name,
                        cloned,
                        reset_unit_ranges=reset_unit_ranges,
                        reset_rank_ranges=reset_rank_ranges,
                    )
                new_st[k] = cloned
                continue

            # 1. Event-core 3D unit / rank compaction
            if name.startswith("event_core.") and (keep_indices_by_group or keep_ranks_by_group):
                sliced_ec = _slice_event_core_moment_v7(
                    name,
                    v,
                    new_p,
                    keep_units=keep_indices_by_group,
                    keep_ranks=keep_ranks_by_group,
                )
                if sliced_ec is not None:
                    new_st[k] = sliced_ec
                    continue

            # 2. Bus head / channel excision
            if keep_bus_indices is not None and bus_dim_target is not None and v.ndim == new_p.ndim:
                bt = torch.tensor(keep_bus_indices, device=dev, dtype=torch.long)
                ht = (
                    torch.tensor(keep_head_indices, device=dev, dtype=torch.long)
                    if keep_head_indices is not None
                    else None
                )
                can_slice = True
                res_t = v
                for ax, (o, n) in enumerate(zip(v.shape, new_p.shape, strict=True)):
                    if o == n:
                        continue
                    if o > n and n == bus_dim_target:
                        res_t = res_t.index_select(ax, bt)
                    elif (
                        ht is not None
                        and n_heads_target is not None
                        and o > n
                        and n == n_heads_target
                    ):
                        res_t = res_t.index_select(ax, ht)
                    else:
                        can_slice = False
                        break
                if can_slice and res_t.shape == new_p.shape:
                    new_st[k] = res_t.clone()
                    continue

            # 3. Working-buffer window shrink
            if (
                name in ("wb_rel_bias", "expr_plane.ctx_rel_bias")
                and v.ndim == 2
                and new_p.ndim == 2
                and v.shape[0] == new_p.shape[0]
                and v.shape[1] > new_p.shape[1]
            ):
                new_st[k] = v[:, : new_p.shape[1]].clone()
                continue

            # 4. Monotonic shape growth (prefix copy + zero-initialized new rows/cols)
            if v.ndim == new_p.ndim and all(
                o <= n for o, n in zip(v.shape, new_p.shape, strict=True)
            ):
                buf = torch.zeros_like(new_p, dtype=v.dtype)
                slices = tuple(slice(0, o) for o in v.shape)
                buf[slices] = v
                if k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") and (
                    reset_unit_ranges or reset_rank_ranges
                ):
                    _zero_event_core_new_slices_v7(
                        name,
                        buf,
                        reset_unit_ranges=reset_unit_ranges,
                        reset_rank_ranges=reset_rank_ranges,
                    )
                new_st[k] = buf
                continue

            # Safe fallback: skip moments if shape transformed unpredictably
            new_st = {}
            break

        if new_st:
            new_optimizer.state[new_p] = new_st
    _sync_adamw_state_devices(new_optimizer)
    return new_optimizer


def _register_growth_warmup_v8(
    warmup_mgr: V7ParamGroupWarmupManager,
    old_shapes: dict[str, tuple[int, ...]],
    model: TaijiEventGraphV8,
    decision: V7GrowthDecision,
    applied: dict[str, Any],
    *,
    warmup_steps: int,
    optimizer: torch.optim.Optimizer | None = None,
    cur_lr: float | None = None,
    peak_lr: float | None = None,
    warmup_action: float = 0.0,
    catchup_steps: int | None = None,
    catchup_target_frac: float = 0.5,
    catchup_max_boost: float = 2.0,
) -> int:
    """Register newly grown tensors/slices for local warmup & late-birth catch-up LR.

    V8: a UNITS event returns right after `prune_invalid` - twins are born at
    full scale with inherited moments and their own boost (registered by the
    trainer right after the optimizer rebuild); the V7 newborn-slice warmup
    would UNDER-move slots that continue the parent's trajectory from step 1.
    The catch-up cap is 2x (owner ruling, design v1.5 R30 - frozen in this
    default; the 4x cap could fling the trunk).
    """
    warmup_mgr.prune_invalid({id(p) for p in model.parameters()}, optimizer=optimizer)
    if decision.axis == "units":
        return 0
    boost_mult = (
        V7ParamGroupWarmupManager.compute_catchup_boost(
            cur_lr,
            peak_lr,
            target_frac=catchup_target_frac,
            max_boost=catchup_max_boost,
        )
        if cur_lr is not None and peak_lr is not None
        else 1.0
    )
    if boost_mult > 1.0 + 1e-6:
        eff_steps = max(int(warmup_steps), int(catchup_steps or (int(warmup_steps) * 2)))
        ramp_steps: int | None = max(1, min(50, int(warmup_steps) // 6))
    else:
        eff_steps = max(1, int(warmup_steps))
        ramp_steps = None

    registered = 0
    group_managed_ids: set[int] = set()
    if optimizer is not None and cur_lr is not None:
        for g_idx, pg in enumerate(optimizer.param_groups):
            if pg.get("_v7_new_group", False):
                attached = warmup_mgr.attach_param_group(
                    optimizer,
                    g_idx,
                    base_lr=float(cur_lr),
                    warmup_steps=eff_steps,
                    boost_mult=boost_mult,
                    ramp_steps=ramp_steps,
                    action_budget=float(warmup_action),
                )
                if attached >= 0:
                    for p in pg.get("params", []):
                        group_managed_ids.add(id(p))
                    registered += 1

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in group_managed_ids:
            continue
        old_shape = old_shapes.get(name)
        if old_shape is None:
            warmup_mgr.register_slice_mask(
                param,
                torch.ones_like(param),
                warmup_steps=eff_steps,
                boost_mult=boost_mult,
                ramp_steps=ramp_steps,
                action_budget=float(warmup_action),
            )
            registered += 1
        elif old_shape != tuple(param.shape):
            mask = torch.ones_like(param)
            slices = tuple(slice(0, min(o, n)) for o, n in zip(old_shape, param.shape, strict=True))
            mask[slices] = 0.0
            if float(mask.abs().max().item()) > 0.0:
                warmup_mgr.register_slice_mask(
                    param,
                    mask,
                    warmup_steps=eff_steps,
                    boost_mult=boost_mult,
                    ramp_steps=ramp_steps,
                    action_budget=float(warmup_action),
                )
                registered += 1

    # Also warm/catch-up newly activated zero-padded slices for rec_rank growth
    if decision.axis == "rec_rank":
        r_ranges = {
            int(ev["group_idx"]): (int(ev["before_rec_rank"]), int(ev["after_rec_rank"]))
            for ev in applied.get("events", [])
            if int(ev.get("after_rec_rank", 0)) > int(ev.get("before_rec_rank", 0))
        }
        if r_ranges:
            for p_name, p in (
                ("W_in", model.event_core.W_in),
                ("W_out", model.event_core.W_out),
            ):
                if old_shapes.get(f"event_core.{p_name}") != tuple(p.shape):
                    continue
                m = torch.zeros_like(p)
                for gi, (r0, r1) in r_ranges.items():
                    if p_name == "W_in":
                        m[gi, r0:r1, :] = 1.0
                    else:
                        m[gi, :, r0:r1] = 1.0
                if float(m.abs().max().item()) > 0.0:
                    warmup_mgr.register_slice_mask(
                        p,
                        m,
                        warmup_steps=eff_steps,
                        boost_mult=boost_mult,
                        ramp_steps=ramp_steps,
                        action_budget=float(warmup_action),
                    )
                    registered += 1
    return registered


def _record_growth_applied_v8(
    growth_ctrl: V7GrowthController,
    decision: V7GrowthDecision,
    *,
    model: TaijiEventGraphV8,
    applied: dict[str, Any],
    step: int,
) -> None:
    """Model-attached bookkeeping only - the CONTROLLER owns windows/cooldown/
    counters/effectiveness-arming since the v8 clean cut (apply_growth_plan);
    the v7 trainer used to mutate controller state externally, which was the
    growth-policy local-shadow trap.  Kept here: cohort registration (the
    retention verdicts), event step stamps, the per-axis telemetry resets, and
    the model lineage append for twin births (which bypass the model wrappers).
    """
    if not (growth_ctrl.cfg.r2_twin_lifecycle and decision.axis == "units"):
        growth_ctrl.register_cohorts(model, decision, applied, step=step)
    for ev in applied.get("events", []):
        if "group_idx" in ev:
            ev["step"] = int(step)  # receipts carry the birth step
        if str(ev.get("op", "")) == "grow_units_split_p":
            model.growth_lineage.append(dict(ev))
    if decision.axis == "units":
        for gi, k_new in decision.deltas.items():
            if 0 <= gi < len(growth_ctrl.group_stats) and k_new > 0:
                growth_ctrl.group_stats[gi].reset_for_unit_growth(k_new)
    elif decision.axis == "rec_rank":
        for gi, k_r in decision.deltas.items():
            if 0 <= gi < len(growth_ctrl.group_stats) and k_r > 0:
                growth_ctrl.group_stats[gi].reset_for_rank_growth(k_r)
    elif decision.axis == "bus_dim":
        growth_ctrl.bus_dir_even = None
        growth_ctrl.bus_dir_odd = None
        growth_ctrl.bus_dir_obs = 0
        growth_ctrl.bus_static_coh = None
        growth_ctrl.bus_static_obs = 0


def _try_equal_standing_prune_v7(
    *,
    model: TaijiEventGraphV8,
    optimizer: torch.optim.AdamW,
    growth_ctrl: V7GrowthController,
    warmup_mgr: V7ParamGroupWarmupManager,
    val_ctrl_data: np.ndarray,
    val_ctrl_batches: int,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    step: int,
    cur_lr: float,
    prune_receipts_path: Path,
    trigger: str,
) -> tuple[TaijiEventGraphV8, torch.optim.AdamW, bool]:
    r2_prune = bool(getattr(args, "r2_prune_mode", False))
    r2_twins = bool(getattr(args, "r2_twin_lifecycle", False))
    pre_u_plans: dict[int, tuple[torch.Tensor, str, list[int], list[int]]] = {}
    pre_r_plans: dict[int, tuple[torch.Tensor, list[int], list[int]]] = {}
    score_modes: list[str] = []
    if r2_prune:
        rms_ratio = float(getattr(args, "prune_dead_rms_ratio", 0.10))
        share_ratio = float(getattr(args, "prune_dead_share_ratio", 0.15))
        min_batch = max(1, int(getattr(args, "prune_min_batch", 4)))
        total_cands = 0
        for g_i in range(model.event_core.n_groups):
            scores, s_mode = growth_ctrl.get_unit_fisher_scores(model, g_i)
            score_modes.append(s_mode)
            dead_u = growth_ctrl.select_dead_indices(
                scores, rms_ratio=rms_ratio, share_ratio=share_ratio
            )
            prot_u = (
                growth_ctrl.protected_twin_units(model, g_i)
                if r2_twins
                else growth_ctrl.protected_units(g_i, int(step), model=model)
            )
            prot_u_set = set(prot_u)
            max_rm_u = max(0, int(model.event_core.u_counts[g_i]) - int(args.prune_min_units))
            cand_u = sorted(
                [i for i in dead_u if i not in prot_u_set],
                key=lambda i: float(scores[i].item()),
            )[:max_rm_u]
            pre_u_plans[g_i] = (scores, s_mode, cand_u, prot_u)

            r_scores, _ = growth_ctrl.get_rank_fisher_scores(model, g_i)
            dead_r = growth_ctrl.select_dead_indices(
                r_scores, rms_ratio=rms_ratio, share_ratio=share_ratio
            )
            prot_r = growth_ctrl.protected_ranks(g_i, int(step))
            prot_r_set = set(prot_r)
            max_rm_r = max(0, int(model.event_core.r_counts[g_i]) - 8)
            cand_r = sorted(
                [i for i in dead_r if i not in prot_r_set],
                key=lambda i: float(r_scores[i].item()),
            )[:max_rm_r]
            pre_r_plans[g_i] = (r_scores, cand_r, prot_r)
            total_cands += len(cand_u) + len(cand_r)
        if total_cands < min_batch:
            for g_i in range(min(model.event_core.n_groups, len(growth_ctrl.group_stats))):
                growth_ctrl.group_stats[g_i].last_prune_removed_units = 0
            return model, optimizer, False

    before_p = model.count_parameters()
    before_units = list(model.event_core.u_counts)
    before_ranks = list(model.event_core.r_counts)
    pre_ctrl_loss, _ = _eval_val_v7(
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
    removed_ids_by_group: dict[int, list[str]] = {}
    removed_ranks_by_group: dict[int, int] = {}
    old_removed = 0
    new_removed = 0
    for g_i in range(model.event_core.n_groups):
        if r2_prune:
            u_scores, _, cand_u, prot_u = pre_u_plans[g_i]
            if cand_u:
                p_scores = torch.ones_like(u_scores, dtype=torch.float32)
                for rank_k, ui in enumerate(cand_u):
                    p_scores[ui] = float(rank_k) * 1e-6
                ev = model.prune_units_equal_standing_(
                    g_i,
                    p_scores,
                    threshold=0.5,
                    min_units=int(args.prune_min_units),
                    protected=prot_u,
                    twin_cos_guard=float(growth_ctrl.cfg.twin_lineage_cos_guard),
                )
            else:
                ev = {
                    "removed_unit_ids": [],
                    "keep_indices": list(range(model.event_core.u_counts[g_i])),
                }
        else:
            scores, s_mode = growth_ctrl.get_unit_fisher_scores(model, g_i)
            score_modes.append(s_mode)
            med = float(torch.median(scores).item())
            thresh = float(args.prune_thresh_ratio) * med
            ev = model.prune_units_equal_standing_(
                g_i,
                scores,
                threshold=thresh,
                min_units=int(args.prune_min_units),
                protected=growth_ctrl.protected_units(g_i, int(step), model=model),
                twin_cos_guard=float(growth_ctrl.cfg.twin_lineage_cos_guard),
            )
        rem_ids = list(ev["removed_unit_ids"])
        merged_pairs = list(ev.get("merged_undiff_pairs", []))
        if rem_ids or merged_pairs:
            # a merge runs a SECOND compaction: the event's keep_indices is the
            # true survivor mapping over both (the model computes it from ids)
            keep_indices_by_group[g_i] = list(ev["keep_indices"])
            removed_by_group[g_i] = len(rem_ids) + len(merged_pairs)
            # the merged-away child counts as a grown unit removed: a twin that
            # never differentiated was a 2x copy, and its exit arms the micro
            # yield exactly like the v7 grown-unit prune did
            all_ids = rem_ids + [str(mp["dst_id"]) for mp in merged_pairs]
            removed_ids_by_group[g_i] = all_ids
            old_removed += sum(1 for uid in rem_ids if uid.startswith(f"g{g_i}_u"))
            new_removed += sum(1 for uid in all_ids if not uid.startswith(f"g{g_i}_u"))

        if r2_prune:
            r_scores, cand_r, prot_r = pre_r_plans[g_i]
            if cand_r:
                rp_scores = torch.ones_like(r_scores, dtype=torch.float32)
                for rank_k, ri in enumerate(cand_r):
                    rp_scores[ri] = float(rank_k) * 1e-6
                r_ev = model.prune_rec_rank_equal_standing_(
                    g_i,
                    rp_scores,
                    threshold=0.5,
                    min_rank=8,
                    protected=prot_r,
                )
            else:
                r_ev = {"removed_rank_ids": []}
        else:
            r_scores, _ = growth_ctrl.get_rank_fisher_scores(model, g_i)
            r_med = float(torch.median(r_scores).item())
            r_thresh = float(args.prune_thresh_ratio) * r_med
            r_ev = model.prune_rec_rank_equal_standing_(
                g_i,
                r_scores,
                threshold=r_thresh,
                min_rank=8,
                protected=growth_ctrl.protected_ranks(g_i, int(step)),
            )
        r_rem = list(r_ev["removed_rank_ids"])
        if r_rem:
            removed_ranks_by_group[g_i] = len(r_rem)
            keep_ranks_by_group[g_i] = list(r_ev["keep_indices"])

    total_removed = sum(removed_by_group.values())
    total_ranks_removed = sum(removed_ranks_by_group.values())
    if total_removed + total_ranks_removed == 0:
        return model, optimizer, False

    post_ctrl_loss, post_ctrl_bpb = _eval_val_v7(
        model,
        val_ctrl_data,
        n_batches=val_ctrl_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
        use_bf16=use_bf16,
    )
    if post_ctrl_loss > pre_ctrl_loss + float(args.prune_max_val_regress):
        restored = TaijiEventGraphV8.from_capsule(cap_snap, device=device)
        restored.set_grad_checkpointing(
            model.grad_checkpointing, event_core_chunk=model.grad_checkpoint_chunk
        )
        restored_opt = _rebuild_adamw_preserving_state_v7(
            optimizer, list(old_named_params), restored, lr=cur_lr, weight_decay=args.weight_decay
        )
        print(
            f"[v8_stage1] EQUAL_PRUNE_ROLLBACK trigger={trigger} step={step} "
            f"pre_ctrl={pre_ctrl_loss:.4f} post_ctrl={post_ctrl_loss:.4f} "
            f"removed={total_removed} ranks={total_ranks_removed}",
            flush=True,
        )
        return restored, restored_opt, False

    new_opt = _rebuild_adamw_preserving_state_v7(
        optimizer,
        old_named_params,
        model,
        lr=cur_lr,
        weight_decay=args.weight_decay,
        keep_indices_by_group=keep_indices_by_group,
        keep_ranks_by_group=keep_ranks_by_group,
    )
    warmup_mgr.prune_invalid({id(p) for p in model.parameters()}, optimizer=new_opt)
    after_p = model.count_parameters()
    after_units = list(model.event_core.u_counts)
    after_ranks = list(model.event_core.r_counts)
    demand_scales: dict[int, float] = {}
    for gi in range(min(model.event_core.n_groups, len(growth_ctrl.group_stats))):
        st_g = growth_ctrl.group_stats[gi]
        n_rem = int(removed_by_group.get(gi, 0))
        st_g.last_prune_removed_units = n_rem
        if n_rem > 0:
            st_g.last_prune_action = float(growth_ctrl.cum_opt_action)
            st_g.effective_demand_scale = max(
                0.25, st_g.effective_demand_scale * (0.75 if n_rem >= 4 else 0.9)
            )
            demand_scales[gi] = st_g.effective_demand_scale

    ctrl_shift = float(post_ctrl_loss) - float(pre_ctrl_loss)
    if abs(ctrl_shift) >= float(args.prune_window_reset_tol):
        # Large level shift: the trend across the intervention is not comparable.
        growth_ctrl.val_window.clear()
        growth_ctrl.train_window.clear()
        growth_ctrl.action_window.clear()
    else:
        # Keep the pre-prune trend, rebased onto the post-prune level, so a val-neutral
        # prune costs no plateau statistics.
        growth_ctrl.shift_windows(ctrl_shift)
    prune_feedback = growth_ctrl.record_prune_feedback(
        removed_ids_by_group,
        removed_ranks_by_group,
        keep_units_by_group=keep_indices_by_group,
        keep_ranks_by_group=keep_ranks_by_group,
    )
    for g_i in set(keep_indices_by_group) | set(keep_ranks_by_group):
        if 0 <= g_i < len(growth_ctrl.group_stats):
            st_g = growth_ctrl.group_stats[g_i]
            if g_i in keep_indices_by_group and st_g.ema_unit_fisher is not None:
                kt = torch.tensor(
                    keep_indices_by_group[g_i],
                    device=st_g.ema_unit_fisher.device,
                    dtype=torch.long,
                )
                st_g.ema_unit_fisher = st_g.ema_unit_fisher.index_select(0, kt).clone()
            if g_i in keep_ranks_by_group and st_g.ema_rank_fisher is not None:
                rt = torch.tensor(
                    keep_ranks_by_group[g_i],
                    device=st_g.ema_rank_fisher.device,
                    dtype=torch.long,
                )
                st_g.ema_rank_fisher = st_g.ema_rank_fisher.index_select(0, rt).clone()
            st_g.observations = 0

    mode_str = (
        "group_fisher_ema" if "group_fisher_ema" in score_modes else "weight_norm_sq_fallback"
    )
    p_rec = {
        "step": int(step),
        "opt_action": round(float(growth_ctrl.cum_opt_action), 6),
        "trigger": trigger,
        "r2_prune_mode": r2_prune,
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
        "grown_feedback": {str(k): v for k, v in prune_feedback.items()},
    }
    print(
        f"[v8_stage1] EQUAL_PRUNE trigger={trigger} mode={mode_str} step={step} "
        f"params={before_p}->{after_p} units={before_units}->{after_units} "
        f"ranks={before_ranks}->{after_ranks} "
        f"removed={total_removed}(+{total_ranks_removed}r) (old={old_removed}, new={new_removed}) "
        f"ctrl_val={pre_ctrl_loss:.4f}->{post_ctrl_loss:.4f} (bpb={post_ctrl_bpb:.4f})",
        flush=True,
    )
    with prune_receipts_path.open("a", encoding="utf-8") as ph:
        ph.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
    return model, new_opt, True


def _resolve_prune_min_units(
    model: TaijiEventGraphV8,
    *,
    cli_prune_min_units: int | None,
    resumed_ck: dict[str, Any] | None = None,
) -> int:
    """Resolve `prune_min_units` adaptively for compact seeds and persist across resume."""
    if cli_prune_min_units is not None:
        return max(4, int(cli_prune_min_units))
    if resumed_ck is not None and isinstance(resumed_ck.get("prune_min_units"), (int, float)):
        return max(4, int(resumed_ck["prune_min_units"]))
    min_u = min(int(u) for u in model.event_core.u_counts)
    return max(8, min_u // 2) if min_u < 48 else 48


def _build_fresh_v8_model(
    preset: str | None,
    train_data: np.ndarray,
    *,
    device: torch.device,
    corpus_seed: bool = False,
    topo_spec: V8CorpusTopologySpec | None = None,
    init_units: int = 0,
    init_rec_rank: int = 0,
    analytic_seed: bool = False,
    analytic_scan_bytes: int = 524_288,
    analytic_max_windows: int = 192,
    analytic_lm_ridge: float = 5e-4,
    analytic_lm_irls_steps: int = 20,
    seed: int = 20261210,
) -> tuple[TaijiEventGraphV8, dict[str, Any]]:
    """Construct a fresh V8 model via corpus-direct synthesis or a preset seed."""
    seed_cfg = V8AnalyticSeedConfig(
        scan_bytes=int(analytic_scan_bytes),
        max_windows=int(analytic_max_windows),
        lm_ridge=float(analytic_lm_ridge),
        lm_irls_steps=int(analytic_lm_irls_steps),
        seed=int(seed),
    )
    if corpus_seed:
        spec = topo_spec if topo_spec is not None else V8CorpusTopologySpec()
        if int(init_units) > 0 or int(init_rec_rank) > 0:
            derived_cfg, spec_rep = derive_v8_corpus_topology(
                train_data, seed_cfg=seed_cfg, topo_spec=spec
            )
            if int(init_units) > 0:
                derived_cfg = dataclasses.replace(derived_cfg, u_per_group=int(init_units))
            if int(init_rec_rank) > 0:
                derived_cfg = dataclasses.replace(derived_cfg, rec_rank=int(init_rec_rank))
            torch.manual_seed(int(seed_cfg.seed))
            model = TaijiEventGraphV8(derived_cfg, dtype=torch.float32).to(device)
            lag_map = spec_rep["lag_stats"]
            lag_e = [
                float(lag_map[str(li)]["excess_energy"]) for li in sorted(int(k) for k in lag_map)
            ]
            rep = build_v8_analytic_seed_(model, train_data, seed_cfg, _lag_energies=lag_e)
            spectrum_meta = {
                "active_vocab": spec_rep["active_vocab"],
                "unigram_h1": spec_rep["unigram_h1"],
                "derivation": spec_rep["derivation"],
            }
        else:
            model, rep = build_v8_corpus_seed_model(
                train_data,
                seed_cfg=seed_cfg,
                topo_spec=spec,
                device=device,
                dtype=torch.float32,
            )
            spec_full = rep["corpus_spectrum"]
            spectrum_meta = {
                "active_vocab": spec_full["active_vocab"],
                "unigram_h1": spec_full["unigram_h1"],
                "derivation": rep["derivation"],
            }
        warmstart_info: dict[str, Any] = {
            "fresh_seed": "corpus_derived",
            "derived_config": model.cfg.to_dict(),
            "corpus_spectrum": spectrum_meta,
            "analytic_seed": {
                "elapsed_s": rep["elapsed_s"],
                "ce_final": rep["expr_plane"]["ce_final"],
                "group_r2": rep["event_core"]["group_r2"],
                "head_lags": rep["expr_plane"].get("head_lags"),
                "max_windows": seed_cfg.max_windows,
                "lm_ridge": seed_cfg.lm_ridge,
                "lm_irls_steps": seed_cfg.lm_irls_steps,
            },
        }
        print(
            f"[v8_stage1] corpus_seed elapsed={rep['elapsed_s']:.2f}s "
            f"params={model.count_parameters()} d_model={model.cfg.d_model} "
            f"d_cog={model.cfg.d_cog} units={model.event_core.u_counts} "
            f"rec_rank={model.event_core.r_counts} "
            f"scan_ce={rep['expr_plane']['ce_final']:.4f} "
            f"group_r2={rep['event_core']['group_r2']}",
            flush=True,
        )
        return model, warmstart_info

    eff_preset = preset or "v7_seed_224"
    graph_cfg = V7_PRESETS[eff_preset]
    if int(init_units) > 0:
        graph_cfg = dataclasses.replace(graph_cfg, u_per_group=int(init_units))
    if int(init_rec_rank) > 0:
        graph_cfg = dataclasses.replace(graph_cfg, rec_rank=int(init_rec_rank))
    model = TaijiEventGraphV8(graph_cfg, dtype=torch.float32).to(device)
    warmstart_info = {
        "fresh_seed": eff_preset,
        "init_units": graph_cfg.u_per_group,
        "init_rec_rank": graph_cfg.rec_rank,
    }
    if analytic_seed:
        rep = build_v8_analytic_seed_(model, train_data, seed_cfg)
        warmstart_info["analytic_seed"] = {
            "elapsed_s": rep["elapsed_s"],
            "ce_final": rep["expr_plane"]["ce_final"],
            "group_r2": rep["event_core"]["group_r2"],
            "max_windows": seed_cfg.max_windows,
            "lm_ridge": seed_cfg.lm_ridge,
            "lm_irls_steps": seed_cfg.lm_irls_steps,
        }
        print(
            f"[v8_stage1] analytic_seed elapsed={rep['elapsed_s']:.2f}s "
            f"units={graph_cfg.u_per_group} rec_rank={graph_cfg.rec_rank} "
            f"scan_ce={rep['expr_plane']['ce_final']:.4f} "
            f"group_r2={rep['event_core']['group_r2']}",
            flush=True,
        )
    return model, warmstart_info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 V8 from-zero training & multi-axis growth (twin births + settlement)"
    )
    parser.add_argument("--preset", choices=sorted(V7_PRESETS), default=None)
    parser.add_argument(
        "--corpus-seed",
        action="store_true",
        help="Derive compact V8 topology directly from train_bin spectrum and construct closed-form initial weights.",
    )
    parser.add_argument("--corpus-bus-headroom", type=float, default=1.40)
    parser.add_argument("--corpus-min-d-model", type=int, default=64)
    parser.add_argument("--corpus-max-d-model", type=int, default=160)
    parser.add_argument("--corpus-min-units", type=int, default=16)
    parser.add_argument("--corpus-max-units", type=int, default=48)
    parser.add_argument("--init-units", type=int, default=0)
    parser.add_argument("--init-rec-rank", type=int, default=0)
    parser.add_argument("--analytic-seed", action="store_true")
    parser.add_argument("--analytic-scan-bytes", type=int, default=524288)
    parser.add_argument("--analytic-max-windows", type=int, default=192)
    parser.add_argument("--analytic-lm-ridge", type=float, default=5e-4)
    parser.add_argument("--analytic-lm-irls-steps", type=int, default=20)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--val-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/v8_stage1_local"))
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--max-wall-s", type=float, default=0.0)
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Optional sentinel file; when present the trainer saves latest_v8.pt and exits 0 cleanly.",
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=None,
        help="Optional sentinel file; while present (and stop-file absent) training pauses between steps.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha-start", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-every-bytes", type=int, default=0)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--val-select-batches", type=int, default=None)
    parser.add_argument("--val-ctrl-batches", type=int, default=None)
    parser.add_argument("--continue-lr-schedule", action="store_true")
    parser.add_argument("--total-lr-steps", type=int, default=None)
    parser.add_argument(
        "--reset-corpus-state",
        action="store_true",
        help="Reset corpus-bound rolling val/train windows, pending growth eval, best_val carry-over, and data sampler on resume when switching corpora or seq_len.",
    )
    parser.add_argument("--cross-event-every", type=int, default=20)
    parser.add_argument("--cross-event-every-bytes", type=int, default=0)
    parser.add_argument("--cross-event-pairs", type=int, default=0)
    parser.add_argument("--cross-event-weight", type=float, default=0.15)
    parser.add_argument("--elastic-every", type=int, default=25)
    parser.add_argument("--elastic-lambda", type=float, default=0.15)
    parser.add_argument("--no-byte-budget-scale", action="store_true")
    parser.add_argument("--d-ref-ema-rate", type=float, default=0.0005)
    parser.add_argument("--growth-warmup-steps", type=int, default=300)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable segmented gradient checkpointing across event-core and expression-plane boundaries.",
    )
    parser.add_argument(
        "--grad-checkpoint-chunk",
        type=int,
        default=16,
        help="Patch segment length for event-core gradient checkpointing.",
    )
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261210)

    # 6-axis natural growth arguments
    parser.add_argument("--no-auto-grow", action="store_true")
    parser.add_argument("--grow-window", type=int, default=8)
    parser.add_argument("--grow-cooldown", type=int, default=6)
    parser.add_argument("--grow-min-gain", type=float, default=3e-4)
    parser.add_argument("--grow-pressure-threshold", type=float, default=0.45)
    parser.add_argument("--grow-min-unit-util", type=float, default=0.85)
    parser.add_argument("--grow-min-coherence", type=float, default=0.15)
    parser.add_argument("--grow-max-ineffective", type=int, default=2)
    parser.add_argument("--grow-cohort-verify-steps", type=int, default=2000)
    parser.add_argument("--grow-unlock-val-shift", type=float, default=0.05)
    parser.add_argument("--grow-max-params", type=int, default=20_000_000)
    parser.add_argument("--grow-max-units-delta", type=int, default=16)
    parser.add_argument("--grow-max-units-per-d-model", type=float, default=1.0)
    parser.add_argument("--grow-max-consecutive-units", type=int, default=None)
    parser.add_argument("--grow-max-d-model", type=int, default=768)
    parser.add_argument("--grow-bus-step", type=int, default=32)
    parser.add_argument("--grow-max-serial-stages", type=int, default=8)
    parser.add_argument("--grow-max-expr-layers", type=int, default=6)
    parser.add_argument("--grow-max-wb-cap", type=int, default=512)
    parser.add_argument("--grow-probe-batches", type=int, default=4)

    # V8 twin lifecycle (design v1.5/v1.6; the DEFAULTS are the preregistration)
    parser.add_argument("--twin-alpha-frac", type=float, default=0.5)
    parser.add_argument("--twin-boost-mult", type=float, default=3.0)
    parser.add_argument("--twin-boost-steps", type=int, default=2000)
    parser.add_argument("--twin-merge-window", type=int, default=2000)
    parser.add_argument("--eps-fp", type=float, default=1e-5)
    parser.add_argument("--settle-batches", type=int, default=12)
    # Stage-A instrumentation: force a twin birth at a set step (the natural
    # scheduler can go 4-6k steps without a units event; preregistered protocol)
    parser.add_argument(
        "--force-grow",
        action="append",
        default=[],
        help="Force a growth decision, e.g. units:1:2 (axis:group:k_pairs).",
    )
    parser.add_argument("--force-grow-at", type=int, default=0)

    # Group-Fisher pruning & endogenous homeostasis arguments
    parser.add_argument("--enable-equal-prune", action="store_true")
    parser.add_argument("--prune-on-resume", action="store_true")
    parser.add_argument("--prune-thresh-ratio", type=float, default=0.15)
    parser.add_argument("--prune-min-units", type=int, default=None)
    parser.add_argument("--prune-every-evals", type=int, default=16)
    parser.add_argument("--prune-grace-evals", type=int, default=20)
    parser.add_argument("--prune-max-val-regress", type=float, default=0.005)
    parser.add_argument("--prune-window-reset-tol", type=float, default=5e-3)
    parser.add_argument("--no-self-calibration", action="store_true")
    parser.add_argument(
        "--calib-settle-evals",
        type=int,
        default=16,
        help="Grace evals newly grown depth/bus blocks train before self-calibration probes down.",
    )
    parser.add_argument(
        "--calib-settle-min-steps",
        type=int,
        default=1500,
        help="Optimizer steps a newly grown block trains at full gate before probing; "
        "0 falls back to --calib-settle-evals.",
    )
    parser.add_argument(
        "--calib-settle-max-steps",
        type=int,
        default=3000,
        help="Settle cap: a block with no measurable gate sensitivity by then is probed.",
    )
    # V8 R2 unified protocol (Optimization Action clock + dead-unit prune + twin lifecycle)
    parser.add_argument("--r2-protocol", action="store_true")
    parser.add_argument("--opt-action-mode", action="store_true")
    parser.add_argument("--eval-action-budget", type=float, default=0.04)
    parser.add_argument("--grow-cooldown-action", type=float, default=0.20)
    parser.add_argument("--twin-boost-action", type=float, default=0.35)
    parser.add_argument("--twin-merge-action", type=float, default=0.40)
    parser.add_argument("--grow-min-slope-action", type=float, default=0.030)
    parser.add_argument("--grow-min-train-slope-action", type=float, default=0.025)
    parser.add_argument("--grow-lcb-margin-action", type=float, default=0.10)
    parser.add_argument("--growth-warmup-action", type=float, default=0.06)
    parser.add_argument("--calib-settle-min-action", type=float, default=0.30)
    parser.add_argument("--calib-settle-max-action", type=float, default=0.60)
    parser.add_argument("--r2-prune-mode", action="store_true")
    parser.add_argument("--prune-dead-rms-ratio", type=float, default=0.10)
    parser.add_argument("--prune-dead-share-ratio", type=float, default=0.15)
    parser.add_argument("--prune-min-batch", type=int, default=4)
    parser.add_argument("--prune-backoff-max-mult", type=int, default=4)
    parser.add_argument("--r2-twin-lifecycle", action="store_true")
    parser.add_argument("--twin-max-defers", type=int, default=2)
    parser.add_argument("--capacity-ceiling-gate", action="store_true")
    parser.add_argument("--max-dead-unit-frac-for-growth", type=float, default=0.05)
    parser.add_argument("--p-decorr-weight", type=float, default=None)
    parser.add_argument("--p-decorr-margin", type=float, default=0.25)
    parser.add_argument("--twin-dp-crowding-beta", type=float, default=2.0)
    parser.add_argument("--calib-min-gate-tol", type=float, default=0.03)
    args = parser.parse_args()
    if bool(args.r2_protocol):
        args.opt_action_mode = True
        args.r2_prune_mode = True
        args.r2_twin_lifecycle = True
        args.capacity_ceiling_gate = True
        if args.preset is None:
            args.corpus_seed = True
    if args.grow_max_consecutive_units is None:
        args.grow_max_consecutive_units = 1 if bool(args.r2_protocol) else 2
    if args.p_decorr_weight is None:
        args.p_decorr_weight = 1e-3 if bool(args.r2_protocol) else 0.0

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    bf16_cpu_fn = getattr(torch.cpu, "is_bf16_supported", None)
    cpu_bf16_ok = bool(bf16_cpu_fn()) if callable(bf16_cpu_fn) else False
    cuda_bf16_ok = _cuda_native_bf16_supported() if device.type == "cuda" else False
    use_bf16 = bool(args.bf16 and (cuda_bf16_ok if device.type == "cuda" else cpu_bf16_ok))
    use_tf32 = bool(device.type == "cuda" and (use_bf16 or bool(args.tf32)))
    if use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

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
        model = TaijiEventGraphV8.from_capsule(resumed_ck["capsule"], device=device)
        start_step = int(resumed_ck.get("opt_step", 0))
        warmstart_info: dict[str, Any] = {"resumed_from": str(args.resume)}
        preset_label = str(
            resumed_ck.get("preset")
            or args.preset
            or ("corpus_derived" if bool(args.corpus_seed) else "v7_seed_224")
        )
    else:
        topo_spec = V8CorpusTopologySpec(
            min_d_model=int(args.corpus_min_d_model),
            max_d_model=int(args.corpus_max_d_model),
            bus_headroom=float(args.corpus_bus_headroom),
            min_units=int(args.corpus_min_units),
            max_units=int(args.corpus_max_units),
        )
        model, warmstart_info = _build_fresh_v8_model(
            args.preset,
            train_data,
            device=device,
            corpus_seed=bool(args.corpus_seed),
            topo_spec=topo_spec,
            init_units=args.init_units,
            init_rec_rank=args.init_rec_rank,
            analytic_seed=args.analytic_seed,
            analytic_scan_bytes=args.analytic_scan_bytes,
            analytic_max_windows=args.analytic_max_windows,
            analytic_lm_ridge=args.analytic_lm_ridge,
            analytic_lm_irls_steps=args.analytic_lm_irls_steps,
            seed=args.seed,
        )
        preset_label = (
            "corpus_derived" if bool(args.corpus_seed) else str(args.preset or "v7_seed_224")
        )
    model.set_grad_checkpointing(
        bool(args.grad_checkpoint),
        event_core_chunk=max(1, int(args.grad_checkpoint_chunk)),
    )
    args.prune_min_units = _resolve_prune_min_units(
        model,
        cli_prune_min_units=args.prune_min_units,
        resumed_ck=resumed_ck,
    )
    # a forced birth is once-only across resumes: the lineage carries the stamp
    force_grow_applied = any(bool(ev.get("forced")) for ev in model.growth_lineage)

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

    # from-zero (owner ruling, design v1.6 R31): NO teacher, NO organ warmstart,
    # NO old checkpoints - alpha is pinned to 0 from step 0 and the loss stack is
    # the v7 "continue" shape (byte CE + cross-event + elastic + option losses).
    init_alpha = 0.0
    if float(args.alpha_start) != 0.0:
        raise SystemExit(
            "train_v8_stage1 is the from-zero protocol: --alpha-start must stay 0.0 "
            "(the V6 teacher path is not part of V8; see design v1.6 R31)"
        )

    optimizer = _build_adamw_v8(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, device=device
    )
    if resumed_ck is not None and isinstance(resumed_ck.get("optimizer_state_dict"), dict):
        opt_ok, opt_restored = _load_optimizer_state_preserving_moments(
            model,
            optimizer,
            resumed_ck["optimizer_state_dict"],
            resumed_ck.get("optimizer_param_names"),
        )
        if opt_ok:
            print(
                f"[v8_stage1] optimizer state restored (tensors={opt_restored})",
                flush=True,
            )
        else:
            print(
                "[v8_stage1] optimizer state skipped due to group/shape mismatch; fresh AdamW initialized",
                flush=True,
            )

    if resumed_ck is not None:
        torch.manual_seed(args.seed + start_step)
        init_val_loss, init_val_bpb = _eval_val_v7(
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
            not bool(args.reset_corpus_state)
            and (args.out_dir / "best_v8.pt").is_file()
            and isinstance(ckpt_best, (int, float))
            and math.isfinite(float(ckpt_best))
        ):
            best_val = min(best_val, float(ckpt_best))
        print(
            f"[v8_stage1] resume_baseline step={start_step} val={init_val_loss:.4f} bpb={init_val_bpb:.4f}",
            flush=True,
        )

    sampler = _NonRepeatingWindowSampler(
        len(train_data), args.seq_len, seed=args.seed + start_step * 1_000_003
    )
    if (
        resumed_ck is not None
        and not bool(args.reset_corpus_state)
        and isinstance(resumed_ck.get("sampler_state"), dict)
    ):
        sampler.load_state_dict(resumed_ck["sampler_state"])
    train_batch_buf = _HostBatchBuffer(int(args.batch_size), int(args.seq_len), device=device)

    grow_cfg = V7GrowthConfig(
        window_size=max(4, int(args.grow_window)),
        cooldown_evals=max(1, int(args.grow_cooldown)),
        min_val_slope=float(args.grow_min_gain),
        pressure_threshold=float(args.grow_pressure_threshold),
        min_unit_util=float(args.grow_min_unit_util),
        min_grad_coherence=float(args.grow_min_coherence),
        max_consecutive_ineffective_growths=int(args.grow_max_ineffective),
        cohort_verify_steps=int(args.grow_cohort_verify_steps),
        unlock_val_shift=float(args.grow_unlock_val_shift),
        max_params=int(args.grow_max_params),
        max_units_per_group_delta=max(4, int(args.grow_max_units_delta)),
        max_units_per_d_model=float(args.grow_max_units_per_d_model),
        max_consecutive_unit_growths=max(0, int(args.grow_max_consecutive_units)),
        max_d_model=int(args.grow_max_d_model),
        bus_dim_step=int(args.grow_bus_step),
        max_serial_stages=int(args.grow_max_serial_stages),
        max_expr_layers=int(args.grow_max_expr_layers),
        max_wb_cap=min(
            int(args.grow_max_wb_cap),
            max(
                int(model.cfg.work_buffer_cap),
                int(args.seq_len) // max(1, int(model.cfg.patch_size)),
            ),
        ),
        # V8 twin knobs (design v1.5/v1.6; defaults ARE the preregistration):
        twin_alpha_frac=float(args.twin_alpha_frac),
        twin_dp_crowding_beta=float(args.twin_dp_crowding_beta),
        twin_boost_mult=float(args.twin_boost_mult),
        twin_boost_steps=int(args.twin_boost_steps),
        twin_merge_window=int(args.twin_merge_window),
        eps_fp=float(args.eps_fp),
        # V8 R2 unified protocol:
        opt_action_mode=bool(args.opt_action_mode),
        eval_action_budget=float(args.eval_action_budget),
        cooldown_action_budget=float(args.grow_cooldown_action),
        twin_boost_action_budget=float(args.twin_boost_action),
        twin_merge_action_budget=float(args.twin_merge_action),
        min_val_slope_per_action=float(args.grow_min_slope_action),
        min_train_slope_per_action=float(args.grow_min_train_slope_action),
        plateau_lcb_margin_per_action=float(args.grow_lcb_margin_action),
        r2_twin_lifecycle=bool(args.r2_twin_lifecycle),
        twin_max_defers=max(0, int(args.twin_max_defers)),
        capacity_ceiling_gate=bool(args.capacity_ceiling_gate),
        max_dead_unit_frac_for_growth=float(args.max_dead_unit_frac_for_growth),
        dead_rms_ratio=float(args.prune_dead_rms_ratio),
        dead_share_ratio=float(args.prune_dead_share_ratio),
    )
    growth_ctrl = V7GrowthController(model.event_core.n_groups, grow_cfg)
    if resumed_ck is not None and isinstance(resumed_ck.get("growth_ctrl_state"), dict):
        # controller state is PERSISTED (INV-2 ride-along): locks, soft backoff,
        # windows and the twin verdict log survive the resume - the v7
        # lineage-seeding hacks are retired
        growth_ctrl.load_state_dict(resumed_ck["growth_ctrl_state"])
        if bool(args.reset_corpus_state):
            growth_ctrl.val_window.clear()
            growth_ctrl.train_window.clear()
            growth_ctrl.action_window.clear()
            growth_ctrl.pending_growth_eval = False
            growth_ctrl.last_growth_val_loss = None
            growth_ctrl.last_val_loss = None
            warmstart_info["growth_ctrl_state"] = "restored_reset_corpus"
            warmstart_info["reset_corpus_state"] = True
            print(
                "[v8_stage1] reset_corpus_state: cleared val/train/action windows, "
                "pending_growth_eval, and sampler for new corpus",
                flush=True,
            )
        else:
            warmstart_info["growth_ctrl_state"] = "restored"
    else:
        warmstart_info["growth_ctrl_state"] = "fresh"
    warmup_mgr = V7ParamGroupWarmupManager(default_warmup_steps=int(args.growth_warmup_steps))
    cadence = _resolve_byte_budget_cadence(
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        eval_every=int(args.eval_every),
        eval_every_bytes=int(args.eval_every_bytes),
        cross_event_every=int(args.cross_event_every),
        cross_event_every_bytes=int(args.cross_event_every_bytes),
        cross_event_pairs=int(args.cross_event_pairs),
        elastic_every=int(args.elastic_every),
        observe_every=10,
        val_select_batches=val_select_batches,
        val_ctrl_batches=val_ctrl_batches,
        grow_probe_batches=int(args.grow_probe_batches),
        scale_by_batch=not bool(args.no_byte_budget_scale),
    )
    val_select_batches = cadence["val_select_batches"]
    val_ctrl_batches = cadence["val_ctrl_batches"]
    eff_grow_probe_batches = cadence["grow_probe_batches"]
    env_compile = os.environ.get("TAIJI_COMPILE", "").strip().lower() in ("1", "true", "yes")
    use_compile = bool((args.compile or env_compile) and device.type == "cuda")
    compiled_lm = _Stage1CompiledLM(model, enabled=use_compile, mode=str(args.compile_mode))

    metrics_path = args.out_dir / "metrics.jsonl"
    growth_receipts_path = args.out_dir / "growth_receipts.jsonl"
    growth_diag_path = args.out_dir / "growth_diag.jsonl"
    prune_receipts_path = args.out_dir / "prune_receipts.jsonl"
    twin_settlements_path = args.out_dir / "twin_settlements.jsonl"
    calibration_receipts_path = args.out_dir / "calibration_receipts.jsonl"
    calib_ctrl: V7HomeostasisController | None = (
        None
        if (args.no_auto_grow or args.no_self_calibration)
        else V7HomeostasisController(
            V7SelfCalibrationConfig(
                settle_steps=max(1, int(args.calib_settle_evals)),
                settle_min_steps=max(0, int(args.calib_settle_min_steps)),
                settle_max_steps=max(0, int(args.calib_settle_max_steps)),
                settle_min_action=(
                    float(args.calib_settle_min_action) if bool(args.opt_action_mode) else 0.0
                ),
                settle_max_action=(
                    float(args.calib_settle_max_action) if bool(args.opt_action_mode) else 0.0
                ),
                min_gate_tol=float(args.calib_min_gate_tol),
            )
        )
    )
    if (
        calib_ctrl is not None
        and resumed_ck is not None
        and isinstance(resumed_ck.get("calib_ctrl_state"), dict)
    ):
        calib_ctrl.load_state_dict(resumed_ck["calib_ctrl_state"])

    def _sync_calib_tracked_axes() -> list[str]:
        if calib_ctrl is not None:
            return sorted(calib_ctrl.sync_tracked_axes(model))
        model.gates.set_tracked_axes(frozenset())
        return []

    tracked_axes_init = _sync_calib_tracked_axes()
    print(
        f"[v8_stage1] start device={device} bf16={use_bf16} tf32={use_tf32} "
        f"fused_adamw={bool(optimizer.defaults.get('fused'))} compile={compiled_lm.enabled} "
        f"grad_ckpt={bool(model.grad_checkpointing)}/{model.grad_checkpoint_chunk} "
        f"tracked_axes={tracked_axes_init} preset={preset_label} "
        f"prune_min_units={args.prune_min_units} "
        f"topo={model.topology_summary()} start_step={start_step} "
        f"target_steps={args.steps} max_wall_s={args.max_wall_s:.0f} "
        f"sched=(offset={sched_offset}/{sched_total} peak={eff_peak_lr:.2e}) "
        f"cadence={cadence} from_zero_alpha={init_alpha:.3f} "
        f"r2_protocol={bool(args.r2_protocol)} opt_action_mode={bool(args.opt_action_mode)} "
        f"p_decorr=({float(args.p_decorr_weight):.4g},{float(args.p_decorr_margin):.2f}) "
        f"dp_beta={float(args.twin_dp_crowding_beta):.2f} gate_tol={float(args.calib_min_gate_tol):.2f} "
        f"twin=(alpha_frac={grow_cfg.twin_alpha_frac} boost={grow_cfg.twin_boost_mult}x"
        f"/{grow_cfg.twin_boost_steps} window={grow_cfg.twin_merge_window}) "
        f"warmstart={warmstart_info}",
        flush=True,
    )

    eff_eval_action = max(1e-6, float(args.eval_action_budget))
    prune_every_action = eff_eval_action * float(max(1, int(args.prune_every_evals)))
    prune_backoff_mult = 1
    cur_action = float(growth_ctrl.cum_opt_action)
    next_eval_action = cur_action + eff_eval_action
    next_prune_action = cur_action + prune_every_action
    if resumed_ck is not None and isinstance(resumed_ck.get("r2_clock_state"), dict):
        rcs = resumed_ck["r2_clock_state"]
        prune_backoff_mult = max(1, int(rcs.get("prune_backoff_mult", 1)))
        saved_eval_a = rcs.get("next_eval_action")
        if saved_eval_a is not None:
            next_eval_action = min(float(saved_eval_a), cur_action + eff_eval_action)
        saved_prune_a = rcs.get("next_prune_action")
        if saved_prune_a is not None:
            next_prune_action = min(
                float(saved_prune_a),
                cur_action + prune_every_action * float(prune_backoff_mult),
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
        v_loss, _ = _eval_val_v7(
            model,
            val_ctrl,
            n_batches=val_ctrl_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            use_bf16=use_bf16,
        )
        if float(args.cross_event_weight) > 0.0 and int(cw_probe_xb.shape[1]) > 4:
            cw_out = _compute_cross_event_window_loss_v7(model, cw_probe_xb[:, :-1])
            v_loss = v_loss + float(args.cross_event_weight) * float(cw_out["loss"].item())
        model.train(was_tr)
        return float(v_loss)

    if resumed_ck is not None and args.prune_on_resume:
        model, optimizer, _ = _try_equal_standing_prune_v7(
            model=model,
            optimizer=optimizer,
            growth_ctrl=growth_ctrl,
            warmup_mgr=warmup_mgr,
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
        compiled_lm.rebuild(model)
        _sync_calib_tracked_axes()

    def _build_ckpt_payload(
        step_val: int, sched_step_val: int, val_loss_val: float, val_bpb_val: float
    ) -> dict[str, Any]:
        return {
            "schema": "taiji-v8-stage1-checkpoint-v1",
            "preset": preset_label,
            "prune_min_units": int(args.prune_min_units),
            "opt_step": step_val,
            "val_loss": val_loss_val,
            "val_bpb": val_bpb_val,
            "best_val_loss": min(best_val, val_loss_val),
            "from_zero_meta": {
                "protocol": "design-taiji-v8-v1.6-R31",
                "alpha_start": args.alpha_start,
                "temperature": args.temperature,
                "warmstart": warmstart_info,
                "twin_cfg": {
                    "alpha_frac": grow_cfg.twin_alpha_frac,
                    "boost_mult": grow_cfg.twin_boost_mult,
                    "boost_steps": grow_cfg.twin_boost_steps,
                    "merge_window": grow_cfg.twin_merge_window,
                    "eps_fp": grow_cfg.eps_fp,
                },
            },
            "capsule": model.export_capsule(),
            "growth_ctrl_state": growth_ctrl.state_dict(),
            "calib_ctrl_state": calib_ctrl.state_dict() if calib_ctrl is not None else None,
            "r2_clock_state": {
                "cum_opt_action": float(growth_ctrl.cum_opt_action),
                "next_eval_action": float(next_eval_action),
                "next_prune_action": float(next_prune_action),
                "prune_backoff_mult": int(prune_backoff_mult),
                "prune_every_action": float(prune_every_action),
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "optimizer_param_names": _collect_optimizer_param_names(model, optimizer),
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
            "latest_v8.pt",
            "best_v8.pt",
            "metrics.jsonl",
            "growth_receipts.jsonl",
            "growth_diag.jsonl",
            "prune_receipts.jsonl",
            "twin_settlements.jsonl",
            "calibration_receipts.jsonl",
        ):
            src_f = args.out_dir / fname
            if src_f.is_file():
                dst_f = args.sync_dir / fname
                dst_tmp = args.sync_dir / f".{fname}.tmp"
                try:
                    shutil.copy2(src_f, dst_tmp)
                    dst_tmp.replace(dst_f)
                except OSError:
                    dst_tmp.unlink(missing_ok=True)
                    shutil.copy2(src_f, dst_f)

    t0 = time.perf_counter()
    paused_wall_s = 0.0
    bytes_done = 0
    eval_counter = 0
    evals_since_growth = int(args.prune_grace_evals)
    last_step = start_step
    last_sched_step = sched_offset
    last_val_loss = best_val
    last_val_bpb = (best_val / math.log(2.0)) if math.isfinite(best_val) else float("inf")

    def _sigterm_to_interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    prev_sigterm = None
    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _sigterm_to_interrupt)
    except (ValueError, OSError, AttributeError):
        prev_sigterm = None

    model.train()
    try:
        for local_idx in range(1, args.steps + 1):
            if args.pause_file is not None and args.pause_file.exists():
                pause_started = time.perf_counter()
                while args.pause_file.exists():
                    if args.stop_file is not None and args.stop_file.exists():
                        break
                    time.sleep(0.5)
                paused_wall_s += max(0.0, time.perf_counter() - pause_started)

            step = start_step + local_idx
            sched_step = sched_offset + local_idx
            cur_lr = _compute_scheduled_lr(
                sched_step, sched_total, eff_warmup, eff_peak_lr, eff_min_lr
            )
            for pg in optimizer.param_groups:
                if not pg.get("_v7_warmup", False):
                    pg["lr"] = cur_lr
            warmup_mgr.apply_group_lrs(cur_lr)

            alpha = 0.0  # from-zero protocol: the teacher KL term is never active

            batch = train_batch_buf.sample_into(sampler, train_data, args.batch_size, device)
            inp, tgt = batch[:, :-1], batch[:, 1:]

            do_cross_event = (
                cadence["cross_event_every"] > 0 and local_idx % cadence["cross_event_every"] == 0
            )
            cw_loss_val = 0.0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                v8_logits = compiled_lm(
                    inp,
                    observe_energies=(local_idx == 1 or local_idx % cadence["observe_every"] == 0),
                )
                losses = compute_stage1_annealed_byte_distill_loss(
                    v8_logits, tgt, None, alpha=alpha, temperature=args.temperature
                )
                total_loss = losses["loss"]
                if do_cross_event:
                    cw_res = _compute_cross_event_window_loss_v7(
                        model, inp, n_pairs=cadence["cross_event_pairs"]
                    )
                    total_loss = total_loss + float(args.cross_event_weight) * cw_res["loss"]
                    cw_loss_val = float(cw_res["loss"].detach().item())
                if float(args.p_decorr_weight) > 0.0:
                    p_decorr = compute_event_core_p_decorr_loss(
                        model.event_core, margin=float(args.p_decorr_margin)
                    )
                    total_loss = total_loss + float(args.p_decorr_weight) * p_decorr
            total_loss.backward()

            if calib_ctrl is not None and (
                calib_ctrl.has_active_calibration() or calib_ctrl.has_resting_capacity()
            ):
                calib_ctrl.observe_sensitivity_grads(model)
            else:
                model.gates.clear_pending_leaves()

            # Conflict-projected Matryoshka elastic self-distillation
            do_elastic = (
                cadence["elastic_every"] > 0
                and float(args.elastic_lambda) > 0.0
                and local_idx % cadence["elastic_every"] == 0
            )
            d_sub = max(
                model.head_dim,
                ((model.cfg.d_model // 2) // model.head_dim) * model.head_dim,
            )
            if do_elastic and d_sub < model.cfg.d_model:
                params = list(model.parameters())
                full_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    sub_logits = compiled_lm(inp, d_active=d_sub)
                    t_probs = F.softmax(v8_logits.detach().float(), dim=-1)
                    l_el = F.cross_entropy(
                        sub_logits.reshape(-1, sub_logits.shape[-1]), tgt.reshape(-1)
                    ) + F.kl_div(
                        F.log_softmax(sub_logits.float(), dim=-1), t_probs, reduction="batchmean"
                    )
                l_el.backward()
                el_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]
                project_elastic_gradients_(
                    params,
                    full_grads,
                    el_grads,
                    lambda_el=float(args.elastic_lambda),
                    optimizer=optimizer,
                    per_tensor=True,
                )

            if not args.no_auto_grow or args.enable_equal_prune:
                growth_ctrl.observe_step(
                    model,
                    losses["ce_loss"].detach(),
                    defer_sync=(device.type == "cuda"),
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            warmup_mgr.snapshot_pre_step()
            optimizer.step()
            warmup_mgr.step(cur_lr)
            cur_action = growth_ctrl.advance_opt_action(cur_lr)

            if model.d_ref < float(model.cfg.d_model):
                model.step_d_ref_anneal_(ema_rate=float(args.d_ref_ema_rate))
            if getattr(model, "_window_thaw_remaining", 0) > 0:
                model.step_window_tail_thaw_()

            last_step = step
            last_sched_step = sched_step
            bytes_done += int(inp.numel())
            active_elapsed = max(0.0, time.perf_counter() - t0 - paused_wall_s)
            hit_wall_limit = args.max_wall_s > 0.0 and active_elapsed >= float(args.max_wall_s)
            hit_stop_file = args.stop_file is not None and args.stop_file.exists()

            if bool(args.opt_action_mode):
                is_scheduled_eval = cur_action + 1e-12 >= next_eval_action
            else:
                is_scheduled_eval = local_idx % cadence["eval_every"] == 0

            if (
                local_idx == 1
                or is_scheduled_eval
                or local_idx == args.steps
                or hit_wall_limit
                or hit_stop_file
            ):
                if bool(args.opt_action_mode) and is_scheduled_eval:
                    while next_eval_action <= cur_action + 1e-12:
                        next_eval_action += eff_eval_action
                elapsed = max(1e-6, time.perf_counter() - t0 - paused_wall_s)
                bps = bytes_done / elapsed
                val_loss, val_bpb = _eval_val_v7(
                    model,
                    val_select,
                    n_batches=val_select_batches,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                    use_bf16=use_bf16,
                )
                ctrl_val_loss, _ = _eval_val_v7(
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
                    "opt_action": round(cur_action, 6),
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
                    "d_ref": round(model.d_ref, 2),
                }
                print(
                    f"[v8_stage1] step={step} bps={bps:.1f} lr={cur_lr:.2e} alpha={alpha:.3f} "
                    f"ce={rec['ce_loss']:.4f} kl={rec['kl_loss']:.4f} cw={cw_loss_val:.4f} "
                    f"val={val_loss:.4f} bpb={val_bpb:.4f} ctrl={ctrl_val_loss:.4f}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                ckpt_payload = _build_ckpt_payload(step, sched_step, val_loss, val_bpb)
                if val_loss < best_val:
                    best_val = val_loss
                    _atomic_torch_save(ckpt_payload, args.out_dir / "best_v8.pt")

                pruned_this_eval = False
                grew_this_eval = False
                calibrated_excised_this_eval = False
                settled_structural = False
                if is_scheduled_eval and not hit_wall_limit and not hit_stop_file:
                    eval_counter += 1
                    evals_since_growth += 1
                    calib_active = calib_ctrl is not None and calib_ctrl.has_active_calibration()
                    if bool(args.opt_action_mode):
                        prune_cd_ready = (
                            growth_ctrl.cooldown_until_action <= 0.0
                            or cur_action + 1e-12 >= growth_ctrl.cooldown_until_action
                        )
                        prune_due = (
                            args.enable_equal_prune
                            and not calib_active
                            and prune_cd_ready
                            and cur_action + 1e-12 >= next_prune_action
                        )
                    else:
                        prune_due = (
                            args.enable_equal_prune
                            and not calib_active
                            and eval_counter % max(1, int(args.prune_every_evals)) == 0
                            and evals_since_growth >= int(args.prune_grace_evals)
                            and growth_ctrl.cooldown_rem == 0
                        )
                    if prune_due:
                        model, optimizer, pruned_this_eval = _try_equal_standing_prune_v7(
                            model=model,
                            optimizer=optimizer,
                            growth_ctrl=growth_ctrl,
                            warmup_mgr=warmup_mgr,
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
                        _sync_calib_tracked_axes()
                        if bool(args.opt_action_mode):
                            if pruned_this_eval:
                                prune_backoff_mult = 1
                            else:
                                prune_backoff_mult = min(
                                    max(1, int(args.prune_backoff_max_mult)),
                                    prune_backoff_mult * 2,
                                )
                            next_prune_action = cur_action + prune_every_action * float(
                                prune_backoff_mult
                            )

                run_ctrl_eval = is_scheduled_eval if bool(args.opt_action_mode) else (local_idx > 1)
                force_grow_due = bool(
                    args.force_grow
                    and not force_grow_applied
                    and int(args.force_grow_at) > 0
                    and step >= int(args.force_grow_at)
                )

                if (
                    calib_ctrl is not None
                    and run_ctrl_eval
                    and not pruned_this_eval
                    and not hit_wall_limit
                    and calib_ctrl.has_active_calibration()
                ):
                    pre_cal_named = list(model.named_parameters())
                    cal_res = calib_ctrl.step_training_calibration(
                        model,
                        step=step,
                        eval_fn=_eval_joint_for_calibration,
                        opt_action=cur_action,
                    )
                    for exc_ev in cal_res.get("excisions", []):
                        calibrated_excised_this_eval = True
                        optimizer = _rebuild_adamw_preserving_state_v7(
                            optimizer,
                            pre_cal_named,
                            model,
                            lr=cur_lr,
                            weight_decay=args.weight_decay,
                            keep_bus_indices=exc_ev.get("keep_bus_indices"),
                            keep_head_indices=exc_ev.get("keep_heads"),
                        )
                        warmup_mgr.prune_invalid(
                            {id(p) for p in model.parameters()}, optimizer=optimizer
                        )
                        pre_cal_named = list(model.named_parameters())
                        print(
                            f"[v8_stage1] CALIBRATION_EXCISE axis={exc_ev.get('op')} step={step} "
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
                    _sync_calib_tracked_axes()

                if (
                    not args.no_auto_grow
                    and (run_ctrl_eval or force_grow_due)
                    and not pruned_this_eval
                    and not calibrated_excised_this_eval
                    and not hit_wall_limit
                ):
                    if int(args.grow_probe_batches) > 0:
                        g_half_a, g_half_b, bus_half_a, bus_half_b = (
                            _probe_fixed_weight_coherence_v7(
                                model,
                                train_data,
                                n_batches=eff_grow_probe_batches,
                                batch_size=args.batch_size,
                                seq_len=args.seq_len,
                                device=device,
                                use_bf16=use_bf16,
                                seed=args.seed + step * 31 + 17,
                            )
                        )
                        growth_ctrl.observe_static_probe(
                            g_half_a, g_half_b, bus_half_a=bus_half_a, bus_half_b=bus_half_b
                        )
                    # V8 twin settlement (design v1.3 R13 / v1.4 R19 / v1.5 R29):
                    # pairs at or past t* get their merge_dval read batch-by-batch
                    # on the SAME deterministic stream - live vs the in-place
                    # merged probe (functionally identical to the true merged
                    # network, no irreversible compaction until the verdict).
                    for due_item in growth_ctrl.twin_pairs_due(model, step, cur_action=cur_action):
                        g_set = int(due_item["group"])
                        live_losses = _per_batch_val_losses_v8(
                            model,
                            val_ctrl,
                            n_batches=val_ctrl_batches,
                            batch_size=args.batch_size,
                            seq_len=args.seq_len,
                            device=device,
                            use_bf16=use_bf16,
                        )
                        probe = growth_ctrl.probe_pair_merged_(
                            model, g_set, str(due_item["src_id"]), str(due_item["dst_id"])
                        )
                        if probe is None:
                            continue
                        merged_losses = _per_batch_val_losses_v8(
                            model,
                            val_ctrl,
                            n_batches=val_ctrl_batches,
                            batch_size=args.batch_size,
                            seq_len=args.seq_len,
                            device=device,
                            use_bf16=use_bf16,
                        )
                        d_b = [lv - mv for lv, mv in zip(live_losses, merged_losses, strict=True)]
                        pre_settle_named = list(model.named_parameters())
                        verdict = growth_ctrl.settle_pair(
                            model, probe, d_b, step=step, cur_action=cur_action
                        )
                        print(
                            f"[v8_stage1] TWIN_SETTLE step={step} g={g_set} "
                            f"verdict={verdict['verdict']} merge_dval={verdict['merge_dval']:.2e} "
                            f"eps={verdict['eps_noise']:.2e} cos_r={verdict['cos_r']:.4f} "
                            f"n={verdict['n_batches']}",
                            flush=True,
                        )
                        with twin_settlements_path.open("a", encoding="utf-8") as sh:
                            sh.write(json.dumps(verdict, ensure_ascii=False) + "\n")
                        if verdict["structural"]:
                            # the real merge retired the child: rebuild so the
                            # moments map onto the surviving tensors
                            optimizer = _rebuild_adamw_preserving_state_v7(
                                optimizer,
                                pre_settle_named,
                                model,
                                lr=cur_lr,
                                weight_decay=args.weight_decay,
                            )
                            compiled_lm.rebuild(model)
                            settled_structural = True
                    decision = growth_ctrl.evaluate_and_plan(
                        model,
                        val_loss=ctrl_val_loss,
                        cur_lr=cur_lr,
                        peak_lr=eff_peak_lr,
                        fallback_train_ce=float(losses["ce_loss"].item()),
                        step=step,
                        cur_action=cur_action,
                        calibrating_axes=(
                            calib_ctrl.active_calibration_axes() if calib_ctrl is not None else ()
                        ),
                    )
                    # stage-A instrumentation (preregistered): force a twin birth
                    # at a set step - the natural scheduler can go 4-6k steps
                    # without a units event, and the A protocol needs one
                    if (
                        args.force_grow
                        and not force_grow_applied
                        and int(args.force_grow_at) > 0
                        and step >= int(args.force_grow_at)
                    ):
                        parsed_force = _parse_force_grow(args.force_grow)
                        if parsed_force is not None:
                            axis_f, deltas_f = parsed_force
                            decision = V7GrowthDecision(
                                should_grow=True,
                                reason="forced_stage_a",
                                axis=axis_f,
                                deltas=deltas_f,
                            )
                            force_grow_applied = True
                    p_summary = {
                        str(k): round(v, 4) for k, v in sorted(decision.group_pressures.items())
                    }
                    u_summary = {
                        str(k): round(v, 4) for k, v in sorted(decision.group_utils.items())
                    }
                    c_summary = {
                        str(k): round(v, 4) for k, v in sorted(decision.group_coherences.items())
                    }
                    coh_mode = (
                        "static_probe"
                        if any(st.static_obs > 0 for st in growth_ctrl.group_stats)
                        else "step_ema"
                    )
                    diag_rec = {
                        "step": step,
                        "opt_action": round(cur_action, 6),
                        "ctrl_val_loss": round(ctrl_val_loss, 4),
                        "should_grow": bool(decision.should_grow),
                        "axis": decision.axis,
                        "reason": str(decision.reason),
                        "coh_mode": coh_mode,
                        "group_pressures": p_summary,
                        "group_utils": u_summary,
                        "group_coherences": c_summary,
                        "bus_coherence": round(decision.bus_coherence, 4),
                        "locked_axes": decision.locked_axes,
                        "val_slope": round(decision.val_slope, 6),
                        "val_lcb": round(decision.val_lcb, 6),
                        "val_n_eff": round(decision.val_n_eff, 2),
                        "micro_yield": bool(growth_ctrl.micro_verification_failed),
                        "twin_pairs_live": len(model.event_core.twin_pairs),
                        "twin_undiff_frac": round(growth_ctrl._undifferentiated_fraction(model), 4),
                        "cohort_verdicts": (
                            _cohort_remove_dval_v7(
                                model,
                                growth_ctrl.last_cohort_verdicts,
                                val_ctrl,
                                n_batches=val_ctrl_batches,
                                batch_size=args.batch_size,
                                seq_len=args.seq_len,
                                device=device,
                                use_bf16=use_bf16,
                                intact_loss=ctrl_val_loss,
                            )
                            if growth_ctrl.last_cohort_verdicts
                            else []
                        ),
                    }
                    print(
                        f"[v8_stage1] grow_diag step={step} axis={decision.axis} reason={decision.reason} "
                        f"coh_mode={coh_mode} p={p_summary} coh={c_summary} "
                        f"bus_coh={decision.bus_coherence:.3f} lcb={decision.val_lcb:.5f}",
                        flush=True,
                    )
                    with growth_diag_path.open("a", encoding="utf-8") as dh:
                        dh.write(json.dumps(diag_rec, ensure_ascii=False) + "\n")

                    if decision.should_grow:
                        rebounded = False
                        # V8: the resting-gate rebound is MACRO-ONLY - the units
                        # axis runs its own rules from step 0 (twin births), no
                        # V7-era intercepts; rec_rank likewise stays untouched
                        if (
                            calib_ctrl is not None
                            and calib_ctrl.has_resting_capacity()
                            and decision.axis not in ("units", "rec_rank")
                        ):
                            reb_res = calib_ctrl.try_rebound_resting_(
                                model, axis=decision.axis, force_pressure=True, step=step
                            )
                            if reb_res.get("rebounded"):
                                rebounded = True
                                growth_ctrl.val_window.clear()
                                growth_ctrl.train_window.clear()
                                growth_ctrl.action_window.clear()
                                if growth_ctrl.cfg.opt_action_mode:
                                    growth_ctrl.cooldown_rem = 0
                                    growth_ctrl.cooldown_until_action = cur_action + float(
                                        growth_ctrl.cfg.cooldown_action_budget
                                    )
                                else:
                                    growth_ctrl.cooldown_rem = growth_ctrl.cfg.cooldown_evals
                                grew_this_eval = True
                                print(
                                    f"[v8_stage1] CALIBRATION_REBOUND step={step} "
                                    f"axis={reb_res.get('axis')} idx={reb_res.get('index')} "
                                    f"gate={reb_res.get('from_gate')}->{reb_res.get('to_gate')}",
                                    flush=True,
                                )
                                with calibration_receipts_path.open("a", encoding="utf-8") as ch:
                                    ch.write(json.dumps(reb_res, ensure_ascii=False) + "\n")
                                _sync_calib_tracked_axes()
                        if not rebounded:
                            old_named_params = list(model.named_parameters())
                            old_shapes = {n: tuple(p.shape) for n, p in old_named_params}
                            applied = growth_ctrl.apply_growth_plan(
                                model,
                                decision,
                                seed=args.seed + step,
                                step=step,
                                cur_action=cur_action,
                            )
                            if str(decision.reason) == "forced_stage_a":
                                # the lineage stamp that makes force-once resume-safe
                                for ev in applied.get("events", []):
                                    ev["forced"] = True
                            # V8: a twin birth INHERITS the parent's moments
                            # (x0.5/x0.25 Z-dynamics, 1.0/1.0 readout) - the v7
                            # zero-reset of newborn unit slots is exactly what
                            # twins must NOT get.  rec_rank keeps the zero-reset
                            # (zero-born rank slices are proven macro mechanics).
                            reset_u_ranges: dict[int, tuple[int, int]] | None = None
                            reset_r_ranges: dict[int, tuple[int, int]] | None = None
                            if decision.axis == "rec_rank":
                                reset_r_ranges = {
                                    int(ev["group_idx"]): (
                                        int(ev["before_rec_rank"]),
                                        int(ev["after_rec_rank"]),
                                    )
                                    for ev in applied.get("events", [])
                                    if int(ev.get("after_rec_rank", 0))
                                    > int(ev.get("before_rec_rank", 0))
                                } or None
                            optimizer = _rebuild_adamw_preserving_state_v7(
                                optimizer,
                                old_named_params,
                                model,
                                lr=cur_lr,
                                weight_decay=args.weight_decay,
                                reset_unit_ranges=reset_u_ranges,
                                reset_rank_ranges=reset_r_ranges,
                            )
                            _register_growth_warmup_v8(
                                warmup_mgr,
                                old_shapes,
                                model,
                                decision,
                                applied,
                                warmup_steps=int(args.growth_warmup_steps),
                                optimizer=optimizer,
                                cur_lr=cur_lr,
                                peak_lr=eff_peak_lr,
                                warmup_action=(
                                    float(args.growth_warmup_action)
                                    if bool(args.opt_action_mode)
                                    else 0.0
                                ),
                            )
                            if decision.axis == "units":
                                # the Theorem-1 birth semantics, in order: the
                                # rebuild mapped the parent moments onto the
                                # padded tensors; inheritance rescales BOTH twin
                                # slots; the boost puts the twin slices at
                                # M_lr x from step 1 (ramp_steps=1)
                                for ev in applied.get("events", []):
                                    gi_ev = int(ev.get("group_idx", -1))
                                    pairs_ev = list(ev.get("pairs", []))
                                    if not pairs_ev:
                                        continue
                                    n_inherited = growth_ctrl.inherit_twin_moments(
                                        optimizer, model.event_core, gi_ev, pairs_ev
                                    )
                                    growth_ctrl.register_twin_boost(
                                        warmup_mgr,
                                        model.event_core,
                                        gi_ev,
                                        pairs_ev,
                                        boost_mult=float(growth_ctrl.cfg.twin_boost_mult),
                                        boost_steps=int(growth_ctrl.cfg.twin_boost_steps),
                                        boost_action=(
                                            float(growth_ctrl.cfg.twin_boost_action_budget)
                                            if bool(args.opt_action_mode)
                                            else 0.0
                                        ),
                                    )
                                    print(
                                        f"[v8_stage1] TWIN_BIRTH step={step} g={gi_ev} "
                                        f"pairs={len(pairs_ev)} "
                                        f"alpha_frac={growth_ctrl.cfg.twin_alpha_frac} "
                                        f"moments_inherited={n_inherited} "
                                        f"boost={growth_ctrl.cfg.twin_boost_mult}x"
                                        f"/{growth_ctrl.cfg.twin_boost_steps} "
                                        f"m_eff={ev.get('m_eff_source')} "
                                        f"top8={ev.get('m_eff_energy_top8')}",
                                        flush=True,
                                    )
                            _record_growth_applied_v8(
                                growth_ctrl,
                                decision,
                                model=model,
                                applied=applied,
                                step=step,
                            )
                            if calib_ctrl is not None and decision.axis in (
                                "bus_dim",
                                "serial_stage",
                                "expr_layer",
                                "window",
                                "evidence_head",
                            ):
                                calib_ctrl.register_growth(
                                    model,
                                    decision.axis,
                                    applied,
                                    step=step,
                                    pre_growth_val=ctrl_val_loss,
                                    opt_action=cur_action,
                                )
                                _sync_calib_tracked_axes()
                            evals_since_growth = 0
                            grew_this_eval = True
                            g_rec = {
                                "step": step,
                                "opt_action": round(cur_action, 6),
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
                                f"[v8_stage1] NATURAL_GROWTH axis={decision.axis} step={step} "
                                f"params={applied['before_params']}->{applied['after_params']} "
                                f"topo={applied['topology']}",
                                flush=True,
                            )
                            with growth_receipts_path.open("a", encoding="utf-8") as gh:
                                gh.write(json.dumps(g_rec, ensure_ascii=False) + "\n")

                if (
                    pruned_this_eval
                    or grew_this_eval
                    or calibrated_excised_this_eval
                    or settled_structural
                    or compiled_lm.model is not model
                ):
                    compiled_lm.rebuild(model)
                _atomic_torch_save(
                    _build_ckpt_payload(step, sched_step, val_loss, val_bpb),
                    args.out_dir / "latest_v8.pt",
                )
                _sync_out_dir()
                if hit_stop_file:
                    print(
                        f"[v8_stage1] stop_file_reached step={step}; stopping cleanly",
                        flush=True,
                    )
                    break
                if hit_wall_limit:
                    print(
                        f"[v8_stage1] wall_limit_reached step={step} "
                        f"elapsed={elapsed:.1f}s/{float(args.max_wall_s):.1f}s; stopping cleanly",
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        if last_step > start_step:
            _atomic_torch_save(
                _build_ckpt_payload(last_step, last_sched_step, last_val_loss, last_val_bpb),
                args.out_dir / "latest_v8.pt",
            )
            _sync_out_dir()
        print(f"[v8_stage1] interrupted at step={last_step}; saved latest_v8.pt", flush=True)
        return
    finally:
        if prev_sigterm is not None:
            with contextlib.suppress(ValueError, OSError, AttributeError):
                signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()
