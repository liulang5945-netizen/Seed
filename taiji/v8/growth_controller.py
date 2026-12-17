"""Statistically calibrated multi-axis growth controller & Fisher saliency for Taiji v8.

Extracted from the proven v7 controller (owner ruling 2026-12-13, design v1.6
R31) with the V7 micro-birth patch chain surgically removed and the V8 twin
lifecycle built in its place.

KEPT engines (semantics unchanged from their proven versions):
  - Unbiased Group-Fisher saliency `E[(sum_{i in unit} w_i * g_i)^2]` over the
    full in+out edges, with the weight-norm-sq fallback.
  - Newey-West HAC variance & effective sample size `n_eff` + Bonferroni
    multiple-testing correction in plateau detection (V5).
  - `V7ParamGroupWarmupManager` post-step delta scaling; twin-slice boost uses
    its `register_slice_mask` with `ramp_steps=1`.
  - Macro zero-perturbation axis dispatch (bus/cog/serial/expr/window/head).
  - Cohort retention verdicts, window protection, val-shift unlock.
  - The V6 post-growth effectiveness settlement WITH the cross-axis unlock
    (effective serial/expr growth unlocks every group's units lock) - present
    in v6, lost in v7, restored in v8.

CUT (the V7 patch chain, owner ruling):
  - The whole credit-birth path: `birth_loop_kernel`, `get_credit_pair`,
    `get_credit_directions`, `live_unit_p_scale`, `credit_birth_cap`, the
    `unit_credit_init` / `unit_p_scale_align` / `unit_r_scale` /
    `credit_energy_floor` config fields, and the zero-born dispatch.
  - `seed_cohorts_from_lineage` / `seed_micro_yield_from_lineage` - controller
    state is now PERSISTED (`state_dict` / `load_state_dict`), closing the
    recorded honest gap that locks and backoff did not survive a resume.

BUILT NEW for V8 (design v1.5/v1.6):
  - The only micro birth is the Theorem-1 P-side split: top-Fisher sources
    (wide-in full-pool, lineage-guarded), `d_p` from the group's
    bypass-gradient credit matrix (float64 SVD, Gram-Schmidt), dispatched to
    `event_core.grow_units_split_p_`.
  - Moment inheritance and twin boost as public birth semantics
    (`inherit_twin_moments`, `register_twin_boost`), invoked by the trainer
    right after its optimizer rebuild.
  - The three-state merge_dval settlement (`twin_pairs_due` ->
    `probe_pair_merged_` -> `settle_pair`) with
    `eps_noise = max(eps_fp, 2 * batch-paired SE)`.
  - Wide-in guards: <= 2 pairs per event, no re-split of undifferentiated
    twins, undifferentiated backlog > 25% defers the units axis.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

__all__ = [
    "compute_newey_west_slope_test",
    "bonferroni_critical_t",
    "V7ParamGroupWarmupManager",
    "V7GrowthConfig",
    "V7GroupStats",
    "V7GrowthDecision",
    "V7GrowthController",
]


def _normal_sf(z: float) -> float:
    return 0.5 * math.erfc(max(0.0, float(z)) / math.sqrt(2.0))


_DEFAULT_EVIDENCE_DELTAS: tuple[float, ...] = (0.0, 0.05, 0.5, 0.01, 0.2, 1.0)


def _inv_normal_sf(p: float) -> float:
    p_c = max(1e-12, min(0.5, float(p)))
    lo, hi = 0.0, 12.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _normal_sf(mid) > p_c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bonferroni_critical_t(base_t: float, n_axes: int) -> float:
    """Adjust critical t-threshold for testing `n_axes` simultaneous growth hypotheses."""
    k = max(1, int(n_axes))
    if k == 1:
        return float(base_t)
    p_single = _normal_sf(abs(float(base_t)))
    return float(_inv_normal_sf(p_single / float(k)))


def compute_newey_west_slope_test(
    values: Sequence[float],
    *,
    x_values: Sequence[float] | None = None,
    max_lag: int = 2,
) -> dict[str, float]:
    """OLS slope with lag-1 autocorrelation `n_eff` and Newey-West HAC standard error."""
    n = len(values)
    if x_values is not None and len(x_values) != n:
        raise ValueError(f"x_values length ({len(x_values)}) must match values length ({n})")
    if n < 3:
        return {
            "slope": 0.0,
            "t_ols": 0.0,
            "t_nw": 0.0,
            "rho1": 0.0,
            "n_eff": float(n),
            "se_nw": 1e-6,
            "resid_std": 0.0,
        }
    y_mean = sum(values) / float(n)
    if x_values is None:
        t_mean = 0.5 * float(n - 1)
        xs = [float(i) - t_mean for i in range(n)]
    else:
        x_mean = sum(float(x) for x in x_values) / float(n)
        xs = [float(x) - x_mean for x in x_values]
    dys = [float(y) - y_mean for y in values]
    sxx = sum(x * x for x in xs)
    if sxx <= 1e-12:
        return {
            "slope": 0.0,
            "t_ols": 0.0,
            "t_nw": 0.0,
            "rho1": 0.0,
            "n_eff": float(n),
            "se_nw": 1e-6,
            "resid_std": 0.0,
        }
    slope = sum(x * dy for x, dy in zip(xs, dys, strict=True)) / sxx
    resids = [dy - slope * x for x, dy in zip(xs, dys, strict=True)]
    sse = sum(e * e for e in resids)
    resid_var = sse / float(max(1, n - 2))
    resid_std = math.sqrt(max(0.0, resid_var))

    if sse <= 1e-18:
        return {
            "slope": float(slope),
            "t_ols": 0.0,
            "t_nw": 0.0,
            "rho1": 0.0,
            "n_eff": float(n),
            "se_nw": 1e-6,
            "resid_std": 0.0,
        }

    # Lag-1 autocorrelation & effective sample size
    cov1 = sum(resids[i] * resids[i - 1] for i in range(1, n))
    rho1 = max(-0.95, min(0.95, cov1 / sse))
    n_eff = max(2.0, float(n) * (1.0 - rho1) / max(1e-6, 1.0 + rho1))
    n_eff = min(float(n) * 2.0, n_eff)

    # OLS SE
    se_ols = math.sqrt(max(1e-18, resid_var / sxx))
    t_ols = slope / se_ols

    # Newey-West HAC variance on score s_t = x_t * e_t
    scores = [x * e for x, e in zip(xs, resids, strict=True)]
    gamma0 = sum(s * s for s in scores)
    hac = gamma0
    eff_lag = max(0, min(int(max_lag), n - 2))
    for lag in range(1, eff_lag + 1):
        w_l = 1.0 - float(lag) / float(eff_lag + 1)
        cov_l = sum(scores[t] * scores[t - lag] for t in range(lag, n))
        hac += 2.0 * w_l * cov_l
    hac_var = max(1e-18, hac / (sxx * sxx))
    # Floor by inflation from effective sample size n_eff so finite samples remain conservative
    neff_var = (resid_var / sxx) * (float(n) / n_eff)
    se_nw = math.sqrt(max(hac_var, neff_var, 1e-18))
    t_nw = slope / se_nw
    return {
        "slope": float(slope),
        "t_ols": float(t_ols),
        "t_nw": float(t_nw),
        "rho1": float(rho1),
        "n_eff": float(n_eff),
        "se_nw": float(se_nw),
        "resid_std": float(resid_std),
    }


class V7ParamGroupWarmupManager:
    """Applies local LR ramp-up & late-birth catch-up boost via param groups and slice scaling."""

    def __init__(self, default_warmup_steps: int = 300) -> None:
        self.default_warmup_steps = max(1, int(default_warmup_steps))
        self._group_schedules: list[dict[str, Any]] = []
        self._slice_schedules: list[dict[str, Any]] = []

    @staticmethod
    def compute_catchup_boost(
        cur_lr: float,
        peak_lr: float,
        *,
        target_frac: float = 0.5,
        max_boost: float = 2.0,
    ) -> float:
        """Compute catch-up LR multiplier so late-born units/layers aren't starved by cosine decay.

        Target 0.5 * peak, cap 2x - the owner's final ruling (design v1.5 R30):
        the 4x cap could fling the trunk; 2x keeps late-born capacity fed
        without ballistic steps.  The frozen invariant lives in this default.
        """
        if peak_lr <= 0.0 or cur_lr <= 0.0 or max_boost <= 1.0:
            return 1.0
        target_lr = float(peak_lr) * max(0.0, float(target_frac))
        if cur_lr >= target_lr:
            return 1.0
        return float(min(float(max_boost), max(1.0, target_lr / float(cur_lr))))

    @staticmethod
    def _schedule_mult(
        step_idx: int,
        total_steps: int,
        ramp_steps: int,
        boost_mult: float,
    ) -> float:
        """1-based step multiplier: classic 0->1 ramp when boost<=1, else ramp->boost->cosine 1."""
        t = max(1, int(step_idx))
        total = max(1, int(total_steps))
        if boost_mult <= 1.0 + 1e-6:
            return min(1.0, float(t) / float(total))
        ramp = max(1, min(int(ramp_steps), total))
        if t <= ramp:
            frac = float(t) / float(ramp)
            return float(boost_mult) * (0.1 + 0.9 * frac)
        if t >= total:
            return 1.0
        decay_steps = max(1, total - ramp)
        progress = min(1.0, float(t - ramp) / float(decay_steps))
        return 1.0 + 0.5 * (float(boost_mult) - 1.0) * (1.0 + math.cos(math.pi * progress))

    @staticmethod
    def _schedule_mult_progress(
        progress: float,
        ramp_frac: float,
        boost_mult: float,
    ) -> float:
        """Continuous [0, 1] action-progress multiplier mirroring `_schedule_mult`."""
        p = max(0.0, min(1.0, float(progress)))
        if boost_mult <= 1.0 + 1e-6:
            return p
        rf = max(0.0, min(1.0, float(ramp_frac)))
        if rf > 0.0 and p <= rf:
            frac = p / rf
            return float(boost_mult) * (0.1 + 0.9 * frac)
        if p >= 1.0:
            return 1.0
        decay_span = max(1e-12, 1.0 - rf)
        decay_prog = min(1.0, max(0.0, (p - rf) / decay_span))
        return 1.0 + 0.5 * (float(boost_mult) - 1.0) * (1.0 + math.cos(math.pi * decay_prog))

    def _entry_mult(
        self,
        entry: dict[str, Any],
        *,
        next_step: int,
        base_lr: float,
        preview_next: bool,
    ) -> float:
        w_steps = int(entry["warmup_steps"])
        r_steps = int(entry["ramp_steps"])
        b_mult = float(entry["boost_mult"])
        a_budget = float(entry.get("action_budget", 0.0))
        if a_budget <= 0.0:
            return self._schedule_mult(next_step, w_steps, r_steps, b_mult)
        a_done = float(entry.get("action_done", 0.0))
        instant_boost = b_mult > 1.0 + 1e-6 and r_steps <= 1
        rf = 0.0 if instant_boost else min(1.0, float(r_steps) / float(max(1, w_steps)))
        if preview_next:
            eff_action = a_done if instant_boost else (a_done + max(0.0, float(base_lr)))
        else:
            eff_action = a_done
        progress = min(1.0, max(0.0, eff_action / a_budget))
        return self._schedule_mult_progress(progress, rf, b_mult)

    def attach_param_group(
        self,
        optimizer: torch.optim.Optimizer,
        grp_idx: int,
        *,
        base_lr: float,
        warmup_steps: int | None = None,
        boost_mult: float = 1.0,
        ramp_steps: int | None = None,
        action_budget: float = 0.0,
    ) -> int:
        """Attach an existing optimizer param group to local warmup / catch-up LR scheduling."""
        if grp_idx < 0 or grp_idx >= len(optimizer.param_groups):
            return -1
        w_steps = max(1, int(warmup_steps or self.default_warmup_steps))
        b_mult = max(1.0, float(boost_mult))
        r_steps = (
            max(1, int(ramp_steps)) if ramp_steps is not None else max(1, min(50, w_steps // 6))
        )
        a_budget = max(0.0, float(action_budget))
        entry: dict[str, Any] = {
            "opt": optimizer,
            "grp_idx": int(grp_idx),
            "step": 0,
            "warmup_steps": w_steps,
            "ramp_steps": r_steps,
            "boost_mult": b_mult,
            "action_done": 0.0,
            "action_budget": a_budget,
        }
        pg = optimizer.param_groups[grp_idx]
        pg["_v7_warmup"] = True
        pg["lr"] = float(base_lr) * self._entry_mult(
            entry, next_step=1, base_lr=base_lr, preview_next=True
        )
        self._group_schedules.append(entry)
        return int(grp_idx)

    def register_new_param_group(
        self,
        optimizer: torch.optim.Optimizer,
        params: Sequence[torch.nn.Parameter],
        *,
        base_lr: float,
        weight_decay: float,
        warmup_steps: int | None = None,
        boost_mult: float = 1.0,
        ramp_steps: int | None = None,
        action_budget: float = 0.0,
    ) -> int:
        plist = [p for p in params if p.requires_grad]
        if not plist:
            return -1
        existing = {id(p) for pg in optimizer.param_groups for p in pg.get("params", [])}
        fresh = [p for p in plist if id(p) not in existing]
        if not fresh:
            return -1
        optimizer.add_param_group(
            {
                "params": fresh,
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
                "_v7_warmup": True,
            }
        )
        grp_idx = len(optimizer.param_groups) - 1
        return self.attach_param_group(
            optimizer,
            grp_idx,
            base_lr=base_lr,
            warmup_steps=warmup_steps,
            boost_mult=boost_mult,
            ramp_steps=ramp_steps,
            action_budget=action_budget,
        )

    def register_slice_mask(
        self,
        param: torch.nn.Parameter,
        new_slice_mask: torch.Tensor,
        *,
        warmup_steps: int | None = None,
        boost_mult: float = 1.0,
        ramp_steps: int | None = None,
        action_budget: float = 0.0,
    ) -> None:
        """Warm up / catch up newly appended tensor coordinates via post-step delta scaling."""
        if not param.requires_grad or float(new_slice_mask.abs().max().item()) == 0.0:
            return
        w_steps = max(1, int(warmup_steps or self.default_warmup_steps))
        b_mult = max(1.0, float(boost_mult))
        r_steps = (
            max(1, int(ramp_steps)) if ramp_steps is not None else max(1, min(50, w_steps // 6))
        )
        mask = new_slice_mask.detach().to(device=param.device, dtype=param.dtype)
        self._slice_schedules.append(
            {
                "param": param,
                "prev": param.data.detach().clone(),
                "mask": mask,
                "inv_mask": 1.0 - mask,
                "step": 0,
                "warmup_steps": w_steps,
                "ramp_steps": r_steps,
                "boost_mult": b_mult,
                "action_done": 0.0,
                "action_budget": max(0.0, float(action_budget)),
            }
        )

    def prune_invalid(
        self,
        valid_params: set[int],
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Drop schedules targeting replaced/resized tensors while keeping active ones intact."""
        alive_slices: list[dict[str, Any]] = []
        for entry in self._slice_schedules:
            p = cast(torch.nn.Parameter, entry["param"])
            mask = cast(torch.Tensor, entry["mask"])
            if id(p) in valid_params and p.shape == mask.shape:
                alive_slices.append(entry)
        self._slice_schedules = alive_slices
        if optimizer is not None:
            self._group_schedules = [g for g in self._group_schedules if g["opt"] is optimizer]

    @torch.no_grad()
    def apply_group_lrs(self, base_lr: float) -> None:
        """Set scheduled LRs on managed newborn param groups right before `optimizer.step()`."""
        for entry in self._group_schedules:
            opt = cast(torch.optim.Optimizer, entry["opt"])
            g_idx = int(entry["grp_idx"])
            if g_idx < len(opt.param_groups):
                nxt_step = int(entry["step"]) + 1
                mult = self._entry_mult(
                    entry, next_step=nxt_step, base_lr=base_lr, preview_next=True
                )
                opt.param_groups[g_idx]["lr"] = float(base_lr) * mult

    @torch.no_grad()
    def snapshot_pre_step(self) -> None:
        """Refresh pre-step coordinate snapshots before `optimizer.step()`."""
        for entry in self._slice_schedules:
            p = cast(torch.nn.Parameter, entry["param"])
            prev = cast(torch.Tensor, entry["prev"])
            if p.shape == prev.shape:
                prev.copy_(p.data)

    @torch.no_grad()
    def step(self, base_lr: float) -> int:
        """Advance local warmup/catch-up counters after `optimizer.step()`; returns active count."""
        action_inc = max(0.0, float(base_lr))
        alive_groups: list[dict[str, Any]] = []
        for entry in self._group_schedules:
            opt = cast(torch.optim.Optimizer, entry["opt"])
            g_idx = int(entry["grp_idx"])
            nxt_done = int(entry["step"]) + 1
            w_steps = int(entry["warmup_steps"])
            a_budget = float(entry.get("action_budget", 0.0))
            a_done = float(entry.get("action_done", 0.0)) + action_inc
            entry["step"] = nxt_done
            entry["action_done"] = a_done
            keep_alive = (a_done + 1e-12 < a_budget) if a_budget > 0.0 else (nxt_done < w_steps)
            if g_idx < len(opt.param_groups):
                if keep_alive:
                    next_mult = self._entry_mult(
                        entry, next_step=nxt_done + 1, base_lr=base_lr, preview_next=True
                    )
                    opt.param_groups[g_idx]["lr"] = float(base_lr) * next_mult
                    alive_groups.append(entry)
                else:
                    opt.param_groups[g_idx]["lr"] = float(base_lr)
                    opt.param_groups[g_idx]["_v7_warmup"] = False
        self._group_schedules = alive_groups

        alive_slices: list[dict[str, Any]] = []
        for entry in self._slice_schedules:
            p = cast(torch.nn.Parameter, entry["param"])
            prev = cast(torch.Tensor, entry["prev"])
            mask = cast(torch.Tensor, entry["mask"])
            inv_mask = cast(torch.Tensor, entry["inv_mask"])
            step_idx = int(entry["step"])
            w_steps = int(entry["warmup_steps"])
            r_steps = int(entry["ramp_steps"])
            b_mult = float(entry["boost_mult"])
            a_budget = float(entry.get("action_budget", 0.0))
            prev_action = float(entry.get("action_done", 0.0))
            new_action = prev_action + action_inc
            if p.shape != prev.shape or p.shape != mask.shape:
                continue
            if a_budget > 0.0:
                instant_boost = b_mult > 1.0 + 1e-6 and r_steps <= 1
                entry["action_done"] = prev_action if instant_boost else new_action
                mult = self._entry_mult(
                    entry, next_step=step_idx + 1, base_lr=base_lr, preview_next=False
                )
                entry["action_done"] = new_action
                keep_alive = new_action + 1e-12 < a_budget
            else:
                mult = self._schedule_mult(step_idx + 1, w_steps, r_steps, b_mult)
                keep_alive = (step_idx + 1) < w_steps
            delta = p.data - prev
            p.data.copy_(prev + delta * (inv_mask + mult * mask))
            prev.copy_(p.data)
            entry["step"] = step_idx + 1
            if keep_alive:
                alive_slices.append(entry)
        self._slice_schedules = alive_slices
        return len(self._group_schedules) + len(self._slice_schedules)

    def active_count(self) -> int:
        return len(self._group_schedules) + len(self._slice_schedules)

    def clear(self) -> None:
        self._slice_schedules.clear()
        self._group_schedules.clear()


@dataclass(frozen=True)
class V7GrowthConfig:
    window_size: int = 8
    cooldown_evals: int = 6
    min_val_slope: float = 3e-4
    min_train_slope: float = 2e-4
    plateau_lcb_margin: float = 2e-3
    descend_t_thresh: float = 2.0
    max_val_residual_std: float = 0.08
    min_lr_frac: float = 0.08
    pressure_threshold: float = 0.45
    min_unit_util: float = 0.85
    min_grad_coherence: float = 0.15
    max_consecutive_ineffective_growths: int = 2
    unlock_val_shift: float = 0.05
    # V6 post-growth effectiveness floor (restored in v8 with the cross-axis unlock).
    min_post_growth_gain: float = 5e-4
    ema_beta: float = 0.85
    static_coh_ema_beta: float = 0.65
    demand_gain: float = 0.25
    unit_align: int = 8
    min_units_per_group: int = 8
    max_units_per_group_delta: int = 16
    max_units_cap: int = 512
    max_units_per_d_model: float = 1.0
    max_consecutive_unit_growths: int = 2
    cohort_verify_steps: int = 2000
    cohort_fisher_ratio: float = 0.15
    cohort_min_retention: float = 0.5
    # --- V8 twin birth & settlement (design v1.5/v1.6; the only micro birth) ---
    # alpha = twin_alpha_frac * ||p_*|| (first-run cap 0.5, v1.3 R8).
    twin_alpha_frac: float = 0.5
    # Anti-crowding metric weight beta on C_g = I + beta * (1/U) P_hat^T P_hat for d_p
    twin_dp_crowding_beta: float = 2.0
    # Guard 2 + the undifferentiated readout: a pair with cos(R_+, R_-) at or
    # above this is still one function in two slots - never chain-split it,
    # merge it on parity.
    twin_lineage_cos_guard: float = 0.99
    # Guard 1: at most this many pairs per birth event (wide-in, v1.6 section 5).
    twin_max_pairs_per_event: int = 2
    # Guard 3: undifferentiated registered pairs above this fraction of live
    # pairs defer the whole units axis (soft backoff; settling pairs frees it).
    twin_undiff_defer_frac: float = 0.25
    # t*: the merge_dval settlement window (>= the boost window; v1.3 R13 / R19).
    twin_merge_window: int = 2000
    # M_lr: both twins train at this multiple of the base LR from step 1
    # (ramp_steps=1), cosine to 1x over twin_boost_steps (v1.4 section 4.2).
    twin_boost_mult: float = 3.0
    twin_boost_steps: int = 2000
    # eps_noise = max(eps_fp, 2 * batch-paired SE): the float floor keeps a
    # zero-differentiation pair from tripping a verdict on rounding noise
    # (v1.5 R29).
    eps_fp: float = 1e-5
    rec_rank_step: int = 16
    max_rec_rank: int = 96
    max_rec_rank_ratio: float = 0.5
    max_serial_stages: int = 8
    max_expr_layers: int = 6
    bus_dim_step: int = 32
    max_d_model: int = 768
    cog_dim_step: int = 32
    max_cog_dim: int = 384
    window_step: int = 32
    max_wb_cap: int = 512
    max_evidence_heads: int = 6
    max_params: int = 48_000_000
    n_test_axes: int = 5
    nw_max_lag: int = 2
    # --- V8 R2 unified protocol (opt-in; preserves V7/R1 defaults when False) ---
    opt_action_mode: bool = False
    eval_action_budget: float = 0.0
    cooldown_action_budget: float = 0.0
    twin_boost_action_budget: float = 0.0
    twin_merge_action_budget: float = 0.0
    min_val_slope_per_action: float = 0.030
    min_train_slope_per_action: float = 0.025
    plateau_lcb_margin_per_action: float = 0.10
    r2_twin_lifecycle: bool = False
    twin_max_defers: int = 2
    capacity_ceiling_gate: bool = False
    max_dead_unit_frac_for_growth: float = 0.05
    dead_rms_ratio: float = 0.10
    dead_share_ratio: float = 0.15


@dataclass
class V7GroupStats:
    ema_grad_mean: float = 0.0
    ema_grad_max: float = 0.0
    ema_saturation: float = 0.0
    ema_unit_util: float = 0.0
    observations: int = 0
    ema_unit_fisher: torch.Tensor | None = None
    ema_rank_fisher: torch.Tensor | None = None
    ema_dir_even: torch.Tensor | None = None
    ema_dir_odd: torch.Tensor | None = None
    dir_obs: int = 0
    dir_source: str = ""
    static_coh: float | None = None
    static_obs: int = 0
    static_credit_mat: torch.Tensor | None = None
    last_grown_count: int = 0
    effective_demand_scale: float = 1.0
    consecutive_ineffective_units: int = 0
    units_locked: bool = False
    units_lock_reason: str = ""
    consecutive_ineffective_rank: int = 0
    rank_locked: bool = False
    rank_lock_reason: str = ""
    cohorts: list[dict[str, Any]] = field(default_factory=list)
    last_prune_removed_units: int = 0
    last_prune_action: float = -1.0
    _device_ema_vec: torch.Tensor | None = None

    def reset_for_unit_growth(self, k_new: int) -> None:
        self.ema_dir_even = None
        self.ema_dir_odd = None
        self.dir_obs = 0
        self.static_coh = None
        self.static_obs = 0
        self.static_credit_mat = None
        self.ema_saturation = 0.0
        self.observations = 0
        self.last_grown_count = int(k_new)
        self._device_ema_vec = None

    def reset_for_rank_growth(self, k_rank: int) -> None:
        del k_rank
        self.ema_rank_fisher = None
        self.ema_dir_even = None
        self.ema_dir_odd = None
        self.dir_obs = 0
        self.static_coh = None
        self.static_obs = 0


@dataclass
class V7GrowthDecision:
    should_grow: bool
    reason: str
    axis: str = "none"
    deltas: dict[int, int] = field(default_factory=dict)
    scalar_delta: int = 0
    group_pressures: dict[int, float] = field(default_factory=dict)
    group_utils: dict[int, float] = field(default_factory=dict)
    group_coherences: dict[int, float] = field(default_factory=dict)
    bus_coherence: float = 0.0
    locked_axes: dict[str, str] = field(default_factory=dict)
    val_slope: float = 0.0
    val_t_ols: float = 0.0
    val_t_nw: float = 0.0
    val_n_eff: float = 0.0
    crit_t_bonf: float = 2.0
    val_lcb: float = 0.0
    val_residual_std: float = 0.0
    train_slope: float = 0.0
    train_t_nw: float = 0.0


def _cosine_even_odd(even: torch.Tensor | None, odd: torch.Tensor | None, obs: int) -> float:
    if even is None or odd is None or obs < 2 or even.shape != odd.shape:
        return 0.0
    e_n = float(even.norm().item())
    o_n = float(odd.norm().item())
    denom = e_n * o_n
    if denom <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, float((even * odd).sum().item()) / denom))


def _rebase_cohort(coh: dict[str, Any], keep: Sequence[int] | None) -> dict[str, Any] | None:
    """Map a cohort's `[lo, hi)` onto post-compaction indices; `None` if a member was pruned."""
    if not keep:
        return None
    pos = {int(old): new for new, old in enumerate(keep)}
    lo, hi = int(coh["lo"]), int(coh["hi"])
    if any(i not in pos for i in range(lo, hi)):
        return None
    new_lo = pos[lo]  # compaction preserves order, so the cohort stays contiguous
    return {**coh, "lo": new_lo, "hi": new_lo + (hi - lo)}


HALF_CLASS = (
    "R",
    "C_proj",
    "M_z",
    "W_in",
    "c_bias",
    "b_raw",
    "eta_raw",
    "gamma_z_raw",
    "gamma_a_raw",
)
FULL_CLASS = ("P", "W_out")


def _unit_slot(p: torch.Tensor, g: int, u: int) -> tuple[Any, ...]:
    """Index tuple of unit `u`'s slot on a packed unit parameter: 3D `[G, X, u]`
    per-unit columns carry `(g, :, u)`; 2D `[G, u]` per-unit vectors carry `(g, u)`."""
    if p.ndim >= 3:
        return (g, slice(None), u)
    return (g, u)


def _pair_slots(core: Any, g: int, rec: Mapping[str, Any]) -> tuple[int, int] | None:
    """Resolve an id-keyed twin record to its CURRENT slots; None if a member is gone."""
    ids = core.unit_ids[g]
    try:
        return ids.index(str(rec["src_id"])), ids.index(str(rec["dst_id"]))
    except ValueError:
        return None


def _pair_cos_r(core: Any, g: int, s: int, d: int) -> float:
    """cos(R_+, R_-): the pair differentiation readout (1.0 = one function in two slots)."""
    ra = core.R.data[g, :, s].float()
    rb = core.R.data[g, :, d].float()
    denom = float(ra.norm() * rb.norm())
    if denom <= 1e-18:
        return 1.0
    return max(-1.0, min(1.0, float((ra * rb).sum().item()) / denom))


def _quantize_units(raw: float, *, align: int, lo: int, hi: int) -> int:
    step = max(1, int(align))
    val = int(round(raw / float(step))) * step
    val = max(int(lo), min(int(hi), val))
    return (val // step) * step if val >= step else int(lo)


class V7GrowthController:
    """Statistically calibrated multi-axis growth & Group-Fisher pruning controller."""

    def __init__(self, n_groups: int, cfg: V7GrowthConfig | None = None) -> None:
        self.cfg = cfg or V7GrowthConfig()
        self.n_groups = int(n_groups)
        self.group_stats: list[V7GroupStats] = [V7GroupStats() for _ in range(self.n_groups)]
        self.val_window: list[float] = []
        self.train_window: list[float] = []
        self._interval_train_sum: float = 0.0
        self._interval_train_count: int = 0
        self.cooldown_rem: int = 0
        self.total_growth_events: int = 0
        self.bus_dir_even: torch.Tensor | None = None
        self.bus_dir_odd: torch.Tensor | None = None
        self.bus_dir_obs: int = 0
        self.bus_static_coh: float | None = None
        self.bus_static_obs: int = 0
        self.last_grown_axis: str = "none"
        self.last_grown_groups: list[int] = []
        self.last_growth_val_loss: float | None = None
        self.last_val_loss: float | None = None
        self.axis_ineffective: dict[str, int] = {}
        self.axis_locked: dict[str, str] = {}
        self.axis_lock_val: dict[str, float] = {}
        self.axis_stride_scales: dict[str, float] = {}
        self.consecutive_unit_growths: int = 0
        self.axis_growth_counts: dict[str, int] = {}
        # Set when a verification says freshly grown micro capacity did not earn
        # its keep; the next growth window then yields to the macro rotation.
        self.micro_verification_failed: bool = False
        self.last_cohort_verdicts: list[dict[str, Any]] = []
        # V8: the v6 post-growth effectiveness settlement (restored) and the twin
        # merge_dval verdict log (persisted with state_dict).
        self.pending_growth_eval: bool = False
        self.twin_verdicts: list[dict[str, Any]] = []
        # V8 R2 cumulative Optimization Action clock (Lambda = sum eta_eff).
        self.cum_opt_action: float = 0.0
        self.action_window: list[float] = []
        self.cooldown_until_action: float = 0.0
        self._pending_train_ce_sum_t: torch.Tensor | None = None
        self._pending_train_ce_count_t: torch.Tensor | None = None

    def sync_device_stats(self) -> None:
        """Flush deferred device-resident scalars into Python EMA and interval accumulators."""
        if self._pending_train_ce_sum_t is not None and self._pending_train_ce_count_t is not None:
            self._interval_train_sum += float(self._pending_train_ce_sum_t.item())
            self._interval_train_count += int(self._pending_train_ce_count_t.item())
            self._pending_train_ce_sum_t = None
            self._pending_train_ce_count_t = None
        pending_idx: list[int] = []
        pending_vecs: list[torch.Tensor] = []
        for g_idx, st in enumerate(self.group_stats):
            if st._device_ema_vec is not None:
                pending_idx.append(g_idx)
                pending_vecs.append(st._device_ema_vec)
        if pending_vecs:
            ref_dev = pending_vecs[0].device
            stacked = torch.stack(
                [v if v.device == ref_dev else v.to(ref_dev) for v in pending_vecs], dim=0
            ).tolist()
            for g_idx, vals in zip(pending_idx, stacked, strict=True):
                st = self.group_stats[g_idx]
                st.ema_grad_mean = float(vals[0])
                st.ema_grad_max = float(vals[1])
                st.ema_saturation = float(vals[2])
                st.ema_unit_util = float(vals[3])
                st._device_ema_vec = None

    def advance_opt_action(self, lr: float) -> float:
        """Accumulate Optimization Action Lambda = sum eta_eff(k) across optimizer steps."""
        self.cum_opt_action += max(0.0, float(lr))
        return float(self.cum_opt_action)

    @staticmethod
    def select_dead_indices(
        scores: torch.Tensor,
        *,
        rms_ratio: float = 0.10,
        share_ratio: float = 0.15,
    ) -> list[int]:
        """Select truly dead units by 1st-order Fisher amplitude & group energy share.

        Uses `sqrt(F) < rms_ratio * median(sqrt(F))` AND
        `sqrt(F) / sum(sqrt(F)) < share_ratio / u_g` so small live healthy units
        are preserved while genuinely silent/dead units are removed cleanly.
        """
        s = scores.detach().float().clamp_min(0.0).reshape(-1)
        u_g = int(s.numel())
        if u_g <= 0:
            return []
        amp = s.sqrt()
        total_amp = float(amp.sum().item())
        max_amp = float(amp.max().item())
        if total_amp <= 1e-30 or max_amp <= 1e-30:
            return []
        med_amp = float(torch.median(amp).item())
        thresh_amp = max(float(rms_ratio) * med_amp, 1e-12 * max_amp)
        thresh_share = (float(share_ratio) / float(u_g)) * total_amp
        dead_mask = (amp < thresh_amp) & (amp < thresh_share)
        return [int(i) for i in torch.nonzero(dead_mask, as_tuple=False).reshape(-1).tolist()]

    @torch.no_grad()
    def group_dead_fraction(self, model: Any, g_idx: int) -> float:
        """Fraction of dead units in group `g_idx` under R2 1st-order dead criteria."""
        core = model.event_core
        u_g = int(core.u_counts[g_idx])
        if u_g <= 0:
            return 0.0
        scores, _ = self.get_unit_fisher_scores(model, g_idx)
        dead = self.select_dead_indices(
            scores,
            rms_ratio=float(self.cfg.dead_rms_ratio),
            share_ratio=float(self.cfg.dead_share_ratio),
        )
        return float(len(dead)) / float(max(1, u_g))

    @torch.no_grad()
    def observe_step(
        self, model: Any, train_ce: float | torch.Tensor, *, defer_sync: bool = False
    ) -> None:
        """Record step CE, unbiased Group-Fisher saliency `E[(sum w*g)^2]`, and gradient EMAs."""
        if isinstance(train_ce, torch.Tensor):
            if defer_sync:
                ce_f = train_ce.detach().float().reshape(())
                is_fin = torch.isfinite(ce_f)
                ce_val_t = torch.where(is_fin, ce_f, torch.zeros_like(ce_f))
                inc_t = is_fin.to(torch.int64)
                if (
                    self._pending_train_ce_sum_t is None
                    or self._pending_train_ce_sum_t.device != ce_val_t.device
                ):
                    if (
                        self._pending_train_ce_sum_t is not None
                        and self._pending_train_ce_count_t is not None
                    ):
                        self._interval_train_sum += float(self._pending_train_ce_sum_t.item())
                        self._interval_train_count += int(self._pending_train_ce_count_t.item())
                    self._pending_train_ce_sum_t = ce_val_t.clone()
                    self._pending_train_ce_count_t = inc_t.clone()
                else:
                    assert self._pending_train_ce_count_t is not None
                    self._pending_train_ce_sum_t.add_(ce_val_t)
                    self._pending_train_ce_count_t.add_(inc_t)
            else:
                if self._pending_train_ce_sum_t is not None:
                    self.sync_device_stats()
                ce_val = float(train_ce.detach().item())
                if math.isfinite(ce_val):
                    self._interval_train_sum += ce_val
                    self._interval_train_count += 1
        else:
            ce_val = float(train_ce)
            if math.isfinite(ce_val):
                self._interval_train_sum += ce_val
                self._interval_train_count += 1

        def _f32(t: torch.Tensor) -> torch.Tensor:
            td = t.detach()
            return td if td.dtype == torch.float32 else td.float()

        core = model.event_core
        beta = self.cfg.ema_beta
        for g_idx in range(min(self.n_groups, core.n_groups)):
            u_g = int(core.u_counts[g_idx])
            r_g = int(core.r_counts[g_idx])
            r_grad = core.R.grad[g_idx, :, :u_g] if core.R.grad is not None else None
            p_grad = core.P.grad[g_idx, :u_g, :] if core.P.grad is not None else None
            if r_grad is None and p_grad is None:
                continue

            dev = core.R.device
            unit_grad = torch.zeros(u_g, device=dev, dtype=torch.float32)
            if r_grad is not None:
                unit_grad = unit_grad + _f32(r_grad).norm(dim=0)
            if p_grad is not None:
                unit_grad = unit_grad + _f32(p_grad).norm(dim=1)

            # Full In+Out Molchanov Group Fisher = (sum_{i in in(u) U out(u)} w_i * g_i)^2.
            # Including R and W_in removes first-order blindness for newborn units while Z is small.
            dot_u = torch.zeros(u_g, device=dev, dtype=torch.float32)
            if core.P.grad is not None:
                dot_u = dot_u + (
                    _f32(core.P.data[g_idx, :u_g, :]) * _f32(core.P.grad[g_idx, :u_g, :])
                ).sum(dim=1)
            if core.W_out.grad is not None:
                dot_u = dot_u + (
                    _f32(core.W_out.data[g_idx, :u_g, :r_g])
                    * _f32(core.W_out.grad[g_idx, :u_g, :r_g])
                ).sum(dim=1)
            if core.R.grad is not None:
                dot_u = dot_u + (
                    _f32(core.R.data[g_idx, :, :u_g]) * _f32(core.R.grad[g_idx, :, :u_g])
                ).sum(dim=0)
            if core.W_in.grad is not None:
                dot_u = dot_u + (
                    _f32(core.W_in.data[g_idx, :r_g, :u_g])
                    * _f32(core.W_in.grad[g_idx, :r_g, :u_g])
                ).sum(dim=0)
            fisher_u = dot_u * dot_u

            dot_r = torch.zeros(r_g, device=dev, dtype=torch.float32)
            if core.W_in.grad is not None:
                dot_r = dot_r + (
                    _f32(core.W_in.data[g_idx, :r_g, :u_g])
                    * _f32(core.W_in.grad[g_idx, :r_g, :u_g])
                ).sum(dim=1)
            if core.W_out.grad is not None:
                dot_r = dot_r + (
                    _f32(core.W_out.data[g_idx, :u_g, :r_g])
                    * _f32(core.W_out.grad[g_idx, :u_g, :r_g])
                ).sum(dim=0)
            fisher_r = dot_r * dot_r

            st = self.group_stats[g_idx]
            g_mean_t = unit_grad.mean()
            g_max_t = unit_grad.max()
            thresh_t = torch.clamp(0.05 * g_mean_t, min=1e-9)
            sat_t = (unit_grad > thresh_t).float().mean()
            u_norm = (_f32(core.R.data[g_idx, :, :u_g]).norm(dim=0) + 1e-12) * (
                _f32(core.P.data[g_idx, :u_g, :]).norm(dim=1) + 1e-12
            )
            u_med_t = u_norm.median()
            util_t = (u_norm > torch.clamp(0.05 * u_med_t, min=1e-8)).float().mean()
            vec_t = torch.stack((g_mean_t, g_max_t, sat_t, util_t))

            if defer_sync:
                if st.observations == 0:
                    st._device_ema_vec = vec_t
                else:
                    if st._device_ema_vec is None or st._device_ema_vec.device != dev:
                        st._device_ema_vec = torch.tensor(
                            [
                                st.ema_grad_mean,
                                st.ema_grad_max,
                                st.ema_saturation,
                                st.ema_unit_util,
                            ],
                            device=dev,
                            dtype=torch.float32,
                        )
                    st._device_ema_vec.mul_(beta).add_(vec_t, alpha=1.0 - beta)
            else:
                if st._device_ema_vec is not None:
                    self.sync_device_stats()
                g_mean, g_max, sat, util = (float(v) for v in vec_t.tolist())
                if st.observations == 0:
                    st.ema_grad_mean = g_mean
                    st.ema_grad_max = g_max
                    st.ema_saturation = sat
                    st.ema_unit_util = util
                else:
                    st.ema_grad_mean = beta * st.ema_grad_mean + (1.0 - beta) * g_mean
                    st.ema_grad_max = beta * st.ema_grad_max + (1.0 - beta) * g_max
                    st.ema_saturation = beta * st.ema_saturation + (1.0 - beta) * sat
                    st.ema_unit_util = beta * st.ema_unit_util + (1.0 - beta) * util

            if (
                st.observations == 0
                or st.ema_unit_fisher is None
                or st.ema_unit_fisher.shape[0] != u_g
            ):
                st.ema_unit_fisher = fisher_u.clone()
            else:
                st.ema_unit_fisher.mul_(beta).add_(fisher_u, alpha=1.0 - beta)
            if (
                st.observations == 0
                or st.ema_rank_fisher is None
                or st.ema_rank_fisher.shape[0] != r_g
            ):
                st.ema_rank_fisher = fisher_r.clone()
            else:
                st.ema_rank_fisher.mul_(beta).add_(fisher_r, alpha=1.0 - beta)
            st.observations += 1

            dir_t: torch.Tensor | None = None
            if core.W_w.grad is not None:
                dir_t = _f32(core.W_w.grad[g_idx, : model.cfg.d_model, : model.cfg.d_model])
            elif p_grad is not None:
                dir_t = _f32(p_grad.T)
            if dir_t is not None:
                if st.ema_dir_even is None or st.ema_dir_even.shape != dir_t.shape:
                    st.ema_dir_even = dir_t.clone()
                    st.ema_dir_odd = None
                    st.dir_obs = 1
                else:
                    if st.dir_obs % 2 == 0:
                        st.ema_dir_even.mul_(beta).add_(dir_t, alpha=1.0 - beta)
                    elif st.ema_dir_odd is None:
                        st.ema_dir_odd = dir_t.clone()
                    else:
                        st.ema_dir_odd.mul_(beta).add_(dir_t, alpha=1.0 - beta)
                    st.dir_obs += 1

        if model.expr_plane.expr_lm_head.weight.grad is not None:
            bg = _f32(model.expr_plane.expr_lm_head.weight.grad)
            if self.bus_dir_even is None or self.bus_dir_even.shape != bg.shape:
                self.bus_dir_even = bg.clone()
                self.bus_dir_odd = None
                self.bus_dir_obs = 1
            else:
                if self.bus_dir_obs % 2 == 0:
                    self.bus_dir_even.mul_(beta).add_(bg, alpha=1.0 - beta)
                elif self.bus_dir_odd is None:
                    self.bus_dir_odd = bg.clone()
                else:
                    self.bus_dir_odd.mul_(beta).add_(bg, alpha=1.0 - beta)
                self.bus_dir_obs += 1

    @torch.no_grad()
    def get_unit_fisher_scores(self, model: Any, g_idx: int) -> tuple[torch.Tensor, str]:
        core = model.event_core
        u_g = int(core.u_counts[g_idx])
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            if (
                st.ema_unit_fisher is not None
                and st.ema_unit_fisher.shape[0] == u_g
                and float(st.ema_unit_fisher.max().item()) > 1e-18
            ):
                return st.ema_unit_fisher.detach().clone(), "group_fisher_ema"
        w_in = core.R.data[g_idx, :, :u_g].float().norm(dim=0) + core.W_in.data[
            g_idx, : core.r_counts[g_idx], :u_g
        ].float().norm(dim=0)
        w_out = core.P.data[g_idx, :u_g, :].float().norm(dim=1) + core.W_out.data[
            g_idx, :u_g, : core.r_counts[g_idx]
        ].float().norm(dim=1)
        return (w_in * w_out).pow(2), "weight_norm_sq_fallback"

    @torch.no_grad()
    def get_rank_fisher_scores(self, model: Any, g_idx: int) -> tuple[torch.Tensor, str]:
        core = model.event_core
        u_g = int(core.u_counts[g_idx])
        r_g = int(core.r_counts[g_idx])
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            if (
                st.ema_rank_fisher is not None
                and st.ema_rank_fisher.shape[0] == r_g
                and float(st.ema_rank_fisher.max().item()) > 1e-18
            ):
                return st.ema_rank_fisher.detach().clone(), "group_fisher_ema"
        w_in = core.W_in.data[g_idx, :r_g, :u_g].float().norm(dim=1)
        w_out = core.W_out.data[g_idx, :u_g, :r_g].float().norm(dim=0)
        return (w_in * w_out).pow(2), "weight_norm_sq_fallback"

    @torch.no_grad()
    def observe_static_probe(
        self,
        group_half_a: dict[int, torch.Tensor],
        group_half_b: dict[int, torch.Tensor],
        bus_half_a: torch.Tensor | None = None,
        bus_half_b: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        beta_s = float(self.cfg.static_coh_ema_beta)
        cohs: dict[int, float] = {}
        for g_idx in sorted(set(group_half_a) & set(group_half_b)):
            if 0 <= g_idx < len(self.group_stats):
                ga, gb = group_half_a[g_idx], group_half_b[g_idx]
                raw = _cosine_even_odd(ga, gb, 2)
                st = self.group_stats[g_idx]
                st.static_coh = (
                    raw
                    if st.static_obs == 0 or st.static_coh is None
                    else (beta_s * st.static_coh + (1.0 - beta_s) * raw)
                )
                st.static_obs += 1
                st.static_credit_mat = (0.5 * (ga.detach().float() + gb.detach().float())).clone()
                cohs[g_idx] = float(st.static_coh)
        if (
            bus_half_a is not None
            and bus_half_b is not None
            and bus_half_a.shape == bus_half_b.shape
        ):
            rb = _cosine_even_odd(bus_half_a, bus_half_b, 2)
            self.bus_static_coh = (
                rb
                if self.bus_static_obs == 0 or self.bus_static_coh is None
                else (beta_s * self.bus_static_coh + (1.0 - beta_s) * rb)
            )
            self.bus_static_obs += 1
        return {"group_coherences": cohs, "bus_coherence": float(self.bus_static_coh or 0.0)}

    def record_calibration_feedback(self, axis: str, retained_ratio: float) -> float:
        prev = self.axis_stride_scales.get(axis, 1.0)
        r = max(0.0, min(1.0, float(retained_ratio)))
        if r >= 0.85:
            scale = min(1.0, prev * 1.15)
            self.axis_ineffective.pop(axis, None)
        elif r > 0.0:
            scale = max(0.25, prev * max(0.5, r))
        else:
            scale = max(0.25, prev * 0.5)
            cnt = self.axis_ineffective.get(axis, 0) + 1
            self.axis_ineffective[axis] = cnt
            if self.last_grown_axis == axis:
                self.pending_growth_eval = False
            if (
                self.cfg.max_consecutive_ineffective_growths > 0
                and cnt >= self.cfg.max_consecutive_ineffective_growths
            ):
                self.axis_locked[axis] = f"zero_retention_excised({cnt})"
                if self.last_val_loss is not None:
                    self.axis_lock_val[axis] = float(self.last_val_loss)
        self.axis_stride_scales[axis] = float(scale)
        return float(scale)

    def _compute_metrics(
        self,
    ) -> tuple[dict[int, float], dict[int, float], dict[int, float], float]:
        self.sync_device_stats()
        pressures: dict[int, float] = {}
        utils: dict[int, float] = {}
        cohs: dict[int, float] = {}
        means = [st.ema_grad_mean for st in self.group_stats if st.observations > 0]
        g_mean = (sum(means) / float(len(means))) if means else 0.0
        for g_idx, st in enumerate(self.group_stats):
            utils[g_idx] = st.ema_unit_util
            if st.observations < 3 and st.static_obs < 1:
                pressures[g_idx] = 0.0
                cohs[g_idx] = 0.0
                continue
            coh = (
                float(st.static_coh)
                if (st.static_obs > 0 and st.static_coh is not None)
                else _cosine_even_odd(st.ema_dir_even, st.ema_dir_odd, st.dir_obs)
            )
            cohs[g_idx] = coh
            if (
                st.units_locked
                or st.ema_unit_util < self.cfg.min_unit_util
                or coh < self.cfg.min_grad_coherence
            ):
                pressures[g_idx] = 0.0
                continue
            rel = st.ema_grad_mean / max(g_mean, 1e-12) if g_mean > 1e-12 else 1.0
            pressures[g_idx] = float(
                st.ema_saturation * (0.5 + 0.5 * max(0.0, coh)) * min(1.5, max(0.5, rel))
            )
        bus_coh = (
            float(self.bus_static_coh)
            if (self.bus_static_obs > 0 and self.bus_static_coh is not None)
            else _cosine_even_odd(self.bus_dir_even, self.bus_dir_odd, self.bus_dir_obs)
        )
        return pressures, utils, cohs, bus_coh

    def evaluate_and_plan(
        self,
        model: Any,
        *,
        val_loss: float,
        cur_lr: float,
        peak_lr: float,
        fallback_train_ce: float | None = None,
        step: int | None = None,
        cur_action: float | None = None,
        calibrating_axes: Collection[str] = (),
    ) -> V7GrowthDecision:
        self.sync_device_stats()
        cfg = self.cfg
        calibrating_set = frozenset(str(a) for a in calibrating_axes)
        now_action = float(self.cum_opt_action if cur_action is None else cur_action)
        self.last_val_loss = float(val_loss)
        self.last_cohort_verdicts = self._verify_cohorts(model, step)
        self._unlock_axes_on_val_shift(float(val_loss))
        locked_snap = dict(self.axis_locked)
        interval_tr = (
            self._interval_train_sum / float(self._interval_train_count)
            if self._interval_train_count > 0
            else (float(fallback_train_ce) if fallback_train_ce is not None else float(val_loss))
        )
        self._interval_train_sum = 0.0
        self._interval_train_count = 0

        pressures, utils, cohs, bus_coh = self._compute_metrics()
        if cfg.opt_action_mode:
            if self.cooldown_until_action > 0.0 and now_action + 1e-12 < self.cooldown_until_action:
                rem_a = max(0.0, self.cooldown_until_action - now_action)
                return V7GrowthDecision(
                    should_grow=False,
                    reason=f"cooldown_action({rem_a:.4f}_rem)",
                    group_pressures=pressures,
                    group_utils=utils,
                    group_coherences=cohs,
                    bus_coherence=bus_coh,
                    locked_axes=locked_snap,
                )
            self.cooldown_until_action = 0.0
        elif self.cooldown_rem > 0:
            self.cooldown_rem -= 1
            return V7GrowthDecision(
                should_grow=False,
                reason=f"cooldown({self.cooldown_rem}_rem)",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
                locked_axes=locked_snap,
            )

        self.val_window.append(float(val_loss))
        self.train_window.append(float(interval_tr))
        self.action_window.append(now_action)
        if len(self.val_window) > cfg.window_size:
            self.val_window = self.val_window[-cfg.window_size :]
            self.train_window = self.train_window[-cfg.window_size :]
            self.action_window = self.action_window[-cfg.window_size :]

        if len(self.val_window) < cfg.window_size:
            return V7GrowthDecision(
                should_grow=False,
                reason=f"warmup_window({len(self.val_window)}/{cfg.window_size})",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
                locked_axes=locked_snap,
            )

        if cur_lr < cfg.min_lr_frac * max(peak_lr, 1e-12):
            return V7GrowthDecision(
                should_grow=False,
                reason="lr_below_floor",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
                locked_axes=locked_snap,
            )

        use_action_x = (
            cfg.opt_action_mode
            and len(self.action_window) == len(self.val_window)
            and (self.action_window[-1] - self.action_window[0]) > 1e-12
        )
        x_vals: list[float] | None = self.action_window if use_action_x else None
        vw = compute_newey_west_slope_test(self.val_window, x_values=x_vals, max_lag=cfg.nw_max_lag)
        tw = compute_newey_west_slope_test(
            self.train_window, x_values=x_vals, max_lag=cfg.nw_max_lag
        )
        crit_t = bonferroni_critical_t(cfg.descend_t_thresh, cfg.n_test_axes)
        val_lcb = vw["slope"] - crit_t * vw["se_nw"]
        train_lcb = tw["slope"] - crit_t * tw["se_nw"]
        half = cfg.window_size // 2
        prev_h = sum(self.val_window[:half]) / float(half)
        rec_h = sum(self.val_window[half:]) / float(cfg.window_size - half)
        if use_action_x:
            prev_a = sum(self.action_window[:half]) / float(half)
            rec_a = sum(self.action_window[half:]) / float(cfg.window_size - half)
            half_span = max(1e-12, rec_a - prev_a)
            min_val_slope_eff = float(cfg.min_val_slope_per_action)
            min_train_slope_eff = float(cfg.min_train_slope_per_action)
            lcb_margin_eff = float(cfg.plateau_lcb_margin_per_action)
        else:
            half_span = float(half)
            min_val_slope_eff = float(cfg.min_val_slope)
            min_train_slope_eff = float(cfg.min_train_slope)
            lcb_margin_eff = float(cfg.plateau_lcb_margin)

        # V6 post-growth effectiveness settlement (restored in v8): a measured val
        # gain since the last growth event rewards the grown axis and, for
        # serial/expr, unlocks EVERY group's units lock - the cross-axis linkage
        # (the macro axis absorbed the bottleneck that had locked units).
        if (
            self.pending_growth_eval
            and self.last_growth_val_loss is not None
            and self.last_grown_axis not in calibrating_set
            and (float(self.last_growth_val_loss) - rec_h) >= cfg.min_post_growth_gain
        ):
            self.pending_growth_eval = False
            if self.last_grown_axis == "units":
                for gi in self.last_grown_groups:
                    if 0 <= gi < len(self.group_stats):
                        st = self.group_stats[gi]
                        st.consecutive_ineffective_units = 0
                        st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.15)
            elif self.last_grown_axis == "rec_rank":
                for gi in self.last_grown_groups:
                    if 0 <= gi < len(self.group_stats):
                        self.group_stats[gi].consecutive_ineffective_rank = 0
            elif self.last_grown_axis != "none":
                self.axis_ineffective[self.last_grown_axis] = 0
                if self.last_grown_axis in ("serial_stage", "expr_layer"):
                    for gi in range(len(self.group_stats)):
                        self._unlock_group_units(gi)

        base_kw: dict[str, Any] = {
            "group_pressures": pressures,
            "group_utils": utils,
            "group_coherences": cohs,
            "bus_coherence": bus_coh,
            "locked_axes": locked_snap,
            "val_slope": vw["slope"],
            "val_t_ols": vw["t_ols"],
            "val_t_nw": vw["t_nw"],
            "val_n_eff": vw["n_eff"],
            "crit_t_bonf": crit_t,
            "val_lcb": val_lcb,
            "val_residual_std": vw["resid_std"],
            "train_slope": tw["slope"],
            "train_t_nw": tw["t_nw"],
        }

        if vw["resid_std"] > cfg.max_val_residual_std:
            return V7GrowthDecision(should_grow=False, reason="val_noise_too_high", **base_kw)
        if vw["slope"] < -min_val_slope_eff or (prev_h - rec_h) > min_val_slope_eff * half_span:
            return V7GrowthDecision(should_grow=False, reason="val_still_descending", **base_kw)
        if val_lcb < -lcb_margin_eff:
            return V7GrowthDecision(
                should_grow=False, reason="val_plateau_unconfirmed_nw", **base_kw
            )
        if tw["slope"] < -min_train_slope_eff or train_lcb < -lcb_margin_eff:
            return V7GrowthDecision(should_grow=False, reason="train_still_descending", **base_kw)

        rem_params = cfg.max_params - model.count_parameters()
        if rem_params <= 0:
            return V7GrowthDecision(should_grow=False, reason="param_budget_reached", **base_kw)

        core = model.event_core
        u_cap = self._effective_unit_cap(model)
        units_yield = self.micro_verification_failed or (
            cfg.max_consecutive_unit_growths > 0
            and self.consecutive_unit_growths >= cfg.max_consecutive_unit_growths
        )
        # wide-in guard 3: an undifferentiated twin backlog defers the units axis -
        # pairs still at cos ~ 1.0 are one function in two slots; settle them first
        if self._undifferentiated_fraction(model) > cfg.twin_undiff_defer_frac:
            return V7GrowthDecision(should_grow=False, reason="twin_undiff_backlog", **base_kw)
        ranked = sorted(range(core.n_groups), key=lambda g: pressures.get(g, 0.0), reverse=True)
        unit_deltas: dict[int, int] = {}
        ceiling_blocked_groups: list[int] = []
        win_start = (
            float(self.action_window[0])
            if self.action_window
            else (now_action - max(0.0, float(cfg.eval_action_budget)))
        )
        for gi in ranked:
            pg = pressures.get(gi, 0.0)
            if pg <= cfg.pressure_threshold or core.u_counts[gi] >= u_cap:
                continue
            if cfg.capacity_ceiling_gate:
                st_g = self.group_stats[gi]
                dead_frac = self.group_dead_fraction(model, gi)
                recent_prune = int(st_g.last_prune_removed_units) > 0 and (
                    not cfg.opt_action_mode or float(st_g.last_prune_action) >= win_start - 1e-12
                )
                if dead_frac > float(cfg.max_dead_unit_frac_for_growth) or recent_prune:
                    ceiling_blocked_groups.append(gi)
                    continue
            excess = (pg - cfg.pressure_threshold) / max(cfg.pressure_threshold, 1e-6)
            raw_d = (
                float(core.u_counts[gi])
                * cfg.demand_gain
                * excess
                * self.group_stats[gi].effective_demand_scale
            )
            max_add = min(
                cfg.max_units_per_group_delta,
                u_cap - core.u_counts[gi],
                self._twin_birth_cap(gi),
            )
            unit_deltas[gi] = _quantize_units(
                raw_d,
                align=cfg.unit_align,
                lo=min(cfg.min_units_per_group, max_add),
                hi=max_add,
            )
        if cfg.capacity_ceiling_gate and ceiling_blocked_groups and not unit_deltas:
            return V7GrowthDecision(should_grow=False, reason="capacity_ceiling_unmet", **base_kw)
        if unit_deltas and not units_yield:
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="units",
                deltas=unit_deltas,
                **base_kw,
            )

        rank_deltas: dict[int, int] = {}
        for gi in ranked:
            st = self.group_stats[gi]
            u_blocked = st.units_locked or core.u_counts[gi] >= u_cap
            r_cap = min(cfg.max_rec_rank, int(core.u_counts[gi] * cfg.max_rec_rank_ratio))
            if (
                u_blocked
                and not st.rank_locked
                and core.r_counts[gi] < r_cap
                and cohs.get(gi, 0.0) >= cfg.min_grad_coherence
            ):
                kr = min(cfg.rec_rank_step, r_cap - core.r_counts[gi])
                if kr > 0:
                    rank_deltas[gi] = kr
        if rank_deltas and not units_yield:
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="rec_rank",
                deltas=rank_deltas,
                **base_kw,
            )

        eff_bus_coh = (
            bus_coh
            if (self.bus_static_obs > 0 or self.bus_dir_obs >= 2)
            else max(cohs.values(), default=0.0)
        )
        if eff_bus_coh >= cfg.min_grad_coherence:
            macro_dec = self._plan_macro_axis(model, base_kw, calibrating_axes=calibrating_set)
            if macro_dec is not None:
                return macro_dec

        if unit_deltas:
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="units",
                deltas=unit_deltas,
                **base_kw,
            )
        if rank_deltas:
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="rec_rank",
                deltas=rank_deltas,
                **base_kw,
            )
        if eff_bus_coh < cfg.min_grad_coherence:
            return V7GrowthDecision(should_grow=False, reason="incoherent_grad_noise", **base_kw)
        return V7GrowthDecision(should_grow=False, reason="no_bottleneck_group", **base_kw)

    def _effective_unit_cap(self, model: Any) -> int:
        cap = int(self.cfg.max_units_cap)
        if float(self.cfg.max_units_per_d_model) > 0.0:
            rel_cap = max(
                int(self.cfg.min_units_per_group),
                int(round(float(model.cfg.d_model) * float(self.cfg.max_units_per_d_model))),
            )
            cap = min(cap, rel_cap)
        return cap

    def _plan_macro_axis(
        self,
        model: Any,
        base_kw: dict[str, Any],
        *,
        calibrating_axes: Collection[str] = (),
    ) -> V7GrowthDecision | None:
        cfg = self.cfg
        cal_set = frozenset(str(a) for a in calibrating_axes)
        candidates: list[tuple[int, int, str, int]] = []
        if (
            "expr_layer" not in self.axis_locked
            and "expr_layer" not in cal_set
            and len(model.expr_plane.expr_layers) < cfg.max_expr_layers
        ):
            expr_tier = len(model.expr_plane.expr_layers) + self.axis_ineffective.get(
                "expr_layer", 0
            )
            candidates.append((expr_tier, 0, "expr_layer", 1))
        if (
            "serial_stage" not in self.axis_locked
            and "serial_stage" not in cal_set
            and len(model.serial_stages) < cfg.max_serial_stages
        ):
            serial_tier = len(model.serial_stages) + self.axis_ineffective.get("serial_stage", 0)
            candidates.append((serial_tier, 1, "serial_stage", 1))
        hd = int(model.cfg.head_dim)
        b_step = max(
            hd,
            (int(round(cfg.bus_dim_step * self.axis_stride_scales.get("bus_dim", 1.0))) // hd) * hd,
        )
        if (
            "bus_dim" not in self.axis_locked
            and "bus_dim" not in cal_set
            and model.cfg.d_model + b_step <= cfg.max_d_model
        ):
            n_heads = max(1, int(model.cfg.d_model) // max(1, hd))
            bus_tier = max(1 + self.axis_growth_counts.get("bus_dim", 0), n_heads - 6)
            candidates.append((bus_tier, 2, "bus_dim", b_step))
        w_step = max(16, int(cfg.window_step))
        if (
            "window" not in self.axis_locked
            and "window" not in cal_set
            and model.cfg.work_buffer_cap + w_step <= cfg.max_wb_cap
        ):
            win_tier = max(
                2, 1 + int(model.cfg.work_buffer_cap) // max(1, w_step)
            ) + self.axis_ineffective.get("window", 0)
            candidates.append((win_tier, 3, "window", w_step))
        if (
            "evidence_head" not in self.axis_locked
            and "evidence_head" not in cal_set
            and len(model.cognitive.K_heads) < cfg.max_evidence_heads
        ):
            ev_tier = max(2, len(model.cognitive.K_heads)) + self.axis_ineffective.get(
                "evidence_head", 0
            )
            candidates.append((ev_tier, 4, "evidence_head", 1))
        c_step = max(16, int(cfg.cog_dim_step))
        if (
            "cog_dim" not in self.axis_locked
            and "cog_dim" not in cal_set
            and model.cfg.d_cog + c_step <= min(int(cfg.max_cog_dim), int(model.cfg.d_model) // 2)
        ):
            cog_tier = max(
                3, 1 + int(model.cfg.d_cog) // max(1, c_step)
            ) + self.axis_ineffective.get("cog_dim", 0)
            candidates.append((cog_tier, 5, "cog_dim", c_step))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]))
            _, _, best_axis, best_delta = candidates[0]
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis=best_axis,
                scalar_delta=best_delta,
                **base_kw,
            )
        return None

    def _twin_birth_cap(self, g_idx: int) -> int:
        """Wide-in guard 1: at most `twin_max_pairs_per_event` pairs in one birth event."""
        del g_idx
        return max(1, int(self.cfg.twin_max_pairs_per_event))

    def _undifferentiated_fraction(self, model: Any) -> float:
        """Guard 3 input: registered pairs still at cos(R_+, R_-) >= the lineage guard,
        as a fraction of live registered pairs."""
        core = model.event_core
        if not core.twin_pairs:
            return 0.0
        guard = float(self.cfg.twin_lineage_cos_guard)
        live = 0
        undiff = 0
        for rec in core.twin_pairs:
            if rec.get("settled") is not None:
                continue
            g = int(rec["group"])
            slots = _pair_slots(core, g, rec)
            if slots is None:
                continue
            live += 1
            if _pair_cos_r(core, g, slots[0], slots[1]) >= guard:
                undiff += 1
        return undiff / live if live else 0.0

    def _twin_sources(self, model: Any, g_idx: int, k_pairs: int) -> list[int]:
        """Wide-in full-pool competition with the lineage guard (v1.6 section 5).

        Sources are the group's top Group-Fisher units over the FULL live pool;
        members of a still-undifferentiated registered pair are skipped - never
        chain-split a pair that has not differentiated.
        """
        core = model.event_core
        u_g = int(core.u_counts[g_idx])
        if u_g <= 0 or int(k_pairs) <= 0:
            return []
        fisher, _src = self.get_unit_fisher_scores(model, g_idx)
        blocked: set[int] = set()
        guard = float(self.cfg.twin_lineage_cos_guard)
        for rec in core.twin_pairs:
            if int(rec["group"]) != g_idx or rec.get("settled") is not None:
                continue
            slots = _pair_slots(core, g_idx, rec)
            if slots is None:
                continue
            if _pair_cos_r(core, g_idx, slots[0], slots[1]) >= guard:
                blocked.update(slots)
        order = torch.argsort(fisher.reshape(-1), descending=True).tolist()
        return [int(i) for i in order if int(i) not in blocked][: int(k_pairs)]

    def _d_p_directions(
        self, model: Any, g_idx: int, sources: Sequence[int]
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Theorem-1 directions: the j-th top right-singular direction of the group's
        bypass-gradient credit matrix M_eff (float64 SVD), Gram-Schmidt orthogonalised
        against that pair's own `p_*` (design v1.6 section 4.1).

        `static_credit_mat` is the mean of two disjoint batch halves of `grad W_w`;
        its top-8 right subspace overlaps the lag-weighted residual sum at 0.94
        (archive verification, v1.4), so M_0 stands in for the full kernel.  No
        probe yet means no directions - the birth defers rather than guessing a
        random direction.
        """
        core = model.event_core
        meta: dict[str, Any] = {"m_eff_source": "none", "m_eff_energy_top8": 0.0}
        st = self.group_stats[g_idx]
        m_eff = st.static_credit_mat
        d = int(core.P.shape[2])
        if m_eff is None or m_eff.ndim != 2 or int(m_eff.shape[0]) != d or int(m_eff.shape[1]) != d:
            return [], meta
        m = m_eff.detach().to(torch.float64)
        if float(m.norm()) <= 1e-12:
            return [], meta
        _, s_vals, vh = torch.linalg.svd(m, full_matrices=False)
        energy = s_vals.pow(2)
        total = float(energy.sum())
        top8 = 0.0
        if total > 1e-12:
            top8 = round(float(energy[: min(8, s_vals.numel())].sum()) / total, 4)

        beta = max(0.0, float(self.cfg.twin_dp_crowding_beta))
        meta = {
            "m_eff_source": "static_credit_mat",
            "m_eff_energy_top8": top8,
            "dp_crowding_beta": beta,
        }
        dirs_raw: torch.Tensor = vh
        u_g = int(core.u_counts[g_idx]) if hasattr(core, "u_counts") else int(core.P.shape[1])
        if beta > 0.0 and u_g > 0:
            p_g = core.P.detach()[g_idx, :u_g, :d].to(device=m.device, dtype=torch.float64)
            norms = p_g.norm(dim=-1, keepdim=True)
            keep_rows = norms.squeeze(-1) > 1e-12
            if bool(keep_rows.any().item()):
                p_hat = p_g[keep_rows] / norms[keep_rows]
                c_mat = torch.eye(d, dtype=torch.float64, device=m.device) + (
                    beta / float(p_hat.shape[0])
                ) * (p_hat.T @ p_hat)
                evals, evecs = torch.linalg.eigh(c_mat)
                inv_sqrt = (evecs * evals.clamp_min(1.0).rsqrt().unsqueeze(0)) @ evecs.T
                m_white = m @ inv_sqrt
                _, _, vh_w = torch.linalg.svd(m_white, full_matrices=False)
                mapped = (inv_sqrt @ vh_w.T).T
                dirs_raw = mapped / mapped.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        out: list[torch.Tensor] = []
        for j, s in enumerate(sources):
            cand = dirs_raw[min(j, dirs_raw.shape[0] - 1)].to(
                device=core.P.device, dtype=core.P.dtype
            )
            p_star = core.P.data[g_idx, int(s)].clone()
            proj = float(p_star @ cand) / max(float(p_star @ p_star), 1e-12)
            cand = cand - proj * p_star
            cand = cand / max(float(cand.norm()), 1e-12)
            out.append(cand)
        return out, meta

    @staticmethod
    @torch.no_grad()
    def inherit_twin_moments(
        optimizer: torch.optim.Optimizer, core: Any, g: int, recs: Sequence[Mapping[str, Any]]
    ) -> int:
        """Both twins inherit the parent slot's Adam moments (design v1.6 section 4.2).

        Z-dynamics side (HALF_CLASS): `(m, v) <- (0.5 m_*, 0.25 v_*)` on BOTH slots -
        the induction-consistent scaling for a half-gradient stream, so `m/sqrt(v)`
        keeps the parent's effective step with no v-inertia transient.  Readout
        side (FULL_CLASS): the child copies the parent slot as-is (1.0/1.0); each
        twin's readout gradient equals the parent's full gradient, so both
        branches continue the parent's readout trajectory and the pair's
        equivalent sum drifts at 2x by design (v1.5 R25).

        The trainer invokes this right after its optimizer rebuild: padded
        tensors are new Parameter objects, so the rebuild must first map the old
        moments onto them.  Params that never received gradients (e.g. `M_z`,
        `gamma_z_raw`, `gamma_a_raw` are inert in the stage-1 byte-LM forward)
        have NO parent moments to inherit on either slot - Adam later creates
        their state lazily for BOTH twins symmetrically, so the return count is
        (params with parent moments) x pairs, not 11 x pairs.
        """
        touched = 0
        for name, p in core.named_parameters():
            if name not in HALF_CLASS and name not in FULL_CLASS:
                continue
            st_opt = optimizer.state.get(p)
            if not st_opt or "exp_avg" not in st_opt:
                continue
            m, v = st_opt["exp_avg"], st_opt["exp_avg_sq"]
            for rec in recs:
                slots = _pair_slots(core, g, rec)
                if slots is None:
                    continue
                s, dst = slots
                if name in HALF_CLASS:
                    m_src = m[_unit_slot(m, g, s)].clone()
                    v_src = v[_unit_slot(v, g, s)].clone()
                    m[_unit_slot(m, g, s)].copy_(0.5 * m_src)
                    v[_unit_slot(v, g, s)].copy_(0.25 * v_src)
                    m[_unit_slot(m, g, dst)].copy_(0.5 * m_src)
                    v[_unit_slot(v, g, dst)].copy_(0.25 * v_src)
                else:
                    m[g, dst].copy_(m[g, s].clone())
                    v[g, dst].copy_(v[g, s].clone())
                touched += 1
        return touched

    @staticmethod
    @torch.no_grad()
    def register_twin_boost(
        warmup: V7ParamGroupWarmupManager,
        core: Any,
        g: int,
        recs: Sequence[Mapping[str, Any]],
        *,
        boost_mult: float,
        boost_steps: int,
        boost_action: float = 0.0,
    ) -> int:
        """Twin-slice LR boost through post-step delta scaling (exact for AdamW).

        Both twins get the same multiplier (twin-twin parity holds) at
        `boost_mult x` the base LR, with `ramp_steps=1` - the full boost lands
        on step 1 because twins are born at scale and continue the parent's
        trajectory; the manager's default 50-step 0.1-boost ramp would under-move
        them (v1.6 section 4.2).  The cosine decay to 1x over `boost_steps` (or
        `boost_action` in Optimization Action mode) is the frozen schedule tail.
        """
        by_name = dict(core.named_parameters())
        registered = 0
        for name, p in by_name.items():
            if name not in HALF_CLASS and name not in FULL_CLASS:
                continue
            mask = torch.zeros_like(p.data)
            hit = False
            for rec in recs:
                slots = _pair_slots(core, g, rec)
                if slots is None:
                    continue
                s, dst = slots
                if name in HALF_CLASS:
                    mask[_unit_slot(mask, g, s)] = 1.0
                    mask[_unit_slot(mask, g, dst)] = 1.0
                else:
                    mask[g, s, :] = 1.0
                    mask[g, dst, :] = 1.0
                hit = True
            if not hit:
                continue
            warmup.register_slice_mask(
                p,
                mask,
                warmup_steps=int(boost_steps),
                boost_mult=float(boost_mult),
                ramp_steps=1,
                action_budget=float(boost_action),
            )
            registered += 1
        return registered

    def _unlock_group_units(self, g_idx: int) -> None:
        """Cross-axis unlock target (v6 semantics, restored in v8)."""
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            st.units_locked = False
            st.units_lock_reason = ""
            st.consecutive_ineffective_units = 0
            st.effective_demand_scale = max(st.effective_demand_scale, 0.5)

    @torch.no_grad()
    def protected_twin_units(self, model: Any, g_idx: int) -> list[int]:
        """Slot indices of active unsettled twin pairs in group `g_idx` (protected from prune)."""
        if model is None:
            return []
        core = model.event_core
        out: set[int] = set()
        for rec in getattr(core, "twin_pairs", ()):
            if int(rec.get("group", -1)) != int(g_idx):
                continue
            if rec.get("settled") is not None:
                continue
            slots = _pair_slots(core, int(g_idx), rec)
            if slots is not None:
                out.update(slots)
        return sorted(out)

    def protected_units(self, g_idx: int, step: int, model: Any | None = None) -> list[int]:
        """Units too young / unsettled to be judged by the equal-prune."""
        if self.cfg.r2_twin_lifecycle:
            return self.protected_twin_units(model, g_idx) if model is not None else []
        return self._protected_indices(g_idx, "unit", step)

    def protected_ranks(self, g_idx: int, step: int) -> list[int]:
        """Rank slices too young (in optimizer steps) to be judged by the equal-prune."""
        return self._protected_indices(g_idx, "rank", step)

    def _protected_indices(self, g_idx: int, kind: str, step: int) -> list[int]:
        horizon = int(self.cfg.cohort_verify_steps)
        if horizon <= 0 or not (0 <= g_idx < len(self.group_stats)):
            return []
        out: set[int] = set()
        for coh in self.group_stats[g_idx].cohorts:
            if coh["kind"] == kind and int(step) - int(coh["born_step"]) < horizon:
                out.update(range(int(coh["lo"]), int(coh["hi"])))
        return sorted(out)

    def shift_windows(self, delta: float) -> None:
        """Rebase the plateau windows onto a measured level shift, keeping the trend intact."""
        d = float(delta)
        if not math.isfinite(d) or d == 0.0:
            return
        self.val_window = [float(v) + d for v in self.val_window]
        self.train_window = [float(v) + d for v in self.train_window]

    def _unlock_axes_on_val_shift(self, val_loss: float) -> None:
        shift = float(self.cfg.unlock_val_shift)
        if shift <= 0.0 or not self.axis_locked:
            return
        for axis in list(self.axis_locked):
            ref = self.axis_lock_val.get(axis)
            if ref is not None and val_loss <= ref - shift:
                del self.axis_locked[axis]
                self.axis_lock_val.pop(axis, None)
                self.axis_ineffective.pop(axis, None)

    def register_cohorts(
        self, model: Any, decision: V7GrowthDecision, applied: dict[str, Any], *, step: int
    ) -> None:
        """Queue freshly grown units / rank slices for a later saliency-retention verdict."""
        if int(self.cfg.cohort_verify_steps) <= 0:
            return
        core = model.event_core
        for ev in applied.get("events", []):
            gi = int(ev.get("group_idx", -1))
            if not (0 <= gi < len(self.group_stats)):
                continue
            if decision.axis == "units" and int(ev.get("k_new", 0)) > 0:
                hi = int(core.u_counts[gi])
                lo, kind = hi - int(ev["k_new"]), "unit"
            elif decision.axis == "rec_rank" and int(ev.get("after_rec_rank", 0)) > int(
                ev.get("before_rec_rank", 0)
            ):
                lo, kind = int(ev["before_rec_rank"]), "rank"
                hi = int(ev["after_rec_rank"])
            else:
                continue
            self.group_stats[gi].cohorts.append(
                {"kind": kind, "lo": lo, "hi": hi, "born_step": int(step)}
            )

    def _verify_cohorts(self, model: Any, step: int | None) -> list[dict[str, Any]]:
        """Verdict on grown micro capacity: did its Group-Fisher reach the group's live floor?"""
        cfg = self.cfg
        verdicts: list[dict[str, Any]] = []
        horizon = int(cfg.cohort_verify_steps)
        if horizon <= 0 or step is None:
            return verdicts
        core = model.event_core
        max_fail = int(cfg.max_consecutive_ineffective_growths)
        for gi, st in enumerate(self.group_stats):
            if gi >= core.n_groups:
                st.cohorts = []
                continue
            pending: list[dict[str, Any]] = []
            for coh in st.cohorts:
                if self.cfg.r2_twin_lifecycle and coh.get("kind") == "unit":
                    continue
                if int(step) - int(coh["born_step"]) < horizon:
                    pending.append(coh)
                    continue
                is_unit = coh["kind"] == "unit"
                if is_unit:
                    fisher, n_now = st.ema_unit_fisher, int(core.u_counts[gi])
                else:
                    fisher, n_now = st.ema_rank_fisher, int(core.r_counts[gi])
                lo, hi = int(coh["lo"]), int(coh["hi"])
                if fisher is None or fisher.shape[0] != n_now or hi > n_now or hi <= lo:
                    continue  # topology moved since birth: this cohort gets no verdict
                med = float(torch.median(fisher).item())
                live = fisher[lo:hi] >= max(float(cfg.cohort_fisher_ratio) * med, 1e-18)
                retention = float(live.float().mean().item())
                ineffective = retention < float(cfg.cohort_min_retention)
                streak = 0
                if ineffective:
                    if is_unit:
                        st.consecutive_ineffective_units += 1
                        streak = st.consecutive_ineffective_units
                    else:
                        st.consecutive_ineffective_rank += 1
                        streak = st.consecutive_ineffective_rank
                    self.micro_verification_failed = True
                    if max_fail > 0 and streak >= max_fail:
                        reason = f"cohort_retention({streak})"
                        if is_unit:
                            st.units_locked = True
                            st.units_lock_reason = reason
                        else:
                            st.rank_locked = True
                            st.rank_lock_reason = reason
                elif is_unit:
                    st.consecutive_ineffective_units = 0
                    st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.15)
                else:
                    st.consecutive_ineffective_rank = 0
                r_med = p_med = live_r = None
                if is_unit:
                    r_norms = core.R.detach()[gi, :, lo:hi].norm(dim=0)
                    p_norms = core.P.detach()[gi, lo:hi, :].norm(dim=1)
                    r_med = round(float(torch.median(r_norms).item()), 5)
                    p_med = round(float(torch.median(p_norms).item()), 5)
                    if lo > 0:
                        older = core.R.detach()[gi, :, :lo].norm(dim=0)
                        live_r = round(float(torch.median(older).item()), 5)
                verdicts.append(
                    {
                        "step": int(step),
                        "group": gi,
                        "kind": coh["kind"],
                        "age_steps": int(step) - int(coh["born_step"]),
                        "retention": round(retention, 4),
                        "ineffective": ineffective,
                        "streak": streak,
                        "lo": lo,
                        "hi": hi,
                        "median_r_norm": r_med,
                        "median_p_norm": p_med,
                        "live_r_norm": live_r,
                    }
                )
            st.cohorts = pending
        return verdicts

    def record_prune_feedback(
        self,
        removed_units_by_group: Mapping[int, Sequence[str]] | None = None,
        removed_ranks_by_group: Mapping[int, int] | None = None,
        keep_units_by_group: Mapping[int, Sequence[int]] | None = None,
        keep_ranks_by_group: Mapping[int, Sequence[int]] | None = None,
    ) -> dict[int, Any]:
        """A prune that drops grown units is itself a failed verification of the micro axes.

        Compaction re-indexes saliency, so a cohort is only addressable through the keep
        list. One that survived the prune intact is rebased onto its new range and keeps
        both its age exemption and its pending verdict; anything else loses its verdict.
        """
        units_removed: Mapping[int, Sequence[str]] = removed_units_by_group or {}
        ranks_removed: Mapping[int, int] = removed_ranks_by_group or {}
        keep_units: Mapping[int, Sequence[int]] = keep_units_by_group or {}
        keep_ranks: Mapping[int, Sequence[int]] = keep_ranks_by_group or {}
        out: dict[int, Any] = {}
        for gi, st in enumerate(self.group_stats):
            removed = [str(u) for u in units_removed.get(gi, [])]
            r_removed = int(ranks_removed.get(gi, 0))
            grown = [u for u in removed if not u.startswith(f"g{gi}_u")]
            if grown:
                self.micro_verification_failed = True
            if removed or r_removed:
                rebased: list[dict[str, Any]] = []
                for coh in st.cohorts:
                    if coh["kind"] == "unit" and removed:
                        moved: dict[str, Any] | None = _rebase_cohort(coh, keep_units.get(gi))
                    elif coh["kind"] == "rank" and r_removed:
                        moved = _rebase_cohort(coh, keep_ranks.get(gi))
                    else:
                        moved = coh
                    if moved is not None:
                        rebased.append(moved)
                st.cohorts = rebased
                out[gi] = {"grown_removed": len(grown)}
        return out

    def twin_pairs_due(
        self,
        model: Any,
        step: int | None,
        *,
        cur_action: float | None = None,
    ) -> list[dict[str, Any]]:
        """Registered twin pairs at or past the settlement window (t* or action horizon)."""
        cfg = self.cfg
        use_action = bool(cfg.opt_action_mode)
        if not use_action and step is None:
            return []
        horizon = int(cfg.twin_merge_window)
        horizon_a = float(cfg.twin_merge_action_budget)
        if use_action:
            if horizon_a <= 0.0:
                return []
        elif horizon <= 0:
            return []
        now_a = float(self.cum_opt_action if cur_action is None else cur_action)
        core = model.event_core
        out: list[dict[str, Any]] = []
        for rec in core.twin_pairs:
            if rec.get("settled") is not None:
                continue
            g = int(rec["group"])
            born = int(rec.get("born_step", -1))
            born_a = rec.get("born_action")
            if use_action and born_a is not None:
                if now_a - float(born_a) + 1e-12 < horizon_a:
                    continue
                next_due_a = rec.get("settle_next_action")
                if next_due_a is not None and now_a + 1e-12 < float(next_due_a):
                    continue
            else:
                if step is None or born < 0 or horizon <= 0 or int(step) - born < horizon:
                    continue
                next_due = rec.get("settle_next_step")
                if next_due is not None and int(step) < int(next_due):
                    continue
            slots = _pair_slots(core, g, rec)
            if slots is None:
                continue  # the retire-prune will drop the stale record on its own
            age_steps = 0 if step is None or born < 0 else int(step) - born
            item: dict[str, Any] = {
                "group": g,
                "src_id": str(rec["src_id"]),
                "dst_id": str(rec["dst_id"]),
                "born_step": born,
                "age_steps": age_steps,
                "cos_r": round(_pair_cos_r(core, g, slots[0], slots[1]), 6),
            }
            if born_a is not None:
                item["born_action"] = float(born_a)
                item["age_action"] = round(now_a - float(born_a), 6)
            out.append(item)
        return out

    @staticmethod
    @torch.no_grad()
    def probe_pair_merged_(model: Any, g: int, src_id: str, dst_id: str) -> dict[str, Any] | None:
        """Install the pair-merged state IN PLACE for a forward probe.

        `src` receives the merge math (readout sums, Z-dynamics means) and `dst`
        is output-silenced (P row and W_out row zeroed): a unit's contribution
        to the forward is exactly `Z_u P_u` plus its `W_out` row in `z_lat`, so
        the probed network is functionally IDENTICAL to the truly merged one
        without the irreversible compaction.  Returns the snapshot for
        `restore_pair_probe_`, with the pre-probe `cos_r` for the verdict.

        No structural change may happen between probe and restore (the snapshot
        is slot-addressed; the trainer guarantees this by settling at eval).
        """
        core = model.event_core
        try:
            s = core.unit_ids[g].index(str(src_id))
            d = core.unit_ids[g].index(str(dst_id))
        except ValueError:
            return None
        snap: dict[str, torch.Tensor] = {}
        for name in HALF_CLASS:
            p = getattr(core, name)
            snap[f"{name}/s"] = p.data[_unit_slot(p.data, g, s)].clone()
            snap[f"{name}/d"] = p.data[_unit_slot(p.data, g, d)].clone()
        for name in FULL_CLASS:
            p = getattr(core, name)
            snap[f"{name}/s"] = p.data[g, s].clone()
            snap[f"{name}/d"] = p.data[g, d].clone()
        cos_r = _pair_cos_r(core, g, s, d)
        for name in HALF_CLASS:
            p = getattr(core, name)
            sl = _unit_slot(p.data, g, s)
            p.data[sl] = 0.5 * (p.data[sl] + p.data[_unit_slot(p.data, g, d)])
        for name in FULL_CLASS:
            p = getattr(core, name)
            p.data[g, s] = p.data[g, s] + p.data[g, d]
        core.P.data[g, d].zero_()
        core.W_out.data[g, d].zero_()
        return {
            "group": g,
            "src_slot": s,
            "dst_slot": d,
            "src_id": str(src_id),
            "dst_id": str(dst_id),
            "cos_r": round(cos_r, 6),
            "snap": snap,
        }

    @staticmethod
    @torch.no_grad()
    def restore_pair_probe_(model: Any, probe: dict[str, Any]) -> None:
        """Copy the snapshot back: the live pair again, untouched by the probe."""
        core = model.event_core
        g = int(probe["group"])
        s, d = int(probe["src_slot"]), int(probe["dst_slot"])
        snap = probe["snap"]
        for name in HALF_CLASS:
            p = getattr(core, name)
            p.data[_unit_slot(p.data, g, s)] = snap[f"{name}/s"]
            p.data[_unit_slot(p.data, g, d)] = snap[f"{name}/d"]
        for name in FULL_CLASS:
            p = getattr(core, name)
            p.data[g, s] = snap[f"{name}/s"]
            p.data[g, d] = snap[f"{name}/d"]

    def settle_pair(
        self,
        model: Any,
        probe: dict[str, Any],
        d_b: Sequence[float],
        *,
        step: int | None,
        cur_action: float | None = None,
    ) -> dict[str, Any]:
        """Three-state merge_dval settlement with R2 keep-exit & neutral graduation."""
        cfg = self.cfg
        now_a = float(self.cum_opt_action if cur_action is None else cur_action)
        xs = [float(x) for x in d_b if math.isfinite(float(x))]
        n = len(xs)
        mean_d = sum(xs) / n if n else 0.0
        se = 0.0
        if n >= 2:
            var = sum((x - mean_d) ** 2 for x in xs) / (n - 1)
            se = math.sqrt(var / n)
        eps_noise = max(float(cfg.eps_fp), 2.0 * se)
        g = int(probe["group"])
        src_id, dst_id = str(probe["src_id"]), str(probe["dst_id"])
        cos_r = float(probe["cos_r"])
        if mean_d > eps_noise:
            verdict = "merge"
        elif mean_d < -eps_noise:
            verdict = "keep"
        elif cos_r >= float(cfg.twin_lineage_cos_guard):
            verdict = "merge_undiff"
        else:
            verdict = "defer"
        # every verdict first restores the live pair (the probe mutated tensors);
        # a merge verdict then runs the REAL merge on the true live state
        self.restore_pair_probe_(model, probe)
        structural = False
        core = model.event_core
        target_rec: dict[str, Any] | None = None
        for rec in core.twin_pairs:
            if (
                int(rec["group"]) == g
                and str(rec["src_id"]) == src_id
                and str(rec["dst_id"]) == dst_id
            ):
                target_rec = rec
                break
        if verdict in ("merge", "merge_undiff"):
            core.merge_units_pair_(g, src_id, dst_id)
            structural = True
            self.micro_verification_failed = True
        elif verdict == "keep":
            if target_rec is not None:
                target_rec["settled"] = "keep"
            if cfg.r2_twin_lifecycle:
                self.micro_verification_failed = False
        elif verdict == "defer":
            if target_rec is not None:
                prev_defers = int(target_rec.get("settle_defers", 0))
                if cfg.r2_twin_lifecycle and prev_defers >= int(cfg.twin_max_defers):
                    verdict = "graduate_neutral"
                    target_rec["settled"] = "graduate_neutral"
                    self.micro_verification_failed = False
                else:
                    target_rec["settle_defers"] = prev_defers + 1
                    target_rec["settle_next_step"] = (0 if step is None else int(step)) + int(
                        cfg.twin_merge_window
                    )
                    if cfg.opt_action_mode or float(cfg.twin_merge_action_budget) > 0.0:
                        target_rec["settle_next_action"] = now_a + float(
                            cfg.twin_merge_action_budget
                        )
        out = {
            "step": None if step is None else int(step),
            "opt_action": round(now_a, 6),
            "group": g,
            "src_id": src_id,
            "dst_id": dst_id,
            "verdict": verdict,
            "merge_dval": round(mean_d, 8),
            "eps_noise": round(eps_noise, 8),
            "se": round(se, 8),
            "n_batches": n,
            "cos_r": round(cos_r, 6),
            "structural": structural,
        }
        self.twin_verdicts.append(out)
        return out

    def state_dict(self) -> dict[str, Any]:
        """Persisted control state (INV-2 ride-along): locks, soft backoff, windows,
        twin verdict log.  Closes the recorded honest gap that V7's controller
        state (units_locked, streaks, backoff) lived only in-process."""
        self.sync_device_stats()
        return {
            "val_window": list(self.val_window),
            "train_window": list(self.train_window),
            "action_window": list(self.action_window),
            "cum_opt_action": float(self.cum_opt_action),
            "cooldown_rem": int(self.cooldown_rem),
            "cooldown_until_action": float(self.cooldown_until_action),
            "total_growth_events": int(self.total_growth_events),
            "last_grown_axis": self.last_grown_axis,
            "last_grown_groups": list(self.last_grown_groups),
            "last_growth_val_loss": self.last_growth_val_loss,
            "last_val_loss": self.last_val_loss,
            "axis_ineffective": dict(self.axis_ineffective),
            "axis_locked": dict(self.axis_locked),
            "axis_lock_val": dict(self.axis_lock_val),
            "axis_stride_scales": dict(self.axis_stride_scales),
            "consecutive_unit_growths": int(self.consecutive_unit_growths),
            "axis_growth_counts": dict(self.axis_growth_counts),
            "micro_verification_failed": bool(self.micro_verification_failed),
            "pending_growth_eval": bool(self.pending_growth_eval),
            "groups": [
                {
                    "consecutive_ineffective_units": int(st.consecutive_ineffective_units),
                    "units_locked": bool(st.units_locked),
                    "units_lock_reason": str(st.units_lock_reason),
                    "consecutive_ineffective_rank": int(st.consecutive_ineffective_rank),
                    "rank_locked": bool(st.rank_locked),
                    "rank_lock_reason": str(st.rank_lock_reason),
                    "effective_demand_scale": float(st.effective_demand_scale),
                    "last_prune_removed_units": int(st.last_prune_removed_units),
                    "last_prune_action": float(st.last_prune_action),
                    "cohorts": [dict(c) for c in st.cohorts],
                }
                for st in self.group_stats
            ],
            "twin_verdicts": [dict(v) for v in self.twin_verdicts[-64:]],
        }

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        """Restore the persisted control state (see `state_dict`)."""
        self._pending_train_ce_sum_t = None
        self._pending_train_ce_count_t = None
        for st in self.group_stats:
            st._device_ema_vec = None
        self.val_window = [float(x) for x in sd.get("val_window", [])]
        self.train_window = [float(x) for x in sd.get("train_window", [])]
        self.action_window = [float(x) for x in sd.get("action_window", [])]
        self.cum_opt_action = float(sd.get("cum_opt_action", 0.0))
        self.cooldown_rem = int(sd.get("cooldown_rem", 0))
        self.cooldown_until_action = float(sd.get("cooldown_until_action", 0.0))
        self.total_growth_events = int(sd.get("total_growth_events", 0))
        self.last_grown_axis = str(sd.get("last_grown_axis", "none"))
        self.last_grown_groups = [int(x) for x in sd.get("last_grown_groups", [])]
        last_gv = sd.get("last_growth_val_loss")
        self.last_growth_val_loss = None if last_gv is None else float(last_gv)
        last_v = sd.get("last_val_loss")
        self.last_val_loss = None if last_v is None else float(last_v)
        self.axis_ineffective = {str(k): int(v) for k, v in sd.get("axis_ineffective", {}).items()}
        self.axis_locked = {str(k): str(v) for k, v in sd.get("axis_locked", {}).items()}
        self.axis_lock_val = {str(k): float(v) for k, v in sd.get("axis_lock_val", {}).items()}
        self.axis_stride_scales = {
            str(k): float(v) for k, v in sd.get("axis_stride_scales", {}).items()
        }
        self.consecutive_unit_growths = int(sd.get("consecutive_unit_growths", 0))
        self.axis_growth_counts = {
            str(k): int(v) for k, v in sd.get("axis_growth_counts", {}).items()
        }
        self.micro_verification_failed = bool(sd.get("micro_verification_failed", False))
        self.pending_growth_eval = bool(sd.get("pending_growth_eval", False))
        groups = sd.get("groups", [])
        for gi, st in enumerate(self.group_stats):
            if gi >= len(groups):
                continue
            gsd = groups[gi]
            st.consecutive_ineffective_units = int(gsd.get("consecutive_ineffective_units", 0))
            st.units_locked = bool(gsd.get("units_locked", False))
            st.units_lock_reason = str(gsd.get("units_lock_reason", ""))
            st.consecutive_ineffective_rank = int(gsd.get("consecutive_ineffective_rank", 0))
            st.rank_locked = bool(gsd.get("rank_locked", False))
            st.rank_lock_reason = str(gsd.get("rank_lock_reason", ""))
            st.effective_demand_scale = float(gsd.get("effective_demand_scale", 1.0))
            st.last_prune_removed_units = int(gsd.get("last_prune_removed_units", 0))
            st.last_prune_action = float(gsd.get("last_prune_action", -1.0))
            st.cohorts = [dict(c) for c in gsd.get("cohorts", [])]
        self.twin_verdicts = [dict(v) for v in sd.get("twin_verdicts", [])]

    def apply_growth_plan(
        self,
        model: Any,
        decision: V7GrowthDecision,
        *,
        seed: int = 41,
        step: int | None = None,
        cur_action: float | None = None,
    ) -> dict[str, Any]:
        before_params = model.count_parameters()
        now_action = float(self.cum_opt_action if cur_action is None else cur_action)
        events: list[dict[str, Any]] = []
        unit_birth: dict[str, Any] = {}
        if decision.axis == "units":
            core = model.event_core
            for gi, k_pairs in sorted(decision.deltas.items()):
                if k_pairs <= 0:
                    continue
                k_pairs = min(int(k_pairs), max(1, int(self.cfg.twin_max_pairs_per_event)))
                sources = self._twin_sources(model, gi, k_pairs)
                if not sources:
                    continue
                d_dirs, dir_meta = self._d_p_directions(model, gi, sources)
                if len(d_dirs) < len(sources):
                    sources = sources[: len(d_dirs)]
                if not sources:
                    continue
                recs = core.grow_units_split_p_(
                    gi,
                    sources,
                    d_dirs,
                    alpha_frac=float(self.cfg.twin_alpha_frac),
                )
                if not recs:
                    continue
                for rec in recs:
                    if step is not None:
                        rec["born_step"] = int(step)
                    if self.cfg.opt_action_mode or float(self.cfg.twin_merge_action_budget) > 0.0:
                        rec["born_action"] = now_action
                events.append(
                    {
                        "op": "grow_units_split_p",
                        "group_idx": gi,
                        "k_new": len(recs),
                        "pairs": recs,
                        "alpha_frac": float(self.cfg.twin_alpha_frac),
                        **dir_meta,
                    }
                )
                unit_birth[str(gi)] = {
                    "pairs": len(recs),
                    "alpha_frac": float(self.cfg.twin_alpha_frac),
                    "sources": list(sources),
                    **dir_meta,
                }
        elif decision.axis == "rec_rank":
            for gi, kr in sorted(decision.deltas.items()):
                if kr > 0:
                    events.append(model.grow_rec_rank_neutral_(gi, kr, seed=seed + gi))
        elif decision.axis == "bus_dim":
            events.append(model.grow_bus_dim_neutral_(decision.scalar_delta, seed=seed))
        elif decision.axis == "cog_dim":
            events.append(model.grow_cog_dim_neutral_(decision.scalar_delta, seed=seed))
        elif decision.axis == "serial_stage":
            events.append(model.grow_serial_stage_neutral_(seed=seed))
        elif decision.axis == "expr_layer":
            events.append(model.grow_expr_layer_neutral_(seed=seed))
        elif decision.axis == "window":
            events.append(model.expand_window_neutral_(decision.scalar_delta))
        elif decision.axis == "evidence_head":
            ev_idx = min(len(model.cognitive.K_heads), len(_DEFAULT_EVIDENCE_DELTAS) - 1)
            events.append(
                model.grow_evidence_head_neutral_(
                    delta_init=float(_DEFAULT_EVIDENCE_DELTAS[ev_idx])
                )
            )
        if events:
            self.axis_growth_counts[decision.axis] = (
                self.axis_growth_counts.get(decision.axis, 0) + 1
            )
            # units and rec_rank are both per-group micro axes; an over-cap group
            # unlocks rank with no pressure signal, so rank must join the same
            # consecutive-yield counter or it monopolizes pre-macro windows.
            if decision.axis in ("units", "rec_rank"):
                self.consecutive_unit_growths += 1
            else:
                self.consecutive_unit_growths = 0
            self.micro_verification_failed = False
            # v6 bookkeeping restored in v8 - previously done by the trainer,
            # which left controller state externally mutated (the growth-policy
            # local-shadow trap): the post-growth val shift invalidates the
            # plateau statistics, the cooldown holds the next event, and the
            # effectiveness settlement arms against the pre-growth val.
            self.val_window.clear()
            self.train_window.clear()
            self.action_window.clear()
            if self.cfg.opt_action_mode:
                self.cooldown_rem = 0
                cd_budget = float(self.cfg.cooldown_action_budget)
                self.cooldown_until_action = (now_action + cd_budget) if cd_budget > 0.0 else 0.0
            else:
                self.cooldown_rem = int(self.cfg.cooldown_evals)
            self.total_growth_events += 1
            self.last_grown_axis = decision.axis
            self.last_grown_groups = sorted(decision.deltas.keys())
            self.last_growth_val_loss = self.last_val_loss
            self.pending_growth_eval = True
        return {
            "axis": decision.axis,
            "before_params": before_params,
            "after_params": model.count_parameters(),
            "events": events,
            "unit_birth": unit_birth,
            "topology": model.topology_summary(),
        }
