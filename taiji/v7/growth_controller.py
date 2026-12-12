"""Statistically calibrated multi-axis growth controller & Fisher saliency for Taiji v7.

Fixes in v7:
  - Unbiased Group-Fisher saliency `E[(sum_{i in unit} w_i * g_i)^2]` replaces biased `sum |w * g|`.
  - Newey-West HAC variance & effective sample size `n_eff` + Bonferroni multiple-testing
    correction eliminate autocorrelation & multi-axis optimism in plateau detection.
  - Newly grown tensor slices and parameter groups receive local LR warmup (`V7ParamGroupWarmupManager`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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


def compute_newey_west_slope_test(values: Sequence[float], *, max_lag: int = 2) -> dict[str, float]:
    """OLS slope with lag-1 autocorrelation `n_eff` and Newey-West HAC standard error."""
    n = len(values)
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
    t_mean = 0.5 * float(n - 1)
    y_mean = sum(values) / float(n)
    xs = [float(i) - t_mean for i in range(n)]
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
        max_boost: float = 4.0,
    ) -> float:
        """Compute catch-up LR multiplier so late-born units/layers aren't starved by cosine decay."""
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

    def attach_param_group(
        self,
        optimizer: torch.optim.Optimizer,
        grp_idx: int,
        *,
        base_lr: float,
        warmup_steps: int | None = None,
        boost_mult: float = 1.0,
        ramp_steps: int | None = None,
    ) -> int:
        """Attach an existing optimizer param group to local warmup / catch-up LR scheduling."""
        if grp_idx < 0 or grp_idx >= len(optimizer.param_groups):
            return -1
        w_steps = max(1, int(warmup_steps or self.default_warmup_steps))
        b_mult = max(1.0, float(boost_mult))
        r_steps = (
            max(1, int(ramp_steps)) if ramp_steps is not None else max(1, min(50, w_steps // 6))
        )
        pg = optimizer.param_groups[grp_idx]
        pg["_v7_warmup"] = True
        pg["lr"] = float(base_lr) * self._schedule_mult(1, w_steps, r_steps, b_mult)
        self._group_schedules.append(
            {
                "opt": optimizer,
                "grp_idx": int(grp_idx),
                "step": 0,
                "warmup_steps": w_steps,
                "ramp_steps": r_steps,
                "boost_mult": b_mult,
            }
        )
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
        )

    def register_slice_mask(
        self,
        param: torch.nn.Parameter,
        new_slice_mask: torch.Tensor,
        *,
        warmup_steps: int | None = None,
        boost_mult: float = 1.0,
        ramp_steps: int | None = None,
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
                mult = self._schedule_mult(
                    nxt_step,
                    int(entry["warmup_steps"]),
                    int(entry["ramp_steps"]),
                    float(entry["boost_mult"]),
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
        alive_groups: list[dict[str, Any]] = []
        for entry in self._group_schedules:
            opt = cast(torch.optim.Optimizer, entry["opt"])
            g_idx = int(entry["grp_idx"])
            nxt_done = int(entry["step"]) + 1
            w_steps = int(entry["warmup_steps"])
            entry["step"] = nxt_done
            if g_idx < len(opt.param_groups):
                if nxt_done < w_steps:
                    next_mult = self._schedule_mult(
                        nxt_done + 1,
                        w_steps,
                        int(entry["ramp_steps"]),
                        float(entry["boost_mult"]),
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
            if p.shape != prev.shape or p.shape != mask.shape:
                continue
            mult = self._schedule_mult(
                step_idx + 1,
                w_steps,
                int(entry["ramp_steps"]),
                float(entry["boost_mult"]),
            )
            delta = p.data - prev
            p.data.copy_(prev + delta * (inv_mask + mult * mask))
            prev.copy_(p.data)
            entry["step"] = step_idx + 1
            if entry["step"] < w_steps:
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
    unit_credit_init: bool = True
    unit_p_scale_align: bool = True
    # Newborn input edge along the credit's paired left singular vectors. 0 keeps the neutral
    # birth; about 0.05 (of a live row norm) is where the loss's own rank-1 gain peaks.
    unit_r_scale: float = 0.0
    credit_energy_floor: float = 0.03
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


def birth_loop_kernel(
    max_lag: int, *, c: float = 0.5, b_s: float = 1.0, eta: float | None = None
) -> list[float]:
    """Impulse response `h` of a newborn unit's own loop: `grad R_new = (1 - c) sum_k h_k M_k p`.

    `M_k` is the lag-k input/output gradient cross-correlation. With
    `Z_next = c Z + (1 - c) tanh(v - b_s A)` and `A_next = (1 - eta) A + eta Z_next`, a unit
    whose state is identically zero has `G(t) = q(t) + c G(t+1) + eta D(t+1)` and
    `D(s) = -b_s (1 - c) G(s) + (1 - eta) D(s+1)`, i.e. (backward shift `z`)
    `h(z) = (1 - (1 - eta) z) / (1 - a z + b z^2)` with `a = 1 - eta + c - eta b_s (1 - c)`
    and `b = c (1 - eta)`. At birth (`c = 1/2`, `b_s = 1`, `eta = sigmoid(-1)`) the poles sit
    at radius ~0.6: the lag terms decay over ~10 steps and ring with a ~14-step period. Their
    sum is `1 / ((1 - c) (1 + b_s))`, so they add no DC gain: for slowly varying gradients
    `sum_k h_k M_k` is `M_0` plus zero-sum lobes.
    """
    c_f, b_f = float(c), float(b_s)
    e = (1.0 / (1.0 + math.e)) if eta is None else float(eta)
    a = 1.0 - e + c_f - e * b_f * (1.0 - c_f)
    b = c_f * (1.0 - e)
    h = [1.0, c_f - e * b_f * (1.0 - c_f)]
    while len(h) <= int(max_lag):
        h.append(a * h[-1] - b * h[-2])
    return h[: int(max_lag) + 1]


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

    @torch.no_grad()
    def observe_step(self, model: Any, train_ce: float) -> None:
        """Record step CE, unbiased Group-Fisher saliency `E[(sum w*g)^2]`, and gradient EMAs."""
        if math.isfinite(train_ce):
            self._interval_train_sum += float(train_ce)
            self._interval_train_count += 1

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
                unit_grad = unit_grad + r_grad.detach().float().norm(dim=0)
            if p_grad is not None:
                unit_grad = unit_grad + p_grad.detach().float().norm(dim=1)

            # Full In+Out Molchanov Group Fisher = (sum_{i in in(u) U out(u)} w_i * g_i)^2.
            # Including R and W_in removes first-order blindness for newborn units while Z is small.
            dot_u = torch.zeros(u_g, device=dev, dtype=torch.float32)
            if core.P.grad is not None:
                dot_u = dot_u + (
                    core.P.data[g_idx, :u_g, :].float() * core.P.grad[g_idx, :u_g, :].float()
                ).sum(dim=1)
            if core.W_out.grad is not None:
                dot_u = dot_u + (
                    core.W_out.data[g_idx, :u_g, :r_g].float()
                    * core.W_out.grad[g_idx, :u_g, :r_g].float()
                ).sum(dim=1)
            if core.R.grad is not None:
                dot_u = dot_u + (
                    core.R.data[g_idx, :, :u_g].float() * core.R.grad[g_idx, :, :u_g].float()
                ).sum(dim=0)
            if core.W_in.grad is not None:
                dot_u = dot_u + (
                    core.W_in.data[g_idx, :r_g, :u_g].float()
                    * core.W_in.grad[g_idx, :r_g, :u_g].float()
                ).sum(dim=0)
            fisher_u = dot_u.pow(2)

            dot_r = torch.zeros(r_g, device=dev, dtype=torch.float32)
            if core.W_in.grad is not None:
                dot_r = dot_r + (
                    core.W_in.data[g_idx, :r_g, :u_g].float()
                    * core.W_in.grad[g_idx, :r_g, :u_g].float()
                ).sum(dim=1)
            if core.W_out.grad is not None:
                dot_r = dot_r + (
                    core.W_out.data[g_idx, :u_g, :r_g].float()
                    * core.W_out.grad[g_idx, :u_g, :r_g].float()
                ).sum(dim=0)
            fisher_r = dot_r.pow(2)

            st = self.group_stats[g_idx]
            g_mean = float(unit_grad.mean().item())
            g_max = float(unit_grad.max().item())
            thresh = max(0.05 * g_mean, 1e-9)
            sat = float((unit_grad > thresh).float().mean().item())
            u_norm = (core.R.data[g_idx, :, :u_g].float().norm(dim=0) + 1e-12) * (
                core.P.data[g_idx, :u_g, :].float().norm(dim=1) + 1e-12
            )
            u_med = float(u_norm.median().item())
            util = float((u_norm > max(0.05 * u_med, 1e-8)).float().mean().item())

            if st.observations == 0:
                st.ema_grad_mean = g_mean
                st.ema_grad_max = g_max
                st.ema_saturation = sat
                st.ema_unit_util = util
                st.ema_unit_fisher = fisher_u.clone()
                st.ema_rank_fisher = fisher_r.clone()
            else:
                st.ema_grad_mean = beta * st.ema_grad_mean + (1.0 - beta) * g_mean
                st.ema_grad_max = beta * st.ema_grad_max + (1.0 - beta) * g_max
                st.ema_saturation = beta * st.ema_saturation + (1.0 - beta) * sat
                st.ema_unit_util = beta * st.ema_unit_util + (1.0 - beta) * util
                if st.ema_unit_fisher is None or st.ema_unit_fisher.shape[0] != u_g:
                    st.ema_unit_fisher = fisher_u.clone()
                else:
                    st.ema_unit_fisher.mul_(beta).add_(fisher_u, alpha=1.0 - beta)
                if st.ema_rank_fisher is None or st.ema_rank_fisher.shape[0] != r_g:
                    st.ema_rank_fisher = fisher_r.clone()
                else:
                    st.ema_rank_fisher.mul_(beta).add_(fisher_r, alpha=1.0 - beta)
            st.observations += 1

            dir_t: torch.Tensor | None = None
            if core.W_w.grad is not None:
                dir_t = (
                    core.W_w.grad[g_idx, : model.cfg.d_model, : model.cfg.d_model].detach().float()
                )
            elif p_grad is not None:
                dir_t = p_grad.T.detach().float()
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
            bg = model.expr_plane.expr_lm_head.weight.grad.detach().float()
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
    ) -> V7GrowthDecision:
        cfg = self.cfg
        self.last_val_loss = float(val_loss)
        self.last_cohort_verdicts = self._verify_cohorts(model, step)
        self._unlock_axes_on_val_shift(float(val_loss))
        interval_tr = (
            self._interval_train_sum / float(self._interval_train_count)
            if self._interval_train_count > 0
            else (float(fallback_train_ce) if fallback_train_ce is not None else float(val_loss))
        )
        self._interval_train_sum = 0.0
        self._interval_train_count = 0

        pressures, utils, cohs, bus_coh = self._compute_metrics()
        if self.cooldown_rem > 0:
            self.cooldown_rem -= 1
            return V7GrowthDecision(
                should_grow=False,
                reason=f"cooldown({self.cooldown_rem}_rem)",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
            )

        self.val_window.append(float(val_loss))
        self.train_window.append(float(interval_tr))
        if len(self.val_window) > cfg.window_size:
            self.val_window = self.val_window[-cfg.window_size :]
            self.train_window = self.train_window[-cfg.window_size :]

        if len(self.val_window) < cfg.window_size:
            return V7GrowthDecision(
                should_grow=False,
                reason=f"warmup_window({len(self.val_window)}/{cfg.window_size})",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
            )

        if cur_lr < cfg.min_lr_frac * max(peak_lr, 1e-12):
            return V7GrowthDecision(
                should_grow=False,
                reason="lr_below_floor",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=cohs,
                bus_coherence=bus_coh,
            )

        vw = compute_newey_west_slope_test(self.val_window, max_lag=cfg.nw_max_lag)
        tw = compute_newey_west_slope_test(self.train_window, max_lag=cfg.nw_max_lag)
        crit_t = bonferroni_critical_t(cfg.descend_t_thresh, cfg.n_test_axes)
        val_lcb = vw["slope"] - crit_t * vw["se_nw"]
        train_lcb = tw["slope"] - crit_t * tw["se_nw"]
        half = cfg.window_size // 2
        prev_h = sum(self.val_window[:half]) / float(half)
        rec_h = sum(self.val_window[half:]) / float(cfg.window_size - half)

        base_kw: dict[str, Any] = {
            "group_pressures": pressures,
            "group_utils": utils,
            "group_coherences": cohs,
            "bus_coherence": bus_coh,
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
        if vw["slope"] < -cfg.min_val_slope or (prev_h - rec_h) > cfg.min_val_slope * half:
            return V7GrowthDecision(should_grow=False, reason="val_still_descending", **base_kw)
        if val_lcb < -cfg.plateau_lcb_margin:
            return V7GrowthDecision(
                should_grow=False, reason="val_plateau_unconfirmed_nw", **base_kw
            )
        if tw["slope"] < -cfg.min_train_slope or train_lcb < -cfg.plateau_lcb_margin:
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
        ranked = sorted(range(core.n_groups), key=lambda g: pressures.get(g, 0.0), reverse=True)
        unit_deltas: dict[int, int] = {}
        for gi in ranked:
            pg = pressures.get(gi, 0.0)
            if pg <= cfg.pressure_threshold or core.u_counts[gi] >= u_cap:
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
                self.credit_birth_cap(gi),
            )
            unit_deltas[gi] = _quantize_units(
                raw_d,
                align=cfg.unit_align,
                lo=min(cfg.min_units_per_group, max_add),
                hi=max_add,
            )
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
            macro_dec = self._plan_macro_axis(model, base_kw)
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

    def _plan_macro_axis(self, model: Any, base_kw: dict[str, Any]) -> V7GrowthDecision | None:
        cfg = self.cfg
        candidates: list[tuple[int, int, str, int]] = []
        if (
            "expr_layer" not in self.axis_locked
            and len(model.expr_plane.expr_layers) < cfg.max_expr_layers
        ):
            candidates.append((len(model.expr_plane.expr_layers), 0, "expr_layer", 1))
        if (
            "serial_stage" not in self.axis_locked
            and len(model.serial_stages) < cfg.max_serial_stages
        ):
            candidates.append((len(model.serial_stages), 1, "serial_stage", 1))
        hd = int(model.cfg.head_dim)
        b_step = max(
            hd,
            (int(round(cfg.bus_dim_step * self.axis_stride_scales.get("bus_dim", 1.0))) // hd) * hd,
        )
        if "bus_dim" not in self.axis_locked and model.cfg.d_model + b_step <= cfg.max_d_model:
            n_heads = max(1, int(model.cfg.d_model) // max(1, hd))
            bus_tier = max(1 + self.axis_growth_counts.get("bus_dim", 0), n_heads - 6)
            candidates.append((bus_tier, 2, "bus_dim", b_step))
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
        if (
            "window" not in self.axis_locked
            and model.cfg.work_buffer_cap + cfg.window_step <= cfg.max_wb_cap
        ):
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="window",
                scalar_delta=cfg.window_step,
                **base_kw,
            )
        if (
            "evidence_head" not in self.axis_locked
            and len(model.cognitive.K_heads) < cfg.max_evidence_heads
        ):
            return V7GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="evidence_head",
                scalar_delta=1,
                **base_kw,
            )
        return None

    def get_credit_directions(
        self, model: Any, g_idx: int, max_rank: int
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Output-space birth directions for a group's new units, from the static credit matrix.

        `static_credit_mat` is the bypass gradient `grad W_w` laid out `[input, output]`.
        A newborn's state is identically zero, so `c = sigmoid(0) = 1/2` and its first-step
        input gradient is `grad R_new = (1 - c) (sum_k h_k M_k) @ p`: `M_0` is `grad W_w`,
        `M_k` the lag-k input/output gradient cross-correlation and `h` the newborn's own
        loop response (see `birth_loop_kernel`). The `M_0` energy is maximised by its right
        singular vectors.
        """
        right, _, meta = self.get_credit_pair(model, g_idx, max_rank)
        return right, meta

    def get_credit_pair(
        self, model: Any, g_idx: int, max_rank: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Both sides of the credit birth: right singular vectors for `P`, left ones for `R`.

        A newborn born at zero input stays inert: Adam integrates the coherent direction only
        to ~2% of a live unit's norm in 2,000 steps (the step vector is ~lr times the
        per-coordinate SNR). Installing `R` along the paired left singular vectors at the small
        scale the loss wants (about 5% of a live row, measured) makes the newborn the improving
        rank-1 map from step one.
        """
        meta: dict[str, Any] = {
            "credit_source": "none",
            "credit_rank": 0,
            "credit_energy_explained": 0.0,
        }
        if not (0 <= g_idx < len(self.group_stats)) or int(max_rank) <= 0:
            return None, None, dict(meta)
        c_mat = self.group_stats[g_idx].static_credit_mat
        d = int(model.cfg.d_model)
        if c_mat is None or c_mat.ndim != 2:
            return None, None, dict(meta)
        c_mat = c_mat.detach().float()
        d_a = int(c_mat.shape[0])
        if d_a <= 0 or d_a > d or int(c_mat.shape[1]) != d_a:
            return None, None, dict(meta)
        u, s, vh = torch.linalg.svd(c_mat, full_matrices=False)
        energy = s.pow(2)
        total = float(energy.sum().item())
        if total <= 1e-12 or s.numel() == 0:
            return None, None, dict(meta)
        coherent = int((s >= 0.1 * float(s[0].item())).sum().item())
        rank = min(int(max_rank), coherent)
        if rank <= 0:
            return None, None, dict(meta)
        dirs = vh.T[:, :rank]
        left = u[:, :rank]
        if d_a < d:
            # a device profile may run a narrower active band: a birth direction must sit in it
            dirs = torch.nn.functional.pad(dirs, (0, 0, 0, d - d_a))
            left = torch.nn.functional.pad(left, (0, 0, 0, d - d_a))
        return (
            dirs.detach().clone(),
            left.detach().clone(),
            {
                "credit_source": "w_w_grad",
                "credit_rank": rank,
                "credit_energy_explained": round(float(energy[:rank].sum().item()) / total, 4),
            },
        )

    @staticmethod
    @torch.no_grad()
    def live_unit_p_scale(model: Any, g_idx: int) -> float:
        """Median output-row norm of a group's live units: the scale a newborn should match."""
        core = model.event_core
        u_g = int(core.u_counts[g_idx])
        if u_g <= 0:
            return 1.0
        med = float(core.P.data[g_idx, :u_g, :].float().norm(dim=1).median().item())
        return med if math.isfinite(med) and med > 0.0 else 1.0

    def credit_birth_cap(self, g_idx: int) -> int:
        """How many credit-carrying newborns a group has, i.e. bound on one unit birth.

        A credit-born unit is worth less the further down the residual spectrum its direction
        sits (paired birth benchmark, step 37.8k: units 2-8 kept 17-45% of the first one's
        value, units 9-16 only ~11%, which is what a random direction is worth). So a birth
        is capped at the number of directions whose energy clears `credit_energy_floor` times
        the top one. Random births, no credit matrix or a zero floor mean no cap.
        """
        floor = float(self.cfg.credit_energy_floor)
        if (
            floor <= 0.0
            or not self.cfg.unit_credit_init
            or not (0 <= g_idx < len(self.group_stats))
        ):
            return 1 << 30
        c_mat = self.group_stats[g_idx].static_credit_mat
        if c_mat is None or c_mat.ndim != 2 or min(c_mat.shape) <= 0:
            return 1 << 30
        s = torch.linalg.svdvals(c_mat.detach().float())
        if float(s[0]) <= 1e-12:
            return 1 << 30
        return max(1, int((s.pow(2) >= floor * float(s[0]) ** 2).sum()))

    def protected_units(self, g_idx: int, step: int) -> list[int]:
        """Units too young (in optimizer steps) to be judged by the equal-prune."""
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

    def seed_cohorts_from_lineage(
        self, model: Any, lineage: Sequence[dict[str, Any]], *, step: int
    ) -> int:
        """Rebuild still-young cohorts after a resume: controller state is not persisted.

        A birth is addressable only while no prune has compacted the same axis of the same
        group since, so the scan stops at the first such prune.
        """
        horizon = int(self.cfg.cohort_verify_steps)
        if horizon <= 0:
            return 0
        core = model.event_core
        rev = list(lineage)[::-1]
        rebuilt = 0
        for gi, st in enumerate(self.group_stats):
            if gi >= core.n_groups or st.cohorts:
                continue
            n_units, n_ranks = int(core.u_counts[gi]), int(core.r_counts[gi])
            for kind, grow_op, prune_op, size in (
                ("unit", "grow_units_neutral", "prune_units_equal_standing", n_units),
                ("rank", "grow_rec_rank_neutral", "prune_rec_rank_equal_standing", n_ranks),
            ):
                for ev in rev:
                    op = str(ev.get("op", ""))
                    if op == prune_op and int(ev.get("group_idx", -1)) == gi:
                        break
                    if op != grow_op or int(ev.get("group_idx", -1)) != gi:
                        continue
                    born = int(ev.get("step", -1))
                    if born < 0 or int(step) - born >= horizon:
                        break
                    if kind == "unit":
                        lo, hi = size - int(ev.get("k_new", 0)), size
                    else:
                        lo = int(ev.get("before_rec_rank", -1))
                        hi = min(int(ev.get("after_rec_rank", -1)), size)
                    if 0 <= lo < hi:
                        st.cohorts.append({"kind": kind, "lo": lo, "hi": hi, "born_step": born})
                        rebuilt += 1
                    break
        return rebuilt

    def seed_micro_yield_from_lineage(self, lineage: Sequence[dict[str, Any]]) -> bool:
        """Carry the latest prune verdict across a resume (controller state is not persisted)."""
        prunes: list[dict[str, Any]] = []
        for ev in reversed(list(lineage)):
            op = str(ev.get("op", ""))
            if op.startswith("grow_"):
                break
            if op.startswith("prune_"):
                prunes.append(ev)
        for ev in prunes:
            if str(ev.get("op", "")) != "prune_units_equal_standing":
                continue
            gi = int(ev.get("group_idx", -1))
            if any(not str(u).startswith(f"g{gi}_u") for u in ev.get("removed_unit_ids", [])):
                self.micro_verification_failed = True
                return True
        return False

    def apply_growth_plan(
        self, model: Any, decision: V7GrowthDecision, *, seed: int = 41
    ) -> dict[str, Any]:
        before_params = model.count_parameters()
        events: list[dict[str, Any]] = []
        unit_birth: dict[str, Any] = {}
        if decision.axis == "units":
            for gi, k_new in sorted(decision.deltas.items()):
                if k_new <= 0:
                    continue
                left = None
                if self.cfg.unit_credit_init:
                    if float(self.cfg.unit_r_scale) > 0.0:
                        dirs, left, credit_meta = self.get_credit_pair(model, gi, max_rank=k_new)
                    else:
                        dirs, credit_meta = self.get_credit_directions(model, gi, max_rank=k_new)
                else:
                    dirs = None
                    credit_meta = {
                        "credit_source": "disabled",
                        "credit_rank": 0,
                        "credit_energy_explained": 0.0,
                    }
                p_scale = self.live_unit_p_scale(model, gi) if self.cfg.unit_p_scale_align else None
                events.append(
                    model.grow_units_neutral_(
                        gi,
                        k_new,
                        seed=seed + gi,
                        credit_directions=dirs,
                        p_scale=p_scale,
                        credit_left_directions=left,
                        r_scale=float(self.cfg.unit_r_scale),
                    )
                )
                unit_birth[str(gi)] = {
                    **credit_meta,
                    "p_scale": None if p_scale is None else round(float(p_scale), 4),
                    "birth_cap": self.credit_birth_cap(gi),
                    "r_scale": round(float(self.cfg.unit_r_scale), 5),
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
            events.append(model.grow_evidence_head_neutral_())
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
        return {
            "axis": decision.axis,
            "before_params": before_params,
            "after_params": model.count_parameters(),
            "events": events,
            "unit_birth": unit_birth,
            "topology": model.topology_summary(),
        }
