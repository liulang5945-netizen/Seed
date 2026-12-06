"""Demand-driven, noise-immune pressure-gated growth controller for Taiji v5.

Fixes two structural flaws of fixed-step single-eval growth triggers:
1. Noise-immune gating: replaces single-point `val_loss <= best - eps` checks with a
   multi-gate statistical detector requiring:
   - strict cooldown pause (history reset & zero accumulation during cooldown),
   - denoised OLS trend stagnation on both `val_loss` and interval-averaged `train_ce`
     (immune to single-eval variance and LR warm-restart recovery),
   - low residual eval noise (distinguishes genuine plateaus from high-LR jitter),
   - active unit absorption (newly grown neutral units must leave zero-norm before
     another growth is allowed).
2. Demand-driven per-group allocation: measures per-group gradient participation
   saturation, gradient SNR, and relative load directly from `V5EventGroup` backward
   gradients (`R.grad`, `P.grad`) and grows ONLY bottleneck groups by an adaptive
   unit count proportional to excess pressure (quantized to `unit_align`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from taiji.event_graph_v5 import TaijiEventGraphV5, V5EventGroup


@dataclass(frozen=True)
class PressureGrowthConfig:
    """Configuration for noise-immune, per-group demand-driven v5 growth."""

    window_size: int = 8
    cooldown_evals: int = 6
    min_lr_frac: float = 0.20
    # Statistical trend thresholds: if t-stat < -descend_t_thresh, curve is still descending
    descend_t_thresh: float = 1.0
    min_val_slope: float = 3e-4
    min_train_slope: float = 5e-4
    # Reject high-noise oscillation (residual std around linear fit)
    max_val_residual_std: float = 0.015
    # Per-group structural pressure & absorption thresholds
    ema_beta: float = 0.90
    min_unit_util: float = 0.85
    pressure_threshold: float = 0.55
    demand_gain: float = 0.12
    min_units_per_group: int = 4
    max_units_per_group: int = 32
    unit_align: int = 4
    max_params: int = 36_000_000


@dataclass
class GroupPressureStats:
    """Running EMA telemetry for a single `V5EventGroup`."""

    ema_grad_mean: float = 0.0
    ema_grad_sq: float = 0.0
    ema_saturation: float = 0.0
    ema_unit_util: float = 1.0
    observations: int = 0
    ema_unit_saliency: torch.Tensor | None = None
    effective_demand_scale: float = 1.0
    last_grown_count: int = 0

    def reset_for_growth(self, k_new: int = 0) -> None:
        self.ema_grad_mean = 0.0
        self.ema_grad_sq = 0.0
        self.ema_saturation = 0.0
        self.ema_unit_util = 0.0
        self.observations = 0
        self.last_grown_count = int(k_new)
        if self.ema_unit_saliency is not None and k_new > 0:
            zeros = torch.zeros(
                k_new,
                device=self.ema_unit_saliency.device,
                dtype=self.ema_unit_saliency.dtype,
            )
            self.ema_unit_saliency = torch.cat([self.ema_unit_saliency, zeros], dim=0)


@dataclass
class GrowthDecision:
    """Structured outcome of a pressure-growth evaluation."""

    should_grow: bool
    reason: str
    deltas: dict[int, int] = field(default_factory=dict)
    group_pressures: dict[int, float] = field(default_factory=dict)
    group_utils: dict[int, float] = field(default_factory=dict)
    val_slope: float = 0.0
    val_t_stat: float = 0.0
    val_residual_std: float = 0.0
    train_slope: float = 0.0
    train_t_stat: float = 0.0


def _ols_slope_stats(values: list[float]) -> tuple[float, float, float]:
    """Return `(slope, t_stat, residual_std)` for an evenly spaced sequence."""
    n = len(values)
    if n < 3:
        return 0.0, 0.0, 0.0
    x_mean = 0.5 * (n - 1)
    y_mean = sum(values) / float(n)
    s_xx = 0.0
    s_xy = 0.0
    for i, y in enumerate(values):
        dx = i - x_mean
        s_xx += dx * dx
        s_xy += dx * (y - y_mean)
    slope = s_xy / max(s_xx, 1e-12)
    intercept = y_mean - slope * x_mean
    rss = 0.0
    for i, y in enumerate(values):
        pred = intercept + slope * i
        err = y - pred
        rss += err * err
    dof = max(1, n - 2)
    res_var = rss / float(dof)
    res_std = math.sqrt(max(0.0, res_var))
    se_slope = math.sqrt(max(0.0, res_var / max(s_xx, 1e-12)))
    if se_slope <= 1e-12:
        t_stat = 0.0 if abs(slope) <= 1e-12 else (1e6 if slope > 0.0 else -1e6)
    else:
        t_stat = slope / se_slope
    return slope, t_stat, res_std


def _quantize_units(raw: float, *, align: int, lo: int, hi: int) -> int:
    """Quantize a positive unit demand to a multiple of `align` within `[lo, hi]`."""
    step = max(1, align)
    snapped = int(round(raw / float(step))) * step
    snapped = max(lo, min(hi, snapped))
    if snapped % step != 0:
        snapped = max(step, (snapped // step) * step)
    return snapped


def _estimate_unit_growth_params(grp: V5EventGroup, k_new: int) -> int:
    """Exact parameter delta added to `V5EventGroup` when growing by `k_new` units."""
    if k_new <= 0:
        return 0
    x_dim = int(grp.R.shape[1])
    d_model = int(grp.d_model)
    rec_rank = int(grp.rec_rank)
    # R(k, x_dim) + W_in(k, rec_rank) + W_out(rec_rank, k) + P(d_model, k)
    # + C_proj(k, x_dim) + M_z(k, 5*d_model) + 5 scalar-per-unit vectors
    per_unit = 2 * x_dim + 2 * rec_rank + 6 * d_model + 5
    return per_unit * k_new


class V5PressureGrowthController:
    """Stateful controller for noise-immune, demand-driven v5 unit growth."""

    def __init__(self, n_groups: int, cfg: PressureGrowthConfig | None = None) -> None:
        self.cfg = cfg or PressureGrowthConfig()
        self.n_groups = int(n_groups)
        self.group_stats: list[GroupPressureStats] = [GroupPressureStats() for _ in range(n_groups)]
        self.val_window: list[float] = []
        self.train_window: list[float] = []
        self._interval_train_sum: float = 0.0
        self._interval_train_count: int = 0
        self.cooldown_rem: int = 0
        self.total_growth_events: int = 0

    @torch.no_grad()
    def observe_step(self, model: TaijiEventGraphV5, train_ce: float) -> None:
        """Record step training CE and per-group gradient/utilization signals (post-backward)."""
        if math.isfinite(train_ce):
            self._interval_train_sum += float(train_ce)
            self._interval_train_count += 1

        beta = self.cfg.ema_beta
        for g_idx in range(min(self.n_groups, len(model.groups))):
            grp = cast(V5EventGroup, model.groups[g_idx])
            r_grad = grp.R.grad
            p_grad = grp.P.grad
            if r_grad is None and p_grad is None:
                continue

            u_g = int(grp.u_g)
            unit_grad = torch.zeros(u_g, device=grp.R.device, dtype=torch.float32)
            if r_grad is not None:
                unit_grad = unit_grad + r_grad.detach().float().norm(dim=1)
            if p_grad is not None:
                unit_grad = unit_grad + p_grad.detach().float().norm(dim=0)

            # Equal-standing first-order Taylor loss saliency |w * dL/dw| per unit (no old/new norm bias)
            unit_sal = torch.zeros(u_g, device=grp.R.device, dtype=torch.float32)
            if grp.R.grad is not None:
                unit_sal = unit_sal + (
                    grp.R.detach().float() * grp.R.grad.detach().float()
                ).abs().sum(dim=1)
            if grp.W_in.grad is not None:
                unit_sal = unit_sal + (
                    grp.W_in.detach().float() * grp.W_in.grad.detach().float()
                ).abs().sum(dim=1)
            if grp.P.grad is not None:
                unit_sal = unit_sal + (
                    grp.P.detach().float() * grp.P.grad.detach().float()
                ).abs().sum(dim=0)
            if grp.W_out.grad is not None:
                unit_sal = unit_sal + (
                    grp.W_out.detach().float() * grp.W_out.grad.detach().float()
                ).abs().sum(dim=0)

            grad_energy = unit_grad.pow(2)
            total_energy = float(grad_energy.sum().item())
            if total_energy > 1e-18:
                probs = grad_energy / total_energy
                eff_units = 1.0 / max(float(probs.pow(2).sum().item()), 1e-12)
                sat = min(1.0, max(0.0, eff_units / max(1.0, float(u_g))))
            else:
                sat = 0.0

            # Unit absorption / utilization from input projection norms (newly born units start at 0)
            w_norm = grp.R.detach().float().norm(dim=1) + grp.W_in.detach().float().norm(dim=1)
            med_w = float(torch.median(w_norm).item())
            if med_w > 1e-8:
                active_frac = float((w_norm > 0.15 * med_w).float().mean().item())
            else:
                active_frac = 0.0

            g_mean = float(unit_grad.mean().item())
            st = self.group_stats[g_idx]
            if st.observations == 0 or st.ema_unit_saliency is None:
                st.ema_grad_mean = g_mean
                st.ema_grad_sq = g_mean * g_mean
                st.ema_saturation = sat
                st.ema_unit_util = active_frac
                st.ema_unit_saliency = unit_sal.clone()
            else:
                if st.ema_unit_saliency.shape[0] < u_g:
                    pad = torch.zeros(
                        u_g - st.ema_unit_saliency.shape[0],
                        device=unit_sal.device,
                        dtype=unit_sal.dtype,
                    )
                    st.ema_unit_saliency = torch.cat([st.ema_unit_saliency, pad], dim=0)
                elif st.ema_unit_saliency.shape[0] > u_g:
                    st.ema_unit_saliency = st.ema_unit_saliency[:u_g]
                st.ema_grad_mean = beta * st.ema_grad_mean + (1.0 - beta) * g_mean
                st.ema_grad_sq = beta * st.ema_grad_sq + (1.0 - beta) * (g_mean * g_mean)
                st.ema_saturation = beta * st.ema_saturation + (1.0 - beta) * sat
                st.ema_unit_util = beta * st.ema_unit_util + (1.0 - beta) * active_frac
                st.ema_unit_saliency = beta * st.ema_unit_saliency + (1.0 - beta) * unit_sal
            st.observations += 1

    @torch.no_grad()
    def get_unit_saliency_scores(
        self, model: TaijiEventGraphV5, g_idx: int
    ) -> tuple[torch.Tensor, str]:
        """Return equal-standing per-unit scores (`taylor_ema` if observed, else weight-norm fallback)."""
        grp = cast(V5EventGroup, model.groups[g_idx])
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            if (
                st.ema_unit_saliency is not None
                and st.ema_unit_saliency.shape[0] == grp.u_g
                and float(st.ema_unit_saliency.max().item()) > 1e-12
            ):
                return st.ema_unit_saliency.detach().clone(), "taylor_ema"
        w_in = grp.R.detach().float().norm(dim=1) + grp.W_in.detach().float().norm(dim=1)
        w_out = grp.P.detach().float().norm(dim=0) + grp.W_out.detach().float().norm(dim=0)
        return cast(torch.Tensor, w_in * w_out), "weight_norm_fallback"

    def record_prune_feedback(
        self,
        keep_indices_by_group: dict[int, list[int]],
        removed_by_group: dict[int, int],
    ) -> dict[int, float]:
        """Dampen future growth demand when pruned units exceed recent births; recover cleanly otherwise."""
        scales: dict[int, float] = {}
        high_churn = False
        for g_idx, st in enumerate(self.group_stats):
            keep = keep_indices_by_group.get(g_idx)
            if keep is not None and len(keep) > 0 and st.ema_unit_saliency is not None:
                kt = torch.tensor(keep, device=st.ema_unit_saliency.device, dtype=torch.long)
                if int(kt.max().item()) < st.ema_unit_saliency.shape[0]:
                    st.ema_unit_saliency = st.ema_unit_saliency.index_select(0, kt).clone()
            removed = int(removed_by_group.get(g_idx, 0))
            if st.last_grown_count > 0:
                churn = min(1.0, float(removed) / float(max(1, st.last_grown_count)))
                if churn >= 0.5:
                    st.effective_demand_scale = max(
                        0.25, st.effective_demand_scale * (1.0 - 0.4 * churn)
                    )
                    high_churn = True
                elif removed == 0:
                    st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.25)
                st.last_grown_count = 0
            elif removed == 0:
                st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.15)
            scales[g_idx] = st.effective_demand_scale
        if high_churn:
            self.cooldown_rem = max(self.cooldown_rem, self.cfg.cooldown_evals)
        return scales

    def _compute_group_pressures(self) -> tuple[dict[int, float], dict[int, float]]:
        """Compute normalized structural pressure score and unit utilization per group."""
        pressures: dict[int, float] = {}
        utils: dict[int, float] = {}
        means = [st.ema_grad_mean for st in self.group_stats if st.observations > 0]
        global_mean = (sum(means) / float(len(means))) if means else 0.0

        for g_idx, st in enumerate(self.group_stats):
            utils[g_idx] = st.ema_unit_util
            if st.observations < 3 or st.ema_unit_util < self.cfg.min_unit_util:
                pressures[g_idx] = 0.0
                continue
            var = max(0.0, st.ema_grad_sq - st.ema_grad_mean * st.ema_grad_mean)
            std = math.sqrt(var)
            # Signal-to-noise ratio of gradient load in [0, 1):
            # steady capacity load -> high SNR; noisy LR oscillation -> low SNR
            snr = st.ema_grad_mean / (st.ema_grad_mean + std + 1e-12)
            rel_load = st.ema_grad_mean / max(global_mean, 1e-12) if global_mean > 1e-12 else 1.0
            rel_factor = min(1.5, max(0.5, rel_load))
            # Pressure combines participation saturation, gradient consistency (SNR), and relative load
            score = st.ema_saturation * (0.5 + 0.5 * snr) * rel_factor
            pressures[g_idx] = float(score)
        return pressures, utils

    def evaluate_and_plan(
        self,
        model: TaijiEventGraphV5,
        *,
        val_loss: float,
        cur_lr: float,
        peak_lr: float,
        fallback_train_ce: float | None = None,
    ) -> GrowthDecision:
        """Evaluate all noise-immune gates and return a per-group demand-driven growth plan."""
        cfg = self.cfg
        if self._interval_train_count > 0:
            interval_train = self._interval_train_sum / float(self._interval_train_count)
        else:
            interval_train = float(fallback_train_ce) if fallback_train_ce is not None else val_loss
        self._interval_train_sum = 0.0
        self._interval_train_count = 0

        pressures, utils = self._compute_group_pressures()

        # Gate 1: Strict cooldown pause (do NOT accumulate stagnation history during cooldown)
        if self.cooldown_rem > 0:
            self.cooldown_rem -= 1
            return GrowthDecision(
                should_grow=False,
                reason=f"cooldown({self.cooldown_rem}_rem)",
                group_pressures=pressures,
                group_utils=utils,
            )

        self.val_window.append(float(val_loss))
        self.train_window.append(float(interval_train))
        if len(self.val_window) > cfg.window_size:
            self.val_window = self.val_window[-cfg.window_size :]
            self.train_window = self.train_window[-cfg.window_size :]

        if len(self.val_window) < cfg.window_size:
            return GrowthDecision(
                should_grow=False,
                reason=f"warmup_window({len(self.val_window)}/{cfg.window_size})",
                group_pressures=pressures,
                group_utils=utils,
            )

        # Gate 2: Active LR floor
        if cur_lr < cfg.min_lr_frac * max(peak_lr, 1e-12):
            return GrowthDecision(
                should_grow=False,
                reason="lr_below_floor",
                group_pressures=pressures,
                group_utils=utils,
            )

        # Gate 3: Denoised OLS trend + residual noise check on val_loss
        val_slope, val_t, val_res_std = _ols_slope_stats(self.val_window)
        train_slope, train_t, _ = _ols_slope_stats(self.train_window)

        base_kw: dict[str, Any] = {
            "group_pressures": pressures,
            "group_utils": utils,
            "val_slope": val_slope,
            "val_t_stat": val_t,
            "val_residual_std": val_res_std,
            "train_slope": train_slope,
            "train_t_stat": train_t,
        }

        if val_res_std > cfg.max_val_residual_std:
            return GrowthDecision(should_grow=False, reason="val_noise_too_high", **base_kw)

        # If val is still meaningfully descending (including warm-restart recovery), NEVER grow
        half = cfg.window_size // 2
        prev_half_mean = sum(self.val_window[:half]) / float(half)
        recent_half_mean = sum(self.val_window[half:]) / float(cfg.window_size - half)
        if (
            val_t < -cfg.descend_t_thresh
            or val_slope < -cfg.min_val_slope
            or (prev_half_mean - recent_half_mean) > cfg.min_val_slope * half
        ):
            return GrowthDecision(should_grow=False, reason="val_still_descending", **base_kw)

        # Gate 4: Train CE must also be plateaued (otherwise model is still fitting, not capacity-bound)
        if train_t < -cfg.descend_t_thresh or train_slope < -cfg.min_train_slope:
            return GrowthDecision(should_grow=False, reason="train_still_descending", **base_kw)

        # Gate 5: Per-group demand-driven allocation within parameter budget
        cur_params = model.count_parameters()
        rem_params = cfg.max_params - cur_params
        if rem_params <= 0:
            return GrowthDecision(should_grow=False, reason="param_budget_reached", **base_kw)

        # Sort groups by pressure descending so highest-pressure bottleneck gets budget first
        ranked_groups = sorted(
            range(min(self.n_groups, len(model.groups))),
            key=lambda g: pressures.get(g, 0.0),
            reverse=True,
        )
        deltas: dict[int, int] = {}
        for g_idx in ranked_groups:
            p_g = pressures.get(g_idx, 0.0)
            if p_g <= cfg.pressure_threshold:
                continue
            grp = cast(V5EventGroup, model.groups[g_idx])
            excess = (p_g - cfg.pressure_threshold) / max(cfg.pressure_threshold, 1e-6)
            demand_scale = (
                self.group_stats[g_idx].effective_demand_scale
                if 0 <= g_idx < len(self.group_stats)
                else 1.0
            )
            raw_delta = float(grp.u_g) * cfg.demand_gain * excess * demand_scale
            k_new = _quantize_units(
                raw_delta,
                align=cfg.unit_align,
                lo=cfg.min_units_per_group,
                hi=cfg.max_units_per_group,
            )
            # Shrink to fit remaining parameter budget if needed
            while k_new >= cfg.min_units_per_group:
                est_cost = _estimate_unit_growth_params(grp, k_new)
                if est_cost <= rem_params:
                    deltas[g_idx] = k_new
                    rem_params -= est_cost
                    break
                k_new -= max(1, cfg.unit_align)

        if not deltas:
            return GrowthDecision(should_grow=False, reason="no_bottleneck_group", **base_kw)

        return GrowthDecision(
            should_grow=True,
            reason="pressure_plateau_confirmed",
            deltas=deltas,
            **base_kw,
        )

    def record_growth_applied(self, deltas: dict[int, int]) -> None:
        """Reset stagnation history, start cooldown, and reset grown groups' absorption stats."""
        self.val_window.clear()
        self.train_window.clear()
        self.cooldown_rem = self.cfg.cooldown_evals
        self.total_growth_events += 1
        for g_idx, k_new in deltas.items():
            if 0 <= g_idx < len(self.group_stats):
                self.group_stats[g_idx].reset_for_growth(int(k_new))
