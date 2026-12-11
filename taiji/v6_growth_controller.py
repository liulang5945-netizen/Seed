"""Hierarchical, noise-immune 5-axis natural growth & equal-standing pruning controller for Taiji v6.

Supports coordinated growth & pruning across:
  1. `units` (`u_g`)        — per-group stateful units with SVD credit directions
  2. `rec_rank` (`r_g`)     — per-group low-rank recurrent bottleneck
  3. `bus_dim` (`d_model`)  — global additive event bus width (unlocks lower axes upon widening)
  4. `serial_stage` / `expr_layer` — serial event & expression SwiGLU depth
  5. `window` / `evidence_head`    — causal working-buffer horizon & ridge memory capacity

Filters out zero-mean corpus entropy noise via interleaved even/odd directional cosine
coherence (per-group `W_proj` + global `expr_lm_head`) and prevents stalled runaway expansion
via per-group & per-axis circuit breakers with automatic distribution-shift unlock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from taiji.event_graph_v5 import V5_OPTION_KINDS
from taiji.event_graph_v6 import TaijiEventGraphV6, V6EventGroup, V6SerialResidualBlock
from taiji.v5_pressure_growth import _ols_slope_stats, _quantize_units


@dataclass(frozen=True)
class V6GrowthConfig:
    """Configuration for noise-immune 5-axis natural growth in Taiji v6."""

    window_size: int = 8
    cooldown_evals: int = 6
    min_lr_frac: float = 0.20
    descend_t_thresh: float = 1.0
    min_val_slope: float = 3e-4
    min_train_slope: float = 5e-4
    max_val_residual_std: float = 0.015
    ema_beta: float = 0.90
    static_coh_ema_beta: float = 0.5
    min_unit_util: float = 0.85
    pressure_threshold: float = 0.45
    demand_gain: float = 0.12
    min_grad_coherence: float = 0.15
    min_post_growth_gain: float = 5e-4
    max_consecutive_ineffective_growths: int = 2
    unlock_val_shift: float = 0.05

    # Axis 1: units
    min_units_per_group: int = 4
    max_units_per_group_delta: int = 16
    max_units_cap: int = 1024
    unit_align: int = 4

    # Axis 2: rec_rank
    rec_rank_step: int = 8
    max_rec_rank: int = 256
    max_rec_rank_ratio: float = 0.75

    # Axis 3 / 4: serial depth & global bus_dim (d_model)
    bus_dim_step: int = 16
    max_d_model: int = 768

    # Axis 4: serial depth
    max_serial_stages: int = 8
    max_expr_layers: int = 6

    # Axis 5: working window & evidence memory heads
    window_step: int = 64
    max_wb_cap: int = 512
    max_evidence_heads: int = 8

    # Global ceiling
    max_params: int = 48_000_000


@dataclass
class V6GroupStats:
    """Running EMA telemetry for a single `V6EventGroup`."""

    ema_grad_mean: float = 0.0
    ema_saturation: float = 0.0
    ema_unit_util: float = 1.0
    observations: int = 0
    ema_unit_saliency: torch.Tensor | None = None
    ema_rank_saliency: torch.Tensor | None = None
    effective_demand_scale: float = 1.0
    last_grown_count: int = 0
    ema_dir_even: torch.Tensor | None = None
    ema_dir_odd: torch.Tensor | None = None
    dir_obs: int = 0
    dir_source: str = ""
    static_coh: float | None = None
    static_obs: int = 0
    static_dir_source: str = ""
    static_credit_mat: torch.Tensor | None = None
    consecutive_ineffective_units: int = 0
    units_locked: bool = False
    units_lock_reason: str = ""
    consecutive_ineffective_rank: int = 0
    rank_locked: bool = False
    rank_lock_reason: str = ""

    def reset_for_unit_growth(self, k_new: int = 0) -> None:
        self.ema_grad_mean = 0.0
        self.ema_saturation = 0.0
        self.ema_unit_util = 0.0
        self.observations = 0
        self.last_grown_count = int(k_new)
        self.ema_dir_even = None
        self.ema_dir_odd = None
        self.dir_obs = 0
        self.dir_source = ""
        self.static_coh = None
        self.static_obs = 0
        self.static_dir_source = ""
        self.static_credit_mat = None
        if self.ema_unit_saliency is not None and k_new > 0:
            zeros = torch.zeros(
                k_new, device=self.ema_unit_saliency.device, dtype=self.ema_unit_saliency.dtype
            )
            self.ema_unit_saliency = torch.cat([self.ema_unit_saliency, zeros], dim=0)

    def reset_for_rank_growth(self, k_rank: int = 0) -> None:
        self.ema_grad_mean = 0.0
        self.observations = 0
        self.ema_dir_even = None
        self.ema_dir_odd = None
        self.dir_obs = 0
        self.dir_source = ""
        self.static_coh = None
        self.static_obs = 0
        self.static_dir_source = ""
        self.static_credit_mat = None
        if self.ema_rank_saliency is not None and k_rank > 0:
            zeros = torch.zeros(
                k_rank, device=self.ema_rank_saliency.device, dtype=self.ema_rank_saliency.dtype
            )
            self.ema_rank_saliency = torch.cat([self.ema_rank_saliency, zeros], dim=0)


@dataclass
class V6GrowthDecision:
    """Structured outcome of a 5-axis growth evaluation."""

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
    val_t_stat: float = 0.0
    val_residual_std: float = 0.0
    train_slope: float = 0.0
    train_t_stat: float = 0.0


def _estimate_v6_unit_params(grp: V6EventGroup, k_new: int) -> int:
    """Exact parameter delta for growing `V6EventGroup` by `k_new` units."""
    if k_new <= 0:
        return 0
    per_unit = 4 * int(grp.d_model) + 2 * int(grp.rec_rank) + 5
    return per_unit * int(k_new)


def _estimate_v6_rank_params(grp: V6EventGroup, k_rank: int) -> int:
    if k_rank <= 0:
        return 0
    return 2 * int(grp.u_g) * int(k_rank)


def _estimate_v6_serial_params(model: TaijiEventGraphV6) -> int:
    d = int(model.cfg.d_model)
    h_dim = max(d, int(round(d * float(model.cfg.serial_hidden_mult))))
    return 3 * d * h_dim


def _estimate_v6_bus_params(model: TaijiEventGraphV6, k_dim: int) -> int:
    """Accurate parameter delta for expanding `d_model` by `k_dim` across all V6 organs."""
    if k_dim <= 0:
        return 0
    d_old = int(model.cfg.d_model)
    d_new = d_old + int(k_dim)
    delta_sq = d_new * d_new - d_old * d_old
    grps = [cast(V6EventGroup, g) for g in model.groups]
    total = 0
    # Text organ (to_event out) + expr_byte_emb + expr_lm_head + expr_gru (w_ih, w_hh, b_ih, b_hh)
    total += model.text_organ.byte_emb_dim * k_dim + k_dim
    total += (model.cfg.vocab_size * 2) * k_dim
    total += 6 * delta_sq + 6 * k_dim
    # Readout + wb + expr_ctx
    total += 3 * delta_sq + 2 * k_dim  # readout_q_h, readout_q_g, readout_v, readout_res
    total += 7 * delta_sq  # wb_*
    total += 6 * delta_sq  # expr_ctx_*
    # Serial & expr layers
    for blk in [*model.serial_stages, *model.expr_layers]:
        sb = cast(V6SerialResidualBlock, blk)
        total += 3 * sb.hidden_dim * k_dim
    for _ in model.residual_groups:
        total += 3 * delta_sq + 2 * k_dim
    # Groups (19 dxd squares + W_init_work + work_gru + unit projections)
    for grp in grps:
        total += 20 * delta_sq + (model.cfg.p_drives + 3) * k_dim
        total += 6 * delta_sq + 6 * k_dim  # work GRU
        total += 4 * grp.u_g * k_dim + k_dim  # R, C_proj, M_z, P, gamma_h_raw
    # Object binder + evidence memory + policy + world heads
    total += 5 * delta_sq + model.n_obj_slots * k_dim + 6 * delta_sq + 6 * k_dim
    n_ev = len(model.K_heads)
    total += delta_sq + k_dim + n_ev * (2 * model.cfg.mem_k + 2 * model.cfg.mem_v + 2) * k_dim
    total += 2 * delta_sq + k_dim
    total += 11 * delta_sq + (model.cfg.p_drives + 3 + 2 + len(V5_OPTION_KINDS) + 12) * k_dim
    total += len(model.world_in_h) * (5 * delta_sq + 10 * k_dim)
    return int(total)


def _cosine_even_odd(even: torch.Tensor | None, odd: torch.Tensor | None, obs: int) -> float:
    if even is None or odd is None or obs < 2 or even.shape != odd.shape:
        return 0.0
    e_norm = float(even.norm().item())
    o_norm = float(odd.norm().item())
    denom = e_norm * o_norm
    if denom <= 1e-18:
        return 0.0
    dot = float((even * odd).sum().item())
    return max(-1.0, min(1.0, dot / denom))


class V6MultiAxisGrowthController:
    """Demand-driven, noise-immune 5-axis growth & equal-standing pruning controller."""

    def __init__(self, n_groups: int, cfg: V6GrowthConfig | None = None) -> None:
        self.cfg = cfg or V6GrowthConfig()
        self.n_groups = int(n_groups)
        self.group_stats: list[V6GroupStats] = [V6GroupStats() for _ in range(n_groups)]
        self.val_window: list[float] = []
        self.train_window: list[float] = []
        self._interval_train_sum: float = 0.0
        self._interval_train_count: int = 0
        self.cooldown_rem: int = 0
        self.total_growth_events: int = 0

        # Global bus directional EMA (for bus_dim / depth / window escalation)
        self.bus_dir_even: torch.Tensor | None = None
        self.bus_dir_odd: torch.Tensor | None = None
        self.bus_dir_obs: int = 0
        self.bus_dir_source: str = ""
        self.bus_static_coh: float | None = None
        self.bus_static_obs: int = 0

        # Post-growth accountability across axes
        self.last_grown_axis: str = "none"
        self.last_grown_groups: list[int] = []
        self.last_growth_val_loss: float | None = None
        self.pending_growth_eval: bool = False
        self.axis_ineffective: dict[str, int] = {}
        self.axis_locked: dict[str, str] = {}
        self.axis_stride_scales: dict[str, float] = {}

    def has_static_probe(self) -> bool:
        return any(st.static_obs > 0 for st in self.group_stats) or self.bus_static_obs > 0

    @torch.no_grad()
    def observe_static_probe(
        self,
        group_half_a: dict[int, tuple[torch.Tensor, str]],
        group_half_b: dict[int, tuple[torch.Tensor, str]],
        bus_half_a: torch.Tensor | None = None,
        bus_half_b: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Record fixed-weight split-half gradient coherence without optimizer step noise."""
        beta_s = float(self.cfg.static_coh_ema_beta)
        group_cohs: dict[int, float] = {}
        for g_idx in sorted(set(group_half_a.keys()) & set(group_half_b.keys())):
            if g_idx < 0 or g_idx >= len(self.group_stats):
                continue
            ga, src_a = group_half_a[g_idx]
            gb, src_b = group_half_b[g_idx]
            if ga.shape != gb.shape or src_a != src_b:
                continue
            raw_coh = _cosine_even_odd(ga, gb, 2)
            st = self.group_stats[g_idx]
            if st.static_obs == 0 or st.static_coh is None or st.static_dir_source != src_a:
                st.static_coh = raw_coh
                st.static_obs = 1
            else:
                st.static_coh = beta_s * st.static_coh + (1.0 - beta_s) * raw_coh
                st.static_obs += 1
            st.static_dir_source = src_a
            st.static_credit_mat = (0.5 * (ga.detach().float() + gb.detach().float())).clone()
            group_cohs[g_idx] = float(st.static_coh)

        if (
            bus_half_a is not None
            and bus_half_b is not None
            and bus_half_a.shape == bus_half_b.shape
        ):
            raw_bus_coh = _cosine_even_odd(bus_half_a, bus_half_b, 2)
            if self.bus_static_obs == 0 or self.bus_static_coh is None:
                self.bus_static_coh = raw_bus_coh
                self.bus_static_obs = 1
            else:
                self.bus_static_coh = beta_s * self.bus_static_coh + (1.0 - beta_s) * raw_bus_coh
                self.bus_static_obs += 1

        return {
            "group_coherences": group_cohs,
            "bus_coherence": float(self.bus_static_coh) if self.bus_static_coh is not None else 0.0,
        }

    @torch.no_grad()
    def observe_step(self, model: TaijiEventGraphV6, train_ce: float) -> None:
        """Record step training CE, Taylor unit/rank saliency, and even/odd gradient EMAs."""
        if math.isfinite(train_ce):
            self._interval_train_sum += float(train_ce)
            self._interval_train_count += 1

        beta = self.cfg.ema_beta
        for g_idx in range(min(self.n_groups, len(model.groups))):
            grp = cast(V6EventGroup, model.groups[g_idx])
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

            # Equal-standing Taylor unit saliency |w * dL/dw|
            unit_sal = torch.zeros(u_g, device=grp.R.device, dtype=torch.float32)
            if grp.R.grad is not None:
                unit_sal = unit_sal + (
                    grp.R.detach().float() * grp.R.grad.detach().float()
                ).abs().sum(dim=1)
            if grp.C_proj.grad is not None:
                unit_sal = unit_sal + (
                    grp.C_proj.detach().float() * grp.C_proj.grad.detach().float()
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

            # Equal-standing Taylor rank saliency |w * dL/dw| per latent rank channel
            rank_sal = torch.zeros(grp.rec_rank, device=grp.W_in.device, dtype=torch.float32)
            if grp.W_in.grad is not None:
                rank_sal = rank_sal + (
                    grp.W_in.detach().float() * grp.W_in.grad.detach().float()
                ).abs().sum(dim=0)
            if grp.W_out.grad is not None:
                rank_sal = rank_sal + (
                    grp.W_out.detach().float() * grp.W_out.grad.detach().float()
                ).abs().sum(dim=1)

            grad_energy = unit_grad.pow(2)
            total_energy = float(grad_energy.sum().item())
            if total_energy > 1e-18:
                probs = grad_energy / total_energy
                eff_units = 1.0 / max(float(probs.pow(2).sum().item()), 1e-12)
                sat = min(1.0, max(0.0, eff_units / max(1.0, float(u_g))))
            else:
                sat = 0.0

            w_norm = grp.R.detach().float().norm(dim=1) + grp.W_in.detach().float().norm(dim=1)
            med_w = float(torch.median(w_norm).item())
            active_frac = (
                float((w_norm > 0.15 * med_w).float().mean().item()) if med_w > 1e-8 else 0.0
            )

            g_mean = float(unit_grad.mean().item())
            st = self.group_stats[g_idx]
            if st.observations == 0 or st.ema_unit_saliency is None:
                st.ema_grad_mean = g_mean
                st.ema_saturation = sat
                st.ema_unit_util = active_frac
                st.ema_unit_saliency = unit_sal.clone()
                st.ema_rank_saliency = rank_sal.clone()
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
                if st.ema_rank_saliency is None or st.ema_rank_saliency.shape[0] != grp.rec_rank:
                    st.ema_rank_saliency = rank_sal.clone()
                else:
                    st.ema_rank_saliency = beta * st.ema_rank_saliency + (1.0 - beta) * rank_sal
                st.ema_grad_mean = beta * st.ema_grad_mean + (1.0 - beta) * g_mean
                st.ema_saturation = beta * st.ema_saturation + (1.0 - beta) * sat
                st.ema_unit_util = beta * st.ema_unit_util + (1.0 - beta) * active_frac
                st.ema_unit_saliency = beta * st.ema_unit_saliency + (1.0 - beta) * unit_sal

            # Group signed directional EMA (`W_proj` primary, fallback `P` / `R`)
            w_proj_g = grp.W_proj.weight.grad
            if w_proj_g is not None:
                dir_g = w_proj_g.detach().float()
                dir_src = "w_proj"
            elif p_grad is not None:
                dir_g = p_grad.detach().float()
                dir_src = "p_grad"
            else:
                assert r_grad is not None
                dir_g = r_grad.detach().float()
                dir_src = "r_grad"

            shape_mismatch = (
                st.ema_dir_even is None
                or st.ema_dir_even.shape != dir_g.shape
                or st.ema_dir_even.device != dir_g.device
            )
            if st.observations == 0 or st.dir_source != dir_src or shape_mismatch:
                st.ema_dir_even = dir_g.clone()
                st.ema_dir_odd = None
                st.dir_obs = 1
                st.dir_source = dir_src
            else:
                if st.dir_obs % 2 == 0:
                    assert st.ema_dir_even is not None
                    st.ema_dir_even.mul_(beta).add_(dir_g, alpha=1.0 - beta)
                elif st.ema_dir_odd is None:
                    st.ema_dir_odd = dir_g.clone()
                else:
                    st.ema_dir_odd.mul_(beta).add_(dir_g, alpha=1.0 - beta)
                st.dir_obs += 1
            st.observations += 1

        # Global bus signed directional EMA (`expr_lm_head.weight.grad` or `wb_out.weight.grad`)
        bus_g = None
        bus_src = ""
        if model.expr_lm_head.weight.grad is not None:
            bus_g = model.expr_lm_head.weight.grad.detach().float()
            bus_src = "expr_lm_head"
        elif model.wb_out.weight.grad is not None:
            bus_g = model.wb_out.weight.grad.detach().float()
            bus_src = "wb_out"
        if bus_g is not None:
            b_mismatch = (
                self.bus_dir_even is None
                or self.bus_dir_even.shape != bus_g.shape
                or self.bus_dir_even.device != bus_g.device
                or self.bus_dir_source != bus_src
            )
            if b_mismatch:
                self.bus_dir_even = bus_g.clone()
                self.bus_dir_odd = None
                self.bus_dir_obs = 1
                self.bus_dir_source = bus_src
            else:
                if self.bus_dir_obs % 2 == 0:
                    assert self.bus_dir_even is not None
                    self.bus_dir_even.mul_(beta).add_(bus_g, alpha=1.0 - beta)
                elif self.bus_dir_odd is None:
                    self.bus_dir_odd = bus_g.clone()
                else:
                    self.bus_dir_odd.mul_(beta).add_(bus_g, alpha=1.0 - beta)
                self.bus_dir_obs += 1

    @torch.no_grad()
    def get_unit_saliency_scores(
        self, model: TaijiEventGraphV6, g_idx: int
    ) -> tuple[torch.Tensor, str]:
        grp = cast(V6EventGroup, model.groups[g_idx])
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

    @torch.no_grad()
    def get_rank_saliency_scores(
        self, model: TaijiEventGraphV6, g_idx: int
    ) -> tuple[torch.Tensor, str]:
        grp = cast(V6EventGroup, model.groups[g_idx])
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            if (
                st.ema_rank_saliency is not None
                and st.ema_rank_saliency.shape[0] == grp.rec_rank
                and float(st.ema_rank_saliency.max().item()) > 1e-12
            ):
                return st.ema_rank_saliency.detach().clone(), "taylor_ema"
        w_in = grp.W_in.detach().float().norm(dim=0)
        w_out = grp.W_out.detach().float().norm(dim=1)
        return cast(torch.Tensor, w_in * w_out), "weight_norm_fallback"

    @torch.no_grad()
    def get_credit_directions(
        self, model: TaijiEventGraphV6, g_idx: int, max_rank: int
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        empty_meta: dict[str, Any] = {
            "credit_source": "none",
            "credit_rank": 0,
            "credit_energy_explained": 0.0,
        }
        if (
            g_idx < 0
            or g_idx >= len(self.group_stats)
            or g_idx >= len(model.groups)
            or max_rank <= 0
        ):
            return None, empty_meta
        st = self.group_stats[g_idx]
        grp = cast(V6EventGroup, model.groups[g_idx])
        if (
            st.static_credit_mat is not None
            and st.static_dir_source in ("w_proj", "p_grad")
            and st.static_credit_mat.ndim == 2
            and st.static_credit_mat.shape[0] == grp.d_model
        ):
            c_mat: torch.Tensor | None = st.static_credit_mat
            src = st.static_dir_source
        else:
            c_mat = (
                0.5 * (st.ema_dir_even + st.ema_dir_odd)
                if st.ema_dir_even is not None and st.ema_dir_odd is not None
                else st.ema_dir_even
            )
            src = st.dir_source
        if (
            c_mat is None
            or src not in ("w_proj", "p_grad")
            or c_mat.ndim != 2
            or c_mat.shape[0] != grp.d_model
        ):
            return None, empty_meta
        u, s, _ = torch.linalg.svd(c_mat.detach().float(), full_matrices=False)
        energy = s.pow(2)
        total = float(energy.sum().item())
        if total <= 1e-12 or s.numel() == 0:
            return None, {
                "credit_source": src,
                "credit_rank": 0,
                "credit_energy_explained": 0.0,
            }
        valid_rank = int((s > 1e-7 * float(s[0].item())).sum().item())
        rank = min(int(max_rank), valid_rank, int(u.shape[1]))
        if rank <= 0:
            return None, {
                "credit_source": src,
                "credit_rank": 0,
                "credit_energy_explained": 0.0,
            }
        explained = round(float(energy[:rank].sum().item()) / total, 4)
        return u[:, :rank].detach().clone(), {
            "credit_source": src,
            "credit_rank": rank,
            "credit_energy_explained": explained,
        }

    def unlock_all(self) -> None:
        self.axis_locked.clear()
        self.axis_ineffective.clear()
        for st in self.group_stats:
            st.units_locked = False
            st.units_lock_reason = ""
            st.consecutive_ineffective_units = 0
            st.rank_locked = False
            st.rank_lock_reason = ""
            st.consecutive_ineffective_rank = 0
            st.effective_demand_scale = max(st.effective_demand_scale, 0.5)

    def _unlock_group_units(self, g_idx: int) -> None:
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            st.units_locked = False
            st.units_lock_reason = ""
            st.consecutive_ineffective_units = 0
            st.effective_demand_scale = max(st.effective_demand_scale, 0.5)

    def _unlock_group_ranks(self, g_idx: int) -> None:
        if 0 <= g_idx < len(self.group_stats):
            st = self.group_stats[g_idx]
            st.rank_locked = False
            st.rank_lock_reason = ""
            st.consecutive_ineffective_rank = 0

    def record_calibration_feedback(self, axis: str, retained_ratio: float) -> float:
        """Adapt future macro-axis stride from self-calibration retention rate in `[0, 1]`."""
        prev = self.axis_stride_scales.get(axis, 1.0)
        ratio = max(0.0, min(1.0, float(retained_ratio)))
        if ratio >= 0.85:
            scale = min(1.0, prev * 1.15)
        elif ratio > 0.0:
            scale = max(0.25, prev * max(0.5, ratio))
        else:
            scale = max(0.25, prev * 0.5)
            cnt = self.axis_ineffective.get(axis, 0) + 1
            self.axis_ineffective[axis] = cnt
            if (
                self.cfg.max_consecutive_ineffective_growths > 0
                and cnt >= self.cfg.max_consecutive_ineffective_growths
            ):
                self.axis_locked[axis] = f"zero_retention_excised({cnt})"
        self.axis_stride_scales[axis] = float(scale)
        return float(scale)

    def record_prune_feedback(
        self,
        keep_indices_by_group: dict[int, list[int]],
        removed_by_group: dict[int, int],
    ) -> dict[int, float]:
        scales: dict[int, float] = {}
        high_churn = False
        for g_idx, st in enumerate(self.group_stats):
            keep = keep_indices_by_group.get(g_idx)
            if keep is not None and len(keep) > 0 and st.ema_unit_saliency is not None:
                kt = torch.tensor(keep, device=st.ema_unit_saliency.device, dtype=torch.long)
                if int(kt.max().item()) < st.ema_unit_saliency.shape[0]:
                    st.ema_unit_saliency = st.ema_unit_saliency.index_select(0, kt).clone()
            if g_idx in keep_indices_by_group and st.dir_source != "w_proj":
                st.ema_dir_even = None
                st.ema_dir_odd = None
                st.dir_obs = 0
            if g_idx in keep_indices_by_group and st.static_dir_source != "w_proj":
                st.static_coh = None
                st.static_obs = 0
                st.static_dir_source = ""
                st.static_credit_mat = None
            removed = int(removed_by_group.get(g_idx, 0))
            if st.last_grown_count > 0:
                churn = min(1.0, float(removed) / float(max(1, st.last_grown_count)))
                if churn >= 0.5:
                    st.effective_demand_scale = max(
                        0.25, st.effective_demand_scale * (1.0 - 0.4 * churn)
                    )
                    high_churn = True
                    st.consecutive_ineffective_units += 1
                    if (
                        self.cfg.max_consecutive_ineffective_growths > 0
                        and st.consecutive_ineffective_units
                        >= self.cfg.max_consecutive_ineffective_growths
                    ):
                        st.units_locked = True
                        st.units_lock_reason = (
                            f"consecutive_high_churn({st.consecutive_ineffective_units})"
                        )
                    if g_idx in self.last_grown_groups and self.last_grown_axis == "units":
                        self.pending_growth_eval = False
                elif removed == 0:
                    st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.25)
                st.last_grown_count = 0
            elif removed == 0:
                st.effective_demand_scale = min(1.0, st.effective_demand_scale * 1.15)
            scales[g_idx] = st.effective_demand_scale
        if high_churn:
            self.cooldown_rem = max(self.cooldown_rem, self.cfg.cooldown_evals)
        return scales

    def _compute_group_metrics(
        self,
    ) -> tuple[dict[int, float], dict[int, float], dict[int, float], float]:
        pressures: dict[int, float] = {}
        utils: dict[int, float] = {}
        coherences: dict[int, float] = {}
        means = [st.ema_grad_mean for st in self.group_stats if st.observations > 0]
        global_mean = (sum(means) / float(len(means))) if means else 0.0

        for g_idx, st in enumerate(self.group_stats):
            utils[g_idx] = st.ema_unit_util
            if st.observations < 3 and st.static_obs < 1:
                pressures[g_idx] = 0.0
                coherences[g_idx] = 0.0
                continue
            if st.static_obs > 0 and st.static_coh is not None:
                coh = st.static_coh
            else:
                coh = _cosine_even_odd(st.ema_dir_even, st.ema_dir_odd, st.dir_obs)
            coherences[g_idx] = coh
            if (
                st.units_locked
                or st.ema_unit_util < self.cfg.min_unit_util
                or coh < self.cfg.min_grad_coherence
            ):
                pressures[g_idx] = 0.0
                continue
            rel_load = st.ema_grad_mean / max(global_mean, 1e-12) if global_mean > 1e-12 else 1.0
            rel_factor = min(1.5, max(0.5, rel_load))
            pressures[g_idx] = float(st.ema_saturation * (0.5 + 0.5 * max(0.0, coh)) * rel_factor)

        if self.bus_static_obs > 0 and self.bus_static_coh is not None:
            bus_coh = self.bus_static_coh
        else:
            bus_coh = _cosine_even_odd(self.bus_dir_even, self.bus_dir_odd, self.bus_dir_obs)
        return pressures, utils, coherences, bus_coh

    def _locked_axes_summary(self) -> dict[str, str]:
        out = dict(self.axis_locked)
        for g_idx, st in enumerate(self.group_stats):
            if st.units_locked:
                out[f"g{g_idx}.units"] = st.units_lock_reason
            if st.rank_locked:
                out[f"g{g_idx}.rec_rank"] = st.rank_lock_reason
        return out

    def evaluate_and_plan(
        self,
        model: TaijiEventGraphV6,
        *,
        val_loss: float,
        cur_lr: float,
        peak_lr: float,
        fallback_train_ce: float | None = None,
    ) -> V6GrowthDecision:
        cfg = self.cfg
        if self._interval_train_count > 0:
            interval_train = self._interval_train_sum / float(self._interval_train_count)
        else:
            interval_train = float(fallback_train_ce) if fallback_train_ce is not None else val_loss
        self._interval_train_sum = 0.0
        self._interval_train_count = 0

        pressures, utils, coherences, bus_coh = self._compute_group_metrics()

        if self.cooldown_rem > 0:
            self.cooldown_rem -= 1
            return V6GrowthDecision(
                should_grow=False,
                reason=f"cooldown({self.cooldown_rem}_rem)",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=coherences,
                bus_coherence=bus_coh,
                locked_axes=self._locked_axes_summary(),
            )

        self.val_window.append(float(val_loss))
        self.train_window.append(float(interval_train))
        if len(self.val_window) > cfg.window_size:
            self.val_window = self.val_window[-cfg.window_size :]
            self.train_window = self.train_window[-cfg.window_size :]

        if len(self.val_window) < cfg.window_size:
            return V6GrowthDecision(
                should_grow=False,
                reason=f"warmup_window({len(self.val_window)}/{cfg.window_size})",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=coherences,
                bus_coherence=bus_coh,
                locked_axes=self._locked_axes_summary(),
            )

        if cur_lr < cfg.min_lr_frac * max(peak_lr, 1e-12):
            return V6GrowthDecision(
                should_grow=False,
                reason="lr_below_floor",
                group_pressures=pressures,
                group_utils=utils,
                group_coherences=coherences,
                bus_coherence=bus_coh,
                locked_axes=self._locked_axes_summary(),
            )

        val_slope, val_t, val_res_std = _ols_slope_stats(self.val_window)
        train_slope, train_t, _ = _ols_slope_stats(self.train_window)
        half = cfg.window_size // 2
        prev_half_mean = sum(self.val_window[:half]) / float(half)
        recent_half_mean = sum(self.val_window[half:]) / float(cfg.window_size - half)

        # Distribution shift unlock & immediate reward on verified val gain
        if (
            cfg.unlock_val_shift > 0.0
            and self.last_growth_val_loss is not None
            and recent_half_mean > self.last_growth_val_loss + cfg.unlock_val_shift
        ):
            self.unlock_all()
        elif (
            self.pending_growth_eval
            and self.last_growth_val_loss is not None
            and (self.last_growth_val_loss - recent_half_mean) >= cfg.min_post_growth_gain
        ):
            self.pending_growth_eval = False
            if self.last_grown_axis == "units":
                for gi in self.last_grown_groups:
                    if 0 <= gi < len(self.group_stats):
                        self.group_stats[gi].consecutive_ineffective_units = 0
                        self.group_stats[gi].effective_demand_scale = min(
                            1.0, self.group_stats[gi].effective_demand_scale * 1.15
                        )
            elif self.last_grown_axis == "rec_rank":
                for gi in self.last_grown_groups:
                    if 0 <= gi < len(self.group_stats):
                        self.group_stats[gi].consecutive_ineffective_rank = 0
            elif self.last_grown_axis != "none":
                self.axis_ineffective[self.last_grown_axis] = 0
                if self.last_grown_axis in ("serial_stage", "expr_layer"):
                    for gi in range(len(self.group_stats)):
                        self._unlock_group_units(gi)

        pressures, utils, coherences, bus_coh = self._compute_group_metrics()
        base_kw: dict[str, Any] = {
            "group_pressures": pressures,
            "group_utils": utils,
            "group_coherences": coherences,
            "bus_coherence": bus_coh,
            "locked_axes": self._locked_axes_summary(),
            "val_slope": val_slope,
            "val_t_stat": val_t,
            "val_residual_std": val_res_std,
            "train_slope": train_slope,
            "train_t_stat": train_t,
        }

        if val_res_std > cfg.max_val_residual_std:
            return V6GrowthDecision(should_grow=False, reason="val_noise_too_high", **base_kw)

        if (
            val_t < -cfg.descend_t_thresh
            or val_slope < -cfg.min_val_slope
            or (prev_half_mean - recent_half_mean) > cfg.min_val_slope * half
        ):
            return V6GrowthDecision(should_grow=False, reason="val_still_descending", **base_kw)

        if train_t < -cfg.descend_t_thresh or train_slope < -cfg.min_train_slope:
            return V6GrowthDecision(should_grow=False, reason="train_still_descending", **base_kw)

        # Plateau confirmed -> close pending growth accountability if it failed to improve val
        if self.pending_growth_eval and self.last_growth_val_loss is not None:
            net_gain = self.last_growth_val_loss - recent_half_mean
            self.pending_growth_eval = False
            if net_gain < cfg.min_post_growth_gain:
                limit = cfg.max_consecutive_ineffective_growths
                if self.last_grown_axis == "units":
                    for gi in self.last_grown_groups:
                        if 0 <= gi < len(self.group_stats):
                            st = self.group_stats[gi]
                            st.consecutive_ineffective_units += 1
                            st.effective_demand_scale = max(0.25, st.effective_demand_scale * 0.7)
                            if limit > 0 and st.consecutive_ineffective_units >= limit:
                                st.units_locked = True
                                st.units_lock_reason = f"no_val_gain({st.consecutive_ineffective_units},gain={net_gain:.5f})"
                elif self.last_grown_axis == "rec_rank":
                    for gi in self.last_grown_groups:
                        if 0 <= gi < len(self.group_stats):
                            st = self.group_stats[gi]
                            st.consecutive_ineffective_rank += 1
                            if limit > 0 and st.consecutive_ineffective_rank >= limit:
                                st.rank_locked = True
                                st.rank_lock_reason = f"no_val_gain({st.consecutive_ineffective_rank},gain={net_gain:.5f})"
                elif self.last_grown_axis != "none":
                    cnt = self.axis_ineffective.get(self.last_grown_axis, 0) + 1
                    self.axis_ineffective[self.last_grown_axis] = cnt
                    if limit > 0 and cnt >= limit:
                        self.axis_locked[self.last_grown_axis] = (
                            f"no_val_gain({cnt},gain={net_gain:.5f})"
                        )

        pressures, utils, coherences, bus_coh = self._compute_group_metrics()
        base_kw["group_pressures"] = pressures
        base_kw["group_utils"] = utils
        base_kw["group_coherences"] = coherences
        base_kw["bus_coherence"] = bus_coh
        base_kw["locked_axes"] = self._locked_axes_summary()

        rem_params = cfg.max_params - model.count_parameters()
        if rem_params <= 0:
            return V6GrowthDecision(should_grow=False, reason="param_budget_reached", **base_kw)

        # Axis 1: Per-group units (`u_g`)
        ranked_groups = sorted(
            range(min(self.n_groups, len(model.groups))),
            key=lambda g: pressures.get(g, 0.0),
            reverse=True,
        )
        unit_deltas: dict[int, int] = {}
        rem_u_budget = rem_params
        for g_idx in ranked_groups:
            p_g = pressures.get(g_idx, 0.0)
            if p_g <= cfg.pressure_threshold:
                continue
            grp = cast(V6EventGroup, model.groups[g_idx])
            if grp.u_g >= cfg.max_units_cap:
                continue
            excess = (p_g - cfg.pressure_threshold) / max(cfg.pressure_threshold, 1e-6)
            d_scale = self.group_stats[g_idx].effective_demand_scale
            raw_delta = float(grp.u_g) * cfg.demand_gain * excess * d_scale
            max_add = min(cfg.max_units_per_group_delta, cfg.max_units_cap - grp.u_g)
            k_new = _quantize_units(
                raw_delta,
                align=cfg.unit_align,
                lo=min(cfg.min_units_per_group, max_add),
                hi=max_add,
            )
            while k_new >= cfg.min_units_per_group and k_new <= max_add:
                est = _estimate_v6_unit_params(grp, k_new)
                if est <= rem_u_budget:
                    unit_deltas[g_idx] = k_new
                    rem_u_budget -= est
                    break
                k_new -= max(1, cfg.unit_align)
        if unit_deltas:
            return V6GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="units",
                deltas=unit_deltas,
                **base_kw,
            )

        # Axis 2: Per-group `rec_rank` when units are locked or at cap & group still coherent
        rank_deltas: dict[int, int] = {}
        rem_r_budget = rem_params
        for g_idx in ranked_groups:
            st = self.group_stats[g_idx]
            grp = cast(V6EventGroup, model.groups[g_idx])
            unit_blocked = st.units_locked or grp.u_g >= cfg.max_units_cap
            rank_cap = min(cfg.max_rec_rank, int(grp.u_g * cfg.max_rec_rank_ratio))
            if (
                not unit_blocked
                or st.rank_locked
                or grp.rec_rank >= rank_cap
                or st.observations < 3
                or coherences.get(g_idx, 0.0) < cfg.min_grad_coherence
            ):
                continue
            k_rank = min(cfg.rec_rank_step, rank_cap - grp.rec_rank)
            if k_rank > 0 and _estimate_v6_rank_params(grp, k_rank) <= rem_r_budget:
                rank_deltas[g_idx] = k_rank
                rem_r_budget -= _estimate_v6_rank_params(grp, k_rank)
        if rank_deltas:
            return V6GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="rec_rank",
                deltas=rank_deltas,
                **base_kw,
            )

        # Strict local-axis escalation gate: do not bypass unlocked coherent units/rank to heavy global axes
        n_active_grps = min(self.n_groups, len(model.groups))
        coherent_groups = {
            gi
            for gi in range(n_active_grps)
            if coherences.get(gi, 0.0) >= cfg.min_grad_coherence
            and utils.get(gi, 0.0) >= cfg.min_unit_util
        }
        any_local_axis_available = False
        any_local_exhausted = False
        for gi in range(n_active_grps):
            st_g = self.group_stats[gi]
            grp_g = cast(V6EventGroup, model.groups[gi])
            u_cap = cfg.max_units_cap
            r_cap = min(cfg.max_rec_rank, int(grp_g.u_g * cfg.max_rec_rank_ratio))
            u_blocked = st_g.units_locked or grp_g.u_g >= u_cap
            r_blocked = st_g.rank_locked or grp_g.rec_rank >= r_cap
            if u_blocked and r_blocked:
                any_local_exhausted = True
            if gi in coherent_groups:
                u_step = min(cfg.min_units_per_group, max(0, u_cap - grp_g.u_g))
                r_step = min(cfg.rec_rank_step, max(0, r_cap - grp_g.rec_rank))
                if (
                    not u_blocked
                    and u_step > 0
                    and _estimate_v6_unit_params(grp_g, u_step) <= rem_params
                ) or (
                    not r_blocked
                    and r_step > 0
                    and _estimate_v6_rank_params(grp_g, r_step) <= rem_params
                ):
                    any_local_axis_available = True
        if any_local_axis_available and not any_local_exhausted:
            return V6GrowthDecision(should_grow=False, reason="no_bottleneck_group", **base_kw)

        # Higher-level axes (`depth`, `bus_dim`, `window`, `evidence_head`) require global coherence
        has_any_coherent_group = any(
            coherences.get(gi, 0.0) >= cfg.min_grad_coherence for gi in range(len(self.group_stats))
        )
        effective_bus_coh = (
            bus_coh
            if (self.bus_static_obs > 0 or self.bus_dir_obs >= 2)
            else (max(coherences.values()) if coherences else 0.0)
        )
        if effective_bus_coh < cfg.min_grad_coherence and not has_any_coherent_group:
            return V6GrowthDecision(should_grow=False, reason="incoherent_grad_noise", **base_kw)

        # Axis 3: Serial depth (`serial_stage` / `expr_layer`, lightweight before global bus widening)
        serial_cost = _estimate_v6_serial_params(model)
        can_serial = (
            "serial_stage" not in self.axis_locked
            and len(model.serial_stages) < cfg.max_serial_stages
            and serial_cost <= rem_params
        )
        can_expr = (
            "expr_layer" not in self.axis_locked
            and len(model.expr_layers) < cfg.max_expr_layers
            and serial_cost <= rem_params
        )
        if effective_bus_coh >= cfg.min_grad_coherence and (can_serial or can_expr):
            if can_serial and (not can_expr or len(model.serial_stages) <= len(model.expr_layers)):
                return V6GrowthDecision(
                    should_grow=True,
                    reason="pressure_plateau_confirmed",
                    axis="serial_stage",
                    scalar_delta=1,
                    **base_kw,
                )
            return V6GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="expr_layer",
                scalar_delta=1,
                **base_kw,
            )

        # Axis 4: Global `bus_dim` (`d_model`) when local axes & depth saturate
        req_align = math.lcm(model.wb_n_heads, model.expr_ctx_n_heads)
        bus_scale = self.axis_stride_scales.get("bus_dim", 1.0)
        raw_k_dim = int(round(float(cfg.bus_dim_step) * bus_scale))
        k_dim = max(req_align, (raw_k_dim // req_align) * req_align)
        if (
            "bus_dim" not in self.axis_locked
            and model.cfg.d_model + k_dim <= cfg.max_d_model
            and effective_bus_coh >= cfg.min_grad_coherence
            and _estimate_v6_bus_params(model, k_dim) <= rem_params
        ):
            return V6GrowthDecision(
                should_grow=True,
                reason="pressure_plateau_confirmed",
                axis="bus_dim",
                scalar_delta=k_dim,
                **base_kw,
            )

        # Axis 5: Causal window (`work_buffer_cap`) & evidence memory heads
        win_scale = self.axis_stride_scales.get("window", 1.0)
        w_step = max(16, (int(round(float(cfg.window_step) * win_scale)) // 16) * 16)
        if (
            "window" not in self.axis_locked
            and model.cfg.work_buffer_cap + w_step <= cfg.max_wb_cap
            and effective_bus_coh >= cfg.min_grad_coherence
        ):
            win_cost = (model.wb_n_heads + model.expr_ctx_n_heads) * w_step
            if win_cost <= rem_params:
                return V6GrowthDecision(
                    should_grow=True,
                    reason="pressure_plateau_confirmed",
                    axis="window",
                    scalar_delta=w_step,
                    **base_kw,
                )
        if (
            "evidence_head" not in self.axis_locked
            and len(model.K_heads) < cfg.max_evidence_heads
            and effective_bus_coh >= cfg.min_grad_coherence
        ):
            ev_cost = (
                2 * model.cfg.d_model * model.cfg.mem_k
                + 2 * model.cfg.d_model * model.cfg.mem_v
                + model.cfg.d_model
                + 2
            )
            if ev_cost <= rem_params:
                return V6GrowthDecision(
                    should_grow=True,
                    reason="pressure_plateau_confirmed",
                    axis="evidence_head",
                    scalar_delta=1,
                    **base_kw,
                )

        # Specific blocking diagnostics
        all_units_locked = self.group_stats and all(st.units_locked for st in self.group_stats)
        depth_blocked = not can_serial and not can_expr
        bus_blocked = "bus_dim" in self.axis_locked or model.cfg.d_model + k_dim > cfg.max_d_model
        if all_units_locked and depth_blocked and bus_blocked:
            return V6GrowthDecision(should_grow=False, reason="all_axes_growth_locked", **base_kw)
        if effective_bus_coh < cfg.min_grad_coherence:
            return V6GrowthDecision(should_grow=False, reason="incoherent_grad_noise", **base_kw)
        return V6GrowthDecision(should_grow=False, reason="no_bottleneck_group", **base_kw)

    def apply_growth_plan(
        self, model: TaijiEventGraphV6, decision: V6GrowthDecision, *, seed: int = 41
    ) -> dict[str, Any]:
        """Execute the planned growth op on `model` (extracting SVD credit before reset)."""
        before_params = model.count_parameters()
        events: list[dict[str, Any]] = []
        credit_meta: dict[str, dict[str, Any]] = {}

        if decision.axis == "units":
            for g_i, k_new in sorted(decision.deltas.items()):
                if k_new <= 0:
                    continue
                dirs, c_meta = self.get_credit_directions(model, g_i, k_new)
                credit_meta[str(g_i)] = c_meta
                events.append(
                    model.grow_units_neutral_(g_i, k_new, seed=seed + g_i, credit_directions=dirs)
                )
        elif decision.axis == "rec_rank":
            for g_i, k_rank in sorted(decision.deltas.items()):
                if k_rank <= 0:
                    continue
                events.append(model.grow_rec_rank_neutral_(g_i, k_rank, seed=seed + g_i))
        elif decision.axis == "bus_dim":
            events.append(model.grow_bus_dim_neutral_(decision.scalar_delta, seed=seed))
        elif decision.axis == "serial_stage":
            for s_i in range(max(1, decision.scalar_delta)):
                events.append(model.grow_serial_stage_neutral_(seed=seed + s_i))
        elif decision.axis == "expr_layer":
            for s_i in range(max(1, decision.scalar_delta)):
                events.append(model.grow_expr_layer_neutral_(seed=seed + s_i))
        elif decision.axis == "window":
            events.append(model.expand_window_neutral_(decision.scalar_delta))
        elif decision.axis == "evidence_head":
            events.append(model.grow_evidence_head_neutral_())

        return {
            "axis": decision.axis,
            "before_params": before_params,
            "after_params": model.count_parameters(),
            "events": events,
            "credit_meta": credit_meta,
            "topology": model.topology_summary(),
        }

    def record_growth_applied(
        self, decision: V6GrowthDecision, *, val_loss: float | None = None
    ) -> None:
        """Reset stagnation history, track accountability, and unlock lower axes after higher-axis growth."""
        self.val_window.clear()
        self.train_window.clear()
        self.cooldown_rem = self.cfg.cooldown_evals
        self.total_growth_events += 1
        self.last_grown_axis = decision.axis
        self.last_grown_groups = sorted(decision.deltas.keys())
        self.last_growth_val_loss = float(val_loss) if val_loss is not None else None
        self.pending_growth_eval = True

        if decision.axis == "units":
            for g_idx, k_new in decision.deltas.items():
                if 0 <= g_idx < len(self.group_stats):
                    self.group_stats[g_idx].reset_for_unit_growth(int(k_new))
        elif decision.axis == "rec_rank":
            for g_idx, k_rank in decision.deltas.items():
                if 0 <= g_idx < len(self.group_stats):
                    self.group_stats[g_idx].reset_for_rank_growth(int(k_rank))
                    # Newly expanded rank capacity allows units in this group to grow again
                    self._unlock_group_units(g_idx)
        elif decision.axis == "bus_dim":
            self.bus_dir_even = None
            self.bus_dir_odd = None
            self.bus_dir_obs = 0
            self.bus_static_coh = None
            self.bus_static_obs = 0
            for st in self.group_stats:
                st.static_coh = None
                st.static_obs = 0
                st.static_dir_source = ""
                st.static_credit_mat = None
            # Expanding global communication bus unlocks units, ranks, and depth axes
            for gi in range(len(self.group_stats)):
                self._unlock_group_units(gi)
                self._unlock_group_ranks(gi)
            for ax in ("serial_stage", "expr_layer", "window", "evidence_head"):
                self.axis_locked.pop(ax, None)
                self.axis_ineffective.pop(ax, None)
        elif decision.axis in ("serial_stage", "expr_layer"):
            self.bus_static_coh = None
            self.bus_static_obs = 0
