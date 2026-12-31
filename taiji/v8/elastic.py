"""Native Matryoshka elastic primitives, empirical RMS scaling & conflict projection (v7)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "PrefixEnergyTracker",
    "MatryoshkaLinear",
    "V7SerialResidualBlock",
    "scale_floor_norm_v7",
    "bound_vec_v7",
    "bound_vec_2d",
    "project_elastic_gradients_",
    "rand_tensor",
]


@torch.no_grad()
def rand_tensor(
    shape: tuple[int, ...],
    *,
    std: float,
    gen: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if std <= 0.0:
        return torch.zeros(shape, device=device, dtype=dtype)
    return torch.randn(shape, generator=gen, device=device, dtype=dtype) * float(std)


class PrefixEnergyTracker:
    """Tracks empirical prefix energy ratio rho_b = E[||x[:d_a]||^2] / E[||x||^2].

    Strictly returns `1.0` when `d_active >= d_full`, preserving exact zero-perturbation
    neural growth while compensating non-uniform energy distributions across elastic widths.
    """

    def __init__(self) -> None:
        self.ratios: dict[int, float] = {}

    @torch.no_grad()
    def observe(
        self, x: torch.Tensor, d_active_list: Sequence[int], *, ema_beta: float = 0.95
    ) -> dict[int, float]:
        d_full = int(x.shape[-1])
        if d_full <= 0 or x.numel() == 0:
            return dict(self.ratios)
        xf = x.detach().float()
        ch_sq = (xf * xf).reshape(-1, d_full).mean(dim=0)
        cum_sq = torch.cumsum(ch_sq, dim=0).tolist()
        total_sq = float(cum_sq[-1]) if cum_sq else 0.0
        if total_sq <= 1e-18:
            return dict(self.ratios)
        beta = max(0.0, min(0.9999, float(ema_beta)))
        for raw_d in d_active_list:
            da = int(raw_d)
            if da <= 0:
                continue
            if da >= d_full:
                self.ratios[da] = 1.0
                continue
            pref_sq = float(cum_sq[da - 1])
            obs_r = max(1e-3, min(1.0, pref_sq / total_sq))
            if da in self.ratios:
                self.ratios[da] = beta * self.ratios[da] + (1.0 - beta) * obs_r
            else:
                self.ratios[da] = obs_r
        return dict(self.ratios)

    def get_ratio(self, d_active: int, d_full: int) -> float:
        da = int(d_active)
        df = max(1, int(d_full))
        if da >= df:
            return 1.0
        if da in self.ratios:
            return max(1e-3, min(1.0, float(self.ratios[da])))
        return max(1e-3, min(1.0, float(da) / float(df)))

    def state_dict(self) -> dict[str, Any]:
        return {"ratios": {str(k): float(v) for k, v in sorted(self.ratios.items())}}

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        self.ratios.clear()
        if not isinstance(data, dict):
            return
        raw = data.get("ratios", {})
        if isinstance(raw, dict):
            for k, v in raw.items():
                self.ratios[int(k)] = max(1e-3, min(1.0, float(v)))


def _mark_dynamic_dim(t: torch.Tensor, dim: int) -> None:
    d_idx = dim if dim >= 0 else t.ndim + dim
    if d_idx < 0 or d_idx >= t.ndim or int(t.shape[d_idx]) < 2:
        return
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is None:
        return
    maybe_fn = getattr(dynamo, "maybe_mark_dynamic", None)
    if callable(maybe_fn):
        maybe_fn(t, d_idx)
        return
    mark_fn = getattr(dynamo, "mark_dynamic", None)
    if callable(mark_fn):
        mark_fn(t, d_idx)


def scale_floor_norm_v7(
    x: torch.Tensor,
    *,
    d_ref: float,
    energy_ratio: float = 1.0,
    floor: float = 1e-3,
    inv_eff_d: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Expansion- and prefix-energy-invariant RMS norm anchored to `d_ref * rho_b`."""
    scale: torch.Tensor | float = (
        inv_eff_d
        if inv_eff_d is not None
        else (1.0 / max(1.0, float(d_ref) * max(1e-3, min(1.0, float(energy_ratio)))))
    )
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) * scale + (floor * floor))


def bound_vec_v7(x: torch.Tensor, *, energy_ratio: float = 1.0) -> torch.Tensor:
    """Prefix-compensated bounded vector map `x / sqrt(1 + ||x||^2 / rho_b)`."""
    inv_r = 1.0 / max(1e-3, min(1.0, float(energy_ratio)))
    return x * torch.rsqrt(1.0 + inv_r * (x * x).sum(dim=-1, keepdim=True))


def bound_vec_2d(re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex 2D vector bound guaranteeing `sqrt(re^2 + im^2) < 1` everywhere."""
    inv_d = torch.rsqrt(1.0 + re * re + im * im)
    return re * inv_d, im * inv_d


class MatryoshkaLinear(nn.Module):
    """Contiguous prefix-sliceable linear layer performing true reduced-dim GEMM."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        zero_init: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features, dtype=dtype))
        self.bias: nn.Parameter | None
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
            if self.bias is not None:
                bound = 1.0 / math.sqrt(max(1, self.in_features))
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        *,
        in_dim: int | None = None,
        out_dim: int | None = None,
    ) -> torch.Tensor:
        d_in = self.in_features if in_dim is None else min(int(in_dim), self.in_features)
        d_out = self.out_features if out_dim is None else min(int(out_dim), self.out_features)
        if d_in == self.in_features and d_out == self.out_features:
            return F.linear(x, self.weight, self.bias)
        w = self.weight[:d_out, :d_in]
        b = None if self.bias is None else self.bias[:d_out]
        return F.linear(x, w, b)

    @torch.no_grad()
    def expand_in_(
        self,
        k_in: int,
        *,
        init_std: float = 0.02,
        gen: torch.Generator | None = None,
    ) -> None:
        k_in = int(k_in)
        if k_in <= 0:
            return
        dev, dt = self.weight.device, self.weight.dtype
        old_out, old_in = self.weight.shape
        new_w = torch.empty(old_out, old_in + k_in, device=dev, dtype=dt)
        new_w[:, :old_in].copy_(self.weight.detach())
        new_w[:, old_in:].copy_(
            rand_tensor((old_out, k_in), std=init_std, gen=gen, device=dev, dtype=dt)
        )
        self.weight = nn.Parameter(new_w)
        self.in_features = old_in + k_in

    @torch.no_grad()
    def expand_out_(
        self,
        k_out: int,
        *,
        zero_init: bool = True,
        init_std: float = 0.0,
        gen: torch.Generator | None = None,
    ) -> None:
        k_out = int(k_out)
        if k_out <= 0:
            return
        dev, dt = self.weight.device, self.weight.dtype
        old_out, old_in = self.weight.shape
        new_w = torch.zeros(old_out + k_out, old_in, device=dev, dtype=dt)
        new_w[:old_out, :].copy_(self.weight.detach())
        if not zero_init and init_std > 0.0:
            new_w[old_out:, :].copy_(
                rand_tensor((k_out, old_in), std=init_std, gen=gen, device=dev, dtype=dt)
            )
        self.weight = nn.Parameter(new_w)
        if self.bias is not None:
            new_b = torch.zeros(old_out + k_out, device=dev, dtype=dt)
            new_b[:old_out].copy_(self.bias.detach())
            self.bias = nn.Parameter(new_b)
        self.out_features = old_out + k_out

    @torch.no_grad()
    def expand_square_(
        self,
        k_dim: int,
        *,
        ur_std: float = 0.02,
        gen: torch.Generator | None = None,
    ) -> None:
        k_dim = int(k_dim)
        if k_dim <= 0:
            return
        dev, dt = self.weight.device, self.weight.dtype
        old_out, old_in = self.weight.shape
        eff_std = 0.0 if float(self.weight.detach().abs().max().item()) == 0.0 else float(ur_std)
        new_w = torch.zeros(old_out + k_dim, old_in + k_dim, device=dev, dtype=dt)
        new_w[:old_out, :old_in].copy_(self.weight.detach())
        new_w[:old_out, old_in:].copy_(
            rand_tensor((old_out, k_dim), std=eff_std, gen=gen, device=dev, dtype=dt)
        )
        self.weight = nn.Parameter(new_w)
        if self.bias is not None:
            new_b = torch.zeros(old_out + k_dim, device=dev, dtype=dt)
            new_b[:old_out].copy_(self.bias.detach())
            self.bias = nn.Parameter(new_b)
        self.in_features = old_in + k_dim
        self.out_features = old_out + k_dim

    @torch.no_grad()
    def shrink_in_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(list(keep_idx), device=self.weight.device, dtype=torch.long)
        self.weight = nn.Parameter(self.weight.detach().index_select(1, idx_t).clone())
        self.in_features = int(idx_t.numel())

    @torch.no_grad()
    def shrink_out_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(list(keep_idx), device=self.weight.device, dtype=torch.long)
        self.weight = nn.Parameter(self.weight.detach().index_select(0, idx_t).clone())
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias.detach().index_select(0, idx_t).clone())
        self.out_features = int(idx_t.numel())

    @torch.no_grad()
    def shrink_square_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(list(keep_idx), device=self.weight.device, dtype=torch.long)
        self.weight = nn.Parameter(
            self.weight.detach().index_select(0, idx_t).index_select(1, idx_t).clone()
        )
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias.detach().index_select(0, idx_t).clone())
        dim = int(idx_t.numel())
        self.in_features = dim
        self.out_features = dim


class V7SerialResidualBlock(nn.Module):
    """Matryoshka SwiGLU residual transform with differentiable gate & zero-perturbation bus ops."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        neutral: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.w_gate = MatryoshkaLinear(self.d_model, self.hidden_dim, bias=False, dtype=dtype)
        self.w_up = MatryoshkaLinear(self.d_model, self.hidden_dim, bias=False, dtype=dtype)
        self.w_down = MatryoshkaLinear(
            self.hidden_dim, self.d_model, bias=False, zero_init=neutral, dtype=dtype
        )

    @staticmethod
    def _swiglu_body(
        x: torch.Tensor,
        w_gate_w: torch.Tensor,
        w_gate_b: torch.Tensor | None,
        w_up_w: torch.Tensor,
        w_up_b: torch.Tensor | None,
        w_down_w: torch.Tensor,
        w_down_b: torch.Tensor | None,
        gate: torch.Tensor | float,
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        d_ref: float,
        energy_ratio: float,
        inv_eff_d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xn = scale_floor_norm_v7(x, d_ref=d_ref, energy_ratio=energy_ratio, inv_eff_d=inv_eff_d)
        h = F.silu(F.linear(xn, w_gate_w, w_gate_b)) * F.linear(xn, w_up_w, w_up_b)
        delta = F.linear(h, w_down_w, w_down_b)
        if isinstance(gate, torch.Tensor) or float(gate) != 1.0:
            delta = delta * gate
        if bus_gate_vec is not None:
            delta = delta * bus_gate_vec
        out = cast(torch.Tensor, x + delta)
        return out if dead_mask is None else cast(torch.Tensor, out * dead_mask)

    def forward(
        self,
        x: torch.Tensor,
        *,
        d_active: int | None = None,
        h_active: int | None = None,
        gate: torch.Tensor | float = 1.0,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
        d_ref: float,
        energy_ratio: float = 1.0,
    ) -> torch.Tensor:
        if not isinstance(gate, torch.Tensor) and float(gate) <= 0.0:
            return x
        d_a = int(x.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        if h_active is not None:
            h_a = max(1, min(int(h_active), self.hidden_dim))
        elif d_a < self.d_model:
            h_a = max(1, min(self.hidden_dim, int(round(self.hidden_dim * (d_a / self.d_model)))))
        else:
            h_a = self.hidden_dim

        full_width = d_a == self.d_model and h_a == self.hidden_dim
        if full_width:
            w_gate_w: torch.Tensor = self.w_gate.weight
            w_gate_b: torch.Tensor | None = self.w_gate.bias
            w_up_w: torch.Tensor = self.w_up.weight
            w_up_b: torch.Tensor | None = self.w_up.bias
            w_down_w: torch.Tensor = self.w_down.weight
            w_down_b: torch.Tensor | None = self.w_down.bias
        else:
            w_gate_w = self.w_gate.weight[:h_a, :d_a]
            w_gate_b = None if self.w_gate.bias is None else self.w_gate.bias[:h_a]
            w_up_w = self.w_up.weight[:h_a, :d_a]
            w_up_b = None if self.w_up.bias is None else self.w_up.bias[:h_a]
            w_down_w = self.w_down.weight[:d_a, :h_a]
            w_down_b = None if self.w_down.bias is None else self.w_down.bias[:d_a]

        use_tensor_scalars = full_width and bus_gate_vec is None and dead_mask is None
        compiled_fn = getattr(self, "_compiled_ffn_fn", None) if use_tensor_scalars else None
        if use_tensor_scalars:
            inv_eff_d_val = 1.0 / max(1.0, float(d_ref) * max(1e-3, min(1.0, float(energy_ratio))))
            inv_eff_d_t = x.new_full((), inv_eff_d_val, dtype=torch.float32)
            gate_t = (
                gate.to(device=x.device, dtype=torch.float32)
                if isinstance(gate, torch.Tensor)
                else x.new_full((), float(gate), dtype=torch.float32)
            )
            if compiled_fn is not None:
                w_gate_v = w_gate_w.view_as(w_gate_w)
                w_up_v = w_up_w.view_as(w_up_w)
                w_down_v = w_down_w.view_as(w_down_w)
                w_gate_bv = None if w_gate_b is None else w_gate_b.view_as(w_gate_b)
                w_up_bv = None if w_up_b is None else w_up_b.view_as(w_up_b)
                w_down_bv = None if w_down_b is None else w_down_b.view_as(w_down_b)
                _mark_dynamic_dim(x, -2)
                _mark_dynamic_dim(w_gate_v, 0)
                _mark_dynamic_dim(w_up_v, 0)
                _mark_dynamic_dim(w_down_v, 1)
                if w_gate_bv is not None:
                    _mark_dynamic_dim(w_gate_bv, 0)
                if w_up_bv is not None:
                    _mark_dynamic_dim(w_up_bv, 0)
                return cast(
                    torch.Tensor,
                    compiled_fn(
                        x,
                        w_gate_v,
                        w_gate_bv,
                        w_up_v,
                        w_up_bv,
                        w_down_v,
                        w_down_bv,
                        gate_t,
                        None,
                        None,
                        0.0,
                        1.0,
                        inv_eff_d_t,
                    ),
                )
            return cast(
                torch.Tensor,
                self._swiglu_body(
                    x,
                    w_gate_w,
                    w_gate_b,
                    w_up_w,
                    w_up_b,
                    w_down_w,
                    w_down_b,
                    gate_t,
                    None,
                    None,
                    0.0,
                    1.0,
                    inv_eff_d_t,
                ),
            )
        return cast(
            torch.Tensor,
            self._swiglu_body(
                x,
                w_gate_w,
                w_gate_b,
                w_up_w,
                w_up_b,
                w_down_w,
                w_down_b,
                gate,
                bus_gate_vec,
                dead_mask,
                d_ref,
                energy_ratio,
            ),
        )

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        self.w_gate.expand_in_(k_dim, init_std=0.02, gen=gen)
        self.w_up.expand_in_(k_dim, init_std=0.02, gen=gen)
        self.w_down.expand_out_(k_dim, zero_init=True)
        self.d_model += int(k_dim)

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        self.w_gate.shrink_in_(keep_idx)
        self.w_up.shrink_in_(keep_idx)
        self.w_down.shrink_out_(keep_idx)
        self.d_model = len(keep_idx)


def _adamw_inv_preconditioner(
    param: torch.nn.Parameter,
    optimizer: torch.optim.Optimizer | None,
    *,
    pg_cfg: dict[int, tuple[float, float]] | None = None,
) -> torch.Tensor | None:
    if optimizer is None or param not in optimizer.state:
        return None
    st = optimizer.state[param]
    v = st.get("exp_avg_sq")
    if not isinstance(v, torch.Tensor) or v.shape != param.shape:
        return None
    if pg_cfg is not None:
        beta2, opt_eps = pg_cfg.get(id(param), (0.999, 1e-8))
    else:
        beta2 = 0.999
        opt_eps = 1e-8
        for pg in optimizer.param_groups:
            if any(p is param for p in pg.get("params", ())):
                betas = pg.get("betas", (0.9, 0.999))
                beta2 = float(betas[1]) if len(betas) >= 2 else 0.999
                opt_eps = float(pg.get("eps", 1e-8))
                break
    step_raw = st.get("step", 0)
    if isinstance(step_raw, torch.Tensor):
        if step_raw.device.type == "cpu":
            step_n = int(step_raw.item())
            bc2: float | torch.Tensor = 1.0 - (beta2**step_n) if step_n > 0 else 1.0
        else:
            bc2 = torch.where(
                step_raw > 0,
                1.0 - torch.pow(float(beta2), step_raw.float()),
                torch.ones((), device=step_raw.device, dtype=torch.float32),
            ).clamp(min=1e-12)
    else:
        step_n = int(step_raw)
        bc2 = 1.0 - (beta2**step_n) if step_n > 0 else 1.0
    v_f = v.detach() if v.dtype == torch.float32 else v.detach().float()
    v_hat = v_f / max(bc2, 1e-12) if not isinstance(bc2, torch.Tensor) else v_f / bc2
    return (
        torch.rsqrt(v_hat.clamp(min=0.0))
        if opt_eps <= 0.0
        else 1.0 / (torch.sqrt(v_hat.clamp(min=0.0)) + max(opt_eps, 1e-12))
    )


def _metric_dot(a: torch.Tensor, b: torch.Tensor, diag_inv_p: torch.Tensor | None) -> float:
    af = a.detach() if a.dtype == torch.float32 else a.detach().float()
    bf = b.detach() if b.dtype == torch.float32 else b.detach().float()
    prod = af * bf if diag_inv_p is None else diag_inv_p * af * bf
    return float(prod.sum().item())


def _metric_stats_row(
    fg: torch.Tensor | None,
    eg: torch.Tensor | None,
    dp: torch.Tensor | None,
    zero_t: torch.Tensor,
) -> torch.Tensor:
    if fg is not None:
        fg_f = fg.detach() if fg.dtype == torch.float32 else fg.detach().float()
        w_fg = fg_f if dp is None else dp * fg_f
        t_full_sq = (w_fg * fg_f).sum()
        if eg is not None:
            eg_f = eg.detach() if eg.dtype == torch.float32 else eg.detach().float()
            t_dot = (w_fg * eg_f).sum()
            w_eg = eg_f if dp is None else dp * eg_f
            t_el_sq = (w_eg * eg_f).sum()
        else:
            t_dot = zero_t
            t_el_sq = zero_t
    else:
        assert eg is not None
        eg_f = eg.detach() if eg.dtype == torch.float32 else eg.detach().float()
        w_eg = eg_f if dp is None else dp * eg_f
        t_full_sq = zero_t
        t_dot = zero_t
        t_el_sq = (w_eg * eg_f).sum()
    return torch.stack((t_full_sq, t_dot, t_el_sq))


@torch.no_grad()
def project_elastic_gradients_(
    params: Sequence[torch.nn.Parameter],
    full_grads: Sequence[torch.Tensor | None],
    elastic_grads: Sequence[torch.Tensor | None],
    *,
    lambda_el: float = 0.25,
    optimizer: torch.optim.Optimizer | None = None,
    per_tensor: bool = True,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Combine full & elastic grads after removing negative-dot conflict in metric `P^{-1}`.

    Supports per-tensor projection (avoiding cross-layer magnitude swamping) and AdamW
    diagonal preconditioning (`P^{-1} = 1 / (sqrt(v_hat) + eps)`), guaranteeing first-order
    non-degradation `<g_full, P^{-1} (g_full + lambda * g_el_proj)> >= <g_full, P^{-1} g_full>`.
    """
    pg_cfg: dict[int, tuple[float, float]] | None = None
    if optimizer is not None:
        pg_cfg = {}
        for pg in optimizer.param_groups:
            betas = pg.get("betas", (0.9, 0.999))
            b2 = float(betas[1]) if len(betas) >= 2 else 0.999
            oe = float(pg.get("eps", 1e-8))
            for p_pg in pg.get("params", ()):
                pg_cfg[id(p_pg)] = (b2, oe)

    preconds = [_adamw_inv_preconditioner(p, optimizer, pg_cfg=pg_cfg) for p in params]

    zero_by_dev: dict[torch.device, torch.Tensor] = {}
    rows: list[torch.Tensor] = []
    row_map: list[int] = []
    for _idx, (fg, eg, dp) in enumerate(zip(full_grads, elastic_grads, preconds, strict=True)):
        if fg is None and eg is None:
            row_map.append(-1)
            continue
        ref_t = fg if fg is not None else eg
        assert ref_t is not None
        dev = ref_t.device
        zero_t = zero_by_dev.get(dev)
        if zero_t is None:
            zero_t = torch.zeros((), device=dev, dtype=torch.float32)
            zero_by_dev[dev] = zero_t
        row = _metric_stats_row(fg, eg, dp, zero_t)
        if row_map and rows and row.device != rows[0].device:
            row = row.to(rows[0].device)
        row_map.append(len(rows))
        rows.append(row)

    stats_list: list[list[float]] = torch.stack(rows, dim=0).tolist() if rows else []
    full_sq = sum(float(r[0]) for r in stats_list)
    dot_before = sum(float(r[1]) for r in stats_list)
    el_sq = sum(float(r[2]) for r in stats_list)

    cos_before = (
        dot_before / max(math.sqrt(max(full_sq, eps) * max(el_sq, eps)), eps)
        if el_sq > 0.0
        else 0.0
    )
    global_proj = (not per_tensor) and dot_before < 0.0 and full_sq > eps
    global_coeff = dot_before / (full_sq + eps) if global_proj else 0.0

    dot_after = 0.0
    n_projected_tensors = 0
    lam = float(lambda_el)
    for idx, (p, fg, eg) in enumerate(zip(params, full_grads, elastic_grads, strict=True)):
        r_idx = row_map[idx]
        if r_idx < 0:
            p.grad = None
            continue
        t_full_sq, t_dot, _ = stats_list[r_idx]
        if fg is not None and eg is not None:
            if per_tensor:
                if t_dot < 0.0 and t_full_sq > eps:
                    coeff = t_dot / (t_full_sq + eps)
                    eg_adj = eg.detach() - coeff * fg.detach()
                    n_projected_tensors += 1
                    dot_after += t_dot - coeff * t_full_sq
                else:
                    eg_adj = eg.detach()
                    dot_after += t_dot
            else:
                if global_proj:
                    eg_adj = eg.detach() - global_coeff * fg.detach()
                    n_projected_tensors += 1
                    dot_after += t_dot - global_coeff * t_full_sq
                else:
                    eg_adj = eg.detach()
                    dot_after += t_dot
            p.grad = fg.detach() + lam * eg_adj
        elif fg is not None:
            p.grad = fg.detach().clone()
        else:
            assert eg is not None
            p.grad = lam * eg.detach()

    return {
        "dot_before": float(dot_before),
        "dot_after": float(dot_after),
        "projected": bool(n_projected_tensors > 0),
        "n_projected_tensors": int(n_projected_tensors),
        "cos_before": float(cos_before),
    }
