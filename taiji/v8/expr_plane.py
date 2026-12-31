"""Matryoshka Expression Plane `D` backed by Chunkwise-WY Gated DeltaNet (Taiji v7).

Includes:
  - Causal depthwise local byte convolution (`kernel_size=4` covers full UTF-8 scalars).
  - Head-blocked `GatedDeltaNetRecurrence` (`32x32` matrix state per head) with exact WY/step parity.
  - Unified `V7ExprBlock` (pre-SFN Gated DeltaNet + SwiGLU FFN) & cross-event attention (`expr_ctx`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from taiji.v8.elastic import (
    MatryoshkaLinear,
    V7SerialResidualBlock,
    rand_tensor,
    scale_floor_norm_v7,
)

__all__ = [
    "CausalDepthwiseConv1d",
    "GatedDeltaNetRecurrence",
    "V7ExprBlock",
    "V7ExpressionPlane",
]

_MAX_MASK_CACHE_ENTRIES = 16
_DELTANET_MASK_CACHE: dict[
    tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_EC_MASK_CACHE: dict[tuple[int, int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = (
    {}
)


def _get_deltanet_masks(
    c_sz: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(c_sz), device, dtype)
    cached = _DELTANET_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    # Materialize outside inference_mode so cached tensors remain valid if reused in autograd.
    with torch.inference_mode(False), torch.no_grad():
        tril_bool = torch.tril(torch.ones(c_sz, c_sz, device=device, dtype=torch.bool))
        strict_bool = torch.tril(tril_bool, diagonal=-1)
        masks = (~tril_bool, ~strict_bool, torch.eye(c_sz, device=device, dtype=dtype))
    if len(_DELTANET_MASK_CACHE) >= _MAX_MASK_CACHE_ENTRIES:
        _DELTANET_MASK_CACHE.pop(next(iter(_DELTANET_MASK_CACHE)))
    _DELTANET_MASK_CACHE[key] = masks
    return masks


def _get_ec_masks(
    seq_len: int, n_patches: int, patch_size: int, eff_cap: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(seq_len), int(n_patches), int(patch_size), int(eff_cap), device)
    cached = _EC_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        p_idx = torch.arange(n_patches, device=device)
        p_of_b = torch.arange(seq_len, device=device) // max(1, int(patch_size))
        ec_diff = p_of_b.unsqueeze(1) - p_idx.unsqueeze(0)
        ec_mask = (ec_diff >= 0) & (ec_diff < eff_cap)
        ec_clamped = ec_diff.clamp(min=0, max=eff_cap - 1)
        masks = (ec_mask, ec_clamped)
    if len(_EC_MASK_CACHE) >= _MAX_MASK_CACHE_ENTRIES:
        _EC_MASK_CACHE.pop(next(iter(_EC_MASK_CACHE)))
    _EC_MASK_CACHE[key] = masks
    return masks


class CausalDepthwiseConv1d(nn.Module):
    """Channel-wise causal 1D convolution supporting Matryoshka prefix & live O(1) step."""

    def __init__(
        self, d_model: int, kernel_size: int = 4, *, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = max(1, int(kernel_size))
        w = torch.zeros(self.d_model, 1, self.kernel_size, dtype=dtype)
        w[:, 0, -1] = 1.0  # Exact identity pass-through at initialization
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(self.d_model, dtype=dtype))

    def forward_seq(self, x: torch.Tensor, *, d_active: int | None = None) -> torch.Tensor:
        d_a = int(x.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        if self.kernel_size == 1:
            w = self.weight[:d_a, 0, 0]
            return x * w + self.bias[:d_a]
        xt = x.transpose(1, 2)  # (B, d_a, T)
        xp = F.pad(xt, (self.kernel_size - 1, 0))
        yt = F.conv1d(xp, self.weight[:d_a], bias=self.bias[:d_a], padding=0, groups=d_a)
        return yt.transpose(1, 2)

    def step_single(
        self,
        x_t: torch.Tensor,
        conv_buf: torch.Tensor,
        *,
        d_active: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_a = int(x_t.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        k = self.kernel_size
        if k == 1:
            y = x_t * self.weight[:d_a, 0, 0] + self.bias[:d_a]
            return y, conv_buf
        buf_a = conv_buf[: k - 1, :d_a]
        win = torch.cat([buf_a, x_t.unsqueeze(0)], dim=0)  # (k, d_a)
        w_kd = self.weight[:d_a, 0, :].T  # (k, d_a)
        y = (win * w_kd).sum(dim=0) + self.bias[:d_a]
        nxt_buf_a = win[1:, :]
        if d_a < self.d_model:
            pad_tail = conv_buf[: k - 1, d_a:]
            nxt_buf = torch.cat([nxt_buf_a, pad_tail], dim=-1)
        else:
            nxt_buf = nxt_buf_a
        return y, nxt_buf

    @torch.no_grad()
    def expand_bus_(self, k_dim: int) -> None:
        k_dim = int(k_dim)
        if k_dim <= 0:
            return
        dev, dt = self.weight.device, self.weight.dtype
        new_w = torch.zeros(self.d_model + k_dim, 1, self.kernel_size, device=dev, dtype=dt)
        new_w[: self.d_model].copy_(self.weight.detach())
        new_w[self.d_model :, 0, -1] = 1.0
        self.weight = nn.Parameter(new_w)
        new_b = torch.zeros(self.d_model + k_dim, device=dev, dtype=dt)
        new_b[: self.d_model].copy_(self.bias.detach())
        self.bias = nn.Parameter(new_b)
        self.d_model += k_dim

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(list(keep_idx), device=self.weight.device, dtype=torch.long)
        self.weight = nn.Parameter(self.weight.detach().index_select(0, idx_t).clone())
        self.bias = nn.Parameter(self.bias.detach().index_select(0, idx_t).clone())
        self.d_model = int(idx_t.numel())


class GatedDeltaNetRecurrence(nn.Module):
    """Head-blocked Gated DeltaNet v2 with unit-sphere L2 keys & chunkwise WY parallelization."""

    def __init__(
        self,
        d_model: int,
        head_dim: int = 32,
        chunk_size: int = 32,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        if self.d_model % self.head_dim != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by head_dim={self.head_dim}"
            )
        self.n_heads = self.d_model // self.head_dim
        self.chunk_size = max(2, int(chunk_size))
        self.l2_eps: float = 1e-4
        self.alpha_max: float = 0.995

        self.w_q = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.w_k = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.w_v = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.w_g = MatryoshkaLinear(self.d_model, self.d_model, bias=True, dtype=dtype)
        self.w_alpha = MatryoshkaLinear(self.d_model, self.n_heads, bias=True, dtype=dtype)
        self.w_beta = MatryoshkaLinear(self.d_model, self.n_heads, bias=True, dtype=dtype)
        self.d_skip = nn.Parameter(torch.full((self.n_heads,), 0.5, dtype=dtype))

        if self.w_g.bias is not None:
            nn.init.constant_(self.w_g.bias, 1.0)
        if self.w_alpha.bias is not None:
            if self.n_heads == 1:
                nn.init.constant_(self.w_alpha.bias, 2.5)
            else:
                with torch.no_grad():
                    self.w_alpha.bias.copy_(torch.linspace(1.0, 4.0, self.n_heads, dtype=dtype))
        if self.w_beta.bias is not None:
            nn.init.zeros_(self.w_beta.bias)

    @staticmethod
    def _l2_sphere(t: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        return cast(torch.Tensor, t * torch.rsqrt((t * t).sum(dim=-1, keepdim=True) + eps))

    @staticmethod
    def _rms_stabilize(t: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, t * torch.rsqrt(1.0 + (t * t).mean(dim=-1, keepdim=True)))

    def _project_qkv_abg(
        self,
        x: torch.Tensor,
        *,
        d_a: int,
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        nh_a = d_a // self.head_dim
        hd = self.head_dim
        lead = x.shape[:-1]
        q_h = self.w_q(x, in_dim=d_a, out_dim=d_a).reshape(*lead, nh_a, hd)
        k_h = self.w_k(x, in_dim=d_a, out_dim=d_a).reshape(*lead, nh_a, hd)
        v_pre = self.w_v(x, in_dim=d_a, out_dim=d_a)
        if bus_gate_vec is not None:
            v_pre = v_pre * bus_gate_vec
        v_hat = torch.tanh(v_pre.reshape(*lead, nh_a, hd))

        q_hat = self._l2_sphere(F.silu(q_h), self.l2_eps)
        k_hat = self._l2_sphere(F.silu(k_h), self.l2_eps)
        alpha = self.alpha_max * torch.sigmoid(self.w_alpha(x, in_dim=d_a, out_dim=nh_a))
        beta = 2.0 * torch.sigmoid(self.w_beta(x, in_dim=d_a, out_dim=nh_a))
        g_gate = torch.sigmoid(self.w_g(x, in_dim=d_a, out_dim=d_a)).reshape(*lead, nh_a, hd)

        if dead_mask is not None:
            head_alive = dead_mask.reshape(nh_a, hd).mean(dim=-1).unsqueeze(-1)
            q_hat = q_hat * head_alive
            k_hat = k_hat * head_alive
            v_hat = v_hat * head_alive
            g_gate = g_gate * head_alive
        return q_hat, k_hat, v_hat, alpha, beta, g_gate

    @staticmethod
    def _chunk_scan_step(
        u_tilde_ci: torch.Tensor,
        w_ci: torch.Tensor,
        q_scaled_ci: torch.Tensor,
        k_scaled_ci: torch.Tensor,
        qk_tril_ci: torch.Tensor,
        exp_g_last_ci: torch.Tensor,
        s_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_t = s_state.transpose(1, 2)
        u_ci = u_tilde_ci - torch.bmm(w_ci, s_t)
        y_ci = torch.bmm(q_scaled_ci, s_t) + torch.bmm(qk_tril_ci, u_ci)
        s_next = exp_g_last_ci * s_state + torch.bmm(u_ci.transpose(1, 2), k_scaled_ci)
        return y_ci, s_next

    @staticmethod
    def _post_scan_output(
        y_mem: torch.Tensor,
        v_hat: torch.Tensor,
        d_skip_a: torch.Tensor,
        g_gate: torch.Tensor,
        dead_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        y_tot = y_mem + d_skip_a * v_hat
        y_stab = y_tot * torch.rsqrt(1.0 + (y_tot * y_tot).mean(dim=-1, keepdim=True))
        o_all = (g_gate * torch.tanh(y_stab)).reshape(y_mem.shape[0], y_mem.shape[1], -1)
        return o_all if dead_mask is None else o_all * dead_mask

    def forward_seq(
        self,
        x: torch.Tensor,
        s0: torch.Tensor,
        *,
        d_active: int | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
        s0_is_zero: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        d_a = int(x.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        nh_a = d_a // self.head_dim
        hd = self.head_dim
        if seq_len == 0:
            return torch.empty(bsz, 0, d_a, device=x.device, dtype=x.dtype)

        q_hat, k_hat, v_hat, alpha, beta, g_gate = self._project_qkv_abg(
            x, d_a=d_a, bus_gate_vec=bus_gate_vec, dead_mask=dead_mask
        )

        c_sz = min(self.chunk_size, max(2, seq_len))
        pad_len = (c_sz - (seq_len % c_sz)) % c_sz
        if pad_len > 0:
            q_p = F.pad(q_hat, (0, 0, 0, 0, 0, pad_len))
            k_p = F.pad(k_hat, (0, 0, 0, 0, 0, pad_len))
            v_p = F.pad(v_hat, (0, 0, 0, 0, 0, pad_len))
            a_p = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)
            b_p = F.pad(beta, (0, 0, 0, pad_len), value=0.0)
        else:
            q_p, k_p, v_p, a_p, b_p = q_hat, k_hat, v_hat, alpha, beta

        p_len = seq_len + pad_len
        n_chunks = p_len // c_sz
        bn = bsz * nh_a
        q_c = (
            q_p.reshape(bsz, n_chunks, c_sz, nh_a, hd)
            .permute(1, 0, 3, 2, 4)
            .reshape(n_chunks, bn, c_sz, hd)
        )
        k_c = (
            k_p.reshape(bsz, n_chunks, c_sz, nh_a, hd)
            .permute(1, 0, 3, 2, 4)
            .reshape(n_chunks, bn, c_sz, hd)
        )
        v_c = (
            v_p.reshape(bsz, n_chunks, c_sz, nh_a, hd)
            .permute(1, 0, 3, 2, 4)
            .reshape(n_chunks, bn, c_sz, hd)
        )
        a_c = a_p.reshape(bsz, n_chunks, c_sz, nh_a).permute(1, 0, 3, 2).reshape(n_chunks, bn, c_sz)
        b_c = b_p.reshape(bsz, n_chunks, c_sz, nh_a).permute(1, 0, 3, 2).reshape(n_chunks, bn, c_sz)

        g_log = torch.log(a_c.clamp(min=1e-6))
        g_cum = torch.cumsum(g_log, dim=-1)  # <= 0
        not_tril_bool, not_strict_bool, eye_c = _get_deltanet_masks(c_sz, k_c.device, k_c.dtype)
        diff_g = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(not_tril_bool, 0.0)
        gamma_tril = torch.exp(diff_g.clamp(max=0.0)).masked_fill(not_tril_bool, 0.0)
        gamma_strict = gamma_tril.masked_fill(not_strict_bool, 0.0)

        k_flat = k_c.reshape(n_chunks * bn, c_sz, hd)
        q_flat = q_c.reshape(n_chunks * bn, c_sz, hd)
        kk_c = torch.bmm(k_flat, k_flat.transpose(1, 2)).view(n_chunks, bn, c_sz, c_sz)
        m_mat = eye_c + (b_c.unsqueeze(-1) * gamma_strict) * kk_c

        exp_g = torch.exp(g_cum.clamp(max=0.0))
        rhs_w = (b_c * exp_g).unsqueeze(-1) * k_c
        rhs_u = b_c.unsqueeze(-1) * v_c
        rhs = torch.cat([rhs_w, rhs_u], dim=-1)
        if m_mat.dtype in (torch.bfloat16, torch.float16):
            sol = torch.linalg.solve_triangular(
                m_mat.float(), rhs.float(), upper=False, unitriangular=True
            ).to(m_mat.dtype)
        else:
            sol = torch.linalg.solve_triangular(m_mat, rhs, upper=False, unitriangular=True)
        w_chunks, u_tilde_chunks = sol.split(hd, dim=-1)

        qk_tril = gamma_tril * torch.bmm(q_flat, k_flat.transpose(1, 2)).view(
            n_chunks, bn, c_sz, c_sz
        )
        g_last = g_cum[..., -1:]
        exp_g_last = torch.exp(g_last.clamp(max=0.0))
        exp_tail_diff = torch.exp((g_last - g_cum).clamp(max=0.0))

        q_scaled_all = exp_g.unsqueeze(-1) * q_c
        k_scaled_all = exp_tail_diff.unsqueeze(-1) * k_c

        scan_state_dt = torch.promote_types(k_c.dtype, exp_g_last.dtype)
        s_state = s0.to(dtype=scan_state_dt).reshape(bn, hd, hd)
        if dead_mask is not None:
            head_alive_m = (
                dead_mask.to(dtype=scan_state_dt).reshape(nh_a, hd).mean(dim=-1).view(1, nh_a, 1, 1)
            )
            s_state = (s_state.view(bsz, nh_a, hd, hd) * head_alive_m).reshape(bn, hd, hd)

        u_list = u_tilde_chunks.contiguous().unbind(0)
        w_list = w_chunks.contiguous().unbind(0)
        q_sc_list = q_scaled_all.unbind(0)
        k_sc_list = k_scaled_all.unbind(0)
        qk_list = qk_tril.unbind(0)
        egl_list = exp_g_last.unsqueeze(-1).unbind(0)

        scan_fn = getattr(self, "_compiled_chunk_scan_fn", None) or self._chunk_scan_step
        y_chunks: list[torch.Tensor] = []
        for ci in range(n_chunks):
            if s0_is_zero and ci == 0:
                u_ci = u_list[0]
                y_ci = torch.bmm(qk_list[0], u_ci)
                s_state = torch.bmm(u_ci.transpose(1, 2), k_sc_list[0]).to(dtype=scan_state_dt)
            else:
                y_ci, s_state = scan_fn(
                    u_list[ci],
                    w_list[ci],
                    q_sc_list[ci],
                    k_sc_list[ci],
                    qk_list[ci],
                    egl_list[ci],
                    s_state,
                )
            y_chunks.append(y_ci)

        y_mem = (
            torch.stack(y_chunks, dim=0)
            .view(n_chunks, bsz, nh_a, c_sz, hd)
            .permute(1, 0, 3, 2, 4)
            .reshape(bsz, p_len, nh_a, hd)[:, :seq_len, :, :]
        )
        d_skip_a = self.d_skip[:nh_a].to(dtype=y_mem.dtype).view(1, 1, nh_a, 1)
        g_gate_c = g_gate.to(dtype=y_mem.dtype)
        v_hat_c = v_hat.to(dtype=y_mem.dtype)
        post_fn = (
            getattr(self, "_compiled_post_scan_fn", None) if dead_mask is None else None
        ) or self._post_scan_output
        return cast(torch.Tensor, post_fn(y_mem, v_hat_c, d_skip_a, g_gate_c, dead_mask))

    def step_single_matrix(
        self,
        x_t: torch.Tensor,
        s_prev: torch.Tensor,
        *,
        d_active: int | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_a = int(x_t.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        nh_a = d_a // self.head_dim
        hd = self.head_dim
        q_h, k_h, v_h, alpha, beta, g_gate = self._project_qkv_abg(
            x_t, d_a=d_a, bus_gate_vec=bus_gate_vec, dead_mask=dead_mask
        )
        s_in = s_prev
        if dead_mask is not None:
            head_alive = dead_mask.reshape(nh_a, hd).mean(dim=-1).view(nh_a, 1, 1)
            s_in = s_in * head_alive

        sk = torch.einsum("hij,hj->hi", s_in, k_h)
        u = beta.unsqueeze(-1) * (v_h - alpha.unsqueeze(-1) * sk)
        s_next = alpha.view(nh_a, 1, 1) * s_in + torch.einsum("hi,hj->hij", u, k_h)
        y_mem = torch.einsum("hij,hj->hi", s_next, q_h)
        y_tot = y_mem + self.d_skip[:nh_a].view(nh_a, 1) * v_h
        o = (g_gate * torch.tanh(self._rms_stabilize(y_tot))).reshape(d_a)
        if dead_mask is not None:
            o = o * dead_mask
        return o, s_next

    def init_batch_state(
        self, batch_size: int, d_active: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        nh_a = int(d_active) // self.head_dim
        return torch.zeros(
            batch_size, nh_a, self.head_dim, self.head_dim, device=device, dtype=dtype
        )

    def init_single_state(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(self.n_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)

    def step_single_with_state(
        self,
        x_t: torch.Tensor,
        prev_state: torch.Tensor,
        *,
        d_active: int | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_a = int(x_t.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        nh_a = d_a // self.head_dim
        o_t, s_a = self.step_single_matrix(
            x_t,
            prev_state[:nh_a],
            d_active=d_a,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )
        nxt_full = F.pad(s_a, (0, 0, 0, 0, 0, self.n_heads - nh_a)) if nh_a < self.n_heads else s_a
        return o_t, nxt_full

    @torch.no_grad()
    def zero_init_output_(self) -> None:
        self.w_v.weight.zero_()

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        k_heads = int(k_dim) // self.head_dim
        if k_heads <= 0:
            return
        old_d = self.d_model
        old_nh = self.n_heads
        dev, dt = self.d_skip.device, self.d_skip.dtype

        # Keep w_v bottom rows zero for exact zero-perturbation growth; activate w_q/w_k bottom-left
        # so new unit-sphere keys/queries avoid the trilinear zero saddle point on Step-1 backward.
        self.w_v.expand_square_(k_dim, ur_std=0.02, gen=gen)
        for lin in (self.w_q, self.w_k):
            lin.expand_square_(k_dim, ur_std=0.02, gen=gen)
            lin.weight.data[old_d:, :old_d].copy_(
                rand_tensor((k_dim, old_d), std=0.02, gen=gen, device=dev, dtype=dt)
            )
        self.w_g.expand_square_(k_dim, ur_std=0.02, gen=gen)
        if self.w_g.bias is not None:
            self.w_g.bias.data[old_d:].fill_(1.0)

        self.w_alpha.expand_in_(k_dim, init_std=0.02, gen=gen)
        self.w_alpha.expand_out_(k_heads, zero_init=True)
        if self.w_alpha.bias is not None:
            self.w_alpha.bias.data[old_nh:].fill_(2.5)

        self.w_beta.expand_in_(k_dim, init_std=0.02, gen=gen)
        self.w_beta.expand_out_(k_heads, zero_init=True)

        self.d_skip = nn.Parameter(
            torch.cat(
                [self.d_skip.detach(), torch.full((k_heads,), 0.5, device=dev, dtype=dt)],
                dim=0,
            )
        )
        self.d_model += int(k_dim)
        self.n_heads += k_heads

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        keep_heads = [idx // self.head_dim for idx in keep_idx[:: self.head_dim]]
        ht = torch.tensor(keep_heads, device=self.d_skip.device, dtype=torch.long)
        for lin in (self.w_q, self.w_k, self.w_v, self.w_g):
            lin.shrink_square_(keep_idx)
        for gate_lin in (self.w_alpha, self.w_beta):
            gate_lin.shrink_in_(keep_idx)
            gate_lin.shrink_out_(keep_heads)
        self.d_skip = nn.Parameter(self.d_skip.detach().index_select(0, ht).clone())
        self.d_model = len(keep_idx)
        self.n_heads = len(keep_heads)


ExprRecurrenceModule = GatedDeltaNetRecurrence


def _build_expr_recurrence(
    recurrence: str,
    d_model: int,
    head_dim: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> GatedDeltaNetRecurrence:
    if recurrence != "gated_deltanet":
        raise ValueError(
            f"Unsupported expr_recurrence: {recurrence!r} (Taiji v7 uses 'gated_deltanet')"
        )
    return GatedDeltaNetRecurrence(d_model, head_dim=head_dim, dtype=dtype)


class V7ExprBlock(nn.Module):
    """Unified growable/prunable expression depth block: pre-SFN recurrence + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        head_dim: int,
        hidden_dim: int,
        *,
        recurrence: Literal["gated_deltanet"] = ("gated_deltanet"),
        neutral: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        self.hidden_dim = int(hidden_dim)
        self.recurrence_kind: str = str(recurrence)
        self.rec = _build_expr_recurrence(recurrence, self.d_model, self.head_dim, dtype=dtype)
        if neutral:
            self.rec.zero_init_output_()
        self.ffn = V7SerialResidualBlock(
            self.d_model, self.hidden_dim, neutral=neutral, dtype=dtype
        )

    @property
    def w_down(self) -> MatryoshkaLinear:
        return self.ffn.w_down

    def init_single_state(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.rec.init_single_state(device=device, dtype=dtype)

    def forward_seq(
        self,
        x: torch.Tensor,
        *,
        d_active: int,
        gate: torch.Tensor | float,
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        d_ref: float,
        energy_ratio: float,
    ) -> torch.Tensor:
        x_in = x if dead_mask is None else x * dead_mask
        if not isinstance(gate, torch.Tensor) and float(gate) <= 0.0:
            return x_in
        x_n = scale_floor_norm_v7(x_in, d_ref=d_ref, energy_ratio=energy_ratio)
        if dead_mask is not None:
            x_n = x_n * dead_mask
        s0 = self.rec.init_batch_state(x_n.shape[0], d_active, device=x_n.device, dtype=x_n.dtype)
        r_out = self.rec.forward_seq(
            x_n,
            s0,
            d_active=d_active,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            s0_is_zero=True,
        )
        x_mid = (
            x_in + r_out
            if (not isinstance(gate, torch.Tensor) and float(gate) == 1.0)
            else (x_in + gate * r_out)
        )
        return cast(
            torch.Tensor,
            self.ffn(
                x_mid,
                d_active=d_active,
                gate=gate,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
                d_ref=d_ref,
                energy_ratio=energy_ratio,
            ),
        )

    def step_single(
        self,
        x: torch.Tensor,
        prev_state: torch.Tensor,
        *,
        d_active: int,
        gate: torch.Tensor | float,
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        d_ref: float,
        energy_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = x if dead_mask is None else x * dead_mask
        if not isinstance(gate, torch.Tensor) and float(gate) <= 0.0:
            return x_in, prev_state
        x_n = scale_floor_norm_v7(x_in, d_ref=d_ref, energy_ratio=energy_ratio)
        if dead_mask is not None:
            x_n = x_n * dead_mask
        r_out, nxt_state = self.rec.step_single_with_state(
            x_n,
            prev_state,
            d_active=d_active,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )
        x_mid = x_in + gate * r_out
        out = cast(
            torch.Tensor,
            self.ffn(
                x_mid,
                d_active=d_active,
                gate=gate,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
                d_ref=d_ref,
                energy_ratio=energy_ratio,
            ),
        )
        return out, nxt_state

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        self.rec.expand_bus_(k_dim, gen=gen)
        self.ffn.expand_bus_(k_dim, gen=gen)
        self.d_model += int(k_dim)

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        self.rec.shrink_bus_(keep_idx)
        self.ffn.shrink_bus_(keep_idx)
        self.d_model = len(keep_idx)


class V7ExpressionPlane(nn.Module):
    """Pluggable expression plane `D`: byte emb -> causal conv -> parallel scan -> cross-attn -> blocks -> logits."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        head_dim: int,
        work_buffer_cap: int,
        n_expr_layers: int,
        serial_hidden_mult: float,
        recurrence: Literal["gated_deltanet"] = ("gated_deltanet"),
        conv_kernel: int = 4,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        self.work_buffer_cap = int(work_buffer_cap)
        self.serial_hidden_mult = float(serial_hidden_mult)
        self.recurrence_kind: str = str(recurrence)
        self.grad_checkpointing: bool = False

        self.expr_byte_emb = nn.Embedding(self.vocab_size, self.d_model, dtype=dtype)
        self.conv = CausalDepthwiseConv1d(self.d_model, kernel_size=conv_kernel, dtype=dtype)

        self.recurrence: ExprRecurrenceModule = _build_expr_recurrence(
            recurrence, self.d_model, self.head_dim, dtype=dtype
        )

        self.ctx_q = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.ctx_k_h = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.ctx_k_u = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.ctx_v_h = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.ctx_v_u = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.ctx_out = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        n_heads = self.d_model // self.head_dim
        self.ctx_rel_bias = nn.Parameter(torch.zeros(n_heads, self.work_buffer_cap, dtype=dtype))

        h_dim = max(self.d_model, int(round(self.d_model * self.serial_hidden_mult)))
        self.expr_layers = nn.ModuleList(
            [
                V7ExprBlock(
                    self.d_model,
                    self.head_dim,
                    h_dim,
                    recurrence=recurrence,
                    neutral=(i > 0),
                    dtype=dtype,
                )
                for i in range(max(0, int(n_expr_layers)))
            ]
        )
        self.expr_lm_head = MatryoshkaLinear(self.d_model, self.vocab_size, bias=True, dtype=dtype)

    @property
    def n_heads(self) -> int:
        return self.d_model // self.head_dim

    def init_single_state(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.recurrence.init_single_state(device=device, dtype=dtype)

    def init_layer_states(self, *, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        return [
            cast(V7ExprBlock, blk).init_single_state(device=device, dtype=dtype)
            for blk in self.expr_layers
        ]

    def apply_expr_layers(
        self,
        x: torch.Tensor,
        *,
        d_active: int,
        eff_gates: Sequence[torch.Tensor | float],
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        d_ref: float,
        energy_ratio: float,
    ) -> torch.Tensor:
        out = x if dead_mask is None else x * dead_mask
        use_ckpt = bool(self.grad_checkpointing and self.training and torch.is_grad_enabled())
        for idx, blk_m in enumerate(self.expr_layers):
            g: torch.Tensor | float = eff_gates[idx] if idx < len(eff_gates) else 1.0
            if not isinstance(g, torch.Tensor) and float(g) <= 0.0:
                continue
            blk = cast(V7ExprBlock, blk_m)
            if use_ckpt:

                def _run_expr_block(
                    x_in: torch.Tensor,
                    gate_in: torch.Tensor | float,
                    bg_v: torch.Tensor | None,
                    dm_t: torch.Tensor | None,
                    _blk: V7ExprBlock = blk,
                ) -> torch.Tensor:
                    return _blk.forward_seq(
                        x_in,
                        d_active=d_active,
                        gate=gate_in,
                        bus_gate_vec=bg_v,
                        dead_mask=dm_t,
                        d_ref=d_ref,
                        energy_ratio=energy_ratio,
                    )

                out = cast(
                    torch.Tensor,
                    torch_checkpoint(
                        _run_expr_block,
                        out,
                        g,
                        bus_gate_vec,
                        dead_mask,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    ),
                )
            else:
                out = blk.forward_seq(
                    out,
                    d_active=d_active,
                    gate=g,
                    bus_gate_vec=bus_gate_vec,
                    dead_mask=dead_mask,
                    d_ref=d_ref,
                    energy_ratio=energy_ratio,
                )
        return out

    def apply_expr_layers_single(
        self,
        x: torch.Tensor,
        prev_layer_states: Sequence[torch.Tensor] | None,
        *,
        d_active: int,
        eff_gates: Sequence[torch.Tensor | float],
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        d_ref: float,
        energy_ratio: float,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        out = x if dead_mask is None else x * dead_mask
        nxt_states: list[torch.Tensor] = []
        for idx, blk_m in enumerate(self.expr_layers):
            blk = cast(V7ExprBlock, blk_m)
            st_i = (
                prev_layer_states[idx]
                if prev_layer_states is not None and idx < len(prev_layer_states)
                else blk.init_single_state(device=x.device, dtype=x.dtype)
            )
            g: torch.Tensor | float = eff_gates[idx] if idx < len(eff_gates) else 1.0
            if not isinstance(g, torch.Tensor) and float(g) <= 0.0:
                nxt_states.append(st_i)
                continue
            out, nxt_st = blk.step_single(
                out,
                st_i,
                d_active=d_active,
                gate=g,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
                d_ref=d_ref,
                energy_ratio=energy_ratio,
            )
            nxt_states.append(nxt_st)
        return out, nxt_states

    def forward_seq(
        self,
        byte_ids: torch.Tensor,
        h_per_byte: torch.Tensor,
        h_wb_in: torch.Tensor,
        u_wb_in: torch.Tensor,
        *,
        goal_per_byte: torch.Tensor | None,
        eff_cap: int,
        ec_rel_bias: torch.Tensor,
        d_active: int,
        d_ref: float,
        energy_ratio: float,
        patch_size: int,
        eff_expr_gates: Sequence[torch.Tensor | float],
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len = byte_ids.shape
        n_patches = int(h_wb_in.shape[1])
        dev, dt = h_per_byte.device, h_per_byte.dtype
        nh_a = d_active // self.head_dim
        hd = self.head_dim

        b_embs = self.expr_byte_emb(byte_ids)[..., :d_active]
        expr_in = b_embs + h_per_byte
        if goal_per_byte is not None:
            expr_in = expr_in + goal_per_byte
        if bus_gate_vec is not None:
            expr_in = expr_in * bus_gate_vec
        conv_out = self.conv.forward_seq(expr_in, d_active=d_active)
        if dead_mask is not None:
            conv_out = conv_out * dead_mask

        use_ckpt = bool(self.grad_checkpointing and self.training and torch.is_grad_enabled())

        def _run_base_recurrence(
            x_in: torch.Tensor,
            bg_v: torch.Tensor | None,
            dm_t: torch.Tensor | None,
        ) -> torch.Tensor:
            h0 = self.recurrence.init_batch_state(bsz, d_active, device=dev, dtype=dt)
            return self.recurrence.forward_seq(
                x_in,
                h0,
                d_active=d_active,
                bus_gate_vec=bg_v,
                dead_mask=dm_t,
                s0_is_zero=True,
            )

        if use_ckpt:
            dec_seq = cast(
                torch.Tensor,
                torch_checkpoint(
                    _run_base_recurrence,
                    conv_out,
                    bus_gate_vec,
                    dead_mask,
                    use_reentrant=False,
                    preserve_rng_state=False,
                ),
            )
        else:
            dec_seq = _run_base_recurrence(conv_out, bus_gate_vec, dead_mask)

        def _run_cross_event_attn(
            dec_in: torch.Tensor,
            h_wb: torch.Tensor,
            u_wb: torch.Tensor,
            ec_rb_in: torch.Tensor,
            bg_v: torch.Tensor | None,
        ) -> torch.Tensor:
            dec_n = scale_floor_norm_v7(dec_in, d_ref=d_ref, energy_ratio=energy_ratio)
            q_ec = (
                self.ctx_q(dec_n, in_dim=d_active, out_dim=d_active)
                .reshape(bsz, seq_len, nh_a, hd)
                .transpose(1, 2)
            )
            w_kh = torch.cat(
                [
                    self.ctx_k_h.weight[:d_active, :d_active],
                    self.ctx_v_h.weight[:d_active, :d_active],
                ],
                dim=0,
            )
            w_ku = torch.cat(
                [
                    self.ctx_k_u.weight[:d_active, :d_active],
                    self.ctx_v_u.weight[:d_active, :d_active],
                ],
                dim=0,
            )
            kv_ec = F.linear(h_wb, w_kh) + F.linear(u_wb, w_ku)
            k_ec, v_ec = kv_ec.reshape(bsz, n_patches, 2, nh_a, hd).permute(2, 0, 3, 1, 4).unbind(0)
            if bg_v is not None:
                hg = bg_v.reshape(1, nh_a, 1, hd)
                q_ec = q_ec * hg
                k_ec = k_ec * hg
                v_ec = v_ec * hg

            ec_mask, ec_clamped = _get_ec_masks(seq_len, n_patches, patch_size, eff_cap, dev)
            neg_inf = torch.finfo(q_ec.dtype).min
            ec_rb = ec_rb_in if ec_rb_in.dtype == q_ec.dtype else ec_rb_in.to(dtype=q_ec.dtype)
            attn_bias = torch.where(
                ec_mask.unsqueeze(0),
                ec_rb[:nh_a, ec_clamped],
                torch.full((), neg_inf, device=dev, dtype=q_ec.dtype),
            ).unsqueeze(0)
            ec_ctx = (
                F.scaled_dot_product_attention(
                    q_ec, k_ec, v_ec, attn_mask=attn_bias, scale=1.0 / math.sqrt(float(hd))
                )
                .transpose(1, 2)
                .reshape(bsz, seq_len, d_active)
            )
            out_proj = cast(torch.Tensor, self.ctx_out(ec_ctx, in_dim=d_active, out_dim=d_active))
            if bg_v is not None:
                out_proj = out_proj * bg_v
            return out_proj

        if use_ckpt:
            ec_proj = cast(
                torch.Tensor,
                torch_checkpoint(
                    _run_cross_event_attn,
                    dec_seq,
                    h_wb_in,
                    u_wb_in,
                    ec_rel_bias,
                    bus_gate_vec,
                    use_reentrant=False,
                    preserve_rng_state=False,
                ),
            )
        else:
            ec_proj = _run_cross_event_attn(dec_seq, h_wb_in, u_wb_in, ec_rel_bias, bus_gate_vec)

        dec_out = self.apply_expr_layers(
            dec_seq + ec_proj,
            d_active=d_active,
            eff_gates=eff_expr_gates,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            d_ref=d_ref,
            energy_ratio=energy_ratio,
        )
        return cast(torch.Tensor, self.expr_lm_head(dec_out, in_dim=d_active))

    def step_single(
        self,
        prev_byte_id: int,
        h_agg: torch.Tensor,
        goal_in: torch.Tensor,
        prev_dec_h: torch.Tensor,
        conv_buf: torch.Tensor,
        h_seq_wb: torch.Tensor,
        u_seq_wb: torch.Tensor,
        *,
        prev_layer_states: Sequence[torch.Tensor] | None = None,
        ec_rel_bias: torch.Tensor,
        d_active: int,
        d_ref: float,
        energy_ratio: float,
        eff_expr_gates: Sequence[torch.Tensor | float],
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        dev = h_agg.device
        nh_a = d_active // self.head_dim
        hd = self.head_dim
        b_emb = self.expr_byte_emb(torch.tensor(int(prev_byte_id), device=dev, dtype=torch.long))[
            :d_active
        ]
        expr_in = b_emb + h_agg + goal_in
        if bus_gate_vec is not None:
            expr_in = expr_in * bus_gate_vec
        conv_out, nxt_conv_buf = self.conv.step_single(expr_in, conv_buf, d_active=d_active)
        if dead_mask is not None:
            conv_out = conv_out * dead_mask
        nxt_dec_a, nxt_dec_full = self.recurrence.step_single_with_state(
            conv_out,
            prev_dec_h,
            d_active=d_active,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )

        q_in = (
            scale_floor_norm_v7(nxt_dec_a, d_ref=d_ref, energy_ratio=energy_ratio)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        q_ec = (
            self.ctx_q(q_in, in_dim=d_active, out_dim=d_active)
            .reshape(1, 1, nh_a, hd)
            .transpose(1, 2)
        )
        k_len = int(h_seq_wb.shape[1])
        k_ec = (
            (
                self.ctx_k_h(h_seq_wb, in_dim=d_active, out_dim=d_active)
                + self.ctx_k_u(u_seq_wb, in_dim=d_active, out_dim=d_active)
            )
            .reshape(1, k_len, nh_a, hd)
            .transpose(1, 2)
        )
        v_ec = (
            (
                self.ctx_v_h(h_seq_wb, in_dim=d_active, out_dim=d_active)
                + self.ctx_v_u(u_seq_wb, in_dim=d_active, out_dim=d_active)
            )
            .reshape(1, k_len, nh_a, hd)
            .transpose(1, 2)
        )
        if bus_gate_vec is not None:
            hg = bus_gate_vec.reshape(1, nh_a, 1, hd)
            q_ec = q_ec * hg
            k_ec = k_ec * hg
            v_ec = v_ec * hg
        rel_idx = torch.arange(k_len - 1, -1, -1, device=dev, dtype=torch.long)
        rel_b = ec_rel_bias[:nh_a, rel_idx].unsqueeze(0).unsqueeze(2)
        ec_ctx = (
            F.scaled_dot_product_attention(
                q_ec, k_ec, v_ec, attn_mask=rel_b, scale=1.0 / math.sqrt(float(hd))
            )
            .transpose(1, 2)
            .reshape(d_active)
        )
        ec_proj = self.ctx_out(ec_ctx, in_dim=d_active, out_dim=d_active)
        if bus_gate_vec is not None:
            ec_proj = ec_proj * bus_gate_vec
        dec_out, nxt_layer_states = self.apply_expr_layers_single(
            nxt_dec_a + ec_proj,
            prev_layer_states,
            d_active=d_active,
            eff_gates=eff_expr_gates,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            d_ref=d_ref,
            energy_ratio=energy_ratio,
        )
        logits = self.expr_lm_head(dec_out, in_dim=d_active)
        return logits, nxt_dec_full, nxt_conv_buf, nxt_layer_states

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        k_dim = int(k_dim)
        if k_dim <= 0:
            return
        if k_dim % self.head_dim != 0:
            raise ValueError(f"k_dim={k_dim} must be divisible by head_dim={self.head_dim}")
        dev, dt = self.expr_byte_emb.weight.device, self.expr_byte_emb.weight.dtype
        d_old = self.d_model
        d_new = d_old + k_dim
        new_emb = nn.Embedding(self.vocab_size, d_new, dtype=dt).to(dev)
        new_emb.weight.zero_()
        new_emb.weight[:, :d_old].copy_(self.expr_byte_emb.weight.detach())
        self.expr_byte_emb = new_emb

        self.conv.expand_bus_(k_dim)
        self.recurrence.expand_bus_(k_dim, gen=gen)

        for attr in ("ctx_q", "ctx_k_h", "ctx_k_u", "ctx_v_h", "ctx_v_u", "ctx_out"):
            cast(MatryoshkaLinear, getattr(self, attr)).expand_square_(k_dim, ur_std=0.02, gen=gen)

        k_heads = k_dim // self.head_dim
        old_bias = self.ctx_rel_bias.detach()
        new_bias = torch.zeros(self.n_heads + k_heads, old_bias.shape[1], device=dev, dtype=dt)
        new_bias[: self.n_heads].copy_(old_bias)
        self.ctx_rel_bias = nn.Parameter(new_bias)

        for blk in self.expr_layers:
            cast(V7ExprBlock, blk).expand_bus_(k_dim, gen=gen)

        # Non-zero small init on new LM head input cols breaks Step-1 gradient symmetry
        self.expr_lm_head.expand_in_(k_dim, init_std=0.02, gen=gen)
        self.d_model = d_new

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(
            list(keep_idx), device=self.expr_byte_emb.weight.device, dtype=torch.long
        )
        d_new = int(idx_t.numel())
        dt = self.expr_byte_emb.weight.dtype
        new_emb = nn.Embedding(self.vocab_size, d_new, dtype=dt).to(idx_t.device)
        new_emb.weight.copy_(self.expr_byte_emb.weight.detach().index_select(1, idx_t))
        self.expr_byte_emb = new_emb

        self.conv.shrink_bus_(keep_idx)
        self.recurrence.shrink_bus_(keep_idx)
        for attr in ("ctx_q", "ctx_k_h", "ctx_k_u", "ctx_v_h", "ctx_v_u", "ctx_out"):
            cast(MatryoshkaLinear, getattr(self, attr)).shrink_square_(keep_idx)

        keep_heads = [idx // self.head_dim for idx in keep_idx[:: self.head_dim]]
        ht = torch.tensor(keep_heads, device=idx_t.device, dtype=torch.long)
        self.ctx_rel_bias = nn.Parameter(self.ctx_rel_bias.detach().index_select(0, ht).clone())
        for blk in self.expr_layers:
            cast(V7ExprBlock, blk).shrink_bus_(keep_idx)
        self.expr_lm_head.shrink_in_(keep_idx)
        self.d_model = d_new

    @torch.no_grad()
    def expand_window_(self, add_patches: int, *, bias_init: float = -14.0) -> None:
        if add_patches <= 0:
            return
        old_cap = int(self.ctx_rel_bias.shape[1])
        new_cap = old_cap + int(add_patches)
        out = torch.full(
            (self.n_heads, new_cap),
            float(bias_init),
            device=self.ctx_rel_bias.device,
            dtype=self.ctx_rel_bias.dtype,
        )
        out[:, :old_cap].copy_(self.ctx_rel_bias.detach())
        self.ctx_rel_bias = nn.Parameter(out)
        self.work_buffer_cap = new_cap

    @torch.no_grad()
    def shrink_window_(self, new_cap: int) -> None:
        self.ctx_rel_bias = nn.Parameter(self.ctx_rel_bias.detach()[:, : int(new_cap)].clone())
        self.work_buffer_cap = int(new_cap)

    @torch.no_grad()
    def grow_expr_layer_neutral_(self, *, hidden_mult: float | None = None) -> int:
        mult = float(self.serial_hidden_mult if hidden_mult is None else hidden_mult)
        h_dim = max(self.d_model, int(round(self.d_model * mult)))
        dev = self.expr_lm_head.weight.device
        dt = self.expr_lm_head.weight.dtype
        new_idx = len(self.expr_layers)
        self.expr_layers.append(
            V7ExprBlock(
                self.d_model,
                self.head_dim,
                h_dim,
                recurrence=cast(
                    Literal["gated_deltanet"],
                    self.recurrence_kind,
                ),
                neutral=True,
                dtype=dt,
            ).to(dev)
        )
        return new_idx

    @torch.no_grad()
    def prune_expr_layer_exact_(self, layer_idx: int, *, min_layers: int = 1) -> bool:
        n = len(self.expr_layers)
        if n <= max(0, int(min_layers)) or not (0 <= layer_idx < n):
            return False
        del self.expr_layers[layer_idx]
        return True
