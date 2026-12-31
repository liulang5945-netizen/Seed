"""Unified 3D Event Graph Core for Taiji v8 - the clean cut (V8-only micro growth).

Extracted from the proven v7 3D-vectorized core (owner ruling 2026-12-13, design
v1.6 R31) with the V7 micro-patch chain surgically removed: the zero-born
`grow_units_neutral_` and the locked `grow_units_split_` (R-side) are GONE.  The
only micro birth in V8 is the Theorem-1 P-side credit antisymmetric split
(`grow_units_split_p_`: exact R clone, p_+- = 1/2 p* +- alpha d_p, W_out halved
on both rows), with its twin registry and the twin-pair-scoped merge
(`merge_units_pair_`, M34: only registered twin pairs merge losslessly).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from taiji.v8.elastic import (
    MatryoshkaLinear,
    rand_tensor,
    scale_floor_norm_v7,
)

__all__ = [
    "V7ByteTextOrgan",
    "V7AdditiveResidualGroup",
    "V7EventGraphCore",
    "compute_event_core_p_decorr_loss",
]


def _safe_lerp(start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Mixed-dtype-safe linear interpolation `(1 - weight) * start + weight * end`."""
    if start.dtype == end.dtype == weight.dtype:
        return torch.lerp(start, end, weight)
    dt = torch.promote_types(start.dtype, torch.promote_types(end.dtype, weight.dtype))
    return torch.lerp(start.to(dt), end.to(dt), weight.to(dt))


@torch.no_grad()
def _expand_group_square(
    param: nn.Parameter,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> nn.Parameter:
    """Expand `(G, d, d) -> (G, d+k, d+k)` so `[x, 0] @ W` equals `[x @ W_old, 0]`."""
    dev, dt = param.device, param.dtype
    g_cnt, d_old, _ = param.shape
    d_new = d_old + k_dim
    eff_std = 0.0 if float(param.detach().abs().max().item()) == 0.0 else float(ur_std)
    out = torch.zeros(g_cnt, d_new, d_new, device=dev, dtype=dt)
    out[:, :d_old, :d_old].copy_(param.detach())
    out[:, d_old:, :d_old].copy_(
        rand_tensor((g_cnt, k_dim, d_old), std=eff_std, gen=gen, device=dev, dtype=dt)
    )
    return nn.Parameter(out)


@torch.no_grad()
def _expand_group_vec_d(param: nn.Parameter, k_dim: int, *, fill: float = 0.0) -> nn.Parameter:
    dev, dt = param.device, param.dtype
    g_cnt, d_old = param.shape
    out = torch.full((g_cnt, d_old + k_dim), float(fill), device=dev, dtype=dt)
    out[:, :d_old].copy_(param.detach())
    return nn.Parameter(out)


@torch.no_grad()
def _shrink_group_square(param: nn.Parameter, keep_t: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(param.detach().index_select(1, keep_t).index_select(2, keep_t).clone())


class V7ByteTextOrgan(nn.Module):
    """Native UTF-8 byte text organ with Matryoshka bus output & V5/V6 warmstart."""

    def __init__(
        self,
        *,
        vocab_size: int = 259,
        byte_emb_dim: int = 64,
        d_model: int = 224,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.byte_emb_dim = int(byte_emb_dim)
        self.d_model = int(d_model)
        self.byte_emb = nn.Embedding(self.vocab_size, self.byte_emb_dim, dtype=dtype)
        self.conv1 = nn.Conv1d(
            self.byte_emb_dim, self.byte_emb_dim, kernel_size=3, padding=0, dtype=dtype
        )
        self.to_event = MatryoshkaLinear(self.byte_emb_dim, self.d_model, bias=True, dtype=dtype)

    def encode_bytes(self, byte_ids: torch.Tensor, *, d_active: int | None = None) -> torch.Tensor:
        emb = self.byte_emb(byte_ids)
        orig_prefix = emb.shape[:-2]
        seq_len = emb.shape[-2]
        flat = emb.reshape(-1, seq_len, self.byte_emb_dim).transpose(1, 2)
        feat = F.silu(self.conv1(F.pad(flat, (2, 0)))).transpose(1, 2)
        d_out = self.d_model if d_active is None else min(int(d_active), self.d_model)
        summary = self.to_event(feat.mean(dim=1), out_dim=d_out)
        return cast(torch.Tensor, summary.reshape(*orig_prefix, d_out))

    def encode_patches(
        self,
        byte_ids: torch.Tensor,
        *,
        patch_size: int = 4,
        d_active: int | None = None,
    ) -> torch.Tensor:
        squeeze_out = byte_ids.ndim == 1
        b_in = byte_ids.unsqueeze(0) if squeeze_out else byte_ids
        if b_in.ndim != 2:
            raise ValueError(f"Expected 1D or 2D byte_ids, got {tuple(byte_ids.shape)}")
        bsz, seq_len = b_in.shape
        p_sz = max(1, int(patch_size))
        emb = self.byte_emb(b_in)
        flat = emb.transpose(1, 2)
        conv_feat = F.silu(self.conv1(F.pad(flat, (2, 0)))).transpose(1, 2)
        n_patches = (seq_len + p_sz - 1) // p_sz
        pad_len = n_patches * p_sz - seq_len
        conv_padded = F.pad(conv_feat, (0, 0, 0, pad_len)) if pad_len > 0 else conv_feat
        patch_means = conv_padded.reshape(bsz, n_patches, p_sz, self.byte_emb_dim).mean(dim=2)
        d_out = self.d_model if d_active is None else min(int(d_active), self.d_model)
        u_patches = self.to_event(patch_means, out_dim=d_out)
        return cast(torch.Tensor, u_patches.squeeze(0) if squeeze_out else u_patches)

    @torch.no_grad()
    def expand_bus_(self, k_dim: int) -> None:
        self.to_event.expand_out_(k_dim, zero_init=True)
        self.d_model += int(k_dim)

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        self.to_event.shrink_out_(keep_idx)
        self.d_model = len(keep_idx)

    @torch.no_grad()
    def warmstart_from_organ_(self, src_organ: nn.Module) -> dict[str, Any]:
        """Copy compatible `byte_emb`, `conv1`, and prefix `to_event` weights from V5/V6."""
        copied: list[str] = []
        src_sd = src_organ.state_dict()
        for key, dst_param in (
            ("byte_emb.weight", self.byte_emb.weight),
            ("conv1.weight", self.conv1.weight),
            ("conv1.bias", self.conv1.bias),
        ):
            src_t = src_sd.get(key)
            if (
                dst_param is not None
                and isinstance(src_t, torch.Tensor)
                and tuple(src_t.shape) == tuple(dst_param.shape)
            ):
                dst_param.copy_(src_t.to(device=dst_param.device, dtype=dst_param.dtype))
                copied.append(key)
        src_w = src_sd.get("to_event.weight")
        if isinstance(src_w, torch.Tensor) and src_w.shape[1] == self.to_event.weight.shape[1]:
            k_rows = min(int(src_w.shape[0]), int(self.to_event.weight.shape[0]))
            self.to_event.weight.zero_()
            self.to_event.weight[:k_rows, :].copy_(
                src_w[:k_rows, :].to(
                    device=self.to_event.weight.device, dtype=self.to_event.weight.dtype
                )
            )
            copied.append(f"to_event.weight[:{k_rows}]")
        src_b = src_sd.get("to_event.bias")
        if self.to_event.bias is not None and isinstance(src_b, torch.Tensor):
            k_rows = min(int(src_b.shape[0]), int(self.to_event.bias.shape[0]))
            self.to_event.bias.zero_()
            self.to_event.bias[:k_rows].copy_(
                src_b[:k_rows].to(device=self.to_event.bias.device, dtype=self.to_event.bias.dtype)
            )
            copied.append(f"to_event.bias[:{k_rows}]")
        return {"copied_keys": copied, "copied_count": len(copied)}


class V7AdditiveResidualGroup(nn.Module):
    """Matryoshka continuous-time additive parallel residual group."""

    def __init__(
        self,
        d_model: int,
        tau_init: float = 32.0,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tau_init = float(tau_init)
        self.in_h = MatryoshkaLinear(self.d_model, self.d_model, bias=True, dtype=dtype)
        self.in_u = MatryoshkaLinear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.out_proj = MatryoshkaLinear(
            self.d_model, self.d_model, bias=False, zero_init=True, dtype=dtype
        )
        self.decay_rate = nn.Parameter(
            torch.full((self.d_model,), 1.0 / max(self.tau_init, 1e-2), dtype=dtype)
        )

    def step(
        self,
        prev_h: torch.Tensor,
        u_in: torch.Tensor,
        dt: float,
        *,
        d_active: int | None = None,
        d_ref: float,
        energy_ratio: float = 1.0,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_a = int(u_in.shape[-1]) if d_active is None else min(int(d_active), self.d_model)
        if dt > 0.0:
            decayed = prev_h * torch.exp(-F.softplus(self.decay_rate[:d_a]) * dt)
        else:
            decayed = prev_h
        nxt = torch.tanh(
            self.in_h(
                scale_floor_norm_v7(decayed, d_ref=d_ref, energy_ratio=energy_ratio),
                in_dim=d_a,
                out_dim=d_a,
            )
            + self.in_u(u_in, in_dim=d_a, out_dim=d_a)
        )
        if dead_mask is not None:
            nxt = nxt * dead_mask
        if bus_gate_vec is not None:
            nxt = nxt * bus_gate_vec
        delta = self.out_proj(nxt, in_dim=d_a, out_dim=d_a)
        if bus_gate_vec is not None:
            delta = delta * bus_gate_vec
        return nxt, delta

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        self.in_h.expand_square_(k_dim, ur_std=0.02, gen=gen)
        self.in_u.expand_square_(k_dim, ur_std=0.02, gen=gen)
        self.out_proj.expand_square_(k_dim, ur_std=0.02, gen=gen)
        new_rate = torch.full(
            (self.d_model + k_dim,),
            1.0 / max(self.tau_init, 1e-2),
            device=self.decay_rate.device,
            dtype=self.decay_rate.dtype,
        )
        new_rate[: self.d_model].copy_(self.decay_rate.detach())
        self.decay_rate = nn.Parameter(new_rate)
        self.d_model += int(k_dim)

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        idx_t = torch.tensor(list(keep_idx), device=self.decay_rate.device, dtype=torch.long)
        self.in_h.shrink_square_(keep_idx)
        self.in_u.shrink_square_(keep_idx)
        self.out_proj.shrink_square_(keep_idx)
        self.decay_rate = nn.Parameter(self.decay_rate.detach().index_select(0, idx_t).clone())
        self.d_model = len(keep_idx)


def _uniform_linear_param(
    shape: tuple[int, ...], bound: float, *, dtype: torch.dtype
) -> nn.Parameter:
    """Create a parameter matching PyTorch nn.Linear uniform U(-bound, +bound) variance."""
    b = float(bound)
    return nn.Parameter(torch.empty(shape, dtype=dtype).uniform_(-b, b))


class V7EventGraphCore(nn.Module):
    """Unified 3D-packed multi-group Event Graph core shared by Stage-1 and live `op_event_jump`.

    Fixes in v7:
      - Inter-group attention uses fixed `head_dim` (default 32) so attention scaling
        `1 / sqrt(head_dim)` never attenuates as `d_model` grows.
      - Contiguous prefix slicing `[:d_active]` yields quadratic Matryoshka compute savings.
      - Anchors (`anc_*`) run in cognitive width `d_cog` (decoupled from `bus_dim` growth),
        eliminating quadratic Stage-1 bloat when widening `d_model`.
      - Unit saliency permutation `reorder_units_by_saliency_` moves top units to prefix `[:au]`.
    """

    def __init__(
        self,
        *,
        n_groups: int,
        d_model: int,
        head_dim: int,
        d_cog: int,
        u_per_group: int,
        rec_rank: int,
        p_drives: int,
        taus: Sequence[float],
        gamma_min: float = 1e-4,
        gamma_max: float = 20.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        self.d_cog = int(d_cog)
        self.p_drives = int(p_drives)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.grad_checkpointing: bool = False
        self.grad_checkpoint_chunk: int = 16

        self.u_counts: list[int] = [int(u_per_group) for _ in range(self.n_groups)]
        self.r_counts: list[int] = [int(rec_rank) for _ in range(self.n_groups)]
        self.u_max = max(self.u_counts)
        self.r_max = max(self.r_counts)
        self.unit_ids: list[list[str]] = [
            [f"g{gi}_u{i}" for i in range(self.u_counts[gi])] for gi in range(self.n_groups)
        ]
        self.rank_ids: list[list[str]] = [
            [f"g{gi}_r{i}" for i in range(self.r_counts[gi])] for gi in range(self.n_groups)
        ]
        # V8 twin registry (Theorem-1 births only).  Records are keyed by STRING
        # unit ids, never slots: compaction and saliency reordering reindex units,
        # so slot-keyed records would silently go stale.  The controller reads it
        # for the merge settlement and the lineage guard; the capsule persists it
        # through the same channel as ``unit_ids`` (INV-2).
        self.twin_pairs: list[dict[str, Any]] = []
        self._birth_seq: int = 0

        G = self.n_groups
        d = self.d_model
        dc = self.d_cog
        u_m = self.u_max
        r_m = self.r_max
        s_d = 1.0 / math.sqrt(max(1, d))
        s_c = 1.0 / math.sqrt(max(1, dc))

        # 3D (G, in_d, out_d) cross-group attention & bus projections
        self.W_k = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_v = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_qh = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_qu = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_qg = _uniform_linear_param((G, d, d), s_d, dtype=dtype)

        self.W_ph = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_pu = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_pm = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_pg = _uniform_linear_param((G, d, d), s_d, dtype=dtype)

        # Aux & cognitive ports (all routed via cognitive space d_cog -> bus d)
        self.W_p_act = _uniform_linear_param((G, dc, d), s_c, dtype=dtype)
        self.W_p_time = _uniform_linear_param((G, dc, d), s_c, dtype=dtype)
        self.W_p_src = _uniform_linear_param((G, dc, d), s_c, dtype=dtype)
        self.W_p_re = _uniform_linear_param((G, dc, d), s_c, dtype=dtype)
        self.W_p_drives = _uniform_linear_param(
            (G, self.p_drives, d), 1.0 / math.sqrt(max(1, self.p_drives)), dtype=dtype
        )

        # Gate L & direct transition W on d_model
        self.W_l = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.L_bias = nn.Parameter(torch.zeros(G, d, dtype=dtype))
        self.W_w = _uniform_linear_param((G, d, d), s_d, dtype=dtype)
        self.W_bias = nn.Parameter(torch.zeros(G, d, dtype=dtype))

        # Recurrent units & low-rank bottlenecks
        self.R = nn.Parameter(torch.randn(G, d, u_m, dtype=dtype) * s_d)
        self.C_proj = nn.Parameter(torch.randn(G, d, u_m, dtype=dtype) * s_d)
        self.c_bias = nn.Parameter(torch.zeros(G, u_m, dtype=dtype))
        self.W_out = nn.Parameter(
            torch.randn(G, u_m, r_m, dtype=dtype) * (1.0 / math.sqrt(max(1, u_m)))
        )
        self.W_in = nn.Parameter(
            torch.randn(G, r_m, u_m, dtype=dtype) * (1.0 / math.sqrt(max(1, r_m)))
        )
        self.P = nn.Parameter(torch.randn(G, u_m, d, dtype=dtype) * (1.0 / math.sqrt(max(1, u_m))))
        self.b_raw = nn.Parameter(torch.zeros(G, u_m, dtype=dtype))
        self.eta_raw = nn.Parameter(torch.full((G, u_m), -1.0, dtype=dtype))

        # Decoupled cognitive-width anchors (d_cog) feeding continuous flow targets
        self.anc_u = _uniform_linear_param((G, dc, dc), s_c, dtype=dtype)
        self.anc_goal = _uniform_linear_param((G, dc, dc), s_c, dtype=dtype)
        self.anc_re = _uniform_linear_param((G, dc, dc), s_c, dtype=dtype)
        self.anc_time = _uniform_linear_param((G, dc, dc), s_c, dtype=dtype)
        self.anc_h = _uniform_linear_param((G, dc, dc), s_c, dtype=dtype)
        self.M_h = _uniform_linear_param((G, dc, d), s_c, dtype=dtype)
        self.M_z = nn.Parameter(torch.randn(G, dc, u_m, dtype=dtype) * s_c)

        # Time-constant decay rates per timescale group
        gh_logits: list[float] = []
        for gi in range(G):
            tau_i = float(taus[gi]) if gi < len(taus) else 10.0**gi
            init_r = max(min(1.0 / max(tau_i, 1e-2), self.gamma_max - 1e-4), self.gamma_min + 1e-4)
            frac = (init_r - self.gamma_min) / max(self.gamma_max - self.gamma_min, 1e-6)
            logit = math.log(max(frac, 1e-6) / max(1.0 - frac, 1e-6))
            gh_logits.append(logit)
        self._init_gamma_logits: list[float] = gh_logits

        self.gamma_h_raw = nn.Parameter(
            torch.tensor(gh_logits, dtype=dtype).unsqueeze(1).expand(G, d).clone()
        )
        self.gamma_z_raw = nn.Parameter(
            torch.tensor(gh_logits, dtype=dtype).unsqueeze(1).expand(G, u_m).clone()
        )
        self.gamma_a_raw = nn.Parameter(
            torch.tensor(gh_logits, dtype=dtype).unsqueeze(1).expand(G, u_m).clone()
        )

    def rates_for_group(self, g_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        span = self.gamma_max - self.gamma_min
        u_g = self.u_counts[g_idx]
        gh = self.gamma_min + span * torch.sigmoid(self.gamma_h_raw[g_idx])
        gz = self.gamma_min + span * torch.sigmoid(self.gamma_z_raw[g_idx, :u_g])
        ga = self.gamma_min + span * torch.sigmoid(self.gamma_a_raw[g_idx, :u_g])
        return gh, gz, ga

    def _eff_limits(
        self, active_units: Sequence[int] | None
    ) -> tuple[list[int], int, int, torch.Tensor | None, torch.Tensor | None]:
        au = [
            (
                max(1, min(self.u_counts[gi], int(active_units[gi])))
                if (active_units is not None and gi < len(active_units))
                else self.u_counts[gi]
            )
            for gi in range(self.n_groups)
        ]
        u_m = max(au)
        r_m = max(self.r_counts)
        dev, dt = self.R.device, self.R.dtype
        same_u = all(val == u_m for val in au)
        same_r = all(val == r_m for val in self.r_counts)
        u_mask: torch.Tensor | None = None
        if not same_u:
            rows = []
            for cnt in au:
                row = torch.zeros(u_m, device=dev, dtype=dt)
                row[:cnt] = 1.0
                rows.append(row)
            u_mask = torch.stack(rows, dim=0).unsqueeze(1)  # (G, 1, u_m)
        r_mask: torch.Tensor | None = None
        if not same_r:
            r_rows = []
            for cnt in self.r_counts:
                row = torch.zeros(r_m, device=dev, dtype=dt)
                row[:cnt] = 1.0
                r_rows.append(row)
            r_mask = torch.stack(r_rows, dim=0).unsqueeze(1)  # (G, 1, r_m)
        return au, u_m, r_m, u_mask, r_mask

    def step_patch_batched(
        self,
        H: torch.Tensor,
        Z: torch.Tensor,
        A: torch.Tensor,
        q_static_p: torch.Tensor,
        x_static_p: torch.Tensor,
        *,
        KVQP_w: torch.Tensor,
        Pm_w: torch.Tensor,
        RCLW_w: torch.Tensor,
        W_out_w: torch.Tensor,
        W_in_w: torch.Tensor,
        P_w: torch.Tensor,
        c_b: torch.Tensor,
        L_b: torch.Tensor,
        W_b: torch.Tensor,
        b_s: torch.Tensor,
        eta_s: torch.Tensor,
        u_m: int,
        d_a: int,
        d_ref: float,
        energy_ratio: float = 1.0,
        res_delta: torch.Tensor | None = None,
        u_mask: torch.Tensor | None = None,
        r_mask: torch.Tensor | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
        inv_eff_d: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single unified EventJump step on `(G, B, ...)` shared by Stage-1 and live runtime."""
        bsz = int(H.shape[1])
        G = self.n_groups
        hd = self.head_dim
        nh = d_a // hd
        attn_scale = 1.0 / math.sqrt(float(hd))

        H_in = H if dead_mask is None else H * dead_mask
        H_n = scale_floor_norm_v7(H_in, d_ref=d_ref, energy_ratio=energy_ratio, inv_eff_d=inv_eff_d)
        K_st, V_st, q_h, ph = torch.bmm(H_n, KVQP_w).chunk(4, dim=-1)
        q_all = q_h + q_static_p
        if bus_gate_vec is not None:
            K_st = K_st * bus_gate_vec
            V_st = V_st * bus_gate_vec
            q_all = q_all * bus_gate_vec

        # Multi-head cross-group attention with fixed head_dim = 32 via 3D bmm
        k_b = K_st.reshape(G, bsz * nh, hd).transpose(0, 1)
        v_b = V_st.reshape(G, bsz * nh, hd).transpose(0, 1)
        q_b = q_all.reshape(G, bsz * nh, hd).transpose(0, 1)
        scores = torch.bmm(q_b, k_b.transpose(1, 2)) * attn_scale
        attn = F.softmax(scores, dim=-1)
        m_all = torch.bmm(attn, v_b).transpose(0, 1).reshape(G, bsz, d_a)

        xb = ph + torch.bmm(m_all, Pm_w) + x_static_p
        if bus_gate_vec is not None:
            xb = xb * bus_gate_vec

        rclw = torch.bmm(xb, RCLW_w)
        r_proj, c_proj, l_proj, w_proj = rclw.split([u_m, u_m, d_a, d_a], dim=-1)

        z_lat = torch.bmm(Z, W_out_w)
        if r_mask is not None:
            z_lat = z_lat * r_mask
        v_all = r_proj + torch.bmm(z_lat, W_in_w) - b_s * A
        c_g = torch.sigmoid(c_proj + c_b)
        Z_next = _safe_lerp(torch.tanh(v_all), Z, c_g)
        if u_mask is not None:
            Z_next = Z_next * u_mask
        A_next = _safe_lerp(A, Z_next, eta_s)
        if u_mask is not None:
            A_next = A_next * u_mask

        ell = torch.sigmoid(l_proj + L_b)
        cand_pre = w_proj + W_b + torch.bmm(Z_next, P_w)
        if res_delta is not None:
            cand_pre = cand_pre + res_delta.unsqueeze(0)
        if bus_gate_vec is not None:
            cand_pre = cand_pre * bus_gate_vec
        H_next = _safe_lerp(H_in, torch.tanh(cand_pre), ell)
        if dead_mask is not None:
            H_next = H_next * dead_mask
        return H_next, Z_next, A_next

    def prepare_packed_weights(
        self,
        *,
        d_a: int,
        u_m: int,
        r_m: int,
    ) -> tuple[torch.Tensor, ...]:
        KVQP_w = torch.cat(
            [
                self.W_k[:, :d_a, :d_a],
                self.W_v[:, :d_a, :d_a],
                self.W_qh[:, :d_a, :d_a],
                self.W_ph[:, :d_a, :d_a],
            ],
            dim=2,
        )
        Pm_w = self.W_pm[:, :d_a, :d_a]
        RCLW_w = torch.cat(
            [
                self.R[:, :d_a, :u_m],
                self.C_proj[:, :d_a, :u_m],
                self.W_l[:, :d_a, :d_a],
                self.W_w[:, :d_a, :d_a],
            ],
            dim=2,
        )
        W_out_w = self.W_out[:, :u_m, :r_m]
        W_in_w = self.W_in[:, :r_m, :u_m]
        P_w = self.P[:, :u_m, :d_a]
        c_b = self.c_bias[:, :u_m].unsqueeze(1)
        L_b = self.L_bias[:, :d_a].unsqueeze(1)
        W_b = self.W_bias[:, :d_a].unsqueeze(1)
        b_s = (2.0 * torch.sigmoid(self.b_raw[:, :u_m])).unsqueeze(1)
        eta_s = torch.sigmoid(self.eta_raw[:, :u_m]).unsqueeze(1)
        return KVQP_w, Pm_w, RCLW_w, W_out_w, W_in_w, P_w, c_b, L_b, W_b, b_s, eta_s

    def forward_sequence(
        self,
        u_patches: torch.Tensor,
        *,
        d_active: int,
        d_ref: float,
        energy_ratio: float = 1.0,
        active_units: Sequence[int] | None = None,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        goal_seq: torch.Tensor | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        residual_groups: nn.ModuleList | None = None,
        u_cog_fn: Any = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
    ]:
        """Vectorized patch sequence forward over `V7EventGraphCore`."""
        bsz, n_patches, d_a = u_patches.shape
        G = self.n_groups
        dev, dt = u_patches.device, u_patches.dtype
        state_dt = torch.promote_types(dt, self.R.dtype)
        au, u_m, r_m, u_mask, r_mask = self._eff_limits(active_units)

        def _expand_batch_pad(t: torch.Tensor, target_w: int) -> torch.Tensor:
            td = t.to(device=dev, dtype=state_dt)
            if td.ndim == 1:
                td = td.unsqueeze(0).expand(bsz, -1)
            td = td[..., :target_w]
            pad = target_w - int(td.shape[-1])
            return F.pad(td, (0, pad)) if pad > 0 else td

        if init_h is not None:
            H = torch.stack([_expand_batch_pad(t, d_a) for t in init_h], dim=0)  # (G, B, d_a)
            if dead_mask is not None:
                H = H * dead_mask
        else:
            H = torch.zeros(G, bsz, d_a, device=dev, dtype=state_dt)

        if init_z is not None:
            Z = torch.stack(
                [_expand_batch_pad(t[..., : au[gi]], u_m) for gi, t in enumerate(init_z)], dim=0
            )
            if u_mask is not None:
                Z = Z * u_mask
        else:
            Z = torch.zeros(G, bsz, u_m, device=dev, dtype=state_dt)

        if init_a is not None:
            A = torch.stack(
                [_expand_batch_pad(t[..., : au[gi]], u_m) for gi, t in enumerate(init_a)], dim=0
            )
            if u_mask is not None:
                A = A * u_mask
        else:
            A = torch.zeros(G, bsz, u_m, device=dev, dtype=state_dt)

        # Hoist static projections outside loop as a single 2D GEMM over u_patches (B, N_p, d_a)
        w_qp_2d = (
            torch.cat([self.W_qu[:, :d_a, :d_a], self.W_pu[:, :d_a, :d_a]], dim=0)
            .transpose(1, 2)
            .reshape(2 * G * d_a, d_a)
        )
        qp_all = F.linear(u_patches, w_qp_2d).view(bsz, n_patches, 2, G, d_a)
        q_static = qp_all[:, :, 0].permute(1, 2, 0, 3)
        x_static = qp_all[:, :, 1].permute(1, 2, 0, 3)
        if goal_seq is not None:
            w_qgpg_2d = (
                torch.cat([self.W_qg[:, :d_a, :d_a], self.W_pg[:, :d_a, :d_a]], dim=0)
                .transpose(1, 2)
                .reshape(2 * G * d_a, d_a)
            )
            qgpg_all = F.linear(goal_seq, w_qgpg_2d).view(bsz, n_patches, 2, G, d_a)
            q_static = q_static + qgpg_all[:, :, 0].permute(1, 2, 0, 3)
            x_static = x_static + qgpg_all[:, :, 1].permute(1, 2, 0, 3)

        if aux_inputs:
            cog_ports = {
                "action": self.W_p_act,
                "time": self.W_p_time,
                "source": self.W_p_src,
            }
            for k_name, pw in cog_ports.items():
                if k_name in aux_inputs:
                    vt = aux_inputs[k_name].to(device=dev, dtype=dt)
                    if u_cog_fn is not None:
                        vt = vt[..., :d_a]
                        if bus_gate_vec is not None:
                            vt = vt * bus_gate_vec
                        vt_c = u_cog_fn(vt)
                    else:
                        if int(vt.shape[-1]) != self.d_cog:
                            raise ValueError(
                                f"aux_inputs[{k_name!r}] expected trailing dim {self.d_cog} without u_cog_fn, got {vt.shape[-1]}"
                            )
                        vt_c = vt
                    if vt_c.ndim == 2:
                        vt_c = vt_c.unsqueeze(1).expand(bsz, n_patches, -1)
                    v_gb = vt_c.reshape(bsz * n_patches, self.d_cog).unsqueeze(0).expand(G, -1, -1)
                    x_static = x_static + torch.bmm(v_gb, pw[:, :, :d_a]).reshape(
                        G, bsz, n_patches, d_a
                    ).permute(2, 0, 1, 3)
            if "r_e" in aux_inputs:
                vt = aux_inputs["r_e"].to(device=dev, dtype=dt)
                if vt.ndim == 2:
                    vt = vt.unsqueeze(1).expand(bsz, n_patches, -1)
                v_gb = vt.reshape(bsz * n_patches, self.d_cog).unsqueeze(0).expand(G, -1, -1)
                x_static = x_static + torch.bmm(v_gb, self.W_p_re[:, :, :d_a]).reshape(
                    G, bsz, n_patches, d_a
                ).permute(2, 0, 1, 3)
            if "drives" in aux_inputs:
                vt = aux_inputs["drives"].to(device=dev, dtype=dt)
                if vt.ndim == 2:
                    vt = vt.unsqueeze(1).expand(bsz, n_patches, -1)
                v_gb = vt.reshape(bsz * n_patches, self.p_drives).unsqueeze(0).expand(G, -1, -1)
                x_static = x_static + torch.bmm(v_gb, self.W_p_drives[:, :, :d_a]).reshape(
                    G, bsz, n_patches, d_a
                ).permute(2, 0, 1, 3)

        packed = self.prepare_packed_weights(d_a=d_a, u_m=u_m, r_m=r_m)
        KVQP_w, Pm_w, RCLW_w, W_out_w, W_in_w, P_w, c_b, L_b, W_b, b_s, eta_s = packed

        has_res = residual_groups is not None and len(residual_groups) > 0
        res_states = (
            [
                torch.zeros(bsz, d_a, device=dev, dtype=state_dt)
                for _ in cast(nn.ModuleList, residual_groups)
            ]
            if has_res
            else []
        )
        res_seq_steps: list[torch.Tensor] = []
        h_steps: list[torch.Tensor] = []

        inv_eff_d_val = 1.0 / max(1.0, float(d_ref) * max(1e-3, min(1.0, float(energy_ratio))))
        inv_eff_d_t = u_patches.new_full((), inv_eff_d_val, dtype=torch.float32)

        step_fn = getattr(self, "_compiled_step_patch_fn", None) or self.step_patch_batched
        chunk_len = max(1, int(self.grad_checkpoint_chunk))
        use_ckpt = bool(
            self.grad_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not has_res
            and n_patches > chunk_len
        )
        if use_ckpt:
            q_contig = q_static.contiguous()
            x_contig = x_static.contiguous()

            def _run_patch_segment(
                h_in: torch.Tensor,
                z_in: torch.Tensor,
                a_in: torch.Tensor,
                q_chunk: torch.Tensor,
                x_chunk: torch.Tensor,
                kvqp_w: torch.Tensor,
                pm_w: torch.Tensor,
                rclw_w: torch.Tensor,
                w_out_w: torch.Tensor,
                w_in_w: torch.Tensor,
                p_w: torch.Tensor,
                c_b_t: torch.Tensor,
                l_b_t: torch.Tensor,
                w_b_t: torch.Tensor,
                b_s_t: torch.Tensor,
                eta_s_t: torch.Tensor,
                u_m_t: torch.Tensor | None,
                r_m_t: torch.Tensor | None,
                bg_v: torch.Tensor | None,
                dm_t: torch.Tensor | None,
                inv_d_t: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                h_c, z_c, a_c = h_in, z_in, a_in
                seg_h: list[torch.Tensor] = []
                for q_p, x_p in zip(q_chunk.unbind(0), x_chunk.unbind(0), strict=True):
                    h_c, z_c, a_c = step_fn(
                        h_c,
                        z_c,
                        a_c,
                        q_p,
                        x_p,
                        KVQP_w=kvqp_w,
                        Pm_w=pm_w,
                        RCLW_w=rclw_w,
                        W_out_w=w_out_w,
                        W_in_w=w_in_w,
                        P_w=p_w,
                        c_b=c_b_t,
                        L_b=l_b_t,
                        W_b=w_b_t,
                        b_s=b_s_t,
                        eta_s=eta_s_t,
                        u_m=u_m,
                        d_a=d_a,
                        d_ref=0.0,
                        energy_ratio=1.0,
                        res_delta=None,
                        u_mask=u_m_t,
                        r_mask=r_m_t,
                        bus_gate_vec=bg_v,
                        dead_mask=dm_t,
                        inv_eff_d=inv_d_t,
                    )
                    seg_h.append(h_c)
                return h_c, z_c, a_c, torch.stack(seg_h, dim=0)

            h_chunks: list[torch.Tensor] = []
            for s in range(0, n_patches, chunk_len):
                e = min(n_patches, s + chunk_len)
                H, Z, A, h_seg = cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                    torch_checkpoint(
                        _run_patch_segment,
                        H,
                        Z,
                        A,
                        q_contig[s:e],
                        x_contig[s:e],
                        KVQP_w,
                        Pm_w,
                        RCLW_w,
                        W_out_w,
                        W_in_w,
                        P_w,
                        c_b,
                        L_b,
                        W_b,
                        b_s,
                        eta_s,
                        u_mask,
                        r_mask,
                        bus_gate_vec,
                        dead_mask,
                        inv_eff_d_t,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    ),
                )
                h_chunks.append(h_seg)
            # Return H_all: (B, N_p, G, d_a)
            H_all = torch.cat(h_chunks, dim=0).permute(2, 0, 1, 3).contiguous()
        else:
            q_steps = q_static.contiguous().unbind(0)
            x_steps = x_static.contiguous().unbind(0)
            for p_idx in range(n_patches):
                res_delta: torch.Tensor | None = None
                if has_res:
                    assert residual_groups is not None
                    u_raw_p = u_patches[:, p_idx, :]
                    res_sum = torch.zeros(bsz, d_a, device=dev, dtype=state_dt)
                    res_d = torch.zeros(bsz, d_a, device=dev, dtype=state_dt)
                    for r_idx, rg_mod in enumerate(residual_groups):
                        rg = cast(V7AdditiveResidualGroup, rg_mod)
                        nxt_rh, d_rh = rg.step(
                            res_states[r_idx],
                            u_raw_p,
                            dt=0.0,
                            d_active=d_a,
                            d_ref=d_ref,
                            energy_ratio=energy_ratio,
                            bus_gate_vec=bus_gate_vec,
                            dead_mask=dead_mask,
                        )
                        res_states[r_idx] = nxt_rh
                        res_sum = res_sum + nxt_rh
                        res_d = res_d + d_rh
                    res_delta = res_d
                    res_seq_steps.append(res_sum)

                H, Z, A = step_fn(
                    H,
                    Z,
                    A,
                    q_steps[p_idx],
                    x_steps[p_idx],
                    KVQP_w=KVQP_w,
                    Pm_w=Pm_w,
                    RCLW_w=RCLW_w,
                    W_out_w=W_out_w,
                    W_in_w=W_in_w,
                    P_w=P_w,
                    c_b=c_b,
                    L_b=L_b,
                    W_b=W_b,
                    b_s=b_s,
                    eta_s=eta_s,
                    u_m=u_m,
                    d_a=d_a,
                    d_ref=0.0,
                    energy_ratio=1.0,
                    res_delta=res_delta,
                    u_mask=u_mask,
                    r_mask=r_mask,
                    bus_gate_vec=bus_gate_vec,
                    dead_mask=dead_mask,
                    inv_eff_d=inv_eff_d_t,
                )
                h_steps.append(H)

            # Return H_all: (B, N_p, G, d_a)
            H_all = torch.stack(h_steps, dim=0).permute(2, 0, 1, 3).contiguous()
        final_h = [
            F.pad(H[gi], (0, self.d_model - d_a)) if d_a < self.d_model else H[gi]
            for gi in range(G)
        ]
        final_z = [
            (
                F.pad(Z[gi, :, : au[gi]], (0, self.u_counts[gi] - au[gi]))
                if au[gi] < self.u_counts[gi]
                else Z[gi, :, : self.u_counts[gi]]
            )
            for gi in range(G)
        ]
        final_a = [
            (
                F.pad(A[gi, :, : au[gi]], (0, self.u_counts[gi] - au[gi]))
                if au[gi] < self.u_counts[gi]
                else A[gi, :, : self.u_counts[gi]]
            )
            for gi in range(G)
        ]
        return H_all, res_seq_steps, (final_h, final_z, final_a)

    def step_single_event(
        self,
        *,
        h_list: Sequence[torch.Tensor],
        z_list: Sequence[torch.Tensor],
        a_list: Sequence[torch.Tensor],
        u_in: torch.Tensor,
        goal_in: torch.Tensor,
        action_in: torch.Tensor,
        time_in: torch.Tensor,
        source_in: torch.Tensor,
        drives: torch.Tensor,
        r_e_cog: torch.Tensor,
        res_delta: torch.Tensor | None,
        u_cog_fn: Any,
        d_active: int,
        d_ref: float,
        energy_ratio: float = 1.0,
        active_units: Sequence[int] | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        """Single-event jump calling the exact same `step_patch_batched` kernel + anchor targets."""
        G = self.n_groups
        d_a = int(d_active)
        dev, dt = u_in.device, u_in.dtype
        au, u_m, r_m, u_mask, r_mask = self._eff_limits(active_units)

        H = torch.stack([h_list[gi][:d_a] for gi in range(G)], dim=0).unsqueeze(1)  # (G, 1, d_a)
        Z = torch.stack(
            [
                F.pad(z_list[gi][: au[gi]], (0, u_m - au[gi])) if au[gi] < u_m else z_list[gi][:u_m]
                for gi in range(G)
            ],
            dim=0,
        ).unsqueeze(1)
        A = torch.stack(
            [
                F.pad(a_list[gi][: au[gi]], (0, u_m - au[gi])) if au[gi] < u_m else a_list[gi][:u_m]
                for gi in range(G)
            ],
            dim=0,
        ).unsqueeze(1)

        u_gb = u_in.unsqueeze(0).unsqueeze(1).expand(G, 1, d_a)
        g_gb = goal_in.unsqueeze(0).unsqueeze(1).expand(G, 1, d_a)
        a_c = u_cog_fn(action_in).unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        t_c = u_cog_fn(time_in).unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        s_c = u_cog_fn(source_in).unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        re_gb = r_e_cog.unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        drv_gb = (
            drives.to(device=dev, dtype=dt).unsqueeze(0).unsqueeze(1).expand(G, 1, self.p_drives)
        )

        q_static_p = torch.bmm(u_gb, self.W_qu[:, :d_a, :d_a]) + torch.bmm(
            g_gb, self.W_qg[:, :d_a, :d_a]
        )
        x_static_p = (
            torch.bmm(u_gb, self.W_pu[:, :d_a, :d_a])
            + torch.bmm(g_gb, self.W_pg[:, :d_a, :d_a])
            + torch.bmm(a_c, self.W_p_act[:, :, :d_a])
            + torch.bmm(t_c, self.W_p_time[:, :, :d_a])
            + torch.bmm(s_c, self.W_p_src[:, :, :d_a])
            + torch.bmm(re_gb, self.W_p_re[:, :, :d_a])
            + torch.bmm(drv_gb, self.W_p_drives[:, :, :d_a])
        )

        packed = self.prepare_packed_weights(d_a=d_a, u_m=u_m, r_m=r_m)
        KVQP_w, Pm_w, RCLW_w, W_out_w, W_in_w, P_w, c_b, L_b, W_b, b_s, eta_s = packed
        H_next, Z_next, A_next = self.step_patch_batched(
            H,
            Z,
            A,
            q_static_p,
            x_static_p,
            KVQP_w=KVQP_w,
            Pm_w=Pm_w,
            RCLW_w=RCLW_w,
            W_out_w=W_out_w,
            W_in_w=W_in_w,
            P_w=P_w,
            c_b=c_b,
            L_b=L_b,
            W_b=W_b,
            b_s=b_s,
            eta_s=eta_s,
            u_m=u_m,
            d_a=d_a,
            d_ref=d_ref,
            energy_ratio=energy_ratio,
            res_delta=None if res_delta is None else res_delta.unsqueeze(0),
            u_mask=u_mask,
            r_mask=r_mask,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )

        # Compute frozen relaxation anchors in cognitive width `d_cog`
        H_prev_in = H.squeeze(1) if dead_mask is None else H.squeeze(1) * dead_mask
        H_norm_prev = scale_floor_norm_v7(H_prev_in, d_ref=d_ref, energy_ratio=energy_ratio)
        u_c = u_cog_fn(u_in).unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        g_c = u_cog_fn(goal_in).unsqueeze(0).unsqueeze(1).expand(G, 1, self.d_cog)
        h_c = u_cog_fn(H_norm_prev).unsqueeze(1)  # (G, 1, d_cog)
        a_bus = (
            torch.bmm(u_c, self.anc_u)
            + torch.bmm(g_c, self.anc_goal)
            + torch.bmm(re_gb, self.anc_re)
            + torch.bmm(t_c, self.anc_time)
            + torch.bmm(h_c, self.anc_h)
        )
        mu_h_act = torch.bmm(a_bus, self.M_h[:, :, :d_a]).squeeze(1)  # (G, d_a)
        if bus_gate_vec is not None:
            mu_h_act = mu_h_act * bus_gate_vec
        mu_z_act = torch.bmm(a_bus, self.M_z[:, :, :u_m]).squeeze(1)  # (G, u_m)
        if u_mask is not None:
            mu_z_act = mu_z_act * u_mask.squeeze(1)

        out_h: list[torch.Tensor] = []
        out_mu_h: list[torch.Tensor] = []
        out_z: list[torch.Tensor] = []
        out_a: list[torch.Tensor] = []
        out_mu_z: list[torch.Tensor] = []
        for gi in range(G):
            hg = H_next[gi, 0]
            mhg = mu_h_act[gi]
            if d_a < self.d_model:
                pad_d = torch.zeros(self.d_model - d_a, device=dev, dtype=dt)
                hg = torch.cat([hg, pad_d], dim=0)
                mhg = torch.cat([mhg, pad_d], dim=0)
            zg = Z_next[gi, 0, : au[gi]]
            ag = A_next[gi, 0, : au[gi]]
            mzg = mu_z_act[gi, : au[gi]]
            if au[gi] < self.u_counts[gi]:
                pad_u = torch.zeros(self.u_counts[gi] - au[gi], device=dev, dtype=dt)
                zg = torch.cat([zg, pad_u], dim=0)
                ag = torch.cat([ag, pad_u], dim=0)
                mzg = torch.cat([mzg, pad_u], dim=0)
            out_h.append(hg)
            out_mu_h.append(mhg)
            out_z.append(zg)
            out_a.append(ag)
            out_mu_z.append(mzg)
        return out_h, out_z, out_a, out_mu_h, out_mu_z

    # =========================================================================
    # Structural Growth, Pruning & Unit Permutation Reordering
    # =========================================================================
    @torch.no_grad()
    def grow_units_split_p_(
        self,
        group_idx: int,
        sources: Sequence[int],
        d_dirs: Sequence[torch.Tensor],
        *,
        alpha_frac: float = 0.5,
        birth_tag: str = "v8s",
    ) -> list[dict[str, Any]]:
        """Theorem-1 twin birth (design v1.6 R31): the ONLY V8 micro birth.

        The Z-dynamics are cloned untouched (``R/C_proj/M_z/W_in/c_bias/b_raw/
        eta_raw/gamma_z_raw/gamma_a_raw``), so both twins compute the parent's Z
        exactly; the antisymmetry lives on the READOUT edge - ``p_+- = 1/2 p* +-
        alpha d_p`` with ``alpha = alpha_frac * ||p_*||`` and ``d_p`` a unit
        direction orthogonal to ``p_*`` - while ``W_out`` halves on both rows
        (``z_lat = sum_u Z_u W_out[u]`` is cross-unit summed, v1.2 R1).  The birth
        is function-preserving for any alpha (INV-1 relative; the A0 bench
        measured 9.9e-7), and the pair's input gradients differ by the O(alpha)
        antisymmetric force ``2 alpha M_eff d_p`` - the mechanism that breaks the
        two-generation lock (U2 D-120 / V7 cos 0.9984; V7's R-side +-eps split
        measured endpoint SNR_a -0.095, the P-side split +0.452).

        ``d_dirs`` are derived by the caller (lag-weighted residual M_eff,
        float64 SVD, Gram-Schmidt against ``p_*``); the core only validates and
        applies them.  Every birth appends an id-keyed record to
        ``self.twin_pairs``; ``unit_ids`` stay the registry's key space.
        """
        g = int(group_idx)
        src = [int(i) for i in sources]
        k = len(src)
        if k == 0:
            return []
        old_u = int(self.u_counts[g])
        if old_u <= 0:
            raise ValueError("grow_units_split_p_ needs at least one live unit to split")
        if any(s < 0 or s >= old_u for s in src):
            raise ValueError(f"source slots out of range for group {g}: {src}")
        if len(d_dirs) != k:
            raise ValueError(f"expected {k} d_p directions, got {len(d_dirs)}")
        dev, dt = self.R.device, self.R.dtype
        new_u = old_u + k
        old_max = int(self.u_max)
        new_max = max(old_max, new_u)

        if new_max > old_max:

            def _pad_last(p: nn.Parameter, fill: float = 0.0) -> nn.Parameter:
                out = torch.full((*p.shape[:-1], new_max), fill, device=dev, dtype=dt)
                out[..., :old_max].copy_(p.detach())
                return nn.Parameter(out)

            def _pad_dim1(p: nn.Parameter, fill: float = 0.0) -> nn.Parameter:
                out = torch.full((p.shape[0], new_max, *p.shape[2:]), fill, device=dev, dtype=dt)
                out[:, :old_max, ...].copy_(p.detach())
                return nn.Parameter(out)

            self.R = _pad_last(self.R, 0.0)
            self.C_proj = _pad_last(self.C_proj, 0.0)
            self.M_z = _pad_last(self.M_z, 0.0)
            self.W_in = _pad_last(self.W_in, 0.0)
            self.W_out = _pad_dim1(self.W_out, 0.0)
            self.P = _pad_dim1(self.P, 0.0)
            self.c_bias = _pad_last(self.c_bias, 0.0)
            self.b_raw = _pad_last(self.b_raw, 0.0)
            self.eta_raw = _pad_last(self.eta_raw, -1.0)
            self.gamma_z_raw = _pad_last(self.gamma_z_raw, self._init_gamma_logits[g])
            self.gamma_a_raw = _pad_last(self.gamma_a_raw, self._init_gamma_logits[g])
            self.u_max = new_max

        recs: list[dict[str, Any]] = []
        for j, s in enumerate(src):
            dst = old_u + j
            for p, idx_src, idx_dst in (
                (self.R, (g, slice(None), s), (g, slice(None), dst)),
                (self.C_proj, (g, slice(None), s), (g, slice(None), dst)),
                (self.M_z, (g, slice(None), s), (g, slice(None), dst)),
                (self.W_in, (g, slice(None), s), (g, slice(None), dst)),
                (self.c_bias, (g, s), (g, dst)),
                (self.b_raw, (g, s), (g, dst)),
                (self.eta_raw, (g, s), (g, dst)),
                (self.gamma_z_raw, (g, s), (g, dst)),
                (self.gamma_a_raw, (g, s), (g, dst)),
            ):
                p[idx_dst].copy_(p[idx_src])
            # the pair reproduces the parent exactly when both output edges carry
            # half; the antisymmetry goes on the READOUT (v1.5 R25), never on R
            p_star = cast(torch.Tensor, self.P[g, s].detach().clone())
            alpha = float(alpha_frac) * float(p_star.norm())
            d_p = d_dirs[j].detach().to(device=dev, dtype=dt).reshape(-1)
            if d_p.shape[0] != p_star.shape[0]:
                raise ValueError(f"d_p direction dim {d_p.shape[0]} != P row dim {p_star.shape[0]}")
            if abs(float(d_p.norm()) - 1.0) > 1e-3:
                raise ValueError(f"d_dirs[{j}] is not unit norm (||d_p|| != 1)")
            if abs(float(d_p.double() @ p_star.double())) > 1e-4 * max(1.0, float(p_star.norm())):
                raise ValueError(f"d_dirs[{j}] not orthogonal to the parent readout")
            half = p_star * 0.5
            self.P[g, s].copy_(half + alpha * d_p)
            self.P[g, dst].copy_(half - alpha * d_p)
            self.W_out[g, dst].copy_(self.W_out[g, s] * 0.5)
            self.W_out[g, s].mul_(0.5)

            src_id = self.unit_ids[g][s]
            dst_id = f"{birth_tag}/{self._birth_seq}"
            self._birth_seq += 1
            self.unit_ids[g].append(dst_id)
            recs.append(
                {
                    "group": g,
                    "src_id": src_id,
                    "dst_id": dst_id,
                    "alpha": alpha,
                    "alpha_frac": float(alpha_frac),
                    "tag": birth_tag,
                }
            )

        self.u_counts[g] = new_u
        self.twin_pairs.extend(recs)
        return recs

    @torch.no_grad()
    def merge_units_pair_(self, group_idx: int, src_id: str, dst_id: str) -> dict[str, Any]:
        """Merge a REGISTERED twin pair back into its parent slot (M34-scoped).

        ``P``/``W_out`` sum - the cross-unit readout is additive
        (``z_lat = sum_u Z_u W_out[u]``), so the pair's rows restore the parent's
        exactly at birth (measured merge_dval ~ +4e-8, bit-close); the cloned
        Z-dynamics average (at birth the clones are equal, so the mean restores
        the parent; after differentiation the merged slot is the pair-average
        unit whose loss the ``merge_dval`` verdict reads, v1.3 R13 / v1.4 R19).
        The child then retires through the production compaction and the
        registry entry is consumed.

        Only REGISTERED twin pairs may merge: the any-two-units neutral merge is
        falsified (M34 negative theorem) and the merge operator is
        twin-pair-scoped by construction.
        """
        g = int(group_idx)
        rec_idx = next(
            (
                i
                for i, rec in enumerate(self.twin_pairs)
                if int(rec.get("group", -1)) == g
                and {rec.get("src_id"), rec.get("dst_id")} == {src_id, dst_id}
            ),
            None,
        )
        if rec_idx is None:
            raise KeyError(f"({src_id}, {dst_id}) is not a registered twin pair in group {g}")
        ids = self.unit_ids[g]
        try:
            s = ids.index(src_id)
            d = ids.index(dst_id)
        except ValueError as exc:
            raise KeyError(
                f"twin pair ({src_id}, {dst_id}) is no longer live in group {g}"
            ) from exc

        # readout: the forward sees the cross-unit SUM - summing restores it
        self.P.data[g, s] += self.P.data[g, d]
        self.W_out.data[g, s] += self.W_out.data[g, d]
        # Z-dynamics: cloned at birth, drifted symmetrically - the mean restores
        for p in (self.R, self.C_proj, self.M_z, self.W_in):
            p.data[g, :, s] = 0.5 * (p.data[g, :, s] + p.data[g, :, d])
        for p in (self.c_bias, self.b_raw, self.eta_raw, self.gamma_z_raw, self.gamma_a_raw):
            p.data[g, s] = 0.5 * (p.data[g, s] + p.data[g, d])

        rec = self.twin_pairs.pop(rec_idx)
        out = self.retire_and_compact_units_(g, [d], min_units=1)
        if not out["removed"]:
            # unreachable with a live dst and min_units=1; a tripwire, not a path
            raise RuntimeError(f"merge retire was refused for group {g}")
        return {"pair": rec, "compaction": out}

    @torch.no_grad()
    def grow_unit_slots_(self, group_idx: int, k_new: int, *, birth_tag: str = "slot") -> list[str]:
        """Topology-only slot creation for the capsule rebuild (INV-2 plumbing).

        Zero-filled fresh slots with NO function claim and NO registry entry -
        the capsule's `state_dict` overwrites every value right after, so this
        op only has to produce the right shapes.  It is NEVER a birth: the only
        V8 birth is `grow_units_split_p_` (Theorem 1).
        """
        if k_new <= 0:
            return []
        g = int(group_idx)
        old_u = int(self.u_counts[g])
        new_u = old_u + int(k_new)
        old_max = int(self.u_max)
        new_max = max(old_max, new_u)
        dev, dt = self.R.device, self.R.dtype
        if new_max > old_max:

            def _pad_last(p: nn.Parameter, fill: float = 0.0) -> nn.Parameter:
                out = torch.full((*p.shape[:-1], new_max), fill, device=dev, dtype=dt)
                out[..., :old_max].copy_(p.detach())
                return nn.Parameter(out)

            def _pad_dim1(p: nn.Parameter, fill: float = 0.0) -> nn.Parameter:
                out = torch.full((p.shape[0], new_max, *p.shape[2:]), fill, device=dev, dtype=dt)
                out[:, :old_max, ...].copy_(p.detach())
                return nn.Parameter(out)

            self.R = _pad_last(self.R, 0.0)
            self.C_proj = _pad_last(self.C_proj, 0.0)
            self.M_z = _pad_last(self.M_z, 0.0)
            self.W_in = _pad_last(self.W_in, 0.0)
            self.W_out = _pad_dim1(self.W_out, 0.0)
            self.P = _pad_dim1(self.P, 0.0)
            self.c_bias = _pad_last(self.c_bias, 0.0)
            self.b_raw = _pad_last(self.b_raw, 0.0)
            self.eta_raw = _pad_last(self.eta_raw, -1.0)
            self.gamma_z_raw = _pad_last(self.gamma_z_raw, self._init_gamma_logits[g])
            self.gamma_a_raw = _pad_last(self.gamma_a_raw, self._init_gamma_logits[g])
            self.u_max = new_max
        else:
            self.R[g, :, old_u:new_u].zero_()
            self.C_proj[g, :, old_u:new_u].zero_()
            self.M_z[g, :, old_u:new_u].zero_()
            self.W_in[g, :, old_u:new_u].zero_()
            self.W_out[g, old_u:new_u, :].zero_()
            self.c_bias[g, old_u:new_u].zero_()
            self.b_raw[g, old_u:new_u].zero_()
            self.eta_raw[g, old_u:new_u].fill_(-1.0)
        new_ids = [f"{birth_tag}/{self._birth_seq + i}" for i in range(int(k_new))]
        self._birth_seq += int(k_new)
        self.unit_ids[g].extend(new_ids)
        self.u_counts[g] = new_u
        return new_ids

    @torch.no_grad()
    def _compact_u_dim_(self) -> None:
        new_max = max(self.u_counts)
        if new_max >= self.u_max:
            return
        self.R = nn.Parameter(self.R.detach()[:, :, :new_max].clone())
        self.C_proj = nn.Parameter(self.C_proj.detach()[:, :, :new_max].clone())
        self.M_z = nn.Parameter(self.M_z.detach()[:, :, :new_max].clone())
        self.W_in = nn.Parameter(self.W_in.detach()[:, :, :new_max].clone())
        self.W_out = nn.Parameter(self.W_out.detach()[:, :new_max, :].clone())
        self.P = nn.Parameter(self.P.detach()[:, :new_max, :].clone())
        self.c_bias = nn.Parameter(self.c_bias.detach()[:, :new_max].clone())
        self.b_raw = nn.Parameter(self.b_raw.detach()[:, :new_max].clone())
        self.eta_raw = nn.Parameter(self.eta_raw.detach()[:, :new_max].clone())
        self.gamma_z_raw = nn.Parameter(self.gamma_z_raw.detach()[:, :new_max].clone())
        self.gamma_a_raw = nn.Parameter(self.gamma_a_raw.detach()[:, :new_max].clone())
        self.u_max = new_max

    @torch.no_grad()
    def retire_and_compact_units_(
        self, group_idx: int, remove_indices: Sequence[int], *, min_units: int = 8
    ) -> dict[str, Any]:
        g = int(group_idx)
        old_u = self.u_counts[g]
        rm_set = {int(i) for i in remove_indices if 0 <= int(i) < old_u}
        keep = [i for i in range(old_u) if i not in rm_set]
        if len(keep) < max(1, min_units) or not rm_set:
            return {"removed": [], "keep_indices": list(range(old_u)), "u_g": old_u}
        removed_ids = [self.unit_ids[g][i] for i in range(old_u) if i in rm_set]
        keep_t = torch.tensor(keep, device=self.R.device, dtype=torch.long)
        new_u = len(keep)

        def _compact_last(p: nn.Parameter) -> None:
            sel = p.data[g].index_select(-1, keep_t).clone()
            p.data[g].zero_()
            p.data[g, ..., :new_u].copy_(sel)

        def _compact_dim0(p: nn.Parameter) -> None:
            sel = p.data[g].index_select(0, keep_t).clone()
            p.data[g].zero_()
            p.data[g, :new_u, ...].copy_(sel)

        _compact_last(self.R)
        _compact_last(self.C_proj)
        _compact_last(self.M_z)
        _compact_last(self.W_in)
        _compact_dim0(self.W_out)
        _compact_dim0(self.P)
        _compact_last(self.c_bias)
        _compact_last(self.b_raw)
        _compact_last(self.eta_raw)
        _compact_last(self.gamma_z_raw)
        _compact_last(self.gamma_a_raw)

        self.unit_ids[g] = [self.unit_ids[g][i] for i in keep]
        self.u_counts[g] = new_u
        # a retired twin leaves its survivor with no registered partner: the pair
        # record dies with it (M34 - merge is twin-pair-scoped, never ad hoc)
        if self.twin_pairs:
            rm_ids = set(removed_ids)
            self.twin_pairs = [
                rec
                for rec in self.twin_pairs
                if not (
                    int(rec.get("group", -1)) == g
                    and (rec.get("src_id") in rm_ids or rec.get("dst_id") in rm_ids)
                )
            ]
        self._compact_u_dim_()
        return {"removed": removed_ids, "keep_indices": keep, "u_g": new_u}

    @torch.no_grad()
    def reorder_units_by_saliency_(self, group_idx: int, unit_scores: torch.Tensor) -> list[int]:
        """Exact zero-perturbation permutation sorting highest-saliency units to prefix `0..u_g-1`."""
        g = int(group_idx)
        u_g = self.u_counts[g]
        sc = unit_scores.detach().reshape(-1)
        if sc.shape[0] != u_g:
            raise ValueError(f"Expected {u_g} unit_scores, got {sc.shape[0]}")
        perm = torch.argsort(sc, dim=0, descending=True).tolist()
        if perm == list(range(u_g)):
            return perm
        pt = torch.tensor(perm, device=self.R.device, dtype=torch.long)

        for p in (self.R, self.C_proj, self.M_z, self.W_in):
            p.data[g, :, :u_g].copy_(p.data[g, :, :u_g].index_select(1, pt))
        for p in (self.W_out, self.P):
            p.data[g, :u_g, :].copy_(p.data[g, :u_g, :].index_select(0, pt))
        for p in (self.c_bias, self.b_raw, self.eta_raw, self.gamma_z_raw, self.gamma_a_raw):
            p.data[g, :u_g].copy_(p.data[g, :u_g].index_select(0, pt))
        self.unit_ids[g] = [self.unit_ids[g][i] for i in perm]
        return perm

    @torch.no_grad()
    def grow_rec_rank_neutral_(
        self,
        group_idx: int,
        k_rank: int,
        *,
        birth_tag: str = "rk",
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> list[str]:
        if k_rank <= 0:
            return []
        g = int(group_idx)
        dev, dt = self.W_in.device, self.W_in.dtype
        old_r = self.r_counts[g]
        new_r = old_r + int(k_rank)
        u_g = self.u_counts[g]
        new_max = max(self.r_max, new_r)

        gen = torch.Generator(device=dev).manual_seed(seed)
        if (
            credit_directions is not None
            and credit_directions.ndim == 2
            and credit_directions.shape[0] == u_g
        ):
            cols = credit_directions.shape[1]
            cd = credit_directions.detach().to(device=dev, dtype=dt)
            if cols < k_rank:
                extra = torch.randn(u_g, k_rank - cols, generator=gen, device=dev, dtype=dt)
                cd = torch.cat([cd, extra], dim=1)
            w_in_new = cd[:, :k_rank].T  # (k_rank, u_g)
        else:
            w_in_new = torch.randn(k_rank, u_g, generator=gen, device=dev, dtype=dt)
        max_n = max(1.0, float(w_in_new.norm(dim=1, keepdim=True).max().item()))
        w_in_new = w_in_new / max_n * 0.1

        if new_max > self.r_max:
            w_out_p = torch.zeros(self.n_groups, self.u_max, new_max, device=dev, dtype=dt)
            w_out_p[:, :, : self.r_max].copy_(self.W_out.detach())
            self.W_out = nn.Parameter(w_out_p)
            w_in_p = torch.zeros(self.n_groups, new_max, self.u_max, device=dev, dtype=dt)
            w_in_p[:, : self.r_max, :].copy_(self.W_in.detach())
            self.W_in = nn.Parameter(w_in_p)
            self.r_max = new_max
        else:
            self.W_out[g, :, old_r:new_r].zero_()

        self.W_in[g, old_r:new_r, :u_g].copy_(w_in_new)
        new_ids = [f"{birth_tag}/{i}" for i in range(k_rank)]
        self.rank_ids[g].extend(new_ids)
        self.r_counts[g] = new_r
        return new_ids

    @torch.no_grad()
    def retire_and_compact_ranks_(
        self, group_idx: int, remove_indices: Sequence[int], *, min_rank: int = 8
    ) -> dict[str, Any]:
        g = int(group_idx)
        old_r = self.r_counts[g]
        rm_set = {int(i) for i in remove_indices if 0 <= int(i) < old_r}
        keep = [i for i in range(old_r) if i not in rm_set]
        if len(keep) < max(1, min_rank) or not rm_set:
            return {"removed": [], "keep_indices": list(range(old_r)), "rec_rank": old_r}
        removed_ids = [self.rank_ids[g][i] for i in range(old_r) if i in rm_set]
        keep_t = torch.tensor(keep, device=self.W_in.device, dtype=torch.long)
        new_r = len(keep)

        sel_out = self.W_out.data[g].index_select(1, keep_t).clone()
        self.W_out.data[g].zero_()
        self.W_out.data[g, :, :new_r].copy_(sel_out)

        sel_in = self.W_in.data[g].index_select(0, keep_t).clone()
        self.W_in.data[g].zero_()
        self.W_in.data[g, :new_r, :].copy_(sel_in)

        self.rank_ids[g] = [self.rank_ids[g][i] for i in keep]
        self.r_counts[g] = new_r
        new_max = max(self.r_counts)
        if new_max < self.r_max:
            self.W_out = nn.Parameter(self.W_out.detach()[:, :, :new_max].clone())
            self.W_in = nn.Parameter(self.W_in.detach()[:, :new_max, :].clone())
            self.r_max = new_max
        return {"removed": removed_ids, "keep_indices": keep, "rec_rank": new_r}

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        k_dim = int(k_dim)
        if k_dim <= 0:
            return
        dev, dt = self.R.device, self.R.dtype
        G, d_old = self.n_groups, self.d_model
        d_new = d_old + k_dim

        for attr in (
            "W_k",
            "W_v",
            "W_qh",
            "W_qu",
            "W_qg",
            "W_ph",
            "W_pu",
            "W_pm",
            "W_pg",
            "W_l",
            "W_w",
        ):
            setattr(
                self, attr, _expand_group_square(getattr(self, attr), k_dim, ur_std=0.02, gen=gen)
            )

        for b_attr in ("L_bias", "W_bias"):
            setattr(self, b_attr, _expand_group_vec_d(getattr(self, b_attr), k_dim, fill=0.0))

        # Cognitive & drives outputs append zero columns
        for attr in ("W_p_act", "W_p_time", "W_p_src", "W_p_re", "W_p_drives", "M_h"):
            p = getattr(self, attr)
            out = torch.zeros(G, p.shape[1], d_new, device=dev, dtype=dt)
            out[:, :, :d_old].copy_(p.detach())
            setattr(self, attr, nn.Parameter(out))

        # Unit projections: R & C_proj append new input rows (masking unused padding units to 0)
        u_mask = torch.zeros(G, 1, self.u_max, device=dev, dtype=dt)
        for gi, ug in enumerate(self.u_counts):
            u_mask[gi, 0, :ug] = 1.0
        for attr in ("R", "C_proj"):
            p = getattr(self, attr)
            out = torch.zeros(G, d_new, self.u_max, device=dev, dtype=dt)
            out[:, :d_old, :].copy_(p.detach())
            out[:, d_old:, :].copy_(
                rand_tensor((G, k_dim, self.u_max), std=0.02, gen=gen, device=dev, dtype=dt)
                * u_mask
            )
            setattr(self, attr, nn.Parameter(out))

        p_out = torch.zeros(G, self.u_max, d_new, device=dev, dtype=dt)
        p_out[:, :, :d_old].copy_(self.P.detach())
        self.P = nn.Parameter(p_out)

        gh_new = torch.zeros(G, d_new, device=dev, dtype=dt)
        gh_new[:, :d_old].copy_(self.gamma_h_raw.detach())
        for gi in range(G):
            fill_v = (
                float(self.gamma_h_raw[gi, :d_old].detach().median().item())
                if d_old > 0
                else self._init_gamma_logits[gi]
            )
            gh_new[gi, d_old:].fill_(fill_v)
        self.gamma_h_raw = nn.Parameter(gh_new)
        self.d_model = d_new

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        keep_t = torch.tensor(list(keep_idx), device=self.R.device, dtype=torch.long)
        d_new = int(keep_t.numel())
        for attr in (
            "W_k",
            "W_v",
            "W_qh",
            "W_qu",
            "W_qg",
            "W_ph",
            "W_pu",
            "W_pm",
            "W_pg",
            "W_l",
            "W_w",
        ):
            setattr(self, attr, _shrink_group_square(getattr(self, attr), keep_t))
        for b_attr in ("L_bias", "W_bias", "gamma_h_raw"):
            setattr(
                self,
                b_attr,
                nn.Parameter(getattr(self, b_attr).detach().index_select(1, keep_t).clone()),
            )
        for attr in ("W_p_act", "W_p_time", "W_p_src", "W_p_re", "W_p_drives", "M_h", "P"):
            p = getattr(self, attr)
            setattr(self, attr, nn.Parameter(p.detach().index_select(2, keep_t).clone()))
        for attr in ("R", "C_proj"):
            p = getattr(self, attr)
            setattr(self, attr, nn.Parameter(p.detach().index_select(1, keep_t).clone()))
        self.d_model = d_new

    @torch.no_grad()
    def expand_cog_dim_(self, k_cog: int, *, gen: torch.Generator | None = None) -> None:
        k_cog = int(k_cog)
        if k_cog <= 0:
            return
        dev, dt = self.W_p_re.device, self.W_p_re.dtype
        G, c_old = self.n_groups, self.d_cog
        c_new = c_old + k_cog
        # anc_* act as square transforms on d_cog
        for attr in ("anc_u", "anc_goal", "anc_re", "anc_time", "anc_h"):
            setattr(
                self, attr, _expand_group_square(getattr(self, attr), k_cog, ur_std=0.02, gen=gen)
            )
        # W_p_{act,time,src,re}, M_h, M_z map d_cog -> out; append random/zero rows on input dim 1
        for attr, std in (
            ("W_p_act", 0.02),
            ("W_p_time", 0.02),
            ("W_p_src", 0.02),
            ("W_p_re", 0.02),
            ("M_h", 0.02),
            ("M_z", 0.0),
        ):
            p = getattr(self, attr)
            out = torch.zeros(G, c_new, p.shape[2], device=dev, dtype=dt)
            out[:, :c_old, :].copy_(p.detach())
            if std > 0.0:
                out[:, c_old:, :].copy_(
                    rand_tensor((G, k_cog, p.shape[2]), std=std, gen=gen, device=dev, dtype=dt)
                )
            setattr(self, attr, nn.Parameter(out))
        self.d_cog = c_new


def compute_event_core_p_decorr_loss(
    core: V7EventGraphCore,
    *,
    margin: float = 0.25,
    d_active: int | None = None,
) -> torch.Tensor:
    """Margin-hinge cosine decorrelation loss over active event-core readout rows `P`.

    Penalizes only unit pairs whose unit-normalized bus readout directions exceed
    `|cos(p_i, p_j)| > margin` per group, slicing strictly `[:u_counts[g], :d_a]`
    so zero-padded slots never pollute the Gram matrix.
    """
    d_a = int(core.d_model) if d_active is None else min(int(d_active), int(core.d_model))
    if d_a <= 0:
        return core.P.new_zeros((), dtype=torch.float32)
    m = max(0.0, float(margin))
    group_losses: list[torch.Tensor] = []
    for gi in range(core.n_groups):
        u_g = int(core.u_counts[gi])
        if u_g < 2:
            continue
        pg = core.P[gi, :u_g, :d_a].float()
        p_hat = pg / pg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        gram = p_hat @ p_hat.transpose(0, 1)
        off_mask = 1.0 - torch.eye(u_g, device=gram.device, dtype=gram.dtype)
        excess = gram * off_mask if m <= 0.0 else F.relu(gram.abs() * off_mask - m)
        group_losses.append(excess.pow(2).sum() / float(u_g * (u_g - 1)))
    if not group_losses:
        return core.P.new_zeros((), dtype=torch.float32)
    return torch.stack(group_losses).mean()
