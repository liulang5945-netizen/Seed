"""Bounded Causal RoPE Working-Buffer Patch Attention (`taiji-working-buffer-attn-v1`).

Provides Taiji's `CR-8` working-memory focal content router between hierarchical
persistent neural-group stages:
  * Strictly bounded `O(P * W)` complexity via sliding window `W` (default 128 patches);
  * Shift-invariant relative Rotary Position Embeddings (RoPE) via un-rotated KV ring cache,
    guaranteeing exact parity between full-sequence forward, multi-window unrolling, and
    `O(1)` single-patch streaming generation;
  * Hard causal & `EOS_BYTE` episode isolation so cross-document tokens never attend across
    episode boundaries;
  * Explicit gated residual output (`tanh(gate)`) initialized small so persistent neural
    groups and working attention co-adapt smoothly from step 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class WorkingBufferCache:
    """Rolling un-rotated key/value working buffer across windows & streaming steps."""

    k_raw: torch.Tensor  # (B, L, D)
    v: torch.Tensor  # (B, L, D)
    alive: torch.Tensor  # (B, L) bool: True iff no EOS occurred after this key up to buffer end

    def detach(self) -> WorkingBufferCache:
        return WorkingBufferCache(
            k_raw=self.k_raw.detach(),
            v=self.v.detach(),
            alive=self.alive.detach(),
        )

    def clone(self) -> WorkingBufferCache:
        return WorkingBufferCache(
            k_raw=self.k_raw.detach().clone(),
            v=self.v.detach().clone(),
            alive=self.alive.detach().clone(),
        )

    def copy_from_(self, other: WorkingBufferCache) -> None:
        self.k_raw.copy_(other.k_raw.detach())
        self.v.copy_(other.v.detach())
        self.alive.copy_(other.alive.detach())

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {
            "k_raw": self.k_raw.detach().cpu().clone(),
            "v": self.v.detach().cpu().clone(),
            "alive": self.alive.detach().cpu().clone(),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, torch.Tensor], device: torch.device | None = None
    ) -> WorkingBufferCache:
        def _mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device).clone() if device is not None else t.clone()

        return cls(
            k_raw=_mv(data["k_raw"]),
            v=_mv(data["v"]),
            alive=_mv(data["alive"].to(dtype=torch.bool)),
        )


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to `x: (B, H, L, Dh)` with `cos, sin: (1, 1, L, Dh // 2)`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    if 2 * half == x.shape[-1]:
        return torch.cat([out1, out2], dim=-1)
    return torch.cat([out1, out2, x[..., 2 * half :]], dim=-1)


class WorkingBufferPatchAttention(nn.Module):
    """Bounded causal RoPE sliding-window content router over patch representations."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        window_size: int = 128,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_size = max(1, int(window_size))

        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        nn.init.normal_(self.q_proj.weight, std=inv_sqrt_d)
        nn.init.normal_(self.k_proj.weight, std=inv_sqrt_d)
        nn.init.normal_(self.v_proj.weight, std=inv_sqrt_d)
        nn.init.normal_(self.o_proj.weight, std=0.5 * inv_sqrt_d)

        half_dim = max(1, self.head_dim // 2)
        inv_freq = 1.0 / (
            float(rope_base) ** (torch.arange(0, half_dim, dtype=torch.float32) / float(half_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> WorkingBufferCache:
        return WorkingBufferCache(
            k_raw=torch.zeros((batch_size, 0, self.d_model), device=device, dtype=dtype),
            v=torch.zeros((batch_size, 0, self.d_model), device=device, dtype=dtype),
            alive=torch.zeros((batch_size, 0), device=device, dtype=torch.bool),
        )

    def _rope_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq.float())  # (L, Dh // 2)
        cos = freqs.cos().to(dtype=dtype).view(1, 1, int(positions.numel()), -1)
        sin = freqs.sin().to(dtype=dtype).view(1, 1, int(positions.numel()), -1)
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        cache: WorkingBufferCache | None = None,
        patch_has_eos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, WorkingBufferCache]:
        """Attend causally within sliding window `W` and same episode (`patch_has_eos` resets)."""
        bsz, n_p, d_dim = x.shape
        dev = x.device

        q_raw = self.q_proj(x)  # (B, P, D)
        k_cur_raw = self.k_proj(x)  # (B, P, D)
        v_cur = self.v_proj(x)  # (B, P, D)
        work_dt = q_raw.dtype

        if cache is None:
            cache = self.init_cache(bsz, dev, work_dt)

        keep_prev = max(0, self.window_size - 1)
        if int(cache.k_raw.shape[1]) > keep_prev:
            prev_k = (
                cache.k_raw[:, -keep_prev:, :].to(dtype=work_dt)
                if keep_prev > 0
                else cache.k_raw[:, :0, :].to(dtype=work_dt)
            )
            prev_v = (
                cache.v[:, -keep_prev:, :].to(dtype=work_dt)
                if keep_prev > 0
                else cache.v[:, :0, :].to(dtype=work_dt)
            )
            prev_alive = cache.alive[:, -keep_prev:] if keep_prev > 0 else cache.alive[:, :0]
        else:
            prev_k = cache.k_raw.to(dtype=work_dt)
            prev_v = cache.v.to(dtype=work_dt)
            prev_alive = cache.alive

        l_prev = int(prev_k.shape[1])

        k_all_raw = torch.cat([prev_k, k_cur_raw], dim=1) if l_prev > 0 else k_cur_raw
        v_all = torch.cat([prev_v, v_cur], dim=1) if l_prev > 0 else v_cur
        l_total = l_prev + n_p

        q_heads = q_raw.view(bsz, n_p, self.n_heads, self.head_dim).transpose(1, 2)
        k_heads = k_all_raw.view(bsz, l_total, self.n_heads, self.head_dim).transpose(1, 2)
        v_heads = v_all.view(bsz, l_total, self.n_heads, self.head_dim).transpose(1, 2)

        if self.head_dim >= 2:
            pos_all = torch.arange(l_total, device=dev)
            cos_all, sin_all = self._rope_cos_sin(pos_all, work_dt)
            k_heads = _apply_rope(k_heads, cos_all, sin_all)
            q_heads = _apply_rope(q_heads, cos_all[:, :, l_prev:, :], sin_all[:, :, l_prev:, :])

        # Causal + sliding-window mask: query at global index (l_prev + p) sees keys in [l_prev + p - W + 1 .. l_prev + p]
        q_idx = (torch.arange(n_p, device=dev) + l_prev).unsqueeze(1)  # (P, 1)
        k_idx = torch.arange(l_total, device=dev).unsqueeze(0)  # (1, L_total)
        valid_pos = (k_idx <= q_idx) & (k_idx >= (q_idx - self.window_size + 1))  # (P, L_total)

        if patch_has_eos is None:
            has_eos = torch.zeros((bsz, n_p), device=dev, dtype=torch.bool)
        else:
            has_eos = patch_has_eos.to(device=dev, dtype=torch.bool)

        # Episode isolation: an EOS at cur patch m invalidates all keys strictly before m for queries >= m
        eos_prefix = has_eos.to(dtype=torch.long).cumsum(dim=1)  # (B, P)
        # Cached keys are alive at cur query p iff prev_alive[b, c] AND eos_prefix[b, p] == 0
        if l_prev > 0:
            valid_prev = prev_alive.unsqueeze(1) & (eos_prefix == 0).unsqueeze(2)  # (B, P, L_prev)
            # Current key q is in same episode as query p iff eos_prefix[b, p] == eos_prefix[b, q]
            valid_cur = eos_prefix.unsqueeze(2) == eos_prefix.unsqueeze(1)  # (B, P, P)
            same_doc = torch.cat([valid_prev, valid_cur], dim=2)  # (B, P, L_total)
        else:
            same_doc = eos_prefix.unsqueeze(2) == eos_prefix.unsqueeze(1)  # (B, P, P)

        full_mask = valid_pos.unsqueeze(0) & same_doc  # (B, P, L_total)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_heads.float(), k_heads.float().transpose(-2, -1)) * scale
        scores = scores.masked_fill(~full_mask.unsqueeze(1), -torch.inf)
        attn = torch.softmax(scores, dim=-1).to(dtype=work_dt)
        ctx = torch.matmul(attn, v_heads)
        merged = ctx.transpose(1, 2).contiguous().view(bsz, n_p, d_dim)
        o_raw = self.o_proj(merged)
        out = o_raw * torch.tanh(self.out_gate).to(dtype=o_raw.dtype)

        # Update rolling cache (keep up to W - 1 latest keys & whether they survived to window end without subsequent EOS)
        end_eos = eos_prefix[:, -1:]  # (B, 1)
        cur_alive_end = eos_prefix == end_eos  # (B, P): no EOS strictly after q
        if l_prev > 0:
            prev_alive_end = prev_alive & (end_eos.squeeze(1) == 0).unsqueeze(1)
            all_alive_end = torch.cat([prev_alive_end, cur_alive_end], dim=1)
        else:
            all_alive_end = cur_alive_end

        if keep_prev > 0:
            next_cache = WorkingBufferCache(
                k_raw=k_all_raw[:, -keep_prev:, :],
                v=v_all[:, -keep_prev:, :],
                alive=all_alive_end[:, -keep_prev:],
            )
        else:
            next_cache = self.init_cache(bsz, dev, work_dt)

        return out, next_cache
