"""态极 Native Byte-Group Cognitive Backbone (`taiji-native-byte-group-v4`).

Unified native hierarchical cognitive architecture:
  * Pure UTF-8 raw byte input (`BYTE_VOCAB = 259`, `OUT_VOCAB = 257`) with 3-layer causal
    SiLU Conv1d (`k=3, d=1/2/4`), `patch_size = 4` position-aware patch compressor,
    streaming 15B receptive-field cone, and strict causal `EOS_BYTE` episode isolation;
  * Two-stage vertical hierarchy (`2 stages x 3 groups = 6 groups`) over an additive
    residual bus, bridged by a bounded causal RoPE Working-Buffer Patch Attention router
    (`O(P * W)` complexity) for exact 2-hop K-composition and verbatim working recall;
  * Band-locked heterogeneous persistent neural groups with selective input-conditioned
    group leak gates `ell_t(x)`, low-rank selective unit keep-first gates `c_t(x)`,
    `O(U * R)` factorized unit recurrence, and hollow cross-group messaging (`k != g`);
  * Zero-lag query `q(H_{p-1}, u_p)` + tick-by-tick closed-form proximal error-correcting
    Delta-KKT fast memory updates (`F_p = Pi(F_bar + omega * k * (v - F_bar^T k)^T)`),
    plus zero-lag byte-level fast-memory cross-readout into a multiplicative SwiGLU decoder;
  * Whitened subspace-orthogonal SVD neutral birth, inheritance proliferation, additive
    residual group growth, 5-stage unit lifecycle, quantile shadow recycling, and U2 §7 copy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from taiji.dynamic_byte_chunker import DynamicByteVocab
from taiji.native_working_attention import WorkingBufferCache, WorkingBufferPatchAttention
from taiji.u2_operators import (
    CursorState,
    Emission,
    append_neutral_units,
    choose_left_directions,
    credit_matrix,
    fp1,
    utf8_mask,
)
from taiji.u2_operators import (
    accept as u2_accept,
)
from taiji.u2_operators import (
    emission as u2_emission,
)
from taiji.u2_operators import (
    record_inputs as u2_record_inputs,
)
from taiji.u2_operators import (
    revoke_records as u2_revoke_records,
)
from taiji.utf8_state import advance_utf8

SCHEMA = "taiji-native-byte-group-v4"

BYTE_VOCAB = 259  # 0..255 raw UTF-8 bytes, 256=EOS, 257=BOS, 258=PAD
OUT_VOCAB = 257  # 0..255 + 256=EOS (matches u2_operators.utf8_mask)
EOS_BYTE = 256
BOS_BYTE = 257
PAD_BYTE = 258

UNIT_STAGES = ("proposed", "immature", "mature", "dormant", "retired")
STAGE_ID = {name: i for i, name in enumerate(UNIT_STAGES)}


def smooth_unit_ball(x: torch.Tensor) -> torch.Tensor:
    """Smooth unit ball mapping B(x) = x / sqrt(1 + ||x||_2^2) (§6.2)."""
    xf = x.float()
    norm_sq = (xf * xf).sum(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(1.0 + norm_sq)).to(dtype=x.dtype)


def scale_floor_norm(h: torch.Tensor) -> torch.Tensor:
    """Scale-floor normalization N(h) = h / sqrt(1 + mean(h^2)) (§5.2)."""
    hf = h.float()
    return (hf * torch.rsqrt(1.0 + hf.pow(2).mean(dim=-1, keepdim=True))).to(dtype=h.dtype)


def fast_read_norm(x: torch.Tensor) -> torch.Tensor:
    """Soft RMS normalization `x / sqrt(1e-4 + mean(x^2))` (exact 0 at 0, O(1) for non-zero F)."""
    xf = x.float()
    return (xf * torch.rsqrt(1e-4 + xf.pow(2).mean(dim=-1, keepdim=True))).to(dtype=x.dtype)


_C0_BLOCKED_CONTROL_BYTES = tuple(list(range(0, 9)) + [11, 12] + list(range(14, 32)) + [127])


def _sample_legal_byte(
    logits_1d: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float = 0.7,
    top_k: int = 24,
    top_p: float = 0.85,
    min_p: float = 0.05,
    remaining: int = 0,
    lead: int = 0,
    generated: Sequence[int] | None = None,
    cont_temp_scale: float = 0.25,
    repetition_penalty: float = 1.15,
    block_control_chars: bool = True,
) -> int:
    """Sample one UTF-8-legal byte with control/FFFD guarding and continuation stabilization."""
    eff_mask = mask.clone()
    if block_control_chars:
        if remaining == 0:
            for ctrl_b in _C0_BLOCKED_CONTROL_BYTES:
                if ctrl_b < int(eff_mask.numel()):
                    eff_mask[ctrl_b] = False
        elif (
            remaining == 1
            and lead == 0xEF
            and generated is not None
            and len(generated) >= 1
            and int(generated[-1]) == 0xBF
            and int(eff_mask.numel()) > 0xBD
        ):
            eff_mask[0xBD] = False
        if not bool(eff_mask.any()):
            eff_mask = mask

    scores = logits_1d.float().clone()
    if (
        remaining == 0
        and repetition_penalty > 1.0
        and generated is not None
        and len(generated) >= 3
    ):
        win = [int(b) for b in generated[-48:]]
        w_len = len(win)
        penalize_bytes: set[int] = set()
        for n_ctx in range(2, min(12, w_len)):
            suffix = win[-n_ctx:]
            for j in range(0, w_len - n_ctx):
                if win[j : j + n_ctx] == suffix:
                    penalize_bytes.add(win[j + n_ctx])
        for pb in penalize_bytes:
            if 0 <= pb < int(scores.numel()) and bool(eff_mask[pb]):
                if scores[pb] > 0.0:
                    scores[pb] /= float(repetition_penalty)
                else:
                    scores[pb] *= float(repetition_penalty)

    eff_temp = max(1e-4, float(temperature) * (float(cont_temp_scale) if remaining > 0 else 1.0))
    scaled = scores / eff_temp
    legal = scaled.masked_fill(~eff_mask, -torch.inf)
    sorted_vals, sorted_idx = torch.sort(legal, descending=True)
    legal_count = max(1, int(eff_mask.sum().item()))
    eff_k = int(top_k) if remaining == 0 else max(4, int(top_k) // 2)
    k_limit = legal_count if top_k <= 0 else min(eff_k, legal_count)
    top_vals = sorted_vals[:k_limit]
    top_idx = sorted_idx[:k_limit]
    probs = torch.softmax(top_vals, dim=-1)
    if float(min_p) > 0.0 and probs.numel() > 1:
        keep_mp = probs >= (float(min_p) * probs[0])
        keep_mp[0] = True
        probs = probs * keep_mp.to(dtype=probs.dtype)
        probs = probs / probs.sum().clamp(min=1e-12)
    eff_p = float(top_p) if remaining == 0 else min(float(top_p), 0.75)
    if 0.0 < eff_p < 1.0 and probs.numel() > 1:
        cum_probs = torch.cumsum(probs, dim=-1)
        keep = (cum_probs - probs) <= eff_p
        keep[0] = True
        probs = probs * keep.to(dtype=probs.dtype)
        probs = probs / probs.sum().clamp(min=1e-12)
    pick = int(torch.multinomial(probs, num_samples=1).item())
    return int(top_idx[pick].item())


def bits_per_byte(loss_nats: float) -> float:
    """Convert natural-log cross-entropy (nats/byte) to bits-per-byte (BPB)."""
    return float(loss_nats) / math.log(2.0)


def _pad_last(t: torch.Tensor, target: int) -> torch.Tensor:
    pad = target - int(t.shape[-1])
    return t if pad == 0 else F.pad(t, (0, pad))


def _pad_first(t: torch.Tensor, target: int) -> torch.Tensor:
    pad = target - int(t.shape[0])
    return t if pad == 0 else F.pad(t, (0, 0, 0, pad))


def _pad_square(t: torch.Tensor, target: int) -> torch.Tensor:
    pad0 = target - int(t.shape[0])
    pad1 = target - int(t.shape[1])
    return t if (pad0 == 0 and pad1 == 0) else F.pad(t, (0, pad1, 0, pad0))


def _pad_rect(t: torch.Tensor, target0: int, target1: int) -> torch.Tensor:
    pad0 = target0 - int(t.shape[0])
    pad1 = target1 - int(t.shape[1])
    return t if (pad0 == 0 and pad1 == 0) else F.pad(t, (0, pad1, 0, pad0))


def compute_group_tau_band(
    group_idx: int, n_groups: int, tau_min: float = 0.5, tau_max: float = 128.0
) -> tuple[float, float]:
    """Compute non-overlapping log-spaced frequency band `[tau_lo, tau_hi]` for group `group_idx`."""
    if n_groups <= 1:
        return float(tau_min), float(tau_max)
    g = max(0, min(int(group_idx), int(n_groups) - 1))
    ratio = max(1.0 + 1e-6, float(tau_max) / max(1e-6, float(tau_min)))
    lo = float(tau_min) * (ratio ** (g / float(n_groups)))
    hi = float(tau_min) * (ratio ** ((g + 1) / float(n_groups)))
    return lo, hi


@dataclass(frozen=True)
class NativeBackboneConfig:
    d_model: int = 256
    byte_emb_dim: int = 64
    patch_size: int = 4
    n_stages: int = 2
    n_groups: int = 6
    group_units: int | tuple[int, ...] = 256
    rec_rank: int = 32
    unit_gate_rank: int = 16
    use_working_attn: bool = True
    working_attn_heads: int = 4
    working_attn_window: int = 128
    fast_key_dim: int = 32
    fast_val_dim: int = 32
    fast_radius: float = 4.0
    fp1_chunk_patches: int = 16
    psi_rank: int = 16
    tau_min: float = 0.5
    tau_max: float = 384.0
    use_fast_memory: bool = True
    max_seq_bytes: int = 512

    def group_unit_count(self, idx: int) -> int:
        if isinstance(self.group_units, int):
            return self.group_units
        return self.group_units[idx]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if isinstance(self.group_units, tuple):
            d["group_units"] = list(self.group_units)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeBackboneConfig:
        d = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if isinstance(d.get("group_units"), list):
            d["group_units"] = tuple(int(x) for x in d["group_units"])
        return cls(**d)


NATIVE_PRESETS: dict[str, NativeBackboneConfig] = {
    "native_byte_tiny": NativeBackboneConfig(
        d_model=128,
        byte_emb_dim=64,
        patch_size=4,
        n_stages=2,
        n_groups=6,
        group_units=64,
        rec_rank=16,
        unit_gate_rank=8,
        use_working_attn=True,
        working_attn_heads=4,
        working_attn_window=64,
        fast_key_dim=16,
        fast_val_dim=16,
        fast_radius=4.0,
        fp1_chunk_patches=8,
        psi_rank=8,
        tau_min=0.5,
        tau_max=256.0,
        max_seq_bytes=256,
    ),
    "native_byte_small": NativeBackboneConfig(
        d_model=256,
        byte_emb_dim=64,
        patch_size=4,
        n_stages=2,
        n_groups=6,
        group_units=256,
        rec_rank=32,
        unit_gate_rank=16,
        use_working_attn=True,
        working_attn_heads=4,
        working_attn_window=128,
        fast_key_dim=32,
        fast_val_dim=32,
        fast_radius=4.0,
        fp1_chunk_patches=16,
        psi_rank=16,
        tau_min=0.5,
        tau_max=384.0,
        max_seq_bytes=512,
    ),
    "native_byte_mid": NativeBackboneConfig(
        d_model=384,
        byte_emb_dim=64,
        patch_size=4,
        n_stages=2,
        n_groups=6,
        group_units=512,
        rec_rank=48,
        unit_gate_rank=16,
        use_working_attn=True,
        working_attn_heads=6,
        working_attn_window=128,
        fast_key_dim=32,
        fast_val_dim=32,
        fast_radius=4.0,
        fp1_chunk_patches=16,
        psi_rank=24,
        tau_min=0.5,
        tau_max=512.0,
        max_seq_bytes=512,
    ),
}


@dataclass
class NativeSubjectState:
    """Persistent cross-window / cross-session state (H, z, a, F, residual, working_buffer)."""

    h_states: list[torch.Tensor]
    unit_z: list[torch.Tensor]
    unit_a: list[torch.Tensor]
    fast_memories: list[torch.Tensor]
    residual_h: list[torch.Tensor]
    residual_z: list[torch.Tensor]
    residual_a: list[torch.Tensor]
    wb_cache: WorkingBufferCache | None = None

    def detach(self) -> NativeSubjectState:
        return NativeSubjectState(
            h_states=[t.detach() for t in self.h_states],
            unit_z=[t.detach() for t in self.unit_z],
            unit_a=[t.detach() for t in self.unit_a],
            fast_memories=[t.detach() for t in self.fast_memories],
            residual_h=[t.detach() for t in self.residual_h],
            residual_z=[t.detach() for t in self.residual_z],
            residual_a=[t.detach() for t in self.residual_a],
            wb_cache=self.wb_cache.detach() if self.wb_cache is not None else None,
        )

    def clone(self) -> NativeSubjectState:
        return NativeSubjectState(
            h_states=[t.detach().clone() for t in self.h_states],
            unit_z=[t.detach().clone() for t in self.unit_z],
            unit_a=[t.detach().clone() for t in self.unit_a],
            fast_memories=[t.detach().clone() for t in self.fast_memories],
            residual_h=[t.detach().clone() for t in self.residual_h],
            residual_z=[t.detach().clone() for t in self.residual_z],
            residual_a=[t.detach().clone() for t in self.residual_a],
            wb_cache=self.wb_cache.clone() if self.wb_cache is not None else None,
        )

    def copy_from_(self, other: NativeSubjectState) -> None:
        for dst, src in zip(self.h_states, other.h_states, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.unit_z, other.unit_z, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.unit_a, other.unit_a, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.fast_memories, other.fast_memories, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.residual_h, other.residual_h, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.residual_z, other.residual_z, strict=True):
            dst.copy_(src.detach())
        for dst, src in zip(self.residual_a, other.residual_a, strict=True):
            dst.copy_(src.detach())
        if self.wb_cache is not None and other.wb_cache is not None:
            self.wb_cache.copy_from_(other.wb_cache)

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to plain CPU tensors safe for `torch.load(..., weights_only=True)`."""
        out: dict[str, Any] = {
            "h_states": [t.detach().cpu().clone() for t in self.h_states],
            "unit_z": [t.detach().cpu().clone() for t in self.unit_z],
            "unit_a": [t.detach().cpu().clone() for t in self.unit_a],
            "fast_memories": [t.detach().cpu().clone() for t in self.fast_memories],
            "residual_h": [t.detach().cpu().clone() for t in self.residual_h],
            "residual_z": [t.detach().cpu().clone() for t in self.residual_z],
            "residual_a": [t.detach().cpu().clone() for t in self.residual_a],
        }
        if self.wb_cache is not None:
            out["wb_cache"] = self.wb_cache.to_dict()
        return out

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        device: torch.device | None = None,
    ) -> NativeSubjectState:
        def _move(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [x.to(device=device).clone() if device is not None else x.clone() for x in xs]

        raw_wb = data.get("wb_cache")
        wb = (
            WorkingBufferCache.from_dict(raw_wb, device=device)
            if isinstance(raw_wb, dict) and "k_raw" in raw_wb
            else None
        )
        return cls(
            h_states=_move(list(data["h_states"])),
            unit_z=_move(list(data["unit_z"])),
            unit_a=_move(list(data["unit_a"])),
            fast_memories=_move(list(data["fast_memories"])),
            residual_h=_move(list(data.get("residual_h", []))),
            residual_z=_move(list(data.get("residual_z", []))),
            residual_a=_move(list(data.get("residual_a", []))),
            wb_cache=wb,
        )


class BytePatchEncoder(nn.Module):
    """§5.1 Pure UTF-8 byte embedding + 3-layer causal SiLU Conv1d + position-aware patch."""

    CONV_RECEPTIVE_FIELD = 15  # 1 + 2*(1 + 2 + 4)

    def __init__(self, d_model: int, byte_emb_dim: int = 64, patch_size: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.byte_emb_dim = int(byte_emb_dim)
        self.patch_size = int(patch_size)

        self.byte_emb = nn.Embedding(BYTE_VOCAB, self.byte_emb_dim)
        nn.init.normal_(self.byte_emb.weight, std=1.0 / math.sqrt(self.byte_emb_dim))

        # Lossless dynamic macro-byte vocabulary hook (zero residual delta at birth)
        self.dynamic_vocab = DynamicByteVocab()
        self.macro_delta = nn.Parameter(torch.zeros(0, self.byte_emb_dim))

        self.conv1 = nn.Conv1d(self.byte_emb_dim, self.d_model, kernel_size=3, dilation=1)
        self.conv2 = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=2)
        self.conv3 = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, dilation=4)

        # Position-aware intra-patch compressor (preserves byte order 0..patch_size-1)
        self.patch_pos_weight = nn.Parameter(torch.ones(self.patch_size, self.d_model))
        self.patch_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        nn.init.normal_(self.patch_proj.weight, std=0.02)
        nn.init.zeros_(self.patch_proj.bias)

    @staticmethod
    def _chan_scale_floor_norm(h: torch.Tensor) -> torch.Tensor:
        """Per-timestep channel scale-floor norm for `(B, D, T)` tensors."""
        return h * torch.rsqrt(1.0 + h.pow(2).mean(dim=1, keepdim=True))

    def _embed_symbols(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Fast path for pure base bytes (0..258); macro path preserves birth equivalence."""
        if self.dynamic_vocab.vocab_size == BYTE_VOCAB or bool((byte_ids < BYTE_VOCAB).all()):
            return cast(torch.Tensor, self.byte_emb(byte_ids))
        base_ids = byte_ids.clamp(max=BYTE_VOCAB - 1)
        emb: torch.Tensor = cast(torch.Tensor, self.byte_emb(base_ids)).clone()
        macro_mask = byte_ids >= BYTE_VOCAB
        positions = torch.nonzero(macro_mask, as_tuple=False)
        for pos in positions:
            b_idx, t_idx = int(pos[0].item()), int(pos[1].item())
            sid = int(byte_ids[b_idx, t_idx].item())
            raw_b = self.dynamic_vocab.decode_to_bytes([sid])
            raw_t = torch.tensor(list(raw_b), dtype=torch.long, device=byte_ids.device)
            pooled = self.byte_emb(raw_t).mean(dim=0) + self.macro_delta[sid - BYTE_VOCAB]
            emb[b_idx, t_idx] = pooled.to(dtype=emb.dtype)
        return emb

    @torch.no_grad()
    def grow_macro_symbol_neutral_(
        self, raw_bytes: bytes, *, birth_step: int = 0, lineage_tag: str = "chunk_growth"
    ) -> dict[str, Any]:
        """Register a multi-byte macro-symbol with zero residual delta (`0.0` birth shift)."""
        sym_id = self.dynamic_vocab.register_macro(
            raw_bytes, birth_step=birth_step, lineage_tag=lineage_tag
        )
        old = self.macro_delta.detach()
        new_row = torch.zeros(1, self.byte_emb_dim, device=old.device, dtype=old.dtype)
        self.macro_delta = nn.Parameter(torch.cat([old, new_row], dim=0))
        return {
            "op": "grow_macro_symbol_neutral",
            "symbol_id": sym_id,
            "n_bytes": len(raw_bytes),
            "vocab_size": self.dynamic_vocab.vocab_size,
        }

    def compress_patches(
        self, a_byte: torch.Tensor, byte_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compress `(B, T, D)` causal byte features into `(B, P, D)` EOS-isolated patches."""
        bsz, seq_len, d_dim = a_byte.shape
        rem = seq_len % self.patch_size
        pad_len = (self.patch_size - rem) if rem != 0 else 0
        padded = F.pad(a_byte, (0, 0, 0, pad_len)) if pad_len > 0 else a_byte
        n_patches = padded.shape[1] // self.patch_size
        patch_view = padded.view(bsz, n_patches, self.patch_size, d_dim)
        if byte_ids is not None:
            is_eos = byte_ids == EOS_BYTE
            doc_id = is_eos.to(dtype=torch.long).cumsum(dim=1)
            if pad_len > 0:
                doc_id = torch.cat([doc_id, doc_id[:, -1:].expand(bsz, pad_len)], dim=1)
            doc_p = doc_id.view(bsz, n_patches, self.patch_size)
            same_end = (doc_p == doc_p[:, :, -1:]).to(dtype=a_byte.dtype).unsqueeze(-1)
            patch_view = patch_view * same_end
        pos_w = self.patch_pos_weight.to(dtype=a_byte.dtype).view(1, 1, self.patch_size, d_dim)
        weighted = (patch_view * pos_w).mean(dim=2)
        return cast(torch.Tensor, weighted + self.patch_proj(F.silu(weighted)))

    @staticmethod
    def _causal_conv_k3(
        conv: nn.Conv1d, h: torch.Tensor, dilation: int, doc_id: torch.Tensor | None
    ) -> torch.Tensor:
        """Causal Conv1d (`k=3`) that zeroes cross-episode taps when `EOS_BYTE` is present."""
        if doc_id is None:
            return cast(torch.Tensor, conv(F.pad(h, (2 * dilation, 0))))
        bsz, _, seq_len = h.shape
        w = conv.weight  # (C_out, C_in, 3)
        out = F.conv1d(h, w[:, :, 2:3], conv.bias)
        if seq_len > dilation:
            m1 = (doc_id[:, dilation:] == doc_id[:, :-dilation]).to(dtype=out.dtype).unsqueeze(1)
            y1 = F.conv1d(h[:, :, :-dilation], w[:, :, 1:2], None) * m1
            out = out + F.pad(y1, (dilation, 0))
        if seq_len > 2 * dilation:
            d2 = 2 * dilation
            m0 = (doc_id[:, d2:] == doc_id[:, :-d2]).to(dtype=out.dtype).unsqueeze(1)
            y0 = F.conv1d(h[:, :, :-d2], w[:, :, 0:1], None) * m0
            out = out + F.pad(y0, (d2, 0))
        return out

    def forward_last_byte(self, tail_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact `a_byte[:, -1, :]` in O(1) using at most the last 15 causal bytes."""
        if int(tail_ids.shape[0]) == 1 and bool((tail_ids == EOS_BYTE).any()):
            eos_pos = torch.nonzero(tail_ids[0] == EOS_BYTE, as_tuple=False).flatten()
            last_eos = int(eos_pos[-1].item())
            tail_ids = tail_ids[:, last_eos:]
        seq_len = int(tail_ids.shape[1])
        if seq_len < self.CONV_RECEPTIVE_FIELD:
            x = self._embed_symbols(tail_ids).transpose(1, 2)
            h1 = F.silu(self.conv1(F.pad(x, (2, 0))))
            h2 = h1 + F.silu(self.conv2(F.pad(self._chan_scale_floor_norm(h1), (4, 0))))
            h3 = h2 + F.silu(self.conv3(F.pad(self._chan_scale_floor_norm(h2), (8, 0))))
            return h3[:, :, -1]
        tail15 = tail_ids[:, -self.CONV_RECEPTIVE_FIELD :]
        x = self._embed_symbols(tail15).transpose(1, 2)  # (B, E, 15)
        h1 = F.silu(self.conv1(x))  # (B, D, 13)
        h2 = h1[:, :, 4:] + F.silu(self.conv2(self._chan_scale_floor_norm(h1)))  # (B, D, 9)
        h3 = h2[:, :, 8:] + F.silu(self.conv3(self._chan_scale_floor_norm(h2)))  # (B, D, 1)
        return h3.squeeze(-1)

    def forward_local_reflex_feature(self, tail_ids: torch.Tensor) -> torch.Tensor:
        """Compute O(1) bottom-layer causal `conv1` byte feature (`<= 3` bytes) for `< 5 ms` System-1."""
        if int(tail_ids.shape[1]) == 0:
            dev = self.byte_emb.weight.device
            return torch.zeros(
                (int(tail_ids.shape[0]), self.d_model),
                device=dev,
                dtype=self.conv1.weight.dtype,
            )
        tail3 = tail_ids[:, -3:]
        x = self._embed_symbols(tail3).transpose(1, 2)
        seq_len = int(tail3.shape[1])
        if seq_len < 3:
            x = F.pad(x, (3 - seq_len, 0))
        return cast(torch.Tensor, F.silu(self.conv1(x)).squeeze(-1))

    def forward(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return strictly causal per-byte features `(B, T, D)` and patch embeddings `(B, P, D)`."""
        x = self._embed_symbols(byte_ids).transpose(1, 2)  # (B, E, T)
        has_eos = (
            byte_ids.device.type == "cuda"
            or torch.compiler.is_compiling()
            or bool((byte_ids == EOS_BYTE).any())
        )
        doc_id = (byte_ids == EOS_BYTE).to(dtype=torch.long).cumsum(dim=1) if has_eos else None
        h1 = F.silu(self._causal_conv_k3(self.conv1, x, 1, doc_id))
        h2 = h1 + F.silu(
            self._causal_conv_k3(self.conv2, self._chan_scale_floor_norm(h1), 2, doc_id)
        )
        h3 = h2 + F.silu(
            self._causal_conv_k3(self.conv3, self._chan_scale_floor_norm(h2), 4, doc_id)
        )
        a_byte = h3.transpose(1, 2)  # (B, T, D)
        e_patch = self.compress_patches(a_byte, byte_ids=byte_ids)
        return a_byte, e_patch


class StatefulNeuralGroup(nn.Module):
    """Band-locked group with selective unit/group gates, O(U*R) recurrence & Delta-KKT fast memory."""

    def __init__(
        self,
        group_idx: int,
        d_model: int,
        n_units: int,
        rec_rank: int,
        fast_key_dim: int,
        fast_val_dim: int,
        fast_radius: float,
        psi_rank: int,
        tau_init: float,
        tau_min: float = 0.5,
        tau_max: float = 128.0,
        unit_gate_rank: int = 16,
        use_fast_memory: bool = True,
        *,
        is_residual: bool = False,
    ) -> None:
        super().__init__()
        self.group_idx = int(group_idx)
        self.d_model = int(d_model)
        self.n_units = int(n_units)
        self.rec_rank = int(rec_rank)
        self.unit_gate_rank = int(unit_gate_rank)
        self.fast_key_dim = int(fast_key_dim)
        self.fast_val_dim = int(fast_val_dim)
        self.fast_radius = float(fast_radius)
        self.psi_rank = int(psi_rank)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.use_fast_memory = bool(use_fast_memory)
        self.is_residual = bool(is_residual)

        frac = max(
            1e-4,
            min(1.0 - 1e-4, (tau_init - self.tau_min) / max(1e-6, self.tau_max - self.tau_min)),
        )
        self.rho = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac)), dtype=torch.float32))

        in_dim = 4 * self.d_model  # [N(H_g), u_stage, m_g, r_F]
        self.w_slow = nn.Linear(in_dim, self.d_model, bias=False)
        nn.init.normal_(self.w_slow.weight, std=0.02)

        # Input-conditioned selective leak gate around group band anchor tau_g
        self.ell_proj = nn.Linear(in_dim, self.d_model, bias=False)
        nn.init.normal_(self.ell_proj.weight, std=0.01)

        self.psi_u = nn.Parameter(torch.zeros(self.d_model, self.psi_rank))
        self.psi_v = nn.Parameter(torch.randn(in_dim, self.psi_rank) * 0.02)

        # Factorized O(U*R) stateful neural units + low-rank keep-first selective unit gate c_t(x)
        self.unit_r = nn.Parameter(torch.randn(self.n_units, in_dim) * (0.5 / math.sqrt(in_dim)))
        self.unit_p = nn.Parameter(
            torch.randn(self.d_model, self.n_units) * (0.5 / math.sqrt(max(1, self.n_units)))
        )
        self.unit_w_in = nn.Parameter(torch.zeros(self.n_units, self.rec_rank))
        self.unit_w_out = nn.Parameter(
            torch.randn(self.rec_rank, self.n_units) * (0.5 / math.sqrt(max(1, self.n_units)))
        )
        self.unit_gate_in = nn.Linear(in_dim, self.unit_gate_rank, bias=False)
        nn.init.normal_(self.unit_gate_in.weight, std=1.0 / math.sqrt(in_dim))
        self.unit_gate_u = nn.Parameter(
            torch.randn(self.n_units, self.unit_gate_rank)
            * (0.1 / math.sqrt(max(1, self.unit_gate_rank)))
        )
        self.unit_c_logit = nn.Parameter(torch.full((self.n_units,), 1.2))
        self.unit_eta_logit = nn.Parameter(torch.full((self.n_units,), -2.2))
        self.unit_b_raw = nn.Parameter(torch.full((self.n_units,), -2.5))

        self.register_buffer(
            "unit_stage", torch.full((self.n_units,), STAGE_ID["immature"], dtype=torch.long)
        )
        self.unit_stage: torch.Tensor

        self.unit_ids: list[str] = [f"g{self.group_idx}/u{i}" for i in range(self.n_units)]
        self.unit_branches: list[str] = ["base"] * self.n_units
        self.retired_unit_ids: list[str] = []
        self._last_keep_mask: torch.Tensor | None = None

        # Cross-group Q/K/V projections
        self.msg_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.msg_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.msg_v = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.msg_q.weight, std=0.02)
        nn.init.normal_(self.msg_k.weight, std=0.02)
        nn.init.normal_(self.msg_v.weight, std=0.02)

        # Zero-lag query `fast_q([N(H), N(u_in)])` + tick-by-tick error-correcting Delta-FP1
        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        inv_sqrt_2d = 1.0 / math.sqrt(2 * self.d_model)
        self.fast_q = nn.Linear(2 * self.d_model, self.fast_key_dim, bias=False)
        self.fast_k = nn.Linear(self.d_model, self.fast_key_dim, bias=False)
        self.fast_v = nn.Linear(self.d_model, self.fast_val_dim, bias=False)
        self.fast_read_out = nn.Linear(self.fast_val_dim, self.d_model, bias=False)
        self.fast_read_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.fast_alpha = nn.Linear(self.d_model, self.fast_key_dim, bias=True)
        self.fast_gain = nn.Linear(self.d_model, 1, bias=True)
        self.fast_chi = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.fast_q.weight, std=2.0 * inv_sqrt_2d)
        nn.init.normal_(self.fast_k.weight, std=2.0 * inv_sqrt_d)
        nn.init.normal_(self.fast_v.weight, std=2.0 * inv_sqrt_d)
        nn.init.normal_(self.fast_read_out.weight, std=1.0 / math.sqrt(max(1, self.fast_val_dim)))
        nn.init.constant_(self.fast_alpha.bias, 2.5)
        nn.init.constant_(self.fast_chi.bias, 0.0)

        if self.is_residual:
            # CORE_ALG §11.3: zero incoming mapping for residual group at birth
            self.w_slow.weight.data.zero_()
            self.ell_proj.weight.data.zero_()
            self.unit_gate_in.weight.data.zero_()
            self.psi_v.data.zero_()
            self.unit_r.data.zero_()

    def current_tau(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.rho)

    def current_base_ell(self) -> torch.Tensor:
        tau = self.current_tau()
        return (1.0 - torch.exp(-1.0 / tau)).clamp(1e-5, 1.0 - 1e-5)

    def alive_mask(self, dtype: torch.dtype) -> torch.Tensor:
        alive = (self.unit_stage == STAGE_ID["immature"]) | (self.unit_stage == STAGE_ID["mature"])
        return alive.to(dtype=dtype)

    def unit_coefficients(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_bias = self.unit_c_logit.to(dtype=dtype)
        eta = (1e-4 + (1.0 - 1e-4) * torch.sigmoid(self.unit_eta_logit)).to(dtype=dtype)
        b = (2.0 * torch.sigmoid(self.unit_b_raw)).to(dtype=dtype)
        return c_bias, eta, b

    def prepare_tick_tensors(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Hoist invariant masks, smooth gates, splits, and dtype casts once outside the tick loop."""
        d = self.d_model
        alive = self.alive_mask(dtype)
        c_bias, eta, b = self.unit_coefficients(dtype)
        w_in_dt = self.unit_w_in.to(dtype=dtype)
        w_out_dt = self.unit_w_out.to(dtype=dtype)
        ugi_dt = self.unit_gate_in.weight.to(dtype=dtype)
        ugu_dt = self.unit_gate_u.to(dtype=dtype)
        r_dt = self.unit_r.to(dtype=dtype)
        p_dt = self.unit_p.to(dtype=dtype)
        ws_dt = self.w_slow.weight.to(dtype=dtype)
        ep_dt = self.ell_proj.weight.to(dtype=dtype)
        pv_dt = self.psi_v.to(dtype=dtype)
        pu_dt = self.psi_u.to(dtype=dtype)
        base_ell = self.current_base_ell()
        ell_bias = torch.log(base_ell / (1.0 - base_ell)).to(dtype=dtype)
        return {
            "alive": alive,
            "c_bias": c_bias,
            "eta": eta,
            "b": b,
            "w_in_dt": w_in_dt,
            "w_out_dt": w_out_dt,
            "ugi_e": ugi_dt[:, d : 2 * d],
            "ugi_dyn": torch.cat([ugi_dt[:, :d], ugi_dt[:, 2 * d :]], dim=-1),
            "ugu_dt": ugu_dt,
            "r_e": r_dt[:, d : 2 * d],
            "r_dyn": torch.cat([r_dt[:, :d], r_dt[:, 2 * d :]], dim=-1),
            "p_dt": p_dt,
            "ws_e": ws_dt[:, d : 2 * d],
            "ws_dyn": torch.cat([ws_dt[:, :d], ws_dt[:, 2 * d :]], dim=-1),
            "ep_e": ep_dt[:, d : 2 * d],
            "ep_dyn": torch.cat([ep_dt[:, :d], ep_dt[:, 2 * d :]], dim=-1),
            "pv_e": pv_dt[d : 2 * d, :],
            "pv_dyn": torch.cat([pv_dt[:d, :], pv_dt[2 * d :, :]], dim=0),
            "pu_dt": pu_dt,
            "ell_bias": ell_bias,
            "base_ell": base_ell.to(dtype=dtype),
        }

    def step_tick_cached(
        self,
        x_dyn: torch.Tensor,
        e_r: torch.Tensor,
        e_ugi: torch.Tensor,
        e_ws: torch.Tensor,
        e_ep: torch.Tensor,
        e_pv: torch.Tensor,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact v4 tick using pre-hoisted weights & pre-projected patch input."""
        alive = cache["alive"]
        eta = cache["eta"]
        b = cache["b"]
        g_lat = F.linear(x_dyn, cache["ugi_dyn"]) + e_ugi
        c = 0.999 * torch.sigmoid(cache["c_bias"] + F.linear(g_lat, cache["ugu_dt"]))
        z_alive = z_prev * alive
        z_lat = F.linear(z_alive, cache["w_out_dt"])
        v_rec = F.linear(z_lat, cache["w_in_dt"])
        v = F.linear(x_dyn, cache["r_dyn"]) + e_r + v_rec - b * a_prev
        z_next = (c * z_prev + (1.0 - c) * torch.tanh(v)) * alive
        a_next = ((1.0 - eta) * a_prev + eta * z_next) * alive

        psi_out = (x_dyn @ cache["pv_dyn"] + e_pv) @ cache["pu_dt"].t()
        unit_out = F.linear(z_next * alive, cache["p_dt"])
        pre_act = F.linear(x_dyn, cache["ws_dyn"]) + e_ws + psi_out + unit_out
        ell = torch.sigmoid(cache["ell_bias"] + F.linear(x_dyn, cache["ep_dyn"]) + e_ep)
        h_next = (1.0 - ell) * h_prev + ell * torch.tanh(pre_act)
        return h_next, z_next, a_next

    def read_fast(
        self, h_prev: torch.Tensor, u_in: torch.Tensor, f_prev: torch.Tensor
    ) -> torch.Tensor:
        """Zero-lag fast-memory read conditioned jointly on `h_prev` and current `u_in`."""
        if not self.use_fast_memory:
            return torch.zeros_like(h_prev)
        q_in = torch.cat([scale_floor_norm(h_prev), scale_floor_norm(u_in)], dim=-1)
        q = smooth_unit_ball(self.fast_q(q_in))
        v_read = torch.einsum("bkv,bk->bv", f_prev.to(dtype=q.dtype), q)
        raw_r = cast(torch.Tensor, self.fast_read_out(v_read))
        return fast_read_norm(raw_r) * self.fast_read_gain.to(dtype=raw_r.dtype)

    def step_tick(
        self,
        x_g: torch.Tensor,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact synchronous v4 tick (reference path)."""
        dt = x_g.dtype
        alive = self.alive_mask(dt)
        c_bias, eta, b = self.unit_coefficients(dt)
        g_lat = F.linear(x_g, self.unit_gate_in.weight.to(dtype=dt))
        c = 0.999 * torch.sigmoid(c_bias + F.linear(g_lat, self.unit_gate_u.to(dtype=dt)))

        z_alive = z_prev * alive
        z_lat = F.linear(z_alive, self.unit_w_out.to(dtype=dt))
        v_rec = F.linear(z_lat, self.unit_w_in.to(dtype=dt))
        v = F.linear(x_g, self.unit_r.to(dtype=dt)) + v_rec - b * a_prev
        z_next = (c * z_prev + (1.0 - c) * torch.tanh(v)) * alive
        a_next = ((1.0 - eta) * a_prev + eta * z_next) * alive

        psi_out = (x_g @ self.psi_v.to(dtype=dt)) @ self.psi_u.to(dtype=dt).t()
        unit_out = F.linear(z_next * alive, self.unit_p.to(dtype=dt))
        pre_act = self.w_slow(x_g) + psi_out + unit_out

        base_ell = self.current_base_ell()
        ell_bias = torch.log(base_ell / (1.0 - base_ell)).to(dtype=dt)
        ell = torch.sigmoid(ell_bias + self.ell_proj(x_g))
        h_next = (1.0 - ell) * h_prev + ell * torch.tanh(pre_act)
        return h_next, z_next, a_next

    def step_fast_delta(
        self,
        f_prev: torch.Tensor,
        h_cur: torch.Tensor,
        p_allowed: float,
    ) -> torch.Tensor:
        """Exact rank-1 Sherman-Morrison proximal error-correcting fast-memory step."""
        if not self.use_fast_memory or p_allowed <= 0.0:
            return f_prev
        with torch.amp.autocast(f_prev.device.type, enabled=False):
            f_f = f_prev.float()
            h_n = scale_floor_norm(h_cur.float())
            k = smooth_unit_ball(self.fast_k(h_n))  # (B, dk)
            v = smooth_unit_ball(torch.tanh(self.fast_v(h_n)))  # (B, dv)
            alpha = torch.sigmoid(self.fast_alpha(h_n))  # (B, dk)
            beta = 4.0 * torch.sigmoid(self.fast_gain(h_n))  # (B, 1)
            chi = float(p_allowed) * torch.sigmoid(self.fast_chi(h_n))  # (B, 1)

            decay = (1.0 - chi * (1.0 - alpha)).unsqueeze(-1)  # (B, dk, 1)
            f_bar = decay * f_f
            v_pred = torch.einsum("bkv,bk->bv", f_bar, k)
            err = v - v_pred
            k_norm_sq = (k * k).sum(dim=-1, keepdim=True)  # (B, 1)
            cb = chi * beta
            omega = cb / (1.0 + cb * k_norm_sq)  # (B, 1)
            f_cand = f_bar + omega.unsqueeze(-1) * torch.einsum("bk,bv->bkv", k, err)
            f_norm = f_cand.norm(dim=(1, 2), keepdim=True).clamp(min=1e-12)
            scale = (self.fast_radius / f_norm).clamp(max=1.0)
            return cast(torch.Tensor, (f_cand * scale).to(dtype=f_prev.dtype))

    def write_fast_fp1(
        self,
        f_prev: torch.Tensor,
        h_seq: torch.Tensor,
        p_allowed: float,
    ) -> torch.Tensor:
        """Update fast memory via exact KKT constrained quadratic solver `u2_operators.fp1`."""
        if not self.use_fast_memory or p_allowed <= 0.0 or int(h_seq.shape[1]) == 0:
            return f_prev
        bsz = h_seq.shape[0]
        with torch.amp.autocast(f_prev.device.type, enabled=False):
            h_f = h_seq.float()
            k_seq = smooth_unit_ball(self.fast_k(h_f)).float()  # (B, P_seg, dk)
            v_seq = smooth_unit_ball(torch.tanh(self.fast_v(h_f))).float()  # (B, P_seg, dv)
            alpha = torch.sigmoid(self.fast_alpha(h_f[:, -1, :])).float()  # (B, dk)
            gains = (4.0 * torch.sigmoid(self.fast_gain(h_f))).squeeze(-1).float()
            chi_vec = (
                float(p_allowed) * torch.sigmoid(self.fast_chi(h_f[:, -1, :])).squeeze(-1)
            ).float()
            radius = torch.tensor(self.fast_radius, dtype=torch.float32, device=f_prev.device)

            out_list: list[torch.Tensor] = []
            for b_idx in range(bsz):
                f_b = f_prev[b_idx].float()
                norm_b = float(f_b.detach().norm())
                if norm_b > self.fast_radius - 1e-5:
                    f_b = f_b * ((self.fast_radius - 1e-5) / max(1e-12, norm_b))
                f_new = fp1(
                    f_b,
                    k_seq[b_idx].transpose(0, 1),
                    v_seq[b_idx].transpose(0, 1),
                    alpha[b_idx],
                    gains[b_idx],
                    chi_vec[b_idx],
                    radius,
                    allowed=True,
                )
                out_list.append(f_new.to(dtype=f_prev.dtype))
        return torch.stack(out_list, dim=0)


class NativeExperienceCopyHead(nn.Module):
    """U2 §7 Position-sensitive raw-experience copy head powered by `taiji.u2_operators`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rec_emb = nn.Embedding(BYTE_VOCAB, self.d_model)
        nn.init.normal_(self.rec_emb.weight, std=0.02)
        self.route_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pos_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.null_route = nn.Parameter(torch.zeros(1))
        self.lam_head = nn.Linear(self.d_model, 1, bias=True)
        self.gamma_head = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.route_proj.weight, std=0.02)
        nn.init.normal_(self.pos_proj.weight, std=0.02)
        nn.init.constant_(self.lam_head.bias, 1.0)
        nn.init.constant_(self.gamma_head.bias, 0.0)

    def init_cursor(
        self, n_records: int, max_len: int, device: torch.device | None = None
    ) -> CursorState:
        """Create a normalized log-domain cursor initialized in the reset (`zeta=1`) state."""
        return {
            "log_m": torch.full(
                (1, n_records, max_len), -torch.inf, dtype=torch.float32, device=device
            ),
            "log_zeta": torch.zeros((1,), dtype=torch.float32, device=device),
            "log_eta": torch.zeros((1,), dtype=torch.float32, device=device),
            "coverage": torch.zeros((1, n_records, max_len), dtype=torch.float32, device=device),
        }

    def step_emission(
        self,
        ctx_vec: torch.Tensor,
        gen_logits: torch.Tensor,
        cursor: CursorState,
        record_bytes: torch.Tensor,
        record_valid: torch.Tensor,
        utf8_legal_mask: torch.Tensor,
    ) -> Emission:
        """Compute U2 log-domain joint generate/copy emission masked to legal UTF-8 bytes."""
        with torch.amp.autocast(ctx_vec.device.type, enabled=False):
            ctx = ctx_vec.float()
            rec_emb = self.rec_emb(record_bytes.clamp(0, BYTE_VOCAB - 1)).float()  # (R, L, D)
            valid_f = record_valid.float().unsqueeze(-1)
            rec_mean = (rec_emb * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

            scale = 1.0 / math.sqrt(self.d_model)
            rec_logits = torch.einsum("d,rd->r", self.route_proj(ctx), rec_mean)
            rec_logits = rec_logits * scale
            route_scores = torch.cat([rec_logits, self.null_route.float()], dim=0).unsqueeze(0)

            pos_scores = torch.einsum("d,rld->rl", self.pos_proj(ctx), rec_emb) * scale
            pos_scores = pos_scores.unsqueeze(0)

            log_alpha, log_beta = u2_record_inputs(route_scores, pos_scores, record_valid)
            lam = torch.sigmoid(self.lam_head(ctx)).reshape(1)
            gamma = torch.sigmoid(self.gamma_head(ctx)).reshape(1)
            log_gen = F.log_softmax(gen_logits.float(), dim=-1).unsqueeze(0)
            return u2_emission(
                cursor,
                log_alpha,
                log_beta,
                lam,
                gamma,
                log_gen,
                record_bytes,
                record_valid,
                utf8_legal_mask,
            )

    def step_accept(
        self,
        cursor: CursorState,
        em: Emission,
        symbol: int,
        record_bytes: torch.Tensor,
        record_valid: torch.Tensor,
    ) -> CursorState:
        return u2_accept(cursor, em, symbol, record_bytes, record_valid)

    def revoke(
        self, cursor: CursorState, indices: Sequence[int]
    ) -> tuple[CursorState, torch.Tensor]:
        return cast(tuple[CursorState, torch.Tensor], u2_revoke_records(cursor, indices))


class _StageGroupsTickFn(torch.autograd.Function):
    """Fused persistent-group tick rollout replacing per-tick graph/select overhead with batched dW."""

    @staticmethod
    def _scale_floor_norm_vjp(dy: torch.Tensor, y: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        inv_d = 1.0 / float(y.shape[-1])
        dot = (dy * y).sum(dim=-1, keepdim=True) * inv_d
        return r * (dy - dot * y)

    @staticmethod
    def _smooth_unit_ball_vjp(dy: torch.Tensor, y: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        dot = (dy * y).sum(dim=-1, keepdim=True)
        return r * (dy - dot * y)

    @staticmethod
    def _mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """bmm that promotes mixed-precision operands instead of raising.

        Saved activations follow the forward dtype while parameter gradients
        follow the weight dtype, so bf16 runs meet fp32 on the backward path.
        Promote to the wider dtype; callers cast back when storing.
        """
        if left.dtype != right.dtype:
            dtype = torch.promote_types(left.dtype, right.dtype)
            left = left.to(dtype=dtype)
            right = right.to(dtype=dtype)
        return torch.bmm(left, right)

    @staticmethod
    def _batched_dw(a_pgb: torch.Tensor, dy_pgb: torch.Tensor) -> torch.Tensor:
        n_p, n_g, bsz, k_dim = a_pgb.shape
        n_dim = dy_pgb.shape[-1]
        a_flat = a_pgb.permute(1, 3, 0, 2).reshape(n_g, k_dim, n_p * bsz)
        dy_flat = dy_pgb.permute(1, 0, 2, 3).reshape(n_g, n_p * bsz, n_dim)
        return _StageGroupsTickFn._mm(a_flat, dy_flat)

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        H_init: torch.Tensor,
        Z_init: torch.Tensor,
        A_init: torch.Tensor,
        F_init_f: torch.Tensor,
        E_all_p: torch.Tensor,
        E_fq_p: torch.Tensor | None,
        MQKV_T: torch.Tensor,
        XDYN_ALL_T: torch.Tensor,
        UGU_T: torch.Tensor,
        W_out_T: torch.Tensor,
        W_in_T: torch.Tensor,
        PU_T: torch.Tensor,
        P_T: torch.Tensor,
        C_BIAS: torch.Tensor,
        ELL_BIAS: torch.Tensor,
        ETA: torch.Tensor,
        B_ad: torch.Tensor,
        ALIVE: torch.Tensor,
        keep_mask_p: torch.Tensor | None,
        FQ_h_T: torch.Tensor | None,
        FRO_T: torch.Tensor | None,
        FR_GAIN: torch.Tensor | None,
        FWRITE_ALL_T_f: torch.Tensor | None,
        FA_B_f: torch.Tensor | None,
        FG_B_f: torch.Tensor | None,
        FC_B_f: torch.Tensor | None,
        split_sizes: tuple[int, ...],
        fwrite_splits: tuple[int, ...],
        scale: float,
        p_allowed: float,
        f_rad: float,
        use_fast: bool,
        record_prev_f: bool,
        all_alive: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n_p, n_g, bsz, total_proj = E_all_p.shape
        d_dim = H_init.shape[-1]
        u_dim = Z_init.shape[-1]
        rr_dim = W_out_T.shape[-1]
        gr_dim = UGU_T.shape[1]
        pr_dim = PU_T.shape[1]
        dt = E_all_p.dtype
        state_dt = torch.float32
        dev = H_init.device
        weight_in_dtype = MQKV_T.dtype
        if weight_in_dtype != dt:
            MQKV_T = MQKV_T.to(dtype=dt)
            XDYN_ALL_T = XDYN_ALL_T.to(dtype=dt)
            UGU_T = UGU_T.to(dtype=dt)
            W_out_T = W_out_T.to(dtype=dt)
            W_in_T = W_in_T.to(dtype=dt)
            PU_T = PU_T.to(dtype=dt)
            P_T = P_T.to(dtype=dt)
            if FQ_h_T is not None:
                FQ_h_T = FQ_h_T.to(dtype=dt)
            if FRO_T is not None:
                FRO_T = FRO_T.to(dtype=dt)
            if FR_GAIN is not None:
                FR_GAIN = FR_GAIN.to(dtype=dt)
        gb = n_g * bsz
        hollow_b = torch.eye(n_g, dtype=torch.bool, device=dev).unsqueeze(0) if n_g > 1 else None

        H_in_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=state_dt)
        H_out_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=state_dt)
        Z_in_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=state_dt)
        Z_out_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=state_dt)
        A_in_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=state_dt)
        X_dyn_all = torch.empty((n_p, n_g, bsz, 3 * d_dim), device=dev, dtype=dt)
        G_lat_all = torch.empty((n_p, n_g, bsz, gr_dim), device=dev, dtype=dt)
        Z_lat_all = torch.empty((n_p, n_g, bsz, rr_dim), device=dev, dtype=dt)
        X_pv_all = torch.empty((n_p, n_g, bsz, pr_dim), device=dev, dtype=dt)
        C_t_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=state_dt)
        T_v_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=state_dt)
        ELL_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=state_dt)
        T_pre_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=state_dt)
        Q_b_all = torch.empty((n_p, bsz, n_g, d_dim), device=dev, dtype=dt)
        K_b_all = torch.empty((n_p, bsz, n_g, d_dim), device=dev, dtype=dt)
        V_b_all = torch.empty((n_p, bsz, n_g, d_dim), device=dev, dtype=dt)
        attn_all = torch.empty((n_p, bsz, n_g, n_g), device=dev, dtype=dt)
        n_H_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=state_dt)
        r_H_all = torch.empty((n_p, n_g, bsz, 1), device=dev, dtype=state_dt)

        dk_dim = F_init_f.shape[2]
        dv_dim = F_init_f.shape[3]
        f_prev_out = (
            torch.empty((bsz, n_p, dk_dim, dv_dim), device=dev, dtype=torch.float32)
            if (record_prev_f and use_fast)
            else F_init_f.new_empty((0,))
        )

        if use_fast:
            F_in_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim, dv_dim), device=dev, dtype=torch.float32
            )
            q_f_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim), device=dev, dtype=dt
            )
            r_qf_all: torch.Tensor | None = torch.empty((n_p, n_g, bsz, 1), device=dev, dtype=dt)
            v_f_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dv_dim), device=dev, dtype=dt
            )
            r_norm_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, d_dim), device=dev, dtype=dt
            )
            r_rn_all: torch.Tensor | None = torch.empty((n_p, n_g, bsz, 1), device=dev, dtype=dt)
        else:
            F_in_all = None
            q_f_all = None
            r_qf_all = None
            v_f_all = None
            r_norm_all = None
            r_rn_all = None

        do_write = bool(use_fast and p_allowed > 0.0)
        if do_write:
            H_n_f_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, d_dim), device=dev, dtype=torch.float32
            )
            r_Hnf_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            K_f_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim), device=dev, dtype=torch.float32
            )
            r_Kf_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            T_vr_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dv_dim), device=dev, dtype=torch.float32
            )
            V_f_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dv_dim), device=dev, dtype=torch.float32
            )
            r_Vf_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            ALPHA_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim), device=dev, dtype=torch.float32
            )
            BETA_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            CHI_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            ERR_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dv_dim), device=dev, dtype=torch.float32
            )
            OMEGA_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            denom_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1), device=dev, dtype=torch.float32
            )
            F_bar_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim, dv_dim), device=dev, dtype=torch.float32
            )
            F_norm_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, 1, 1), device=dev, dtype=torch.float32
            )
            F_out_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim, dv_dim), device=dev, dtype=torch.float32
            )
        else:
            H_n_f_all = None
            r_Hnf_all = None
            K_f_all = None
            r_Kf_all = None
            T_vr_all = None
            V_f_all = None
            r_Vf_all = None
            ALPHA_all = None
            BETA_all = None
            CHI_all = None
            ERR_all = None
            OMEGA_all = None
            denom_all = None
            F_bar_all = None
            F_norm_all = None
            F_out_all = None

        E_all_list = E_all_p.unbind(0)
        E_fq_list = E_fq_p.unbind(0) if (use_fast and E_fq_p is not None) else None
        keep_list = keep_mask_p.unbind(0) if keep_mask_p is not None else None

        H = H_init.float()
        Z = Z_init.float()
        A = A_init.float()
        F_mem_f = F_init_f
        C_BIAS_f = C_BIAS.float()
        ELL_BIAS_f = ELL_BIAS.float()
        ETA_f = ETA.float()
        B_ad_f = B_ad.float()
        ALIVE_f = ALIVE.float()
        inv_d = 1.0 / float(d_dim)

        for p_idx in range(n_p):
            if record_prev_f and use_fast:
                f_prev_out[:, p_idx] = F_mem_f.mean(dim=0)
            if keep_list is not None:
                keep_b = keep_list[p_idx].view(1, bsz, 1)
                keep_f = keep_b.to(dtype=state_dt)
                H = H * keep_f
                Z = Z * keep_f
                A = A * keep_f
                if use_fast:
                    F_mem_f = F_mem_f * keep_b.unsqueeze(-1).to(dtype=state_dt)

            H_in_all[p_idx] = H
            Z_in_all[p_idx] = Z
            A_in_all[p_idx] = A

            H_dt = H.to(dtype=dt)
            Q, K, V = torch.bmm(H_dt, MQKV_T).split(d_dim, dim=-1)
            Q_b = Q.transpose(0, 1)
            K_b = K.transpose(0, 1)
            V_b = V.transpose(0, 1)
            scores_b = torch.bmm(Q_b, K_b.transpose(1, 2)) * scale
            if hollow_b is not None:
                scores_b = scores_b.masked_fill(hollow_b, -torch.inf)
            attn_b = torch.softmax(scores_b.float(), dim=-1).to(dtype=dt)
            M = torch.bmm(attn_b, V_b).transpose(0, 1)
            Q_b_all[p_idx] = Q_b
            K_b_all[p_idx] = K_b
            V_b_all[p_idx] = V_b
            attn_all[p_idx] = attn_b

            r_H = torch.rsqrt(1.0 + (H * H).mean(dim=-1, keepdim=True))
            n_H = H * r_H
            n_H_dt = n_H.to(dtype=dt)
            r_H_all[p_idx] = r_H
            n_H_all[p_idx] = n_H

            if use_fast:
                assert (
                    F_in_all is not None
                    and q_f_all is not None
                    and r_qf_all is not None
                    and v_f_all is not None
                    and r_norm_all is not None
                    and r_rn_all is not None
                    and E_fq_list is not None
                    and FQ_h_T is not None
                    and FRO_T is not None
                    and FR_GAIN is not None
                )
                F_in_all[p_idx] = F_mem_f
                q_raw = torch.bmm(n_H_dt, FQ_h_T) + E_fq_list[p_idx]
                r_qf = torch.rsqrt(1.0 + (q_raw * q_raw).sum(dim=-1, keepdim=True))
                q_f = q_raw * r_qf
                v_f = torch.bmm(
                    q_f.reshape(gb, 1, dk_dim),
                    F_mem_f.to(dtype=dt).reshape(gb, dk_dim, dv_dim),
                ).view(n_g, bsz, dv_dim)
                r_raw = torch.bmm(v_f, FRO_T)
                r_rn = torch.rsqrt(1e-4 + (r_raw * r_raw).mean(dim=-1, keepdim=True))
                r_norm = r_raw * r_rn
                R_f = r_norm * FR_GAIN
                q_f_all[p_idx] = q_f
                r_qf_all[p_idx] = r_qf
                v_f_all[p_idx] = v_f
                r_norm_all[p_idx] = r_norm
                r_rn_all[p_idx] = r_rn
            else:
                R_f = torch.zeros((n_g, bsz, d_dim), device=dev, dtype=dt)

            X_dyn = torch.cat([n_H_dt, M, R_f], dim=-1)
            X_dyn_all[p_idx] = X_dyn
            proj_sum = torch.bmm(X_dyn, XDYN_ALL_T) + E_all_list[p_idx]
            G_lat, X_r, X_pv, X_ws, X_ep = proj_sum.split(split_sizes, dim=-1)
            G_lat_all[p_idx] = G_lat
            X_pv_all[p_idx] = X_pv

            C_t = 0.999 * torch.sigmoid(C_BIAS_f + torch.bmm(G_lat, UGU_T).float())
            Z_alive = Z if all_alive else (Z * ALIVE_f)
            Z_lat = torch.bmm(Z_alive.to(dtype=dt), W_out_T)
            V_rec = torch.bmm(Z_lat, W_in_T)
            V_in = X_r.float() + V_rec.float() - B_ad_f * A
            T_v = torch.tanh(V_in)
            Z = C_t * Z + (1.0 - C_t) * T_v
            A = (1.0 - ETA_f) * A + ETA_f * Z
            if not all_alive:
                Z = Z * ALIVE_f
                A = A * ALIVE_f
            C_t_all[p_idx] = C_t
            Z_lat_all[p_idx] = Z_lat
            T_v_all[p_idx] = T_v
            Z_out_all[p_idx] = Z

            PSI_out = torch.bmm(X_pv, PU_T)
            UNIT_out = torch.bmm(Z.to(dtype=dt), P_T)
            PRE = X_ws.float() + PSI_out.float() + UNIT_out.float()
            T_pre = torch.tanh(PRE)
            ELL = torch.sigmoid(ELL_BIAS_f + X_ep.float())
            H = (1.0 - ELL) * H + ELL * T_pre
            ELL_all[p_idx] = ELL
            T_pre_all[p_idx] = T_pre
            H_out_all[p_idx] = H

            if do_write:
                assert (
                    H_n_f_all is not None
                    and r_Hnf_all is not None
                    and K_f_all is not None
                    and r_Kf_all is not None
                    and T_vr_all is not None
                    and V_f_all is not None
                    and r_Vf_all is not None
                    and ALPHA_all is not None
                    and BETA_all is not None
                    and CHI_all is not None
                    and ERR_all is not None
                    and OMEGA_all is not None
                    and denom_all is not None
                    and F_bar_all is not None
                    and F_norm_all is not None
                    and F_out_all is not None
                    and FWRITE_ALL_T_f is not None
                    and FA_B_f is not None
                    and FG_B_f is not None
                    and FC_B_f is not None
                )
                H_f = H.float()
                r_Hnf = torch.rsqrt(1.0 + (H_f * H_f).sum(dim=-1, keepdim=True) * inv_d)
                H_n_f = H_f * r_Hnf
                K_r, V_r, A_r, G_r, C_r = torch.bmm(H_n_f, FWRITE_ALL_T_f).split(
                    fwrite_splits, dim=-1
                )
                r_Kf = torch.rsqrt(1.0 + (K_r * K_r).sum(dim=-1, keepdim=True))
                K_f = K_r * r_Kf
                T_vr = torch.tanh(V_r)
                r_Vf = torch.rsqrt(1.0 + (T_vr * T_vr).sum(dim=-1, keepdim=True))
                V_f = T_vr * r_Vf
                ALPHA_f = torch.sigmoid(A_r + FA_B_f)
                BETA_f = 4.0 * torch.sigmoid(G_r + FG_B_f)
                CHI_f = float(p_allowed) * torch.sigmoid(C_r + FC_B_f)
                F_bar = (1.0 - CHI_f * (1.0 - ALPHA_f)).unsqueeze(-1) * F_mem_f
                V_pred = torch.bmm(
                    K_f.reshape(gb, 1, dk_dim), F_bar.reshape(gb, dk_dim, dv_dim)
                ).view(n_g, bsz, dv_dim)
                ERR = V_f - V_pred
                CB = CHI_f * BETA_f
                K_sq = (K_f * K_f).sum(dim=-1, keepdim=True)
                denom = 1.0 + CB * K_sq
                OMEGA = CB / denom
                delta_F = torch.bmm(
                    K_f.reshape(gb, dk_dim, 1),
                    (OMEGA * ERR).reshape(gb, 1, dv_dim),
                ).view(n_g, bsz, dk_dim, dv_dim)
                F_cand = F_bar + delta_F
                F_norm_raw = F_cand.norm(dim=(2, 3), keepdim=True)
                F_mem_f = F_cand * (f_rad / F_norm_raw.clamp(min=1e-12)).clamp(max=1.0)

                H_n_f_all[p_idx] = H_n_f
                r_Hnf_all[p_idx] = r_Hnf
                K_f_all[p_idx] = K_f
                r_Kf_all[p_idx] = r_Kf
                T_vr_all[p_idx] = T_vr
                V_f_all[p_idx] = V_f
                r_Vf_all[p_idx] = r_Vf
                ALPHA_all[p_idx] = ALPHA_f
                BETA_all[p_idx] = BETA_f
                CHI_all[p_idx] = CHI_f
                ERR_all[p_idx] = ERR
                OMEGA_all[p_idx] = OMEGA
                denom_all[p_idx] = denom
                F_bar_all[p_idx] = F_bar
                F_norm_all[p_idx] = F_norm_raw
                F_out_all[p_idx] = F_mem_f

        ctx.split_sizes = split_sizes
        ctx.fwrite_splits = fwrite_splits
        ctx.scale = float(scale)
        ctx.p_allowed = float(p_allowed)
        ctx.f_rad = float(f_rad)
        ctx.use_fast = bool(use_fast)
        ctx.do_write = bool(do_write)
        ctx.record_prev_f = bool(record_prev_f)
        ctx.all_alive = bool(all_alive)
        ctx.compute_dtype = dt
        ctx.weight_in_dtype = weight_in_dtype
        ctx.state_in_dtype = H_init.dtype
        ctx.c_bias_dtype = C_BIAS.dtype
        ctx.ell_bias_dtype = ELL_BIAS.dtype
        ctx.save_for_backward(
            MQKV_T,
            XDYN_ALL_T,
            UGU_T,
            W_out_T,
            W_in_T,
            PU_T,
            P_T,
            ETA,
            B_ad,
            ALIVE,
            keep_mask_p,
            FQ_h_T,
            FRO_T,
            FR_GAIN,
            FWRITE_ALL_T_f,
            H_in_all,
            H_out_all,
            Z_in_all,
            Z_out_all,
            A_in_all,
            X_dyn_all,
            G_lat_all,
            Z_lat_all,
            X_pv_all,
            C_t_all,
            T_v_all,
            ELL_all,
            T_pre_all,
            Q_b_all,
            K_b_all,
            V_b_all,
            attn_all,
            n_H_all,
            r_H_all,
            F_in_all,
            q_f_all,
            r_qf_all,
            v_f_all,
            r_norm_all,
            r_rn_all,
            H_n_f_all,
            r_Hnf_all,
            K_f_all,
            r_Kf_all,
            T_vr_all,
            V_f_all,
            r_Vf_all,
            ALPHA_all,
            BETA_all,
            CHI_all,
            ERR_all,
            OMEGA_all,
            denom_all,
            F_bar_all,
            F_norm_all,
            F_out_all,
        )
        H_stack = H_out_all.permute(1, 2, 0, 3).contiguous().to(dtype=dt)
        return H_stack, H, Z, A, F_mem_f, f_prev_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        g_H_stack: torch.Tensor | None,
        g_H_final: torch.Tensor | None,
        g_Z_final: torch.Tensor | None,
        g_A_final: torch.Tensor | None,
        g_F_final: torch.Tensor | None,
        g_f_prev: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        (
            MQKV_T,
            XDYN_ALL_T,
            UGU_T,
            W_out_T,
            W_in_T,
            PU_T,
            P_T,
            ETA,
            B_ad,
            ALIVE,
            keep_mask_p,
            FQ_h_T,
            FRO_T,
            FR_GAIN,
            FWRITE_ALL_T_f,
            H_in_all,
            H_out_all,
            Z_in_all,
            Z_out_all,
            A_in_all,
            X_dyn_all,
            G_lat_all,
            Z_lat_all,
            X_pv_all,
            C_t_all,
            T_v_all,
            ELL_all,
            T_pre_all,
            Q_b_all,
            K_b_all,
            V_b_all,
            attn_all,
            n_H_all,
            r_H_all,
            F_in_all,
            q_f_all,
            r_qf_all,
            v_f_all,
            r_norm_all,
            r_rn_all,
            H_n_f_all,
            r_Hnf_all,
            K_f_all,
            r_Kf_all,
            T_vr_all,
            V_f_all,
            r_Vf_all,
            ALPHA_all,
            BETA_all,
            CHI_all,
            ERR_all,
            OMEGA_all,
            denom_all,
            F_bar_all,
            F_norm_all,
            F_out_all,
        ) = ctx.saved_tensors

        scale: float = ctx.scale
        p_allowed: float = ctx.p_allowed
        f_rad: float = ctx.f_rad
        use_fast: bool = ctx.use_fast
        do_write: bool = ctx.do_write
        record_prev_f: bool = ctx.record_prev_f
        all_alive: bool = ctx.all_alive

        n_p, n_g, bsz, d_dim = H_in_all.shape
        u_dim = Z_in_all.shape[-1]
        rr_dim = W_out_T.shape[-1]
        total_proj = XDYN_ALL_T.shape[-1]
        dt: torch.dtype = ctx.compute_dtype
        weight_in_dtype: torch.dtype = ctx.weight_in_dtype
        state_in_dtype: torch.dtype = ctx.state_in_dtype
        c_bias_dtype: torch.dtype = ctx.c_bias_dtype
        ell_bias_dtype: torch.dtype = ctx.ell_bias_dtype
        dev = H_in_all.device
        gb = n_g * bsz
        dk_dim = F_in_all.shape[3] if F_in_all is not None else 0
        dv_dim = F_in_all.shape[4] if F_in_all is not None else 0
        ETA_f = ETA.float()
        B_ad_f = B_ad.float()
        ALIVE_f = ALIVE.float()

        # Pre-transpose weights once outside the reverse loop
        MQKV_T_t = MQKV_T.transpose(1, 2).contiguous()
        XDYN_ALL_T_t = XDYN_ALL_T.transpose(1, 2).contiguous()
        UGU_T_t = UGU_T.transpose(1, 2).contiguous()
        W_out_T_t = W_out_T.transpose(1, 2).contiguous()
        W_in_T_t = W_in_T.transpose(1, 2).contiguous()
        PU_T_t = PU_T.transpose(1, 2).contiguous()
        P_T_t = P_T.transpose(1, 2).contiguous()
        FQ_h_T_t = (
            FQ_h_T.transpose(1, 2).contiguous() if (use_fast and FQ_h_T is not None) else None
        )
        FRO_T_t = FRO_T.transpose(1, 2).contiguous() if (use_fast and FRO_T is not None) else None
        FWRITE_ALL_T_f_t = (
            FWRITE_ALL_T_f.transpose(1, 2).contiguous()
            if (do_write and FWRITE_ALL_T_f is not None)
            else None
        )

        # Pre-allocate gradient buffers for single wide batched dW calls
        dQKV_all = torch.empty((n_p, n_g, bsz, 3 * d_dim), device=dev, dtype=dt)
        dE_all_p = torch.empty((n_p, n_g, bsz, total_proj), device=dev, dtype=dt)
        dC_pre_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=dt)
        dZ_lat_all = torch.empty((n_p, n_g, bsz, rr_dim), device=dev, dtype=dt)
        dV_in_all = torch.empty((n_p, n_g, bsz, u_dim), device=dev, dtype=dt)
        dPRE_all = torch.empty((n_p, n_g, bsz, d_dim), device=dev, dtype=dt)
        if use_fast:
            dE_fq_p: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, dk_dim), device=dev, dtype=dt
            )
            dr_raw_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, d_dim), device=dev, dtype=dt
            )
            dFR_GAIN_acc: torch.Tensor | None = torch.zeros(
                (n_g, 1, 1), device=dev, dtype=torch.float32
            )
        else:
            dE_fq_p = None
            dr_raw_all = None
            dFR_GAIN_acc = None
        if do_write:
            assert FWRITE_ALL_T_f is not None
            dfw_proj_all: torch.Tensor | None = torch.empty(
                (n_p, n_g, bsz, FWRITE_ALL_T_f.shape[-1]), device=dev, dtype=torch.float32
            )
        else:
            dfw_proj_all = None

        dETA_acc = torch.zeros((n_g, 1, u_dim), device=dev, dtype=torch.float32)
        dB_ad_acc = torch.zeros((n_g, 1, u_dim), device=dev, dtype=torch.float32)

        dH = g_H_final.float().clone() if g_H_final is not None else torch.zeros_like(H_in_all[0])
        dZ = g_Z_final.float().clone() if g_Z_final is not None else torch.zeros_like(Z_in_all[0])
        dA = g_A_final.float().clone() if g_A_final is not None else torch.zeros_like(A_in_all[0])
        if g_F_final is not None:
            dF_f = g_F_final.float().clone()
        elif use_fast:
            dF_f = torch.zeros((n_g, bsz, dk_dim, dv_dim), device=dev, dtype=torch.float32)
        else:
            dF_f = torch.zeros((n_g, bsz, 0, 0), device=dev, dtype=torch.float32)

        g_H_stack_p = g_H_stack.permute(2, 0, 1, 3) if g_H_stack is not None else None
        g_f_prev_p = (
            g_f_prev.transpose(0, 1).float()
            if (g_f_prev is not None and g_f_prev.numel() > 0 and record_prev_f and use_fast)
            else None
        )
        keep_list = keep_mask_p.unbind(0) if keep_mask_p is not None else None
        inv_c_cap = 1.0 / 0.999
        inv_p_allowed = (1.0 / float(p_allowed)) if do_write else 0.0
        inv_rad_sq = 1.0 / max(1e-12, f_rad * f_rad)

        for p_idx in range(n_p - 1, -1, -1):
            # 1. Reverse Delta-FP1
            if do_write:
                assert (
                    F_in_all is not None
                    and H_n_f_all is not None
                    and r_Hnf_all is not None
                    and K_f_all is not None
                    and r_Kf_all is not None
                    and T_vr_all is not None
                    and V_f_all is not None
                    and r_Vf_all is not None
                    and ALPHA_all is not None
                    and BETA_all is not None
                    and CHI_all is not None
                    and ERR_all is not None
                    and OMEGA_all is not None
                    and denom_all is not None
                    and F_bar_all is not None
                    and F_norm_all is not None
                    and F_out_all is not None
                    and dfw_proj_all is not None
                    and FWRITE_ALL_T_f_t is not None
                )
                F0_f = F_in_all[p_idx]
                F1_f = F_out_all[p_idx]
                F_norm_raw = F_norm_all[p_idx]
                active = F_norm_raw > f_rad
                if dev.type == "cuda" or torch.compiler.is_compiling() or bool(active.any()):
                    s_proj = f_rad / F_norm_raw.clamp(min=1e-12)
                    dot_F = (dF_f * F1_f).sum(dim=(2, 3), keepdim=True) * inv_rad_sq
                    dF_active = s_proj * (dF_f - dot_F * F1_f)
                    dF_cand = torch.where(active, dF_active, dF_f)
                else:
                    dF_cand = dF_f

                K_f = K_f_all[p_idx]
                V_f = V_f_all[p_idx]
                ALPHA_f = ALPHA_all[p_idx]
                BETA_f = BETA_all[p_idx]
                CHI_f = CHI_all[p_idx]
                ERR = ERR_all[p_idx]
                OMEGA = OMEGA_all[p_idx]
                denom = denom_all[p_idx]
                F_bar = F_bar_all[p_idx]
                U_err = OMEGA * ERR

                dK_f = torch.bmm(
                    dF_cand.reshape(gb, dk_dim, dv_dim), U_err.reshape(gb, dv_dim, 1)
                ).view(n_g, bsz, dk_dim)
                dU_err = torch.bmm(
                    K_f.reshape(gb, 1, dk_dim), dF_cand.reshape(gb, dk_dim, dv_dim)
                ).view(n_g, bsz, dv_dim)
                dOMEGA = (dU_err * ERR).sum(dim=-1, keepdim=True)
                dERR = dU_err * OMEGA

                dCB = dOMEGA / (denom * denom)
                dK_sq = -dOMEGA * (OMEGA * OMEGA)
                dK_f = dK_f + 2.0 * dK_sq * K_f
                dCHI_f = dCB * BETA_f
                dBETA_f = dCB * CHI_f

                dV_f = dERR
                dV_pred = -dERR
                dK_f = dK_f + torch.bmm(
                    dV_pred.reshape(gb, 1, dv_dim),
                    F_bar.reshape(gb, dk_dim, dv_dim).transpose(1, 2),
                ).view(n_g, bsz, dk_dim)
                dF_bar = dF_cand + torch.bmm(
                    K_f.reshape(gb, dk_dim, 1), dV_pred.reshape(gb, 1, dv_dim)
                ).view(n_g, bsz, dk_dim, dv_dim)

                decay = 1.0 - CHI_f * (1.0 - ALPHA_f)
                dF_f = dF_bar * decay.unsqueeze(-1)
                ddecay = (dF_bar * F0_f).sum(dim=-1)
                dALPHA_f = ddecay * CHI_f
                dCHI_f = dCHI_f - (ddecay * (1.0 - ALPHA_f)).sum(dim=-1, keepdim=True)

                dK_r = _StageGroupsTickFn._smooth_unit_ball_vjp(dK_f, K_f, r_Kf_all[p_idx])
                T_vr = T_vr_all[p_idx]
                dT_vr = _StageGroupsTickFn._smooth_unit_ball_vjp(dV_f, V_f, r_Vf_all[p_idx])
                dV_r = dT_vr * (1.0 - T_vr * T_vr)
                dA_r = dALPHA_f * ALPHA_f * (1.0 - ALPHA_f)
                dG_r = dBETA_f * BETA_f * (1.0 - 0.25 * BETA_f)
                dC_r = dCHI_f * CHI_f * (1.0 - CHI_f * inv_p_allowed)

                dfw_proj = torch.cat([dK_r, dV_r, dA_r, dG_r, dC_r], dim=-1)
                dfw_proj_all[p_idx] = dfw_proj
                dH_n_f = torch.bmm(dfw_proj, FWRITE_ALL_T_f_t)
                dH_write = _StageGroupsTickFn._scale_floor_norm_vjp(
                    dH_n_f, H_n_f_all[p_idx], r_Hnf_all[p_idx]
                )
                dH = dH + dH_write

            # 2. Add H_stack upstream grad
            if g_H_stack_p is not None:
                dH = dH + g_H_stack_p[p_idx].float()

            # 3. Reverse group state update
            H0 = H_in_all[p_idx]
            ELL = ELL_all[p_idx]
            T_pre = T_pre_all[p_idx]
            dH0 = dH * (1.0 - ELL)
            dT_pre = dH * ELL
            dELL = dH * (T_pre - H0)
            dX_ep = dELL * ELL * (1.0 - ELL)
            dPRE = dT_pre * (1.0 - T_pre * T_pre)
            dPRE_dt = dPRE.to(dtype=dt)
            dPRE_all[p_idx] = dPRE_dt
            dX_ws_dt = dPRE_dt
            dX_pv = torch.bmm(dPRE_dt, PU_T_t)
            dZ1 = dZ + torch.bmm(dPRE_dt, P_T_t).float()

            # 4. Reverse unit recurrence
            if not all_alive:
                dZ1 = dZ1 * ALIVE_f
                dA1 = dA * ALIVE_f
            else:
                dA1 = dA
            Z0 = Z_in_all[p_idx]
            Z1 = Z_out_all[p_idx]
            A0 = A_in_all[p_idx]
            C_t = C_t_all[p_idx]
            T_v = T_v_all[p_idx]

            dZ1 = dZ1 + dA1 * ETA_f
            dA0 = dA1 * (1.0 - ETA_f)
            dETA_acc += (dA1 * (Z1 - A0)).sum(dim=1, keepdim=True)

            dZ0 = dZ1 * C_t
            dT_v = dZ1 * (1.0 - C_t)
            dV_in = dT_v * (1.0 - T_v * T_v)
            dV_in_dt = dV_in.to(dtype=dt)
            dV_in_all[p_idx] = dV_in_dt
            dX_r_dt = dV_in_dt
            dA0 = dA0 - dV_in * B_ad_f
            dB_ad_acc -= (dV_in * A0).sum(dim=1, keepdim=True)

            dC_t = dZ1 * (Z0 - T_v)
            dC_pre = dC_t * C_t * (1.0 - C_t * inv_c_cap)
            dC_pre_dt = dC_pre.to(dtype=dt)
            dC_pre_all[p_idx] = dC_pre_dt
            dG_lat = torch.bmm(dC_pre_dt, UGU_T_t)

            dZ_lat = torch.bmm(dV_in_dt, W_in_T_t)
            dZ_lat_all[p_idx] = dZ_lat
            dZ_alive = torch.bmm(dZ_lat, W_out_T_t).float()
            dZ0 = dZ0 + (dZ_alive if all_alive else (dZ_alive * ALIVE_f))

            # 5. Reverse main projections
            dproj = torch.cat([dG_lat, dX_r_dt, dX_pv, dX_ws_dt, dX_ep.to(dtype=dt)], dim=-1)
            dE_all_p[p_idx] = dproj
            dX_dyn = torch.bmm(dproj, XDYN_ALL_T_t)
            dn_H, dM, dR_f = dX_dyn.split(d_dim, dim=-1)

            # 6. Reverse fast memory read
            if use_fast:
                assert (
                    F_in_all is not None
                    and q_f_all is not None
                    and r_qf_all is not None
                    and v_f_all is not None
                    and r_norm_all is not None
                    and r_rn_all is not None
                    and dE_fq_p is not None
                    and dr_raw_all is not None
                    and dFR_GAIN_acc is not None
                    and FR_GAIN is not None
                    and FRO_T_t is not None
                    and FQ_h_T_t is not None
                )
                r_norm = r_norm_all[p_idx]
                dFR_GAIN_acc += (dR_f.float() * r_norm.float()).sum(dim=(1, 2), keepdim=True)
                dr_norm = dR_f * FR_GAIN
                dr_raw = _StageGroupsTickFn._scale_floor_norm_vjp(dr_norm, r_norm, r_rn_all[p_idx])
                dr_raw_all[p_idx] = dr_raw.to(dtype=dr_raw_all.dtype)
                dv_f = _StageGroupsTickFn._mm(dr_raw, FRO_T_t)
                q_f = q_f_all[p_idx]
                F0_dt = F_in_all[p_idx].to(dtype=dt)
                dq_f = _StageGroupsTickFn._mm(
                    dv_f.reshape(gb, 1, dv_dim), F0_dt.reshape(gb, dk_dim, dv_dim).transpose(1, 2)
                ).view(n_g, bsz, dk_dim)
                dF0_read_f = (
                    _StageGroupsTickFn._mm(q_f.reshape(gb, dk_dim, 1), dv_f.reshape(gb, 1, dv_dim))
                    .view(n_g, bsz, dk_dim, dv_dim)
                    .float()
                )
                dF_f = dF_f + dF0_read_f
                dq_raw = _StageGroupsTickFn._smooth_unit_ball_vjp(dq_f, q_f, r_qf_all[p_idx])
                dE_fq_p[p_idx] = dq_raw.to(dtype=dE_fq_p.dtype)
                dn_H_f = dn_H.float() + _StageGroupsTickFn._mm(dq_raw, FQ_h_T_t).float()
            else:
                dn_H_f = dn_H.float()

            # 7. Reverse scale_floor_norm(H0)
            dH0 = dH0 + _StageGroupsTickFn._scale_floor_norm_vjp(
                dn_H_f, n_H_all[p_idx], r_H_all[p_idx]
            )

            # 8. Reverse hollow cross-group messaging
            Q_b = Q_b_all[p_idx]
            K_b = K_b_all[p_idx]
            V_b = V_b_all[p_idx]
            attn_b = attn_all[p_idx]
            dM_b = dM.transpose(0, 1)
            dattn_b = _StageGroupsTickFn._mm(dM_b, V_b.transpose(1, 2))
            dV_b = _StageGroupsTickFn._mm(attn_b.transpose(1, 2), dM_b)
            dot_a = (dattn_b * attn_b).sum(dim=-1, keepdim=True)
            dscores_b = attn_b * (dattn_b - dot_a) * scale
            dQ_b = _StageGroupsTickFn._mm(dscores_b, K_b)
            dK_b = _StageGroupsTickFn._mm(dscores_b.transpose(1, 2), Q_b)
            dQKV = torch.cat(
                [dQ_b.transpose(0, 1), dK_b.transpose(0, 1), dV_b.transpose(0, 1)], dim=-1
            )
            dQKV_all[p_idx] = dQKV.to(dtype=dQKV_all.dtype)
            dH0 = dH0 + _StageGroupsTickFn._mm(dQKV, MQKV_T_t).float()

            # 9. Reverse EOS reset mask
            if keep_list is not None:
                keep_b = keep_list[p_idx].view(1, bsz, 1)
                keep_f = keep_b.to(dtype=torch.float32)
                dH0 = dH0 * keep_f
                dZ0 = dZ0 * keep_f
                dA0 = dA0 * keep_f
                if use_fast:
                    dF_f = dF_f * keep_b.unsqueeze(-1).to(dtype=torch.float32)

            # 10. Add f_prev gradient (recorded before EOS mask in forward)
            if g_f_prev_p is not None:
                dF_f = dF_f + (g_f_prev_p[p_idx] / float(n_g)).unsqueeze(0)

            dH, dZ, dA = dH0, dZ0, dA0

        # Batch parameter weight gradients across K = P * B in single wide bmm kernels
        dMQKV_T = _StageGroupsTickFn._batched_dw(H_in_all.to(dtype=dt), dQKV_all)
        dXDYN_ALL_T = _StageGroupsTickFn._batched_dw(X_dyn_all, dE_all_p)
        dUGU_T = _StageGroupsTickFn._batched_dw(G_lat_all, dC_pre_all)
        Z_alive_all = (Z_in_all if all_alive else (Z_in_all * ALIVE_f.unsqueeze(0))).to(dtype=dt)
        dW_out_T = _StageGroupsTickFn._batched_dw(Z_alive_all, dZ_lat_all)
        dW_in_T = _StageGroupsTickFn._batched_dw(Z_lat_all, dV_in_all)
        dPU_T = _StageGroupsTickFn._batched_dw(X_pv_all, dPRE_all)
        dP_T = _StageGroupsTickFn._batched_dw(Z_out_all.to(dtype=dt), dPRE_all)
        dC_BIAS = dC_pre_all.float().sum(dim=(0, 2)).unsqueeze(1).to(dtype=c_bias_dtype)
        dELL_BIAS = (
            dE_all_p[..., -d_dim:]
            .float()
            .sum(dim=(0, 2, 3))
            .view(n_g, 1, 1)
            .to(dtype=ell_bias_dtype)
        )
        dETA = dETA_acc.to(dtype=ETA.dtype)
        dB_ad = dB_ad_acc.to(dtype=B_ad.dtype)

        if use_fast:
            assert dE_fq_p is not None and dr_raw_all is not None and v_f_all is not None
            dFQ_h_T: torch.Tensor | None = _StageGroupsTickFn._batched_dw(
                n_H_all.to(dtype=dt), dE_fq_p
            )
            dFRO_T: torch.Tensor | None = _StageGroupsTickFn._batched_dw(v_f_all, dr_raw_all)
            assert dFR_GAIN_acc is not None
            dFR_GAIN: torch.Tensor | None = dFR_GAIN_acc.to(dtype=dt)
        else:
            dFQ_h_T = None
            dFRO_T = None
            dFR_GAIN = None

        if do_write:
            assert dfw_proj_all is not None and H_n_f_all is not None
            dFWRITE_ALL_T_f: torch.Tensor | None = _StageGroupsTickFn._batched_dw(
                H_n_f_all, dfw_proj_all
            )
            off_a = dk_dim + dv_dim
            dFA_B_f: torch.Tensor | None = (
                dfw_proj_all[..., off_a : off_a + dk_dim].sum(dim=(0, 2)).unsqueeze(1)
            )
            dFG_B_f: torch.Tensor | None = dfw_proj_all[..., -2:-1].sum(dim=(0, 2)).unsqueeze(1)
            dFC_B_f: torch.Tensor | None = dfw_proj_all[..., -1:].sum(dim=(0, 2)).unsqueeze(1)
        else:
            dFWRITE_ALL_T_f = None
            dFA_B_f = None
            dFG_B_f = None
            dFC_B_f = None

        if weight_in_dtype != dt:
            dMQKV_T = dMQKV_T.to(dtype=weight_in_dtype)
            dXDYN_ALL_T = dXDYN_ALL_T.to(dtype=weight_in_dtype)
            dUGU_T = dUGU_T.to(dtype=weight_in_dtype)
            dW_out_T = dW_out_T.to(dtype=weight_in_dtype)
            dW_in_T = dW_in_T.to(dtype=weight_in_dtype)
            dPU_T = dPU_T.to(dtype=weight_in_dtype)
            dP_T = dP_T.to(dtype=weight_in_dtype)
            if dFQ_h_T is not None:
                dFQ_h_T = dFQ_h_T.to(dtype=weight_in_dtype)
            if dFRO_T is not None:
                dFRO_T = dFRO_T.to(dtype=weight_in_dtype)
            if dFR_GAIN is not None:
                dFR_GAIN = dFR_GAIN.to(dtype=weight_in_dtype)

        return (
            dH.to(dtype=state_in_dtype),
            dZ.to(dtype=state_in_dtype),
            dA.to(dtype=state_in_dtype),
            dF_f,
            dE_all_p,
            dE_fq_p,
            dMQKV_T,
            dXDYN_ALL_T,
            dUGU_T,
            dW_out_T,
            dW_in_T,
            dPU_T,
            dP_T,
            dC_BIAS,
            dELL_BIAS,
            dETA,
            dB_ad,
            None,
            None,
            dFQ_h_T,
            dFRO_T,
            dFR_GAIN,
            dFWRITE_ALL_T_f,
            dFA_B_f,
            dFG_B_f,
            dFC_B_f,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class TaijiNativeCognitiveBackbone(nn.Module):
    """态极 Native Byte-Group Cognitive Backbone v4 (2x3 Hierarchy + Working Attn + Delta-FP1)."""

    def __init__(self, cfg: NativeBackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.growth_lineage: list[dict[str, Any]] = []

        self.encoder = BytePatchEncoder(cfg.d_model, cfg.byte_emb_dim, cfg.patch_size)
        groups_list: list[nn.Module] = []
        for i in range(cfg.n_groups):
            t_lo, t_hi = compute_group_tau_band(i, cfg.n_groups, cfg.tau_min, cfg.tau_max)
            t_init = math.sqrt(t_lo * t_hi)
            groups_list.append(
                StatefulNeuralGroup(
                    group_idx=i,
                    d_model=cfg.d_model,
                    n_units=cfg.group_unit_count(i),
                    rec_rank=cfg.rec_rank,
                    fast_key_dim=cfg.fast_key_dim,
                    fast_val_dim=cfg.fast_val_dim,
                    fast_radius=cfg.fast_radius,
                    psi_rank=cfg.psi_rank,
                    tau_init=t_init,
                    tau_min=t_lo,
                    tau_max=t_hi,
                    unit_gate_rank=cfg.unit_gate_rank,
                    use_fast_memory=cfg.use_fast_memory,
                )
            )
        self.groups = nn.ModuleList(groups_list)
        self.residual_groups = nn.ModuleList()

        self._stage_ranges = self._compute_stage_ranges(cfg.n_groups, cfg.n_stages)
        n_eff_stages = len(self._stage_ranges)

        inv_sqrt_d = 1.0 / math.sqrt(cfg.d_model)
        self.group_read_projs = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_model, bias=False) for _ in range(cfg.n_groups)]
        )
        for p_lin in self.group_read_projs:
            nn.init.normal_(cast(nn.Linear, p_lin).weight, std=inv_sqrt_d)

        self.stage_routers = nn.ModuleList()
        self.stage_ffn_gates = nn.ModuleList()
        self.stage_ffn_ups = nn.ModuleList()
        self.stage_ffn_downs = nn.ModuleList()
        ffn_dim = 2 * cfg.d_model
        for s_lo, s_hi in self._stage_ranges:
            r_lin = nn.Linear(2 * cfg.d_model, max(1, s_hi - s_lo), bias=True)
            nn.init.normal_(r_lin.weight, std=0.02)
            nn.init.zeros_(r_lin.bias)
            self.stage_routers.append(r_lin)

            fg = nn.Linear(cfg.d_model, ffn_dim, bias=False)
            fu = nn.Linear(cfg.d_model, ffn_dim, bias=False)
            fd = nn.Linear(ffn_dim, cfg.d_model, bias=False)
            nn.init.normal_(fg.weight, std=inv_sqrt_d)
            nn.init.normal_(fu.weight, std=inv_sqrt_d)
            nn.init.normal_(fd.weight, std=0.5 / math.sqrt(ffn_dim))
            self.stage_ffn_gates.append(fg)
            self.stage_ffn_ups.append(fu)
            self.stage_ffn_downs.append(fd)

        # Bounded causal RoPE Working-Buffer Patch Attention bridging Stage 0 -> Stage 1
        self.working_attn: WorkingBufferPatchAttention | None = None
        if cfg.use_working_attn and n_eff_stages >= 1:
            n_heads = cfg.working_attn_heads
            if cfg.d_model % n_heads != 0:
                n_heads = math.gcd(cfg.d_model, max(1, n_heads)) or 1
            self.working_attn = WorkingBufferPatchAttention(
                cfg.d_model,
                n_heads=n_heads,
                window_size=cfg.working_attn_window,
            )

        # Zero-lag byte-level fast-memory cross-readout + offset-aware SwiGLU byte decoder
        self.byte_fast_q: nn.Linear | None = None
        self.byte_fast_out: nn.Linear | None = None
        self.byte_fast_gain: nn.Parameter | None = None
        if cfg.use_fast_memory:
            self.byte_fast_q = nn.Linear(cfg.d_model, cfg.fast_key_dim, bias=False)
            self.byte_fast_out = nn.Linear(cfg.fast_val_dim, cfg.d_model, bias=False)
            self.byte_fast_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
            nn.init.normal_(self.byte_fast_q.weight, std=2.0 * inv_sqrt_d)
            nn.init.normal_(
                self.byte_fast_out.weight, std=1.0 / math.sqrt(max(1, cfg.fast_val_dim))
            )

        inv_sqrt_2d = 1.0 / math.sqrt(2 * cfg.d_model)
        self.patch_offset_emb = nn.Parameter(torch.zeros(cfg.patch_size, cfg.d_model))
        self.dec_ctx_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dec_gate = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=True)
        self.dec_up = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=True)
        self.dec_down = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.byte_out = nn.Linear(cfg.d_model, OUT_VOCAB, bias=True)
        nn.init.normal_(self.dec_ctx_proj.weight, std=inv_sqrt_d)
        nn.init.normal_(self.dec_gate.weight, std=inv_sqrt_2d)
        nn.init.zeros_(self.dec_gate.bias)
        nn.init.normal_(self.dec_up.weight, std=inv_sqrt_2d)
        nn.init.zeros_(self.dec_up.bias)
        nn.init.normal_(self.dec_down.weight, std=0.5 * inv_sqrt_d)
        nn.init.normal_(self.byte_out.weight, std=0.05)
        nn.init.zeros_(self.byte_out.bias)

        # U2 §7 position-sensitive raw-experience copy head (used on experience-grounded rollout)
        self.copy_head = NativeExperienceCopyHead(cfg.d_model)

    @staticmethod
    def _compute_stage_ranges(n_groups: int, n_stages: int) -> list[tuple[int, int]]:
        if n_groups <= 0:
            return []
        eff = min(max(1, int(n_stages)), int(n_groups))
        base = n_groups // eff
        rem = n_groups % eff
        ranges: list[tuple[int, int]] = []
        cur = 0
        for s in range(eff):
            nxt = cur + base + (1 if s < rem else 0)
            ranges.append((cur, nxt))
            cur = nxt
        return ranges

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _is_no_weight_decay_param(name: str, param: nn.Parameter) -> bool:
        if param.ndim < 2:
            return True
        no_decay_tokens = (
            "byte_emb",
            "rec_emb",
            "patch_offset_emb",
            "macro_delta",
            "patch_pos_weight",
        )
        return any(tok in name for tok in no_decay_tokens)

    def build_optimizer(
        self,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        *,
        foreach: bool | None = None,
        fused: bool = False,
    ) -> torch.optim.AdamW:
        """Build decoupled AdamW keeping 1D gates/timescales/biases/embeddings at zero weight decay."""
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if self._is_no_weight_decay_param(name, p):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        on_cuda = any(p.is_cuda for p in decay_params) or any(p.is_cuda for p in no_decay_params)
        opt_kwargs: dict[str, Any] = {
            "lr": float(lr),
            "betas": betas,
        }
        if foreach is not None:
            opt_kwargs["foreach"] = bool(foreach)
        if fused and on_cuda:
            opt_kwargs["fused"] = True
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            **opt_kwargs,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> NativeSubjectState:
        dev = device or self.encoder.byte_emb.weight.device
        dt = dtype or self.encoder.byte_emb.weight.dtype
        wb = (
            self.working_attn.init_cache(batch_size, dev, dt)
            if self.working_attn is not None
            else None
        )
        return NativeSubjectState(
            h_states=[
                torch.zeros(batch_size, self.cfg.d_model, device=dev, dtype=dt) for _ in self.groups
            ],
            unit_z=[
                torch.zeros(batch_size, cast(StatefulNeuralGroup, g).n_units, device=dev, dtype=dt)
                for g in self.groups
            ],
            unit_a=[
                torch.zeros(batch_size, cast(StatefulNeuralGroup, g).n_units, device=dev, dtype=dt)
                for g in self.groups
            ],
            fast_memories=[
                torch.zeros(
                    batch_size,
                    self.cfg.fast_key_dim,
                    self.cfg.fast_val_dim,
                    device=dev,
                    dtype=torch.float32,
                )
                for _ in self.groups
            ],
            residual_h=[
                torch.zeros(batch_size, self.cfg.d_model, device=dev, dtype=dt)
                for _ in self.residual_groups
            ],
            residual_z=[
                torch.zeros(batch_size, cast(StatefulNeuralGroup, g).n_units, device=dev, dtype=dt)
                for g in self.residual_groups
            ],
            residual_a=[
                torch.zeros(batch_size, cast(StatefulNeuralGroup, g).n_units, device=dev, dtype=dt)
                for g in self.residual_groups
            ],
            wb_cache=wb,
        )

    def _route_stage_readout(
        self,
        stage_idx: int,
        s_lo: int,
        s_hi: int,
        h_stage: torch.Tensor,
        u_in: torch.Tensor,
    ) -> torch.Tensor:
        """Route stage group states `(G_s, B, P, D)` conditioned on `u_in: (B, P, D)`."""
        g_cnt, bsz, n_p, d_dim = h_stage.shape
        dt = h_stage.dtype
        gr_t = torch.stack(
            [
                cast(nn.Linear, self.group_read_projs[g_i]).weight.to(dtype=dt).t()
                for g_i in range(s_lo, s_hi)
            ],
            dim=0,
        )
        h_proj = torch.bmm(h_stage.reshape(g_cnt, bsz * n_p, d_dim), gr_t).view(
            g_cnt, bsz, n_p, d_dim
        )
        router = cast(nn.Linear, self.stage_routers[stage_idx])
        route_in = torch.cat(
            [scale_floor_norm(h_stage.mean(dim=0)), scale_floor_norm(u_in)], dim=-1
        )
        w_route = torch.softmax(router(route_in), dim=-1)  # (B, P, G_s)
        return torch.einsum("bpg,gbpd->bpd", w_route, h_proj)

    def _apply_stage_ffn(self, stage_idx: int, u_cur: torch.Tensor) -> torch.Tensor:
        u_norm = scale_floor_norm(u_cur)
        fg = cast(nn.Linear, self.stage_ffn_gates[stage_idx])
        fu = cast(nn.Linear, self.stage_ffn_ups[stage_idx])
        fd = cast(nn.Linear, self.stage_ffn_downs[stage_idx])
        return cast(torch.Tensor, u_cur + fd(F.silu(fg(u_norm)) * fu(u_norm)))

    @staticmethod
    @torch.no_grad()
    def _run_stage_groups_nograd(
        H: torch.Tensor,
        Z: torch.Tensor,
        A: torch.Tensor,
        F_mem_f: torch.Tensor,
        E_all_p: torch.Tensor,
        E_fq_p: torch.Tensor | None,
        MQKV_T: torch.Tensor,
        XDYN_ALL_T: torch.Tensor,
        UGU_T: torch.Tensor,
        W_out_T: torch.Tensor,
        W_in_T: torch.Tensor,
        PU_T: torch.Tensor,
        P_T: torch.Tensor,
        C_BIAS: torch.Tensor,
        ELL_BIAS: torch.Tensor,
        ETA: torch.Tensor,
        B_ad: torch.Tensor,
        ALIVE: torch.Tensor,
        keep_mask_p: torch.Tensor | None,
        FQ_h_T: torch.Tensor | None,
        FRO_T: torch.Tensor | None,
        FR_GAIN: torch.Tensor | None,
        FWRITE_ALL_T_f: torch.Tensor | None,
        FA_B_f: torch.Tensor | None,
        FG_B_f: torch.Tensor | None,
        FC_B_f: torch.Tensor | None,
        split_sizes: tuple[int, ...],
        fwrite_splits: tuple[int, ...],
        scale: float,
        p_allowed: float,
        f_rad: float,
        use_fast: bool,
        record_prev_f: bool,
        all_alive: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        n_patches, n_g, bsz, _ = E_all_p.shape
        d_dim = H.shape[-1]
        dt = E_all_p.dtype
        dev = H.device
        gb = n_g * bsz
        dk_dim = F_mem_f.shape[2]
        dv_dim = F_mem_f.shape[3]
        H = H.float()
        Z = Z.float()
        A = A.float()
        C_BIAS_f = C_BIAS.float()
        ELL_BIAS_f = ELL_BIAS.float()
        ETA_f = ETA.float()
        B_ad_f = B_ad.float()
        ALIVE_f = ALIVE.float()
        hollow_b = torch.eye(n_g, dtype=torch.bool, device=dev).unsqueeze(0) if n_g > 1 else None
        h_out_all = torch.empty((n_patches, n_g, bsz, d_dim), device=dev, dtype=torch.float32)
        f_prev_out = (
            torch.empty((bsz, n_patches, dk_dim, dv_dim), device=dev, dtype=torch.float32)
            if (record_prev_f and use_fast)
            else None
        )
        E_all_list = E_all_p.unbind(0)
        E_fq_list = E_fq_p.unbind(0) if (use_fast and E_fq_p is not None) else None
        keep_list = keep_mask_p.unbind(0) if keep_mask_p is not None else None
        do_write = bool(use_fast and p_allowed > 0.0)

        for p_idx in range(n_patches):
            if f_prev_out is not None:
                f_prev_out[:, p_idx] = F_mem_f.mean(dim=0)
            if keep_list is not None:
                keep_b = keep_list[p_idx].view(1, bsz, 1)
                keep_f = keep_b.to(dtype=torch.float32)
                H = H * keep_f
                Z = Z * keep_f
                A = A * keep_f
                if use_fast:
                    F_mem_f = F_mem_f * keep_b.unsqueeze(-1).to(dtype=torch.float32)

            H_dt = H.to(dtype=dt)
            Q, K, V = torch.bmm(H_dt, MQKV_T).split(d_dim, dim=-1)
            Q_b = Q.transpose(0, 1)
            K_b = K.transpose(0, 1)
            V_b = V.transpose(0, 1)
            scores_b = torch.bmm(Q_b, K_b.transpose(1, 2)) * scale
            if hollow_b is not None:
                scores_b = scores_b.masked_fill(hollow_b, -torch.inf)
            attn_b = torch.softmax(scores_b.float(), dim=-1).to(dtype=dt)
            M = torch.bmm(attn_b, V_b).transpose(0, 1)
            n_H_dt = scale_floor_norm(H).to(dtype=dt)
            if use_fast:
                assert (
                    E_fq_list is not None
                    and FQ_h_T is not None
                    and FRO_T is not None
                    and FR_GAIN is not None
                )
                q_f = smooth_unit_ball(torch.bmm(n_H_dt, FQ_h_T) + E_fq_list[p_idx])
                v_f = torch.bmm(
                    q_f.reshape(gb, 1, dk_dim),
                    F_mem_f.to(dtype=dt).reshape(gb, dk_dim, dv_dim),
                ).view(n_g, bsz, dv_dim)
                R_f = fast_read_norm(torch.bmm(v_f, FRO_T)) * FR_GAIN
            else:
                R_f = torch.zeros((n_g, bsz, d_dim), device=dev, dtype=dt)
            X_dyn = torch.cat([n_H_dt, M, R_f], dim=-1)
            proj_sum = torch.bmm(X_dyn, XDYN_ALL_T) + E_all_list[p_idx]
            G_lat, X_r, X_pv, X_ws, X_ep = proj_sum.split(split_sizes, dim=-1)

            C_t = 0.999 * torch.sigmoid(C_BIAS_f + torch.bmm(G_lat, UGU_T).float())
            Z_alive = Z if all_alive else (Z * ALIVE_f)
            Z_lat = torch.bmm(Z_alive.to(dtype=dt), W_out_T)
            V_rec = torch.bmm(Z_lat, W_in_T)
            V_in = X_r.float() + V_rec.float() - B_ad_f * A
            Z = C_t * Z + (1.0 - C_t) * torch.tanh(V_in)
            A = (1.0 - ETA_f) * A + ETA_f * Z
            if not all_alive:
                Z = Z * ALIVE_f
                A = A * ALIVE_f

            PSI_out = torch.bmm(X_pv, PU_T)
            UNIT_out = torch.bmm(Z.to(dtype=dt), P_T)
            PRE = X_ws.float() + PSI_out.float() + UNIT_out.float()
            ELL = torch.sigmoid(ELL_BIAS_f + X_ep.float())
            H = (1.0 - ELL) * H + ELL * torch.tanh(PRE)
            h_out_all[p_idx] = H

            if do_write:
                assert (
                    FWRITE_ALL_T_f is not None
                    and FA_B_f is not None
                    and FG_B_f is not None
                    and FC_B_f is not None
                )
                H_n_f = scale_floor_norm(H.float())
                K_r, V_r, A_r, G_r, C_r = torch.bmm(H_n_f, FWRITE_ALL_T_f).split(
                    fwrite_splits, dim=-1
                )
                K_f = smooth_unit_ball(K_r)
                V_f = smooth_unit_ball(torch.tanh(V_r))
                ALPHA_f = torch.sigmoid(A_r + FA_B_f)
                BETA_f = 4.0 * torch.sigmoid(G_r + FG_B_f)
                CHI_f = float(p_allowed) * torch.sigmoid(C_r + FC_B_f)
                F_bar = (1.0 - CHI_f * (1.0 - ALPHA_f)).unsqueeze(-1) * F_mem_f
                V_pred = torch.bmm(
                    K_f.reshape(gb, 1, dk_dim), F_bar.reshape(gb, dk_dim, dv_dim)
                ).view(n_g, bsz, dv_dim)
                ERR = V_f - V_pred
                CB = CHI_f * BETA_f
                K_sq = (K_f * K_f).sum(dim=-1, keepdim=True)
                OMEGA = CB / (1.0 + CB * K_sq)
                delta_F = torch.bmm(
                    K_f.reshape(gb, dk_dim, 1),
                    (OMEGA * ERR).reshape(gb, 1, dv_dim),
                ).view(n_g, bsz, dk_dim, dv_dim)
                F_cand = F_bar + delta_F
                F_norm = F_cand.norm(dim=(2, 3), keepdim=True).clamp(min=1e-12)
                F_mem_f = F_cand * (f_rad / F_norm).clamp(max=1.0)

        return h_out_all.permute(1, 2, 0, 3).contiguous().to(dtype=dt), H, Z, A, F_mem_f, f_prev_out

    def _run_stage_groups(
        self,
        groups_slice: list[StatefulNeuralGroup],
        u_stage: torch.Tensor,
        h_cur: list[torch.Tensor],
        z_cur: list[torch.Tensor],
        a_cur: list[torch.Tensor],
        f_cur: list[torch.Tensor],
        *,
        patch_has_eos: torch.Tensor | None,
        p_allowed: float,
        use_batched_fast_path: bool,
        capture_credit: bool,
        record_prev_f: bool,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor | None,
        tuple[torch.Tensor, list[torch.Tensor]] | None,
    ]:
        """Run one horizontal stage of `G_s` heterogeneous groups across `u_stage: (B, P, D)`."""
        bsz, n_patches, d_dim = u_stage.shape
        dev = u_stage.device
        dt = (
            torch.get_autocast_dtype(dev.type)
            if torch.is_autocast_enabled(dev.type)
            else u_stage.dtype
        )
        n_g = len(groups_slice)
        scale = 1.0 / math.sqrt(d_dim)

        can_batch = (
            use_batched_fast_path
            and n_g > 0
            and min(g.n_units for g in groups_slice) > 0
            and min(g.rec_rank for g in groups_slice) > 0
            and min(g.unit_gate_rank for g in groups_slice) > 0
            and min(g.psi_rank for g in groups_slice) > 0
            and len({g.use_fast_memory for g in groups_slice}) == 1
        )

        f_prev_snaps: list[torch.Tensor] = []

        if can_batch:
            max_u = max(g.n_units for g in groups_slice)
            uniform_u = all(g.n_units == max_u for g in groups_slice)
            max_rr = max(g.rec_rank for g in groups_slice)
            max_gr = max(g.unit_gate_rank for g in groups_slice)
            max_pr = max(g.psi_rank for g in groups_slice)
            caches = [g.prepare_tick_tensors(dt) for g in groups_slice]

            H = torch.stack(h_cur, dim=0)  # (G_s, B, D)
            Z = torch.stack([_pad_last(z, max_u) for z in z_cur], dim=0)
            A = torch.stack([_pad_last(a, max_u) for a in a_cur], dim=0)

            ALIVE = torch.stack([_pad_last(c["alive"], max_u) for c in caches], dim=0).unsqueeze(1)
            all_alive = (
                dev.type != "cuda"
                and not torch.compiler.is_compiling()
                and uniform_u
                and all(bool(c["alive"].all()) for c in caches)
            )
            C_BIAS = torch.stack([_pad_last(c["c_bias"], max_u) for c in caches], dim=0).unsqueeze(
                1
            )
            ETA = torch.stack([_pad_last(c["eta"], max_u) for c in caches], dim=0).unsqueeze(1)
            B_ad = torch.stack([_pad_last(c["b"], max_u) for c in caches], dim=0).unsqueeze(1)
            ELL_BIAS = torch.stack([c["ell_bias"] for c in caches], dim=0).view(n_g, 1, 1)

            W_out_T = torch.stack(
                [_pad_rect(c["w_out_dt"].t(), max_u, max_rr) for c in caches], dim=0
            )
            W_in_T = torch.stack(
                [_pad_rect(c["w_in_dt"].t(), max_rr, max_u) for c in caches], dim=0
            )
            UGI_dyn_T = torch.stack([_pad_last(c["ugi_dyn"].t(), max_gr) for c in caches], dim=0)
            UGI_e_T = torch.stack([_pad_last(c["ugi_e"].t(), max_gr) for c in caches], dim=0)
            UGU_T = torch.stack([_pad_rect(c["ugu_dt"].t(), max_gr, max_u) for c in caches], dim=0)
            R_dyn_T = torch.stack([_pad_last(c["r_dyn"].t(), max_u) for c in caches], dim=0)
            R_e_T = torch.stack([_pad_last(c["r_e"].t(), max_u) for c in caches], dim=0)
            P_T = torch.stack([_pad_first(c["p_dt"].t(), max_u) for c in caches], dim=0)
            WS_dyn_T = torch.stack([c["ws_dyn"].t() for c in caches], dim=0)
            WS_e_T = torch.stack([c["ws_e"].t() for c in caches], dim=0)
            EP_dyn_T = torch.stack([c["ep_dyn"].t() for c in caches], dim=0)
            EP_e_T = torch.stack([c["ep_e"].t() for c in caches], dim=0)
            PV_dyn = torch.stack([_pad_last(c["pv_dyn"], max_pr) for c in caches], dim=0)
            PV_e = torch.stack([_pad_last(c["pv_e"], max_pr) for c in caches], dim=0)
            PU_T = torch.stack([_pad_first(c["pu_dt"].t(), max_pr) for c in caches], dim=0)

            # Fuse identical-input projections into single wide AVX-512 bmm kernels
            XDYN_ALL_T = torch.cat([UGI_dyn_T, R_dyn_T, PV_dyn, WS_dyn_T, EP_dyn_T], dim=-1)
            UE_ALL_T = torch.cat([UGI_e_T, R_e_T, PV_e, WS_e_T, EP_e_T], dim=-1)
            split_sizes = (max_gr, max_u, max_pr, d_dim, d_dim)

            MQ_T = torch.stack([g.msg_q.weight.to(dtype=dt).t() for g in groups_slice], dim=0)
            MK_T = torch.stack([g.msg_k.weight.to(dtype=dt).t() for g in groups_slice], dim=0)
            MV_T = torch.stack([g.msg_v.weight.to(dtype=dt).t() for g in groups_slice], dim=0)
            MQKV_T = torch.cat([MQ_T, MK_T, MV_T], dim=-1)  # (G_s, D, 3D)

            use_fast = groups_slice[0].use_fast_memory
            dk_dim = groups_slice[0].fast_key_dim if n_g > 0 else 0
            dv_dim = groups_slice[0].fast_val_dim if n_g > 0 else 0
            F_mem_f = torch.stack([f.float() for f in f_cur], dim=0)  # (G_s, B, dk, dv)
            FQ_h_T: torch.Tensor | None = None
            FQ_u_T: torch.Tensor | None = None
            FRO_T: torch.Tensor | None = None
            FR_GAIN: torch.Tensor | None = None
            FWRITE_ALL_T_f: torch.Tensor | None = None
            FA_B_f: torch.Tensor | None = None
            FG_B_f: torch.Tensor | None = None
            FC_B_f: torch.Tensor | None = None
            fwrite_splits: tuple[int, ...] = ()
            f_rad = float(groups_slice[0].fast_radius) if n_g > 0 else 1.0
            if use_fast:
                FQ_h_T = torch.stack(
                    [g.fast_q.weight[:, :d_dim].to(dtype=dt).t() for g in groups_slice], dim=0
                )
                FQ_u_T = torch.stack(
                    [g.fast_q.weight[:, d_dim:].to(dtype=dt).t() for g in groups_slice], dim=0
                )
                FRO_T = torch.stack(
                    [g.fast_read_out.weight.to(dtype=dt).t() for g in groups_slice], dim=0
                )
                FR_GAIN = torch.stack(
                    [g.fast_read_gain.to(dtype=dt) for g in groups_slice], dim=0
                ).view(n_g, 1, 1)
                if p_allowed > 0.0:
                    FK_T_f = torch.stack([g.fast_k.weight.float().t() for g in groups_slice], dim=0)
                    FV_T_f = torch.stack([g.fast_v.weight.float().t() for g in groups_slice], dim=0)
                    FA_W_T_f = torch.stack(
                        [g.fast_alpha.weight.float().t() for g in groups_slice], dim=0
                    )
                    FA_B_f = torch.stack(
                        [g.fast_alpha.bias.float() for g in groups_slice], dim=0
                    ).unsqueeze(1)
                    FG_W_T_f = torch.stack(
                        [g.fast_gain.weight.float().t() for g in groups_slice], dim=0
                    )
                    FG_B_f = torch.stack(
                        [g.fast_gain.bias.float() for g in groups_slice], dim=0
                    ).unsqueeze(1)
                    FC_W_T_f = torch.stack(
                        [g.fast_chi.weight.float().t() for g in groups_slice], dim=0
                    )
                    FC_B_f = torch.stack(
                        [g.fast_chi.bias.float() for g in groups_slice], dim=0
                    ).unsqueeze(1)
                    FWRITE_ALL_T_f = torch.cat(
                        [FK_T_f, FV_T_f, FA_W_T_f, FG_W_T_f, FC_W_T_f], dim=-1
                    )
                    fwrite_splits = (dk_dim, dv_dim, dk_dim, 1, 1)

            u_flat = u_stage.to(dtype=dt).reshape(1, bsz * n_patches, d_dim).expand(n_g, -1, -1)
            E_all_p = (
                torch.bmm(u_flat, UE_ALL_T)
                .view(n_g, bsz, n_patches, -1)
                .permute(2, 0, 1, 3)
                .contiguous()
            )
            E_fq_p: torch.Tensor | None = None
            if use_fast:
                assert FQ_u_T is not None
                u_norm_flat = (
                    scale_floor_norm(u_stage)
                    .to(dtype=dt)
                    .reshape(1, bsz * n_patches, d_dim)
                    .expand(n_g, -1, -1)
                )
                E_fq_p = (
                    torch.bmm(u_norm_flat, FQ_u_T)
                    .view(n_g, bsz, n_patches, -1)
                    .permute(2, 0, 1, 3)
                    .contiguous()
                )

            hollow_b = (
                torch.eye(n_g, dtype=torch.bool, device=dev).unsqueeze(0) if n_g > 1 else None
            )
            if patch_has_eos is None:
                keep_mask_p = None
            elif dev.type == "cuda" or torch.compiler.is_compiling() or bool(patch_has_eos.any()):
                keep_mask_p = (~patch_has_eos).transpose(0, 1).contiguous()
            else:
                keep_mask_p = None
            gb = n_g * bsz

            if not capture_credit:
                if torch.is_grad_enabled():
                    (
                        H_stack,
                        H,
                        Z,
                        A,
                        F_mem_f,
                        f_prev_out,
                    ) = _StageGroupsTickFn.apply(
                        H,
                        Z,
                        A,
                        F_mem_f,
                        E_all_p,
                        E_fq_p,
                        MQKV_T,
                        XDYN_ALL_T,
                        UGU_T,
                        W_out_T,
                        W_in_T,
                        PU_T,
                        P_T,
                        C_BIAS,
                        ELL_BIAS,
                        ETA,
                        B_ad,
                        ALIVE,
                        keep_mask_p,
                        FQ_h_T,
                        FRO_T,
                        FR_GAIN,
                        FWRITE_ALL_T_f,
                        FA_B_f,
                        FG_B_f,
                        FC_B_f,
                        split_sizes,
                        fwrite_splits,
                        scale,
                        float(p_allowed),
                        f_rad,
                        use_fast,
                        record_prev_f,
                        all_alive,
                    )
                    f_prev_tensor = f_prev_out if (record_prev_f and use_fast) else None
                else:
                    H_stack, H, Z, A, F_mem_f, f_prev_tensor = self._run_stage_groups_nograd(
                        H,
                        Z,
                        A,
                        F_mem_f,
                        E_all_p,
                        E_fq_p,
                        MQKV_T,
                        XDYN_ALL_T,
                        UGU_T,
                        W_out_T,
                        W_in_T,
                        PU_T,
                        P_T,
                        C_BIAS,
                        ELL_BIAS,
                        ETA,
                        B_ad,
                        ALIVE,
                        keep_mask_p,
                        FQ_h_T,
                        FRO_T,
                        FR_GAIN,
                        FWRITE_ALL_T_f,
                        FA_B_f,
                        FG_B_f,
                        FC_B_f,
                        split_sizes,
                        fwrite_splits,
                        scale,
                        float(p_allowed),
                        f_rad,
                        use_fast,
                        record_prev_f,
                        all_alive,
                    )
                next_h = list(H.unbind(0))
                if uniform_u:
                    next_z = list(Z.unbind(0))
                    next_a = list(A.unbind(0))
                else:
                    next_z = [
                        z_g[:, : g.n_units]
                        for z_g, g in zip(Z.unbind(0), groups_slice, strict=True)
                    ]
                    next_a = [
                        a_g[:, : g.n_units]
                        for a_g, g in zip(A.unbind(0), groups_slice, strict=True)
                    ]
                next_f = [f_g.to(dtype=f_cur[i].dtype) for i, f_g in enumerate(F_mem_f.unbind(0))]
                return H_stack, next_h, next_z, next_a, next_f, f_prev_tensor, None

            E_all_list = E_all_p.unbind(0)
            E_fq_list = E_fq_p.unbind(0) if (use_fast and E_fq_p is not None) else None
            h_hist: list[torch.Tensor] = []
            x_credit_list: list[torch.Tensor] = []
            pre_credit_list: list[torch.Tensor] = []

            for p_idx in range(n_patches):
                if record_prev_f and use_fast:
                    f_prev_snaps.append(F_mem_f.mean(dim=0))
                if keep_mask_p is not None:
                    keep_b = keep_mask_p[p_idx].view(1, bsz, 1)
                    keep_dt = keep_b.to(dtype=dt)
                    H = H * keep_dt
                    Z = Z * keep_dt
                    A = A * keep_dt
                    if use_fast:
                        F_mem_f = F_mem_f * keep_b.unsqueeze(-1).to(dtype=torch.float32)

                Q, K, V = torch.bmm(H, MQKV_T).split(d_dim, dim=-1)
                Q_b = Q.transpose(0, 1)  # (B, G, D)
                K_b = K.transpose(0, 1)
                V_b = V.transpose(0, 1)
                scores_b = torch.bmm(Q_b, K_b.transpose(1, 2)) * scale  # (B, G, G)
                if hollow_b is not None:
                    scores_b = scores_b.masked_fill(hollow_b, -torch.inf)
                attn_b = torch.softmax(scores_b, dim=-1)
                M = torch.bmm(attn_b, V_b).transpose(0, 1)  # (G, B, D)
                n_H = scale_floor_norm(H)
                if use_fast:
                    assert (
                        E_fq_list is not None
                        and FQ_h_T is not None
                        and FRO_T is not None
                        and FR_GAIN is not None
                    )
                    q_f = smooth_unit_ball(torch.bmm(n_H, FQ_h_T) + E_fq_list[p_idx])
                    v_f = torch.bmm(
                        q_f.reshape(gb, 1, dk_dim),
                        F_mem_f.to(dtype=dt).reshape(gb, dk_dim, dv_dim),
                    ).view(n_g, bsz, dv_dim)
                    R_f = fast_read_norm(torch.bmm(v_f, FRO_T)) * FR_GAIN
                else:
                    R_f = torch.zeros_like(H)
                X_dyn = torch.cat([n_H, M, R_f], dim=-1)

                proj_sum = torch.bmm(X_dyn, XDYN_ALL_T) + E_all_list[p_idx]
                G_lat, X_r, X_pv, X_ws, X_ep = proj_sum.split(split_sizes, dim=-1)

                C_t = 0.999 * torch.sigmoid(C_BIAS + torch.bmm(G_lat, UGU_T))
                Z_alive = Z * ALIVE
                Z_lat = torch.bmm(Z_alive, W_out_T)
                V_rec = torch.bmm(Z_lat, W_in_T)
                V_in = X_r + V_rec - B_ad * A
                Z = (C_t * Z + (1.0 - C_t) * torch.tanh(V_in)) * ALIVE
                A = ((1.0 - ETA) * A + ETA * Z) * ALIVE

                PSI_out = torch.bmm(X_pv, PU_T)
                UNIT_out = torch.bmm(Z, P_T)
                PRE = X_ws + PSI_out + UNIT_out
                if capture_credit:
                    u_t_exp = u_stage[:, p_idx, :].unsqueeze(0).expand(n_g, -1, -1)
                    x_full = torch.cat([X_dyn[:, :, :d_dim], u_t_exp, X_dyn[:, :, d_dim:]], dim=-1)
                    x_credit_list.append(x_full.detach())
                    if not PRE.requires_grad:
                        PRE = PRE.requires_grad_(True)
                    pre_credit_list.append(PRE)
                ELL = torch.sigmoid(ELL_BIAS + X_ep)
                H = (1.0 - ELL) * H + ELL * torch.tanh(PRE)
                h_hist.append(H)

                if use_fast and p_allowed > 0.0:
                    assert (
                        FWRITE_ALL_T_f is not None
                        and FA_B_f is not None
                        and FG_B_f is not None
                        and FC_B_f is not None
                    )
                    with torch.amp.autocast(H.device.type, enabled=False):
                        H_n_f = scale_floor_norm(H.float())
                        K_r, V_r, A_r, G_r, C_r = torch.bmm(H_n_f, FWRITE_ALL_T_f).split(
                            fwrite_splits, dim=-1
                        )
                        K_f = smooth_unit_ball(K_r)
                        V_f = smooth_unit_ball(torch.tanh(V_r))
                        ALPHA_f = torch.sigmoid(A_r + FA_B_f)
                        BETA_f = 4.0 * torch.sigmoid(G_r + FG_B_f)
                        CHI_f = float(p_allowed) * torch.sigmoid(C_r + FC_B_f)
                        F_bar = (1.0 - CHI_f * (1.0 - ALPHA_f)).unsqueeze(-1) * F_mem_f
                        F_bar_b = F_bar.reshape(gb, dk_dim, dv_dim)
                        K_f_row = K_f.reshape(gb, 1, dk_dim)
                        V_pred = torch.bmm(K_f_row, F_bar_b).view(n_g, bsz, dv_dim)
                        ERR = V_f - V_pred
                        CB = CHI_f * BETA_f
                        K_sq = (K_f * K_f).sum(dim=-1, keepdim=True)
                        OMEGA = CB / (1.0 + CB * K_sq)
                        delta_F = torch.bmm(
                            K_f.reshape(gb, dk_dim, 1),
                            (OMEGA * ERR).reshape(gb, 1, dv_dim),
                        ).view(n_g, bsz, dk_dim, dv_dim)
                        F_cand = F_bar + delta_F
                        F_norm = F_cand.norm(dim=(2, 3), keepdim=True).clamp(min=1e-12)
                        F_mem_f = F_cand * (f_rad / F_norm).clamp(max=1.0)

            H_stack = torch.stack(h_hist, dim=2)  # (G_s, B, P, D)
            next_h = list(H.unbind(0))
            if uniform_u:
                next_z = list(Z.unbind(0))
                next_a = list(A.unbind(0))
            else:
                next_z = [
                    z_g[:, : g.n_units] for z_g, g in zip(Z.unbind(0), groups_slice, strict=True)
                ]
                next_a = [
                    a_g[:, : g.n_units] for a_g, g in zip(A.unbind(0), groups_slice, strict=True)
                ]
            next_f = [f_g.to(dtype=f_cur[i].dtype) for i, f_g in enumerate(F_mem_f.unbind(0))]
            credit_pair = (
                (torch.stack(x_credit_list, dim=2), pre_credit_list) if capture_credit else None
            )
        else:
            use_fast = groups_slice[0].use_fast_memory if n_g > 0 else False
            h_traces: list[list[torch.Tensor]] = [[] for _ in groups_slice]
            for p_idx in range(n_patches):
                if record_prev_f and use_fast:
                    f_prev_snaps.append(torch.stack([f.float() for f in f_cur], dim=0).mean(dim=0))
                if patch_has_eos is not None:
                    keep_1d = (~patch_has_eos[:, p_idx]).view(bsz, 1)
                    h_cur = [h * keep_1d.to(dtype=dt) for h in h_cur]
                    z_cur = [z * keep_1d.to(dtype=dt) for z in z_cur]
                    a_cur = [a * keep_1d.to(dtype=dt) for a in a_cur]
                    if use_fast:
                        keep_2d = keep_1d.unsqueeze(-1).to(dtype=f_cur[0].dtype)
                        f_cur = [f * keep_2d for f in f_cur]

                u_t = u_stage[:, p_idx, :]
                qs = [g.msg_q(h_cur[i]) for i, g in enumerate(groups_slice)]
                ks = torch.stack([g.msg_k(h_cur[i]) for i, g in enumerate(groups_slice)], dim=1)
                vs = torch.stack([g.msg_v(h_cur[i]) for i, g in enumerate(groups_slice)], dim=1)

                nh_step: list[torch.Tensor] = []
                nz_step: list[torch.Tensor] = []
                na_step: list[torch.Tensor] = []
                nf_step: list[torch.Tensor] = []
                for i, grp in enumerate(groups_slice):
                    scores = torch.einsum("bd,bgd->bg", qs[i], ks) * scale
                    if n_g > 1:
                        scores = scores.clone()
                        scores[:, i] = -torch.inf
                    attn = torch.softmax(scores, dim=-1)
                    m_g = torch.einsum("bg,bgd->bd", attn, vs)
                    r_f = grp.read_fast(h_cur[i], u_t, f_cur[i])
                    x_g = torch.cat([scale_floor_norm(h_cur[i]), u_t, m_g, r_f], dim=-1)
                    h_n, z_n, a_n = grp.step_tick(x_g, h_cur[i], z_cur[i], a_cur[i])
                    f_n = grp.step_fast_delta(f_cur[i], h_n, p_allowed=p_allowed)
                    nh_step.append(h_n)
                    nz_step.append(z_n)
                    na_step.append(a_n)
                    nf_step.append(f_n)
                    h_traces[i].append(h_n)
                h_cur, z_cur, a_cur, f_cur = nh_step, nz_step, na_step, nf_step

            H_stack = torch.stack([torch.stack(tr, dim=1) for tr in h_traces], dim=0)
            next_h, next_z, next_a, next_f = h_cur, z_cur, a_cur, f_cur
            credit_pair = None

        f_prev_tensor = torch.stack(f_prev_snaps, dim=1) if f_prev_snaps else None
        return H_stack, next_h, next_z, next_a, next_f, f_prev_tensor, credit_pair

    def _decode_bytes(
        self,
        a_byte: torch.Tensor,
        z_per_byte: torch.Tensor,
        r_byte_fast: torch.Tensor | None,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse causal byte features `(B, T, D)` with patch context + zero-lag fast memory."""
        off_emb = self.patch_offset_emb[offsets].to(dtype=a_byte.dtype).unsqueeze(0)
        ctx = z_per_byte + off_emb
        if r_byte_fast is not None:
            ctx = ctx + r_byte_fast
        n_a = scale_floor_norm(a_byte)
        n_ctx = scale_floor_norm(ctx)
        dec_in = torch.cat([n_a, n_ctx], dim=-1)
        h_dec = (
            a_byte
            + self.dec_ctx_proj(n_ctx)
            + self.dec_down(F.silu(self.dec_gate(dec_in)) * self.dec_up(dec_in))
        )
        h_out = scale_floor_norm(h_dec)
        logits = cast(torch.Tensor, self.byte_out(h_out))
        return logits, h_out

    def _read_byte_fast_memory(
        self,
        a_byte: torch.Tensor,
        f_prev_patch: torch.Tensor | None,
        same_doc_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Zero-lag per-byte cross-readout from prior patch fast memory `F_{p-1}`."""
        if (
            f_prev_patch is None
            or self.byte_fast_q is None
            or self.byte_fast_out is None
            or self.byte_fast_gain is None
        ):
            return None
        bsz, seq_len, _ = a_byte.shape
        dt = a_byte.dtype
        p_sz = self.cfg.patch_size
        n_p = f_prev_patch.shape[1]
        q_b = smooth_unit_ball(self.byte_fast_q(scale_floor_norm(a_byte)))  # (B, T, dk)
        rem = seq_len % p_sz
        pad_len = (p_sz - rem) if rem != 0 else 0
        q_pad = F.pad(q_b, (0, 0, 0, pad_len)) if pad_len > 0 else q_b
        q_view = q_pad.view(bsz, n_p, p_sz, -1)
        v_view = torch.einsum("bpkv,bprk->bprv", f_prev_patch.to(dtype=dt), q_view)
        v_flat = v_view.reshape(bsz, n_p * p_sz, -1)[:, :seq_len, :]
        r_b = fast_read_norm(self.byte_fast_out(v_flat)) * self.byte_fast_gain.to(dtype=dt)
        if same_doc_mask is not None:
            r_b = r_b * same_doc_mask.to(dtype=dt)
        return r_b

    def _advance_patches(
        self,
        e_patch: torch.Tensor,
        state: NativeSubjectState,
        *,
        patch_has_eos: torch.Tensor | None = None,
        p_allowed: float = 1.0,
        use_batched_fast_path: bool = True,
        _credit_out: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, NativeSubjectState, torch.Tensor | None]:
        """Advance 2-stage persistent group hierarchy + Working-Buffer Patch Attention."""
        bsz, n_patches, d_dim = e_patch.shape
        dt = e_patch.dtype
        dev = e_patch.device

        h_all: list[torch.Tensor] = [h.float() for h in state.h_states]
        z_all: list[torch.Tensor] = [z.float() for z in state.unit_z]
        a_all: list[torch.Tensor] = [a.float() for a in state.unit_a]
        f_all: list[torch.Tensor] = list(state.fast_memories)
        rh_cur = [h.to(dtype=dt) for h in state.residual_h]
        rz_cur = [z.to(dtype=dt) for z in state.residual_z]
        ra_cur = [a.to(dtype=dt) for a in state.residual_a]
        wb_cur = state.wb_cache

        groups_typed = [cast(StatefulNeuralGroup, g) for g in self.groups]
        u_cur = e_patch
        n_stages = len(self._stage_ranges)
        f_prev_last: torch.Tensor | None = None
        credit_xs: list[torch.Tensor] = []
        credit_pres_stages: list[list[torch.Tensor]] = []

        for s_idx, (s_lo, s_hi) in enumerate(self._stage_ranges):
            is_last_stage = s_idx == n_stages - 1
            h_stack, nh, nz, na, nf, f_prev_s, cred_s = self._run_stage_groups(
                groups_typed[s_lo:s_hi],
                u_cur,
                h_all[s_lo:s_hi],
                z_all[s_lo:s_hi],
                a_all[s_lo:s_hi],
                f_all[s_lo:s_hi],
                patch_has_eos=patch_has_eos,
                p_allowed=p_allowed,
                use_batched_fast_path=use_batched_fast_path,
                capture_credit=(_credit_out is not None),
                record_prev_f=is_last_stage,
            )
            h_all[s_lo:s_hi] = nh
            z_all[s_lo:s_hi] = nz
            a_all[s_lo:s_hi] = na
            f_all[s_lo:s_hi] = nf
            if is_last_stage:
                f_prev_last = f_prev_s
            if cred_s is not None:
                credit_xs.append(cred_s[0])
                credit_pres_stages.append(cred_s[1])

            routed = self._route_stage_readout(s_idx, s_lo, s_hi, h_stack, u_cur)
            u_cur = u_cur + routed

            # Residual groups attach cleanly onto the final cognitive stage
            if is_last_stage and self.residual_groups:
                res_accum = torch.zeros((bsz, n_patches, d_dim), device=dev, dtype=dt)
                for r_i, r_grp_m in enumerate(self.residual_groups):
                    r_grp = cast(StatefulNeuralGroup, r_grp_m)
                    if use_batched_fast_path:
                        rcache = r_grp.prepare_tick_tensors(dt)
                        r_e_r = F.linear(e_patch, rcache["r_e"])
                        r_e_ugi = F.linear(e_patch, rcache["ugi_e"])
                        r_e_ws = F.linear(e_patch, rcache["ws_e"])
                        r_e_ep = F.linear(e_patch, rcache["ep_e"])
                        r_e_pv = e_patch @ rcache["pv_e"]
                        zero_2d = torch.zeros((bsz, 2 * d_dim), device=dev, dtype=dt)
                        rh_list: list[torch.Tensor] = []
                        for p_idx in range(n_patches):
                            if patch_has_eos is not None:
                                r_keep = (~patch_has_eos[:, p_idx]).view(bsz, 1).to(dtype=dt)
                                rh_cur[r_i] = rh_cur[r_i] * r_keep
                                rz_cur[r_i] = rz_cur[r_i] * r_keep
                                ra_cur[r_i] = ra_cur[r_i] * r_keep
                            rx_dyn = torch.cat([scale_floor_norm(rh_cur[r_i]), zero_2d], dim=-1)
                            rh_n, rz_n, ra_n = r_grp.step_tick_cached(
                                rx_dyn,
                                r_e_r[:, p_idx, :],
                                r_e_ugi[:, p_idx, :],
                                r_e_ws[:, p_idx, :],
                                r_e_ep[:, p_idx, :],
                                r_e_pv[:, p_idx, :],
                                rh_cur[r_i],
                                rz_cur[r_i],
                                ra_cur[r_i],
                                rcache,
                            )
                            rh_cur[r_i], rz_cur[r_i], ra_cur[r_i] = rh_n, rz_n, ra_n
                            rh_list.append(rh_n)
                        res_accum = res_accum + torch.stack(rh_list, dim=1)
                    else:
                        zero_msg = torch.zeros((bsz, d_dim), device=dev, dtype=dt)
                        rh_list = []
                        for p_idx in range(n_patches):
                            if patch_has_eos is not None:
                                r_keep = (~patch_has_eos[:, p_idx]).view(bsz, 1).to(dtype=dt)
                                rh_cur[r_i] = rh_cur[r_i] * r_keep
                                rz_cur[r_i] = rz_cur[r_i] * r_keep
                                ra_cur[r_i] = ra_cur[r_i] * r_keep
                            rx_g = torch.cat(
                                [
                                    scale_floor_norm(rh_cur[r_i]),
                                    e_patch[:, p_idx, :],
                                    zero_msg,
                                    zero_msg,
                                ],
                                dim=-1,
                            )
                            rh_n, rz_n, ra_n = r_grp.step_tick(
                                rx_g, rh_cur[r_i], rz_cur[r_i], ra_cur[r_i]
                            )
                            rh_cur[r_i], rz_cur[r_i], ra_cur[r_i] = rh_n, rz_n, ra_n
                            rh_list.append(rh_n)
                        res_accum = res_accum + torch.stack(rh_list, dim=1)
                u_cur = u_cur + res_accum

            # Working-Buffer RoPE Patch Attention bridges Stage 0 -> Stage 1 (or caps single stage)
            if self.working_attn is not None and (s_idx == 0):
                attn_out, wb_cur = self.working_attn(
                    scale_floor_norm(u_cur), wb_cur, patch_has_eos=patch_has_eos
                )
                u_cur = u_cur + attn_out

            u_cur = self._apply_stage_ffn(s_idx, u_cur)

        if _credit_out is not None and credit_xs and credit_pres_stages:
            _credit_out["inputs_all"] = torch.cat(credit_xs, dim=0)
            _credit_out["pre_stages"] = credit_pres_stages

        next_state = NativeSubjectState(
            h_states=h_all,
            unit_z=z_all,
            unit_a=a_all,
            fast_memories=f_all,
            residual_h=rh_cur,
            residual_z=rz_cur,
            residual_a=ra_cur,
            wb_cache=wb_cur,
        )
        return u_cur, next_state, f_prev_last

    @staticmethod
    def _compute_eos_masks(
        byte_ids: torch.Tensor, patch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(patch_has_eos: (B, P), same_doc_as_prev_patch: (B, T, 1))` strictly causally."""
        bsz, seq_len = byte_ids.shape
        dev = byte_ids.device
        is_eos = byte_ids == EOS_BYTE
        byte_doc = is_eos.to(dtype=torch.long).cumsum(dim=1)  # (B, T)

        rem = seq_len % patch_size
        pad_len = (patch_size - rem) if rem != 0 else 0
        is_eos_pad = F.pad(is_eos, (0, pad_len), value=False) if pad_len > 0 else is_eos
        doc_pad = (
            torch.cat([byte_doc, byte_doc[:, -1:].expand(bsz, pad_len)], dim=1)
            if pad_len > 0
            else byte_doc
        )
        n_p = is_eos_pad.shape[1] // patch_size
        patch_has_eos = is_eos_pad.view(bsz, n_p, patch_size).any(dim=-1)  # (B, P)
        patch_end_doc = doc_pad.view(bsz, n_p, patch_size)[:, :, -1]  # (B, P)

        # For patch p=0, prev_patch_doc = 0 (matches initial state before any EOS in patch 0!);
        # if EOS occurs at byte s in patch p, byte_doc[t >= s] > prev_patch_doc[p] -> masked to 0!
        zero_doc = torch.zeros((bsz, 1), device=dev, dtype=torch.long)
        prev_patch_doc = torch.cat([zero_doc, patch_end_doc[:, :-1]], dim=1)  # (B, P)
        prev_doc_per_byte = prev_patch_doc.repeat_interleave(patch_size, dim=1)[:, :seq_len]
        same_doc_mask = (byte_doc == prev_doc_per_byte).unsqueeze(-1)  # (B, T, 1)
        return patch_has_eos, same_doc_mask

    def forward(
        self,
        byte_ids: torch.Tensor,
        state: NativeSubjectState | None = None,
        labels: torch.Tensor | None = None,
        p_allowed: float = 1.0,
        use_batched_fast_path: bool = True,
        _credit_out: dict[str, Any] | None = None,
        _aux_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, NativeSubjectState]:
        bsz, seq_len = byte_ids.shape
        a_byte, e_patch = self.encoder(byte_ids)
        dt = a_byte.dtype
        if state is None:
            state = self.init_state(bsz, device=byte_ids.device, dtype=dt)

        patch_has_eos, same_doc_mask = self._compute_eos_masks(byte_ids, self.cfg.patch_size)
        z_stack, next_state, f_prev_last = self._advance_patches(
            e_patch,
            state,
            patch_has_eos=patch_has_eos,
            p_allowed=p_allowed,
            use_batched_fast_path=use_batched_fast_path,
            _credit_out=_credit_out,
        )

        # Strictly causal byte readout: byte t in patch p uses z_{p-1} (0 for p=0 or post-EOS) + zero-lag F_{p-1}
        z_shifted = F.pad(z_stack[:, :-1, :], (0, 0, 1, 0))  # (B, P, D), strictly causal!
        z_per_byte = z_shifted.repeat_interleave(self.cfg.patch_size, dim=1)[:, :seq_len, :]
        z_per_byte = z_per_byte * same_doc_mask.to(dtype=dt)
        r_byte_fast = self._read_byte_fast_memory(a_byte, f_prev_last, same_doc_mask)
        offsets = torch.arange(seq_len, device=byte_ids.device) % self.cfg.patch_size
        logits, h_out = self._decode_bytes(a_byte, z_per_byte, r_byte_fast, offsets)
        if _aux_out is not None:
            _aux_out["h_dec"] = h_out
            _aux_out["h_mean_per_byte"] = h_out

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, OUT_VOCAB), labels.reshape(-1), ignore_index=PAD_BYTE
            )

        return logits, loss, next_state

    def inject_bus_pulses(
        self,
        pulses: torch.Tensor,
        state: NativeSubjectState | None = None,
        *,
        p_allowed: float = 1.0,
        use_batched_fast_path: bool = True,
    ) -> tuple[torch.Tensor, NativeSubjectState]:
        """Inject non-text `(B, P, d_model)` pulse embeddings directly into cognitive bus `u_cur`."""
        if pulses.ndim != 3 or int(pulses.shape[-1]) != self.cfg.d_model:
            raise ValueError(
                f"Expected pulses shape (B, P, {self.cfg.d_model}), got {tuple(pulses.shape)}"
            )
        bsz = int(pulses.shape[0])
        dt = pulses.dtype
        cur_state = (
            state if state is not None else self.init_state(bsz, device=pulses.device, dtype=dt)
        )
        u_out, next_state, _ = self._advance_patches(
            pulses,
            cur_state,
            patch_has_eos=None,
            p_allowed=p_allowed,
            use_batched_fast_path=use_batched_fast_path,
        )
        return u_out, next_state

    def prepare_group0_reflex_cache(self, dtype: torch.dtype) -> dict[str, Any]:
        """Pre-fuse `group 0` live projections into a single BLAS GEMV (zero dead message columns)."""
        grp0 = cast(StatefulNeuralGroup, self.groups[0])
        d = grp0.d_model

        def _drop_msg(w: torch.Tensor) -> torch.Tensor:
            return torch.cat([w[:, : 2 * d], w[:, 3 * d :]], dim=-1)

        w_ugi = _drop_msg(grp0.unit_gate_in.weight.to(dtype=dtype))
        w_r = _drop_msg(grp0.unit_r.to(dtype=dtype))
        w_ws = _drop_msg(grp0.w_slow.weight.to(dtype=dtype))
        w_ep = _drop_msg(grp0.ell_proj.weight.to(dtype=dtype))
        w_pv = _drop_msg(grp0.psi_v.t().to(dtype=dtype))
        fused_w = torch.cat([w_ugi, w_r, w_ws, w_ep, w_pv], dim=0).contiguous()
        splits = (
            int(w_ugi.shape[0]),
            int(w_r.shape[0]),
            int(w_ws.shape[0]),
            int(w_ep.shape[0]),
            int(w_pv.shape[0]),
        )
        alive = grp0.alive_mask(dtype)
        c_bias, eta, b = grp0.unit_coefficients(dtype)
        base_ell = grp0.current_base_ell()
        ell_bias = torch.log(base_ell / (1.0 - base_ell)).to(dtype=dtype)
        return {
            "fused_w": fused_w,
            "splits": splits,
            "alive": alive,
            "c_bias": c_bias,
            "eta": eta,
            "b": b,
            "ugu_dt": grp0.unit_gate_u.to(dtype=dtype),
            "w_out_dt": grp0.unit_w_out.to(dtype=dtype),
            "w_in_dt": grp0.unit_w_in.to(dtype=dtype),
            "pu_t": grp0.psi_u.to(dtype=dtype).t().contiguous(),
            "p_dt": grp0.unit_p.to(dtype=dtype),
            "ell_bias": ell_bias,
        }

    def step_fast_group0_reflex(
        self,
        local_feat: torch.Tensor,
        state: NativeSubjectState,
        *,
        tick_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step fastest-timescale group 0 bypass (skips slow groups, working_attn & decoder)."""
        if local_feat.ndim != 2 or int(local_feat.shape[-1]) != self.cfg.d_model:
            raise ValueError(
                f"Expected local_feat shape (B, {self.cfg.d_model}), got {tuple(local_feat.shape)}"
            )
        grp0 = cast(StatefulNeuralGroup, self.groups[0])
        h0 = state.h_states[0]
        z0 = state.unit_z[0]
        a0 = state.unit_a[0]
        f0 = state.fast_memories[0]
        u_in = local_feat.to(device=h0.device, dtype=h0.dtype)
        r_fast = grp0.read_fast(h0, u_in, f0)
        if tick_cache is not None and "fused_w" in tick_cache:
            x_3d = torch.cat([scale_floor_norm(h0), u_in, r_fast], dim=-1)
            g_lat, x_r, x_ws, x_ep, x_pv = F.linear(x_3d, tick_cache["fused_w"]).split(
                tick_cache["splits"], dim=-1
            )
            alive = tick_cache["alive"]
            eta = tick_cache["eta"]
            c = 0.999 * torch.sigmoid(tick_cache["c_bias"] + F.linear(g_lat, tick_cache["ugu_dt"]))
            z_lat = F.linear(z0 * alive, tick_cache["w_out_dt"])
            v_rec = F.linear(z_lat, tick_cache["w_in_dt"])
            v = x_r + v_rec - tick_cache["b"] * a0
            z_next = (c * z0 + (1.0 - c) * torch.tanh(v)) * alive
            a_next = ((1.0 - eta) * a0 + eta * z_next) * alive
            psi_out = x_pv @ tick_cache["pu_t"]
            unit_out = F.linear(z_next * alive, tick_cache["p_dt"])
            pre_act = x_ws + psi_out + unit_out
            ell = torch.sigmoid(tick_cache["ell_bias"] + x_ep)
            h_next = (1.0 - ell) * h0 + ell * torch.tanh(pre_act)
            return h_next, z_next, a_next
        zero_msg = torch.zeros_like(u_in)
        if tick_cache is not None:
            x_dyn = torch.cat([scale_floor_norm(h0), zero_msg, r_fast], dim=-1)
            return grp0.step_tick_cached(
                x_dyn,
                F.linear(u_in, tick_cache["r_e"]),
                F.linear(u_in, tick_cache["ugi_e"]),
                F.linear(u_in, tick_cache["ws_e"]),
                F.linear(u_in, tick_cache["ep_e"]),
                u_in @ tick_cache["pv_e"],
                h0,
                z0,
                a0,
                tick_cache,
            )
        x_g = torch.cat([scale_floor_norm(h0), u_in, zero_msg, r_fast], dim=-1)
        return grp0.step_tick(x_g, h0, z0, a0)

    def _last_stage_fast_mean(self, st: NativeSubjectState) -> torch.Tensor | None:
        if not self.cfg.use_fast_memory or not self._stage_ranges:
            return None
        s_lo, s_hi = self._stage_ranges[-1]
        f_slice = st.fast_memories[s_lo:s_hi]
        if not f_slice:
            return None
        return torch.stack([f.float() for f in f_slice], dim=0).mean(dim=0).unsqueeze(1)

    def _prefill_streaming_rollout(
        self, raw: list[int], state: NativeSubjectState | None, *, p_allowed: float = 1.0
    ) -> tuple[
        NativeSubjectState,
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
        list[int],
        list[int],
    ]:
        """Prefill complete prompt patches once and initialize streaming O(1)-per-byte state."""
        dev = self.encoder.byte_emb.weight.device
        x_prefill = torch.tensor([raw], dtype=torch.long, device=dev)
        a_prefill, _ = self.encoder(x_prefill)
        dt = a_prefill.dtype
        run_state = state if state is not None else self.init_state(1, device=dev, dtype=dt)

        p_sz = self.cfg.patch_size
        seq_len = len(raw)
        n_full = (seq_len - 1) // p_sz
        if n_full > 0:
            sub_ids = x_prefill[:, : n_full * p_sz]
            e_done = self.encoder.compress_patches(
                a_prefill[:, : n_full * p_sz, :], byte_ids=sub_ids
            )
            p_eos, _ = self._compute_eos_masks(sub_ids, p_sz)
            z_done, run_state, _ = self._advance_patches(
                e_done, run_state, patch_has_eos=p_eos, p_allowed=p_allowed
            )
            z_ctx = z_done[:, -1:, :]
        else:
            z_ctx = torch.zeros((1, 1, self.cfg.d_model), device=dev, dtype=dt)

        f_ctx = self._last_stage_fast_mean(run_state)
        rem_bytes = list(raw[n_full * p_sz : seq_len])
        if EOS_BYTE in rem_bytes:
            z_ctx = torch.zeros_like(z_ctx)
            if f_ctx is not None:
                f_ctx = torch.zeros_like(f_ctx)

        patch_buf = [a_prefill[:, idx : idx + 1, :] for idx in range(n_full * p_sz, seq_len)]
        tail_buf = list(raw)
        return run_state, z_ctx, f_ctx, patch_buf, rem_bytes, tail_buf

    def _advance_streaming_byte(
        self,
        sym: int,
        run_state: NativeSubjectState,
        z_ctx: torch.Tensor,
        f_ctx: torch.Tensor | None,
        patch_buf: list[torch.Tensor],
        patch_bytes: list[int],
        tail_buf: list[int],
        *,
        p_allowed: float = 1.0,
    ) -> tuple[NativeSubjectState, torch.Tensor, torch.Tensor | None]:
        """Advance streaming buffers by 1 byte, stepping hierarchy iff a patch completes."""
        dev = self.encoder.byte_emb.weight.device
        p_sz = self.cfg.patch_size
        if len(patch_buf) == p_sz:
            pb_t = torch.tensor([patch_bytes], dtype=torch.long, device=dev)
            e_one = self.encoder.compress_patches(torch.cat(patch_buf, dim=1), byte_ids=pb_t)
            has_eos_one = torch.tensor([[EOS_BYTE in patch_bytes]], dtype=torch.bool, device=dev)
            z_ctx, run_state, _ = self._advance_patches(
                e_one, run_state, patch_has_eos=has_eos_one, p_allowed=p_allowed
            )
            f_ctx = self._last_stage_fast_mean(run_state)
            patch_buf.clear()
            patch_bytes.clear()

        tail_buf.append(sym)
        patch_bytes.append(sym)
        if sym == EOS_BYTE:
            z_ctx = torch.zeros_like(z_ctx)
            if f_ctx is not None:
                f_ctx = torch.zeros_like(f_ctx)
        rf = self.encoder.CONV_RECEPTIVE_FIELD
        tail_slice = tail_buf if len(tail_buf) < rf else tail_buf[-rf:]
        a_next = self.encoder.forward_last_byte(
            torch.tensor([tail_slice], dtype=torch.long, device=dev)
        ).unsqueeze(1)
        patch_buf.append(a_next)
        return run_state, z_ctx, f_ctx

    def _decode_streaming_step(
        self,
        a_step: torch.Tensor,
        z_ctx: torch.Tensor,
        f_ctx: torch.Tensor | None,
        offset_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_bf: torch.Tensor | None = None
        if (
            f_ctx is not None
            and self.byte_fast_q is not None
            and self.byte_fast_out is not None
            and self.byte_fast_gain is not None
        ):
            dt = a_step.dtype
            q_b = smooth_unit_ball(self.byte_fast_q(scale_floor_norm(a_step)))  # (1, 1, dk)
            v_b = torch.einsum("bpkv,bpk->bpv", f_ctx.to(dtype=dt), q_b)
            r_bf = fast_read_norm(self.byte_fast_out(v_b)) * self.byte_fast_gain.to(dtype=dt)
        return self._decode_bytes(a_step, z_ctx, r_bf, offset_t)

    @torch.no_grad()
    def generate_utf8(
        self,
        prompt: str,
        max_new_bytes: int = 64,
        state: NativeSubjectState | None = None,
        temperature: float = 0.7,
        top_k: int = 24,
        top_p: float = 0.85,
        p_allowed: float = 1.0,
        *,
        min_p: float = 0.05,
        cont_temp_scale: float = 0.25,
        repetition_penalty: float = 1.15,
        block_control_chars: bool = True,
    ) -> tuple[str, NativeSubjectState]:
        """Autoregressively generate strictly valid UTF-8 bytes in O(1)/byte streaming mode."""
        was_training = self.training
        self.eval()
        try:
            dev = self.encoder.byte_emb.weight.device
            raw = list(prompt.encode("utf-8"))
            if not raw:
                raw = [BOS_BYTE]
            raw = raw[-self.cfg.max_seq_bytes :]

            run_state, z_ctx, f_ctx, patch_buf, patch_bytes, tail_buf = (
                self._prefill_streaming_rollout(raw, state, p_allowed=p_allowed)
            )
            p_sz = self.cfg.patch_size
            generated: list[int] = []
            remaining, lead = 0, 0
            for step in range(max_new_bytes):
                budget = max_new_bytes - step
                mask_budget = max(4, budget) if remaining == 0 else budget
                mask = utf8_mask(remaining, lead, mask_budget, device=dev)
                offset_t = torch.tensor([(len(tail_buf) - 1) % p_sz], dtype=torch.long, device=dev)
                logits_step, _ = self._decode_streaming_step(patch_buf[-1], z_ctx, f_ctx, offset_t)
                sym = _sample_legal_byte(
                    logits_step[0, 0, :],
                    mask,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    remaining=remaining,
                    lead=lead,
                    generated=generated,
                    cont_temp_scale=cont_temp_scale,
                    repetition_penalty=repetition_penalty,
                    block_control_chars=block_control_chars,
                )
                if sym == EOS_BYTE:
                    break
                next_rem, next_lead = advance_utf8(remaining, lead, sym)
                if remaining == 0 and (1 + next_rem) > budget:
                    break
                generated.append(sym)
                remaining, lead = next_rem, next_lead
                run_state, z_ctx, f_ctx = self._advance_streaming_byte(
                    sym,
                    run_state,
                    z_ctx,
                    f_ctx,
                    patch_buf,
                    patch_bytes,
                    tail_buf,
                    p_allowed=p_allowed,
                )

            pb_rem = torch.tensor([patch_bytes], dtype=torch.long, device=dev)
            e_rem = self.encoder.compress_patches(torch.cat(patch_buf, dim=1), byte_ids=pb_rem)
            eos_rem = torch.tensor([[EOS_BYTE in patch_bytes]], dtype=torch.bool, device=dev)
            _, final_state, _ = self._advance_patches(
                e_rem, run_state, patch_has_eos=eos_rem, p_allowed=p_allowed
            )
            text = bytes(generated).decode("utf-8")
            return text, final_state
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_utf8_with_records(
        self,
        prompt: str,
        records: Sequence[bytes | str],
        max_new_bytes: int = 64,
        state: NativeSubjectState | None = None,
        temperature: float = 0.8,
        revoked_indices: Sequence[int] = (),
        top_k: int = 32,
        top_p: float = 0.9,
        p_allowed: float = 1.0,
        *,
        block_control_chars: bool = True,
    ) -> tuple[str, NativeSubjectState, dict[str, Any]]:
        """Autoregressively generate valid UTF-8 in O(1)/byte streaming mode with U2 §7 copy head."""
        was_training = self.training
        self.eval()
        try:
            dev = self.encoder.byte_emb.weight.device
            raw = list(prompt.encode("utf-8"))
            if not raw:
                raw = [BOS_BYTE]
            raw = raw[-self.cfg.max_seq_bytes :]

            rec_bytes_list: list[list[int]] = []
            for r in records:
                rb = list(r.encode("utf-8")) if isinstance(r, str) else list(r)
                rec_bytes_list.append(rb)

            n_records = len(rec_bytes_list)
            max_rec_len = max((len(rb) for rb in rec_bytes_list), default=1)
            record_bytes = torch.zeros((n_records, max_rec_len), dtype=torch.long, device=dev)
            record_valid = torch.zeros((n_records, max_rec_len), dtype=torch.bool, device=dev)
            for r_idx, rb in enumerate(rec_bytes_list):
                if rb:
                    record_bytes[r_idx, : len(rb)] = torch.tensor(rb, dtype=torch.long, device=dev)
                    record_valid[r_idx, : len(rb)] = True

            cursor = self.copy_head.init_cursor(n_records, max_rec_len, device=dev)
            archived_cov: torch.Tensor | None = None
            if revoked_indices:
                cursor, archived_cov = self.copy_head.revoke(cursor, revoked_indices)
                for idx in revoked_indices:
                    r_i = int(idx)
                    if 0 <= r_i < n_records:
                        record_valid[r_i] = False

            run_state, z_ctx, f_ctx, patch_buf, patch_bytes, tail_buf = (
                self._prefill_streaming_rollout(raw, state, p_allowed=p_allowed)
            )
            p_sz = self.cfg.patch_size
            generated: list[int] = []
            remaining, lead = 0, 0
            for step in range(max_new_bytes):
                budget = max_new_bytes - step
                mask_budget = max(4, budget) if remaining == 0 else budget
                mask = utf8_mask(remaining, lead, mask_budget, device=dev)
                offset_t = torch.tensor([(len(tail_buf) - 1) % p_sz], dtype=torch.long, device=dev)
                logits_step, h_out_step = self._decode_streaming_step(
                    patch_buf[-1], z_ctx, f_ctx, offset_t
                )
                gen_logits = logits_step[0, 0, :].float() / max(1e-4, temperature)
                em = self.copy_head.step_emission(
                    h_out_step[0, 0, :],
                    gen_logits,
                    cursor,
                    record_bytes,
                    record_valid,
                    mask,
                )
                sym = _sample_legal_byte(
                    em["log_output"],
                    mask,
                    temperature=1.0,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=0.0,
                    remaining=remaining,
                    lead=lead,
                    generated=generated,
                    cont_temp_scale=1.0,
                    repetition_penalty=1.0,
                    block_control_chars=block_control_chars,
                )
                if sym == EOS_BYTE:
                    break
                next_rem, next_lead = advance_utf8(remaining, lead, sym)
                if remaining == 0 and (1 + next_rem) > budget:
                    break
                cursor = self.copy_head.step_accept(cursor, em, sym, record_bytes, record_valid)
                generated.append(sym)
                remaining, lead = next_rem, next_lead
                run_state, z_ctx, f_ctx = self._advance_streaming_byte(
                    sym,
                    run_state,
                    z_ctx,
                    f_ctx,
                    patch_buf,
                    patch_bytes,
                    tail_buf,
                    p_allowed=p_allowed,
                )

            pb_rem = torch.tensor([patch_bytes], dtype=torch.long, device=dev)
            e_rem = self.encoder.compress_patches(torch.cat(patch_buf, dim=1), byte_ids=pb_rem)
            eos_rem = torch.tensor([[EOS_BYTE in patch_bytes]], dtype=torch.bool, device=dev)
            _, final_state, _ = self._advance_patches(
                e_rem, run_state, patch_has_eos=eos_rem, p_allowed=p_allowed
            )
            text = bytes(generated).decode("utf-8")
            meta = {
                "n_records": n_records,
                "revoked_indices": [int(i) for i in revoked_indices],
                "coverage_sum": float(cursor["coverage"].sum().item()),
                "archived_coverage_sum": (
                    float(archived_cov.sum().item()) if archived_cov is not None else 0.0
                ),
            }
            return text, final_state, meta
        finally:
            if was_training:
                self.train()

    def compute_experience_copy_loss(
        self,
        prompt: bytes | str | torch.Tensor,
        target: bytes | str | torch.Tensor,
        records: Sequence[bytes | str],
        *,
        state: NativeSubjectState | None = None,
        revoked_indices: Sequence[int] = (),
        append_eos: bool = False,
        copy_coverage_penalty: float = 0.0,
        p_allowed: float = 1.0,
        detach_backbone: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Differentiable U2 §7 position-sensitive copy loss over valid UTF-8 target bytes."""
        dev = self.encoder.byte_emb.weight.device

        def _to_1d_long(v: bytes | str | torch.Tensor) -> torch.Tensor:
            if isinstance(v, torch.Tensor):
                return v.to(device=dev, dtype=torch.long).reshape(-1)
            raw_seq = list(v.encode("utf-8")) if isinstance(v, str) else list(v)
            return torch.tensor(raw_seq, dtype=torch.long, device=dev)

        prompt_t = _to_1d_long(prompt)
        if prompt_t.numel() == 0:
            prompt_t = torch.tensor([BOS_BYTE], dtype=torch.long, device=dev)
        target_t = _to_1d_long(target)
        if target_t.numel() == 0:
            raise ValueError("target must be non-empty for compute_experience_copy_loss")
        if append_eos and int(target_t[-1].item()) != EOS_BYTE:
            target_t = torch.cat([target_t, torch.tensor([EOS_BYTE], dtype=torch.long, device=dev)])
        n_tgt = int(target_t.numel())

        rec_bytes_list: list[list[int]] = []
        for r in records:
            rb = list(r.encode("utf-8")) if isinstance(r, str) else list(r)
            rec_bytes_list.append(rb)
        n_records = len(rec_bytes_list)
        max_rec_len = max((len(rb) for rb in rec_bytes_list), default=1)
        record_bytes = torch.zeros((n_records, max_rec_len), dtype=torch.long, device=dev)
        record_valid = torch.zeros((n_records, max_rec_len), dtype=torch.bool, device=dev)
        for r_idx, rb in enumerate(rec_bytes_list):
            if rb:
                record_bytes[r_idx, : len(rb)] = torch.tensor(rb, dtype=torch.long, device=dev)
                record_valid[r_idx, : len(rb)] = True

        cursor = self.copy_head.init_cursor(n_records, max_rec_len, device=dev)
        if revoked_indices:
            cursor, _ = self.copy_head.revoke(cursor, revoked_indices)
            for idx in revoked_indices:
                r_i = int(idx)
                if 0 <= r_i < n_records:
                    record_valid[r_i] = False

        ctx_t = torch.cat([prompt_t, target_t[:-1]], dim=0)
        if ctx_t.numel() > self.cfg.max_seq_bytes:
            ctx_t = ctx_t[-self.cfg.max_seq_bytes :]
        prompt_end = max(0, int(ctx_t.numel()) - n_tgt)
        effective_tgt = int(ctx_t.numel()) - prompt_end
        if effective_tgt < n_tgt:
            target_t = target_t[-effective_tgt:]
            n_tgt = effective_tgt

        aux: dict[str, torch.Tensor] = {}
        if detach_backbone:
            with torch.no_grad():
                logits, _, _ = self(
                    ctx_t.unsqueeze(0), state=state, p_allowed=p_allowed, _aux_out=aux
                )
            logits = logits.detach()
            h_dec_per_byte = aux["h_dec"].detach()
        else:
            logits, _, _ = self(ctx_t.unsqueeze(0), state=state, p_allowed=p_allowed, _aux_out=aux)
            h_dec_per_byte = aux["h_dec"]

        nlls: list[torch.Tensor] = []
        remaining, lead = 0, 0
        for step in range(n_tgt):
            pos = prompt_end + step
            sym = int(target_t[step].item())
            mask = utf8_mask(remaining, lead, n_tgt - step, device=dev)
            em = self.copy_head.step_emission(
                h_dec_per_byte[0, pos],
                logits[0, pos].float(),
                cursor,
                record_bytes,
                record_valid,
                mask,
            )
            nlls.append(-em["log_output"][sym])
            cursor = self.copy_head.step_accept(cursor, em, sym, record_bytes, record_valid)
            if sym != EOS_BYTE:
                remaining, lead = advance_utf8(remaining, lead, sym)

        nll_loss = torch.stack(nlls).mean()
        cov_sum = cursor["coverage"].sum()
        if copy_coverage_penalty > 0.0:
            loss = nll_loss + float(copy_coverage_penalty) * (cov_sum / max(1, n_tgt))
        else:
            loss = nll_loss
        return loss, {
            "copy_nll": float(nll_loss.item()),
            "coverage_sum": float(cov_sum.item()),
            "n_target_bytes": float(n_tgt),
        }

    def _refresh_cfg(self) -> None:
        units = tuple(cast(StatefulNeuralGroup, g).n_units for g in self.groups)
        self.cfg = NativeBackboneConfig(
            d_model=self.cfg.d_model,
            byte_emb_dim=self.cfg.byte_emb_dim,
            patch_size=self.cfg.patch_size,
            n_stages=self.cfg.n_stages,
            n_groups=len(self.groups),
            group_units=units,
            rec_rank=self.cfg.rec_rank,
            unit_gate_rank=self.cfg.unit_gate_rank,
            use_working_attn=self.cfg.use_working_attn,
            working_attn_heads=self.cfg.working_attn_heads,
            working_attn_window=self.cfg.working_attn_window,
            fast_key_dim=self.cfg.fast_key_dim,
            fast_val_dim=self.cfg.fast_val_dim,
            fast_radius=self.cfg.fast_radius,
            fp1_chunk_patches=self.cfg.fp1_chunk_patches,
            psi_rank=self.cfg.psi_rank,
            tau_min=self.cfg.tau_min,
            tau_max=self.cfg.tau_max,
            use_fast_memory=self.cfg.use_fast_memory,
            max_seq_bytes=self.cfg.max_seq_bytes,
        )

    @staticmethod
    def _whiten_credit_deltas(grp: StatefulNeuralGroup, deltas_g: torch.Tensor) -> torch.Tensor:
        """Suppress output directions already saturated by active `unit_p` (`(I + 2*Sigma_P)^-1/2`)."""
        alive = (grp.unit_stage == STAGE_ID["immature"]) | (grp.unit_stage == STAGE_ID["mature"])
        n_alive = int(alive.sum().item())
        if n_alive == 0:
            return deltas_g
        p_act = grp.unit_p.detach().float()[:, alive]  # (D, U_alive)
        cov = (p_act @ p_act.t()) / float(max(1, n_alive))
        eye = torch.eye(grp.d_model, device=deltas_g.device, dtype=torch.float32)
        evals, evecs = torch.linalg.eigh(eye + 2.0 * cov)
        inv_sqrt = evecs @ torch.diag(evals.clamp(min=1e-6).rsqrt()) @ evecs.t()
        return cast(torch.Tensor, deltas_g @ inv_sqrt.t())

    def collect_group_credit_matrices(
        self,
        byte_ids: torch.Tensor,
        labels: torch.Tensor,
        state: NativeSubjectState | None = None,
        *,
        p_allowed: float = 0.0,
        noise: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Compute whitened subspace-orthogonal SVD credit matrices `C_g` without polluting `.grad`."""
        groups_typed = [cast(StatefulNeuralGroup, g) for g in self.groups]
        if not groups_typed:
            return []
        d_dim = self.cfg.d_model
        was_training = self.training
        credit_out: dict[str, Any] = {}
        try:
            self.eval()
            with torch.enable_grad():
                _, loss, _ = self(
                    byte_ids,
                    state=state,
                    labels=labels,
                    p_allowed=p_allowed,
                    use_batched_fast_path=True,
                    _credit_out=credit_out,
                )
                pre_stages: list[list[torch.Tensor]] | None = credit_out.get("pre_stages")
                inputs_raw: torch.Tensor | None = credit_out.get("inputs_all")
                if loss is None or not pre_stages or inputs_raw is None:
                    return []
                flat_pre = [p_t for s_list in pre_stages for p_t in s_list]
                flat_grads = torch.autograd.grad(
                    loss,
                    flat_pre,
                    retain_graph=False,
                    allow_unused=True,
                )
        finally:
            if was_training:
                self.train()

        stage_deltas: list[torch.Tensor] = []
        cursor_idx = 0
        for s_list in pre_stages:
            s_len = len(s_list)
            s_grads = [
                (
                    flat_grads[cursor_idx + k].detach().float()
                    if flat_grads[cursor_idx + k] is not None
                    else torch.zeros_like(s_list[k], dtype=torch.float32)
                )
                for k in range(s_len)
            ]
            cursor_idx += s_len
            stage_deltas.append(torch.stack(s_grads, dim=2))
        deltas_all = torch.cat(stage_deltas, dim=0)
        inputs_all = inputs_raw.detach().float()

        results: list[dict[str, Any]] = []
        for g_idx, grp in enumerate(groups_typed):
            deltas_raw = deltas_all[g_idx].reshape(-1, d_dim).detach()
            inputs_g = inputs_all[g_idx].reshape(-1, 4 * d_dim).detach()
            if not bool((deltas_raw != 0).any()):
                deltas_g = deltas_raw
                c_mat = torch.zeros((d_dim, 4 * d_dim), device=deltas_g.device, dtype=torch.float32)
            else:
                deltas_g = self._whiten_credit_deltas(grp, deltas_raw)
                gates = torch.ones(
                    (deltas_g.shape[0], 1), device=deltas_g.device, dtype=torch.float32
                )
                c_mat = credit_matrix(deltas_g, inputs_g, gates)[0]
            svd = choose_left_directions(c_mat, budget=d_dim, noise=noise)
            rank = int(svd["rank"])
            valid_sv = svd["singular_values"][:rank]
            fro_norm = float(valid_sv.pow(2).sum().sqrt().item()) if valid_sv.numel() else 0.0
            tau_g = float(grp.current_tau().detach().item())
            ell_g = float(grp.current_base_ell().detach().item())
            results.append(
                {
                    "group_idx": g_idx,
                    "n_units": grp.n_units,
                    "tau": round(tau_g, 4),
                    "leak_ell": round(ell_g, 6),
                    "deltas": deltas_g,
                    "inputs": inputs_g,
                    "credit": c_mat,
                    "singular_values": svd["singular_values"].detach(),
                    "rank": rank,
                    "threshold": float(svd["threshold"]),
                    "credit_fro_norm": fro_norm,
                }
            )
        return results

    @torch.no_grad()
    def grow_stateful_units_svd_neutral_(
        self,
        group_idx: int = 0,
        budget: int = 16,
        *,
        deltas: torch.Tensor | None = None,
        inputs: torch.Tensor | None = None,
        birth_id: str | None = None,
        svd_noise: float = 0.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """CORE_ALG §11.2 + U2_NEURAL_UNIT §5: zero incoming r=0, non-zero outgoing p."""
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        dev = grp.unit_r.device
        dt = grp.unit_r.dtype
        before_params = self.count_parameters()
        bid = birth_id or f"birth_{len(self.growth_lineage)}"
        while any(
            f"{bid}/{k}" in grp.retired_unit_ids or f"{bid}/{k}" in grp.unit_ids
            for k in range(max(1, budget))
        ):
            bid = f"{bid}_n"

        if deltas is not None and inputs is not None:
            gates = torch.ones((deltas.shape[0], 1), device=deltas.device, dtype=deltas.dtype)
            c_mat = credit_matrix(deltas, inputs, gates)[0]
            chosen = choose_left_directions(c_mat, budget, noise=svd_noise)
            directions = chosen["directions"].to(device=dev, dtype=dt)
            credit_mode = "svd_credit"
            effective_rank = int(chosen["rank"])
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                raw_dir = torch.randn(grp.d_model, budget, device=dev, dtype=dt)
                directions, _ = torch.linalg.qr(raw_dir.float())
                directions = directions[:, :budget].to(dtype=dt)
            credit_mode = "qr_fallback"
            effective_rank = int(directions.shape[1])

        count = int(directions.shape[1])
        if count == 0:
            return {
                "op": "grow_stateful_units_svd_neutral",
                "group_idx": group_idx,
                "count": 0,
                "skipped": True,
                "credit_mode": credit_mode,
                "effective_rank": effective_rank,
            }

        res = append_neutral_units(
            grp.unit_r.detach(),
            grp.unit_p.detach(),
            directions,
            grp.unit_ids,
            grp.unit_branches,
            birth_id=bid,
        )
        old_n = grp.n_units
        new_n = int(res["units"])

        grp.unit_r = nn.Parameter(res["r"])
        grp.unit_p = nn.Parameter(res["p"])
        grp.unit_ids = list(res["unit_ids"])
        grp.unit_branches = list(res["branches"])

        new_w_in = torch.zeros(new_n, grp.rec_rank, device=dev, dtype=dt)
        new_w_in[:old_n, :].copy_(grp.unit_w_in.detach())
        grp.unit_w_in = nn.Parameter(new_w_in)

        new_w_out = torch.zeros(grp.rec_rank, new_n, device=dev, dtype=dt)
        new_w_out[:, :old_n].copy_(grp.unit_w_out.detach())
        grp.unit_w_out = nn.Parameter(new_w_out)

        new_gate_u = torch.zeros(new_n, grp.unit_gate_rank, device=dev, dtype=dt)
        new_gate_u[:old_n, :].copy_(grp.unit_gate_u.detach())
        grp.unit_gate_u = nn.Parameter(new_gate_u)

        new_c = torch.full((new_n,), 1.2, device=dev, dtype=dt)
        new_c[:old_n].copy_(grp.unit_c_logit.detach())
        grp.unit_c_logit = nn.Parameter(new_c)

        new_eta = torch.full((new_n,), -2.2, device=dev, dtype=dt)
        new_eta[:old_n].copy_(grp.unit_eta_logit.detach())
        grp.unit_eta_logit = nn.Parameter(new_eta)

        new_b = torch.full((new_n,), -2.5, device=dev, dtype=dt)
        new_b[:old_n].copy_(grp.unit_b_raw.detach())
        grp.unit_b_raw = nn.Parameter(new_b)

        new_stage = torch.full((new_n,), STAGE_ID["immature"], device=dev, dtype=torch.long)
        new_stage[:old_n].copy_(grp.unit_stage)
        grp.unit_stage = new_stage
        grp.n_units = new_n

        self._refresh_cfg()
        event = {
            "op": "grow_stateful_units_svd_neutral",
            "group_idx": group_idx,
            "count": count,
            "credit_mode": credit_mode,
            "effective_rank": effective_rank,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(event)
        return event

    @torch.no_grad()
    def proliferate_units_neutral_(
        self,
        group_idx: int = 0,
        parent_indices: list[int] | None = None,
        birth_id: str | None = None,
    ) -> dict[str, Any]:
        """U2_NEURAL_UNIT §6: exact O(U*R) inheritance proliferation preserving W_in@W_out & p."""
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        dev = grp.unit_r.device
        dt = grp.unit_r.dtype
        before_params = self.count_parameters()
        parents = list(parent_indices or [0])
        old_n = grp.n_units

        pi = list(range(old_n)) + parents
        counts: dict[int, int] = {}
        for p_idx in pi:
            counts[p_idx] = counts.get(p_idx, 0) + 1
        new_n = len(pi)
        div = torch.tensor([float(counts[p_i]) for p_i in pi], device=dev, dtype=dt)

        r_new = grp.unit_r.detach()[pi].clone()
        w_in_new = grp.unit_w_in.detach()[pi].clone()
        gate_u_new = grp.unit_gate_u.detach()[pi].clone()
        c_new = grp.unit_c_logit.detach()[pi].clone()
        eta_new = grp.unit_eta_logit.detach()[pi].clone()
        b_new = grp.unit_b_raw.detach()[pi].clone()
        p_new = (grp.unit_p.detach()[:, pi] / div.unsqueeze(0)).clone()
        w_out_new = (grp.unit_w_out.detach()[:, pi] / div.unsqueeze(0)).clone()

        bid = birth_id or f"prolif_{len(self.growth_lineage)}"
        while any(
            f"{bid}/{k}" in grp.retired_unit_ids or f"{bid}/{k}" in grp.unit_ids
            for k in range(len(parents))
        ):
            bid = f"{bid}_n"
        new_ids = [f"{bid}/{k}" for k in range(len(parents))]

        grp.unit_r = nn.Parameter(r_new)
        grp.unit_p = nn.Parameter(p_new)
        grp.unit_w_in = nn.Parameter(w_in_new)
        grp.unit_w_out = nn.Parameter(w_out_new)
        grp.unit_gate_u = nn.Parameter(gate_u_new)
        grp.unit_c_logit = nn.Parameter(c_new)
        grp.unit_eta_logit = nn.Parameter(eta_new)
        grp.unit_b_raw = nn.Parameter(b_new)
        grp.unit_ids = grp.unit_ids + new_ids
        grp.unit_branches = grp.unit_branches + ["proliferated"] * len(parents)

        new_stage = torch.full((new_n,), STAGE_ID["immature"], device=dev, dtype=torch.long)
        new_stage[:old_n].copy_(grp.unit_stage)
        grp.unit_stage = new_stage
        grp.n_units = new_n

        self._refresh_cfg()
        event = {
            "op": "proliferate_units_neutral",
            "group_idx": group_idx,
            "parents": parents,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(event)
        return event

    @torch.no_grad()
    def grow_group_neutral_(self, tau_init: float = 32.0, seed: int = 0) -> dict[str, Any]:
        """CORE_ALG §11.3: append an additive residual group with zero incoming mapping."""
        before_params = self.count_parameters()
        dev = self.encoder.byte_emb.weight.device
        dt = self.encoder.byte_emb.weight.dtype
        idx = len(self.groups) + len(self.residual_groups)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            res_grp = StatefulNeuralGroup(
                group_idx=idx,
                d_model=self.cfg.d_model,
                n_units=64,
                rec_rank=self.cfg.rec_rank,
                fast_key_dim=self.cfg.fast_key_dim,
                fast_val_dim=self.cfg.fast_val_dim,
                fast_radius=self.cfg.fast_radius,
                psi_rank=self.cfg.psi_rank,
                tau_init=tau_init,
                tau_min=self.cfg.tau_min,
                tau_max=self.cfg.tau_max,
                unit_gate_rank=self.cfg.unit_gate_rank,
                use_fast_memory=False,
                is_residual=True,
            ).to(device=dev, dtype=dt)
        self.residual_groups.append(res_grp)
        event = {
            "op": "grow_group_neutral",
            "residual_idx": len(self.residual_groups) - 1,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(event)
        return event

    @torch.no_grad()
    def mark_all_mature_(self) -> int:
        promoted = 0
        for g_m in list(self.groups) + list(self.residual_groups):
            g = cast(StatefulNeuralGroup, g_m)
            mask = g.unit_stage == STAGE_ID["immature"]
            promoted += int(mask.sum().item())
            g.unit_stage[mask] = STAGE_ID["mature"]
        return promoted

    @torch.no_grad()
    def set_dormant_(self, group_idx: int, unit_indices: Sequence[int]) -> dict[str, Any]:
        """Reversibly transition `immature`/`mature` units to `dormant` without weight loss."""
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        changed: list[tuple[int, int]] = []
        for idx in unit_indices:
            i = int(idx)
            if not (0 <= i < grp.n_units):
                raise IndexError(f"unit_idx {i} out of range for group {group_idx}")
            prev = int(grp.unit_stage[i].item())
            if prev in (STAGE_ID["immature"], STAGE_ID["mature"]):
                grp.unit_stage[i] = STAGE_ID["dormant"]
                changed.append((i, prev))
        return {
            "op": "set_dormant",
            "group_idx": group_idx,
            "count": len(changed),
            "previous_stages": changed,
        }

    @torch.no_grad()
    def wake_(
        self,
        group_idx: int,
        unit_indices: Sequence[int],
        *,
        target_stage: str = "mature",
    ) -> dict[str, Any]:
        """Wake `dormant` units back into `mature` or `immature` active pool."""
        if target_stage not in ("mature", "immature"):
            raise ValueError(f"target_stage must be 'mature' or 'immature', got {target_stage!r}")
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        tgt_id = STAGE_ID[target_stage]
        woken: list[int] = []
        for idx in unit_indices:
            i = int(idx)
            if not (0 <= i < grp.n_units):
                raise IndexError(f"unit_idx {i} out of range for group {group_idx}")
            if int(grp.unit_stage[i].item()) == STAGE_ID["dormant"]:
                grp.unit_stage[i] = tgt_id
                woken.append(i)
        return {
            "op": "wake",
            "group_idx": group_idx,
            "target_stage": target_stage,
            "woken_indices": woken,
        }

    @torch.no_grad()
    def retire_(self, group_idx: int, unit_indices: Sequence[int]) -> dict[str, Any]:
        """Mark units `retired` and zero their outgoing/incoming recurrent edges cleanly."""
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        retired: list[int] = []
        for idx in unit_indices:
            i = int(idx)
            if not (0 <= i < grp.n_units):
                raise IndexError(f"unit_idx {i} out of range for group {group_idx}")
            grp.unit_stage[i] = STAGE_ID["retired"]
            grp.unit_p.data[:, i].zero_()
            grp.unit_w_out.data[:, i].zero_()
            grp.unit_w_in.data[i, :].zero_()
            grp.unit_gate_u.data[i, :].zero_()
            retired.append(i)
        return {"op": "retire", "group_idx": group_idx, "retired_indices": retired}

    @torch.no_grad()
    def recycle_retired_(self, group_idx: int) -> dict[str, Any]:
        """U2_NEURAL_UNIT §4: verify zero outgoing weights, then compact retired slots."""
        grp = cast(StatefulNeuralGroup, self.groups[group_idx])
        retired_mask = grp.unit_stage == STAGE_ID["retired"]
        n_ret = int(retired_mask.sum().item())
        if n_ret == 0:
            return {"op": "recycle_retired", "group_idx": group_idx, "recycled": 0}

        if float(grp.unit_p[:, retired_mask].abs().max().item()) > 1e-12:
            raise RuntimeError("Cannot recycle retired units with non-zero outgoing unit_p")
        if float(grp.unit_w_out[:, retired_mask].abs().max().item()) > 1e-12:
            raise RuntimeError("Cannot recycle retired units with non-zero outgoing unit_w_out")

        keep_mask = ~retired_mask
        keep_idx = [i for i in range(grp.n_units) if bool(keep_mask[i].item())]
        removed_ids = [grp.unit_ids[i] for i in range(grp.n_units) if not bool(keep_mask[i].item())]
        grp.retired_unit_ids.extend(removed_ids)

        before_params = self.count_parameters()
        grp.unit_r = nn.Parameter(grp.unit_r.detach()[keep_mask].clone())
        grp.unit_p = nn.Parameter(grp.unit_p.detach()[:, keep_mask].clone())
        grp.unit_w_in = nn.Parameter(grp.unit_w_in.detach()[keep_mask].clone())
        grp.unit_w_out = nn.Parameter(grp.unit_w_out.detach()[:, keep_mask].clone())
        grp.unit_gate_u = nn.Parameter(grp.unit_gate_u.detach()[keep_mask].clone())
        grp.unit_c_logit = nn.Parameter(grp.unit_c_logit.detach()[keep_mask].clone())
        grp.unit_eta_logit = nn.Parameter(grp.unit_eta_logit.detach()[keep_mask].clone())
        grp.unit_b_raw = nn.Parameter(grp.unit_b_raw.detach()[keep_mask].clone())
        grp.unit_stage = grp.unit_stage[keep_mask].clone()
        grp.unit_ids = [grp.unit_ids[i] for i in keep_idx]
        grp.unit_branches = [grp.unit_branches[i] for i in keep_idx]
        grp.n_units = len(keep_idx)
        grp._last_keep_mask = keep_mask.detach().cpu().clone()

        self._refresh_cfg()
        event = {
            "op": "recycle_retired",
            "group_idx": group_idx,
            "recycled": n_ret,
            "retired_unit_ids": removed_ids,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(event)
        return event

    @torch.no_grad()
    def grow_macro_symbol_neutral_(
        self, raw_bytes: bytes, *, birth_step: int = 0, lineage_tag: str = "chunk_growth"
    ) -> dict[str, Any]:
        """Grow a lossless multi-byte macro-symbol with `0.0` birth perturbation."""
        before_params = self.count_parameters()
        ev = self.encoder.grow_macro_symbol_neutral_(
            raw_bytes, birth_step=birth_step, lineage_tag=lineage_tag
        )
        ev["before_params"] = before_params
        ev["after_params"] = self.count_parameters()
        self.growth_lineage.append(dict(ev))
        return ev

    def snapshot_param_handles(self) -> dict[str, nn.Parameter]:
        """Capture `{param_name: nn.Parameter}` handles before structural topology mutation."""
        return dict(self.named_parameters())

    @torch.no_grad()
    def migrate_adamw_state_(
        self,
        optimizer: torch.optim.Optimizer,
        old_handles: dict[str, nn.Parameter],
    ) -> dict[str, int]:
        """U2_NEURAL_UNIT §6: migrate AdamW moments across replaced/grown parameters."""
        new_handles = dict(self.named_parameters())
        old_to_new: dict[nn.Parameter, nn.Parameter] = {}
        grp_keep_masks: dict[int, torch.Tensor] = {}
        for g_idx, g_m in enumerate(self.groups):
            grp = cast(StatefulNeuralGroup, g_m)
            if (
                grp._last_keep_mask is not None
                and int(grp._last_keep_mask.sum().item()) == grp.n_units
            ):
                grp_keep_masks[g_idx] = grp._last_keep_mask
        migrated = 0
        added = 0

        decay_group_idx = 0
        no_decay_group_idx = 0
        for pg_i, pg in enumerate(optimizer.param_groups):
            if float(pg.get("weight_decay", 0.0)) == 0.0:
                no_decay_group_idx = pg_i
            else:
                decay_group_idx = pg_i

        for name, new_p in new_handles.items():
            old_p = old_handles.get(name)
            if old_p is None:
                added += 1
                if optimizer.param_groups:
                    target_pg = (
                        no_decay_group_idx
                        if self._is_no_weight_decay_param(name, new_p)
                        else decay_group_idx
                    )
                    optimizer.param_groups[target_pg]["params"].append(new_p)
                continue
            if old_p is new_p:
                continue
            old_to_new[old_p] = new_p
            km_cpu: torch.Tensor | None = None
            if name.startswith("groups."):
                parts = name.split(".", 2)
                if len(parts) >= 2 and parts[1].isdigit():
                    km_cpu = grp_keep_masks.get(int(parts[1]))
            old_state = optimizer.state.pop(old_p, None)
            if isinstance(old_state, dict) and old_state:
                new_state: dict[str, Any] = {}
                for k, v in old_state.items():
                    if isinstance(v, torch.Tensor) and v.shape == old_p.shape:
                        dst = torch.zeros_like(new_p, dtype=v.dtype, device=new_p.device)
                        if km_cpu is not None and old_p.shape != new_p.shape:
                            km = km_cpu.to(device=v.device)
                            old_len = int(km.shape[0])
                            new_len = int(km.sum().item())
                            if v.ndim == 1 and v.shape[0] == old_len and new_p.shape[0] == new_len:
                                dst.copy_(v[km].to(device=new_p.device))
                                new_state[k] = dst
                                continue
                            if (
                                v.ndim == 2
                                and v.shape == (old_len, old_len)
                                and new_p.shape == (new_len, new_len)
                            ):
                                dst.copy_(v[km][:, km].to(device=new_p.device))
                                new_state[k] = dst
                                continue
                            if (
                                v.ndim == 2
                                and v.shape[0] == old_len
                                and new_p.shape[0] == new_len
                                and v.shape[1] == new_p.shape[1]
                            ):
                                dst.copy_(v[km].to(device=new_p.device))
                                new_state[k] = dst
                                continue
                            if (
                                v.ndim == 2
                                and v.shape[1] == old_len
                                and new_p.shape[1] == new_len
                                and v.shape[0] == new_p.shape[0]
                            ):
                                dst.copy_(v[:, km].to(device=new_p.device))
                                new_state[k] = dst
                                continue
                        slices = tuple(
                            slice(0, min(int(os_), int(ns_)))
                            for os_, ns_ in zip(v.shape, new_p.shape, strict=True)
                        )
                        dst[slices].copy_(v[slices].to(device=new_p.device))
                        new_state[k] = dst
                    elif isinstance(v, torch.Tensor):
                        new_state[k] = v.clone()
                    else:
                        new_state[k] = v
                optimizer.state[new_p] = new_state
            migrated += 1

        if old_to_new:
            for pg in optimizer.param_groups:
                pg["params"] = [old_to_new.get(p, p) for p in pg["params"]]

        for g_m in self.groups:
            cast(StatefulNeuralGroup, g_m)._last_keep_mask = None

        return {"migrated": migrated, "added": added}

    def apply_selective_plasticity_grad_mask(
        self,
        freeze_mature_slow: bool = True,
        *,
        freeze_backbone: bool = True,
    ) -> dict[str, int]:
        """Zero grads on mature units, shared group maps (when mature), and shared backbone."""
        masked_units = 0
        masked_slow = 0
        masked_backbone = 0

        def _zero_grad_obj(obj: Any) -> int:
            if obj is None:
                return 0
            if isinstance(obj, nn.Parameter):
                if obj.grad is not None:
                    obj.grad.zero_()
                    return 1
                return 0
            if isinstance(obj, nn.Module):
                cnt = 0
                for p in obj.parameters():
                    if p.grad is not None:
                        p.grad.zero_()
                        cnt += 1
                return cnt
            return 0

        for g_m in list(self.groups) + list(self.residual_groups):
            g = cast(StatefulNeuralGroup, g_m)
            mature = g.unit_stage == STAGE_ID["mature"]
            n_mat = int(mature.sum().item())
            if n_mat > 0:
                masked_units += n_mat
                if g.unit_r.grad is not None:
                    g.unit_r.grad[mature] = 0.0
                if g.unit_p.grad is not None:
                    g.unit_p.grad[:, mature] = 0.0
                if g.unit_w_in.grad is not None:
                    g.unit_w_in.grad[mature, :] = 0.0
                if g.unit_w_out.grad is not None:
                    g.unit_w_out.grad[:, mature] = 0.0
                if g.unit_gate_u.grad is not None:
                    g.unit_gate_u.grad[mature, :] = 0.0
                if g.unit_c_logit.grad is not None:
                    g.unit_c_logit.grad[mature] = 0.0
                if g.unit_eta_logit.grad is not None:
                    g.unit_eta_logit.grad[mature] = 0.0
                if g.unit_b_raw.grad is not None:
                    g.unit_b_raw.grad[mature] = 0.0
            if freeze_mature_slow:
                _zero_grad_obj(g.w_slow)
                _zero_grad_obj(g.ell_proj)
                _zero_grad_obj(g.unit_gate_in)
                if n_mat > 0:
                    for shared_obj in (
                        g.rho,
                        g.psi_u,
                        g.psi_v,
                        g.msg_q,
                        g.msg_k,
                        g.msg_v,
                        g.fast_q,
                        g.fast_k,
                        g.fast_v,
                        g.fast_read_out,
                        g.fast_read_gain,
                        g.fast_alpha,
                        g.fast_gain,
                        g.fast_chi,
                    ):
                        masked_backbone += _zero_grad_obj(shared_obj)
                masked_slow += 1

        if freeze_backbone and freeze_mature_slow:
            for obj in (
                self.encoder,
                self.group_read_projs,
                self.stage_routers,
                self.stage_ffn_gates,
                self.stage_ffn_ups,
                self.stage_ffn_downs,
                self.working_attn,
                self.byte_fast_q,
                self.byte_fast_out,
                self.byte_fast_gain,
                self.patch_offset_emb,
                self.dec_ctx_proj,
                self.dec_gate,
                self.dec_up,
                self.dec_down,
                self.byte_out,
                self.copy_head,
            ):
                masked_backbone += _zero_grad_obj(obj)

        return {
            "masked_units": masked_units,
            "masked_slow_groups": masked_slow,
            "masked_backbone_tensors": masked_backbone,
        }

    def topology_summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "non_transformer": True,
            "input_encoding": "raw_utf8_bytes_259",
            "params": self.count_parameters(),
            "d_model": self.cfg.d_model,
            "patch_size": self.cfg.patch_size,
            "n_stages": len(self._stage_ranges),
            "n_groups": len(self.groups),
            "n_residual_groups": len(self.residual_groups),
            "group_units": [cast(StatefulNeuralGroup, g).n_units for g in self.groups],
            "rec_rank": self.cfg.rec_rank,
            "use_working_attn": self.working_attn is not None,
            "working_attn_window": (
                self.working_attn.window_size if self.working_attn is not None else 0
            ),
            "group_taus": [
                round(float(cast(StatefulNeuralGroup, g).current_tau().detach().item()), 3)
                for g in self.groups
            ],
            "dynamic_vocab_size": self.encoder.dynamic_vocab.vocab_size,
            "use_fast_memory": self.cfg.use_fast_memory,
            "growth_events": len(self.growth_lineage),
            "growth_lineage": list(self.growth_lineage),
        }

    def export_capsule(self, prefix: str = "native_byte") -> dict[str, Any]:
        sd: dict[str, Any] = {
            f"{prefix}.w.{k}": v.detach().cpu().clone() for k, v in self.state_dict().items()
        }
        sd[f"{prefix}.cfg"] = self.cfg.to_dict()
        sd[f"{prefix}.lineage"] = list(self.growth_lineage)
        sd[f"{prefix}.n_residual"] = len(self.residual_groups)
        sd[f"{prefix}.unit_ids"] = [cast(StatefulNeuralGroup, g).unit_ids for g in self.groups]
        sd[f"{prefix}.unit_branches"] = [
            cast(StatefulNeuralGroup, g).unit_branches for g in self.groups
        ]
        sd[f"{prefix}.retired_unit_ids"] = [
            cast(StatefulNeuralGroup, g).retired_unit_ids for g in self.groups
        ]
        sd[f"{prefix}.dynamic_vocab"] = self.encoder.dynamic_vocab.to_dict()
        return sd

    @classmethod
    def from_capsule(
        cls, capsule: dict[str, Any], prefix: str = "native_byte"
    ) -> TaijiNativeCognitiveBackbone:
        cfg = NativeBackboneConfig.from_dict(capsule[f"{prefix}.cfg"])
        model = cls(cfg)
        for _ in range(int(capsule.get(f"{prefix}.n_residual", 0))):
            model.grow_group_neutral_()
        model.load_capsule(capsule, prefix=prefix)
        return model

    def load_capsule(self, capsule: dict[str, Any], prefix: str = "native_byte") -> None:
        dv = capsule.get(f"{prefix}.dynamic_vocab")
        if isinstance(dv, dict):
            self.encoder.dynamic_vocab = DynamicByteVocab.from_dict(dv)
        pfx = f"{prefix}.w."
        sd = {k[len(pfx) :]: v for k, v in capsule.items() if k.startswith(pfx)}
        macro_w = sd.get("encoder.macro_delta")
        if isinstance(macro_w, torch.Tensor) and macro_w.shape != self.encoder.macro_delta.shape:
            self.encoder.macro_delta = nn.Parameter(
                torch.zeros_like(
                    macro_w,
                    device=self.encoder.byte_emb.weight.device,
                    dtype=self.encoder.byte_emb.weight.dtype,
                )
            )
        self.load_state_dict(sd, strict=True)
        self.growth_lineage = list(capsule.get(f"{prefix}.lineage", []))
        saved_ids = capsule.get(f"{prefix}.unit_ids")
        if isinstance(saved_ids, list):
            for g_m, ids in zip(self.groups, saved_ids, strict=True):
                cast(StatefulNeuralGroup, g_m).unit_ids = list(ids)
        saved_branches = capsule.get(f"{prefix}.unit_branches")
        if isinstance(saved_branches, list):
            for g_m, brs in zip(self.groups, saved_branches, strict=True):
                cast(StatefulNeuralGroup, g_m).unit_branches = list(brs)
        saved_retired = capsule.get(f"{prefix}.retired_unit_ids")
        if isinstance(saved_retired, list):
            for g_m, rids in zip(self.groups, saved_retired, strict=True):
                cast(StatefulNeuralGroup, g_m).retired_unit_ids = list(rids)
