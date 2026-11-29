"""态极 Native Byte-Group Cognitive Backbone (`taiji-native-byte-group-v3`).

Strictly aligned with `TAIJI_CORE_ALGORITHM_V1_DRAFT`, `SPEC-TAIJI-CLOSED_LOOP_U2`,
and `SPEC-TAIJI_U2_NEURAL_UNIT_LIFECYCLE`, upgraded with clean-cut v3 operators:
  * Pure UTF-8 raw byte input (`BYTE_VOCAB = 259`, `OUT_VOCAB = 257`) with 3-layer causal
    SiLU Conv1d (`k=3, d=1/2/4`) + position-aware patch compressor & streaming 15B cone
    (ZERO BPE, ZERO Transformer);
  * Frequency-band-locked heterogeneous persistent neural groups with selective
    input-conditioned leak gates `ell_t`, hollow cross-group Q/K/V messaging (`k != g`),
    per-group gated readout routing, patch SwiGLU reasoning, and contextual FiLM byte decoding;
  * Factorized low-rank stateful neural units (`unit_id`, `z`, `a`, `W_in @ W_out` in `O(U*R)`,
    smooth non-dead-zone `c/eta/b`, and 5-stage lifecycle `proposed/immature/mature/dormant/retired`);
  * Intra-window online FP1 KKT constrained quadratic fast memory (`taiji.u2_operators.fp1`)
    with normalized gated readout, `allowed=False` bit-exact freeze, and `use_fast_memory=False`
    no-F ablation switch;
  * SVD zero-in / non-zero-out neutral birth (`grow_stateful_units_svd_neutral_`),
    inheritance proliferation (`proliferate_units_neutral_`), additive residual group growth,
    and decoupled AdamW weight-decay parameter groups;
  * Strict UTF-8 legal byte streaming decoding (`O(1)` per byte) via `utf8_mask` + `utf8_state`.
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

SCHEMA = "taiji-native-byte-group-v3"

BYTE_VOCAB = 259  # 0..255 raw UTF-8 bytes, 256=EOS, 257=BOS, 258=PAD
OUT_VOCAB = 257  # 0..255 + 256=EOS (matches u2_operators.utf8_mask)
EOS_BYTE = 256
BOS_BYTE = 257
PAD_BYTE = 258

UNIT_STAGES = ("proposed", "immature", "mature", "dormant", "retired")
STAGE_ID = {name: i for i, name in enumerate(UNIT_STAGES)}


def smooth_unit_ball(x: torch.Tensor) -> torch.Tensor:
    """Smooth unit ball mapping B(x) = x / sqrt(1 + ||x||_2^2) (§6.2)."""
    norm_sq = (x * x).sum(dim=-1, keepdim=True)
    return x * torch.rsqrt(1.0 + norm_sq)


def scale_floor_norm(h: torch.Tensor) -> torch.Tensor:
    """Scale-floor normalization N(h) = h / sqrt(1 + mean(h^2)) (§5.2)."""
    return h * torch.rsqrt(1.0 + h.pow(2).mean(dim=-1, keepdim=True))


def fast_read_norm(x: torch.Tensor) -> torch.Tensor:
    """Soft RMS normalization `x / sqrt(1e-4 + mean(x^2))` (exact 0 at 0, O(1) for non-zero F)."""
    return x * torch.rsqrt(1e-4 + x.pow(2).mean(dim=-1, keepdim=True))


def _sample_legal_byte(
    logits_1d: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 32,
    top_p: float = 0.9,
) -> int:
    """Sample one UTF-8-legal byte with top-k / nucleus truncation (always >=1 token kept)."""
    scaled = logits_1d.float() / max(1e-4, float(temperature))
    legal = scaled.masked_fill(~mask, -torch.inf)
    sorted_vals, sorted_idx = torch.sort(legal, descending=True)
    legal_count = max(1, int(mask.sum().item()))
    k_limit = legal_count if top_k <= 0 else min(int(top_k), legal_count)
    top_vals = sorted_vals[:k_limit]
    top_idx = sorted_idx[:k_limit]
    probs = torch.softmax(top_vals, dim=-1)
    if 0.0 < float(top_p) < 1.0 and probs.numel() > 1:
        cum_probs = torch.cumsum(probs, dim=-1)
        keep = (cum_probs - probs) <= float(top_p)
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
    patch_size: int = 8
    n_groups: int = 4
    group_units: int | tuple[int, ...] = 256
    rec_rank: int = 32
    fast_key_dim: int = 32
    fast_val_dim: int = 32
    fast_radius: float = 4.0
    fp1_chunk_patches: int = 16
    psi_rank: int = 16
    tau_min: float = 0.5
    tau_max: float = 128.0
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
        patch_size=8,
        n_groups=4,
        group_units=96,
        rec_rank=16,
        fast_key_dim=16,
        fast_val_dim=16,
        fast_radius=4.0,
        fp1_chunk_patches=8,
        psi_rank=8,
        max_seq_bytes=256,
    ),
    "native_byte_small": NativeBackboneConfig(
        d_model=256,
        byte_emb_dim=64,
        patch_size=8,
        n_groups=4,
        group_units=384,
        rec_rank=32,
        fast_key_dim=32,
        fast_val_dim=32,
        fast_radius=4.0,
        fp1_chunk_patches=16,
        psi_rank=16,
        max_seq_bytes=512,
    ),
    "native_byte_mid": NativeBackboneConfig(
        d_model=384,
        byte_emb_dim=64,
        patch_size=8,
        n_groups=4,
        group_units=768,
        rec_rank=48,
        fast_key_dim=32,
        fast_val_dim=32,
        fast_radius=4.0,
        fp1_chunk_patches=16,
        psi_rank=24,
        max_seq_bytes=512,
    ),
}


@dataclass
class NativeSubjectState:
    """Persistent cross-window / cross-session state (H, z, a, F, residual)."""

    h_states: list[torch.Tensor]
    unit_z: list[torch.Tensor]
    unit_a: list[torch.Tensor]
    fast_memories: list[torch.Tensor]
    residual_h: list[torch.Tensor]
    residual_z: list[torch.Tensor]
    residual_a: list[torch.Tensor]

    def detach(self) -> NativeSubjectState:
        return NativeSubjectState(
            h_states=[t.detach() for t in self.h_states],
            unit_z=[t.detach() for t in self.unit_z],
            unit_a=[t.detach() for t in self.unit_a],
            fast_memories=[t.detach() for t in self.fast_memories],
            residual_h=[t.detach() for t in self.residual_h],
            residual_z=[t.detach() for t in self.residual_z],
            residual_a=[t.detach() for t in self.residual_a],
        )

    def to_dict(self) -> dict[str, list[torch.Tensor]]:
        """Serialize state to plain CPU tensor lists safe for `torch.load(..., weights_only=True)`."""
        return {
            "h_states": [t.detach().cpu().clone() for t in self.h_states],
            "unit_z": [t.detach().cpu().clone() for t in self.unit_z],
            "unit_a": [t.detach().cpu().clone() for t in self.unit_a],
            "fast_memories": [t.detach().cpu().clone() for t in self.fast_memories],
            "residual_h": [t.detach().cpu().clone() for t in self.residual_h],
            "residual_z": [t.detach().cpu().clone() for t in self.residual_z],
            "residual_a": [t.detach().cpu().clone() for t in self.residual_a],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, list[torch.Tensor]],
        device: torch.device | None = None,
    ) -> NativeSubjectState:
        def _move(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [x.to(device=device).clone() if device is not None else x.clone() for x in xs]

        return cls(
            h_states=_move(list(data["h_states"])),
            unit_z=_move(list(data["unit_z"])),
            unit_a=_move(list(data["unit_a"])),
            fast_memories=_move(list(data["fast_memories"])),
            residual_h=_move(list(data.get("residual_h", []))),
            residual_z=_move(list(data.get("residual_z", []))),
            residual_a=_move(list(data.get("residual_a", []))),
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

    def compress_patches(self, a_byte: torch.Tensor) -> torch.Tensor:
        """Compress `(B, T, D)` causal byte features into `(B, P, D)` position-aware patches."""
        bsz, seq_len, d_dim = a_byte.shape
        rem = seq_len % self.patch_size
        padded = F.pad(a_byte, (0, 0, 0, self.patch_size - rem)) if rem != 0 else a_byte
        n_patches = padded.shape[1] // self.patch_size
        pos_w = self.patch_pos_weight.to(dtype=a_byte.dtype).view(1, 1, self.patch_size, d_dim)
        weighted = (padded.view(bsz, n_patches, self.patch_size, d_dim) * pos_w).mean(dim=2)
        return cast(torch.Tensor, weighted + self.patch_proj(F.silu(weighted)))

    def forward_last_byte(self, tail_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact `a_byte[:, -1, :]` in O(1) using at most the last 15 causal bytes."""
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

    def forward(self, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return strictly causal per-byte features `(B, T, D)` and patch embeddings `(B, P, D)`."""
        x = self._embed_symbols(byte_ids).transpose(1, 2)  # (B, E, T)
        h1 = F.silu(self.conv1(F.pad(x, (2, 0))))
        h2 = h1 + F.silu(self.conv2(F.pad(self._chan_scale_floor_norm(h1), (4, 0))))
        h3 = h2 + F.silu(self.conv3(F.pad(self._chan_scale_floor_norm(h2), (8, 0))))
        a_byte = h3.transpose(1, 2)  # (B, T, D)
        e_patch = self.compress_patches(a_byte)
        return a_byte, e_patch


class StatefulNeuralGroup(nn.Module):
    """Band-locked heterogeneous neural group with selective leak, O(U*R) recurrence & FP1."""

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
        use_fast_memory: bool = True,
        *,
        is_residual: bool = False,
    ) -> None:
        super().__init__()
        self.group_idx = int(group_idx)
        self.d_model = int(d_model)
        self.n_units = int(n_units)
        self.rec_rank = int(rec_rank)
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

        in_dim = 4 * self.d_model  # [N(H_g), e_patch, m_g, r_F]
        self.w_slow = nn.Linear(in_dim, self.d_model, bias=False)
        nn.init.normal_(self.w_slow.weight, std=0.02)

        # Input-conditioned selective leak gate around group band anchor tau_g
        self.ell_proj = nn.Linear(in_dim, self.d_model, bias=False)
        nn.init.normal_(self.ell_proj.weight, std=0.01)

        self.psi_u = nn.Parameter(torch.zeros(self.d_model, self.psi_rank))
        self.psi_v = nn.Parameter(torch.randn(in_dim, self.psi_rank) * 0.02)

        # Factorized O(U*R) stateful neural units (smooth non-dead-zone c/eta/b)
        self.unit_r = nn.Parameter(torch.randn(self.n_units, in_dim) * (0.5 / math.sqrt(in_dim)))
        self.unit_p = nn.Parameter(
            torch.randn(self.d_model, self.n_units) * (0.5 / math.sqrt(max(1, self.n_units)))
        )
        self.unit_w_in = nn.Parameter(torch.zeros(self.n_units, self.rec_rank))
        self.unit_w_out = nn.Parameter(
            torch.randn(self.rec_rank, self.n_units) * (0.5 / math.sqrt(max(1, self.n_units)))
        )
        self.unit_c_logit = nn.Parameter(torch.zeros(self.n_units))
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

        # FP1 KKT Fast Memory projections + normalized readout gain (fan-in scaled for active ball)
        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        self.fast_q = nn.Linear(self.d_model, self.fast_key_dim, bias=False)
        self.fast_k = nn.Linear(self.d_model, self.fast_key_dim, bias=False)
        self.fast_v = nn.Linear(self.d_model, self.fast_val_dim, bias=False)
        self.fast_read_out = nn.Linear(self.fast_val_dim, self.d_model, bias=False)
        self.fast_read_gain = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.fast_alpha = nn.Linear(self.d_model, self.fast_key_dim, bias=True)
        self.fast_gain = nn.Linear(self.d_model, 1, bias=True)
        self.fast_chi = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.fast_q.weight, std=2.0 * inv_sqrt_d)
        nn.init.normal_(self.fast_k.weight, std=2.0 * inv_sqrt_d)
        nn.init.normal_(self.fast_v.weight, std=2.0 * inv_sqrt_d)
        nn.init.normal_(self.fast_read_out.weight, std=1.0 / math.sqrt(max(1, self.fast_val_dim)))
        nn.init.constant_(self.fast_alpha.bias, 1.5)
        nn.init.constant_(self.fast_chi.bias, 0.0)

        if self.is_residual:
            # CORE_ALG §11.3: zero incoming mapping for residual group at birth
            self.w_slow.weight.data.zero_()
            self.ell_proj.weight.data.zero_()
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
        c = (0.999 * torch.sigmoid(self.unit_c_logit)).to(dtype=dtype)
        eta = (1e-4 + (1.0 - 1e-4) * torch.sigmoid(self.unit_eta_logit)).to(dtype=dtype)
        b = (2.0 * torch.sigmoid(self.unit_b_raw)).to(dtype=dtype)
        return c, eta, b

    def prepare_tick_tensors(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Hoist invariant masks, smooth gates, splits, and dtype casts once outside the tick loop."""
        d = self.d_model
        alive = self.alive_mask(dtype)
        c, eta, b = self.unit_coefficients(dtype)
        w_in_dt = self.unit_w_in.to(dtype=dtype)
        w_out_dt = self.unit_w_out.to(dtype=dtype)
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
            "c": c,
            "eta": eta,
            "b": b,
            "w_in_dt": w_in_dt,
            "w_out_dt": w_out_dt,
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
        e_ws: torch.Tensor,
        e_ep: torch.Tensor,
        e_pv: torch.Tensor,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor,
        cache: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact v3 tick using pre-hoisted weights & pre-projected patch input."""
        alive = cache["alive"]
        c = cache["c"]
        eta = cache["eta"]
        b = cache["b"]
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

    def read_fast(self, h_prev: torch.Tensor, f_prev: torch.Tensor) -> torch.Tensor:
        if not self.use_fast_memory:
            return torch.zeros_like(h_prev)
        q = smooth_unit_ball(self.fast_q(h_prev))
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
        """Exact synchronous v3 tick (reference path)."""
        dt = x_g.dtype
        alive = self.alive_mask(dt)
        c, eta, b = self.unit_coefficients(dt)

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
        with torch.amp.autocast("cpu", enabled=False):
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
        with torch.amp.autocast("cpu", enabled=False):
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


class TaijiNativeCognitiveBackbone(nn.Module):
    """态极 Native Byte-Group Cognitive Backbone v3 (Zero Transformer, Zero BPE)."""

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
                    use_fast_memory=cfg.use_fast_memory,
                )
            )
        self.groups = nn.ModuleList(groups_list)
        self.residual_groups = nn.ModuleList()

        # Per-group readout projections + dynamic input/state-conditioned softmax router
        inv_sqrt_d = 1.0 / math.sqrt(cfg.d_model)
        self.group_read_projs = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_model, bias=False) for _ in range(cfg.n_groups)]
        )
        for p_lin in self.group_read_projs:
            nn.init.normal_(cast(nn.Linear, p_lin).weight, std=inv_sqrt_d)
        self.group_router = nn.Linear(2 * cfg.d_model, max(1, cfg.n_groups), bias=True)
        nn.init.normal_(self.group_router.weight, std=0.02)
        nn.init.zeros_(self.group_router.bias)

        # Patch-rate SwiGLU compositional reasoning block
        ffn_dim = 2 * cfg.d_model
        self.patch_ffn_gate = nn.Linear(cfg.d_model, ffn_dim, bias=False)
        self.patch_ffn_up = nn.Linear(cfg.d_model, ffn_dim, bias=False)
        self.patch_ffn_down = nn.Linear(ffn_dim, cfg.d_model, bias=False)
        nn.init.normal_(self.patch_ffn_gate.weight, std=inv_sqrt_d)
        nn.init.normal_(self.patch_ffn_up.weight, std=inv_sqrt_d)
        nn.init.normal_(self.patch_ffn_down.weight, std=0.5 / math.sqrt(ffn_dim))

        # Intra-patch offset-aware first-order + multiplicative SwiGLU byte decoder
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
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=float(lr),
            betas=betas,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> NativeSubjectState:
        dev = device or self.encoder.byte_emb.weight.device
        dt = dtype or self.encoder.byte_emb.weight.dtype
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
        )

    def _compute_patch_readout(
        self,
        h_stack: torch.Tensor,
        e_patch: torch.Tensor,
        res_accum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route heterogeneous group states `(G, B, P, D)` + SwiGLU patch reasoning -> `(B, P, D)`."""
        n_groups, bsz, n_patches, d_dim = h_stack.shape
        dt = h_stack.dtype
        gr_t = torch.stack(
            [cast(nn.Linear, p).weight.to(dtype=dt).t() for p in self.group_read_projs], dim=0
        )
        h_proj = torch.bmm(h_stack.reshape(n_groups, bsz * n_patches, d_dim), gr_t).view(
            n_groups, bsz, n_patches, d_dim
        )
        route_in = torch.cat(
            [scale_floor_norm(h_stack.mean(dim=0)), scale_floor_norm(e_patch)], dim=-1
        )
        w_route = torch.softmax(self.group_router(route_in), dim=-1)  # (B, P, G)
        z_raw = torch.einsum("bpg,gbpd->bpd", w_route, h_proj)
        if res_accum is not None:
            z_raw = z_raw + res_accum
        z_norm = scale_floor_norm(z_raw)
        ffn_out = self.patch_ffn_down(
            F.silu(self.patch_ffn_gate(z_norm)) * self.patch_ffn_up(z_norm)
        )
        return cast(torch.Tensor, z_raw + ffn_out)

    def _decode_bytes(
        self,
        a_byte: torch.Tensor,
        z_per_byte: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse causal byte features `(B, T, D)` with patch context `(B, T, D)` (1st-order + SwiGLU)."""
        off_emb = self.patch_offset_emb[offsets].to(dtype=a_byte.dtype).unsqueeze(0)
        ctx = z_per_byte + off_emb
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

    def _advance_patches(
        self,
        e_patch: torch.Tensor,
        state: NativeSubjectState,
        *,
        p_allowed: float = 1.0,
        use_batched_fast_path: bool = True,
        _credit_trace: dict[str, list[torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, NativeSubjectState]:
        """Advance persistent neural groups across `e_patch: (B, P, D)` with intra-window FP1."""
        bsz, n_patches, d_dim = e_patch.shape
        dt = e_patch.dtype
        dev = e_patch.device

        h_cur = [h.to(dtype=dt) for h in state.h_states]
        z_cur = [z.to(dtype=dt) for z in state.unit_z]
        a_cur = [a.to(dtype=dt) for a in state.unit_a]
        f_cur = list(state.fast_memories)
        rh_cur = [h.to(dtype=dt) for h in state.residual_h]
        rz_cur = [z.to(dtype=dt) for z in state.residual_z]
        ra_cur = [a.to(dtype=dt) for a in state.residual_a]

        scale = 1.0 / math.sqrt(d_dim)
        groups_typed = [cast(StatefulNeuralGroup, g) for g in self.groups]
        seg_len = max(1, int(self.cfg.fp1_chunk_patches))
        can_batch_groups = (
            use_batched_fast_path
            and len(groups_typed) > 0
            and min(g.n_units for g in groups_typed) > 0
            and min(g.rec_rank for g in groups_typed) > 0
            and min(g.psi_rank for g in groups_typed) > 0
            and len({g.use_fast_memory for g in groups_typed}) == 1
        )

        if can_batch_groups:
            n_groups = len(groups_typed)
            max_units = max(g.n_units for g in groups_typed)
            uniform_units = all(g.n_units == max_units for g in groups_typed)
            max_rec_rank = max(g.rec_rank for g in groups_typed)
            max_psi_rank = max(g.psi_rank for g in groups_typed)
            caches = [g.prepare_tick_tensors(dt) for g in groups_typed]

            H = torch.stack(h_cur, dim=0)  # (G, B, D)
            Z = torch.stack([_pad_last(z, max_units) for z in z_cur], dim=0)  # (G, B, U_max)
            A = torch.stack([_pad_last(a, max_units) for a in a_cur], dim=0)  # (G, B, U_max)

            ALIVE = torch.stack(
                [_pad_last(c["alive"], max_units) for c in caches], dim=0
            ).unsqueeze(1)
            C_mem = torch.stack([_pad_last(c["c"], max_units) for c in caches], dim=0).unsqueeze(1)
            ETA = torch.stack([_pad_last(c["eta"], max_units) for c in caches], dim=0).unsqueeze(1)
            B_ad = torch.stack([_pad_last(c["b"], max_units) for c in caches], dim=0).unsqueeze(1)
            ELL_BIAS = torch.stack([c["ell_bias"] for c in caches], dim=0).view(n_groups, 1, 1)

            W_out_T = torch.stack(
                [_pad_rect(c["w_out_dt"].t(), max_units, max_rec_rank) for c in caches], dim=0
            )
            W_in_T = torch.stack(
                [_pad_rect(c["w_in_dt"].t(), max_rec_rank, max_units) for c in caches], dim=0
            )
            R_dyn_T = torch.stack([_pad_last(c["r_dyn"].t(), max_units) for c in caches], dim=0)
            R_e_T = torch.stack([_pad_last(c["r_e"].t(), max_units) for c in caches], dim=0)
            P_T = torch.stack([_pad_first(c["p_dt"].t(), max_units) for c in caches], dim=0)
            WS_dyn_T = torch.stack([c["ws_dyn"].t() for c in caches], dim=0)
            WS_e_T = torch.stack([c["ws_e"].t() for c in caches], dim=0)
            EP_dyn_T = torch.stack([c["ep_dyn"].t() for c in caches], dim=0)
            EP_e_T = torch.stack([c["ep_e"].t() for c in caches], dim=0)
            PV_dyn = torch.stack([_pad_last(c["pv_dyn"], max_psi_rank) for c in caches], dim=0)
            PV_e = torch.stack([_pad_last(c["pv_e"], max_psi_rank) for c in caches], dim=0)
            PU_T = torch.stack([_pad_first(c["pu_dt"].t(), max_psi_rank) for c in caches], dim=0)

            MQ_T = torch.stack([g.msg_q.weight.to(dtype=dt).t() for g in groups_typed], dim=0)
            MK_T = torch.stack([g.msg_k.weight.to(dtype=dt).t() for g in groups_typed], dim=0)
            MV_T = torch.stack([g.msg_v.weight.to(dtype=dt).t() for g in groups_typed], dim=0)
            hollow_mask = (
                torch.eye(n_groups, dtype=torch.bool, device=dev).unsqueeze(1)
                if n_groups > 1
                else None
            )

            use_fast = groups_typed[0].use_fast_memory
            if use_fast:
                FQ_T = torch.stack([g.fast_q.weight.to(dtype=dt).t() for g in groups_typed], dim=0)
                FRO_T = torch.stack(
                    [g.fast_read_out.weight.to(dtype=dt).t() for g in groups_typed], dim=0
                )
                FR_GAIN = torch.stack(
                    [g.fast_read_gain.to(dtype=dt) for g in groups_typed], dim=0
                ).view(n_groups, 1, 1)

            # Pre-project patch embeddings across all groups & ticks once
            e_flat = e_patch.reshape(1, bsz * n_patches, d_dim).expand(n_groups, -1, -1)
            E_r = torch.bmm(e_flat, R_e_T).view(n_groups, bsz, n_patches, -1)
            E_ws = torch.bmm(e_flat, WS_e_T).view(n_groups, bsz, n_patches, d_dim)
            E_ep = torch.bmm(e_flat, EP_e_T).view(n_groups, bsz, n_patches, d_dim)
            E_pv = torch.bmm(e_flat, PV_e).view(n_groups, bsz, n_patches, -1)

            h_hist: list[torch.Tensor] = []
            for seg_start in range(0, n_patches, seg_len):
                seg_end = min(n_patches, seg_start + seg_len)
                if use_fast:
                    F_mem = torch.stack([f.to(dtype=dt) for f in f_cur], dim=0)
                for p_idx in range(seg_start, seg_end):
                    Q = torch.bmm(H, MQ_T)
                    K = torch.bmm(H, MK_T)
                    V = torch.bmm(H, MV_T)
                    scores = torch.einsum("gbd,kbd->gbk", Q, K) * scale
                    if hollow_mask is not None:
                        scores = scores.masked_fill(hollow_mask, -torch.inf)
                    attn = torch.softmax(scores, dim=-1)
                    M = torch.einsum("gbk,kbd->gbd", attn, V)
                    if use_fast:
                        q_f = smooth_unit_ball(torch.bmm(H, FQ_T))
                        v_f = torch.einsum("gbkv,gbk->gbv", F_mem, q_f)
                        R_f = fast_read_norm(torch.bmm(v_f, FRO_T)) * FR_GAIN
                    else:
                        R_f = torch.zeros_like(H)
                    X_dyn = torch.cat([scale_floor_norm(H), M, R_f], dim=-1)
                    Z_alive = Z * ALIVE
                    Z_lat = torch.bmm(Z_alive, W_out_T)
                    V_rec = torch.bmm(Z_lat, W_in_T)
                    V_in = torch.bmm(X_dyn, R_dyn_T) + E_r[:, :, p_idx, :] + V_rec - B_ad * A
                    Z = (C_mem * Z + (1.0 - C_mem) * torch.tanh(V_in)) * ALIVE
                    A = ((1.0 - ETA) * A + ETA * Z) * ALIVE
                    PSI_out = torch.bmm(torch.bmm(X_dyn, PV_dyn) + E_pv[:, :, p_idx, :], PU_T)
                    UNIT_out = torch.bmm(Z * ALIVE, P_T)
                    PRE = torch.bmm(X_dyn, WS_dyn_T) + E_ws[:, :, p_idx, :] + PSI_out + UNIT_out
                    if _credit_trace is not None:
                        e_t_exp = e_patch[:, p_idx, :].unsqueeze(0).expand(n_groups, -1, -1)
                        x_full = torch.cat(
                            [X_dyn[:, :, :d_dim], e_t_exp, X_dyn[:, :, d_dim:]], dim=-1
                        )
                        _credit_trace["x_hist"].append(x_full.detach())
                        if not PRE.requires_grad:
                            PRE = PRE.requires_grad_(True)
                        _credit_trace["pre_hist"].append(PRE)
                    ELL = torch.sigmoid(
                        ELL_BIAS + torch.bmm(X_dyn, EP_dyn_T) + E_ep[:, :, p_idx, :]
                    )
                    H = (1.0 - ELL) * H + ELL * torch.tanh(PRE)
                    h_hist.append(H)
                if use_fast and p_allowed > 0.0:
                    seg_h = torch.stack(h_hist[seg_start:seg_end], dim=2)
                    f_cur = [
                        grp.write_fast_fp1(f_cur[i], seg_h[i], p_allowed=p_allowed)
                        for i, grp in enumerate(groups_typed)
                    ]

            H_stack = torch.stack(h_hist, dim=2)  # (G, B, P, D)
            h_cur = list(H.unbind(0))
            if uniform_units:
                z_cur = list(Z.unbind(0))
                a_cur = list(A.unbind(0))
            else:
                z_cur = [
                    z_g[:, : g.n_units] for z_g, g in zip(Z.unbind(0), groups_typed, strict=True)
                ]
                a_cur = [
                    a_g[:, : g.n_units] for a_g, g in zip(A.unbind(0), groups_typed, strict=True)
                ]

            res_accum: torch.Tensor | None = None
            if self.residual_groups:
                res_accum = torch.zeros((bsz, n_patches, d_dim), device=dev, dtype=dt)
                for r_i, r_grp_m in enumerate(self.residual_groups):
                    r_grp = cast(StatefulNeuralGroup, r_grp_m)
                    rcache = r_grp.prepare_tick_tensors(dt)
                    r_e_r = F.linear(e_patch, rcache["r_e"])
                    r_e_ws = F.linear(e_patch, rcache["ws_e"])
                    r_e_ep = F.linear(e_patch, rcache["ep_e"])
                    r_e_pv = e_patch @ rcache["pv_e"]
                    zero_2d = torch.zeros((bsz, 2 * d_dim), device=dev, dtype=dt)
                    rh_list: list[torch.Tensor] = []
                    for p_idx in range(n_patches):
                        rx_dyn = torch.cat([scale_floor_norm(rh_cur[r_i]), zero_2d], dim=-1)
                        rh_n, rz_n, ra_n = r_grp.step_tick_cached(
                            rx_dyn,
                            r_e_r[:, p_idx, :],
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
            z_stack = self._compute_patch_readout(H_stack, e_patch, res_accum)
        else:
            n_groups = len(groups_typed)
            h_traces: list[list[torch.Tensor]] = [[] for _ in self.groups]
            res_patches: list[torch.Tensor] = []
            for seg_start in range(0, n_patches, seg_len):
                seg_end = min(n_patches, seg_start + seg_len)
                for p_idx in range(seg_start, seg_end):
                    e_t = e_patch[:, p_idx, :]
                    qs = [g.msg_q(h_cur[i]) for i, g in enumerate(groups_typed)]
                    ks = torch.stack(
                        [g.msg_k(h_cur[i]) for i, g in enumerate(groups_typed)],
                        dim=1,
                    )
                    vs = torch.stack(
                        [g.msg_v(h_cur[i]) for i, g in enumerate(groups_typed)],
                        dim=1,
                    )

                    next_h: list[torch.Tensor] = []
                    next_z: list[torch.Tensor] = []
                    next_a: list[torch.Tensor] = []
                    for i, grp in enumerate(groups_typed):
                        scores = torch.einsum("bd,bgd->bg", qs[i], ks) * scale
                        if n_groups > 1:
                            scores = scores.clone()
                            scores[:, i] = -torch.inf
                        attn = torch.softmax(scores, dim=-1)
                        m_g = torch.einsum("bg,bgd->bd", attn, vs)
                        r_f = grp.read_fast(h_cur[i], f_cur[i])
                        x_g = torch.cat([scale_floor_norm(h_cur[i]), e_t, m_g, r_f], dim=-1)
                        h_n, z_n, a_n = grp.step_tick(x_g, h_cur[i], z_cur[i], a_cur[i])
                        next_h.append(h_n)
                        next_z.append(z_n)
                        next_a.append(a_n)
                        h_traces[i].append(h_n)

                    h_cur, z_cur, a_cur = next_h, next_z, next_a

                    if self.residual_groups:
                        res_step = torch.zeros((bsz, d_dim), device=dev, dtype=dt)
                        zero_msg = torch.zeros_like(res_step)
                        for r_i, r_grp_m in enumerate(self.residual_groups):
                            r_grp = cast(StatefulNeuralGroup, r_grp_m)
                            rx_g = torch.cat(
                                [scale_floor_norm(rh_cur[r_i]), e_t, zero_msg, zero_msg], dim=-1
                            )
                            rh_n, rz_n, ra_n = r_grp.step_tick(
                                rx_g, rh_cur[r_i], rz_cur[r_i], ra_cur[r_i]
                            )
                            rh_cur[r_i], rz_cur[r_i], ra_cur[r_i] = rh_n, rz_n, ra_n
                            res_step = res_step + rh_n
                        res_patches.append(res_step)

                if p_allowed > 0.0:
                    f_cur = [
                        grp.write_fast_fp1(
                            f_cur[i],
                            torch.stack(h_traces[i][seg_start:seg_end], dim=1),
                            p_allowed=p_allowed,
                        )
                        for i, grp in enumerate(groups_typed)
                    ]

            H_stack = torch.stack([torch.stack(tr, dim=1) for tr in h_traces], dim=0)
            res_accum_ref = torch.stack(res_patches, dim=1) if res_patches else None
            z_stack = self._compute_patch_readout(H_stack, e_patch, res_accum_ref)

        next_state = NativeSubjectState(
            h_states=h_cur,
            unit_z=z_cur,
            unit_a=a_cur,
            fast_memories=f_cur,
            residual_h=rh_cur,
            residual_z=rz_cur,
            residual_a=ra_cur,
        )
        return z_stack, next_state

    def forward(
        self,
        byte_ids: torch.Tensor,
        state: NativeSubjectState | None = None,
        labels: torch.Tensor | None = None,
        p_allowed: float = 1.0,
        use_batched_fast_path: bool = True,
        _credit_trace: dict[str, list[torch.Tensor]] | None = None,
        _aux_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, NativeSubjectState]:
        bsz, seq_len = byte_ids.shape
        a_byte, e_patch = self.encoder(byte_ids)
        dt = a_byte.dtype
        if state is None:
            state = self.init_state(bsz, device=byte_ids.device, dtype=dt)

        z_stack, next_state = self._advance_patches(
            e_patch,
            state,
            p_allowed=p_allowed,
            use_batched_fast_path=use_batched_fast_path,
            _credit_trace=_credit_trace,
        )

        # Strictly causal byte readout: byte t in patch p uses z_{p-1} (0 for p=0) + offset r + a_byte[:, t]
        z_shifted = F.pad(z_stack[:, :-1, :], (0, 0, 1, 0))  # (B, P, D), strictly causal!
        z_per_byte = z_shifted.repeat_interleave(self.cfg.patch_size, dim=1)[:, :seq_len, :]
        offsets = torch.arange(seq_len, device=byte_ids.device) % self.cfg.patch_size
        logits, h_out = self._decode_bytes(a_byte, z_per_byte, offsets)
        if _aux_out is not None:
            _aux_out["h_dec"] = h_out
            _aux_out["h_mean_per_byte"] = h_out

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, OUT_VOCAB), labels.reshape(-1), ignore_index=PAD_BYTE
            )

        return logits, loss, next_state

    def _prefill_streaming_rollout(self, raw: list[int], state: NativeSubjectState | None) -> tuple[
        NativeSubjectState,
        torch.Tensor,
        list[torch.Tensor],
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
            e_done = self.encoder.compress_patches(a_prefill[:, : n_full * p_sz, :])
            z_done, run_state = self._advance_patches(e_done, run_state, p_allowed=0.0)
            z_ctx = z_done[:, -1:, :]
        else:
            z_ctx = torch.zeros((1, 1, self.cfg.d_model), device=dev, dtype=dt)

        patch_buf = [a_prefill[:, idx : idx + 1, :] for idx in range(n_full * p_sz, seq_len)]
        tail_buf = list(raw)
        return run_state, z_ctx, patch_buf, tail_buf

    def _advance_streaming_byte(
        self,
        sym: int,
        run_state: NativeSubjectState,
        z_ctx: torch.Tensor,
        patch_buf: list[torch.Tensor],
        tail_buf: list[int],
    ) -> tuple[NativeSubjectState, torch.Tensor]:
        """Advance streaming buffers by 1 byte, stepping recurrent groups iff a patch completes."""
        dev = self.encoder.byte_emb.weight.device
        p_sz = self.cfg.patch_size
        if len(patch_buf) == p_sz:
            e_one = self.encoder.compress_patches(torch.cat(patch_buf, dim=1))
            z_ctx, run_state = self._advance_patches(e_one, run_state, p_allowed=0.0)
            patch_buf.clear()

        tail_buf.append(sym)
        rf = self.encoder.CONV_RECEPTIVE_FIELD
        tail_slice = tail_buf if len(tail_buf) < rf else tail_buf[-rf:]
        a_next = self.encoder.forward_last_byte(
            torch.tensor([tail_slice], dtype=torch.long, device=dev)
        ).unsqueeze(1)
        patch_buf.append(a_next)
        return run_state, z_ctx

    @torch.no_grad()
    def generate_utf8(
        self,
        prompt: str,
        max_new_bytes: int = 64,
        state: NativeSubjectState | None = None,
        temperature: float = 0.8,
        top_k: int = 32,
        top_p: float = 0.9,
    ) -> tuple[str, NativeSubjectState]:
        """Autoregressively generate strictly valid UTF-8 bytes in O(1)/byte streaming mode."""
        self.eval()
        dev = self.encoder.byte_emb.weight.device
        raw = list(prompt.encode("utf-8"))
        if not raw:
            raw = [BOS_BYTE]
        raw = raw[-self.cfg.max_seq_bytes :]

        run_state, z_ctx, patch_buf, tail_buf = self._prefill_streaming_rollout(raw, state)
        p_sz = self.cfg.patch_size
        generated: list[int] = []
        remaining, lead = 0, 0
        for step in range(max_new_bytes):
            budget = max_new_bytes - step
            mask = utf8_mask(remaining, lead, budget, device=dev)
            offset_t = torch.tensor([(len(tail_buf) - 1) % p_sz], dtype=torch.long, device=dev)
            logits_step, _ = self._decode_bytes(patch_buf[-1], z_ctx, offset_t)
            sym = _sample_legal_byte(
                logits_step[0, 0, :],
                mask,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            if sym == EOS_BYTE:
                break
            generated.append(sym)
            remaining, lead = advance_utf8(remaining, lead, sym)
            run_state, z_ctx = self._advance_streaming_byte(
                sym, run_state, z_ctx, patch_buf, tail_buf
            )

        e_rem = self.encoder.compress_patches(torch.cat(patch_buf, dim=1))
        _, final_state = self._advance_patches(e_rem, run_state, p_allowed=0.0)
        text = bytes(generated).decode("utf-8")
        return text, final_state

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
    ) -> tuple[str, NativeSubjectState, dict[str, Any]]:
        """Autoregressively generate valid UTF-8 in O(1)/byte streaming mode with U2 §7 copy head."""
        self.eval()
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

        run_state, z_ctx, patch_buf, tail_buf = self._prefill_streaming_rollout(raw, state)
        p_sz = self.cfg.patch_size
        generated: list[int] = []
        remaining, lead = 0, 0
        for step in range(max_new_bytes):
            budget = max_new_bytes - step
            mask = utf8_mask(remaining, lead, budget, device=dev)
            offset_t = torch.tensor([(len(tail_buf) - 1) % p_sz], dtype=torch.long, device=dev)
            logits_step, h_out_step = self._decode_bytes(patch_buf[-1], z_ctx, offset_t)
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
            )
            if sym == EOS_BYTE:
                break
            cursor = self.copy_head.step_accept(cursor, em, sym, record_bytes, record_valid)
            generated.append(sym)
            remaining, lead = advance_utf8(remaining, lead, sym)
            run_state, z_ctx = self._advance_streaming_byte(
                sym, run_state, z_ctx, patch_buf, tail_buf
            )

        e_rem = self.encoder.compress_patches(torch.cat(patch_buf, dim=1))
        _, final_state = self._advance_patches(e_rem, run_state, p_allowed=0.0)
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
        logits, _, _ = self(ctx_t.unsqueeze(0), state=state, p_allowed=0.0, _aux_out=aux)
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
            n_groups=len(self.groups),
            group_units=units,
            rec_rank=self.cfg.rec_rank,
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

    def collect_group_credit_matrices(
        self,
        byte_ids: torch.Tensor,
        labels: torch.Tensor,
        state: NativeSubjectState | None = None,
        *,
        p_allowed: float = 0.0,
        noise: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Compute exact SVD credit matrices `C_g = sum delta x^T` per group without polluting `.grad`."""
        groups_typed = [cast(StatefulNeuralGroup, g) for g in self.groups]
        if not groups_typed:
            return []
        d_dim = self.cfg.d_model
        was_training = self.training
        credit_trace: dict[str, list[torch.Tensor]] = {"x_hist": [], "pre_hist": []}
        try:
            self.eval()
            with torch.enable_grad():
                _, loss, _ = self(
                    byte_ids,
                    state=state,
                    labels=labels,
                    p_allowed=p_allowed,
                    use_batched_fast_path=True,
                    _credit_trace=credit_trace,
                )
                pre_hist = credit_trace["pre_hist"]
                x_hist = credit_trace["x_hist"]
                if loss is None or not pre_hist:
                    return []
                grads_pre = torch.autograd.grad(
                    loss,
                    pre_hist,
                    retain_graph=False,
                    allow_unused=True,
                )
        finally:
            if was_training:
                self.train()

        clean_grads = [
            g_t.detach().float() if g_t is not None else torch.zeros_like(p_t, dtype=torch.float32)
            for g_t, p_t in zip(grads_pre, pre_hist, strict=True)
        ]
        deltas_all = torch.stack(clean_grads, dim=2)  # (G, B, P, D)
        inputs_all = torch.stack([x_t.float() for x_t in x_hist], dim=2)  # (G, B, P, 4D)

        results: list[dict[str, Any]] = []
        for g_idx, grp in enumerate(groups_typed):
            deltas_g = deltas_all[g_idx].reshape(-1, d_dim).detach()
            inputs_g = inputs_all[g_idx].reshape(-1, 4 * d_dim).detach()
            if not bool((deltas_g != 0).any()):
                c_mat = torch.zeros((d_dim, 4 * d_dim), device=deltas_g.device, dtype=torch.float32)
            else:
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

        new_c = torch.zeros(new_n, device=dev, dtype=dt)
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
        self, freeze_mature_slow: bool = True
    ) -> dict[str, int]:
        """Zero gradients on mature unit params (r, p, w_in/out[mature], c, eta, b) & w_slow."""
        masked_units = 0
        masked_slow = 0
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
                if g.unit_c_logit.grad is not None:
                    g.unit_c_logit.grad[mature] = 0.0
                if g.unit_eta_logit.grad is not None:
                    g.unit_eta_logit.grad[mature] = 0.0
                if g.unit_b_raw.grad is not None:
                    g.unit_b_raw.grad[mature] = 0.0
            if freeze_mature_slow:
                if g.w_slow.weight.grad is not None:
                    g.w_slow.weight.grad.zero_()
                if g.ell_proj.weight.grad is not None:
                    g.ell_proj.weight.grad.zero_()
                masked_slow += 1
        return {"masked_units": masked_units, "masked_slow_groups": masked_slow}

    def topology_summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "non_transformer": True,
            "input_encoding": "raw_utf8_bytes_259",
            "params": self.count_parameters(),
            "d_model": self.cfg.d_model,
            "n_groups": len(self.groups),
            "n_residual_groups": len(self.residual_groups),
            "group_units": [cast(StatefulNeuralGroup, g).n_units for g in self.groups],
            "rec_rank": self.cfg.rec_rank,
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
