"""Taiji Native Event Neural Graph v5 (`taiji-native-event-graph-v5`).

Formal implementation of the five-operator core specified in:
  plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md (§41)

Operators:
  1. `op_flow`          — Continuous external-time analytical relaxation with frozen anchors.
  2. `op_evidence_edit` — Revocable ridge-regression sufficient statistics `(A_j, B_j)` + support sets.
  3. `op_event_jump`    — Synchronous cross-group observation jump (`dt`-independent gate `ell_g`).
  4. `op_work_step`     — Goal-conditioned GRU working state `W` isolated from persistent `H/Z/A/M_E`.
  5. `op_option_step`   — Conditioned 11-option policy `pi(o|s)`, termination `beta_o(s)`, SMDP credit.

Plus:
  - Native UTF-8 text organ (`V5ByteTextOrgan`) with optional `v4` byte-organ warmstart.
  - Ensemble world prediction (`L=3`) & isolated bounded `imagine_rollout`.
  - Independent expression state `D` (`decode_next_byte_logits`).
  - §41.11 double-neutral unit growth (`M_z_new == 0`) & additive residual group growth.
  - Exact capsule / subject serialization and Stage-1 annealed `v4 -> v5` language-only distillation.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "taiji-native-event-graph-v5"

V5_OPTION_KINDS: tuple[str, ...] = (
    "read_memory",
    "think",
    "imagine",
    "verify",
    "act",
    "speak",
    "consolidate",
    "grow",
    "prune",
    "rest",
    "wait",
)


def scale_floor_norm(x: torch.Tensor, floor: float = 1e-3) -> torch.Tensor:
    """RMS normalization with a strict positive floor to prevent zero-division."""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + floor * floor)
    return x / rms


def bound_vec(x: torch.Tensor) -> torch.Tensor:
    """§41.5 bounded vector map: B(x) = x / sqrt(1 + ||x||^2)."""
    return x / torch.sqrt(1.0 + x.pow(2).sum(dim=-1, keepdim=True))


@dataclass(frozen=True)
class V5GraphConfig:
    """Configuration for `TaijiEventGraphV5` (§41.2)."""

    n_groups: int = 4
    d_model: int = 128
    u_per_group: int = 64
    rec_rank: int = 16
    n_evidence_heads: int = 3
    mem_k: int = 32
    mem_v: int = 32
    p_drives: int = 5
    n_options: int = len(V5_OPTION_KINDS)
    work_buffer_cap: int = 64
    max_imagine_steps: int = 4
    n_world_heads: int = 3
    vocab_size: int = 259
    byte_emb_dim: int = 64
    patch_size: int = 4
    taus: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    deltas: tuple[float, ...] = (0.0, 0.05, 0.5)
    lambda_min: float = 1e-2
    gamma_min: float = 1e-4
    gamma_max: float = 20.0
    max_support_sets: int = 4
    max_contributions: int = 2048
    max_weight_mass: float = 1e4
    world_time_unit_s: float = 1.0
    risk_horizon_s: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["taus"] = list(self.taus)
        d["deltas"] = list(self.deltas)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V5GraphConfig:
        raw = dict(data)
        raw["taus"] = tuple(float(v) for v in raw.get("taus", (0.1, 1.0, 10.0, 100.0)))
        raw["deltas"] = tuple(float(v) for v in raw.get("deltas", (0.0, 0.05, 0.5)))
        return cls(**raw)


V5_PRESETS: dict[str, V5GraphConfig] = {
    "v5_ref_small": V5GraphConfig(),
    "v5_base": V5GraphConfig(
        n_groups=4,
        d_model=256,
        u_per_group=160,
        rec_rank=32,
        n_evidence_heads=3,
        mem_k=48,
        mem_v=48,
        deltas=(0.0, 0.05, 0.5),
    ),
    "v5_mid": V5GraphConfig(
        n_groups=4,
        d_model=384,
        u_per_group=256,
        rec_rank=48,
        n_evidence_heads=4,
        mem_k=64,
        mem_v=64,
        deltas=(0.0, 0.01, 0.1, 0.5),
    ),
}


@dataclass
class V5EvidenceContribution:
    """Single traceable record contribution to ridge statistics `(A_j, B_j)`."""

    record_id: str
    revision: int
    source_kind: str
    enc_rev: int
    head_id: int
    k: torch.Tensor
    v: torch.Tensor
    w: float
    t_i: float
    dependencies: tuple[str, ...] = ()
    active: bool = True
    access_scope: str = "public"
    origin_source_id: str = ""
    superseded_by: str = ""
    raw_vec: torch.Tensor | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "revision": int(self.revision),
            "source_kind": self.source_kind,
            "enc_rev": int(self.enc_rev),
            "head_id": int(self.head_id),
            "k": self.k.detach().cpu(),
            "v": self.v.detach().cpu(),
            "w": float(self.w),
            "t_i": float(self.t_i),
            "dependencies": list(self.dependencies),
            "active": bool(self.active),
            "access_scope": self.access_scope,
            "origin_source_id": self.origin_source_id,
            "superseded_by": self.superseded_by,
            "raw_vec": None if self.raw_vec is None else self.raw_vec.detach().cpu(),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V5EvidenceContribution:
        raw_t = data.get("raw_vec")
        return cls(
            record_id=str(data["record_id"]),
            revision=int(data["revision"]),
            source_kind=str(data["source_kind"]),
            enc_rev=int(data["enc_rev"]),
            head_id=int(data["head_id"]),
            k=cast(torch.Tensor, data["k"]).to(device=device, dtype=dtype),
            v=cast(torch.Tensor, data["v"]).to(device=device, dtype=dtype),
            w=float(data["w"]),
            t_i=float(data["t_i"]),
            dependencies=tuple(str(x) for x in data.get("dependencies", ())),
            active=bool(data.get("active", True)),
            access_scope=str(data.get("access_scope", "public")),
            origin_source_id=str(data.get("origin_source_id", "")),
            superseded_by=str(data.get("superseded_by", "")),
            raw_vec=(
                None if raw_t is None else cast(torch.Tensor, raw_t).to(device=device, dtype=dtype)
            ),
        )


@dataclass
class V5ExpressionState:
    """Independent expression plane `D` (§41.2, §41.6)."""

    dec_h: torch.Tensor
    emitted_bytes: list[int] = field(default_factory=list)
    active: bool = False

    def clone_detached(self) -> V5ExpressionState:
        return V5ExpressionState(
            dec_h=self.dec_h.detach().clone(),
            emitted_bytes=list(self.emitted_bytes),
            active=bool(self.active),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dec_h": self.dec_h.detach().cpu(),
            "emitted_bytes": list(self.emitted_bytes),
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V5ExpressionState:
        return cls(
            dec_h=cast(torch.Tensor, data["dec_h"]).to(device=device, dtype=dtype),
            emitted_bytes=[int(b) for b in data.get("emitted_bytes", [])],
            active=bool(data.get("active", False)),
        )


@dataclass
class V5SubjectState:
    """Complete isolated four-plane subject state for `TaijiEventGraphV5` (§41.2)."""

    subject_id: str
    h: list[torch.Tensor]
    z: list[torch.Tensor]
    a: list[torch.Tensor]
    mu_h: list[torch.Tensor]
    mu_z: list[torch.Tensor]
    gamma_h: list[torch.Tensor]
    gamma_z: list[torch.Tensor]
    gamma_a: list[torch.Tensor]
    A: list[torch.Tensor]
    B: list[torch.Tensor]
    w_work: list[torch.Tensor]
    expr_state: V5ExpressionState
    res_h: list[torch.Tensor] = field(default_factory=list)
    obj_slots: torch.Tensor | None = None
    contributions: list[V5EvidenceContribution] = field(default_factory=list)
    work_buffer: list[torch.Tensor] = field(default_factory=list)
    work_buffer_sources: list[tuple[str, ...]] = field(default_factory=list)
    work_buffer_scopes: list[tuple[str, ...]] = field(default_factory=list)
    event_h_history: list[torch.Tensor] = field(default_factory=list)
    event_u_history: list[torch.Tensor] = field(default_factory=list)
    A_by_scope: dict[str, list[torch.Tensor]] = field(default_factory=dict)
    B_by_scope: dict[str, list[torch.Tensor]] = field(default_factory=dict)
    ridge_scales: list[float] = field(default_factory=list)
    last_identity_entropy_norm: float = 0.0
    last_identity_uncertain: bool = False
    exact_revocation_horizon_seq: int = 0
    exact_revocation_guaranteed: bool = True
    evicted_contribution_count: int = 0
    param_unlearning_required: list[str] = field(default_factory=list)
    t_env: float = 0.0
    event_seq: int = 0
    compute_step: int = 0
    enc_rev: int = 1
    seen_event_keys: set[tuple[str, int]] = field(default_factory=set)

    def can_guarantee_exact_revocation(self, min_seq: int = 0) -> bool:
        """#15: Report whether exact unlearning/revocation still holds down to `min_seq`."""
        return bool(
            self.exact_revocation_guaranteed and min_seq >= self.exact_revocation_horizon_seq
        )

    def clone_detached(self) -> V5SubjectState:
        return V5SubjectState(
            subject_id=self.subject_id,
            h=[t.detach().clone() for t in self.h],
            z=[t.detach().clone() for t in self.z],
            a=[t.detach().clone() for t in self.a],
            mu_h=[t.detach().clone() for t in self.mu_h],
            mu_z=[t.detach().clone() for t in self.mu_z],
            gamma_h=[t.detach().clone() for t in self.gamma_h],
            gamma_z=[t.detach().clone() for t in self.gamma_z],
            gamma_a=[t.detach().clone() for t in self.gamma_a],
            A=[t.detach().clone() for t in self.A],
            B=[t.detach().clone() for t in self.B],
            w_work=[t.detach().clone() for t in self.w_work],
            expr_state=self.expr_state.clone_detached(),
            res_h=[t.detach().clone() for t in self.res_h],
            obj_slots=None if self.obj_slots is None else self.obj_slots.detach().clone(),
            contributions=copy.deepcopy(self.contributions),
            work_buffer=[t.detach().clone() for t in self.work_buffer],
            work_buffer_sources=[tuple(s) for s in self.work_buffer_sources],
            work_buffer_scopes=[tuple(s) for s in self.work_buffer_scopes],
            event_h_history=[t.detach().clone() for t in self.event_h_history],
            event_u_history=[t.detach().clone() for t in self.event_u_history],
            A_by_scope={k: [t.detach().clone() for t in xs] for k, xs in self.A_by_scope.items()},
            B_by_scope={k: [t.detach().clone() for t in xs] for k, xs in self.B_by_scope.items()},
            ridge_scales=list(self.ridge_scales),
            last_identity_entropy_norm=float(self.last_identity_entropy_norm),
            last_identity_uncertain=bool(self.last_identity_uncertain),
            exact_revocation_horizon_seq=int(self.exact_revocation_horizon_seq),
            exact_revocation_guaranteed=bool(self.exact_revocation_guaranteed),
            evicted_contribution_count=int(self.evicted_contribution_count),
            param_unlearning_required=list(self.param_unlearning_required),
            t_env=float(self.t_env),
            event_seq=int(self.event_seq),
            compute_step=int(self.compute_step),
            enc_rev=int(self.enc_rev),
            seen_event_keys=set(self.seen_event_keys),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "h": [t.detach().cpu() for t in self.h],
            "z": [t.detach().cpu() for t in self.z],
            "a": [t.detach().cpu() for t in self.a],
            "mu_h": [t.detach().cpu() for t in self.mu_h],
            "mu_z": [t.detach().cpu() for t in self.mu_z],
            "gamma_h": [t.detach().cpu() for t in self.gamma_h],
            "gamma_z": [t.detach().cpu() for t in self.gamma_z],
            "gamma_a": [t.detach().cpu() for t in self.gamma_a],
            "A": [t.detach().cpu() for t in self.A],
            "B": [t.detach().cpu() for t in self.B],
            "w_work": [t.detach().cpu() for t in self.w_work],
            "expr_state": self.expr_state.to_dict(),
            "res_h": [t.detach().cpu() for t in self.res_h],
            "obj_slots": None if self.obj_slots is None else self.obj_slots.detach().cpu(),
            "contributions": [c.to_dict() for c in self.contributions],
            "work_buffer": [t.detach().cpu() for t in self.work_buffer],
            "work_buffer_sources": [list(s) for s in self.work_buffer_sources],
            "work_buffer_scopes": [list(s) for s in self.work_buffer_scopes],
            "event_h_history": [t.detach().cpu() for t in self.event_h_history],
            "event_u_history": [t.detach().cpu() for t in self.event_u_history],
            "A_by_scope": {k: [t.detach().cpu() for t in xs] for k, xs in self.A_by_scope.items()},
            "B_by_scope": {k: [t.detach().cpu() for t in xs] for k, xs in self.B_by_scope.items()},
            "ridge_scales": list(self.ridge_scales),
            "last_identity_entropy_norm": float(self.last_identity_entropy_norm),
            "last_identity_uncertain": bool(self.last_identity_uncertain),
            "exact_revocation_horizon_seq": int(self.exact_revocation_horizon_seq),
            "exact_revocation_guaranteed": bool(self.exact_revocation_guaranteed),
            "evicted_contribution_count": int(self.evicted_contribution_count),
            "param_unlearning_required": list(self.param_unlearning_required),
            "t_env": float(self.t_env),
            "event_seq": int(self.event_seq),
            "compute_step": int(self.compute_step),
            "enc_rev": int(self.enc_rev),
            "seen_event_keys": [[r, int(rev)] for r, rev in sorted(self.seen_event_keys)],
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V5SubjectState:
        def _mv(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(device=device, dtype=dtype) for t in xs]

        return cls(
            subject_id=str(data["subject_id"]),
            h=_mv(data["h"]),
            z=_mv(data["z"]),
            a=_mv(data["a"]),
            mu_h=_mv(data["mu_h"]),
            mu_z=_mv(data["mu_z"]),
            gamma_h=_mv(data["gamma_h"]),
            gamma_z=_mv(data["gamma_z"]),
            gamma_a=_mv(data["gamma_a"]),
            A=_mv(data["A"]),
            B=_mv(data["B"]),
            w_work=_mv(data["w_work"]),
            expr_state=V5ExpressionState.from_dict(data["expr_state"], device=device, dtype=dtype),
            res_h=_mv(data.get("res_h", [])),
            obj_slots=(
                None
                if data.get("obj_slots") is None
                else cast(torch.Tensor, data["obj_slots"]).to(device=device, dtype=dtype)
            ),
            contributions=[
                V5EvidenceContribution.from_dict(c, device=device, dtype=dtype)
                for c in data.get("contributions", [])
            ],
            work_buffer=_mv(data.get("work_buffer", [])),
            work_buffer_sources=[
                tuple(str(x) for x in s) for s in data.get("work_buffer_sources", [])
            ],
            work_buffer_scopes=[
                tuple(str(x) for x in s) for s in data.get("work_buffer_scopes", [])
            ],
            event_h_history=_mv(data.get("event_h_history", [])),
            event_u_history=_mv(data.get("event_u_history", [])),
            A_by_scope={str(k): _mv(xs) for k, xs in data.get("A_by_scope", {}).items()},
            B_by_scope={str(k): _mv(xs) for k, xs in data.get("B_by_scope", {}).items()},
            ridge_scales=[float(v) for v in data.get("ridge_scales", [])],
            last_identity_entropy_norm=float(data.get("last_identity_entropy_norm", 0.0)),
            last_identity_uncertain=bool(data.get("last_identity_uncertain", False)),
            exact_revocation_horizon_seq=int(data.get("exact_revocation_horizon_seq", 0)),
            exact_revocation_guaranteed=bool(data.get("exact_revocation_guaranteed", True)),
            evicted_contribution_count=int(data.get("evicted_contribution_count", 0)),
            param_unlearning_required=[str(x) for x in data.get("param_unlearning_required", [])],
            t_env=float(data.get("t_env", 0.0)),
            event_seq=int(data.get("event_seq", 0)),
            compute_step=int(data.get("compute_step", 0)),
            enc_rev=int(data.get("enc_rev", 1)),
            seen_event_keys={(str(r), int(rev)) for r, rev in data.get("seen_event_keys", [])},
        )


class V5ByteTextOrgan(nn.Module):
    """Native UTF-8 byte text organ (§41.3) with optional `v4` organ warmstart."""

    def __init__(
        self,
        *,
        vocab_size: int = 259,
        byte_emb_dim: int = 64,
        d_model: int = 128,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.byte_emb_dim = byte_emb_dim
        self.d_model = d_model
        self.byte_emb = nn.Embedding(vocab_size, byte_emb_dim, dtype=dtype)
        self.conv1 = nn.Conv1d(byte_emb_dim, byte_emb_dim, kernel_size=3, padding=0, dtype=dtype)
        self.to_event = nn.Linear(byte_emb_dim, d_model, dtype=dtype)

    def encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Encode `(..., L)` UTF-8 byte ids via strictly causal conv1 into `(..., d_model)`."""
        emb = self.byte_emb(byte_ids)  # (..., L, E)
        orig_prefix = emb.shape[:-2]
        seq_len = emb.shape[-2]
        flat = emb.reshape(-1, seq_len, self.byte_emb_dim).transpose(1, 2)  # (B, E, L)
        padded = F.pad(flat, (2, 0))  # Strictly causal left padding for kernel_size=3
        feat = F.silu(self.conv1(padded)).transpose(1, 2)  # (B, L, E)
        summary = self.to_event(feat.mean(dim=1))  # (B, d_model)
        return cast(torch.Tensor, summary.reshape(*orig_prefix, self.d_model))

    def encode_patches(self, byte_ids: torch.Tensor, *, patch_size: int = 4) -> torch.Tensor:
        """Shared strictly causal patch encoder for Stage-1 and runtime `(..., T) -> (..., N_p, d)`."""
        squeeze_out = byte_ids.ndim == 1
        b_in = byte_ids.unsqueeze(0) if squeeze_out else byte_ids
        if b_in.ndim != 2:
            raise ValueError(f"Expected 1D or 2D byte_ids, got {tuple(byte_ids.shape)}")
        bsz, seq_len = b_in.shape
        p_sz = max(1, int(patch_size))
        emb = self.byte_emb(b_in)  # (B, T, E)
        flat = emb.transpose(1, 2)  # (B, E, T)
        conv_feat = F.silu(self.conv1(F.pad(flat, (2, 0)))).transpose(1, 2)  # (B, T, E)
        n_patches = (seq_len + p_sz - 1) // p_sz
        pad_len = n_patches * p_sz - seq_len
        conv_padded = F.pad(conv_feat, (0, 0, 0, pad_len)) if pad_len > 0 else conv_feat
        patch_means = conv_padded.reshape(bsz, n_patches, p_sz, self.byte_emb_dim).mean(dim=2)
        u_patches = self.to_event(patch_means)  # (B, N_p, d)
        return cast(torch.Tensor, u_patches.squeeze(0) if squeeze_out else u_patches)

    @torch.no_grad()
    def warmstart_from_v4_state_dict_(self, v4_sd: dict[str, Any]) -> dict[str, Any]:
        """Copy compatible UTF-8 `byte_emb` and `conv1` weights from a `v4` checkpoint."""
        copied: list[str] = []
        mapping = {
            "encoder.byte_emb.weight": self.byte_emb.weight,
            "encoder.conv1.weight": self.conv1.weight,
            "encoder.conv1.bias": self.conv1.bias,
        }
        for src_key, dst_param in mapping.items():
            src_t = v4_sd.get(src_key)
            if (
                dst_param is not None
                and isinstance(src_t, torch.Tensor)
                and tuple(src_t.shape) == tuple(dst_param.shape)
            ):
                dst_param.copy_(src_t.to(device=dst_param.device, dtype=dst_param.dtype))
                copied.append(src_key)
        return {"copied_keys": copied, "copied_count": len(copied)}


class V5EventGroup(nn.Module):
    """Stateful neural group implementing §41.4, §41.6 (`W`), and §41.11 growth."""

    def __init__(
        self,
        d_model: int,
        u_g: int,
        rec_rank: int,
        p_drives: int,
        tau_init: float,
        *,
        gamma_min: float = 1e-4,
        gamma_max: float = 20.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.u_g = u_g
        self.rec_rank = rec_rank
        self.p_drives = p_drives
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        x_dim = 8 * d_model + p_drives

        self.unit_ids: list[str] = [f"u{i}" for i in range(u_g)]

        self.q_proj = nn.Linear(3 * d_model, d_model, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)

        self.R = nn.Parameter(torch.randn(u_g, x_dim, dtype=dtype) * (1.0 / math.sqrt(x_dim)))
        self.W_in = nn.Parameter(
            torch.randn(u_g, rec_rank, dtype=dtype) * (1.0 / math.sqrt(rec_rank))
        )
        self.W_out = nn.Parameter(torch.randn(rec_rank, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.P = nn.Parameter(torch.randn(d_model, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.C_proj = nn.Parameter(torch.randn(u_g, x_dim, dtype=dtype) * (1.0 / math.sqrt(x_dim)))
        self.c_bias = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.b_raw = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.eta_raw = nn.Parameter(torch.full((u_g,), -1.0, dtype=dtype))

        self.L_proj = nn.Linear(x_dim, d_model, dtype=dtype)
        self.W_proj = nn.Linear(x_dim, d_model, dtype=dtype)

        # Next-interval anchors (b_g in R^(5d)) & bounded positive rates
        self.M_h = nn.Parameter(
            torch.randn(d_model, 5 * d_model, dtype=dtype) * (1.0 / math.sqrt(5 * d_model))
        )
        self.M_z = nn.Parameter(
            torch.randn(u_g, 5 * d_model, dtype=dtype) * (1.0 / math.sqrt(5 * d_model))
        )
        init_rate = max(min(1.0 / max(tau_init, 1e-2), gamma_max - 1e-4), gamma_min + 1e-4)
        frac = (init_rate - gamma_min) / max(gamma_max - gamma_min, 1e-6)
        logit = math.log(max(frac, 1e-6) / max(1.0 - frac, 1e-6))
        self._init_gamma_logit = float(logit)
        self.gamma_h_raw = nn.Parameter(torch.full((d_model,), logit, dtype=dtype))
        self.gamma_z_raw = nn.Parameter(torch.full((u_g,), logit, dtype=dtype))
        self.gamma_a_raw = nn.Parameter(torch.full((u_g,), logit, dtype=dtype))

        # §41.6 Goal-conditioned GRU for WorkStep (strictly isolated from H/Z/A/M_E)
        self.W_init_work = nn.Linear(d_model, d_model, dtype=dtype)
        self.work_r = nn.Linear(6 * d_model, d_model, dtype=dtype)
        self.work_j = nn.Linear(6 * d_model, d_model, dtype=dtype)
        self.work_u = nn.Linear(d_model, d_model, dtype=dtype)
        self.work_v = nn.Linear(5 * d_model, d_model, dtype=dtype)

    def rates(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        span = self.gamma_max - self.gamma_min
        gh = self.gamma_min + span * torch.sigmoid(self.gamma_h_raw)
        gz = self.gamma_min + span * torch.sigmoid(self.gamma_z_raw)
        ga = self.gamma_min + span * torch.sigmoid(self.gamma_a_raw)
        return gh, gz, ga

    @torch.no_grad()
    def grow_units_v5_neutral_(
        self,
        k_new: int,
        *,
        birth_tag: str = "b",
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> list[str]:
        """§41.11 double-neutral birth: R_new=0, W_in_new=0, M_z_new=0, P_new orthonormal."""
        if k_new <= 0:
            return []
        dev = self.R.device
        dt = self.R.dtype
        old_u = self.u_g
        new_u = old_u + k_new
        if credit_directions is not None and credit_directions.numel() > 0:
            cd = credit_directions.detach().to(device=dev, dtype=torch.float64)
            if cd.ndim == 1:
                cd = cd.unsqueeze(-1)
            if cd.shape[0] != self.d_model and cd.shape[1] == self.d_model:
                cd = cd.T
            if cd.shape[0] == self.d_model:
                cols = cd.shape[1]
                if cols < k_new:
                    gen = torch.Generator(device=dev).manual_seed(seed)
                    extra = torch.randn(
                        self.d_model, k_new - cols, generator=gen, device=dev, dtype=torch.float64
                    )
                    cd = torch.cat([cd, extra], dim=1)
                raw = cd[:, :k_new]
            else:
                gen = torch.Generator(device=dev).manual_seed(seed)
                raw = torch.randn(
                    self.d_model, k_new, generator=gen, device=dev, dtype=torch.float64
                )
        else:
            gen = torch.Generator(device=dev).manual_seed(seed)
            raw = torch.randn(self.d_model, k_new, generator=gen, device=dev, dtype=torch.float64)
        p_new, _ = torch.linalg.qr(raw)
        p_new = p_new[:, :k_new].to(device=dev, dtype=dt)

        def _pad_rows_zero(param: torch.Tensor) -> nn.Parameter:
            out = torch.zeros(new_u, param.shape[1], device=dev, dtype=dt)
            out[:old_u].copy_(param.detach())
            return nn.Parameter(out)

        def _pad_1d(param: torch.Tensor, fill: float) -> nn.Parameter:
            out = torch.full((new_u,), fill, device=dev, dtype=dt)
            out[:old_u].copy_(param.detach())
            return nn.Parameter(out)

        self.R = _pad_rows_zero(self.R)
        self.W_in = _pad_rows_zero(self.W_in)
        self.M_z = _pad_rows_zero(self.M_z)
        self.C_proj = _pad_rows_zero(self.C_proj)

        w_out = torch.zeros(self.rec_rank, new_u, device=dev, dtype=dt)
        w_out[:, :old_u].copy_(self.W_out.detach())
        self.W_out = nn.Parameter(w_out)

        p_full = torch.zeros(self.d_model, new_u, device=dev, dtype=dt)
        p_full[:, :old_u].copy_(self.P.detach())
        p_full[:, old_u:].copy_(p_new)
        self.P = nn.Parameter(p_full)

        self.c_bias = _pad_1d(self.c_bias, 0.0)
        self.b_raw = _pad_1d(self.b_raw, 0.0)
        self.eta_raw = _pad_1d(self.eta_raw, -1.0)
        gz_fill = (
            float(self.gamma_z_raw.detach().median().item())
            if self.gamma_z_raw.numel() > 0
            else self._init_gamma_logit
        )
        ga_fill = (
            float(self.gamma_a_raw.detach().median().item())
            if self.gamma_a_raw.numel() > 0
            else self._init_gamma_logit
        )
        self.gamma_z_raw = _pad_1d(self.gamma_z_raw, gz_fill)
        self.gamma_a_raw = _pad_1d(self.gamma_a_raw, ga_fill)

        new_ids = [f"{birth_tag}/{i}" for i in range(k_new)]
        self.unit_ids.extend(new_ids)
        self.u_g = new_u
        return new_ids

    @torch.no_grad()
    def retire_and_compact_units_(
        self, remove_indices: Sequence[int], *, min_units: int = 8
    ) -> list[str]:
        """§41.11 / Equal-standing pruning: retire arbitrary old or new unit indices."""
        if not remove_indices or self.u_g <= min_units:
            return []
        remove_set: set[int] = set()
        for idx in sorted(set(int(i) for i in remove_indices)):
            if 0 <= idx < self.u_g and (self.u_g - len(remove_set) > min_units):
                remove_set.add(idx)
        if not remove_set:
            return []
        keep_indices = [i for i in range(self.u_g) if i not in remove_set]
        keep_t = torch.tensor(keep_indices, device=self.R.device, dtype=torch.long)
        removed_ids = [self.unit_ids[i] for i in sorted(remove_set)]

        self.R = nn.Parameter(self.R.detach().index_select(0, keep_t).clone())
        self.W_in = nn.Parameter(self.W_in.detach().index_select(0, keep_t).clone())
        self.M_z = nn.Parameter(self.M_z.detach().index_select(0, keep_t).clone())
        self.C_proj = nn.Parameter(self.C_proj.detach().index_select(0, keep_t).clone())
        self.W_out = nn.Parameter(self.W_out.detach().index_select(1, keep_t).clone())
        self.P = nn.Parameter(self.P.detach().index_select(1, keep_t).clone())

        self.c_bias = nn.Parameter(self.c_bias.detach().index_select(0, keep_t).clone())
        self.b_raw = nn.Parameter(self.b_raw.detach().index_select(0, keep_t).clone())
        self.eta_raw = nn.Parameter(self.eta_raw.detach().index_select(0, keep_t).clone())
        self.gamma_z_raw = nn.Parameter(self.gamma_z_raw.detach().index_select(0, keep_t).clone())
        self.gamma_a_raw = nn.Parameter(self.gamma_a_raw.detach().index_select(0, keep_t).clone())

        self.unit_ids = [self.unit_ids[i] for i in keep_indices]
        self.u_g = len(keep_indices)
        return removed_ids


class V5AdditiveResidualGroup(nn.Module):
    """§41.11 additive residual group with zero-init outgoing projection (no softmax dilution)."""

    def __init__(
        self, d_model: int, tau_init: float = 32.0, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tau_init = float(tau_init)
        self.in_proj = nn.Linear(2 * d_model, d_model, dtype=dtype)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.out_proj.weight)
        self.decay_rate = nn.Parameter(
            torch.full((d_model,), 1.0 / max(tau_init, 1e-2), dtype=dtype)
        )

    def step(
        self, prev_h: torch.Tensor, u_in: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decayed = prev_h * torch.exp(-F.softplus(self.decay_rate) * dt) if dt > 0.0 else prev_h
        nxt = torch.tanh(self.in_proj(torch.cat([scale_floor_norm(decayed), u_in], dim=-1)))
        delta = self.out_proj(nxt)
        return nxt, delta


class TaijiEventGraphV5(nn.Module):
    """Complete `taiji-native-event-graph-v5` five-operator architecture (§41)."""

    def __init__(
        self,
        cfg: V5GraphConfig | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V5GraphConfig()
        self.dtype = dtype
        c = self.cfg

        taus = list(c.taus[: c.n_groups])
        while len(taus) < c.n_groups:
            taus.append(taus[-1] * 10.0)
        deltas = list(c.deltas[: c.n_evidence_heads])
        while len(deltas) < c.n_evidence_heads:
            deltas.append(deltas[-1] * 2.0 if deltas else 0.0)
        self.deltas: tuple[float, ...] = tuple(deltas)

        self.text_organ = V5ByteTextOrgan(
            vocab_size=c.vocab_size,
            byte_emb_dim=c.byte_emb_dim,
            d_model=c.d_model,
            dtype=dtype,
        )
        self.groups = nn.ModuleList(
            [
                V5EventGroup(
                    c.d_model,
                    c.u_per_group,
                    c.rec_rank,
                    c.p_drives,
                    taus[i],
                    gamma_min=c.gamma_min,
                    gamma_max=c.gamma_max,
                    dtype=dtype,
                )
                for i in range(c.n_groups)
            ]
        )
        self.residual_groups = nn.ModuleList()

        # §41.5 Evidence Memory heads (isolated record encoder phi)
        self.phi_enc = nn.Sequential(
            nn.Linear(c.d_model, c.d_model, dtype=dtype),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model, dtype=dtype),
        )
        self.K_heads = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.mem_k, bias=False, dtype=dtype)
                for _ in range(c.n_evidence_heads)
            ]
        )
        self.V_heads = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.mem_v, bias=False, dtype=dtype)
                for _ in range(c.n_evidence_heads)
            ]
        )
        self.Q_heads = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.mem_k, bias=False, dtype=dtype)
                for _ in range(c.n_evidence_heads)
            ]
        )
        self.write_heads = nn.ModuleList(
            [nn.Linear(c.d_model, 1, dtype=dtype) for _ in range(c.n_evidence_heads)]
        )
        self.r_e_out = nn.Linear(c.n_evidence_heads * c.mem_v, c.d_model, dtype=dtype)
        self.lambdas = nn.Parameter(torch.full((c.n_evidence_heads,), 0.25, dtype=dtype))

        # §41.7 Ensemble World Prediction heads (L=3)
        self.world_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * c.d_model + 1, c.d_model, dtype=dtype),
                    nn.SiLU(),
                    nn.Linear(c.d_model, 2 * c.d_model + 3, dtype=dtype),
                )
                for _ in range(c.n_world_heads)
            ]
        )

        # §41.8 Option Policy, Value & Termination heads
        self.opt_state_enc = nn.Sequential(
            nn.Linear(2 * c.d_model + c.p_drives + 3, c.d_model, dtype=dtype),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model, dtype=dtype),
        )
        self.opt_emb = nn.Embedding(c.n_options, c.d_model, dtype=dtype)
        self.opt_P = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.opt_head = nn.Sequential(
            nn.Linear(3 * c.d_model + 2, c.d_model, dtype=dtype),
            nn.SiLU(),
            nn.Linear(c.d_model, 3, dtype=dtype),
        )
        self.term_head = nn.Sequential(
            nn.Linear(2 * c.d_model, c.d_model, dtype=dtype),
            nn.SiLU(),
            nn.Linear(c.d_model, 1, dtype=dtype),
        )
        self.value_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model, dtype=dtype),
            nn.SiLU(),
            nn.Linear(c.d_model, 1, dtype=dtype),
        )

        # §41.6 Independent Expression Decoder `D`
        self.expr_byte_emb = nn.Embedding(c.vocab_size, c.d_model, dtype=dtype)
        self.expr_gru = nn.GRUCell(3 * c.d_model, c.d_model, dtype=dtype)
        self.expr_lm_head = nn.Linear(c.d_model, c.vocab_size, dtype=dtype)

        # §41.16 #1: Group-count-invariant common readout (uniform + identity neutral init)
        self.readout_q = nn.Linear(2 * c.d_model, c.d_model, dtype=dtype)
        self.readout_v = nn.Linear(c.d_model, 1, bias=False, dtype=dtype)
        nn.init.zeros_(self.readout_v.weight)
        self.readout_res = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.readout_res.weight)
        self.mem_readout_proj = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.mem_readout_proj.weight)
        self.work_readout_proj = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.work_readout_proj.weight)

        # §41.16 #17: Joint argument distribution heads conditioned on (state, option)
        self.arg_discrete_head = nn.Linear(2 * c.d_model, 4, dtype=dtype)
        self.arg_cont_head = nn.Linear(2 * c.d_model, 2, dtype=dtype)

        # §41.16 #2: Learnable Object Slot Binding & Relation Bank (zero-out neutral init)
        self.n_obj_slots = 8
        self.obj_slot_init = nn.Parameter(
            torch.randn(self.n_obj_slots, c.d_model, dtype=dtype) * (1.0 / math.sqrt(c.d_model))
        )
        self.obj_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_gru = nn.GRUCell(c.d_model, c.d_model, dtype=dtype)
        self.obj_rel_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_rel_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.obj_rel_out.weight)

        # §41.6: 64-segment causal sliding-window multi-head work_buffer attention (zero-out neutral)
        self.wb_n_heads = 4
        self.wb_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.wb_out.weight)
        self.wb_rel_bias = nn.Parameter(
            torch.zeros(self.wb_n_heads, c.work_buffer_cap, dtype=dtype)
        )
        self.wb_u_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.wb_u_q.weight)
        self.wb_u_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.wb_u_k.weight)
        self.wb_u_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.wb_u_v.weight)

        # §41.6: Per-byte bounded causal patch cross-readout over (h_shifted, u_shifted) (zero-out neutral)
        self.expr_ctx_n_heads = 4
        self.expr_ctx_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_k = nn.Linear(2 * c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_v = nn.Linear(2 * c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_rel_bias = nn.Parameter(
            torch.zeros(self.expr_ctx_n_heads, c.work_buffer_cap, dtype=dtype)
        )
        self.expr_ctx_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.expr_ctx_out.weight)

        self.growth_lineage: list[dict[str, Any]] = []
        self._last_enc_digest: str = self.encoder_param_digest()

    # =========================================================================
    # §41.16 #1 Common Readout, #2 Object Binding, #13 enc_rev & #14 Scaling
    # =========================================================================
    def common_group_readout(
        self,
        h_list: list[torch.Tensor],
        goal: torch.Tensor | None = None,
        *,
        res_h: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """#1: Group-count-invariant readout; returns explicit zero vector on empty `h_list`."""
        dev, dt = self.device, self.lambdas.dtype
        if not h_list and not res_h:
            return torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        if not h_list:
            base = torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        else:
            H = torch.stack(h_list, dim=0)  # (G, d)
            g_vec = (
                goal if goal is not None else torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
            )
            g_rep = g_vec.unsqueeze(0).expand(H.shape[0], -1)
            scores = self.readout_v(
                torch.tanh(self.readout_q(torch.cat([H, g_rep], dim=-1)))
            ).squeeze(-1)
            weights = F.softmax(scores, dim=0)
            base = cast(torch.Tensor, (weights.unsqueeze(-1) * H).sum(dim=0))
        if res_h:
            res_sum = torch.stack(res_h, dim=0).sum(dim=0)
            base = base + self.readout_res(res_sum)
        return base

    def bind_objects(
        self,
        slots: torch.Tensor | None,
        entity_obs: torch.Tensor,
        *,
        n_iters: int = 2,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """#2: Iterative competitive slot attention binding (`(N, d)` -> `(K_obj, d)`)."""
        S = self.obj_slot_init if slots is None else slots
        if entity_obs.numel() == 0 or entity_obs.shape[0] == 0:
            uniform = torch.full(
                (self.n_obj_slots, 1),
                1.0 / max(1, self.n_obj_slots),
                device=S.device,
                dtype=S.dtype,
            )
            return S, {
                "slot_probs": uniform,
                "identity_entropy_norm": 1.0,
                "identity_uncertain": True,
                "max_assignment_prob": 1.0 / max(1, self.n_obj_slots),
            }
        K = self.obj_k(entity_obs)  # (N, d)
        V = self.obj_v(entity_obs)  # (N, d)
        next_slots = S
        slot_probs = torch.empty(
            (self.n_obj_slots, entity_obs.shape[0]), device=S.device, dtype=S.dtype
        )
        for _ in range(max(1, int(n_iters))):
            Q = self.obj_q(next_slots)  # (K_obj, d)
            attn_logits = (Q @ K.T) / math.sqrt(self.cfg.d_model)  # (K_obj, N)
            slot_probs = F.softmax(attn_logits, dim=0)  # (K_obj, N)
            denom = slot_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            updates = (slot_probs @ V) / denom  # (K_obj, d)
            next_slots = self.obj_gru(updates, next_slots)
        ent = -(slot_probs * (slot_probs.clamp(min=1e-9)).log()).sum(dim=0).mean()
        max_ent = math.log(max(2, self.n_obj_slots))
        norm_ent = float(ent.item()) / max_ent
        max_prob = float(slot_probs.max(dim=0).values.mean().item())
        return next_slots, {
            "slot_probs": slot_probs,
            "identity_entropy_norm": norm_ent,
            "identity_uncertain": norm_ent > 0.85,
            "max_assignment_prob": max_prob,
        }

    def read_object_relations(self, slots: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """#2: Query-conditioned relation readout from bound object slots (zero-init neutral)."""
        q = self.obj_rel_q(query)  # (d,)
        w = F.softmax((slots @ q) / math.sqrt(self.cfg.d_model), dim=0)
        pooled = (w.unsqueeze(-1) * slots).sum(dim=0)
        return cast(torch.Tensor, self.obj_rel_out(pooled))

    def encoder_param_names(self) -> list[str]:
        """#13: Exhaustive list of parameters whose update invalidates `enc_rev`."""
        prefixes = (
            "text_organ.",
            "phi_enc.",
            "K_heads.",
            "V_heads.",
            "Q_heads.",
            "write_heads.",
            "r_e_out.",
            "mem_readout_proj.",
            "lambdas",
        )
        return sorted(name for name, _ in self.named_parameters() if name.startswith(prefixes))

    def encoder_param_digest(self) -> str:
        """#13: Cryptographic digest of all `enc_rev`-bound parameters."""
        h = hashlib.sha256()
        sd = dict(self.named_parameters())
        for name in self.encoder_param_names():
            h.update(name.encode("utf-8"))
            h.update(sd[name].detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    def check_and_bump_enc_rev_(self, state: V5SubjectState) -> bool:
        """#13: Detect any update to `enc_rev` parameter set and bump `state.enc_rev`."""
        cur = self.encoder_param_digest()
        if cur != self._last_enc_digest:
            self._last_enc_digest = cur
            state.enc_rev += 1
            return True
        return False

    def policy_chain_digest(self, *, legal_mask_version: str = "v5-mask-1") -> str:
        """#19: Full decision-chain digest covering encoder, groups, readout, slots, work, policy."""
        h = hashlib.sha256()
        h.update(legal_mask_version.encode("utf-8"))
        h.update(str([cast(V5EventGroup, g).u_g for g in self.groups]).encode("utf-8"))
        h.update(str(len(self.residual_groups)).encode("utf-8"))
        for name, p in sorted(self.named_parameters()):
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    @property
    def device(self) -> torch.device:
        return self.lambdas.device

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def init_state(self, subject_id: str = "taiji-v5-subject") -> V5SubjectState:
        dev = self.device
        dt = self.lambdas.dtype
        c = self.cfg
        h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        z = [torch.zeros(cast(V5EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        a = [torch.zeros(cast(V5EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        mu_h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        mu_z = [torch.zeros(cast(V5EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        gh, gz, ga = [], [], []
        for g in self.groups:
            rh, rz, ra = cast(V5EventGroup, g).rates()
            gh.append(rh.detach().clone())
            gz.append(rz.detach().clone())
            ga.append(ra.detach().clone())
        n_ev = len(self.K_heads)
        A = [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(n_ev)]
        B = [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(n_ev)]
        w_work = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        res_h = [
            torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(len(self.residual_groups))
        ]
        expr = V5ExpressionState(dec_h=torch.zeros(c.d_model, device=dev, dtype=dt))
        a_pub = [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(n_ev)]
        b_pub = [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(n_ev)]
        return V5SubjectState(
            subject_id=subject_id,
            h=h,
            z=z,
            a=a,
            mu_h=mu_h,
            mu_z=mu_z,
            gamma_h=gh,
            gamma_z=gz,
            gamma_a=ga,
            A=A,
            B=B,
            w_work=w_work,
            expr_state=expr,
            res_h=res_h,
            obj_slots=self.obj_slot_init.detach().clone(),
            event_h_history=[torch.zeros(c.d_model, device=dev, dtype=dt)],
            event_u_history=[torch.zeros(c.d_model, device=dev, dtype=dt)],
            A_by_scope={"public": a_pub},
            B_by_scope={"public": b_pub},
            ridge_scales=[1.0 for _ in range(n_ev)],
        )

    @torch.no_grad()
    def zero_init_untrained_auxiliary_columns_(self) -> dict[str, int]:
        """Zero untrained auxiliary columns (`x_g[3d:]`, `q_proj[2d:]`) for safe Stage-1 migration."""
        d = self.cfg.d_model
        d2 = 2 * d
        d3 = 3 * d
        groups_updated = 0
        cols_zeroed = 0
        for g_mod in self.groups:
            grp = cast(V5EventGroup, g_mod)
            grp.q_proj.weight[:, d2:].zero_()
            grp.R[:, d3:].zero_()
            grp.C_proj[:, d3:].zero_()
            grp.L_proj.weight[:, d3:].zero_()
            grp.W_proj.weight[:, d3:].zero_()
            groups_updated += 1
            cols_zeroed += int(grp.q_proj.weight[:, d2:].numel()) + 2 * int(grp.R[:, d3:].numel())
            cols_zeroed += 2 * int(grp.L_proj.weight[:, d3:].numel())
        return {"groups_updated": groups_updated, "elements_zeroed": cols_zeroed}

    # =========================================================================
    # Operator 1: Flow (§41.4)
    # =========================================================================
    def op_flow(self, state: V5SubjectState, dt: float) -> V5SubjectState:
        """Analytical external-time flow; strictly bit-identical when `dt == 0.0`."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0.0, got {dt}")
        nxt = state.clone_detached()
        if dt == 0.0:
            return nxt
        for i in range(self.cfg.n_groups):
            eh = torch.exp(-state.gamma_h[i] * dt)
            ez = torch.exp(-state.gamma_z[i] * dt)
            ea = torch.exp(-state.gamma_a[i] * dt)
            nxt.h[i] = state.mu_h[i] + eh * (state.h[i] - state.mu_h[i])
            nxt.z[i] = state.mu_z[i] + ez * (state.z[i] - state.mu_z[i])
            nxt.a[i] = ea * state.a[i]
        for j in range(len(self.K_heads)):
            decay = math.exp(-self.deltas[j] * dt)
            if j < len(nxt.A):
                nxt.A[j] = state.A[j] * decay
                nxt.B[j] = state.B[j] * decay
            for sc in nxt.A_by_scope:
                if j < len(nxt.A_by_scope[sc]):
                    nxt.A_by_scope[sc][j] = nxt.A_by_scope[sc][j] * decay
                    nxt.B_by_scope[sc][j] = nxt.B_by_scope[sc][j] * decay
        for r_idx, rg_mod in enumerate(self.residual_groups):
            if r_idx < len(nxt.res_h):
                rg = cast(V5AdditiveResidualGroup, rg_mod)
                nxt.res_h[r_idx] = nxt.res_h[r_idx] * torch.exp(
                    -F.softplus(rg.decay_rate).detach() * dt
                )
        nxt.t_env = float(state.t_env + dt)
        return nxt

    # =========================================================================
    # Operator 2: EvidenceEdit & Support-Set Read (§41.5, §41.6)
    # =========================================================================
    def encode_record(
        self, raw_vec: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Isolated record encoding (must NOT depend on live mixed `H` or `F`)."""
        phi = self.phi_enc(raw_vec)
        n_ev = len(self.K_heads)
        ks = [bound_vec(self.K_heads[j](phi)) for j in range(n_ev)]
        vs = [bound_vec(self.V_heads[j](phi)) for j in range(n_ev)]
        ws = [torch.sigmoid(self.write_heads[j](phi)).squeeze(-1) for j in range(n_ev)]
        return ks, vs, ws

    def _ensure_scope_buckets_(self, state: V5SubjectState, scope: str) -> None:
        dev, dt = self.device, self.lambdas.dtype
        n_heads = len(self.K_heads)
        while len(state.ridge_scales) < n_heads:
            state.ridge_scales.append(1.0)
        if scope not in state.A_by_scope:
            state.A_by_scope[scope] = [
                torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                for _ in range(n_heads)
            ]
            state.B_by_scope[scope] = [
                torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for _ in range(n_heads)
            ]

    def solve_F(
        self, A_j: torch.Tensor, B_j: torch.Tensor, head_idx: int, *, scale: float = 1.0
    ) -> torch.Tensor:
        solve_dtype = torch.float64 if A_j.dtype == torch.float64 else torch.float32
        lam = torch.clamp(self.lambdas[head_idx], min=self.cfg.lambda_min).to(
            dtype=solve_dtype
        ) * max(1e-9, float(scale))
        A_s = A_j.to(dtype=solve_dtype)
        B_s = B_j.to(dtype=solve_dtype)
        eye = torch.eye(self.cfg.mem_k, device=A_s.device, dtype=solve_dtype)
        L = torch.linalg.cholesky(lam * eye + A_s)
        sol = torch.cholesky_solve(B_s, L)
        return sol.to(dtype=B_j.dtype)

    def _apply_ridge_mass_scaling_(self, state: V5SubjectState, head_idx: int) -> bool:
        """#14: Enforce finite weight-mass budget with equation-preserving `(alpha*A, alpha*B, alpha*lam)`."""
        tr_j = float(state.A[head_idx].trace().item())
        if tr_j <= self.cfg.max_weight_mass or tr_j <= 1e-12:
            return False
        alpha = max(1e-9, (0.5 * self.cfg.max_weight_mass) / tr_j)
        state.A[head_idx] = state.A[head_idx] * alpha
        state.B[head_idx] = state.B[head_idx] * alpha
        for sc in state.A_by_scope:
            if head_idx < len(state.A_by_scope[sc]):
                state.A_by_scope[sc][head_idx] = state.A_by_scope[sc][head_idx] * alpha
                state.B_by_scope[sc][head_idx] = state.B_by_scope[sc][head_idx] * alpha
        while len(state.ridge_scales) <= head_idx:
            state.ridge_scales.append(1.0)
        state.ridge_scales[head_idx] = float(state.ridge_scales[head_idx]) * alpha
        return True

    def _rebuild_evidence_stats_(self, state: V5SubjectState) -> None:
        """Exact rebuild from active contributions (used on Cholesky SPD fallback & enc_rev migration)."""
        dev, dt = self.device, self.lambdas.dtype
        n_heads = len(self.K_heads)
        state.A = [
            torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
            for _ in range(n_heads)
        ]
        state.B = [
            torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
            for _ in range(n_heads)
        ]
        state.A_by_scope = {}
        state.B_by_scope = {}
        state.ridge_scales = [1.0 for _ in range(n_heads)]
        self._ensure_scope_buckets_(state, "public")
        for c in state.contributions:
            if not c.active or c.enc_rev != state.enc_rev or c.head_id >= n_heads:
                continue
            self._ensure_scope_buckets_(state, c.access_scope)
            dt_i = max(0.0, state.t_env - c.t_i)
            w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i)
            kk = torch.outer(c.k, c.k)
            kv = torch.outer(c.k, c.v)
            state.A[c.head_id] = state.A[c.head_id] + w_now * kk
            state.B[c.head_id] = state.B[c.head_id] + w_now * kv
            state.A_by_scope[c.access_scope][c.head_id] = (
                state.A_by_scope[c.access_scope][c.head_id] + w_now * kk
            )
            state.B_by_scope[c.access_scope][c.head_id] = (
                state.B_by_scope[c.access_scope][c.head_id] + w_now * kv
            )
        for j in range(n_heads):
            self._apply_ridge_mass_scaling_(state, j)

    def migrate_enc_rev_(
        self,
        state: V5SubjectState,
        *,
        bump_if_changed: bool = True,
    ) -> tuple[V5SubjectState, dict[str, Any]]:
        """#13: Advance `enc_rev` if encoder params changed and re-encode retained raw records."""
        nxt = state.clone_detached()
        bumped = self.check_and_bump_enc_rev_(nxt) if bump_if_changed else False
        reencoded = 0
        dropped_no_raw = 0
        for c in nxt.contributions:
            if not c.active or c.enc_rev == nxt.enc_rev:
                continue
            if c.raw_vec is None:
                c.active = False
                dropped_no_raw += 1
                continue
            ks, vs, _ = self.encode_record(c.raw_vec)
            if c.head_id < len(ks):
                c.k = ks[c.head_id].detach()
                c.v = vs[c.head_id].detach()
                c.enc_rev = nxt.enc_rev
                reencoded += 1
        self._rebuild_evidence_stats_(nxt)
        return nxt, {
            "bumped": bumped,
            "enc_rev": nxt.enc_rev,
            "reencoded": reencoded,
            "dropped_no_raw": dropped_no_raw,
        }

    def op_evidence_edit(
        self,
        state: V5SubjectState,
        *,
        action: Literal["add", "revoke", "reweight", "fact_update", "delete"],
        record_id: str = "",
        revision: int = 1,
        source_kind: str | None = None,
        raw_vec: torch.Tensor | None = None,
        confidence: float = 1.0,
        dependencies: tuple[str, ...] = (),
        new_weight_scale: float = 1.0,
        access_scope: str | None = None,
        origin_source_id: str = "",
        supersedes_record_id: str = "",
    ) -> tuple[V5SubjectState, dict[str, Any]]:
        """Transactional evidence edit: add, fact_update, revoke, delete, reweight (§41.16 #9/#11/#12)."""
        nxt = state.clone_detached()
        if action in ("add", "fact_update"):
            if raw_vec is None:
                raise ValueError(f"raw_vec is required for action='{action}'")
            eff_source_kind = source_kind or "external_observation"
            eff_scope = access_scope or "public"
            key = (str(record_id), int(revision))
            if key in nxt.seen_event_keys:
                return nxt, {"op": action, "deduplicated": True}
            # #12: Supersede old value BEFORE checking same-origin repost so valid updates are never masked
            superseded_count = 0
            if action == "fact_update" and supersedes_record_id:
                for c in nxt.contributions:
                    if c.active and c.record_id == supersedes_record_id:
                        self._ensure_scope_buckets_(nxt, c.access_scope)
                        sc_j = (
                            nxt.ridge_scales[c.head_id]
                            if c.head_id < len(nxt.ridge_scales)
                            else 1.0
                        )
                        dt_i = max(0.0, nxt.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
                        kk = torch.outer(c.k, c.k)
                        kv = torch.outer(c.k, c.v)
                        nxt.A[c.head_id] = nxt.A[c.head_id] - w_now * kk
                        nxt.B[c.head_id] = nxt.B[c.head_id] - w_now * kv
                        nxt.A_by_scope[c.access_scope][c.head_id] = (
                            nxt.A_by_scope[c.access_scope][c.head_id] - w_now * kk
                        )
                        nxt.B_by_scope[c.access_scope][c.head_id] = (
                            nxt.B_by_scope[c.access_scope][c.head_id] - w_now * kv
                        )
                        c.active = False
                        c.superseded_by = str(record_id)
                        superseded_count += 1
            # #11: Same-origin repost / self-summary / history replay gets 0.0 extra weight
            origin = origin_source_id or record_id
            is_repost = eff_source_kind in ("self_summary", "history_replay") or any(
                c.active and c.w > 0.0 and c.origin_source_id == origin and c.record_id != record_id
                for c in nxt.contributions
            )
            nxt.seen_event_keys.add(key)
            self._ensure_scope_buckets_(nxt, str(eff_scope))
            ks, vs, ws = self.encode_record(raw_vec)
            raw_det = raw_vec.detach().clone()
            eff_conf = 0.0 if is_repost else max(0.0, float(confidence))
            scaled_heads: list[int] = []
            for j in range(len(self.K_heads)):
                sc_j = nxt.ridge_scales[j] if j < len(nxt.ridge_scales) else 1.0
                w_val = float(eff_conf * ws[j].detach().item())
                kd, vd = ks[j].detach(), vs[j].detach()
                kk = torch.outer(kd, kd)
                kv = torch.outer(kd, vd)
                nxt.A[j] = nxt.A[j] + (w_val * sc_j) * kk
                nxt.B[j] = nxt.B[j] + (w_val * sc_j) * kv
                nxt.A_by_scope[str(eff_scope)][j] = (
                    nxt.A_by_scope[str(eff_scope)][j] + (w_val * sc_j) * kk
                )
                nxt.B_by_scope[str(eff_scope)][j] = (
                    nxt.B_by_scope[str(eff_scope)][j] + (w_val * sc_j) * kv
                )
                nxt.contributions.append(
                    V5EvidenceContribution(
                        record_id=str(record_id),
                        revision=int(revision),
                        source_kind=str(eff_source_kind),
                        enc_rev=nxt.enc_rev,
                        head_id=j,
                        k=kd,
                        v=vd,
                        w=w_val,
                        t_i=nxt.t_env,
                        dependencies=tuple(dependencies),
                        active=True,
                        access_scope=str(eff_scope),
                        origin_source_id=str(origin),
                        raw_vec=raw_det,
                    )
                )
                if self._apply_ridge_mass_scaling_(nxt, j):
                    scaled_heads.append(j)
            # #15: Bounded contribution retention; record exact revocation horizon loss cleanly
            evicted_now = 0
            while len(nxt.contributions) > self.cfg.max_contributions:
                nxt.contributions.pop(0)
                evicted_now += 1
            if evicted_now > 0:
                nxt.evicted_contribution_count += evicted_now
                nxt.exact_revocation_guaranteed = False
                nxt.exact_revocation_horizon_seq = max(
                    nxt.exact_revocation_horizon_seq, nxt.event_seq
                )
            return nxt, {
                "op": action,
                "deduplicated": False,
                "repost_suppressed": is_repost,
                "superseded_contributions": superseded_count,
                "scaled_heads": scaled_heads,
                "evicted_contributions": evicted_now,
                "record_id": record_id,
            }

        if action in ("revoke", "delete"):
            revoked_count = 0
            deleted_keys: set[tuple[str, int]] = set()
            deleted_records: set[str] = set()
            remaining_contribs: list[V5EvidenceContribution] = []
            has_id_or_kind = bool(source_kind) or bool(record_id)
            for c in nxt.contributions:
                match_id_kind = (bool(source_kind) and c.source_kind == source_kind) or (
                    bool(record_id) and (c.record_id == record_id or record_id in c.dependencies)
                )
                match_scope = bool(access_scope) and c.access_scope == access_scope
                matched = (
                    (match_id_kind and (match_scope if access_scope else True))
                    if has_id_or_kind
                    else match_scope
                )
                if matched:
                    if c.active:
                        self._ensure_scope_buckets_(nxt, c.access_scope)
                        sc_j = (
                            nxt.ridge_scales[c.head_id]
                            if c.head_id < len(nxt.ridge_scales)
                            else 1.0
                        )
                        dt_i = max(0.0, nxt.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
                        kk = torch.outer(c.k, c.k)
                        kv = torch.outer(c.k, c.v)
                        nxt.A[c.head_id] = nxt.A[c.head_id] - w_now * kk
                        nxt.B[c.head_id] = nxt.B[c.head_id] - w_now * kv
                        nxt.A_by_scope[c.access_scope][c.head_id] = (
                            nxt.A_by_scope[c.access_scope][c.head_id] - w_now * kk
                        )
                        nxt.B_by_scope[c.access_scope][c.head_id] = (
                            nxt.B_by_scope[c.access_scope][c.head_id] - w_now * kv
                        )
                        c.active = False
                        revoked_count += 1
                    if action == "delete":
                        # #12: Hard delete erases vector, raw_vec, seen key & contribution completely
                        c.k.zero_()
                        c.v.zero_()
                        if c.raw_vec is not None:
                            c.raw_vec.zero_()
                        deleted_keys.add((c.record_id, c.revision))
                        deleted_records.add(c.record_id)
                        continue
                remaining_contribs.append(c)
            nxt.contributions = remaining_contribs
            if action == "delete":
                nxt.seen_event_keys.difference_update(deleted_keys)
                for dr in sorted(deleted_records):
                    if dr not in nxt.param_unlearning_required:
                        nxt.param_unlearning_required.append(dr)

            kept_buf, kept_src, kept_sc = [], [], []
            padded_scopes = list(nxt.work_buffer_scopes) + [()] * max(
                0, len(nxt.work_buffer) - len(nxt.work_buffer_scopes)
            )
            for bv, srcs, scs in zip(
                nxt.work_buffer,
                nxt.work_buffer_sources,
                padded_scopes[: len(nxt.work_buffer)],
                strict=True,
            ):
                if (
                    (source_kind and source_kind in srcs)
                    or (record_id and record_id in srcs)
                    or (access_scope and not source_kind and not record_id and access_scope in scs)
                ):
                    continue
                kept_buf.append(bv)
                kept_src.append(srcs)
                kept_sc.append(scs)
            nxt.work_buffer = kept_buf
            nxt.work_buffer_sources = kept_src
            nxt.work_buffer_scopes = kept_sc

            rebuilt = False
            for j in range(len(self.K_heads)):
                sc_j = nxt.ridge_scales[j] if j < len(nxt.ridge_scales) else 1.0
                try:
                    self.solve_F(nxt.A[j], nxt.B[j], j, scale=sc_j)
                except RuntimeError:
                    self._rebuild_evidence_stats_(nxt)
                    rebuilt = True
                    break
            return nxt, {
                "op": action,
                "revoked_contributions": revoked_count,
                "rebuilt": rebuilt,
                "exact_revocation_guaranteed": nxt.exact_revocation_guaranteed,
            }

        if action == "reweight":
            reweighted = 0
            for c in nxt.contributions:
                if c.active and (
                    (source_kind and c.source_kind == source_kind)
                    or (record_id and c.record_id == record_id)
                ):
                    self._ensure_scope_buckets_(nxt, c.access_scope)
                    sc_j = nxt.ridge_scales[c.head_id] if c.head_id < len(nxt.ridge_scales) else 1.0
                    dt_i = max(0.0, nxt.t_env - c.t_i)
                    decay = math.exp(-self.deltas[c.head_id] * dt_i)
                    new_w = max(0.0, c.w * float(new_weight_scale))
                    delta_w = (new_w - c.w) * decay * sc_j
                    kk = torch.outer(c.k, c.k)
                    kv = torch.outer(c.k, c.v)
                    nxt.A[c.head_id] = nxt.A[c.head_id] + delta_w * kk
                    nxt.B[c.head_id] = nxt.B[c.head_id] + delta_w * kv
                    nxt.A_by_scope[c.access_scope][c.head_id] = (
                        nxt.A_by_scope[c.access_scope][c.head_id] + delta_w * kk
                    )
                    nxt.B_by_scope[c.access_scope][c.head_id] = (
                        nxt.B_by_scope[c.access_scope][c.head_id] + delta_w * kv
                    )
                    c.w = new_w
                    reweighted += 1
            return nxt, {"op": "reweight", "reweighted_contributions": reweighted}

        raise ValueError(f"Unknown evidence action: {action}")

    def read_evidence(
        self,
        state: V5SubjectState,
        query: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
    ) -> torch.Tensor:
        """#9: Scope-isolated evidence read using physically isolated per-scope sufficient statistics."""
        dev, dt = self.device, self.lambdas.dtype
        reads: list[torch.Tensor] = []
        any_evidence = False
        has_scope_buckets = len(state.A_by_scope) > 0
        for j in range(len(self.K_heads)):
            sc_j = state.ridge_scales[j] if j < len(state.ridge_scales) else 1.0
            if allowed_scopes is None:
                A_j = (
                    state.A[j]
                    if j < len(state.A)
                    else torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                )
                B_j = (
                    state.B[j]
                    if j < len(state.B)
                    else torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                )
            elif has_scope_buckets:
                A_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                B_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for sc in allowed_scopes:
                    if sc in state.A_by_scope and j < len(state.A_by_scope[sc]):
                        A_j = A_j + state.A_by_scope[sc][j]
                        B_j = B_j + state.B_by_scope[sc][j]
            else:
                A_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                B_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if (
                        c.active
                        and c.head_id == j
                        and c.enc_rev == state.enc_rev
                        and c.access_scope in allowed_scopes
                    ):
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i) * sc_j
                        A_j = A_j + w_now * torch.outer(c.k, c.k)
                        B_j = B_j + w_now * torch.outer(c.k, c.v)
            if B_j.requires_grad or float(B_j.abs().sum().item()) > 0.0:
                any_evidence = True
                F_j = self.solve_F(A_j, B_j, j, scale=sc_j)
                q_j = bound_vec(self.Q_heads[j](query))
                reads.append(F_j.T @ q_j)
            else:
                reads.append(torch.zeros(self.cfg.mem_v, device=dev, dtype=dt))
        if not any_evidence:
            return torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        return cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))

    def read_evidence_support_sets(
        self,
        state: V5SubjectState,
        query: torch.Tensor,
        support_sets: list[set[str]],
        *,
        allowed_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """§41.6 conflict-isolated query-side reads over up to `max_support_sets` record subsets."""
        out: list[dict[str, Any]] = []
        dev, dt = self.device, self.lambdas.dtype
        n_heads = len(self.K_heads)
        for subset in support_sets[: self.cfg.max_support_sets]:
            reads = []
            any_ev = False
            for j in range(n_heads):
                A_l = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                B_l = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if (
                        c.active
                        and c.head_id == j
                        and c.enc_rev == state.enc_rev
                        and c.record_id in subset
                        and (allowed_scopes is None or c.access_scope in allowed_scopes)
                    ):
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i)
                        A_l = A_l + w_now * torch.outer(c.k, c.k)
                        B_l = B_l + w_now * torch.outer(c.k, c.v)
                if float(B_l.abs().sum().item()) > 0.0:
                    any_ev = True
                    F_l = self.solve_F(A_l, B_l, j)
                    q_j = bound_vec(self.Q_heads[j](query))
                    reads.append(F_l.T @ q_j)
                else:
                    reads.append(torch.zeros(self.cfg.mem_v, device=dev, dtype=dt))
            read_vec = (
                cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))
                if any_ev
                else torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
            )
            out.append(
                {
                    "support_record_ids": sorted(subset),
                    "read_vec": read_vec,
                }
            )
        return out

    # =========================================================================
    # Operator 3: EventJump (§41.4)
    # =========================================================================
    def op_event_jump(
        self,
        state: V5SubjectState,
        *,
        u_n: torch.Tensor,
        goal_n: torch.Tensor,
        action_n: torch.Tensor,
        time_emb: torch.Tensor,
        source_emb: torch.Tensor,
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
        entity_obs: torch.Tensor | None = None,
    ) -> V5SubjectState:
        """Synchronous observation jump using pre-jump `h^-` snapshot (`ell_g` independent of `dt`)."""
        r_e = self.read_evidence(state, goal_n, allowed_scopes=allowed_scopes)
        obs_entities = entity_obs if entity_obs is not None else u_n.unsqueeze(0)
        next_obj_slots, obj_info = self.bind_objects(state.obj_slots, obs_entities)
        obj_rel = self.read_object_relations(next_obj_slots, goal_n)
        r_e = r_e + obj_rel
        h_prev_norm = [scale_floor_norm(h_g) for h_g in state.h]
        K_stack = torch.stack(
            [
                cast(V5EventGroup, self.groups[j]).k_proj(h_prev_norm[j])
                for j in range(self.cfg.n_groups)
            ],
            dim=0,
        )
        V_stack = torch.stack(
            [
                cast(V5EventGroup, self.groups[j]).v_proj(h_prev_norm[j])
                for j in range(self.cfg.n_groups)
            ],
            dim=0,
        )

        # Additive residual groups (§41.11): never alter base group softmax denominator
        res_delta = torch.zeros(self.cfg.d_model, device=u_n.device, dtype=u_n.dtype)
        new_res_h: list[torch.Tensor] = []
        for idx, rg in enumerate(self.residual_groups):
            prev_rh = state.res_h[idx] if idx < len(state.res_h) else torch.zeros_like(u_n)
            nxt_rh, d_rh = cast(V5AdditiveResidualGroup, rg).step(prev_rh, u_n, dt=0.0)
            new_res_h.append(nxt_rh)
            res_delta = res_delta + d_rh

        new_h, new_z, new_a = [], [], []
        new_mu_h, new_mu_z, new_gh, new_gz, new_ga = [], [], [], [], []
        for g_idx, g_mod in enumerate(self.groups):
            grp = cast(V5EventGroup, g_mod)
            q_g = grp.q_proj(torch.cat([h_prev_norm[g_idx], u_n, goal_n], dim=-1))
            attn = F.softmax((K_stack @ q_g) / math.sqrt(self.cfg.d_model), dim=0)
            m_g = attn @ V_stack
            x_g = torch.cat(
                [h_prev_norm[g_idx], u_n, m_g, r_e, goal_n, action_n, time_emb, source_emb, drives],
                dim=-1,
            )
            b_g = 2.0 * torch.sigmoid(grp.b_raw)
            eta_g = torch.sigmoid(grp.eta_raw)
            v_g = grp.R @ x_g + grp.W_in @ (grp.W_out @ state.z[g_idx]) - b_g * state.a[g_idx]
            c_g = torch.sigmoid(grp.C_proj @ x_g + grp.c_bias)
            z_plus = c_g * state.z[g_idx] + (1.0 - c_g) * torch.tanh(v_g)
            a_plus = (1.0 - eta_g) * state.a[g_idx] + eta_g * z_plus
            ell_g = torch.sigmoid(grp.L_proj(x_g))
            h_plus = (1.0 - ell_g) * state.h[g_idx] + ell_g * torch.tanh(
                grp.W_proj(x_g) + grp.P @ z_plus + res_delta
            )

            anchor_in = torch.cat([h_plus, grp.P @ z_plus, u_n, goal_n, action_n], dim=-1)
            mu_h = torch.tanh(grp.M_h @ anchor_in)
            mu_z = torch.tanh(grp.M_z @ anchor_in)
            gh, gz, ga = grp.rates()

            new_h.append(h_plus)
            new_z.append(z_plus)
            new_a.append(a_plus)
            new_mu_h.append(mu_h)
            new_mu_z.append(mu_z)
            new_gh.append(gh)
            new_gz.append(gz)
            new_ga.append(ga)

        new_h_agg = self.common_group_readout(new_h, goal_n)
        next_h_hist = [*state.event_h_history, new_h_agg][-self.cfg.work_buffer_cap :]
        next_u_hist = [*state.event_u_history, u_n][-self.cfg.work_buffer_cap :]

        return V5SubjectState(
            subject_id=state.subject_id,
            h=new_h,
            z=new_z,
            a=new_a,
            mu_h=new_mu_h,
            mu_z=new_mu_z,
            gamma_h=new_gh,
            gamma_z=new_gz,
            gamma_a=new_ga,
            A=state.A,
            B=state.B,
            w_work=state.w_work,
            expr_state=state.expr_state,
            res_h=new_res_h,
            obj_slots=next_obj_slots,
            contributions=state.contributions,
            work_buffer=state.work_buffer,
            work_buffer_sources=state.work_buffer_sources,
            work_buffer_scopes=state.work_buffer_scopes,
            event_h_history=next_h_hist,
            event_u_history=next_u_hist,
            A_by_scope=state.A_by_scope,
            B_by_scope=state.B_by_scope,
            ridge_scales=list(state.ridge_scales),
            last_identity_entropy_norm=float(obj_info["identity_entropy_norm"]),
            last_identity_uncertain=bool(obj_info["identity_uncertain"]),
            exact_revocation_horizon_seq=int(state.exact_revocation_horizon_seq),
            exact_revocation_guaranteed=bool(state.exact_revocation_guaranteed),
            evicted_contribution_count=int(state.evicted_contribution_count),
            param_unlearning_required=list(state.param_unlearning_required),
            t_env=state.t_env,
            event_seq=state.event_seq + 1,
            compute_step=state.compute_step + 1,
            enc_rev=state.enc_rev,
            seen_event_keys=set(state.seen_event_keys),
        )

    # =========================================================================
    # Operator 4: WorkStep (§41.6)
    # =========================================================================
    def op_work_step(
        self,
        state: V5SubjectState,
        *,
        goal: torch.Tensor,
        source_mode: torch.Tensor,
        n_microsteps: int = 2,
        dep_sources: tuple[str, ...] = (),
        dep_scopes: tuple[str, ...] = (),
        allowed_scopes: set[str] | None = None,
        differentiable: bool = False,
        reset_work: bool = False,
    ) -> V5SubjectState:
        """Goal-conditioned GRU microsteps on `W`; zero mutation to `H/Z/A/M_E/t_env`."""
        nxt = (
            V5SubjectState(
                subject_id=state.subject_id,
                h=list(state.h),
                z=list(state.z),
                a=list(state.a),
                mu_h=list(state.mu_h),
                mu_z=list(state.mu_z),
                gamma_h=list(state.gamma_h),
                gamma_z=list(state.gamma_z),
                gamma_a=list(state.gamma_a),
                A=list(state.A),
                B=list(state.B),
                w_work=list(state.w_work),
                expr_state=state.expr_state,
                res_h=list(state.res_h),
                obj_slots=state.obj_slots,
                contributions=list(state.contributions),
                work_buffer=list(state.work_buffer),
                work_buffer_sources=list(state.work_buffer_sources),
                work_buffer_scopes=list(state.work_buffer_scopes),
                event_h_history=list(state.event_h_history),
                event_u_history=list(state.event_u_history),
                A_by_scope={k: list(xs) for k, xs in state.A_by_scope.items()},
                B_by_scope={k: list(xs) for k, xs in state.B_by_scope.items()},
                ridge_scales=list(state.ridge_scales),
                last_identity_entropy_norm=float(state.last_identity_entropy_norm),
                last_identity_uncertain=bool(state.last_identity_uncertain),
                exact_revocation_horizon_seq=int(state.exact_revocation_horizon_seq),
                exact_revocation_guaranteed=bool(state.exact_revocation_guaranteed),
                evicted_contribution_count=int(state.evicted_contribution_count),
                param_unlearning_required=list(state.param_unlearning_required),
                t_env=float(state.t_env),
                event_seq=int(state.event_seq),
                compute_step=int(state.compute_step),
                enc_rev=int(state.enc_rev),
                seen_event_keys=set(state.seen_event_keys),
            )
            if differentiable
            else state.clone_detached()
        )
        r_e = self.read_evidence(nxt, goal, allowed_scopes=allowed_scopes)
        if nxt.obj_slots is not None:
            r_e = r_e + self.read_object_relations(nxt.obj_slots, goal)
        if not differentiable:
            r_e = r_e.detach()
        if reset_work:
            nxt.w_work = [
                torch.tanh(cast(V5EventGroup, gm).W_init_work(goal)) for gm in self.groups
            ]
        for _ in range(max(0, int(n_microsteps))):
            buf_vec = (
                torch.stack(nxt.work_buffer[-self.cfg.work_buffer_cap :], dim=0).mean(dim=0)
                if nxt.work_buffer
                else torch.zeros(self.cfg.d_model, device=self.device, dtype=self.lambdas.dtype)
            )
            for g_idx, g_mod in enumerate(self.groups):
                grp = cast(V5EventGroup, g_mod)
                c_g = torch.cat([nxt.h[g_idx], r_e, goal, buf_vec, source_mode], dim=-1)
                xi_g = torch.cat([scale_floor_norm(nxt.w_work[g_idx]), c_g], dim=-1)
                r_g = torch.sigmoid(grp.work_r(xi_g))
                j_g = torch.sigmoid(grp.work_j(xi_g))
                w_hat = torch.tanh(grp.work_u(r_g * nxt.w_work[g_idx]) + grp.work_v(c_g))
                nxt.w_work[g_idx] = (1.0 - j_g) * nxt.w_work[g_idx] + j_g * w_hat
            w_summary = self.common_group_readout(nxt.w_work, goal)
            nxt.work_buffer.append(w_summary if differentiable else w_summary.detach().clone())
            nxt.work_buffer_sources.append(tuple(dep_sources))
            nxt.work_buffer_scopes.append(tuple(dep_scopes))
            if len(nxt.work_buffer) > self.cfg.work_buffer_cap:
                nxt.work_buffer = nxt.work_buffer[-self.cfg.work_buffer_cap :]
                nxt.work_buffer_sources = nxt.work_buffer_sources[-self.cfg.work_buffer_cap :]
                nxt.work_buffer_scopes = nxt.work_buffer_scopes[-self.cfg.work_buffer_cap :]
            nxt.compute_step += 1
        return nxt

    # =========================================================================
    # Operator 5: OptionStep (§41.8, §41.9)
    # =========================================================================
    def op_option_step(
        self,
        state: V5SubjectState,
        *,
        drives: torch.Tensor,
        legal_mask: torch.Tensor,
        costs: torch.Tensor,
        deadlines: torch.Tensor,
        time_remaining: float = 1.0,
        uncertainty: float = 0.0,
        memory_pressure: float = 0.0,
        goal: torch.Tensor | None = None,
        allowed_scopes: set[str] | None = None,
        sample_action: bool = False,
        forced_option_idx: int | None = None,
        forced_arg_discrete_idx: int | None = None,
        forced_arg_cont_sample: torch.Tensor | float | None = None,
        fallback_mode: Literal["wait", "verify", "refuse"] = "wait",
    ) -> dict[str, torch.Tensor]:
        """Select legal option via conditioned policy `pi(o|s)`, value `V(s)`, Q, risk, & termination `beta`."""
        base_h = self.common_group_readout(state.h, goal)
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
        if state.res_h:
            h_agg = h_agg + self.readout_res(torch.stack(state.res_h, dim=0).sum(dim=0))
        g_q = goal if goal is not None else torch.zeros_like(h_agg)
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, g_q)
        mem_r = self.read_evidence(state, g_q, allowed_scopes=allowed_scopes)
        h_agg = h_agg + self.mem_readout_proj(mem_r)
        w_agg = self.work_readout_proj(self.common_group_readout(state.w_work, goal))
        eff_unc = float(uncertainty) + (0.25 if state.last_identity_uncertain else 0.0)
        scalars = torch.tensor(
            [float(time_remaining), eff_unc, float(memory_pressure)],
            device=h_agg.device,
            dtype=h_agg.dtype,
        )
        s = self.opt_state_enc(torch.cat([h_agg, w_agg, drives, scalars], dim=-1))
        ps = self.opt_P(s)
        logits, qs, risks, betas = [], [], [], []
        for idx in range(self.cfg.n_options):
            e_o = self.opt_emb(torch.tensor(idx, device=h_agg.device, dtype=torch.long))
            y_o = torch.cat(
                [s, e_o, e_o * ps, costs[idx : idx + 1], deadlines[idx : idx + 1]], dim=-1
            )
            out = self.opt_head(y_o)
            logits.append(out[0])
            qs.append(out[1])
            risks.append(out[2])
            betas.append(self.term_head(torch.cat([s, e_o], dim=-1)).squeeze(-1))
        logit_vec = torch.stack(logits)
        q_vec = torch.stack(qs)
        risk_vec = torch.stack(risks)
        beta_term_all = torch.sigmoid(torch.stack(betas))
        val = self.value_head(s).squeeze(-1)

        all_illegal = not bool(legal_mask.any().item())
        if all_illegal:
            fb_kind = "verify" if fallback_mode == "verify" else "wait"
            chosen = V5_OPTION_KINDS.index(fb_kind)
            probs = torch.zeros_like(logit_vec)
            probs[chosen] = 1.0
        else:
            masked_logits = logit_vec.masked_fill(~legal_mask, float("-inf"))
            probs = F.softmax(masked_logits, dim=-1)
            if forced_option_idx is not None and bool(legal_mask[forced_option_idx].item()):
                chosen = int(forced_option_idx)
            elif sample_action:
                chosen = int(torch.multinomial(probs.detach().clamp(min=1e-9), 1).item())
            else:
                chosen = int(torch.argmax(probs).item())

        beta_term = beta_term_all[chosen]
        e_chosen = self.opt_emb(torch.tensor(chosen, device=h_agg.device, dtype=torch.long))
        arg_in = torch.cat([s, e_chosen], dim=-1)
        arg_disc_logits = self.arg_discrete_head(arg_in)
        arg_disc_probs = F.softmax(arg_disc_logits, dim=-1)
        if forced_arg_discrete_idx is not None:
            arg_disc_idx = int(forced_arg_discrete_idx)
        elif sample_action and not all_illegal:
            arg_disc_idx = int(torch.multinomial(arg_disc_probs.detach().clamp(min=1e-9), 1).item())
        else:
            arg_disc_idx = int(torch.argmax(arg_disc_probs).item())
        arg_cont_raw = self.arg_cont_head(arg_in)
        cont_mu = arg_cont_raw[0]
        cont_std = F.softplus(arg_cont_raw[1]).clamp(min=1e-3, max=2.0)
        if forced_arg_cont_sample is not None:
            arg_cont_sample = torch.as_tensor(
                forced_arg_cont_sample, device=cont_mu.device, dtype=cont_mu.dtype
            ).detach()
        elif sample_action and not all_illegal:
            noise = torch.randn_like(cont_mu) * cont_std.detach()
            arg_cont_sample = (cont_mu + noise).detach()
        else:
            arg_cont_sample = cont_mu.detach()
        log_p_template = torch.log(probs[chosen].clamp(min=1e-9))
        log_p_disc = torch.log(arg_disc_probs[arg_disc_idx].clamp(min=1e-9))
        log_p_cont = -0.5 * (
            ((arg_cont_sample - cont_mu) / cont_std).pow(2)
            + 2.0 * torch.log(cont_std)
            + math.log(2.0 * math.pi)
        )
        joint_log_prob = log_p_template + log_p_disc + log_p_cont

        q_selected = q_vec[chosen]
        return {
            "probs": probs,
            "logits": logit_vec,
            "value": val,
            "beta_term": beta_term,
            "beta_term_all": beta_term_all,
            "q": q_vec,
            "q_selected": q_selected,
            "q_advantage": q_selected - val.detach(),
            "policy_expected_q": (probs * q_vec).sum(),
            "risk": risk_vec,
            "risk_probs": torch.sigmoid(risk_vec),
            "risk_horizon_s": torch.tensor(
                self.cfg.risk_horizon_s, device=h_agg.device, dtype=h_agg.dtype
            ),
            "arg_discrete_idx": torch.tensor(arg_disc_idx, device=h_agg.device, dtype=torch.long),
            "arg_discrete_probs": arg_disc_probs,
            "arg_cont_raw_sample": arg_cont_sample,
            "arg_cont_budget": torch.sigmoid(arg_cont_sample),
            "log_p_template": log_p_template,
            "log_p_args": log_p_disc + log_p_cont,
            "joint_log_prob": joint_log_prob,
            "chosen_idx": torch.tensor(chosen, device=h_agg.device, dtype=torch.long),
            "all_illegal_fallback": torch.tensor(all_illegal, device=h_agg.device),
        }

    # =========================================================================
    # World Prediction & Bounded Imagination (§41.7)
    # =========================================================================
    def predict_world(
        self,
        state: V5SubjectState,
        goal: torch.Tensor,
        action: torch.Tensor,
        dt: float,
        *,
        horizon_dt: float | None = None,
        time_unit_s: float | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        base_h = self.common_group_readout(state.h, goal)
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
        if state.res_h:
            h_agg = h_agg + self.readout_res(torch.stack(state.res_h, dim=0).sum(dim=0))
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, goal)
        h_agg = h_agg + self.mem_readout_proj(
            self.read_evidence(state, goal, allowed_scopes=allowed_scopes)
        )
        h_dt = max(0.0, float(dt if horizon_dt is None else horizon_dt))
        unit_s = max(
            1e-6, float(self.cfg.world_time_unit_s if time_unit_s is None else time_unit_s)
        )
        dt_feat = torch.tensor([math.log1p(h_dt / unit_s)], device=h_agg.device, dtype=h_agg.dtype)
        inp = torch.cat([h_agg, goal, action, dt_feat], dim=-1)
        d = self.cfg.d_model
        means, logvars, out_logits, log_durs = [], [], [], []
        for head in self.world_heads:
            y = head(inp)
            means.append(y[:d])
            logvars.append(y[d : 2 * d].clamp(-6.0, 4.0))
            out_logits.append(y[2 * d : 2 * d + 2])
            log_durs.append(y[2 * d + 2])
        mean_stack = torch.stack(means, dim=0)
        logvar_stack = torch.stack(logvars, dim=0)
        log_dur = torch.stack(log_durs, dim=0).mean(dim=0)
        epistemic_disagreement = mean_stack.var(dim=0, unbiased=False).mean()
        return {
            "u_next_mean": mean_stack.mean(dim=0),
            "u_next_logvar": logvar_stack.mean(dim=0),
            "head_u_next_means": mean_stack,
            "head_u_next_logvars": logvar_stack,
            "outcome_logits": torch.stack(out_logits, dim=0).mean(dim=0),
            "log_duration": log_dur,
            "pred_log1p_duration": log_dur,
            "pred_duration_s": torch.expm1(log_dur.clamp(-6.0, 10.0)).clamp(min=0.0) * unit_s,
            "horizon_dt": torch.tensor(h_dt, device=h_agg.device, dtype=h_agg.dtype),
            "epistemic_uncertainty": epistemic_disagreement,
        }

    @torch.no_grad()
    def imagine_rollout(
        self,
        state: V5SubjectState,
        *,
        goal: torch.Tensor,
        actions: list[torch.Tensor],
        dts: list[float],
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Isolated imagination rollout (<= max_imagine_steps); never mutates real `state`."""
        sim = state.clone_detached()
        trace: list[dict[str, Any]] = []
        zero_emb = torch.zeros(self.cfg.d_model, device=goal.device, dtype=goal.dtype)
        for step_idx, (act, dt) in enumerate(
            zip(
                actions[: self.cfg.max_imagine_steps],
                dts[: self.cfg.max_imagine_steps],
                strict=True,
            )
        ):
            dt_pos = max(0.0, float(dt))
            pred = self.predict_world(sim, goal, act, dt_pos, allowed_scopes=allowed_scopes)
            sim = self.op_flow(sim, dt_pos)
            sim = self.op_event_jump(
                sim,
                u_n=pred["u_next_mean"].detach(),
                goal_n=goal,
                action_n=act,
                time_emb=zero_emb,
                source_emb=zero_emb,
                drives=drives,
                allowed_scopes=allowed_scopes,
            )
            trace.append(
                {
                    "step": step_idx,
                    "t_env_sim": sim.t_env,
                    "epistemic_uncertainty": float(pred["epistemic_uncertainty"].item()),
                    "u_next_mean": pred["u_next_mean"].detach().clone(),
                }
            )
        return trace

    # =========================================================================
    # Independent Expression Plane `D` (§41.6)
    # =========================================================================
    def _align_wb_u_history(
        self,
        u_history: list[torch.Tensor] | None,
        target_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        d = self.cfg.d_model
        items = list(u_history[-target_len:]) if u_history else []
        if len(items) < target_len:
            pad = [
                torch.zeros(d, device=device, dtype=dtype) for _ in range(target_len - len(items))
            ]
            items = pad + items
        return items

    def _compute_wb_sliding_context_single(
        self,
        h_cur: torch.Tensor,
        history: list[torch.Tensor],
        *,
        u_cur: torch.Tensor | None = None,
        u_history: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Runtime causal sliding-window `wb_*` attention matching Stage-1 `forward_stage1_byte_lm`."""
        d = self.cfg.d_model
        nh = self.wb_n_heads
        hd = d // nh
        seq_items = history[-self.cfg.work_buffer_cap :] if history else [h_cur]
        L = len(seq_items)
        u_items = self._align_wb_u_history(u_history, L, device=h_cur.device, dtype=h_cur.dtype)
        u_cur_vec = u_cur if u_cur is not None else torch.zeros_like(h_cur)
        k_seq = scale_floor_norm(torch.stack(seq_items, dim=0)).unsqueeze(0)  # (1, L, d)
        u_seq = scale_floor_norm(torch.stack(u_items, dim=0)).unsqueeze(0)  # (1, L, d)
        q_item = scale_floor_norm(h_cur).unsqueeze(0).unsqueeze(0)  # (1, 1, d)
        u_item = scale_floor_norm(u_cur_vec).unsqueeze(0).unsqueeze(0)  # (1, 1, d)
        q_wb = (self.wb_q(q_item) + self.wb_u_q(u_item)).reshape(1, 1, nh, hd).transpose(1, 2)
        k_wb = (self.wb_k(k_seq) + self.wb_u_k(u_seq)).reshape(1, L, nh, hd).transpose(1, 2)
        v_wb = (self.wb_v(k_seq) + self.wb_u_v(u_seq)).reshape(1, L, nh, hd).transpose(1, 2)
        rel_idx = torch.arange(L - 1, -1, -1, device=q_wb.device, dtype=torch.long)
        rel_b = self.wb_rel_bias[:, rel_idx].to(dtype=q_wb.dtype).unsqueeze(0).unsqueeze(2)
        wb_ctx = (
            F.scaled_dot_product_attention(q_wb, k_wb, v_wb, attn_mask=rel_b)
            .transpose(1, 2)
            .reshape(d)
        )
        return cast(torch.Tensor, self.wb_out(wb_ctx))

    def _compute_expr_ctx_single(
        self,
        dec_h: torch.Tensor,
        h_history: list[torch.Tensor],
        u_history: list[torch.Tensor],
    ) -> torch.Tensor:
        """Runtime per-byte causal cross-readout over bounded `(h_shifted, u_shifted)` cache."""
        d = self.cfg.d_model
        nh_e = self.expr_ctx_n_heads
        hd_e = d // nh_e
        h_items = h_history[-self.cfg.work_buffer_cap :] if h_history else [torch.zeros_like(dec_h)]
        L = len(h_items)
        u_items = self._align_wb_u_history(u_history, L, device=dec_h.device, dtype=dec_h.dtype)
        h_seq = scale_floor_norm(torch.stack(h_items, dim=0))
        u_seq = scale_floor_norm(torch.stack(u_items, dim=0))
        kv_mem = torch.cat([h_seq, u_seq], dim=-1).unsqueeze(0)  # (1, L, 2d)
        q_in = scale_floor_norm(dec_h).unsqueeze(0).unsqueeze(0)  # (1, 1, d)
        q_ec = self.expr_ctx_q(q_in).reshape(1, 1, nh_e, hd_e).transpose(1, 2)
        k_ec = self.expr_ctx_k(kv_mem).reshape(1, L, nh_e, hd_e).transpose(1, 2)
        v_ec = self.expr_ctx_v(kv_mem).reshape(1, L, nh_e, hd_e).transpose(1, 2)
        rel_idx = torch.arange(L - 1, -1, -1, device=q_ec.device, dtype=torch.long)
        rel_b = self.expr_ctx_rel_bias[:, rel_idx].to(dtype=q_ec.dtype).unsqueeze(0).unsqueeze(2)
        ec_ctx = (
            F.scaled_dot_product_attention(q_ec, k_ec, v_ec, attn_mask=rel_b)
            .transpose(1, 2)
            .reshape(d)
        )
        return cast(torch.Tensor, self.expr_ctx_out(ec_ctx))

    def decode_next_byte_logits(
        self,
        state: V5SubjectState,
        prev_byte_id: int,
        goal: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
    ) -> tuple[torch.Tensor, V5ExpressionState]:
        """Single byte step on independent expression plane `D` aligned with Stage-1 `wb_*` context."""
        base_h = self.common_group_readout(state.h, goal)
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
        if state.res_h:
            h_agg = h_agg + self.readout_res(torch.stack(state.res_h, dim=0).sum(dim=0))
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, goal)
        h_agg = h_agg + self.mem_readout_proj(
            self.read_evidence(state, goal, allowed_scopes=allowed_scopes)
        )
        w_agg = self.work_readout_proj(self.common_group_readout(state.w_work, goal))
        b_emb = self.expr_byte_emb(
            torch.tensor(int(prev_byte_id), device=h_agg.device, dtype=torch.long)
        )
        gru_in = torch.cat([b_emb, h_agg + w_agg, goal], dim=-1).unsqueeze(0)
        next_dec_h = self.expr_gru(gru_in, state.expr_state.dec_h.unsqueeze(0)).squeeze(0)
        dec_out = next_dec_h + self._compute_expr_ctx_single(
            next_dec_h, state.event_h_history, state.event_u_history
        )
        logits = self.expr_lm_head(dec_out)
        next_expr = V5ExpressionState(
            dec_h=next_dec_h,
            emitted_bytes=[*state.expr_state.emitted_bytes, int(prev_byte_id)],
            active=True,
        )
        return logits, next_expr

    def _forward_stage1_impl(
        self,
        byte_ids: torch.Tensor,
        *,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_x: torch.Tensor | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        if byte_ids.ndim != 2:
            raise ValueError(f"Expected 2D byte_ids (B, T), got {tuple(byte_ids.shape)}")
        bsz, seq_len = byte_ids.shape
        dev = byte_ids.device
        dt = self.lambdas.dtype
        c = self.cfg
        p_sz = c.patch_size

        # 1. Shared strictly causal UTF-8 patch encoder
        u_patches = self.text_organ.encode_patches(byte_ids, patch_size=p_sz)  # (B, N_p, d)
        n_patches = int(u_patches.shape[1])

        # 2. Batched EventJump across patches (3d fast slice or full-width 8d+p_drives path)
        d = c.d_model
        d3 = 3 * d
        G = c.n_groups
        scale = 1.0 / math.sqrt(d)
        grps = [cast(V5EventGroup, g) for g in self.groups]
        u_max = max(g.u_g for g in grps)
        same_u = all(g.u_g == u_max for g in grps)
        use_full_x = aux_x is not None or goal_vec is not None

        if goal_vec is not None:
            g_seq = (
                goal_vec.unsqueeze(1).expand(bsz, n_patches, d) if goal_vec.ndim == 2 else goal_vec
            ).to(device=dev, dtype=dt)
        else:
            g_seq = torch.zeros(bsz, n_patches, d, device=dev, dtype=dt)

        if use_full_x:
            aux_dim = 5 * d + c.p_drives
            aux_seq = (
                aux_x.to(device=dev, dtype=dt)
                if aux_x is not None
                else torch.zeros(bsz, n_patches, aux_dim, device=dev, dtype=dt)
            )
            if aux_seq.ndim == 2:
                aux_seq = aux_seq.unsqueeze(1).expand(bsz, n_patches, aux_dim)
            if aux_x is None and goal_vec is not None:
                aux_seq = torch.cat(
                    [
                        torch.zeros(bsz, n_patches, d, device=dev, dtype=dt),
                        g_seq,
                        torch.zeros(bsz, n_patches, 3 * d + c.p_drives, device=dev, dtype=dt),
                    ],
                    dim=-1,
                )
        else:
            aux_seq = torch.empty(0, device=dev, dtype=dt)

        def _pad_rows(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[0])
            return F.pad(t, (0, 0, 0, pad)) if pad > 0 else t

        def _pad_cols(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[1])
            return F.pad(t, (0, pad)) if pad > 0 else t

        def _pad_1d(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[0])
            return F.pad(t, (0, pad)) if pad > 0 else t

        def _expand_batch(t: torch.Tensor) -> torch.Tensor:
            t_dev = t.to(device=dev, dtype=dt)
            return t_dev.unsqueeze(0).expand(bsz, -1) if t_dev.ndim == 1 else t_dev

        K_w = torch.stack([g.k_proj.weight for g in grps], dim=0)  # (G, d, d)
        V_w = torch.stack([g.v_proj.weight for g in grps], dim=0)  # (G, d, d)
        x_slice = 8 * d + c.p_drives if use_full_x else d3
        q_slice = 3 * d if use_full_x else 2 * d
        Q_w = torch.stack([g.q_proj.weight[:, :q_slice] for g in grps], dim=0)
        L_w = torch.stack([g.L_proj.weight[:, :x_slice] for g in grps], dim=0)
        L_b_s = torch.stack([g.L_proj.bias for g in grps], dim=0)
        W_w = torch.stack([g.W_proj.weight[:, :x_slice] for g in grps], dim=0)
        W_b_s = torch.stack([g.W_proj.bias for g in grps], dim=0)

        if same_u:
            R_w = torch.stack([g.R[:, :x_slice] for g in grps], dim=0)
            W_out_s = torch.stack([g.W_out for g in grps], dim=0)
            W_in_s = torch.stack([g.W_in for g in grps], dim=0)
            C_w = torch.stack([g.C_proj[:, :x_slice] for g in grps], dim=0)
            c_bias_s = torch.stack([g.c_bias for g in grps], dim=0)
            P_s = torch.stack([g.P for g in grps], dim=0)
            b_s = 2.0 * torch.sigmoid(torch.stack([g.b_raw for g in grps], dim=0))
            eta_s = torch.sigmoid(torch.stack([g.eta_raw for g in grps], dim=0))
            u_mask: torch.Tensor | None = None
        else:
            R_w = torch.stack([_pad_rows(g.R[:, :x_slice], u_max) for g in grps], dim=0)
            W_out_s = torch.stack([_pad_cols(g.W_out, u_max) for g in grps], dim=0)
            W_in_s = torch.stack([_pad_rows(g.W_in, u_max) for g in grps], dim=0)
            C_w = torch.stack([_pad_rows(g.C_proj[:, :x_slice], u_max) for g in grps], dim=0)
            c_bias_s = torch.stack([_pad_1d(g.c_bias, u_max) for g in grps], dim=0)
            P_s = torch.stack([_pad_cols(g.P, u_max) for g in grps], dim=0)
            b_s = 2.0 * torch.sigmoid(torch.stack([_pad_1d(g.b_raw, u_max) for g in grps], dim=0))
            eta_s = torch.sigmoid(torch.stack([_pad_1d(g.eta_raw, u_max) for g in grps], dim=0))
            mask_rows = []
            for g in grps:
                row = torch.zeros(u_max, device=dev, dtype=dt)
                row[: g.u_g] = 1.0
                mask_rows.append(row)
            u_mask = torch.stack(mask_rows, dim=0).unsqueeze(0)  # (1, G, u_max)

        H = (
            torch.stack([_expand_batch(t) for t in init_h], dim=1)
            if init_h is not None
            else torch.zeros(bsz, G, d, device=dev, dtype=dt)
        )
        if init_z is not None:
            Z = torch.stack([_pad_cols(_expand_batch(t), u_max) for t in init_z], dim=1)
        else:
            Z = torch.zeros(bsz, G, u_max, device=dev, dtype=dt)
        if init_a is not None:
            A = torch.stack([_pad_cols(_expand_batch(t), u_max) for t in init_a], dim=1)
        else:
            A = torch.zeros(bsz, G, u_max, device=dev, dtype=dt)

        has_res = len(self.residual_groups) > 0
        res_states = (
            [torch.zeros(bsz, d, device=dev, dtype=dt) for _ in self.residual_groups]
            if has_res
            else []
        )
        res_seq_steps: list[torch.Tensor] = []

        # Fused static weight projections hoisted outside the patch recurrence loop:
        # 1) Fuse K, V, and Q_h into a single (G, 3*d, d) GEMM on H_n
        Q_h_w = Q_w[:, :, :d]
        KVQ_w = torch.cat([K_w, V_w, Q_h_w], dim=1)  # (G, 3*d, d)
        q_static = torch.einsum("bpd,gkd->bpgk", u_patches, Q_w[:, :, d : 2 * d])
        if use_full_x:
            q_static = q_static + torch.einsum("bpd,gkd->bpgk", g_seq, Q_w[:, :, 2 * d : 3 * d])

        # 2) Fuse R, C, L, W into a single (G, 2*u_max + 2*d, x_slice) GEMM and hoist u_patches/aux_seq
        X_all_w = torch.cat([R_w, C_w, L_w, W_w], dim=1)  # (G, 2*u_max + 2*d, x_slice)
        X_hm_w = torch.cat([X_all_w[:, :, :d], X_all_w[:, :, 2 * d : 3 * d]], dim=-1)
        x_static = torch.einsum("bpd,gkd->bpgk", u_patches, X_all_w[:, :, d : 2 * d])
        if use_full_x:
            x_static = x_static + torch.einsum("bpx,gkx->bpgk", aux_seq, X_all_w[:, :, 3 * d :])

        b_s_u = b_s.unsqueeze(0)
        eta_s_u = eta_s.unsqueeze(0)
        one_minus_eta_u = (1.0 - eta_s).unsqueeze(0)
        c_bias_u = c_bias_s.unsqueeze(0)
        L_b_u = L_b_s.unsqueeze(0)
        W_b_u = W_b_s.unsqueeze(0)

        H_steps: list[torch.Tensor] = []
        for p_idx in range(n_patches):
            res_delta: torch.Tensor | None = None
            if has_res:
                u_raw_p = u_patches[:, p_idx, :]
                res_d = torch.zeros(bsz, d, device=dev, dtype=dt)
                res_s = torch.zeros(bsz, d, device=dev, dtype=dt)
                for r_idx, rg_mod in enumerate(self.residual_groups):
                    rg = cast(V5AdditiveResidualGroup, rg_mod)
                    nxt_rh, d_rh = rg.step(res_states[r_idx], u_raw_p, dt=0.0)
                    res_states[r_idx] = nxt_rh
                    res_s = res_s + nxt_rh
                    res_d = res_d + d_rh
                res_delta = res_d
                res_seq_steps.append(res_s)

            H_n = scale_floor_norm(H)  # (B, G, d)
            kvq = torch.einsum("bgd,gkd->bgk", H_n, KVQ_w)  # (B, G, 3*d)
            K_st, V_st, q_h = kvq.chunk(3, dim=-1)
            q_all = q_h + q_static[:, p_idx]
            scores = torch.einsum("bjd,bgd->bgj", K_st, q_all) * scale
            attn = F.softmax(scores, dim=-1)  # (B, G, G)
            m_all = torch.einsum("bgj,bjd->bgd", attn, V_st)  # (B, G, d)

            hm_g = torch.cat([H_n, m_all], dim=-1)  # (B, G, 2*d)
            proj_all = torch.einsum("bgx,gkx->bgk", hm_g, X_hm_w) + x_static[:, p_idx]
            r_proj, c_proj, l_proj, w_proj = proj_all.split((u_max, u_max, d, d), dim=-1)

            z_lat = torch.einsum("bgu,gru->bgr", Z, W_out_s)
            v_all = r_proj + torch.einsum("bgr,gur->bgu", z_lat, W_in_s) - b_s_u * A
            c_all = torch.sigmoid(c_proj + c_bias_u)
            Z = c_all * Z + (1.0 - c_all) * torch.tanh(v_all)
            if u_mask is not None:
                Z = Z * u_mask
            A = one_minus_eta_u * A + eta_s_u * Z
            if u_mask is not None:
                A = A * u_mask
            ell_all = torch.sigmoid(l_proj + L_b_u)
            cand_pre = w_proj + W_b_u + torch.einsum("bgu,gdu->bgd", Z, P_s)
            if res_delta is not None:
                cand_pre = cand_pre + res_delta.unsqueeze(1)
            H = (1.0 - ell_all) * H + ell_all * torch.tanh(cand_pre)
            H_steps.append(H)

        # 3. Vectorized common-group readout across all patches at once + causal work_buffer attention
        H_all = torch.stack(H_steps, dim=1)  # (B, N_p, G, d)
        g_read_all = (
            g_seq.unsqueeze(2).expand(bsz, n_patches, G, d)
            if use_full_x
            else torch.zeros_like(H_all)
        )
        r_scores_all = self.readout_v(
            torch.tanh(self.readout_q(torch.cat([H_all, g_read_all], dim=-1)))
        ).squeeze(-1)
        r_weights_all = F.softmax(r_scores_all, dim=2).unsqueeze(-1)
        h_seq = (r_weights_all * H_all).sum(dim=2)  # (B, N_p, d)
        h_shifted = torch.cat(
            [torch.zeros(bsz, 1, d, device=dev, dtype=dt), h_seq[:, :-1, :]], dim=1
        )
        u_shifted = torch.cat(
            [torch.zeros(bsz, 1, d, device=dev, dtype=dt), u_patches[:, :-1, :]], dim=1
        )
        nh = self.wb_n_heads
        hd = d // nh
        h_wb_in = scale_floor_norm(h_shifted)
        u_wb_in = scale_floor_norm(u_shifted)
        q_wb = (
            (self.wb_q(h_wb_in) + self.wb_u_q(u_wb_in))
            .reshape(bsz, n_patches, nh, hd)
            .transpose(1, 2)
        )
        k_wb = (
            (self.wb_k(h_wb_in) + self.wb_u_k(u_wb_in))
            .reshape(bsz, n_patches, nh, hd)
            .transpose(1, 2)
        )
        v_wb = (
            (self.wb_v(h_wb_in) + self.wb_u_v(u_wb_in))
            .reshape(bsz, n_patches, nh, hd)
            .transpose(1, 2)
        )
        idx = torch.arange(n_patches, device=dev)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        wb_mask = (diff >= 0) & (diff < c.work_buffer_cap)  # Strict causal <= 64-patch window
        diff_clamped = diff.clamp(min=0, max=c.work_buffer_cap - 1)
        wb_neg_inf = torch.finfo(q_wb.dtype).min
        wb_attn_bias = torch.where(
            wb_mask.unsqueeze(0),
            self.wb_rel_bias[:, diff_clamped].to(dtype=q_wb.dtype),
            torch.full((), wb_neg_inf, device=dev, dtype=q_wb.dtype),
        ).unsqueeze(0)
        wb_ctx = (
            F.scaled_dot_product_attention(q_wb, k_wb, v_wb, attn_mask=wb_attn_bias)
            .transpose(1, 2)
            .reshape(bsz, n_patches, d)
        )
        h_enriched = h_shifted + self.wb_out(wb_ctx)
        if has_res:
            res_seq = torch.stack(res_seq_steps, dim=1)
            res_shifted = torch.cat(
                [torch.zeros(bsz, 1, d, device=dev, dtype=dt), res_seq[:, :-1, :]], dim=1
            )
            h_enriched = h_enriched + self.readout_res(res_shifted)
        h_per_byte = h_enriched.repeat_interleave(p_sz, dim=1)[:, :seq_len, :]  # (B, T, d)

        # 4. Fused cuDNN/native GRU sharing exact `self.expr_gru` weights + per-byte patch cross-readout
        b_embs = self.expr_byte_emb(byte_ids)  # (B, T, d)
        g_per_byte = (
            g_seq.repeat_interleave(p_sz, dim=1)[:, :seq_len, :]
            if use_full_x
            else torch.zeros(bsz, seq_len, d, device=dev, dtype=dt)
        )
        gru_in = torch.cat([b_embs, h_per_byte, g_per_byte], dim=-1)  # (B, T, 3d)
        h0 = torch.zeros(1, bsz, d, device=dev, dtype=dt)
        dec_seq, _ = torch._VF.gru(
            gru_in,
            h0,
            (
                self.expr_gru.weight_ih,
                self.expr_gru.weight_hh,
                self.expr_gru.bias_ih,
                self.expr_gru.bias_hh,
            ),
            True,
            1,
            0.0,
            self.training,
            False,
            True,
        )
        nh_e = self.expr_ctx_n_heads
        hd_e = d // nh_e
        kv_mem = torch.cat([h_wb_in, u_wb_in], dim=-1)  # (B, N_p, 2d)
        q_ec = (
            self.expr_ctx_q(scale_floor_norm(dec_seq))
            .reshape(bsz, seq_len, nh_e, hd_e)
            .transpose(1, 2)
        )
        k_ec = self.expr_ctx_k(kv_mem).reshape(bsz, n_patches, nh_e, hd_e).transpose(1, 2)
        v_ec = self.expr_ctx_v(kv_mem).reshape(bsz, n_patches, nh_e, hd_e).transpose(1, 2)
        patch_of_byte = torch.arange(seq_len, device=dev) // p_sz
        ec_diff = patch_of_byte.unsqueeze(1) - idx.unsqueeze(0)  # (T, N_p)
        ec_mask = (ec_diff >= 0) & (ec_diff < c.work_buffer_cap)
        ec_diff_clamped = ec_diff.clamp(min=0, max=c.work_buffer_cap - 1)
        ec_neg_inf = torch.finfo(q_ec.dtype).min
        ec_attn_bias = torch.where(
            ec_mask.unsqueeze(0),
            self.expr_ctx_rel_bias[:, ec_diff_clamped].to(dtype=q_ec.dtype),
            torch.full((), ec_neg_inf, device=dev, dtype=q_ec.dtype),
        ).unsqueeze(0)
        ec_ctx = (
            F.scaled_dot_product_attention(q_ec, k_ec, v_ec, attn_mask=ec_attn_bias)
            .transpose(1, 2)
            .reshape(bsz, seq_len, d)
        )
        dec_out = dec_seq + self.expr_ctx_out(ec_ctx)
        final_h = [H[:, gi, :] for gi in range(G)]
        final_z = [Z[:, gi, : grps[gi].u_g] for gi in range(G)]
        final_a = [A[:, gi, : grps[gi].u_g] for gi in range(G)]
        return cast(torch.Tensor, self.expr_lm_head(dec_out)), (final_h, final_z, final_a)

    def forward_stage1_byte_lm(
        self,
        byte_ids: torch.Tensor,
        *,
        aux_x: torch.Tensor | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly causal batched Stage-1 byte LM forward: `(B, T) -> (B, T, vocab_size)`."""
        logits, _ = self._forward_stage1_impl(byte_ids, aux_x=aux_x, goal_vec=goal_vec)
        return logits

    def forward_stage1_with_state(
        self,
        byte_ids: torch.Tensor,
        *,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_x: torch.Tensor | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        """Stateful Stage-1 forward returning `(logits, (final_h, final_z, final_a))`."""
        return self._forward_stage1_impl(
            byte_ids,
            init_h=init_h,
            init_z=init_z,
            init_a=init_a,
            aux_x=aux_x,
            goal_vec=goal_vec,
        )

    def forward_cross_event_window(
        self,
        events: list[dict[str, Any]],
        *,
        state: V5SubjectState | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, Any]:
        """#20: Joint differentiable cross-event window coupling `op_flow -> op_event_jump -> world/mem/expr`."""
        cur = self.init_state() if state is None else state
        dev, dt = self.device, self.lambdas.dtype
        zero_emb = torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        zero_drives = torch.zeros(self.cfg.p_drives, device=dev, dtype=dt)
        world_losses: list[torch.Tensor] = []
        lang_losses: list[torch.Tensor] = []
        mem_losses: list[torch.Tensor] = []

        for idx, ev in enumerate(events):
            delta_t = float(ev.get("dt", 0.0))
            u_n = cast(torch.Tensor, ev["u_n"]).to(device=dev, dtype=dt)
            goal = cast(torch.Tensor, ev.get("goal", zero_emb)).to(device=dev, dtype=dt)
            action = cast(torch.Tensor, ev.get("action", zero_emb)).to(device=dev, dtype=dt)
            drives = cast(torch.Tensor, ev.get("drives", zero_drives)).to(device=dev, dtype=dt)
            if delta_t > 0.0:
                h_dec = [
                    cur.mu_h[g] + torch.exp(-cur.gamma_h[g] * delta_t) * (cur.h[g] - cur.mu_h[g])
                    for g in range(self.cfg.n_groups)
                ]
                z_dec = [
                    cur.mu_z[g] + torch.exp(-cur.gamma_z[g] * delta_t) * (cur.z[g] - cur.mu_z[g])
                    for g in range(self.cfg.n_groups)
                ]
                a_dec = [
                    torch.exp(-cur.gamma_a[g] * delta_t) * cur.a[g]
                    for g in range(self.cfg.n_groups)
                ]
                res_dec = [
                    cur.res_h[r_idx]
                    * torch.exp(-F.softplus(cast(V5AdditiveResidualGroup, rg).decay_rate) * delta_t)
                    for r_idx, rg in enumerate(self.residual_groups)
                    if r_idx < len(cur.res_h)
                ]
                n_heads = len(self.K_heads)
                flow_decay = [math.exp(-self.deltas[j] * delta_t) for j in range(n_heads)]
                cur = V5SubjectState(
                    subject_id=cur.subject_id,
                    h=h_dec,
                    z=z_dec,
                    a=a_dec,
                    mu_h=cur.mu_h,
                    mu_z=cur.mu_z,
                    gamma_h=cur.gamma_h,
                    gamma_z=cur.gamma_z,
                    gamma_a=cur.gamma_a,
                    A=[cur.A[j] * flow_decay[j] for j in range(len(cur.A))],
                    B=[cur.B[j] * flow_decay[j] for j in range(len(cur.B))],
                    w_work=cur.w_work,
                    expr_state=cur.expr_state,
                    res_h=res_dec,
                    obj_slots=cur.obj_slots,
                    contributions=cur.contributions,
                    work_buffer=cur.work_buffer,
                    work_buffer_sources=cur.work_buffer_sources,
                    work_buffer_scopes=cur.work_buffer_scopes,
                    event_h_history=list(cur.event_h_history),
                    event_u_history=list(cur.event_u_history),
                    A_by_scope={
                        sc: [xs[j] * flow_decay[j] for j in range(min(len(xs), n_heads))]
                        for sc, xs in cur.A_by_scope.items()
                    },
                    B_by_scope={
                        sc: [xs[j] * flow_decay[j] for j in range(min(len(xs), n_heads))]
                        for sc, xs in cur.B_by_scope.items()
                    },
                    ridge_scales=list(cur.ridge_scales),
                    t_env=cur.t_env + delta_t,
                    event_seq=cur.event_seq,
                    compute_step=cur.compute_step,
                    enc_rev=cur.enc_rev,
                    seen_event_keys=set(cur.seen_event_keys),
                )

            cur = self.op_event_jump(
                cur,
                u_n=u_n,
                goal_n=goal,
                action_n=action,
                time_emb=cast(torch.Tensor, ev.get("time_emb", zero_emb)).to(device=dev, dtype=dt),
                source_emb=cast(torch.Tensor, ev.get("source_emb", zero_emb)).to(
                    device=dev, dtype=dt
                ),
                drives=drives,
                allowed_scopes=allowed_scopes,
                entity_obs=cast(torch.Tensor | None, ev.get("entity_obs")),
            )

            # Trainable evidence write-read gradient pathway (preserves graph across both memory & flow)
            if "evidence_vec" in ev:
                ev_vec = cast(torch.Tensor, ev["evidence_vec"]).to(device=dev, dtype=dt)
                ev_scope = str(ev.get("access_scope", "public"))
                ev_conf = max(0.0, float(ev.get("confidence", 1.0)))
                self._ensure_scope_buckets_(cur, ev_scope)
                ks, vs, ws = self.encode_record(ev_vec)
                next_A = list(cur.A)
                next_B = list(cur.B)
                next_A_sc = {sc: list(xs) for sc, xs in cur.A_by_scope.items()}
                next_B_sc = {sc: list(xs) for sc, xs in cur.B_by_scope.items()}
                for j in range(len(self.K_heads)):
                    sc_j = cur.ridge_scales[j] if j < len(cur.ridge_scales) else 1.0
                    w_live = ev_conf * ws[j] * sc_j
                    kk = torch.outer(ks[j], ks[j])
                    kv = torch.outer(ks[j], vs[j])
                    next_A[j] = next_A[j] + w_live * kk
                    next_B[j] = next_B[j] + w_live * kv
                    next_A_sc[ev_scope][j] = next_A_sc[ev_scope][j] + w_live * kk
                    next_B_sc[ev_scope][j] = next_B_sc[ev_scope][j] + w_live * kv
                cur = V5SubjectState(
                    subject_id=cur.subject_id,
                    h=cur.h,
                    z=cur.z,
                    a=cur.a,
                    mu_h=cur.mu_h,
                    mu_z=cur.mu_z,
                    gamma_h=cur.gamma_h,
                    gamma_z=cur.gamma_z,
                    gamma_a=cur.gamma_a,
                    A=next_A,
                    B=next_B,
                    w_work=cur.w_work,
                    expr_state=cur.expr_state,
                    res_h=cur.res_h,
                    obj_slots=cur.obj_slots,
                    contributions=cur.contributions,
                    work_buffer=cur.work_buffer,
                    work_buffer_sources=cur.work_buffer_sources,
                    work_buffer_scopes=cur.work_buffer_scopes,
                    event_h_history=cur.event_h_history,
                    event_u_history=cur.event_u_history,
                    A_by_scope=next_A_sc,
                    B_by_scope=next_B_sc,
                    ridge_scales=list(cur.ridge_scales),
                    last_identity_entropy_norm=cur.last_identity_entropy_norm,
                    last_identity_uncertain=cur.last_identity_uncertain,
                    exact_revocation_horizon_seq=cur.exact_revocation_horizon_seq,
                    exact_revocation_guaranteed=cur.exact_revocation_guaranteed,
                    evicted_contribution_count=cur.evicted_contribution_count,
                    param_unlearning_required=list(cur.param_unlearning_required),
                    t_env=cur.t_env,
                    event_seq=cur.event_seq,
                    compute_step=cur.compute_step,
                    enc_rev=cur.enc_rev,
                    seen_event_keys=set(cur.seen_event_keys),
                )

            if int(ev.get("work_microsteps", 0)) > 0:
                cur = self.op_work_step(
                    cur,
                    goal=goal,
                    source_mode=zero_emb,
                    n_microsteps=int(ev["work_microsteps"]),
                    allowed_scopes=allowed_scopes,
                    differentiable=True,
                    reset_work=(idx == 0),
                )

            if "target_u_next" in ev:
                pred_dt = float(ev.get("pred_horizon_dt", ev.get("true_duration_s", delta_t)))
                wp = self.predict_world(cur, goal, action, pred_dt, allowed_scopes=allowed_scopes)
                u_tgt = cast(torch.Tensor, ev["target_u_next"]).to(device=dev, dtype=dt)
                sq_err = (wp["head_u_next_means"] - u_tgt.unsqueeze(0)).pow(2)
                nll_pos = (
                    0.5
                    * (
                        torch.exp(-wp["head_u_next_logvars"]) * sq_err + wp["head_u_next_logvars"]
                    ).mean()
                    + 3.0
                )
                world_losses.append(F.mse_loss(wp["u_next_mean"], u_tgt) + 0.25 * nll_pos)
                if "true_duration_s" in ev:
                    _, d_loss = world_duration_target_and_loss(
                        wp["pred_log1p_duration"], float(ev["true_duration_s"])
                    )
                    world_losses.append(d_loss)
                if "outcome_target" in ev:
                    out_tgt = torch.tensor(int(ev["outcome_target"]), device=dev, dtype=torch.long)
                    world_losses.append(
                        F.cross_entropy(wp["outcome_logits"].unsqueeze(0), out_tgt.unsqueeze(0))
                    )

            if "mem_query" in ev and "mem_target" in ev:
                mq = cast(torch.Tensor, ev["mem_query"]).to(device=dev, dtype=dt)
                mt = cast(torch.Tensor, ev["mem_target"]).to(device=dev, dtype=dt)
                mr = self.read_evidence(cur, mq, allowed_scopes=allowed_scopes)
                mem_losses.append(F.mse_loss(mr, mt))

            if "byte_ids" in ev:
                b_seq = [int(b) for b in ev["byte_ids"]]
                expr_st = cur.expr_state
                for t_idx in range(max(0, len(b_seq) - 1)):
                    st_step = V5SubjectState(
                        subject_id=cur.subject_id,
                        h=cur.h,
                        z=cur.z,
                        a=cur.a,
                        mu_h=cur.mu_h,
                        mu_z=cur.mu_z,
                        gamma_h=cur.gamma_h,
                        gamma_z=cur.gamma_z,
                        gamma_a=cur.gamma_a,
                        A=cur.A,
                        B=cur.B,
                        w_work=cur.w_work,
                        expr_state=expr_st,
                        res_h=cur.res_h,
                        obj_slots=cur.obj_slots,
                        contributions=cur.contributions,
                        work_buffer=cur.work_buffer,
                        work_buffer_sources=cur.work_buffer_sources,
                        work_buffer_scopes=cur.work_buffer_scopes,
                        event_h_history=cur.event_h_history,
                        event_u_history=cur.event_u_history,
                        A_by_scope=cur.A_by_scope,
                        B_by_scope=cur.B_by_scope,
                        ridge_scales=cur.ridge_scales,
                        t_env=cur.t_env,
                        enc_rev=cur.enc_rev,
                    )
                    logits, expr_st = self.decode_next_byte_logits(
                        st_step, b_seq[t_idx], goal, allowed_scopes=allowed_scopes
                    )
                    tgt = torch.tensor(b_seq[t_idx + 1], device=dev, dtype=torch.long)
                    lang_losses.append(F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0)))
                cur.expr_state = expr_st

        l_world = (
            torch.stack(world_losses).mean()
            if world_losses
            else torch.zeros((), device=dev, dtype=dt)
        )
        l_lang = (
            torch.stack(lang_losses).mean()
            if lang_losses
            else torch.zeros((), device=dev, dtype=dt)
        )
        l_mem = (
            torch.stack(mem_losses).mean() if mem_losses else torch.zeros((), device=dev, dtype=dt)
        )
        total = l_world + l_lang + l_mem
        return {
            "loss": total,
            "l_world": l_world,
            "l_lang": l_lang,
            "l_mem": l_mem,
            "final_state": cur,
        }

    # =========================================================================
    # Growth, Equal-Standing Pruning & State Alignment (§41.11)
    # =========================================================================
    @torch.no_grad()
    def grow_units_v5_neutral_(
        self,
        group_idx: int,
        k_new: int,
        *,
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        grp = cast(V5EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        tag = f"g{group_idx}_b{len(self.growth_lineage)}"
        new_ids = grp.grow_units_v5_neutral_(
            k_new, birth_tag=tag, seed=seed, credit_directions=credit_directions
        )
        ev = {
            "op": "grow_units_v5_neutral",
            "group_idx": int(group_idx),
            "k_new": int(k_new),
            "new_unit_ids": new_ids,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def align_state_after_unit_growth(
        self, state: V5SubjectState, group_idx: int, k_new: int
    ) -> V5SubjectState:
        nxt = state.clone_detached()
        dt = nxt.z[group_idx].dtype
        dev = nxt.z[group_idx].device
        zeros = torch.zeros(k_new, device=dev, dtype=dt)
        nxt.z[group_idx] = torch.cat([nxt.z[group_idx], zeros])
        nxt.a[group_idx] = torch.cat([nxt.a[group_idx], zeros])
        nxt.mu_z[group_idx] = torch.cat([nxt.mu_z[group_idx], zeros])
        _, gz, ga = cast(V5EventGroup, self.groups[group_idx]).rates()
        nxt.gamma_z[group_idx] = gz.detach().clone()
        nxt.gamma_a[group_idx] = ga.detach().clone()
        return nxt

    @torch.no_grad()
    def prune_units_equal_standing_(
        self,
        group_idx: int,
        unit_scores: torch.Tensor,
        *,
        prune_k: int = 0,
        threshold: float | None = None,
        min_units: int = 8,
    ) -> dict[str, Any]:
        """Retire weakest units across BOTH existing base units and newly grown units."""
        grp = cast(V5EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        before_u = grp.u_g
        scores = unit_scores.detach().reshape(-1)
        if scores.shape[0] != before_u:
            raise ValueError(f"Expected {before_u} unit_scores, got {scores.shape[0]}")
        max_removable = max(0, before_u - max(1, min_units))
        if max_removable == 0:
            return {
                "op": "prune_units_equal_standing",
                "group_idx": int(group_idx),
                "removed_unit_ids": [],
                "keep_indices": list(range(before_u)),
                "before_params": before_params,
                "after_params": before_params,
            }
        order = torch.argsort(scores, dim=0, descending=False).tolist()
        selected: list[int] = []
        if threshold is not None:
            for idx in order:
                if float(scores[idx].item()) < float(threshold) and len(selected) < max_removable:
                    selected.append(int(idx))
        if prune_k > 0 and len(selected) < min(prune_k, max_removable):
            target_k = min(prune_k, max_removable)
            for idx in order:
                if int(idx) not in selected:
                    selected.append(int(idx))
                if len(selected) >= target_k:
                    break
        remove_set = set(selected)
        keep_indices = [i for i in range(before_u) if i not in remove_set]
        removed_ids = grp.retire_and_compact_units_(selected, min_units=min_units)
        ev = {
            "op": "prune_units_equal_standing",
            "group_idx": int(group_idx),
            "removed_unit_ids": removed_ids,
            "removed_indices": sorted(remove_set),
            "keep_indices": keep_indices,
            "before_u_g": before_u,
            "after_u_g": grp.u_g,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def align_state_after_unit_pruning(
        self, state: V5SubjectState, group_idx: int, keep_indices: Sequence[int]
    ) -> V5SubjectState:
        nxt = state.clone_detached()
        keep_t = torch.tensor(list(keep_indices), device=nxt.z[group_idx].device, dtype=torch.long)
        nxt.z[group_idx] = nxt.z[group_idx].index_select(0, keep_t).clone()
        nxt.a[group_idx] = nxt.a[group_idx].index_select(0, keep_t).clone()
        nxt.mu_z[group_idx] = nxt.mu_z[group_idx].index_select(0, keep_t).clone()
        _, gz, ga = cast(V5EventGroup, self.groups[group_idx]).rates()
        nxt.gamma_z[group_idx] = gz.detach().clone()
        nxt.gamma_a[group_idx] = ga.detach().clone()
        return nxt

    @torch.no_grad()
    def align_state_after_evidence_head_growth(
        self, state: V5SubjectState, *, n_added: int = 1
    ) -> V5SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        for _ in range(max(0, int(n_added))):
            nxt.A.append(torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt))
            nxt.B.append(torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt))
            for sc in nxt.A_by_scope:
                nxt.A_by_scope[sc].append(
                    torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                )
                nxt.B_by_scope[sc].append(
                    torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                )
            nxt.ridge_scales.append(1.0)
        return nxt

    @torch.no_grad()
    def align_state_after_residual_group_growth(
        self, state: V5SubjectState, *, n_added: int = 1
    ) -> V5SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        for _ in range(max(0, int(n_added))):
            nxt.res_h.append(torch.zeros(self.cfg.d_model, device=dev, dtype=dt))
        return nxt

    @torch.no_grad()
    def grow_residual_group_neutral_(self, tau_init: float = 32.0) -> dict[str, Any]:
        before_params = self.count_parameters()
        rg = V5AdditiveResidualGroup(
            self.cfg.d_model, tau_init=tau_init, dtype=self.lambdas.dtype
        ).to(self.device)
        self.residual_groups.append(rg)
        ev = {
            "op": "grow_residual_group_neutral",
            "tau_init": float(tau_init),
            "n_residual_groups": len(self.residual_groups),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    # =========================================================================
    # Capsule Serialization & Recovery (§41.10, §41.14)
    # =========================================================================
    def export_capsule(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "cfg": self.cfg.to_dict(),
            "group_units": [cast(V5EventGroup, g).u_g for g in self.groups],
            "group_unit_ids": [list(cast(V5EventGroup, g).unit_ids) for g in self.groups],
            "n_residual_groups": len(self.residual_groups),
            "n_evidence_heads": len(self.K_heads),
            "deltas": list(self.deltas),
            "growth_lineage": copy.deepcopy(self.growth_lineage),
            "dtype": str(self.lambdas.dtype),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_capsule(
        cls, cap: dict[str, Any], *, device: torch.device | str = "cpu"
    ) -> TaijiEventGraphV5:
        if cap.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported capsule schema: {cap.get('schema')}")
        dt_str = str(cap.get("dtype", "torch.float32"))
        dtype = torch.float64 if "float64" in dt_str else torch.float32
        cfg = V5GraphConfig.from_dict(cap["cfg"])
        model = cls(cfg, dtype=dtype).to(device)
        for i, target_u in enumerate(cap.get("group_units", [])):
            grp = cast(V5EventGroup, model.groups[i])
            t_u = int(target_u)
            if t_u > grp.u_g:
                grp.grow_units_v5_neutral_(t_u - grp.u_g)
            elif t_u < grp.u_g:
                grp.retire_and_compact_units_(list(range(t_u, grp.u_g)), min_units=max(1, t_u))
            if i < len(cap.get("group_unit_ids", [])):
                grp.unit_ids = list(cap["group_unit_ids"][i])
        for _ in range(int(cap.get("n_residual_groups", 0))):
            model.grow_residual_group_neutral_()
        target_heads = int(cap.get("n_evidence_heads", len(model.K_heads)))
        cap_deltas = list(cap.get("deltas", []))
        while len(model.K_heads) < target_heads:
            d_init = (
                float(cap_deltas[len(model.K_heads)])
                if len(cap_deltas) > len(model.K_heads)
                else 0.0
            )
            model.grow_evidence_head_neutral_(delta_init=d_init)
        # Neutral backward-compatible load (`strict=False` lets older v5 checkpoints inherit zero-init #1/#2 extensions)
        model.load_state_dict(cap["state_dict"], strict=False)
        model.growth_lineage = copy.deepcopy(cap.get("growth_lineage", []))
        model._last_enc_digest = model.encoder_param_digest()
        return model

    @torch.no_grad()
    def grow_evidence_head_neutral_(self, *, delta_init: float = 0.0) -> dict[str, Any]:
        """#21: Append a new evidence head with zero-init `r_e_out` cols (zero perturbation + nonzero grad)."""
        dev, dt = self.device, self.lambdas.dtype
        c = self.cfg
        before_params = self.count_parameters()
        self.K_heads.append(nn.Linear(c.d_model, c.mem_k, bias=False, dtype=dt).to(dev))
        self.V_heads.append(nn.Linear(c.d_model, c.mem_v, bias=False, dtype=dt).to(dev))
        self.Q_heads.append(nn.Linear(c.d_model, c.mem_k, bias=False, dtype=dt).to(dev))
        self.write_heads.append(nn.Linear(c.d_model, 1, dtype=dt).to(dev))
        new_lam = torch.cat([self.lambdas.detach(), torch.tensor([0.25], device=dev, dtype=dt)])
        self.lambdas = nn.Parameter(new_lam)
        self.deltas = (*self.deltas, float(delta_init))
        old_in = self.r_e_out.in_features
        new_in = old_in + c.mem_v
        new_out = nn.Linear(new_in, c.d_model, dtype=dt).to(dev)
        new_out.weight.zero_()
        new_out.weight[:, :old_in].copy_(self.r_e_out.weight.detach())
        new_out.bias.copy_(self.r_e_out.bias.detach())
        self.r_e_out = new_out
        ev = {
            "op": "grow_evidence_head_neutral",
            "n_evidence_heads": len(self.K_heads),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    def save_subject(self, path: str | Path, state: V5SubjectState) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"capsule": self.export_capsule(), "state": state.to_dict()}, p)
        return p

    @classmethod
    def load_subject(
        cls, path: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[TaijiEventGraphV5, V5SubjectState]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls.from_capsule(payload["capsule"], device=device)
        state = V5SubjectState.from_dict(
            payload["state"], device=model.device, dtype=model.lambdas.dtype
        )
        return model, state


# =============================================================================
# §41.9 Semi-Markov Credit & Stage-1 Annealed v4->v5 Language Distillation
# =============================================================================
def compute_semimarkov_advantage(
    *,
    receipts: list[tuple[float, float, float]],  # (reward, dt_since_start, compute_to_i)
    dt_total: float,
    compute_total: float,
    real_cost: float,
    v_curr: torch.Tensor,
    v_next: torch.Tensor,
    done: bool,
    beta_time: float = 0.05,
    beta_compute: float = 0.01,
) -> tuple[torch.Tensor, float]:
    """§41.9 semi-Markov double-discounted return & advantage."""
    gamma_n = math.exp(
        -max(0.0, beta_time) * max(0.0, dt_total)
        - max(1e-9, beta_compute) * max(0.0, compute_total)
    )
    ret = 0.0
    for r_i, dt_i, c_i in receipts:
        ret += math.exp(-beta_time * max(0.0, dt_i) - beta_compute * max(0.0, c_i)) * float(r_i)
    ret -= float(real_cost)
    bootstrap = 0.0 if done else gamma_n * v_next.detach()
    adv = (ret + bootstrap) - v_curr
    return adv, gamma_n


def annealed_distill_alpha(
    step: int,
    total_steps: int,
    *,
    alpha_start: float = 0.5,
    anneal_end_frac: float = 0.5,
) -> float:
    """Linearly anneal `v4 -> v5` Stage-1 language soft-target weight down to 0.0."""
    if total_steps <= 0 or alpha_start <= 0.0:
        return 0.0
    cutoff = max(1.0, float(total_steps) * float(anneal_end_frac))
    if step >= cutoff:
        return 0.0
    return float(alpha_start) * (1.0 - float(step) / cutoff)


def compute_stage1_annealed_byte_distill_loss(
    v5_logits: torch.Tensor,
    target_bytes: torch.Tensor,
    v4_teacher_logits: torch.Tensor | None,
    *,
    alpha: float,
    temperature: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Stage-1 language-only annealed distillation (`v4` teacher logits -> `v5` byte logits).

    Strictly limited to byte output distribution; NEVER aligns `H`, `M_E`, `W`, or policy heads.
    When `alpha <= 0.0` or `v4_teacher_logits is None`, reduces to pure ground-truth byte CE.
    """
    ce = F.cross_entropy(v5_logits.reshape(-1, v5_logits.shape[-1]), target_bytes.reshape(-1))
    if v4_teacher_logits is None or alpha <= 0.0:
        zero = torch.zeros_like(ce)
        return {"loss": ce, "ce_loss": ce, "kl_loss": zero}
    t = float(max(temperature, 1e-3))
    v_common = min(int(v5_logits.shape[-1]), int(v4_teacher_logits.shape[-1]))
    s_flat = v5_logits[..., :v_common].reshape(-1, v_common).float()
    t_flat = v4_teacher_logits[..., :v_common].detach().reshape(-1, v_common).float()
    log_p_v5 = F.log_softmax(s_flat / t, dim=-1)
    p_v4 = F.softmax(t_flat / t, dim=-1)
    kl = F.kl_div(log_p_v5, p_v4, reduction="batchmean") * (t * t)
    a = float(min(max(alpha, 0.0), 1.0))
    total = (1.0 - a) * ce + a * kl.to(dtype=ce.dtype)
    return {"loss": total, "ce_loss": ce, "kl_loss": kl.to(dtype=ce.dtype)}


# =============================================================================
# §41.16 #7, #14, #16, #21: Duration Domain, Ridge Scaling, Option Losses & Credit
# =============================================================================
def world_duration_target_and_loss(
    pred_log1p_duration: torch.Tensor,
    true_duration_s: float,
    *,
    time_unit_s: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """#7: Domain-safe duration regression `log1p(max(0, duration) / time_unit)` (valid at 0s)."""
    target_val = math.log1p(max(0.0, float(true_duration_s)) / max(1e-6, float(time_unit_s)))
    target = torch.tensor(
        target_val, device=pred_log1p_duration.device, dtype=pred_log1p_duration.dtype
    )
    return target, F.smooth_l1_loss(pred_log1p_duration, target)


def scale_ridge_stats(
    A_j: torch.Tensor, B_j: torch.Tensor, lam: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """#14: Equation-preserving ridge scaling `(alpha*A, alpha*B, alpha*lam)` keeps `F` invariant."""
    a = max(1e-9, float(alpha))
    return A_j * a, B_j * a, lam * a


def ridge_condition_number(A_j: torch.Tensor, lam: torch.Tensor) -> float:
    """#14: Monitor condition number of `(lam * I + A_j)` to detect numerical ill-conditioning."""
    eye = torch.eye(A_j.shape[0], device=A_j.device, dtype=A_j.dtype)
    return float(torch.linalg.cond(lam * eye + A_j).item())


def compute_v5_option_losses(
    *,
    opt_out: dict[str, torch.Tensor],
    chosen_idx: int,
    td_target_detached: torch.Tensor,
    failed_within_horizon: float,
    term_action: float,
    cont_return_detached: torch.Tensor,
    entropy_coef: float = 0.01,
    importance_weight: torch.Tensor | float = 1.0,
    term_option_idx: int | None = None,
) -> dict[str, torch.Tensor]:
    """#16/#17/#19: Closed computational graph for `V(s)`, `Q_chosen`, `risk` (BCE), joint `pi`, and `A_term`."""
    v_curr = opt_out["value"]
    td_tgt = td_target_detached.detach()
    is_w = (
        importance_weight.detach()
        if isinstance(importance_weight, torch.Tensor)
        else torch.tensor(float(importance_weight), device=v_curr.device, dtype=v_curr.dtype)
    )
    adv = td_tgt - v_curr
    l_value = is_w * adv.pow(2)
    l_q = is_w * (opt_out["q"][chosen_idx] - td_tgt).pow(2)
    risk_target = torch.tensor(
        float(failed_within_horizon), device=v_curr.device, dtype=v_curr.dtype
    )
    l_risk = is_w * F.binary_cross_entropy_with_logits(opt_out["risk"][chosen_idx], risk_target)
    probs = opt_out["probs"].clamp(min=1e-9)
    ent = -(probs * probs.log()).sum()
    joint_lp = opt_out.get("joint_log_prob", torch.log(probs[chosen_idx]))
    l_policy = -is_w * joint_lp * adv.detach() - float(entropy_coef) * ent
    a_cont = cont_return_detached.detach() - v_curr.detach()
    b_t = torch.tensor(float(term_action), device=v_curr.device, dtype=v_curr.dtype)
    t_idx = chosen_idx if term_option_idx is None else int(term_option_idx)
    beta_raw = (
        opt_out["beta_term_all"][t_idx] if "beta_term_all" in opt_out else opt_out["beta_term"]
    )
    beta = beta_raw.clamp(min=1e-6, max=1.0 - 1e-6)
    log_bern = b_t * torch.log(beta) + (1.0 - b_t) * torch.log(1.0 - beta)
    term_adv = (1.0 - 2.0 * b_t) * a_cont
    l_term = -is_w * log_bern * term_adv
    total = l_value + l_q + l_risk + l_policy + l_term
    return {
        "loss": total,
        "l_value": l_value,
        "l_q": l_q,
        "l_risk": l_risk,
        "l_policy": l_policy,
        "l_term": l_term,
    }


def compute_group_growth_credit(
    deltas: torch.Tensor,
    inputs: torch.Tensor,
    *,
    energy_threshold: float = 0.85,
    max_rank: int = 16,
) -> dict[str, Any]:
    """#21: Explicit growth credit `C_g = sum_n delta_gn x_gn^T` and SVD rank budget allocation."""
    c_mat = deltas.T @ inputs  # (d, x_dim)
    u, s, _ = torch.linalg.svd(c_mat.float(), full_matrices=False)
    energy = s.pow(2)
    total = float(energy.sum().item())
    if total <= 1e-12:
        return {"credit_matrix": c_mat, "allocated_rank": 0, "directions": u[:, :0]}
    cum = torch.cumsum(energy, dim=0) / total
    hit = int((cum < energy_threshold).sum().item()) + 1
    rank = min(max(1, hit), max_rank, int(u.shape[1]))
    return {"credit_matrix": c_mat, "allocated_rank": rank, "directions": u[:, :rank]}
