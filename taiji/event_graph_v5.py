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
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V5EvidenceContribution:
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
    t_env: float = 0.0
    event_seq: int = 0
    compute_step: int = 0
    enc_rev: int = 1
    seen_event_keys: set[tuple[str, int]] = field(default_factory=set)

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
        self, k_new: int, *, birth_tag: str = "b", seed: int = 41
    ) -> list[str]:
        """§41.11 double-neutral birth: R_new=0, W_in_new=0, M_z_new=0, P_new orthonormal."""
        if k_new <= 0:
            return []
        dev = self.R.device
        dt = self.R.dtype
        old_u = self.u_g
        new_u = old_u + k_new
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
        self.gamma_z_raw = _pad_1d(self.gamma_z_raw, 0.0)
        self.gamma_a_raw = _pad_1d(self.gamma_a_raw, 0.0)

        new_ids = [f"{birth_tag}/{i}" for i in range(k_new)]
        self.unit_ids.extend(new_ids)
        self.u_g = new_u
        return new_ids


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

        self.growth_lineage: list[dict[str, Any]] = []
        self._last_enc_digest: str = self.encoder_param_digest()

    # =========================================================================
    # §41.16 #1 Common Readout, #2 Object Binding, #13 enc_rev & #14 Scaling
    # =========================================================================
    def common_group_readout(
        self, h_list: list[torch.Tensor], goal: torch.Tensor | None = None
    ) -> torch.Tensor:
        """#1: Group-count-invariant readout; returns explicit zero vector on empty `h_list`."""
        dev, dt = self.device, self.lambdas.dtype
        if not h_list:
            return torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        H = torch.stack(h_list, dim=0)  # (G, d)
        g_vec = goal if goal is not None else torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        g_rep = g_vec.unsqueeze(0).expand(H.shape[0], -1)
        scores = self.readout_v(torch.tanh(self.readout_q(torch.cat([H, g_rep], dim=-1)))).squeeze(
            -1
        )
        weights = F.softmax(scores, dim=0)
        return cast(torch.Tensor, (weights.unsqueeze(-1) * H).sum(dim=0))

    def bind_objects(
        self,
        slots: torch.Tensor | None,
        entity_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """#2: Competitive slot attention binding (`entity_obs`: `(N, d)` -> updated `(K_obj, d)`)."""
        S = self.obj_slot_init if slots is None else slots
        K = self.obj_k(entity_obs)  # (N, d)
        Q = self.obj_q(S)  # (K_obj, d)
        V = self.obj_v(entity_obs)  # (N, d)
        attn_logits = (Q @ K.T) / math.sqrt(self.cfg.d_model)  # (K_obj, N)
        # Competition across slots so distinct entities bind to distinct slots
        slot_probs = F.softmax(attn_logits, dim=0)  # (K_obj, N)
        denom = slot_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        updates = (slot_probs @ V) / denom  # (K_obj, d)
        next_slots = self.obj_gru(updates, S)
        # Identity uncertainty via normalized slot assignment entropy
        ent = -(slot_probs * (slot_probs.clamp(min=1e-9)).log()).sum(dim=0).mean()
        max_ent = math.log(max(2, self.n_obj_slots))
        norm_ent = float(ent.item()) / max_ent
        return next_slots, {
            "slot_probs": slot_probs,
            "identity_entropy_norm": norm_ent,
            "identity_uncertain": norm_ent > 0.85,
        }

    def read_object_relations(self, slots: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """#2: Query-conditioned relation readout from bound object slots (zero-init neutral)."""
        q = self.obj_rel_q(query)  # (d,)
        w = F.softmax((slots @ q) / math.sqrt(self.cfg.d_model), dim=0)
        pooled = (w.unsqueeze(-1) * slots).sum(dim=0)
        return cast(torch.Tensor, self.obj_rel_out(pooled))

    def encoder_param_names(self) -> list[str]:
        """#13: Exhaustive list of parameters whose update invalidates `enc_rev`."""
        prefixes = ("text_organ.", "phi_enc.", "K_heads.", "V_heads.", "write_heads.", "lambdas")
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
        A = [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(c.n_evidence_heads)]
        B = [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(c.n_evidence_heads)]
        w_work = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        res_h = [
            torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(len(self.residual_groups))
        ]
        expr = V5ExpressionState(dec_h=torch.zeros(c.d_model, device=dev, dtype=dt))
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
        )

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
        for j in range(self.cfg.n_evidence_heads):
            decay = math.exp(-self.deltas[j] * dt)
            nxt.A[j] = state.A[j] * decay
            nxt.B[j] = state.B[j] * decay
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
        ks = [bound_vec(self.K_heads[j](phi)) for j in range(self.cfg.n_evidence_heads)]
        vs = [bound_vec(self.V_heads[j](phi)) for j in range(self.cfg.n_evidence_heads)]
        ws = [
            torch.sigmoid(self.write_heads[j](phi)).squeeze(-1)
            for j in range(self.cfg.n_evidence_heads)
        ]
        return ks, vs, ws

    def solve_F(self, A_j: torch.Tensor, B_j: torch.Tensor, head_idx: int) -> torch.Tensor:
        lam = torch.clamp(self.lambdas[head_idx], min=self.cfg.lambda_min)
        eye = torch.eye(self.cfg.mem_k, device=A_j.device, dtype=A_j.dtype)
        L = torch.linalg.cholesky(lam * eye + A_j)
        return torch.cholesky_solve(B_j, L)

    def _rebuild_evidence_stats_(self, state: V5SubjectState) -> None:
        """Exact rebuild from active contributions (used on Cholesky SPD fallback)."""
        dev, dt = self.device, self.lambdas.dtype
        for j in range(self.cfg.n_evidence_heads):
            state.A[j] = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
            state.B[j] = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
        for c in state.contributions:
            if not c.active or c.enc_rev != state.enc_rev:
                continue
            dt_i = max(0.0, state.t_env - c.t_i)
            w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i)
            state.A[c.head_id] = state.A[c.head_id] + w_now * torch.outer(c.k, c.k)
            state.B[c.head_id] = state.B[c.head_id] + w_now * torch.outer(c.k, c.v)

    def op_evidence_edit(
        self,
        state: V5SubjectState,
        *,
        action: Literal["add", "revoke", "reweight", "fact_update", "delete"],
        record_id: str = "",
        revision: int = 1,
        source_kind: str = "external_observation",
        raw_vec: torch.Tensor | None = None,
        confidence: float = 1.0,
        dependencies: tuple[str, ...] = (),
        new_weight_scale: float = 1.0,
        access_scope: str = "public",
        origin_source_id: str = "",
        supersedes_record_id: str = "",
    ) -> tuple[V5SubjectState, dict[str, Any]]:
        """Transactional evidence edit: add, fact_update, revoke, delete, reweight (§41.16 #9/#11/#12)."""
        nxt = state.clone_detached()
        if action in ("add", "fact_update"):
            if raw_vec is None:
                raise ValueError(f"raw_vec is required for action='{action}'")
            key = (str(record_id), int(revision))
            if key in nxt.seen_event_keys:
                return nxt, {"op": action, "deduplicated": True}
            # #11: Same-origin repost / self-summary / history replay gets 0.0 extra weight
            origin = origin_source_id or record_id
            is_repost = source_kind in ("self_summary", "history_replay") or any(
                c.active and c.origin_source_id == origin and c.record_id != record_id
                for c in nxt.contributions
            )
            if action == "fact_update" and supersedes_record_id:
                for c in nxt.contributions:
                    if c.active and c.record_id == supersedes_record_id:
                        dt_i = max(0.0, nxt.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i)
                        nxt.A[c.head_id] = nxt.A[c.head_id] - w_now * torch.outer(c.k, c.k)
                        nxt.B[c.head_id] = nxt.B[c.head_id] - w_now * torch.outer(c.k, c.v)
                        c.active = False
                        c.superseded_by = str(record_id)
            nxt.seen_event_keys.add(key)
            ks, vs, ws = self.encode_record(raw_vec)
            eff_conf = 0.0 if is_repost else max(0.0, float(confidence))
            for j in range(len(self.K_heads)):
                w_val = float(eff_conf * ws[j].detach().item())
                kd, vd = ks[j].detach(), vs[j].detach()
                nxt.A[j] = nxt.A[j] + w_val * torch.outer(kd, kd)
                nxt.B[j] = nxt.B[j] + w_val * torch.outer(kd, vd)
                nxt.contributions.append(
                    V5EvidenceContribution(
                        record_id=str(record_id),
                        revision=int(revision),
                        source_kind=str(source_kind),
                        enc_rev=nxt.enc_rev,
                        head_id=j,
                        k=kd,
                        v=vd,
                        w=w_val,
                        t_i=nxt.t_env,
                        dependencies=tuple(dependencies),
                        active=True,
                        access_scope=str(access_scope),
                        origin_source_id=str(origin),
                    )
                )
            return nxt, {
                "op": action,
                "deduplicated": False,
                "repost_suppressed": is_repost,
                "record_id": record_id,
            }

        if action in ("revoke", "delete"):
            revoked_count = 0
            remaining_contribs: list[V5EvidenceContribution] = []
            for c in nxt.contributions:
                matched = (
                    (source_kind and c.source_kind == source_kind)
                    or (record_id and (c.record_id == record_id or record_id in c.dependencies))
                    or (
                        access_scope
                        and action == "revoke"
                        and c.access_scope == access_scope
                        and not source_kind
                        and not record_id
                    )
                )
                if matched:
                    if c.active:
                        dt_i = max(0.0, nxt.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i)
                        nxt.A[c.head_id] = nxt.A[c.head_id] - w_now * torch.outer(c.k, c.k)
                        nxt.B[c.head_id] = nxt.B[c.head_id] - w_now * torch.outer(c.k, c.v)
                        c.active = False
                        revoked_count += 1
                    if action == "delete":
                        # #12: Hard delete erases vector & contribution completely (never retained)
                        c.k.zero_()
                        c.v.zero_()
                        continue
                remaining_contribs.append(c)
            nxt.contributions = remaining_contribs

            kept_buf, kept_src = [], []
            for bv, srcs in zip(nxt.work_buffer, nxt.work_buffer_sources, strict=True):
                if (source_kind and source_kind in srcs) or (record_id and record_id in srcs):
                    continue
                kept_buf.append(bv)
                kept_src.append(srcs)
            nxt.work_buffer = kept_buf
            nxt.work_buffer_sources = kept_src

            rebuilt = False
            for j in range(len(self.K_heads)):
                try:
                    self.solve_F(nxt.A[j], nxt.B[j], j)
                except RuntimeError:
                    self._rebuild_evidence_stats_(nxt)
                    rebuilt = True
                    break
            return nxt, {"op": action, "revoked_contributions": revoked_count, "rebuilt": rebuilt}

        if action == "reweight":
            reweighted = 0
            for c in nxt.contributions:
                if c.active and (
                    (source_kind and c.source_kind == source_kind)
                    or (record_id and c.record_id == record_id)
                ):
                    dt_i = max(0.0, nxt.t_env - c.t_i)
                    decay = math.exp(-self.deltas[c.head_id] * dt_i)
                    new_w = max(0.0, c.w * float(new_weight_scale))
                    delta_w = (new_w - c.w) * decay
                    nxt.A[c.head_id] = nxt.A[c.head_id] + delta_w * torch.outer(c.k, c.k)
                    nxt.B[c.head_id] = nxt.B[c.head_id] + delta_w * torch.outer(c.k, c.v)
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
        """#9: Scope-isolated evidence read; when `allowed_scopes` is set, builds stats strictly from authorized scopes."""
        dev, dt = self.device, self.lambdas.dtype
        reads = []
        for j in range(len(self.K_heads)):
            if allowed_scopes is None:
                A_j, B_j = state.A[j], state.B[j]
            else:
                A_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                B_j = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if c.active and c.head_id == j and c.access_scope in allowed_scopes:
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i)
                        A_j = A_j + w_now * torch.outer(c.k, c.k)
                        B_j = B_j + w_now * torch.outer(c.k, c.v)
            F_j = self.solve_F(A_j, B_j, j)
            q_j = bound_vec(self.Q_heads[j](query))
            reads.append(F_j.T @ q_j)
        return cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))

    def read_evidence_support_sets(
        self,
        state: V5SubjectState,
        query: torch.Tensor,
        support_sets: list[set[str]],
    ) -> list[dict[str, Any]]:
        """§41.6 conflict-isolated query-side reads over up to `max_support_sets` record subsets."""
        out: list[dict[str, Any]] = []
        dev, dt = self.device, self.lambdas.dtype
        for subset in support_sets[: self.cfg.max_support_sets]:
            reads = []
            for j in range(self.cfg.n_evidence_heads):
                A_l = torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                B_l = torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if c.active and c.head_id == j and c.record_id in subset:
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i)
                        A_l = A_l + w_now * torch.outer(c.k, c.k)
                        B_l = B_l + w_now * torch.outer(c.k, c.v)
                F_l = self.solve_F(A_l, B_l, j)
                q_j = bound_vec(self.Q_heads[j](query))
                reads.append(F_l.T @ q_j)
            out.append(
                {
                    "support_record_ids": sorted(subset),
                    "read_vec": self.r_e_out(torch.cat(reads, dim=-1)),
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
    ) -> V5SubjectState:
        """Synchronous observation jump using pre-jump `h^-` snapshot (`ell_g` independent of `dt`)."""
        r_e = self.read_evidence(state, goal_n, allowed_scopes=allowed_scopes)
        next_obj_slots, _ = self.bind_objects(state.obj_slots, u_n.unsqueeze(0))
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
        allowed_scopes: set[str] | None = None,
    ) -> V5SubjectState:
        """Goal-conditioned GRU microsteps on `W`; strictly zero mutation to `H/Z/A/M_E/t_env`."""
        nxt = state.clone_detached()
        r_e = self.read_evidence(nxt, goal, allowed_scopes=allowed_scopes).detach()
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
            nxt.work_buffer.append(nxt.w_work[0].detach().clone())
            nxt.work_buffer_sources.append(tuple(dep_sources))
            if len(nxt.work_buffer) > self.cfg.work_buffer_cap:
                nxt.work_buffer = nxt.work_buffer[-self.cfg.work_buffer_cap :]
                nxt.work_buffer_sources = nxt.work_buffer_sources[-self.cfg.work_buffer_cap :]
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
    ) -> dict[str, torch.Tensor]:
        """Select legal option via conditioned policy `pi(o|s)`, value `V(s)`, termination `beta`."""
        h_agg = self.common_group_readout(state.h, goal)
        if state.obj_slots is not None:
            g_q = goal if goal is not None else torch.zeros_like(h_agg)
            h_agg = h_agg + self.read_object_relations(state.obj_slots, g_q)
        w_agg = self.common_group_readout(state.w_work, goal)
        scalars = torch.tensor(
            [float(time_remaining), float(uncertainty), float(memory_pressure)],
            device=h_agg.device,
            dtype=h_agg.dtype,
        )
        s = self.opt_state_enc(torch.cat([h_agg, w_agg, drives, scalars], dim=-1))
        ps = self.opt_P(s)
        logits, qs, risks = [], [], []
        for idx in range(self.cfg.n_options):
            e_o = self.opt_emb(torch.tensor(idx, device=h_agg.device, dtype=torch.long))
            y_o = torch.cat(
                [s, e_o, e_o * ps, costs[idx : idx + 1], deadlines[idx : idx + 1]], dim=-1
            )
            out = self.opt_head(y_o)
            logits.append(out[0])
            qs.append(out[1])
            risks.append(out[2])
        logit_vec = torch.stack(logits)
        val = self.value_head(s).squeeze(-1)
        # #8: Never call softmax on all -inf; return explicit safe fallback exit (`wait`)
        if not bool(legal_mask.any().item()):
            wait_idx = V5_OPTION_KINDS.index("wait")
            probs = torch.zeros_like(logit_vec)
            probs[wait_idx] = 1.0
            beta_term = torch.sigmoid(
                self.term_head(
                    torch.cat(
                        [
                            s,
                            self.opt_emb(
                                torch.tensor(wait_idx, device=h_agg.device, dtype=torch.long)
                            ),
                        ],
                        dim=-1,
                    )
                )
            ).squeeze(-1)
            return {
                "probs": probs,
                "logits": logit_vec,
                "value": val,
                "beta_term": beta_term,
                "q": torch.stack(qs),
                "risk": torch.stack(risks),
                "chosen_idx": torch.tensor(wait_idx, device=h_agg.device, dtype=torch.long),
                "all_illegal_fallback": torch.tensor(True, device=h_agg.device),
            }
        masked_logits = logit_vec.masked_fill(~legal_mask, float("-inf"))
        probs = F.softmax(masked_logits, dim=-1)
        chosen = int(torch.argmax(probs).item())
        beta_term = torch.sigmoid(
            self.term_head(
                torch.cat(
                    [s, self.opt_emb(torch.tensor(chosen, device=h_agg.device, dtype=torch.long))],
                    dim=-1,
                )
            )
        ).squeeze(-1)
        return {
            "probs": probs,
            "logits": logit_vec,
            "value": val,
            "beta_term": beta_term,
            "q": torch.stack(qs),
            "risk": torch.stack(risks),
            "chosen_idx": torch.tensor(chosen, device=h_agg.device, dtype=torch.long),
            "all_illegal_fallback": torch.tensor(False, device=h_agg.device),
        }

    # =========================================================================
    # World Prediction & Bounded Imagination (§41.7)
    # =========================================================================
    def predict_world(
        self, state: V5SubjectState, goal: torch.Tensor, action: torch.Tensor, dt: float
    ) -> dict[str, torch.Tensor]:
        h_agg = self.common_group_readout(state.h, goal)
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, goal)
        dt_feat = torch.tensor([math.log1p(max(0.0, dt))], device=h_agg.device, dtype=h_agg.dtype)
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
        epistemic_disagreement = mean_stack.var(dim=0, unbiased=False).mean()
        return {
            "u_next_mean": mean_stack.mean(dim=0),
            "u_next_logvar": torch.stack(logvars, dim=0).mean(dim=0),
            "outcome_logits": torch.stack(out_logits, dim=0).mean(dim=0),
            "log_duration": torch.stack(log_durs, dim=0).mean(dim=0),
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
            sim = self.op_flow(sim, max(0.0, float(dt)))
            pred = self.predict_world(sim, goal, act, max(0.0, float(dt)))
            sim = self.op_event_jump(
                sim,
                u_n=pred["u_next_mean"].detach(),
                goal_n=goal,
                action_n=act,
                time_emb=zero_emb,
                source_emb=zero_emb,
                drives=drives,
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
    def decode_next_byte_logits(
        self, state: V5SubjectState, prev_byte_id: int, goal: torch.Tensor
    ) -> tuple[torch.Tensor, V5ExpressionState]:
        """Single byte step on independent expression plane `D` (zero mutation to `H/M_E`)."""
        h_agg = self.common_group_readout(state.h, goal)
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, goal)
        w_agg = self.common_group_readout(state.w_work, goal)
        b_emb = self.expr_byte_emb(
            torch.tensor(int(prev_byte_id), device=h_agg.device, dtype=torch.long)
        )
        gru_in = torch.cat([b_emb, h_agg + w_agg, goal], dim=-1).unsqueeze(0)
        next_dec_h = self.expr_gru(gru_in, state.expr_state.dec_h.unsqueeze(0)).squeeze(0)
        logits = self.expr_lm_head(next_dec_h)
        next_expr = V5ExpressionState(
            dec_h=next_dec_h,
            emitted_bytes=[*state.expr_state.emitted_bytes, int(prev_byte_id)],
            active=True,
        )
        return logits, next_expr

    def forward_stage1_byte_lm(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Strictly causal batched Stage-1 byte LM forward: `(B, T) -> (B, T, vocab_size)`.

        Uses the exact `text_organ`, `groups` (`EventJump`), and independent expression
        decoder `D` (`expr_byte_emb`, `expr_gru`, `expr_lm_head`). `logits[:, t]` depends
        strictly on `byte_ids[:, :t+1]` (shifted patch context `p - 1` prevents intra-patch
        future leakage).
        """
        if byte_ids.ndim != 2:
            raise ValueError(f"Expected 2D byte_ids (B, T), got {tuple(byte_ids.shape)}")
        bsz, seq_len = byte_ids.shape
        dev = byte_ids.device
        dt = self.lambdas.dtype
        c = self.cfg
        p_sz = c.patch_size

        # 1. Strictly causal UTF-8 text organ encoding
        emb = self.text_organ.byte_emb(byte_ids)  # (B, T, E)
        flat = emb.transpose(1, 2)  # (B, E, T)
        conv_feat = F.silu(self.text_organ.conv1(F.pad(flat, (2, 0)))).transpose(1, 2)  # (B, T, E)

        n_patches = (seq_len + p_sz - 1) // p_sz
        pad_len = n_patches * p_sz - seq_len
        conv_padded = F.pad(conv_feat, (0, 0, 0, pad_len)) if pad_len > 0 else conv_feat
        patch_means = conv_padded.reshape(bsz, n_patches, p_sz, c.byte_emb_dim).mean(dim=2)
        u_patches = self.text_organ.to_event(patch_means)  # (B, N_p, d)

        # 2. Batched EventJump across patches using exact `self.groups` parameters
        # Vectorized across all G groups in parallel when all groups share equal `u_g`
        # (4x fewer CUDA kernel launches on GPU; 100% mathematically identical).
        d = c.d_model
        d3 = 3 * d
        G = c.n_groups
        scale = 1.0 / math.sqrt(d)
        same_u = len({cast(V5EventGroup, g).u_g for g in self.groups}) == 1

        if same_u:
            u_g = cast(V5EventGroup, self.groups[0]).u_g
            grps = [cast(V5EventGroup, g) for g in self.groups]
            K_w = torch.stack([g.k_proj.weight for g in grps], dim=0)  # (G, d, d)
            V_w = torch.stack([g.v_proj.weight for g in grps], dim=0)  # (G, d, d)
            Q_w2 = torch.stack([g.q_proj.weight[:, : 2 * d] for g in grps], dim=0)  # (G, d, 2d)
            R_w3 = torch.stack([g.R[:, :d3] for g in grps], dim=0)  # (G, U, 3d)
            W_out_s = torch.stack([g.W_out for g in grps], dim=0)  # (G, r, U)
            W_in_s = torch.stack([g.W_in for g in grps], dim=0)  # (G, U, r)
            C_w3 = torch.stack([g.C_proj[:, :d3] for g in grps], dim=0)  # (G, U, 3d)
            c_bias_s = torch.stack([g.c_bias for g in grps], dim=0)  # (G, U)
            L_w3 = torch.stack([g.L_proj.weight[:, :d3] for g in grps], dim=0)  # (G, d, 3d)
            L_b_s = torch.stack([g.L_proj.bias for g in grps], dim=0)  # (G, d)
            W_w3 = torch.stack([g.W_proj.weight[:, :d3] for g in grps], dim=0)  # (G, d, 3d)
            W_b_s = torch.stack([g.W_proj.bias for g in grps], dim=0)  # (G, d)
            P_s = torch.stack([g.P for g in grps], dim=0)  # (G, d, U)
            b_s = 2.0 * torch.sigmoid(torch.stack([g.b_raw for g in grps], dim=0))  # (G, U)
            eta_s = torch.sigmoid(torch.stack([g.eta_raw for g in grps], dim=0))  # (G, U)

            H = torch.zeros(bsz, G, d, device=dev, dtype=dt)
            Z = torch.zeros(bsz, G, u_g, device=dev, dtype=dt)
            A = torch.zeros(bsz, G, u_g, device=dev, dtype=dt)
            h_agg_steps: list[torch.Tensor] = []
            for p_idx in range(n_patches):
                u_p = u_patches[:, p_idx, :].unsqueeze(1).expand(bsz, G, d)  # (B, G, d)
                H_n = scale_floor_norm(H)  # (B, G, d)
                K_st = torch.einsum("bgd,gkd->bgk", H_n, K_w)  # (B, G, d)
                V_st = torch.einsum("bgd,gvd->bgv", H_n, V_w)  # (B, G, d)
                q_all = torch.einsum("bgx,gdx->bgd", torch.cat([H_n, u_p], dim=-1), Q_w2)
                scores = torch.einsum("bjd,bgd->bgj", K_st, q_all) * scale
                attn = F.softmax(scores, dim=-1)  # (B, G, G)
                m_all = torch.einsum("bgj,bjd->bgd", attn, V_st)  # (B, G, d)
                x3 = torch.cat([H_n, u_p, m_all], dim=-1)  # (B, G, 3d)

                z_lat = torch.einsum("bgu,gru->bgr", Z, W_out_s)
                v_all = (
                    torch.einsum("bgx,gux->bgu", x3, R_w3)
                    + torch.einsum("bgr,gur->bgu", z_lat, W_in_s)
                    - b_s.unsqueeze(0) * A
                )
                c_all = torch.sigmoid(
                    torch.einsum("bgx,gux->bgu", x3, C_w3) + c_bias_s.unsqueeze(0)
                )
                Z = c_all * Z + (1.0 - c_all) * torch.tanh(v_all)
                A = (1.0 - eta_s.unsqueeze(0)) * A + eta_s.unsqueeze(0) * Z
                ell_all = torch.sigmoid(torch.einsum("bgx,gdx->bgd", x3, L_w3) + L_b_s.unsqueeze(0))
                h_cand = torch.tanh(
                    torch.einsum("bgx,gdx->bgd", x3, W_w3)
                    + W_b_s.unsqueeze(0)
                    + torch.einsum("bgu,gdu->bgd", Z, P_s)
                )
                H = (1.0 - ell_all) * H + ell_all * h_cand
                h_agg_steps.append(H.mean(dim=1))
        else:
            h_list = [torch.zeros(bsz, d, device=dev, dtype=dt) for _ in range(G)]
            z_list = [
                torch.zeros(bsz, cast(V5EventGroup, g).u_g, device=dev, dtype=dt)
                for g in self.groups
            ]
            a_list = [
                torch.zeros(bsz, cast(V5EventGroup, g).u_g, device=dev, dtype=dt)
                for g in self.groups
            ]
            g_cache = [
                (
                    cast(V5EventGroup, g_mod),
                    2.0 * torch.sigmoid(cast(V5EventGroup, g_mod).b_raw),
                    torch.sigmoid(cast(V5EventGroup, g_mod).eta_raw),
                    cast(V5EventGroup, g_mod).q_proj.weight[:, : 2 * d],
                    cast(V5EventGroup, g_mod).R[:, :d3],
                    cast(V5EventGroup, g_mod).C_proj[:, :d3],
                    cast(V5EventGroup, g_mod).L_proj.weight[:, :d3],
                    cast(V5EventGroup, g_mod).W_proj.weight[:, :d3],
                )
                for g_mod in self.groups
            ]
            h_agg_steps = []
            for p_idx in range(n_patches):
                u_p = u_patches[:, p_idx, :]
                h_norm = [scale_floor_norm(hg) for hg in h_list]
                K_stack = torch.stack(
                    [cast(V5EventGroup, self.groups[j]).k_proj(h_norm[j]) for j in range(G)], dim=1
                )
                V_stack = torch.stack(
                    [cast(V5EventGroup, self.groups[j]).v_proj(h_norm[j]) for j in range(G)], dim=1
                )
                new_h, new_z, new_a = [], [], []
                for g_idx, (grp, b_g, eta_g, q_w2, r_w3, c_w3, l_w3, w_w3) in enumerate(g_cache):
                    q_g = F.linear(torch.cat([h_norm[g_idx], u_p], dim=-1), q_w2)
                    attn = F.softmax(torch.einsum("bgd,bd->bg", K_stack, q_g) * scale, dim=1)
                    m_g = torch.einsum("bg,bgd->bd", attn, V_stack)
                    x_3 = torch.cat([h_norm[g_idx], u_p, m_g], dim=-1)
                    v_g = (
                        F.linear(x_3, r_w3)
                        + F.linear(F.linear(z_list[g_idx], grp.W_out), grp.W_in)
                        - b_g * a_list[g_idx]
                    )
                    c_g = torch.sigmoid(F.linear(x_3, c_w3, grp.c_bias))
                    z_plus = c_g * z_list[g_idx] + (1.0 - c_g) * torch.tanh(v_g)
                    a_plus = (1.0 - eta_g) * a_list[g_idx] + eta_g * z_plus
                    ell_g = torch.sigmoid(F.linear(x_3, l_w3, grp.L_proj.bias))
                    h_plus = (1.0 - ell_g) * h_list[g_idx] + ell_g * torch.tanh(
                        F.linear(x_3, w_w3, grp.W_proj.bias) + F.linear(z_plus, grp.P)
                    )
                    new_h.append(h_plus)
                    new_z.append(z_plus)
                    new_a.append(a_plus)
                h_list, z_list, a_list = new_h, new_z, new_a
                h_agg_steps.append(torch.stack(h_list, dim=1).mean(dim=1))

        # 3. Strictly causal shift + §41.6 64-segment causal sliding-window work_buffer attention
        h_seq = torch.stack(h_agg_steps, dim=1)  # (B, N_p, d)
        h_shifted = torch.cat(
            [torch.zeros(bsz, 1, d, device=dev, dtype=dt), h_seq[:, :-1, :]], dim=1
        )
        nh = self.wb_n_heads
        hd = d // nh
        h_wb_in = scale_floor_norm(h_shifted)
        q_wb = self.wb_q(h_wb_in).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
        k_wb = self.wb_k(h_wb_in).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
        v_wb = self.wb_v(h_wb_in).reshape(bsz, n_patches, nh, hd).transpose(1, 2)
        idx = torch.arange(n_patches, device=dev)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        wb_mask = (diff >= 0) & (diff < c.work_buffer_cap)  # Strict causal <= 64-patch window
        wb_ctx = (
            F.scaled_dot_product_attention(q_wb, k_wb, v_wb, attn_mask=wb_mask)
            .transpose(1, 2)
            .reshape(bsz, n_patches, d)
        )
        h_enriched = h_shifted + self.wb_out(wb_ctx)
        h_per_byte = h_enriched.repeat_interleave(p_sz, dim=1)[:, :seq_len, :]  # (B, T, d)

        # 4. Fused cuDNN/native GRU sharing exact `self.expr_gru` weights (20x-40x faster on GPU)
        b_embs = self.expr_byte_emb(byte_ids)  # (B, T, d)
        zero_seq = torch.zeros(bsz, seq_len, d, device=dev, dtype=dt)
        gru_in = torch.cat([b_embs, h_per_byte, zero_seq], dim=-1)  # (B, T, 3d)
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
        return cast(torch.Tensor, self.expr_lm_head(dec_seq))

    # =========================================================================
    # Growth & State Alignment (§41.11)
    # =========================================================================
    @torch.no_grad()
    def grow_units_v5_neutral_(
        self, group_idx: int, k_new: int, *, seed: int = 41
    ) -> dict[str, Any]:
        grp = cast(V5EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        tag = f"g{group_idx}_b{len(self.growth_lineage)}"
        new_ids = grp.grow_units_v5_neutral_(k_new, birth_tag=tag, seed=seed)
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
            if int(target_u) > grp.u_g:
                grp.grow_units_v5_neutral_(int(target_u) - grp.u_g)
            if i < len(cap.get("group_unit_ids", [])):
                grp.unit_ids = list(cap["group_unit_ids"][i])
        for _ in range(int(cap.get("n_residual_groups", 0))):
            model.grow_residual_group_neutral_()
        # Neutral backward-compatible load (`strict=False` lets older v5 checkpoints inherit zero-init #1/#2 extensions)
        model.load_state_dict(cap["state_dict"], strict=False)
        model.growth_lineage = copy.deepcopy(cap.get("growth_lineage", []))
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
) -> dict[str, torch.Tensor]:
    """#16: Closed computational graph for `V(s)`, `Q_chosen`, `risk` (BCE), `pi`, and `A_term`."""
    v_curr = opt_out["value"]
    td_tgt = td_target_detached.detach()
    adv = td_tgt - v_curr
    l_value = adv.pow(2)
    l_q = (opt_out["q"][chosen_idx] - td_tgt).pow(2)
    risk_target = torch.tensor(
        float(failed_within_horizon), device=v_curr.device, dtype=v_curr.dtype
    )
    l_risk = F.binary_cross_entropy_with_logits(opt_out["risk"][chosen_idx], risk_target)
    probs = opt_out["probs"].clamp(min=1e-9)
    ent = -(probs * probs.log()).sum()
    l_policy = -torch.log(probs[chosen_idx]) * adv.detach() - float(entropy_coef) * ent
    a_term = cont_return_detached.detach() - v_curr.detach()
    b_t = torch.tensor(float(term_action), device=v_curr.device, dtype=v_curr.dtype)
    beta = opt_out["beta_term"].clamp(min=1e-6, max=1.0 - 1e-6)
    log_bern = b_t * torch.log(beta) + (1.0 - b_t) * torch.log(1.0 - beta)
    l_term = -log_bern * a_term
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
