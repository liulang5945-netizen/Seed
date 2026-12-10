"""Taiji Native Event Neural Graph v6 (`taiji-native-event-graph-v6`).

Full five-operator, 22-rule cognitive architecture with **5-axis open-ended neutral growth**
and equal-standing metabolic pruning:
  1. `units` (`u_g`)          — stateful unit count per event group (SVD credit aligned)
  2. `rec_rank` (`r_g`)       — intra-group low-rank recurrent bottleneck per group
  3. `bus_dim` (`d_model`)    — global named additive event bus dimension across all organs
  4. `depth`                  — serial SwiGLU event stages, expression layers & residual groups
  5. `window` & `evidence`    — causal working-buffer horizon (`wb_cap`) & ridge memory heads

Preserves all cognitive subsystems (`op_flow`, `op_evidence_edit`, `op_event_jump`, `op_work_step`,
`op_option_step`, ensemble world prediction, iterative slot binding, scope-isolated memory) with
exact `d_ref`-anchored expansion-invariant norms and strict Stage-1 vs runtime parity.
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

from taiji.event_graph_v5 import (
    V5_OPTION_KINDS,
    annealed_distill_alpha,
    compute_stage1_annealed_byte_distill_loss,
    compute_v5_option_losses,
    scale_ridge_stats,
    world_duration_target_and_loss,
)

SCHEMA = "taiji-native-event-graph-v6"
V6_OPTION_KINDS: tuple[str, ...] = V5_OPTION_KINDS

__all__ = [
    "SCHEMA",
    "V6_OPTION_KINDS",
    "V6_PRESETS",
    "V6GraphConfig",
    "V6EvidenceContribution",
    "V6ExpressionState",
    "V6SubjectState",
    "V6ByteTextOrgan",
    "V6SerialResidualBlock",
    "V6AdditiveResidualGroup",
    "V6EventGroup",
    "TaijiEventGraphV6",
    "scale_floor_norm_v6",
    "bound_vec_v6",
    "annealed_distill_alpha",
    "compute_stage1_annealed_byte_distill_loss",
    "compute_v5_option_losses",
    "world_duration_target_and_loss",
]


def scale_floor_norm_v6(
    x: torch.Tensor,
    *,
    d_ref: int,
    floor: float = 1e-3,
) -> torch.Tensor:
    """Expansion-invariant RMS normalization anchored to fixed reference dimension `d_ref`.

    Appending zero channels to `x` leaves the denominator unchanged so
    `scale_floor_norm_v6([x, 0], d_ref=d_ref) == [scale_floor_norm_v6(x, d_ref=d_ref), 0]`.
    """
    rms = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) / float(max(1, int(d_ref))) + floor * floor)
    return x / rms


def bound_vec_v6(x: torch.Tensor) -> torch.Tensor:
    """Bounded vector map `B(x) = x / sqrt(1 + ||x||^2)` (invariant under zero-channel append)."""
    return x / torch.sqrt(1.0 + x.pow(2).sum(dim=-1, keepdim=True))


@dataclass(frozen=True)
class V6GraphConfig:
    """Configuration for `TaijiEventGraphV6`."""

    n_groups: int = 4
    d_model: int = 192
    d_ref: int = 0
    u_per_group: int = 96
    rec_rank: int = 24
    n_serial_stages: int = 1
    n_expr_layers: int = 1
    serial_hidden_mult: float = 2.0
    n_evidence_heads: int = 3
    mem_k: int = 48
    mem_v: int = 48
    p_drives: int = 5
    n_options: int = len(V6_OPTION_KINDS)
    n_obj_slots: int = 4
    work_buffer_cap: int = 64
    wb_n_heads: int = 4
    expr_ctx_n_heads: int = 4
    head_dim_ref: int = 0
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
    def from_dict(cls, data: dict[str, Any]) -> V6GraphConfig:
        raw = dict(data)
        raw["taus"] = tuple(float(v) for v in raw.get("taus", (0.1, 1.0, 10.0, 100.0)))
        raw["deltas"] = tuple(float(v) for v in raw.get("deltas", (0.0, 0.05, 0.5)))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


V6_PRESETS: dict[str, V6GraphConfig] = {
    "v6_seed_tiny": V6GraphConfig(
        n_groups=4,
        d_model=128,
        u_per_group=48,
        rec_rank=16,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        mem_k=32,
        mem_v=32,
        work_buffer_cap=64,
        deltas=(0.0, 0.1),
    ),
    "v6_seed_small": V6GraphConfig(),
    "v6_seed_base": V6GraphConfig(
        n_groups=4,
        d_model=256,
        u_per_group=160,
        rec_rank=32,
        n_serial_stages=2,
        n_expr_layers=2,
        n_evidence_heads=3,
        mem_k=48,
        mem_v=48,
        work_buffer_cap=128,
        deltas=(0.0, 0.05, 0.5),
    ),
}


# =============================================================================
# Zero-Perturbation Bus Expansion Helpers (with Step-1 Symmetry Breaking)
# =============================================================================
@torch.no_grad()
def _rand_tensor(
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


@torch.no_grad()
def _expand_linear_in(
    lin: nn.Linear,
    k_in: int,
    *,
    init_std: float = 0.0,
    gen: torch.Generator | None = None,
) -> nn.Linear:
    if k_in <= 0:
        return lin
    dev, dt = lin.weight.device, lin.weight.dtype
    old_out, old_in = lin.weight.shape
    new_lin = nn.Linear(old_in + k_in, old_out, bias=(lin.bias is not None), dtype=dt).to(dev)
    new_lin.weight[:, :old_in].copy_(lin.weight.detach())
    new_lin.weight[:, old_in:].copy_(
        _rand_tensor((old_out, k_in), std=init_std, gen=gen, device=dev, dtype=dt)
    )
    if lin.bias is not None and new_lin.bias is not None:
        new_lin.bias.copy_(lin.bias.detach())
    return new_lin


@torch.no_grad()
def _expand_linear_out(lin: nn.Linear, k_out: int) -> nn.Linear:
    if k_out <= 0:
        return lin
    dev, dt = lin.weight.device, lin.weight.dtype
    old_out, old_in = lin.weight.shape
    new_lin = nn.Linear(old_in, old_out + k_out, bias=(lin.bias is not None), dtype=dt).to(dev)
    new_lin.weight.zero_()
    new_lin.weight[:old_out, :].copy_(lin.weight.detach())
    if lin.bias is not None and new_lin.bias is not None:
        new_lin.bias.zero_()
        new_lin.bias[:old_out].copy_(lin.bias.detach())
    return new_lin


@torch.no_grad()
def _expand_linear_square(
    lin: nn.Linear,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> nn.Linear:
    """Expand `(d, d) -> (d+k, d+k)` as `[[W, A], [0, 0]]` with zero-padded bias."""
    if k_dim <= 0:
        return lin
    dev, dt = lin.weight.device, lin.weight.dtype
    old_out, old_in = lin.weight.shape
    # Preserve strictly unused zero-init residual gates (e.g. readout_res, mem_readout_proj)
    eff_std = 0.0 if float(lin.weight.detach().abs().max().item()) == 0.0 else float(ur_std)
    new_lin = nn.Linear(old_in + k_dim, old_out + k_dim, bias=(lin.bias is not None), dtype=dt).to(
        dev
    )
    new_lin.weight.zero_()
    new_lin.weight[:old_out, :old_in].copy_(lin.weight.detach())
    new_lin.weight[:old_out, old_in:].copy_(
        _rand_tensor((old_out, k_dim), std=eff_std, gen=gen, device=dev, dtype=dt)
    )
    if lin.bias is not None and new_lin.bias is not None:
        new_lin.bias.zero_()
        new_lin.bias[:old_out].copy_(lin.bias.detach())
    return new_lin


@torch.no_grad()
def _expand_mha_proj_qkv(
    lin: nn.Linear,
    n_heads: int,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> nn.Linear:
    """Expand `(nh*hd_old, d_old) -> (nh*(hd_old+k_h), d_old+k_dim)`.

    Input receives a bus vector (new zeros at `[d_old:]`); output is reshaped per-head so new
    zeros sit at `[hd_old:hd_new]` of each head.
    """
    if k_dim <= 0:
        return lin
    if k_dim % n_heads != 0:
        raise ValueError(f"k_dim={k_dim} must be divisible by n_heads={n_heads}")
    dev, dt = lin.weight.device, lin.weight.dtype
    old_out, old_in = lin.weight.shape
    hd_old = old_out // n_heads
    k_h = k_dim // n_heads
    hd_new = hd_old + k_h
    new_out = n_heads * hd_new
    new_in = old_in + k_dim
    new_lin = nn.Linear(new_in, new_out, bias=(lin.bias is not None), dtype=dt).to(dev)
    w_view = new_lin.weight.view(n_heads, hd_new, new_in)
    w_view.zero_()
    old_view = lin.weight.detach().view(n_heads, hd_old, old_in)
    w_view[:, :hd_old, :old_in].copy_(old_view)
    w_view[:, :hd_old, old_in:].copy_(
        _rand_tensor((n_heads, hd_old, k_dim), std=ur_std, gen=gen, device=dev, dtype=dt)
    )
    if lin.bias is not None and new_lin.bias is not None:
        b_view = new_lin.bias.view(n_heads, hd_new)
        b_view.zero_()
        b_view[:, :hd_old].copy_(lin.bias.detach().view(n_heads, hd_old))
    return new_lin


@torch.no_grad()
def _expand_mha_proj_out(
    lin: nn.Linear,
    n_heads: int,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> nn.Linear:
    """Expand `(d_old, nh*hd_old) -> (d_old+k_dim, nh*(hd_old+k_h))`.

    Input comes from reshaped attention heads (zeros at `head_j[hd_old:]`); output goes to bus.
    """
    if k_dim <= 0:
        return lin
    if k_dim % n_heads != 0:
        raise ValueError(f"k_dim={k_dim} must be divisible by n_heads={n_heads}")
    dev, dt = lin.weight.device, lin.weight.dtype
    old_out, old_in = lin.weight.shape
    hd_old = old_in // n_heads
    k_h = k_dim // n_heads
    hd_new = hd_old + k_h
    new_out = old_out + k_dim
    new_in = n_heads * hd_new
    new_lin = nn.Linear(new_in, new_out, bias=(lin.bias is not None), dtype=dt).to(dev)
    w_view = new_lin.weight.view(new_out, n_heads, hd_new)
    w_view.zero_()
    old_view = lin.weight.detach().view(old_out, n_heads, hd_old)
    w_view[:old_out, :, :hd_old].copy_(old_view)
    w_view[:old_out, :, hd_old:].copy_(
        _rand_tensor((old_out, n_heads, k_h), std=ur_std, gen=gen, device=dev, dtype=dt)
    )
    if lin.bias is not None and new_lin.bias is not None:
        new_lin.bias.zero_()
        new_lin.bias[:old_out].copy_(lin.bias.detach())
    return new_lin


@torch.no_grad()
def _expand_gru_gate_weights(
    w_ih: nn.Parameter,
    w_hh: nn.Parameter,
    b_ih: nn.Parameter,
    b_hh: nn.Parameter,
    d_old: int,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter]:
    """Expand PyTorch `(3*d, d)` GRU parameters gate-by-gate `(r, z, n)` under `d -> d+k`."""
    dev, dt = w_ih.device, w_ih.dtype
    d_new = d_old + k_dim

    def _exp_mat(mat: torch.Tensor) -> nn.Parameter:
        out = torch.zeros(3 * d_new, d_new, device=dev, dtype=dt)
        chunks = mat.detach().split(d_old, dim=0)
        for g_i, ch in enumerate(chunks):
            r0 = g_i * d_new
            out[r0 : r0 + d_old, :d_old].copy_(ch)
            out[r0 : r0 + d_old, d_old:].copy_(
                _rand_tensor((d_old, k_dim), std=ur_std, gen=gen, device=dev, dtype=dt)
            )
        return nn.Parameter(out)

    def _exp_bias(vec: torch.Tensor) -> nn.Parameter:
        out = torch.zeros(3 * d_new, device=dev, dtype=dt)
        chunks = vec.detach().split(d_old, dim=0)
        for g_i, ch in enumerate(chunks):
            r0 = g_i * d_new
            out[r0 : r0 + d_old].copy_(ch)
        return nn.Parameter(out)

    return _exp_mat(w_ih), _exp_mat(w_hh), _exp_bias(b_ih), _exp_bias(b_hh)


# =============================================================================
# Subject State Containers (§41.4, §41.8, §41.10)
# =============================================================================
@dataclass
class V6EvidenceContribution:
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
    superseded_by: str | None = None
    raw_vec: torch.Tensor | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": str(self.record_id),
            "revision": int(self.revision),
            "source_kind": str(self.source_kind),
            "enc_rev": int(self.enc_rev),
            "head_id": int(self.head_id),
            "k": self.k.detach().cpu(),
            "v": self.v.detach().cpu(),
            "w": float(self.w),
            "t_i": float(self.t_i),
            "dependencies": list(self.dependencies),
            "active": bool(self.active),
            "access_scope": str(self.access_scope),
            "origin_source_id": str(self.origin_source_id),
            "superseded_by": self.superseded_by,
            "raw_vec": None if self.raw_vec is None else self.raw_vec.detach().cpu(),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V6EvidenceContribution:
        raw_t = data.get("raw_vec")
        return cls(
            record_id=str(data["record_id"]),
            revision=int(data.get("revision", 1)),
            source_kind=str(data.get("source_kind", "external_observation")),
            enc_rev=int(data.get("enc_rev", 0)),
            head_id=int(data.get("head_id", 0)),
            k=cast(torch.Tensor, data["k"]).to(device=device, dtype=dtype),
            v=cast(torch.Tensor, data["v"]).to(device=device, dtype=dtype),
            w=float(data["w"]),
            t_i=float(data["t_i"]),
            dependencies=tuple(str(x) for x in data.get("dependencies", [])),
            active=bool(data.get("active", True)),
            access_scope=str(data.get("access_scope", "public")),
            origin_source_id=str(data.get("origin_source_id", "")),
            superseded_by=data.get("superseded_by"),
            raw_vec=(
                None if raw_t is None else cast(torch.Tensor, raw_t).to(device=device, dtype=dtype)
            ),
        )


@dataclass
class V6ExpressionState:
    dec_h: torch.Tensor
    emitted_bytes: list[int] = field(default_factory=list)
    active: bool = False

    def clone_detached(self) -> V6ExpressionState:
        return V6ExpressionState(
            dec_h=self.dec_h.detach().clone(),
            emitted_bytes=list(self.emitted_bytes),
            active=self.active,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dec_h": self.dec_h.detach().cpu(),
            "emitted_bytes": [int(b) for b in self.emitted_bytes],
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V6ExpressionState:
        return cls(
            dec_h=cast(torch.Tensor, data["dec_h"]).to(device=device, dtype=dtype),
            emitted_bytes=[int(b) for b in data.get("emitted_bytes", [])],
            active=bool(data.get("active", False)),
        )


@dataclass
class V6SubjectState:
    """Complete live subject state across all 5 operators & multi-axis growth."""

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
    expr_state: V6ExpressionState
    res_h: list[torch.Tensor] = field(default_factory=list)
    obj_slots: torch.Tensor | None = None
    contributions: list[V6EvidenceContribution] = field(default_factory=list)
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
    revoked_ids: set[str] = field(default_factory=set)
    t_env: float = 0.0
    event_seq: int = 0
    compute_step: int = 0
    enc_rev: int = 0
    seen_event_keys: set[tuple[str, int]] = field(default_factory=set)

    def can_guarantee_exact_revocation(self, min_seq: int = 0) -> bool:
        """#15: Report whether exact unlearning/revocation still holds down to `min_seq`."""
        return bool(
            self.exact_revocation_guaranteed and min_seq >= self.exact_revocation_horizon_seq
        )

    def clone_detached(self) -> V6SubjectState:
        return V6SubjectState(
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
            obj_slots=self.obj_slots.detach().clone() if self.obj_slots is not None else None,
            contributions=[
                V6EvidenceContribution(
                    record_id=c.record_id,
                    revision=c.revision,
                    source_kind=c.source_kind,
                    enc_rev=c.enc_rev,
                    head_id=c.head_id,
                    k=c.k.detach().clone(),
                    v=c.v.detach().clone(),
                    w=c.w,
                    t_i=c.t_i,
                    dependencies=tuple(c.dependencies),
                    active=c.active,
                    access_scope=c.access_scope,
                    origin_source_id=c.origin_source_id,
                    superseded_by=c.superseded_by,
                    raw_vec=None if c.raw_vec is None else c.raw_vec.detach().clone(),
                )
                for c in self.contributions
            ],
            work_buffer=[t.detach().clone() for t in self.work_buffer],
            work_buffer_sources=[tuple(s) for s in self.work_buffer_sources],
            work_buffer_scopes=[tuple(s) for s in self.work_buffer_scopes],
            event_h_history=[t.detach().clone() for t in self.event_h_history],
            event_u_history=[t.detach().clone() for t in self.event_u_history],
            A_by_scope={sc: [t.detach().clone() for t in xs] for sc, xs in self.A_by_scope.items()},
            B_by_scope={sc: [t.detach().clone() for t in xs] for sc, xs in self.B_by_scope.items()},
            ridge_scales=list(self.ridge_scales),
            last_identity_entropy_norm=self.last_identity_entropy_norm,
            last_identity_uncertain=self.last_identity_uncertain,
            exact_revocation_horizon_seq=self.exact_revocation_horizon_seq,
            exact_revocation_guaranteed=self.exact_revocation_guaranteed,
            evicted_contribution_count=self.evicted_contribution_count,
            param_unlearning_required=list(self.param_unlearning_required),
            revoked_ids=set(self.revoked_ids),
            t_env=self.t_env,
            event_seq=self.event_seq,
            compute_step=self.compute_step,
            enc_rev=self.enc_rev,
            seen_event_keys=set(self.seen_event_keys),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": str(self.subject_id),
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
            "obj_slots": self.obj_slots.detach().cpu() if self.obj_slots is not None else None,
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
            "revoked_ids": sorted(self.revoked_ids),
            "t_env": float(self.t_env),
            "event_seq": int(self.event_seq),
            "compute_step": int(self.compute_step),
            "enc_rev": int(self.enc_rev),
            "seen_event_keys": [[r, int(rev)] for r, rev in sorted(self.seen_event_keys)],
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V6SubjectState:
        def _mv(xs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(device=device, dtype=dtype) for t in xs]

        def _tup_list(raw: list[Any]) -> list[tuple[str, ...]]:
            out: list[tuple[str, ...]] = []
            for item in raw:
                if isinstance(item, str):
                    out.append((item,))
                else:
                    out.append(tuple(str(x) for x in item))
            return out

        def _seen_keys(raw: list[Any]) -> set[tuple[str, int]]:
            out: set[tuple[str, int]] = set()
            for item in raw:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    out.add((str(item[0]), int(item[1])))
                else:
                    out.add((str(item), 1))
            return out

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
            expr_state=V6ExpressionState.from_dict(data["expr_state"], device=device, dtype=dtype),
            res_h=_mv(data.get("res_h", [])),
            obj_slots=(
                None
                if data.get("obj_slots") is None
                else cast(torch.Tensor, data["obj_slots"]).to(device=device, dtype=dtype)
            ),
            contributions=[
                V6EvidenceContribution.from_dict(c, device=device, dtype=dtype)
                for c in data.get("contributions", [])
            ],
            work_buffer=_mv(data.get("work_buffer", [])),
            work_buffer_sources=_tup_list(data.get("work_buffer_sources", [])),
            work_buffer_scopes=_tup_list(data.get("work_buffer_scopes", [])),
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
            revoked_ids={str(x) for x in data.get("revoked_ids", [])},
            t_env=float(data.get("t_env", 0.0)),
            event_seq=int(data.get("event_seq", 0)),
            compute_step=int(data.get("compute_step", 0)),
            enc_rev=int(data.get("enc_rev", 0)),
            seen_event_keys=_seen_keys(data.get("seen_event_keys", [])),
        )


# =============================================================================
# Core Modules
# =============================================================================
class V6ByteTextOrgan(nn.Module):
    """Native UTF-8 byte text organ with bus-expansion and V5 organ warmstart."""

    def __init__(
        self,
        *,
        vocab_size: int = 259,
        byte_emb_dim: int = 64,
        d_model: int = 192,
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
        emb = self.byte_emb(byte_ids)
        orig_prefix = emb.shape[:-2]
        seq_len = emb.shape[-2]
        flat = emb.reshape(-1, seq_len, self.byte_emb_dim).transpose(1, 2)
        padded = F.pad(flat, (2, 0))
        feat = F.silu(self.conv1(padded)).transpose(1, 2)
        summary = self.to_event(feat.mean(dim=1))
        return cast(torch.Tensor, summary.reshape(*orig_prefix, self.d_model))

    def encode_patches(self, byte_ids: torch.Tensor, *, patch_size: int = 4) -> torch.Tensor:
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
        u_patches = self.to_event(patch_means)
        return cast(torch.Tensor, u_patches.squeeze(0) if squeeze_out else u_patches)

    @torch.no_grad()
    def expand_bus_(self, k_dim: int) -> None:
        self.to_event = _expand_linear_out(self.to_event, k_dim)
        self.d_model += k_dim

    @torch.no_grad()
    def warmstart_from_v5_organ_(self, v5_organ: nn.Module) -> dict[str, Any]:
        """Copy compatible `byte_emb` and `conv1` weights from a trained V5 text organ."""
        copied: list[str] = []
        v5_sd = v5_organ.state_dict()
        for key, dst_param in (
            ("byte_emb.weight", self.byte_emb.weight),
            ("conv1.weight", self.conv1.weight),
            ("conv1.bias", self.conv1.bias),
        ):
            src_t = v5_sd.get(key)
            if (
                dst_param is not None
                and isinstance(src_t, torch.Tensor)
                and tuple(src_t.shape) == tuple(dst_param.shape)
            ):
                dst_param.copy_(src_t.to(device=dst_param.device, dtype=dst_param.dtype))
                copied.append(key)
        return {"copied_keys": copied, "copied_count": len(copied)}


class V6SerialResidualBlock(nn.Module):
    """Deep SwiGLU serial residual transform supporting neutral insertion & bus expansion."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        *,
        d_ref: int,
        neutral: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.d_ref = int(d_ref)
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False, dtype=dtype)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False, dtype=dtype)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False, dtype=dtype)
        if neutral:
            nn.init.zeros_(self.w_down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = scale_floor_norm_v6(x, d_ref=self.d_ref)
        h = F.silu(self.w_gate(xn)) * self.w_up(xn)
        return cast(torch.Tensor, x + self.w_down(h))

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        self.w_gate = _expand_linear_in(self.w_gate, k_dim, init_std=0.02, gen=gen)
        self.w_up = _expand_linear_in(self.w_up, k_dim, init_std=0.02, gen=gen)
        self.w_down = _expand_linear_out(self.w_down, k_dim)
        self.d_model += k_dim


class V6AdditiveResidualGroup(nn.Module):
    """Optional continuous-time additive parallel residual group supporting bus expansion."""

    def __init__(
        self,
        d_model: int,
        tau_init: float = 32.0,
        *,
        d_ref: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tau_init = float(tau_init)
        self.d_ref = int(d_ref)
        self.in_h = nn.Linear(d_model, d_model, bias=True, dtype=dtype)
        self.in_u = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.out_proj.weight)
        self.decay_rate = nn.Parameter(
            torch.full((d_model,), 1.0 / max(tau_init, 1e-2), dtype=dtype)
        )

    def step(
        self, prev_h: torch.Tensor, u_in: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decayed = prev_h * torch.exp(-F.softplus(self.decay_rate) * dt) if dt > 0.0 else prev_h
        nxt = torch.tanh(
            self.in_h(scale_floor_norm_v6(decayed, d_ref=self.d_ref)) + self.in_u(u_in)
        )
        delta = self.out_proj(nxt)
        return nxt, delta

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        self.in_h = _expand_linear_square(self.in_h, k_dim, ur_std=0.02, gen=gen)
        self.in_u = _expand_linear_square(self.in_u, k_dim, ur_std=0.02, gen=gen)
        self.out_proj = _expand_linear_square(self.out_proj, k_dim, ur_std=0.02, gen=gen)
        new_rate = torch.full(
            (self.d_model + k_dim,),
            1.0 / max(self.tau_init, 1e-2),
            device=self.decay_rate.device,
            dtype=self.decay_rate.dtype,
        )
        new_rate[: self.d_model].copy_(self.decay_rate.detach())
        self.decay_rate = nn.Parameter(new_rate)
        self.d_model += k_dim


class V6EventGroup(nn.Module):
    """Stateful neural event group on a named additive `d_model` bus."""

    def __init__(
        self,
        d_model: int,
        u_g: int,
        rec_rank: int,
        p_drives: int,
        tau_init: float,
        *,
        d_ref: int,
        gamma_min: float = 1e-4,
        gamma_max: float = 20.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ref = int(d_ref)
        self.u_g = int(u_g)
        self.rec_rank = int(rec_rank)
        self.p_drives = int(p_drives)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)

        self.unit_ids: list[str] = [f"u{i}" for i in range(self.u_g)]
        self.rank_ids: list[str] = [f"r{i}" for i in range(self.rec_rank)]

        # Cross-group attention projections (additive q_proj ports)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.q_proj_h = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.q_proj_u = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.q_proj_goal = nn.Linear(d_model, d_model, bias=False, dtype=dtype)

        # Named additive event bus ports (replaces V5's rigid 8d+5 concatenation)
        self.port_h = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_u = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_m = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_re = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_goal = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_action = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_time = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_source = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.port_drives = nn.Linear(p_drives, d_model, bias=False, dtype=dtype)

        # Group unit & low-rank recurrence parameters (operate on d-dim bus)
        self.R = nn.Parameter(torch.randn(u_g, d_model, dtype=dtype) * (1.0 / math.sqrt(d_model)))
        self.C_proj = nn.Parameter(
            torch.randn(u_g, d_model, dtype=dtype) * (1.0 / math.sqrt(d_model))
        )
        self.c_bias = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.W_in = nn.Parameter(
            torch.randn(u_g, rec_rank, dtype=dtype) * (1.0 / math.sqrt(rec_rank))
        )
        self.W_out = nn.Parameter(torch.randn(rec_rank, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.P = nn.Parameter(torch.randn(d_model, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.b_raw = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.eta_raw = nn.Parameter(torch.full((u_g,), -1.0, dtype=dtype))

        self.L_proj = nn.Linear(d_model, d_model, dtype=dtype)
        self.W_proj = nn.Linear(d_model, d_model, dtype=dtype)

        # Next-interval anchors (additive anchor bus + M_h, M_z) & bounded positive rates
        self.anc_u = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.anc_goal = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.anc_re = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.anc_time = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.anc_h = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.M_h = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.M_z = nn.Parameter(torch.randn(u_g, d_model, dtype=dtype) * (1.0 / math.sqrt(d_model)))

        init_rate = max(min(1.0 / max(tau_init, 1e-2), gamma_max - 1e-4), gamma_min + 1e-4)
        frac = (init_rate - gamma_min) / max(gamma_max - gamma_min, 1e-6)
        logit = math.log(max(frac, 1e-6) / max(1.0 - frac, 1e-6))
        self._init_gamma_logit = float(logit)
        self.gamma_h_raw = nn.Parameter(torch.full((d_model,), logit, dtype=dtype))
        self.gamma_z_raw = nn.Parameter(torch.full((u_g,), logit, dtype=dtype))
        self.gamma_a_raw = nn.Parameter(torch.full((u_g,), logit, dtype=dtype))

        # Goal-conditioned GRU for isolated WorkStep
        self.W_init_work = nn.Linear(d_model, d_model, dtype=dtype)
        self.work_port_h = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.work_port_u = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.work_port_goal = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.work_port_re = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        s_gru = 1.0 / math.sqrt(d_model)
        self.work_w_ih = nn.Parameter(torch.randn(3 * d_model, d_model, dtype=dtype) * s_gru)
        self.work_w_hh = nn.Parameter(torch.randn(3 * d_model, d_model, dtype=dtype) * s_gru)
        self.work_b_ih = nn.Parameter(torch.zeros(3 * d_model, dtype=dtype))
        self.work_b_hh = nn.Parameter(torch.zeros(3 * d_model, dtype=dtype))

    def rates(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        span = self.gamma_max - self.gamma_min
        gh = self.gamma_min + span * torch.sigmoid(self.gamma_h_raw)
        gz = self.gamma_min + span * torch.sigmoid(self.gamma_z_raw)
        ga = self.gamma_min + span * torch.sigmoid(self.gamma_a_raw)
        return gh, gz, ga

    def assemble_bus(
        self,
        h_norm: torch.Tensor,
        u_n: torch.Tensor,
        m_g: torch.Tensor,
        *,
        r_e: torch.Tensor | None = None,
        goal_n: torch.Tensor | None = None,
        action_n: torch.Tensor | None = None,
        time_emb: torch.Tensor | None = None,
        source_emb: torch.Tensor | None = None,
        drives: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_bus = self.port_h(h_norm) + self.port_u(u_n) + self.port_m(m_g)
        if r_e is not None:
            x_bus = x_bus + self.port_re(r_e)
        if goal_n is not None:
            x_bus = x_bus + self.port_goal(goal_n)
        if action_n is not None:
            x_bus = x_bus + self.port_action(action_n)
        if time_emb is not None:
            x_bus = x_bus + self.port_time(time_emb)
        if source_emb is not None:
            x_bus = x_bus + self.port_source(source_emb)
        if drives is not None:
            x_bus = x_bus + self.port_drives(drives)
        return cast(torch.Tensor, x_bus)

    def assemble_anchor_bus(
        self,
        u_n: torch.Tensor,
        goal_n: torch.Tensor,
        r_e: torch.Tensor,
        time_emb: torch.Tensor,
        h_norm: torch.Tensor,
    ) -> torch.Tensor:
        return cast(
            torch.Tensor,
            self.anc_u(u_n)
            + self.anc_goal(goal_n)
            + self.anc_re(r_e)
            + self.anc_time(time_emb)
            + self.anc_h(h_norm),
        )

    @torch.no_grad()
    def grow_units_neutral_(
        self,
        k_new: int,
        *,
        birth_tag: str = "b",
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> list[str]:
        """Double-neutral unit birth: `R_new=0, W_in_new=0, M_z_new=0, P_new` orthonormal."""
        if k_new <= 0:
            return []
        dev, dt = self.R.device, self.R.dtype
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
    ) -> dict[str, Any]:
        rm_set = {int(i) for i in remove_indices if 0 <= int(i) < self.u_g}
        keep_indices = [i for i in range(self.u_g) if i not in rm_set]
        if len(keep_indices) < max(1, min_units):
            return {"removed": [], "keep_indices": list(range(self.u_g)), "u_g": self.u_g}
        removed_ids = [self.unit_ids[i] for i in range(self.u_g) if i in rm_set]
        if not removed_ids:
            return {"removed": [], "keep_indices": keep_indices, "u_g": self.u_g}
        keep_t = torch.tensor(keep_indices, device=self.R.device, dtype=torch.long)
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
        return {"removed": removed_ids, "keep_indices": keep_indices, "u_g": self.u_g}

    @torch.no_grad()
    def grow_rec_rank_neutral_(
        self,
        k_rank: int,
        *,
        birth_tag: str = "rk",
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> list[str]:
        """Exact zero-perturbation rank birth: `W_out_new=0`, `W_in[:, old_r:]` random/orthonormal.

        Because `W_out[old_r:, :] == 0`, `z_lat[old_r:] == 0` at birth (`max_abs_diff == 0.0`), while
        non-zero `W_in[:, old_r:]` immediately supplies gradients to `W_out[old_r:, :]` on Step 1.
        """
        if k_rank <= 0:
            return []
        dev, dt = self.W_in.device, self.W_in.dtype
        old_r = self.rec_rank
        new_r = old_r + int(k_rank)

        w_out = torch.zeros(new_r, self.u_g, device=dev, dtype=dt)
        w_out[:old_r, :].copy_(self.W_out.detach())
        self.W_out = nn.Parameter(w_out)

        gen = torch.Generator(device=dev).manual_seed(seed)
        if credit_directions is not None and credit_directions.numel() > 0:
            cd = credit_directions.detach().to(device=dev, dtype=dt)
            if cd.ndim == 2 and cd.shape[0] == self.u_g:
                cols = cd.shape[1]
                if cols < k_rank:
                    extra = torch.randn(
                        self.u_g, k_rank - cols, generator=gen, device=dev, dtype=dt
                    )
                    cd = torch.cat([cd, extra], dim=1)
                w_in_new = cd[:, :k_rank]
            else:
                w_in_new = torch.randn(self.u_g, k_rank, generator=gen, device=dev, dtype=dt)
        else:
            w_in_new = torch.randn(self.u_g, k_rank, generator=gen, device=dev, dtype=dt)
        w_in_new = w_in_new / max(1.0, float(w_in_new.norm(dim=0, keepdim=True).max().item())) * 0.1

        w_in = torch.zeros(self.u_g, new_r, device=dev, dtype=dt)
        w_in[:, :old_r].copy_(self.W_in.detach())
        w_in[:, old_r:].copy_(w_in_new)
        self.W_in = nn.Parameter(w_in)

        new_ids = [f"{birth_tag}/{i}" for i in range(k_rank)]
        self.rank_ids.extend(new_ids)
        self.rec_rank = new_r
        return new_ids

    @torch.no_grad()
    def retire_and_compact_ranks_(
        self, remove_indices: Sequence[int], *, min_rank: int = 8
    ) -> dict[str, Any]:
        rm_set = {int(i) for i in remove_indices if 0 <= int(i) < self.rec_rank}
        keep_indices = [i for i in range(self.rec_rank) if i not in rm_set]
        if len(keep_indices) < max(1, min_rank):
            return {
                "removed": [],
                "keep_indices": list(range(self.rec_rank)),
                "rec_rank": self.rec_rank,
            }
        removed_ids = [self.rank_ids[i] for i in range(self.rec_rank) if i in rm_set]
        if not removed_ids:
            return {"removed": [], "keep_indices": keep_indices, "rec_rank": self.rec_rank}
        keep_t = torch.tensor(keep_indices, device=self.W_in.device, dtype=torch.long)
        self.W_in = nn.Parameter(self.W_in.detach().index_select(1, keep_t).clone())
        self.W_out = nn.Parameter(self.W_out.detach().index_select(0, keep_t).clone())
        self.rank_ids = [self.rank_ids[i] for i in keep_indices]
        self.rec_rank = len(keep_indices)
        return {"removed": removed_ids, "keep_indices": keep_indices, "rec_rank": self.rec_rank}

    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        if k_dim <= 0:
            return
        dev, dt = self.R.device, self.R.dtype
        d_old = self.d_model
        d_new = d_old + k_dim

        # Cross-group projections
        self.k_proj = _expand_linear_square(self.k_proj, k_dim, ur_std=0.02, gen=gen)
        self.v_proj = _expand_linear_square(self.v_proj, k_dim, ur_std=0.02, gen=gen)
        self.q_proj_h = _expand_linear_square(self.q_proj_h, k_dim, ur_std=0.02, gen=gen)
        self.q_proj_u = _expand_linear_square(self.q_proj_u, k_dim, ur_std=0.02, gen=gen)
        self.q_proj_goal = _expand_linear_square(self.q_proj_goal, k_dim, ur_std=0.02, gen=gen)

        # Event bus ports
        for attr in (
            "port_h",
            "port_u",
            "port_m",
            "port_re",
            "port_goal",
            "port_action",
            "port_time",
            "port_source",
        ):
            setattr(
                self,
                attr,
                _expand_linear_square(getattr(self, attr), k_dim, ur_std=0.02, gen=gen),
            )
        self.port_drives = _expand_linear_out(self.port_drives, k_dim)

        # Unit projections: R & C_proj keep existing outputs exact for zeroed bus coords while
        # breaking symmetry on input cols [d_old:]; P appends zero rows so new bus coords birth at 0.
        r_new = torch.zeros(self.u_g, d_new, device=dev, dtype=dt)
        r_new[:, :d_old].copy_(self.R.detach())
        r_new[:, d_old:].copy_(
            _rand_tensor((self.u_g, k_dim), std=0.02, gen=gen, device=dev, dtype=dt)
        )
        self.R = nn.Parameter(r_new)

        c_new = torch.zeros(self.u_g, d_new, device=dev, dtype=dt)
        c_new[:, :d_old].copy_(self.C_proj.detach())
        c_new[:, d_old:].copy_(
            _rand_tensor((self.u_g, k_dim), std=0.02, gen=gen, device=dev, dtype=dt)
        )
        self.C_proj = nn.Parameter(c_new)

        p_new = torch.zeros(d_new, self.u_g, device=dev, dtype=dt)
        p_new[:d_old, :].copy_(self.P.detach())
        self.P = nn.Parameter(p_new)

        self.L_proj = _expand_linear_square(self.L_proj, k_dim, ur_std=0.02, gen=gen)
        self.W_proj = _expand_linear_square(self.W_proj, k_dim, ur_std=0.02, gen=gen)

        # Anchors & rates
        for attr in ("anc_u", "anc_goal", "anc_re", "anc_time", "anc_h", "M_h"):
            setattr(
                self,
                attr,
                _expand_linear_square(getattr(self, attr), k_dim, ur_std=0.02, gen=gen),
            )
        mz_new = torch.zeros(self.u_g, d_new, device=dev, dtype=dt)
        mz_new[:, :d_old].copy_(self.M_z.detach())
        mz_new[:, d_old:].copy_(
            _rand_tensor((self.u_g, k_dim), std=0.02, gen=gen, device=dev, dtype=dt)
        )
        self.M_z = nn.Parameter(mz_new)

        gh_fill = (
            float(self.gamma_h_raw.detach().median().item())
            if self.gamma_h_raw.numel() > 0
            else self._init_gamma_logit
        )
        gh_new = torch.full((d_new,), gh_fill, device=dev, dtype=dt)
        gh_new[:d_old].copy_(self.gamma_h_raw.detach())
        self.gamma_h_raw = nn.Parameter(gh_new)

        # WorkStep
        self.W_init_work = _expand_linear_square(self.W_init_work, k_dim, ur_std=0.02, gen=gen)
        for attr in ("work_port_h", "work_port_u", "work_port_goal", "work_port_re"):
            setattr(
                self,
                attr,
                _expand_linear_square(getattr(self, attr), k_dim, ur_std=0.02, gen=gen),
            )
        self.work_w_ih, self.work_w_hh, self.work_b_ih, self.work_b_hh = _expand_gru_gate_weights(
            self.work_w_ih,
            self.work_w_hh,
            self.work_b_ih,
            self.work_b_hh,
            d_old,
            k_dim,
            ur_std=0.02,
            gen=gen,
        )
        self.d_model = d_new


# =============================================================================
# Complete Event Neural Graph v6
# =============================================================================
class TaijiEventGraphV6(nn.Module):
    """Complete `taiji-native-event-graph-v6` with 5-axis open-ended neutral growth."""

    def __init__(
        self,
        cfg: V6GraphConfig | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V6GraphConfig()
        self.dtype = dtype
        c = self.cfg

        self.d_ref = int(c.d_ref) if int(c.d_ref) > 0 else int(c.d_model)
        self.wb_n_heads = max(1, int(c.wb_n_heads))
        self.expr_ctx_n_heads = max(1, int(c.expr_ctx_n_heads))
        if c.d_model % self.wb_n_heads != 0 or c.d_model % self.expr_ctx_n_heads != 0:
            raise ValueError(
                f"d_model={c.d_model} must be divisible by wb_n_heads={self.wb_n_heads} "
                f"and expr_ctx_n_heads={self.expr_ctx_n_heads}"
            )
        self.wb_head_dim_ref = (
            int(c.head_dim_ref) if int(c.head_dim_ref) > 0 else int(c.d_model // self.wb_n_heads)
        )
        self.ec_head_dim_ref = (
            int(c.head_dim_ref)
            if int(c.head_dim_ref) > 0
            else int(c.d_model // self.expr_ctx_n_heads)
        )

        taus = list(c.taus[: c.n_groups])
        while len(taus) < c.n_groups:
            taus.append(taus[-1] * 10.0)
        deltas = list(c.deltas[: c.n_evidence_heads])
        while len(deltas) < c.n_evidence_heads:
            deltas.append(deltas[-1] * 2.0 if deltas else 0.0)
        self.deltas: tuple[float, ...] = tuple(deltas)

        self.text_organ = V6ByteTextOrgan(
            vocab_size=c.vocab_size,
            byte_emb_dim=c.byte_emb_dim,
            d_model=c.d_model,
            dtype=dtype,
        )

        self.groups = nn.ModuleList(
            [
                V6EventGroup(
                    c.d_model,
                    c.u_per_group,
                    c.rec_rank,
                    c.p_drives,
                    taus[i],
                    d_ref=self.d_ref,
                    gamma_min=c.gamma_min,
                    gamma_max=c.gamma_max,
                    dtype=dtype,
                )
                for i in range(c.n_groups)
            ]
        )
        self.residual_groups = nn.ModuleList()

        # Serial event stages (depth axis)
        serial_h = max(c.d_model, int(round(c.d_model * c.serial_hidden_mult)))
        self.serial_stages = nn.ModuleList(
            [
                V6SerialResidualBlock(
                    c.d_model, serial_h, d_ref=self.d_ref, neutral=(i > 0), dtype=dtype
                )
                for i in range(max(0, int(c.n_serial_stages)))
            ]
        )

        # Common group readout (additive h + g so bus expansion stays clean)
        self.readout_q_h = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.readout_q_g = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.readout_v = nn.Linear(c.d_model, 1, bias=False, dtype=dtype)
        self.readout_res = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.readout_res.weight)

        # Causal working-buffer self-attention
        self.wb_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_rel_bias = nn.Parameter(
            torch.zeros(self.wb_n_heads, c.work_buffer_cap, dtype=dtype)
        )

        # Iterative slot-attention object binder
        self.n_obj_slots = int(c.n_obj_slots)
        self.obj_slot_init = nn.Parameter(
            torch.randn(self.n_obj_slots, c.d_model, dtype=dtype) * (1.0 / math.sqrt(c.d_model))
        )
        self.obj_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_k = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_v = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        s_obj = 1.0 / math.sqrt(c.d_model)
        self.obj_w_ih = nn.Parameter(torch.randn(3 * c.d_model, c.d_model, dtype=dtype) * s_obj)
        self.obj_w_hh = nn.Parameter(torch.randn(3 * c.d_model, c.d_model, dtype=dtype) * s_obj)
        self.obj_b_ih = nn.Parameter(torch.zeros(3 * c.d_model, dtype=dtype))
        self.obj_b_hh = nn.Parameter(torch.zeros(3 * c.d_model, dtype=dtype))
        self.obj_rel_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.obj_rel_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.obj_rel_out.weight)

        # Revocable ridge-regression evidence memory M_E
        self.phi_enc = nn.Linear(c.d_model, c.d_model, dtype=dtype)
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
        self.lambdas = nn.Parameter(torch.full((c.n_evidence_heads,), 0.25, dtype=dtype))
        self.r_e_out = nn.Linear(c.n_evidence_heads * c.mem_v, c.d_model, dtype=dtype)
        self.mem_readout_proj = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.mem_readout_proj.weight)
        self.work_readout_proj = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        nn.init.zeros_(self.work_readout_proj.weight)

        # Conditioned option policy (additive bus encoders for H, W, drives, scalars)
        self.opt_enc_h = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.opt_enc_w = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.opt_enc_drv = nn.Linear(c.p_drives, c.d_model, bias=False, dtype=dtype)
        self.opt_enc_scl = nn.Linear(3, c.d_model, bias=False, dtype=dtype)
        self.opt_emb = nn.Embedding(c.n_options, c.d_model, dtype=dtype)
        self.opt_P = nn.Linear(c.d_model, c.d_model, dtype=dtype)
        self.opt_head_s = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.opt_head_e = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.opt_head_ep = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.opt_head_meta = nn.Linear(2, c.d_model, bias=False, dtype=dtype)
        self.opt_head_out = nn.Linear(c.d_model, 3, dtype=dtype)
        self.value_head = nn.Linear(c.d_model, 1, dtype=dtype)
        self.term_head_s = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.term_head_e = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.term_head_out = nn.Linear(c.d_model, 1, dtype=dtype)
        self.arg_disc_s = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.arg_disc_e = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.arg_disc_out = nn.Linear(c.d_model, 4, dtype=dtype)
        self.arg_cont_s = nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.arg_cont_e = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.arg_cont_out = nn.Linear(c.d_model, 2, dtype=dtype)

        # Ensemble world predictor (L heads, additive input ports -> bus-expandable)
        self.world_in_h = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.d_model, bias=True, dtype=dtype)
                for _ in range(c.n_world_heads)
            ]
        )
        self.world_in_g = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
                for _ in range(c.n_world_heads)
            ]
        )
        self.world_in_a = nn.ModuleList(
            [
                nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
                for _ in range(c.n_world_heads)
            ]
        )
        self.world_in_dt = nn.ModuleList(
            [nn.Linear(1, c.d_model, bias=False, dtype=dtype) for _ in range(c.n_world_heads)]
        )
        self.world_out_mean = nn.ModuleList(
            [nn.Linear(c.d_model, c.d_model, dtype=dtype) for _ in range(c.n_world_heads)]
        )
        self.world_out_logvar = nn.ModuleList(
            [nn.Linear(c.d_model, c.d_model, dtype=dtype) for _ in range(c.n_world_heads)]
        )
        self.world_out_meta = nn.ModuleList(
            [nn.Linear(c.d_model, 3, dtype=dtype) for _ in range(c.n_world_heads)]
        )

        # Independent expression plane `D` (additive GRU + cross-readout + serial expr_layers)
        self.expr_byte_emb = nn.Embedding(c.vocab_size, c.d_model, dtype=dtype)
        s_exp = 1.0 / math.sqrt(c.d_model)
        self.expr_w_ih = nn.Parameter(torch.randn(3 * c.d_model, c.d_model, dtype=dtype) * s_exp)
        self.expr_w_hh = nn.Parameter(torch.randn(3 * c.d_model, c.d_model, dtype=dtype) * s_exp)
        self.expr_b_ih = nn.Parameter(torch.zeros(3 * c.d_model, dtype=dtype))
        self.expr_b_hh = nn.Parameter(torch.zeros(3 * c.d_model, dtype=dtype))
        self.expr_ctx_q = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_k_h = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_k_u = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_v_h = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_v_u = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_out = nn.Linear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.expr_ctx_rel_bias = nn.Parameter(
            torch.zeros(self.expr_ctx_n_heads, c.work_buffer_cap, dtype=dtype)
        )
        self.expr_layers = nn.ModuleList(
            [
                V6SerialResidualBlock(
                    c.d_model, serial_h, d_ref=self.d_ref, neutral=(i > 0), dtype=dtype
                )
                for i in range(max(0, int(c.n_expr_layers)))
            ]
        )
        self.expr_lm_head = nn.Linear(c.d_model, c.vocab_size, dtype=dtype)

        self.growth_lineage: list[dict[str, Any]] = []
        self._last_enc_digest: str = self.encoder_param_digest()

    # =========================================================================
    # Helpers, Readout, Slot Binding & enc_rev Tracking
    # =========================================================================
    def _apply_serial_stages(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for blk in self.serial_stages:
            out = blk(out)
        return out

    def _apply_expr_layers(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for blk in self.expr_layers:
            out = blk(out)
        return out

    def common_group_readout(
        self,
        h_list: list[torch.Tensor],
        goal: torch.Tensor | None = None,
        res_h: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev, dt = self.device, self.lambdas.dtype
        if not h_list:
            base = torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        else:
            H = torch.stack(h_list, dim=0)  # (G, d)
            g_vec = (
                goal if goal is not None else torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
            )
            scores = self.readout_v(
                torch.tanh(self.readout_q_h(H) + self.readout_q_g(g_vec).unsqueeze(0))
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
        K = self.obj_k(entity_obs)
        V = self.obj_v(entity_obs)
        next_slots = S
        slot_probs = torch.empty(
            (self.n_obj_slots, entity_obs.shape[0]), device=S.device, dtype=S.dtype
        )
        attn_scale = 1.0 / math.sqrt(self.d_ref)
        for _ in range(max(1, int(n_iters))):
            Q = self.obj_q(next_slots)
            attn_logits = (Q @ K.T) * attn_scale
            slot_probs = F.softmax(attn_logits, dim=0)
            denom = slot_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            updates = (slot_probs @ V) / denom
            next_slots = torch._VF.gru_cell(
                updates,
                next_slots,
                self.obj_w_ih,
                self.obj_w_hh,
                self.obj_b_ih,
                self.obj_b_hh,
            )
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
        q = self.obj_rel_q(query)
        w = F.softmax((slots @ q) / math.sqrt(self.d_ref), dim=0)
        pooled = (w.unsqueeze(-1) * slots).sum(dim=0)
        return cast(torch.Tensor, self.obj_rel_out(pooled))

    def encoder_param_names(self) -> list[str]:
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
        h = hashlib.sha256()
        sd = dict(self.named_parameters())
        for name in self.encoder_param_names():
            h.update(name.encode("utf-8"))
            h.update(sd[name].detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    def check_and_bump_enc_rev_(self, state: V6SubjectState) -> bool:
        cur = self.encoder_param_digest()
        if cur != self._last_enc_digest:
            self._last_enc_digest = cur
            state.enc_rev += 1
            return True
        return False

    def policy_chain_digest(self, *, legal_mask_version: str = "v6-mask-1") -> str:
        h = hashlib.sha256()
        h.update(legal_mask_version.encode("utf-8"))
        h.update(str(self.topology_summary()).encode("utf-8"))
        for name, p in sorted(self.named_parameters()):
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    @property
    def device(self) -> torch.device:
        return self.lambdas.device

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def topology_summary(self) -> dict[str, Any]:
        grps = [cast(V6EventGroup, g) for g in self.groups]
        return {
            "d_model": self.cfg.d_model,
            "d_ref": self.d_ref,
            "n_groups": len(grps),
            "group_units": [g.u_g for g in grps],
            "group_rec_ranks": [g.rec_rank for g in grps],
            "n_serial_stages": len(self.serial_stages),
            "n_expr_layers": len(self.expr_layers),
            "n_residual_groups": len(self.residual_groups),
            "n_evidence_heads": len(self.K_heads),
            "work_buffer_cap": self.cfg.work_buffer_cap,
            "total_params": self.count_parameters(),
        }

    def init_state(self, subject_id: str = "taiji-v6-subject") -> V6SubjectState:
        dev, dt = self.device, self.lambdas.dtype
        c = self.cfg
        h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        z = [torch.zeros(cast(V6EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        a = [torch.zeros(cast(V6EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        mu_h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        mu_z = [torch.zeros(cast(V6EventGroup, g).u_g, device=dev, dtype=dt) for g in self.groups]
        gh, gz, ga = [], [], []
        for g in self.groups:
            rh, rz, ra = cast(V6EventGroup, g).rates()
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
        expr = V6ExpressionState(dec_h=torch.zeros(c.d_model, device=dev, dtype=dt))
        a_pub = [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(n_ev)]
        b_pub = [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(n_ev)]
        return V6SubjectState(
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

    # =========================================================================
    # Operator 1: Flow
    # =========================================================================
    def op_flow(self, state: V6SubjectState, dt: float) -> V6SubjectState:
        if dt < 0.0:
            raise ValueError(f"Negative external time step dt={dt} is forbidden.")
        nxt = state.clone_detached()
        if dt == 0.0:
            return nxt
        for g in range(self.cfg.n_groups):
            nxt.h[g] = nxt.mu_h[g] + torch.exp(-nxt.gamma_h[g] * dt) * (nxt.h[g] - nxt.mu_h[g])
            nxt.z[g] = nxt.mu_z[g] + torch.exp(-nxt.gamma_z[g] * dt) * (nxt.z[g] - nxt.mu_z[g])
            nxt.a[g] = torch.exp(-nxt.gamma_a[g] * dt) * nxt.a[g]
        for r_idx, rg_mod in enumerate(self.residual_groups):
            if r_idx < len(nxt.res_h):
                rg = cast(V6AdditiveResidualGroup, rg_mod)
                nxt.res_h[r_idx] = nxt.res_h[r_idx] * torch.exp(-F.softplus(rg.decay_rate) * dt)
        for j in range(min(len(nxt.A), len(self.K_heads))):
            decay = math.exp(-self.deltas[j] * dt)
            nxt.A[j] = nxt.A[j] * decay
            nxt.B[j] = nxt.B[j] * decay
            for sc in nxt.A_by_scope:
                if j < len(nxt.A_by_scope[sc]):
                    nxt.A_by_scope[sc][j] = nxt.A_by_scope[sc][j] * decay
                    nxt.B_by_scope[sc][j] = nxt.B_by_scope[sc][j] * decay
        nxt.t_env += float(dt)
        return nxt

    # =========================================================================
    # Operator 2: Revocable Evidence Memory M_E
    # =========================================================================
    def encode_record(
        self, raw_vec: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        phi = torch.tanh(self.phi_enc(scale_floor_norm_v6(raw_vec, d_ref=self.d_ref)))
        ks, vs, ws = [], [], []
        for j in range(len(self.K_heads)):
            ks.append(bound_vec_v6(self.K_heads[j](phi)))
            vs.append(self.V_heads[j](phi))
            ws.append(F.softplus(self.write_heads[j](phi)).squeeze(-1) + 1e-4)
        return ks, vs, ws

    def solve_F(
        self, A_j: torch.Tensor, B_j: torch.Tensor, head_idx: int, *, scale: float = 1.0
    ) -> torch.Tensor:
        lam = self.cfg.lambda_min + F.softplus(self.lambdas[head_idx])
        k = A_j.shape[0]
        eye = torch.eye(k, device=A_j.device, dtype=torch.float32)
        mat = A_j.float() + (lam.float() * float(scale)) * eye
        rhs = B_j.float()
        try:
            chol = torch.linalg.cholesky(mat)
            out = torch.cholesky_solve(rhs, chol)
        except RuntimeError:
            out = torch.linalg.solve(mat + 1e-4 * eye, rhs)
        return out.to(dtype=B_j.dtype)

    def _ensure_scope_buckets_(self, state: V6SubjectState, scope: str) -> None:
        if scope not in state.A_by_scope:
            dev, dt = self.device, self.lambdas.dtype
            n_ev = len(self.K_heads)
            state.A_by_scope[scope] = [
                torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                for _ in range(n_ev)
            ]
            state.B_by_scope[scope] = [
                torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                for _ in range(n_ev)
            ]

    def _apply_ridge_mass_scaling_(self, state: V6SubjectState, head_idx: int) -> bool:
        if head_idx >= len(state.A):
            return False
        trace_val = float(torch.trace(state.A[head_idx]).detach().item())
        max_mass = float(self.cfg.max_weight_mass)
        if trace_val <= max_mass or max_mass <= 0.0:
            return False
        alpha = max_mass / trace_val
        lam_j = self.cfg.lambda_min + F.softplus(self.lambdas[head_idx])
        state.A[head_idx], state.B[head_idx], _ = scale_ridge_stats(
            state.A[head_idx], state.B[head_idx], lam_j, alpha
        )
        for sc in state.A_by_scope:
            if head_idx < len(state.A_by_scope[sc]):
                state.A_by_scope[sc][head_idx], state.B_by_scope[sc][head_idx], _ = (
                    scale_ridge_stats(
                        state.A_by_scope[sc][head_idx],
                        state.B_by_scope[sc][head_idx],
                        lam_j,
                        alpha,
                    )
                )
        while len(state.ridge_scales) <= head_idx:
            state.ridge_scales.append(1.0)
        state.ridge_scales[head_idx] *= alpha
        return True

    def _enforce_contribution_budget_(self, state: V6SubjectState) -> int:
        cap = int(self.cfg.max_contributions)
        if cap <= 0:
            return 0
        evicted = 0
        while len(state.contributions) > cap:
            state.contributions.pop(0)
            evicted += 1
        if evicted > 0:
            state.evicted_contribution_count += evicted
            state.exact_revocation_guaranteed = False
            state.exact_revocation_horizon_seq = max(
                state.exact_revocation_horizon_seq, state.event_seq
            )
        return evicted

    def _subtract_contribution_(self, state: V6SubjectState, c: V6EvidenceContribution) -> None:
        if not c.active or c.head_id >= len(state.A):
            return
        self._ensure_scope_buckets_(state, c.access_scope)
        dt_i = max(0.0, state.t_env - c.t_i)
        sc_j = state.ridge_scales[c.head_id] if c.head_id < len(state.ridge_scales) else 1.0
        w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
        kk = torch.outer(c.k, c.k)
        kv = torch.outer(c.k, c.v)
        state.A[c.head_id] = state.A[c.head_id] - w_now * kk
        state.B[c.head_id] = state.B[c.head_id] - w_now * kv
        if c.access_scope in state.A_by_scope and c.head_id < len(state.A_by_scope[c.access_scope]):
            state.A_by_scope[c.access_scope][c.head_id] = (
                state.A_by_scope[c.access_scope][c.head_id] - w_now * kk
            )
            state.B_by_scope[c.access_scope][c.head_id] = (
                state.B_by_scope[c.access_scope][c.head_id] - w_now * kv
            )
        c.active = False

    def _rebuild_evidence_stats_(self, state: V6SubjectState) -> None:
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
        state: V6SubjectState,
        *,
        bump_if_changed: bool = True,
    ) -> tuple[V6SubjectState, dict[str, Any]]:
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
            ks, vs, _ = self.encode_record(
                c.raw_vec.to(device=self.device, dtype=self.lambdas.dtype)
            )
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
        state: V6SubjectState,
        *,
        action: Literal["add", "fact_update", "supersede", "revoke", "delete", "reweight"],
        record_id: str = "",
        revision: int = 1,
        source_kind: str | None = None,
        raw_vec: torch.Tensor | None = None,
        confidence: float = 1.0,
        dependencies: Sequence[str] = (),
        new_weight_scale: float = 1.0,
        new_weight: float | None = None,
        access_scope: str | None = None,
        origin_source_id: str = "",
        supersedes_record_id: str | None = None,
    ) -> tuple[V6SubjectState, dict[str, Any]]:
        nxt = state.clone_detached()

        if action in ("add", "fact_update", "supersede"):
            eff_scope = access_scope or "public"
            eff_source_kind = source_kind or "external_observation"
            eff_supersede = supersedes_record_id
            if action == "supersede" and not eff_supersede and record_id:
                eff_supersede = record_id
            key = (str(record_id), int(revision))
            if action == "add" and record_id and key in nxt.seen_event_keys:
                return nxt, {"op": action, "deduplicated": True, "record_id": record_id}
            if action == "add" and record_id and not eff_supersede and record_id in nxt.revoked_ids:
                return nxt, {"op": action, "skipped": True, "reason": "previously_revoked"}

            superseded_count = 0
            if eff_supersede:
                for c in nxt.contributions:
                    if c.active and c.record_id == eff_supersede:
                        self._subtract_contribution_(nxt, c)
                        c.superseded_by = str(record_id or eff_supersede)
                        superseded_count += 1
            if action == "supersede" and raw_vec is None:
                return nxt, {
                    "op": "supersede",
                    "superseded_contributions": superseded_count,
                    "record_id": record_id,
                }
            if raw_vec is None:
                raise ValueError(f"`raw_vec` is required for evidence `{action}`.")

            origin = origin_source_id or record_id
            is_repost = eff_source_kind in ("self_summary", "history_replay") or any(
                c.active and c.w > 0.0 and c.origin_source_id == origin and c.record_id != record_id
                for c in nxt.contributions
            )
            if record_id:
                nxt.seen_event_keys.add(key)
            self._ensure_scope_buckets_(nxt, str(eff_scope))
            raw_on_dev = raw_vec.to(device=self.device, dtype=self.lambdas.dtype)
            raw_det = raw_on_dev.detach().clone()
            ks, vs, ws = self.encode_record(raw_on_dev)
            eff_conf = 0.0 if is_repost else max(0.0, float(confidence))
            scaled_heads: list[int] = []
            for j in range(len(self.K_heads)):
                sc_j = nxt.ridge_scales[j] if j < len(nxt.ridge_scales) else 1.0
                w_j = float(eff_conf * ws[j].detach().item())
                kd, vd = ks[j].detach(), vs[j].detach()
                kk = torch.outer(kd, kd)
                kv = torch.outer(kd, vd)
                nxt.A[j] = nxt.A[j] + (w_j * sc_j) * kk
                nxt.B[j] = nxt.B[j] + (w_j * sc_j) * kv
                nxt.A_by_scope[eff_scope][j] = nxt.A_by_scope[eff_scope][j] + (w_j * sc_j) * kk
                nxt.B_by_scope[eff_scope][j] = nxt.B_by_scope[eff_scope][j] + (w_j * sc_j) * kv
                nxt.contributions.append(
                    V6EvidenceContribution(
                        record_id=str(record_id),
                        revision=int(revision),
                        source_kind=str(eff_source_kind),
                        enc_rev=nxt.enc_rev,
                        head_id=j,
                        k=kd,
                        v=vd,
                        w=w_j,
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
            evicted = self._enforce_contribution_budget_(nxt)
            return nxt, {
                "op": action,
                "deduplicated": False,
                "repost_suppressed": is_repost,
                "superseded_contributions": superseded_count,
                "scaled_heads": scaled_heads,
                "evicted": evicted,
                "evicted_contributions": evicted,
                "record_id": record_id,
                "revision": int(revision),
            }

        if action in ("revoke", "delete"):
            seed_ids: set[str] = {record_id} if record_id else set()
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
                    seed_ids.add(c.record_id)
            target_set = set(seed_ids)
            changed = True
            while changed:
                changed = False
                for c in nxt.contributions:
                    if (
                        c.active
                        and c.record_id not in target_set
                        and any(dep in target_set for dep in c.dependencies)
                    ):
                        target_set.add(c.record_id)
                        changed = True

            revoked_count = 0
            deleted_keys: set[tuple[str, int]] = set()
            deleted_records: set[str] = set()
            remaining_contribs: list[V6EvidenceContribution] = []
            for c in nxt.contributions:
                match_id_kind = (bool(source_kind) and c.source_kind == source_kind) or (
                    bool(target_set)
                    and (
                        c.record_id in target_set
                        or any(dep in target_set for dep in c.dependencies)
                    )
                )
                match_scope = bool(access_scope) and c.access_scope == access_scope
                matched = (
                    (
                        match_id_kind
                        and (
                            match_scope if access_scope and c.record_id not in target_set else True
                        )
                    )
                    if has_id_or_kind
                    else match_scope
                )
                if c.record_id in target_set and not (
                    access_scope and not has_id_or_kind and c.access_scope != access_scope
                ):
                    matched = True
                if matched:
                    if c.active:
                        self._subtract_contribution_(nxt, c)
                        revoked_count += 1
                    if action == "delete":
                        c.k.zero_()
                        c.v.zero_()
                        if c.raw_vec is not None:
                            c.raw_vec.zero_()
                        deleted_keys.add((c.record_id, c.revision))
                        deleted_records.add(c.record_id)
                        continue
                remaining_contribs.append(c)
            nxt.contributions = remaining_contribs
            nxt.revoked_ids.update(target_set)
            if action == "delete":
                nxt.seen_event_keys.difference_update(deleted_keys)
                for dr in sorted(deleted_records):
                    if dr not in nxt.param_unlearning_required:
                        nxt.param_unlearning_required.append(dr)

            kept_wb, keep_src, keep_sc = [], [], []
            padded_scopes = list(nxt.work_buffer_scopes) + [()] * max(
                0, len(nxt.work_buffer) - len(nxt.work_buffer_scopes)
            )
            padded_sources = list(nxt.work_buffer_sources) + [()] * max(
                0, len(nxt.work_buffer) - len(nxt.work_buffer_sources)
            )
            for vec, srcs, scs in zip(
                nxt.work_buffer,
                padded_sources[: len(nxt.work_buffer)],
                padded_scopes[: len(nxt.work_buffer)],
                strict=True,
            ):
                src_tuple = (srcs,) if isinstance(srcs, str) else tuple(srcs)
                sc_tuple = (scs,) if isinstance(scs, str) else tuple(scs)
                if (
                    (source_kind and source_kind in src_tuple)
                    or any(t in src_tuple for t in target_set)
                    or (
                        access_scope
                        and not source_kind
                        and not record_id
                        and access_scope in sc_tuple
                    )
                ):
                    continue
                kept_wb.append(vec)
                keep_src.append(src_tuple)
                keep_sc.append(sc_tuple)
            nxt.work_buffer = kept_wb
            nxt.work_buffer_sources = keep_src
            nxt.work_buffer_scopes = keep_sc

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
                "revoked_records": sorted(target_set),
                "removed": revoked_count,
                "revoked_contributions": revoked_count,
                "rebuilt": rebuilt,
                "exact_revocation_guaranteed": nxt.exact_revocation_guaranteed,
            }

        if action == "reweight":
            if new_weight is None and not (source_kind or record_id):
                raise ValueError(
                    "`new_weight` or target record/source_kind required for `reweight`."
                )
            reweighted = 0
            for c in nxt.contributions:
                if c.active and (
                    (record_id and c.record_id == record_id)
                    or (source_kind and c.source_kind == source_kind)
                ):
                    self._ensure_scope_buckets_(nxt, c.access_scope)
                    dt_i = max(0.0, nxt.t_env - c.t_i)
                    sc_j = nxt.ridge_scales[c.head_id] if c.head_id < len(nxt.ridge_scales) else 1.0
                    target_w = (
                        float(new_weight)
                        if new_weight is not None
                        else max(0.0, c.w * float(new_weight_scale))
                    )
                    delta_w = (target_w - c.w) * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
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
                    c.w = float(target_w)
                    reweighted += 1
            return nxt, {"op": "reweight", "reweighted_contributions": reweighted}

        raise ValueError(f"Unknown evidence action: {action}")

    def read_evidence(
        self,
        state: V6SubjectState,
        query: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
    ) -> torch.Tensor:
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
                q_j = bound_vec_v6(self.Q_heads[j](query))
                reads.append(F_j.T @ q_j)
            else:
                reads.append(torch.zeros(self.cfg.mem_v, device=dev, dtype=dt))
        if not any_evidence:
            return torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        return cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))

    def read_evidence_support_sets(
        self,
        state: V6SubjectState,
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
                    q_j = bound_vec_v6(self.Q_heads[j](query))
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
    # Operator 3: EventJump
    # =========================================================================
    def op_event_jump(
        self,
        state: V6SubjectState,
        *,
        u_n: torch.Tensor,
        goal_n: torch.Tensor,
        action_n: torch.Tensor,
        time_emb: torch.Tensor,
        source_emb: torch.Tensor,
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
        entity_obs: torch.Tensor | None = None,
    ) -> V6SubjectState:
        nxt = state.clone_detached()
        r_e = self.read_evidence(nxt, goal_n, allowed_scopes=allowed_scopes)
        if entity_obs is not None:
            new_slots, bind_info = self.bind_objects(nxt.obj_slots, entity_obs)
            nxt.obj_slots = new_slots
            nxt.last_identity_entropy_norm = float(bind_info["identity_entropy_norm"])
            nxt.last_identity_uncertain = bool(bind_info["identity_uncertain"])

        res_delta = torch.zeros_like(u_n)
        for r_idx, rg_mod in enumerate(self.residual_groups):
            rg = cast(V6AdditiveResidualGroup, rg_mod)
            prev_r = nxt.res_h[r_idx] if r_idx < len(nxt.res_h) else torch.zeros_like(u_n)
            nxt_rh, d_rh = rg.step(prev_r, u_n, dt=0.0)
            if r_idx < len(nxt.res_h):
                nxt.res_h[r_idx] = nxt_rh
            else:
                nxt.res_h.append(nxt_rh)
            res_delta = res_delta + d_rh

        h_norm = [scale_floor_norm_v6(hg, d_ref=self.d_ref) for hg in nxt.h]
        k_st = torch.stack(
            [
                cast(V6EventGroup, self.groups[j]).k_proj(h_norm[j])
                for j in range(self.cfg.n_groups)
            ],
            dim=0,
        )
        v_st = torch.stack(
            [
                cast(V6EventGroup, self.groups[j]).v_proj(h_norm[j])
                for j in range(self.cfg.n_groups)
            ],
            dim=0,
        )

        new_h, new_z, new_a, new_mu_h, new_mu_z = [], [], [], [], []
        attn_scale = 1.0 / math.sqrt(self.d_ref)
        for g_idx, g_mod in enumerate(self.groups):
            grp = cast(V6EventGroup, g_mod)
            b_g = 2.0 * torch.sigmoid(grp.b_raw)
            eta_g = torch.sigmoid(grp.eta_raw)
            q_g = grp.q_proj_h(h_norm[g_idx]) + grp.q_proj_u(u_n) + grp.q_proj_goal(goal_n)
            attn = F.softmax((k_st @ q_g) * attn_scale, dim=0)
            m_g = (attn.unsqueeze(-1) * v_st).sum(dim=0)

            x_bus = grp.assemble_bus(
                h_norm[g_idx],
                u_n,
                m_g,
                r_e=r_e,
                goal_n=goal_n,
                action_n=action_n,
                time_emb=time_emb,
                source_emb=source_emb,
                drives=drives,
            )
            v_g = (
                F.linear(x_bus, grp.R)
                + F.linear(F.linear(nxt.z[g_idx], grp.W_out), grp.W_in)
                - b_g * nxt.a[g_idx]
            )
            c_g = torch.sigmoid(F.linear(x_bus, grp.C_proj, grp.c_bias))
            z_p = c_g * nxt.z[g_idx] + (1.0 - c_g) * torch.tanh(v_g)
            a_p = (1.0 - eta_g) * nxt.a[g_idx] + eta_g * z_p
            ell_g = torch.sigmoid(grp.L_proj(x_bus))
            cand_pre = grp.W_proj(x_bus) + F.linear(z_p, grp.P) + res_delta
            h_p = (1.0 - ell_g) * nxt.h[g_idx] + ell_g * torch.tanh(cand_pre)

            a_bus = grp.assemble_anchor_bus(u_n, goal_n, r_e, time_emb, h_norm[g_idx])
            mu_h_p = grp.M_h(a_bus)
            mu_z_p = F.linear(a_bus, grp.M_z)

            new_h.append(h_p)
            new_z.append(z_p)
            new_a.append(a_p)
            new_mu_h.append(mu_h_p)
            new_mu_z.append(mu_z_p)

        nxt.h, nxt.z, nxt.a, nxt.mu_h, nxt.mu_z = new_h, new_z, new_a, new_mu_h, new_mu_z
        nxt.event_seq += 1
        h_agg_step = self._apply_serial_stages(self.common_group_readout(new_h, goal_n, nxt.res_h))
        nxt.event_h_history.append(h_agg_step)
        nxt.event_u_history.append(u_n)
        if len(nxt.event_h_history) > self.cfg.work_buffer_cap:
            nxt.event_h_history = nxt.event_h_history[-self.cfg.work_buffer_cap :]
            nxt.event_u_history = nxt.event_u_history[-self.cfg.work_buffer_cap :]
        return nxt

    # =========================================================================
    # Operator 4: WorkStep (Isolated Working Memory)
    # =========================================================================
    def op_work_step(
        self,
        state: V6SubjectState,
        *,
        goal: torch.Tensor,
        source_mode: torch.Tensor,
        n_microsteps: int = 2,
        dep_sources: tuple[str, ...] = (),
        dep_scopes: tuple[str, ...] = (),
        allowed_scopes: set[str] | None = None,
        differentiable: bool = False,
        reset_work: bool = False,
    ) -> V6SubjectState:
        nxt = state if differentiable else state.clone_detached()
        w_cur: list[torch.Tensor] = []
        for g_idx, g_mod in enumerate(self.groups):
            grp = cast(V6EventGroup, g_mod)
            if reset_work or g_idx >= len(nxt.w_work):
                w_cur.append(torch.tanh(grp.W_init_work(nxt.h[g_idx])))
            else:
                w_cur.append(nxt.w_work[g_idx])
        r_e = self.read_evidence(nxt, goal, allowed_scopes=allowed_scopes)
        for _ in range(max(1, int(n_microsteps))):
            new_w: list[torch.Tensor] = []
            for g_idx, g_mod in enumerate(self.groups):
                grp = cast(V6EventGroup, g_mod)
                w_in = (
                    grp.work_port_h(nxt.h[g_idx])
                    + grp.work_port_u(source_mode)
                    + grp.work_port_goal(goal)
                    + grp.work_port_re(r_e)
                )
                w_next = torch._VF.gru_cell(
                    w_in.unsqueeze(0),
                    w_cur[g_idx].unsqueeze(0),
                    grp.work_w_ih,
                    grp.work_w_hh,
                    grp.work_b_ih,
                    grp.work_b_hh,
                ).squeeze(0)
                new_w.append(w_next)
            w_cur = new_w
        nxt.w_work = w_cur
        nxt.compute_step += max(1, int(n_microsteps))
        w_summary = self.common_group_readout(w_cur, goal)
        src_tuple = tuple(str(x) for x in dep_sources)
        sc_tuple = tuple(str(x) for x in dep_scopes)
        if differentiable:
            nxt.work_buffer = [*nxt.work_buffer, w_summary][-self.cfg.work_buffer_cap :]
            nxt.work_buffer_sources = [*nxt.work_buffer_sources, src_tuple][
                -self.cfg.work_buffer_cap :
            ]
            nxt.work_buffer_scopes = [*nxt.work_buffer_scopes, sc_tuple][
                -self.cfg.work_buffer_cap :
            ]
        else:
            nxt.work_buffer.append(w_summary.detach())
            nxt.work_buffer_sources.append(src_tuple)
            nxt.work_buffer_scopes.append(sc_tuple)
            if len(nxt.work_buffer) > self.cfg.work_buffer_cap:
                nxt.work_buffer = nxt.work_buffer[-self.cfg.work_buffer_cap :]
                nxt.work_buffer_sources = nxt.work_buffer_sources[-self.cfg.work_buffer_cap :]
                nxt.work_buffer_scopes = nxt.work_buffer_scopes[-self.cfg.work_buffer_cap :]
        return nxt

    # =========================================================================
    # Operator 5: Conditioned Option Policy
    # =========================================================================
    def op_option_step(
        self,
        state: V6SubjectState,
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
        base_h = self._apply_serial_stages(self.common_group_readout(state.h, goal, state.res_h))
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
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
        s = torch.tanh(
            self.opt_enc_h(h_agg)
            + self.opt_enc_w(w_agg)
            + self.opt_enc_drv(drives)
            + self.opt_enc_scl(scalars)
        )
        ps = self.opt_P(s)
        logits, qs, risks, betas = [], [], [], []
        h_s = self.opt_head_s(s)
        t_s = self.term_head_s(s)
        for idx in range(self.cfg.n_options):
            e_o = self.opt_emb(torch.tensor(idx, device=h_agg.device, dtype=torch.long))
            meta = torch.stack([costs[idx], deadlines[idx]])
            y_h = F.silu(
                h_s + self.opt_head_e(e_o) + self.opt_head_ep(e_o * ps) + self.opt_head_meta(meta)
            )
            out = self.opt_head_out(y_h)
            logits.append(out[0])
            qs.append(out[1])
            risks.append(out[2])
            betas.append(self.term_head_out(F.silu(t_s + self.term_head_e(e_o))).squeeze(-1))

        logit_vec = torch.stack(logits)
        q_vec = torch.stack(qs)
        risk_vec = torch.stack(risks)
        beta_term_all = torch.sigmoid(torch.stack(betas))
        val = self.value_head(s).squeeze(-1)

        all_illegal = not bool(legal_mask.any().item())
        if all_illegal:
            fb_kind = "verify" if fallback_mode == "verify" else "wait"
            chosen = V6_OPTION_KINDS.index(fb_kind)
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
        arg_disc_logits = self.arg_disc_out(F.silu(self.arg_disc_s(s) + self.arg_disc_e(e_chosen)))
        arg_disc_probs = F.softmax(arg_disc_logits, dim=-1)
        if forced_arg_discrete_idx is not None:
            arg_disc_idx = int(forced_arg_discrete_idx)
        elif sample_action and not all_illegal:
            arg_disc_idx = int(torch.multinomial(arg_disc_probs.detach().clamp(min=1e-9), 1).item())
        else:
            arg_disc_idx = int(torch.argmax(arg_disc_probs).item())

        arg_cont_raw = self.arg_cont_out(F.silu(self.arg_cont_s(s) + self.arg_cont_e(e_chosen)))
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
    # World Prediction & Bounded Imagination
    # =========================================================================
    def predict_world(
        self,
        state: V6SubjectState,
        goal: torch.Tensor,
        action: torch.Tensor,
        dt: float,
        *,
        horizon_dt: float | None = None,
        time_unit_s: float | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        base_h = self._apply_serial_stages(self.common_group_readout(state.h, goal, state.res_h))
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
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

        means, logvars, out_logits, log_durs = [], [], [], []
        for idx in range(len(self.world_in_h)):
            hidden = F.silu(
                self.world_in_h[idx](h_agg)
                + self.world_in_g[idx](goal)
                + self.world_in_a[idx](action)
                + self.world_in_dt[idx](dt_feat)
            )
            means.append(self.world_out_mean[idx](hidden))
            logvars.append(self.world_out_logvar[idx](hidden).clamp(-6.0, 4.0))
            meta = self.world_out_meta[idx](hidden)
            out_logits.append(meta[:2])
            log_durs.append(meta[2])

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
        state: V6SubjectState,
        *,
        goal: torch.Tensor,
        actions: list[torch.Tensor],
        dts: list[float],
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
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
    # Independent Expression Plane `D` & Exact Runtime/Stage-1 Alignment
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
        d = self.cfg.d_model
        nh = self.wb_n_heads
        hd = d // nh
        seq_items = history[-self.cfg.work_buffer_cap :] if history else [h_cur]
        L = len(seq_items)
        u_items = self._align_wb_u_history(u_history, L, device=h_cur.device, dtype=h_cur.dtype)
        u_cur_vec = u_cur if u_cur is not None else torch.zeros_like(h_cur)
        k_seq = scale_floor_norm_v6(torch.stack(seq_items, dim=0), d_ref=self.d_ref).unsqueeze(0)
        u_seq = scale_floor_norm_v6(torch.stack(u_items, dim=0), d_ref=self.d_ref).unsqueeze(0)
        q_item = scale_floor_norm_v6(h_cur, d_ref=self.d_ref).unsqueeze(0).unsqueeze(0)
        u_item = scale_floor_norm_v6(u_cur_vec, d_ref=self.d_ref).unsqueeze(0).unsqueeze(0)
        q_wb = (self.wb_q(q_item) + self.wb_u_q(u_item)).reshape(1, 1, nh, hd).transpose(1, 2)
        k_wb = (self.wb_k(k_seq) + self.wb_u_k(u_seq)).reshape(1, L, nh, hd).transpose(1, 2)
        v_wb = (self.wb_v(k_seq) + self.wb_u_v(u_seq)).reshape(1, L, nh, hd).transpose(1, 2)
        rel_idx = torch.arange(L - 1, -1, -1, device=q_wb.device, dtype=torch.long)
        rel_b = self.wb_rel_bias[:, rel_idx].to(dtype=q_wb.dtype).unsqueeze(0).unsqueeze(2)
        wb_ctx = (
            F.scaled_dot_product_attention(
                q_wb, k_wb, v_wb, attn_mask=rel_b, scale=1.0 / math.sqrt(self.wb_head_dim_ref)
            )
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
        d = self.cfg.d_model
        nh_e = self.expr_ctx_n_heads
        hd_e = d // nh_e
        h_items = h_history[-self.cfg.work_buffer_cap :] if h_history else [torch.zeros_like(dec_h)]
        L = len(h_items)
        u_items = self._align_wb_u_history(u_history, L, device=dec_h.device, dtype=dec_h.dtype)
        h_seq = scale_floor_norm_v6(torch.stack(h_items, dim=0), d_ref=self.d_ref).unsqueeze(0)
        u_seq = scale_floor_norm_v6(torch.stack(u_items, dim=0), d_ref=self.d_ref).unsqueeze(0)
        q_in = scale_floor_norm_v6(dec_h, d_ref=self.d_ref).unsqueeze(0).unsqueeze(0)
        q_ec = self.expr_ctx_q(q_in).reshape(1, 1, nh_e, hd_e).transpose(1, 2)
        k_ec = (
            (self.expr_ctx_k_h(h_seq) + self.expr_ctx_k_u(u_seq))
            .reshape(1, L, nh_e, hd_e)
            .transpose(1, 2)
        )
        v_ec = (
            (self.expr_ctx_v_h(h_seq) + self.expr_ctx_v_u(u_seq))
            .reshape(1, L, nh_e, hd_e)
            .transpose(1, 2)
        )
        rel_idx = torch.arange(L - 1, -1, -1, device=q_ec.device, dtype=torch.long)
        rel_b = self.expr_ctx_rel_bias[:, rel_idx].to(dtype=q_ec.dtype).unsqueeze(0).unsqueeze(2)
        ec_ctx = (
            F.scaled_dot_product_attention(
                q_ec, k_ec, v_ec, attn_mask=rel_b, scale=1.0 / math.sqrt(self.ec_head_dim_ref)
            )
            .transpose(1, 2)
            .reshape(d)
        )
        return cast(torch.Tensor, self.expr_ctx_out(ec_ctx))

    def decode_next_byte_logits(
        self,
        state: V6SubjectState,
        prev_byte_id: int,
        goal: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
    ) -> tuple[torch.Tensor, V6ExpressionState]:
        base_h = self._apply_serial_stages(self.common_group_readout(state.h, goal, state.res_h))
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
        )
        if state.obj_slots is not None:
            h_agg = h_agg + self.read_object_relations(state.obj_slots, goal)
        h_agg = h_agg + self.mem_readout_proj(
            self.read_evidence(state, goal, allowed_scopes=allowed_scopes)
        )
        w_agg = self.work_readout_proj(self.common_group_readout(state.w_work, goal))
        b_emb = self.expr_byte_emb(
            torch.tensor(int(prev_byte_id), device=h_agg.device, dtype=torch.long)
        )
        gru_in = b_emb + h_agg + w_agg + goal
        next_dec_h = torch._VF.gru_cell(
            gru_in.unsqueeze(0),
            state.expr_state.dec_h.unsqueeze(0),
            self.expr_w_ih,
            self.expr_w_hh,
            self.expr_b_ih,
            self.expr_b_hh,
        ).squeeze(0)
        dec_out = next_dec_h + self._compute_expr_ctx_single(
            next_dec_h, state.event_h_history, state.event_u_history
        )
        dec_out = self._apply_expr_layers(dec_out)
        logits = self.expr_lm_head(dec_out)
        next_expr = V6ExpressionState(
            dec_h=next_dec_h,
            emitted_bytes=[*state.expr_state.emitted_bytes, int(prev_byte_id)],
            active=True,
        )
        return logits, next_expr

    # =========================================================================
    # Vectorized Stage-1 Forward (CUDA-Graph safe, supports unequal u_g & rec_rank)
    # =========================================================================
    def _forward_stage1_impl(
        self,
        byte_ids: torch.Tensor,
        *,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        if byte_ids.ndim != 2:
            raise ValueError(f"Expected 2D byte_ids (B, T), got {tuple(byte_ids.shape)}")
        bsz, seq_len = byte_ids.shape
        dev, dt = byte_ids.device, self.lambdas.dtype
        c = self.cfg
        p_sz = c.patch_size

        # 1. Shared causal UTF-8 patch encoder
        u_patches = self.text_organ.encode_patches(byte_ids, patch_size=p_sz)  # (B, N_p, d)
        n_patches = int(u_patches.shape[1])

        # 2. Vectorized EventJump across all G groups
        d = c.d_model
        G = len(self.groups)
        attn_scale = 1.0 / math.sqrt(self.d_ref)
        grps = [cast(V6EventGroup, g) for g in self.groups]
        u_max = max(g.u_g for g in grps)
        r_max = max(g.rec_rank for g in grps)
        same_u = all(g.u_g == u_max for g in grps)
        same_r = all(g.rec_rank == r_max for g in grps)

        if goal_vec is not None:
            g_seq = (
                goal_vec.unsqueeze(1).expand(bsz, n_patches, d) if goal_vec.ndim == 2 else goal_vec
            ).to(device=dev, dtype=dt)
        else:
            g_seq = torch.zeros(bsz, n_patches, d, device=dev, dtype=dt)

        def _pad_rows(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[0])
            return F.pad(t, (0, 0, 0, pad)) if pad > 0 else t

        def _pad_cols(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[1])
            return F.pad(t, (0, pad)) if pad > 0 else t

        def _pad_2d(t: torch.Tensor, target_r: int, target_c: int) -> torch.Tensor:
            pr = target_r - int(t.shape[0])
            pc = target_c - int(t.shape[1])
            return F.pad(t, (0, pc, 0, pr)) if (pr > 0 or pc > 0) else t

        def _pad_1d(t: torch.Tensor, target: int) -> torch.Tensor:
            pad = target - int(t.shape[0])
            return F.pad(t, (0, pad)) if pad > 0 else t

        def _expand_batch(t: torch.Tensor) -> torch.Tensor:
            t_dev = t.to(device=dev, dtype=dt)
            return t_dev.unsqueeze(0).expand(bsz, -1) if t_dev.ndim == 1 else t_dev

        K_w = torch.stack([g.k_proj.weight for g in grps], dim=0)
        V_w = torch.stack([g.v_proj.weight for g in grps], dim=0)
        Qh_w = torch.stack([g.q_proj_h.weight for g in grps], dim=0)
        Qu_w = torch.stack([g.q_proj_u.weight for g in grps], dim=0)
        Qg_w = torch.stack([g.q_proj_goal.weight for g in grps], dim=0)

        Ph_w = torch.stack([g.port_h.weight for g in grps], dim=0)
        Pu_w = torch.stack([g.port_u.weight for g in grps], dim=0)
        Pm_w = torch.stack([g.port_m.weight for g in grps], dim=0)

        L_w = torch.stack([g.L_proj.weight for g in grps], dim=0)
        L_b_s = torch.stack([g.L_proj.bias for g in grps], dim=0)
        W_w = torch.stack([g.W_proj.weight for g in grps], dim=0)
        W_b_s = torch.stack([g.W_proj.bias for g in grps], dim=0)

        if same_u:
            R_w = torch.stack([g.R for g in grps], dim=0)
            C_w = torch.stack([g.C_proj for g in grps], dim=0)
            c_bias_s = torch.stack([g.c_bias for g in grps], dim=0)
            P_s = torch.stack([g.P for g in grps], dim=0)
            b_s = 2.0 * torch.sigmoid(torch.stack([g.b_raw for g in grps], dim=0))
            eta_s = torch.sigmoid(torch.stack([g.eta_raw for g in grps], dim=0))
            u_mask: torch.Tensor | None = None
        else:
            R_w = torch.stack([_pad_rows(g.R, u_max) for g in grps], dim=0)
            C_w = torch.stack([_pad_rows(g.C_proj, u_max) for g in grps], dim=0)
            c_bias_s = torch.stack([_pad_1d(g.c_bias, u_max) for g in grps], dim=0)
            P_s = torch.stack([_pad_cols(g.P, u_max) for g in grps], dim=0)
            b_s = 2.0 * torch.sigmoid(torch.stack([_pad_1d(g.b_raw, u_max) for g in grps], dim=0))
            eta_s = torch.sigmoid(torch.stack([_pad_1d(g.eta_raw, u_max) for g in grps], dim=0))
            mask_rows = []
            for g in grps:
                row = torch.zeros(u_max, device=dev, dtype=dt)
                row[: g.u_g] = 1.0
                mask_rows.append(row)
            u_mask = torch.stack(mask_rows, dim=0).unsqueeze(0)

        if same_u and same_r:
            W_out_s = torch.stack([g.W_out for g in grps], dim=0)
            W_in_s = torch.stack([g.W_in for g in grps], dim=0)
        else:
            W_out_s = torch.stack([_pad_2d(g.W_out, r_max, u_max) for g in grps], dim=0)
            W_in_s = torch.stack([_pad_2d(g.W_in, u_max, r_max) for g in grps], dim=0)

        H = (
            torch.stack([_expand_batch(t) for t in init_h], dim=1)
            if init_h is not None
            else torch.zeros(bsz, G, d, device=dev, dtype=dt)
        )
        Z = (
            torch.stack([_pad_cols(_expand_batch(t), u_max) for t in init_z], dim=1)
            if init_z is not None
            else torch.zeros(bsz, G, u_max, device=dev, dtype=dt)
        )
        A = (
            torch.stack([_pad_cols(_expand_batch(t), u_max) for t in init_a], dim=1)
            if init_a is not None
            else torch.zeros(bsz, G, u_max, device=dev, dtype=dt)
        )

        has_res = len(self.residual_groups) > 0
        res_states = (
            [torch.zeros(bsz, d, device=dev, dtype=dt) for _ in self.residual_groups]
            if has_res
            else []
        )
        res_seq_steps: list[torch.Tensor] = []

        # Hoist static projections outside patch recurrence loop
        KVQ_w = torch.cat([K_w, V_w, Qh_w], dim=1)  # (G, 3*d, d)
        q_static = torch.einsum("bpd,gkd->bpgk", u_patches, Qu_w)
        if goal_vec is not None:
            q_static = q_static + torch.einsum("bpd,gkd->bpgk", g_seq, Qg_w)

        x_static = torch.einsum("bpd,gkd->bpgk", u_patches, Pu_w)
        if goal_vec is not None:
            x_static = x_static + torch.einsum(
                "bpd,gkd->bpgk", g_seq, torch.stack([g.port_goal.weight for g in grps], dim=0)
            )
        if aux_inputs:
            port_map = {
                "r_e": "port_re",
                "action": "port_action",
                "time": "port_time",
                "source": "port_source",
                "drives": "port_drives",
            }
            for aux_k, attr_name in port_map.items():
                if aux_k in aux_inputs:
                    val_t = aux_inputs[aux_k].to(device=dev, dtype=dt)
                    if val_t.ndim == 2:
                        val_t = val_t.unsqueeze(1).expand(bsz, n_patches, -1)
                    pw = torch.stack([getattr(g, attr_name).weight for g in grps], dim=0)
                    x_static = x_static + torch.einsum("bpx,gkx->bpgk", val_t, pw)

        b_s_u = b_s.unsqueeze(0)
        eta_s_u = eta_s.unsqueeze(0)
        one_minus_eta_u = (1.0 - eta_s).unsqueeze(0)
        c_bias_u = c_bias_s.unsqueeze(0)
        L_b_u = L_b_s.unsqueeze(0)
        W_b_u = W_b_s.unsqueeze(0)

        H_steps: list[torch.Tensor] = []
        for p_idx in range(n_patches):
            res_delta: torch.Tensor | None = None
            res_sum = torch.zeros(bsz, d, device=dev, dtype=dt) if has_res else None
            if has_res:
                u_raw_p = u_patches[:, p_idx, :]
                res_d = torch.zeros(bsz, d, device=dev, dtype=dt)
                for r_idx, rg_mod in enumerate(self.residual_groups):
                    rg = cast(V6AdditiveResidualGroup, rg_mod)
                    nxt_rh, d_rh = rg.step(res_states[r_idx], u_raw_p, dt=0.0)
                    res_states[r_idx] = nxt_rh
                    assert res_sum is not None
                    res_sum = res_sum + nxt_rh
                    res_d = res_d + d_rh
                res_delta = res_d
                assert res_sum is not None
                res_seq_steps.append(res_sum)

            H_n = scale_floor_norm_v6(H, d_ref=self.d_ref)  # (B, G, d)
            kvq = torch.einsum("bgd,gkd->bgk", H_n, KVQ_w)
            K_st, V_st, q_h = kvq.chunk(3, dim=-1)
            q_all = q_h + q_static[:, p_idx]
            scores = torch.einsum("bjd,bgd->bgj", K_st, q_all) * attn_scale
            attn = F.softmax(scores, dim=-1)
            m_all = torch.einsum("bgj,bjd->bgd", attn, V_st)

            x_bus = (
                torch.einsum("bgd,gkd->bgk", H_n, Ph_w)
                + torch.einsum("bgd,gkd->bgk", m_all, Pm_w)
                + x_static[:, p_idx]
            )
            r_proj = torch.einsum("bgd,gud->bgu", x_bus, R_w)
            c_proj = torch.einsum("bgd,gud->bgu", x_bus, C_w)
            l_proj = torch.einsum("bgd,gkd->bgk", x_bus, L_w)
            w_proj = torch.einsum("bgd,gkd->bgk", x_bus, W_w)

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

        # 3. Common group readout + serial event stages + causal working-buffer attention
        H_all = torch.stack(H_steps, dim=1)  # (B, N_p, G, d)
        r_q = self.readout_q_h(H_all)
        if goal_vec is not None:
            r_q = r_q + self.readout_q_g(g_seq).unsqueeze(2)
        r_scores_all = self.readout_v(torch.tanh(r_q)).squeeze(-1)
        r_weights_all = F.softmax(r_scores_all, dim=2).unsqueeze(-1)
        h_seq = (r_weights_all * H_all).sum(dim=2)
        if has_res:
            res_seq = torch.stack(res_seq_steps, dim=1)
            h_seq = h_seq + self.readout_res(res_seq)
        h_seq = self._apply_serial_stages(h_seq)

        h_shifted = torch.cat(
            [torch.zeros(bsz, 1, d, device=dev, dtype=dt), h_seq[:, :-1, :]], dim=1
        )
        u_shifted = torch.cat(
            [torch.zeros(bsz, 1, d, device=dev, dtype=dt), u_patches[:, :-1, :]], dim=1
        )
        nh = self.wb_n_heads
        hd = d // nh
        h_wb_in = scale_floor_norm_v6(h_shifted, d_ref=self.d_ref)
        u_wb_in = scale_floor_norm_v6(u_shifted, d_ref=self.d_ref)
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
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        wb_mask = (diff >= 0) & (diff < c.work_buffer_cap)
        diff_clamped = diff.clamp(min=0, max=c.work_buffer_cap - 1)
        wb_neg_inf = torch.finfo(q_wb.dtype).min
        wb_attn_bias = torch.where(
            wb_mask.unsqueeze(0),
            self.wb_rel_bias[:, diff_clamped].to(dtype=q_wb.dtype),
            torch.full((), wb_neg_inf, device=dev, dtype=q_wb.dtype),
        ).unsqueeze(0)
        wb_ctx = (
            F.scaled_dot_product_attention(
                q_wb,
                k_wb,
                v_wb,
                attn_mask=wb_attn_bias,
                scale=1.0 / math.sqrt(self.wb_head_dim_ref),
            )
            .transpose(1, 2)
            .reshape(bsz, n_patches, d)
        )
        h_enriched = h_shifted + self.wb_out(wb_ctx)
        h_per_byte = h_enriched.repeat_interleave(p_sz, dim=1)[:, :seq_len, :]

        # 4. Additive expression GRU + per-byte cross-readout + serial expr_layers
        b_embs = self.expr_byte_emb(byte_ids)
        gru_in = b_embs + h_per_byte
        if goal_vec is not None:
            gru_in = gru_in + g_seq.repeat_interleave(p_sz, dim=1)[:, :seq_len, :]
        h0 = torch.zeros(1, bsz, d, device=dev, dtype=dt)
        dec_seq, _ = torch._VF.gru(
            gru_in,
            h0,
            (self.expr_w_ih, self.expr_w_hh, self.expr_b_ih, self.expr_b_hh),
            True,
            1,
            0.0,
            self.training,
            False,
            True,
        )
        nh_e = self.expr_ctx_n_heads
        hd_e = d // nh_e
        q_ec = (
            self.expr_ctx_q(scale_floor_norm_v6(dec_seq, d_ref=self.d_ref))
            .reshape(bsz, seq_len, nh_e, hd_e)
            .transpose(1, 2)
        )
        k_ec = (
            (self.expr_ctx_k_h(h_wb_in) + self.expr_ctx_k_u(u_wb_in))
            .reshape(bsz, n_patches, nh_e, hd_e)
            .transpose(1, 2)
        )
        v_ec = (
            (self.expr_ctx_v_h(h_wb_in) + self.expr_ctx_v_u(u_wb_in))
            .reshape(bsz, n_patches, nh_e, hd_e)
            .transpose(1, 2)
        )
        patch_of_byte = torch.arange(seq_len, device=dev) // p_sz
        ec_diff = patch_of_byte.unsqueeze(1) - idx.unsqueeze(0)
        ec_mask = (ec_diff >= 0) & (ec_diff < c.work_buffer_cap)
        ec_diff_clamped = ec_diff.clamp(min=0, max=c.work_buffer_cap - 1)
        ec_neg_inf = torch.finfo(q_ec.dtype).min
        ec_attn_bias = torch.where(
            ec_mask.unsqueeze(0),
            self.expr_ctx_rel_bias[:, ec_diff_clamped].to(dtype=q_ec.dtype),
            torch.full((), ec_neg_inf, device=dev, dtype=q_ec.dtype),
        ).unsqueeze(0)
        ec_ctx = (
            F.scaled_dot_product_attention(
                q_ec,
                k_ec,
                v_ec,
                attn_mask=ec_attn_bias,
                scale=1.0 / math.sqrt(self.ec_head_dim_ref),
            )
            .transpose(1, 2)
            .reshape(bsz, seq_len, d)
        )
        dec_out = self._apply_expr_layers(dec_seq + self.expr_ctx_out(ec_ctx))
        final_h = [H[:, gi, :] for gi in range(G)]
        final_z = [Z[:, gi, : grps[gi].u_g] for gi in range(G)]
        final_a = [A[:, gi, : grps[gi].u_g] for gi in range(G)]
        return cast(torch.Tensor, self.expr_lm_head(dec_out)), (final_h, final_z, final_a)

    def forward_stage1_byte_lm(
        self,
        byte_ids: torch.Tensor,
        *,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits, _ = self._forward_stage1_impl(byte_ids, aux_inputs=aux_inputs, goal_vec=goal_vec)
        return logits

    def forward_stage1_with_state(
        self,
        byte_ids: torch.Tensor,
        *,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        return self._forward_stage1_impl(
            byte_ids,
            init_h=init_h,
            init_z=init_z,
            init_a=init_a,
            aux_inputs=aux_inputs,
            goal_vec=goal_vec,
        )

    def forward_cross_event_window(
        self,
        events: list[dict[str, Any]],
        *,
        state: V6SubjectState | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, Any]:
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
                    * torch.exp(-F.softplus(cast(V6AdditiveResidualGroup, rg).decay_rate) * delta_t)
                    for r_idx, rg in enumerate(self.residual_groups)
                    if r_idx < len(cur.res_h)
                ]
                n_heads = len(self.K_heads)
                flow_decay = [math.exp(-self.deltas[j] * delta_t) for j in range(n_heads)]
                cur = V6SubjectState(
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
                cur.A, cur.B = next_A, next_B
                cur.A_by_scope, cur.B_by_scope = next_A_sc, next_B_sc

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
                    logits, expr_st = self.decode_next_byte_logits(
                        cur, b_seq[t_idx], goal, allowed_scopes=allowed_scopes
                    )
                    cur.expr_state = expr_st
                    tgt = torch.tensor(b_seq[t_idx + 1], device=dev, dtype=torch.long)
                    lang_losses.append(F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0)))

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
        return {
            "loss": l_world + l_lang + l_mem,
            "l_world": l_world,
            "l_lang": l_lang,
            "l_mem": l_mem,
            "final_state": cur,
        }

    # =========================================================================
    # Five-Axis Neutral Growth, Equal-Standing Pruning & State Alignment
    # =========================================================================
    @torch.no_grad()
    def grow_units_neutral_(
        self,
        group_idx: int,
        k_new: int,
        *,
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        grp = cast(V6EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        tag = f"g{group_idx}_b{len(self.growth_lineage)}"
        new_ids = grp.grow_units_neutral_(
            k_new, birth_tag=tag, seed=seed, credit_directions=credit_directions
        )
        ev = {
            "op": "grow_units_neutral",
            "group_idx": int(group_idx),
            "k_new": int(k_new),
            "new_unit_ids": new_ids,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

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
        grp = cast(V6EventGroup, self.groups[group_idx])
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
        elif prune_k > 0:
            selected = [int(i) for i in order[: min(int(prune_k), max_removable)]]
        res = grp.retire_and_compact_units_(selected, min_units=min_units)
        ev = {
            "op": "prune_units_equal_standing",
            "group_idx": int(group_idx),
            "removed_unit_ids": list(res["removed"]),
            "keep_indices": list(res["keep_indices"]),
            "before_u_g": before_u,
            "after_u_g": grp.u_g,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        if res["removed"]:
            self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_rec_rank_neutral_(
        self,
        group_idx: int,
        k_rank: int,
        *,
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        grp = cast(V6EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        before_r = grp.rec_rank
        tag = f"g{group_idx}_rk{len(self.growth_lineage)}"
        new_ids = grp.grow_rec_rank_neutral_(
            k_rank, birth_tag=tag, seed=seed, credit_directions=credit_directions
        )
        ev = {
            "op": "grow_rec_rank_neutral",
            "group_idx": int(group_idx),
            "k_rank": int(k_rank),
            "before_rec_rank": before_r,
            "after_rec_rank": grp.rec_rank,
            "new_rank_ids": new_ids,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_rec_rank_equal_standing_(
        self,
        group_idx: int,
        rank_scores: torch.Tensor,
        *,
        prune_k: int = 0,
        threshold: float | None = None,
        min_rank: int = 8,
    ) -> dict[str, Any]:
        grp = cast(V6EventGroup, self.groups[group_idx])
        before_params = self.count_parameters()
        before_r = grp.rec_rank
        scores = rank_scores.detach().reshape(-1)
        if scores.shape[0] != before_r:
            raise ValueError(f"Expected {before_r} rank_scores, got {scores.shape[0]}")
        max_removable = max(0, before_r - max(1, min_rank))
        if max_removable == 0:
            return {
                "op": "prune_rec_rank_equal_standing",
                "group_idx": int(group_idx),
                "removed_rank_ids": [],
                "keep_indices": list(range(before_r)),
                "before_params": before_params,
                "after_params": before_params,
            }
        order = torch.argsort(scores, dim=0, descending=False).tolist()
        selected: list[int] = []
        if threshold is not None:
            for idx in order:
                if float(scores[idx].item()) < float(threshold) and len(selected) < max_removable:
                    selected.append(int(idx))
        elif prune_k > 0:
            selected = [int(i) for i in order[: min(int(prune_k), max_removable)]]
        res = grp.retire_and_compact_ranks_(selected, min_rank=min_rank)
        ev = {
            "op": "prune_rec_rank_equal_standing",
            "group_idx": int(group_idx),
            "removed_rank_ids": list(res["removed"]),
            "keep_indices": list(res["keep_indices"]),
            "before_rec_rank": before_r,
            "after_rec_rank": grp.rec_rank,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        if res["removed"]:
            self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_bus_dim_neutral_(self, k_dim: int, *, seed: int = 41) -> dict[str, Any]:
        """Expand global bus dimension `d_model -> d_model + k_dim` with exact zero perturbation."""
        k_dim = int(k_dim)
        if k_dim <= 0:
            return {
                "op": "grow_bus_dim_neutral",
                "k_dim": 0,
                "before_d": self.cfg.d_model,
                "after_d": self.cfg.d_model,
            }
        req_align = math.lcm(self.wb_n_heads, self.expr_ctx_n_heads)
        if k_dim % req_align != 0:
            raise ValueError(
                f"k_dim={k_dim} must be divisible by lcm(wb_n_heads, expr_ctx_n_heads)={req_align}"
            )
        dev, dt = self.device, self.lambdas.dtype
        gen = torch.Generator(device=dev).manual_seed(seed)
        before_params = self.count_parameters()
        d_old = self.cfg.d_model
        d_new = d_old + k_dim

        self.text_organ.expand_bus_(k_dim)
        for gm in self.groups:
            cast(V6EventGroup, gm).expand_bus_(k_dim, gen=gen)
        for rgm in self.residual_groups:
            cast(V6AdditiveResidualGroup, rgm).expand_bus_(k_dim, gen=gen)
        for sbm in self.serial_stages:
            cast(V6SerialResidualBlock, sbm).expand_bus_(k_dim, gen=gen)
        for ebm in self.expr_layers:
            cast(V6SerialResidualBlock, ebm).expand_bus_(k_dim, gen=gen)

        # Common readout (additive)
        self.readout_q_h = _expand_linear_square(self.readout_q_h, k_dim, ur_std=0.02, gen=gen)
        self.readout_q_g = _expand_linear_square(self.readout_q_g, k_dim, ur_std=0.02, gen=gen)
        self.readout_v = _expand_linear_in(self.readout_v, k_dim, init_std=0.0, gen=gen)
        self.readout_res = _expand_linear_square(self.readout_res, k_dim, ur_std=0.02, gen=gen)

        # Working-buffer attention (head-wise output for Q/K/V, head-wise input for wb_out)
        for attr in ("wb_q", "wb_k", "wb_v", "wb_u_q", "wb_u_k", "wb_u_v"):
            setattr(
                self,
                attr,
                _expand_mha_proj_qkv(
                    getattr(self, attr), self.wb_n_heads, k_dim, ur_std=0.02, gen=gen
                ),
            )
        self.wb_out = _expand_mha_proj_out(
            self.wb_out, self.wb_n_heads, k_dim, ur_std=0.02, gen=gen
        )

        # Object binder
        new_slots = torch.zeros(self.n_obj_slots, d_new, device=dev, dtype=dt)
        new_slots[:, :d_old].copy_(self.obj_slot_init.detach())
        self.obj_slot_init = nn.Parameter(new_slots)
        self.obj_q = _expand_linear_square(self.obj_q, k_dim, ur_std=0.02, gen=gen)
        self.obj_k = _expand_linear_square(self.obj_k, k_dim, ur_std=0.02, gen=gen)
        self.obj_v = _expand_linear_square(self.obj_v, k_dim, ur_std=0.02, gen=gen)
        self.obj_w_ih, self.obj_w_hh, self.obj_b_ih, self.obj_b_hh = _expand_gru_gate_weights(
            self.obj_w_ih,
            self.obj_w_hh,
            self.obj_b_ih,
            self.obj_b_hh,
            d_old,
            k_dim,
            ur_std=0.02,
            gen=gen,
        )
        self.obj_rel_q = _expand_linear_square(self.obj_rel_q, k_dim, ur_std=0.02, gen=gen)
        self.obj_rel_out = _expand_linear_square(self.obj_rel_out, k_dim, ur_std=0.02, gen=gen)

        # Evidence memory
        self.phi_enc = _expand_linear_square(self.phi_enc, k_dim, ur_std=0.02, gen=gen)
        for j in range(len(self.K_heads)):
            self.K_heads[j] = _expand_linear_in(
                cast(nn.Linear, self.K_heads[j]), k_dim, init_std=0.02, gen=gen
            )
            self.V_heads[j] = _expand_linear_in(
                cast(nn.Linear, self.V_heads[j]), k_dim, init_std=0.02, gen=gen
            )
            self.Q_heads[j] = _expand_linear_in(
                cast(nn.Linear, self.Q_heads[j]), k_dim, init_std=0.02, gen=gen
            )
            self.write_heads[j] = _expand_linear_in(
                cast(nn.Linear, self.write_heads[j]), k_dim, init_std=0.02, gen=gen
            )
        self.r_e_out = _expand_linear_out(self.r_e_out, k_dim)
        self.mem_readout_proj = _expand_linear_square(
            self.mem_readout_proj, k_dim, ur_std=0.02, gen=gen
        )
        self.work_readout_proj = _expand_linear_square(
            self.work_readout_proj, k_dim, ur_std=0.02, gen=gen
        )

        # Option policy
        self.opt_enc_h = _expand_linear_square(self.opt_enc_h, k_dim, ur_std=0.02, gen=gen)
        self.opt_enc_w = _expand_linear_square(self.opt_enc_w, k_dim, ur_std=0.02, gen=gen)
        self.opt_enc_drv = _expand_linear_out(self.opt_enc_drv, k_dim)
        self.opt_enc_scl = _expand_linear_out(self.opt_enc_scl, k_dim)
        new_emb = nn.Embedding(self.cfg.n_options, d_new, dtype=dt).to(dev)
        new_emb.weight.zero_()
        new_emb.weight[:, :d_old].copy_(self.opt_emb.weight.detach())
        self.opt_emb = new_emb
        self.opt_P = _expand_linear_square(self.opt_P, k_dim, ur_std=0.02, gen=gen)
        self.opt_head_s = _expand_linear_square(self.opt_head_s, k_dim, ur_std=0.02, gen=gen)
        self.opt_head_e = _expand_linear_square(self.opt_head_e, k_dim, ur_std=0.02, gen=gen)
        self.opt_head_ep = _expand_linear_square(self.opt_head_ep, k_dim, ur_std=0.02, gen=gen)
        self.opt_head_meta = _expand_linear_out(self.opt_head_meta, k_dim)
        self.opt_head_out = _expand_linear_in(self.opt_head_out, k_dim, init_std=0.02, gen=gen)
        self.value_head = _expand_linear_in(self.value_head, k_dim, init_std=0.02, gen=gen)
        self.term_head_s = _expand_linear_square(self.term_head_s, k_dim, ur_std=0.02, gen=gen)
        self.term_head_e = _expand_linear_square(self.term_head_e, k_dim, ur_std=0.02, gen=gen)
        self.term_head_out = _expand_linear_in(self.term_head_out, k_dim, init_std=0.02, gen=gen)
        self.arg_disc_s = _expand_linear_square(self.arg_disc_s, k_dim, ur_std=0.02, gen=gen)
        self.arg_disc_e = _expand_linear_square(self.arg_disc_e, k_dim, ur_std=0.02, gen=gen)
        self.arg_disc_out = _expand_linear_in(self.arg_disc_out, k_dim, init_std=0.02, gen=gen)
        self.arg_cont_s = _expand_linear_square(self.arg_cont_s, k_dim, ur_std=0.02, gen=gen)
        self.arg_cont_e = _expand_linear_square(self.arg_cont_e, k_dim, ur_std=0.02, gen=gen)
        self.arg_cont_out = _expand_linear_in(self.arg_cont_out, k_dim, init_std=0.02, gen=gen)

        # World predictor heads
        for j in range(len(self.world_in_h)):
            self.world_in_h[j] = _expand_linear_square(
                cast(nn.Linear, self.world_in_h[j]), k_dim, ur_std=0.02, gen=gen
            )
            self.world_in_g[j] = _expand_linear_square(
                cast(nn.Linear, self.world_in_g[j]), k_dim, ur_std=0.02, gen=gen
            )
            self.world_in_a[j] = _expand_linear_square(
                cast(nn.Linear, self.world_in_a[j]), k_dim, ur_std=0.02, gen=gen
            )
            self.world_in_dt[j] = _expand_linear_out(cast(nn.Linear, self.world_in_dt[j]), k_dim)
            self.world_out_mean[j] = _expand_linear_square(
                cast(nn.Linear, self.world_out_mean[j]), k_dim, ur_std=0.02, gen=gen
            )
            self.world_out_logvar[j] = _expand_linear_square(
                cast(nn.Linear, self.world_out_logvar[j]), k_dim, ur_std=0.02, gen=gen
            )
            self.world_out_meta[j] = _expand_linear_in(
                cast(nn.Linear, self.world_out_meta[j]), k_dim, init_std=0.02, gen=gen
            )

        # Expression plane `D`
        new_b_emb = nn.Embedding(self.cfg.vocab_size, d_new, dtype=dt).to(dev)
        new_b_emb.weight.zero_()
        new_b_emb.weight[:, :d_old].copy_(self.expr_byte_emb.weight.detach())
        self.expr_byte_emb = new_b_emb
        self.expr_w_ih, self.expr_w_hh, self.expr_b_ih, self.expr_b_hh = _expand_gru_gate_weights(
            self.expr_w_ih,
            self.expr_w_hh,
            self.expr_b_ih,
            self.expr_b_hh,
            d_old,
            k_dim,
            ur_std=0.02,
            gen=gen,
        )
        for attr in ("expr_ctx_q", "expr_ctx_k_h", "expr_ctx_k_u", "expr_ctx_v_h", "expr_ctx_v_u"):
            setattr(
                self,
                attr,
                _expand_mha_proj_qkv(
                    getattr(self, attr), self.expr_ctx_n_heads, k_dim, ur_std=0.02, gen=gen
                ),
            )
        self.expr_ctx_out = _expand_mha_proj_out(
            self.expr_ctx_out, self.expr_ctx_n_heads, k_dim, ur_std=0.02, gen=gen
        )
        # Non-zero small init on new LM head input cols breaks Step-1 gradient symmetry
        self.expr_lm_head = _expand_linear_in(self.expr_lm_head, k_dim, init_std=0.02, gen=gen)

        cfg_d = self.cfg.to_dict()
        cfg_d["d_model"] = d_new
        cfg_d["d_ref"] = self.d_ref
        self.cfg = V6GraphConfig.from_dict(cfg_d)
        self._last_enc_digest = self.encoder_param_digest()

        ev = {
            "op": "grow_bus_dim_neutral",
            "k_dim": k_dim,
            "before_d": d_old,
            "after_d": d_new,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_serial_stage_neutral_(
        self, *, hidden_mult: float | None = None, seed: int = 41
    ) -> dict[str, Any]:
        del seed
        before_params = self.count_parameters()
        mult = float(self.cfg.serial_hidden_mult if hidden_mult is None else hidden_mult)
        h_dim = max(self.cfg.d_model, int(round(self.cfg.d_model * mult)))
        blk = V6SerialResidualBlock(
            self.cfg.d_model, h_dim, d_ref=self.d_ref, neutral=True, dtype=self.lambdas.dtype
        ).to(self.device)
        self.serial_stages.append(blk)
        cfg_d = self.cfg.to_dict()
        cfg_d["n_serial_stages"] = len(self.serial_stages)
        self.cfg = V6GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_serial_stage_neutral",
            "n_serial_stages": len(self.serial_stages),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_expr_layer_neutral_(
        self, *, hidden_mult: float | None = None, seed: int = 41
    ) -> dict[str, Any]:
        del seed
        before_params = self.count_parameters()
        mult = float(self.cfg.serial_hidden_mult if hidden_mult is None else hidden_mult)
        h_dim = max(self.cfg.d_model, int(round(self.cfg.d_model * mult)))
        blk = V6SerialResidualBlock(
            self.cfg.d_model, h_dim, d_ref=self.d_ref, neutral=True, dtype=self.lambdas.dtype
        ).to(self.device)
        self.expr_layers.append(blk)
        cfg_d = self.cfg.to_dict()
        cfg_d["n_expr_layers"] = len(self.expr_layers)
        self.cfg = V6GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_expr_layer_neutral",
            "n_expr_layers": len(self.expr_layers),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_residual_group_neutral_(self, tau_init: float = 32.0) -> dict[str, Any]:
        before_params = self.count_parameters()
        rg = V6AdditiveResidualGroup(
            self.cfg.d_model, tau_init=tau_init, d_ref=self.d_ref, dtype=self.lambdas.dtype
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

    @torch.no_grad()
    def grow_evidence_head_neutral_(self, *, delta_init: float = 0.0) -> dict[str, Any]:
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
        cfg_d = self.cfg.to_dict()
        cfg_d["n_evidence_heads"] = len(self.K_heads)
        cfg_d["deltas"] = list(self.deltas)
        self.cfg = V6GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_evidence_head_neutral",
            "n_evidence_heads": len(self.K_heads),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def expand_window_neutral_(
        self, add_patches: int, *, bias_init: float = -20.0
    ) -> dict[str, Any]:
        """Expand sliding working-buffer horizon (`work_buffer_cap`) with masked new positions."""
        add_patches = int(add_patches)
        if add_patches <= 0:
            return {
                "op": "expand_window_neutral",
                "add_patches": 0,
                "work_buffer_cap": self.cfg.work_buffer_cap,
            }
        dev, dt = self.device, self.lambdas.dtype
        before_params = self.count_parameters()
        old_cap = self.cfg.work_buffer_cap
        new_cap = old_cap + add_patches

        wb_b = torch.full((self.wb_n_heads, new_cap), float(bias_init), device=dev, dtype=dt)
        wb_b[:, :old_cap].copy_(self.wb_rel_bias.detach())
        self.wb_rel_bias = nn.Parameter(wb_b)

        ec_b = torch.full((self.expr_ctx_n_heads, new_cap), float(bias_init), device=dev, dtype=dt)
        ec_b[:, :old_cap].copy_(self.expr_ctx_rel_bias.detach())
        self.expr_ctx_rel_bias = nn.Parameter(ec_b)

        cfg_d = self.cfg.to_dict()
        cfg_d["work_buffer_cap"] = new_cap
        self.cfg = V6GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "expand_window_neutral",
            "add_patches": add_patches,
            "before_cap": old_cap,
            "work_buffer_cap": new_cap,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    # State alignment helpers after structural changes
    @torch.no_grad()
    def align_state_after_unit_growth(
        self, state: V6SubjectState, group_idx: int, k_new: int
    ) -> V6SubjectState:
        nxt = state.clone_detached()
        dt = nxt.z[group_idx].dtype
        dev = nxt.z[group_idx].device
        grp = cast(V6EventGroup, self.groups[group_idx])
        if k_new > 0:
            z_pad = torch.zeros(k_new, device=dev, dtype=dt)
            nxt.z[group_idx] = torch.cat([nxt.z[group_idx], z_pad], dim=0)
            nxt.a[group_idx] = torch.cat([nxt.a[group_idx], z_pad.clone()], dim=0)
            nxt.mu_z[group_idx] = torch.cat([nxt.mu_z[group_idx], z_pad.clone()], dim=0)
        _, rz, ra = grp.rates()
        nxt.gamma_z[group_idx] = rz.detach().clone()
        nxt.gamma_a[group_idx] = ra.detach().clone()
        return nxt

    @torch.no_grad()
    def align_state_after_unit_pruning(
        self, state: V6SubjectState, group_idx: int, keep_indices: Sequence[int]
    ) -> V6SubjectState:
        nxt = state.clone_detached()
        keep_t = torch.tensor(list(keep_indices), device=nxt.z[group_idx].device, dtype=torch.long)
        nxt.z[group_idx] = nxt.z[group_idx].index_select(0, keep_t).clone()
        nxt.a[group_idx] = nxt.a[group_idx].index_select(0, keep_t).clone()
        nxt.mu_z[group_idx] = nxt.mu_z[group_idx].index_select(0, keep_t).clone()
        nxt.gamma_z[group_idx] = nxt.gamma_z[group_idx].index_select(0, keep_t).clone()
        nxt.gamma_a[group_idx] = nxt.gamma_a[group_idx].index_select(0, keep_t).clone()
        return nxt

    @torch.no_grad()
    def align_state_after_bus_growth(self, state: V6SubjectState, k_dim: int) -> V6SubjectState:
        nxt = state.clone_detached()
        if k_dim <= 0:
            return nxt
        dev, dt = self.device, self.lambdas.dtype
        pad = torch.zeros(k_dim, device=dev, dtype=dt)
        for i in range(len(nxt.h)):
            nxt.h[i] = torch.cat([nxt.h[i], pad], dim=0)
            nxt.mu_h[i] = torch.cat([nxt.mu_h[i], pad], dim=0)
            nxt.w_work[i] = torch.cat([nxt.w_work[i], pad], dim=0)
            gh, _, _ = cast(V6EventGroup, self.groups[i]).rates()
            nxt.gamma_h[i] = gh.detach().clone()
        nxt.res_h = [torch.cat([rh, pad], dim=0) for rh in nxt.res_h]
        if nxt.obj_slots is not None:
            nxt.obj_slots = torch.cat(
                [nxt.obj_slots, torch.zeros(nxt.obj_slots.shape[0], k_dim, device=dev, dtype=dt)],
                dim=1,
            )
        nxt.expr_state.dec_h = torch.cat([nxt.expr_state.dec_h, pad], dim=0)
        nxt.work_buffer = [torch.cat([wb, pad], dim=0) for wb in nxt.work_buffer]
        nxt.event_h_history = [torch.cat([eh, pad], dim=0) for eh in nxt.event_h_history]
        nxt.event_u_history = [torch.cat([eu, pad], dim=0) for eu in nxt.event_u_history]
        old_d = self.cfg.d_model - k_dim
        for c in nxt.contributions:
            if c.raw_vec is not None and c.raw_vec.shape[-1] == old_d:
                raw_pad = torch.zeros(
                    *c.raw_vec.shape[:-1], k_dim, device=c.raw_vec.device, dtype=c.raw_vec.dtype
                )
                c.raw_vec = torch.cat([c.raw_vec, raw_pad], dim=-1)
        return nxt

    @torch.no_grad()
    def align_state_after_evidence_head_growth(
        self, state: V6SubjectState, *, n_added: int = 1
    ) -> V6SubjectState:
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
        self, state: V6SubjectState, *, n_added: int = 1
    ) -> V6SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        for _ in range(max(0, int(n_added))):
            nxt.res_h.append(torch.zeros(self.cfg.d_model, device=dev, dtype=dt))
        return nxt

    # =========================================================================
    # Capsule Serialization & Recovery
    # =========================================================================
    def export_capsule(self) -> dict[str, Any]:
        cfg_d = self.cfg.to_dict()
        cfg_d["d_ref"] = self.d_ref
        cfg_d["head_dim_ref"] = self.wb_head_dim_ref
        cfg_d["n_serial_stages"] = len(self.serial_stages)
        cfg_d["n_expr_layers"] = len(self.expr_layers)
        cfg_d["n_evidence_heads"] = len(self.K_heads)
        return {
            "schema": SCHEMA,
            "cfg": cfg_d,
            "d_ref": self.d_ref,
            "wb_head_dim_ref": self.wb_head_dim_ref,
            "ec_head_dim_ref": self.ec_head_dim_ref,
            "group_units": [cast(V6EventGroup, g).u_g for g in self.groups],
            "group_unit_ids": [list(cast(V6EventGroup, g).unit_ids) for g in self.groups],
            "group_rec_ranks": [cast(V6EventGroup, g).rec_rank for g in self.groups],
            "group_rank_ids": [list(cast(V6EventGroup, g).rank_ids) for g in self.groups],
            "serial_stage_hiddens": [
                cast(V6SerialResidualBlock, b).hidden_dim for b in self.serial_stages
            ],
            "expr_layer_hiddens": [
                cast(V6SerialResidualBlock, b).hidden_dim for b in self.expr_layers
            ],
            "n_residual_groups": len(self.residual_groups),
            "residual_taus": [
                cast(V6AdditiveResidualGroup, r).tau_init for r in self.residual_groups
            ],
            "n_evidence_heads": len(self.K_heads),
            "deltas": list(self.deltas),
            "growth_lineage": copy.deepcopy(self.growth_lineage),
            "dtype": str(self.lambdas.dtype),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_capsule(
        cls, cap: dict[str, Any], *, device: torch.device | str = "cpu"
    ) -> TaijiEventGraphV6:
        if cap.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported capsule schema: {cap.get('schema')}")
        dt_str = str(cap.get("dtype", "torch.float32"))
        dtype = torch.float64 if "float64" in dt_str else torch.float32
        cfg = V6GraphConfig.from_dict(cap["cfg"])
        # Construct at target bus dim directly with persisted d_ref/head_dim_ref
        cfg_d = cfg.to_dict()
        cfg_d["d_ref"] = int(cap.get("d_ref", cfg.d_ref or cfg.d_model))
        cfg_d["head_dim_ref"] = int(
            cap.get("wb_head_dim_ref", cfg.head_dim_ref or (cfg.d_model // max(1, cfg.wb_n_heads)))
        )
        cfg_d["n_serial_stages"] = 0
        cfg_d["n_expr_layers"] = 0
        model = cls(V6GraphConfig.from_dict(cfg_d), dtype=dtype).to(device)
        model.wb_head_dim_ref = int(cap.get("wb_head_dim_ref", model.wb_head_dim_ref))
        model.ec_head_dim_ref = int(cap.get("ec_head_dim_ref", model.ec_head_dim_ref))

        for i, target_u in enumerate(cap.get("group_units", [])):
            grp = cast(V6EventGroup, model.groups[i])
            t_u = int(target_u)
            if t_u > grp.u_g:
                grp.grow_units_neutral_(t_u - grp.u_g)
            elif t_u < grp.u_g:
                grp.retire_and_compact_units_(list(range(t_u, grp.u_g)), min_units=max(1, t_u))
            if i < len(cap.get("group_unit_ids", [])):
                grp.unit_ids = list(cap["group_unit_ids"][i])

        for i, target_r in enumerate(cap.get("group_rec_ranks", [])):
            grp = cast(V6EventGroup, model.groups[i])
            t_r = int(target_r)
            if t_r > grp.rec_rank:
                grp.grow_rec_rank_neutral_(t_r - grp.rec_rank)
            elif t_r < grp.rec_rank:
                grp.retire_and_compact_ranks_(list(range(t_r, grp.rec_rank)), min_rank=max(1, t_r))
            if i < len(cap.get("group_rank_ids", [])):
                grp.rank_ids = list(cap["group_rank_ids"][i])

        for h_dim in cap.get("serial_stage_hiddens", []):
            model.serial_stages.append(
                V6SerialResidualBlock(
                    model.cfg.d_model, int(h_dim), d_ref=model.d_ref, neutral=True, dtype=dtype
                ).to(device)
            )
        for h_dim in cap.get("expr_layer_hiddens", []):
            model.expr_layers.append(
                V6SerialResidualBlock(
                    model.cfg.d_model, int(h_dim), d_ref=model.d_ref, neutral=True, dtype=dtype
                ).to(device)
            )
        r_taus = cap.get("residual_taus", [])
        for idx in range(int(cap.get("n_residual_groups", 0))):
            tau = float(r_taus[idx]) if idx < len(r_taus) else 32.0
            model.grow_residual_group_neutral_(tau_init=tau)

        target_heads = int(cap.get("n_evidence_heads", len(model.K_heads)))
        cap_deltas = list(cap.get("deltas", []))
        while len(model.K_heads) < target_heads:
            d_init = (
                float(cap_deltas[len(model.K_heads)])
                if len(cap_deltas) > len(model.K_heads)
                else 0.0
            )
            model.grow_evidence_head_neutral_(delta_init=d_init)

        # Sync final serial/expr counts into cfg
        final_cfg = model.cfg.to_dict()
        final_cfg["n_serial_stages"] = len(model.serial_stages)
        final_cfg["n_expr_layers"] = len(model.expr_layers)
        model.cfg = V6GraphConfig.from_dict(final_cfg)

        model.load_state_dict(cap["state_dict"], strict=True)
        model.growth_lineage = copy.deepcopy(cap.get("growth_lineage", []))
        model._last_enc_digest = model.encoder_param_digest()
        return model

    def save_subject(self, path: str | Path, state: V6SubjectState) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"capsule": self.export_capsule(), "state": asdict_safe_state(state)}, p)
        return p

    @classmethod
    def load_subject(
        cls, path: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[TaijiEventGraphV6, V6SubjectState]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls.from_capsule(payload["capsule"], device=device)
        state = V6SubjectState.from_dict(
            payload["state"], device=model.device, dtype=model.lambdas.dtype
        )
        return model, state


def asdict_safe_state(state: V6SubjectState) -> dict[str, Any]:
    """Serialize `V6SubjectState` tensors onto CPU."""
    return state.to_dict()
