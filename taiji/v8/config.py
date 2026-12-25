"""Configuration, presets, device profiles, and live state contracts for Taiji Event Graph v7."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

import torch

from taiji.event_graph_v5 import V5_OPTION_KINDS

SCHEMA = "taiji-native-event-graph-v7"
V7_OPTION_KINDS: tuple[str, ...] = V5_OPTION_KINDS

__all__ = [
    "SCHEMA",
    "V7_OPTION_KINDS",
    "V7_PRESETS",
    "V7GraphConfig",
    "V7DeviceActivationProfile",
    "V7EvidenceContribution",
    "V7ExpressionState",
    "V7SubjectState",
]


@dataclass(frozen=True)
class V7GraphConfig:
    """Configuration for modular `TaijiEventGraphV7`."""

    n_groups: int = 4
    d_model: int = 224
    head_dim: int = 32
    d_ref: float = 0.0
    d_cog: int = 128
    u_per_group: int = 96
    rec_rank: int = 24
    n_serial_stages: int = 1
    n_expr_layers: int = 1
    serial_hidden_mult: float = 2.0
    expr_recurrence: Literal["gated_deltanet"] = "gated_deltanet"
    expr_conv_kernel: int = 4
    n_evidence_heads: int = 3
    mem_k: int = 48
    mem_v: int = 48
    p_drives: int = 5
    n_options: int = len(V7_OPTION_KINDS)
    n_obj_slots: int = 4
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

    def __post_init__(self) -> None:
        if self.head_dim <= 0 or self.d_model % self.head_dim != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by positive head_dim={self.head_dim}"
            )
        if self.expr_recurrence != "gated_deltanet":
            raise ValueError(
                f"Unsupported expr_recurrence={self.expr_recurrence!r}; Taiji v7 uses 'gated_deltanet'"
            )
        if self.expr_conv_kernel < 1:
            raise ValueError("expr_conv_kernel must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["taus"] = list(self.taus)
        d["deltas"] = list(self.deltas)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V7GraphConfig:
        raw = dict(data)
        raw["taus"] = tuple(float(v) for v in raw.get("taus", (0.1, 1.0, 10.0, 100.0)))
        raw["deltas"] = tuple(float(v) for v in raw.get("deltas", (0.0, 0.05, 0.5)))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


V7_PRESETS: dict[str, V7GraphConfig] = {
    "v7_seed_tiny": V7GraphConfig(
        n_groups=4,
        d_model=128,
        head_dim=32,
        d_cog=64,
        u_per_group=48,
        rec_rank=16,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        mem_k=32,
        mem_v=32,
        work_buffer_cap=32,
        n_world_heads=2,
    ),
    "v7_seed_small": V7GraphConfig(
        n_groups=4,
        d_model=192,
        head_dim=32,
        d_cog=96,
        u_per_group=96,
        rec_rank=24,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=3,
        mem_k=48,
        mem_v=48,
        work_buffer_cap=64,
        n_world_heads=3,
    ),
    "v7_seed_224": V7GraphConfig(
        n_groups=4,
        d_model=224,
        head_dim=32,
        d_cog=96,
        u_per_group=96,
        rec_rank=24,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=3,
        mem_k=48,
        mem_v=48,
        work_buffer_cap=64,
        n_world_heads=3,
    ),
    "v7_base": V7GraphConfig(
        n_groups=4,
        d_model=256,
        head_dim=32,
        d_cog=128,
        u_per_group=128,
        rec_rank=32,
        n_serial_stages=2,
        n_expr_layers=2,
        n_evidence_heads=3,
        mem_k=48,
        mem_v=48,
        work_buffer_cap=128,
        n_world_heads=3,
    ),
}


@dataclass(frozen=True)
class V7DeviceActivationProfile:
    """Ephemeral device-adaptive compute overlay performing real reduced-width computation."""

    name: str = "full"
    compute_budget: float = 1.0
    active_d_model: int | None = None
    active_group_units: list[int] | None = None
    serial_stage_scale: list[float] | None = None
    expr_layer_scale: list[float] | None = None
    evidence_head_scale: list[float] | None = None
    active_wb_cap: int | None = None


@dataclass
class V7EvidenceContribution:
    """Traceable ridge-regression contribution (persisting raw_vec & dormant status)."""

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
    raw_bytes: bytes | None = None
    value_vec: torch.Tensor | None = None
    value_bytes: bytes | None = None
    head_dormant: bool = False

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
            "raw_bytes": None if self.raw_bytes is None else bytes(self.raw_bytes),
            "value_vec": None if self.value_vec is None else self.value_vec.detach().cpu(),
            "value_bytes": None if self.value_bytes is None else bytes(self.value_bytes),
            "head_dormant": bool(self.head_dormant),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V7EvidenceContribution:
        raw_t = data.get("raw_vec")
        raw_b = data.get("raw_bytes")
        parsed_bytes: bytes | None
        if raw_b is None:
            parsed_bytes = None
        elif isinstance(raw_b, (bytes, bytearray, memoryview)):
            parsed_bytes = bytes(raw_b)
        else:
            parsed_bytes = bytes(str(raw_b), encoding="utf-8")
        val_t = data.get("value_vec")
        val_b = data.get("value_bytes")
        parsed_val_bytes: bytes | None
        if val_b is None:
            parsed_val_bytes = None
        elif isinstance(val_b, (bytes, bytearray, memoryview)):
            parsed_val_bytes = bytes(val_b)
        else:
            parsed_val_bytes = bytes(str(val_b), encoding="utf-8")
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
            raw_bytes=parsed_bytes,
            value_vec=(
                None if val_t is None else cast(torch.Tensor, val_t).to(device=device, dtype=dtype)
            ),
            value_bytes=parsed_val_bytes,
            head_dormant=bool(data.get("head_dormant", False)),
        )


@dataclass
class V7ExpressionState:
    """Expression plane state (`dec_h`, causal depthwise-conv buffer, and `V7ExprBlock` states)."""

    dec_h: torch.Tensor
    conv_buf: torch.Tensor
    layer_states: list[torch.Tensor] = field(default_factory=list)
    emitted_bytes: list[int] = field(default_factory=list)
    active: bool = False

    def clone_detached(self) -> V7ExpressionState:
        return V7ExpressionState(
            dec_h=self.dec_h.detach().clone(),
            conv_buf=self.conv_buf.detach().clone(),
            layer_states=[t.detach().clone() for t in self.layer_states],
            emitted_bytes=list(self.emitted_bytes),
            active=self.active,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dec_h": self.dec_h.detach().cpu(),
            "conv_buf": self.conv_buf.detach().cpu(),
            "layer_states": [t.detach().cpu() for t in self.layer_states],
            "emitted_bytes": [int(b) for b in self.emitted_bytes],
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, device: torch.device, dtype: torch.dtype
    ) -> V7ExpressionState:
        dec_h = cast(torch.Tensor, data["dec_h"]).to(device=device, dtype=dtype)
        raw_buf = data.get("conv_buf")
        if raw_buf is None:
            conv_w = (
                int(dec_h.shape[0]) * int(dec_h.shape[1])
                if dec_h.ndim == 3
                else int(dec_h.shape[-1])
            )
            conv_buf = torch.zeros(3, conv_w, device=device, dtype=dtype)
        else:
            conv_buf = cast(torch.Tensor, raw_buf).to(device=device, dtype=dtype)
        layer_states = [
            cast(torch.Tensor, t).to(device=device, dtype=dtype)
            for t in data.get("layer_states", [])
        ]
        return cls(
            dec_h=dec_h,
            conv_buf=conv_buf,
            layer_states=layer_states,
            emitted_bytes=[int(b) for b in data.get("emitted_bytes", [])],
            active=bool(data.get("active", False)),
        )


@dataclass
class V7SubjectState:
    """Complete live subject state with separated bus (`d_model`) and cognitive (`d_cog`) widths."""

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
    expr_state: V7ExpressionState
    res_h: list[torch.Tensor] = field(default_factory=list)
    obj_slots: torch.Tensor | None = None
    contributions: list[V7EvidenceContribution] = field(default_factory=list)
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
        """Report whether exact unlearning/revocation still holds down to `min_seq`."""
        return bool(
            self.exact_revocation_guaranteed and min_seq >= self.exact_revocation_horizon_seq
        )

    def clone_detached(self) -> V7SubjectState:
        return V7SubjectState(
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
                V7EvidenceContribution(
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
                    raw_bytes=None if c.raw_bytes is None else bytes(c.raw_bytes),
                    value_vec=None if c.value_vec is None else c.value_vec.detach().clone(),
                    value_bytes=None if c.value_bytes is None else bytes(c.value_bytes),
                    head_dormant=c.head_dormant,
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
    ) -> V7SubjectState:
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
            expr_state=V7ExpressionState.from_dict(data["expr_state"], device=device, dtype=dtype),
            res_h=_mv(data.get("res_h", [])),
            obj_slots=(
                None
                if data.get("obj_slots") is None
                else cast(torch.Tensor, data["obj_slots"]).to(device=device, dtype=dtype)
            ),
            contributions=[
                V7EvidenceContribution.from_dict(c, device=device, dtype=dtype)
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
