"""Non-Text Multimodal Observation Projection Adapter (`taiji-multimodal-adapter-v1`).

Encodes physics sensor readings, spatial coordinates, and structured tool receipts along
the shared R1 `TaijiEvent` + `TriClock` + `SourceKind` contract into `d_model`-dimensional
pulse embeddings injected directly into `TaijiNativeCognitiveBackbone.inject_bus_pulses`
without dummy text or synthetic `EOS_BYTE` boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from taiji.event_contract import EventKind, SourceKind, TaijiEvent, source_kind_to_provenance
from taiji.native_cognitive_backbone import scale_floor_norm

SCHEMA = "taiji-multimodal-adapter-v1"

ModalityKind = Literal["physics_sensor", "spatial_coords", "tool_receipt"]
MODALITY_ORDER: tuple[ModalityKind, ...] = (
    "physics_sensor",
    "spatial_coords",
    "tool_receipt",
)

MODALITY_RAW_DIM = 8
MODALITY_META_DIM = 7
ADAPTER_IN_DIM = MODALITY_RAW_DIM + MODALITY_META_DIM


def _clamp(val: float, lo: float, hi: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return 0.0
    return max(lo, min(hi, fval))


@dataclass(frozen=True)
class MultimodalObservation:
    """Structured non-text observation bound to external environment time & source."""

    obs_id: str
    modality: ModalityKind
    values: tuple[float, ...]
    env_time_s: float
    clock_domain: str = "sim_monotonic"
    source_kind: SourceKind = "real_observation"
    authorized: bool = True
    goal_id: str = ""
    goal_revision: int = 1
    action_ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_id": str(self.obs_id),
            "modality": str(self.modality),
            "values": [float(v) for v in self.values],
            "env_time_s": float(self.env_time_s),
            "clock_domain": str(self.clock_domain),
            "source_kind": str(self.source_kind),
            "authorized": bool(self.authorized),
            "goal_id": str(self.goal_id),
            "goal_revision": int(self.goal_revision),
            "action_ref": str(self.action_ref),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultimodalObservation:
        return cls(
            obs_id=str(data["obs_id"]),
            modality=cast(ModalityKind, str(data["modality"])),
            values=tuple(float(v) for v in data.get("values", ())),
            env_time_s=float(data["env_time_s"]),
            clock_domain=str(data.get("clock_domain", "sim_monotonic")),
            source_kind=cast(SourceKind, str(data.get("source_kind", "real_observation"))),
            authorized=bool(data.get("authorized", True)),
            goal_id=str(data.get("goal_id", "")),
            goal_revision=int(data.get("goal_revision", 1)),
            action_ref=str(data.get("action_ref", "")),
            metadata=dict(data.get("metadata", {})),
        )


def physics_sensor_obs(
    obs_id: str,
    *,
    temperature_c: float = 25.0,
    force_n: float = 0.0,
    velocity_mps: float = 0.0,
    contact: bool = False,
    pain_signal: float = 0.0,
    accel_mps2: float = 0.0,
    tilt_rad: float = 0.0,
    proximity_m: float = 1.0,
    env_time_s: float = 0.0,
    clock_domain: str = "sim_monotonic",
    source_kind: SourceKind = "real_observation",
    authorized: bool = True,
    goal_id: str = "",
    goal_revision: int = 1,
) -> MultimodalObservation:
    """Build normalized 8-float physics/nociceptive sensor observation."""
    values = (
        _clamp(temperature_c / 100.0, -5.0, 5.0),
        _clamp(force_n / 50.0, -5.0, 5.0),
        _clamp(velocity_mps / 10.0, -5.0, 5.0),
        1.0 if contact else 0.0,
        _clamp(pain_signal, 0.0, 1.0),
        _clamp(accel_mps2 / 20.0, -5.0, 5.0),
        _clamp(tilt_rad / math.pi, -2.0, 2.0),
        _clamp(proximity_m / 5.0, 0.0, 1.0),
    )
    return MultimodalObservation(
        obs_id=obs_id,
        modality="physics_sensor",
        values=values,
        env_time_s=float(env_time_s),
        clock_domain=clock_domain,
        source_kind=source_kind,
        authorized=authorized,
        goal_id=goal_id,
        goal_revision=goal_revision,
    )


def spatial_coords_obs(
    obs_id: str,
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    vz: float = 0.0,
    yaw_rad: float = 0.0,
    target_dist_m: float = 0.0,
    env_time_s: float = 0.0,
    clock_domain: str = "sim_monotonic",
    source_kind: SourceKind = "real_observation",
    authorized: bool = True,
    goal_id: str = "",
    goal_revision: int = 1,
) -> MultimodalObservation:
    """Build normalized 8-float spatial pose & velocity observation."""
    values = (
        _clamp(x, -10.0, 10.0),
        _clamp(y, -10.0, 10.0),
        _clamp(z, -10.0, 10.0),
        _clamp(vx / 5.0, -5.0, 5.0),
        _clamp(vy / 5.0, -5.0, 5.0),
        _clamp(vz / 5.0, -5.0, 5.0),
        _clamp(yaw_rad / math.pi, -2.0, 2.0),
        _clamp(target_dist_m / 5.0, 0.0, 2.0),
    )
    return MultimodalObservation(
        obs_id=obs_id,
        modality="spatial_coords",
        values=values,
        env_time_s=float(env_time_s),
        clock_domain=clock_domain,
        source_kind=source_kind,
        authorized=authorized,
        goal_id=goal_id,
        goal_revision=goal_revision,
    )


def tool_receipt_obs(
    obs_id: str,
    *,
    ok: bool = True,
    status_code: int = 0,
    latency_ms: float = 0.0,
    reward: float = 0.0,
    cost: float = 0.0,
    error_flag: bool = False,
    progress: float = 1.0,
    payload_bytes: int = 0,
    env_time_s: float = 0.0,
    clock_domain: str = "sim_monotonic",
    source_kind: SourceKind = "external_receipt",
    authorized: bool = True,
    goal_id: str = "",
    goal_revision: int = 1,
    action_ref: str = "",
) -> MultimodalObservation:
    """Build normalized 8-float structured tool/external execution receipt observation."""
    values = (
        1.0 if ok else 0.0,
        _clamp(float(status_code) / 500.0, -2.0, 2.0),
        _clamp(latency_ms / 1000.0, 0.0, 10.0),
        _clamp(reward, -5.0, 5.0),
        _clamp(cost / 10.0, 0.0, 5.0),
        1.0 if error_flag else 0.0,
        _clamp(progress, 0.0, 1.0),
        _clamp(float(payload_bytes) / 4096.0, 0.0, 4.0),
    )
    return MultimodalObservation(
        obs_id=obs_id,
        modality="tool_receipt",
        values=values,
        env_time_s=float(env_time_s),
        clock_domain=clock_domain,
        source_kind=source_kind,
        authorized=authorized,
        goal_id=goal_id,
        goal_revision=goal_revision,
        action_ref=action_ref,
    )


def observation_to_event(obs: MultimodalObservation, *, event_seq: int) -> TaijiEvent:
    """Wrap `MultimodalObservation` into a strict R1 `event_boundary` `TaijiEvent`."""
    ev_kind: EventKind = "action_receipt" if obs.modality == "tool_receipt" else "observation"
    return TaijiEvent(
        event_id=f"mm:{obs.modality}:{obs.obs_id}:{int(event_seq)}",
        event_seq=int(event_seq),
        event_kind=ev_kind,
        source_kind=obs.source_kind,
        env_time_s=float(obs.env_time_s),
        clock_domain=obs.clock_domain,
        authorized=bool(obs.authorized),
        goal_id=obs.goal_id,
        goal_revision=int(obs.goal_revision),
        action_ref=obs.action_ref,
        boundary_kind="event_boundary",
        payload={"modality": obs.modality, "obs_id": obs.obs_id},
    )


def encode_observation_features(
    obs: MultimodalObservation,
    *,
    dt_s: float = 0.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, int]:
    """Encode `(15,)` float32 vector `[raw_8, modality_3, dt_norm, trusted_real, auth, 1.0]`."""
    raw = [_clamp(v, -10.0, 10.0) for v in obs.values[:MODALITY_RAW_DIM]]
    if len(raw) < MODALITY_RAW_DIM:
        raw.extend([0.0] * (MODALITY_RAW_DIM - len(raw)))
    mod_idx = MODALITY_ORDER.index(obs.modality)
    mod_onehot = [1.0 if i == mod_idx else 0.0 for i in range(len(MODALITY_ORDER))]
    dt_norm = _clamp(dt_s / 60.0, 0.0, 1.0)
    is_trusted_real = (
        1.0 if (source_kind_to_provenance(obs.source_kind) == "real" and obs.authorized) else 0.0
    )
    is_auth = 1.0 if obs.authorized else 0.0
    signal_present = 1.0
    feat = torch.tensor(
        raw + mod_onehot + [dt_norm, is_trusted_real, is_auth, signal_present],
        dtype=torch.float32,
        device=device,
    )
    return feat, mod_idx


class MultimodalPulseAdapter(nn.Module):
    """Learnable adapter projecting non-text `(15,)` observations into `d_model` bus pulses."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else max(64, self.d_model // 2)
        self.modality_emb = nn.Embedding(len(MODALITY_ORDER), self.d_model)
        self.in_proj = nn.Linear(ADAPTER_IN_DIM, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.d_model)
        self.pulse_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        features: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        ablate: bool = False,
    ) -> torch.Tensor:
        if features.ndim == 2:
            feat = features.unsqueeze(1)
            mids = modality_ids.unsqueeze(1) if modality_ids.ndim == 1 else modality_ids
        elif features.ndim == 3:
            feat = features
            mids = modality_ids
        else:
            raise ValueError(
                f"Expected features shape (B, 15) or (B, P, 15), got {tuple(features.shape)}"
            )

        bsz, n_pulses, _ = feat.shape
        if ablate:
            return torch.zeros(
                (bsz, n_pulses, self.d_model),
                device=feat.device,
                dtype=self.out_proj.weight.dtype,
            )
        h = F.silu(self.in_proj(feat.to(dtype=self.in_proj.weight.dtype)))
        raw = self.out_proj(h) + self.modality_emb(mids.to(device=feat.device, dtype=torch.long))
        return scale_floor_norm(raw) * self.pulse_scale.to(dtype=raw.dtype)

    def encode_observation(
        self,
        obs: MultimodalObservation,
        *,
        dt_s: float = 0.0,
        device: torch.device | None = None,
        ablate: bool = False,
    ) -> torch.Tensor:
        """Encode a single `MultimodalObservation` into a `(1, 1, d_model)` bus pulse."""
        target_dev = device if device is not None else self.in_proj.weight.device
        feat, mod_idx = encode_observation_features(obs, dt_s=dt_s, device=target_dev)
        mids = torch.tensor([mod_idx], dtype=torch.long, device=target_dev)
        return self.forward(feat.unsqueeze(0), mids, ablate=ablate)
