"""Homeostatic Drive State, Wakeup Conditions & Persistent Subject Tendencies (`taiji-native-homeostasis-v1`).

Provides endogenous physiological/cognitive drives bound to a single continuous `subject_id`
and `TriClock` (`event_seq`, `neural_step`, `env_time_s`), without mutating or renaming the
backbone's internal patch-step time constants (`tau_g`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

from taiji.event_contract import TriClock

SCHEMA = "taiji-native-homeostasis-v1"
DRIVE_FEATURE_DIM = 5

WakeupKind = Literal[
    "env_timer",
    "pending_action_receipt",
    "drive_threshold",
    "goal_deadline",
]

_DRIVE_FIELDS: tuple[str, ...] = (
    "prediction_error_tension",
    "fast_memory_saturation",
    "unresolved_outcome_tension",
    "fatigue_level",
    "energy_budget_ratio",
)


def _clamp01(x: float) -> float:
    fval = float(x)
    if not math.isfinite(fval):
        return 0.0
    return max(0.0, min(1.0, fval))


@dataclass(frozen=True)
class WakeupCondition:
    """Explicit external/internal wakeup trigger serialized across runtime restarts."""

    wakeup_id: str
    kind: WakeupKind
    due_env_time_s: float | None = None
    goal_id: str = ""
    action_id: str = ""
    drive_name: str = ""
    threshold: float = 0.0
    advances_offline: bool = False
    armed: bool = True

    def is_triggered(
        self,
        clock: TriClock,
        drives: HomeostaticDriveState,
        *,
        unresolved_action_ids: set[str] | None = None,
    ) -> bool:
        if not self.armed:
            return False
        if self.kind in ("env_timer", "goal_deadline"):
            return self.due_env_time_s is not None and clock.env_time_s >= float(
                self.due_env_time_s
            )
        if self.kind == "drive_threshold":
            val = drives.get_drive(self.drive_name)
            return val >= float(self.threshold)
        if self.kind == "pending_action_receipt":
            resolved = (
                bool(self.action_id)
                and unresolved_action_ids is not None
                and self.action_id not in unresolved_action_ids
            )
            timed_out = self.due_env_time_s is not None and clock.env_time_s >= float(
                self.due_env_time_s
            )
            return resolved or timed_out
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "wakeup_id": str(self.wakeup_id),
            "kind": str(self.kind),
            "due_env_time_s": (
                float(self.due_env_time_s) if self.due_env_time_s is not None else None
            ),
            "goal_id": str(self.goal_id),
            "action_id": str(self.action_id),
            "drive_name": str(self.drive_name),
            "threshold": float(self.threshold),
            "advances_offline": bool(self.advances_offline),
            "armed": bool(self.armed),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WakeupCondition:
        raw_due = data.get("due_env_time_s")
        return cls(
            wakeup_id=str(data["wakeup_id"]),
            kind=cast(WakeupKind, str(data["kind"])),
            due_env_time_s=float(raw_due) if raw_due is not None else None,
            goal_id=str(data.get("goal_id", "")),
            action_id=str(data.get("action_id", "")),
            drive_name=str(data.get("drive_name", "")),
            threshold=float(data.get("threshold", 0.0)),
            advances_offline=bool(data.get("advances_offline", False)),
            armed=bool(data.get("armed", True)),
        )


@dataclass
class HomeostaticDriveState:
    """Persistent 5-axis homeostatic drive ledger bound to a single subject timeline."""

    prediction_error_tension: float = 0.0
    fast_memory_saturation: float = 0.0
    unresolved_outcome_tension: float = 0.0
    fatigue_level: float = 0.0
    energy_budget_ratio: float = 1.0
    last_env_time_s: float = 0.0
    last_neural_step: int = 0

    def get_drive(self, name: str) -> float:
        if name not in _DRIVE_FIELDS:
            raise KeyError(f"Unknown homeostatic drive: {name!r}")
        return float(getattr(self, name))

    def as_vector(self, device: torch.device | None = None) -> torch.Tensor:
        return torch.tensor(
            [
                float(self.prediction_error_tension),
                float(self.fast_memory_saturation),
                float(self.unresolved_outcome_tension),
                float(self.fatigue_level),
                float(self.energy_budget_ratio),
            ],
            dtype=torch.float32,
            device=device,
        )

    @staticmethod
    def compute_fmem_saturation(fast_memories: Sequence[torch.Tensor], fast_radius: float) -> float:
        if not fast_memories or float(fast_radius) <= 0.0:
            return 0.0
        rad = float(fast_radius)
        ref_shape = fast_memories[0].shape
        if all(f.shape == ref_shape for f in fast_memories):
            mean_norm = float(
                torch.stack([f.detach().float() for f in fast_memories], dim=0)
                .flatten(1)
                .norm(dim=1)
                .mean()
                .item()
            )
            return _clamp01(mean_norm / rad)
        ratios = [float(f.detach().float().norm().item()) / rad for f in fast_memories]
        return _clamp01(sum(ratios) / len(ratios))

    def update_from_interaction(
        self,
        *,
        prediction_error: float | None = None,
        fmem_saturation: float | None = None,
        unresolved_count: int = 0,
        neural_cost: float = 0.04,
        action_cost: float = 0.0,
        env_time_s: float | None = None,
        neural_step: int | None = None,
        ema_alpha: float = 0.35,
    ) -> HomeostaticDriveState:
        """Smooth EMA drive evolution across real cognitive or external interactions."""
        alpha = _clamp01(ema_alpha)
        if prediction_error is not None:
            pe = _clamp01(prediction_error)
            self.prediction_error_tension = _clamp01(
                (1.0 - alpha) * self.prediction_error_tension + alpha * pe
            )
        if fmem_saturation is not None:
            fs = _clamp01(fmem_saturation)
            self.fast_memory_saturation = _clamp01(
                (1.0 - alpha) * self.fast_memory_saturation + alpha * fs
            )
        unres_target = _clamp01(float(max(0, int(unresolved_count))) / 4.0)
        self.unresolved_outcome_tension = _clamp01(
            (1.0 - alpha) * self.unresolved_outcome_tension + alpha * unres_target
        )
        effort = max(0.0, float(neural_cost)) + 0.05 * max(0.0, float(action_cost))
        self.fatigue_level = _clamp01(
            self.fatigue_level + effort * (1.0 - 0.5 * self.fatigue_level)
        )
        self.energy_budget_ratio = _clamp01(self.energy_budget_ratio - 0.5 * effort)
        if env_time_s is not None:
            self.last_env_time_s = float(env_time_s)
        if neural_step is not None:
            self.last_neural_step = int(neural_step)
        return self

    def update_from_wait_or_rest(
        self,
        *,
        dt_env_s: float,
        fmem_saturation: float | None = None,
        unresolved_count: int = 0,
        is_sleep: bool = False,
        env_time_s: float | None = None,
        neural_step: int | None = None,
    ) -> HomeostaticDriveState:
        """Recover fatigue & energy smoothly along external `dt_env_s` (not neural steps)."""
        dt = max(0.0, float(dt_env_s))
        decay = math.exp(-dt / (15.0 if is_sleep else 45.0))
        self.fatigue_level = _clamp01(self.fatigue_level * decay)
        self.energy_budget_ratio = _clamp01(1.0 - (1.0 - self.energy_budget_ratio) * decay)
        self.prediction_error_tension = _clamp01(
            self.prediction_error_tension * math.exp(-dt / (30.0 if is_sleep else 90.0))
        )
        if fmem_saturation is not None:
            self.fast_memory_saturation = _clamp01(fmem_saturation)
        unres_target = _clamp01(float(max(0, int(unresolved_count))) / 4.0)
        self.unresolved_outcome_tension = _clamp01(
            0.5 * self.unresolved_outcome_tension + 0.5 * unres_target
        )
        if env_time_s is not None:
            self.last_env_time_s = float(env_time_s)
        if neural_step is not None:
            self.last_neural_step = int(neural_step)
        return self

    def perturb(self, **deltas: float) -> HomeostaticDriveState:
        """Apply bounded causal perturbations to named homeostatic drives."""
        for key, delta in deltas.items():
            if key not in _DRIVE_FIELDS:
                raise KeyError(f"Unknown homeostatic drive: {key!r}")
            cur = float(getattr(self, key))
            setattr(self, key, _clamp01(cur + float(delta)))
        return self

    def action_affinity_bias(self) -> dict[str, float]:
        """Compute continuous additive action biases from current homeostatic drives."""
        pe = float(self.prediction_error_tension)
        fs = float(self.fast_memory_saturation)
        ur = float(self.unresolved_outcome_tension)
        ft = float(self.fatigue_level)
        en = float(self.energy_budget_ratio)
        return {
            "continue_task": 0.75 * en - 0.90 * ft - 0.70 * pe - 0.60 * ur,
            "verify_evidence": 1.10 * pe + 0.45 * ur - 0.40 * ft,
            "ask_wait": 0.95 * ur + 0.55 * ft - 0.30 * en,
            "replay_rest": 1.05 * ft + 0.95 * fs + 0.50 * (1.0 - en),
            "explore_novel": 0.60 * en - 0.80 * ft - 0.60 * fs - 0.50 * ur,
            "reject_refuse": 0.20 * pe - 0.10 * en,
            "express_finish": 0.40 * en - 0.50 * pe - 0.50 * ur,
        }

    def compute_activity_tendencies(
        self,
        *,
        has_active_goal: bool = True,
        has_unresolved_action: bool = False,
    ) -> dict[str, float]:
        """Return normalized softmax tendencies across autonomous activity modes."""
        biases = self.action_affinity_bias()
        modes = (
            "continue_task",
            "verify_evidence",
            "ask_wait",
            "replay_rest",
            "explore_novel",
        )
        logits: dict[str, float] = {m: float(biases[m]) for m in modes}
        if not has_active_goal:
            logits["continue_task"] -= 0.8
        if has_unresolved_action:
            logits["ask_wait"] += 0.4
        max_l = max(logits.values())
        exps = {m: math.exp(v - max_l) for m, v in logits.items()}
        total = sum(exps.values()) or 1.0
        return {m: float(v / total) for m, v in exps.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_error_tension": float(self.prediction_error_tension),
            "fast_memory_saturation": float(self.fast_memory_saturation),
            "unresolved_outcome_tension": float(self.unresolved_outcome_tension),
            "fatigue_level": float(self.fatigue_level),
            "energy_budget_ratio": float(self.energy_budget_ratio),
            "last_env_time_s": float(self.last_env_time_s),
            "last_neural_step": int(self.last_neural_step),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HomeostaticDriveState:
        return cls(
            prediction_error_tension=_clamp01(float(data.get("prediction_error_tension", 0.0))),
            fast_memory_saturation=_clamp01(float(data.get("fast_memory_saturation", 0.0))),
            unresolved_outcome_tension=_clamp01(float(data.get("unresolved_outcome_tension", 0.0))),
            fatigue_level=_clamp01(float(data.get("fatigue_level", 0.0))),
            energy_budget_ratio=_clamp01(float(data.get("energy_budget_ratio", 1.0))),
            last_env_time_s=float(data.get("last_env_time_s", 0.0)),
            last_neural_step=int(data.get("last_neural_step", 0)),
        )
