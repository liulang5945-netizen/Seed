"""Endogenous continuous homeostatic gates (`g in [0, 1]`) and dual-mode calibration (Taiji v7).

Unifies training-time autograd sensitivity (`dL/dg_k` at zero extra forward cost) and
deployed living-entity online paired ABBA SPSA (`(+eta, -eta, -eta, +eta)`, cancelling linear
drift over non-stationary streams without requiring static validation batches or `.backward()`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = [
    "V7HomeostaticGateBank",
    "V7SelfCalibrationConfig",
    "V7CalibrationComponent",
    "V7CalibrationTask",
    "V7HomeostasisController",
]


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class V7HomeostaticGateBank:
    """Stores continuous non-parameter homeostatic gates & emits differentiable leaf tensors."""

    def __init__(
        self,
        *,
        n_bus_heads: int,
        n_serial_stages: int,
        n_expr_layers: int,
        n_evidence_heads: int,
        wb_cap: int,
    ) -> None:
        self.bus_head_gates: list[float] = [1.0 for _ in range(max(1, int(n_bus_heads)))]
        self.serial_stage_gates: list[float] = [1.0 for _ in range(max(0, int(n_serial_stages)))]
        self.expr_layer_gates: list[float] = [1.0 for _ in range(max(0, int(n_expr_layers)))]
        self.evidence_head_gates: list[float] = [1.0 for _ in range(max(1, int(n_evidence_heads)))]
        self.window_tail_start: int = int(wb_cap)
        self.window_tail_gate: float = 1.0
        self._pending_leaves: dict[tuple[str, int], list[torch.Tensor]] = {}
        # None = track all axes (standalone compatibility); frozenset constrains leaf allocation.
        self._tracked_sensitivity_axes: frozenset[str] | None = None

    def set_tracked_axes(self, axes: Iterable[str] | None) -> None:
        self._tracked_sensitivity_axes = None if axes is None else frozenset(str(a) for a in axes)

    def tracks_axis(self, axis: str) -> bool:
        if self._tracked_sensitivity_axes is None:
            return True
        return str(axis) in self._tracked_sensitivity_axes

    def sync_lengths(
        self,
        *,
        n_bus_heads: int,
        n_serial_stages: int,
        n_expr_layers: int,
        n_evidence_heads: int,
        wb_cap: int,
    ) -> None:
        for lst, target in (
            (self.bus_head_gates, max(1, int(n_bus_heads))),
            (self.serial_stage_gates, max(0, int(n_serial_stages))),
            (self.expr_layer_gates, max(0, int(n_expr_layers))),
            (self.evidence_head_gates, max(1, int(n_evidence_heads))),
        ):
            while len(lst) < target:
                lst.append(1.0)
            del lst[target:]
        self.window_tail_start = max(1, min(self.window_tail_start, int(wb_cap)))
        self.window_tail_gate = _clamp01(self.window_tail_gate)

    def clear_pending_leaves(self) -> None:
        self._pending_leaves.clear()

    def set_gate(self, axis: str, index: int | None, value: float) -> float:
        g = _clamp01(value)
        if axis == "bus_dim":
            assert index is not None
            self.bus_head_gates[int(index)] = g
            return g
        if axis == "serial_stage":
            assert index is not None
            self.serial_stage_gates[int(index)] = g
            return g
        if axis == "expr_layer":
            assert index is not None
            self.expr_layer_gates[int(index)] = g
            return g
        if axis == "evidence_head":
            assert index is not None
            self.evidence_head_gates[int(index)] = g
            return g
        if axis == "window":
            self.window_tail_gate = g
            return g
        raise ValueError(f"Unknown homeostatic gate axis: {axis}")

    def get_gate(self, axis: str, index: int | None) -> float:
        if axis == "bus_dim":
            assert index is not None
            return float(self.bus_head_gates[int(index)])
        if axis == "serial_stage":
            assert index is not None
            return float(self.serial_stage_gates[int(index)])
        if axis == "expr_layer":
            assert index is not None
            return float(self.expr_layer_gates[int(index)])
        if axis == "evidence_head":
            assert index is not None
            return float(self.evidence_head_gates[int(index)])
        if axis == "window":
            return float(self.window_tail_gate)
        raise ValueError(f"Unknown homeostatic gate axis: {axis}")

    def leaf_scalar(
        self,
        axis: str,
        index: int,
        eff_val: float,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | float:
        """Emit differentiable non-parameter leaf tensor when autograd & axis tracking are enabled."""
        if not torch.is_grad_enabled() or float(eff_val) <= 0.0 or not self.tracks_axis(axis):
            return float(eff_val)
        leaf = torch.tensor(float(eff_val), device=device, dtype=dtype, requires_grad=True)
        self._pending_leaves.setdefault((axis, int(index)), []).append(leaf)
        return leaf

    def bus_head_tensor(
        self,
        eff_head_gates: list[float],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        grad_track = torch.is_grad_enabled() and self.tracks_axis("bus_dim")
        if all(float(g) == 1.0 for g in eff_head_gates) and not grad_track:
            return None
        if not grad_track:
            return torch.tensor(eff_head_gates, device=device, dtype=dtype)
        # Keep non-zero head gates attached cleanly so dL/dg_k flows on head blocks
        parts: list[torch.Tensor] = []
        for idx, val in enumerate(eff_head_gates):
            if float(val) <= 0.0:
                parts.append(torch.zeros((), device=device, dtype=dtype))
            else:
                lf = torch.tensor(float(val), device=device, dtype=dtype, requires_grad=True)
                self._pending_leaves.setdefault(("bus_dim", idx), []).append(lf)
                parts.append(lf)
        return torch.stack(parts, dim=0)

    def collect_sensitivity_grads(self) -> dict[tuple[str, int], float]:
        """Collect exact first-order `dL/dg_k` across all pending leaf gates after `.backward()`."""
        grads: dict[tuple[str, int], float] = {}
        for key, leaves in self._pending_leaves.items():
            total = 0.0
            has_any = False
            for lf in leaves:
                if lf.grad is not None:
                    total += float(lf.grad.detach().item())
                    has_any = True
            if has_any:
                grads[key] = total
        self._pending_leaves.clear()
        return grads

    def to_dict(self) -> dict[str, Any]:
        return {
            "bus_head_gates": [float(v) for v in self.bus_head_gates],
            "serial_stage_gates": [float(v) for v in self.serial_stage_gates],
            "expr_layer_gates": [float(v) for v in self.expr_layer_gates],
            "evidence_head_gates": [float(v) for v in self.evidence_head_gates],
            "window_tail_start": int(self.window_tail_start),
            "window_tail_gate": float(self.window_tail_gate),
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if "bus_head_gates" in data:
            self.bus_head_gates = [_clamp01(v) for v in data["bus_head_gates"]]
        if "serial_stage_gates" in data:
            self.serial_stage_gates = [_clamp01(v) for v in data["serial_stage_gates"]]
        if "expr_layer_gates" in data:
            self.expr_layer_gates = [_clamp01(v) for v in data["expr_layer_gates"]]
        if "evidence_head_gates" in data:
            self.evidence_head_gates = [_clamp01(v) for v in data["evidence_head_gates"]]
        if "window_tail_start" in data:
            self.window_tail_start = int(data["window_tail_start"])
        if "window_tail_gate" in data:
            self.window_tail_gate = _clamp01(data["window_tail_gate"])


@dataclass(frozen=True)
class V7SelfCalibrationConfig:
    """Configuration for dual-mode (autograd + paired SPSA) homeostatic self-calibration."""

    settle_steps: int = 4
    settle_min_steps: int = 0
    settle_max_steps: int = 0
    settle_min_action: float = 0.0
    settle_max_action: float = 0.0
    probe_step: float = 0.25
    rebound_step: float = 0.25
    min_gate_tol: float = 0.03
    soft_rebound: bool = True
    rebound_min_step: float = 0.05
    rebound_max_step: float = 0.15
    rebound_sens_gain: float = 100.0
    sens_ema_beta: float = 0.7
    resist_sens_thresh: float = 1e-4
    rebound_sens_thresh: float = 5e-4
    eval_resist_tol: float = 5e-4
    spsa_eta: float = 0.05
    min_spsa_cycles: int = 8
    min_bus_heads: int = 4
    min_serial_stages: int = 1
    min_expr_layers: int = 1
    min_evidence_heads: int = 1
    min_wb_cap: int = 32


@dataclass
class V7CalibrationComponent:
    """Tracks continuous equilibrium gate and sensitivity EMA for one grown sub-unit."""

    axis: str
    index: int
    gate: float = 1.0
    status: str = "settling"  # settling | probing_down | homing | resting_equilibrium | excised
    settle_rem: int = 4
    last_comfortable_gate: float = 1.0
    base_cap: int = 0
    sens_ema: float = 0.0
    sens_obs: int = 0
    bracket_lo: float | None = None
    bracket_hi: float | None = None
    bracket_lo_sens: float | None = None
    bracket_hi_sens: float | None = None
    last_free_gate: float | None = None
    last_free_sens: float | None = None


@dataclass
class V7CalibrationTask:
    """Groups components created by one macro growth event."""

    task_id: int
    axis: str
    total_subblocks: int
    components: list[V7CalibrationComponent] = field(default_factory=list)
    created_step: int = 0
    created_action: float = 0.0
    pre_growth_val: float = 0.0
    completed: bool = False


class V7HomeostasisController:
    """Dual-mode self-calibration controller (`dL/dg_k` in training, ABBA SPSA online)."""

    def __init__(self, cfg: V7SelfCalibrationConfig | None = None) -> None:
        self.cfg = cfg or V7SelfCalibrationConfig()
        self.tasks: list[V7CalibrationTask] = []
        self._next_task_id: int = 1
        self._last_eval_baseline: float | None = None

        # Stateful ABBA paired SPSA cycle `(+eta, -eta, -eta, +eta)` per deployed live event
        self._spsa_comp: V7CalibrationComponent | None = None
        self._spsa_base_g: float = 1.0
        self._spsa_hi_g: float = 1.0
        self._spsa_lo_g: float = 1.0
        self._spsa_stage: int = 0  # 0: idle, 1..4: awaiting S_0..S_3
        self._spsa_surprises: list[float] = []

    def has_active_calibration(self) -> bool:
        return any(
            not t.completed
            and any(c.status in ("settling", "probing_down", "homing") for c in t.components)
            for t in self.tasks
        )

    def has_resting_capacity(self) -> bool:
        return any(
            c.status == "resting_equilibrium" and 0.0 < c.gate < 1.0
            for t in self.tasks
            for c in t.components
        )

    def active_tracked_axes(self) -> frozenset[str]:
        axes: set[str] = set()
        for task in self.tasks:
            for comp in task.components:
                if (
                    not task.completed and comp.status in ("settling", "probing_down", "homing")
                ) or (comp.status == "resting_equilibrium" and 0.0 < comp.gate < 1.0):
                    axes.add(str(comp.axis))
        return frozenset(axes)

    def active_calibration_axes(self) -> frozenset[str]:
        """Axes with an incomplete, actively settling/probing/homing calibration task."""
        return frozenset(
            str(task.axis)
            for task in self.tasks
            if not task.completed
            and any(c.status in ("settling", "probing_down", "homing") for c in task.components)
        )

    def sync_tracked_axes(self, model: Any) -> frozenset[str]:
        axes = self.active_tracked_axes()
        gates = getattr(model, "gates", None)
        if gates is not None and hasattr(gates, "set_tracked_axes"):
            gates.set_tracked_axes(axes)
        return axes

    def _active_window_comp(self) -> V7CalibrationComponent | None:
        for t in self.tasks:
            for c in t.components:
                if c.axis == "window" and c.status in (
                    "settling",
                    "probing_down",
                    "homing",
                    "resting_equilibrium",
                ):
                    return c
        return None

    def register_growth(
        self,
        model: Any,
        axis: str,
        applied_event: dict[str, Any],
        *,
        step: int,
        pre_growth_val: float,
        opt_action: float = 0.0,
    ) -> V7CalibrationTask | None:
        events = list(applied_event.get("events", []))
        if not events:
            return None
        comps: list[V7CalibrationComponent] = []
        settle = max(0, int(self.cfg.settle_steps))
        step_mode = int(self.cfg.settle_min_steps) > 0
        action_mode = float(self.cfg.settle_min_action) > 0.0
        init_status = (
            "probing_down" if (settle == 0 and not step_mode and not action_mode) else "settling"
        )

        if axis == "bus_dim":
            ev = events[0]
            h_old = int(ev.get("before_heads", 0))
            h_new = int(ev.get("after_heads", 0))
            for h_idx in range(h_old, h_new):
                model.set_homeostatic_gate_("bus_dim", h_idx, 1.0)
                comps.append(
                    V7CalibrationComponent(
                        axis="bus_dim",
                        index=h_idx,
                        gate=1.0,
                        status=init_status,
                        settle_rem=settle,
                        last_comfortable_gate=1.0,
                    )
                )
        elif axis in ("serial_stage", "expr_layer", "evidence_head"):
            for ev in events:
                idx = int(ev.get("new_idx", -1))
                if idx >= 0:
                    model.set_homeostatic_gate_(axis, idx, 1.0)
                    comps.append(
                        V7CalibrationComponent(
                            axis=axis,
                            index=idx,
                            gate=1.0,
                            status=init_status,
                            settle_rem=settle,
                            last_comfortable_gate=1.0,
                        )
                    )
        elif axis == "window":
            ev = events[0]
            before_cap = int(ev.get("before_cap", model.cfg.work_buffer_cap))
            after_cap = int(ev.get("work_buffer_cap", model.cfg.work_buffer_cap))
            if after_cap > before_cap:
                prev_win = self._active_window_comp()
                if prev_win is not None:
                    prev_win.status = "resting_equilibrium" if prev_win.gate > 0.0 else "excised"
                    prev_win.gate = 1.0
                model.set_homeostatic_gate_("window", None, 1.0)
                comps.append(
                    V7CalibrationComponent(
                        axis="window",
                        index=0,
                        gate=1.0,
                        status=init_status,
                        settle_rem=settle,
                        last_comfortable_gate=1.0,
                        base_cap=before_cap,
                    )
                )

        if not comps:
            return None

        task = V7CalibrationTask(
            task_id=self._next_task_id,
            axis=axis,
            total_subblocks=len(comps),
            components=comps,
            created_step=int(step),
            created_action=float(opt_action),
            pre_growth_val=float(pre_growth_val),
        )
        self._next_task_id += 1
        self.tasks.append(task)
        return task

    def observe_sensitivity_grads(self, model: Any) -> dict[tuple[str, int], float]:
        """Consume `dL/dg_k` leaves from `.backward()` and update per-component EMA."""
        grads: dict[tuple[str, int], float] = model.gates.collect_sensitivity_grads()
        beta = float(self.cfg.sens_ema_beta)
        for task in self.tasks:
            for comp in task.components:
                if comp.status == "excised":
                    continue
                key = (comp.axis, 0 if comp.axis == "window" else int(comp.index))
                if key in grads:
                    s_val = float(grads[key])
                    if comp.sens_obs == 0:
                        comp.sens_ema = s_val
                    else:
                        comp.sens_ema = beta * comp.sens_ema + (1.0 - beta) * s_val
                    comp.sens_obs += 1
        return grads

    def _shift_indices_after_removal(self, axis: str, removed_idx: int) -> None:
        if axis not in ("bus_dim", "serial_stage", "expr_layer", "evidence_head"):
            return
        for t in self.tasks:
            for c in t.components:
                if c.axis == axis and c.status != "excised" and c.index > removed_idx:
                    c.index -= 1

    def _can_excise(self, model: Any, comp: V7CalibrationComponent) -> bool:
        if comp.axis == "bus_dim":
            n_h = len(model.gates.bus_head_gates)
            return n_h > max(1, int(self.cfg.min_bus_heads)) and 0 <= comp.index < n_h
        if comp.axis == "serial_stage":
            n = len(model.serial_stages)
            return n > max(1, int(self.cfg.min_serial_stages)) and 0 <= comp.index < n
        if comp.axis == "expr_layer":
            n = len(model.expr_plane.expr_layers)
            return n > max(1, int(self.cfg.min_expr_layers)) and 0 <= comp.index < n
        if comp.axis == "evidence_head":
            n = len(model.cognitive.K_heads)
            return n > max(1, int(self.cfg.min_evidence_heads)) and 0 <= comp.index < n
        if comp.axis == "window":
            tgt = max(int(self.cfg.min_wb_cap), int(comp.base_cap))
            return int(model.cfg.work_buffer_cap) > tgt
        return False

    def _apply_excision(self, model: Any, comp: V7CalibrationComponent) -> dict[str, Any]:
        if comp.axis == "bus_dim":
            rm_idx = comp.index
            ev = model.prune_bus_heads_exact_(
                [rm_idx], min_heads=max(1, int(self.cfg.min_bus_heads))
            )
            if ev.get("dropped_heads"):
                comp.status = "excised"
                comp.gate = 0.0
                self._shift_indices_after_removal("bus_dim", rm_idx)
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("bus_dim", comp.index, comp.gate)
            return dict(ev)

        if comp.axis == "serial_stage":
            rm_idx = comp.index
            ev = model.prune_serial_stage_exact_(
                rm_idx, min_stages=max(1, int(self.cfg.min_serial_stages))
            )
            if ev.get("removed"):
                comp.status = "excised"
                comp.gate = 0.0
                self._shift_indices_after_removal("serial_stage", rm_idx)
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("serial_stage", comp.index, comp.gate)
            return dict(ev)

        if comp.axis == "expr_layer":
            rm_idx = comp.index
            ev = model.prune_expr_layer_exact_(
                rm_idx, min_layers=max(1, int(self.cfg.min_expr_layers))
            )
            if ev.get("removed"):
                comp.status = "excised"
                comp.gate = 0.0
                self._shift_indices_after_removal("expr_layer", rm_idx)
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("expr_layer", comp.index, comp.gate)
            return dict(ev)

        if comp.axis == "evidence_head":
            rm_idx = comp.index
            ev = model.prune_evidence_head_exact_(
                rm_idx, min_heads=max(1, int(self.cfg.min_evidence_heads))
            )
            if ev.get("removed"):
                comp.status = "excised"
                comp.gate = 0.0
                self._shift_indices_after_removal("evidence_head", rm_idx)
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("evidence_head", comp.index, comp.gate)
            return dict(ev)

        if comp.axis == "window":
            tgt = max(int(self.cfg.min_wb_cap), int(comp.base_cap))
            ev = model.shrink_window_exact_(tgt, min_cap=int(self.cfg.min_wb_cap))
            if ev.get("removed"):
                comp.status = "excised"
                comp.gate = 0.0
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("window", None, comp.gate)
            return dict(ev)

        return {"op": "none", "removed": False}

    def _settle_finished(
        self,
        task: V7CalibrationTask,
        comp: V7CalibrationComponent,
        step: int | None,
        *,
        opt_action: float | None = None,
    ) -> bool:
        """Settle horizon in optimizer action Lambda (when set) or steps; a zero-perturbation
        block that still has no measurable gate sensitivity keeps settling up to max bound."""
        min_a = max(0.0, float(self.cfg.settle_min_action))
        max_a = max(min_a, float(self.cfg.settle_max_action))
        if min_a > 0.0 and opt_action is not None:
            since_a = float(opt_action) - float(task.created_action)
            if since_a + 1e-12 < min_a:
                return False
            if since_a + 1e-12 >= max_a:
                return True
            return comp.sens_obs > 0 and abs(float(comp.sens_ema)) >= float(
                self.cfg.resist_sens_thresh
            )
        min_s = max(0, int(self.cfg.settle_min_steps))
        max_s = max(min_s, int(self.cfg.settle_max_steps))
        if min_s <= 0 or step is None:
            if comp.settle_rem > 0:
                comp.settle_rem -= 1
            return comp.settle_rem <= 0
        since = int(step) - int(task.created_step)
        if since < min_s:
            return False
        if since >= max_s:
            return True
        return comp.sens_obs > 0 and abs(float(comp.sens_ema)) >= float(self.cfg.resist_sens_thresh)

    def _tick_settling_and_pick(
        self, *, step: int | None = None, opt_action: float | None = None
    ) -> tuple[V7CalibrationTask | None, V7CalibrationComponent | None]:
        for task in self.tasks:
            if task.completed:
                continue
            for comp in task.components:
                if comp.status == "settling" and self._settle_finished(
                    task, comp, step, opt_action=opt_action
                ):
                    comp.status = "probing_down"

        for task in self.tasks:
            if task.completed:
                continue
            for comp in reversed(task.components):
                if comp.status in ("probing_down", "homing"):
                    return task, comp
        return None, None

    def _finalize_completed_tasks(self) -> list[dict[str, Any]]:
        completed: list[dict[str, Any]] = []
        for task in self.tasks:
            if not task.completed and all(
                c.status in ("resting_equilibrium", "excised") for c in task.components
            ):
                task.completed = True
                retained = sum(c.gate for c in task.components if c.status != "excised") / float(
                    max(1, task.total_subblocks)
                )
                completed.append(
                    {
                        "task_id": task.task_id,
                        "axis": task.axis,
                        "retained_ratio": retained,
                        "excised_count": sum(1 for c in task.components if c.status == "excised"),
                    }
                )
        return completed

    @staticmethod
    def _next_homing_gate(
        lo: float,
        hi: float,
        s_lo: float | None,
        s_hi: float | None,
    ) -> float:
        """Compute safeguarded secant (or midpoint fallback) inside `[lo, hi]`."""
        lo_c = _clamp01(lo)
        hi_c = _clamp01(hi)
        if hi_c <= lo_c:
            return lo_c
        if (
            s_lo is not None
            and s_hi is not None
            and float(s_lo) < 0.0 < float(s_hi)
            and (float(s_hi) - float(s_lo)) > 1e-12
        ):
            frac = (-float(s_lo)) / (float(s_hi) - float(s_lo))
            frac = max(0.25, min(0.75, frac))
            return _clamp01(lo_c + frac * (hi_c - lo_c))
        return _clamp01(0.5 * (lo_c + hi_c))

    @staticmethod
    def _finalize_homing_gate(
        lo: float,
        hi: float,
        s_lo: float | None,
        s_hi: float | None,
        fallback: float,
        tol: float,
    ) -> float:
        """Pick converged continuous equilibrium gate from bracket `[lo, hi]`."""
        lo_c = _clamp01(lo)
        hi_c = _clamp01(hi)
        if (
            hi_c > lo_c
            and s_lo is not None
            and s_hi is not None
            and float(s_lo) < 0.0 < float(s_hi)
            and (float(s_hi) - float(s_lo)) > 1e-12
        ):
            frac = max(0.0, min(1.0, (-float(s_lo)) / (float(s_hi) - float(s_lo))))
            g = _clamp01(lo_c + frac * (hi_c - lo_c))
        else:
            g = _clamp01(fallback)
        if 1.0 - g <= max(0.0, float(tol)):
            g = 1.0
        return round(g, 4)

    def _compute_rebound_delta(self, comp: V7CalibrationComponent) -> float:
        """Compute continuous rebound delta proportional to gradient load sensitivity."""
        if not bool(self.cfg.soft_rebound):
            return float(self.cfg.rebound_step)
        lo_s = max(0.0, float(self.cfg.rebound_min_step))
        hi_s = max(lo_s, float(self.cfg.rebound_max_step))
        if comp.sens_obs > 0 and comp.sens_ema < -float(self.cfg.resist_sens_thresh):
            raw = abs(float(comp.sens_ema)) * float(self.cfg.rebound_sens_gain)
            return min(hi_s, max(lo_s, raw))
        return min(hi_s, max(lo_s, 0.10))

    @staticmethod
    def _clear_bracket(comp: V7CalibrationComponent) -> None:
        comp.bracket_lo = None
        comp.bracket_hi = None
        comp.bracket_lo_sens = None
        comp.bracket_hi_sens = None
        comp.last_free_gate = None
        comp.last_free_sens = None

    @staticmethod
    def _lock_equilibrium(
        model: Any,
        task: V7CalibrationTask,
        comp: V7CalibrationComponent,
        *,
        gate: float,
        step: int,
        tol: float,
        base_loss: float | None = None,
        trial_loss: float | None = None,
    ) -> dict[str, Any]:
        idx_arg = None if comp.axis == "window" else comp.index
        g_clamped = _clamp01(gate)
        if 1.0 - g_clamped <= max(0.0, float(tol)):
            g_clamped = 1.0
        g_final = round(g_clamped, 4)
        model.set_homeostatic_gate_(comp.axis, idx_arg, g_final)
        comp.status = "resting_equilibrium"
        comp.gate = g_final
        comp.last_comfortable_gate = g_final
        V7HomeostasisController._clear_bracket(comp)
        return {
            "step": int(step),
            "task_id": task.task_id,
            "axis": comp.axis,
            "index": comp.index,
            "action": "hold_equilibrium",
            "gate": g_final,
            "sens_ema": round(float(comp.sens_ema), 6),
            "base_loss": None if base_loss is None else round(float(base_loss), 5),
            "trial_loss": None if trial_loss is None else round(float(trial_loss), 5),
        }

    def _step_probing_down(
        self,
        model: Any,
        target_task: V7CalibrationTask,
        target_comp: V7CalibrationComponent,
        *,
        step: int,
        eval_fn: Callable[[], float] | None,
        transitions: list[dict[str, Any]],
        excisions: list[dict[str, Any]],
    ) -> None:
        idx_arg = None if target_comp.axis == "window" else target_comp.index
        prev_g = float(target_comp.gate)
        tol = max(1e-4, float(self.cfg.min_gate_tol))
        grad_resisted = target_comp.sens_obs > 0 and target_comp.sens_ema < -float(
            self.cfg.resist_sens_thresh
        )
        if grad_resisted:
            if (
                target_comp.last_free_gate is not None
                and float(target_comp.last_free_gate) > prev_g + tol
            ):
                lo = _clamp01(prev_g)
                hi = _clamp01(float(target_comp.last_free_gate))
                s_lo = float(target_comp.sens_ema)
                s_hi = target_comp.last_free_sens
                cand_g = round(self._next_homing_gate(lo, hi, s_lo, s_hi), 4)
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
                target_comp.status = "homing"
                target_comp.bracket_lo = lo
                target_comp.bracket_hi = hi
                target_comp.bracket_lo_sens = s_lo
                target_comp.bracket_hi_sens = s_hi
                target_comp.gate = cand_g
                target_comp.last_comfortable_gate = max(
                    float(target_comp.last_comfortable_gate), cand_g
                )
                target_comp.sens_obs = 0
                target_comp.sens_ema = 0.0
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "home_refine",
                        "from_gate": prev_g,
                        "to_gate": cand_g,
                        "bracket": [round(lo, 4), round(hi, 4)],
                        "sens_ema": round(s_lo, 6),
                    }
                )
            else:
                transitions.append(
                    self._lock_equilibrium(
                        model, target_task, target_comp, gate=prev_g, step=step, tol=tol
                    )
                )
            return

        cand_g = _clamp01(max(0.0, prev_g - float(self.cfg.probe_step)))
        if cand_g < 1e-6:
            cand_g = 0.0
        eval_resisted = False
        base_loss: float | None = None
        trial_loss: float | None = None
        if eval_fn is not None:
            base_loss = float(eval_fn())
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
            trial_loss = float(eval_fn())
            eval_resisted = trial_loss > (base_loss + float(self.cfg.eval_resist_tol))
            if eval_resisted:
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, prev_g)
        else:
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)

        if eval_resisted:
            if prev_g - cand_g > tol and eval_fn is not None and base_loss is not None:
                mid_g = round(_clamp01(0.5 * (cand_g + prev_g)), 4)
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, mid_g)
                mid_trial = float(eval_fn())
                s_hi = float(target_comp.sens_ema) if target_comp.sens_obs > 0 else None
                if mid_trial <= base_loss + float(self.cfg.eval_resist_tol):
                    target_comp.status = "homing"
                    target_comp.bracket_lo = cand_g
                    target_comp.bracket_hi = prev_g
                    target_comp.bracket_lo_sens = None
                    target_comp.bracket_hi_sens = s_hi
                    target_comp.gate = mid_g
                    target_comp.last_comfortable_gate = mid_g
                    target_comp.sens_obs = 0
                    target_comp.sens_ema = 0.0
                    transitions.append(
                        {
                            "step": int(step),
                            "task_id": target_task.task_id,
                            "axis": target_comp.axis,
                            "index": target_comp.index,
                            "action": "home_refine",
                            "from_gate": prev_g,
                            "to_gate": mid_g,
                            "bracket": [round(cand_g, 4), round(prev_g, 4)],
                            "sens_ema": None if s_hi is None else round(s_hi, 6),
                        }
                    )
                    return
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, prev_g)
                if prev_g - mid_g <= tol:
                    transitions.append(
                        self._lock_equilibrium(
                            model,
                            target_task,
                            target_comp,
                            gate=prev_g,
                            step=step,
                            tol=tol,
                            base_loss=base_loss,
                            trial_loss=trial_loss,
                        )
                    )
                    return
                target_comp.status = "homing"
                target_comp.bracket_lo = mid_g
                target_comp.bracket_hi = prev_g
                target_comp.bracket_lo_sens = None
                target_comp.bracket_hi_sens = s_hi
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "home_refine",
                        "from_gate": prev_g,
                        "to_gate": prev_g,
                        "bracket": [round(mid_g, 4), round(prev_g, 4)],
                        "sens_ema": None if s_hi is None else round(s_hi, 6),
                    }
                )
                return

            transitions.append(
                self._lock_equilibrium(
                    model,
                    target_task,
                    target_comp,
                    gate=prev_g,
                    step=step,
                    tol=tol,
                    base_loss=base_loss,
                    trial_loss=trial_loss,
                )
            )
            return

        target_comp.last_free_gate = prev_g
        target_comp.last_free_sens = (
            float(target_comp.sens_ema) if target_comp.sens_obs > 0 else None
        )
        target_comp.gate = cand_g
        if cand_g > 0.0:
            sens_log = round(target_comp.sens_ema, 6)
            target_comp.last_comfortable_gate = cand_g
            target_comp.sens_obs = 0
            target_comp.sens_ema = 0.0
            transitions.append(
                {
                    "step": int(step),
                    "task_id": target_task.task_id,
                    "axis": target_comp.axis,
                    "index": target_comp.index,
                    "action": "step_down",
                    "from_gate": prev_g,
                    "to_gate": cand_g,
                    "sens_ema": sens_log,
                }
            )
        elif self._can_excise(model, target_comp):
            ev = self._apply_excision(model, target_comp)
            ev["task_id"] = target_task.task_id
            ev["axis"] = target_comp.axis
            self._clear_bracket(target_comp)
            excisions.append(ev)
        else:
            target_comp.status = "resting_equilibrium"
            target_comp.gate = target_comp.last_comfortable_gate
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, target_comp.gate)
            self._clear_bracket(target_comp)
            transitions.append(
                {
                    "step": int(step),
                    "task_id": target_task.task_id,
                    "axis": target_comp.axis,
                    "index": target_comp.index,
                    "action": "floor_hold",
                    "gate": target_comp.gate,
                }
            )

    def _step_homing(
        self,
        model: Any,
        target_task: V7CalibrationTask,
        target_comp: V7CalibrationComponent,
        *,
        step: int,
        eval_fn: Callable[[], float] | None,
        transitions: list[dict[str, Any]],
    ) -> None:
        idx_arg = None if target_comp.axis == "window" else target_comp.index
        prev_g = float(target_comp.gate)
        tol = max(1e-4, float(self.cfg.min_gate_tol))
        lo = float(target_comp.bracket_lo if target_comp.bracket_lo is not None else 0.0)
        hi = float(target_comp.bracket_hi if target_comp.bracket_hi is not None else 1.0)
        s_lo = target_comp.bracket_lo_sens
        s_hi = target_comp.bracket_hi_sens
        deadband = 0.5 * float(self.cfg.resist_sens_thresh)

        def _lock_with_eval(final_g: float) -> None:
            nonlocal eval_fn
            g_use = final_g
            base_l: float | None = None
            trial_l: float | None = None
            if eval_fn is not None and abs(g_use - prev_g) > 1e-6:
                base_l = float(eval_fn())
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, g_use)
                trial_l = float(eval_fn())
                if trial_l > base_l + float(self.cfg.eval_resist_tol):
                    g_use = round(_clamp01(prev_g), 4)
                    model.set_homeostatic_gate_(target_comp.axis, idx_arg, g_use)
            transitions.append(
                self._lock_equilibrium(
                    model,
                    target_task,
                    target_comp,
                    gate=g_use,
                    step=step,
                    tol=tol,
                    base_loss=base_l,
                    trial_loss=trial_l,
                )
            )

        in_deadband = (
            target_comp.sens_obs > 0
            and abs(float(target_comp.sens_ema)) <= deadband
            and lo < prev_g < hi
        )
        if in_deadband:
            transitions.append(
                self._lock_equilibrium(
                    model, target_task, target_comp, gate=prev_g, step=step, tol=tol
                )
            )
            return
        if hi - lo <= tol:
            final_g = self._finalize_homing_gate(lo, hi, s_lo, s_hi, prev_g, tol)
            _lock_with_eval(final_g)
            return

        grad_resisted = target_comp.sens_obs > 0 and target_comp.sens_ema < -float(
            self.cfg.resist_sens_thresh
        )
        if grad_resisted:
            lo = max(lo, prev_g)
            s_lo = float(target_comp.sens_ema)
            if hi - lo <= tol:
                final_g = self._finalize_homing_gate(lo, hi, s_lo, s_hi, prev_g, tol)
                _lock_with_eval(final_g)
                return
            cand_g = round(self._next_homing_gate(lo, hi, s_lo, s_hi), 4)
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
            target_comp.bracket_lo = lo
            target_comp.bracket_lo_sens = s_lo
            target_comp.gate = cand_g
            target_comp.last_comfortable_gate = max(
                float(target_comp.last_comfortable_gate), cand_g
            )
            target_comp.sens_obs = 0
            target_comp.sens_ema = 0.0
            transitions.append(
                {
                    "step": int(step),
                    "task_id": target_task.task_id,
                    "axis": target_comp.axis,
                    "index": target_comp.index,
                    "action": "home_refine",
                    "from_gate": prev_g,
                    "to_gate": cand_g,
                    "bracket": [round(lo, 4), round(hi, 4)],
                    "sens_ema": round(s_lo, 6),
                }
            )
            return

        if prev_g < hi - 1e-6:
            hi = prev_g
            if target_comp.sens_obs > 0:
                s_hi = float(target_comp.sens_ema)
        elif target_comp.sens_obs > 0 and abs(prev_g - hi) <= 1e-6:
            s_hi = float(target_comp.sens_ema)

        if hi - lo <= tol:
            final_g = self._finalize_homing_gate(lo, hi, s_lo, s_hi, prev_g, tol)
            _lock_with_eval(final_g)
            return

        cand_g = round(self._next_homing_gate(lo, hi, s_lo, s_hi), 4)
        if eval_fn is not None:
            base_loss = float(eval_fn())
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
            trial_loss = float(eval_fn())
            if trial_loss > base_loss + float(self.cfg.eval_resist_tol):
                model.set_homeostatic_gate_(target_comp.axis, idx_arg, prev_g)
                lo = max(lo, cand_g)
                s_lo = None
                if hi - lo <= tol:
                    transitions.append(
                        self._lock_equilibrium(
                            model,
                            target_task,
                            target_comp,
                            gate=prev_g,
                            step=step,
                            tol=tol,
                            base_loss=base_loss,
                            trial_loss=trial_loss,
                        )
                    )
                    return
                target_comp.bracket_lo = lo
                target_comp.bracket_hi = hi
                target_comp.bracket_lo_sens = None
                target_comp.bracket_hi_sens = s_hi
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "home_refine",
                        "from_gate": prev_g,
                        "to_gate": prev_g,
                        "bracket": [round(lo, 4), round(hi, 4)],
                        "sens_ema": None if s_hi is None else round(s_hi, 6),
                    }
                )
                return

        model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
        target_comp.bracket_hi = hi
        target_comp.bracket_hi_sens = s_hi
        target_comp.gate = cand_g
        target_comp.last_comfortable_gate = cand_g
        target_comp.sens_obs = 0
        target_comp.sens_ema = 0.0
        transitions.append(
            {
                "step": int(step),
                "task_id": target_task.task_id,
                "axis": target_comp.axis,
                "index": target_comp.index,
                "action": "home_refine",
                "from_gate": prev_g,
                "to_gate": cand_g,
                "bracket": [round(lo, 4), round(hi, 4)],
                "sens_ema": None if s_hi is None else round(s_hi, 6),
            }
        )

    def step_training_calibration(
        self,
        model: Any,
        *,
        step: int,
        eval_fn: Callable[[], float] | None = None,
        opt_action: float | None = None,
    ) -> dict[str, Any]:
        """Advance homeostatic calibration using endogenous `dL/dg_k` (and optional eval safety check)."""
        target_task, target_comp = self._tick_settling_and_pick(
            step=int(step), opt_action=opt_action
        )
        transitions: list[dict[str, Any]] = []
        excisions: list[dict[str, Any]] = []

        if target_task is not None and target_comp is not None:
            if target_comp.status == "homing":
                self._step_homing(
                    model,
                    target_task,
                    target_comp,
                    step=step,
                    eval_fn=eval_fn,
                    transitions=transitions,
                )
            else:
                self._step_probing_down(
                    model,
                    target_task,
                    target_comp,
                    step=step,
                    eval_fn=eval_fn,
                    transitions=transitions,
                    excisions=excisions,
                )

        completed_tasks = self._finalize_completed_tasks()
        return {
            "step": int(step),
            "transitions": transitions,
            "excisions": excisions,
            "completed_tasks": completed_tasks,
            "active_calibration": self.has_active_calibration(),
            "has_resting_reserve": self.has_resting_capacity(),
        }

    def step_online_paired_spsa(
        self,
        model: Any,
        *,
        surprise: float,
        is_low_risk_or_idle: bool,
        step: int,
    ) -> dict[str, Any]:
        """Deployed living-entity calibration using 4-event ABBA paired perturbation `(+,-,-,+)`.

        Cancels constant offset and linear non-stationary drift `S(t) = a + c*t + beta*g`
        with zero `.backward()` passes and zero static validation dataset.
        """
        transitions: list[dict[str, Any]] = []
        excisions: list[dict[str, Any]] = []
        s_val = float(surprise)

        # Continue an in-flight ABBA measurement (abort safely if risk/load escalates mid-cycle)
        if self._spsa_comp is not None and self._spsa_stage > 0:
            comp = self._spsa_comp
            idx_arg = None if comp.axis == "window" else comp.index
            if not is_low_risk_or_idle:
                model.set_homeostatic_gate_(comp.axis, idx_arg, self._spsa_base_g)
                self._spsa_stage = 0
                self._spsa_surprises.clear()
                self._spsa_comp = None
                return {
                    "step": int(step),
                    "spsa_stage": 0,
                    "aborted_high_risk": True,
                    "transitions": [],
                    "excisions": [],
                    "completed_tasks": [],
                }
            self._spsa_surprises.append(s_val)

            if self._spsa_stage == 1:
                # Just measured S0 at hi_g; move to lo_g (-eta)
                model.set_homeostatic_gate_(comp.axis, idx_arg, self._spsa_lo_g)
                self._spsa_stage = 2
                return {
                    "step": int(step),
                    "spsa_stage": 2,
                    "transitions": [],
                    "excisions": [],
                    "completed_tasks": [],
                }
            if self._spsa_stage == 2:
                # Just measured S1 at lo_g; stay at lo_g for second half of ABBA
                model.set_homeostatic_gate_(comp.axis, idx_arg, self._spsa_lo_g)
                self._spsa_stage = 3
                return {
                    "step": int(step),
                    "spsa_stage": 3,
                    "transitions": [],
                    "excisions": [],
                    "completed_tasks": [],
                }
            if self._spsa_stage == 3:
                # Just measured S2 at lo_g; move to hi_g (+eta)
                model.set_homeostatic_gate_(comp.axis, idx_arg, self._spsa_hi_g)
                self._spsa_stage = 4
                return {
                    "step": int(step),
                    "spsa_stage": 4,
                    "transitions": [],
                    "excisions": [],
                    "completed_tasks": [],
                }

            # Stage 4 complete: S0(hi), S1(lo), S2(lo), S3(hi)
            s0, s1, s2, s3 = self._spsa_surprises[:4]
            dg = max(1e-6, self._spsa_hi_g - self._spsa_lo_g)
            # Linear drift cancels identically: (s0 - s1) + (s3 - s2) == 2 * beta * dg
            beta_hat = ((s0 - s1) + (s3 - s2)) / (2.0 * dg)
            model.set_homeostatic_gate_(comp.axis, idx_arg, self._spsa_base_g)

            comp.sens_ema = (
                beta_hat
                if comp.sens_obs == 0
                else (
                    self.cfg.sens_ema_beta * comp.sens_ema
                    + (1.0 - self.cfg.sens_ema_beta) * beta_hat
                )
            )
            comp.sens_obs += 1
            self._spsa_stage = 0
            self._spsa_surprises.clear()
            self._spsa_comp = None

            prev_g = float(comp.gate)
            req_cycles = max(1, int(self.cfg.min_spsa_cycles))
            if comp.sens_obs < req_cycles:
                return {
                    "step": int(step),
                    "spsa_stage": 0,
                    "beta_hat": round(beta_hat, 6),
                    "cycles_collected": comp.sens_obs,
                    "cycles_required": req_cycles,
                    "transitions": [],
                    "excisions": [],
                    "completed_tasks": [],
                }
            if comp.sens_ema < -float(self.cfg.resist_sens_thresh):
                if comp.status == "probing_down":
                    comp.status = "resting_equilibrium"
                    comp.last_comfortable_gate = prev_g
                    transitions.append(
                        {
                            "step": int(step),
                            "axis": comp.axis,
                            "index": comp.index,
                            "action": "spsa_hold_equilibrium",
                            "gate": prev_g,
                            "beta_hat": round(beta_hat, 6),
                        }
                    )
                elif (
                    comp.status == "resting_equilibrium"
                    and prev_g < 1.0
                    and comp.sens_ema < -float(self.cfg.rebound_sens_thresh)
                ):
                    new_g = _clamp01(prev_g + self._compute_rebound_delta(comp))
                    if 1.0 - new_g <= max(0.0, float(self.cfg.min_gate_tol)):
                        new_g = 1.0
                    new_g = round(new_g, 4)
                    comp.gate = new_g
                    comp.last_comfortable_gate = new_g
                    comp.sens_obs = 0
                    comp.sens_ema = 0.0
                    model.set_homeostatic_gate_(comp.axis, idx_arg, new_g)
                    transitions.append(
                        {
                            "step": int(step),
                            "axis": comp.axis,
                            "index": comp.index,
                            "action": "spsa_rebound",
                            "from_gate": prev_g,
                            "to_gate": new_g,
                            "beta_hat": round(beta_hat, 6),
                        }
                    )
            elif comp.status == "probing_down":
                cand_g = _clamp01(max(0.0, prev_g - float(self.cfg.probe_step)))
                if cand_g < 1e-6:
                    cand_g = 0.0
                model.set_homeostatic_gate_(comp.axis, idx_arg, cand_g)
                comp.gate = cand_g
                if cand_g > 0.0:
                    comp.last_comfortable_gate = cand_g
                    comp.sens_obs = 0
                    comp.sens_ema = 0.0
                    transitions.append(
                        {
                            "step": int(step),
                            "axis": comp.axis,
                            "index": comp.index,
                            "action": "spsa_step_down",
                            "from_gate": prev_g,
                            "to_gate": cand_g,
                            "beta_hat": round(beta_hat, 6),
                        }
                    )
                elif self._can_excise(model, comp):
                    ev = self._apply_excision(model, comp)
                    ev["axis"] = comp.axis
                    excisions.append(ev)
                else:
                    comp.status = "resting_equilibrium"
                    comp.gate = comp.last_comfortable_gate
                    model.set_homeostatic_gate_(comp.axis, idx_arg, comp.gate)
            return {
                "step": int(step),
                "spsa_stage": 0,
                "beta_hat": round(beta_hat, 6),
                "transitions": transitions,
                "excisions": excisions,
                "completed_tasks": self._finalize_completed_tasks(),
            }

        # Only initiate a new ABBA perturbation cycle when idle/low-risk
        if not is_low_risk_or_idle:
            return {
                "step": int(step),
                "spsa_stage": 0,
                "skipped_high_risk": True,
                "transitions": [],
                "excisions": [],
                "completed_tasks": [],
            }

        _, target_comp = self._tick_settling_and_pick()
        if target_comp is None:
            for t in self.tasks:
                for c in t.components:
                    if c.status == "resting_equilibrium" and 0.0 < c.gate < 1.0:
                        target_comp = c
                        break
                if target_comp is not None:
                    break

        if target_comp is not None:
            eta = float(self.cfg.spsa_eta)
            g0 = float(target_comp.gate)
            hi_g = _clamp01(g0 + eta)
            lo_g = _clamp01(hi_g - 2.0 * eta)
            if hi_g - lo_g < 1e-4:
                hi_g = _clamp01(lo_g + 2.0 * eta)
            self._spsa_comp = target_comp
            self._spsa_base_g = g0
            self._spsa_hi_g = hi_g
            self._spsa_lo_g = lo_g
            self._spsa_stage = 1
            self._spsa_surprises = []
            idx_arg = None if target_comp.axis == "window" else target_comp.index
            model.set_homeostatic_gate_(target_comp.axis, idx_arg, hi_g)

        return {
            "step": int(step),
            "spsa_stage": self._spsa_stage,
            "transitions": [],
            "excisions": [],
            "completed_tasks": [],
        }

    def try_rebound_resting_(
        self,
        model: Any,
        *,
        axis: str | None = None,
        force_pressure: bool = False,
        step: int = 0,
    ) -> dict[str, Any]:
        """Wake resting equilibrium capacity toward 1.0 using continuous demand-scaled steps."""
        for task in self.tasks:
            if axis is not None and task.axis != axis:
                continue
            for comp in task.components:
                if comp.status == "resting_equilibrium" and comp.gate < 1.0:
                    should_wake = bool(force_pressure) or (
                        comp.sens_obs > 0 and comp.sens_ema < -float(self.cfg.rebound_sens_thresh)
                    )
                    if not should_wake:
                        continue
                    old_g = float(comp.gate)
                    new_g = _clamp01(old_g + self._compute_rebound_delta(comp))
                    if 1.0 - new_g <= max(0.0, float(self.cfg.min_gate_tol)):
                        new_g = 1.0
                    new_g = round(new_g, 4)
                    if new_g > old_g + 1e-6:
                        idx_arg = None if comp.axis == "window" else comp.index
                        model.set_homeostatic_gate_(comp.axis, idx_arg, new_g)
                        comp.gate = new_g
                        comp.last_comfortable_gate = new_g
                        comp.sens_obs = 0
                        comp.sens_ema = 0.0
                        return {
                            "rebounded": True,
                            "step": int(step),
                            "task_id": task.task_id,
                            "axis": comp.axis,
                            "index": comp.index,
                            "from_gate": old_g,
                            "to_gate": new_g,
                        }
        return {"rebounded": False, "step": int(step)}

    def state_dict(self) -> dict[str, Any]:
        """Serialize calibration tasks & controller cursors for checkpoint resume."""
        return {
            "next_task_id": int(self._next_task_id),
            "last_eval_baseline": self._last_eval_baseline,
            "tasks": [
                {
                    "task_id": int(t.task_id),
                    "axis": str(t.axis),
                    "total_subblocks": int(t.total_subblocks),
                    "created_step": int(t.created_step),
                    "created_action": float(t.created_action),
                    "pre_growth_val": float(t.pre_growth_val),
                    "completed": bool(t.completed),
                    "components": [
                        {
                            "axis": str(c.axis),
                            "index": int(c.index),
                            "gate": float(c.gate),
                            "status": str(c.status),
                            "settle_rem": int(c.settle_rem),
                            "last_comfortable_gate": float(c.last_comfortable_gate),
                            "base_cap": int(c.base_cap),
                            "sens_ema": float(c.sens_ema),
                            "sens_obs": int(c.sens_obs),
                            "bracket_lo": c.bracket_lo,
                            "bracket_hi": c.bracket_hi,
                            "bracket_lo_sens": c.bracket_lo_sens,
                            "bracket_hi_sens": c.bracket_hi_sens,
                            "last_free_gate": c.last_free_gate,
                            "last_free_sens": c.last_free_sens,
                        }
                        for c in t.components
                    ],
                }
                for t in self.tasks
            ],
        }

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        """Restore calibration tasks & cursors saved by `state_dict`."""

        def _opt_float(v: Any) -> float | None:
            return None if v is None else float(v)

        self._next_task_id = int(sd.get("next_task_id", 1))
        leb = sd.get("last_eval_baseline")
        self._last_eval_baseline = None if leb is None else float(leb)
        restored: list[V7CalibrationTask] = []
        for tsd in sd.get("tasks", []):
            comps = [
                V7CalibrationComponent(
                    axis=str(csd["axis"]),
                    index=int(csd["index"]),
                    gate=float(csd.get("gate", 1.0)),
                    status=str(csd.get("status", "settling")),
                    settle_rem=int(csd.get("settle_rem", 0)),
                    last_comfortable_gate=float(csd.get("last_comfortable_gate", 1.0)),
                    base_cap=int(csd.get("base_cap", 0)),
                    sens_ema=float(csd.get("sens_ema", 0.0)),
                    sens_obs=int(csd.get("sens_obs", 0)),
                    bracket_lo=_opt_float(csd.get("bracket_lo")),
                    bracket_hi=_opt_float(csd.get("bracket_hi")),
                    bracket_lo_sens=_opt_float(csd.get("bracket_lo_sens")),
                    bracket_hi_sens=_opt_float(csd.get("bracket_hi_sens")),
                    last_free_gate=_opt_float(csd.get("last_free_gate")),
                    last_free_sens=_opt_float(csd.get("last_free_sens")),
                )
                for csd in tsd.get("components", [])
            ]
            restored.append(
                V7CalibrationTask(
                    task_id=int(tsd["task_id"]),
                    axis=str(tsd["axis"]),
                    total_subblocks=int(tsd.get("total_subblocks", len(comps))),
                    components=comps,
                    created_step=int(tsd.get("created_step", 0)),
                    created_action=float(tsd.get("created_action", 0.0)),
                    pre_growth_val=float(tsd.get("pre_growth_val", 0.0)),
                    completed=bool(tsd.get("completed", False)),
                )
            )
        self.tasks = restored
        self._spsa_comp = None
        self._spsa_stage = 0
        self._spsa_surprises = []
