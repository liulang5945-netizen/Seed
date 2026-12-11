"""Endogenous continuous homeostatic gates (`g in [0, 1]`) and dual-mode calibration (Taiji v7).

Unifies training-time autograd sensitivity (`dL/dg_k` at zero extra forward cost) and
deployed living-entity online paired ABBA SPSA (`(+eta, -eta, -eta, +eta)`, cancelling linear
drift over non-stationary streams without requiring static validation batches or `.backward()`).
"""

from __future__ import annotations

from collections.abc import Callable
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
        """Emit differentiable non-parameter leaf tensor when autograd is enabled."""
        if not torch.is_grad_enabled() or float(eff_val) <= 0.0:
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
        if all(float(g) == 1.0 for g in eff_head_gates) and not torch.is_grad_enabled():
            return None
        if not torch.is_grad_enabled():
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
    probe_step: float = 0.25
    rebound_step: float = 0.25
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
    status: str = "settling"  # settling | probing_down | resting_equilibrium | excised
    settle_rem: int = 4
    last_comfortable_gate: float = 1.0
    base_cap: int = 0
    sens_ema: float = 0.0
    sens_obs: int = 0


@dataclass
class V7CalibrationTask:
    """Groups components created by one macro growth event."""

    task_id: int
    axis: str
    total_subblocks: int
    components: list[V7CalibrationComponent] = field(default_factory=list)
    created_step: int = 0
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
            not t.completed and any(c.status in ("settling", "probing_down") for c in t.components)
            for t in self.tasks
        )

    def has_resting_capacity(self) -> bool:
        return any(
            c.status == "resting_equilibrium" and 0.0 < c.gate < 1.0
            for t in self.tasks
            for c in t.components
        )

    def _active_window_comp(self) -> V7CalibrationComponent | None:
        for t in self.tasks:
            for c in t.components:
                if c.axis == "window" and c.status in (
                    "settling",
                    "probing_down",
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
    ) -> V7CalibrationTask | None:
        events = list(applied_event.get("events", []))
        if not events:
            return None
        comps: list[V7CalibrationComponent] = []
        settle = max(0, int(self.cfg.settle_steps))
        step_mode = int(self.cfg.settle_min_steps) > 0
        init_status = "probing_down" if (settle == 0 and not step_mode) else "settling"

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
        self, task: V7CalibrationTask, comp: V7CalibrationComponent, step: int | None
    ) -> bool:
        """Settle horizon in optimizer steps; a zero-perturbation block that still has no
        measurable gate sensitivity keeps settling up to `settle_max_steps`."""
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
        self, *, step: int | None = None
    ) -> tuple[V7CalibrationTask | None, V7CalibrationComponent | None]:
        for task in self.tasks:
            if task.completed:
                continue
            for comp in task.components:
                if comp.status == "settling" and self._settle_finished(task, comp, step):
                    comp.status = "probing_down"

        for task in self.tasks:
            if task.completed:
                continue
            for comp in reversed(task.components):
                if comp.status == "probing_down":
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

    def step_training_calibration(
        self,
        model: Any,
        *,
        step: int,
        eval_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        """Advance homeostatic calibration using endogenous `dL/dg_k` (and optional eval safety check)."""
        target_task, target_comp = self._tick_settling_and_pick(step=int(step))
        transitions: list[dict[str, Any]] = []
        excisions: list[dict[str, Any]] = []

        if target_task is not None and target_comp is not None:
            idx_arg = None if target_comp.axis == "window" else target_comp.index
            prev_g = float(target_comp.gate)

            # Check endogenous negative sensitivity (`dL/dg < -thresh` => load-bearing!)
            grad_resisted = target_comp.sens_obs > 0 and target_comp.sens_ema < -float(
                self.cfg.resist_sens_thresh
            )
            eval_resisted = False
            trial_loss: float | None = None
            base_loss: float | None = None

            if not grad_resisted:
                cand_g = _clamp01(max(0.0, prev_g - float(self.cfg.probe_step)))
                if cand_g < 1e-6:
                    cand_g = 0.0
                if eval_fn is not None:
                    base_loss = float(eval_fn())
                    model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)
                    trial_loss = float(eval_fn())
                    eval_resisted = trial_loss > (base_loss + float(self.cfg.eval_resist_tol))
                    if eval_resisted:
                        model.set_homeostatic_gate_(target_comp.axis, idx_arg, prev_g)
                else:
                    model.set_homeostatic_gate_(target_comp.axis, idx_arg, cand_g)

                if not eval_resisted:
                    target_comp.gate = cand_g
                    if cand_g > 0.0:
                        target_comp.last_comfortable_gate = cand_g
                        transitions.append(
                            {
                                "step": int(step),
                                "task_id": target_task.task_id,
                                "axis": target_comp.axis,
                                "index": target_comp.index,
                                "action": "step_down",
                                "from_gate": prev_g,
                                "to_gate": cand_g,
                                "sens_ema": round(target_comp.sens_ema, 6),
                            }
                        )
                    elif self._can_excise(model, target_comp):
                        ev = self._apply_excision(model, target_comp)
                        ev["task_id"] = target_task.task_id
                        ev["axis"] = target_comp.axis
                        excisions.append(ev)
                    else:
                        target_comp.status = "resting_equilibrium"
                        target_comp.gate = target_comp.last_comfortable_gate
                        model.set_homeostatic_gate_(target_comp.axis, idx_arg, target_comp.gate)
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

            if grad_resisted or eval_resisted:
                target_comp.status = "resting_equilibrium"
                target_comp.last_comfortable_gate = prev_g
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "hold_equilibrium",
                        "gate": prev_g,
                        "sens_ema": round(target_comp.sens_ema, 6),
                        "base_loss": None if base_loss is None else round(base_loss, 5),
                        "trial_loss": None if trial_loss is None else round(trial_loss, 5),
                    }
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
                    new_g = _clamp01(prev_g + float(self.cfg.rebound_step))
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
        """Wake resting equilibrium capacity (`0.5 -> 0.75 -> 1.0`) on demand or sensitivity spike."""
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
                    new_g = _clamp01(old_g + float(self.cfg.rebound_step))
                    if new_g > old_g + 1e-6:
                        idx_arg = None if comp.axis == "window" else comp.index
                        model.set_homeostatic_gate_(comp.axis, idx_arg, new_g)
                        comp.gate = new_g
                        comp.last_comfortable_gate = new_g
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
