"""Decoupled continuous homeostatic self-calibration (`g in [0, 1]`) for Taiji v6.

Self-calibration operates independently of equal-standing quality pruning:
  - Newly grown macro capacities (`bus_dim` aligned blocks, `serial_stage`, `expr_layer`,
    `evidence_head`, and `window` horizon tail) enter a brief settling period at `g = 1.0`.
  - After settling, the controller smoothly probes each component downward (`1.0 -> 0.75 -> ...`).
  - If an online joint eval detects load-bearing resistance (`loss > baseline + resist_tol`),
    the component immediately stops descending and remains in a **resting equilibrium** (`g in (0, 1]`,
    e.g., `g = 0.5`), preserving live memory and newly learned knowledge without rollback.
  - If a component hits zero resistance all the way to `g = 0.0`, ONLY that redundant sub-block is
    physically excised at exact zero perturbation while leaving the rest of the living graph intact.
  - Subsequent capacity pressure wakes resting equilibrium reserve (`0.5 -> 0.75 -> 1.0`) before
    spawning brand-new parameters, and observed retention rates adapt future growth strides.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from taiji.event_graph_v6 import TaijiEventGraphV6

__all__ = [
    "V6SelfCalibrationConfig",
    "V6CalibrationComponent",
    "V6CalibrationTask",
    "V6SelfCalibrationController",
]


@dataclass(frozen=True)
class V6SelfCalibrationConfig:
    """Configuration for continuous homeostatic self-calibration after macro growth."""

    settle_evals: int = 4
    probe_step: float = 0.25
    resist_tol: float = 5e-4
    rebound_step: float = 0.25
    cross_event_weight: float = 0.15
    min_bus_blocks: int = 4
    min_serial_stages: int = 1
    min_expr_layers: int = 1
    min_evidence_heads: int = 1
    min_wb_cap: int = 32


@dataclass
class V6CalibrationComponent:
    """Tracks continuous equilibrium gate and lifecycle for one grown structural sub-unit."""

    axis: str
    index: int
    gate: float = 1.0
    status: str = "settling"  # settling | probing_down | resting_equilibrium | excised
    settle_rem: int = 4
    last_comfortable_gate: float = 1.0
    base_cap: int = 0  # used by `window` to hold `before_cap`


@dataclass
class V6CalibrationTask:
    """Groups components created by one macro growth event."""

    task_id: int
    axis: str
    total_subblocks: int
    components: list[V6CalibrationComponent] = field(default_factory=list)
    created_step: int = 0
    pre_growth_val: float = 0.0
    completed: bool = False


class V6SelfCalibrationController:
    """Manages continuous `g in [0, 1]` equilibrium calibration, partial excision & reserve rebound."""

    def __init__(self, cfg: V6SelfCalibrationConfig | None = None) -> None:
        self.cfg = cfg or V6SelfCalibrationConfig()
        self.tasks: list[V6CalibrationTask] = []
        self._next_task_id: int = 1
        self._last_baseline_loss: float | None = None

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

    def _active_component_for_window(self) -> V6CalibrationComponent | None:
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
        model: TaijiEventGraphV6,
        axis: str,
        applied_event: dict[str, Any],
        *,
        step: int,
        pre_growth_val: float,
    ) -> V6CalibrationTask | None:
        """Create self-calibration tracking task for newly grown macro structural capacity."""
        events = list(applied_event.get("events", []))
        if not events:
            return None
        comps: list[V6CalibrationComponent] = []
        settle = max(0, int(self.cfg.settle_evals))
        init_status = "probing_down" if settle == 0 else "settling"

        if axis == "bus_dim":
            ev = events[0]
            b_old = int(ev.get("before_blocks", 0))
            b_new = int(ev.get("after_blocks", 0))
            for b_idx in range(b_old, b_new):
                model.set_homeostatic_gate_("bus_dim", b_idx, 1.0)
                comps.append(
                    V6CalibrationComponent(
                        axis="bus_dim",
                        index=b_idx,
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
                        V6CalibrationComponent(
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
                # Supersede any prior window-tail component if a second expansion occurred
                prev_win = self._active_component_for_window()
                if prev_win is not None:
                    prev_win.status = "resting_equilibrium" if prev_win.gate > 0.0 else "excised"
                    prev_win.gate = 1.0
                model.set_homeostatic_gate_("window", None, 1.0)
                comps.append(
                    V6CalibrationComponent(
                        axis="window",
                        index=before_cap,
                        gate=1.0,
                        status=init_status,
                        settle_rem=settle,
                        last_comfortable_gate=1.0,
                        base_cap=before_cap,
                    )
                )

        if not comps:
            return None

        task = V6CalibrationTask(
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

    def _shift_indices_after_removal(self, axis: str, removed_idx: int) -> None:
        if axis not in ("bus_dim", "serial_stage", "expr_layer", "evidence_head"):
            return
        for t in self.tasks:
            for c in t.components:
                if c.axis == axis and c.status != "excised" and c.index > removed_idx:
                    c.index -= 1

    def _can_excise(self, model: TaijiEventGraphV6, comp: V6CalibrationComponent) -> bool:
        if comp.axis == "bus_dim":
            n_blocks = len(model.bus_block_gates)
            return n_blocks > max(1, int(self.cfg.min_bus_blocks)) and 0 <= comp.index < n_blocks
        if comp.axis == "serial_stage":
            n = len(model.serial_stages)
            return n > max(1, int(self.cfg.min_serial_stages)) and 0 <= comp.index < n
        if comp.axis == "expr_layer":
            n = len(model.expr_layers)
            return n > max(1, int(self.cfg.min_expr_layers)) and 0 <= comp.index < n
        if comp.axis == "evidence_head":
            n = len(model.K_heads)
            return n > max(1, int(self.cfg.min_evidence_heads)) and 0 <= comp.index < n
        if comp.axis == "window":
            tgt = max(int(self.cfg.min_wb_cap), int(comp.base_cap))
            return model.cfg.work_buffer_cap > tgt
        return False

    def _apply_excision(
        self, model: TaijiEventGraphV6, comp: V6CalibrationComponent
    ) -> dict[str, Any]:
        if comp.axis == "bus_dim":
            rm_idx = comp.index
            ev = model.prune_bus_blocks_exact_(
                [rm_idx], min_blocks=max(1, int(self.cfg.min_bus_blocks))
            )
            if ev.get("dropped_blocks"):
                comp.status = "excised"
                comp.gate = 0.0
                self._shift_indices_after_removal("bus_dim", rm_idx)
            else:
                comp.status = "resting_equilibrium"
                comp.gate = comp.last_comfortable_gate
                model.set_homeostatic_gate_("bus_dim", comp.index, comp.gate)
            return ev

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
            return ev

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
            return ev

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
            return ev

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
            return ev

        return {"op": "none", "removed": False}

    def step_calibration(
        self,
        model: TaijiEventGraphV6,
        eval_fn: Callable[[], float],
        *,
        step: int,
    ) -> dict[str, Any]:
        """Advance settling and probe one ready component downward without rolling back the graph."""
        # 1. Tick settling timers on active tasks
        for task in self.tasks:
            if task.completed:
                continue
            for comp in task.components:
                if comp.status == "settling":
                    if comp.settle_rem > 0:
                        comp.settle_rem -= 1
                    if comp.settle_rem <= 0:
                        comp.status = "probing_down"

        # 2. Pick next probing component (oldest active task first)
        target_task: V6CalibrationTask | None = None
        target_comp: V6CalibrationComponent | None = None
        for task in self.tasks:
            if task.completed:
                continue
            for comp in task.components:
                if comp.status == "probing_down":
                    target_task = task
                    target_comp = comp
                    break
            if target_comp is not None:
                break

        excisions: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        completed_tasks: list[dict[str, Any]] = []

        if target_task is not None and target_comp is not None:
            baseline = float(eval_fn())
            self._last_baseline_loss = baseline
            cur_g = float(target_comp.gate)
            trial_g = max(0.0, round(cur_g - float(self.cfg.probe_step), 6))
            gate_idx = None if target_comp.axis == "window" else target_comp.index
            model.set_homeostatic_gate_(target_comp.axis, gate_idx, trial_g)
            trial_loss = float(eval_fn())

            if trial_loss > baseline + float(self.cfg.resist_tol):
                # Load-bearing resistance! Hold equilibrium at `cur_g` (e.g. 0.5)
                restored_g = max(cur_g, 0.25) if trial_g <= 0.0 else cur_g
                model.set_homeostatic_gate_(target_comp.axis, gate_idx, restored_g)
                target_comp.gate = restored_g
                target_comp.last_comfortable_gate = restored_g
                target_comp.status = "resting_equilibrium"
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "hold_equilibrium",
                        "gate": round(restored_g, 4),
                        "baseline_loss": round(baseline, 5),
                        "trial_loss": round(trial_loss, 5),
                    }
                )
            elif trial_g <= 0.0:
                # Reached g = 0.0 with zero load resistance -> physical excision (if above floor)
                if self._can_excise(model, target_comp):
                    ev = self._apply_excision(model, target_comp)
                    ev["task_id"] = target_task.task_id
                    ev["axis"] = target_comp.axis
                    ev["step"] = int(step)
                    excisions.append(ev)
                    transitions.append(
                        {
                            "step": int(step),
                            "task_id": target_task.task_id,
                            "axis": target_comp.axis,
                            "index": target_comp.index,
                            "action": "excise",
                            "gate": 0.0,
                            "baseline_loss": round(baseline, 5),
                            "trial_loss": round(trial_loss, 5),
                        }
                    )
                else:
                    # Floor reached: hold minimal comfortable gate instead of deleting core skeleton
                    hold_g = max(cur_g, float(self.cfg.probe_step))
                    model.set_homeostatic_gate_(target_comp.axis, gate_idx, hold_g)
                    target_comp.gate = hold_g
                    target_comp.last_comfortable_gate = hold_g
                    target_comp.status = "resting_equilibrium"
                    transitions.append(
                        {
                            "step": int(step),
                            "task_id": target_task.task_id,
                            "axis": target_comp.axis,
                            "index": target_comp.index,
                            "action": "floor_hold",
                            "gate": round(hold_g, 4),
                            "baseline_loss": round(baseline, 5),
                            "trial_loss": round(trial_loss, 5),
                        }
                    )
            else:
                target_comp.gate = trial_g
                target_comp.last_comfortable_gate = trial_g
                transitions.append(
                    {
                        "step": int(step),
                        "task_id": target_task.task_id,
                        "axis": target_comp.axis,
                        "index": target_comp.index,
                        "action": "step_down",
                        "gate": round(trial_g, 4),
                        "baseline_loss": round(baseline, 5),
                        "trial_loss": round(trial_loss, 5),
                    }
                )

        # 3. Check for newly completed calibration tasks & compute retained capacity ratio
        for task in self.tasks:
            if task.completed:
                continue
            if all(c.status in ("resting_equilibrium", "excised") for c in task.components):
                task.completed = True
                kept_mass = sum(c.gate for c in task.components if c.status != "excised")
                retained_ratio = kept_mass / float(max(1, task.total_subblocks))
                completed_tasks.append(
                    {
                        "step": int(step),
                        "task_id": task.task_id,
                        "axis": task.axis,
                        "total_subblocks": task.total_subblocks,
                        "excised_count": sum(1 for c in task.components if c.status == "excised"),
                        "retained_ratio": round(retained_ratio, 4),
                    }
                )

        return {
            "step": int(step),
            "active_calibration": self.has_active_calibration(),
            "transitions": transitions,
            "excisions": excisions,
            "completed_tasks": completed_tasks,
        }

    def try_rebound_resting_(
        self,
        model: TaijiEventGraphV6,
        *,
        step: int,
        prefer_axis: str | None = None,
    ) -> dict[str, Any]:
        """Wake partially active equilibrium gates (`0 < g < 1`) toward `1.0` before growing new weights."""
        candidates: list[V6CalibrationComponent] = []
        for task in self.tasks:
            for comp in task.components:
                if comp.status == "resting_equilibrium" and 0.0 < comp.gate < 1.0:
                    candidates.append(comp)
        if not candidates:
            return {"rebounded": False, "changes": []}

        if prefer_axis is not None:
            pref = [c for c in candidates if c.axis == prefer_axis]
            if pref:
                candidates = pref

        changes: list[dict[str, Any]] = []
        for comp in candidates:
            old_g = float(comp.gate)
            new_g = min(1.0, round(old_g + float(self.cfg.rebound_step), 6))
            gate_idx = None if comp.axis == "window" else comp.index
            try:
                model.set_homeostatic_gate_(comp.axis, gate_idx, new_g)
            except IndexError:
                continue
            comp.gate = new_g
            comp.last_comfortable_gate = new_g
            if new_g >= 1.0:
                comp.status = "rebounded"
            changes.append(
                {
                    "step": int(step),
                    "axis": comp.axis,
                    "index": comp.index,
                    "before_gate": round(old_g, 4),
                    "after_gate": round(new_g, 4),
                }
            )
        return {"rebounded": bool(changes), "changes": changes}
