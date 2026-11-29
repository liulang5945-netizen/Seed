"""Autonomous Shadow Growth Controller for `TaijiNativeCognitiveBackbone`.

Combines `GrowthPressureController` (pressure-triggered proposal, never grows
without pressure or above budget) with isolated N37-style shadow verification
(neutral birth check + selective plasticity adaptation + retention <= 0.02 &
net-gain gate + atomic commit or lossless rollback).
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch

from taiji.development_learning import OutcomeRouter, VerifiedOutcomeEvent
from taiji.native_cognitive_backbone import (
    STAGE_ID,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
)
from taiji.plastic_growth import GrowthPressureController

SCHEMA = "taiji-native-growth-controller-v1"


def choose_adaptive_unit_count(
    singular_values: torch.Tensor,
    rank: int,
    max_budget: int,
    *,
    min_units: int = 4,
    energy_threshold: float = 0.85,
) -> tuple[int, float]:
    """Select adaptive unit birth count via credit singular-energy coverage (`CORE_ALG §11.2`)."""
    if rank <= 0 or max_budget <= 0 or singular_values.numel() == 0:
        return 0, 0.0
    cap = min(int(max_budget), int(rank), int(singular_values.numel()))
    valid_sq = singular_values[: int(rank)].detach().float().pow(2)
    total_energy = float(valid_sq.sum().item())
    if total_energy <= 0.0:
        return 0, 0.0
    cum_ratio = torch.cumsum(valid_sq[:cap], dim=0) / total_energy
    hits = torch.nonzero(cum_ratio >= float(energy_threshold), as_tuple=False).flatten()
    k = int(hits[0].item()) + 1 if hits.numel() > 0 else cap
    floor_k = min(cap, max(1, int(min_units)))
    selected = max(floor_k, k)
    return selected, round(float(cum_ratio[selected - 1].item()), 6)


@dataclass
class NativeGrowthPolicy:
    auto_grow_enabled: bool = True
    max_params: int = 40_000_000
    max_layers: int = 16
    max_group_units: int = 2048
    max_fast_heads: int = 8
    max_retention_drop: float = 0.02
    min_gain: float = 0.001
    delta_units: int = 32
    delta_fast_heads: int = 1
    min_delta_units: int = 4
    svd_energy_threshold: float = 0.85
    svd_noise_floor: float = 0.0
    cooldown_evals: int = 4
    max_growth_events: int = 16
    recycle_activity_threshold: float = 1e-4
    recycle_grown_quantile: float = 0.15
    min_units_per_group: int = 64
    max_recycle_per_group: int = 16
    normalize_group_credit_by_ell: bool = True
    normalize_group_credit_by_size: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeGrowthPolicy:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def save_growth_policy(path: str | Path, policy: NativeGrowthPolicy) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(policy.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, p)


def load_growth_policy(path: str | Path) -> NativeGrowthPolicy:
    p = Path(path)
    if not p.exists():
        return NativeGrowthPolicy()
    try:
        return NativeGrowthPolicy.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return NativeGrowthPolicy()


def save_native_backbone_status(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def load_native_backbone_status(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


class NativeGrowthController:
    """Autonomous pressure-driven + shadow-verified growth controller."""

    def __init__(
        self,
        policy: NativeGrowthPolicy | None = None,
        *,
        error_threshold: float = 0.25,
        patience: int = 3,
        min_delta: float = 0.005,
        cooldown: int | None = None,
    ) -> None:
        self.policy = policy or NativeGrowthPolicy()
        self._cooldown_override = cooldown
        self._cooldown_evals = (
            max(0, int(cooldown))
            if cooldown is not None
            else max(0, int(self.policy.cooldown_evals))
        )
        self._evals_since_last_proposal = 10**9
        self.pressure = GrowthPressureController(
            window=patience,
            plateau_eps=min_delta,
            error_threshold=error_threshold,
            max_growth_events=max(1, int(self.policy.max_growth_events)),
        )
        self.history: list[dict[str, Any]] = []

    def refresh_policy(self, path: str | Path) -> NativeGrowthPolicy:
        """Reload growth policy from disk (e.g. live ops dashboard settings)."""
        self.policy = load_growth_policy(path)
        self.pressure.max_growth_events = max(1, int(self.policy.max_growth_events))
        if self._cooldown_override is None:
            self._cooldown_evals = max(0, int(self.policy.cooldown_evals))
        return self.policy

    def propose_action(
        self,
        model: TaijiNativeCognitiveBackbone,
        val_loss: float,
        step: int,
    ) -> dict[str, Any]:
        """Decide whether to propose growth based on pressure, cooldown, and budget caps."""
        if not self.policy.auto_grow_enabled:
            return {
                "action": "no_grow",
                "trigger": "engineering_prototype",
                "reason": "auto_grow_disabled",
                "step": int(step),
            }

        self._evals_since_last_proposal += 1
        if self._evals_since_last_proposal <= self._cooldown_evals:
            return {
                "action": "no_grow",
                "trigger": "engineering_prototype",
                "reason": "cooldown_active",
                "step": int(step),
            }

        should_grow = self.pressure.observe(float(val_loss)) > 0
        if not should_grow:
            return {
                "action": "no_grow",
                "trigger": "engineering_prototype",
                "reason": "no_pressure",
                "step": int(step),
            }

        cur_params = model.count_parameters()
        if cur_params >= self.policy.max_params:
            return {
                "action": "no_grow",
                "trigger": "engineering_prototype",
                "reason": "max_params_reached",
                "step": int(step),
            }

        topo = model.topology_summary()
        min_u = min(topo["group_units"])
        n_groups = int(topo["n_groups"]) + int(topo["n_residual_groups"])

        if min_u < self.policy.max_group_units:
            self._evals_since_last_proposal = 0
            return {
                "action": "grow_stateful_units_svd",
                "trigger": "engineering_prototype",
                "delta_units": self.policy.delta_units,
                "reason": "pressure_plateau",
                "step": int(step),
            }
        if n_groups + 1 <= self.policy.max_layers:
            self._evals_since_last_proposal = 0
            return {
                "action": "grow_group_residual",
                "trigger": "engineering_prototype",
                "reason": "pressure_plateau",
                "step": int(step),
            }
        return {
            "action": "no_grow",
            "trigger": "engineering_prototype",
            "reason": "all_topology_caps_reached",
            "step": int(step),
        }

    def select_svd_growth_plan(
        self,
        model: TaijiNativeCognitiveBackbone,
        probe_inputs: torch.Tensor,
        probe_labels: torch.Tensor,
    ) -> dict[str, Any]:
        """Select highest-credit eligible group and adaptive unit count from real SVD credit."""
        stats = model.collect_group_credit_matrices(
            probe_inputs, probe_labels, noise=self.policy.svd_noise_floor
        )
        eligible = [s for s in stats if int(s["n_units"]) < int(self.policy.max_group_units)]
        group_credit_norms = [round(float(s["credit_fro_norm"]), 6) for s in stats]
        group_ranks = [int(s["rank"]) for s in stats]
        group_leak_ells = [round(float(s.get("leak_ell", 1.0)), 6) for s in stats]

        def _group_score(s: dict[str, Any]) -> float:
            denom = 1.0
            if self.policy.normalize_group_credit_by_ell:
                denom *= max(1e-4, float(s.get("leak_ell", 1.0)))
            if self.policy.normalize_group_credit_by_size:
                denom *= math.sqrt(max(1, int(s["n_units"])))
            return float(s["credit_fro_norm"]) / denom

        group_selection_scores = [round(_group_score(s), 6) for s in stats]
        if not eligible:
            return {
                "group_idx": 0,
                "count": 0,
                "effective_rank": 0,
                "energy_explained": 0.0,
                "credit_fro_norm": 0.0,
                "group_credit_norms": group_credit_norms,
                "group_leak_ells": group_leak_ells,
                "group_selection_scores": group_selection_scores,
                "group_ranks": group_ranks,
                "deltas": None,
                "inputs": None,
            }
        best = max(eligible, key=_group_score)
        max_add = min(
            int(self.policy.delta_units),
            int(self.policy.max_group_units) - int(best["n_units"]),
        )
        count, energy_explained = choose_adaptive_unit_count(
            best["singular_values"],
            int(best["rank"]),
            max_add,
            min_units=self.policy.min_delta_units,
            energy_threshold=self.policy.svd_energy_threshold,
        )
        return {
            "group_idx": int(best["group_idx"]),
            "count": int(count),
            "effective_rank": int(best["rank"]),
            "energy_explained": float(energy_explained),
            "credit_fro_norm": round(float(best["credit_fro_norm"]), 6),
            "group_credit_norms": group_credit_norms,
            "group_leak_ells": group_leak_ells,
            "group_selection_scores": group_selection_scores,
            "group_ranks": group_ranks,
            "deltas": best["deltas"],
            "inputs": best["inputs"],
        }

    def run_shadow_growth_cycle(
        self,
        model: TaijiNativeCognitiveBackbone,
        proposal: dict[str, Any],
        *,
        adapt_fn: Callable[[TaijiNativeCognitiveBackbone], None],
        eval_old_fn: Callable[[TaijiNativeCognitiveBackbone], float],
        eval_new_fn: Callable[[TaijiNativeCognitiveBackbone], float],
        sample_input: torch.Tensor | None = None,
        probe_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
        outcome_router: OutcomeRouter | None = None,
        seed: int = 0,
    ) -> tuple[TaijiNativeCognitiveBackbone, dict[str, Any]]:
        """Execute neutral growth in an isolated shadow copy and commit iff gates pass."""
        action = str(proposal.get("action", "no_grow"))
        if action == "no_grow":
            return model, {
                "schema": SCHEMA,
                "action": action,
                "accepted": False,
                "reason": str(proposal.get("reason", "no_grow")),
            }

        old_before = float(eval_old_fn(model))
        new_before = float(eval_new_fn(model))

        shadow = copy.deepcopy(model)
        before_logits: torch.Tensor | None = None
        if sample_input is not None:
            shadow.eval()
            with torch.no_grad():
                before_logits, _, _ = shadow(sample_input)

        plan: dict[str, Any] | None = None
        sizing_mode = "policy_fallback"
        if action == "grow_stateful_units_svd" and probe_batch is not None:
            sizing_mode = "svd_credit"
            plan = self.select_svd_growth_plan(shadow, probe_batch[0], probe_batch[1])
            if int(plan["count"]) <= 0:
                reject_receipt = {
                    "schema": SCHEMA,
                    "trigger": "engineering_prototype",
                    "ts_utc": datetime.now(UTC).isoformat(),
                    "action": action,
                    "accepted": False,
                    "reject_reason": "zero_credit_rank",
                    "sizing_mode": sizing_mode,
                    "selected_group_idx": int(plan["group_idx"]),
                    "selected_count": 0,
                    "effective_rank": int(plan["effective_rank"]),
                    "energy_explained": 0.0,
                    "group_credit_norms": list(plan["group_credit_norms"]),
                    "birth_max_abs_diff": 0.0,
                    "retention_drop": 0.0,
                    "gain": 0.0,
                }
                self.history.append(reject_receipt)
                return model, reject_receipt

        # Freeze existing units BEFORE birth so newborn units stay immature & plastic!
        shadow.mark_all_mature_()

        if action == "grow_stateful_units_svd":
            if plan is not None:
                event = shadow.grow_stateful_units_svd_neutral_(
                    group_idx=int(plan["group_idx"]),
                    budget=int(plan["count"]),
                    deltas=plan["deltas"],
                    inputs=plan["inputs"],
                    svd_noise=self.policy.svd_noise_floor,
                    seed=seed,
                )
            else:
                event = shadow.grow_stateful_units_svd_neutral_(
                    group_idx=0,
                    budget=int(proposal.get("delta_units", self.policy.delta_units)),
                    seed=seed,
                )
        elif action == "proliferate_units":
            event = shadow.proliferate_units_neutral_(group_idx=0, parent_indices=[0])
        elif action == "grow_group_residual":
            event = shadow.grow_group_neutral_(seed=seed)
        else:
            return model, {
                "schema": SCHEMA,
                "trigger": "engineering_prototype",
                "action": action,
                "accepted": False,
                "reason": f"unknown_action:{action}",
            }

        birth_max_abs_diff = 0.0
        if sample_input is not None and before_logits is not None:
            shadow.eval()
            with torch.no_grad():
                after_logits, _, _ = shadow(sample_input)
            birth_max_abs_diff = float((after_logits - before_logits).abs().max().item())

        shadow.train()
        adapt_fn(shadow)
        shadow.eval()

        all_finite = all(bool(torch.isfinite(p).all()) for p in shadow.parameters())
        old_after = float(eval_old_fn(shadow))
        new_after = float(eval_new_fn(shadow))
        retention_drop = round(max(0.0, old_before - old_after), 6)
        gain = round(new_after - new_before, 6)

        accepted = False
        reject_reason = ""
        if not all_finite:
            reject_reason = "non_finite_parameters"
        elif int(event.get("count", 1)) == 0:
            reject_reason = "zero_credit_rank"
        elif birth_max_abs_diff > 1e-4:
            reject_reason = f"non_neutral_birth:{birth_max_abs_diff:.6f}"
        elif retention_drop > self.policy.max_retention_drop:
            reject_reason = (
                f"retention_breach:{retention_drop:.4f}>{self.policy.max_retention_drop:.4f}"
            )
        elif gain < self.policy.min_gain:
            reject_reason = f"insufficient_gain:{gain:.4f}<{self.policy.min_gain:.4f}"
        else:
            accepted = True

        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "trigger": "engineering_prototype",
            "ts_utc": datetime.now(UTC).isoformat(),
            "action": action,
            "accepted": accepted,
            "reject_reason": reject_reason,
            "sizing_mode": sizing_mode,
            "birth_max_abs_diff": birth_max_abs_diff,
            "retention_drop": retention_drop,
            "gain": gain,
            "growth_event": event,
        }
        if plan is not None:
            receipt["selected_group_idx"] = int(plan["group_idx"])
            receipt["selected_count"] = int(event.get("count", plan["count"]))
            receipt["effective_rank"] = int(plan["effective_rank"])
            receipt["energy_explained"] = float(plan["energy_explained"])
            receipt["group_credit_norms"] = list(plan["group_credit_norms"])
            receipt["group_leak_ells"] = list(plan.get("group_leak_ells", []))
            receipt["group_selection_scores"] = list(plan.get("group_selection_scores", []))
        if outcome_router is not None:
            phase = {"after": False}

            def _apply_receipt(_planes: list[str]) -> None:
                phase["after"] = True

            ev = VerifiedOutcomeEvent(
                event_id=f"shadow_growth:{proposal.get('step', len(self.history))}:{action}",
                action_ref=action,
                provenance="real",
                authorized=True,
                reward=float(gain),
                prediction_error=float(max(0.0, -gain)),
                cost=float(max(0, event.get("after_params", 0) - event.get("before_params", 0))),
            )
            learning_rec = outcome_router.route_event(
                ev,
                apply_fn=_apply_receipt,
                eval_old_fn=lambda: old_after if phase["after"] else old_before,
                eval_new_fn=lambda: new_after if phase["after"] else new_before,
            )
            receipt["learning_receipt_id"] = learning_rec.receipt_id
            receipt["learning_receipt_accepted"] = learning_rec.accepted
        self.history.append(receipt)
        return (shadow if accepted else model), receipt

    def run_shadow_recycle_cycle(
        self,
        model: TaijiNativeCognitiveBackbone,
        *,
        eval_old_fn: Callable[[TaijiNativeCognitiveBackbone], float],
        outcome_router: OutcomeRouter | None = None,
    ) -> tuple[TaijiNativeCognitiveBackbone, dict[str, Any]]:
        """Retire & compact low-contribution mature units iff retention drop <= policy cap."""
        candidates_by_group: dict[int, list[int]] = {}
        thresh = float(self.policy.recycle_activity_threshold)
        for g_idx, g_m in enumerate(model.groups):
            grp = cast(StatefulNeuralGroup, g_m)
            mature_mask = grp.unit_stage == STAGE_ID["mature"]
            if int(mature_mask.sum().item()) == 0:
                continue
            max_removable = min(
                int(self.policy.max_recycle_per_group),
                max(0, grp.n_units - int(self.policy.min_units_per_group)),
            )
            if max_removable <= 0:
                continue
            out_score = grp.unit_p.detach().float().norm(
                dim=0
            ) + grp.unit_w_out.detach().float().norm(dim=0)
            low_idx = [
                j
                for j in range(grp.n_units)
                if bool(mature_mask[j].item()) and float(out_score[j].item()) <= thresh
            ]
            if not low_idx and float(self.policy.recycle_grown_quantile) > 0.0:
                grown_mature = [
                    j
                    for j in range(grp.n_units)
                    if bool(mature_mask[j].item())
                    and j < len(grp.unit_branches)
                    and grp.unit_branches[j] != "base"
                ]
                if grown_mature:
                    q_val = float(
                        torch.quantile(
                            out_score[mature_mask],
                            min(0.5, max(0.01, float(self.policy.recycle_grown_quantile))),
                        ).item()
                    )
                    low_idx = [j for j in grown_mature if float(out_score[j].item()) <= q_val]
            if low_idx:
                low_idx.sort(key=lambda j: float(out_score[j].item()))
                candidates_by_group[g_idx] = low_idx[:max_removable]

        if not candidates_by_group:
            return model, {
                "schema": SCHEMA,
                "action": "no_recycle",
                "accepted": False,
                "reason": "no_low_contribution_units",
            }

        before_params = model.count_parameters()
        old_before = float(eval_old_fn(model))
        shadow = copy.deepcopy(model)
        recycle_events: list[dict[str, Any]] = []
        total_recycled = 0
        for g_idx, indices in candidates_by_group.items():
            shadow.retire_(g_idx, indices)
            ev = shadow.recycle_retired_(g_idx)
            recycle_events.append(ev)
            total_recycled += int(ev.get("recycled", 0))

        all_finite = all(bool(torch.isfinite(p).all()) for p in shadow.parameters())
        old_after = float(eval_old_fn(shadow))
        retention_drop = round(max(0.0, old_before - old_after), 6)

        accepted = False
        reject_reason = ""
        if not all_finite:
            reject_reason = "non_finite_parameters"
        elif total_recycled <= 0:
            reject_reason = "no_units_recycled"
        elif retention_drop > self.policy.max_retention_drop:
            reject_reason = (
                f"retention_breach:{retention_drop:.4f}>{self.policy.max_retention_drop:.4f}"
            )
        else:
            accepted = True

        after_params = shadow.count_parameters() if accepted else before_params
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "trigger": "engineering_prototype",
            "ts_utc": datetime.now(UTC).isoformat(),
            "action": "recycle_retired",
            "accepted": accepted,
            "reject_reason": reject_reason,
            "recycled_total": total_recycled,
            "retention_drop": retention_drop,
            "before_params": before_params,
            "after_params": after_params,
            "recycle_events": recycle_events,
        }
        if outcome_router is not None:
            phase = {"after": False}

            def _apply_recycle(_planes: list[str]) -> None:
                phase["after"] = True

            outcome_ev = VerifiedOutcomeEvent(
                event_id=f"shadow_recycle:{len(self.history)}:{total_recycled}",
                action_ref="recycle_retired",
                provenance="real",
                authorized=True,
                reward=float(max(0.0, old_after - old_before)),
                prediction_error=float(retention_drop),
                cost=0.0,
            )
            learning_rec = outcome_router.route_event(
                outcome_ev,
                apply_fn=_apply_recycle,
                eval_old_fn=lambda: old_after if phase["after"] else old_before,
                eval_new_fn=lambda: old_after if phase["after"] else old_before,
            )
            receipt["learning_receipt_id"] = learning_rec.receipt_id
            receipt["learning_receipt_accepted"] = learning_rec.accepted
        self.history.append(receipt)
        return (shadow if accepted else model), receipt
