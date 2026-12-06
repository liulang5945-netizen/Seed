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
from collections.abc import Callable, Sequence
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
from taiji.u2_operators import choose_left_directions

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
    patience_evals: int = 5
    cooldown_evals: int = 4
    max_growth_events: int = 16
    recycle_activity_threshold: float = 1e-4
    recycle_grown_quantile: float = 0.15
    recycle_include_base_units: bool = True
    # N44.1.02 冻结不变量（tests/test_n44_1_02_...:test_math_04）：出厂默认即严格防掉血
    # 回收门——0 < recycle_weak_ratio <= 0.25 且 recycle_max_retention_drop 非 None 且
    # <= 0.001。旧默认 0.0/None（回收关闭）只在本机被未跟踪的 data/taiji_ops/
    # growth_policy.json（0.15/0.0002）遮蔽，CI 冷检出走默认值时 test_math_04 必红
    # （run 47316938459 实测）。此处默认值与本机在跑调参逐值对齐，不是新调参。
    recycle_weak_ratio: float = 0.15
    recycle_pool_quantile: float = 0.0
    recycle_max_retention_drop: float | None = 0.0002
    min_units_per_group: int = 64
    max_recycle_per_group: int = 16
    normalize_group_credit_by_ell: bool = False
    normalize_group_credit_by_size: bool = True
    min_lr_ratio_for_growth: float = 0.25
    min_credit_coherence: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeGrowthPolicy:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def measure_group_unit_activity(
    model: TaijiNativeCognitiveBackbone,
    probe_inputs: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Measure mean per-unit activation magnitude `0.5 * (|z| + |a|)` across probe batches."""
    dev = model.encoder.byte_emb.weight.device
    was_training = model.training
    model.eval()
    sums = [
        torch.zeros((cast(StatefulNeuralGroup, g).n_units,), dtype=torch.float32, device=dev)
        for g in model.groups
    ]
    n_batches = 0
    try:
        with torch.no_grad():
            for raw_xb in probe_inputs:
                if raw_xb.numel() == 0:
                    continue
                xb = raw_xb.to(device=dev)
                _, _, st = model(xb)
                for g_idx, g_m in enumerate(model.groups):
                    grp = cast(StatefulNeuralGroup, g_m)
                    z_act = st.unit_z[g_idx].detach().float().abs().mean(dim=0)
                    a_act = st.unit_a[g_idx].detach().float().abs().mean(dim=0)
                    if int(z_act.numel()) == grp.n_units and int(a_act.numel()) == grp.n_units:
                        sums[g_idx].add_(0.5 * (z_act + a_act))
                n_batches += 1
    finally:
        model.train(was_training)
    if n_batches <= 0:
        return [
            torch.ones((cast(StatefulNeuralGroup, g).n_units,), dtype=torch.float32, device=dev)
            for g in model.groups
        ]
    return [s / float(n_batches) for s in sums]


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
        patience: int | None = None,
        min_delta: float = 0.005,
        cooldown: int | None = None,
    ) -> None:
        self.policy = policy or NativeGrowthPolicy()
        self._patience_override = patience
        eff_patience = (
            max(1, int(patience))
            if patience is not None
            else max(1, int(self.policy.patience_evals))
        )
        self._cooldown_override = cooldown
        self._cooldown_evals = (
            max(0, int(cooldown))
            if cooldown is not None
            else max(0, int(self.policy.cooldown_evals))
        )
        self._evals_since_last_proposal = 10**9
        self.pressure = GrowthPressureController(
            window=eff_patience,
            plateau_eps=min_delta,
            error_threshold=error_threshold,
            max_growth_events=max(1, int(self.policy.max_growth_events)),
            min_lr_ratio=float(self.policy.min_lr_ratio_for_growth),
        )
        self.history: list[dict[str, Any]] = []

    def refresh_policy(self, path: str | Path) -> NativeGrowthPolicy:
        """Reload growth policy from disk (e.g. live ops dashboard settings)."""
        self.policy = load_growth_policy(path)
        self.pressure.max_growth_events = max(1, int(self.policy.max_growth_events))
        self.pressure.min_lr_ratio = float(self.policy.min_lr_ratio_for_growth)
        if self._patience_override is None:
            self.pressure.window = max(1, int(self.policy.patience_evals))
        if self._cooldown_override is None:
            self._cooldown_evals = max(0, int(self.policy.cooldown_evals))
        return self.policy

    def propose_action(
        self,
        model: TaijiNativeCognitiveBackbone,
        val_loss: float,
        step: int,
        *,
        train_loss: float | None = None,
        lr_ratio: float | None = None,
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

        pre_window = list(self.pressure.history) + [float(val_loss)]
        recent_val_losses = [
            round(float(v), 6) for v in pre_window[-max(1, self.pressure.window) :]
        ]
        should_grow = (
            self.pressure.observe(
                float(val_loss),
                train_error=float(train_loss) if train_loss is not None else None,
                lr_ratio=float(lr_ratio) if lr_ratio is not None else None,
            )
            > 0
        )
        pressure_diag = dict(self.pressure.last_diagnostics)
        if not should_grow:
            return {
                "action": "no_grow",
                "trigger": "engineering_prototype",
                "reason": str(pressure_diag.get("reason", "no_pressure")),
                "pressure_diagnostics": pressure_diag,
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
                "val_loss": round(float(val_loss), 6),
                "recent_val_losses": recent_val_losses,
                "pressure_diagnostics": pressure_diag,
                "step": int(step),
            }
        if n_groups + 1 <= self.policy.max_layers:
            self._evals_since_last_proposal = 0
            return {
                "action": "grow_group_residual",
                "trigger": "engineering_prototype",
                "reason": "pressure_plateau",
                "val_loss": round(float(val_loss), 6),
                "recent_val_losses": recent_val_losses,
                "pressure_diagnostics": pressure_diag,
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
        *,
        probe_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """Select highest-credit eligible group and adaptive unit count from real SVD credit.

        When ``probe_batches`` has >= 2 batches, splits them into disjoint interleaved halves
        (even vs odd) and computes cross-batch Frobenius cosine coherence ``rho_g`` to reject
        zero-mean gradient perturbations and pool multi-batch credit matrices.
        """
        batches = (
            list(probe_batches)
            if probe_batches is not None and len(probe_batches) >= 2
            else [(probe_inputs, probe_labels)]
        )
        per_batch_stats = [
            model.collect_group_credit_matrices(xb, yb, noise=self.policy.svd_noise_floor)
            for xb, yb in batches
        ]
        if len(batches) == 1:
            stats = per_batch_stats[0]
            group_credit_coherences: list[float] | None = None
        else:
            n_groups = len(per_batch_stats[0])
            stats = []
            group_credit_coherences = []
            for g_idx in range(n_groups):
                g_entries = [b_stats[g_idx] for b_stats in per_batch_stats]
                even_c = torch.stack(
                    [g_entries[i]["credit"] for i in range(0, len(g_entries), 2)]
                ).mean(dim=0)
                odd_c = torch.stack(
                    [g_entries[i]["credit"] for i in range(1, len(g_entries), 2)]
                ).mean(dim=0)
                denom = float(even_c.norm().item()) * float(odd_c.norm().item()) + 1e-12
                coh = float((even_c * odd_c).sum().item()) / denom
                group_credit_coherences.append(round(coh, 6))
                pooled_c = torch.stack([e["credit"] for e in g_entries]).mean(dim=0)
                d_dim = int(pooled_c.shape[0])
                svd = choose_left_directions(
                    pooled_c, budget=d_dim, noise=self.policy.svd_noise_floor
                )
                rank = int(svd["rank"])
                valid_sv = svd["singular_values"][:rank]
                fro_norm = float(valid_sv.pow(2).sum().sqrt().item()) if valid_sv.numel() else 0.0
                base = g_entries[0]
                stats.append(
                    {
                        "group_idx": g_idx,
                        "n_units": base["n_units"],
                        "tau": base["tau"],
                        "leak_ell": base["leak_ell"],
                        "deltas": torch.cat([e["deltas"] for e in g_entries], dim=0),
                        "inputs": torch.cat([e["inputs"] for e in g_entries], dim=0),
                        "credit": pooled_c,
                        "singular_values": svd["singular_values"].detach(),
                        "rank": rank,
                        "threshold": float(svd["threshold"]),
                        "credit_fro_norm": fro_norm,
                        "coherence": coh,
                    }
                )

        eligible = [s for s in stats if int(s["n_units"]) < int(self.policy.max_group_units)]
        group_credit_norms = [round(float(s["credit_fro_norm"]), 6) for s in stats]
        group_ranks = [int(s["rank"]) for s in stats]
        group_leak_ells = [round(float(s.get("leak_ell", 1.0)), 6) for s in stats]

        def _group_score(s: dict[str, Any]) -> float:
            denom = 1.0
            if self.policy.normalize_group_credit_by_ell:
                denom *= math.sqrt(max(1e-4, float(s.get("leak_ell", 1.0))))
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
                "group_credit_coherences": group_credit_coherences,
                "selected_coherence": None,
                "deltas": None,
                "inputs": None,
            }
        pool = eligible
        if group_credit_coherences is not None:
            coherent = [
                s
                for s in eligible
                if float(s.get("coherence", 0.0)) >= float(self.policy.min_credit_coherence)
            ]
            if coherent:
                pool = coherent
        best = max(pool, key=_group_score)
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
        selected_coh = round(float(best["coherence"]), 6) if "coherence" in best else None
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
            "group_credit_coherences": group_credit_coherences,
            "selected_coherence": selected_coh,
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
        probe_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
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
        effective_probe = (
            probe_batch
            if probe_batch is not None
            else (probe_batches[0] if probe_batches else None)
        )
        if action == "grow_stateful_units_svd" and effective_probe is not None:
            sizing_mode = "svd_credit"
            plan = self.select_svd_growth_plan(
                shadow,
                effective_probe[0],
                effective_probe[1],
                probe_batches=probe_batches,
            )
            sel_coh = plan.get("selected_coherence")
            min_coh = float(self.policy.min_credit_coherence)
            if sel_coh is not None and min_coh > 0.0 and float(sel_coh) < min_coh:
                self.pressure.growth_events = max(0, self.pressure.growth_events - 1)
                reject_receipt = {
                    "schema": SCHEMA,
                    "trigger": "engineering_prototype",
                    "ts_utc": datetime.now(UTC).isoformat(),
                    "step": int(proposal.get("step", 0)),
                    "proposal_reason": str(proposal.get("reason", "")),
                    "recent_val_losses": list(proposal.get("recent_val_losses", [])),
                    "pressure_diagnostics": dict(proposal.get("pressure_diagnostics", {})),
                    "action": action,
                    "accepted": False,
                    "reject_reason": f"incoherent_perturbation:{float(sel_coh):.4f}<{min_coh:.4f}",
                    "sizing_mode": sizing_mode,
                    "selected_group_idx": int(plan["group_idx"]),
                    "selected_count": 0,
                    "effective_rank": int(plan["effective_rank"]),
                    "energy_explained": 0.0,
                    "group_credit_norms": list(plan["group_credit_norms"]),
                    "group_credit_coherences": list(plan.get("group_credit_coherences") or []),
                    "selected_coherence": float(sel_coh),
                    "birth_max_abs_diff": 0.0,
                    "old_before": round(old_before, 6),
                    "old_after": round(old_before, 6),
                    "new_before": round(new_before, 6),
                    "new_after": round(new_before, 6),
                    "retention_drop": 0.0,
                    "gain": 0.0,
                }
                self.history.append(reject_receipt)
                return model, reject_receipt
            if int(plan["count"]) <= 0:
                self.pressure.growth_events = max(0, self.pressure.growth_events - 1)
                reject_receipt = {
                    "schema": SCHEMA,
                    "trigger": "engineering_prototype",
                    "ts_utc": datetime.now(UTC).isoformat(),
                    "step": int(proposal.get("step", 0)),
                    "proposal_reason": str(proposal.get("reason", "")),
                    "recent_val_losses": list(proposal.get("recent_val_losses", [])),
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
                    "old_before": round(old_before, 6),
                    "old_after": round(old_before, 6),
                    "new_before": round(new_before, 6),
                    "new_after": round(new_before, 6),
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

        if not accepted:
            self.pressure.growth_events = max(0, self.pressure.growth_events - 1)

        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "trigger": "engineering_prototype",
            "ts_utc": datetime.now(UTC).isoformat(),
            "step": int(proposal.get("step", 0)),
            "proposal_reason": str(proposal.get("reason", "")),
            "recent_val_losses": list(proposal.get("recent_val_losses", [])),
            "action": action,
            "accepted": accepted,
            "reject_reason": reject_reason,
            "sizing_mode": sizing_mode,
            "birth_max_abs_diff": birth_max_abs_diff,
            "old_before": round(old_before, 6),
            "old_after": round(old_after, 6),
            "new_before": round(new_before, 6),
            "new_after": round(new_after, 6),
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
            if plan.get("group_credit_coherences") is not None:
                receipt["group_credit_coherences"] = list(plan["group_credit_coherences"])
                receipt["selected_coherence"] = plan.get("selected_coherence")
        if proposal.get("pressure_diagnostics"):
            receipt["pressure_diagnostics"] = dict(proposal["pressure_diagnostics"])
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
        probe_inputs: Sequence[torch.Tensor] | None = None,
        outcome_router: OutcomeRouter | None = None,
    ) -> tuple[TaijiNativeCognitiveBackbone, dict[str, Any]]:
        """Retire & compact weak/harmful mature units (base + grown equally) iff safe."""
        valid_probes = [
            xb for xb in (probe_inputs or ()) if isinstance(xb, torch.Tensor) and xb.numel() > 0
        ]
        activities = measure_group_unit_activity(model, valid_probes) if valid_probes else None
        include_base = bool(getattr(self.policy, "recycle_include_base_units", True))
        weak_ratio = float(getattr(self.policy, "recycle_weak_ratio", 0.0))
        pool_quantile = float(getattr(self.policy, "recycle_pool_quantile", 0.0))

        candidates_by_group: dict[int, list[int]] = {}
        thresh = float(self.policy.recycle_activity_threshold)
        for g_idx, g_m in enumerate(model.groups):
            grp = cast(StatefulNeuralGroup, g_m)
            mature_mask = grp.unit_stage == STAGE_ID["mature"]
            mature_idx = [j for j in range(grp.n_units) if bool(mature_mask[j].item())]
            if not mature_idx:
                continue
            max_removable = min(
                int(self.policy.max_recycle_per_group),
                max(0, grp.n_units - int(self.policy.min_units_per_group)),
            )
            if max_removable <= 0:
                continue
            out_norm = grp.unit_p.detach().float().norm(
                dim=0
            ) + grp.unit_w_out.detach().float().norm(dim=0)
            if activities is not None and g_idx < len(activities):
                act = (
                    activities[g_idx]
                    .to(device=out_norm.device, dtype=torch.float32)
                    .clamp(min=1e-6)
                )
                utility = out_norm * act
            else:
                utility = out_norm

            pool_idx = (
                list(mature_idx)
                if include_base
                else [
                    j
                    for j in mature_idx
                    if j < len(grp.unit_branches) and grp.unit_branches[j] != "base"
                ]
            )
            selected: set[int] = {
                j
                for j in mature_idx
                if float(out_norm[j].item()) <= thresh or float(utility[j].item()) <= thresh
            }
            if pool_idx and (weak_ratio > 0.0 or pool_quantile > 0.0):
                mature_utils = utility[mature_mask]
                if weak_ratio > 0.0 and int(mature_utils.numel()) > 0:
                    med_val = float(torch.median(mature_utils).item())
                    cutoff = med_val * weak_ratio
                    for j in pool_idx:
                        if float(utility[j].item()) <= cutoff:
                            selected.add(j)
                if pool_quantile > 0.0 and int(mature_utils.numel()) > 0:
                    q_val = float(
                        torch.quantile(
                            mature_utils,
                            min(0.5, max(0.01, pool_quantile)),
                        ).item()
                    )
                    for j in pool_idx:
                        if float(utility[j].item()) <= q_val:
                            selected.add(j)

            if not selected and float(self.policy.recycle_grown_quantile) > 0.0:
                grown_mature = [
                    j
                    for j in mature_idx
                    if j < len(grp.unit_branches) and grp.unit_branches[j] != "base"
                ]
                if grown_mature:
                    q_val = float(
                        torch.quantile(
                            out_norm[mature_mask],
                            min(0.5, max(0.01, float(self.policy.recycle_grown_quantile))),
                        ).item()
                    )
                    for j in grown_mature:
                        if float(out_norm[j].item()) <= q_val:
                            selected.add(j)

            if selected:
                ordered = sorted(selected, key=lambda j: float(utility[j].item()))
                candidates_by_group[g_idx] = ordered[:max_removable]

        if not candidates_by_group:
            return model, {
                "schema": SCHEMA,
                "action": "no_recycle",
                "accepted": False,
                "reason": "no_low_contribution_units",
                "retired_base_count": 0,
                "retired_grown_count": 0,
                "include_base_units": include_base,
                "used_activity_probe": bool(activities is not None),
            }

        before_params = model.count_parameters()
        old_before = float(eval_old_fn(model))

        def _try_shadow(
            cand_map: dict[int, list[int]],
        ) -> tuple[
            TaijiNativeCognitiveBackbone, list[dict[str, Any]], int, bool, float, float, float
        ]:
            sh = copy.deepcopy(model)
            evs: list[dict[str, Any]] = []
            tot = 0
            for gi, idxs in cand_map.items():
                if not idxs:
                    continue
                sh.retire_(gi, idxs)
                ev = sh.recycle_retired_(gi)
                evs.append(ev)
                tot += int(ev.get("recycled", 0))
            fin = all(bool(torch.isfinite(p).all()) for p in sh.parameters())
            oa = float(eval_old_fn(sh)) if fin and tot > 0 else old_before
            rd = round(max(0.0, old_before - oa), 6)
            ng = round(oa - old_before, 6)
            return sh, evs, tot, fin, oa, rd, ng

        committed_map = {gi: list(idxs) for gi, idxs in candidates_by_group.items() if idxs}
        shadow, recycle_events, total_recycled, all_finite, old_after, retention_drop, net_gain = (
            _try_shadow(committed_map)
        )

        eff_recycle_max_drop = float(
            self.policy.max_retention_drop
            if self.policy.recycle_max_retention_drop is None
            else self.policy.recycle_max_retention_drop
        )

        # Per-group & half-batch harm isolation when combined pruning triggers retention breach.
        if (
            all_finite
            and retention_drop > eff_recycle_max_drop
            and (len(committed_map) > 1 or any(len(v) > 1 for v in committed_map.values()))
        ):
            safe_scores: list[tuple[float, int, list[int]]] = []
            for gi, idxs in committed_map.items():
                _, _, tot_g, fin_g, _, rd_g, ng_g = _try_shadow({gi: idxs})
                if fin_g and tot_g > 0 and rd_g <= eff_recycle_max_drop:
                    safe_scores.append((ng_g, gi, idxs))
                elif len(idxs) > 1:
                    half = idxs[: max(1, len(idxs) // 2)]
                    _, _, tot_h, fin_h, _, rd_h, ng_h = _try_shadow({gi: half})
                    if fin_h and tot_h > 0 and rd_h <= eff_recycle_max_drop:
                        safe_scores.append((ng_h, gi, half))
            if safe_scores:
                safe_scores.sort(key=lambda item: item[0], reverse=True)
                iso_map = {gi: idxs for _, gi, idxs in safe_scores}
                sh_i, evs_i, tot_i, fin_i, oa_i, rd_i, ng_i = _try_shadow(iso_map)
                if fin_i and tot_i > 0 and rd_i <= eff_recycle_max_drop:
                    committed_map = iso_map
                    (
                        shadow,
                        recycle_events,
                        total_recycled,
                        all_finite,
                        old_after,
                        retention_drop,
                        net_gain,
                    ) = (
                        sh_i,
                        evs_i,
                        tot_i,
                        fin_i,
                        oa_i,
                        rd_i,
                        ng_i,
                    )

        retired_base_count = 0
        retired_grown_count = 0
        for gi, idxs in committed_map.items():
            grp_orig = cast(StatefulNeuralGroup, model.groups[gi])
            for j in idxs:
                if j < len(grp_orig.unit_branches) and grp_orig.unit_branches[j] == "base":
                    retired_base_count += 1
                else:
                    retired_grown_count += 1

        accepted = False
        reject_reason = ""
        if not all_finite:
            reject_reason = "non_finite_parameters"
        elif total_recycled <= 0:
            reject_reason = "no_units_recycled"
        elif retention_drop > eff_recycle_max_drop:
            reject_reason = f"retention_breach:{retention_drop:.4f}>{eff_recycle_max_drop:.4f}"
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
            "retired_base_count": retired_base_count if accepted else 0,
            "retired_grown_count": retired_grown_count if accepted else 0,
            "include_base_units": include_base,
            "used_activity_probe": bool(activities is not None),
            "scoring_mode": "utility_norm_x_activity" if activities is not None else "weight_norm",
            "net_gain": net_gain,
            "retention_drop": retention_drop,
            "recycle_max_retention_drop": eff_recycle_max_drop,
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
