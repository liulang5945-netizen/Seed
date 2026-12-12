"""Paired micro-benchmark for v7 birth modes: which newborn capacity carries marginal value?

Loads a live stage-1 checkpoint and measures, on identical batches, per birth mode:

A. birth gradient: the coherent energy ``||E_b[g]||^2`` of the newborn's parameters and its
   batch-to-batch SNR;
B. steepest-descent probes: the val change of a fixed-norm step along ``-mean_grad`` and
   along the first-Adam-step direction ``-m / sqrt(v)``. AdamW normalises gradient
   magnitude, so the loss returned per unit of parameter travel is what a birth mode changes;
C. credit structure (units): the bypass-gradient spectrum, the lag norms ``||M_k|| / ||M_0||``,
   the alignment of the top right-singular subspaces of ``M_0`` and ``sum_k h_k M_k``, and
   the exactness of ``grad R_new = (1 - c) (sum_k h_k M_k) p`` on the live network;
D. short horizon (``--train-steps``): the val path of that many AdamW steps after a birth,
   against a no-birth control on the same batch stream. All arms are copies of the resumed
   checkpoint with its saved Adam moments carried over by the training script's own rebuild,
   and the newborn gets the script's own slice warmup, so arms differ by the birth alone. It
   is plain CE at the live LR, i.e. without the teacher, cross-event and elastic terms of a
   real stage-1 step, and it needs the training batch size (a smaller one at the same LR
   walks the resumed model out of its basin). Arms drift apart on their own within tens of
   steps, so the realised value of a units birth is `remove_dval`: what losing its cohort
   costs, read inside the arm's own trajectory.

Read-only for the training run: results go to stdout, and to ``--out`` only when given.

Credit directions are fitted on one half of the train batches and every gradient is measured
on the other half, so no reading can profit from its own fit batches. Readings do depend on
how many batches a direction is averaged over (a random direction needs ~20 before its mean
stops being noise): compare modes within one run, never across runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _split_val_memmap,
)
from scripts.training.distill_v6_to_v7_stage1 import (
    _rebuild_adamw_preserving_state_v7,
    _register_growth_warmup_v7,
)
from taiji.v7 import (
    TaijiEventGraphV7,
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
    birth_loop_kernel,
)

# `grad R_new = (1 - c) (sum_k h_k M_k) p` at birth, with `c = sigmoid(0) = 1/2`.
ONE_MINUS_C_AT_BIRTH = 0.5

UNIT_MODES: dict[str, dict[str, Any]] = {
    "random": {"unit_credit_init": False, "unit_p_scale_align": False},  # the legacy birth
    "random_scaled": {"unit_credit_init": False, "unit_p_scale_align": True},
    "credit_scaled": {"unit_credit_init": True, "unit_p_scale_align": True},
}
# A fresh neutral block is the only macro birth: a feature-inherited warm start measured no
# better than it (the sibling's features are already at a stationary output edge).
MACRO_MODES: dict[str, dict[str, Any]] = {"random": {}}

# A newborn "view" addresses what growth created: a parameter slice or a whole parameter.
View = tuple[str, torch.nn.Parameter, tuple[Any, ...]]


def _fixed_batches(
    data: np.ndarray, *, n: int, batch_size: int, seq_len: int, seed: int
) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    max_start = max(1, len(data) - seq_len - 1)
    out: list[torch.Tensor] = []
    for _ in range(n):
        starts = rng.integers(0, max_start, size=batch_size)
        arr = np.stack([data[int(s) : int(s) + seq_len] for s in starts], axis=0)
        out.append(torch.from_numpy(arr.astype(np.int64)))
    return out


def _loss(model: TaijiEventGraphV7, xb: torch.Tensor) -> torch.Tensor:
    logits = model.forward_stage1_byte_lm(xb[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0)


@torch.no_grad()
def _mean_loss(model: TaijiEventGraphV7, batches: list[torch.Tensor]) -> float:
    was_training = model.training
    model.eval()
    total = sum(float(_loss(model, xb).item()) for xb in batches)
    model.train(was_training)
    return total / max(1, len(batches))


class _StepSpy:
    """Captures per-position `xb` and `dL/dcand_pre` of one group's event-core steps."""

    def __init__(self, core: Any, group: int) -> None:
        self._core, self._g = core, int(group)
        self._real = torch.bmm
        self._outs: list[torch.Tensor] = []
        self.xb: list[torch.Tensor] = []

    def _bmm(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = self._real(a, b)
        core = self._core
        u_m = int(max(core.u_counts))
        if b.ndim == 3 and b.shape[0] == core.n_groups:
            if b.shape[1] == core.d_model and b.shape[2] == 2 * u_m + 2 * core.d_model:
                self.xb.append(a.detach()[self._g])  # rclw = xb @ [R | C_proj | W_l | W_w]
            elif b.shape[1] == u_m and b.shape[2] == core.d_model and a.shape[2] == u_m:
                out.retain_grad()  # cand_pre = w_proj + W_b + Z_next @ P_w
                self._outs.append(out)
        return out

    def __enter__(self) -> _StepSpy:
        torch.bmm = self._bmm  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        torch.bmm = self._real  # type: ignore[assignment]

    def take(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """The sequence just seen, `(xb, dL/dcand_pre)` per position in time order, then forget it."""
        gc: list[torch.Tensor] = []
        for o in self._outs:
            assert o.grad is not None
            gc.append(o.grad[self._g])
        seq = (self.xb, gc)
        self.xb, self._outs = [], []
        return seq


def _lag_matrices(
    xb: list[torch.Tensor], gc: list[torch.Tensor], max_lag: int
) -> list[torch.Tensor]:
    """`M_k = sum_t xb(t)^T gc(t + k)` over one sequence, in float64."""
    d = int(xb[0].shape[1])
    out = [torch.zeros(d, d, dtype=torch.float64) for _ in range(max_lag + 1)]
    x64 = [t.double() for t in xb]
    g64 = [t.double() for t in gc]
    for k in range(max_lag + 1):
        for t in range(len(x64) - k):
            out[k] += x64[t].T @ g64[t + k]
    return out


def _lag_set(
    model: TaijiEventGraphV7, batches: list[torch.Tensor], *, group: int, max_lag: int
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Per-batch-mean lag matrices `[M_0 .. M_max_lag]` of one group, and the mean `grad W_w`."""
    core = model.event_core
    d = int(core.d_model)
    spy = _StepSpy(core, group)
    lags: list[torch.Tensor] | None = None
    grad_m0 = torch.zeros(d, d, dtype=torch.float64)
    model.train()
    with spy:
        for xb in batches:
            model.zero_grad(set_to_none=True)
            _loss(model, xb).backward()
            model.gates.clear_pending_leaves()
            mats = _lag_matrices(*spy.take(), max_lag)
            lags = mats if lags is None else [a + b for a, b in zip(lags, mats, strict=True)]
            assert core.W_w.grad is not None
            grad_m0 += core.W_w.grad[group].double()
    assert lags is not None
    n = float(len(batches))
    return [m / n for m in lags], grad_m0 / n


def _loop_sum(lags: list[torch.Tensor]) -> torch.Tensor:
    """`sum_k h_k M_k`: the credit a newborn actually receives through its own loop."""
    total = torch.zeros_like(lags[0])
    for h_k, mat in zip(birth_loop_kernel(len(lags) - 1), lags, strict=True):
        total += h_k * mat
    return total


def _credit_readings(
    lags: list[torch.Tensor], grad_m0: torch.Tensor, *, group: int, k_new: int
) -> dict[str, Any]:
    """Spectrum / lag / subspace readings of the birth credit on one set of batches."""
    m0, m_eff = lags[0], _loop_sum(lags)
    d = int(m0.shape[0])
    _, s0, vh0 = torch.linalg.svd(m0, full_matrices=False)
    _, s_eff, vh_eff = torch.linalg.svd(m_eff, full_matrices=False)
    top, top_eff = vh0[:k_new].T, vh_eff[:k_new].T
    per_dir = float(s0.pow(2).sum()) / d  # E ||M_0 p||^2 for a random unit direction
    return {
        "group": group,
        "lag_norm_ratio": [round(float(m.norm() / m0.norm()), 4) for m in lags],
        "m0_vs_grad_ww_cos": round(float(_cos(m0, grad_m0)), 6),
        "top_energy_frac": round(float(s0[:k_new].pow(2).sum() / s0.pow(2).sum()), 4),
        "credit_concentration": [round(float(v) / per_dir, 2) for v in s0[:k_new].pow(2)],
        "meff_over_m0_norm": round(float(m_eff.norm() / m0.norm()), 4),
        "meff_top_energy_frac": round(float(s_eff[:k_new].pow(2).sum() / s_eff.pow(2).sum()), 4),
        "matched_cos_m0_meff": [round(abs(float(a)), 4) for a in (top * top_eff).sum(0)],
        "subspace_overlap": round(float((top.T @ top_eff).norm() ** 2 / k_new), 4),
        "s0_top": [round(float(v), 6) for v in s0[:k_new]],
    }


def _newborn_views(model: TaijiEventGraphV7, axis: str, group: int, k_new: int) -> list[View]:
    """What growth just created: the new units' slices, or every parameter of a new block."""
    core = model.event_core
    if axis == "units":
        hi = int(core.u_counts[group])
        sl, full = slice(hi - k_new, hi), slice(None)
        return [
            ("R", core.R, (group, full, sl)),
            ("P", core.P, (group, sl, full)),
            ("C_proj", core.C_proj, (group, full, sl)),
            ("W_in", core.W_in, (group, full, sl)),
            ("W_out", core.W_out, (group, sl, full)),
        ]
    blocks = model.serial_stages if axis == "serial_stage" else model.expr_plane.expr_layers
    return [(name, p, ()) for name, p in blocks[-1].named_parameters()]


def _backward_once(model: TaijiEventGraphV7, xb: torch.Tensor) -> dict[tuple[str, int], float]:
    model.zero_grad(set_to_none=True)
    _loss(model, xb).backward()
    sens = model.gates.collect_sensitivity_grads()
    model.gates.clear_pending_leaves()
    return sens


def _view_grad(p: torch.nn.Parameter, idx: tuple[Any, ...]) -> torch.Tensor:
    """A view's gradient, in float64; a parameter outside the graph has none, i.e. zero."""
    if p.grad is None:
        return torch.zeros_like(p.detach()[idx]).to(torch.float64)
    return p.grad[idx].to(torch.float64)


def _birth_gradients(
    model: TaijiEventGraphV7, views: list[View], batches: list[torch.Tensor]
) -> tuple[torch.Tensor, dict[tuple[str, int], float]]:
    """Per-batch gradient of the newborn parameters (rows) and the mean gate sensitivities."""
    rows: list[torch.Tensor] = []
    sens_sum: dict[tuple[str, int], float] = {}
    model.train()
    for xb in batches:
        for key, val in _backward_once(model, xb).items():
            sens_sum[key] = sens_sum.get(key, 0.0) + float(val)
        rows.append(torch.cat([_view_grad(p, idx).reshape(-1) for _, p, idx in views]).clone())
    n = float(len(batches))
    return torch.stack(rows), {k: v / n for k, v in sens_sum.items()}


def _apply(views: list[View], snap: list[torch.Tensor], delta: torch.Tensor | None) -> None:
    """Shift every newborn view by `delta` (`None` restores the birth snapshot)."""
    with torch.no_grad():
        offset = 0
        for (_, p, idx), birth in zip(views, snap, strict=True):
            target = p.data[idx]
            if delta is None:
                target.copy_(birth)
            else:
                n = target.numel()
                target.copy_((birth + delta[offset : offset + n].view_as(target)).to(target.dtype))
                offset += n


def _probe(
    model: TaijiEventGraphV7,
    views: list[View],
    snap: list[torch.Tensor],
    batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    alphas: list[float],
    sens_key: tuple[str, int],
) -> tuple[dict[str, Any], torch.Tensor]:
    """Readings A and B for one birth; the model is left exactly as it was born."""
    grads, sens_birth = _birth_gradients(model, views, batches)
    val_grads, _ = _birth_gradients(model, views, val_batches)
    mean_g, mean_val = grads.mean(dim=0), val_grads.mean(dim=0)
    adam_dir = mean_g / (grads.pow(2).mean(dim=0).sqrt() + 1e-12)
    out: dict[str, Any] = {
        "n_newborn_params": int(mean_g.numel()),
        "coherent_norm": float(mean_g.norm()),
        "batch_snr": float(mean_g.norm() / grads.norm(dim=1).mean()),
        "val_over_train_coherent": float(mean_val.norm() / mean_g.norm()),
        "birth_sensitivity": sens_birth.get(sens_key),
        "probe": {},
    }
    val_birth = _mean_loss(model, val_batches)
    out["val_birth"] = val_birth
    for name, direction in (("grad", mean_g), ("adam", adam_dir)):
        unit = direction / direction.norm()
        first_order = float(unit @ mean_val)  # d(val)/d(alpha) along -unit, to first order
        for alpha in alphas:
            _apply(views, snap, -float(alpha) * unit)
            sens_after = [_backward_once(model, xb).get(sens_key) for xb in batches[:4]]
            out["probe"][f"{name}@{alpha:g}"] = {
                "dval": round(_mean_loss(model, val_batches) - val_birth, 8),
                "dval_first_order": round(-float(alpha) * first_order, 8),
                "sens_after": (
                    None
                    if sens_key not in sens_birth
                    else sum(v for v in sens_after if v is not None) / len(sens_after)
                ),
            }
    _apply(views, snap, None)
    return out, mean_g


def _measure(
    capsule: dict[str, Any],
    *,
    axis: str,
    mode: str,
    cfg: dict[str, Any],
    seed: int,
    group: int,
    k_new: int,
    batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    alphas: list[float],
    m0: torch.Tensor | None,
    m_eff: torch.Tensor | None,
) -> dict[str, Any]:
    """One birth on a fresh copy of the checkpoint, measured on the shared batches."""
    model = TaijiEventGraphV7.from_capsule(copy.deepcopy(capsule), device=torch.device("cpu"))
    ctrl = V7GrowthController(model.event_core.n_groups, V7GrowthConfig(**cfg))
    if axis == "units":
        if m0 is not None:
            ctrl.group_stats[group].static_credit_mat = m0.float()
        decision = V7GrowthDecision(
            should_grow=True, reason="bench", axis=axis, deltas={group: k_new}
        )
        new_idx = -1
    else:
        decision = V7GrowthDecision(should_grow=True, reason="bench", axis=axis)
    applied = ctrl.apply_growth_plan(model, decision, seed=seed)
    blocks = model.serial_stages if axis == "serial_stage" else model.expr_plane.expr_layers
    new_idx = (len(blocks) - 1) if axis != "units" else -1
    views = _newborn_views(model, axis, group, k_new)
    snap = [p[idx].detach().clone() for _, p, idx in views]
    probe, mean_g = _probe(model, views, snap, batches, val_batches, alphas, (axis, new_idx))
    res: dict[str, Any] = {
        "axis": axis,
        "mode": mode,
        "unit_birth": applied.get("unit_birth", {}).get(str(group)),
        **probe,
    }
    if axis == "units" and m_eff is not None:
        # Independent check of the birth-gradient formula on the live network.
        core = model.event_core
        d = int(core.d_model)
        actual = mean_g[: d * k_new].view(d, k_new)
        p_rows = core.P.data[group, -k_new:, :].to(torch.float64)
        pred = ONE_MINUS_C_AT_BIRTH * (m_eff @ p_rows.T)
        res["birth_gradient_formula"] = {
            "cos": round(float(_cos(actual, pred)), 6),
            "norm_ratio": round(float(actual.norm() / pred.norm()), 6),
        }
    return res


def _train_steps(
    model: TaijiEventGraphV7,
    optimizer: torch.optim.Optimizer,
    warmup: V7ParamGroupWarmupManager,
    batches: list[torch.Tensor],
    lr: float,
    *,
    apply_group_lrs: bool = False,
) -> None:
    """The stage-1 optimizer step, as the training script applies it: clip, AdamW, warmup.

    `apply_group_lrs` mirrors the script's per-step write of the managed newborn groups'
    (catch-up) LRs right before the step; without it those groups keep whatever LR they had.
    """
    model.train()
    for xb in batches:
        _backward_once(model, xb)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if apply_group_lrs:
            warmup.apply_group_lrs(lr)
        warmup.snapshot_pre_step()
        optimizer.step()
        warmup.step(lr)


def _removed_val(
    model: TaijiEventGraphV7,
    axis: str | None,
    group: int,
    k_new: int,
    val_batches: list[torch.Tensor],
) -> float | None:
    """Val after really pruning what a units birth added; the cost of losing the cohort as it is.

    Arms drift apart on their own within tens of steps (val jitter of a few 1e-4), so a birth's
    realised value is read inside one trajectory, by removing its cohort through the training
    prune op on a copy. `None` for the control and for the axes without such an op.
    """
    if axis != "units":
        return None
    pruned = copy.deepcopy(model)
    scores = torch.zeros(int(pruned.event_core.u_counts[group]))
    scores[-k_new:] = -1.0
    pruned.prune_units_equal_standing_(group, scores, prune_k=k_new, min_units=1)
    return _mean_loss(pruned, val_batches)


def _short_horizon(
    base: TaijiEventGraphV7,
    base_optimizer: torch.optim.Optimizer,
    *,
    axis: str | None,
    mode: str,
    cfg: dict[str, Any],
    seed: int,
    group: int,
    k_new: int,
    batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    read_every: int,
    m0: torch.Tensor | None,
    peak_lr: float | None = None,
    catchup: bool = True,
) -> dict[str, Any]:
    """Reading D for one arm (`axis=None` is the no-birth control): val read every `read_every` steps.

    Every arm is a copy of the resumed model with its Adam moments carried over by the
    training script's own rebuild, so arms differ by the birth alone. Each reading also
    records `remove_dval`, what losing the newborn cohort would cost at that moment.
    `catchup` mirrors the script's late-birth catch-up LR (needs `peak_lr`).
    """
    model = copy.deepcopy(base)
    warmup = V7ParamGroupWarmupManager(default_warmup_steps=warmup_steps)
    registered = 0
    decision: V7GrowthDecision | None = None
    applied: dict[str, Any] = {}
    if axis is not None:
        ctrl = V7GrowthController(model.event_core.n_groups, V7GrowthConfig(**cfg))
        if axis == "units":
            if m0 is not None:
                ctrl.group_stats[group].static_credit_mat = m0.float()
            decision = V7GrowthDecision(
                should_grow=True, reason="bench", axis=axis, deltas={group: k_new}
            )
        else:
            decision = V7GrowthDecision(should_grow=True, reason="bench", axis=axis)
        applied = ctrl.apply_growth_plan(model, decision, seed=seed)
    optimizer = _rebuild_adamw_preserving_state_v7(
        base_optimizer,
        list(base.named_parameters()),
        model,
        lr=lr,
        weight_decay=weight_decay,
    )
    if decision is not None:
        old_shapes = {name: tuple(p.shape) for name, p in base.named_parameters()}
        registered = _register_growth_warmup_v7(
            warmup,
            old_shapes,
            model,
            decision,
            applied,
            warmup_steps=warmup_steps,
            optimizer=optimizer if catchup else None,
            cur_lr=lr if catchup else None,
            peak_lr=peak_lr if catchup else None,
        )
    boost = V7ParamGroupWarmupManager.compute_catchup_boost(lr, peak_lr or 0.0) if catchup else 1.0

    def read() -> tuple[float, float | None]:
        intact = round(_mean_loss(model, val_batches), 6)
        removed = _removed_val(model, axis, group, k_new, val_batches)
        return intact, removed

    val0, rm0 = read()
    vals, removed, steps = [val0], [rm0], [0]
    for i, xb in enumerate(batches, start=1):
        _train_steps(model, optimizer, warmup, [xb], lr, apply_group_lrs=catchup)
        if i % read_every == 0 or i == len(batches):
            val_i, rm_i = read()
            vals.append(val_i)
            removed.append(rm_i)
            steps.append(i)
    return {
        "axis": axis,
        "mode": mode,
        "seed": seed,
        "catchup": catchup,
        "boost_mult": round(boost, 4),
        "warmup_registered": registered,
        "params_with_moments": sum(1 for p in optimizer.state.values() if p),
        "steps": steps,
        "val": vals,
        "dval": [round(v - vals[0], 8) for v in vals],
        "remove_dval": [
            None if r is None else round(r - v, 8) for r, v in zip(removed, vals, strict=True)
        ],
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", type=Path, default=Path("data/v7_stage1_r2_local_16k/latest_v7.pt"))
    p.add_argument(
        "--train-bin", type=Path, default=Path("data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin")
    )
    p.add_argument(
        "--val-bin", type=Path, default=Path("data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin")
    )
    p.add_argument("--out", type=Path, default=None, help="append one JSON line per reading")
    p.add_argument(
        "--axes",
        nargs="+",
        default=["units", "serial_stage", "expr_layer"],
        choices=["units", "serial_stage", "expr_layer"],
    )
    p.add_argument("--modes", nargs="+", default=None, help="subset of each axis's modes")
    p.add_argument("--group", type=int, default=1, help="group that grows on the units axis")
    p.add_argument("--k-new", type=int, default=8)
    p.add_argument("--max-lag", type=int, default=24)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--alphas-units", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    p.add_argument("--alphas-macro", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--train-steps", type=int, default=0, help="also run reading D for this many steps"
    )
    p.add_argument("--train-read-every", type=int, default=50)
    p.add_argument(
        "--train-seeds", type=int, nargs="+", default=[0, 1], help="seeds per birth mode"
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="reading D weight decay when the checkpoint has no optimizer state",
    )
    p.add_argument(
        "--warmup-steps", type=int, default=300, help="newborn slice warmup of reading D"
    )
    p.add_argument(
        "--no-catchup",
        action="store_true",
        help="reading D without the script's late-birth catch-up LR (the pre-parity behaviour)",
    )
    p.add_argument(
        "--peak-lr",
        type=float,
        default=None,
        help="peak LR the catch-up targets (default: the checkpoint's schedule state)",
    )
    p.add_argument("--horizon-only", action="store_true", help="skip readings A-C")
    return p.parse_args()


def _print_summary(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if "short_horizon" in row:
            for arm in row["short_horizon"]:
                path = ", ".join(
                    f"{s}:{dv:+.2e}" for s, dv in zip(arm["steps"], arm["dval"], strict=True)
                )
                lost = ", ".join(
                    f"{s}:{'n/a' if r is None else format(r, '+.2e')}"
                    for s, r in zip(arm["steps"], arm["remove_dval"], strict=True)
                )
                print(
                    f"[steps/{arm['axis']}/{arm['mode']}/seed{arm['seed']}] "
                    f"catchup={arm.get('catchup')} boost={arm.get('boost_mult')} "
                    f"val0={arm['val'][0]:.6f} warmup={arm['warmup_registered']} "
                    f"dval {path}\n    remove_dval {lost} ({arm.get('seconds')}s)",
                    flush=True,
                )
            continue
        if "credit_structure" in row:
            c = row["credit_structure"]
            print(
                f"[credit] group={c['group']} ||M_k||/||M_0||={c['lag_norm_ratio'][:6]} "
                f"cos(M_0, grad W_w)={c['m0_vs_grad_ww_cos']} ({row['credit_structure']['seconds']}s)",
                flush=True,
            )
            print(
                f"[credit] top energy={c['top_energy_frac']} "
                f"concentration={c['credit_concentration']}",
                flush=True,
            )
            print(
                f"[credit] ||M_eff||/||M_0||={c['meff_over_m0_norm']} "
                f"matched cos={c['matched_cos_m0_meff']} "
                f"subspace overlap={c['subspace_overlap']}",
                flush=True,
            )
            continue
        if "axis" not in row:
            continue
        print(
            f"[{row['axis']}/{row['mode']}] |E g|={row['coherent_norm']:.3e} "
            f"snr={row['batch_snr']:.3f} val/train={row['val_over_train_coherent']:.3f} "
            f"sens_birth={row['birth_sensitivity']} "
            f"({row.get('seconds')}s)",
            flush=True,
        )
        for key, reading in sorted(row["probe"].items()):
            first = reading["dval_first_order"]
            ratio = reading["dval"] / first if first else float("nan")
            print(
                f"    {key:<11} dval={reading['dval']:+.3e} "
                f"(first-order {first:+.2e}, x{ratio:.2f}) sens_after={reading['sens_after']}",
                flush=True,
            )
        if "birth_gradient_formula" in row:
            print(f"    formula check: {row['birth_gradient_formula']}", flush=True)


def main() -> None:
    args = _parse_args()
    torch.set_num_threads(max(1, int(args.threads)))
    torch.manual_seed(int(args.seed))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    capsule = ck["capsule"]
    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    val_select, _ = _split_val_memmap(val_data, int(args.seq_len))
    common = {"batch_size": int(args.batch_size), "seq_len": int(args.seq_len)}
    batches = _fixed_batches(train_data, n=int(args.batches), seed=int(args.seed), **common)
    val_batches = _fixed_batches(
        val_select, n=int(args.val_batches), seed=int(args.seed) + 1, **common
    )
    # Credit directions are fitted on the first half and every gradient is measured on the
    # second half: a direction cannot look coherent by memorising its own fit batches.
    half = max(1, len(batches) // 2)
    fit_batches, measure_batches = batches[:half], batches[half:]
    lr_st = ck.get("lr_schedule_state") or {}
    live_lr = _compute_scheduled_lr(
        int(lr_st.get("sched_step", 0)),
        int(lr_st.get("total_steps", 1)),
        int(lr_st.get("warmup_steps", 0)),
        float(lr_st.get("peak_lr", 0.0)),
        float(lr_st.get("min_lr", 0.0)),
    )
    probe_model = TaijiEventGraphV7.from_capsule(copy.deepcopy(capsule), device=torch.device("cpu"))
    rows: list[dict[str, Any]] = [
        {
            "meta": {
                "ckpt": str(args.ckpt),
                "opt_step": int(ck.get("opt_step", 0)),
                "val_loss": float(ck.get("val_loss", float("nan"))),
                "live_lr": live_lr,
                "topology": probe_model.topology_summary(),
                "units": [int(u) for u in probe_model.event_core.u_counts],
                "fit_batches": len(fit_batches),
                "measure_batches": len(measure_batches),
                "val_batches": int(args.val_batches),
                **common,
            }
        }
    ]
    m0 = m_eff = None
    if "units" in args.axes:
        t0 = time.perf_counter()
        lag_kw: dict[str, int] = {"group": int(args.group), "max_lag": int(args.max_lag)}
        lags_fit, grad_fit = _lag_set(probe_model, fit_batches, **lag_kw)
        structure = _credit_readings(
            lags_fit, grad_fit, group=int(args.group), k_new=int(args.k_new)
        )
        m0 = lags_fit[0]
        m_eff = _loop_sum(_lag_set(probe_model, measure_batches, **lag_kw)[0])
        structure["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append({"credit_structure": structure})
        _print_summary(rows[-1:])
    del probe_model
    for axis in ([] if args.horizon_only else args.axes):
        modes = UNIT_MODES if axis == "units" else MACRO_MODES
        alphas = [float(a) for a in (args.alphas_units if axis == "units" else args.alphas_macro)]
        for mode, cfg in modes.items():
            if args.modes and mode not in args.modes:
                continue
            t0 = time.perf_counter()
            row = _measure(
                capsule,
                axis=axis,
                mode=mode,
                cfg=cfg,
                seed=int(args.seed),
                group=int(args.group),
                k_new=int(args.k_new),
                batches=measure_batches,
                val_batches=val_batches,
                alphas=alphas,
                m0=m0,
                m_eff=m_eff,
            )
            row["seconds"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
            _print_summary(rows[-1:])
    if int(args.train_steps) > 0:
        # One stream for every arm, disjoint from the fit and measure batches.
        stream = _fixed_batches(
            train_data, n=int(args.train_steps), seed=int(args.seed) + 101, **common
        )
        # A true resume: the checkpoint's own Adam moments, else a fresh optimizer.
        base = TaijiEventGraphV7.from_capsule(copy.deepcopy(capsule), device=torch.device("cpu"))
        base_optimizer = torch.optim.AdamW(
            base.parameters(), lr=live_lr, weight_decay=float(args.weight_decay)
        )
        saved = ck.get("optimizer_state_dict")
        if isinstance(saved, dict):
            base_optimizer.load_state_dict(saved)
        group_kw = base_optimizer.param_groups[0]
        arm_kw: dict[str, Any] = {
            "base": base,
            "base_optimizer": base_optimizer,
            "group": int(args.group),
            "k_new": int(args.k_new),
            "batches": stream,
            "val_batches": val_batches,
            "lr": float(group_kw["lr"]),
            "weight_decay": float(group_kw["weight_decay"]),
            "warmup_steps": int(args.warmup_steps),
            "read_every": int(args.train_read_every),
            "m0": m0,
            "peak_lr": (
                float(args.peak_lr)
                if args.peak_lr is not None
                else float((ck.get("lr_schedule_state") or {}).get("peak_lr", 0.0))
            ),
            "catchup": not bool(args.no_catchup),
        }
        arms: list[dict[str, Any]] = []

        def run_arm(**kw: Any) -> None:
            t0 = time.perf_counter()
            arm = _short_horizon(**arm_kw, **kw)
            arm["seconds"] = round(time.perf_counter() - t0, 1)
            arms.append(arm)
            _print_summary([{"short_horizon": [arm]}])

        run_arm(axis=None, mode="control", cfg={}, seed=int(args.seed))
        for axis in args.axes:
            for mode, cfg in (UNIT_MODES if axis == "units" else MACRO_MODES).items():
                if args.modes and mode not in args.modes:
                    continue
                for seed in args.train_seeds:
                    run_arm(axis=axis, mode=mode, cfg=cfg, seed=int(seed))
        rows.append(
            {
                "horizon": {
                    "optimizer": "checkpoint" if isinstance(saved, dict) else "fresh",
                    "catchup": bool(arm_kw["catchup"]),
                    "peak_lr": arm_kw["peak_lr"],
                    "steps": int(args.train_steps),
                    "read_every": int(args.train_read_every),
                    "seeds": [int(s) for s in args.train_seeds],
                    "lr": arm_kw["lr"],
                    "weight_decay": arm_kw["weight_decay"],
                    "warmup_steps": int(args.warmup_steps),
                    "stream_seed": int(args.seed) + 101,
                    **common,
                },
                "short_horizon": arms,
            }
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
