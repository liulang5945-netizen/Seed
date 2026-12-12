"""Stage-A0 four-arm bench (DESIGN-TAIJI-V8_20261212 v1.5, section 6).

The question A0 answers: can a P-side credit antisymmetric split differentiate where
the R-side split locked?  The lock is two generations deep (U2 D-120 and V7
`split_vs_rscale`, pair correlation 0.985..0.992 and cos 0.9984), and Theorem 1 breaks
it by moving the perturbation from the input edge to the readout: `r_+ = r_- = r_*`
(exact clone), `p_+- = 1/2 p_* +- alpha d_p`, `W_out` halved on both rows.

Arms (one checkpoint, one batch stream, one reading cadence, knobs frozen below):

  ctrl_nosplit    no birth; the trajectory baseline.
  v7_split_R      the frozen operator `grow_units_split_` (R +- eps, P/W_out halved),
                  top-Fisher sources, sym_eps 0.03, no boost, no moment inheritance.
  v7_rscale       the controller credit birth with `unit_r_scale` (ac9d2b6dd semantics).
  v8_split_P_lr   Theorem 1 + moment inheritance (Z-dynamics side x0.5/x0.25, readout
                  side x1.0/x1.0, BOTH twins - design section 4.2, v1.5 R25/R26) and a
                  twin-slice LR boost (post-step delta scaling through
                  `V7ParamGroupWarmupManager.register_slice_mask`, cosine decay to 1x).

The probe LR is a pre-registered instrument parameter (`--lr`, default 1e-4 = the
rate-law calibration LR of design section 4.1): the endpoint contributes the weight
state, and the endpoint's own live LR (~2e-5, cosine tail) would make 2,000 steps of
3x boost move `|Delta r| ~ 0.09`, a pure-LR false negative.  The differentiation
prediction is the FORMULA `cos(t) = (|r|^2 - |Dr|^2/4)/(|r|^2 + |Dr|^2/4)` with
`|Dr| = lr * boost * SNR_a * t`; SNR_a is measured at birth (even/odd coherence of
the antisymmetric twin-input-gradient on disjoint measure batches) so the number
updates with the endpoint state instead of reusing the 50,681 calibration 0.731.

Readings every `--read-every` steps (plus t=0): per-batch val; per-pair
`cos(r_+, r_-)` and twin R norms; cohort `merge_dval` with its batch-paired SE and
the v1.5 R29 floor `eps_noise = max(eps_fp, 2*SE)` (merge = sum P/W_out, mean the
Z-dynamics params, retire the child slot through the production prune); `remove_dval`
for the cohort and per twin (production prune on copies); `fisher_ratio` by the
controller's weight-norm-sq fallback (mode string recorded); at t=0 the INV-1
relative forward identity against the un-split base.

Fit / measure / train / val batches are disjoint (seeds 0 / 0 / 101 / 1).  Evidence
lines append to `--out`, a NEW-stage filename per the ledger's evidence-file rule;
never reuse `split_vs_rscale.*`.  Read-only for the frozen `taiji/v7` package: the
P-split, inheritance, merge and boost below live entirely at bench level, and only
the package's public ops are called.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.training.bench_v7_growth_birth import (
    _backward_once,
    _cos,
    _fixed_batches,
    _lag_set,
    _loop_sum,
    _loss,
    _train_steps,
)
from scripts.training.distill_v4_to_v5_stage1 import (
    _compute_scheduled_lr,
    _split_val_memmap,
)
from scripts.training.distill_v6_to_v7_stage1 import _rebuild_adamw_preserving_state_v7
from taiji.v7 import (
    TaijiEventGraphV7,
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
)

# Per-unit parameter layout of the event core: which named parameter carries a unit
# slot on its LAST axis (the Z-dynamics side, whose twin gradient is half the parent's
# through dL/dZ_+- = 1/2 delta p_*^T + antisym) and which carries it on axis 1 (the
# readout side, whose twin gradient equals the parent's full).  Design section 4.2,
# completed per the same derivation: R, C_proj, M_z, W_in, c_bias, b_raw, eta_raw and
# both gammas all sit on the half-gradient side.
HALF_CLASS = (
    "R",
    "C_proj",
    "M_z",
    "W_in",
    "c_bias",
    "b_raw",
    "eta_raw",
    "gamma_z_raw",
    "gamma_a_raw",
)
FULL_CLASS = ("P", "W_out")

ARMS = ("ctrl_nosplit", "v7_split_R", "v7_rscale", "v8_split_P_lr")


def _unit_slot(p: torch.Tensor, g: int, u: int) -> tuple[Any, ...]:
    """Index tuple of unit `u`'s slot on a packed unit parameter: 3D `[G, X, u]` per-unit
    columns carry `(g, :, u)`; 2D `[G, u]` per-unit vectors carry `(g, u)`; readout rows
    on axis 1 carry `(g, u, :)`."""
    if p.ndim >= 3:
        return (g, slice(None), u)
    return (g, u)


@torch.no_grad()
def _per_batch_losses(model: TaijiEventGraphV7, batches: list[torch.Tensor]) -> list[float]:
    """Per-batch val losses (the paired-SE instrument); eval mode restored after."""
    was_tr = model.training
    model.eval()
    out = [float(_loss(model, xb).item()) for xb in batches]
    model.train(was_tr)
    return out


@torch.no_grad()
def _fisher_scores_fallback(core: Any, g: int) -> torch.Tensor:
    """Mirror of `V7GrowthController.get_unit_fisher_scores` weight-norm-sq fallback."""
    u_g = int(core.u_counts[g])
    r_g = int(core.r_counts[g])
    w_in = core.R.data[g, :, :u_g].float().norm(dim=0) + core.W_in.data[g, :r_g, :u_g].float().norm(
        dim=0
    )
    w_out = core.P.data[g, :u_g, :].float().norm(dim=1) + core.W_out.data[
        g, :u_g, :r_g
    ].float().norm(dim=1)
    return (w_in * w_out).pow(2)


def _top_sources(core: Any, g: int, k: int) -> list[int]:
    """Top-k units by the fallback Fisher: the earned parents (22.5.0 A-parent precedent)."""
    scores = _fisher_scores_fallback(core, g)
    k_eff = max(1, min(int(k), int(core.u_counts[g])))
    return torch.topk(scores, k_eff).indices.tolist()


def _pad_unit_axis_(core: Any, g: int, new_max: int) -> None:
    """Grow `u_max` with the frozen op's own padding semantics (prefix copy + fill)."""
    old_max = int(core.u_max)
    if new_max <= old_max:
        return
    dev, dt = core.R.device, core.R.dtype

    def _pad_last(p: torch.nn.Parameter, fill: float) -> torch.nn.Parameter:
        out = torch.full((*p.shape[:-1], new_max), fill, device=dev, dtype=dt)
        out[..., :old_max].copy_(p.detach())
        return torch.nn.Parameter(out)

    def _pad_dim1(p: torch.nn.Parameter, fill: float) -> torch.nn.Parameter:
        out = torch.full((p.shape[0], new_max, *p.shape[2:]), fill, device=dev, dtype=dt)
        out[:, :old_max, ...].copy_(p.detach())
        return torch.nn.Parameter(out)

    core.R = _pad_last(core.R, 0.0)
    core.C_proj = _pad_last(core.C_proj, 0.0)
    core.M_z = _pad_last(core.M_z, 0.0)
    core.W_in = _pad_last(core.W_in, 0.0)
    core.W_out = _pad_dim1(core.W_out, 0.0)
    core.P = _pad_dim1(core.P, 0.0)
    core.c_bias = _pad_last(core.c_bias, 0.0)
    core.b_raw = _pad_last(core.b_raw, 0.0)
    core.eta_raw = _pad_last(core.eta_raw, -1.0)
    gamma_fill = float(core._init_gamma_logits[g]) if hasattr(core, "_init_gamma_logits") else 0.0
    core.gamma_z_raw = _pad_last(core.gamma_z_raw, gamma_fill)
    core.gamma_a_raw = _pad_last(core.gamma_a_raw, gamma_fill)
    core.u_max = new_max


@torch.no_grad()
def _d_p_directions(
    core: Any, g: int, sources: list[int], m_eff: torch.Tensor
) -> list[torch.Tensor]:
    """One p-space credit direction per pair: the j-th top right-singular direction of
    `M_eff` (float64 SVD, the same matrix the birth gradient uses), Gram-Schmidt
    orthogonalised against that pair's own `p_*` and normalised (design section 4.1)."""
    _, _, vh = torch.linalg.svd(m_eff.detach().double(), full_matrices=False)
    out: list[torch.Tensor] = []
    for j, s in enumerate(sources):
        cand = vh[min(j, vh.shape[0] - 1)].to(core.P.dtype)
        p_star = core.P.data[g, s].clone()
        proj = float(p_star @ cand) / max(float(p_star @ p_star), 1e-12)
        cand = cand - proj * p_star
        cand = cand / max(float(cand.norm()), 1e-12)
        out.append(cand)
    return out


@torch.no_grad()
def _split_p_(
    model: TaijiEventGraphV7,
    g: int,
    sources: list[int],
    d_dirs: list[torch.Tensor],
    *,
    alpha_frac: float,
) -> list[dict[str, Any]]:
    """Theorem 1 in place: exact R clone, `p_+- = 1/2 p_* +- alpha d_p`, W_out halved.

    Mirrors the frozen `grow_units_split_` padding and clone list exactly (so the
    production rebuild / prune / merge paths stay applicable), but the antisymmetric
    perturbation lives on the readout row, not the input edge, and `R` is cloned
    untouched.  Returns one record per pair with `(src, dst, alpha, d_p)`.
    """
    core = model.event_core
    old_u = int(core.u_counts[g])
    k = len(sources)
    _pad_unit_axis_(core, g, max(int(core.u_max), old_u + k))
    recs: list[dict[str, Any]] = []
    for j, s in enumerate(sources):
        dst = old_u + j
        for p, idx_src, idx_dst in (
            (core.R, (g, slice(None), s), (g, slice(None), dst)),
            (core.C_proj, (g, slice(None), s), (g, slice(None), dst)),
            (core.M_z, (g, slice(None), s), (g, slice(None), dst)),
            (core.W_in, (g, slice(None), s), (g, slice(None), dst)),
            (core.c_bias, (g, s), (g, dst)),
            (core.b_raw, (g, s), (g, dst)),
            (core.eta_raw, (g, s), (g, dst)),
            (core.gamma_z_raw, (g, s), (g, dst)),
            (core.gamma_a_raw, (g, s), (g, dst)),
        ):
            p.data[idx_dst].copy_(p.data[idx_src])
        p_star = core.P.data[g, s].clone()
        alpha = float(alpha_frac) * float(p_star.norm())
        d_p = d_dirs[j]
        core.P.data[g, s].copy_(0.5 * p_star + alpha * d_p)
        core.P.data[g, dst].copy_(0.5 * p_star - alpha * d_p)
        w_star = core.W_out.data[g, s].clone()
        core.W_out.data[g, s].copy_(0.5 * w_star)
        core.W_out.data[g, dst].copy_(0.5 * w_star)
        core.unit_ids[g].extend([f"v8s/{j}"])
        recs.append({"src": int(s), "dst": int(dst), "alpha": round(alpha, 6), "d_p": d_p.clone()})
    core.u_counts[g] = old_u + k
    return recs


@torch.no_grad()
def _inherit_twin_moments(
    optimizer: torch.optim.Optimizer, core: Any, g: int, recs: list[dict[str, Any]]
) -> int:
    """Both twins inherit the parent slot's Adam moments (design section 4.2, R25/R26).

    Z-dynamics side (HALF_CLASS): `(m, v) <- (0.5 m_*, 0.25 v_*)` on BOTH slots - the
    induction-consistent scaling for a half-gradient stream, so `m/sqrt(v)` keeps the
    parent's effective step and no v-inertia transient appears.  Readout side
    (FULL_CLASS): the child copies the parent slot as-is (1.0/1.0); each twin's
    readout gradient equals the parent's full gradient, so both branches continue the
    parent's readout trajectory and the pair's equivalent sum drifts at 2x by design.
    """
    touched = 0
    for name, p in core.named_parameters():
        st = optimizer.state.get(p)
        if not st or "exp_avg" not in st:
            continue
        m, v = st["exp_avg"], st["exp_avg_sq"]
        for rec in recs:
            s, dst = int(rec["src"]), int(rec["dst"])
            if name in HALF_CLASS:
                m_src, v_src = (
                    m[_unit_slot(m, g, s)].clone(),
                    v[_unit_slot(v, g, s)].clone(),
                )
                m[_unit_slot(m, g, s)].copy_(0.5 * m_src)
                v[_unit_slot(v, g, s)].copy_(0.25 * v_src)
                m[_unit_slot(m, g, dst)].copy_(0.5 * m_src)
                v[_unit_slot(v, g, dst)].copy_(0.25 * v_src)
                touched += 1
            elif name in FULL_CLASS:
                m[g, dst].copy_(m[g, s].clone())
                v[g, dst].copy_(v[g, s].clone())
                touched += 1
    return touched


@torch.no_grad()
def _twin_boost_masks(core: Any, g: int, recs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """One float mask per named unit parameter: 1.0 on both twin slots, 0 elsewhere."""
    masks: dict[str, torch.Tensor] = {}
    for name, p in core.named_parameters():
        if name not in HALF_CLASS and name not in FULL_CLASS:
            continue
        mask = torch.zeros_like(p.data)
        for rec in recs:
            s, dst = int(rec["src"]), int(rec["dst"])
            if name in HALF_CLASS:
                mask[_unit_slot(mask, g, s)] = 1.0
                mask[_unit_slot(mask, g, dst)] = 1.0
            else:
                mask[g, s, :] = 1.0
                mask[g, dst, :] = 1.0
        if float(mask.abs().max().item()) > 0.0:
            masks[name] = mask
    return masks


def _register_twin_boost(
    warmup: V7ParamGroupWarmupManager,
    core: Any,
    g: int,
    recs: list[dict[str, Any]],
    *,
    boost_mult: float,
    boost_steps: int,
) -> int:
    """Twin-slice LR boost through post-step delta scaling (exact for AdamW: the whole
    update is linear in lr).  Both twins get the same multiplier, so twin-twin parity
    holds while each moves at `boost_mult x` the base LR.  `ramp_steps=1` puts the full
    boost on step 1 (design section 4.2: twins are born at scale and continue the
    parent's trajectory, so the manager's default 50-step 0.1-boost ramp would
    under-move them); the cosine decay to 1x over `boost_steps` is the frozen
    `_schedule_mult` tail."""
    registered = 0
    by_name = dict(core.named_parameters())
    for name, mask in _twin_boost_masks(core, g, recs).items():
        p = by_name[name]
        warmup.register_slice_mask(
            p,
            mask,
            warmup_steps=int(boost_steps),
            boost_mult=float(boost_mult),
            ramp_steps=1,
        )
        registered += 1
    return registered


@torch.no_grad()
def _merge_pairs_copy(
    base: TaijiEventGraphV7, g: int, recs: list[dict[str, Any]]
) -> TaijiEventGraphV7:
    """A copy with every pair merged back into its parent slot: `P`/`W_out` summed,
    `R` and the Z-dynamics params averaged, the child slot retired through the
    production prune.  Exact at birth (v1.2 R5); after differentiation it is the
    rank-1 average whose loss the `merge_dval` verdict reads (v1.3 R13, v1.4 R19)."""
    m = copy.deepcopy(base)
    core = m.event_core
    for name, p in core.named_parameters():
        if name not in HALF_CLASS and name not in FULL_CLASS:
            continue
        for rec in recs:
            s, dst = int(rec["src"]), int(rec["dst"])
            if name in HALF_CLASS:
                mean = 0.5 * (
                    p.data[_unit_slot(p.data, g, s)].clone() + p.data[_unit_slot(p.data, g, dst)]
                )
                p.data[_unit_slot(p.data, g, s)].copy_(mean)
            else:
                p.data[g, s].copy_(p.data[g, s].clone() + p.data[g, dst].clone())
    scores = torch.zeros(int(core.u_counts[g]))
    for rec in recs:
        scores[int(rec["dst"])] = -1.0
    m.prune_units_equal_standing_(g, scores, prune_k=len(recs), min_units=1)
    return m


@torch.no_grad()
def _remove_units_copy(base: TaijiEventGraphV7, g: int, indices: list[int]) -> TaijiEventGraphV7:
    """A copy with exactly these unit slots pruned through the production op."""
    m = copy.deepcopy(base)
    core = m.event_core
    scores = torch.zeros(int(core.u_counts[g]))
    for i in indices:
        scores[int(i)] = -1.0
    m.prune_units_equal_standing_(g, scores, prune_k=len(indices), min_units=1)
    return m


@torch.no_grad()
def _inv1_relative(base: TaijiEventGraphV7, split: TaijiEventGraphV7, batch: torch.Tensor) -> float:
    """INV-1: `max|dlogits| / max|logits|` between the un-split base and the split copy."""
    base.eval()
    split.eval()
    with torch.no_grad():
        lb = base.forward_stage1_byte_lm(batch)
        ls = split.forward_stage1_byte_lm(batch)
    return float((ls - lb).abs().max().item() / max(float(lb.abs().max().item()), 1e-12))


@torch.no_grad()
def _pair_state(core: Any, g: int, recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-pair differentiation state: cos(r_+, r_-), twin norms, readout sums."""
    out: list[dict[str, Any]] = []
    for rec in recs:
        s, dst = int(rec["src"]), int(rec["dst"])
        rp, rm = core.R.data[g, :, s].float(), core.R.data[g, :, dst].float()
        out.append(
            {
                "cos_r": round(float(_cos(rp, rm)), 6),
                "r_plus_norm": round(float(rp.norm()), 6),
                "r_minus_norm": round(float(rm.norm()), 6),
                "p_sum_norm": round(
                    float(core.P.data[g, s].float().norm() + core.P.data[g, dst].float().norm()), 6
                ),
            }
        )
    return out


def _antisym_snr_a(
    model: TaijiEventGraphV7,
    g: int,
    recs: list[dict[str, Any]],
    batches: list[torch.Tensor],
) -> float:
    """Birth-time SNR of the antisymmetric input-gradient, pre-registered definition:

    per measure batch `b`, `a_b = grad R[g,:,s] - grad R[g,:,dst]` (the alpha and the
    2x cancel in the cosine); split the batches into disjoint even/odd halves, take
    each half's mean vector, and `SNR_a = cos(mean_even, mean_odd)`.  This is the same
    reliability style that calibrated 0.731 on the 50,681 state; the A0 prediction
    uses the value measured here, on the endpoint state.
    """
    if not recs or not batches:
        return 0.0
    core = model.event_core
    acc: list[torch.Tensor] = []
    model.train()
    for xb in batches:
        _backward_once(model, xb)
        s, dst = int(recs[0]["src"]), int(recs[0]["dst"])
        acc.append(
            core.R.grad[g, :, s].detach().double() - core.R.grad[g, :, dst].detach().double()
        )
    half = max(1, len(acc) // 2)
    even = torch.stack(acc[:half]).mean(0)
    odd = torch.stack(acc[half : 2 * half] or acc[-half:]).mean(0)
    return round(float(_cos(even, odd)), 6)


def _boost_time_integral(boost_mult: float, boost_steps: int, total_steps: int) -> float:
    """Effective boost-time of the frozen `_schedule_mult` over the window: the exact
    `sum_t mult(t)`.  The rate law integrates `lr * SNR_a` over THIS, not over
    `boost * total_steps`: A0's preregistered prediction used the naive product
    (6000 boost-steps) while the T=1000 cosine schedule actually delivers 3000 - an
    a-priori computable instrument-spec error, corrected here (A0 measured cos
    0.9914 against the corrected prediction 0.9917)."""
    return float(
        sum(
            V7ParamGroupWarmupManager._schedule_mult(
                t, max(1, int(boost_steps)), 1, max(1.0, float(boost_mult))
            )
            for t in range(1, int(total_steps) + 1)
        )
    )


def _rate_law_prediction(
    *, lr: float, boost: float, snr_a: float, steps: float, r_norm: float
) -> dict[str, float]:
    """The section-4.1 closed form as a prediction, not a constant (v1.5):

    `|Delta r| ~ lr * boost * SNR_a * steps` with `steps` carrying the schedule's
    effective boost-time (see `_boost_time_integral`), and
    `cos = (|r|^2 - |Dr|^2/4) / (|r|^2 + |Dr|^2/4)`.
    """
    dr = float(lr) * float(boost) * max(0.0, float(snr_a)) * float(steps)
    r2 = max(float(r_norm), 1e-12) ** 2
    quad = dr * dr / 4.0
    return {
        "pred_delta_r": round(dr, 6),
        "pred_cos": round((r2 - quad) / (r2 + quad), 6),
    }


def _apply_arm_birth(
    model: TaijiEventGraphV7,
    *,
    arm: str,
    group: int,
    k_new: int,
    alpha_frac: float,
    sym_eps: float,
    r_scale: float,
    m0: torch.Tensor | None,
    m_eff: torch.Tensor | None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mutate `model` (a copy of the base) per the arm; return (recs, extra).

    `recs` is the twin-pair registry for split arms (empty for the others), `extra`
    carries the r_scale arm's newborn slot range.
    """
    core = model.event_core
    old_u = int(core.u_counts[group])
    sources = _top_sources(core, group, k_new)
    recs: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    if arm == "v7_split_R":
        model.grow_units_split_(group, k_new, source_indices=sources, sym_eps=sym_eps, seed=seed)
        recs = [{"src": int(s), "dst": old_u + j, "alpha": 0.0} for j, s in enumerate(sources)]
    elif arm == "v7_rscale":
        cfg = {
            "unit_credit_init": True,
            "unit_p_scale_align": True,
            "unit_r_scale": float(r_scale),
        }
        ctrl = V7GrowthController(core.n_groups, V7GrowthConfig(**cfg))
        if m0 is not None:
            ctrl.group_stats[group].static_credit_mat = m0.float()
        decision = V7GrowthDecision(
            should_grow=True, reason="bench", axis="units", deltas={group: k_new}
        )
        ctrl.apply_growth_plan(model, decision, seed=seed)
        extra = {"newborn_lo": old_u, "newborn_hi": old_u + k_new}
    elif arm == "v8_split_P_lr":
        assert m_eff is not None, "v8_split_P_lr needs M_eff from the fit batches"
        d_dirs = _d_p_directions(core, group, sources, m_eff)
        recs = _split_p_(model, group, sources, d_dirs, alpha_frac=alpha_frac)
    return recs, extra


def _run_arm(
    base: TaijiEventGraphV7,
    base_optimizer: torch.optim.Optimizer,
    *,
    arm: str,
    group: int,
    k_new: int,
    batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    lr: float,
    weight_decay: float,
    read_every: int,
    boost_mult: float,
    boost_steps: int,
    alpha_frac: float,
    sym_eps: float,
    r_scale: float,
    m0: torch.Tensor | None,
    m_eff: torch.Tensor | None,
    seed: int,
    eps_fp: float,
) -> dict[str, Any]:
    """One A0 arm end to end: birth, optimizer rebuild (+ inheritance/boost for v8),
    `len(batches)` training steps at the probe LR, readings every `read_every`."""
    model = copy.deepcopy(base)
    core = model.event_core
    recs, extra = _apply_arm_birth(
        model,
        arm=arm,
        group=group,
        k_new=k_new,
        alpha_frac=alpha_frac,
        sym_eps=sym_eps,
        r_scale=r_scale,
        m0=m0,
        m_eff=m_eff,
        seed=seed,
    )
    optimizer = _rebuild_adamw_preserving_state_v7(
        base_optimizer,
        list(base.named_parameters()),
        model,
        lr=lr,
        weight_decay=weight_decay,
    )
    warmup = V7ParamGroupWarmupManager(default_warmup_steps=int(boost_steps))
    row: dict[str, Any] = {
        "arm": arm,
        "group": group,
        "k_new": k_new,
        "seed": seed,
        "lr": lr,
        "boost_mult": (boost_mult if arm == "v8_split_P_lr" else 1.0),
        "sources": [int(r["src"]) for r in recs] if recs else [],
    }
    if arm == "v8_split_P_lr":
        row["inherit_touched"] = _inherit_twin_moments(optimizer, core, group, recs)
        row["boost_registered"] = _register_twin_boost(
            warmup,
            core,
            group,
            recs,
            boost_mult=float(boost_mult),
            boost_steps=int(boost_steps),
        )
        row["alphas"] = [float(r["alpha"]) for r in recs]
    if arm in ("v7_split_R", "v8_split_P_lr"):
        row["inv1_rel"] = round(_inv1_relative(base, model, val_batches[0]), 8)
        row["snr_a"] = _antisym_snr_a(model, group, recs, batches[:8])
        r_norm = float(np.mean([p["r_plus_norm"] for p in _pair_state(core, group, recs)]))
        row["boost_time_integral"] = _boost_time_integral(
            row["boost_mult"], int(boost_steps), len(batches)
        )
        row.update(
            _rate_law_prediction(
                lr=lr,
                boost=1.0,
                snr_a=row["snr_a"],
                steps=row["boost_time_integral"],
                r_norm=r_norm,
            )
        )

    def cohort_slots() -> list[int]:
        if recs:
            return [int(r["dst"]) for r in recs]
        if "newborn_hi" in extra:
            return list(range(int(extra["newborn_lo"]), int(extra["newborn_hi"])))
        return []

    def read(step_idx: int) -> dict[str, Any]:
        intact = _per_batch_losses(model, val_batches)
        out: dict[str, Any] = {
            "step": step_idx,
            "val": round(float(np.mean(intact)), 6),
            "dval": round(float(np.mean(intact)) - row["val0"], 8),
        }
        fisher_now = _fisher_scores_fallback(core, group)
        med_now = max(float(fisher_now.median().item()), 1e-18)
        slots = cohort_slots()
        if slots:
            removed = _per_batch_losses(_remove_units_copy(model, group, slots), val_batches)
            out["remove_cohort_dval"] = round(float(np.mean(removed)) - out["val"], 8)
            cohort_fish = torch.tensor([float(fisher_now[i]) for i in slots])
            out["fisher_ratio_cohort"] = round(float(cohort_fish.median().item()) / med_now, 4)
        if recs:
            merged = _per_batch_losses(_merge_pairs_copy(model, group, recs), val_batches)
            d_b = [m - i for m, i in zip(merged, intact, strict=True)]
            se = float(np.std(d_b, ddof=1)) / math.sqrt(len(d_b)) if len(d_b) > 1 else 0.0
            out["merge_dval"] = round(float(np.mean(d_b)), 8)
            out["merge_se"] = round(se, 8)
            out["eps_noise"] = round(max(float(eps_fp), 2.0 * se), 8)
            out["pairs"] = _pair_state(core, group, recs)
            parents = [int(r["src"]) for r in recs]
            removed_p = _per_batch_losses(_remove_units_copy(model, group, parents), val_batches)
            out["remove_parents_dval"] = round(float(np.mean(removed_p)) - out["val"], 8)
        if "newborn_hi" in extra:
            lo, hi = int(extra["newborn_lo"]), int(extra["newborn_hi"])
            r_new = [float(core.R.data[group, :, i].float().norm()) for i in range(lo, hi)]
            out["median_r_norm_new"] = round(float(np.median(r_new)), 6)
            out["live_r_norm"] = round(
                float(core.R.data[group, :, :lo].float().norm(dim=0).median().item()), 6
            )
        return out

    t0 = time.perf_counter()
    row["val0"] = round(float(np.mean(_per_batch_losses(model, val_batches))), 6)
    readings = [read(0)]
    for i, xb in enumerate(batches, start=1):
        _train_steps(model, optimizer, warmup, [xb], lr)
        if i % read_every == 0 or i == len(batches):
            readings.append(read(i))
    row["seconds"] = round(time.perf_counter() - t0, 1)
    row["readings"] = readings
    return row


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", type=Path, default=Path("data/v7_stage1_r3_local_16k/best_v7.pt"))
    p.add_argument(
        "--train-bin", type=Path, default=Path("data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin")
    )
    p.add_argument(
        "--val-bin", type=Path, default=Path("data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin")
    )
    p.add_argument("--out", type=Path, default=Path("data/v8_a0_20261213/v8_a0_arms.jsonl"))
    p.add_argument("--arms", nargs="+", default=None, choices=ARMS)
    p.add_argument("--group", type=int, default=1)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--read-every", type=int, default=500)
    p.add_argument(
        "--lr", type=float, default=1e-4, help="pre-registered probe LR (rate-law calibration LR)"
    )
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--boost", type=float, default=3.0)
    p.add_argument("--boost-steps", type=int, default=1000)
    p.add_argument("--alpha-frac", type=float, default=0.5)
    p.add_argument("--sym-eps", type=float, default=0.03)
    p.add_argument("--r-scale", type=float, default=0.05)
    p.add_argument("--eps-fp", type=float, default=1e-5)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--max-lag", type=int, default=24)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _summarise(row: dict[str, Any]) -> str:
    """One human line per arm: the three verdict readings at every checkpoint."""
    arm = row["arm"]
    parts = [f"[{arm}] src={row.get('sources')}"]
    if "inv1_rel" in row:
        parts.append(
            f"inv1={row['inv1_rel']:.1e} snr_a={row.get('snr_a')} pred_cos={row.get('pred_cos')}"
        )
    for r in row["readings"]:
        line = f"  t={r['step']}: val={r['val']:.4f}"
        if "pairs" in r and r["pairs"]:
            line += f" cos={r['pairs'][0]['cos_r']:.4f}"
        if "merge_dval" in r:
            line += f" merge={r['merge_dval']:+.2e} eps={r.get('eps_noise', 0.0):.1e}"
        if "remove_cohort_dval" in r:
            line += f" rm={r['remove_cohort_dval']:+.2e}"
        if "fisher_ratio_cohort" in r:
            line += f" fisher={r['fisher_ratio_cohort']:.3f}"
        if "median_r_norm_new" in r:
            line += f" r_new={r['median_r_norm_new']:.3f}/{r['live_r_norm']:.2f}"
        parts.append(line)
    return "\n".join(parts)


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
    fit_batches = _fixed_batches(train_data, n=int(args.batches), seed=int(args.seed), **common)
    val_batches = _fixed_batches(
        val_select, n=int(args.val_batches), seed=int(args.seed) + 1, **common
    )
    stream = _fixed_batches(
        train_data, n=int(args.train_steps), seed=int(args.seed) + 101, **common
    )
    probe = TaijiEventGraphV7.from_capsule(copy.deepcopy(capsule), device=torch.device("cpu"))
    lags_fit, _grad_fit = _lag_set(
        probe, fit_batches, group=int(args.group), max_lag=int(args.max_lag)
    )
    m0 = lags_fit[0]
    m_eff = _loop_sum(lags_fit)
    del probe
    lr_st = ck.get("lr_schedule_state") or {}
    base = TaijiEventGraphV7.from_capsule(copy.deepcopy(capsule), device=torch.device("cpu"))
    base_optimizer = torch.optim.AdamW(
        base.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    saved = ck.get("optimizer_state_dict")
    if isinstance(saved, dict):
        base_optimizer.load_state_dict(saved)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "meta": {
            "ckpt": str(args.ckpt),
            "opt_step": int(ck.get("opt_step", 0)),
            "val_loss": float(ck.get("val_loss", float("nan"))),
            "live_lr_sched": float(
                _compute_scheduled_lr(
                    int(lr_st.get("sched_step", 0)),
                    int(lr_st.get("total_steps", 1)),
                    int(lr_st.get("warmup_steps", 0)),
                    float(lr_st.get("peak_lr", 0.0)),
                    float(lr_st.get("min_lr", 0.0)),
                )
            ),
            "probe_lr": float(args.lr),
            "topology": base.topology_summary(),
            "units": [int(u) for u in base.event_core.u_counts],
            "knobs": {
                "pairs": int(args.pairs),
                "boost": float(args.boost),
                "boost_steps": int(args.boost_steps),
                "alpha_frac": float(args.alpha_frac),
                "sym_eps": float(args.sym_eps),
                "r_scale": float(args.r_scale),
                "eps_fp": float(args.eps_fp),
                "read_every": int(args.read_every),
                "seed": int(args.seed),
                "group": int(args.group),
            },
        }
    }
    with args.out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(json.dumps(meta["meta"]["knobs"], ensure_ascii=False))
    for arm in args.arms or list(ARMS):
        row = _run_arm(
            base,
            base_optimizer,
            arm=arm,
            group=int(args.group),
            k_new=int(args.pairs),
            batches=stream,
            val_batches=val_batches,
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            read_every=int(args.read_every),
            boost_mult=float(args.boost),
            boost_steps=int(args.boost_steps),
            alpha_frac=float(args.alpha_frac),
            sym_eps=float(args.sym_eps),
            r_scale=float(args.r_scale),
            m0=m0,
            m_eff=m_eff,
            seed=int(args.seed),
            eps_fp=float(args.eps_fp),
        )
        with args.out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(_summarise(row), flush=True)


if __name__ == "__main__":
    main()
