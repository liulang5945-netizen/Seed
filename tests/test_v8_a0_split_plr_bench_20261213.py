"""Stage-A0 bench arm coverage: Theorem-1 P-split, twin moment inheritance, twin-slice
boost, merge-back exactness, the eps_noise floor semantics and the rate-law prediction.

The bench lives at scripts/training/bench_v8_a0_split_plr.py (instrumentation only; the
frozen `taiji/v7` package is untouched).  These tests pin the design's hard claims on a
tiny model: INV-1 relative forward identity (v1.3 R9), `P`/`W_out` both halved with the
sum invariant (v1.2 R1), `R` cloned untouched (v1.5 R25 - the antisymmetry lives on the
readout), merge restores the parent bit-close at birth (v1.2 R5), the inheritance keeps
`m/sqrt(v)` at the parent's scale on the Z-dynamics side with the readout side carrying
the parent's full moments (v1.4 R20 / v1.5 R26), and the twin boost multiplies the
applied slice delta exactly from step 1.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.bench_v8_a0_split_plr import (
    HALF_CLASS,
    _antisym_snr_a,
    _d_p_directions,
    _inherit_twin_moments,
    _inv1_relative,
    _merge_pairs_copy,
    _rate_law_prediction,
    _register_twin_boost,
    _run_arm,
    _split_p_,
    _top_sources,
    _unit_slot,
)
from taiji.v7 import TaijiEventGraphV7, V7GraphConfig, V7ParamGroupWarmupManager


def _tiny_cfg(**overrides: object) -> V7GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 64,
        "head_dim": 32,
        "d_cog": 32,
        "u_per_group": 16,
        "rec_rank": 8,
        "n_serial_stages": 1,
        "n_expr_layers": 1,
        "n_evidence_heads": 2,
        "mem_k": 16,
        "mem_v": 16,
        "p_drives": 5,
        "work_buffer_cap": 8,
        "patch_size": 4,
        "expr_recurrence": "gated_deltanet",
    }
    base.update(overrides)
    return V7GraphConfig(**base)  # type: ignore[arg-type]


def _tiny_batches(n: int, *, batch: int = 2, seq: int = 64, seed: int = 7) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (batch, seq), generator=gen) for _ in range(n)]


def _loss(model: TaijiEventGraphV7, xb: torch.Tensor) -> torch.Tensor:
    logits = model.forward_stage1_byte_lm(xb[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))


def _split_tiny(
    seed: int = 3, k: int = 2, alpha_frac: float = 0.5
) -> tuple[TaijiEventGraphV7, TaijiEventGraphV7, list[dict[str, Any]], list[int]]:
    """Base, its split copy, the pair records, and the source slots."""
    torch.manual_seed(seed)
    base = TaijiEventGraphV7(_tiny_cfg())
    model = copy.deepcopy(base)
    g = 1
    sources = _top_sources(model.event_core, g, k)
    d = int(model.event_core.d_model)
    # arbitrary well-conditioned M_eff so d_p comes from a real SVD path
    gen = torch.Generator().manual_seed(seed + 1)
    m_eff = torch.randn(d, d, generator=gen).double()
    d_dirs = _d_p_directions(model.event_core, g, sources, m_eff)
    recs = _split_p_(model, g, sources, d_dirs, alpha_frac=alpha_frac)
    return base, model, recs, sources


def test_v8_split_p_is_function_preserving() -> None:
    base, model, recs, sources = _split_tiny()
    core = model.event_core
    xb = _tiny_batches(1)[0]
    rel = _inv1_relative(base, model, xb)
    assert rel <= 1e-5, f"INV-1 relative identity violated: {rel}"
    for rec, s in zip(recs, sources, strict=True):
        dst = rec["dst"]
        # P halves sum to the parent row exactly; W_out halves sum; R is cloned untouched
        p_sum = core.P.data[1, s] + core.P.data[1, dst]
        assert torch.allclose(p_sum, base.event_core.P.data[1, s], atol=1e-6)
        w_sum = core.W_out.data[1, s, :] + core.W_out.data[1, dst, :]
        assert torch.allclose(w_sum, base.event_core.W_out.data[1, s, :], atol=1e-6)
        assert torch.equal(core.R.data[1, :, dst], base.event_core.R.data[1, :, s])
        # alpha is the cap: 0.5 * ||p_*||
        assert abs(rec["alpha"] - 0.5 * float(base.event_core.P.data[1, s].norm())) < 1e-6
        # d_p is orthogonal to the parent readout and unit norm
        d_p = rec["d_p"]
        p_star = base.event_core.P.data[1, s]
        assert abs(float(d_p @ p_star)) < 1e-5 * max(1.0, float(p_star.norm()))
        assert abs(float(d_p.norm()) - 1.0) < 1e-6
    assert int(core.u_counts[1]) == int(base.event_core.u_counts[1]) + len(recs)


def test_v8_merge_pairs_restores_parent_at_birth() -> None:
    base, model, recs, _sources = _split_tiny()
    merged = _merge_pairs_copy(model, 1, recs)
    xb = _tiny_batches(1)[0]
    rel = _inv1_relative(base, merged, xb)
    assert rel <= 1e-5, f"merge-back identity violated: {rel}"
    assert int(merged.event_core.u_counts[1]) == int(base.event_core.u_counts[1])
    for rec in recs:
        s = rec["src"]
        assert torch.allclose(
            merged.event_core.P.data[1, s], base.event_core.P.data[1, s], atol=1e-6
        )
        assert torch.allclose(
            merged.event_core.R.data[1, :, s], base.event_core.R.data[1, :, s], atol=1e-6
        )


def test_v8_twin_moment_inheritance_matches_parent_step_scale() -> None:
    torch.manual_seed(11)
    base = TaijiEventGraphV7(_tiny_cfg())
    g = 1
    batches = _tiny_batches(4)
    opt = torch.optim.AdamW(base.parameters(), lr=1e-3, weight_decay=0.0)
    for xb in batches:  # populate real moments on the parent slots
        base.zero_grad(set_to_none=True)
        _loss(base, xb).backward()
        opt.step()
    core = base.event_core
    sources = _top_sources(core, 1, 2)
    s = int(sources[0])
    pre: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, p in core.named_parameters():
        if name not in HALF_CLASS and name not in ("P", "W_out"):
            continue
        st = opt.state.get(p)
        if not st or "exp_avg" not in st:
            continue
        if name in HALF_CLASS:
            pre[name] = (
                st["exp_avg"][_unit_slot(st["exp_avg"], g, s)].clone(),
                st["exp_avg_sq"][_unit_slot(st["exp_avg_sq"], g, s)].clone(),
            )
        else:
            pre[name] = (st["exp_avg"][g, s].clone(), st["exp_avg_sq"][g, s].clone())
    model = copy.deepcopy(base)
    sources = _top_sources(model.event_core, g, 2)
    assert [int(x) for x in sources] == [s, sources[1]]  # same top-Fisher order on the copy
    d = int(model.event_core.d_model)
    gen = torch.Generator().manual_seed(12)
    d_dirs = _d_p_directions(
        model.event_core, g, sources, torch.randn(d, d, generator=gen).double()
    )
    recs = _split_p_(model, g, sources, d_dirs, alpha_frac=0.5)
    assert recs[0]["src"] == s  # the snapshot slot is this pair's parent
    from scripts.training.distill_v6_to_v7_stage1 import _rebuild_adamw_preserving_state_v7

    new_opt = _rebuild_adamw_preserving_state_v7(
        opt, list(base.named_parameters()), model, lr=1e-3, weight_decay=0.0
    )
    touched = _inherit_twin_moments(new_opt, model.event_core, g, recs)
    assert touched >= len(HALF_CLASS) + len(("P", "W_out"))
    dst = recs[0]["dst"]
    for name, p in model.event_core.named_parameters():
        if name not in HALF_CLASS and name not in ("P", "W_out"):
            continue
        st = new_opt.state.get(p)
        if not st or "exp_avg" not in st or name not in pre:
            continue
        m, v = st["exp_avg"], st["exp_avg_sq"]
        m_pre, v_pre = pre[name]
        if name in HALF_CLASS:
            # both twins carry (0.5 m, 0.25 v): m/sqrt(v) keeps the parent's scale
            for slot in (s, dst):
                assert torch.allclose(m[_unit_slot(m, g, slot)], 0.5 * m_pre, atol=1e-8)
                assert torch.allclose(v[_unit_slot(v, g, slot)], 0.25 * v_pre, atol=1e-8)
        else:
            assert torch.allclose(m[g, dst], m_pre, atol=1e-8)
            assert torch.allclose(m[g, s], m_pre, atol=1e-8)


def test_v8_twin_boost_scales_slice_delta_exactly() -> None:
    """One step, two copies, same seed: the boosted twin slice moves exactly `boost x`
    the un-boosted one (post-step delta scaling; the manager's ramp is pinned off)."""
    torch.manual_seed(21)
    base = TaijiEventGraphV7(_tiny_cfg())
    g, k, boost = 1, 1, 3.0
    xb = _tiny_batches(1)[0]
    outs = []
    for use_boost in (False, True):
        model = copy.deepcopy(base)
        sources = _top_sources(model.event_core, g, k)
        d = int(model.event_core.d_model)
        gen = torch.Generator().manual_seed(22)
        d_dirs = _d_p_directions(
            model.event_core, g, sources, torch.randn(d, d, generator=gen).double()
        )
        recs = _split_p_(model, g, sources, d_dirs, alpha_frac=0.5)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        warmup = V7ParamGroupWarmupManager(default_warmup_steps=100)
        if use_boost:
            _register_twin_boost(
                warmup, model.event_core, g, recs, boost_mult=boost, boost_steps=100
            )
        r_pre = model.event_core.R.data[g, :, recs[0]["dst"]].clone()
        model.zero_grad(set_to_none=True)
        _loss(model, xb).backward()
        warmup.snapshot_pre_step()
        opt.step()
        warmup.step(1e-3)
        outs.append(model.event_core.R.data[g, :, recs[0]["dst"]] - r_pre)
    delta_plain, delta_boost = outs
    moved = delta_plain.abs() > 1e-9
    assert moved.any(), "no twin-slice coordinate moved; the step itself is broken"
    assert torch.allclose(
        delta_boost[moved], boost * delta_plain[moved], atol=1e-4 * boost
    ), f"twin slice moved {(delta_boost[moved] / delta_plain[moved]).mean():.3f}x instead of {boost}x"


def test_v8_rate_law_prediction_reproduces_v13_calibration() -> None:
    """The 50,681 calibration as a regression anchor: lr 1e-4, boost 3, SNR 0.731,
    2,000 steps, live r ~ 1.1 -> |Delta r| ~ 0.44, cos ~ 0.92 (v1.3 R12)."""
    pred = _rate_law_prediction(lr=1e-4, boost=3.0, snr_a=0.731, steps=2000, r_norm=1.1)
    assert abs(pred["pred_delta_r"] - 0.4386) < 2e-3
    assert 0.90 <= pred["pred_cos"] <= 0.94
    # zero differentiation signal must predict no motion, not a false one
    pred0 = _rate_law_prediction(lr=1e-4, boost=3.0, snr_a=0.0, steps=2000, r_norm=1.1)
    assert pred0["pred_delta_r"] == 0.0 and pred0["pred_cos"] == 1.0


def test_v8_eps_noise_floor_never_below_fp_guard() -> None:
    """The v1.5 R29 floor: `eps_noise = max(eps_fp, 2*SE)`; an undifferentiated pair
    whose per-batch d_b are pure float noise cannot trip a harmful verdict."""
    eps_fp = 1e-5
    d_b = [float(x) for x in np.random.default_rng(0).normal(0.0, 1e-8, size=16)]
    se = float(np.std(d_b, ddof=1)) / math.sqrt(len(d_b))
    eps_noise = max(eps_fp, 2.0 * se)
    assert eps_noise >= eps_fp
    assert abs(2.0 * se) < eps_fp  # the guard, not the SE, binds at zero differentiation
    assert eps_noise == eps_fp


def test_v8_a0_arms_smoke_on_tiny_model() -> None:
    """All four arms run end to end on a tiny model: v8 birth is neutral
    (cos == 1.0 at t=0 by exact R clone; merge_dval ~ 0), the reading set is complete."""
    torch.manual_seed(31)
    base = TaijiEventGraphV7(_tiny_cfg())
    opt = torch.optim.AdamW(base.parameters(), lr=1e-3, weight_decay=0.01)
    batches = _tiny_batches(4)
    val_batches = _tiny_batches(3, seed=9)
    d = int(base.event_core.d_model)
    gen = torch.Generator().manual_seed(32)
    m_eff = torch.randn(d, d, generator=gen).double()
    rows = {}
    for arm in ("ctrl_nosplit", "v7_split_R", "v7_rscale", "v8_split_P_lr"):
        rows[arm] = _run_arm(
            base,
            opt,
            arm=arm,
            group=1,
            k_new=1,
            batches=batches,
            val_batches=val_batches,
            lr=1e-3,
            weight_decay=0.01,
            read_every=2,
            boost_mult=3.0,
            boost_steps=4,
            alpha_frac=0.5,
            sym_eps=0.03,
            r_scale=0.05,
            m0=m_eff.float(),
            m_eff=m_eff,
            seed=5,
            eps_fp=1e-5,
        )
    v8 = rows["v8_split_P_lr"]
    assert v8["readings"][0]["pairs"][0]["cos_r"] == 1.0  # exact clone at birth
    assert abs(v8["readings"][0]["merge_dval"]) < 1e-6  # bit-close merge-back
    assert v8["inv1_rel"] <= 1e-5
    for arm, row in rows.items():
        last = row["readings"][-1]
        assert {"step", "val", "dval"} <= set(last)
        if arm != "ctrl_nosplit":
            assert "fisher_ratio_cohort" in last
    split_r = rows["v7_split_R"]
    assert split_r["readings"][0]["pairs"][0]["cos_r"] >= 0.99  # starts symmetric too
    assert _antisym_snr_a(base, 1, [], batches) == 0.0  # empty registry is a no-op
