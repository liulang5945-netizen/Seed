"""V8 growth controller: twin birth orchestration, guards, settlement, persistence.

Pins the clean-cut controller (design v1.6 R31): the credit-birth chain is GONE
(the only units birth dispatches to `event_core.grow_units_split_p_`), the wide-in
guards hold (<= 2 pairs/event, lineage guard, undifferentiated backlog defers),
moment inheritance and twin boost are public birth semantics, the three-state
merge_dval settlement decides keep/merge/defer with
`eps_noise = max(eps_fp, 2 * batch-paired SE)`, controller state round-trips
through `state_dict` (the persisted soft backoff - V7's locks died on resume),
and the v6 cross-axis unlock (serial/expr effectiveness unlocks units) is back.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from taiji.v8.event_core import V7EventGraphCore
from taiji.v8.growth_controller import (
    FULL_CLASS,
    HALF_CLASS,
    V7GrowthConfig,
    V7GrowthController,
    V7GrowthDecision,
    V7ParamGroupWarmupManager,
    _unit_slot,
)

CORE_KW: dict[str, Any] = {
    "n_groups": 3,
    "d_model": 32,
    "head_dim": 16,
    "d_cog": 16,
    "u_per_group": 6,
    "rec_rank": 4,
    "p_drives": 5,
    "taus": (4.0, 8.0, 16.0),
}


class _StubModel:
    """Duck-typed model: the controller only touches event_core, cfg and counts."""

    def __init__(self, core: V7EventGraphCore) -> None:
        self.event_core = core
        self.cfg = SimpleNamespace(d_model=int(core.d_model))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.event_core.parameters())

    def topology_summary(self) -> dict[str, Any]:
        return {}


def _model(seed: int = 3) -> _StubModel:
    torch.manual_seed(seed)
    return _StubModel(V7EventGraphCore(**CORE_KW))


def _dec_units(deltas: dict[int, int]) -> V7GrowthDecision:
    return V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas=deltas)


def _with_probe(ctrl: V7GrowthController, g: int, seed: int = 9) -> None:
    gen = torch.Generator().manual_seed(seed)
    ctrl.group_stats[g].static_credit_mat = torch.randn(32, 32, generator=gen, dtype=torch.float64)


def test_v8_config_cuts_credit_fields_and_caps_catchup_at_2x() -> None:
    cfg = V7GrowthConfig()
    for f in ("unit_credit_init", "unit_p_scale_align", "unit_r_scale", "credit_energy_floor"):
        assert not hasattr(cfg, f), f"cut field still present: {f}"
    assert cfg.twin_alpha_frac == 0.5
    assert cfg.twin_max_pairs_per_event == 2
    assert cfg.twin_lineage_cos_guard == 0.99
    assert cfg.twin_undiff_defer_frac == 0.25
    assert cfg.twin_merge_window == 2000
    assert cfg.eps_fp == 1e-5
    assert cfg.min_post_growth_gain == 5e-4
    # owner ruling v1.5 R30: macro catch-up target 0.5*peak, cap 2x
    assert V7ParamGroupWarmupManager.compute_catchup_boost(1e-5, 1e-3) == pytest.approx(2.0)
    assert V7ParamGroupWarmupManager.compute_catchup_boost(9e-4, 1e-3) == pytest.approx(1.0)


def test_v8_controller_units_birth_is_twin_split() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    core = model.event_core
    fisher, _kind = ctrl.get_unit_fisher_scores(model, g)
    expect = torch.topk(fisher.reshape(-1), 2).indices.tolist()
    p_pre = {s: core.P.data[g, s].clone() for s in expect}
    r_pre = {s: core.R.data[g, :, s].clone() for s in expect}
    _with_probe(ctrl, g)
    applied = ctrl.apply_growth_plan(model, _dec_units({g: 2}), step=1000)
    assert applied["axis"] == "units"
    ev = applied["events"][0]
    assert ev["op"] == "grow_units_split_p" and ev["k_new"] == 2
    assert ev["m_eff_source"] == "static_credit_mat"
    assert len(core.twin_pairs) == 2
    assert len(core.unit_ids[g]) == 8
    for rec in core.twin_pairs:
        assert rec["born_step"] == 1000
        s = core.unit_ids[g].index(str(rec["src_id"]))
        d = core.unit_ids[g].index(str(rec["dst_id"]))
        assert s in p_pre
        # Theorem 1: readout halves sum to the parent; R cloned untouched
        assert torch.allclose(core.P.data[g, s] + core.P.data[g, d], p_pre[s], atol=1e-6)
        assert torch.equal(core.R.data[g, :, d], r_pre[s])
        assert torch.equal(core.R.data[g, :, s], r_pre[s])
    # the controller now owns the post-growth bookkeeping
    assert ctrl.pending_growth_eval and ctrl.total_growth_events == 1
    assert ctrl.cooldown_rem == ctrl.cfg.cooldown_evals
    assert ctrl.val_window == [] and ctrl.train_window == []
    assert ctrl.last_grown_axis == "units" and ctrl.last_grown_groups == [g]


def test_v8_birth_defers_without_residual_directions() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    applied = ctrl.apply_growth_plan(model, _dec_units({1: 1}), step=10)
    # no static_credit_mat -> no d_p -> no random guessing, the birth defers
    assert applied["events"] == []
    assert model.event_core.twin_pairs == []
    assert ctrl.total_growth_events == 0


def test_v8_lineage_guard_and_pair_cap_hold() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    _with_probe(ctrl, g)
    ctrl.apply_growth_plan(model, _dec_units({g: 2}), step=100)
    core = model.event_core
    # the fresh pairs are undifferentiated (cos_r == 1.0): the next event's
    # sources must skip their members, and the cap keeps k at 2
    first_members = {core.unit_ids[g].index(str(rec["src_id"])) for rec in core.twin_pairs} | {
        core.unit_ids[g].index(str(rec["dst_id"])) for rec in core.twin_pairs
    }
    srcs = ctrl._twin_sources(model, g, 2)
    assert len(srcs) == 2 and not (set(srcs) & first_members)
    applied = ctrl.apply_growth_plan(model, _dec_units({g: 8}), step=200)
    assert applied["events"][0]["k_new"] == 2
    assert ctrl._twin_birth_cap(g) == 2


def test_v8_undiff_backlog_defers_units_axis() -> None:
    model = _model()
    cfg = V7GrowthConfig(window_size=4)
    ctrl = V7GrowthController(3, cfg)
    g = 1
    _with_probe(ctrl, g)
    ctrl.apply_growth_plan(model, _dec_units({g: 2}), step=100)
    ctrl.cooldown_rem = 0  # isolate the guard from the post-birth cooldown
    ctrl.val_window = [1.0, 1.0, 1.0, 1.0]
    ctrl.train_window = [1.0, 1.0, 1.0, 1.0]
    dec = ctrl.evaluate_and_plan(model, val_loss=1.0, cur_lr=1e-3, peak_lr=1e-3, step=300)
    assert not dec.should_grow
    assert dec.reason == "twin_undiff_backlog"


def test_v8_controller_moment_inheritance_id_keyed() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    _with_probe(ctrl, g)
    applied = ctrl.apply_growth_plan(model, _dec_units({g: 1}), step=10)
    recs = applied["events"][0]["pairs"]
    core = model.event_core
    opt = torch.optim.AdamW(core.parameters(), lr=1e-3, weight_decay=0.0)
    loss = sum(p.sum() for p in core.parameters())
    loss.backward()
    opt.step()
    s = core.unit_ids[g].index(str(recs[0]["src_id"]))
    d = core.unit_ids[g].index(str(recs[0]["dst_id"]))
    pre: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in HALF_CLASS:
        p = getattr(core, name)
        st = opt.state[p]
        pre[name] = (
            st["exp_avg"][_unit_slot(st["exp_avg"], g, s)].clone(),
            st["exp_avg_sq"][_unit_slot(st["exp_avg_sq"], g, s)].clone(),
        )
    for name in FULL_CLASS:
        p = getattr(core, name)
        st = opt.state[p]
        pre[name] = (st["exp_avg"][g, s].clone(), st["exp_avg_sq"][g, s].clone())
    touched = ctrl.inherit_twin_moments(opt, core, g, recs)
    assert touched >= len(HALF_CLASS) + len(FULL_CLASS)
    for name in HALF_CLASS:
        p = getattr(core, name)
        st = opt.state[p]
        m, v = st["exp_avg"], st["exp_avg_sq"]
        m0, v0 = pre[name]
        for slot in (s, d):
            assert torch.allclose(m[_unit_slot(m, g, slot)], 0.5 * m0, atol=1e-8)
            assert torch.allclose(v[_unit_slot(v, g, slot)], 0.25 * v0, atol=1e-8)
    for name in FULL_CLASS:
        p = getattr(core, name)
        st = opt.state[p]
        assert torch.equal(st["exp_avg"][g, d], pre[name][0])  # 1.0/1.0: full copy
        assert torch.equal(st["exp_avg_sq"][g, d], pre[name][1])


def test_v8_controller_registers_twin_boost() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    _with_probe(ctrl, g)
    applied = ctrl.apply_growth_plan(model, _dec_units({g: 1}), step=10)
    recs = applied["events"][0]["pairs"]
    core = model.event_core
    warmup = V7ParamGroupWarmupManager(default_warmup_steps=100)
    n = ctrl.register_twin_boost(warmup, core, g, recs, boost_mult=3.0, boost_steps=50)
    assert n == len(HALF_CLASS) + len(FULL_CLASS)
    assert warmup.active_count() == n


def test_v8_twin_pairs_due_gating() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    _with_probe(ctrl, g)
    ctrl.apply_growth_plan(model, _dec_units({g: 1}), step=0)
    assert ctrl.twin_pairs_due(model, step=1999) == []
    due = ctrl.twin_pairs_due(model, step=2000)
    assert len(due) == 1
    assert due[0]["age_steps"] == 2000 and due[0]["cos_r"] == 1.0


def _snap_pair(core: V7EventGraphCore, g: int, s: int, d: int) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in HALF_CLASS:
        p = getattr(core, name)
        out[f"{name}/s"] = p.data[_unit_slot(p.data, g, s)].clone()
        out[f"{name}/d"] = p.data[_unit_slot(p.data, g, d)].clone()
    for name in FULL_CLASS:
        p = getattr(core, name)
        out[f"{name}/s"] = p.data[g, s].clone()
        out[f"{name}/d"] = p.data[g, d].clone()
    return out


def _birthed(model: _StubModel, ctrl: V7GrowthController, g: int) -> dict[str, Any]:
    _with_probe(ctrl, g)
    applied = ctrl.apply_growth_plan(model, _dec_units({g: 1}), step=0)
    rec = applied["events"][0]["pairs"][0]
    core = model.event_core
    s = core.unit_ids[g].index(str(rec["src_id"]))
    d = core.unit_ids[g].index(str(rec["dst_id"]))
    return {"rec": rec, "s": s, "d": d, "snap": _snap_pair(core, g, s, d)}


def test_v8_settlement_keep_restores_pair_exactly() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    ctx = _birthed(model, ctrl, g)
    core = model.event_core
    probe = ctrl.probe_pair_merged_(model, g, str(ctx["rec"]["src_id"]), str(ctx["rec"]["dst_id"]))
    assert probe is not None and probe["cos_r"] == 1.0
    # probe state: src carries the merged math, dst is output-silenced
    assert float(core.P.data[g, ctx["d"]].abs().max()) == 0.0
    assert float(core.W_out.data[g, ctx["d"]].abs().max()) == 0.0
    assert torch.allclose(
        core.P.data[g, ctx["s"]], ctx["snap"]["P/s"] + ctx["snap"]["P/d"], atol=1e-7
    )
    out = ctrl.settle_pair(model, probe, [-3e-3] * 8, step=2100)  # merge HURTS: the pair stays
    assert out["verdict"] == "keep" and not out["structural"]
    assert out["merge_dval"] == pytest.approx(-3e-3)
    restored = _snap_pair(core, g, ctx["s"], ctx["d"])
    for key, t in ctx["snap"].items():
        assert torch.equal(restored[key], t), f"{key} not restored bit-exact"
    assert len(core.twin_pairs) == 1


def test_v8_settlement_merge_executes_real_merge() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    ctx = _birthed(model, ctrl, g)
    core = model.event_core
    p_parent = (ctx["snap"]["P/s"] + ctx["snap"]["P/d"]).clone()
    probe = ctrl.probe_pair_merged_(model, g, str(ctx["rec"]["src_id"]), str(ctx["rec"]["dst_id"]))
    out = ctrl.settle_pair(model, probe, [+3e-3] * 8, step=2100)  # merge IMPROVES: redundant pair
    assert out["verdict"] == "merge" and out["structural"]
    assert core.twin_pairs == []
    assert core.u_counts[g] == 6
    assert str(ctx["rec"]["dst_id"]) not in core.unit_ids[g]
    s_now = core.unit_ids[g].index(str(ctx["rec"]["src_id"]))
    assert torch.allclose(core.P.data[g, s_now], p_parent, atol=1e-6)


def test_v8_settlement_parity_undiff_merges_into_sibling() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    ctx = _birthed(model, ctrl, g)
    core = model.event_core
    probe = ctrl.probe_pair_merged_(model, g, str(ctx["rec"]["src_id"]), str(ctx["rec"]["dst_id"]))
    # pure float noise (1e-8 scale): the eps_fp floor binds, cos_r == 1.0
    d_b = [float(x) for x in (torch.randn(8) * 1e-8)]
    out = ctrl.settle_pair(model, probe, d_b, step=2100)
    assert out["verdict"] == "merge_undiff" and out["structural"]
    assert out["eps_noise"] == pytest.approx(1e-5)
    assert abs(out["merge_dval"]) < 1e-5
    assert core.twin_pairs == []


def test_v8_settlement_parity_differentiated_defers() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    ctx = _birthed(model, ctrl, g)
    core = model.event_core
    # rotate the twin's input edge: the pair is now differentiated (cos < guard)
    gen = torch.Generator().manual_seed(21)
    noise = torch.randn(core.R.shape[1], generator=gen)
    r_d = core.R.data[g, :, ctx["d"]]
    noise = noise - (float(r_d @ noise) / max(float(r_d @ r_d), 1e-12)) * r_d
    core.R.data[g, :, ctx["d"]] = r_d + 0.7 * noise
    probe = ctrl.probe_pair_merged_(model, g, str(ctx["rec"]["src_id"]), str(ctx["rec"]["dst_id"]))
    assert probe["cos_r"] < 0.99
    out = ctrl.settle_pair(model, probe, [1e-8, -1e-8, 1e-8, -1e-8], step=2100)
    assert out["verdict"] == "defer" and not out["structural"]
    assert core.twin_pairs[0]["settle_defers"] == 1
    # a DEFER re-arms a full window (design R19): not due again until step + t*
    assert core.twin_pairs[0]["settle_next_step"] == 2100 + ctrl.cfg.twin_merge_window
    assert ctrl.twin_pairs_due(model, step=4099) == []
    due_again = ctrl.twin_pairs_due(model, step=4100)
    assert len(due_again) == 1 and due_again[0]["age_steps"] == 4100
    # the pair is restored and keeps training
    restored = _snap_pair(core, g, ctx["s"], ctx["d"])
    assert torch.equal(restored["R/s"], ctx["snap"]["R/s"])
    assert torch.equal(restored["R/d"], core.R.data[g, :, ctx["d"]])


def test_v8_settlement_se_binds_when_batches_disagree() -> None:
    model = _model()
    ctrl = V7GrowthController(3)
    g = 1
    ctx = _birthed(model, ctrl, g)
    core = model.event_core
    gen = torch.Generator().manual_seed(21)
    noise = torch.randn(core.R.shape[1], generator=gen)
    r_d = core.R.data[g, :, ctx["d"]]
    noise = noise - (float(r_d @ noise) / max(float(r_d @ r_d), 1e-12)) * r_d
    core.R.data[g, :, ctx["d"]] = r_d + 0.7 * noise
    probe = ctrl.probe_pair_merged_(model, g, str(ctx["rec"]["src_id"]), str(ctx["rec"]["dst_id"]))
    d_b = [5e-3, -5e-3] * 4  # mean 0, but the paired SE dwarfs eps_fp
    out = ctrl.settle_pair(model, probe, d_b, step=2100)
    assert out["verdict"] == "defer"
    assert out["eps_noise"] == pytest.approx(2.0 * out["se"])
    assert out["eps_noise"] > 1e-3  # the SE binds, not the fp floor


def test_v8_controller_state_round_trip() -> None:
    ctrl = V7GrowthController(3)
    ctrl.val_window = [1.0, 1.1]
    ctrl.train_window = [2.0]
    ctrl.cooldown_rem = 3
    ctrl.micro_verification_failed = True
    ctrl.pending_growth_eval = True
    ctrl.last_grown_axis = "units"
    ctrl.last_growth_val_loss = 1.234
    ctrl.group_stats[1].units_locked = True
    ctrl.group_stats[1].units_lock_reason = "cohort_retention(2)"
    ctrl.group_stats[1].cohorts.append({"kind": "unit", "lo": 6, "hi": 8, "born_step": 90})
    ctrl.twin_verdicts.append({"verdict": "keep", "merge_dval": -0.001})
    sd = ctrl.state_dict()
    fresh = V7GrowthController(3)
    fresh.load_state_dict(sd)
    assert fresh.val_window == [1.0, 1.1] and fresh.train_window == [2.0]
    assert fresh.cooldown_rem == 3
    assert fresh.micro_verification_failed and fresh.pending_growth_eval
    assert fresh.last_grown_axis == "units" and fresh.last_growth_val_loss == 1.234
    st = fresh.group_stats[1]
    assert st.units_locked and st.units_lock_reason == "cohort_retention(2)"
    assert st.cohorts == [{"kind": "unit", "lo": 6, "hi": 8, "born_step": 90}]
    assert fresh.twin_verdicts[0]["verdict"] == "keep"
    for gi, st2 in enumerate(fresh.group_stats):
        if gi != 1:
            assert not st2.units_locked


def test_v8_serial_effectiveness_unlocks_units_locks() -> None:
    model = _model()
    cfg = V7GrowthConfig(window_size=4)
    ctrl = V7GrowthController(3, cfg)
    for st in ctrl.group_stats:
        st.units_locked = True
        st.units_lock_reason = "cohort_retention(2)"
    ctrl.pending_growth_eval = True
    ctrl.last_grown_axis = "serial_stage"
    ctrl.last_grown_groups = []
    ctrl.last_growth_val_loss = 1.01
    ctrl.val_window = [1.0, 1.0, 1.0, 1.0]
    ctrl.train_window = [1.0, 1.0, 1.0, 1.0]
    ctrl.evaluate_and_plan(model, val_loss=1.0, cur_lr=1e-3, peak_lr=1e-3, step=None)
    assert not ctrl.pending_growth_eval
    for st in ctrl.group_stats:
        assert not st.units_locked
        assert st.units_lock_reason == ""
        assert st.consecutive_ineffective_units == 0
        assert st.effective_demand_scale >= 0.5
