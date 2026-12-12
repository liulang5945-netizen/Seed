"""V8 model: capsule round-trip with the twin registry (INV-2), model-level INV-1
through a controller-driven twin birth, and the undifferentiated-twin
merge-into-sibling prune rule (design v1.6 section 5).

The model is architecture-identical to the frozen v7 (the controlled variable of
the V7/V8 comparison is the growth mechanics only); what differs is the units
birth dispatch (controller -> event_core.grow_units_split_p_), the twin-registry
capsule channel, and the prune routing.
"""

from __future__ import annotations

import copy
from typing import Any

import torch

from taiji.v8 import (
    TaijiEventGraphV8,
    V7GraphConfig,
    V7GrowthController,
    V7GrowthDecision,
)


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


def _tiny_model(seed: int = 3) -> TaijiEventGraphV8:
    torch.manual_seed(seed)
    return TaijiEventGraphV8(_tiny_cfg())


def _batches(n: int, *, seed: int = 7) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (2, 64), generator=gen) for _ in range(n)]


def _birth(model: TaijiEventGraphV8, g: int = 1, k: int = 1, seed: int = 9) -> dict[str, Any]:
    """A controller-driven Theorem-1 twin birth on the real model."""
    ctrl = V7GrowthController(int(model.event_core.n_groups))
    gen = torch.Generator().manual_seed(seed)
    d = int(model.cfg.d_model)
    ctrl.group_stats[g].static_credit_mat = torch.randn(d, d, generator=gen, dtype=torch.float64)
    applied = ctrl.apply_growth_plan(
        model,
        V7GrowthDecision(should_grow=True, reason="forced", axis="units", deltas={g: k}),
        step=500,
    )
    assert applied["events"], "the birth deferred: no residual directions were available"
    return applied


def test_v8_model_birth_is_forward_identity() -> None:
    """INV-1 at the model level: the twin birth changes no logits (rel <= 1e-5)."""
    torch.manual_seed(11)
    base = TaijiEventGraphV8(_tiny_cfg())
    model = copy.deepcopy(base)
    applied = _birth(model, g=1, k=2)
    assert applied["events"][0]["k_new"] == 2
    xb = _batches(1)[0]
    l0 = base.forward_stage1_byte_lm(xb).detach()
    l1 = model.forward_stage1_byte_lm(xb).detach()
    rel = float((l1 - l0).abs().max()) / max(float(l0.abs().max()), 1e-12)
    assert rel <= 1e-5, f"INV-1 relative identity violated at the model level: {rel}"


def test_v8_capsule_round_trip_carries_twin_registry() -> None:
    model = _tiny_model(seed=5)
    _birth(model, g=1, k=1)
    rec = dict(model.event_core.twin_pairs[0])
    cap = model.export_capsule()
    assert cap["twin_pairs"] == [rec]
    assert cap["birth_seq"] == model.event_core._birth_seq
    m2 = TaijiEventGraphV8.from_capsule(cap)
    assert m2.event_core.twin_pairs == [rec]
    assert m2.event_core._birth_seq == model.event_core._birth_seq
    assert m2.event_core.unit_ids == model.event_core.unit_ids
    assert m2.event_core.u_counts == model.event_core.u_counts
    xb = _batches(1, seed=13)[0]
    l1 = model.forward_stage1_byte_lm(xb).detach()
    l2 = m2.forward_stage1_byte_lm(xb).detach()
    assert torch.allclose(l1, l2, atol=1e-6)
    # the rebuilt registry is live: the restored pair merges by id
    out = m2.event_core.merge_units_pair_(1, str(rec["src_id"]), str(rec["dst_id"]))
    assert out["compaction"]["removed"]
    assert m2.event_core.twin_pairs == []
    assert m2.event_core.u_counts[1] == 16


def test_v8_prune_merges_undifferentiated_twin_into_sibling() -> None:
    model = _tiny_model(seed=7)
    g = 1
    p_pre = model.event_core.P.data[g].clone()
    _birth(model, g=g, k=1)
    core = model.event_core
    rec = core.twin_pairs[0]
    parent_slot = core.unit_ids[g].index(str(rec["src_id"]))
    child_slot = core.unit_ids[g].index(str(rec["dst_id"]))
    scores = torch.ones(int(core.u_counts[g]))
    scores[child_slot] = -1.0  # condemn only the child
    ev = model.prune_units_equal_standing_(g, scores, prune_k=1, min_units=1)
    # no naked cut: the pair merged back into the sibling instead
    assert ev["merged_undiff_pairs"] and len(ev["merged_undiff_pairs"]) == 1
    assert not ev["removed_unit_ids"]
    assert ev["after_u_g"] == 16
    assert core.twin_pairs == []
    # the parent's readout is the restored pair sum == the pre-birth row
    assert torch.allclose(core.P.data[g, parent_slot], p_pre[parent_slot], atol=1e-6)


def test_v8_prune_cuts_differentiated_twin_on_its_own_standing() -> None:
    model = _tiny_model(seed=7)
    g = 1
    _birth(model, g=g, k=1)
    core = model.event_core
    rec = core.twin_pairs[0]
    child_slot = core.unit_ids[g].index(str(rec["dst_id"]))
    # differentiate the pair: rotate the child's input edge well past the guard
    gen = torch.Generator().manual_seed(23)
    noise = torch.randn(core.R.shape[1], generator=gen)
    r_d = core.R.data[g, :, child_slot]
    noise = noise - (float(r_d @ noise) / max(float(r_d @ r_d), 1e-12)) * r_d
    core.R.data[g, :, child_slot] = r_d + 0.9 * noise
    scores = torch.ones(int(core.u_counts[g]))
    scores[child_slot] = -1.0
    ev = model.prune_units_equal_standing_(g, scores, prune_k=1, min_units=1)
    assert "merged_undiff_pairs" not in ev
    assert ev["removed_unit_ids"] == [str(rec["dst_id"])]
    assert core.twin_pairs == []  # the retire pruned the stale registry entry


def test_v8_prune_pair_condemned_together_dies_together() -> None:
    model = _tiny_model(seed=7)
    g = 1
    _birth(model, g=g, k=1)
    core = model.event_core
    rec = core.twin_pairs[0]
    parent_slot = core.unit_ids[g].index(str(rec["src_id"]))
    child_slot = core.unit_ids[g].index(str(rec["dst_id"]))
    scores = torch.ones(int(core.u_counts[g]))
    scores[parent_slot] = -1.0
    scores[child_slot] = -1.0  # both condemned: the pair dies on its own standing
    ev = model.prune_units_equal_standing_(g, scores, prune_k=2, min_units=1)
    assert "merged_undiff_pairs" not in ev
    assert set(ev["removed_unit_ids"]) == {str(rec["src_id"]), str(rec["dst_id"])}
    assert ev["after_u_g"] == 15
    assert core.twin_pairs == []
