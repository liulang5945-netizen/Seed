"""V8 event core growth ops: Theorem-1 P-side split, twin-pair merge, twin registry.

Pins the package-level clean cut (owner ruling 2026-12-13, design v1.6 R31): the
zero-born ``grow_units_neutral_`` and the R-side ``grow_units_split_`` are REMOVED
from ``taiji.v8.event_core`` - the only micro birth is ``grow_units_split_p_``
(p_+- = 1/2 p* +- alpha d_p, W_out halved on both rows, Z-dynamics cloned) and the
only merge is the M34-scoped ``merge_units_pair_``.  Registry records are keyed
by string unit ids, so they must survive compaction and saliency reordering.
"""

from __future__ import annotations

import pytest
import torch

from taiji.v8.event_core import V7EventGraphCore

CFG: dict[str, object] = {
    "n_groups": 3,
    "d_model": 32,
    "head_dim": 16,
    "d_cog": 16,
    "u_per_group": 6,
    "rec_rank": 4,
    "p_drives": 5,
    "taus": (4.0, 8.0, 16.0),
}

ZDYN_3D = ("R", "C_proj", "M_z", "W_in")
ZDYN_2D = ("c_bias", "b_raw", "eta_raw", "gamma_z_raw", "gamma_a_raw")


def _core() -> V7EventGraphCore:
    torch.manual_seed(3)
    return V7EventGraphCore(**CFG)  # type: ignore[arg-type]


def _orth_d(p_star: torch.Tensor, *, seed: int = 5) -> torch.Tensor:
    """A unit direction orthogonal to `p_star` (the controller's d_p contract)."""
    gen = torch.Generator().manual_seed(seed)
    d = torch.randn(p_star.shape[0], generator=gen, dtype=torch.float64)
    ps = p_star.detach().double()
    d = d - (float(ps @ d) / max(float(ps @ ps), 1e-12)) * ps
    return d / float(d.norm())


def _split_one(core: V7EventGraphCore, g: int, s: int, *, seed: int = 5) -> list[dict[str, object]]:
    d_p = _orth_d(core.P.data[g, s], seed=seed)
    return core.grow_units_split_p_(g, [s], [d_p], alpha_frac=0.5)


def test_v8_core_has_no_v7_micro_births() -> None:
    core = _core()
    assert not hasattr(core, "grow_units_neutral_")
    assert not hasattr(core, "grow_units_split_")
    assert hasattr(core, "grow_units_split_p_")
    assert hasattr(core, "merge_units_pair_")
    assert core.twin_pairs == []


def test_v8_split_p_clones_zdyn_and_breaks_readout() -> None:
    core = _core()
    g, s = 1, 2
    p_star = core.P.data[g, s].clone()
    w_star = core.W_out.data[g, s].clone()
    recs = _split_one(core, g, s)
    assert len(recs) == 1
    rec = recs[0]
    dst = core.u_counts[g] - 1  # the fresh twin slot (padding exercised: u 6 -> 7)
    assert rec["group"] == g
    assert rec["src_id"] == f"g{g}_u{s}"
    assert core.unit_ids[g][dst] == rec["dst_id"]
    assert core.twin_pairs == recs
    # readout: halves carrying the antisymmetry, sum exactly the parent (any d_p)
    assert torch.allclose(core.P.data[g, s] + core.P.data[g, dst], p_star, atol=1e-6)
    alpha = float(rec["alpha"])
    assert abs(alpha - 0.5 * float(p_star.norm())) < 1e-6
    assert torch.allclose(
        core.P.data[g, s] - core.P.data[g, dst], 2.0 * alpha * _orth_d(p_star).float(), atol=1e-6
    )
    assert torch.allclose(core.W_out.data[g, s] + core.W_out.data[g, dst], w_star, atol=1e-7)
    # Z-dynamics: exact clones on BOTH twins (R untouched, unlike the V7 R-split)
    for name in ZDYN_3D:
        t = getattr(core, name).data
        assert torch.equal(t[g, :, dst], t[g, :, s].clone())
    for name in ZDYN_2D:
        t = getattr(core, name).data
        assert torch.equal(t[g, dst], t[g, s].clone())
    assert core.u_max == 7


def test_v8_merge_restores_parent_bit_close() -> None:
    core = _core()
    g, s = 1, 2
    snap_p = core.P.data[g, s].clone()
    snap_w = core.W_out.data[g, s].clone()
    snap_r = core.R.data[g, :, s].clone()
    snap_eta = core.eta_raw.data[g, s].clone()
    recs = _split_one(core, g, s)
    out = core.merge_units_pair_(g, str(recs[0]["src_id"]), str(recs[0]["dst_id"]))
    assert out["pair"] == recs[0]
    assert out["compaction"]["removed"]
    assert core.twin_pairs == []
    assert core.u_counts[g] == 6
    assert core.unit_ids[g] == [f"g{g}_u{i}" for i in range(6)]
    # readout sums back; Z-dynamics clones mean back to the parent bit-close
    assert torch.allclose(core.P.data[g, s], snap_p, atol=1e-6)
    assert torch.allclose(core.W_out.data[g, s], snap_w, atol=1e-7)
    assert torch.allclose(core.R.data[g, :, s], snap_r, atol=1e-7)
    assert torch.allclose(core.eta_raw.data[g, s], snap_eta, atol=1e-7)


def test_v8_merge_rejects_unregistered_pair() -> None:
    core = _core()
    with pytest.raises(KeyError):
        core.merge_units_pair_(1, "g1_u2", "g1_u3")


def test_v8_split_p_validates_directions() -> None:
    core = _core()
    g, s = 1, 2
    p_star = core.P.data[g, s]
    parallel = p_star.detach().double() / max(float(p_star.norm()), 1e-12)
    with pytest.raises(ValueError, match="orthogonal"):
        core.grow_units_split_p_(g, [s], [parallel])
    with pytest.raises(ValueError, match="dim"):
        core.grow_units_split_p_(g, [s], [torch.randn(8, dtype=torch.float64)])
    with pytest.raises(ValueError, match="range"):
        core.grow_units_split_p_(g, [99], [parallel])


def test_v8_twin_registry_survives_reorder() -> None:
    core = _core()
    g, s = 1, 2
    snap_p = core.P.data[g, s].clone()
    recs = _split_one(core, g, s)
    dst_id = str(recs[0]["dst_id"])
    scores = torch.rand(core.u_counts[g])
    scores[-1] = 10.0  # force the twin to the front slot
    core.reorder_units_by_saliency_(g, scores)
    out = core.merge_units_pair_(g, str(recs[0]["src_id"]), dst_id)
    assert out["pair"]["dst_id"] == dst_id
    slot = core.unit_ids[g].index(str(recs[0]["src_id"]))
    assert torch.allclose(core.P.data[g, slot], snap_p, atol=1e-6)
    assert core.u_counts[g] == 6


def test_v8_retire_prunes_twin_registry() -> None:
    core = _core()
    g = 1
    recs = _split_one(core, g, 2)
    dst = core.u_counts[g] - 1
    out = core.retire_and_compact_units_(g, [dst], min_units=1)
    assert out["removed"]
    # the survivor is now a lone unit: no registered partner, no ad hoc merge
    assert core.twin_pairs == []
    with pytest.raises(KeyError):
        core.merge_units_pair_(g, str(recs[0]["src_id"]), str(recs[0]["dst_id"]))


def test_v8_birth_ids_unique_across_compaction() -> None:
    core = _core()
    g = 1
    r1 = _split_one(core, g, 2)
    dst1 = core.u_counts[g] - 1
    core.retire_and_compact_units_(g, [dst1], min_units=1)  # id slot would collide in V7
    r2 = _split_one(core, g, 2, seed=6)
    assert r2[0]["dst_id"] != r1[0]["dst_id"]
    assert len(set(core.unit_ids[g])) == len(core.unit_ids[g])
