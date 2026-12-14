"""Contract and invariant tests for `taiji.v8.analytic_seed`."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from scripts.training.train_v8_stage1 import _build_fresh_v8_model
from taiji.v8 import (
    TaijiEventGraphV8,
    V7GraphConfig,
    V7GrowthController,
    V7GrowthDecision,
    V8AnalyticSeedConfig,
    V8CorpusTopologySpec,
    analyze_v8_corpus_spectrum,
    build_v8_analytic_seed_,
    build_v8_corpus_seed_model,
    create_v8_analytic_seeded_model,
    derive_v8_corpus_topology,
    measure_v8_seed_health,
)


def _small_cfg(**overrides: object) -> V7GraphConfig:
    base: dict[str, object] = {
        "n_groups": 3,
        "d_model": 96,
        "head_dim": 32,
        "d_cog": 32,
        "u_per_group": 24,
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


def _make_structured_corpus(n_bytes: int = 16_384, *, seed: int = 17) -> np.ndarray:
    """Create a structured 3-byte UTF-8-like motif + ASCII Markov byte stream."""
    rng = np.random.default_rng(seed)
    motifs = [
        [228, 184, 173],
        [230, 150, 135],
        [232, 175, 173],
        [230, 150, 153],
        [229, 173, 151],
        [32, 97, 98, 99],
        [44, 32],
        [227, 128, 130],
    ]
    out: list[int] = []
    state = 0
    while len(out) < n_bytes:
        if rng.random() < 0.85:
            state = (state + 1 + int(rng.random() < 0.25)) % len(motifs)
        else:
            state = int(rng.integers(0, len(motifs)))
        out.extend(motifs[state])
    return np.asarray(out[:n_bytes], dtype=np.uint16)


def test_analytic_seed_deterministic_and_finite() -> None:
    corpus = _make_structured_corpus(12_000, seed=101)
    g_cfg = _small_cfg()
    s_cfg = V8AnalyticSeedConfig(window_len=64, max_windows=32, batch_size=8, lm_irls_steps=6)

    m1, r1 = create_v8_analytic_seeded_model(g_cfg, corpus, s_cfg)
    m2, r2 = create_v8_analytic_seeded_model(g_cfg, corpus, s_cfg)
    assert r1["lm_tokens" if "lm_tokens" in r1 else "neural_windows"] == r2["neural_windows"]

    sd1 = m1.state_dict()
    sd2 = m2.state_dict()
    assert sd1.keys() == sd2.keys()
    for name, p1 in sd1.items():
        p2 = sd2[name]
        assert torch.all(torch.isfinite(p1)), f"Non-finite parameter in {name}"
        assert torch.equal(p1, p2), f"Seed determinism mismatch in {name}"


def test_analytic_seed_step0_gain_and_structural_health() -> None:
    train_corpus = _make_structured_corpus(16_384, seed=202)
    val_corpus = _make_structured_corpus(4_096, seed=303)
    eval_win = torch.from_numpy(val_corpus[: 8 * 65].reshape(8, 65).astype(np.int64))

    g_cfg = _small_cfg()
    torch.manual_seed(99)
    rand_model = TaijiEventGraphV8(g_cfg)
    rand_health = measure_v8_seed_health(rand_model, [eval_win])

    s_cfg = V8AnalyticSeedConfig(
        scan_bytes=16_384,
        window_len=64,
        max_windows=48,
        batch_size=8,
        lm_irls_steps=8,
    )
    seed_model, report = create_v8_analytic_seeded_model(g_cfg, train_corpus, s_cfg)
    seed_health = measure_v8_seed_health(seed_model, [eval_win])

    assert report["elapsed_s"] >= 0.0
    assert float(rand_health["val_loss"]) - float(seed_health["val_loss"]) > 0.5
    assert float(seed_health["mean_abs_cos_R"]) < 0.02
    assert float(seed_health["mean_tanh_prime_z"]) >= 0.70
    assert float(seed_health["mean_tanh_prime_cand"]) >= 0.70
    assert float(seed_health["deltanet_tanh_prime_v"]) >= 0.65


def test_analytic_seed_preserves_v8_inv1_and_inv2() -> None:
    corpus = _make_structured_corpus(12_000, seed=404)
    g_cfg = _small_cfg()
    s_cfg = V8AnalyticSeedConfig(window_len=64, max_windows=24, batch_size=8, lm_irls_steps=6)
    model, _ = create_v8_analytic_seeded_model(g_cfg, corpus, s_cfg)

    xb = torch.from_numpy(corpus[:128].reshape(2, 64).astype(np.int64))
    with torch.no_grad():
        logits_0 = model.forward_stage1_byte_lm(xb).detach()

    # INV-2 capsule round-trip
    cap = model.export_capsule()
    restored = TaijiEventGraphV8.from_capsule(cap)
    with torch.no_grad():
        logits_cap = restored.forward_stage1_byte_lm(xb).detach()
    assert torch.allclose(logits_0, logits_cap, atol=1e-6)

    # INV-1 Theorem-1 P-side twin split
    split_model = copy.deepcopy(model)
    ctrl = V7GrowthController(int(split_model.event_core.n_groups))
    gen = torch.Generator().manual_seed(19)
    d = int(split_model.cfg.d_model)
    ctrl.group_stats[1].static_credit_mat = torch.randn(d, d, generator=gen, dtype=torch.float64)
    applied = ctrl.apply_growth_plan(
        split_model,
        V7GrowthDecision(should_grow=True, reason="test_split", axis="units", deltas={1: 2}),
        step=100,
    )
    assert applied["events"]
    with torch.no_grad():
        logits_split = split_model.forward_stage1_byte_lm(xb).detach()
    rel_split = float((logits_split - logits_0).abs().max().item()) / max(
        float(logits_0.abs().max().item()), 1e-12
    )
    assert rel_split <= 1e-5, f"Twin split broke INV-1 on analytic seed: rel={rel_split}"

    # INV-1 neutral bus width growth
    bus_model = copy.deepcopy(model)
    bus_model.grow_bus_dim_neutral_(32, seed=41)
    with torch.no_grad():
        logits_bus = bus_model.forward_stage1_byte_lm(xb).detach()
    abs_bus = float((logits_bus - logits_0).abs().max().item())
    rel_bus = abs_bus / max(float(logits_0.abs().max().item()), 1e-12)
    assert rel_bus <= 1e-5 and abs_bus <= 1e-5, f"Bus growth broke INV-1: abs={abs_bus}"


def test_analytic_seed_matryoshka_and_edge_cases() -> None:
    corpus = _make_structured_corpus(10_000, seed=505)
    g_cfg = _small_cfg(d_model=128)
    s_cfg = V8AnalyticSeedConfig(window_len=64, max_windows=24, batch_size=8, lm_irls_steps=6)

    torch.manual_seed(55)
    rand_m = TaijiEventGraphV8(g_cfg)
    seeded_m, _ = create_v8_analytic_seeded_model(g_cfg, corpus, s_cfg)

    xb = torch.from_numpy(corpus[:128].reshape(2, 64).astype(np.int64))
    with torch.no_grad():
        sub_logits_rand = rand_m.forward_stage1_byte_lm(xb[:, :-1], d_active=64)
        sub_logits_seed = seeded_m.forward_stage1_byte_lm(xb[:, :-1], d_active=64)
        assert torch.all(torch.isfinite(sub_logits_seed))
        l_rand = float(
            torch.nn.functional.cross_entropy(
                sub_logits_rand.reshape(-1, sub_logits_rand.shape[-1]), xb[:, 1:].reshape(-1)
            ).item()
        )
        l_seed = float(
            torch.nn.functional.cross_entropy(
                sub_logits_seed.reshape(-1, sub_logits_seed.shape[-1]), xb[:, 1:].reshape(-1)
            ).item()
        )
        assert l_seed < l_rand

    # Edge case 1: u_per_group > d_model
    wide_u_cfg = _small_cfg(d_model=32, head_dim=32, u_per_group=48, rec_rank=8)
    wide_m, _ = create_v8_analytic_seeded_model(
        wide_u_cfg, corpus, V8AnalyticSeedConfig(window_len=32, max_windows=12, lm_irls_steps=4)
    )
    assert torch.all(torch.isfinite(wide_m.event_core.R))
    h_wide = measure_v8_seed_health(wide_m, [xb[:, :32]])
    assert math.isfinite(float(h_wide["val_loss"]))

    # Edge case 2: tiny corpus + kernel_size=2 + in-place build_v8_analytic_seed_
    tiny_corpus = corpus[:36]
    tiny_cfg = _small_cfg(d_model=64, u_per_group=16, expr_conv_kernel=2)
    tiny_m = TaijiEventGraphV8(tiny_cfg)
    rep = build_v8_analytic_seed_(
        tiny_m,
        tiny_corpus,
        V8AnalyticSeedConfig(window_len=32, max_windows=4, lm_irls_steps=3),
    )
    assert math.isfinite(float(rep["expr_plane"]["ce_final"]))


def test_analytic_seed_conv_seq_vs_live_step_parity() -> None:
    corpus = _make_structured_corpus(8_000, seed=606)
    g_cfg = _small_cfg(d_model=64, u_per_group=16)
    s_cfg = V8AnalyticSeedConfig(window_len=48, max_windows=16, batch_size=8, lm_irls_steps=4)
    model, _ = create_v8_analytic_seeded_model(g_cfg, corpus, s_cfg)

    conv = model.expr_plane.conv
    seq_len = 20
    x = torch.randn(1, seq_len, g_cfg.d_model)
    with torch.no_grad():
        seq_out = conv.forward_seq(x, d_active=g_cfg.d_model).squeeze(0)
        buf = torch.zeros(conv.kernel_size - 1, g_cfg.d_model)
        step_outs: list[torch.Tensor] = []
        for t in range(seq_len):
            y_t, buf = conv.step_single(x[0, t], buf, d_active=g_cfg.d_model)
            step_outs.append(y_t)
        live_out = torch.stack(step_outs, dim=0)
    assert torch.allclose(seq_out, live_out, atol=1e-6)


def test_train_v8_stage1_build_fresh_model_analytic_seed() -> None:
    train_corpus = _make_structured_corpus(10_000, seed=707)
    val_corpus = _make_structured_corpus(4_096, seed=808)
    eval_win = torch.from_numpy(val_corpus[: 8 * 65].reshape(8, 65).astype(np.int64))

    torch.manual_seed(17)
    rand_m, rand_info = _build_fresh_v8_model(
        "v7_seed_tiny",
        train_corpus,
        device=torch.device("cpu"),
    )
    assert rand_m.event_core.u_counts == [48, 48, 48, 48]
    assert rand_m.event_core.r_counts == [16, 16, 16, 16]
    assert "analytic_seed" not in rand_info
    rand_h = measure_v8_seed_health(rand_m, [eval_win])

    torch.manual_seed(17)
    seed_m, seed_info = _build_fresh_v8_model(
        "v7_seed_tiny",
        train_corpus,
        device=torch.device("cpu"),
        init_units=16,
        init_rec_rank=6,
        analytic_seed=True,
        analytic_scan_bytes=10_000,
        analytic_max_windows=16,
        analytic_lm_irls_steps=6,
        seed=20261213,
    )
    assert seed_m.event_core.u_counts == [16, 16, 16, 16]
    assert seed_m.event_core.r_counts == [6, 6, 6, 6]
    assert "analytic_seed" in seed_info
    seed_h = measure_v8_seed_health(seed_m, [eval_win])
    assert float(rand_h["val_loss"]) - float(seed_h["val_loss"]) > 0.5

    # Corpus-direct mode without preset
    corpus_m, corpus_info = _build_fresh_v8_model(
        None,
        train_corpus,
        device=torch.device("cpu"),
        corpus_seed=True,
        analytic_scan_bytes=10_000,
        analytic_max_windows=16,
        analytic_lm_irls_steps=6,
        seed=20261213,
    )
    assert corpus_info["fresh_seed"] == "corpus_derived"
    assert corpus_m.count_parameters() < 2_500_000
    assert corpus_m.cfg.d_model == 64
    assert corpus_m.event_core.u_counts == [24, 24, 24, 24]
    corpus_h = measure_v8_seed_health(corpus_m, [eval_win])
    assert float(corpus_h["val_loss"]) < float(rand_h["val_loss"]) - 0.5


def _make_rich_multi_script_corpus(n_items: int = 18_000, *, seed: int = 77) -> np.ndarray:
    """Create a higher-complexity multi-script + ASCII Markov stream."""
    rng = np.random.default_rng(seed)
    glyphs = [[228 + (i // 16), 130 + ((i * 5) % 40), 128 + ((i * 7) % 50)] for i in range(60)]
    words = [[32, 97 + i, 100 + ((i * 3) % 20), 110 + ((i * 5) % 15)] for i in range(25)]
    vocab_tokens = glyphs + words
    out: list[int] = []
    st = 0
    for _ in range(n_items):
        if rng.random() < 0.80:
            st = (st + int(rng.integers(1, 5))) % len(vocab_tokens)
        else:
            st = int(rng.integers(0, len(vocab_tokens)))
        out.extend(vocab_tokens[st])
    return np.asarray(out, dtype=np.uint16)


def test_corpus_spectrum_denoising_and_topology_scaling() -> None:
    # (a) Uniform random noise -> n_sig == 0 everywhere -> minimal floor
    rng = np.random.default_rng(17)
    uni = rng.integers(0, 256, size=32_768, dtype=np.uint16)
    spec_cfg = V8AnalyticSeedConfig(scan_bytes=65_536, window_len=256, max_windows=192)
    topo_spec = V8CorpusTopologySpec()
    uni_spec, _ = analyze_v8_corpus_spectrum(uni, seed_cfg=spec_cfg, topo_spec=topo_spec)
    for st in uni_spec["lag_stats"].values():
        assert st["n_sig"] == 0
    for st in uni_spec["patch_horizons"].values():
        assert st["n_sig"] == 0
    uni_cfg, _ = derive_v8_corpus_topology(uni, seed_cfg=spec_cfg, topo_spec=topo_spec)
    assert uni_cfg.d_model == 64
    assert uni_cfg.u_per_group == 16
    assert uni_cfg.rec_rank == 8

    # (b) Structured 8-motif corpus -> compact d_model=64, u=24, r=8 with positive lag signal
    syn = _make_structured_corpus(32_768, seed=17)
    syn_cfg, syn_rep = derive_v8_corpus_topology(syn, seed_cfg=spec_cfg, topo_spec=topo_spec)
    assert syn_rep["lag_stats"]["0"]["n_sig"] > 0
    assert syn_cfg.d_model == 64
    assert syn_cfg.u_per_group == 24
    assert syn_cfg.rec_rank == 8

    # (c) Richer multi-script stream scales smoothly within [96, max_d_model]
    rich = _make_rich_multi_script_corpus(18_000, seed=77)
    rich_cfg, _ = derive_v8_corpus_topology(rich, seed_cfg=spec_cfg, topo_spec=topo_spec)
    assert 96 <= rich_cfg.d_model <= topo_spec.max_d_model

    # (d) Tiny corpus (< 16 bytes) handles edge case cleanly without crash
    tiny = np.asarray([10, 20, 30, 40, 50, 60], dtype=np.uint16)
    tiny_cfg, tiny_rep = derive_v8_corpus_topology(tiny, seed_cfg=spec_cfg, topo_spec=topo_spec)
    assert tiny_cfg.d_model == topo_spec.min_d_model
    assert tiny_cfg.u_per_group == topo_spec.min_units
    assert tiny_cfg.rec_rank == topo_spec.min_rec_rank
    assert math.isfinite(float(tiny_rep["unigram_h1"]))


def test_build_v8_corpus_seed_model_all_growth_axes_and_capsule() -> None:
    train_corpus = _make_structured_corpus(16_384, seed=909)
    val_corpus = _make_structured_corpus(4_096, seed=910)
    eval_win = torch.from_numpy(val_corpus[: 8 * 65].reshape(8, 65).astype(np.int64))

    s_cfg = V8AnalyticSeedConfig(
        scan_bytes=16_384,
        window_len=64,
        max_windows=48,
        batch_size=8,
        lm_irls_steps=8,
    )
    model, rep = build_v8_corpus_seed_model(train_corpus, seed_cfg=s_cfg)
    assert rep["schema"] == "taiji-v8-corpus-seed-v2"
    assert model.count_parameters() < 2_500_000
    assert sum(int(item["channels"]) for item in rep["expr_plane"]["head_lags"]) == model.head_dim

    torch.manual_seed(909)
    rand_m = TaijiEventGraphV8(model.cfg)
    h_seed = measure_v8_seed_health(model, [eval_win])
    h_rand = measure_v8_seed_health(rand_m, [eval_win])
    assert float(h_rand["val_loss"]) - float(h_seed["val_loss"]) > 0.5

    xb = torch.from_numpy(train_corpus[:128].reshape(2, 64).astype(np.int64))
    with torch.no_grad():
        logits_0 = model.forward_stage1_byte_lm(xb).detach()

    # INV-2 capsule round-trip without preset
    cap = model.export_capsule()
    restored = TaijiEventGraphV8.from_capsule(cap)
    with torch.no_grad():
        logits_cap = restored.forward_stage1_byte_lm(xb).detach()
    assert torch.allclose(logits_0, logits_cap, atol=1e-6)

    def _assert_stage1_inv1(mutated: TaijiEventGraphV8, label: str) -> None:
        with torch.no_grad():
            logits_new = mutated.forward_stage1_byte_lm(xb).detach()
        rel = float((logits_new - logits_0).abs().max().item()) / max(
            float(logits_0.abs().max().item()), 1e-12
        )
        assert rel <= 1e-5, f"INV-1 failed for {label}: rel={rel}"

    # 1. units twin birth
    m_u = copy.deepcopy(model)
    ctrl = V7GrowthController(int(m_u.event_core.n_groups))
    gen = torch.Generator().manual_seed(29)
    d = int(m_u.cfg.d_model)
    ctrl.group_stats[1].static_credit_mat = torch.randn(d, d, generator=gen, dtype=torch.float64)
    applied_u = ctrl.apply_growth_plan(
        m_u,
        V7GrowthDecision(should_grow=True, reason="test", axis="units", deltas={1: 2}),
        step=50,
    )
    assert applied_u["events"]
    _assert_stage1_inv1(m_u, "units")

    # 2-5. bus_dim, expr_layer, serial_stage, window
    m_bus = copy.deepcopy(model)
    m_bus.grow_bus_dim_neutral_(32, seed=41)
    _assert_stage1_inv1(m_bus, "bus_dim")

    m_expr = copy.deepcopy(model)
    m_expr.grow_expr_layer_neutral_(seed=41)
    _assert_stage1_inv1(m_expr, "expr_layer")

    m_ser = copy.deepcopy(model)
    m_ser.grow_serial_stage_neutral_(seed=41)
    _assert_stage1_inv1(m_ser, "serial_stage")

    m_win = copy.deepcopy(model)
    m_win.expand_window_neutral_(32)
    _assert_stage1_inv1(m_win, "window")

    # 6-7. evidence_head and cog_dim (also check Stage-1 neutrality + cognitive finite round-trip)
    m_ev = copy.deepcopy(model)
    st0 = m_ev.init_state()
    m_ev.grow_evidence_head_neutral_()
    _assert_stage1_inv1(m_ev, "evidence_head")
    st_ev = m_ev.align_state_after_evidence_head_growth(st0, n_added=1)
    assert len(st_ev.A) == len(m_ev.cognitive.K_heads)

    m_cog = copy.deepcopy(model)
    st_c0 = m_cog.init_state()
    m_cog.grow_cog_dim_neutral_(32, seed=53)
    _assert_stage1_inv1(m_cog, "cog_dim")
    st_cg = m_cog.align_state_after_cog_growth(st_c0, 32)
    assert int(st_cg.w_work[0].numel()) == int(m_cog.cfg.d_cog)
