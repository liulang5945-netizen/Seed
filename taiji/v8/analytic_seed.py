"""Pure-forward closed-form analytic seed initializer for Taiji V8.

Constructs a structured, well-conditioned starting point for `TaijiEventGraphV8`
using corpus n-gram spectral projections, orthogonalized multi-timescale event
core ridge fits, and a convex Kronecker-Newton LM readout solver with zero
backpropagation steps.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from taiji.v8.config import V7GraphConfig
from taiji.v8.elastic import V7SerialResidualBlock, scale_floor_norm_v7
from taiji.v8.event_core import V7EventGraphCore
from taiji.v8.expr_plane import V7ExprBlock
from taiji.v8.model import TaijiEventGraphV8

__all__ = [
    "V8AnalyticSeedConfig",
    "V8CorpusTopologySpec",
    "analyze_v8_corpus_spectrum",
    "build_v8_analytic_seed_",
    "build_v8_corpus_seed_model",
    "create_v8_analytic_seeded_model",
    "derive_v8_corpus_topology",
    "measure_v8_seed_health",
]


@dataclass(frozen=True)
class V8AnalyticSeedConfig:
    """Configuration for pure-forward closed-form analytic V8 initialization."""

    scan_bytes: int = 524_288
    window_len: int = 256
    batch_size: int = 16
    max_windows: int = 192
    unigram_alpha: float = 2.0
    ngram_alpha: float = 1.0
    target_emb_rms: float = 0.60
    target_v_std: float = 0.58
    target_cand_rms: float = 0.55
    ridge_w: float = 0.50
    ridge_p: float = 0.10
    core_refine_passes: int = 2
    lm_ridge: float = 5e-4
    lm_irls_steps: int = 20
    residual_init_scale: float = 0.25
    seed: int = 20261213


@dataclass(frozen=True)
class V8CorpusTopologySpec:
    """Alignment invariants and compact bounds for corpus-direct V8 topology synthesis."""

    vocab_size: int = 259
    patch_size: int = 4
    n_groups: int = 4
    head_dim: int = 32
    min_d_model: int = 64
    max_d_model: int = 160
    bus_headroom: float = 1.40
    min_units: int = 16
    max_units: int = 48
    unit_align: int = 8
    min_rec_rank: int = 8
    max_rec_rank: int = 16
    min_d_cog: int = 32
    max_d_cog: int = 64
    min_byte_emb_dim: int = 32
    max_byte_emb_dim: int = 64
    work_buffer_cap: int = 32
    n_evidence_heads: int = 2
    n_world_heads: int = 2
    n_serial_stages: int = 1
    n_expr_layers: int = 1
    expr_conv_kernel: int = 4
    null_margin: float = 1.10
    hankel_max_windows: int = 512
    hankel_max_byte_rank: int = 64


def _extract_scan_windows(
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    *,
    vocab_size: int,
    min_len: int,
    window_len: int,
    max_windows: int,
) -> np.ndarray:
    """Extract evenly strided `(W, eff_win_len + 1)` int64 windows from a token stream."""
    if isinstance(corpus, torch.Tensor):
        n_total = int(corpus.numel())
        flat_corpus: Any = corpus.detach().cpu().reshape(-1).numpy()
    elif isinstance(corpus, np.ndarray):
        flat_corpus = corpus.reshape(-1)
        n_total = int(flat_corpus.shape[0])
    else:
        flat_corpus = np.asarray(list(corpus), dtype=np.int64).reshape(-1)
        n_total = int(flat_corpus.shape[0])

    if n_total < 3:
        raise ValueError(f"Corpus must contain at least 3 tokens, got {n_total}")

    eff_min = max(2, min(int(min_len), n_total - 1))
    eff_win = max(eff_min, min(int(window_len), n_total - 1))
    span = eff_win + 1
    max_start = max(0, n_total - span)
    w_count = min(max(1, int(max_windows)), max_start + 1)
    if max_start == 0 or w_count == 1:
        starts = np.zeros(1, dtype=np.int64)
    else:
        starts = np.linspace(0, max_start, num=w_count, dtype=np.int64)

    windows = np.stack(
        [np.asarray(flat_corpus[int(s) : int(s) + span], dtype=np.int64) for s in starts],
        axis=0,
    )
    return cast(np.ndarray, np.clip(windows, 0, max(1, int(vocab_size)) - 1))


def _ortho_matrix(
    rows: int,
    cols: int,
    *,
    gen: torch.Generator,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Generate a deterministic semi-orthogonal matrix in `float64` via QR."""
    r = max(1, int(rows))
    c = max(1, int(cols))
    transpose_out = r < c
    m, n = (c, r) if transpose_out else (r, c)
    raw = torch.randn((m, n), generator=gen, device=gen.device, dtype=torch.float64)
    q, r_mat = torch.linalg.qr(raw, mode="reduced")
    diag_sign = torch.where(torch.diag(r_mat) >= 0.0, 1.0, -1.0)
    q = q * diag_sign.unsqueeze(0)
    out = q.T if transpose_out else q
    return cast(torch.Tensor, out.to(dtype=dtype))


def _block_ortho_matrix(
    dim: int,
    block_dim: int,
    *,
    gen: torch.Generator,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Block-diagonal orthogonal matrix aligned to `block_dim` for Matryoshka safety."""
    d = int(dim)
    bd = max(1, int(block_dim))
    if d % bd != 0:
        return _ortho_matrix(d, d, gen=gen, dtype=dtype)
    mat = torch.zeros((d, d), dtype=torch.float64)
    for offset in range(0, d, bd):
        mat[offset : offset + bd, offset : offset + bd] = _ortho_matrix(
            bd, bd, gen=gen, dtype=torch.float64
        )
    return mat.to(dtype=dtype)


def _clamp_ceil_align(raw: int | float, align: int, lo: int, hi: int) -> int:
    """Round `raw` up to a positive multiple of `align`, clamped within `[lo, hi]`."""
    a = max(1, int(align))
    lo_i = int(lo)
    hi_i = max(lo_i, int(hi))
    val = int(math.ceil(float(raw)))
    if val <= 0:
        return lo_i
    aligned = ((val + a - 1) // a) * a
    return max(lo_i, min(hi_i, aligned))


def _denoised_singular_stats(s_real: torch.Tensor, noise_floor: float) -> dict[str, Any]:
    """Compute null-denoised effective rank and cumulative-energy cutoffs."""
    if int(s_real.numel()) == 0:
        return {
            "n_sig": 0,
            "r_eff": 0.0,
            "k90": 0,
            "k95": 0,
            "s0": 0.0,
            "noise_floor": round(float(noise_floor), 6),
            "excess_energy": 0.0,
        }
    sr = s_real.detach().cpu().double()
    nf = max(0.0, float(noise_floor))
    n_sig = int((sr > nf).sum().item())
    s2_excess = (sr.pow(2) - nf * nf).clamp(min=0.0)
    tot = float(s2_excess.sum().item())
    s0 = float(sr[0].item())
    if tot <= 1e-18:
        return {
            "n_sig": 0,
            "r_eff": 0.0,
            "k90": 0,
            "k95": 0,
            "s0": round(s0, 6),
            "noise_floor": round(nf, 6),
            "excess_energy": 0.0,
        }
    p = (s2_excess / tot).clamp(min=1e-18)
    r_eff = math.exp(float(-(p * torch.log(p)).sum().item()))
    cs = torch.cumsum(p, dim=0)
    k90 = int((cs < 0.90).sum().item()) + 1
    k95 = int((cs < 0.95).sum().item()) + 1
    return {
        "n_sig": n_sig,
        "r_eff": round(r_eff, 4),
        "k90": k90,
        "k95": k95,
        "s0": round(s0, 6),
        "noise_floor": round(nf, 6),
        "excess_energy": round(tot, 6),
    }


def _zero_denoised_stats(noise_floor: float = 0.0) -> dict[str, Any]:
    return {
        "n_sig": 0,
        "r_eff": 0.0,
        "k90": 0,
        "k95": 0,
        "s0": 0.0,
        "noise_floor": round(float(noise_floor), 6),
        "excess_energy": 0.0,
    }


def analyze_v8_corpus_spectrum(
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    *,
    seed_cfg: V8AnalyticSeedConfig | None = None,
    topo_spec: V8CorpusTopologySpec | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure unigram entropy, null-denoised lag spectra, and multi-horizon patch Hankel CCA."""
    s_cfg = seed_cfg if seed_cfg is not None else V8AnalyticSeedConfig()
    spec = topo_spec if topo_spec is not None else V8CorpusTopologySpec()
    t0 = time.perf_counter()

    vocab = int(spec.vocab_size)
    win_len = max(4, int(s_cfg.window_len))
    min_len = max(2, int(spec.patch_size) * 2)
    n_tot = (
        int(corpus.numel())
        if isinstance(corpus, torch.Tensor)
        else (int(corpus.size) if isinstance(corpus, np.ndarray) else len(corpus))
    )
    max_nonoverlap = max(1, n_tot // (win_len + 1))
    max_stat_windows = min(
        max_nonoverlap,
        max(
            int(s_cfg.max_windows),
            int(s_cfg.scan_bytes) // max(1, win_len),
        ),
    )
    stat_windows = _extract_scan_windows(
        corpus,
        vocab_size=vocab,
        min_len=min_len,
        window_len=win_len,
        max_windows=max_stat_windows,
    )

    k_conv = int(spec.expr_conv_kernel)
    used_lags = tuple(range(min(4, max(1, k_conv))))
    gen = torch.Generator(device="cpu").manual_seed(int(s_cfg.seed))
    byte_stats = _compute_byte_lag_svd(
        stat_windows,
        vocab_size=vocab,
        lags=used_lags,
        ngram_alpha=float(s_cfg.ngram_alpha),
        unigram_alpha=float(s_cfg.unigram_alpha),
        gen=gen,
    )

    p_uni = cast(torch.Tensor, byte_stats["p_uni"]).double().clamp(min=1e-18)
    uni_counts = cast(torch.Tensor, byte_stats["uni_counts"])
    h1 = float(-(p_uni * torch.log(p_uni)).sum().item())
    active_vocab = int((uni_counts > 0).sum().item())

    null_rng = np.random.default_rng(int(s_cfg.seed))
    shuf_flat = stat_windows.reshape(-1).copy()
    null_rng.shuffle(shuf_flat)
    shuf_windows = shuf_flat.reshape(stat_windows.shape)
    null_byte_stats = _compute_byte_lag_svd(
        shuf_windows,
        vocab_size=vocab,
        lags=(0,),
        ngram_alpha=float(s_cfg.ngram_alpha),
        unigram_alpha=float(s_cfg.unigram_alpha),
        gen=torch.Generator(device="cpu").manual_seed(int(s_cfg.seed)),
    )
    null_s0 = float(null_byte_stats["singular_values"][0][0].item())
    byte_noise_floor = float(spec.null_margin) * null_s0

    lag_stats: dict[int, dict[str, Any]] = {}
    for lag in used_lags:
        lag_stats[lag] = _denoised_singular_stats(
            byte_stats["singular_values"][lag],
            byte_noise_floor,
        )

    # Multi-horizon patch Hankel CCA on capped window slice
    horizons = (1, 2, 4, 8)
    hw = stat_windows[: min(int(spec.hankel_max_windows), int(stat_windows.shape[0]))]
    p_sz = max(1, int(spec.patch_size))
    n_p = int(hw.shape[1]) // p_sz
    e0 = cast(torch.Tensor, byte_stats["embeddings"][0]).double()
    r0 = max(1, min(int(spec.hankel_max_byte_rank), max(4, active_vocab), int(e0.shape[1])))
    patch_stats: dict[int, dict[str, Any]] = {}

    if n_p < 2:
        patch_noise_floor = 0.0
        for h in horizons:
            patch_stats[h] = _zero_denoised_stats(0.0)
    else:
        e_sub = e0[:, :r0]
        d_p = p_sz * r0
        w_cnt = int(hw.shape[0])

        def _patches_from_windows(win_arr: np.ndarray) -> torch.Tensor:
            emb = e_sub[torch.from_numpy(win_arr).long()]
            return emb[:, : n_p * p_sz, :].reshape(w_cnt, n_p, d_p)

        def _whitened_cov_pair(
            patches: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x1 = patches[:, :-1, :].reshape(-1, d_p)
            y1 = patches[:, 1:, :].reshape(-1, d_p)
            x1 = x1 - x1.mean(dim=0, keepdim=True)
            y1 = y1 - y1.mean(dim=0, keepdim=True)
            n_samp = max(1, int(x1.shape[0]))
            cx = (x1.T @ x1) / float(n_samp)
            cy = (y1.T @ y1) / float(n_samp)
            cxy = (x1.T @ y1) / float(n_samp)
            evals_x, evecs_x = torch.linalg.eigh(0.5 * (cx + cx.T))
            evals_y, evecs_y = torch.linalg.eigh(0.5 * (cy + cy.T))
            tx = max(1e-8, float(evals_x.mean().item()))
            ty = max(1e-8, float(evals_y.mean().item()))
            ix = evecs_x @ torch.diag((evals_x.clamp(min=0.0) + 1e-3 * tx).rsqrt()) @ evecs_x.T
            iy = evecs_y @ torch.diag((evals_y.clamp(min=0.0) + 1e-3 * ty).rsqrt()) @ evecs_y.T
            return ix, iy, cxy

        patches_real = _patches_from_windows(hw)
        ix_real, iy_real, _ = _whitened_cov_pair(patches_real)

        hw_shuf = hw.reshape(-1).copy()
        null_rng.shuffle(hw_shuf)
        patches_null = _patches_from_windows(hw_shuf.reshape(hw.shape))
        ix_null, iy_null, cxy_null = _whitened_cov_pair(patches_null)
        sv_null = torch.linalg.svdvals(ix_null @ cxy_null @ iy_null)
        patch_noise_floor = float(spec.null_margin) * float(sv_null[0].item())

        for h in horizons:
            if n_p <= h:
                patch_stats[h] = _zero_denoised_stats(patch_noise_floor)
                continue
            xh = patches_real[:, :-h, :].reshape(-1, d_p)
            yh = patches_real[:, h:, :].reshape(-1, d_p)
            xh = xh - xh.mean(dim=0, keepdim=True)
            yh = yh - yh.mean(dim=0, keepdim=True)
            cxy_h = (xh.T @ yh) / float(max(1, int(xh.shape[0])))
            sv_h = torch.linalg.svdvals(ix_real @ cxy_h @ iy_real)
            patch_stats[h] = _denoised_singular_stats(sv_h, patch_noise_floor)

    spectrum_report = {
        "scan_tokens": int(stat_windows.size),
        "n_windows": int(stat_windows.shape[0]),
        "window_len": int(stat_windows.shape[1] - 1),
        "hankel_windows": int(hw.shape[0]),
        "hankel_byte_rank": r0,
        "active_vocab": active_vocab,
        "unigram_h1": round(h1, 5),
        "unigram_eff_alphabet": round(math.exp(h1), 3),
        "byte_noise_floor": round(byte_noise_floor, 6),
        "patch_noise_floor": round(patch_noise_floor, 6),
        "lag_stats": {str(lag): st for lag, st in lag_stats.items()},
        "patch_horizons": {str(h): st for h, st in patch_stats.items()},
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return spectrum_report, byte_stats


def _derive_topology_from_spectrum(
    spectrum: dict[str, Any],
    spec: V8CorpusTopologySpec,
) -> tuple[V7GraphConfig, dict[str, Any]]:
    """Map denoised corpus spectrum to a compact, Matryoshka/growth-ready `V7GraphConfig`."""
    lag_raw_map = spectrum["lag_stats"]
    patch_raw_map = spectrum["patch_horizons"]
    lag = {int(k): v for k, v in lag_raw_map.items()}
    patch = {int(k): v for k, v in patch_raw_map.items()}
    active_vocab = int(spectrum["active_vocab"])

    lag0 = lag.get(0, _zero_denoised_stats())
    byte_raw = int(lag0["n_sig"]) + sum(int(st["k90"]) for l_idx, st in lag.items() if l_idx >= 1)
    byte_eff = min(byte_raw, max(active_vocab * 2, int(lag0["n_sig"])))

    p1 = patch.get(1, _zero_denoised_stats())
    p2 = patch.get(2, _zero_denoised_stats())
    p4 = patch.get(4, _zero_denoised_stats())
    p8 = patch.get(8, _zero_denoised_stats())
    patch_h1 = int(p1["n_sig"])
    patch_raw = patch_h1 + int(p2["k90"]) + int(p4["k90"])
    patch_eff = min(patch_raw, max(active_vocab * 2, patch_h1))

    r_bus = max(byte_eff, patch_eff)
    d_model = _clamp_ceil_align(
        math.ceil(float(r_bus) * float(spec.bus_headroom)),
        spec.head_dim,
        spec.min_d_model,
        spec.max_d_model,
    )

    u_raw = max(math.ceil(float(p1["r_eff"])), math.ceil(float(lag0["r_eff"])))
    u_per_group = _clamp_ceil_align(
        u_raw,
        spec.unit_align,
        spec.min_units,
        min(spec.max_units, d_model),
    )

    r_mem = max(int(p2["k95"]), int(p4["k95"]), int(p8["k95"]))
    max_r_allowed = max(
        int(spec.min_rec_rank),
        min(int(spec.max_rec_rank), ((u_per_group // 2) // 8) * 8),
    )
    rec_rank = _clamp_ceil_align(r_mem, 8, spec.min_rec_rank, max_r_allowed)

    lag1 = lag.get(1, _zero_denoised_stats())
    byte_emb_raw = max(int(lag0["n_sig"]), int(lag0["k95"]) + int(lag1["k95"]))
    byte_emb_dim = _clamp_ceil_align(
        byte_emb_raw,
        16,
        spec.min_byte_emb_dim,
        min(spec.max_byte_emb_dim, d_model),
    )

    d_cog = _clamp_ceil_align(
        d_model // 2,
        16,
        spec.min_d_cog,
        min(spec.max_d_cog, d_model),
    )
    mem_dim = _clamp_ceil_align(d_cog // 2, 8, 16, 32)

    graph_cfg = V7GraphConfig(
        n_groups=int(spec.n_groups),
        d_model=d_model,
        head_dim=int(spec.head_dim),
        d_cog=d_cog,
        u_per_group=u_per_group,
        rec_rank=rec_rank,
        byte_emb_dim=byte_emb_dim,
        patch_size=int(spec.patch_size),
        vocab_size=int(spec.vocab_size),
        n_serial_stages=int(spec.n_serial_stages),
        n_expr_layers=int(spec.n_expr_layers),
        expr_conv_kernel=int(spec.expr_conv_kernel),
        n_evidence_heads=int(spec.n_evidence_heads),
        mem_k=mem_dim,
        mem_v=mem_dim,
        work_buffer_cap=int(spec.work_buffer_cap),
        n_world_heads=int(spec.n_world_heads),
    )
    derivation = {
        "byte_raw": byte_raw,
        "byte_eff": byte_eff,
        "patch_raw": patch_raw,
        "patch_eff": patch_eff,
        "r_bus": r_bus,
        "u_raw": u_raw,
        "r_mem": r_mem,
        "byte_emb_raw": byte_emb_raw,
    }
    return graph_cfg, derivation


def derive_v8_corpus_topology(
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    *,
    seed_cfg: V8AnalyticSeedConfig | None = None,
    topo_spec: V8CorpusTopologySpec | None = None,
) -> tuple[V7GraphConfig, dict[str, Any]]:
    """Analyze corpus spectra and derive a compact `V7GraphConfig` directly from data."""
    spec = topo_spec if topo_spec is not None else V8CorpusTopologySpec()
    spectrum, byte_stats = analyze_v8_corpus_spectrum(corpus, seed_cfg=seed_cfg, topo_spec=spec)
    graph_cfg, derivation = _derive_topology_from_spectrum(spectrum, spec)
    report = {
        **spectrum,
        "derivation": derivation,
        "derived_config": graph_cfg.to_dict(),
    }
    return graph_cfg, report


def _canonicalize_vt_signs(vt: np.ndarray) -> np.ndarray:
    """Fix SVD eigenvector sign ambiguity deterministically per mode."""
    abs_vt = np.abs(vt)
    idx = np.argmax(abs_vt, axis=1)
    signs = np.where(vt[np.arange(vt.shape[0]), idx] >= 0.0, 1.0, -1.0)
    return cast(np.ndarray, vt * signs[:, None])


def _compute_byte_lag_svd(
    windows_np: np.ndarray,
    *,
    vocab_size: int,
    lags: Sequence[int] = (0, 1, 2, 3),
    ngram_alpha: float = 1.0,
    unigram_alpha: float = 2.0,
    gen: torch.Generator,
) -> dict[str, Any]:
    """Compute smoothed unigram priors and lag-specific centered Hellinger SVD bases."""
    v = int(vocab_size)
    flat = windows_np.reshape(-1)
    uni_counts = np.bincount(flat, minlength=v).astype(np.float64)
    total = float(uni_counts.sum())
    p_uni = (uni_counts + float(unigram_alpha) / float(v)) / max(1.0, total + float(unigram_alpha))
    sqrt_p = np.sqrt(np.maximum(p_uni, 1e-12))

    embeddings: dict[int, torch.Tensor] = {}
    singular_values: dict[int, torch.Tensor] = {}
    seq_span = int(windows_np.shape[1])

    for raw_lag in lags:
        lag = int(raw_lag)
        jitter = _ortho_matrix(v, v, gen=gen, dtype=torch.float64).numpy() * 1e-2
        if seq_span - 1 - lag < 1:
            e_mat = np.eye(v, dtype=np.float64) + jitter
            embeddings[lag] = torch.from_numpy(e_mat)
            singular_values[lag] = torch.zeros(v, dtype=torch.float64)
            continue

        x_tok = windows_np[:, : seq_span - 1 - lag].reshape(-1)
        y_tok = windows_np[:, 1 + lag :].reshape(-1)
        pair_idx = x_tok * v + y_tok
        counts = np.bincount(pair_idx, minlength=v * v).astype(np.float64).reshape(v, v)

        row_sum = counts.sum(axis=1, keepdims=True)
        t_mat = (counts + float(ngram_alpha) * p_uni[None, :]) / (row_sum + float(ngram_alpha))
        d_mat = np.sqrt(np.maximum(t_mat, 0.0)) - sqrt_p[None, :]
        w_d = np.sqrt(p_uni + 1e-6)[:, None] * d_mat

        _, s_vals, vt = np.linalg.svd(w_d, full_matrices=False)
        vt = _canonicalize_vt_signs(vt)
        e_mat = d_mat @ vt.T

        col_var = (p_uni[:, None] * (e_mat**2)).sum(axis=0)
        max_var = max(float(col_var.max()), 1e-12)
        e_mat = e_mat / np.sqrt(col_var[None, :] + 0.02 * max_var + 1e-8)

        unseen = uni_counts == 0.0
        if np.any(unseen):
            e_mat[unseen] = e_mat[unseen] + jitter[unseen]

        embeddings[lag] = torch.from_numpy(np.ascontiguousarray(e_mat))
        singular_values[lag] = torch.from_numpy(np.ascontiguousarray(s_vals.astype(np.float64)))

    return {
        "p_uni": torch.from_numpy(np.ascontiguousarray(p_uni)),
        "uni_counts": torch.from_numpy(np.ascontiguousarray(uni_counts)),
        "embeddings": embeddings,
        "singular_values": singular_values,
    }


def _fill_spectral_columns(
    src_e: torch.Tensor,
    n_cols: int,
    *,
    col_offset: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Extract `n_cols` normalized spectral columns starting at `col_offset`."""
    v, r_avail = int(src_e.shape[0]), int(src_e.shape[1])
    if n_cols <= 0:
        return torch.empty((v, 0), dtype=torch.float64), col_offset
    cols: list[torch.Tensor] = []
    cur = int(col_offset)
    while len(cols) < n_cols:
        if cur < r_avail:
            cols.append(src_e[:, cur])
            cur += 1
        else:
            remain = n_cols - len(cols)
            q_pad = _ortho_matrix(v, remain, gen=gen, dtype=torch.float64)
            cols.extend(0.25 * q_pad[:, j] for j in range(remain))
            cur += remain
            break
    return torch.stack(cols, dim=1), cur


@torch.no_grad()
def _seed_text_organ_(
    model: TaijiEventGraphV8,
    byte_stats: dict[str, Any],
    windows_t: torch.Tensor,
    cfg: V8AnalyticSeedConfig,
    gen: torch.Generator,
) -> dict[str, Any]:
    """Seed `text_organ` (`byte_emb`, multi-lag `conv1`, and PCA-ordered `to_event`)."""
    organ = model.text_organ
    dev = organ.byte_emb.weight.device
    dt = organ.byte_emb.weight.dtype
    v = organ.vocab_size
    c_dim = organ.byte_emb_dim
    d_out = organ.d_model

    p_uni = cast(torch.Tensor, byte_stats["p_uni"])
    embs = cast(dict[int, torch.Tensor], byte_stats["embeddings"])
    e0 = embs[0]
    e1 = embs.get(1, e0)

    k0 = c_dim // 2
    k1 = c_dim - k0
    b0, _ = _fill_spectral_columns(e0, k0, col_offset=0, gen=gen)
    b1, _ = _fill_spectral_columns(e1, k1, col_offset=0, gen=gen)
    byte_w = torch.cat([b0, b1], dim=1)
    mean_b = (p_uni.unsqueeze(1) * byte_w).sum(dim=0, keepdim=True)
    byte_w = byte_w - mean_b
    rms_b = math.sqrt(max(1e-12, float((p_uni.unsqueeze(1) * byte_w.pow(2)).sum(dim=0).mean())))
    byte_w = byte_w * (0.85 / rms_b)
    organ.byte_emb.weight.data.copy_(byte_w.to(device=dev, dtype=dt))

    # Multi-lag causal conv1 (kernel_size=3 -> taps [lag=2, lag=1, lag=0])
    k_conv = int(organ.conv1.kernel_size[0])
    w_conv = torch.zeros((c_dim, c_dim, k_conv), dtype=torch.float64)
    eye_c = torch.eye(c_dim, dtype=torch.float64)
    q_mix = _ortho_matrix(c_dim, c_dim, gen=gen, dtype=torch.float64)
    w_conv[:, :, k_conv - 1] = 0.50 * eye_c + 0.20 * q_mix
    if k_conv >= 2:
        w_conv[:, :, k_conv - 2] = 0.25 * _ortho_matrix(c_dim, c_dim, gen=gen, dtype=torch.float64)
    if k_conv >= 3:
        w_conv[:, :, k_conv - 3] = 0.25 * _ortho_matrix(c_dim, c_dim, gen=gen, dtype=torch.float64)
    organ.conv1.weight.data.copy_(w_conv.to(device=dev, dtype=dt))
    if organ.conv1.bias is not None:
        organ.conv1.bias.data.zero_()

    # Collect patch_means in mini-batches and fit PCA-ordered Matryoshka `to_event`
    inp = windows_t[:, :-1].to(device=dev, dtype=torch.long)
    p_sz = max(1, int(model.cfg.patch_size))
    pm_list: list[torch.Tensor] = []
    for start in range(0, int(inp.shape[0]), max(1, int(cfg.batch_size))):
        chunk = inp[start : start + int(cfg.batch_size)]
        emb = organ.byte_emb(chunk)
        conv_feat = F.silu(organ.conv1(F.pad(emb.transpose(1, 2), (2, 0)))).transpose(1, 2)
        n_p = (int(chunk.shape[1]) + p_sz - 1) // p_sz
        pad_len = n_p * p_sz - int(chunk.shape[1])
        if pad_len > 0:
            conv_feat = F.pad(conv_feat, (0, 0, 0, pad_len))
        pm_chunk = conv_feat.reshape(int(chunk.shape[0]), n_p, p_sz, c_dim).mean(dim=2)
        pm_list.append(pm_chunk.detach().cpu().reshape(-1, c_dim).double())

    pm_all = torch.cat(pm_list, dim=0)
    mean_pm = pm_all.mean(dim=0)
    pm_c = pm_all - mean_pm.unsqueeze(0)
    n_pm = max(1, int(pm_c.shape[0]))
    cov_pm = (pm_c.T @ pm_c) / float(n_pm)
    _, evecs = torch.linalg.eigh(cov_pm)
    evecs = evecs.flip(dims=(1,))

    w_ev = torch.zeros((d_out, c_dim), dtype=torch.float64)
    top_k = min(c_dim, d_out)
    w_ev[:top_k, :] = evecs[:, :top_k].T
    if d_out > c_dim:
        offset = c_dim
        while offset < d_out:
            chunk_rows = min(c_dim, d_out - offset)
            q_tail = _ortho_matrix(chunk_rows, c_dim, gen=gen, dtype=torch.float64)
            w_ev[offset : offset + chunk_rows, :] = 0.55 * (q_tail @ evecs.T)
            offset += chunk_rows

    u_raw = pm_c @ w_ev.T
    rms_u = math.sqrt(max(1e-12, float(u_raw.pow(2).mean().item())))
    scale = float(cfg.target_emb_rms) / rms_u
    w_final = w_ev * scale
    b_final = -(w_final @ mean_pm)
    organ.to_event.weight.data.copy_(w_final.to(device=dev, dtype=dt))
    if organ.to_event.bias is not None:
        organ.to_event.bias.data.copy_(b_final.to(device=dev, dtype=dt))

    return {
        "vocab_size": v,
        "patch_samples": n_pm,
        "u_patch_rms_target": float(cfg.target_emb_rms),
    }


@torch.no_grad()
def _trace_event_core(
    core: V7EventGraphCore,
    u_patches: torch.Tensor,
    *,
    batch_size: int,
    d_ref: float,
) -> dict[str, torch.Tensor]:
    """Trace `V7EventGraphCore` over `u_patches[:, :-1]` matching `step_patch_batched`."""
    bsz_tot, n_patches, d_a = u_patches.shape
    n_steps = max(0, n_patches - 1)
    g_cnt = core.n_groups
    u_m = max(core.u_counts)
    r_m = max(core.r_counts)
    dev, dt = u_patches.device, u_patches.dtype
    _, _, _, u_mask, r_mask = core._eff_limits(core.u_counts)
    packed = core.prepare_packed_weights(d_a=d_a, u_m=u_m, r_m=r_m)
    kvqp_w, pm_w, rclw_w, w_out_w, w_in_w, p_w, c_b, l_b, w_b, b_s, eta_s = packed

    hd = core.head_dim
    nh = d_a // hd
    attn_scale = 1.0 / math.sqrt(float(hd))

    xb_all: list[torch.Tensor] = []
    v_all_list: list[torch.Tensor] = []
    z_all_list: list[torch.Tensor] = []
    cand_all_list: list[torch.Tensor] = []

    u_in_seq = u_patches[:, :n_steps, :]
    for b0 in range(0, bsz_tot, max(1, int(batch_size))):
        u_sub = u_in_seq[b0 : b0 + int(batch_size)]
        b_cur = int(u_sub.shape[0])
        h_st = torch.zeros((g_cnt, b_cur, d_a), device=dev, dtype=dt)
        z_st = torch.zeros((g_cnt, b_cur, u_m), device=dev, dtype=dt)
        a_st = torch.zeros((g_cnt, b_cur, u_m), device=dev, dtype=dt)

        u_flat = u_sub.reshape(b_cur * n_steps, d_a).unsqueeze(0).expand(g_cnt, -1, -1)
        q_stat = (
            torch.bmm(u_flat, core.W_qu[:, :d_a, :d_a])
            .reshape(g_cnt, b_cur, n_steps, d_a)
            .permute(2, 0, 1, 3)
        )
        x_stat = (
            torch.bmm(u_flat, core.W_pu[:, :d_a, :d_a])
            .reshape(g_cnt, b_cur, n_steps, d_a)
            .permute(2, 0, 1, 3)
        )

        xb_steps: list[torch.Tensor] = []
        v_steps: list[torch.Tensor] = []
        z_steps: list[torch.Tensor] = []
        cand_steps: list[torch.Tensor] = []

        for p_idx in range(n_steps):
            h_n = scale_floor_norm_v7(h_st, d_ref=d_ref, energy_ratio=1.0)
            k_st, v_st, q_h, ph = torch.bmm(h_n, kvqp_w).chunk(4, dim=-1)
            q_all = q_h + q_stat[p_idx]

            k_mh = k_st.transpose(0, 1).reshape(b_cur, g_cnt, nh, hd).permute(0, 2, 1, 3)
            v_mh = v_st.transpose(0, 1).reshape(b_cur, g_cnt, nh, hd).permute(0, 2, 1, 3)
            q_mh = q_all.transpose(0, 1).reshape(b_cur, g_cnt, nh, hd).permute(0, 2, 1, 3)
            attn = F.softmax(torch.matmul(q_mh, k_mh.transpose(-1, -2)) * attn_scale, dim=-1)
            m_all = (
                torch.matmul(attn, v_mh)
                .permute(0, 2, 1, 3)
                .reshape(b_cur, g_cnt, d_a)
                .transpose(0, 1)
            )
            xb = ph + torch.bmm(m_all, pm_w) + x_stat[p_idx]

            rclw = torch.bmm(xb, rclw_w)
            r_proj, c_proj, l_proj, w_proj = rclw.split([u_m, u_m, d_a, d_a], dim=-1)
            z_lat = torch.bmm(z_st, w_out_w)
            if r_mask is not None:
                z_lat = z_lat * r_mask
            v_all = r_proj + torch.bmm(z_lat, w_in_w) - b_s * a_st
            c_g = torch.sigmoid(c_proj + c_b)
            z_next = c_g * z_st + (1.0 - c_g) * torch.tanh(v_all)
            if u_mask is not None:
                z_next = z_next * u_mask
            a_next = (1.0 - eta_s) * a_st + eta_s * z_next
            if u_mask is not None:
                a_next = a_next * u_mask

            ell = torch.sigmoid(l_proj + l_b)
            cand_pre = w_proj + w_b + torch.bmm(z_next, p_w)
            h_next = (1.0 - ell) * h_st + ell * torch.tanh(cand_pre)

            xb_steps.append(xb)
            v_steps.append(v_all)
            z_steps.append(z_next)
            cand_steps.append(cand_pre)
            h_st, z_st, a_st = h_next, z_next, a_next

        # (G, b_cur, n_steps, dim) -> (G, b_cur * n_steps, dim)
        xb_all.append(
            torch.stack(xb_steps, dim=2).reshape(g_cnt, b_cur * n_steps, d_a).cpu().double()
        )
        v_all_list.append(
            torch.stack(v_steps, dim=2).reshape(g_cnt, b_cur * n_steps, u_m).cpu().double()
        )
        z_all_list.append(
            torch.stack(z_steps, dim=2).reshape(g_cnt, b_cur * n_steps, u_m).cpu().double()
        )
        cand_all_list.append(
            torch.stack(cand_steps, dim=2).reshape(g_cnt, b_cur * n_steps, d_a).cpu().double()
        )

    return {
        "xb": torch.cat(xb_all, dim=1),
        "v_all": torch.cat(v_all_list, dim=1),
        "z_next": torch.cat(z_all_list, dim=1),
        "cand_pre": torch.cat(cand_all_list, dim=1),
    }


def _logit(prob: float) -> float:
    p = max(1e-5, min(1.0 - 1e-5, float(prob)))
    return math.log(p / (1.0 - p))


@torch.no_grad()
def _seed_event_core_(
    model: TaijiEventGraphV8,
    windows_t: torch.Tensor,
    cfg: V8AnalyticSeedConfig,
    gen: torch.Generator,
) -> dict[str, Any]:
    """Construct multi-timescale `event_core` units & closed-form `W_w / P / W_bias`."""
    core = model.event_core
    dev, dt = core.R.device, core.R.dtype
    g_cnt = core.n_groups
    d = core.d_model
    hd = model.head_dim

    core.R.data.zero_()
    core.C_proj.data.zero_()
    core.c_bias.data.zero_()
    core.W_out.data.zero_()
    core.W_in.data.zero_()
    core.P.data.zero_()
    core.W_bias.data.zero_()
    core.b_raw.data.zero_()
    core.eta_raw.data.fill_(-1.5)

    c_targets: list[float] = []
    for gi in range(g_cnt):
        u_g = core.u_counts[gi]
        r_g = core.r_counts[gi]
        frac = float(gi) / float(max(1, g_cnt - 1))
        c_t = 0.25 + 0.65 * frac
        ell_t = 0.70 - 0.45 * frac
        c_targets.append(c_t)

        core.c_bias.data[gi, :u_g].fill_(_logit(c_t))
        core.L_bias.data[gi].fill_(_logit(ell_t))
        core.b_raw.data[gi, :u_g].fill_(-1.8)
        core.eta_raw.data[gi, :u_g].fill_(-1.5)

        core.W_pu.data[gi].copy_(
            (0.85 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_ph.data[gi].copy_(
            (0.30 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_pm.data[gi].copy_(
            (0.25 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_k.data[gi].copy_(
            (0.50 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_v.data[gi].copy_(
            (0.50 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_qh.data[gi].copy_(
            (0.50 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_qu.data[gi].copy_(
            (0.50 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_l.data[gi].copy_(
            (0.25 * _block_ortho_matrix(d, hd, gen=gen)).to(device=dev, dtype=dt)
        )

        core.C_proj.data[gi, :, :u_g].copy_(
            (0.25 * _ortho_matrix(d, u_g, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_out.data[gi, :u_g, :r_g].copy_(
            (0.35 * _ortho_matrix(u_g, r_g, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_in.data[gi, :r_g, :u_g].copy_(
            (0.35 * _ortho_matrix(r_g, u_g, gen=gen)).to(device=dev, dtype=dt)
        )
        core.M_z.data[gi, :, :u_g].copy_(
            (0.05 * _ortho_matrix(core.d_cog, u_g, gen=gen)).to(device=dev, dtype=dt)
        )
        core.W_w.data[gi].copy_((0.30 * torch.eye(d, dtype=dt)).to(device=dev))

    inp = windows_t[:, :-1].to(device=dev, dtype=torch.long)
    u_chunks: list[torch.Tensor] = []
    for start in range(0, int(inp.shape[0]), max(1, int(cfg.batch_size))):
        chunk = inp[start : start + int(cfg.batch_size)]
        u_chunks.append(
            model.text_organ.encode_patches(chunk, patch_size=model.cfg.patch_size).detach()
        )
    u_patches = torch.cat(u_chunks, dim=0)
    n_patches = int(u_patches.shape[1])

    if n_patches < 2:
        for gi in range(g_cnt):
            u_g = core.u_counts[gi]
            core.R.data[gi, :, :u_g].copy_(
                (0.50 * _ortho_matrix(d, u_g, gen=gen)).to(device=dev, dtype=dt)
            )
            core.P.data[gi, :u_g, :].copy_(
                (0.10 * _ortho_matrix(u_g, d, gen=gen)).to(device=dev, dtype=dt)
            )
        return {"skipped_tiny": True, "group_r2": [0.0 for _ in range(g_cnt)]}

    u_fut = u_patches[:, 1:, :].detach().cpu().double()  # (W, N_p-1, d)
    n_w, n_steps, _ = u_fut.shape
    y_targets: list[torch.Tensor] = []
    for gi in range(g_cnt):
        if gi == 0:
            y_g = u_fut.clone()
        else:
            beta_g = 0.70 * c_targets[gi]
            y_g = torch.empty_like(u_fut)
            acc = u_fut[:, -1, :].clone()
            y_g[:, -1, :] = acc
            for p_idx in range(n_steps - 2, -1, -1):
                acc = (1.0 - beta_g) * u_fut[:, p_idx, :] + beta_g * acc
                y_g[:, p_idx, :] = acc
        y_flat = y_g.reshape(n_w * n_steps, d)
        y_rms = math.sqrt(max(1e-12, float(y_flat.pow(2).mean().item())))
        y_targets.append(y_flat * (float(cfg.target_cand_rms) / y_rms))

    # Pass 0: fit orthogonal `R` aligned to predictive input-target modes & calibrated variance
    trace0 = _trace_event_core(core, u_patches, batch_size=cfg.batch_size, d_ref=model.d_ref)
    for gi in range(g_cnt):
        u_g = core.u_counts[gi]
        x_g = trace0["xb"][gi]
        y_g = y_targets[gi]
        x_c = x_g - x_g.mean(dim=0, keepdim=True)
        y_c = y_g - y_g.mean(dim=0, keepdim=True)
        n_samp = max(1, int(x_c.shape[0]))
        cov_x = (x_c.T @ x_c) / float(n_samp)
        s_xy = (x_c.T @ y_c) / float(n_samp)
        g_xy = s_xy @ s_xy.T
        m_sym = cov_x / (float(torch.trace(cov_x).item()) / float(d) + 1e-12) + 2.0 * g_xy / (
            float(torch.trace(g_xy).item()) / float(d) + 1e-12
        )
        m_sym = 0.5 * (m_sym + m_sym.T)
        _, evecs = torch.linalg.eigh(m_sym)
        evecs = evecs.flip(dims=(1,))

        if u_g <= d:
            v_g = evecs[:, :u_g]
        else:
            extra_v = _ortho_matrix(d, u_g - d, gen=gen, dtype=torch.float64)
            v_g = torch.cat([evecs, extra_v], dim=1)

        proj = x_c @ v_g
        var_j = proj.pow(2).mean(dim=0)
        med_var = float(var_j.median().item())
        scale_j = float(cfg.target_v_std) / torch.sqrt(var_j + max(1e-6, 0.15 * med_var))
        r_g = v_g * scale_j.unsqueeze(0)
        core.R.data[gi, :, :u_g].copy_(r_g.to(device=dev, dtype=dt))

    # Refinement passes: solve joint ridge regression for [W_w, P, W_bias]
    group_r2 = [0.0 for _ in range(g_cnt)]
    for _pass_idx in range(max(1, int(cfg.core_refine_passes))):
        tr = _trace_event_core(core, u_patches, batch_size=cfg.batch_size, d_ref=model.d_ref)
        for gi in range(g_cnt):
            u_g = core.u_counts[gi]
            x_g = tr["xb"][gi]
            z_g = tr["z_next"][gi, :, :u_g]
            y_g = y_targets[gi]
            n_samp = int(x_g.shape[0])
            ones = torch.ones((n_samp, 1), dtype=torch.float64)
            phi = torch.cat([x_g, z_g, ones], dim=1)
            gram = (phi.T @ phi) / float(max(1, n_samp))
            rhs = (phi.T @ y_g) / float(max(1, n_samp))

            tr_x = max(1e-8, float(torch.trace(gram[:d, :d]).item()) / float(d))
            tr_z = max(1e-8, float(torch.trace(gram[d : d + u_g, d : d + u_g]).item()) / float(u_g))
            reg = torch.cat(
                [
                    torch.full((d,), float(cfg.ridge_w) * tr_x, dtype=torch.float64),
                    torch.full((u_g,), float(cfg.ridge_p) * tr_z, dtype=torch.float64),
                    torch.tensor([1e-4], dtype=torch.float64),
                ]
            )
            gram = gram + torch.diag(reg)
            coef = torch.linalg.solve(gram, rhs)

            w_w_g = coef[:d, :].clone()
            p_g = coef[d : d + u_g, :].clone()
            w_b_g = coef[-1, :].clone()

            # Ensure every unit readout row is strictly non-zero for INV-1 twin split
            row_norms = p_g.norm(dim=1)
            tiny_rows = row_norms < 1e-5
            if bool(tiny_rows.any().item()):
                n_tiny = int(tiny_rows.sum().item())
                p_g[tiny_rows] = 1e-3 * _ortho_matrix(n_tiny, d, gen=gen, dtype=torch.float64)

            cand = phi @ torch.cat([w_w_g, p_g, w_b_g.unsqueeze(0)], dim=0)
            cand_rms = math.sqrt(max(1e-12, float(cand.pow(2).mean().item())))
            sc = max(0.25, min(2.0, float(cfg.target_cand_rms) / cand_rms))
            w_w_g = w_w_g * sc
            p_g = p_g * sc
            w_b_g = w_b_g * sc

            y_var = max(1e-12, float(y_g.var(unbiased=False).item()))
            mse = float((y_g - cand).pow(2).mean().item())
            group_r2[gi] = round(1.0 - mse / y_var, 5)

            core.W_w.data[gi].copy_(w_w_g.to(device=dev, dtype=dt))
            core.P.data[gi, :u_g, :].copy_(p_g.to(device=dev, dtype=dt))
            core.W_bias.data[gi].copy_(w_b_g.to(device=dev, dtype=dt))

    return {"skipped_tiny": False, "group_r2": group_r2}


def _allocate_head_lags(
    head_dim: int,
    conv_kernel: int,
    lag_energies: Sequence[float] | None = None,
) -> list[tuple[int, int]]:
    """Return `(lag, n_channels)` partition inside each head in lag-ascending order."""
    hd = int(head_dim)
    k = max(1, min(4, int(conv_kernel)))
    if k == 1:
        return [(0, hd)]
    if lag_energies is not None:
        energies = [
            max(0.0, float(lag_energies[l_idx])) if l_idx < len(lag_energies) else 0.0
            for l_idx in range(k)
        ]
        tot_e = sum(energies)
        min_ch = 2 if hd >= 2 * k else (1 if hd >= k else 0)
        if tot_e > 1e-12 and min_ch > 0:
            rem = hd - k * min_ch
            max_sqrt = max(math.sqrt(e) for e in energies)
            weights = [math.sqrt(e) + 0.10 * max_sqrt for e in energies]
            w_sum = sum(weights)
            exact = [float(rem) * (w / w_sum) for w in weights]
            extra = [int(math.floor(x)) for x in exact]
            leftover = rem - sum(extra)
            order = sorted(
                range(k),
                key=lambda idx: (-round(exact[idx] - float(extra[idx]), 12), idx),
            )
            for idx in order[:leftover]:
                extra[idx] += 1
            counts_adapt = [min_ch + extra[idx] for idx in range(k)]
            return [(lag, cnt) for lag, cnt in enumerate(counts_adapt) if cnt > 0]
    counts: list[int] = []
    if k >= 4:
        c0 = max(1, hd // 2)
        c1 = max(1, hd // 4)
        c2 = max(1, hd // 8)
        c3 = max(0, hd - (c0 + c1 + c2))
        counts = [c0, c1, c2, c3] if c3 > 0 else [c0, c1, hd - (c0 + c1)]
    elif k == 3:
        c0 = max(1, hd // 2)
        c1 = max(1, hd // 4)
        counts = [c0, c1, max(1, hd - (c0 + c1))]
    else:
        c0 = max(1, hd // 2)
        counts = [c0, max(1, hd - c0)]
    return [(lag, cnt) for lag, cnt in enumerate(counts) if cnt > 0]


@torch.no_grad()
def _solve_kronecker_newton_lm_head(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    p_uni: torch.Tensor,
    ridge: float,
    irls_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Solve regularized multinomial logistic regression via cached-eigenspace Newton."""
    n_tok, d = features.shape
    v = int(p_uni.shape[0])
    f64 = features.double()
    y_i = targets.long()

    mu_f = f64.mean(dim=0)
    f_c = f64 - mu_f.unsqueeze(0)
    cov_f = (f_c.T @ f_c) / float(max(1, n_tok))
    cov_f = 0.5 * (cov_f + cov_f.T)
    eigvals, q_mat = torch.linalg.eigh(cov_f)
    eigvals = eigvals.clamp(min=0.0)

    w_cur = torch.zeros((v, d), dtype=torch.float64)
    b_cur = torch.log(p_uni.double().clamp(min=1e-12))
    b_cur = b_cur - b_cur.mean()

    chunk_sz = 8192
    lam = float(ridge)
    f_c32 = f_c.float()

    def _eval_obj(
        w_m: torch.Tensor, b_v: torch.Tensor, *, need_grad: bool
    ) -> tuple[float, float, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        ce_sum = 0.0
        c_sum = torch.zeros(v, dtype=torch.float64) if need_grad else None
        g_b_sum = torch.zeros(v, dtype=torch.float64) if need_grad else None
        g_w_sum = torch.zeros((v, d), dtype=torch.float64) if need_grad else None

        w_t32 = w_m.float().T
        for s0 in range(0, n_tok, chunk_sz):
            s1 = min(n_tok, s0 + chunk_sz)
            fc_sub32 = f_c32[s0:s1]
            y_sub = y_i[s0:s1]
            logits = (fc_sub32 @ w_t32).double() + b_v.unsqueeze(0)
            lse = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.gather(1, y_sub.unsqueeze(1)).squeeze(1)
            ce_sum += float((lse - tgt_logits).sum().item())
            if need_grad:
                assert c_sum is not None and g_b_sum is not None and g_w_sum is not None
                probs = torch.exp(logits - lse.unsqueeze(1))
                c_sum += (probs * (1.0 - probs)).sum(dim=0)
                resid = probs
                resid[torch.arange(s1 - s0), y_sub] -= 1.0
                g_b_sum += resid.sum(dim=0)
                g_w_sum += (resid.float().T @ fc_sub32).double()

        inv_n = 1.0 / float(max(1, n_tok))
        ce_mean = ce_sum * inv_n
        reg_term = 0.5 * lam * float((w_m * w_m).sum().item())
        j_val = ce_mean + reg_term
        if not need_grad:
            return j_val, ce_mean, None, None, None

        assert c_sum is not None and g_b_sum is not None and g_w_sum is not None
        grad_w = g_w_sum * inv_n + lam * w_m
        grad_b = g_b_sum * inv_n
        c_k = (c_sum * inv_n).clamp(min=0.005, max=0.25)
        return j_val, ce_mean, grad_w, grad_b, c_k

    j_cur, ce_cur, grad_w, grad_b, c_k = _eval_obj(w_cur, b_cur, need_grad=True)
    ce_start = ce_cur
    steps_taken = 0

    for _step in range(max(0, int(irls_steps))):
        assert grad_w is not None and grad_b is not None and c_k is not None
        g_rot = grad_w @ q_mat
        denom = c_k.unsqueeze(1) * eigvals.unsqueeze(0) + lam
        dw = -((g_rot / denom) @ q_mat.T)
        db = -(grad_b / (c_k + 1e-4))
        db = db - db.mean()

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125):
            w_try = w_cur + alpha * dw
            b_try = b_cur + alpha * db
            j_try, ce_try, _, _, _ = _eval_obj(w_try, b_try, need_grad=False)
            if j_try < j_cur - 1e-9:
                w_cur, b_cur = w_try, b_try
                steps_taken += 1
                accepted = True
                break
        if not accepted:
            break
        j_cur, ce_cur, grad_w, grad_b, c_k = _eval_obj(w_cur, b_cur, need_grad=True)

    b_final = b_cur - (w_cur @ mu_f)
    b_final = b_final - b_final.mean()
    return (
        w_cur,
        b_final,
        {
            "irls_steps_taken": steps_taken,
            "ce_start": round(float(ce_start), 5),
            "ce_final": round(float(ce_cur), 5),
            "reg_obj_final": round(float(j_cur), 5),
        },
    )


@torch.no_grad()
def _seed_expr_plane_and_bridges_(
    model: TaijiEventGraphV8,
    byte_stats: dict[str, Any],
    windows_t: torch.Tensor,
    cfg: V8AnalyticSeedConfig,
    gen: torch.Generator,
    *,
    lag_energies: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Seed `expr_plane` multi-lag spectral embeddings, DeltaNet, residual bridges & LM head."""
    expr = model.expr_plane
    dev = expr.expr_byte_emb.weight.device
    dt = expr.expr_byte_emb.weight.dtype
    d = model.cfg.d_model
    hd = model.head_dim
    nh = d // hd
    v = expr.vocab_size
    s_res = float(cfg.residual_init_scale)

    # Gentle residual branch scaling preserves early gradient stability
    for blk_m in model.serial_stages:
        blk = cast(V7SerialResidualBlock, blk_m)
        blk.w_down.weight.data.mul_(s_res)
    model.wb_out.weight.data.mul_(s_res)
    model.readout_v.weight.data.mul_(0.5)
    expr.ctx_out.weight.data.mul_(s_res)

    for idx, expr_blk_m in enumerate(expr.expr_layers):
        expr_blk = cast(V7ExprBlock, expr_blk_m)
        if idx == 0:
            q_blk = _block_ortho_matrix(d, hd, gen=gen, dtype=torch.float64)
            expr_blk.rec.w_v.weight.data.copy_((s_res * q_blk).to(device=dev, dtype=dt))
        else:
            expr_blk.rec.w_v.weight.data.mul_(s_res)
        expr_blk.ffn.w_down.weight.data.mul_(s_res)

    # Head-aligned multi-lag conv + Matryoshka-ordered spectral byte embeddings
    k_conv = expr.conv.kernel_size
    head_lags = _allocate_head_lags(hd, k_conv, lag_energies=lag_energies)
    expr.conv.weight.data.zero_()
    expr.conv.bias.data.zero_()

    p_uni = cast(torch.Tensor, byte_stats["p_uni"])
    embs = cast(dict[int, torch.Tensor], byte_stats["embeddings"])
    lag_cursors: dict[int, int] = {lag: 0 for lag, _ in head_lags}
    emb_w = torch.zeros((v, d), dtype=torch.float64)

    for h_idx in range(nh):
        ch_cursor = h_idx * hd
        for lag, ch_cnt in head_lags:
            e_src = embs.get(lag, embs[0])
            spec_cols, next_cursor = _fill_spectral_columns(
                e_src, ch_cnt, col_offset=lag_cursors[lag], gen=gen
            )
            lag_cursors[lag] = next_cursor
            ch_slice = slice(ch_cursor, ch_cursor + ch_cnt)
            emb_w[:, ch_slice] = spec_cols
            expr.conv.weight.data[ch_slice, 0, k_conv - 1 - lag] = 1.0
            ch_cursor += ch_cnt

    mean_e = (p_uni.unsqueeze(1) * emb_w).sum(dim=0, keepdim=True)
    emb_w = emb_w - mean_e
    rms_e = math.sqrt(max(1e-12, float((p_uni.unsqueeze(1) * emb_w.pow(2)).sum(dim=0).mean())))
    emb_w = emb_w * (float(cfg.target_emb_rms) / rms_e)
    expr.expr_byte_emb.weight.data.copy_(emb_w.to(device=dev, dtype=dt))

    # GatedDeltaNetRecurrence: head-orthogonal Q/K/G, well-conditioned diagonal V, skip=0.75
    rec = expr.recurrence
    rec.w_v.weight.data.copy_((0.75 * torch.eye(d, dtype=torch.float64)).to(device=dev, dtype=dt))
    rec.w_q.weight.data.copy_(
        (0.50 * _block_ortho_matrix(d, hd, gen=gen, dtype=torch.float64)).to(device=dev, dtype=dt)
    )
    rec.w_k.weight.data.copy_(
        (0.50 * _block_ortho_matrix(d, hd, gen=gen, dtype=torch.float64)).to(device=dev, dtype=dt)
    )
    rec.w_g.weight.data.copy_(
        (0.25 * _block_ortho_matrix(d, hd, gen=gen, dtype=torch.float64)).to(device=dev, dtype=dt)
    )
    if rec.w_g.bias is not None:
        rec.w_g.bias.data.fill_(1.0)
    rec.d_skip.data.fill_(0.75)

    # Collect pre-`expr_lm_head` features via forward pre-hook (0 backprop)
    was_tr = model.training
    model.eval()
    feats_list: list[torch.Tensor] = []
    tgts_list: list[torch.Tensor] = []

    def _capture_hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
        feat_t = cast(torch.Tensor, args[0]).detach().cpu().reshape(-1, d)
        feats_list.append(feat_t)

    hook = expr.expr_lm_head.register_forward_pre_hook(_capture_hook)
    try:
        bsz = max(1, int(cfg.batch_size))
        for start in range(0, int(windows_t.shape[0]), bsz):
            win_sub = windows_t[start : start + bsz].to(device=dev, dtype=torch.long)
            model.forward_stage1_byte_lm(win_sub[:, :-1])
            tgts_list.append(win_sub[:, 1:].detach().cpu().reshape(-1))
    finally:
        hook.remove()
        model.train(was_tr)

    f_all = torch.cat(feats_list, dim=0)
    y_all = torch.cat(tgts_list, dim=0)
    w_lm, b_lm, lm_stats = _solve_kronecker_newton_lm_head(
        f_all,
        y_all,
        p_uni=p_uni,
        ridge=float(cfg.lm_ridge),
        irls_steps=int(cfg.lm_irls_steps),
    )
    expr.expr_lm_head.weight.data.copy_(w_lm.to(device=dev, dtype=dt))
    if expr.expr_lm_head.bias is not None:
        expr.expr_lm_head.bias.data.copy_(b_lm.to(device=dev, dtype=dt))

    return {
        "lm_tokens": int(y_all.numel()),
        "head_lags": [{"lag": lag, "channels": cnt} for lag, cnt in head_lags],
        **lm_stats,
    }


def _mean_abs_offdiag_cos(mat: torch.Tensor) -> float:
    """Mean |cos| across off-diagonal column pairs of `(d, u)` matrix."""
    u = int(mat.shape[1])
    if u <= 1:
        return 0.0
    m64 = mat.detach().cpu().double()
    norms = m64.norm(dim=0, keepdim=True).clamp(min=1e-12)
    m_n = m64 / norms
    cos_m = (m_n.T @ m_n).abs()
    off_sum = float(cos_m.sum().item() - torch.diagonal(cos_m).sum().item())
    return off_sum / float(u * (u - 1))


@torch.no_grad()
def measure_v8_seed_health(
    model: TaijiEventGraphV8,
    eval_batches: torch.Tensor | Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Measure Stage-1 CE/BPB and structural pre-activation health without mutating weights."""
    batches: list[torch.Tensor] = (
        [eval_batches] if isinstance(eval_batches, torch.Tensor) else list(eval_batches)
    )
    if not batches:
        raise ValueError("eval_batches must not be empty")

    dev = model.device
    was_tr = model.training
    model.eval()

    d_a = model._eff_d_model()
    nll_sum = 0.0
    tok_count = 0
    max_abs_logit = 0.0
    v_tp_sum = 0.0
    v_tp_cnt = 0

    def _wv_hook(_mod: torch.nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal v_tp_sum, v_tp_cnt
        th = torch.tanh(output.detach().float())
        tp = 1.0 - th * th
        v_tp_sum += float(tp.sum().item())
        v_tp_cnt += int(tp.numel())

    u_chunks: list[torch.Tensor] = []
    hook = model.expr_plane.recurrence.w_v.register_forward_hook(_wv_hook)
    try:
        for batch in batches:
            xb = batch.to(device=dev, dtype=torch.long)
            if int(xb.shape[1]) < 2:
                continue
            inp, tgt = xb[:, :-1], xb[:, 1:]
            logits = model.forward_stage1_byte_lm(inp)
            max_abs_logit = max(max_abs_logit, float(logits.detach().abs().max().item()))
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
            )
            nll_sum += float(loss.item())
            tok_count += int(tgt.numel())
            u_chunks.append(
                model.text_organ.encode_patches(
                    inp, patch_size=model.cfg.patch_size, d_active=d_a
                ).detach()
            )
    finally:
        hook.remove()
        model.train(was_tr)

    val_loss = nll_sum / float(max(1, tok_count))
    val_bpb = val_loss / math.log(2.0)

    core = model.event_core
    tp_z_by_g: list[float] = []
    tp_cand_by_g: list[float] = []
    cos_r_by_g: list[float] = []

    if u_chunks and int(u_chunks[0].shape[1]) >= 2:
        u_all = torch.cat(u_chunks, dim=0)
        tr = _trace_event_core(
            core, u_all, batch_size=max(1, int(u_all.shape[0])), d_ref=model.d_ref
        )
        for gi in range(core.n_groups):
            u_g = core.u_counts[gi]
            v_g = tr["v_all"][gi, :, :u_g]
            c_g = tr["cand_pre"][gi]
            tp_z_by_g.append(round(float((1.0 - torch.tanh(v_g).pow(2)).mean().item()), 5))
            tp_cand_by_g.append(round(float((1.0 - torch.tanh(c_g).pow(2)).mean().item()), 5))
            cos_r_by_g.append(round(_mean_abs_offdiag_cos(core.R.data[gi, :, :u_g]), 6))
    else:
        for gi in range(core.n_groups):
            u_g = core.u_counts[gi]
            tp_z_by_g.append(1.0)
            tp_cand_by_g.append(1.0)
            cos_r_by_g.append(round(_mean_abs_offdiag_cos(core.R.data[gi, :, :u_g]), 6))

    lm_head = model.expr_plane.expr_lm_head
    lm_w_std = float(lm_head.weight.detach().float().std(unbiased=False).item())
    lm_b_std = (
        float(lm_head.bias.detach().float().std(unbiased=False).item())
        if lm_head.bias is not None
        else 0.0
    )
    return {
        "val_loss": round(val_loss, 5),
        "val_bpb": round(val_bpb, 5),
        "tokens": tok_count,
        "mean_tanh_prime_z": round(sum(tp_z_by_g) / max(1, len(tp_z_by_g)), 5),
        "group_tanh_prime_z": tp_z_by_g,
        "mean_tanh_prime_cand": round(sum(tp_cand_by_g) / max(1, len(tp_cand_by_g)), 5),
        "group_tanh_prime_cand": tp_cand_by_g,
        "mean_abs_cos_R": round(sum(cos_r_by_g) / max(1, len(cos_r_by_g)), 6),
        "group_abs_cos_R": cos_r_by_g,
        "deltanet_tanh_prime_v": round(v_tp_sum / float(max(1, v_tp_cnt)), 5),
        "lm_head_weight_std": round(lm_w_std, 5),
        "lm_head_bias_std": round(lm_b_std, 5),
        "max_abs_logit": round(max_abs_logit, 4),
        "params": model.count_parameters(),
        "group_units": list(core.u_counts),
        "group_rec_ranks": list(core.r_counts),
    }


@torch.no_grad()
def build_v8_analytic_seed_(
    model: TaijiEventGraphV8,
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    cfg: V8AnalyticSeedConfig | None = None,
    *,
    _precomputed_byte_stats: dict[str, Any] | None = None,
    _lag_energies: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Initialize an existing `TaijiEventGraphV8` in-place via pure-forward closed-form seed."""
    seed_cfg = cfg if cfg is not None else V8AnalyticSeedConfig()
    t0 = time.perf_counter()
    vocab = int(model.cfg.vocab_size)
    win_len = max(4, int(seed_cfg.window_len))
    min_len = max(2, int(model.cfg.patch_size) * 2)

    max_stat_windows = max(
        int(seed_cfg.max_windows),
        int(seed_cfg.scan_bytes) // max(1, win_len),
    )
    stat_windows = _extract_scan_windows(
        corpus,
        vocab_size=vocab,
        min_len=min_len,
        window_len=win_len,
        max_windows=max_stat_windows,
    )
    neural_windows = _extract_scan_windows(
        corpus,
        vocab_size=vocab,
        min_len=min_len,
        window_len=win_len,
        max_windows=int(seed_cfg.max_windows),
    )
    windows_t = torch.from_numpy(neural_windows)

    gen = torch.Generator(device="cpu").manual_seed(int(seed_cfg.seed))
    k_conv = int(model.expr_plane.conv.kernel_size)
    used_lags = tuple(range(min(4, max(1, k_conv))))
    if _precomputed_byte_stats is not None:
        byte_stats = _precomputed_byte_stats
    else:
        byte_stats = _compute_byte_lag_svd(
            stat_windows,
            vocab_size=vocab,
            lags=used_lags,
            ngram_alpha=float(seed_cfg.ngram_alpha),
            unigram_alpha=float(seed_cfg.unigram_alpha),
            gen=gen,
        )

    organ_stats = _seed_text_organ_(model, byte_stats, windows_t, seed_cfg, gen)
    core_stats = _seed_event_core_(model, windows_t, seed_cfg, gen)
    expr_stats = _seed_expr_plane_and_bridges_(
        model,
        byte_stats,
        windows_t,
        seed_cfg,
        gen,
        lag_energies=_lag_energies,
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "schema": "taiji-v8-analytic-seed-v1",
        "elapsed_s": round(elapsed_s, 4),
        "stat_tokens": int(stat_windows.size),
        "neural_windows": int(neural_windows.shape[0]),
        "window_len": int(neural_windows.shape[1] - 1),
        "text_organ": organ_stats,
        "event_core": core_stats,
        "expr_plane": expr_stats,
        "params": model.count_parameters(),
        "group_units": list(model.event_core.u_counts),
        "group_rec_ranks": list(model.event_core.r_counts),
    }


def build_v8_corpus_seed_model(
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    *,
    seed_cfg: V8AnalyticSeedConfig | None = None,
    topo_spec: V8CorpusTopologySpec | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[TaijiEventGraphV8, dict[str, Any]]:
    """Synthesize both compact `TaijiEventGraphV8` topology and closed-form weights from corpus."""
    s_cfg = seed_cfg if seed_cfg is not None else V8AnalyticSeedConfig()
    spec = topo_spec if topo_spec is not None else V8CorpusTopologySpec()
    spectrum, byte_stats = analyze_v8_corpus_spectrum(corpus, seed_cfg=s_cfg, topo_spec=spec)
    graph_cfg, derivation = _derive_topology_from_spectrum(spectrum, spec)

    torch.manual_seed(int(s_cfg.seed))
    model = TaijiEventGraphV8(graph_cfg, dtype=dtype)
    if device is not None:
        model = model.to(device)

    lag_map = spectrum["lag_stats"]
    lag_energies = [
        float(lag_map[str(lag_idx)]["excess_energy"]) for lag_idx in sorted(int(k) for k in lag_map)
    ]
    seed_rep = build_v8_analytic_seed_(
        model,
        corpus,
        s_cfg,
        _precomputed_byte_stats=byte_stats,
        _lag_energies=lag_energies,
    )
    report: dict[str, Any] = {
        **seed_rep,
        "schema": "taiji-v8-corpus-seed-v2",
        "derivation": derivation,
        "derived_config": graph_cfg.to_dict(),
        "corpus_spectrum": spectrum,
    }
    return model, report


def create_v8_analytic_seeded_model(
    graph_cfg: V7GraphConfig,
    corpus: np.ndarray | torch.Tensor | Sequence[int],
    seed_cfg: V8AnalyticSeedConfig | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[TaijiEventGraphV8, dict[str, Any]]:
    """Instantiate `TaijiEventGraphV8` and apply `build_v8_analytic_seed_` in one call."""
    seed_use = seed_cfg if seed_cfg is not None else V8AnalyticSeedConfig()
    torch.manual_seed(int(seed_use.seed))
    model = TaijiEventGraphV8(graph_cfg, dtype=dtype)
    if device is not None:
        model = model.to(device)
    report = build_v8_analytic_seed_(model, corpus, seed_use)
    return model, report
