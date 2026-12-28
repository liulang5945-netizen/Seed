"""Taiji Event Neural Graph v8 (`taiji-native-event-graph-v8`) - the clean cut.

Extracted from the frozen v7 model (owner ruling 2026-12-13, design v1.6 R31):
the architecture is UNCHANGED (same saturation profile, same data/schedule
shape - the V7/V8 pair differs only in the growth mechanics, which is the
controlled variable of the end-to-end comparison).  What changed:

CUT: `grow_units_neutral_` and `grow_units_split_` model wrappers - the only
units birth is the Theorem-1 twin split, and the controller dispatches it
straight to `event_core.grow_units_split_p_` (no wrapper indirection).

CHANGED: `prune_units_equal_standing_` routes a condemned member of a still-
UNDIFFERENTIATED registered twin pair through merge-into-sibling instead of
a naked cut (the +1.19e-3 measured harm of the naked cut grows with
differentiation; design v1.6 section 5).

EXTENDED: the capsule carries the twin registry (`twin_pairs`, `birth_seq`)
through the same channel as `group_unit_ids` (INV-2), and the rebuild path
uses `event_core.grow_unit_slots_` (topology-only plumbing, never a birth).

KEPT verbatim: every macro zero-perturbation wrapper, the equal-standing
prunes, state alignment, the organ/subject/cognitive machinery.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from taiji.event_graph_v5 import (
    annealed_distill_alpha,
    compute_stage1_annealed_byte_distill_loss,
    compute_v5_option_losses,
    world_duration_target_and_loss,
)
from taiji.v8.cognitive_ports import V7CognitiveSubsystem
from taiji.v8.config import (
    SCHEMA,
    V7_OPTION_KINDS,
    V7_PRESETS,
    V7DeviceActivationProfile,
    V7ExpressionState,
    V7GraphConfig,
    V7SubjectState,
)
from taiji.v8.elastic import (
    MatryoshkaLinear,
    PrefixEnergyTracker,
    V7SerialResidualBlock,
    scale_floor_norm_v7,
)
from taiji.v8.event_core import V7AdditiveResidualGroup, V7ByteTextOrgan, V7EventGraphCore
from taiji.v8.expr_plane import V7ExprBlock, V7ExpressionPlane
from taiji.v8.homeostasis import V7HomeostaticGateBank

__all__ = [
    "SCHEMA",
    "V7_OPTION_KINDS",
    "V7_PRESETS",
    "TaijiEventGraphV8",
    "asdict_safe_state_v7",
    "annealed_distill_alpha",
    "compute_stage1_annealed_byte_distill_loss",
    "compute_v5_option_losses",
    "world_duration_target_and_loss",
]

_MAX_WB_MASK_CACHE_ENTRIES = 16
_WB_MASK_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_wb_masks(
    n_patches: int, eff_cap: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(n_patches), int(eff_cap), device)
    cached = _WB_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        idx_t = torch.arange(n_patches, device=device)
        diff = idx_t.unsqueeze(1) - idx_t.unsqueeze(0)
        wb_mask = (diff >= 0) & (diff < eff_cap)
        diff_c = diff.clamp(min=0, max=eff_cap - 1)
        masks = (wb_mask, diff_c)
    if len(_WB_MASK_CACHE) >= _MAX_WB_MASK_CACHE_ENTRIES:
        _WB_MASK_CACHE.pop(next(iter(_WB_MASK_CACHE)))
    _WB_MASK_CACHE[key] = masks
    return masks


def asdict_safe_state_v7(state: V7SubjectState) -> dict[str, Any]:
    return state.to_dict()


class TaijiEventGraphV8(nn.Module):
    """Modular, Matryoshka-elastic, endogenously self-calibrating Event Graph v7."""

    def __init__(
        self, cfg: V7GraphConfig | None = None, *, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else V7GraphConfig()
        self.dtype = dtype
        c = self.cfg

        self.d_ref: float = float(c.d_ref) if float(c.d_ref) > 0.0 else float(c.d_model)
        self.head_dim: int = int(c.head_dim)
        taus = list(c.taus[: c.n_groups])
        while len(taus) < c.n_groups:
            taus.append(taus[-1] * 10.0)
        deltas = list(c.deltas[: c.n_evidence_heads])
        while len(deltas) < c.n_evidence_heads:
            deltas.append(deltas[-1] * 2.0 if deltas else 0.0)

        self.text_organ = V7ByteTextOrgan(
            vocab_size=c.vocab_size,
            byte_emb_dim=c.byte_emb_dim,
            d_model=c.d_model,
            dtype=dtype,
        )
        self.event_core = V7EventGraphCore(
            n_groups=c.n_groups,
            d_model=c.d_model,
            head_dim=self.head_dim,
            d_cog=c.d_cog,
            u_per_group=c.u_per_group,
            rec_rank=c.rec_rank,
            p_drives=c.p_drives,
            taus=taus,
            gamma_min=c.gamma_min,
            gamma_max=c.gamma_max,
            dtype=dtype,
        )
        self.residual_groups = nn.ModuleList()

        serial_h = max(c.d_model, int(round(c.d_model * c.serial_hidden_mult)))
        self.serial_stages = nn.ModuleList(
            [
                V7SerialResidualBlock(c.d_model, serial_h, neutral=(i > 0), dtype=dtype)
                for i in range(max(0, int(c.n_serial_stages)))
            ]
        )

        # Common group readout on main bus
        self.readout_q_h = MatryoshkaLinear(c.d_model, c.d_model, bias=True, dtype=dtype)
        self.readout_q_g = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.readout_v = MatryoshkaLinear(c.d_model, 1, bias=False, dtype=dtype)
        self.readout_res = MatryoshkaLinear(
            c.d_model, c.d_model, bias=False, zero_init=True, dtype=dtype
        )

        # Causal working-buffer self-attention (fixed head_dim, contiguous prefix sliceable)
        self.wb_q = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_k = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_v = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_q = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_k = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_u_v = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        self.wb_out = MatryoshkaLinear(c.d_model, c.d_model, bias=False, dtype=dtype)
        n_heads = c.d_model // self.head_dim
        self.wb_rel_bias = nn.Parameter(torch.zeros(n_heads, c.work_buffer_cap, dtype=dtype))

        self.expr_plane = V7ExpressionPlane(
            vocab_size=c.vocab_size,
            d_model=c.d_model,
            head_dim=self.head_dim,
            work_buffer_cap=c.work_buffer_cap,
            n_expr_layers=c.n_expr_layers,
            serial_hidden_mult=c.serial_hidden_mult,
            recurrence=c.expr_recurrence,
            conv_kernel=c.expr_conv_kernel,
            dtype=dtype,
        )

        self.cognitive = V7CognitiveSubsystem(
            n_groups=c.n_groups,
            d_model=c.d_model,
            d_cog=c.d_cog,
            n_evidence_heads=c.n_evidence_heads,
            mem_k=c.mem_k,
            mem_v=c.mem_v,
            p_drives=c.p_drives,
            n_options=c.n_options,
            n_obj_slots=c.n_obj_slots,
            n_world_heads=c.n_world_heads,
            deltas=deltas,
            lambda_min=c.lambda_min,
            max_contributions=c.max_contributions,
            max_support_sets=c.max_support_sets,
            max_weight_mass=c.max_weight_mass,
            world_time_unit_s=c.world_time_unit_s,
            risk_horizon_s=c.risk_horizon_s,
            dtype=dtype,
        )

        self.gates = V7HomeostaticGateBank(
            n_bus_heads=n_heads,
            n_serial_stages=len(self.serial_stages),
            n_expr_layers=len(self.expr_plane.expr_layers),
            n_evidence_heads=len(self.cognitive.K_heads),
            wb_cap=c.work_buffer_cap,
        )
        self.energy_tracker = PrefixEnergyTracker()
        self.device_profile: V7DeviceActivationProfile | None = None
        self.growth_lineage: list[dict[str, Any]] = []
        self._window_thaw_start: int = int(c.work_buffer_cap)
        self._window_thaw_remaining: int = 0
        self._grad_checkpointing: bool = False
        self._grad_checkpoint_chunk: int = 16
        self._last_enc_digest: str = self.encoder_param_digest()

    @property
    def device(self) -> torch.device:
        return self.cognitive.lambdas.device

    @property
    def lambdas(self) -> torch.nn.Parameter:
        return self.cognitive.lambdas

    @property
    def wb_n_heads(self) -> int:
        return self.cfg.d_model // self.head_dim

    @property
    def groups(self) -> list[int]:
        """Compatibility accessor returning per-group active unit counts if queried directly."""
        return list(self.event_core.u_counts)

    @property
    def grad_checkpointing(self) -> bool:
        return self._grad_checkpointing

    @property
    def grad_checkpoint_chunk(self) -> int:
        return self._grad_checkpoint_chunk

    def set_grad_checkpointing(
        self, enabled: bool = True, *, event_core_chunk: int | None = None
    ) -> None:
        """Toggle runtime-only segmented gradient checkpointing (not stored in capsules)."""
        self._grad_checkpointing = bool(enabled)
        if event_core_chunk is not None:
            self._grad_checkpoint_chunk = max(1, int(event_core_chunk))
        self.event_core.grad_checkpointing = self._grad_checkpointing
        self.event_core.grad_checkpoint_chunk = self._grad_checkpoint_chunk
        self.expr_plane.grad_checkpointing = self._grad_checkpointing

    # =========================================================================
    # Device Profile, Matryoshka Prefix Energy Ratio & Gate Accessors
    # =========================================================================
    def _sync_gates_(self) -> None:
        self.gates.sync_lengths(
            n_bus_heads=self.wb_n_heads,
            n_serial_stages=len(self.serial_stages),
            n_expr_layers=len(self.expr_plane.expr_layers),
            n_evidence_heads=len(self.cognitive.K_heads),
            wb_cap=self.cfg.work_buffer_cap,
        )

    def _eff_d_model(self) -> int:
        prof = self.device_profile
        if prof is not None and prof.active_d_model is not None:
            raw = max(self.head_dim, min(self.cfg.d_model, int(prof.active_d_model)))
            return max(self.head_dim, (raw // self.head_dim) * self.head_dim)
        return self.cfg.d_model

    def _eff_energy_ratio(self, d_a: int) -> float:
        return self.energy_tracker.get_ratio(d_a, self.cfg.d_model)

    @torch.no_grad()
    def observe_prefix_energies_(
        self, bus_tensor: torch.Tensor, widths: Sequence[int] | None = None
    ) -> dict[int, float]:
        if widths is None:
            n_h = self.cfg.d_model // self.head_dim
            widths = [k * self.head_dim for k in range(1, n_h + 1)]
        return self.energy_tracker.observe(bus_tensor, widths)

    @torch.no_grad()
    def step_d_ref_anneal_(self, ema_rate: float = 0.001) -> float:
        """Fix #4: Smoothly anneal `d_ref` toward current `d_model` after zero-perturbation birth."""
        rate = max(0.0, min(1.0, float(ema_rate)))
        self.d_ref = (1.0 - rate) * self.d_ref + rate * float(self.cfg.d_model)
        return self.d_ref

    @torch.no_grad()
    def step_window_tail_thaw_(self, *, rate: float = 0.005, target_bias: float = -1.5) -> int:
        """Smoothly thaw newly opened window tail biases toward `target_bias`."""
        if self._window_thaw_remaining <= 0:
            return 0
        s = max(0, min(int(self._window_thaw_start), int(self.cfg.work_buffer_cap)))
        if s >= int(self.cfg.work_buffer_cap):
            self._window_thaw_remaining = 0
            return 0
        r = max(1e-5, min(0.2, float(rate)))
        tgt = float(target_bias)
        for bias in (self.wb_rel_bias, self.expr_plane.ctx_rel_bias):
            if s < bias.shape[1]:
                tail = bias[:, s:]
                tail.copy_(torch.where(tail < tgt, (1.0 - r) * tail + r * tgt, tail))
        self._window_thaw_remaining = max(0, int(self._window_thaw_remaining) - 1)
        return self._window_thaw_remaining

    def _eff_group_units(self) -> list[int]:
        prof = self.device_profile
        if prof is None or prof.active_group_units is None:
            return list(self.event_core.u_counts)
        return [
            (
                max(1, min(self.event_core.u_counts[i], int(prof.active_group_units[i])))
                if i < len(prof.active_group_units)
                else self.event_core.u_counts[i]
            )
            for i in range(self.event_core.n_groups)
        ]

    def _eff_wb_cap(self) -> int:
        cap = int(self.cfg.work_buffer_cap)
        prof = self.device_profile
        if prof is not None and prof.active_wb_cap is not None:
            return max(1, min(cap, int(prof.active_wb_cap)))
        return cap

    def _eff_scalar_gates(
        self, base: Sequence[float], overlay: Sequence[float] | None
    ) -> list[float]:
        out = []
        for i, v in enumerate(base):
            s = (
                1.0
                if (overlay is None or i >= len(overlay))
                else max(0.0, min(1.0, float(overlay[i])))
            )
            out.append(max(0.0, min(1.0, float(v))) * s)
        return out

    def _eff_serial_scalars(self) -> list[float]:
        self._sync_gates_()
        ov = self.device_profile.serial_stage_scale if self.device_profile else None
        return self._eff_scalar_gates(self.gates.serial_stage_gates, ov)

    def _eff_expr_scalars(self) -> list[float]:
        self._sync_gates_()
        ov = self.device_profile.expr_layer_scale if self.device_profile else None
        return self._eff_scalar_gates(self.gates.expr_layer_gates, ov)

    def _eff_evidence_scalars(self) -> list[float]:
        self._sync_gates_()
        ov = self.device_profile.evidence_head_scale if self.device_profile else None
        return self._eff_scalar_gates(self.gates.evidence_head_gates, ov)

    def _eff_bus_masks(
        self, dev: torch.device, dt: torch.dtype, *, d_a: int, emit_leaves: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self._sync_gates_()
        nh_a = d_a // self.head_dim
        head_vals = [max(0.0, min(1.0, float(v))) for v in self.gates.bus_head_gates[:nh_a]]
        all_ones = all(v >= 1.0 for v in head_vals)
        emit_bus = bool(emit_leaves and self.gates.tracks_axis("bus_dim"))
        if not emit_bus and all_ones:
            return None, None
        head_t = (
            self.gates.bus_head_tensor(head_vals, device=dev, dtype=dt)
            if emit_bus
            else torch.tensor(head_vals, device=dev, dtype=dt)
        )
        if head_t is None:
            return None, None
        bus_gate_vec = head_t.repeat_interleave(self.head_dim)[:d_a]
        dead_mask = (
            (bus_gate_vec.detach() > 0.0).to(dtype=dt) if any(v <= 0.0 for v in head_vals) else None
        )
        return bus_gate_vec, dead_mask

    def _effective_rel_bias(
        self, raw_bias: torch.Tensor, eff_cap: int, dtype: torch.dtype, *, emit_leaves: bool
    ) -> torch.Tensor:
        base = raw_bias[:, :eff_cap].to(dtype=dtype)
        tail_s = max(0, min(int(self.gates.window_tail_start), eff_cap))
        tail_g = float(self.gates.window_tail_gate)
        emit_win = bool(emit_leaves and self.gates.tracks_axis("window"))
        if tail_s >= eff_cap or (tail_g >= 1.0 and not emit_win):
            return base
        g_t = (
            self.gates.leaf_scalar("window", 0, tail_g, device=base.device, dtype=dtype)
            if emit_win
            else tail_g
        )
        neg_val = torch.full((), -20.0, device=base.device, dtype=dtype)
        tail = base[:, tail_s:]
        blended = (
            g_t * tail + (1.0 - g_t) * neg_val
            if isinstance(g_t, torch.Tensor) or g_t > 0.0
            else neg_val.expand_as(tail)
        )
        return torch.cat([base[:, :tail_s], blended], dim=1)

    def set_homeostatic_gate_(self, axis: str, index: int | None, value: float) -> float:
        self._sync_gates_()
        return self.gates.set_gate(axis, index, value)

    def get_homeostatic_gates(self) -> dict[str, Any]:
        self._sync_gates_()
        return self.gates.to_dict()

    def collect_sensitivity_grads(self) -> dict[tuple[str, int], float]:
        return self.gates.collect_sensitivity_grads()

    def set_device_activation_profile(self, profile: V7DeviceActivationProfile | None) -> None:
        self.device_profile = profile

    @staticmethod
    def _rank_active_scales(gates: Sequence[float], ratio: float, min_keep: int) -> list[float]:
        n = len(gates)
        if n == 0:
            return []
        keep_cnt = min(n, max(max(0, int(min_keep)), int(math.ceil(n * ratio))))
        ranked = sorted(range(n), key=lambda i: (-float(gates[i]), i))
        keep_set = set(ranked[:keep_cnt])
        return [1.0 if i in keep_set else 0.0 for i in range(n)]

    def configure_for_device(
        self,
        compute_budget: float = 1.0,
        *,
        min_wb_cap: int = 32,
        min_bus_heads: int = 2,
        min_units_ratio: float = 0.5,
        min_serial_stages: int = 1,
        min_expr_layers: int = 1,
        min_evidence_heads: int = 1,
        name: str | None = None,
    ) -> V7DeviceActivationProfile:
        """Configure true contiguous Matryoshka reduced-width profile for target device budget."""
        self._sync_gates_()
        b = max(0.05, min(1.0, float(compute_budget)))
        if b >= 0.999:
            self.device_profile = None
            return V7DeviceActivationProfile(name=name or "full", compute_budget=1.0)

        n_h = self.wb_n_heads
        min_h = min(n_h, max(1, int(min_bus_heads)))
        tgt_h = max(min_h, min(n_h, int(round(n_h * max(b, float(min_h) / float(n_h))))))
        d_a = tgt_h * self.head_dim

        u_ratio = max(float(min_units_ratio), b)
        au = [
            max(max(4, int(round(ug * min_units_ratio))), min(ug, int(round(ug * u_ratio))))
            for ug in self.event_core.u_counts
        ]
        wb_lo = min(self.cfg.work_buffer_cap, max(8, int(min_wb_cap)))
        wb_act = max(wb_lo, min(self.cfg.work_buffer_cap, int(round(self.cfg.work_buffer_cap * b))))

        prof = V7DeviceActivationProfile(
            name=name or f"budget_{int(round(b * 100))}",
            compute_budget=b,
            active_d_model=d_a,
            active_group_units=au,
            serial_stage_scale=self._rank_active_scales(
                self.gates.serial_stage_gates, b, min_serial_stages
            ),
            expr_layer_scale=self._rank_active_scales(
                self.gates.expr_layer_gates, b, min_expr_layers
            ),
            evidence_head_scale=self._rank_active_scales(
                self.gates.evidence_head_gates, b, min_evidence_heads
            ),
            active_wb_cap=wb_act,
        )
        self.device_profile = prof
        return prof

    def active_compute_ratio(self) -> float:
        d_frac = float(self._eff_d_model()) / float(max(1, self.cfg.d_model))
        u_frac = float(sum(self._eff_group_units())) / float(max(1, sum(self.event_core.u_counts)))
        wb_frac = float(self._eff_wb_cap()) / float(max(1, self.cfg.work_buffer_cap))
        return max(0.05, min(1.0, 0.5 * d_frac * d_frac + 0.3 * u_frac + 0.2 * wb_frac))

    def active_device_summary(self) -> dict[str, Any]:
        eff_st = self._eff_serial_scalars()
        eff_ex = self._eff_expr_scalars()
        eff_ev = self._eff_evidence_scalars()
        return {
            "profile_name": self.device_profile.name if self.device_profile else "full",
            "compute_budget": self.device_profile.compute_budget if self.device_profile else 1.0,
            "active_d_model": self._eff_d_model(),
            "active_serial_stages": sum(1 for g in eff_st if g > 0.0),
            "active_expr_layers": sum(1 for g in eff_ex if g > 0.0),
            "active_evidence_heads": sum(1 for g in eff_ev if g > 0.0),
            "active_wb_cap": self._eff_wb_cap(),
            "active_group_units": self._eff_group_units(),
            "active_compute_ratio": round(self.active_compute_ratio(), 4),
        }

    # =========================================================================
    # Shared Helpers (Readout, Serial Stages, Sliding WB Context, Parameter Counts)
    # =========================================================================
    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def count_stage1_active_parameters(self) -> int:
        """Measure parameters actively receiving gradients on a pure Stage-1 language forward."""
        was_tr = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        x = torch.randint(
            0, max(2, self.cfg.vocab_size), (1, max(8, self.cfg.patch_size * 2)), device=self.device
        )
        out = self.forward_stage1_byte_lm(x[:, :-1])
        out.sum().backward()
        active = sum(int(p.numel()) for p in self.parameters() if p.grad is not None)
        self.zero_grad(set_to_none=True)
        self.gates.clear_pending_leaves()
        self.train(was_tr)
        return active

    def topology_summary(self) -> dict[str, Any]:
        return {
            "d_model": self.cfg.d_model,
            "head_dim": self.head_dim,
            "d_ref": round(self.d_ref, 4),
            "d_cog": self.cognitive.d_cog,
            "n_groups": self.event_core.n_groups,
            "group_units": list(self.event_core.u_counts),
            "group_rec_ranks": list(self.event_core.r_counts),
            "n_serial_stages": len(self.serial_stages),
            "n_expr_layers": len(self.expr_plane.expr_layers),
            "n_residual_groups": len(self.residual_groups),
            "n_evidence_heads": len(self.cognitive.K_heads),
            "work_buffer_cap": self.cfg.work_buffer_cap,
            "expr_recurrence": self.cfg.expr_recurrence,
            "total_params": self.count_parameters(),
        }

    def encoder_param_digest(self) -> str:
        """Hash active cognitive evidence encoder and text_organ params (bus-growth invariant)."""
        h = hashlib.sha256()
        h.update(b"cog:")
        h.update(self.cognitive.encoder_param_digest().encode("utf-8"))
        # Hash text_organ while ignoring zero-initialized rows appended by grow_bus_dim_neutral_
        h.update(b"text_organ:")
        for name in ("byte_emb.weight", "conv1.weight", "conv1.bias"):
            p = dict(self.text_organ.named_parameters()).get(name)
            if p is not None:
                h.update(name.encode("utf-8"))
                h.update(p.detach().cpu().float().numpy().tobytes())
        to_w = self.text_organ.to_event.weight.detach().cpu().float()
        row_mask = to_w.abs().sum(dim=1) > 0.0
        h.update(b"to_event.weight.active")
        h.update(to_w[row_mask].numpy().tobytes())
        if self.text_organ.to_event.bias is not None:
            to_b = self.text_organ.to_event.bias.detach().cpu().float()
            h.update(b"to_event.bias.active")
            h.update(to_b[row_mask].numpy().tobytes())
        return h.hexdigest()[:16]

    def check_and_bump_enc_rev_(self, state: V7SubjectState) -> bool:
        cur = self.encoder_param_digest()
        if cur != self._last_enc_digest:
            self._last_enc_digest = cur
            state.enc_rev += 1
            return True
        return False

    def policy_chain_digest(self, *, legal_mask_version: str = "v7-mask-1") -> str:
        h = hashlib.sha256()
        h.update(legal_mask_version.encode())
        h.update(str(self.topology_summary()).encode())
        for name, p in sorted(self.named_parameters()):
            h.update(name.encode())
            h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    def _apply_serial_stages(
        self,
        x: torch.Tensor,
        *,
        d_a: int,
        eff_gates: Sequence[torch.Tensor | float],
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        energy_ratio: float,
    ) -> torch.Tensor:
        out = x if dead_mask is None else x * dead_mask
        use_ckpt = bool(self._grad_checkpointing and self.training and torch.is_grad_enabled())
        for idx, blk_m in enumerate(self.serial_stages):
            g: torch.Tensor | float = eff_gates[idx] if idx < len(eff_gates) else 1.0
            if not isinstance(g, torch.Tensor) and float(g) <= 0.0:
                continue
            blk = cast(V7SerialResidualBlock, blk_m)
            if use_ckpt:

                def _run_serial_stage(
                    x_in: torch.Tensor,
                    gate_in: torch.Tensor | float,
                    bg_v: torch.Tensor | None,
                    dm_t: torch.Tensor | None,
                    _blk: V7SerialResidualBlock = blk,
                ) -> torch.Tensor:
                    return cast(
                        torch.Tensor,
                        _blk(
                            x_in,
                            d_active=d_a,
                            gate=gate_in,
                            bus_gate_vec=bg_v,
                            dead_mask=dm_t,
                            d_ref=self.d_ref,
                            energy_ratio=energy_ratio,
                        ),
                    )

                out = cast(
                    torch.Tensor,
                    torch_checkpoint(
                        _run_serial_stage,
                        out,
                        g,
                        bus_gate_vec,
                        dead_mask,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    ),
                )
            else:
                out = blk(
                    out,
                    d_active=d_a,
                    gate=g,
                    bus_gate_vec=bus_gate_vec,
                    dead_mask=dead_mask,
                    d_ref=self.d_ref,
                    energy_ratio=energy_ratio,
                )
        return out

    def common_group_readout(
        self,
        h_list: Sequence[torch.Tensor],
        goal: torch.Tensor | None = None,
        res_h: Sequence[torch.Tensor] | None = None,
        *,
        d_a: int | None = None,
        bus_gate_vec: torch.Tensor | None = None,
        dead_mask: torch.Tensor | None = None,
        goal_pre_gated: bool = False,
    ) -> torch.Tensor:
        dev, dt = self.device, self.lambdas.dtype
        da = self._eff_d_model() if d_a is None else int(d_a)
        if not h_list:
            base = torch.zeros(da, device=dev, dtype=dt)
        else:
            H = torch.stack([t[..., :da] for t in h_list], dim=0)
            if dead_mask is not None:
                H = H * dead_mask
            g_vec = goal[..., :da] if goal is not None else torch.zeros(da, device=dev, dtype=dt)
            if bus_gate_vec is not None and not goal_pre_gated:
                g_vec = g_vec * bus_gate_vec
            rq = self.readout_q_h(H, in_dim=da, out_dim=da) + self.readout_q_g(
                g_vec, in_dim=da, out_dim=da
            ).unsqueeze(0)
            if bus_gate_vec is not None:
                rq = rq * bus_gate_vec
            scores = self.readout_v(torch.tanh(rq), in_dim=da, out_dim=1).squeeze(-1)
            weights = F.softmax(scores, dim=0)
            base = cast(torch.Tensor, (weights.unsqueeze(-1) * H).sum(dim=0))
        if res_h:
            res_sum = torch.stack([t[..., :da] for t in res_h], dim=0).sum(dim=0)
            if dead_mask is not None:
                res_sum = res_sum * dead_mask
            res_proj = self.readout_res(res_sum, in_dim=da, out_dim=da)
            if bus_gate_vec is not None:
                res_proj = res_proj * bus_gate_vec
            base = base + res_proj
        return base if dead_mask is None else base * dead_mask

    def _window_seq_with_initial_pad(
        self,
        history: Sequence[torch.Tensor],
        u_history: Sequence[torch.Tensor] | None,
        *,
        d_a: int,
        eff_cap: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        dev, dt = self.device, self.lambdas.dtype
        seq_items = (
            [t[:d_a] for t in history[-eff_cap:]]
            if history
            else [torch.zeros(d_a, device=dev, dtype=dt)]
        )
        u_items = [t[:d_a] for t in u_history[-len(seq_items) :]] if u_history else []
        if len(u_items) < len(seq_items):
            u_items = [
                torch.zeros(d_a, device=dev, dtype=dt) for _ in range(len(seq_items) - len(u_items))
            ] + u_items
        return seq_items, u_items

    def _compute_wb_sliding_context_single(
        self,
        h_cur: torch.Tensor,
        history: Sequence[torch.Tensor],
        *,
        u_cur: torch.Tensor | None,
        u_history: Sequence[torch.Tensor] | None,
        d_a: int,
        energy_ratio: float,
        bus_gate_vec: torch.Tensor | None,
        dead_mask: torch.Tensor | None,
        emit_leaves: bool,
    ) -> torch.Tensor:
        dev, dt = h_cur.device, h_cur.dtype
        eff_cap = self._eff_wb_cap()
        nh_a = d_a // self.head_dim
        hd = self.head_dim

        seq_items, u_raw_items = self._window_seq_with_initial_pad(
            history, u_history, d_a=d_a, eff_cap=eff_cap
        )
        L = len(seq_items)

        k_raw = torch.stack(seq_items, dim=0)
        u_raw = torch.stack(u_raw_items, dim=0)
        q_raw = h_cur[:d_a]
        uq_raw = u_cur[:d_a] if u_cur is not None else torch.zeros(d_a, device=dev, dtype=dt)
        if dead_mask is not None:
            k_raw = k_raw * dead_mask
            u_raw = u_raw * dead_mask
            q_raw = q_raw * dead_mask
            uq_raw = uq_raw * dead_mask

        k_seq = scale_floor_norm_v7(k_raw, d_ref=self.d_ref, energy_ratio=energy_ratio).unsqueeze(0)
        u_seq = scale_floor_norm_v7(u_raw, d_ref=self.d_ref, energy_ratio=energy_ratio).unsqueeze(0)
        q_item = (
            scale_floor_norm_v7(q_raw, d_ref=self.d_ref, energy_ratio=energy_ratio)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        u_item = (
            scale_floor_norm_v7(uq_raw, d_ref=self.d_ref, energy_ratio=energy_ratio)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        q_wb = (
            (
                self.wb_q(q_item, in_dim=d_a, out_dim=d_a)
                + self.wb_u_q(u_item, in_dim=d_a, out_dim=d_a)
            )
            .reshape(1, 1, nh_a, hd)
            .transpose(1, 2)
        )
        k_wb = (
            (
                self.wb_k(k_seq, in_dim=d_a, out_dim=d_a)
                + self.wb_u_k(u_seq, in_dim=d_a, out_dim=d_a)
            )
            .reshape(1, L, nh_a, hd)
            .transpose(1, 2)
        )
        v_wb = (
            (
                self.wb_v(k_seq, in_dim=d_a, out_dim=d_a)
                + self.wb_u_v(u_seq, in_dim=d_a, out_dim=d_a)
            )
            .reshape(1, L, nh_a, hd)
            .transpose(1, 2)
        )
        if bus_gate_vec is not None:
            hg = bus_gate_vec.reshape(1, nh_a, 1, hd)
            q_wb = q_wb * hg
            k_wb = k_wb * hg
            v_wb = v_wb * hg
        wb_bias = self._effective_rel_bias(
            self.wb_rel_bias, eff_cap, q_wb.dtype, emit_leaves=emit_leaves
        )
        rel_idx = torch.arange(L - 1, -1, -1, device=dev, dtype=torch.long)
        rel_b = wb_bias[:nh_a, rel_idx].unsqueeze(0).unsqueeze(2)
        wb_ctx = (
            F.scaled_dot_product_attention(
                q_wb, k_wb, v_wb, attn_mask=rel_b, scale=1.0 / math.sqrt(float(hd))
            )
            .transpose(1, 2)
            .reshape(d_a)
        )
        out = cast(torch.Tensor, self.wb_out(wb_ctx, in_dim=d_a, out_dim=d_a))
        return out if bus_gate_vec is None else cast(torch.Tensor, out * bus_gate_vec)

    # =========================================================================
    # State Initialization & Five Operators
    # =========================================================================
    def init_state(self, subject_id: str = "taiji-v7-subject") -> V7SubjectState:
        dev, dt = self.device, self.lambdas.dtype
        c = self.cfg
        h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        z = [torch.zeros(u_g, device=dev, dtype=dt) for u_g in self.event_core.u_counts]
        a = [torch.zeros(u_g, device=dev, dtype=dt) for u_g in self.event_core.u_counts]
        mu_h = [torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(c.n_groups)]
        mu_z = [torch.zeros(u_g, device=dev, dtype=dt) for u_g in self.event_core.u_counts]
        gh, gz, ga = [], [], []
        for gi in range(c.n_groups):
            rh, rz, ra = self.event_core.rates_for_group(gi)
            gh.append(rh.detach().clone())
            gz.append(rz.detach().clone())
            ga.append(ra.detach().clone())
        n_ev = len(self.cognitive.K_heads)
        d_cog = self.cognitive.d_cog
        A = [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(n_ev)]
        B = [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(n_ev)]
        w_work = [torch.zeros(d_cog, device=dev, dtype=dt) for _ in range(c.n_groups)]
        res_h = [
            torch.zeros(c.d_model, device=dev, dtype=dt) for _ in range(len(self.residual_groups))
        ]
        expr = V7ExpressionState(
            dec_h=self.expr_plane.init_single_state(device=dev, dtype=dt),
            conv_buf=torch.zeros(max(0, c.expr_conv_kernel - 1), c.d_model, device=dev, dtype=dt),
            layer_states=self.expr_plane.init_layer_states(device=dev, dtype=dt),
        )
        return V7SubjectState(
            subject_id=subject_id,
            h=h,
            z=z,
            a=a,
            mu_h=mu_h,
            mu_z=mu_z,
            gamma_h=gh,
            gamma_z=gz,
            gamma_a=ga,
            A=A,
            B=B,
            w_work=w_work,
            expr_state=expr,
            res_h=res_h,
            obj_slots=self.cognitive.obj_slot_init.detach().clone(),
            event_h_history=[torch.zeros(c.d_model, device=dev, dtype=dt)],
            event_u_history=[torch.zeros(c.d_model, device=dev, dtype=dt)],
            A_by_scope={
                "public": [torch.zeros(c.mem_k, c.mem_k, device=dev, dtype=dt) for _ in range(n_ev)]
            },
            B_by_scope={
                "public": [torch.zeros(c.mem_k, c.mem_v, device=dev, dtype=dt) for _ in range(n_ev)]
            },
            ridge_scales=[1.0 for _ in range(n_ev)],
        )

    def op_flow(self, state: V7SubjectState, dt: float) -> V7SubjectState:
        if dt < 0.0:
            raise ValueError(f"Negative external time step dt={dt} is forbidden.")
        nxt = state.clone_detached()
        if dt == 0.0:
            return nxt
        for g in range(self.event_core.n_groups):
            nxt.h[g] = nxt.mu_h[g] + torch.exp(-nxt.gamma_h[g] * dt) * (nxt.h[g] - nxt.mu_h[g])
            nxt.z[g] = nxt.mu_z[g] + torch.exp(-nxt.gamma_z[g] * dt) * (nxt.z[g] - nxt.mu_z[g])
            nxt.a[g] = torch.exp(-nxt.gamma_a[g] * dt) * nxt.a[g]
        for r_idx, rg_mod in enumerate(self.residual_groups):
            if r_idx < len(nxt.res_h):
                rg = cast(V7AdditiveResidualGroup, rg_mod)
                nxt.res_h[r_idx] = nxt.res_h[r_idx] * torch.exp(-F.softplus(rg.decay_rate) * dt)
        for j in range(min(len(nxt.A), len(self.cognitive.K_heads))):
            decay = math.exp(-self.cognitive.deltas[j] * dt)
            nxt.A[j] = nxt.A[j] * decay
            nxt.B[j] = nxt.B[j] * decay
            for sc in nxt.A_by_scope:
                if j < len(nxt.A_by_scope[sc]):
                    nxt.A_by_scope[sc][j] = nxt.A_by_scope[sc][j] * decay
                    nxt.B_by_scope[sc][j] = nxt.B_by_scope[sc][j] * decay
        nxt.t_env += float(dt)
        return nxt

    def encode_record(
        self, raw_vec: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        d_a = self._eff_d_model()
        vec_in = raw_vec[..., :d_a]
        return self.cognitive.encode_record(vec_in)

    def solve_F(
        self, A_j: torch.Tensor, B_j: torch.Tensor, head_idx: int, *, scale: float = 1.0
    ) -> torch.Tensor:
        return self.cognitive.solve_F(A_j, B_j, head_idx, scale=scale)

    def migrate_enc_rev_(
        self, state: V7SubjectState, *, bump_if_changed: bool = True
    ) -> tuple[V7SubjectState, dict[str, Any]]:
        nxt = state.clone_detached()
        bumped = self.check_and_bump_enc_rev_(nxt) if bump_if_changed else False
        eff_ev = self._eff_evidence_scalars()
        dev, dt = self.device, self.lambdas.dtype
        # Refresh raw_vec/value_vec from verbatim bytes before waking dormant heads or re-encoding
        for c in nxt.contributions:
            if not c.active or c.enc_rev == nxt.enc_rev:
                continue
            if c.raw_bytes is not None and len(c.raw_bytes) > 0:
                b_t = torch.tensor(list(c.raw_bytes), device=dev, dtype=torch.long)
                with torch.no_grad():
                    c.raw_vec = self.text_organ.encode_bytes(b_t).detach()
            if c.value_bytes is not None and len(c.value_bytes) > 0:
                vb_t = torch.tensor(list(c.value_bytes), device=dev, dtype=torch.long)
                with torch.no_grad():
                    c.value_vec = self.text_organ.encode_bytes(vb_t).detach()
        woken_dormant = self.cognitive.wake_dormant_contributions_(nxt, eff_ev)
        reencoded = 0
        dropped_no_raw = 0
        for c in nxt.contributions:
            if not c.active or c.enc_rev == nxt.enc_rev:
                continue
            if c.raw_vec is None:
                c.active = False
                dropped_no_raw += 1
                continue
            is_act = c.head_id < len(eff_ev) and eff_ev[c.head_id] > 0.0
            if not is_act:
                c.head_dormant = True
                c.enc_rev = nxt.enc_rev
                continue
            val_in = None if c.value_vec is None else c.value_vec.to(device=dev, dtype=dt)
            ks, vs, _ = self.cognitive.encode_record(
                c.raw_vec.to(device=dev, dtype=dt), value_vec=val_in
            )
            if c.head_id < len(ks):
                c.k = ks[c.head_id].detach()
                c.v = vs[c.head_id].detach()
                c.enc_rev = nxt.enc_rev
                c.head_dormant = False
                reencoded += 1
        self.cognitive.rebuild_evidence_stats_(nxt)
        return nxt, {
            "bumped": bumped,
            "enc_rev": nxt.enc_rev,
            "reencoded": reencoded,
            "woken_dormant": woken_dormant,
            "dropped_no_raw": dropped_no_raw,
        }

    def op_evidence_edit(
        self,
        state: V7SubjectState,
        *,
        action: Literal["add", "fact_update", "supersede", "revoke", "delete", "reweight"],
        record_id: str = "",
        revision: int = 1,
        source_kind: str | None = None,
        raw_vec: torch.Tensor | None = None,
        raw_bytes: bytes | None = None,
        value_vec: torch.Tensor | None = None,
        value_bytes: bytes | None = None,
        confidence: float = 1.0,
        dependencies: Sequence[str] = (),
        new_weight_scale: float = 1.0,
        new_weight: float | None = None,
        access_scope: str | None = None,
        origin_source_id: str = "",
        supersedes_record_id: str | None = None,
    ) -> tuple[V7SubjectState, dict[str, Any]]:
        return self.cognitive.op_evidence_edit(
            state,
            action=action,
            record_id=record_id,
            revision=revision,
            source_kind=source_kind,
            raw_vec=raw_vec,
            raw_bytes=raw_bytes,
            value_vec=value_vec,
            value_bytes=value_bytes,
            confidence=confidence,
            dependencies=dependencies,
            new_weight_scale=new_weight_scale,
            new_weight=new_weight,
            access_scope=access_scope,
            origin_source_id=origin_source_id,
            supersedes_record_id=supersedes_record_id,
            eff_ev_gates=self._eff_evidence_scalars(),
        )

    def _ev_gate_arg(self, *, emit_leaves: bool) -> list[float | torch.Tensor]:
        sc = self._eff_evidence_scalars()
        if not emit_leaves or not torch.is_grad_enabled():
            return list(sc)
        dev, dt = self.device, self.lambdas.dtype
        return [
            self.gates.leaf_scalar("evidence_head", idx, v, device=dev, dtype=dt)
            for idx, v in enumerate(sc)
        ]

    def read_evidence(
        self, state: V7SubjectState, query: torch.Tensor, *, allowed_scopes: set[str] | None = None
    ) -> torch.Tensor:
        d_a = self._eff_d_model()
        q_in = query[..., :d_a] if query.shape[-1] >= d_a else query
        return self.cognitive.read_evidence(
            state,
            q_in,
            allowed_scopes=allowed_scopes,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=torch.is_grad_enabled()),
        )

    def differentiable_evidence_read(
        self,
        raw_vecs: Sequence[torch.Tensor],
        query: torch.Tensor,
        *,
        value_vecs: Sequence[torch.Tensor | None] | None = None,
        confidences: Sequence[float] | None = None,
        raw_is_cog: bool = False,
        query_is_cog: bool = False,
    ) -> torch.Tensor:
        d_a = self._eff_d_model()
        r_in = [rv if raw_is_cog or rv.shape[-1] < d_a else rv[..., :d_a] for rv in raw_vecs]
        v_in: list[torch.Tensor | None] | None = None
        if value_vecs is not None:
            v_in = [
                (
                    None
                    if vv is None
                    else (vv if raw_is_cog or vv.shape[-1] < d_a else vv[..., :d_a])
                )
                for vv in value_vecs
            ]
        q_in = query if query_is_cog or query.shape[-1] < d_a else query[..., :d_a]
        return self.cognitive.differentiable_evidence_read(
            r_in,
            q_in,
            value_vecs=v_in,
            confidences=confidences,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=torch.is_grad_enabled()),
            raw_is_cog=raw_is_cog,
            query_is_cog=query_is_cog,
        )

    def read_evidence_support_sets(
        self,
        state: V7SubjectState,
        query: torch.Tensor,
        support_sets: list[set[str]],
        *,
        allowed_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        d_a = self._eff_d_model()
        q_in = query[..., :d_a] if query.shape[-1] >= d_a else query
        return self.cognitive.read_evidence_support_sets(
            state,
            q_in,
            support_sets,
            allowed_scopes=allowed_scopes,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=False),
        )

    def bind_objects(
        self, slots: torch.Tensor | None, entity_obs: torch.Tensor, *, n_iters: int = 2
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        d_a = self._eff_d_model()
        obs_in = entity_obs[..., :d_a] if entity_obs.shape[-1] >= d_a else entity_obs
        return self.cognitive.bind_objects(slots, obs_in, n_iters=n_iters)

    def read_object_relations(self, slots: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        d_a = self._eff_d_model()
        q_in = query[..., :d_a] if query.shape[-1] >= d_a else query
        return self.cognitive.read_object_relations(slots, q_in)

    def op_event_jump(
        self,
        state: V7SubjectState,
        *,
        u_n: torch.Tensor,
        goal_n: torch.Tensor,
        action_n: torch.Tensor,
        time_emb: torch.Tensor,
        source_emb: torch.Tensor,
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
        entity_obs: torch.Tensor | None = None,
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        d_a = self._eff_d_model()
        er = self._eff_energy_ratio(d_a)
        eff_cap = self._eff_wb_cap()
        eff_units = self._eff_group_units()
        emit_l = torch.is_grad_enabled()
        bus_gate_vec, dead_mask = self._eff_bus_masks(dev, dt, d_a=d_a, emit_leaves=emit_l)

        u_in = self._fit_bus_vec(u_n, d_a)
        goal_in = self._fit_bus_vec(goal_n, d_a)
        act_in = self._fit_bus_vec(action_n, d_a)
        time_in = self._fit_bus_vec(time_emb, d_a)
        src_in = self._fit_bus_vec(source_emb, d_a)
        if bus_gate_vec is not None:
            u_in = u_in * bus_gate_vec
            goal_in = goal_in * bus_gate_vec
            act_in = act_in * bus_gate_vec
            time_in = time_in * bus_gate_vec
            src_in = src_in * bus_gate_vec

        r_e_cog = self.cognitive.read_evidence(
            nxt,
            goal_in,
            allowed_scopes=allowed_scopes,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=emit_l),
        )
        if entity_obs is not None:
            new_slots, bind_info = self.cognitive.bind_objects(nxt.obj_slots, entity_obs[..., :d_a])
            nxt.obj_slots = new_slots
            nxt.last_identity_entropy_norm = float(bind_info["identity_entropy_norm"])
            nxt.last_identity_uncertain = bool(bind_info["identity_uncertain"])

        res_delta = (
            torch.zeros(d_a, device=dev, dtype=dt) if len(self.residual_groups) > 0 else None
        )
        for r_idx, rg_mod in enumerate(self.residual_groups):
            rg = cast(V7AdditiveResidualGroup, rg_mod)
            prev_r = (
                nxt.res_h[r_idx][:d_a]
                if r_idx < len(nxt.res_h)
                else torch.zeros(d_a, device=dev, dtype=dt)
            )
            if dead_mask is not None:
                prev_r = prev_r * dead_mask
            nxt_rh, d_rh = rg.step(
                prev_r,
                u_in,
                dt=0.0,
                d_active=d_a,
                d_ref=self.d_ref,
                energy_ratio=er,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
            )
            full_rh = (
                F.pad(nxt_rh, (0, self.cfg.d_model - d_a)) if d_a < self.cfg.d_model else nxt_rh
            )
            if r_idx < len(nxt.res_h):
                nxt.res_h[r_idx] = full_rh
            else:
                nxt.res_h.append(full_rh)
            assert res_delta is not None
            res_delta = res_delta + d_rh

        new_h, new_z, new_a, new_mu_h, new_mu_z = self.event_core.step_single_event(
            h_list=nxt.h,
            z_list=nxt.z,
            a_list=nxt.a,
            u_in=u_in,
            goal_in=goal_in,
            action_in=act_in,
            time_in=time_in,
            source_in=src_in,
            drives=drives,
            r_e_cog=r_e_cog,
            res_delta=res_delta,
            u_cog_fn=self.cognitive.bus_to_cog,
            d_active=d_a,
            d_ref=self.d_ref,
            energy_ratio=er,
            active_units=eff_units,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )
        nxt.h, nxt.z, nxt.a, nxt.mu_h, nxt.mu_z = new_h, new_z, new_a, new_mu_h, new_mu_z
        nxt.event_seq += 1

        eff_st: list[float | torch.Tensor] = [
            self.gates.leaf_scalar("serial_stage", idx, v, device=dev, dtype=dt) if emit_l else v
            for idx, v in enumerate(self._eff_serial_scalars())
        ]
        h_agg_a = self._apply_serial_stages(
            self.common_group_readout(
                new_h,
                goal_in,
                nxt.res_h,
                d_a=d_a,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
                goal_pre_gated=True,
            ),
            d_a=d_a,
            eff_gates=eff_st,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            energy_ratio=er,
        )
        h_agg_full = (
            F.pad(h_agg_a, (0, self.cfg.d_model - d_a)) if d_a < self.cfg.d_model else h_agg_a
        )
        u_hist_full = F.pad(u_in, (0, self.cfg.d_model - d_a)) if d_a < self.cfg.d_model else u_in
        nxt.event_h_history.append(h_agg_full)
        nxt.event_u_history.append(u_hist_full)
        if len(nxt.event_h_history) > eff_cap:
            nxt.event_h_history = nxt.event_h_history[-eff_cap:]
            nxt.event_u_history = nxt.event_u_history[-eff_cap:]
        return nxt

    def op_work_step(
        self,
        state: V7SubjectState,
        *,
        goal: torch.Tensor,
        source_mode: torch.Tensor,
        n_microsteps: int = 2,
        dep_sources: tuple[str, ...] = (),
        dep_scopes: tuple[str, ...] = (),
        allowed_scopes: set[str] | None = None,
        differentiable: bool = False,
        reset_work: bool = False,
    ) -> V7SubjectState:
        nxt = state if differentiable else state.clone_detached()
        d_a = self._eff_d_model()
        eff_cap = self._eff_wb_cap()
        g_cog = self.cognitive.bus_to_cog(goal[..., :d_a])
        s_cog = self.cognitive.bus_to_cog(source_mode[..., :d_a])
        r_e_cog = self.cognitive.read_evidence(
            nxt,
            g_cog,
            allowed_scopes=allowed_scopes,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=False),
            query_is_cog=True,
        )
        h_slices = [t[..., :d_a] for t in nxt.h]
        nxt.w_work = self.cognitive.step_work(
            h_slices,
            nxt.w_work,
            goal_cog=g_cog,
            source_cog=s_cog,
            r_e_cog=r_e_cog,
            n_microsteps=n_microsteps,
            reset_work=reset_work,
        )
        nxt.compute_step += max(1, int(n_microsteps))
        w_summary = self.cognitive.work_readout(nxt.w_work, g_cog)
        src_tuple = tuple(str(x) for x in dep_sources)
        sc_tuple = tuple(str(x) for x in dep_scopes)
        if differentiable:
            nxt.work_buffer = [*nxt.work_buffer, w_summary][-eff_cap:]
            nxt.work_buffer_sources = [*nxt.work_buffer_sources, src_tuple][-eff_cap:]
            nxt.work_buffer_scopes = [*nxt.work_buffer_scopes, sc_tuple][-eff_cap:]
        else:
            nxt.work_buffer.append(w_summary.detach())
            nxt.work_buffer_sources.append(src_tuple)
            nxt.work_buffer_scopes.append(sc_tuple)
            if len(nxt.work_buffer) > eff_cap:
                nxt.work_buffer = nxt.work_buffer[-eff_cap:]
                nxt.work_buffer_sources = nxt.work_buffer_sources[-eff_cap:]
                nxt.work_buffer_scopes = nxt.work_buffer_scopes[-eff_cap:]
        return nxt

    @staticmethod
    def _fit_bus_vec(vec: torch.Tensor, d_a: int) -> torch.Tensor:
        cur = int(vec.shape[-1])
        if cur == d_a:
            return vec
        if cur > d_a:
            return vec[..., :d_a]
        return F.pad(vec, (0, d_a - cur))

    def _compute_h_agg_single(
        self, state: V7SubjectState, goal: torch.Tensor | None, *, d_a: int, emit_leaves: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        dev, dt = self.device, self.lambdas.dtype
        er = self._eff_energy_ratio(d_a)
        bus_gate_vec, dead_mask = self._eff_bus_masks(dev, dt, d_a=d_a, emit_leaves=emit_leaves)
        goal_in = (
            self._fit_bus_vec(goal, d_a)
            if goal is not None
            else torch.zeros(d_a, device=dev, dtype=dt)
        )
        if bus_gate_vec is not None:
            goal_in = goal_in * bus_gate_vec
        eff_st: list[float | torch.Tensor] = [
            (
                self.gates.leaf_scalar("serial_stage", idx, v, device=dev, dtype=dt)
                if emit_leaves
                else v
            )
            for idx, v in enumerate(self._eff_serial_scalars())
        ]
        base_h = self._apply_serial_stages(
            self.common_group_readout(
                state.h,
                goal_in,
                state.res_h,
                d_a=d_a,
                bus_gate_vec=bus_gate_vec,
                dead_mask=dead_mask,
                goal_pre_gated=True,
            ),
            d_a=d_a,
            eff_gates=eff_st,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            energy_ratio=er,
        )
        u_cur = state.event_u_history[-1] if state.event_u_history else None
        h_agg = base_h + self._compute_wb_sliding_context_single(
            base_h,
            state.event_h_history,
            u_cur=u_cur,
            u_history=state.event_u_history,
            d_a=d_a,
            energy_ratio=er,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            emit_leaves=emit_leaves,
        )
        return h_agg, bus_gate_vec, dead_mask

    def op_option_step(
        self,
        state: V7SubjectState,
        *,
        drives: torch.Tensor,
        legal_mask: torch.Tensor,
        costs: torch.Tensor,
        deadlines: torch.Tensor,
        time_remaining: float = 1.0,
        uncertainty: float = 0.0,
        memory_pressure: float = 0.0,
        active_compute_ratio: float | None = None,
        goal: torch.Tensor | None = None,
        allowed_scopes: set[str] | None = None,
        sample_action: bool = False,
        forced_option_idx: int | None = None,
        forced_arg_discrete_idx: int | None = None,
        forced_arg_cont_sample: torch.Tensor | float | None = None,
        fallback_mode: Literal["wait", "verify", "refuse"] = "wait",
    ) -> dict[str, torch.Tensor]:
        d_a = self._eff_d_model()
        h_agg, _, _ = self._compute_h_agg_single(
            state, goal, d_a=d_a, emit_leaves=torch.is_grad_enabled()
        )
        g_in = self._fit_bus_vec(goal, d_a) if goal is not None else None
        comp_ratio = (
            self.active_compute_ratio()
            if active_compute_ratio is None
            else float(active_compute_ratio)
        )
        return self.cognitive.op_option_step(
            state,
            h_agg,
            drives=drives,
            legal_mask=legal_mask,
            costs=costs,
            deadlines=deadlines,
            time_remaining=time_remaining,
            uncertainty=uncertainty,
            memory_pressure=memory_pressure,
            active_compute_ratio=comp_ratio,
            goal=g_in,
            allowed_scopes=allowed_scopes,
            sample_action=sample_action,
            forced_option_idx=forced_option_idx,
            forced_arg_discrete_idx=forced_arg_discrete_idx,
            forced_arg_cont_sample=forced_arg_cont_sample,
            fallback_mode=fallback_mode,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=False),
        )

    def predict_world(
        self,
        state: V7SubjectState,
        goal: torch.Tensor,
        action: torch.Tensor,
        dt: float,
        *,
        horizon_dt: float | None = None,
        time_unit_s: float | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        d_a = self._eff_d_model()
        h_agg, _, _ = self._compute_h_agg_single(state, goal, d_a=d_a, emit_leaves=False)
        return self.cognitive.predict_world(
            state,
            h_agg,
            goal[..., :d_a],
            action[..., :d_a],
            dt,
            d_active=d_a,
            horizon_dt=horizon_dt,
            time_unit_s=time_unit_s,
            allowed_scopes=allowed_scopes,
            eff_ev_gates=self._ev_gate_arg(emit_leaves=False),
        )

    @torch.no_grad()
    def imagine_rollout(
        self,
        state: V7SubjectState,
        *,
        goal: torch.Tensor,
        actions: list[torch.Tensor],
        dts: list[float],
        drives: torch.Tensor,
        allowed_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        sim = state.clone_detached()
        trace: list[dict[str, Any]] = []
        zero_emb = torch.zeros(self.cfg.d_model, device=self.device, dtype=self.lambdas.dtype)
        for step_idx, (act, dt) in enumerate(
            zip(
                actions[: self.cfg.max_imagine_steps],
                dts[: self.cfg.max_imagine_steps],
                strict=True,
            )
        ):
            dt_pos = max(0.0, float(dt))
            pred = self.predict_world(sim, goal, act, dt_pos, allowed_scopes=allowed_scopes)
            sim = self.op_flow(sim, dt_pos)
            sim = self.op_event_jump(
                sim,
                u_n=pred["u_next_mean"].detach(),
                goal_n=goal,
                action_n=act,
                time_emb=zero_emb,
                source_emb=zero_emb,
                drives=drives,
                allowed_scopes=allowed_scopes,
            )
            trace.append(
                {
                    "step": step_idx,
                    "t_env_sim": sim.t_env,
                    "epistemic_uncertainty": float(pred["epistemic_uncertainty"].item()),
                    "u_next_mean": pred["u_next_mean"].detach().clone(),
                }
            )
        return trace

    def decode_next_byte_logits(
        self,
        state: V7SubjectState,
        prev_byte_id: int,
        goal: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
        override_mem_cog: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, V7ExpressionState]:
        dev, dt = self.device, self.lambdas.dtype
        d_a = self._eff_d_model()
        er = self._eff_energy_ratio(d_a)
        eff_cap = self._eff_wb_cap()
        emit_l = torch.is_grad_enabled()
        h_agg, bus_gate_vec, dead_mask = self._compute_h_agg_single(
            state, goal, d_a=d_a, emit_leaves=emit_l
        )
        goal_in = goal[..., :d_a] if bus_gate_vec is None else goal[..., :d_a] * bus_gate_vec

        # Lightweight cognitive residual injections onto bus (zero-initialized bridges preserve Stage-1 identity)
        g_cog = self.cognitive.bus_to_cog(goal_in)
        if state.obj_slots is not None:
            obj_r = self.cognitive.read_object_relations(state.obj_slots, g_cog, query_is_cog=True)
            obj_p = self.cognitive.obj_up(obj_r, out_dim=d_a)
            if bus_gate_vec is not None:
                obj_p = obj_p * bus_gate_vec
            h_agg = h_agg + obj_p

        mem_r = (
            override_mem_cog
            if override_mem_cog is not None
            else self.cognitive.read_evidence(
                state,
                g_cog,
                allowed_scopes=allowed_scopes,
                eff_ev_gates=self._ev_gate_arg(emit_leaves=emit_l),
                query_is_cog=True,
            )
        )
        mem_p = self.cognitive.mem_up(mem_r, out_dim=d_a)
        if bus_gate_vec is not None:
            mem_p = mem_p * bus_gate_vec
        h_agg = h_agg + mem_p

        w_r = self.cognitive.work_readout(state.w_work, g_cog)
        w_p = self.cognitive.work_up(w_r, out_dim=d_a)
        if bus_gate_vec is not None:
            w_p = w_p * bus_gate_vec
        h_agg = h_agg + w_p

        h_items, u_items = self._window_seq_with_initial_pad(
            state.event_h_history, state.event_u_history, d_a=d_a, eff_cap=eff_cap
        )
        h_raw = torch.stack(h_items, dim=0)
        u_raw = torch.stack(u_items, dim=0)
        if dead_mask is not None:
            h_raw = h_raw * dead_mask
            u_raw = u_raw * dead_mask
        h_seq_wb = scale_floor_norm_v7(h_raw, d_ref=self.d_ref, energy_ratio=er).unsqueeze(0)
        u_seq_wb = scale_floor_norm_v7(u_raw, d_ref=self.d_ref, energy_ratio=er).unsqueeze(0)

        ec_bias = self._effective_rel_bias(
            self.expr_plane.ctx_rel_bias, eff_cap, dt, emit_leaves=emit_l
        )
        eff_ex: list[float | torch.Tensor] = [
            self.gates.leaf_scalar("expr_layer", idx, v, device=dev, dtype=dt) if emit_l else v
            for idx, v in enumerate(self._eff_expr_scalars())
        ]
        logits, nxt_dec_full, nxt_conv_buf, nxt_layer_states = self.expr_plane.step_single(
            prev_byte_id,
            h_agg,
            goal_in,
            state.expr_state.dec_h,
            state.expr_state.conv_buf,
            h_seq_wb,
            u_seq_wb,
            prev_layer_states=state.expr_state.layer_states,
            ec_rel_bias=ec_bias,
            d_active=d_a,
            d_ref=self.d_ref,
            energy_ratio=er,
            eff_expr_gates=eff_ex,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )
        nxt_expr = V7ExpressionState(
            dec_h=nxt_dec_full,
            conv_buf=nxt_conv_buf,
            layer_states=nxt_layer_states,
            emitted_bytes=[*state.expr_state.emitted_bytes, int(prev_byte_id)],
            active=True,
        )
        return logits, nxt_expr

    # =========================================================================
    # Vectorized Stage-1 Forward (Single Core Parity + Matryoshka Width)
    # =========================================================================
    def _forward_stage1_impl(
        self,
        byte_ids: torch.Tensor,
        *,
        d_active: int | None = None,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
        observe_energies: bool = False,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        if byte_ids.ndim != 2:
            raise ValueError(f"Expected 2D byte_ids (B, T), got {tuple(byte_ids.shape)}")
        bsz, seq_len = byte_ids.shape
        dev, dt = byte_ids.device, self.lambdas.dtype
        d_a = (
            self._eff_d_model()
            if d_active is None
            else max(self.head_dim, min(self.cfg.d_model, int(d_active)))
        )
        d_a = (d_a // self.head_dim) * self.head_dim
        er = self._eff_energy_ratio(d_a)
        eff_cap = self._eff_wb_cap()
        eff_units = self._eff_group_units()
        emit_l = torch.is_grad_enabled() and d_a >= self.cfg.d_model

        bus_gate_vec, dead_mask = self._eff_bus_masks(dev, dt, d_a=d_a, emit_leaves=emit_l)

        u_patches = self.text_organ.encode_patches(
            byte_ids, patch_size=self.cfg.patch_size, d_active=d_a
        )
        if bus_gate_vec is not None:
            u_patches = u_patches * bus_gate_vec
        n_patches = int(u_patches.shape[1])

        goal_seq: torch.Tensor | None = None
        if goal_vec is not None:
            gv = goal_vec[..., :d_a].to(device=dev, dtype=dt)
            goal_seq = gv.unsqueeze(1).expand(bsz, n_patches, d_a) if gv.ndim == 2 else gv
            if bus_gate_vec is not None:
                goal_seq = goal_seq * bus_gate_vec

        H_all, res_seq_steps, (final_h, final_z, final_a) = self.event_core.forward_sequence(
            u_patches,
            d_active=d_a,
            d_ref=self.d_ref,
            energy_ratio=er,
            active_units=eff_units,
            init_h=init_h,
            init_z=init_z,
            init_a=init_a,
            goal_seq=goal_seq,
            aux_inputs=aux_inputs,
            residual_groups=self.residual_groups,
            u_cog_fn=self.cognitive.bus_to_cog,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )

        # Common group readout across (B, N_p, G, d_a)
        r_q = self.readout_q_h(H_all, in_dim=d_a, out_dim=d_a)
        if goal_seq is not None:
            r_q = r_q + self.readout_q_g(goal_seq, in_dim=d_a, out_dim=d_a).unsqueeze(2)
        if bus_gate_vec is not None:
            r_q = r_q * bus_gate_vec
        r_w = F.softmax(
            self.readout_v(torch.tanh(r_q), in_dim=d_a, out_dim=1).squeeze(-1), dim=2
        ).unsqueeze(-1)
        h_seq = (r_w * H_all).sum(dim=2)
        if res_seq_steps:
            res_seq = torch.stack(res_seq_steps, dim=1)
            if dead_mask is not None:
                res_seq = res_seq * dead_mask
            res_proj = self.readout_res(res_seq, in_dim=d_a, out_dim=d_a)
            if bus_gate_vec is not None:
                res_proj = res_proj * bus_gate_vec
            h_seq = h_seq + res_proj

        emit_st = emit_l and self.gates.tracks_axis("serial_stage")
        eff_st: list[float | torch.Tensor] = (
            [
                self.gates.leaf_scalar("serial_stage", idx, v, device=dev, dtype=dt)
                for idx, v in enumerate(self._eff_serial_scalars())
            ]
            if emit_st
            else list(self._eff_serial_scalars())
        )
        h_seq = self._apply_serial_stages(
            h_seq,
            d_a=d_a,
            eff_gates=eff_st,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
            energy_ratio=er,
        )
        if observe_energies and d_a >= self.cfg.d_model:
            self.observe_prefix_energies_(h_seq)

        # Causal shifted working-buffer attention
        z_pad = torch.zeros(bsz, 1, d_a, device=dev, dtype=dt)
        h_shifted = torch.cat([z_pad, h_seq[:, :-1, :]], dim=1)
        u_shifted = torch.cat([z_pad, u_patches[:, :-1, :]], dim=1)
        if dead_mask is not None:
            h_shifted = h_shifted * dead_mask
            u_shifted = u_shifted * dead_mask

        nh_a = d_a // self.head_dim
        hd = self.head_dim
        h_wb_in = scale_floor_norm_v7(h_shifted, d_ref=self.d_ref, energy_ratio=er)
        u_wb_in = scale_floor_norm_v7(u_shifted, d_ref=self.d_ref, energy_ratio=er)
        w_wb_h = torch.cat(
            [
                self.wb_q.weight[:d_a, :d_a],
                self.wb_k.weight[:d_a, :d_a],
                self.wb_v.weight[:d_a, :d_a],
            ],
            dim=0,
        )
        w_wb_u = torch.cat(
            [
                self.wb_u_q.weight[:d_a, :d_a],
                self.wb_u_k.weight[:d_a, :d_a],
                self.wb_u_v.weight[:d_a, :d_a],
            ],
            dim=0,
        )
        qkv_wb = F.linear(h_wb_in, w_wb_h) + F.linear(u_wb_in, w_wb_u)
        q_wb, k_wb, v_wb = (
            qkv_wb.reshape(bsz, n_patches, 3, nh_a, hd).permute(2, 0, 3, 1, 4).unbind(0)
        )
        if bus_gate_vec is not None:
            hg = bus_gate_vec.reshape(1, nh_a, 1, hd)
            q_wb = q_wb * hg
            k_wb = k_wb * hg
            v_wb = v_wb * hg
        wb_mask, diff_c = _get_wb_masks(n_patches, eff_cap, dev)
        wb_neg = torch.finfo(q_wb.dtype).min
        wb_bias = self._effective_rel_bias(
            self.wb_rel_bias, eff_cap, q_wb.dtype, emit_leaves=emit_l
        )
        wb_attn_bias = torch.where(
            wb_mask.unsqueeze(0),
            wb_bias[:nh_a, diff_c],
            torch.full((), wb_neg, device=dev, dtype=q_wb.dtype),
        ).unsqueeze(0)
        wb_ctx = (
            F.scaled_dot_product_attention(
                q_wb, k_wb, v_wb, attn_mask=wb_attn_bias, scale=1.0 / math.sqrt(float(hd))
            )
            .transpose(1, 2)
            .reshape(bsz, n_patches, d_a)
        )
        wb_proj = self.wb_out(wb_ctx, in_dim=d_a, out_dim=d_a)
        if bus_gate_vec is not None:
            wb_proj = wb_proj * bus_gate_vec
        h_enriched = h_shifted + wb_proj
        if dead_mask is not None:
            h_enriched = h_enriched * dead_mask
        h_per_byte = h_enriched.repeat_interleave(self.cfg.patch_size, dim=1)[:, :seq_len, :]
        goal_per_byte = (
            goal_seq.repeat_interleave(self.cfg.patch_size, dim=1)[:, :seq_len, :]
            if goal_seq is not None
            else None
        )

        ec_bias = self._effective_rel_bias(
            self.expr_plane.ctx_rel_bias, eff_cap, q_wb.dtype, emit_leaves=emit_l
        )
        emit_ex = emit_l and self.gates.tracks_axis("expr_layer")
        eff_ex: list[float | torch.Tensor] = (
            [
                self.gates.leaf_scalar("expr_layer", idx, v, device=dev, dtype=dt)
                for idx, v in enumerate(self._eff_expr_scalars())
            ]
            if emit_ex
            else list(self._eff_expr_scalars())
        )
        logits = self.expr_plane.forward_seq(
            byte_ids,
            h_per_byte,
            h_wb_in,
            u_wb_in,
            goal_per_byte=goal_per_byte,
            eff_cap=eff_cap,
            ec_rel_bias=ec_bias,
            d_active=d_a,
            d_ref=self.d_ref,
            energy_ratio=er,
            patch_size=self.cfg.patch_size,
            eff_expr_gates=eff_ex,
            bus_gate_vec=bus_gate_vec,
            dead_mask=dead_mask,
        )
        return logits, (final_h, final_z, final_a)

    def forward_stage1_byte_lm(
        self,
        byte_ids: torch.Tensor,
        *,
        d_active: int | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
        observe_energies: bool = False,
    ) -> torch.Tensor:
        logits, _ = self._forward_stage1_impl(
            byte_ids,
            d_active=d_active,
            aux_inputs=aux_inputs,
            goal_vec=goal_vec,
            observe_energies=observe_energies,
        )
        return logits

    def forward_stage1_with_state(
        self,
        byte_ids: torch.Tensor,
        *,
        d_active: int | None = None,
        init_h: list[torch.Tensor] | None = None,
        init_z: list[torch.Tensor] | None = None,
        init_a: list[torch.Tensor] | None = None,
        aux_inputs: dict[str, torch.Tensor] | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
        return self._forward_stage1_impl(
            byte_ids,
            d_active=d_active,
            init_h=init_h,
            init_z=init_z,
            init_a=init_a,
            aux_inputs=aux_inputs,
            goal_vec=goal_vec,
        )

    def forward_cross_event_window(
        self,
        events: Sequence[dict[str, Any]],
        *,
        init_state: V7SubjectState | None = None,
        goal_vec: torch.Tensor | None = None,
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, Any]:
        dev, dt = self.device, self.lambdas.dtype
        cur = self.init_state() if init_state is None else init_state.clone_detached()
        zero_emb = torch.zeros(self.cfg.d_model, device=dev, dtype=dt)
        zero_drv = torch.zeros(self.cfg.p_drives, device=dev, dtype=dt)
        goal = zero_emb if goal_vec is None else goal_vec.to(device=dev, dtype=dt)

        world_losses: list[torch.Tensor] = []
        lang_losses: list[torch.Tensor] = []
        mem_losses: list[torch.Tensor] = []
        for idx, ev in enumerate(events):
            dt_ev = max(0.0, float(ev.get("dt", 0.0)))
            if dt_ev > 0.0:
                cur = self.op_flow(cur, dt_ev)
            ev_vec = ev.get("evidence_vec")
            if isinstance(ev_vec, torch.Tensor):
                cur, _ = self.op_evidence_edit(
                    cur,
                    action="add",
                    record_id=str(ev.get("record_id", f"cw_ev_{idx}")),
                    raw_vec=ev_vec.to(device=dev, dtype=dt),
                    access_scope=str(ev.get("access_scope", "public")),
                )
            u_n = cast(torch.Tensor, ev["u_n"]).to(device=dev, dtype=dt)
            act_n = cast(torch.Tensor, ev.get("action_n", zero_emb)).to(device=dev, dtype=dt)
            src_n = cast(torch.Tensor, ev.get("source_n", zero_emb)).to(device=dev, dtype=dt)
            time_n = cast(torch.Tensor, ev.get("time_n", zero_emb)).to(device=dev, dtype=dt)
            drv = cast(torch.Tensor, ev.get("drives", zero_drv)).to(device=dev, dtype=dt)
            ev_goal_raw = ev.get("goal")
            ev_goal = (
                ev_goal_raw.to(device=dev, dtype=dt)
                if isinstance(ev_goal_raw, torch.Tensor)
                else goal
            )
            cur = self.op_event_jump(
                cur,
                u_n=u_n,
                goal_n=ev_goal,
                action_n=act_n,
                time_emb=time_n,
                source_emb=src_n,
                drives=drv,
                allowed_scopes=allowed_scopes,
            )
            n_w = int(ev.get("work_microsteps", 0))
            if n_w > 0:
                cur = self.op_work_step(
                    cur,
                    goal=ev_goal,
                    source_mode=src_n,
                    n_microsteps=n_w,
                    allowed_scopes=allowed_scopes,
                    differentiable=True,
                )
            if "target_u_next" in ev:
                pred_dt = max(0.0, float(ev.get("pred_horizon_dt", dt_ev)))
                wp = self.predict_world(cur, ev_goal, act_n, pred_dt, allowed_scopes=allowed_scopes)
                u_tgt = cast(torch.Tensor, ev["target_u_next"]).to(device=dev, dtype=dt)
                z_tgt = (
                    u_tgt
                    if u_tgt.shape[-1] == self.cognitive.d_cog
                    else self.cognitive.bus_to_cog(u_tgt[..., : self._eff_d_model()])
                )
                sq_err = (wp["head_z_next_means"] - z_tgt.unsqueeze(0)).pow(2)
                nll_pos = (
                    0.5
                    * (
                        torch.exp(-wp["head_z_next_logvars"]) * sq_err + wp["head_z_next_logvars"]
                    ).mean()
                    + 3.0
                )
                z_cos_loss = 1.0 - F.cosine_similarity(
                    wp["z_next_mean"].unsqueeze(0), z_tgt.unsqueeze(0), eps=1e-6
                ).squeeze(0)
                loss_w = F.mse_loss(wp["z_next_mean"], z_tgt) + 0.25 * nll_pos + 0.5 * z_cos_loss
                if u_tgt.shape[-1] == self.cfg.d_model:
                    d_a_w = self._eff_d_model()
                    u_cos_loss = 1.0 - F.cosine_similarity(
                        wp["u_next_mean"].unsqueeze(0), u_tgt.unsqueeze(0), eps=1e-6
                    ).squeeze(0)
                    u_recon = self.cognitive.world_up(z_tgt.detach(), out_dim=d_a_w)
                    if d_a_w < self.cfg.d_model:
                        u_recon = F.pad(u_recon, (0, self.cfg.d_model - d_a_w))
                    recon_cos_loss = 1.0 - F.cosine_similarity(
                        u_recon.unsqueeze(0), u_tgt.unsqueeze(0), eps=1e-6
                    ).squeeze(0)
                    loss_w = (
                        loss_w
                        + 0.5 * F.mse_loss(wp["u_next_mean"], u_tgt)
                        + 0.5 * u_cos_loss
                        + 0.25 * F.mse_loss(u_recon, u_tgt)
                        + 0.25 * recon_cos_loss
                    )
                world_losses.append(loss_w)
                if "true_duration_s" in ev:
                    _, d_l = world_duration_target_and_loss(
                        wp["pred_log1p_duration"], float(ev["true_duration_s"])
                    )
                    world_losses.append(d_l)
                if "outcome_target" in ev:
                    world_losses.append(
                        F.cross_entropy(
                            wp["outcome_logits"].unsqueeze(0),
                            torch.tensor([int(ev["outcome_target"])], device=dev, dtype=torch.long),
                        )
                    )
            if "mem_query" in ev and "mem_target" in ev:
                mq = cast(torch.Tensor, ev["mem_query"]).to(device=dev, dtype=dt)
                mt = cast(torch.Tensor, ev["mem_target"]).to(device=dev, dtype=dt)
                mr = self.read_evidence(cur, mq, allowed_scopes=allowed_scopes)
                mt_c = mt if mt.shape[-1] == self.cognitive.d_cog else self.cognitive.bus_to_cog(mt)
                mem_losses.append(F.mse_loss(mr, mt_c))
            if "byte_ids" in ev:
                b_seq = [int(b) for b in ev["byte_ids"]]
                for t_idx in range(max(0, len(b_seq) - 1)):
                    logits, expr_st = self.decode_next_byte_logits(
                        cur, b_seq[t_idx], ev_goal, allowed_scopes=allowed_scopes
                    )
                    cur.expr_state = expr_st
                    lang_losses.append(
                        F.cross_entropy(
                            logits.unsqueeze(0),
                            torch.tensor([b_seq[t_idx + 1]], device=dev, dtype=torch.long),
                        )
                    )

        l_world = (
            torch.stack(world_losses).mean()
            if world_losses
            else torch.zeros((), device=dev, dtype=dt)
        )
        l_lang = (
            torch.stack(lang_losses).mean()
            if lang_losses
            else torch.zeros((), device=dev, dtype=dt)
        )
        l_mem = (
            torch.stack(mem_losses).mean() if mem_losses else torch.zeros((), device=dev, dtype=dt)
        )
        return {
            "loss": l_world + l_lang + l_mem,
            "l_world": l_world,
            "l_lang": l_lang,
            "l_mem": l_mem,
            "final_state": cur,
        }

    # =========================================================================
    # 6-Axis Neutral Growth, Equal-Standing Pruning, Reordering & State Align
    # =========================================================================
    @torch.no_grad()
    @torch.no_grad()
    def prune_units_equal_standing_(
        self,
        group_idx: int,
        unit_scores: torch.Tensor,
        *,
        prune_k: int = 0,
        threshold: float | None = None,
        min_units: int = 8,
        protected: Sequence[int] = (),
        twin_cos_guard: float = 0.99,
    ) -> dict[str, Any]:
        """Equal-standing prune with the V8 undifferentiated-twin rule (design v1.6 section 5).

        A condemned member of a still-UNDIFFERENTIATED registered twin pair is
        routed through merge-into-sibling, never cut naked: the naked cut leaves
        a half-scale orphan (measured +1.19e-3 val harm, growing with
        differentiation).  Pairs with BOTH members condemned die together;
        differentiated pairs prune on their own standing.  The merge target is
        the pair's parent slot carrying the merged pair-function.
        """
        before_params = self.count_parameters()
        before_u = self.event_core.u_counts[group_idx]
        scores = unit_scores.detach().reshape(-1)
        if scores.shape[0] != before_u:
            raise ValueError(f"Expected {before_u} unit_scores, got {scores.shape[0]}")
        max_rm = max(0, before_u - max(1, min_units))
        selected: list[int] = []
        if max_rm > 0:
            order = torch.argsort(scores, dim=0, descending=False).tolist()
            if threshold is not None:
                selected = [int(i) for i in order if float(scores[i].item()) < float(threshold)][
                    :max_rm
                ]
            elif prune_k > 0:
                selected = [int(i) for i in order[: min(int(prune_k), max_rm)]]
        kept_out = {int(i) for i in protected}
        selected = [i for i in selected if i not in kept_out]
        ids = self.event_core.unit_ids[group_idx]
        pre_ids = list(ids)
        selected_ids = {ids[i] for i in selected}
        merge_pairs: list[dict[str, Any]] = []
        rerouted: set[str] = set()
        for rec in self.event_core.twin_pairs:
            if int(rec.get("group", -1)) != int(group_idx):
                continue
            src_id, dst_id = str(rec["src_id"]), str(rec["dst_id"])
            if src_id not in selected_ids and dst_id not in selected_ids:
                continue
            if src_id in selected_ids and dst_id in selected_ids:
                continue  # the pair dies together on its own standing
            try:
                s_slot = ids.index(src_id)
                d_slot = ids.index(dst_id)
            except ValueError:
                continue
            ra = self.event_core.R.data[group_idx, :, s_slot].float()
            rb = self.event_core.R.data[group_idx, :, d_slot].float()
            denom = float(ra.norm() * rb.norm())
            cos_r = float((ra * rb).sum().item()) / denom if denom > 1e-18 else 1.0
            if cos_r >= float(twin_cos_guard):
                merge_pairs.append({"src_id": src_id, "dst_id": dst_id, "cos_r": round(cos_r, 6)})
                rerouted.update({src_id, dst_id})
        selected = [i for i in selected if ids[i] not in rerouted]
        res = self.event_core.retire_and_compact_units_(group_idx, selected, min_units=min_units)
        # merges run AFTER the retire: slots resolve by id, so the retire's
        # compaction cannot invalidate them
        for mp in merge_pairs:
            self.event_core.merge_units_pair_(group_idx, str(mp["src_id"]), str(mp["dst_id"]))
        ev = {
            "op": "prune_units_equal_standing",
            "group_idx": int(group_idx),
            "removed_unit_ids": list(res["removed"]),
            # true survivor mapping over ALL compactions (the retire's own list
            # goes stale when a merge runs a second one) - the trainer maps
            # optimizer moments through this list positionally
            "keep_indices": [
                i
                for i, uid in enumerate(pre_ids)
                if uid in set(self.event_core.unit_ids[group_idx])
            ],
            "before_u_g": before_u,
            "after_u_g": self.event_core.u_counts[group_idx],
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        if merge_pairs:
            ev["merged_undiff_pairs"] = merge_pairs
        if res["removed"] or merge_pairs:
            self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def reorder_units_by_saliency_(self, group_idx: int, unit_scores: torch.Tensor) -> list[int]:
        return self.event_core.reorder_units_by_saliency_(group_idx, unit_scores)

    @torch.no_grad()
    def grow_rec_rank_neutral_(
        self,
        group_idx: int,
        k_rank: int,
        *,
        seed: int = 41,
        credit_directions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        before_params = self.count_parameters()
        before_r = self.event_core.r_counts[group_idx]
        tag = f"g{group_idx}_rk{len(self.growth_lineage)}"
        new_ids = self.event_core.grow_rec_rank_neutral_(
            group_idx, k_rank, birth_tag=tag, seed=seed, credit_directions=credit_directions
        )
        ev = {
            "op": "grow_rec_rank_neutral",
            "group_idx": int(group_idx),
            "k_rank": int(k_rank),
            "before_rec_rank": before_r,
            "after_rec_rank": self.event_core.r_counts[group_idx],
            "new_rank_ids": new_ids,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_rec_rank_equal_standing_(
        self,
        group_idx: int,
        rank_scores: torch.Tensor,
        *,
        prune_k: int = 0,
        threshold: float | None = None,
        min_rank: int = 8,
        protected: Sequence[int] = (),
    ) -> dict[str, Any]:
        before_params = self.count_parameters()
        before_r = self.event_core.r_counts[group_idx]
        scores = rank_scores.detach().reshape(-1)
        max_rm = max(0, before_r - max(1, min_rank))
        selected: list[int] = []
        if max_rm > 0:
            order = torch.argsort(scores, dim=0, descending=False).tolist()
            if threshold is not None:
                selected = [int(i) for i in order if float(scores[i].item()) < float(threshold)][
                    :max_rm
                ]
            elif prune_k > 0:
                selected = [int(i) for i in order[: min(int(prune_k), max_rm)]]
        kept_out = {int(i) for i in protected}
        selected = [i for i in selected if i not in kept_out]
        res = self.event_core.retire_and_compact_ranks_(group_idx, selected, min_rank=min_rank)
        ev = {
            "op": "prune_rec_rank_equal_standing",
            "group_idx": int(group_idx),
            "removed_rank_ids": list(res["removed"]),
            "keep_indices": list(res["keep_indices"]),
            "before_rec_rank": before_r,
            "after_rec_rank": res["rec_rank"],
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        if res["removed"]:
            self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_bus_dim_neutral_(self, k_dim: int, *, seed: int = 41) -> dict[str, Any]:
        """Tail-append new `head_dim`-aligned bus heads at exact zero perturbation (no d_cog bloat)."""
        k_dim = int(k_dim)
        if k_dim <= 0:
            return {
                "op": "grow_bus_dim_neutral",
                "k_dim": 0,
                "before_d": self.cfg.d_model,
                "after_d": self.cfg.d_model,
            }
        if k_dim % self.head_dim != 0:
            raise ValueError(f"k_dim={k_dim} must be divisible by head_dim={self.head_dim}")
        dev, dt = self.device, self.lambdas.dtype
        gen = torch.Generator(device=dev).manual_seed(seed)
        before_params = self.count_parameters()
        d_old = self.cfg.d_model
        d_new = d_old + k_dim

        self.text_organ.expand_bus_(k_dim)
        self.event_core.expand_bus_(k_dim, gen=gen)
        for rgm in self.residual_groups:
            cast(V7AdditiveResidualGroup, rgm).expand_bus_(k_dim, gen=gen)
        for sbm in self.serial_stages:
            cast(V7SerialResidualBlock, sbm).expand_bus_(k_dim, gen=gen)

        self.readout_q_h.expand_square_(k_dim, ur_std=0.02, gen=gen)
        self.readout_q_g.expand_square_(k_dim, ur_std=0.02, gen=gen)
        self.readout_v.expand_in_(k_dim, init_std=0.0, gen=gen)
        self.readout_res.expand_square_(k_dim, ur_std=0.02, gen=gen)

        for attr in ("wb_q", "wb_k", "wb_v", "wb_u_q", "wb_u_k", "wb_u_v", "wb_out"):
            cast(MatryoshkaLinear, getattr(self, attr)).expand_square_(k_dim, ur_std=0.02, gen=gen)
        k_heads = k_dim // self.head_dim
        old_b = self.wb_rel_bias.detach()
        new_b = torch.zeros(self.wb_n_heads + k_heads, old_b.shape[1], device=dev, dtype=dt)
        new_b[: self.wb_n_heads].copy_(old_b)
        self.wb_rel_bias = nn.Parameter(new_b)

        self.expr_plane.expand_bus_(k_dim, gen=gen)
        self.cognitive.expand_bus_(k_dim, gen=gen)

        cfg_d = self.cfg.to_dict()
        cfg_d["d_model"] = d_new
        cfg_d["d_ref"] = self.d_ref
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        self.gates.bus_head_gates.extend([1.0] * k_heads)
        self._sync_gates_()
        self._last_enc_digest = self.encoder_param_digest()
        ev = {
            "op": "grow_bus_dim_neutral",
            "k_dim": k_dim,
            "before_d": d_old,
            "after_d": d_new,
            "before_heads": d_old // self.head_dim,
            "after_heads": d_new // self.head_dim,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_bus_heads_exact_(
        self, drop_heads: Sequence[int], *, min_heads: int = 2
    ) -> dict[str, Any]:
        n_heads = self.wb_n_heads
        drop_set = {int(h) for h in drop_heads if 0 <= int(h) < n_heads}
        keep_heads = [h for h in range(n_heads) if h not in drop_set]
        if len(keep_heads) < max(1, int(min_heads)) or len(keep_heads) == n_heads:
            return {
                "op": "prune_bus_heads_exact",
                "dropped_heads": [],
                "keep_heads": list(range(n_heads)),
                "keep_bus_indices": list(range(self.cfg.d_model)),
                "before_d": self.cfg.d_model,
                "after_d": self.cfg.d_model,
                "before_params": self.count_parameters(),
                "after_params": self.count_parameters(),
            }
        before_params = self.count_parameters()
        d_old = self.cfg.d_model
        d_new = len(keep_heads) * self.head_dim
        keep_idx = [h * self.head_dim + j for h in keep_heads for j in range(self.head_dim)]
        ht = torch.tensor(keep_heads, device=self.device, dtype=torch.long)

        self.text_organ.shrink_bus_(keep_idx)
        self.event_core.shrink_bus_(keep_idx)
        for rgm in self.residual_groups:
            cast(V7AdditiveResidualGroup, rgm).shrink_bus_(keep_idx)
        for sbm in self.serial_stages:
            cast(V7SerialResidualBlock, sbm).shrink_bus_(keep_idx)
        self.readout_q_h.shrink_square_(keep_idx)
        self.readout_q_g.shrink_square_(keep_idx)
        self.readout_v.shrink_in_(keep_idx)
        self.readout_res.shrink_square_(keep_idx)
        for attr in ("wb_q", "wb_k", "wb_v", "wb_u_q", "wb_u_k", "wb_u_v", "wb_out"):
            cast(MatryoshkaLinear, getattr(self, attr)).shrink_square_(keep_idx)
        self.wb_rel_bias = nn.Parameter(self.wb_rel_bias.detach().index_select(0, ht).clone())
        self.expr_plane.shrink_bus_(keep_idx)
        self.cognitive.shrink_bus_(keep_idx)

        self.gates.bus_head_gates = [self.gates.bus_head_gates[h] for h in keep_heads]
        self.device_profile = None
        cfg_d = self.cfg.to_dict()
        cfg_d["d_model"] = d_new
        cfg_d["d_ref"] = min(float(self.d_ref), float(d_new))
        self.d_ref = cfg_d["d_ref"]
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        self._sync_gates_()
        self._last_enc_digest = self.encoder_param_digest()
        ev = {
            "op": "prune_bus_heads_exact",
            "dropped_heads": sorted(drop_set),
            "keep_heads": keep_heads,
            "keep_bus_indices": keep_idx,
            "before_d": d_old,
            "after_d": d_new,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_cog_dim_neutral_(self, k_cog: int, *, seed: int = 53) -> dict[str, Any]:
        before_params = self.count_parameters()
        self.event_core.expand_cog_dim_(
            k_cog, gen=torch.Generator(device=self.device).manual_seed(seed)
        )
        res = self.cognitive.grow_cog_dim_neutral_(k_cog, seed=seed)
        cfg_d = self.cfg.to_dict()
        cfg_d["d_cog"] = self.cognitive.d_cog
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        self._last_enc_digest = self.encoder_param_digest()
        ev = {
            **res,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_serial_stage_neutral_(
        self, *, hidden_mult: float | None = None, seed: int = 41
    ) -> dict[str, Any]:
        del seed
        before_params = self.count_parameters()
        mult = float(self.cfg.serial_hidden_mult if hidden_mult is None else hidden_mult)
        h_dim = max(self.cfg.d_model, int(round(self.cfg.d_model * mult)))
        self.serial_stages.append(
            V7SerialResidualBlock(self.cfg.d_model, h_dim, neutral=True, dtype=self.dtype).to(
                self.device
            )
        )
        self.gates.serial_stage_gates.append(1.0)
        cfg_d = self.cfg.to_dict()
        cfg_d["n_serial_stages"] = len(self.serial_stages)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_serial_stage_neutral",
            "n_serial_stages": len(self.serial_stages),
            "new_idx": len(self.serial_stages) - 1,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_serial_stage_exact_(self, stage_idx: int, *, min_stages: int = 1) -> dict[str, Any]:
        before_params = self.count_parameters()
        n = len(self.serial_stages)
        idx = int(stage_idx)
        if n <= max(0, int(min_stages)) or not (0 <= idx < n):
            return {
                "op": "prune_serial_stage_exact",
                "removed": False,
                "n_serial_stages": n,
                "before_params": before_params,
                "after_params": before_params,
            }
        self._sync_gates_()
        del self.serial_stages[idx]
        del self.gates.serial_stage_gates[idx]
        self.device_profile = None
        cfg_d = self.cfg.to_dict()
        cfg_d["n_serial_stages"] = len(self.serial_stages)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "prune_serial_stage_exact",
            "removed": True,
            "removed_idx": idx,
            "n_serial_stages": len(self.serial_stages),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_expr_layer_neutral_(
        self, *, hidden_mult: float | None = None, seed: int = 41
    ) -> dict[str, Any]:
        del seed
        before_params = self.count_parameters()
        new_idx = self.expr_plane.grow_expr_layer_neutral_(hidden_mult=hidden_mult)
        self.gates.expr_layer_gates.append(1.0)
        cfg_d = self.cfg.to_dict()
        cfg_d["n_expr_layers"] = len(self.expr_plane.expr_layers)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_expr_layer_neutral",
            "n_expr_layers": len(self.expr_plane.expr_layers),
            "new_idx": new_idx,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_expr_layer_exact_(self, layer_idx: int, *, min_layers: int = 1) -> dict[str, Any]:
        before_params = self.count_parameters()
        self._sync_gates_()
        removed = self.expr_plane.prune_expr_layer_exact_(layer_idx, min_layers=min_layers)
        if not removed:
            return {
                "op": "prune_expr_layer_exact",
                "removed": False,
                "n_expr_layers": len(self.expr_plane.expr_layers),
                "before_params": before_params,
                "after_params": before_params,
            }
        del self.gates.expr_layer_gates[int(layer_idx)]
        self.device_profile = None
        cfg_d = self.cfg.to_dict()
        cfg_d["n_expr_layers"] = len(self.expr_plane.expr_layers)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "prune_expr_layer_exact",
            "removed": True,
            "removed_idx": int(layer_idx),
            "n_expr_layers": len(self.expr_plane.expr_layers),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_residual_group_neutral_(self, tau_init: float = 32.0) -> dict[str, Any]:
        before_params = self.count_parameters()
        self.residual_groups.append(
            V7AdditiveResidualGroup(self.cfg.d_model, tau_init=tau_init, dtype=self.dtype).to(
                self.device
            )
        )
        ev = {
            "op": "grow_residual_group_neutral",
            "tau_init": float(tau_init),
            "n_residual_groups": len(self.residual_groups),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def grow_evidence_head_neutral_(self, *, delta_init: float = 0.0) -> dict[str, Any]:
        before_params = self.count_parameters()
        new_idx = self.cognitive.grow_evidence_head_neutral_(delta_init=delta_init)
        self.gates.evidence_head_gates.append(1.0)
        cfg_d = self.cfg.to_dict()
        cfg_d["n_evidence_heads"] = len(self.cognitive.K_heads)
        cfg_d["deltas"] = list(self.cognitive.deltas)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "grow_evidence_head_neutral",
            "n_evidence_heads": len(self.cognitive.K_heads),
            "new_idx": new_idx,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def prune_evidence_head_exact_(self, head_idx: int, *, min_heads: int = 1) -> dict[str, Any]:
        before_params = self.count_parameters()
        self._sync_gates_()
        removed, keep = self.cognitive.prune_evidence_head_exact_(head_idx, min_heads=min_heads)
        if not removed:
            return {
                "op": "prune_evidence_head_exact",
                "removed": False,
                "keep_head_indices": keep,
                "n_evidence_heads": len(self.cognitive.K_heads),
                "before_params": before_params,
                "after_params": before_params,
            }
        del self.gates.evidence_head_gates[int(head_idx)]
        self.device_profile = None
        cfg_d = self.cfg.to_dict()
        cfg_d["n_evidence_heads"] = len(self.cognitive.K_heads)
        cfg_d["deltas"] = list(self.cognitive.deltas)
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        self._last_enc_digest = self.encoder_param_digest()
        ev = {
            "op": "prune_evidence_head_exact",
            "removed": True,
            "removed_idx": int(head_idx),
            "keep_head_indices": keep,
            "n_evidence_heads": len(self.cognitive.K_heads),
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def expand_window_neutral_(
        self, add_patches: int, *, bias_init: float = -14.0
    ) -> dict[str, Any]:
        add_patches = int(add_patches)
        if add_patches <= 0:
            return {
                "op": "expand_window_neutral",
                "add_patches": 0,
                "work_buffer_cap": self.cfg.work_buffer_cap,
            }
        dev, dt = self.device, self.lambdas.dtype
        before_params = self.count_parameters()
        old_cap = self.cfg.work_buffer_cap
        new_cap = old_cap + add_patches
        wb_b = torch.full((self.wb_n_heads, new_cap), float(bias_init), device=dev, dtype=dt)
        wb_b[:, :old_cap].copy_(self.wb_rel_bias.detach())
        self.wb_rel_bias = nn.Parameter(wb_b)
        self.expr_plane.expand_window_(add_patches, bias_init=bias_init)
        self.gates.window_tail_start = old_cap
        self.gates.window_tail_gate = 1.0
        self._window_thaw_start = old_cap
        self._window_thaw_remaining = 800
        cfg_d = self.cfg.to_dict()
        cfg_d["work_buffer_cap"] = new_cap
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "expand_window_neutral",
            "add_patches": add_patches,
            "before_cap": old_cap,
            "work_buffer_cap": new_cap,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    @torch.no_grad()
    def shrink_window_exact_(self, new_cap: int, *, min_cap: int = 16) -> dict[str, Any]:
        before_params = self.count_parameters()
        old_cap = self.cfg.work_buffer_cap
        tgt = max(int(min_cap), min(old_cap, int(new_cap)))
        if tgt >= old_cap:
            return {
                "op": "shrink_window_exact",
                "removed": False,
                "before_cap": old_cap,
                "work_buffer_cap": old_cap,
                "before_params": before_params,
                "after_params": before_params,
            }
        self.wb_rel_bias = nn.Parameter(self.wb_rel_bias.detach()[:, :tgt].clone())
        self.expr_plane.shrink_window_(tgt)
        self.gates.window_tail_start = tgt
        self.gates.window_tail_gate = 1.0
        self._window_thaw_start = tgt
        self._window_thaw_remaining = 0
        self.device_profile = None
        cfg_d = self.cfg.to_dict()
        cfg_d["work_buffer_cap"] = tgt
        self.cfg = V7GraphConfig.from_dict(cfg_d)
        ev = {
            "op": "shrink_window_exact",
            "removed": True,
            "before_cap": old_cap,
            "work_buffer_cap": tgt,
            "before_params": before_params,
            "after_params": self.count_parameters(),
        }
        self.growth_lineage.append(ev)
        return ev

    # =========================================================================
    # State Alignment & Capsule Serialization
    # =========================================================================
    @torch.no_grad()
    def align_state_after_unit_growth(
        self, state: V7SubjectState, group_idx: int, k_new: int
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        dt, dev = nxt.z[group_idx].dtype, nxt.z[group_idx].device
        if k_new > 0:
            z_pad = torch.zeros(k_new, device=dev, dtype=dt)
            nxt.z[group_idx] = torch.cat([nxt.z[group_idx], z_pad], dim=0)
            nxt.a[group_idx] = torch.cat([nxt.a[group_idx], z_pad.clone()], dim=0)
            nxt.mu_z[group_idx] = torch.cat([nxt.mu_z[group_idx], z_pad.clone()], dim=0)
        _, rz, ra = self.event_core.rates_for_group(group_idx)
        nxt.gamma_z[group_idx] = rz.detach().clone()
        nxt.gamma_a[group_idx] = ra.detach().clone()
        return nxt

    @torch.no_grad()
    def align_state_after_unit_pruning(
        self, state: V7SubjectState, group_idx: int, keep_indices: Sequence[int]
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        kt = torch.tensor(list(keep_indices), device=nxt.z[group_idx].device, dtype=torch.long)
        for attr in ("z", "a", "mu_z", "gamma_z", "gamma_a"):
            lst = getattr(nxt, attr)
            lst[group_idx] = lst[group_idx].index_select(0, kt).clone()
        return nxt

    @torch.no_grad()
    def align_state_after_unit_reorder(
        self, state: V7SubjectState, group_idx: int, perm: Sequence[int]
    ) -> V7SubjectState:
        return self.align_state_after_unit_pruning(state, group_idx, perm)

    def _pad_rec_state(self, t: torch.Tensor, k_dim: int) -> torch.Tensor:
        if t.ndim == 3:
            k_heads = max(0, int(k_dim) // self.head_dim)
            if k_heads <= 0:
                return t
            return torch.cat(
                [
                    t,
                    torch.zeros(k_heads, t.shape[1], t.shape[2], device=t.device, dtype=t.dtype),
                ],
                dim=0,
            )
        pad = torch.zeros(k_dim, device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=0)

    def _slice_rec_state(
        self, t: torch.Tensor, keep_bus_indices: Sequence[int], kt: torch.Tensor
    ) -> torch.Tensor:
        if t.ndim == 3:
            keep_heads = [idx // self.head_dim for idx in keep_bus_indices[:: self.head_dim]]
            kh_t = torch.tensor(keep_heads, device=t.device, dtype=torch.long)
            return t.index_select(0, kh_t).clone()
        return t.index_select(-1, kt.to(t.device)).clone()

    @torch.no_grad()
    def align_state_after_bus_growth(self, state: V7SubjectState, k_dim: int) -> V7SubjectState:
        nxt = state.clone_detached()
        if k_dim <= 0:
            return nxt
        dev, dt = self.device, self.lambdas.dtype
        pad = torch.zeros(k_dim, device=dev, dtype=dt)
        for i in range(len(nxt.h)):
            nxt.h[i] = torch.cat([nxt.h[i], pad], dim=0)
            nxt.mu_h[i] = torch.cat([nxt.mu_h[i], pad], dim=0)
            gh, _, _ = self.event_core.rates_for_group(i)
            nxt.gamma_h[i] = gh.detach().clone()
        nxt.res_h = [torch.cat([rh, pad], dim=0) for rh in nxt.res_h]
        nxt.expr_state.dec_h = self._pad_rec_state(nxt.expr_state.dec_h, k_dim)
        nxt.expr_state.layer_states = [
            self._pad_rec_state(ls, k_dim) for ls in nxt.expr_state.layer_states
        ]
        cb = nxt.expr_state.conv_buf
        nxt.expr_state.conv_buf = torch.cat(
            [cb, torch.zeros(cb.shape[0], k_dim, device=cb.device, dtype=cb.dtype)], dim=1
        )
        nxt.event_h_history = [torch.cat([eh, pad], dim=0) for eh in nxt.event_h_history]
        nxt.event_u_history = [torch.cat([eu, pad], dim=0) for eu in nxt.event_u_history]
        old_d = self.cfg.d_model - k_dim
        for c in nxt.contributions:
            if c.raw_vec is not None and c.raw_vec.shape[-1] == old_d:
                c.raw_vec = torch.cat(
                    [
                        c.raw_vec,
                        torch.zeros(
                            *c.raw_vec.shape[:-1],
                            k_dim,
                            device=c.raw_vec.device,
                            dtype=c.raw_vec.dtype,
                        ),
                    ],
                    dim=-1,
                )
            if c.value_vec is not None and c.value_vec.shape[-1] == old_d:
                c.value_vec = torch.cat(
                    [
                        c.value_vec,
                        torch.zeros(
                            *c.value_vec.shape[:-1],
                            k_dim,
                            device=c.value_vec.device,
                            dtype=c.value_vec.dtype,
                        ),
                    ],
                    dim=-1,
                )
        return nxt

    @torch.no_grad()
    def align_state_after_bus_pruning(
        self, state: V7SubjectState, keep_bus_indices: Sequence[int]
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        kt = torch.tensor(list(keep_bus_indices), device=self.device, dtype=torch.long)
        old_d = int(nxt.h[0].shape[-1]) if nxt.h else -1
        for i in range(len(nxt.h)):
            nxt.h[i] = nxt.h[i].index_select(-1, kt.to(nxt.h[i].device)).clone()
            nxt.mu_h[i] = nxt.mu_h[i].index_select(-1, kt.to(nxt.mu_h[i].device)).clone()
            gh, _, _ = self.event_core.rates_for_group(i)
            nxt.gamma_h[i] = gh.detach().clone()
        nxt.res_h = [rh.index_select(-1, kt.to(rh.device)).clone() for rh in nxt.res_h]
        nxt.expr_state.dec_h = self._slice_rec_state(nxt.expr_state.dec_h, keep_bus_indices, kt)
        nxt.expr_state.layer_states = [
            self._slice_rec_state(ls, keep_bus_indices, kt) for ls in nxt.expr_state.layer_states
        ]
        nxt.expr_state.conv_buf = nxt.expr_state.conv_buf.index_select(
            1, kt.to(nxt.expr_state.conv_buf.device)
        ).clone()
        nxt.event_h_history = [
            eh.index_select(-1, kt.to(eh.device)).clone() for eh in nxt.event_h_history
        ]
        nxt.event_u_history = [
            eu.index_select(-1, kt.to(eu.device)).clone() for eu in nxt.event_u_history
        ]
        for c in nxt.contributions:
            if c.raw_vec is not None and c.raw_vec.shape[-1] == old_d:
                c.raw_vec = c.raw_vec.index_select(-1, kt.to(c.raw_vec.device)).clone()
            if c.value_vec is not None and c.value_vec.shape[-1] == old_d:
                c.value_vec = c.value_vec.index_select(-1, kt.to(c.value_vec.device)).clone()
        return nxt

    @torch.no_grad()
    def align_state_after_expr_layer_growth(
        self, state: V7SubjectState, *, n_added: int = 1
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        ref = nxt.expr_state.dec_h
        for _ in range(max(0, int(n_added))):
            nxt.expr_state.layer_states.append(torch.zeros_like(ref))
        return nxt

    @torch.no_grad()
    def align_state_after_expr_layer_pruning(
        self, state: V7SubjectState, removed_idx: int
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        if 0 <= int(removed_idx) < len(nxt.expr_state.layer_states):
            nxt.expr_state.layer_states.pop(int(removed_idx))
        return nxt

    @torch.no_grad()
    def align_state_after_window_change(self, state: V7SubjectState) -> V7SubjectState:
        nxt = state.clone_detached()
        cap = max(1, int(self.cfg.work_buffer_cap))
        if len(nxt.event_h_history) > cap:
            nxt.event_h_history = nxt.event_h_history[-cap:]
        if len(nxt.event_u_history) > cap:
            nxt.event_u_history = nxt.event_u_history[-cap:]
        if len(nxt.work_buffer) > cap:
            nxt.work_buffer = nxt.work_buffer[-cap:]
        if len(nxt.work_buffer_sources) > cap:
            nxt.work_buffer_sources = nxt.work_buffer_sources[-cap:]
        if len(nxt.work_buffer_scopes) > cap:
            nxt.work_buffer_scopes = nxt.work_buffer_scopes[-cap:]
        return nxt

    @torch.no_grad()
    def align_state_after_cog_growth(self, state: V7SubjectState, k_cog: int) -> V7SubjectState:
        nxt = state.clone_detached()
        if k_cog <= 0:
            return nxt
        dev, dt = self.device, self.lambdas.dtype
        pad = torch.zeros(k_cog, device=dev, dtype=dt)
        nxt.w_work = [torch.cat([w, pad], dim=0) for w in nxt.w_work]
        nxt.work_buffer = [torch.cat([wb, pad], dim=0) for wb in nxt.work_buffer]
        if nxt.obj_slots is not None:
            nxt.obj_slots = torch.cat(
                [nxt.obj_slots, torch.zeros(nxt.obj_slots.shape[0], k_cog, device=dev, dtype=dt)],
                dim=1,
            )
        return nxt

    @torch.no_grad()
    def align_state_after_evidence_head_growth(
        self, state: V7SubjectState, *, n_added: int = 1
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        for _ in range(max(0, int(n_added))):
            nxt.A.append(torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt))
            nxt.B.append(torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt))
            for sc in nxt.A_by_scope:
                nxt.A_by_scope[sc].append(
                    torch.zeros(self.cfg.mem_k, self.cfg.mem_k, device=dev, dtype=dt)
                )
                nxt.B_by_scope[sc].append(
                    torch.zeros(self.cfg.mem_k, self.cfg.mem_v, device=dev, dtype=dt)
                )
            nxt.ridge_scales.append(1.0)
        return nxt

    @torch.no_grad()
    def align_state_after_evidence_head_pruning(
        self, state: V7SubjectState, keep_head_indices: Sequence[int]
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        keep_list = [int(h) for h in keep_head_indices]
        remap = {old_h: new_h for new_h, old_h in enumerate(keep_list)}
        nxt.A = [nxt.A[h].clone() for h in keep_list if h < len(nxt.A)]
        nxt.B = [nxt.B[h].clone() for h in keep_list if h < len(nxt.B)]
        nxt.ridge_scales = [
            nxt.ridge_scales[h] if h < len(nxt.ridge_scales) else 1.0 for h in keep_list
        ]
        for sc in list(nxt.A_by_scope.keys()):
            nxt.A_by_scope[sc] = [
                nxt.A_by_scope[sc][h].clone() for h in keep_list if h < len(nxt.A_by_scope[sc])
            ]
            nxt.B_by_scope[sc] = [
                nxt.B_by_scope[sc][h].clone() for h in keep_list if h < len(nxt.B_by_scope[sc])
            ]
        for c in nxt.contributions:
            if c.head_id in remap:
                c.head_id = remap[c.head_id]
            else:
                c.active = False
        return nxt

    @torch.no_grad()
    def align_state_after_residual_group_growth(
        self, state: V7SubjectState, *, n_added: int = 1
    ) -> V7SubjectState:
        nxt = state.clone_detached()
        dev, dt = self.device, self.lambdas.dtype
        for _ in range(max(0, int(n_added))):
            nxt.res_h.append(torch.zeros(self.cfg.d_model, device=dev, dtype=dt))
        return nxt

    def export_capsule(self) -> dict[str, Any]:
        cfg_d = self.cfg.to_dict()
        cfg_d["d_ref"] = float(self.d_ref)
        cfg_d["d_cog"] = self.cognitive.d_cog
        cfg_d["n_serial_stages"] = len(self.serial_stages)
        cfg_d["n_expr_layers"] = len(self.expr_plane.expr_layers)
        cfg_d["n_evidence_heads"] = len(self.cognitive.K_heads)
        return {
            "schema": SCHEMA,
            "cfg": cfg_d,
            "d_ref": float(self.d_ref),
            "group_units": list(self.event_core.u_counts),
            "group_unit_ids": [list(x) for x in self.event_core.unit_ids],
            "group_rec_ranks": list(self.event_core.r_counts),
            "group_rank_ids": [list(x) for x in self.event_core.rank_ids],
            # INV-2: the twin registry rides the same channel as unit ids
            "twin_pairs": copy.deepcopy(self.event_core.twin_pairs),
            "birth_seq": int(self.event_core._birth_seq),
            "serial_stage_hiddens": [
                cast(V7SerialResidualBlock, b).hidden_dim for b in self.serial_stages
            ],
            "expr_layer_hiddens": [
                cast(V7ExprBlock, b).hidden_dim for b in self.expr_plane.expr_layers
            ],
            "n_residual_groups": len(self.residual_groups),
            "residual_taus": [
                cast(V7AdditiveResidualGroup, r).tau_init for r in self.residual_groups
            ],
            "n_evidence_heads": len(self.cognitive.K_heads),
            "deltas": list(self.cognitive.deltas),
            "homeostatic_gates": self.get_homeostatic_gates(),
            "energy_tracker": self.energy_tracker.state_dict(),
            "growth_lineage": copy.deepcopy(self.growth_lineage),
            "window_thaw_start": int(self._window_thaw_start),
            "window_thaw_remaining": int(self._window_thaw_remaining),
            "dtype": str(self.lambdas.dtype),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_capsule(
        cls, cap: dict[str, Any], *, device: torch.device | str = "cpu"
    ) -> TaijiEventGraphV8:
        if cap.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported capsule schema: {cap.get('schema')}")
        dt_str = str(cap.get("dtype", "torch.float32"))
        dtype = torch.float64 if "float64" in dt_str else torch.float32
        cfg = V7GraphConfig.from_dict(cap["cfg"])
        cfg_d = cfg.to_dict()
        cfg_d["d_ref"] = float(cap.get("d_ref", cfg.d_ref or cfg.d_model))
        cfg_d["n_serial_stages"] = 0
        cfg_d["n_expr_layers"] = 0
        model = cls(V7GraphConfig.from_dict(cfg_d), dtype=dtype).to(device)

        for gi, tgt_u in enumerate(cap.get("group_units", [])):
            cur_u = model.event_core.u_counts[gi]
            if int(tgt_u) > cur_u:
                # topology-only plumbing (the capsule's state_dict overwrites the
                # values right after); NEVER a birth - the only V8 birth is the
                # Theorem-1 twin split, dispatched by the controller
                model.event_core.grow_unit_slots_(gi, int(tgt_u) - cur_u)
            elif int(tgt_u) < cur_u:
                model.event_core.retire_and_compact_units_(
                    gi, list(range(int(tgt_u), cur_u)), min_units=max(1, int(tgt_u))
                )
            if gi < len(cap.get("group_unit_ids", [])):
                model.event_core.unit_ids[gi] = list(cap["group_unit_ids"][gi])
        # INV-2: the twin registry rides the same channel as the unit ids
        model.event_core.twin_pairs = [dict(r) for r in cap.get("twin_pairs", [])]
        model.event_core._birth_seq = int(cap.get("birth_seq", 0))

        for gi, tgt_r in enumerate(cap.get("group_rec_ranks", [])):
            cur_r = model.event_core.r_counts[gi]
            if int(tgt_r) > cur_r:
                model.event_core.grow_rec_rank_neutral_(gi, int(tgt_r) - cur_r)
            elif int(tgt_r) < cur_r:
                model.event_core.retire_and_compact_ranks_(
                    gi, list(range(int(tgt_r), cur_r)), min_rank=max(1, int(tgt_r))
                )
            if gi < len(cap.get("group_rank_ids", [])):
                model.event_core.rank_ids[gi] = list(cap["group_rank_ids"][gi])

        for h_dim in cap.get("serial_stage_hiddens", []):
            model.serial_stages.append(
                V7SerialResidualBlock(model.cfg.d_model, int(h_dim), neutral=True, dtype=dtype).to(
                    device
                )
            )
        for h_dim in cap.get("expr_layer_hiddens", []):
            model.expr_plane.expr_layers.append(
                V7ExprBlock(
                    model.cfg.d_model,
                    model.head_dim,
                    int(h_dim),
                    recurrence=model.cfg.expr_recurrence,
                    neutral=True,
                    dtype=dtype,
                ).to(device)
            )
        r_taus = cap.get("residual_taus", [])
        for idx in range(int(cap.get("n_residual_groups", 0))):
            model.grow_residual_group_neutral_(
                tau_init=float(r_taus[idx]) if idx < len(r_taus) else 32.0
            )

        target_heads = int(cap.get("n_evidence_heads", len(model.cognitive.K_heads)))
        cap_deltas = list(cap.get("deltas", []))
        while len(model.cognitive.K_heads) < target_heads:
            d_init = (
                float(cap_deltas[len(model.cognitive.K_heads)])
                if len(cap_deltas) > len(model.cognitive.K_heads)
                else 0.0
            )
            model.grow_evidence_head_neutral_(delta_init=d_init)

        final_cfg = model.cfg.to_dict()
        final_cfg["n_serial_stages"] = len(model.serial_stages)
        final_cfg["n_expr_layers"] = len(model.expr_plane.expr_layers)
        model.cfg = V7GraphConfig.from_dict(final_cfg)

        model.load_state_dict(cap["state_dict"], strict=True)
        model.growth_lineage = copy.deepcopy(cap.get("growth_lineage", []))
        model._window_thaw_start = max(
            0, int(cap.get("window_thaw_start", model.cfg.work_buffer_cap))
        )
        model._window_thaw_remaining = max(0, int(cap.get("window_thaw_remaining", 0)))
        model.gates.load_dict(cap.get("homeostatic_gates"))
        model.energy_tracker.load_state_dict(cap.get("energy_tracker"))
        model._sync_gates_()
        model._last_enc_digest = model.encoder_param_digest()
        return model

    def save_subject(self, path: str | Path, state: V7SubjectState) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"capsule": self.export_capsule(), "state": asdict_safe_state_v7(state)}, p)
        return p

    @classmethod
    def load_subject(
        cls, path: str | Path, *, device: torch.device | str = "cpu"
    ) -> tuple[TaijiEventGraphV8, V7SubjectState]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls.from_capsule(payload["capsule"], device=device)
        state = V7SubjectState.from_dict(
            payload["state"], device=model.device, dtype=model.lambdas.dtype
        )
        return model, state
