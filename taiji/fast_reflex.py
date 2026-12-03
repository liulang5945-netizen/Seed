"""System-1 Subconscious Fast Reflex Head (`taiji-fast-reflex-v1`, N41.2).

Attaches directly to the fastest-timescale `v4` group (`group 0`, `tau ≈ 0.90`), zero-lag
fast memory `F_mem[0]`, bottom-layer `conv1` local byte cues, and multimodal pulse embeddings,
completely bypassing slow groups `1..N`, 128-window `WorkingBufferPatchAttention`, and UTF-8
autoregressive decoding for sub-5 ms emergency action distributions.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from taiji.multimodal_adapter import MultimodalPulseAdapter
from taiji.native_cognitive_backbone import (
    NativeSubjectState,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
    scale_floor_norm,
)
from taiji.reflex_system import ReflexActionKind, SensoryThreatSignal

if TYPE_CHECKING:
    from taiji.native_runtime import TaijiNativeRuntime

SCHEMA = "taiji-fast-reflex-v1"

SYSTEM1_ACTION_ORDER: tuple[ReflexActionKind, ...] = (
    "yield_to_system2",
    "emergency_catch",
    "emergency_retract",
    "emergency_halt",
    "block_and_quarantine",
)

REFLEX_AUX_DIM = 14


def _safe_clamp(val: float, lo: float, hi: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return 0.0
    return max(lo, min(hi, fval))


def encode_reflex_aux_vector(
    signal: SensoryThreatSignal,
    *,
    aversion_score: float = 0.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode `(14,)` float32 nociceptive/kinematic cue vector for `FastReflexHead`."""
    cue8 = list(signal.cue_feature_vector())
    if len(cue8) < 8:
        cue8.extend([0.0] * (8 - len(cue8)))
    tilt_norm = _safe_clamp(abs(float(signal.tilt_rad)) / math.pi, 0.0, 2.0)
    vel_norm = _safe_clamp(abs(float(signal.velocity_mps)) / 10.0, 0.0, 2.0)
    prox_urgency = 1.0 - _safe_clamp(float(signal.proximity_m) / 5.0, 0.0, 1.0)
    contact_flag = 1.0 if bool(signal.contact) else 0.0
    av_val = float(aversion_score) if math.isfinite(float(aversion_score)) else 0.0
    av_norm = _safe_clamp(av_val / 4.0, -1.0, 1.0)
    av_flag = 1.0 if av_val >= 0.15 else 0.0
    return torch.tensor(
        cue8[:8] + [tilt_norm, vel_norm, prox_urgency, contact_flag, av_norm, av_flag],
        dtype=torch.float32,
        device=device,
    )


@torch.no_grad()
def extract_reflex_features(
    backbone: TaijiNativeCognitiveBackbone,
    multimodal_adapter: MultimodalPulseAdapter,
    signal: SensoryThreatSignal,
    *,
    subject_state: NativeSubjectState,
    aversion_score: float = 0.0,
    dt_s: float = 0.05,
    commit_group0_state: bool = True,
    tick_cache: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run current-event fast bypass: local adapter/conv1 -> live group 0 step + F_mem read."""
    dev = backbone.encoder.byte_emb.weight.device
    mm_obs = signal.to_multimodal_observation()
    local_feat = multimodal_adapter.encode_observation(
        mm_obs, dt_s=float(dt_s), device=dev
    ).squeeze(1)

    text_cue = signal.command_text or str(signal.metadata.get("text_cue", ""))
    if text_cue:
        raw_bytes = list(text_cue.encode("utf-8"))[-3:]
        if raw_bytes:
            tail_ids = torch.tensor([raw_bytes], dtype=torch.long, device=dev)
            conv_feat = backbone.encoder.forward_local_reflex_feature(tail_ids)
            local_feat = local_feat + conv_feat.to(dtype=local_feat.dtype)

    h0_live, z0_live, a0_live = backbone.step_fast_group0_reflex(
        local_feat, subject_state, tick_cache=tick_cache
    )
    if commit_group0_state:
        subject_state.h_states[0].copy_(h0_live.detach())
        subject_state.unit_z[0].copy_(z0_live.detach())
        subject_state.unit_a[0].copy_(a0_live.detach())

    aux = encode_reflex_aux_vector(signal, aversion_score=aversion_score, device=dev).unsqueeze(0)
    return h0_live.float(), local_feat.float(), aux


class FastReflexHead(nn.Module):
    """Learnable `< 5 ms` System-1 head reading live `group 0` + bottom local features + cues."""

    def __init__(
        self,
        d_model: int,
        *,
        aux_dim: int = REFLEX_AUX_DIM,
        hidden_dim: int = 96,
        n_actions: int = len(SYSTEM1_ACTION_ORDER),
        intercept_threshold: float = 0.55,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.aux_dim = int(aux_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        self.intercept_threshold = float(intercept_threshold)

        self.g0_proj = nn.Linear(self.d_model, self.hidden_dim)
        self.g0_context_gate = nn.Linear(self.d_model + self.aux_dim, self.hidden_dim)
        self.local_proj = nn.Linear(self.d_model, self.hidden_dim)
        self.aux_proj = nn.Linear(self.aux_dim, self.hidden_dim)
        self.fuse_norm = nn.LayerNorm(self.hidden_dim)
        self.mlp_hidden = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.action_logits = nn.Linear(self.hidden_dim, self.n_actions)

        # Plastic base unit pool lifecycle (`N44.1.01`): base units can grow & retire just like habits.
        self.base_unit_ids: list[str] = [f"base_reflex/{i}" for i in range(self.hidden_dim)]
        self.base_unit_branches: list[str] = ["base"] * self.hidden_dim
        self.base_unit_retired: list[bool] = [False] * self.hidden_dim
        self.retired_base_unit_ids: list[str] = []
        self._base_birth_counter: int = 0

        # Native growable / retirable habit units (`N43.1.01`): zero outgoing weights at birth.
        self.habit_in_dim = self.hidden_dim + self.aux_dim
        self.habit_w_in = nn.Parameter(torch.empty((0, self.habit_in_dim), dtype=torch.float32))
        self.habit_b_in = nn.Parameter(torch.empty((0,), dtype=torch.float32))
        self.habit_w_out = nn.Parameter(torch.empty((self.n_actions, 0), dtype=torch.float32))
        self.habit_unit_ids: list[str] = []
        self.habit_pattern_keys: list[str] = []
        self.habit_unit_retired: list[bool] = []
        self.retired_habit_unit_ids: list[str] = []
        self._habit_birth_counter: int = 0

        nn.init.normal_(self.g0_context_gate.weight, std=0.02)
        nn.init.zeros_(self.g0_context_gate.bias)

        # Safe untrained initialization: yield to System-2 cleanly until trained.
        nn.init.normal_(self.action_logits.weight, std=0.01)
        with torch.no_grad():
            bias_init = torch.zeros(self.n_actions, dtype=torch.float32)
            bias_init[0] = 2.0
            self.action_logits.bias.copy_(bias_init)

    @property
    def n_base_units(self) -> int:
        return int(self.mlp_hidden.out_features)

    @property
    def n_habit_units(self) -> int:
        return int(self.habit_w_in.shape[0])

    @property
    def total_plastic_units(self) -> int:
        return self.n_base_units + self.n_habit_units

    @torch.no_grad()
    def grow_base_units_neutral_(
        self, count: int, *, branch: str = "grown_base", seed: int = 414
    ) -> dict[str, Any]:
        """N44.1.01: neutrally grow base reflex hidden units (`action_logits` new cols == 0.0)."""
        n_add = int(count)
        if n_add <= 0:
            return {"op": "grow_base_units_neutral", "added": 0, "new_unit_ids": []}
        dev = self.mlp_hidden.weight.device
        dtype = self.mlp_hidden.weight.dtype
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + self._base_birth_counter * 137)
        old_n = self.n_base_units
        new_n = old_n + n_add

        new_w = (torch.randn((n_add, self.hidden_dim), generator=gen) * 0.15).to(
            device=dev, dtype=dtype
        )
        new_b = torch.zeros((n_add,), device=dev, dtype=dtype)
        new_mlp = nn.Linear(self.hidden_dim, new_n, device=dev, dtype=dtype)
        new_mlp.weight.copy_(torch.cat([self.mlp_hidden.weight.detach(), new_w], dim=0))
        assert self.mlp_hidden.bias is not None and new_mlp.bias is not None
        new_mlp.bias.copy_(torch.cat([self.mlp_hidden.bias.detach(), new_b], dim=0))
        self.mlp_hidden = new_mlp

        new_head = nn.Linear(
            new_n, self.n_actions, device=dev, dtype=self.action_logits.weight.dtype
        )
        zero_cols = torch.zeros(
            (self.n_actions, n_add), device=dev, dtype=self.action_logits.weight.dtype
        )
        new_head.weight.copy_(torch.cat([self.action_logits.weight.detach(), zero_cols], dim=1))
        assert self.action_logits.bias is not None and new_head.bias is not None
        new_head.bias.copy_(self.action_logits.bias.detach())
        self.action_logits = new_head

        self._base_birth_counter += 1
        new_ids: list[str] = []
        for k in range(n_add):
            uid = f"base_grown_{self._base_birth_counter}/{k}"
            self.base_unit_ids.append(uid)
            self.base_unit_branches.append(str(branch))
            self.base_unit_retired.append(False)
            new_ids.append(uid)
        return {
            "op": "grow_base_units_neutral",
            "branch": str(branch),
            "added": n_add,
            "old_units": old_n,
            "total_units": self.n_base_units,
            "new_unit_ids": new_ids,
        }

    @torch.no_grad()
    def retire_base_units_(self, unit_indices: Sequence[int]) -> list[str]:
        """Mark base reflex hidden units retired and zero incoming/outgoing weights cleanly."""
        retired_ids: list[str] = []
        n_base = self.n_base_units
        for raw_idx in unit_indices:
            idx = int(raw_idx)
            if not (0 <= idx < n_base):
                raise IndexError(f"base unit index {idx} out of range [0, {n_base})")
            if not self.base_unit_retired[idx]:
                self.base_unit_retired[idx] = True
                self.action_logits.weight.data[:, idx].zero_()
                self.mlp_hidden.weight.data[idx, :].zero_()
                if self.mlp_hidden.bias is not None:
                    self.mlp_hidden.bias.data[idx].zero_()
                retired_ids.append(self.base_unit_ids[idx])
        return retired_ids

    @torch.no_grad()
    def recycle_retired_base_units_(self, *, min_base_units: int = 16) -> dict[str, Any]:
        """Compact retired base reflex hidden units after verifying exact zero outgoing edges."""
        keep_idx = [i for i, ret in enumerate(self.base_unit_retired) if not ret]
        removed_ids = [self.base_unit_ids[i] for i, ret in enumerate(self.base_unit_retired) if ret]
        if not removed_ids:
            return {"op": "recycle_retired_base_units", "recycled": 0, "retired_unit_ids": []}
        if len(keep_idx) < max(1, int(min_base_units)):
            raise ValueError(
                f"Cannot recycle below min_base_units ({len(keep_idx)} < {min_base_units})"
            )
        ret_mask = torch.tensor(self.base_unit_retired, device=self.action_logits.weight.device)
        if float(self.action_logits.weight[:, ret_mask].abs().max().item()) > 1e-12:
            raise RuntimeError("Cannot recycle base units with non-zero outgoing action_logits")

        dev = self.mlp_hidden.weight.device
        dtype_m = self.mlp_hidden.weight.dtype
        dtype_h = self.action_logits.weight.dtype
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=dev)

        new_mlp = nn.Linear(self.hidden_dim, len(keep_idx), device=dev, dtype=dtype_m)
        new_mlp.weight.copy_(self.mlp_hidden.weight.detach().index_select(0, idx_t).clone())
        if self.mlp_hidden.bias is not None and new_mlp.bias is not None:
            new_mlp.bias.copy_(self.mlp_hidden.bias.detach().index_select(0, idx_t).clone())
        self.mlp_hidden = new_mlp

        new_head = nn.Linear(len(keep_idx), self.n_actions, device=dev, dtype=dtype_h)
        new_head.weight.copy_(self.action_logits.weight.detach().index_select(1, idx_t).clone())
        if self.action_logits.bias is not None and new_head.bias is not None:
            new_head.bias.copy_(self.action_logits.bias.detach().clone())
        self.action_logits = new_head

        self.base_unit_ids = [self.base_unit_ids[i] for i in keep_idx]
        self.base_unit_branches = [self.base_unit_branches[i] for i in keep_idx]
        self.base_unit_retired = [self.base_unit_retired[i] for i in keep_idx]
        self.retired_base_unit_ids.extend(removed_ids)
        return {
            "op": "recycle_retired_base_units",
            "recycled": len(removed_ids),
            "retired_unit_ids": removed_ids,
            "remaining_units": self.n_base_units,
        }

    @torch.no_grad()
    def score_all_units(
        self, h_group0: torch.Tensor, local_feat: torch.Tensor, aux: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Score utility (`||w_out||_2 * mean(|activation|)`) across ALL base + habit units."""
        h0_n = scale_floor_norm(h_group0)
        loc_n = scale_floor_norm(local_feat)
        g0_gate = torch.sigmoid(self.g0_context_gate(torch.cat([loc_n, aux], dim=-1)))
        fused = self.fuse_norm(
            F.silu(g0_gate * self.g0_proj(h0_n) + self.local_proj(loc_n) + self.aux_proj(aux))
        )
        base_act = F.silu(self.mlp_hidden(fused)).detach().float().abs().mean(dim=0)
        base_norm = self.action_logits.weight.detach().float().norm(dim=0)
        base_util = base_norm * base_act.clamp(min=1e-6)

        if self.n_habit_units > 0:
            habit_inp = torch.cat([fused, aux], dim=-1)
            habit_act = (
                F.relu(F.linear(habit_inp, self.habit_w_in, self.habit_b_in))
                .detach()
                .float()
                .abs()
                .mean(dim=0)
            )
            habit_norm = self.habit_w_out.detach().float().norm(dim=0)
            habit_util = habit_norm * habit_act.clamp(min=1e-6)
        else:
            dev = base_util.device
            habit_act = torch.empty((0,), dtype=torch.float32, device=dev)
            habit_util = torch.empty((0,), dtype=torch.float32, device=dev)

        return {
            "base_activity": base_act,
            "base_utility": base_util,
            "habit_activity": habit_act,
            "habit_utility": habit_util,
        }

    @torch.no_grad()
    def prune_weak_units_shadow_(
        self,
        h_group0: torch.Tensor,
        local_feat: torch.Tensor,
        aux: torch.Tensor,
        *,
        eval_fn: Callable[[FastReflexHead], float],
        max_retention_drop: float = 0.02,
        weak_ratio: float = 0.50,
        quantile: float = 0.10,
        min_base_units: int = 16,
        max_prune_base: int = 16,
        max_prune_habit: int = 8,
        include_base: bool = True,
        include_habits: bool = True,
    ) -> dict[str, Any]:
        """Shadow-verified unified pruning across base & habit pools (rollback on retention breach)."""
        before_base = self.n_base_units
        before_habit = self.n_habit_units
        scores = self.score_all_units(h_group0, local_feat, aux)
        base_u = scores["base_utility"]
        habit_u = scores["habit_utility"]

        all_parts = [t for t in (base_u, habit_u) if t.numel() > 0]
        if not all_parts:
            return {
                "schema": SCHEMA,
                "accepted": False,
                "rolled_back": False,
                "reason": "no_units_available",
                "before_base_units": before_base,
                "after_base_units": before_base,
                "before_habit_units": before_habit,
                "after_habit_units": before_habit,
                "retired_base_unit_ids": [],
                "retired_habit_unit_ids": [],
            }

        all_u = torch.cat(all_parts, dim=0)
        med_u = float(torch.median(all_u).item())
        q_val = (
            float(torch.quantile(all_u, min(0.5, max(0.01, float(quantile)))).item())
            if float(quantile) > 0.0
            else -1.0
        )
        ratio_cut = med_u * float(weak_ratio) if float(weak_ratio) > 0.0 else -1.0
        cut = max(1e-6, ratio_cut, q_val)

        base_cands: list[int] = []
        if include_base and before_base > max(1, int(min_base_units)):
            max_b = min(int(max_prune_base), before_base - max(1, int(min_base_units)))
            b_sel = [j for j in range(before_base) if float(base_u[j].item()) <= cut]
            b_sel.sort(key=lambda j: float(base_u[j].item()))
            base_cands = b_sel[:max_b]

        habit_cands: list[int] = []
        if include_habits and before_habit > 0 and int(max_prune_habit) > 0:
            h_sel = [k for k in range(before_habit) if float(habit_u[k].item()) <= cut]
            h_sel.sort(key=lambda k: float(habit_u[k].item()))
            habit_cands = h_sel[: int(max_prune_habit)]

        if not base_cands and not habit_cands:
            return {
                "schema": SCHEMA,
                "accepted": False,
                "rolled_back": False,
                "reason": "no_weak_units_found",
                "before_base_units": before_base,
                "after_base_units": before_base,
                "before_habit_units": before_habit,
                "after_habit_units": before_habit,
                "retired_base_unit_ids": [],
                "retired_habit_unit_ids": [],
            }

        dev = self.mlp_hidden.weight.device
        pre_sd = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        pre_meta = self.export_meta()
        score_before = float(eval_fn(self))

        def _apply_and_check(
            b_idx: list[int], h_idx: list[int]
        ) -> tuple[bool, list[str], list[str], float, float, float]:
            self.load_from_state_dict_and_meta(pre_sd, pre_meta, device=dev)
            ret_b: list[str] = []
            ret_h: list[str] = []
            if b_idx:
                ret_b = self.retire_base_units_(b_idx)
                self.recycle_retired_base_units_(min_base_units=min_base_units)
            if h_idx:
                for hi in h_idx:
                    self.habit_unit_retired[hi] = True
                    self.habit_w_out.data[:, hi].zero_()
                    self.habit_w_in.data[hi, :].zero_()
                    self.habit_b_in.data[hi].zero_()
                    ret_h.append(self.habit_unit_ids[hi])
                self.recycle_retired_habit_units_()
            fin = all(bool(torch.isfinite(p).all()) for p in self.parameters())
            sa = float(eval_fn(self)) if fin else 0.0
            rd = round(max(0.0, score_before - sa), 6)
            ng = round(sa - score_before, 6)
            return (fin and rd <= float(max_retention_drop)), ret_b, ret_h, sa, rd, ng

        ok, ret_b, ret_h, score_after, ret_drop, net_gain = _apply_and_check(
            base_cands, habit_cands
        )
        if not ok and (len(base_cands) > 1 or len(habit_cands) > 1):
            half_b = base_cands[: len(base_cands) // 2] if len(base_cands) > 1 else base_cands
            half_h = habit_cands[: len(habit_cands) // 2] if len(habit_cands) > 1 else habit_cands
            ok, ret_b, ret_h, score_after, ret_drop, net_gain = _apply_and_check(half_b, half_h)

        if not ok:
            self.load_from_state_dict_and_meta(pre_sd, pre_meta, device=dev)
            return {
                "schema": SCHEMA,
                "accepted": False,
                "rolled_back": True,
                "reason": f"retention_breach:{ret_drop:.4f}>{max_retention_drop:.4f}",
                "score_before": score_before,
                "score_after": score_after,
                "retention_drop": ret_drop,
                "net_gain": net_gain,
                "before_base_units": before_base,
                "after_base_units": self.n_base_units,
                "before_habit_units": before_habit,
                "after_habit_units": self.n_habit_units,
                "retired_base_unit_ids": [],
                "retired_habit_unit_ids": [],
            }

        return {
            "schema": SCHEMA,
            "accepted": True,
            "rolled_back": False,
            "reason": "",
            "score_before": score_before,
            "score_after": score_after,
            "retention_drop": ret_drop,
            "net_gain": net_gain,
            "before_base_units": before_base,
            "after_base_units": self.n_base_units,
            "before_habit_units": before_habit,
            "after_habit_units": self.n_habit_units,
            "retired_base_unit_ids": ret_b,
            "retired_habit_unit_ids": ret_h,
        }

    @torch.no_grad()
    def grow_habit_units_neutral_(
        self, count: int, *, pattern_key: str, seed: int = 414
    ) -> dict[str, Any]:
        """N43.1.01: append neutral ReLU/SiLU habit units (`habit_w_out == 0.0` exact birth)."""
        n_add = int(count)
        if n_add <= 0:
            return {"op": "grow_habit_units_neutral", "added": 0, "new_unit_ids": []}
        dev = self.g0_proj.weight.device
        dtype = self.habit_w_in.dtype
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + self._habit_birth_counter * 131)
        w_in_new = (torch.randn((n_add, self.habit_in_dim), generator=gen) * 0.20).to(
            device=dev, dtype=dtype
        )
        b_in_new = torch.zeros((n_add,), device=dev, dtype=dtype)
        w_out_new = torch.zeros((self.n_actions, n_add), device=dev, dtype=self.habit_w_out.dtype)

        old_n = self.n_habit_units
        self.habit_w_in = nn.Parameter(torch.cat([self.habit_w_in.detach(), w_in_new], dim=0))
        self.habit_b_in = nn.Parameter(torch.cat([self.habit_b_in.detach(), b_in_new], dim=0))
        self.habit_w_out = nn.Parameter(torch.cat([self.habit_w_out.detach(), w_out_new], dim=1))

        self._habit_birth_counter += 1
        new_ids: list[str] = []
        for k in range(n_add):
            uid = f"habit_{self._habit_birth_counter}/{k}"
            self.habit_unit_ids.append(uid)
            self.habit_pattern_keys.append(str(pattern_key))
            self.habit_unit_retired.append(False)
            new_ids.append(uid)
        return {
            "op": "grow_habit_units_neutral",
            "pattern_key": str(pattern_key),
            "added": n_add,
            "old_units": old_n,
            "total_units": self.n_habit_units,
            "new_unit_ids": new_ids,
        }

    @torch.no_grad()
    def retire_habit_pattern_(self, pattern_key: str) -> list[str]:
        """Mark habit units belonging to `pattern_key` retired and zero their weights."""
        retired_ids: list[str] = []
        for idx, pkey in enumerate(self.habit_pattern_keys):
            if pkey == pattern_key and not self.habit_unit_retired[idx]:
                self.habit_unit_retired[idx] = True
                self.habit_w_out.data[:, idx].zero_()
                self.habit_w_in.data[idx, :].zero_()
                self.habit_b_in.data[idx].zero_()
                retired_ids.append(self.habit_unit_ids[idx])
        return retired_ids

    @torch.no_grad()
    def recycle_retired_habit_units_(self) -> dict[str, Any]:
        """Compact retired habit slots after verifying exact zero outgoing weights."""
        keep_idx = [i for i, ret in enumerate(self.habit_unit_retired) if not ret]
        removed_ids = [
            self.habit_unit_ids[i] for i, ret in enumerate(self.habit_unit_retired) if ret
        ]
        if not removed_ids:
            return {"op": "recycle_retired_habit_units", "recycled": 0, "retired_unit_ids": []}
        ret_mask = torch.tensor(self.habit_unit_retired, device=self.habit_w_out.device)
        if float(self.habit_w_out[:, ret_mask].abs().max().item()) > 1e-12:
            raise RuntimeError("Cannot recycle habit units with non-zero outgoing habit_w_out")

        dev = self.habit_w_in.device
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=dev)
        self.habit_w_in = nn.Parameter(self.habit_w_in.detach().index_select(0, idx_t).clone())
        self.habit_b_in = nn.Parameter(self.habit_b_in.detach().index_select(0, idx_t).clone())
        self.habit_w_out = nn.Parameter(self.habit_w_out.detach().index_select(1, idx_t).clone())

        self.habit_unit_ids = [self.habit_unit_ids[i] for i in keep_idx]
        self.habit_pattern_keys = [self.habit_pattern_keys[i] for i in keep_idx]
        self.habit_unit_retired = [self.habit_unit_retired[i] for i in keep_idx]
        self.retired_habit_unit_ids.extend(removed_ids)
        return {
            "op": "recycle_retired_habit_units",
            "recycled": len(removed_ids),
            "retired_unit_ids": removed_ids,
            "remaining_units": self.n_habit_units,
        }

    def export_meta(self) -> dict[str, Any]:
        return {
            "base_unit_ids": list(self.base_unit_ids),
            "base_unit_branches": list(self.base_unit_branches),
            "base_unit_retired": list(self.base_unit_retired),
            "retired_base_unit_ids": list(self.retired_base_unit_ids),
            "base_birth_counter": int(self._base_birth_counter),
            "habit_unit_ids": list(self.habit_unit_ids),
            "habit_pattern_keys": list(self.habit_pattern_keys),
            "habit_unit_retired": list(self.habit_unit_retired),
            "retired_habit_unit_ids": list(self.retired_habit_unit_ids),
            "habit_birth_counter": int(self._habit_birth_counter),
        }

    @torch.no_grad()
    def load_from_state_dict_and_meta(
        self,
        state_dict: dict[str, torch.Tensor],
        meta: dict[str, Any] | None = None,
        *,
        device: torch.device | None = None,
    ) -> None:
        """Load weights & variable-shape base/habit units safely (including legacy checkpoints)."""
        dev = device if device is not None else self.g0_proj.weight.device
        w_mlp = state_dict.get("mlp_hidden.weight")
        n_base = int(w_mlp.shape[0]) if isinstance(w_mlp, torch.Tensor) else self.hidden_dim
        if (
            int(self.mlp_hidden.out_features) != n_base
            or int(self.action_logits.in_features) != n_base
        ):
            self.mlp_hidden = nn.Linear(self.hidden_dim, n_base, device=dev, dtype=torch.float32)
            self.action_logits = nn.Linear(n_base, self.n_actions, device=dev, dtype=torch.float32)

        w_in_t = state_dict.get("habit_w_in")
        n_units = int(w_in_t.shape[0]) if isinstance(w_in_t, torch.Tensor) else 0
        self.habit_w_in = nn.Parameter(
            torch.empty((n_units, self.habit_in_dim), device=dev, dtype=torch.float32)
        )
        self.habit_b_in = nn.Parameter(torch.empty((n_units,), device=dev, dtype=torch.float32))
        self.habit_w_out = nn.Parameter(
            torch.empty((self.n_actions, n_units), device=dev, dtype=torch.float32)
        )
        optional_additive = {
            "g0_context_gate.weight",
            "g0_context_gate.bias",
            "habit_w_in",
            "habit_b_in",
            "habit_w_out",
        }
        mapped = {k: v.to(device=dev).clone() for k, v in state_dict.items()}
        res = self.load_state_dict(mapped, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"Unexpected FastReflexHead keys: {res.unexpected_keys}")
        missing_core = [k for k in res.missing_keys if k not in optional_additive]
        if missing_core:
            raise RuntimeError(f"Missing core FastReflexHead keys: {missing_core}")
        if isinstance(meta, dict):
            b_ids = [str(x) for x in meta.get("base_unit_ids", [])]
            if len(b_ids) == n_base:
                self.base_unit_ids = b_ids
                self.base_unit_branches = [
                    str(x) for x in meta.get("base_unit_branches", ["base"] * n_base)
                ]
                self.base_unit_retired = [
                    bool(x) for x in meta.get("base_unit_retired", [False] * n_base)
                ]
            else:
                self.base_unit_ids = [f"base_reflex/{i}" for i in range(n_base)]
                self.base_unit_branches = ["base" for _ in range(n_base)]
                self.base_unit_retired = [False for _ in range(n_base)]
            self.retired_base_unit_ids = [str(x) for x in meta.get("retired_base_unit_ids", [])]
            self._base_birth_counter = int(meta.get("base_birth_counter", 0))

            self.habit_unit_ids = [str(x) for x in meta.get("habit_unit_ids", [])]
            self.habit_pattern_keys = [str(x) for x in meta.get("habit_pattern_keys", [])]
            self.habit_unit_retired = [bool(x) for x in meta.get("habit_unit_retired", [])]
            self.retired_habit_unit_ids = [str(x) for x in meta.get("retired_habit_unit_ids", [])]
            self._habit_birth_counter = int(
                meta.get("habit_birth_counter", len(self.habit_unit_ids))
            )
        elif n_units > 0 and len(self.habit_unit_ids) != n_units:
            self.base_unit_ids = [f"base_reflex/{i}" for i in range(n_base)]
            self.base_unit_branches = ["base" for _ in range(n_base)]
            self.base_unit_retired = [False for _ in range(n_base)]
            self.habit_unit_ids = [f"habit_loaded/{i}" for i in range(n_units)]
            self.habit_pattern_keys = ["loaded" for _ in range(n_units)]
            self.habit_unit_retired = [False for _ in range(n_units)]
        else:
            self.base_unit_ids = [f"base_reflex/{i}" for i in range(n_base)]
            self.base_unit_branches = ["base" for _ in range(n_base)]
            self.base_unit_retired = [False for _ in range(n_base)]
            self.habit_unit_ids = []
            self.habit_pattern_keys = []
            self.habit_unit_retired = []

    def forward_with_habit_delta(
        self, h_group0: torch.Tensor, local_feat: torch.Tensor, aux: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h0_n = scale_floor_norm(h_group0)
        loc_n = scale_floor_norm(local_feat)
        g0_gate = torch.sigmoid(self.g0_context_gate(torch.cat([loc_n, aux], dim=-1)))
        fused = self.fuse_norm(
            F.silu(g0_gate * self.g0_proj(h0_n) + self.local_proj(loc_n) + self.aux_proj(aux))
        )
        hidden = F.silu(self.mlp_hidden(fused))
        base_logits = cast(torch.Tensor, self.action_logits(hidden))
        if self.n_habit_units > 0:
            habit_inp = torch.cat([fused, aux], dim=-1)
            h_act = F.relu(F.linear(habit_inp, self.habit_w_in, self.habit_b_in))
            delta = F.linear(h_act, self.habit_w_out)
            return base_logits + delta, delta
        return base_logits, torch.zeros_like(base_logits)

    def forward(
        self, h_group0: torch.Tensor, local_feat: torch.Tensor, aux: torch.Tensor
    ) -> torch.Tensor:
        logits, _ = self.forward_with_habit_delta(h_group0, local_feat, aux)
        return logits


class System1FastReflexAdapter:
    """`System1Handler` implementation executing fast bypass on `group 0` (`< 5 ms`)."""

    def __init__(
        self,
        backbone: TaijiNativeCognitiveBackbone,
        multimodal_adapter: MultimodalPulseAdapter,
        head: FastReflexHead,
        *,
        enabled: bool = True,
        dt_s: float = 0.05,
    ) -> None:
        self.backbone = backbone
        self.multimodal_adapter = multimodal_adapter
        self.head = head
        self.enabled = bool(enabled)
        self.dt_s = float(dt_s)
        self._cached_grp0: StatefulNeuralGroup | None = None
        self._cached_key: tuple[int, torch.dtype, torch.device] | None = None
        self._tick_cache: dict[str, Any] | None = None

    def _get_group0_cache(self, state: NativeSubjectState) -> dict[str, Any]:
        grp0 = cast(StatefulNeuralGroup, self.backbone.groups[0])
        h0 = state.h_states[0]
        key = (grp0.n_units, h0.dtype, h0.device)
        if self._tick_cache is None or self._cached_grp0 is not grp0 or self._cached_key != key:
            with torch.no_grad():
                self._tick_cache = self.backbone.prepare_group0_reflex_cache(h0.dtype)
            self._cached_grp0 = grp0
            self._cached_key = key
        return self._tick_cache

    @torch.no_grad()
    def predict_distribution(
        self,
        signal: SensoryThreatSignal,
        *,
        subject_state: NativeSubjectState,
        aversion_score: float,
        commit_group0_state: bool = True,
    ) -> dict[str, Any]:
        """Compute action probabilities via `group 0` bypass (zero working_attn/decoder calls)."""
        was_training = self.head.training
        if was_training:
            self.head.eval()
        try:
            tick_cache = self._get_group0_cache(subject_state)
            h0, local_feat, aux = extract_reflex_features(
                self.backbone,
                self.multimodal_adapter,
                signal,
                subject_state=subject_state,
                aversion_score=aversion_score,
                dt_s=self.dt_s,
                commit_group0_state=commit_group0_state,
                tick_cache=tick_cache,
            )
            logits = self.head(h0, local_feat, aux)[0]
            probs = F.softmax(logits.float(), dim=-1)
            probs_list = [float(p) for p in probs.tolist()]
            best_idx = max(range(len(probs_list)), key=probs_list.__getitem__)
            action_kind = SYSTEM1_ACTION_ORDER[best_idx]
            confidence = probs_list[best_idx]
            return {
                "action_kind": action_kind,
                "confidence": confidence,
                "action_probs": {
                    name: probs_list[i] for i, name in enumerate(SYSTEM1_ACTION_ORDER)
                },
                "logits": [float(v) for v in logits.tolist()],
                "used_group0_bypass": True,
                "bypassed_working_attn": True,
                "bypassed_utf8_decoder": True,
            }
        finally:
            if was_training:
                self.head.train(True)

    def evaluate(
        self,
        signal: SensoryThreatSignal,
        *,
        subject_state: NativeSubjectState,
        aversion_score: float,
    ) -> dict[str, Any] | None:
        """Implement `System1Handler.evaluate` protocol for `ReflexArbitrator`."""
        if not self.enabled:
            return None
        pred = self.predict_distribution(
            signal,
            subject_state=subject_state,
            aversion_score=aversion_score,
            commit_group0_state=True,
        )
        action_kind = cast(ReflexActionKind, pred["action_kind"])
        confidence = float(pred["confidence"])
        if action_kind == "yield_to_system2" or confidence < float(self.head.intercept_threshold):
            return None
        return {
            "intercept": True,
            "action_kind": action_kind,
            "confidence": confidence,
            "reasons": (f"system1_{action_kind}",),
            "action_probs": pred["action_probs"],
            "used_group0_bypass": True,
            "bypassed_working_attn": True,
            "bypassed_utf8_decoder": True,
        }


@dataclass(frozen=True)
class ReflexTrainingExample:
    """Single supervised emergency/benign training item for `FastReflexHead`."""

    signal: SensoryThreatSignal
    target_action: ReflexActionKind
    aversion_score: float = 0.0
    dt_s: float = 0.05


def train_fast_reflex_head(
    runtime: TaijiNativeRuntime,
    examples: Sequence[ReflexTrainingExample],
    *,
    epochs: int = 40,
    lr: float = 5e-3,
    weight_decay: float = 5e-3,
    seed: int = 412,
) -> dict[str, Any]:
    """Train ONLY `FastReflexHead` with frozen `v4` backbone and `multimodal_adapter`."""
    if not examples:
        raise ValueError("examples must not be empty")
    action_to_idx = {name: i for i, name in enumerate(SYSTEM1_ACTION_ORDER)}
    target_indices: list[int] = []
    for ex in examples:
        if ex.target_action not in action_to_idx:
            raise ValueError(
                f"Unsupported System-1 target_action {ex.target_action!r}; expected one of {SYSTEM1_ACTION_ORDER}"
            )
        target_indices.append(action_to_idx[ex.target_action])

    dev = runtime.backbone.encoder.byte_emb.weight.device
    base_state = runtime.subject_state.clone()
    h0_list: list[torch.Tensor] = []
    local_list: list[torch.Tensor] = []
    aux_list: list[torch.Tensor] = []

    was_bb_train = runtime.backbone.training
    was_mm_train = runtime.multimodal_adapter.training
    was_head_train = runtime.fast_reflex_head.training
    orig_bb_req = {n: p.requires_grad for n, p in runtime.backbone.named_parameters()}
    orig_mm_req = {n: p.requires_grad for n, p in runtime.multimodal_adapter.named_parameters()}

    try:
        runtime.backbone.eval()
        runtime.multimodal_adapter.eval()
        for p in runtime.backbone.parameters():
            p.requires_grad_(False)
        for p in runtime.multimodal_adapter.parameters():
            p.requires_grad_(False)

        roll_state = runtime.subject_state.clone()
        shuf_state = runtime.subject_state.clone()
        shuf_order = list(range(len(examples)))
        random.Random(int(seed)).shuffle(shuf_order)
        all_targets: list[int] = []
        with torch.no_grad():
            for idx, ex in enumerate(examples):
                h0_i, loc_i, aux_i = extract_reflex_features(
                    runtime.backbone,
                    runtime.multimodal_adapter,
                    ex.signal,
                    subject_state=base_state,
                    aversion_score=ex.aversion_score,
                    dt_s=ex.dt_s,
                    commit_group0_state=False,
                )
                h0_list.append(h0_i)
                local_list.append(loc_i)
                aux_list.append(aux_i)
                all_targets.append(target_indices[idx])
            for idx, ex in enumerate(examples):
                h0_r, loc_r, aux_r = extract_reflex_features(
                    runtime.backbone,
                    runtime.multimodal_adapter,
                    ex.signal,
                    subject_state=roll_state,
                    aversion_score=ex.aversion_score,
                    dt_s=ex.dt_s,
                    commit_group0_state=True,
                )
                h0_list.append(h0_r)
                local_list.append(loc_r)
                aux_list.append(aux_r)
                all_targets.append(target_indices[idx])
            for idx in shuf_order:
                ex = examples[idx]
                h0_s, loc_s, aux_s = extract_reflex_features(
                    runtime.backbone,
                    runtime.multimodal_adapter,
                    ex.signal,
                    subject_state=shuf_state,
                    aversion_score=ex.aversion_score,
                    dt_s=ex.dt_s,
                    commit_group0_state=True,
                )
                h0_list.append(h0_s)
                local_list.append(loc_s)
                aux_list.append(aux_s)
                all_targets.append(target_indices[idx])

        h0_batch = torch.cat(h0_list, dim=0)
        local_batch = torch.cat(local_list, dim=0)
        aux_batch = torch.cat(aux_list, dim=0)
        y_batch = torch.tensor(all_targets, dtype=torch.long, device=dev)

        head = runtime.fast_reflex_head
        head.train()
        opt_params = [
            p for n, p in head.named_parameters() if p.requires_grad and not n.startswith("habit_")
        ]
        if not opt_params:
            opt_params = [p for p in head.parameters() if p.requires_grad]
        prev_rng = torch.get_rng_state()
        torch.manual_seed(int(seed))
        try:
            n_epochs = max(1, int(epochs))
            opt = torch.optim.AdamW(opt_params, lr=float(lr), weight_decay=float(weight_decay))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=n_epochs, eta_min=float(lr) * 0.08
            )
            with torch.no_grad():
                init_logits = head(h0_batch, local_batch, aux_batch)
                initial_loss = float(F.cross_entropy(init_logits, y_batch).item())

            for _ in range(n_epochs):
                opt.zero_grad(set_to_none=True)
                h0_train = F.dropout(
                    h0_batch + 0.15 * torch.randn_like(h0_batch), p=0.15, training=True
                )
                logits_std = head(h0_train, local_batch, aux_batch)
                # Multi-context residual + equilibrium augmentation (N43.1.01 drift invariance).
                rand_dir = torch.randn_like(h0_batch)
                rand_norm = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = 4.0 + 8.0 * torch.rand((h0_batch.shape[0], 1), device=dev)
                h0_res = torch.where(
                    (torch.rand((h0_batch.shape[0], 1), device=dev) < 0.65),
                    rand_norm * scale,
                    h0_batch * (1.4 + 1.1 * torch.rand((h0_batch.shape[0], 1), device=dev))
                    + 0.25 * torch.randn_like(h0_batch),
                )
                logits_res = head(h0_res, local_batch, aux_batch)
                loss = 0.65 * F.cross_entropy(logits_std, y_batch) + 0.35 * F.cross_entropy(
                    logits_res, y_batch
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                opt.step()
                sched.step()

            head.eval()
            with torch.no_grad():
                final_logits = head(h0_batch, local_batch, aux_batch)
                final_loss = float(F.cross_entropy(final_logits, y_batch).item())
                preds = final_logits.argmax(dim=-1)
                train_accuracy = float((preds == y_batch).float().mean().item())
        finally:
            torch.set_rng_state(prev_rng)

        return {
            "schema": SCHEMA,
            "n_examples": len(examples),
            "epochs": max(1, int(epochs)),
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "train_accuracy": train_accuracy,
            "trainable_params": sum(int(p.numel()) for p in opt_params),
        }
    finally:
        for n, p in runtime.backbone.named_parameters():
            p.requires_grad_(orig_bb_req[n])
            p.grad = None
        for n, p in runtime.multimodal_adapter.named_parameters():
            p.requires_grad_(orig_mm_req[n])
            p.grad = None
        runtime.backbone.train(was_bb_train)
        runtime.multimodal_adapter.train(was_mm_train)
        runtime.fast_reflex_head.train(was_head_train)
