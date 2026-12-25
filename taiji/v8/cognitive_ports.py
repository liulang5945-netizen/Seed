"""Decoupled cognitive subsystem running in `d_cog` behind Matryoshka bus bridges (Taiji v7).

Moves WorkStep, ObjectBinder, EvidenceMemory, OptionPolicy, and WorldPredictor into
an independently growable cognitive width `d_cog` (default 128). Expanding the main bus
`d_model` only adds linear bridge columns/rows (`e_down` receives zero columns), leaving
`encoder_param_digest()`, `enc_rev`, and stored `(A_j, B_j)` statistics strictly invariant.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from taiji.event_graph_v5 import scale_ridge_stats
from taiji.v8.config import V7_OPTION_KINDS, V7EvidenceContribution, V7SubjectState
from taiji.v8.elastic import (
    MatryoshkaLinear,
    bound_vec_v7,
    rand_tensor,
    scale_floor_norm_v7,
)

__all__ = [
    "V7CognitiveSubsystem",
]


@torch.no_grad()
def _expand_gru_weights(
    w_ih: nn.Parameter,
    w_hh: nn.Parameter,
    b_ih: nn.Parameter,
    b_hh: nn.Parameter,
    d_old: int,
    k_dim: int,
    *,
    ur_std: float = 0.02,
    gen: torch.Generator | None = None,
) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter]:
    dev, dt = w_ih.device, w_ih.dtype
    d_new = d_old + k_dim

    def _expand_3g_mat(mat: torch.Tensor) -> nn.Parameter:
        out = torch.zeros(3 * d_new, d_new, device=dev, dtype=dt)
        for gate_idx in range(3):
            old_row0 = gate_idx * d_old
            new_row0 = gate_idx * d_new
            gate_mat = mat[old_row0 : old_row0 + d_old, :d_old]
            out[new_row0 : new_row0 + d_old, :d_old].copy_(gate_mat)
            out[new_row0 : new_row0 + d_old, d_old:].copy_(
                rand_tensor((d_old, k_dim), std=ur_std, gen=gen, device=dev, dtype=dt)
            )
        return nn.Parameter(out)

    def _expand_3g_bias(vec: torch.Tensor) -> nn.Parameter:
        out = torch.zeros(3 * d_new, device=dev, dtype=dt)
        for gate_idx in range(3):
            old_row0 = gate_idx * d_old
            new_row0 = gate_idx * d_new
            out[new_row0 : new_row0 + d_old].copy_(vec[old_row0 : old_row0 + d_old])
        return nn.Parameter(out)

    return (
        _expand_3g_mat(w_ih.detach()),
        _expand_3g_mat(w_hh.detach()),
        _expand_3g_bias(b_ih.detach()),
        _expand_3g_bias(b_hh.detach()),
    )


class V7CognitiveSubsystem(nn.Module):
    """Cognitive organs in `d_cog` + lightweight Matryoshka bus bridge ports (`d_model <-> d_cog`)."""

    def __init__(
        self,
        *,
        n_groups: int,
        d_model: int,
        d_cog: int,
        n_evidence_heads: int,
        mem_k: int,
        mem_v: int,
        p_drives: int,
        n_options: int,
        n_obj_slots: int,
        n_world_heads: int,
        deltas: Sequence[float],
        lambda_min: float = 1e-2,
        max_contributions: int = 2048,
        max_support_sets: int = 4,
        max_weight_mass: float = 1e4,
        world_time_unit_s: float = 1.0,
        risk_horizon_s: float = 10.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.d_model = int(d_model)
        self.d_cog = int(d_cog)
        self.d_cog_ref = float(self.d_cog)
        self.mem_k = int(mem_k)
        self.mem_v = int(mem_v)
        self.p_drives = int(p_drives)
        self.n_options = int(n_options)
        self.n_obj_slots = int(n_obj_slots)
        self.n_world_heads = int(n_world_heads)
        self.deltas: tuple[float, ...] = tuple(float(v) for v in deltas)
        self.lambda_min = float(lambda_min)
        self.max_contributions = int(max_contributions)
        self.max_support_sets = int(max_support_sets)
        self.max_weight_mass = float(max_weight_mass)
        self.world_time_unit_s = float(world_time_unit_s)
        self.risk_horizon_s = float(risk_horizon_s)

        dm = self.d_model
        dc = self.d_cog
        s_c = 1.0 / math.sqrt(max(1, dc))

        # Matryoshka Bus <-> Cognitive Bridge Ports
        self.e_down = MatryoshkaLinear(dm, dc, bias=False, dtype=dtype)
        self.mem_up = MatryoshkaLinear(dc, dm, bias=False, zero_init=True, dtype=dtype)
        self.work_up = MatryoshkaLinear(dc, dm, bias=False, zero_init=True, dtype=dtype)
        self.obj_up = MatryoshkaLinear(dc, dm, bias=False, zero_init=True, dtype=dtype)
        self.world_up = MatryoshkaLinear(dc, dm, bias=False, zero_init=False, dtype=dtype)

        # Iterative Object Binder in `d_cog`
        self.obj_slot_init = nn.Parameter(torch.randn(self.n_obj_slots, dc, dtype=dtype) * s_c)
        self.obj_q = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.obj_k = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.obj_v = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.obj_w_ih = nn.Parameter(torch.empty(3 * dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.obj_w_hh = nn.Parameter(torch.empty(3 * dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.obj_b_ih = nn.Parameter(torch.zeros(3 * dc, dtype=dtype))
        self.obj_b_hh = nn.Parameter(torch.zeros(3 * dc, dtype=dtype))
        self.obj_rel_q = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.obj_rel_out = MatryoshkaLinear(dc, dc, bias=False, zero_init=True, dtype=dtype)

        # Revocable Ridge-Regression Evidence Memory M_E in `d_cog`
        self.phi_enc = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.K_heads = nn.ModuleList(
            [nn.Linear(dc, self.mem_k, bias=False, dtype=dtype) for _ in range(n_evidence_heads)]
        )
        self.V_heads = nn.ModuleList(
            [nn.Linear(dc, self.mem_v, bias=False, dtype=dtype) for _ in range(n_evidence_heads)]
        )
        self.Q_heads = nn.ModuleList(
            [nn.Linear(dc, self.mem_k, bias=False, dtype=dtype) for _ in range(n_evidence_heads)]
        )
        self.write_heads = nn.ModuleList(
            [nn.Linear(dc, 1, dtype=dtype) for _ in range(n_evidence_heads)]
        )
        self.lambdas = nn.Parameter(torch.full((n_evidence_heads,), 0.25, dtype=dtype))
        self.r_e_out = MatryoshkaLinear(n_evidence_heads * self.mem_v, dc, bias=True, dtype=dtype)

        # WorkStep working memory organ in `d_cog` (per-group GRU + attention readout)
        G = self.n_groups
        self.work_init = nn.Parameter(torch.empty(G, dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_init_b = nn.Parameter(torch.zeros(G, dc, dtype=dtype))
        self.work_port_h = nn.Parameter(torch.empty(G, dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_port_u = nn.Parameter(torch.empty(G, dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_port_g = nn.Parameter(torch.empty(G, dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_port_re = nn.Parameter(torch.empty(G, dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_w_ih = nn.Parameter(torch.empty(G, 3 * dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_w_hh = nn.Parameter(torch.empty(G, 3 * dc, dc, dtype=dtype).uniform_(-s_c, s_c))
        self.work_b_ih = nn.Parameter(torch.zeros(G, 3 * dc, dtype=dtype))
        self.work_b_hh = nn.Parameter(torch.zeros(G, 3 * dc, dtype=dtype))
        self.work_rq_h = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.work_rq_g = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.work_rv = MatryoshkaLinear(dc, 1, bias=False, dtype=dtype)

        # Conditioned Option Policy in `d_cog` (with active_compute_ratio self-awareness)
        self.opt_enc_h = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.opt_enc_w = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.opt_enc_drv = MatryoshkaLinear(self.p_drives, dc, bias=False, dtype=dtype)
        self.opt_enc_scl = nn.Linear(4, dc, bias=False, dtype=dtype)
        self.opt_emb = nn.Embedding(self.n_options, dc, dtype=dtype)
        self.opt_P = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.opt_head_s = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.opt_head_e = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.opt_head_ep = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.opt_head_meta = nn.Linear(2, dc, bias=False, dtype=dtype)
        self.opt_head_out = nn.Linear(dc, 3, dtype=dtype)
        self.value_head = nn.Linear(dc, 1, dtype=dtype)
        self.term_head_s = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.term_head_e = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.term_head_out = nn.Linear(dc, 1, dtype=dtype)
        self.arg_disc_s = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.arg_disc_e = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.arg_disc_out = nn.Linear(dc, 4, dtype=dtype)
        self.arg_cont_s = MatryoshkaLinear(dc, dc, bias=True, dtype=dtype)
        self.arg_cont_e = MatryoshkaLinear(dc, dc, bias=False, dtype=dtype)
        self.arg_cont_out = nn.Linear(dc, 2, dtype=dtype)

        # Ensemble World Predictor in `d_cog`
        self.world_in_h = nn.ModuleList(
            [MatryoshkaLinear(dc, dc, bias=True, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_in_g = nn.ModuleList(
            [MatryoshkaLinear(dc, dc, bias=False, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_in_a = nn.ModuleList(
            [MatryoshkaLinear(dc, dc, bias=False, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_in_dt = nn.ModuleList(
            [nn.Linear(1, dc, bias=False, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_out_mean = nn.ModuleList(
            [MatryoshkaLinear(dc, dc, bias=True, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_out_logvar = nn.ModuleList(
            [MatryoshkaLinear(dc, dc, bias=True, dtype=dtype) for _ in range(self.n_world_heads)]
        )
        self.world_out_meta = nn.ModuleList(
            [nn.Linear(dc, 3, dtype=dtype) for _ in range(self.n_world_heads)]
        )

    def bus_to_cog(self, vec: torch.Tensor) -> torch.Tensor:
        """Project a bus vector `(..., d_a)` cleanly into `d_cog` via `e_down`."""
        return cast(torch.Tensor, self.e_down(vec, in_dim=int(vec.shape[-1])))

    def encoder_param_digest(self) -> str:
        """Hash active evidence encoder params; invariant to zero-col `bus_dim` expansion."""
        h = hashlib.sha256()
        # Hash active non-zero columns of e_down so appending zero cols on bus growth changes NOTHING
        ew = self.e_down.weight.detach().cpu().float()
        col_mask = ew.abs().sum(dim=0) > 0.0
        h.update(b"e_down.active")
        h.update(ew[:, col_mask].numpy().tobytes())
        if self.e_down.bias is not None:
            h.update(self.e_down.bias.detach().cpu().float().numpy().tobytes())
        for prefix in (
            "phi_enc.",
            "K_heads.",
            "V_heads.",
            "Q_heads.",
            "write_heads.",
            "r_e_out.",
            "lambdas",
        ):
            for name, p in sorted(self.named_parameters()):
                if name.startswith(prefix):
                    h.update(name.encode())
                    h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()[:16]

    # =========================================================================
    # Object Binding & Relations in `d_cog`
    # =========================================================================
    def bind_objects(
        self,
        slots: torch.Tensor | None,
        entity_obs: torch.Tensor,
        *,
        n_iters: int = 2,
        obs_is_cog: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        S = self.obj_slot_init if slots is None else slots
        if entity_obs.numel() == 0 or entity_obs.shape[0] == 0:
            uniform = torch.full(
                (self.n_obj_slots, 1),
                1.0 / max(1, self.n_obj_slots),
                device=S.device,
                dtype=S.dtype,
            )
            return S, {
                "slot_probs": uniform,
                "identity_entropy_norm": 1.0,
                "identity_uncertain": True,
                "max_assignment_prob": 1.0 / max(1, self.n_obj_slots),
            }
        obs_c = entity_obs if obs_is_cog else self.bus_to_cog(entity_obs)
        K = self.obj_k(obs_c)
        V = self.obj_v(obs_c)
        next_slots = S
        slot_probs = torch.empty((self.n_obj_slots, obs_c.shape[0]), device=S.device, dtype=S.dtype)
        attn_scale = 1.0 / math.sqrt(self.d_cog_ref)
        for _ in range(max(1, int(n_iters))):
            Q = self.obj_q(next_slots)
            slot_probs = F.softmax((Q @ K.T) * attn_scale, dim=0)
            denom = slot_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            updates = (slot_probs @ V) / denom
            next_slots = torch._VF.gru_cell(
                updates, next_slots, self.obj_w_ih, self.obj_w_hh, self.obj_b_ih, self.obj_b_hh
            )
        ent = -(slot_probs * slot_probs.clamp(min=1e-9).log()).sum(dim=0).mean()
        norm_ent = float(ent.item()) / math.log(max(2, self.n_obj_slots))
        max_prob = float(slot_probs.max(dim=0).values.mean().item())
        return next_slots, {
            "slot_probs": slot_probs,
            "identity_entropy_norm": norm_ent,
            "identity_uncertain": norm_ent > 0.85,
            "max_assignment_prob": max_prob,
        }

    def read_object_relations(
        self, slots: torch.Tensor, query: torch.Tensor, *, query_is_cog: bool = False
    ) -> torch.Tensor:
        q_c = query if query_is_cog else self.bus_to_cog(query)
        q = self.obj_rel_q(q_c)
        w = F.softmax((slots @ q) / math.sqrt(self.d_cog_ref), dim=0)
        pooled = (w.unsqueeze(-1) * slots).sum(dim=0)
        return cast(torch.Tensor, self.obj_rel_out(pooled))

    # =========================================================================
    # Revocable Ridge-Regression Evidence Memory M_E (with dormant head skip)
    # =========================================================================
    def encode_record(
        self,
        raw_vec: torch.Tensor,
        *,
        value_vec: torch.Tensor | None = None,
        head_active_mask: Sequence[bool] | None = None,
        raw_is_cog: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        z_in = raw_vec if raw_is_cog else self.bus_to_cog(raw_vec)
        phi_k = torch.tanh(self.phi_enc(scale_floor_norm_v7(z_in, d_ref=self.d_cog_ref)))
        if value_vec is None:
            phi_v = phi_k
        else:
            v_in = value_vec if raw_is_cog else self.bus_to_cog(value_vec)
            phi_v = torch.tanh(self.phi_enc(scale_floor_norm_v7(v_in, d_ref=self.d_cog_ref)))
        dev, dt = z_in.device, z_in.dtype
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        ws: list[torch.Tensor] = []
        for j in range(len(self.K_heads)):
            is_act = (
                True
                if head_active_mask is None or j >= len(head_active_mask)
                else bool(head_active_mask[j])
            )
            if not is_act:
                ks.append(torch.zeros(self.mem_k, device=dev, dtype=dt))
                vs.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
                ws.append(torch.zeros((), device=dev, dtype=dt))
                continue
            ks.append(bound_vec_v7(self.K_heads[j](phi_k)))
            vs.append(self.V_heads[j](phi_v))
            ws.append(F.softplus(self.write_heads[j](phi_k)).squeeze(-1) + 1e-4)
        return ks, vs, ws

    def solve_F(
        self, A_j: torch.Tensor, B_j: torch.Tensor, head_idx: int, *, scale: float = 1.0
    ) -> torch.Tensor:
        lam = self.lambda_min + F.softplus(self.lambdas[head_idx])
        k = A_j.shape[0]
        eye = torch.eye(k, device=A_j.device, dtype=torch.float32)
        mat = A_j.float() + (lam.float() * float(scale)) * eye
        rhs = B_j.float()
        try:
            chol = torch.linalg.cholesky(mat)
            out = torch.cholesky_solve(rhs, chol)
        except RuntimeError:
            out = torch.linalg.solve(mat + 1e-4 * eye, rhs)
        return out.to(dtype=B_j.dtype)

    def _ensure_scope_buckets_(self, state: V7SubjectState, scope: str) -> None:
        if scope not in state.A_by_scope:
            dev, dt = self.lambdas.device, self.lambdas.dtype
            n_ev = len(self.K_heads)
            state.A_by_scope[scope] = [
                torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt) for _ in range(n_ev)
            ]
            state.B_by_scope[scope] = [
                torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt) for _ in range(n_ev)
            ]

    def _apply_ridge_mass_scaling_(self, state: V7SubjectState, head_idx: int) -> bool:
        if head_idx >= len(state.A):
            return False
        trace_val = float(torch.trace(state.A[head_idx]).detach().item())
        if trace_val <= self.max_weight_mass or self.max_weight_mass <= 0.0:
            return False
        alpha = self.max_weight_mass / trace_val
        lam_j = self.lambda_min + F.softplus(self.lambdas[head_idx])
        state.A[head_idx], state.B[head_idx], _ = scale_ridge_stats(
            state.A[head_idx], state.B[head_idx], lam_j, alpha
        )
        for sc in state.A_by_scope:
            if head_idx < len(state.A_by_scope[sc]):
                state.A_by_scope[sc][head_idx], state.B_by_scope[sc][head_idx], _ = (
                    scale_ridge_stats(
                        state.A_by_scope[sc][head_idx],
                        state.B_by_scope[sc][head_idx],
                        lam_j,
                        alpha,
                    )
                )
        while len(state.ridge_scales) <= head_idx:
            state.ridge_scales.append(1.0)
        state.ridge_scales[head_idx] *= alpha
        return True

    def _enforce_contribution_budget_(self, state: V7SubjectState) -> int:
        if self.max_contributions <= 0:
            return 0
        evicted = 0
        while len(state.contributions) > self.max_contributions:
            state.contributions.pop(0)
            evicted += 1
        if evicted > 0:
            state.evicted_contribution_count += evicted
            state.exact_revocation_guaranteed = False
            state.exact_revocation_horizon_seq = max(
                state.exact_revocation_horizon_seq, state.event_seq
            )
        return evicted

    def _subtract_contribution_(self, state: V7SubjectState, c: V7EvidenceContribution) -> None:
        if not c.active or c.head_id >= len(state.A):
            return
        self._ensure_scope_buckets_(state, c.access_scope)
        if not c.head_dormant and c.w > 0.0:
            dt_i = max(0.0, state.t_env - c.t_i)
            sc_j = state.ridge_scales[c.head_id] if c.head_id < len(state.ridge_scales) else 1.0
            w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
            kk = torch.outer(c.k, c.k)
            kv = torch.outer(c.k, c.v)
            state.A[c.head_id] = state.A[c.head_id] - w_now * kk
            state.B[c.head_id] = state.B[c.head_id] - w_now * kv
            if c.access_scope in state.A_by_scope and c.head_id < len(
                state.A_by_scope[c.access_scope]
            ):
                state.A_by_scope[c.access_scope][c.head_id] = (
                    state.A_by_scope[c.access_scope][c.head_id] - w_now * kk
                )
                state.B_by_scope[c.access_scope][c.head_id] = (
                    state.B_by_scope[c.access_scope][c.head_id] - w_now * kv
                )
        c.active = False

    def rebuild_evidence_stats_(self, state: V7SubjectState) -> None:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        n_heads = len(self.K_heads)
        state.A = [
            torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt) for _ in range(n_heads)
        ]
        state.B = [
            torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt) for _ in range(n_heads)
        ]
        state.A_by_scope = {}
        state.B_by_scope = {}
        state.ridge_scales = [1.0 for _ in range(n_heads)]
        self._ensure_scope_buckets_(state, "public")
        for c in state.contributions:
            if not c.active or c.head_dormant or c.enc_rev != state.enc_rev or c.head_id >= n_heads:
                continue
            self._ensure_scope_buckets_(state, c.access_scope)
            dt_i = max(0.0, state.t_env - c.t_i)
            w_now = c.w * math.exp(-self.deltas[c.head_id] * dt_i)
            kk = torch.outer(c.k, c.k)
            kv = torch.outer(c.k, c.v)
            state.A[c.head_id] = state.A[c.head_id] + w_now * kk
            state.B[c.head_id] = state.B[c.head_id] + w_now * kv
            state.A_by_scope[c.access_scope][c.head_id] = (
                state.A_by_scope[c.access_scope][c.head_id] + w_now * kk
            )
            state.B_by_scope[c.access_scope][c.head_id] = (
                state.B_by_scope[c.access_scope][c.head_id] + w_now * kv
            )
        for j in range(n_heads):
            self._apply_ridge_mass_scaling_(state, j)

    def wake_dormant_contributions_(
        self, state: V7SubjectState, eff_ev_gates: Sequence[float]
    ) -> int:
        """Lazily encode deferred contributions for any evidence head whose gate is now > 0."""
        woken = 0
        dev, dt = self.lambdas.device, self.lambdas.dtype
        for c in state.contributions:
            if not c.active or not c.head_dormant:
                continue
            if c.head_id >= len(eff_ev_gates) or float(eff_ev_gates[c.head_id]) <= 0.0:
                continue
            if c.raw_vec is None:
                continue
            head_mask = [idx == c.head_id for idx in range(len(self.K_heads))]
            val_on_dev = None if c.value_vec is None else c.value_vec.to(device=dev, dtype=dt)
            ks, vs, ws = self.encode_record(
                c.raw_vec.to(device=dev, dtype=dt),
                value_vec=val_on_dev,
                head_active_mask=head_mask,
            )
            c.k = ks[c.head_id].detach()
            c.v = vs[c.head_id].detach()
            c.w = float(max(0.0, c.w) if c.w > 0.0 else ws[c.head_id].detach().item())
            c.head_dormant = False
            c.enc_rev = state.enc_rev
            woken += 1
        if woken > 0:
            self.rebuild_evidence_stats_(state)
        return woken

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
        eff_ev_gates: Sequence[float] | None = None,
    ) -> tuple[V7SubjectState, dict[str, Any]]:
        nxt = state.clone_detached()
        dev, dt = self.lambdas.device, self.lambdas.dtype

        if action in ("add", "fact_update", "supersede"):
            eff_scope = access_scope or "public"
            eff_source_kind = source_kind or "external_observation"
            eff_supersede = supersedes_record_id
            if action == "supersede" and not eff_supersede and record_id:
                eff_supersede = record_id
            key = (str(record_id), int(revision))
            if action == "add" and record_id and key in nxt.seen_event_keys:
                return nxt, {"op": action, "deduplicated": True, "record_id": record_id}
            if action == "add" and record_id and not eff_supersede and record_id in nxt.revoked_ids:
                return nxt, {"op": action, "skipped": True, "reason": "previously_revoked"}

            superseded_count = 0
            if eff_supersede:
                for c in nxt.contributions:
                    if c.active and c.record_id == eff_supersede:
                        self._subtract_contribution_(nxt, c)
                        c.superseded_by = str(record_id or eff_supersede)
                        superseded_count += 1
            if action == "supersede" and raw_vec is None:
                return nxt, {
                    "op": "supersede",
                    "superseded_contributions": superseded_count,
                    "record_id": record_id,
                }
            if raw_vec is None:
                raise ValueError(f"`raw_vec` is required for evidence `{action}`.")

            origin = origin_source_id or record_id
            is_repost = eff_source_kind in ("self_summary", "history_replay") or any(
                c.active and c.origin_source_id == origin and c.record_id != record_id
                for c in nxt.contributions
                if c.w > 0.0 or c.head_dormant
            )
            if record_id:
                nxt.seen_event_keys.add(key)
            self._ensure_scope_buckets_(nxt, str(eff_scope))
            raw_on_dev = raw_vec.to(device=dev, dtype=dt)
            raw_det = raw_on_dev.detach().clone()
            raw_bytes_copy = None if raw_bytes is None else bytes(raw_bytes)
            val_on_dev = None if value_vec is None else value_vec.to(device=dev, dtype=dt)
            val_det = None if val_on_dev is None else val_on_dev.detach().clone()
            val_bytes_copy = None if value_bytes is None else bytes(value_bytes)

            active_mask = [
                (eff_ev_gates is None or j >= len(eff_ev_gates) or float(eff_ev_gates[j]) > 0.0)
                for j in range(len(self.K_heads))
            ]
            ks, vs, ws = self.encode_record(
                raw_on_dev, value_vec=val_on_dev, head_active_mask=active_mask
            )
            eff_conf = 0.0 if is_repost else max(0.0, float(confidence))
            scaled_heads: list[int] = []
            skipped_dormant_heads: list[int] = []
            for j in range(len(self.K_heads)):
                if not active_mask[j]:
                    skipped_dormant_heads.append(j)
                    nxt.contributions.append(
                        V7EvidenceContribution(
                            record_id=str(record_id),
                            revision=int(revision),
                            source_kind=str(eff_source_kind),
                            enc_rev=nxt.enc_rev,
                            head_id=j,
                            k=ks[j].detach(),
                            v=vs[j].detach(),
                            w=float(eff_conf),
                            t_i=nxt.t_env,
                            dependencies=tuple(dependencies),
                            active=True,
                            access_scope=str(eff_scope),
                            origin_source_id=str(origin),
                            raw_vec=raw_det,
                            raw_bytes=raw_bytes_copy,
                            value_vec=val_det,
                            value_bytes=val_bytes_copy,
                            head_dormant=True,
                        )
                    )
                    continue
                sc_j = nxt.ridge_scales[j] if j < len(nxt.ridge_scales) else 1.0
                w_j = float(eff_conf * ws[j].detach().item())
                kd, vd = ks[j].detach(), vs[j].detach()
                kk = torch.outer(kd, kd)
                kv = torch.outer(kd, vd)
                nxt.A[j] = nxt.A[j] + (w_j * sc_j) * kk
                nxt.B[j] = nxt.B[j] + (w_j * sc_j) * kv
                nxt.A_by_scope[eff_scope][j] = nxt.A_by_scope[eff_scope][j] + (w_j * sc_j) * kk
                nxt.B_by_scope[eff_scope][j] = nxt.B_by_scope[eff_scope][j] + (w_j * sc_j) * kv
                nxt.contributions.append(
                    V7EvidenceContribution(
                        record_id=str(record_id),
                        revision=int(revision),
                        source_kind=str(eff_source_kind),
                        enc_rev=nxt.enc_rev,
                        head_id=j,
                        k=kd,
                        v=vd,
                        w=w_j,
                        t_i=nxt.t_env,
                        dependencies=tuple(dependencies),
                        active=True,
                        access_scope=str(eff_scope),
                        origin_source_id=str(origin),
                        raw_vec=raw_det,
                        raw_bytes=raw_bytes_copy,
                        value_vec=val_det,
                        value_bytes=val_bytes_copy,
                        head_dormant=False,
                    )
                )
                if self._apply_ridge_mass_scaling_(nxt, j):
                    scaled_heads.append(j)
            evicted = self._enforce_contribution_budget_(nxt)
            return nxt, {
                "op": action,
                "deduplicated": False,
                "repost_suppressed": is_repost,
                "superseded_contributions": superseded_count,
                "scaled_heads": scaled_heads,
                "skipped_dormant_heads": skipped_dormant_heads,
                "evicted": evicted,
                "evicted_contributions": evicted,
                "record_id": record_id,
                "revision": int(revision),
            }

        if action in ("revoke", "delete"):
            seed_ids: set[str] = {record_id} if record_id else set()
            has_id_or_kind = bool(source_kind) or bool(record_id)
            for c in nxt.contributions:
                match_id_kind = (bool(source_kind) and c.source_kind == source_kind) or (
                    bool(record_id) and (c.record_id == record_id or record_id in c.dependencies)
                )
                match_scope = bool(access_scope) and c.access_scope == access_scope
                matched = (
                    (match_id_kind and (match_scope if access_scope else True))
                    if has_id_or_kind
                    else match_scope
                )
                if matched:
                    seed_ids.add(c.record_id)
            target_set = set(seed_ids)
            changed = True
            while changed:
                changed = False
                for c in nxt.contributions:
                    if (
                        c.active
                        and c.record_id not in target_set
                        and any(dep in target_set for dep in c.dependencies)
                    ):
                        target_set.add(c.record_id)
                        changed = True

            revoked_count = 0
            deleted_keys: set[tuple[str, int]] = set()
            deleted_records: set[str] = set()
            remaining_contribs: list[V7EvidenceContribution] = []
            for c in nxt.contributions:
                match_id_kind = (bool(source_kind) and c.source_kind == source_kind) or (
                    bool(target_set)
                    and (
                        c.record_id in target_set
                        or any(dep in target_set for dep in c.dependencies)
                    )
                )
                match_scope = bool(access_scope) and c.access_scope == access_scope
                matched = (
                    (
                        match_id_kind
                        and (
                            match_scope if access_scope and c.record_id not in target_set else True
                        )
                    )
                    if has_id_or_kind
                    else match_scope
                )
                if c.record_id in target_set and not (
                    access_scope and not has_id_or_kind and c.access_scope != access_scope
                ):
                    matched = True
                if matched:
                    if c.active:
                        self._subtract_contribution_(nxt, c)
                        revoked_count += 1
                    if action == "delete":
                        c.k.zero_()
                        c.v.zero_()
                        if c.raw_vec is not None:
                            c.raw_vec.zero_()
                        c.raw_bytes = None
                        if c.value_vec is not None:
                            c.value_vec.zero_()
                        c.value_bytes = None
                        deleted_keys.add((c.record_id, c.revision))
                        deleted_records.add(c.record_id)
                        continue
                remaining_contribs.append(c)
            nxt.contributions = remaining_contribs
            nxt.revoked_ids.update(target_set)
            if action == "delete":
                nxt.seen_event_keys.difference_update(deleted_keys)
                for dr in sorted(deleted_records):
                    if dr not in nxt.param_unlearning_required:
                        nxt.param_unlearning_required.append(dr)

            kept_wb, keep_src, keep_sc = [], [], []
            padded_scopes = list(nxt.work_buffer_scopes) + [()] * max(
                0, len(nxt.work_buffer) - len(nxt.work_buffer_scopes)
            )
            padded_sources = list(nxt.work_buffer_sources) + [()] * max(
                0, len(nxt.work_buffer) - len(nxt.work_buffer_sources)
            )
            for vec, srcs, scs in zip(
                nxt.work_buffer,
                padded_sources[: len(nxt.work_buffer)],
                padded_scopes[: len(nxt.work_buffer)],
                strict=True,
            ):
                src_tuple = (srcs,) if isinstance(srcs, str) else tuple(srcs)
                sc_tuple = (scs,) if isinstance(scs, str) else tuple(scs)
                if (
                    (source_kind and source_kind in src_tuple)
                    or any(t in src_tuple for t in target_set)
                    or (
                        access_scope
                        and not source_kind
                        and not record_id
                        and access_scope in sc_tuple
                    )
                ):
                    continue
                kept_wb.append(vec)
                keep_src.append(src_tuple)
                keep_sc.append(sc_tuple)
            nxt.work_buffer = kept_wb
            nxt.work_buffer_sources = keep_src
            nxt.work_buffer_scopes = keep_sc

            rebuilt = False
            for j in range(len(self.K_heads)):
                sc_j = nxt.ridge_scales[j] if j < len(nxt.ridge_scales) else 1.0
                try:
                    self.solve_F(nxt.A[j], nxt.B[j], j, scale=sc_j)
                except RuntimeError:
                    self.rebuild_evidence_stats_(nxt)
                    rebuilt = True
                    break
            return nxt, {
                "op": action,
                "revoked_records": sorted(target_set),
                "removed": revoked_count,
                "revoked_contributions": revoked_count,
                "rebuilt": rebuilt,
                "exact_revocation_guaranteed": nxt.exact_revocation_guaranteed,
            }

        if action == "reweight":
            if new_weight is None and not (source_kind or record_id):
                raise ValueError(
                    "`new_weight` or target record/source_kind required for `reweight`."
                )
            reweighted = 0
            for c in nxt.contributions:
                if (
                    c.active
                    and not c.head_dormant
                    and (
                        (record_id and c.record_id == record_id)
                        or (source_kind and c.source_kind == source_kind)
                    )
                ):
                    self._ensure_scope_buckets_(nxt, c.access_scope)
                    dt_i = max(0.0, nxt.t_env - c.t_i)
                    sc_j = nxt.ridge_scales[c.head_id] if c.head_id < len(nxt.ridge_scales) else 1.0
                    target_w = (
                        float(new_weight)
                        if new_weight is not None
                        else max(0.0, c.w * float(new_weight_scale))
                    )
                    delta_w = (target_w - c.w) * math.exp(-self.deltas[c.head_id] * dt_i) * sc_j
                    kk = torch.outer(c.k, c.k)
                    kv = torch.outer(c.k, c.v)
                    nxt.A[c.head_id] = nxt.A[c.head_id] + delta_w * kk
                    nxt.B[c.head_id] = nxt.B[c.head_id] + delta_w * kv
                    nxt.A_by_scope[c.access_scope][c.head_id] = (
                        nxt.A_by_scope[c.access_scope][c.head_id] + delta_w * kk
                    )
                    nxt.B_by_scope[c.access_scope][c.head_id] = (
                        nxt.B_by_scope[c.access_scope][c.head_id] + delta_w * kv
                    )
                    c.w = float(target_w)
                    reweighted += 1
            return nxt, {"op": "reweight", "reweighted_contributions": reweighted}

        raise ValueError(f"Unknown evidence action: {action}")

    def read_evidence(
        self,
        state: V7SubjectState,
        query: torch.Tensor,
        *,
        allowed_scopes: set[str] | None = None,
        eff_ev_gates: Sequence[float | torch.Tensor] | None = None,
        query_is_cog: bool = False,
    ) -> torch.Tensor:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        q_c = query if query_is_cog else self.bus_to_cog(query)
        reads: list[torch.Tensor] = []
        any_evidence = False
        has_scope_buckets = len(state.A_by_scope) > 0
        for j in range(len(self.K_heads)):
            head_g: float | torch.Tensor = (
                1.0 if eff_ev_gates is None or j >= len(eff_ev_gates) else eff_ev_gates[j]
            )
            if not isinstance(head_g, torch.Tensor) and float(head_g) <= 0.0:
                reads.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
                continue
            sc_j = state.ridge_scales[j] if j < len(state.ridge_scales) else 1.0
            if allowed_scopes is None:
                A_j = (
                    state.A[j]
                    if j < len(state.A)
                    else torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt)
                )
                B_j = (
                    state.B[j]
                    if j < len(state.B)
                    else torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt)
                )
            elif has_scope_buckets:
                A_j = torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt)
                B_j = torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt)
                for sc in allowed_scopes:
                    if sc in state.A_by_scope and j < len(state.A_by_scope[sc]):
                        A_j = A_j + state.A_by_scope[sc][j]
                        B_j = B_j + state.B_by_scope[sc][j]
            else:
                A_j = torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt)
                B_j = torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if (
                        c.active
                        and not c.head_dormant
                        and c.head_id == j
                        and c.enc_rev == state.enc_rev
                        and c.access_scope in allowed_scopes
                    ):
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i) * sc_j
                        A_j = A_j + w_now * torch.outer(c.k, c.k)
                        B_j = B_j + w_now * torch.outer(c.k, c.v)
            if B_j.requires_grad or float(B_j.abs().sum().item()) > 0.0:
                any_evidence = True
                F_j = self.solve_F(A_j, B_j, j, scale=sc_j)
                q_j = bound_vec_v7(self.Q_heads[j](q_c))
                r_j = F_j.T @ q_j
                if isinstance(head_g, torch.Tensor) or float(head_g) != 1.0:
                    r_j = r_j * head_g
                reads.append(r_j)
            else:
                reads.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
        if not any_evidence:
            return torch.zeros(self.d_cog, device=dev, dtype=dt)
        return cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))

    def differentiable_evidence_read(
        self,
        raw_vecs: Sequence[torch.Tensor],
        query: torch.Tensor,
        *,
        value_vecs: Sequence[torch.Tensor | None] | None = None,
        confidences: Sequence[float] | None = None,
        eff_ev_gates: Sequence[float | torch.Tensor] | None = None,
        raw_is_cog: bool = False,
        query_is_cog: bool = False,
    ) -> torch.Tensor:
        """Differentiable ridge-regression evidence solve & read without detaching `k/v/w`."""
        dev, dt = self.lambdas.device, self.lambdas.dtype
        if not raw_vecs:
            return torch.zeros(self.d_cog, device=dev, dtype=dt)
        n_heads = len(self.K_heads)
        q_c = query if query_is_cog else self.bus_to_cog(query)
        active_mask = [
            (
                True
                if eff_ev_gates is None or j >= len(eff_ev_gates)
                else (
                    True
                    if isinstance(eff_ev_gates[j], torch.Tensor)
                    else float(eff_ev_gates[j]) > 0.0
                )
            )
            for j in range(n_heads)
        ]
        A_list = [torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt) for _ in range(n_heads)]
        B_list = [torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt) for _ in range(n_heads)]
        for i, rv in enumerate(raw_vecs):
            conf_i = (
                1.0
                if confidences is None or i >= len(confidences)
                else max(0.0, float(confidences[i]))
            )
            if conf_i <= 0.0:
                continue
            val_i = (
                None
                if value_vecs is None or i >= len(value_vecs) or value_vecs[i] is None
                else cast(torch.Tensor, value_vecs[i]).to(device=dev, dtype=dt)
            )
            ks, vs, ws = self.encode_record(
                rv.to(device=dev, dtype=dt),
                value_vec=val_i,
                head_active_mask=active_mask,
                raw_is_cog=raw_is_cog,
            )
            for j in range(n_heads):
                if not active_mask[j]:
                    continue
                w_ij = ws[j] * conf_i
                A_list[j] = A_list[j] + w_ij * torch.outer(ks[j], ks[j])
                B_list[j] = B_list[j] + w_ij * torch.outer(ks[j], vs[j])

        reads: list[torch.Tensor] = []
        any_ev = False
        for j in range(n_heads):
            head_g: float | torch.Tensor = (
                1.0 if eff_ev_gates is None or j >= len(eff_ev_gates) else eff_ev_gates[j]
            )
            if not active_mask[j]:
                reads.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
                continue
            any_ev = True
            F_j = self.solve_F(A_list[j], B_list[j], j)
            q_j = bound_vec_v7(self.Q_heads[j](q_c))
            r_j = F_j.T @ q_j
            if isinstance(head_g, torch.Tensor) or float(head_g) != 1.0:
                r_j = r_j * head_g
            reads.append(r_j)
        if not any_ev:
            return torch.zeros(self.d_cog, device=dev, dtype=dt)
        return cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))

    def read_evidence_support_sets(
        self,
        state: V7SubjectState,
        query: torch.Tensor,
        support_sets: list[set[str]],
        *,
        allowed_scopes: set[str] | None = None,
        eff_ev_gates: Sequence[float | torch.Tensor] | None = None,
        query_is_cog: bool = False,
    ) -> list[dict[str, Any]]:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        q_c = query if query_is_cog else self.bus_to_cog(query)
        n_heads = len(self.K_heads)
        out: list[dict[str, Any]] = []
        for subset in support_sets[: self.max_support_sets]:
            reads: list[torch.Tensor] = []
            any_ev = False
            for j in range(n_heads):
                head_g: float | torch.Tensor = (
                    1.0 if eff_ev_gates is None or j >= len(eff_ev_gates) else eff_ev_gates[j]
                )
                if not isinstance(head_g, torch.Tensor) and float(head_g) <= 0.0:
                    reads.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
                    continue
                A_l = torch.zeros(self.mem_k, self.mem_k, device=dev, dtype=dt)
                B_l = torch.zeros(self.mem_k, self.mem_v, device=dev, dtype=dt)
                for c in state.contributions:
                    if (
                        c.active
                        and not c.head_dormant
                        and c.head_id == j
                        and c.enc_rev == state.enc_rev
                        and c.record_id in subset
                        and (allowed_scopes is None or c.access_scope in allowed_scopes)
                    ):
                        dt_i = max(0.0, state.t_env - c.t_i)
                        w_now = c.w * math.exp(-self.deltas[j] * dt_i)
                        A_l = A_l + w_now * torch.outer(c.k, c.k)
                        B_l = B_l + w_now * torch.outer(c.k, c.v)
                if float(B_l.abs().sum().item()) > 0.0:
                    any_ev = True
                    F_l = self.solve_F(A_l, B_l, j)
                    q_j = bound_vec_v7(self.Q_heads[j](q_c))
                    r_j = F_l.T @ q_j
                    if isinstance(head_g, torch.Tensor) or float(head_g) != 1.0:
                        r_j = r_j * head_g
                    reads.append(r_j)
                else:
                    reads.append(torch.zeros(self.mem_v, device=dev, dtype=dt))
            read_vec = (
                cast(torch.Tensor, self.r_e_out(torch.cat(reads, dim=-1)))
                if any_ev
                else torch.zeros(self.d_cog, device=dev, dtype=dt)
            )
            out.append({"support_record_ids": sorted(subset), "read_vec": read_vec})
        return out

    # =========================================================================
    # WorkStep & Work Readout in `d_cog`
    # =========================================================================
    def work_readout(
        self, w_list: Sequence[torch.Tensor], goal_cog: torch.Tensor | None = None
    ) -> torch.Tensor:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        if not w_list:
            return torch.zeros(self.d_cog, device=dev, dtype=dt)
        W = torch.stack(list(w_list), dim=0)
        g_c = goal_cog if goal_cog is not None else torch.zeros(self.d_cog, device=dev, dtype=dt)
        rq = self.work_rq_h(W) + self.work_rq_g(g_c).unsqueeze(0)
        w = F.softmax(self.work_rv(torch.tanh(rq)).squeeze(-1), dim=0)
        return cast(torch.Tensor, (w.unsqueeze(-1) * W).sum(dim=0))

    def step_work(
        self,
        h_list: Sequence[torch.Tensor],
        w_cur: Sequence[torch.Tensor],
        *,
        goal_cog: torch.Tensor,
        source_cog: torch.Tensor,
        r_e_cog: torch.Tensor,
        n_microsteps: int,
        reset_work: bool,
    ) -> list[torch.Tensor]:
        G = self.n_groups
        h_cog = torch.stack([self.bus_to_cog(h_list[gi]) for gi in range(G)], dim=0)  # (G, d_cog)
        if reset_work or len(w_cur) < G:
            w_mat = torch.tanh(
                torch.bmm(h_cog.unsqueeze(1), self.work_init).squeeze(1) + self.work_init_b
            )
        else:
            w_mat = torch.stack(list(w_cur[:G]), dim=0)
        g_gb = goal_cog.unsqueeze(0).expand(G, -1).unsqueeze(1)
        s_gb = source_cog.unsqueeze(0).expand(G, -1).unsqueeze(1)
        re_gb = r_e_cog.unsqueeze(0).expand(G, -1).unsqueeze(1)
        h_gb = h_cog.unsqueeze(1)
        static_in = (
            torch.bmm(h_gb, self.work_port_h)
            + torch.bmm(s_gb, self.work_port_u)
            + torch.bmm(g_gb, self.work_port_g)
            + torch.bmm(re_gb, self.work_port_re)
        ).squeeze(1)
        gi_all = (
            torch.bmm(static_in.unsqueeze(1), self.work_w_ih.transpose(1, 2)).squeeze(1)
            + self.work_b_ih
        )
        dc = self.d_cog
        ri, zi, ni = gi_all.split(dc, dim=-1)
        for _ in range(max(1, int(n_microsteps))):
            gh = (
                torch.bmm(w_mat.unsqueeze(1), self.work_w_hh.transpose(1, 2)).squeeze(1)
                + self.work_b_hh
            )
            rh, zh, nh = gh.split(dc, dim=-1)
            r = torch.sigmoid(ri + rh)
            z = torch.sigmoid(zi + zh)
            n = torch.tanh(ni + r * nh)
            w_mat = (1.0 - z) * n + z * w_mat
        return [w_mat[gi] for gi in range(G)]

    # =========================================================================
    # Conditioned Option Policy & World Predictor in `d_cog`
    # =========================================================================
    def op_option_step(
        self,
        state: V7SubjectState,
        h_agg_bus: torch.Tensor,
        *,
        drives: torch.Tensor,
        legal_mask: torch.Tensor,
        costs: torch.Tensor,
        deadlines: torch.Tensor,
        time_remaining: float = 1.0,
        uncertainty: float = 0.0,
        memory_pressure: float = 0.0,
        active_compute_ratio: float = 1.0,
        goal: torch.Tensor | None = None,
        allowed_scopes: set[str] | None = None,
        sample_action: bool = False,
        forced_option_idx: int | None = None,
        forced_arg_discrete_idx: int | None = None,
        forced_arg_cont_sample: torch.Tensor | float | None = None,
        fallback_mode: Literal["wait", "verify", "refuse"] = "wait",
        eff_ev_gates: Sequence[float | torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        g_c = (
            self.bus_to_cog(goal)
            if goal is not None
            else torch.zeros(self.d_cog, device=dev, dtype=dt)
        )
        h_c = self.bus_to_cog(h_agg_bus)
        if state.obj_slots is not None:
            h_c = h_c + self.read_object_relations(state.obj_slots, g_c, query_is_cog=True)
        mem_r = self.read_evidence(
            state, g_c, allowed_scopes=allowed_scopes, eff_ev_gates=eff_ev_gates, query_is_cog=True
        )
        h_c = h_c + mem_r
        w_c = self.work_readout(state.w_work, g_c)
        eff_unc = float(uncertainty) + (0.25 if state.last_identity_uncertain else 0.0)
        scalars = torch.tensor(
            [float(time_remaining), eff_unc, float(memory_pressure), float(active_compute_ratio)],
            device=dev,
            dtype=dt,
        )
        s = torch.tanh(
            self.opt_enc_h(h_c)
            + self.opt_enc_w(w_c)
            + self.opt_enc_drv(drives.to(device=dev, dtype=dt))
            + self.opt_enc_scl(scalars)
        )
        ps = self.opt_P(s)
        h_s = self.opt_head_s(s)
        t_s = self.term_head_s(s)
        logits, qs, risks, betas = [], [], [], []
        for idx in range(self.n_options):
            e_o = self.opt_emb(torch.tensor(idx, device=dev, dtype=torch.long))
            meta = torch.stack(
                [costs[idx].to(device=dev, dtype=dt), deadlines[idx].to(device=dev, dtype=dt)]
            )
            y_h = F.silu(
                h_s + self.opt_head_e(e_o) + self.opt_head_ep(e_o * ps) + self.opt_head_meta(meta)
            )
            out = self.opt_head_out(y_h)
            logits.append(out[0])
            qs.append(out[1])
            risks.append(out[2])
            betas.append(self.term_head_out(F.silu(t_s + self.term_head_e(e_o))).squeeze(-1))

        logit_vec = torch.stack(logits)
        q_vec = torch.stack(qs)
        risk_vec = torch.stack(risks)
        beta_term_all = torch.sigmoid(torch.stack(betas))
        val = self.value_head(s).squeeze(-1)

        all_illegal = not bool(legal_mask.any().item())
        if all_illegal:
            fb_kind = "verify" if fallback_mode == "verify" else "wait"
            chosen = V7_OPTION_KINDS.index(fb_kind)
            probs = torch.zeros_like(logit_vec)
            probs[chosen] = 1.0
        else:
            masked_logits = logit_vec.masked_fill(~legal_mask.to(device=dev), float("-inf"))
            probs = F.softmax(masked_logits, dim=-1)
            if forced_option_idx is not None and bool(legal_mask[forced_option_idx].item()):
                chosen = int(forced_option_idx)
            elif sample_action:
                chosen = int(torch.multinomial(probs.detach().clamp(min=1e-9), 1).item())
            else:
                chosen = int(torch.argmax(probs).item())

        beta_term = beta_term_all[chosen]
        e_chosen = self.opt_emb(torch.tensor(chosen, device=dev, dtype=torch.long))
        arg_disc_logits = self.arg_disc_out(F.silu(self.arg_disc_s(s) + self.arg_disc_e(e_chosen)))
        arg_disc_probs = F.softmax(arg_disc_logits, dim=-1)
        if forced_arg_discrete_idx is not None:
            arg_disc_idx = int(forced_arg_discrete_idx)
        elif sample_action and not all_illegal:
            arg_disc_idx = int(torch.multinomial(arg_disc_probs.detach().clamp(min=1e-9), 1).item())
        else:
            arg_disc_idx = int(torch.argmax(arg_disc_probs).item())

        arg_cont_raw = self.arg_cont_out(F.silu(self.arg_cont_s(s) + self.arg_cont_e(e_chosen)))
        cont_mu = arg_cont_raw[0]
        cont_std = F.softplus(arg_cont_raw[1]).clamp(min=1e-3, max=2.0)
        if forced_arg_cont_sample is not None:
            arg_cont_sample = torch.as_tensor(forced_arg_cont_sample, device=dev, dtype=dt).detach()
        elif sample_action and not all_illegal:
            arg_cont_sample = (cont_mu + torch.randn_like(cont_mu) * cont_std.detach()).detach()
        else:
            arg_cont_sample = cont_mu.detach()

        log_p_template = torch.log(probs[chosen].clamp(min=1e-9))
        log_p_disc = torch.log(arg_disc_probs[arg_disc_idx].clamp(min=1e-9))
        log_p_cont = -0.5 * (
            ((arg_cont_sample - cont_mu) / cont_std).pow(2)
            + 2.0 * torch.log(cont_std)
            + math.log(2.0 * math.pi)
        )
        joint_log_prob = log_p_template + log_p_disc + log_p_cont
        q_selected = q_vec[chosen]
        return {
            "probs": probs,
            "logits": logit_vec,
            "value": val,
            "beta_term": beta_term,
            "beta_term_all": beta_term_all,
            "q": q_vec,
            "q_selected": q_selected,
            "q_advantage": q_selected - val.detach(),
            "policy_expected_q": (probs * q_vec).sum(),
            "risk": risk_vec,
            "risk_probs": torch.sigmoid(risk_vec),
            "risk_horizon_s": torch.tensor(self.risk_horizon_s, device=dev, dtype=dt),
            "arg_discrete_idx": torch.tensor(arg_disc_idx, device=dev, dtype=torch.long),
            "arg_discrete_probs": arg_disc_probs,
            "arg_cont_raw_sample": arg_cont_sample,
            "arg_cont_budget": torch.sigmoid(arg_cont_sample),
            "log_p_template": log_p_template,
            "log_p_args": log_p_disc + log_p_cont,
            "joint_log_prob": joint_log_prob,
            "chosen_idx": torch.tensor(chosen, device=dev, dtype=torch.long),
            "all_illegal_fallback": torch.tensor(all_illegal, device=dev),
        }

    def predict_world(
        self,
        state: V7SubjectState,
        h_agg_bus: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
        dt: float,
        *,
        d_active: int,
        horizon_dt: float | None = None,
        time_unit_s: float | None = None,
        allowed_scopes: set[str] | None = None,
        eff_ev_gates: Sequence[float | torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        dev, w_dt = self.lambdas.device, self.lambdas.dtype
        g_c = self.bus_to_cog(goal)
        a_c = self.bus_to_cog(action)
        h_c = self.bus_to_cog(h_agg_bus)
        if state.obj_slots is not None:
            h_c = h_c + self.read_object_relations(state.obj_slots, g_c, query_is_cog=True)
        h_c = h_c + self.read_evidence(
            state, g_c, allowed_scopes=allowed_scopes, eff_ev_gates=eff_ev_gates, query_is_cog=True
        )

        h_dt = max(0.0, float(dt if horizon_dt is None else horizon_dt))
        unit_s = max(1e-6, float(self.world_time_unit_s if time_unit_s is None else time_unit_s))
        dt_feat = torch.tensor([math.log1p(h_dt / unit_s)], device=dev, dtype=w_dt)

        z_means, z_logvars, out_logits, log_durs = [], [], [], []
        for idx in range(len(self.world_in_h)):
            hidden = F.silu(
                cast(MatryoshkaLinear, self.world_in_h[idx])(h_c)
                + cast(MatryoshkaLinear, self.world_in_g[idx])(g_c)
                + cast(MatryoshkaLinear, self.world_in_a[idx])(a_c)
                + cast(nn.Linear, self.world_in_dt[idx])(dt_feat)
            )
            z_means.append(cast(MatryoshkaLinear, self.world_out_mean[idx])(hidden))
            z_logvars.append(
                cast(MatryoshkaLinear, self.world_out_logvar[idx])(hidden).clamp(-6.0, 4.0)
            )
            meta = cast(nn.Linear, self.world_out_meta[idx])(hidden)
            out_logits.append(meta[:2])
            log_durs.append(meta[2])

        z_stack = torch.stack(z_means, dim=0)
        z_lv_stack = torch.stack(z_logvars, dim=0)
        z_mean = z_stack.mean(dim=0)
        z_lv = z_lv_stack.mean(dim=0)
        log_dur = torch.stack(log_durs, dim=0).mean(dim=0)
        u_next_mean = self.world_up(z_mean, out_dim=d_active)
        if d_active < self.d_model:
            u_next_mean = F.pad(u_next_mean, (0, self.d_model - d_active))
        return {
            "z_next_mean": z_mean,
            "z_next_logvar": z_lv,
            "head_z_next_means": z_stack,
            "head_z_next_logvars": z_lv_stack,
            "u_next_mean": u_next_mean,
            "outcome_logits": torch.stack(out_logits, dim=0).mean(dim=0),
            "log_duration": log_dur,
            "pred_log1p_duration": log_dur,
            "pred_duration_s": torch.expm1(log_dur.clamp(-6.0, 10.0)).clamp(min=0.0) * unit_s,
            "horizon_dt": torch.tensor(h_dt, device=dev, dtype=w_dt),
            "epistemic_uncertainty": z_stack.var(dim=0, unbiased=False).mean(),
        }

    # =========================================================================
    # Bus & Cognitive Width Structural Growth / Excision
    # =========================================================================
    @torch.no_grad()
    def expand_bus_(self, k_dim: int, *, gen: torch.Generator | None = None) -> None:
        del gen
        k_dim = int(k_dim)
        if k_dim <= 0:
            return
        # Zero cols appended on `e_down` -> existing `d_cog` encoders & digest stay identical!
        self.e_down.expand_in_(k_dim, init_std=0.0)
        for up in (self.mem_up, self.work_up, self.obj_up, self.world_up):
            up.expand_out_(k_dim, zero_init=True)
        self.d_model += k_dim

    @torch.no_grad()
    def shrink_bus_(self, keep_idx: Sequence[int]) -> None:
        self.e_down.shrink_in_(keep_idx)
        for up in (self.mem_up, self.work_up, self.obj_up, self.world_up):
            up.shrink_out_(keep_idx)
        self.d_model = len(keep_idx)

    @torch.no_grad()
    def grow_cog_dim_neutral_(self, k_cog: int, *, seed: int = 53) -> dict[str, Any]:
        k_cog = int(k_cog)
        if k_cog <= 0:
            return {
                "op": "grow_cog_dim_neutral",
                "k_cog": 0,
                "before_d_cog": self.d_cog,
                "after_d_cog": self.d_cog,
            }
        dev, dt = self.lambdas.device, self.lambdas.dtype
        gen = torch.Generator(device=dev).manual_seed(seed)
        c_old = self.d_cog
        c_new = c_old + k_cog

        # Bridge ports (zero outputs on e_down, zero inputs on *_up preserve zero perturbation)
        self.e_down.expand_out_(k_cog, zero_init=True)
        for up in (self.mem_up, self.work_up, self.obj_up):
            up.expand_in_(k_cog, init_std=0.02, gen=gen)
        self.world_up.expand_in_(k_cog, init_std=0.02, gen=gen)

        # Object binder
        new_slots = torch.zeros(self.n_obj_slots, c_new, device=dev, dtype=dt)
        new_slots[:, :c_old].copy_(self.obj_slot_init.detach())
        self.obj_slot_init = nn.Parameter(new_slots)
        for lin in (self.obj_q, self.obj_k, self.obj_v, self.obj_rel_q, self.obj_rel_out):
            lin.expand_square_(k_cog, ur_std=0.02, gen=gen)
        self.obj_w_ih, self.obj_w_hh, self.obj_b_ih, self.obj_b_hh = _expand_gru_weights(
            self.obj_w_ih,
            self.obj_w_hh,
            self.obj_b_ih,
            self.obj_b_hh,
            c_old,
            k_cog,
            ur_std=0.02,
            gen=gen,
        )

        # Evidence memory
        self.phi_enc.expand_square_(k_cog, ur_std=0.02, gen=gen)
        for j in range(len(self.K_heads)):
            for attr, out_dim in (
                ("K_heads", self.mem_k),
                ("V_heads", self.mem_v),
                ("Q_heads", self.mem_k),
                ("write_heads", 1),
            ):
                mlist = cast(nn.ModuleList, getattr(self, attr))
                old_l = cast(nn.Linear, mlist[j])
                nl = nn.Linear(c_new, out_dim, bias=(old_l.bias is not None), dtype=dt).to(dev)
                nl.weight[:, :c_old].copy_(old_l.weight.detach())
                nl.weight[:, c_old:].copy_(
                    rand_tensor((out_dim, k_cog), std=0.02, gen=gen, device=dev, dtype=dt)
                )
                if old_l.bias is not None and nl.bias is not None:
                    nl.bias.copy_(old_l.bias.detach())
                mlist[j] = nl
        self.r_e_out.expand_out_(k_cog, zero_init=True)

        # WorkStep
        G = self.n_groups

        def _exp_g_sq(p: nn.Parameter, zero_ur: bool = False) -> nn.Parameter:
            out = torch.zeros(G, c_new, c_new, device=dev, dtype=dt)
            out[:, :c_old, :c_old].copy_(p.detach())
            if not zero_ur:
                out[:, c_old:, :c_old].copy_(
                    rand_tensor((G, k_cog, c_old), std=0.02, gen=gen, device=dev, dtype=dt)
                )
            return nn.Parameter(out)

        self.work_init = _exp_g_sq(self.work_init)
        b_out = torch.zeros(G, c_new, device=dev, dtype=dt)
        b_out[:, :c_old].copy_(self.work_init_b.detach())
        self.work_init_b = nn.Parameter(b_out)
        for attr in ("work_port_h", "work_port_u", "work_port_g", "work_port_re"):
            setattr(self, attr, _exp_g_sq(getattr(self, attr)))

        def _exp_g_gru(mat: nn.Parameter) -> nn.Parameter:
            out = torch.zeros(G, 3 * c_new, c_new, device=dev, dtype=dt)
            for gi in range(3):
                o0, n0 = gi * c_old, gi * c_new
                out[:, n0 : n0 + c_old, :c_old].copy_(mat[:, o0 : o0 + c_old, :c_old].detach())
                out[:, n0 : n0 + c_old, c_old:].copy_(
                    rand_tensor((G, c_old, k_cog), std=0.02, gen=gen, device=dev, dtype=dt)
                )
            return nn.Parameter(out)

        def _exp_g_grub(vec: nn.Parameter) -> nn.Parameter:
            out = torch.zeros(G, 3 * c_new, device=dev, dtype=dt)
            for gi in range(3):
                o0, n0 = gi * c_old, gi * c_new
                out[:, n0 : n0 + c_old].copy_(vec[:, o0 : o0 + c_old].detach())
            return nn.Parameter(out)

        self.work_w_ih = _exp_g_gru(self.work_w_ih)
        self.work_w_hh = _exp_g_gru(self.work_w_hh)
        self.work_b_ih = _exp_g_grub(self.work_b_ih)
        self.work_b_hh = _exp_g_grub(self.work_b_hh)
        self.work_rq_h.expand_square_(k_cog, ur_std=0.02, gen=gen)
        self.work_rq_g.expand_square_(k_cog, ur_std=0.02, gen=gen)
        self.work_rv.expand_in_(k_cog, init_std=0.0, gen=gen)

        # Option Policy
        for lin in (
            self.opt_enc_h,
            self.opt_enc_w,
            self.opt_P,
            self.opt_head_s,
            self.opt_head_e,
            self.opt_head_ep,
            self.term_head_s,
            self.term_head_e,
            self.arg_disc_s,
            self.arg_disc_e,
            self.arg_cont_s,
            self.arg_cont_e,
        ):
            lin.expand_square_(k_cog, ur_std=0.02, gen=gen)
        self.opt_enc_drv.expand_out_(k_cog, zero_init=True)
        for lin_n in ("opt_enc_scl", "opt_head_meta"):
            old_nl = cast(nn.Linear, getattr(self, lin_n))
            nn_l = nn.Linear(old_nl.in_features, c_new, bias=False, dtype=dt).to(dev)
            nn_l.weight.zero_()
            nn_l.weight[:c_old, :].copy_(old_nl.weight.detach())
            setattr(self, lin_n, nn_l)
        new_emb = nn.Embedding(self.n_options, c_new, dtype=dt).to(dev)
        new_emb.weight.zero_()
        new_emb.weight[:, :c_old].copy_(self.opt_emb.weight.detach())
        self.opt_emb = new_emb
        for head_n in (
            "opt_head_out",
            "value_head",
            "term_head_out",
            "arg_disc_out",
            "arg_cont_out",
        ):
            old_hl = cast(nn.Linear, getattr(self, head_n))
            nh_l = nn.Linear(
                c_new, old_hl.out_features, bias=(old_hl.bias is not None), dtype=dt
            ).to(dev)
            nh_l.weight[:, :c_old].copy_(old_hl.weight.detach())
            nh_l.weight[:, c_old:].copy_(
                rand_tensor((old_hl.out_features, k_cog), std=0.02, gen=gen, device=dev, dtype=dt)
            )
            if old_hl.bias is not None and nh_l.bias is not None:
                nh_l.bias.copy_(old_hl.bias.detach())
            setattr(self, head_n, nh_l)

        # World predictor heads
        for j in range(len(self.world_in_h)):
            for attr in (
                "world_in_h",
                "world_in_g",
                "world_in_a",
                "world_out_mean",
                "world_out_logvar",
            ):
                cast(MatryoshkaLinear, getattr(self, attr)[j]).expand_square_(
                    k_cog, ur_std=0.02, gen=gen
                )
            old_dt = cast(nn.Linear, self.world_in_dt[j])
            new_dt = nn.Linear(1, c_new, bias=False, dtype=dt).to(dev)
            new_dt.weight.zero_()
            new_dt.weight[:c_old, :].copy_(old_dt.weight.detach())
            self.world_in_dt[j] = new_dt
            old_wm = cast(nn.Linear, self.world_out_meta[j])
            new_wm = nn.Linear(c_new, 3, dtype=dt).to(dev)
            new_wm.weight[:, :c_old].copy_(old_wm.weight.detach())
            new_wm.weight[:, c_old:].copy_(
                rand_tensor((3, k_cog), std=0.02, gen=gen, device=dev, dtype=dt)
            )
            new_wm.bias.copy_(old_wm.bias.detach())
            self.world_out_meta[j] = new_wm

        self.d_cog = c_new
        return {
            "op": "grow_cog_dim_neutral",
            "k_cog": k_cog,
            "before_d_cog": c_old,
            "after_d_cog": c_new,
        }

    @torch.no_grad()
    def grow_evidence_head_neutral_(self, *, delta_init: float = 0.0) -> int:
        dev, dt = self.lambdas.device, self.lambdas.dtype
        dc = self.d_cog
        self.K_heads.append(nn.Linear(dc, self.mem_k, bias=False, dtype=dt).to(dev))
        self.V_heads.append(nn.Linear(dc, self.mem_v, bias=False, dtype=dt).to(dev))
        self.Q_heads.append(nn.Linear(dc, self.mem_k, bias=False, dtype=dt).to(dev))
        self.write_heads.append(nn.Linear(dc, 1, dtype=dt).to(dev))
        self.lambdas = nn.Parameter(
            torch.cat([self.lambdas.detach(), torch.tensor([0.25], device=dev, dtype=dt)])
        )
        self.deltas = (*self.deltas, float(delta_init))
        self.r_e_out.expand_in_(self.mem_v, init_std=0.0)
        return len(self.K_heads) - 1

    @torch.no_grad()
    def prune_evidence_head_exact_(
        self, head_idx: int, *, min_heads: int = 1
    ) -> tuple[bool, list[int]]:
        n = len(self.K_heads)
        idx = int(head_idx)
        if n <= max(1, int(min_heads)) or not (0 <= idx < n):
            return False, list(range(n))
        dev = self.lambdas.device
        keep = [h for h in range(n) if h != idx]
        del self.K_heads[idx]
        del self.V_heads[idx]
        del self.Q_heads[idx]
        del self.write_heads[idx]
        self.lambdas = nn.Parameter(
            self.lambdas.detach().index_select(0, torch.tensor(keep, device=dev, dtype=torch.long))
        )
        self.deltas = tuple(self.deltas[h] for h in keep if h < len(self.deltas))
        keep_cols = [h * self.mem_v + m for h in keep for m in range(self.mem_v)]
        self.r_e_out.shrink_in_(keep_cols)
        return True, keep
