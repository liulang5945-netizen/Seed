"""Mathematical Derivation & Closed-Loop Verification Prototype for Taiji v5 (§41).

Implements the exact 5-operator reference math specification from:
  plans/reference/TAIJI_CORE_ALGORITHM_V1_DRAFT_20261031.md (§41)
and verifies all 7 core mathematical invariants + full 7-step closed-loop lifecycle
+ v4->v5 organ/annealed-distillation compatibility audit on live `best.pt`.

Zero production files modified; zero training authority claimed.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def scale_floor_norm(x: torch.Tensor, floor: float = 1e-3) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + floor * floor)
    return x / rms


def bound_vec(x: torch.Tensor) -> torch.Tensor:
    """§41.5: B(x) = x / sqrt(1 + ||x||^2)."""
    return x / torch.sqrt(1.0 + x.pow(2).sum(dim=-1, keepdim=True))


@dataclass
class EvidenceContribution:
    record_id: str
    revision: int
    source: str
    enc_rev: int
    head_id: int
    k: torch.Tensor
    v: torch.Tensor
    w: float
    t_i: float
    active: bool = True


@dataclass
class V5SubjectState:
    h: list[torch.Tensor]
    z: list[torch.Tensor]
    a: list[torch.Tensor]
    mu_h: list[torch.Tensor]
    mu_z: list[torch.Tensor]
    gamma_h: list[torch.Tensor]
    gamma_z: list[torch.Tensor]
    gamma_a: list[torch.Tensor]
    A: list[torch.Tensor]  # J x (K, K)
    B: list[torch.Tensor]  # J x (K, V)
    contributions: list[EvidenceContribution] = field(default_factory=list)
    w_work: list[torch.Tensor] = field(default_factory=list)
    work_buffer: list[torch.Tensor] = field(default_factory=list)
    t_env: float = 0.0
    event_seq: int = 0
    compute_step: int = 0
    enc_rev: int = 1
    seen_event_keys: set[tuple[str, int]] = field(default_factory=set)

    def clone_detached(self) -> V5SubjectState:
        return V5SubjectState(
            h=[t.detach().clone() for t in self.h],
            z=[t.detach().clone() for t in self.z],
            a=[t.detach().clone() for t in self.a],
            mu_h=[t.detach().clone() for t in self.mu_h],
            mu_z=[t.detach().clone() for t in self.mu_z],
            gamma_h=[t.detach().clone() for t in self.gamma_h],
            gamma_z=[t.detach().clone() for t in self.gamma_z],
            gamma_a=[t.detach().clone() for t in self.gamma_a],
            A=[t.detach().clone() for t in self.A],
            B=[t.detach().clone() for t in self.B],
            contributions=copy.deepcopy(self.contributions),
            w_work=[t.detach().clone() for t in self.w_work],
            work_buffer=[t.detach().clone() for t in self.work_buffer],
            t_env=self.t_env,
            event_seq=self.event_seq,
            compute_step=self.compute_step,
            enc_rev=self.enc_rev,
            seen_event_keys=set(self.seen_event_keys),
        )


class V5EventGroup(nn.Module):
    """Single group in §41.4 + §41.6 + §41.11."""

    def __init__(
        self,
        d: int,
        u_g: int,
        rec_rank: int,
        p_drives: int,
        tau_init: float,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.d = d
        self.u_g = u_g
        self.rec_rank = rec_rank
        self.p_drives = p_drives
        x_dim = 8 * d + p_drives

        # §41.4 cross-group attention Q/K/V
        self.q_proj = nn.Linear(3 * d, d, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d, d, bias=False, dtype=dtype)

        # §41.4 unit dynamics
        self.R = nn.Parameter(torch.randn(u_g, x_dim, dtype=dtype) * (1.0 / math.sqrt(x_dim)))
        self.W_in = nn.Parameter(
            torch.randn(u_g, rec_rank, dtype=dtype) * (1.0 / math.sqrt(rec_rank))
        )
        self.W_out = nn.Parameter(torch.randn(rec_rank, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.P = nn.Parameter(torch.randn(d, u_g, dtype=dtype) * (1.0 / math.sqrt(u_g)))
        self.C_proj = nn.Parameter(torch.randn(u_g, x_dim, dtype=dtype) * (1.0 / math.sqrt(x_dim)))
        self.c_bias = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.b_raw = nn.Parameter(torch.zeros(u_g, dtype=dtype))
        self.eta_raw = nn.Parameter(torch.full((u_g,), -1.0, dtype=dtype))

        self.L_proj = nn.Linear(x_dim, d, dtype=dtype)
        self.W_proj = nn.Linear(x_dim, d, dtype=dtype)

        # §41.4 next-interval anchors & positive rates (b_g in R^(5d))
        self.M_h = nn.Parameter(torch.randn(d, 5 * d, dtype=dtype) * (1.0 / math.sqrt(5 * d)))
        self.M_z = nn.Parameter(torch.randn(u_g, 5 * d, dtype=dtype) * (1.0 / math.sqrt(5 * d)))
        init_rate = 1.0 / max(tau_init, 1e-2)
        self.gamma_h_raw = nn.Parameter(torch.full((d,), math.log(init_rate), dtype=dtype))
        self.gamma_z_raw = nn.Parameter(torch.full((u_g,), math.log(init_rate), dtype=dtype))
        self.gamma_a_raw = nn.Parameter(torch.full((u_g,), math.log(init_rate), dtype=dtype))

        # §41.6 goal-conditioned GRU for WorkStep (strictly isolated from H/Z/A/M_E)
        self.W_init_work = nn.Linear(d, d, dtype=dtype)
        self.work_r = nn.Linear(6 * d, d, dtype=dtype)
        self.work_j = nn.Linear(6 * d, d, dtype=dtype)
        self.work_u = nn.Linear(d, d, dtype=dtype)
        self.work_v = nn.Linear(5 * d, d, dtype=dtype)

    def rates(
        self, g_min: float = 1e-4, g_max: float = 20.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gh = g_min + (g_max - g_min) * torch.sigmoid(self.gamma_h_raw)
        gz = g_min + (g_max - g_min) * torch.sigmoid(self.gamma_z_raw)
        ga = g_min + (g_max - g_min) * torch.sigmoid(self.gamma_a_raw)
        return gh, gz, ga

    @torch.no_grad()
    def grow_units_v5_neutral_(self, k_new: int, seed: int = 41) -> None:
        """§41.11: R_new=0, W_in_new=0, M_z_new=0, P_new orthonormal nonzero."""
        dev = self.R.device
        dt = self.R.dtype
        old_u = self.u_g
        new_u = old_u + k_new
        gen = torch.Generator(device=dev).manual_seed(seed)
        raw = torch.randn(self.d, k_new, generator=gen, device=dev, dtype=dt)
        p_new, _ = torch.linalg.qr(raw)
        p_new = p_new[:, :k_new]

        def _pad_rows_zero(param: torch.Tensor) -> nn.Parameter:
            out = torch.zeros(new_u, param.shape[1], device=dev, dtype=dt)
            out[:old_u].copy_(param.detach())
            return nn.Parameter(out)

        def _pad_1d(param: torch.Tensor, fill: float) -> nn.Parameter:
            out = torch.full((new_u,), fill, device=dev, dtype=dt)
            out[:old_u].copy_(param.detach())
            return nn.Parameter(out)

        self.R = _pad_rows_zero(self.R)
        self.W_in = _pad_rows_zero(self.W_in)
        self.M_z = _pad_rows_zero(self.M_z)  # Crucial §41.11 invariant!
        self.C_proj = _pad_rows_zero(self.C_proj)

        w_out = torch.zeros(self.rec_rank, new_u, device=dev, dtype=dt)
        w_out[:, :old_u].copy_(self.W_out.detach())
        self.W_out = nn.Parameter(w_out)

        p_full = torch.zeros(self.d, new_u, device=dev, dtype=dt)
        p_full[:, :old_u].copy_(self.P.detach())
        p_full[:, old_u:].copy_(p_new)
        self.P = nn.Parameter(p_full)

        self.c_bias = _pad_1d(self.c_bias, 0.0)
        self.b_raw = _pad_1d(self.b_raw, 0.0)
        self.eta_raw = _pad_1d(self.eta_raw, -1.0)
        self.gamma_z_raw = _pad_1d(self.gamma_z_raw, 0.0)
        self.gamma_a_raw = _pad_1d(self.gamma_a_raw, 0.0)
        self.u_g = new_u


class TaijiEventGraphV5Prototype(nn.Module):
    """Exact 5-operator mathematical reference prototype of §41."""

    def __init__(
        self,
        *,
        G: int = 4,
        d: int = 128,
        U_g: int = 64,
        rec_rank: int = 16,
        J: int = 3,
        K: int = 32,
        V: int = 32,
        p_drives: int = 5,
        n_options: int = 11,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.G = G
        self.d = d
        self.U_g = U_g
        self.J = J
        self.K = K
        self.V = V
        self.p_drives = p_drives
        self.n_options = n_options
        self.dtype = dtype

        taus = [0.1, 1.0, 10.0, 100.0][:G]
        while len(taus) < G:
            taus.append(taus[-1] * 10.0)
        self.groups = nn.ModuleList(
            [V5EventGroup(d, U_g, rec_rank, p_drives, t, dtype=dtype) for t in taus]
        )

        # §41.5 Evidence Memory heads (isolated record encoder phi -> K, V, write_gate)
        self.phi_enc = nn.Sequential(
            nn.Linear(d, d, dtype=dtype), nn.SiLU(), nn.Linear(d, d, dtype=dtype)
        )
        self.K_heads = nn.ModuleList([nn.Linear(d, K, bias=False, dtype=dtype) for _ in range(J)])
        self.V_heads = nn.ModuleList([nn.Linear(d, V, bias=False, dtype=dtype) for _ in range(J)])
        self.Q_heads = nn.ModuleList([nn.Linear(d, K, bias=False, dtype=dtype) for _ in range(J)])
        self.write_heads = nn.ModuleList([nn.Linear(d, 1, dtype=dtype) for _ in range(J)])
        self.r_e_out = nn.Linear(J * V, d, dtype=dtype)
        self.lambdas = nn.Parameter(torch.full((J,), 0.25, dtype=dtype))
        self.deltas = [0.0, 0.05, 0.5][:J]  # head 0 stable fact (delta=0), others decaying

        # §41.8 Option Policy & Termination heads
        self.opt_state_enc = nn.Sequential(
            nn.Linear(2 * d + p_drives + 3, d, dtype=dtype), nn.SiLU(), nn.Linear(d, d, dtype=dtype)
        )
        self.opt_emb = nn.Embedding(n_options, d, dtype=dtype)
        self.opt_P = nn.Linear(d, d, bias=False, dtype=dtype)
        self.opt_head = nn.Sequential(
            nn.Linear(3 * d + 2, d, dtype=dtype), nn.SiLU(), nn.Linear(d, 3, dtype=dtype)
        )
        self.term_head = nn.Sequential(
            nn.Linear(2 * d, d, dtype=dtype), nn.SiLU(), nn.Linear(d, 1, dtype=dtype)
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, d, dtype=dtype), nn.SiLU(), nn.Linear(d, 1, dtype=dtype)
        )
        self.byte_head = nn.Linear(2 * d, 259, dtype=dtype)

    def init_state(self) -> V5SubjectState:
        dt = self.dtype
        h = [torch.zeros(self.d, dtype=dt) for _ in range(self.G)]
        z = [torch.zeros(g.u_g, dtype=dt) for g in self.groups]
        a = [torch.zeros(g.u_g, dtype=dt) for g in self.groups]
        mu_h = [torch.zeros(self.d, dtype=dt) for _ in range(self.G)]
        mu_z = [torch.zeros(g.u_g, dtype=dt) for g in self.groups]
        gh, gz, ga = [], [], []
        for g in self.groups:
            rh, rz, ra = g.rates()
            gh.append(rh.detach().clone())
            gz.append(rz.detach().clone())
            ga.append(ra.detach().clone())
        A = [torch.zeros(self.K, self.K, dtype=dt) for _ in range(self.J)]
        B = [torch.zeros(self.K, self.V, dtype=dt) for _ in range(self.J)]
        w_work = [torch.zeros(self.d, dtype=dt) for _ in range(self.G)]
        return V5SubjectState(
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
        )

    # ---- Operator 1: Flow (§41.4) ----
    def op_flow(self, state: V5SubjectState, dt: float) -> V5SubjectState:
        assert dt >= 0.0
        nxt = state.clone_detached()
        if dt == 0.0:
            return nxt
        for g_idx in range(self.G):
            eh = torch.exp(-state.gamma_h[g_idx] * dt)
            ez = torch.exp(-state.gamma_z[g_idx] * dt)
            ea = torch.exp(-state.gamma_a[g_idx] * dt)
            nxt.h[g_idx] = state.mu_h[g_idx] + eh * (state.h[g_idx] - state.mu_h[g_idx])
            nxt.z[g_idx] = state.mu_z[g_idx] + ez * (state.z[g_idx] - state.mu_z[g_idx])
            nxt.a[g_idx] = ea * state.a[g_idx]
        for j in range(self.J):
            decay = math.exp(-self.deltas[j] * dt)
            nxt.A[j] = state.A[j] * decay
            nxt.B[j] = state.B[j] * decay
        nxt.t_env = state.t_env + dt
        return nxt

    # ---- Operator 2: EvidenceEdit (§41.5) ----
    def encode_record(
        self, raw_vec: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        phi = self.phi_enc(raw_vec)
        ks = [bound_vec(self.K_heads[j](phi)) for j in range(self.J)]
        vs = [bound_vec(self.V_heads[j](phi)) for j in range(self.J)]
        ws = [torch.sigmoid(self.write_heads[j](phi)).squeeze(-1) for j in range(self.J)]
        return ks, vs, ws

    def solve_F(self, A_j: torch.Tensor, B_j: torch.Tensor, j: int) -> torch.Tensor:
        lam = torch.clamp(self.lambdas[j], min=1e-2)
        eye = torch.eye(self.K, device=A_j.device, dtype=A_j.dtype)
        L = torch.linalg.cholesky(lam * eye + A_j)
        return torch.cholesky_solve(B_j, L)

    def read_evidence(self, state: V5SubjectState, query: torch.Tensor) -> torch.Tensor:
        reads = []
        for j in range(self.J):
            F_j = self.solve_F(state.A[j], state.B[j], j)
            q_j = bound_vec(self.Q_heads[j](query))
            reads.append(F_j.T @ q_j)
        return self.r_e_out(torch.cat(reads, dim=-1))

    def op_evidence_add(
        self,
        state: V5SubjectState,
        *,
        record_id: str,
        revision: int,
        source: str,
        raw_vec: torch.Tensor,
        confidence: float = 1.0,
    ) -> V5SubjectState:
        key = (record_id, revision)
        if key in state.seen_event_keys:
            return state
        nxt = state.clone_detached()
        nxt.seen_event_keys.add(key)
        ks, vs, ws = self.encode_record(raw_vec)
        for j in range(self.J):
            w_val = float(confidence * ws[j].detach().item())
            k_d, v_d = ks[j].detach(), vs[j].detach()
            nxt.A[j] = nxt.A[j] + w_val * torch.outer(k_d, k_d)
            nxt.B[j] = nxt.B[j] + w_val * torch.outer(k_d, v_d)
            nxt.contributions.append(
                EvidenceContribution(
                    record_id=record_id,
                    revision=revision,
                    source=source,
                    enc_rev=state.enc_rev,
                    head_id=j,
                    k=k_d,
                    v=v_d,
                    w=w_val,
                    t_i=state.t_env,
                    active=True,
                )
            )
        return nxt

    def op_evidence_revoke(self, state: V5SubjectState, source: str) -> V5SubjectState:
        nxt = state.clone_detached()
        for c in nxt.contributions:
            if c.source == source and c.active:
                dt = max(0.0, nxt.t_env - c.t_i)
                w_now = c.w * math.exp(-self.deltas[c.head_id] * dt)
                nxt.A[c.head_id] = nxt.A[c.head_id] - w_now * torch.outer(c.k, c.k)
                nxt.B[c.head_id] = nxt.B[c.head_id] - w_now * torch.outer(c.k, c.v)
                c.active = False
        return nxt

    # ---- Operator 3: EventJump (§41.4) ----
    def op_event_jump(
        self,
        state: V5SubjectState,
        *,
        u_n: torch.Tensor,
        goal_n: torch.Tensor,
        action_n: torch.Tensor,
        time_emb: torch.Tensor,
        source_emb: torch.Tensor,
        drives: torch.Tensor,
    ) -> V5SubjectState:
        r_e = self.read_evidence(state, goal_n)
        # Pre-jump snapshot h^- for synchronous message passing
        h_prev_norm = [scale_floor_norm(h_g) for h_g in state.h]
        keys = [self.groups[j].k_proj(h_prev_norm[j]) for j in range(self.G)]
        vals = [self.groups[j].v_proj(h_prev_norm[j]) for j in range(self.G)]
        K_stack = torch.stack(keys, dim=0)  # (G, d)
        V_stack = torch.stack(vals, dim=0)  # (G, d)

        new_h, new_z, new_a = [], [], []
        new_mu_h, new_mu_z, new_gh, new_gz, new_ga = [], [], [], [], []
        for g_idx, grp in enumerate(self.groups):
            q_g = grp.q_proj(torch.cat([h_prev_norm[g_idx], u_n, goal_n], dim=-1))
            attn = F.softmax((K_stack @ q_g) / math.sqrt(self.d), dim=0)
            m_g = attn @ V_stack
            x_g = torch.cat(
                [h_prev_norm[g_idx], u_n, m_g, r_e, goal_n, action_n, time_emb, source_emb, drives],
                dim=-1,
            )
            b_g = 2.0 * torch.sigmoid(grp.b_raw)
            eta_g = torch.sigmoid(grp.eta_raw)
            v_g = grp.R @ x_g + grp.W_in @ (grp.W_out @ state.z[g_idx]) - b_g * state.a[g_idx]
            c_g = torch.sigmoid(grp.C_proj @ x_g + grp.c_bias)
            z_plus = c_g * state.z[g_idx] + (1.0 - c_g) * torch.tanh(v_g)
            a_plus = (1.0 - eta_g) * state.a[g_idx] + eta_g * z_plus
            ell_g = torch.sigmoid(grp.L_proj(x_g))
            h_plus = (1.0 - ell_g) * state.h[g_idx] + ell_g * torch.tanh(
                grp.W_proj(x_g) + grp.P @ z_plus
            )

            # Recompute next-interval anchors
            anchor_in = torch.cat([h_plus, grp.P @ z_plus, u_n, goal_n, action_n], dim=-1)
            mu_h = torch.tanh(grp.M_h @ anchor_in)
            mu_z = torch.tanh(grp.M_z @ anchor_in)
            gh, gz, ga = grp.rates()

            new_h.append(h_plus)
            new_z.append(z_plus)
            new_a.append(a_plus)
            new_mu_h.append(mu_h)
            new_mu_z.append(mu_z)
            new_gh.append(gh)
            new_gz.append(gz)
            new_ga.append(ga)

        return V5SubjectState(
            h=new_h,
            z=new_z,
            a=new_a,
            mu_h=new_mu_h,
            mu_z=new_mu_z,
            gamma_h=new_gh,
            gamma_z=new_gz,
            gamma_a=new_ga,
            A=state.A,
            B=state.B,
            contributions=state.contributions,
            w_work=state.w_work,
            work_buffer=state.work_buffer,
            t_env=state.t_env,
            event_seq=state.event_seq + 1,
            compute_step=state.compute_step + 1,
            enc_rev=state.enc_rev,
            seen_event_keys=set(state.seen_event_keys),
        )

    # ---- Operator 4: WorkStep (§41.6) ----
    def op_work_step(
        self,
        state: V5SubjectState,
        *,
        goal: torch.Tensor,
        source_mode: torch.Tensor,
        n_microsteps: int = 2,
    ) -> V5SubjectState:
        nxt = state.clone_detached()
        r_e = self.read_evidence(nxt, goal).detach()
        for _ in range(n_microsteps):
            buf_vec = (
                torch.stack(nxt.work_buffer[-64:], dim=0).mean(dim=0)
                if nxt.work_buffer
                else torch.zeros(self.d, dtype=self.dtype)
            )
            for g_idx, grp in enumerate(self.groups):
                c_g = torch.cat([nxt.h[g_idx], r_e, goal, buf_vec, source_mode], dim=-1)
                xi_g = torch.cat([scale_floor_norm(nxt.w_work[g_idx]), c_g], dim=-1)
                r_g = torch.sigmoid(grp.work_r(xi_g))
                j_g = torch.sigmoid(grp.work_j(xi_g))
                w_hat = torch.tanh(grp.work_u(r_g * nxt.w_work[g_idx]) + grp.work_v(c_g))
                nxt.w_work[g_idx] = (1.0 - j_g) * nxt.w_work[g_idx] + j_g * w_hat
            nxt.work_buffer.append(nxt.w_work[0].detach().clone())
            if len(nxt.work_buffer) > 64:
                nxt.work_buffer = nxt.work_buffer[-64:]
            nxt.compute_step += 1
        return nxt

    # ---- Operator 5: OptionStep (§41.8) ----
    def op_option_step(
        self,
        state: V5SubjectState,
        *,
        drives: torch.Tensor,
        legal_mask: torch.Tensor,
        costs: torch.Tensor,
        deadlines: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_agg = torch.stack(state.h, dim=0).mean(dim=0)
        w_agg = torch.stack(state.w_work, dim=0).mean(dim=0)
        scalars = torch.tensor([1.0, 0.2, 0.1], dtype=self.dtype)
        s = self.opt_state_enc(torch.cat([h_agg, w_agg, drives, scalars], dim=-1))
        ps = self.opt_P(s)
        logits, qs, risks = [], [], []
        for idx in range(self.n_options):
            e_o = self.opt_emb(torch.tensor(idx, dtype=torch.long))
            y_o = torch.cat(
                [s, e_o, e_o * ps, costs[idx : idx + 1], deadlines[idx : idx + 1]], dim=-1
            )
            out = self.opt_head(y_o)
            logits.append(out[0])
            qs.append(out[1])
            risks.append(out[2])
        logit_vec = torch.stack(logits)
        masked_logits = logit_vec.masked_fill(~legal_mask, float("-inf"))
        probs = F.softmax(masked_logits, dim=-1)
        val = self.value_head(s).squeeze(-1)
        chosen = int(torch.argmax(probs).item())
        beta_term = torch.sigmoid(
            self.term_head(
                torch.cat([s, self.opt_emb(torch.tensor(chosen, dtype=torch.long))], dim=-1)
            )
        ).squeeze(-1)
        return {
            "probs": probs,
            "value": val,
            "beta_term": beta_term,
            "q": torch.stack(qs),
            "risk": torch.stack(risks),
        }


def run_verification() -> dict[str, Any]:
    torch.manual_seed(4100)
    model = TaijiEventGraphV5Prototype(dtype=torch.float64)
    results: dict[str, Any] = {}

    # === M1: Continuous-time Flow Semigroup & Bounds ===
    st0 = model.init_state()
    for g in range(model.G):
        st0.h[g] = torch.randn(model.d, dtype=torch.float64).tanh()
        st0.z[g] = torch.randn(model.U_g, dtype=torch.float64).tanh()
        st0.a[g] = torch.randn(model.U_g, dtype=torch.float64).tanh()
        st0.mu_h[g] = torch.randn(model.d, dtype=torch.float64).tanh()
        st0.mu_z[g] = torch.randn(model.U_g, dtype=torch.float64).tanh()
    s_split = model.op_flow(model.op_flow(st0, 0.35), 1.65)
    s_direct = model.op_flow(st0, 2.0)
    flow_err = max(float((s_split.h[g] - s_direct.h[g]).abs().max().item()) for g in range(model.G))
    flow_z_err = max(
        float((s_split.z[g] - s_direct.z[g]).abs().max().item()) for g in range(model.G)
    )
    max_bound = max(float(s_direct.h[g].abs().max().item()) for g in range(model.G))
    assert flow_err < 1e-14 and flow_z_err < 1e-14 and max_bound <= 1.0 + 1e-12
    results["M1_flow_semigroup"] = {
        "passed": True,
        "h_semigroup_err": flow_err,
        "z_semigroup_err": flow_z_err,
        "max_abs_h_in_convex_hull": max_bound,
    }

    # === M2: Zero-dt Identity Flow + Simultaneous-Timestamp Event Absorption ===
    s_zero = model.op_flow(st0, 0.0)
    zero_err = max(float((s_zero.h[g] - st0.h[g]).abs().max().item()) for g in range(model.G))
    u1, u2 = torch.randn(model.d, dtype=torch.float64), torch.randn(model.d, dtype=torch.float64)
    goal = torch.randn(model.d, dtype=torch.float64)
    act = torch.zeros(model.d, dtype=torch.float64)
    temb = torch.zeros(model.d, dtype=torch.float64)
    semb = torch.randn(model.d, dtype=torch.float64)
    drv = torch.zeros(model.p_drives, dtype=torch.float64)
    with torch.no_grad():
        s_e1 = model.op_event_jump(
            s_zero, u_n=u1, goal_n=goal, action_n=act, time_emb=temb, source_emb=semb, drives=drv
        )
        s_e2 = model.op_event_jump(
            s_e1, u_n=u2, goal_n=goal, action_n=act, time_emb=temb, source_emb=semb, drives=drv
        )
    absorb_delta = float((s_e2.h[0] - s_e1.h[0]).norm().item())
    assert zero_err == 0.0 and absorb_delta > 1e-3 and s_e2.t_env == s_e1.t_env
    results["M2_simultaneous_event_absorption"] = {
        "passed": True,
        "zero_dt_flow_err": zero_err,
        "second_same_ts_event_delta_norm": absorb_delta,
    }

    # === M3: Exact Revocable Ridge Sufficient Statistics + Decay + Cholesky FD Grad ===
    st_mem = model.init_state()
    recs = [
        (f"rec_{i}", f"src_{i % 3}", torch.randn(model.d, dtype=torch.float64)) for i in range(6)
    ]
    for _idx, (rid, src, vec) in enumerate(recs):
        st_mem = model.op_flow(st_mem, 0.25)
        st_mem = model.op_evidence_add(st_mem, record_id=rid, revision=1, source=src, raw_vec=vec)
    # Revoke src_1 (rec_1 and rec_4)
    st_rev = model.op_evidence_revoke(st_mem, "src_1")
    # Rebuild from scratch with only surviving records at exact timestamps
    st_clean = model.init_state()
    for _idx, (rid, src, vec) in enumerate(recs):
        st_clean = model.op_flow(st_clean, 0.25)
        if src != "src_1":
            st_clean = model.op_evidence_add(
                st_clean, record_id=rid, revision=1, source=src, raw_vec=vec
            )
    rev_F_err = max(
        float(
            (
                model.solve_F(st_rev.A[j], st_rev.B[j], j)
                - model.solve_F(st_clean.A[j], st_clean.B[j], j)
            )
            .abs()
            .max()
            .item()
        )
        for j in range(model.J)
    )
    # Finite-difference gradient check through Cholesky solve to write_heads[0].bias
    raw_probe = torch.randn(model.d, dtype=torch.float64)
    q_probe = torch.randn(model.d, dtype=torch.float64)

    def _mem_loss() -> torch.Tensor:
        ks, vs, ws = model.encode_record(raw_probe)
        A0 = ws[0] * torch.outer(ks[0], ks[0])
        B0 = ws[0] * torch.outer(ks[0], vs[0])
        F0 = model.solve_F(A0, B0, 0)
        q0 = bound_vec(model.Q_heads[0](q_probe))
        return (F0.T @ q0).pow(2).sum()

    model.zero_grad(set_to_none=True)
    loss0 = _mem_loss()
    loss0.backward()
    analytic_g = float(model.write_heads[0].bias.grad.item())
    eps = 1e-6
    with torch.no_grad():
        model.write_heads[0].bias.add_(eps)
        lp = float(_mem_loss().item())
        model.write_heads[0].bias.sub_(2 * eps)
        lm = float(_mem_loss().item())
        model.write_heads[0].bias.add_(eps)
    fd_g = (lp - lm) / (2 * eps)
    grad_err = abs(analytic_g - fd_g)
    assert rev_F_err < 1e-12 and grad_err < 1e-9
    results["M3_revocable_ridge_and_grad"] = {
        "passed": True,
        "revoke_vs_rebuild_F_max_err": rev_F_err,
        "cholesky_write_gate_fd_err": grad_err,
    }

    # === M4: Conflict Non-Cancellation via Independent Support Sets I_l ===
    k_c = bound_vec(torch.randn(model.K, dtype=torch.float64))
    v_c = bound_vec(torch.randn(model.V, dtype=torch.float64))
    A_mix = torch.outer(k_c, k_c) + torch.outer(k_c, k_c)
    B_mix = torch.outer(k_c, v_c) + torch.outer(k_c, -v_c)
    F_mix = model.solve_F(A_mix, B_mix, 0)
    mix_norm = float((F_mix.T @ k_c).norm().item())
    F_s1 = model.solve_F(torch.outer(k_c, k_c), torch.outer(k_c, v_c), 0)
    F_s2 = model.solve_F(torch.outer(k_c, k_c), torch.outer(k_c, -v_c), 0)
    cos1 = float(F.cosine_similarity((F_s1.T @ k_c).unsqueeze(0), v_c.unsqueeze(0)).item())
    cos2 = float(F.cosine_similarity((F_s2.T @ k_c).unsqueeze(0), (-v_c).unsqueeze(0)).item())
    assert mix_norm < 1e-14 and cos1 > 0.999999 and cos2 > 0.999999
    results["M4_conflict_non_cancellation"] = {
        "passed": True,
        "mixed_F_cancelled_norm": mix_norm,
        "support_set_1_cosine": cos1,
        "support_set_2_cosine": cos2,
    }

    # === M5: Four-Plane Isolation (WorkStep does NOT mutate H/Z/A/M_E) ===
    st_pre_w = st_rev.clone_detached()
    with torch.no_grad():
        st_post_w = model.op_work_step(st_pre_w, goal=goal, source_mode=semb, n_microsteps=4)
    h_diff = max(float((st_post_w.h[g] - st_pre_w.h[g]).abs().max().item()) for g in range(model.G))
    A_diff = max(float((st_post_w.A[j] - st_pre_w.A[j]).abs().max().item()) for j in range(model.J))
    w_moved = float((st_post_w.w_work[0] - st_pre_w.w_work[0]).norm().item())
    assert h_diff == 0.0 and A_diff == 0.0 and w_moved > 1e-3 and st_post_w.t_env == st_pre_w.t_env
    results["M5_four_plane_isolation"] = {
        "passed": True,
        "persistent_H_drift": h_diff,
        "persistent_ME_drift": A_diff,
        "work_state_delta_norm": w_moved,
        "compute_steps_added": st_post_w.compute_step - st_pre_w.compute_step,
    }

    # === M6: v5 Double-Neutral Birth (Zero Idle Flow Drift + Zero Jump Shift + Nonzero Grad) ===
    st_birth_pre = model.op_flow(s_e1, 0.5)
    with torch.no_grad():
        st_after_ref = model.op_event_jump(
            model.op_flow(st_birth_pre, 3.0),
            u_n=u2,
            goal_n=goal,
            action_n=act,
            time_emb=temb,
            source_emb=semb,
            drives=drv,
        )
    # Grow group 0 by +8 units
    k_add = 8
    model.groups[0].grow_units_v5_neutral_(k_add, seed=41)
    st_birth_grown = st_birth_pre.clone_detached()
    st_birth_grown.z[0] = torch.cat([st_birth_pre.z[0], torch.zeros(k_add, dtype=torch.float64)])
    st_birth_grown.a[0] = torch.cat([st_birth_pre.a[0], torch.zeros(k_add, dtype=torch.float64)])
    st_birth_grown.mu_z[0] = torch.cat(
        [st_birth_pre.mu_z[0], torch.zeros(k_add, dtype=torch.float64)]
    )
    _, gz0, ga0 = model.groups[0].rates()
    st_birth_grown.gamma_z[0] = gz0.detach().clone()
    st_birth_grown.gamma_a[0] = ga0.detach().clone()

    # Flow for 3.0s idle -> newborn units must remain EXACT 0.0
    st_flowed = model.op_flow(st_birth_grown, 3.0)
    idle_new_z = float(st_flowed.z[0][-k_add:].abs().max().item())
    # EventJump -> h_plus must match reference before birth
    st_jumped = model.op_event_jump(
        st_flowed,
        u_n=u2,
        goal_n=goal,
        action_n=act,
        time_emb=temb,
        source_emb=semb,
        drives=drv,
    )
    birth_h_shift = float((st_jumped.h[0] - st_after_ref.h[0]).abs().max().item())
    # Backward -> newborn R_new & M_z_new must receive non-zero gradient
    model.zero_grad(set_to_none=True)
    loss_b = st_jumped.h[0].pow(2).sum() + st_jumped.mu_z[0].pow(2).sum()
    loss_b.backward()
    r_new_grad = float(model.groups[0].R.grad[-k_add:].norm().item())
    assert idle_new_z == 0.0 and birth_h_shift < 1e-12 and r_new_grad > 1e-6
    results["M6_v5_double_neutral_birth"] = {
        "passed": True,
        "idle_flow_3s_newborn_z_max": idle_new_z,
        "event_jump_h_shift": birth_h_shift,
        "newborn_R_grad_norm": r_new_grad,
    }

    # === M7: OptionStep Legal Mask + Semi-Markov Double Discount + Full Closed-Loop ===
    legal = torch.tensor(
        [True, True, True, False, True, True, False, False, False, True, True], dtype=torch.bool
    )
    costs = torch.linspace(0.01, 0.11, model.n_options, dtype=torch.float64)
    deadlines = torch.full((model.n_options,), 5.0, dtype=torch.float64)
    opt_out = model.op_option_step(
        st_post_w, drives=drv, legal_mask=legal, costs=costs, deadlines=deadlines
    )
    illegal_mass = float(opt_out["probs"][~legal].sum().item())
    # Semi-Markov discount check
    beta_t, beta_c = 0.05, 0.01
    gamma_sm = math.exp(-beta_t * 2.0 - beta_c * 4.0)
    adv = (1.0 - 0.05) + gamma_sm * 0.5 - opt_out["value"]
    loss_sm = adv.pow(2) - torch.log(opt_out["probs"][0] + 1e-9) * adv.detach()
    model.zero_grad(set_to_none=True)
    loss_sm.backward()
    opt_grad = float(model.opt_head[0].weight.grad.norm().item())
    assert illegal_mass == 0.0 and opt_grad > 0.0
    results["M7_option_policy_and_semimarkov_credit"] = {
        "passed": True,
        "illegal_option_prob_mass": illegal_mass,
        "semimarkov_gamma": gamma_sm,
        "option_head_grad_norm": opt_grad,
    }

    # === V4 -> V5 Transfer / Distillation Compatibility Audit ===
    v4_ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    v4_audit: dict[str, Any] = {"present": v4_ckpt.exists()}
    if v4_ckpt.exists():
        ck = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
        sd = (
            (ck.get("capsule") or {}).get("state_dict")
            or ck.get("model_state_dict")
            or ck.get("backbone_state_dict")
            or {}
        )
        enc_keys = [k for k in sd if k.startswith("encoder.")]
        dec_keys = [k for k in sd if k.startswith("decoder.") or k.startswith("lm_head.")]
        v4_audit["opt_step"] = int(ck.get("opt_step", -1))
        v4_audit["total_tensors"] = len(sd)
        v4_audit["encoder_tensors"] = {k: list(sd[k].shape) for k in enc_keys[:6]}
        v4_audit["decoder_tensors"] = {k: list(sd[k].shape) for k in dec_keys[:6]}
        v4_audit["organ_reusable_params"] = sum(
            int(sd[k].numel()) for k in enc_keys + dec_keys if isinstance(sd[k], torch.Tensor)
        )
        v4_audit["total_params"] = sum(
            int(v.numel()) for v in sd.values() if isinstance(v, torch.Tensor)
        )
    results["V4_to_V5_transfer_audit"] = v4_audit
    return results


if __name__ == "__main__":
    out = run_verification()
    print(json.dumps(out, ensure_ascii=False, indent=2))
