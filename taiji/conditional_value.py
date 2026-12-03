"""Conditional Value Head & Bounded Subgoal Proposal (`taiji-conditional-value-v1`, VISION §3.2/VX2).

Implements explicit state x candidate Hadamard interaction `MLP([z_a, z_s, z_a * P(z_s)])`
so different task/goal contexts flip relative action preferences instead of cancelling out
as a shared state bias, plus hard budget/completion/revision wait guards, evidence-grounded
subgoals, and temperature-calibrated structured utility/probability estimation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from taiji.event_contract import (
    CANDIDATE_FEATURE_DIM,
    CANONICAL_ACTION_ORDER,
    CONTEXT_FEATURE_DIM,
    GoalRevisionState,
    SourceKind,
    TriClock,
    UncertaintyReading,
    encode_candidate_matrix,
    encode_context_vector,
    unmeasured_uncertainty,
)

SCHEMA = "taiji-conditional-value-v1"

CANONICAL_ACTIONS: tuple[str, ...] = CANONICAL_ACTION_ORDER


@dataclass(frozen=True)
class TaskDecisionContext:
    goal_id: str
    goal_active: bool
    goal_completed: bool
    budget_remaining: float
    uncertainty: float
    state_vector: torch.Tensor
    policy_version: str = SCHEMA
    goal_revision: int = 1
    goal_cancelled: bool = False
    pending_count: int = 0
    deadline_env_time_s: float | None = None
    env_time_s: float = 0.0
    clock_domain: str = "sim_monotonic"
    uncertainty_reading: UncertaintyReading | None = None
    source_kind: SourceKind = "real_observation"
    authorized: bool = True
    drive_vector: torch.Tensor | None = None


@dataclass(frozen=True)
class ActionCandidate:
    candidate_id: str
    action_kind: str
    cost: float
    precondition_met: bool
    feature_vector: torch.Tensor
    parent_goal_id: str
    reason: str = ""
    goal_revision: int | None = None


@dataclass(frozen=True)
class SubgoalProposal:
    subgoal_id: str
    parent_goal_id: str
    evidence_ref: str
    expected_gain: float
    estimated_cost: float
    stop_condition: str


@dataclass(frozen=True)
class DecisionTrace:
    schema: str
    decision_id: str
    selected_candidate_id: str
    selected_action: str
    scores: dict[str, float]
    uncertainties: dict[str, float]
    policy_version: str
    waited_due_to_guard: bool
    reason: str
    probabilities: dict[str, float] = field(default_factory=dict)
    uncertainty_source: str = "unspecified"
    env_time_s: float = 0.0


@dataclass(frozen=True)
class DecisionTrainingSample:
    """Single supervised/calibrated decision sample for `fit_conditional_value_head`."""

    state_vector: torch.Tensor
    context_vec: torch.Tensor
    action_vecs: torch.Tensor
    candidate_meta: torch.Tensor
    target_utilities: torch.Tensor
    target_success: torch.Tensor
    best_index: int


def compute_ece(
    probs: Sequence[float],
    labels: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over `[0, 1]` binary outcomes."""
    n = len(probs)
    if n == 0 or n != len(labels):
        return 0.0
    bins = max(1, int(n_bins))
    ece = 0.0
    for b_idx in range(bins):
        lo = b_idx / bins
        hi = (b_idx + 1) / bins
        indices = [
            i for i, p in enumerate(probs) if (lo <= p <= hi if b_idx == bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = sum(float(probs[i]) for i in indices) / len(indices)
        avg_acc = sum(float(labels[i]) for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier(probs: Sequence[float], labels: Sequence[float]) -> float:
    """Mean squared Brier score over `[0, 1]` probabilities and `{0, 1}` outcomes."""
    n = len(probs)
    if n == 0 or n != len(labels):
        return 0.0
    return float(sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels, strict=True)) / n)


class ConditionalValueHead(nn.Module):
    """State-conditioned bilinear/Hadamard value & calibrated probability head (VISION §3.2)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.state_proj = nn.Linear(self.state_dim, self.action_dim, bias=True)
        in_dim = self.action_dim + self.state_dim + self.action_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 2),  # [value, log_uncertainty]
        )
        self.context_proj = nn.Linear(CONTEXT_FEATURE_DIM, self.state_dim)
        self.candidate_proj = nn.Linear(CANDIDATE_FEATURE_DIM, self.action_dim)
        self.prob_head = nn.Linear(self.hidden_dim, 1)
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def _eval_interaction(
        self,
        state_vec: torch.Tensor,
        action_vecs: torch.Tensor,
        *,
        context_vec: torch.Tensor | None = None,
        candidate_meta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if state_vec.ndim != 1 or state_vec.shape[0] != self.state_dim:
            raise ValueError(f"Expected state_vec shape ({self.state_dim},)")
        if action_vecs.ndim != 2 or action_vecs.shape[1] != self.action_dim:
            raise ValueError(f"Expected action_vecs shape (K, {self.action_dim})")

        eff_state = (
            state_vec + self.context_proj(context_vec.to(dtype=state_vec.dtype))
            if context_vec is not None
            else state_vec
        )
        eff_actions = (
            action_vecs + self.candidate_proj(candidate_meta.to(dtype=action_vecs.dtype))
            if candidate_meta is not None
            else action_vecs
        )

        k = eff_actions.shape[0]
        z_s = eff_state.unsqueeze(0).expand(k, -1)
        p_s = torch.tanh(self.state_proj(z_s))
        interaction = eff_actions * p_s
        joint = torch.cat([eff_actions, z_s, interaction], dim=-1)
        hidden = self.mlp[1](self.mlp[0](joint))
        out = self.mlp[2](hidden)
        values = out[:, 0]
        uncertainties = F.softplus(out[:, 1])
        prob_logits = self.prob_head(hidden).squeeze(-1)
        return values, uncertainties, prob_logits

    def forward_pair(
        self, state_vec: torch.Tensor, action_vecs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score `(K, action_dim)` candidates against a single `(state_dim,)` vector."""
        values, uncertainties, _ = self._eval_interaction(state_vec, action_vecs)
        return values, uncertainties

    def forward_structured(
        self,
        state_vec: torch.Tensor,
        action_vecs: torch.Tensor,
        *,
        context_vec: torch.Tensor | None = None,
        candidate_meta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score `(K, action_dim)` candidates with structured context/candidate metadata."""
        values, uncertainties, prob_logits = self._eval_interaction(
            state_vec,
            action_vecs,
            context_vec=context_vec,
            candidate_meta=candidate_meta,
        )
        temp = self.log_temperature.exp().clamp(min=0.1, max=10.0)
        probs = torch.sigmoid(prob_logits / temp)
        return values, uncertainties, probs

    @torch.no_grad()
    def score_candidates(
        self,
        ctx: TaskDecisionContext,
        candidates: Sequence[ActionCandidate],
        *,
        decision_id: str = "dec_0",
        use_structured_context: bool = False,
        action_score_biases: dict[str, float] | None = None,
    ) -> DecisionTrace:
        """Select highest-value legal candidate or fail-safe to `ask_wait`."""
        if not candidates:
            return DecisionTrace(
                schema=SCHEMA,
                decision_id=decision_id,
                selected_candidate_id="guard_wait",
                selected_action="ask_wait",
                scores={},
                uncertainties={},
                policy_version=ctx.policy_version,
                waited_due_to_guard=True,
                reason="no_candidates",
                env_time_s=float(ctx.env_time_s),
            )

        if not ctx.goal_active or ctx.goal_completed or ctx.goal_cancelled:
            wait_cand = next((c for c in candidates if c.action_kind == "ask_wait"), None)
            cid = wait_cand.candidate_id if wait_cand else "guard_wait"
            reason = "goal_cancelled" if ctx.goal_cancelled else "goal_inactive_or_completed"
            return DecisionTrace(
                schema=SCHEMA,
                decision_id=decision_id,
                selected_candidate_id=cid,
                selected_action="ask_wait",
                scores={},
                uncertainties={},
                policy_version=ctx.policy_version,
                waited_due_to_guard=True,
                reason=reason,
                env_time_s=float(ctx.env_time_s),
            )

        legal = [
            c
            for c in candidates
            if c.precondition_met
            and c.cost <= ctx.budget_remaining
            and c.action_kind in CANONICAL_ACTIONS
            and (c.goal_revision is None or int(c.goal_revision) == int(ctx.goal_revision))
        ]
        if not legal:
            return DecisionTrace(
                schema=SCHEMA,
                decision_id=decision_id,
                selected_candidate_id="guard_wait",
                selected_action="ask_wait",
                scores={},
                uncertainties={},
                policy_version=ctx.policy_version,
                waited_due_to_guard=True,
                reason="no_legal_candidate_within_budget",
                env_time_s=float(ctx.env_time_s),
            )

        a_mat = torch.stack([c.feature_vector for c in legal], dim=0).to(
            device=ctx.state_vector.device, dtype=ctx.state_vector.dtype
        )
        prob_map: dict[str, float] = {}
        if use_structured_context or ctx.uncertainty_reading is not None:
            goal_state = GoalRevisionState(
                goal_id=ctx.goal_id,
                goal_revision=ctx.goal_revision,
                active=ctx.goal_active,
                completed=ctx.goal_completed,
                cancelled=ctx.goal_cancelled,
                pending_count=ctx.pending_count,
                deadline_env_time_s=ctx.deadline_env_time_s,
            )
            clock = TriClock(env_time_s=ctx.env_time_s, clock_domain=ctx.clock_domain)
            u_reading = (
                ctx.uncertainty_reading
                if ctx.uncertainty_reading is not None
                else unmeasured_uncertainty()
            )
            context_vec = encode_context_vector(
                u_reading,
                budget_remaining=ctx.budget_remaining,
                goal_state=goal_state,
                clock=clock,
                source_kind=ctx.source_kind,
                authorized=ctx.authorized,
                device=ctx.state_vector.device,
            )
            candidate_meta = encode_candidate_matrix(
                legal,
                budget_remaining=ctx.budget_remaining,
                ctx_goal_revision=ctx.goal_revision,
                device=ctx.state_vector.device,
            )
            vals, uncs, probs = self.forward_structured(
                ctx.state_vector,
                a_mat,
                context_vec=context_vec,
                candidate_meta=candidate_meta,
            )
            prob_map = {c.candidate_id: float(probs[i].item()) for i, c in enumerate(legal)}
            u_src = u_reading.source
        else:
            vals, uncs = self.forward_pair(ctx.state_vector, a_mat)
            u_src = "scalar_context"

        if action_score_biases:
            bias_vec = torch.tensor(
                [float(action_score_biases.get(c.action_kind, 0.0)) for c in legal],
                device=vals.device,
                dtype=vals.dtype,
            )
            vals = vals + bias_vec

        scores = {c.candidate_id: float(vals[i].item()) for i, c in enumerate(legal)}
        unc_map = {c.candidate_id: float(uncs[i].item()) for i, c in enumerate(legal)}
        best_idx = int(torch.argmax(vals).item())
        chosen = legal[best_idx]
        return DecisionTrace(
            schema=SCHEMA,
            decision_id=decision_id,
            selected_candidate_id=chosen.candidate_id,
            selected_action=chosen.action_kind,
            scores=scores,
            uncertainties=unc_map,
            policy_version=ctx.policy_version,
            waited_due_to_guard=False,
            reason=chosen.reason or "max_conditional_value",
            probabilities=prob_map,
            uncertainty_source=u_src,
            env_time_s=float(ctx.env_time_s),
        )

    def propose_subgoals(
        self,
        ctx: TaskDecisionContext,
        *,
        gap_evidence: Sequence[dict[str, Any]] = (),
        max_subgoals: int = 2,
    ) -> list[SubgoalProposal]:
        """Propose evidence-backed bounded subgoals tied strictly to an active parent goal."""
        if (
            not ctx.goal_active
            or ctx.goal_completed
            or ctx.goal_cancelled
            or ctx.budget_remaining <= 0.0
        ):
            return []
        proposals: list[SubgoalProposal] = []
        remaining = float(ctx.budget_remaining)
        for idx, gap in enumerate(gap_evidence):
            if len(proposals) >= max_subgoals:
                break
            cost = float(gap.get("estimated_cost", 1.0))
            gain = float(gap.get("expected_gain", 0.0))
            ev_ref = str(gap.get("evidence_ref", "")).strip()
            if not ev_ref or gain <= 0.0 or cost <= 0.0 or cost > remaining:
                continue
            proposals.append(
                SubgoalProposal(
                    subgoal_id=f"{ctx.goal_id}/sub_{idx}",
                    parent_goal_id=ctx.goal_id,
                    evidence_ref=ev_ref,
                    expected_gain=gain,
                    estimated_cost=cost,
                    stop_condition=str(gap.get("stop_condition", "verified_outcome_received")),
                )
            )
            remaining -= cost
        return proposals


def fit_conditional_value_head(
    head: ConditionalValueHead,
    train_samples: Sequence[DecisionTrainingSample],
    val_samples: Sequence[DecisionTrainingSample],
    *,
    epochs: int = 80,
    lr: float = 3e-3,
    calib_steps: int = 60,
    seed: int = 0,
) -> dict[str, float]:
    """Train and temperature-calibrate `ConditionalValueHead` without mutating any backbone."""
    if not train_samples or not val_samples:
        raise ValueError("train_samples and val_samples must both be non-empty")

    torch.manual_seed(int(seed))
    was_training = head.training
    dev = head.state_proj.weight.device

    try:
        # Stage 1: train utility regression, ranking loss, and outcome probability head.
        head.train()
        with torch.no_grad():
            head.log_temperature.zero_()
        head.log_temperature.requires_grad_(False)
        main_params = [p for name, p in head.named_parameters() if name != "log_temperature"]
        for p in main_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(main_params, lr=float(lr), weight_decay=1e-4)

        for _ in range(int(epochs)):
            perm = torch.randperm(len(train_samples)).tolist()
            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=dev)
            for idx in perm:
                s = train_samples[idx]
                vals, _, prob_logits = head._eval_interaction(
                    s.state_vector.to(dev),
                    s.action_vecs.to(dev),
                    context_vec=s.context_vec.to(dev),
                    candidate_meta=s.candidate_meta.to(dev),
                )
                target_idx = torch.tensor([int(s.best_index)], dtype=torch.long, device=dev)
                sample_loss = (
                    F.smooth_l1_loss(vals, s.target_utilities.to(dev))
                    + 0.5 * F.cross_entropy(vals.unsqueeze(0), target_idx)
                    + F.binary_cross_entropy_with_logits(prob_logits, s.target_success.to(dev))
                )
                total_loss = total_loss + sample_loss
            (total_loss / len(train_samples)).backward()
            torch.nn.utils.clip_grad_norm_(main_params, 2.0)
            opt.step()

        # Stage 2: temperature calibration on held-out validation logits.
        head.eval()
        with torch.no_grad():
            val_logits_list: list[torch.Tensor] = []
            val_targets_list: list[torch.Tensor] = []
            for s in val_samples:
                _, _, p_log = head._eval_interaction(
                    s.state_vector.to(dev),
                    s.action_vecs.to(dev),
                    context_vec=s.context_vec.to(dev),
                    candidate_meta=s.candidate_meta.to(dev),
                )
                val_logits_list.append(p_log.detach())
                val_targets_list.append(s.target_success.to(dev).detach())
            val_logits = torch.cat(val_logits_list, dim=0)
            val_targets = torch.cat(val_targets_list, dim=0)

        for p in main_params:
            p.requires_grad_(False)
        head.log_temperature.requires_grad_(True)
        cal_opt = torch.optim.Adam([head.log_temperature], lr=0.05)
        for _ in range(int(calib_steps)):
            cal_opt.zero_grad(set_to_none=True)
            temp = head.log_temperature.exp().clamp(min=0.1, max=10.0)
            cal_loss = F.binary_cross_entropy_with_logits(val_logits / temp, val_targets)
            cal_loss.backward()
            cal_opt.step()
            with torch.no_grad():
                head.log_temperature.clamp_(min=-2.3, max=2.3)

        # Final held-out validation metrics.
        with torch.no_grad():
            all_probs: list[float] = []
            all_labels: list[float] = []
            correct = 0
            util_sum = 0.0
            for s in val_samples:
                vals, _, probs = head.forward_structured(
                    s.state_vector.to(dev),
                    s.action_vecs.to(dev),
                    context_vec=s.context_vec.to(dev),
                    candidate_meta=s.candidate_meta.to(dev),
                )
                pred_idx = int(torch.argmax(vals).item())
                if pred_idx == int(s.best_index):
                    correct += 1
                util_sum += float(s.target_utilities[pred_idx].item())
                all_probs.extend(float(v) for v in probs.tolist())
                all_labels.extend(float(v) for v in s.target_success.tolist())
            temp_val = float(head.log_temperature.exp().clamp(min=0.1, max=10.0).item())
        return {
            "val_ece": compute_ece(all_probs, all_labels),
            "val_brier": compute_brier(all_probs, all_labels),
            "val_accuracy": correct / len(val_samples),
            "val_mean_utility": util_sum / len(val_samples),
            "temperature": temp_val,
        }
    finally:
        for p in head.parameters():
            p.requires_grad_(True)
        head.train(was_training)
