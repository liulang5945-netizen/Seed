"""Autonomous Life Heartbeat, Yieldable Streaming & Single-Writer Event Loop (`taiji-life-loop-v1`).

Provides:
  * Yieldable O(1)/byte UTF-8 streaming sessions (`start_streaming_utf8`, `step_streaming_utf8`,
    `finalize_streaming_utf8`) that never re-consume the full prompt and never split UTF-8 codepoints;
  * `QueuedRuntimeEvent` envelope preserving event ordering, external `env_time_s`, and provenance;
  * 6-mode autonomous heartbeat taxonomy (`observe / reflect / consolidate / explore / wait / sleep`)
    with strict separation between `self_expression` / `imagined_rollout` / `history_replay` and `real`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from taiji.event_contract import GoalRevisionState, TaijiEvent
from taiji.multimodal_adapter import MultimodalObservation
from taiji.native_cognitive_backbone import (
    BOS_BYTE,
    EOS_BYTE,
    NativeSubjectState,
    TaijiNativeCognitiveBackbone,
    _sample_legal_byte,
)
from taiji.reflex_system import SensoryThreatSignal
from taiji.u2_operators import utf8_mask
from taiji.utf8_state import advance_utf8

SCHEMA = "taiji-life-loop-v1"

LifeMode = Literal["observe", "reflect", "consolidate", "explore", "wait", "sleep"]


@dataclass
class StreamingGenerationSession:
    """Stateful chunk-yieldable UTF-8 streaming session (zero prompt re-prefill)."""

    session_id: str
    goal_id: str
    goal_revision: int
    max_new_bytes: int
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    cont_temp_scale: float
    repetition_penalty: float
    block_control_chars: bool
    p_allowed: float
    run_state: NativeSubjectState
    z_ctx: torch.Tensor
    f_ctx: torch.Tensor | None
    patch_buf: list[torch.Tensor]
    patch_bytes: list[int]
    tail_buf: list[int]
    total_bytes_seen: int
    generated: list[int] = field(default_factory=list)
    emitted_cursor: int = 0
    last_complete_len: int = 0
    remaining: int = 0
    lead: int = 0
    steps_done: int = 0
    done: bool = False
    cancelled: bool = False
    cancelled_reason: str = ""
    prefill_calls: int = 1
    rng_state: torch.Tensor | None = None


@dataclass(frozen=True)
class QueuedRuntimeEvent:
    """Ordered runtime event envelope drained by `TaijiNativeRuntime.advance_life_tick`."""

    event: TaijiEvent
    multimodal_obs: MultimodalObservation | None = None
    goal_update: GoalRevisionState | None = None
    receipt_data: dict[str, Any] | None = None
    text_prompt: str | None = None
    threat_signal: SensoryThreatSignal | None = None
    enqueued_ns: int | None = None


@torch.no_grad()
def start_streaming_utf8(
    backbone: TaijiNativeCognitiveBackbone,
    prompt: str,
    *,
    state: NativeSubjectState | None = None,
    session_id: str = "stream_0",
    goal_id: str = "",
    goal_revision: int = 1,
    max_new_bytes: int = 64,
    temperature: float = 0.7,
    top_k: int = 24,
    top_p: float = 0.85,
    min_p: float = 0.05,
    cont_temp_scale: float = 0.25,
    repetition_penalty: float = 1.15,
    block_control_chars: bool = True,
    p_allowed: float = 0.0,
    seed: int | None = None,
) -> StreamingGenerationSession:
    """Prefill prompt once and return a chunk-resumable `StreamingGenerationSession`."""
    was_training = backbone.training
    backbone.eval()
    try:
        raw = list(prompt.encode("utf-8")) or [BOS_BYTE]
        raw = raw[-backbone.cfg.max_seq_bytes :]
        run_state, z_ctx, f_ctx, patch_buf, patch_bytes, tail_buf = (
            backbone._prefill_streaming_rollout(
                raw,
                state.clone() if state is not None else None,
                p_allowed=float(p_allowed),
            )
        )
        rf = backbone.encoder.CONV_RECEPTIVE_FIELD
        trimmed_tail = tail_buf[-rf:]
        if seed is not None:
            gen = torch.Generator()
            gen.manual_seed(int(seed))
            rng_state = gen.get_state()
        else:
            rng_state = torch.get_rng_state()
        return StreamingGenerationSession(
            session_id=str(session_id),
            goal_id=str(goal_id),
            goal_revision=int(goal_revision),
            max_new_bytes=max(1, int(max_new_bytes)),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            min_p=float(min_p),
            cont_temp_scale=float(cont_temp_scale),
            repetition_penalty=float(repetition_penalty),
            block_control_chars=bool(block_control_chars),
            p_allowed=float(p_allowed),
            run_state=run_state.detach(),
            z_ctx=z_ctx.detach(),
            f_ctx=f_ctx.detach() if f_ctx is not None else None,
            patch_buf=[t.detach() for t in patch_buf],
            patch_bytes=list(patch_bytes),
            tail_buf=trimmed_tail,
            total_bytes_seen=len(raw),
            prefill_calls=1,
            rng_state=rng_state,
        )
    finally:
        backbone.train(was_training)


@torch.no_grad()
def step_streaming_utf8(
    backbone: TaijiNativeCognitiveBackbone,
    session: StreamingGenerationSession,
    *,
    max_chunk_bytes: int = 8,
) -> dict[str, Any]:
    """Decode up to `max_chunk_bytes` and emit only complete, non-duplicated UTF-8 text."""
    if session.done or session.cancelled:
        return {
            "new_text": "",
            "new_bytes": [],
            "done": True,
            "cancelled": bool(session.cancelled),
            "steps_done": session.steps_done,
            "total_emitted_bytes": session.emitted_cursor,
        }

    was_training = backbone.training
    backbone.eval()
    prev_rng = torch.get_rng_state()
    if session.rng_state is not None:
        torch.set_rng_state(session.rng_state)
    try:
        dev = backbone.encoder.byte_emb.weight.device
        p_sz = backbone.cfg.patch_size
        rf = backbone.encoder.CONV_RECEPTIVE_FIELD
        chunk_cap = max(1, int(max_chunk_bytes))

        for _ in range(chunk_cap):
            if session.steps_done >= session.max_new_bytes:
                session.done = True
                break
            budget = session.max_new_bytes - session.steps_done
            mask_budget = max(4, budget) if session.remaining == 0 else budget
            mask = utf8_mask(session.remaining, session.lead, mask_budget, device=dev)
            offset_t = torch.tensor(
                [(session.total_bytes_seen - 1) % p_sz], dtype=torch.long, device=dev
            )
            logits_step, _ = backbone._decode_streaming_step(
                session.patch_buf[-1], session.z_ctx, session.f_ctx, offset_t
            )
            sym = _sample_legal_byte(
                logits_step[0, 0, :],
                mask,
                temperature=session.temperature,
                top_k=session.top_k,
                top_p=session.top_p,
                min_p=session.min_p,
                remaining=session.remaining,
                lead=session.lead,
                generated=session.generated,
                cont_temp_scale=session.cont_temp_scale,
                repetition_penalty=session.repetition_penalty,
                block_control_chars=session.block_control_chars,
            )
            if sym == EOS_BYTE:
                session.done = True
                break
            next_rem, next_lead = advance_utf8(session.remaining, session.lead, sym)
            if session.remaining == 0 and (1 + next_rem) > budget:
                session.done = True
                break

            session.generated.append(sym)
            session.remaining, session.lead = next_rem, next_lead
            session.steps_done += 1
            session.total_bytes_seen += 1
            if session.remaining == 0:
                session.last_complete_len = len(session.generated)

            run_state, z_ctx, f_ctx = backbone._advance_streaming_byte(
                sym,
                session.run_state,
                session.z_ctx,
                session.f_ctx,
                session.patch_buf,
                session.patch_bytes,
                session.tail_buf,
                p_allowed=session.p_allowed,
            )
            session.run_state = run_state.detach()
            session.z_ctx = z_ctx.detach()
            session.f_ctx = f_ctx.detach() if f_ctx is not None else None
            if len(session.tail_buf) > rf:
                session.tail_buf = session.tail_buf[-rf:]

        if session.steps_done >= session.max_new_bytes:
            session.done = True

        session.rng_state = torch.get_rng_state()
        new_bytes = list(session.generated[session.emitted_cursor : session.last_complete_len])
        session.emitted_cursor = session.last_complete_len
        new_text = bytes(new_bytes).decode("utf-8")
        return {
            "new_text": new_text,
            "new_bytes": new_bytes,
            "done": bool(session.done),
            "cancelled": bool(session.cancelled),
            "steps_done": session.steps_done,
            "total_emitted_bytes": session.emitted_cursor,
        }
    finally:
        torch.set_rng_state(prev_rng)
        backbone.train(was_training)


@torch.no_grad()
def finalize_streaming_utf8(
    backbone: TaijiNativeCognitiveBackbone,
    session: StreamingGenerationSession,
) -> NativeSubjectState:
    """Flush trailing patch bytes once a streaming session finishes or is cancelled."""
    if not session.patch_buf:
        return session.run_state.detach()
    was_training = backbone.training
    backbone.eval()
    try:
        dev = backbone.encoder.byte_emb.weight.device
        pb_rem = torch.tensor([session.patch_bytes], dtype=torch.long, device=dev)
        e_rem = backbone.encoder.compress_patches(
            torch.cat(session.patch_buf, dim=1), byte_ids=pb_rem
        )
        eos_rem = torch.tensor([[EOS_BYTE in session.patch_bytes]], dtype=torch.bool, device=dev)
        _, final_state, _ = backbone._advance_patches(
            e_rem,
            session.run_state,
            patch_has_eos=eos_rem,
            p_allowed=session.p_allowed,
        )
        session.patch_buf.clear()
        return final_state.detach()
    finally:
        backbone.train(was_training)
