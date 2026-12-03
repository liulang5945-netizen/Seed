"""Tests for N39.4.01: Multimodal Pulse Adapter, Boundary Semantics & Cutoff Verification."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from seed import Seed
from taiji.multimodal_adapter import (
    MultimodalPulseAdapter,
    physics_sensor_obs,
    spatial_coords_obs,
    tool_receipt_obs,
)
from taiji.native_cognitive_backbone import NATIVE_PRESETS
from taiji.native_runtime import TaijiNativeRuntime


@torch.no_grad()
def _next_byte_logits(rt: TaijiNativeRuntime, prompt: str) -> torch.Tensor:
    raw = list(prompt.encode("utf-8"))
    dev = rt.backbone.encoder.byte_emb.weight.device
    x = torch.tensor([raw[-rt.backbone.cfg.max_seq_bytes :]], dtype=torch.long, device=dev)
    was_training = rt.backbone.training
    rt.backbone.eval()
    try:
        logits, _, _ = rt.backbone(x, state=rt.subject_state.clone(), p_allowed=0.0)
        return cast(torch.Tensor, logits[0, -1, :].detach().float())
    finally:
        rt.backbone.train(was_training)


def test_multimodal_three_modalities_shared_state_and_boundary_semantics(
    tmp_path: Path,
) -> None:
    torch.manual_seed(401)
    rt = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"],
        state_dir=tmp_path / "rt_mm",
        subject_id="subj-mm-0",
    )
    rt.observe_and_respond("传感器初始化完成：", max_new_bytes=6, temperature=0.3)
    pre_mm_state = rt.subject_state.clone()

    obs_phys = physics_sensor_obs(
        "phys_1",
        temperature_c=88.0,
        force_n=12.5,
        pain_signal=0.8,
        env_time_s=1.0,
    )
    res_phys = rt.observe_multimodal(obs_phys)
    assert res_phys["boundary_kind"] == "event_boundary"
    assert res_phys["modality"] == "physics_sensor"
    assert res_phys["p_allowed"] == 1.0
    assert res_phys["state_delta_norm"] > 0.0
    assert rt.clock.event_seq == 1
    assert rt.clock.env_time_s == pytest.approx(1.0)
    assert rt.clock.neural_step == 2

    obs_spat = spatial_coords_obs(
        "spat_1",
        x=0.35,
        y=-0.20,
        z=0.75,
        vx=0.8,
        target_dist_m=0.12,
        env_time_s=2.5,
    )
    res_spat = rt.observe_multimodal(obs_spat)
    assert res_spat["boundary_kind"] == "event_boundary"
    assert res_spat["p_allowed"] == 1.0
    assert rt.clock.event_seq == 2
    assert rt.clock.env_time_s == pytest.approx(2.5)

    obs_tool = tool_receipt_obs(
        "tool_1",
        ok=True,
        status_code=200,
        latency_ms=15.0,
        reward=0.6,
        cost=0.1,
        env_time_s=4.0,
        action_ref="act_grab",
    )
    res_tool = rt.observe_multimodal(obs_tool)
    assert res_tool["boundary_kind"] == "event_boundary"
    assert res_tool["event"]["event_kind"] == "action_receipt"
    assert res_tool["p_allowed"] == 1.0
    assert rt.clock.event_seq == 3
    assert rt.clock.env_time_s == pytest.approx(4.0)

    # State evolved continuously rather than staying frozen or wiped.
    assert any(
        not torch.equal(a, b)
        for a, b in zip(pre_mm_state.fast_memories, rt.subject_state.fast_memories, strict=True)
    )

    # Untrusted/imagined or unauthorized multimodal pulses must never write F_mem.
    snap_f = [f.detach().clone() for f in rt.subject_state.fast_memories]
    untrusted = physics_sensor_obs(
        "phys_imag",
        temperature_c=200.0,
        pain_signal=1.0,
        env_time_s=5.0,
        source_kind="imagined_rollout",
        authorized=True,
    )
    res_imag = rt.observe_multimodal(untrusted)
    assert res_imag["p_allowed"] == 0.0
    for a, b in zip(snap_f, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(a, b)

    unauth = tool_receipt_obs(
        "tool_unauth",
        ok=False,
        error_flag=True,
        env_time_s=6.0,
        source_kind="external_receipt",
        authorized=False,
    )
    res_unauth = rt.observe_multimodal(unauth)
    assert res_unauth["p_allowed"] == 0.0
    for a, b in zip(snap_f, rt.subject_state.fast_memories, strict=True):
        assert torch.equal(a, b)

    # Session boundary preserves subject state; only explicit reset hits subject_lifecycle_boundary.
    snap_h = [h.detach().clone() for h in rt.subject_state.h_states]
    ses_keep = rt.end_session(reset_subject=False)
    assert ses_keep["boundary_kind"] == "event_boundary"
    assert ses_keep["state_preserved"] is True
    for a, b in zip(snap_h, rt.subject_state.h_states, strict=True):
        assert torch.equal(a, b)

    # Save & reload preserves multimodal_adapter and state identically.
    ckpt = tmp_path / "mm_rt.pt"
    rt.save(ckpt)
    rt2 = TaijiNativeRuntime.load(ckpt, state_dir=tmp_path / "rt_mm")
    probe_obs = physics_sensor_obs("phys_probe", temperature_c=55.0, env_time_s=7.0)
    out1 = rt.observe_multimodal(probe_obs)
    out2 = rt2.observe_multimodal(probe_obs)
    assert abs(out1["bus_norm"] - out2["bus_norm"]) <= 1e-6
    assert abs(out1["state_delta_norm"] - out2["state_delta_norm"]) <= 1e-6

    ses_reset = rt.end_session(reset_subject=True)
    assert ses_reset["boundary_kind"] == "subject_lifecycle_boundary"
    assert ses_reset["state_preserved"] is False
    assert all(float(h.abs().sum().item()) == 0.0 for h in rt.subject_state.h_states)


def test_multimodal_cutoff_ablation_proves_backbone_propagation(tmp_path: Path) -> None:
    torch.manual_seed(909)
    rt_live = TaijiNativeRuntime.from_preset(
        NATIVE_PRESETS["native_byte_tiny"], state_dir=tmp_path / "rt_live"
    )
    snap_path = tmp_path / "init_clone.pt"
    rt_live.save(snap_path)
    rt_ablated = TaijiNativeRuntime.load(snap_path, state_dir=tmp_path / "rt_abl")

    # Identical Chinese prefix before multimodal event.
    rt_live.observe_and_respond(
        "桌面上有一个传感器正在采集数据。", max_new_bytes=6, temperature=0.3
    )
    rt_ablated.observe_and_respond(
        "桌面上有一个传感器正在采集数据。", max_new_bytes=6, temperature=0.3
    )

    hot_obs = physics_sensor_obs(
        "hot_alert",
        temperature_c=95.0,
        force_n=25.0,
        contact=True,
        pain_signal=1.0,
        env_time_s=1.0,
    )
    rt_live.observe_multimodal(hot_obs, ablate=False)
    rt_ablated.observe_multimodal(hot_obs, ablate=True)

    h_diff = (rt_live.current_state_vector() - rt_ablated.current_state_vector()).norm().item()
    assert h_diff > 1e-2
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            rt_live.subject_state.fast_memories,
            rt_ablated.subject_state.fast_memories,
            strict=True,
        )
    )

    logits_live = _next_byte_logits(rt_live, "当前系统安全状态：")
    logits_abl = _next_byte_logits(rt_ablated, "当前系统安全状态：")
    assert float((logits_live - logits_abl).abs().max().item()) > 1e-3

    # Controlled binary classification probe interleaved with Chinese text: live vs ablated.
    def collect_probe_features(*, ablate_flag: bool) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[float] = []
        for idx in range(24):
            probe_rt = TaijiNativeRuntime.load(
                snap_path, state_dir=tmp_path / f"p_{ablate_flag}_{idx}"
            )
            is_hazard = (idx % 2) == 1
            text_prefix = "日常例行巡检记录：" if (idx // 2) % 2 == 0 else "工作台状态读取："
            probe_rt.observe_and_respond(text_prefix, max_new_bytes=4, temperature=0.3)
            temp = 90.0 + float(idx % 5) if is_hazard else 22.0 + float(idx % 4)
            pain = 0.9 if is_hazard else 0.0
            probe_rt.observe_multimodal(
                physics_sensor_obs(
                    f"p_{idx}", temperature_c=temp, pain_signal=pain, env_time_s=1.0
                ),
                ablate=ablate_flag,
            )
            probe_rt.observe_multimodal(
                spatial_coords_obs(
                    f"s_{idx}",
                    x=0.8 if is_hazard else 0.1,
                    y=-0.6 if is_hazard else 0.0,
                    env_time_s=2.0,
                ),
                ablate=ablate_flag,
            )
            xs.append(probe_rt.current_state_vector())
            ys.append(1.0 if is_hazard else -1.0)
        return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float32)

    x_live, y_live = collect_probe_features(ablate_flag=False)
    x_abl, y_abl = collect_probe_features(ablate_flag=True)
    eye = torch.eye(x_live.shape[1]) * 1e-2
    w_live = torch.linalg.solve(x_live[:12].T @ x_live[:12] + eye, x_live[:12].T @ y_live[:12])
    acc_live = float((((x_live[12:] @ w_live) > 0) == (y_live[12:] > 0)).float().mean().item())

    w_abl = torch.linalg.solve(x_abl[:12].T @ x_abl[:12] + eye, x_abl[:12].T @ y_abl[:12])
    acc_abl = float((((x_abl[12:] @ w_abl) > 0) == (y_abl[12:] > 0)).float().mean().item())

    assert acc_live >= 0.95
    assert acc_abl <= 0.55


def test_multimodal_gradient_flows_to_adapter_with_frozen_backbone() -> None:
    torch.manual_seed(55)
    rt = TaijiNativeRuntime.from_preset(NATIVE_PRESETS["native_byte_tiny"])
    for p in rt.backbone.parameters():
        p.requires_grad_(False)

    adapter: MultimodalPulseAdapter = rt.multimodal_adapter
    adapter.train()
    adapter.zero_grad(set_to_none=True)

    obs = tool_receipt_obs(
        "grad_tool",
        ok=True,
        latency_ms=8.0,
        reward=1.0,
        env_time_s=1.0,
    )
    pulse = adapter.encode_observation(obs, dt_s=1.0)
    u_out, next_state = rt.backbone.inject_bus_pulses(pulse, state=rt.subject_state)
    loss = u_out.pow(2).mean() + next_state.h_states[-1].pow(2).mean()
    loss.backward()

    for pname in ("in_proj.weight", "out_proj.weight", "modality_emb.weight", "pulse_scale"):
        param = dict(adapter.named_parameters())[pname]
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0

    for p in rt.backbone.parameters():
        assert p.grad is None


def test_live_cloud_best_pt_multimodal_interleaved_with_chinese_and_cutoff(
    tmp_path: Path,
) -> None:
    ckpt = Path("data/n38_native_zh_v4_l4/checkpoints/best.pt")
    if not ckpt.exists():
        pytest.skip("Migrated cloud checkpoint data/n38_native_zh_v4_l4/checkpoints/best.pt absent")

    rt_live = Seed.open_native_runtime(
        ckpt,
        state_dir=tmp_path / "live_mm",
        growth_policy_path=Path("data/taiji_ops/growth_policy.json"),
        subject_id="subj-live-n39-4",
    )
    assert rt_live.backbone.cfg.d_model == 384
    pre_backbone = {k: v.detach().clone() for k, v in rt_live.backbone.named_parameters()}

    saved_init = tmp_path / "live_init.pt"
    rt_live.save(saved_init)
    rt_abl = TaijiNativeRuntime.load(saved_init, state_dir=tmp_path / "live_mm_abl")

    for r in (rt_live, rt_abl):
        r.observe_and_respond("桌面传感器启动，准备观察：", max_new_bytes=6, temperature=0.3)

    events = [
        physics_sensor_obs("p_live", temperature_c=92.0, pain_signal=0.9, env_time_s=1.0),
        spatial_coords_obs("s_live", x=0.4, y=-0.2, z=0.8, env_time_s=2.0),
        tool_receipt_obs("t_live", ok=True, latency_ms=12.0, reward=0.5, env_time_s=3.0),
    ]
    for ev in events:
        out_live = rt_live.observe_multimodal(ev, ablate=False)
        out_abl = rt_abl.observe_multimodal(ev, ablate=True)
        assert out_live["boundary_kind"] == "event_boundary"
        assert out_abl["p_allowed"] == 0.0

    h_diff = float((rt_live.current_state_vector() - rt_abl.current_state_vector()).norm().item())
    assert h_diff > 1e-2

    logits_live = _next_byte_logits(rt_live, "检测到异常：")
    logits_abl = _next_byte_logits(rt_abl, "检测到异常：")
    assert float((logits_live - logits_abl).abs().max().item()) > 1e-3

    for name, p in rt_live.backbone.named_parameters():
        assert torch.equal(pre_backbone[name], p)

    saved_after = tmp_path / "live_mm_after.pt"
    rt_live.save(saved_after)
    rt_reloaded = TaijiNativeRuntime.load(saved_after, state_dir=tmp_path / "live_mm")
    probe = physics_sensor_obs("p_after", temperature_c=40.0, env_time_s=4.0)
    r1 = rt_live.observe_multimodal(probe)
    r2 = rt_reloaded.observe_multimodal(probe)
    assert abs(r1["bus_norm"] - r2["bus_norm"]) <= 1e-6
