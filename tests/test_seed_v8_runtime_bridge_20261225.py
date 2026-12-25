"""Integration tests bridging `taiji.v8` living runtime to `seed/`, `api/`, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import routes_chat, routes_taiji_ops, v8_runtime
from seed import Seed
from seed_platform import runtime_service
from taiji.v8 import TaijiEventGraphV8, V7GraphConfig


def _tiny_v8_capsule_ckpt(path: Path, seed: int = 17) -> Path:
    torch.manual_seed(seed)
    cfg = V7GraphConfig(
        n_groups=2,
        d_model=64,
        head_dim=32,
        d_cog=32,
        u_per_group=12,
        rec_rank=8,
        n_serial_stages=1,
        n_expr_layers=1,
        n_evidence_heads=2,
        mem_k=16,
        mem_v=16,
        p_drives=5,
        work_buffer_cap=8,
        patch_size=4,
        expr_recurrence="gated_deltanet",
    )
    model = TaijiEventGraphV8(cfg)
    payload = {
        "capsule": model.export_capsule(),
        "opt_step": 42,
        "best_val_loss": 1.234,
        "preset": "tiny_test",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def _test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(routes_taiji_ops.router)
    app.include_router(routes_chat.router)
    return app


def test_seed_open_v8_session_and_controller_roundtrip(tmp_path: Path) -> None:
    ckpt = _tiny_v8_capsule_ckpt(tmp_path / "v8_capsule.pt")
    session = Seed.open_v8_session(ckpt, subject_id="subj-bridge-1")
    assert session.state.subject_id == "subj-bridge-1"
    saved = session.save_session(tmp_path / "v8_session.pt")

    controller = Seed.open_v8_living_controller(saved)
    assert controller.session.state.subject_id == "subj-bridge-1"
    out = controller.ingest_interaction("记住：晨曦城是北境主城")
    assert out.intent == "teach"
    assert out.admitted is True

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"foo": "bar"}, bad_ckpt)
    with pytest.raises(ValueError, match="unsupported Taiji V8"):
        Seed.open_v8_session(bad_ckpt)


def test_v8_product_runtime_lifecycle_and_runtime_service(tmp_path: Path) -> None:
    ckpt = _tiny_v8_capsule_ckpt(tmp_path / "best_v8.pt")
    try:
        v8_runtime.deactivate_v8()
        assert v8_runtime.is_v8_active() is False
        assert v8_runtime.v8_status() == {"runtime_type": "taiji-v8", "active": False}

        rt = v8_runtime.activate_v8(ckpt, subject_id="subj-api-1")
        assert v8_runtime.is_v8_active() is True
        assert rt.name == "taiji-v8:best_v8.pt"
        st = rt.status()
        assert st["active"] is True
        assert st["checkpoint_meta"]["opt_step"] == 42
        assert st["parameters"] > 0

        teach = rt.interact("记住：北极站代号是极光一号")
        assert teach["intent"] == "teach"
        assert teach["admitted"] is True
        receipt = rt.chat("记住：南极站代号是雪莲二号")
        assert "已录入经验记录" in receipt

        q = rt.interact("北极站代号是什么？")
        assert q["intent"] == "query"
        assert isinstance(q["response_text"], str)

        corr = rt.interact("更正：北极站代号改为极光二号")
        assert corr["intent"] == "correction"

        rev = rt.interact("撤回北极站代号")
        assert rev["intent"] == "revoke"

        idle = rt.tick_idle(dt=1.0)
        assert idle["intent"] == "idle"

        homeo = rt.homeostasis_status()
        assert homeo["attached"] is True
        assert homeo["mode"] == "v8_living"
        assert len(homeo["drives"]) == 5
        assert len(homeo["needs"]) == 5

        health = runtime_service._health_section()
        assert health["model_loaded"] is True
        assert health["is_taiji"] is True
        assert health["is_seed"] is True
        assert health["model_name"] == "taiji-v8:best_v8.pt"
        assert health["language_provider"]["provider"] == "taiji-v8"

        life = runtime_service._native_life_section()
        assert life is not None
        assert life["status"] == "taiji-v8"
        assert life["is_running"] is True
        assert set(life["drives"]) == set(homeo["drives"])
    finally:
        v8_runtime.deactivate_v8()

    assert v8_runtime.is_v8_active() is False
    assert runtime_service._native_life_section() is None


def test_resolve_allowed_v8_checkpoint_rejects_traversal_and_outside(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "data" / "v8_run").mkdir(parents=True)
    ok_file = root / "data" / "v8_run" / "best_v8.pt"
    ok_file.write_bytes(b"ok")

    resolved = v8_runtime.resolve_allowed_v8_checkpoint("data/v8_run/best_v8.pt", project_root=root)
    assert resolved == ok_file.resolve()

    discovered = v8_runtime.discover_v8_checkpoints(project_root=root)
    assert len(discovered) == 1
    assert discovered[0]["path"] == "data/v8_run/best_v8.pt"

    with pytest.raises(ValueError, match="路径穿越"):
        v8_runtime.resolve_allowed_v8_checkpoint("../secret.pt", project_root=root)

    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"no")
    with pytest.raises(ValueError, match="目录内"):
        v8_runtime.resolve_allowed_v8_checkpoint(str(outside), project_root=root)


def test_v8_api_routes_and_chat_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_root = tmp_path / "repo"
    ckpt = _tiny_v8_capsule_ckpt(fake_root / "data" / "v8_demo" / "best_v8.pt")
    monkeypatch.setattr(routes_taiji_ops, "ROOT", fake_root)

    client = TestClient(_test_app())
    try:
        v8_runtime.deactivate_v8()

        r_status = client.get("/api/taiji/ops/v8-runtime")
        assert r_status.status_code == 200
        body = r_status.json()
        assert body["runtime"]["active"] is False
        assert len(body["available_checkpoints"]) == 1

        # Inactive interact/tick must return 409
        assert client.post("/api/taiji/ops/v8/interact", json={"prompt": "你好"}).status_code == 409
        assert client.post("/api/taiji/ops/v8/tick-idle", json={"dt": 1.0}).status_code == 409

        # Traversal rejected with 400
        r_bad = client.post("/api/taiji/ops/v8/activate", json={"checkpoint_path": "../x.pt"})
        assert r_bad.status_code == 400

        # Missing inside allowed dir -> 404
        r_miss = client.post(
            "/api/taiji/ops/v8/activate", json={"checkpoint_path": "data/v8_demo/missing.pt"}
        )
        assert r_miss.status_code == 404

        # Activate valid checkpoint
        r_act = client.post(
            "/api/taiji/ops/v8/activate",
            json={"checkpoint_path": "data/v8_demo/best_v8.pt", "subject_id": "subj-http"},
        )
        assert r_act.status_code == 200
        assert r_act.json()["runtime"]["active"] is True
        assert ckpt.is_file()

        r_int = client.post("/api/taiji/ops/v8/interact", json={"prompt": "记住：测试站位于东海"})
        assert r_int.status_code == 200
        assert r_int.json()["admitted"] is True

        r_tick = client.post("/api/taiji/ops/v8/tick-idle", json={"dt": 0.5})
        assert r_tick.status_code == 200
        assert r_tick.json()["intent"] == "idle"

        # Chat SSE routes through V8 when active
        r_chat = client.post("/api/chat/stream", json={"prompt": "记住：灯塔编号是T9"})
        assert r_chat.status_code == 200
        assert "text/event-stream" in r_chat.headers["content-type"]
        data_lines = [
            line[6:]
            for line in r_chat.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert data_lines
        payload = json.loads(data_lines[-1])
        assert payload["type"] == "final"
        assert payload["data"]["runtime"] == "taiji-v8"
        assert payload["data"]["language_backend"] == "taiji-v8-native"

        r_deact = client.post("/api/taiji/ops/v8/deactivate")
        assert r_deact.status_code == 200
        assert r_deact.json()["active"] is False

        r_ov = client.get("/api/taiji/ops/overview")
        assert r_ov.status_code == 200
        assert "v8_runtime" in r_ov.json()

        r_ready = client.get("/api/taiji/ops/architecture-readiness")
        assert r_ready.status_code == 200
        assert (
            r_ready.json()["parallel_modules"]["v8_living_runtime"]["status"]
            == "wired_in_seed_and_api"
        )
    finally:
        v8_runtime.deactivate_v8()
