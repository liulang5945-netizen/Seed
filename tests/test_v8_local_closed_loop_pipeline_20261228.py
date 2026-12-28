"""Tests for the local Taiji V8 Stage-1 closed-loop corpus & training pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import routes_chat, routes_taiji_ops, v8_runtime
from api.training import control as control_routes
from api.training import datasets as dataset_routes
from api.training import v8 as v8_routes
from seed_platform import v8_pipeline as vp


def _write_u16_ruler(path: Path, docs: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[int] = []
    for doc in docs:
        chunks.extend(doc.encode("utf-8"))
        chunks.append(vp.EOS_BYTE)
    np.asarray(chunks, dtype="<u2").tofile(path)
    return path


def _make_sample_docs(n: int = 80) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for i in range(n):
        docs.append(
            {
                "text": (
                    f"第{i:03d}号记录：河谷气象站在观测周期内记录了温度变化与风向演变，"
                    f"样本编号 {i:03d} 对应的气压数值保持平稳，适合用于字节级序列语言建模测试。"
                )
            }
        )
    return docs


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(dataset_routes.router)
    app.include_router(control_routes.router)
    app.include_router(v8_routes.router)
    app.include_router(routes_taiji_ops.router)
    app.include_router(routes_chat.router)
    return app


def test_device_planning_cpu_and_mocked_turing_and_ada() -> None:
    cpu_only = {
        "cpu_cores": 8,
        "ram_gb": 16.0,
        "cuda_available": False,
        "gpu_name": "",
        "vram_gb": 0.0,
        "cuda_capability": "",
        "cuda_bf16_supported": False,
        "cuda_tf32_supported": False,
        "cpu_bf16_supported": False,
        "recommended_device": "cpu",
        "presets": vp._build_compute_presets(
            cpu_cores=8, vram_gb=0.0, cuda_bf16_supported=False, cuda_tf32_supported=False
        ),
    }
    plan_auto = vp.resolve_v8_device_plan(device="auto", precision="auto", profile=cpu_only)
    assert plan_auto["device"] == "cpu"
    assert plan_auto["precision"] == "fp32"
    assert plan_auto["bf16"] is False
    assert plan_auto["tf32"] is False

    with pytest.raises(ValueError, match="CUDA"):
        vp.resolve_v8_device_plan(device="cuda", precision="auto", profile=cpu_only)

    with pytest.raises(ValueError, match="BF16"):
        vp.resolve_v8_device_plan(device="cpu", precision="bf16", profile=cpu_only)

    # PyTorch 2.14 reports emulated BF16 on Turing SM 7.5; guard must return False.
    fake_turing_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(major=7, minor=5),
            is_bf16_supported=lambda **kwargs: not kwargs.get("including_emulation", True)
            and False,
        )
    )
    assert vp._cuda_native_bf16_supported(fake_turing_torch) is False

    fake_turing_old_sig = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(major=7, minor=5),
            is_bf16_supported=lambda: True,
        )
    )
    assert vp._cuda_native_bf16_supported(fake_turing_old_sig) is False

    turing_profile = {
        "cpu_cores": 8,
        "ram_gb": 16.0,
        "cuda_available": True,
        "gpu_name": "Tesla T4",
        "vram_gb": 15.0,
        "cuda_capability": "7.5",
        "cuda_bf16_supported": False,
        "cuda_tf32_supported": False,
        "cpu_bf16_supported": False,
        "recommended_device": "cuda",
        "presets": vp._build_compute_presets(
            cpu_cores=8, vram_gb=15.0, cuda_bf16_supported=False, cuda_tf32_supported=False
        ),
    }
    turing_auto = vp.resolve_v8_device_plan(device="auto", precision="auto", profile=turing_profile)
    assert turing_auto["device"] == "cuda"
    assert turing_auto["precision"] == "fp32"
    assert turing_auto["bf16"] is False
    assert turing_auto["tf32"] is False

    with pytest.raises(ValueError, match="原生 BF16"):
        vp.resolve_v8_device_plan(device="cuda", precision="bf16", profile=turing_profile)

    fake_ada_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(major=8, minor=9),
            is_bf16_supported=lambda **_kwargs: True,
        )
    )
    assert vp._cuda_native_bf16_supported(fake_ada_torch) is True

    ada_profile = {
        **turing_profile,
        "gpu_name": "NVIDIA L4",
        "vram_gb": 22.0,
        "cuda_capability": "8.9",
        "cuda_bf16_supported": True,
        "cuda_tf32_supported": True,
        "presets": vp._build_compute_presets(
            cpu_cores=12, vram_gb=22.0, cuda_bf16_supported=True, cuda_tf32_supported=True
        ),
    }
    ada_auto = vp.resolve_v8_device_plan(device="auto", precision="auto", profile=ada_profile)
    assert ada_auto["device"] == "cuda"
    assert ada_auto["precision"] == "bf16"
    assert ada_auto["bf16"] is True
    assert ada_auto["tf32"] is True


def test_prepare_v8_corpus_pack_dedup_and_cross_ruler_decontam(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    # Create a frozen validation ruler with one exact doc and one prefix doc.
    exact_leak_doc = "冻结验证集中包含的一条完整参考样本，用于检验跨标尺精确防泄题过滤是否生效。"
    prefix_source = (
        "这是一段用来触发前缀近似去重防泄题检查的长中文文本内容，"
        "确保模型在训练过程中不会看到验证集里拥有相同开头一百二十字结构的句子，"
        "即便后半段措辞有所改写也必须从训练集里剔除出去。"
    ) * 2
    prefix_leak_variant = prefix_source[:150] + "但是结尾被修改成了另一个完全不同的版本。"
    _write_u16_ruler(
        data_dir / "v12_1_balanced_zh" / "val_v12_1_balanced_zh.bin",
        [exact_leak_doc, prefix_source],
    )

    clean_docs = _make_sample_docs(20)
    raw_lines = [
        json.dumps({"text": exact_leak_doc}, ensure_ascii=False),
        json.dumps({"text": prefix_leak_variant}, ensure_ascii=False),
        json.dumps(
            {"text": f"测试数据里混入提示词：{vp.EVAL_PROMPT_MARKERS[0]}，应当被剔除。"},
            ensure_ascii=False,
        ),
        json.dumps({"text": "我是 OpenAI 的模型，今天为你解答。"}, ensure_ascii=False),
        json.dumps({"text": "太短"}, ensure_ascii=False),
        json.dumps(clean_docs[0], ensure_ascii=False),
        json.dumps(clean_docs[0], ensure_ascii=False),  # exact train duplicate
    ] + [json.dumps(d, ensure_ascii=False) for d in clean_docs[1:]]
    raw_file = data_dir / "incoming.jsonl"
    raw_file.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    # Mode 1: reuse_frozen
    manifest_frozen = vp.prepare_v8_corpus_pack(
        datasets=["incoming.jsonl"],
        pack_name="frozen-check",
        val_mode="reuse_frozen",
        frozen_val_bin="v12_1_balanced_zh/val_v12_1_balanced_zh.bin",
        decontaminate_all_rulers=True,
        data_dir=data_dir,
    )
    st = manifest_frozen["stats"]
    assert st["dropped_val_leak_exact"] == 1
    assert st["dropped_val_leak_prefix"] == 1
    assert st["dropped_eval_prompt"] == 1
    assert st["dropped_noise"] == 1
    assert st["dropped_short"] == 1
    assert st["dropped_train_dup_exact"] == 1
    assert st["kept_train_docs"] == 20
    assert manifest_frozen["frozen_rulers_checked"] == [
        "v12_1_balanced_zh/val_v12_1_balanced_zh.bin"
    ]

    train_arr = np.fromfile(data_dir / manifest_frozen["train_bin"], dtype="<u2")
    assert int(train_arr[-1]) == vp.EOS_BYTE
    assert int(np.sum(train_arr == vp.EOS_BYTE)) == 20

    # Mode 2: split_new (also checks extra doc against frozen ruler)
    manifest_new = vp.prepare_v8_corpus_pack(
        datasets=["incoming.jsonl"],
        pack_name="split-new-check",
        val_mode="split_new",
        val_ratio=0.2,
        decontaminate_all_rulers=True,
        data_dir=data_dir,
    )
    assert manifest_new["val_mode"] == "split_new"
    assert manifest_new["stats"]["kept_val_docs"] >= 1
    assert manifest_new["stats"]["kept_train_docs"] >= 1
    assert manifest_new["stats"]["dropped_val_leak_exact"] == 1
    assert manifest_new["stats"]["dropped_val_leak_prefix"] == 1
    assert (data_dir / manifest_new["val_bin"]).is_file()

    # Traversal refusal
    with pytest.raises(ValueError, match="非法"):
        vp.prepare_v8_corpus_pack(datasets=["../secret.jsonl"], data_dir=data_dir)


def test_closed_loop_api_cpu_train_and_activate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    data_dir = fake_root / "data"
    data_dir.mkdir(parents=True)

    mgr = vp.V8PipelineManager(project_root=fake_root, data_dir=data_dir)
    monkeypatch.setattr(v8_routes, "get_v8_pipeline_manager", lambda: mgr)
    monkeypatch.setattr(control_routes, "get_v8_pipeline_manager", lambda: mgr)
    monkeypatch.setattr(dataset_routes, "get_external_path", lambda _name: str(data_dir))
    monkeypatch.setattr(routes_taiji_ops, "ROOT", fake_root)

    client = TestClient(_build_test_app())
    try:
        v8_runtime.deactivate_v8()

        # 1. Upload raw corpus through existing endpoint
        docs = _make_sample_docs(80)
        raw_jsonl = "\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n"
        r_up = client.post(
            "/api/train/upload_dataset",
            files={"file": ("loop_raw.jsonl", raw_jsonl.encode("utf-8"), "application/jsonl")},
        )
        assert r_up.status_code == 200

        # 2. Pack + decontaminate + split new val.bin
        r_prep = client.post(
            "/api/train/v8/prepare_corpus",
            json={
                "datasets": ["loop_raw.jsonl"],
                "pack_name": "cpu-loop",
                "val_mode": "split_new",
                "val_ratio": 0.25,
                "sync": True,
            },
        )
        assert r_prep.status_code == 200, r_prep.text
        manifest = r_prep.json()["job"]["manifest"]
        assert manifest["stats"]["kept_train_docs"] > 0
        assert manifest["stats"]["kept_val_docs"] > 0
        pack_id = manifest["pack_id"]

        # 3. Start tiny real V8 Stage-1 training subprocess on CPU
        r_start = client.post(
            "/api/train/v8/start",
            json={
                "pack_id": pack_id,
                "device": "cpu",
                "precision": "fp32",
                "steps": 3,
                "batch_size": 2,
                "seq_len": 64,
                "eval_every": 1,
                "val_batches": 1,
                "warmup_steps": 1,
                "auto_grow": False,
                "r2_protocol": True,
                "run_name": "cpu-smoke",
            },
        )
        assert r_start.status_code == 200, r_start.text

        # 4. Poll until subprocess completes
        deadline = time.monotonic() + 180.0
        final_status: dict = {}
        while time.monotonic() < deadline:
            r_st = client.get("/api/train/v8/status")
            assert r_st.status_code == 200
            final_status = r_st.json()
            run = final_status.get("run") or {}
            if run.get("status") in {"completed", "failed", "stopped"} and not run.get("active"):
                break
            time.sleep(0.5)

        run = final_status.get("run") or {}
        assert run.get("status") == "completed", f"Unexpected run status: {run}"
        assert run.get("exit_code") == 0
        assert run.get("val_loss") is not None
        assert run.get("val_bpb") is not None
        assert run.get("ctrl_val_loss") is not None
        assert run.get("best_checkpoint")
        assert run.get("latest_checkpoint")
        assert run.get("steps_done") == 3

        # 5. Trained checkpoints are discoverable and can be activated in V8 living runtime
        discovered = [c["path"] for c in final_status["checkpoints"]]
        assert run["best_checkpoint"] in discovered
        assert run["latest_checkpoint"] in discovered

        r_act = client.post(
            "/api/taiji/ops/v8/activate",
            json={"checkpoint_path": run["best_checkpoint"], "device": "cpu"},
        )
        assert r_act.status_code == 200, r_act.text
        assert r_act.json()["runtime"]["active"] is True

        r_int = client.post(
            "/api/taiji/ops/v8/interact",
            json={"prompt": "记住：闭环验证站点编号为 V8-01"},
        )
        assert r_int.status_code == 200, r_int.text
        assert r_int.json()["admitted"] is True

        # 6. Verify graceful stop via --stop-file on a longer CPU run
        r_start2 = client.post(
            "/api/train/v8/start",
            json={
                "pack_id": pack_id,
                "device": "cpu",
                "precision": "fp32",
                "steps": 50,
                "batch_size": 2,
                "seq_len": 64,
                "eval_every": 10,
                "val_batches": 1,
                "warmup_steps": 1,
                "auto_grow": False,
                "r2_protocol": True,
                "run_name": "cpu-stop-test",
            },
        )
        assert r_start2.status_code == 200, r_start2.text
        time.sleep(1.0)
        r_pause = client.post("/api/train/pause")
        assert r_pause.status_code == 200
        r_resume = client.post("/api/train/resume")
        assert r_resume.status_code == 200
        r_stop = client.post("/api/train/v8/stop")
        assert r_stop.status_code == 200

        stop_deadline = time.monotonic() + 120.0
        stopped_run: dict = {}
        while time.monotonic() < stop_deadline:
            stopped_run = client.get("/api/train/v8/status").json().get("run") or {}
            if not stopped_run.get("active"):
                break
            time.sleep(0.5)
        assert not stopped_run.get("active")
        assert stopped_run.get("exit_code") == 0
        assert stopped_run.get("status") == "stopped"
        assert stopped_run.get("latest_checkpoint")
    finally:
        if mgr.is_run_active():
            mgr.force_reset_training()
        v8_runtime.deactivate_v8()
