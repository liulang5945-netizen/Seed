"""Taiji V8 Stage-1 closed-loop corpus preparation and local training API."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from seed_platform.v8_pipeline import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_BYTES,
    DEFAULT_VAL_RATIO,
    get_v8_pipeline_manager,
)

logger = logging.getLogger("ApiServer.Training.V8")
router = APIRouter()


class V8AutoTrainConfig(BaseModel):
    resume_checkpoint: str | None = None
    device: str = "auto"
    precision: str = "auto"
    steps: int = 1000
    batch_size: int | None = None
    seq_len: int | None = None
    lr: float | None = None
    min_lr: float | None = None
    warmup_steps: int | None = None
    eval_every: int | None = None
    val_batches: int | None = None
    auto_grow: bool = True
    grow_max_params: int = 20_000_000
    r2_protocol: bool = True
    reset_corpus_state: bool = True
    grad_checkpoint: bool | None = None
    run_name: str = ""


class V8PrepareCorpusRequest(BaseModel):
    datasets: list[str] = Field(default_factory=list)
    pack_name: str = ""
    val_mode: str = "auto"
    frozen_val_bin: str | None = None
    decontaminate_all_rulers: bool = True
    val_ratio: float = DEFAULT_VAL_RATIO
    min_bytes: int = DEFAULT_MIN_BYTES
    max_chars: int = DEFAULT_MAX_CHARS
    seed: int = 20261228
    sync: bool = False
    auto_train: V8AutoTrainConfig | None = None


class V8StartTrainingRequest(BaseModel):
    pack_id: str | None = None
    train_bin: str | None = None
    val_bin: str | None = None
    resume_checkpoint: str | None = None
    device: str = "auto"
    precision: str = "auto"
    steps: int = 1000
    batch_size: int | None = None
    seq_len: int | None = None
    lr: float | None = None
    min_lr: float | None = None
    warmup_steps: int | None = None
    eval_every: int | None = None
    val_batches: int | None = None
    auto_grow: bool = True
    grow_max_params: int = 20_000_000
    r2_protocol: bool = True
    reset_corpus_state: bool = False
    grad_checkpoint: bool | None = None
    run_name: str = ""


@router.get("/api/train/v8/status")
def v8_pipeline_status() -> dict[str, Any]:
    """Return hardware profile, frozen rulers, packs, prep/run status, and V8 checkpoints."""
    return get_v8_pipeline_manager().status()


@router.post("/api/train/v8/prepare_corpus")
def v8_prepare_corpus(req: V8PrepareCorpusRequest) -> dict[str, Any]:
    """Deduplicate, decontaminate against frozen rulers, and pack raw corpora for V8."""
    mgr = get_v8_pipeline_manager()
    try:
        auto_cfg = req.auto_train.model_dump() if req.auto_train is not None else None
        job = mgr.prepare_corpus(
            datasets=req.datasets,
            pack_name=req.pack_name,
            val_mode=req.val_mode,
            frozen_val_bin=req.frozen_val_bin,
            decontaminate_all_rulers=req.decontaminate_all_rulers,
            val_ratio=req.val_ratio,
            min_bytes=req.min_bytes,
            max_chars=req.max_chars,
            seed=req.seed,
            sync=req.sync,
            auto_train=auto_cfg,
        )
        msg = (
            "语料打包与防泄题已完成"
            if job.get("status") == "completed"
            else "已启动语料打包与防泄题任务"
        )
        return {"status": "ok", "message": msg, "job": job}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("v8_prepare_corpus failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"语料打包失败: {exc}") from exc


@router.post("/api/train/v8/start")
def v8_start_training(req: V8StartTrainingRequest) -> dict[str, Any]:
    """Launch a managed local Taiji V8 Stage-1 training run (CPU or CUDA)."""
    mgr = get_v8_pipeline_manager()
    try:
        run = mgr.start_training(
            pack_id=req.pack_id,
            train_bin=req.train_bin,
            val_bin=req.val_bin,
            resume_checkpoint=req.resume_checkpoint,
            device=req.device,
            precision=req.precision,
            steps=req.steps,
            batch_size=req.batch_size,
            seq_len=req.seq_len,
            lr=req.lr,
            min_lr=req.min_lr,
            warmup_steps=req.warmup_steps,
            eval_every=req.eval_every,
            val_batches=req.val_batches,
            auto_grow=req.auto_grow,
            grow_max_params=req.grow_max_params,
            r2_protocol=req.r2_protocol,
            reset_corpus_state=req.reset_corpus_state,
            grad_checkpoint=req.grad_checkpoint,
            run_name=req.run_name,
        )
        msg = (
            f"已启动 V8 训练（{run['device']} / {run['precision']}，目标 {run['target_steps']} 步）"
        )
        return {"status": "ok", "message": msg, "run": run}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("v8_start_training failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"V8 训练启动失败: {exc}") from exc


@router.post("/api/train/v8/pause")
def v8_pause_training() -> dict[str, Any]:
    """Pause the active local V8 Stage-1 training subprocess."""
    return get_v8_pipeline_manager().pause_training()


@router.post("/api/train/v8/resume")
def v8_resume_training() -> dict[str, Any]:
    """Resume a paused local V8 Stage-1 training subprocess."""
    return get_v8_pipeline_manager().resume_training()


@router.post("/api/train/v8/stop")
def v8_stop_training() -> dict[str, Any]:
    """Gracefully stop the active local V8 Stage-1 training subprocess."""
    return get_v8_pipeline_manager().stop_training()


@router.delete("/api/train/v8/pack/{pack_id}")
def v8_delete_pack(pack_id: str) -> dict[str, Any]:
    """Delete a user-built corpus pack under ``data/v8_packs/``."""
    mgr = get_v8_pipeline_manager()
    try:
        return mgr.delete_pack(pack_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
