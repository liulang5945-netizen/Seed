"""
训练控制 API 路由
================
这些端点控制 Seed 原生训练及本地 V8 Stage-1 训练的 app_state 标志。
stop/pause/resume 设置标志（或转发给 V8 子进程），reset 紧急释放 train_lock。
"""

import logging

from fastapi import APIRouter

from seed_platform.app_state import app_state
from seed_platform.v8_pipeline import get_v8_pipeline_manager

logger = logging.getLogger("ApiServer.Training")
router = APIRouter()


@router.post("/api/train/pause")
def pause_training():
    """暂停正在进行的训练（设置标志）"""
    v8_mgr = get_v8_pipeline_manager()
    if v8_mgr.is_run_active():
        return v8_mgr.pause_training()
    if not app_state.is_training:
        return {"status": "ok", "message": "当前无训练任务"}
    app_state.pause_training_requested = True
    return {"status": "ok", "message": "训练暂停请求已发送"}


@router.post("/api/train/resume")
def resume_training():
    """恢复已暂停的训练"""
    v8_mgr = get_v8_pipeline_manager()
    if v8_mgr.is_run_active():
        return v8_mgr.resume_training()
    if not app_state.is_training:
        return {"status": "ok", "message": "当前无训练任务"}
    app_state.pause_training_requested = False
    return {"status": "ok", "message": "训练已恢复"}


@router.post("/api/train/stop")
def stop_training():
    """停止正在进行的训练"""
    v8_mgr = get_v8_pipeline_manager()
    if v8_mgr.is_run_active():
        return v8_mgr.stop_training()
    if not app_state.is_training:
        return {"status": "ok", "message": "当前无训练任务"}
    app_state.stop_training_requested = True
    # 立即释放训练锁，避免用户再次触发训练时被阻塞
    app_state.finish_training()
    return {"status": "ok", "message": "正在请求停止训练..."}


@router.post("/api/train/reset")
def force_reset_training():
    """紧急强制重置训练状态（释放 train_lock）"""
    v8_mgr = get_v8_pipeline_manager()
    if v8_mgr.is_run_active():
        res = v8_mgr.force_reset_training()
        return {
            "status": "ok",
            "message": res["message"],
            "was_training": True,
            "lock_was_held": True,
        }
    was_training = app_state.is_training
    locked = app_state.train_lock.locked()
    app_state.stop_training_requested = True
    app_state.is_training = False
    app_state.stop_training_requested = False
    app_state._trainer_ref = None
    if locked:
        try:
            app_state.train_lock.release()
        except RuntimeError as e:
            logger.debug("【force_reset_training】处理失败（非致命）: %s", e)
    logger.warning(f"训练状态已强制重置 (was_training={was_training}, lock_was_held={locked})")
    return {
        "status": "ok",
        "message": "训练状态已强制重置",
        "was_training": was_training,
        "lock_was_held": locked,
    }
