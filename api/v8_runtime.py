"""Product-facing runtime bridge hosting Taiji V8 (`V8LivingController`).

Exposes an explicit, opt-in, thread-safe runtime wrapper over
``Seed.open_v8_living_controller`` so `api/` and `seed_platform/` can inspect,
activate, converse with, and drive `TaijiEventGraphV8` alongside the legacy
``SeedRuntime`` without duplicating any cognitive logic in the API layer.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

# `taiji.v8` pulls numpy at import time (analytic_seed), and numpy lives in the
# `legacy` extra. The no-legacy startup contract requires `import api.app` to
# succeed without it, so these annotation-only names must stay behind
# TYPE_CHECKING and the runtime import stays inside `V8ProductRuntime.load`.
if TYPE_CHECKING:
    from taiji.v8 import V8LivingController, V8LivingControllerConfig, V8SubjectSession

logger = logging.getLogger("ApiServer.V8Runtime")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ALLOWED_ROOT_NAMES = ("data", "checkpoints", "output")
_DRIVE_NAMES = (
    "novelty_pressure",
    "consolidation_pressure",
    "conflict_uncertainty",
    "unlearning_pressure",
    "compute_fatigue",
)
_NEED_NAMES = ("novelty", "consolidation", "conflict", "unlearning", "fatigue")


def _json_safe(value: Any) -> Any:
    """Convert outcome details to strictly JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            return str(value)
    return str(value)


def _outcome_to_dict(outcome: Any) -> dict[str, Any]:
    consol_rep = getattr(outcome, "consolidation_report", None)
    unlearn_rep = getattr(outcome, "unlearning_report", None)
    return {
        "intent": str(outcome.intent),
        "chosen_option": str(outcome.chosen_option),
        "subaction": str(outcome.subaction),
        "drives": [float(x) for x in outcome.drives],
        "admitted": bool(outcome.admitted),
        "record_id": str(outcome.record_id),
        "response_text": str(outcome.response_text),
        "abstained_for_verification": bool(outcome.abstained_for_verification),
        "has_conflict": bool(outcome.has_conflict),
        "cited_record_ids": [str(x) for x in outcome.cited_record_ids],
        "verification_prompt": str(outcome.verification_prompt),
        "consolidation_status": (
            None if consol_rep is None else str(getattr(consol_rep, "status", ""))
        ),
        "unlearning_status": (
            None if unlearn_rep is None else str(getattr(unlearn_rep, "status", ""))
        ),
        "details": _json_safe(outcome.details),
    }


def _receipt_text(res: Mapping[str, Any]) -> str:
    """Format an honest Chinese status receipt for non-query living interactions."""
    intent = str(res.get("intent", ""))
    subaction = str(res.get("subaction", ""))
    record_id = str(res.get("record_id", ""))
    admitted = bool(res.get("admitted", False))
    if intent == "teach":
        if admitted:
            return f"已录入经验记录（record_id={record_id}，subaction={subaction}）。"
        return f"未录入经验记录（record_id={record_id}，subaction={subaction}）。"
    if intent == "correction":
        if admitted:
            return f"已记录更正（record_id={record_id}，subaction={subaction}）。"
        return f"未完成更正（record_id={record_id}，subaction={subaction}）。"
    if intent == "revoke":
        return f"已处理撤回请求（record_id={record_id or 'none'}，admitted={admitted}）。"
    if intent == "delete":
        return f"已处理删除请求（record_id={record_id or 'none'}，admitted={admitted}）。"
    if intent == "resolve_conflict":
        return f"已处理冲突裁定（record_id={record_id or 'none'}，resolved={admitted}）。"
    if intent == "unverified_self":
        return f"已拒绝未验证自生成经验（record_id={record_id}）。"
    return f"已执行交互（intent={intent}，subaction={subaction}，admitted={admitted}）。"


def resolve_allowed_v8_checkpoint(
    raw_path: str,
    project_root: Path | None = None,
) -> Path:
    """Validate that a checkpoint path resolves inside allowed project artifact roots."""
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError("checkpoint_path 不能为空")
    candidate = Path(text)
    if ".." in candidate.parts:
        raise ValueError("checkpoint_path 不允许包含路径穿越片段 '..'")
    root = (project_root or PROJECT_ROOT).resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    allowed_roots = [(root / name).resolve() for name in _ALLOWED_ROOT_NAMES]
    if not any(resolved.is_relative_to(base) and resolved != base for base in allowed_roots):
        raise ValueError("checkpoint_path 必须位于项目 data/、checkpoints/ 或 output/ 目录内")
    return resolved


def discover_v8_checkpoints(project_root: Path | None = None) -> list[dict[str, Any]]:
    """List discoverable V8 checkpoint candidates without loading weights."""
    root = (project_root or PROJECT_ROOT).resolve()
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    data_dir = root / "data"
    if data_dir.is_dir():
        for d in sorted(data_dir.iterdir()):
            if not d.is_dir() or "v8" not in d.name.lower():
                continue
            for fn in ("best_v8.pt", "latest_v8.pt"):
                p = d / fn
                if p.is_file() and p not in seen:
                    seen.add(p)
                    stat = p.stat()
                    found.append(
                        {
                            "path": p.relative_to(root).as_posix(),
                            "name": p.name,
                            "group": d.name,
                            "size_bytes": int(stat.st_size),
                            "mtime_epoch": int(stat.st_mtime),
                        }
                    )
        runs_dir = data_dir / "v8_runs"
        if runs_dir.is_dir():
            for run_dir in sorted(runs_dir.iterdir()):
                if not run_dir.is_dir() or run_dir.name.startswith("."):
                    continue
                for fn in ("best_v8.pt", "latest_v8.pt"):
                    p = run_dir / fn
                    if p.is_file() and p not in seen:
                        seen.add(p)
                        stat = p.stat()
                        found.append(
                            {
                                "path": p.relative_to(root).as_posix(),
                                "name": p.name,
                                "group": f"v8_runs/{run_dir.name}",
                                "size_bytes": int(stat.st_size),
                                "mtime_epoch": int(stat.st_mtime),
                            }
                        )
    ckpt_dir = root / "checkpoints"
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*v8*.pt")):
            if p.is_file() and p not in seen:
                seen.add(p)
                stat = p.stat()
                found.append(
                    {
                        "path": p.relative_to(root).as_posix(),
                        "name": p.name,
                        "group": "checkpoints",
                        "size_bytes": int(stat.st_size),
                        "mtime_epoch": int(stat.st_mtime),
                    }
                )
    found.sort(key=lambda item: (item["mtime_epoch"], item["path"]), reverse=True)
    return found


class V8ProductRuntime:
    """Thread-safe product wrapper around `V8SubjectSession` and `V8LivingController`."""

    RUNTIME_TYPE = "taiji-v8"

    def __init__(
        self,
        controller: V8LivingController,
        *,
        checkpoint_path: Path | None = None,
        checkpoint_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.controller = controller
        self.session: V8SubjectSession = controller.session
        self.checkpoint_path = checkpoint_path
        self.checkpoint_meta: dict[str, Any] = dict(checkpoint_meta or {})
        self._lock = threading.RLock()

    @classmethod
    def load(
        cls,
        checkpoint_path: Path | str,
        *,
        device: str = "cpu",
        subject_id: str = "taiji-v8-subject",
        controller_config: V8LivingControllerConfig | None = None,
    ) -> V8ProductRuntime:
        """Load a V8 capsule or session checkpoint into a live product runtime."""
        import torch

        from seed import Seed

        path = Path(checkpoint_path)
        meta: dict[str, Any] = {}
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, Mapping):
            for key in ("opt_step", "best_val_loss", "preset"):
                if key in raw:
                    meta[key] = _json_safe(raw[key])
        controller = Seed.open_v8_living_controller(
            path,
            device=device,
            subject_id=subject_id,
            config=controller_config,
        )
        return cls(controller, checkpoint_path=path, checkpoint_meta=meta)

    @property
    def name(self) -> str:
        if self.checkpoint_path is not None:
            return f"taiji-v8:{self.checkpoint_path.name}"
        return "taiji-v8:memory"

    def interact(
        self,
        prompt: str,
        *,
        source_id: str = "user",
        access_scope: str = "public",
        allowed_scopes: set[str] | None = None,
    ) -> dict[str, Any]:
        """Process one interaction through `V8LivingController`."""
        with self._lock:
            outcome = self.controller.ingest_interaction(
                prompt,
                source_id=source_id,
                access_scope=access_scope,
                allowed_scopes=allowed_scopes,
            )
            return _outcome_to_dict(outcome)

    def chat(
        self,
        prompt: str,
        *,
        history: Sequence[tuple[str, str]] | None = None,
        source_id: str = "user",
        allowed_scopes: set[str] | None = None,
    ) -> str:
        """Return text reply for chat SSE transport (query output or honest receipt)."""
        del history
        res = self.interact(
            prompt,
            source_id=source_id,
            allowed_scopes=allowed_scopes,
        )
        if res["intent"] == "query":
            if res["abstained_for_verification"]:
                return str(res["verification_prompt"])
            return str(res["response_text"])
        return _receipt_text(res)

    def tick_idle(self, *, dt: float = 1.0) -> dict[str, Any]:
        """Advance continuous time and run autonomous V8 maintenance/consolidation."""
        with self._lock:
            outcome = self.controller.tick_idle(dt=dt)
            return _outcome_to_dict(outcome)

    def homeostasis_status(self) -> dict[str, Any]:
        """Return the real 5D drive vector measured by `V8LivingController` in 0..1 units."""
        with self._lock:
            raw_drives = [float(x) for x in self.controller.compute_drives().tolist()]
            tick = int(self.session.state.event_seq)
        padded = (raw_drives + [0.0] * 5)[:5]
        return {
            "attached": True,
            "tick": tick,
            "mode": "v8_living",
            "needs": {name: padded[i] for i, name in enumerate(_NEED_NAMES)},
            "drives": {name: padded[i] for i, name in enumerate(_DRIVE_NAMES)},
        }

    def status(self) -> dict[str, Any]:
        """Return consolidated live V8 runtime telemetry."""
        with self._lock:
            return {
                "runtime_type": self.RUNTIME_TYPE,
                "active": True,
                "name": self.name,
                "subject_id": str(self.session.state.subject_id),
                "checkpoint_path": (
                    None if self.checkpoint_path is None else self.checkpoint_path.as_posix()
                ),
                "checkpoint_meta": dict(self.checkpoint_meta),
                "parameters": int(self.session.model.count_parameters()),
                "topology": _json_safe(self.session.model.topology_summary()),
                "experience_records": len(self.session.experience_ledger.records),
                "consolidation_runs": len(self.session.consolidation_history),
                "pending_unlearning": len(self.session.state.param_unlearning_required),
                "homeostasis": self.homeostasis_status(),
            }

    def save_session(self, path: str | Path) -> Path:
        """Persist full V8 session state atomically."""
        with self._lock:
            return self.session.save_session(path)


_v8_runtime: V8ProductRuntime | None = None
_v8_runtime_lock = threading.RLock()


def is_v8_active() -> bool:
    return _v8_runtime is not None


def get_v8_runtime() -> V8ProductRuntime | None:
    return _v8_runtime


def activate_v8(
    checkpoint_path: Path | str,
    *,
    device: str = "cpu",
    subject_id: str = "taiji-v8-subject",
    controller_config: V8LivingControllerConfig | None = None,
) -> V8ProductRuntime:
    """Load and activate the global V8 product runtime."""
    global _v8_runtime
    with _v8_runtime_lock:
        runtime = V8ProductRuntime.load(
            checkpoint_path,
            device=device,
            subject_id=subject_id,
            controller_config=controller_config,
        )
        _v8_runtime = runtime
        logger.info("Taiji V8 runtime activated (%s)", runtime.name)
        return runtime


def deactivate_v8() -> None:
    """Deactivate the global V8 product runtime."""
    global _v8_runtime
    with _v8_runtime_lock:
        if _v8_runtime is not None:
            logger.info("Taiji V8 runtime deactivated (%s)", _v8_runtime.name)
        _v8_runtime = None


def v8_status() -> dict[str, Any]:
    """Return status for the global V8 runtime (or inactive descriptor)."""
    runtime = _v8_runtime
    if runtime is None:
        return {"runtime_type": V8ProductRuntime.RUNTIME_TYPE, "active": False}
    return runtime.status()
