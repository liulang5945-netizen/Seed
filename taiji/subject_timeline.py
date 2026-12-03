"""Atomic subject timeline recovery with immutable checkpoints and backbone-bound optimizer state."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch

from taiji.native_cognitive_backbone import TaijiNativeCognitiveBackbone

if TYPE_CHECKING:
    from taiji.native_runtime import TaijiNativeRuntime

SCHEMA = "taiji-subject-commit-v1"
COMMIT_CKPT_NAME = "runtime_commit.pt"  # Legacy basename; manifests locate versioned checkpoints.
COMMIT_MANIFEST_NAME = "commit_manifest.json"
_COMMIT_TMP_PATTERN = re.compile(
    rf"\.(?:{re.escape(COMMIT_CKPT_NAME)}|{re.escape(COMMIT_MANIFEST_NAME)})"
    r"\.[0-9]+(?:\.[0-9a-f]{32})?\.tmp"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_param_sha256(backbone: TaijiNativeCognitiveBackbone) -> str:
    h = hashlib.sha256()
    for name, p in sorted(backbone.named_parameters()):
        pf = p.detach().float().cpu()
        s_val = round(float(pf.sum().item()), 6)
        n_val = round(float(pf.norm().item()), 6)
        line = f"{name}:{tuple(pf.shape)}:{p.dtype}:{s_val:.6f}:{n_val:.6f}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _clone_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def _move_optimizer_state_to_cpu(opt_state: dict[str, Any]) -> dict[str, Any]:
    return dict(_clone_to_cpu(opt_state))


def _optimizer_param_names(
    backbone: TaijiNativeCognitiveBackbone, optimizer: torch.optim.Optimizer
) -> list[list[str]]:
    names_by_id = {id(p): name for name, p in backbone.named_parameters()}
    groups: list[list[str]] = []
    seen: set[str] = set()
    for group in optimizer.param_groups:
        names: list[str] = []
        for parameter in group["params"]:
            name = names_by_id.get(id(parameter))
            if name is None:
                raise ValueError("optimizer_parameter_not_in_backbone")
            if name in seen:
                raise ValueError(f"optimizer_parameter_repeated: {name}")
            seen.add(name)
            names.append(name)
        groups.append(names)
    return groups


def _restore_optimizer(
    backbone: TaijiNativeCognitiveBackbone,
    optimizer: torch.optim.Optimizer,
    state: dict[str, Any],
    param_names: Any,
) -> None:
    saved_groups = state.get("param_groups")
    if (
        not isinstance(saved_groups, list)
        or not isinstance(param_names, list)
        or len(saved_groups) != len(param_names)
    ):
        raise ValueError("optimizer_param_names_missing_or_invalid")
    parameters = dict(backbone.named_parameters())
    rebound_groups: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    for group, names in zip(saved_groups, param_names, strict=True):
        if (
            not isinstance(group, dict)
            or not isinstance(group.get("params"), list)
            or not isinstance(names, list)
            or len(group["params"]) != len(names)
        ):
            raise ValueError("optimizer_param_names_invalid_group")
        rebound = []
        for param_id, name in zip(group["params"], names, strict=True):
            if (
                not isinstance(name, str)
                or name not in parameters
                or name in seen_names
                or not isinstance(param_id, int)
                or param_id in seen_ids
            ):
                raise ValueError(f"optimizer_param_names_invalid_parameter: {name!r}")
            seen_names.add(name)
            seen_ids.add(param_id)
            rebound.append(parameters[name])
        rebound_groups.append({**group, "params": rebound})
    if not isinstance(state.get("state"), dict) or not set(state["state"]).issubset(seen_ids):
        raise ValueError("optimizer_state_invalid_parameters")

    # Validate every group before replacing the caller's parameter references.
    old_groups, old_state = optimizer.param_groups, optimizer.state
    optimizer.param_groups = rebound_groups
    try:
        optimizer.load_state_dict(state)
    except Exception:
        optimizer.param_groups, optimizer.state = old_groups, old_state
        raise


def _fsync_directory(path: Path) -> None:
    # Windows file fsync is supported, but directory descriptors are not.
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class SubjectCommitManifest:
    """Integrity-checked atomic commit descriptor for a continuous subject timeline."""

    schema: str
    commit_id: int
    subject_id: str
    checkpoint_file: str
    checkpoint_sha256: str
    param_sha256: str
    topology_summary: dict[str, Any]
    tri_clock: dict[str, Any]
    committed_event_seq: int
    settled_learning_count: int
    active_goal_revisions: dict[str, int]
    ledger_action_states: dict[str, str]
    has_rng_state: bool
    has_optimizer_state: bool
    ts_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubjectCommitManifest:
        if data.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported commit manifest schema: {data.get('schema')}")
        return cls(
            schema=str(data["schema"]),
            commit_id=int(data["commit_id"]),
            subject_id=str(data["subject_id"]),
            checkpoint_file=str(data["checkpoint_file"]),
            checkpoint_sha256=str(data["checkpoint_sha256"]),
            param_sha256=str(data["param_sha256"]),
            topology_summary=dict(data.get("topology_summary", {})),
            tri_clock=dict(data.get("tri_clock", {})),
            committed_event_seq=int(data.get("committed_event_seq", 0)),
            settled_learning_count=int(data.get("settled_learning_count", 0)),
            active_goal_revisions={
                str(k): int(v) for k, v in dict(data.get("active_goal_revisions", {})).items()
            },
            ledger_action_states={
                str(k): str(v) for k, v in dict(data.get("ledger_action_states", {})).items()
            },
            has_rng_state=bool(data.get("has_rng_state", False)),
            has_optimizer_state=bool(data.get("has_optimizer_state", False)),
            ts_utc=str(data.get("ts_utc", "")),
        )


def commit_subject_timeline(
    runtime: TaijiNativeRuntime,
    state_dir: str | Path | None = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    save_rng: bool = True,
    fail_before_replace: bool = False,
) -> SubjectCommitManifest:
    """Atomically commit consistent subject state, ledger snapshot, RNG & optional optimizer."""
    resolved_dir = state_dir if state_dir is not None else runtime.state_dir
    if resolved_dir is None:
        raise ValueError(
            "state_dir must be provided either on runtime or to commit_subject_timeline"
        )
    target_dir = Path(resolved_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    next_commit_id = int(runtime.commit_id) + 1
    optimizer_names = (
        _optimizer_param_names(runtime.backbone, optimizer) if optimizer is not None else None
    )
    payload = runtime._build_save_payload(commit_id=next_commit_id)
    payload["rng_state"] = torch.get_rng_state().clone() if save_rng else None
    payload["optimizer_state"] = (
        _move_optimizer_state_to_cpu(optimizer.state_dict()) if optimizer is not None else None
    )
    payload["optimizer_param_names"] = optimizer_names

    generation = uuid4().hex
    tmp_suffix = f"{os.getpid()}.{generation}.tmp"
    tmp_ckpt = target_dir / f".{COMMIT_CKPT_NAME}.{tmp_suffix}"
    with tmp_ckpt.open("xb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    if fail_before_replace:
        raise RuntimeError("simulated_crash_before_commit_replace")

    ckpt_sha = _sha256_file(tmp_ckpt)
    ckpt_path = target_dir / f"{Path(COMMIT_CKPT_NAME).stem}.{next_commit_id}.{generation}.pt"
    # Reserve a fresh name so even a generation collision cannot overwrite an old checkpoint.
    with ckpt_path.open("xb"):
        pass
    os.replace(tmp_ckpt, ckpt_path)
    _fsync_directory(target_dir)

    manifest = SubjectCommitManifest(
        schema=SCHEMA,
        commit_id=next_commit_id,
        subject_id=runtime.subject_id,
        checkpoint_file=ckpt_path.name,
        checkpoint_sha256=ckpt_sha,
        param_sha256=_compute_param_sha256(runtime.backbone),
        topology_summary=runtime.backbone.topology_summary(),
        tri_clock=runtime.clock.to_dict(),
        committed_event_seq=int(runtime.clock.event_seq),
        settled_learning_count=len(runtime.outcome_router.settled_event_ids),
        active_goal_revisions={g.goal_id: int(g.goal_revision) for g in runtime.active_goals()},
        ledger_action_states={aid: rec.state for aid, rec in runtime.action_ledger.records.items()},
        has_rng_state=bool(save_rng),
        has_optimizer_state=(optimizer is not None),
        ts_utc=datetime.now(UTC).isoformat(),
    )
    manifest_path = target_dir / COMMIT_MANIFEST_NAME
    tmp_manifest = target_dir / f".{COMMIT_MANIFEST_NAME}.{tmp_suffix}"
    with tmp_manifest.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    # This is the only commit point; older checkpoint generations remain untouched.
    os.replace(tmp_manifest, manifest_path)
    _fsync_directory(target_dir)
    runtime.commit_id = next_commit_id
    return manifest


def recover_subject_timeline(
    runtime_cls: type[TaijiNativeRuntime],
    state_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
    restore_rng: bool = True,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[TaijiNativeRuntime, dict[str, Any]]:
    """Recover a continuous subject timeline, verifying SHA-256 and in-flight 4-boundary state."""
    target_dir = Path(state_dir)
    cleaned_tmp_files: list[str] = []
    for candidate in sorted(target_dir.glob(".*.tmp")):
        if (
            _COMMIT_TMP_PATTERN.fullmatch(candidate.name)
            and not candidate.is_symlink()
            and candidate.is_file()
        ):
            candidate.unlink()
            cleaned_tmp_files.append(candidate.name)

    manifest_path = target_dir / COMMIT_MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Commit manifest missing in {target_dir}")
    manifest = SubjectCommitManifest.from_dict(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )

    ckpt_path = target_dir / manifest.checkpoint_file
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Committed checkpoint missing: {ckpt_path}")
    actual_sha = _sha256_file(ckpt_path)
    if actual_sha != manifest.checkpoint_sha256:
        raise RuntimeError(
            f"checkpoint_sha256_mismatch: expected={manifest.checkpoint_sha256} actual={actual_sha}"
        )

    runtime = runtime_cls.load(ckpt_path, state_dir=target_dir, device=device)
    if int(runtime.commit_id) != int(manifest.commit_id):
        raise RuntimeError(
            f"commit_id_mismatch: runtime={runtime.commit_id} manifest={manifest.commit_id}"
        )
    actual_param_sha = _compute_param_sha256(runtime.backbone)
    if actual_param_sha != manifest.param_sha256:
        raise RuntimeError(
            f"param_sha256_mismatch: expected={manifest.param_sha256} actual={actual_param_sha}"
        )

    raw_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if optimizer is not None:
        if not isinstance(raw_payload.get("optimizer_state"), dict):
            raise ValueError("optimizer_state_missing_or_invalid")
        _restore_optimizer(
            runtime.backbone,
            optimizer,
            raw_payload["optimizer_state"],
            raw_payload.get("optimizer_param_names"),
        )
    if restore_rng and isinstance(raw_payload.get("rng_state"), torch.Tensor):
        torch.set_rng_state(raw_payload["rng_state"].cpu())

    in_flight = runtime.action_ledger.recover_in_flight()
    unresolved_cnt = len(runtime.unresolved_action_ids())
    runtime.drives.unresolved_outcome_tension = min(1.0, float(unresolved_cnt) / 4.0)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "commit_id": int(manifest.commit_id),
        "subject_id": runtime.subject_id,
        "committed_event_seq": int(manifest.committed_event_seq),
        "checkpoint_sha256": manifest.checkpoint_sha256,
        "cleaned_tmp_files": cleaned_tmp_files,
        "in_flight_recovery": in_flight,
        "rpo_zero_verified": True,
        "manifest": manifest.to_dict(),
    }
    return runtime, report
