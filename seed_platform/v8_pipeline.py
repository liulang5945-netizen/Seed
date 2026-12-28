"""Local Taiji V8 Stage-1 closed-loop corpus preparation & training orchestrator.

Provides one platform-owned service covering:
1. Hardware capability detection and explicit CPU / GPU (CUDA) precision planning
   (guarding Turing/Volta GPUs where PyTorch reports emulated BF16 support).
2. Raw corpus ingestion -> cleaning -> splitting -> intra-train deduplication ->
   global exact & prefix anti-leakage against the active ``val.bin`` AND frozen
   benchmark rulers -> ``uint16`` ``train.bin`` / ``val.bin`` packs with JSON manifests.
3. Managed ``scripts.training.train_v8_stage1`` subprocess lifecycle (start, pause,
   resume, graceful stop-file shutdown, force reset, live telemetry tailing) across
   both CPU and CUDA, reusing ``train_v8_stage1``'s automatic ``val`` / ``ctrl`` split.

No-legacy startup invariant: this module MUST NOT import ``numpy``, ``torch``,
``taiji``, ``seed.model``, or ``scripts.training`` at module import time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from seed_platform.app_state import app_state
from seed_platform.paths import get_external_path

logger = logging.getLogger("SeedPlatform.V8Pipeline")

EOS_BYTE = 256
PACK_SCHEMA = "taiji-v8-corpus-pack-v1"
PIPELINE_SCHEMA = "taiji-v8-pipeline-v1"
RUN_META_SCHEMA = "taiji-v8-local-run-v1"

DEFAULT_MIN_BYTES = 20
DEFAULT_MAX_CHARS = 6000
DEFAULT_NEAR_DUP_PREFIX_CHARS = 120
DEFAULT_VAL_RATIO = 0.05

SUPPORTED_RAW_SUFFIXES = frozenset({".jsonl", ".ndjson", ".json", ".txt", ".text", ".md", ".csv"})
_JSONL_SUFFIXES = frozenset({".jsonl", ".ndjson"})
_SKIPPED_SCAN_DIRS = frozenset(
    {
        "__pycache__",
        ".git",
        ".ipynb_checkpoints",
        "logs",
        "turn_records",
        "memory",
        "v8_runs",
    }
)

# Canonical frozen benchmark rulers (in priority order) relative to external data/.
CANONICAL_FROZEN_RULERS: tuple[str, ...] = (
    "v12_1_balanced_zh/val_v12_1_balanced_zh.bin",
    "v12_hq_zh/val_v12_hq_zh.bin",
    "v11_long_zh/val_v11_long_zh.bin",
    "colab_l4_bundle_v10/val_v10_curriculum_zh.bin",
    "colab_l4_bundle_v10/val_v9_clean_curriculum_zh.bin",
    "colab_l4_bundle_v10/val_v7_1_clean.bin",
)

# Pre-built canonical training pairs exposed as read-only packs if present on disk.
CANONICAL_PREBUILT_PACKS: tuple[tuple[str, str, str, str], ...] = (
    (
        "canonical:v12_1_balanced_zh",
        "v12.1 平衡中文 (2.0B)",
        "v12_1_balanced_zh/train_v12_1_balanced_zh.bin",
        "v12_1_balanced_zh/val_v12_1_balanced_zh.bin",
    ),
    (
        "canonical:v12_hq_zh",
        "v12 高质量中文 (1.5B)",
        "v12_hq_zh/train_v12_hq_zh.bin",
        "v12_hq_zh/val_v12_hq_zh.bin",
    ),
    (
        "canonical:v11_long_zh",
        "v11 长训中文 (2.0B)",
        "v11_long_zh/train_v11_long_zh.bin",
        "v11_long_zh/val_v11_long_zh.bin",
    ),
)

# Exact 8 capability-suite prompts synced with build_v9_curriculum_zh_bin.EVAL_PROMPT_MARKERS.
EVAL_PROMPT_MARKERS: tuple[str, ...] = (
    "秋天到了，院子里的枫叶",
    "北京是中国的首都，位于",
    "问：太阳为什么从东边升起？\n答：",
    "计算：12 + 25 = ",
    "如果外面正在下大雨，出门时应该带",
    "小明今年8岁，小红今年10岁，小刚今年12岁。请问小明今年几岁？答：",
    "The quick brown fox jumps over",
    "def add(a, b):\n    return ",
)

_BOILERPLATE_LINE_RE = re.compile(r"^(?:作者|来源|出处)\s*[：:].*$")
_EXTERNAL_PERSONA_PATTERNS = (
    "ChatGPT",
    "OpenAI",
    "Anthropic",
    "Claude",
    "DeepSeek",
    "通义千问",
    "文心一言",
    "作为一个人工智能助手",
    "as an AI language model",
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[。！？!?；;…]+[”’」』）)\"']*|\.(?=\s|$)")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_DEVICES = frozenset({"auto", "cpu", "cuda"})
_ALLOWED_PRECISIONS = frozenset({"auto", "fp32", "bf16"})
_ALLOWED_VAL_MODES = frozenset({"auto", "reuse_frozen", "split_new"})

_DECONTAM_CACHE_LOCK = threading.Lock()
_DECONTAM_CACHE: dict[tuple[str, int, int, int], tuple[frozenset[bytes], frozenset[int], int]] = {}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(raw: str, *, fallback: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", str(raw or "").strip()).strip("-._")
    return cleaned[:48] if cleaned else fallback


def _data_root(data_dir: Path | None = None) -> Path:
    return (data_dir if data_dir is not None else Path(get_external_path("data"))).resolve()


def _packs_dir(data_dir: Path | None = None) -> Path:
    return _data_root(data_dir) / "v8_packs"


def _runs_dir(data_dir: Path | None = None) -> Path:
    return _data_root(data_dir) / "v8_runs"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _exact_key(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _prefix_key(text: str, prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS) -> int:
    norm = "".join(text.split())[:prefix_chars]
    if not norm:
        return 0
    return int.from_bytes(
        hashlib.blake2b(norm.encode("utf-8", "ignore"), digest_size=8).digest(),
        "little",
    )


def _normalize_doc_text(raw: str) -> str:
    txt = (
        raw.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    lines = [ln.rstrip() for ln in txt.split("\n")]
    while lines and (not lines[0].strip() or _BOILERPLATE_LINE_RE.match(lines[0].strip())):
        lines.pop(0)
    return re.sub(r"\n+", "\n", "\n".join(ln for ln in lines if ln.strip())).strip()


def _split_long_doc(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [text] if text else []
    chunks: list[str] = []
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    cur = ""
    for para in paragraphs:
        if len(para) <= max_chars:
            candidate = f"{cur}\n{para}" if cur else para
            if len(candidate) <= max_chars:
                cur = candidate
            else:
                if cur:
                    chunks.append(cur)
                cur = para
            continue
        if cur:
            chunks.append(cur)
            cur = ""
        # Split oversized paragraph on sentence boundaries first, then hard-slice fallback.
        pos = 0
        while pos < len(para):
            end = min(len(para), pos + max_chars)
            if end < len(para):
                window = para[pos:end]
                best = -1
                for match in _SENTENCE_BOUNDARY_RE.finditer(window):
                    if match.end() >= max(1, max_chars // 4):
                        best = match.end()
                if best > 0:
                    end = pos + best
            piece = para[pos:end].strip()
            if piece:
                chunks.append(piece)
            pos = end
    if cur:
        chunks.append(cur)
    return chunks


def _doc_noise_reason(text: str) -> str | None:
    for pat in _EXTERNAL_PERSONA_PATTERNS:
        if pat in text:
            return "external_persona"
    if "课程过程：" in text:
        return "teacher_script"
    for marker in EVAL_PROMPT_MARKERS:
        if marker in text:
            return "eval_prompt"
    return None


def _iter_raw_documents(path: Path, *, max_chars: int) -> Iterator[str]:
    """Stream cleaned raw UTF-8 documents without importing seed/torch/numpy."""
    suffix = path.suffix.lower()
    if suffix in _JSONL_SUFFIXES:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, Mapping):
                    raw = record.get("text")
                    if isinstance(raw, str) and raw.strip():
                        yield from _split_long_doc(_normalize_doc_text(raw), max_chars)
        return

    if suffix == ".json":
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            payload = json.load(fh)
        records = payload if isinstance(payload, list) else [payload]
        for record in records:
            if isinstance(record, Mapping):
                raw = record.get("text")
                if isinstance(raw, str) and raw.strip():
                    yield from _split_long_doc(_normalize_doc_text(raw), max_chars)
        return

    # Plain-text / markdown / csv: split on blank lines so single uploads become many docs.
    raw_content = path.read_text(encoding="utf-8", errors="replace")
    normalized = raw_content.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n+", normalized)
    for block in blocks:
        doc = _normalize_doc_text(block)
        if doc:
            yield from _split_long_doc(doc, max_chars)


def _encode_doc_u16_bytes(text: str) -> bytes:
    """Encode UTF-8 bytes + EOS_BYTE (256) as little-endian uint16 bytes."""
    import numpy as np

    raw = text.encode("utf-8", errors="ignore")
    arr = np.empty(len(raw) + 1, dtype="<u2")
    if raw:
        arr[:-1] = np.frombuffer(raw, dtype=np.uint8)
    arr[-1] = EOS_BYTE
    return arr.tobytes()


def _val_ctrl_disjoint(val_tokens: int, seq_len: int) -> bool:
    n = int(val_tokens)
    split = int(n * 0.7)
    min_req = int(seq_len) + 2
    return split >= min_req and (n - split) >= min_req


def _resolve_relative_data_path(raw: str, *, root: Path, must_exist: bool = True) -> Path:
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        raise ValueError("路径不能为空")
    candidate = Path(text)
    if candidate.is_absolute() or ".." in candidate.parts or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"非法相对路径: {raw}")
    # Allow callers that pass either "data/foo.jsonl" or "foo.jsonl".
    rel = candidate
    if rel.parts and rel.parts[0] == "data":
        rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else Path()
    if not rel.parts:
        raise ValueError(f"非法相对路径: {raw}")
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"路径超出 data/ 目录: {raw}")
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"文件不存在: {raw}")
    return resolved


def _resolve_pack_dir(pack_id: str, *, root: Path) -> Path:
    text = str(pack_id or "").strip()
    if not text or "/" in text or "\\" in text or ".." in text or ":" in text:
        raise ValueError(f"非法 pack_id: {pack_id}")
    if text.startswith("."):
        raise ValueError(f"非法 pack_id: {pack_id}")
    packs_root = _packs_dir(root).resolve()
    resolved = (packs_root / text).resolve()
    if not resolved.is_relative_to(packs_root) or resolved == packs_root:
        raise ValueError(f"pack_id 超出 v8_packs 目录: {pack_id}")
    return resolved


def _read_ram_gb() -> float:
    try:
        import platform

        if platform.system() == "Windows":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 1)
        if Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        pass
    return 0.0


def _cuda_native_bf16_supported(torch_mod: Any) -> bool:
    """True only when CUDA has hardware-native BF16 (compute capability >= 8.0)."""
    try:
        if not torch_mod.cuda.is_available():
            return False
        props = torch_mod.cuda.get_device_properties(0)
        major = int(getattr(props, "major", 0))
        if major < 8:
            return False
        fn = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(including_emulation=False))
        except TypeError:
            return bool(fn())
    except Exception:
        return False


def _build_compute_presets(
    *,
    cpu_cores: int,
    vram_gb: float,
    cuda_bf16_supported: bool,
    cuda_tf32_supported: bool,
) -> dict[str, dict[str, Any]]:
    cpu_threads = max(1, min(12, cpu_cores - 1 if cpu_cores > 1 else 1))
    if vram_gb >= 20.0:
        cuda_bs = 48
    elif vram_gb >= 11.0:
        cuda_bs = 32
    elif vram_gb >= 7.0:
        cuda_bs = 16
    else:
        cuda_bs = 8
    cuda_seq_len = 1024 if vram_gb >= 14.0 else 512
    return {
        "cpu": {
            "device": "cpu",
            "precision": "fp32",
            "bf16": False,
            "tf32": False,
            "threads": cpu_threads,
            "batch_size": 4,
            "seq_len": 256,
            "steps": 1000,
            "eval_every": 50,
            "val_batches": 4,
            "lr": 3e-4,
            "min_lr": 3e-5,
            "warmup_steps": 50,
            "grad_checkpoint": False,
        },
        "cuda": {
            "device": "cuda",
            "precision": "bf16" if cuda_bf16_supported else "fp32",
            "bf16": cuda_bf16_supported,
            "tf32": cuda_tf32_supported,
            "threads": 0,
            "batch_size": cuda_bs,
            "seq_len": cuda_seq_len,
            "steps": 4000,
            "eval_every": 100,
            "val_batches": 8,
            "lr": 2e-4,
            "min_lr": 2e-5,
            "warmup_steps": 150,
            "grad_checkpoint": bool(vram_gb > 0.0 and vram_gb <= 16.5),
        },
    }


def detect_v8_compute_profile() -> dict[str, Any]:
    """Probe CPU and CUDA capabilities and compute safe CPU/GPU training presets."""
    cpu_cores = max(1, int(os.cpu_count() or 1))
    ram_gb = _read_ram_gb()
    cuda_available = False
    gpu_name = ""
    vram_gb = 0.0
    cuda_major = 0
    cuda_minor = 0
    cuda_capability = ""
    cuda_bf16_supported = False
    cuda_tf32_supported = False
    cpu_bf16_supported = False

    try:
        import torch

        cpu_bf16_fn = getattr(torch.cpu, "is_bf16_supported", None)
        cpu_bf16_supported = bool(cpu_bf16_fn()) if callable(cpu_bf16_fn) else False
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            total_bytes = int(getattr(props, "total_memory", getattr(props, "total_mem", 0)))
            vram_gb = round(total_bytes / (1024**3), 1)
            cuda_major = int(getattr(props, "major", 0))
            cuda_minor = int(getattr(props, "minor", 0))
            cuda_capability = f"{cuda_major}.{cuda_minor}" if cuda_major > 0 else ""
            cuda_tf32_supported = cuda_major >= 8
            cuda_bf16_supported = _cuda_native_bf16_supported(torch)
    except Exception as exc:
        logger.debug("v8 compute probe degraded: %s", exc)

    recommended_device = "cuda" if cuda_available else "cpu"
    presets = _build_compute_presets(
        cpu_cores=cpu_cores,
        vram_gb=vram_gb,
        cuda_bf16_supported=cuda_bf16_supported,
        cuda_tf32_supported=cuda_tf32_supported,
    )
    return {
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_major": cuda_major,
        "cuda_minor": cuda_minor,
        "cuda_capability": cuda_capability,
        "cuda_bf16_supported": cuda_bf16_supported,
        "cuda_tf32_supported": cuda_tf32_supported,
        "cpu_bf16_supported": cpu_bf16_supported,
        "recommended_device": recommended_device,
        "presets": presets,
    }


def resolve_v8_device_plan(
    *,
    device: str = "auto",
    precision: str = "auto",
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate requested device/precision against actual CPU/CUDA hardware."""
    req_dev = str(device or "auto").strip().lower()
    req_prec = str(precision or "auto").strip().lower()
    if req_dev not in _ALLOWED_DEVICES:
        raise ValueError(f"不支持的设备选项: {device}（可选 auto / cpu / cuda）")
    if req_prec not in _ALLOWED_PRECISIONS:
        raise ValueError(f"不支持的精度选项: {precision}（可选 auto / fp32 / bf16）")

    hw = dict(profile) if profile is not None else detect_v8_compute_profile()
    cuda_ok = bool(hw.get("cuda_available", False))
    cuda_bf16_ok = bool(hw.get("cuda_bf16_supported", False))
    cuda_tf32_ok = bool(hw.get("cuda_tf32_supported", False))
    cpu_bf16_ok = bool(hw.get("cpu_bf16_supported", False))
    cap = str(hw.get("cuda_capability", "") or "")
    presets = hw.get("presets") if isinstance(hw.get("presets"), Mapping) else {}

    if req_dev == "cuda":
        if not cuda_ok:
            raise ValueError("请求了 GPU (CUDA)，但当前环境未检测到可用 CUDA 设备")
        resolved_dev = "cuda"
    elif req_dev == "cpu":
        resolved_dev = "cpu"
    else:
        resolved_dev = "cuda" if cuda_ok else "cpu"

    if resolved_dev == "cuda":
        if req_prec == "bf16":
            if not cuda_bf16_ok:
                cap_label = f" (SM {cap})" if cap else ""
                raise ValueError(f"当前 CUDA 设备{cap_label}不支持原生 BF16，请改用 fp32 或 auto")
            use_bf16 = True
            use_tf32 = cuda_tf32_ok
            resolved_prec = "bf16"
            reason = f"CUDA 原生 BF16 + TF32（SM {cap}）"
        elif req_prec == "fp32":
            use_bf16 = False
            use_tf32 = False
            resolved_prec = "fp32"
            reason = "CUDA FP32（用户指定）"
        else:
            use_bf16 = cuda_bf16_ok
            use_tf32 = cuda_tf32_ok
            resolved_prec = "bf16" if use_bf16 else "fp32"
            if use_bf16:
                reason = f"auto 选择 CUDA 原生 BF16（SM {cap}）"
            else:
                reason = (
                    f"auto 回退 CUDA FP32（SM {cap or 'unknown'} 不支持原生 BF16，避免模拟降速）"
                )
        threads = 0
    else:
        if req_prec == "bf16":
            if not cpu_bf16_ok:
                raise ValueError("当前 CPU 不支持原生 BF16，请改用 fp32 或 auto")
            use_bf16 = True
            resolved_prec = "bf16"
            reason = "CPU 原生 BF16（用户指定）"
        else:
            use_bf16 = False
            resolved_prec = "fp32"
            reason = "CPU FP32"
        use_tf32 = False
        cpu_preset = presets.get("cpu") if isinstance(presets.get("cpu"), Mapping) else {}
        threads = int(cpu_preset.get("threads", max(1, min(12, int(os.cpu_count() or 1)))))

    return {
        "requested_device": req_dev,
        "requested_precision": req_prec,
        "device": resolved_dev,
        "precision": resolved_prec,
        "bf16": bool(use_bf16),
        "tf32": bool(use_tf32),
        "threads": int(threads),
        "cuda_capability": cap,
        "reason": reason,
    }


def discover_frozen_rulers(data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Discover frozen ``val*.bin`` rulers under external ``data/``."""
    root = _data_root(data_dir)
    if not root.is_dir():
        return []

    found_paths: list[Path] = []
    seen: set[Path] = set()

    for rel in CANONICAL_FROZEN_RULERS:
        p = (root / rel).resolve()
        if p.is_file() and p.is_relative_to(root) and p not in seen:
            seen.add(p)
            found_paths.append(p)

    # Discover additional val*.bin files (depth <= 3, excluding temp/hidden/run dirs).
    extras: list[tuple[float, Path]] = []
    for current, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(current, root)
        depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
        if depth >= 3:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SKIPPED_SCAN_DIRS and not d.startswith(".")
            )
        for fn in filenames:
            low = fn.lower()
            if not (low.startswith("val") and low.endswith(".bin")):
                continue
            p = (Path(current) / fn).resolve()
            if p not in seen and p.is_file():
                try:
                    mtime = p.stat().st_mtime
                except OSError:
                    continue
                seen.add(p)
                extras.append((mtime, p))

    extras.sort(key=lambda item: item[0], reverse=True)
    for _mtime, p in extras:
        found_paths.append(p)

    out: list[dict[str, Any]] = []
    for p in found_paths:
        try:
            st = p.stat()
        except OSError:
            continue
        out.append(
            {
                "path": p.relative_to(root).as_posix(),
                "name": p.name,
                "size_bytes": int(st.st_size),
                "token_count": int(st.st_size // 2),
                "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        )
    return out


def _extract_bin_decontam_keys(
    bin_path: Path,
    *,
    near_dup_prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
) -> tuple[frozenset[bytes], frozenset[int], int]:
    """Read exact & prefix decontamination keys from a uint16 EOS-delimited ``.bin``."""
    import numpy as np

    resolved = bin_path.resolve()
    st = resolved.stat()
    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size), int(near_dup_prefix_chars))
    with _DECONTAM_CACHE_LOCK:
        cached = _DECONTAM_CACHE.get(cache_key)
        if cached is not None:
            return cached

    arr = np.fromfile(resolved, dtype="<u2")
    eos_positions = np.flatnonzero(arr == EOS_BYTE)
    exact_set: set[bytes] = set()
    prefix_set: set[int] = set()
    start = 0
    doc_count = 0

    for pos in eos_positions:
        end = int(pos)
        if end > start:
            doc_bytes = arr[start:end].astype(np.uint8).tobytes()
            if doc_bytes:
                exact_set.add(_exact_key(doc_bytes))
                txt = doc_bytes.decode("utf-8", errors="ignore")
                pk = _prefix_key(txt, near_dup_prefix_chars)
                if pk:
                    prefix_set.add(pk)
                doc_count += 1
        start = end + 1

    # Handle trailing non-EOS-terminated segment if present.
    if start < int(arr.shape[0]):
        doc_bytes = arr[start:].astype(np.uint8).tobytes()
        if doc_bytes:
            exact_set.add(_exact_key(doc_bytes))
            txt = doc_bytes.decode("utf-8", errors="ignore")
            pk = _prefix_key(txt, near_dup_prefix_chars)
            if pk:
                prefix_set.add(pk)
            doc_count += 1

    result = (frozenset(exact_set), frozenset(prefix_set), doc_count)
    with _DECONTAM_CACHE_LOCK:
        _DECONTAM_CACHE[cache_key] = result
    return result


def _collect_pack_decontam(
    *,
    active_val_path: Path,
    root: Path,
    decontaminate_all_rulers: bool,
    near_dup_prefix_chars: int,
) -> tuple[set[bytes], set[int], list[str], dict[str, int]]:
    val_exact: set[bytes] = set()
    val_prefix: set[int] = set()
    checked_paths: list[Path] = [active_val_path.resolve()]
    if decontaminate_all_rulers:
        for ruler in discover_frozen_rulers(root):
            rp = (root / ruler["path"]).resolve()
            if rp.is_file() and rp not in checked_paths:
                checked_paths.append(rp)

    checked_labels: list[str] = []
    ruler_docs: dict[str, int] = {}
    for p in checked_paths:
        ex, pre, cnt = _extract_bin_decontam_keys(p, near_dup_prefix_chars=near_dup_prefix_chars)
        val_exact.update(ex)
        val_prefix.update(pre)
        label = p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name
        checked_labels.append(label)
        ruler_docs[label] = cnt
    return val_exact, val_prefix, checked_labels, ruler_docs


def _deterministic_val_decision(exact_key: bytes, *, val_ratio: float, seed: int) -> bool:
    digest = hashlib.blake2b(f"{seed}:".encode("ascii") + exact_key, digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") / float(1 << 64)
    return bucket < val_ratio


def prepare_v8_corpus_pack(
    *,
    datasets: Sequence[str],
    pack_name: str = "",
    val_mode: str = "auto",
    frozen_val_bin: str | None = None,
    decontaminate_all_rulers: bool = True,
    val_ratio: float = DEFAULT_VAL_RATIO,
    min_bytes: int = DEFAULT_MIN_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
    seed: int = 20261228,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a deduplicated, cross-ruler-decontaminated V8 uint16 corpus pack."""
    if not datasets:
        raise ValueError("请至少选择一个原始语料文件")
    mode = str(val_mode or "auto").strip().lower()
    if mode not in _ALLOWED_VAL_MODES:
        raise ValueError(f"不支持的验证集模式: {val_mode}（可选 auto / reuse_frozen / split_new）")

    root = _data_root(data_dir)
    source_paths: list[Path] = []
    source_rels: list[str] = []
    seen_sources: set[Path] = set()
    for raw_name in datasets:
        resolved = _resolve_relative_data_path(raw_name, root=root, must_exist=True)
        if resolved.suffix.lower() not in SUPPORTED_RAW_SUFFIXES:
            raise ValueError(f"不支持的语料后缀: {resolved.name}")
        if resolved not in seen_sources:
            seen_sources.add(resolved)
            source_paths.append(resolved)
            source_rels.append(resolved.relative_to(root).as_posix())

    eff_val_ratio = max(0.01, min(0.30, float(val_ratio)))
    eff_min_bytes = max(1, int(min_bytes))
    eff_max_chars = max(128, int(max_chars))
    eff_prefix_chars = max(16, int(near_dup_prefix_chars))

    discovered_rulers = discover_frozen_rulers(root)
    if mode == "auto":
        mode = "reuse_frozen" if (frozen_val_bin or discovered_rulers) else "split_new"

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = _slugify(pack_name or Path(source_rels[0]).stem, fallback="pack")
    pack_id = f"{stamp}-{slug}"
    pack_dir = _packs_dir(root) / pack_id
    counter = 1
    while pack_dir.exists():
        pack_id = f"{stamp}-{slug}-{counter}"
        pack_dir = _packs_dir(root) / pack_id
        counter += 1
    pack_dir.mkdir(parents=True, exist_ok=True)

    train_tmp = pack_dir / "train.bin.tmp"
    train_path = pack_dir / "train.bin"
    val_tmp = pack_dir / "val.bin.tmp"
    val_pack_path = pack_dir / "val.bin"
    manifest_path = pack_dir / "manifest.json"

    stats: dict[str, int] = {
        "raw_docs": 0,
        "dropped_short": 0,
        "dropped_noise": 0,
        "dropped_eval_prompt": 0,
        "dropped_val_leak_exact": 0,
        "dropped_val_leak_prefix": 0,
        "dropped_train_dup_exact": 0,
        "dropped_train_dup_prefix": 0,
        "kept_train_docs": 0,
        "kept_val_docs": 0,
        "train_tokens": 0,
        "val_tokens": 0,
    }

    try:
        if mode == "reuse_frozen":
            if frozen_val_bin and str(frozen_val_bin).strip():
                active_val_path = _resolve_relative_data_path(
                    frozen_val_bin, root=root, must_exist=True
                )
            elif discovered_rulers:
                active_val_path = (root / discovered_rulers[0]["path"]).resolve()
            else:
                raise ValueError("未找到可用的冻结 val.bin 标尺，请切换为 split_new")
            if active_val_path.suffix.lower() != ".bin" or active_val_path.stat().st_size < 2:
                raise ValueError(f"冻结验证集无效: {active_val_path.name}")
            val_bin_out = active_val_path
            val_exact, val_prefix, checked_rulers, ruler_docs = _collect_pack_decontam(
                active_val_path=active_val_path,
                root=root,
                decontaminate_all_rulers=bool(decontaminate_all_rulers),
                near_dup_prefix_chars=eff_prefix_chars,
            )
            stats["kept_val_docs"] = int(
                ruler_docs.get(active_val_path.relative_to(root).as_posix(), 0)
            )
            train_exact_seen: set[bytes] = set()
            train_prefix_seen: set[int] = set()
            with train_tmp.open("wb") as out_fh:
                for src in source_paths:
                    for doc in _iter_raw_documents(src, max_chars=eff_max_chars):
                        stats["raw_docs"] += 1
                        noise = _doc_noise_reason(doc)
                        if noise == "eval_prompt":
                            stats["dropped_eval_prompt"] += 1
                            continue
                        if noise is not None:
                            stats["dropped_noise"] += 1
                            continue
                        raw_bytes = doc.encode("utf-8", errors="ignore")
                        if len(raw_bytes) < eff_min_bytes:
                            stats["dropped_short"] += 1
                            continue
                        ex_key = _exact_key(raw_bytes)
                        pre_key = _prefix_key(doc, eff_prefix_chars)
                        if ex_key in val_exact:
                            stats["dropped_val_leak_exact"] += 1
                            continue
                        if pre_key and pre_key in val_prefix:
                            stats["dropped_val_leak_prefix"] += 1
                            continue
                        if ex_key in train_exact_seen:
                            stats["dropped_train_dup_exact"] += 1
                            continue
                        if pre_key and pre_key in train_prefix_seen:
                            stats["dropped_train_dup_prefix"] += 1
                            continue
                        train_exact_seen.add(ex_key)
                        if pre_key:
                            train_prefix_seen.add(pre_key)
                        encoded = _encode_doc_u16_bytes(doc)
                        out_fh.write(encoded)
                        stats["kept_train_docs"] += 1
                        stats["train_tokens"] += len(encoded) // 2
            if stats["kept_train_docs"] < 1:
                raise ValueError("去重与防泄题后未剩余任何可用训练文档")
        else:
            # split_new: collect unique clean docs first, partition deterministically, write val.bin
            # before filtering train against active val.bin + optional frozen rulers.
            candidates: list[tuple[str, bytes, bytes, int]] = []
            seen_exact: set[bytes] = set()
            seen_prefix: set[int] = set()
            for src in source_paths:
                for doc in _iter_raw_documents(src, max_chars=eff_max_chars):
                    stats["raw_docs"] += 1
                    noise = _doc_noise_reason(doc)
                    if noise == "eval_prompt":
                        stats["dropped_eval_prompt"] += 1
                        continue
                    if noise is not None:
                        stats["dropped_noise"] += 1
                        continue
                    raw_bytes = doc.encode("utf-8", errors="ignore")
                    if len(raw_bytes) < eff_min_bytes:
                        stats["dropped_short"] += 1
                        continue
                    ex_key = _exact_key(raw_bytes)
                    pre_key = _prefix_key(doc, eff_prefix_chars)
                    if ex_key in seen_exact:
                        stats["dropped_train_dup_exact"] += 1
                        continue
                    if pre_key and pre_key in seen_prefix:
                        stats["dropped_train_dup_prefix"] += 1
                        continue
                    seen_exact.add(ex_key)
                    if pre_key:
                        seen_prefix.add(pre_key)
                    candidates.append((doc, raw_bytes, ex_key, pre_key))

            if len(candidates) < 2:
                raise ValueError(
                    f"新切分验证集至少需要 2 条有效去重文档，当前仅剩 {len(candidates)} 条"
                )

            val_candidates: list[tuple[str, bytes, bytes, int]] = []
            train_candidates: list[tuple[str, bytes, bytes, int]] = []
            for item in candidates:
                if _deterministic_val_decision(item[2], val_ratio=eff_val_ratio, seed=int(seed)):
                    val_candidates.append(item)
                else:
                    train_candidates.append(item)
            if not val_candidates:
                val_candidates.append(train_candidates.pop())
            elif not train_candidates:
                train_candidates.append(val_candidates.pop())

            # Write new val.bin first.
            with val_tmp.open("wb") as val_fh:
                for doc, _rb, _ek, _pk in val_candidates:
                    encoded = _encode_doc_u16_bytes(doc)
                    val_fh.write(encoded)
                    stats["kept_val_docs"] += 1
                    stats["val_tokens"] += len(encoded) // 2
            os.replace(val_tmp, val_pack_path)
            val_bin_out = val_pack_path

            val_exact, val_prefix, checked_rulers, ruler_docs = _collect_pack_decontam(
                active_val_path=val_pack_path,
                root=root,
                decontaminate_all_rulers=bool(decontaminate_all_rulers),
                near_dup_prefix_chars=eff_prefix_chars,
            )

            with train_tmp.open("wb") as out_fh:
                for doc, _rb, ex_key, pre_key in train_candidates:
                    if ex_key in val_exact:
                        stats["dropped_val_leak_exact"] += 1
                        continue
                    if pre_key and pre_key in val_prefix:
                        stats["dropped_val_leak_prefix"] += 1
                        continue
                    encoded = _encode_doc_u16_bytes(doc)
                    out_fh.write(encoded)
                    stats["kept_train_docs"] += 1
                    stats["train_tokens"] += len(encoded) // 2
            if stats["kept_train_docs"] < 1:
                raise ValueError("防泄题后未剩余任何可用训练文档")

        os.replace(train_tmp, train_path)
        if mode == "reuse_frozen":
            stats["val_tokens"] = int(val_bin_out.stat().st_size // 2)

        val_tokens = int(stats["val_tokens"])
        train_tokens = int(stats["train_tokens"])
        manifest: dict[str, Any] = {
            "schema": PACK_SCHEMA,
            "pack_id": pack_id,
            "name": pack_name.strip() or Path(source_rels[0]).stem,
            "created_at_utc": _utc_now_iso(),
            "source_datasets": source_rels,
            "val_mode": mode,
            "train_bin": train_path.relative_to(root).as_posix(),
            "val_bin": val_bin_out.relative_to(root).as_posix(),
            "train_bytes": int(train_path.stat().st_size),
            "val_bytes": int(val_bin_out.stat().st_size),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "train_sha256": _sha256_file(train_path),
            "val_sha256": _sha256_file(val_bin_out),
            "frozen_rulers_checked": checked_rulers,
            "ruler_doc_counts": ruler_docs,
            "val_ctrl_disjoint_seq256": _val_ctrl_disjoint(val_tokens, 256),
            "val_ctrl_disjoint_seq512": _val_ctrl_disjoint(val_tokens, 512),
            "decontaminate_all_rulers": bool(decontaminate_all_rulers),
            "seed": int(seed),
            "deletable": True,
            "stats": stats,
        }
        manifest_tmp = pack_dir / "manifest.json.tmp"
        manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(manifest_tmp, manifest_path)
        return manifest
    except Exception:
        for leftover in (train_tmp, val_tmp):
            if leftover.exists():
                with contextlib.suppress(OSError):
                    leftover.unlink()
        if not manifest_path.exists() and pack_dir.exists():
            shutil.rmtree(pack_dir, ignore_errors=True)
        raise


def discover_v8_packs(data_dir: Path | None = None) -> list[dict[str, Any]]:
    """List user-built packs under ``data/v8_packs/`` plus existing canonical pairs."""
    root = _data_root(data_dir)
    packs: list[dict[str, Any]] = []
    packs_root = _packs_dir(root)
    if packs_root.is_dir():
        manifests: list[tuple[float, dict[str, Any]]] = []
        for entry in packs_root.iterdir():
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            mf = entry / "manifest.json"
            if not mf.is_file():
                continue
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                data.setdefault("deletable", True)
                manifests.append((mf.stat().st_mtime, data))
            except Exception:
                continue
        manifests.sort(key=lambda item: item[0], reverse=True)
        packs.extend(item[1] for item in manifests)

    for pack_id, label, train_rel, val_rel in CANONICAL_PREBUILT_PACKS:
        tp = (root / train_rel).resolve()
        vp = (root / val_rel).resolve()
        if not (tp.is_file() and vp.is_file()):
            continue
        t_bytes = int(tp.stat().st_size)
        v_bytes = int(vp.stat().st_size)
        v_tokens = v_bytes // 2
        packs.append(
            {
                "schema": PACK_SCHEMA,
                "pack_id": pack_id,
                "name": label,
                "created_at_utc": "",
                "source_datasets": [],
                "val_mode": "reuse_frozen",
                "train_bin": train_rel,
                "val_bin": val_rel,
                "train_bytes": t_bytes,
                "val_bytes": v_bytes,
                "train_tokens": t_bytes // 2,
                "val_tokens": v_tokens,
                "frozen_rulers_checked": [],
                "val_ctrl_disjoint_seq256": _val_ctrl_disjoint(v_tokens, 256),
                "val_ctrl_disjoint_seq512": _val_ctrl_disjoint(v_tokens, 512),
                "deletable": False,
                "stats": {
                    "kept_train_docs": 0,
                    "kept_val_docs": 0,
                    "train_tokens": t_bytes // 2,
                    "val_tokens": v_tokens,
                    "dropped_train_dup_exact": 0,
                    "dropped_train_dup_prefix": 0,
                    "dropped_val_leak_exact": 0,
                    "dropped_val_leak_prefix": 0,
                    "dropped_eval_prompt": 0,
                    "dropped_noise": 0,
                },
            }
        )
    return packs


def _read_jsonl_records(path: Path, *, limit: int = 500) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for ln in lines[-limit:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


class V8PipelineManager:
    """Thread-safe coordinator for V8 corpus preparation and Stage-1 subprocess runs."""

    def __init__(self, *, project_root: Path | None = None, data_dir: Path | None = None) -> None:
        self._project_root = (
            project_root.resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self._data_dir_override = data_dir.resolve() if data_dir is not None else None
        self._lock = threading.RLock()
        self._prepare_job: dict[str, Any] | None = None
        self._prepare_thread: threading.Thread | None = None
        self._run: dict[str, Any] | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._monitor_thread: threading.Thread | None = None
        self._stop_file: Path | None = None
        self._pause_file: Path | None = None
        self._active_pack_id: str | None = None
        self._log_tail: list[str] = []

    def _root(self) -> Path:
        return _data_root(self._data_dir_override)

    def is_prepare_active(self) -> bool:
        with self._lock:
            return self._prepare_job is not None and self._prepare_job.get("status") == "running"

    def is_run_active(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            return self._run is not None and bool(self._run.get("active", False))

    def _find_pack(self, pack_id: str, root: Path) -> dict[str, Any] | None:
        for pack in discover_v8_packs(root):
            if str(pack.get("pack_id")) == pack_id:
                return pack
        return None

    def prepare_corpus(
        self,
        *,
        datasets: Sequence[str],
        pack_name: str = "",
        val_mode: str = "auto",
        frozen_val_bin: str | None = None,
        decontaminate_all_rulers: bool = True,
        val_ratio: float = DEFAULT_VAL_RATIO,
        min_bytes: int = DEFAULT_MIN_BYTES,
        max_chars: int = DEFAULT_MAX_CHARS,
        seed: int = 20261228,
        sync: bool = False,
        auto_train: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start corpus preparation (+ optional automatic Stage-1 launch)."""
        if not datasets:
            raise ValueError("请至少选择一个原始语料文件")
        root = self._root()
        # Validate paths & mode upfront so bad requests fail immediately with 400/404.
        for raw_name in datasets:
            resolved = _resolve_relative_data_path(raw_name, root=root, must_exist=True)
            if resolved.suffix.lower() not in SUPPORTED_RAW_SUFFIXES:
                raise ValueError(f"不支持的语料后缀: {resolved.name}")
        mode = str(val_mode or "auto").strip().lower()
        if mode not in _ALLOWED_VAL_MODES:
            raise ValueError(f"不支持的验证集模式: {val_mode}")
        if frozen_val_bin and str(frozen_val_bin).strip():
            _resolve_relative_data_path(frozen_val_bin, root=root, must_exist=True)

        auto_train_cfg = dict(auto_train) if auto_train is not None else None
        if auto_train_cfg is not None:
            # Fail fast on impossible device/precision requests before spending time packing.
            resolve_v8_device_plan(
                device=str(auto_train_cfg.get("device", "auto")),
                precision=str(auto_train_cfg.get("precision", "auto")),
            )

        with self._lock:
            if self.is_prepare_active():
                raise RuntimeError("已有语料打包防泄题任务正在运行，请等待完成")
            job_id = f"prep-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
            self._prepare_job = {
                "job_id": job_id,
                "status": "running",
                "started_at_utc": _utc_now_iso(),
                "finished_at_utc": "",
                "datasets": list(datasets),
                "val_mode": mode,
                "manifest": None,
                "error": "",
                "auto_train_started": False,
                "auto_train_error": "",
            }

        def _execute() -> dict[str, Any]:
            try:
                manifest = prepare_v8_corpus_pack(
                    datasets=datasets,
                    pack_name=pack_name,
                    val_mode=mode,
                    frozen_val_bin=frozen_val_bin,
                    decontaminate_all_rulers=decontaminate_all_rulers,
                    val_ratio=val_ratio,
                    min_bytes=min_bytes,
                    max_chars=max_chars,
                    seed=seed,
                    data_dir=root,
                )
                auto_err = ""
                auto_started = False
                if auto_train_cfg is not None:
                    try:
                        self.start_training(
                            pack_id=str(manifest["pack_id"]),
                            resume_checkpoint=auto_train_cfg.get("resume_checkpoint"),
                            device=str(auto_train_cfg.get("device", "auto")),
                            precision=str(auto_train_cfg.get("precision", "auto")),
                            steps=int(auto_train_cfg.get("steps", 1000)),
                            batch_size=(
                                None
                                if auto_train_cfg.get("batch_size") is None
                                else int(auto_train_cfg["batch_size"])
                            ),
                            seq_len=(
                                None
                                if auto_train_cfg.get("seq_len") is None
                                else int(auto_train_cfg["seq_len"])
                            ),
                            lr=auto_train_cfg.get("lr"),
                            min_lr=auto_train_cfg.get("min_lr"),
                            warmup_steps=auto_train_cfg.get("warmup_steps"),
                            eval_every=auto_train_cfg.get("eval_every"),
                            val_batches=auto_train_cfg.get("val_batches"),
                            auto_grow=bool(auto_train_cfg.get("auto_grow", True)),
                            grow_max_params=int(auto_train_cfg.get("grow_max_params", 20_000_000)),
                            r2_protocol=bool(auto_train_cfg.get("r2_protocol", True)),
                            reset_corpus_state=bool(auto_train_cfg.get("reset_corpus_state", True)),
                            grad_checkpoint=(
                                None
                                if auto_train_cfg.get("grad_checkpoint") is None
                                else bool(auto_train_cfg["grad_checkpoint"])
                            ),
                            run_name=str(auto_train_cfg.get("run_name", "") or manifest["name"]),
                        )
                        auto_started = True
                    except Exception as exc:
                        auto_err = str(exc)
                        logger.warning("auto_train launch after prepare failed: %s", exc)
                with self._lock:
                    if self._prepare_job is not None:
                        self._prepare_job.update(
                            {
                                "status": "completed",
                                "finished_at_utc": _utc_now_iso(),
                                "manifest": manifest,
                                "error": "",
                                "auto_train_started": auto_started,
                                "auto_train_error": auto_err,
                            }
                        )
                        return dict(self._prepare_job)
                return manifest
            except Exception as exc:
                logger.error("V8 corpus preparation failed: %s", exc)
                with self._lock:
                    if self._prepare_job is not None:
                        self._prepare_job.update(
                            {
                                "status": "failed",
                                "finished_at_utc": _utc_now_iso(),
                                "error": str(exc),
                            }
                        )
                if sync:
                    raise
                return {}

        if sync:
            return _execute()

        thread = threading.Thread(target=_execute, daemon=True, name="v8-prepare-corpus")
        with self._lock:
            self._prepare_thread = thread
        thread.start()
        with self._lock:
            return dict(self._prepare_job or {})

    def start_training(
        self,
        *,
        pack_id: str | None = None,
        train_bin: str | None = None,
        val_bin: str | None = None,
        resume_checkpoint: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        steps: int = 1000,
        batch_size: int | None = None,
        seq_len: int | None = None,
        lr: float | None = None,
        min_lr: float | None = None,
        warmup_steps: int | None = None,
        eval_every: int | None = None,
        val_batches: int | None = None,
        auto_grow: bool = True,
        grow_max_params: int = 20_000_000,
        r2_protocol: bool = True,
        reset_corpus_state: bool = False,
        grad_checkpoint: bool | None = None,
        run_name: str = "",
        seed: int = 20261228,
    ) -> dict[str, Any]:
        """Validate inputs and spawn ``scripts.training.train_v8_stage1`` locally."""
        if int(steps) <= 0:
            raise ValueError("steps 必须为正整数")

        root = self._root()
        resolved_pack_id = ""
        if pack_id and str(pack_id).strip():
            pack = self._find_pack(str(pack_id).strip(), root)
            if pack is None:
                raise FileNotFoundError(f"找不到语料包: {pack_id}")
            resolved_pack_id = str(pack["pack_id"])
            train_path = _resolve_relative_data_path(
                str(pack["train_bin"]), root=root, must_exist=True
            )
            val_path = _resolve_relative_data_path(str(pack["val_bin"]), root=root, must_exist=True)
        elif train_bin and val_bin:
            train_path = _resolve_relative_data_path(train_bin, root=root, must_exist=True)
            val_path = _resolve_relative_data_path(val_bin, root=root, must_exist=True)
        else:
            raise ValueError("请指定 pack_id，或同时指定 train_bin 与 val_bin")

        profile = detect_v8_compute_profile()
        plan = resolve_v8_device_plan(device=device, precision=precision, profile=profile)
        preset = profile["presets"][plan["device"]]

        eff_bs = max(1, int(batch_size if batch_size is not None else preset["batch_size"]))
        eff_seq = max(16, int(seq_len if seq_len is not None else preset["seq_len"]))
        eff_lr = float(lr if lr is not None else preset["lr"])
        eff_min_lr = float(min_lr if min_lr is not None else preset["min_lr"])
        eff_warmup = max(
            0, int(warmup_steps if warmup_steps is not None else preset["warmup_steps"])
        )
        eff_eval_every = max(1, int(eval_every if eval_every is not None else preset["eval_every"]))
        eff_val_batches = max(
            1, int(val_batches if val_batches is not None else preset["val_batches"])
        )
        eff_grad_ckpt = bool(
            preset.get("grad_checkpoint", False) if grad_checkpoint is None else grad_checkpoint
        )

        train_tokens = int(train_path.stat().st_size // 2)
        val_tokens = int(val_path.stat().st_size // 2)
        min_tokens = eff_seq + 2
        if train_tokens < min_tokens:
            raise ValueError(
                f"train.bin 长度不足（{train_tokens} tokens < seq_len+2={min_tokens}），请扩大语料或调小 seq_len"
            )
        if val_tokens < min_tokens:
            raise ValueError(
                f"val.bin 长度不足（{val_tokens} tokens < seq_len+2={min_tokens}），请扩大验证集或调小 seq_len"
            )

        resume_path: Path | None = None
        if resume_checkpoint and str(resume_checkpoint).strip():
            from api.v8_runtime import resolve_allowed_v8_checkpoint

            resume_path = resolve_allowed_v8_checkpoint(
                resume_checkpoint, project_root=self._project_root
            )
            if not resume_path.is_file():
                raise FileNotFoundError(f"续训检查点不存在: {resume_checkpoint}")

        if not app_state.try_start_training():
            raise RuntimeError("已有训练任务在运行，请先停止")

        try:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            slug = _slugify(run_name or resolved_pack_id or train_path.stem, fallback="v8-run")
            run_id = f"{stamp}-{slug}"
            run_dir = _runs_dir(root) / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            stop_file = run_dir / ".stop"
            pause_file = run_dir / ".pause"
            log_file = run_dir / "train.log"

            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.training.train_v8_stage1",
                "--train-bin",
                str(train_path),
                "--val-bin",
                str(val_path),
                "--out-dir",
                str(run_dir),
                "--steps",
                str(int(steps)),
                "--batch-size",
                str(eff_bs),
                "--seq-len",
                str(eff_seq),
                "--lr",
                str(eff_lr),
                "--min-lr",
                str(eff_min_lr),
                "--warmup-steps",
                str(eff_warmup),
                "--eval-every",
                str(eff_eval_every),
                "--val-batches",
                str(eff_val_batches),
                "--device",
                plan["device"],
                "--grow-max-params",
                str(max(100_000, int(grow_max_params))),
                "--seed",
                str(int(seed)),
                "--stop-file",
                str(stop_file),
                "--pause-file",
                str(pause_file),
            ]
            if r2_protocol:
                cmd.append("--r2-protocol")
            else:
                cmd.append("--corpus-seed")
            if plan["bf16"]:
                cmd.append("--bf16")
            if plan["tf32"]:
                cmd.append("--tf32")
            if plan["device"] == "cpu" and plan["threads"] > 0:
                cmd.extend(["--threads", str(plan["threads"])])
            if not auto_grow:
                cmd.append("--no-auto-grow")
            if eff_grad_ckpt:
                cmd.append("--grad-checkpoint")
            if resume_path is not None:
                cmd.extend(["--resume", str(resume_path)])
                if reset_corpus_state:
                    cmd.append("--reset-corpus-state")

            run_meta = {
                "schema": RUN_META_SCHEMA,
                "run_id": run_id,
                "pack_id": resolved_pack_id,
                "train_bin": train_path.relative_to(root).as_posix(),
                "val_bin": val_path.relative_to(root).as_posix(),
                "resume_checkpoint": (
                    None
                    if resume_path is None
                    else (
                        resume_path.relative_to(self._project_root).as_posix()
                        if resume_path.is_relative_to(self._project_root)
                        else resume_path.as_posix()
                    )
                ),
                "device_plan": plan,
                "batch_size": eff_bs,
                "seq_len": eff_seq,
                "steps": int(steps),
                "lr": eff_lr,
                "min_lr": eff_min_lr,
                "warmup_steps": eff_warmup,
                "eval_every": eff_eval_every,
                "val_batches": eff_val_batches,
                "auto_grow": bool(auto_grow),
                "grow_max_params": int(grow_max_params),
                "r2_protocol": bool(r2_protocol),
                "grad_checkpoint": eff_grad_ckpt,
                "val_ctrl_disjoint": _val_ctrl_disjoint(val_tokens, eff_seq),
                "started_at_utc": _utc_now_iso(),
                "command": cmd,
            }
            (run_dir / "run_meta.json").write_text(
                json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            code_root = str(Path(__file__).resolve().parents[1])
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{code_root}{os.pathsep}{existing_pp}" if existing_pp else code_root
            )
            log_fh = log_file.open("a", encoding="utf-8", errors="replace")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(code_root),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            except Exception:
                log_fh.close()
                raise

            rel_run_dir = (
                run_dir.relative_to(self._project_root).as_posix()
                if run_dir.is_relative_to(self._project_root)
                else run_dir.as_posix()
            )
            with self._lock:
                self._proc = proc
                self._stop_file = stop_file
                self._pause_file = pause_file
                self._active_pack_id = resolved_pack_id or None
                self._log_tail = []
                self._run = {
                    "run_id": run_id,
                    "status": "running",
                    "active": True,
                    "pid": int(proc.pid),
                    "pack_id": resolved_pack_id,
                    "out_dir": rel_run_dir,
                    "device": plan["device"],
                    "precision": plan["precision"],
                    "device_reason": plan["reason"],
                    "batch_size": eff_bs,
                    "seq_len": eff_seq,
                    "target_steps": int(steps),
                    "start_step": 0,
                    "step": 0,
                    "steps_done": 0,
                    "fraction": 0.0,
                    "elapsed_s": 0.0,
                    "eta_s": None,
                    "bps": 0.0,
                    "train_loss": None,
                    "val_loss": None,
                    "val_bpb": None,
                    "ctrl_val_loss": None,
                    "best_val_loss": None,
                    "params": None,
                    "growth_events": 0,
                    "val_ctrl_disjoint": _val_ctrl_disjoint(val_tokens, eff_seq),
                    "best_checkpoint": "",
                    "latest_checkpoint": "",
                    "started_at_utc": run_meta["started_at_utc"],
                    "finished_at_utc": "",
                    "exit_code": None,
                    "error": "",
                    "warnings": [],
                }
                app_state._trainer_ref = proc

            monitor = threading.Thread(
                target=self._monitor_run,
                args=(proc, run_dir, log_fh, int(steps)),
                daemon=True,
                name=f"v8-monitor-{run_id[:16]}",
            )
            with self._lock:
                self._monitor_thread = monitor
            monitor.start()
            with self._lock:
                return dict(self._run or {})
        except Exception:
            app_state.finish_training()
            raise

    def _monitor_run(
        self,
        proc: subprocess.Popen[str],
        run_dir: Path,
        log_fh: Any,
        target_steps: int,
    ) -> None:
        metrics_path = run_dir / "metrics.jsonl"
        growth_path = run_dir / "growth_receipts.jsonl"
        log_path = run_dir / "train.log"
        start_step: int | None = None
        best_val_seen: float | None = None
        params_seen: int | None = None

        def _sync_telemetry() -> None:
            nonlocal start_step, best_val_seen, params_seen
            # Parse start_step / params / warnings from train.log tail
            if log_path.is_file():
                try:
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = lines[-20:]
                    with self._lock:
                        self._log_tail = tail
                    for ln in lines[:40]:
                        if (
                            "[v8_stage1] start " in ln
                            and "start_step=" in ln
                            and start_step is None
                        ):
                            m = re.search(r"start_step=(\d+)", ln)
                            if m:
                                start_step = int(m.group(1))
                        if "total_params" in ln and params_seen is None:
                            m = re.search(r"'total_params':\s*(\d+)", ln)
                            if m:
                                params_seen = int(m.group(1))
                except OSError:
                    pass

            metrics = _read_jsonl_records(metrics_path, limit=500)
            growth_recs = _read_jsonl_records(growth_path, limit=200)
            if growth_recs:
                last_g = growth_recs[-1]
                after_p = last_g.get("after_params")
                if isinstance(after_p, (int, float)):
                    params_seen = int(after_p)

            best_ckpt = run_dir / "best_v8.pt"
            latest_ckpt = run_dir / "latest_v8.pt"
            rel_best = (
                best_ckpt.relative_to(self._project_root).as_posix()
                if best_ckpt.is_file() and best_ckpt.is_relative_to(self._project_root)
                else (str(best_ckpt) if best_ckpt.is_file() else "")
            )
            rel_latest = (
                latest_ckpt.relative_to(self._project_root).as_posix()
                if latest_ckpt.is_file() and latest_ckpt.is_relative_to(self._project_root)
                else (str(latest_ckpt) if latest_ckpt.is_file() else "")
            )

            with self._lock:
                if self._run is None:
                    return
                if start_step is not None:
                    self._run["start_step"] = start_step
                if params_seen is not None:
                    self._run["params"] = params_seen
                self._run["growth_events"] = len(growth_recs)
                self._run["best_checkpoint"] = rel_best
                self._run["latest_checkpoint"] = rel_latest
                if metrics:
                    last = metrics[-1]
                    step_val = int(last.get("step", 0))
                    base = start_step if start_step is not None else max(0, step_val - 1)
                    done = max(0, step_val - base)
                    frac = min(1.0, done / float(max(1, target_steps)))
                    elapsed_s = float(last.get("elapsed_s", 0.0))
                    eta_s = None
                    if done > 0 and elapsed_s > 0.0 and done < target_steps:
                        eta_s = round((target_steps - done) * (elapsed_s / float(done)), 1)
                    elif done >= target_steps:
                        eta_s = 0.0
                    vl = last.get("val_loss")
                    if isinstance(vl, (int, float)):
                        best_val_seen = (
                            float(vl) if best_val_seen is None else min(best_val_seen, float(vl))
                        )
                    self._run.update(
                        {
                            "step": step_val,
                            "steps_done": done,
                            "fraction": round(frac, 4),
                            "elapsed_s": round(elapsed_s, 2),
                            "eta_s": eta_s,
                            "bps": float(last.get("bps", 0.0)),
                            "train_loss": last.get("train_loss"),
                            "val_loss": vl,
                            "val_bpb": last.get("val_bpb"),
                            "ctrl_val_loss": last.get("ctrl_val_loss"),
                            "best_val_loss": (
                                None if best_val_seen is None else round(best_val_seen, 4)
                            ),
                        }
                    )

        try:
            while proc.poll() is None:
                _sync_telemetry()
                time.sleep(0.5)
            _sync_telemetry()
            rc = int(proc.returncode or 0)
            stop_requested = bool(self._stop_file is not None and self._stop_file.exists())
            with self._lock:
                if self._run is not None:
                    self._run["active"] = False
                    self._run["exit_code"] = rc
                    self._run["finished_at_utc"] = _utc_now_iso()
                    if rc == 0 and stop_requested:
                        self._run["status"] = "stopped"
                    elif rc == 0:
                        self._run["status"] = "completed"
                        self._run["fraction"] = 1.0
                        self._run["eta_s"] = 0.0
                    else:
                        self._run["status"] = "failed"
                        tail_err = " | ".join(self._log_tail[-4:]) if self._log_tail else ""
                        self._run["error"] = tail_err or f"训练进程异常退出 (exit={rc})"
        finally:
            with contextlib.suppress(Exception):
                log_fh.close()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._stop_file = None
                    self._pause_file = None
                    self._active_pack_id = None
            app_state.finish_training()

    def pause_training(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_run_active() or self._pause_file is None:
                return {"status": "ok", "message": "当前无 V8 训练任务"}
            self._pause_file.write_text(_utc_now_iso() + "\n", encoding="utf-8")
            app_state.pause_training_requested = True
            if self._run is not None:
                self._run["status"] = "paused"
            return {"status": "ok", "message": "已请求暂停 V8 训练"}

    def resume_training(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_run_active() or self._pause_file is None:
                return {"status": "ok", "message": "当前无 V8 训练任务"}
            self._pause_file.unlink(missing_ok=True)
            app_state.pause_training_requested = False
            if self._run is not None:
                self._run["status"] = "running"
            return {"status": "ok", "message": "已恢复 V8 训练"}

    def stop_training(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_run_active() or self._stop_file is None:
                return {"status": "ok", "message": "当前无 V8 训练任务"}
            self._stop_file.write_text(_utc_now_iso() + "\n", encoding="utf-8")
            if self._pause_file is not None:
                self._pause_file.unlink(missing_ok=True)
            app_state.stop_training_requested = True
            app_state.pause_training_requested = False
            if self._run is not None:
                self._run["status"] = "stopping"
            return {"status": "ok", "message": "已请求安全停止 V8 训练（保存 latest_v8.pt 后退出）"}

    def force_reset_training(self) -> dict[str, Any]:
        proc: subprocess.Popen[str] | None
        with self._lock:
            proc = self._proc
            if self._stop_file is not None:
                with contextlib.suppress(OSError):
                    self._stop_file.write_text(_utc_now_iso() + "\n", encoding="utf-8")
            if self._pause_file is not None:
                with contextlib.suppress(OSError):
                    self._pause_file.unlink(missing_ok=True)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()
        with self._lock:
            if self._run is not None:
                self._run["active"] = False
                self._run["status"] = "stopped"
                self._run["finished_at_utc"] = _utc_now_iso()
            self._proc = None
            self._stop_file = None
            self._pause_file = None
            self._active_pack_id = None
        app_state.finish_training()
        return {"status": "ok", "message": "V8 训练状态已强制重置"}

    def delete_pack(self, pack_id: str) -> dict[str, Any]:
        root = self._root()
        if str(pack_id).startswith("canonical:"):
            raise ValueError("内置预置语料包不可删除")
        pack_dir = _resolve_pack_dir(pack_id, root=root)
        if not pack_dir.is_dir():
            raise FileNotFoundError(f"语料包不存在: {pack_id}")
        with self._lock:
            if self._active_pack_id == pack_id and self.is_run_active():
                raise RuntimeError(f"语料包 {pack_id} 正在被当前 V8 训练使用，不能删除")
        shutil.rmtree(pack_dir)
        return {"status": "success", "message": f"已删除语料包 {pack_id}"}

    def status(self) -> dict[str, Any]:
        """Return consolidated V8 pipeline state snapshot."""
        root = self._root()
        from api.v8_runtime import discover_v8_checkpoints, v8_status

        with self._lock:
            prep = None if self._prepare_job is None else dict(self._prepare_job)
            run = None if self._run is None else dict(self._run)
        return {
            "schema": PIPELINE_SCHEMA,
            "hardware": detect_v8_compute_profile(),
            "frozen_rulers": discover_frozen_rulers(root),
            "packs": discover_v8_packs(root),
            "prepare_job": prep,
            "run": run,
            "checkpoints": discover_v8_checkpoints(self._project_root),
            "runtime": v8_status(),
        }


_pipeline_manager: V8PipelineManager | None = None
_pipeline_lock = threading.Lock()


def get_v8_pipeline_manager() -> V8PipelineManager:
    global _pipeline_manager
    with _pipeline_lock:
        if _pipeline_manager is None:
            _pipeline_manager = V8PipelineManager()
        return _pipeline_manager


__all__ = [
    "CANONICAL_FROZEN_RULERS",
    "EOS_BYTE",
    "EVAL_PROMPT_MARKERS",
    "PACK_SCHEMA",
    "PIPELINE_SCHEMA",
    "V8PipelineManager",
    "detect_v8_compute_profile",
    "discover_frozen_rulers",
    "discover_v8_packs",
    "get_v8_pipeline_manager",
    "prepare_v8_corpus_pack",
    "resolve_v8_device_plan",
]
