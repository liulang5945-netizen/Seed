"""N38.2.02 Long-Horizon CPU Pretraining for 态极 Native Byte-Group Backbone.

Pure UTF-8 raw bytes (ZERO BPE, ZERO Transformer), carrying persistent subject state
(H, z, a, F) across training windows (`CORE_ALG §15.2`), reporting `val_loss` (nats/byte)
and `val_bpb` (bits-per-byte) on the exact same deduplicated Chinese corpus.

Usage:
  python scripts/training/n38_2_02_pretrain_native_zh.py --smoke
  python scripts/training/n38_2_02_pretrain_native_zh.py --preset native_byte_mid --max-hours 24 --threads 8 --dtype bfloat16 --resume
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taiji.development_learning import LearningPermissionPolicy, OutcomeRouter  # noqa: E402
from taiji.dynamic_byte_chunker import (  # noqa: E402
    BOUNDARY_ROLE,
    DynamicByteVocab,
    EntropyBoundaryChunker,
)
from taiji.native_cognitive_backbone import (  # noqa: E402
    EOS_BYTE,
    NATIVE_PRESETS,
    PAD_BYTE,
    NativeBackboneConfig,
    NativeSubjectState,
    StatefulNeuralGroup,
    TaijiNativeCognitiveBackbone,
    bits_per_byte,
)
from taiji.native_growth_controller import (  # noqa: E402
    NativeGrowthController,
    load_growth_policy,
)

NATIVE_DIR = ROOT / "data" / "n38_native_zh"
VAL_BYTES_PATH = NATIVE_DIR / "val_bytes_balanced_v2.bin"
STATUS_PATH = NATIVE_DIR / "native_backbone_status.json"
METRICS_PATH = NATIVE_DIR / "training_metrics.jsonl"
DEFAULT_CKPT_DIR = NATIVE_DIR / "checkpoints"
DEFAULT_POLICY_PATH = ROOT / "data" / "taiji_ops" / "growth_policy.json"

TRAIN_SOURCE_SPECS: list[tuple[Path, float]] = [
    (ROOT / "data" / "simple_zh" / "shared_core.jsonl", 0.30),
    (ROOT / "data" / "simple_zh" / "dialogue_extended_clean.jsonl", 0.30),
    (ROOT / "data" / "simple_zh" / "simple_zh_texts.jsonl", 0.20),
    (ROOT / "data" / "p3b_dialogue_fresh.jsonl", 0.10),
    (ROOT / "data" / "ultradata" / "derived" / "ultradata_sft_nothink_simplezh.jsonl", 0.10),
]
TRAIN_SOURCES: list[Path] = [p for p, _ in TRAIN_SOURCE_SPECS]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _atomic_save_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _sync_artifacts_to_dir(src_files: Sequence[Path], dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in src_files:
        if not src.is_file():
            continue
        tmp = dst_dir / f".{src.name}.{os.getpid()}.tmp"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst_dir / src.name)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise


def _resolve_device(device_arg: str) -> torch.device:
    mode = str(device_arg).strip().lower()
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if mode == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _maybe_compile(model: TaijiNativeCognitiveBackbone, compile_mode: str) -> Any:
    mode = str(compile_mode).strip().lower()
    if mode in ("", "none"):
        return model
    return torch.compile(model, mode=mode)


_ROLE_LABELS = {
    "user": "用户",
    "assistant": "助手",
    "system": "系统",
}


def _has_disallowed_control_chars(text: str) -> bool:
    return any((ord(ch) < 32 and ch not in ("\n", "\t", "\r")) or ord(ch) == 127 for ch in text)


def _extract_text(obj: dict[str, Any]) -> str:
    if "text" in obj and isinstance(obj["text"], str):
        return obj["text"]
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = []
        for m in obj["messages"]:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                role_raw = str(m.get("role", "user")).strip().lower()
                role_zh = _ROLE_LABELS.get(role_raw, role_raw or "用户")
                parts.append(f"{role_zh}：{m['content']}")
        return "\n".join(parts)
    if "conversations" in obj and isinstance(obj["conversations"], list):
        parts = [
            m["value"]
            for m in obj["conversations"]
            if isinstance(m, dict) and isinstance(m.get("value"), str)
        ]
        return "\n".join(parts)
    if "instruction" in obj and isinstance(obj["instruction"], str):
        inp = obj.get("input")
        out = obj.get("output")
        prompt = (
            f"{obj['instruction']}\n{inp}"
            if isinstance(inp, str) and inp.strip()
            else obj["instruction"]
        )
        return f"问：{prompt}\n答：{out}" if isinstance(out, str) else prompt
    if "prompt" in obj and isinstance(obj["prompt"], str):
        resp = obj.get("response")
        return f"问：{obj['prompt']}\n答：{resp}" if isinstance(resp, str) else obj["prompt"]
    return ""


def _parse_source_specs(raw_specs: Sequence[str] | None) -> list[tuple[Path, float]] | None:
    """Parse CLI `--source-spec path:weight` entries (supports Windows drive colons)."""
    if not raw_specs:
        return None
    out: list[tuple[Path, float]] = []
    for item in raw_specs:
        raw = str(item).strip()
        if not raw:
            continue
        weight = 1.0
        path_str = raw
        if ":" in raw:
            cand_path, cand_w = raw.rsplit(":", 1)
            try:
                weight = float(cand_w)
                path_str = cand_path
            except ValueError:
                pass
        p = Path(path_str)
        if not p.is_absolute():
            p = ROOT / p
        if weight > 0:
            out.append((p, weight))
    return out or None


def _bucket_id(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 1000


def _text_digest16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _cjk_ratio(text: str) -> float:
    non_ws = 0
    cjk = 0
    for ch in text:
        if ch.isspace():
            continue
        non_ws += 1
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
    return float(cjk) / max(1, non_ws)


def _expand_source_files(path: Path) -> list[Path]:
    s = str(path)
    if any(ch in s for ch in ("*", "?")):
        matches = sorted(path.parent.glob(path.name))
    elif path.is_dir():
        matches = sorted(path.rglob("*.jsonl"))
    elif path.is_file():
        matches = [path]
    else:
        matches = []
    return [
        p
        for p in matches
        if p.is_file() and not any(bad in p.name.lower() for bad in ("holdout", "check", "final"))
    ]


def _iter_source_texts(
    src: Path, *, val_split: bool, loop: bool, min_zh_ratio: float = 0.0
) -> Iterator[str]:
    files = _expand_source_files(src)
    if not files:
        return
    while True:
        yielded_any = False
        for shard in files:
            with shard.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = _extract_text(obj).strip()
                    if len(txt) < 16 or "\ufffd" in txt or _has_disallowed_control_chars(txt):
                        continue
                    if min_zh_ratio > 0.0 and _cjk_ratio(txt) < min_zh_ratio:
                        continue
                    bkt = _bucket_id(txt)
                    if val_split:
                        if 980 <= bkt < 990:
                            yielded_any = True
                            yield txt
                    elif bkt < 980:
                        yielded_any = True
                        yield txt
        if not loop or not yielded_any:
            break


def _ensure_val_bytes(
    path: Path,
    max_bytes: int = 1_000_000,
    source_specs: Sequence[tuple[Path, float]] | None = None,
    *,
    min_zh_ratio: float = 0.0,
) -> np.ndarray:
    if path.exists():
        return np.fromfile(path, dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    specs = [
        (p, float(w))
        for p, w in (source_specs or TRAIN_SOURCE_SPECS)
        if _expand_source_files(p) and w > 0
    ]
    if not specs:
        return np.zeros((0,), dtype=np.uint16)
    total_w = sum(w for _, w in specs)
    seen: set[str] = set()
    per_source_docs: list[list[list[int]]] = []
    for src, w in specs:
        quota = max(1, int(round(max_bytes * (w / total_w))))
        src_docs: list[list[int]] = []
        src_bytes = 0
        for txt in _iter_source_texts(src, val_split=True, loop=False, min_zh_ratio=min_zh_ratio):
            dig = _text_digest16(txt)
            if dig in seen:
                continue
            doc_bytes = list(txt.encode("utf-8")) + [EOS_BYTE]
            if len(doc_bytes) > max_bytes:
                continue
            if src_docs and src_bytes + len(doc_bytes) > quota:
                break
            seen.add(dig)
            src_docs.append(doc_bytes)
            src_bytes += len(doc_bytes)
            if src_bytes >= quota:
                break
        per_source_docs.append(src_docs)

    # Round-robin interleave whole UTF-8 documents (~4KB batches) so zero docs/chars are truncated
    buf: list[int] = []
    batch_target = 4096
    doc_indices = [0] * len(per_source_docs)
    while len(buf) < max_bytes:
        progressed = False
        for i, docs in enumerate(per_source_docs):
            added = 0
            while doc_indices[i] < len(docs):
                doc = docs[doc_indices[i]]
                if len(buf) + len(doc) > max_bytes:
                    break
                buf.extend(doc)
                doc_indices[i] += 1
                added += len(doc)
                progressed = True
                if added >= batch_target:
                    break
        if not progressed:
            break

    if len(buf) < max_bytes:
        for src, _ in specs:
            for txt in _iter_source_texts(
                src, val_split=True, loop=False, min_zh_ratio=min_zh_ratio
            ):
                dig = _text_digest16(txt)
                if dig in seen:
                    continue
                doc_bytes = list(txt.encode("utf-8")) + [EOS_BYTE]
                if len(buf) + len(doc_bytes) > max_bytes:
                    continue
                seen.add(dig)
                buf.extend(doc_bytes)
                if len(buf) >= max_bytes:
                    break
            if len(buf) >= max_bytes:
                break

    arr = np.array(buf[:max_bytes], dtype=np.uint16)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    arr.tofile(tmp)
    os.replace(tmp, path)
    return arr


def _stream_byte_chunks(
    seq_bytes: int,
    batch_size: int,
    *,
    seed: int = 0,
    source_specs: Sequence[tuple[Path, float]] | None = None,
    min_zh_ratio: float = 0.0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    chunk_len = seq_bytes + 1
    specs = [
        (p, float(w))
        for p, w in (source_specs or TRAIN_SOURCE_SPECS)
        if _expand_source_files(p) and w > 0
    ]
    if not specs:
        raise FileNotFoundError("No existing TRAIN_SOURCE_SPECS files found")
    weights = np.array([w for _, w in specs], dtype=np.float64)
    probs = weights / weights.sum()
    rng = np.random.default_rng(seed)

    iters = [
        _iter_source_texts(p, val_split=False, loop=True, min_zh_ratio=min_zh_ratio)
        for p, _ in specs
    ]
    slot_bufs: list[list[int]] = [[] for _ in range(batch_size)]
    seen: set[str] = set()

    def _next_unique_doc(src_idx: int) -> list[int]:
        it = iters[src_idx]
        for _ in range(128):
            txt = next(it)
            dig = _text_digest16(txt)
            if dig not in seen:
                if len(seen) >= 100_000:
                    seen.clear()
                seen.add(dig)
                return list(txt.encode("utf-8")) + [EOS_BYTE]
        return list(next(it).encode("utf-8")) + [EOS_BYTE]

    while True:
        batch_x: list[list[int]] = []
        batch_y: list[list[int]] = []
        for slot in range(batch_size):
            buf = slot_bufs[slot]
            while len(buf) < chunk_len:
                src_idx = int(rng.choice(len(specs), p=probs))
                buf.extend(_next_unique_doc(src_idx))
            chunk = buf[:chunk_len]
            slot_bufs[slot] = buf[seq_bytes:]  # seamless byte-level slot continuity
            batch_x.append(chunk[:-1])
            batch_y.append(chunk[1:])
        yield (
            torch.tensor(batch_x, dtype=torch.long),
            torch.tensor(batch_y, dtype=torch.long),
        )


def _stream_bin_chunks(
    bin_path: Path,
    seq_bytes: int,
    batch_size: int,
    *,
    seed: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Stream deterministic shuffled UTF-8-aligned batches from a uint16 `np.memmap` `.bin` file."""
    if not bin_path.is_file():
        raise FileNotFoundError(f"Packed training bin not found: {bin_path}")
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    stride = seq_bytes + 1
    total_len = int(arr.shape[0])
    if total_len < stride + 4:
        raise ValueError(f"Packed bin {bin_path} too short ({total_len} tokens < {stride + 4})")
    max_win_start = total_len - stride
    n_slots = max(1, (total_len - 4) // stride)
    rng = np.random.default_rng(seed)

    order = rng.permutation(n_slots)
    pos_idx = 0
    while True:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for _ in range(batch_size):
            if pos_idx >= n_slots:
                order = rng.permutation(n_slots)
                pos_idx = 0
            raw_start = min(int(order[pos_idx]) * stride, max_win_start)
            pos_idx += 1
            st = _align_utf8_start(arr, raw_start, max_win_start)
            seg = arr[st : st + stride].astype(np.int64)
            xs.append(seg[:-1])
            ys.append(seg[1:])
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


class _PrefetchStream:
    """Overlap batch construction/memmap slicing with compute using a bounded daemon queue."""

    def __init__(
        self,
        stream: Iterator[tuple[torch.Tensor, torch.Tensor]],
        maxsize: int = 8,
        *,
        pin_memory: bool = False,
    ) -> None:
        self._stream = stream
        self._pin_memory = bool(pin_memory)
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._sentinel = object()
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                xb, yb = next(self._stream)
                if self._pin_memory:
                    xb = xb.pin_memory()
                    yb = yb.pin_memory()
                item = (xb, yb)
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except StopIteration:
            pass
        except BaseException as exc:
            self._exc = exc
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(self._sentinel, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def __iter__(self) -> _PrefetchStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        item = self._q.get()
        if item is self._sentinel:
            if self._exc is not None:
                raise self._exc
            raise StopIteration
        return cast(tuple[torch.Tensor, torch.Tensor], item)

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class _CudaGraphMicrostepRunner:
    """Capture & replay a full TBPTT microstep (fwd + bwd) as one static CUDA Graph.

    Eliminates per-tick Python dispatch overhead (`2 stages x 128 patches x fwd/bwd`)
    with bit-faithful FP32 state/KKT updates, while leaving `copy_head.*` gradients at
    `None` on non-aux steps so AdamW weight decay semantics remain identical to eager.
    """

    def __init__(
        self,
        model: TaijiNativeCognitiveBackbone,
        opt: torch.optim.Optimizer,
        device: torch.device,
        *,
        tbptt_windows: int,
        grad_accum: int,
        use_bf16: bool,
        enabled: bool,
    ) -> None:
        self.model = model
        self.opt = opt
        self.device = device
        self.tbptt_windows = max(1, int(tbptt_windows))
        self.grad_accum = max(1, int(grad_accum))
        self.use_bf16 = bool(use_bf16)
        self.enabled = bool(enabled and device.type == "cuda")
        self.failed = False

        self.graph: Any = None
        self.xb_bufs: list[torch.Tensor] = []
        self.yb_bufs: list[torch.Tensor] = []
        self.st_in: NativeSubjectState | None = None
        self.st_out: NativeSubjectState | None = None
        self.loss_out: torch.Tensor | None = None
        self.main_params: list[torch.nn.Parameter] = []
        self.aux_only_params: list[torch.nn.Parameter] = []
        self.refresh_param_lists()

    @property
    def can_run(self) -> bool:
        return self.enabled and not self.failed

    @property
    def is_captured(self) -> bool:
        return self.graph is not None

    def refresh_param_lists(self) -> None:
        self.main_params = []
        self.aux_only_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("copy_head.") or param.numel() == 0:
                self.aux_only_params.append(param)
            else:
                self.main_params.append(param)

    def is_steady_state(self, state: NativeSubjectState | None) -> bool:
        if state is None:
            return False
        if self.model.working_attn is not None:
            keep_prev = max(0, self.model.working_attn.window_size - 1)
            if state.wb_cache is None or int(state.wb_cache.k_raw.shape[1]) != keep_prev:
                return False
        return True

    def prepare_persistent_grads(self) -> None:
        for p in self.main_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        for p in self.aux_only_params:
            p.grad = None

    def _zero_main_grads_inplace(self) -> None:
        grads = [p.grad for p in self.main_params if p.grad is not None]
        if grads:
            torch._foreach_zero_(grads)
        for p in self.aux_only_params:
            p.grad = None

    def zero_grad(self) -> None:
        if self.graph is not None:
            self._zero_main_grads_inplace()
        else:
            self.opt.zero_grad(set_to_none=True)

    def invalidate(self, *, new_model: TaijiNativeCognitiveBackbone | None = None) -> None:
        if new_model is not None:
            self.model = new_model
        had_state = (
            self.graph is not None
            or bool(self.xb_bufs)
            or self.st_in is not None
            or self.st_out is not None
        )
        self.graph = None
        self.xb_bufs.clear()
        self.yb_bufs.clear()
        self.st_in = None
        self.st_out = None
        self.loss_out = None
        self.opt.zero_grad(set_to_none=True)
        self.refresh_param_lists()
        if had_state and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            gc.collect()
            torch.cuda.empty_cache()

    def _forward_backward_body(self) -> tuple[torch.Tensor, NativeSubjectState]:
        assert self.st_in is not None
        unroll_losses: list[torch.Tensor] = []
        cur_st: NativeSubjectState | None = self.st_in
        for w in range(self.tbptt_windows):
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, w_loss, cur_st = self.model(
                        self.xb_bufs[w], state=cur_st, labels=self.yb_bufs[w]
                    )
            else:
                _, w_loss, cur_st = self.model(
                    self.xb_bufs[w], state=cur_st, labels=self.yb_bufs[w]
                )
            assert w_loss is not None
            unroll_losses.append(w_loss)
        loss_chain = torch.stack(unroll_losses).mean()
        (loss_chain / self.grad_accum).backward()
        assert cur_st is not None
        return loss_chain.detach(), cur_st.detach()

    def _capture(
        self,
        x_windows: Sequence[torch.Tensor],
        y_windows: Sequence[torch.Tensor],
        state: NativeSubjectState,
    ) -> None:
        # Release cached default-stream blocks from step 1 / eval before warmup allocates on side_stream
        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()

        # Step 1 ran eager on stream 0, binding AccumulateGrad nodes to stream 0; redirect cleanly
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if callable(override_fn):
            override_fn(True)
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if callable(warn_fn):
            warn_fn(False)

        self.refresh_param_lists()
        self.xb_bufs = [x.to(device=self.device, non_blocking=True).clone() for x in x_windows]
        self.yb_bufs = [y.to(device=self.device, non_blocking=True).clone() for y in y_windows]
        self.st_in = state.clone()
        self.prepare_persistent_grads()

        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        last_loss: torch.Tensor | None = None
        last_st: NativeSubjectState | None = None
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                self._zero_main_grads_inplace()
                last_loss, last_st = self._forward_backward_body()
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        assert last_loss is not None and last_st is not None
        self.st_out = last_st.clone()
        self.loss_out = torch.zeros_like(last_loss)
        del last_loss, last_st
        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()

        self._zero_main_grads_inplace()
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=side_stream):
            cap_loss, cap_st = self._forward_backward_body()
            self.st_out.copy_from_(cap_st)
            self.loss_out.copy_(cap_loss)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        self.graph = g
        self._zero_main_grads_inplace()
        print(
            f"[n38_native] CUDA Graph captured (tbptt={self.tbptt_windows}, "
            f"bf16={self.use_bf16}, params={len(self.main_params)})",
            flush=True,
        )

    def run_microstep(
        self,
        x_windows: Sequence[torch.Tensor],
        y_windows: Sequence[torch.Tensor],
        state: NativeSubjectState | None,
        *,
        allow_capture: bool = True,
    ) -> tuple[float, NativeSubjectState] | None:
        if not self.can_run or state is None:
            return None
        if self.graph is None:
            if not allow_capture or not self.is_steady_state(state):
                return None
            try:
                self._capture(x_windows, y_windows, state)
            except Exception as exc:
                print(
                    f"[n38_native] CUDA Graph capture failed ({exc}); falling back to eager",
                    flush=True,
                )
                self.invalidate()
                self.failed = True
                return None

        assert self.st_in is not None and self.st_out is not None and self.loss_out is not None
        for w in range(self.tbptt_windows):
            self.xb_bufs[w].copy_(x_windows[w], non_blocking=True)
            self.yb_bufs[w].copy_(y_windows[w], non_blocking=True)
        self.st_in.copy_from_(state)
        self.graph.replay()
        return float(self.loss_out.item()), self.st_out.clone()


_FP1_ENTITIES = ("青松", "苍鹰", "赤狐", "白鹿", "寒梅", "晨曦", "北风", "南山")
_FP1_ATTRS = ("口令", "暗号", "代号", "密钥", "编号", "信标")
_FP1_CODES = (
    "TJ79",
    "X402",
    "K815",
    "M336",
    "Q918",
    "B624",
    "N507",
    "R281",
    "TJ-2026-8891",
    "GH-4092-117",
    "SW-9083-552",
)
_COPY_PERSONS = ("林青", "沈默", "苏禾", "陈实", "周远", "顾岚")
_COPY_DISTRACTORS = (
    "无关干扰记录：今天档案馆例行维护。",
    "无关干扰记录：今天股市休市，各交易大厅暂停开放。",
    "无关干扰记录：明天上午九点召开季度行政例会。",
)


def _sample_fp1_recall_batch(
    rng: np.random.Generator,
    batch_size: int = 2,
    seq_bytes: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate 2-window associative recall episodes for end-to-end FP1 training."""
    w1_rows: list[list[int]] = []
    q_seqs: list[list[int]] = []
    q_tgts: list[list[int]] = []
    filler = list("背景说明：请保持连续记忆，稍后会按字段进行精确查询。".encode())
    for _ in range(batch_size):
        ent = str(_FP1_ENTITIES[int(rng.integers(0, len(_FP1_ENTITIES)))])
        attr = str(_FP1_ATTRS[int(rng.integers(0, len(_FP1_ATTRS)))])
        code = str(_FP1_CODES[int(rng.integers(0, len(_FP1_CODES)))])
        fact_b = list(f"记录：{ent}的{attr}是{code}。".encode())
        w1 = (fact_b + [EOS_BYTE] + fact_b + filler * 4)[:seq_bytes]
        if len(w1) < seq_bytes:
            w1 = w1 + [PAD_BYTE] * (seq_bytes - len(w1))
        w1_rows.append(w1)

        q_pref = list(f"请问{ent}的{attr}是什么？答：".encode())
        ans = list(code.encode("utf-8")) + [EOS_BYTE]
        seq = q_pref + ans
        q_seqs.append(seq[:-1])
        q_tgts.append([PAD_BYTE] * (len(q_pref) - 1) + ans)

    max_q = max(len(r) for r in q_seqs)
    x_q_rows = [r + [PAD_BYTE] * (max_q - len(r)) for r in q_seqs]
    y_q_rows = [r + [PAD_BYTE] * (max_q - len(r)) for r in q_tgts]
    return (
        torch.tensor(w1_rows, dtype=torch.long),
        torch.tensor(x_q_rows, dtype=torch.long),
        torch.tensor(y_q_rows, dtype=torch.long),
    )


_COPY_REVOKED_REPLIES = (
    "暂无有效档案记录。",
    "当前没有可用的有效记录。",
    "该条目已被撤回，无法引用。",
)


def _sample_copy_episode(
    rng: np.random.Generator, *, revoked: bool = False
) -> tuple[str, str, list[str], tuple[int, ...]]:
    code = str(_FP1_CODES[int(rng.integers(0, len(_FP1_CODES)))])
    person = str(_COPY_PERSONS[int(rng.integers(0, len(_COPY_PERSONS)))])
    rec0 = f"档案编号：{code}，负责人是{person}。"
    rec1 = str(_COPY_DISTRACTORS[int(rng.integers(0, len(_COPY_DISTRACTORS)))])
    prompt = "根据档案记录："
    if revoked:
        rev_reply = str(_COPY_REVOKED_REPLIES[int(rng.integers(0, len(_COPY_REVOKED_REPLIES)))])
        return prompt, rev_reply, [rec0, rec1], (0,)
    return prompt, f"编号{code}，负责人{person}", [rec0, rec1], ()


def _compute_stage_c_aux_loss(
    model: TaijiNativeCognitiveBackbone,
    rng: np.random.Generator,
    *,
    seq_bytes: int = 128,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Stage C unrolled FP1 KKT recall + backbone-detached U2 §7 copy_head supervision."""
    dev = model.encoder.byte_emb.weight.device
    dt = model.encoder.byte_emb.weight.dtype
    x_bg, _, _ = _sample_fp1_recall_batch(rng, batch_size=2, seq_bytes=seq_bytes)
    x_w, x_q, y_q = _sample_fp1_recall_batch(rng, batch_size=2, seq_bytes=seq_bytes)
    x_bg, x_w, x_q, y_q = x_bg.to(dev), x_w.to(dev), x_q.to(dev), y_q.to(dev)
    st0 = model.init_state(2, device=dev, dtype=dt)
    with torch.no_grad():
        _, _, st_pre = model(x_bg, state=st0, p_allowed=1.0)
    st_pre = st_pre.detach()
    _, _, st_w1 = model(x_w, state=st_pre, p_allowed=1.0)
    _, loss_fp1, _ = model(x_q, state=st_w1, labels=y_q, p_allowed=0.0)
    assert loss_fp1 is not None

    pr_a, tg_a, recs_a, rev_a = _sample_copy_episode(rng, revoked=False)
    loss_copy_a, _ = model.compute_experience_copy_loss(
        pr_a, tg_a, recs_a, revoked_indices=rev_a, append_eos=True, detach_backbone=True
    )
    pr_r, tg_r, recs_r, rev_r = _sample_copy_episode(rng, revoked=True)
    loss_copy_r, _ = model.compute_experience_copy_loss(
        pr_r,
        tg_r,
        recs_r,
        revoked_indices=rev_r,
        append_eos=True,
        copy_coverage_penalty=0.35,
        detach_backbone=True,
    )
    loss_copy = 0.5 * (loss_copy_a + loss_copy_r)
    total = 0.5 * loss_fp1 + loss_copy
    return total, {
        "aux_fp1_loss": round(float(loss_fp1.item()), 4),
        "aux_copy_loss": round(float(loss_copy.item()), 4),
    }


@torch.no_grad()
def _eval_fp1_recall_delta(
    model: TaijiNativeCognitiveBackbone, seq_bytes: int = 128
) -> dict[str, float]:
    """Deterministic cross-window probe measuring FP1 fast-memory write-vs-freeze NLL gain."""
    was_training = model.training
    model.eval()
    dev = model.encoder.byte_emb.weight.device
    dt = model.encoder.byte_emb.weight.dtype
    rng = np.random.default_rng(20261128)
    x_w, x_q, y_q = _sample_fp1_recall_batch(rng, batch_size=2, seq_bytes=seq_bytes)
    x_w, x_q, y_q = x_w.to(dev), x_q.to(dev), y_q.to(dev)
    st0 = model.init_state(2, device=dev, dtype=dt)
    _, _, st_w = model(x_w, state=st0, p_allowed=1.0)
    _, _, st_0 = model(x_w, state=st0, p_allowed=0.0)
    _, lw, _ = model(x_q, state=st_w, labels=y_q, p_allowed=0.0)
    _, l0, _ = model(x_q, state=st_0, labels=y_q, p_allowed=0.0)
    if was_training:
        model.train()
    nll_w = float(lw.item()) if lw is not None else 0.0
    nll_0 = float(l0.item()) if l0 is not None else 0.0
    return {
        "nll_write": round(nll_w, 4),
        "nll_freeze": round(nll_0, 4),
        "nll_gain": round(nll_0 - nll_w, 4),
    }


def _align_utf8_start(arr: np.ndarray, pos: int, max_pos: int) -> int:
    """Advance slice start past UTF-8 continuation bytes so eval windows start at char boundaries."""
    steps = 0
    while pos < max_pos and steps < 3 and 0x80 <= int(arr[pos]) <= 0xBF:
        pos += 1
        steps += 1
    return pos


@torch.no_grad()
def evaluate_val(
    model: TaijiNativeCognitiveBackbone,
    val_arr: np.ndarray,
    seq_bytes: int,
    batch_size: int,
    use_bf16: bool,
    n_batches: int = 16,
) -> tuple[float, float]:
    model.eval()
    dev = model.encoder.byte_emb.weight.device
    non_block = dev.type == "cuda"
    stride = seq_bytes + 1
    max_start = max(1, len(val_arr) - stride * batch_size - 4)
    max_win_start = max(0, len(val_arr) - stride)
    losses: list[float] = []
    for b in range(n_batches):
        base = (b * stride * batch_size) % max_start
        xs = []
        ys = []
        for k in range(batch_size):
            st = _align_utf8_start(val_arr, min(base + k * stride, max_win_start), max_win_start)
            seg = val_arr[st : st + stride].astype(np.int64)
            xs.append(seg[:-1])
            ys.append(seg[1:])
        xb = torch.from_numpy(np.stack(xs)).to(device=dev, non_blocking=non_block)
        yb = torch.from_numpy(np.stack(ys)).to(device=dev, non_blocking=non_block)
        if use_bf16:
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        else:
            _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        assert loss is not None
        losses.append(float(loss.item()))
    model.train()
    mean_loss = sum(losses) / max(1, len(losses))
    return round(mean_loss, 4), round(bits_per_byte(mean_loss), 4)


@torch.no_grad()
def _eval_slice_neg_loss(
    model: TaijiNativeCognitiveBackbone,
    val_arr: np.ndarray,
    seq_bytes: int,
    batch_size: int,
    use_bf16: bool,
    *,
    start_batch: int = 0,
    n_batches: int = 2,
) -> float:
    was_training = model.training
    model.eval()
    dev = model.encoder.byte_emb.weight.device
    non_block = dev.type == "cuda"
    stride = seq_bytes + 1
    max_start = max(1, len(val_arr) - stride * batch_size - 4)
    max_win_start = max(0, len(val_arr) - stride)
    total_loss = 0.0
    for b in range(start_batch, start_batch + n_batches):
        base = (b * stride * batch_size) % max_start
        xs = []
        ys = []
        for k in range(batch_size):
            st = _align_utf8_start(val_arr, min(base + k * stride, max_win_start), max_win_start)
            seg = val_arr[st : st + stride].astype(np.int64)
            xs.append(seg[:-1])
            ys.append(seg[1:])
        xb = torch.from_numpy(np.stack(xs)).to(device=dev, non_blocking=non_block)
        yb = torch.from_numpy(np.stack(ys)).to(device=dev, non_blocking=non_block)
        if use_bf16:
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        else:
            _, loss, _ = model(xb, labels=yb, p_allowed=1.0)
        assert loss is not None
        total_loss += float(loss.item())
    if was_training:
        model.train()
    return -(total_loss / max(1, n_batches))


@torch.no_grad()
def _compute_entropy_chunk_stats(
    model: TaijiNativeCognitiveBackbone,
    val_arr: np.ndarray,
    seq_bytes: int,
    use_bf16: bool,
    chunker: EntropyBoundaryChunker,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    dev = model.encoder.byte_emb.weight.device
    seg_len = min(seq_bytes, max(8, len(val_arr) - 1))
    xb = torch.from_numpy(val_arr[:seg_len].astype(np.int64)).unsqueeze(0).to(device=dev)
    if use_bf16:
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
            logits, _, _ = model(xb, p_allowed=0.0)
    else:
        logits, _, _ = model(xb, p_allowed=0.0)
    probs = F.softmax(logits[0].float(), dim=-1).clamp(min=1e-9)
    ent = -(probs * probs.log()).sum(dim=-1)
    spans = chunker.segment([float(v) for v in ent.tolist()])
    lengths = [end - start for start, end in spans]
    if was_training:
        model.train()
    return {
        "boundary_role": BOUNDARY_ROLE,
        "n_bytes": seg_len,
        "n_chunks": len(spans),
        "mean_chunk_len": round(sum(lengths) / max(1, len(lengths)), 3),
        "boundary_ratio": round(len(spans) / max(1, seg_len), 4),
    }


def _pack_capsule_meta(model: TaijiNativeCognitiveBackbone) -> dict[str, Any]:
    return {
        "n_residual": len(model.residual_groups),
        "unit_ids": [list(cast(StatefulNeuralGroup, g).unit_ids) for g in model.groups],
        "unit_branches": [list(cast(StatefulNeuralGroup, g).unit_branches) for g in model.groups],
        "retired_unit_ids": [
            list(cast(StatefulNeuralGroup, g).retired_unit_ids) for g in model.groups
        ],
        "dynamic_vocab": model.encoder.dynamic_vocab.to_dict(),
    }


def _apply_capsule_meta(model: TaijiNativeCognitiveBackbone, meta: dict[str, Any]) -> None:
    dv = meta.get("dynamic_vocab")
    if isinstance(dv, dict):
        model.encoder.dynamic_vocab = DynamicByteVocab.from_dict(dv)
    saved_ids = meta.get("unit_ids")
    if isinstance(saved_ids, list):
        for g_m, ids in zip(model.groups, saved_ids, strict=True):
            cast(StatefulNeuralGroup, g_m).unit_ids = list(ids)
    saved_branches = meta.get("unit_branches")
    if isinstance(saved_branches, list):
        for g_m, brs in zip(model.groups, saved_branches, strict=True):
            cast(StatefulNeuralGroup, g_m).unit_branches = list(brs)
    saved_retired = meta.get("retired_unit_ids")
    if isinstance(saved_retired, list):
        for g_m, rids in zip(model.groups, saved_retired, strict=True):
            cast(StatefulNeuralGroup, g_m).retired_unit_ids = list(rids)


def _restore_subject_state(
    model: TaijiNativeCognitiveBackbone,
    raw_state: Any,
    batch_size: int,
) -> NativeSubjectState:
    dev = model.encoder.byte_emb.weight.device
    fresh = model.init_state(batch_size, device=dev)
    if not isinstance(raw_state, dict):
        return fresh
    try:
        restored = NativeSubjectState.from_dict(raw_state, device=dev)
        if (
            len(restored.h_states) != len(fresh.h_states)
            or restored.h_states[0].shape[0] != batch_size
            or len(restored.unit_z) != len(fresh.unit_z)
            or any(a.shape != b.shape for a, b in zip(restored.unit_z, fresh.unit_z, strict=True))
            or len(restored.residual_h) != len(fresh.residual_h)
        ):
            return fresh
        return restored.detach()
    except Exception:
        return fresh


def _sync_state_after_growth(
    prev: NativeSubjectState | None,
    model: TaijiNativeCognitiveBackbone,
    batch_size: int,
) -> NativeSubjectState:
    fresh = model.init_state(batch_size)
    if prev is None:
        return fresh
    for i, h in enumerate(prev.h_states):
        if i < len(fresh.h_states) and h.shape == fresh.h_states[i].shape:
            fresh.h_states[i].copy_(h.to(dtype=fresh.h_states[i].dtype))
    for i, f in enumerate(prev.fast_memories):
        if i < len(fresh.fast_memories) and f.shape == fresh.fast_memories[i].shape:
            fresh.fast_memories[i].copy_(f.to(dtype=fresh.fast_memories[i].dtype))
    for i, (oz, oa) in enumerate(zip(prev.unit_z, prev.unit_a, strict=False)):
        if i < len(fresh.unit_z) and oz.shape[0] == batch_size:
            keep = min(int(oz.shape[1]), int(fresh.unit_z[i].shape[1]))
            fresh.unit_z[i][:, :keep].copy_(oz[:, :keep].to(dtype=fresh.unit_z[i].dtype))
            fresh.unit_a[i][:, :keep].copy_(oa[:, :keep].to(dtype=fresh.unit_a[i].dtype))
    if prev.wb_cache is not None and fresh.wb_cache is not None:
        fresh.wb_cache = prev.wb_cache.detach()
    return fresh.detach()


def _lr_for_step(
    step: int, warmup_steps: int, total_steps_est: int, max_lr: float, min_lr: float
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps_est - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _lr_for_budget(
    opt_step: int,
    warmup_steps: int,
    elapsed_sec: float,
    max_sec: float,
    warmup_end_sec: float | None,
    max_lr: float,
    min_lr: float,
) -> float:
    """Throughput-decoupled cosine LR annealing over remaining wall-clock budget `max_sec`."""
    if opt_step < warmup_steps:
        return max_lr * (opt_step + 1) / max(1, warmup_steps)
    t_base = warmup_end_sec if warmup_end_sec is not None else 0.0
    progress = min(1.0, max(0.0, (elapsed_sec - t_base) / max(1.0, max_sec - t_base)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    device = _resolve_device(str(getattr(args, "device", "cpu")))
    is_cuda = device.type == "cuda"
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    source_specs = _parse_source_specs(getattr(args, "source_spec", None))
    min_zh_ratio = float(getattr(args, "min_zh_ratio", 0.0))
    val_arr = _ensure_val_bytes(
        Path(args.val_bytes_path), source_specs=source_specs, min_zh_ratio=min_zh_ratio
    )

    cfg = NATIVE_PRESETS[args.preset]
    seq_bytes = 128 if args.smoke else cfg.max_seq_bytes
    batch_size = 2 if args.smoke else args.batch_size
    grad_accum = 1 if args.smoke else args.grad_accum
    tbptt_windows = 1 if args.smoke else max(1, int(getattr(args, "tbptt_windows", 1)))
    use_bf16 = args.dtype == "bfloat16"
    compile_mode = "none" if args.smoke else str(getattr(args, "compile", "none"))
    use_cuda_graph = not args.smoke and is_cuda and bool(getattr(args, "cuda_graph", False))
    mark_cg = getattr(torch.compiler, "cudagraph_mark_step_begin", None)

    ckpt_dir = Path(args.ckpt_dir)
    status_path = Path(args.status_path)
    metrics_path = Path(args.metrics_path)
    drive_sync_str = str(getattr(args, "drive_sync_dir", "")).strip()
    drive_sync_dir = Path(drive_sync_str) if drive_sync_str else None
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = ckpt_dir / "latest.pt"
    init_path = Path(args.init_from) if args.init_from else None
    opt_step = 0
    bytes_seen = 0
    resume_bytes_seen = 0
    best_val_loss = float("inf")
    resume_state: dict[str, Any] | None = None
    init_state: dict[str, Any] | None = None
    if args.resume and latest_ckpt.exists():
        resume_state = torch.load(latest_ckpt, map_location="cpu", weights_only=True)
    elif init_path is not None and init_path.exists():
        init_state = torch.load(init_path, map_location="cpu", weights_only=True)

    load_src = resume_state if resume_state is not None else init_state
    if isinstance(load_src, dict) and "cfg" in load_src:
        cfg = NativeBackboneConfig.from_dict(load_src["cfg"])

    raw_model = TaijiNativeCognitiveBackbone(cfg)
    if load_src is not None:
        capsule_meta = load_src.get("capsule_meta")
        if isinstance(capsule_meta, dict):
            for _ in range(int(capsule_meta.get("n_residual", 0))):
                raw_model.grow_group_neutral_()
            _apply_capsule_meta(raw_model, capsule_meta)
        macro_w = load_src.get("model", {}).get("encoder.macro_delta")
        if (
            isinstance(macro_w, torch.Tensor)
            and macro_w.shape != raw_model.encoder.macro_delta.shape
        ):
            raw_model.encoder.macro_delta = torch.nn.Parameter(torch.zeros_like(macro_w))
        raw_model.load_state_dict(load_src["model"])
        raw_model.growth_lineage = list(load_src.get("growth_lineage", []))

    raw_model = raw_model.to(device)
    if resume_state is not None:
        opt_step = int(resume_state.get("opt_step", 0))
        bytes_seen = int(resume_state.get("bytes_seen", 0))
        resume_bytes_seen = bytes_seen
        best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        subject_state: NativeSubjectState | None = _restore_subject_state(
            raw_model, resume_state.get("subject_state"), batch_size
        )
    else:
        subject_state = raw_model.init_state(batch_size, device=device)

    foreach_opt: bool | None = True if bool(getattr(args, "adamw_foreach", False)) else None
    fused_opt: bool = bool(getattr(args, "adamw_fused", False))
    opt = raw_model.build_optimizer(
        lr=args.max_lr,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        foreach=foreach_opt,
        fused=fused_opt,
    )
    if resume_state is not None and "opt" in resume_state:
        opt.load_state_dict(resume_state["opt"])

    train_model: Any = _maybe_compile(raw_model, compile_mode)
    cg_runner = _CudaGraphMicrostepRunner(
        raw_model,
        opt,
        device,
        tbptt_windows=tbptt_windows,
        grad_accum=grad_accum,
        use_bf16=use_bf16,
        enabled=use_cuda_graph,
    )
    params = raw_model.count_parameters()
    bytes_per_opt = batch_size * seq_bytes * grad_accum * tbptt_windows
    total_steps_est = max(100, int((args.max_hours * 3600.0 * 3500.0) / bytes_per_opt))

    policy_path = Path(args.policy_path)
    growth_controller = NativeGrowthController(load_growth_policy(policy_path))
    chunker = EntropyBoundaryChunker(entropy_threshold=2.0, min_chunk=2, max_chunk=16)
    outcome_router = OutcomeRouter(
        LearningPermissionPolicy(
            allow_slow_theta=True,
            max_retention_drop=growth_controller.policy.max_retention_drop,
            min_gain=growth_controller.policy.min_gain,
        )
    )

    train_bin_str = str(getattr(args, "train_bin_path", "")).strip()
    if train_bin_str:
        base_stream: Iterator[tuple[torch.Tensor, torch.Tensor]] = _stream_bin_chunks(
            Path(train_bin_str), seq_bytes, batch_size, seed=args.stream_seed
        )
    else:
        base_stream = _stream_byte_chunks(
            seq_bytes,
            batch_size,
            seed=args.stream_seed,
            source_specs=source_specs,
            min_zh_ratio=min_zh_ratio,
        )
    prefetch_n = int(getattr(args, "prefetch_batches", 0))
    prefetch_handle: _PrefetchStream | None = None
    if prefetch_n > 0:
        prefetch_handle = _PrefetchStream(base_stream, maxsize=prefetch_n, pin_memory=is_cuda)
        stream: Iterator[tuple[torch.Tensor, torch.Tensor]] = prefetch_handle
    else:
        stream = base_stream

    aux_rng = np.random.default_rng(int(args.stream_seed) + 17)
    t_start = time.monotonic()
    max_sec = args.max_hours * 3600.0
    warmup_end_sec: float | None = 0.0 if opt_step >= 400 else None
    if not args.smoke:
        print(
            f"[n38_native] start device={device.type} compile={compile_mode} "
            f"cuda_graph={use_cuda_graph} preset={args.preset} dtype={args.dtype} "
            f"threads={args.threads} params={params} opt_step={opt_step} "
            f"max_hours={args.max_hours}",
            flush=True,
        )
    last_train_loss = 0.0
    train_loss_ema: float | None = None
    last_val_loss = best_val_loss if math.isfinite(best_val_loss) else 0.0
    last_val_bpb = round(bits_per_byte(last_val_loss), 4) if last_val_loss > 0 else 0.0
    last_sample = ""
    last_aux_meta: dict[str, float] = {"aux_fp1_loss": 0.0, "aux_copy_loss": 0.0}
    last_fp1_probe: dict[str, float] = {"nll_write": 0.0, "nll_freeze": 0.0, "nll_gain": 0.0}
    last_chunk_stats: dict[str, Any] = {
        "boundary_role": BOUNDARY_ROLE,
        "n_bytes": 0,
        "n_chunks": 0,
        "mean_chunk_len": 0.0,
        "boundary_ratio": 0.0,
    }
    last_xb: torch.Tensor | None = None
    last_yb: torch.Tensor | None = None
    recent_batches: list[tuple[torch.Tensor, torch.Tensor]] = []

    req_max_steps = int(getattr(args, "max_steps", 0))
    max_opt_steps = 4 if args.smoke else (req_max_steps if req_max_steps > 0 else 10_000_000)
    eval_every = 2 if args.smoke else args.eval_every
    aux_every = 2 if args.smoke else args.aux_every
    save_every = int(getattr(args, "save_every", 0))
    last_saved_step = -1

    try:
        while opt_step < max_opt_steps:
            elapsed = time.monotonic() - t_start
            if not args.smoke and elapsed >= max_sec:
                break

            if args.smoke:
                lr = _lr_for_step(opt_step, 400, total_steps_est, args.max_lr, args.min_lr)
            else:
                if opt_step >= 400 and warmup_end_sec is None:
                    warmup_end_sec = elapsed
                lr = _lr_for_budget(
                    opt_step, 400, elapsed, max_sec, warmup_end_sec, args.max_lr, args.min_lr
                )
            for pg in opt.param_groups:
                pg["lr"] = lr

            cg_runner.zero_grad()
            accum_loss = 0.0
            for ga_idx in range(grad_accum):
                win_xs_cpu: list[torch.Tensor] = []
                win_ys_cpu: list[torch.Tensor] = []
                for _ in range(tbptt_windows):
                    xb_cpu, yb_cpu = next(stream)
                    last_xb, last_yb = xb_cpu, yb_cpu
                    recent_batches.append((xb_cpu.detach().cpu(), yb_cpu.detach().cpu()))
                    if len(recent_batches) > 8:
                        recent_batches.pop(0)
                    win_xs_cpu.append(xb_cpu)
                    win_ys_cpu.append(yb_cpu)

                cg_res = (
                    cg_runner.run_microstep(
                        win_xs_cpu,
                        win_ys_cpu,
                        subject_state,
                        allow_capture=(ga_idx == 0),
                    )
                    if cg_runner.can_run
                    else None
                )
                if cg_res is not None:
                    loss_val, subject_state = cg_res
                    accum_loss += loss_val / grad_accum
                else:
                    unroll_losses: list[torch.Tensor] = []
                    cur_st = subject_state
                    for xb_cpu, yb_cpu in zip(win_xs_cpu, win_ys_cpu, strict=True):
                        xb = xb_cpu.to(device=device, non_blocking=is_cuda)
                        yb = yb_cpu.to(device=device, non_blocking=is_cuda)
                        if is_cuda and compile_mode == "reduce-overhead" and callable(mark_cg):
                            mark_cg()
                        if use_bf16:
                            with torch.amp.autocast(device.type, dtype=torch.bfloat16):
                                _, w_loss, cur_st = train_model(xb, state=cur_st, labels=yb)
                        else:
                            _, w_loss, cur_st = train_model(xb, state=cur_st, labels=yb)
                        assert w_loss is not None
                        unroll_losses.append(w_loss)
                    loss_chain = torch.stack(unroll_losses).mean()
                    (loss_chain / grad_accum).backward()
                    accum_loss += float(loss_chain.item()) / grad_accum
                    assert cur_st is not None
                    subject_state = cur_st.detach()
            if aux_every > 0 and args.aux_weight > 0.0 and (opt_step + 1) % aux_every == 0:
                aux_loss, last_aux_meta = _compute_stage_c_aux_loss(
                    raw_model, aux_rng, seq_bytes=min(128, seq_bytes)
                )
                (args.aux_weight * aux_loss).backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()

            opt_step += 1
            bytes_seen += bytes_per_opt
            last_train_loss = round(accum_loss, 4)
            train_loss_ema = (
                accum_loss
                if train_loss_ema is None
                else (0.95 * train_loss_ema + 0.05 * accum_loss)
            )
            elapsed = time.monotonic() - t_start
            bps = round((bytes_seen - resume_bytes_seen) / max(1e-3, elapsed), 1)
            progress_pct = round(min(100.0, 100.0 * elapsed / max(1.0, max_sec)), 2)

            if opt_step % eval_every == 0 or opt_step == 1:
                last_val_loss, last_val_bpb = evaluate_val(
                    raw_model,
                    val_arr,
                    seq_bytes,
                    batch_size,
                    use_bf16,
                    n_batches=4 if args.smoke else 16,
                )
                last_fp1_probe = _eval_fp1_recall_delta(raw_model, seq_bytes=min(128, seq_bytes))
                last_chunk_stats = _compute_entropy_chunk_stats(
                    raw_model, val_arr, seq_bytes, use_bf16, chunker
                )
                growth_controller.refresh_policy(policy_path)
                if (
                    not args.smoke
                    and opt_step >= args.min_growth_step
                    and growth_controller.policy.auto_grow_enabled
                    and last_xb is not None
                    and last_yb is not None
                ):
                    lr_ratio = float(lr) / max(1e-12, float(args.max_lr))
                    proposal = growth_controller.propose_action(
                        raw_model,
                        last_val_loss,
                        step=opt_step,
                        train_loss=train_loss_ema,
                        lr_ratio=lr_ratio,
                    )
                    if proposal.get("action", "no_grow") != "no_grow":
                        cg_runner.invalidate()
                        old_handles = raw_model.snapshot_param_handles()
                        adapt_xb, adapt_yb = last_xb, last_yb
                        adapt_batches = list(recent_batches) or [(adapt_xb, adapt_yb)]
                        adapt_batches_dev = [
                            (bx.to(device=device), by.to(device=device)) for bx, by in adapt_batches
                        ]
                        adapt_lr = max(
                            float(args.min_lr), float(getattr(args, "shadow_adapt_lr", 5e-4))
                        )
                        adapt_epochs = max(1, int(getattr(args, "shadow_adapt_epochs", 3)))

                        def _shadow_adapt(
                            cand: TaijiNativeCognitiveBackbone,
                            *,
                            lr_val: float = adapt_lr,
                            epochs: int = adapt_epochs,
                            batches: list[tuple[torch.Tensor, torch.Tensor]] = adapt_batches_dev,
                            bf16: bool = use_bf16,
                            cand_dev: torch.device = device,
                        ) -> None:
                            s_opt = torch.optim.AdamW(
                                cand.parameters(), lr=lr_val, weight_decay=0.0
                            )
                            for _ in range(epochs):
                                for x_b, y_b in batches:
                                    s_opt.zero_grad(set_to_none=True)
                                    if bf16:
                                        with torch.amp.autocast(
                                            cand_dev.type, dtype=torch.bfloat16
                                        ):
                                            _, s_loss, _ = cand(x_b, labels=y_b)
                                    else:
                                        _, s_loss, _ = cand(x_b, labels=y_b)
                                    assert s_loss is not None
                                    s_loss.backward()
                                    cand.apply_selective_plasticity_grad_mask(
                                        freeze_mature_slow=True, freeze_backbone=True
                                    )
                                    torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0)
                                    s_opt.step()

                        grown_model, g_receipt = growth_controller.run_shadow_growth_cycle(
                            raw_model,
                            proposal,
                            adapt_fn=_shadow_adapt,
                            eval_old_fn=lambda m: _eval_slice_neg_loss(
                                m,
                                val_arr,
                                seq_bytes,
                                batch_size,
                                use_bf16,
                                start_batch=0,
                                n_batches=4,
                            ),
                            eval_new_fn=lambda m: _eval_slice_neg_loss(
                                m,
                                val_arr,
                                seq_bytes,
                                batch_size,
                                use_bf16,
                                start_batch=4,
                                n_batches=4,
                            ),
                            sample_input=adapt_xb[:1, : min(64, adapt_xb.shape[1])].to(
                                device=device
                            ),
                            probe_batch=(
                                adapt_xb.to(device=device),
                                adapt_yb.to(device=device),
                            ),
                            probe_batches=adapt_batches_dev,
                            outcome_router=outcome_router,
                            seed=opt_step,
                        )
                        receipts_path = status_path.parent / "growth_receipts.jsonl"
                        with receipts_path.open("a", encoding="utf-8") as rf:
                            rf.write(json.dumps(g_receipt, ensure_ascii=False) + "\n")
                        if g_receipt.get("accepted"):
                            raw_model = grown_model
                            raw_model.migrate_adamw_state_(opt, old_handles)
                            subject_state = _sync_state_after_growth(
                                subject_state, raw_model, batch_size
                            )
                            params = raw_model.count_parameters()
                            train_model = _maybe_compile(raw_model, compile_mode)
                            cg_runner.invalidate(new_model=raw_model)

                recycle_every = int(getattr(args, "recycle_every", 2000))
                if (
                    not args.smoke
                    and opt_step >= args.min_growth_step
                    and recycle_every > 0
                    and opt_step % recycle_every == 0
                ):
                    growth_controller.refresh_policy(policy_path)
                    cg_runner.invalidate()
                    old_handles = raw_model.snapshot_param_handles()
                    probe_bs = min(batch_size, 4)
                    probe_stride = seq_bytes + 1
                    probe_max_win = max(0, len(val_arr) - probe_stride)
                    probe_xbs: list[torch.Tensor] = []
                    for pb_i in range(2):
                        p_xs = []
                        p_base = (pb_i * probe_stride * probe_bs) % max(
                            1, len(val_arr) - probe_stride * probe_bs - 4
                        )
                        for pk in range(probe_bs):
                            pst = _align_utf8_start(
                                val_arr,
                                min(p_base + pk * probe_stride, probe_max_win),
                                probe_max_win,
                            )
                            p_xs.append(val_arr[pst : pst + seq_bytes].astype(np.int64))
                        probe_xbs.append(torch.from_numpy(np.stack(p_xs)).to(device=device))
                    recycled_model, r_receipt = growth_controller.run_shadow_recycle_cycle(
                        raw_model,
                        eval_old_fn=lambda m: _eval_slice_neg_loss(
                            m, val_arr, seq_bytes, batch_size, use_bf16, start_batch=0, n_batches=2
                        ),
                        probe_inputs=probe_xbs,
                        outcome_router=outcome_router,
                    )
                    if r_receipt.get("action") != "no_recycle":
                        receipts_path = status_path.parent / "growth_receipts.jsonl"
                        with receipts_path.open("a", encoding="utf-8") as rf:
                            rf.write(json.dumps(r_receipt, ensure_ascii=False) + "\n")
                    if r_receipt.get("accepted"):
                        raw_model = recycled_model
                        raw_model.migrate_adamw_state_(opt, old_handles)
                        subject_state = _sync_state_after_growth(
                            subject_state, raw_model, batch_size
                        )
                        params = raw_model.count_parameters()
                        train_model = _maybe_compile(raw_model, compile_mode)
                        cg_runner.invalidate(new_model=raw_model)

                sample_prompt = "今天我们一起"
                last_sample_cont, _ = raw_model.generate_utf8(
                    sample_prompt,
                    max_new_bytes=16 if args.smoke else 64,
                    temperature=0.35,
                )
                last_sample = f"{sample_prompt}{last_sample_cont}"

                should_save_latest = save_every <= 0 or (opt_step % save_every == 0)
                is_new_best = last_val_loss < best_val_loss
                if should_save_latest or is_new_best:
                    ckpt_payload = {
                        "model": raw_model.state_dict(),
                        "cfg": raw_model.cfg.to_dict(),
                        "growth_lineage": list(raw_model.growth_lineage),
                        "capsule_meta": _pack_capsule_meta(raw_model),
                        "subject_state": (
                            subject_state.to_dict() if subject_state is not None else None
                        ),
                        "opt": opt.state_dict(),
                        "opt_step": opt_step,
                        "bytes_seen": bytes_seen,
                        "best_val_loss": min(best_val_loss, last_val_loss),
                        "preset": args.preset,
                    }
                    if should_save_latest:
                        _atomic_save_pt(latest_ckpt, ckpt_payload)
                        last_saved_step = opt_step
                    if is_new_best:
                        best_val_loss = last_val_loss
                        _atomic_save_pt(ckpt_dir / "best.pt", ckpt_payload)

                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "ts_utc": datetime.now(UTC).isoformat(),
                                "opt_step": opt_step,
                                "bytes_seen": bytes_seen,
                                "bytes_per_sec": bps,
                                "elapsed_sec": round(elapsed, 1),
                                "train_loss": last_train_loss,
                                "val_loss": last_val_loss,
                                "val_bpb": last_val_bpb,
                                "lr": round(lr, 7),
                                "params": params,
                                "aux_fp1_loss": last_aux_meta["aux_fp1_loss"],
                                "aux_copy_loss": last_aux_meta["aux_copy_loss"],
                                "fp1_probe": last_fp1_probe,
                                "entropy_chunk_stats": last_chunk_stats,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if drive_sync_dir is not None and (should_save_latest or is_new_best):
                    sync_list = [
                        metrics_path,
                        status_path,
                        status_path.parent / "growth_receipts.jsonl",
                    ]
                    if should_save_latest:
                        sync_list.append(latest_ckpt)
                    if is_new_best:
                        sync_list.append(ckpt_dir / "best.pt")
                    _sync_artifacts_to_dir(sync_list, drive_sync_dir)
                if not args.smoke:
                    print(
                        f"[n38_native] step={opt_step} bps={bps:.1f} elapsed={elapsed:.1f}s "
                        f"train={last_train_loss:.4f} val={last_val_loss:.4f} bpb={last_val_bpb:.4f} "
                        f"lr={lr:.2e} fp1_gain={last_fp1_probe['nll_gain']:.4f}",
                        flush=True,
                    )

            if opt_step % 10 == 0 or opt_step == 1 or args.smoke:
                _atomic_write_json(
                    status_path,
                    {
                        "schema": "taiji-n38-native-training-status-v2",
                        "architecture": "taiji-native-byte-group-v4",
                        "input_encoding": "raw_utf8_bytes_259",
                        "non_transformer": True,
                        "subject_state_persisted": True,
                        "status": "running",
                        "device": device.type,
                        "compile": compile_mode,
                        "cuda_graph": cg_runner.is_captured,
                        "preset": args.preset,
                        "dtype": args.dtype,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "threads": args.threads,
                        "params": params,
                        "pid": os.getpid(),
                        "opt_step": opt_step,
                        "bytes_seen": bytes_seen,
                        "bytes_per_sec": bps,
                        "elapsed_sec": round(elapsed, 1),
                        "max_hours": args.max_hours,
                        "progress_pct": progress_pct,
                        "train_loss": last_train_loss,
                        "val_loss": last_val_loss,
                        "val_bpb": last_val_bpb,
                        "best_val_loss": (
                            round(best_val_loss, 4) if math.isfinite(best_val_loss) else 0
                        ),
                        "lr": round(lr, 7),
                        "aux_fp1_loss": last_aux_meta["aux_fp1_loss"],
                        "aux_copy_loss": last_aux_meta["aux_copy_loss"],
                        "fp1_probe": last_fp1_probe,
                        "sample_generation": last_sample,
                        "entropy_chunk_stats": last_chunk_stats,
                        "growth_controller_receipts_count": len(growth_controller.history),
                        "topology": raw_model.topology_summary(),
                        "updated_utc": datetime.now(UTC).isoformat(),
                    },
                )
    finally:
        if prefetch_handle is not None:
            prefetch_handle.close()

    if opt_step > 0 and last_saved_step != opt_step and not args.smoke:
        ckpt_payload = {
            "model": raw_model.state_dict(),
            "cfg": raw_model.cfg.to_dict(),
            "growth_lineage": list(raw_model.growth_lineage),
            "capsule_meta": _pack_capsule_meta(raw_model),
            "subject_state": subject_state.to_dict() if subject_state is not None else None,
            "opt": opt.state_dict(),
            "opt_step": opt_step,
            "bytes_seen": bytes_seen,
            "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else last_val_loss,
            "preset": args.preset,
        }
        _atomic_save_pt(latest_ckpt, ckpt_payload)

    final_payload = {
        "schema": "taiji-n38-native-training-status-v2",
        "architecture": "taiji-native-byte-group-v4",
        "input_encoding": "raw_utf8_bytes_259",
        "non_transformer": True,
        "subject_state_persisted": True,
        "status": "completed",
        "device": device.type,
        "compile": compile_mode,
        "cuda_graph": cg_runner.is_captured,
        "preset": args.preset,
        "params": params,
        "pid": os.getpid(),
        "opt_step": opt_step,
        "bytes_seen": bytes_seen,
        "val_loss": last_val_loss,
        "val_bpb": last_val_bpb,
        "best_val_loss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else 0,
        "aux_fp1_loss": last_aux_meta["aux_fp1_loss"],
        "aux_copy_loss": last_aux_meta["aux_copy_loss"],
        "fp1_probe": last_fp1_probe,
        "sample_generation": last_sample,
        "entropy_chunk_stats": last_chunk_stats,
        "growth_controller_receipts_count": len(growth_controller.history),
        "topology": raw_model.topology_summary(),
        "updated_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(status_path, final_payload)
    if drive_sync_dir is not None:
        _sync_artifacts_to_dir(
            [
                ckpt_dir / "best.pt",
                latest_ckpt,
                status_path,
                metrics_path,
                status_path.parent / "growth_receipts.jsonl",
            ],
            drive_sync_dir,
        )
    return final_payload


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="N38.2.02 态极 Native Byte-Group CPU Pretraining")
    ap.add_argument("--preset", default="native_byte_mid", choices=sorted(NATIVE_PRESETS))
    ap.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--compile", default="none", choices=("none", "default", "reduce-overhead"))
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dtype", default="float32", choices=("bfloat16", "float32"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--tbptt-windows", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--max-lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--aux-every", type=int, default=20)
    ap.add_argument("--aux-weight", type=float, default=0.10)
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--source-spec", action="append", default=[])
    ap.add_argument("--train-bin-path", default="")
    ap.add_argument("--prefetch-batches", type=int, default=0)
    ap.add_argument("--min-zh-ratio", type=float, default=0.0)
    ap.add_argument("--recycle-every", type=int, default=2000)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--val-bytes-path", default=str(VAL_BYTES_PATH))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--status-path", default=str(STATUS_PATH))
    ap.add_argument("--metrics-path", default=str(METRICS_PATH))
    ap.add_argument("--drive-sync-dir", default="")
    ap.add_argument("--policy-path", default=str(DEFAULT_POLICY_PATH))
    ap.add_argument("--min-growth-step", type=int, default=1000)
    ap.add_argument("--shadow-adapt-lr", type=float, default=5e-4)
    ap.add_argument("--shadow-adapt-epochs", type=int, default=3)
    ap.add_argument("--adamw-foreach", action="store_true")
    ap.add_argument("--adamw-fused", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            args.ckpt_dir = str(tmp_p / "checkpoints")
            args.status_path = str(tmp_p / "native_backbone_status.json")
            args.metrics_path = str(tmp_p / "training_metrics.jsonl")
            out = run_training(args)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

    out = run_training(args)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
