"""Offline `uint16` `.bin` packer for 态极 Native Byte-Group Pretraining.

Pre-encodes deduplicated, filtered raw UTF-8 documents (+ `EOS_BYTE = 256`) into an
OS-page-cached `uint16` binary stream + `.meta.json` summary so training (especially
on Colab L4 / CUDA or CPU fast runs) uses zero-copy `np.memmap` instead of online JSONL parsing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training.n38_2_02_pretrain_native_zh import (  # noqa: E402
    _atomic_write_json,
    _cjk_ratio,
    _ensure_val_bytes,
    _expand_source_files,
    _iter_source_texts,
    _parse_source_specs,
    _text_digest16,
)
from taiji.native_cognitive_backbone import EOS_BYTE  # noqa: E402

DEFAULT_STAGE2_PACK_SPECS: list[str] = [
    "data/simple_zh/simple_zh_texts.jsonl:0.45",
    "data/simple_zh/shared_core.jsonl:0.20",
    "data/ultradata/SFT-2605/data/no_think/Chinese-general:0.15",
    "data/simple_zh/dialogue_extended_clean.jsonl:0.10",
    "data/p3b_all_fresh.jsonl:0.10",
]

_BOILERPLATE_LINE_RE = re.compile(r"^(?:作者|来源|出处)\s*[：:].*$")
_MD_HEADING_RE = re.compile(r"(?:^|\n)#{1,6}\s+")
_SYNTH_TMPL_RE = re.compile(r"(?:^|\n)(?:推理|问题|答|步骤)\s*\d+\s*[：:]")
_MCQ_A_RE = re.compile(r"(?:选项\s*A|\[A\]|(?:^|\n)\s*A[．.、：:])")
_MCQ_B_RE = re.compile(r"(?:选项\s*B|\[B\]|(?:^|\n)\s*B[．.、：:])")
_MCQ_C_RE = re.compile(r"(?:选项\s*C|\[C\]|(?:^|\n)\s*C[．.、：:])")
_NUMBERED_BULLET_RE = re.compile(r"^\d+[.、]\s+")
_META_PHRASES = (
    "关键词调整",
    "科普文章（剧本格式）",
    "仔细阅读下面这道选择题",
    "这是一道需综合运用",
    "选项如下：",
)
_EXTERNAL_PERSONA_PATTERNS = (
    "You are Codex",
    "based on GPT",
    "ChatGPT",
    "OpenAI",
    "Anthropic",
    "DeepSeek",
    "通义千问",
    "文心一言",
    "【系统】You are",
    "You are Claude",
    "I am Claude",
    "as an AI language model",
    "作为一个人工智能助手",
)


def _clean_pretrain_text(txt: str, *, single_newline: bool = True) -> str | None:
    """Normalize prose newlines/boilerplate and reject Markdown/template/MCQ/persona docs."""
    normalized = (
        txt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    lines = [ln.rstrip() for ln in normalized.split("\n")]
    while lines and (not lines[0].strip() or _BOILERPLATE_LINE_RE.match(lines[0].strip())):
        lines.pop(0)
    if single_newline:
        cleaned = re.sub(r"\n+", "\n", "\n".join(ln for ln in lines if ln.strip())).strip()
    else:
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(cleaned) < 32:
        return None
    if _MD_HEADING_RE.search(cleaned) or cleaned.count("**") >= 2:
        return None
    if _SYNTH_TMPL_RE.search(cleaned):
        return None
    if _MCQ_A_RE.search(cleaned) and _MCQ_B_RE.search(cleaned) and _MCQ_C_RE.search(cleaned):
        return None
    if any(phrase in cleaned for phrase in _META_PHRASES):
        return None
    if any(pat in cleaned for pat in _EXTERNAL_PERSONA_PATTERNS):
        return None

    non_empty = [ln.lstrip() for ln in cleaned.split("\n") if ln.strip()]
    if len(non_empty) >= 3:
        bullet_cnt = sum(
            1
            for ln in non_empty
            if ln.startswith(("- ", "* ")) or bool(_NUMBERED_BULLET_RE.match(ln))
        )
        if bullet_cnt / len(non_empty) > 0.40:
            return None
    return cleaned


def _pack_clean_val_bytes(
    out_val: Path,
    *,
    max_bytes: int,
    source_specs: Sequence[tuple[Path, float]],
    min_zh_ratio: float,
    clean_pretrain: bool,
    single_newline: bool = True,
    already_val_split: bool = False,
) -> np.ndarray:
    """Pack whole UTF-8 validation docs from `val_split=True` with optional clean filter."""
    out_val.parent.mkdir(parents=True, exist_ok=True)
    specs = [(p, float(w)) for p, w in source_specs if _expand_source_files(p) and float(w) > 0.0]
    if not specs:
        return np.zeros((0,), dtype=np.uint16)

    total_w = sum(w for _, w in specs)
    seen: set[str] = set()
    per_source_docs: list[list[list[int]]] = []
    for src, w in specs:
        quota = max(1, int(round(max_bytes * (w / total_w))))
        src_docs: list[list[int]] = []
        src_bytes = 0
        for raw_txt in _iter_source_texts(
            src, val_split=not already_val_split, loop=False, min_zh_ratio=min_zh_ratio
        ):
            txt: str | None = raw_txt
            if clean_pretrain:
                txt = _clean_pretrain_text(raw_txt, single_newline=single_newline)
                if txt is None or (min_zh_ratio > 0.0 and _cjk_ratio(txt) < min_zh_ratio):
                    continue
            assert txt is not None
            dig = _text_digest16(txt)
            if dig in seen:
                continue
            doc_bytes = txt.encode("utf-8")
            if "\ufffd" in doc_bytes.decode("utf-8", errors="replace"):
                continue
            doc_tokens = list(doc_bytes) + [EOS_BYTE]
            if len(doc_tokens) > max_bytes:
                continue
            if src_docs and src_bytes + len(doc_tokens) > quota:
                break
            seen.add(dig)
            src_docs.append(doc_tokens)
            src_bytes += len(doc_tokens)
            if src_bytes >= quota:
                break
        per_source_docs.append(src_docs)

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
            for raw_txt in _iter_source_texts(
                src, val_split=not already_val_split, loop=False, min_zh_ratio=min_zh_ratio
            ):
                txt = (
                    _clean_pretrain_text(raw_txt, single_newline=single_newline)
                    if clean_pretrain
                    else raw_txt
                )
                if txt is None or (min_zh_ratio > 0.0 and _cjk_ratio(txt) < min_zh_ratio):
                    continue
                dig = _text_digest16(txt)
                if dig in seen:
                    continue
                doc_tokens = list(txt.encode("utf-8")) + [EOS_BYTE]
                if len(buf) + len(doc_tokens) > max_bytes:
                    continue
                seen.add(dig)
                buf.extend(doc_tokens)
                if len(buf) >= max_bytes:
                    break
            if len(buf) >= max_bytes:
                break

    arr = np.array(buf[:max_bytes], dtype=np.uint16)
    tmp = out_val.with_name(f".{out_val.name}.{os.getpid()}.tmp")
    arr.tofile(tmp)
    os.replace(tmp, out_val)
    return arr


def pack_native_zh_bin(
    out_train: Path,
    *,
    source_specs: Sequence[tuple[Path, float]] | None = None,
    val_source_specs: Sequence[tuple[Path, float]] | None = None,
    min_zh_ratio: float = 0.5,
    max_train_mb: float = 256.0,
    seed: int = 20261201,
    out_val: Path | None = None,
    max_val_bytes: int = 1_000_000,
    clean_pretrain: bool = False,
    single_newline: bool = True,
) -> dict[str, Any]:
    """Pack curated UTF-8 JSONL corpora into a `uint16` training binary (+ optional val binary)."""
    parsed_defaults = _parse_source_specs(DEFAULT_STAGE2_PACK_SPECS) or []
    raw_specs = list(source_specs) if source_specs is not None else parsed_defaults
    specs = [(p, float(w)) for p, w in raw_specs if _expand_source_files(p) and float(w) > 0.0]
    if not specs:
        raise FileNotFoundError("No valid training source files found for packing")

    target_tokens = max(1, int(round(float(max_train_mb) * 1024.0 * 1024.0)))
    active = [True] * len(specs)
    iters = [
        _iter_source_texts(p, val_split=False, loop=True, min_zh_ratio=min_zh_ratio)
        for p, _ in specs
    ]
    rng = np.random.default_rng(seed)
    seen: set[str] = set()

    out_train.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_train.parent / f".{out_train.name}.{os.getpid()}.tmp"
    buf: list[int] = []
    flush_threshold = 524_288
    total_tokens = 0
    total_docs = 0
    bad_utf8_docs = 0
    filtered_template_docs = 0
    lf_count = 0
    lf2_count = 0
    per_source_docs = [0] * len(specs)
    per_source_tokens = [0] * len(specs)

    try:
        with tmp_path.open("wb") as fh:
            while total_tokens < target_tokens and any(active):
                active_weights = np.array(
                    [w if active[i] else 0.0 for i, (_, w) in enumerate(specs)],
                    dtype=np.float64,
                )
                w_sum = float(active_weights.sum())
                if w_sum <= 0.0:
                    break
                src_idx = int(rng.choice(len(specs), p=active_weights / w_sum))

                picked_txt: str | None = None
                fallback_clean: str | None = None
                dup_budget = 128
                try:
                    for _ in range(50_000):
                        raw_cand = next(iters[src_idx])
                        cand: str | None = raw_cand
                        if clean_pretrain:
                            cand = _clean_pretrain_text(raw_cand, single_newline=single_newline)
                            if cand is None or (
                                min_zh_ratio > 0.0 and _cjk_ratio(cand) < min_zh_ratio
                            ):
                                filtered_template_docs += 1
                                continue
                        assert cand is not None
                        fallback_clean = cand
                        dig = _text_digest16(cand)
                        if dig not in seen:
                            if len(seen) >= 200_000:
                                seen.clear()
                            seen.add(dig)
                            picked_txt = cand
                            break
                        dup_budget -= 1
                        if dup_budget <= 0:
                            picked_txt = fallback_clean
                            break
                    if picked_txt is None:
                        picked_txt = fallback_clean
                except StopIteration:
                    picked_txt = fallback_clean

                if picked_txt is None:
                    active[src_idx] = False
                    continue

                doc_bytes = picked_txt.encode("utf-8")
                if "\ufffd" in doc_bytes.decode("utf-8", errors="replace"):
                    bad_utf8_docs += 1
                    continue
                doc_tokens = list(doc_bytes) + [EOS_BYTE]
                if total_tokens > 0 and total_tokens + len(doc_tokens) > target_tokens:
                    break
                if len(doc_tokens) > target_tokens and total_tokens == 0:
                    doc_tokens = doc_tokens[:target_tokens]

                buf.extend(doc_tokens)
                total_tokens += len(doc_tokens)
                total_docs += 1
                lf_count += picked_txt.count("\n")
                lf2_count += picked_txt.count("\n\n")
                per_source_docs[src_idx] += 1
                per_source_tokens[src_idx] += len(doc_tokens)

                if len(buf) >= flush_threshold:
                    np.asarray(buf, dtype=np.uint16).tofile(fh)
                    buf.clear()

            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(fh)
                buf.clear()

        if total_tokens == 0:
            raise RuntimeError("Packed zero training tokens; check filters and source files")
        os.replace(tmp_path, out_train)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    val_info: dict[str, Any] | None = None
    if out_val is not None:
        if out_val.exists():
            out_val.unlink()
        val_specs = (
            [
                (p, float(w))
                for p, w in val_source_specs
                if _expand_source_files(p) and float(w) > 0.0
            ]
            if val_source_specs is not None
            else specs
        )
        if clean_pretrain:
            val_arr = _pack_clean_val_bytes(
                out_val,
                max_bytes=int(max_val_bytes),
                source_specs=val_specs,
                min_zh_ratio=min_zh_ratio,
                clean_pretrain=True,
                single_newline=single_newline,
                already_val_split=val_source_specs is not None,
            )
        else:
            val_arr = _ensure_val_bytes(
                out_val,
                max_bytes=int(max_val_bytes),
                source_specs=val_specs,
                min_zh_ratio=min_zh_ratio,
            )
        val_bs = bytes(int(x) for x in val_arr.tolist() if int(x) < 256)
        val_info = {
            "path": str(out_val),
            "tokens": int(val_arr.size),
            "lf_count": val_bs.count(10),
            "lf2_count": val_bs.count(b"\n\n"),
        }

    meta: dict[str, Any] = {
        "schema": "taiji-n38-native-packed-bin-v1",
        "out_train": str(out_train),
        "tokens": total_tokens,
        "file_bytes": int(out_train.stat().st_size),
        "docs": total_docs,
        "bad_utf8_docs": bad_utf8_docs,
        "clean_pretrain": bool(clean_pretrain),
        "single_newline": bool(single_newline),
        "lf_count": lf_count,
        "lf2_count": lf2_count,
        "filtered_template_docs": filtered_template_docs,
        "min_zh_ratio": float(min_zh_ratio),
        "seed": int(seed),
        "sources": [
            {
                "path": str(p),
                "weight": float(w),
                "docs": per_source_docs[i],
                "tokens": per_source_tokens[i],
            }
            for i, (p, w) in enumerate(specs)
        ],
        "val": val_info,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    meta_path = Path(f"{out_train}.meta.json")
    _atomic_write_json(meta_path, meta)
    return meta


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Pack UTF-8 JSONL corpora into uint16 memmap .bin")
    ap.add_argument("--source-spec", action="append", default=[])
    ap.add_argument("--val-source-spec", action="append", default=[])
    ap.add_argument("--min-zh-ratio", type=float, default=0.5)
    ap.add_argument(
        "--out-train",
        default=str(ROOT / "data" / "n38_native_zh_v4_s2" / "train_bytes_v4_s2_zh.bin"),
    )
    ap.add_argument("--out-val", default="")
    ap.add_argument("--max-train-mb", type=float, default=256.0)
    ap.add_argument("--max-val-bytes", type=int, default=1_000_000)
    ap.add_argument("--clean-pretrain", action="store_true")
    ap.add_argument("--keep-double-newline", action="store_true")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    raw_specs = args.source_spec or DEFAULT_STAGE2_PACK_SPECS
    specs = _parse_source_specs(raw_specs)
    val_specs = _parse_source_specs(args.val_source_spec) if args.val_source_spec else None
    out_val = Path(args.out_val) if str(args.out_val).strip() else None
    meta = pack_native_zh_bin(
        Path(args.out_train),
        source_specs=specs,
        val_source_specs=val_specs,
        min_zh_ratio=float(args.min_zh_ratio),
        max_train_mb=float(args.max_train_mb),
        seed=int(args.seed),
        out_val=out_val,
        max_val_bytes=int(args.max_val_bytes),
        clean_pretrain=bool(args.clean_pretrain),
        single_newline=not bool(args.keep_double_newline),
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
