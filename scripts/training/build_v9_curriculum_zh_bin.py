"""Build the v9 clean curriculum bins (v2 rebuild: dedup, quality filters, doc splitting).

Fixes versus the 2026-12-08 v9 bins:
- Global exact dedup + normalized-prefix near-dedup across all training sources (and val overlap).
- Web-noise filters (promo/QR/CTA/editor tails, chapter-novel serials, book metadata), stricter
  teacher-script filtering, and optional eval-prompt decontamination.
- ``zh_code_reasoning`` only accepts ``kind == "code"`` rows from the mixed v7.1 reasoning file;
  generic ``kind == "knowledge"`` prose no longer consumes the code quota.
- Long documents are split on paragraph/sentence boundaries instead of hard-truncated at 6000 chars.
- No cyclic source reuse (``curriculum_core`` cannot loop a file to fill its quota); exhausted
  buckets redistribute their remaining quota to still-active buckets.
- Exact doc-boundary stopping for both train and val bins: every emitted doc ends with EOS and is
  valid UTF-8 (no mid-character cut at the end of the val bin).
- Synthetic cognitive drills use widened parameter ranges (``wide=True``) and are deduplicated
  like all other sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from scripts.training.build_v8_curriculum_zh_bin import (
    EOS_BYTE,
    generate_synthetic_cognitive_doc,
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

_HTML_NOISE_PATTERNS = (
    'rel="nofollow"',
    "rel=”nofollow”",
    "rel='nofollow'",
    "href=",
    "</a>",
    "<div",
    "<span",
)

# Improved teacher-script rule: catches ASCII-colon and titled variants as well.
_TEACHER_COLON_RE = re.compile(r"(?:老师|教师|讲师)\s*[:：]")
_COUNTING_START_PREFIXES = ("从0数到", "从1数到")

# Web-noise rules (applied to the web-derived buckets only: zh_ultrafine / zh_knowledge).
_PROMO_RE = re.compile(
    r"点击(?:下方|上方|这里|进入|阅读|原文|关注|后台|菜单|链接|查看)"
    r"|长按.{0,8}(?:识别|扫码|二维码|关注)"
    r"|扫描.{0,6}(?:二维码|图片)"
    r"|识别.{0,6}二维码"
    r"|二维码|扫码"
    r"|关注(?:我们|公众号|官方|微信号)|微信公众号|公众号\s*[:：]|加微信|微信号"
    r"|微信(?:群|交流群|技术群)|加群|入群|粉丝群|QQ群"
    r"|回复.{0,10}(?:领取|获取|下载|关键词)|免费领|领取.{0,8}(?:资料|课程|福利|资源)"
    r"|商务合作|广告合作|投稿邮箱|合作邮箱"
    r"|阅读原文|原标题\s*[:：]|责任编辑\s*[:：]|本文来源\s*[:：]|侵权(?:请)?联系|侵删|转载请注明|版权(?:所有|归)"
    r"|(?:上一篇|下一篇|相关阅读|延伸阅读|推荐阅读)\s*[:：]",
    re.I,
)
_BOOK_META_FIELDS = (
    "ISBN",
    "条形码",
    "开本",
    "装帧",
    "页数",
    "定价：",
    "定价:",
    "出版社：",
    "出版社:",
    "出版时间",
    "作者简介",
    "内容简介",
    "正文语种",
    "重量：",
    "重量:",
    "尺寸：",
    "尺寸:",
)
_CHAPTER_HEADING_RE = re.compile(
    r"(?m)^\s*第[0-9零一二三四五六七八九十百千万两]{1,8}章(?:[\s：:、.．]|$)"
)

# Capability-suite generation prompts (keep in sync with eval_v5_capability_suite.DEFAULT_PROMPTS).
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

_SENTENCE_BOUNDARY_RE = re.compile(r"[。！？!?；;…]+[”’」』）)\"']*|\.(?=\s|$)")
_CJK_OR_FULLWIDTH_END = set("。！？；：…，、）】」』”’）》？！")


def _digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _exact_key(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _prefix_key(text: str, prefix_chars: int = 120) -> int:
    norm = "".join(text.split())[:prefix_chars]
    return _digest64(norm.encode("utf-8", "ignore")) if norm else 0


def _encode_doc_u16(text: str) -> np.ndarray:
    """Fast UTF-8 byte + EOS_BYTE encoding directly to uint16 array."""
    raw = text.encode("utf-8", errors="ignore")
    arr = np.empty(len(raw) + 1, dtype=np.uint16)
    if raw:
        arr[:-1] = np.frombuffer(raw, dtype=np.uint8)
    arr[-1] = EOS_BYTE
    return arr


def _normalize_v9_text(raw: str) -> str:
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


def _reject_reason(text: str, *, profile: str, check_eval_prompts: bool) -> str | None:
    for pat in _EXTERNAL_PERSONA_PATTERNS:
        if pat in text:
            return "external_persona"
    if "课程过程：" in text:
        return "teacher_script"
    if ("同学们" in text or "学生们" in text) and _TEACHER_COLON_RE.search(text):
        return "teacher_script"
    if text.startswith(_COUNTING_START_PREFIXES):
        return "counting_drill"
    for pat in _HTML_NOISE_PATTERNS:
        if pat in text:
            return "html_noise"
    if "\ufffd" in text:
        return "replacement_char"
    if check_eval_prompts and any(p in text for p in EVAL_PROMPT_MARKERS):
        return "eval_prompt_leak"
    if profile == "web":
        if _PROMO_RE.search(text):
            return "promo_boilerplate"
        if sum(1 for f in _BOOK_META_FIELDS if f in text) >= 3:
            return "book_metadata"
        if _CHAPTER_HEADING_RE.search(text):
            return "chapter_serial"
    return None


def _split_oversized_piece(piece: str, max_chars: int) -> list[str]:
    out: list[str] = []
    s = piece.strip()
    while len(s) > max_chars:
        best = 0
        for sep in ("\n", " ", "\t"):
            idx = s.rfind(sep, 0, max_chars + 1)
            if idx >= max_chars // 2:
                best = max(best, idx)
        # Prefer a clause boundary before an arbitrary hard cut (Chinese has no spaces).
        for sep in ("，", "、", ",", "：", ":", "；", ";", ".", "。", "！", "？", "!", "?"):
            idx = s.rfind(sep, 0, max_chars)
            if idx >= max_chars // 2:
                best = max(best, idx + 1)
        cut = best if best > 0 else max_chars
        head = s[:cut].strip()
        if not head:
            cut = max_chars
            head = s[:cut].strip()
        if head:
            out.append(head)
        s = s[cut:].lstrip()
    if s.strip():
        out.append(s.strip())
    return out


def _split_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    start = 0
    for m in _SENTENCE_BOUNDARY_RE.finditer(paragraph):
        end = m.end()
        if end <= start:
            continue
        seg = paragraph[start:end]
        if seg.strip():
            pieces.append(seg)
        start = end
    tail = paragraph[start:]
    if tail.strip():
        pieces.append(tail)
    if not pieces:
        return _split_oversized_piece(paragraph, max_chars)
    out: list[str] = []
    buf = ""
    for p in pieces:
        if len(p) > max_chars:
            if buf.strip():
                out.append(buf.strip())
            buf = ""
            out.extend(_split_oversized_piece(p, max_chars))
            continue
        if not buf:
            buf = p.lstrip()
        elif len(buf) + len(p) <= max_chars:
            buf += p
        else:
            out.append(buf.strip())
            buf = p.lstrip()
    if buf.strip():
        out.append(buf.strip())
    return out


def split_text_into_chunks(text: str, *, max_chars: int = 6000, min_bytes: int = 20) -> list[str]:
    """Split long text at paragraph/sentence boundaries; never hard-cut mid-sentence if avoidable."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    buf = ""
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        for piece in _split_paragraph(para, max_chars):
            piece = piece.strip()
            if not piece:
                continue
            if not buf:
                buf = piece
            elif len(buf) + 1 + len(piece) <= max_chars:
                buf = buf + "\n" + piece
            else:
                chunks.append(buf)
                buf = piece
    if buf:
        chunks.append(buf)
    merged: list[str] = []
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        if len(c.encode("utf-8", "ignore")) < min_bytes and merged:
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    if len(merged) > 1 and len(merged[0].encode("utf-8", "ignore")) < min_bytes:
        merged[1] = merged[0] + "\n" + merged[1]
        merged.pop(0)
    return merged


def clean_v9_chunks(
    raw: str,
    *,
    profile: str = "generic",
    min_bytes: int = 20,
    max_chars: int = 6000,
    check_eval_prompts: bool = True,
) -> tuple[str | None, list[str]]:
    """Return ``(reject_reason, chunks)`` for a raw document under the v9 v2 cleaning rules."""
    text = _normalize_v9_text(raw)
    if not text:
        return "empty", []
    if len(text.encode("utf-8", "ignore")) < min_bytes:
        return "too_short", []
    reason = _reject_reason(text, profile=profile, check_eval_prompts=check_eval_prompts)
    if reason is not None:
        return reason, []
    chunks = split_text_into_chunks(text, max_chars=max_chars, min_bytes=min_bytes)
    if not chunks:
        return "too_short", []
    return None, chunks


def clean_v9_text(raw: str, *, min_bytes: int = 20, max_chars: int = 6000) -> str | None:
    """Backward-compatible wrapper: cleaned text (first chunk) or None.

    Kept for ad-hoc audit scripts; the curriculum builder uses :func:`clean_v9_chunks`.
    """
    reason, chunks = clean_v9_chunks(
        raw,
        profile="generic",
        min_bytes=min_bytes,
        max_chars=max_chars,
        check_eval_prompts=False,
    )
    if reason is not None or not chunks:
        return None
    return chunks[0]


class _SourceFile(NamedTuple):
    rel_path: str
    profile: str = "generic"
    require_kind: tuple[str, ...] | None = None


class _ValSource(NamedTuple):
    tag: str
    files: tuple[_SourceFile, ...]
    weight: float
    subsample_every: int = 1


def _new_stats() -> dict[str, Any]:
    return {
        "bad_json_lines": 0,
        "reject_docs": Counter(),
        "kind_filtered_docs": Counter(),
        "dedup_exact_docs": Counter(),
        "dedup_exact_tokens": Counter(),
        "dedup_near_docs": Counter(),
        "dedup_near_tokens": Counter(),
        "val_overlap_docs": Counter(),
        "val_overlap_tokens": Counter(),
        "val_internal_dup_docs": Counter(),
    }


def _iter_raw_docs(file: _SourceFile, root: Path, stats: dict[str, Any]) -> Iterator[str]:
    path = root / file.rel_path
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                stats["bad_json_lines"] += 1
                continue
            if file.require_kind is not None and (
                not isinstance(obj, dict) or str(obj.get("kind", "")) not in file.require_kind
            ):
                stats["kind_filtered_docs"][file.rel_path] += 1
                continue
            if isinstance(obj, dict):
                raw = obj.get("text", obj.get("content", ""))
            elif isinstance(obj, str):
                raw = obj
            else:
                continue
            yield str(raw)


def _build_val_bin(
    *,
    root: Path,
    val_bin: Path,
    val_synth_jsonl: Path,
    val_tokens: int,
    seed: int,
    max_chars: int,
    near_dup_prefix_chars: int,
    stats: dict[str, Any],
) -> tuple[set[bytes], set[int], dict[str, Any]]:
    val_rng = np.random.default_rng(seed + 1)
    val_sources = (
        _ValSource(
            "val_zh_ultrafine",
            (_SourceFile("data/clean_ultrafineweb/zh_v2/val.jsonl", "web"),),
            0.30,
        ),
        _ValSource(
            "val_v7_1_knowledge",
            (_SourceFile("data/taiji_corpus_v7_1/zh_knowledge_val.jsonl", "web"),),
            0.20,
        ),
        _ValSource(
            "val_dialogue_clean",
            (_SourceFile("data/simple_zh/dialogue_extended_clean.jsonl", "synthetic_text"),),
            0.15,
            subsample_every=50,
        ),
        _ValSource(
            "val_shared_core",
            (_SourceFile("data/simple_zh/shared_core.jsonl", "synthetic_text"),),
            0.10,
            subsample_every=50,
        ),
        _ValSource(
            "val_en_clean",
            (_SourceFile("data/clean_ultrafineweb/en_v2/val.jsonl", "generic"),),
            0.08,
        ),
        _ValSource(
            "val_v7_1_code",
            (_SourceFile("data/taiji_corpus_v7_1/zh_code_val.jsonl", "code"),),
            0.07,
        ),
    )

    val_digests: set[bytes] = set()
    val_prefixes: set[int] = set()
    val_docs: list[tuple[str, np.ndarray]] = []
    source_taken: dict[str, int] = {}
    source_candidate_tokens = 0

    for spec in val_sources:
        quota = int(val_tokens * spec.weight)
        taken = 0
        idx = 0
        for f in spec.files:
            for raw in _iter_raw_docs(f, root, stats):
                reason, chunks = clean_v9_chunks(
                    raw, profile=f.profile, min_bytes=20, max_chars=max_chars
                )
                if reason is not None:
                    stats["reject_docs"][reason] += 1
                    continue
                for chunk in chunks:
                    if spec.subsample_every > 1:
                        take = idx % spec.subsample_every == 0
                        idx += 1
                        if not take:
                            continue
                    else:
                        idx += 1
                    b = chunk.encode("utf-8", "ignore")
                    ek = _exact_key(b)
                    pk = _prefix_key(chunk, near_dup_prefix_chars)
                    if ek in val_digests or pk in val_prefixes:
                        stats["val_internal_dup_docs"][spec.tag] += 1
                        continue
                    enc = _encode_doc_u16(chunk)
                    val_digests.add(ek)
                    val_prefixes.add(pk)
                    val_docs.append((spec.tag, enc))
                    taken += int(enc.shape[0])
                    if taken >= quota:
                        break
                if taken >= quota:
                    break
            if taken >= quota:
                break
        source_taken[spec.tag] = taken
        source_candidate_tokens += taken

    synth_records: list[dict[str, str]] = []
    synth_tokens = 0
    idx = 0
    while len(synth_records) < 200 or source_candidate_tokens + synth_tokens < val_tokens:
        kind, doc = generate_synthetic_cognitive_doc(val_rng, idx, wide=True)
        idx += 1
        if idx > 2_000_000:
            raise RuntimeError("synthetic val generator did not converge")
        reason, chunks = clean_v9_chunks(
            doc, profile="synthetic", min_bytes=20, max_chars=max_chars
        )
        if reason is not None:
            stats["reject_docs"][reason] += 1
            continue
        for chunk in chunks:
            b = chunk.encode("utf-8", "ignore")
            ek = _exact_key(b)
            pk = _prefix_key(chunk, near_dup_prefix_chars)
            if ek in val_digests or pk in val_prefixes:
                stats["val_internal_dup_docs"]["val_synthetic_cognitive"] += 1
                continue
            enc = _encode_doc_u16(chunk)
            val_digests.add(ek)
            val_prefixes.add(pk)
            if len(synth_records) < 200:
                synth_records.append({"kind": kind, "text": chunk})
            if source_candidate_tokens + synth_tokens < val_tokens:
                val_docs.append(("val_synthetic_cognitive", enc))
                synth_tokens += int(enc.shape[0])

    perm = val_rng.permutation(len(val_docs))
    selected: list[np.ndarray] = []
    total = 0
    val_written_tokens: Counter = Counter()
    val_docs_count: Counter = Counter()
    for i in perm:
        tag, enc = val_docs[int(i)]
        n = int(enc.shape[0])
        if total + n > val_tokens:
            break
        selected.append(enc)
        total += n
        val_written_tokens[tag] += n
        val_docs_count[tag] += 1

    val_arr = (
        np.concatenate(selected).astype(np.uint16, copy=False)
        if selected
        else np.zeros(0, dtype=np.uint16)
    )
    val_tmp = val_bin.with_name(val_bin.name + ".tmp")
    val_arr.tofile(val_tmp)
    os.replace(val_tmp, val_bin)

    synth_tmp = val_synth_jsonl.with_name(val_synth_jsonl.name + ".tmp")
    with synth_tmp.open("w", encoding="utf-8") as sf:
        for r in synth_records:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(synth_tmp, val_synth_jsonl)

    val_stats = {
        "val_tokens": int(total),
        "val_written_tokens": dict(val_written_tokens),
        "val_docs": dict(val_docs_count),
        "val_source_tokens_taken_before_shuffle": source_taken,
    }
    return val_digests, val_prefixes, val_stats


def _build_train_bin(
    *,
    root: Path,
    train_bin: Path,
    target_tokens: int,
    seed: int,
    max_chars: int,
    near_dup_prefix_chars: int,
    val_digests: set[bytes],
    val_prefixes: set[int],
    stats: dict[str, Any],
) -> dict[str, Any]:
    source_specs: tuple[tuple[str, float, tuple[_SourceFile, ...]], ...] = (
        (
            "zh_ultrafine",
            0.32,
            (_SourceFile("data/clean_ultrafineweb/zh_v2/train.jsonl", "web"),),
        ),
        (
            "zh_curated",
            0.20,
            (_SourceFile("data/taiji_curated_v1_clean/zh/train.jsonl", "synthetic_text"),),
        ),
        (
            "zh_knowledge",
            0.16,
            (_SourceFile("data/taiji_corpus_v7_1/zh_knowledge_train.jsonl", "web"),),
        ),
        (
            "simple_zh_dialogue",
            0.12,
            (
                _SourceFile("data/simple_zh/dialogue_extended_clean.jsonl", "synthetic_text"),
                _SourceFile("data/simple_zh/shared_core.jsonl", "synthetic_text"),
                _SourceFile("data/simple_zh/simple_zh_texts.jsonl", "synthetic_text"),
            ),
        ),
        (
            "zh_code_reasoning",
            0.06,
            (
                _SourceFile("data/taiji_corpus_v7_1/zh_code_train.jsonl", "code"),
                _SourceFile(
                    "data/taiji_corpus_v7/zh_reasoning_code_train.jsonl",
                    "code",
                    require_kind=("code",),
                ),
            ),
        ),
        (
            "en_clean",
            0.06,
            (_SourceFile("data/clean_ultrafineweb/en_v2/train.jsonl", "generic"),),
        ),
        ("synthetic_cognitive", 0.06, ()),
        (
            "curriculum_core",
            0.02,
            (
                _SourceFile("data/curriculum_v2/train.jsonl", "generic"),
                _SourceFile("data/curriculum_v2/classics.jsonl", "generic"),
                _SourceFile("data/taiji_corpus_v7/authored_core_zh.jsonl", "generic"),
            ),
        ),
    )
    tags = [t for t, _, _ in source_specs]
    weights = {t: w for t, w, _ in source_specs}
    files_by_tag = {t: fs for t, _, fs in source_specs}

    initial_targets: dict[str, int] = {t: int(round(target_tokens * weights[t])) for t in tags}
    diff = target_tokens - sum(initial_targets.values())
    initial_targets["zh_ultrafine"] += diff
    targets = dict(initial_targets)

    seen_digests: set[bytes] = set()
    seen_prefixes: set[int] = set()

    def _make_stream(tag: str):
        def _raw_iter():
            if tag == "synthetic_cognitive":
                rng = np.random.default_rng(seed)
                k = 0
                while True:
                    _, doc = generate_synthetic_cognitive_doc(rng, k, wide=True)
                    k += 1
                    yield doc, "synthetic_generator", "synthetic"
            else:
                for f in files_by_tag[tag]:
                    for raw in _iter_raw_docs(f, root, stats):
                        yield raw, f.rel_path, f.profile

        for raw, fkey, profile in _raw_iter():
            reason, chunks = clean_v9_chunks(
                raw, profile=profile, min_bytes=20, max_chars=max_chars
            )
            if reason is not None:
                stats["reject_docs"][reason] += 1
                continue
            for chunk in chunks:
                b = chunk.encode("utf-8", "ignore")
                ek = _exact_key(b)
                pk = _prefix_key(chunk, near_dup_prefix_chars)
                nt = len(b) + 1
                if ek in val_digests or pk in val_prefixes:
                    stats["val_overlap_docs"][tag] += 1
                    stats["val_overlap_tokens"][tag] += nt
                    continue
                if ek in seen_digests:
                    stats["dedup_exact_docs"][tag] += 1
                    stats["dedup_exact_tokens"][tag] += nt
                    continue
                if pk in seen_prefixes:
                    stats["dedup_near_docs"][tag] += 1
                    stats["dedup_near_tokens"][tag] += nt
                    continue
                seen_digests.add(ek)
                seen_prefixes.add(pk)
                yield chunk, fkey

    streams = {t: _make_stream(t) for t in tags}
    written: dict[str, int] = {t: 0 for t in tags}
    docs_written: dict[str, int] = {t: 0 for t in tags}
    redistributed: dict[str, int] = {t: 0 for t in tags}
    file_tokens: dict[str, Counter] = {t: Counter() for t in tags}
    file_docs: dict[str, Counter] = {t: Counter() for t in tags}
    active: list[str] = list(tags)
    exhausted_buckets: list[str] = []
    total_written = 0
    turn_limit = 4096
    flush_thresh = 4_000_000
    chunk_arrays: list[np.ndarray] = []
    chunk_tok_count = 0
    stop_flag = False

    train_tmp = train_bin.with_name(train_bin.name + ".tmp")
    with train_tmp.open("wb") as bf:
        while total_written < target_tokens and active and not stop_flag:
            progressed = False
            for tag in list(active):
                if total_written >= target_tokens or stop_flag:
                    break
                if tag not in active:
                    continue
                if written[tag] >= targets[tag]:
                    # Keep the stream parked: it may be reactivated if a later bucket exhausts short.
                    continue
                turn_toks = 0
                exhausted_here = False
                while (
                    turn_toks < turn_limit
                    and written[tag] < targets[tag]
                    and total_written < target_tokens
                    and not stop_flag
                ):
                    try:
                        chunk, fkey = next(streams[tag])
                    except StopIteration:
                        exhausted_here = True
                        break
                    enc = _encode_doc_u16(chunk)
                    enc_len = int(enc.shape[0])
                    if total_written + enc_len > target_tokens:
                        if total_written == 0:
                            # Tiny-budget guard: never emit an empty bin for one oversized doc.
                            chunk_arrays.append(enc)
                            chunk_tok_count += enc_len
                            written[tag] += enc_len
                            docs_written[tag] += 1
                            file_tokens[tag][fkey] += enc_len
                            file_docs[tag][fkey] += 1
                            total_written += enc_len
                        stop_flag = True
                        break
                    chunk_arrays.append(enc)
                    chunk_tok_count += enc_len
                    written[tag] += enc_len
                    docs_written[tag] += 1
                    file_tokens[tag][fkey] += enc_len
                    file_docs[tag][fkey] += 1
                    total_written += enc_len
                    turn_toks += enc_len
                    progressed = True
                    if chunk_tok_count >= flush_thresh:
                        np.concatenate(chunk_arrays).tofile(bf)
                        chunk_arrays.clear()
                        chunk_tok_count = 0
                if exhausted_here:
                    if tag in active:
                        active.remove(tag)
                    exhausted_buckets.append(tag)
                    deficit = targets[tag] - written[tag]
                    if deficit > 0 and active:
                        wsum = sum(weights[t] for t in active)
                        if wsum > 0:
                            allocated = 0
                            shares: dict[str, int] = {}
                            for t in active:
                                add = int(deficit * weights[t] // wsum)
                                shares[t] = add
                                allocated += add
                            residual = deficit - allocated
                            if residual > 0:
                                t_big = max(active, key=lambda t: weights[t])
                                shares[t_big] += residual
                            for t, add in shares.items():
                                if add:
                                    targets[t] += add
                                    redistributed[t] += add
            # Defensive guard: no active stream can accept more tokens this round.
            if (
                not progressed
                and not stop_flag
                and not any(written[t] < targets[t] for t in active)
            ):
                break
        if chunk_arrays:
            np.concatenate(chunk_arrays).tofile(bf)
            chunk_arrays.clear()
    os.replace(train_tmp, train_bin)

    return {
        "train_quotas": initial_targets,
        "train_final_targets": targets,
        "train_written_tokens": written,
        "train_docs": docs_written,
        "train_redistributed_tokens": redistributed,
        "train_exhausted_buckets": exhausted_buckets,
        "train_tokens_by_file": {t: dict(file_tokens[t]) for t in tags},
        "train_docs_by_file": {t: dict(file_docs[t]) for t in tags},
        "train_tokens": int(total_written),
        "train_shortfall_tokens": int(target_tokens - total_written),
    }


def build_v9_curriculum_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = 1_000_000_000,
    val_tokens: int = 2_000_000,
    seed: int = 202612081,
    max_chars: int = 6000,
    near_dup_prefix_chars: int = 120,
    force: bool = False,
) -> dict[str, Any]:
    """Build deduplicated v9 curriculum bins and metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v9_curriculum_zh.bin"
    val_bin = out_dir / "val_v9_curriculum_zh.bin"
    val_synth_jsonl = out_dir / "val_copy_recall.jsonl"
    meta_path = out_dir / "v9_curriculum_meta.json"
    existing = [p for p in (train_bin, val_bin, meta_path) if p.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing bundle files without force=True: {existing}"
        )

    stats = _new_stats()
    val_digests, val_prefixes, val_stats = _build_val_bin(
        root=root,
        val_bin=val_bin,
        val_synth_jsonl=val_synth_jsonl,
        val_tokens=int(val_tokens),
        seed=int(seed),
        max_chars=int(max_chars),
        near_dup_prefix_chars=int(near_dup_prefix_chars),
        stats=stats,
    )
    train_stats = _build_train_bin(
        root=root,
        train_bin=train_bin,
        target_tokens=int(target_tokens),
        seed=int(seed),
        max_chars=int(max_chars),
        near_dup_prefix_chars=int(near_dup_prefix_chars),
        val_digests=val_digests,
        val_prefixes=val_prefixes,
        stats=stats,
    )

    def _sum_counter(c: Counter) -> int:
        return int(sum(c.values()))

    dedup_by_bucket = {}
    for t in train_stats["train_written_tokens"]:
        dedup_by_bucket[t] = {
            "exact_dup_docs": int(stats["dedup_exact_docs"].get(t, 0)),
            "exact_dup_tokens": int(stats["dedup_exact_tokens"].get(t, 0)),
            "near_dup_docs": int(stats["dedup_near_docs"].get(t, 0)),
            "near_dup_tokens": int(stats["dedup_near_tokens"].get(t, 0)),
            "val_overlap_docs": int(stats["val_overlap_docs"].get(t, 0)),
            "val_overlap_tokens": int(stats["val_overlap_tokens"].get(t, 0)),
        }
    meta = {
        "schema": "taiji-v9-curriculum-zh-v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "val_shuffled": True,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_synth_jsonl": str(val_synth_jsonl),
        "train_tokens": int(train_stats["train_tokens"]),
        "val_tokens": int(val_stats["val_tokens"]),
        "target_tokens": int(target_tokens),
        "target_val_tokens": int(val_tokens),
        "max_chars": int(max_chars),
        "near_dup_prefix_chars": int(near_dup_prefix_chars),
        "eval_prompt_markers": list(EVAL_PROMPT_MARKERS),
        "train_quotas": train_stats["train_quotas"],
        "train_final_targets": train_stats["train_final_targets"],
        "train_written_tokens": train_stats["train_written_tokens"],
        "train_docs": train_stats["train_docs"],
        "train_tokens_by_file": train_stats["train_tokens_by_file"],
        "train_docs_by_file": train_stats["train_docs_by_file"],
        "train_redistributed_tokens": train_stats["train_redistributed_tokens"],
        "train_exhausted_buckets": train_stats["train_exhausted_buckets"],
        "train_shortfall_tokens": train_stats["train_shortfall_tokens"],
        "val_written_tokens": val_stats["val_written_tokens"],
        "val_docs": val_stats["val_docs"],
        "val_source_tokens_taken_before_shuffle": val_stats[
            "val_source_tokens_taken_before_shuffle"
        ],
        "dedup": {
            "exact_duplicate_docs_skipped": _sum_counter(stats["dedup_exact_docs"]),
            "exact_duplicate_tokens_skipped": _sum_counter(stats["dedup_exact_tokens"]),
            "near_duplicate_docs_skipped": _sum_counter(stats["dedup_near_docs"]),
            "near_duplicate_tokens_skipped": _sum_counter(stats["dedup_near_tokens"]),
            "val_overlap_docs_skipped": _sum_counter(stats["val_overlap_docs"]),
            "val_overlap_tokens_skipped": _sum_counter(stats["val_overlap_tokens"]),
            "by_bucket": dedup_by_bucket,
        },
        "content_filter_rejected_docs": dict(stats["reject_docs"]),
        "kind_filtered_docs": dict(stats["kind_filtered_docs"]),
        "val_internal_duplicate_docs": dict(stats["val_internal_dup_docs"]),
        "bad_json_lines": int(stats["bad_json_lines"]),
    }
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deduplicated v9 1B-token curriculum & cognitive drills (v2 rebuild)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/colab_l4_bundle_v9_clean"))
    parser.add_argument("--target-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=202612081)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--near-dup-prefix-chars", type=int, default=120)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v9_curriculum_bins(
        root=root,
        out_dir=args.out_dir,
        target_tokens=int(args.target_tokens),
        val_tokens=int(args.val_tokens),
        seed=int(args.seed),
        max_chars=int(args.max_chars),
        near_dup_prefix_chars=int(args.near_dup_prefix_chars),
        force=bool(args.force),
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
