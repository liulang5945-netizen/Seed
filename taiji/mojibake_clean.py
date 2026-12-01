"""Mojibake detection & repair for downloaded corpora (`taiji-mojibake-clean-v1`).

The training corpora contain text that was UTF-8 but got decoded/encoded through a legacy
charset (most commonly GBK/GB18030, sometimes CP1252/Latin-1 or Big5), producing "mojibake"
gibberish such as ``鏉ヨ`` (for ``来自``) or ``ä¸­æ–‡`` (for ``中文``). Because those gibberish
characters are still CJK codepoints, they pass CJK-ratio filters and pollute training.

This module:
* detects strong mojibake markers (`U+FFFD`, common reversibly-encoded fragments);
* tries the reversible transforms (gb18030/gbk/big5/cp1252/latin-1 -> utf-8, up to two rounds)
  and accepts a candidate only when it strictly reduces markers while keeping Chinese text;
* normalises control characters / replacement characters / zero-width characters;
* walks arbitrary JSON documents and repairs every string value.

It is conservative: when no candidate improves the string, the original is kept and the caller
receives ``repaired=False`` so the document can be flagged instead of silently rewritten.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SCHEMA = "taiji-mojibake-clean-v1"

# High-precision markers of reversible mojibake (rare in genuine Chinese text).
_MARKERS: tuple[str, ...] = (
    "\ufffd",  # replacement char (lost bytes; flagged, not repairable)
    "锟斤拷",
    "锟",
    "鏉",
    "涔",
    "鐨",
    "涓€",
    "鎴",
    "銆",
    "鈥",
    "脳",
    "藓",
    "宸",
    "鍙",
    "鐢",
    "浜",
    "璇",
    "鏄",
    "杩",
    "鍚",
    "鐭",
    "鎬",
    "鏃",
    "鏈",
    "鏂",
    "鏋",
    "鍦",
    "澶",
    "銉",
    "锛",
    # strong Latin-1/CP1252 mojibake sequences only (single accented letters are legitimate French etc.)
    "Ã©",
    "Ã¨",
    "Ãª",
    "Ã ",
    "Ã¢",
    "Ã§",
    "Ã¯",
    "Ã«",
    "Ã¼",
    "Ã¶",
    "Ã¤",
    "Ã±",
    "Ã¡",
    "Ã³",
    "Ãº",
    "Ã­",
    "Ã´",
    "Ã¥",
    "Ã¸",
    "Ã†",
    "Ã‰",
    "Ã€",
    "Ãœ",
    "Ã–",
    "Ã„",
    "â€™",
    "â€œ",
    "â€",
    "â€“",
    "â€”",
    "â€¦",
    "Â«",
    "Â»",
    "ä¸",
    "å›",
    "å®",
    "æ–",
    "çš",
    "å­",
    "äº",
    "æœ",
    "æˆ",
    "æ—",
    "æ˜",
    "æ–‡",
)
# Derive mojibake fragments for common Chinese characters at import time: any genuine
# CJK text mis-decoded through GBK/GB18030 produces exactly these rare fragments.
_COMMON_SEED = (
    "的一是不了在人有我他这中大来上国个到说们为子和你地出道也时年得就那要下以生会可自"
    "之过家学对能如都同现当没日于起还发成事只作去行方多月分然问明理看又么最外天些新力"
    "公园样关长知两间话把位头情边点已政机给打全从电里手小十心意解市相道条面次期体"
    "系统提示问题回答内容数据训练模型中文语言生成文本信息知识学习方法目标务用户输入输出"
    "结果正确错误帮助实现使用需可以提供支持服务功能开发设计测试运行环境配置管理安全性能"
    "优化代码程序文件目录路径时间期版本更新发布公验反馈建议意见简单复杂处理返回确保注意"
)


def _derive_mojibake_markers() -> set[str]:
    out: set[str] = set()
    for ch in _COMMON_SEED:
        try:
            frag = ch.encode("utf-8").decode("gbk")
        except UnicodeDecodeError:
            continue
        if frag != ch:
            out.add(frag)
            out.update(frag)
    return out


_MARKERS = tuple(sorted(set(_MARKERS) | _derive_mojibake_markers()))

_KANA_RE = re.compile("[\u3040-\u30ff]")
_LATIN_MOJI_RE = re.compile(
    r"[\u00c3\u00c2][\u0080-\u00bf\u00a0-\u00bf]|\u00e2\u20ac[\u0080-\u00bf\u2018\u2019\u201c\u201d\u2013\u2014\u2026]"
)
_MARKER_RE = re.compile("|".join(re.escape(m) for m in _MARKERS))

_COMMON_SET = set(_COMMON_SEED)


def _common_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if c in _COMMON_SET) / len(non_ws)


_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff\ufffd]")
_MULTI_NEWLINE_RE = re.compile(r"\n{4,}")
_REPAIR_ENCODINGS: tuple[str, ...] = ("gb18030", "gbk", "big5", "cp1252", "latin-1")


def marker_count(text: str) -> int:
    return len(_MARKER_RE.findall(text))


def cjk_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    cjk = sum(1 for c in non_ws if "\u3400" <= c <= "\u9fff")
    return cjk / len(non_ws)


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for c in text if c.isprintable() or c in "\n\t ")
    return good / len(text)


def _quality(text: str) -> float:
    """Higher is better: fewer markers, more genuine/common Chinese, mostly printable."""
    return (
        2.0 * cjk_ratio(text)
        + 3.0 * _common_ratio(text)
        + 1.0 * _printable_ratio(text)
        - 0.05 * marker_count(text)
    )


def _try_decode(text: str, encoding: str) -> str | None:
    try:
        raw = text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def detect_mojibake(text: str) -> bool:
    """Heuristic: explicit markers, kana leakage, or CJK-heavy text dominated by rare chars."""
    if marker_count(text) > 0 or _KANA_RE.search(text) or _LATIN_MOJI_RE.search(text):
        return True
    return len(text) >= 8 and cjk_ratio(text) >= 0.5 and _common_ratio(text) < 0.35


@dataclass
class RepairResult:
    text: str
    changed: bool
    repaired: bool
    markers_before: int
    markers_after: int
    passes: int
    encoding: str | None


def repair_mojibake(text: str, *, max_rounds: int = 2) -> RepairResult:
    """Conservatively reverse charset-mojibake; never returns worse text."""
    if not text:
        return RepairResult(text, False, False, 0, 0, 0, None)
    current = text
    encoding_used: str | None = None
    passes = 0
    for _ in range(max_rounds):
        before_bad = marker_count(current)
        before_q = _quality(current)
        best: tuple[float, str, str] | None = None
        for enc in _REPAIR_ENCODINGS:
            cand = _try_decode(current, enc)
            if cand is None or cand == current:
                continue
            q = _quality(cand)
            markers_down = marker_count(cand) < before_bad
            strong_gain = q > before_q + 0.25
            if ((markers_down and q > before_q + 1e-6) or strong_gain) and (
                best is None or q > best[0]
            ):
                best = (q, cand, enc)
        if best is None:
            break
        _, current, encoding_used = best
        passes += 1
    changed = current != text
    repaired = changed and marker_count(current) <= marker_count(text)
    return RepairResult(
        current, changed, repaired, marker_count(text), marker_count(current), passes, encoding_used
    )


def normalize_text(text: str) -> str:
    """Strip control/zero-width/replacement chars and excessive blank lines."""
    cleaned = _CONTROL_RE.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n\n", cleaned)
    return cleaned


def repair_text_field(text: str) -> tuple[str, bool, int, int, str | None]:
    """Repair + normalise one string. Returns (text, repaired, markers_before, markers_after, encoding)."""
    fast_cleaned = normalize_text(text)
    if not detect_mojibake(text):
        return fast_cleaned, False, 0, 0, None
    res = repair_mojibake(text)
    cleaned = normalize_text(res.text)
    return cleaned, res.repaired, res.markers_before, res.markers_after, res.encoding


def _walk_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_strings(value)


def repair_document(obj: Any) -> tuple[Any, dict[str, int]]:
    """Repair every string leaf in a JSON-like document; returns (new_obj, stats)."""
    stats = {
        "strings": 0,
        "detected": 0,
        "repaired": 0,
        "unrepaired": 0,
        "markers_before": 0,
        "markers_after": 0,
    }
    if isinstance(obj, str):
        new, repaired, m_before, m_after, _ = repair_text_field(obj)
        stats["strings"] = 1
        stats["detected"] = int(m_before > 0)
        stats["repaired"] = int(repaired)
        stats["unrepaired"] = int(m_before > 0 and not repaired)
        stats["markers_before"] = m_before
        stats["markers_after"] = m_after
        return new, stats
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for key, value in obj.items():
            new_value, sub = repair_document(value)
            out[key] = new_value
            for k in stats:
                stats[k] += sub[k]
        return out, stats
    if isinstance(obj, list):
        out_list = []
        for value in obj:
            new_value, sub = repair_document(value)
            out_list.append(new_value)
            for k in stats:
                stats[k] += sub[k]
        return out_list, stats
    return obj, stats
