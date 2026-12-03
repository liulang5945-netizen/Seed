"""Repair and normalise the cleaned corpora: fix mojibake, strip web furniture, re-split.

The import stage only applied coarse filters. The audit (`audit_corpus_quality.py`)
found defects that live *inside* records; this tool fixes what is fixable and drops only
what is genuinely unrecoverable.

Repairs (record kept)
---------------------
1. reversible mojibake
   latin-1: ``Â½`` / ``mÃ¥``      -> encode latin-1, decode utf-8
   gbk:     ``鐨勪腑鑻`` / ``锟斤拷`` -> encode gbk, decode utf-8
   accepted only when the round trip succeeds and the mojibake signature disappears
2. html entities  ``&quot;`` / ``&#8217;`` / ``&amp;`` -> ``html.unescape``
3. invisible junk PUA (E000-F8FF), zero-width, soft hyphen, control characters
4. residual tags  ``<div ...>`` / ``</span>`` (short tag-shaped only, so ``a<b`` survives)
5. markdown       ``**bold**`` and line-leading ``#`` headings in prose
6. whitespace     tabs, runs of 3+ spaces, 3+ blank lines, trailing spaces
7. web furniture  funnel / contact / promo / URL-only / punctuation-only / separator lines,
   tag clouds, duplicated consecutive lines, and a trailing nav block

Drops (record removed, reason counted)
--------------------------------------
all chars were furniture, cleaned text under ``--min-chars``, too little CJK for zh,
a 20+ character run survived, or mojibake could not be repaired.

A line is only dropped when it is short (<= ``--max-drop-line`` chars). Long lines carry
content: many Chinese documents have no line breaks at all, so dropping such a "line"
would delete the whole document.

Usage:
  python scripts/training/repair_corpus_text.py --corpus zh --limit 1      # smoke test
  python scripts/training/repair_corpus_text.py --corpus zh
  python scripts/training/repair_corpus_text.py --corpus en

Exit codes: 0 = done, 1 = input missing.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# NOTE 2026-12-03: the `*_dedup` input of this one-shot pass was deleted in the version
# convergence step; re-running requires rebuilding it (download -> import -> dedup first).
CORPORA = {
    "zh": ROOT / "data" / "clean_ultrafineweb" / "zh_dedup",
    "en": ROOT / "data" / "clean_ultrafineweb" / "en_dedup",
}
OUT_ROOT = ROOT / "data" / "clean_ultrafineweb"
REPORTS = ROOT / "reports"

GBK_MARKERS = (
    "锟斤拷",
    "鐨勪",
    "銆傝",
    "鎴戜",
    "鏄竴",
    "杩欎釜",
    "涓嶈",
    "鍙互",
    "娌℃湁",
    "寮€",
    "鍏充",
    "鐨勬",
    "涔熸",
    "杩樻",
    "鐨勪簡",
    "涓€涓",
    "鍦扮",
)
LATIN1_SIG_RE = re.compile(r"â€|Ã[\x80-\xBF]|Ã¤|Ã©|Ã¨|Ã¼|Ã¶|Â[\x80-\xBF]|Ð[°-¿]|Ñ[°-¿]")
INVISIBLE_RE = re.compile(
    r"[\ue000-\uf8ff\u200b\u200c\u200d\u2060\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,12}(?:\s[^<>\n]{0,120})?/?>")
BOLD_RE = re.compile(r"\*\*([^*\n]{1,60})\*\*")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
SEP_ONLY_RE = re.compile(
    r"^[\s\-—_=*~·•◆★☆※→←↑↓|｜/\\.,，。、;；:：!！?？'\"“”‘’()（）\[\]【】<>《》\d]{1,80}$"
)
URL_ONLY_RE = re.compile(r"^\s*(?:https?://|www\.)\S*\s*$")
TAGCLOUD_SPLIT_RE = re.compile(r"[,，、|｜]")
LONG_RUN_RE = re.compile(r"(.)\1{19,}")
# A line with no word character and no CJK carries no lexical content: it can only be a
# decorative separator (▼ / ● ● ● / ~~~~ / ……) and is safe to delete by construction.
WORD_RE = re.compile(r"[\w\u3400-\u9fff]")

FUNNEL_ZH = (
    "长按二维码",
    "扫码关注",
    "扫描二维码",
    "识别图中二维码",
    "点击上方",
    "点击下方",
    "设为星标",
    "往期回顾",
    "往期精选",
    "文末查看",
    "文末开奖",
    "点击蓝字",
    "头相",
    "关注我们",
    "关注公众号",
    "分享到朋友圈",
    "点个在看",
    "点击阅读原文",
    "更多精彩",
    "推荐阅读",
    "相关阅读",
    "延伸阅读",
    "热门推荐",
    "猜你喜欢",
    "后台回复",
    "私信回复",
    "回复数字",
    "订阅号",
    "公众号",
    "赞赏",
    "二维码",
    "名片",
    "扫码",
)
CONTACT_ZH = (
    "责任编辑",
    "编辑：",
    "编辑:",
    "来源：",
    "来源:",
    "作者：",
    "作者:",
    "原标题",
    "本文来源",
    "本文来自",
    "版权",
    "免责声明",
    "侵权",
    "转载",
    "声明：",
    "声明:",
    "浏览量",
    "标签：",
    "关键词：",
    "上一篇",
    "下一篇",
    "联系我们",
    "广告",
)
CONTACT_RX = re.compile(
    r"(?:电话|热线|传真|邮编|邮发代号|投稿网址|投稿邮箱|邮箱|地址|微信|QQ)\s*[:：]|[\w.+-]+@[\w-]+\.[\w.]{2,}"
)
PROMO_ZH = ("淘宝", "京东", "拼多多", "优惠券", "立即购买", "下单", "原价", "促销", "秒杀", "领取")
FUNNEL_EN = (
    "advertisement",
    "read more",
    "subscribe",
    "cookie",
    "all rights reserved",
    "share this",
    "follow us",
    "sign up",
    "privacy policy",
    "terms of service",
    "you may also like",
    "related articles",
    "sponsored",
    "newsletter",
    "click here",
    "share it",
    "click here:",
    "download",
)
PROMO_EN = ("buy now", "discount", "coupon", "order now", "free trial", "promo code")

PARTICLE_HEAD = (
    "并且",
    "而且",
    "但是",
    "所以",
    "因此",
    "然后",
    "接着",
    "同时",
    "另外",
    "此外",
    "然而",
    "不过",
    "以及",
    "或者",
    "因为",
    "虽然",
    "如果",
    "即使",
)


def _has_gbk_mojibake(text: str) -> bool:
    return sum(text.count(m) for m in GBK_MARKERS) >= 2


def _to_gbk_bytes(text: str) -> tuple[bytes, int]:
    """Re-encode mojibake text to the GBK byte stream it came from.

    A GBK decoder can emit single characters (notably € from byte 0x80) that GBK cannot
    re-encode; those map back to their original byte. Anything else falls back to '?',
    which usually makes the UTF-8 decode fail — that is the signal that bytes were lost
    upstream and the record is not recoverable.
    """
    singles = {"€": b"\x80", "\ufffd": b"?"}
    out = bytearray()
    replaced = 0
    for ch in text:
        try:
            out += ch.encode("gbk")
        except UnicodeEncodeError:
            out += singles.get(ch, b"?")
            replaced += 1
    return bytes(out), replaced


def repair_mojibake(text: str, lang: str) -> tuple[str, str]:
    """Undo reversible double-encoding. Returns (text, status)."""
    if _has_gbk_mojibake(text):
        raw, replaced = _to_gbk_bytes(text)
        try:
            fixed = raw.decode("utf-8")
        except UnicodeDecodeError:
            return text, "gbk_unrepairable"
        if _has_gbk_mojibake(fixed):
            return text, "gbk_unrepairable"
        cjk_before = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        cjk_after = sum(1 for c in fixed if "\u4e00" <= c <= "\u9fff")
        if cjk_after < cjk_before * 0.8:
            return text, "gbk_unrepairable"
        return fixed, "gbk_repaired"
    if LATIN1_SIG_RE.search(text):
        try:
            fixed = text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text, "latin1_unrepairable"
        if not LATIN1_SIG_RE.search(fixed):
            return fixed, "latin1_repaired"
        return text, "latin1_unrepairable"
    return text, ""


def normalize_chars(text: str) -> str:
    text = html.unescape(text)
    text = INVISIBLE_RE.sub("", text)
    text = TAG_RE.sub(" ", text)
    text = BOLD_RE.sub(r"\1", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for ln in text.split("\n"):
        ln = HEADING_RE.sub("", ln)
        ln = ln.replace("\t", " ")
        ln = re.sub(r" {3,}", " ", ln).rstrip()
        lines.append(ln)
    return "\n".join(lines)


_FURNITURE_KEYS = "|".join(
    re.escape(k) for k in sorted(set(FUNNEL_ZH) | set(CONTACT_ZH), key=len, reverse=True)
)
KEYWORD_RE = re.compile(_FURNITURE_KEYS)
BRACKET_FUNNEL_RE = re.compile(
    r"[\uFF08\u0028\u005B\u3010\u3008<][^)\uFF09\u005D\u3011\u3009>]{0,20}(?:"
    + _FURNITURE_KEYS
    + r")[^)\uFF09\u005D\u3011\u3009>]{0,20}[)\uFF09\u005D\u3011\u3009>]\s*$"
)

# Funnel phrases safe to cut from the *start* of a long line: long, unambiguous, and
# always followed by prose ("点击上方关注我们CKD患者..." -> "CKD患者...").
# Generic single words (下载/回复/广告/公众号/cookie/download) are deliberately excluded.
# Interior cutting was tried and reverted: it turned "downloaded" into "ed" and deleted
# the blank brackets "（）" that carry the answers in Chinese worksheets — far more
# damage than the noise it removed.
EDGE_FUNNEL_PREFIX_ZH = (
    "点击上方关注我们",
    "点击上方蓝字",
    "点击上方",
    "点击下方关注",
    "点击下方",
    "长按识别二维码",
    "长按二维码",
    "扫描二维码",
    "扫码关注",
    "关注我们",
    "关注公众号",
    "识别图中二维码",
    "点击蓝字",
    "点击阅读原文",
    "往期回顾",
    "往期精选",
    "文末查看",
    "温馨提示：",
    "温馨提示:",
)
EDGE_FUNNEL_PREFIX_EN = (
    "advertisement:",
    "advertisement",
    "read more:",
    "subscribe to our newsletter",
    "sign up for our newsletter",
    "click here:",
    "sponsored content:",
)
EDGE_FURNITURE_RE = re.compile(
    "^(?:"
    + "|".join(re.escape(k) for k in sorted(EDGE_FUNNEL_PREFIX_ZH, key=len, reverse=True))
    + "|"
    + "|".join(re.escape(k) for k in sorted(EDGE_FUNNEL_PREFIX_EN, key=len, reverse=True))
    + r")[\s:\uFF1A,\uFF0C\u3001]*",
    re.I,
)


def _strip_edge_furniture(line: str) -> str:
    """Cut funnel furniture from the edges of a line; never touch the interior."""
    out = EDGE_FURNITURE_RE.sub("", line)
    out = BRACKET_FUNNEL_RE.sub("", out)
    return out.strip()


def _count_keywords(line: str) -> int:
    hits = len(KEYWORD_RE.findall(line))
    low = line.lower()
    hits += sum(1 for k in set(FUNNEL_EN) | set(PROMO_EN) if k in low)
    return hits


def _line_kind(line: str, lang: str) -> tuple[str, str]:
    """Classify one line: ("drop" | "clean" | "keep", resulting text).

    Whole-line drops only fire for short lines that are *essentially* furniture, or a
    longer line stuffed with several distinct funnel phrases. Anything else keeps its
    prose; at most a leading funnel phrase and a trailing bracketed notice are cut.
    """
    if URL_ONLY_RE.match(line) or SEP_ONLY_RE.match(line):
        return "drop", line
    # No word/CJK character at all -> decorative separator (▼ / ● ● ● / ……), zero lexical
    # content, safe to delete by construction.
    if len(line) <= 80 and not WORD_RE.search(line):
        return "drop", line
    tokens = [t.strip() for t in TAGCLOUD_SPLIT_RE.split(line) if t.strip()]
    if len(tokens) >= 8 and all(len(t) <= 6 for t in tokens):
        return "drop", line
    if CONTACT_RX.search(line) and len(line) <= 120:
        return "drop", line
    hits = _count_keywords(line)
    if hits and len(line) <= 60:
        return "drop", line
    if hits >= 2 and len(line) <= 160:
        return "drop", line
    cleaned = _strip_edge_furniture(line)
    if cleaned != line:
        if len(cleaned) < 8:
            return "drop", line
        return "clean", cleaned
    return "keep", line


def clean_lines(text: str, lang: str) -> tuple[str, Counter]:
    stats: Counter = Counter()
    kept: list[str] = []
    for ln in text.split("\n"):
        stripped = ln.strip()
        if not stripped:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        kind, cleaned = _line_kind(stripped, lang)
        if kind == "drop":
            stats["dropped_furniture_lines"] += 1
            continue
        if kind == "clean":
            stats["edge_furniture_stripped"] += 1
        if kept and kept[-1] == cleaned:
            stats["dropped_dup_lines"] += 1
            continue
        kept.append(cleaned)

    trimmed = 0
    while len(kept) > 2 and trimmed < 6:
        tail = kept[-1].strip()
        if not tail:
            kept.pop()
            continue
        if len(tail) <= 120 and _line_kind(tail, lang)[0] == "drop":
            kept.pop()
            trimmed += 1
            continue
        break
    if trimmed:
        stats["trailing_block_trimmed"] += 1

    out = "\n".join(kept)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, stats


def final_check(text: str, lang: str, min_chars: int) -> str:
    if len(text) < min_chars:
        return "too_short_after_repair"
    if _has_gbk_mojibake(text) or LATIN1_SIG_RE.search(text):
        return "mojibake_survived"
    if LONG_RUN_RE.search(text):
        return "long_run"
    body = [c for c in text if not c.isspace()]
    if len(body) < min_chars * 0.6:
        return "mostly_space"
    cjk = sum(1 for c in body if "\u3400" <= c <= "\u9fff")
    if lang == "zh" and cjk < 150:
        return "too_little_cjk"
    if lang == "en" and cjk / max(len(body), 1) > 0.10:
        return "cjk_in_en"
    return ""


def process(corpus: str, args: argparse.Namespace) -> int:
    src = CORPORA[corpus]
    files = sorted(src.glob("*.jsonl"))
    if not files:
        print(f"missing corpus: {src}", file=sys.stderr)
        return 1
    if args.limit:
        files = files[: args.limit]

    out_dir = OUT_ROOT / f"{corpus}_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    stats: Counter = Counter()
    started = time.time()
    seen: set[int] = set()
    fh_train = train_path.open("w", encoding="utf-8")
    fh_val = val_path.open("w", encoding="utf-8")
    try:
        for path in files:
            with path.open("r", encoding="utf-8") as fin:
                for line in fin:
                    stats["records_in"] += 1
                    try:
                        rec = json.loads(line)
                    except Exception:
                        stats["drop_bad_json"] += 1
                        continue
                    text = rec.get("text") or ""
                    if not text:
                        stats["drop_empty"] += 1
                        continue

                    text, status = repair_mojibake(text, corpus)
                    if status.endswith("unrepairable"):
                        stats["drop_" + status] += 1
                        continue
                    if status:
                        stats[status] += 1

                    text = normalize_chars(text)
                    text, line_stats = clean_lines(text, corpus)
                    stats.update(line_stats)

                    reason = final_check(text, corpus, args.min_chars)
                    if reason:
                        stats["drop_" + reason] += 1
                        continue

                    payload = text.encode("utf-8")
                    digest = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
                    if digest in seen:
                        stats["drop_dup_after_repair"] += 1
                        continue
                    seen.add(digest)

                    out = {
                        "id": f"{digest:016x}",
                        "text": text,
                        "source": rec.get("source") or "ultrafineweb",
                        "score": rec.get("score", 0.0),
                        "lang": corpus,
                        "kind": "prose",
                    }
                    split = "val" if (digest % 1000) >= 980 else "train"
                    (fh_val if split == "val" else fh_train).write(
                        json.dumps(out, ensure_ascii=False) + "\n"
                    )
                    stats["kept_" + split] += 1
                    stats["bytes_out"] += len(payload)
            print(f"  {path.name}: kept {stats['kept_train'] + stats['kept_val']:,}", flush=True)
    finally:
        fh_train.close()
        fh_val.close()

    transformed = stats["gbk_repaired"] + stats["latin1_repaired"]
    payload = {
        "schema": "taiji-corpus-repair-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": corpus,
        "input": src.relative_to(ROOT).as_posix(),
        "output": out_dir.relative_to(ROOT).as_posix(),
        "params": {
            "min_chars": args.min_chars,
            "limit": args.limit,
            "split": "digest%1000 >= 980 -> val",
        },
        "stats": dict(stats),
        "kept_rate": round(
            100.0 * (stats["kept_train"] + stats["kept_val"]) / max(stats["records_in"], 1), 2
        ),
        "mojibake_repaired": transformed,
        "wall_seconds": round(time.time() - started, 1),
    }
    report = REPORTS / f"corpus_repair_{corpus}_20261202.json"
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n{corpus}: kept {stats['kept_train'] + stats['kept_val']:,} / {stats['records_in']:,}"
        f" ({payload['kept_rate']}%)  repaired {transformed:,}  bytes {stats['bytes_out'] / 1e9:.2f} GB"
        f"  report {report}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", choices=("zh", "en"), required=True)
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="process at most N shards (smoke test)")
    args = ap.parse_args()
    return process(args.corpus, args)


if __name__ == "__main__":
    raise SystemExit(main())
