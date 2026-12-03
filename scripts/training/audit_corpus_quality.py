"""Audit the cleaned corpora for defects the import stage did not catch.

The import stage enforced coarse rules only (score, length, language, duplicate). This
auditor looks inside each record and counts defect classes that actually hurt a
byte-level model. Every sample is printed with the matched substring in place, so a
judgement can be checked against real data instead of guessed at.

Defect classes (v2, after correcting false positives found in the v1 sample review)
---------------------------------------------------------------------------------
mojibake_gbk      GBK<->UTF-8 double encoding, matched on *strong* marker sequences only
                  (锟斤拷 / 鐨勪 / 銆傝 ...); single rare characters alone are legitimate prose
mojibake_fffd     U+FFFD replacement characters
mojibake_latin1   UTF-8 bytes read as Latin-1/CP1252 (â€œ / Ã¤ / ä¸­ ...)
mojibake_pua      Private Use Area characters (usually invisible list bullets)
ctrl_chars        control characters other than newline/tab
zw_chars          zero-width / BOM / soft hyphen
html_entity       &nbsp; &amp; &#39; left unescaped
html_tag          residual markup tags
md_residue        markdown headings / bold / links
wechat_funnel     "关注公众号 / 长按二维码 / 设为星标 / 往期回顾 / 文末查看" funnels
contact_info      phone / email / journal code / submission URLs
promo_line        shopping or subscription prompts
trailing_nav      the last few lines are a nav/funnel/footer block (page tail captured)
true_truncation   ends mid-sentence AND the tail is not a nav block
noise_ratio       funnel+contact+promo+link+punct lines above 25% of all lines
link_line         lines that are only URLs
punct_only_line   lines that are only punctuation/symbols
dup_line_ratio    repeated identical lines above 20%
trailing_junk     dangling bracket/separator runs at the very end
long_run          one character repeated 20+ times
tab_or_double_ws  tabs or 3+ spaces inside prose
short_after_clean fewer than 200 chars once noise lines are removed

Usage:
  python scripts/training/audit_corpus_quality.py --sample 200000
  python scripts/training/audit_corpus_quality.py --full

Exit codes: 0 = audit written, 1 = no input found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPORA = {
    "zh": ROOT / "data" / "clean_ultrafineweb" / "zh_dedup",
    "en": ROOT / "data" / "clean_ultrafineweb" / "en_dedup",
    "zh_v2": ROOT / "data" / "clean_ultrafineweb" / "zh_v2",
    "legacy_zh": ROOT / "data" / "taiji_curated_v1_clean" / "zh",
    "legacy_en": ROOT / "data" / "taiji_curated_v1_clean" / "en",
    "legacy_agent": ROOT / "data" / "taiji_curated_v1_clean" / "agent",
    "legacy_mixed": ROOT / "data" / "taiji_curated_v1_clean" / "mixed",
    "en_v2": ROOT / "data" / "clean_ultrafineweb" / "en_v2",
}
DEFAULT_OUT = ROOT / "reports" / "corpus_audit_20261202.json"

# Strong double-encoding markers only. Each one is a sequence that cannot occur in
# normal Chinese prose; a single rare character proves nothing.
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
    "鏄��",
    "鍦扮",
)
LATIN1_RE = re.compile(r"â€|Ã[\x80-\xBF]|Ã¤|Ã©|Ã¨|Ã¼|Ã¶|Â[\x80-\xBF]|Ð[°-¿]|Ñ[°-¿]")
FFFD = "\ufffd"
PUA_RE = re.compile(r"[\ue000-\uf8ff]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
ZW_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
HTML_ENTITY_RE = re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d{2,5}|#x[0-9a-fA-F]{2,4});")
HTML_TAG_RE = re.compile(
    r"</?(?:div|span|p|br|td|tr|table|script|style|a|img|li|ul|h[1-6])\b[^>]{0,200}>", re.I
)
MD_RESIDUE_RE = re.compile(
    r"(?:^|\n)\s{0,3}#{1,6}\s+\S|\*\*[^*\n]{2,40}\*\*|\[[^\]\n]{1,40}\]\([^)\n]{1,200}\)"
)
URL_ONLY_RE = re.compile(r"^\s*(?:https?://|www\.)\S*\s*$")
PUNCT_ONLY_RE = re.compile(r"^[\s\W_]{1,40}$")
LONG_RUN_RE = re.compile(r"(.)\1{19,}")
# Markers left by the *previous* curation pass (curate_corpus / curate_agent_corpus).
TRUNC_MARKER_RE = re.compile(r"…［已截断］|\[已截断\]|［已截断］")
B64_PLACEHOLDER_RE = re.compile(r"\[base64\]")
# Tags replaced by a space split generic types: "Map<String, Object>" -> "Map String, Object".
TAG_SPLIT_CODE_RE = re.compile(
    r"\b(?:Map|List|Set|Array|Vec|Option|Result|HashMap|Dictionary|Promise|Observable)"
    r"\s+(?:String|Integer|Object|List|Map|Any|Long|Double|Boolean|Byte)\b"
)
TRAILING_JUNK_RE = re.compile(r"(?:[\]】\)>|｜/\\·—\-_=*+~]{2,}|[.。]{3,})\s*$")
TEL_RE = re.compile(r"(?:电话|热线|传真|微信|QQ|邮编|邮发代号|投稿网址|投稿邮箱|邮箱|地址)\s*[:：]")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|0\d{2,3}-?\d{7,8})(?!\d)")

WECHAT_ZH = (
    "长按二维码",
    "扫码关注",
    "识别图中二维码",
    "点击上方",
    "点击下方",
    "设为星标",
    "往期回顾",
    "往期精选",
    "文末查看",
    "文末开奖",
    "回复",
    "私信",
    "公众号",
    "点击蓝字",
    "头相",
    "关注我们",
    "分享到朋友圈",
    "点个在看",
    "点击阅读原文",
    "更多精彩",
    "推荐阅读",
    "相关阅读",
    "延伸阅读",
    "热门推荐",
    "猜你喜欢",
)
EDITOR_ZH = (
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
PROMO_ZH = ("淘宝", "京东", "拼多多", "优惠券", "立即购买", "下单", "原价", "促销", "秒杀")
PROMO_EN = (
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
)
TERMINAL = '。！？!?.…）)”"』」】】]'


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def _line_flags(line: str) -> tuple[bool, bool, bool]:
    """(funnel, contact, promo) for one line."""
    low = line.lower()
    funnel = any(k in line for k in WECHAT_ZH) or any(k in low for k in PROMO_EN)
    contact = bool(TEL_RE.search(line) or EMAIL_RE.search(line) or PHONE_RE.search(line))
    promo = any(k in line for k in PROMO_ZH)
    return funnel, contact, promo


def _ctx(text: str, match: re.Match | None, width: int = 70) -> str:
    if match is None:
        return text[:width].replace("\n", "⏎")
    start = max(0, match.start() - width)
    end = min(len(text), match.end() + width)
    return text[start:end].replace("\n", "⏎")


def audit_record(
    text: str, lang: str, flags: Counter, samples: dict[str, list], ratios: dict[str, list]
) -> None:
    lines = _lines(text)
    n_lines = len(lines) or 1

    # ---- mojibake / encoding ----
    if FFFD in text:
        flags["mojibake_fffd"] += 1
        samples["mojibake_fffd"].append(_ctx(text, re.search(FFFD, text)))
    hits = sum(text.count(m) for m in GBK_MARKERS)
    if hits >= 2:
        mark = next((m for m in GBK_MARKERS if m in text), None)
        flags["mojibake_gbk"] += 1
        samples["mojibake_gbk"].append(
            _ctx(text, re.search(re.escape(mark), text) if mark else None)
        )
    m = LATIN1_RE.search(text)
    if m:
        flags["mojibake_latin1"] += 1
        samples["mojibake_latin1"].append(_ctx(text, m))
    m = PUA_RE.search(text)
    if m:
        flags["mojibake_pua"] += 1
        samples["mojibake_pua"].append(_ctx(text, m))
    if CTRL_RE.search(text):
        flags["ctrl_chars"] += 1
    if ZW_RE.search(text):
        flags["zw_chars"] += 1

    # ---- markers left by the previous curation pass ----
    if TRUNC_MARKER_RE.search(text):
        flags["legacy_truncated"] += 1
        samples["legacy_truncated"].append(text[-140:].replace("\n", "⏎"))
    if B64_PLACEHOLDER_RE.search(text):
        flags["legacy_base64_placeholder"] += 1
    if TAG_SPLIT_CODE_RE.search(text):
        flags["legacy_tag_split_code"] += 1
        samples["legacy_tag_split_code"].append(_ctx(text, TAG_SPLIT_CODE_RE.search(text)))

    # ---- residual markup ----
    m = HTML_ENTITY_RE.search(text)
    if m:
        flags["html_entity"] += 1
        samples["html_entity"].append(_ctx(text, m))
    m = HTML_TAG_RE.search(text)
    if m:
        flags["html_tag"] += 1
        samples["html_tag"].append(_ctx(text, m))
    m = MD_RESIDUE_RE.search(text)
    if m:
        flags["md_residue"] += 1
        samples["md_residue"].append(_ctx(text, m))

    # ---- per-line noise ----
    funnel_n = contact_n = promo_n = link_n = punct_n = 0
    for ln in lines:
        f, c, p = _line_flags(ln)
        funnel_n += f
        contact_n += c
        promo_n += p
        link_n += bool(URL_ONLY_RE.match(ln))
        punct_n += bool(PUNCT_ONLY_RE.match(ln))
    if funnel_n:
        flags["wechat_funnel"] += 1
    if contact_n:
        flags["contact_info"] += 1
    if promo_n:
        flags["promo_line"] += 1
    if link_n:
        flags["link_line"] += 1
    if punct_n:
        flags["punct_only_line"] += 1
    noise = funnel_n + contact_n + promo_n + link_n + punct_n
    ratios["noise"].append(noise / n_lines)
    if noise / n_lines > 0.25:
        flags["noise_ratio"] += 1

    # ---- tail: nav block vs genuine truncation ----
    tail = lines[-4:]
    tail_funnel = sum(1 for ln in tail if _line_flags(ln)[0])
    if tail_funnel >= 2:
        flags["trailing_nav"] += 1
        samples["trailing_nav"].append(" ... ".join(tail)[:140])
    elif text and text[-1] not in TERMINAL and len(lines[-1]) > 25:
        flags["true_truncation"] += 1
        samples["true_truncation"].append(text[-120:].replace("\n", "⏎"))
    if TRAILING_JUNK_RE.search(text[-20:]):
        flags["trailing_junk"] += 1
        samples["trailing_junk"].append(text[-60:].replace("\n", "⏎"))

    # ---- misc ----
    if LONG_RUN_RE.search(text):
        flags["long_run"] += 1
    if "\t" in text or "   " in text:
        flags["tab_or_double_ws"] += 1
    if len(lines) >= 4:
        dup = 1 - len(set(lines)) / len(lines)
        ratios["dup_line"].append(dup)
        if dup > 0.20:
            flags["dup_line_ratio"] += 1

    stripped = [
        ln
        for ln in lines
        if not (
            any(_line_flags(ln)[i] for i in range(3))
            or URL_ONLY_RE.match(ln)
            or PUNCT_ONLY_RE.match(ln)
        )
    ]
    cleaned_len = len("\n".join(stripped))
    ratios["cleaned_len"].append(cleaned_len)
    if cleaned_len < 200:
        flags["short_after_clean"] += 1
        samples["short_after_clean"].append(text[:140].replace("\n", "⏎"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=0, help="audit at most N records per corpus")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--targets", default="zh,en")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    result: dict[str, dict] = {}
    for name in [t.strip() for t in args.targets.split(",") if t.strip()]:
        root = CORPORA[name]
        files = sorted(root.glob("*.jsonl"))
        if not files:
            print(f"missing corpus: {root}", file=sys.stderr)
            continue
        flags: Counter = Counter()
        samples: dict[str, list] = defaultdict(list)
        ratios: dict[str, list] = defaultdict(list)
        total = chars = 0
        started = time.time()
        for path in files:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not args.full and args.sample and total >= args.sample:
                        break
                    try:
                        rec = json.loads(line)
                    except Exception:
                        flags["bad_json"] += 1
                        continue
                    text = rec.get("text") or ""
                    if not text:
                        flags["empty_text"] += 1
                        continue
                    total += 1
                    chars += len(text)
                    audit_record(text, name, flags, samples, ratios)
            if not args.full and args.sample and total >= args.sample:
                break
        summary = {}
        for k, vals in ratios.items():
            if vals:
                vals.sort()
                summary[k] = {
                    "p50": round(vals[len(vals) // 2], 3),
                    "p90": round(vals[int(len(vals) * 0.9)], 3),
                    "p99": round(vals[int(len(vals) * 0.99)], 3),
                }
        result[name] = {
            "files": len(files),
            "records_audited": total,
            "chars_audited": chars,
            "flags": dict(flags.most_common()),
            "flag_pct": {k: round(100.0 * v / max(total, 1), 2) for k, v in flags.most_common()},
            "ratio": summary,
            "samples": {k: v[:5] for k, v in samples.items()},
            "wall_seconds": round(time.time() - started, 1),
        }
        print(f"{name}: audited {total:,} records in {result[name]['wall_seconds']}s", flush=True)
        for k, v in flags.most_common():
            print(f"   {k:22s} {v:>9,}  {100.0 * v / max(total, 1):5.2f}%", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "schema": "taiji-corpus-audit-v2",
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "corpora": result,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
