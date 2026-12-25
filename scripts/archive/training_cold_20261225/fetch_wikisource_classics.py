"""Fetch public-domain classical texts from zh.wikisource with known grade attribution.

Why this source: a classical work carries a *socially accepted* grade placement
(蒙学 = K/G1, 千家詩 = G3, 論語 = G7). No difficulty classifier and no age-appropriateness
gamble is needed - exactly the two things that defeated the Wikipedia category traversal.

Text is obtained through `action=parse` HTML (the `extracts` API returns almost nothing on
Wikisource), stripped of navigation furniture, simplified with OpenCC, and emitted one record
per page with `work`, `grade`, `source` and `license`.

Usage:
  python scripts/training/fetch_wikisource_classics.py --list
  python scripts/training/fetch_wikisource_classics.py --out data/curriculum_v2 --sleep 0.3

Exit codes: 0 = written, 1 = nothing fetched.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

try:
    from opencc import OpenCC

    _T2S = OpenCC("t2s")
except Exception:  # pragma: no cover
    _T2S = None

ROOT = Path(__file__).resolve().parents[2]
HOST = "zh.wikisource.org"
OUT_ROOT = ROOT / "data" / "curriculum_v2"
REPORT = ROOT / "reports" / "wikisource_classics_20261203.json"
UA = "TaijiCurriculumBot/0.1 (research; +https://openbmb.cn)"
LICENSE = "Public-Domain (transcription CC-BY-SA-4.0)"

# (root page, mode, grade, subject, max pages)
#   mode "page"     : the page holds the whole text
#   mode "subpages" : follow `root/...` links (chapterised works)
#   mode "links"    : follow content links (poem anthologies link each poem by its own title)
WORKS = [
    ("重訂三字經", "page", "K", "chinese", 1),
    ("千字文", "page", "K", "chinese", 1),
    ("百家姓", "page", "K", "chinese", 1),
    ("弟子規", "page", "G1", "chinese", 1),
    ("聲律啟蒙", "page", "G3", "chinese", 1),
    ("笠翁對韻", "page", "G3", "chinese", 1),
    ("幼學瓊林", "subpages", "G3", "chinese", 60),
    ("增廣賢文", "page", "G5", "chinese", 1),
    ("千家詩", "subpages", "G3", "chinese", 40),
    ("唐詩三百首", "links", "G5", "chinese", 330),
    ("論語", "subpages", "G7", "chinese", 40),
    ("孟子", "subpages", "G7", "chinese", 30),
    ("大學", "page", "G7", "chinese", 1),
    ("中庸", "page", "G7", "chinese", 1),
    ("道德經", "page", "G7", "chinese", 1),
    ("詩經", "subpages", "G7", "chinese", 40),
    ("古文觀止", "subpages", "G7", "chinese", 150),
    ("西遊記", "subpages", "G5", "chinese", 130),
    ("三國演義", "subpages", "G7", "chinese", 130),
    ("水滸傳", "subpages", "G7", "chinese", 130),
    ("紅樓夢", "subpages", "G7", "chinese", 130),
]

# Some Wikisource pages carry a scholarly preface before the actual text. Cut at the first
# occurrence of the work's opening line so a kindergarten reader gets the verse, not the
# philological introduction.
START_MARKERS = {
    "重訂三字經": "人之初",
    "弟子規": "弟子規",
}

NAV_LINE_RE = re.compile(
    r"^(\s*)(姊妹计划|姊妹計劃|维基百科條目|維基百科條目|数据项|數據項|版本信息|目錄|目录|"
    r"←|→|\^|\[\s*编辑\s*\]|\[\s*編輯\s*\]|本作品收錄於|收錄於|作者[:：]|輯者[:：]|"
    r"此作品在全世界|Public domain|公有領域|公有领域|上一回|下一回|回目錄|回目录|"
    r".{0,8}作品在全世界都属于公有领域|都属于公有领域)\s*",
)
TOC_LINE_RE = re.compile(r"^\s*\d+[\.\s]\s*\S.{0,40}$")
REF_RE = re.compile(r"\[\d+\]")
# Wikisource marks textual variants inline as 一作「...」; they are scholarly apparatus,
# not text, and would teach the model a pattern that never belongs in a sentence.
VARIANT_RE = re.compile(r"一作「[^」]{0,12}」")
MIN_CHARS, MAX_CHARS = 40, 40000


def _api(params: dict, tries: int = 5) -> dict:
    url = f"https://{HOST}/w/api.php?" + urllib.parse.urlencode(params)
    delay = 1.0
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(delay)
            delay = min(delay * 2, 12.0)
    return {}


def _parse_page(title: str) -> tuple[str, list[str]]:
    data = _api(
        {"action": "parse", "page": title, "prop": "text|links", "format": "json", "redirects": 1}
    )
    parsed = data.get("parse") or {}
    html_text = (parsed.get("text") or {}).get("*", "")
    links = [item["*"] for item in parsed.get("links", []) if item.get("ns") == 0]
    return html_text, links


def _strip_html(html_text: str) -> str:
    text = re.sub(r"<(script|style|table)[^>]*>.*?</\1>", "", html_text, flags=re.S | re.I)
    text = re.sub(r"<sup[^>]*>.*?</sup>", "", text, flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(p|div|h[1-6]|li|tr|dd|dt|blockquote)>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text)


def _clean(text: str) -> str:
    lines: list[str] = []
    for raw in _strip_html(text).split("\n"):
        line = REF_RE.sub("", raw).strip()
        line = VARIANT_RE.sub("", line).strip()
        if not line:
            continue
        if NAV_LINE_RE.match(line):
            continue
        if TOC_LINE_RE.match(line):
            continue
        lines.append(line)
    body = "\n".join(lines)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return _T2S.convert(body) if _T2S is not None else body


def _candidates(root: str, mode: str, links: list[str], cap: int) -> list[str]:
    if mode == "page":
        return [root]
    if mode == "subpages":
        # The root page of a chapterised work is a table of contents, not text.
        subs = [t for t in links if t.startswith(root + "/")]
    else:
        subs = [
            t
            for t in links
            if not t.startswith(("作者:", "作者：", "Category:", "分類:", "分类:", "Wikisource:"))
            and t != root
        ]
    return subs[:cap]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--works", default="", help="comma list of root titles to restrict")
    args = ap.parse_args()

    if args.list:
        for root, mode, grade, subject, cap in WORKS:
            print(f"{root:<10} {mode:<9} {grade:<3} {subject:<8} max={cap}")
        return 0

    only = {w.strip() for w in args.works.split(",") if w.strip()} or None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "classics.jsonl"

    stats: Counter = Counter()
    fh = out_path.open("w", encoding="utf-8", buffering=1)
    seen: set[str] = set()
    try:
        for root, mode, grade, subject, cap in WORKS:
            if only and root not in only:
                continue
            html_root, links = _parse_page(root)
            stats["works"] += 1
            if not html_root and not links:
                stats[f"missing:{root}"] += 1
                print(f"  MISSING {root}", flush=True)
                continue
            titles = _candidates(root, mode, links, cap)
            made = 0
            for title in titles:
                try:
                    html_text, _ = _parse_page(title) if title != root else (html_root, links)
                except Exception:  # noqa: BLE001 - network flake, counted below
                    stats["fetch_errors"] += 1
                    time.sleep(args.sleep)
                    continue
                text = _clean(html_text)
                marker = START_MARKERS.get(root)
                if marker and marker in text:
                    text = text[text.index(marker) :].strip()
                if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                    stats["rejected_length"] += 1
                    time.sleep(args.sleep)
                    continue
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
                if digest in seen:
                    stats["dup"] += 1
                    continue
                seen.add(digest)
                rec = {
                    "id": hashlib.blake2b(f"{HOST}|{title}".encode(), digest_size=8).hexdigest(),
                    "text": text,
                    "grade": grade,
                    "subject": subject,
                    "skill": "classical_reading",
                    "difficulty": {"K": 1, "G1": 1, "G3": 2, "G5": 3, "G7": 4}[grade],
                    "kind": "classic",
                    "lang": "zh",
                    "verified": False,
                    "provenance": "sourced_public",
                    "grade_source": "known_curriculum",
                    "title": title,
                    "work": root,
                    "source": f"https://{HOST}/wiki/{urllib.parse.quote(title)}",
                    "license": LICENSE,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                made += 1
                stats["records"] += 1
                stats["chars"] += len(text)
                stats[f"grade:{grade}"] += 1
                time.sleep(args.sleep)
            print(f"  {root}: {made} pages", flush=True)
    finally:
        fh.close()

    payload = {
        "schema": "taiji-wikisource-classics-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": (
            out_path.relative_to(ROOT).as_posix()
            if out_path.is_relative_to(ROOT)
            else str(out_path)
        ),
        "stats": dict(stats),
        "works": [{"root": r, "mode": m, "grade": g, "cap": c} for r, m, g, _, c in WORKS],
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nrecords={stats['records']}  chars={stats['chars']:,}  -> {out_path}")
    return 0 if stats["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
