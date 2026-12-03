"""Wikipedia category traversal for the K-G5 curriculum corpus.

Seed categories are chosen to lean elementary (算术 / 汉字 / 动物 / 河流 ...); each is expanded
one level into subcategories and capped, so advanced branches (拓扑学, 核物理 ...) cannot flood
the corpus. Every article keeps the category it came from for later difficulty re-labelling.

Pipeline: collect titles -> fetch plain-text extracts -> clean -> simplify (OpenCC) ->
drop disambiguation/list/stub -> append to data/curriculum_v1/curriculum_sources.jsonl.

Usage:
  python scripts/training/fetch_wikipedia_categories.py --dry-run
  python scripts/training/fetch_wikipedia_categories.py --cap 3000 --sleep 0.3

Exit codes: 0 = written, 1 = nothing collected.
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
HOST = "zh.wikipedia.org"
OUT = ROOT / "data" / "curriculum_v1" / "curriculum_sources.jsonl"
REPORT = ROOT / "reports" / "wikipedia_categories_20261203.json"
UA = "TaijiCurriculumBot/0.1 (research; +https://openbmb.cn)"
LICENSE = "CC-BY-SA-4.0"

# (category, subject, grade, quota) - quota bounds how much one branch may contribute
CATEGORY_PLAN = [
    ("Category:算术", "math", "G1", 200),
    ("Category:初等数学", "math", "G3", 300),
    ("Category:几何学", "math", "G5", 200),
    ("Category:汉字", "chinese", "G1", 300),
    ("Category:汉语", "chinese", "G3", 200),
    ("Category:中国文学", "chinese", "G5", 150),
    ("Category:动物", "science", "G1", 250),
    ("Category:植物", "science", "G1", 250),
    ("Category:生物学", "science", "G5", 250),
    ("Category:地球科学", "science", "G5", 300),
    ("Category:河流", "geography", "G3", 250),
    ("Category:中国地理", "geography", "G3", 250),
    ("Category:中国历史", "history", "G5", 200),
]

SKIP_TITLE_RE = re.compile(
    r"列表|消歧义|分類|分类|模板|維基百科|维基百科|Wikipedia:|Help:|Portal:|文件:|File:|"
    r"主題|主题|小作品|年表|索引"
)
DISAMBIG_RE = re.compile(r"可以指|可能指|是一个消歧义|消歧義|维基百科的消歧义")
HEADING_RE = re.compile(r"^={2,6}\s*(.+?)\s*={2,6}\s*$", re.M)
WS_RE = re.compile(r"[ \t]{3,}")
MIN_CHARS, MAX_CHARS = 600, 30000


def _get(url: str, tries: int = 5):
    delay = 1.0
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 12.0)
    raise urllib.error.URLError(f"retries exhausted: {last}")


def category_members(cat: str, stats: Counter) -> tuple[list[str], list[str]]:
    """Return (pages, subcats) for one category, following continuation."""
    pages: list[str] = []
    subcats: list[str] = []
    cont: str | None = None
    while True:
        url = (
            f"https://{HOST}/w/api.php?action=query&list=categorymembers"
            f"&cmtitle={urllib.parse.quote(cat)}&cmlimit=500&format=json&cmtype=page|subcat"
        )
        if cont:
            url += f"&cmcontinue={urllib.parse.quote(cont)}"
        data = _get(url)
        for m in (data.get("query") or {}).get("categorymembers") or []:
            if m.get("ns") == 0:
                pages.append(m["title"])
            elif m.get("ns") == 14:
                subcats.append(m["title"])
        cont = (data.get("continue") or {}).get("cmcontinue")
        if not cont:
            break
        stats["category_requests"] += 1
    return pages, subcats


def _empty_extract(title: str) -> dict:
    url = (
        f"https://{HOST}/w/api.php?action=query&prop=extracts&explaintext=1"
        f"&redirects=1&format=json&titles={urllib.parse.quote(title)}"
    )
    return _get(url)


def _clean(text: str) -> str:
    text = html.unescape(text)
    text = HEADING_RE.sub(r"\1", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if not (ord(c) < 32 and c not in "\n\t"))
    text = "\n".join(WS_RE.sub(" ", ln).rstrip() for ln in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return _T2S.convert(text) if _T2S is not None else text


def collect(plan, depth: int, stats: Counter) -> list[tuple[str, str, str, str]]:
    """BFS over categories; returns unique (title, subject, grade, category)."""
    seen_titles: set[str] = set()
    out: list[tuple[str, str, str, str]] = []
    queue = [(c, s, g, c, 0) for c, s, g, _ in plan]
    quota = {c: q for c, _, _, q in plan}
    used: Counter = Counter()
    while queue:
        cat, subject, grade, root, level = queue.pop(0)
        if used[root] >= quota.get(root, 200):
            continue
        pages, subcats = category_members(cat, stats)
        for title in pages:
            if used[root] >= quota.get(root, 200):
                break
            if title in seen_titles or SKIP_TITLE_RE.search(title):
                continue
            seen_titles.add(title)
            out.append((title, subject, grade, root))
            used[root] += 1
        if level < depth:
            for sub in subcats[-12:]:
                queue.append((sub, subject, grade, root, level + 1))
        stats["categories_visited"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--depth", type=int, default=1, help="subcategory depth")
    ap.add_argument("--cap", type=int, default=0, help="global article cap (0 = no cap)")
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stats: Counter = Counter()
    items = collect(CATEGORY_PLAN, args.depth, stats)
    if args.cap:
        items = items[: args.cap]
    print(f"collected {len(items)} titles from {stats['categories_visited']} categories")
    if args.dry_run:
        for t in items[:20]:
            print("  ", t[0], t[1], t[2])
        return 0

    existing: set[str] = set()
    if OUT.is_file():
        with OUT.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    existing.add(json.loads(line).get("title", ""))
                except json.JSONDecodeError:
                    continue

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fh = OUT.open("a", encoding="utf-8", buffering=1)
    written = 0
    try:
        for title, subject, grade, category in items:
            if title in existing:
                stats["skip_existing"] += 1
                continue
            try:
                data = _empty_extract(title)
            except urllib.error.URLError:
                stats["fetch_errors"] += 1
                time.sleep(args.sleep)
                continue
            pages = (data.get("query") or {}).get("pages") or {}
            raw = ""
            for page in pages.values():
                raw = page.get("extract") or ""
            if not raw:
                stats["empty"] += 1
                time.sleep(args.sleep)
                continue
            text = _clean(raw)
            if DISAMBIG_RE.search(text[:400]):
                stats["disambiguation"] += 1
                time.sleep(args.sleep)
                continue
            if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                stats["rejected_length"] += 1
                time.sleep(args.sleep)
                continue
            rec = {
                "id": hashlib.blake2b(f"{HOST}|{title}".encode(), digest_size=8).hexdigest(),
                "text": text,
                "grade": grade,
                "subject": subject,
                "skill": "category_reading",
                "difficulty": {"K": 1, "G1": 1, "G3": 2, "G5": 3, "G7": 4}.get(grade, 2),
                "kind": "reading",
                "lang": "zh",
                "verified": False,
                "provenance": "sourced_public",
                "title": title,
                "category": category,
                "source": f"https://{HOST}/wiki/{urllib.parse.quote(title)}",
                "license": LICENSE,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            stats["records"] += 1
            stats["chars"] += len(text)
            stats[f"subject:{subject}"] += 1
            if written % 50 == 0:
                print(f"  {written}/{len(items)}  chars={stats['chars']:,}", flush=True)
            time.sleep(args.sleep)
    finally:
        fh.close()

    payload = {
        "schema": "taiji-wikipedia-categories-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "depth": args.depth,
        "out": OUT.relative_to(ROOT).as_posix(),
        "stats": dict(stats),
        "plan": [
            {"category": c, "subject": s, "grade": g, "quota": q} for c, s, g, q in CATEGORY_PLAN
        ],
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"records={written}  chars={stats['chars']:,}  -> {OUT}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
