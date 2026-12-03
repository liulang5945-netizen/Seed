"""Fetch openly licensed curriculum sources (K-G5) for the progressive corpus.

Sources, and why each is allowed:

  zh.wikisource   classical texts (三字经 / 弟子规 / 千家诗 / 唐诗 ...) - the original works are
                  public domain; the transcription is CC-BY-SA-4.0.
  zh.wikipedia    primary-school level science / geography / history articles, CC-BY-SA-4.0.
  simple.wiki     the same in Simple English, CC-BY-SA-4.0.

Only the MediaWiki `extracts` API with `explaintext=1` is used, which returns plain text
without wiki markup, so no template/table stripping is needed here.

Every record carries `source` (page URL) and `license`; provenance is `sourced_public`, and
`verified` stays false because the content was not computed by this process.

Usage:
  python scripts/training/fetch_curriculum_sources.py --list
  python scripts/training/fetch_curriculum_sources.py --out data/curriculum_v1 --sleep 0.4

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

try:  # optional dependency: without it zh text keeps whatever script the wiki served
    from opencc import OpenCC

    _T2S = OpenCC("t2s")
except Exception:  # pragma: no cover - depends on the environment
    _T2S = None

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "data" / "curriculum_v1"
REPORT = ROOT / "reports" / "curriculum_sources_20261203.json"
UA = "TaijiCurriculumBot/0.1 (research; +https://openbmb.cn)"

# (site host, page title, subject, grade, skill)
ZH_WIKISOURCE = [
    ("三字经", "chinese", "K", "classical_text"),
    ("弟子规", "chinese", "G1", "classical_text"),
    ("千字文", "chinese", "G1", "classical_text"),
    ("百家姓", "chinese", "G1", "classical_text"),
    ("声律启蒙", "chinese", "G3", "classical_text"),
    ("千家诗", "chinese", "G3", "poetry"),
    ("唐诗三百首", "chinese", "G5", "poetry"),
    ("论语", "chinese", "G5", "classical_text"),
    ("孟子", "chinese", "G5", "classical_text"),
]
ZH_WIKI = [
    ("加法", "math", "G1", "arithmetic"),
    ("减法", "math", "G1", "arithmetic"),
    ("乘法", "math", "G3", "arithmetic"),
    ("除法", "math", "G3", "arithmetic"),
    ("分数", "math", "G3", "number"),
    ("小数", "math", "G5", "number"),
    ("面积", "math", "G5", "geometry"),
    ("周长", "math", "G3", "geometry"),
    ("圆", "math", "G5", "geometry"),
    ("三角形", "math", "G3", "geometry"),
    ("长方形", "math", "G3", "geometry"),
    ("体积", "math", "G5", "geometry"),
    ("平均数", "math", "G5", "statistics"),
    ("百分比", "math", "G5", "number"),
    ("水循环", "science", "G3", "earth_science"),
    ("光合作用", "science", "G5", "biology"),
    ("太阳系", "science", "G3", "astronomy"),
    ("地球", "science", "G3", "astronomy"),
    ("月球", "science", "G3", "astronomy"),
    ("植物", "science", "G1", "biology"),
    ("动物", "science", "G1", "biology"),
    ("昆虫", "science", "G3", "biology"),
    ("恐龙", "science", "G3", "biology"),
    ("天气", "science", "G1", "earth_science"),
    ("四季", "science", "K", "earth_science"),
    ("声音", "science", "G3", "physics"),
    ("光", "science", "G3", "physics"),
    ("电", "science", "G5", "physics"),
    ("磁铁", "science", "G3", "physics"),
    ("人体", "science", "G5", "biology"),
    ("消化系统", "science", "G5", "biology"),
    ("呼吸系统", "science", "G5", "biology"),
    ("中国", "geography", "G3", "country"),
    ("长江", "geography", "G3", "river"),
    ("黄河", "geography", "G3", "river"),
    ("长城", "history", "G3", "heritage"),
    ("北京", "geography", "G3", "city"),
    ("沙漠", "geography", "G5", "landform"),
    ("海洋", "geography", "G3", "landform"),
    ("山脉", "geography", "G5", "landform"),
    ("秦朝", "history", "G5", "dynasty"),
    ("汉朝", "history", "G5", "dynasty"),
    ("唐朝", "history", "G5", "dynasty"),
    ("宋朝", "history", "G5", "dynasty"),
]
SIMPLE_WIKI = [
    ("Water cycle", "science", "G3", "earth_science"),
    ("Photosynthesis", "science", "G5", "biology"),
    ("Solar System", "science", "G3", "astronomy"),
    ("Earth", "science", "G3", "astronomy"),
    ("Moon", "science", "G3", "astronomy"),
    ("Plant", "science", "G1", "biology"),
    ("Animal", "science", "G1", "biology"),
    ("Insect", "science", "G3", "biology"),
    ("Dinosaur", "science", "G3", "biology"),
    ("Weather", "science", "G1", "earth_science"),
    ("Season", "science", "K", "earth_science"),
    ("Sound", "science", "G3", "physics"),
    ("Light", "science", "G3", "physics"),
    ("Electricity", "science", "G5", "physics"),
    ("Magnet", "science", "G3", "physics"),
    ("Addition", "math", "G1", "arithmetic"),
    ("Subtraction", "math", "G1", "arithmetic"),
    ("Multiplication", "math", "G3", "arithmetic"),
    ("Division (mathematics)", "math", "G3", "arithmetic"),
    ("Fraction (mathematics)", "math", "G3", "number"),
    ("Area", "math", "G5", "geometry"),
    ("Circle", "math", "G5", "geometry"),
    ("Triangle", "math", "G3", "geometry"),
]

SOURCES = [
    ("zh.wikisource.org", "zh", ZH_WIKISOURCE),
    ("zh.wikipedia.org", "zh", ZH_WIKI),
    ("simple.wikipedia.org", "en", SIMPLE_WIKI),
]
LICENSE = "CC-BY-SA-4.0"
MIN_CHARS, MAX_CHARS = 120, 60000
WS_RE = re.compile(r"[ \t]{3,}")


def _api_text(host: str, title: str, tries: int = 5) -> str | None:
    """Fetch a plain-text extract, retrying the transient DNS/SSL failures this link emits."""
    url = (
        f"https://{host}/w/api.php?action=query&prop=extracts&explaintext=1"
        f"&redirects=1&format=json&titles={urllib.parse.quote(title)}"
        + ("&variant=zh-cn" if host.startswith("zh.") else "")
    )
    delay = 1.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = (data.get("query") or {}).get("pages") or {}
            for page in pages.values():
                if "missing" in page:
                    return None
                text = page.get("extract") or ""
                if text:
                    return text
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 12.0)
    raise urllib.error.URLError(f"retries exhausted: {last}")


HEADING_RE = re.compile(r"^={2,6}\s*(.+?)\s*={2,6}\s*$", re.M)


def _clean(text: str) -> str:
    text = html.unescape(text)
    text = HEADING_RE.sub(r"\1", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if not (ord(c) < 32 and c not in "\n\t"))
    text = "\n".join(WS_RE.sub(" ", ln).rstrip() for ln in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _to_simplified(text: str) -> str:
    """zh.wikipedia often serves Traditional script; convert so the corpus stays uniform."""
    return _T2S.convert(text) if _T2S is not None else text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="print the title plan and exit")
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--sleep", type=float, default=0.4, help="seconds between requests")
    ap.add_argument("--sites", default="", help="comma list to restrict, e.g. zh.wikisource.org")
    args = ap.parse_args()

    if args.list:
        for host, _lang, items in SOURCES:
            print(f"== {host} ({len(items)} titles)")
            for t in items:
                print(f"   {t[0]:<28} {t[1]:<10} {t[2]:<4} {t[3]}")
        return 0

    allowed = {s.strip() for s in args.sites.split(",") if s.strip()} or None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "curriculum_sources.jsonl"

    stats: Counter = Counter()
    missing: list[str] = []
    fh = out_path.open("w", encoding="utf-8", buffering=1)
    try:
        for host, lang, items in SOURCES:
            if allowed and host not in allowed:
                continue
            for title, subject, grade, skill in items:
                stats["requests"] += 1
                try:
                    raw = _api_text(host, title)
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                    stats["fetch_errors"] += 1
                    print(
                        f"  ERR {host}/{title}: {type(exc).__name__}: {str(exc)[:100]}", flush=True
                    )
                    time.sleep(args.sleep)
                    continue
                if not raw:
                    missing.append(f"{host}/{title}")
                    stats["missing"] += 1
                    time.sleep(args.sleep)
                    continue
                text = _clean(raw)
                if lang == "zh":
                    text = _to_simplified(text)
                if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                    stats["rejected_length"] += 1
                    time.sleep(args.sleep)
                    continue
                rec = {
                    "id": hashlib.blake2b(f"{host}|{title}".encode(), digest_size=8).hexdigest(),
                    "text": text,
                    "grade": grade,
                    "subject": subject,
                    "skill": skill,
                    "difficulty": {"K": 1, "G1": 1, "G3": 2, "G5": 3}.get(grade, 2),
                    "kind": "reading",
                    "lang": lang,
                    "verified": False,
                    "provenance": "sourced_public",
                    "title": title,
                    "source": f"https://{host}/wiki/{urllib.parse.quote(title)}",
                    "license": LICENSE,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                stats["records"] += 1
                stats["chars"] += len(text)
                stats[f"site:{host}"] += 1
                print(f"  ok {host}/{title}  {len(text):>7,} chars", flush=True)
                time.sleep(args.sleep)
    finally:
        fh.close()

    payload = {
        "schema": "taiji-curriculum-sources-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": (
            out_path.relative_to(ROOT).as_posix()
            if out_path.is_relative_to(ROOT)
            else str(out_path)
        ),
        "license": LICENSE,
        "stats": dict(stats),
        "missing_titles": missing,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nrecords={stats['records']}  chars={stats['chars']:,}  missing={stats['missing']}  -> {out_path}"
    )
    return 0 if stats["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
