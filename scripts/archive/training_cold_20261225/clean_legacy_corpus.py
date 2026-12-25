"""Safe cleanup of the legacy `taiji_curated_v1` corpora: no word is ever removed.

The 2026-12-01 curation pass never stripped words, but it left three residues: HTML
entities (`&quot;` `&#8217;`), leftover markup, and invisible characters. It also removed
words in one narrow case (records with more than eight `<`), which cannot be undone here
because the source files are gone.

This pass is deliberately conservative - it only *deletes* characters that belong to:

  * an HTML entity sequence, which is first decoded to the character it represents;
  * an invisible character (PUA / zero-width / soft hyphen / control);
  * a whole markup tag or comment, matched against a fixed list of common HTML element
    names with a strict shape, so that text such as ``<frame at 0x7fa2...>`` or
    ``Map<String, Object>`` is left untouched.

Invariant: every output string must be a **subsequence** of ``html.unescape(input)``.
No character may be invented, reordered or replaced. Violations are counted and must be
zero; the report fails otherwise.

Records using either schema are handled: flat ``text`` and chat ``messages[].content``.

Usage:
  python scripts/training/clean_legacy_corpus.py --dry-run
  python scripts/training/clean_legacy_corpus.py

Exit codes: 0 = cleaned and invariant held, 1 = invariant violation or missing input.
"""

from __future__ import annotations

import argparse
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
SRC_ROOT = ROOT / "data" / "taiji_curated_v1"
OUT_ROOT = ROOT / "data" / "taiji_curated_v1_clean"
REPORT = ROOT / "reports" / "legacy_clean_20261203.json"
BUCKETS = ("zh", "en", "mixed", "agent")
SPLITS = ("train", "val")

# Common markup element names only. Ambiguous names (frame, path, g, title, text) are
# excluded on purpose: tool transcripts contain `<frame at 0x...>` and code contains
# `Map<String>` - neither is markup and neither may be deleted.
TAG_NAMES = (
    "div|span|p|br|hr|td|th|tr|table|thead|tbody|tfoot|script|style|a|img|li|ul|ol|"
    "h1|h2|h3|h4|h5|h6|strong|b|i|em|u|s|font|iframe|button|form|label|meta|link|"
    "body|html|head|nav|footer|header|section|article|pre|code|blockquote|figure|"
    "figcaption|video|audio|source|canvas|svg|picture|noscript|dl|dt|dd|sup|sub|"
    "small|big|center|marquee|nobr|embed|object|param|input|textarea|select|option"
)
TAG_RE = re.compile(rf"</?(?:{TAG_NAMES})(?:\s[^<>\n]{{0,200}})?/?>", re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
INVISIBLE_RE = re.compile(
    r"[\ue000-\uf8ff\u200b\u200c\u200d\u2060\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)


def _is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def _clean_text(text: str, stats: Counter, samples: list[str]) -> str:
    before = len(text)
    unescaped = html.unescape(text)
    if unescaped != text:
        stats["records_entity_decoded"] += 1
        stats["entity_chars_removed"] += len(text) - len(unescaped)

    stripped = COMMENT_RE.sub("", unescaped)
    stripped = TAG_RE.sub("", stripped)
    if stripped != unescaped:
        stats["records_tag_stripped"] += 1
        stats["tag_chars_removed"] += len(unescaped) - len(stripped)
        if len(samples) < 5:
            for m in TAG_RE.finditer(unescaped):
                samples.append(m.group(0)[:120])
                break

    cleaned = INVISIBLE_RE.sub("", stripped)
    if cleaned != stripped:
        stats["records_invisible_stripped"] += 1
        stats["invisible_chars_removed"] += len(stripped) - len(cleaned)

    # No whitespace rewriting here on purpose: ``"\t\t" -> " "`` is a *substitution* and
    # would invent a character, which is outside a delete-only pass (and code indentation
    # is legitimate content in tool transcripts).
    if not _is_subsequence(cleaned, unescaped):
        stats["INVARIANT_VIOLATIONS"] += 1
    stats["chars_in"] += before
    stats["chars_out"] += len(cleaned)
    return cleaned


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stop after N records per file")
    args = ap.parse_args()

    if not SRC_ROOT.is_dir():
        print(f"missing legacy corpus: {SRC_ROOT}", file=sys.stderr)
        return 1

    stats: Counter = Counter()
    samples: list[str] = []
    started = time.time()
    for bucket in BUCKETS:
        for split in SPLITS:
            src = SRC_ROOT / bucket / f"{split}.jsonl"
            if not src.is_file():
                continue
            dest = OUT_ROOT / bucket / f"{split}.jsonl"
            if args.dry_run:
                print(f"[dry-run] {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            with src.open(encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
                for line in fin:
                    rec = json.loads(line)
                    if isinstance(rec.get("text"), str):
                        rec["text"] = _clean_text(rec["text"], stats, samples)
                    msgs = rec.get("messages")
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict) and isinstance(m.get("content"), str):
                                m["content"] = _clean_text(m["content"], stats, samples)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["records"] += 1
                    if args.limit and stats["records"] >= args.limit:
                        break
            tmp.replace(dest)
            print(f"  done {dest.relative_to(ROOT)}", flush=True)

    report = {
        "schema": "taiji-legacy-clean-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input": SRC_ROOT.relative_to(ROOT).as_posix(),
        "output": OUT_ROOT.relative_to(ROOT).as_posix(),
        "policy": "delete-only: html entities decoded, common markup tags, comments and invisible chars",
        "stats": dict(stats),
        "verdict": "PASS" if stats["INVARIANT_VIOLATIONS"] == 0 else "FAIL",
        "tag_samples": samples,
        "wall_seconds": round(time.time() - started, 1),
    }
    if not args.dry_run:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("verdict", "stats")}, ensure_ascii=False)[:600])
    return 0 if stats["INVARIANT_VIOLATIONS"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
