"""Difficulty scoring and filtering for curriculum readings.

Category-inherited grade labels are unreliable: `Category:动物` contains `精子发生`
(spermatogenesis), which is not grade-1 material. This pass scores every reading with a
proxy the corpus can actually measure, then re-labels and filters.

Signals (all cheap, all explainable):
  * `common_ratio` - share of characters inside the top-N most frequent characters of the
    web corpus. Primary-school text is overwhelmingly built from common characters.
  * `avg_sentence` - mean characters per sentence; long clauses signal advanced prose.
  * `rare_ratio`    - share of characters outside the top-N list (same idea, worse tail).

The common-character table is derived from `zh_v2` itself, so no external frequency list or
download is needed.

Mapping to grade: score = f(common_ratio, avg_sentence) -> K/G1/G3/G5/G7; records that fall
below the floor are dropped rather than mislabelled.

Usage:
  python scripts/training/filter_curriculum_difficulty.py --dry-run
  python scripts/training/filter_curriculum_difficulty.py --write

Exit codes: 0 = ok, 1 = no input.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "curriculum_v1" / "curriculum_sources.jsonl"
REF = ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "train.jsonl"
REPORT = ROOT / "reports" / "curriculum_difficulty_20261203.json"
TOP_N = 3500
BASIC_N = 1500
REF_SAMPLE = 120_000
SENT_SPLIT = re.compile(r"[。！？；\n]")
CJK = re.compile(r"[\u4e00-\u9fff]")


def build_common_chars(stats: Counter) -> tuple[set[str], set[str]]:
    freq: Counter = Counter()
    with REF.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= REF_SAMPLE:
                break
            try:
                text = json.loads(line).get("text") or ""
            except json.JSONDecodeError:
                continue
            freq.update(CJK.findall(text))
    stats["ref_records"] = min(i + 1, REF_SAMPLE)
    stats["ref_distinct_chars"] = len(freq)
    return ({ch for ch, _ in freq.most_common(BASIC_N)}, {ch for ch, _ in freq.most_common(TOP_N)})


def score(text: str, basic: set[str], common: set[str]) -> dict:
    cjk = CJK.findall(text)
    n = len(cjk) or 1
    common_hits = sum(1 for ch in cjk if ch in common)
    basic_hits = sum(1 for ch in cjk if ch in basic)
    sentences = [s for s in SENT_SPLIT.split(text) if s.strip()]
    avg_sentence = len(cjk) / max(len(sentences), 1)
    return {
        "common_ratio": common_hits / n,
        "basic_ratio": basic_hits / n,
        "avg_sentence": round(avg_sentence, 1),
        "cjk_chars": len(cjk),
    }


def grade_for(basic_ratio: float, common_ratio: float, avg_sentence: float) -> str:
    """Two tiers: core characters decide the low grades, the wider set decides the rest.

    A single character-frequency test cannot tell `精子发生` (all common characters, advanced
    concept) from real grade-1 text, so the sentence-length cap does the conceptual work and
    the core-character tier keeps the earliest grades strict.
    """
    if basic_ratio >= 0.965 and avg_sentence <= 18:
        return "K"
    if basic_ratio >= 0.94 and avg_sentence <= 28:
        return "G1"
    if basic_ratio >= 0.90 and avg_sentence <= 40:
        return "G3"
    if common_ratio >= 0.94 and avg_sentence <= 55:
        return "G5"
    return "G7"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true", help="overwrite records in place")
    ap.add_argument("--min-common", type=float, default=0.94)
    args = ap.parse_args()

    if not SRC.is_file():
        print(f"missing {SRC}", file=__import__("sys").stderr)
        return 1

    stats: Counter = Counter()
    basic, common = build_common_chars(stats)
    records = []
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue
            if rec.get("lang") != "zh":
                stats["kept_non_zh"] += 1
                records.append(rec)
                continue
            s = score(rec["text"], basic, common)
            rec.update(s)
            rec["grade_original"] = rec.get("grade")
            rec["grade"] = grade_for(s["basic_ratio"], s["common_ratio"], s["avg_sentence"])
            rec["difficulty"] = {"K": 1, "G1": 1, "G3": 2, "G5": 3, "G7": 4}[rec["grade"]]
            if s["common_ratio"] < args.min_common:
                stats["drop_rare"] += 1
                if len(records) < 5:
                    stats["example_dropped"] = rec["title"]
                continue
            if s["avg_sentence"] > 75:
                stats["drop_long_sentence"] += 1
                continue
            stats["kept"] += 1
            stats[f"grade:{rec['grade']}"] += 1
            records.append(rec)

    if args.write and not args.dry_run:
        with SRC.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    payload = {
        "schema": "taiji-curriculum-difficulty-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "top_n_common_chars": TOP_N,
        "min_common_ratio": args.min_common,
        "stats": dict(stats),
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(stats), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
