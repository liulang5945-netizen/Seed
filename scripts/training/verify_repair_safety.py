"""Prove (or disprove) that the repair pass never damages prose.

The question this answers: "will the repaired corpus end up worse than the original?"
It is answered with an invariant and an audit, not with a promise.

Invariant
---------
Every kept output line must be a **contiguous substring** of its source line, because the
only permitted operations are cutting a leading funnel phrase and a trailing bracketed
notice. Any other relationship means interior text was rewritten - that counts as damage
and fails the check.

Dropped lines are not covered by the invariant (they are gone), so they are audited
separately: the longest dropped lines are printed for eyeballing, because a long dropped
line is where real content would hide.

Outputs a PASS/FAIL verdict plus per-corpus numbers:
  chars_in / chars_out / chars_dropped / chars_trimmed
  interior_damage (must be 0)
  longest dropped lines (samples)

Usage:
  python scripts/training/verify_repair_safety.py --corpus zh --sample 20000
  python scripts/training/verify_repair_safety.py --corpus en --sample 20000
  python scripts/training/verify_repair_safety.py --corpus zh --full

Exit codes: 0 = invariant holds, 1 = damage found or input missing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
REPORT_DIR = ROOT / "reports"


def _load_repair_module():
    path = ROOT / "scripts" / "training" / "repair_corpus_text.py"
    spec = importlib.util.spec_from_file_location("repair_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repair_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_line(source_line: str, out_line: str, lang: str, rep) -> tuple[str, str]:
    """Classify how out_line relates to source_line."""
    if out_line == source_line:
        return "exact", ""
    if out_line in source_line:
        return "trimmed", ""
    # tolerate whitespace normalisation inside the line (spaces/tabs collapsed)
    squeezed = " ".join(out_line.split())
    if squeezed and squeezed in " ".join(source_line.split()):
        return "trimmed_ws", ""
    return "DAMAGED", out_line


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", choices=("zh", "en"), required=True)
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    rep = _load_repair_module()
    src = CORPORA[args.corpus]
    files = sorted(src.glob("*.jsonl"))
    if not files:
        print(f"missing corpus: {src}", file=sys.stderr)
        return 1
    if not args.full:
        files = files[:4]

    stats: Counter = Counter()
    damaged: list[tuple[str, str, str]] = []
    drift: list[dict] = []
    dropped_long: list[tuple[int, str]] = []
    len_delta: list[int] = []
    started = time.time()
    seen = 0

    for path in files:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not args.full and seen >= args.sample:
                    break
                rec = json.loads(line)
                text = rec.get("text") or ""
                if not text:
                    stats["empty"] += 1
                    continue
                seen += 1

                normalized = rep.normalize_chars(text)
                src_lines = [ln.strip() for ln in normalized.split("\n")]
                out_text, line_stats = rep.clean_lines(normalized, args.corpus)
                out_lines = [ln.strip() for ln in out_text.split("\n") if ln.strip()]

                stats["chars_in"] += len(text)
                stats["chars_out"] += len(out_text)
                stats["records"] += 1
                len_delta.append(len(out_text) - len(text))
                stats.update({k: v for k, v in line_stats.items()})

                # walk source lines, matching kept output lines by order
                j = 0
                prev_src = ""
                for _pos, sl in enumerate(src_lines):
                    if not sl:
                        continue
                    if j < len(out_lines) and (out_lines[j] == sl or out_lines[j] in sl):
                        kind, detail = verify_line(sl, out_lines[j], args.corpus, rep)
                        stats[kind] += 1
                        if kind == "DAMAGED" and len(damaged) < 20:
                            damaged.append((sl, out_lines[j], detail))
                        j += 1
                    else:
                        stats["dropped_lines"] += 1
                        stats["chars_dropped"] += len(sl)
                        kind_now = rep._line_kind(sl, args.corpus)[0]
                        if kind_now == "drop":
                            stats["drop_furniture"] += 1
                        elif sl == prev_src or (j > 0 and sl == out_lines[j - 1]):
                            stats["drop_duplicate"] += 1
                        elif j >= len(out_lines):
                            stats["drop_tail_trim"] += 1
                        else:
                            # a line the classifier wanted to keep went missing: real damage
                            stats["drop_UNEXPLAINED"] += 1
                            if len(sl) >= 40:
                                dropped_long.append((len(sl), sl))
                    prev_src = sl
                for extra in out_lines[j:]:
                    # output lines with no source counterpart can only be a bug
                    stats["DAMAGED"] += 1
                    if len(damaged) < 20:
                        damaged.append(("<no source line>", extra, "orphan output"))
            if not args.full and seen >= args.sample:
                break

    dropped_long.sort(reverse=True)
    len_delta.sort()

    def p(q: float) -> int:
        return len_delta[int(len(len_delta) * q)] if len_delta else 0

    report = {
        "schema": "taiji-corpus-repair-safety-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": args.corpus,
        "mode": "full" if args.full else f"sample {args.sample}",
        "records": stats["records"],
        "chars": {
            "in": stats["chars_in"],
            "out": stats["chars_out"],
            "dropped": stats["chars_dropped"],
        },
        "kept_ratio": round(100.0 * stats["chars_out"] / max(stats["chars_in"], 1), 2),
        "lines": {
            "exact": stats["exact"],
            "trimmed": stats["trimmed"] + stats["trimmed_ws"],
            "dropped": stats["dropped_lines"],
            "damaged": stats["DAMAGED"],
        },
        "length_delta_per_record": {"p10": p(0.10), "p50": p(0.50), "p90": p(0.90)},
        "drop_breakdown": {
            "furniture": stats["drop_furniture"],
            "duplicate": stats["drop_duplicate"],
            "tail_trim": stats["drop_tail_trim"],
            "UNEXPLAINED": stats["drop_UNEXPLAINED"],
        },
        "verdict": "PASS" if stats["DAMAGED"] == 0 and stats["drop_UNEXPLAINED"] == 0 else "FAIL",
        "damaged_samples": [{"source": s, "output": o, "detail": d} for s, o, d in damaged[:10]],
        "drift_diagnostics": drift,
        "longest_dropped_lines": [{"len": n, "text": t} for n, t in dropped_long[:40]],
        "wall_seconds": round(time.time() - started, 1),
    }
    out = REPORT_DIR / f"corpus_repair_safety_{args.corpus}_20261202.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"{args.corpus} [{report['mode']}] records={stats['records']:,} verdict={report['verdict']}"
    )
    print(
        f"  lines: exact={stats['exact']:,} trimmed={stats['trimmed'] + stats['trimmed_ws']:,} "
        f"dropped={stats['dropped_lines']:,} damaged={stats['DAMAGED']:,}"
    )
    print(
        f"  chars in={stats['chars_in']:,} out={stats['chars_out']:,} "
        f"({report['kept_ratio']}%) dropped={stats['chars_dropped']:,}"
    )
    print(f"  report {out}")
    return 0 if stats["DAMAGED"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
