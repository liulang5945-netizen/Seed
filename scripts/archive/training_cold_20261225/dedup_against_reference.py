"""Drop records from a new corpus that duplicate the already-trained Taiji corpora.

`taiji_curated_v1` was deduplicated *inside* itself.  The Ultra-FineWeb imports are
different sources, so a record that already appeared in the SFT-2605 / simple_zh / agent
material can come back through a web crawl 闁?and repeating data the model has already
seen buys far less than new data.

Matching mirrors `curate_corpus.py` so the notion of "same record" is identical:
  * exact  = blake2b of the canonical payload JSON (sorted keys)
  * prefix = blake2b of the first 160 whitespace-collapsed characters

Usage:
  python scripts/training/dedup_against_reference.py \
      --new-dir data/clean_ultrafineweb/zh \
      --out data/clean_ultrafineweb/zh_dedup

Idempotent: rewrites every `*.jsonl` in `--new-dir` to `--out`; safe to re-run.
Exit codes: 0 = done, 1 = reference or input missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOTS = ROOT / "data" / "taiji_curated_v1_clean"
REPORT_DIR = ROOT / "reports"


def _payload_text(rec: dict) -> str:
    if isinstance(rec.get("text"), str):
        return rec["text"]
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        return "\n".join(
            m.get("content", "")
            for m in msgs
            if isinstance(m, dict) and isinstance(m.get("content"), str)
        )
    return ""


def _fp(text: str) -> tuple[int, int]:
    """(exact, prefix) fingerprints of one record's text."""
    exact = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")
    prefix = " ".join(text.split())[:160]
    near = int.from_bytes(hashlib.blake2b(prefix.encode("utf-8"), digest_size=8).digest(), "big")
    return exact, near


def load_reference(ref_root: Path, stats: Counter) -> tuple[set[int], set[int]]:
    exact_set: set[int] = set()
    prefix_set: set[int] = set()
    files = sorted(ref_root.rglob("*.jsonl"))
    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = _payload_text(rec)
                if not text:
                    continue
                e, n = _fp(text)
                exact_set.add(e)
                prefix_set.add(n)
                stats["reference_records"] += 1
        print(
            f"  ref {path.relative_to(ROOT).as_posix()}: {stats['reference_records']:,}", flush=True
        )
    return exact_set, prefix_set


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new-dir", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--reference", default=str(REFERENCE_ROOTS))
    parser.add_argument(
        "--report", default="", help="report path (default: per-corpus name in reports/)"
    )
    args = parser.parse_args()

    new_dir = Path(args.new_dir).resolve()
    if not new_dir.is_dir():
        print(f"missing new corpus dir: {new_dir}", file=sys.stderr)
        return 1
    ref_root = Path(args.reference).resolve()
    if not ref_root.is_dir():
        print(f"missing reference dir: {ref_root}", file=sys.stderr)
        return 1
    out_dir = Path(args.out).resolve() if args.out else new_dir.with_name(new_dir.name + "_dedup")
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    stats: Counter = Counter()
    exact_set, prefix_set = load_reference(ref_root, stats)
    print(f"reference fingerprints: {len(exact_set):,}", flush=True)

    new_files = sorted(new_dir.glob("*.jsonl"))
    for path in new_files:
        dest = out_dir / path.name
        tmp = dest.with_suffix(".tmp")
        with path.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                stats["new_records"] += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    stats["drop_bad_json"] += 1
                    continue
                e, n = _fp(_payload_text(rec))
                if e in exact_set:
                    stats["drop_exact"] += 1
                    continue
                if n in prefix_set:
                    stats["drop_prefix"] += 1
                    continue
                fout.write(line + "\n")
                stats["kept"] += 1
        tmp.replace(dest)
        print(f"  {path.name}: kept {stats['kept']:,} / {stats['new_records']:,}", flush=True)

    payload = {
        "schema": "taiji-corpus-cross-dedup-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "new_dir": (
            new_dir.relative_to(ROOT).as_posix() if new_dir.is_relative_to(ROOT) else str(new_dir)
        ),
        "out_dir": (
            out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else str(out_dir)
        ),
        "reference": (
            ref_root.relative_to(ROOT).as_posix()
            if ref_root.is_relative_to(ROOT)
            else str(ref_root)
        ),
        "stats": dict(stats),
        "wall_seconds": round(time.time() - started, 1),
    }
    report = (
        Path(args.report)
        if args.report
        else REPORT_DIR / f"corpus_cross_dedup_{out_dir.name}_20261202.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    removed = stats["drop_exact"] + stats["drop_prefix"]
    print(
        f"\nkept {stats['kept']:,} / {stats['new_records']:,} "
        f"(removed {removed:,}, {100 * removed / max(stats['new_records'], 1):.2f}%)  report: {report}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
