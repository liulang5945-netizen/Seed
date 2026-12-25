"""Merge the curriculum slices into one train/val dataset with cross-corpus dedup.

Inputs:
  data/curriculum_v1/curriculum_sources.jsonl   real open-licensed readings (K-G5)
  data/curriculum_v0/curriculum_seed.jsonl      self-computed drills (answers by code)

Steps: exact-text dedup, optional cross-corpus dedup against the general web corpora,
98/2 train/val split keyed on the record id, and a report by grade / subject / provenance.

Cross-corpus dedup uses a 160-char prefix set built from the reference corpus, the same
fingerprint the earlier curation used, so a curriculum reading that duplicates web text is
dropped rather than trained twice.

Usage:
  python scripts/training/merge_curriculum.py
  python scripts/training/merge_curriculum.py --reference zh_v2,en_v2 --out data/curriculum_v1

Exit codes: 0 = written, 1 = no input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "sourced": ROOT / "data" / "curriculum_v1" / "curriculum_sources.jsonl",
    "generated": ROOT / "data" / "curriculum_v0" / "curriculum_seed.jsonl",
}
REFS = {
    "zh_v2": ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "train.jsonl",
    "en_v2": ROOT / "data" / "clean_ultrafineweb" / "en_v2" / "train.jsonl",
}
OUT_ROOT = ROOT / "data" / "curriculum_v1"
REPORT = ROOT / "reports" / "curriculum_merge_20261203.json"
PREFIX_LEN = 160


def _prefix(text: str) -> str:
    return text[:PREFIX_LEN]


def load_reference(names: list[str], stats: Counter) -> set[str]:
    prefixes: set[str] = set()
    for name in names:
        path = REFS.get(name)
        if not path or not path.is_file():
            stats[f"missing_ref:{name}"] += 1
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                text = rec.get("text") or ""
                if text:
                    prefixes.add(_prefix(text))
                stats[f"ref_read:{name}"] += 1
    return prefixes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--reference", default="", help="comma list of reference corpora, e.g. zh_v2,en_v2"
    )
    ap.add_argument("--out", default=str(OUT_ROOT))
    args = ap.parse_args()

    stats: Counter = Counter()
    ref_prefixes: set[str] = set()
    if args.reference:
        ref_prefixes = load_reference(
            [r.strip() for r in args.reference.split(",") if r.strip()], stats
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = (out_dir / "train.jsonl").open("w", encoding="utf-8", buffering=1)
    val = (out_dir / "val.jsonl").open("w", encoding="utf-8", buffering=1)
    seen: set[str] = set()
    try:
        for kind, path in SOURCES.items():
            if not path.is_file():
                stats[f"missing:{kind}"] += 1
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    text = rec.get("text") or ""
                    if not text:
                        continue
                    stats[f"read:{kind}"] += 1
                    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
                    if digest in seen:
                        stats["dup_exact"] += 1
                        continue
                    if ref_prefixes and _prefix(text) in ref_prefixes:
                        stats["dup_cross_reference"] += 1
                        continue
                    seen.add(digest)
                    rec.setdefault("kind", "exercise" if kind == "generated" else "reading")
                    rec.setdefault(
                        "provenance",
                        "generated_verified" if kind == "generated" else "sourced_public",
                    )
                    target = val if int(rec["id"][:4], 16) % 1000 >= 980 else train
                    target.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    stats["bytes"] += len(text.encode("utf-8"))
                    stats[f"grade:{rec.get('grade', '?')}"] += 1
                    stats[f"subject:{rec.get('subject', '?')}"] += 1
                    stats[f"provenance:{rec['provenance']}"] += 1
    finally:
        train.close()
        val.close()

    payload = {
        "schema": "taiji-curriculum-merge-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": (
            out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else str(out_dir)
        ),
        "reference": args.reference,
        "stats": dict(stats),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"kept={stats['kept']:,}  bytes={stats['bytes'] / 1e6:.2f} MB  "
        f"dup_exact={stats['dup_exact']}  dup_cross={stats['dup_cross_reference']}"
    )
    return 0 if stats["kept"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
