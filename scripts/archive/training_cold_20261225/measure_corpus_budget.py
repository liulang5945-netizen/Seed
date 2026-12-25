"""Measure the training budget of the curated Taiji corpora (`data/taiji_curated_v1`).

Purpose: answer "how large a model does the current corpus support" with measured numbers
instead of guesses. The Taiji backbone is byte-level (`BYTE_VOCAB=259`, no BPE), so the
primary unit here is **UTF-8 bytes of text**, not characters and not BPE tokens.

Reads every record of every curated split, sums characters / UTF-8 bytes / CJK / ASCII,
counts exact duplicates across all splits, and reports per-file stats.

Usage:
  python scripts/training/measure_corpus_budget.py
  python scripts/training/measure_corpus_budget.py --out reports/corpus_budget.json

Exit codes: 0 = measured and written, 1 = no corpus files found.
Idempotent: read-only over the corpus; the only write is the JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "taiji_curated_v1_clean"
DEFAULT_OUT = ROOT / "reports" / "corpus_budget_20261202.json"

SPLITS = ("train", "val")
BUCKETS = ("zh", "en", "mixed", "agent")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
ASCII_BYTES = bytes(range(128))


def _record_text(obj: dict) -> str:
    """Return the training text of one curated record (prose `text` or chat `messages`)."""
    text = obj.get("text")
    if isinstance(text, str):
        return text
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if isinstance(m, dict):
                c = m.get("content")
                if isinstance(c, str):
                    parts.append(c)
        return "\n".join(parts)
    return ""


def _scan(path: Path, seen: set[int], out: dict) -> None:
    recs = chars = nbytes = cjk = ascii_ = other = 0
    dup = empty = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            recs += 1
            try:
                obj = json.loads(line)
            except Exception:
                empty += 1
                continue
            text = _record_text(obj)
            if not text:
                empty += 1
                continue
            chars += len(text)
            b = text.encode("utf-8")
            nbytes += len(b)
            # C-level counting: bytes.translate drops ASCII in one pass; regex counts CJK.
            rec_ascii = len(b) - len(b.translate(None, ASCII_BYTES))
            rec_cjk = len(CJK_RE.findall(text))
            ascii_ += rec_ascii
            cjk += rec_cjk
            other += len(text) - rec_ascii - rec_cjk
            h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "big")
            if h in seen:
                dup += 1
            else:
                seen.add(h)
    out[path.relative_to(ROOT).as_posix()] = {
        "records": recs,
        "chars": chars,
        "bytes": nbytes,
        "cjk_chars": cjk,
        "ascii_chars": ascii_,
        "other_chars": other,
        "dup_exact": dup,
        "empty_or_bad": empty,
        "bytes_per_char": round(nbytes / chars, 4) if chars else 0.0,
    }
    print(
        f"{path.relative_to(ROOT).as_posix():52s} rec={recs:>9,} "
        f"chars={chars:>13,} bytes={nbytes:>13,} dup={dup:>7,}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--root", default=str(CUR), help="corpus root; buckets are read from <root>/<bucket>/"
    )
    parser.add_argument(
        "--buckets", default=",".join(BUCKETS), help="comma-separated bucket dirs to measure"
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]
    files = [root / b / f"{s}.jsonl" for b in buckets for s in SPLITS]
    files = [p for p in files if p.is_file()]
    if not files:
        # fall back to every *.jsonl directly under the root (e.g. a cleaned shard dir)
        files = sorted(root.glob("*.jsonl"))
    if not files:
        print(f"no corpus files under {root}", file=sys.stderr)
        return 1

    started = time.process_time()
    seen: set[int] = set()
    per_file: dict[str, dict] = {}
    for p in files:
        _scan(p, seen, per_file)

    total = {
        k: sum(v[k] for v in per_file.values())
        for k in (
            "records",
            "chars",
            "bytes",
            "cjk_chars",
            "ascii_chars",
            "other_chars",
            "dup_exact",
            "empty_or_bad",
        )
    }
    train = sum(v["bytes"] for k, v in per_file.items() if k.endswith("/train.jsonl"))
    val = sum(v["bytes"] for k, v in per_file.items() if k.endswith("/val.jsonl"))

    report = {
        "schema": "taiji-corpus-budget-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": root.relative_to(ROOT).as_posix() if root.is_relative_to(ROOT) else str(root),
        "unit": "utf-8 bytes of concatenated text/messages content (byte-level model -> bytes == tokens)",
        "files": per_file,
        "total": total,
        "train_bytes": train,
        "val_bytes": val,
        "cpu_seconds": round(time.process_time() - started, 1),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nTOTAL records={total['records']:,} chars={total['chars']:,} "
        f"bytes={total['bytes']:,} ({total['bytes'] / 1e9:.2f} GB) "
        f"dup_exact={total['dup_exact']:,}"
    )
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
