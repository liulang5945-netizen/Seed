"""Structural + quality audit for Taiji training corpora (sample-based, read-only).

For every JSONL file it samples head/middle/tail line ranges and reports:
* JSON validity, top-level schema keys, message role sequences, empty/non-string contents,
* text length distribution, language mix (CJK / ASCII), duplicate rate within the sample,
* suspicious patterns (replacement chars, control chars, HTML, template spam, repeat runs).

Sampling reads whole lines (never splits multi-byte characters), so charset statistics are exact.

Usage: python scripts/training/audit_corpus_quality.py --workers 8
Output: reports/corpus_audit_20261201.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INCLUDE_ROOTS = ("data/clean_utf8",)
EXCLUDE_PARTS = ("n38_native_zh", "n38_open_zh", "checkpoints", ".git")
MAX_LINES = 3000
OUT = ROOT / "reports" / "corpus_audit_20261201.json"


def discover() -> list[Path]:
    files: list[Path] = []
    for r in INCLUDE_ROOTS:
        base = ROOT / r
        files.extend(p for p in base.rglob("*.jsonl") if p.is_file())
    return sorted(
        (p for p in files if not any(x in p.parts for x in EXCLUDE_PARTS)),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )


def _decode_line(raw: bytes) -> tuple[str, bool]:
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace"), False


def _iter_sample_lines(path: Path):
    """Yield whole lines from head/middle/tail regions without splitting characters."""
    size = path.stat().st_size
    offsets = sorted({0, max(0, size // 2), max(0, size - 300_000)})
    with path.open("rb") as fh:
        for off in offsets:
            fh.seek(off)
            if off > 0:
                fh.readline()  # skip partial line at the seek point
            for _ in range(MAX_LINES):
                raw = fh.readline()
                if not raw:
                    break
                yield raw


def _texts_and_schema(obj) -> tuple[list[str], dict]:
    info = {
        "keys": [],
        "has_messages": False,
        "roles": [],
        "empty_contents": 0,
        "nonstr": 0,
        "texts": [],
    }
    if not isinstance(obj, dict):
        return [], info
    info["keys"] = sorted(obj)[:12]
    if "text" in obj and isinstance(obj["text"], str):
        info["texts"].append(obj["text"])
    if isinstance(obj.get("messages"), list):
        info["has_messages"] = True
        for m in obj["messages"]:
            if not isinstance(m, dict):
                info["nonstr"] += 1
                continue
            info["roles"].append(str(m.get("role")))
            content = m.get("content")
            if isinstance(content, str):
                info["texts"].append(content)
                if not content.strip():
                    info["empty_contents"] += 1
            elif isinstance(content, list):
                info["nonstr"] += 1
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        info["texts"].append(part["text"])
            else:
                info["nonstr"] += 1
    return info["texts"], info


def _cjk_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if "\u3400" <= c <= "\u9fff") / len(non_ws)


def _max_run(text: str) -> int:
    best = cur = 1
    for a, b in zip(text, text[1:], strict=False):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def audit_file(path: Path) -> dict:
    stats: Counter = Counter()
    keys_counter: Counter = Counter()
    roles_counter: Counter = Counter()
    lengths: list[int] = []
    hashes: Counter = Counter()
    schema_shapes: Counter = Counter()
    examples: list[str] = []
    for raw in _iter_sample_lines(path):
        line = raw.strip()
        if not line:
            continue
        stats["lines"] += 1
        text, utf8_ok = _decode_line(line)
        if not utf8_ok:
            stats["invalid_utf8"] += 1
        try:
            obj = json.loads(text)
        except Exception:
            stats["json_fail"] += 1
            if len(examples) < 3:
                examples.append(text[:160])
            continue
        stats["json_ok"] += 1
        texts, info = _texts_and_schema(obj)
        keys_counter[tuple(info["keys"])] += 1
        schema_shapes[
            "messages" if info["has_messages"] else "text" if info["keys"] else "other"
        ] += 1
        if info["has_messages"]:
            roles_counter[",".join(info["roles"])] += 1
            stats["empty_contents"] += info["empty_contents"]
            stats["nonstr_contents"] += info["nonstr"]
        for t in texts:
            if not t.strip():
                continue
            stats["texts"] += 1
            lengths.append(len(t))
            if "\ufffd" in t:
                stats["fffd"] += 1
            if any(ord(c) < 32 and c not in "\n\t" for c in t):
                stats["ctrl"] += 1
            if "<html" in t.lower() or "<div" in t.lower():
                stats["html"] += 1
            if _cjk_ratio(t) >= 0.5:
                stats["zh_texts"] += 1
            elif _cjk_ratio(t) <= 0.05:
                stats["en_texts"] += 1
            if _max_run(t) >= 40:
                stats["repeat_run"] += 1
            h = hashlib.blake2b(
                " ".join(t.split()).encode("utf-8", "replace"), digest_size=8
            ).hexdigest()
            hashes[h] += 1
    n = max(1, stats["lines"])
    dup = sum(v - 1 for v in hashes.values() if v > 1)
    lens = sorted(lengths)

    def pct(p: float) -> int:
        return lens[int(p * (len(lens) - 1))] if lens else 0

    return {
        "path": str(path.relative_to(ROOT)),
        "mb": round(path.stat().st_size / 1e6, 1),
        "lines": stats["lines"],
        "json_fail_rate": round(stats["json_fail"] / n, 5),
        "invalid_utf8_rate": round(stats["invalid_utf8"] / n, 5),
        "empty_content_rate": round(stats["empty_contents"] / max(1, stats["texts"]), 5),
        "nonstr_content_rate": round(stats["nonstr_contents"] / max(1, stats["texts"]), 5),
        "dup_rate_in_sample": round(dup / max(1, stats["texts"]), 5),
        "zh_ratio": round(stats["zh_texts"] / max(1, stats["texts"]), 4),
        "en_ratio": round(stats["en_texts"] / max(1, stats["texts"]), 4),
        "fffd": stats["fffd"],
        "ctrl": stats["ctrl"],
        "html": stats["html"],
        "repeat_run": stats["repeat_run"],
        "len_p50": pct(0.5),
        "len_p90": pct(0.9),
        "len_max": lens[-1] if lens else 0,
        "schema_shapes": dict(schema_shapes),
        "top_keys": keys_counter.most_common(3),
        "top_roles": roles_counter.most_common(3),
        "examples": examples,
    }


def group_of(rel: str) -> str:
    parts = Path(rel).parts
    if len(parts) >= 5:
        return "/".join(parts[3:5])
    return "/".join(parts[:4])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.process_time()
    files = discover()
    print(f"auditing {len(files)} files", flush=True)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_file, p): p for p in files}
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if i % 25 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)
    groups: dict[str, dict] = {}
    for r in rows:
        g = group_of(r["path"])
        agg = groups.setdefault(
            g,
            {
                "files": 0,
                "lines": 0,
                "json_fail": 0.0,
                "zh_weighted": 0.0,
                "dup_weighted": 0.0,
                "empty_weighted": 0.0,
                "fffd": 0,
                "html": 0,
                "repeat": 0,
                "invalid_utf8": 0.0,
            },
        )
        agg["files"] += 1
        agg["lines"] += r["lines"]
        agg["json_fail"] += r["json_fail_rate"] * r["lines"]
        agg["invalid_utf8"] += r["invalid_utf8_rate"] * r["lines"]
        agg["zh_weighted"] += r["zh_ratio"] * r["lines"]
        agg["dup_weighted"] += r["dup_rate_in_sample"] * r["lines"]
        agg["empty_weighted"] += r["empty_content_rate"] * r["lines"]
        agg["fffd"] += r["fffd"]
        agg["html"] += r["html"]
        agg["repeat"] += r["repeat_run"]
    summary = {}
    for g, a in groups.items():
        n = max(1, a["lines"])
        summary[g] = {
            "files": a["files"],
            "lines": a["lines"],
            "json_fail_rate": round(a["json_fail"] / n, 5),
            "invalid_utf8_rate": round(a["invalid_utf8"] / n, 5),
            "zh_ratio": round(a["zh_weighted"] / n, 4),
            "dup_rate": round(a["dup_weighted"] / n, 5),
            "empty_content_rate": round(a["empty_weighted"] / n, 5),
            "fffd": a["fffd"],
            "html": a["html"],
            "repeat_run": a["repeat"],
        }
    payload = {
        "schema": "taiji-corpus-audit-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "files": len(rows),
        "summary": summary,
        "top_problems": sorted(
            rows,
            key=lambda r: -(
                r["json_fail_rate"] + r["dup_rate_in_sample"] + r["empty_content_rate"]
            ),
        )[:20],
        "per_file": rows,
        "cpu": round(time.process_time() - started, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== summary by group ===")
    for g, s in sorted(summary.items(), key=lambda kv: -kv[1]["lines"]):
        print(g, json.dumps(s, ensure_ascii=True))
    print("report:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
