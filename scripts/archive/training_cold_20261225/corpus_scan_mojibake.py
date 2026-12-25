"""Diagnose mojibake / wrong-encoding pollution across downloaded corpora.

Samples each text corpus file at head/middle/tail, detects:
* lines that are not valid UTF-8 (raw GBK/Big5-encoded files),
* strings containing mojibake markers and whether `repair_mojibake` can reverse them.

Usage:
  python scripts/data/scan_mojibake.py --workers 4 --max-files 0
Output: reports/mojibake_scan_20261201.json (+ console summary)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taiji.mojibake_clean import (  # noqa: E402
    detect_mojibake,
    repair_document,
)

TEXT_EXTS = {".jsonl", ".json", ".txt"}
EXCLUDE_PARTS = (
    "n38_native_zh",
    "checkpoints",
    ".git",
    "node_modules",
    "taiji_ops",
    "colab_l4_bundle",
)
CHUNK_BYTES = 400_000
MAX_LINES_PER_CHUNK = 5000
OUT = ROOT / "reports" / "mojibake_scan_20261201.json"


def discover(limit: int) -> list[Path]:
    files: list[Path] = []
    for p in (ROOT / "data").rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        if any(part in str(p) for part in EXCLUDE_PARTS):
            continue
        try:
            if p.stat().st_size < 512 * 1024:
                continue
        except OSError:
            continue
        files.append(p)
    files.sort(key=lambda p: p.stat().st_size, reverse=True)
    return files[:limit] if limit > 0 else files


def _sample_chunks(path: Path) -> list[bytes]:
    size = path.stat().st_size
    offsets = sorted({0, max(0, size // 2 - CHUNK_BYTES // 2), max(0, size - CHUNK_BYTES)})
    chunks: list[bytes] = []
    with path.open("rb") as fh:
        for off in offsets:
            fh.seek(off)
            chunks.append(fh.read(CHUNK_BYTES))
    return chunks


def scan_file(path: Path) -> dict:
    stats = {
        "path": str(path.relative_to(ROOT)),
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "lines": 0,
        "invalid_utf8_lines": 0,
        "gb18030_lines": 0,
        "json_parse_fail": 0,
        "strings": 0,
        "marker_strings": 0,
        "repaired": 0,
        "unrepaired": 0,
        "markers_before": 0,
        "markers_after": 0,
        "examples": [],
        "error": None,
    }
    try:
        for chunk in _sample_chunks(path):
            text = chunk.decode("utf-8", errors="replace")
            lines = text.split("\n")[1:-1] if "\n" in text else text.split("\n")
            for line in lines[:MAX_LINES_PER_CHUNK]:
                line = line.strip()
                if not line:
                    continue
                stats["lines"] += 1
                raw = line.encode("utf-8", errors="surrogatepass")
                try:
                    raw.decode("utf-8")
                except UnicodeDecodeError:
                    stats["invalid_utf8_lines"] += 1
                    try:
                        raw.decode("gb18030")
                        stats["gb18030_lines"] += 1
                    except UnicodeDecodeError:
                        pass
                try:
                    obj = json.loads(line)
                except Exception:
                    stats["json_parse_fail"] += 1
                    continue
                repaired_obj, sub = repair_document(obj)
                stats["strings"] += sub["strings"]
                stats["marker_strings"] += sub["detected"]
                stats["repaired"] += sub["repaired"]
                stats["unrepaired"] += sub["unrepaired"]
                stats["markers_before"] += sub["markers_before"]
                stats["markers_after"] += sub["markers_after"]
                if sub["detected"] and len(stats["examples"]) < 3:
                    raw_first = _first_marked_string(obj)
                    if raw_first is not None:
                        fixed = repair_document(raw_first)[0]
                        stats["examples"].append(
                            {"raw": raw_first[:160], "repaired": str(fixed)[:160]}
                        )
    except Exception as exc:  # pragma: no cover - diagnostics only
        stats["error"] = f"{type(exc).__name__}: {exc}"
    return stats


def _first_marked_string(obj):
    from taiji.mojibake_clean import _walk_strings

    for s in _walk_strings(obj):
        if detect_mojibake(s):
            return s
    return None


def group_of(rel: str) -> str:
    parts = Path(rel).parts
    if len(parts) >= 3:
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files", type=int, default=0)
    args = parser.parse_args()
    started = time.process_time()
    files = discover(args.max_files)
    print(f"files to scan: {len(files)}", flush=True)
    per_file: list[dict] = []
    if args.workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(scan_file, p): p for p in files}
            for i, fut in enumerate(as_completed(futures), 1):
                st = fut.result()
                per_file.append(st)
                if i % 25 == 0 or i == len(files):
                    print(
                        f"  scanned {i}/{len(files)}: {st['path']} markers={st['markers_before']} repaired={st['repaired']}",
                        flush=True,
                    )
    else:
        for i, p in enumerate(files, 1):
            st = scan_file(p)
            per_file.append(st)
            if i % 25 == 0 or i == len(files):
                print(
                    f"  scanned {i}/{len(files)}: {st['path']} markers={st['markers_before']}",
                    flush=True,
                )

    groups: dict[str, dict] = defaultdict(lambda: Counter())
    for st in per_file:
        g = group_of(st["path"])
        for k in (
            "lines",
            "invalid_utf8_lines",
            "gb18030_lines",
            "json_parse_fail",
            "strings",
            "marker_strings",
            "repaired",
            "unrepaired",
            "markers_before",
            "markers_after",
        ):
            groups[g][k] += st[k]
        groups[g]["files"] += 1

    totals = Counter()
    for st in per_file:
        for k in (
            "lines",
            "invalid_utf8_lines",
            "gb18030_lines",
            "json_parse_fail",
            "strings",
            "marker_strings",
            "repaired",
            "unrepaired",
            "markers_before",
            "markers_after",
        ):
            totals[k] += st[k]
    totals["files"] = len(per_file)

    report = {
        "schema": "taiji-mojibake-scan-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "files_scanned": len(per_file),
        "sample_chunk_bytes": CHUNK_BYTES,
        "totals": dict(totals),
        "groups": {
            g: dict(c)
            for g, c in sorted(groups.items(), key=lambda kv: -int(kv[1]["markers_before"]))
        },
        "per_file": sorted(per_file, key=lambda s: -int(s["markers_before"])),
        "cpu": round(time.process_time() - started, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== totals ===")
    print(json.dumps(dict(totals), ensure_ascii=False, indent=2))
    print("\n=== groups with mojibake markers ===")
    for g, c in report["groups"].items():
        if c.get("markers_before", 0) > 0 or c.get("invalid_utf8_lines", 0) > 0:
            print(g, dict(c))
    print(f"\nreport: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
