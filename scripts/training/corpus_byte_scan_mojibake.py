"""Byte-level scan for mojibake marker sequences across text corpora (parallel, read-only).

Unlike the JSONL scanner, this reads raw bytes so it also sees packed corpora and any file whose
encoding is odd. Reports per-file counts and contexts for a set of high-precision markers.

Usage:
  python scripts/data/byte_scan_mojibake.py --workers 8
  python scripts/data/byte_scan_mojibake.py --packed data/colab_l4_bundle/train_v4_colab_clean.bin
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MARKERS = (
    "鏉ヨ",
    "鏉ュ線",
    "涓€",
    "鐨",
    "锛",
    "銆",
    "鎴",
    "鏄",
    "浜",
    "鍙",
    "鐢",
    "閿",
    "锟斤拷",
    "锟",
    "Ã©",
    "â€™",
    "ä¸­",
    "æ–‡",
)
EXTS = {".jsonl", ".txt", ".json", ".md", ".csv"}
EXCLUDE = ("n38_native_zh", "n38_open_zh", "checkpoints", "clean_utf8", ".git", "node_modules")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def discover(roots: list[str]) -> list[Path]:
    files: list[Path] = []
    for r in roots:
        p = (ROOT / r).resolve()
        if p.is_file():
            files.append(p)
        else:
            files.extend(p.rglob("*"))
    out = []
    for p in files:
        if not p.is_file():
            continue
        if any(part in p.parts for part in EXCLUDE):
            continue
        if p.suffix.lower() in EXTS or p.name.endswith(".bin"):
            try:
                if p.stat().st_size >= 64 * 1024:
                    out.append(p)
            except OSError:
                pass
    return sorted(set(out), key=lambda p: p.stat().st_size, reverse=True)


def scan(path_str: str) -> dict:
    path = Path(path_str)
    counts: dict[str, int] = {}
    examples: list[dict] = []
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            for marker in MARKERS:
                raw = marker.encode("utf-8")
                c = chunk.count(raw)
                if c:
                    counts[marker] = counts.get(marker, 0) + c
                    if len(examples) < 3:
                        idx = chunk.find(raw)
                        ctx = chunk[max(0, idx - 100) : idx + 160].decode("utf-8", errors="replace")
                        examples.append({"marker": marker, "ctx": ctx.replace("\n", " ")})
    return {
        "path": _rel(path),
        "kb": round(path.stat().st_size / 1024),
        "counts": counts,
        "examples": examples,
    }


def scan_bin(path_str: str) -> dict:
    """Treat a uint16 packed-byte .bin as raw bytes and count markers."""
    import numpy as np

    path = Path(path_str)
    counts: dict[str, int] = {}
    examples: list[dict] = []
    arr = np.fromfile(path, dtype=np.uint16)
    data = (arr & 0xFF).astype(np.uint8).tobytes()
    for marker in MARKERS:
        raw = marker.encode("utf-8")
        c = data.count(raw)
        if c:
            counts[marker] = c
            idx = data.find(raw)
            ctx = data[max(0, idx - 100) : idx + 160].decode("utf-8", errors="replace")
            examples.append({"marker": marker, "ctx": ctx.replace("\n", " ")})
    return {
        "path": _rel(path),
        "kb": round(path.stat().st_size / 1024),
        "counts": counts,
        "examples": examples[:3],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roots", nargs="*", default=["data"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--packed", nargs="*", default=[])
    parser.add_argument("--out", default="reports/mojibake_byte_scan_20261201.json")
    args = parser.parse_args()
    started = time.process_time()
    files = discover(args.roots)
    print(f"text files={len(files)} packed={len(args.packed)}", flush=True)
    results: list[dict] = []
    tasks = [(scan, str(p)) for p in files] + [(scan_bin, p) for p in args.packed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fn, arg) for fn, arg in tasks]
        for i, fut in enumerate(futures, 1):
            r = fut.result()
            if r["counts"]:
                results.append(r)
            if i % 40 == 0 or i == len(tasks):
                print(f"scanned {i}/{len(tasks)} hits={len(results)}", flush=True)
    total: dict[str, int] = {}
    for r in results:
        for k, v in r["counts"].items():
            total[k] = total.get(k, 0) + v
    results.sort(key=lambda r: -sum(r["counts"].values()))
    payload = {
        "schema": "taiji-mojibake-byte-scan-v1",
        "files_with_hits": len(results),
        "files_scanned": len(tasks),
        "total": total,
        "top": results[:30],
        "cpu": round(time.process_time() - started, 1),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("TOTAL", json.dumps(total, ensure_ascii=False))
    for r in results[:15]:
        print(r["path"], r["kb"], "KB", r["counts"])
        if r["examples"]:
            print("    ", repr(r["examples"][0]["ctx"][:150]))
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
