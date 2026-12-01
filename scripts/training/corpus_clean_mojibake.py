"""Offline corpus cleaner: reverse charset-mojibake and normalise downloaded training corpora.

Produces a **mirror copy** under ``data/clean_utf8/`` (originals are never modified), repairing every
string value in each JSONL/JSON document with :mod:`taiji.mojibake_clean`:

* lines that are not valid UTF-8 are re-decoded from GB18030 when possible (raw-GBK files);
* mojibake strings are reversed (GBK/GB18030/Big5/CP1252/Latin-1 -> UTF-8, up to 2 rounds);
* control characters / replacement characters / zero-width characters are stripped;
* JSON is re-serialised compactly with ``ensure_ascii=False``.

A resumable manifest (``reports/corpus_clean_manifest_20261201.json``) records per-file statistics,
and a progress file (``reports/corpus_clean_progress.json``) is updated while workers run.

Usage:
  python scripts/data/clean_mojibake_corpus.py --workers 4
  python scripts/data/clean_mojibake_corpus.py --roots data/ultradata --limit-files 5   # smoke
  python scripts/data/clean_mojibake_corpus.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taiji.mojibake_clean import repair_document  # noqa: E402

OUT_ROOT = ROOT / "data" / "clean_utf8"
MANIFEST = ROOT / "reports" / "corpus_clean_manifest_20261201.json"
PROGRESS = ROOT / "reports" / "corpus_clean_progress.json"
TEXT_EXTS = {".jsonl", ".json", ".txt"}
DEFAULT_ROOTS = ("data/ultradata", "data/simple_zh")
EXTRA_ROOT_FILES = ("data/p3b_all_fresh.jsonl", "data/p3b_dialogue_fresh.jsonl")
EXCLUDE_PARTS = (
    "n38_native_zh",
    "n38_open_zh",
    "colab_l4_bundle",
    "checkpoints",
    "taiji_ops",
    "clean_utf8",
    "node_modules",
    ".git",
)


def discover(roots: list[str], limit: int) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    candidates: list[Path] = []
    for r in roots:
        p = (ROOT / r).resolve()
        candidates.extend(p.rglob("*") if p.is_dir() else [p])
    for r in EXTRA_ROOT_FILES:
        p = (ROOT / r).resolve()
        if p.exists():
            candidates.append(p)
    for p in candidates:
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        if any(part in p.parts for part in EXCLUDE_PARTS):
            continue
        if p in seen:
            continue
        seen.add(p)
        files.append(p)
    files.sort(key=lambda p: p.stat().st_size, reverse=True)
    return files[:limit] if limit > 0 else files


def _decode_line(raw: bytes) -> tuple[str, str | None]:
    """Decode one raw line; returns (text, transcoding_used)."""
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        try:
            return raw.decode("gb18030"), "gb18030"
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace"), "replace"


def clean_file(src: Path, dst: Path) -> dict[str, Any]:
    started = time.process_time()
    stats: dict[str, Any] = {
        "src": str(src.relative_to(ROOT)),
        "dst": str(dst.relative_to(ROOT)),
        "src_mb": round(src.stat().st_size / 1e6, 2),
        "lines": 0,
        "json_fail": 0,
        "strings": 0,
        "detected": 0,
        "repaired": 0,
        "unrepaired": 0,
        "markers_before": 0,
        "markers_after": 0,
        "gb18030_lines": 0,
        "replace_lines": 0,
        "fffd_removed": 0,
        "status": "ok",
        "error": None,
        "cpu": 0.0,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        with src.open("rb") as fh_in, tmp.open("w", encoding="utf-8", newline="\n") as fh_out:
            for raw in fh_in:
                stats["lines"] += 1
                text, transcoded = _decode_line(raw.rstrip(b"\r\n"))
                stats["fffd_removed"] += text.count("\ufffd")
                if transcoded == "gb18030":
                    stats["gb18030_lines"] += 1
                elif transcoded == "replace":
                    stats["replace_lines"] += 1
                stripped = text.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except Exception:
                    stats["json_fail"] += 1
                    fh_out.write(stripped + "\n")
                    continue
                new_obj, sub = repair_document(obj)
                for key in (
                    "strings",
                    "detected",
                    "repaired",
                    "unrepaired",
                    "markers_before",
                    "markers_after",
                ):
                    stats[key] += sub[key]
                fh_out.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
        os.replace(tmp, dst)
    except Exception as exc:  # pragma: no cover - best-effort with manifest reporting
        stats["status"] = "error"
        stats["error"] = f"{type(exc).__name__}: {exc}"
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    stats["cpu"] = round(time.process_time() - started, 2)
    return stats


def load_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"schema": "taiji-corpus-clean-manifest-v1", "files": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_name(f".{MANIFEST.name}.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roots", nargs="*", default=list(DEFAULT_ROOTS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-files", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    started = time.process_time()
    files = discover(args.roots, args.limit_files)
    manifest = load_manifest()
    done = {k for k, v in manifest["files"].items() if v.get("status") == "ok"}
    pending = [p for p in files if args.no_resume or str(p.relative_to(ROOT)) not in done]
    print(f"files total={len(files)} pending={len(pending)} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        total_mb = sum(p.stat().st_size for p in pending) / 1e6
        print(
            f"would convert {len(pending)} files, {total_mb:.1f} MB -> {OUT_ROOT.relative_to(ROOT)}"
        )
        return 0

    results: dict[str, dict[str, Any]] = {}
    if args.workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for p in pending:
                rel = p.relative_to(ROOT)
                dst = OUT_ROOT / rel
                futures[pool.submit(clean_file, p, dst)] = p
            for i, fut in enumerate(as_completed(futures), 1):
                st = fut.result()
                results[st["src"]] = st
                if i % 10 == 0 or i == len(pending):
                    manifest["files"].update(results)
                    manifest["updated_utc"] = datetime.now(UTC).isoformat()
                    save_manifest(manifest)
                    PROGRESS.write_text(
                        json.dumps(
                            {
                                "done": i,
                                "total": len(pending),
                                "last": st["src"],
                                "cpu": round(time.process_time() - started, 1),
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"  [{i}/{len(pending)}] {st['src']} repaired={st['repaired']}/{st['detected']} err={st['error']}",
                        flush=True,
                    )
    else:
        for i, p in enumerate(pending, 1):
            rel = p.relative_to(ROOT)
            st = clean_file(p, OUT_ROOT / rel)
            results[st["src"]] = st
            if i % 10 == 0 or i == len(pending):
                manifest["files"].update(results)
                save_manifest(manifest)
                print(f"  [{i}/{len(pending)}] {st['src']}", flush=True)

    manifest["files"].update(results)
    manifest["updated_utc"] = datetime.now(UTC).isoformat()
    save_manifest(manifest)
    totals = {
        "files": len(results),
        "lines": sum(v["lines"] for v in results.values()),
        "strings": sum(v["strings"] for v in results.values()),
        "detected": sum(v["detected"] for v in results.values()),
        "repaired": sum(v["repaired"] for v in results.values()),
        "unrepaired": sum(v["unrepaired"] for v in results.values()),
        "gb18030_lines": sum(v["gb18030_lines"] for v in results.values()),
        "replace_lines": sum(v["replace_lines"] for v in results.values()),
        "errors": sum(1 for v in results.values() if v["status"] != "ok"),
        "cpu": round(time.process_time() - started, 1),
    }
    print("\n=== totals ===")
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
