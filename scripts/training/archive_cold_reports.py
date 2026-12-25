"""Archive strictly unreferenced cold historical reports into deterministic `.tar.gz` bundles.

Every bundle lives under ``reports/archive/cold_bundles_20261225/`` and starts with
gzip magic ``b"\\x1f\\x8b"`` so ``audit_taiji_tracked_report_line_endings.py`` skips
it as a compressed binary container while every JSON manifest uses LF newlines.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR_REL = "reports/archive/cold_bundles_20261225"
MANIFEST_REL = "plans/reference/REPORTS_COLD_ARCHIVE_20261225.json"
ARCHIVE_SCHEMA = "taiji-reports-cold-archive-v1"
MAX_BUCKET_RAW_BYTES = 60_000_000
ALLOWED_SUFFIXES = {".json", ".md", ".txt", ".log"}

_REP_PATH_RE = re.compile(r"reports/[A-Za-z0-9_./-]+")
_FNAME_RE = re.compile(r"([A-Za-z0-9_.-]+\.(?:json(?:\.gz)?|md|log|txt))")


def _load_sibling(filename: str, mod_name: str) -> Any:
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load helper script {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tracked_reports(root: Path) -> set[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "reports"],
        cwd=root,
    )
    return {item.replace("\\", "/") for item in out.decode("utf-8").split("\0") if item}


def _collect_protected(root: Path) -> tuple[set[str], set[str]]:
    """Return `(protected_rel_paths, protected_basenames)` that must never be archived."""
    protected_paths: set[str] = set()
    protected_names: set[str] = set()

    # 1. Migration manifests checked by tests/test_folder_structure_guard.py
    for mf in (
        "plans/reference/PROJECT_LAYOUT_MIGRATION_20261016.json",
        "plans/reference/PROJECT_LAYOUT_MIGRATION_20261204.json",
    ):
        mp = root / mf
        if mp.is_file():
            data = json.loads(mp.read_text(encoding="utf-8"))
            for entry in data.get("entries", ()):
                np_rel = str(entry.get("new_path", "")).replace("\\", "/")
                if np_rel:
                    protected_paths.add(np_rel)

    # 2. n5_38 ledger-cited reports
    n5_38 = _load_sibling("audit_taiji_ledger_cited_reports_are_tracked.py", "_n5_38_arch")
    orig_root = n5_38.PROJECT_ROOT
    try:
        n5_38.PROJECT_ROOT = root
        docs = n5_38._reference_docs()
        cited = n5_38._citations(docs)
        for rel in cited:
            protected_paths.add(rel.replace("\\", "/"))
            protected_names.add(Path(rel).name)
    finally:
        n5_38.PROJECT_ROOT = orig_root

    # 3. Line-ending grandfathered list
    n6_10 = _load_sibling("audit_taiji_tracked_report_line_endings.py", "_n6_10_arch")
    for rel in n6_10.GRANDFATHERED:
        norm = str(rel).replace("\\", "/")
        protected_paths.add(norm)
        protected_names.add(Path(norm).name)

    # 4. Direct references from code, tests, CI, active plans, non-archive scripts
    scan_exts = {".py", ".yml", ".yaml", ".md", ".json", ".toml", ".sh", ".ps1", ".txt"}
    scan_roots = (
        "tests",
        ".github",
        "taiji",
        "seed",
        "seed_platform",
        "api",
        "neuroplex",
        "instruments",
        "plans/active",
    )
    texts: list[str] = []

    def _harvest(text: str) -> None:
        for m in _REP_PATH_RE.findall(text):
            cleaned = m.rstrip(".,;:`'\")}]")
            protected_paths.add(cleaned)
            protected_names.add(Path(cleaned).name)
        for m in _FNAME_RE.findall(text):
            protected_names.add(m)

    for sr in scan_roots:
        base = root / sr
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in scan_exts or p.stat().st_size > 3_000_000:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            _harvest(txt)
            texts.append(txt)

    scripts_dir = root / "scripts"
    if scripts_dir.exists():
        for p in scripts_dir.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("scripts/archive/"):
                continue
            if p.suffix not in scan_exts or p.stat().st_size > 3_000_000:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            _harvest(txt)
            if not rel.startswith("scripts/training/"):
                texts.append(txt)

    # Also harvest any manifest in plans/manifests/ referenced by those texts
    joined_texts = "\n".join(texts)
    manifests_dir = root / "plans" / "manifests"
    if manifests_dir.is_dir():
        for mp in manifests_dir.rglob("*"):
            if not mp.is_file() or mp.stat().st_size > 5_000_000:
                continue
            if mp.name in joined_texts:
                _harvest(mp.read_text(encoding="utf-8", errors="ignore"))

    return protected_paths, protected_names


def _bucket_for(rel: str) -> str:
    name = Path(rel).name.lower()
    if "_a30_" in name or "_a2" in name:
        return "a30"
    if "_n1_" in name:
        m = re.search(r"202610(\d{2})", name)
        if m and int(m.group(1)) <= 17:
            return "n1_oct15_17"
        return "n1_oct18_29"
    if any(tok in name for tok in ("_n3_", "_n4_", "_n5_", "_n6_")):
        return "n3_n6"
    return "other_cold"


def select_cold_candidates(root: Path) -> tuple[list[str], dict[str, int]]:
    tracked = _tracked_reports(root)
    protected_paths, protected_names = _collect_protected(root)
    selected: list[str] = []
    skipped = defaultdict(int)

    for rel in sorted(tracked):
        if not rel.startswith("reports/"):
            continue
        if rel.startswith(BUNDLE_DIR_REL + "/") or rel.startswith("reports/legacy/"):
            skipped["protected_dir"] += 1
            continue
        if "/by-month/" in rel:
            skipped["by_month"] += 1
            continue
        name = Path(rel).name
        low = name.lower()
        if rel.endswith(".gz"):
            skipped["already_gz"] += 1
            continue
        if Path(rel).suffix.lower() not in ALLOWED_SUFFIXES:
            skipped["non_text_suffix"] += 1
            continue
        if name.startswith("_gate_"):
            skipped["gate_log"] += 1
            continue
        if "v8" in low or "202612" in low:
            skipped["recent_or_v8"] += 1
            continue
        if rel in protected_paths or name in protected_names:
            skipped["referenced"] += 1
            continue
        in_archive_legacy = rel.startswith("reports/archive/legacy_n1_n30/")
        in_root = rel.count("/") == 1
        if not (in_archive_legacy or in_root):
            skipped["other_subdir"] += 1
            continue
        if not (root / rel).is_file():
            skipped["missing_on_disk"] += 1
            continue
        selected.append(rel)

    return selected, dict(skipped)


def _partition_buckets(root: Path, candidates: list[str]) -> list[tuple[str, list[str]]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for rel in candidates:
        grouped[_bucket_for(rel)].append(rel)

    parts: list[tuple[str, list[str]]] = []
    for bucket in sorted(grouped):
        files = sorted(grouped[bucket])
        cur: list[str] = []
        cur_bytes = 0
        part_idx = 1
        for rel in files:
            sz = (root / rel).stat().st_size
            if cur and cur_bytes + sz > MAX_BUCKET_RAW_BYTES:
                parts.append((f"{bucket}_part{part_idx:02d}", cur))
                part_idx += 1
                cur = []
                cur_bytes = 0
            cur.append(rel)
            cur_bytes += sz
        if cur:
            label = f"{bucket}_part{part_idx:02d}" if part_idx > 1 else bucket
            parts.append((label, cur))
    return parts


def _write_deterministic_bundle(
    root: Path,
    bundle_path: Path,
    rel_paths: list[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Write a deterministic gzip tar bundle and return `(entries, raw_total, gz_bytes)`."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    raw_expected: dict[str, tuple[str, int, str]] = {}
    raw_total = 0

    with (
        open(bundle_path, "wb") as raw_fh,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf,
    ):
        for rel in sorted(rel_paths):
            data = (root / rel).read_bytes()
            raw_total += len(data)
            lf_data = data.replace(b"\r\n", b"\n")
            raw_expected[rel] = (_sha256(data), len(lf_data), _sha256(lf_data))
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))

    blob = bundle_path.read_bytes()
    if not blob.startswith(b"\x1f\x8b"):
        raise RuntimeError(f"bundle missing gzip magic: {bundle_path}")

    # Round-trip verify every single member before any original file is removed.
    seen: set[str] = set()
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            payload = extracted.read()
            exp_raw_sha, _exp_lf_len, _exp_lf_sha = raw_expected[member.name]
            if _sha256(payload) != exp_raw_sha:
                raise RuntimeError(f"round-trip hash mismatch for {member.name} in {bundle_path}")
            seen.add(member.name)
    if seen != set(raw_expected):
        missing = sorted(set(raw_expected) - seen)
        raise RuntimeError(f"missing members after round-trip in {bundle_path}: {missing[:5]}")

    bundle_rel = bundle_path.relative_to(root).as_posix()
    entries = [
        {
            "original_path": rel,
            "bundle": bundle_rel,
            "raw_bytes": int((root / rel).stat().st_size),
            "raw_sha256": raw_expected[rel][0],
            "lf_bytes": raw_expected[rel][1],
            "lf_sha256": raw_expected[rel][2],
        }
        for rel in sorted(rel_paths)
    ]
    return entries, raw_total, len(blob)


def cmd_archive(root: Path, *, apply: bool) -> int:
    candidates, skipped = select_cold_candidates(root)
    total_raw = sum((root / rel).stat().st_size for rel in candidates)
    parts = _partition_buckets(root, candidates)
    print(
        json.dumps(
            {
                "mode": "apply" if apply else "dry_run",
                "candidates": len(candidates),
                "raw_mb": round(total_raw / 1e6, 2),
                "bundles_planned": [{"name": name, "files": len(files)} for name, files in parts],
                "skipped": skipped,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not apply:
        return 0
    if not candidates:
        print("No cold candidates to archive.")
        return 0

    bundle_dir = root / BUNDLE_DIR_REL
    bundles_meta: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []
    orig_total = 0
    comp_total = 0

    for label, files in parts:
        bundle_path = bundle_dir / f"cold_{label}.tar.gz"
        entries, raw_bytes, gz_bytes = _write_deterministic_bundle(root, bundle_path, files)
        b_sha = _sha256(bundle_path.read_bytes())
        bundles_meta.append(
            {
                "path": bundle_path.relative_to(root).as_posix(),
                "bytes": gz_bytes,
                "raw_bytes": raw_bytes,
                "sha256": b_sha,
                "member_count": len(entries),
            }
        )
        all_entries.extend(entries)
        orig_total += raw_bytes
        comp_total += gz_bytes

    manifest = {
        "schema": ARCHIVE_SCHEMA,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "file_count": len(all_entries),
            "bundle_count": len(bundles_meta),
            "original_bytes": orig_total,
            "compressed_bytes": comp_total,
            "compression_ratio": round(comp_total / max(1, orig_total), 4),
        },
        "bundles": bundles_meta,
        "entries": sorted(all_entries, key=lambda item: item["original_path"]),
    }
    manifest_path = root / MANIFEST_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # Remove verified loose originals only after manifest is safely written.
    for entry in all_entries:
        orig_file = root / entry["original_path"]
        if orig_file.is_file():
            orig_file.unlink()

    print(
        json.dumps(
            {"archived": True, "manifest": MANIFEST_REL, "summary": manifest["summary"]},
            ensure_ascii=False,
        )
    )
    return 0


def cmd_verify(root: Path) -> int:
    manifest_path = root / MANIFEST_REL
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_bundle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in manifest["entries"]:
        by_bundle[entry["bundle"]].append(entry)
        loose = root / entry["original_path"]
        if loose.exists():
            raise RuntimeError(f"archived file still exists loose: {entry['original_path']}")

    for bmeta in manifest["bundles"]:
        bp = root / bmeta["path"]
        blob = bp.read_bytes()
        if not blob.startswith(b"\x1f\x8b"):
            raise RuntimeError(f"bundle missing gzip magic: {bmeta['path']}")
        if _sha256(blob) != bmeta["sha256"]:
            raise RuntimeError(f"bundle sha256 mismatch: {bmeta['path']}")
        exp_map = {e["original_path"]: e for e in by_bundle[bmeta["path"]]}
        seen: set[str] = set()
        with tarfile.open(bp, mode="r:gz") as tf:
            for member in tf.getmembers():
                ext = tf.extractfile(member)
                if ext is None:
                    continue
                payload = ext.read()
                exp = exp_map[member.name]
                if _sha256(payload) != exp["raw_sha256"]:
                    raise RuntimeError(f"member raw_sha256 mismatch: {member.name}")
                seen.add(member.name)
        if seen != set(exp_map):
            raise RuntimeError(f"bundle member mismatch: {bmeta['path']}")

    print(json.dumps({"verified": True, "summary": manifest["summary"]}, ensure_ascii=False))
    return 0


def cmd_extract(root: Path, rel_path: str, out_dir: Path | None) -> int:
    manifest = json.loads((root / MANIFEST_REL).read_text(encoding="utf-8"))
    norm = rel_path.replace("\\", "/")
    match = next((e for e in manifest["entries"] if e["original_path"] == norm), None)
    if match is None:
        print(f"not found in cold archive manifest: {norm}", file=sys.stderr)
        return 1
    bp = root / match["bundle"]
    with tarfile.open(bp, mode="r:gz") as tf:
        ext = tf.extractfile(norm)
        if ext is None:
            print(f"member missing in bundle {match['bundle']}: {norm}", file=sys.stderr)
            return 1
        data = ext.read()
    target = (out_dir / Path(norm).name) if out_dir is not None else (root / norm)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(f"extracted {norm} -> {target.as_posix()} ({len(data)} bytes)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--apply", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--extract", metavar="REL_PATH")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.dry_run:
        return cmd_archive(PROJECT_ROOT, apply=False)
    if args.apply:
        return cmd_archive(PROJECT_ROOT, apply=True)
    if args.verify:
        return cmd_verify(PROJECT_ROOT)
    return cmd_extract(PROJECT_ROOT, str(args.extract), args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
