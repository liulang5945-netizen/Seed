"""Verification contract for compressed cold report bundles (2026-12-25)."""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO / "plans" / "reference" / "REPORTS_COLD_ARCHIVE_20261225.json"
BUNDLE_PREFIX = "reports/archive/cold_bundles_20261225/"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_reports_cold_archive_bundles_are_valid_gzip_and_complete() -> None:
    assert MANIFEST_PATH.is_file(), f"missing manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema"] == "taiji-reports-cold-archive-v1"
    bundles = manifest["bundles"]
    entries = manifest["entries"]
    assert len(bundles) >= 1
    assert len(entries) >= 100
    assert manifest["summary"]["file_count"] == len(entries)

    by_bundle: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        orig = str(entry["original_path"])
        bundle = str(entry["bundle"])
        assert bundle.startswith(BUNDLE_PREFIX)
        assert not (REPO / orig).exists(), f"archived file still exists loose: {orig}"
        by_bundle[bundle].append(entry)

    for bmeta in bundles:
        rel_bundle = str(bmeta["path"])
        bp = REPO / rel_bundle
        assert bp.is_file(), f"missing bundle: {rel_bundle}"
        blob = bp.read_bytes()
        assert blob.startswith(b"\x1f\x8b"), f"bundle is not gzip: {rel_bundle}"
        assert _sha256(blob) == bmeta["sha256"], f"bundle sha256 mismatch: {rel_bundle}"

        expected_entries = sorted(by_bundle[rel_bundle], key=lambda item: item["original_path"])
        expected_names = [e["original_path"] for e in expected_entries]
        with tarfile.open(bp, mode="r:gz") as tf:
            names = sorted(m.name for m in tf.getmembers() if m.isfile())
            assert names == expected_names, f"member list mismatch in {rel_bundle}"
            # Verify first, middle, and last member hashes for fast CI runtime.
            sample_indices = sorted({0, len(expected_entries) // 2, len(expected_entries) - 1})
            for idx in sample_indices:
                entry = expected_entries[idx]
                ext = tf.extractfile(entry["original_path"])
                assert ext is not None
                payload = ext.read()
                assert _sha256(payload) == entry["raw_sha256"]
                lf_payload = payload.replace(b"\r\n", b"\n")
                assert len(lf_payload) == entry["lf_bytes"]
                assert _sha256(lf_payload) == entry["lf_sha256"]
