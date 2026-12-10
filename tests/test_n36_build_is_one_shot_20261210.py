"""The N36 bundle build is one-shot: a second build must refuse, not corrupt.

Regression for the 2026-12-10 QA finding: re-running ``taiji_n36_takeover.py build``
against an existing bundle appended an extra session to the old chain and then died
with ``IndexError`` in the claim table (``long_run_trained_subject``), leaving a
half-updated bundle behind and no clear message.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from taiji.bounded_delivery_runtime import build_delivery_bundle

REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "scripts" / "taiji_n36_takeover.py"


def _existing_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text('{"schema": "already-built"}\n', encoding="utf-8")
    return bundle


def test_second_build_refuses_and_leaves_the_bundle_untouched(tmp_path: Path) -> None:
    bundle = _existing_bundle(tmp_path)
    before = (bundle / "manifest.json").read_bytes()

    with pytest.raises(FileExistsError, match="already initialized"):
        build_delivery_bundle(bundle)

    assert (bundle / "manifest.json").read_bytes() == before
    assert sorted(path.name for path in bundle.iterdir()) == ["manifest.json"]


def test_cli_reports_the_refusal_as_data_not_a_traceback(tmp_path: Path) -> None:
    bundle = _existing_bundle(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(CLI), "build", "--bundle-dir", str(bundle), "--seed", "6801"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status"] == "error"
    assert "already initialized" in payload["reason"]
