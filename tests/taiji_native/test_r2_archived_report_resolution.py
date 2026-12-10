"""Reads must fall back to ``reports/archive/**`` when a report was moved.

Regression for the 2026-12-10 QA finding: the 2026-12-04 triage commit archived
``reports/..._extension_v1_contract.json`` as "zero-reference" even though this
module builds its path from an f-string prefix and validates it at import time.
A developer machine that still holds the (untracked) v1.2/v1.3 budget revisions
therefore failed closed on import, which aborted collection of 19 test modules.
Reads now fall back to the archived copy; writes keep their canonical paths.
"""

from __future__ import annotations

from pathlib import Path

from scripts.training import taiji_r2_dialogue_continuation_extension as extension


def test_live_path_wins_when_present(tmp_path: Path, monkeypatch) -> None:
    live = tmp_path / "reports" / "contract.json"
    live.parent.mkdir()
    live.write_text("{}", encoding="utf-8")

    assert extension._resolve_report_read(live) == live


def test_moved_report_resolves_to_the_archive_copy(tmp_path: Path, monkeypatch) -> None:
    reports_root = tmp_path / "reports"
    archive = reports_root / "archive" / "legacy" / "by-month" / "2026-10"
    archive.mkdir(parents=True)

    moved = archive / "contract.json"
    moved.write_text('{"schema": "archived"}', encoding="utf-8")
    live = reports_root / "contract.json"
    monkeypatch.setattr(extension, "_ARCHIVE_REPORTS_DIR", reports_root / "archive")

    resolved = extension._resolve_report_read(live)
    assert resolved == moved
    assert extension._read_json(live) == {"schema": "archived"}


def test_unresolvable_report_keeps_the_canonical_path(tmp_path: Path, monkeypatch) -> None:
    reports_root = tmp_path / "reports"
    (reports_root / "archive").mkdir(parents=True)
    live = reports_root / "missing.json"
    monkeypatch.setattr(extension, "_ARCHIVE_REPORTS_DIR", reports_root / "archive")

    assert extension._resolve_report_read(live) == live
