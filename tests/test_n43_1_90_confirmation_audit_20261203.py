"""Contract & report integrity audit for N43.1.90 (3-seed x 2-subject confirmation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.training.run_n43_1_90_multiseed_confirmation_20261203 import (
    CONTRACT_PATH,
    REPORT_PATH,
    canonical_criteria_sha256,
)


def test_n43_1_90_frozen_contract_and_confirmation_report() -> None:
    assert CONTRACT_PATH.is_file(), f"Missing frozen contract: {CONTRACT_PATH}"
    assert REPORT_PATH.is_file(), f"Missing confirmation report: {REPORT_PATH}"

    contract: dict[str, Any] = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    report: dict[str, Any] = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    recomputed_sha = canonical_criteria_sha256(contract["criteria"])
    assert contract["criteria_sha256"] == recomputed_sha
    assert report["criteria_sha256"] == recomputed_sha

    assert report["status"] == "confirm_positive"
    assert report["check_final_reads"] == 0
    assert report["burned_seeds"] == [20264304, 20264305, 20264306]
    assert report["prior_burned_engineering_failure_seeds"] == [20264301, 20264302, 20264303]
    assert report["subjects_per_seed"] == 2
    assert report["passed_runs"] == 6
    assert report["total_runs"] == 6
    assert report["zero_kl_check"]["passed"] is True

    for rel_path in contract["criteria"]["gates"]["zero_kl_div_files"]:
        counts = report["zero_kl_check"]["counts"][rel_path]
        assert counts["F.kl_div"] == 0
        assert counts["teacher_probs"] == 0
        src = Path(rel_path).read_text(encoding="utf-8")
        assert "F.kl_div" not in src
        assert "teacher_probs" not in src

    runs = report["runs"]
    assert len(runs) == 6
    seen_pairs: set[tuple[int, str]] = set()
    for rec in runs:
        seen_pairs.add((int(rec["confirm_seed"]), str(rec["subject"])))
        assert rec["passed"] is True
        for gate_name, gate_ok in rec["gates"].items():
            assert gate_ok is True, f"Failed gate {gate_name} on {rec['subject_id']}"
        m = rec["metrics"]
        assert m["index_shifts_detected"] == 24
        assert m["post_adapt_basic_acc"] >= 0.95
        assert m["online_replay_ret_drop"] <= 0.02
        assert m["sleep_ret_drop"] <= 0.02
        assert m["value_ece"] <= 0.08
        assert m["value_brier"] <= 0.15
        assert m["value_net_utility"] >= 0.05
        assert m["preempt_cutoff_ms"] < 1.0
        assert m["g1_basic_ret_drop"] <= 0.02
        assert m["g2_basic_ret_drop"] <= 0.02
        assert m["units_g1_g2_rev"] == [8, 16, 8]
        assert m["h0_residual_norm"] > 1.0
        assert m["drift_steady12_p95_ms"] < 5.0
        assert m["desk_full_survival"] == 1.0
        assert m["desk_full_survival"] - m["desk_slow_survival"] >= 0.30
        assert m["desk_full_fp"] == 0.0
        assert m["os_full_survival"] == 1.0
        assert m["os_full_survival"] - m["os_slow_survival"] >= 0.30
        assert m["os_full_fp"] == 0.0
        assert m["rpo_zero_verified"] is True

    assert len(seen_pairs) == 6
