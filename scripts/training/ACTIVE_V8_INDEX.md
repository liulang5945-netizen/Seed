# Active V8 Training, Corpus & Audit Entrypoints

This directory holds active Taiji V8 / V11 / V12 entrypoints alongside legacy scripts that remain pinned by contract tests, CI workflows, or active manifests. Strictly unreferenced historical scripts live under `scripts/archive/training_cold_20261225/` (see `MANIFEST.json` there), and earlier generations are archived under `scripts/archive/`.

## Core V8 Training & Evaluation

- `train_v8_stage1.py` — Main Taiji V8 Stage-1 training loop (supports `--r2-protocol`, BF16 guarded by `torch.cuda.is_bf16_supported()`, TF32, checkpoint resume, growth controller, and twin lifecycle).
- `eval_v8_capability_suite.py` — Full V8 capability scorecard (frozen benchmark rulers, context BPB, in-context copy gain, domain BPB, evidence retrieval, world prediction, and generation probes).
- `verify_v8_experience_loop.py` — End-to-end verification of `ExperienceLedger`, `V8SubjectSession`, `V8ShadowConsolidator`, and `V8LivingController`.

## Corpus Construction & Data Toolchain

- `build_v12_1_balanced_zh_bin.py` — Rebalanced 2.0B-token `v12.1` corpus builder with frozen-ruler decontamination.
- `build_v12_high_quality_zh_bin.py` — High-quality 1.5B-token `v12` corpus builder.
- `fetch_v12_high_quality_supplement.py` — Supplement fetcher for high-quality modern Chinese, math reasoning, and edu documents.
- `build_v11_long_zh_bin.py` — 2.0B-token `v11` clean long-training corpus builder.
- `build_v8_route_a_distill_bin.py` — Route A clean distillation/code corpus builder.
- `fetch_v8_route_a_clean_code.py` — Apache-2.0 / MIT clean code & Chinese explanation fetcher.
- `generate_v8_route_a_teacher_jsonl.py` — Teacher JSONL generator helper for Route A.

## Maintenance, Archival & CI Audits

- `archive_cold_reports.py` — Deterministic `.tar.gz` cold report bundler with SHA-256 round-trip verification (`--dry-run` / `--apply` / `--verify` / `--extract`).
- `audit_frozen_marker_formatter_conflict.py` — Guards J12 frozen markers against formatter drift (including `run_taiji_unified_entry_evidence.py`, which MUST stay excluded in `pyproject.toml`).
- `audit_taiji_ledger_cited_reports_are_tracked.py` — Verifies ledger-cited `reports/*.json` references (`n5_38`).
- `audit_taiji_tracked_report_line_endings.py` — Enforces LF line endings on tracked text files under `reports/` while skipping gzip binary containers (`n6_10`).

## Why Legacy Scripts Remain Here

Approximately 1,090 scripts in `scripts/training/` are still imported or referenced directly (or transitively) by `tests/`, `.github/workflows/`, `plans/active/`, or test-pinned `plans/manifests/`. Leaving them in place preserves full regression coverage without breaking frozen contract hashes.
