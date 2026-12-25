"""Build the v11 2B-token clean long-training corpus for Taiji V8 local CPU scaling.

Design lessons encoded from the L4 v10 vs Route A A/B audit (2026-12-18):
- Drops deprecated/overlapping legacy sources (`p3b_*`, `simple_zh`) and toxic template
  arithmetic (`route_a` `arith_logic`), preventing template-name memorization.
- Elevates verified clean open-source code (`open_clean_code.jsonl` + `gemini_authored_code_zh.jsonl`)
  to 8% (160M tokens on a 2B build) while preserving v10's natural `chat_zh`, `chat_en`,
  `en_clean`, and `agent_en` distributions.
- Performs global exact + 120-char prefix deduplication across all buckets and
  decontaminates against v11 val PLUS all frozen benchmark rulers (`val_v10`, `val_v9_clean`,
  `val_v7_1_clean`).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.training.build_v8_curriculum_zh_bin import EOS_BYTE
from scripts.training.build_v9_curriculum_zh_bin import (
    EVAL_PROMPT_MARKERS,
    _exact_key,
    _prefix_key,
)
from scripts.training.build_v10_curriculum_zh_bin import (
    _build_train_bin,
    _build_val_bin,
    _new_stats,
)
from scripts.training.v10_corpus_plan import (
    DEFAULT_MAX_CHARS,
    DEFAULT_NEAR_DUP_PREFIX_CHARS,
    DEFAULT_VAL_TOKENS,
    BucketSpec,
    SourceSpec,
    ValSpec,
)

V11_SCHEMA = "taiji-v11-long-zh"
DEFAULT_V11_TARGET_TOKENS = 2_000_000_000

FROZEN_VAL_BINS: tuple[str, ...] = (
    "data/colab_l4_bundle_v10/val_v10_curriculum_zh.bin",
    "data/colab_l4_bundle_v10/val_v9_clean_curriculum_zh.bin",
    "data/colab_l4_bundle_v10/val_v7_1_clean.bin",
)

V11_TRAIN_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        "zh_ultrafine",
        0.45,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/train.jsonl", profile="web"),),
    ),
    BucketSpec(
        "chat_zh",
        0.16,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/train.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="zh",
            ),
            SourceSpec(
                "data/taiji_curated_v1_clean/mixed/train.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="zh",
            ),
        ),
    ),
    BucketSpec(
        "en_clean",
        0.12,
        (SourceSpec("data/clean_ultrafineweb/en_v2/train.jsonl", profile="web_en"),),
    ),
    BucketSpec(
        "agent_en",
        0.08,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/agent/train.jsonl",
                adapter="agent",
                profile="agent",
            ),
        ),
    ),
    BucketSpec(
        "clean_code",
        0.07,
        (
            SourceSpec("data/v8_route_a_mix/gemini_authored_code_zh.jsonl", profile="code"),
            SourceSpec("data/v8_route_a_mix/open_clean_code.jsonl", profile="code"),
        ),
    ),
    BucketSpec(
        "chat_en",
        0.07,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/en/train.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="en",
            ),
            SourceSpec(
                "data/taiji_curated_v1_clean/mixed/train.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="en",
            ),
        ),
    ),
    BucketSpec("synthetic_cognitive", 0.03, synthetic=True),
    BucketSpec(
        "curated_prose_zh",
        0.02,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/train.jsonl",
                profile="synthetic_text",
                require_kind=("prose",),
            ),
        ),
    ),
)

V11_VAL_SOURCES: tuple[ValSpec, ...] = (
    ValSpec(
        "val_web_zh",
        0.38,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/val.jsonl", profile="web"),),
    ),
    ValSpec(
        "val_chat_zh",
        0.18,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/val.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="zh",
            ),
            SourceSpec(
                "data/taiji_curated_v1_clean/mixed/val.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="zh",
            ),
        ),
    ),
    ValSpec(
        "val_en",
        0.14,
        (SourceSpec("data/clean_ultrafineweb/en_v2/val.jsonl", profile="web_en"),),
    ),
    ValSpec(
        "val_agent",
        0.12,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/agent/val.jsonl",
                adapter="agent",
                profile="agent",
            ),
        ),
        subsample_every=20,
    ),
    ValSpec(
        "val_chat_en",
        0.12,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/en/val.jsonl",
                adapter="chat",
                profile="chat",
                require_kind=("chat",),
                script_filter="en",
            ),
        ),
    ),
    ValSpec(
        "val_prose_zh",
        0.06,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/val.jsonl",
                profile="synthetic_text",
                require_kind=("prose",),
            ),
        ),
        subsample_every=10,
    ),
)


def _ingest_frozen_val_bins(
    *,
    root: Path,
    val_digests: set[int],
    val_prefixes: set[int],
    near_dup_prefix_chars: int,
) -> dict[str, int]:
    """Add exact and prefix digests of all frozen val_*.bin rulers into decontamination sets."""
    added_docs: dict[str, int] = {}
    for rel in FROZEN_VAL_BINS:
        path = root / rel
        if not path.is_file():
            continue
        arr = np.fromfile(path, dtype=np.uint16)
        eos_positions = np.flatnonzero(arr == EOS_BYTE)
        start = 0
        count = 0
        for pos in eos_positions:
            end = int(pos)
            if end > start:
                doc_bytes = arr[start:end].astype(np.uint8).tobytes()
                txt = doc_bytes.decode("utf-8", errors="ignore")
                if txt:
                    val_digests.add(_exact_key(doc_bytes))
                    pk = _prefix_key(txt, near_dup_prefix_chars)
                    if pk:
                        val_prefixes.add(pk)
                    count += 1
            start = end + 1
        added_docs[rel] = count
    return added_docs


def build_v11_long_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = DEFAULT_V11_TARGET_TOKENS,
    val_tokens: int = DEFAULT_VAL_TOKENS,
    seed: int = 202612181,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
    buckets: tuple[BucketSpec, ...] = V11_TRAIN_BUCKETS,
    val_specs: tuple[ValSpec, ...] = V11_VAL_SOURCES,
    force: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v11_long_zh.bin"
    val_bin = out_dir / "val_v11_long_zh.bin"
    val_synth_jsonl = out_dir / "val_v11_copy_recall.jsonl"
    meta_path = out_dir / "v11_long_meta.json"
    existing = [path for path in (train_bin, val_bin, meta_path) if path.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing v11 files without --force: {existing}"
        )

    stats = _new_stats()
    val_digests, val_prefixes, val_stats = _build_val_bin(
        root=root,
        val_bin=val_bin,
        val_synth_jsonl=val_synth_jsonl,
        val_tokens=int(val_tokens),
        seed=int(seed),
        max_chars=int(max_chars),
        near_dup_prefix_chars=int(near_dup_prefix_chars),
        val_specs=val_specs,
        stats=stats,
    )
    frozen_val_docs = _ingest_frozen_val_bins(
        root=root,
        val_digests=val_digests,
        val_prefixes=val_prefixes,
        near_dup_prefix_chars=int(near_dup_prefix_chars),
    )
    print(
        f"[v11] val built ({val_stats['val_tokens']:,} tokens); "
        f"frozen val rulers ingested={frozen_val_docs}; "
        f"starting {target_tokens:,}-token train build...",
        flush=True,
    )
    train_stats = _build_train_bin(
        root=root,
        train_bin=train_bin,
        target_tokens=int(target_tokens),
        seed=int(seed),
        max_chars=int(max_chars),
        near_dup_prefix_chars=int(near_dup_prefix_chars),
        buckets=buckets,
        val_digests=val_digests,
        val_prefixes=val_prefixes,
        stats=stats,
    )

    def _sum_counter(counter: Counter) -> int:
        return int(sum(counter.values()))

    dedup_by_bucket = {}
    for tag in train_stats["train_written_tokens"]:
        dedup_by_bucket[tag] = {
            "exact_dup_docs": int(stats["dedup_exact_docs"].get(tag, 0)),
            "exact_dup_tokens": int(stats["dedup_exact_tokens"].get(tag, 0)),
            "near_dup_docs": int(stats["dedup_near_docs"].get(tag, 0)),
            "near_dup_tokens": int(stats["dedup_near_tokens"].get(tag, 0)),
            "val_overlap_docs": int(stats["val_overlap_docs"].get(tag, 0)),
            "val_overlap_tokens": int(stats["val_overlap_tokens"].get(tag, 0)),
        }

    meta = {
        "schema": V11_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "val_shuffled": True,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_synth_jsonl": str(val_synth_jsonl),
        "frozen_val_rulers_decontaminated": frozen_val_docs,
        "train_tokens": int(train_stats["train_tokens"]),
        "val_tokens": int(val_stats["val_tokens"]),
        "target_tokens": int(target_tokens),
        "target_val_tokens": int(val_tokens),
        "max_chars": int(max_chars),
        "near_dup_prefix_chars": int(near_dup_prefix_chars),
        "eval_prompt_markers": list(EVAL_PROMPT_MARKERS),
        "bucket_weights": {bucket.tag: bucket.weight for bucket in buckets},
        "bucket_sources": {
            bucket.tag: [
                {
                    "file": source.rel_path,
                    "adapter": source.adapter,
                    "profile": source.profile,
                    "require_kind": list(source.require_kind) if source.require_kind else None,
                    "script_filter": source.script_filter,
                }
                for source in bucket.sources
            ]
            for bucket in buckets
        },
        "train_quotas": train_stats["train_quotas"],
        "train_final_targets": train_stats["train_final_targets"],
        "train_written_tokens": train_stats["train_written_tokens"],
        "train_docs": train_stats["train_docs"],
        "train_tokens_by_file": train_stats["train_tokens_by_file"],
        "train_docs_by_file": train_stats["train_docs_by_file"],
        "train_tokens_by_kind": train_stats["train_tokens_by_kind"],
        "train_redistributed_tokens": train_stats["train_redistributed_tokens"],
        "train_exhausted_buckets": train_stats["train_exhausted_buckets"],
        "train_shortfall_tokens": train_stats["train_shortfall_tokens"],
        "val_written_tokens": val_stats["val_written_tokens"],
        "val_docs": val_stats["val_docs"],
        "dedup": {
            "exact_duplicate_docs_skipped": _sum_counter(stats["dedup_exact_docs"]),
            "exact_duplicate_tokens_skipped": _sum_counter(stats["dedup_exact_tokens"]),
            "near_duplicate_docs_skipped": _sum_counter(stats["dedup_near_docs"]),
            "near_duplicate_tokens_skipped": _sum_counter(stats["dedup_near_tokens"]),
            "val_overlap_docs_skipped": _sum_counter(stats["val_overlap_docs"]),
            "val_overlap_tokens_skipped": _sum_counter(stats["val_overlap_tokens"]),
            "by_bucket": dedup_by_bucket,
        },
        "content_filter_rejected_docs": dict(stats["reject_docs"]),
        "bad_json_lines": int(stats["bad_json_lines"]),
    }
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the v11 2B-token clean long-training corpus for Taiji V8."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/v11_long_zh"))
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_V11_TARGET_TOKENS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--seed", type=int, default=202612181)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--near-dup-prefix-chars", type=int, default=DEFAULT_NEAR_DUP_PREFIX_CHARS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v11_long_bins(
        root=root,
        out_dir=root / args.out_dir if not args.out_dir.is_absolute() else args.out_dir,
        target_tokens=args.target_tokens,
        val_tokens=args.val_tokens,
        seed=args.seed,
        max_chars=args.max_chars,
        near_dup_prefix_chars=args.near_dup_prefix_chars,
        force=args.force,
    )
    print(
        json.dumps(
            {
                "train_bin": meta["train_bin"],
                "train_tokens": meta["train_tokens"],
                "val_tokens": meta["val_tokens"],
                "train_written_tokens": meta["train_written_tokens"],
                "train_exhausted_buckets": meta["train_exhausted_buckets"],
                "dedup_val_overlap_docs": meta["dedup"]["val_overlap_docs_skipped"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
