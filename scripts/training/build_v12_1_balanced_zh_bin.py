"""Build the v12.1 2.0B-token rebalanced Chinese corpus for Taiji V8 long continuation.

Design lessons encoded from the v12 404.8k-step post-L4 annealing audit (2026-12-23):
- Preserves 100% of the 4 high-quality v12 supplement pools (`zh_wiki_knowledge`,
  `zh_edu_textbook`, `zh_math_logic`, `zh_clean_qa`) at 37% combined weight
  (740M tokens on a 2.0B build) while scaling total corpus size to 2.0B tokens.
- Rebalances `zh_ultrafine` (16% -> 19%), `chat_zh` (6% -> 10%), `agent_en`
  (5% -> 8%), `classical_prose_zh` (3% -> 5%), and `chat_en` (3% -> 4%) to recover
  drift on the older rulers (`val_v11`, `val_v10`, `val_v9_clean`, `agent_en_val`,
  `classical_prose_val`).
- Decontaminates globally against v12.1 val PLUS all five frozen benchmark rulers
  (`val_v12_hq_zh`, `val_v11_long_zh`, `val_v10_curriculum_zh`,
  `val_v9_clean_curriculum_zh`, `val_v7_1_clean`).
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

V12_1_SCHEMA = "taiji-v12-1-balanced-zh"
DEFAULT_V12_1_TARGET_TOKENS = 2_000_000_000

FROZEN_VAL_BINS: tuple[str, ...] = (
    "data/v12_hq_zh/val_v12_hq_zh.bin",
    "data/v11_long_zh/val_v11_long_zh.bin",
    "data/colab_l4_bundle_v10/val_v10_curriculum_zh.bin",
    "data/colab_l4_bundle_v10/val_v9_clean_curriculum_zh.bin",
    "data/colab_l4_bundle_v10/val_v7_1_clean.bin",
)

V12_1_TRAIN_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        "zh_wiki_knowledge",
        0.12,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_wiki_knowledge.jsonl", profile="generic"
            ),
        ),
    ),
    BucketSpec(
        "zh_edu_textbook",
        0.12,
        (SourceSpec("data/v12_high_quality_supplement/zh_edu_textbook.jsonl", profile="generic"),),
    ),
    BucketSpec(
        "zh_math_logic",
        0.07,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_math_logic_reasoning.jsonl",
                profile="generic",
            ),
        ),
    ),
    BucketSpec(
        "zh_clean_qa",
        0.06,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_clean_qa_commonsense.jsonl",
                profile="generic",
            ),
        ),
    ),
    BucketSpec(
        "zh_ultrafine",
        0.19,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/train.jsonl", profile="web"),),
    ),
    BucketSpec(
        "chat_zh",
        0.10,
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
        "en_clean",
        0.07,
        (SourceSpec("data/clean_ultrafineweb/en_v2/train.jsonl", profile="web_en"),),
    ),
    BucketSpec(
        "classical_prose_zh",
        0.05,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/train.jsonl",
                profile="synthetic_text",
                require_kind=("prose",),
            ),
        ),
    ),
    BucketSpec(
        "chat_en",
        0.04,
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
)

V12_1_VAL_SOURCES: tuple[ValSpec, ...] = (
    ValSpec(
        "val_wiki_zh",
        0.12,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_wiki_knowledge.jsonl", profile="generic"
            ),
        ),
        subsample_every=50,
    ),
    ValSpec(
        "val_edu_zh",
        0.12,
        (SourceSpec("data/v12_high_quality_supplement/zh_edu_textbook.jsonl", profile="generic"),),
        subsample_every=50,
    ),
    ValSpec(
        "val_math_logic",
        0.08,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_math_logic_reasoning.jsonl",
                profile="generic",
            ),
        ),
        subsample_every=50,
    ),
    ValSpec(
        "val_clean_qa",
        0.07,
        (
            SourceSpec(
                "data/v12_high_quality_supplement/zh_clean_qa_commonsense.jsonl",
                profile="generic",
            ),
        ),
        subsample_every=50,
    ),
    ValSpec(
        "val_web_zh",
        0.19,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/val.jsonl", profile="web"),),
    ),
    ValSpec(
        "val_chat_zh",
        0.12,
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
        "val_agent",
        0.09,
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
        "val_en",
        0.08,
        (SourceSpec("data/clean_ultrafineweb/en_v2/val.jsonl", profile="web_en"),),
    ),
    ValSpec(
        "val_chat_en",
        0.06,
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
        0.07,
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


def build_v12_1_balanced_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = DEFAULT_V12_1_TARGET_TOKENS,
    val_tokens: int = DEFAULT_VAL_TOKENS,
    seed: int = 202612232,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
    buckets: tuple[BucketSpec, ...] = V12_1_TRAIN_BUCKETS,
    val_specs: tuple[ValSpec, ...] = V12_1_VAL_SOURCES,
    force: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v12_1_balanced_zh.bin"
    val_bin = out_dir / "val_v12_1_balanced_zh.bin"
    val_synth_jsonl = out_dir / "val_v12_1_copy_recall.jsonl"
    meta_path = out_dir / "v12_1_balanced_meta.json"
    existing = [path for path in (train_bin, val_bin, meta_path) if path.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing v12.1 files without --force: {existing}"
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
        f"[v12.1] val built ({val_stats['val_tokens']:,} tokens); "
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
        "schema": V12_1_SCHEMA,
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
        description="Build the v12.1 2.0B-token rebalanced Chinese corpus for Taiji V8."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/v12_1_balanced_zh"))
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_V12_1_TARGET_TOKENS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--seed", type=int, default=202612232)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--near-dup-prefix-chars", type=int, default=DEFAULT_NEAR_DUP_PREFIX_CHARS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v12_1_balanced_bins(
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
                "train_shortfall_tokens": meta["train_shortfall_tokens"],
                "dedup_val_overlap_docs": meta["dedup"]["val_overlap_docs_skipped"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
