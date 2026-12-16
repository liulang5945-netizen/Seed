"""Declarative source plan for the v10 curriculum build.

The plan merges historically overlapping corpora into single logical buckets (``web_zh``,
``dialogue_legacy``), adds the previously unconsumed chat/agent schemas via explicit adapters,
and gives every source a priority order and an adaptation profile.  Both the full-corpus dedup
manifest (:mod:`scripts.training.corpus_dedup_index`) and the bin builder
(:mod:`scripts.training.build_v10_curriculum_zh_bin`) consume this module, so supply accounting
and the actual bundle cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PLAN_SCHEMA = "taiji-v10-curriculum-zh"
DEFAULT_TARGET_TOKENS = 1_000_000_000
DEFAULT_VAL_TOKENS = 2_000_000
DEFAULT_MAX_CHARS = 6000
DEFAULT_NEAR_DUP_PREFIX_CHARS = 120

RAW_CORPUS_DIRS = (
    "clean_ultrafineweb",
    "taiji_curated_v1_clean",
    "simple_zh",
    "taiji_corpus_v7_1",
    "taiji_corpus_v7",
    "curriculum_v2",
    "curriculum_v1",
    "curriculum_v0",
    "conversation",
    "memory",
    "course",
    "consolidated",
)


@dataclass(frozen=True)
class SourceSpec:
    """One physical JSONL file plus how its records should be adapted/filtered."""

    rel_path: str
    adapter: str = "plain"  # plain | chat | agent
    profile: str = "generic"  # generic | web | synthetic_text | chat | agent | code
    require_kind: tuple[str, ...] | None = None
    script_filter: str | None = None  # None | "zh" (non-English) | "en"


@dataclass(frozen=True)
class BucketSpec:
    tag: str
    weight: float
    sources: tuple[SourceSpec, ...] = ()
    synthetic: bool = False


@dataclass(frozen=True)
class ValSpec:
    tag: str
    weight: float
    sources: tuple[SourceSpec, ...]
    subsample_every: int = 1


# Overlap-aware merge order matters: earlier sources win duplicate attribution.
TRAIN_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        "zh_ultrafine",
        0.34,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/train.jsonl", profile="web"),),
    ),
    BucketSpec(
        "zh_knowledge",
        0.17,
        (
            SourceSpec("data/taiji_corpus_v7_1/zh_knowledge_train.jsonl", profile="web"),
            SourceSpec("data/taiji_corpus_v7/zh_knowledge_train.jsonl", profile="web"),
        ),
    ),
    BucketSpec(
        "dialogue_legacy",
        0.135,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/zh/train.jsonl",
                profile="synthetic_text",
                require_kind=("prose",),
            ),
            SourceSpec("data/simple_zh/dialogue_extended_clean.jsonl", profile="synthetic_text"),
            SourceSpec("data/simple_zh/shared_core.jsonl", profile="synthetic_text"),
            SourceSpec("data/simple_zh/simple_zh_texts.jsonl", profile="synthetic_text"),
            SourceSpec("data/p3b_dialogue_subset.jsonl", profile="synthetic_text"),
            SourceSpec("data/p3b_dialogue_fresh.jsonl", profile="synthetic_text"),
            SourceSpec("data/p3b_all_fresh.jsonl", profile="synthetic_text"),
        ),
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
    BucketSpec(
        "en_clean",
        0.08,
        (SourceSpec("data/clean_ultrafineweb/en_v2/train.jsonl", profile="web_en"),),
    ),
    BucketSpec(
        "agent_en",
        0.04,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/agent/train.jsonl", adapter="agent", profile="agent"
            ),
        ),
    ),
    BucketSpec(
        "code",
        0.015,
        (
            SourceSpec("data/taiji_corpus_v7_1/zh_code_train.jsonl", profile="code"),
            SourceSpec(
                "data/taiji_corpus_v7/zh_reasoning_code_train.jsonl",
                profile="code",
                require_kind=("code",),
            ),
        ),
    ),
    BucketSpec("synthetic_cognitive", 0.06, synthetic=True),
    BucketSpec(
        "curriculum_core",
        0.02,
        (
            SourceSpec("data/curriculum_v2/train.jsonl"),
            SourceSpec("data/curriculum_v2/classics.jsonl"),
            SourceSpec("data/taiji_corpus_v7/authored_core_zh.jsonl"),
        ),
    ),
)

VAL_SOURCES: tuple[ValSpec, ...] = (
    ValSpec(
        "val_web_zh",
        0.22,
        (SourceSpec("data/clean_ultrafineweb/zh_v2/val.jsonl", profile="web"),),
    ),
    ValSpec(
        "val_knowledge",
        0.12,
        (SourceSpec("data/taiji_corpus_v7_1/zh_knowledge_val.jsonl", profile="web"),),
    ),
    ValSpec(
        "val_dialogue",
        0.08,
        (SourceSpec("data/simple_zh/dialogue_extended_clean.jsonl", profile="synthetic_text"),),
        subsample_every=50,
    ),
    ValSpec(
        "val_shared_core",
        0.06,
        (SourceSpec("data/simple_zh/shared_core.jsonl", profile="synthetic_text"),),
        subsample_every=50,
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
        "val_chat_en",
        0.10,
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
        "val_agent",
        0.10,
        (
            SourceSpec(
                "data/taiji_curated_v1_clean/agent/val.jsonl", adapter="agent", profile="agent"
            ),
        ),
        subsample_every=20,
    ),
    ValSpec(
        "val_en",
        0.10,
        (SourceSpec("data/clean_ultrafineweb/en_v2/val.jsonl", profile="web_en"),),
    ),
    ValSpec(
        "val_code",
        0.05,
        (SourceSpec("data/taiji_corpus_v7_1/zh_code_val.jsonl", profile="code"),),
    ),
    ValSpec(
        "val_core",
        0.05,
        (SourceSpec("data/curriculum_v2/val.jsonl", profile="generic"),),
    ),
)


def plan_source_specs() -> tuple[tuple[str, SourceSpec], ...]:
    """Return ``(bucket_tag, spec)`` pairs in priority order (val first, then train)."""
    ordered: list[tuple[str, SourceSpec]] = []
    for val in VAL_SOURCES:
        ordered.extend((val.tag, spec) for spec in val.sources)
    for bucket in TRAIN_BUCKETS:
        ordered.extend((bucket.tag, spec) for spec in bucket.sources)
    return tuple(ordered)


def discover_raw_files(root: Path) -> list[Path]:
    """All raw corpus JSONL files under the audited source dirs plus the data-root ``p3b*`` files."""
    data_root = root / "data"
    files: list[Path] = []
    for name in RAW_CORPUS_DIRS:
        base = data_root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*.jsonl"):
            if path.is_file() and path.stat().st_size > 0:
                files.append(path)
    for path in data_root.glob("p3b*.jsonl"):
        if path.is_file() and path.stat().st_size > 0:
            files.append(path)
    return sorted(set(files), key=lambda p: (-p.stat().st_size, str(p)))


def extra_source_specs(root: Path) -> tuple[SourceSpec, ...]:
    """Files discovered by the full-corpus scan that the v10 plan does not consume."""
    planned = {spec.rel_path for _, spec in plan_source_specs()}
    extras: list[SourceSpec] = []
    for path in discover_raw_files(root):
        rel = path.relative_to(root).as_posix()
        if rel not in planned:
            extras.append(SourceSpec(rel))
    return tuple(extras)
