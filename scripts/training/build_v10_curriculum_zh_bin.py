"""Build the v10 curriculum bins: full-corpus dedup, chat/agent adapters, structured splits.

Changes versus :mod:`scripts.training.build_v9_curriculum_zh_bin`:

- Sources are declared in :mod:`scripts.training.v10_corpus_plan` and consumed through
  :mod:`scripts.training.corpus_text_adapters`, so ``messages`` chat rows and agent
  trajectories are no longer silently skipped.
- Dedup is one global exact + prefix pass over *every* emitted chunk of every bucket (and
  against the whole validation set), with overlap-heavy legacy corpora merged into single
  buckets instead of being counted as independent supply.
- Agent documents drop the duplicated system prompt, filter test-log tool output, strip
  line-number gutters, and truncate tool output at line boundaries; chat transcripts drop
  system/tool turns.  Long documents are split at turn/paragraph/sentence (and code-fence)
  boundaries by :func:`split_structured_text`, never hard-cut at 6000 chars.
- Filters are profile-scoped: web promo/book/chapter/HTML rules no longer reject legitimate
  chat or code documents.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.training.build_v8_curriculum_zh_bin import (
    EOS_BYTE,
    generate_synthetic_cognitive_doc,
)
from scripts.training.build_v9_curriculum_zh_bin import (
    _BOOK_META_FIELDS,
    _CHAPTER_HEADING_RE,
    _COUNTING_START_PREFIXES,
    _EXTERNAL_PERSONA_PATTERNS,
    _HTML_NOISE_PATTERNS,
    _PROMO_RE,
    _TEACHER_COLON_RE,
    EVAL_PROMPT_MARKERS,
    _encode_doc_u16,
    _exact_key,
    _prefix_key,
)
from scripts.training.corpus_text_adapters import (
    adapt_record,
    detect_script,
    normalize_text,
    split_structured_text,
)
from scripts.training.v10_corpus_plan import (
    DEFAULT_MAX_CHARS,
    DEFAULT_NEAR_DUP_PREFIX_CHARS,
    DEFAULT_TARGET_TOKENS,
    DEFAULT_VAL_TOKENS,
    PLAN_SCHEMA,
    TRAIN_BUCKETS,
    VAL_SOURCES,
    BucketSpec,
    SourceSpec,
    ValSpec,
)

_WEB_PROFILES = ("web", "web_en")
_GENERIC_PROFILES = ("generic",)
_SYNTHETIC_PROFILES = ("synthetic_text",)
_TEXT_PROFILES = ("web", "web_en", "generic", "synthetic_text")


def _script_matches(script: str, wanted: str | None) -> bool:
    if wanted is None:
        return True
    if wanted == "en":
        return script == "en"
    if wanted == "zh":
        return script != "en"
    raise ValueError(f"unknown script filter: {wanted}")


def reject_reason(text: str, *, profile: str, check_eval_prompts: bool = True) -> str | None:
    """Profile-scoped content rejection (see module docstring)."""
    if "\ufffd" in text:
        return "replacement_char"
    if text.startswith(_COUNTING_START_PREFIXES):
        return "counting_drill"
    if check_eval_prompts and any(marker in text for marker in EVAL_PROMPT_MARKERS):
        return "eval_prompt_leak"
    if profile in _WEB_PROFILES or profile in _GENERIC_PROFILES:
        for pattern in _HTML_NOISE_PATTERNS:
            if pattern in text:
                return "html_noise"
    if profile in _WEB_PROFILES or profile in _GENERIC_PROFILES or profile in _SYNTHETIC_PROFILES:
        for pattern in _EXTERNAL_PERSONA_PATTERNS:
            if pattern in text:
                return "external_persona"
    if profile in _SYNTHETIC_PROFILES:
        if ("同学们" in text or "学生们" in text) and _TEACHER_COLON_RE.search(text):
            return "teacher_script"
        if "课程过程：" in text:
            return "teacher_script"
    if profile == "web":
        if _PROMO_RE.search(text):
            return "promo_boilerplate"
        if sum(1 for field in _BOOK_META_FIELDS if field in text) >= 3:
            return "book_metadata"
        if _CHAPTER_HEADING_RE.search(text):
            return "chapter_serial"
    return None


def clean_v10_chunks(
    raw: str,
    *,
    profile: str = "generic",
    min_bytes: int = 20,
    max_chars: int = DEFAULT_MAX_CHARS,
    check_eval_prompts: bool = True,
) -> tuple[str | None, list[str]]:
    """Return ``(reject_reason, chunks)`` for one adapted document."""
    text = normalize_text(raw)
    if not text:
        return "empty", []
    if len(text.encode("utf-8", "ignore")) < min_bytes:
        return "too_short", []
    reason = reject_reason(text, profile=profile, check_eval_prompts=check_eval_prompts)
    if reason is not None:
        return reason, []
    chunks = split_structured_text(text, max_chars=max_chars, min_bytes=min_bytes)
    if not chunks:
        return "too_short", []
    return None, chunks


def _new_stats() -> dict[str, Any]:
    return {
        "bad_json_lines": 0,
        "reject_docs": Counter(),
        "kind_filtered_docs": Counter(),
        "script_filtered_docs": Counter(),
        "empty_docs": Counter(),
        "adapter_stats": Counter(),
        "dedup_exact_docs": Counter(),
        "dedup_exact_tokens": Counter(),
        "dedup_near_docs": Counter(),
        "dedup_near_tokens": Counter(),
        "val_overlap_docs": Counter(),
        "val_overlap_tokens": Counter(),
        "val_internal_dup_docs": Counter(),
    }


def _iter_spec_docs(
    spec: SourceSpec, root: Path, stats: dict[str, Any]
) -> Iterator[tuple[str, str]]:
    """Yield ``(adapted_text, kind)`` for one source spec after kind/script filtering."""
    path = root / spec.rel_path
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                stats["bad_json_lines"] += 1
                continue
            if spec.require_kind is not None:
                kind = str(obj.get("kind", "")) if isinstance(obj, dict) else ""
                if kind not in spec.require_kind:
                    stats["kind_filtered_docs"][spec.rel_path] += 1
                    continue
            adapted = adapt_record(obj, spec.adapter)
            if adapted is None:
                stats["empty_docs"][spec.rel_path] += 1
                continue
            if adapted.stats:
                for key, value in adapted.stats.items():
                    stats["adapter_stats"][key] += int(value)
            if spec.script_filter is not None:
                script = adapted.script or detect_script(adapted.text)
                if not _script_matches(script, spec.script_filter):
                    stats["script_filtered_docs"][spec.rel_path] += 1
                    continue
            yield adapted.text, adapted.kind


def _iter_round_robin(
    specs: tuple[SourceSpec, ...], root: Path, stats: dict[str, Any]
) -> Iterator[tuple[SourceSpec, str, str]]:
    """Interleave sources so merged buckets draw from every file, not only the first one."""
    active = [(spec, _iter_spec_docs(spec, root, stats)) for spec in specs]
    while active:
        for pair in list(active):
            spec, iterator = pair
            try:
                text, kind = next(iterator)
            except StopIteration:
                active.remove(pair)
                continue
            yield spec, text, kind


def _build_val_bin(
    *,
    root: Path,
    val_bin: Path,
    val_synth_jsonl: Path,
    val_tokens: int,
    seed: int,
    max_chars: int,
    near_dup_prefix_chars: int,
    val_specs: tuple[ValSpec, ...],
    stats: dict[str, Any],
) -> tuple[set[bytes], set[int], dict[str, Any]]:
    val_rng = np.random.default_rng(seed + 1)
    val_digests: set[bytes] = set()
    val_prefixes: set[int] = set()
    val_docs: list[tuple[str, np.ndarray]] = []
    source_taken: dict[str, int] = {}
    source_candidate_tokens = 0

    for spec in val_specs:
        quota = int(val_tokens * spec.weight)
        taken = 0
        idx = 0
        done = False
        for source, raw, _kind in _iter_round_robin(spec.sources, root, stats):
            reason, chunks = clean_v10_chunks(
                raw, profile=source.profile, min_bytes=20, max_chars=max_chars
            )
            if reason is not None:
                stats["reject_docs"][reason] += 1
                continue
            for chunk in chunks:
                take = spec.subsample_every <= 1 or idx % spec.subsample_every == 0
                idx += 1
                if not take:
                    continue
                encoded = chunk.encode("utf-8", "ignore")
                exact_key = _exact_key(encoded)
                prefix_key = _prefix_key(chunk, near_dup_prefix_chars)
                if exact_key in val_digests or prefix_key in val_prefixes:
                    stats["val_internal_dup_docs"][spec.tag] += 1
                    continue
                array = _encode_doc_u16(chunk)
                val_digests.add(exact_key)
                val_prefixes.add(prefix_key)
                val_docs.append((spec.tag, array))
                taken += int(array.shape[0])
                if taken >= quota:
                    done = True
                    break
            if done:
                break
        source_taken[spec.tag] = taken
        source_candidate_tokens += taken

    synth_records: list[dict[str, str]] = []
    synth_tokens = 0
    idx = 0
    while len(synth_records) < 200 or source_candidate_tokens + synth_tokens < val_tokens:
        kind, doc = generate_synthetic_cognitive_doc(val_rng, idx, wide=True)
        idx += 1
        if idx > 2_000_000:
            raise RuntimeError("synthetic val generator did not converge")
        reason, chunks = clean_v10_chunks(
            doc, profile="synthetic_text", min_bytes=20, max_chars=max_chars
        )
        if reason is not None:
            stats["reject_docs"][reason] += 1
            continue
        for chunk in chunks:
            encoded = chunk.encode("utf-8", "ignore")
            exact_key = _exact_key(encoded)
            prefix_key = _prefix_key(chunk, near_dup_prefix_chars)
            if exact_key in val_digests or prefix_key in val_prefixes:
                stats["val_internal_dup_docs"]["val_synthetic_cognitive"] += 1
                continue
            array = _encode_doc_u16(chunk)
            val_digests.add(exact_key)
            val_prefixes.add(prefix_key)
            if len(synth_records) < 200:
                synth_records.append({"kind": kind, "text": chunk})
            if source_candidate_tokens + synth_tokens < val_tokens:
                val_docs.append(("val_synthetic_cognitive", array))
                synth_tokens += int(array.shape[0])

    permutation = val_rng.permutation(len(val_docs))
    selected: list[np.ndarray] = []
    total = 0
    val_written_tokens: Counter = Counter()
    val_docs_count: Counter = Counter()
    for index in permutation:
        tag, array = val_docs[int(index)]
        count = int(array.shape[0])
        if total + count > val_tokens:
            break
        selected.append(array)
        total += count
        val_written_tokens[tag] += count
        val_docs_count[tag] += 1

    val_array = (
        np.concatenate(selected).astype(np.uint16, copy=False)
        if selected
        else np.zeros(0, dtype=np.uint16)
    )
    val_tmp = val_bin.with_name(val_bin.name + ".tmp")
    val_array.tofile(val_tmp)
    os.replace(val_tmp, val_bin)

    synth_tmp = val_synth_jsonl.with_name(val_synth_jsonl.name + ".tmp")
    with synth_tmp.open("w", encoding="utf-8") as handle:
        for record in synth_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(synth_tmp, val_synth_jsonl)

    val_stats = {
        "val_tokens": int(total),
        "val_written_tokens": dict(val_written_tokens),
        "val_docs": dict(val_docs_count),
        "val_source_tokens_taken_before_shuffle": source_taken,
    }
    return val_digests, val_prefixes, val_stats


def _build_train_bin(
    *,
    root: Path,
    train_bin: Path,
    target_tokens: int,
    seed: int,
    max_chars: int,
    near_dup_prefix_chars: int,
    buckets: tuple[BucketSpec, ...],
    val_digests: set[bytes],
    val_prefixes: set[int],
    stats: dict[str, Any],
) -> dict[str, Any]:
    tags = [bucket.tag for bucket in buckets]
    weights = {bucket.tag: bucket.weight for bucket in buckets}
    by_tag = {bucket.tag: bucket for bucket in buckets}

    initial_targets: dict[str, int] = {
        tag: int(round(target_tokens * weights[tag])) for tag in tags
    }
    diff = target_tokens - sum(initial_targets.values())
    initial_targets[tags[0]] += diff
    targets = dict(initial_targets)

    seen_digests: set[bytes] = set()
    seen_prefixes: set[int] = set()

    def _make_stream(tag: str):
        bucket = by_tag[tag]

        def _raw_iter():
            if bucket.synthetic:
                rng = np.random.default_rng(seed)
                index = 0
                while True:
                    _, doc = generate_synthetic_cognitive_doc(rng, index, wide=True)
                    index += 1
                    yield doc, "synthetic_generator", "synthetic_text", "synthetic"
            for source, text, kind in _iter_round_robin(bucket.sources, root, stats):
                yield text, source.rel_path, source.profile, kind

        for raw, file_key, profile, kind in _raw_iter():
            reason, chunks = clean_v10_chunks(
                raw, profile=profile, min_bytes=20, max_chars=max_chars
            )
            if reason is not None:
                stats["reject_docs"][reason] += 1
                continue
            for chunk in chunks:
                encoded = chunk.encode("utf-8", "ignore")
                exact_key = _exact_key(encoded)
                prefix_key = _prefix_key(chunk, near_dup_prefix_chars)
                tokens = len(encoded) + 1
                if exact_key in val_digests or prefix_key in val_prefixes:
                    stats["val_overlap_docs"][tag] += 1
                    stats["val_overlap_tokens"][tag] += tokens
                    continue
                if exact_key in seen_digests:
                    stats["dedup_exact_docs"][tag] += 1
                    stats["dedup_exact_tokens"][tag] += tokens
                    continue
                if prefix_key in seen_prefixes:
                    stats["dedup_near_docs"][tag] += 1
                    stats["dedup_near_tokens"][tag] += tokens
                    continue
                seen_digests.add(exact_key)
                seen_prefixes.add(prefix_key)
                yield chunk, file_key, kind

    streams = {tag: _make_stream(tag) for tag in tags}
    written: dict[str, int] = {tag: 0 for tag in tags}
    docs_written: dict[str, int] = {tag: 0 for tag in tags}
    redistributed: dict[str, int] = {tag: 0 for tag in tags}
    file_tokens: dict[str, Counter] = {tag: Counter() for tag in tags}
    file_docs: dict[str, Counter] = {tag: Counter() for tag in tags}
    kind_tokens: dict[str, Counter] = {tag: Counter() for tag in tags}
    active: list[str] = list(tags)
    exhausted_buckets: list[str] = []
    total_written = 0
    turn_limit = 4096
    flush_threshold = 4_000_000
    chunk_arrays: list[np.ndarray] = []
    chunk_token_count = 0
    stop_flag = False

    train_tmp = train_bin.with_name(train_bin.name + ".tmp")
    with train_tmp.open("wb") as binary:
        while total_written < target_tokens and active and not stop_flag:
            progressed = False
            for tag in list(active):
                if total_written >= target_tokens or stop_flag:
                    break
                if tag not in active or written[tag] >= targets[tag]:
                    continue
                turn_tokens = 0
                exhausted_here = False
                while (
                    turn_tokens < turn_limit
                    and written[tag] < targets[tag]
                    and total_written < target_tokens
                    and not stop_flag
                ):
                    try:
                        chunk, file_key, kind = next(streams[tag])
                    except StopIteration:
                        exhausted_here = True
                        break
                    array = _encode_doc_u16(chunk)
                    array_len = int(array.shape[0])
                    if total_written + array_len > target_tokens:
                        if total_written == 0:
                            chunk_arrays.append(array)
                            chunk_token_count += array_len
                            written[tag] += array_len
                            docs_written[tag] += 1
                            file_tokens[tag][file_key] += array_len
                            file_docs[tag][file_key] += 1
                            kind_tokens[tag][kind] += array_len
                            total_written += array_len
                        stop_flag = True
                        break
                    chunk_arrays.append(array)
                    chunk_token_count += array_len
                    written[tag] += array_len
                    docs_written[tag] += 1
                    file_tokens[tag][file_key] += array_len
                    file_docs[tag][file_key] += 1
                    kind_tokens[tag][kind] += array_len
                    total_written += array_len
                    turn_tokens += array_len
                    progressed = True
                    if chunk_token_count >= flush_threshold:
                        np.concatenate(chunk_arrays).tofile(binary)
                        chunk_arrays.clear()
                        chunk_token_count = 0
                if exhausted_here:
                    if tag in active:
                        active.remove(tag)
                    exhausted_buckets.append(tag)
                    deficit = targets[tag] - written[tag]
                    if deficit > 0 and active:
                        weight_sum = sum(weights[other] for other in active)
                        if weight_sum > 0:
                            allocated = 0
                            shares: dict[str, int] = {}
                            for other in active:
                                add = int(deficit * weights[other] // weight_sum)
                                shares[other] = add
                                allocated += add
                            residual = deficit - allocated
                            if residual > 0:
                                largest = max(active, key=lambda other: weights[other])
                                shares[largest] += residual
                            for other, add in shares.items():
                                if add:
                                    targets[other] += add
                                    redistributed[other] += add
            if (
                not progressed
                and not stop_flag
                and not any(written[tag] < targets[tag] for tag in active)
            ):
                break
        if chunk_arrays:
            np.concatenate(chunk_arrays).tofile(binary)
            chunk_arrays.clear()
    os.replace(train_tmp, train_bin)

    return {
        "train_quotas": initial_targets,
        "train_final_targets": targets,
        "train_written_tokens": written,
        "train_docs": docs_written,
        "train_redistributed_tokens": redistributed,
        "train_exhausted_buckets": exhausted_buckets,
        "train_tokens_by_file": {tag: dict(file_tokens[tag]) for tag in tags},
        "train_docs_by_file": {tag: dict(file_docs[tag]) for tag in tags},
        "train_tokens_by_kind": {tag: dict(kind_tokens[tag]) for tag in tags},
        "train_tokens": int(total_written),
        "train_shortfall_tokens": int(target_tokens - total_written),
    }


def build_v10_curriculum_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    val_tokens: int = DEFAULT_VAL_TOKENS,
    seed: int = 202612161,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
    buckets: tuple[BucketSpec, ...] = TRAIN_BUCKETS,
    val_specs: tuple[ValSpec, ...] = VAL_SOURCES,
    force: bool = False,
) -> dict[str, Any]:
    """Build deduplicated v10 curriculum bins and metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v10_curriculum_zh.bin"
    val_bin = out_dir / "val_v10_curriculum_zh.bin"
    val_synth_jsonl = out_dir / "val_copy_recall.jsonl"
    meta_path = out_dir / "v10_curriculum_meta.json"
    existing = [path for path in (train_bin, val_bin, meta_path) if path.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing bundle files without force=True: {existing}"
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
        "schema": PLAN_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "val_shuffled": True,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_synth_jsonl": str(val_synth_jsonl),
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
        "val_source_tokens_taken_before_shuffle": val_stats[
            "val_source_tokens_taken_before_shuffle"
        ],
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
        "kind_filtered_docs": dict(stats["kind_filtered_docs"]),
        "script_filtered_docs": dict(stats["script_filtered_docs"]),
        "empty_source_docs": dict(stats["empty_docs"]),
        "adapter_stats": dict(stats["adapter_stats"]),
        "val_internal_duplicate_docs": dict(stats["val_internal_dup_docs"]),
        "bad_json_lines": int(stats["bad_json_lines"]),
    }
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the v10 deduplicated curriculum (chat/agent adapters, structured splits)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/colab_l4_bundle_v10"))
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--seed", type=int, default=202612161)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--near-dup-prefix-chars", type=int, default=DEFAULT_NEAR_DUP_PREFIX_CHARS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v10_curriculum_bins(
        root=root,
        out_dir=args.out_dir,
        target_tokens=int(args.target_tokens),
        val_tokens=int(args.val_tokens),
        seed=int(args.seed),
        max_chars=int(args.max_chars),
        near_dup_prefix_chars=int(args.near_dup_prefix_chars),
        force=bool(args.force),
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
