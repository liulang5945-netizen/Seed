"""Audit a built v10 curriculum bundle: dedup, eval leakage, chunk size, encoding.

The builder dedups while streaming, so this checker re-reads the emitted bins and verifies
the properties that matter for training:

- no exact-duplicate or 120-char-prefix-duplicate documents inside the train bin;
- no train document equal (or prefix-equal) to a validation document;
- no capability-suite evaluation prompt leaked into either bin;
- every document decodes as UTF-8, is non-empty, and respects ``max_chars``;
- every document ends with the 256 EOS byte and the byte size matches the metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.training.build_v9_curriculum_zh_bin import EVAL_PROMPT_MARKERS

EOS_BYTE = 256
SCHEMA_PREFIX = "taiji-v10-curriculum-zh"
AUDIT_SCHEMA = "taiji-v10-bundle-audit"


def _digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def iter_docs(path: Path) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return the raw uint16 array and ``(start, end)`` spans of EOS-delimited documents."""
    array = np.fromfile(path, dtype=np.uint16)
    ends = np.flatnonzero(array == EOS_BYTE)
    spans: list[tuple[int, int]] = []
    start = 0
    for end in ends.tolist():
        spans.append((start, end))
        start = end + 1
    return array, spans


def audit_bundle(
    out_dir: Path,
    *,
    prefix_chars: int = 120,
    max_chars: int | None = None,
    check_eval_prompts: bool = True,
    sample_limit: int | None = None,
) -> dict[str, Any]:
    """Audit the bundle in ``out_dir`` and return a JSON-serializable report."""
    meta_path = out_dir / "v10_curriculum_meta.json"
    if not meta_path.is_file():
        candidates = sorted(out_dir.glob("*curriculum_meta.json"))
        if not candidates:
            raise FileNotFoundError(f"no *curriculum_meta.json in {out_dir}")
        meta_path = candidates[0]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema_warning = None
    if not str(meta.get("schema", "")).startswith(SCHEMA_PREFIX):
        schema_warning = f"unexpected bundle schema: {meta.get('schema')!r}"
    limit = max_chars if max_chars is not None else int(meta.get("max_chars", 6000))

    train_bin = Path(meta["train_bin"])
    val_bin = Path(meta["val_bin"])
    report: dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "bundle_schema": meta["schema"],
        "bundle_meta": str(meta_path),
        "schema_warning": schema_warning,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "size_bytes_match": (
            train_bin.stat().st_size == int(meta["train_tokens"]) * 2
            and val_bin.stat().st_size == int(meta["val_tokens"]) * 2
        ),
        "max_chars_limit": int(limit),
        "eval_prompt_markers_checked": len(EVAL_PROMPT_MARKERS) if check_eval_prompts else 0,
    }

    def _scan(name: str, path: Path) -> dict[str, Any]:
        array, spans = iter_docs(path)
        total_docs = len(spans)
        step = 1
        if sample_limit is not None and total_docs > sample_limit:
            step = max(1, total_docs // sample_limit)
        exact: dict[int, int] = {}
        prefixes: dict[int, int] = {}
        proxy_lengths = sorted({40, 60, 80, 100, prefix_chars})
        proxy_sets: dict[int, set[int]] = {length: set() for length in proxy_lengths}
        proxy_docs: dict[int, int] = {length: 0 for length in proxy_lengths}
        proxy_tokens: dict[int, int] = {length: 0 for length in proxy_lengths}
        lengths: list[int] = []
        duplicates_exact = 0
        duplicates_prefix = 0
        duplicate_tokens = 0
        bad_utf8 = 0
        empty_docs = 0
        replacement_chars = 0
        too_long = 0
        at_limit = 0
        max_doc_chars = 0
        eval_hits = 0
        literal_newlines = 0
        scanned = 0
        missing_eos = int(array.size > 0 and int(array[-1]) != EOS_BYTE)
        for index, (start, end) in enumerate(spans):
            if index % step:
                continue
            scanned += 1
            raw = array[start:end].astype(np.uint8, copy=False).tobytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                bad_utf8 += 1
                continue
            if not text.strip():
                empty_docs += 1
                continue
            chars = len(text)
            lengths.append(chars)
            if chars > max_doc_chars:
                max_doc_chars = chars
            if chars > limit:
                too_long += 1
            elif chars == limit:
                at_limit += 1
            if "\ufffd" in text:
                replacement_chars += 1
            if check_eval_prompts and any(marker in text for marker in EVAL_PROMPT_MARKERS):
                eval_hits += 1
            if "\\n" in text:
                literal_newlines += 1
            digest = _digest64(raw)
            seen_exact = exact.get(digest)
            if seen_exact is not None:
                duplicates_exact += 1
                duplicate_tokens += chars + 1
            else:
                exact[digest] = index
            normalized = "".join(text.split())
            prefix = _digest64(normalized[:prefix_chars].encode("utf-8", "ignore"))
            if prefix in prefixes:
                duplicates_prefix += 1
            else:
                prefixes[prefix] = index
            for length in proxy_lengths:
                key = _digest64(normalized[:length].encode("utf-8", "ignore"))
                if key in proxy_sets[length]:
                    proxy_docs[length] += 1
                    proxy_tokens[length] += chars + 1
                else:
                    proxy_sets[length].add(key)
        percentiles = {}
        if lengths:
            arr = np.asarray(lengths, dtype=np.int64)
            percentiles = {
                "p50": int(np.percentile(arr, 50)),
                "p90": int(np.percentile(arr, 90)),
                "p99": int(np.percentile(arr, 99)),
            }
        return {
            "path": str(path),
            "docs": total_docs,
            "docs_scanned": scanned,
            "scan_stride": step,
            "tokens": int(array.size),
            "missing_final_eos": bool(missing_eos),
            "exact_duplicates": duplicates_exact,
            "prefix_duplicates": duplicates_prefix,
            "duplicate_tokens": duplicate_tokens,
            "bad_utf8_docs": bad_utf8,
            "empty_docs": empty_docs,
            "replacement_char_docs": replacement_chars,
            "over_max_chars_docs": too_long,
            "docs_at_max_chars": at_limit,
            "max_doc_chars": max_doc_chars,
            "doc_chars_percentiles": percentiles,
            "short_prefix_dup_proxy": {
                str(length): {
                    "docs": proxy_docs[length],
                    "doc_rate_pct": round(100 * proxy_docs[length] / max(1, scanned), 3),
                    "tokens": proxy_tokens[length],
                }
                for length in proxy_lengths
            },
            "eval_prompt_docs": eval_hits,
            "literal_newline_docs": literal_newlines,
            "_exact": exact,
            "_prefixes": prefixes,
        }

    train_stats = _scan("train", train_bin)
    val_stats = _scan("val", val_bin)

    val_exact = val_stats.pop("_exact")
    val_prefixes = val_stats.pop("_prefixes")
    train_exact = train_stats.pop("_exact")
    train_prefixes = train_stats.pop("_prefixes")
    overlap_exact = len(train_exact.keys() & val_exact.keys())
    overlap_prefix = len(train_prefixes.keys() & val_prefixes.keys())
    report["train"] = train_stats
    report["val"] = val_stats
    report["train_val_exact_overlap_docs"] = overlap_exact
    report["train_val_prefix_overlap_docs"] = overlap_prefix
    report["ok"] = (
        report["size_bytes_match"]
        and not train_stats["missing_final_eos"]
        and not val_stats["missing_final_eos"]
        and train_stats["exact_duplicates"] == 0
        and train_stats["prefix_duplicates"] == 0
        and val_stats["exact_duplicates"] == 0
        and val_stats["prefix_duplicates"] == 0
        and overlap_exact == 0
        and overlap_prefix == 0
        and train_stats["bad_utf8_docs"] == 0
        and val_stats["bad_utf8_docs"] == 0
        and train_stats["over_max_chars_docs"] == 0
        and val_stats["over_max_chars_docs"] == 0
        and train_stats["eval_prompt_docs"] == 0
        and val_stats["eval_prompt_docs"] == 0
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a built v10 curriculum bundle")
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/colab_l4_bundle_v10"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--prefix-chars", type=int, default=120)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--sample-limit", type=int, default=None)
    args = parser.parse_args()
    report = audit_bundle(
        args.bundle_dir,
        prefix_chars=int(args.prefix_chars),
        max_chars=args.max_chars,
        sample_limit=args.sample_limit,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
