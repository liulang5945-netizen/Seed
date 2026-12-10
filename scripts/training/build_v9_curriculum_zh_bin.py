"""Build 1.0B-token clean curriculum + IID shuffled validation binaries for Taiji v5 (`r12+`).

Uses fast NumPy byte packing and document-level shuffled validation across clean Chinese
knowledge, curated dialogue/QA, general web text, reasoning/code, English, and procedural
in-context copy/recall/update/arithmetic drills.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.training.build_v8_curriculum_zh_bin import (
    EOS_BYTE,
    clean_curriculum_text,
    generate_synthetic_cognitive_doc,
)

_HTML_NOISE_PATTERNS = (
    'rel="nofollow"',
    "rel=”nofollow”",
    "rel='nofollow'",
    "href=",
    "</a>",
    "<div",
    "<span",
)


def _digest16(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def clean_v9_text(raw: str, *, min_bytes: int = 20, max_chars: int = 6000) -> str | None:
    """Clean text via v8 rules and reject residual HTML/nofollow fragments."""
    cleaned = clean_curriculum_text(raw, min_bytes=min_bytes, max_chars=max_chars)
    if cleaned is None:
        return None
    for pat in _HTML_NOISE_PATTERNS:
        if pat in cleaned:
            return None
    return cleaned


def _encode_doc_u16(text: str) -> np.ndarray:
    """Fast UTF-8 byte + EOS_BYTE encoding directly to uint16 array."""
    raw = text.encode("utf-8", errors="ignore")
    arr = np.empty(len(raw) + 1, dtype=np.uint16)
    if raw:
        arr[:-1] = np.frombuffer(raw, dtype=np.uint8)
    arr[-1] = EOS_BYTE
    return arr


def _iter_v9_jsonl_texts(paths: list[Path], *, min_bytes: int = 20) -> Iterator[str]:
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    raw = str(obj.get("text", obj.get("content", "")))
                elif isinstance(obj, str):
                    raw = obj
                else:
                    continue
                cleaned = clean_v9_text(raw, min_bytes=min_bytes)
                if cleaned is not None:
                    yield cleaned


def build_v9_curriculum_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = 1_000_000_000,
    val_tokens: int = 2_000_000,
    seed: int = 202612081,
) -> dict[str, Any]:
    """Build interleaved `train_v9_curriculum_zh.bin` & IID shuffled `val_v9_curriculum_zh.bin`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v9_curriculum_zh.bin"
    val_bin = out_dir / "val_v9_curriculum_zh.bin"
    val_synth_jsonl = out_dir / "val_copy_recall.jsonl"
    meta_path = out_dir / "v9_curriculum_meta.json"

    val_digests: set[str] = set()
    val_docs: list[np.ndarray] = []
    val_source_tokens: dict[str, int] = {}

    # 1) Held-out validation stream (document-level shuffled for IID 70/30 val_select/val_ctrl)
    val_sources: list[tuple[str, list[Path], int]] = [
        (
            "val_zh_ultrafine",
            [root / "data/clean_ultrafineweb/zh_v2/val.jsonl"],
            int(val_tokens * 0.30),
        ),
        (
            "val_v7_1_knowledge",
            [root / "data/taiji_corpus_v7_1/zh_knowledge_val.jsonl"],
            int(val_tokens * 0.20),
        ),
        (
            "val_dialogue_clean",
            [root / "data/simple_zh/dialogue_extended_clean.jsonl"],
            int(val_tokens * 0.15),
        ),
        ("val_shared_core", [root / "data/simple_zh/shared_core.jsonl"], int(val_tokens * 0.10)),
        (
            "val_en_clean",
            [root / "data/clean_ultrafineweb/en_v2/val.jsonl"],
            int(val_tokens * 0.08),
        ),
        (
            "val_v7_1_code",
            [root / "data/taiji_corpus_v7_1/zh_code_val.jsonl"],
            int(val_tokens * 0.07),
        ),
    ]
    for tag, paths, quota in val_sources:
        toks_taken = 0
        for idx, doc in enumerate(_iter_v9_jsonl_texts(paths)):
            if tag in ("val_dialogue_clean", "val_shared_core") and idx % 50 != 0:
                continue
            dig = _digest16(doc)
            if dig in val_digests:
                continue
            enc = _encode_doc_u16(doc)
            val_digests.add(dig)
            val_docs.append(enc)
            toks_taken += int(enc.shape[0])
            if toks_taken >= quota:
                break
        val_source_tokens[tag] = toks_taken

    # Held-out synthetic copy/recall/update/arithmetic drills (200 unseen examples)
    val_rng = np.random.default_rng(seed + 1)
    current_val_toks = sum(val_source_tokens.values())
    synth_val_quota = max(0, val_tokens - current_val_toks)
    synth_val_tokens = 0
    synth_records: list[dict[str, str]] = []
    idx = 0
    while synth_val_tokens < synth_val_quota or len(synth_records) < 200:
        kind, doc = generate_synthetic_cognitive_doc(val_rng, idx)
        idx += 1
        dig = _digest16(doc)
        if dig in val_digests:
            continue
        val_digests.add(dig)
        if len(synth_records) < 200:
            synth_records.append({"kind": kind, "text": doc})
        if synth_val_tokens < synth_val_quota:
            enc = _encode_doc_u16(doc)
            val_docs.append(enc)
            synth_val_tokens += int(enc.shape[0])
    val_source_tokens["val_synthetic_cognitive"] = synth_val_tokens

    # Shuffle validation documents so 70% val_select and 30% val_ctrl are IID across all domains
    perm = val_rng.permutation(len(val_docs))
    shuffled_val = [val_docs[int(i)] for i in perm]
    val_arr = np.concatenate(shuffled_val)[:val_tokens].astype(np.uint16, copy=False)
    val_arr.tofile(val_bin)
    with val_synth_jsonl.open("w", encoding="utf-8") as sf:
        for r in synth_records:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2) Train buckets (1.0B-token interleaved non-repeating curriculum)
    source_specs: list[tuple[str, float, list[Path], bool]] = [
        ("zh_ultrafine", 0.32, [root / "data/clean_ultrafineweb/zh_v2/train.jsonl"], False),
        ("zh_curated", 0.20, [root / "data/taiji_curated_v1_clean/zh/train.jsonl"], False),
        ("zh_knowledge", 0.16, [root / "data/taiji_corpus_v7_1/zh_knowledge_train.jsonl"], False),
        (
            "simple_zh_dialogue",
            0.12,
            [
                root / "data/simple_zh/dialogue_extended_clean.jsonl",
                root / "data/simple_zh/shared_core.jsonl",
                root / "data/simple_zh/simple_zh_texts.jsonl",
            ],
            False,
        ),
        (
            "zh_code_reasoning",
            0.06,
            [
                root / "data/taiji_corpus_v7_1/zh_code_train.jsonl",
                root / "data/taiji_corpus_v7/zh_reasoning_code_train.jsonl",
            ],
            False,
        ),
        ("en_clean", 0.06, [root / "data/clean_ultrafineweb/en_v2/train.jsonl"], False),
        ("synthetic_cognitive", 0.06, [], False),
        (
            "curriculum_core",
            0.02,
            [
                root / "data/curriculum_v2/train.jsonl",
                root / "data/curriculum_v2/classics.jsonl",
                root / "data/taiji_corpus_v7/authored_core_zh.jsonl",
            ],
            True,
        ),
    ]

    train_rng = np.random.default_rng(seed)

    def _make_stream(tag: str, paths: list[Path], allow_cycle: bool) -> Iterator[str]:
        if tag == "synthetic_cognitive":
            k = 0
            while True:
                _, doc = generate_synthetic_cognitive_doc(train_rng, k)
                k += 1
                if _digest16(doc) not in val_digests:
                    yield doc
        while True:
            yielded_any = False
            for doc in _iter_v9_jsonl_texts(paths):
                if _digest16(doc) in val_digests:
                    continue
                yielded_any = True
                yield doc
            if not allow_cycle or not yielded_any:
                break

    streams: dict[str, Iterator[str]] = {
        tag: _make_stream(tag, paths, cyc) for tag, _, paths, cyc in source_specs
    }
    quotas: dict[str, int] = {
        tag: int(round(target_tokens * weight)) for tag, weight, _, _ in source_specs
    }
    written_by_source: dict[str, int] = {tag: 0 for tag, _, _, _ in source_specs}
    docs_by_source: dict[str, int] = {tag: 0 for tag, _, _, _ in source_specs}
    exhausted: set[str] = set()

    total_written = 0
    chunk_arrays: list[np.ndarray] = []
    chunk_tok_count = 0
    flush_thresh = 4_000_000

    with train_bin.open("wb") as bf:
        active_tags = [tag for tag, _, _, _ in source_specs]
        while total_written < target_tokens and active_tags:
            progressed = False
            next_active: list[str] = []
            for tag in active_tags:
                if total_written >= target_tokens:
                    break
                if tag in exhausted or written_by_source[tag] >= quotas[tag]:
                    continue
                turn_toks = 0
                turn_limit = 4096
                while turn_toks < turn_limit and written_by_source[tag] < quotas[tag]:
                    try:
                        doc = next(streams[tag])
                    except StopIteration:
                        exhausted.add(tag)
                        break
                    enc = _encode_doc_u16(doc)
                    rem = target_tokens - total_written
                    if int(enc.shape[0]) > rem:
                        enc = enc[:rem]
                    chunk_arrays.append(enc)
                    enc_len = int(enc.shape[0])
                    chunk_tok_count += enc_len
                    written_by_source[tag] += enc_len
                    docs_by_source[tag] += 1
                    total_written += enc_len
                    turn_toks += enc_len
                    progressed = True
                    if chunk_tok_count >= flush_thresh:
                        np.concatenate(chunk_arrays).tofile(bf)
                        chunk_arrays.clear()
                        chunk_tok_count = 0
                    if total_written >= target_tokens:
                        break
                if tag not in exhausted and written_by_source[tag] < quotas[tag]:
                    next_active.append(tag)
            active_tags = next_active
            if not progressed:
                for fallback_tag in ("zh_ultrafine", "zh_curated"):
                    if fallback_tag not in exhausted and total_written < target_tokens:
                        quotas[fallback_tag] += target_tokens - total_written
                        active_tags.append(fallback_tag)
                        break
        if chunk_arrays:
            np.concatenate(chunk_arrays).tofile(bf)
            chunk_arrays.clear()

    meta = {
        "schema": "taiji-v9-curriculum-zh-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "val_shuffled": True,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_synth_jsonl": str(val_synth_jsonl),
        "train_tokens": total_written,
        "val_tokens": int(val_arr.shape[0]),
        "train_quotas": quotas,
        "train_written_tokens": written_by_source,
        "train_docs": docs_by_source,
        "val_written_tokens": val_source_tokens,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack v9 1B-token curriculum & cognitive drills")
    parser.add_argument("--out-dir", type=Path, default=Path("data/colab_l4_bundle_v9"))
    parser.add_argument("--target-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=202612081)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v9_curriculum_bins(
        root=root,
        out_dir=args.out_dir,
        target_tokens=int(args.target_tokens),
        val_tokens=int(args.val_tokens),
        seed=int(args.seed),
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
