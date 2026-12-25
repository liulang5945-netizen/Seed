"""Streaming fetcher & cleaner for Taiji V8 Route A `clean_code` bucket.

Pulls a bounded volume (default 50 MB) of Apache-2.0 / MIT open-source code &
Chinese code-explanation samples via HuggingFace `datasets(..., streaming=True)`,
strips `<think>` tags, filters repetitive/leaky/noisy code using the exact same
guards as `build_v8_route_a_distill_bin.py`, and writes deduplicated JSONL ready
for `--llm-code-jsonl`.

Example:
    python -m scripts.training.fetch_v8_route_a_clean_code \
        --out data/v8_route_a_mix/open_clean_code.jsonl \
        --target-mb 50 \
        --hf-endpoint https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scripts.training.build_v8_route_a_distill_bin import (
    DEFAULT_MAX_CHARS,
    DEFAULT_NEAR_DUP_PREFIX,
    check_clean_doc,
    normalize_for_dedup,
    prefix_digest64,
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.+?```", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Verified Apache-2.0 / MIT open-source datasets with code & explanations.
DEFAULT_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "name": "Congliu/Chinese-DeepSeek-R1-Distill-data-110k",
        "split": "train",
        "license": "Apache-2.0",
        "kind": "zh_r1_code",
        "weight": 0.45,
    },
    {
        "name": "m-a-p/CodeFeedback-Filtered-Instruction",
        "split": "train",
        "license": "Apache-2.0",
        "kind": "code_feedback",
        "weight": 0.30,
    },
    {
        "name": "OpenCoder-LLM/opc-sft-stage2",
        "config": "educational_instruct",
        "split": "train",
        "license": "MIT",
        "kind": "opc_sft",
        "weight": 0.30,
    },
    {
        "name": "OpenCoder-LLM/opc-sft-stage2",
        "config": "evol_instruct",
        "split": "train",
        "license": "MIT",
        "kind": "opc_sft",
        "weight": 0.20,
    },
)


def _digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _strip_think(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = cleaned.replace("<answer>", "").replace("</answer>", "")
    return cleaned.strip()


def _looks_like_code_lesson(text: str, *, require_zh: bool = False) -> bool:
    if len(text) < 140:
        return False
    has_code = bool(CODE_FENCE_RE.search(text)) or any(
        kw in text for kw in ("def ", "class ", "function ", "SELECT ", "import ", "return ")
    )
    if not has_code:
        return False
    return not (require_zh and len(CJK_RE.findall(text)) < 25)


def _format_row(row: dict[str, Any], kind: str) -> str:
    if kind == "zh_r1_code":
        q = str(row.get("instruction") or row.get("input") or row.get("question") or "").strip()
        a = _strip_think(str(row.get("output") or row.get("response") or row.get("content") or ""))
        if not q or not a:
            return ""
        text = f"问：{q}\n答：{a}"
        return text if _looks_like_code_lesson(text, require_zh=True) else ""

    if kind == "code_feedback":
        q = str(row.get("query") or row.get("instruction") or "").strip()
        a = _strip_think(str(row.get("answer") or row.get("response") or ""))
        if not q or not a:
            return ""
        text = f"Question: {q}\nAnswer:\n{a}"
        return text if _looks_like_code_lesson(text, require_zh=False) else ""

    if kind == "opc_sft":
        q = str(row.get("instruction") or row.get("prompt") or "").strip()
        a = _strip_think(str(row.get("output") or row.get("response") or ""))
        if not q or not a:
            return ""
        text = f"Question: {q}\nAnswer:\n{a}"
        return text if _looks_like_code_lesson(text, require_zh=False) else ""

    # Generic fallback (messages / text / content)
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            content = _strip_think(str(m.get("content", "")))
            if not content or role == "system":
                continue
            parts.append(f"问：{content}" if role == "user" else f"答：{content}")
        text = "\n".join(parts)
        return text if _looks_like_code_lesson(text, require_zh=False) else ""

    raw = _strip_think(str(row.get("text") or row.get("content") or ""))
    return raw if _looks_like_code_lesson(raw, require_zh=False) else ""


def _iter_hf_source(spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    cfg = spec.get("config")
    if cfg:
        ds = load_dataset(spec["name"], cfg, split=spec["split"], streaming=True)
    else:
        ds = load_dataset(spec["name"], split=spec["split"], streaming=True)
    for row in ds:
        if isinstance(row, dict):
            yield row


def fetch_clean_code(
    *,
    out_path: Path,
    target_mb: float = 50.0,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix: int = DEFAULT_NEAR_DUP_PREFIX,
    seed_jsonl: list[Path] | None = None,
    hf_endpoint: str | None = None,
    only_kinds: list[str] | None = None,
) -> dict[str, Any]:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_mb * 1024 * 1024)

    seen_exact: set[int] = set()
    seen_prefix: set[int] = set()
    written_bytes = 0
    written_docs = 0
    by_source_bytes: Counter[str] = Counter()
    by_source_docs: Counter[str] = Counter()
    rejected: Counter[str] = Counter()

    # Load & deduplicate existing output if resuming.
    if out_path.exists():
        kept_lines: list[str] = []
        dup_existing = 0
        with out_path.open("r", encoding="utf-8", errors="ignore") as fin:
            for line in fin:
                raw_line = line.strip()
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except json.JSONDecodeError:
                    dup_existing += 1
                    continue
                txt = str(obj.get("text", "")).strip()
                if not txt:
                    dup_existing += 1
                    continue
                ed = _digest64(normalize_for_dedup(txt).encode("utf-8"))
                pd = prefix_digest64(txt, near_dup_prefix)
                if ed in seen_exact or (pd is not None and pd in seen_prefix):
                    dup_existing += 1
                    continue
                seen_exact.add(ed)
                if pd is not None:
                    seen_prefix.add(pd)
                kept_lines.append(raw_line)
                nb = len(txt.encode("utf-8"))
                written_bytes += nb
                written_docs += 1
                existing_src = str(obj.get("source", ""))
                if existing_src:
                    by_source_bytes[existing_src] += nb
                    by_source_docs[existing_src] += 1
        if dup_existing > 0:
            tmp_path = out_path.with_suffix(".jsonl.tmp")
            with tmp_path.open("w", encoding="utf-8") as ftmp:
                for kl in kept_lines:
                    ftmp.write(kl + "\n")
            os.replace(tmp_path, out_path)
            rejected["resume:dedup_existing"] += dup_existing
            print(
                f"[fetch_clean_code] deduplicated existing output: kept {written_docs} docs "
                f"({written_bytes / (1024 * 1024):.2f} MB), removed {dup_existing} duplicates",
                flush=True,
            )

    with out_path.open("a", encoding="utf-8") as fout:
        # 1. Prepend any local gold seed files first.
        for sp in seed_jsonl or []:
            if not sp.exists():
                continue
            with sp.open("r", encoding="utf-8", errors="ignore") as fseed:
                for line in fseed:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = str(obj.get("text", "")).strip()
                    if not txt:
                        continue
                    reason = check_clean_doc(txt, bucket="clean_code", max_chars=max_chars)
                    if reason is not None:
                        rejected[f"seed:{reason}"] += 1
                        continue
                    ed = _digest64(normalize_for_dedup(txt).encode("utf-8"))
                    pd = prefix_digest64(txt, near_dup_prefix)
                    if ed in seen_exact or (pd is not None and pd in seen_prefix):
                        continue
                    seen_exact.add(ed)
                    if pd is not None:
                        seen_prefix.add(pd)
                    rec = {
                        "text": txt,
                        "bucket": "clean_code",
                        "source": str(obj.get("source", sp.name)),
                        "kind": "code",
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    nb = len(txt.encode("utf-8"))
                    written_bytes += nb
                    written_docs += 1
                    by_source_bytes[rec["source"]] += nb
                    by_source_docs[rec["source"]] += 1

        # 2. Stream open-source datasets up to each source quota.
        allowed_kinds = set(only_kinds) if only_kinds else None
        for spec in DEFAULT_SOURCES:
            if written_bytes >= target_bytes:
                break
            if allowed_kinds is not None and str(spec["kind"]) not in allowed_kinds:
                continue
            quota_bytes = max(1, int(target_bytes * float(spec["weight"])))
            cfg = spec.get("config")
            src_name = f"{spec['name']}:{cfg}" if cfg else str(spec["name"])
            src_bytes = by_source_bytes[src_name]
            if src_bytes >= quota_bytes:
                continue
            try:
                stream = _iter_hf_source(spec)
                for row in stream:
                    if written_bytes >= target_bytes or src_bytes >= quota_bytes:
                        break
                    txt = _format_row(row, str(spec["kind"]))
                    if not txt:
                        rejected[f"{src_name}:non_code_or_empty"] += 1
                        continue
                    reason = check_clean_doc(txt, bucket="clean_code", max_chars=max_chars)
                    if reason is not None:
                        rejected[f"{src_name}:{reason}"] += 1
                        continue
                    ed = _digest64(normalize_for_dedup(txt).encode("utf-8"))
                    if ed in seen_exact:
                        rejected[f"{src_name}:exact_dup"] += 1
                        continue
                    pd = prefix_digest64(txt, near_dup_prefix)
                    if pd is not None and pd in seen_prefix:
                        rejected[f"{src_name}:near_dup"] += 1
                        continue
                    seen_exact.add(ed)
                    if pd is not None:
                        seen_prefix.add(pd)
                    rec = {
                        "text": txt,
                        "bucket": "clean_code",
                        "source": src_name,
                        "license": spec["license"],
                        "kind": "code",
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    nb = len(txt.encode("utf-8"))
                    src_bytes += nb
                    written_bytes += nb
                    written_docs += 1
                    by_source_bytes[src_name] += nb
                    by_source_docs[src_name] += 1
                    if written_docs % 500 == 0:
                        fout.flush()
                        print(
                            f"[fetch_clean_code] {written_docs} docs | "
                            f"{written_bytes / (1024 * 1024):.2f}/{target_mb:.1f} MB | {src_name}",
                            flush=True,
                        )
            except Exception as exc:
                rejected[f"{src_name}:stream_error:{type(exc).__name__}"] += 1
                print(f"[warn] source {src_name} stopped early: {exc}", flush=True)

    return {
        "out_path": str(out_path),
        "target_mb": target_mb,
        "written_mb": round(written_bytes / (1024 * 1024), 3),
        "written_docs": written_docs,
        "by_source_docs": dict(by_source_docs),
        "by_source_bytes": dict(by_source_bytes),
        "rejected": dict(rejected),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch clean open-source code lessons for Route A."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/v8_route_a_mix/open_clean_code.jsonl"),
    )
    parser.add_argument("--target-mb", type=float, default=50.0)
    parser.add_argument(
        "--seed-jsonl",
        type=Path,
        nargs="*",
        default=[Path("data/v8_route_a_mix/gemini_authored_code_zh.jsonl")],
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Optional HuggingFace mirror endpoint, e.g. https://hf-mirror.com",
    )
    parser.add_argument(
        "--only-kinds",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of source kinds to fetch (e.g. opc_sft) when resuming.",
    )
    args = parser.parse_args()
    summary = fetch_clean_code(
        out_path=args.out,
        target_mb=args.target_mb,
        seed_jsonl=args.seed_jsonl,
        hf_endpoint=args.hf_endpoint,
        only_kinds=args.only_kinds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
