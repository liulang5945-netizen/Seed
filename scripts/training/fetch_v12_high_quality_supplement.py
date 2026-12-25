"""Streaming fetcher & cleaner for the v12 high-quality Chinese/bilingual corpus supplement.

Populates ``data/v12_high_quality_supplement/`` with four targeted open-license JSONL
buckets that fill the gaps left by web/chat/agent/code pools in v11:

1. ``zh_wiki_knowledge.jsonl``: structured factual encyclopedic Chinese prose
   (``wikimedia/wikipedia``, ``20231101.zh``, CC-BY-SA-4.0).
2. ``zh_edu_textbook.jsonl``: high-educational-value Chinese web/textbook prose
   (``opencsg/Fineweb-Edu-Chinese-V2.1``, Apache-2.0; fallback ``BAAI/CCI3-HQ``).
3. ``zh_math_logic_reasoning.jsonl``: step-by-step non-template math/STEM reasoning
   (single-pass route from ``Congliu/Chinese-DeepSeek-R1-Distill-data-110k``, Apache-2.0;
   top-up from ``open-r1/OpenR1-Math-220k``, Apache-2.0).
4. ``zh_clean_qa_commonsense.jsonl``: natural non-code Chinese Q&A and commonsense
   (single-pass route from ``Congliu/Chinese-DeepSeek-R1-Distill-data-110k``, Apache-2.0;
   top-up from ``BAAI/Infinity-Instruct``, Apache-2.0).

All buckets share:
- ``<think>...</think>`` and ``<answer>`` tag stripping.
- Quality & anti-leakage checks via ``build_v8_route_a_distill_bin.check_clean_doc``.
- Exact + 120-char normalized prefix deduplication across all buckets (resume-safe).
- Sliding-window decontamination against all 4 frozen validation rulers.
- Standard JSONL schema ready for ``v10_corpus_plan.SourceSpec`` / ``build_v11_long_zh_bin.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.training.build_v8_route_a_distill_bin import (
    DEFAULT_MAX_CHARS,
    DEFAULT_NEAR_DUP_PREFIX,
    _digest64,
    check_clean_doc,
    iter_bin_docs,
    normalize_for_dedup,
    prefix_digest64,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")

SCHEMA_VERSION = "taiji-v12-high-quality-supplement-v1"

DEFAULT_FROZEN_VAL_BINS: tuple[Path, ...] = (
    Path("data/v11_long_zh/val_v11_long_zh.bin"),
    Path("data/colab_l4_bundle_v10/val_v10_curriculum_zh.bin"),
    Path("data/colab_l4_bundle_v10/val_v9_clean_curriculum_zh.bin"),
    Path("data/colab_l4_bundle_v10/val_v7_1_clean.bin"),
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.+?```", re.DOTALL)
CODE_KW_RE = re.compile(r"(?:\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bimport\s+\w+|```)")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

WIKI_BOILERPLATE_RE = re.compile(r"(?:消歧义|重定向至|可以指[：:]|参见\s*==)")
MATH_REASONING_KEYWORDS: tuple[str, ...] = (
    "计算",
    "求解",
    "证明",
    "方程",
    "函数",
    "概率",
    "几何",
    "数列",
    "不等式",
    "推理",
    "逻辑",
    "推导",
    "物理",
    "化学",
    "\\frac",
    "\\sqrt",
)


def _strip_think(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = cleaned.replace("<answer>", "").replace("</answer>", "")
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


def _cjk_count(text: str) -> int:
    return len(CJK_RE.findall(text))


def _has_excessive_repetition(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    consec = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1] and len(lines[i]) >= 6:
            consec += 1
            if consec >= 3:
                return True
        else:
            consec = 1
    uniq = len(set(lines))
    return (len(lines) - uniq) / max(1, len(lines)) > 0.35


def _is_code_heavy(text: str) -> bool:
    return bool(CODE_FENCE_RE.search(text) or CODE_KW_RE.search(text))


def _is_math_reasoning(text: str) -> bool:
    hits = sum(1 for kw in MATH_REASONING_KEYWORDS if kw in text)
    if hits >= 2:
        return True
    return bool(hits == 1 and ("=" in text or "$" in text))


def _load_frozen_val_hashes(
    val_bins: tuple[Path, ...],
    near_dup_prefix: int = DEFAULT_NEAR_DUP_PREFIX,
    window_stride: int = 60,
) -> tuple[set[int], set[int], dict[str, int]]:
    """Build exact + sliding-window 120-char normalized prefix sets across frozen val bins."""
    exact: set[int] = set()
    prefix: set[int] = set()
    loaded_docs: dict[str, int] = {}
    for vb in val_bins:
        if not vb.is_file():
            print(f"[v12_supp] WARN: val bin missing, skipping decontam: {vb}", flush=True)
            continue
        cnt = 0
        for doc in iter_bin_docs(vb):
            raw = doc[:-1].astype(np.uint8).tobytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            norm = normalize_for_dedup(text)
            if not norm:
                continue
            exact.add(_digest64(norm.encode("utf-8")))
            n_len = len(norm)
            if n_len >= near_dup_prefix:
                for pos in range(0, n_len - near_dup_prefix + 1, max(1, window_stride)):
                    sub = norm[pos : pos + near_dup_prefix]
                    prefix.add(_digest64(sub.encode("utf-8")))
                tail = norm[n_len - near_dup_prefix :]
                prefix.add(_digest64(tail.encode("utf-8")))
            cnt += 1
        loaded_docs[str(vb)] = cnt
    print(
        f"[v12_supp] loaded val decontam: bins={len(loaded_docs)} "
        f"exact={len(exact)} prefix_windows={len(prefix)}",
        flush=True,
    )
    return exact, prefix, loaded_docs


def _iter_hf(
    name: str, *, config: str | None = None, split: str = "train"
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    if config:
        ds = load_dataset(name, config, split=split, streaming=True)
    else:
        ds = load_dataset(name, split=split, streaming=True)
    for row in ds:
        if isinstance(row, dict):
            yield row


_CFG: dict[str, str] = {"endpoint": "https://huggingface.co"}
_WIKI_FILES: tuple[str, ...] = tuple(
    f"20231101.zh/train-{i:05d}-of-00006.parquet" for i in range(6)
)
_OPENR1_FILES: tuple[str, ...] = tuple(f"data/train-{i:05d}-of-00010.parquet" for i in range(10))


def _iter_rows(
    repo: str, files: list[str] | tuple[str, ...], columns: list[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Download shard files one by one (resumable HF cache) and yield rows locally."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    for fname in files:
        print(f"[v12_supp] downloading shard {repo}:{fname}", flush=True)
        local = hf_hub_download(
            repo_id=repo,
            filename=fname,
            repo_type="dataset",
            endpoint=_CFG["endpoint"],
        )
        print(f"[v12_supp] shard ready {fname}", flush=True)
        if fname.endswith(".parquet"):
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            pf = pq.ParquetFile(local)
            use_cols = None
            if columns:
                have = set(pf.schema_arrow.names)
                use_cols = [c for c in columns if c in have] or None
            for batch in pf.iter_batches(batch_size=512, columns=use_cols):
                yield from batch.to_pylist()
        else:
            with open(local, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        yield obj


def _edu_files(repo: str) -> list[str]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    names = HfApi(endpoint=_CFG["endpoint"]).list_repo_files(repo, repo_type="dataset")
    files = [n for n in names if n.endswith((".parquet", ".jsonl"))]
    hi = [n for n in files if n.startswith("4_5/")]
    return sorted(hi) if hi else sorted(files)


class _BucketWriter:
    def __init__(
        self,
        *,
        name: str,
        path: Path,
        target_mb: float,
        bucket: str,
        kind: str,
        seen_exact: set[int],
        seen_prefix: set[int],
        rejected: Counter[str],
        max_chars: int = DEFAULT_MAX_CHARS,
        near_dup_prefix: int = DEFAULT_NEAR_DUP_PREFIX,
    ) -> None:
        self.name = name
        self.path = path
        self.target_bytes = int(max(0.0, target_mb) * 1024 * 1024)
        self.bucket = bucket
        self.kind = kind
        self.seen_exact = seen_exact
        self.seen_prefix = seen_prefix
        self.rejected = rejected
        self.max_chars = max_chars
        self.near_dup_prefix = near_dup_prefix
        self.written_bytes = 0
        self.written_docs = 0
        self.by_source_bytes: Counter[str] = Counter()
        self.by_source_docs: Counter[str] = Counter()
        self.next_log_bytes = 20 * 1024 * 1024
        self._fh: Any = None

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = str(obj.get("text") or "")
                    if not text:
                        continue
                    ed = _digest64(normalize_for_dedup(text).encode("utf-8"))
                    pd = prefix_digest64(text, self.near_dup_prefix)
                    self.seen_exact.add(ed)
                    if pd is not None:
                        self.seen_prefix.add(pd)
                    raw_len = len(text.encode("utf-8"))
                    self.written_bytes += raw_len
                    self.written_docs += 1
                    src = str(obj.get("source") or "existing")
                    self.by_source_bytes[src] += raw_len
                    self.by_source_docs[src] += 1
            while self.next_log_bytes <= self.written_bytes:
                self.next_log_bytes += 20 * 1024 * 1024
            print(
                f"[v12_supp] resume {self.name}: existing_mb={self.written_bytes / 1048576:.2f} "
                f"docs={self.written_docs}",
                flush=True,
            )

    @property
    def full(self) -> bool:
        return self.written_bytes >= self.target_bytes

    def open(self) -> None:
        if self._fh is None:
            self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def try_add(self, text: str, *, source: str, license_name: str, lang: str) -> bool:
        if self.full:
            return False
        reason = check_clean_doc(text, bucket=self.bucket, max_chars=self.max_chars)
        if reason is not None:
            self.rejected[f"{self.name}:{reason}"] += 1
            return False
        if _has_excessive_repetition(text):
            self.rejected[f"{self.name}:repetition"] += 1
            return False
        norm = normalize_for_dedup(text)
        ed = _digest64(norm.encode("utf-8"))
        if ed in self.seen_exact:
            self.rejected[f"{self.name}:exact_or_val_dup"] += 1
            return False
        pd = prefix_digest64(text, self.near_dup_prefix)
        if pd is not None and pd in self.seen_prefix:
            self.rejected[f"{self.name}:prefix_or_val_dup"] += 1
            return False
        # Commit doc
        self.seen_exact.add(ed)
        if pd is not None:
            self.seen_prefix.add(pd)
        rec = {
            "text": text,
            "bucket": self.bucket,
            "source": source,
            "license": license_name,
            "lang": lang,
            "kind": self.kind,
        }
        self.open()
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        raw_len = len(text.encode("utf-8"))
        self.written_bytes += raw_len
        self.written_docs += 1
        self.by_source_bytes[source] += raw_len
        self.by_source_docs[source] += 1
        if self.written_bytes >= self.next_log_bytes or self.full:
            mb = self.written_bytes / 1048576.0
            tgt = self.target_bytes / 1048576.0
            print(
                f"[v12_supp] {self.name}: {mb:.1f}/{tgt:.1f} MB "
                f"docs={self.written_docs} last_src={source}",
                flush=True,
            )
            while self.next_log_bytes <= self.written_bytes:
                self.next_log_bytes += 20 * 1024 * 1024
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "file": str(self.path),
            "bucket": self.bucket,
            "kind": self.kind,
            "target_mb": round(self.target_bytes / 1048576.0, 2),
            "written_mb": round(self.written_bytes / 1048576.0, 2),
            "written_bytes": self.written_bytes,
            "written_docs": self.written_docs,
            "by_source_mb": {k: round(v / 1048576.0, 2) for k, v in self.by_source_bytes.items()},
            "by_source_docs": dict(self.by_source_docs),
        }


def _extract_numeric_score(row: dict[str, Any]) -> float | None:
    for key in ("score", "edu_score", "quality_score", "int_score", "educational_score"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _fill_wiki(writer: _BucketWriter, errors: list[str]) -> None:
    if writer.full:
        return
    src_name = "wikimedia/wikipedia"
    cfg = "20231101.zh"
    print(f"[v12_supp] streaming {src_name} ({cfg}) -> {writer.name}", flush=True)
    try:
        for row in _iter_rows(src_name, _WIKI_FILES, columns=["title", "text"]):
            if writer.full:
                break
            title = str(row.get("title") or "").strip()
            body = str(row.get("text") or "").strip()
            if not body:
                continue
            text = f"{title}\n\n{body}" if title else body
            if len(text) < 200 or _cjk_count(text) < 60:
                continue
            if len(text) < 400 and WIKI_BOILERPLATE_RE.search(text):
                continue
            writer.try_add(text, source=f"{src_name}:{cfg}", license_name="CC-BY-SA-4.0", lang="zh")
    except Exception as exc:
        msg = f"wiki source {src_name}:{cfg} failed: {type(exc).__name__}: {exc}"
        print(f"[v12_supp] ERROR: {msg}", flush=True)
        errors.append(msg)
    finally:
        writer.close()


def _fill_edu(writer: _BucketWriter, errors: list[str]) -> None:
    if writer.full:
        return
    candidates = (
        ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "Apache-2.0"),
        ("BAAI/CCI3-HQ", None, "Apache-2.0"),
    )
    for src_name, _cfg, lic in candidates:
        if writer.full:
            break
        print(f"[v12_supp] streaming {src_name} -> {writer.name}", flush=True)
        scanned = 0
        added_here = 0
        try:
            for row in _iter_rows(src_name, _edu_files(src_name)):
                if writer.full:
                    break
                scanned += 1
                if scanned >= 2000 and added_here == 0:
                    print(
                        f"[v12_supp] WARN: {src_name} yielded 0 accepted docs in first 2000 rows; "
                        f"switching fallback. keys={list(row.keys())}",
                        flush=True,
                    )
                    break
                score = _extract_numeric_score(row)
                if score is not None and (
                    (score > 1.0 and score < 3.0) or (score <= 1.0 and score < 0.5)
                ):
                    continue
                raw = str(
                    row.get("text") or row.get("content") or row.get("document") or ""
                ).strip()
                if len(raw) < 250 or _cjk_count(raw) < 80:
                    continue
                if writer.try_add(raw, source=src_name, license_name=lic, lang="zh"):
                    added_here += 1
        except Exception as exc:
            msg = f"edu source {src_name} failed: {type(exc).__name__}: {exc}"
            print(f"[v12_supp] ERROR: {msg}", flush=True)
            errors.append(msg)
    writer.close()


def _fill_r1_zh_pair(
    math_writer: _BucketWriter,
    qa_writer: _BucketWriter,
    errors: list[str],
) -> None:
    if math_writer.full and qa_writer.full:
        return
    src_name = "Congliu/Chinese-DeepSeek-R1-Distill-data-110k"
    print(f"[v12_supp] streaming {src_name} -> math + qa", flush=True)
    try:
        for row in _iter_rows(src_name, ["distill_r1_110k.jsonl"]):
            if math_writer.full and qa_writer.full:
                break
            q = str(row.get("instruction") or row.get("input") or row.get("question") or "").strip()
            a = _strip_think(
                str(row.get("output") or row.get("response") or row.get("content") or "")
            )
            if not q or not a:
                continue
            text = f"问：{q}\n答：{a}"
            if len(text) < 120 or _cjk_count(text) < 40:
                continue
            if _is_code_heavy(text):
                continue
            if _is_math_reasoning(text):
                if not math_writer.full:
                    math_writer.try_add(text, source=src_name, license_name="Apache-2.0", lang="zh")
            else:
                if not qa_writer.full:
                    qa_writer.try_add(text, source=src_name, license_name="Apache-2.0", lang="zh")
    except Exception as exc:
        msg = f"r1_zh source {src_name} failed: {type(exc).__name__}: {exc}"
        print(f"[v12_supp] ERROR: {msg}", flush=True)
        errors.append(msg)
    finally:
        math_writer.close()
        qa_writer.close()


def _topup_math_openr1(math_writer: _BucketWriter, errors: list[str]) -> None:
    if math_writer.full:
        return
    src_name = "open-r1/OpenR1-Math-220k"
    print(f"[v12_supp] top-up streaming {src_name} -> {math_writer.name}", flush=True)
    try:
        for row in _iter_rows(src_name, _OPENR1_FILES, columns=["problem", "solution"]):
            if math_writer.full:
                break
            q = str(row.get("problem") or row.get("question") or "").strip()
            sol = row.get("solution") or row.get("answer") or ""
            if isinstance(sol, list):
                sol = sol[0] if sol else ""
            a = _strip_think(str(sol))
            if not q or not a:
                continue
            text = f"Question: {q}\nSolution:\n{a}"
            if len(text) < 100 or _is_code_heavy(text):
                continue
            math_writer.try_add(text, source=src_name, license_name="Apache-2.0", lang="en")
    except Exception as exc:
        msg = f"math top-up {src_name} failed: {type(exc).__name__}: {exc}"
        print(f"[v12_supp] ERROR: {msg}", flush=True)
        errors.append(msg)
    finally:
        math_writer.close()


def _format_conversations(msgs: Any) -> str:
    if not isinstance(msgs, list) or not msgs:
        return ""
    parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("from") or m.get("role") or "").lower()
        content = _strip_think(str(m.get("value") or m.get("content") or ""))
        if not content or role == "system":
            continue
        if role in ("human", "user"):
            parts.append(f"问：{content}")
        elif role in ("gpt", "assistant"):
            parts.append(f"答：{content}")
    return "\n".join(parts)


def _topup_qa_infinity(qa_writer: _BucketWriter, errors: list[str]) -> None:
    if qa_writer.full:
        return
    src_name = "BAAI/Infinity-Instruct"
    for cfg in ("7M_core", "0625", "3M"):
        if qa_writer.full:
            break
        print(f"[v12_supp] top-up streaming {src_name} ({cfg}) -> {qa_writer.name}", flush=True)
        try:
            for row in _iter_hf(src_name, config=cfg, split="train"):
                if qa_writer.full:
                    break
                text = _format_conversations(row.get("conversations") or row.get("messages"))
                if len(text) < 120 or _cjk_count(text) < 40:
                    continue
                if _is_code_heavy(text):
                    continue
                qa_writer.try_add(
                    text, source=f"{src_name}:{cfg}", license_name="Apache-2.0", lang="zh"
                )
        except Exception as exc:
            msg = f"qa top-up {src_name}:{cfg} failed: {type(exc).__name__}: {exc}"
            print(f"[v12_supp] ERROR: {msg}", flush=True)
            errors.append(msg)
    qa_writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and clean v12 high-quality Chinese/bilingual supplement corpora."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/v12_high_quality_supplement"))
    parser.add_argument("--hf-endpoint", type=str, default="https://huggingface.co")
    parser.add_argument("--wiki-mb", type=float, default=250.0)
    parser.add_argument("--edu-mb", type=float, default=250.0)
    parser.add_argument("--math-mb", type=float, default=150.0)
    parser.add_argument("--qa-mb", type=float, default=150.0)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--near-dup-prefix", type=int, default=DEFAULT_NEAR_DUP_PREFIX)
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
        _CFG["endpoint"] = args.hf_endpoint
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_exact, seen_prefix, val_docs = _load_frozen_val_hashes(
        DEFAULT_FROZEN_VAL_BINS, near_dup_prefix=args.near_dup_prefix
    )
    rejected: Counter[str] = Counter()
    errors: list[str] = []

    wiki_w = _BucketWriter(
        name="zh_wiki_knowledge",
        path=out_dir / "zh_wiki_knowledge.jsonl",
        target_mb=args.wiki_mb,
        bucket="wiki_zh",
        kind="prose",
        seen_exact=seen_exact,
        seen_prefix=seen_prefix,
        rejected=rejected,
        max_chars=args.max_chars,
        near_dup_prefix=args.near_dup_prefix,
    )
    edu_w = _BucketWriter(
        name="zh_edu_textbook",
        path=out_dir / "zh_edu_textbook.jsonl",
        target_mb=args.edu_mb,
        bucket="edu_zh",
        kind="prose",
        seen_exact=seen_exact,
        seen_prefix=seen_prefix,
        rejected=rejected,
        max_chars=args.max_chars,
        near_dup_prefix=args.near_dup_prefix,
    )
    math_w = _BucketWriter(
        name="zh_math_logic_reasoning",
        path=out_dir / "zh_math_logic_reasoning.jsonl",
        target_mb=args.math_mb,
        bucket="math_logic_zh",
        kind="math_reasoning",
        seen_exact=seen_exact,
        seen_prefix=seen_prefix,
        rejected=rejected,
        max_chars=args.max_chars,
        near_dup_prefix=args.near_dup_prefix,
    )
    qa_w = _BucketWriter(
        name="zh_clean_qa_commonsense",
        path=out_dir / "zh_clean_qa_commonsense.jsonl",
        target_mb=args.qa_mb,
        bucket="clean_qa_zh",
        kind="qa",
        seen_exact=seen_exact,
        seen_prefix=seen_prefix,
        rejected=rejected,
        max_chars=args.max_chars,
        near_dup_prefix=args.near_dup_prefix,
    )

    _fill_wiki(wiki_w, errors)
    _fill_edu(edu_w, errors)
    _fill_r1_zh_pair(math_w, qa_w, errors)
    _topup_math_openr1(math_w, errors)

    manifest = {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "hf_endpoint": args.hf_endpoint,
        "frozen_val_decontam_docs": val_docs,
        "max_chars": args.max_chars,
        "near_dup_prefix": args.near_dup_prefix,
        "buckets": {
            "zh_wiki_knowledge": wiki_w.summary(),
            "zh_edu_textbook": edu_w.summary(),
            "zh_math_logic_reasoning": math_w.summary(),
            "zh_clean_qa_commonsense": qa_w.summary(),
        },
        "total_written_mb": round(
            (wiki_w.written_bytes + edu_w.written_bytes + math_w.written_bytes + qa_w.written_bytes)
            / 1048576.0,
            2,
        ),
        "total_written_docs": (
            wiki_w.written_docs + edu_w.written_docs + math_w.written_docs + qa_w.written_docs
        ),
        "rejected_counts": dict(sorted(rejected.items())),
        "errors": errors,
    }
    manifest_path = out_dir / "supplement_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v12_supp] DONE manifest={manifest_path}", flush=True)
    print(json.dumps(manifest, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
