"""Clean, deduplicate, and reconstruct local corpora into high-density 态极 v7 streams.

Strictly removes `\n\n` & escaped `\\n`, strips external-model personas, filters out
kindergarten-dialogue & web-novel spam, guarantees zero train/val overlap, and NEVER reads
any `holdout`, `check`, or `final` directories/files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training.n38_2_02_pretrain_native_zh import (
    _atomic_write_json,
    _cjk_ratio,
)  # noqa: E402
from scripts.training.pack_native_zh_bin import _clean_pretrain_text  # noqa: E402

OUT_DIR = ROOT / "data" / "taiji_corpus_v7"

_FORBIDDEN_PATH_TOKENS = ("holdout", "check", "final")

_KID_MARKERS = (
    "小朋友",
    "小明",
    "小红",
    "小丽",
    "小强",
    "小芳",
    "小刚",
    "小华",
    "周老师",
    "李老师",
    "王老师",
    "老师：",
    "同学们，今天我们",
    "柔煦",
    "翔平",
)

_NOVEL_MARKERS = (
    "穿成",
    "病娇",
    "霸总",
    "系统绑定",
    "重生",
    "修仙",
    "穿越到",
    "男主",
    "女主",
    "王爷",
    "嫡女",
    "庶女",
    "皇上",
    "贵妃",
    "废柴",
    "金手指",
    "无弹窗",
    "最新章节",
)
_NOVEL_CHAPTER_RE = re.compile(r"第[一二三四五六七八九十百千万零0-9]{1,7}章")

_PERSONA_MARKERS = (
    "You are Codex",
    "based on GPT",
    "ChatGPT",
    "OpenAI",
    "Anthropic",
    "DeepSeek",
    "Qwen",
    "通义千问",
    "文心一言",
    "You are Claude",
    "I am Claude",
    "【系统】You are",
    "as an AI language model",
    "作为一个人工智能助手",
)

_PREFERRED_KNOWLEDGE_SOURCES = {
    "CCI3",
    "IndustryCorpus",
    "ChineseWebText",
    "SkyPile",
    "WuDao",
    "WanJuan",
    "MiChao",
}

_AGENT_DROP_LINE_SUBSTRS = (
    "You are Codex",
    "based on GPT",
    "Claude",
    "ChatGPT",
    "OpenAI",
    "Anthropic",
    "【系统】",
    "【用户】",
    "【续·承接上文】",
    "【工具结果】",
    "Execution output of [",
    "<system>",
    "</system>",
)


def _assert_safe_path(path: Path) -> None:
    low = path.as_posix().lower()
    for tok in _FORBIDDEN_PATH_TOKENS:
        if f"/{tok}" in low or f"{tok}_" in low or f"_{tok}" in low:
            raise PermissionError(f"Refusing restricted path: {path}")


def _digest16(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _clean_doc_common(raw_txt: str, *, min_zh: float, min_len: int, max_len: int) -> str | None:
    if "\ufffd" in raw_txt:
        return None
    if any(p in raw_txt for p in _PERSONA_MARKERS):
        return None
    if any(k in raw_txt for k in _KID_MARKERS):
        return None
    if any(n in raw_txt for n in _NOVEL_MARKERS) or _NOVEL_CHAPTER_RE.search(raw_txt):
        return None

    cleaned = _clean_pretrain_text(raw_txt, single_newline=True)
    if cleaned is None:
        return None
    if len(cleaned) < min_len or len(cleaned) > max_len:
        return None
    if "\n\n" in cleaned or "\\n" in cleaned or "\ufffd" in cleaned:
        return None
    if any(p in cleaned for p in _PERSONA_MARKERS):
        return None
    if min_zh > 0.0 and _cjk_ratio(cleaned) < min_zh:
        return None
    lf_ratio = cleaned.count("\n") / float(max(1, len(cleaned)))
    if lf_ratio > 0.035:
        return None
    return cleaned


def _extract_clean_agent_code(raw_txt: str) -> str | None:
    """Strip agent/tool wrappers & model personas, keeping clean technical/code paragraphs."""
    norm = (
        raw_txt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    if any(p in norm for p in _PERSONA_MARKERS):
        norm = "\n".join(
            ln for ln in norm.split("\n") if not any(sub in ln for sub in _AGENT_DROP_LINE_SUBSTRS)
        )
    else:
        norm = "\n".join(
            ln for ln in norm.split("\n") if not any(sub in ln for sub in _AGENT_DROP_LINE_SUBSTRS)
        )

    code_blocks = re.findall(r"```(?:python|py)?\n(.*?)```", norm, flags=re.DOTALL | re.IGNORECASE)
    kept_blocks: list[str] = []
    for blk in code_blocks:
        lines = [ln.rstrip() for ln in blk.split("\n") if ln.strip()]
        if 4 <= len(lines) <= 45 and ("def " in blk or "class " in blk or "return " in blk):
            joined = "\n".join(lines)
            if not any(p in joined for p in _PERSONA_MARKERS) and len(joined) >= 80:
                kept_blocks.append(joined)
    if not kept_blocks:
        return None
    merged = re.sub(r"\n+", "\n", "\n".join(kept_blocks[:2])).strip()
    if len(merged) < 100 or len(merged) > 3000:
        return None
    if "\ufffd" in merged or "\\n" in merged or any(p in merged for p in _PERSONA_MARKERS):
        return None
    return f"代码实现示例：\n{merged}"


def _write_clean_stream(
    src_specs: list[tuple[Path, str]],
    out_path: Path,
    *,
    target_mb: float,
    seen_hashes: set[str],
    min_zh: float,
    min_score: float,
    min_len: int = 120,
    max_len: int = 8000,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    target_bytes = int(round(float(target_mb) * 1024.0 * 1024.0))

    written_bytes = 0
    docs_kept = 0
    docs_scanned = 0
    dropped_reasons: Counter[str] = Counter()
    sources_used: Counter[str] = Counter()

    with tmp_path.open("w", encoding="utf-8") as out_f:
        for src_path, mode in src_specs:
            _assert_safe_path(src_path)
            if not src_path.exists() or written_bytes >= target_bytes:
                continue
            with src_path.open("r", encoding="utf-8", errors="replace") as in_f:
                for line in in_f:
                    if written_bytes >= target_bytes:
                        break
                    s_line = line.strip()
                    if not s_line:
                        continue
                    docs_scanned += 1
                    try:
                        obj = json.loads(s_line)
                    except json.JSONDecodeError:
                        dropped_reasons["bad_json"] += 1
                        continue
                    raw_txt = str(obj.get("text") or obj.get("content") or "")
                    if not raw_txt:
                        dropped_reasons["empty"] += 1
                        continue

                    src_tag = str(obj.get("source") or src_path.parent.name)
                    if mode == "zh_v2":
                        sc = float(obj.get("score") or 0.0)
                        eff_min = (
                            min_score
                            if src_tag in _PREFERRED_KNOWLEDGE_SOURCES
                            else max(min_score, 0.935)
                        )
                        if sc < eff_min:
                            dropped_reasons["low_score"] += 1
                            continue
                        cleaned = _clean_doc_common(
                            raw_txt, min_zh=min_zh, min_len=min_len, max_len=max_len
                        )
                    elif mode == "agent_code":
                        cleaned = _extract_clean_agent_code(raw_txt)
                    else:
                        cleaned = _clean_doc_common(
                            raw_txt, min_zh=min_zh, min_len=min_len, max_len=max_len
                        )

                    if cleaned is None:
                        dropped_reasons["filtered"] += 1
                        continue
                    dig = _digest16(cleaned)
                    if dig in seen_hashes:
                        dropped_reasons["duplicate"] += 1
                        continue
                    seen_hashes.add(dig)

                    rec = {
                        "id": dig,
                        "source": src_tag,
                        "lang": "zh",
                        "kind": "code" if mode == "agent_code" else "knowledge",
                        "text": cleaned,
                    }
                    encoded = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                    out_f.write(encoded.decode("utf-8"))
                    written_bytes += len(encoded)
                    docs_kept += 1
                    sources_used[src_tag] += 1

    os.replace(tmp_path, out_path)
    return {
        "out_path": str(out_path),
        "bytes": int(written_bytes),
        "mb": round(written_bytes / (1024.0 * 1024.0), 2),
        "docs_kept": docs_kept,
        "docs_scanned": docs_scanned,
        "top_sources": dict(sources_used.most_common(10)),
        "dropped": dict(dropped_reasons),
    }


def reconstruct_corpus_v7(
    *,
    knowledge_train_mb: float = 540.0,
    reasoning_code_train_mb: float = 200.0,
    knowledge_val_mb: float = 6.0,
    reasoning_val_mb: float = 3.0,
    min_score: float = 0.92,
) -> dict[str, Any]:
    """Build train/val-disjoint clean v7 Chinese JSONL pools on local disk."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()

    # Pack validation pools FIRST into `seen_hashes` so zero validation doc can leak into train.
    zh_val_stat = _write_clean_stream(
        [(ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "val.jsonl", "zh_v2")],
        OUT_DIR / "zh_knowledge_val.jsonl",
        target_mb=knowledge_val_mb,
        seen_hashes=seen_hashes,
        min_zh=0.65,
        min_score=min_score,
        min_len=150,
    )
    rc_val_stat = _write_clean_stream(
        [(ROOT / "data" / "taiji_curated_v1_clean" / "zh" / "val.jsonl", "zh_clean")],
        OUT_DIR / "zh_reasoning_code_val.jsonl",
        target_mb=reasoning_val_mb,
        seen_hashes=seen_hashes,
        min_zh=0.60,
        min_score=0.0,
        min_len=100,
    )

    zh_train_stat = _write_clean_stream(
        [(ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "train.jsonl", "zh_v2")],
        OUT_DIR / "zh_knowledge_train.jsonl",
        target_mb=knowledge_train_mb,
        seen_hashes=seen_hashes,
        min_zh=0.65,
        min_score=min_score,
        min_len=150,
    )

    # Reasoning + clean code stream: mix non-kid simple_zh/shared_core, curated zh, and pure agent Python code.
    rc_part_zh = _write_clean_stream(
        [
            (ROOT / "data" / "simple_zh" / "shared_core.jsonl", "zh_clean"),
            (ROOT / "data" / "taiji_curated_v1_clean" / "zh" / "train.jsonl", "zh_clean"),
        ],
        OUT_DIR / "_tmp_rc_zh.jsonl",
        target_mb=reasoning_code_train_mb * 0.72,
        seen_hashes=seen_hashes,
        min_zh=0.60,
        min_score=0.0,
        min_len=100,
    )
    rc_part_code = _write_clean_stream(
        [(ROOT / "data" / "taiji_curated_v1_clean" / "agent" / "train.jsonl", "agent_code")],
        OUT_DIR / "_tmp_rc_code.jsonl",
        target_mb=reasoning_code_train_mb * 0.28,
        seen_hashes=seen_hashes,
        min_zh=0.0,
        min_score=0.0,
        min_len=100,
    )

    rc_train_path = OUT_DIR / "zh_reasoning_code_train.jsonl"
    rc_tmp = rc_train_path.with_name(f".{rc_train_path.name}.{os.getpid()}.tmp")
    with rc_tmp.open("w", encoding="utf-8") as out_f:
        for part in (OUT_DIR / "_tmp_rc_zh.jsonl", OUT_DIR / "_tmp_rc_code.jsonl"):
            if part.exists():
                with part.open("r", encoding="utf-8") as in_f:
                    for ln in in_f:
                        out_f.write(ln)
                part.unlink()
    os.replace(rc_tmp, rc_train_path)

    rc_train_bytes = int(rc_train_path.stat().st_size)
    manifest = {
        "schema": "taiji-corpus-v7-reconstruction-v1",
        "zero_holdout_check_final": True,
        "zh_knowledge_val": zh_val_stat,
        "zh_reasoning_code_val": rc_val_stat,
        "zh_knowledge_train": zh_train_stat,
        "zh_reasoning_code_train": {
            "out_path": str(rc_train_path),
            "bytes": rc_train_bytes,
            "mb": round(rc_train_bytes / (1024.0 * 1024.0), 2),
            "docs_kept": int(rc_part_zh["docs_kept"]) + int(rc_part_code["docs_kept"]),
            "zh_part": rc_part_zh,
            "code_part": rc_part_code,
        },
        "total_unique_hashes": len(seen_hashes),
    }
    _atomic_write_json(OUT_DIR / "manifest.json", manifest)
    return manifest


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Reconstruct clean 态极 v7 local corpora.")
    ap.add_argument("--knowledge-train-mb", type=float, default=540.0)
    ap.add_argument("--reasoning-code-train-mb", type=float, default=200.0)
    ap.add_argument("--knowledge-val-mb", type=float, default=6.0)
    ap.add_argument("--reasoning-val-mb", type=float, default=3.0)
    ap.add_argument("--min-score", type=float, default=0.92)
    args = ap.parse_args()

    res = reconstruct_corpus_v7(
        knowledge_train_mb=float(args.knowledge_train_mb),
        reasoning_code_train_mb=float(args.reasoning_code_train_mb),
        knowledge_val_mb=float(args.knowledge_val_mb),
        reasoning_val_mb=float(args.reasoning_val_mb),
        min_score=float(args.min_score),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
