"""Refined 16-hour Colab L4 corpus builder (`taiji_corpus_v7_1` -> `train_v7_1_clean.bin`).

Improvements over v7:
1. Hard-truncates WeChat / marketing / promo footers (`— END —`, `往期文章推送`,
   `关注我的微信公众号`, `(点击文字即可阅读)`, etc.) instead of keeping trailing spam.
2. Caps `Tele` share at <= 30% of `zh_knowledge_train` (and raises Tele score floor to 0.95),
   prioritizing higher-density encyclopedic/STEM/news sources (CCI3, SkyPile, IndustryCorpus,
   ChineseWebText, WanJuan, WuDao, MiChao).
3. Replaces AI-slop `simple_zh` stories and classroom roleplay scripts with clean Python code
   blocks (zero external personas, zero `[已截断]` markers).
4. Sizes packed output to ~1.61B uint16 tokens (`1536 MiB` tokens / `3.00 GiB` `.bin`) for
   a full ~16-hour Colab L4 run (~100 MB/h) with ~1x pass and keeps `authored_core_zh` at
   0.4% doc weight (~8x anchor repetition instead of ~30x).
5. Strictly enforces zero `\\n\\n`, zero literal `\\\\n`, zero `holdout/check/final` reads,
   and zero train/val overlap.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training.n38_2_02_pretrain_native_zh import (  # noqa: E402
    _atomic_write_json,
    _cjk_ratio,
)
from scripts.training.pack_native_zh_bin import (  # noqa: E402
    _clean_pretrain_text,
    pack_native_zh_bin,
)
from scripts.training.reconstruct_taiji_corpus_v7 import (  # noqa: E402
    _AGENT_DROP_LINE_SUBSTRS,
    _FORBIDDEN_PATH_TOKENS,
    _KID_MARKERS,
    _NOVEL_CHAPTER_RE,
    _NOVEL_MARKERS,
    _PERSONA_MARKERS,
    _PREFERRED_KNOWLEDGE_SOURCES,
)

OUT_DIR = ROOT / "data" / "taiji_corpus_v7_1"
BUNDLE_DIR = ROOT / "data" / "colab_l4_bundle"

_TAIL_CUT_RE = re.compile(
    r"(?:"
    r"^[—\-_=*·•/\s]*end[—\-_=*·•/\s]*$"
    r"|往期文章推送|往期精彩|往期回顾|往期推荐|精彩推荐|延伸阅读|相关阅读|猜你喜欢"
    r"|相关文章\s*[：:]?$"
    r"|点击文字即可阅读|点击上方|点击下方|长按识别|长按二维码|扫码关注|扫描二维码"
    r"|关注.{0,8}公众号|微信公众号\s*[：:]|回复\s*[\"“][^\"”]{1,16}[\"”].{0,16}(?:送你|获取|领取)"
    r"|后台回复|欢迎原创科普文章|原文章标题\s*[：:]|免责声明\s*[：:]?|版权声明\s*[：:]?|版权归原作者"
    r"|热辣女主播|嫂子夜话|小护士秘密|推荐你加入《"
    r")",
    flags=re.IGNORECASE,
)

_LOW_VALUE_MARKERS = (
    "证明你过得很好",
    "经典感悟",
    "中4个以上",
    "深度好文",
    "越没本事的男人",
    "模拟课程",
    "课前预热",
    "课程模拟",
    "角色设定：",
    "［已截断］",
    "[已截断]",
    "关注我的微信公众号",
)


def _assert_safe_path(path: Path) -> None:
    low = path.as_posix().lower()
    for tok in _FORBIDDEN_PATH_TOKENS:
        if f"/{tok}" in low or f"{tok}_" in low or f"_{tok}" in low:
            raise PermissionError(f"Refusing restricted path: {path}")


def _digest16(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _strip_promo_tail(raw_txt: str) -> str:
    """Truncate WeChat / marketing / footer lines and everything following them."""
    norm = (
        raw_txt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    lines = norm.split("\n")
    kept: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s and _TAIL_CUT_RE.search(s):
            break
        kept.append(ln)
    return "\n".join(kept)


def _clean_knowledge_doc(raw_txt: str, *, min_zh: float, min_len: int, max_len: int) -> str | None:
    if "\ufffd" in raw_txt:
        return None
    if any(p in raw_txt for p in _PERSONA_MARKERS):
        return None
    if any(k in raw_txt for k in _KID_MARKERS):
        return None
    if any(n in raw_txt for n in _NOVEL_MARKERS) or _NOVEL_CHAPTER_RE.search(raw_txt):
        return None

    trimmed = _strip_promo_tail(raw_txt)
    if any(m in trimmed for m in _LOW_VALUE_MARKERS):
        return None

    cleaned = _clean_pretrain_text(trimmed, single_newline=True)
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


def _extract_clean_code_v7_1(raw_txt: str) -> str | None:
    """Extract clean, non-truncated Python code blocks from agent trajectories."""
    norm = (
        raw_txt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    norm = "\n".join(
        ln for ln in norm.split("\n") if not any(sub in ln for sub in _AGENT_DROP_LINE_SUBSTRS)
    )
    code_blocks = re.findall(r"```(?:python|py)\n(.*?)```", norm, flags=re.DOTALL | re.IGNORECASE)
    kept_blocks: list[str] = []
    for blk in code_blocks:
        if "已截断" in blk or "\ufffd" in blk:
            continue
        lines = [ln.rstrip() for ln in blk.split("\n") if ln.strip()]
        if 4 <= len(lines) <= 80 and (
            "def " in blk or "class " in blk or "return " in blk or "import " in blk
        ):
            joined = "\n".join(lines)
            if not any(p in joined for p in _PERSONA_MARKERS) and len(joined) >= 80:
                kept_blocks.append(joined)
    if not kept_blocks:
        return None
    merged = re.sub(r"\n+", "\n", "\n".join(kept_blocks[:3])).strip()
    if len(merged) < 100 or len(merged) > 4500:
        return None
    if "\ufffd" in merged or "\\n" in merged or "已截断" in merged:
        return None
    if any(p in merged for p in _PERSONA_MARKERS):
        return None
    return f"代码实现示例：\n{merged}"


def _write_balanced_knowledge_stream(
    src_path: Path,
    out_path: Path,
    *,
    target_mb: float,
    seen_hashes: set[str],
    min_zh: float = 0.65,
    preferred_min_score: float = 0.88,
    tele_min_score: float = 0.95,
    max_tele_fraction: float = 0.30,
    min_len: int = 150,
    max_len: int = 8000,
) -> dict[str, Any]:
    _assert_safe_path(src_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    target_bytes = int(round(float(target_mb) * 1024.0 * 1024.0))
    tele_cap_bytes = int(round(target_bytes * float(max_tele_fraction)))

    written_bytes = 0
    tele_bytes = 0
    docs_kept = 0
    docs_scanned = 0
    dropped_reasons: Counter[str] = Counter()
    sources_used: Counter[str] = Counter()
    sources_bytes: Counter[str] = Counter()

    with (
        tmp_path.open("w", encoding="utf-8") as out_f,
        src_path.open("r", encoding="utf-8", errors="replace") as in_f,
    ):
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
            sc = float(obj.get("score") or 0.0)
            is_pref = src_tag in _PREFERRED_KNOWLEDGE_SOURCES
            if is_pref:
                if sc < preferred_min_score:
                    dropped_reasons["low_score_pref"] += 1
                    continue
            else:
                if tele_bytes >= tele_cap_bytes:
                    dropped_reasons["tele_capped"] += 1
                    continue
                if sc < tele_min_score:
                    dropped_reasons["low_score_tele"] += 1
                    continue

            cleaned = _clean_knowledge_doc(raw_txt, min_zh=min_zh, min_len=min_len, max_len=max_len)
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
                "kind": "knowledge",
                "text": cleaned,
            }
            encoded = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
            rec_len = len(encoded)
            if not is_pref and tele_bytes + rec_len > tele_cap_bytes:
                dropped_reasons["tele_capped"] += 1
                continue
            out_f.write(encoded.decode("utf-8"))
            written_bytes += rec_len
            if not is_pref:
                tele_bytes += rec_len
            docs_kept += 1
            sources_used[src_tag] += 1
            sources_bytes[src_tag] += rec_len

    os.replace(tmp_path, out_path)
    return {
        "out_path": str(out_path),
        "bytes": int(written_bytes),
        "mb": round(written_bytes / (1024.0 * 1024.0), 2),
        "docs_kept": docs_kept,
        "docs_scanned": docs_scanned,
        "tele_bytes_fraction": round(tele_bytes / float(max(1, written_bytes)), 4),
        "top_sources_docs": dict(sources_used.most_common(12)),
        "top_sources_mb": {
            k: round(v / (1024.0 * 1024.0), 2) for k, v in sources_bytes.most_common(12)
        },
        "dropped": dict(dropped_reasons),
    }


def _write_code_stream(
    src_path: Path,
    out_path: Path,
    *,
    target_mb: float,
    seen_hashes: set[str],
) -> dict[str, Any]:
    _assert_safe_path(src_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    target_bytes = int(round(float(target_mb) * 1024.0 * 1024.0))

    written_bytes = 0
    docs_kept = 0
    docs_scanned = 0
    dropped_reasons: Counter[str] = Counter()
    sources_used: Counter[str] = Counter()

    with (
        tmp_path.open("w", encoding="utf-8") as out_f,
        src_path.open("r", encoding="utf-8", errors="replace") as in_f,
    ):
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
            cleaned = _extract_clean_code_v7_1(raw_txt)
            if cleaned is None:
                dropped_reasons["filtered"] += 1
                continue
            dig = _digest16(cleaned)
            if dig in seen_hashes:
                dropped_reasons["duplicate"] += 1
                continue
            seen_hashes.add(dig)

            src_tag = str(obj.get("source") or src_path.parent.name)
            rec = {
                "id": dig,
                "source": src_tag,
                "lang": "zh",
                "kind": "code",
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
        "top_sources_docs": dict(sources_used.most_common(10)),
        "dropped": dict(dropped_reasons),
    }


def _audit_packed_bin(train_bin: Path, val_bin: Path) -> dict[str, Any]:
    """Sample head/mid/tail of packed train bin + full val bin for quality verification."""
    val_arr = np.fromfile(val_bin, dtype=np.uint16)
    val_docs_raw: list[bytes] = []
    cur = bytearray()
    for tok in val_arr.tolist():
        if tok == 256:
            if cur:
                val_docs_raw.append(bytes(cur))
                cur.clear()
        elif tok < 256:
            cur.append(tok)
    if cur:
        val_docs_raw.append(bytes(cur))

    val_hashes: set[str] = set()
    val_lf2 = 0
    val_lit_n = 0
    val_promo = 0
    val_bad_utf8 = 0
    for b in val_docs_raw:
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            val_bad_utf8 += 1
            continue
        val_hashes.add(_digest16(s))
        if "\n\n" in s:
            val_lf2 += 1
        if "\\n" in s:
            val_lit_n += 1
        if _TAIL_CUT_RE.search(s):
            val_promo += 1

    # Sample 3 slices (head, mid, tail) of 6M tokens each from train_bin
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
    n_tok = int(train_mm.size)
    slice_len = min(6_000_000, n_tok)
    offsets = [0, max(0, (n_tok - slice_len) // 2), max(0, n_tok - slice_len)]
    sample_docs = 0
    sample_lf2 = 0
    sample_lit_n = 0
    sample_promo = 0
    sample_overlap = 0
    sample_snippets: list[str] = []

    for off in offsets:
        chunk = train_mm[off : off + slice_len].tolist()
        # Skip partial first & last doc in slice
        eos_positions = [i for i, t in enumerate(chunk) if t == 256]
        if len(eos_positions) < 2:
            continue
        for a, b_idx in zip(eos_positions[:-1], eos_positions[1:], strict=True):
            doc_bytes = bytes(t for t in chunk[a + 1 : b_idx] if t < 256)
            if not doc_bytes:
                continue
            try:
                s = doc_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue
            sample_docs += 1
            if "\n\n" in s:
                sample_lf2 += 1
            if "\\n" in s:
                sample_lit_n += 1
            if _TAIL_CUT_RE.search(s):
                sample_promo += 1
            if _digest16(s) in val_hashes:
                sample_overlap += 1
            if len(sample_snippets) < 6 and sample_docs % 500 == 1:
                sample_snippets.append(s[:160].replace("\n", " ↵ "))

    return {
        "val_tokens": int(val_arr.size),
        "val_docs": len(val_docs_raw),
        "val_lf2_docs": val_lf2,
        "val_literal_bslash_n_docs": val_lit_n,
        "val_promo_tail_docs": val_promo,
        "val_bad_utf8_docs": val_bad_utf8,
        "train_tokens": n_tok,
        "train_sample_docs": sample_docs,
        "train_sample_lf2_docs": sample_lf2,
        "train_sample_literal_bslash_n_docs": sample_lit_n,
        "train_sample_promo_tail_docs": sample_promo,
        "train_sample_vs_val_overlap": sample_overlap,
        "sample_snippets": sample_snippets,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    ap = argparse.ArgumentParser(description="Build refined 16h Colab L4 corpus v7.1.")
    ap.add_argument("--knowledge-train-mb", type=float, default=1650.0)
    ap.add_argument("--code-train-mb", type=float, default=120.0)
    ap.add_argument("--knowledge-val-mb", type=float, default=10.0)
    ap.add_argument("--code-val-mb", type=float, default=2.0)
    ap.add_argument("--pack-train-mb", type=float, default=1536.0)
    ap.add_argument("--max-val-bytes", type=int, default=1_000_000)
    ap.add_argument("--max-tele-fraction", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=202612031)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()

    print("[v7.1] Step 1/5: Building validation streams (val-first hash reservation)...")
    zh_val_stat = _write_balanced_knowledge_stream(
        ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "val.jsonl",
        OUT_DIR / "zh_knowledge_val.jsonl",
        target_mb=args.knowledge_val_mb,
        seen_hashes=seen_hashes,
        max_tele_fraction=args.max_tele_fraction,
    )
    print(
        f"  zh_knowledge_val: {zh_val_stat['docs_kept']} docs, {zh_val_stat['mb']} MB, tele={zh_val_stat['tele_bytes_fraction']}"
    )

    code_val_stat = _write_code_stream(
        ROOT / "data" / "taiji_curated_v1_clean" / "agent" / "val.jsonl",
        OUT_DIR / "zh_code_val.jsonl",
        target_mb=args.code_val_mb,
        seen_hashes=seen_hashes,
    )
    print(f"  zh_code_val: {code_val_stat['docs_kept']} docs, {code_val_stat['mb']} MB")

    print(
        "[v7.1] Step 2/5: Building refined zh_knowledge_train (Tele capped <= 30%, promo tail truncated)..."
    )
    zh_train_stat = _write_balanced_knowledge_stream(
        ROOT / "data" / "clean_ultrafineweb" / "zh_v2" / "train.jsonl",
        OUT_DIR / "zh_knowledge_train.jsonl",
        target_mb=args.knowledge_train_mb,
        seen_hashes=seen_hashes,
        max_tele_fraction=args.max_tele_fraction,
    )
    print(
        f"  zh_knowledge_train: {zh_train_stat['docs_kept']} docs, {zh_train_stat['mb']} MB, "
        f"tele={zh_train_stat['tele_bytes_fraction']}, top={zh_train_stat['top_sources_mb']}"
    )

    print("[v7.1] Step 3/5: Building clean zh_code_train (pure Python blocks, zero AI-slop)...")
    code_train_stat = _write_code_stream(
        ROOT / "data" / "taiji_curated_v1_clean" / "agent" / "train.jsonl",
        OUT_DIR / "zh_code_train.jsonl",
        target_mb=args.code_train_mb,
        seen_hashes=seen_hashes,
    )
    print(f"  zh_code_train: {code_train_stat['docs_kept']} docs, {code_train_stat['mb']} MB")

    authored_core = ROOT / "data" / "taiji_corpus_v7" / "authored_core_zh.jsonl"
    if not authored_core.exists():
        raise FileNotFoundError(f"Missing authored core file: {authored_core}")

    print(
        "[v7.1] Step 4/5: Packing 16h Colab L4 uint16 binary stream (train_v7_1_clean.bin + val_v7_1_clean.bin)..."
    )
    train_bin = BUNDLE_DIR / "train_v7_1_clean.bin"
    val_bin = BUNDLE_DIR / "val_v7_1_clean.bin"
    pack_meta = pack_native_zh_bin(
        out_train=train_bin,
        source_specs=[
            (OUT_DIR / "zh_knowledge_train.jsonl", 0.896),
            (OUT_DIR / "zh_code_train.jsonl", 0.100),
            (authored_core, 0.004),
        ],
        val_source_specs=[
            (OUT_DIR / "zh_knowledge_val.jsonl", 0.90),
            (OUT_DIR / "zh_code_val.jsonl", 0.10),
        ],
        min_zh_ratio=0.0,
        max_train_mb=args.pack_train_mb,
        seed=args.seed,
        out_val=val_bin,
        max_val_bytes=args.max_val_bytes,
        clean_pretrain=True,
        single_newline=True,
    )
    _atomic_write_json(BUNDLE_DIR / "train_v7_1_clean.bin.meta.json", pack_meta)
    print(
        f"  packed train: {pack_meta['tokens']:,} tokens ({pack_meta['file_bytes'] / (1024**3):.2f} GiB), "
        f"docs={pack_meta['docs']:,}, lf2={pack_meta['lf2_count']}, bad_utf8={pack_meta['bad_utf8_docs']}"
    )

    print("[v7.1] Step 5/5: Running post-pack audit...")
    audit = _audit_packed_bin(train_bin, val_bin)

    manifest = {
        "schema": "taiji-corpus-v7-1-reconstruction-v1",
        "zero_holdout_check_final": True,
        "target_hardware": "colab_l4_16h",
        "zh_knowledge_val": zh_val_stat,
        "zh_code_val": code_val_stat,
        "zh_knowledge_train": zh_train_stat,
        "zh_code_train": code_train_stat,
        "total_unique_hashes": len(seen_hashes),
        "pack_meta": pack_meta,
        "post_pack_audit": audit,
    }
    _atomic_write_json(OUT_DIR / "manifest.json", manifest)
    print("[v7.1] DONE! Audit summary:", json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
