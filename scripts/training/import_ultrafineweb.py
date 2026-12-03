"""Turn raw Ultra-FineWeb parquet shards into filtered, deduplicated Taiji corpus JSONL.

Pipeline per shard (streaming, bounded memory):

  parquet(content, score, source)
    -> language check  (CJK ratio recomputed after stripping digits/URLs/code fences,
                        which is what made the old `_cjk_ratio` misbucket long number runs)
    -> quality filter   (score threshold, length band, symbol ratio, HTML residue,
                        repeated-line ratio, degenerate character run)
    -> dedup            (exact hash + first-160-char prefix hash, across the whole run)
    -> jsonl            {"id", "text", "source", "score", "lang"}

Output records are already in the flat shape `data/taiji_curated_v1` uses, so they can be
mixed directly; cross-corpus near-duplicate removal against the existing curated set is a
separate merge step.

Usage:
  python scripts/training/import_ultrafineweb.py --limit 1          # smoke test, 1 shard
  python scripts/training/import_ultrafineweb.py --min-score 0.85
  python scripts/training/import_ultrafineweb.py --input data/raw/ultrafineweb_zh \
      --output data/clean_ultrafineweb/zh --expect-lang zh

Idempotent: an output shard that already exists is skipped unless --force.
Exit codes: 0 = all shards processed, 1 = at least one shard failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZHS = ROOT / "data" / "raw" / "ultrafineweb_zh"
OUT_ROOT = ROOT / "data" / "clean_ultrafineweb"
REPORT_DIR = ROOT / "reports"

CJK_RE = re.compile(r"[\u3400-\u9fff]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
CODE_FENCE_RE = re.compile(r"```.*?```", re.S)
DIGIT_RUN_RE = re.compile(r"\d[\d\s.,:%/+-]{15,}")
HTML_RE = re.compile(r"<(?:div|span|p|br|td|tr|table|script|style)\b", re.I)
WS_RE = re.compile(r"[ \t\u3000]+")


def _norm_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = (
        text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    )
    text = "".join(c for c in text if not (ord(c) < 32 and c not in "\n\t"))
    return "\n".join(ln.rstrip() for ln in text.split("\n")).strip()


def _lang_probe(text: str) -> float:
    """CJK ratio of the *prose* part only.

    Long numeric runs, URLs and fenced code are stripped first: a Chinese page that is
    mostly a number list otherwise looks like ASCII and lands in the wrong bucket.
    """
    probe = DIGIT_RUN_RE.sub(" ", text)
    probe = URL_RE.sub(" ", probe)
    probe = CODE_FENCE_RE.sub(" ", probe)
    probe = WS_RE.sub(" ", probe)
    chars = [c for c in probe if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if "\u3400" <= c <= "\u9fff") / len(chars)


def _max_char_run(text: str) -> int:
    best = cur = 1
    prev = ""
    for ch in text:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        best = max(best, cur)
    return best


def _short_line_ratio(text: str) -> float:
    """Share of lines shorter than 15 chars.

    Verse, lyrics, slogan lists and quotation cards score 0.9+ here; real prose scores
    around 0.26 (median over a 2000-record sample), so 0.75 separates them cleanly.
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return 0.0
    return sum(1 for ln in lines if len(ln) < 15) / len(lines)


def _digit_ratio(text: str) -> float:
    return sum(c.isdigit() for c in text) / max(len(text), 1)


def _repeat_sentence_max(text: str) -> int:
    """Highest repeat count of one sentence (>=20 chars).

    Catches copy-pasted blocks that survive the line-level check because the whole
    document is one long line.
    """
    sentences = [s.strip() for s in re.split(r"[銆傦紒锛??\n]", text) if len(s.strip()) >= 20]
    if not sentences:
        return 0
    counts: dict[str, int] = {}
    top = 0
    for s in sentences:
        c = counts[s] = counts.get(s, 0) + 1
        top = max(top, c)
    return top


def _repeat_line_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 4:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def _symbol_ratio(text: str) -> float:
    if not text:
        return 1.0
    bad = sum(1 for c in text if not (c.isalnum() or c.isspace() or "\u4e00" <= c <= "\u9fff"))
    return bad / len(text)


def _quality_reason(
    text: str,
    score: float,
    min_score: float,
    min_chars: int,
    max_chars: int,
    stage2: bool = True,
) -> str:
    """Return the first failed rule name, or '' when the record is kept.

    Stage 1 is surface cleanliness plus the upstream classifier score. Stage 2 is
    content type: it drops verse/lyrics/slogan lists and table-like market dumps that
    pass `score >= 0.85` because they are fluent, yet carry almost no knowledge.
    """
    if score < min_score:
        return "low_score"
    n = len(text)
    if n < min_chars:
        return "too_short"
    if n > max_chars:
        return "too_long"
    if "\ufffd" in text:
        return "fffd"
    if _max_char_run(text) >= 40:
        return "char_run"
    if _repeat_line_ratio(text) > 0.30:
        return "repeat_lines"
    if len(HTML_RE.findall(text)) > 3:
        return "html"
    if _symbol_ratio(text) > 0.30:
        return "symbols"
    if stage2:
        short = _short_line_ratio(text)
        if short > 0.75:
            return "list_verse"
        if short > 0.50 and _digit_ratio(text) > 0.35:
            return "table_like"
        if _repeat_sentence_max(text) >= 3:
            return "repeat_segment"
    return ""


def process_shard(
    src: Path,
    out_dir: Path,
    cfg: argparse.Namespace,
    seen_exact: set[int],
    seen_prefix: set[int],
    stats: Counter,
) -> None:
    dest = out_dir / (src.stem + ".clean.jsonl")
    if dest.exists() and not cfg.force:
        print(f"  skip (exists) {dest.name}", flush=True)
        stats["shards_skipped"] += 1
        return

    tmp = dest.with_suffix(".tmp")
    kept = 0
    with (
        pq.ParquetFile(src) as pf,
        tmp.open("w", encoding="utf-8") as fh,
    ):
        for batch in pf.iter_batches(batch_size=512, columns=["content", "score", "source"]):
            cols = batch.to_pydict()
            for text, score, source in zip(
                cols["content"], cols["score"], cols["source"], strict=False
            ):
                stats["records_in"] += 1
                if not isinstance(text, str) or not text:
                    stats["drop_empty"] += 1
                    continue
                text = _norm_ws(text)
                score = float(score) if score is not None else 0.0
                reason = _quality_reason(
                    text, score, cfg.min_score, cfg.min_chars, cfg.max_chars, cfg.stage2
                )
                if reason:
                    stats["drop_" + reason] += 1
                    continue
                ratio = _lang_probe(text)
                if cfg.expect_lang == "zh" and ratio < 0.30:
                    stats["drop_lang_mismatch"] += 1
                    continue
                if cfg.expect_lang == "en" and ratio > 0.10:
                    stats["drop_lang_mismatch"] += 1
                    continue
                payload = text.encode("utf-8")
                h = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
                prefix = " ".join(text.split())[:160]
                ph = int.from_bytes(
                    hashlib.blake2b(prefix.encode("utf-8"), digest_size=8).digest(), "big"
                )
                if h in seen_exact:
                    stats["drop_exact_dup"] += 1
                    continue
                if ph in seen_prefix:
                    stats["drop_near_dup"] += 1
                    continue
                seen_exact.add(h)
                seen_prefix.add(ph)
                rec = {
                    "id": f"{h:016x}",
                    "text": text,
                    "source": source or "ultrafineweb",
                    "score": round(score, 4),
                    "lang": cfg.expect_lang,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                stats["bytes_out"] += len(payload)
                stats["chars_out"] += len(text)
    tmp.replace(dest)
    stats["records_out"] += kept
    stats["shards_done"] += 1
    print(
        f"  {src.name}: kept {kept:,} / {stats['records_in']:,} cumulative  "
        f"{stats['chars_out'] / 1e6:.1f} M chars",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=str(DEFAULT_ZHS))
    parser.add_argument("--output", default="")
    parser.add_argument("--expect-lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--min-score", type=float, default=0.85)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--limit", type=int, default=0, help="process at most N shards (0 = all)")
    parser.add_argument(
        "--no-stage2",
        dest="stage2",
        action="store_false",
        help="skip the content-type filter (keeps verse/lyrics/market tables)",
    )
    parser.add_argument("--report", default="", help="report path (default: per-corpus name)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.input)
    if not src_dir.is_dir():
        print(f"input dir missing: {src_dir}", file=sys.stderr)
        return 1
    out_dir = Path(args.output) if args.output else OUT_ROOT / args.expect_lang
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(src_dir.glob("*.parquet"))
    if args.limit:
        shards = shards[: args.limit]
    print(
        f"{len(shards)} shards  {src_dir} -> {out_dir}  "
        f"score>={args.min_score}  {args.min_chars}-{args.max_chars} chars",
        flush=True,
    )

    started = time.time()
    stats: Counter = Counter()
    seen_exact: set[int] = set()
    seen_prefix: set[int] = set()
    failures = 0
    for shard in shards:
        try:
            process_shard(shard, out_dir, args, seen_exact, seen_prefix, stats)
        except Exception as exc:  # one unreadable shard must not sink the batch
            failures += 1
            print(f"  FAILED {shard.name}: {exc}", flush=True)

    payload = {
        "schema": "taiji-ultrafineweb-import-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input": (
            src_dir.relative_to(ROOT).as_posix() if src_dir.is_relative_to(ROOT) else str(src_dir)
        ),
        "output": (
            out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else str(out_dir)
        ),
        "params": {
            "expect_lang": args.expect_lang,
            "min_score": args.min_score,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "limit": args.limit,
            "stage2": args.stage2,
        },
        "stats": dict(stats),
        "failures": failures,
        "wall_seconds": round(time.time() - started, 1),
    }
    report = (
        Path(args.report)
        if args.report
        else REPORT_DIR / f"ultrafineweb_import_{out_dir.name}_20261202.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    keep_rate = stats["records_out"] / max(stats["records_in"], 1)
    print(
        f"\nkept {stats['records_out']:,} / {stats['records_in']:,} "
        f"({keep_rate:.1%})   {stats['bytes_out'] / 1e9:.2f} GB bytes   "
        f"{stats.get('wall_seconds', '')}"
        f"report: {report}",
        flush=True,
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
