"""Curate the cleaned corpora into structured, training-ready Taiji datasets.

Pipeline (resumable, two stages):
  stage shard    — per-file canonicalisation: JSON repair, schema/messages normalisation,
                   empty/truncated record drops, language bucketing (zh / en / mixed),
                   quality filters, per-record hash; writes shards under data/taiji_curated_v1/_shards/.
  stage finalize — global exact + prefix near-duplicate removal, deterministic 98/2 train/val split,
                   manifest with per-source / per-reason statistics.

Canonical payloads:
  * ``{"text": ...}`` for prose corpora,
  * ``{"messages": [{"role": "user"|"assistant"|"system", "content": ...}, ...]}`` for chat corpora
    (content parts flattened, empty assistant turns dropped, adjacent duplicates merged).

Usage:
  python scripts/training/curate_corpus.py --stage shard --workers 6
  python scripts/training/curate_corpus.py --stage finalize
  python scripts/training/curate_corpus.py --all --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IN_ROOT = ROOT / "data" / "clean_utf8"
OUT_ROOT = ROOT / "data" / "taiji_curated_v1"
SHARDS = OUT_ROOT / "_shards"
MANIFEST = ROOT / "reports" / "taiji_curate_manifest_20261201.json"
MIN_PROSE_CHARS = 24
MIN_ASSISTANT_CHARS = 8
MAX_REPEAT_RUN = 60
ROLE_MAP = {
    "user": "user",
    "human": "user",
    "prompt": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "system": "system",
}


def _norm_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = (
        text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    )
    text = "".join(c for c in text if not (ord(c) < 32 and c not in "\n\t"))
    lines = [ln.rstrip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if ln.strip():
            out.append(ln)
        elif out and out[-1] != "":
            out.append("")
    return "\n".join(out).strip()


def _cjk_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if "\u3400" <= c <= "\u9fff") / len(non_ws)


def _max_run(text: str) -> int:
    best = cur = 1
    for a, b in zip(text, text[1:], strict=False):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def _quality_ok(text: str, min_chars: int) -> tuple[bool, str]:
    if len(text) < min_chars:
        return False, "too_short"
    if "\ufffd" in text:
        return False, "fffd"
    if _max_run(text) >= MAX_REPEAT_RUN:
        return False, "repeat_run"
    low = text.lower()
    if low.count("<html") + low.count("<div") > 3:
        return False, "html"
    return True, ""


def _parse_line(line: str) -> tuple[object | None, str]:
    try:
        return json.loads(line), "ok"
    except Exception:
        pass
    # recover the longest valid JSON prefix (truncated tail) instead of dropping the record
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(line)
        return obj, "repaired_truncated"
    except Exception:
        return None, "json_fail"


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p.strip())
    return ""


def _canonical_messages(obj: dict) -> list[dict] | None:
    raw = obj.get("messages")
    if not isinstance(raw, list):
        return None
    msgs: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = ROLE_MAP.get(str(item.get("role", "")).strip().lower())
        if role is None:
            continue
        content = _norm_ws(_content_text(item.get("content")))
        if not content:
            continue
        if msgs and msgs[-1]["role"] == role and msgs[-1]["content"] == content:
            continue  # adjacent duplicate turn
        msgs.append({"role": role, "content": content})
    if not msgs:
        return None
    if msgs[0]["role"] == "assistant":
        msgs.insert(0, {"role": "user", "content": ""})
    has_assistant = any(
        m["role"] == "assistant" and len(m["content"]) >= MIN_ASSISTANT_CHARS for m in msgs
    )
    if not has_assistant:
        return None
    return msgs


def _canonical_payload(obj: object) -> tuple[dict | None, str]:
    if not isinstance(obj, dict):
        return None, "not_object"
    msgs = _canonical_messages(obj)
    if msgs is not None:
        return {"messages": msgs}, "chat"
    for key in ("text", "content", "document"):
        value = obj.get(key)
        if isinstance(value, str):
            text = _norm_ws(value)
            ok, reason = _quality_ok(text, MIN_PROSE_CHARS)
            if not ok:
                return None, reason
            return {"text": text}, "prose"
    # prompt/response or question/answer pairs -> chat
    prompt = obj.get("prompt") or obj.get("question") or obj.get("instruction")
    answer = obj.get("response") or obj.get("answer") or obj.get("output")
    if isinstance(prompt, str) and isinstance(answer, str):
        user = _norm_ws(prompt)
        assistant = _norm_ws(answer)
        ok, reason = _quality_ok(user, MIN_PROSE_CHARS)
        if not ok:
            return None, "q_" + reason
        ok, reason = _quality_ok(assistant, MIN_ASSISTANT_CHARS)
        if not ok:
            return None, "a_" + reason
        return {
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        }, "chat"
    return None, "no_payload"


def _bucket_text(payload: dict) -> tuple[str, str]:
    if "messages" in payload:
        text = "\n".join(m["content"] for m in payload["messages"])
    else:
        text = payload["text"]
    ratio = _cjk_ratio(text)
    lang = "zh" if ratio >= 0.5 else "en" if ratio <= 0.05 else "mixed"
    return lang, text


def shard_file(src: Path) -> dict:
    rel = src.relative_to(IN_ROOT)
    stats: Counter = Counter()
    out_files: dict[str, Path] = {}
    for lang in ("zh", "en", "mixed"):
        dst = SHARDS / lang / (rel.as_posix().replace("/", "__") + ".jsonl")
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_files[lang] = dst
    handles = {lang: p.open("w", encoding="utf-8") for lang, p in out_files.items()}
    try:
        with src.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                stats["lines"] += 1
                obj, parse_reason = _parse_line(line)
                if obj is None:
                    stats["drop_json_fail"] += 1
                    continue
                stats[parse_reason] += 1
                payload, kind = _canonical_payload(obj)
                if payload is None:
                    stats["drop_" + kind] += 1
                    continue
                lang, text = _bucket_text(payload)
                stats["keep_" + lang] += 1
                h = hashlib.blake2b(
                    json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"),
                    digest_size=8,
                ).hexdigest()
                prefix = " ".join(text.split())[:160]
                ph = hashlib.blake2b(prefix.encode("utf-8", "replace"), digest_size=8).hexdigest()
                rec = {
                    "lang": lang,
                    "kind": kind,
                    "hash": h,
                    "prefix_hash": ph,
                    "source": rel.as_posix(),
                    "payload": payload,
                }
                handles[lang].write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats["status"] = "ok"
    finally:
        for h in handles.values():
            h.close()
    return {
        "src": rel.as_posix(),
        "stats": dict(stats),
        "outputs": {k: str(v.relative_to(ROOT)) for k, v in out_files.items()},
    }


def stage_shard(workers: int) -> int:
    files = sorted(p for p in IN_ROOT.rglob("*.jsonl") if p.is_file())
    print(f"shard: {len(files)} files", flush=True)
    started = time.process_time()
    results: dict[str, dict] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(shard_file, p): p for p in files}
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                results[r["src"]] = r
                if i % 25 == 0 or i == len(files):
                    print(f"  {i}/{len(files)}", flush=True)
    else:
        for i, p in enumerate(files, 1):
            r = shard_file(p)
            results[r["src"]] = r
            if i % 25 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)
    payload = {
        "schema": "taiji-curate-shard-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "files": results,
        "cpu": round(time.process_time() - started, 1),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    shard_manifest = MANIFEST.with_name("taiji_curate_shard_20261201.json")
    shard_manifest.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("shard manifest:", shard_manifest)
    return 0


def _iter_shard(lang: str):
    for p in sorted((SHARDS / lang).rglob("*.jsonl")):
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def stage_finalize() -> int:
    started = time.process_time()
    totals: dict[str, Counter] = {}
    seen_exact: set[int] = set()
    seen_prefix: set[int] = set()
    for lang in ("zh", "en", "mixed"):
        out_paths = {split: OUT_ROOT / lang / f"{split}.jsonl" for split in ("train", "val")}
        for p in out_paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        handles = {split: p.open("w", encoding="utf-8") for split, p in out_paths.items()}
        c = Counter()
        try:
            for rec in _iter_shard(lang):
                c["in"] += 1
                h = int(rec["hash"], 16)
                ph = int(rec["prefix_hash"], 16)
                if h in seen_exact:
                    c["drop_exact_dup"] += 1
                    continue
                if ph in seen_prefix:
                    c["drop_near_dup"] += 1
                    continue
                seen_exact.add(h)
                seen_prefix.add(ph)
                split = "val" if (h % 1000) >= 980 else "train"
                out = {
                    "payload": rec["payload"],
                    "source": rec["source"],
                    "lang": lang,
                    "kind": rec["kind"],
                }
                handles[split].write(json.dumps(out, ensure_ascii=False) + "\n")
                c["keep_" + split] += 1
        finally:
            for h in handles.values():
                h.close()
        totals[lang] = c
        print(lang, dict(c), flush=True)
    payload = {
        "schema": "taiji-curated-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "root": str(OUT_ROOT.relative_to(ROOT)),
        "langs": {k: dict(v) for k, v in totals.items()},
        "split_rule": "hash % 1000 < 980 train, else val",
        "cpu": round(time.process_time() - started, 1),
    }
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("manifest:", MANIFEST)
    return 0


def stage_flatten() -> int:
    """Flatten nested curated records to training-friendly JSONL (top-level text/messages + metadata)."""
    started = time.process_time()
    totals: dict[str, Counter] = {}
    for lang in ("zh", "en", "mixed"):
        for split in ("train", "val"):
            src = OUT_ROOT / lang / f"{split}.jsonl"
            if not src.exists():
                continue
            tmp = src.with_name(f".{src.name}.flat.tmp")
            c: Counter = Counter()
            try:
                with (
                    src.open("r", encoding="utf-8") as fin,
                    tmp.open("w", encoding="utf-8") as fout,
                ):
                    for line in fin:
                        rec = json.loads(line)
                        payload = rec["payload"]
                        out = dict(payload)
                        out["id"] = hashlib.blake2b(
                            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"),
                            digest_size=8,
                        ).hexdigest()
                        out["source"] = rec["source"]
                        out["lang"] = rec["lang"]
                        out["kind"] = rec["kind"]
                        c[rec["kind"]] += 1
                        fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                os.replace(tmp, src)
            finally:
                tmp.unlink(missing_ok=True)
            totals[f"{lang}/{split}"] = c
            print(f"{lang}/{split}", dict(c), flush=True)
    payload = {
        "schema": "taiji-curated-flat-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "files": totals,
        "cpu": round(time.process_time() - started, 1),
    }
    flat_manifest = ROOT / "reports" / "taiji_curate_flat_20261201.json"
    flat_manifest.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("flat manifest:", flat_manifest)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("shard", "finalize", "flatten"), default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.all or args.stage == "shard":
        rc = stage_shard(args.workers)
        if rc != 0:
            return rc
    if args.all or args.stage == "finalize":
        rc = stage_finalize()
        if rc != 0:
            return rc
    if args.all or args.stage == "flatten":
        return stage_flatten()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
