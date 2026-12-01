"""Curate the tool/agent corpora into clean, structured transcripts (for post-pretraining stages).

Unlike the text curation (`curate_corpus.py`), this keeps the full agent loop: system prompt,
user turns, assistant messages, **tool calls** (name + JSON arguments) and **tool results**, rendered
as a readable transcript that a byte-level model can later imitate:

    【系统】...
    【用户】...
    【助手】...
    【工具调用】exec({"command": "..."})
    【工具结果】...
    【助手】...

Quality rules: JSON repair, empty-turn removal, control/HTML cleanup, base64/image blob stripping,
per-field and per-record length caps (marked as truncated), exact-duplicate removal, 98/2 split.

Usage:
  python scripts/training/curate_agent_corpus.py --stage shard --workers 6
  python scripts/training/curate_agent_corpus.py --stage finalize
  python scripts/training/curate_agent_corpus.py --all --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IN_ROOT = ROOT / "data" / "clean_utf8" / "data" / "ultradata" / "SFT-Agent-2609"
OUT_ROOT = ROOT / "data" / "taiji_curated_v1" / "agent"
SHARDS = OUT_ROOT / "_shards"
MANIFEST = ROOT / "reports" / "taiji_agent_curate_manifest_20261201.json"
TOOLS_MANIFEST = ROOT / "reports" / "taiji_agent_tools_catalog_20261201.json"

SYSTEM_CAP = 1200
USER_CAP = 3000
ASSISTANT_CAP = 4000
TOOL_ARGS_CAP = 800
TOOL_RESULT_CAP = 1500
CHUNK_CHARS = 8000
MIN_RECORD_CHARS = 200
RE_B64 = re.compile(r"data:[a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{200,}")
RE_HTML_TAG = re.compile(r"<[^>]{1,80}>")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff\ufffd]")
LIMIT_FILES = 0
ROLE_LABEL = {
    "system": "【系统】",
    "user": "【用户】",
    "assistant": "【助手】",
    "tool": "【工具结果】",
    "function": "【工具结果】",
}


def _clean(text: str, cap: int) -> str:
    text = RE_B64.sub("[base64]", text)
    text = RE_HTML_TAG.sub(" ", text) if text.count("<") > 8 else text
    text = RE_CTRL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    if len(text) > cap:
        text = text[:cap] + " …［已截断］"
    return text


def _args_text(args) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return _clean(args, TOOL_ARGS_CAP)
    if isinstance(args, (dict, list)):
        try:
            return _clean(json.dumps(args, ensure_ascii=False, sort_keys=False), TOOL_ARGS_CAP)
        except Exception:
            return _clean(str(args), TOOL_ARGS_CAP)
    return _clean(str(args), TOOL_ARGS_CAP)


def _tool_calls(m: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    calls = m.get("tool_calls")
    if isinstance(calls, list):
        for c in calls:
            if not isinstance(c, dict):
                continue
            fn = c.get("function") if isinstance(c.get("function"), dict) else c
            name = str(fn.get("name", "")).strip()
            if name:
                out.append((name, _args_text(fn.get("arguments", {}))))
    fc = m.get("function_call")
    if isinstance(fc, dict) and fc.get("name"):
        out.append((str(fc["name"]).strip(), _args_text(fc.get("arguments", {}))))
    return out


def render_record(obj: dict) -> tuple[list[dict], str, Counter]:
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return [], "too_few_messages", Counter()
    stats: Counter = Counter()
    blocks: list[tuple[str, Counter, Counter]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        content = content if isinstance(content, str) else ""
        cap = (
            SYSTEM_CAP
            if role == "system"
            else (
                TOOL_RESULT_CAP
                if role in ("tool", "function")
                else ASSISTANT_CAP if role == "assistant" else USER_CAP
            )
        )
        content = _clean(content, cap)
        calls = _tool_calls(m) if role == "assistant" else []
        if not content and not calls:
            continue
        label = ROLE_LABEL.get(role, f"【{role or '未知'}】")
        role_stats: Counter = Counter()
        tool_stats: Counter = Counter()
        pieces: list[str] = []
        if content:
            pieces.append(f"{label}{content}")
            role_stats["role_" + (role or "unknown")] += 1
        for name, args in calls:
            pieces.append(f"【工具调用】{name}({args})")
            tool_stats["tool_calls"] += 1
            tool_stats[name] += 1
        if role in ("tool", "function") and content:
            tool_stats["tool_results"] += 1
        blocks.append(("\n\n".join(pieces), role_stats, tool_stats))

    # chunk at message boundaries; continuation chunks are marked but never truncated
    chunk_blocks: list[list[int]] = []
    cur_ids: list[int] = []
    cur_len = 0
    for i, (block, _, _) in enumerate(blocks):
        if cur_ids and cur_len + len(block) > CHUNK_CHARS:
            chunk_blocks.append(cur_ids)
            cur_ids, cur_len = [], 0
        cur_ids.append(i)
        cur_len += len(block) + 2
    if cur_ids:
        chunk_blocks.append(cur_ids)

    uuid = obj.get("uuid") or obj.get("id") or ""
    out: list[dict] = []
    for idx, ids in enumerate(chunk_blocks):
        body = "\n\n".join(blocks[i][0] for i in ids)
        text = body if idx == 0 else "【续·承接上文】\n\n" + body
        cstats: Counter = Counter()
        ctools: Counter = Counter()
        for i in ids:
            cstats.update(blocks[i][1])
            ctools.update(blocks[i][2])
        if len(text) < MIN_RECORD_CHARS:
            continue
        if RE_CTRL.search(text):
            continue
        lang = (
            "zh"
            if sum(1 for c in text if "\u3400" <= c <= "\u9fff") / max(1, len(text)) >= 0.5
            else "en"
        )
        rec = {
            "uuid": uuid,
            "part": idx,
            "domain": obj.get("domain") or "",
            "source": obj.get("source") or "",
            "kind": "agent",
            "text": text,
            "n_tool_calls": int(ctools["tool_calls"]),
            "tools": sorted(k for k in ctools if k not in ("tool_calls", "tool_results")),
            "lang": lang,
        }
        out.append(rec)
        stats.update(cstats)
        stats["tool_calls"] += int(ctools["tool_calls"])
    return out, "ok", stats


def shard_file(src: Path) -> dict:
    rel = src.relative_to(IN_ROOT).as_posix()
    stats: Counter = Counter()
    tools: Counter = Counter()
    out = SHARDS / "raw" / (rel.replace("/", "__") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with (
            src.open("r", encoding="utf-8", errors="replace") as fin,
            tmp.open("w", encoding="utf-8") as fout,
        ):
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                stats["lines"] += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    stats["drop_json_fail"] += 1
                    continue
                recs, reason, sub = render_record(obj)
                if not recs:
                    stats["drop_" + reason] += 1
                    continue
                stats.update(sub)
                for rec in recs:
                    h = hashlib.blake2b(rec["text"].encode("utf-8"), digest_size=8).hexdigest()
                    rec["hash"] = h
                    stats["keep"] += 1
                    tools.update(rec["tools"])
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, out)
        stats["status"] = "ok"
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "src": rel,
        "stats": dict(stats),
        "tools": dict(tools),
        "out": str(out.relative_to(ROOT)),
    }


def stage_shard(workers: int) -> int:
    files = sorted(p for p in IN_ROOT.rglob("*.jsonl") if p.is_file())
    if LIMIT_FILES > 0:
        files = files[:LIMIT_FILES]
    print(f"agent shard: {len(files)} files", flush=True)
    started = time.process_time()
    results: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(shard_file, p): p for p in files}
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 10 == 0 or i == len(files):
                    print(f"  {i}/{len(files)}", flush=True)
    else:
        for i, p in enumerate(files, 1):
            results.append(shard_file(p))
            if i % 10 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)
    totals = Counter()
    tool_counts: Counter = Counter()
    for r in results:
        totals.update({k: v for k, v in r["stats"].items() if isinstance(v, (int, float))})
        tool_counts.update(r["tools"])
    payload = {
        "schema": "taiji-agent-curate-shard-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "files": results,
        "totals": dict(totals),
        "tool_counts": tool_counts.most_common(30),
        "cpu": round(time.process_time() - started, 1),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("manifest:", MANIFEST)
    print("totals:", json.dumps(dict(totals), ensure_ascii=True))
    return 0


def stage_finalize() -> int:
    started = time.process_time()
    out_paths = {split: OUT_ROOT / f"{split}.jsonl" for split in ("train", "val")}
    handles = {split: p.open("w", encoding="utf-8") for split, p in out_paths.items()}
    seen: set[int] = set()
    c: Counter = Counter()
    tools: Counter = Counter()
    try:
        for p in sorted((SHARDS / "raw").rglob("*.jsonl")):
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    c["in"] += 1
                    h = int(rec["hash"], 16)
                    if h in seen:
                        c["drop_exact_dup"] += 1
                        continue
                    seen.add(h)
                    split = "val" if (h % 1000) >= 980 else "train"
                    rec.pop("hash", None)
                    handles[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    c["keep_" + split] += 1
                    c["chars"] += len(rec["text"])
                    c["tool_calls"] += rec.get("n_tool_calls", 0)
                    tools.update(rec.get("tools", []))
    finally:
        for h in handles.values():
            h.close()
    payload = {
        "schema": "taiji-agent-curated-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "root": str(OUT_ROOT.relative_to(ROOT)),
        "totals": dict(c),
        "tool_counts": tools.most_common(30),
        "split_rule": "hash % 1000 < 980 train, else val",
        "caps": {
            "system": SYSTEM_CAP,
            "user": USER_CAP,
            "assistant": ASSISTANT_CAP,
            "tool_args": TOOL_ARGS_CAP,
            "tool_result": TOOL_RESULT_CAP,
            "chunk": CHUNK_CHARS,
        },
        "cpu": round(time.process_time() - started, 1),
    }
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    TOOLS_MANIFEST.write_text(
        json.dumps(
            {"schema": "taiji-agent-tools-v1", "tool_counts": tools.most_common(100)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(dict(c), ensure_ascii=True), flush=True)
    print("manifest:", MANIFEST)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("shard", "finalize"), default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args()
    global LIMIT_FILES
    LIMIT_FILES = int(args.limit_files)
    if args.all or args.stage == "shard":
        rc = stage_shard(args.workers)
        if rc != 0:
            return rc
    if args.all or args.stage == "finalize":
        return stage_finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
