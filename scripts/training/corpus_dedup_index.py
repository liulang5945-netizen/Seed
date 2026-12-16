"""Full-corpus exact + prefix dedup manifest for the v10 curriculum build.

The v9 audit found that duplicate documents are almost entirely *cross-file*: old Chinese
corpora replicate each other (``simple_zh``/``p3b``/``curated``/``v7*``), so per-file checks
understate the real overlap.  This module hashes every document of every audited source (not
just the v9 prefix), in plan priority order, and writes:

- ``exact_hashes.npy`` / ``prefix_hashes.npy``: sorted unique 64-bit hashes (reusable index);
- ``report.json``: per-task and per-bucket unique supply (docs and text bytes), duplicate
  attribution, and the top cross-bucket overlaps after merging.

The builder performs the actual chunk-level dedup while streaming; this manifest is the
planning/evidence artifact that makes quota allocation and overlap visible before a build.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xxhash

from scripts.training.corpus_text_adapters import adapt_record, detect_script, normalize_text
from scripts.training.v10_corpus_plan import (
    DEFAULT_NEAR_DUP_PREFIX_CHARS,
    PLAN_SCHEMA,
    extra_source_specs,
    plan_source_specs,
)

MANIFEST_SCHEMA = "taiji-v10-dedup-manifest"
_RECORD_DTYPE = np.dtype([("h", "<u8"), ("p", "<u8"), ("b", "<u4"), ("pos", "<u4")])


@dataclass(frozen=True)
class ManifestTask:
    task_id: int
    group: str
    rel_path: str
    adapter: str = "plain"
    require_kind: tuple[str, ...] | None = None
    script_filter: str | None = None


def build_tasks(root: Path) -> list[ManifestTask]:
    tasks: list[ManifestTask] = []
    for group, spec in plan_source_specs():
        tasks.append(
            ManifestTask(
                task_id=len(tasks),
                group=group,
                rel_path=spec.rel_path,
                adapter=spec.adapter,
                require_kind=spec.require_kind,
                script_filter=spec.script_filter,
            )
        )
    for spec in extra_source_specs(root):
        tasks.append(ManifestTask(task_id=len(tasks), group="unconsumed", rel_path=spec.rel_path))
    return tasks


def _script_matches(script: str, wanted: str | None) -> bool:
    if wanted is None:
        return True
    if wanted == "en":
        return script == "en"
    if wanted == "zh":
        return script != "en"
    raise ValueError(f"unknown script filter: {wanted}")


def _prefix_hash(text: str, prefix_chars: int) -> int:
    normalized = "".join(text.split())[:prefix_chars]
    if not normalized:
        return 0
    return xxhash.xxh3_64_intdigest(normalized.encode("utf-8", "ignore"))


def scan_task(task: ManifestTask, root_str: str, work_dir_str: str, prefix_chars: int):
    path = Path(root_str) / task.rel_path
    work = Path(work_dir_str)
    out_path = work / f"task_{task.task_id:03d}.npy"
    stats = {
        "task_id": task.task_id,
        "group": task.group,
        "file": task.rel_path,
        "adapter": task.adapter,
        "lines": 0,
        "bad_json": 0,
        "empty_text": 0,
        "kind_filtered": 0,
        "script_filtered": 0,
        "docs": 0,
        "text_bytes": 0,
    }
    if not path.is_file():
        stats["missing"] = True
        np.save(out_path, np.zeros(0, dtype=_RECORD_DTYPE))
        return stats

    hashes: list[int] = []
    prefixes: list[int] = []
    sizes: list[int] = []
    positions: list[int] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        line_no = 0
        for line in handle:
            line_no += 1
            stripped = line.strip()
            if not stripped:
                continue
            stats["lines"] += 1
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue
            if task.require_kind is not None:
                kind = str(obj.get("kind", "")) if isinstance(obj, dict) else ""
                if kind not in task.require_kind:
                    stats["kind_filtered"] += 1
                    continue
            adapted = adapt_record(obj, task.adapter)
            if adapted is None:
                stats["empty_text"] += 1
                continue
            text = normalize_text(adapted.text)
            if not text:
                stats["empty_text"] += 1
                continue
            if task.script_filter is not None:
                script = adapted.script or detect_script(text)
                if not _script_matches(script, task.script_filter):
                    stats["script_filtered"] += 1
                    continue
            raw = text.encode("utf-8", "ignore")
            hashes.append(xxhash.xxh3_64_intdigest(raw))
            prefixes.append(_prefix_hash(text, prefix_chars))
            sizes.append(len(raw))
            positions.append(line_no)
            stats["docs"] += 1
            stats["text_bytes"] += len(raw)

    records = np.empty(len(hashes), dtype=_RECORD_DTYPE)
    records["h"] = np.asarray(hashes, dtype=np.uint64)
    records["p"] = np.asarray(prefixes, dtype=np.uint64)
    records["b"] = np.asarray(sizes, dtype=np.uint32)
    records["pos"] = np.asarray(positions, dtype=np.uint32)
    np.save(out_path, records)
    return stats


def _group_pairs(
    sorted_task_ids: np.ndarray,
    group_ids: np.ndarray,
    counts: np.ndarray,
    starts: np.ndarray,
    sorted_sizes: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-group shared-document counts/bytes for exact-duplicate groups.

    All arrays are in hash-sorted order, matching ``starts``/``counts``.
    """
    pair_docs = np.zeros((n_groups, n_groups), dtype=np.int64)
    pair_bytes = np.zeros((n_groups, n_groups), dtype=np.int64)

    double = np.flatnonzero(counts == 2)
    if double.size:
        first = starts[double]
        g1 = group_ids[sorted_task_ids[first]]
        g2 = group_ids[sorted_task_ids[first + 1]]
        different = g1 != g2
        if different.any():
            lo = np.minimum(g1[different], g2[different])
            hi = np.maximum(g1[different], g2[different])
            np.add.at(pair_docs, (lo, hi), 1)
            np.add.at(pair_bytes, (lo, hi), sorted_sizes[first][different])

    for index in np.flatnonzero(counts > 2):
        start = int(starts[index])
        end = start + int(counts[index])
        seen = sorted(set(group_ids[sorted_task_ids[start:end]].tolist()))
        if len(seen) < 2:
            continue
        size = int(sorted_sizes[start])
        for i in range(len(seen)):
            for j in range(i + 1, len(seen)):
                pair_docs[seen[i], seen[j]] += 1
                pair_bytes[seen[i], seen[j]] += size
    return pair_docs, pair_bytes


def build_manifest(
    *,
    root: Path,
    out_dir: Path,
    workers: int = 6,
    prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX_CHARS,
    force: bool = False,
    tasks: list[ManifestTask] | None = None,
    resume: bool = False,
    inline_max_bytes: int = 32 * 1024 * 1024,
) -> dict[str, Any]:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    if report_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {report_path} without force=True")
    work_dir = out_dir / "_tasks"
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_tasks(root) if tasks is None else tasks
    print(f"manifest tasks={len(tasks)} workers={workers} resume={resume}", flush=True)
    task_stats: dict[int, dict[str, Any]] = {}

    def _task_record_path(task: ManifestTask) -> Path:
        return work_dir / f"task_{task.task_id:03d}.npy"

    def _record(task: ManifestTask) -> None:
        records = np.load(_task_record_path(task))
        task_stats[task.task_id] = {
            "task_id": task.task_id,
            "group": task.group,
            "file": task.rel_path,
            "adapter": task.adapter,
            "resumed": True,
            "docs": int(records.size),
            "text_bytes": int(records["b"].sum()),
        }

    pending: list[ManifestTask] = []
    for task in tasks:
        if resume and _task_record_path(task).exists():
            _record(task)
        else:
            pending.append(task)
    print(
        f"  resumed={len(tasks) - len(pending)} pending={len(pending)}",
        flush=True,
    )

    # Tiny files are cheaper to scan in-process than to ship through the pool, and this keeps
    # the tail of a long manifest from waiting on a single slow worker.
    inline = [
        task
        for task in pending
        if (root / task.rel_path).is_file()
        and (root / task.rel_path).stat().st_size <= inline_max_bytes
    ]
    pooled = [task for task in pending if task not in inline]
    for done, task in enumerate(inline, 1):
        task_stats[task.task_id] = scan_task(task, str(root), str(work_dir), prefix_chars)
        if done % 10 == 0 or done == len(inline):
            print(f"  inline {done}/{len(inline)} elapsed={time.time() - started:.1f}s", flush=True)

    if pooled:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(scan_task, task, str(root), str(work_dir), prefix_chars): task
                for task in pooled
            }
            for done, future in enumerate(as_completed(futures), 1):
                stats = future.result()
                task_stats[stats["task_id"]] = stats
                print(
                    f"  scanned {done}/{len(futures)} last={stats['file']} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

    hashes = []
    prefixes = []
    sizes = []
    positions = []
    tids = []
    for task in tasks:
        records = np.load(work_dir / f"task_{task.task_id:03d}.npy")
        if not records.size:
            continue
        hashes.append(records["h"])
        prefixes.append(records["p"])
        sizes.append(records["b"])
        positions.append(records["pos"])
        tids.append(np.full(records.size, task.task_id, dtype=np.uint16))

    if not hashes:
        raise RuntimeError("manifest found no documents")
    H = np.concatenate(hashes)
    P = np.concatenate(prefixes)
    B = np.concatenate(sizes).astype(np.int64)
    POS = np.concatenate(positions).astype(np.int64)
    T = np.concatenate(tids)
    del hashes, prefixes, sizes, positions, tids

    group_names = sorted({task.group for task in tasks})
    group_index = {name: index for index, name in enumerate(group_names)}
    task_group = np.zeros(len(tasks), dtype=np.uint16)
    for task in tasks:
        task_group[task.task_id] = group_index[task.group]
    G = task_group[T]

    # Exact dedup: first occurrence in plan priority order wins.
    order = np.lexsort((POS, T, H))
    hs = H[order]
    change = np.empty(len(hs), dtype=bool)
    change[0] = True
    change[1:] = hs[1:] != hs[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(hs)))
    exact_first = order[starts]
    unique_hashes = hs[starts]
    print(
        f"exact dedup: docs={len(H)} unique={len(starts)} dup={len(H) - len(starts)} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    del hs, change

    # Prefix near-dedup among exact-unique docs (first occurrence wins again).
    order2 = np.lexsort((POS[exact_first], T[exact_first], P[exact_first]))
    ps = P[exact_first][order2]
    prefix_change = np.empty(len(ps), dtype=bool)
    prefix_change[0] = True
    prefix_change[1:] = ps[1:] != ps[:-1]
    prefix_first = exact_first[order2[np.flatnonzero(prefix_change)]]
    print(
        f"prefix dedup: prefix_unique={len(prefix_first)} "
        f"prefix_dup={len(exact_first) - len(prefix_first)}",
        flush=True,
    )

    kept = np.zeros(len(H), dtype=bool)
    kept[prefix_first] = True
    exact_kept = np.zeros(len(H), dtype=bool)
    exact_kept[exact_first] = True

    per_task: dict[int, dict[str, Any]] = {}
    default_stats: dict[str, Any] = {
        "adapter": "plain",
        "lines": 0,
        "bad_json": 0,
        "empty_text": 0,
        "kind_filtered": 0,
        "script_filtered": 0,
        "docs": 0,
        "text_bytes": 0,
    }
    for task in tasks:
        mask = task.task_id == T
        per_task[task.task_id] = {
            **default_stats,
            **task_stats.get(task.task_id, {}),
            "exact_unique_docs": int(np.count_nonzero(exact_kept & mask)),
            "exact_unique_bytes": int(B[exact_kept & mask].sum()),
            "unique_docs": int(np.count_nonzero(kept & mask)),
            "unique_bytes": int(B[kept & mask].sum()),
            "exact_dup_docs": int(np.count_nonzero(mask) - np.count_nonzero(exact_kept & mask)),
            "exact_dup_bytes": int(B[mask].sum() - B[exact_kept & mask].sum()),
            "prefix_dup_docs": int(
                np.count_nonzero(exact_kept & mask) - np.count_nonzero(kept & mask)
            ),
        }

    groups: dict[str, dict[str, int]] = {}
    for name in group_names:
        gid = group_index[name]
        mask = gid == G
        groups[name] = {
            "docs": int(np.count_nonzero(mask)),
            "unique_docs": int(np.count_nonzero(kept & mask)),
            "text_bytes": int(B[mask].sum()),
            "unique_text_bytes": int(B[kept & mask].sum()),
        }

    pairs, pair_bytes = _group_pairs(
        T[order], task_group, counts, starts, B[order], len(group_names)
    )
    top_pairs = []
    for lo in range(len(group_names)):
        for hi in range(lo + 1, len(group_names)):
            if pair_docs_value := int(pairs[lo, hi]):
                top_pairs.append(
                    {
                        "group_a": group_names[lo],
                        "group_b": group_names[hi],
                        "shared_docs": pair_docs_value,
                        "shared_text_bytes": int(pair_bytes[lo, hi]),
                    }
                )
    top_pairs.sort(key=lambda row: -row["shared_text_bytes"])

    total_docs = int(len(H))
    unique_docs = int(len(prefix_first))
    total_bytes = int(B.sum())
    unique_bytes = int(B[kept].sum())
    report = {
        "schema": MANIFEST_SCHEMA,
        "plan_schema": PLAN_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": {
            "hash": "xxhash.xxh3_64 over normalized adapted text",
            "prefix": f"xxhash.xxh3_64 over first {prefix_chars} non-whitespace chars",
            "priority": "val sources, then train buckets in plan order, then unconsumed files",
            "note": (
                "documents are adapted (chat/agent) before hashing; the builder dedups emitted "
                "chunks, so chunk-level dup counts can differ from this document-level manifest"
            ),
            "coverage_note": (
                "unique_* counts assume every source is consumed in full, so a group that repeats "
                "an earlier source (zh_knowledge vs zh_ultrafine, dialogue_legacy vs val sources) "
                "reports only its residual supply; the bundle samples a prefix of the large web "
                "files, so its actual per-bucket yield is higher than the residual shown here"
            ),
        },
        "global": {
            "tasks": len(tasks),
            "docs": total_docs,
            "unique_docs": unique_docs,
            "duplicate_docs": total_docs - unique_docs,
            "duplicate_doc_rate_pct": round(
                100 * (total_docs - unique_docs) / max(1, total_docs), 3
            ),
            "text_bytes": total_bytes,
            "unique_text_bytes": unique_bytes,
            "duplicate_text_rate_pct": round(
                100 * (total_bytes - unique_bytes) / max(1, total_bytes), 3
            ),
        },
        "groups": groups,
        "top_cross_group_overlap": top_pairs,
        "tasks": [per_task[task.task_id] for task in tasks],
    }
    tmp_report = report_path.with_name(report_path.name + ".tmp")
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_report, report_path)
    np.save(out_dir / "exact_hashes.npy", np.sort(unique_hashes))
    np.save(out_dir / "prefix_hashes.npy", np.sort(P[prefix_first]))
    print(
        f"manifest done docs={total_docs} unique={unique_docs} "
        f"wall_s={time.time() - started:.1f}",
        flush=True,
    )
    return report


def load_hashes(out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(out_dir / "exact_hashes.npy"),
        np.load(out_dir / "prefix_hashes.npy"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v10 full-corpus dedup manifest")
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus_dedup_manifest_v10"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefix-chars", type=int, default=DEFAULT_NEAR_DUP_PREFIX_CHARS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse per-task .npy files already written under <out-dir>/_tasks",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    report = build_manifest(
        root=root,
        out_dir=args.out_dir,
        workers=int(args.workers),
        prefix_chars=int(args.prefix_chars),
        force=bool(args.force),
        resume=bool(args.resume),
    )
    print(json.dumps(report["global"], indent=2, ensure_ascii=False))
    print(json.dumps(report["groups"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
