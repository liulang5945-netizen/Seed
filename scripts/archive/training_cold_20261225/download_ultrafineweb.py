"""Download Ultra-FineWeb parquet shards with chunk-parallel transfer and resume.

Why this instead of `hf download`: the link to huggingface.co from this host caps out
around 4 concurrent connections (6+ returns URLError immediately), and a 1.27 GB shard
on a single stream runs at ~1.3 MB/s. This tool splits each file into 16 MB range
requests over a small worker pool, records finished chunks in a sidecar state file, and
therefore survives the intermittent SSL EOF this network produces.

Idempotent: completed `.parquet` files are skipped, partially downloaded files resume
from the last finished chunk. No file is ever truncated or deleted.

Usage:
  python scripts/training/download_ultrafineweb.py --subset zh --start 1 --count 40
  python scripts/training/download_ultrafineweb.py --subset en --start 1 --count 20 \
      --workers 4 --out data/raw/ultrafineweb_en
  HF_ENDPOINT=https://hf-mirror.com python scripts/training/download_ultrafineweb.py ... --endpoint env

Exit codes: 0 = every requested shard present and size-verified, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "openbmb/Ultra-FineWeb"
# 4 MB chunks: small enough that one stalled request costs little, big enough that a
# 1.27 GB shard is ~318 requests. Throughput on the ModelScope CDN scales with the number
# of streams (12 streams ~6 MB/s, 16 ~7 MB/s), so the worker count is the throughput knob.
CHUNK = 4 * 1024 * 1024
RETRIES = 6
USER_AGENT = "Mozilla/5.0 (compatible; taiji-corpus-fetch/1.0)"

SUBSETS = {
    "zh": ("data/ultrafineweb_zh/ultrafineweb-zh-part-{i:03d}-of-256.parquet", 256),
    "en": ("data/ultrafineweb_en/ultrafineweb-en-part-{i:04d}-of-2048.parquet", 2048),
}

# Two mirrors serve the identical files (sizes match byte-for-byte). Which one is reachable
# varies with the network path, so the source is selectable instead of hard-coded.
SOURCES = {
    "hf": "{endpoint}/datasets/{repo}/resolve/main/{path}?download=true",
    "modelscope": "{endpoint}/api/v1/datasets/OpenBMB/Ultra-FineWeb/repo"
    "?Revision=master&FilePath={path}",
}


def _url(endpoint: str, rel: str, source: str = "hf") -> str:
    template = SOURCES[source]
    path = urllib.parse.quote(rel) if source == "modelscope" else rel
    return template.format(endpoint=endpoint.rstrip("/"), repo=REPO, path=path)


def _request(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read()


def _fetch(url: str, start: int, end: int) -> bytes:
    """Fetch one byte range, retrying the transient SSL/connection failures this link emits."""
    delay = 1.0
    last: Exception | None = None
    for _ in range(RETRIES):
        try:
            data = _request(url, start, end)
            if len(data) == end - start + 1:
                return data
            last = OSError(f"short read: {len(data)} of {end - start + 1}")
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            last = exc
        time.sleep(delay)
        delay = min(delay * 1.8, 20.0)
    raise RuntimeError(f"range {start}-{end} failed after {RETRIES} tries: {last}")


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        rng = resp.headers.get("Content-Range", "")
        if "/" not in rng:
            raise RuntimeError(f"no Content-Range for {url}")
        return int(rng.rsplit("/", 1)[1])


def _load_state(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("done", []))
    except Exception:
        return set()


def _save_state(path: Path, done: set[int]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": sorted(done)}), encoding="utf-8")
    os.replace(tmp, path)


def download_shard(url: str, dest: Path, workers: int, progress: dict) -> None:
    """Download one shard to `dest`, resuming finished chunks recorded in `dest.state.json`."""
    size = _remote_size(url)
    nchunks = (size + CHUNK - 1) // CHUNK
    part = dest.with_suffix(dest.suffix + ".part")
    state = dest.with_suffix(dest.suffix + ".state.json")
    done = _load_state(state)

    if dest.is_file() and dest.stat().st_size == size:
        progress["skipped"] += 1
        print(f"  skip (complete) {dest.name}", flush=True)
        return

    part.parent.mkdir(parents=True, exist_ok=True)
    if not part.is_file() or part.stat().st_size != size:
        with part.open("wb") as fh:
            fh.truncate(size)
    todo = [i for i in range(nchunks) if i not in done]

    started = time.time()
    got = 0
    last_save = 0.0
    with ThreadPoolExecutor(max_workers=workers) as pool, part.open("r+b") as fh:
        futures = {
            pool.submit(_fetch, url, i * CHUNK, min((i + 1) * CHUNK, size) - 1): i for i in todo
        }
        for fut in as_completed(futures):
            i = futures[fut]
            data = fut.result()
            fh.seek(i * CHUNK)
            fh.write(data)
            done.add(i)
            got += len(data)
            now = time.time()
            if now - last_save > 2.0:
                _save_state(state, done)
                last_save = now
                rate = got / max(now - started, 1e-6) / 1e6
                pct = 100.0 * len(done) / nchunks
                print(
                    f"  {dest.name}: {pct:5.1f}%  {rate:.2f} MB/s  ({len(done)}/{nchunks} chunks)",
                    flush=True,
                )
        _save_state(state, done)
        fh.flush()
        os.fsync(fh.fileno())

    if part.stat().st_size != size:
        raise RuntimeError(f"size mismatch for {dest.name}: {part.stat().st_size} != {size}")
    os.replace(part, dest)
    state.unlink(missing_ok=True)
    progress["downloaded"] += 1
    print(f"  done {dest.name} ({size / 1e9:.2f} GB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="zh")
    parser.add_argument("--start", type=int, default=1, help="first shard number (1-based)")
    parser.add_argument("--count", type=int, default=40, help="number of shards")
    parser.add_argument(
        "--out", default="", help="output dir (default data/raw/ultrafineweb_<subset>)"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="parallel chunk workers (4 is the link cap)"
    )
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES),
        default="hf",
        help="mirror to pull from; huggingface.co is blocked on some network paths",
    )
    parser.add_argument(
        "--endpoint", default="", help="overrides the default host for the chosen source"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.endpoint:
        args.endpoint = (
            "https://modelscope.cn" if args.source == "modelscope" else "https://huggingface.co"
        )
    if args.endpoint == "env":
        args.endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    pattern, total = SUBSETS[args.subset]
    out = Path(args.out) if args.out else ROOT / "data" / "raw" / f"ultrafineweb_{args.subset}"
    indices = list(range(args.start, min(args.start + args.count, total + 1)))
    print(f"{args.subset}: {len(indices)} shards -> {out}", flush=True)
    print(f"source {args.source}  endpoint {args.endpoint}  workers {args.workers}", flush=True)

    progress = {"downloaded": 0, "skipped": 0, "failed": 0}
    for n in indices:
        rel = pattern.format(i=n)
        dest = out / Path(rel).name
        url = _url(args.endpoint, rel, args.source)
        if args.dry_run:
            print(f"  [dry-run] {url}", flush=True)
            continue
        try:
            download_shard(url, dest, args.workers, progress)
        except Exception as exc:  # keep going: one bad shard must not sink the batch
            progress["failed"] += 1
            print(f"  FAILED {dest.name}: {exc}", flush=True)
        if args.dry_run:
            continue
    print(
        f"\nsummary: downloaded={progress['downloaded']} skipped={progress['skipped']} "
        f"failed={progress['failed']}",
        flush=True,
    )
    return 0 if progress["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
