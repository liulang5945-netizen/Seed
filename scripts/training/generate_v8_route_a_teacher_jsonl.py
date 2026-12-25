"""Generate Route A distilled QA / Clean Code JSONL via any OpenAI-compatible teacher endpoint.

Works with local Ollama (``http://localhost:11434/v1``), vLLM, LM Studio, or cloud OpenAI-compatible
APIs (e.g. Qwen3.5-4B / Qwen3-4B / Qwen3.6-35B-A3B). Features:
- Zero third-party HTTP dependencies (uses Python stdlib ``urllib.request``).
- Append-only resume: re-running appends new unique samples without overwriting prior work.
- Built-in quality & decontamination filtering via ``check_clean_doc`` (rejects eval prompt leaks,
  external persona strings, teacher-script boilerplate, and repetitive code before writing).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from scripts.training.build_v8_route_a_distill_bin import (
    TEACHER_PROMPT_SPECS,
    _digest64,
    check_clean_doc,
    normalize_for_dedup,
)

_QA_SUBPROMPTS = (
    "请出一道中文科学常识或生活因果问答题并给出 2-4 句严谨解答，格式为：\n问：...\n答：...",
    "请出一道严格格式遵循题（如要求恰好列出3条要点、或提取关键词、或改写病句）并给出标准示范，格式为：\n问：...\n答：...",
    "请写一段 120-250 字的原创中文短文，然后基于短文提出 2 个事实细节问题并只依据原文作答，格式为：\n短文：...\n问：...\n答：...",
    "请出一道中文成语或近义词辨析题，先解释差异再各造一个自然例句，格式为：\n问：...\n答：...",
    "请出一道分步骤实用操作指南问答（如排查网络、备份文件、整理笔记、时间规划等，3-5步），格式为：\n问：...\n答：...",
)

_CODE_SUBPROMPTS = (
    "请写一个 20-60 行的地道 Python 算法或数据结构函数（如二分查找、滑动窗口、拓扑排序、LRU 缓存、并查集等），附简明中文注释和 2 个断言测试。",
    "请写一个 20-60 行的实用 Python 文本/JSON/CSV/日志解析脚本，附清晰中文说明与边界输入处理。",
    "请写一个「Bug 定位与修复」教学示例：给出一段含真实逻辑缺陷的 15-35 行 Python 或 JavaScript 代码，用中文简述原因，再给出修复后的完整代码。",
    "请写一个 15-40 行的 SQL 数据分析示例（含表结构说明、聚合/窗口函数/多表 JOIN 查询语句及结果解释）。",
    "请写一个 25-60 行的面向对象小模块（如任务队列、限流器、简易状态机、配置校验器）并附 pytest 风格单元测试。",
)


def call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.85,
    max_tokens: int = 1024,
    timeout: int = 120,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    # Strip <think>...</think> blocks if a reasoning teacher emits them
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    return content


def load_seen_hashes(jsonl_path: Path) -> set[int]:
    seen: set[int] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = str(row.get("text", "")).strip()
            if txt:
                seen.add(_digest64(normalize_for_dedup(txt).encode("utf-8")))
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Route A teacher JSONL for Taiji V8.")
    parser.add_argument("--bucket", choices=("qa_follow", "clean_code"), required=True)
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    )
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", type=str, required=True, help="e.g. qwen3:4b or Qwen/Qwen3.5-4B")
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    spec = TEACHER_PROMPT_SPECS[args.bucket]
    system_prompt = spec["system_prompt"]
    subprompts = _QA_SUBPROMPTS if args.bucket == "qa_follow" else _CODE_SUBPROMPTS
    rng = random.Random(args.seed)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen = load_seen_hashes(args.out_jsonl)
    written = 0
    rejected = 0
    errors = 0

    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        for idx in range(args.num_samples):
            topic = rng.choice(spec["seed_topics"])
            sub = rng.choice(subprompts)
            user_prompt = f"主题方向：{topic}\n任务要求：{sub}\n请确保内容具体、新颖、不重复套话。"
            try:
                text = call_chat_completion(
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                )
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                errors += 1
                print(f"[{idx + 1}/{args.num_samples}] API error ({errors}): {exc}")
                time.sleep(2.0)
                continue

            reason = check_clean_doc(text, bucket=args.bucket)
            if reason is not None:
                rejected += 1
                continue
            h = _digest64(normalize_for_dedup(text).encode("utf-8"))
            if h in seen:
                rejected += 1
                continue
            seen.add(h)
            row = {"text": text, "bucket": args.bucket, "teacher": args.model}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            written += 1
            if written % 20 == 0:
                print(f"Progress: written={written}, rejected={rejected}, errors={errors}")

    print(f"Done: written={written}, rejected={rejected}, errors={errors}, out={args.out_jsonl}")


if __name__ == "__main__":
    main()
