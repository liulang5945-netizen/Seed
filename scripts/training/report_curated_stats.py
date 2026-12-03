"""Report the composition of the curated Taiji corpora (`data/taiji_curated_v1`).

Produces per-bucket (zh/en/mixed) and per-source-family statistics plus a heuristic content
classification (classical poetry, MCQ/quiz, math, code, instruction, QA/knowledge, script/dialogue,
prose/story, chat) and a Markdown summary.

Usage: python scripts/training/report_curated_stats.py
Outputs: reports/taiji_curated_stats_20261201.json, reports/taiji_curated_stats_20261201.md
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CUR = ROOT / "data" / "taiji_curated_v1_clean"
OUT_JSON = ROOT / "reports" / "taiji_curated_stats_20261201.json"
OUT_MD = ROOT / "reports" / "taiji_curated_stats_20261201.md"

FAMILY_MAP = (
    ("simple_zh/simple_zh_texts.jsonl", "simple_zh · 诗文/散文"),
    ("simple_zh/shared_core.jsonl", "simple_zh · 综合（知识/故事/对话）"),
    ("simple_zh/dialogue_extended_clean.jsonl", "simple_zh · 指令问答对话"),
    ("p3b_all_fresh.jsonl", "p3b · 综合对话"),
    ("p3b_dialogue_fresh.jsonl", "p3b · 对话（fresh）"),
    ("p3b_dialogue_subset.jsonl", "p3b · 对话（subset）"),
    ("ultradata/SFT-2605/data/no_think/Chinese-general", "SFT-2605 · 中文通用问答"),
    ("ultradata/SFT-2605/data/no_think/Knowledge", "SFT-2605 · 百科知识"),
    ("ultradata/SFT-2605/data/no_think/Math", "SFT-2605 · 数学"),
    ("ultradata/SFT-2605/data/no_think/IF", "SFT-2605 · 指令遵循（多语）"),
    ("ultradata/derived/ultradata_sft_nothink_simplezh.jsonl", "derived · 中文精简 SFT"),
    ("ultradata/derived/ultradata_hetero_holdout_simplezh.jsonl", "derived · 中文留出 SFT"),
)

RE_MCQ = re.compile(r"(选项\s*[A-D]|\[[A-D]\]|（[A-D]）|\([A-D]\)|^[A-D][\.、．])", re.M)
RE_MATH = re.compile(r"(方程|函数|几何|概率|积分|导数|求解|计算|运算|平方根|约等于|等于多少)")
RE_CODE = re.compile(
    r"(def |class |import |```|function |#include|SELECT |printf\(|public class|std::)"
)
RE_INSTR = re.compile(
    r"^(请|帮我|帮忙|写一篇|写一段|生成|总结|翻译|改写|润色|列出|给出|解释|分析|用中文|根据)"
)
RE_QA = re.compile(r"(什么是|是什么|为什么|如何|怎么|怎样|哪一|是否|有哪些|请问|定义是)")
RE_SCRIPT = re.compile(r"^([^\n：:]{1,12})[：:]\s*\S", re.M)
RE_CLASSIC = re.compile(r"[之乎者也矣兮焉哉]")
RE_POETIC_LINE = re.compile(r"^[^\n]{4,9}[，。！？；：、]$")


def family_of(source: str) -> str:
    s = source[len("data/") :] if source.startswith("data/") else source
    for key, label in FAMILY_MAP:
        if s.startswith(key):
            return label
    if s.startswith("ultradata/SFT-Agent-2609/"):
        sub = s[len("ultradata/SFT-Agent-2609/") :]
        head = sub.split("/")[0] if "/" in sub else sub
        return f"SFT-Agent · {head}"
    if s.startswith("ultradata/RL-2609/"):
        sub = s[len("ultradata/RL-2609/") :]
        parts = sub.split("/")
        return f"RL-2609 · {parts[1] if len(parts) > 1 else sub}"
    return s


def text_of(rec: dict) -> str:
    if isinstance(rec.get("text"), str):
        return rec["text"]
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        return "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict))
    return ""


def _digits(text: str) -> int:
    return sum(c.isdigit() for c in text)


def classify(text: str, kind: str) -> str:
    """Heuristic topical category, priority ordered; conservative (avoids digit-only false hits)."""
    head = text[:2500]
    if RE_CODE.search(head):
        return "代码/技术"
    if RE_MCQ.search(head):
        return "选择题/评测题"
    if RE_MATH.search(head) and _digits(head) >= 4:
        return "数学/计算"
    if kind == "chat":
        first = head.split("\n", 1)[0] if head else ""
        if RE_INSTR.match(first) or RE_INSTR.match(head.lstrip()[:40]):
            return "指令/任务"
        if RE_QA.search(head[:600]):
            return "问答/百科"
        return "对话/闲聊"
    if kind == "prose":
        lines = [ln.strip() for ln in head.split("\n") if ln.strip()]
        if len(lines) >= 3:
            poetic = sum(1 for ln in lines if RE_POETIC_LINE.match(ln)) / len(lines)
            if poetic >= 0.45 and (RE_CLASSIC.search(head[:800]) or len(",，".join(lines)) > 40):
                return "古典诗文/词赋"
        if RE_SCRIPT.search(head) and head.count("：") >= 4:
            return "剧本/角色对话"
        if RE_INSTR.match(head.lstrip()[:40]):
            return "指令/任务"
        if RE_QA.search(head[:400]):
            return "问答/百科"
        return "散文/故事/其他"
    return "其他"


def _rows(counter: Counter, chars: Counter) -> list[dict]:
    return [{"name": k, "records": v, "chars": chars[k]} for k, v in counter.most_common()]


def main() -> int:
    buckets: dict[str, dict] = {}
    for lang in ("zh", "en", "mixed"):
        agg: dict = {
            "records": 0,
            "chars": 0,
            "prose": 0,
            "chat": 0,
            "families": Counter(),
            "family_chars": Counter(),
            "categories": Counter(),
            "category_chars": Counter(),
            "max_len": 0,
        }
        for split in ("train", "val"):
            path = CUR / lang / f"{split}.jsonl"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    text = text_of(rec)
                    n = len(text)
                    kind = rec.get("kind", "prose")
                    fam = family_of(rec.get("source", ""))
                    cat = classify(text, kind)
                    agg["records"] += 1
                    agg["chars"] += n
                    agg[kind] += 1
                    agg["families"][fam] += 1
                    agg["family_chars"][fam] += n
                    agg["categories"][cat] += 1
                    agg["category_chars"][cat] += n
                    agg["max_len"] = max(agg["max_len"], n)
        buckets[lang] = {
            "records": agg["records"],
            "chars": agg["chars"],
            "prose": agg["prose"],
            "chat": agg["chat"],
            "avg_chars": round(agg["chars"] / max(1, agg["records"]), 1),
            "max_chars": agg["max_len"],
            "families": _rows(agg["families"], agg["family_chars"]),
            "categories": _rows(agg["categories"], agg["category_chars"]),
        }
    total = {
        "records": sum(b["records"] for b in buckets.values()),
        "chars": sum(b["chars"] for b in buckets.values()),
        "prose": sum(b["prose"] for b in buckets.values()),
        "chat": sum(b["chat"] for b in buckets.values()),
    }
    payload = {
        "schema": "taiji-curated-stats-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "total": total,
        "buckets": buckets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 策展语料构成统计（`taiji-curated-v1`）",
        "",
        f"> 生成于 {payload['created_utc']}；记录数={total['records']:,}，字符数={total['chars']:,}；prose={total['prose']:,}，chat={total['chat']:,}",
        "",
    ]
    for lang, b in buckets.items():
        lines.append(
            f"## {lang}（{b['records']:,} 条，{b['chars']:,} 字符，平均 {b['avg_chars']} 字，最长 {b['max_chars']:,}）"
        )
        lines.append("")
        lines.append("### 按来源")
        lines.append("| 来源 | 记录数 | 字符数 |")
        lines.append("|---|---:|---:|")
        for f in b["families"]:
            lines.append(f"| {f['name']} | {f['records']:,} | {f['chars']:,} |")
        lines.append("")
        lines.append("### 按内容主题（启发式）")
        lines.append("| 类别 | 记录数 | 字符数 |")
        lines.append("|---|---:|---:|")
        for c in b["categories"]:
            lines.append(f"| {c['name']} | {c['records']:,} | {c['chars']:,} |")
        lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"total": total, "out": str(OUT_JSON), "md": str(OUT_MD)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
