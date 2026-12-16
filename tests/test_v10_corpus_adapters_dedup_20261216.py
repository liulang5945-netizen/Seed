"""Tests for the v10 corpus pipeline: chat/agent adapters, structured splits, global dedup."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.training.audit_v10_bundle import audit_bundle
from scripts.training.build_v10_curriculum_zh_bin import (
    build_v10_curriculum_bins,
    clean_v10_chunks,
    reject_reason,
)
from scripts.training.corpus_dedup_index import ManifestTask, build_manifest, load_hashes
from scripts.training.corpus_text_adapters import (
    adapt_agent,
    adapt_record,
    detect_script,
    split_structured_text,
)
from scripts.training.v10_corpus_plan import PLAN_SCHEMA, BucketSpec, SourceSpec, ValSpec


def _write_jsonl(path: Path, docs: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for doc in docs:
            if isinstance(doc, str):
                handle.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
            else:
                handle.write(json.dumps(doc, ensure_ascii=False) + "\n")


def _read_docs(path: Path) -> list[str]:
    array = np.fromfile(path, dtype=np.uint16)
    assert array.size > 0
    assert int(array[-1]) == 256
    docs: list[str] = []
    start = 0
    for end in np.flatnonzero(array == 256):
        end = int(end)
        docs.append(array[start:end].astype(np.uint8).tobytes().decode("utf-8"))
        start = end + 1
    assert start == array.size
    return docs


def test_chat_adapter_drops_system_and_labels_roles() -> None:
    record = {
        "kind": "chat",
        "messages": [
            {"role": "system", "content": "SYSTEM-PROMPT-XYZ"},
            {"role": "user", "content": [{"type": "text", "text": "CHAT-ZH-222 请解释潮汐。"}]},
            {"role": "assistant", "content": "潮汐由月球引力引起。CHAT-ZH-222"},
            {"role": "tool", "content": "TOOL-OUTPUT-SHOULD-DROP"},
        ],
    }
    adapted = adapt_record(record, "chat")
    assert adapted is not None
    assert "SYSTEM-PROMPT-XYZ" not in adapted.text
    assert "TOOL-OUTPUT-SHOULD-DROP" not in adapted.text
    assert adapted.text.startswith("用户：CHAT-ZH-222")
    assert "助手：潮汐由月球引力引起" in adapted.text
    assert adapted.script == "zh"

    english = adapt_record(
        {"kind": "chat", "messages": [{"role": "user", "content": "English only question?"}]},
        "chat",
    )
    assert english is not None and english.script == "en"
    assert detect_script("中文内容占多数，夹杂 English words。") == "zh"


def test_chat_adapter_unescapes_literal_escapes() -> None:
    record = {
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "第一行\\n第二行\\t缩进"},
            {"role": "assistant", "content": "用 `a\\nb` 表示换行，示例保留。"},
        ],
    }
    adapted = adapt_record(record, "chat")
    assert adapted is not None
    assert "用户：第一行\n第二行\t缩进" in adapted.text
    # Backtick-bearing content keeps its escapes (could be code or a teaching example).
    assert "`a\\nb`" in adapted.text
    assert adapted.stats is not None and adapted.stats["literal_escapes_unescaped"] == 2


def test_agent_adapter_drops_system_filters_logs_and_truncates() -> None:
    long_result = "\n".join(
        f"{i}|line {i} of file content with some code payload" for i in range(200)
    )
    raw = (
        "【系统】You are Codex. SYSTEM-AGENT-999\n"
        "【用户】AGENT-USER-888 please fix the bug\n"
        "【助手】AGENT-ASSIST-777 I will inspect the file.\n"
        '【工具调用】read_file({"path": "/tmp/app.py"})\n'
        f"【工具结果】{long_result}\n"
        "【工具结果】tests/test_app.py::test_one PASSED [ 50%]\n"
        "【工具结果】tests/test_app.py::test_two FAILED [100%]\n"
        "【续·承接上文】\n"
        "【助手】AGENT-ASSIST-777 Done.\n"
    )
    text, stats = adapt_agent(raw, max_tool_result_chars=600)
    assert "SYSTEM-AGENT-999" not in text
    assert "【用户】AGENT-USER-888" in text
    assert "【助手】AGENT-ASSIST-777" in text
    assert "【续·承接上文】" not in text
    assert "1|line 1" not in text  # line-number gutter stripped
    assert "line 1 of file content" in text
    assert "PASSED" not in text and "FAILED" not in text  # log-only results dropped
    assert text.count("［工具输出已截断］") == 1
    # The truncated result stays near the cap instead of being cut at document level.
    assert stats["system_chars_dropped"] > 0
    assert stats["tool_results_dropped"] == 2
    for chunk in split_structured_text(text, max_chars=400, min_bytes=20):
        assert len(chunk) <= 400


def test_structured_split_keeps_fences_and_sentences() -> None:
    prose = " ".join(
        f"Sentence {i} explains one self-contained detail about the structured splitter."
        for i in range(80)
    )
    chunks = split_structured_text(prose, max_chars=400, min_bytes=20)
    assert len(chunks) > 3
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert all(chunk.endswith(".") for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(prose.split())

    fenced = (
        "【助手】Here is the patch:\n```python\n"
        + "\n".join(f"value_{i} = {i}" for i in range(120))
        + "\n```\nThe end."
    )
    fenced_chunks = split_structured_text(fenced, max_chars=1200, min_bytes=20)
    assert fenced_chunks
    assert fenced_chunks[0].count("```") % 2 == 0 or "```python" not in fenced_chunks[0]
    assert "The end." in fenced_chunks[-1]

    # Unbreakable runs (no punctuation/whitespace) still respect the hard cap.
    solid = "长" * 2000
    solid_chunks = split_structured_text(solid, max_chars=300, min_bytes=0)
    assert sum(len(chunk) for chunk in solid_chunks) == 2000
    assert all(len(chunk) <= 300 for chunk in solid_chunks)


def test_manifest_reports_cross_file_unique_supply(tmp_path: Path) -> None:
    root = tmp_path / "root"
    shared = "SHARED-DOC-ALPHA 这是一段跨文件重复的正文内容。"
    near_prefix = "NEAR-PREFIX-BETA 相同的开头" + "不断重复的前缀内容" * 20
    _write_jsonl(root / "data/web.jsonl", [shared, near_prefix + "尾部甲"])
    _write_jsonl(
        root / "data/dialogue.jsonl",
        [shared, near_prefix + "尾部乙", "UNIQUE-DIALOGUE-DELTA 对话语料独有内容。"],
    )
    _write_jsonl(root / "data/extra.jsonl", ["UNCONSUMED-GAMMA 未被任何训练包消费的内容。"])
    tasks = [
        ManifestTask(0, "web", "data/web.jsonl"),
        ManifestTask(1, "dialogue", "data/dialogue.jsonl"),
        ManifestTask(2, "unconsumed", "data/extra.jsonl"),
    ]
    out = tmp_path / "manifest"
    report = build_manifest(root=root, out_dir=out, workers=1, tasks=tasks)
    assert report["global"]["docs"] == 6
    assert report["global"]["unique_docs"] == 4  # shared + one near-dup + dialogue + extra
    assert report["global"]["duplicate_docs"] == 2
    assert report["groups"]["web"]["unique_docs"] == 2
    assert report["groups"]["dialogue"]["unique_docs"] == 1
    assert report["groups"]["unconsumed"]["unique_docs"] == 1
    exact, prefix = load_hashes(out)
    assert exact.size == 5
    assert prefix.size == 4
    assert np.all(np.diff(exact) > 0) and np.all(np.diff(prefix) > 0)
    # The single exact-shared document is attributed to web and shows up as a web/dialogue overlap.
    overlaps = {(row["group_a"], row["group_b"]): row for row in report["top_cross_group_overlap"]}
    assert overlaps[("dialogue", "web")]["shared_docs"] == 1
    # dialogue's copy of SHARED-DOC is attributed to web (earlier priority).
    dialogue_task = next(task for task in report["tasks"] if task["group"] == "dialogue")
    assert dialogue_task["exact_dup_docs"] == 1
    assert dialogue_task["prefix_dup_docs"] == 1


def test_plan_weights_are_normalized() -> None:
    from scripts.training.v10_corpus_plan import TRAIN_BUCKETS, VAL_SOURCES

    assert abs(sum(bucket.weight for bucket in TRAIN_BUCKETS) - 1.0) < 1e-9
    assert abs(sum(spec.weight for spec in VAL_SOURCES) - 1.0) < 1e-9
    tags = [bucket.tag for bucket in TRAIN_BUCKETS]
    assert len(tags) == len(set(tags))
    assert all(bucket.synthetic == (not bucket.sources) for bucket in TRAIN_BUCKETS)
    # Every bucket either is synthetic or declares at least one real source.
    assert all(bucket.sources for bucket in TRAIN_BUCKETS if not bucket.synthetic)


def test_reject_reason_is_profile_scoped() -> None:
    assert (
        reject_reason("点击下方二维码关注我们，回复关键词领取资料。", profile="web")
        == "promo_boilerplate"
    )
    assert reject_reason("点击下方二维码关注我们，回复关键词领取资料。", profile="chat") is None
    assert (
        reject_reason("刘老师：同学们，今天学习第二课。", profile="synthetic_text")
        == "teacher_script"
    )
    assert reject_reason("刘老师：同学们，今天学习第二课。", profile="chat") is None
    assert reject_reason("示例代码：\n```html\n<div>hello</div>\n```", profile="code") is None
    assert (
        reject_reason("示例代码：\n```html\n<div>hello</div>\n```", profile="web") == "html_noise"
    )
    assert reject_reason("问：太阳为什么从东边升起？\n答：", profile="agent") == "eval_prompt_leak"
    assert clean_v10_chunks("太短", min_bytes=20)[0] == "too_short"


def _build_fixture(tmp_path: Path) -> tuple[Path, dict]:
    root = tmp_path / "root"
    out_dir = tmp_path / "out"
    data = root / "data"
    promo = "点击下方二维码关注公众号，回复关键词免费领取资料 PROMO-V10-666。"
    dup = "DUP-SHARED-777 这段正文同时出现在网页与对话语料中，用于验证跨来源去重。"
    near_a = "NEAR-PREFIX-V10 " + "相同前缀内容" * 20 + " 尾部甲 NEA-A"
    near_b = "NEAR-PREFIX-V10 " + "相同前缀内容" * 20 + " 尾部乙 NEA-B"
    val_doc = "VAL-SEEN-555 验证集文档，同时出现在训练网页源中，必须只保留在验证集。"
    long_article = " ".join(
        f"Sentence {i} covers one detail about long English corpus splitting." for i in range(90)
    )
    _write_jsonl(
        data / "web/train.jsonl",
        [
            "WEB-ONLY-A 唯一网页内容，介绍潮汐与月亮的关系。",
            dup,
            near_a,
            near_b,
            promo,
            val_doc,
        ],
    )
    _write_jsonl(data / "dialogue/train.jsonl", [dup, "DLG-ONLY-111 唯一对话语料内容。"])
    _write_jsonl(
        data / "chat/train.jsonl",
        [
            {
                "kind": "chat",
                "messages": [
                    {"role": "system", "content": "SYSTEM-PROMPT-XYZ"},
                    {"role": "user", "content": "CHAT-ZH-222 请解释为什么会有潮汐。"},
                    {"role": "assistant", "content": "潮汐主要由月球和太阳的引力造成。"},
                ],
            },
            {
                "kind": "chat",
                "messages": [
                    {"role": "user", "content": "CHAT-EN-333 What is a tide?"},
                    {"role": "assistant", "content": "A tide is the periodic rise of sea level."},
                ],
            },
            {"kind": "prose", "text": "CHAT-FILE-PROSE-SHOULD-NOT-APPEAR"},
        ],
    )
    long_result = "\n".join(f"{i}|value = {i}" for i in range(300))
    _write_jsonl(
        data / "agent/train.jsonl",
        [
            {
                "kind": "agent",
                "text": (
                    "【系统】You are Codex. SYSTEM-AGENT-999\n"
                    "【用户】AGENT-USER-888 fix the failing test\n"
                    "【助手】AGENT-ASSIST-777 I will read the file.\n"
                    '【工具调用】read_file({"path": "/tmp/app.py"})\n'
                    f"【工具结果】{long_result}\n"
                    "【工具结果】tests/test_app.py::test_one PASSED [ 50%]\n"
                    "【助手】AGENT-ASSIST-777 Done.\n"
                ),
            },
            {"kind": "agent", "text": "【系统】ONLY-SYSTEM-PROMPT"},
        ],
    )
    _write_jsonl(data / "en/train.jsonl", [long_article])
    _write_jsonl(data / "web/val.jsonl", [val_doc, "VAL-UNIQUE-999 验证集独有文档。"])

    buckets = (
        BucketSpec("web", 0.40, (SourceSpec("data/web/train.jsonl", profile="web"),)),
        BucketSpec(
            "dialogue", 0.15, (SourceSpec("data/dialogue/train.jsonl", profile="synthetic_text"),)
        ),
        BucketSpec(
            "chat",
            0.20,
            (
                SourceSpec(
                    "data/chat/train.jsonl",
                    adapter="chat",
                    profile="chat",
                    require_kind=("chat",),
                ),
            ),
        ),
        BucketSpec(
            "agent", 0.10, (SourceSpec("data/agent/train.jsonl", adapter="agent", profile="agent"),)
        ),
        BucketSpec("en", 0.10, (SourceSpec("data/en/train.jsonl", profile="web_en"),)),
        BucketSpec("synthetic", 0.05, synthetic=True),
    )
    val_specs = (ValSpec("val", 1.0, (SourceSpec("data/web/val.jsonl", profile="web"),)),)
    meta = build_v10_curriculum_bins(
        root=root,
        out_dir=out_dir,
        target_tokens=20_000,
        val_tokens=2_000,
        seed=202612161,
        max_chars=400,
        buckets=buckets,
        val_specs=val_specs,
    )
    return out_dir, meta


def test_build_v10_end_to_end(tmp_path: Path) -> None:
    out_dir, meta = _build_fixture(tmp_path)
    assert meta["schema"] == PLAN_SCHEMA
    train_bin = out_dir / "train_v10_curriculum_zh.bin"
    val_bin = out_dir / "val_v10_curriculum_zh.bin"
    assert train_bin.stat().st_size == meta["train_tokens"] * 2
    assert val_bin.stat().st_size == meta["val_tokens"] * 2
    assert 19_000 <= meta["train_tokens"] <= 20_000
    assert sum(meta["train_written_tokens"].values()) == meta["train_tokens"]

    train_docs = _read_docs(train_bin)
    val_docs = _read_docs(val_bin)
    train_text = "\n".join(train_docs)
    val_text = "\n".join(val_docs)

    assert len(train_docs) == len(set(train_docs))
    prefixes = ["".join(doc.split())[:120] for doc in train_docs]
    assert len(prefixes) == len(set(prefixes))
    assert "DUP-SHARED-777" in train_text
    assert train_text.count("DUP-SHARED-777") == 1
    assert (train_text.count("NEA-A") + train_text.count("NEA-B")) == 1

    # Chat rows are adapted: system prompt dropped, roles labelled, prose row kind-filtered.
    assert "SYSTEM-PROMPT-XYZ" not in train_text
    assert "用户：CHAT-ZH-222" in train_text
    assert "助手：潮汐主要由月球和太阳的引力造成。" in train_text
    assert "CHAT-EN-333" in train_text
    assert "CHAT-FILE-PROSE-SHOULD-NOT-APPEAR" not in train_text
    assert meta["kind_filtered_docs"].get("data/chat/train.jsonl", 0) >= 1

    # Agent rows: system prompt dropped, gutters stripped, log results filtered, user/assistant kept.
    assert "SYSTEM-AGENT-999" not in train_text
    assert "ONLY-SYSTEM-PROMPT" not in train_text
    assert "AGENT-USER-888" in train_text
    assert "AGENT-ASSIST-777" in train_text
    assert "1|value = 1" not in train_text
    assert "value = 1" in train_text
    assert "PASSED" not in train_text
    assert meta["adapter_stats"]["system_chars_dropped"] > 0
    assert meta["adapter_stats"]["tool_results_dropped"] >= 1

    # Web promo and val overlap are rejected.
    assert "PROMO-V10-666" not in train_text
    assert meta["content_filter_rejected_docs"].get("promo_boilerplate", 0) >= 1
    assert "VAL-SEEN-555" in val_text
    assert "VAL-SEEN-555" not in train_text
    assert "VAL-UNIQUE-999" in val_text
    assert meta["dedup"]["val_overlap_docs_skipped"] >= 1

    # Long English docs are split at sentence boundaries, never above max_chars.
    english_chunks = [doc for doc in train_docs if "Sentence 0 " in doc or "Sentence 1 " in doc]
    assert english_chunks
    assert all(len(chunk) <= 400 for chunk in english_chunks)
    assert all(chunk.endswith(".") for chunk in english_chunks)
    assert all(len(doc) <= 400 for doc in train_docs)
    assert meta["train_tokens_by_kind"]["chat"].get("chat", 0) > 0
    assert meta["train_tokens_by_kind"]["agent"].get("agent", 0) > 0

    report = audit_bundle(out_dir, max_chars=400)
    assert report["ok"] is True
    assert report["train"]["docs"] > 0 and report["val"]["docs"] > 0
    assert report["train"]["exact_duplicates"] == 0
    assert report["train"]["prefix_duplicates"] == 0
    assert report["train_val_exact_overlap_docs"] == 0
    assert report["train"]["max_doc_chars"] <= 400
