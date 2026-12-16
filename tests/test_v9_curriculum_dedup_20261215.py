"""Tests for the v9 curriculum builder v2 rebuild (dedup, filters, code mix, splitting)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.training.build_v8_curriculum_zh_bin import generate_synthetic_cognitive_doc
from scripts.training.build_v9_curriculum_zh_bin import (
    build_v9_curriculum_bins,
    clean_v9_chunks,
    split_text_into_chunks,
)


def _write_jsonl(path: Path, docs: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            if isinstance(doc, dict):
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            else:
                fh.write(json.dumps({"text": str(doc)}, ensure_ascii=False) + "\n")


def _read_docs(path: Path) -> list[str]:
    arr = np.fromfile(path, dtype=np.uint16)
    assert arr.size > 0
    assert int(arr[-1]) == 256
    docs: list[str] = []
    start = 0
    for e in np.flatnonzero(arr == 256):
        e = int(e)
        docs.append(arr[start:e].astype(np.uint8).tobytes().decode("utf-8"))
        start = e + 1
    assert start == arr.size
    return docs


def _build_fixture(tmp_path: Path) -> tuple[Path, dict]:
    root = tmp_path / "root"
    out = tmp_path / "out"
    data = root / "data"

    dup_doc = "重复测试样本：这是一段用于验证跨来源精确去重的唯一正文，编号DUP-UNIQUE-7319。"
    shared = "近重复测试样本开头：" + "相同的开头内容用于测试前缀去重" * 8
    near_a = shared + "结尾甲 NEA-UNIQUE-A"
    near_b = shared + "结尾乙 NEA-UNIQUE-B"
    promo = "点击下方二维码关注我们，回复关键词即可免费领取资料，促销标记PROMO-9917。"
    book = (
        "某书出版信息：出版社：测试出版社；开本：16；装帧：平装；ISBN 978-7-000-00000-0；"
        "条形码：1234567890；定价：39元。BOOK-META-6210"
    )
    chapter = "第一章 测试起点\n这是用于测试章节小说过滤的正文内容 CHAPTER-MARK-5521。"
    teacher = "刘老师: 同学们，今天我们来学习测试课程，这是课堂脚本标记TEACHER-MARK-8852。"
    teacher2 = "王老师：学生们，今天我们来学习另一节测试课程，TH2-MARK-6631。"
    code_ok = "代码实现示例：\ndef add_numbers(a, b):\n    return a + b\n# CODE-MARK-OK-4412"
    code_knowledge = (
        "通用知识非代码样本：这是一段普通中文散文，用来确认 kind 过滤生效 KNOWNLEDGE-ONLY-7742。"
    )
    en_doc = "A normal English document about geography and rivers. RIVER-UNIQUE-3321."
    long_article = " ".join(
        f"Sentence number {i} covers a distinct detail about testing the splitter."
        for i in range(120)
    )
    eval_prompt_en = "The quick brown fox jumps over the lazy dog. PROMPT-LEAK-2288."

    _write_jsonl(
        data / "clean_ultrafineweb/zh_v2/train.jsonl",
        [
            dup_doc,
            near_a,
            near_b,
            promo,
            book,
            chapter,
            "唯一网页文章：用于验证去重后仍保留正常内容，标记 UF-UNIQUE-9091。",
        ],
    )
    _write_jsonl(
        data / "taiji_curated_v1_clean/zh/train.jsonl",
        [dup_doc, teacher, teacher2, "精选语料唯一内容，标记 CUR-UNIQUE-1173。"],
    )
    _write_jsonl(
        data / "taiji_corpus_v7_1/zh_knowledge_train.jsonl",
        ["知识语料唯一内容，介绍海洋潮汐现象，标记 KNOW-UNIQUE-4432。"],
    )
    dialogue_doc = (
        "问：如何验证训练语料？\n答：先检查重复率，再检查领域配比与过滤规则。DLG-UNIQUE-5502"
    )
    shared_doc = "共享核心唯一故事：小镇图书馆来了一批新书，标记 SHARED-UNIQUE-6673。"
    texts_doc = "文本合集唯一内容，用于测试该来源可以正常读取，标记 TEXTS-UNIQUE-8874。"
    _write_jsonl(data / "simple_zh/dialogue_extended_clean.jsonl", [dialogue_doc])
    _write_jsonl(data / "simple_zh/shared_core.jsonl", [shared_doc])
    _write_jsonl(data / "simple_zh/simple_zh_texts.jsonl", [texts_doc])
    _write_jsonl(
        data / "taiji_corpus_v7/zh_reasoning_code_train.jsonl",
        [
            {"kind": "knowledge", "source": "simple_zh", "text": code_knowledge},
            {"kind": "code", "source": "test-code", "text": code_ok},
        ],
    )
    _write_jsonl(
        data / "clean_ultrafineweb/en_v2/train.jsonl",
        [en_doc, eval_prompt_en, long_article],
    )
    _write_jsonl(data / "curriculum_v2/train.jsonl", ["课程核心唯一内容，标记 CORE-UNIQUE-3371。"])
    _write_jsonl(
        data / "curriculum_v2/classics.jsonl",
        ["经典唯一段落：天地玄黄，宇宙洪荒。CLASSIC-UNIQUE-9972。"],
    )
    _write_jsonl(
        data / "taiji_corpus_v7/authored_core_zh.jsonl",
        ["自著核心唯一内容，标记 AUTHORED-UNIQUE-1193。"],
    )

    # Validation fixtures (small; synthetic val fills the remaining budget).
    _write_jsonl(
        data / "clean_ultrafineweb/zh_v2/val.jsonl", ["验证集网页文章，标记 VAL-UF-1102。"]
    )
    _write_jsonl(
        data / "taiji_corpus_v7_1/zh_knowledge_val.jsonl", ["验证集知识文章，标记 VAL-KNOW-1203。"]
    )
    _write_jsonl(
        data / "clean_ultrafineweb/en_v2/val.jsonl",
        ["A held-out English validation document. VAL-EN-1304."],
    )
    _write_jsonl(
        data / "taiji_corpus_v7_1/zh_code_val.jsonl", ["代码验证示例：VALID_CODE_MARK_1405"]
    )

    meta = build_v9_curriculum_bins(
        root=root,
        out_dir=out,
        target_tokens=80_000,
        val_tokens=4_000,
        seed=202612081,
        max_chars=6000,
    )
    return out, meta


def test_clean_v9_filters_and_profiles() -> None:
    teacher = "刘老师: 同学们，今天我们来学习测试课程。"
    assert clean_v9_chunks(teacher, profile="synthetic_text")[0] == "teacher_script"
    assert (
        clean_v9_chunks("王老师：学生们，今天我们来学习另一节测试课程。", profile="web")[0]
        == "teacher_script"
    )
    assert (
        clean_v9_chunks("正常文章：老师讲述了这段历史，但没有使用冒号对白。", profile="web")[0]
        is None
    )

    promo = "点击下方二维码关注我们，回复关键词即可免费领取资料。"
    reason, chunks = clean_v9_chunks(promo, profile="web")
    assert reason == "promo_boilerplate"
    assert chunks == []
    # Profile scoping: synthetic/simple_zh stories mentioning "二维码" are not web promo noise.
    assert (
        clean_v9_chunks("故事里的人物用手机扫码支付了车费。", profile="synthetic_text")[0] is None
    )

    book = "出版信息：出版社：某社；开本：16；ISBN 978-7-000-00000-0；条形码：1234567890。"
    assert clean_v9_chunks(book, profile="web")[0] == "book_metadata"
    assert clean_v9_chunks(book, profile="synthetic_text")[0] is None

    chapter = "第一章 起点\n正文内容在这里继续发展。"
    assert clean_v9_chunks(chapter, profile="web")[0] == "chapter_serial"
    assert clean_v9_chunks(chapter, profile="generic")[0] is None

    prompt_doc = "The quick brown fox jumps over the lazy dog. 额外的翻译练习。"
    assert clean_v9_chunks(prompt_doc, profile="generic")[0] == "eval_prompt_leak"
    assert clean_v9_chunks(prompt_doc, profile="generic", check_eval_prompts=False)[0] is None
    assert (
        clean_v9_chunks("北京是中国的首都，位于华北平原北部。", profile="generic")[0]
        == "eval_prompt_leak"
    )


def test_split_text_keeps_sentences_and_content() -> None:
    text = " ".join(
        f"Sentence number {i} covers a distinct detail about the splitter." for i in range(60)
    )
    chunks = split_text_into_chunks(text, max_chars=400, min_bytes=20)
    assert len(chunks) > 5
    assert all(len(c) <= 400 for c in chunks)
    assert all(c.endswith(".") for c in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())
    # Oversized single sentence without punctuation falls back to clean hard splits.
    giant = "中文句子没有标点" * 100
    pieces = split_text_into_chunks(giant, max_chars=120, min_bytes=20)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)
    assert "".join(pieces) == giant


def test_synthetic_wide_generator_deterministic_and_diverse() -> None:
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    docs_a = [generate_synthetic_cognitive_doc(rng_a, i, wide=True)[1] for i in range(4000)]
    docs_b = [generate_synthetic_cognitive_doc(rng_b, i, wide=True)[1] for i in range(4000)]
    assert docs_a == docs_b
    assert len(set(docs_a)) >= 3950
    assert all("个铅笔" not in d for d in docs_a)
    # Verify arithmetic answers remain exact in wide mode.
    import re

    for d in docs_a[:400]:
        m = re.fullmatch(r"计算：(\d+) \+ (\d+) = (\d+)", d)
        if m:
            assert int(m.group(1)) + int(m.group(2)) == int(m.group(3))


def test_build_v9_fixture_end_to_end(tmp_path: Path) -> None:
    out, meta = _build_fixture(tmp_path)
    assert meta["schema"] == "taiji-v9-curriculum-zh-v2"
    train_bin = out / "train_v9_curriculum_zh.bin"
    val_bin = out / "val_v9_curriculum_zh.bin"
    assert train_bin.stat().st_size == meta["train_tokens"] * 2
    assert val_bin.stat().st_size == meta["val_tokens"] * 2
    assert 70_000 <= meta["train_tokens"] <= 80_000
    assert 0 < meta["val_tokens"] <= 4_000
    assert sum(meta["train_written_tokens"].values()) == meta["train_tokens"]
    train_arr = np.fromfile(train_bin, dtype=np.uint16)
    assert sum(meta["train_docs"].values()) == int(np.count_nonzero(train_arr == 256))
    assert int(train_arr[-1]) == 256

    train_docs = _read_docs(train_bin)
    val_docs = _read_docs(val_bin)
    train_text = "\n".join(train_docs)
    val_text = "\n".join(val_docs)

    # Global dedup: every emitted doc is unique both exactly and by 120-char normalized prefix.
    assert len(train_docs) == len(set(train_docs))
    prefixes = ["".join(d.split())[:120] for d in train_docs]
    assert len(prefixes) == len(set(prefixes))
    assert len(val_docs) == len(set(val_docs))
    assert meta["dedup"]["exact_duplicate_docs_skipped"] >= 1
    assert meta["dedup"]["near_duplicate_docs_skipped"] >= 1
    assert meta["dedup"]["exact_duplicate_tokens_skipped"] >= 1

    # Duplicated / near-duplicated fixture docs: one copy total.
    assert train_text.count("DUP-UNIQUE-7319") == 1
    assert (train_text.count("NEA-UNIQUE-A") + train_text.count("NEA-UNIQUE-B")) == 1

    # Web-noise, teacher-script, and eval-prompt docs rejected and never emitted.
    for marker in (
        "PROMO-9917",
        "BOOK-META-6210",
        "CHAPTER-MARK-5521",
        "TEACHER-MARK-8852",
        "TH2-MARK-6631",
        "PROMPT-LEAK-2288",
    ):
        assert marker not in train_text
        assert marker not in val_text
    rejects = meta["content_filter_rejected_docs"]
    for reason in (
        "promo_boilerplate",
        "book_metadata",
        "chapter_serial",
        "teacher_script",
        "eval_prompt_leak",
    ):
        assert rejects.get(reason, 0) >= 1

    # Code bucket only takes kind == "code" from the mixed reasoning file.
    assert "CODE-MARK-OK-4412" in train_text
    assert "KNOWNLEDGE-ONLY-7742" not in train_text
    assert (
        meta["kind_filtered_docs"].get("data/taiji_corpus_v7/zh_reasoning_code_train.jsonl", 0) >= 1
    )

    # Long English doc is split at sentence boundaries; no chunk is a mid-sentence hard cut.
    long_chunks = [d for d in train_docs if "Sentence number" in d]
    assert long_chunks
    assert all(len(c) <= 6000 for c in long_chunks)
    assert all(c.endswith(".") for c in long_chunks)
    assert "Sentence number 0 " in long_chunks[0]
    assert "PROMPT-LEAK-2288" not in train_text

    # Held-out val docs never leak into train; both bins are valid UTF-8 and end on EOS.
    for marker in ("VAL-UF-1102", "VAL-KNOW-1203", "VAL-EN-1304", "VALID_CODE_MARK_1405"):
        assert marker in val_text
        assert marker not in train_text
    for doc in train_docs + val_docs:
        doc.encode("utf-8")
    assert meta["dedup"]["val_overlap_docs_skipped"] >= 1
    assert meta["val_internal_duplicate_docs"] == {} or isinstance(
        meta["val_internal_duplicate_docs"], dict
    )
    # val_copy_recall.jsonl is rewritten with 200 deduplicated synthetic records.
    synth_records = [
        json.loads(line)
        for line in (out / "val_copy_recall.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(synth_records) == 200
    assert len({r["text"] for r in synth_records}) == 200
