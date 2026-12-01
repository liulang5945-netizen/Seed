"""Tests for the mojibake detection/repair module."""

from __future__ import annotations

import sys

sys.path.insert(0, r"E:\Seed")

from taiji.mojibake_clean import (
    detect_mojibake,
    marker_count,
    normalize_text,
    repair_document,
    repair_mojibake,
    repair_text_field,
)

GBK_MOJI_LAIZI = bytes.fromhex("e69da5e887aa").decode("gbk")
GBK_MOJI_XITONG = bytes.fromhex("e7b3bbe7bb9fe68f90e7a4ba").decode("gbk")


def _latin1_mojibake(text: str) -> str:
    return text.encode("utf-8").decode("latin-1")


def test_gbk_mojibake_repair() -> None:
    raw = GBK_MOJI_LAIZI
    assert detect_mojibake(raw)
    res = repair_mojibake(raw)
    assert res.repaired
    assert res.text == "来自"


def test_gbk_mojibake_phrase_repair() -> None:
    raw = GBK_MOJI_XITONG
    assert detect_mojibake(raw)
    res = repair_mojibake(raw)
    assert res.repaired
    assert res.text == "系统提示"


def test_latin1_mojibake_repair() -> None:
    raw = _latin1_mojibake("中文测试é")
    assert detect_mojibake(raw)
    res = repair_mojibake(raw)
    assert res.repaired
    assert res.text == "中文测试é"


def test_clean_chinese_unchanged() -> None:
    clean = "这是正常的中文文本，没有任何乱码。"
    assert not detect_mojibake(clean)
    res = repair_mojibake(clean)
    assert res.text == clean
    assert not res.changed


def test_replacement_char_flagged_not_repaired() -> None:
    raw = "正常文本中混入替换符\ufffd\ufffd"
    assert detect_mojibake(raw)
    res = repair_mojibake(raw)
    assert res.markers_before == 2
    assert not res.repaired


def test_normalize_control_chars() -> None:
    assert normalize_text("a\x00b\u200bc\ufeffd\r\ne") == "abcd\ne"


def test_repair_document_nested() -> None:
    doc = {
        "messages": [
            {"role": "system", "content": GBK_MOJI_LAIZI},
            {"role": "user", "content": "问题"},
        ],
        "n": 3,
    }
    new, stats = repair_document(doc)
    assert stats["detected"] >= 1 and stats["repaired"] >= 1
    assert new["messages"][0]["content"] == "来自"
    assert new["messages"][1]["content"] == "问题"
    assert new["n"] == 3


def test_repair_text_field_returns_stats() -> None:
    raw = GBK_MOJI_LAIZI
    text, repaired, before, after, enc = repair_text_field(raw)
    assert text == "来自"
    assert repaired and before > after
    assert enc in ("gb18030", "gbk", "big5", "cp1252", "latin-1")
    assert marker_count(raw) > 0
