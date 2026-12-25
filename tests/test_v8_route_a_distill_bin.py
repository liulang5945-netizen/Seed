"""Unit tests for scripts/training/build_v8_route_a_distill_bin.py."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from scripts.training.build_v8_route_a_distill_bin import (
    EOS_BYTE,
    EVAL_PROMPT_MARKERS,
    build_route_a_mix,
    check_clean_doc,
    encode_doc_uint16,
    export_teacher_prompts,
    generate_arith_logic_doc,
    generate_long_copy_recall_doc,
    is_repetitive_code,
    iter_bin_docs,
)


def test_builtin_drills_are_clean_and_eval_free() -> None:
    rng = random.Random(20261216)
    for _ in range(120):
        d1 = generate_arith_logic_doc(rng)
        assert check_clean_doc(d1, bucket="arith_logic") is None
        d2 = generate_long_copy_recall_doc(rng)
        assert check_clean_doc(d2, bucket="long_copy_recall") is None


def test_repetitive_code_filter() -> None:
    clean = (
        "def binary_search(nums, target):\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    )
    bad_consec = "def f():\n    x = x + 1\n    x = x + 1\n    x = x + 1\n    return x\n"
    bad_ratio = "\n".join(
        ["    total += item"] * 5 + ["def g(items):", "    total = 0", "    return total"]
    )
    assert not is_repetitive_code(clean)
    assert is_repetitive_code(bad_consec)
    assert is_repetitive_code(bad_ratio)


def test_build_route_a_mix_invariants(tmp_path: Path) -> None:
    v9_train = tmp_path / "train_v9.bin"
    v9_val = tmp_path / "val_v9.bin"
    qa_jsonl = tmp_path / "qa.jsonl"
    code_jsonl = tmp_path / "code.jsonl"
    out_dir = tmp_path / "out"

    with v9_train.open("wb") as f:
        for i in range(400):
            f.write(
                encode_doc_uint16(
                    f"真实中文语料样本编号 {i}：今天下午我们在实验室完成了新一轮性能测试，结果稳定。"
                ).tobytes()
            )
    val_secret = "这是一条只应该出现在验证集里的唯一文档，绝不能泄漏到路线A训练集。"
    with v9_val.open("wb") as f:
        f.write(encode_doc_uint16(val_secret).tobytes())

    qa_rows = [
        {
            "messages": [
                {"role": "user", "content": "解释一下什么是哈希表？"},
                {
                    "role": "assistant",
                    "content": "哈希表通过散列函数把键映射到数组槽位，实现均摊 O(1) 查找。",
                },
            ]
        },
        {"text": val_secret},
        {"text": "问：太阳为什么从东边升起？\n答：因为地球自西向东自转。"},
        {"text": "作为一个人工智能助手，我很高兴回答这个问题。"},
        {"text": "老师：同学们好，今天我们学习勾股定理。"},
    ]
    qa_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in qa_rows),
        encoding="utf-8",
    )

    code_rows = [
        {
            "text": (
                "def quicksort(arr):\n"
                "    if len(arr) <= 1:\n"
                "        return arr\n"
                "    pivot = arr[len(arr) // 2]\n"
                "    left = [x for x in arr if x < pivot]\n"
                "    mid = [x for x in arr if x == pivot]\n"
                "    right = [x for x in arr if x > pivot]\n"
                "    return quicksort(left) + mid + quicksort(right)"
            )
        },
        {"text": "def bad_loop():\n    x = x + 1\n    x = x + 1\n    x = x + 1\n    return x"},
        {"text": "def add(a, b):\n    return a + b"},
    ]
    code_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in code_rows),
        encoding="utf-8",
    )

    meta = build_route_a_mix(
        v9_train_bin=v9_train,
        v9_val_bin=v9_val,
        out_dir=out_dir,
        target_tokens=30_000,
        route_a_ratio=0.30,
        qa_jsonl=[qa_jsonl],
        code_jsonl=[code_jsonl],
        seed=42,
    )

    out_bin = out_dir / "train_v8_route_a_mix.bin"
    arr = np.fromfile(out_bin, dtype=np.uint16)
    assert len(arr) == meta["total_written_tokens"]
    assert int(arr[-1]) == EOS_BYTE
    assert 0.25 <= meta["route_a_ratio_actual"] <= 0.35

    for doc in iter_bin_docs(out_bin):
        txt = doc[:-1].astype(np.uint8).tobytes().decode("utf-8")
        assert val_secret not in txt
        for marker in EVAL_PROMPT_MARKERS:
            assert marker not in txt

    rej = meta["route_a_rejected_counts"]
    assert rej.get("qa_follow:exact_or_val_dup", 0) == 1
    assert rej.get("qa_follow:eval_prompt_leak", 0) == 1
    assert rej.get("qa_follow:external_persona", 0) == 1
    assert rej.get("qa_follow:teacher_script", 0) == 1
    assert rej.get("clean_code:code_repetition", 0) == 1
    assert rej.get("clean_code:eval_prompt_leak", 0) == 1

    prompt_file = export_teacher_prompts(out_dir)
    assert prompt_file.exists()
