"""Build clean curriculum + synthetic copy/recall/reasoning `uint16` binaries for Taiji v5 (`r8+`).

Combines clean modern Chinese, curated dialogue/QA, core facts, verifiable arithmetic/code,
knowledge retention, and procedurally synthesized in-context copy/recall/fact-update drills into
strictly deduplicated, interleaved `train_v8_curriculum_zh.bin` and `val_v8_curriculum_zh.bin`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

EOS_BYTE = 256

_BOILERPLATE_LINE_RE = re.compile(r"^(?:作者|来源|出处)\s*[：:].*$")
_EXTERNAL_PERSONA_PATTERNS = (
    "ChatGPT",
    "OpenAI",
    "Anthropic",
    "Claude",
    "DeepSeek",
    "通义千问",
    "文心一言",
    "作为一个人工智能助手",
    "as an AI language model",
)

_NAMES = (
    "张伟",
    "李娜",
    "王芳",
    "刘洋",
    "陈静",
    "杨敏",
    "赵磊",
    "黄丽",
    "周杰",
    "吴强",
    "徐敏",
    "孙超",
    "马丽",
    "朱军",
    "胡婷",
    "郭峰",
    "林浩",
    "何雪",
    "高明",
    "罗丹",
    "梁宇",
    "宋佳",
    "郑毅",
    "谢芳",
)
_CITIES = (
    "北京",
    "上海",
    "南京",
    "成都",
    "杭州",
    "武汉",
    "西安",
    "广州",
    "苏州",
    "青岛",
    "长沙",
    "重庆",
    "厦门",
    "大连",
    "沈阳",
    "昆明",
)
_OBJECTS = (
    "蓝色笔记本",
    "红色雨伞",
    "银色钢笔",
    "黑色背包",
    "白色茶杯",
    "绿色台灯",
    "木质书签",
    "玻璃水瓶",
    "机械键盘",
    "帆布画袋",
    "旧地图",
    "指南针",
    "放大镜",
    "黄铜钥匙",
    "折纸鹤",
    "词典",
)
_COLORS = ("蓝色", "红色", "绿色", "黄色", "白色", "黑色", "银色", "紫色", "橙色", "棕色")
_DISTRACTORS = (
    "今天下午校园里的桂花开了，微风吹过让人感到十分清爽。",
    "图书馆三楼的阅览室新到了一批自然科学与历史地理类的参考书。",
    "实验记录显示室内温度保持在二十四摄氏度，湿度为百分之四十五。",
    "列车按时经过长江大桥，窗外可以看见宽阔的江面与来往的货船。",
    "气象台预报明天清晨会有小雨，外出时建议多留意路面湿滑情况。",
    "植物园东门旁边种着几棵银杏树，每年深秋叶子都会变成金黄色。",
    "技术团队昨晚完成了日常数据备份，所有检查项均显示正常通过。",
    "社区活动中心每周六上午都会举办面向青少年和家长的科普讲座。",
)


def _digest16(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def clean_curriculum_text(raw: str, *, min_bytes: int = 20, max_chars: int = 6000) -> str | None:
    """Normalize newlines/boilerplate and filter external AI personas or overly short fragments."""
    txt = (
        raw.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    lines = [ln.rstrip() for ln in txt.split("\n")]
    while lines and (not lines[0].strip() or _BOILERPLATE_LINE_RE.match(lines[0].strip())):
        lines.pop(0)
    cleaned = re.sub(r"\n+", "\n", "\n".join(ln for ln in lines if ln.strip())).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    for pat in _EXTERNAL_PERSONA_PATTERNS:
        if pat in cleaned:
            return None
    if "课程过程：" in cleaned or ("老师：" in cleaned and "同学们" in cleaned):
        return None
    if cleaned.startswith(("从0数到", "从1数到")):
        return None
    b_len = len(cleaned.encode("utf-8"))
    if b_len < min_bytes:
        return None
    return cleaned


def generate_synthetic_cognitive_doc(
    rng: np.random.Generator, task_idx: int, *, wide: bool = False
) -> tuple[str, str]:
    """Generate a verifiable Chinese drill across recall, update, arithmetic, or exact span copy.

    ``wide=True`` enlarges the numeric/string parameter spaces (used by the v9 rebuild) so
    generated drills do not collide with each other at the rates of the original templates.
    """
    kind_id = int(task_idx % 4)
    if kind_id == 0:
        # Multi-entity attribute recall across distractors
        picks = rng.choice(len(_NAMES), size=3, replace=False)
        cities = rng.choice(len(_CITIES), size=3, replace=False)
        objs = rng.choice(len(_OBJECTS), size=3, replace=False)
        ages = rng.integers(6 if wide else 8, 90 if wide else 45, size=3)
        facts: list[str] = []
        for k in range(3):
            facts.append(
                f"{_NAMES[int(picks[k])]}今年{int(ages[k])}岁，来自{_CITIES[int(cities[k])]}，"
                f"随身带着一个{_OBJECTS[int(objs[k])]}。"
            )
        target = int(rng.integers(0, 3))
        d1 = _DISTRACTORS[int(rng.integers(0, len(_DISTRACTORS)))]
        d2 = _DISTRACTORS[int(rng.integers(0, len(_DISTRACTORS)))]
        ask_type = int(rng.integers(0, 3))
        t_name = _NAMES[int(picks[target])]
        if ask_type == 0:
            q = f"请问{t_name}今年几岁？"
            a = f"{t_name}今年{int(ages[target])}岁。"
        elif ask_type == 1:
            q = f"请问{t_name}来自哪个城市？"
            a = f"{t_name}来自{_CITIES[int(cities[target])]}。"
        else:
            q = f"请问{t_name}随身带着什么物品？"
            a = f"{t_name}随身带着一个{_OBJECTS[int(objs[target])]}。"
        return "multi_entity_recall", f"记录：{' '.join(facts)}\n{d1}\n{d2}\n问：{q}\n答：{a}"

    if kind_id == 1:
        # Explicit fact update / supersede
        name = _NAMES[int(rng.integers(0, len(_NAMES)))]
        c_old, c_new = [int(x) for x in rng.choice(len(_CITIES), size=2, replace=False)]
        col_old, col_new = [int(x) for x in rng.choice(len(_COLORS), size=2, replace=False)]
        d1 = _DISTRACTORS[int(rng.integers(0, len(_DISTRACTORS)))]
        if int(rng.integers(0, 2)) == 0:
            doc = (
                f"初始信息：{name}目前居住在{_CITIES[c_old]}。\n{d1}\n"
                f"最新更正：{name}已经搬家到{_CITIES[c_new]}，不再住在{_CITIES[c_old]}。\n"
                f"问：{name}现在居住在哪个城市？\n答：根据最新更正，{name}现在居住在{_CITIES[c_new]}。"
            )
        else:
            if wide:
                v_old = int(rng.integers(2, 50))
                v_new = int(rng.integers(51, 200))
            else:
                v_old = int(rng.integers(5, 30))
                v_new = int(rng.integers(31, 90))
            doc = (
                f"记录更新：{name}的{_COLORS[col_old]}文件夹编号原本是{v_old}。\n{d1}\n"
                f"最新通知：旧文件夹已作废，现在改为{_COLORS[col_new]}文件夹，新编号是{v_new}。\n"
                f"问：{name}现在的文件夹颜色和编号是什么？\n"
                f"答：现在是{_COLORS[col_new]}文件夹，新编号是{v_new}。"
            )
        return "fact_update", doc

    if kind_id == 2:
        # Exact arithmetic word problem or bare calculation
        op_mode = int(rng.integers(0, 3))
        if op_mode == 0:
            if wide:
                lhs = int(rng.integers(2, 2000))
                rhs = int(rng.integers(2, 2000))
            else:
                lhs = int(rng.integers(10, 250))
                rhs = int(rng.integers(10, 250))
            ans_sum = lhs + rhs
            return "arithmetic", f"计算：{lhs} + {rhs} = {ans_sum}"
        if op_mode == 1:
            if wide:
                start = int(rng.integers(10, 100))
                gave = int(rng.integers(1, start - 1))
                bought = int(rng.integers(5, 60))
            else:
                start = int(rng.integers(20, 80))
                gave = int(rng.integers(3, min(19, start - 1)))
                bought = int(rng.integers(4, 35))
            left = start - gave
            ans = left + bought
            items = (("苹果", "个"), ("铅笔", "支"), ("故事书", "本"), ("橘子", "个"))
            item, unit = items[int(rng.integers(0, len(items)))]
            name = _NAMES[int(rng.integers(0, len(_NAMES)))]
            if wide:
                return (
                    "arithmetic_word",
                    f"题目：{name}有{start}{unit}{item}，送给同学{gave}{unit}，又新买了{bought}{unit}，"
                    f"现在一共有多少{unit}{item}？\n"
                    f"解答：先算送出后剩余：{start} - {gave} = {left}；再加上新买的：{left} + {bought} = {ans}。\n"
                    f"答：{name}现在一共有{ans}{unit}{item}。",
                )
            return (
                "arithmetic_word",
                f"题目：{name}有{start}个{item}，送给同学{gave}个，又新买了{bought}个，现在一共有多少个{item}？\n"
                f"解答：先算送出后剩余：{start} - {gave} = {left}；再加上新买的：{left} + {bought} = {ans}。\n"
                f"答：{name}现在一共有{ans}个{item}。",
            )
        if wide:
            p1 = int(rng.integers(2, 100))
            n1 = int(rng.integers(2, 20))
            extra = int(rng.integers(1, 201))
        else:
            p1 = int(rng.integers(3, 15))
            n1 = int(rng.integers(2, 9))
            extra = int(rng.integers(5, 40))
        sub = p1 * n1
        ans = sub + extra
        return (
            "arithmetic_mul",
            f"题目：每盒有{p1}块积木，买了{n1}盒，桌面上原本还有{extra}块，合起来共有多少块积木？\n"
            f"解答：{p1} × {n1} = {sub}，{sub} + {extra} = {ans}。\n答：一共有{ans}块积木。",
        )

    # Exact span copy & code/ID echo across distractor text (diverse phrasings)
    code = (
        f"{('TJ', 'XK', 'BN', 'ZD')[int(rng.integers(0, 4))]}-"
        f"{int(rng.integers(100, 10000 if wide else 999))}-"
        f"{chr(65 + int(rng.integers(0, 26)))}{chr(65 + int(rng.integers(0, 26)))}"
    )
    city = _CITIES[int(rng.integers(0, len(_CITIES)))]
    obj = _OBJECTS[int(rng.integers(0, len(_OBJECTS)))]
    name = _NAMES[int(rng.integers(0, len(_NAMES)))]
    d1 = _DISTRACTORS[int(rng.integers(0, len(_DISTRACTORS)))]
    copy_style = int(rng.integers(0, 4))
    if copy_style == 0:
        target_phrase = f"关键口令为“{code}”，核验物品为“{city}{obj}”"
        doc = f"备忘：{target_phrase}。\n说明：{d1}\n请准确复述备忘里的口令与物品。\n答：{target_phrase}。"
    elif copy_style == 1:
        doc = (
            f"档案登记：{name}于{city}提交了{obj}，档案编号为{code}。\n{d1}\n"
            f"问题：请逐字写出上述档案的编号与物品。\n回答：编号为{code}，物品是{city}{obj}。"
        )
    elif copy_style == 2:
        quote = f"{name}在{city}遗失了一个{obj}，登记码{code}"
        doc = f"原文：“{quote}。”\n附注：{d1}\n任务：请一字不差地照抄原文句子。\n结果：{quote}。"
    else:
        doc = (
            f"交接单号：{code}｜负责人：{name}｜城市：{city}｜工具：{obj}。\n{d1}\n"
            f"问：交接单号和负责人分别是什么？\n答：交接单号是{code}，负责人是{name}。"
        )
    return ("exact_copy", doc)


def _iter_jsonl_texts(paths: list[Path], *, min_bytes: int = 20) -> Iterator[str]:
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    raw = str(obj.get("text", obj.get("content", "")))
                elif isinstance(obj, str):
                    raw = obj
                else:
                    continue
                cleaned = clean_curriculum_text(raw, min_bytes=min_bytes)
                if cleaned is not None:
                    yield cleaned


def _encode_doc_tokens(text: str) -> list[int]:
    return [*text.encode("utf-8", errors="ignore"), EOS_BYTE]


def build_v8_curriculum_bins(
    *,
    root: Path,
    out_dir: Path,
    target_tokens: int = 120_000_000,
    val_tokens: int = 1_000_000,
    seed: int = 202612061,
) -> dict[str, Any]:
    """Build interleaved `train_v8_curriculum_zh.bin` & held-out `val_v8_curriculum_zh.bin`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train_v8_curriculum_zh.bin"
    val_bin = out_dir / "val_v8_curriculum_zh.bin"
    val_synth_jsonl = out_dir / "val_copy_recall.jsonl"
    meta_path = out_dir / "v8_curriculum_meta.json"

    val_digests: set[str] = set()
    val_buf: list[int] = []
    val_source_tokens: dict[str, int] = {}

    # 1) Held-out validation stream (~1M tokens, classroom-free balanced mix)
    val_sources: list[tuple[str, list[Path], int]] = [
        (
            "val_v7_1_knowledge",
            [root / "data/taiji_corpus_v7_1/zh_knowledge_val.jsonl"],
            int(val_tokens * 0.25),
        ),
        (
            "val_dialogue_clean",
            [root / "data/simple_zh/dialogue_extended_clean.jsonl"],
            int(val_tokens * 0.25),
        ),
        ("val_shared_core", [root / "data/simple_zh/shared_core.jsonl"], int(val_tokens * 0.15)),
        ("val_curriculum_v2", [root / "data/curriculum_v2/val.jsonl"], int(val_tokens * 0.10)),
        (
            "val_en_clean",
            [root / "data/clean_ultrafineweb/en_v2/val.jsonl"],
            int(val_tokens * 0.10),
        ),
        (
            "val_v7_1_code",
            [root / "data/taiji_corpus_v7_1/zh_code_val.jsonl"],
            int(val_tokens * 0.05),
        ),
    ]
    for tag, paths, quota in val_sources:
        toks_taken = 0
        for idx, doc in enumerate(_iter_jsonl_texts(paths)):
            if tag in ("val_dialogue_clean", "val_shared_core") and idx % 50 != 0:
                continue
            dig = _digest16(doc)
            if dig in val_digests:
                continue
            enc = _encode_doc_tokens(doc)
            val_digests.add(dig)
            val_buf.extend(enc)
            toks_taken += len(enc)
            if toks_taken >= quota:
                break
        val_source_tokens[tag] = toks_taken

    # Held-out synthetic copy/recall/update/arithmetic drills (200 unseen examples)
    val_rng = np.random.default_rng(seed + 1)
    synth_val_quota = max(0, val_tokens - len(val_buf))
    synth_val_tokens = 0
    synth_records: list[dict[str, str]] = []
    idx = 0
    while synth_val_tokens < synth_val_quota or len(synth_records) < 200:
        kind, doc = generate_synthetic_cognitive_doc(val_rng, idx)
        idx += 1
        dig = _digest16(doc)
        if dig in val_digests:
            continue
        val_digests.add(dig)
        if len(synth_records) < 200:
            synth_records.append({"kind": kind, "text": doc})
        if synth_val_tokens < synth_val_quota:
            enc = _encode_doc_tokens(doc)
            val_buf.extend(enc)
            synth_val_tokens += len(enc)
    val_source_tokens["val_synthetic_cognitive"] = synth_val_tokens

    val_arr = np.asarray(val_buf[:val_tokens], dtype=np.uint16)
    val_arr.tofile(val_bin)
    with val_synth_jsonl.open("w", encoding="utf-8") as sf:
        for r in synth_records:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2) Train buckets (classroom-free balanced 8-source curriculum into train_v8_curriculum_zh.bin)
    source_specs: list[tuple[str, float, list[Path], bool]] = [
        ("zh_knowledge", 0.30, [root / "data/taiji_corpus_v7_1/zh_knowledge_train.jsonl"], False),
        ("dialogue_clean", 0.25, [root / "data/simple_zh/dialogue_extended_clean.jsonl"], False),
        ("simple_zh_shared", 0.18, [root / "data/simple_zh/shared_core.jsonl"], False),
        ("synthetic_cognitive", 0.08, [], False),
        ("zh_code", 0.06, [root / "data/taiji_corpus_v7_1/zh_code_train.jsonl"], False),
        ("en_clean", 0.06, [root / "data/clean_ultrafineweb/en_v2/train.jsonl"], False),
        (
            "curriculum_v2",
            0.05,
            [root / "data/curriculum_v2/train.jsonl", root / "data/curriculum_v2/classics.jsonl"],
            False,
        ),
        ("authored_core_zh", 0.02, [root / "data/taiji_corpus_v7/authored_core_zh.jsonl"], True),
    ]

    train_rng = np.random.default_rng(seed)

    def _make_stream(tag: str, paths: list[Path], allow_cycle: bool) -> Iterator[str]:
        if tag == "synthetic_cognitive":
            k = 0
            while True:
                _, doc = generate_synthetic_cognitive_doc(train_rng, k)
                k += 1
                if _digest16(doc) not in val_digests:
                    yield doc
        while True:
            yielded_any = False
            for doc in _iter_jsonl_texts(paths):
                if _digest16(doc) in val_digests:
                    continue
                yielded_any = True
                yield doc
            if not allow_cycle or not yielded_any:
                break

    streams: dict[str, Iterator[str]] = {
        tag: _make_stream(tag, paths, cyc) for tag, _, paths, cyc in source_specs
    }
    quotas: dict[str, int] = {
        tag: int(round(target_tokens * weight)) for tag, weight, _, _ in source_specs
    }
    written_by_source: dict[str, int] = {tag: 0 for tag, _, _, _ in source_specs}
    docs_by_source: dict[str, int] = {tag: 0 for tag, _, _, _ in source_specs}
    exhausted: set[str] = set()

    total_written = 0
    chunk_tokens: list[int] = []
    flush_thresh = 2_000_000

    with train_bin.open("wb") as bf:
        active_tags = [tag for tag, _, _, _ in source_specs]
        while total_written < target_tokens and active_tags:
            progressed = False
            next_active: list[str] = []
            for tag in active_tags:
                if total_written >= target_tokens:
                    break
                if tag in exhausted or written_by_source[tag] >= quotas[tag]:
                    continue
                # Fill ~4096 tokens per turn per active bucket for dense uniform interleaving
                turn_toks = 0
                turn_limit = 4096
                while turn_toks < turn_limit and written_by_source[tag] < quotas[tag]:
                    try:
                        doc = next(streams[tag])
                    except StopIteration:
                        exhausted.add(tag)
                        break
                    enc = _encode_doc_tokens(doc)
                    rem = target_tokens - total_written
                    if len(enc) > rem:
                        enc = enc[:rem]
                    chunk_tokens.extend(enc)
                    written_by_source[tag] += len(enc)
                    docs_by_source[tag] += 1
                    total_written += len(enc)
                    turn_toks += len(enc)
                    progressed = True
                    if len(chunk_tokens) >= flush_thresh:
                        np.asarray(chunk_tokens, dtype=np.uint16).tofile(bf)
                        chunk_tokens.clear()
                    if total_written >= target_tokens:
                        break
                if tag not in exhausted and written_by_source[tag] < quotas[tag]:
                    next_active.append(tag)
            active_tags = next_active
            if not progressed:
                # Top up remainder with zh_knowledge or synthetic if any source finished early
                for fallback_tag in ("zh_knowledge", "synthetic_cognitive"):
                    if fallback_tag not in exhausted and total_written < target_tokens:
                        quotas[fallback_tag] += target_tokens - total_written
                        active_tags.append(fallback_tag)
                        break
        if chunk_tokens:
            np.asarray(chunk_tokens, dtype=np.uint16).tofile(bf)
            chunk_tokens.clear()

    meta = {
        "schema": "taiji-v8-curriculum-zh-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_synth_jsonl": str(val_synth_jsonl),
        "train_tokens": total_written,
        "val_tokens": int(val_arr.shape[0]),
        "train_quotas": quotas,
        "train_written_tokens": written_by_source,
        "train_docs": docs_by_source,
        "val_written_tokens": val_source_tokens,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack v8 curriculum & cognitive drill binaries")
    parser.add_argument("--out-dir", type=Path, default=Path("data/v8_curriculum"))
    parser.add_argument("--target-tokens", type=int, default=120_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=202612061)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    meta = build_v8_curriculum_bins(
        root=root,
        out_dir=args.out_dir,
        target_tokens=int(args.target_tokens),
        val_tokens=int(args.val_tokens),
        seed=int(args.seed),
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
