"""Build the Taiji V8 Route A distilled curriculum & 70/30 mixed binary corpus.

Drop-in path: ``E:\\Seed\\scripts\\training\\build_v8_route_a_distill_bin.py``

Design goals (aligned with DESIGN-TAIJI-V8 & R31 discipline):
- Never mutates ``data/colab_l4_bundle_v9_clean/`` or active pure-from-scratch runs.
- Preserves ``val_v9_curriculum_zh.bin`` as the unified pure-CE evaluation ruler.
- Targets the 4 diagnosed V8 capability gaps:
    1. ``arith_logic``: programmatically verified step-by-step arithmetic & logic (0% hallucination).
    2. ``long_copy_recall``: variable-distance verbatim copy, KV binding & supersede drills
       (feeds both byte LM and cross_event / EvidenceMemory paths).
    3. ``qa_follow``: open-source LLM distilled Chinese QA/instruction JSONL (supports ``text``,
       ``content``, and ``messages`` chat schemas; strips external persona & teacher-script noise).
    4. ``clean_code``: anti-repetition filtered code JSONL to fill the 49M-token ``zh_code_reasoning``
       gap in ``v9_clean`` (rejects consecutive duplicate lines & high n-gram repetition).
- Enforces full ``v9_clean`` invariants: exact dedup, 120-char normalized prefix near-dedup,
  val-bin overlap decontamination, 8 eval-prompt decontamination, valid UTF-8, doc-boundary EOS=256.
- Includes ``--export-teacher-prompts`` to generate ready-to-run batch prompt specs for local/cloud
  Apache-2.0 teachers (e.g. Qwen3.5-4B / Qwen3-4B / Qwen3.6-35B-A3B).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.training.build_v8_curriculum_zh_bin import EOS_BYTE
    from scripts.training.build_v9_curriculum_zh_bin import (
        _EXTERNAL_PERSONA_PATTERNS,
        _HTML_NOISE_PATTERNS,
        _TEACHER_COLON_RE,
        EVAL_PROMPT_MARKERS,
    )
except ImportError:  # Standalone fallback (exact mirror of v9_clean v2 constants)
    EOS_BYTE = 256
    EVAL_PROMPT_MARKERS = (
        "秋天到了，院子里的枫叶",
        "北京是中国的首都，位于",
        "问：太阳为什么从东边升起？\n答：",
        "计算：12 + 25 = ",
        "如果外面正在下大雨，出门时应该带",
        "小明今年8岁，小红今年10岁，小刚今年12岁。请问小明今年几岁？答：",
        "The quick brown fox jumps over",
        "def add(a, b):\n    return ",
    )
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
    _HTML_NOISE_PATTERNS = (
        'rel="nofollow"',
        "rel=”nofollow”",
        "rel='nofollow'",
        "href=",
        "</a>",
        "<div",
        "<span",
    )
    _TEACHER_COLON_RE = re.compile(r"(?:老师|教师|讲师)\s*[:：]")

SCHEMA_VERSION = "taiji-v8-route-a-mix-v1"
DEFAULT_MAX_CHARS = 6000
DEFAULT_NEAR_DUP_PREFIX = 120

_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def normalize_for_dedup(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip()).lower()


def prefix_digest64(text: str, prefix_chars: int = DEFAULT_NEAR_DUP_PREFIX) -> int | None:
    norm = normalize_for_dedup(text)
    if len(norm) < prefix_chars:
        return None
    return _digest64(norm[:prefix_chars].encode("utf-8"))


def encode_doc_uint16(text: str) -> np.ndarray:
    raw = text.encode("utf-8")
    arr = np.empty(len(raw) + 1, dtype=np.uint16)
    arr[:-1] = np.frombuffer(raw, dtype=np.uint8)
    arr[-1] = EOS_BYTE
    return arr


def is_repetitive_code(
    text: str,
    max_consecutive_dup: int = 2,
    max_dup_line_ratio: float = 0.25,
) -> bool:
    """Reject code samples with degenerate line repetition or loop-collapse artifacts."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    consec = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1] and len(lines[i]) >= 4:
            consec += 1
            if consec > max_consecutive_dup:
                return True
        else:
            consec = 1
    substantive = [ln for ln in lines if len(ln) >= 6]
    if len(substantive) >= 6:
        counts = Counter(substantive)
        dup_lines = sum(c - 1 for c in counts.values() if c > 1)
        if dup_lines / len(substantive) > max_dup_line_ratio:
            return True
    return False


def check_clean_doc(
    text: str,
    *,
    bucket: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str | None:
    """Return rejection reason string, or None if the document passes all quality gates."""
    if not text or not text.strip():
        return "empty"
    if "\ufffd" in text:
        return "replacement_char"
    if _CTRL_CHAR_RE.search(text):
        return "control_char"
    if len(text) > max_chars:
        return "too_long"
    for marker in EVAL_PROMPT_MARKERS:
        if marker in text:
            return "eval_prompt_leak"
    for pat in _EXTERNAL_PERSONA_PATTERNS:
        if pat in text:
            return "external_persona"
    for pat in _HTML_NOISE_PATTERNS:
        if pat in text:
            return "html_noise"
    if _TEACHER_COLON_RE.search(text):
        return "teacher_script"
    if bucket == "clean_code" and is_repetitive_code(text):
        return "code_repetition"
    return None


def iter_bin_docs(bin_path: Path, chunk_tokens: int = 4_000_000) -> Iterator[np.ndarray]:
    """Stream complete uint16 documents (each ending with EOS_BYTE=256) from a .bin file."""
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(mm)
    carry = np.empty(0, dtype=np.uint16)
    pos = 0
    while pos < n:
        end = min(pos + chunk_tokens, n)
        chunk = np.asarray(mm[pos:end], dtype=np.uint16)
        pos = end
        buf = np.concatenate([carry, chunk]) if len(carry) > 0 else chunk
        eos_positions = np.flatnonzero(buf == EOS_BYTE)
        start = 0
        for eos_idx in eos_positions:
            doc = buf[start : eos_idx + 1]
            if len(doc) > 1:
                yield doc
            start = eos_idx + 1
        carry = buf[start:]


def load_val_dedup_sets(
    val_bin: Path,
    near_dup_prefix: int = DEFAULT_NEAR_DUP_PREFIX,
) -> tuple[set[int], set[int]]:
    """Build exact & 120-char normalized prefix hash sets from val_v9_curriculum_zh.bin."""
    exact: set[int] = set()
    prefix: set[int] = set()
    if not val_bin.exists():
        return exact, prefix
    for doc in iter_bin_docs(val_bin):
        raw = doc[:-1].astype(np.uint8).tobytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        norm = normalize_for_dedup(text)
        exact.add(_digest64(norm.encode("utf-8")))
        pd = prefix_digest64(text, near_dup_prefix)
        if pd is not None:
            prefix.add(pd)
    return exact, prefix


# ------------------------------------------------------------------------------
# Built-in Ground-Truth Drill Generators (Zero Hallucination)
# ------------------------------------------------------------------------------

_NAMES = (
    "陈宇",
    "林岚",
    "周明",
    "许诺",
    "沈清",
    "陆远",
    "苏禾",
    "顾安",
    "唐宁",
    "韩川",
    "程雪",
    "宋哲",
    "何嘉",
    "罗然",
    "高远",
    "梁辰",
    "谢知",
    "潘岳",
    "董航",
    "袁静",
    "邓峰",
    "曹颖",
    "彭博",
    "曾琪",
)
_ITEMS = (
    ("笔记本", "本"),
    ("钢笔", "支"),
    ("苹果", "个"),
    ("矿泉水", "瓶"),
    ("电池", "节"),
    ("光盘", "张"),
    ("零件", "个"),
    ("书籍", "册"),
    ("文件夹", "个"),
    ("快递箱", "件"),
    ("样本管", "支"),
    ("芯片", "颗"),
)
_CITIES = (
    "杭州",
    "成都",
    "西安",
    "南京",
    "武汉",
    "青岛",
    "厦门",
    "苏州",
    "长沙",
    "重庆",
    "合肥",
    "大连",
    "宁波",
    "昆明",
    "济南",
    "福州",
)
_FILLER_SENTENCES = (
    "上午九点仓库完成了例行盘点，所有货架标签均已按编号核对完毕。",
    "实验记录本上保留了上周的温度曲线，波动区间控制在合理范围内。",
    "会议纪要整理后同步发给了研发与测试两组，方便后续排期衔接。",
    "系统日志显示夜间批处理任务运行平稳，没有出现超时或丢包告警。",
    "图书馆新到了一批计算机与数学参考书，已按索书号上架归档。",
    "工程团队在例会中回顾了接口变更清单，确认旧版协议继续兼容两周。",
    "气象台预报明后两天以多云为主，早晚温差略大，外出注意增减衣物。",
    "质检员抽查了三组出厂样品，各项指标均达到既定验收规范。",
)


def generate_arith_logic_doc(rng: random.Random) -> str:
    """Generate a 100% programmatically verified step-by-step arithmetic or logic doc."""
    kind = rng.choice(("add_sub_steps", "mul_steps", "paren_expr", "word_problem", "linear_eq"))

    if kind == "add_sub_steps":
        a = rng.randint(15, 980)
        b = rng.randint(13, 950)
        if a == 12 and b == 25:
            b = 29
        if rng.random() < 0.55:
            tens_a, ones_a = (a // 10) * 10, a % 10
            tens_b, ones_b = (b // 10) * 10, b % 10
            ans = a + b
            return (
                f"题目：请分步计算 {a} + {b}。\n"
                f"解答：\n"
                f"1. 将两个数拆分为整十部分与个位：{a} = {tens_a} + {ones_a}，{b} = {tens_b} + {ones_b}。\n"
                f"2. 整十部分相加：{tens_a} + {tens_b} = {tens_a + tens_b}。\n"
                f"3. 个位相加：{ones_a} + {ones_b} = {ones_a + ones_b}。\n"
                f"4. 合并结果：{tens_a + tens_b} + {ones_a + ones_b} = {ans}。\n"
                f"结论：{a} + {b} = {ans}。"
            )
        big, small = max(a, b) + rng.randint(10, 200), min(a, b)
        ans = big - small
        tens_s, ones_s = (small // 10) * 10, small % 10
        return (
            f"题目：请分步计算 {big} - {small}。\n"
            f"解答：\n"
            f"1. 先减去整十部分 {tens_s}：{big} - {tens_s} = {big - tens_s}。\n"
            f"2. 再减去个位 {ones_s}：{big - tens_s} - {ones_s} = {ans}。\n"
            f"3. 验算：{ans} + {small} = {ans + small}，与被减数一致。\n"
            f"结论：{big} - {small} = {ans}。"
        )

    if kind == "mul_steps":
        a = rng.randint(12, 98)
        b = rng.randint(3, 29)
        t_a, o_a = (a // 10) * 10, a % 10
        p1, p2 = t_a * b, o_a * b
        ans = a * b
        return (
            f"题目：计算 {a} × {b} 并写出过程。\n"
            f"解答：\n"
            f"1. 拆分乘数：{a} = {t_a} + {o_a}。\n"
            f"2. 分别相乘：{t_a} × {b} = {p1}，{o_a} × {b} = {p2}。\n"
            f"3. 求和：{p1} + {p2} = {ans}。\n"
            f"结论：{a} × {b} = {ans}。"
        )

    if kind == "paren_expr":
        a = rng.randint(5, 45)
        b = rng.randint(4, 35)
        c = rng.randint(2, 12)
        d = rng.randint(3, 60)
        inner = a + b
        prod = inner * c
        ans = prod - d
        return (
            f"题目：按运算优先级计算 ({a} + {b}) × {c} - {d}。\n"
            f"解答：\n"
            f"1. 先算括号内：{a} + {b} = {inner}。\n"
            f"2. 再算乘法：{inner} × {c} = {prod}。\n"
            f"3. 最后算减法：{prod} - {d} = {ans}。\n"
            f"结论：原式结果为 {ans}。"
        )

    if kind == "word_problem":
        name = rng.choice(_NAMES)
        item, unit = rng.choice(_ITEMS)
        price = rng.randint(3, 45)
        qty1 = rng.randint(2, 15)
        qty2 = rng.randint(1, 10)
        discount = rng.randint(2, min(20, price * qty1 - 1))
        total_qty = qty1 + qty2
        gross = total_qty * price
        net = gross - discount
        return (
            f"题目：{name}上午买了 {qty1} {unit}{item}，下午又买了 {qty2} {unit}同款{item}。"
            f"每{unit}{item}单价 {price} 元，结账时优惠减免了 {discount} 元。请问实际支付了多少元？\n"
            f"解答：\n"
            f"1. 总数量：{qty1} + {qty2} = {total_qty} {unit}。\n"
            f"2. 优惠前总价：{total_qty} × {price} = {gross} 元。\n"
            f"3. 扣除优惠：{gross} - {discount} = {net} 元。\n"
            f"结论：{name}实际支付了 {net} 元。"
        )

    x = rng.randint(2, 35)
    a = rng.randint(2, 12)
    b = rng.randint(3, 80)
    c = a * x + b
    return (
        f"题目：解一元一次方程 {a}x + {b} = {c}。\n"
        f"解答：\n"
        f"1. 移项：{a}x = {c} - {b} = {c - b}。\n"
        f"2. 两边同除以 {a}：x = {c - b} ÷ {a} = {x}。\n"
        f"3. 代入检验：{a} × {x} + {b} = {a * x + b}，方程成立。\n"
        f"结论：x = {x}。"
    )


def generate_long_copy_recall_doc(rng: random.Random) -> str:
    """Generate variable-distance verbatim copy, KV binding, and state-supersede drills."""
    mode = rng.choice(("kv_recall", "supersede_update", "verbatim_code_copy"))
    n_fillers = rng.randint(3, 12)
    fillers = "\n".join(rng.choices(_FILLER_SENTENCES, k=n_fillers))

    if mode == "kv_recall":
        k = rng.randint(3, 6)
        people = rng.sample(_NAMES, k)
        cities = rng.sample(_CITIES, k)
        codes = [
            f"ID-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}"
            for _ in range(k)
        ]
        records = "\n".join(
            f"- 成员：{p}；驻地：{c}；工单号：{code}"
            for p, c, code in zip(people, cities, codes, strict=True)
        )
        idx = rng.randrange(k)
        ask_field = rng.choice(("驻地", "工单号"))
        ans = cities[idx] if ask_field == "驻地" else codes[idx]
        return (
            f"背景记录：\n{records}\n\n"
            f"日常日志：\n{fillers}\n\n"
            f"问：根据上面的背景记录，{people[idx]}的{ask_field}是什么？请精确复述。\n"
            f"答：{ans}"
        )

    if mode == "supersede_update":
        name = rng.choice(_NAMES)
        item, unit = rng.choice(_ITEMS)
        old_city, new_city = rng.sample(_CITIES, 2)
        old_val = rng.randint(10, 90)
        new_val = rng.randint(100, 290)
        return (
            f"初始通告：{name}原定将 {old_val} {unit}{item}发往{old_city}。\n"
            f"{fillers}\n"
            f"变更通知：因计划调整，上述安排已作废，最新方案为将 {new_val} {unit}{item}发往{new_city}。\n"
            f"问：按最新方案，{name}最终发往哪个城市，数量是多少？\n"
            f"答：最终发往{new_city}，数量是 {new_val} {unit}。"
        )

    token_str = "".join(rng.choices("abcdefghijkmnpqrstuvwxyz23456789", k=rng.randint(10, 18)))
    tag = f"CFG_{rng.randint(100, 999)}"
    return (
        f"校验说明：本次任务的唯一签名标签为 `{tag}`，校验串为 `{token_str}`。\n"
        f"{fillers}\n"
        f"问：请原样逐字抄写上文中的签名标签和校验串。\n"
        f"答：签名标签为 `{tag}`，校验串为 `{token_str}`。"
    )


# ------------------------------------------------------------------------------
# External LLM JSONL Loader (supports text / content / messages)
# ------------------------------------------------------------------------------


def extract_text_from_row(row: dict[str, Any]) -> str:
    for key in ("text", "content"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        parts: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"问：{content}")
            elif role == "assistant":
                parts.append(f"答：{content}")
            elif role == "system":
                continue
            else:
                parts.append(content)
        if parts:
            return "\n".join(parts)
    if "prompt" in row and "response" in row:
        p = str(row["prompt"]).strip()
        r = str(row["response"]).strip()
        if p and r:
            return f"问：{p}\n答：{r}"
    return ""


def iter_jsonl_texts(
    paths: list[Path],
    *,
    exclude_source_substrings: tuple[str, ...] = ("SFT-Agent-2609",),
    skip_prose_kind: bool = False,
) -> Iterator[str]:
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    if skip_prose_kind and str(row.get("kind", "")).lower() == "prose":
                        continue
                    src = str(row.get("source", ""))
                    if exclude_source_substrings and any(
                        sub in src for sub in exclude_source_substrings
                    ):
                        continue
                    txt = extract_text_from_row(row)
                    if txt and "<function " not in txt and "<think>" not in txt:
                        yield txt


# ------------------------------------------------------------------------------
# Export Ready-to-Run Teacher Prompt Specs (for Qwen3.5-4B / Qwen3-4B / etc.)
# ------------------------------------------------------------------------------

TEACHER_PROMPT_SPECS = {
    "qa_follow": {
        "target_file": "qa_follow.jsonl",
        "recommended_teachers": ["Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B", "Qwen/Qwen3.6-35B-A3B"],
        "system_prompt": (
            "你是一个严谨、简洁的中文知识与指令问答教材编写者。"
            "请直接输出高质量的中文单轮或多轮问答，严格遵守用户给定的格式约束（如要点数量、字数、JSON/列表结构）。"
            "禁止提及任何模型名称或“作为人工智能助手”等套话，禁止出现“老师：/学生：”课堂剧本格式。"
        ),
        "seed_topics": [
            "日常科学常识与因果解释（简洁准确，2-4句话）",
            "严格格式遵循任务（例如：用恰好3条要点总结、改写句子、提取关键词）",
            "中文语义辨析、成语用法与病句修改",
            "生活实用决策与分步骤操作指南",
            "基于给定短文的阅读理解与事实抽取（只依据原文回答，不编造）",
        ],
    },
    "clean_code": {
        "target_file": "clean_code.jsonl",
        "recommended_teachers": ["Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B", "Qwen/Qwen3-Coder-Next"],
        "system_prompt": (
            "你是一个资深软件工程师。请编写清晰、地道、可直接运行的 Python / JavaScript / SQL / Bash "
            "短函数与算法讲解（每次 15-80 行代码 + 简明中文注释与测试用例）。"
            "严禁无意义的重复行、占位符省略或死循环代码；避免编写 `def add(a, b): return a + b` 这类过于简单的示例。"
        ),
        "seed_topics": [
            "Python 数据结构与算法（排序、二分、动态规划、图遍历、滑动窗口）",
            "实用文本/JSON/CSV/日志处理与正则解析脚本",
            "常见 Bug 定位与修复对比（给出错误代码、原因分析、修复后代码）",
            "SQL 聚合、窗口函数与多表连接查询示例",
            "轻量级面向对象设计与单元测试编写",
        ],
    },
}


def export_teacher_prompts(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "route_a_teacher_prompts.json"
    out_path.write_text(
        json.dumps(TEACHER_PROMPT_SPECS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


# ------------------------------------------------------------------------------
# Main 70/30 Route A Mixer
# ------------------------------------------------------------------------------


def build_route_a_mix(
    *,
    v9_train_bin: Path,
    v9_val_bin: Path,
    out_dir: Path,
    target_tokens: int = 200_000_000,
    route_a_ratio: float = 0.30,
    qa_jsonl: list[Path] | None = None,
    code_jsonl: list[Path] | None = None,
    seed: int = 20261216,
    max_chars: int = DEFAULT_MAX_CHARS,
    near_dup_prefix: int = DEFAULT_NEAR_DUP_PREFIX,
) -> dict[str, Any]:
    """Build a mixed uint16 train bin (default 70% v9_clean + 30% Route A curriculum)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_train_bin = out_dir / "train_v8_route_a_mix.bin"
    out_meta = out_dir / "route_a_mix_meta.json"

    rng = random.Random(seed)
    val_exact, val_prefix = load_val_dedup_sets(v9_val_bin, near_dup_prefix)
    seen_exact: set[int] = set(val_exact)
    seen_prefix: set[int] = set(val_prefix)

    route_a_target = int(round(target_tokens * route_a_ratio))
    real_target = target_tokens - route_a_target

    qa_iter = iter_jsonl_texts(qa_jsonl or [], skip_prose_kind=True)
    code_iter = iter_jsonl_texts(code_jsonl or [])
    has_qa = bool(qa_jsonl and any(p.exists() for p in qa_jsonl))
    has_code = bool(code_jsonl and any(p.exists() for p in code_jsonl))

    bucket_weights: dict[str, float] = {"arith_logic": 0.20, "long_copy_recall": 0.20}
    if has_qa:
        bucket_weights["qa_follow"] = 0.25
    if has_code:
        bucket_weights["clean_code"] = 0.35
    w_sum = sum(bucket_weights.values())
    bucket_weights = {k: v / w_sum for k, v in bucket_weights.items()}
    bucket_targets = {k: int(round(route_a_target * w)) for k, w in bucket_weights.items()}
    bucket_written: Counter[str] = Counter()
    bucket_docs: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    exhausted: set[str] = set()

    def next_route_a_doc() -> tuple[str, np.ndarray] | None:
        active = [
            b
            for b in bucket_weights
            if b not in exhausted and bucket_written[b] < bucket_targets[b]
        ]
        if not active:
            active = [b for b in ("arith_logic", "long_copy_recall") if b not in exhausted]
        if not active:
            return None
        b = max(
            active,
            key=lambda k: (bucket_targets[k] - bucket_written[k]) / max(1, bucket_targets[k]),
        )
        max_tries = 2000 if b in ("arith_logic", "long_copy_recall") else None
        tries = 0
        while max_tries is None or tries < max_tries:
            tries += 1
            if b == "arith_logic":
                text = generate_arith_logic_doc(rng)
            elif b == "long_copy_recall":
                text = generate_long_copy_recall_doc(rng)
            elif b == "qa_follow":
                text = next(qa_iter, None)  # type: ignore[assignment]
                if text is None:
                    exhausted.add(b)
                    return next_route_a_doc()
            elif b == "clean_code":
                text = next(code_iter, None)  # type: ignore[assignment]
                if text is None:
                    exhausted.add(b)
                    return next_route_a_doc()
            else:
                return None

            reason = check_clean_doc(text, bucket=b, max_chars=max_chars)
            if reason is not None:
                rejected[f"{b}:{reason}"] += 1
                continue
            norm = normalize_for_dedup(text)
            ed = _digest64(norm.encode("utf-8"))
            if ed in seen_exact:
                rejected[f"{b}:exact_or_val_dup"] += 1
                continue
            pd = prefix_digest64(text, near_dup_prefix)
            if pd is not None and pd in seen_prefix:
                rejected[f"{b}:near_or_val_dup"] += 1
                continue
            seen_exact.add(ed)
            if pd is not None:
                seen_prefix.add(pd)
            return b, encode_doc_uint16(text)
        exhausted.add(b)
        return next_route_a_doc()

    real_iter = iter_bin_docs(v9_train_bin)
    real_written = 0
    real_docs = 0
    route_a_written = 0
    total_written = 0

    with out_train_bin.open("wb") as fout:
        while total_written < target_tokens:
            need_route_a = route_a_written < route_a_target and (
                real_written >= real_target
                or (route_a_written / max(1, total_written)) < route_a_ratio
            )
            if need_route_a:
                res = next_route_a_doc()
                if res is None:
                    route_a_target = route_a_written
                    continue
                b, arr = res
                if total_written + len(arr) > target_tokens and total_written > 0:
                    break
                fout.write(arr.tobytes())
                n_tok = len(arr)
                bucket_written[b] += n_tok
                bucket_docs[b] += 1
                route_a_written += n_tok
                total_written += n_tok
            else:
                doc = next(real_iter, None)
                if doc is None:
                    break
                if total_written + len(doc) > target_tokens and total_written > 0:
                    break
                fout.write(doc.tobytes())
                n_tok = len(doc)
                real_written += n_tok
                real_docs += 1
                total_written += n_tok

    meta: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).isoformat(),
        "eos_byte": EOS_BYTE,
        "v9_train_bin": str(v9_train_bin),
        "v9_val_bin": str(v9_val_bin),
        "out_train_bin": str(out_train_bin),
        "target_tokens": target_tokens,
        "total_written_tokens": total_written,
        "route_a_ratio_target": route_a_ratio,
        "route_a_ratio_actual": round(route_a_written / max(1, total_written), 6),
        "real_written_tokens": real_written,
        "real_docs": real_docs,
        "route_a_written_tokens": route_a_written,
        "route_a_bucket_weights": bucket_weights,
        "route_a_bucket_written_tokens": dict(bucket_written),
        "route_a_bucket_docs": dict(bucket_docs),
        "route_a_exhausted_buckets": sorted(exhausted),
        "route_a_rejected_counts": dict(rejected),
        "val_dedup_exact_count": len(val_exact),
        "val_dedup_prefix_count": len(val_prefix),
        "seed": seed,
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Taiji V8 Route A distilled curriculum mix.")
    parser.add_argument(
        "--v9-train-bin",
        type=Path,
        default=Path("data/colab_l4_bundle_v9_clean/train_v9_curriculum_zh.bin"),
    )
    parser.add_argument(
        "--v9-val-bin",
        type=Path,
        default=Path("data/colab_l4_bundle_v9_clean/val_v9_curriculum_zh.bin"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/v8_route_a_mix"))
    parser.add_argument("--target-tokens", type=int, default=200_000_000)
    parser.add_argument("--route-a-ratio", type=float, default=0.30)
    parser.add_argument("--llm-qa-jsonl", type=Path, nargs="*", default=[])
    parser.add_argument("--llm-code-jsonl", type=Path, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument(
        "--export-teacher-prompts",
        action="store_true",
        help="Export ready-to-run teacher prompt specs to --out-dir and exit.",
    )
    args = parser.parse_args()

    if args.export_teacher_prompts:
        p = export_teacher_prompts(args.out_dir)
        print(f"Exported teacher prompt specs to: {p}")
        return

    meta = build_route_a_mix(
        v9_train_bin=args.v9_train_bin,
        v9_val_bin=args.v9_val_bin,
        out_dir=args.out_dir,
        target_tokens=args.target_tokens,
        route_a_ratio=args.route_a_ratio,
        qa_jsonl=args.llm_qa_jsonl,
        code_jsonl=args.llm_code_jsonl,
        seed=args.seed,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
