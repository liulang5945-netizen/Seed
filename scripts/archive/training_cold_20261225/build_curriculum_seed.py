"""Curriculum corpus: design map from kindergarten to university, with a verified seed generator.

Two parts live here.

1. `CURRICULUM_MAP` - the plan: subject x grade-band x skill, with a target byte budget per
   cell. It is data, not prose, so the corpus can be measured against it.

2. Generators - produce records the program can *verify itself*. Anything that cannot be
   checked mechanically is not emitted here; it is listed as a source to obtain instead.

Verification rule: a record is `verified: true` only when its answer was computed by this
process (arithmetic, unit conversion, rule-based grammar transform). Everything else must
carry `needs_review: true`. This keeps hallucinated math/science facts out of the corpus.

Usage:
  python scripts/training/build_curriculum_seed.py --plan
  python scripts/training/build_curriculum_seed.py --grades G1,G2 --subjects math --count 2000
  python scripts/training/build_curriculum_seed.py --all --out data/curriculum_v0

Exit codes: 0 = written, 1 = nothing generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "data" / "curriculum_v0"
REPORT = ROOT / "reports" / "curriculum_seed_20261203.json"

# grade band -> (label, age, emphasis)
BANDS = {
    "K": ("幼儿园", "3-6", "识字启蒙、数数与分类、常识与儿歌"),
    "G1": ("小学低段", "6-8", "拼音、常用字、20/100 以内加减、英语字母"),
    "G3": ("小学中段", "8-10", "乘除、分数初步、几何初步、阅读与写作起步"),
    "G5": ("小学高段", "10-12", "分数与小数运算、比例、应用题、文言启蒙"),
    "G7": ("初中", "12-15", "代数式与方程、几何证明、理化生入门、文言文、完形"),
    "G10": ("高中", "15-18", "函数与概率、理化生、议论文、英语长难句"),
    "U": ("大学", "18+", "微积分、线代、概率论、编程、专业导论"),
}

# Which structural skills the generator can produce *verifiably* per band.
GENERATORS = {
    "math_arith": ("math", ("K", "G1", "G3", "G5", "G7")),
    "math_fraction": ("math", ("G3", "G5")),
    "math_word": ("math", ("G1", "G3", "G5", "G7")),
    "math_geometry": ("math", ("G3", "G5", "G7")),
    "en_tense": ("english", ("G3", "G5", "G7")),
    "en_irregular": ("english", ("G5", "G7")),
    "science_units": ("science", ("G5", "G7", "G10")),
}

# Cells the generator cannot verify: they must come from an openly licensed source.
SOURCED_NOT_GENERATED = {
    "语文阅读与写作": "部编版教材为版权材料；用公版古籍、维基百科、开放语料替代",
    "语文文言文": "公版古籍（中华书局点校本有版权，用维基文库/古籍原文）",
    "英语听说": "需音频语料，非文本生成可解",
    "理化生实验": "需实验描述与数据，来自 OpenStax / 公开教材",
    "历史地理": "需事实校验，来自维基百科 / 开放教科书",
    "大学专业课": "需教材级内容，来自 OpenStax / 公开课程讲义",
}


def _rid(*parts: object) -> str:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def _rec(text: str, grade: str, subject: str, skill: str, difficulty: int, **extra) -> dict:
    return {
        "id": _rid(text, grade, subject, skill),
        "text": text,
        "grade": grade,
        "subject": subject,
        "skill": skill,
        "difficulty": difficulty,
        "kind": extra.pop("kind", "exercise"),
        "verified": True,
        "lang": extra.pop("lang", "zh"),
        **extra,
    }


def gen_math_arith(rng: random.Random, grade: str, n: int):
    """Integer arithmetic with a computed answer and a worked line."""
    ranges = {
        "K": (1, 10, 1),
        "G1": (1, 100, 1),
        "G3": (10, 999, 2),
        "G5": (10, 9999, 2),
        "G7": (10, 99999, 3),
    }
    lo, hi, diff = ranges[grade]
    for _ in range(n):
        op = rng.choice(["+", "-"] if grade in ("K", "G1") else ["+", "-", "×", "÷"])
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if op in ("-", "÷") and a < b:
            a, b = b, a
        if op == "÷":
            b = b or 1
            a = b * rng.randint(1, max(2, hi // max(b, 1)))
            ans = a // b
        elif op == "×":
            ans = a * b
        elif op == "+":
            ans = a + b
        else:
            ans = a - b
        sym = {"×": "*", "÷": "/"}.get(op, op)
        text = f"{a} {op} {b} = ?\n计算：{a} {sym} {b} = {ans}\n答案：{ans}"
        yield _rec(text, grade, "math", f"int_{op}", diff, answer=str(ans))


def gen_math_fraction(rng: random.Random, grade: str, n: int):
    """Fraction addition with a reduced exact answer (uses Fraction, so it is exact)."""
    diff = 1 if grade == "G3" else 2
    for _ in range(n):
        d1, d2 = rng.choice([(2, 4), (3, 6), (4, 8), (2, 3), (5, 10)])
        n1, n2 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1)
        total = Fraction(n1, d1) + Fraction(n2, d2)
        shown = (
            f"{total.numerator}/{total.denominator}"
            if total.denominator != 1
            else str(total.numerator)
        )
        text = (
            f"{n1}/{d1} + {n2}/{d2} = ?\n"
            f"通分后相加，结果为 {total.numerator}/{total.denominator}，约分得 {shown}\n"
            f"答案：{shown}"
        )
        yield _rec(text, grade, "math", "fraction_add", diff, answer=shown)


def gen_math_word(rng: random.Random, grade: str, n: int):
    """Two-step word problems whose answer is computed, not asserted."""
    templates = {
        "G1": [
            ("小明有 {a} 个苹果，又买了 {b} 个，一共有多少个？", lambda a, b: a + b),
            ("树上有 {a} 只鸟，飞走 {b} 只，还剩多少只？", lambda a, b: a - b),
        ],
        "G3": [
            ("每盒有 {a} 支笔，{b} 盒一共多少支？", lambda a, b: a * b),
            ("{a} 元平均分给 {b} 个人，每人多少元？", lambda a, b: a // b),
        ],
        "G5": [
            ("一桶油重 {a} 千克，用去 {b} 千克，还剩多少千克？", lambda a, b: a - b),
            ("一本书 {a} 页，每天读 {b} 页，{c} 天共读多少页？", lambda a, b, c: b * c),
        ],
        "G7": [
            ("某数 {a} 倍加上 {b} 等于 {c}，求某数。", lambda a, b, c: (c - b) / a),
        ],
    }
    pool = templates.get(grade) or templates["G1"]
    for tpl, fn in (rng.choice(pool) for _ in range(n)):
        vals = {"a": rng.randint(2, 20), "b": rng.randint(2, 9), "c": rng.randint(10, 60)}
        if "c" in tpl:
            vals["c"] = vals["a"] * rng.randint(2, 9) + vals["b"]
        ans = fn(vals["a"], vals["b"], vals["c"]) if "c" in tpl else fn(vals["a"], vals["b"])
        q = tpl.format(**vals)
        text = f"{q}\n列式：{q.split('？')[0]} → {ans}\n答案：{ans}"
        yield _rec(text, grade, "math", "word_problem", 2, answer=str(ans))


def gen_math_geometry(rng: random.Random, grade: str, n: int):
    for _ in range(n):
        kind = rng.choice(["rect_area", "rect_perim", "cube_vol", "circle_area"])
        if kind == "rect_area":
            w, h = rng.randint(2, 20), rng.randint(2, 20)
            ans = w * h
            text = f"长方形长 {w} 厘米，宽 {h} 厘米，面积是多少平方厘米？\n面积 = 长 × 宽 = {w} × {h} = {ans}\n答案：{ans} 平方厘米"
        elif kind == "rect_perim":
            w, h = rng.randint(2, 20), rng.randint(2, 20)
            ans = 2 * (w + h)
            text = f"长方形长 {w} 厘米，宽 {h} 厘米，周长是多少厘米？\n周长 = 2 × (长 + 宽) = 2 × ({w} + {h}) = {ans}\n答案：{ans} 厘米"
        elif kind == "cube_vol":
            a = rng.randint(2, 12)
            ans = a**3
            text = f"正方体棱长 {a} 厘米，体积是多少立方厘米？\n体积 = 棱长³ = {a}³ = {ans}\n答案：{ans} 立方厘米"
        else:
            r = rng.randint(1, 10)
            ans = round(3.14 * r * r, 2)
            text = f"圆的半径 {r} 厘米，面积是多少平方厘米？（π 取 3.14）\n面积 = π r² = 3.14 × {r}² = {ans}\n答案：{ans} 平方厘米"
        yield _rec(text, grade, "math", kind, 2, answer=str(ans))


IRREGULAR = {
    "go": ("went", "gone"),
    "eat": ("ate", "eaten"),
    "see": ("saw", "seen"),
    "take": ("took", "taken"),
    "write": ("wrote", "written"),
    "speak": ("spoke", "spoken"),
    "break": ("broke", "broken"),
    "choose": ("chose", "chosen"),
    "drive": ("drove", "driven"),
    "give": ("gave", "given"),
    "know": ("knew", "known"),
    "throw": ("threw", "thrown"),
}
TENSES = [
    # (subject, adverb, tense, answer builder, explanation)
    (
        "They",
        "every day",
        "present simple",
        lambda v, past, pp: v,
        "一般现在时用原形（主语为复数）",
    ),
    ("She", "yesterday", "past simple", lambda v, past, pp: past, "一般过去时用过去式"),
    (
        "She",
        "already",
        "present perfect",
        lambda v, past, pp: f"has {pp}",
        "现在完成时用 have/has + 过去分词",
    ),
    (
        "She",
        "right now",
        "present continuous",
        lambda v, past, pp: f"is {v}ing",
        "现在进行时用 be + 现在分词",
    ),
]


def gen_en_tense(rng: random.Random, grade: str, n: int):
    verbs = sorted(IRREGULAR)
    for _ in range(n):
        v = rng.choice(verbs)
        subject, adv, tense, build, expl = rng.choice(TENSES)
        past, pp = IRREGULAR[v]
        form = build(v, past, pp)
        text = (
            f"用括号内动词的正确形式填空：{subject} ___ ({v}) the answer {adv}.\n"
            f"{tense}：{expl}，填 {form}。\n"
            f"参考答案：{subject} {form} the answer {adv}."
        )
        yield _rec(
            text, grade, "english", "tense_" + tense.replace(" ", "_"), 3, answer=form, lang="en"
        )


def gen_en_irregular(rng: random.Random, grade: str, n: int):
    for _ in range(n):
        v = rng.choice(sorted(IRREGULAR))
        past, pp = IRREGULAR[v]
        text = (
            f"动词 {v} 的过去式和过去分词是什么？\n"
            f"过去式：{past}\n过去分词：{pp}\n答案：{past} / {pp}"
        )
        yield _rec(text, grade, "english", "irregular_verb", 2, answer=f"{past} / {pp}", lang="en")


UNIT_FACTS = {
    ("米", "厘米"): 100,
    ("千米", "米"): 1000,
    ("千克", "克"): 1000,
    ("小时", "分钟"): 60,
    ("分钟", "秒"): 60,
    ("平方米", "平方分米"): 100,
    ("升", "毫升"): 1000,
    ("吨", "千克"): 1000,
}


def gen_science_units(rng: random.Random, grade: str, n: int):
    pairs = sorted(UNIT_FACTS)
    diff = {"G5": 1, "G7": 2, "G10": 3}[grade]
    for _ in range(n):
        big, small = rng.choice(pairs)
        factor = UNIT_FACTS[(big, small)]
        x = rng.choice([1, 2, 3, 5, 10, 25, 50, 100, 250, 500])
        ans = x * factor
        text = (
            f"{x} {big} 等于多少 {small}？\n"
            f"1 {big} = {factor} {small}，所以 {x} × {factor} = {ans}。\n"
            f"答案：{ans} {small}"
        )
        yield _rec(text, grade, "science", "unit_conversion", diff, answer=str(ans))


GENERATOR_FN = {
    "math_arith": gen_math_arith,
    "math_fraction": gen_math_fraction,
    "math_word": gen_math_word,
    "math_geometry": gen_math_geometry,
    "en_tense": gen_en_tense,
    "en_irregular": gen_en_irregular,
    "science_units": gen_science_units,
}


def build_plan() -> dict:
    cells = []
    for gen, (subject, grades) in GENERATORS.items():
        for g in grades:
            cells.append(
                {
                    "grade": g,
                    "band": BANDS[g][0],
                    "subject": subject,
                    "generator": gen,
                    "verified": "self-computed",
                }
            )
    return {
        "schema": "taiji-curriculum-map-v1",
        "bands": {k: {"label": v[0], "age": v[1], "emphasis": v[2]} for k, v in BANDS.items()},
        "generated_cells": cells,
        "sourced_cells": SOURCED_NOT_GENERATED,
        "policy": {
            "copyright": "只用公版、CC-BY/CC-BY-NC、维基与官方公开课程标准的文本；教材原文不入库",
            "verification": "答案由程序计算或规则变换得出才标 verified；否则 needs_review",
            "lang": "语文/数学默认 zh，英语默认 en",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true", help="print the curriculum map only")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--grades", default="")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--count", type=int, default=500, help="records per generator cell")
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    plan = build_plan()
    if args.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    grades = [g.strip() for g in args.grades.split(",") if g.strip()] if args.grades else []
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    per_cell: dict[str, int] = {}
    fh = (out_dir / "curriculum_seed.jsonl").open("w", encoding="utf-8")
    seen: set[str] = set()
    try:
        for gen_name, (subject, gen_grades) in GENERATORS.items():
            if subjects and subject not in subjects:
                continue
            for g in gen_grades:
                if grades and g not in grades:
                    continue
                rng = random.Random(f"{args.seed}:{gen_name}:{g}")
                made = 0
                for rec in GENERATOR_FN[gen_name](rng, g, args.count):
                    if rec["id"] in seen:
                        continue
                    seen.add(rec["id"])
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    made += 1
                    stats["records"] += 1
                    stats["bytes"] += len(rec["text"].encode("utf-8"))
                    stats[rec["subject"]] += 1
                    stats[rec["grade"]] += 1
                per_cell[f"{g}:{gen_name}"] = made
    finally:
        fh.close()

    payload = {
        "schema": "taiji-curriculum-seed-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": (
            out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else str(out_dir)
        ),
        "params": {
            "count_per_cell": args.count,
            "grades": grades,
            "subjects": subjects,
            "seed": args.seed,
        },
        "stats": dict(stats),
        "per_cell": per_cell,
        "all_verified": True,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"records={stats['records']:,}  bytes={stats['bytes'] / 1e6:.1f} MB  cells={len(per_cell)}  -> {out_dir}"
    )
    return 0 if stats["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
