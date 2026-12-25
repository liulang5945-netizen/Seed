"""Manual grade review of the category-traversed corpus (2026-12-03).

Reviewing all 1,361 titles by hand changed the conclusion: the problem is not mislabelling,
it is **selection**. The category traversal pulled in things that must never reach a
children's curriculum:

  * profanity and slurs (汉语 category: 屄 / 屌 / 牛屄 / 傻屄 / Ching chong ...)
  * age-inappropriate medicine (生物学: 勃起 / 宫颈柱状上皮异位 / 胎糞 / 生物武器)
  * political controversy (中国历史/文学: 六四內部日記 / 醜陋的中國人 / 娼妓史)
  * unrelated fiction and games (植物: 须弥 (原神) / 碧奇魂 / 愚者之夜)
  * advanced technical material (算术: IEEE 754 / 循环冗余校验 / 达夫设备)

So this file does two things: it records a per-title verdict (`APPROVED`, with a corrected
grade) and rejects everything else. Only `APPROVED` titles survive into the curriculum.

Usage:
  python scripts/training/review_curriculum_grades.py --dry-run
  python scripts/training/review_curriculum_grades.py --write

Exit codes: 0 = written or dry-run ok, 1 = input missing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "curriculum_v1" / "curriculum_sources.jsonl"
REVIEW = ROOT / "data" / "curriculum_v1" / "grade_review_20261203.json"
REPORT = ROOT / "reports" / "curriculum_grade_review_20261203.json"

# Hand-reviewed: title -> corrected grade. Every entry was checked against its own text.
APPROVED: dict[str, str] = {
    # --- 数学：小学可用的概念 ---
    "算术": "G3",
    "十进制": "G3",
    "二进制": "G5",
    "平方根": "G5",
    "分數": "G3",
    "负数": "G5",
    "正數": "G5",
    "倍數": "G3",
    "最大公因數": "G5",
    "最小公倍數": "G5",
    "竖式": "G1",
    "算盘": "G3",
    "平方": "G3",
    "倒数": "G5",
    "合数": "G5",
    "除以零": "G5",
    "进位": "G1",
    "乘法表": "G1",
    "阿拉伯数字": "G1",
    "整数": "G1",
    "自然数": "G1",
    "有理数": "G5",
    "实数": "G5",
    "绝对值": "G5",
    "比例": "G5",
    "比": "G5",
    "余数": "G3",
    "因數": "G5",
    "單位分數": "G5",
    "最简分数": "G5",
    "平方数": "G3",
    "立方數": "G5",
    "数": "G1",
    "數表": "G3",
    "珠算": "G5",
    "筹算": "G5",
    "鸡兔同笼": "G3",
    "形状": "K",
    "距离": "G3",
    "直线": "G3",
    "角": "G3",
    "一次方程": "G7",
    "方程": "G7",
    "因式分解": "G7",
    "配方方法": "G7",
    "配方法": "G7",
    "韦达定理": "G7",
    "数列": "G7",
    "不等式": "G7",
    "变量": "G7",
    "變數": "G7",
    "计数": "G1",
    "計數": "G1",
    "量 (数学)": "G3",
    # --- 几何 ---
    "几何学": "G5",
    "多边形": "G5",
    "四邊形": "G3",
    "正多边形": "G5",
    "五边形": "G5",
    "六边形": "G5",
    "七边形": "G5",
    "八边形": "G5",
    "十边形": "G5",
    "十二边形": "G5",
    "九邊形": "G5",
    "凸多边形": "G5",
    "凹多边形": "G5",
    "正三角形": "G3",
    "不等邊三角形": "G3",
    "角平分線": "G5",
    "垂直平分線": "G5",
    "平行公設": "G7",
    "祖暅原理": "G7",
    "出入相补": "G5",
    "圆内接四边形": "G7",
    "折線": "G3",
    "水平與垂直": "K",
    "中心 (几何)": "G5",
    "直径": "G5",
    "圆弧": "G5",
    "内角和外角": "G5",
    "展开图": "G5",
    "展開圖": "G5",
    "法线": "G7",
    "角平分線定理": "G7",
    # --- 动物 ---
    "北極熊": "G1",
    "蜘蛛": "G1",
    "蜻蜓": "G1",
    "蚯蚓": "G1",
    "瓢蟲": "G1",
    "蚕": "G1",
    "節肢動物": "G5",
    "哺乳": "G3",
    "野生动物": "G1",
    "無脊椎動物": "G5",
    "外溫動物": "G5",
    "內溫動物": "G5",
    "恆溫性": "G5",
    "體溫調節": "G5",
    "五毒": "G3",
    "毒液": "G5",
    "真猛獁象": "G3",
    "加拿大馬鹿": "G3",
    "歐洲水蛙": "G3",
    "無尾目": "G5",
    "雙頭動物": "G3",
    "尿": "G5",
    "汗液": "G5",
    "動物相": "G7",
    # --- 植物 ---
    "花": "K",
    "葉": "K",
    "樹幹": "G1",
    "樹皮": "G1",
    "種子": "G3",
    "洋蔥": "K",
    "胡蘿蔔": "K",
    "豆类": "G3",
    "灌木": "G1",
    "常绿植物": "G3",
    "水生植物": "G3",
    "種子植物": "G5",
    "裸子植物": "G7",
    "被子植物": "G7",
    "嫁接": "G5",
    "植物繁殖": "G5",
    "孢子体": "G7",
    "配子體": "G7",
    "營養繁殖": "G5",
    "塊莖與塊根": "G3",
    "根茎": "G3",
    "鳞茎": "G3",
    "球莖": "G3",
    "芽": "G1",
    "雄蕊": "G5",
    "花葯": "G7",
    "卷须": "G5",
    "藤本植物": "G3",
    "生活型": "G7",
    # --- 汉字 ---
    "汉字": "G3",
    "繁体字": "G5",
    "笔画": "G1",
    "部首": "G1",
    "偏旁": "G1",
    "筆順": "G1",
    "错别字": "G3",
    "正体字": "G5",
    "六書": "G5",
    "常用漢字": "G5",
    "異體字": "G7",
    "通假字": "G7",
    "汉字数字": "G3",
    "文言文": "G5",
    "康熙字典": "G7",
    "文字学": "G7",
    "漢字部件": "G5",
    # --- 汉语 ---
    "汉语": "G3",
    "汉语量词": "G3",
    "汉语语法": "G7",
    "合成词": "G5",
    "主謂短語": "G7",
    "述補短語": "G7",
    "述賓短語": "G7",
    "偏正短語": "G7",
    "漢語音節結構": "G7",
    "声母": "G3",
    "四聲": "G3",
    "兒化": "G3",
    "平仄": "G7",
    "君子": "G5",
    "现代汉语常用词表": "G7",
    # --- 河流与水系 ---
    "河流": "G3",
    "运河": "G3",
    "支流": "G3",
    "急流": "G3",
    "溪": "G1",
    "溪流": "G1",
    "幹流": "G5",
    "河床": "G3",
    "流域": "G3",
    "水系": "G3",
    "河階": "G7",
    "河流作用": "G7",
    "填海": "G5",
    "水田": "G1",
    "鹹潮": "G7",
    "河岸带": "G7",
    "馬更些河": "G5",
    "哥倫比亞河": "G5",
    "比奥比奥河": "G5",
    "立霧溪": "G5",
    "秀姑巒溪": "G5",
    "洛阿河": "G5",
    "船閘": "G5",
    "溯源侵蚀": "G7",
    # --- 地球科学 ---
    "自然": "G1",
    "灌溉": "G5",
    "赤道": "G3",
    "闪电": "G3",
    "峡湾": "G7",
    "自然环境": "G3",
    "极昼": "G3",
    "极夜": "G3",
    "对流层": "G7",
    "地球公转": "G5",
    "寶石": "G5",
    "地质学": "G7",
    "硬水": "G5",
    "海平面": "G7",
    "洞穴": "G3",
    "压强": "G5",
    "山崩": "G5",
    "花粉": "G3",
    "礦物": "G5",
    "温室效应": "G5",
    "沙漠化": "G7",
    "全球变暖": "G7",
    "地貌学": "G7",
    "沙漠": "G1",
    "土壤": "G5",
    # --- 生物学（基础人体与生命现象） ---
    "生物学": "G5",
    "生态学": "G7",
    "解剖学": "G7",
    "血型": "G5",
    "单细胞生物": "G5",
    "动脉": "G5",
    "指甲": "G1",
    "體溫": "G3",
    "噴嚏": "G1",
    "吞嚥": "G3",
    "排泄作用": "G5",
    "老化": "G7",
    "傷口癒合": "G5",
    "本能行为": "G7",
    "生物钟": "G5",
    "雌性": "G5",
    "雄性": "G5",
    "关节": "G3",
    "生理学": "G7",
    "標本": "G5",
    # --- 中国地理 ---
    "中国地理": "G5",
    "湄公河": "G3",
    "黄海": "G3",
    "塔克拉玛干沙漠": "G3",
    "毛乌素沙漠": "G5",
    "北京时间": "G3",
    "中国南方与北方": "G5",
    "中国的自然环境": "G5",
    "中国海岸线": "G5",
    "秦岭—淮河线": "G7",
    "中國時區": "G5",
    # --- 历史（仅通识，不含争议） ---
    "中国朝代": "G5",
    "汉茂陵": "G5",
    "昭宣之治": "G7",
    "史官": "G7",
    "史書 (東亞)": "G7",
    # --- 文学（仅神话与寓言） ---
    "中国神话": "G5",
    "牛郎织女": "G1",
    "嫦娥奔月": "G1",
    "盘古": "K",
    "神农": "G3",
    "愚公移山": "G3",
    "中国寓言": "G3",
    "孝經": "G7",
    "左传": "G7",
    "章回小說": "G7",
    "话本": "G7",
    "五羊传说": "G3",
    "鲧禹治水": "G3",
    "天女散花": "G3",
    "对偶": "G5",
}

# Rejection reasons, checked in order; a title matching none gets `not_selected`.
BLOCK_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("profanity", ("屄", "屌", "草泥马", "Ching chong", "傻")),
    (
        "adult_or_medical_detail",
        (
            "勃起",
            "宫颈",
            "胎糞",
            "肛门",
            "性傾向",
            "妓",
            "性交易",
            "生殉",
            "同性戀",
            "祭",
            "生殖",
            "精子",
            "月經",
            "避孕",
        ),
    ),
    (
        "political_controversy",
        (
            "六四",
            "日記",
            "共產",
            "中共",
            "冷戰",
            "疆域",
            "國恥",
            "民族",
            "政治",
            "抗戰",
            "統治",
            "崩潰",
            "醜陋",
            "法統",
            "征服王朝",
            "流寇",
            "叛",
        ),
    ),
    (
        "fiction_or_entertainment",
        (
            "原神",
            "魂",
            "王國",
            "之夜",
            "第二種人",
            "小小乔",
            "電視",
            "節目",
            "歌曲",
            "動畫",
            "小說",
            "影",
            "劇",
            "遊戲",
            "英雄",
            "多星",
            "電影",
            "漫畫",
            "八岐大蛇",
            "洛神",
            "天女",
            "女神",
            "權現",
            "怪物",
            "水怪",
            "未確認",
        ),
    ),
    (
        "advanced_technical",
        (
            "IEEE",
            "浮點",
            "浮点",
            "補數",
            "二補數",
            "循環冗餘",
            "校驗",
            "移位器",
            "寄存器",
            "運算單元",
            "微積分",
            "拓撲",
            "流形",
            "希爾伯特",
            "群論",
            "多胞形",
            "多面體",
            "面體",
            "邊形",
            "鑲嵌",
            "偏方面體",
            "截角",
            "複合",
            "擬陣",
            "函數",
            "函式",
            "三角函數",
            "對數",
            "微分",
            "積分",
            "矩陣",
            "向量",
            "數論",
            "密碼",
        ),
    ),
]


def classify(title: str) -> str:
    for reason, words in BLOCK_PATTERNS:
        if any(w in title for w in words):
            return reason
    return "not_selected"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    if not SRC.is_file():
        print(f"missing {SRC}", file=sys.stderr)
        return 1

    records = [json.loads(line) for line in SRC.open(encoding="utf-8")]
    stats: Counter = Counter()
    reviewed: dict[str, dict] = {}
    kept: list[dict] = []
    for rec in records:
        title = rec.get("title", "")
        if rec.get("provenance") != "sourced_public" or rec.get("lang") != "zh":
            stats["passthrough_non_zh_or_curated"] += 1
            kept.append(rec)
            continue
        verdict = APPROVED.get(title)
        if verdict:
            rec["grade"] = verdict
            rec["grade_original"] = rec.get("grade_original") or rec.get("grade")
            rec["grade_source"] = "manual_review"
            rec["difficulty"] = {"K": 1, "G1": 1, "G3": 2, "G5": 3, "G7": 4}[verdict]
            reviewed[title] = {
                "verdict": "approved",
                "grade": verdict,
                "subject": rec.get("subject"),
            }
            kept.append(rec)
            stats["approved"] += 1
            stats[f"approved:{verdict}"] += 1
            continue
        reason = classify(title)
        reviewed[title] = {"verdict": "rejected", "reason": reason, "subject": rec.get("subject")}
        stats["rejected"] += 1
        stats[f"reason:{reason}"] += 1

    if args.write and not args.dry_run:
        with SRC.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        REVIEW.write_text(json.dumps(reviewed, ensure_ascii=False, indent=1), encoding="utf-8")

    payload = {
        "schema": "taiji-curriculum-grade-review-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reviewed_titles": stats["approved"] + stats["rejected"],
        "stats": dict(stats),
        "policy": "manual whitelist only; category traversal provides candidates, humans decide",
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(stats), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
