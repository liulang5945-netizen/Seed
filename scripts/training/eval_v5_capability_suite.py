"""Reusable 4-pillar capability evaluation suite for `TaijiEventGraphV5` checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from taiji.event_graph_v5 import TaijiEventGraphV5, V5EventGroup

DEFAULT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("zh_narrative", "秋天到了，院子里的枫叶"),
    ("zh_fact", "北京是中国的首都，位于"),
    ("zh_qa", "问：太阳为什么从东边升起？\n答："),
    ("zh_math", "计算：12 + 25 = "),
    ("zh_commonsense", "如果外面正在下大雨，出门时应该带"),
    ("zh_incontext_mem", "小明今年8岁，小红今年10岁，小刚今年12岁。请问小明今年几岁？答："),
    ("en_prose", "The quick brown fox jumps over"),
    ("py_code", "def add(a, b):\n    return "),
)

DOMAIN_PROBES: dict[str, str] = {
    "modern_zh": (
        "人工智能技术正在深刻改变人们的生活与工作方式。近年来，深度学习模型在自然语言处理、"
        "计算机视觉和科学计算等领域取得了突破性进展。然而，如何让系统在持续交互中保持长期"
        "记忆并具备可靠的因果推理能力，仍然是当前研究面临的核心挑战。"
    ),
    "qa_dialogue": (
        "问：为什么冬天呼出的气会变成白雾？\n"
        "答：因为人呼出的气体温暖且含有大量水蒸气，遇到冬天寒冷的空气后迅速放热液化，"
        "凝结成无数微小的液态小水滴，看上去就像白色的雾气。\n"
        "问：那夏天为什么看不到白雾？\n答：因为夏天气温较高，呼出的水蒸气不容易达到露点而液化。"
    ),
    "math_logic": (
        "题目：小明有15个苹果，给了小红4个，又买了7个，现在小明一共有多少个苹果？\n"
        "解答：先算给完剩下的数量：15 - 4 = 11个。再加上新买的：11 + 7 = 18个。"
        "答：小明现在一共有18个苹果。"
    ),
    "python_code": (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    "english": (
        "The rapid progress of modern computing has transformed scientific research across "
        "physics, biology, and engineering. Reliable systems must combine fast perception "
        "with structured memory and careful verification before taking irreversible actions."
    ),
    "classical_zh": (
        "子曰：学而时习之，不亦说乎？有朋自远方来，不亦乐乎？"
        "人不知而不愠，不亦君子乎？温故而知新，可以为师矣。学而不思则罔，思而不学则殆。"
    ),
}


@torch.no_grad()
def _eval_memmap_bpb(
    model: TaijiEventGraphV5, data: np.memmap, *, n_batches: int, batch_size: int, seq_len: int
) -> tuple[float, float]:
    stride = max(1, (len(data) - seq_len - 1) // max(1, n_batches * batch_size))
    tot = 0.0
    cnt = 0
    for b in range(n_batches):
        starts = [
            ((b * batch_size + i) * stride) % (len(data) - seq_len - 1) for i in range(batch_size)
        ]
        xb = torch.from_numpy(
            np.stack([data[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
        )
        logits = model.forward_stage1_byte_lm(xb[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        tot += float(loss.item())
        cnt += 1
    ce = tot / max(1, cnt)
    return ce, ce / math.log(2.0)


@torch.no_grad()
def _generate_aligned(
    model: TaijiEventGraphV5,
    prompt: str,
    *,
    max_new_bytes: int = 96,
    temp: float = 0.0,
    top_p: float = 0.9,
) -> tuple[str, float, float]:
    p_bytes = list(prompt.encode("utf-8"))
    if not p_bytes:
        return "", 1.0, 0.0
    p_sz = model.cfg.patch_size
    d = model.cfg.d_model
    zero_v = torch.zeros(d, device=model.device, dtype=model.lambdas.dtype)
    zero_drv = torch.zeros(model.cfg.p_drives, device=model.device, dtype=model.lambdas.dtype)

    all_bytes = list(p_bytes)
    st = model.init_state()
    logits: torch.Tensor | None = None
    for idx, b in enumerate(p_bytes):
        logits, st.expr_state = model.decode_next_byte_logits(st, b, zero_v)
        if (idx + 1) % p_sz == 0:
            u_all = model.text_organ.encode_patches(
                torch.tensor(all_bytes[: idx + 1], device=model.device, dtype=torch.long),
                patch_size=p_sz,
            )
            st = model.op_event_jump(
                st,
                u_n=u_all[-1],
                goal_n=zero_v,
                action_n=zero_v,
                time_emb=zero_v,
                source_emb=zero_v,
                drives=zero_drv,
            )

    gen_bytes: list[int] = []
    torch.manual_seed(42)
    for _ in range(max_new_bytes):
        assert logits is not None
        byte_logits = logits[:256]
        if temp <= 0.0:
            nxt = int(torch.argmax(byte_logits).item())
        else:
            probs = F.softmax(byte_logits / temp, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=0)
            keep = (cum - sorted_p) <= top_p
            filtered = sorted_p * keep.float()
            filtered = filtered / filtered.sum().clamp(min=1e-9)
            pick = int(torch.multinomial(filtered, 1).item())
            nxt = int(sorted_i[pick].item())
        gen_bytes.append(nxt)
        all_bytes.append(nxt)
        cur_idx = len(all_bytes) - 1
        logits, st.expr_state = model.decode_next_byte_logits(st, nxt, zero_v)
        if (cur_idx + 1) % p_sz == 0:
            u_all = model.text_organ.encode_patches(
                torch.tensor(all_bytes, device=model.device, dtype=torch.long), patch_size=p_sz
            )
            st = model.op_event_jump(
                st,
                u_n=u_all[-1],
                goal_n=zero_v,
                action_n=zero_v,
                time_emb=zero_v,
                source_emb=zero_v,
                drives=zero_drv,
            )

    decoded = bytes(gen_bytes).decode("utf-8", errors="replace")
    bad = decoded.count("\ufffd")
    utf8_ok = max(0.0, 1.0 - float(bad) / float(max(1, len(decoded))))
    chars = list(decoded)
    trigrams = [tuple(chars[i : i + 3]) for i in range(max(0, len(chars) - 2))]
    dist3 = float(len(set(trigrams))) / float(max(1, len(trigrams)))
    return decoded, utf8_ok, dist3


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    val_v7_path: Path | None = None,
    val_v8_path: Path | None = None,
    threads: int = 12,
) -> dict[str, Any]:
    """Run full 4-pillar capability scorecard on a Taiji v5 checkpoint."""
    if threads > 0:
        torch.set_num_threads(threads)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TaijiEventGraphV5.from_capsule(ck["capsule"], device="cpu")
    model.eval()
    report: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "opt_step": int(ck.get("opt_step", 0)),
        "params": int(model.count_parameters()),
        "units": [cast(V5EventGroup, g).u_g for g in model.groups],
        "n_evidence_heads": len(model.K_heads),
        "n_residual_groups": len(model.residual_groups),
    }

    # Pillar 1: Language val sets + context lengths
    val_scores: dict[str, Any] = {}
    anchor_data: np.memmap | None = None
    if val_v7_path is not None and val_v7_path.is_file():
        v7 = np.memmap(val_v7_path, dtype=np.uint16, mode="r")
        ce, bpb = _eval_memmap_bpb(model, v7, n_batches=8, batch_size=8, seq_len=512)
        val_scores["val_v7_8x8x512"] = {"ce": round(ce, 4), "bpb": round(bpb, 4)}
        anchor_data = v7
    if val_v8_path is not None and val_v8_path.is_file():
        v8 = np.memmap(val_v8_path, dtype=np.uint16, mode="r")
        ce, bpb = _eval_memmap_bpb(model, v8, n_batches=16, batch_size=8, seq_len=512)
        val_scores["val_v8_16x8x512"] = {"ce": round(ce, 4), "bpb": round(bpb, 4)}
        if anchor_data is None:
            anchor_data = v8
    if anchor_data is not None:
        ctx_bpb: dict[str, float] = {}
        for sl in (128, 256, 512):
            _, bpb = _eval_memmap_bpb(model, anchor_data, n_batches=4, batch_size=4, seq_len=sl)
            ctx_bpb[f"seq_{sl}"] = round(bpb, 4)
        val_scores["context_bpb"] = ctx_bpb
    report["language_val"] = val_scores

    # Pillar 2: In-context copy gain + domain-stratified BPB
    span_b = list("态极事件神经图是一个持续运行的多尺度状态空间模型。".encode())
    filler_b = list("今天天气晴朗微风吹过树梢街道上人来人往非常热闹。".encode())
    copy_results: dict[str, float] = {}
    for n_fill in (0, 1, 2):
        seq = span_b + (filler_b * n_fill) + span_b
        xb = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        logits = model.forward_stage1_byte_lm(xb[:, :-1])[0]
        losses = F.cross_entropy(logits, xb[0, 1:], reduction="none") / math.log(2.0)
        span_len = len(span_b)
        b1 = float(losses[: span_len - 1].mean())
        b2 = float(losses[-span_len:].mean())
        gap = len(seq) - span_len
        copy_results[f"gap_{gap}_gain_bpb"] = round(b1 - b2, 4)
    report["in_context_copy"] = copy_results

    dom_bpb: dict[str, float] = {}
    for name, txt in DOMAIN_PROBES.items():
        xb = torch.tensor(list(txt.encode("utf-8")), dtype=torch.long).unsqueeze(0)
        logits = model.forward_stage1_byte_lm(xb[:, :-1])[0]
        bpb = float(F.cross_entropy(logits, xb[0, 1:]).item()) / math.log(2.0)
        dom_bpb[name] = round(bpb, 4)
    report["domain_bpb"] = dom_bpb

    # Pillar 3: Subsystems (ablation, rates, evidence discrimination, world pred)
    sub: dict[str, Any] = {}
    rates = []
    for gi, gm in enumerate(model.groups):
        grp = cast(V5EventGroup, gm)
        gh, gz, ga = grp.rates()
        rates.append(
            {
                "group": gi,
                "u_g": grp.u_g,
                "mean_gh": round(float(gh.mean()), 4),
                "mean_gz": round(float(gz.mean()), 4),
                "mean_ga": round(float(ga.mean()), 4),
            }
        )
    sub["group_rates"] = rates

    ua = model.text_organ.encode_bytes(
        torch.tensor(list("北京是中国的首都，拥有悠久的历史文化。".encode()), dtype=torch.long)
    )
    ub = model.text_organ.encode_bytes(
        torch.tensor(list("上海是中国最大的经济中心与港口城市。".encode()), dtype=torch.long)
    )
    uc = model.text_organ.encode_bytes(
        torch.tensor(list(b"def binary_search(nums, target): return -1"), dtype=torch.long)
    )
    st = model.init_state()
    st, _ = model.op_evidence_edit(st, action="add", record_id="a", raw_vec=ua)
    st, _ = model.op_evidence_edit(st, action="add", record_id="b", raw_vec=ub)
    st, _ = model.op_evidence_edit(st, action="add", record_id="c", raw_vec=uc)
    ra = model.read_evidence(st, ua)
    rb = model.read_evidence(st, ub)
    rc = model.read_evidence(st, uc)
    ka, _, _ = model.encode_record(ua)
    kc, _, _ = model.encode_record(uc)
    cos_aa = float(F.cosine_similarity(ra.unsqueeze(0), ua.unsqueeze(0)).item())
    cos_ab = float(F.cosine_similarity(ra.unsqueeze(0), ub.unsqueeze(0)).item())
    cos_bb = float(F.cosine_similarity(rb.unsqueeze(0), ub.unsqueeze(0)).item())
    cos_ba = float(F.cosine_similarity(rb.unsqueeze(0), ua.unsqueeze(0)).item())
    cos_ac_tgt = float(F.cosine_similarity(ra.unsqueeze(0), uc.unsqueeze(0)).item())
    cos_cc = float(F.cosine_similarity(rc.unsqueeze(0), uc.unsqueeze(0)).item())
    cos_ca = float(F.cosine_similarity(rc.unsqueeze(0), ua.unsqueeze(0)).item())
    margin = 0.5 * ((cos_aa - cos_ab) + (cos_bb - cos_ba))
    cross_topic_margin = 0.5 * ((cos_aa - cos_ac_tgt) + (cos_cc - cos_ca))
    readout_cos_ac = float(F.cosine_similarity(ra.unsqueeze(0), rc.unsqueeze(0)).item())
    key_cos_ac = float(F.cosine_similarity(ka[0].unsqueeze(0), kc[0].unsqueeze(0)).item())
    sub["evidence_retrieval"] = {
        "cos_aa": round(cos_aa, 4),
        "cos_ab": round(cos_ab, 4),
        "cos_bb": round(cos_bb, 4),
        "cos_ba": round(cos_ba, 4),
        "discrimination_margin": round(margin, 4),
        "cross_topic_margin": round(cross_topic_margin, 4),
        "readout_cos_ac": round(readout_cos_ac, 4),
        "key_cos_ac": round(key_cos_ac, 4),
        "mem_readout_norm": round(float(model.mem_readout_proj.weight.norm().item()), 4),
        "work_readout_norm": round(float(model.work_readout_proj.weight.norm().item()), 4),
    }

    if anchor_data is not None:
        s0 = torch.from_numpy(anchor_data[0:128].astype(np.int64))
        s1 = torch.from_numpy(anchor_data[128:256].astype(np.int64))
        u0, u1 = model.text_organ.encode_bytes(s0), model.text_organ.encode_bytes(s1)
        st_w = model.init_state()
        ze = torch.zeros(model.cfg.d_model)
        st_w = model.op_event_jump(
            st_w,
            u_n=u0,
            goal_n=ze,
            action_n=ze,
            time_emb=ze,
            source_emb=ze,
            drives=torch.zeros(model.cfg.p_drives),
        )
        wp = model.predict_world(st_w, u0, ze, 0.5)
        sub["world_pred"] = {
            "cos_next": round(
                float(F.cosine_similarity(wp["u_next_mean"].unsqueeze(0), u1.unsqueeze(0)).item()),
                4,
            ),
            "mse_next": round(float(F.mse_loss(wp["u_next_mean"], u1).item()), 5),
            "mse_copy_u0": round(float(F.mse_loss(u0, u1).item()), 5),
        }
    report["subsystems"] = sub

    # Pillar 4: Autoregressive generation samples
    gens: dict[str, dict[str, Any]] = {"greedy": {}, "sample_0.7": {}}
    for tag, p in DEFAULT_PROMPTS:
        tg, ug, dg = _generate_aligned(model, p, max_new_bytes=96, temp=0.0)
        ts, us, ds = _generate_aligned(model, p, max_new_bytes=96, temp=0.7, top_p=0.9)
        gens["greedy"][tag] = {"utf8": round(ug, 2), "dist3": round(dg, 2), "out": tg}
        gens["sample_0.7"][tag] = {"utf8": round(us, 2), "dist3": round(ds, 2), "out": ts}
    report["generation"] = gens
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Taiji v5 checkpoint capability scorecard"
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--val-v7", type=Path, default=Path("data/colab_l4_bundle/val_v7_1_clean.bin")
    )
    parser.add_argument(
        "--val-v8", type=Path, default=Path("data/v8_curriculum/val_v8_curriculum_zh.bin")
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    res = evaluate_checkpoint(
        args.ckpt,
        val_v7_path=args.val_v7,
        val_v8_path=args.val_v8,
        threads=int(args.threads),
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
