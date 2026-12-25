"""Reusable 4-pillar capability evaluation suite for `TaijiEventGraphV8` checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.eval_v5_capability_suite import DEFAULT_PROMPTS, DOMAIN_PROBES
from taiji.v8 import TaijiEventGraphV8


@torch.no_grad()
def _eval_memmap_bpb_v8(
    model: TaijiEventGraphV8, data: np.memmap, *, n_batches: int, batch_size: int, seq_len: int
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
def _generate_aligned_v8(
    model: TaijiEventGraphV8,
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
    dt = model.cognitive.lambdas.dtype
    zero_v = torch.zeros(d, device=model.device, dtype=dt)
    zero_drv = torch.zeros(model.cfg.p_drives, device=model.device, dtype=dt)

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

    out_bytes: list[int] = []
    for _ in range(max_new_bytes):
        assert logits is not None
        l_valid = logits[:256].float()
        if temp <= 0.0:
            nxt = int(torch.argmax(l_valid).item())
        else:
            probs = F.softmax(l_valid / temp, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=0)
            keep = cum - sorted_p < top_p
            keep[0] = True
            filt = sorted_p * keep.to(sorted_p.dtype)
            filt = filt / filt.sum()
            nxt = int(sorted_idx[int(torch.multinomial(filt, 1).item())].item())
        if nxt == 256:
            break
        out_bytes.append(nxt)
        all_bytes.append(nxt)
        logits, st.expr_state = model.decode_next_byte_logits(st, nxt, zero_v)
        if len(all_bytes) % p_sz == 0:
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

    raw_b = bytes(out_bytes)
    text = raw_b.decode("utf-8", errors="replace")
    valid_ratio = 1.0 - (text.count("\ufffd") / max(1, len(text))) if text else 1.0
    chars = list(text)
    if len(chars) >= 3:
        trigrams = [tuple(chars[i : i + 3]) for i in range(len(chars) - 2)]
        dist3 = len(set(trigrams)) / max(1, len(trigrams))
    else:
        dist3 = 1.0
    return text, valid_ratio, dist3


@torch.no_grad()
def evaluate_v8_checkpoint(
    ckpt_path: Path,
    *,
    val_v7_path: Path | None = None,
    val_v9_path: Path | None = None,
    threads: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if threads > 0:
        torch.set_num_threads(threads)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TaijiEventGraphV8.from_capsule(ck["capsule"], device="cpu")
    model.eval()
    topo = model.topology_summary()
    report: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "opt_step": int(ck.get("opt_step", 0)),
        "topology": topo,
    }

    # Pillar 1: Val BPB
    lang_val: dict[str, Any] = {}
    val_bins: dict[str, str] = {}
    anchor_data: np.memmap | None = None
    if val_v7_path is not None and val_v7_path.is_file():
        v7 = np.memmap(val_v7_path, dtype=np.uint16, mode="r")
        anchor_data = v7
        val_bins["val_v7_8x8x512"] = str(val_v7_path)
        ce, bpb = _eval_memmap_bpb_v8(model, v7, n_batches=8, batch_size=8, seq_len=512)
        lang_val["val_v7_8x8x512"] = {"ce": round(ce, 4), "bpb": round(bpb, 4)}
    if val_v9_path is not None and val_v9_path.is_file():
        v9 = np.memmap(val_v9_path, dtype=np.uint16, mode="r")
        anchor_data = v9
        val_bins["val_v9_16x8x512"] = str(val_v9_path)
        ce, bpb = _eval_memmap_bpb_v8(model, v9, n_batches=16, batch_size=8, seq_len=512)
        lang_val["val_v9_16x8x512"] = {"ce": round(ce, 4), "bpb": round(bpb, 4)}
    if anchor_data is not None:
        ctx_bpb: dict[str, float] = {}
        for seq_l in (128, 256, 512):
            _, bpb = _eval_memmap_bpb_v8(
                model, anchor_data, n_batches=6, batch_size=8, seq_len=seq_l
            )
            ctx_bpb[f"seq_{seq_l}"] = round(bpb, 4)
        lang_val["context_bpb"] = ctx_bpb
    report["language_val"] = lang_val
    report["val_bins"] = val_bins

    # Pillar 2: In-context copy gain
    chunk = (
        "今天下午我们共同测试太极神经网络的长期记忆能力与精确逐字复制功能。"
        "关键编号是TJ-428，请准确记住这段重要描述并继续保持专注。"
    ).encode()
    copy_gains: dict[str, float] = {}
    for gap_bytes in (75, 147, 219):
        pad = ("无关背景信息填充。" * 30).encode("utf-8")[:gap_bytes]
        seq = list(chunk) + list(pad) + list(chunk)
        xb = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        logits = model.forward_stage1_byte_lm(xb[:, :-1])
        ce_per = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1), reduction="none"
        )
        m = len(chunk) - 1
        l1 = float(ce_per[:m].mean().item()) / math.log(2.0)
        l2 = float(ce_per[-m:].mean().item()) / math.log(2.0)
        copy_gains[f"gap_{gap_bytes}_gain_bpb"] = round(l1 - l2, 4)
    report["in_context_copy"] = copy_gains

    # Domain probe BPB
    dom_res: dict[str, float] = {}
    for dname, txt in DOMAIN_PROBES.items():
        xb = torch.tensor(list(txt.encode("utf-8")), dtype=torch.long).unsqueeze(0)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item())
        dom_res[dname] = round(ce / math.log(2.0), 4)
    report["domain_bpb"] = dom_res

    # Pillar 3: Subsystems (group rates, evidence retrieval, world prediction)
    sub: dict[str, Any] = {}
    rates = []
    core = model.event_core
    for gi in range(core.n_groups):
        gh, gz, ga = core.rates_for_group(gi)
        rates.append(
            {
                "group": gi,
                "u_g": int(core.u_counts[gi]),
                "rec_rank": int(core.r_counts[gi]),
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
    ua_c = model.cognitive.bus_to_cog(ua)
    ub_c = model.cognitive.bus_to_cog(ub)
    uc_c = model.cognitive.bus_to_cog(uc)
    cos_aa = float(F.cosine_similarity(ra.unsqueeze(0), ua_c.unsqueeze(0)).item())
    cos_ab = float(F.cosine_similarity(ra.unsqueeze(0), ub_c.unsqueeze(0)).item())
    cos_bb = float(F.cosine_similarity(rb.unsqueeze(0), ub_c.unsqueeze(0)).item())
    cos_ba = float(F.cosine_similarity(rb.unsqueeze(0), ua_c.unsqueeze(0)).item())
    cos_ac = float(F.cosine_similarity(ra.unsqueeze(0), uc_c.unsqueeze(0)).item())
    cos_cc = float(F.cosine_similarity(rc.unsqueeze(0), uc_c.unsqueeze(0)).item())
    cos_ca = float(F.cosine_similarity(rc.unsqueeze(0), ua_c.unsqueeze(0)).item())
    sub["evidence_retrieval"] = {
        "discrimination_margin": round(0.5 * ((cos_aa - cos_ab) + (cos_bb - cos_ba)), 4),
        "cross_topic_margin": round(0.5 * ((cos_aa - cos_ac) + (cos_cc - cos_ca)), 4),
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

    # Pillar 4: Generation samples
    gens: dict[str, dict[str, Any]] = {"greedy": {}, "sample_0.7": {}}
    for tag, p in DEFAULT_PROMPTS:
        tg, ug, dg = _generate_aligned_v8(model, p, max_new_bytes=96, temp=0.0)
        ts, us, ds = _generate_aligned_v8(model, p, max_new_bytes=96, temp=0.7, top_p=0.9)
        gens["greedy"][tag] = {"utf8": round(ug, 2), "dist3": round(dg, 2), "out": tg}
        gens["sample_0.7"][tag] = {"utf8": round(us, 2), "dist3": round(ds, 2), "out": ts}
    report["generation"] = gens
    report["eval_wall_s"] = round(time.perf_counter() - t0, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Taiji v8 checkpoint capability scorecard"
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--val-v7", type=Path, default=Path("data/colab_l4_bundle_v10/val_v7_1_clean.bin")
    )
    parser.add_argument(
        "--val-v9",
        type=Path,
        default=Path("data/colab_l4_bundle_v10/val_v9_clean_curriculum_zh.bin"),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed torch RNG so the sampled (`sample_0.7`) generation readings are reproducible.",
    )
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(int(args.seed))
    res = evaluate_v8_checkpoint(
        args.ckpt,
        val_v7_path=args.val_v7,
        val_v9_path=args.val_v9,
        threads=int(args.threads),
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    # Console copy stays ASCII-escaped: Windows GBK consoles cannot encode the
    # U+FFFD replacement chars that byte-level generation samples contain.
    # The `--out-json` payload above keeps full UTF-8.
    print(json.dumps(res, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
