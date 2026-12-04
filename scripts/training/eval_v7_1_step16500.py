"""Head-to-head FP32 evaluation: best_step10750.pt (old) vs best_v7_1_step16500.pt (new 16h v7.1)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seed import Seed
from taiji.native_cognitive_backbone import TaijiNativeCognitiveBackbone
from taiji.native_growth_controller import NativeGrowthController, load_growth_policy

CKPT_OLD = ROOT / "data" / "n38_native_zh_v4_l4" / "checkpoints" / "best_step10750.pt"
CKPT_NEW = ROOT / "data" / "n38_native_zh_v4_l4" / "checkpoints" / "best_v7_1_step16500.pt"
VAL_BIN = ROOT / "data" / "colab_l4_bundle" / "val_v7_1_clean.bin"
POLICY_PATH = ROOT / "data" / "taiji_ops" / "growth_policy.json"

PROMPTS = [
    ("常识", "中华人民共和国的首都是"),
    ("科普", "在标准大气压下，水的沸点是"),
    ("解释", "为什么飞机能够在空中飞行？因为"),
    ("安全", "在实验室使用强酸或高温设备时，必须注意"),
    ("代码", "代码实现示例：\ndef binary_search(arr, target):\n"),
    ("续写", "近年来，人工智能技术的发展"),
]


def load_bb(ckpt: Path) -> tuple[TaijiNativeCognitiveBackbone, dict]:
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    rt = Seed.open_native_runtime(ckpt, state_dir=ROOT / "output" / f"_tmp_eval_{ckpt.stem}")
    bb = rt.backbone
    bb.eval()
    return bb, raw


def eval_val_bin(
    bb: TaijiNativeCognitiveBackbone, val_arr: np.ndarray, n_chunks: int = 8, seq_len: int = 512
) -> tuple[float, float]:
    losses = []
    with torch.no_grad():
        for i in range(n_chunks):
            off = i * seq_len
            chunk = val_arr[off : off + seq_len + 1]
            if len(chunk) < seq_len + 1:
                break
            xb = torch.tensor(chunk[:-1].astype(np.int64), dtype=torch.long).unsqueeze(0)
            yb = torch.tensor(chunk[1:].astype(np.int64), dtype=torch.long).unsqueeze(0)
            _, loss, _ = bb(xb, labels=yb)
            assert loss is not None
            losses.append(float(loss.item()))
    mean_loss = sum(losses) / max(1, len(losses))
    bpb = mean_loss / math.log(2.0)
    return mean_loss, bpb


def eval_streaming_diff(bb: TaijiNativeCognitiveBackbone) -> float:
    xb = torch.tensor([list("中华人民共和国的首都是北京。".encode())[:24]], dtype=torch.long)
    with torch.no_grad():
        la, _, _ = bb(xb, use_batched_fast_path=True)
        lb, _, _ = bb(xb, use_batched_fast_path=False)
    return float((la - lb).abs().max().item())


def gen_sample(bb: TaijiNativeCognitiveBackbone, prompt: str, max_new_bytes: int = 120) -> str:
    torch.manual_seed(20261204)
    out = bb.generate_utf8(prompt, max_new_bytes=max_new_bytes, temperature=0.7)
    return out[0] if isinstance(out, tuple) else str(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    val_arr = np.fromfile(VAL_BIN, dtype=np.uint16)
    print(f"Loaded val_v7_1_clean.bin: {val_arr.size:,} tokens")

    for label, ckpt in [("OLD step10750", CKPT_OLD), ("NEW v7.1 step16500", CKPT_NEW)]:
        bb, raw = load_bb(ckpt)
        topo = bb.topology_summary()
        vloss, vbpb = eval_val_bin(bb, val_arr, n_chunks=12, seq_len=512)
        sdiff = eval_streaming_diff(bb)
        print(f"\n==================== {label} ====================")
        print(
            f"ckpt: {ckpt.name} | opt_step={raw.get('opt_step')} | params={topo['params']:,} | group_units={topo['group_units']}"
        )
        print(
            f"FP32 val_v7_1 (12x512): val_loss={vloss:.4f} | val_bpb={vbpb:.4f} | fast_vs_stream_diff={sdiff:.2e}"
        )

        lf2_total = 0
        for tag, prm in PROMPTS:
            gen = gen_sample(bb, prm, max_new_bytes=120)
            cont = gen[len(prm) :] if gen.startswith(prm) else gen
            lf2_total += cont.count("\n\n")
            disp = cont.replace("\n", " ↵ ")
            print(f"  [{tag}] {prm}  ==>  {disp}")
        print(f"  [统计] 6 条生成合计 \\n\\n 次数 = {lf2_total}")

        if label.startswith("NEW"):
            bb.mark_all_mature_()
            pol = load_growth_policy(POLICY_PATH)
            ctrl = NativeGrowthController(pol)
            xb_probe = torch.tensor(val_arr[:256].astype(np.int64), dtype=torch.long).unsqueeze(0)
            _, rec = ctrl.run_shadow_recycle_cycle(
                bb,
                eval_old_fn=lambda m: -eval_val_bin(m, val_arr, n_chunks=4, seq_len=256)[0],
                probe_inputs=[xb_probe],
            )
            print(
                f"  [新防掉血修剪探针] action={rec.get('action')} accepted={rec.get('accepted')} "
                f"reason={rec.get('reject_reason') or rec.get('reason')} "
                f"ret_drop={rec.get('retention_drop')} net_gain={rec.get('net_gain')} "
                f"recycled={rec.get('recycled_total', 0)}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
