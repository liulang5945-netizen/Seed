#!/usr/bin/env bash
set -euo pipefail

DRIVE_BUNDLE="${DRIVE_BUNDLE:-/content/drive/MyDrive/taiji_v8_v10_l4_bundle}"
DATA_DIR="${DATA_DIR:-${DRIVE_BUNDLE}}"
WORK_DIR="${WORK_DIR:-/content/taiji_seed}"
OUT_DIR="${OUT_DIR:-/content/v8_stage1_l4_v10}"
SYNC_DIR="${SYNC_DIR:-${DRIVE_BUNDLE}/checkpoints_l4_r1}"
LOCAL_SEED="${LOCAL_SEED:-${DRIVE_BUNDLE}/local_seed_v8.pt}"

TRAIN_BIN_NAME="${TRAIN_BIN_NAME:-train_v10_curriculum_zh.bin}"
VAL_BIN_NAME="${VAL_BIN_NAME:-val_v10_curriculum_zh.bin}"

BATCH_SIZE="${BATCH_SIZE:-64}"
SEQ_LEN="${SEQ_LEN:-1024}"
STEPS="${STEPS:-30000}"
MAX_WALL_S="${MAX_WALL_S:-0}"
LR="${LR:-2.5e-4}"
MIN_LR="${MIN_LR:-2.5e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-300}"
GROW_MAX_PARAMS="${GROW_MAX_PARAMS:-32000000}"
ENABLE_COMPILE="${ENABLE_COMPILE:-0}"
COMPILE_MODE="${COMPILE_MODE:-default}"
ENABLE_GRAD_CHECKPOINT="${ENABLE_GRAD_CHECKPOINT:-0}"
GRAD_CHECKPOINT_CHUNK="${GRAD_CHECKPOINT_CHUNK:-16}"
RESET_CORPUS_ON_SEED="${RESET_CORPUS_ON_SEED:-1}"

echo "[colab_v8_l4] DRIVE_BUNDLE=${DRIVE_BUNDLE}"
echo "[colab_v8_l4] DATA_DIR=${DATA_DIR}"
echo "[colab_v8_l4] WORK_DIR=${WORK_DIR}"
echo "[colab_v8_l4] OUT_DIR=${OUT_DIR}"
echo "[colab_v8_l4] SYNC_DIR=${SYNC_DIR}"
echo "[colab_v8_l4] TRAIN_BIN=${TRAIN_BIN_NAME} VAL_BIN=${VAL_BIN_NAME}"
echo "[colab_v8_l4] B=${BATCH_SIZE} L=${SEQ_LEN} STEPS=${STEPS} MAX_WALL_S=${MAX_WALL_S} GROW_MAX_PARAMS=${GROW_MAX_PARAMS} ENABLE_GRAD_CHECKPOINT=${ENABLE_GRAD_CHECKPOINT} GRAD_CHECKPOINT_CHUNK=${GRAD_CHECKPOINT_CHUNK}"

if [ -n "${GIT_REPO:-}" ]; then
  if [ ! -d "${WORK_DIR}/.git" ]; then
    git clone --depth 1 "${GIT_REPO}" "${WORK_DIR}"
  else
    git -C "${WORK_DIR}" pull --ff-only
  fi
elif [ -f "${DRIVE_BUNDLE}/seed_code.tar.gz" ]; then
  mkdir -p "${WORK_DIR}"
  tar -xzf "${DRIVE_BUNDLE}/seed_code.tar.gz" -C "${WORK_DIR}"
elif [ -f "${WORK_DIR}/taiji/v8/model.py" ]; then
  echo "[colab_v8_l4] Reusing existing WORK_DIR=${WORK_DIR}"
else
  echo "[colab_v8_l4] ERROR: Neither GIT_REPO nor ${DRIVE_BUNDLE}/seed_code.tar.gz found." >&2
  exit 1
fi

cd "${WORK_DIR}"

python3 - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        f"vram_gb={props.total_memory / (1024 ** 3):.2f}",
        "bf16_supported=",
        torch.cuda.is_bf16_supported(),
    )
PY

python3 -m pytest \
  tests/test_v8_l4_handover_and_resume_20261217.py \
  tests/test_v8_macro_balance_and_world_pred_20261215.py \
  -q

for fname in "${TRAIN_BIN_NAME}" "${VAL_BIN_NAME}"; do
  if [ ! -f "/content/${fname}" ]; then
    if [ -f "${DATA_DIR}/${fname}" ]; then
      echo "[colab_v8_l4] Staging ${DATA_DIR}/${fname} -> /content/${fname}"
      cp "${DATA_DIR}/${fname}" "/content/${fname}"
    elif [ -f "${DRIVE_BUNDLE}/${fname}" ]; then
      echo "[colab_v8_l4] Staging ${DRIVE_BUNDLE}/${fname} -> /content/${fname}"
      cp "${DRIVE_BUNDLE}/${fname}" "/content/${fname}"
    else
      echo "[colab_v8_l4] ERROR: Missing ${fname} in DATA_DIR=${DATA_DIR} or DRIVE_BUNDLE=${DRIVE_BUNDLE}" >&2
      exit 1
    fi
  fi
done

for opt_val in val_v9_clean_curriculum_zh.bin val_v7_1_clean.bin; do
  if [ ! -f "/content/${opt_val}" ]; then
    if [ -f "${DATA_DIR}/${opt_val}" ]; then
      echo "[colab_v8_l4] Staging optional benchmark ${DATA_DIR}/${opt_val} -> /content/${opt_val}"
      cp "${DATA_DIR}/${opt_val}" "/content/${opt_val}"
    elif [ -f "${DRIVE_BUNDLE}/${opt_val}" ]; then
      echo "[colab_v8_l4] Staging optional benchmark ${DRIVE_BUNDLE}/${opt_val} -> /content/${opt_val}"
      cp "${DRIVE_BUNDLE}/${opt_val}" "/content/${opt_val}"
    fi
  fi
done

mkdir -p "${OUT_DIR}" "${SYNC_DIR}"

RESUME_FLAGS=()
if [ -f "${SYNC_DIR}/latest_v8.pt" ]; then
  echo "[colab_v8_l4] Resuming interrupted Colab run from ${SYNC_DIR}/latest_v8.pt"
  # Restore best_v8.pt and JSONL ledgers into OUT_DIR before launch so a fresh
  # ephemeral VM never overwrites Drive's best checkpoint or wipes history logs.
  for sync_file in \
    best_v8.pt \
    metrics.jsonl \
    growth_receipts.jsonl \
    growth_diag.jsonl \
    prune_receipts.jsonl \
    twin_settlements.jsonl \
    calibration_receipts.jsonl; do
    src_s="${SYNC_DIR}/${sync_file}"
    dst_s="${OUT_DIR}/${sync_file}"
    if [ -f "${src_s}" ] && [ ! "${src_s}" -ef "${dst_s}" ]; then
      cp -f "${src_s}" "${dst_s}"
    fi
  done
  RESUME_FLAGS=(--resume "${SYNC_DIR}/latest_v8.pt" --continue-lr-schedule --total-lr-steps "${STEPS}")
elif [ -f "${LOCAL_SEED}" ]; then
  echo "[colab_v8_l4] Starting L4 handover from local seed: ${LOCAL_SEED} (reset_corpus=${RESET_CORPUS_ON_SEED})"
  RESUME_FLAGS=(--resume "${LOCAL_SEED}")
  if [ "${RESET_CORPUS_ON_SEED}" = "1" ]; then
    RESUME_FLAGS+=(--reset-corpus-state)
  fi
else
  echo "[colab_v8_l4] Starting fresh from-zero V8 R2 run on ${TRAIN_BIN_NAME}"
fi

COMPILE_FLAGS=()
if [ "${ENABLE_COMPILE}" = "1" ]; then
  COMPILE_FLAGS=(--compile --compile-mode "${COMPILE_MODE}")
fi

GC_FLAGS=()
if [ "${ENABLE_GRAD_CHECKPOINT}" = "1" ]; then
  GC_FLAGS=(--grad-checkpoint --grad-checkpoint-chunk "${GRAD_CHECKPOINT_CHUNK}")
fi

python3 -u -m scripts.training.train_v8_stage1 \
  --r2-protocol \
  --train-bin "/content/${TRAIN_BIN_NAME}" \
  --val-bin "/content/${VAL_BIN_NAME}" \
  --out-dir "${OUT_DIR}" \
  --sync-dir "${SYNC_DIR}" \
  --steps "${STEPS}" \
  --max-wall-s "${MAX_WALL_S}" \
  --batch-size "${BATCH_SIZE}" \
  --seq-len "${SEQ_LEN}" \
  --lr "${LR}" \
  --min-lr "${MIN_LR}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --weight-decay 0.01 \
  --eval-every 200 \
  --val-batches 16 \
  --val-select-batches 16 \
  --val-ctrl-batches 16 \
  --cross-event-every 20 \
  --cross-event-weight 0.15 \
  --elastic-every 25 \
  --elastic-lambda 0.15 \
  --enable-equal-prune \
  --prune-every-evals 16 \
  --grow-max-params "${GROW_MAX_PARAMS}" \
  --device cuda \
  --bf16 \
  --tf32 \
  "${COMPILE_FLAGS[@]+"${COMPILE_FLAGS[@]}"}" \
  "${GC_FLAGS[@]+"${GC_FLAGS[@]}"}" \
  "${RESUME_FLAGS[@]+"${RESUME_FLAGS[@]}"}"

BEST_CKPT="${SYNC_DIR}/best_v8.pt"
if [ ! -f "${BEST_CKPT}" ] && [ -f "${OUT_DIR}/best_v8.pt" ]; then
  BEST_CKPT="${OUT_DIR}/best_v8.pt"
elif [ ! -f "${BEST_CKPT}" ] && [ -f "${SYNC_DIR}/latest_v8.pt" ]; then
  BEST_CKPT="${SYNC_DIR}/latest_v8.pt"
elif [ ! -f "${BEST_CKPT}" ] && [ -f "${OUT_DIR}/latest_v8.pt" ]; then
  BEST_CKPT="${OUT_DIR}/latest_v8.pt"
fi

if [ -f "${BEST_CKPT}" ]; then
  echo "[colab_v8_l4] Evaluating multi-ruler scorecard for ${BEST_CKPT}"
  BEST_CKPT="${BEST_CKPT}" \
  VAL_PRIMARY="/content/${VAL_BIN_NAME}" \
  OUT_SCORECARD_SYNC="${SYNC_DIR}/v8_l4_scorecard.json" \
  OUT_SCORECARD_LOCAL="${OUT_DIR}/v8_l4_scorecard.json" \
  python3 - <<'PY'
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.training.eval_v5_capability_suite import DEFAULT_PROMPTS, DOMAIN_PROBES
from taiji.v8 import TaijiEventGraphV8


@torch.inference_mode()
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


@torch.inference_mode()
def eval_bpb(model: TaijiEventGraphV8, data: np.memmap, *, n_batches: int, batch_size: int, seq_len: int) -> tuple[float, float]:
    stride = max(1, (len(data) - seq_len - 1) // max(1, n_batches * batch_size))
    tot = 0.0
    cnt = 0
    mod = max(1, len(data) - seq_len - 1)
    for b in range(n_batches):
        starts = [((b * batch_size + i) * stride) % mod for i in range(batch_size)]
        xb = torch.from_numpy(
            np.stack([data[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
        ).to(device=model.device)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item())
        tot += ce
        cnt += 1
    mean_ce = tot / max(1, cnt)
    return mean_ce, mean_ce / math.log(2.0)


t0 = time.perf_counter()
ckpt_path = Path(os.environ["BEST_CKPT"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = TaijiEventGraphV8.from_capsule(ck["capsule"], device=device)
model.eval()

report: dict = {
    "ckpt": str(ckpt_path),
    "device": str(device),
    "opt_step": int(ck.get("opt_step", 0)),
    "topology": model.topology_summary(),
}

lang_val: dict = {}
val_bins: dict[str, str] = {}
rulers = [
    ("val_primary_16x8x512", Path(os.environ["VAL_PRIMARY"]), 16),
    ("val_v9_clean_16x8x512", Path("/content/val_v9_clean_curriculum_zh.bin"), 16),
    ("val_v7_8x8x512", Path("/content/val_v7_1_clean.bin"), 8),
]
anchor_primary: np.memmap | None = None
anchor_v9: np.memmap | None = None
for key, vpath, nb in rulers:
    if vpath.is_file():
        mm = np.memmap(vpath, dtype=np.uint16, mode="r")
        ce, bpb = eval_bpb(model, mm, n_batches=nb, batch_size=8, seq_len=512)
        lang_val[key] = {"ce": round(ce, 4), "bpb": round(bpb, 4)}
        val_bins[key] = str(vpath)
        if key == "val_primary_16x8x512":
            anchor_primary = mm
        elif key == "val_v9_clean_16x8x512":
            anchor_v9 = mm

if anchor_primary is not None:
    lang_val["context_bpb_primary"] = {
        f"seq_{sl}": round(eval_bpb(model, anchor_primary, n_batches=6, batch_size=8, seq_len=sl)[1], 4)
        for sl in (128, 256, 512, 1024)
        if len(anchor_primary) > sl + 2
    }
if anchor_v9 is not None:
    lang_val["context_bpb_v9_clean"] = {
        f"seq_{sl}": round(eval_bpb(model, anchor_v9, n_batches=6, batch_size=8, seq_len=sl)[1], 4)
        for sl in (128, 256, 512, 1024)
        if len(anchor_v9) > sl + 2
    }

report["language_val"] = lang_val
report["val_bins"] = val_bins

chunk = (
    "今天下午我们共同测试太极神经网络的长期记忆能力与精确逐字复制功能。"
    "关键编号是TJ-428，请准确记住这段重要描述并继续保持专注。"
).encode()
copy_gains: dict[str, float] = {}
with torch.inference_mode():
    for gap_bytes in (75, 147, 219):
        pad = ("无关背景信息填充。" * 30).encode("utf-8")[:gap_bytes]
        seq = list(chunk) + list(pad) + list(chunk)
        xb = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        ce_per = F.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="none"
        )
        m = len(chunk) - 1
        l1 = float(ce_per[:m].mean().item()) / math.log(2.0)
        l2 = float(ce_per[-m:].mean().item()) / math.log(2.0)
        copy_gains[f"gap_{gap_bytes}_gain_bpb"] = round(l1 - l2, 4)
report["in_context_copy"] = copy_gains

dom_res: dict[str, float] = {}
with torch.inference_mode():
    for dname, txt in DOMAIN_PROBES.items():
        xb = torch.tensor(list(txt.encode("utf-8")), dtype=torch.long, device=device).unsqueeze(0)
        lg = model.forward_stage1_byte_lm(xb[:, :-1])
        ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item())
        dom_res[dname] = round(ce / math.log(2.0), 4)
report["domain_bpb"] = dom_res

sub: dict = {}
with torch.inference_mode():
    ua = model.text_organ.encode_bytes(
        torch.tensor(list("北京是中国的首都，拥有悠久的历史文化。".encode()), dtype=torch.long, device=device)
    )
    ub = model.text_organ.encode_bytes(
        torch.tensor(list("上海是中国最大的经济中心与港口城市。".encode()), dtype=torch.long, device=device)
    )
    uc = model.text_organ.encode_bytes(
        torch.tensor(list(b"def binary_search(nums, target): return -1"), dtype=torch.long, device=device)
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
    anchor_wp = anchor_v9 if anchor_v9 is not None else anchor_primary
    if anchor_wp is not None:
        s0 = torch.from_numpy(anchor_wp[0:128].astype(np.int64)).to(device=device)
        s1 = torch.from_numpy(anchor_wp[128:256].astype(np.int64)).to(device=device)
        u0, u1 = model.text_organ.encode_bytes(s0), model.text_organ.encode_bytes(s1)
        st_w = model.init_state()
        ze = torch.zeros(model.cfg.d_model, device=device, dtype=model.lambdas.dtype)
        st_w = model.op_event_jump(
            st_w,
            u_n=u0,
            goal_n=ze,
            action_n=ze,
            time_emb=ze,
            source_emb=ze,
            drives=torch.zeros(model.cfg.p_drives, device=device, dtype=model.lambdas.dtype),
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

torch.manual_seed(20261217)
gens: dict = {"greedy": {}, "sample_0.7": {}}
for tag, p in DEFAULT_PROMPTS:
    tg, ug, dg = _generate_aligned_v8(model, p, max_new_bytes=96, temp=0.0)
    ts, us, ds = _generate_aligned_v8(model, p, max_new_bytes=96, temp=0.7, top_p=0.9)
    gens["greedy"][tag] = {"utf8": round(ug, 2), "dist3": round(dg, 2), "out": tg}
    gens["sample_0.7"][tag] = {"utf8": round(us, 2), "dist3": round(ds, 2), "out": ts}
report["generation"] = gens
report["eval_wall_s"] = round(time.perf_counter() - t0, 1)

payload_str = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
for out_key in ("OUT_SCORECARD_LOCAL", "OUT_SCORECARD_SYNC"):
    out_p = Path(os.environ[out_key])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp")
    tmp_p.write_text(payload_str, encoding="utf-8")
    tmp_p.replace(out_p)
print(json.dumps(report, indent=2, ensure_ascii=True))
PY
fi
