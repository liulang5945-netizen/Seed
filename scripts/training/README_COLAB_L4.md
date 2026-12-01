# 态极 V4 原生字节组骨干 Google Colab L4 部署与实测指南（CUDA Graph 加速版）

本指南用于将本地打包好的 **1.0 GiB 干净中文语料包** `data/colab_l4_bundle/` 部署到 **Google Colab L4 (22.5 GB)** 上跑 **CUDA Graph + BF16 混合精度** 长训：
- **手动静态 CUDA Graph（`--cuda-graph --compile none`）**：第 1 步走 Eager 建立 `WorkingBufferCache` 稳态长度，第 2 步起将整个 `tbptt=2` 前向 + 反向（约 6 万个逐 tick 算子）录制为 1 张静态 CUDA Graph，后续每步仅单次 `replay()`，直接消除 5+ 秒 Python 调度瓶颈，且规避 `torch.compile` 展开 128-tick 循环编译超时；
- **无损精度保护**：线性层/矩阵乘走 L4 原生 BF16 Tensor Core，持续主体状态 `H, z, a, F_mem`、Delta-KKT 快速记忆读写与归一化层严格保留 FP32；`copy_head.*` 梯度在非辅助步保持 `None`，与 Eager 模式数学等价；
- **显存与生长安全**：触发动态拓扑生长/回收前自动释放 CUDA Graph 私有池，防止影子适应时 OOM，并带自动回退 Eager 兜底；
- **防过拟合语料扩容**：`train_v4_colab_clean_1g.bin` 为 `--clean-pretrain --min-zh-ratio 0.55 --max-train-mb 512` 打包的 `1.0 GiB`（`536.9M` 干净连续中文 tokens），验证集保留原 `val_v4_colab_clean.bin` 保持同口径可比。

---

## 第一步：将 `data/colab_l4_bundle/` 上传到 Google Drive

本机打包目录 `E:\Seed\data\colab_l4_bundle\` 中需要上传到 Google Drive **`MyDrive/taiji_v4_s2/`** 的文件：
1. `train_v4_colab_clean_1g.bin`（`1.0 GiB` / `536.9M` tokens，扩容干净训练集）
2. `val_v4_colab_clean.bin`（`2.0 MB` / `999,966` tokens，与此前测试同口径；若已上传过无需重传）
3. `init_v4_s2_latest.pt`（`279.9 MB`，Stage-2 第 `14,500` 步断点权重；若已上传过无需重传）
4. `growth_policy.json`（已上传过无需重传）
5. `seed_code.tar.gz`（**必须更新上传**，包含最新 CUDA Graph 加速与 BF16 修复代码）

---

## 第二步：在 Colab L4 实例挂载 Drive 并拷到本地 NVMe

在 Colab Notebook **代码执行程序 → 更改运行时类型 → 选择 L4 GPU**：

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
rm -rf /content/Seed
mkdir -p /content/Seed /content/taiji_run/checkpoints /content/taiji_ops
tar -xzf /content/drive/MyDrive/taiji_v4_s2/seed_code.tar.gz -C /content/Seed

cp /content/drive/MyDrive/taiji_v4_s2/train_v4_colab_clean_1g.bin /content/train_v4_colab_clean_1g.bin
cp /content/drive/MyDrive/taiji_v4_s2/val_v4_colab_clean.bin /content/val_v4_colab_clean.bin
cp /content/drive/MyDrive/taiji_v4_s2/init_v4_s2_latest.pt /content/taiji_run/init_v4_s2_latest.pt
cp /content/drive/MyDrive/taiji_v4_s2/growth_policy.json /content/taiji_ops/growth_policy.json
```

---

## 第三步：50 步 CUDA Graph 基准摸底（验证吞吐翻倍与显存安全）

先用 `bsz=64`（约 8–10 GB 显存）或直接测 `bsz=128`（约 15–17 GB 显存）跑 50 步，确认打印 `[n38_native] CUDA Graph captured (...)` 以及真实 `bps`：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --preset native_byte_mid \
  --device cuda \
  --dtype bfloat16 \
  --compile none \
  --cuda-graph \
  --adamw-fused \
  --threads 4 \
  --batch-size 128 \
  --tbptt-windows 2 \
  --max-lr 2.0e-4 \
  --min-lr 2e-5 \
  --aux-every 10 \
  --eval-every 50 \
  --save-every 50 \
  --max-steps 50 \
  --min-growth-step 10000 \
  --train-bin-path /content/train_v4_colab_clean_1g.bin \
  --prefetch-batches 8 \
  --val-bytes-path /content/val_v4_colab_clean.bin \
  --policy-path /content/taiji_ops/growth_policy.json \
  --init-from /content/taiji_run/init_v4_s2_latest.pt \
  --ckpt-dir /content/taiji_run/bench_cg_ckpts \
  --status-path /content/taiji_run/bench_cg_status.json \
  --metrics-path /content/taiji_run/bench_cg_metrics.jsonl
```

> 若 `bsz=128` 开启 `--cuda-graph` 时因 Graph 私有池导致显存紧绷或自动回退 Eager，可将 `--batch-size` 设为 `64`（配 `--max-lr 1.5e-4 --aux-every 20`）再测一次，对比 `bsz=64 + CUDA Graph` 与 `bsz=128 + Eager` 的真实 `bps`，选更快更稳的一档。

---

## 第四步：11.5 小时 L4 主力长训（留 30 分钟余量平滑退火并同步回 Drive）

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --preset native_byte_mid \
  --device cuda \
  --dtype bfloat16 \
  --compile none \
  --cuda-graph \
  --adamw-fused \
  --threads 4 \
  --batch-size 128 \
  --tbptt-windows 2 \
  --max-lr 2.0e-4 \
  --min-lr 2e-5 \
  --aux-every 10 \
  --aux-weight 0.10 \
  --eval-every 250 \
  --save-every 500 \
  --min-growth-step 500 \
  --recycle-every 1500 \
  --shadow-adapt-lr 5e-4 \
  --shadow-adapt-epochs 3 \
  --stream-seed 20261202 \
  --train-bin-path /content/train_v4_colab_clean_1g.bin \
  --prefetch-batches 8 \
  --val-bytes-path /content/val_v4_colab_clean.bin \
  --policy-path /content/taiji_ops/growth_policy.json \
  --init-from /content/taiji_run/init_v4_s2_latest.pt \
  --ckpt-dir /content/taiji_run/checkpoints \
  --status-path /content/taiji_run/native_backbone_status.json \
  --metrics-path /content/taiji_run/training_metrics.jsonl \
  --drive-sync-dir /content/drive/MyDrive/taiji_v4_s2/run_l4_12h \
  --max-hours 11.5
```

> **防过拟合提示**：若开启 CUDA Graph 后 `bps` 飙升到 `60,000+ B/s`，11.5 小时将刷 `2.5B+` tokens（超过 `1.0 GiB` 语料的 4.6 轮）；请根据第三步实测 `bps` 按 $\text{建议时长} \approx \frac{1.6 \times 10^9}{\text{bps} \times 3600}$ 动态调整 `--max-hours`（控制在 3 轮左右最佳）。
