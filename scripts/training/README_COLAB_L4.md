# 态极 V4 原生字节组骨干 Google Colab L4 部署与实测指南

本指南用于将本地打包好的干净语料包 `data/colab_l4_bundle/` 直接部署到 **Google Colab L4 (24 GB)** 上跑 CUDA BF16 混合精度训练：
- 线性层/矩阵乘自动走 **L4 BF16 Tensor Core**；
- 持续主体状态 `H, z, a, F_mem`、Delta-KKT 快速记忆读写与归一化层严格保留 **FP32 无损精度**（防止长程时间常数 `tau=90/290` 在 BF16 下 ULP 冻结）；
- 已通过 `--clean-pretrain` 离线过滤掉 `304,625` 条 Markdown 标题 / `**` / `推理N：` / 多项选择题等合成模板，仅保留纯净连续中文语料（`bad_utf8_docs = 0`）。

---

## 第一步：将 `data/colab_l4_bundle/` 上传到 Google Drive

本机已经预打包好全部所需文件，位于 `E:\Seed\data\colab_l4_bundle\`：
1. `train_v4_colab_clean.bin`（`536.9 MB` / `268,435,154` tokens，`201,608` 篇纯中文文档）
2. `val_v4_colab_clean.bin`（`2.0 MB` / `999,966` tokens）
3. `init_v4_s2_latest.pt`（`279.9 MB`，Stage-2 第 `14,500` 步断点权重，已含 `2` 次有效拓扑生长）
4. `growth_policy.json`（生长控制策略）

将以上 4 个文件（建议打包成一个 zip 或整目录上传）传到 Google Drive 的 **`MyDrive/taiji_v4_s2/`** 目录即可。

> 若后续想继续扩包更多语料（如 `512 MiB`），可重新运行：
> ```powershell
> python scripts/training/pack_native_zh_bin.py --clean-pretrain --min-zh-ratio 0.55 --max-train-mb 512 --max-val-bytes 1000000 --seed 20261201 --out-train data/colab_l4_bundle/train_v4_colab_clean.bin --out-val data/colab_l4_bundle/val_v4_colab_clean.bin
> ```

---

## 第二步：在 Colab L4 实例挂载 Drive 并拷到本地 NVMe

在 Colab Notebook **运行 → 更改运行时类型 → 选择 L4 GPU（高 RAM + 后台执行）**：

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# 克隆/上传代码到 /content/Seed 后，将 .bin 与起始权重拷到本地 NVMe（不要直接从 Drive 挂载盘流式读训练数据！）
mkdir -p /content/taiji_run/checkpoints /content/taiji_ops
cp /content/drive/MyDrive/taiji_v4_s2/train_v4_colab_clean.bin /content/train_v4_colab_clean.bin
cp /content/drive/MyDrive/taiji_v4_s2/val_v4_colab_clean.bin /content/val_v4_colab_clean.bin
cp /content/drive/MyDrive/taiji_v4_s2/init_v4_s2_latest.pt /content/taiji_run/init_v4_s2_latest.pt
cp /content/drive/MyDrive/taiji_v4_s2/growth_policy.json /content/taiji_ops/growth_policy.json
```

---

## 第三步：200 步基准摸底测试（先花 < 1 个算力单元测出真实速度）

先跑 200 步确认 `bytes/s`、`torch.compile(mode="reduce-overhead")` 与 `nvidia-smi` 利用率：

```bash
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --preset native_byte_mid \
  --device cuda \
  --dtype bfloat16 \
  --compile reduce-overhead \
  --adamw-fused \
  --threads 4 \
  --batch-size 64 \
  --tbptt-windows 2 \
  --max-lr 1.5e-4 \
  --min-lr 2e-5 \
  --eval-every 100 \
  --save-every 200 \
  --max-steps 200 \
  --min-growth-step 10000 \
  --train-bin-path /content/train_v4_colab_clean.bin \
  --prefetch-batches 8 \
  --val-bytes-path /content/val_v4_colab_clean.bin \
  --policy-path /content/taiji_ops/growth_policy.json \
  --init-from /content/taiji_run/init_v4_s2_latest.pt \
  --ckpt-dir /content/taiji_run/bench_ckpts \
  --status-path /content/taiji_run/bench_status.json \
  --metrics-path /content/taiji_run/bench_metrics.jsonl
```

在另一个 Colab cell 同步看 GPU 利用率与吞吐：
```bash
nvidia-smi
```
> 若某版 PyTorch/CUDA Graph 对 `reduce-overhead` 有额外开销或冲突，可改用 `--compile default` 对比；若 L4 显存（24 GB）余量很大，可将 `--batch-size` 增至 `128` 并按 `sqrt(batch_ratio)` 微调学习率。

---

## 第四步：正式 L4 长训（自动增量同步到 Google Drive 防断连）

通过 `--drive-sync-dir` 与 `--save-every 1000` 周期性将 `best.pt / latest.pt / status.json / metrics.jsonl / growth_receipts.jsonl` 原子镜像同步到 Drive：

```bash
python scripts/training/n38_2_02_pretrain_native_zh.py \
  --preset native_byte_mid \
  --device cuda \
  --dtype bfloat16 \
  --compile reduce-overhead \
  --adamw-fused \
  --threads 4 \
  --batch-size 64 \
  --tbptt-windows 2 \
  --max-lr 1.5e-4 \
  --min-lr 2e-5 \
  --aux-every 20 \
  --aux-weight 0.10 \
  --eval-every 250 \
  --save-every 1000 \
  --min-growth-step 1000 \
  --recycle-every 2000 \
  --shadow-adapt-lr 5e-4 \
  --shadow-adapt-epochs 3 \
  --stream-seed 20261202 \
  --train-bin-path /content/train_v4_colab_clean.bin \
  --prefetch-batches 8 \
  --val-bytes-path /content/val_v4_colab_clean.bin \
  --policy-path /content/taiji_ops/growth_policy.json \
  --init-from /content/taiji_run/init_v4_s2_latest.pt \
  --ckpt-dir /content/taiji_run/checkpoints \
  --status-path /content/taiji_run/native_backbone_status.json \
  --metrics-path /content/taiji_run/training_metrics.jsonl \
  --drive-sync-dir /content/drive/MyDrive/taiji_v4_s2/run_l4 \
  --max-hours 8
```

### 断连恢复
如果 Colab 会话到期或中断，重新挂载后把 `MyDrive/taiji_v4_s2/run_l4/{latest.pt,best.pt}` 拷回 `/content/taiji_run/checkpoints/`，把 `--init-from ...` 换成 `--resume` 即可无缝续训。

> **关于生长策略与重编译**：每次发生真实拓扑生长并被影子验证接收后，脚本会自动更新优化器并重新对生长后的 `raw_model` 调用 `_maybe_compile`，因此若看到接受生长的当步耗时短暂变长，属于正常图重编译。
