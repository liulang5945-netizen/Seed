"""Tests for BF16 lossless-state, torch.compile readiness, offline .bin packing & prefetch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.training.n38_2_02_pretrain_native_zh import (
    _CudaGraphMicrostepRunner,
    _PrefetchStream,
    _stream_bin_chunks,
    run_training,
)
from scripts.training.pack_native_zh_bin import pack_native_zh_bin
from taiji.native_cognitive_backbone import EOS_BYTE, NATIVE_PRESETS, TaijiNativeCognitiveBackbone


def test_bf16_autocast_preserves_fp32_state_and_slow_tau_updates() -> None:
    torch.manual_seed(101)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.train()
    opt = model.build_optimizer(lr=1e-3, weight_decay=0.05, foreach=True)

    st0 = model.init_state(2)
    h_slow_init = st0.h_states[-1].clone()
    x = torch.randint(0, 256, (2, 32), dtype=torch.long)
    x[0, 11] = EOS_BYTE
    x[1, 20] = EOS_BYTE
    y = torch.randint(0, 256, (2, 32), dtype=torch.long)

    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits, loss, st1 = model(x, state=st0, labels=y)
    assert loss is not None and torch.isfinite(loss)
    assert logits.dtype == torch.bfloat16
    assert all(h.dtype == torch.float32 for h in st1.h_states)
    assert all(z.dtype == torch.float32 for z in st1.unit_z)
    assert all(a.dtype == torch.float32 for a in st1.unit_a)
    assert all(f.dtype == torch.float32 for f in st1.fast_memories)

    # Slowest tau (~290) group state must still move smoothly without BF16 ULP underflow
    slow_delta = float((st1.h_states[-1] - h_slow_init).abs().max().item())
    assert slow_delta > 0.0

    # Fast-delta + U2 §7 copy head under BF16 autocast also produce clean finite grads
    loss_copy, _ = model.compute_experience_copy_loss(
        "根据记录：",
        "态极",
        ["测试记录一条"],
        append_eos=True,
    )
    (loss + 0.1 * loss_copy).backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad under BF16: {name}"
    opt.step()


def test_torch_compile_eager_two_window_tbptt() -> None:
    torch.manual_seed(202)
    model = TaijiNativeCognitiveBackbone(NATIVE_PRESETS["native_byte_tiny"])
    model.train()
    compiled = torch.compile(model, backend="eager")

    st = model.init_state(2)
    losses: list[torch.Tensor] = []
    for _ in range(2):
        xb = torch.randint(0, 256, (2, 32), dtype=torch.long)
        yb = torch.randint(0, 256, (2, 32), dtype=torch.long)
        _, w_loss, st = compiled(xb, state=st, labels=yb)
        assert w_loss is not None
        losses.append(w_loss)
    torch.stack(losses).mean().backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite compiled grad: {name}"


def test_pack_bin_and_prefetched_memmap_stream_and_trainer_end_to_end(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpora"
    src_dir.mkdir(parents=True, exist_ok=True)
    main_jsonl = src_dir / "clean_zh.jsonl"
    holdout_jsonl = src_dir / "zh_holdout.jsonl"

    clean_docs: list[str] = []
    for idx in range(180):
        clean_docs.append(
            json.dumps(
                {
                    "text": (
                        f"第{idx}篇中文知识短文：态极原生字节骨干坚持真实持续学习、"
                        "零幻觉检验、因果边界隔离与多时间尺度记忆演进。"
                    )
                },
                ensure_ascii=False,
            )
        )
    # Dirty samples that must be filtered out during packing
    clean_docs.append(json.dumps({"text": "包含坏字节的文本：\ufffd测试"}, ensure_ascii=False))
    clean_docs.append(json.dumps({"text": "Pure English text should fail zh ratio filter."}))
    clean_docs.append(json.dumps({"text": "含控制符\x00测试文本需要过滤掉。"}, ensure_ascii=False))
    main_jsonl.write_text("\n".join(clean_docs) + "\n", encoding="utf-8")

    # Holdout file must never be included
    holdout_jsonl.write_text(
        json.dumps({"text": "禁止读取的封存文本：绝对不能进入打包训练集。" * 3}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    out_train = tmp_path / "packed" / "train_test.bin"
    out_val = tmp_path / "packed" / "val_test.bin"
    meta = pack_native_zh_bin(
        out_train,
        source_specs=[(src_dir, 1.0)],
        min_zh_ratio=0.5,
        max_train_mb=0.04,
        seed=1234,
        out_val=out_val,
        max_val_bytes=4096,
    )
    assert meta["bad_utf8_docs"] == 0
    assert meta["tokens"] > 1000
    assert out_train.is_file() and out_val.is_file()
    assert Path(f"{out_train}.meta.json").is_file()

    arr = np.memmap(out_train, dtype=np.uint16, mode="r")
    assert int(arr.size) == meta["tokens"]
    decoded = bytes(int(v) for v in arr.tolist() if int(v) < 256).decode("utf-8", errors="strict")
    assert "禁止读取的封存文本" not in decoded
    assert "Pure English" not in decoded

    base_stream = _stream_bin_chunks(out_train, seq_bytes=64, batch_size=2, seed=7)
    pref = _PrefetchStream(base_stream, maxsize=2)
    try:
        xb, yb = next(pref)
        assert xb.shape == (2, 64) and yb.shape == (2, 64)
        assert xb.dtype == torch.long and yb.dtype == torch.long
    finally:
        pref.close()
    assert not pref._thread.is_alive()

    # Full run_training smoke with packed bin, prefetch, foreach AdamW, save_every & drive sync
    run_dir = tmp_path / "run_out"
    drive_dir = tmp_path / "drive_mirror"
    args = argparse.Namespace(
        preset="native_byte_tiny",
        device="cpu",
        compile="none",
        max_hours=0.5,
        max_steps=3,
        threads=2,
        dtype="float32",
        batch_size=2,
        grad_accum=1,
        tbptt_windows=1,
        eval_every=2,
        save_every=2,
        max_lr=3e-4,
        min_lr=3e-5,
        aux_every=2,
        aux_weight=0.1,
        stream_seed=7,
        source_spec=[],
        train_bin_path=str(out_train),
        prefetch_batches=2,
        min_zh_ratio=0.5,
        recycle_every=0,
        init_from="",
        val_bytes_path=str(out_val),
        ckpt_dir=str(run_dir / "checkpoints"),
        status_path=str(run_dir / "native_backbone_status.json"),
        metrics_path=str(run_dir / "training_metrics.jsonl"),
        drive_sync_dir=str(drive_dir),
        policy_path=str(Path("data/taiji_ops/growth_policy.json")),
        min_growth_step=100,
        shadow_adapt_lr=5e-4,
        shadow_adapt_epochs=1,
        adamw_foreach=True,
        adamw_fused=False,
        resume=False,
        smoke=False,
    )
    out: dict[str, Any] = run_training(args)
    assert out["status"] == "completed"
    assert out["opt_step"] == 3
    assert out["device"] == "cpu"
    assert (run_dir / "checkpoints" / "latest.pt").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (drive_dir / "latest.pt").is_file()
    assert (drive_dir / "best.pt").is_file()
    assert (drive_dir / "native_backbone_status.json").is_file()
    assert (drive_dir / "training_metrics.jsonl").is_file()


def test_pack_clean_pretrain_filters_markdown_templates_and_mcqs(tmp_path: Path) -> None:
    src = tmp_path / "mixed_zh.jsonl"
    dirty_samples = [
        "### 关键词调整\n- 把太阳改成月亮\n- 把清晨改成夜晚\n正文保持不变。",
        "**重要提示**：请务必仔细阅读以下注意事项并逐条核对执行。",
        "推理1：\n- 第一步观察天气\n- 第二步准备雨具\n- 第三步确认出行时间\n答1：带伞出门。",
        (
            "下列哪一项描述了水循环的主要动力？\n"
            "A. 地球自转\nB. 太阳辐射与重力\nC. 月球引力\nD. 板块运动"
        ),
    ]
    rows: list[str] = []
    for idx in range(260):
        rows.append(
            json.dumps(
                {"text": f"{dirty_samples[idx % len(dirty_samples)]}\n编号{idx}"},
                ensure_ascii=False,
            )
        )
        rows.append(
            json.dumps(
                {
                    "text": (
                        f"作者：佚名\n\n\n\n第{idx}篇中文散文：清晨的微风拂过湖面，"
                        "芦苇轻轻摇曳，远处的山峦在薄雾中若隐若现。\n\n\n\n"
                        "人们沿着石板路慢慢散步，听着鸟鸣，感受四季交替带来的宁静与秩序。"
                    )
                },
                ensure_ascii=False,
            )
        )
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_train = tmp_path / "clean" / "train.bin"
    out_val = tmp_path / "clean" / "val.bin"
    meta = pack_native_zh_bin(
        out_train,
        source_specs=[(src, 1.0)],
        min_zh_ratio=0.5,
        max_train_mb=0.04,
        seed=2026,
        out_val=out_val,
        max_val_bytes=4096,
        clean_pretrain=True,
    )
    assert meta["clean_pretrain"] is True
    assert meta["filtered_template_docs"] > 0
    assert meta["bad_utf8_docs"] == 0

    for bin_p in (out_train, out_val):
        arr = np.memmap(bin_p, dtype=np.uint16, mode="r")
        txt = bytes(int(v) for v in arr.tolist() if int(v) < 256).decode("utf-8", errors="strict")
        assert "作者：佚名" not in txt
        assert "\n\n\n" not in txt
        assert "关键词调整" not in txt
        assert "**重要提示**" not in txt
        assert "推理1：" not in txt
        assert "太阳辐射与重力" not in txt


def test_cuda_graph_runner_state_copy_and_persistent_grad_parity() -> None:
    torch.manual_seed(303)
    cfg = NATIVE_PRESETS["native_byte_tiny"]
    m_ref = TaijiNativeCognitiveBackbone(cfg)
    m_cg = TaijiNativeCognitiveBackbone(cfg)
    m_cg.load_state_dict(m_ref.state_dict())
    m_ref.train()
    m_cg.train()

    opt_ref = m_ref.build_optimizer(lr=1e-3, weight_decay=0.1)
    opt_cg = m_cg.build_optimizer(lr=1e-3, weight_decay=0.1)
    runner = _CudaGraphMicrostepRunner(
        m_cg,
        opt_cg,
        torch.device("cpu"),
        tbptt_windows=2,
        grad_accum=1,
        use_bf16=False,
        enabled=True,
    )
    # Disabled automatically on CPU, but helper invariants can be verified directly
    assert not runner.can_run

    st_ref = m_ref.init_state(2)
    st_cg = st_ref.clone()
    assert not runner.is_steady_state(st_cg)

    # One full window fills WorkingBufferCache to steady-state length (window_size - 1 = 63)
    g = torch.Generator().manual_seed(404)
    x0 = torch.randint(0, 256, (2, cfg.max_seq_bytes), dtype=torch.long, generator=g)
    y0 = torch.randint(0, 256, (2, cfg.max_seq_bytes), dtype=torch.long, generator=g)
    with torch.no_grad():
        _, _, st_ref = m_ref(x0, state=st_ref, labels=y0)
    st_ref = st_ref.detach()
    st_cg = st_ref.clone()
    assert runner.is_steady_state(st_cg)

    # Verify in-place state copy preserves exact values without aliasing
    st_buf = st_cg.clone()
    for t in st_buf.h_states:
        t.zero_()
    st_buf.copy_from_(st_cg)
    for a, b in zip(st_buf.h_states, st_cg.h_states, strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()

    # Persistent grads exclude copy_head and empty macro_delta, keeping pointers stable across steps
    runner.prepare_persistent_grads()
    for name, param in m_cg.named_parameters():
        if name.startswith("copy_head.") or param.numel() == 0:
            assert param.grad is None
        else:
            assert param.grad is not None
    grad_ptrs = [p.grad.data_ptr() for p in runner.main_params if p.grad is not None]

    x1 = torch.randint(0, 256, (2, 32), dtype=torch.long, generator=g)
    y1 = torch.randint(0, 256, (2, 32), dtype=torch.long, generator=g)
    x2 = torch.randint(0, 256, (2, 32), dtype=torch.long, generator=g)
    y2 = torch.randint(0, 256, (2, 32), dtype=torch.long, generator=g)

    # Reference step using set_to_none=True
    opt_ref.zero_grad(set_to_none=True)
    _, l1_r, s1_r = m_ref(x1, state=st_ref, labels=y1)
    _, l2_r, s2_r = m_ref(x2, state=s1_r, labels=y2)
    assert l1_r is not None and l2_r is not None
    torch.stack([l1_r, l2_r]).mean().backward()
    torch.nn.utils.clip_grad_norm_(m_ref.parameters(), 1.0)
    opt_ref.step()

    # Persistent-grad step mirroring CUDA Graph capture/replay lifecycle
    runner._zero_main_grads_inplace()
    _, l1_c, s1_c = m_cg(x1, state=st_buf, labels=y1)
    _, l2_c, s2_c = m_cg(x2, state=s1_c, labels=y2)
    assert l1_c is not None and l2_c is not None
    torch.stack([l1_c, l2_c]).mean().backward()
    assert [p.grad.data_ptr() for p in runner.main_params if p.grad is not None] == grad_ptrs
    for p in runner.aux_only_params:
        assert p.grad is None
    torch.nn.utils.clip_grad_norm_(m_cg.parameters(), 1.0)
    opt_cg.step()

    for (n, p_r), (_, p_c) in zip(m_ref.named_parameters(), m_cg.named_parameters(), strict=True):
        diff = float((p_r.detach() - p_c.detach()).abs().max().item()) if p_r.numel() > 0 else 0.0
        assert diff <= 1e-6, f"Param mismatch for {n}: {diff}"
