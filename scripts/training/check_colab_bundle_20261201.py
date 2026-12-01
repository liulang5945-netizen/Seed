"""Preflight for the Colab L4 v4-s2 bundle before an eight-hour remote run.

The remote notebook only surfaces a bad bundle inside Cell 4, after the upload
and after torch.compile. This checks the same conditions locally: packed-bin
sizes against the packing meta, growth-policy key coverage, and whether the init
checkpoint reloads into the preset backbone exactly the way the trainer does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.n38_2_02_pretrain_native_zh import _apply_capsule_meta  # noqa: E402
from taiji.native_cognitive_backbone import (  # noqa: E402
    NATIVE_PRESETS,
    NativeBackboneConfig,
    TaijiNativeCognitiveBackbone,
)
from taiji.native_growth_controller import NativeGrowthPolicy  # noqa: E402

BUNDLE = ROOT / "data/colab_l4_bundle"
REPORT = ROOT / "reports/taiji_v4_colab_bundle_preflight_20261201.json"
REQUIRED = ("train_v4_colab_clean.bin", "val_v4_colab_clean.bin", "init_v4_s2_latest.pt")
PRESET = "native_byte_mid"


def _sizes() -> dict:
    rows = {}
    for name in (*REQUIRED, "growth_policy.json", "train_v4_colab_clean.bin.meta.json"):
        path = BUNDLE / name
        rows[name] = {
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.exists() else 0,
        }
    return rows


def _packing(sizes: dict) -> dict:
    meta_path = BUNDLE / "train_v4_colab_clean.bin.meta.json"
    if not meta_path.exists():
        return {"ok": False, "reason": "meta_missing"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train_ok = int(meta["tokens"]) * 2 == sizes["train_v4_colab_clean.bin"]["bytes"]
    val_ok = int(meta["val"]["tokens"]) * 2 == sizes["val_v4_colab_clean.bin"]["bytes"]
    return {
        "ok": bool(train_ok and val_ok),
        "schema": meta.get("schema"),
        "tokens": int(meta["tokens"]),
        "val_tokens": int(meta["val"]["tokens"]),
        "train_uint16_aligned": bool(train_ok),
        "val_uint16_aligned": bool(val_ok),
        "bad_utf8_docs": meta.get("bad_utf8_docs"),
        "sources": len(meta.get("sources", [])),
    }


def _policy() -> dict:
    path = BUNDLE / "growth_policy.json"
    if not path.exists():
        return {"ok": False, "reason": "policy_missing"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = set(NativeGrowthPolicy.__dataclass_fields__)
    loaded = NativeGrowthPolicy.from_dict(payload)
    return {
        "ok": set(payload) == expected,
        "unknown_keys": sorted(set(payload) - expected),
        "missing_keys": sorted(expected - set(payload)),
        "defaults_after_load": loaded.to_dict()
        == NativeGrowthPolicy.from_dict(NativeGrowthPolicy().to_dict()).to_dict(),
        "max_params": loaded.max_params,
        "max_group_units": loaded.max_group_units,
    }


def _checkpoint() -> dict:
    path = BUNDLE / "init_v4_s2_latest.pt"
    if not path.exists():
        return {"ok": False, "reason": "checkpoint_missing"}
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - the trainer uses weights_only=True too
        return {"ok": False, "reason": "weights_only_load_failed", "error": repr(error)}
    cfg = NativeBackboneConfig.from_dict(state["cfg"])
    model = TaijiNativeCognitiveBackbone(cfg)
    capsule = state.get("capsule_meta") or {}
    for _ in range(int(capsule.get("n_residual", 0))):
        model.grow_group_neutral_()
    _apply_capsule_meta(model, capsule)
    macro = state.get("model", {}).get("encoder.macro_delta")
    if isinstance(macro, torch.Tensor) and macro.shape != model.encoder.macro_delta.shape:
        model.encoder.macro_delta = torch.nn.Parameter(torch.zeros_like(macro))
    try:
        model.load_state_dict(state["model"])
        strict = True
        error = ""
    except Exception as failure:  # noqa: BLE001 - report the exact mismatch instead of raising
        strict = False
        error = repr(failure)
    preset = NATIVE_PRESETS[PRESET]
    params = model.count_parameters()
    return {
        "ok": bool(strict),
        "strict_load": strict,
        "error": error,
        "preset": state.get("preset"),
        "cfg_matches_preset": cfg == preset,
        "n_residual": int(capsule.get("n_residual", 0)),
        "lineage": len(state.get("growth_lineage", [])),
        "opt_step": int(state.get("opt_step", 0)),
        "bytes_seen": int(state.get("bytes_seen", 0)),
        "params": params,
    }


def main() -> int:
    sizes = _sizes()
    report = {
        "schema": "taiji-v4-colab-bundle-preflight-v1",
        "bundle": str(BUNDLE.relative_to(ROOT)),
        "sizes": sizes,
        "missing": [name for name in REQUIRED if not sizes[name]["exists"]],
        "packing": _packing(sizes),
        "policy": _policy(),
        "checkpoint": _checkpoint(),
    }
    report["verdict"] = (
        "ready"
        if not report["missing"]
        and report["packing"]["ok"]
        and report["policy"]["ok"]
        and report["checkpoint"]["ok"]
        else "blocked"
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_bytes(json.dumps(report, ensure_ascii=False, indent=2).encode() + b"\n")
    print(
        "verdict="
        + report["verdict"]
        + " params="
        + str(report["checkpoint"].get("params"))
        + " n_residual="
        + str(report["checkpoint"].get("n_residual"))
        + " equals_preset="
        + str(report["checkpoint"].get("cfg_matches_preset"))
        + " policy_ok="
        + str(report["policy"]["ok"])
    )
    return 0 if report["verdict"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
