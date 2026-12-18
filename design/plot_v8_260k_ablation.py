"""Generate the Taiji V8 (4.84M @ 260k) causal ablation SVG figure (stdlib only)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_svg(out_path: Path) -> None:
    W, H = 1280, 500

    # Panel A geometry (horizontal grouped bars)
    a_x0, a_y0, a_w, a_h = 215, 130, 390, 295
    a_max = 0.56
    a_items = [
        ("expr_layer[3] → 0", "(4th DeltaNet layer)", 0.4567, 0.3128),
        ("bus_head[5] → 0", "(grown 160→192)", 0.2642, 0.2195),
        ("serial_stage[3] → 1.0", "(vs opt gate 0.3438)", 0.1051, 0.1018),
        ("serial_stage[3] → 0.0", "(vs opt gate 0.3438)", 0.0364, 0.0250),
    ]

    # Panel B geometry (vertical grouped bars)
    b_x0, b_y0, b_w, b_h = 720, 130, 520, 295
    b_max = 0.90
    b_items = [
        ("75 B", 0.6913, 0.7556),
        ("147 B", 0.6866, 0.1952),
        ("219 B", 0.1880, 0.1625),
        ("363 B", 0.1379, 0.1355),
        ("507 B", 0.0927, 0.0932),
    ]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        '  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#EA580C"/>',
        "  </marker>",
        "</defs>",
        f'<rect width="{W}" height="{H}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>',
        f'<text x="{W/2:.0f}" y="42" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="21" font-weight="700" fill="#0F172A">Taiji V8 (4.84M @ 260,160 steps) — Causal Verification of Online-Grown Structures</text>',
        f'<text x="{W/2:.0f}" y="68" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13.5" fill="#475569">Continuous growth: 1.21M (analytic seed) → 3.66M (local R4) → 4.84M (L4 v10)  |  0 dead units (182/182 unsaturated, tanh\' = 0.80–0.88)</text>',
        f'<text x="{a_x0}" y="112" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="16" font-weight="700" fill="#0F172A">A. Organ Causal Ablation (ΔBPB)</text>',
        f'<text x="{b_x0}" y="112" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="16" font-weight="700" fill="#0F172A">B. Grown Window Tail (64→96) on Exact Copy</text>',
    ]

    for tick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        tx = a_x0 + (tick / a_max) * a_w
        parts.append(
            f'<line x1="{tx:.1f}" y1="{a_y0}" x2="{tx:.1f}" y2="{a_y0 + a_h}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{a_y0 + a_h + 20}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">{tick:.1f}</text>'
        )
    parts.append(
        f'<line x1="{a_x0}" y1="{a_y0}" x2="{a_x0}" y2="{a_y0 + a_h}" stroke="#94A3B8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{a_x0}" y1="{a_y0 + a_h}" x2="{a_x0 + a_w}" y2="{a_y0 + a_h}" stroke="#94A3B8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{a_x0 + a_w/2:.1f}" y="{a_y0 + a_h + 44}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" fill="#334155">Validation Loss Degradation (ΔBPB, higher = more load-bearing)</text>'
    )

    row_step = a_h / len(a_items)
    bar_h = 22
    for idx, (l1, l2, v10, v9) in enumerate(a_items):
        cy = a_y0 + (idx + 0.5) * row_step
        parts.append(
            f'<text x="{a_x0 - 12}" y="{cy - 4:.1f}" text-anchor="end" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="#1E293B">{l1}</text>'
        )
        parts.append(
            f'<text x="{a_x0 - 12}" y="{cy + 14:.1f}" text-anchor="end" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#64748B">{l2}</text>'
        )
        w10 = (v10 / a_max) * a_w
        w9 = (v9 / a_max) * a_w
        parts.append(
            f'<rect x="{a_x0}" y="{cy - bar_h - 1:.1f}" width="{w10:.1f}" height="{bar_h}" rx="3" fill="#1D4ED8"/>'
        )
        parts.append(
            f'<text x="{a_x0 + w10 + 7:.1f}" y="{cy - bar_h/2 + 3:.1f}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700" fill="#1E3A8A">+{v10:.4f}</text>'
        )
        parts.append(
            f'<rect x="{a_x0}" y="{cy + 2:.1f}" width="{w9:.1f}" height="{bar_h}" rx="3" fill="#60A5FA"/>'
        )
        parts.append(
            f'<text x="{a_x0 + w9 + 7:.1f}" y="{cy + bar_h/2 + 6:.1f}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" fill="#2563EB">+{v9:.4f}</text>'
        )

    lx, ly = a_x0 + a_w - 172, a_y0 + a_h - 62
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="166" height="52" rx="6" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(f'<rect x="{lx+12}" y="{ly+11}" width="14" height="10" rx="2" fill="#1D4ED8"/>')
    parts.append(
        f'<text x="{lx+32}" y="{ly+20}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#1E293B">val_v10 (ΔBPB)</text>'
    )
    parts.append(f'<rect x="{lx+12}" y="{ly+31}" width="14" height="10" rx="2" fill="#60A5FA"/>')
    parts.append(
        f'<text x="{lx+32}" y="{ly+40}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#1E293B">val_v9_clean (ΔBPB)</text>'
    )

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8]:
        ty = b_y0 + b_h - (tick / b_max) * b_h
        parts.append(
            f'<line x1="{b_x0}" y1="{ty:.1f}" x2="{b_x0 + b_w}" y2="{ty:.1f}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{b_x0 - 10}" y="{ty + 4:.1f}" text-anchor="end" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">{tick:.1f}</text>'
        )
    parts.append(
        f'<line x1="{b_x0}" y1="{b_y0}" x2="{b_x0}" y2="{b_y0 + b_h}" stroke="#94A3B8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{b_x0}" y1="{b_y0 + b_h}" x2="{b_x0 + b_w}" y2="{b_y0 + b_h}" stroke="#94A3B8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{b_x0 + b_w/2:.1f}" y="{b_y0 + b_h + 44}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" fill="#334155">In-Context Exact-Copy Gap (bytes)</text>'
    )
    parts.append(
        f'<text x="{b_x0 - 44}" y="{b_y0 + b_h/2:.1f}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" fill="#334155" transform="rotate(-90 {b_x0 - 44} {b_y0 + b_h/2:.1f})">Copy Gain (BPB reduction)</text>'
    )

    col_step = b_w / len(b_items)
    bar_w = 34
    for idx, (gap_lbl, v_full, v_abl) in enumerate(b_items):
        cx = b_x0 + (idx + 0.5) * col_step
        h_full = (v_full / b_max) * b_h
        h_abl = (v_abl / b_max) * b_h
        y_full = b_y0 + b_h - h_full
        y_abl = b_y0 + b_h - h_abl

        parts.append(
            f'<rect x="{cx - bar_w - 2:.1f}" y="{y_full:.1f}" width="{bar_w}" height="{h_full:.1f}" rx="3" fill="#0F766E"/>'
        )
        parts.append(
            f'<text x="{cx - bar_w/2 - 2:.1f}" y="{y_full - 6:.1f}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#115E59">{v_full:.3f}</text>'
        )
        parts.append(
            f'<rect x="{cx + 2:.1f}" y="{y_abl:.1f}" width="{bar_w}" height="{h_abl:.1f}" rx="3" fill="#F97316"/>'
        )
        parts.append(
            f'<text x="{cx + bar_w/2 + 2:.1f}" y="{y_abl - 6:.1f}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#C2410C">{v_abl:.3f}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{b_y0 + b_h + 20}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="500" fill="#1E293B">{gap_lbl}</text>'
        )

    blx, bly = b_x0 + b_w - 216, b_y0 + 8
    parts.append(
        f'<rect x="{blx}" y="{bly}" width="210" height="52" rx="6" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(f'<rect x="{blx+12}" y="{bly+11}" width="14" height="10" rx="2" fill="#0F766E"/>')
    parts.append(
        f'<text x="{blx+32}" y="{bly+20}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#1E293B">Full 4.84M (window = 96)</text>'
    )
    parts.append(f'<rect x="{blx+12}" y="{bly+31}" width="14" height="10" rx="2" fill="#F97316"/>')
    parts.append(
        f'<text x="{blx+32}" y="{bly+40}" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" fill="#1E293B">Ablated tail (64→96 zeroed)</text>'
    )

    cx_147_abl = b_x0 + 1.5 * col_step + bar_w / 2 + 2
    y_147_abl = b_y0 + b_h - (0.1952 / b_max) * b_h - 24
    box_x, box_y = b_x0 + 255, b_y0 + 104
    parts.append(
        f'<rect x="{box_x}" y="{box_y}" width="215" height="48" rx="8" fill="#FFF7ED" stroke="#FB923C" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{box_x + 107.5}" y="{box_y + 20}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#9A3412">−0.491 BPB (−71.6%)</text>'
    )
    parts.append(
        f'<text x="{box_x + 107.5}" y="{box_y + 38}" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" fill="#9A3412">when grown tail zeroed</text>'
    )
    parts.append(
        f'<path d="M {box_x + 30} {box_y + 48} Q {cx_147_abl + 55} {y_147_abl - 60} {cx_147_abl + 4:.1f} {y_147_abl:.1f}" fill="none" stroke="#EA580C" stroke-width="2" marker-end="url(#arrow)"/>'
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("design/v8_260k_causal_ablation.svg"))
    args = parser.parse_args()
    build_svg(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
