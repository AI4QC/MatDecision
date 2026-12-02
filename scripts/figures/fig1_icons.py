#!/usr/bin/env python3
"""Auto-synced 4x-supersampled transparent icons for Figure 1 modules.

Whenever COLOR_1..COLOR_4 or COLOR_GREY changes (via figure_style.py, CLI flags,
or environment variables), `ensure_fig1_icons()` automatically regenerates the
9 PNG badges in `figures/assets/fig1_icons/` to match the active palette.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

import matplotlib.colors as mcolors
from PIL import Image, ImageDraw

from style import (
    BAR_FILL_WEIGHT,
    DECISION_BLUE,
    DECISION_SKY,
    DECISION_SLATE,
    FUSION_RED,
    GNN_GREEN,
    GNN_SAGE,
    GNN_TEAL,
    LLM_PLUM,
    LLM_VIOLET,
    NEUTRAL_SLATE,
    ROOT,
    current_palette,
    ps,
    soft_fill,
)

ICON_DIR = ROOT / "figures" / "assets" / "fig1_icons"
PALETTE_STAMP = ICON_DIR / ".palette.json"
REQUIRED_ICONS = (
    "icon_prompt.png",
    "icon_crystal_graph.png",
    "icon_llm_badge.png",
    "icon_decision_encoder.png",
    "icon_direct_logits.png",
    "icon_gnn_encoder.png",
    "icon_linear_fusion.png",
    "icon_frozen_lock.png",
    "icon_temp_scale.png",
)


def _deep_hex(col: str) -> str:
    """Return hex color string for ps.deep(col)."""
    return mcolors.to_hex(ps.deep(col))


def _trim_and_pad(im: Image.Image, target_long: int = 512, pad_frac: float = 0.04) -> Image.Image:
    """Trim transparent margin and scale cleanly while preserving aspect ratio."""
    bbox = im.getbbox()
    if bbox is not None:
        im = im.crop(bbox)
    w, h = im.size
    pad = max(4, int(round(max(w, h) * pad_frac)))
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    canvas.paste(im, (pad, pad), im)
    cw, ch = canvas.size
    scale = target_long / max(cw, ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    return canvas.resize((nw, nh), Image.Resampling.LANCZOS)


def _draw_arrow_h(
    d: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y: int,
    shaft_h: int,
    head_w: int,
    head_h: int,
    fill: str,
) -> None:
    """Draw a right-pointing filled vector arrow."""
    sx1 = x1 - head_w
    d.rectangle([x0, y - shaft_h // 2, sx1, y + shaft_h // 2], fill=fill)
    d.polygon([(x1, y), (sx1, y - head_h // 2), (sx1, y + head_h // 2)], fill=fill)


def make_prompt_badge() -> Path:
    """Crisp structured prompt card icon in DECISION_BLUE."""
    W, H = 1800, 2048
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_b = _deep_hex(DECISION_BLUE)
    stroke = 64

    d.rounded_rectangle([80, 80, W - 80, H - 80], radius=180, fill="#FFFFFF", outline=dark_b, width=stroke)
    d.rounded_rectangle([80, 80, W - 80, 520], radius=180, fill=soft_fill(DECISION_BLUE, BAR_FILL_WEIGHT), outline=dark_b, width=stroke)
    d.rectangle([80, 340, W - 80, 520], fill=soft_fill(DECISION_BLUE, BAR_FILL_WEIGHT))
    d.line([(80, 520), (W - 80, 520)], fill=dark_b, width=stroke)
    d.rounded_rectangle([240, 250, 1080, 350], radius=50, fill="#FFFFFF")

    rows = [
        (760, DECISION_BLUE, 1460),
        (1040, DECISION_SKY, 1200),
        (1320, DECISION_BLUE, 1380),
    ]
    for ry, col, rx1 in rows:
        d.rounded_rectangle([240, ry - 48, 336, ry + 48], radius=24, fill=col)
        d.rounded_rectangle([420, ry - 44, rx1, ry + 44], radius=36, fill=soft_fill(col, BAR_FILL_WEIGHT))

    d.rounded_rectangle([240, 1560, 820, 1780], radius=110, fill=DECISION_BLUE, outline=dark_b, width=44)
    d.ellipse([610, 1595, 780, 1745], fill="#FFFFFF")
    d.rounded_rectangle([980, 1560, 1560, 1780], radius=110, fill=soft_fill(DECISION_SKY, 0.22), outline=dark_b, width=44)
    d.ellipse([1015, 1595, 1185, 1745], fill=DECISION_SKY, outline=dark_b, width=32)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_prompt.png"
    out_im.save(out)
    return out


def make_crystal_graph_badge() -> Path:
    """Crisp unit-cell + bond-angle crystal graph icon using Color 1 & Color 2."""
    W, H = 2048, 1560
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_g = _deep_hex(GNN_GREEN)
    lw = 52

    f = [(190, 560), (920, 560), (920, 1340), (190, 1340)]
    b = [(520, 220), (1250, 220), (1250, 1000), (520, 1000)]
    ext_top = (1650, 440)
    ext_mid = (1860, 790)
    ext_bot = (1650, 1140)

    for p0, p1 in [(b[0], b[3]), (b[3], b[2]), (f[3], b[3])]:
        for t in range(5):
            u0, u1 = t / 5.0 + 0.03, (t + 0.6) / 5.0
            x0 = int(p0[0] + (p1[0] - p0[0]) * u0)
            y0 = int(p0[1] + (p1[1] - p0[1]) * u0)
            x1 = int(p0[0] + (p1[0] - p0[0]) * u1)
            y1 = int(p0[1] + (p1[1] - p0[1]) * u1)
            d.line([(x0, y0), (x1, y1)], fill=GNN_SAGE, width=44)

    solid_edges = [
        (f[0], f[1]), (f[1], f[2]), (f[2], f[3]), (f[3], f[0]),
        (b[0], b[1]), (b[1], b[2]),
        (f[0], b[0]), (f[1], b[1]), (f[2], b[2]),
        (b[1], ext_top), (b[2], ext_bot), (ext_top, ext_mid), (ext_bot, ext_mid),
    ]
    for p0, p1 in solid_edges:
        d.line([p0, p1], fill=dark_g, width=lw)

    arc_r = 250
    d.arc(
        [ext_mid[0] - arc_r, ext_mid[1] - arc_r, ext_mid[0] + arc_r, ext_mid[1] + arc_r],
        start=132,
        end=228,
        fill=DECISION_BLUE,
        width=58,
    )

    nodes = [
        (b[0], soft_fill(GNN_GREEN, 0.55)),
        (b[3], soft_fill(GNN_GREEN, 0.55)),
        (b[1], DECISION_BLUE),
        (b[2], DECISION_BLUE),
        (f[0], GNN_GREEN),
        (f[1], soft_fill(GNN_GREEN, 0.72)),
        (f[2], DECISION_BLUE),
        (f[3], GNN_GREEN),
        (ext_top, soft_fill(GNN_GREEN, 0.72)),
        (ext_bot, soft_fill(GNN_GREEN, 0.72)),
        (ext_mid, DECISION_BLUE),
    ]
    r = 128
    for (nx, ny), col in nodes:
        d.ellipse([nx - r, ny - r, nx + r, ny + r], fill=col, outline=dark_g, width=42)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_crystal_graph.png"
    out_im.save(out)
    return out


def make_llm_badge() -> Path:
    """Crisp token card badge in LLM_VIOLET (Color 4)."""
    W, H = 1600, 2048
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_v = _deep_hex(LLM_VIOLET)
    stroke = 72

    d.rounded_rectangle(
        [120, 100, W - 120, H - 100],
        radius=240,
        fill=soft_fill(LLM_VIOLET, 0.35),
        outline=dark_v,
        width=stroke,
    )
    d.rounded_rectangle(
        [320, 420, W - 320, 680],
        radius=70,
        fill=LLM_PLUM,
        outline=dark_v,
        width=60,
    )
    d.rounded_rectangle([320, 960, W - 320, 1060], radius=50, fill=dark_v)
    d.rounded_rectangle([320, 1300, 1020, 1400], radius=50, fill=dark_v)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_llm_badge.png"
    out_im.save(out)
    return out


def make_decision_encoder_badge() -> Path:
    """Crisp 3-stage funneling decision encoder in DECISION_BLUE (Color 1)."""
    W, H = 2048, 1780
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_b = _deep_hex(DECISION_SLATE)
    lw = 56

    d.line([(470, 180), (760, 390)], fill=dark_b, width=lw)
    d.line([(470, 1600), (760, 1390)], fill=dark_b, width=lw)
    d.line([(1090, 390), (1340, 560)], fill=dark_b, width=lw)
    d.line([(1090, 1390), (1340, 1220)], fill=dark_b, width=lw)

    for i in range(3):
        y0 = 130 + i * 510
        d.rounded_rectangle([120, y0, 480, y0 + 490], radius=72, fill=soft_fill(DECISION_BLUE, 0.48), outline=dark_b, width=48)
    for i in range(3):
        y0 = 350 + i * 365
        d.rounded_rectangle([740, y0, 1100, y0 + 345], radius=64, fill=soft_fill(DECISION_BLUE, 0.76), outline=dark_b, width=48)
    for i in range(3):
        y0 = 525 + i * 250
        d.rounded_rectangle([1320, y0, 1640, y0 + 230], radius=52, fill=DECISION_BLUE, outline=dark_b, width=46)

    _draw_arrow_h(d, 1630, 1980, H // 2, shaft_h=120, head_w=240, head_h=340, fill=dark_b)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_decision_encoder.png"
    out_im.save(out)
    return out


def make_borderless_direct_logits() -> Path:
    """Crisp borderless solid logit bars in DECISION_BLUE (Color 1)."""
    W, H = 2048, 1620
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    base_col = _deep_hex(DECISION_BLUE)
    col_tall = soft_fill(DECISION_BLUE, BAR_FILL_WEIGHT)
    col_short = soft_fill(DECISION_BLUE, 0.45)

    y_base = int(0.90 * H)
    bh = int(0.055 * H)
    d.rectangle([int(0.18 * W), int(0.10 * H), int(0.46 * W), y_base - bh // 2], fill=col_tall)
    d.rectangle([int(0.56 * W), int(0.52 * H), int(0.84 * W), y_base - bh // 2], fill=col_short)
    d.rounded_rectangle(
        [int(0.06 * W), y_base - bh // 2, int(0.94 * W), y_base + bh // 2],
        radius=bh // 2,
        fill=base_col,
    )

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_direct_logits.png"
    out_im.save(out)
    return out


def make_gnn_encoder_badge() -> Path:
    """Crisp message-passing Crystal GNN icon in GNN_GREEN (Color 2)."""
    S = 2048
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_g = _deep_hex(GNN_GREEN)

    cx, cy = S // 2, int(0.55 * S)
    orbit_r = 680
    ring_r = 520
    for deg in range(0, 360, 18):
        d.arc(
            [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
            start=deg,
            end=deg + 10,
            fill=GNN_SAGE,
            width=36,
        )

    angles_deg = [-90, 30, 150]
    neighbors = [
        (int(cx + orbit_r * math.cos(math.radians(a))), int(cy + orbit_r * math.sin(math.radians(a))))
        for a in angles_deg
    ]
    for nx, ny in neighbors:
        d.line([(nx, ny), (cx, cy)], fill=dark_g, width=64)
        ux = (cx - nx) / orbit_r
        uy = (cy - ny) / orbit_r
        px, py = -uy, ux
        mx = nx + 0.54 * (cx - nx)
        my = ny + 0.54 * (cy - ny)
        tip = (int(mx + 75 * ux), int(my + 75 * uy))
        w1 = (int(mx - 65 * ux + 85 * px), int(my - 65 * uy + 85 * py))
        w2 = (int(mx - 65 * ux - 85 * px), int(my - 65 * uy - 85 * py))
        d.polygon([tip, w1, w2], fill=dark_g)

    nr = 225
    for (nx, ny), col in zip(
        neighbors,
        [soft_fill(GNN_GREEN, 0.72), soft_fill(GNN_GREEN, 0.56), soft_fill(GNN_GREEN, 0.72)],
    ):
        d.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=col, outline=dark_g, width=48)

    cr = 275
    d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=GNN_GREEN, outline=dark_g, width=54)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_gnn_encoder.png"
    out_im.save(out)
    return out


def make_linear_fusion_badge() -> Path:
    """Crisp feature-concatenation fusion icon (Color 1 + Color 2 -> Color 3)."""
    W, H = 2048, 1320
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_b = _deep_hex(DECISION_BLUE)
    dark_g = _deep_hex(GNN_GREEN)
    dark_r = _deep_hex(FUSION_RED)

    d.rounded_rectangle([60, 90, 760, 380], radius=64, fill="#FFFFFF", outline=dark_b, width=46)
    for i, c in enumerate([DECISION_SKY, DECISION_BLUE, DECISION_SLATE, DECISION_BLUE]):
        x0 = 115 + i * 152
        d.rounded_rectangle([x0, 140, x0 + 132, 330], radius=22, fill=c)

    d.rounded_rectangle([60, 940, 760, 1230], radius=64, fill="#FFFFFF", outline=dark_g, width=46)
    for i, c in enumerate([GNN_SAGE, GNN_GREEN, GNN_TEAL, GNN_GREEN]):
        x0 = 115 + i * 152
        d.rounded_rectangle([x0, 990, x0 + 132, 1180], radius=22, fill=c)

    cx, cy = 980, H // 2
    d.line([(760, 235), (cx, 235), (cx, 380)], fill=dark_b, width=52)
    d.polygon([(cx, 445), (cx - 75, 345), (cx + 75, 345)], fill=dark_b)
    d.line([(760, 1085), (cx, 1085), (cx, 940)], fill=dark_g, width=52)
    d.polygon([(cx, 875), (cx - 75, 975), (cx + 75, 975)], fill=dark_g)

    pr = 185
    d.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=FUSION_RED, outline=dark_r, width=48)
    d.rectangle([cx - 95, cy - 26, cx + 95, cy + 26], fill="#FFFFFF")
    d.rectangle([cx - 26, cy - 95, cx + 26, cy + 95], fill="#FFFFFF")

    _draw_arrow_h(d, cx + pr + 20, 1380, cy, shaft_h=52, head_w=115, head_h=165, fill=dark_r)

    y_base = 1130
    d.rectangle([1440, 250, 1665, y_base - 24], fill=soft_fill(FUSION_RED, BAR_FILL_WEIGHT))
    d.rectangle([1725, 650, 1950, y_base - 24], fill=soft_fill(FUSION_RED, 0.48))
    d.rounded_rectangle([1390, y_base - 26, 2000, y_base + 26], radius=26, fill=dark_r)

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_linear_fusion.png"
    out_im.save(out)
    return out


def make_frozen_lock_badge() -> Path:
    """Crisp closed padlock icon in NEUTRAL_SLATE (Color Grey)."""
    W, H = 1600, 2048
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark_s = _deep_hex(NEUTRAL_SLATE)

    cx = W // 2
    sh_r = 390
    sh_top = 180
    d.rounded_rectangle(
        [cx - sh_r, sh_top, cx + sh_r, 1120],
        radius=sh_r,
        fill=(0, 0, 0, 0),
        outline=dark_s,
        width=135,
    )
    d.rounded_rectangle(
        [200, 840, W - 200, H - 160],
        radius=190,
        fill=soft_fill(NEUTRAL_SLATE, BAR_FILL_WEIGHT),
        outline=dark_s,
        width=72,
    )
    kr = 115
    ky = 1260
    d.ellipse([cx - kr, ky - kr, cx + kr, ky + kr], fill="#FFFFFF")
    d.polygon([(cx - 55, ky + 40), (cx + 55, ky + 40), (cx + 85, 1600), (cx - 85, 1600)], fill="#FFFFFF")

    out_im = _trim_and_pad(im, target_long=512)
    out = ICON_DIR / "icon_frozen_lock.png"
    out_im.save(out)
    return out


def make_temp_scale_badge() -> Path:
    """Crisp temperature-scaling calibration badge in Color 1 & Color 2."""
    S = 2048
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    dark_blue = _deep_hex(DECISION_BLUE)
    cx = int(0.30 * S)
    tw = int(0.11 * S)
    top_y = int(0.14 * S)
    bot_y = int(0.66 * S)
    bulb_r = int(0.165 * S)
    bulb_cy = int(0.75 * S)
    stroke = int(0.042 * S)

    d.rounded_rectangle(
        [cx - tw - stroke // 2, top_y - stroke // 2, cx + tw + stroke // 2, bot_y + stroke // 2],
        radius=tw + stroke // 2,
        fill="#FFFFFF",
        outline=dark_blue,
        width=stroke,
    )
    d.ellipse(
        [cx - bulb_r, bulb_cy - bulb_r, cx + bulb_r, bulb_cy + bulb_r],
        fill="#FFFFFF",
        outline=dark_blue,
        width=stroke,
    )
    inner_tw = int(0.62 * tw)
    d.rectangle([cx - inner_tw, int(0.32 * S), cx + inner_tw, bulb_cy], fill="#FFFFFF")
    d.rounded_rectangle(
        [cx - inner_tw // 2, int(0.28 * S), cx + inner_tw // 2, bulb_cy],
        radius=inner_tw // 2,
        fill=DECISION_BLUE,
    )
    inner_br = bulb_r - stroke - int(0.015 * S)
    d.ellipse(
        [cx - inner_br, bulb_cy - inner_br, cx + inner_br, bulb_cy + inner_br],
        fill=GNN_GREEN,
    )

    for frac in (0.26, 0.38, 0.50):
        ty = int(frac * S)
        d.line(
            [(cx + tw + stroke // 2, ty), (cx + tw + stroke // 2 + int(0.06 * S), ty)],
            fill=dark_blue,
            width=int(0.032 * S),
        )

    rx0 = int(0.55 * S)
    rx1 = int(0.92 * S)
    trk_h = int(0.045 * S)
    knob_r = int(0.075 * S)
    sliders = [
        (0.28, 0.78, DECISION_BLUE, soft_fill(DECISION_BLUE, 0.55)),
        (0.52, 0.64, soft_fill(DECISION_BLUE, 0.55), GNN_GREEN),
        (0.76, 0.84, DECISION_BLUE, GNN_GREEN),
    ]
    for y_f, kx_f, trk_col, knob_col in sliders:
        sy = int(y_f * S)
        d.rounded_rectangle([rx0, sy - trk_h // 2, rx1, sy + trk_h // 2], radius=trk_h // 2, fill=trk_col)
        kx = int(kx_f * S)
        d.ellipse([kx - knob_r, sy - knob_r, kx + knob_r, sy + knob_r], fill=knob_col, outline=dark_blue, width=int(0.028 * S))

    out_im = _trim_and_pad(im, target_long=512).resize((512, 512), Image.Resampling.LANCZOS)
    out = ICON_DIR / "icon_temp_scale.png"
    out_im.save(out)
    return out


def ensure_fig1_icons(force: bool = False) -> List[Path]:
    """Ensure all 9 Figure 1 icons exist and match the active 5-color palette."""
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    sig = {**current_palette(), "BAR_FILL_WEIGHT": BAR_FILL_WEIGHT}
    if not force and PALETTE_STAMP.exists() and all((ICON_DIR / n).exists() for n in REQUIRED_ICONS):
        try:
            cached = json.loads(PALETTE_STAMP.read_text(encoding="utf-8"))
            if cached == sig:
                return [ICON_DIR / n for n in REQUIRED_ICONS]
        except Exception:
            pass

    paths = [
        make_prompt_badge(),
        make_crystal_graph_badge(),
        make_llm_badge(),
        make_decision_encoder_badge(),
        make_borderless_direct_logits(),
        make_gnn_encoder_badge(),
        make_linear_fusion_badge(),
        make_frozen_lock_badge(),
        make_temp_scale_badge(),
    ]
    PALETTE_STAMP.write_text(json.dumps(sig, indent=2), encoding="utf-8")
    return paths


if __name__ == "__main__":
    out_paths = ensure_fig1_icons(force=True)
    print(f"[OK] Generated {len(out_paths)} Figure 1 icons in {ICON_DIR}")
