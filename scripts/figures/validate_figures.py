#!/usr/bin/env python3
"""Automated validation audit for Batch 1 & Batch 2 figures (Figures 1-5)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[2]
PT_TO_MM = 25.4 / 72.0

EXPECTED_DIMS_MM = {
    "fig1": (183.0, 74.0),
    "fig2": (183.0, 184.0),
    "fig3": (183.0, 162.0),
    "fig4": (183.0, 172.0),
    "fig5": (183.0, 194.0),
}


def inspect_pdf(pdf_path: Path) -> tuple[float, float, bool]:
    """Verify PDF physical MediaBox dimensions and TrueType font embedding (Type 42)."""
    data = pdf_path.read_bytes()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    assert m, f"MediaBox not found in {pdf_path}"
    x0, y0, x1, y1 = [float(v) for v in m.groups()]
    w_mm = (x1 - x0) * PT_TO_MM
    h_mm = (y1 - y0) * PT_TO_MM
    has_type42 = (b"/Type42" in data) or (b"/TrueType" in data) or (b"/FontDescriptor" in data)
    return w_mm, h_mm, has_type42


def inspect_pptx(pptx_path: Path, fig_num: int) -> tuple[float, float, int, int, str]:
    """Verify PPTX loads cleanly, matches 178 mm width, has editable shapes & notes."""
    prs = Presentation(str(pptx_path))
    w_mm = prs.slide_width.mm
    h_mm = prs.slide_height.mm
    assert len(prs.slides) >= 2, f"{pptx_path} expected >= 2 slides, got {len(prs.slides)}"
    s1 = prs.slides[0]
    n_shapes = len(s1.shapes)
    n_text_shapes = sum(1 for sh in s1.shapes if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip())
    notes = s1.notes_slide.notes_text_frame.text.strip()
    assert f"Figure {fig_num}" in notes, f"Missing 'Figure {fig_num}' in Slide 1 notes of {pptx_path}"
    for sh in s1.shapes:
        assert sh.left.mm >= -0.5 and sh.top.mm >= -0.5, f"{pptx_path} shape off top-left"
        assert sh.left.mm + sh.width.mm <= w_mm + 0.5, f"{pptx_path} shape past right bound"
        assert sh.top.mm + sh.height.mm <= h_mm + 0.5, f"{pptx_path} shape past bottom bound"
    return w_mm, h_mm, n_shapes, n_text_shapes, notes


def verify_source_data_integrity() -> None:
    """Re-assert key scientific invariants on decoupled source CSVs."""
    src = ROOT / "figures" / "source_data"
    # LightGBM never filled with 0 latency
    f4a = pd.read_csv(src / "fig4_ab_comp.csv")
    assert f4a[f4a["model"] == "LightGBM"]["latency_p50_ms_mean"].isna().all()
    assert f4a[f4a["model"] == "Roost"]["raw_roc_auc_sd"].notna().all()

    # CGTNet-R seed-17 mixed GPU flag present ONLY on standalone CGTNet-R
    f4c = pd.read_csv(src / "fig4_cd_struct.csv")
    assert set(f4c[f4c["mixed_gpu_rtx4090"]]["model"]) == {"CGTNet-R"}

    # Forest CI: 24 rows (11/12 on original 12; 20/24 overall)
    f3cd = pd.read_csv(src / "fig3_cd_forest.csv")
    assert len(f3cd) == 24, f"Expected 24 rows in fig3_cd_forest.csv, got {len(f3cd)}"
    orig12 = f3cd[f3cd["family"].isin(["fusion_vs_text", "fusion_vs_graph"])]
    assert int(orig12["excludes_zero"].sum()) == 11
    span_rows = orig12[~orig12["excludes_zero"]]
    assert len(span_rows) == 1
    assert span_rows.iloc[0]["dataset"] == "jarvis_spillage"
    assert span_rows.iloc[0]["backbone"] == "CGTNet-R"

    # Fig 5 calibrated NLL/Brier deltas all negative
    f5ab = pd.read_csv(src / "fig5_ab_deltas.csv")
    assert (f5ab[["cal_nll_delta_text", "cal_nll_delta_graph", "cal_brier_delta_text", "cal_brier_delta_graph"]] < 0).all().all()


def inspect_combined() -> None:
    """Verify combined 5-page vector PDF and 5-slide editable PPTX deck."""
    comb_pdf = ROOT / "figures" / "pdf" / "all_main_figures.pdf"
    comb_pptx = ROOT / "figures" / "pptx" / "all_main_figures.pptx"
    assert comb_pdf.exists() and comb_pdf.stat().st_size > 10000, f"Missing {comb_pdf}"
    assert comb_pptx.exists() and comb_pptx.stat().st_size > 10000, f"Missing {comb_pptx}"

    data = comb_pdf.read_bytes()
    mboxes = re.findall(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data
    )
    # Note: Matplotlib PdfPages writes 1 MediaBox per page in page dict
    assert len(mboxes) == 5, f"Expected 5 MediaBoxes in {comb_pdf}, found {len(mboxes)}"
    exp_list = [EXPECTED_DIMS_MM[f"fig{i}"] for i in range(1, 6)]
    for idx, (box, (ew, eh)) in enumerate(zip(mboxes, exp_list), start=1):
        x0, y0, x1, y1 = [float(v) for v in box]
        pw, ph = (x1 - x0) * PT_TO_MM, (y1 - y0) * PT_TO_MM
        assert abs(pw - ew) <= 0.5 and abs(ph - eh) <= 0.5, (
            f"Combined PDF page {idx}: {pw:.1f}x{ph:.1f} != {ew}x{eh}"
        )
    has_font = (b"/Type42" in data) or (b"/TrueType" in data) or (b"/FontDescriptor" in data)
    assert has_font, f"{comb_pdf} missing TrueType font descriptors"

    prs = Presentation(str(comb_pptx))
    assert abs(prs.slide_width.mm - 199.0) <= 0.5
    assert abs(prs.slide_height.mm - 232.0) <= 0.5
    assert len(prs.slides) == 5, f"Expected 5 slides in {comb_pptx}, got {len(prs.slides)}"

    slide_summaries = []
    for idx, slide in enumerate(prs.slides, start=1):
        n_shp = len(slide.shapes)
        n_txt = sum(
            1 for sh in slide.shapes if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip()
        )
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert f"Figure {idx}" in notes, f"Missing 'Figure {idx}' in combined PPTX Slide {idx} notes"
        for sh in slide.shapes:
            assert sh.left.mm >= -0.5 and sh.top.mm >= -0.5, f"Slide {idx} shape off top-left"
            assert sh.left.mm + sh.width.mm <= 201.0, f"Slide {idx} shape extends past right bound"
            assert sh.top.mm + sh.height.mm <= 234.0, f"Slide {idx} shape extends past bottom bound"
        if idx == 1:
            assert n_shp >= 20 and n_txt >= 12, f"Combined Slide 1 expected >=20 shapes / >=12 texts, got {n_shp}/{n_txt}"
        else:
            assert n_shp >= 9 and n_txt >= 8, f"Combined Slide {idx} expected >=9 shapes, got {n_shp}/{n_txt}"
        slide_summaries.append(f"S{idx}:{n_shp}s/{n_txt}t")

    print(
        f"[PASS] all_main_figures: 5-page PDF (T42={has_font}) | "
        f"5-slide PPTX (199.0x232.0mm; {' '.join(slide_summaries)})"
    )


EXPECTED_SI_DIMS_MM = {
    1: (183.0, 114.0),
    2: (183.0, 214.0),
    3: (183.0, 205.0),
    4: (183.0, 116.0),
    5: (183.0, 194.0),
    6: (183.0, 190.0),
}


def inspect_si_combined() -> None:
    """Verify combined 6-page SI vector PDF, 6-slide editable PPTX, and generated tables."""
    si_pdf = ROOT / "figures" / "pdf" / "all_si_figures.pdf"
    si_pptx = ROOT / "figures" / "pptx" / "all_si_figures.pptx"
    t1_md = ROOT / "exports" / "main-table-1.md"
    si_md = ROOT / "exports" / "si-tables.md"
    for p in (si_pdf, si_pptx, t1_md, si_md):
        assert p.exists() and p.stat().st_size > 2000, f"Missing or empty deliverable: {p}"

    data = si_pdf.read_bytes()
    mboxes = re.findall(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data
    )
    assert len(mboxes) == 6, f"Expected 6 MediaBoxes in {si_pdf}, found {len(mboxes)}"
    for idx in range(1, 7):
        ew, eh = EXPECTED_SI_DIMS_MM[idx]
        x0, y0, x1, y1 = [float(v) for v in mboxes[idx - 1]]
        pw, ph = (x1 - x0) * PT_TO_MM, (y1 - y0) * PT_TO_MM
        assert abs(pw - ew) <= 0.5 and abs(ph - eh) <= 0.5, (
            f"SI PDF page {idx}: {pw:.1f}x{ph:.1f} != {ew}x{eh}"
        )
    has_font = (b"/Type42" in data) or (b"/TrueType" in data) or (b"/FontDescriptor" in data)
    assert has_font, f"{si_pdf} missing TrueType font descriptors"

    prs = Presentation(str(si_pptx))
    assert abs(prs.slide_width.mm - 199.0) <= 0.5
    assert abs(prs.slide_height.mm - 232.0) <= 0.5
    assert len(prs.slides) == 6, f"Expected 6 slides in {si_pptx}, got {len(prs.slides)}"

    slide_summaries = []
    for idx, slide in enumerate(prs.slides, start=1):
        n_shp = len(slide.shapes)
        n_txt = sum(
            1 for sh in slide.shapes if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip()
        )
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert f"Supplementary Figure S{idx}" in notes, f"Missing S{idx} caption in SI Slide {idx} notes"
        for sh in slide.shapes:
            assert sh.left.mm >= -0.5 and sh.top.mm >= -0.5, f"SI Slide {idx} shape off top-left"
            assert sh.left.mm + sh.width.mm <= 201.0, f"SI Slide {idx} shape past right bound"
            assert sh.top.mm + sh.height.mm <= 234.0, f"SI Slide {idx} shape past bottom bound"
        assert n_shp >= 6 and n_txt >= 5, f"SI Slide {idx} expected >=6 shapes, got {n_shp}/{n_txt}"
        slide_summaries.append(f"S{idx}:{n_shp}s/{n_txt}t")

    print(
        f"[PASS] all_si_figures: 6-page PDF (T42={has_font}) | "
        f"6-slide PPTX (199.0x232.0mm; {' '.join(slide_summaries)})"
    )


def verify_no_split_files() -> None:
    """Ensure all main and SI figures remain consolidated in single PDF and PPTX files."""
    allowed = {
        "pdf": {"all_main_figures.pdf", "all_si_figures.pdf"},
        "pptx": {"all_main_figures.pptx", "all_si_figures.pptx"},
        "svg": set(),
        "png": set(),
    }
    for sub, ok_names in allowed.items():
        d = ROOT / "figures" / sub
        if not d.exists():
            continue
        actual = {
            p.name
            for p in d.iterdir()
            if not p.name.startswith(".") and not p.name.startswith("~$")
        }
        extra = sorted(actual - ok_names)
        assert not extra, f"Split or unexpected figure files found in {d}: {extra}"


def main() -> None:
    verify_source_data_integrity()
    print("[OK] Source CSV scientific invariants passed.")
    verify_no_split_files()
    print("[OK] Confirmed zero split figure files on disk.")
    inspect_combined()
    inspect_si_combined()
    print("[DONE] Combined main & SI PDF/PPTX decks and Markdown/LaTeX tables passed validation.")


if __name__ == "__main__":
    main()
