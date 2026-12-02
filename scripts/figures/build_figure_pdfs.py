#!/usr/bin/env python3
"""Compile framed A4 vector PDF decks (main.pdf, si.pdf, all.pdf) from individual figure PDFs.

Each page contains exactly one figure, centered horizontally and vertically inside
outer A4 page margins, with a clean header displaying ``FIG 1``, ``FIG 2``, ...
(or ``FIG S1``, ...) on the left and ``page / total`` on the right.

Usage:
    python scripts/figures/build_figure_pdfs.py
    python scripts/figures/build_figure_pdfs.py --fig-dir /path/to/figure_pdfs
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_SRC_DIR = Path("/Users/hiuyuting/Code/Matdicision/scratch/overleaf/figures")

MAIN_FIGURES = [(f"FIG {i}", f"fig{i}.pdf") for i in range(1, 6)]
SI_FIGURES = [(f"FIG S{i}", f"fig_s{i}.pdf") for i in range(1, 7)]

TEX_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[a4paper,left=13.5mm,right=13.5mm,top=24mm,bottom=18mm,headheight=14pt,headsep=8mm]{geometry}
\usepackage{graphicx}
\usepackage{fancyhdr}
\usepackage{helvet}
\usepackage{xcolor}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{headergrey}{HTML}{4A5568}
\definecolor{rulecol}{HTML}{CBD5E1}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.5pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulecol}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrulewidth}{0pt}
\begin{document}
"""


def build_deck_tex(items: list[tuple[str, Path]]) -> str:
    """Build LaTeX source for one-figure-per-page framed deck."""
    total = len(items)
    chunks = [TEX_PREAMBLE]
    for idx, (label, pdf_path) in enumerate(items, start=1):
        chunks.append(
            f"\\fancyhead[L]{{\\textbf{{\\large {label}}}}}"
            f"\\fancyhead[R]{{\\color{{headergrey}}\\small {idx} / {total}}}\n"
            "\\vspace*{\\fill}\n"
            "\\begin{center}\n"
            f"\\includegraphics[width=\\textwidth,height=0.94\\textheight,keepaspectratio]{{{pdf_path.as_posix()}}}\n"
            "\\end{center}\n"
            "\\vspace*{\\fill}\n"
        )
        if idx < total:
            chunks.append("\\newpage\n")
    chunks.append("\\end{document}\n")
    return "".join(chunks)


def compile_deck(items: list[tuple[str, Path]], out_pdf: Path) -> int:
    """Compile a LaTeX deck to PDF and return its verified page count."""
    missing = [str(p) for _, p in items if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source figure PDFs: {missing}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tex_path = tmp / "deck.tex"
        tex_path.write_text(build_deck_tex(items), encoding="utf-8")
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "deck.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {out_pdf.name}:\n{proc.stdout}\n{proc.stderr}")
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp / "deck.pdf", out_pdf)

    return len(PdfReader(str(out_pdf)).pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_SRC_DIR, help="Directory with fig*.pdf files")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for main/si/all.pdf")
    args = parser.parse_args()

    src = args.fig_dir.resolve()
    out = args.out_dir.resolve()

    main_items = [(label, src / fname) for label, fname in MAIN_FIGURES]
    si_items = [(label, src / fname) for label, fname in SI_FIGURES]

    for name, items in (("main.pdf", main_items), ("si.pdf", si_items), ("all.pdf", main_items + si_items)):
        pages = compile_deck(items, out / name)
        print(f"Built {out / name} ({pages} pages, {(out / name).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
