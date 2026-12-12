"""README görsellerini makale figürlerinden üretir (tek kaynak: paper/figures/*.tex).

Her figür, makaledeki palet ve \\textwidth ile standalone olarak tectonic'te derlenir;
vektörel PDF, SVG ve 300 DPI PNG olarak assets/ altına yazılır.
Kullanım:  python assets/build_readme_figs.py [fig_hero fig_forest ...]
Gerekenler: tectonic, PyMuPDF (pip install pymupdf).
"""
import pathlib, shutil, subprocess, sys

import fitz  # PyMuPDF

WS = pathlib.Path(__file__).resolve().parent.parent
PAPER = WS / "paper"
OUT = WS / "assets"
FIGS = sys.argv[1:] or ["fig_hero", "fig_forest", "fig_ladder"]

WRAPPER = r"""\documentclass[border=8pt]{standalone}
\usepackage{fontspec}
\usepackage[turkish,shorthands=off]{babel}
\usepackage{xcolor}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{renkLA}{RGB}{0,84,159}
\definecolor{renkPLA}{RGB}{214,118,20}
\definecolor{renkCE}{RGB}{115,115,115}
\definecolor{renkNotr}{RGB}{30,30,30}
\setlength{\textwidth}{33pc}
\begin{document}
\input{figures/%s}
\end{document}
"""

for name in FIGS:
    tmp = PAPER / f"_readme_{name}.tex"
    tmp.write_text(WRAPPER % name, encoding="utf-8")
    try:
        subprocess.run(["tectonic", tmp.name], cwd=PAPER, check=True, capture_output=True)
        pdf = PAPER / f"_readme_{name}.pdf"
        shutil.move(pdf, OUT / f"{name}.pdf")
    finally:
        tmp.unlink(missing_ok=True)
    doc = fitz.open(OUT / f"{name}.pdf")
    page = doc[0]
    page.get_pixmap(dpi=300).save(OUT / f"{name}.png")
    (OUT / f"{name}.svg").write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
    print("yazıldı:", name, "(pdf, svg, png @300 DPI)")
