"""Render the poster's display equation(s) with LaTeX (tectonic) -> transparent PNG in figures/.

Math font: newtxmath (Times-style), so that inline math on the poster can use Times New Roman italic.
Usage: python3 tools/render_equation.py   (needs tectonic; PYTHONPATH must include fitz)
Prints the natural size so the slot can be sized at a given point scale.
"""
import json
import subprocess
import sys
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
TECTONIC = "/ddn/scratch/nyu/awg4562/tools/depth-paper-tex/tectonic"
WORK = Path("/tmp/awg_eq")
PAL = json.loads((ROOT / "LAYOUT.json").read_text())["palette"]

EQUATIONS = {
    # Paper eq. (guide), alpha in the "guided" color.
    "eq_guide": r"\hat y_i \;=\; \operatorname*{arg\,max}_{v\in C_i}\,"
                r"\Big\{\ell_{12,i}(v)+\textcolor{guided}{\alpha}\big[\ell_{12,i}(v)-\ell_{d,i}(v)\big]\Big\}",
}

TEMPLATE = r"""\documentclass[border=1pt]{standalone}
\usepackage{newtxtext,newtxmath}
\usepackage{amsmath}
\usepackage{xcolor}
\definecolor{navy}{HTML}{%s}
\definecolor{guided}{HTML}{%s}
\begin{document}
\color{navy}$\displaystyle %s$
\end{document}
"""


def main():
    WORK.mkdir(exist_ok=True)
    for name, body in EQUATIONS.items():
        tex = WORK / f"{name}.tex"
        tex.write_text(TEMPLATE % (PAL["navy"].lstrip("#"), PAL["guided"].lstrip("#"), body))
        subprocess.run([TECTONIC, "--chatter", "minimal", "--outdir", str(WORK), str(tex)], check=True)
        doc = fitz.open(WORK / f"{name}.pdf")
        page = doc[0]
        w, h = page.rect.width, page.rect.height  # pt at 10 pt font size
        pix = page.get_pixmap(matrix=fitz.Matrix(1200 / 72, 1200 / 72), alpha=True)
        out = ROOT / "figures" / f"{name}.png"
        pix.save(out)
        print(f"{out.name}: natural {w:.2f} x {h:.2f} pt at 10 pt; png {pix.width}x{pix.height}")


if __name__ == "__main__":
    sys.exit(main())
