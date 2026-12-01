"""Lay Claude's worked solutions out as a PDF.

Claude writes a tiny line-based markup (see solver.SYSTEM):
    # Heading            a question heading
    >> text              a final answer, drawn in a highlighted box
    anything else        a line of working; blank lines separate paragraphs
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

FONT_DIR = Path(__file__).with_name("fonts")
BODY_PT, HEAD_PT, LINE_MM = 11, 14, 6.2


def _clean(line: str) -> str:
    """Drop stray Markdown emphasis, and characters the font can't draw (emoji etc.)."""
    line = re.sub(r"\*\*(.+?)\*\*", r"\1", line).replace("`", "")
    return line.replace("\t", "    ")


def build_pdf(text: str, title: str = "Solutions") -> bytes:
    pdf = FPDF(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_page()
    known = pdf.fonts["dejavu"].cmap if hasattr(pdf.fonts["dejavu"], "cmap") else None

    def write(s: str, **kw) -> None:
        if known is not None:
            s = "".join(c for c in s if ord(c) in known or c == " ")
        pdf.multi_cell(0, kw.pop("h", LINE_MM), s, new_x="LMARGIN", new_y="NEXT", **kw)

    pdf.set_font("DejaVu", "B", 18)
    write(title, h=9)
    pdf.ln(3)

    for raw in text.splitlines():
        line = _clean(raw.rstrip())
        if not line.strip():
            pdf.ln(LINE_MM * 0.5)
        elif line.startswith("#"):
            pdf.ln(2)
            pdf.set_font("DejaVu", "B", HEAD_PT)
            pdf.set_text_color(20, 50, 110)
            write(line.lstrip("#").strip(), h=7.5)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
        elif line.startswith(">>"):
            pdf.ln(1.5)
            pdf.set_font("DejaVu", "B", BODY_PT + 1)
            pdf.set_fill_color(255, 240, 130)
            pdf.set_draw_color(200, 160, 0)
            write("Final answer:  " + line[2:].strip(), h=8.5, fill=True, border=1, padding=(1.5, 3))
            pdf.ln(2.5)
        else:
            pdf.set_font("DejaVu", "", BODY_PT)
            indent = (len(line) - len(line.lstrip(" "))) * 1.6
            pdf.set_x(pdf.l_margin + min(indent, 40))
            write(line.strip())
    return bytes(pdf.output())
