"""Typeset Claude's worked solutions with LaTeX, so equations look like written maths.

Used when `pdflatex` is installed (it is in the Docker image). Claude writes only the
document body (see SYSTEM); the preamble here supplies the packages and \\finalanswer.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

SYSTEM = (
    "Your reply is compiled with pdflatex into a PDF, so reply with LaTeX only: just the "
    "document body, with no \\documentclass, preamble, \\begin{document} or code fences, and "
    "no commentary outside the LaTeX.\n"
    "- Start each question with \\section*{...} holding just its number, e.g. "
    "\\section*{Question 2(a)}.\n"
    "- Put the restated question next, inside \\question{...}, which sets it apart in "
    "italics. Its argument is text, so put maths inside $...$; for multiple-choice options, "
    "end each one with \\\\ so they sit on separate lines. Do not put display environments "
    "or blank lines inside it.\n"
    "- Typeset all mathematics properly: $...$ inline, and align* (or \\[ ... \\]) for worked "
    "steps, one step per line, with real fractions, roots, integrals and so on.\n"
    "- Give each final answer as \\finalanswer{...}, which draws a box round it. Put only the "
    "answer itself there, without a label. Its argument is text, so put maths inside $...$ (use \\dfrac for "
    "fractions there). Do not put display environments inside it.\n"
    "- Available packages: amsmath, amssymb, array, xcolor. Use nothing else — no tikz, "
    "figures, siunitx, cancel or custom packages. Describe any diagram in words.\n"
    "- Escape special characters in ordinary text (\\%, \\$, \\&, \\_, \\#).\n"
    "The images are stills from a video of the pages, in the order they were shown."
)

_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,array,xcolor}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\allowdisplaybreaks
\setlength{\fboxsep}{6pt}
\newcommand{\question}[1]{\par\noindent\textit{#1}\par\medskip}
\newsavebox{\ansbox}
% A plain box drawn round the answer, the way it is done by hand: snug if it fits on a line.
\newcommand{\finalanswer}[1]{\par\smallskip\noindent\sbox{\ansbox}{#1}%
  \ifdim\wd\ansbox<\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax \fbox{\usebox{\ansbox}}%
  \else \fbox{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}{#1}}\fi\par\medskip}
% symbols Claude may type directly instead of as commands
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{00F7}{\ensuremath{\div}}
\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00B0}{\ensuremath{^\circ}}
\DeclareUnicodeCharacter{00B2}{\ensuremath{^2}}
\DeclareUnicodeCharacter{00B3}{\ensuremath{^3}}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\le}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\ge}}
\DeclareUnicodeCharacter{2260}{\ensuremath{\ne}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\to}}
\DeclareUnicodeCharacter{21D2}{\ensuremath{\Rightarrow}}
\DeclareUnicodeCharacter{221E}{\ensuremath{\infty}}
\DeclareUnicodeCharacter{221A}{\ensuremath{\surd}}
\DeclareUnicodeCharacter{03C0}{\ensuremath{\pi}}
\DeclareUnicodeCharacter{03B8}{\ensuremath{\theta}}
\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}
\DeclareUnicodeCharacter{03BC}{\ensuremath{\mu}}
\DeclareUnicodeCharacter{2705}{}
\begin{document}
@@HEADER@@
"""


_TEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def _header() -> str:
    """Top of the page, laid out like a typed homework hand-in. HOMEWORK_NAME is optional."""
    esc = lambda t: "".join(_TEX_ESCAPES.get(c, c) for c in t)   # noqa: E731
    name = os.environ.get("HOMEWORK_NAME", "").strip()
    course = os.environ.get("HOMEWORK_COURSE", "Macroeconomics of Inequality").strip()
    left = esc(name) if name else esc(course)
    right = esc(course) + r" \textemdash{} Homework" if name else "Homework"
    return r"\noindent " + left + r"\hfill " + right + r"\par\smallskip\hrule\medskip"


class LatexError(Exception):
    pass


def available() -> bool:
    return shutil.which("pdflatex") is not None


def _body(text: str) -> str:
    """Tolerate a reply that came wrapped in code fences or as a full document."""
    text = re.sub(r"^\s*```[a-zA-Z]*\s*\n", "", text.strip())
    text = re.sub(r"\n```\s*$", "", text)
    if r"\begin{document}" in text:
        text = text.split(r"\begin{document}", 1)[1]
    return text.split(r"\end{document}", 1)[0].strip()


def build_pdf(text: str, timeout_s: int = 90) -> bytes:
    with tempfile.TemporaryDirectory(prefix="tex_") as tmp:
        tex = Path(tmp) / "solutions.tex"
        tex.write_text(_PREAMBLE.replace("@@HEADER@@", _header()) + _body(text) + "\n\\end{document}\n", encoding="utf-8")
        # Shell escape off and file access confined to this folder: the content is model output.
        env = dict(os.environ, openin_any="p", openout_any="p")
        try:
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-no-shell-escape", tex.name],
                cwd=tmp, env=env, capture_output=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as e:
            raise LatexError("pdflatex timed out") from e
        pdf = Path(tmp) / "solutions.pdf"
        errors = [ln for ln in proc.stdout.decode("utf-8", "replace").splitlines() if ln.startswith("!")]
        if not pdf.exists() or pdf.stat().st_size < 1000:
            raise LatexError("; ".join(errors[:5]) or f"pdflatex exited {proc.returncode}")
        if errors:      # nonstopmode skips past errors; the PDF may have small gaps
            log.warning("LaTeX compiled with %d error(s): %s", len(errors), "; ".join(errors[:5]))
        return pdf.read_bytes()
