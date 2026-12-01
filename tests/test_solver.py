import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import solver  # noqa: E402


class FakeClient:
    """Stands in for AsyncAnthropic; records the request and returns a canned message."""

    def __init__(self, stop_reason="end_turn", text="x = 4\n✅ Final answer: 4"):
        self.kwargs = None
        self._msg = SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            stop_reason=stop_reason, model="m", usage=SimpleNamespace(input_tokens=1, output_tokens=1))
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.kwargs = kwargs
        outer = self

        class Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get_final_message(self):
                return outer._msg
        return Ctx()


def test_request_shape_and_reply():
    client = FakeClient()
    big = np.full((3000, 4000, 3), 200, np.uint8)
    small = np.full((720, 1280, 3), 200, np.uint8)
    out = asyncio.run(solver.solve([big, small], client=client))
    assert out.endswith("Final answer: 4")
    k = client.kwargs
    assert k["model"] == "claude-fable-5-2" and k["output_config"] == {"effort": "high"}
    assert "thinking" not in k and "temperature" not in k
    content = k["messages"][0]["content"]
    assert content[-1]["text"] == solver.PROMPT
    sizes = [_size(b) for b in content if b["type"] == "image"]
    # the 1280x720 frame goes untouched; the 4000x3000 one as an overview plus full-detail pieces
    assert sizes[-1] == (1280, 720)
    assert all(max(w, h) <= solver.MAX_IMAGE_SIDE and w * h <= solver.MAX_IMAGE_PIXELS for w, h in sizes)
    pieces = sizes[1:-1]
    assert len(pieces) >= 4 and sum(w * h for w, h in pieces) >= 4000 * 3000


def _size(block):
    import base64
    import cv2
    img = cv2.imdecode(np.frombuffer(base64.b64decode(block["source"]["data"]), np.uint8), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def test_frames_within_the_limit_are_not_resized():
    for shape in ((1080, 1920, 3), (1920, 1080, 3), (720, 1280, 3)):
        blocks = solver._page_blocks(np.full(shape, 128, np.uint8), 1)
        assert len(blocks) == 2 and _size(blocks[1]) == (shape[1], shape[0])


def test_refusal_is_reported():
    try:
        asyncio.run(solver.solve([np.zeros((10, 10, 3), np.uint8)], client=FakeClient("refusal", "")))
    except solver.SolveError as e:
        assert "declined" in str(e)
    else:
        raise AssertionError("expected SolveError")


def test_split_respects_limit_and_keeps_text():
    text = "\n\n".join(f"Question {i}: " + "work " * 150 for i in range(20))
    chunks = solver.split_for_telegram(text)
    assert len(chunks) > 1 and all(len(c) <= 4000 for c in chunks)
    assert "".join(c.replace("\n", "").replace(" ", "") for c in chunks) == text.replace("\n", "").replace(" ", "")
    assert solver.split_for_telegram("short") == ["short"]


def test_pdf_builds_with_math_and_emoji():
    import pdf_report
    text = "# Question 1: x² − 4 = 0\n    x = ±√4\n>> x = ±2 ✅\n\n" + "\n".join(f"line {i} ∫₀^π" for i in range(120))
    pdf = pdf_report.build_pdf(text)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000


def test_latex_pdf_builds_and_tolerates_fences_and_errors():
    import latex_report
    import pytest
    if not latex_report.available():
        pytest.skip("pdflatex not installed")
    body = ("```latex\n\\section*{Question 1}\n\\begin{align*}x &= \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}\\end{align*}\n"
            "Typed × and a \\badcommand.\n\\finalanswer{$x = \\dfrac{1}{2}$}\n```")
    pdf = latex_report.build_pdf(body)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000
    with pytest.raises(latex_report.LatexError):
        latex_report.build_pdf("\\input{/etc/passwd}")
