"""Send the extracted page stills to Claude and return its worked solutions (PDF markup, see SYSTEM)."""

from __future__ import annotations

import base64
import logging
import os

import anthropic
import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL = "claude-fable-5-2"
EFFORT = "high"
MAX_TOKENS = 64000
MAX_IMAGE_SIDE = 2576      # the most Claude reads per image: longest side, in pixels...
MAX_IMAGE_PIXELS = 3_750_000   # ...and total pixels. Larger images are sent in pieces.
TILE_OVERLAP = 0.12        # how much neighbouring pieces overlap, so no line is cut in half

PROMPT = (
    "Look at the attached questions. Solve them. Show all your work and your steps. "
    "Don't unnecessarily clutter the work. Highlight your final answer. "
    "Imagine this is a homework assignment.\n\n"
    "Every question is one of three kinds; work out which from the question and answer it "
    "accordingly:\n"
    "1. Multiple choice: give only the option to select, as its letter or number together "
    "with the option's text. No working and no explanation.\n"
    "2. True or false: state True or False, then explain why in a few sentences of ordinary "
    "prose. Use economic reasoning in words, not equations, unless the question clearly asks "
    "for a calculation or derivation.\n"
    "3. Longer calculation questions: show the full working as described below.\n"
    "The instructions about showing work, methods and intermediate algebra apply to the "
    "third kind only.\n\n"
    "The assignment is for an intermediate-level undergraduate economics course called "
    "Macroeconomics of Inequality. Solve each question the way a strong student in that course "
    "would, using the tools such a course teaches: algebra, basic single-variable calculus, "
    "graphs described in words, and economic reasoning. For optimization problems, substitute "
    "the constraint into the objective and take a first-order condition, or set a marginal "
    "rate of substitution equal to a price ratio; do not use Lagrangians, dynamic programming "
    "or other graduate-level machinery. If a question itself asks for a particular method, use "
    "that method. Where a result has an economic meaning, say what it is in a sentence.\n\n"
    "Write out the intermediate algebra instead of jumping to simplified results, so that "
    "each line follows from the one before by a single visible operation. For example, when "
    "taking a first-order condition: write the function being differentiated, then the "
    "derivative exactly as it comes out of differentiating, set equal to zero, and only then "
    "rearrange it one step per line. When substituting one equation into another, first write "
    "the expression with the substitution made and nothing simplified, then simplify on the "
    "following lines. A reader should never have to work out on scratch paper how one line "
    "became the next. This is the one place to be generous with lines; keep the prose brief.\n\n"
    "Write it as the student's own finished homework, ready to hand in: their working and "
    "answers in a plain, direct student voice (\"I substitute the budget constraint into "
    "utility\"), with short connecting phrases between steps. Leave out anything a student "
    "would not put on a hand-in: remarks addressed to a reader, tips, summaries, alternative "
    "methods, and notes about the images or about yourself.\n\n"
    "Head each question with just its number as it appears on the page (\"Question 2(a)\"). "
    "Directly under the heading, before the answer, restate the question exactly as it is "
    "written on the page: word for word, with its numbers and equations, and for multiple "
    "choice all of the options with their letters. Do not paraphrase or shorten it. If part of "
    "a question is unreadable in the image, copy what is legible and mark the gap with "
    "[illegible] rather than guessing."
)

# Used when LaTeX isn't installed: the reply is laid out by pdf_report.py, which understands
# this small markup. With LaTeX, latex_report.SYSTEM is used instead.
SYSTEM = (
    "Your reply is typeset into a PDF by a simple program, so write it in exactly this format:\n"
    "- Start each question with a heading line beginning with \"# \" (e.g. \"# Question 1: ...\").\n"
    "- Write the working as plain lines of text. Put each equation step on its own line, "
    "indented by four spaces.\n"
    "- Give each final answer on its own line beginning with \">> \"; that line is drawn in a "
    "box, so put only the answer itself there, without a label.\n"
    "- No Markdown, LaTeX, tables or emoji. Write math with Unicode symbols "
    "(×, ÷, ·, √, ², ₁, π, θ, ≤, ≈, →, ∫, Σ) and a/b for fractions, using brackets to keep "
    "it unambiguous.\n"
    "The images are stills from a video of the pages, in the order they were shown."
)


class SolveError(Exception):
    """A problem worth showing to the user as-is."""


def is_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _jpeg(image: np.ndarray) -> dict:
    # Near-lossless: top quality and no colour subsampling, so thin strokes stay crisp.
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 97,
                                           cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise SolveError("Could not encode a page image.")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode("ascii")}}


def _fits(h: int, w: int) -> bool:
    return max(h, w) <= MAX_IMAGE_SIDE and h * w <= MAX_IMAGE_PIXELS


def _page_blocks(image: np.ndarray, number: int) -> list[dict]:
    """Content blocks for one page, never giving Claude fewer pixels than the video had.

    Claude reads images up to MAX_IMAGE_SIDE / MAX_IMAGE_PIXELS and shrinks anything larger.
    A frame within that goes as it is. A larger one (4K video) goes as a shrunken overview plus
    overlapping full-resolution pieces, so no detail is lost.
    """
    h, w = image.shape[:2]
    if _fits(h, w):
        return [{"type": "text", "text": f"Page {number}:"}, _jpeg(image)]

    scale = min(MAX_IMAGE_SIDE / max(h, w), (MAX_IMAGE_PIXELS / (h * w)) ** 0.5)
    overview = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    rows = cols = 1
    while not _fits(int(h / rows * (1 + TILE_OVERLAP)) + 1, int(w / cols * (1 + TILE_OVERLAP)) + 1):
        if h / rows >= w / cols:
            rows += 1
        else:
            cols += 1
    blocks = [{"type": "text", "text": f"Page {number} (whole page, reduced):"}, _jpeg(overview)]
    th, tw = h / rows, w / cols
    for r in range(rows):
        for c in range(cols):
            y0 = max(0, int((r - TILE_OVERLAP / 2) * th)); y1 = min(h, int((r + 1 + TILE_OVERLAP / 2) * th))
            x0 = max(0, int((c - TILE_OVERLAP / 2) * tw)); x1 = min(w, int((c + 1 + TILE_OVERLAP / 2) * tw))
            blocks.append({"type": "text", "text": f"Page {number}, full-detail piece row {r + 1} of {rows}, "
                                                   f"column {c + 1} of {cols} (pieces overlap slightly):"})
            blocks.append(_jpeg(image[y0:y1, x0:x1]))
    return blocks


async def solve(images: list[np.ndarray], client: anthropic.AsyncAnthropic | None = None,
                system: str = SYSTEM) -> str:
    """Ask Claude to solve the questions on the pages. Returns its reply text."""
    client = client or anthropic.AsyncAnthropic()
    content: list[dict] = []
    for i, image in enumerate(images, 1):
        content.extend(_page_blocks(image, i))
        log.info("page %d sent to Claude at %dx%d", i, image.shape[1], image.shape[0])
    content.append({"type": "text", "text": PROMPT})

    try:
        # Streamed because a high-effort answer can take minutes; we only need the final message.
        async with client.beta.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            output_config={"effort": EFFORT},
            system=system,
            messages=[{"role": "user", "content": content}],
            # If the model's safety filter declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            message = await stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise SolveError("Claude rejected the API key — check ANTHROPIC_API_KEY.") from e
    except anthropic.RateLimitError as e:
        raise SolveError("Claude is rate-limiting this account right now. Try again in a minute.") from e
    except anthropic.APIStatusError as e:
        log.error("Claude API error %s: %s", e.status_code, e.message)
        raise SolveError(f"Claude returned an error ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise SolveError("Could not reach Claude (network problem).") from e

    text = "\n".join(b.text for b in message.content if b.type == "text").strip()
    if message.stop_reason == "refusal":
        raise SolveError("Claude declined to answer this one.")
    if not text:
        raise SolveError("Claude returned an empty reply.")
    if message.stop_reason == "max_tokens":
        text += "\n\n(Reply cut off: it hit the length limit.)"
    log.info("Claude replied: model=%s in=%d out=%d tokens",
             message.model, message.usage.input_tokens, message.usage.output_tokens)
    return text


def split_for_telegram(text: str, limit: int = 4000) -> list[str]:
    """Split text into chunks under Telegram's 4096-character message limit, at paragraph/line breaks."""
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks
