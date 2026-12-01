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
MAX_IMAGE_SIDE = 2576      # larger frames are shrunk before upload; plenty for reading text

PROMPT = (
    "Look at the attached questions. Solve them. Show all your work and your steps. "
    "Don't unnecessarily clutter the work. Highlight your final answer. "
    "Imagine this is a homework assignment."
)

# Used when LaTeX isn't installed: the reply is laid out by pdf_report.py, which understands
# this small markup. With LaTeX, latex_report.SYSTEM is used instead.
SYSTEM = (
    "Your reply is typeset into a PDF by a simple program, so write it in exactly this format:\n"
    "- Start each question with a heading line beginning with \"# \" (e.g. \"# Question 1: ...\").\n"
    "- Write the working as plain lines of text. Put each equation step on its own line, "
    "indented by four spaces.\n"
    "- Give each final answer on its own line beginning with \">> \"; that line is drawn in a "
    "highlighted box, so put only the answer itself there, without the words \"Final answer\".\n"
    "- No Markdown, LaTeX, tables or emoji. Write math with Unicode symbols "
    "(×, ÷, ·, √, ², ₁, π, θ, ≤, ≈, →, ∫, Σ) and a/b for fractions, using brackets to keep "
    "it unambiguous.\n"
    "The images are stills from a video of the pages, in the order they were shown."
)


class SolveError(Exception):
    """A problem worth showing to the user as-is."""


def is_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _encode(image: np.ndarray) -> str:
    h, w = image.shape[:2]
    scale = MAX_IMAGE_SIDE / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise SolveError("Could not encode a page image.")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


async def solve(images: list[np.ndarray], client: anthropic.AsyncAnthropic | None = None,
                system: str = SYSTEM) -> str:
    """Ask Claude to solve the questions on the pages. Returns its reply text."""
    client = client or anthropic.AsyncAnthropic()
    content: list[dict] = []
    for i, image in enumerate(images, 1):
        content.append({"type": "text", "text": f"Page {i}:"})
        content.append({"type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(image)}})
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
