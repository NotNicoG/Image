"""Generate a synthetic "person showing sheets of paper to a camera" video for testing.

Each page is held with handheld wobble and a focus that drifts in and out, with a
blurry swap between pages. The schedule (which page and how blurry, per frame) is
returned so tests can check the picker chose well.
"""

from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
WORDS = ("invoice total amount due receipt account number statement balance payment "
         "reference customer address delivery order quantity item description price "
         "signature date agreement between parties hereby terms notice period monthly "
         "rent deposit landlord tenant insurance policy claim cover premium renewal "
         "meeting agenda minutes action owner deadline budget forecast quarter").split()


def render_page(seed: int, size=(620, 860), worksheet: bool = False) -> np.ndarray:
    """worksheet=True gives every page the same header, footer and fonts (like pages of one
    assignment), so only the body differs."""
    rng = random.Random(seed)
    img = Image.new("RGB", size, (250, 249, 245))
    d = ImageDraw.Draw(img)
    if worksheet:
        title, body = ImageFont.truetype(FONT_BOLD, 34), ImageFont.truetype(FONT, 17)
        d.text((40, 36), "MATH 101 HOMEWORK 7", font=title, fill=(15, 15, 20))
        d.text((40, 84), "Name: ____________   Date: ________   Show all work", font=body, fill=(25, 25, 30))
        d.line([40, 112, size[0] - 40, 112], fill=(20, 20, 20), width=2)
        d.text((40, size[1] - 40), "Department of Mathematics - Fall term - do not write below",
               font=body, fill=(25, 25, 30))
        y, size = 128, (size[0], size[1] - 30)
    else:
        title = ImageFont.truetype(FONT_BOLD, rng.choice([30, 36, 42]))
        body = ImageFont.truetype(FONT, rng.choice([15, 17, 19]))
        d.text((40, 36), " ".join(rng.sample(WORDS, 3)).upper(), font=title, fill=(15, 15, 20))
        y = 110
    while y < size[1] - 50:
        if rng.random() < 0.12:
            y += 22
            continue
        line = " ".join(rng.choices(WORDS, k=rng.randint(4, 9)))
        d.text((40 + rng.choice([0, 0, 30]), y), line[:60], font=body, fill=(25, 25, 30))
        y += body.size + 9
    if seed % 2 and not worksheet:
        d.rectangle([380, 30, 580, 90], outline=(20, 20, 20), width=3)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _background(rng: np.random.Generator) -> np.ndarray:
    base = np.full((H, W, 3), (40, 70, 110), np.uint8)  # brown desk
    noise = rng.normal(0, 12, (H // 4, W // 4, 1)).astype(np.float32)
    noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    bg = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(bg, (30, 500), (220, 690), (30, 30, 160), -1)   # static clutter
    cv2.circle(bg, (1150, 120), 70, (160, 90, 30), -1)
    return bg


def make_video(path: str, order=(0, 1, 2, 3, 0), hold_s=2.4, swap_s=0.7, seed=1, worksheet=False, fade=False):
    """Write the video; returns a list of (page_id or None, blur_sigma) per frame.

    fade=True replaces the blurry slide between pages with a crisp cross-fade (the two pages
    ghosted over each other) and makes the held pages slightly soft, so a ghosted in-between
    frame is tempting for a picker that only looks at sharpness.
    """
    rng = np.random.default_rng(seed)
    pages = {p: render_page(100 + p, worksheet=worksheet) for p in set(order)}
    bg = _background(rng)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    schedule = []
    hold, swap = int(hold_s * FPS), int(swap_s * FPS)
    prev_clean = bg

    for shown, pid in enumerate(order):
        page = pages[pid]
        ph, pw = page.shape[:2]
        scale = rng.uniform(0.70, 0.78)
        cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-10, 10)
        phase = rng.uniform(0, 6.28, 4)
        sharp_at = rng.uniform(0.35, 0.75)          # focus is best at this point of the hold
        for f in range(swap + hold):
            in_swap = f < swap
            t = f / FPS
            ang = 3 * np.sin(1.3 * t + phase[0]) + (shown % 3 - 1) * 4
            dx = 14 * np.sin(1.7 * t + phase[1])
            dy = 10 * np.sin(2.1 * t + phase[2])
            persp = 0.00012 * np.sin(0.9 * t + phase[3])
            if in_swap and not fade:                  # page slides in from the right, fast
                dx += (1 - f / swap) ** 2 * 900
            M = cv2.getRotationMatrix2D((pw / 2, ph / 2), ang, scale)
            M = np.vstack([M, [0, 0, 1]])
            T = np.array([[1, 0, cx - pw / 2 + dx], [0, 1, cy - ph / 2 + dy], [persp, 0, 1]])
            Hm = T @ M
            frame = bg.copy()
            warped = cv2.warpPerspective(page, Hm, (W, H), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H))
            frame[mask > 127] = warped[mask > 127]

            clean = frame
            if in_swap and fade:
                sigma = 0.3
                a = (f + 1) / (swap + 1)
                frame = cv2.addWeighted(clean, a, prev_clean, 1 - a, 0)
            elif in_swap:
                sigma = 4.0
                k = np.zeros((1, 31), np.float32); k[:] = 1 / 31     # motion blur
                frame = cv2.filter2D(frame, -1, k)
            else:
                pos = (f - swap) / hold
                sigma = (0.9 + 3.0 * abs(pos - sharp_at)) if fade else (0.25 + 9.0 * abs(pos - sharp_at))
                prev_clean = clean
            frame = cv2.GaussianBlur(frame, (0, 0), sigma)
            frame = np.clip(frame + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8)
            out.write(frame)
            schedule.append((None if in_swap else pid, float(sigma)))
    out.release()
    return schedule


if __name__ == "__main__":
    import sys
    make_video(sys.argv[1] if len(sys.argv) > 1 else "synthetic.mp4")
