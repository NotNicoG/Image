"""Pick the most readable still of each sheet of paper shown in a video.

Pipeline
--------
1. Sample the video a few times per second. For each sample, find the paper
   (largest bright, unsaturated blob), measure how sharp it is, and compute
   ORB features inside it.
2. Drop samples with almost no detail, out-of-focus samples, and samples where the
   picture is changing (pages being swapped, scrolled or faded into one another).
3. Group the remaining samples into pages: two samples show the same page if
   their features agree on a single homography. Showing a page twice still
   yields one group.
4. For each page, re-read the video around its best samples at full
   resolution and at every frame, and keep the sharpest one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

ANALYSIS_LONG_SIDE = 720   # frames are shrunk to this for analysis
TARGET_SAMPLE_FPS = 6.0
MAX_SAMPLES = 700          # longer videos are sampled more sparsely
ORB_FEATURES = 1200
RATIO_TEST = 0.75
MIN_INLIERS = 20           # homography inliers needed to call it the same page
MIN_INLIER_RATIO = 0.35
COVERAGE_GRID = 6          # the page is split into a 6x6 grid to check matches are spread out
MIN_COVERAGE = 0.5         # share of detailed grid cells that must contain matches
MIN_FEATURES = 60          # frames with fewer features are too blurry/empty to use
LOCAL_WINDOW_S = 1.5       # a frame is compared with others this close in time...
LOCAL_FEATURE_RATIO = 0.7  # ...and dropped if it has under this share of their detail
THUMB_W = 64               # size of the tiny copy used to measure change between frames
MIN_STILL_MOTION = 0.01    # change below this always counts as holding still
STILL_FACTOR = 3.0         # ...as does anything within this multiple of the video's calm level
STEADY_RATIO = 0.55        # a frame must match its neighbours this well, relative to the video's steady frames
MIN_PAGE_SECONDS = 0.3     # a page must be visible at least this long
REFINE_TOP = 3             # best samples per page to refine at full resolution


@dataclass
class Sample:
    frame_idx: int
    time_s: float
    sharpness: float
    score: float
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the frame
    pts: np.ndarray | None
    desc: np.ndarray | None
    thumb: np.ndarray | None = None          # tiny grayscale copy, for measuring change
    motion: float = 0.0                      # how much the picture differs from its neighbours (0-1)
    link: float = 0.0                        # share of its features also found in both neighbours


@dataclass
class Page:
    """One detected sheet of paper."""
    number: int
    frame_idx: int
    time_s: float
    image: np.ndarray            # full-resolution BGR still
    seconds_visible: float
    sharpness: float


@dataclass
class _Cluster:
    members: list[Sample] = field(default_factory=list)
    best: Sample | None = None
    last: Sample | None = None

    def add(self, s: Sample) -> None:
        self.members.append(s)
        self.last = s
        if self.best is None or s.score > self.best.score:
            self.best = s


# --------------------------------------------------------------------------
# per-frame analysis
# --------------------------------------------------------------------------

def _paper_mask(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Mask of the sheet of paper. Returns (mask, found); mask is all-ones if not found."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    val = cv2.GaussianBlur(hsv[..., 2], (5, 5), 0)
    thr, _ = cv2.threshold(val, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = ((val > thr) & (hsv[..., 1] < 90)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.ones((h, w), np.uint8)
    if not contours:
        return full, False
    biggest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(biggest)
    area = cv2.contourArea(hull) / float(h * w)
    if area < 0.06 or area > 0.97:
        return full, False
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask, True


def _sharpness(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    if mask is None:
        return float(lap.var())
    vals = lap[mask > 0]
    return float(vals.var()) if vals.size else 0.0


def _analyse(bgr_small: np.ndarray, orb: cv2.ORB, frame_idx: int, t: float) -> Sample:
    h, w = bgr_small.shape[:2]
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    mask, found = _paper_mask(bgr_small)
    # shrink a little so the paper edge itself doesn't count as "detail"
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8)) if found else mask
    sharp = _sharpness(gray, inner)

    x, y, bw, bh = cv2.boundingRect(mask)
    area = float(mask.sum()) / (h * w)
    score = sharp * np.sqrt(area)
    if found:
        # penalise pages running off the edge of the frame
        touching = sum([x <= 1, y <= 1, x + bw >= w - 1, y + bh >= h - 1])
        score *= (1.0, 0.9, 0.6, 0.4, 0.3)[touching]

    kps, desc = orb.detectAndCompute(gray, inner * 255)
    pts = np.float32([k.pt for k in kps]) if kps else None
    return Sample(frame_idx, t, sharp, float(score),
                  (x / w, y / h, (x + bw) / w, (y + bh) / h), pts, desc, _thumb(gray))


def _thumb(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(gray, (THUMB_W, THUMB_W), interpolation=cv2.INTER_AREA).astype(np.int16)


def _change(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean()) / 255.0


def _measure_motion(samples: list[Sample]) -> float:
    """Set each sample's motion (change versus the samples before and after) and return the
    level above which a frame counts as "in transition" rather than a held page."""
    for i, s in enumerate(samples):
        near = [samples[j] for j in (i - 1, i + 1) if 0 <= j < len(samples)]
        s.motion = max((_change(s.thumb, n.thumb) for n in near), default=0.0)
    # Hand shake sets the baseline; swapping, scrolling or fading between pages is far above it.
    calm = float(np.percentile([s.motion for s in samples], 40))
    return max(MIN_STILL_MOTION, STILL_FACTOR * calm)


def _shrink(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = ANALYSIS_LONG_SIDE / max(h, w)
    if s >= 1:
        return frame
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# page grouping
# --------------------------------------------------------------------------

_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def _coverage(pts: np.ndarray, inlier_pts: np.ndarray) -> float:
    """Fraction of the page's detailed areas (grid cells with features) that contain agreeing features."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)

    def cells(p: np.ndarray, min_count: int) -> set[int]:
        ij = np.minimum(((p - lo) / span * COVERAGE_GRID).astype(int), COVERAGE_GRID - 1)
        ids, counts = np.unique(ij[:, 0] * COVERAGE_GRID + ij[:, 1], return_counts=True)
        return set(ids[counts >= min_count].tolist())

    textured = cells(pts, 5)
    return len(textured & cells(inlier_pts, 1)) / max(len(textured), 1)


def _match(a: Sample, b: Sample) -> tuple[int, float]:
    """(inliers, coverage) of the best single-homography fit between two samples."""
    if a.desc is None or b.desc is None or len(a.desc) < MIN_INLIERS or len(b.desc) < MIN_INLIERS:
        return 0, 0.0
    good = [m[0] for m in _matcher.knnMatch(a.desc, b.desc, k=2)
            if len(m) == 2 and m[0].distance < RATIO_TEST * m[1].distance]
    if len(good) < MIN_INLIERS:
        return 0, 0.0
    src = a.pts[[m.queryIdx for m in good]]
    dst = b.pts[[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return 0, 0.0
    keep = inl.ravel().astype(bool)
    n = int(keep.sum())
    if n < MIN_INLIERS or n / len(good) < MIN_INLIER_RATIO:
        return 0, 0.0
    det = abs(np.linalg.det(H[:2, :2]))      # reject degenerate "collapse" fits
    if not 0.05 < det < 20:
        return 0, 0.0
    # Pages of one document often share a header or footer. Those match perfectly but only
    # in part of the page, so the agreement must be spread over the whole sheet.
    return n, min(_coverage(a.pts, src[keep]), _coverage(b.pts, dst[keep]))


def _same_page(a: Sample, b: Sample) -> bool:
    n, cov = _match(a, b)
    return n > 0 and cov >= MIN_COVERAGE


def _find_cluster(s: Sample, clusters: list[_Cluster], current: _Cluster | None) -> _Cluster | None:
    order = ([current] if current else []) + [c for c in clusters if c is not current]
    for c in order:
        if _same_page(s, c.best) or (c.last is not c.best and _same_page(s, c.last)):
            return c
    return None


def _group(samples: list[Sample]) -> list[_Cluster]:
    clusters: list[_Cluster] = []
    current: _Cluster | None = None
    for s in samples:
        c = _find_cluster(s, clusters, current)
        if c is None:
            c = _Cluster()
            clusters.append(c)
        c.add(s)
        current = c

    # merge groups that turned out to be the same page (e.g. a blurry start)
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if _same_page(clusters[i].best, clusters[j].best):
                    for m in clusters[j].members:
                        clusters[i].add(m)
                    clusters[i].members.sort(key=lambda m: m.frame_idx)
                    del clusters[j]
                    merged = True
                    break
            if merged:
                break
    return clusters


def _measure_links(samples: list[Sample]) -> float:
    """Set each sample's link (how strongly it matches the samples just before and after it)
    and return the level a frame must reach to count as part of a steadily held page.

    A page that is being held shows the same content from one sample to the next. A frame in
    the middle of a swap, scroll or fade does not, even when it looks sharp.
    """
    if len(samples) < 3:
        for s in samples:
            s.link = 1.0
        return 0.0
    pair = []
    for a, b in zip(samples, samples[1:]):
        n, cov = _match(a, b)
        pair.append(n if cov >= MIN_COVERAGE else 0)
    for i, s in enumerate(samples):
        near = [pair[j] for j in (i - 1, i) if 0 <= j < len(pair)]
        s.link = min(near) / max(1 if s.desc is None else len(s.desc), 1)
    return STEADY_RATIO * float(np.percentile([s.link for s in samples], 75))


def _usable(samples: list[Sample], still: float, steady: float) -> list[Sample]:
    """Keep only frames clear enough to recognise a page reliably.

    Dropped: frames with almost no detail (no paper, motion blur); frames with clearly less
    detail than others within a second or so (out of focus); and frames where the picture is
    changing (pages being swapped, scrolled or faded into one another). In-between frames can
    look sharp and resemble both neighbouring pages, so they must not be grouped or chosen.
    """
    counts = np.array([0 if s.desc is None else len(s.desc) for s in samples])
    times = np.array([s.time_s for s in samples])
    keep = []
    for i, s in enumerate(samples):
        lo, hi = np.searchsorted(times, [s.time_s - LOCAL_WINDOW_S, s.time_s + LOCAL_WINDOW_S])
        if (counts[i] >= MIN_FEATURES and counts[i] >= LOCAL_FEATURE_RATIO * counts[lo:hi].max()
                and s.motion <= still and s.link >= steady):
            keep.append(s)
    return keep


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

def extract_pages(
    video_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> list[Page]:
    """Return one sharp full-resolution still per sheet of paper, in order of first appearance."""
    say = progress or (lambda _msg: None)
    video_path = str(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open that file as a video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 240:
        fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps / TARGET_SAMPLE_FPS))
    if n_frames > 0:
        step = max(step, int(np.ceil(n_frames / MAX_SAMPLES)))
    sample_dt = step / fps

    # ---- pass 1: analyse sampled frames at low resolution
    say("Scanning the video…")
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    samples: list[Sample] = []
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                samples.append(_analyse(_shrink(frame), orb, idx, idx / fps))
        idx += 1
    cap.release()
    if not samples:
        raise ValueError("No frames could be read from that video.")

    # ---- group into pages
    say("Working out which pages are which…")
    still = _measure_motion(samples)
    steady = _measure_links(samples)
    clusters = _group(_usable(samples, still, steady))
    min_members = max(2, int(round(MIN_PAGE_SECONDS / sample_dt)))
    usable = sum(len(c.members) for c in clusters)
    for c in clusters:                      # logged so a missed page can be diagnosed afterwards
        kept = len(c.members) >= min_members
        log.info("  %s: %.1fs-%.1fs, %d samples%s", "page" if kept else "dropped",
                 c.members[0].time_s, c.members[-1].time_s, len(c.members),
                 "" if kept else " (seen too briefly)")
    clusters = [c for c in clusters if len(c.members) >= min_members]
    clusters.sort(key=lambda c: c.members[0].frame_idx)
    log.info("%.1fs video, %d samples (%d usable, stillness limit %.3f) -> %d pages",
             samples[-1].time_s, len(samples), usable, still, len(clusters))
    if not clusters:
        return []

    # ---- pass 2: full-resolution, every-frame search around each page's best samples
    say(f"Found {len(clusters)} page{'s' if len(clusters) != 1 else ''} — picking the sharpest frames…")
    member_idx = [{m.frame_idx for m in c.members} for c in clusters]
    wanted: dict[int, list[tuple[int, Sample]]] = {}
    for ci, c in enumerate(clusters):
        # Prefer samples from the middle of a hold (steady neighbours on both sides) over ones
        # at its edges, which sit next to a transition.
        inner = [m for m in c.members
                 if m.frame_idx - step in member_idx[ci] and m.frame_idx + step in member_idx[ci]]
        for s in sorted(inner or c.members, key=lambda m: m.score / (1 + (m.motion / still) ** 2),
                        reverse=True)[:REFINE_TOP]:
            # Only look at in-between frames on a side where the next sample is the same
            # steady page; beyond the edge of a hold, frames may be mid-transition.
            lo = s.frame_idx - step + 1 if s.frame_idx - step in member_idx[ci] else s.frame_idx
            hi = s.frame_idx + step - 1 if s.frame_idx + step in member_idx[ci] else s.frame_idx
            for f in range(max(0, lo), hi + 1):
                wanted.setdefault(f, []).append((ci, s))
    last_wanted = max(wanted)

    best: dict[int, tuple[float, int, np.ndarray]] = {}
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while idx <= last_wanted and cap.grab():
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape
                thumb = _thumb(gray)
                seen = set()
                for ci, s in wanted[idx]:
                    if ci in seen:
                        continue
                    seen.add(ci)
                    # Must still look like the held page it was sampled from, not a frame
                    # that has started moving or fading towards the next one.
                    if idx != s.frame_idx and _change(thumb, s.thumb) > still:
                        continue
                    x0, y0, x1, y1 = s.bbox
                    roi = gray[int(y0 * h):max(int(y1 * h), int(y0 * h) + 8),
                               int(x0 * w):max(int(x1 * w), int(x0 * w) + 8)]
                    # weight by the sample's framing score so a cut-off page doesn't win on sharpness alone
                    sc = _sharpness(roi) * (s.score / max(s.sharpness, 1e-6))
                    if ci not in best or sc > best[ci][0]:
                        best[ci] = (sc, idx, frame.copy())
        idx += 1
    cap.release()

    pages = []
    for ci, c in enumerate(clusters):
        if ci not in best:
            continue
        _, fidx, image = best[ci]
        pages.append(Page(
            number=len(pages) + 1,
            frame_idx=fidx,
            time_s=fidx / fps,
            image=image,
            seconds_visible=len(c.members) * sample_dt,
            sharpness=c.best.sharpness,
        ))
    return pages


def save_pages(pages: list[Page], out_dir: str | Path, jpeg_quality: int = 98) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in pages:
        path = out / f"page_{p.number:02d}.jpg"
        cv2.imwrite(str(path), p.image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        paths.append(path)
    return paths
