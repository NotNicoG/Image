import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pagepicker import extract_pages  # noqa: E402
from synth import make_video  # noqa: E402


def test_finds_each_page_once_and_picks_a_sharp_frame(tmp_path):
    video = str(tmp_path / "v.mp4")
    order = (0, 1, 2, 3, 0)          # page 0 is shown twice: must still be one result
    schedule = make_video(video, order=order)

    pages = extract_pages(video)

    picked = [schedule[p.frame_idx] for p in pages]
    assert [pid for pid, _ in picked] == [0, 1, 2, 3]
    for pid, sigma in picked:
        best_possible = min(s for q, s in schedule if q == pid)
        assert sigma <= best_possible + 0.35, f"page {pid}: picked blur {sigma:.2f}, best was {best_possible:.2f}"


def test_single_page(tmp_path):
    video = str(tmp_path / "v.mp4")
    schedule = make_video(video, order=(2,), seed=5)
    pages = extract_pages(video)
    assert len(pages) == 1
    assert schedule[pages[0].frame_idx][0] == 2


def test_pages_sharing_a_header_and_footer_stay_separate(tmp_path):
    video = str(tmp_path / "v.mp4")
    schedule = make_video(video, order=(0, 1, 2, 3, 4, 0), worksheet=True)
    pages = extract_pages(video)
    assert [schedule[p.frame_idx][0] for p in pages] == [0, 1, 2, 3, 4]


def test_ghosted_frames_between_pages_are_never_chosen(tmp_path):
    # Crisp cross-fades between slightly soft pages: the in-between frames are the sharpest
    # in the video, and must still not be picked or cause pages to be merged.
    video = str(tmp_path / "v.mp4")
    schedule = make_video(video, order=(0, 1, 2, 3), worksheet=True, seed=2, fade=True, hold_s=1.6)
    pages = extract_pages(video)
    assert [schedule[p.frame_idx][0] for p in pages] == [0, 1, 2, 3]
