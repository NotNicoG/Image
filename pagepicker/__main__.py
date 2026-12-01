"""Command line use:  python -m pagepicker video.mp4 -o stills/"""

import argparse
import logging
import sys

from .extract import extract_pages, save_pages


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract the most readable still of each page shown in a video.")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default="stills", help="output directory (default: stills/)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    pages = extract_pages(args.video, progress=lambda m: print(m, file=sys.stderr))
    if not pages:
        print("No pages found.", file=sys.stderr)
        return 1
    for page, path in zip(pages, save_pages(pages, args.out)):
        print(f"{path}  (page {page.number}, from {page.time_s:.1f}s, visible ~{page.seconds_visible:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
