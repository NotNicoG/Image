# Page Picker

A Telegram bot. You send it a video of yourself showing a few sheets of paper;
it works out which pages are which and sends back the single most readable
still of each one. It then sends those stills to Claude (Fable 5.2, high
effort) with a "solve these questions, show your work" prompt and sends you
Claude's worked solutions as a PDF.

## Set it up (about 5 minutes)

1. **Create the bot.** In Telegram, message [@BotFather](https://t.me/BotFather),
   send `/newbot`, pick a name, and copy the token it gives you.
2. **Configure.**
   ```bash
   cp .env.example .env      # then paste your token into .env
   ```
   For the solving step, also put an Anthropic API key in `.env` as
   `ANTHROPIC_API_KEY` (create one at <https://platform.claude.com>; usage is
   billed to that account). Without a key the bot just returns the stills.
3. **Run.**
   ```bash
   pip install -r requirements.txt
   python bot.py
   ```
   or with Docker:
   ```bash
   docker build -t pagepicker . && docker run --env-file .env pagepicker
   ```
4. Open your bot in Telegram and send it a video.

The bot uses long polling, so it runs anywhere with outbound internet (laptop,
Raspberry Pi, a small VPS) — no public URL or webhook needed. It has to be
running to answer.

To keep it private, send `/whoami` to the bot and put your id in
`ALLOWED_USER_IDS` in `.env`.

## Filming tips

- Hold each page reasonably steady for a second or two.
- Fill most of the frame with the page; avoid glare.
- Showing the same page twice is fine — you get it back once.
- **Resolution:** the bot never shrinks frames. Stills are taken at the video's
  full resolution and sent to Claude that way (frames larger than Claude's
  per-image limit, e.g. 4K, are sent as overlapping full-detail pieces). The
  loss happens earlier: Telegram compresses videos when you send them. In the
  send screen, choose the highest quality setting, or send the video as a
  *file* if it is under 20 MB. Each still's caption shows the size that
  arrived (e.g. 1920×1080).
- Telegram only lets bots download files up to **20 MB**. Videos sent the
  normal way are compressed by Telegram and usually fit (roughly a minute);
  for bigger ones, run a [local Bot API server](https://github.com/tdlib/telegram-bot-api)
  and set `TELEGRAM_API_URL`.

## Without Telegram

```bash
python -m pagepicker my_video.mp4 -o stills/
```

## How it works

`pagepicker/extract.py`, plain OpenCV, no cloud services:

1. Sample ~6 frames per second. In each, find the paper (largest bright,
   unsaturated region), measure its sharpness (variance of the Laplacian) and
   compute ORB features inside it.
2. Ignore frames that can't be trusted: almost no detail (motion blur), out of
   focus, or mid-transition. A frame only counts if it clearly matches the
   samples just before and after it, so a frame caught between two pages
   (scrolling, swapping, one page ghosted over another) is never used, even if
   it looks sharp.
3. Group frames into pages: two frames show the same page if their features
   fit one homography. This is what distinguishes pages and de-duplicates
   repeats.
4. For each page, re-scan *every* frame around its best samples at full
   resolution and keep the sharpest, with a penalty for pages cut off by the
   frame edge. Only frames from inside a steady hold are considered.

Stills are sent as files rather than photos so Telegram doesn't recompress them.

### The Claude step

`solver.py` sends all the stills in one request, in the order shown, followed
by the prompt (`PROMPT` at the top of the file — edit it there).

The answer comes back as `solutions.pdf`: a heading per question, the working,
and each final answer in a highlighted box. How it is typeset depends on where
the bot runs:

- **With LaTeX installed** (`pdflatex`; the Docker image includes it): Claude
  writes LaTeX and `latex_report.py` compiles it, so equations look like
  written maths — stacked fractions, roots, integrals.
- **Without LaTeX** (a plain `pip install` on your own machine): Claude writes
  a simple text format and `pdf_report.py` lays it out, with maths as Unicode
  symbols (x², √, a/b).

If the PDF can't be built, the answer is sent as text instead. A reply can take
a few minutes.

### Known limits

- Pages that are identical apart from small details (the same form filled in
  differently) may be treated as one page.
- Blank or nearly blank sheets don't have enough detail to be recognised.
- Stills are whole video frames; they are not cropped or de-skewed.
- Tuned and tested on synthetic footage (`tests/`); thresholds live at the top
  of `extract.py` if real videos need adjusting.

## Tests

```bash
pip install pytest pillow
pytest tests
```

The tests render a fake handheld video (wobble, drifting focus, blurry page
swaps, one page shown twice) and check that each page comes back exactly once
and that the chosen frame is the sharpest available.
