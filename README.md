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
2. Ignore frames with almost no detail (page swaps, motion blur).
3. Group frames into pages: two frames show the same page if their features
   fit one homography. This is what distinguishes pages and de-duplicates
   repeats.
4. For each page, re-scan *every* frame around its best samples at full
   resolution and keep the sharpest, with a penalty for pages cut off by the
   frame edge.

Stills are sent as files rather than photos so Telegram doesn't recompress them.

### The Claude step

`solver.py` sends all the stills in one request, in the order shown, followed
by the prompt (`PROMPT` at the top of the file — edit it there). Claude is told
to answer in a small line-based format, which `pdf_report.py` lays out as
`solutions.pdf`: a heading per question, the working, and each final answer in a
highlighted box. Math is written with Unicode symbols (x², √, ∫, a/b) rather
than typeset equations. If the PDF can't be built, the answer is sent as text
instead. A reply can take a few minutes.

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
