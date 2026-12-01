"""Telegram bot: send it a video of some sheets of paper, get back the sharpest still of each.

Configuration (environment variables, or a .env file next to this script):
  TELEGRAM_BOT_TOKEN   required – from @BotFather
  ANTHROPIC_API_KEY    optional – if set, the pages are also sent to Claude to be solved
  ALLOWED_USER_IDS     optional – comma-separated Telegram user ids allowed to use the bot
  TELEGRAM_API_ID      optional – with TELEGRAM_API_HASH (both from https://my.telegram.org),
  TELEGRAM_API_HASH               lets the bot take videos over 20 MB
  MAX_VIDEO_MB         optional – largest video accepted when the two above are set (default 300)
  TELEGRAM_API_URL     optional – base URL of a self-hosted Bot API server (another way past 20 MB)
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path

from telegram import InputMediaDocument, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

import big_download
import latex_report
import pdf_report
import solver
from pagepicker import extract_pages, save_pages

log = logging.getLogger("pagepicker.bot")

CLOUD_DOWNLOAD_LIMIT = 20 * 1024 * 1024   # Telegram's hosted Bot API won't serve bigger files to bots

HELP = (
    "📄 Send me a video of you showing some sheets of paper.\n\n"
    "I'll work out how many different pages there are and send back the most "
    "readable still of each one, as full-quality image files. Then I'll have "
    "Claude solve the questions on them and send you the worked answers as a PDF.\n\n"
    "Tips: hold each page steady for a second or two, fill the frame with it, "
    "and avoid glare.\n\n"
    "For the sharpest text, pick the highest quality when sending: Telegram shrinks videos "
    "by default, and I can only work with what arrives. Each still's caption shows its size."
)


def _load_dotenv() -> None:
    env = Path(__file__).with_name(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _allowed_ids() -> set[int]:
    raw = os.environ.get("ALLOWED_USER_IDS", "")
    return {int(x) for x in raw.replace(" ", "").split(",") if x}


def _caption(page) -> str:
    h, w = page.image.shape[:2]
    return f"Page {page.number} (at {page.time_s:.1f}s, {w}×{h})"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP)


async def whoami(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(f"Your Telegram user id is {update.effective_user.id}")


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    allowed = context.bot_data["allowed"]
    if allowed and update.effective_user.id not in allowed:
        await msg.reply_text("Sorry, this bot is private.")
        return

    media = msg.video or msg.video_note or msg.animation or msg.document
    if media is None:
        return
    size = media.file_size or 0
    big = size > CLOUD_DOWNLOAD_LIMIT and not context.bot_data["local_api"]
    if big and not big_download.is_configured():
        await msg.reply_text(
            f"That video is {size / 1e6:.0f} MB, and this bot is currently limited to 20 MB. "
            "To lift the limit, add TELEGRAM_API_ID and TELEGRAM_API_HASH (see the README). "
            "Until then, send a shorter clip."
        )
        return
    max_mb = int(os.environ.get("MAX_VIDEO_MB", "300"))
    if size > max_mb * 1024 * 1024:
        await msg.reply_text(f"That video is {size / 1e6:.0f} MB; the limit is {max_mb} MB. Send a shorter clip.")
        return

    status = await msg.reply_text("Got it — downloading…")

    async def set_status(text: str) -> None:
        try:
            await status.edit_text(text)
        except TelegramError:
            pass

    loop = asyncio.get_running_loop()

    def progress(text: str) -> None:           # called from the worker thread
        asyncio.run_coroutine_threadsafe(set_status(text), loop)

    with tempfile.TemporaryDirectory(prefix="pagepicker_") as tmp:
        tmp_path = Path(tmp)
        video_path = tmp_path / "video"
        try:
            if big:
                last = [0.0]

                async def on_progress(done: int, total: int) -> None:
                    now = loop.time()
                    if now - last[0] > 3:          # Telegram limits how often a message can be edited
                        last[0] = now
                        await set_status(f"Downloading… {done / 1e6:.0f} of {total / 1e6:.0f} MB")

                await big_download.download(context.bot.token, msg.chat_id, msg.chat.type == "private",
                                            msg.message_id, video_path, on_progress)
            else:
                tg_file = await media.get_file()
                await tg_file.download_to_drive(video_path)
            async with context.bot_data["busy"]:      # one video at a time; it's CPU heavy
                await msg.chat.send_action(ChatAction.UPLOAD_DOCUMENT)
                pages = await asyncio.to_thread(extract_pages, video_path, progress)
                paths = await asyncio.to_thread(save_pages, pages, tmp_path / "out")
        except (ValueError, big_download.BigDownloadError) as e:
            await set_status(f"⚠️ {e}")
            return
        except Exception:
            log.exception("processing failed")
            await set_status("⚠️ Something went wrong processing that video.")
            return

        if not pages:
            await set_status(
                "I couldn't find any pages in that video. Try holding each sheet steady "
                "for a second or two, in good light."
            )
            return

        n = len(pages)
        await set_status(f"Found {n} page{'s' if n != 1 else ''} — sending…")
        # sent as documents so Telegram doesn't recompress them
        for i in range(0, n, 10):
            batch = list(zip(pages[i:i + 10], paths[i:i + 10]))
            if len(batch) == 1:
                page, path = batch[0]
                with open(path, "rb") as fh:
                    await msg.reply_document(fh, filename=path.name,
                                             caption=_caption(page))
            else:
                handles = [open(path, "rb") for _, path in batch]
                try:
                    await msg.reply_media_group([
                        InputMediaDocument(fh, filename=path.name,
                                           caption=_caption(page))
                        for fh, (page, path) in zip(handles, batch)
                    ])
                finally:
                    for fh in handles:
                        fh.close()
        plural = "s" if n != 1 else ""
        if not solver.is_configured():
            await set_status(f"✅ {n} page{plural} found. (Set ANTHROPIC_API_KEY to have Claude solve them.)")
            return

        await set_status(f"✅ {n} page{plural} found — Claude is solving them, this can take a few minutes…")
        try:
            # With LaTeX installed, Claude writes LaTeX and equations are properly typeset;
            # otherwise it writes a plain-text format that needs no extra software.
            use_latex = latex_report.available()
            answer = await solver.solve(
                [p.image for p in pages],
                system=latex_report.SYSTEM if use_latex else solver.SYSTEM)
        except solver.SolveError as e:
            await set_status(f"✅ {n} page{plural} found.\n⚠️ {e}")
            return
        except Exception:
            log.exception("solve failed")
            await set_status(f"✅ {n} page{plural} found.\n⚠️ Something went wrong asking Claude.")
            return
        try:
            builder = latex_report.build_pdf if use_latex else pdf_report.build_pdf
            pdf = await asyncio.to_thread(builder, answer)
            await msg.reply_document(pdf, filename="solutions.pdf", caption="Worked solutions")
        except Exception:
            log.exception("PDF failed; sending the answer as text instead")
            for chunk in solver.split_for_telegram(answer):
                await msg.reply_text(chunk)
        await set_status(f"✅ {n} page{plural} found and solved.")


async def handle_other(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP)


def main() -> None:
    _load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN (get one from @BotFather on Telegram).")

    builder = (Application.builder().token(token)
               .read_timeout(120).write_timeout(120).media_write_timeout(300))
    api_url = os.environ.get("TELEGRAM_API_URL")
    if api_url:
        builder = (builder.base_url(f"{api_url.rstrip('/')}/bot")
                   .base_file_url(f"{api_url.rstrip('/')}/file/bot"))
    app = builder.build()
    app.bot_data.update(allowed=_allowed_ids(), local_api=bool(api_url), busy=asyncio.Lock())

    video_filter = (filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION
                    | filters.Document.VIDEO)
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("whoami", whoami))
    app.add_handler(MessageHandler(video_filter, handle_video))
    app.add_handler(MessageHandler(~filters.COMMAND, handle_other))

    log.info("Bot running. Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
