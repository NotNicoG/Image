"""Download videos larger than the Bot API's 20 MB limit.

Telegram's ordinary bot interface refuses to hand bots files over 20 MB. Its full client
interface has no such limit, and a bot can log in there too with the same token plus an
"API ID" and "API hash" from https://my.telegram.org. This module does only that one job;
everything else still goes through the ordinary interface.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Awaitable, Callable

log = logging.getLogger(__name__)

_client = None
_lock = asyncio.Lock()


class BigDownloadError(Exception):
    """A problem worth showing to the user as-is."""


def is_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_API_ID") and os.environ.get("TELEGRAM_API_HASH"))


async def _get_client(bot_token: str):
    global _client
    from telethon import TelegramClient
    from telethon.sessions import MemorySession

    async with _lock:
        if _client is not None and _client.is_connected():
            return _client
        try:
            api_id = int(os.environ["TELEGRAM_API_ID"].strip())
        except ValueError as e:
            raise BigDownloadError("TELEGRAM_API_ID must be a number.") from e
        client = TelegramClient(MemorySession(), api_id, os.environ["TELEGRAM_API_HASH"].strip(),
                                receive_updates=False)
        try:
            await client.start(bot_token=bot_token)
        except Exception as e:
            log.exception("large-file login failed")
            raise BigDownloadError(
                "Could not log in for large downloads — check TELEGRAM_API_ID and TELEGRAM_API_HASH.") from e
        _client = client
        return client


async def download(bot_token: str, chat_id: int, is_private: bool, message_id: int, dest: Path,
                   progress: Callable[[int, int], Awaitable[None]] | None = None) -> None:
    """Save the media of the given message to dest."""
    client = await _get_client(bot_token)
    # In a private chat a message id alone identifies the message; groups need the chat too.
    message = await client.get_messages(None if is_private else chat_id, ids=message_id)
    if message is None or message.media is None:
        raise BigDownloadError("Could not find that video again to download it.")
    saved = await client.download_media(message, file=str(dest), progress_callback=progress)
    if not saved:
        raise BigDownloadError("The download did not complete.")
    if Path(saved) != dest:          # the library may add a file extension
        Path(saved).replace(dest)
