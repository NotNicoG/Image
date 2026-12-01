import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import big_download  # noqa: E402


class FakeClient:
    def __init__(self, message):
        self.message, self.asked = message, None

    async def get_messages(self, entity, ids):
        self.asked = (entity, ids)
        return self.message

    async def download_media(self, message, file, progress_callback=None):
        saved = file + ".mp4"                     # the real library may append an extension
        Path(saved).write_bytes(b"video-bytes")
        if progress_callback:
            await progress_callback(11, 11)
        return saved


def _run(monkeypatch, client, tmp_path, private=True):
    async def fake_get_client(token):
        return client
    monkeypatch.setattr(big_download, "_get_client", fake_get_client)
    dest = tmp_path / "video"
    seen = []

    async def progress(done, total):
        seen.append((done, total))
    asyncio.run(big_download.download("tok", -100123, private, 42, dest, progress))
    return dest, seen


def test_downloads_to_the_requested_path(monkeypatch, tmp_path):
    client = FakeClient(SimpleNamespace(media=object()))
    dest, seen = _run(monkeypatch, client, tmp_path)
    assert dest.read_bytes() == b"video-bytes" and seen == [(11, 11)]
    assert client.asked == (None, 42)             # private chat: the message id is enough


def test_group_chats_pass_the_chat(monkeypatch, tmp_path):
    client = FakeClient(SimpleNamespace(media=object()))
    _run(monkeypatch, client, tmp_path, private=False)
    assert client.asked == (-100123, 42)


def test_missing_message_is_reported(monkeypatch, tmp_path):
    with pytest.raises(big_download.BigDownloadError):
        _run(monkeypatch, FakeClient(None), tmp_path)


def test_configured_only_with_both_values(monkeypatch):
    monkeypatch.delenv("TELEGRAM_API_ID", raising=False)
    monkeypatch.setenv("TELEGRAM_API_HASH", "abc")
    assert not big_download.is_configured()
    monkeypatch.setenv("TELEGRAM_API_ID", "123")
    assert big_download.is_configured()
