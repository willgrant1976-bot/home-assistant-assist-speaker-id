"""Uploaded WAVs: only sane PCM is decoded; anything else is a clean 400, never a 500."""

from __future__ import annotations

from collections.abc import AsyncIterator
import io
import struct
import wave

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from wyoming_speaker_id.audio import RATE, WAV_MAX_SECONDS, from_wav, to_wav
from wyoming_speaker_id.http_api import build_app
from wyoming_speaker_id.service import SpeakerService

from .conftest import voice


@pytest.fixture
async def api(service: SpeakerService) -> AsyncIterator[TestClient]:
    client = TestClient(TestServer(build_app(service, token=None)))
    await client.start_server()
    yield client
    await client.close()


def wav_bytes(seconds: float = 1.0, rate: int = RATE, width: int = 2, channels: int = 1) -> bytes:
    frames = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(b"\x01" * frames * width * channels)
    return buffer.getvalue()


def header_says(data: bytes, *, frames_bytes: int) -> bytes:
    """The same file with the data chunk size in its header changed."""
    at = data.index(b"data") + 4
    return data[:at] + struct.pack("<I", frames_bytes) + data[at + 4 :]


@pytest.mark.parametrize(
    ("rate", "width", "channels"),
    [(8000, 1, 1), (16000, 2, 1), (22050, 2, 2), (44100, 4, 2), (48000, 2, 1)],
)
def test_accepted_formats_decode_to_mono_16k(rate: int, width: int, channels: int) -> None:
    audio = from_wav(wav_bytes(1.0, rate, width, channels))
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) - RATE) <= 1


def test_round_trip_of_our_own_wav() -> None:
    original = voice(200, seconds=1.0)
    assert np.allclose(from_wav(to_wav(original)), original, atol=1e-3)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "not a valid PCM WAV"),
        (b"hello, not a wav at all", "not a valid PCM WAV"),
        (b"RIFF\x00\x00\x00\x00WAVE", "not a valid PCM WAV"),  # no chunks
        (wav_bytes()[:30], "not a valid PCM WAV"),  # header cut off
        (wav_bytes(rate=96000), "96000 Hz"),
        (wav_bytes(rate=4000), "4000 Hz"),
        (wav_bytes(width=3), "24-bit"),
        (wav_bytes(channels=3), "3 channels"),
        (wav_bytes(seconds=0), "no audio"),
        (wav_bytes(seconds=WAV_MAX_SECONDS + 1), "longer than"),
    ],
)
def test_rejected_with_a_clear_error(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        from_wav(data)


def test_compressed_wav_is_rejected() -> None:
    data = bytearray(wav_bytes())
    fmt = data.index(b"fmt ") + 8
    data[fmt : fmt + 2] = struct.pack("<H", 0x0055)  # MP3 in a WAV container
    with pytest.raises(ValueError, match="not a valid PCM WAV"):
        from_wav(bytes(data))


def test_header_claiming_hours_is_rejected_before_decoding() -> None:
    data = header_says(wav_bytes(1.0), frames_bytes=RATE * 2 * 3600)
    with pytest.raises(ValueError, match="longer than"):
        from_wav(data)


def test_truncated_file_keeps_its_whole_frames() -> None:
    data = wav_bytes(1.0)
    cut = data[: len(data) - RATE + 1]  # half a second gone, and half a frame
    audio = from_wav(cut)
    assert 0.45 * RATE < len(audio) < 0.55 * RATE


@pytest.mark.parametrize(
    "path", ["/api/identify", "/api/speakers/ania/samples", "/api/utterance?text=hi"]
)
@pytest.mark.parametrize(
    "body", [b"garbage", wav_bytes()[:30], wav_bytes(width=3), wav_bytes(seconds=61)]
)
async def test_api_answers_400_not_500(api: TestClient, path: str, body: bytes) -> None:
    await api.put("/api/speakers/ania", json={"name": "Ania"})
    resp = await api.post(path, data=body)
    assert resp.status == 400, await resp.text()
