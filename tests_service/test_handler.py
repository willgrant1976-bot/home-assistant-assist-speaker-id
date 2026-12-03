"""Wyoming proxy end to end: client -> proxy -> fake upstream ASR, over real TCP."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from functools import partial
import socket
from typing import ClassVar

import pytest
from wyoming.asr import Transcribe, Transcript, TranscriptChunk, TranscriptStart
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler, AsyncTcpServer

from wyoming_speaker_id.handler import NAME_SUFFIX, SpeakerIdHandler
from wyoming_speaker_id.service import SpeakerService

from .conftest import pcm, voice

ATTR = Attribution(name="test", url="https://example.invalid")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeAsr(AsyncEventHandler):
    """Upstream: remembers received audio, answers with a fixed transcript."""

    received: ClassVar[list[str]] = []
    audio_bytes = 0
    streaming = False
    text = "jakie mam dzisiaj zajęcia"  # what "Whisper" heard; "" = silence or noise

    async def handle_event(self, event: Event) -> bool:
        FakeAsr.received.append(event.type)
        if Describe.is_type(event.type):
            info = Info(asr=[AsrProgram(
                name="faster-whisper", attribution=ATTR, installed=True, version="1",
                description="Whisper", models=[AsrModel(
                    name="small", attribution=ATTR, installed=True, version="1",
                    description="small", languages=["pl"])])])  # fmt: skip
            await self.write_event(info.event())
        elif AudioChunk.is_type(event.type):
            FakeAsr.audio_bytes += len(AudioChunk.from_event(event).audio)
        elif AudioStop.is_type(event.type):
            if FakeAsr.streaming:
                await self.write_event(TranscriptStart(language="pl").event())
                await self.write_event(TranscriptChunk(text="jakie mam").event())
            await self.write_event(Transcript(text=FakeAsr.text).event())
        return True


@pytest.fixture
async def proxy(service: SpeakerService) -> AsyncIterator[int]:
    FakeAsr.received, FakeAsr.audio_bytes, FakeAsr.streaming = [], 0, False
    FakeAsr.text = "jakie mam dzisiaj zajęcia"
    up_port, proxy_port = free_port(), free_port()
    upstream = AsyncTcpServer("127.0.0.1", up_port)
    server = AsyncTcpServer("127.0.0.1", proxy_port)
    service.settings.upstream = f"tcp://127.0.0.1:{up_port}"
    await upstream.start(FakeAsr)
    await server.start(partial(SpeakerIdHandler, service=service))
    yield proxy_port
    await server.stop()
    await upstream.stop()


async def transcribe(port: int, audio: bytes) -> list[Event]:
    """What Home Assistant's Wyoming STT does; returns events until the transcript."""
    async with AsyncTcpClient("127.0.0.1", port) as client:
        await client.write_event(Transcribe(language="pl").event())
        await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(0, len(audio), 2048):
            await client.write_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=audio[i : i + 2048]).event()
            )
        await client.write_event(AudioStop().event())
        events = []
        while True:
            event = await asyncio.wait_for(client.read_event(), 5)
            assert event is not None
            events.append(event)
            if Transcript.is_type(event.type):
                return events


async def test_transcript_passes_through_with_speaker(proxy: int, service: SpeakerService) -> None:
    service.store.upsert("kasia", "Kasia", None)
    service.store.add_sample("kasia", service.embedder.embed(voice(300)), 2.0)
    audio = pcm(voice(300, seed=3))

    events = await transcribe(proxy, audio)

    final = events[-1]
    assert Transcript.from_event(final).text == "jakie mam dzisiaj zajęcia"
    assert final.data["speaker"] == "kasia"
    assert final.data["speaker_name"] == "Kasia"
    assert final.data["speaker_score"] > 0.9
    assert final.data["context"]["speaker"]["speaker"] == "kasia"
    # upstream got the whole audio and the same events
    assert FakeAsr.audio_bytes == len(audio)
    assert FakeAsr.received[:2] == ["transcribe", "audio-start"]
    assert FakeAsr.received[-1] == "audio-stop"


async def test_unknown_speaker_still_transcribes(proxy: int, service: SpeakerService) -> None:
    events = await transcribe(proxy, pcm(voice(300)))
    assert events[-1].data["text"] == "jakie mam dzisiaj zajęcia"
    assert events[-1].data["speaker"] is None


async def test_short_speech_is_unknown_without_embedding(
    proxy: int, service: SpeakerService
) -> None:
    service.store.upsert("kasia", "Kasia", None)
    service.store.add_sample("kasia", service.embedder.embed(voice(300)), 2.0)
    calls = service.embedder.calls

    events = await transcribe(proxy, pcm(voice(300, seconds=0.5)))

    assert events[-1].data["speaker"] is None
    assert "too short" in events[-1].data["speaker_reason"]
    assert service.embedder.calls == calls


async def test_streaming_events_are_relayed(proxy: int) -> None:
    FakeAsr.streaming = True
    events = await transcribe(proxy, pcm(voice(300)))
    assert [e.type for e in events] == ["transcript-start", "transcript-chunk", "transcript"]


async def test_describe_marks_program(proxy: int) -> None:
    async with AsyncTcpClient("127.0.0.1", proxy) as client:
        await client.write_event(Describe().event())
        event = await asyncio.wait_for(client.read_event(), 5)
    info = Info.from_event(event)
    assert info.asr[0].name == "faster-whisper" + NAME_SUFFIX
    assert info.asr[0].models[0].languages == ["pl"]


async def test_enrollment_takes_next_utterances(proxy: int, service: SpeakerService) -> None:
    from wyoming_speaker_id.service import Enrollment

    service.store.upsert("jan", "Jan", None)
    service.enrollment = Enrollment("jan", 2)

    first = (await transcribe(proxy, pcm(voice(180, seed=1))))[-1]
    short = (await transcribe(proxy, pcm(voice(180, seconds=0.8))))[-1]  # too short
    second = (await transcribe(proxy, pcm(voice(180, seed=2))))[-1]

    assert first.data["enrollment"] == {
        "speaker": "jan", "count": 2, "done": 1, "total": 1, "target": 2
    }  # fmt: skip
    assert short.data["enrollment"]["done"] == 1
    assert second.data["enrollment"]["done"] == 2
    assert service.enrollment is None
    samples = service.store.speakers["jan"].samples
    assert len(samples) == 2
    # every sample keeps its recording until reset
    assert all((service.store.recordings / "jan" / x.recording).is_file() for x in samples)
    after = (await transcribe(proxy, pcm(voice(180, seed=4))))[-1]
    assert after.data["speaker"] == "jan"
    assert "enrollment" not in after.data


@pytest.mark.parametrize(
    "text",
    ["", "  ", "...", "Dziękuję.", "Thank you.", "Napisy stworzone przez społeczność Amara.org"],
)
async def test_enrollment_skips_utterances_without_words(
    proxy: int, service: SpeakerService, text: str
) -> None:
    """A quiet room: the VAD takes noise for seconds of speech, Whisper hears no words (or its
    usual hallucination) - that is not the speaker's voice, so it is never a sample."""
    from wyoming_speaker_id.service import Enrollment

    service.store.upsert("jan", "Jan", None)
    service.enrollment = Enrollment("jan", 2)
    FakeAsr.text = text

    event = (await transcribe(proxy, pcm(voice(180, seed=1))))[-1]

    assert event.data["speech_seconds"] >= 1.5  # enough "speech" for the VAD
    assert event.data["enrollment"]["done"] == 0
    assert event.data["enrollment"]["rejected"] == "no_text"
    assert service.store.speakers["jan"].samples == []
    assert service.enrollment is not None  # still waiting for a real sentence

    FakeAsr.text = "jaka będzie jutro pogoda"
    taken = (await transcribe(proxy, pcm(voice(180, seed=2))))[-1]
    assert taken.data["enrollment"]["done"] == 1
    assert "rejected" not in taken.data["enrollment"]


async def test_enrollment_says_too_short(proxy: int, service: SpeakerService) -> None:
    from wyoming_speaker_id.service import Enrollment

    service.store.upsert("jan", "Jan", None)
    service.enrollment = Enrollment("jan", 2)
    event = (await transcribe(proxy, pcm(voice(180, seconds=0.8))))[-1]
    assert event.data["enrollment"]["rejected"] == "too_short"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("jaka będzie jutro pogoda", True),
        ("Włącz światło.", True),
        ("Dziękuję, włącz światło", True),  # a real sentence that starts with „dziękuję”
        ("", False),
        (" . , ", False),
        ("Dziękuję.", False),
        ("Dziękuję za uwagę!", False),
        ("Thanks for watching!", False),
        ("Napisy wykonane przez społeczność Amara.org", False),
    ],
)
def test_has_words(text: str, expected: bool) -> None:
    from wyoming_speaker_id.service import has_words

    assert has_words(text) is expected


async def test_second_series_counts_all_samples(proxy: int, service: SpeakerService) -> None:
    """3 series of 10 = 30 samples: the next series reports the total („11 of 20”)."""
    from wyoming_speaker_id.service import Enrollment

    service.store.upsert("jan", "Jan", None)
    for seed in range(3):
        service.store.add_sample("jan", service.embedder.embed(voice(180, seed=seed)), 2.0)
    service.enrollment = Enrollment("jan", 2, start=3)

    first = (await transcribe(proxy, pcm(voice(180, seed=7))))[-1]

    assert first.data["enrollment"]["total"] == 4
    assert first.data["enrollment"]["target"] == 5


async def test_without_upstream_wyoming_answers_without_asr(service: SpeakerService) -> None:
    """Upstream "none": HA transcribes; Wyoming still describes and refuses to transcribe."""
    service.settings.upstream = None
    port = free_port()
    server = AsyncTcpServer("127.0.0.1", port)
    await server.start(partial(SpeakerIdHandler, service=service))
    try:
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Describe().event())
            info = Info.from_event(await asyncio.wait_for(client.read_event(), 5))
            await client.write_event(Transcribe(language="en").event())
            error = await asyncio.wait_for(client.read_event(), 5)
    finally:
        await server.stop()
    assert info.asr == []
    assert error.type == "error" and error.data["code"] == "no-upstream"
