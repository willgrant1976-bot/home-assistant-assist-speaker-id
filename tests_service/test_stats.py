"""Recognition statistics: counts only, survive a restart, enrollment not counted."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
import pytest

from wyoming_speaker_id.audio import utterance
from wyoming_speaker_id.http_api import build_app
from wyoming_speaker_id.service import Enrollment, SpeakerService
from wyoming_speaker_id.stats import AMBIGUOUS, ERROR, TOO_SHORT, UNKNOWN, Stats, outcome_of

from .conftest import pcm, voice


@pytest.fixture
async def api(service: SpeakerService) -> AsyncIterator[TestClient]:
    client = TestClient(TestServer(build_app(service, token=None)))
    await client.start_server()
    yield client
    await client.close()


def say(service: SpeakerService, pitch: float, seconds: float = 2.0, seed: int = 9) -> None:
    utt = utterance(pcm(voice(pitch, seconds=seconds, seed=seed)), 16000, 2, 1, 8.0)
    embedding, result = service.analyse(utt)
    service.finish(utt, embedding, result, "turn the lights on")


def enroll(service: SpeakerService, speaker: str, pitch: float) -> None:
    service.store.upsert(speaker, speaker.title(), None)
    for seed in range(3):
        service.store.add_sample(speaker, service.embedder.embed(voice(pitch, seed=seed)), 2.0)


@pytest.mark.parametrize(
    ("speaker", "reason", "expected"),
    [
        ("will", "match", None),
        (None, "error", ERROR),
        (None, "too short (0.4 s of speech)", TOO_SHORT),
        (None, "will too close to carrie", AMBIGUOUS),
        (None, "will below threshold 0.80", UNKNOWN),
        (None, "no enrolled speakers", UNKNOWN),
    ],
)
def test_outcome_of(speaker: str | None, reason: str, expected: str | None) -> None:
    assert outcome_of(speaker, reason) == expected


def test_counts_each_outcome(service: SpeakerService) -> None:
    enroll(service, "will", 160)
    enroll(service, "carrie", 330)
    say(service, 160)
    say(service, 160, seed=4)
    say(service, 330)
    say(service, 500)  # nobody
    say(service, 160, seconds=0.3)  # too short

    stats = service.stats.to_dict()
    assert stats["speakers"]["will"]["count"] == 2
    assert stats["speakers"]["carrie"]["count"] == 1
    assert 0.8 <= stats["speakers"]["will"]["mean_score"] <= 1.0
    assert stats[UNKNOWN] == 1 and stats[TOO_SHORT] == 1
    assert stats["total"] == 5 and stats["recognized"] == 3
    assert stats["recognized_share"] == 0.6


def test_enrollment_utterances_are_not_counted(service: SpeakerService) -> None:
    enroll(service, "will", 160)
    service.enrollment = Enrollment("will", 2)
    say(service, 160)
    assert service.stats.to_dict()["total"] == 0


def test_stats_survive_a_restart_and_hold_no_text(service: SpeakerService, tmp_path: Path) -> None:
    enroll(service, "will", 160)
    say(service, 160)
    saved = (tmp_path / "stats.json").read_text()
    assert "lights" not in saved  # no transcript, no audio
    assert Stats(tmp_path / "stats.json").to_dict()["speakers"]["will"]["count"] == 1


def test_broken_stats_file_starts_again(tmp_path: Path) -> None:
    (tmp_path / "stats.json").write_text("{not json")
    assert Stats(tmp_path / "stats.json").to_dict()["total"] == 0


async def test_stats_over_http_and_reset(api: TestClient, service: SpeakerService) -> None:
    enroll(service, "will", 160)
    say(service, 160)
    stats = await (await api.get("/api/stats")).json()
    assert stats["recognized"] == 1
    reset = await (await api.delete("/api/stats")).json()
    assert reset["before_reset"]["recognized"] == 1
    assert (await (await api.get("/api/stats")).json())["total"] == 0
    assert json.loads((service.store.path.parent / "stats.json").read_text())["speakers"] == {}
