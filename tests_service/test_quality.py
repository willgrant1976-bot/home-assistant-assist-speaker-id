"""Sample quality (warnings only), "too alike" calibration, deleting recordings."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from wyoming_speaker_id.audio import RATE, speech_only, to_wav
from wyoming_speaker_id.http_api import build_app
from wyoming_speaker_id.quality import (
    CLIPPED,
    LIKE_OTHER,
    QUIET,
    UNLIKE_OWN,
    audio_issues,
    outliers,
)
from wyoming_speaker_id.service import SpeakerService
from wyoming_speaker_id.speakers import SpeakerStore

from .conftest import FakeEmbedder, voice


@pytest.fixture
async def api(service: SpeakerService) -> AsyncIterator[TestClient]:
    client = TestClient(TestServer(build_app(service, token=None)))
    await client.start_server()
    yield client
    await client.close()


def add(store: SpeakerStore, speaker: str, audio: np.ndarray, keep_audio: bool = True) -> None:
    if speaker not in store.speakers:
        store.upsert(speaker, speaker.title(), None)
    embedding = FakeEmbedder().embed(speech_only(audio, 8))
    store.add_sample(speaker, embedding, 2.0, audio=audio if keep_audio else None)


# --- audio checks ---


def test_normal_voice_has_no_issues() -> None:
    audio = voice(200)
    assert audio_issues(audio, speech_only(audio, 8)) == []


def test_soft_voice_is_only_quiet_when_really_quiet() -> None:
    soft = voice(200) * 0.1  # about -32 dBFS: a soft voice, fine
    assert audio_issues(soft, speech_only(soft, 8)) == []
    whisper = voice(200) * 0.04  # about -45 dBFS: still speech, but very quiet
    assert audio_issues(whisper, speech_only(whisper, 8)) == [QUIET]


def test_clipped_recording() -> None:
    loud = np.clip(voice(200) * 8, -1, 1)
    assert CLIPPED in audio_issues(loud, speech_only(loud, 8))


def test_outliers_need_enough_samples_and_a_real_gap() -> None:
    assert outliers([0.9, 0.9, 0.2]) == [False, False, False]  # too few to judge
    assert outliers([0.90, 0.91, 0.89, 0.90, 0.40]) == [False, False, False, False, True]
    # a spread-out but genuine speaker: nobody flagged
    assert not any(outliers([0.80, 0.74, 0.86, 0.78, 0.83, 0.76]))


# --- quality report ---


def test_quality_flags_a_stray_sample_and_one_of_somebody_else(store: SpeakerStore) -> None:
    for seed in range(6):
        add(store, "will", voice(160, seed=seed))
    for seed in range(6):
        add(store, "carrie", voice(330, seed=seed))
    add(store, "will", voice(330, seed=9))  # Carrie recorded as Will by mistake

    report = store.quality()

    stray = report["speakers"]["will"]["samples"][-1]
    assert UNLIKE_OWN in stray["issues"]
    assert LIKE_OTHER in stray["issues"]
    assert stray["closest_other"] == "carrie"
    assert {"speaker": "will", "index": 6, "issues": stray["issues"]} in report["flagged"]
    assert all(not s["issues"] for s in report["speakers"]["carrie"]["samples"])
    assert all(not s["issues"] for s in report["speakers"]["will"]["samples"][:6])


def test_quality_never_changes_voiceprints(store: SpeakerStore) -> None:
    for seed in range(5):
        add(store, "will", voice(160, seed=seed))
    add(store, "will", voice(400))
    before = store.speakers["will"].voiceprint()
    store.quality()
    assert len(store.speakers["will"].samples) == 6
    assert np.allclose(store.speakers["will"].voiceprint(), before)


def test_issues_are_saved_with_the_sample(store: SpeakerStore) -> None:
    add(store, "will", voice(160) * 0.04)
    add(store, "will", voice(160), keep_audio=False)  # no recording: not checked
    saved = json.loads(store.path.read_text())["speakers"]["will"]["samples"]
    assert saved[0]["issues"] == [QUIET]
    assert "issues" not in saved[1]
    reloaded = SpeakerStore(store.path, 0.8, 0.05)
    assert reloaded.speakers["will"].samples[0].issues == [QUIET]
    assert reloaded.speakers["will"].samples[1].issues is None


def test_older_samples_are_checked_from_their_recordings(store: SpeakerStore) -> None:
    add(store, "will", voice(160) * 0.04)
    store.speakers["will"].samples[0].issues = None  # as saved by an older version
    assert store.check_recordings() == 1
    assert store.speakers["will"].samples[0].issues == [QUIET]
    assert store.check_recordings() == 0  # nothing left to check


async def test_quality_and_sample_issues_over_http(api: TestClient) -> None:
    await api.put("/api/speakers/will", json={"name": "Will"})
    resp = await api.post("/api/speakers/will/samples", data=to_wav(voice(160) * 0.04))
    assert resp.status == 200
    assert (await resp.json())["issues"] == [QUIET]
    report = await (await api.get("/api/quality")).json()
    assert report["flagged"] == [{"speaker": "will", "index": 0, "issues": [QUIET]}]


# --- calibration: too alike ---


def test_calibration_warns_when_voices_are_too_alike(store: SpeakerStore) -> None:
    for seed in range(4):
        add(store, "will", voice(300, seed=seed))
        add(store, "carrie", voice(302, seed=seed + 10))  # almost the same voice
        add(store, "guest", voice(120, seed=seed))
    report = store.calibrate()
    pairs = {tuple(p["speakers"]): p for p in report["pairs"]}
    assert pairs[("will", "carrie")]["too_alike"]
    assert not pairs[("will", "guest")]["too_alike"]
    assert len(report["warnings"]) >= 1
    assert "will and carrie sound alike" in report["warnings"][0]
    assert report["speakers"]["will"]["too_alike"]


def test_calibration_distinct_voices_have_no_warning(store: SpeakerStore) -> None:
    for seed in range(4):
        add(store, "will", voice(160, seed=seed))
        add(store, "carrie", voice(330, seed=seed))
    report = store.calibrate()
    assert report["warnings"] == []
    assert report["speakers"]["will"]["gap"] > 0.1


# --- deleting recordings, keeping voiceprints ---


def test_delete_recordings_keeps_recognition(store: SpeakerStore) -> None:
    for seed in range(3):
        add(store, "will", voice(160, seed=seed))
        add(store, "carrie", voice(330, seed=seed))
    before = store.speakers["will"].voiceprint()

    assert store.delete_recordings("will") == {"will": 3}

    assert not (store.recordings / "will").exists()
    assert (store.recordings / "carrie").is_dir()  # only Will's
    assert np.allclose(store.speakers["will"].voiceprint(), before)
    assert store.speakers["will"].summary()["recordings"] == 0
    assert store.identify(FakeEmbedder().embed(voice(160, seed=7))).speaker == "will"
    reloaded = SpeakerStore(store.path, 0.8, 0.05)
    assert reloaded.speakers["will"].summary() == {**store.speakers["will"].summary()}


def test_delete_all_recordings(store: SpeakerStore) -> None:
    add(store, "will", voice(160))
    add(store, "carrie", voice(330))
    assert store.delete_recordings() == {"will": 1, "carrie": 1}
    assert not any(store.recordings.iterdir())


async def test_delete_recordings_over_http(api: TestClient) -> None:
    await api.put("/api/speakers/will", json={"name": "Will"})
    await api.post("/api/speakers/will/samples", data=to_wav(voice(160)))
    assert (await api.delete("/api/recordings?speaker=nobody")).status == 404
    resp = await api.delete("/api/recordings?speaker=will")
    assert await resp.json() == {"deleted": {"will": 1}}
    speakers = await (await api.get("/api/speakers")).json()
    assert speakers[0]["samples"] == 1 and speakers[0]["recordings"] == 0
    rebuilt = await (await api.post("/api/rebuild")).json()
    assert rebuilt["speakers"]["will"]["without_recording"] == 1  # kept, not lost


def test_rate_constant_matches() -> None:
    assert RATE == 16000
