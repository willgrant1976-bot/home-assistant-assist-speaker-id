"""Integration: quality check, deleting recordings, recognition statistics (actions, sensor)."""

from __future__ import annotations

from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import DOMAIN, ENTITY_IDS

from .conftest import Stack, pcm, voice
from .test_integration import _setup, _transcribe

RECOGNITION = ENTITY_IDS["recognition"]


async def _action(hass: HomeAssistant, name: str, **data):
    return await hass.services.async_call(DOMAIN, name, data, blocking=True, return_response=True)


async def test_check_quality_changes_nothing(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    await _setup(hass, entry)
    before = stack.service.store.speakers["will"].voiceprint()

    report = await _action(hass, "check_quality")

    assert [s["index"] for s in report["speakers"]["will"]["samples"]] == [0, 1, 2]
    assert report["flagged"] == []
    assert (stack.service.store.speakers["will"].voiceprint() == before).all()


async def test_delete_recordings_keeps_voices(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.service.store.upsert("will", "Will", None)
    for seed in range(3):
        audio = voice(160, seed=seed)
        stack.service.store.add_sample(
            "will", stack.service.embedder.embed(audio), 2.0, audio=audio
        )
    await _setup(hass, entry)

    assert await _action(hass, "delete_recordings", speaker="will") == {"deleted": {"will": 3}}
    speakers = (await _action(hass, "list_speakers"))["speakers"]
    assert speakers[0]["samples"] == 3 and speakers[0]["recordings"] == 0


async def test_recognition_sensor_and_statistics(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    await _setup(hass, entry)
    await hass.async_block_till_done()
    assert hass.states.get(RECOGNITION).state == "unknown"  # nothing counted yet

    await _transcribe(hass, pcm(voice(160, seed=7)))
    await _transcribe(hass, pcm(voice(480, seed=7)))  # nobody
    await hass.async_block_till_done()

    state = hass.states.get(RECOGNITION)
    assert float(state.state) == 50.0
    assert state.attributes["unit_of_measurement"] == "%"
    assert state.attributes["speakers"]["will"]["count"] == 1
    assert state.attributes["unknown"] == 1

    stats = await _action(hass, "recognition_statistics")
    assert stats["recognized"] == 1 and stats["total"] == 2
    reset = await _action(hass, "recognition_statistics", reset=True)
    assert reset["before_reset"]["total"] == 2
    assert (await _action(hass, "recognition_statistics"))["total"] == 0
