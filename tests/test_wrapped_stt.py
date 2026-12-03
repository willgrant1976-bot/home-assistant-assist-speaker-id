"""Wrapping a speech-to-text entity of Home Assistant (e.g. Home Assistant Cloud).

The service runs without a Wyoming upstream; the wrapped entity transcribes, the service only
recognizes the speaker from the same audio (``/api/utterance``).
"""

from __future__ import annotations

from collections.abc import AsyncIterable
from unittest.mock import patch

from homeassistant.components import stt
from homeassistant.config_entries import SOURCE_USER
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.api import get_speaker
from custom_components.speaker_id.const import (
    CONF_API_PORT,
    CONF_PEOPLE,
    CONF_PROBABLE_THRESHOLD,
    CONF_STT_ENTITY,
    DOMAIN,
)

from .conftest import Stack, pcm, voice
from .test_integration import SENSOR, STT, _setup, _transcribe

CLOUD = "stt.home_assistant_cloud"
real_get_entity = stt.async_get_speech_to_text_entity


class FakeCloudStt:
    """Stands in for Home Assistant Cloud: consumes the stream, answers with fixed text."""

    def __init__(self, text: str = "what's the weather", ok: bool = True) -> None:
        self.supported_languages = ["en-GB", "en-US"]
        self.text, self.ok, self.received = text, ok, 0

    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        async for chunk in stream:
            self.received += len(chunk)
        if not self.ok:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        return stt.SpeechResult(self.text, stt.SpeechResultState.SUCCESS)


def _cloud(hass: HomeAssistant, fake: FakeCloudStt):
    hass.states.async_set(CLOUD, "unknown")

    def get_entity(hass_: HomeAssistant, entity_id: str):
        return fake if entity_id == CLOUD else real_get_entity(hass_, entity_id)

    return patch("custom_components.speaker_id.stt.stt.async_get_speech_to_text_entity", get_entity)


async def test_wrapped_entity_transcribes_service_recognizes(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.service.settings.upstream = None
    stack.enroll("carrie", "Carrie", 300)
    hass.states.async_set("person.carrie", "home", {"user_id": "user-carrie"})
    fake = FakeCloudStt()
    with _cloud(hass, fake):
        await _setup(
            hass, entry, **{CONF_STT_ENTITY: CLOUD, CONF_PEOPLE: {"carrie": "person.carrie"}}
        )
        audio = pcm(voice(300, seed=5))
        result = await _transcribe(hass, audio)
        await hass.async_block_till_done()

        assert result.result is stt.SpeechResultState.SUCCESS
        assert result.text == "what's the weather"
        assert fake.received == len(audio)  # Cloud got every byte
        speaker = get_speaker(hass)
        assert (speaker.speaker, speaker.person, speaker.user_id) == (
            "carrie",
            "person.carrie",
            "user-carrie",
        )
        assert hass.states.get(SENSOR).state == "Carrie"
        assert stack.service.last().text == "what's the weather"
        state = hass.states.get(STT)
        assert state.state != "unavailable" and state.attributes["wraps"] == CLOUD
        engine = stt.async_get_speech_to_text_engine(hass, STT)
        assert engine.supported_languages == ["en-GB", "en-US"]


async def test_transcript_survives_when_service_is_down(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.service.settings.upstream = None
    fake = FakeCloudStt()
    with _cloud(hass, fake):
        await _setup(hass, entry, **{CONF_STT_ENTITY: CLOUD})
        client = entry.runtime_data.client
        client.api_port = 1  # the HTTP API is gone
        result = await _transcribe(hass, pcm(voice(300)))

    assert result.text == "what's the weather"
    assert get_speaker(hass) is None


async def test_failed_transcript_skips_recognition(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.service.settings.upstream = None
    with _cloud(hass, FakeCloudStt(ok=False)):
        await _setup(hass, entry, **{CONF_STT_ENTITY: CLOUD})
        result = await _transcribe(hass, pcm(voice(300)))

    assert result.result is stt.SpeechResultState.ERROR
    assert stack.service.last() is None


async def test_enrollment_through_wrapped_entity(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.service.settings.upstream = None
    fake = FakeCloudStt(text="")  # a quiet room: Cloud heard nothing
    with _cloud(hass, fake):
        await _setup(hass, entry, **{CONF_STT_ENTITY: CLOUD})
        await hass.services.async_call(
            DOMAIN, "start_enrollment", {"speaker": "will", "name": "Will", "count": 1},
            blocking=True, return_response=True,
        )  # fmt: skip
        await _transcribe(hass, pcm(voice(150, seed=1)))
        rejected = hass.states.get(SENSOR).attributes["enrollment"]
        fake.text = "the quick brown fox"
        await _transcribe(hass, pcm(voice(150, seed=2)))

    assert rejected["done"] == 0
    assert stack.service.store.speakers["will"].samples


async def test_setup_without_upstream_and_without_entity(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    """The add-on without upstream sets up; speech to text waits for an entity to wrap."""
    stack.service.settings.upstream = None
    await _setup(hass, entry)
    assert hass.states.get(STT).state == "unavailable"
    assert hass.states.get(SENSOR) is not None


async def test_user_flow_without_upstream(hass: HomeAssistant, stack: Stack) -> None:
    stack.service.settings.upstream = None
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"host": "127.0.0.1", "port": stack.port, CONF_API_PORT: stack.api_port},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY


async def test_options_pick_and_clear_entity(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    await _setup(hass, entry, **{CONF_PROBABLE_THRESHOLD: 0.45})
    hass.states.async_set(CLOUD, "unknown")

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "speech_to_text"}
    )
    assert result["type"] is FlowResultType.FORM
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_STT_ENTITY: CLOUD}
    )
    await hass.async_block_till_done()
    assert entry.options == {CONF_PROBABLE_THRESHOLD: 0.45, CONF_STT_ENTITY: CLOUD}

    # the people step keeps the choice
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "people"}
    )
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert entry.options[CONF_STT_ENTITY] == CLOUD

    # empty = back to the Wyoming upstream
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "speech_to_text"}
    )
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert CONF_STT_ENTITY not in entry.options
