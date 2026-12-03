"""Speech to text with the speaker.

Two modes:

- through wyoming-speaker-id: the service forwards the audio to its Wyoming upstream (Whisper)
  and returns the transcript with the speaker fields;
- wrapping a speech-to-text entity of Home Assistant (option ``stt_entity``, e.g. Home Assistant
  Cloud): the audio goes to that entity as it streams and is kept here; afterwards the
  utterance and its text go to the service (``/api/utterance``), which answers with the same
  speaker fields. Speaker identification never breaks speech to text: if the service fails,
  the transcript still goes through, only without a speaker.
"""

from __future__ import annotations

from collections.abc import AsyncIterable
import io
import logging
from typing import Any
import wave

from homeassistant.components import stt
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event

from . import SpeakerIdConfigEntry, async_handle_result, device_info
from .client import SpeakerIdError
from .const import CONF_STT_ENTITY, ENTITY_IDS
from .speaker import CURRENT, SpeakerResult

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: SpeakerIdConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([SpeakerIdStt(entry)])


def to_wav(pcm: bytes, rate: int, width: int, channels: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


class SpeakerIdStt(stt.SpeechToTextEntity):
    _attr_has_entity_name = True
    _attr_translation_key = "stt"

    def __init__(self, entry: SpeakerIdConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}-stt"
        self.entity_id = ENTITY_IDS["stt"]  # the same in every HA language
        self._attr_device_info = device_info(entry)
        self._source: str | None = entry.options.get(CONF_STT_ENTITY)
        self._attr_extra_state_attributes = {"asr": entry.runtime_data.asr_name}
        if self._source:
            self._attr_extra_state_attributes["wraps"] = self._source

    # --- the wrapped entity ---

    def _source_entity(self) -> stt.SpeechToTextEntity | None:
        if not self._source:
            return None
        return stt.async_get_speech_to_text_entity(self.hass, self._source)

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        if not self._source:
            self._attr_available = bool(self._entry.runtime_data.languages)
            return

        @callback
        def _source_changed(event: Event[EventStateChangedData] | None = None) -> None:
            state = self.hass.states.get(self._source)
            self._attr_available = state is not None and state.state != STATE_UNAVAILABLE
            self.async_write_ha_state()

        self.async_on_remove(
            async_track_state_change_event(self.hass, [self._source], _source_changed)
        )
        _source_changed()

    @property
    def supported_languages(self) -> list[str]:
        if self._source:
            source = self._source_entity()
            return list(source.supported_languages) if source else []
        return self._entry.runtime_data.languages

    # the assist pipeline always sends 16 kHz 16-bit mono PCM; the wrapped entity gets the same
    @property
    def supported_formats(self) -> list[stt.AudioFormats]:
        return [stt.AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        return [stt.AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        return [stt.AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        return [stt.AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[stt.AudioChannels]:
        return [stt.AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        # nothing from an earlier utterance may leak into this run
        CURRENT.set(None)
        if self._source:
            return await self._process_wrapped(metadata, stream)
        try:
            answer = await self._entry.runtime_data.client.transcribe(metadata.language, stream)
        except (OSError, SpeakerIdError) as err:
            _LOGGER.error("Speech to text failed: %s", err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        if answer is None:
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        text, data = answer
        self._handle(data)
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)

    async def _process_wrapped(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        source = self._source_entity()
        if source is None:
            _LOGGER.error("Speech-to-text entity %s not found", self._source)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        pcm = bytearray()

        async def kept(audio: AsyncIterable[bytes]) -> AsyncIterable[bytes]:
            async for chunk in audio:
                pcm.extend(chunk)
                yield chunk

        result = await source.async_process_audio_stream(metadata, kept(stream))
        if result.result != stt.SpeechResultState.SUCCESS or not pcm:
            return result
        wav = to_wav(
            bytes(pcm),
            int(metadata.sample_rate),
            int(metadata.bit_rate) // 8,
            int(metadata.channel),
        )
        try:
            data = await self._entry.runtime_data.client.utterance(wav, result.text or "")
        except (OSError, SpeakerIdError) as err:
            # the transcript matters more than the speaker
            _LOGGER.warning("Speaker identification failed, transcript kept: %s", err)
            return result
        self._handle(data)
        return result

    def _handle(self, data: dict[str, Any]) -> None:
        speaker = SpeakerResult.from_transcript(data)
        if speaker is not None:
            # the conversation agent runs later in the same pipeline task and reads it
            CURRENT.set(async_handle_result(self.hass, self._entry, speaker))
