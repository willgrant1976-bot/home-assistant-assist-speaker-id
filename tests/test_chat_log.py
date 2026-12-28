"""The chat log shared by Assist and the wrapped agent: one user message per turn.

Reported in PR #9 review (khauser): with speaker_in=message the pipeline had already logged
the plain transcript, and the target agent added the tagged text as a second user message.
The reproducer below is the reviewer's, extended with a direct call (no active chat log).
"""

from __future__ import annotations

from homeassistant.components import assist_pipeline, conversation
from homeassistant.components.assist_pipeline.pipeline import KEY_ASSIST_PIPELINE
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import chat_session
from homeassistant.setup import async_setup_component
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import (
    CONF_AGENT,
    CONF_PROMPT,
    CONF_SPEAKER_IN,
    SPEAKER_IN_MESSAGE,
    SPEAKER_IN_PROMPT,
    unknown_prompt,
)
from tests_service.test_handler import FakeAsr

from .conftest import Stack, pcm, voice
from .test_integration import AGENT, METADATA, STT, StreamingAgent, _setup, _stream, _transcribe


def _user_messages(hass: HomeAssistant, conversation_id: str) -> list[str]:
    with (
        chat_session.async_get_chat_session(hass, conversation_id) as session,
        conversation.async_get_chat_log(hass, session) as log,
    ):
        return [c.content for c in log.content if c.role == "user"]


async def _wrap_streaming_agent(
    hass: HomeAssistant, entry: MockConfigEntry, mode: str
) -> StreamingAgent:
    other = MockConfigEntry(domain="test_agent")
    other.add_to_hass(hass)
    target = StreamingAgent()
    target.hass = hass
    conversation.async_set_agent(hass, other, target)
    await _setup(
        hass,
        entry,
        **{CONF_AGENT: other.entry_id, CONF_SPEAKER_IN: mode, CONF_PROMPT: "Speaker: {name}"},
    )
    return target


@pytest.mark.parametrize("mode", [SPEAKER_IN_PROMPT, SPEAKER_IN_MESSAGE])
async def test_one_user_message_per_turn(
    hass: HomeAssistant,
    stack: Stack,
    entry: MockConfigEntry,
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack.enroll("will", "Will", 160)
    stack.enroll("carrie", "Carrie", 330)
    target = await _wrap_streaming_agent(hass, entry, mode)
    assert await async_setup_component(hass, "assist_pipeline", {})
    pipeline = await hass.data[KEY_ASSIST_PIPELINE].pipeline_store.async_create_item(
        {
            "name": "Test",
            "language": "pl",
            "conversation_engine": AGENT,
            "conversation_language": "pl",
            "stt_engine": STT,
            "stt_language": "pl",
            "prefer_local_intents": False,
            "tts_engine": None,
            "tts_language": None,
            "tts_voice": None,
            "wake_word_entity": None,
            "wake_word_id": None,
        }
    )
    for pitch, question in ((160, "First?"), (330, "Second?"), (420, "Third?")):
        monkeypatch.setattr(FakeAsr, "text", question)
        events = []
        await assist_pipeline.async_pipeline_from_audio_stream(
            hass,
            context=Context(),
            event_callback=events.append,
            stt_metadata=METADATA,
            stt_stream=_stream(pcm(voice(pitch, seed=3))),
            pipeline_id=pipeline.id,
            conversation_id="review",
            end_stage=assist_pipeline.PipelineStage.INTENT,
        )
        assert not [e.data for e in events if e.type == "error"]
        assert any(e.type == "intent-end" for e in events)
    assert len(target.inputs) == 3
    expected = ["First?", "Second?", "Third?"]
    if mode == SPEAKER_IN_MESSAGE:
        expected = [
            "[Speaker: Will] First?",
            "[Speaker: Carrie] Second?",
            f"[{unknown_prompt(hass.config.language)}] Third?",
        ]
    assert _user_messages(hass, "review") == expected


async def test_direct_call_without_an_active_log(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    """Called straight (an automation, conversation.process): no log open yet - the target
    opens it and logs the tagged request once."""
    stack.enroll("will", "Will", 160)
    target = await _wrap_streaming_agent(hass, entry, SPEAKER_IN_MESSAGE)
    await _transcribe(hass, pcm(voice(160, seed=7)))

    await conversation.async_converse(
        hass, "lights off", "direct", Context(), language="pl", agent_id=AGENT
    )

    assert target.inputs[-1].text == "[Speaker: Will] lights off"
    assert _user_messages(hass, "direct") == ["[Speaker: Will] lights off"]
