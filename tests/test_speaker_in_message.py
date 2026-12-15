"""Options of the "Agent with speaker": the speaker line in the message, unrecognized voices."""

from __future__ import annotations

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import (
    CONF_AGENT,
    CONF_PROMPT,
    CONF_SPEAKER_IN,
    CONF_UNKNOWN_LINE,
    SPEAKER_IN_MESSAGE,
)

from .conftest import Stack, pcm, voice
from .test_integration import AGENT, _setup, _target, _transcribe


async def _ask(hass: HomeAssistant, text: str, prompt: str | None = "Jarvis.") -> None:
    await conversation.async_converse(
        hass, text, None, Context(), language="en", agent_id=AGENT, extra_system_prompt=prompt
    )


async def test_speaker_in_message_keeps_system_prompt(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    """Two people in turn: the system prompt never changes, the request text says who."""
    stack.enroll("will", "Will", 160)
    stack.enroll("carrie", "Carrie", 330)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id, CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE})

    await _transcribe(hass, pcm(voice(160, seed=3)))
    await _ask(hass, "what's the weather")
    await _transcribe(hass, pcm(voice(330, seed=3)))
    await _ask(hass, "and tomorrow")

    first, second = target.inputs[-2:]
    assert first.text == "[The person speaking is Will.] what's the weather"
    assert second.text == "[The person speaking is Carrie.] and tomorrow"
    assert first.extra_system_prompt == second.extra_system_prompt == "Jarvis."


async def test_speaker_in_message_uses_own_line(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(
        hass,
        entry,
        **{
            CONF_AGENT: agent_id,
            CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE,
            CONF_PROMPT: "Speaker: {name}",
        },
    )

    await _transcribe(hass, pcm(voice(160, seed=4)))
    await _ask(hass, "lights off", prompt=None)

    got = target.inputs[-1]
    assert got.text == "[Speaker: Will] lights off"
    assert not got.extra_system_prompt


async def test_unknown_line_for_a_stranger_and_for_too_little_speech(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(
        hass,
        entry,
        **{
            CONF_AGENT: agent_id,
            CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE,
            CONF_UNKNOWN_LINE: True,
        },
    )

    await _transcribe(hass, pcm(voice(420, seed=6)))  # nobody enrolled sounds like this
    await _ask(hass, "turn off the microwave")
    await _transcribe(hass, pcm(voice(160, seconds=0.4)))  # too short to tell
    await _ask(hass, "stop")

    stranger, short = target.inputs[-2:]
    assert stranger.text == "[The speaker's voice was not recognized.] turn off the microwave"
    assert short.text == "[The request was too short to recognize who is speaking.] stop"


async def test_unknown_line_is_off_by_default(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id})

    await _transcribe(hass, pcm(voice(420, seed=6)))
    await _ask(hass, "turn off the microwave")

    got = target.inputs[-1]
    assert got.text == "turn off the microwave"
    assert got.extra_system_prompt == "Jarvis."


async def test_unknown_line_in_system_prompt_mode(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id, CONF_UNKNOWN_LINE: True})

    await _transcribe(hass, pcm(voice(420, seed=6)))
    await _ask(hass, "turn off the microwave")

    got = target.inputs[-1]
    assert got.text == "turn off the microwave"
    assert got.extra_system_prompt == "Jarvis.\nThe speaker's voice was not recognized."


async def test_typed_text_gets_no_line(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    """No speech to text (typed in the app): no speaker, no "not recognized" either."""
    agent_id, target = _target(hass)
    await _setup(
        hass,
        entry,
        **{CONF_AGENT: agent_id, CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE, CONF_UNKNOWN_LINE: True},
    )

    await _ask(hass, "what time is it")

    assert target.inputs[-1].text == "what time is it"


async def test_options_form_saves_both(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    await _setup(hass, entry)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "people"}
    )
    assert result["type"] is FlowResultType.FORM
    await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE, CONF_UNKNOWN_LINE: True}
    )
    await hass.async_block_till_done()

    assert entry.options[CONF_SPEAKER_IN] == SPEAKER_IN_MESSAGE
    assert entry.options[CONF_UNKNOWN_LINE] is True
