"""Option "speaker_in": the speaker line before the request instead of the system prompt."""

from __future__ import annotations

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import (
    CONF_AGENT,
    CONF_PROMPT,
    CONF_SPEAKER_IN,
    SPEAKER_IN_MESSAGE,
)

from .conftest import Stack, pcm, voice
from .test_integration import AGENT, _setup, _target, _transcribe


async def _ask(hass: HomeAssistant, text: str, prompt: str | None = "Jarvis.") -> None:
    await conversation.async_converse(
        hass, text, None, Context(), language="en", agent_id=AGENT, extra_system_prompt=prompt
    )


async def test_two_people_in_turn_keep_the_system_prompt(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    """The system prompt never changes between speakers; the request text says who."""
    stack.enroll("will", "Will", 160)
    stack.enroll("carrie", "Carrie", 330)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id, CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE})

    await _transcribe(hass, pcm(voice(160, seed=3)))
    await _ask(hass, "what's the weather")
    await _transcribe(hass, pcm(voice(330, seed=3)))
    await _ask(hass, "and tomorrow")
    await _transcribe(hass, pcm(voice(420, seed=6)))  # nobody enrolled sounds like this
    await _ask(hass, "turn it off")

    will, carrie, stranger = target.inputs[-3:]
    assert will.text == "[The person speaking is Will.] what's the weather"
    assert carrie.text == "[The person speaking is Carrie.] and tomorrow"
    assert stranger.text.startswith("[You don't know who is speaking.")
    assert stranger.text.endswith("] turn it off")
    assert {i.extra_system_prompt for i in (will, carrie, stranger)} == {"Jarvis."}


async def test_own_line_before_the_request(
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


async def test_system_prompt_stays_the_default(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id})

    await _transcribe(hass, pcm(voice(160, seed=4)))
    await _ask(hass, "lights off")

    got = target.inputs[-1]
    assert got.text == "lights off"
    assert got.extra_system_prompt == "Jarvis.\nThe person speaking is Will."


async def test_typed_text_gets_nothing_before_it(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id, CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE})

    await _ask(hass, "what time is it")

    assert target.inputs[-1].text == "what time is it"


async def test_options_form_saves_it(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    await _setup(hass, entry)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"next_step_id": "people"}
    )
    assert result["type"] is FlowResultType.FORM
    await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_SPEAKER_IN: SPEAKER_IN_MESSAGE}
    )
    await hass.async_block_till_done()

    assert entry.options[CONF_SPEAKER_IN] == SPEAKER_IN_MESSAGE
