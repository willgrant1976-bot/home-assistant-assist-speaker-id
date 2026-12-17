"""Nobody recognized: the line tells a stranger's voice from a too-short request and an error."""

from __future__ import annotations

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_id.const import (
    CONF_AGENT,
    SHORT_PROMPTS,
    UNAVAILABLE_PROMPTS,
    UNKNOWN_PROMPTS,
    unknown_prompt,
)

from .conftest import Stack, pcm, voice
from .test_integration import AGENT, _setup, _target, _transcribe


@pytest.mark.parametrize("language", ["en", "pl", "fr", "en-GB"])
def test_unknown_prompt_by_reason(language: str) -> None:
    lang = language.split("-")[0]
    assert unknown_prompt(language) == UNKNOWN_PROMPTS[lang]
    assert unknown_prompt(language, "below threshold (0.41 < 0.50)") == UNKNOWN_PROMPTS[lang]
    assert unknown_prompt(language, "too short (0.4 s of speech)") == SHORT_PROMPTS[lang]
    assert unknown_prompt(language, "error") == UNAVAILABLE_PROMPTS[lang]


def test_every_unknown_line_drops_the_earlier_name() -> None:
    """Whatever the reason, no earlier speaker's name may carry over."""
    for table in (UNKNOWN_PROMPTS, SHORT_PROMPTS, UNAVAILABLE_PROMPTS):
        assert set(table) == {"en", "pl", "fr"}
    for lang, marker in (
        ("en", "Disregard any earlier speaker name."),
        ("pl", "Nie używaj imienia osoby rozpoznanej wcześniej."),
        ("fr", "Ignorez tout nom de locuteur donné plus tôt."),
    ):
        for table in (UNKNOWN_PROMPTS, SHORT_PROMPTS, UNAVAILABLE_PROMPTS):
            assert table[lang].endswith(marker)


async def test_too_short_request_gets_its_own_line(
    hass: HomeAssistant, stack: Stack, entry: MockConfigEntry
) -> None:
    stack.enroll("will", "Will", 160)
    agent_id, target = _target(hass)
    await _setup(hass, entry, **{CONF_AGENT: agent_id})
    hass.config.language = "en"

    await _transcribe(hass, pcm(voice(160, seconds=0.3, seed=3)))
    await conversation.async_converse(
        hass, "lights off", None, Context(), language="en", agent_id=AGENT
    )

    assert target.inputs[-1].extra_system_prompt == SHORT_PROMPTS["en"]
