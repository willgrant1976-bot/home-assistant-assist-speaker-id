"""Conversation agent wrapper: tells any agent who is speaking.

Pipelines use "Assist Speaker ID" as their conversation agent; it adds a line like "The
person speaking is Anna." to the extra system prompt (LLM agents read it), optionally
runs the request as that person's Home Assistant user, and passes everything on to
the configured agent. A probable speaker (not certain) only gets a "probably Anna" line.

With the option "speaker_in: message" the line goes in front of the request text as
"[The person speaking is Anna.] ..." instead, and the system prompt stays unchanged:
LLM features such as prompt caching and extended thinking bind earlier turns of a
conversation to the exact system prompt, which changes with the speaker otherwise.
"""

from __future__ import annotations

from dataclasses import replace
import logging
from typing import Literal

from homeassistant.components import conversation
from homeassistant.const import MATCH_ALL
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import SpeakerIdConfigEntry, device_info
from .api import enrollment_reply
from .const import (
    CONF_AGENT,
    CONF_PROMPT,
    CONF_SET_USER,
    CONF_SPEAKER_IN,
    ENTITY_IDS,
    SPEAKER_IN_MESSAGE,
    probable_prompt,
    prompt_for,
    unknown_prompt,
)
from .speaker import CURRENT

_LOGGER = logging.getLogger(__name__)

try:  # not exported by the conversation package; present since the chat log (2025.x)
    from homeassistant.components.conversation.chat_log import current_chat_log
except ImportError:  # pragma: no cover - a future Home Assistant without it
    current_chat_log = None
    _LOGGER.warning(
        "Home Assistant's active chat log isn't reachable: with the speaker before the "
        "request, each Assist turn may log the request twice (plain and tagged)"
    )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: SpeakerIdConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([SpeakerIdAgent(entry)])


class SpeakerIdAgent(conversation.ConversationEntity):
    _attr_has_entity_name = True
    _attr_translation_key = "agent"

    def __init__(self, entry: SpeakerIdConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}-conversation"
        self.entity_id = ENTITY_IDS["conversation"]  # the same in every HA language
        self._attr_device_info = device_info(entry)

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    @property
    def supports_streaming(self) -> bool:
        """Stream when the agent requests are passed to streams.

        That agent writes its reply into the same chat log the pipeline listens to, so text
        to speech can start on the first sentence ("Let me check...") instead of waiting
        for the whole answer.
        """
        if self.hass is None:
            return False
        info = conversation.async_get_agent_info(self.hass, self._target())
        return bool(info and info.supports_streaming)

    def _target(self) -> str:
        """The agent requests are passed to (Home Assistant's own when none, or itself)."""
        target = self._entry.options.get(CONF_AGENT) or conversation.HOME_ASSISTANT_AGENT
        return conversation.HOME_ASSISTANT_AGENT if target == self.entity_id else target

    async def async_process(
        self, user_input: conversation.ConversationInput
    ) -> conversation.ConversationResult:
        if (reply := enrollment_reply(self.hass)) is not None:
            # enrollment: a short message instead of a command, then the next sentence right away
            response = intent.IntentResponse(language=user_input.language)
            response.async_set_speech(reply[0])
            return conversation.ConversationResult(
                response=response,
                conversation_id=user_input.conversation_id,
                continue_conversation=reply[1],
            )
        options = self._entry.options
        target = self._target()
        context = user_input.context
        prompt = user_input.extra_system_prompt
        text = user_input.text
        speaker = CURRENT.get()
        line: str | None = None
        if speaker is not None and speaker.speaker:
            template = prompt_for(options.get(CONF_PROMPT), self.hass.config.language)
            line = template.format(name=speaker.name or speaker.speaker)
            if options.get(CONF_SET_USER) and speaker.user_id and not context.user_id:
                context = Context(user_id=speaker.user_id, parent_id=context.id)
        elif speaker is not None and speaker.probable:
            # not certain - the agent is told so, and nothing runs as that person's user
            line = probable_prompt(self.hass.config.language).format(
                name=speaker.probable_name or speaker.probable
            )
        elif speaker is not None:
            line = unknown_prompt(self.hass.config.language, speaker.reason)
        if line is not None:
            if options.get(CONF_SPEAKER_IN) == SPEAKER_IN_MESSAGE:
                # the system prompt stays the same for the whole conversation
                text = f"[{line}] {text}"
                _tag_active_turn(user_input.conversation_id, user_input.text, text)
            else:
                prompt = f"{prompt}\n{line}" if prompt else line
        return await conversation.async_converse(
            self.hass,
            text,
            user_input.conversation_id,
            context,
            language=user_input.language,
            agent_id=target,
            device_id=user_input.device_id,
            satellite_id=user_input.satellite_id,
            extra_system_prompt=prompt,
        )


def _tag_active_turn(conversation_id: str | None, original: str, tagged: str) -> None:
    """Put the tagged request in place of the plain one in the turn being processed.

    The Assist pipeline opens the chat log and logs the transcript before it calls this
    agent; the target agent then opens the same log with the tagged text, and Home
    Assistant adds a user message whenever the text differs from the last one - so the
    turn would hold both. Replacing the last user message keeps one per turn, with
    earlier turns and the pipeline's streaming listener untouched. Without an active log
    (a direct call) there is nothing to replace: the target logs the tagged text once.

    Only a user message of this turn is replaced (after the log's turn_start, where Home
    Assistant records it), and it keeps its timestamp. Chat log subscribers (the debug
    view) were told about the plain text and are not told about the replacement: Home
    Assistant has no event for changed content, and a second "added" event would show
    the request twice.
    """
    if current_chat_log is None:
        return
    log = current_chat_log.get()
    if log is None or log.conversation_id != conversation_id or not log.content:
        return
    index = len(log.content) - 1
    if index < getattr(log, "turn_start", 0):
        return  # the last message belongs to an earlier turn
    last = log.content[index]
    if last.role != "user" or last.content != original:
        return
    new = replace(last, content=tagged)
    object.__setattr__(new, "created", last.created)  # frozen; created is not an init field
    log.content[index] = new
