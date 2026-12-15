"""Constants for Assist Speaker ID."""

DOMAIN = "speaker_id"

CONF_API_PORT = "api_port"
CONF_API_TOKEN = "api_token"
CONF_AGENT = "agent_id"
CONF_PEOPLE = "people"  # speaker id -> person entity id
CONF_SET_USER = "set_user"
CONF_PROMPT = "prompt"
# speech-to-text entity of Home Assistant to wrap (e.g. stt.home_assistant_cloud); unset:
# the service transcribes through its own Wyoming upstream (Whisper)
CONF_STT_ENTITY = "stt_entity"
# lowest similarity at which an unrecognized voice is still reported as "probably <person>"
CONF_PROBABLE_THRESHOLD = "probable_threshold"
DEFAULT_PROBABLE_THRESHOLD = 0.4

DEFAULT_PORT = 10350
DEFAULT_API_PORT = 10351
# line for the agent (LLM) in the HA language; {name} = the speaker's name
PROMPTS = {"pl": "Pyta: {name}.", "en": "The person speaking is {name}."}
# the same for a probable (not certain) speaker
PROBABLE_PROMPTS = {
    "pl": "Prawdopodobnie pyta: {name} - nie ma pewności, powiedz na początku, kogo rozpoznajesz.",
    "en": "The person speaking is probably {name} - not certain, say first who you recognize.",
}


# told to the agent when there was speech, but no voice was recognized (the option
# "unknown_line"): a voice nobody enrolled, e.g. a guest or the TV; or too little speech
UNKNOWN_PROMPTS = {
    "pl": "Nie rozpoznano głosu mówiącego.",
    "en": "The speaker's voice was not recognized.",
}
SHORT_PROMPTS = {
    "pl": "Wypowiedź była za krótka, żeby rozpoznać, kto mówi.",
    "en": "The request was too short to recognize who is speaking.",
}

# where the agent gets the speaker line (option "speaker_in"):
# "prompt" - the extra system prompt (default); "message" - in front of the request text,
# so the system prompt stays the same for the whole conversation (LLM features such as
# prompt caching and extended thinking bind earlier turns to the exact system prompt)
CONF_SPEAKER_IN = "speaker_in"
CONF_UNKNOWN_LINE = "unknown_line"
SPEAKER_IN_PROMPT = "prompt"
SPEAKER_IN_MESSAGE = "message"


def _for_language(table: dict[str, str], language: str | None) -> str:
    return table.get((language or "en").split("-")[0], table["en"])


def unknown_prompt(language: str | None, reason: str = "") -> str:
    table = SHORT_PROMPTS if reason.startswith("too short") else UNKNOWN_PROMPTS
    return _for_language(table, language)


def default_prompt(language: str | None) -> str:
    return PROMPTS.get((language or "en").split("-")[0], PROMPTS["en"])


def probable_prompt(language: str | None) -> str:
    return PROBABLE_PROMPTS.get((language or "en").split("-")[0], PROBABLE_PROMPTS["en"])


def prompt_for(stored: str | None, language: str | None) -> str:
    """The saved line; an unchanged default (from any language) follows the HA language."""
    if not stored or stored in PROMPTS.values():
        return default_prompt(language)
    return stored


EVENT_IDENTIFIED = f"{DOMAIN}_identified"
SIGNAL_RESULT = f"{DOMAIN}_result_{{entry_id}}"
# the enrollment or the calibration on the device changed (start, sample, end; a new report)
SIGNAL_ENROLLMENT = f"{DOMAIN}_enrollment_{{entry_id}}"
SIGNAL_CALIBRATION = f"{DOMAIN}_calibration_{{entry_id}}"
DEFAULT_SAMPLES = 10

# entity ids independent of the HA language (key = unique id suffix)
ENTITY_IDS = {
    "last_speaker": "sensor.speaker_id_last_speaker",
    "stt": "stt.speaker_id_speech_to_text",
    "conversation": "conversation.speaker_id_agent",
    "person": "select.speaker_id_person",
    "satellite": "select.speaker_id_satellite",
    "samples": "number.speaker_id_samples",
    "start_enrollment": "button.speaker_id_start_enrollment",
    "stop_enrollment": "button.speaker_id_stop_enrollment",
    "enrollment": "sensor.speaker_id_enrollment",
    "calibrate": "button.speaker_id_calibrate",
    "calibration": "sensor.speaker_id_calibration",
}
# default ids of earlier versions, built by HA from the translated name - renamed on setup
LEGACY_OBJECT_IDS = {
    "last_speaker": (
        "speaker_id_ostatni_mowca",
        "assist_speaker_id_ostatni_mowca",
        "assist_speaker_id_last_speaker",
    ),
    "stt": (
        "speaker_id_mowa_na_tekst_z_mowca",
        "assist_speaker_id_mowa_na_tekst_z_mowca",
        "assist_speaker_id_speech_to_text_with_speaker",
    ),
    "conversation": (
        "speaker_id_agent_z_mowca",
        "assist_speaker_id_agent_z_mowca",
        "assist_speaker_id_agent_with_speaker",
    ),
}
