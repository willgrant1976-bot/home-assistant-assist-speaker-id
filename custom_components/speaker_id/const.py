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
PROMPTS = {
    "pl": "Pyta: {name}.",
    "en": "The person speaking is {name}.",
    "fr": "La personne qui parle est {name}.",
}
# the same for a probable (not certain) speaker
PROBABLE_PROMPTS = {
    "pl": "Prawdopodobnie pyta: {name} - nie ma pewności, powiedz na początku, kogo rozpoznajesz.",
    "en": "The person speaking is probably {name} - not certain, say first who you recognize.",
    "fr": "La personne qui parle est probablement {name} - pas certain, dites d'abord qui vous "
    "reconnaissez.",
}
UNKNOWN_PROMPTS = {
    "pl": "Nie wiadomo, kto pyta. Nie używaj imienia osoby rozpoznanej wcześniej.",
    "en": "You don't know who is speaking. Disregard any earlier speaker name.",
    "fr": "Vous ne savez pas qui parle. Ignorez tout nom de locuteur donné plus tôt.",
}
# an unknown speaker because the request had too little speech (not a stranger's voice)
SHORT_PROMPTS = {
    "pl": "Wypowiedź była za krótka, żeby rozpoznać, kto pyta. "
    "Nie używaj imienia osoby rozpoznanej wcześniej.",
    "en": "The request was too short to recognize who is speaking. "
    "Disregard any earlier speaker name.",
    "fr": "La demande était trop courte pour reconnaître qui parle. "
    "Ignorez tout nom de locuteur donné plus tôt.",
}
# an unknown speaker because recognition failed (service error, not a stranger's voice)
UNAVAILABLE_PROMPTS = {
    "pl": "Rozpoznawanie, kto pyta, jest teraz niedostępne. "
    "Nie używaj imienia osoby rozpoznanej wcześniej.",
    "en": "Speaker recognition is unavailable for this request. "
    "Disregard any earlier speaker name.",
    "fr": "La reconnaissance du locuteur n'est pas disponible pour cette demande. "
    "Ignorez tout nom de locuteur donné plus tôt.",
}


# where the agent gets the speaker line (option "speaker_in"): "prompt" - the extra system
# prompt (default); "message" - in front of the request text, so the system prompt stays the
# same for the whole conversation (LLM features such as prompt caching and extended thinking
# bind earlier turns to the exact system prompt, which otherwise changes with the speaker)
CONF_SPEAKER_IN = "speaker_in"
SPEAKER_IN_PROMPT = "prompt"
SPEAKER_IN_MESSAGE = "message"


def default_prompt(language: str | None) -> str:
    return PROMPTS.get((language or "en").split("-")[0], PROMPTS["en"])


def probable_prompt(language: str | None) -> str:
    return PROBABLE_PROMPTS.get((language or "en").split("-")[0], PROBABLE_PROMPTS["en"])


def unknown_prompt(language: str | None, reason: str = "") -> str:
    """Line for nobody recognized; the reason tells a stranger's voice from too little speech
    ("too short ...") and a failed recognition ("error"), which agents may treat differently."""
    if reason == "error":
        table = UNAVAILABLE_PROMPTS
    elif reason.startswith("too short"):
        table = SHORT_PROMPTS
    else:
        table = UNKNOWN_PROMPTS
    return table.get((language or "en").split("-")[0], table["en"])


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
    "recognition": "sensor.speaker_id_recognition",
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
