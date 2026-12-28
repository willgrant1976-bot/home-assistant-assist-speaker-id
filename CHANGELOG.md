# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions: [SemVer](https://semver.org/).
Add-on (service) changes: [speaker_id/CHANGELOG.md](speaker_id/CHANGELOG.md).

## [Unreleased]

### Added
- **Wrapping a speech-to-text entity of Home Assistant** (e.g. Home Assistant Cloud) instead of
  a Wyoming upstream: options → **Speech to text**. The audio streams to that entity as before
  and is kept; the utterance and its text then go to the service, which recognizes the speaker.
  Enrollment, calibration, "Agent with speaker" and the sensors work unchanged. If speaker
  recognition fails, the transcript still goes through. Needs the add-on with `/api/utterance`.
- **"Agent with speaker": the speaker line before the request** (options → Agent and people →
  where the agent gets the speaker): `[The person speaking is Anna.] ...` instead of the
  system prompt, which then stays the same for the whole conversation. With extended
  thinking, Anthropic rejected a conversation in which two people took turns ("Invalid
  `signature` in `thinking` block ... The `system` prompt differs"); prompt caching now works
  across speakers too. The default is unchanged (system prompt). In an Assist conversation
  the tagged request takes the place of the transcript the pipeline already logged, so the
  chat history holds one user message per turn, not the plain and the tagged one.

- **Sample quality** (`speaker_id.check_quality`): every voice sample with its warnings -
  clipped or very quiet audio, unlike the person's other samples, or sounding more like
  somebody else. Warnings only: nothing is refused or changed, so a soft voice is never
  turned away. New samples are checked when recorded, older ones from their recordings.
- **Calibration: voices too alike** - per person `gap` and `too_alike`, and `pairs` and
  `warnings` for every two voices that are hard to tell apart (also on the **Calibration**
  sensor).
- **`speaker_id.delete_recordings`**: deletes the saved recordings (one person or everybody)
  and keeps the voiceprints, so recognition works as before.
- **Recognition statistics**: the **Recognized** sensor (% of requests with a recognized
  speaker, a graph in the history) with counts per voice, unknown, ambiguous, too short and
  error as attributes; `speaker_id.recognition_statistics` (with `reset`). Numbers only.
  Needs the add-on with `/api/stats`; with an older one the sensor is unavailable.

### Changed
- **"Agent with speaker": the unknown-voice line says why** nobody was recognized: a voice
  that matches no one ("You don't know who is speaking. ..."), a request with too little
  speech ("The request was too short to recognize who is speaking. ...") or failed
  recognition ("Speaker recognition is unavailable for this request. ..."). Every line still
  tells the agent to disregard any earlier speaker name; an agent can, for example, treat a
  stranger's voice (a guest, the TV) more carefully than a short "lights off".
- The integration sets up with a service that has no upstream ASR (`upstream: none`); its speech
  to text stays unavailable until an entity to wrap is chosen.

## [0.4.0] - 2026-12-05

### Added
- **French**: the guided recording and the calibration report speak French (#4, thanks
  @kamaradclimber), and the integration (setup, options, entities, actions), the add-on options
  and the speaker lines for the agent are translated too. A test checks that every language has
  every text.

### Fixed
- An unrecognized voice no longer gets the previous speaker's name. When a second person asked
  in the same conversation and the voice was not recognized, no speaker line was sent, so Home
  Assistant kept the earlier one and the agent answered with the first person's name. The agent
  is now told that it does not know who is speaking (#5, #6, thanks @chelming). Typed requests
  are unchanged.

## [0.3.1] - 2026-11-19

### Fixed
- The add-on (app) installs on Home Assistant OS again: the build failed with `pip: not found`,
  because Supervisor 2026.04+ no longer uses `build.yaml` and built from its own Alpine base image.
  The Dockerfile now names its Debian base image itself (#2). Needs the add-on 0.3.1; the
  integration itself is unchanged.

## [0.3.0] - 2026-11-18

### Added
- **Recording a voiceprint from the device**, like Wake Word Recorder: the Assist Speaker ID device
  has **Person** (a person of Home Assistant), **Satellite**, **Samples to record** (1-50, 10 by
  default) and the buttons **Start recording** / **Stop recording** - the satellite guides the
  recording, no `speaker_id.start_enrollment` to write. The voice gets the person's id and is mapped
  to the person in the options at once (without reloading, the recording goes on); a person already
  mapped adds to their voice. The **Recording** sensor shows the progress (`done`, `total`,
  `target`), also for the action. The choices survive a restart.
- **Calibrate** button: the report shows at once as a notification (a table per person: samples,
  worst own, closest other, separable, suggested threshold) and in the **Calibration** sensor
  (voices separable / overlap). It changes nothing; thresholds stay in the options.

### Changed
- The conversation agent streams its reply when the agent requests are passed to streams, so text
  to speech starts on the first sentence of a streaming LLM agent instead of waiting for the whole
  answer (#1, thanks @OptikCrash). A non-streaming agent and the agent's own replies work as before.

### Fixed
- Recording in a quiet room no longer saves noise as the person's voice: an utterance without words
  (Whisper heard nothing, or only its usual „Dziękuję.”) is no sample, and the satellite says
  „Nic nie usłyszałem.” instead of „Za krótko.”. Needs the add-on (service)
  0.3.0.

## [0.2.1] - 2026-11-12

### Added
- `async_last_recording(hass, max_age=None)` in `api.py`: the WAV of the last utterance for another
  integration to play, e.g. the [Intercom](https://github.com/witold-gren/home-assistant-intercom)
  through Assist Router („Komunikat do kuchni, ...” in the speaker's own voice); None without a
  fresh one.

## [0.2.0] - 2026-10-25

### Added
- Probable speaker: an unrecognized voice (below its person's threshold or too close to the
  runner-up) whose best similarity reaches the new option **Probable speaker from** (default
  0.40) is reported as `probable`, `probable_name`, `probable_person`, `probable_user_id` -
  sensor attributes, the `speaker_id_identified` event and `get_speaker()`. "Agent with
  speaker" adds a "probably {name}" prompt line; nothing runs as that person's user.
- Sensor attribute `user_id` (the recognized person's HA user).
- Adding samples in series: another enrollment adds to the saved samples and the satellite counts
  all of them („Dogrywam próbki głosu: Anna, zapisane są 20, nagrywam do 30”, „Nagrano 24 z 30”,
  „Gotowe. Wzorzec głosu: Anna, liczba próbek: 30.”). Needs the service 0.2.0, which keeps the
  recording of every sample; an older service counts the series only.
- Actions `speaker_id.reset_speaker` (delete the samples and recordings, keep the person) and
  `speaker_id.rebuild_voiceprints` (embed all samples again from their recordings). The thresholds
  options show samples and recordings per person; `delete_speaker` deletes the recordings too.

### Changed
- Entity ids no longer depend on the HA language: `sensor.speaker_id_last_speaker`,
  `stt.speaker_id_speech_to_text`, `conversation.speaker_id_agent`. Default ids of 0.1.x
  (e.g. `sensor.speaker_id_ostatni_mowca`) are renamed on setup; ids changed by hand stay.
  Pipelines that use the old speech-to-text id must be switched to the new one.

## [0.1.1] - 2026-10-25

### Added
- Logo images (`logo`, `dark_logo`) next to the icons in `brand/`.

## [0.1.0] - 2026-10-25

First public release of the Assist Speaker ID integration (domain `speaker_id`).

### Added
- `prefer_players` for announcements (`speaker_id.announce_last`, `async_announce_last()`):
  one speaker per room - an available media player (e.g. a HomePod) plays instead of the
  satellite in that room; a player in state `off` (a disconnected HomePod in Apple TV) counts as
  unavailable and the satellite plays; the room the announcement comes from gets nothing.
- Speech to text with the speaker ("Speech to text with speaker"); the result is available to
  the conversation agent of the same pipeline run (`get_speaker()`), the "Last speaker" sensor,
  the `speaker_id_identified` event.
- "Agent with speaker": passes requests to the chosen agent with a line about the speaker in
  the prompt.
- Guided voiceprint enrollment on a satellite (without the wake word), short agent replies
  during enrollment (`enrollment_reply()`), threshold calibration.
- Options: agent and people (linking voices to HA persons), recognition thresholds.
- "Reconfigure": change the host, ports and API token without losing the options.
- Announcements (intercom): `speaker_id.announce_last` - the speaker's recording on other speakers.
