# Changelog

## Unreleased

- `POST /api/utterance?text=...` (body: WAV): an utterance transcribed elsewhere (e.g. by a
  speech-to-text entity of Home Assistant) goes the same way as a transcript through the proxy -
  identification, the last utterance, an active enrollment - and the answer holds the same
  speaker fields.
- The upstream is optional: option `upstream: none` (or no `SPEAKER_ID_UPSTREAM`). Without it the
  Wyoming port describes no ASR program and answers `transcribe` with the error `no-upstream`.
- The speaker model is verified against its pinned SHA-256: the image build fails on a corrupted
  or tampered download (`MODEL_SHA256` build argument), and at start the service refuses a known
  model file that doesn't match. A downloaded model is checked before it is kept; a kept one that
  no longer matches is downloaded again once. Your own model file (no pinned checksum) is used as
  it is, with a warning in the log.
- Sample quality: every new sample gets audio warnings (`clipped`, `quiet`), saved with it and
  returned when it is added (`issues`); `GET /api/quality` lists every sample with them, plus
  `unlike_own_samples` (an outlier among the person's samples, from 5 on) and
  `sounds_like_other_speaker`. Older samples are checked from their recordings the first
  time. Warnings only - nothing is refused.
- Calibration: `gap` and `too_alike` per speaker, `pairs` and `warnings` for voices too alike.
- `DELETE /api/recordings[?speaker=id]`: deletes the saved recordings and keeps the
  voiceprints.
- Recognition statistics (`GET /api/stats`, `DELETE /api/stats` to reset): counts per voice
  (with the average score), unknown, ambiguous, too short, error - in `/data/stats.json`,
  numbers only; utterances of an enrollment are not counted.
- Uploaded WAVs (samples, `/api/identify`, `/api/utterance`) are checked before decoding:
  uncompressed PCM only, 8/16/32-bit, mono or stereo, 8-48 kHz, at most 60 s (read from the
  header first, so a file claiming hours is refused without decoding it). A broken, compressed
  or cut-off file is a clear HTTP 400 instead of a server error; a cut-off file keeps its
  whole frames.

## 0.4.0 - 2026-12-05

- No changes in the service; the version follows the integration 0.4.0 (French recording
  texts, an unknown voice no longer keeps the previous speaker's name). No need to rebuild.

## 0.3.1 - 2026-11-19

- Installs on Home Assistant OS again: the Dockerfile has a fixed `FROM python:3.12-slim-bookworm`
  and `build.yaml` is gone. Supervisor 2026.04+ ignored it and built from its Alpine base image,
  where `pip` is missing (`pip: not found`, #2).

## 0.3.0 - 2026-11-18

- Enrollment takes only utterances with words: an empty transcript or Whisper's usual
  hallucination on silence („Dziękuję.”, „Napisy stworzone przez społeczność Amara.org”) is no
  sample, even when the energy VAD found seconds of "speech" in room noise. The `enrollment`
  field says why an utterance was not taken: `rejected: no_text` or `too_short`.
  `samples/last` refuses such an utterance too.

## 0.2.0 - 2026-10-25

- Every voice sample keeps its recording (`/data/recordings/<speaker>/*.wav`, also for uploaded
  WAVs and `samples/last`) until the sample, the speaker or all their samples are deleted.
- Enrollment counts all samples of the speaker: `total` / `target` next to `done` / `count` -
  a third series of 10 reports 24 of 30.
- `POST /api/speakers/{id}/reset` - delete all samples, recordings and the own threshold, keep
  the speaker; `POST /api/rebuild` - embed all samples again from their recordings.
- `/api/speakers` reports `recordings`. `speakers.json` of 0.1.0 loads unchanged.

## 0.1.0 - 2026-10-24

First public release of the add-on.

- Wyoming proxy in front of a speech-to-text server (e.g. Whisper): audio unchanged,
  speaker recognition with the 3D-Speaker CAM++ model (sherpa-onnx) at the same time.
- HTTP API: voiceprints, voiceprint enrollment, threshold calibration, settings (threshold,
  margin, minimum speech) saved in `speakers.json`, last utterance (RAM, 10 min).
- Announcing the service to the Assist Speaker ID integration via the Supervisor (with an API token).
