"""Voiceprints: enrolled speakers, identification and threshold calibration.

A voiceprint is the mean of the speaker's L2-normalised sample embeddings,
normalised again. Identification is open-set: the best speaker wins only when
its cosine score reaches the threshold AND beats the runner-up by a margin;
otherwise the answer is "unknown" (None).

Each sample keeps its recording (WAV next to speakers.json, ``recordings/<id>/``) until the
sample, the speaker or all their samples (reset) are deleted - voiceprints can then be built
again from the recordings (another model, other settings). Voice recordings and voiceprints
are biometric data: they never leave the service.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any
import uuid

import numpy as np

from .audio import RATE, from_wav, speech_only, to_wav
from .quality import LIKE_OTHER, UNLIKE_OWN, audio_issues, outliers

_LOGGER = logging.getLogger(__name__)

STORE_VERSION = 1
SPEAKER_ID = re.compile(r"^[a-z0-9_]{1,32}$")
# calibration needs a few samples per speaker to say anything useful
MIN_CALIBRATION_SAMPLES = 3
# speech checked for audio quality (level, clipping) of a sample's recording
QUALITY_SECONDS = 30.0
# calibration: two speakers whose voiceprints score at least this against each other, or
# whose own and other scores are closer than SIMILAR_GAP, get a "too alike" warning
SIMILAR_VOICEPRINTS = 0.6
SIMILAR_GAP = 0.1


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


@dataclass
class Sample:
    embedding: np.ndarray
    added: str
    seconds: float = 0.0
    text: str = ""
    recording: str = ""  # WAV file name in recordings/<speaker>/, "" = no recording
    issues: list[str] | None = None  # audio warnings (quality.py); None = not checked yet

    def to_dict(self) -> dict[str, Any]:
        data = {
            "embedding": [round(float(x), 6) for x in self.embedding],
            "added": self.added,
            "seconds": round(self.seconds, 2),
            "text": self.text,
            "recording": self.recording,
        }
        if self.issues is not None:
            data["issues"] = list(self.issues)
        return data

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Sample:
        return Sample(
            embedding=normalize(np.asarray(data["embedding"], dtype=np.float32)),
            added=data.get("added", ""),
            seconds=float(data.get("seconds", 0.0)),
            text=data.get("text", ""),
            recording=data.get("recording", ""),
            issues=data.get("issues"),
        )


@dataclass
class Speaker:
    id: str
    name: str
    threshold: float | None = None  # None = the global threshold
    samples: list[Sample] = field(default_factory=list)

    def voiceprint(self, skip: int | None = None) -> np.ndarray | None:
        vectors = [s.embedding for i, s in enumerate(self.samples) if i != skip]
        if not vectors:
            return None
        return normalize(np.mean(vectors, axis=0))

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "threshold": self.threshold,
            "samples": len(self.samples),
            "recordings": sum(1 for s in self.samples if s.recording),
            "seconds": round(sum(s.seconds for s in self.samples), 1),
        }


@dataclass
class Identification:
    speaker: str | None  # None = unknown
    name: str | None
    score: float  # cosine score of the best speaker (also when rejected)
    scores: dict[str, float]
    reason: str  # why accepted or rejected - for logs and calibration

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "speaker_name": self.name,
            "speaker_score": round(self.score, 3),
            "speaker_scores": {k: round(v, 3) for k, v in self.scores.items()},
            "speaker_reason": self.reason,
        }


class SpeakerStore:
    """Enrolled speakers persisted in a JSON file (atomic writes, thread-safe)."""

    def __init__(
        self,
        path: Path,
        threshold: float,
        margin: float,
        min_speech: float = 1.0,
        recordings: Path | None = None,
    ) -> None:
        self.path = path
        self.recordings = recordings or path.parent / "recordings"
        # start values (add-on options / environment variables); values set later through
        # the API (integration options in HA) are saved in the file and take precedence
        self.threshold = threshold
        self.margin = margin
        self.min_speech = min_speech
        self.settings_from = "startup"
        self.speakers: dict[str, Speaker] = {}
        self._lock = threading.RLock()
        self.load()

    # --- persistence ---

    def load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        with self._lock:
            self.speakers = {
                sid: Speaker(
                    id=sid,
                    name=s.get("name", sid),
                    threshold=s.get("threshold"),
                    samples=[Sample.from_dict(x) for x in s.get("samples", [])],
                )
                for sid, s in data.get("speakers", {}).items()
            }
            if settings := data.get("settings"):
                self.threshold = float(settings.get("threshold", self.threshold))
                self.margin = float(settings.get("margin", self.margin))
                self.min_speech = float(settings.get("min_speech", self.min_speech))
                self.settings_from = "file"
        _LOGGER.info(
            "Loaded %d speaker(s) from %s; threshold %.2f, margin %.2f, min speech %.1f s (%s)",
            len(self.speakers),
            self.path,
            self.threshold,
            self.margin,
            self.min_speech,
            self.settings_from,
        )

    def save(self) -> None:
        with self._lock:
            data: dict[str, Any] = {
                "version": STORE_VERSION,
                "speakers": {
                    sid: {
                        "name": s.name,
                        "threshold": s.threshold,
                        "samples": [x.to_dict() for x in s.samples],
                    }
                    for sid, s in self.speakers.items()
                },
            }
            if self.settings_from == "file":
                data["settings"] = self.settings()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".speakers-")
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False)
            os.replace(tmp, self.path)

    # --- settings ---

    def settings(self) -> dict[str, float]:
        return {"threshold": self.threshold, "margin": self.margin, "min_speech": self.min_speech}

    def set_settings(
        self,
        threshold: float | None = None,
        margin: float | None = None,
        min_speech: float | None = None,
    ) -> dict[str, float]:
        """Shared threshold, margin, minimum speech - saved in the file (survive a restart)."""
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold: 0-1")
        if margin is not None and not 0.0 <= margin <= 0.5:
            raise ValueError("margin: 0-0.5")
        if min_speech is not None and not 0.3 <= min_speech <= 5.0:
            raise ValueError("min_speech: 0.3-5 s")
        with self._lock:
            if threshold is not None:
                self.threshold = threshold
            if margin is not None:
                self.margin = margin
            if min_speech is not None:
                self.min_speech = min_speech
            self.settings_from = "file"
            self.save()
            return self.settings()

    # --- management ---

    def upsert(self, speaker_id: str, name: str | None, threshold: float | None) -> Speaker:
        if not SPEAKER_ID.match(speaker_id):
            raise ValueError("speaker id: 1-32 characters a-z, 0-9, _")
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold: 0-1")
        with self._lock:
            speaker = self.speakers.get(speaker_id)
            if speaker is None:
                speaker = self.speakers[speaker_id] = Speaker(speaker_id, name or speaker_id)
            if name:
                speaker.name = name
            speaker.threshold = threshold
            self.save()
            return speaker

    def delete(self, speaker_id: str) -> bool:
        """Forget a speaker: voiceprint, samples and recordings."""
        with self._lock:
            if self.speakers.pop(speaker_id, None) is None:
                return False
            self.save()
            shutil.rmtree(self.recordings / speaker_id, ignore_errors=True)
            return True

    def reset(self, speaker_id: str) -> Speaker:
        """Delete all samples and recordings of a speaker, keep the speaker (name). Their own
        threshold goes too - it was calibrated for the old samples."""
        with self._lock:
            speaker = self.speakers[speaker_id]
            speaker.samples = []
            speaker.threshold = None
            self.save()
            shutil.rmtree(self.recordings / speaker_id, ignore_errors=True)
            return speaker

    def add_sample(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        seconds: float,
        text: str = "",
        audio: np.ndarray | None = None,
    ) -> float | None:
        """Add a sample (with its recording when ``audio`` is given); returns its score
        against the voiceprint before adding (None for the first sample) - a low score
        means a wrong person or a bad recording."""
        with self._lock:
            speaker = self.speakers[speaker_id]
            before = speaker.voiceprint()
            vector = normalize(np.asarray(embedding, dtype=np.float32))
            now = datetime.now(UTC)
            recording = self._write_recording(speaker_id, now, audio) if audio is not None else ""
            issues = (
                audio_issues(audio, speech_only(audio, QUALITY_SECONDS))
                if audio is not None
                else None
            )
            speaker.samples.append(
                Sample(vector, now.isoformat(timespec="seconds"), seconds, text, recording, issues)
            )
            self.save()
            return None if before is None else float(np.dot(vector, before))

    def sample_issues(self, speaker_id: str, index: int = -1) -> list[str]:
        """Audio warnings of a sample (the newest by default)."""
        with self._lock:
            return list(self.speakers[speaker_id].samples[index].issues or [])

    def delete_sample(self, speaker_id: str, index: int) -> bool:
        with self._lock:
            samples = self.speakers[speaker_id].samples
            if not 0 <= index < len(samples):
                return False
            removed = samples.pop(index)
            self.save()
            if removed.recording:
                (self.recordings / speaker_id / removed.recording).unlink(missing_ok=True)
            return True

    def _write_recording(self, speaker_id: str, at: datetime, audio: np.ndarray) -> str:
        folder = self.recordings / speaker_id
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{at:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}.wav"
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".rec-")
        with os.fdopen(fd, "wb") as file:
            file.write(to_wav(audio))
        os.replace(tmp, folder / name)
        return name

    def rebuild(
        self, embed: Callable[[np.ndarray], np.ndarray], max_seconds: float
    ) -> dict[str, dict[str, int]]:
        """Embed every sample again from its recording (e.g. after changing the model).

        Samples without a recording (older versions) or whose recording is missing or has
        too little speech keep their embedding. Embedding runs outside the lock.
        """
        with self._lock:
            jobs = [
                (sid, sample.recording)
                for sid, speaker in self.speakers.items()
                for sample in speaker.samples
                if sample.recording
            ]
        fresh: dict[tuple[str, str], np.ndarray] = {}
        for sid, recording in jobs:
            path = self.recordings / sid / recording
            if not path.is_file():
                continue
            speech = speech_only(from_wav(path.read_bytes()), max_seconds)
            if len(speech) / RATE >= self.min_speech:
                fresh[(sid, recording)] = normalize(np.asarray(embed(speech), dtype=np.float32))
        report: dict[str, dict[str, int]] = {}
        with self._lock:
            for sid, speaker in self.speakers.items():
                counts = report[sid] = {"rebuilt": 0, "without_recording": 0, "kept": 0}
                for sample in speaker.samples:
                    if not sample.recording:
                        counts["without_recording"] += 1
                    elif (vector := fresh.get((sid, sample.recording))) is not None:
                        sample.embedding = vector
                        counts["rebuilt"] += 1
                    else:
                        counts["kept"] += 1
            self.save()
        return report

    def delete_recordings(self, speaker_id: str | None = None) -> dict[str, int]:
        """Delete the saved recordings (all speakers, or one) and keep the voiceprints.

        Recognition works as before; only rebuilding voiceprints (another model) and the
        audio checks of these samples need the recordings, so they are no longer possible
        for them. Copies in earlier backups are not touched.
        """
        with self._lock:
            if speaker_id is not None and speaker_id not in self.speakers:
                raise LookupError(f"unknown speaker {speaker_id}")
            ids = [speaker_id] if speaker_id is not None else list(self.speakers)
            report = {}
            for sid in ids:
                count = 0
                for sample in self.speakers[sid].samples:
                    if sample.recording:
                        sample.recording = ""
                        count += 1
                report[sid] = count
            self.save()
            for sid in ids:
                shutil.rmtree(self.recordings / sid, ignore_errors=True)
            return report

    def check_recordings(self, max_seconds: float = QUALITY_SECONDS) -> int:
        """Audio checks of samples saved before they existed (from their recordings);
        returns how many samples were checked now."""
        with self._lock:
            jobs = [
                (sid, sample.recording)
                for sid, speaker in self.speakers.items()
                for sample in speaker.samples
                if sample.issues is None and sample.recording
            ]
        found: dict[tuple[str, str], list[str]] = {}
        for sid, recording in jobs:
            path = self.recordings / sid / recording
            if path.is_file():
                try:
                    audio = from_wav(path.read_bytes())
                except ValueError:
                    continue
                found[(sid, recording)] = audio_issues(audio, speech_only(audio, max_seconds))
        if found:
            with self._lock:
                for sid, speaker in self.speakers.items():
                    for sample in speaker.samples:
                        issues = found.get((sid, sample.recording))
                        if issues is not None and sample.issues is None:
                            sample.issues = issues
                self.save()
        return len(found)

    def quality(self) -> dict[str, Any]:
        """Every sample with its warnings: audio (clipped, quiet), and - with enough samples -
        unlike the speaker's other samples, or sounding more like somebody else.

        Warnings only: a flagged sample can be deleted (and recorded again), nothing else
        changes. "flagged" lists (speaker, sample index) pairs worth a look.
        """
        with self._lock:
            speakers = list(self.speakers.values())
            prints = {s.id: s.voiceprint() for s in speakers}
        report: dict[str, Any] = {"speakers": {}, "flagged": []}
        for speaker in speakers:
            own = [
                float(np.dot(sample.embedding, vp))
                if (vp := speaker.voiceprint(skip=i)) is not None
                else None
                for i, sample in enumerate(speaker.samples)
            ]
            scored = [score for score in own if score is not None]
            unlike = iter(outliers(scored))
            entries = []
            for i, (sample, score) in enumerate(zip(speaker.samples, own, strict=True)):
                issues = list(sample.issues or [])
                if score is not None and next(unlike):
                    issues.append(UNLIKE_OWN)
                other_id, other_score = None, None
                for oid, vp in prints.items():
                    if oid != speaker.id and vp is not None:
                        value = float(np.dot(sample.embedding, vp))
                        if other_score is None or value > other_score:
                            other_id, other_score = oid, value
                if (
                    score is not None
                    and other_score is not None
                    and len(speaker.samples) >= MIN_CALIBRATION_SAMPLES
                    and other_score >= score
                ):
                    issues.append(LIKE_OTHER)
                entries.append(
                    {
                        "index": i,
                        "added": sample.added,
                        "text": sample.text,
                        "seconds": round(sample.seconds, 2),
                        "recording": bool(sample.recording),
                        "own_score": None if score is None else round(score, 3),
                        "closest_other": other_id,
                        "closest_other_score": (
                            None if other_score is None else round(other_score, 3)
                        ),
                        "audio_checked": sample.issues is not None,
                        "issues": issues,
                    }
                )
                if issues:
                    report["flagged"].append({"speaker": speaker.id, "index": i, "issues": issues})
            report["speakers"][speaker.id] = {"name": speaker.name, "samples": entries}
        return report

    # --- identification ---

    def identify(self, embedding: np.ndarray) -> Identification:
        vector = normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            prints = {
                sid: (s, vp)
                for sid, s in self.speakers.items()
                if (vp := s.voiceprint()) is not None
            }
        scores = {sid: float(np.dot(vector, vp)) for sid, (_, vp) in prints.items()}
        if not scores:
            return Identification(None, None, 0.0, {}, "no enrolled speakers")
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        best_id, best = ranked[0]
        speaker = prints[best_id][0]
        threshold = speaker.threshold if speaker.threshold is not None else self.threshold
        if best < threshold:
            return Identification(
                None, None, best, scores, f"{best_id} below threshold {threshold:.2f}"
            )
        if len(ranked) > 1 and best - ranked[1][1] < self.margin:
            return Identification(
                None, None, best, scores, f"{best_id} too close to {ranked[1][0]}"
            )
        return Identification(best_id, speaker.name, best, scores, "match")

    # --- calibration ---

    def calibrate(self) -> dict[str, Any]:
        """Per speaker: leave-one-out scores of own samples vs scores of everybody
        else's samples against this voiceprint; suggested threshold in between.

        `separable` False means some impostor sample scores at least as high as
        some own sample - such speakers need more (or cleaner) samples.
        """
        with self._lock:
            speakers = list(self.speakers.values())
        report: dict[str, Any] = {"speakers": {}, "margin": self.margin}
        for speaker in speakers:
            if len(speaker.samples) < MIN_CALIBRATION_SAMPLES:
                report["speakers"][speaker.id] = {
                    "samples": len(speaker.samples),
                    "note": f"needs at least {MIN_CALIBRATION_SAMPLES} samples",
                }
                continue
            own = [
                float(np.dot(sample.embedding, speaker.voiceprint(skip=i)))
                for i, sample in enumerate(speaker.samples)
            ]
            voiceprint = speaker.voiceprint()
            others = [
                float(np.dot(sample.embedding, voiceprint))
                for other in speakers
                if other.id != speaker.id
                for sample in other.samples
            ]
            low_own = float(np.percentile(own, 10))
            high_other = max(others) if others else 0.0
            suggested = (low_own + high_other) / 2 if others else low_own - 0.1
            report["speakers"][speaker.id] = {
                "samples": len(speaker.samples),
                "own_min": round(min(own), 3),
                "own_p10": round(low_own, 3),
                "own_mean": round(float(np.mean(own)), 3),
                "others_max": round(high_other, 3),
                "separable": not others or min(own) > high_other,
                "gap": round(low_own - high_other, 3) if others else None,
                "too_alike": bool(others) and low_own - high_other < SIMILAR_GAP,
                "suggested_threshold": round(float(np.clip(suggested, 0.2, 0.9)), 3),
            }
        # voiceprints against each other: how alike two enrolled voices are
        by_id = {s.id: s for s in speakers}
        prints = [(s.id, vp) for s in speakers if (vp := s.voiceprint()) is not None]

        def close(a: str, va: np.ndarray, b: str) -> bool:
            """b's samples score within SIMILAR_GAP of a's own (10th percentile) on a's
            voiceprint - a needs a threshold too near b to be sure."""
            low_own = report["speakers"][a].get("own_p10")
            if low_own is None or not by_id[b].samples:
                return False
            high_b = max(float(np.dot(sample.embedding, va)) for sample in by_id[b].samples)
            return low_own - high_b < SIMILAR_GAP

        pairs = []
        for i, (a, va) in enumerate(prints):
            for b, vb in prints[i + 1 :]:
                similarity = float(np.dot(va, vb))
                alike = similarity >= SIMILAR_VOICEPRINTS or close(a, va, b) or close(b, vb, a)
                pairs.append(
                    {"speakers": [a, b], "similarity": round(similarity, 3), "too_alike": alike}
                )
        report["pairs"] = pairs
        report["warnings"] = [
            f"{p['speakers'][0]} and {p['speakers'][1]} sound alike (voiceprints "
            f"{p['similarity']:.2f}) - more varied samples of both help"
            for p in pairs
            if p["too_alike"]
        ]
        return report

    def apply_calibration(self, report: dict[str, Any]) -> None:
        with self._lock:
            for sid, entry in report["speakers"].items():
                if "suggested_threshold" in entry and sid in self.speakers:
                    self.speakers[sid].threshold = entry["suggested_threshold"]
            self.save()
