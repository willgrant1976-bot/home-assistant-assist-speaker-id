"""Recognition statistics: counts and average scores only - no audio, no text, no times of
single requests. Kept in stats.json next to speakers.json, so they survive a restart; reset
through the API. Utterances taken during an enrollment are not counted.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

_LOGGER = logging.getLogger(__name__)

# outcomes besides a recognized speaker (counted under "speakers")
UNKNOWN = "unknown"  # a voice that matches no one well enough
AMBIGUOUS = "ambiguous"  # two speakers too close to tell apart
TOO_SHORT = "too_short"  # too little speech to tell
ERROR = "error"  # identification failed
OUTCOMES = (UNKNOWN, AMBIGUOUS, TOO_SHORT, ERROR)


def outcome_of(speaker: str | None, reason: str) -> str | None:
    """None for a recognized speaker, otherwise which kind of unknown."""
    if speaker:
        return None
    if reason == "error":
        return ERROR
    if reason.startswith("too short"):
        return TOO_SHORT
    if " too close to " in reason:
        return AMBIGUOUS
    return UNKNOWN


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Stats:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data = self._empty()
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("speakers"), dict):
                self._data = {**self._empty(), **loaded}
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as err:
            _LOGGER.warning("Statistics not read (%s) - starting again", err)

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"since": _now(), "speakers": {}, **{name: 0 for name in OUTCOMES}}

    def count(self, speaker: str | None, reason: str, score: float = 0.0) -> None:
        with self._lock:
            kind = outcome_of(speaker, reason)
            if kind is None:
                entry = self._data["speakers"].setdefault(speaker, {"count": 0, "score_sum": 0.0})
                entry["count"] += 1
                entry["score_sum"] += float(score)
            else:
                self._data[kind] += 1
            self._save()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            before = self.to_dict()
            self._data = self._empty()
            self._save()
            return before

    def to_dict(self) -> dict[str, Any]:
        data = self._data
        speakers = {
            sid: {
                "count": entry["count"],
                "mean_score": round(entry["score_sum"] / entry["count"], 3)
                if entry["count"]
                else None,
            }
            for sid, entry in data["speakers"].items()
        }
        recognized = sum(entry["count"] for entry in speakers.values())
        total = recognized + sum(data[name] for name in OUTCOMES)
        return {
            "since": data["since"],
            "total": total,
            "recognized": recognized,
            "recognized_share": round(recognized / total, 3) if total else None,
            "speakers": speakers,
            **{name: data[name] for name in OUTCOMES},
        }

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".stats-")
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(self._data, file)
            os.replace(tmp, self.path)
        except OSError as err:  # statistics must never break recognition
            _LOGGER.warning("Statistics not saved: %s", err)
