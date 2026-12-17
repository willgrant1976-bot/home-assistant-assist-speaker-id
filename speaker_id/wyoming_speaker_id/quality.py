"""Quality of enrollment samples: warnings only, nothing is refused.

Audio: a clipped (distorted) recording, or very quiet speech. A soft voice is normal - it
is a warning to look at, never a reason to drop the sample.

Consistency (once a speaker has enough samples): a sample that doesn't sound like the
speaker's other samples (leave-one-out score far below theirs), or one that sounds more like
somebody else (e.g. the TV, or the other person, recorded by mistake). Too few samples make
these comparisons unstable, so they are skipped until MIN_CONSISTENCY_SAMPLES.
"""

from __future__ import annotations

import numpy as np

# |sample| at or above this counts as clipped; more than CLIPPED_SHARE of the speech -> warning
CLIPPED_LEVEL = 0.99
CLIPPED_SHARE = 0.005
# speech quieter than this (RMS, dBFS) -> warning
QUIET_DBFS = -42.0
# consistency checks need this many samples of the speaker (including the one checked)
MIN_CONSISTENCY_SAMPLES = 5
# a leave-one-out score this many robust deviations below the speaker's median -> outlier
OUTLIER_DEVIATIONS = 3.0
# ... and at least this far below it (a very consistent speaker has a tiny spread)
OUTLIER_MIN_GAP = 0.08

CLIPPED = "clipped"
QUIET = "quiet"
UNLIKE_OWN = "unlike_own_samples"
LIKE_OTHER = "sounds_like_other_speaker"


def speech_dbfs(speech: np.ndarray) -> float | None:
    if len(speech) == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(speech, dtype=np.float64))))
    return 20 * np.log10(max(rms, 1e-9))


def audio_issues(audio: np.ndarray, speech: np.ndarray) -> list[str]:
    """Warnings about one recording: clipped and/or quiet speech."""
    issues = []
    checked = speech if len(speech) else audio
    if len(checked) and float(np.mean(np.abs(checked) >= CLIPPED_LEVEL)) > CLIPPED_SHARE:
        issues.append(CLIPPED)
    level = speech_dbfs(speech)
    if level is not None and level < QUIET_DBFS:
        issues.append(QUIET)
    return issues


def outliers(scores: list[float]) -> list[bool]:
    """Which leave-one-out scores are far below the rest (median and MAD - robust to the
    outliers themselves); all False below MIN_CONSISTENCY_SAMPLES."""
    if len(scores) < MIN_CONSISTENCY_SAMPLES:
        return [False] * len(scores)
    values = np.asarray(scores)
    median = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - median)))
    limit = median - max(OUTLIER_DEVIATIONS * spread, OUTLIER_MIN_GAP)
    return [bool(v < limit) for v in values]
