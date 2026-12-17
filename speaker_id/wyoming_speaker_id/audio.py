"""PCM helpers: format conversion, a simple energy VAD and WAV encode/decode."""

from __future__ import annotations

from dataclasses import dataclass
import io
import wave

import numpy as np

RATE = 16000
FRAME_SECONDS = 0.03
# speech frames: louder than the noise floor by this much (and above an absolute floor)
VAD_ABOVE_NOISE_DB = 10.0
VAD_FLOOR_DBFS = -50.0
# keep a little audio around speech so word edges are not cut off
VAD_HANGOVER_FRAMES = 5
# uploaded WAVs (samples, identification, utterances transcribed elsewhere): what is accepted
WAV_MAX_SECONDS = 60.0
WAV_RATES = (8000, 48000)
WAV_WIDTHS = (1, 2, 4)
WAV_CHANNELS = (1, 2)


@dataclass
class Utterance:
    """Mono float32 audio at RATE and the part of it that is speech."""

    audio: np.ndarray
    speech: np.ndarray

    @property
    def speech_seconds(self) -> float:
        return len(self.speech) / RATE


def pcm_to_float(pcm: bytes, rate: int, width: int, channels: int) -> np.ndarray:
    """Raw PCM (as Wyoming sends it) -> mono float32 at RATE."""
    if width == 2:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        samples = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels]
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(samples):
        # linear resampling is plenty for speaker embeddings
        duration = len(samples) / rate
        target = np.linspace(0, duration, int(duration * RATE), endpoint=False)
        samples = np.interp(target, np.arange(len(samples)) / rate, samples).astype(np.float32)
    return samples


def speech_only(audio: np.ndarray, max_seconds: float) -> np.ndarray:
    """Concatenated speech frames (energy VAD), at most `max_seconds` of them."""
    frame = int(RATE * FRAME_SECONDS)
    count = len(audio) // frame
    if count == 0:
        return audio[:0]
    frames = audio[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    dbfs = 20 * np.log10(rms)
    noise = float(np.percentile(dbfs, 10))
    voiced = dbfs > max(noise + VAD_ABOVE_NOISE_DB, VAD_FLOOR_DBFS)
    if VAD_HANGOVER_FRAMES:
        kernel = np.ones(2 * VAD_HANGOVER_FRAMES + 1)
        voiced = np.convolve(voiced.astype(float), kernel, mode="same") > 0
    speech = frames[voiced].reshape(-1)
    return speech[: int(max_seconds * RATE)]


def utterance(pcm: bytes, rate: int, width: int, channels: int, max_seconds: float) -> Utterance:
    audio = pcm_to_float(pcm, rate, width, channels)
    return Utterance(audio, speech_only(audio, max_seconds))


def to_wav(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def from_wav(data: bytes, max_seconds: float = WAV_MAX_SECONDS) -> np.ndarray:
    """An uploaded WAV -> mono float32 at RATE; anything else is a ValueError (HTTP 400).

    Only uncompressed PCM: 8/16/32-bit, mono or stereo, 8-48 kHz, at most `max_seconds`
    (checked from the header before decoding, and again from the data). A file cut short
    keeps the whole frames it has.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate, width, channels = wav.getframerate(), wav.getsampwidth(), wav.getnchannels()
            if channels not in WAV_CHANNELS:
                raise ValueError(f"WAV: {channels} channels (1 or 2 accepted)")
            if width not in WAV_WIDTHS:
                raise ValueError(f"WAV: {8 * width}-bit samples (8, 16 or 32-bit PCM accepted)")
            if not WAV_RATES[0] <= rate <= WAV_RATES[1]:
                raise ValueError(f"WAV: {rate} Hz (8000-48000 Hz accepted)")
            limit = int(max_seconds * rate)
            if wav.getnframes() > limit:
                raise ValueError(f"WAV: longer than {max_seconds:g} s")
            pcm = wav.readframes(limit + 1)
    except (wave.Error, EOFError) as err:
        raise ValueError(f"not a valid PCM WAV file ({err})") from err
    frame = width * channels
    pcm = pcm[: len(pcm) - len(pcm) % frame]  # a truncated file: whole frames only
    if len(pcm) // frame > limit:
        raise ValueError(f"WAV: longer than {max_seconds:g} s")
    if not pcm:
        raise ValueError("WAV: no audio")
    return pcm_to_float(pcm, rate, width, channels)
