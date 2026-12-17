"""Speaker embeddings with sherpa-onnx (CAM++ by default, any sherpa-onnx speaker model)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np

from .audio import RATE

_LOGGER = logging.getLogger(__name__)

MODELS_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
# 3D-Speaker CAM++ zh+en "advanced": in a test on 2026-10-23 (Piper voices and human recordings)
# EER ~0%, 3 s of speech in ~90 ms on a Jetson; CAM++ VoxCeleb (512 dimensions) had EER ~40%.
DEFAULT_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
# SHA-256 of known models: a download or a model file that doesn't match is refused (a
# corrupted or tampered file). Keep in step with MODEL_SHA256 in the Dockerfile.
MODEL_SHA256 = {
    DEFAULT_MODEL: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
}


class ModelChecksumError(ValueError):
    """A known model file whose SHA-256 is not the pinned one."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model(path: Path) -> Path:
    """The path of a model whose checksum is right; a model without a pinned checksum
    (your own file or another sherpa-onnx model) is used as it is, with a log line."""
    expected = MODEL_SHA256.get(path.name)
    if expected is None:
        _LOGGER.warning("No pinned checksum for speaker model %s - not verified", path.name)
        return path
    actual = sha256_of(path)
    if actual != expected:
        raise ModelChecksumError(
            f"speaker model {path.name}: SHA-256 {actual}, expected {expected}"
        )
    return path


def ensure_model(name_or_path: str, models_dir: Path) -> Path:
    """Path of a verified model file; a bare sherpa-onnx model name is downloaded once.

    A downloaded model is checked before it is kept; a kept model that no longer matches
    (a corrupted file) is downloaded again once.
    """
    path = Path(name_or_path)
    if path.is_file():
        return verify_model(path)
    target = models_dir / path.name
    if target.is_file():
        try:
            return verify_model(target)
        except ModelChecksumError as err:
            _LOGGER.warning("%s - downloading it again", err)
            target.unlink()
    _download(path.name, target)
    return target


def _download(name: str, target: Path) -> None:
    """Download into a .part file and keep it only when its checksum is right."""
    target.parent.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Downloading speaker model %s", name)
    tmp = target.with_name(target.name + ".part")
    try:
        urllib.request.urlretrieve(MODELS_URL + name, tmp)
        expected = MODEL_SHA256.get(name)
        if expected is None:
            _LOGGER.warning("No pinned checksum for speaker model %s - not verified", name)
        elif (actual := sha256_of(tmp)) != expected:
            raise ModelChecksumError(f"downloaded {name}: SHA-256 {actual}, expected {expected}")
        tmp.rename(target)
    finally:
        tmp.unlink(missing_ok=True)


class Embedder:
    """Thread-safe wrapper: sherpa-onnx extractor objects are not re-entrant."""

    def __init__(self, model: Path, threads: int) -> None:
        import sherpa_onnx  # heavy import, only where it is used

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=threads)
        if not config.validate():
            raise ValueError(f"invalid speaker model {model}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self._lock = threading.Lock()
        self.model = model.name
        self.dim = self._extractor.dim

    def embed(self, speech: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(RATE, speech.astype(np.float32))
            stream.input_finished()
            vector = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        _LOGGER.debug(
            "Embedding of %.1f s in %.0f ms",
            len(speech) / RATE,
            (time.perf_counter() - started) * 1000,
        )
        return vector
