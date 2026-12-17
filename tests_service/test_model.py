"""Speaker model files are verified against the pinned SHA-256 - fail closed."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import pytest

from wyoming_speaker_id import embedder
from wyoming_speaker_id.embedder import (
    DEFAULT_MODEL,
    MODEL_SHA256,
    ModelChecksumError,
    ensure_model,
    verify_model,
)

GOOD = b"the genuine model"
BAD = b"a tampered model"


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> str:
    """Pin the default model to the SHA-256 of GOOD; downloads serve whatever `served` holds."""
    monkeypatch.setitem(MODEL_SHA256, DEFAULT_MODEL, hashlib.sha256(GOOD).hexdigest())
    return DEFAULT_MODEL


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    state: dict[str, object] = {"body": GOOD, "calls": 0}

    def fake_urlretrieve(url: str, filename: Path) -> None:
        state["calls"] = int(state["calls"]) + 1
        Path(filename).write_bytes(state["body"])  # type: ignore[arg-type]

    monkeypatch.setattr(embedder.urllib.request, "urlretrieve", fake_urlretrieve)
    return state


def test_default_model_is_pinned_like_the_dockerfile() -> None:
    dockerfile = (Path(__file__).parents[1] / "speaker_id" / "Dockerfile").read_text()
    model = re.search(r"ARG MODEL=(\S+)", dockerfile)
    sha = re.search(r"ARG MODEL_SHA256=(\S+)", dockerfile)
    assert model and sha
    assert model.group(1) == DEFAULT_MODEL
    assert sha.group(1) == MODEL_SHA256[DEFAULT_MODEL]
    assert re.fullmatch(r"[0-9a-f]{64}", sha.group(1))
    assert "sha256sum -c" in dockerfile


def test_download_is_verified_and_kept(tmp_path: Path, pinned: str, served: dict) -> None:
    path = ensure_model(pinned, tmp_path)
    assert path == tmp_path / pinned
    assert path.read_bytes() == GOOD
    assert ensure_model(pinned, tmp_path) == path  # kept: no second download
    assert served["calls"] == 1


def test_tampered_download_is_refused_and_not_kept(
    tmp_path: Path, pinned: str, served: dict
) -> None:
    served["body"] = BAD
    with pytest.raises(ModelChecksumError):
        ensure_model(pinned, tmp_path)
    assert list(tmp_path.iterdir()) == []  # no model, no .part left behind


def test_corrupted_kept_model_is_downloaded_again(
    tmp_path: Path, pinned: str, served: dict
) -> None:
    (tmp_path / pinned).write_bytes(BAD)
    assert ensure_model(pinned, tmp_path).read_bytes() == GOOD
    assert served["calls"] == 1


def test_built_in_model_that_doesnt_match_is_refused(tmp_path: Path, pinned: str) -> None:
    built_in = tmp_path / pinned
    built_in.write_bytes(BAD)
    with pytest.raises(ModelChecksumError):
        verify_model(built_in)
    built_in.write_bytes(GOOD)
    assert verify_model(built_in) == built_in


def test_own_model_without_a_pin_is_used(tmp_path: Path, served: dict) -> None:
    own = tmp_path / "my_model.onnx"
    own.write_bytes(b"anything")
    assert ensure_model(str(own), tmp_path / "models") == own
    assert served["calls"] == 0
