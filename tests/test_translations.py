"""Every language has every text: UI translations, add-on options, spoken and agent texts."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import yaml

from custom_components.speaker_id.const import PROBABLE_PROMPTS, PROMPTS, UNKNOWN_PROMPTS
from custom_components.speaker_id.enrollment import TEXTS
from custom_components.speaker_id.guide import MESSAGES

ROOT = Path(__file__).parents[1]
INTEGRATION = ROOT / "custom_components" / "speaker_id"
ADDON = ROOT / "speaker_id" / "translations"
LANGUAGES = sorted(p.stem for p in (INTEGRATION / "translations").glob("*.json"))
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _flat(tree: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def test_languages() -> None:
    assert LANGUAGES == ["en", "fr", "pl"]


@pytest.mark.parametrize("language", LANGUAGES)
def test_integration_translation_complete(language: str) -> None:
    strings = _flat(json.loads((INTEGRATION / "strings.json").read_text()))
    texts = _flat(json.loads((INTEGRATION / "translations" / f"{language}.json").read_text()))
    assert texts.keys() == strings.keys()
    for key, text in texts.items():
        assert set(PLACEHOLDER.findall(text)) == set(PLACEHOLDER.findall(strings[key])), key


@pytest.mark.parametrize("language", LANGUAGES)
def test_addon_translation_complete(language: str) -> None:
    english = _flat(yaml.safe_load((ADDON / "en.yaml").read_text()))
    texts = _flat(yaml.safe_load((ADDON / f"{language}.yaml").read_text()))
    assert texts.keys() == english.keys()


@pytest.mark.parametrize(
    "table", [PROMPTS, PROBABLE_PROMPTS, UNKNOWN_PROMPTS], ids=["known", "probable", "unknown"]
)
def test_agent_lines_in_every_language(table: dict[str, str]) -> None:
    assert sorted(table) == LANGUAGES
    for text in table.values():
        assert set(PLACEHOLDER.findall(text)) == set(PLACEHOLDER.findall(table["en"]))


@pytest.mark.parametrize("table", [MESSAGES, TEXTS], ids=["guide", "calibration"])
def test_spoken_texts_in_every_language(table: dict[str, dict[str, str]]) -> None:
    assert sorted(table) == LANGUAGES
    for language, texts in table.items():
        assert texts.keys() == table["en"].keys(), language
        for key, text in texts.items():
            expected = set(PLACEHOLDER.findall(table["en"][key]))
            assert set(PLACEHOLDER.findall(text)) == expected, (language, key)
