import json
from pathlib import Path

import pytest

from asa_m2.phonemes.mapping import map_espeak_sequence

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "asa_m2" / "resources"


def _load(name: str) -> dict:
    return json.loads((RESOURCES / name).read_text(encoding="utf-8"))


MAPPING = _load("espeak_ipa_to_arpabet.json")
VOCAB = _load("wav2vec2_xlsr_53_espeak_cv_ft_vocab.json")
PHONE_TO_ID = _load("phone_to_id.json")["phone_to_id"]
STANDARD_ENTRIES = [entry for entry in MAPPING["entries"] if entry["confidence"] == "standard"]


@pytest.mark.parametrize(
    ("source_token", "arpabet"),
    [(entry["source_token"], entry["arpabet"]) for entry in STANDARD_ENTRIES],
)
def test_every_standard_entry_maps_to_its_arpabet(source_token: str, arpabet: list[str]) -> None:
    assert map_espeak_sequence([source_token]) == arpabet


def test_unknown_token_returns_marker_and_is_counted() -> None:
    stats: dict[str, int] = {}

    assert "NOT_IN_VOCAB" not in VOCAB
    assert map_espeak_sequence(["NOT_IN_VOCAB"], stats=stats) == ["<UNK>"]
    assert stats == {"unknown": 1}


def test_ambiguous_proposal_stays_unresolved_until_reviewed() -> None:
    stats: dict[str, int] = {}

    assert map_espeak_sequence(["ɾ"], stats=stats) == ["<UNK>"]
    assert stats == {"ambiguous": 1}


def test_designated_control_tokens_are_omitted_and_counted() -> None:
    stats: dict[str, int] = {}

    assert map_espeak_sequence(["<pad>", "<s>", "</s>"], stats=stats) == []
    assert stats == {"omitted": 3}


def test_mapping_sources_are_vocab_tokens_and_targets_are_inventory_phones() -> None:
    entries = MAPPING["entries"] + MAPPING["omit_by_design"]
    sources = [entry["source_token"] for entry in entries]

    assert len(sources) == len(set(sources))
    assert set(sources) <= set(VOCAB)
    for entry in entries:
        candidates = [entry["arpabet"], *entry.get("alternatives", [])]
        assert all(phone in PHONE_TO_ID for candidate in candidates for phone in candidate)
