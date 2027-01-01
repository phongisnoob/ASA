"""M3's real exporter, the published M3 schema and M4's real adapter must agree.

``jsonschema`` is a test dependency (tests/requirements-contracts.txt). It is imported directly:
without it this file fails instead of being skipped.
"""

from __future__ import annotations

import json

import jsonschema
import numpy as np
import pytest
from synthetic_artifacts import (
    FRAME_SECONDS,
    MODEL_PROVENANCE,
    PHONE_TO_ID,
    ROOT,
    edit_json,
    export_posteriors,
    write_tone,
)

from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.config import load_config
from asa_m4.exceptions import M4Error
from asa_m4.inventory import load_inventory
from asa_m4.schemas.m3_input import REQUIRED_M3_FIELDS

SCHEMA = json.loads((ROOT / "contracts/m3/m3-metadata.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def schema_errors(data) -> list[str]:
    return [error.message for error in VALIDATOR.iter_errors(data)]


def load_in_m4(json_path):
    return load_m3(json_path, None, load_config(), load_inventory(PHONE_TO_ID))


@pytest.fixture
def export(tmp_path):
    audio = write_tone(tmp_path / "synthetic.wav")

    def run(**options):
        return export_posteriors(
            audio,
            tmp_path / "out",
            lambda t: "AA" if t < 0.3 else None if t < 0.5 else "ZH",
            **options,
        )

    return run


def test_published_schema_is_itself_valid():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"audio_provenance": {"m2_sample_id": "SYN001", "frame_centers_seconds": [0.01]}},
        {"model_provenance": {**MODEL_PROVENANCE, "encoder_finetuned": True, "temperature": 1.5}},
        {"model_provenance": {**MODEL_PROVENANCE, "held_out_speaker": None}},
        {"model_provenance": None, "model_revision": None, "speaker_id": None},
        {"sample_id": "câu 1"},
    ],
)
def test_real_export_satisfies_the_schema_and_loads_in_m4(export, options):
    json_path, npz_path = export(**options)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert schema_errors(data) == []
    assert "scores_sha256" in data  # optional in the schema, for old files only

    evidence = load_in_m4(json_path)
    assert evidence.scores_integrity_verified is True
    assert evidence.meta.sample_id == data["sample_id"]
    assert evidence.meta.model_provenance == options.get("model_provenance", MODEL_PROVENANCE)
    with np.load(npz_path) as arrays:
        np.testing.assert_allclose(evidence.probs, arrays["scores"], atol=1e-6)
        np.testing.assert_array_equal(evidence.timing.centers, arrays["frame_centers_seconds"])
    phones = load_inventory(PHONE_TO_ID)
    assert [phones.id_to_phone[int(i)] for i in evidence.decoded.phone_ids] == ["AA", "ZH"]


def test_every_phone_reaches_m4_in_its_own_column(tmp_path):
    """The score columns themselves, not only their description: each phone wins one frame."""
    phones = load_inventory(PHONE_TO_ID)
    names = [phones.id_to_phone[i] for i in range(1, 40)]
    audio = write_tone(tmp_path / "synthetic.wav", 39 * FRAME_SECONDS)
    json_path, _ = export_posteriors(
        audio, tmp_path / "out", lambda time: names[int(time / FRAME_SECONDS)]
    )
    evidence = load_in_m4(json_path)
    assert [phones.id_to_phone[int(i)] for i in evidence.probs.argmax(axis=1)] == names


def test_declared_class_order_is_the_inventory(export):
    data = json.loads(export()[0].read_text(encoding="utf-8"))
    phones = load_inventory(PHONE_TO_ID)
    assert data["class_order"] == ["<blank>", *(phones.id_to_phone[i] for i in range(1, 40))]
    assert data["phone_to_id"] == phones.phone_to_id


def test_schema_requires_every_field_m4_requires():
    assert set(REQUIRED_M3_FIELDS) <= set(SCHEMA["required"])


# ------------------------------------------------------------------------------ damaged metadata
@pytest.mark.parametrize("field", SCHEMA["required"])
def test_schema_rejects_a_missing_required_field(export, field):
    data = json.loads(export()[0].read_text(encoding="utf-8"))
    del data[field]
    assert schema_errors(data)


@pytest.mark.parametrize("field", REQUIRED_M3_FIELDS)
def test_m4_rejects_a_missing_required_field(export, field):
    json_path, _ = export()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    del data[field]
    json_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(M4Error, match=field):
        load_in_m4(json_path)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("schema_version", "2.0"),
        ("kind", "asa_m4_mdd_result"),
        ("sample_id", ""),
        ("sample_id", 7),
        ("ctc_blank_id", 39),
        ("num_classes", 39),
        ("num_classes", "40"),
        ("num_frames", "50"),
        ("num_frames", 0),
        ("scores_type", "percentages"),
        ("scores_file", ""),
        ("scores_key", "posteriors"),
        ("scores_sha256", None),
        ("scores_sha256", "A" * 64),
        ("scores_sha256", "a" * 63),
        ("audio_duration_seconds", 0),
        ("audio_duration_seconds", "1.0"),
        ("audio_sha256", "not-a-digest"),
        ("frame_timing_type", "stride"),
        ("frame_timing_key", None),
        ("phone_to_id", []),
        ("phone_to_id", {"AA": 1}),
        ("class_order", ["<blank>"]),
        ("class_order", "AA"),
        ("model_provenance", "checkpoint-1"),
    ],
)
def test_schema_and_m4_both_reject_a_malformed_field(export, field, bad):
    json_path, _ = export()
    edit_json(json_path, **{field: bad})
    assert schema_errors(json.loads(json_path.read_text(encoding="utf-8")))
    with pytest.raises(M4Error):
        load_in_m4(json_path)


def _swapped_order(data):
    order = data["class_order"]
    return {"class_order": ["<blank>", order[2], order[1], *order[3:]]}


def _swapped_map(data):
    return {"phone_to_id": {**data["phone_to_id"], "AA": 2, "AE": 1}}


@pytest.mark.parametrize(
    "change",
    [
        _swapped_order,
        _swapped_map,
        lambda data: {"phone_inventory_version": "9.9.9"},
        lambda data: {"num_frames": data["num_frames"] + 1},
        lambda data: {"scores_sha256": "0" * 64},
        lambda data: {"scores_file": "absent.npz"},
    ],
)
def test_m4_rejects_what_a_json_schema_cannot_see(export, change):
    """Well-formed values that contradict the inventory or the NPZ: only the adapter can tell."""
    json_path, _ = export()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    edit_json(json_path, **change(data))
    assert schema_errors(json.loads(json_path.read_text(encoding="utf-8"))) == []
    with pytest.raises(M4Error):
        load_in_m4(json_path)


@pytest.mark.parametrize(
    "change",
    [
        lambda data: {"phone_to_id": {**data["phone_to_id"], "AA": "1"}},
        lambda data: {"phone_to_id": {**data["phone_to_id"], "AA": 40}},
        lambda data: {"class_order": ["<blank>", *["AA"] * 39]},
    ],
)
def test_schema_rejects_an_impossible_class_axis(export, change):
    json_path, _ = export()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert schema_errors({**data, **change(data)})
