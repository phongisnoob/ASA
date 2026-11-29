"""M2/M3 input validation (synthetic fixtures; see tests/fixtures/synthetic.py)."""

import json

import numpy as np
import pytest

from asa_m4.acoustic.posterior_processor import log_softmax, process_scores
from asa_m4.adapters.m2_adapter import load_m2, parse_m2
from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.config import ScoreConfig
from asa_m4.exceptions import (
    FrameTimingError,
    InputMismatchError,
    InventoryMismatchError,
    M2SchemaError,
    M3InputMissingError,
    M3SchemaError,
    ScoreValidationError,
)
from asa_m4.validation.input_validator import validate_pair
from asa_m4.validation.inventory_validator import PARTIAL_ONLY, UNVERIFIED, cross_check_inventory
from conftest import DELETE, edit_json, edit_npz, written
from fixtures.synthetic import INV, build_sample

pytestmark = pytest.mark.synthetic


# ----------------------------------------------------------------------------- M2 schema
def test_valid_m2_parses_and_excludes_silence_from_phone_intervals():
    smp = build_sample()
    rec = parse_m2(smp.m2)
    assert rec.sample_id == "S001" and rec.alignment_status == "success"
    assert len(rec.phone_intervals) == 4  # leading/trailing silence excluded
    assert len(rec.intervals) == 6
    assert {iv.label_role for iv in rec.intervals} == {"phone", "silence"}
    assert rec.word_texts == {0: "think"}


@pytest.mark.parametrize(
    "missing", ["schema_version", "sample_id", "phone_alignments", "alignment_metadata"]
)
def test_invalid_m2_schema_missing_top_level(missing):
    d = build_sample().m2
    d.pop(missing)
    with pytest.raises(M2SchemaError):
        parse_m2(d)


def test_m2_missing_or_empty_sample_id():
    d = build_sample().m2
    d["sample_id"] = ""
    with pytest.raises(M2SchemaError):
        parse_m2(d)


def test_m2_phone_record_missing_required_fields_and_bad_types():
    d = build_sample().m2
    del d["phone_alignments"][1]["phone_index"]
    with pytest.raises(M2SchemaError):
        parse_m2(d)
    d = build_sample().m2
    d["phone_alignments"][1]["start_time"] = "0.2"
    with pytest.raises(M2SchemaError):
        parse_m2(d)


def test_m2_file_not_json(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(M2SchemaError):
        load_m2(p)
    p.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(M2SchemaError):
        load_m2(p)


def test_m2_realized_phone_value_is_never_read():
    d = build_sample().m2
    d["phone_alignments"][1]["realized_phone"] = "S"  # contract violation by M2
    rec = parse_m2(d)
    iv = rec.phone_intervals[0]
    assert iv.realized_phone_nonnull_ignored is True
    assert not hasattr(iv, "realized_phone")


# ----------------------------------------------------------------------------- M2/M3 pairing
def test_sample_id_mismatch_rejected(tmp_path, cfg):
    smp = build_sample()
    m2p, m3j, m3z = written(smp, tmp_path)
    edit_json(m3j, sample_id="S999")
    with pytest.raises(InputMismatchError, match="sample_id"):
        validate_pair(load_m2(m2p), load_m3(m3j, m3z, cfg, INV), cfg)


def test_speaker_mismatch_rejected_and_missing_speaker_is_warning(tmp_path, cfg):
    m2p, m3j, m3z = written(build_sample(), tmp_path)
    edit_json(m3j, speaker_id="OTHER")
    with pytest.raises(InputMismatchError, match="speaker"):
        validate_pair(load_m2(m2p), load_m3(m3j, m3z, cfg, INV), cfg)
    edit_json(m3j, speaker_id=None)
    assert "speaker_id_not_comparable" in validate_pair(
        load_m2(m2p), load_m3(m3j, m3z, cfg, INV), cfg
    )


def test_audio_hash_mismatch_rejected(tmp_path, cfg):
    m2p, m3j, m3z = written(build_sample(audio_sha256="a" * 64), tmp_path)
    edit_json(m3j, audio_sha256="b" * 64)
    with pytest.raises(InputMismatchError, match="audio"):
        validate_pair(load_m2(m2p), load_m3(m3j, m3z, cfg, INV), cfg)


def test_missing_m3_file_gives_contract_help(tmp_path, cfg):
    with pytest.raises(M3InputMissingError, match="will not fabricate"):
        load_m3(tmp_path / "nope.m3.json", None, cfg, INV)


# ----------------------------------------------------------------------------- inventory
def test_inventory_id_version_blank_and_classes_mismatch(tmp_path, cfg):
    m2p, m3j, m3z = written(build_sample(), tmp_path)
    for change in (
        {"phone_inventory_version": "9.9.9"},
        {"phone_inventory_id": "other"},
        {"ctc_blank_id": 39},
        {"num_classes": 41},
    ):
        edit_json(m3j, **change)
        with pytest.raises((InventoryMismatchError, M3SchemaError)):
            load_m3(m3j, m3z, cfg, INV)
        edit_json(
            m3j,
            phone_inventory_version="1.0.0",
            phone_inventory_id="asa-arpabet-cmu39",
            ctc_blank_id=0,
            num_classes=40,
        )


def test_m3_declared_phone_map_must_equal_inventory(tmp_path, cfg):
    _, m3j, m3z = written(build_sample(), tmp_path)
    swapped = dict(INV.phone_to_id)
    swapped["AA"], swapped["AE"] = swapped["AE"], swapped["AA"]
    edit_json(m3j, phone_to_id={"<blank>": 0, **swapped})
    with pytest.raises(InventoryMismatchError, match="phone_to_id"):
        load_m3(m3j, m3z, cfg, INV)


def test_m2_aligned_phone_ids_verify_or_contradict_inventory():
    rec = parse_m2(build_sample().m2)
    ver = cross_check_inventory(rec, INV)
    # bundled default + 4 observed aligned ids => partial evidence only, not full verification
    assert ver.status == PARTIAL_ONLY and not ver.is_full and not ver.full_mapping_loaded_from_file
    assert (ver.n_observations_checked, ver.n_distinct_phones_observed) == (4, 4)
    assert ver.n_unobserved_phones == 35 and ver.observed_sources == (
        "phone_alignments.aligned_phone_id",
    )
    d = build_sample().m2
    d["phone_alignments"][1]["aligned_phone_id"] = 3  # TH is 32 in the inventory
    with pytest.raises(InventoryMismatchError, match="inventory"):
        cross_check_inventory(parse_m2(d), INV)
    d = build_sample().m2
    for iv in d["phone_alignments"]:
        iv["aligned_phone_id"] = None
    assert cross_check_inventory(parse_m2(d), INV).status == UNVERIFIED


def test_invalid_decoded_phone_ids_rejected(tmp_path, cfg):
    smp = build_sample(decoded_in_npz=True)
    _, m3j, m3z = written(smp, tmp_path)
    edit_npz(
        m3z,
        decoded_phone_ids=np.array([32, 99, 24]),
        decoded_start_seconds=np.zeros(3),
        decoded_end_seconds=np.ones(3),
    )
    with pytest.raises(InventoryMismatchError, match="not in the inventory"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, decoded_phone_ids=np.array([32, 0, 24]))  # blank id is not a phone either
    with pytest.raises(InventoryMismatchError):
        load_m3(m3j, m3z, cfg, INV)


def test_decoded_sequence_requires_declared_unconstrained_mode(tmp_path, cfg):
    smp = build_sample(decoded_in_npz=True)
    _, m3j, m3z = written(smp, tmp_path)
    edit_json(m3j, decoding_mode=DELETE)
    with pytest.raises(M3SchemaError, match="decoding_mode"):
        load_m3(m3j, m3z, cfg, INV)
    edit_json(m3j, decoding_mode="forced_alignment")
    with pytest.raises(M3SchemaError, match="not allowed"):
        load_m3(m3j, m3z, cfg, INV)


# ----------------------------------------------------------------------------- M3 metadata
def test_missing_required_m3_metadata(tmp_path, cfg):
    _, m3j, m3z = written(build_sample(), tmp_path)
    edit_json(m3j, scores_type=DELETE)
    with pytest.raises(M3SchemaError, match="scores_type"):
        load_m3(m3j, m3z, cfg, INV)


def test_ambiguous_or_missing_timing_metadata_rejected(tmp_path, cfg):
    _, m3j, m3z = written(build_sample(), tmp_path)
    edit_json(
        m3j, frame_timing_type="frame_shift"
    )  # M4 refuses to reconstruct timing from a stride
    with pytest.raises(FrameTimingError, match="ambiguous"):
        load_m3(m3j, m3z, cfg, INV)
    edit_json(m3j, frame_timing_type="centers")  # centres need frame_timing_key
    with pytest.raises(FrameTimingError, match="frame_timing_key"):
        load_m3(m3j, m3z, cfg, INV)
    edit_json(m3j, frame_timing_type="intervals")
    edit_npz(m3z, frame_end_seconds=DELETE)
    with pytest.raises(M3SchemaError, match="frame_end_seconds"):
        load_m3(m3j, m3z, cfg, INV)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), "3", None])
def test_invalid_audio_duration(tmp_path, cfg, bad):
    _, m3j, m3z = written(build_sample(), tmp_path)
    raw = json.loads(m3j.read_text())
    raw["audio_duration_seconds"] = bad
    m3j.write_text(json.dumps(raw).replace("NaN", "null") if bad != bad else json.dumps(raw))
    with pytest.raises(M3SchemaError):
        load_m3(m3j, m3z, cfg, INV)


def test_frame_timing_outside_audio_duration(tmp_path, cfg):
    _, m3j, m3z = written(build_sample(), tmp_path)
    edit_json(m3j, audio_duration_seconds=0.30)
    with pytest.raises(FrameTimingError, match="outside the audio duration"):
        load_m3(m3j, m3z, cfg, INV)


def test_duplicate_missing_or_overlapping_frame_timestamps(tmp_path, cfg):
    smp = build_sample()
    _, m3j, m3z = written(smp, tmp_path)
    s, e = smp.frame_start.copy(), smp.frame_end.copy()
    s2 = s.copy()
    s2[5] = s2[4]  # duplicate start
    edit_npz(m3z, frame_start_seconds=s2)
    with pytest.raises(FrameTimingError, match="strictly increasing"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, frame_start_seconds=s[:-1])  # one timestamp missing
    with pytest.raises(FrameTimingError, match="shape"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, frame_start_seconds=s)
    e2 = e.copy()
    e2[3] += 0.01  # frame 3 overlaps frame 4
    edit_npz(m3z, frame_end_seconds=e2)
    with pytest.raises(FrameTimingError, match="overlap"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, frame_end_seconds=s)  # end == start
    with pytest.raises(FrameTimingError, match="end > start"):
        load_m3(m3j, m3z, cfg, INV)


def test_center_timing_is_supported_and_validated(tmp_path, cfg):
    smp = build_sample()
    _, m3j, m3z = written(smp, tmp_path)
    centers = (smp.frame_start + smp.frame_end) / 2
    edit_json(m3j, frame_timing_type="centers", frame_timing_key="frame_centers_seconds")
    edit_npz(m3z, frame_centers_seconds=centers)
    ev = load_m3(m3j, m3z, cfg, INV)
    assert ev.timing.kind == "centers" and ev.timing.starts is None
    bad = centers.copy()
    bad[2] = bad[1]
    edit_npz(m3z, frame_centers_seconds=bad)
    with pytest.raises(FrameTimingError):
        load_m3(m3j, m3z, cfg, INV)


# ----------------------------------------------------------------------------- score arrays
def test_posterior_dimension_and_count_errors(tmp_path, cfg):
    smp = build_sample()
    _, m3j, m3z = written(smp, tmp_path)
    edit_npz(m3z, scores=smp.scores[:, :39].astype(np.float32))
    with pytest.raises(M3SchemaError, match="shape"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, scores=smp.scores[:-1].astype(np.float32))
    with pytest.raises(M3SchemaError, match="shape"):
        load_m3(m3j, m3z, cfg, INV)
    edit_npz(m3z, scores=smp.scores[0].astype(np.float32))
    with pytest.raises(M3SchemaError):
        load_m3(m3j, m3z, cfg, INV)


@pytest.mark.parametrize("scores_type", ["logits", "probabilities", "log_probabilities"])
def test_nan_and_inf_rejected_for_every_score_type(scores_type):
    x = np.full((3, 4), 0.25)
    for bad in (np.nan, np.inf, -np.inf):
        y = x.copy()
        y[1, 2] = bad
        with pytest.raises(ScoreValidationError, match="NaN/Inf"):
            process_scores(y, scores_type, ScoreConfig())


def test_probability_row_sums_and_range_validated_not_silently_fixed():
    cfg = ScoreConfig()
    good = np.array([[0.7, 0.2, 0.1]])
    out = process_scores(good, "probabilities", cfg)
    assert out.softmax_applied is False and np.allclose(out.probs, good)  # NOT softmaxed again
    with pytest.raises(ScoreValidationError, match="sum to 1"):
        process_scores(np.array([[0.7, 0.7, 0.1]]), "probabilities", cfg)
    with pytest.raises(ScoreValidationError, match=r"outside \[0, 1\]"):
        process_scores(np.array([[1.5, -0.5, 0.0]]), "probabilities", cfg)
    # logits that happen to lie in [0, 1] but are mislabelled are caught by the row-sum test
    with pytest.raises(ScoreValidationError, match="logits"):
        process_scores(np.array([[0.9, 0.5, 0.3]]), "probabilities", cfg)


def test_opt_in_renormalisation_is_never_silent():
    out = process_scores(
        np.array([[0.5, 0.2, 0.1]]),
        "probabilities",
        ScoreConfig(renormalize_invalid_probabilities=True),
    )
    assert out.probs.sum() == pytest.approx(1.0)
    assert any("renormalized" in w for w in out.warnings)


def test_logits_get_exactly_one_softmax():
    logits = np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])
    out = process_scores(logits, "logits", ScoreConfig())
    assert out.softmax_applied is True
    assert np.allclose(out.probs.sum(axis=1), 1.0)
    assert np.allclose(out.log_probs, log_softmax(logits))
    assert np.allclose(out.probs[1], 1 / 3)


def test_log_probabilities_validated_by_logsumexp():
    p = np.array([[0.6, 0.3, 0.1]])
    out = process_scores(np.log(p), "log_probabilities", ScoreConfig())
    assert out.softmax_applied is False and np.allclose(out.probs, p)
    with pytest.raises(ScoreValidationError, match="normalise"):
        process_scores(np.log(p) - 1.0, "log_probabilities", ScoreConfig())
    with pytest.raises(ScoreValidationError, match="<= 0"):
        process_scores(np.array([[0.5, -1.0, -2.0]]), "log_probabilities", ScoreConfig())


def test_unknown_score_type_and_non_numeric_rejected():
    with pytest.raises(ScoreValidationError, match="Unknown scores_type"):
        process_scores(np.zeros((2, 2)), "softmax", ScoreConfig())
    with pytest.raises(ScoreValidationError, match="numeric"):
        process_scores(np.array([["a", "b"]]), "logits", ScoreConfig())
    with pytest.raises(ScoreValidationError, match="zero frames"):
        process_scores(np.zeros((0, 3)), "logits", ScoreConfig())
