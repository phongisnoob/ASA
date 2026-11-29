"""M2 alignment quality handling (synthetic fixtures)."""

import dataclasses
import json

import pytest

from asa_m4.adapters.m2_adapter import parse_m2
from asa_m4.config import load_config
from asa_m4.exceptions import AlignmentQualityError
from asa_m4.schemas.m4_output import Reason
from asa_m4.validation.alignment_validator import assess_alignment
from conftest import by_index, run
from fixtures.synthetic import INV, build_sample

pytestmark = pytest.mark.synthetic
TWO_WORDS = [("think", ["TH", "IH1", "NG", "K"]), ("sing", ["S", "IH1", "NG"])]


def _assess(smp, cfg, **kw):
    return assess_alignment(parse_m2(smp.m2), INV, cfg.alignment_qc, **kw)


def test_successful_alignment_is_usable(cfg):
    a = _assess(build_sample(), cfg, audio_duration=0.6, duration_tolerance=0.05)
    assert a.usable and a.fatal_reasons == [] and a.phone_issues == {}


def test_failed_alignment_marks_everything_insufficient_alignment_quality(tmp_path, cfg):
    res = run(build_sample(alignment_status="failed"), tmp_path, cfg)
    assert res["analysis_status"] == "insufficient_alignment_quality"
    assert res["m2_source"]["alignment_usable_for_diagnosis"] is False
    for pr in res["phone_results"]:
        assert pr["decision"] == "not_evaluated"
        assert Reason.INSUFFICIENT_ALIGNMENT_QUALITY in pr["reason_codes"]
        assert pr["log_margin"] is None and pr["predicted_phone_hypothesis"] is None
    assert res["insertion_candidates"] == [] and res["summary"]["n_phones_evaluated"] == 0
    assert any(f["severity"] == "error" for f in res["quality_flags"])


def test_failed_alignment_can_abort_by_policy(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg, alignment_qc=dataclasses.replace(cfg.alignment_qc, on_unusable="abort")
    )
    with pytest.raises(AlignmentQualityError, match="not_accepted"):
        run(build_sample(alignment_status="failed"), tmp_path, cfg)


def test_silence_intervals_are_never_phonemes(tmp_path, cfg):
    res = run(build_sample(lead_sil=0.2, trail_sil=0.2), tmp_path, cfg)
    assert len(res["phone_results"]) == 4
    assert all(p["target_phone"] in {"TH", "IH", "NG", "K"} for p in res["phone_results"])
    assert res["summary"]["n_phone_intervals"] == 4


def test_zero_duration_interval_is_not_evaluated_but_neighbours_are(tmp_path, cfg):
    smp = build_sample(extra_phone_fields={1: {"start_time": 0.2, "end_time": 0.2}})
    res = run(smp, tmp_path, cfg)
    pr = by_index(res)
    assert pr[1]["decision"] == "not_evaluated" and Reason.ZERO_DURATION in pr[1]["reason_codes"]
    assert pr[1]["frames_used"] is None and pr[1]["duration"] == 0.0
    assert all(pr[i]["log_margin"] is not None for i in (0, 2, 3))


@pytest.mark.parametrize(
    "fields",
    [
        {"start_time": 0.3, "end_time": 0.2},
        {"start_time": -0.1, "end_time": 0.2},
        {"start_time": None, "end_time": None},
    ],
)
def test_invalid_timestamps_not_evaluated(tmp_path, cfg, fields):
    res = run(build_sample(extra_phone_fields={1: fields}), tmp_path, cfg)
    assert by_index(res)[1]["decision"] == "not_evaluated"
    assert Reason.INVALID_TIMESTAMPS in by_index(res)[1]["reason_codes"]


def test_interval_outside_audio_not_evaluated(tmp_path, cfg):
    res = run(
        build_sample(extra_phone_fields={3: {"start_time": 0.4, "end_time": 5.0}}), tmp_path, cfg
    )
    assert by_index(res)[3]["decision"] == "not_evaluated"
    assert Reason.OUTSIDE_AUDIO in by_index(res)[3]["reason_codes"]


def test_missing_phone_interval_is_reported_not_silently_dropped(tmp_path, cfg):
    smp = build_sample()
    del smp.m2["phone_alignments"][
        3
    ]  # M2 lost the interval of canonical phone 2 (NG); canonical_phones still lists it
    res = run(smp, tmp_path, cfg)
    missing = [
        p for p in res["phone_results"] if Reason.MISSING_PHONE_INTERVAL in p["reason_codes"]
    ]
    assert len(missing) == 1 and missing[0]["target_phone"] == "NG"
    assert missing[0]["decision"] == "not_evaluated" and missing[0]["start_time"] is None
    assert any(f["code"] == "target_phones_without_interval" for f in res["quality_flags"])


def test_unsupported_and_missing_canonical_targets(tmp_path, cfg):
    smp = build_sample(
        extra_phone_fields={
            0: {"canonical_target_phone": "XX"},
            2: {"canonical_target_phone": None},
        }
    )
    pr = by_index(run(smp, tmp_path, cfg))
    assert Reason.UNSUPPORTED_PHONE in pr[0]["reason_codes"]
    assert Reason.NO_CANONICAL_TARGET in pr[2]["reason_codes"]
    assert pr[0]["decision"] == pr[2]["decision"] == "not_evaluated"


def test_unresolved_token_blocks_only_its_word(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg,
        alignment_qc=dataclasses.replace(
            cfg.alignment_qc, word_blocking_flag_codes=("unresolved_token",)
        ),
    )
    smp = build_sample(
        words=TWO_WORDS,
        flags=[{"code": "unresolved_token", "severity": "warning", "word_index": 1}],
    )
    res = run(smp, tmp_path, cfg)
    assert res["analysis_status"] == "scored_uncalibrated"  # the record is still usable
    for pr in res["phone_results"]:
        if pr["word_index"] == 1:
            assert pr["decision"] == "not_evaluated" and Reason.WORD_BLOCKED in pr["reason_codes"]
        else:
            assert pr["log_margin"] is not None
    words = {w["word_index"]: w for w in res["word_results"]}
    assert words[1]["status"] == "not_evaluated" and words[0]["status"] == "scored_uncalibrated"


@pytest.mark.parametrize(
    "flag", [{"code": "anything", "severity": "error"}, {"code": "boom", "level": "fatal"}]
)
def test_error_level_quality_flags_make_alignment_unusable(tmp_path, cfg, flag):
    res = run(build_sample(flags=[flag]), tmp_path, cfg)
    assert res["analysis_status"] == "insufficient_alignment_quality"
    assert any(
        f["code"].startswith("m2_error_flag") and f["severity"] == "error"
        for f in res["quality_flags"]
    )


@pytest.mark.parametrize(
    "flag",
    [
        {"code": "variant_unselected", "severity": "info"},
        {
            "code": "variant_unselected",
            "severity": "error",
        },  # config lists it as informational: wins
        "variant_unselected",
    ],
)
def test_informational_variant_flag_is_not_fatal(tmp_path, cfg, flag):
    res = run(build_sample(flags=[flag]), tmp_path, cfg)
    assert res["analysis_status"] == "scored_uncalibrated"
    f = [x for x in res["quality_flags"] if x["code"] == "variant_unselected"]
    assert f and f[0]["severity"] == "info" and f[0]["source"] == "m2"


def test_unknown_string_flag_is_warning_not_fatal_by_default(tmp_path, cfg):
    res = run(build_sample(flags=["some_new_flag"]), tmp_path, cfg)
    assert res["analysis_status"] == "scored_uncalibrated"
    assert any(
        f["code"] == "some_new_flag" and f["severity"] == "warning" for f in res["quality_flags"]
    )


def test_configured_error_flag_codes_are_fatal(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg,
        alignment_qc=dataclasses.replace(cfg.alignment_qc, error_flag_codes=("missing_textgrid",)),
    )
    res = run(build_sample(flags=["missing_textgrid"]), tmp_path, cfg)
    assert res["analysis_status"] == "insufficient_alignment_quality"


def test_empty_textgrid_intervals(tmp_path, cfg):
    smp = build_sample()
    # an empty-label interval that M2 classified as silence is simply not a phone ...
    assert smp.m2["phone_alignments"][0]["label_role"] == "silence"
    smp.m2["phone_alignments"][0]["aligned_label"] = ""
    # ... while an empty label on a *phone* record is not evaluable
    smp.m2["phone_alignments"][2]["aligned_label"] = ""
    pr = by_index(run(smp, tmp_path, cfg))
    assert len(pr) == 4
    assert (
        Reason.EMPTY_ALIGNED_LABEL in pr[1]["reason_codes"] and pr[1]["decision"] == "not_evaluated"
    )


def test_no_phone_intervals_at_all(tmp_path, cfg):
    smp = build_sample()
    smp.m2["phone_alignments"] = [
        iv for iv in smp.m2["phone_alignments"] if iv["label_role"] != "phone"
    ]
    smp.m2["canonical_phones"] = None
    res = run(smp, tmp_path, cfg)
    assert res["analysis_status"] == "insufficient_alignment_quality" and res["phone_results"] == []


def test_overlapping_intervals_and_duplicate_indices_flagged(tmp_path, cfg):
    smp = build_sample(extra_phone_fields={1: {"start_time": 0.15}})
    res = run(smp, tmp_path, cfg)
    assert any(
        f["code"] == "overlapping_or_unordered_phone_intervals" for f in res["quality_flags"]
    )
    smp = build_sample()
    smp.m2["phone_alignments"][3]["phone_index"] = smp.m2["phone_alignments"][2]["phone_index"]
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    res = run(smp, dup_dir, cfg)
    assert res["analysis_status"] == "insufficient_alignment_quality"


def test_m2_input_dict_not_mutated_and_file_hash_stable(tmp_path, cfg):
    smp = build_sample(substitutions={0: "S"})
    m2p, m3j, m3z = smp.write(tmp_path)
    before = m2p.read_bytes()
    from asa_m4.pipeline import analyze_sample

    analyze_sample(m2p, m3j, m3z, cfg)
    assert m2p.read_bytes() == before
    assert json.loads(before)["phone_alignments"][1]["realized_phone"] is None
