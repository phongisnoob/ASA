"""Acoustic evidence extraction and GOP-like scoring (synthetic posteriors)."""

import dataclasses

import numpy as np
import pytest

from asa_m4.acoustic.frame_mapper import select_frames
from asa_m4.acoustic.segment_scorer import score_segment
from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.config import FrameMappingConfig, load_config
from asa_m4.exceptions import FrameTimingError
from asa_m4.schemas.m3_input import FrameTiming
from asa_m4.schemas.m4_output import Reason
from conftest import by_index, edit_json, run, subdir, written
from fixtures.synthetic import BLANK, INV, build_sample

pytestmark = pytest.mark.synthetic


def _timing(n=10, hop=0.02):
    s = np.arange(n) * hop
    return FrameTiming("intervals", s, s + hop, s + hop / 2)


# ---------------------------------------------------------------------------- frame mapping
def test_interval_mapping_is_duration_weighted():
    sel = select_frames(_timing(), 0.01, 0.07, FrameMappingConfig())
    assert sel.indices.tolist() == [0, 1, 2, 3]
    assert sel.weights.tolist() == pytest.approx([0.01, 0.02, 0.02, 0.01])


def test_boundary_touching_frames_are_not_counted():
    sel = select_frames(_timing(), 0.04, 0.08, FrameMappingConfig())
    assert sel.indices.tolist() == [
        2,
        3,
    ]  # frame ending exactly at 0.04 / starting at 0.08 excluded


def test_very_short_interval_uses_partial_overlap_and_is_flagged():
    sel = select_frames(_timing(), 0.105, 0.110, FrameMappingConfig())
    assert sel.indices.tolist() == [5] and sel.weights[0] == pytest.approx(0.005)
    assert Reason.SHORT_INTERVAL in sel.reasons


def test_interval_without_frames_returns_empty_selection():
    t = FrameTiming(
        "intervals", np.array([0.0, 0.5]), np.array([0.02, 0.52]), np.array([0.01, 0.51])
    )
    sel = select_frames(t, 0.1, 0.2, FrameMappingConfig())  # gap between frames
    assert sel.n_frames == 0


def test_center_rule_is_half_open_and_documented():
    c = np.array([0.01, 0.03, 0.05, 0.07, 0.09])
    t = FrameTiming("centers", None, None, c)
    assert select_frames(t, 0.03, 0.07, FrameMappingConfig()).indices.tolist() == [
        1,
        2,
    ]  # 0.03 in, 0.07 out
    assert select_frames(t, 0.0, 0.02, FrameMappingConfig()).indices.tolist() == [0]


def test_margin_and_offsets_are_explicit_and_recorded():
    cfg = FrameMappingConfig(boundary_margin_seconds=0.01)
    sel = select_frames(_timing(), 0.04, 0.12, cfg)
    assert sel.interval_used == pytest.approx((0.05, 0.11)) and sel.margin_applied_seconds == 0.01
    sel = select_frames(_timing(), 0.04, 0.05, cfg)  # too short for the margin: NOT silently shrunk
    assert (
        sel.interval_used == pytest.approx((0.04, 0.05))
        and Reason.MARGIN_NOT_APPLIED in sel.reasons
    )
    sel = select_frames(
        _timing(),
        0.04,
        0.08,
        FrameMappingConfig(boundary_start_offset_seconds=0.02, boundary_end_offset_seconds=0.02),
    )
    assert sel.interval_used == pytest.approx((0.06, 0.10))
    assert (
        select_frames(
            _timing(), 0.04, 0.05, FrameMappingConfig(boundary_start_offset_seconds=0.02)
        ).n_frames
        == 0
    )


# ---------------------------------------------------------------------------- segment scoring
def _scores(rows):
    p = np.array(rows, dtype=float)
    p = p / p.sum(axis=1, keepdims=True)
    return p, np.log(np.clip(p, 1e-12, 1))


def _onehot(n_classes, main, mass, blank_mass=0.0, other=None):
    r = np.full(n_classes, 0.0)
    r[main] = mass
    r[BLANK] += blank_mass
    if other:
        for k, v in other.items():
            r[k] += v
    return r


def test_correct_target_with_strong_support():
    TH = INV.phone_id("TH")
    p, lp = _scores([_onehot(40, TH, 0.93, 0.05, {INV.phone_id("S"): 0.02})] * 4)
    ev = score_segment(p, lp, np.arange(4), np.ones(4), TH, BLANK, 1e-8)
    assert ev.target_posterior_mean == pytest.approx(0.93)
    assert ev.best_competitor_id == INV.phone_id(
        "S"
    ) and ev.best_competitor_posterior_mean == pytest.approx(0.02)
    assert ev.log_margin == pytest.approx(np.log(0.93 / 0.02), rel=1e-6)
    assert ev.target_frame_fraction == 1.0 and not ev.blank_is_top_class
    assert ev.blank_posterior_mean == pytest.approx(0.05) and ev.nonblank_mass == pytest.approx(
        0.95
    )


def test_alternative_phone_with_higher_support_gives_negative_margin():
    TH, S = INV.phone_id("TH"), INV.phone_id("S")
    p, lp = _scores([_onehot(40, S, 0.85, 0.05, {TH: 0.10})] * 3)
    ev = score_segment(p, lp, np.arange(3), np.ones(3), TH, BLANK, 1e-8)
    assert ev.best_competitor_id == S and ev.log_margin < 0 and ev.target_frame_fraction == 0.0
    assert ev.competitor_frame_fraction == 1.0 and ev.peak_log_margin < 0


def test_high_blank_posterior_is_reported_and_blank_never_a_competitor():
    TH = INV.phone_id("TH")
    p, lp = _scores([_onehot(40, BLANK, 0.97, 0.0, {TH: 0.01, INV.phone_id("S"): 0.02})] * 3)
    ev = score_segment(p, lp, np.arange(3), np.ones(3), TH, BLANK, 1e-8)
    assert ev.blank_is_top_class and ev.blank_posterior_mean > 0.9
    assert ev.best_competitor_id != BLANK
    assert ev.target_nonblank_normalized == pytest.approx(
        0.01 / 0.03
    )  # re-normalised without blank


def test_weighting_uses_weights_not_frame_counts():
    TH, S = INV.phone_id("TH"), INV.phone_id("S")
    p, lp = _scores([_onehot(40, TH, 1.0), _onehot(40, S, 1.0)])
    ev = score_segment(p, lp, np.array([0, 1]), np.array([0.03, 0.01]), TH, BLANK, 1e-8)
    assert ev.target_posterior_mean == pytest.approx(0.75)
    assert ev.target_frame_fraction == pytest.approx(0.75)


def test_ctc_peaky_posteriors_show_why_peak_margin_is_provided():
    TH = INV.phone_id("TH")
    rows = [_onehot(40, BLANK, 1.0)] * 4 + [_onehot(40, TH, 0.9, 0.1)]
    p, lp = _scores(rows)
    ev = score_segment(p, lp, np.arange(5), np.ones(5), TH, BLANK, 1e-8)
    assert ev.blank_is_top_class and ev.target_posterior_mean == pytest.approx(0.18)
    assert ev.target_posterior_peak == pytest.approx(0.9)
    assert ev.top_class_id == BLANK


# ------------------------------------------------------------------ full-pipeline behaviours
def test_pipeline_phone_fields_for_correct_and_substituted_phone(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg)
    pr = by_index(res)
    assert pr[0]["best_competing_phone"] == "S" and pr[0]["log_margin"] < -5
    assert pr[0]["target_posterior_mean"] < 0.05
    for i in (1, 2, 3):
        assert pr[i]["log_margin"] > 5 and pr[i]["target_posterior_mean"] > 0.9
    assert pr[1]["frames_used"] == 5 and pr[1]["duration"] == pytest.approx(0.1)
    assert pr[1]["posterior_entropy"] is not None and pr[1]["blank_posterior_mean"] < 0.1


def test_stress_marker_is_split_from_phone_label(tmp_path, cfg):
    smp = build_sample(
        extra_phone_fields={1: {"canonical_target_phone": "IH1", "canonical_target_stress": None}}
    )
    pr = by_index(run(smp, tmp_path, cfg))
    assert pr[1]["target_phone"] == "IH" and pr[1]["target_stress"] == 1
    assert pr[1]["target_phone_id"] == INV.phone_id("IH") and pr[1]["log_margin"] > 5


def test_aligner_variant_label_is_not_used_as_hypothesis(tmp_path, cfg):
    DH = INV.phone_id("DH")
    smp = build_sample(
        extra_phone_fields={
            0: {"aligned_label": "DH", "aligned_base_phone": "DH", "aligned_phone_id": DH}
        }
    )
    pr = by_index(run(smp, tmp_path, cfg))
    assert Reason.ALIGNER_LABEL_DIFFERS in pr[0]["reason_codes"]
    assert pr[0]["target_phone"] == "TH"
    assert (
        pr[0]["predicted_phone_hypothesis"] == "TH"
    )  # from M3 evidence (TH really is supported), not from 'DH'
    assert pr[0]["error_candidate"] is None


def test_aligned_label_never_leaks_into_hypothesis_when_m3_says_otherwise(tmp_path, cfg):
    """M2 labels the interval TH; M3 evidence says S.  The hypothesis must follow M3."""
    smp = build_sample(substitutions={0: "S"})
    assert smp.m2["phone_alignments"][1]["aligned_label"] == "TH"
    pr = by_index(run(smp, tmp_path, cfg))
    assert pr[0]["predicted_phone_hypothesis"] == "S" != pr[0]["target_phone"]
    assert pr[0]["evidence"]["hypothesis_source"] == "m3_decoded_sequence_alignment"


def test_no_frames_overlapping_phone_gives_insufficient_acoustic_evidence(tmp_path, cfg):
    smp = build_sample()
    keep = ~(
        (smp.frame_start >= 0.2 - 1e-9) & (smp.frame_start < 0.3 - 1e-9)
    )  # drop frames of phone 1
    smp.scores, smp.frame_start, smp.frame_end = (
        smp.scores[keep],
        smp.frame_start[keep],
        smp.frame_end[keep],
    )
    smp.meta["num_frames"] = int(keep.sum())
    pr = by_index(run(smp, tmp_path, cfg))
    assert pr[1]["decision"] == "not_evaluated" and pr[1]["frames_used"] == 0
    assert Reason.INSUFFICIENT_ACOUSTIC_EVIDENCE in pr[1]["reason_codes"]
    assert pr[0]["log_margin"] is not None and pr[2]["log_margin"] is not None


def test_min_usable_frames_policy(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg, frame_mapping=dataclasses.replace(cfg.frame_mapping, min_usable_frames=6)
    )
    pr = by_index(run(build_sample(), tmp_path, cfg))
    assert all(
        p["decision"] == "not_evaluated" for p in pr.values()
    )  # each phone has only 5 frames


def test_very_short_phone_in_pipeline(tmp_path, cfg):
    smp = build_sample(extra_phone_fields={1: {"start_time": 0.205, "end_time": 0.210}})
    p = by_index(run(smp, tmp_path, cfg))[1]
    assert (
        p["frames_used"] == 1
        and Reason.SHORT_INTERVAL in p["reason_codes"]
        and p["log_margin"] is not None
    )


def test_frame_timing_beyond_audio_is_rejected_before_scoring(tmp_path, cfg):
    _, m3j, m3z = written(build_sample(), tmp_path)
    edit_json(m3j, audio_duration_seconds=0.2)
    with pytest.raises(FrameTimingError):
        load_m3(m3j, m3z, cfg, INV)


def test_score_types_give_identical_results(tmp_path, cfg):
    smp = build_sample(substitutions={0: "S"})
    ref = by_index(run(smp, subdir(tmp_path, "p"), cfg, scores_type="probabilities"))
    lg = by_index(run(smp, subdir(tmp_path, "l"), cfg, scores_type="logits"))
    lp = by_index(run(smp, subdir(tmp_path, "g"), cfg, scores_type="log_probabilities"))
    for i in ref:
        for other in (lg, lp):
            assert other[i]["log_margin"] == pytest.approx(ref[i]["log_margin"], abs=1e-3)
            assert other[i]["best_competing_phone"] == ref[i]["best_competing_phone"]


def test_peak_score_can_be_selected_as_primary(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg, scoring=dataclasses.replace(cfg.scoring, primary_score="peak_log_margin")
    )
    pr = by_index(run(build_sample(substitutions={0: "S"}), tmp_path, cfg))
    assert pr[0]["error_candidate"]["candidate_type"] == "substitution"


def test_inventory_unverified_flag_when_m2_has_no_phone_ids(tmp_path, cfg):
    smp = build_sample()
    for iv in smp.m2["phone_alignments"]:
        iv["aligned_phone_id"] = None
    res = run(smp, tmp_path, cfg)
    assert res["phone_inventory"]["verification"] == "unverified"
    assert any(f["code"] == "phone_inventory_unverified_against_m2" for f in res["quality_flags"])
    res2 = run(build_sample(), subdir(tmp_path, "x"), cfg)
    assert res2["phone_inventory"]["verification"] == "observed_ids_match_partial_only"
    assert any(
        f["code"] == "phone_inventory_not_verified_partial_observed_only"
        for f in res2["quality_flags"]
    )


def test_competitor_tie_count_flags_arbitrary_competitor_identity():
    TH, S = INV.phone_id("TH"), INV.phone_id("S")
    flat = np.full((3, 40), 1e-4)
    flat[:, TH] = 0.9
    p, lp = _scores(flat)
    ev = score_segment(p, lp, np.arange(3), np.ones(3), TH, BLANK, 1e-8)
    assert ev.competitor_tie_count == 38  # all non-target, non-blank classes tie at the floor
    rows = flat.copy()
    rows[:, S] = 0.05
    p, lp = _scores(rows)
    assert score_segment(p, lp, np.arange(3), np.ones(3), TH, BLANK, 1e-8).competitor_tie_count == 1


def test_pipeline_evidence_exposes_competitor_tie_count(tmp_path, cfg):
    pr = by_index(run(build_sample(substitutions={0: "S"}), tmp_path, cfg))
    assert pr[0]["evidence"]["competitor_tie_count"] == 1  # S clearly wins
    assert pr[1]["evidence"]["competitor_tie_count"] > 1  # synthetic noise floor is exactly flat
