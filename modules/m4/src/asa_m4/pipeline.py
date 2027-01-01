"""End-to-end M4 analysis of one sample (M2 JSON + M3 evidence -> M4 result dict)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .acoustic.ctc_decoder import greedy_decode
from .adapters.m2_adapter import load_m2
from .adapters.m3_adapter import load_m3
from .calibration.scope import check_calibration_scope
from .config import M4Config, config_hash, config_to_dict
from .detection.deletion_detector import find_deletion_candidates
from .detection.insertion_detector import find_insertion_candidates
from .detection.insertion_scorer import AlignedPhone, cached_combiner, score_gaps
from .detection.phone_scorer import PhoneScore, score_phones
from .detection.substitution_detector import find_substitution_candidates
from .diagnosis.error_classifier import PhoneDecision, classify_phone
from .diagnosis.sequence_aligner import AlignOp, DecodedToken, TargetToken, align_sequences
from .diagnosis.word_aggregator import aggregate_words
from .exceptions import AlignmentQualityError, InventoryMismatchError
from .inventory import PhoneInventory, load_inventory
from .schemas.calibration import CalibrationArtifact
from .schemas.m2_input import M2Record
from .schemas.m3_input import DecodedSequence, M3Evidence
from .schemas.m4_output import DECISIONS, KIND, SCHEMA_VERSION, Reason
from .validation.alignment_validator import assess_alignment
from .validation.input_validator import audio_hash_status, validate_pair
from .validation.inventory_validator import (
    FULL_NO_OBSERVED,
    PARTIAL_ONLY,
    UNVERIFIED,
    cross_check_inventory,
)


def resolve_inventory(cfg: M4Config, override_path: str | Path | None = None) -> PhoneInventory:
    path = override_path if override_path is not None else cfg.inventory.path
    return load_inventory(
        path,
        inventory_id=cfg.inventory.expected_id,
        version=cfg.inventory.expected_version,
        blank_id=cfg.inventory.ctc_blank_id,
    )


def load_calibration(
    path: str | Path | None, inventory: PhoneInventory
) -> CalibrationArtifact | None:
    if path is None:
        return None
    art = CalibrationArtifact.load(path)
    inv = art.inventory
    if inv.get("id") != inventory.inventory_id or str(inv.get("version")) != inventory.version:
        raise InventoryMismatchError(
            f"Calibration was fitted for inventory {inv.get('id')}@{inv.get('version')} "
            "but M4 uses "
            f"{inventory.inventory_id}@{inventory.version}."
        )
    fp = inv.get("fingerprint_sha256")
    if fp is not None and fp != inventory.fingerprint():
        raise InventoryMismatchError(
            "Calibration inventory fingerprint differs from the M4 inventory."
        )
    unknown = sorted(set(art.phone_models) - set(inventory.phone_to_id))
    if unknown:
        raise InventoryMismatchError(
            f"Calibration phone_models name phones outside the M4 inventory: {unknown}."
        )
    return art


def _flag(code: str, severity: str, message: str, source: str = "m4") -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "source": source}


def _select_decoded(
    m3: M3Evidence, cfg: M4Config, inventory: PhoneInventory
) -> tuple[DecodedSequence | None, list[dict[str, Any]]]:
    flags: list[dict[str, Any]] = []
    decoded: DecodedSequence | None = None
    if cfg.sequence.use_m3_decoded and m3.decoded is not None:
        decoded = m3.decoded
    elif cfg.sequence.allow_m4_greedy_decode:
        decoded = greedy_decode(m3.probs, m3.timing, inventory.blank_id)
        flags.append(
            _flag(
                "decoded_sequence_from_m4_greedy_decode",
                "info",
                "M3 supplied no decoded sequence; M4 greedy-CTC-decoded the M3 posteriors "
                "(independent of M2).",
            )
        )
    if decoded is not None and len(decoded) == 0:
        flags.append(
            _flag(
                "decoded_sequence_empty",
                "warning",
                "Decoded sequence is empty; sequence-level evidence is treated as unavailable.",
            )
        )
        decoded = None
    return decoded, flags


def _build_targets(
    phone_scores: list[PhoneScore], inventory: PhoneInventory
) -> tuple[list[TargetToken], dict[int, int]]:
    """Target sequence in M2 order (missing-interval targets merged by canonical index)."""
    entries = [(i, ps) for i, ps in enumerate(phone_scores) if ps.target_phone_id is not None]
    with_iv = [(i, ps) for i, ps in entries if ps.interval is not None]
    missing = [(i, ps) for i, ps in entries if ps.interval is None]
    if missing and all(ps.canonical_phone_index is not None for _, ps in entries):
        entries = sorted(entries, key=lambda e: e[1].canonical_phone_index)  # type: ignore[arg-type,return-value]
    else:
        entries = with_iv
    tokens: list[TargetToken] = []
    ps_to_seq: dict[int, int] = {}
    for seq_i, (ps_i, ps) in enumerate(entries):
        iv = ps.interval
        tokens.append(
            TargetToken(
                seq_index=seq_i,
                phone_id=ps.target_phone_id,  # type: ignore[arg-type]
                phone=ps.target_phone or "",
                phone_index=ps.phone_index,
                canonical_phone_index=ps.canonical_phone_index,
                word_index=ps.word_index,
                start=iv.start_time if iv else None,
                end=iv.end_time if iv else None,
            )
        )
        ps_to_seq[ps_i] = seq_i
    return tokens, ps_to_seq


def _decoded_tokens(dec: DecodedSequence, inventory: PhoneInventory) -> list[DecodedToken]:
    return [
        DecodedToken(
            seq_index=i,
            phone_id=int(pid),
            phone=inventory.id_to_phone[int(pid)],
            start=None if dec.starts is None else float(dec.starts[i]),
            end=None if dec.ends is None else float(dec.ends[i]),
            confidence=None if dec.confidences is None else float(dec.confidences[i]),
        )
        for i, pid in enumerate(dec.phone_ids)
    ]


def _phone_record(
    ps: PhoneScore,
    d: PhoneDecision,
    inventory: PhoneInventory,
    m3: M3Evidence,
    seq_op: str | None,
) -> dict[str, Any]:
    iv, ev, sel = ps.interval, ps.evidence, ps.selection
    s = iv.start_time if iv else None
    e = iv.end_time if iv else None
    duration = (e - s) if (s is not None and e is not None and e >= s) else None
    comp_id = ev.best_competitor_id if ev else None
    evidence: dict[str, Any] = {}
    if ev is not None and sel is not None:
        evidence = {
            "interval_used": [sel.interval_used[0], sel.interval_used[1]],
            "margin_applied_seconds": sel.margin_applied_seconds,
            "effective_weight": ev.effective_weight_seconds,
            "frame_weighting": "overlap_seconds"
            if m3.timing.kind == "intervals"
            else "unit_per_centre",
            "target_nonblank_normalized_posterior": ev.target_nonblank_normalized,
            "best_competitor_nonblank_normalized_posterior": ev.best_competitor_nonblank_normalized,
            "nonblank_posterior_mass": ev.nonblank_mass,
            "entropy_of_mean_posterior": ev.entropy_of_mean_posterior,
            "target_posterior_peak": ev.target_posterior_peak,
            "competitor_posterior_peak": ev.competitor_posterior_peak,
            "peak_competitor_phone": inventory.id_to_phone.get(ev.peak_competitor_id)
            if ev.peak_competitor_id is not None
            else None,
            "peak_log_margin": ev.peak_log_margin,
            "target_frame_fraction": ev.target_frame_fraction,
            "competitor_frame_fraction": ev.competitor_frame_fraction,
            "top_class": "<blank>"
            if ev.top_class_id == inventory.blank_id
            else inventory.id_to_phone.get(ev.top_class_id),
            "blank_is_top_class": ev.blank_is_top_class,
            "competitor_tie_count": ev.competitor_tie_count,
            "sequence_op": seq_op,
            "hypothesis_source": d.hypothesis_source,
            "diagnosis_basis": d.diagnosis_basis,
            "score_feature": d.score_feature,
            "score_value": d.score_value,
            "threshold_used": d.threshold_used,
            "threshold_scope": d.threshold_scope,
        }
    return {
        "phone_index": ps.phone_index,
        "canonical_phone_index": ps.canonical_phone_index,
        "word_index": ps.word_index,
        "word": ps.word,
        "target_phone": ps.target_phone,
        "target_phone_id": ps.target_phone_id,
        "target_stress": ps.target_stress,
        "start_time": s,
        "end_time": e,
        "duration": duration,
        "frames_used": ev.frames_used if ev else (sel.n_frames if sel else None),
        "target_posterior_mean": ev.target_posterior_mean if ev else None,
        "target_mean_log_posterior": ev.target_mean_log_posterior if ev else None,
        "best_competing_phone": inventory.id_to_phone.get(comp_id) if comp_id is not None else None,
        "best_competing_phone_id": comp_id,
        "best_competing_posterior_mean": ev.best_competitor_posterior_mean if ev else None,
        "log_margin": ev.log_margin if ev else None,
        "blank_posterior_mean": ev.blank_posterior_mean if ev else None,
        "posterior_entropy": ev.posterior_entropy if ev else None,
        "predicted_phone_hypothesis": d.hypothesis,
        "error_candidate": d.error_candidate,
        "decision": d.decision,
        "error_type": d.error_type,
        "calibrated_confidence": d.calibrated_confidence,
        "calibrated_error_probability": d.calibrated_error_probability,
        "evidence": evidence,
        "reason_codes": list(dict.fromkeys(d.reason_codes)),
    }


def analyze_loaded(
    m2: M2Record,
    m3: M3Evidence,
    cfg: M4Config,
    inventory: PhoneInventory,
    calibration: CalibrationArtifact | None = None,
    *,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scope_block = (
        check_calibration_scope(calibration, m3.meta.model_provenance, m2.speaker_id)
        if calibration is not None
        else None
    )
    flags: list[dict[str, Any]] = []
    for w in validate_pair(m2, m3, cfg):
        flags.append(_flag(w, "warning", "M2/M3 identity field not comparable"))
    for w in m3.warnings:
        flags.append(_flag(w, "warning", "reported while validating M3 scores", "m3"))

    verification = cross_check_inventory(m2, inventory)
    if cfg.inventory.require_verified and not verification.is_full:
        raise InventoryMismatchError(
            "inventory.require_verified=true but the full phone map was not loaded from a file "
            f"(status: {verification.status}; source: {inventory.source}). Pass --phone-to-id / "
            "inventory.path pointing at M2's configs/phone_to_id.json."
        )
    if verification.status == UNVERIFIED:
        flags.append(
            _flag(
                "phone_inventory_unverified_against_m2",
                "warning",
                f"Bundled default inventory ({inventory.source}) and no M2 phone id to check it "
                "against. Posterior columns may be mis-assigned if the id order differs from M2.",
            )
        )
    elif verification.status == PARTIAL_ONLY:
        seen = verification.n_distinct_phones_observed
        total = verification.n_phones_in_inventory
        flags.append(
            _flag(
                "phone_inventory_not_verified_partial_observed_only",
                "warning",
                f"Bundled default inventory ({inventory.source}): {seen} of {total} phones were "
                "observed in M2 and match. This does NOT verify the other "
                f"{verification.n_unobserved_phones} ids; load the full map with --phone-to-id.",
            )
        )
    elif verification.status == FULL_NO_OBSERVED:
        flags.append(
            _flag(
                "phone_inventory_full_map_loaded_no_observed_ids",
                "info",
                "Full map loaded from a file, but this M2 record carried no phone ids to "
                "cross-check.",
            )
        )
    if inventory.loaded_from_file and not inventory.id_version_declared:
        flags.append(
            _flag(
                "inventory_id_version_not_declared_in_file",
                "info",
                f"{inventory.source} does not declare an inventory id/version; M4 assumed "
                f"{inventory.inventory_id}@{inventory.version} from its configuration.",
            )
        )

    assessment = assess_alignment(
        m2,
        inventory,
        cfg.alignment_qc,
        audio_duration=m3.meta.audio_duration_seconds,
        duration_tolerance=cfg.timing.audio_duration_tolerance_seconds,
    )
    flags.extend(assessment.flags)
    if not assessment.usable:
        if cfg.alignment_qc.on_unusable == "abort":
            raise AlignmentQualityError(
                "M2 alignment unusable: " + "; ".join(assessment.fatal_reasons)
            )
        for r in assessment.fatal_reasons:
            flags.append(_flag(r, "error", "M2 alignment unusable for diagnosis"))

    phone_scores = score_phones(m2, assessment, m3 if assessment.usable else None, inventory, cfg)

    # ---- sequence-level evidence -----------------------------------------------------
    ops: list[AlignOp] | None = None
    decoded: DecodedSequence | None = None
    ps_to_seq: dict[int, int] = {}
    if assessment.usable:
        decoded, dflags = _select_decoded(m3, cfg, inventory)
        flags.extend(dflags)
        if decoded is not None:
            targets, ps_to_seq = _build_targets(phone_scores, inventory)
            ops = align_sequences(targets, _decoded_tokens(decoded, inventory), cfg.sequence)
    sub_c = find_substitution_candidates(ops) if ops else {}
    del_c = find_deletion_candidates(ops) if ops else {}
    match_seq = {
        op.target.seq_index for op in (ops or []) if op.op == "match" and op.target is not None
    }
    decoded_tokens = _decoded_tokens(decoded, inventory) if decoded is not None else []

    phone_results: list[dict[str, Any]] = []
    for i, ps in enumerate(phone_scores):
        seq_i = ps_to_seq.get(i)
        seq_op: str | None = None
        dphone = None
        did = None
        if ops is not None and seq_i is not None:
            if seq_i in sub_c:
                seq_op, dphone, did = (
                    "substitution",
                    sub_c[seq_i].decoded.phone,
                    sub_c[seq_i].decoded.phone_id,
                )
            elif seq_i in del_c:
                seq_op = "deletion"
            elif seq_i in match_seq:
                seq_op = "match"
        d = classify_phone(ps, seq_op, dphone, did, inventory, cfg, calibration)
        phone_results.append(_phone_record(ps, d, inventory, m3, seq_op))

    # ---- insertion candidates ----------------------------------------------------------
    insertions: list[dict[str, Any]] = []
    insertion_candidates = (
        find_insertion_candidates(ops) if assessment.usable and ops is not None else []
    )
    if assessment.usable and ops is not None:
        if decoded is not None and decoded.has_timing:
            for cand in insertion_candidates:
                dt = cand.decoded
                insertions.append(
                    {
                        "decoded_phone": dt.phone,
                        "decoded_phone_id": dt.phone_id,
                        "start_time": dt.start,
                        "end_time": dt.end,
                        "decoded_confidence": dt.confidence,
                        "after_phone_index": cand.after_target.phone_index
                        if cand.after_target
                        else None,
                        "after_canonical_phone_index": cand.after_target.canonical_phone_index
                        if cand.after_target
                        else None,
                        "before_phone_index": cand.before_target.phone_index
                        if cand.before_target
                        else None,
                        "word_index": cand.word_index,
                        "word": m2.word_texts.get(cand.word_index)
                        if cand.word_index is not None
                        else None,
                        "candidate_type": "insertion",
                        "decision": "uncertain",
                        "has_timestamp": dt.start is not None and dt.end is not None,
                        "error_type": None,
                        "calibrated_confidence": None,
                        "reason_codes": [Reason.INSERTION_NOT_CALIBRATED],
                        "evidence": {"decoded_source": decoded.source},
                    }
                )
        elif insertion_candidates:
            flags.append(
                _flag(
                    Reason.INSERTION_NO_TIMING,
                    "warning",
                    "Decoded sequence has no timestamps; insertions cannot be located in audio.",
                )
            )

    gap_scores = (
        _insertion_gap_scores(m2, m3, inventory, cfg, insertion_candidates)
        if cfg.insertion_scoring.combiner_path and assessment.usable
        else None
    )

    n_timed_insertions = sum(1 for item in insertions if item["has_timestamp"])
    calibrated = calibration is not None and assessment.usable
    status = (
        "insufficient_alignment_quality"
        if not assessment.usable
        else ("scored_calibrated" if calibrated else "scored_uncalibrated")
    )
    counts = {d: 0 for d in DECISIONS}
    for pr in phone_results:
        counts[pr["decision"]] += 1
    n_eval = sum(1 for ps in phone_scores if ps.evaluated)
    summary = {
        "n_phone_intervals": len(phone_results),
        "n_phones_evaluated": n_eval,
        "n_phones_not_evaluated": len(phone_results) - n_eval,
        "evaluated_fraction": (n_eval / len(phone_results)) if phone_results else None,
        "decision_counts": counts,
        "n_phones_with_error_candidate": sum(1 for p in phone_results if p["error_candidate"]),
        # Located candidates, i.e. the records in ``insertion_candidates`` (schema 1.0 meaning).
        "n_insertion_candidates": len(insertions),
        # All candidates found by sequence alignment, including those not emitted because the
        # decoded sequence has no timing; with + without timestamp == detected.
        "n_insertion_candidates_detected": len(insertion_candidates),
        "n_insertion_candidates_with_timestamp": n_timed_insertions,
        "n_insertion_candidates_without_timestamp": len(insertion_candidates) - n_timed_insertions,
        "sequence_evidence_available": ops is not None,
        "note": "No aggregate pronunciation score is reported: no validated scoring method exists.",
    }
    words = aggregate_words(phone_results, insertions, m2.word_texts, calibrated)
    summary["n_words"] = len(words)

    cal_block: dict[str, Any] = {
        "applied": bool(calibrated),
        "method": calibration.method if calibrated and calibration else None,
        "calibration_version": calibration.calibration_version
        if calibrated and calibration
        else None,
        "feature": calibration.feature if calibrated and calibration else None,
        "uncertain_band_width": calibration.uncertain_band_width
        if calibrated and calibration
        else None,
        "development_speakers": calibration.development_data.get("n_speakers")
        if calibrated and calibration
        else None,
        "scope": scope_block if calibrated else None,
    }
    in_sample = scope_block is not None and scope_block["status"] == "verified_in_sample_speaker"
    if calibrated and in_sample:
        flags.append(
            _flag(
                Reason.CALIBRATION_SPEAKER_IN_DEVELOPMENT,
                "warning",
                "This speaker was in the calibration development set; decisions are in-sample.",
            )
        )
    prov: dict[str, Any] = {
        "asa_m4_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "config_sha256": config_hash(cfg),
        "config": config_to_dict(cfg),
        "audio": {
            "m2_audio_sha256": m2.audio_sha256,
            "m3_audio_sha256": m3.meta.audio_sha256,
            "audio_hash_check": audio_hash_status(m2, m3),
        },
        "inputs": {
            "m2_json_sha256": m2.source_sha256,
            "m3_json_sha256": m3.meta.source_sha256,
            "m3_scores_sha256": m3.scores_file_sha256,
            "m3_scores_integrity_verified": m3.scores_integrity_verified,
        },
        "m3_processing": m3.processing,
        "m3_model_provenance": m3.meta.model_provenance,
        "frame_timing_type": m3.timing.kind,
        "decoded_sequence": None
        if decoded is None
        else {
            "source": decoded.source,
            "decoding_mode": decoded.decoding_mode,
            "n_tokens": len(decoded_tokens),
            "has_timing": decoded.has_timing,
        },
        "realized_phone_policy": (
            "M2 realized_phone / aligned_label are never read as pronunciation evidence."
        ),
    }
    prov.update(extra_provenance or {})
    if cfg.output.include_timestamp:
        import datetime as _dt

        prov["created_at"] = _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "sample_id": m2.sample_id,
        "speaker_id": m2.speaker_id,
        "reference_text": m2.reference_text,
        "m2_source": {
            "schema_version": m2.schema_version,
            "file": m2.source_name,
            "alignment_status": m2.alignment_status,
            "alignment_usable_for_diagnosis": assessment.usable,
        },
        "m3_source": {
            "schema_version": m3.meta.schema_version,
            "file": m3.meta.source_name,
            "model_name": m3.meta.model_name,
            "model_revision": m3.meta.model_revision,
            "score_type": m3.meta.scores_type,
            "num_frames": m3.meta.num_frames,
        },
        "phone_inventory": {
            "id": inventory.inventory_id,
            "version": inventory.version,
            "ctc_blank_id": inventory.blank_id,
            "num_classes": inventory.num_classes,
            "id_version_declared_in_source": inventory.id_version_declared,
            **verification.to_dict(),
        },
        "analysis_status": status,
        "phone_results": phone_results,
        "insertion_candidates": insertions,
        "word_results": words,
        "summary": summary,
        "calibration": cal_block,
        "quality_flags": _dedupe_flags(flags),
        "provenance": prov,
        **({"insertion_gap_scores": gap_scores} if gap_scores is not None else {}),
    }


def _insertion_gap_scores(
    m2: M2Record,
    m3: M3Evidence,
    inventory: PhoneInventory,
    cfg: M4Config,
    candidates: list[Any],
) -> list[dict[str, Any]]:
    """Opt-in v3 insertion scorer: one uncalibrated combiner score per inter-phone gap."""
    assert cfg.insertion_scoring.combiner_path is not None
    combiner, features = cached_combiner(cfg.insertion_scoring.combiner_path)
    phones = [
        AlignedPhone(
            iv.phone_index,
            inventory.phone_to_id.get(iv.canonical_target_phone or ""),
            iv.start_time,
            iv.end_time,
            iv.word_index,
        )
        for iv in m2.phone_intervals
        if iv.phone_index is not None and iv.start_time is not None and iv.end_time is not None
    ]
    timing = m3.timing
    duration = float(timing.ends[-1]) if timing.ends is not None else float(timing.centers[-1])
    aligned_gaps = {
        c.after_target.phone_index if c.after_target is not None else -1 for c in candidates
    }
    rows = score_gaps(
        m3.probs, timing.centers, phones, duration, inventory.blank_id, combiner, features,
        aligned_gaps,
    )  # fmt: skip
    for row in rows:
        cls = row.pop("predicted_phone_id")
        row["predicted_phone"] = None if cls is None else inventory.id_to_phone.get(cls)
    return rows


def _dedupe_flags(flags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for f in flags:
        key = (f["code"], f["source"], f["message"])
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def analyze_sample(
    m2_json: str | Path,
    m3_json: str | Path | None,
    m3_scores: str | Path | None,
    cfg: M4Config,
    *,
    inventory: PhoneInventory | None = None,
    calibration: CalibrationArtifact | None = None,
) -> dict[str, Any]:
    inv = inventory or resolve_inventory(cfg)
    cal = calibration
    if cal is None and cfg.calibration.artifact_path:
        cal = load_calibration(cfg.calibration.artifact_path, inv)
    m2 = load_m2(m2_json)
    m3 = load_m3(m3_json, m3_scores, cfg, inv)
    return analyze_loaded(m2, m3, cfg, inv, cal)
