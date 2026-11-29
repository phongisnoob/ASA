"""Combine acoustic scores, sequence-level evidence and (optional) calibration.

Detection ("is this phone likely wrong?") comes from the calibrated score rule.
Diagnosis ("what kind of error?") comes from the sequence alignment against the
independently decoded M3 sequence.  Conflicting evidence is never forced into a
confident label: it becomes ``uncertain``.

Without a calibration artifact NO definitive decision is produced: the decision is
``uncertain`` with reason ``not_calibrated`` while raw scores and *candidates* are
still reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import M4Config
from ..detection.phone_scorer import PhoneScore
from ..inventory import PhoneInventory
from ..schemas.calibration import CalibrationArtifact
from ..schemas.m4_output import Reason

SEQ_NONE = None  # no decoded sequence available


@dataclass
class PhoneDecision:
    decision: str
    error_type: str | None
    hypothesis: str | None
    hypothesis_id: int | None
    hypothesis_source: str | None
    error_candidate: dict[str, Any] | None
    calibrated_confidence: float | None
    calibrated_error_probability: float | None
    reason_codes: list[str] = field(default_factory=list)
    diagnosis_basis: str | None = None
    score_feature: str | None = None
    score_value: float | None = None
    threshold_used: float | None = None
    threshold_scope: str | None = None


def feature_value(ps: PhoneScore, feature: str) -> float | None:
    ev = ps.evidence
    if ev is None:
        return None
    return {
        "log_margin": ev.log_margin,
        "mean_log_margin": ev.log_margin,
        "peak_log_margin": ev.peak_log_margin,
        "target_mean_log_posterior": ev.target_mean_log_posterior,
    }[feature]


def classify_phone(
    ps: PhoneScore,
    seq_op: str | None,
    seq_decoded_phone: str | None,
    seq_decoded_id: int | None,
    inventory: PhoneInventory,
    cfg: M4Config,
    calibration: CalibrationArtifact | None,
) -> PhoneDecision:
    """``seq_op``: ``match|substitution|deletion`` or ``None`` when no sequence evidence exists."""
    if not ps.evaluated or ps.evidence is None:
        return PhoneDecision(
            "not_evaluated", None, None, None, None, None, None, None, list(ps.reasons)
        )

    ev = ps.evidence
    reasons = list(ps.reasons)

    # ---- acoustic hypothesis & candidate flags (calibration independent) ---------------
    primary = feature_value(ps, cfg.scoring.primary_score)
    competitor_better = primary is not None and primary < 0
    reasons.append(Reason.COMPETITOR_BETTER if competitor_better else Reason.TARGET_BETTER)

    comp_id = ev.best_competitor_id
    comp_label = inventory.id_to_phone.get(comp_id) if comp_id is not None else None

    if seq_op == "substitution":
        hyp, hyp_id, hyp_src = seq_decoded_phone, seq_decoded_id, "m3_decoded_sequence_alignment"
        reasons.append(Reason.SEQ_SUBSTITUTION)
    elif seq_op == "deletion":
        hyp, hyp_id, hyp_src = None, None, "m3_decoded_sequence_alignment_deletion"
        reasons.append(Reason.SEQ_DELETION)
    elif seq_op == "match":
        hyp, hyp_id, hyp_src = ps.target_phone, ps.target_phone_id, "m3_decoded_sequence_alignment"
        reasons.append(Reason.SEQ_MATCH)
    else:
        reasons.append(Reason.SEQ_UNAVAILABLE)
        if competitor_better:
            hyp, hyp_id = comp_label, comp_id
        else:
            hyp, hyp_id = ps.target_phone, ps.target_phone_id
        hyp_src = "acoustic_mean_posterior_argmax_nonblank"

    candidate: dict[str, Any] | None = None
    if seq_op in ("substitution", "deletion") or competitor_better:
        if seq_op == "deletion":
            ctype, chyp = "deletion", None
        elif seq_op == "substitution":
            ctype, chyp = "substitution", seq_decoded_phone
        else:
            ctype, chyp = "substitution", comp_label
        candidate = {
            "candidate_type": ctype,
            "hypothesis_phone": chyp,
            "basis": "sequence_alignment"
            if seq_op in ("substitution", "deletion")
            else "acoustic_only",
            "sequence_op": seq_op,
            "acoustic_competitor_better": competitor_better,
            "acoustic_best_competitor": comp_label,
        }

    ctx = _Ctx(hyp, hyp_id, hyp_src, candidate)

    # ---- no calibration: never claim a definitive decision ----------------------------
    if calibration is None:
        return _decide("uncertain", None, ctx, [Reason.NOT_CALIBRATED, *reasons])

    # ---- calibrated ---------------------------------------------------------------------
    score = feature_value(ps, calibration.feature)
    if score is None or ps.target_phone is None:
        return PhoneDecision(
            "not_evaluated",
            None,
            None,
            None,
            None,
            candidate,
            None,
            None,
            [*reasons, Reason.INSUFFICIENT_ACOUSTIC_EVIDENCE],
        )
    v = calibration.verdict(ps.target_phone, score)
    p = v.p_error

    def decide(
        decision: str,
        etype: str | None,
        extra: list[str],
        basis: str | None = None,
        verdict: str | None = None,
    ) -> PhoneDecision:
        conf = None
        if p is not None and verdict == "error":
            conf = p
        elif p is not None and verdict == "correct":
            conf = 1.0 - p
        return _decide(
            decision,
            etype,
            ctx,
            [*reasons, *extra],
            conf=conf,
            p_error=p,
            basis=basis,
            feature=calibration.feature,
            score=score,
            threshold=v.threshold_used,
            scope=v.scope,
        )

    if v.verdict == "uncertain":
        return decide("uncertain", None, [Reason.IN_UNCERTAIN_BAND])

    if v.verdict == "correct":
        if seq_op in ("substitution", "deletion"):
            return decide("uncertain", None, [Reason.SCORE_ABOVE_THRESHOLD, Reason.CONFLICT])
        return decide("correct", None, [Reason.SCORE_ABOVE_THRESHOLD], verdict="correct")

    # verdict == "error"
    below = Reason.SCORE_BELOW_THRESHOLD
    if seq_op == "substitution":
        return decide("substitution", "substitution", [below], "sequence_alignment", "error")
    if seq_op == "deletion":
        return decide("deletion", "deletion", [below], "sequence_alignment", "error")
    if seq_op == "match":
        return decide("uncertain", None, [below, Reason.CONFLICT])
    if competitor_better:  # no sequence evidence at all
        return decide(
            "substitution",
            "substitution",
            [below, Reason.ACOUSTIC_ONLY_DIAGNOSIS],
            "acoustic_only",
            "error",
        )
    return decide("uncertain", None, [below, Reason.TYPE_UNDETERMINED])


@dataclass(frozen=True)
class _Ctx:
    hypothesis: str | None
    hypothesis_id: int | None
    hypothesis_source: str | None
    error_candidate: dict[str, Any] | None


def _decide(
    decision: str,
    error_type: str | None,
    ctx: _Ctx,
    reasons: list[str],
    *,
    conf: float | None = None,
    p_error: float | None = None,
    basis: str | None = None,
    feature: str | None = None,
    score: float | None = None,
    threshold: float | None = None,
    scope: str | None = None,
) -> PhoneDecision:
    return PhoneDecision(
        decision=decision,
        error_type=error_type,
        hypothesis=ctx.hypothesis,
        hypothesis_id=ctx.hypothesis_id,
        hypothesis_source=ctx.hypothesis_source,
        error_candidate=ctx.error_candidate,
        calibrated_confidence=conf,
        calibrated_error_probability=p_error,
        reason_codes=reasons,
        diagnosis_basis=basis,
        score_feature=feature,
        score_value=score,
        threshold_used=threshold,
        threshold_scope=scope,
    )
