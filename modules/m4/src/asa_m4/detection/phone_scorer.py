"""Score every M2 target phone against M3 evidence (no decisions are made here)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..acoustic.frame_mapper import FrameSelection, select_frames
from ..acoustic.segment_scorer import SegmentEvidence, score_segment
from ..config import M4Config
from ..inventory import PhoneInventory, split_stress
from ..schemas.m2_input import M2CanonicalPhone, M2Interval, M2Record
from ..schemas.m3_input import M3Evidence
from ..schemas.m4_output import Reason
from ..validation.alignment_validator import AlignmentAssessment


@dataclass
class PhoneScore:
    interval: M2Interval | None  # None for a canonical phone M2 gave no interval for
    missing_target: M2CanonicalPhone | None
    word: str | None
    target_phone: str | None
    target_phone_id: int | None
    target_stress: int | None
    evaluated: bool
    reasons: list[str] = field(default_factory=list)
    selection: FrameSelection | None = None
    evidence: SegmentEvidence | None = None

    @property
    def phone_index(self) -> int | None:
        return self.interval.phone_index if self.interval else None

    @property
    def canonical_phone_index(self) -> int | None:
        if self.interval is not None:
            return self.interval.canonical_phone_index
        return self.missing_target.index if self.missing_target else None

    @property
    def word_index(self) -> int | None:
        if self.interval is not None:
            return self.interval.word_index
        return self.missing_target.word_index if self.missing_target else None


def _target_of(iv: M2Interval, inv: PhoneInventory) -> tuple[str | None, int | None, int | None]:
    if iv.canonical_target_phone is None:
        return None, None, None
    try:
        base, stress = split_stress(iv.canonical_target_phone)
    except ValueError:
        return None, None, None
    if base not in inv.phone_to_id:
        return base, None, iv.canonical_target_stress
    return (
        base,
        inv.phone_to_id[base],
        iv.canonical_target_stress if iv.canonical_target_stress is not None else stress,
    )


def score_phones(
    m2: M2Record,
    assessment: AlignmentAssessment,
    m3: M3Evidence | None,
    inventory: PhoneInventory,
    cfg: M4Config,
) -> list[PhoneScore]:
    """One :class:`PhoneScore` per ``label_role == 'phone'`` interval (silence excluded).

    If ``m3`` is ``None`` (alignment unusable) all phones are marked not evaluated.
    """
    results: list[PhoneScore] = []
    for iv in m2.phone_intervals:
        base, pid, stress = _target_of(iv, inventory)
        word = m2.word_texts.get(iv.word_index) if iv.word_index is not None else None
        ps = PhoneScore(iv, None, word, base, pid, stress, evaluated=False)
        issues = assessment.phone_issues.get(iv.list_position, [])
        if not assessment.usable:
            ps.reasons = [Reason.INSUFFICIENT_ALIGNMENT_QUALITY, *issues]
        elif issues:
            ps.reasons = list(issues)
        elif m3 is None or pid is None or iv.start_time is None or iv.end_time is None:
            ps.reasons = [Reason.INSUFFICIENT_ACOUSTIC_EVIDENCE]
        else:
            sel = select_frames(m3.timing, iv.start_time, iv.end_time, cfg.frame_mapping)
            ps.selection = sel
            ps.reasons = list(sel.reasons)
            if sel.n_frames < cfg.frame_mapping.min_usable_frames:
                ps.reasons.append(Reason.INSUFFICIENT_ACOUSTIC_EVIDENCE)
            else:
                ev = score_segment(
                    m3.probs,
                    m3.log_probs,
                    sel.indices,
                    sel.weights,
                    pid,
                    inventory.blank_id,
                    cfg.scoring.epsilon,
                )
                ps.evidence = ev
                ps.evaluated = True
                if ev.blank_is_top_class:
                    ps.reasons.append(Reason.BLANK_TOP_CLASS)
        if iv.aligned_base_phone and base and split_stress(iv.aligned_base_phone)[0] != base:
            # informational only: the aligner's label is NEVER used as a pronunciation hypothesis
            ps.reasons.append(Reason.ALIGNER_LABEL_DIFFERS)
        results.append(ps)

    for cp in assessment.missing_targets:
        pid = inventory.phone_to_id.get(cp.phone)
        results.append(
            PhoneScore(
                None,
                cp,
                m2.word_texts.get(cp.word_index) if cp.word_index is not None else None,
                cp.phone,
                pid,
                cp.stress,
                evaluated=False,
                reasons=[Reason.MISSING_PHONE_INTERVAL],
            )
        )
    return results
