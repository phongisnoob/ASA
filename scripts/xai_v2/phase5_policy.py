"""Phase 5: reference form of the decision policy and of the feedback. Offline only: nothing in M4
imports it. It can withhold a verdict, never change one. Specification: phase_5_decision_policy.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

VERSION = "offline-2"
TEXT = {
    "error": "Hệ thống nghi âm /{phone}/ ở đây chưa đúng. Hãy nghe mẫu và đọc lại từ này.",
    "correct": "Hệ thống không thấy dấu hiệu sai ở âm /{phone}/.",
    "uncertain": "Hệ thống chưa đủ chắc chắn về âm /{phone}/.",
    "not_evaluated": "Hệ thống chưa chấm được âm /{phone}/.",
}
# once per utterance at most, however many phones were withheld
AGAIN = "Có âm hệ thống chưa kết luận được. Bạn có thể thu lại câu này nếu muốn."


@dataclass(frozen=True)
class Policy:
    """Everything a stored verdict depends on; the id changes with any of it."""

    checkpoint: str
    calibration: str
    max_risk: float
    version: str = VERSION

    def __post_init__(self) -> None:
        if not 0 <= self.max_risk <= 1:  # also refuses NaN
            raise ValueError(f"max_risk must be in [0, 1], not {self.max_risk}")

    @property
    def id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def decide(policy: Policy, phone: str, m4_state: str, *, checkpoint: str, calibration: str,
           aligned: bool, risk: float | None) -> dict:  # fmt: skip
    """`m4_state` is M4's own answer at the frozen threshold, one of TEXT; its doubt is passed on.
    `risk` is the estimated probability that the answer is wrong; anything that is not a
    probability counts as missing."""
    if m4_state not in TEXT or not phone:
        raise ValueError(f"Unknown state {m4_state!r} or no phone")
    if risk is not None and not 0 <= risk <= 1:
        risk = None
    state = m4_state
    if not aligned:
        state, reason = "not_evaluated", "alignment_failed"
    elif m4_state in ("uncertain", "not_evaluated"):
        reason = "m4_gave_no_verdict"
    elif (checkpoint, calibration) != (policy.checkpoint, policy.calibration):
        state, reason = "uncertain", "calibration_does_not_match"
    elif risk is None:
        reason = "m4_only_no_evidence"
    elif risk > policy.max_risk:
        state, reason = "uncertain", "risk_too_high"
    else:
        reason = "accepted"
    return {"policy": policy.id, "phone": phone, "state": state, "reason": reason,
            "m4_state": m4_state, "estimated_risk": risk,
            "feedback": TEXT[state].format(phone=phone)}  # fmt: skip


def note(decisions: list[dict]) -> str | None:
    """The one sentence about recording again for a whole utterance."""
    held = any(d["state"] in ("uncertain", "not_evaluated") for d in decisions)
    return AGAIN if held else None
