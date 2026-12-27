"""Phase 5: reference form of the decision policy and of the feedback. Offline only: nothing in M4
imports it. It can withhold a verdict, never change one. Specification: phase_5_decision_policy.md.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

VERSION = "offline-1"
TEXT = {
    "error": "Hệ thống nghi âm /{phone}/ ở đây chưa đúng. Hãy nghe mẫu và đọc lại từ này.",
    "correct": "Hệ thống không thấy dấu hiệu sai ở âm /{phone}/.",
    "uncertain": "Hệ thống chưa đủ chắc chắn về âm /{phone}/. Hãy thử thu lại câu này.",
    "not_evaluated": "Hệ thống chưa chấm được âm /{phone}/. Hãy thu lại cả câu.",
}


@dataclass(frozen=True)
class Policy:
    """Everything a stored verdict depends on; the id changes with any of it."""

    checkpoint: str
    calibration: str
    max_risk: float
    version: str = VERSION

    @property
    def id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def decide(policy: Policy, phone: str, flagged: bool, *, checkpoint: str, calibration: str,
           aligned: bool, risk: float | None) -> dict:  # fmt: skip
    """`flagged` is M4's own verdict at the frozen threshold. `risk` is the estimated probability
    that this verdict is wrong; None or NaN when it could not be computed."""
    if not aligned:
        state, reason = "not_evaluated", "alignment_failed"
    elif (checkpoint, calibration) != (policy.checkpoint, policy.calibration):
        state, reason = "uncertain", "calibration_does_not_match"
    elif risk is None or not math.isfinite(risk):
        state, reason = "error" if flagged else "correct", "m4_only_no_evidence"
    elif risk > policy.max_risk:
        state, reason = "uncertain", "risk_too_high"
    else:
        state, reason = "error" if flagged else "correct", "accepted"
    return {"policy": policy.id, "phone": phone, "state": state, "reason": reason,
            "m4_flagged": flagged, "estimated_risk": risk,
            "feedback": TEXT[state].format(phone=phone)}  # fmt: skip
