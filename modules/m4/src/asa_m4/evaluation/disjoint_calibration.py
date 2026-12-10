"""Fit M4 calibration on speakers the M3 checkpoint never trained on.

The LOSO runner fits each fold's calibration on the other Vietnamese speakers, which the fold's M3
checkpoint was trained on. Here the development set is supplied by the caller (for example EpaDB
dev speakers plus the speechocean762 train split) and is checked to be speaker-disjoint from both
the M3 training speakers and every test speaker before anything is fitted. Settings and operating
points are the ones the LOSO protocol uses, so the artifacts are comparable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..calibration.calibrator import fit_calibration
from ..exceptions import CalibrationError
from ..schemas.calibration import CalibrationArtifact
from .gold import GoldRow
from .loso_runner import OPERATING_POINTS, _calibration_examples, _calibration_settings
from .splits import assert_speaker_disjoint


def fit_disjoint_calibration(
    dev_rows: list[GoldRow],
    predictions: dict[str, dict[str, Any]],
    *,
    m3_training_speakers: Iterable[str],
    test_speakers: Iterable[str],
    inventory_info: dict[str, Any],
    dev_info: dict[str, Any],
    seed: int,
    artifact_dir: Path | None = None,
    failures: dict[str, str] | None = None,
) -> dict[str, CalibrationArtifact]:
    """Fit the `auto` method at OP1 and OP2; speaker IDs must be unique across datasets.

    With ``failures`` given, an operating point that cannot be fitted (for example when no method
    meets the FRR cap in grouped CV) is recorded there with its reason and left out of the result,
    as the LOSO runner records ``calibration_failed``; otherwise the CalibrationError propagates.
    """
    dev_speakers = sorted({row.speaker_id for row in dev_rows})
    assert_speaker_disjoint(dev_speakers, m3_training_speakers, ("calibration dev", "M3 training"))
    assert_speaker_disjoint(dev_speakers, test_speakers, ("calibration dev", "test"))
    examples, detail = _calibration_examples(dev_rows, predictions, "log_margin")
    settings = _calibration_settings({}, smoke=False)
    artifacts = {}
    for operating_point, (objective, _description) in OPERATING_POINTS.items():
        try:
            artifact = fit_calibration(
                examples,
                replace(settings, method="auto", objective=objective, seed=seed),
                inventory_info=inventory_info,
                dev_info={
                    **dev_info,
                    **detail,
                    "n_gold_phone_rows": len(dev_rows),
                    "cv_protocol": "grouped_dev_speaker_cv",
                    "calibration_scope": "m3_unseen_speakers",
                },
            )
        except CalibrationError as exc:
            if failures is None:
                raise
            failures[operating_point] = str(exc)
            continue
        if artifact_dir is not None:
            artifact.save(artifact_dir / f"{operating_point}_auto.json")
        artifacts[operating_point] = artifact
    return artifacts
