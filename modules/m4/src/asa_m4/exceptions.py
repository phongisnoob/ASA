"""Exception hierarchy for ASA M4.

Every exception derives from :class:`M4Error` so callers (and the CLI) can
distinguish expected, explainable failures from programming errors.
"""

from __future__ import annotations


class M4Error(Exception):
    """Base class for all expected M4 failures."""


class ConfigError(M4Error):
    """Invalid or inconsistent M4 configuration."""


class M2SchemaError(M4Error):
    """The M2 JSON does not follow the expected M2 data contract."""


class M3SchemaError(M4Error):
    """The M3 metadata / score file does not follow the M4 M3-input contract."""


class M3InputMissingError(M4Error):
    """No M3 output was supplied (M4 never fabricates M3 predictions)."""


class InputMismatchError(M4Error):
    """M2 and M3 inputs describe different recordings / speakers / audio."""


class InventoryMismatchError(M4Error):
    """Phone inventory (id, version, blank id, phone->id map) is inconsistent."""


class ScoreValidationError(M4Error):
    """M3 score matrix is invalid (shape, NaN/Inf, row sums, declared type)."""


class FrameTimingError(M4Error):
    """M3 frame timing metadata is missing, ambiguous or inconsistent."""


class AlignmentQualityError(M4Error):
    """M2 alignment is unusable and the policy is to abort."""


class CalibrationError(M4Error):
    """Calibration could not be fitted or the artifact is invalid."""


class CalibrationScopeError(CalibrationError):
    """A calibration artifact was fitted on scores from a different M3 model than the input's."""


class SpeakerLeakageError(M4Error):
    """The same speaker appears in sets that must be speaker-disjoint."""


class EvaluationError(M4Error):
    """Evaluation cannot be performed reliably (e.g. missing gold labels)."""
