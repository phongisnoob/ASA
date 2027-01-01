"""Check that a calibration artifact applies to the M3 model that produced the input scores.

A calibration maps one M3 checkpoint's scores to decisions. Applying it to scores from a
different checkpoint, layer, encoder revision or posterior temperature gives outputs that look
calibrated but are not, so a recorded scope must match the M3 ``model_provenance`` exactly.
"""

from __future__ import annotations

from typing import Any

from ..exceptions import CalibrationScopeError
from ..schemas.calibration import CalibrationArtifact, is_valid_temperature

# artifact scope field -> M3 metadata ``model_provenance`` field
_SCOPE_TO_M3_PROVENANCE = (
    ("m3_checkpoint_sha256", "checkpoint_sha256"),
    ("outer_fold_speaker", "held_out_speaker"),
    ("outer_seed", "checkpoint_seed"),
    ("m3_hidden_state_layer", "hidden_state_layer"),
    ("m3_encoder_revision", "resolved_model_revision"),
)


def m3_posterior_temperature(m3_provenance: dict[str, Any]) -> float:
    """Temperature T of the exported ``softmax(logits / T)``.

    M3 records ``temperature`` only when T != 1, so an absent field means 1. A present but
    invalid value is refused rather than read as 1.
    """
    value = m3_provenance.get("temperature", 1.0)
    if not is_valid_temperature(value):
        raise CalibrationScopeError(
            f"M3 model_provenance.temperature must be a finite number > 0; got {value!r}."
        )
    return float(value)


def check_calibration_scope(
    artifact: CalibrationArtifact,
    m3_provenance: dict[str, Any] | None,
    speaker_id: str | None = None,
) -> dict[str, Any]:
    """Return the output ``calibration.scope`` block, or raise on a mismatch.

    * Unscoped artifact: allowed, reported with ``verified: false``.
    * Scoped artifact and M3 input without ``model_provenance``: refused, since the
      pairing cannot be verified.
    * Scoped artifact and any differing recorded field: refused.
    * Scoped artifact without a recorded temperature: applies only to scores at temperature 1.
    """
    scope = artifact.scope
    block: dict[str, Any] = {**scope.to_dict(), "verified": False, "status": "unscoped"}
    if not scope.is_scoped:
        return block
    if not isinstance(m3_provenance, dict):
        raise CalibrationScopeError(
            f"Calibration {artifact.calibration_version} is scoped to M3 checkpoint "
            f"{scope.m3_checkpoint_sha256}, but the M3 input has no model_provenance; "
            "regenerate the M3 output with a verified checkpoint or omit --calibration."
        )
    recorded = scope.to_dict()
    mismatches = [
        f"{m3_key}={m3_provenance.get(m3_key)!r} (calibration expects {recorded[scope_key]!r})"
        for scope_key, m3_key in _SCOPE_TO_M3_PROVENANCE
        if recorded[scope_key] is not None and m3_provenance.get(m3_key) != recorded[scope_key]
    ]
    temperature = m3_posterior_temperature(m3_provenance)
    if scope.m3_temperature is None:
        if temperature != 1.0:
            mismatches.append(
                f"temperature={temperature!r} (calibration records no m3_temperature, so it "
                "applies only to 1.0; refit it on predictions made at this temperature)"
            )
    elif temperature != scope.m3_temperature:
        mismatches.append(
            f"temperature={temperature!r} (calibration expects {scope.m3_temperature!r})"
        )
    if mismatches:
        raise CalibrationScopeError(
            f"Calibration {artifact.calibration_version} does not apply to this M3 output: "
            + "; ".join(mismatches)
        )
    block["verified"] = True
    block["status"] = "verified"
    if speaker_id is not None and speaker_id in scope.development_speakers:
        block["status"] = "verified_in_sample_speaker"
    return block
