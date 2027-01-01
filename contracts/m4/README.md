# M4 output contract

M4's `asa-m4 analyze` CLI validates M2/M3 inputs and writes a schema 1.0
`asa_m4_mdd_result` JSON document. `m4-output.schema.json` states the top-level
identity and analysis fields; the complete nested constraints are enforced by
M4's `validate_output` function, and a test keeps the two in step.

- `analysis_status` is `scored_uncalibrated`, `scored_calibrated` or
  `insufficient_alignment_quality`. A `calibrated_confidence` value remains null
  unless a calibration artifact is supplied.
- `calibration.scope` records the M3 checkpoint, fold, seed, layer, encoder
  revision and posterior temperature the applied artifact was fitted on. `verified` is true only when they
  match the M3 output's `model_provenance`; M4 refuses a mismatched artifact
  rather than emitting this block with a mismatch.
- `summary.n_insertion_candidates` equals the number of records in
  `insertion_candidates` (located candidates).
  `summary.n_insertion_candidates_detected` counts every candidate found by
  sequence alignment, including those not listed because the decoded sequence
  has no timing; `_with_timestamp + _without_timestamp == _detected`. Each listed
  candidate carries `has_timestamp`.
