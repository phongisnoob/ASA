# M4 output contract

M4's `asa-m4 analyze` CLI validates M2/M3 inputs and writes a schema 1.0
`asa_m4_mdd_result` JSON document. `m4_output.schema.json` states the top-level
identity and analysis fields; the complete nested constraints are enforced by
M4's `validate_output` function. `analysis_status` can be
`scored_uncalibrated`. A `calibrated_confidence` value remains null unless an
approved calibration artifact is explicitly supplied.
