# M3 → M4 contract

M3 writes `<sample_id>.m3.json` and `<sample_id>.m3.npz` with its existing
`asa_m3.export.export_m4` implementation. The JSON schema describes that
exporter. The NPZ must include `scores` shaped `[T,40]`, one frame-time array
per frame (`frame_start_seconds`, `frame_end_seconds`, and
`frame_centers_seconds`), and the decoded CTC arrays. The metadata declares the
score key, timing key, inventory, blank ID, class order, model identity,
revision, and exact input audio SHA-256.

`tests/integration/test_m3_export_contract.py` runs the real exporter on synthetic
posteriors, validates the metadata against this schema and loads the pair with M4's
adapter. The schema cannot see a class order, inventory version, frame count or digest
that contradicts the inventory or the NPZ; the adapter refuses those. It also accepts
more than this schema, such as `intervals` timing:
`modules/m4/examples/m3_output_contract/S001.m3.json` is an example of adapter input,
not of this exporter's output, and does not satisfy the schema.

`scores_sha256` is the SHA-256 (64 lower-case hexadecimal characters) of the
exact NPZ bytes. The exporter writes both files in full, removes older metadata,
then moves the NPZ and last the metadata into place. An interrupted export
therefore leaves the previous pair or no metadata, not metadata for other scores.
This holds for one writer per sample: simultaneous exports of one sample can mix
their files, which the digest then reveals. M4 applies these rules:

| Metadata | M4 |
|---|---|
| digest matches the NPZ | loads; `scores_integrity_verified` is true |
| digest is malformed (also `null` or upper case), or does not match | refused (`M3SchemaError`) |
| no `scores_sha256` field (exported before 2027-01-01) | loads; `scores_integrity_verified` is false |

The state appears in M4 output as `provenance.inputs.m3_scores_integrity_verified`.
It only says that the metadata and the scores belong together. It is not a
signature (someone who can edit both files can recompute it), and it is unrelated to
`calibration.scope.verified`. Files without a digest cannot be checked; export them
again to bind them.

`scores_file` is relative to the metadata's directory and may not leave it:
absolute paths, drive letters and `..` are refused. A caller may instead pass the
NPZ path explicitly (`asa-m4 analyze --m3-scores`); the digest is checked the same
way. Symbolic links are followed.

The other application readers apply the same digest table through
`apps/m3_scores.py`, which hashes and parses one read of the NPZ:

| Reader | Refusal | Where the state appears |
|---|---|---|
| M3 service, its own response | HTTP 422 | `scores_integrity_verified` |
| Demo example bundle | the example is not shown; the message names the fault | `provenance.m3_scores_integrity_verified` |
| Demo CLI (`scripts/demo_pipeline`) | the run fails | not shown; only refused |

These three also refuse scores outside [0, 1] and decoded labels outside `class_order`,
because they show them directly. They open the file they were given, and `scores_file` must name that same file, also
when M4 would accept another explicit path. `python -m asa_m3` evaluation reads only the
NPZ, never the metadata, and does not check the digest.

The class axis is blank ID 0 then the 39 M2 phones. M4's runtime adapter is
authoritative for NPZ contents and timing validation. M3 scores are not
calibrated correctness probabilities.
