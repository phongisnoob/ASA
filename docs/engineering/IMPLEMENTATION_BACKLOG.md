# Engineering backlog

Date: 2027-01-01. Ranked by effect on correctness, then by size and testability without speech data
or models. "Checked" means the lead read the cited code; no item was reproduced in a live system.

## Selected for the first increment

**Calibration scope ignored the M3 posterior temperature.** Done; see
[`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md).

| Gate question | Answer |
|---|---|
| Problem | M4 could apply a calibration to scores on another scale and report `scope.verified: true` |
| Evidence | M3 `inference.py` divides logits by T and records it; M4 `calibration/scope.py` compared five other fields. Two reviewers found it independently |
| Change | Record, compare and report T; refuse a mismatch |
| Files | M4 scope, artifact schema, CLI, LOSO input check, output contract, tests, docs |
| Risk | An existing artifact used at T ≠ 1 without a recorded T is now refused, by design |
| Why first | Wrong decisions under a "verified" label through a documented setting; small; testable without models |

## Done after the first increment

- Item 1: M3 `/health` no longer reports `ready: true` after a failed model load or warm-up; see
  [`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md).
- Items 10 and 15: the demo is published on, and when run directly listens on, `127.0.0.1` by default;
  see the same log. Authentication, TLS and public deployment are not part of this and remain undone.
- Item 2 (Increment 03): a malformed calibration artifact is refused when it is loaded.
- Item 6 (Increment 04): M3 metadata records the SHA-256 of its NPZ and M4 verifies it.
- Items 7 and 14 (Increment 05): the real M3 exporter is tested against the published schema and M4's
  adapter; M4 checks `class_order` and the type of `phone_to_id`.
- Item 3 (Increment 06): the M2 CLI, service and demo pipeline use the same alignment settings. The effect
  on alignments was not measured.
- Items 16 and 17 (Increment 08): the demo CLI validates calibration with M4 before running; the M3 service,
  the demo bundle and the demo CLI check the M3 score digest.
- Item 12 (Increment 08): M2's timeline, M4's merged result and the demo use one numbering, also with OOV words.
- Items 9 and 20 (Increment 08): M2 and the demo report deletion truthfully; services lease the workspace they
  use, and M2 reports leftovers, or deletes them when `ASA_WORKSPACE_RETENTION_HOURS` is set.

## Open items

Item numbers are stable; finished items move to the section above.

| # | Item | Evidence | Proposed change | Size | Checked |
|---|---|---|---|---|---|
| 4 | The publication audit misses machine paths written with escaped (doubled) backslashes, as in JSON, and project-drive paths written with forward slashes; no CI job runs it | `scripts/audit_publication.py` `PERSONAL_PATH_PATTERNS` | Accept all separators, extend media suffixes, add tests, then clean existing hits | S–M | yes |
| 5 | The M3 checkpoint is re-hashed on every health call and request; slow for checkpoints that contain the encoder (latency not measured) | `apps/services/m3_api.py` `readiness` | Cache by path, size and mtime, as done for the encoder | S | yes |
| 8 | `speaker_l1` other than exactly `vn` (for example `vi`) selects the `non_vn_other` calibration | `apps/services/m4_api.py` `select_calibration` | Normalise known aliases or return 422 | S | yes |
| 11 | One unusable sentence in a calibrated multi-sentence run has no calibration version, so the merge fails with a misleading message | `apps/demo/app.py` `merge_sentences` | Compare versions of calibrated sentences only | S | yes |
| 13 | M3 may fall back to CPU without saying so in the exported provenance | M3 `inference.py` | Optional explicit device; record device and dtype | S | yes |
| 18 | The demo CLI starts M2 and M3 with a calibration artifact fitted on another checkpoint; `asa-m4 analyze` refuses it only at the end | `scripts/demo_pipeline/preflight.py`, M4 `calibration/scope.py` | Let `asa-m4 inspect-calibration` compare the scope with given checkpoint facts, and pass them from the preflight | S | yes |
| 19 | `asa-m3 evaluate` reads M3 score files without their metadata, so a changed file is not noticed | `modules/m3/src/asa_m3/evaluation.py` | Check the digest when the metadata is beside the file | S | yes |
| 21 | The demo CLI ignores a failure to delete its `.tmp` workspace, which holds a copy of the recording | `scripts/demo_pipeline/stages.py` | Report what is left | S | yes |

## Not engineering tasks

Anything that needs new annotations, recordings, model training or a new experiment is out of scope
here. Research hypotheses and phases stay closed as recorded in `research/`.
