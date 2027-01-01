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
- Item 10: Compose publishes the demo on `127.0.0.1` by default; see the same log.

## Open items

Item numbers are stable; finished items move to the section above.

| # | Item | Evidence | Proposed change | Size | Checked |
|---|---|---|---|---|---|
| 2 | Calibration artifact: a missing or misspelled `uncertain_band_width` or `phone_models` silently becomes a default | `modules/m4/src/asa_m4/schemas/calibration.py` `from_dict` | Require both keys, reject unknown keys, check numbers per model type; survey existing artifacts first | S | yes |
| 3 | The CLI aligns with MFA's default beam, the service with 100/400; the service file records multi-second drift with the default on a 69 s recording | `apps/services/m2_service.yaml`, `scripts/demo_pipeline/stages.py` | Share one beam setting; test the command line. Effect on CLI-length audio (≤ 30 s) is not measured | S | yes |
| 4 | The publication audit misses machine paths written with escaped (doubled) backslashes, as in JSON, and project-drive paths written with forward slashes; no CI job runs it | `scripts/audit_publication.py` `PERSONAL_PATH_PATTERNS` | Accept all separators, extend media suffixes, add tests, then clean existing hits | S–M | yes |
| 5 | The M3 checkpoint is re-hashed on every health call and request; slow for checkpoints that contain the encoder (latency not measured) | `apps/services/m3_api.py` `readiness` | Cache by path, size and mtime, as done for the encoder | S | yes |
| 6 | M3 JSON and NPZ are not bound to each other | M3 `export.py`, M4 `m3_adapter.py` | Export `scores_sha256`; verify when present | S | partly |
| 7 | No test validates an M3 export against the published M3 schema; M4's example file does not satisfy it | `contracts/m3/` | Contract test on real exporter output; fix or relabel the example | S | partly |
| 8 | `speaker_l1` other than exactly `vn` (for example `vi`) selects the `non_vn_other` calibration | `apps/services/m4_api.py` `select_calibration` | Normalise known aliases or return 422 | S | yes |
| 9 | M2 workspace cleanup ignores errors and always reports success; no sweep of abandoned recordings | `apps/services/m2_api.py` `cleanup` | Truthful status; age-based sweep | M | partly |
| 11 | One unusable sentence in a calibrated multi-sentence run has no calibration version, so the merge fails with a misleading message | `apps/demo/app.py` `merge_sentences` | Compare versions of calibrated sentences only | S | yes |
| 12 | Merged phone indices can differ between M2 and M4 output when a sentence has OOV intervals | `apps/services/m2_api.py`, `apps/demo/app.py` | Use one shift rule; add an OOV test | M | no |
| 13 | M3 may fall back to CPU without saying so in the exported provenance | M3 `inference.py` | Optional explicit device; record device and dtype | S | yes |
| 14 | M4 compares the M3 class order only if `phone_to_id` is declared; a non-object value is an untyped error | M4 `m3_adapter.py` | Check `class_order` when present; type-check the map | S | yes |
| 15 | `python apps/demo/app.py` without Docker listens on all interfaces unless `GRADIO_SERVER_NAME` is set; the container image sets the variable itself and does not need that default | `apps/demo/app.py` | Default to `127.0.0.1`; first check how the Hugging Face Space setup passes the address | S | yes |

## Not engineering tasks

Anything that needs new annotations, recordings, model training or a new experiment is out of scope
here. Research hypotheses and phases stay closed as recorded in `research/`.
