# Implementation log

## 2027-01-01 — Calibration is bound to the M3 posterior temperature

Status: implemented and tested with synthetic fixtures.

### Problem

M3 exports `softmax(logits / T)`. T comes from `ASA_M3_TEMPERATURE` or the checkpoint, and is recorded
in `model_provenance.temperature` only when it is not 1. M4 checked that a calibration artifact
matched the M3 checkpoint, fold, seed, layer and encoder revision, but not T. Scores made at another
T are on another scale, yet the output still said `scored_calibrated` and `scope.verified: true`.

Synthetic illustration (not a speech result): with a fixed threshold of -3.0, one test phone has a
log margin of -9.1 at T = 1 and is decided `substitution`; the same logits at T = 4 give -2.28 and
`uncertain`.

No past result is known to be affected. The artifacts behind earlier reports are not in this checkout
and were not examined.

### Change

| File | Change |
|---|---|
| `modules/m4/src/asa_m4/schemas/calibration.py` | `CalibrationScope.m3_temperature`; invalid values rejected on load |
| `modules/m4/src/asa_m4/calibration/scope.py` | Compares T; an absent M3 field means 1 |
| `modules/m4/src/asa_m4/cli.py` | `calibrate` records T and refuses predictions made at mixed T |
| `modules/m4/src/asa_m4/evaluation/loso_runner.py` | The pinned LOSO protocol refuses T ≠ 1 |
| `scripts/multidataset/eval_l2arctic_6spk.py` | Records the T it already applied |
| `contracts/m4/m4-output.schema.json` | Optional `calibration.scope.m3_temperature` |

Rules and limits are in [M4 calibration](../../modules/m4/docs/calibration.md), section "Phạm vi M3 của
artifact".

### Decisions

- **Artifacts without a recorded T** keep working at T = 1 and are refused otherwise. Refusing them
  everywhere would break every existing artifact; accepting them everywhere would keep the bug.
- **LOSO artifacts do not record T.** The runner now refuses T ≠ 1, so the field adds nothing, and
  adding it would change the version id of reproduced artifacts.
- **Exact comparison.** T is a configured value copied through JSON, not a computed one.

### Compatibility

- Output gains one optional key; the schema version stays 1.0.
- Running with T ≠ 1 and an artifact that does not record T now fails with `CalibrationScopeError`
  (`analyze`: exit code 2; `analyze-dir`: sample marked failed, exit code 1; service: HTTP 422). Refit the artifact on predictions made at that T.
- Re-running `asa-m4 calibrate` on scoped predictions gives a new `calibration_version` even when the
  fitted model is identical.

### Adversarial review

An independent reviewer tried to reject the target and the change, and kept both. A second pass on the
final diff found only wording errors in the documentation, now corrected.

| Finding | Response |
|---|---|
| `eval_l2arctic_6spk.py score-npz` applied T but recorded it nowhere | Fixed in both the provenance and the artifact; no automated test covers this script path |
| No test ran `calibrate` at T ≠ 1; two deliberate faults went unnoticed | Test added; both faults are now caught |
| An oversized integer T raised an untyped error | Fixed, tested |
| Non-object `development_data` raised an untyped error | Fixed, tested |
| LOSO accepted `temperature: true` | Fixed, tested |
| Recalibration changes the version id | Documented |
| README and `.env.example` did not mention T | Fixed |

### Remaining limits

- An old artifact fitted at T ≠ 1 without recording it cannot be detected when the input has T = 1.
- Unscoped artifacts are still applied without any comparison and reported `verified: false`.
- Device and dtype are not part of the scope (backlog item 13).
- No live model, service container or MFA run was made for this change.

## 2027-01-01 — M3 `/health` reports a failed model load

Status: implemented and tested with synthetic fixtures.

**Problem.** `/health` derived `ready` from file checks only. When the files were valid but the model
could not be loaded (for example CUDA out of memory), the error was logged and dropped, and the
service kept reporting `ready: true`. A failed warm-up gave an unhandled 500.

**Change** (`apps/services/m3_api.py`). The last load or warm-up error is kept and listed in
`missing`, so `ready` is false. Any exception type during loading or warm-up gives a 503 and a logged
traceback. The next request still retries the load; success clears the error.

**Unchanged.** `/health` answers HTTP 200 in every case, so the Compose health check, which only tests
that the process responds, behaves as before. While the first load is running the response is still
`ready: true` with `model_loaded: false`, because requests wait for that load.

**Tests.** `tests/integration/test_serving_tier1.py`: failed preload with three error types, failed
warm-up, recovery on retry, and the state before any load. All use a fake predictor; no real model or
container was run.
