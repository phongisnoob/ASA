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

## 2027-01-01 — Increment 02, part 1: Compose publishes the demo on loopback by default

Status: implemented (commit `cea0dd6`); the rendered configuration is tested. No container was started.

**Problem.** Compose published the demo as `7860:7860`, which binds every host interface. The demo has
no authentication, accepts audio uploads and runs model inference, so other machines could use it
wherever the host firewall allowed.

**Change.** `docker-compose.yml` publishes
`[${GRADIO_BIND_IP:-127.0.0.1}]:${GRADIO_PORT:-7860}:7860`.
The listener inside the container stays on `0.0.0.0`, which Docker needs to forward the port. M2, M3
and M4 remain unpublished. Risks, remote access and the cases the default does not cover are in
[Deployment](../architecture/deployment.md#network-exposure).

**Decision.** The short port syntax is used on purpose. With the long syntax, Compose v5.3.1 rendered
`GRADIO_PORT=0.0.0.0:8080` without an error; the short syntax rejects it. The brackets around the address were added after an adversarial review:
without them, two malformed values (`:` and `:9000`) combined into the wildcard address `::`.

**Compatibility.** Opening the demo from another machine now needs an explicit choice. A `GRADIO_PORT`
that contained an address (`127.0.0.1:7860`) is rejected; move the address to `GRADIO_BIND_IP`.

**Tests.** `tests/integration/test_compose_exposure.py` renders the configuration with
`docker compose config`: default, custom port, empty values, explicit addresses, malformed values, GPU
overlay, `.env.example`, listener and target port, and no published backend port. It runs in the
`compose-config` CI job, where a missing Docker CLI is a failure.

**Review.** The reviewer accepted the change. The other findings were fixed too: an unqualified README
claim, missing notes on shell variables and on running the demo without Docker, and a skip condition
that ignored a missing Compose plugin.

**Not verified.** The Docker Engine was not running, so the real socket binding, access from the host
and refusal from another machine were not tested.

## 2027-01-01 — Increment 02, part 2: the demo process itself defaults to loopback

Status: implemented and tested.

**Objective.** Close the exposure paths that do not go through Compose port publishing.

**Previous behaviour** (`apps/demo/app.py`).

- `python apps/demo/app.py` listened on `0.0.0.0` when `GRADIO_SERVER_NAME` was not set.
- An empty `GRADIO_SERVER_NAME` was passed on; an empty host makes the server bind every interface.
- `share` was not set. Gradio 6.0.0 then obeys `GRADIO_SHARE=True` and opens a public link, which does
  not depend on any bind address. No configuration in this repository set that variable.

**Change.** The listener defaults to `127.0.0.1`, also for blank values, and `share=False` is explicit.
The image and Compose already set `GRADIO_SERVER_NAME=0.0.0.0` themselves, so containers are unchanged.
The unused `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT` entries were removed from `.env.example`.

**Audit facts.** M2, M3 and M4 publish no host port and are reached by service name on the default
Compose network; no service uses `network_mode: host`. Uploads are limited by size and checked as WAV
after upload; the demo sets Gradio's cache cleanup (300 s) and no authentication or `allowed_paths`.
Upload retention was not changed (see item 9 in the backlog for M2 workspaces).

**Tests.** `tests/unit/test_demo_launch.py` runs `app.py` as a script with Gradio's launch replaced:
default, blank and explicit listener, and `GRADIO_SHARE`. It runs in the `demo-smoke` CI job. Local
results: 5 launch tests and 16 Compose configuration tests passed; `docker compose config --quiet`
succeeded.

**Compatibility.** Opening a directly started demo from another machine now needs
`GRADIO_SERVER_NAME`. On a hosted notebook, where Gradio would create a share link by default, none is
created.

**Not verified.** No container or network server was started. Hugging Face Spaces was not tried; the
new default equals Gradio's own, so a Space must set `GRADIO_SERVER_NAME` as for any Gradio app.

**Remaining limits.** No authentication, TLS, reverse proxy, rate limit or upload-access control. These
are safer local defaults, not production hardening.

## 2027-01-01 — Increment 03: M4 calibration artifacts are validated when loaded

Status: implemented and tested with synthetic artifacts.

**Problem and previous behaviour.** `CalibrationArtifact.from_dict` filled a missing or misspelled
`uncertain_band_width` with 0 and a missing `phone_models` with `{}`, and did not check model
parameters. A damaged artifact could load and give decisions under `scored_calibrated`.

**Root cause.** The loader used `dict.get` defaults for fields that change decisions.

**Design.** Fields that change decisions are required and type-checked; fields that only inform keep a
documented default; unknown keys are ignored. Checks follow what the fitter writes: a Platt slope is
negative, an isotonic curve of `p_error` does not increase with the score, the model type matches the
method, and per-phone models exist only for `phone_specific_threshold`. The roadmap text asked for a
non-decreasing isotonic curve; in this repository `y` is the error probability, so the opposite holds.

**Files.** M4 `schemas/calibration.py`, `pipeline.py`, `cli.py`, `evaluation/loso_runner.py`;
`modules/m4/docs/calibration.md`, `data_contract.md` §5.1.

**Compatibility.** Schema version stays 1.0. All 400 calibration artifacts found on the development
machine load and round-trip unchanged (only loaded, not evaluated). Artifacts without a recorded
checkpoint still load as unscoped. Newly refused: M3 layer, encoder revision or temperature without a
checkpoint hash, and an empty speaker list, because the leakage check would compare nothing. The LOSO smoke
run wrote such a contradictory record (`"synthetic"` revision, no checkpoint); it now records neither.

**Tests.** `test_calibration_validation.py`, additions to `test_calibration_scope.py`.

**Limitations.** An unknown or misspelled optional key, including a misspelled inventory fingerprint, is not
reported. Validation says an artifact is well-formed, not that it is well calibrated.

## 2027-01-01 — Increment 04: M3 metadata is bound to its score file

Status: implemented and tested with synthetic exports.

**Problem and previous behaviour.** Nothing tied `<id>.m3.json` to `<id>.m3.npz`. An NPZ of the same
shape from another export was scored without a warning, and an interrupted re-export could leave
old metadata next to new scores.

**Design.** The exporter records `scores_sha256`, the SHA-256 of the exact NPZ bytes. M4 reads the file
once, hashes those bytes, compares, and parses the same bytes, so the file cannot change between check
and use. The output reports `provenance.inputs.m3_scores_integrity_verified`. `scores_file` may not
leave the metadata's directory. The exporter writes both files in full before it replaces anything.

**Files.** M3 `export.py`; M4 `adapters/m3_adapter.py`, `schemas/m3_input.py`, `pipeline.py`, `cli.py`;
`contracts/m3/`; `modules/m4/docs/data_contract.md`.

**Compatibility.** Metadata without the field still loads and is reported as not verified. A supplied
but malformed digest, `null` included, is refused. Absolute paths and `..` in `scores_file` are refused;
the exporter never wrote them, and a caller can pass the NPZ path explicitly.

**Review.** The reviewer requested changes; all important findings were reproduced as failing tests and
fixed: raw exceptions from damaged NPZ headers and JSON (one such file stopped `analyze-dir`), non-numeric
decoded arrays, loss of the previous export on a full disk, and a shared temporary name for simultaneous exports.

**Tests.** `modules/m3/tests/test_export_integrity.py`, `modules/m4/tests/unit/test_m3_scores_integrity.py`.

**Limitations.** A digest is not a signature: whoever can edit both files can recompute it. Simultaneous
exports of one sample are not coordinated; M4 refuses a mixed pair. On Windows, replacing an NPZ that
another program holds open fails after the old metadata is removed. Two readers do not check the digest (backlog 17).

## 2027-01-01 — Increment 05: M3 exports are tested against the published schema

Status: implemented and tested with synthetic posteriors.

**Problem.** `contracts/m3/m3-metadata.schema.json` was published, but no test compared it with what the
exporter writes, and M4 checked `class_order` not at all and `phone_to_id` only by equality.

**Design.** `tests/integration/test_m3_export_contract.py` calls the real `export_m4`, validates the
metadata with `jsonschema`, and loads the pair with M4's adapter. Damaged metadata is tried against both.
Values that are well-formed but contradict the inventory or the NPZ are left to the adapter, since a JSON
Schema cannot see them.

**Result.** The exporter already met the schema. The schema was looser than the contract: it now types
`model_provenance`, limits class ids to 1–39 and requires unique class names. M4 refuses a wrong
`class_order` and a `phone_to_id` that is not an object of integers.

**Compatibility.** Every file the exporter writes still passes. `jsonschema` is a test dependency only
(`tests/requirements-contracts.txt`); without it the test file fails to import, it is not skipped.

**Limitations.** M4's `examples/m3_output_contract` shows adapter input and does not meet this schema
(documented in `contracts/m3/README.md`). Only `export_m4` was run, not model inference.

## 2027-01-01 — Increment 06: the M2 CLI, service and demo pipeline align with the same settings

Status: implemented and tested with a fake aligner.

**Problem and previous behaviour.** The service passed beam 100 / retry 400 to MFA. The bare CLI and
`scripts/demo_cli.py` passed nothing, so MFA used its own 10 / 40. The service also ignored
`ASA_M2_CONFIG` when aligning, although its prepare step used it. Results for one recording could
depend on the entry point.

**Root cause.** The beams lived in a file only the service loaded, and that file's base was fixed.

**Design.** The beams are defaults of `MFAConfig` in `modules/m2/src/asa_m2/config.py` and are written
nowhere else. The service starts from the same base file as the CLI and adds only its worker address.
Precedence is documented in `modules/m2/docs/architecture.md`. The service's values were kept because the
only recorded observation (one 69 s recording) favoured them; this is not evidence of better alignments.
Beams must be positive integers with `retry_beam >= beam`; an invalid `--num-jobs` and an unreadable
configuration file are now reported as such.

**Files.** M2 `config.py`, `cli.py`, `alignment/mfa_adapter.py`, `alignment.yaml`, new
`configs/mfa_default_beam.yaml`; `apps/services/m2_api.py`, `m2_service.yaml`; two research scripts.

**Compatibility.** `asa-m2 align-mfa` without beam settings now aligns with 100 / 400. To repeat an earlier
run, pass `--config configs/mfa_default_beam.yaml`; `audit_speed_bias.py` and the commands printed by
`l2arctic_6spk_masked.py` do so, so they keep the settings of the recorded runs. The configuration
fingerprint changes. Explicit `null` still means MFA's own values.

**Tests.** `tests/integration/test_m2_config_parity.py` runs the three production paths and compares what MFA
receives, the settings every `asa-m2` command resolves and the resulting phone times, with and without `ASA_M2_CONFIG`.

**Limitations.** Real MFA was not run. Run time and alignment quality were not evaluated.

## 2027-01-01 — Increment 07: integration test of the file contracts

Status: implemented and tested with synthetic files.

**Problem.** Each module tested its own side of a file format with its own fixtures. No test passed files
written by M2 and M3 to M4.

**Design.** `tests/integration/test_pipeline_contracts.py` runs the real `asa-m2 prepare-corpus` and
`align-mfa` with M2's fake `mfa`, the real M3 exporter on hand-made posteriors, a real calibration fit on
made-up scores, and the real `asa-m4 analyze`. It validates all three published schemas and checks audio
hash, score digest, calibration scope, phone order and times. Damaged inputs must stop with a named error
and write no result; impossible phone times must be reported as not evaluated.

**Found by it.** M4's M2 loader let an over-large number and very deep nesting escape as raw Python errors.

**CI.** The `integration-contracts` job installs M2's environment, the service requirements and `jsonschema`,
without torch, models, data or MFA. The workflow was not run remotely.

**Limitations.** Model inference, real MFA, containers and the HTTP path through the demo are not covered.
The test shows that the software agrees on its formats, not that any result about speech is right.
### Review of Increments 05–07

An independent read-only reviewer requested changes. Fixed, each with a test: the class-axis test
compared only descriptions, so swapped score columns passed (a deliberate swap in a copy now fails);
M2's configuration loader let some YAML conversion errors escape; the worker ignored `mfa_root_dir`
silently and now refuses it; the parity test did not look at `prepare-corpus`; M4 let a scalar label
array and unpaired surrogates escape as raw errors. Documented, not changed: Compose does not pass
`ASA_M2_CONFIG` on, and a relative path depends on the working directory.

### Results for Increments 03–07 (local, Windows, CPU only, after the last change)

| Suite | Passed | Not run |
|---|---|---|
| M2 | 631 | 3 skipped: live MFA, eSpeak and Qwen |
| M3 | 155 | 8 skipped: local models and data that are not in the repository |
| M4 | 652 | 1 skipped: symbolic links need a Windows privilege |
| M3 export contract + pipeline contracts | 78 + 28 | 0 |
| M2 configuration parity | 4 | 0 |
| Supported interfaces, services, demo, Compose, Colab helpers | 3, 63, 28, 16, 12 | 0 |
| Scripts and tools | 434 | 2 expected failures, as before |

`ruff check .` and `mypy` (root, M2, M4) report nothing. `tools/paper1_text` passed (28). No single local environment holds all test packages, so the suites ran in
three existing ones; installing `tests/requirements-contracts.txt` and the CI workflow were not tried.
`test_asa_m3_predict_uses_saved_layer_18_with_fake_encoder` fails on a machine with a visible GPU (device
mismatch in the test, present before this work) and passes on CPU, as in CI.
