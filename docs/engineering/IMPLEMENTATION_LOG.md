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

## 2027-01-01 — Increment 08, phase 1: every application reader checks the M3 score digest

**Issue.** M4 verified `scores_sha256`; three other readers did not: the M3 service's own response, the
demo's example bundle, and the demo CLI's reader of decoded phones (not in the backlog; found while
listing readers). Each could show scores from another export as if they belonged to the metadata.

**Root cause.** Each reader opened the NPZ itself, and Increment 04 changed only M4's adapter.

**Decision.** One small file, `apps/m3_scores.py` (standard library and NumPy), serves the three. M4's
adapter is unchanged and not imported: the M3 and demo images do not contain M4 code. One table in
`tests/integration/test_m3_artifact_readers.py` runs the shared rules (digest, shape, class order,
frame times) against all four readers. Some checks are stricter than M4's because the values are shown
directly: scores must be probabilities, decoded labels known phones. Both images copy the new file.

**Compatibility.** Pairs without a digest still load and are reported as not verified. New reply key
`scores_integrity_verified` (M3 service); new provenance key `m3_scores_integrity_verified` (bundle).
A damaged pair now gives HTTP 422 from the M3 service where it gave 500.

**Review.** An independent read-only reviewer found no way around the digest, but found inputs with a
correct digest that gave HTTP 500 (undecodable labels, NaN in the metadata, scores that overflow
float32), and a swapped `class_order` and falling frame times that were shown. All are now refused and
in the test table. The image test now also fails if M4 or PyTorch is imported.

**Limits.** The offline command `asa-m3 evaluate` reads only NPZ files and does not check digests. A
digest is not a signature. The images were not built.

## 2027-01-01 — Increment 08, phase 2: the demo CLI validates calibration with M4 before running

**Issue.** The preflight compared only `kind`. A file M4 would refuse passed, M2 and M3 ran, and the
run failed at the last stage.

**Root cause.** The preflight had its own, weaker check instead of asking M4.

**Decision.** The preflight runs the existing `asa-m4 inspect-calibration` with the same console
script, working directory and `--phone-to-id` as `asa-m4 analyze`. That command calls M4's production
loader, so no rule is repeated and the demo's interpreter needs no M4 package. Anything that prevents
validation (no command, timeout, crash, unreadable reply) is an error; the run never continues
uncalibrated when a calibration was asked for.

**Review.** The reviewer found that a valid artifact with a speaker name outside the Windows code page
was refused; the child now writes UTF-8 (tested). The reviewer also noted the limit below.

**Compatibility.** Valid artifacts, and runs without `--calibration`, behave as before. An installed
`asa-m4` too old to have `inspect-calibration` is refused.

**Limits.** A valid artifact fitted on *another* checkpoint is not refused early: `asa-m4 analyze`
compares the scope, after M2 and M3. An earlier comparison is possible, but should reuse M4's rule
rather than copy it (backlog item 18). Tests run the real M4 command as a child process, but
not through an installed console script.

## 2027-01-01 — Increment 08, phase 3: Compose can run M2 with an operator's settings

**Issue.** `docker-compose.yml` did not pass `ASA_M2_CONFIG`, so containers always used the packaged
settings. Passing the value would not help: it is a host path, and M2 resolves includes and resources
relative to the YAML file.

**Decision.** An optional overlay, `docker-compose.m2-config.yml`, mounts the whole directory read-only
at `/config/m2` and sets a container path. It uses its own variables (`ASA_M2_CONFIG_HOST_DIR`,
`ASA_M2_CONFIG_FILE`), so a host path set for a local `asa-m2` never reaches the container. Operator
steps and the stage at which each fault appears are in
[deployment](../architecture/deployment.md#custom-m2-settings).

**Compatibility.** Without the overlay the rendered stack is unchanged. Alignment defaults are
unchanged. The overlay combines with the GPU overlay in either order.

**Validation.** `tests/integration/test_compose_m2_config.py` checks rendered configurations;
`test_m2_config_parity.py` runs the service and the real `asa-m2` on a moved directory with an include
and a relative inventory, and on four broken ones.

**Review.** The reviewer confirmed the rendering and loading and found that `asa-m2 check` accepts
options the service's MFA worker refuses (for example `fine_tune`); the operator steps now list them.

**Limits.** No container was started. `docker compose config` does not notice a missing host
directory, and `/health` does not validate the settings.

## 2027-01-01 — Increment 08, phase 4: the fake-encoder test runs on GPU machines

**Issue.** `test_asa_m3_predict_uses_saved_layer_18_with_fake_encoder` failed wherever CUDA was available.

**Root cause.** A fault in the test only. Its fake encoder always created CPU tensors, while
`M3Predictor` had moved the head to CUDA. The real encoder answers on its input's device, so
production code is unchanged.

**Decision.** The fake now follows its input's device and dtype. The test runs on the CPU, on CUDA
(skipped with a reason when there is none) and with the default choice, and checks which device was
used. A separate test uses PyTorch's `meta` device, so the old fault is caught without a GPU. CUDA is
not disabled or patched away.

**Validation.** Passed on an RTX 3050 and with the GPU hidden. With the old fake put back, the `meta`
tests and both CUDA runs fail. CI has no GPU and skips the CUDA case.

## 2027-01-01 — Increment 08, phase 5: one phone has one index in M2's timeline, M4 and the demo

**Issue.** For a recording of several sentences, the M2 service and the demo each renumbered phones and
words. With real M2 and M4 code on synthetic records the numbers differed after an OOV marker, an
unknown phone label, a target without an interval, or a word without a selected variant. Word numbers
could also collide: after the sentence "OOV hi", the phones of the next word "bye" were shown under
"hi".

**Root cause.** Three different counts. M2 counted phone entries, but used that count for canonical
indices too. The demo counted M4's results, which leave out OOV markers and include targets without an
interval, and it counted M4's words, which leave out words without phones.

**Decision.** M2 counts once (`with_index_offsets` in `apps/services/m2_api.py`) and returns
`index_offsets` with each sentence; `timeline_record` and the demo's `merge_sentences` both use it. The
meaning of every index is unchanged and listed in
[the services README](../../apps/services/README.md#index-numbering). `phone_index` still counts OOV
markers, as M2's data contract says, so gaps in M4's list are correct.

**Also changed.** In the timeline record, `canonical_phones`, each token's selected variant and the flags
that name a word or phone now come from the sentence alignments. They came from the whole-recording
alignment, whose intervals the record does not contain. Phones without a word are shown once instead
of under every "(unassigned)" card.

**Review.** An independent reviewer compared sentence and whole-text numbering on 3,000 random texts with
real G2P and M2's exporter (synthetic intervals): no difference. The reviewer found that this change had
left tokens with the variant of the other alignment, that a phone flag could keep the time from before
the phone was clamped, and the repeated "(unassigned)" phones. All fixed and tested.

**Compatibility.** No schema version changes: `index_offsets` is an extra reply key and M2 and M4 files
are untouched. The new demo refuses several sentences from an older M2 service, with a message. An
older demo ignores the key. Exported results of several sentences get other numbers than before if they
contain one of the four causes above; all others keep theirs.

**Limits.** M2 reports an unresolved word as an error, and the service then refuses the recording, so
OOV words reach this code only when the dictionary had the word and the aligner still marked it. The
other three causes do not need an OOV word.

## 2027-01-01 — Increment 08, phase 6: deletion of a recording is reported truthfully

**Issue.** `DELETE /v1/work/<id>` always answered `cleaned: true`, also when files were left, and deleted
a workspace M2 was still writing. The demo ignored the answer, while its page said that recordings are
removed.

**Root cause.** `shutil.rmtree(ignore_errors=True)` in three places, with no check afterwards.

**Decision.**

- One helper deletes, logs each failure (path inside the work directory and error type, no absolute
  path) and returns whether anything is left.
- DELETE answers `removed`, `absent`, `scheduled` or `failed`; `cleaned` is true only for the first two.
- While M2 aligns a request, DELETE only marks it, and the workspace goes when the alignment ends.
- A failed cleanup never replaces the request's own error. If the output of a first attempt cannot be
  removed, M2 reports the worker error instead of retrying into "output exists".
- A link in place of a workspace is not followed (before, its target was deleted).
- A cancelled request keeps its workspace until the `asa-m2` command it started has ended,
  except when the service itself is forced to stop.
- The demo shows the outcome of the deletion and logs an unconfirmed one.

**Sweep of old workspaces: not part of this phase.** M3 and M4 run in other containers and recorded no
use of a workspace, so age alone did not prove that it is free. The lease was added afterwards; see the
last section of this increment and
[Workspace lifecycle](../../apps/services/README.md#workspace-lifecycle).

**Review.** An independent reviewer showed that cancelling a request gave the workspace up while `asa-m2`
was still writing (fixed, tested), that the demo's wording ignored Gradio's own copy of the upload
(reworded, documented), and that the first lease proposal let a late writer recreate a swept directory
(corrected). Smaller findings on logging and an invalid service URL are fixed too.

**Compatibility.** Same route; `cleaned` and `request_id` keep their names. New codes: 202 and 500. The
new demo reports "not confirmed" for an older M2, whose answer proves nothing.

**Limits.** The protection covers one M2 process (the image runs one) and only M2's own alignments. Tests
simulate an undeletable file; small trees are deleted on the service's event loop, as before. The shared Docker volume was not exercised.

## 2027-01-01 — Increment 08, phase 7: integrated verification

There is no single end-to-end test: that would need fakes at every layer. Each scenario runs the
production code at its own boundary, on synthetic files.

| Scenario | Test | Replaced by a fake |
|---|---|---|
| A. Valid M3 pair: same scores and integrity state in every reader | `test_m3_artifact_readers.py` (M3 exporter; service, demo, demo CLI and M4 readers) | posteriors |
| B. One changed byte: every reader refuses | same file | posteriors |
| C. Pair without a digest: read, never called verified | same file | posteriors |
| D. Malformed calibration stops the run before M2 and M3; M4 refuses it too | `scripts/tests/test_demo_cli.py` (M4's CLI as a child process), `test_pipeline_contracts.py` | M2 and M3 stages |
| E. Base, custom and GPU Compose rendering; M2 loads the mounted layout | `test_compose_m2_config.py`, `test_m2_config_parity.py` | no container is started |
| F. OOV words: one identity in M2, M4 and the demo | `test_oov_phone_identity.py` (M4's analysis) | alignment, posteriors |
| G. Active workspace survives, old ones are left alone, failed deletion is reported | `test_workspace_cleanup.py` | `asa-m2`, undeletable file |

All of them are in `.github/workflows/ci.yml`, without datasets, weights or MFA.

**Local results** (Windows, Python 3.12, GPU hidden except in phase 4):

| Suite | Result |
|---|---|
| M2 | 631 passed, 3 skipped (live eSpeak, MFA, Qwen) |
| M3 | 155 passed, 8 skipped |
| M4 | 652 passed, 1 skipped |
| Artifact readers and OOV identity | 204 passed |
| Services and demo | 115 passed, 1 skipped |
| Compose rendering | 24 passed |
| Interfaces, export and pipeline contracts, configuration parity | 118 passed |
| Scripts, tools, Colab helpers | 471 passed, 2 expected failures |
| `ruff check .`, `mypy` (root, M2, M4) | clean |

**Review.** The final independent review approved the increment. It found that flags about a word kept
the time from before the word was clamped (fixed, tested) and that a forced service stop can still
leave files (documented).

**Not verified.** The CI workflow has not run with these changes, and no MFA alignment, checkpoint or
recording was used. Containers were tried afterwards; see the next section.

## 2027-01-01 — Increment 08: trial in containers

**Setup.** The four images were built from this working tree and run on Docker Desktop 4.86.0 for
Windows (Engine 29.7.2), as a separate Compose project. The input was a sine tone. Two parts were fake,
mounted from outside the repository: the MFA worker (evenly spaced phones) and the M3 model (made-up
posteriors). The services, `asa-m2`, M3's exporter, M4, the demo's `run_live`, HTTP and the shared
volume were real.

| Tried | Result |
|---|---|
| Unmodified stack without models | All containers healthy; M2 and M3 report what is missing |
| Custom M2 settings | `asa-m2 check` passes; the mount is read-only; include, lexicon and beams (50/200) take effect without a restart. Without the overlay the beams are 100/400 |
| Missing settings file | `asa-m2 check` exits with 3 |
| Missing settings directory | Docker Desktop creates it empty despite `create_host_path: false`; the check then exits with 3. The deployment guide said that the start fails; corrected |
| Two sentences with an OOV word each | The run completes; all 4 phones have the same indices, target and times in M2's record and M4's result, on the right word cards |
| M3 scores changed by one byte | HTTP 422, no result shown, workspace removed |
| DELETE during an alignment | 202 `scheduled`, `/health` still answers, workspace gone when the alignment ends |
| Client disconnects during an alignment | The alignment runs to its end; DELETE answers `scheduled`, and the workspace is removed then |
| Files M2 may not delete (M2 as another user) | 500 `failed`; the log names them without the full path |
| M2 killed during an alignment | The demo says "not confirmed"; the recording is still there after the restart, until a DELETE. Closed afterwards; see the next section |

**Still not verified.** Real MFA and a real checkpoint, the GPU overlay, a Linux host, a whole run through
the browser page, and CI.

## 2027-01-01 — Increment 08: workspaces are leased, and leftovers reported or swept

**Issue.** After a crash of M2 or the demo, or a failed deletion, a recording stayed in the work volume
until someone deleted the volume. A deletion while M3 or M4 worked could also be undone: their writers
create missing directories.

**Decision.**

- M2, M3 and M4 renew `/work/<id>/.lease` when a request starts and every minute until it ends.
- M3 and M4 answer 404 for a workspace that does not exist, and 410 if it is deleted while they work;
  files they wrote after the deletion are removed.
- M2 checks the leases at its start and every five minutes. By default it only logs leftovers. With
  `ASA_WORKSPACE_RETENTION_HOURS` (at least 2) it deletes them.
- Two checks in a row must find the same expired lease, because after the computer slept the lease of a
  running request looks old until it is renewed. The directory is given back if its lease changed while
  the sweep took it.
- Every deletion first renames the workspace to `.swept-<id>`, so one that a kill cuts short is finished by
  the next check when a retention time is set.
- A directory without a lease is never deleted: nothing is known about its use.

**Tests.** `test_workspace_cleanup.py` covers renewal, refusal, late writers in M3 and M4, each rule of
the sweep, and its failures. By hand, with real processes on one directory: an M2 killed while aligning
left the recording, a restarted M2 swept it, and the workspace of an M3 request still running survived.
That run used seconds in place of hours and no HTTP.

**Review.** An independent reviewer found no way for the sweep to take a workspace in use. It found that a
kill during a deletion removed the lease before the recording, which was then never swept (now renamed
first), that the sweep held a lock the event loop needs while it deleted, that the 410 hid the module's
own error, and that `inf` was accepted as a retention time. All are fixed and tested.

**Compatibility.** Nothing is deleted unless the setting is made. M2, M3 and M4 must have the same
version before it is, since an older M3 or M4 renews no lease. Workspaces of older versions have no
lease and are only reported.

**Trial in containers.** Same setup and same two fakes as in the trial above, with images built from this
working tree. Leases were made old with `touch`; the sweep ran at its real interval of five minutes.

| Tried | Result |
|---|---|
| Retention time of 1 hour | M2 does not start and names the variable |
| No retention time, lease 3 hours old | Named in the log, kept |
| M3 and M4 asked for a workspace that does not exist | 404, no directory created |
| DELETE while M3 works | 200 `removed`; M3 answers 410 and nothing comes back |
| M2 killed while aligning, lease then made 3 hours old, retention 2 hours | Kept by the first check, deleted by the second |
| M2 killed while deleting a large workspace | The rest, already without a lease, was finished after the restart |
| M3 request of over 6 minutes whose lease looked expired at the first check | Renewed by M3, kept by the second check; the request succeeds |
| Lease of 90 minutes; no lease | Both kept; the one without a lease is named in the log |

**Limits.** Not tried on a Linux host or with real models, and the CI workflow has not run. Where the rename
is refused, the workspace is deleted in place, and what a kill then leaves can lack a lease and is only
reported. So is what M3 or M4 wrote after a deletion if they are killed before removing it. M3 and M4 lease
the workspace of the request id, not another one an artifact path may point into.
