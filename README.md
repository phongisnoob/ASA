---
title: ASA Pronunciation Research Platform
sdk: gradio
sdk_version: 6.0.0
python_version: 3.12
app_file: apps/demo/app.py
---

# ASA Pronunciation Research Platform

ASA is a research software monorepo for exploring English pronunciation
assessment with three separate modules. It is an experimental research
prototype; it has not been validated as a calibrated language assessment tool.

**Local demo URL:** [http://localhost:7860](http://localhost:7860) while the Docker Compose stack is running. There is no hosted public deployment.

## Pipeline

```mermaid
flowchart LR
    A[WAV + transcript] --> B[M2: normalize, G2P, forced alignment]
    A --> C[M3: acoustic phone posteriors]
    B --> D[M4: evidence comparison and diagnosis]
    C --> D
    D --> E[JSON analysis]
```

M2 supplies expected canonical phones and approximate alignment times. Its
forced-alignment labels are not actual-phone ground truth. M3 predicts acoustic
phone posteriors from audio. M4 compares the two inputs, reports uncertainty,
and emits structured JSON. No LLM feedback layer is used. M4 outputs are
uncalibrated unless a separately validated calibration artifact is provided.

## Components

| Module | Responsibility | Runtime |
| --- | --- | --- |
| [M2](modules/m2/README.md) | Text normalization, G2P, audio preparation, MFA alignment, TextGrid QC, and schema 1.0 export | Docker Compose includes MFA 3.4.3; local Python setup is also supported |
| [M3](modules/m3/docs/m3_vietnamese/README.md) | Frozen XLS-R encoder with a 40-class CTC head and M4 contract export | Python 3.12+; PyTorch and Transformers |
| [M4](modules/m4/README.md) | Validate M2/M3 inputs, compare evidence, classify, and export analysis | Python 3.12+; CPU-only |
| [Demo](apps/demo/README.md) | Gradio UI and internal service orchestration | Docker Compose CPU profile or Python 3.12+ with separately configured services |

The modules have separate environments and containers. See
[architecture and contracts](docs/architecture/README.md),
[model setup](docs/model.md), and [GitHub preparation notes](GITHUB_SETUP.md).

## Quick start: module tests

Use Python 3.12 for the reproducible test commands. Each module remains
independently installable:

```powershell
py -3.12 -m venv .venv-m2
.\.venv-m2\Scripts\python.exe -m pip install -r modules/m2/requirements-dev.txt
.\.venv-m2\Scripts\python.exe -m pip install -e modules/m2 --no-deps
.\.venv-m2\Scripts\python.exe -m pytest modules/m2/tests -q
```

M3 and M4 have separate setup and test commands in
[docs/development.md](docs/development.md). MFA-dependent M2 integration tests
skip when MFA or its acoustic model is unavailable.

## Demo and Docker

The CPU Docker Compose stack runs Gradio and the M2, M3, and M4 APIs. Live
inference accepts a WAV and transcript, then routes them through M2 → M3 → M4.
The services have been built and their health checks pass on the current
workstation. A real audio-to-analysis smoke run is still pending a user-supplied
WAV and transcript, so service health should not be read as validation of an
audio result.

Model and MFA files live outside Git. For the current local demo, provision:

```text
local-models/
├── mfa/                                  # MFA acoustic model directory
├── m3/models/xls-r-300m/                 # pinned XLS-R snapshot
└── m3-layer18/fold_1/seed_42/
    ├── best.pt
    └── checkpoint_metadata.json
```

This workstation's technical demo uses the completed fold 1 / seed 42 CTC
checkpoint with hidden layer 18. That explicit demo choice is not a selection
of a production model. The XLS-R snapshot uses revision
`1a640f32ac3e39899438a2931f9924c02f080a54`.

Create `.env` from the template if needed, then set these values (the `.env`
file is local and must not be committed):

```dotenv
ASA_MFA_ACOUSTIC_MODEL=english_us_arpa
ASA_MFA_HOST_DIR=./local-models/mfa
ASA_XLSR_HOST_DIR=./local-models/m3/models/xls-r-300m
ASA_CTC_HOST_DIR=./local-models/m3-layer18
ASA_M3_CTC_CHECKPOINT=/models/ctc/fold_1/seed_42/best.pt
ASA_M3_MODEL_REVISION=1a640f32ac3e39899438a2931f9924c02f080a54
```

On Windows PowerShell:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit .env and set the values above.
docker compose config --quiet
docker compose build
docker compose run --rm --no-deps m2-api mfa version
docker compose run --rm --no-deps m2-api mfa model download acoustic english_us_arpa
docker compose run --rm --no-deps m2-api mfa model inspect acoustic english_us_arpa
docker compose up -d
docker compose ps
```

The MFA version check should report `3.4.3`. Wait for all four services to
report healthy, then open [http://localhost:7860](http://localhost:7860) and
choose **Live inference**. The default upload limit is 15 MiB and 30 seconds.
M2 generates its dictionary as part of the request; no separate MFA dictionary
download is needed. To stop the stack while preserving its named work volume,
run `docker compose down` (do not add `--volumes` if the work volume is needed).

The separate **Configured example** mode requires a permission-cleared bundle
outside Git, configured with `ASA_DEMO_EXAMPLE_BUNDLE`. No speech bundle is
included. The synthetic M4 contract fixture is for software tests only and is
not a spoken example.

## Data, models, and licensing

No L2-ARCTIC audio, full annotations, feature cache, XLS-R weights, training
checkpoint, or user-uploaded audio is part of this repository. Dataset users
must obtain the dataset through its official access route and follow its current
license and participant-use terms. The XLS-R identifier, pinned revision, and
verified encoder checksum are documented in [docs/model.md](docs/model.md);
model weights must be stored outside Git. The trained 40-class CTC checkpoint
is not selected or included.

The top-level `LICENSE` intentionally states that the monorepo has no
repo-wide license declaration. Resolve component and redistribution rights
before public release.

## Current M3 training status

Twelve LOSO training runs have been completed across four Vietnamese speakers.
No checkpoint has been selected for production. The local technical demo uses
fold 1 / seed 42 / hidden layer 18 to exercise the pipeline. PER remains high,
and these results have not been validated for student assessment.

## Research limitations

- M2 alignment indicates the canonical target and approximate time interval; it
  does not identify what the speaker actually produced.
- M3 frame posteriors and decoded phones are experimental outputs, not
  calibrated probabilities of correctness.
- M4 currently reports score-only/uncalibrated decisions without validated
  human-labelled MDD evaluation.
- The included M2 audio and M4 contract fixture are synthetic software fixtures.
  They are not speech and are never presented as model predictions.
- Historical M3 research outputs remain in their original source tree and were
  excluded from this source-only copy.

## Citation and contribution

No publication citation is claimed by this repository snapshot. Add the
project's approved citation and contributor guide after the maintainers confirm
authorship, data/model licenses, and research claims. See
[GITHUB_SETUP.md](GITHUB_SETUP.md) before creating a remote.
