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

**Demo URL:** not deployed.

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
| [M2](modules/m2/README.md) | Text normalization, G2P, audio preparation, MFA alignment, TextGrid QC, and schema 1.0 export | Python 3.10+; MFA is a separate Conda dependency |
| [M3](modules/m3/docs/m3_vietnamese/README.md) | Frozen XLS-R encoder with a 40-class CTC head and M4 contract export | Python 3.12+; PyTorch and Transformers |
| [M4](modules/m4/README.md) | Validate M2/M3 inputs, compare evidence, classify, and export analysis | Python 3.12+; CPU-only |
| [Demo](apps/demo/README.md) | Gradio UI and internal service orchestration | Python 3.12+; live mode requires external models and services |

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

The demo has **Live inference** and **Configured example** modes. Live mode
checks M2/M3/M4 services and reports missing models. Example mode reads an
external, permission-cleared bundle. No permission-cleared speech bundle or
selected M3 CTC checkpoint is currently included, so neither mode can produce a
real end-to-end result until maintainers configure those inputs.

```powershell
Copy-Item .env.example .env
# Edit .env with an installed MFA acoustic model and external model paths.
docker compose up --build
```

Dockerfiles and Compose configuration are prepared but could not be built in
the current desktop session because the Docker engine is not running. The
Compose file can still be syntax-checked with `docker compose config`.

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

Twelve LOSO training runs have been completed across four Vietnamese speakers. No checkpoint has been selected. PER remains high, and these results have not been validated for student assessment.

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
