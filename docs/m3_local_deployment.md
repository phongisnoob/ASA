# M3 local deployment

M3 inference uses the unchanged M3 checkpoint provenance, the pinned local XLS-R
300M snapshot, and the existing M2 → M3 → M4 data contracts. Model files live
under `local-models/m3/`, which is ignored by Git.

## Artifact layout and selection

The imported package contains every completed LOSO run:

```text
local-models/m3/
├── checkpoints/fold_1..4/seed_42..62/{best.pt,last.pt,checkpoint_metadata.json}
├── models/xls-r-300m/{config.json,preprocessor_config.json,pytorch_model.bin,model_manifest.json}
├── packaged_checkpoint/
├── reports/
├── configs/
├── splits/
└── import_manifest.json
```

Each fold leaves one speaker out of training: fold 1 leaves out HQTV, fold 2
PNV, fold 3 THV, and fold 4 TLV. Seeds 42, 52, and 62 are preserved for every
fold. Pick a specific `best.pt` for a run; M3 does not route speakers to folds
or declare one fold a universal production model.

### Demo default (not a production model)

The local technical demo pins one checkpoint so every document, `.env.example`
and the M4 demo calibration refer to the same model:

| Field | Demo default |
| --- | --- |
| Checkpoint | `local-models/m3-layer18/fold_1/seed_42/best.pt` |
| Fold / held-out speaker / seed | fold 1 / HQTV / 42 |
| Hidden-state layer | 18 |
| CTC head SHA-256 | `c1d42f62f960efd99676322fcfab781da7bfbf24c8993b026cb1f7a53f73cfea` |
| Head input | per-frame LayerNorm (`normalize_hidden_states`), blank bias initialized to 3.0 |
| XLS-R revision | `1a640f32ac3e39899438a2931f9924c02f080a54` |
| M4 demo calibration | `local-models/m4/calibration.json`, OP2 `global_threshold`, fitted on PNV/THV/TLV for this checkpoint |

Since 2026-12-10 the demo uses the checkpoint retrained with LayerNorm (see the
[LOSO rerun](reports/m3_m4_loso_rerun_2026-12-10.md)). The earlier checkpoint
(`66ccdf09…`) no longer matches the demo calibration; keep the two together if you
switch back.

This is a pinned demo choice, not a model selection: the 12 Layer 18 LOSO runs
have not been compared for deployment and none is a production model. The
Layer 18 checkpoints are separate from the earlier last-layer package under
`local-models/m3/checkpoints/` (fold 1 / seed 42 there has a different SHA-256).
M4 calibration artifacts are fitted on one checkpoint's scores; `asa-m4 analyze`
refuses an artifact whose recorded checkpoint, fold, seed, layer, encoder
revision or posterior temperature differs from the M3 output's `model_provenance`.

The loader checks the checkpoint sidecar and SHA-256, the original training
configuration fingerprint, 40-class M2 ordering, blank ID 0, hidden size 1024,
the preprocessing fingerprint, and the frozen-encoder provenance. It reads the
original training config before resolving a separate local XLS-R runtime path.
It never rewrites a checkpoint or its config.

## Importing a package safely

From the repository root, inspect the ZIP before extraction:

```powershell
py -m pip install -e .\modules\m3
asa-m3 inspect-package --archive .\asa-m3-checkpoints.zip --verify-crc
```

Extraction rejects unsafe paths, symbolic links, duplicates, and overwrites. It
extracts checkpoints, the verified encoder snapshot, evaluation reports, model
card, configs, and split manifests. It leaves dataset files, canonical audio,
feature caches, and smoke-test runs in the ZIP. Extract into a new staging
directory, inspect its `import_manifest.json`, then move that directory to
`local-models\m3` only if that target does not exist:

```powershell
$stage = '.tmp\m3-import-staging'
asa-m3 extract-package --archive .\asa-m3-checkpoints.zip --destination $stage
if (Test-Path .\local-models\m3) { throw 'local-models\m3 already exists; keep both copies and compare hashes first.' }
New-Item -ItemType Directory -Force .\local-models | Out-Null
Move-Item -LiteralPath $stage -Destination .\local-models\m3
```

The import manifest records the source ZIP hash, extracted-file hashes, all 12
best/last checkpoint hashes, and the XLS-R revision/hash. Keep the original ZIP
until this receipt and the `asa-m3 validate-model` check pass.

## Windows inference

Python 3.12 or newer is required. Install M3 dependencies in the environment
that will run inference. Choose the checkpoint explicitly; the commands below use
the demo default:

```powershell
py -3.12 -m pip install -e .\modules\m3
$env:ASA_M3_XLSR_DIR = (Resolve-Path .\local-models\m3\models\xls-r-300m).Path
$env:ASA_M3_CTC_CHECKPOINT = (Resolve-Path .\local-models\m3-layer18\fold_1\seed_42\best.pt).Path
$env:ASA_M3_MODEL_REVISION = '1a640f32ac3e39899438a2931f9924c02f080a54'

asa-m3 validate-model `
  --checkpoint $env:ASA_M3_XLSR_DIR `
  --revision $env:ASA_M3_MODEL_REVISION

asa-m3 predict `
  --audio <canonical-m2-wav> `
  --m2-corpus-manifest <m2-corpus-manifest.json> `
  --sample-id <sample-id> `
  --speaker-id <speaker-id> `
  --checkpoint $env:ASA_M3_CTC_CHECKPOINT `
  --xlsr-dir $env:ASA_M3_XLSR_DIR `
  --device auto `
  --output .\outputs\m3-predictions
```

`--device auto` uses CUDA when available and otherwise CPU. Use `--device cpu` or
`--device cuda` to select explicitly. Inference first verifies that the WAV is
the exact canonical file recorded by the M2 manifest. It writes
`<sample-id>.m3.json` and `<sample-id>.m3.npz`; `scores` is finite normalized
probability data shaped `[T,40]` with the existing M4 timing and metadata fields.

For `docker compose`, mount the two directories from `.env`:

```dotenv
ASA_XLSR_HOST_DIR=./local-models/m3/models/xls-r-300m
ASA_CTC_HOST_DIR=./local-models/m3-layer18
ASA_M3_CTC_CHECKPOINT=/models/ctc/fold_1/seed_42/best.pt
```

The container stays unready until `ASA_M3_CTC_CHECKPOINT` names one verified
completed fold/seed checkpoint. The checkpoint path inside the container starts
with `/models/ctc/`.

## M4 handoff

Pass the M3 JSON and NPZ pair to the existing M4 analyzer with the corresponding
M2 alignment JSON. M3 exports the current v1 contract and does not change the
phone inventory or timing algorithm:

```powershell
asa-m4 validate `
  --m2-json <m2-alignment.json> `
  --m3-json .\outputs\m3-predictions\<sample-id>.m3.json `
  --m3-scores .\outputs\m3-predictions\<sample-id>.m3.npz `
  --phone-to-id .\modules\m2\src\asa_m2\resources\phone_to_id.json

asa-m4 analyze `
  --m2-json <m2-alignment.json> `
  --m3-json .\outputs\m3-predictions\<sample-id>.m3.json `
  --m3-scores .\outputs\m3-predictions\<sample-id>.m3.npz `
  --phone-to-id .\modules\m2\src\asa_m2\resources\phone_to_id.json `
  --output .\outputs\m4-results\<sample-id>.json
```

Without `--calibration`, M4 reports `scored_uncalibrated` decisions. To apply a
calibration artifact, check which checkpoint it was fitted on, then pass it:

```powershell
asa-m4 inspect-calibration `
  --calibration .\local-models\m4\calibration.json `
  --phone-to-id .\modules\m2\src\asa_m2\resources\phone_to_id.json
# add to the analyze command above:
#   --calibration .\local-models\m4\calibration.json
```

`analyze` exits with `CalibrationScopeError` if the artifact's recorded
checkpoint, fold, seed, layer, encoder revision or posterior temperature differs
from the M3 output's `model_provenance`. An artifact with no recorded checkpoint (for example one from
`asa-m4 calibrate`) is applied with `calibration.scope.verified: false`.

## Google Colab

Put the repository and the verified artifacts in Google Drive, then mount the
same local-model tree. Do not change the `config` saved in `best.pt`:

```python
from google.colab import drive
drive.mount('/content/drive')

import os
repo = '/content/drive/MyDrive/ASA-platform'
os.chdir(repo)
os.environ['ASA_M3_XLSR_DIR'] = f'{repo}/local-models/m3/models/xls-r-300m'
os.environ['ASA_M3_CTC_CHECKPOINT'] = f'{repo}/local-models/m3-layer18/fold_1/seed_42/best.pt'
os.environ['ASA_M3_MODEL_REVISION'] = '1a640f32ac3e39899438a2931f9924c02f080a54'
```

Install the M3 package in the current Colab runtime, then run the same
`asa-m3 validate-model` and `asa-m3 predict` commands. Use a canonical M2 WAV
and its manifest. The loader remains local-only and will stop if the XLS-R
revision or weight hash differs.

## Tests and integrity

Run M3 unit tests with `py -3.12 -m pytest modules/m3/tests`. Local integration
inference reads the real checkpoint and encoder but does not modify either.
`local-models/`, `.pt`, `.bin`, `.npz`, and `.zip` files are excluded from Git.
