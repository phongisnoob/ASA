# ASA M3 Vietnamese reproduction commands (PowerShell)

Run commands from `modules/m3`. Current preflight is blocked on authorized PNV, THV, and TLV archives. The commands below are the implemented workflow to continue once those archives are present and verified. Do not run training until `training_readiness.json` says `ready: true`.

## 1. Prerequisites and archive placement

```powershell
Set-Location modules/m3
$env:PYTHONPATH = "src"
python --version
python -c "import torch, transformers, huggingface_hub, numpy, scipy; print(torch.__version__, transformers.__version__, huggingface_hub.__version__, numpy.__version__, scipy.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
Get-PSDrive D
Get-ChildItem Env:L2_ARCTIC_* -ErrorAction SilentlyContinue
```

Place user-authorized files at:

```text
modules/m3\data\raw\l2_arctic\PNV.zip
modules/m3\data\raw\l2_arctic\THV.zip
modules/m3\data\raw\l2_arctic\TLV.zip
```

HQTV is already present at `modules/m2\downloads\l2arctic\HQTV.zip`. Preserve that archive and the existing HQTV prepared rows.

## 2. Audit archives, then append only missing speakers

```powershell
python -m asa_m3.cli audit-data --archive modules/m2\downloads\l2arctic\HQTV.zip modules/m3\data\raw\l2_arctic\PNV.zip modules/m3\data\raw\l2_arctic\THV.zip modules/m3\data\raw\l2_arctic\TLV.zip --output data --reports reports\m3_vietnamese
python -m asa_m3.cli prepare-data --archive modules/m3\data\raw\l2_arctic\PNV.zip modules/m3\data\raw\l2_arctic\THV.zip modules/m3\data\raw\l2_arctic\TLV.zip --output data --reports reports\m3_vietnamese
```

`prepare-data` intentionally omits HQTV because it is already present; including it causes the duplicate-speaker protection to stop. Audit or preparation errors mean the speaker must remain excluded until resolved. Verify archive SHA-256 and the resulting manual annotation counts before continuing.

## 3. Canonical audio, folds, model, and features

Use new output names to preserve the existing HQTV canonical files and manifest. Identical HQTV WAV bytes allow the cache to be reused.

```powershell
python -m asa_m3.cli prepare-canonical-audio --manifest data\actual_phone_manifest.csv --output-dir outputs\m3_vietnamese\canonical_audio_complete --output-manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv
python -m asa_m3.cli make-loso-splits --manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv --output data\splits\vietnamese_loso_folds.json --summary reports\m3_vietnamese\loso_summary.md --seed 42 --validation-fraction 0.12
python -m asa_m3.cli validate-model --checkpoint models\pretrained\xls-r-300m --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --audio outputs\m3_vietnamese\canonical_audio_complete\HQTV_arctic_a0005.wav --report reports\m3_vietnamese\model_validation_report.json
python -m asa_m3.cli extract-features --manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv --checkpoint models\pretrained\xls-r-300m --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --cache outputs\m3_vietnamese\features --device cuda
```

The split command now replaces only the exact empty “blocked pending authorized speakers” sentinel after the full four-speaker manifest passes validation. It refuses to overwrite any other existing split file.

## 4. Readiness, one run, all runs, resume, evaluation

```powershell
python -m asa_m3.cli train-fold --config configs\m3_vietnamese.yaml --manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv --folds data\splits\vietnamese_loso_folds.json --cache outputs\m3_vietnamese\features --fold 1 --seed 42 --output outputs\m3_vietnamese
python -m asa_m3.cli train-all-folds --config configs\m3_vietnamese.yaml --manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv --folds data\splits\vietnamese_loso_folds.json --cache outputs\m3_vietnamese\features --output outputs\m3_vietnamese
python -m asa_m3.cli train-all-folds --config configs\m3_vietnamese.yaml --manifest reports\m3_vietnamese\canonical_audio_manifest_complete.csv --folds data\splits\vietnamese_loso_folds.json --cache outputs\m3_vietnamese\features --output outputs\m3_vietnamese --resume
python -m asa_m3.cli evaluate-loso --fold-root outputs\m3_vietnamese --reports-dir reports\m3_vietnamese
```

Both training commands run the complete readiness gate. A missing speaker, invalid provenance, incomplete cache, or fold leak stops before training. `--resume` continues runs from their `last.pt` checkpoints.

## 5. M2 corpus preparation and real M3 prediction

M3 `predict` requires a real M2 `corpus_manifest.json` of kind `asa_m2_corpus_manifest`, and the exact canonical WAV path recorded there. After M2 data is prepared, use the M2 environment:

```powershell
Set-Location modules/m2
& .\.venv\Scripts\asa-m2.exe prepare-corpus --manifest modules/m3\data\m2_input_manifest.csv --output modules/m3\data\processed\m3_vietnamese_m2_corpus --target-sample-rate 16000
```

Inspect `corpus_manifest.json` for the sample's `audio.output_wav`; use that exact WAV for M3. Current M2 outputs include only demo alignments (`S001`–`S003`), not verified HQTV alignments. Once the matching real M2 manifest and a trained fold checkpoint exist:

```powershell
Set-Location modules/m3
$env:PYTHONPATH = "src"
python -m asa_m3.cli predict --audio <canonical_wav_from_m2_manifest> --m2-corpus-manifest <path_to_m2_corpus_manifest.json> --sample-id HQTV_arctic_a0005 --speaker-id HQTV --checkpoint outputs\m3_vietnamese\fold_1\seed_42\best.pt --output outputs\m3_vietnamese\predictions
```

The placeholders are necessary because no full HQTV M2 corpus manifest exists in the current workspace. Do not substitute the demo `S001` manifest or a nonmatching WAV.

## 6. Validate and run M4.1 on real output

The M4.1 CLI supports `validate` (contract only) and `analyze` (scoring). Use a real M2 alignment JSON for the same sample plus the M3 files emitted by `predict`:

```powershell
Set-Location modules/m4
& .\.venv\Scripts\asa-m4.exe validate --phone-to-id modules/m2\src\asa_m2\resources\phone_to_id.json --m2-json <path_to_real_M2_alignment.json> --m3-json modules/m3\outputs\m3_vietnamese\predictions\HQTV_arctic_a0005.m3.json --m3-scores modules/m3\outputs\m3_vietnamese\predictions\HQTV_arctic_a0005.m3.npz
& .\.venv\Scripts\asa-m4.exe analyze --phone-to-id modules/m2\src\asa_m2\resources\phone_to_id.json --m2-json <path_to_real_M2_alignment.json> --m3-json modules/m3\outputs\m3_vietnamese\predictions\HQTV_arctic_a0005.m3.json --m3-scores modules/m3\outputs\m3_vietnamese\predictions\HQTV_arctic_a0005.m3.npz --output modules/m3\outputs\m3_vietnamese\predictions\HQTV_arctic_a0005.m4.json
```

Do not run these against synthetic M4 fixtures as experimental evidence. Current M2 alignment outputs are demo-only and current M3 has no trained checkpoint, so real integration remains pending.

## Completion addendum — 2026-11-23

The earlier status notes above record the pre-acquisition/pre-training state. They are superseded by the verified execution in `reports/m3_vietnamese/execution_log.md` and `final_experiment_report_vi.md`:

- The PNV, THV, and TLV archives were acquired and checksum-verified; all four speakers are in the canonical manifest.
- M2 prepared and validated 466 utterances. MFA 3.4.4 (accepted by M2 with a warning because only patch 3.4.3 was inspected) aligned 466/466 with the cached `english_us_arpa` model. The supported command included `--acoustic-model english_us_arpa --mfa-validate`.
- The XLS-R feature cache is complete, readiness passed, and all 12 LOSO fold/seed runs and held-out evaluations completed.
- A real held-out M3 prediction and its matching M2 alignment were validated and analyzed by M4 for `HQTV_arctic_a0005`. The M4 output is uncalibrated and is a single-sample integration result, not a corpus-wide M4 evaluation.

Current evidence and exact commands/results are in the reports listed above; keep M2 canonical alignment evidence distinct from M3 actual-phone predictions.

## Common blockers

- `Missing required verified Vietnamese speakers`: missing or invalid archive; training is correctly blocked.
- `FileExistsError` from `prepare-canonical-audio`: choose a new output directory/manifest instead of overwriting existing canonical files.
- Checkpoint revision/hash mismatch: restore the verified pinned checkpoint; do not silently download a different revision.
- Cache fingerprint mismatch: only affected features need re-extraction after validating the new inputs.
- M4 sample/hash mismatch: confirm sample ID, canonical WAV path, and audio SHA match between M2 and M3.
- MFA/M2 alignment unavailable: M3 CTC recognition and M4 scoring remain separate; do not invent M2 JSON.
