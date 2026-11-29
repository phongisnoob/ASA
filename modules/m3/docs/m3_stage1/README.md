# ASA M3 Stage 1

This module adds audio-only acoustic phone recognition with `facebook/wav2vec2-xls-r-300m`, a frozen encoder and a trainable 40-class CTC head. Inventory and class order are loaded from the existing M2 maps; M4's bundled map is checked for exact agreement. The recognition path never accepts a transcript.

## Data safety

Targets are built only from manually annotated L2-ARCTIC `/annotation/*.TextGrid` phone tiers. The local `HQTV.zip` is a single speaker archive. Official L2-ARCTIC conventions define the second phone field in substitution/addition annotations as the perceived phone; deletion contributes no realized phone. Uncertain `err`, starred deviation, malformed tags, and invalid intervals exclude the entire utterance. Forced-aligned `/textgrid` files and M2 target/aligned labels are never training targets.

The available data cannot support speaker-independent train/validation/test splits. The split command writes a blocked status and exits nonzero. Training and independent PER evaluation therefore remain gated until archives from at least three speakers, including verified annotations, are available.

## Setup (Windows PowerShell)

Use Python 3.12 or 3.13 in a dedicated environment supported by the chosen PyTorch/Transformers releases:

```powershell
cd modules/m3
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
asa-m3 --help
```

Runtime dependencies declare SciPy `resample_poly`, SoundFile, PyTorch and Transformers. `torchaudio` is not used. Audio is downmixed by channel mean, resampled with the same SciPy polyphase algorithm as M2 when needed, then normalized per utterance to zero mean and unit population standard deviation. The preprocessing specification and fingerprint are stored in checkpoints. The current task environment did not download an XLS-R checkpoint.

## Workflow

```powershell
asa-m3 audit-data
asa-m3 prepare-data
asa-m3 make-split
asa-m3 train
asa-m3 predict --audio path\to\canonical.wav --m2-corpus-manifest path\to\corpus_manifest.json --sample-id HQTV_arctic_a0005 --speaker-id HQTV --checkpoint outputs\m3_stage1\checkpoints\best.pt
asa-m3 evaluate
```

Sample IDs follow `<UPPERCASE_SPEAKER_ID>_<source_recording_stem>` (for example `HQTV_arctic_a0005`) in the audit, prepared audio/annotation filenames, M2 input manifest and M3/M4 output. A one-time legacy-ID migration keeps the old manifest and data files and writes a row-by-row mapping to `reports/m3_stage1/sample_id_migration.csv`.

`make-split` currently fails intentionally with one speaker. Do not work around that gate by splitting utterances from one speaker across train and test. Supply more speaker ZIPs with repeated `--archive` values to `audit-data` and `prepare-data`; preparation appends new speakers and refuses to overwrite one already prepared. `prepare-data` also writes `m2_input_manifest.csv` with the same sample IDs.

### Prepare the M2 canonical audio and run M3

```powershell
cd modules/m2
asa-m2 prepare-corpus --manifest ..\asa-m3\data\m2_input_manifest.csv --output data\processed\m3_stage1_corpus
asa-m2 validate-corpus --corpus data\processed\m3_stage1_corpus
asa-m2 align-mfa --corpus data\processed\m3_stage1_corpus --output data\outputs\m3_stage1_alignment

$m2Corpus = (Resolve-Path 'data\processed\m3_stage1_corpus').Path
$m2Manifest = Join-Path $m2Corpus 'corpus_manifest.json'
$sampleId = 'HQTV_arctic_a0005'
$m2Data = Get-Content -LiteralPath $m2Manifest -Raw | ConvertFrom-Json
$sample = $m2Data.samples | Where-Object sample_id -eq $sampleId
$canonicalWav = Join-Path $m2Corpus $sample.audio.output_wav

cd modules/m3
asa-m3 predict --audio $canonicalWav --m2-corpus-manifest $m2Manifest --sample-id $sampleId --speaker-id HQTV --checkpoint outputs\m3_stage1\checkpoints\best.pt
```

M3 verifies that `--audio` resolves to the exact WAV path and SHA-256 recorded in the M2 corpus manifest, then exports that same file hash. The M2 alignment JSON carries the matching canonical-audio hash for M4 pair validation. M3 rejects a source WAV, another sample's WAV, or a modified canonical WAV.

## M4 output

M3 emits the existing M4 v1 pair: `<sample>.m3.json` and `<sample>.m3.npz`. Posterior class 0 is blank; classes 1–39 use the verified M2 IDs. Scores are probabilities `[T,40]`; frame centers and free-running `ctc_greedy` decoded IDs are provided. SHA-256 identifies the exact canonical M2 WAV. Decoded maximum frame scores and posteriors are explicitly uncalibrated.
