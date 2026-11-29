# Initial engineering audit

## Repository and current state

The workspace root `repository root` contains separate `modules/m2`, `modules/m4`, and new `asa-m3` directories. The parent and both existing project directories have no `.git` metadata, so branch/status/diff cannot be obtained and no Git operations were performed. Python is 3.14.4; the active interpreter has PyTorch 2.11.0+cu128, torchaudio 2.11.0+cu128, NumPy and pandas, but no Transformers, PyYAML, librosa or SoundFile. CUDA is available on an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GiB VRAM. No XLS-R checkpoint was cached or loaded.

## M2

M2 source is `modules/m2/src/asa_m2`. It owns audio loading/resampling, text normalization, G2P, TextGrid processing, forced alignment adapters and JSON export. Its data contract explicitly says `realized_phone` is null and that forced alignment is not actual-phone evidence. The inventory files in `src/asa_m2/resources` declare `asa-arpabet-cmu39@1.0.0`, 39 ARPABET base phones, IDs 1–39, and blank ID 0. Forward, reverse and full definition were verified.

## M4

M4 is `modules/m4`. Its `adapters/m3_adapter.py` accepts JSON metadata plus NPZ posterior arrays, validates `[T,40]`, probability rows, timing, inventory metadata, decoded IDs/labels and decoding mode. It permits `ctc_greedy`. Its bundled mapping exactly matches M2. Existing M4 source/tests were not changed.

## Dataset

The available `modules/m2/downloads/l2arctic/HQTV.zip` contains 1,132 WAVs and transcripts, 1,132 forced-aligned TextGrids, and 150 manual annotation TextGrids for one speaker, HQTV (Vietnamese). The manual tiers contain 5,818 phone intervals. The audit found 3,752 reviewed-correct, 766 substitution, 477 deletion and 72 insertion tags; 113 utterances had fully supported labels under the strict policy. Other manual utterances were excluded as a whole due to unsupported, uncertain (`err`), starred/noncanonical labels, or invalid intervals. The archive duration is 4,138.895 seconds across the single-speaker archive. No additional speaker archives or combined annotation CSV were found in the workspace.

Official annotation guidance: [L2-ARCTIC corpus](https://psi.engr.tamu.edu/l2-arctic-corpus/) and [L2-ARCTIC documentation](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/). The official documentation distinguishes forced-aligned TextGrids from manual `/annotation` TextGrids and defines the perceived-phone tag conventions.

## Risks and implementation gate

One speaker cannot provide a speaker-independent split. `make-split` rejects fewer than three speakers, and `train` requires an actual-phone label provenance marker. Baseline training and independent evaluation were not run. The local Python 3.14 environment lacks Transformers and PyYAML, and this task did not download a 300M checkpoint. CPU fallback exists in code, but XLS-R execution on the current host has not been validated.

## Proposed and implemented changes

Add an isolated `asa-m3` package that reads shared M2/M4 inventory files, audits official manual annotation tiers, rejects unsupported utterances, provides speaker-group splitting, normalized audio loading, a frozen XLS-R/CTC model, train/evaluate/inference entry points and M4 JSON+NPZ export. Keep M2 and M4 sources untouched. The package and data/report artifacts are now present; real model execution stays gated on additional speakers, Transformers and a checkpoint.

## Updated implementation status (2026-11-22)

The active manifest now contains 113 speaker-prefixed samples (`HQTV_<recording-stem>`). The audit parses 4,590 labels across all manual annotations; 3,497 phone tokens belong to the 113 eligible utterances. The other 37 utterances are excluded and contain 1,093 parsed labels. Legacy IDs and manifest snapshots were preserved, and `reports/m3_stage1/sample_id_migration.csv` records the row-by-row migration.

The active `source_audio_sha256` field hashes the original WAV bytes inside the L2-ARCTIC archive; it does not identify the M2 canonical WAV. Each prepared row is bound to the source archive hash, original WAV member and manual `/annotation/*.TextGrid` member. Training revalidates those archive members, extracted hashes, manual tier labels and inventory IDs. M3 inference separately requires the exact canonical audio path and SHA-256 recorded by the M2 corpus manifest, then exports that canonical hash for M4 pair validation.

SciPy and SoundFile are installed for audio preprocessing. Transformers and PyYAML are absent; no XLS-R checkpoint was downloaded, and no model training or real-model inference was run. With only HQTV available, the speaker-independent split remains blocked. The M3/M4 adapter contract was checked with actual M2 canonical audio/alignment artifacts and synthetic posterior values.
