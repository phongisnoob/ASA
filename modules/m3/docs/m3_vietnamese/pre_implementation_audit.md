# Vietnamese M3 pre-implementation audit

Audit date: 2026-11-23 (Asia/Saigon)

## Repository and working state

- The monorepo contains `modules/m2`, `modules/m3`, and `modules/m4`; none of the original source roots had Git metadata, so no source commit history could be preserved.
- The requested work targets the existing `asa-m3` Stage 1 project. Its prior source, outputs, and source data have been retained.
- Baseline command `python -m pytest asa-m3/tests -q` passed: 30 tests.

## Existing M3 implementation and fixes

- Frozen XLS-R encoder plus a trainable 40-class CTC head, blank ID 0.
- M2/M4 shared CMU39 inventory loading and mapping validation.
- Actual-phone annotation parsing for correct phones, substitutions, deletions, and additions; uncertain and unsupported labels reject the utterance.
- Provenance checks bind manifest rows to manual TextGrid, original audio, and archive hashes; training reparses the source annotation.
- M2 audio preprocessing implementation is used by M3; M4 export validates the supplied canonical M2 WAV identity and writes posteriors, decoded IDs, frame timing, and inventory metadata.
- CTC validity, frozen encoder, checkpoint provenance/resume, speaker-disjoint split safeguards, metrics, and M4 synthetic contract tests exist.
- Previous audit correctly did not train or report real evaluation because only HQTV was present. The old generic split remains unsuitable for the requested Vietnamese four-fold LOSO protocol.

## Dataset and annotation availability

- Present archive: `modules/m2/downloads/l2arctic/HQTV.zip` (SHA-256 is stored in the existing M3 manifest/audit artifacts).
- Archive inventory: 1,132 WAV members, 1,132 transcript members, 1,132 forced-alignment TextGrids, and 150 manual annotation TextGrids, matching the official corpus reference count for HQTV.
- Existing verified manifest: 113 eligible HQTV utterances and 3,497 actual-phone labels; 37 annotated utterances excluded (1,093 partial labels) by the existing parser. The official manual annotations, not the forced-alignment TextGrids, are the label source.
- M3 workspace currently contains 226 audio WAVs and a corresponding manual annotation subset, while the archive contains the source originals.
- PNV, THV, and TLV archives are absent. No speaker metadata for these individuals has been independently verified from local archives. Official corpus documentation lists the four Vietnamese identities and reports 1,132 WAVs/150 annotations each; local archive contents still require verification.
- Existing `modules/m2/data/processed/l2arctic_demo` and alignment outputs cover only three demo utterances (S001–S003), not the HQTV training manifest or the other speakers. The real held-out M4 integration cannot be established from demo artifacts.

## Environment and hardware

- Active interpreter: Python 3.14.4. Torch 2.11.0+cu128 is installed and CUDA is available.
- GPU: NVIDIA GeForce RTX 3050 Laptop, 4,096 MiB VRAM; around 3.5 GiB was free at audit time.
- Transformers and Hugging Face Hub were not importable in the active interpreter at audit time. Python 3.12 is installed but has no Torch. Free disk space was approximately 38.8 GB on D: and 38.0 GB on C:.
- XLS-R snapshot/revision, integrity, architecture configuration, parameter count, and real waveform load/forward pass have not yet been verified.

## Blockers before a valid primary experiment

1. Obtain authorized PNV, THV, and TLV archives (or authorized download URLs) and verify their corpus metadata and archive integrity.
2. Download the required XLS-R checkpoint and record exact revision plus loading/forward-pass evidence.
3. Implement/verify Vietnamese-only actual-phone manifest, validation splits, four-speaker LOSO folds, cache identity, and reproducible fold training.
4. Prepare canonical M2 16 kHz audio for all corpus samples and bind predictions to M2 manifests/hashes before real M4 integration.
5. Run the four held-out-speaker experiments before reporting PER or other held-out metrics.

No training or real held-out evaluation has been performed at this audit point.
