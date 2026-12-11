# Model and external asset policy

## Encoder

The verified M3 encoder is Hugging Face model
`facebook/wav2vec2-xls-r-300m`, pinned to revision
`1a640f32ac3e39899438a2931f9924c02f080a54`. The locally verified
`pytorch_model.bin` SHA-256 is
`d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0`.
The encoder has hidden size 1024; M3 freezes its encoder and uses a 40-class CTC
head (39 ARPABET phones plus blank ID 0).

The encoder may be downloaded into an external model directory using the
existing M3 CLI, which resolves the public model repository by ID and revision:

```powershell
asa-m3 download-model --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --output <external-model-directory>
asa-m3 validate-model --checkpoint <external-model-directory> --revision 1a640f32ac3e39899438a2931f9924c02f080a54
```

These commands download/validate the pretrained encoder only. They do not
produce the fine-tuned CTC head needed for inference. No trained head, model
URL, or release checkpoint is supplied by this repository. Set
`ASA_M3_CTC_CHECKPOINT` only to a separately validated artifact whose
training configuration and provenance match the M3 inventory and pinned
encoder.

For local checkpoint packages, use the staging and verification workflow in
[`m3_local_deployment.md`](m3_local_deployment.md). The runtime reads the
original training configuration from the checkpoint, then loads XLS-R from
`ASA_M3_XLSR_DIR` (or the existing `ASA_XLSR_MODEL_DIR`) without rewriting the
checkpoint config. A fold and seed must be selected explicitly.

## v3 fine-tuned encoder (experimental, not promoted)

The v3 experiments fine-tune the full raw-audio encoder from
`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, pinned to revision
`2c733782da5604684829819a5eb744c193fe9398` (`pytorch_model.bin` SHA-256
`04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551`), with a
40-class CMU-39 CTC head warm-started from the mapped eSpeak IPA rows. The
selected checkpoints' SHA-256 values are pinned in
`modules/m4/src/asa_m4/evaluation/loso_runner.py` (`V3_*`). No v3 checkpoint is
distributed or used by the default runtime; see
`docs/reports/m3_m4_v3_encoder_finetune_2026-12-11.md`.

## Montreal Forced Aligner

M2 uses Montreal Forced Aligner as an external Conda package. Its checked-in
alignment config verifies the 3.4.x family and records 3.4.3 as the verified
baseline. Install MFA through Conda, then install/download the matching English
acoustic model and set `ASA_MFA_ACOUSTIC_MODEL` to that installed model name or
path. The demo does not download an acoustic model automatically.

## Storage

Keep encoder snapshots, MFA models, CTC checkpoints, and caches under ignored
`local-models/` directories. Compose mounts the selected XLS-R snapshot and all
LOSO checkpoints from paths configured in `.env`; no credentials or model
weights belong in Git.
