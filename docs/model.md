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
asa-m3 download-xlsr --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --output <external-model-directory>
asa-m3 validate-model --checkpoint <external-model-directory> --revision 1a640f32ac3e39899438a2931f9924c02f080a54
```

These commands download/validate the pretrained encoder only. They do not
produce the fine-tuned CTC head needed for inference. No trained head, model
URL, or release checkpoint is supplied by this repository. Set
`ASA_M3_CTC_CHECKPOINT` only to a separately validated artifact whose
training configuration and provenance match the M3 inventory and pinned
encoder.

## Montreal Forced Aligner

M2 uses Montreal Forced Aligner as an external Conda package. Its checked-in
alignment config verifies the 3.4.x family and records 3.4.3 as the verified
baseline. Install MFA through Conda, then install/download the matching English
acoustic model and set `ASA_MFA_ACOUSTIC_MODEL` to that installed model name or
path. The demo does not download an acoustic model automatically.

## Storage

Keep encoder snapshots, MFA models, CTC checkpoints, and caches outside Git.
Compose mounts models from paths configured in `.env`; no credentials or model
weights belong in the repository.
