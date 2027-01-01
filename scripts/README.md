# Repository scripts

Run these from the repository root. Each one works as `python scripts/<name>.py`
or `python -m scripts.<name>`. Their tests are in `scripts/tests`
(see [docs/development.md](../docs/development.md)).

## `demo_cli.py`: one M2 → M3 → M4 run without Docker

Runs the same CLI chain as the Gradio demo on one WAV and script: `asa-m2
prepare-corpus`, `validate-corpus` and legacy `align-mfa`, then `asa-m3 predict`,
then `asa-m4 analyze`. It checks everything first and runs nothing if a check
fails:

| Check | What it needs |
| --- | --- |
| Script | `--script TEXT` or `--script-file PATH`, 1–2000 non-whitespace characters |
| WAV | `--audio`, readable by M2's `probe_audio`, at most 30 seconds |
| XLS-R | `--xlsr-dir` with the pinned revision's `model_manifest.json` and weights |
| M3 checkpoint | `--checkpoint`, a completed LOSO `best.pt`; `--expect-layer 18` also requires that hidden layer |
| MFA acoustic model | `--mfa-acoustic-model` (or `ASA_MFA_ACOUSTIC_MODEL`), installed in MFA |
| Commands | `mfa`, `asa-m2`, `asa-m3` and `asa-m4` on `PATH` |
| M3 runtime device | CUDA when available, else CPU |
| M4 calibration | optional `--calibration` artifact JSON; `asa-m4 inspect-calibration` must accept it. Whether it was fitted on this checkpoint is checked later, by `asa-m4 analyze` |
| JSON output | `--output` (default `demo_cli_result.json`); add `--overwrite` to replace it |

```powershell
python scripts/demo_cli.py `
  --audio .\recording.wav --script "Author of the danger trail, Philip Steels, etc." `
  --checkpoint .\local-models\m3-layer18\fold_1\seed_42\best.pt --expect-layer 18 `
  --xlsr-dir .\local-models\m3\models\xls-r-300m `
  --mfa-acoustic-model english_us_arpa
```

It prints the check table, per-phone evidence and stage timings in Vietnamese,
and writes the full M2/M3/M4 result to `--output`. Intermediate files go under
`.tmp/` and are deleted unless `--keep` is passed. When the WAV sits beside an
L2-ARCTIC manual annotation TextGrid, it also prints a one-utterance PER as a
wiring check; that is not an evaluation. Without `--calibration`, M4 decisions
are uncalibrated; a calibration artifact must match the checkpoint (see the
[README](../README.md#m4-calibration-and-loso-evaluation)).

Exit codes: `0` success, `2` a check failed (nothing was run), `1` a stage failed.
`ASA_M2_ROOT`, `ASA_M3_ROOT` and `ASA_M4_ROOT` point it at other module trees.

## `check_mfa_env.py`: MFA environment check

Checks the isolated MFA Conda environment described in
[docs/mfa_setup.md](../docs/mfa_setup.md): the `mfa` command and version, the
acoustic model (`--acoustic-model`, else `ASA_MFA_ACOUSTIC_MODEL`, else
`english_us_arpa`) and the dictionary (default `generated`, which matches M2's
`prepare-corpus` and needs no download). It downloads nothing unless
`--download` is passed and network access is confirmed. Exit code `0` when every
check passes, `1` otherwise.

## Other scripts

- `check_demo_browser.py`: browser smoke test of a running Gradio demo; see
  [apps/demo/README.md](../apps/demo/README.md).
- `audit_publication.py`: pre-publication scan of tracked files for model
  weights, audio archives, secrets and personal paths, with an allowlist for
  the synthetic fixtures.
- `colab/m3_colab_helpers.py`: helpers used by
  `notebooks/m3_finetune_colab.ipynb`; see
  [docs/m3_colab_runbook_vi.md](../docs/m3_colab_runbook_vi.md).
