# MFA setup

## M2 environment and command

Docker uses Conda env `asa-mfa` (Python 3.12, `montreal-forced-aligner=3.4.3`,
`conda-forge`) from root `environment-mfa.yml`; `asa-m2` remains the service env.
The adapter runs `mfa version`, then legacy `mfa align CORPUS DICTIONARY
ACOUSTIC_MODEL OUTPUT` with `--output_format long_textgrid --clean
--no_overwrite` by default. This MFA command is **chưa chạy** here.

Packaged `alignment.yaml` has `acoustic_model: null` and `dictionary: generated`.
M2 `prepare-corpus` writes that dictionary and passes its path to the adapter; it
does not need a downloaded MFA dictionary. The service passes
`ASA_MFA_ACOUSTIC_MODEL` to `asa-m2 align-mfa --mode legacy --acoustic-model`
(command **chưa chạy**). `english_us_arpa` is the suggested example, not a
configured default. `MFA_ROOT_DIR` is inherited by MFA unless
`alignment.mfa.mfa_root_dir` overrides it. Compose sets it to `/models/mfa` and
mounts `ASA_MFA_HOST_DIR` there.

## Local setup

These commands are **chưa chạy** because `conda` and `mfa` are absent from PATH:

```powershell
conda env create -f environment-mfa.yml
conda activate asa-mfa
$env:MFA_ROOT_DIR = "$PWD/.mfa"
$env:ASA_MFA_ACOUSTIC_MODEL = "english_us_arpa"
python scripts/check_mfa_env.py --download
python scripts/check_mfa_env.py
```

Without `--download`, the checker never downloads models (it may create
`MFA_ROOT_DIR` to test write access). With the flag, it probes network first and
then downloads missing MFA models; the generated dictionary is made per corpus.

## Docker Compose

These model setup and Compose commands are also **chưa chạy**:

```powershell
$env:MFA_ROOT_DIR = "$PWD/local-models/mfa"
$env:ASA_MFA_ACOUSTIC_MODEL = "english_us_arpa"
python scripts/check_mfa_env.py --download
```

Set the same values in repository `.env`, then start the stack:

```dotenv
ASA_MFA_ACOUSTIC_MODEL=english_us_arpa
ASA_MFA_HOST_DIR=./local-models/mfa
```

```powershell
docker compose up --build
```

## Common errors

- **`mfa` missing / wrong version:** activate or recreate `asa-mfa` from the YAML.
- **Model missing:** set a writable `MFA_ROOT_DIR`, then run the checker with
  `--download`; set `ASA_MFA_ACOUSTIC_MODEL` to that installed legacy model.
- **Docker cannot write the model store:** check host path `ASA_MFA_HOST_DIR`.
- **Dictionary missing:** default `generated` is written by `prepare-corpus`; for
  a named dictionary, install it into the MFA root or provide its file path.

The checker tests use a fake MFA subprocess; no real MFA install or model download
was run. Docker build was not run because the Docker daemon is unavailable.
