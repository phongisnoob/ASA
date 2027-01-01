# Development environments and tests

Use one virtual environment per module. The M2 dependency list is pinned in its
own requirements files. M3 and M4 keep their own pinned CI environment files;
they are not merged into a common dependency set.

## M2

```powershell
py -3.12 -m venv .venv-m2
.\.venv-m2\Scripts\python.exe -m pip install -r modules/m2/requirements-dev.txt
.\.venv-m2\Scripts\python.exe -m pip install -e modules/m2 --no-deps
.\.venv-m2\Scripts\python.exe -m pytest modules/m2/tests -q
```

Install MFA separately using Conda per the official
[MFA installation guide](https://montreal-forced-aligner.readthedocs.io/en/stable/installation.html).
MFA-dependent tests are marked and may skip when the binary/model is absent.

## M3

```powershell
py -3.12 -m venv .venv-m3
.\.venv-m3\Scripts\python.exe -m pip install -r modules/m3/requirements-ci.txt
.\.venv-m3\Scripts\python.exe -m pip install -e modules/m3 --no-deps
$env:ASA_M2_ROOT = (Resolve-Path modules/m2).Path
$env:ASA_M4_ROOT = (Resolve-Path modules/m4).Path
.\.venv-m3\Scripts\python.exe -m pytest modules/m3/tests -q
```

M3's source config requires Python 3.12+, PyTorch, Transformers, NumPy, SciPy,
PyYAML, and SoundFile. The copied M3 CLI now defaults to the sibling monorepo
modules and accepts `ASA_M2_ROOT` / `ASA_M4_ROOT` overrides. Pretrained encoder
and fine-tuned CTC files remain external.

### Module root overrides

| Variable | Default | Honoured by |
| --- | --- | --- |
| `ASA_M2_ROOT` | `modules/m2` | M3 CLI, `scripts/demo_cli.py`, `tools/paper1_text` |
| `ASA_M3_ROOT` | `modules/m3` | `scripts/demo_cli.py` |
| `ASA_M4_ROOT` | `modules/m4` | M3 CLI, `scripts/demo_cli.py` |

Scripts and tools resolve these through `tools/module_roots.py`; the M3 package
keeps its own copy in `asa_m3.module_paths` so it stays installable on its own.
An installed `asa_m2` / `asa_m3` package is used as is unless the matching
override is set.

## M4

```powershell
py -3.12 -m venv .venv-m4
.\.venv-m4\Scripts\python.exe -m pip install -r modules/m4/requirements-ci.txt
.\.venv-m4\Scripts\python.exe -m pip install -e modules/m4 --no-deps
.\.venv-m4\Scripts\python.exe -m pytest modules/m4/tests -q
```

## Repository scripts, tools, services and demo

These suites live outside the module packages. Run them from the repository root.

| Suite | Environment | Command |
| --- | --- | --- |
| `scripts/tests` (`demo_cli`, `check_mfa_env`), `tools/tests` | M3 CI environment plus editable M2/M3/M4 | `python -m pytest scripts/tests tools/tests -q` |
| `tools/paper1_text/tests` | `tools/paper1_text/requirements.txt` + M2 | `python -m pytest tools/paper1_text/tests -q` |
| `tests/unit/test_demo_ui_formatters.py`, `tests/integration/test_demo_validation.py` | `apps/demo/requirements-dev.txt` | `python -m pytest tests/unit/test_demo_ui_formatters.py tests/integration/test_demo_validation.py -q` |
| `tests/integration/test_m3_artifact_readers.py`, `test_oov_phone_identity.py` | `apps/demo/requirements-dev.txt` plus editable M2/M3/M4 (`--no-deps`) | `python -m pytest tests/integration/test_m3_artifact_readers.py tests/integration/test_oov_phone_identity.py -q` |
| `tests/integration/test_service_guards.py`, `test_workspace_cleanup.py` | `apps/services/requirements-dev.txt` | `python -m pytest tests/integration/test_service_guards.py tests/integration/test_workspace_cleanup.py -q` |
| `tests/integration/test_compose_exposure.py`, `test_compose_m2_config.py` | pytest and the Docker CLI (no engine) | `python -m pytest tests/integration/test_compose_exposure.py tests/integration/test_compose_m2_config.py -q` |
| `tests/unit/test_m3_colab_helpers.py` | M3 CI environment plus editable M2/M3/M4 | `python -m pytest tests/unit/test_m3_colab_helpers.py -q` |

```powershell
py -3.12 -m venv .venv-scripts
.\.venv-scripts\Scripts\python.exe -m pip install -r modules/m3/requirements-ci.txt
.\.venv-scripts\Scripts\python.exe -m pip install -e modules/m2 -e modules/m4 -e modules/m3 --no-deps
.\.venv-scripts\Scripts\python.exe -m pytest scripts/tests tools/tests -q
```

`.github/workflows/ci.yml` runs every suite above in its own job.

## Lint and type checks

M2 and M4 configure ruff and mypy in their `pyproject.toml`; M3 has its own
`[tool.ruff]` that keeps its compact copied-source layout. `apps/`, `scripts/`,
`tools/` and `tests/` use the root `ruff.toml` and `mypy.ini`. ruff picks the
nearest configuration for each file, so one command from the root covers all of
them. The `lint-and-types` CI job runs exactly these:

```powershell
ruff check .
cd modules/m2 ; mypy src ; cd ../m4 ; mypy src ; cd ../..
mypy
```

## Contract integration test

The integration test uses M4's explicitly synthetic contract fixture and runs
the supported `asa-m4 analyze` CLI. It checks software interoperability only;
it does not claim real speech inference or research performance.
