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

## M4

```powershell
py -3.12 -m venv .venv-m4
.\.venv-m4\Scripts\python.exe -m pip install -r modules/m4/requirements-ci.txt
.\.venv-m4\Scripts\python.exe -m pip install -e modules/m4 --no-deps
.\.venv-m4\Scripts\python.exe -m pytest modules/m4/tests -q
```

## Contract integration test

The integration test uses M4's explicitly synthetic contract fixture and runs
the supported `asa-m4 analyze` CLI. It checks software interoperability only;
it does not claim real speech inference or research performance.
