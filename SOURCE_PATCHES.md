# Changes applied to copied module files

The original M2, M3, and M4 directories were not edited.

| Copied path | Change | Reason |
| --- | --- | --- |
| `modules/m3/src/asa_m3/module_paths.py` | Added module-root resolution with `ASA_M2_ROOT` / `ASA_M4_ROOT` overrides and monorepo-relative defaults. | Make the copied M3 package work under `modules/m3` while retaining standalone-layout fallback. |
| `modules/m3/src/asa_m3/cli.py` | Resolve inventory resources through the module path helper. | Remove machine-specific sibling path assumptions. |
| `modules/m3/src/asa_m3/canonical_audio.py` | Resolve M2/M4 resources through the module path helper. | Keep canonical M2 processing intact in the monorepo. |
| `modules/m3/tests/test_stage1.py`, `modules/m3/tests/test_vietnamese_pipeline.py` | Use the copied module path helper in shared-inventory tests. | Ensure tests exercise the monorepo module copies. |
| `modules/m3/docs/**` | Normalize source-root references to monorepo-relative names and remove local absolute paths. | Public documentation must not depend on the originating Windows workspace. |
| `modules/m4/README.md`, `modules/m4/docs/**`, `modules/m4/configs/real_m2.yaml`, `modules/m4/tools/final_audit.py`, `modules/m4/src/asa_m4/cli.py` | Point documented M2 paths to `../m2`; clarify that a real MFA alignment audit remains pending. | Reflect the present monorepo layout without claiming a real M2/M4 alignment run. |
| `modules/m2/tests/unit/test_pipeline.py` | Replace an anonymized Unix home path in the redaction fixture with a generic temporary path. | Preserve the absolute-path redaction test while avoiding a false positive in the personal-path publication scan. |
| `modules/m2/.gitignore` | Re-include the three pure-tone example WAVs. | Keep the reviewed synthetic fixtures visible to the monorepo's explicit fixture allowlist. |
| `modules/m3/docs/**`, `modules/m3/tests/test_stage1.py`, `modules/m4/docs/data_contract.md`, `modules/m4/docs/final_report.md`, `modules/m4/src/asa_m4/cli.py` | Remove extra blank lines at end of file. | Keep the initial Git snapshot clean under `git diff --check`. |
| `modules/m3/src/asa_m3/{m2_audio,audio_dataset,canonical_audio,feature_cache,model_download}.py` | Import `sha256_file` from `asa_m3.artifacts` instead of five local copies. | Remove duplicated file hashing; same digest. |
| `modules/m3/pyproject.toml`, `modules/m3/src/asa_m3/{ctc,metrics,migration,timing,evaluation,feature_cache,audio}.py`, `modules/m3/tests/test_stage1.py` | Add a ruff configuration that keeps the compact source layout; explicit `zip(strict=...)`, module-level `torch` import in `evaluation.py`, exception chaining in the CPU fallback, import order. | Lint gate for M3. `strict=True` only where both sequences are built one-to-one or are required to match; `ctc.py` pairs a list with its own tail and stays `strict=False`. |
| `modules/m2/scripts/import_l2arctic_samples.py`, `modules/m2/tests/unit/test_textgrid.py` | Import order; byte literal instead of `.encode("utf-8")`. | Clear the two existing ruff findings. |

No model architecture, CTC inventory, annotation semantics, or research
experiment definition was changed.
