# GitHub preparation report

## Prepared

- Created a source-only M2/M3/M4 monorepo with separate module dependency files.
- Initialized local Git after the publication audit passed, committed the
  reviewed snapshot as `7a388e8`, and pushed it to the user-approved
  `phongisnoob/ASA` branch `asa-platform-monorepo`. The existing `main` branch
  was left unchanged.
- The final source-copy manifest contains 237 module records: 233 files copied
  from the original projects and four monorepo packaging/integration additions.
  Of the copied files, 211 still match their original SHA-256 and 22 have
  documented path or integration adaptations. Twelve generated egg-info files
  from the initial copy were removed. See `SOURCE_COPY_MANIFEST.json` and
  `SOURCE_PATCHES.md`.
- Added the Gradio UI, internal adapters, JSON contract documentation, separate
  Dockerfiles, Compose health checks, test workflows, setup guidance, and model
  provenance notes. The Gradio 6 UI was launched and checked in Chromium; the
  configured-example path correctly reports that no permission-cleared bundle
  is configured. Screenshots are under `docs/screenshots/`.
- Exercised M4's real `asa-m4 analyze` CLI with its repository-provided
  synthetic contract fixture; it produced a validated M4 JSON file. This is a
  software-contract check only, not real speech inference.

## M3 research status

- Twelve LOSO training runs have been completed across four Vietnamese speakers. No checkpoint has been selected; PER remains high, and these results have not been validated for student assessment. The research limitations below still apply.

## Verification

- Publication audit: failed, 397 files scanned, 26 findings: 24 checkpoint
  files, one large model weight, and one absolute-path match in
  `docs/reports/paper1_m3_per_diagnosis_vi.md`. The four WAV/NPZ software
  fixtures remain the explicitly allowlisted synthetic assets.
- M2 full suite on Windows: 487 passed, 56 failed, 3 skipped. The failures are
  concentrated in POSIX executable, symlink permission, path serialization,
  and newline assumptions; the configured Ubuntu CI job has not run here. The
  supported-interface synthetic CLI integration test passed (3 tests), and the
  path-redaction regression test passed.
- M3 suite: 41 passed, 7 skipped because the excluded L2-ARCTIC archive,
  participant manifest, M2 outputs, and pretrained encoder are unavailable.
- M4 suite: 267 passed. Demo validation and service guard tests: 5 passed.
- Playwright browser smoke: passed in Chromium; it rendered the demo and checked
  the configured-example blocker without browser errors.
- `docker compose config --quiet` passed. Docker CLI and Compose are installed,
  but Docker Engine is unavailable in this desktop session, so images were not
  built.

## Not ready for public release

- The original M2/M3/M4 directories have no Git metadata; no commit histories
  existed to retain.
- M2 carries a placeholder module license; M3 and M4 have no license files.
  The top-level license makes no grant. The user-approved branch is public;
  resolve authorship and redistribution terms before merging or broader
  redistribution.
- The M3 XLS-R encoder identity is documented, but the required fine-tuned
  40-class CTC checkpoint is not selected or included.
- There is no permission-cleared real speech example bundle. The included M2
  pure-tone WAVs and M4 contract files are synthetic and are not suitable as
  pronunciation examples.
- Live inference was not validated because MFA and its acoustic model, the
  pinned XLS-R snapshot, a verified M3 CTC checkpoint, and all three module
  services are not configured. The browser check covers rendering and the
  missing-example state only.

## Exclusions

No original directory was moved or modified. No `.git` directories, L2-ARCTIC
archives or audio, full annotations, M3/M4 run outputs, feature caches, model
weights, checkpoints, `.env` files, tokens, or credentials were copied.
