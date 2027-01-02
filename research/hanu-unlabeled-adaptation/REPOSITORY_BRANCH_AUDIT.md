# Repository and branch audit

Read-only audit of the already-fetched refs; no script from any branch was executed. Evidence status: **DIRECTLY_VERIFIED** (git objects or file hashes read), **INFERENCE** (follows from code read, not run), **UNVERIFIED**.

| Short name | Full SHA | Role |
|---|---|---|
| `d19b8d3` | `d19b8d35baeb4e15ef6c834b3124543d5b50f2fe` | research branch `fix/m2-m3-m4-contract-integrity` |
| `d5c3f02` | `d5c3f022186438d6194e3575b2b367b77de44470` | `origin/feat/hanu-full-finetune` |
| `c55e62e` | `c55e62edf6b75b54e6296fca9676131a233d8b03` | code pin of the HANU experiment |
| `7c19bf8` | `7c19bf8f41d929eb7cd7e239b76f71c751082ad6` | reference model commit |

## 1. Main findings

1. The research branch already contains every branch except `origin/feat/hanu-full-finetune`, two local-only branches, and `origin/main` (unrelated history). DIRECTLY_VERIFIED
2. `feat/hanu-full-finetune` is **not** a descendant of the research branch. It is one commit on `c55e62e` and adds only `experiments/hanu-full-ft/` (49 files). DIRECTLY_VERIFIED
3. From `c55e62e` to `d19b8d3`, no M3/M4 scoring, calibration-fitting or metric formula changed. Scores can change if audio is **re-aligned**, because the M2 default MFA beams changed (section 4). INFERENCE from the full source diff
4. The published HANU run is well hashed, but 7 of its 15 units came from an earlier code version that is not on the branch (section 5). DIRECTLY_VERIFIED
5. The branch is not enough to rebuild the data pack: the full split file, source data and checkpoints are absent. DIRECTLY_VERIFIED

## 2. Ref inventory

Machine-readable version with full SHAs, subjects, merge bases and dispositions: `branch_inventory.json` (48 refs: 25 local branches, 22 remote branches, and the `origin/HEAD` alias). Where a branch exists both locally and on origin, the SHAs are equal; there are no mismatches. DIRECTLY_VERIFIED

"Ahead / behind" and "changed paths" are relative to `d19b8d3`. Zero changed paths means the ref is an ancestor.

| Branch | SHA | Last commit | Where | Ahead / behind | Changed paths | Relevance |
|---|---|---|---|---|---|---|
| `asa-full` | `137aebc` | 2026-12-28 | local = origin | 0 / 25 | 0 | partly relevant |
| `asa-platform-monorepo` | `adfbdad` | 2026-11-29 | local = origin | 0 / 176 | 0 | relevant (historical) |
| `codex/demo-cli` | `b5d27bf` | 2026-12-08 | local = origin | 0 / 167 | 0 | not relevant |
| `codex/espeak-arpabet-map` | `b0146dc` | 2026-12-08 | local only | 0 / 170 | 0 | partly relevant |
| `codex/m2-audio-quality-qc` | `0890aef` | 2026-12-06 | local only | 2 / 176 | 9 | partly relevant, NOT merged |
| `codex/m3-colab-training` | `53e6463` | 2026-12-07 | local = origin | 0 / 164 | 0 | relevant (historical) |
| `codex/m3-diagnosis` | `d77cf3f` | 2026-12-08 | local = origin | 0 / 168 | 0 | relevant (historical) |
| `codex/mfa-env` | `0023e60` | 2026-12-08 | local = origin | 0 / 167 | 0 | partly relevant |
| `codex/paper1-per-diagnosis` | `ae46c48` | 2026-12-07 | local only | 0 / 174 | 0 | relevant (historical) |
| `codex/paper1-text-checker` | `70c2e1e` | 2026-12-06 | local only | 1 / 176 | 21 | not relevant |
| `codex/small-fixes` | `53eef42` | 2026-12-08 | local only | 0 / 172 | 0 | not relevant |
| `demo` | `aff2fe5` | 2026-12-09 | local = origin | 0 / 148 | 0 | relevant (historical) |
| `feat/multi-dataset-m3-m4` | `6863c05` | 2026-12-10 | local = origin | 0 / 123 | 0 | relevant |
| `feat/multi-dataset-v2-buckeye` | `fb312e2` | 2026-12-10 | local = origin | 0 / 119 | 0 | relevant |
| `feat/paper1-step1-baseline-freeze` | `32304b6` | 2026-12-24 | local = origin | 0 / 91 | 0 | relevant |
| `feat/paper2-xai-v2` | `4770179` | 2026-12-26 | local = origin | 0 / 80 | 0 | partly relevant |
| `feat/paper2-xai-v4-controls` | `374233d` | 2026-12-27 | local = origin | 0 / 73 | 0 | partly relevant |
| `feat/v3-encoder-finetune-and-insertion` | `c55e62e` | 2026-12-16 | local = origin | 0 / 92 | 0 | relevant |
| `feat/xai-faithfulness-audit` | `dfc58af` | 2026-12-25 | local = origin | 0 / 87 | 0 | partly relevant |
| `feat/xai-faithfulness-v2` | `51f96bf` | 2026-12-28 | local = origin | 0 / 52 | 0 | partly relevant |
| `feat/xai-faithfulness-v2-autonomous` | `e515119` | 2026-12-28 | local = origin | 0 / 40 | 0 | partly relevant |
| `fix/calibration-temperature-and-m3-health` | `d57c627` | 2027-01-01 | local = origin | 0 / 5 | 0 | relevant |
| `fix/m2-m3-m4-contract-integrity` | `d19b8d3` | 2027-01-01 | local = origin | 0 / 0 | 0 | relevant |
| `research/asa-unified-pronunciation-assessment` | `fabe81a` | 2026-12-31 | local = origin | 0 / 10 | 0 | relevant |
| `review-fixes` | `2ee6053` | 2026-12-10 | local = origin | 0 / 130 | 0 | relevant |
| `origin/HEAD` | `2fb8ed5` | 2026-11-22 | origin only | 3 / 179 | 1026 | alias |
| `origin/feat/hanu-full-finetune` | `d5c3f02` | 2026-12-25 | origin only | 1 / 92 | 49 | relevant |
| `origin/main` | `2fb8ed5` | 2026-11-22 | origin only | 3 / 179 | 1026 | not relevant as a base |
`origin/main` and the research branch have different root commits (`abc3803` and `7a388e8`) and no merge base. Counts against `main` are therefore whole-history counts. `main` holds 103 files of the early standalone M2 package. DIRECTLY_VERIFIED

## 3. Branches that touch the speech pipeline

Basis: commit messages and source diffstats for the merged branches; code read in full or in large part for the last two sections (`c55e62e..d19b8d3` source diff, experiment code). "Safe base" is a judgement (INFERENCE).

| Branch | Main code differences | Provenance recorded in the repo | Safe base? |
|---|---|---|---|
| `asa-platform-monorepo` | First M2/M3/M4 monorepo | `SOURCE_COPY_MANIFEST.json` | No, superseded |
| `codex/m3-colab-training`, `codex/m3-diagnosis`, `codex/paper1-per-diagnosis` | Colab training, selectable XLS-R hidden layer, error diagnosis | LOSO run evidence in docs | No: predate the CTC-collapse fix `9baf915` |
| `demo` | Nested 4x3 M4 LOSO evaluation, demo wiring | LOSO protocol docs | No: predates metric fix `8a61050` |
| `review-fixes` | `9baf915` LayerNorm before the CTC head and blank bias; `29855b9` fails unreachable FRR caps; `8a61050` corrects AURC and insertion precision; `96248e2` scopes calibration; includes `7c19bf8` | 12 pinned checkpoint hashes, LOSO rerun report | No, superseded |
| `feat/multi-dataset-m3-m4` | Dataset adapters, phone maps, speaker splits, multi-dataset head training, `disjoint_calibration.py` | Split files and reports | No, superseded |
| `feat/multi-dataset-v2-buckeye` | Buckeye, sample weights, L2-SP anchoring, calibration profiles | v2 report and leakage audit | No, superseded |
| `feat/v3-encoder-finetune-and-insertion` (`c55e62e`) | `raw_training.py` (XLS-R fine-tuning), `single_encoder.py` (DirectMDHead), temperature scaling, insertion scorer, 6-speaker benchmark | Pinned model hashes, tier-2 report | Only for exact reproduction of the HANU run |
| `feat/paper1-step1-baseline-freeze` | No module change; frozen statistics and OP2 fallback rule | Result JSON with confidence intervals | No, superseded |
| `asa-full`, `feat/paper2-*`, `feat/xai-*` | Explanation audits under `scripts/`; no module change | Run manifests and reports | No, superseded |
| `research/asa-unified-pronunciation-assessment` | Research documents only | `research/` | No, superseded |
| `fix/calibration-temperature-and-m3-health` | Temperature joins the calibration scope | Unit tests | No, superseded |
| `codex/m2-audio-quality-qc` (local only, unmerged) | Clipping, bandwidth and SNR measures in M2 `audio/validation.py` and a CLI command | Unit tests only | No: 176 commits behind. Possible donor for HANU audio QC |
| `feat/hanu-full-finetune` | Experiment folder only | Section 5 | No as a base; yes as a code source |

## 4. Ancestry and scoring differences

Linear order: `7c19bf8` -> 40 commits -> `c55e62e` -> 92 commits -> `d19b8d3`; and `c55e62e` -> 1 commit -> `d5c3f02`. The merge base of `d5c3f02` and `d19b8d3` is exactly `c55e62e`. DIRECTLY_VERIFIED

`7c19bf8` itself changes configuration, documentation and pinned hashes; it contains no weights. `raw_training.py` and `single_encoder.py` do not exist at that commit. DIRECTLY_VERIFIED

### Changes that matter when rescoring at `d19b8d3`

| File and symbol | Change | Effect on the HANU experiment |
|---|---|---|
| `modules/m2/src/asa_m2/config.py`, `MFAConfig.beam` / `retry_beam` | Default `None` (MFA's own 10/40) becomes 100/400 | **Can change scores**, but only when alignment is rerun: phone boundaries select the frames pooled by DirectMDHead and M4. The stored pack has frozen boundaries. `modules/m2/configs/mfa_default_beam.yaml` restores 10/40 |
| `modules/m4/src/asa_m4/schemas/m3_input.py`, `M3Evidence` | New field `scores_integrity_verified` inserted **before** `warnings` | `ft_teacher.py::evidence` passes `warnings` by position. At HEAD that list lands in the integrity field: M3 warnings vanish and the field gets a wrong type. No effect on numeric scores found; fix with a keyword argument before reuse |
| `modules/m4/src/asa_m4/calibration/scope.py`, `check_calibration_scope` | Compares posterior temperature | Scoped artifacts without a recorded temperature are refused for scores at T other than 1. This is a refusal, not a changed score. Experiment teachers are unscoped and fitted in memory |
| `modules/m4/src/asa_m4/schemas/calibration.py`, `CalibrationArtifact.from_dict` | Strict validation on load | Malformed artifacts are refused instead of defaulted. Artifacts built in memory skip this |
| `modules/m4/src/asa_m4/adapters/m3_adapter.py`, `load_m3`; `modules/m3/src/asa_m3/export.py`, `export_m4` | NPZ digest and class-order checks; safe file replacement | Can refuse files; posterior values unchanged |
| `modules/m4/src/asa_m4/pipeline.py`, `load_calibration` | Refuses phone models outside the inventory | Refusal only |
| `modules/m4/src/asa_m4/evaluation/loso_runner.py` | Refuses T other than 1 in the pinned LOSO protocol | Refusal only. `_calibration_settings` and `OPERATING_POINTS`, used by the experiment, are unchanged |
| `scripts/multidataset/eval_l2arctic_6spk.py` | Records temperature in provenance and calibration metadata | Metadata only |

Byte-identical at both commits (DIRECTLY_VERIFIED): `raw_training.py`, `single_encoder.py`, `ctc.py`, `metrics.py`, `timing.py`, `inventory.py` in M3; `calibrator.py`, `threshold_optimizer.py`, `posterior_processor.py`, `sequence_aligner.py`, `evaluator.py`, `config.py` in M4; `ablate_single_encoder.py`, `run_m4_benchmarks.py`, `tier2_metrics.py`, `build_eval600.py`, `eval_paper1_annotations.py`, `textgrid_to_archives.py` in `scripts/multidataset`.

So with fixed audio, alignments and checkpoints, the same scores are expected at both commits. INFERENCE: no rescoring was run.

## 5. Provenance of `experiments/hanu-full-ft`

Paths are relative to `experiments/hanu-full-ft/code/` on `d5c3f02`.

### ASA functions used

| File | ASA dependency |
|---|---|
| `07-hanu-full-ft/ft_model.py` | `asa_m3.raw_training`, `ctc.greedy_decode`, `metrics.align_counts`, `single_encoder.DirectMDHead` and `bce_loss`, `timing.frame_intervals`, `cli.inventory`; `ablate_single_encoder` |
| `07-hanu-full-ft/ft_teacher.py` | `run_m4_benchmarks`, `process_scores`, `fit_calibration`, `_calibration_settings`, M2/M3 schemas. Its CTC teacher copies the `7c19bf8` design (layer 18, LayerNorm, linear head) and is trained afresh; no `7c19bf8` weights are used |
| `07-hanu-full-ft/pack_for_colab.py` | `ablate_single_encoder`, `eval_l2arctic_6spk`, `run_m4_benchmarks`, `build_eval600`, `load_m2` |
| `07-hanu-full-ft/evaluate_full_ft_local.py` | M4 `calibrator`, `best_risk_threshold`, `OPERATING_POINTS`, `CalibrationArtifact`; `tier2_metrics`. It replaces two calibrator internals with vectorised versions; the file says a test checks they agree (test not run here) |
| `07-hanu-full-ft/run_post_colab.py`, `build_notebook.py`, `fullft_common.py`, `07-hanu-adaptation/hanu_common.py` | No direct ASA import; hold the pin, the schemas or the orchestration |

### Commit pin and hashes

| Check | Status |
|---|---|
| Full `c55e62e` SHA in `fullft_common.py` and `hanu_common.py`; the notebook clones the repository and checks out that SHA | Present |
| `ft_run.py` compares the pack's recorded commit with the constant | Present, but it compares two constants |
| Check that the ASA folder really is at `c55e62e` and unmodified | **Absent**. Local scripts trust `ASA_DIR`; an existing Colab clone with edits would not be detected |
| SHA-256 of pack, code archive, XLS-R weights, three starting checkpoints, each WAV | Present |
| SHA-256 of the downloaded result zip in `run_post_colab.py` | No check found |
| Python packages | `transformers` pinned; `soundfile`, `pyarrow`, `scipy`, `PyYAML` not pinned; `torch` taken from Colab |

Recomputed for this audit: the branch's `ft_*.py` and `fullft_common.py` give code hash `31dd2c6a...`, equal to `run_meta.code_sha256` of run 2. The stored pack hashes to `97e03de6...`, equal to `run_meta.pack_sha256`. The stored code archive has the same file contents as the branch. DIRECTLY_VERIFIED

**Mixed code versions.** Run 2 lists 7 reused units (A for all seeds, C seed 42, D for all seeds) produced by run 1 with code hash `a1458e1a...`. That code is not on the branch. `ft_run.py::Run.finished` accepts both hashes on purpose, and the report discloses the reuse. The recorded hyperparameters of both runs are equal; the code differences are UNVERIFIED.

**Similar constant names.** `ZERO_VN` means epochs 12/13/15 (external Zero-VN model) in `hanu_common.py` but epochs 11/13/12 (6-speaker model) in `ft_model.py`. These are different models, not an error, but easy to confuse. The `ft_model.py` hashes match `docs/reports/paper1_tier2/ws1_l2arctic_6spk/zero_vn_6spk_checkpoints_sha256.json` on `d19b8d3`.

**Alignment tool.** `07-hanu-adaptation/prepare_hanu.py::run_m2` calls M2 from a separate platform checkout's environment, not from the pinned commit. The full fine-tune pack reads stored recording-level M2 JSON instead. Which M2 commit and beams produced that JSON is UNVERIFIED.

### Files missing from the branch

| Missing | Consequence |
|---|---|
| Full `splits.json` (the committed one is a summary without speaker assignment) | `pack_for_colab.py data` cannot run; the HANU split cannot be rebuilt from the branch. The README says so |
| HANU audio, transcripts, M2 JSON, six-speaker stage-1 split CSV, checkpoints, per-phone scores | No end-to-end rerun from the repository |
| `hanu_scoring.py`, `hanu_models.py`, `hanu_stages.py` | No effect on this experiment: no file on the branch imports them. They belong to the earlier adaptation pipeline |

### Comparison with the local copies

| Files | Result |
|---|---|
| All 16 files in `07-hanu-full-ft/` | Identical |
| 6 files in `07-hanu-adaptation/`: `evaluate_hanu_local.py`, `hanu_common.py`, `inventory_hanu.py`, `prepare_hanu.py`, `vietnamese_error_analysis.py`, `ws6_human_iaa.py` | Identical |
| `drive_manifest.json`, `verify_results.py` | Different: the branch has shorter, experiment-only versions |
| 13 local files in `07-hanu-adaptation/`, including `hanu_scoring.py`, `hanu_models.py`, `hanu_stages.py`, `select_annotation.py`, `build_annotation_package.py`, `test_hanu_eval.py` | Not on the branch |

`SOURCE_COPY_MANIFEST.json` and `SOURCE_PATCHES.md` describe the original copy of M2/M3/M4 into the monorepo. They are identical at `c55e62e` and `d19b8d3`, and say nothing about XLS-R fine-tuning or HANU. Not relevant to this experiment. DIRECTLY_VERIFIED

## 6. Recommended base

Use **`d19b8d3`** for new experiment tooling, on a new branch.

- It contains all merged pipeline work plus score-file integrity and calibration-temperature checks.
- The scoring core used by the experiment is byte-identical to `c55e62e`.
- A trial three-way merge of `d5c3f02` into it has no conflict, so the experiment folder can be brought in cleanly.

Conditions before relying on it:

1. Reproduce one existing HANU unit from the stored pack at both commits and compare per-phone scores.
2. Pass `warnings=` by keyword in `ft_teacher.py::evidence`.
3. Reuse the stored alignments, or set the MFA beams explicitly and record them.
4. Check the ASA commit and a clean working tree at run time, and write both into the run metadata.
5. Use one code hash for every configuration in a comparison.

Keep `c55e62e` in a separate read-only checkout for exact reproduction. Do not base new work on `d5c3f02` (lacks 92 later commits) or `origin/main` (unrelated history).

## 7. Not verified

- No training, inference, scoring or test was run.
- Contents of checkpoints were not inspected and their hashes were not recomputed.
- Merged branches were assessed from commit messages and diffstats, not line by line.
- Refs were not refetched, so remote state is as of the last fetch.
