# Code forensics: HANU full fine-tune experiment (arms A, B, C, D, L)

Date: 2027-01-01. Independent, read-only audit. Nothing was trained and none of the experiment's scripts were run.

**Evidence labels**
- **CODE**: read in the source.
- **STORED**: read from a stored result file.
- **RECOMPUTED**: computed in this audit from stored per-phone scores.
- **REPLAYED**: the batch planner (`epoch_plan`, `bucket_batches`) was re-implemented and run with the recorded seeds, utterance durations and teacher labels. No audio or model was involved. Python's `random` is deterministic, so step counts should be exact, but they were not checked against a training log (none is stored).

Paths are relative to `experiments/hanu-full-ft/` on `origin/feat/hanu-full-finetune`. `FM` = `ft_model.py`, `FR` = `ft_run.py`, `FT` = `ft_teacher.py`, `EV` = `evaluate_full_ft_local.py`, all in `code/07-hanu-full-ft/`. `ASA` = platform repository at `c55e62e`.

**Code identity.** Recomputing `code_hash()` gives `a1458e1a…` for the pre-run commit `cd171d3` (equal to `RUN1_CODE` and to run 1's metadata) and `31dd2c6a…` for the pushed code (equal to run 2's metadata). The code audited here is the code that ran. Confidence HIGH.

## 0. Bottom line

1. C − L is real arithmetic on correct ROC-AUC code, but it is **small, post hoc and not attributable to HANU**. On eval_600 it is +0.00424. With the 3 seeds as the unit, t95 is **[−0.0005, +0.0090]**; on GMU it is +0.00344, [−0.0007, +0.0076]. The published intervals hold the trained models fixed.
2. L and C match in initialisation, schedule, labelled exposure and, to within 1 step, step count. They differ in **audio (2×), BCE loss mass (about +30%), batch order and RNG**. Any of these could produce +0.004; no control separates them.
3. C − B is **not** the effect of filtering alone. Filtering also made each pseudo-label count 5× more and moved the error share from 5.4% to 18.0%.
4. The "uncertain" flag does almost nothing. It removed 3.4% of the phones that had already passed the two probability cut-offs.
5. No Vietnamese human label and no test audio entered training. I found no bug that invalidates the stored ROC-AUC values.

## 1. Arms, optimisation and matching

### 1.1 What each arm trains

| | A | B | C | D | L |
|---|---|---|---|---|---|
| Start | Zero-VN 6-spk encoder of the same seed + new head | A, same seed | A, same seed | A, same seed | A, same seed |
| Trainable | Head, 0.54 M | 311.81 M: all but the CNN and mask embedding | As B | Head, 0.54 M | As B |
| Loss | BCE, real | BCE real + CTC real + 0.25 × BCE pseudo (naive) | Same, filtered labels | BCE real + 0.25 × BCE filtered; **no CTC** | BCE real + CTC real |
| Optimiser | AdamW 1e-3, one utterance per step, 8 epochs, no schedule or clipping | AdamW, ~64 s real + ~64 s HANU per step, 5 epochs | As B | As B, head group only | As B, no HANU |
| Encoder mode | eval, cached features | train (dropout on) | train | eval, cached features | train |
| Steps, seeds 42/52/62 (REPLAYED) | ~1,300 per epoch | 367/366/365 | 367/366/365 | as C | **366/365/365** |
| Train time per seed (STORED) | 150 s | 1,171 s | 1,142 s | 337 s | 873 s |

Evidence: `FR.train_a`, `FR.train_ft` (L. 243–276); `FM.fit_mdd` (271–300), `make_trainable` (306–316), `finetune` (410–493). Confidence HIGH.

Shared settings for B, C, D, L (`FM.HP`, `param_groups`, `warmup_cosine`, `finetune`):
- Learning rates: top layer 2e-5, decay 0.92 per layer, CTC head 2e-5, MDD head 1e-4. Weight decay 0.01, none on biases and norms in the encoder. Betas (0.9, 0.98).
- 10% warm-up then cosine, stepped per optimiser step. Gradient clipping at 1.0 on the **joint** gradient.
- fp16 autocast with GradScaler on a T4, gradient checkpointing on, micro-batch 32 s (`PROFILE` in the notebook).
- SpecAugment off, LayerDrop 0 (`ctc_model`, 175–185). Head dropout 0.1. Encoder hidden and attention dropout come from the XLS-R config, which is not stored here; the sibling XLSR-53 config has 0.1 (MEDIUM).
- The MDD head reads layer 18, so BCE gradients reach layers 1–18 and the projection; only CTC trains layers 19–24.
- Positive class weight 6.73, computed on real labels (`positive_weight`) and **also applied to pseudo-labels**.

**Backbone name.** The student encoder derives from `facebook/wav2vec2-xlsr-53-espeak-cv-ft`; XLS-R 300M supplies only the config and the frozen teacher features. "Full fine-tune XLS-R" is a misnomer. HIGH.

### 1.2 Is L matched to C?

| Factor | Matched? | Detail |
|---|---|---|
| Initialisation, trainable set, LR, schedule, epochs, selection | Yes | Same code path; last epoch in run 2 |
| Labelled exposure | Yes | Every labelled utterance once per epoch: 1,313 utterances, 1.21 h |
| Optimiser steps | Within 1 | Table above |
| Labelled batch composition and order | **No** | `epoch_plan` shuffles HANU with the same `rng` before batching real data; L consumes no such draws. Differs from epoch 1 |
| Dropout RNG | **No** | Same torch seed, but C makes extra forward passes |
| Audio seen | **No** | C adds 6.07 h over 5 epochs |
| BCE loss mass per step | **No** | Real ≈ 1.74, C adds ≈ 0.53 (section 3): about 30% more BCE relative to CTC |
| Clipping | **No** | Same threshold, different gradient; clip rates were not logged |
| Skipped fp16 steps | Unknown | Not logged (bug 5) |
| Session | Partly | C seed 42 is from run 1; C 52/62 and all of L are from run 2. Recorded GPU and library versions are identical |

**Could an asymmetry alone give +0.004?** Yes, it cannot be excluded.
- *Extra MDD loss or extra audio.* C's shift from CTC towards BCE fits the observed pattern (ROC-AUC up, eval_600 PER worse by 0.11). There is no arm with reweighted BCE, non-Vietnamese audio or shuffled pseudo-labels. Plausible, untested: MEDIUM.
- *GPU nondeterminism.* Run 2 retrained C seeds 52 and 62. At the epoch run 1 had selected, validation ROC-AUC differs by 0.0002 and 0.0006 with identical data order. This is below 0.004, but it excludes batch-order noise and comes from two pairs on validation. HIGH for the values.
- *Batch order.* Never measured, because each seed also changes the encoder checkpoint and A.

## 2. Teacher, calibration, thresholds, leakage

| Decision | Audio seen | Labels seen | Evidence |
|---|---|---|---|
| Zero-VN 6-spk weights | labelled_train + native English (Buckeye) | Human phones | Leakage audit section 4 |
| Zero-VN epoch (11/13/12) | EpaDB dev | Human phones | ASA `docs/reports/paper1_tier2/README.md` L. 83 |
| Teacher training (2 teachers × 3 seeds) | labelled_train, frozen XLS-R layer 18 | Human | `FT.train_teachers` 179–207 |
| Teacher CTC epoch | labelled_val | Human (PER) | `FT.fit_ctc_head` 144–151 |
| Platt or isotonic calibration | labelled_train, 5-fold speaker-disjoint OOF scores | Human | `FT.train_teachers`, `calibrate` |
| `P_ERROR` 0.90 → 0.50 | labelled_val, after also viewing scores of 700 HANU train/cal segments | Human on labelled_val only | `fullft_common.py` L. 11–13; `pseudo_threshold.json` |
| Pseudo-labels | HANU train and cal | None | `FT.run_teacher` 210–259 |
| Run 1 epoch | HANU cal | **Filtered pseudo-labels** | `cd171d3:ft_model.py` L. 455–497 |
| Run 2 epoch | None (last) | None | `FM.finetune` L. 493 |

- **Vietnamese speakers.** None in labelled_train, labelled_val or teacher training. HANU-Train audio is Vietnamese but unlabelled. HIGH.
- **Test speakers.** None in training, by speaker ID and audio hash (`guard`; leakage audit: 0 violations). HANU-Test is never scored by the teacher. Voice identity was not checked, as the audit file says. HIGH for IDs and hashes.
- **OOF logic is sound**, with two mild flaws. Calibration maps are fitted on fold models (4/5 of the data) but applied to full-data models. All folds use labelled_val to choose the CTC epoch.
- **Threshold evidence is thin and optimistic.** 0.50 was chosen where labelled_val retained 86 phones (precision 0.860); 0.55 retained none. The Colab teachers that actually made the labels retained 119 phones at precision **0.840** (`val_check`). The same set chose the cut-off, and it contains no Vietnamese speaker. Precision on HANU is unknown.
- **`heard` is unused.** The Zero-VN decode is stored but does not enter the labels.

**The uncertainty flag is nearly redundant (RECOMPUTED, HANU-Train).** 56,178 phones met both cut-offs (≤ 0.05 or ≥ 0.50 for both teachers). The flag removed 1,890 of them (3.4%), leaving 54,288. The abstention band sits around an F1 threshold near 0.25, mostly between the two cut-offs. The method is two-teacher confidence thresholding; "uncertainty-filtered" overstates the role of uncertainty. HIGH.

**Kept errors are concentrated.** /Z/ is 27% and AH 11% of retained error labels.

### Prompt overlap

| Evaluation set | Distinct prompts also in labelled_* (audit file) | Utterances whose text is in labelled_train (RECOMPUTED) |
|---|---:|---:|
| eval_600 | 150/153 | 578/600 (96%) |
| L2-ARCTIC 6-spk | 249/304 | 827/900 (92%) |
| EpaDB test | 59/61 | 351/353 (99%) |
| GMU | 0/4 | 0/44 |

- The head receives the canonical phone and its acoustic context, so it can learn which positions in a known sentence tend to be wrong. Absolute ROC-AUC on the first three sets is not evidence for unseen text.
- All arms share this exposure, so it does not by itself explain C − L.
- 20 of the 153 eval_600 prompts (80 utterances) also occur as HANU-Train segments, which **only B, C and D** hear. Small and asymmetric; its effect was not measured.
- GMU is the only text-disjoint set, with 4 prompts and 44 utterances.

## 3. Pseudo-label loss normalisation

`FM.finetune.step` (432–450) divides the pseudo-BCE by the number of finite pseudo-labels **in the step**, then multiplies by 0.25. The pseudo term therefore keeps the same nominal weight however few labels survive.

| Quantity (REPLAYED; ranges over seeds) | B, naive | C, filtered | Ratio C/B |
|---|---:|---:|---:|
| HANU-Train phones labelled | 308,619 | 54,288 (17.6%) | 0.18 |
| Error share, whole pool | 5.4% | 18.0% | 3.3 |
| Pseudo-labels per step, median | 379–382 | 76–77 | 0.20 |
| Weight of one pseudo-label relative to one human label | 0.28 | **1.38–1.40** | **5.0** |
| Pseudo loss mass on "error" (0.25 × 6.73 × share) | 0.091–0.094 | 0.320–0.334 | 3.5 |
| Pseudo loss mass on "correct" | 0.236 | 0.200–0.203 | 0.85 |
| Distinct HANU utterances used | ~6,950 | ~6,110 | – |

For reference, real data has mass 0.87 on each class. "Loss mass" is label weight, not gradient size.

- In C a teacher label outweighs a human label, despite λ = 0.25. HIGH.
- B pushes the head towards "correct" (28% of its pseudo mass is on errors), C towards "error" (62%). This is a plausible reason for the HANU-Test flag rates at OP1 (B 38.0%, C 47.6%, L 45.5%).
- The utterance pools differ: B draws from 18,707 segments, C from the 14,574 with at least one kept label.

**Verdict.** C − B measures a bundle: label selection, 5× weight per label, class balance and a different utterance pool. It supports "this filtered recipe beat this naive recipe", not "filtering helps". HIGH.

## 4. Seeds and reuse

| Component | Across the 3 seeds |
|---|---|
| Zero-VN encoder, A head, batch order, dropout | Different, but tied to one number, so variance sources cannot be separated |
| Pseudo-labels | **Identical**: one file, averaged over all 3 teacher seeds (`FT.combine`) |
| Data pack, splits, labelled data, hyperparameters | Identical |

The seeds are independent only given one teacher ensemble and one split. "Same sign in 3 seeds" says nothing about variability in the pseudo-labels.

**Reused from run 1** (`run_meta.reused_run1`): A × 3, D × 3, C seed 42, and the teacher. Retrained in run 2: B × 3, C 52, C 62, L × 3.

- Reuse is legitimate. Training did not depend on the selection rule, and a unit was reused only if run 1 had picked epoch 5 (`FR.folder`). No selection bias results.
- D is comparable to C **as a recipe**: same start, batch plan, labels and epochs. It does not isolate "encoder versus head", because D has no CTC loss and trains on cached eval-mode features without encoder dropout.
- **No head-only, labelled-only arm exists.** D − A mixes HANU labels with 5 more epochs under a different optimiser regime, so the HANU effect for a frozen encoder is unidentified.

## 5. Evaluation code

| Step | Finding | Evidence |
|---|---|---|
| ROC-AUC | Raw logit, all labelled phones pooled over speakers, per seed, then averaged. Ties handled. **All 60 per-seed values reproduced to 5 decimals** | `EV.auc`; RECOMPUTED |
| Phone set | Identical across arms; the loader aborts on a mismatch | `EV.load` L. 202 |
| Calibration and ROC-AUC | Threshold-free; no calibration choice affects C − L ROC-AUC | `EV.evaluate_set` |
| PER | Greedy CTC against human perceived phones, silence stripped | `EV.per_counts` |
| PER exclusions | L2-ARCTIC 6-spk drops 233 of 900 utterances with an uncertain symbol. Their error rate is 15.1% against 14.1% in those kept, so absolute PER is slightly favourable | `pack_for_colab.real_sets`; RECOMPUTED |
| eval_600 references | Tokens marked `ERR` are deleted, so a phone decoded there counts as an insertion. Same for all arms | `real_sets` L. 111 |
| OP1 / OP2 | Max F1 / max recall with FRR ≤ 5% on the fitting set; separate fit per arm and seed | `EV.fit_op`, `decide` |
| Bootstrap | Same resampling weights for every arm and seed, so correctly paired. B = 1,000 | `EV.evaluate_set`, `tier2_metrics.bootstrap_weights` |
| Primary unit | Speakers for GMU; **utterances within speaker** for the other three sets | `EV.PRIMARY` |

**Does calibration touch test data?**
- eval_600: LOSO; the held-out speaker is asserted absent. The fitting speakers read largely the same sentences.
- GMU: fitted on human labels of all eval_600 speakers. Disjoint from GMU, but GMU operating points are then not independent of eval_600.
- L2-ARCTIC 6-spk: fitted on 6 other speakers, including Vietnamese speaker(s) also in eval_600 (`pack_for_colab.py` L. 113–114). One eval_600 speaker is also in the 6-spk test set, so these two sets are not independent.
- EpaDB test: fitted on EpaDB dev, which also chose the Zero-VN epoch. No test contact.

**What the intervals omit.** Every bootstrap conditions on the 3 trained models.

| C − L ROC-AUC | Mean | Bootstrap, utterances | Bootstrap, speakers | t95 over 3 seeds (RECOMPUTED) | Speakers with C > L |
|---|---:|---|---|---|---:|
| eval_600 | +0.00424 | [0.0035, 0.0050] | [0.0030, 0.0052] | **[−0.0005, 0.0090]** | 4/4 |
| GMU | +0.00344 | [0.0015, 0.0051] | [0.0014, 0.0052] | **[−0.0007, 0.0076]** | 9/11 |
| L2-ARCTIC 6-spk | +0.00114 | [0.0004, 0.0018] | [−0.0016, 0.0036] | [−0.0017, 0.0040] | 3/6 |
| EpaDB test | −0.00012 | [−0.0009, 0.0008] | [−0.0012, 0.0011] | [−0.0029, 0.0027] | 5/10 |

With n = 3 the t interval is wide and assumes normality; it shows weak evidence, not absence of an effect. By the same method C − B on eval_600 is +0.0089 [0.0061, 0.0117]. PR-AUC for C − L is +0.013 on eval_600 and **−0.0065** on EpaDB.

## 6. Chronology (2026-12-25, UTC+7)

| Time | Event | Source |
|---|---|---|
| 09:47–09:48 | Data pack and leakage audit written | mtime |
| 10:25 | `P_ERROR` set to 0.50; threshold file written | mtime |
| 10:27 | Commit `cd171d3`. **L is already defined, as optional**, and the report's limitations say C − L is needed to isolate HANU. Default run list: B, C, D | git |
| 15:08 | Run 1 packaged (A, B, C, D) | `run_meta.created` |
| 15:25 | Run 1 evaluation stored: **all four test sets, every metric** | mtime |
| 15:26 | Selection changed to last epoch; L added to the run list | mtime, diff |
| 15:28 | New code archive | mtime |
| 19:03 | Run 2 packaged | `run_meta.created` |
| 19:54–19:58 | Run 2 evaluated; `auc_by_seed.py` written | mtime |
| 20:01 | Commit `d5c3f02`: the first commit containing the run 2 design, **with** its results | git |

File times can be altered; hashes and git support the order. HIGH for the order.

**Why the rule changed.** Run 1 selected epochs on *filtered* pseudo-labels, and B chose epoch 0 in all seeds. B was therefore A, and C − B equalled C − A (+0.0161 on eval_600). The rule was unfair to B and the fix is sensible. The report discloses that it followed a look at test results.

| Headline claim | Class | Reason |
|---|---|---|
| C > A | Exploratory; closest to confirmatory | Planned before run 1 and similar in both runs (+0.0161, +0.0159). No locked analysis plan, no multiplicity control, and these test sets were used throughout earlier work. Does not isolate HANU |
| C > B, "filtering is necessary" | Run 1: **invalid**. Run 2: exploratory | Run 1 compared C with A. Run 2 was designed after seeing test results; confounded by weighting |
| C > L, "HANU helps, slightly" | Exploratory, post hoc | Control foreseen but run only after test results; not matched on audio or loss mass |
| C > D | Exploratory | Bundles encoder training, CTC and dropout |
| ~3/4 of the gain is from labelled training | Exploratory, descriptive | L − A also includes unfreezing and CTC |
| Any benefit on HANU learners | **Not supported** | HANU-Test has no human labels |

All four sets are now spent for a fresh confirmatory claim about these arms.

## 7. Defects, ranked

| # | Severity | Defect | Consequence |
|---|---|---|---|
| 1 | High (design) | L lacks matched audio and loss mass; no placebo arm | C − L cannot be attributed to HANU or to Vietnamese speech |
| 2 | High (design) | Per-step normalisation by surviving labels (`step`) | C − B is confounded; λ is not comparable across filters |
| 3 | High in run 1, fixed in run 2 | Epochs selected on filtered pseudo-labels | Run 1's C − B is void; `run1_cal_loss/` tables still show it with significance marks |
| 4 | Medium | Intervals ignore training variance; utterance bootstrap is primary on 3 sets | Stars overstate certainty: on L2-ARCTIC 6-spk, C − L and C − B lose theirs with speaker resampling |
| 5 | Medium, silent | `skipped` counts only non-finite **losses** (L. 481). GradScaler also skips steps with overflowed **gradients**, while the LR schedule still advances | Effective steps are unknown and may differ between L and C, most likely during warm-up |
| 6 | Medium | The uncertainty flag is almost inert (section 2) | The method's name misdescribes what was tested |
| 7 | Low, silent | The `done.json` key omits GPU, dtype, micro-batch and library versions (`FR.key`) | Units from different hardware could be mixed unnoticed. Recorded GPU, dtype and versions match here |
| 8 | Low | ECE is averaged over only the seeds that have probabilities (`seed_pooled`) | ECE cells are not comparable across arms; the report says so |
| 9 | Low | No deterministic CUDA settings | Reruns differ by up to ~0.0006 validation ROC-AUC in the two cases available |
| 10 | Low | A few steps contain no labelled phone (at most 1 per run; REPLAYED) | That step's real BCE is zero; negligible |

Not bugs, checked: sign of calibrated scores, train/eval mode switching, loss scaling across micro-batches, out-of-memory retry, CTC restricted to labelled data, fp16 checkpoint storage (same for B, C and L), pairing of arms.

## 8. Reproducibility

| Level | Rating | Reason |
|---|---|---|
| Tables from stored scores | **High** | ROC-AUC recomputed exactly; needs the private score files |
| From the repository alone | **Low** | Scores, labels, teacher outputs and data pack are not in git |
| Retraining | **Medium–low** | Code, pack, encoder hashes and versions are pinned; private Drive files are needed and training is not deterministic |

Missing artifacts:
- Training logs: step counts, skipped steps, gradient norms and clip rates.
- Run 1 per-epoch curves, scores and raw zip in the working copy; only aggregates and the selected epoch remain.
- Test-set scores at intermediate epochs, so the effect of the selection rule cannot be re-examined.
- The script that produced `pseudo_threshold.json`; only a description is stored.
- A dated analysis plan, and any commit of the run 2 design made before its results.

## 9. Comparison with the earlier audit

`HISTORICAL_RESULTS_AUDIT.md` was opened after the code, results and recomputations above, apart from a few final checks (rerun comparison, per-label weight ratio, uncertainty-flag count).

**Agreements.** The backbone is not XLS-R 300M or `7c19bf8`; C − L values, per-seed values and bootstrap intervals; L matches labels and schedule but not audio or compute; shared RNG changes labelled batches; C − B is confounded; 5.4% is a pre-filter teacher rate; thresholds are fitted per arm; the frozen-encoder HANU effect is unidentified; L ran only after run 1 results.

| Item in the earlier audit | This audit |
|---|---|
| L was added after run 1 test results (paraphrased) | True of **running** it. L was defined as an optional control, with its purpose stated, in the pre-run commit |
| The B result exists only in run 2 (paraphrased) | B was trained in run 1 too; its *last-epoch* result exists only in run 2 |
| Steps "roughly 340 or more", exact count not stored | 365–367 by replay; L and C differ by at most 1 |
| HANU exposure "≤ ~6.05 h" | 6.07 h, because each epoch's sample overshoots its budget by part of one segment. About 6,100 distinct segments in C |
| Precision 0.8605 on 86 phones | That was the local trial. The teachers that made the labels gave 0.840 on 119 phones |
| eval_600 text overlap over all utterances "not stored" | Computable: 578/600 against labelled_train |
| PR-AUC intervals for C − L without the bootstrap type | They differ from the report's primary interval on eval_600 ([0.0105, 0.0152]); the type should be stated |

**Omitted there.** Seed-level uncertainty (t95 includes 0 on both Vietnamese sets); one pseudo-label file shared by all seeds; a pseudo-label outweighing a human label by about 1.4× in C; the inert uncertainty flag; unlogged GradScaler skips; nondeterminism; HANU-only exposure to 20 eval_600 prompts. I found no error there that reverses a conclusion.

## 10. Minimum fixes before any new claim

1. Add controls with equal audio and equal pseudo loss mass: shuffled pseudo-labels, and non-Vietnamese unlabelled audio.
2. Normalise pseudo-loss by a fixed count, or match label weight and class balance between B and C.
3. Vary training seed, encoder checkpoint and teacher separately, with more seeds; report intervals covering seeds and speakers.
4. Log applied steps, clip rates and gradient norms.
5. Commit the plan first, and test on human-labelled, text-disjoint Vietnamese data not used so far.
