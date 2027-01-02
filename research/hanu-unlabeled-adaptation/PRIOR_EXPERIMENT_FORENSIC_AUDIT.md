# Forensic audit of the December 2026 HANU experiment

Date: 2027-01-01. Evidence status: **REPRODUCED_FROM_REPO_ARTIFACTS** for recomputed numbers (raw scores are private and outside the repository); **DIRECTLY_VERIFIED** for statements about code; **INFERENCE** where marked.
Numbers: [experiment_summary.json](experiment_summary.json), [pseudo_label_summary.json](pseudo_label_summary.json). Code-level detail: [agent_reports/code_forensics.md](agent_reports/code_forensics.md).

## 1. Conclusion

- The reported numbers are arithmetically right. All 60 per-seed ROC-AUC values were reproduced twice, independently.
- C − L is **+0.0042** on eval_600 and **+0.0034** on GMU, with no PER gain. Treating the training run as the unit, neither interval excludes zero. On within-phone AUC the gain is +0.0052 on GMU, where **both** intervals exclude zero (seeds [.0021, .0083]), and +0.0041 on eval_600 (seeds [−.0011, .0094]).
- **The filtered pseudo-labels are mostly predictable from the text.** About 95% of them would be unchanged if labels were shuffled between speakers saying the same word. This is the strongest new finding.
- The experiment cannot show that HANU caused the gain. It is **exploratory**, and its four test sets are spent.

## 2. What was run

| Arm | Trained part | HANU labels |
|---|---|---|
| A | Error head only, labelled data | none |
| B | Everything except the CNN front end, from A | all phones, teacher label at 0.5 |
| C | As B | only phones where both teachers were ≤ 0.05 or both ≥ 0.50 |
| D | Error head only, from A | as C |
| L | As B | none |

Loss: BCE on human labels + CTC on human labels + 0.25 × BCE on pseudo-labels. Five epochs; about 366 optimiser steps per seed; 1.21 h of labelled speech per epoch.

Provenance:
- Run on ASA commit `c55e62e`. Pack and code hashes match the stored metadata.
- 7 of 15 units were reused from run 1, whose code differs in the epoch-selection part. The reuse is disclosed and legitimate.
- The backbone is a fine-tuned `wav2vec2-xlsr-53-espeak-cv-ft`. It is **not** the reference model `7c19bf8f41d929eb7cd7e239b76f71c751082ad6`, which names 12 linear-head checkpoints on frozen XLS-R 300M. The report title says XLS-R.

## 3. Recomputed results

Mean of 3 seeds (standard deviation over seeds in brackets).

| Set | Metric | A | B | C | D | L |
|---|---|---:|---:|---:|---:|---:|
| eval_600, 4 speakers | ROC-AUC | .8352 (.0049) | .8422 (.0018) | .8511 (.0017) | .8455 (.0036) | .8468 (.0032) |
| | within-phone AUC | .8161 | .8224 | .8337 | .8297 | .8296 |
| | PER % | 21.80 | 21.46 | 21.39 | 21.80 | **21.28** |
| GMU, 11 speakers | ROC-AUC | .8143 (.0074) | .8177 (.0058) | .8269 (.0061) | .8222 (.0046) | .8235 (.0059) |
| | within-phone AUC | .7199 | .7219 | .7391 | .7307 | .7339 |
| | PER % | 27.22 | 26.85 | 26.71 | 27.22 | 26.72 |
| L2-ARCTIC, 6 speakers | ROC-AUC | .8253 | .8342 | .8392 | .8351 | .8380 |
| EpaDB, 10 speakers | ROC-AUC | .9050 | .9173 | .9167 | .9164 | .9168 |

"Within-phone AUC" compares only phones of the same type, so a model gains nothing from knowing that /z/ is often wrong.

### C − L

| Set | Per seed (42 / 52 / 62) | Mean | 95% interval, speakers resampled, models fixed | 95% t interval, 3 seeds |
|---|---|---:|---|---|
| eval_600 | .0029 / .0064 / .0034 | +.0042 | [.0030, .0052] | **[−.0005, .0090]** |
| GMU | .0016 / .0038 / .0049 | +.0034 | [.0014, .0051] | **[−.0007, .0076]** |
| L2-ARCTIC | .0004 / .0024 / .0006 | +.0011 | [−.0016, .0036] | [−.0017, .0040] |
| EpaDB | .0008 / −.0014 / .0003 | −.0001 | [−.0012, .0010] | [−.0029, .0027] |

- Within-phone AUC, C − L: +0.0041 on eval_600, t interval [−.0011, .0094]; **+0.0052 on GMU, t interval [.0021, .0083]**, speaker interval [.0013, .0088] (red-team figure). This is the best evidence in favour of C. It is exploratory, like the rest.
- **Averaging the three L models matches C without HANU:** .8512 on eval_600 and .8275 on GMU, against .8511 and .8269 for a single C. It costs three times the inference. Averaged C is higher still (.8551 and .8307).
- PER, C − L on eval_600: **+0.114 points, worse**, speaker interval [0.037, 0.194]. The other sets show no difference.
- PR-AUC, C − L: +0.013 on eval_600, +0.005 on GMU, **−0.007** on EpaDB.
- Recall at a matched 5% false-rejection rate: +1.9 points on eval_600, +1.4 on GMU, none on EpaDB. At 10%, GMU shows −0.1. C did not lose recall, but the gain is fragile.
- With 4 speakers an exact sign test cannot go below p = 0.125, whatever the data.

**D equals L within noise** (L − D: +.0013 and +.0012 on the Vietnamese sets). D costs about a third of the training time. There is no head-only arm trained on labels alone, so D's gain over A may be just extra training. Update, 2027-01-02: [RC-1 part A](RC1_PART_A_RESULTS.md) ran that control on another encoder and found the same gain without HANU.

## 4. The pseudo-labels mostly restate the text

Test: predict each label from the **text alone**, using the other speakers' labels for the same word position. No audio is used.

| Labels | Text-only AUC, by phone | Text-only AUC, by word position |
|---|---:|---:|
| Filtered pseudo-labels (used by C and D) | 0.958 | **0.977** |
| Unfiltered pseudo-labels (used by B) | 0.784 | 0.831 |
| Human labels, eval_600 | 0.751 | 0.854 |
| Human labels, GMU | 0.761 | 0.830 |

- In 22 of 39 phones, at least 95% of the kept labels are one class. These phones hold 75% of the kept labels. **Every kept /z/, /ʒ/, /dʒ/ and /æ/ is labelled "error"**; kept /f/, /m/ and /aɪ/ are almost all "correct".
- Shuffling kept labels between speakers within the same word position would change only **5.3%** of them, against 29.6% for an unrestricted shuffle. The change is larger among "error" labels (about 14-15%) than "correct" ones (about 3%), so the error labels do hold some information about the recording.
- Which phones are kept is less predictable from the text (AUC 0.829, red-team figure).
- The kept-label rate per phone follows the non-Vietnamese labelled set (rank correlation 0.92) more closely than real Vietnamese errors (0.73). The teachers largely passed on what other learners get wrong.
- Cause: a fixed cut-off of 0.05 / 0.50 on calibrated probabilities. Phones with a high base error rate can only pass as errors, and the rest only as correct.

Fair reading:
- Selecting confident cases makes any label more predictable, so the filtered and human rows are not like for like. The unfiltered row is the closer comparison.
- The result does not prove that C learned only text habits. C's within-phone AUC also rose, by about the same amount in one-class and mixed phones. But that gain is then **hard to credit to the label content**; extra audio, extra loss weight or regularisation are equal candidates. INFERENCE

## 5. Why C − L and C − B are not clean

| Comparison | What else differs |
|---|---|
| C − L | C hears about 6 h more audio, carries about 30% more error-head loss, and sees the labelled batches in another order |
| C − B | The pseudo-loss is divided by the number of surviving labels, so each label weighs 5 times more in C than in B, and about 1.4 times a human label. The error share moves from 5.4% to 18.0% |
| Name of the method | The "uncertain" flag removed only 3.4% of phones that had passed the cut-offs. This is confidence thresholding by two teachers that share an encoder and training speakers |

Only 17.6% of phones were kept because the Dual-Path teacher's probability never exceeded 0.55 on HANU-Train. The planned error cut-off of 0.90 would have kept no errors. It was lowered to 0.50 on validation data without Vietnamese speakers; the final teachers reached 84.0% precision there on **119** phones. Precision on HANU is unknown.

## 6. Order of events (25 December 2026)

| Time | Event |
|---|---|
| 10:27 | Code committed. L exists as an optional arm |
| 15:25 | Run 1 scored on **all four** test sets |
| 15:26 | Epoch rule changed from lowest pseudo-label loss to last epoch; L switched on |
| 19:54 | Run 2 scored |
| 20:01 | First commit containing the run 2 design, together with its results |

Times of day are file times; the order is supported by hashes and Git. The change was sensible (run 1's rule left B identical to A) and the report discloses it. It was still made after seeing test results.

| Claim | Status |
|---|---|
| C beats A | Exploratory; similar in both runs |
| C beats B, run 1 | **Invalid**: B was A |
| C beats B, run 2; C beats L | Exploratory |
| HANU helps HANU learners | **Not supported**: no human labels |

## 7. The evaluation sets

- **Shared sentences.** 96% of eval_600 utterances, 92% of L2-ARCTIC and 99% of EpaDB use a sentence that is in the labelled training set. GMU shares none, but has 4 sentences and 44 utterances.
- **Text-only baseline.** A table built from the other three Vietnamese speakers' labels for the same sentences scores 0.854 on eval_600, level with C at 0.850 (both as speaker means). It is not a fair contest: the table saw Vietnamese labels and C did not. When the table must work on different sentences (GMU), it drops to 0.752 and C stays at 0.828. So the models do hear errors, but eval_600 cannot show it well. Source: `research/analysis/speaker_level_and_text_baseline.json`; the 0.854 was recomputed here.
- **The 5% false-rejection target does not hold per person.** With the cut-off set at 5% on eval_600, C rejects 8.9% of correct phones on GMU on average, and **from 2.8% to 21.5% depending on the speaker**. Means for the other arms: A 7.7%, B 5.9%, D 8.5%, L 8.4%. Each speaker has only 129-179 correct phones, so part of the spread is sampling noise (about 2.2 of the 5.4 points of SD).
- **Overlap between sets.** One speaker is in both eval_600 and the L2-ARCTIC test.
- **Leakage checks** covered speaker IDs and exact audio hashes: no violations. They cannot detect one person under two IDs, or edited copies.

## 8. Reproducibility

| Level | Rating |
|---|---|
| Tables from the stored scores | High |
| From the public repository alone | Low: scores, pack and checkpoints are private |
| Retraining | Medium to low: GPU results vary and skipped steps were not logged |

Missing: training logs, run 1 raw scores, a dated analysis plan, and the three starting checkpoints, which were not found on this machine.
