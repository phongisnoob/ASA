# Reviewer 2 report: "Five Percent for Whom?" (planned study, judged as if executed as written)

Scope: read-only review at commit a7d2c83. Read in full: the seven protocol files, decision file, handoff and pilot_variance / design_simulation JSON. Read in part: literature matrix (top, S and N entries, some truncated), forensic audit (detector-quality rows), other JSON (summaries or first part). I did not read B16 or N10; the statements about their abstracts are taken from my brief. Web search was three queries and one page, so absence of a hit is weak evidence.

Own check: `labels.py` in this folder counts expert labels in speechocean762 (94,445 phones, 250 speakers). No audio, no model scores. It is exploratory, and it means the label distribution has now been inspected.

## Verdict
**NO-GO for locking H5 as written.** In my judgement most result scenarios end in rejection at a journal and none is better than borderline at a conference (section 12). The data and code can support a different, better-supported paper (section 13): per-learner false-alarm rates depend on whose label is used. That reframed study is worth a conditional go; the conditions are in section 14.

## 1. Importance
The motivation is good: a pooled 5% rate says nothing about one learner. The endpoint does not answer it. The primary test is whether subtracting a median changes recall, which is an engineering detail.
The 5% budget is also not justified for the main corpus. By expert majority only 5.4% of phones are wrong, and the median learner has 5 wrong phones against about 340 correct. At FPR 5% and recall 40%, precision is about 0.31. A learner exactly at budget receives about 17 false alarms and perhaps 2 true ones. A learner can be "protected" and still see mostly wrong feedback. FDR is only a secondary endpoint.

## 2. Gap
"Nobody set a multi-phone L2 MDD threshold for a per-new-learner target and reported the recall price" may be true, but it is narrow. A reader will ask whether it was missing because it was hard or because it follows directly: a stricter threshold on the same ROC loses recall. The authors say so themselves (RQ1: "mất mát là tất yếu").
B16's abstract reporting no experimental results, and N10's reporting CNN vs LSTM accuracy, make a collision unlikely. They do not verify the gap. Both must still be cited as abstract-only.

## 3. Distinctness
None in method, and the authors concede it: S01 Algorithm 2 (rule), L01 (speaker normalisation), A01 and N03 (speaker thresholds), N01 (per-participant FRR), S11 (count law). What remains is a measurement paper, which is judged on data quality, detectors and breadth. Those are the weak points here.

## 4. Datasets
- One corpus carries RQ1 and RQ2: Mandarin L1, 122 of 250 speakers aged 17 or under, about 20 short utterances each.
- Errors are concentrated: the 25 most error-prone speakers hold 58% of majority-wrong phones. Recall is computed on 175 speakers; among speakers with 3 or more errors in my raw count (188, before the M2 alignment loss) the median is 8. Per-learner recall is therefore very coarse (steps of 33 points at 3 errors).
- The recall estimand excludes the learners with few errors, for whom false alarms matter most.
- EpaDB is not usable now: official phone labels missing, licence contradictory, 54% of utterances dropped with rank correlation 0.79 with error rate. The protocol nevertheless ticks "three datasets: yes".
- D2 has 10 target speakers per corpus, on texts almost all seen in training (842/900 and 351/353).

## 5. Label compatibility
speechocean762 records acceptability (2 correct, 1 heavy accent, 0 wrong or missing). L2-ARCTIC records the phone perceived. "Correct phone", the denominator of the primary quantity, is a different set in each. Accented but accepted phones can sit in the denominator in one corpus and not the other. The detectors were trained on the second kind of label and are thresholded on the first.
In fairness, 88% of majority-wrong phones have at least three zeros, so the main label is mostly "wrong", not "accented". The plan's warning on this point is stronger than the data require. Insertions are not scored at all and this should be stated.

**The label problem is larger than the plan treats it.** Comparing each score column with the majority of the other four (ties dropped):

| Column | Mean per-learner FPR | Learners above 5% | Highest learner | Recall (learners with 3+ errors) |
|---|---|---|---|---|
| 0 | 2.2% | 2% | 12% | 57% |
| 1 | 9.3% | **96%** | 20% | 81% |
| 2 | 3.8% | 31% | 16% | 77% |
| 3 | 2.6% | 16% | 34% | 54% |
| 4 | 1.5% | 4% | 19% | 51% |

Scored as if they were detectors, the expert columns themselves range from 4% to 96% of learners over budget. For four of five columns the per-learner rate also rises with the learner's error rate (Spearman 0.50 to 0.77; 0.17 for column 1). So "some learners get more false alarms" need not be a property of the model. Caveat: a column may not be one fixed person, and the reference changes slightly by column.

## 6. Assumptions
- Exchangeability holds by design within one corpus and is known to fail across corpora (L1, device, text, label, recording length).
- "Protected" uses empirical FRR, so protection depends on recording length: about 4,300 correct phones per L2-ARCTIC speaker against 340. Truncation is planned but only descriptive, while the confirmatory p-value uses untruncated data. Longer recordings can hide failure, so the test and its control point in different directions.
- The median includes the learner's errors, so centring removes proficiency as well as channel. The sign is therefore not a finding about "normalisation" but about the score-proficiency correlation of this detector.
- The simulation is Gaussian with hand-set constants. The SE of 1.0 to 1.3 points is a planning assumption, not a measurement.

## 7. Primary endpoint
Weak. (a) It tests the least interesting of the three claims; the title promises cost and transfer. (b) The 3-point margin has no justification from learners or teachers. (c) Its value and even its sign change with the minimum-error cut-off (simulated +0.8 vs -0.2; -0.9 vs -3.3). (d) Mean recall over selected speakers is not a learner benefit. Better: the per-learner price curve and its dependence on the label, with precision or false alarms per utterance alongside.

## 8. Sample size
With the planned decision rule and a normal approximation, for one detector:

| SE | True effect | Equivalent | Significant (first Holm step) | Neither |
|---|---|---|---|---|
| 1.0 | 0 | 0.70 | 0.02 | 0.28 |
| 1.0 | 1 pt | 0.49 | 0.11 | 0.40 |
| 1.2 | 0 | 0.40 | 0.02 | 0.57 |
| 1.2 | 1 pt | 0.29 | 0.08 | 0.63 |
| 1.2 | 3 pt | 0.02 | 0.60 | 0.38 |
| 1.3 | 1 pt | 0.20 | 0.07 | 0.73 |

"Substantial" needs an observed effect of about 5 to 6 points; at a true effect of 3 points its chance is about 2%. With small effects, and two detectors that must agree, "inconclusive" is the most likely headline. RQ2 is adequate only for effects of about 3 points or more.

## 9. Cross-corpus experiment
Close to uninformative as designed. The primary analysis covers 20 (D1) and 10 (D2) L2-ARCTIC speakers. If the rule truly protects only 60%, power at the first Holm step is 24% and 17%. A failure cannot be attributed (L1, device, text, label, length all change). A non-failure proves nothing. Only a very large collapse is readable, and that would surprise nobody. It cannot support the word "Transfer" in the title.

## 10. Are conclusions bounded?
Mostly yes; this is the best part of the plan (no "guarantee for every learner", no "first", non-significance written as inconclusive). Exceptions: the title's "Transfer"; contribution 1's "many corpora" when only one is inferential; "two encoders" when both are wav2vec 2.0 large and differ also in training data.

## 11. Reproducibility
Good intentions: seeds, tests, planned lock, public primary corpus. Gaps: RQ1, RQ3 and data-loading code do not exist; D1 temperature is unrecorded; the pilot needs private score files; checkpoints must be released or third parties cannot reproduce anything; EpaDB licence. "Preregistered on used data" is honestly labelled but weak.

**Detector quality.** D1 is a frozen encoder with a head trained on three Vietnamese speakers; reported AUC on speechocean762 is 0.74 to 0.83 by label rule. D2 has not been run there. A price measured on a weak detector is mostly a statement about that detector. A published baseline that others can run (for example the CTC GOP family, A04/A05) is needed. An AUC stop at 0.65 is too lenient.

## 12. Decision by venue and result
| Result | Speech Communication / CSL | Interspeech | SLaTE |
|---|---|---|---|
| Centring helps by 3+ points | Major revision: known trick, one corpus | Borderline | Weak accept |
| Centring hurts | Major revision at best: expected from the design | Borderline, leaning reject | Weak accept if the masking of weak learners is shown |
| Inconclusive (most likely) | Reject | Reject | Borderline / major revision |
| Transfer fails | Adds little: cause unknown, does not rescue a reject | Borderline | Weak accept |
| Transfer not significant | Reject: no conclusion | Reject | Borderline, only if described as underpowered |

These are my judgements, not estimates from data.

## Three most serious weaknesses
1. **The label is treated as ground truth when it largely determines the measured quantity.** Expert columns alone span 4% to 96% of learners above budget; only sensitivity analyses address it.
2. **The headline test is minor and probably inconclusive.** RQ1 is true by construction, RQ2 is a known transform at marginal power, RQ3 is underpowered and confounded.
3. **Narrow evidence on weak detectors.** One corpus of Mandarin speakers, half minors, sparse errors, no strong public baseline, and a budget at which most alarms would be false.

## Abstract they could honestly publish (most likely result)
> Mispronunciation detectors are usually tuned to a pooled false-alarm rate, which says little about an individual learner. Using a published speaker-level calibration rule, we measured the recall lost when at most 20% of new learners, on average over calibrations, may exceed a 5% false-alarm rate. On 250 Mandarin-L1 speakers of speechocean762 and two wav2vec 2.0 detectors, the rule lowered mean recall by [X] and [Y] points, computed on 175 speakers with at least three labelled errors. Subtracting each learner's median score, which needs no labels, changed recall by [Z] points (95% interval [a, b]); the interval included both no effect and our 3-point margin, so we cannot say whether it helps. Thresholds moved to L2-ARCTIC gave no clear evidence of failure, but with 10 to 20 speakers only large failures were detectable. Results are relative to expert acceptability scores.

Would I read it? I would read the abstract and stop. [X], [Y], [Z], [a, b] are placeholders; no result exists.

## Contradictions between documents
1. **L2-ARCTIC `*`:** dataset matrix section 4.2 says the protocol masks `*`/`err`; the analysis plan section 6 says mask `err`, count `*` as wrong. The annotation protocol follows the plan.
2. **Stop on B16/N10:** draft section 9 stops if either did RQ2 *or* RQ3; risks section 4 requires a per-learner target *and* the recall price.
3. **Stop on AUC:** draft drops one detector below 0.65; risks abandons the direction only if both fall below. Compatible, but never stated together.
4. **Datasets:** draft section 8 marks three datasets as met; the dataset matrix says EpaDB must not be used until official labels arrive.
5. **Contribution 1 vs roles:** "many corpora" (draft section 1) vs RQ1 descriptive outside speechocean762 (section 4).
6. **RQ1 meaning:** decision section 3 = between-learner variation; draft = recall cost. Flagged in the decision file but both remain, and variation is now only secondary.
7. **Training:** decision section 7 asks for cross-trained detectors; draft forbids training. Section 8 supersedes only implicitly.
8. **Degrees of freedom:** the plan uses 249, though recall averages 175 speakers. Small numerically, but unjustified.
9. **Power row for EpaDB (43 speakers)** is computed although the corpus is currently ineligible.
10. B16 and N10 are recorded as metadata only; the abstract-level facts now known must be entered.

## Terms used inconsistently
- **FRR / FAR:** corpus-specific and reversed relative to speaker recognition. The plan explains this, then still writes "false alarm (FRR)" and "miss (FAR)", where FAR looks like "false alarm rate". Use FPR and FNR throughout.
- **False alarm / báo oan:** sometimes a model error, sometimes disagreement with a label. Use "flag on a phone labelled correct".
- **Recall:** pooled phones in the audit and early tables, speaker mean over learners with 3+ errors in the endpoint.
- **Coverage / độ phủ:** share of non-abstained phones, conformal coverage, coverage by L1 (C12), and interval coverage.
- **Protection:** share of test learners with empirical FRR at most 5%, a marginal probability, and a latent property. Name the three separately.

## 13. H5 against alternatives
| | H5 as written | H4: abstention, audio vs text | H6: label and rater audit of per-learner FPR |
|---|---|---|---|
| Novelty | Low | Low to moderate | Moderate; not verified by a full search |
| Without new data | Yes, needs D2 inference | Yes | Yes; the label part needs no model |
| Main risk | Inconclusive, "so what" | Predictable | Column identity unknown; overlap with annotator work |
| Negative result useful? | Barely | Barely | Yes: stable rates would validate current practice |

**H4** is not a rescue. The repository's own analysis says audio beating text is predictable, and adding text to audio changed AUGRC by about -0.0002 to -0.0001 on eval_600 (4 speakers). The project's own test shows that abstaining around a threshold on the same score is just a stricter threshold. speechocean762 has nearly unique sentences, so a text baseline is weak there. It also overlaps the group's own explainability reports.

**H6** asks: how much of the between-learner variation in measured false alarms survives a change of label definition or expert? It uses the one asset few phone-level corpora have (five independent scores), it attacks the strongest objection to H5, and my counts suggest a large effect. Nearest work found, absent from the literature matrix: Nijat, Wei, Hamdulla, "Perception Norm for Mispronunciation Detection", Applied Sciences 16(7):3311, 2026 (https://www.mdpi.com/2076-3417/16/7/3311). It studies annotator-specific labels for Uyghur children's Mandarin; in the part I could access (most of the text, via a summary) it reports no per-learner rates and does not use speechocean762. It reduces H6's novelty and must be read in full. H6 alone may be thin for a journal; with two detectors and the H5 price curve it is a coherent Interspeech or SLaTE paper.

## 14. Conclusion
**NO-GO for H5 as the headline study. Conditional go for a revised paper: per-learner false-alarm rates and their recall price as a function of the reference label.** H5's rule and price curve become the second result; centring becomes secondary; RQ3 becomes descriptive and leaves the title.

Conditions, each checkable before locking:
1. Primary estimand is the change in per-learner FPR, or in learners over budget, across label definitions and score columns at a fixed threshold, with a speaker bootstrap and code tested on synthetic data.
2. Determine whether score columns are fixed experts (corpus paper or authors). If not, write "score column", never "rater".
3. Add at least one published, publicly runnable GOP baseline; report AUC, precision and false alarms per utterance next to FPR.
4. Read the 2026 Perception Norm paper in full and search specifically for rater effects in speechocean762; stop if per-learner rates by rater are already published.
5. Fix contradictions 1 to 5 and move to FPR/FNR.
6. Remove EpaDB unless official labels and licence are resolved in writing.
7. Declare that expert labels were inspected in this audit, before the lock.

**Single most valuable change:** make the reference label the experimental factor instead of a sensitivity analysis.
