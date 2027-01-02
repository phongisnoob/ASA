# Experiment protocol (pre-analysis plan)

Date: 2027-01-01. Evidence status: **INFERENCE** (a plan). Nothing here has been run. Commit this file before any run; record later changes with a date and reason.

## 1. Question

Does unlabelled HANU audio improve the detection of real pronunciation errors by Vietnamese learners, beyond (a) equal extra training on labelled data and (b) pseudo-labels that carry no audio information?

## 2. Systems

| ID | System | Status |
|---|---|---|
| B0 | Reference model `7c19bf8`: 12 checkpoints, each scored only on speakers it did not train on | Report only. Different backbone and training speakers, so never a paired control |
| B1 | December arm L (labelled-only, full) and a **new** head-only labelled control | Head-only control: RC-1 |
| B2 | December arm C | Not repeated. Its hard labels are dropped from RC-1, for the reason given there |
| B3 | Frozen encoder; layer choice; centring | RC-1, part A |
| B4, B5 | Continued SSL; adapter or LoRA version | Deferred (gate G3) |
| B6 | Consistency without hard labels | Deferred (gate G3) |
| B7 | Soft targets on the error head | One arm in RC-1 |

## 3. Data rules

- HANU split by speaker as in December (110 / 24 / 24). HANU-Test stays out of training, selection and teacher scoring. It is not "never seen": earlier models have been run on it.
- Exclude the 31 recordings listed by count in the [data audit](HANU_LOCAL_DATA_AUDIT.md).
- No Vietnamese human label in training, teachers or selection, unless a new split is declared first.
- Sample HANU with equal weight per speaker, then per text.
- Record code commit, clean working tree, pack hash, configuration, seeds and library versions for every run. Use one code version for all arms.

## 4. Tracks (never pooled)

| Track | Definition | Available now |
|---|---|---|
| A | New speakers, sentences seen in training | eval_600, L2-ARCTIC, EpaDB: exploratory only, already used |
| B | New speakers **and** new sentences | GMU only: 11 speakers, 4 sentences, already used. A confirmatory Track B needs new labelled data |

## 5. Metrics

- **Primary (confirmatory stage):** recall at a 5% false-rejection rate, averaged over speakers. The threshold is set on separate Vietnamese speakers and then frozen.
- **Primary (RC-1, exploratory):** within-phone ROC-AUC on eval_600. It removes the reward for knowing which phones are often wrong.
- **Secondary:** ROC-AUC, PR-AUC, PER, F1 (positive class = error), false-rejection rate per speaker (mean, worst), Brier score, recall by error type (substitution, deletion, final consonant), coverage.
- **Always shown:** the text-only baseline.
- State the unit each time: pooled phones, mean over speakers, or within phone.
- PER never selects a model.

## 6. Statistics

- One primary contrast per stage. All others are labelled exploratory; Holm correction within the secondary family.
- Same utterances and phones for every system.
- Report two uncertainties separately: over speakers (bootstrap) and over training runs (t interval on paired seed differences). A claim needs **both** to exclude zero.
- Report every planned seed, including failures.

Planning numbers, from the stored December scores (rough, since they come from 3 seeds and 11 speakers):

| Aim | Needed |
|---|---|
| Show that +0.004 AUC differs from **zero** between training runs (80% power, seed SD 0.0019) | 5 seeds |
| Apply RC-1's rule, which also tests against 0.005 | 10 seeds; error rates are in the run card |
| Estimate the mean false-rejection rate to ±2 points | about 26-31 speakers |
| The same to ±1 point | about 96-117 speakers |
| Show that a *typical person* stays under 5% | Not possible with a handful of calibration speakers: C ranged from 2.8% to 21.5% across 11 people |

More phones per speaker help little, because most of the variation is between people.

## 7. Selection and test access

- Choose epochs, layers and weights on labelled non-Vietnamese validation speakers, or fix them in advance.
- Test sets are scored once per run card, after all arms finish.
- eval_600, GMU, L2-ARCTIC and EpaDB can no longer support a confirmatory claim about HANU.

## 8. Gates

| Gate | Opens when | Allows |
|---|---|---|
| G0 | The user approves the run card | RC-1 part A (no HANU audio) |
| G1 | G0, and the user confirms that local model training fits the agreed purpose of the data | RC-1 part B (HANU audio, local only) |
| G2 | Provider and ethics documents; labelled Vietnamese set of at least 30 test speakers plus separate threshold speakers, partly double-annotated, with sentences absent from training | Any confirmatory claim |
| G3 | RC-1 ends in PASS **and** G2 is open | Full-encoder or SSL methods (B4-B6) |

## 9. Labelled set (parallel route, needs the phase 3 conditions)

- Many speakers with few utterances each. Separate threshold and test speakers.
- Choose test items at random, not by model uncertainty.
- Two annotators on a shared part, adjudication, and an "uncertain" label that is never turned into "correct".
- Fix the list of accepted variants before scoring.
- Record new sentences if Track B is to be claimed: 12 texts are not enough.
