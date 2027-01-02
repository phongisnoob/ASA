# Run card RC-1: does a teacher hear anything in HANU that the text does not already say?

Status: **part A approved and run on 2027-01-02** ([results](RC1_PART_A_RESULTS.md)). **Part B approved and run on 2027-01-02; outcome: CLOSE** ([results](RC1_PART_B_RESULTS.md)). Date: 2027-01-01, revised the same day after the red-team review. Evidence status: **INFERENCE** (a plan).

A small, local, head-only diagnostic. Its main use is to **close** the pseudo-label route cheaply if the labels are empty. It cannot show that HANU helps learners.

## 1. Setup

| Item | Value |
|---|---|
| Hypothesis | The teacher's score for an individual HANU phone improves within-phone error detection more than the average score for that word position |
| Code | New branch from `d19b8d35baeb4e15ef6c834b3124543d5b50f2fe`. The December training code is **not** in that commit; copy only the head, loss and metric functions from `d5c3f022186438d6194e3575b2b367b77de44470` |
| Encoder | `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, revision `2c733782da5604684829819a5eb744c193fe9398`, frozen, layer 18. Public and already on this machine. It is not the fine-tuned December encoder, so H0 is **not** December arm A |
| Head | `DirectMDHead`, about 0.54 M parameters |
| Labelled data | December `labelled_train` (35 speakers, 1.21 h, no Vietnamese). Validation: `labelled_val` (5 speakers) |
| HANU data | December HANU-Train (110 speakers, 13.75 h of segments), stored alignments, same preprocessing |
| Soft target | Stored DirectMD teacher probability (`p_directmd`), present for all 308,619 HANU-Train phones |
| Loss | Mean weighted BCE on human labels + 0.25 × mean weighted BCE on HANU targets, each averaged over the phones in the step. The same positive weight, computed on `labelled_train`, applies to both. No CTC loss |
| Stage 1 | AdamW, learning rate 1e-3, weight decay 0.01, one utterance per step, 8 epochs |
| Stage 2 | AdamW, learning rate 1e-4, weight decay 0.01, 10% warm-up then cosine, clip norm 1.0, 5 epochs, last epoch kept |
| Sampling | Each stage 2 step: about 64 s labelled + 64 s HANU. HANU redrawn each epoch, equal weight per speaker, then per text |
| Seeds | 101 to 110 for training; 2027 for target shuffles. **Separate random generators** for labelled order, HANU order and initialisation, so that arms really are paired |
| Hardware | Local RTX 3050, 4 GB. **No cloud** |
| Budget | Estimate, not measured: under 1 h to extract features, a few minutes per head, one evening in total. Time one unit first; stop if the projection exceeds 8 h |
| Artifacts | Configurations, logs (with applied and skipped steps), heads and phone scores in an ignored local folder. Only aggregate JSON and a report may enter the repository |
| Governance | Local only. Part B also needs gate G1 |

Check first that the copied metric code reproduces a stored December AUC.

## 2. Part A: no HANU audio (gate G0)

| Arm | Description |
|---|---|
| H0 | Stage 1 only |
| HL | H0 + stage 2 on labelled data only |
| HL-layer | HL with the layer chosen on `labelled_val` from {12, 15, 18, 21} |
| HL-centre | HL with the speaker mean removed, the mean taken from that speaker's other utterances |
| HL-ensemble | Average of three HL heads. No training |

## 3. Part B: HANU audio, local (gate G1)

Each arm is HL plus the HANU loss, with identical HANU phones and order. Only the targets differ.

| Arm | HANU target | What it keeps |
|---|---|---|
| HT | Error rate of that phone in `labelled_train` | HANU audio and extra training; no teacher |
| HS-shuffle | `p_directmd`, shuffled between speakers within word position | Also the teacher's average for each word position |
| HS-own | `p_directmd`, shuffled within speaker and phone | The speaker's overall level for each phone |
| HS | `p_directmd` | Everything |

| Contrast | Reads as |
|---|---|
| **HS − HS-shuffle (primary)** | Information about the individual recording, **including** speaker level and channel |
| HS − HS-own | The part that is not just the speaker's level |
| HS − HL | Total effect of adding HANU |
| HT − HL | Effect of extra audio and regularisation without a teacher |

December's filtered hard labels are left out: about 95% of them survive the shuffle, so that pair would be nearly equal by construction.

**Limits.** The teacher uses a different encoder from the student, so a gain may be ordinary distillation that any unlabelled speech would give. A pass does not show that HANU is special. There is one encoder, and only 4 test speakers on eval_600.

## 4. Analysis

- Primary metric: within-phone ROC-AUC on eval_600. GMU is the second set.
- Secondary: pooled ROC-AUC, PR-AUC, recall at 5% false rejection, false-rejection rate per speaker, Brier score.
- Selection: fixed epochs. Only HL-layer chooses anything, on `labelled_val`.
- Test sets are scored once, after all arms finish. Results are **exploratory**, because these sets have been used before.
- Intervals: 95% paired t over seeds, and speaker bootstrap.

## 5. Decision rule (written before the run)

Apply in this order to **HS − HS-shuffle** and **HS − HL** on eval_600. 0.005 is the smallest gain judged worth pursuing, slightly above December's C − L.

| Order | Result | Action |
|---|---|---|
| 1 | Either contrast has a seed interval entirely below 0.005 | **CLOSE** the pseudo-label route: too small to matter |
| 2 | Both contrasts have seed **and** speaker intervals above zero, GMU has the same sign, and recall at 5% false rejection does not fall | **PASS**: worth a confirmatory test once labels exist (G2) |
| 3 | Anything else | **INCONCLUSIVE**: the route stays shut, and is not extended on these test sets |

Expected behaviour, simulated for the seed intervals only, treating the contrasts as independent, with 10 seeds and a seed SD of 0.003 (December: about 0.002):

| True effect in both contrasts | CLOSE | PASS at most |
|---|---:|---:|
| 0 | 100% | 0% |
| 0.002 | 96% | 2% |
| 0.004 | 29% | 69% |
| 0.006 | 0% | 100% |

Part A measured a seed SD nearer 0.005, so 10 seeds are too few; see [the results](RC1_PART_A_RESULTS.md), section 4, before approving part B.

The speaker interval and the GMU and recall conditions make PASS less likely than shown.

## 6. Stop conditions

Non-finite loss in any arm; HL below H0 by more than 0.01 on `labelled_val`; projected time over 8 h; any need to upload data.

## 7. Approval needed from the user

1. G0: may part A run?
2. G1: does the data agreement cover training models locally on HANU?

## 8. Part A: authorisation and details fixed before training

On 2027-01-02 the user approved **part A only**, on this machine, labelled data only, no HANU audio. Part B is not approved. Fixed before any head was trained:

- **No new branch.** The script stays in this uncommitted folder, to leave the working tree and branch alone. Its SHA-256 is stored with the results instead of a commit.
- Head class, batching and audio loading are imported from the current tree. The training loop is rewritten from `d5c3f02`.
- HL-layer: one layer for all seeds, with the highest mean within-phone AUC of HL on `labelled_val`.
- HL-centre: the mean is taken over phones, inside the same data set.
- HL-ensemble: mean logit of seeds *i*, *i*+1, *i*+2 (cyclic). These averages overlap, so they get no seed interval.
- Brier score: logits are corrected for the positive weight first.
- Part A has no pass or fail rule. All contrasts are exploratory.

## 9. Part B: authorisation and details fixed before training

On 2027-01-02 the user approved part B on this machine and confirmed that training with HANU is permitted (gate G1). The agreement itself was not seen. Fixed before any part B head was trained:

- **20 seeds, 101 to 120**, in place of 10, because of the spread seen in part A. This follows from part A test scores, not from any part B result.
- Every arm, **HL included**, restarts from the same H0 head and is trained again with separate random streams for labelled order, HANU order, and dropout on each. Part A's HL is not reused.
- HANU sampling: draw a speaker, then one of that speaker's texts, then an unused segment, until the epoch has as many seconds as the labelled data.
- Word position = word + index of the phone in the word + phone. One fixed shuffle (seed 2027) serves all training seeds. A label may return to its own row.
- HT uses the error rate of each phone in `labelled_train`.
- "GMU has the same sign" means both contrasts have a mean above zero on GMU within-phone AUC. "Recall does not fall" means both contrasts have a mean of zero or more on eval_600.
- The decision uses only HS − HS-shuffle and HS − HL, exactly as in section 5. Everything else is descriptive.
