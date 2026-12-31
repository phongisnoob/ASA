# Construct-validity audit of the corpora (Phase 2.5)

Evidence tags: [P] primary source, [R] repo artefact, [C] recomputed here from label files, [S] secondary, [A] assumption or judgement, [U] unresolved.
Scripts: scripts/{so_load,so_an,l2,x,y}.py; outputs so_an.txt, l2.txt, y.txt. No model run, no HANU audio, label or output opened.
"FRR" = share of label-correct phones that are flagged (false-positive rate for errors).

## 1. speechocean762

### 1.1 What the experts did (paper full text, arXiv 2104.01378v2; corpus README; OpenSLR 101)
- Rubric [P]: paper Table 1: 2 "pronounced correctly", 1 "pronounced with a heavy accent", 0 "incorrect or missed". README words 1 as "pronunciation is right but has a heavy accent". So 1 is not a mispronunciation in the README.
- Experts saw everything [P, sec. 3.2-3.3, Fig. 4]: they read the transcript, saw candidate canonical sequences, picked the closest to what they heard, and voted on one sequence. Then each scored it.
- Scoring was independent, but conditional on a jointly voted canonical sequence [P]. "Independent" without this qualifier is incomplete.
- **An unselected phone defaults to 2** [P, Fig. 4]. "Correct" means "nobody marked it"; "judged correct" and "not marked" cannot be separated. This anchors toward "correct" and can inflate agreement on correct phones.
- The software warned raters whose word and phone scores looked inconsistent [P]. Phone scores are not independent of word scores.
- The canonical sequence follows the production: 141 of 666 word types with >=5 tokens carry more than one canonical form (THEM DH-EH-M 68 / DH-AH-M 48; FOR F-AO 278 / F-AO-R 40) [C]. Some deviations (r-lessness, vowel choice) are therefore accepted before scoring.
- No realised phone is recorded except inserted phones. **Diagnosis cannot be evaluated here** [P].
- Released phone score = mean of the five; all 94,445 reproduce within rounding [C]. README: other levels use "average or median".
- The paper reports no inter-rater agreement [P].

### 1.2 What a majority "wrong" is made of [C]
| | All phones | Scoreable (matched to M2) |
|---|---|---|
| Phones | 94,445 | 88,250 |
| Majority <2 | 5,090 | 4,543 |
| - majority 0 | 4,489 (88%) | 4,002 (88%) |
| - mixed 0/1 | 506 | 454 |
| - majority 1 | 95 | 87 |
| Majority 2 | 89,355 | 83,707 |

- The protocol sentence that the majority label "includes heavy accent, not only misreading" is true but overstated: 12% of its errors.
- Grade 1 is rater-specific: used on 1.2 / 6.3 / 2.5 / 0.4 / 0.2% of phones by columns 1-5. Two columns almost never use it. It is not a shared category. The <1.5 mean rule imports it.
- 1,198 of 4,002 scoreable majority-0 phones (30%) are in words where every phone is 0; 2,245 (56%) in words with more than half 0. Many "errors" are misread, skipped or unintelligible words, not phone-level errors.
- Errors are concentrated: 10 speakers hold 35% of majority-0 phones.

### 1.3 Agreement [C]
| Cut | Fleiss kappa (speaker bootstrap 95%) | Observed | Agreement on error | Agreement on correct |
|---|---|---|---|---|
| <2 vs 2 | .476 (.418-.516) | .923 | .518 | .958 |
| 0 vs higher | .604 (.552-.635) | .957 | .627 | .977 |

**The 5% budget is at or below the label-noise floor.**
- 13.8% of scoreable majority-correct phones have at least one dissenting expert (7.5% ignoring column 2); 6.5% have at least one vote of 0.
- 249 of 250 speakers have more than 5% of their "correct" phones disputed; 127 have more than 5% with a 0 vote.
- Each expert scored as a detector against the other four (correct = at least 3 of 4 give 2):

| Column | FRR | Speakers above 5% | Recall |
|---|---|---|---|
| 1 | 2.0% | 6 | .76 |
| 2 | 9.2% | **241** | .88 |
| 3 | 3.6% | 77 (31%) | .88 |
| 4 | 2.3% | 41 | .80 |
| 5 | 1.3% | 10 | .72 |

Two of five human experts would fail "at most 20% of learners above 5%". This table must be in the paper: it is the human reference for the budget.

### 1.4 Is a column one person?
Consistent with fixed raters, not proven. The paper and README never state it [P].
- Utterance-wise permutation of columns: variance of column rates 8.4e-4 against a null maximum of 3.2e-6 [C].
- Column 2 has 59.9% of lone dissents (train 59.6, test 60.2); it is the strictest column for 221 of 250 speakers.
- Column-specific phone profiles match across the official split: r .91/.97/.93/.86/.91 on the diagonal. In five blocks of 50 speakers the right column was identified 24 of 25 times.
- Drift: column 2's lone share runs from .35 to .79 by speaker-ID block; column 4 rises to .28 in the last block. This tracks speaker level as well as any rater change, so occasional substitution cannot be excluded.
- Use "score column 1-5". Do not write "expert 1-5".

### 1.5 Which label should be primary? [C]
| Error definition (scoreable phones) | Errors | Speakers >=3 | >=5 | Child / adult at >=3 |
|---|---|---|---|---|
| Majority <2 (current) | 4,543 | 175 | 118 | 89 / 86 |
| **Majority 0** | 4,002 | **132** | **95** | 59 / 73 |
| Majority 0, no whole-word failures | 2,804 | 130 | 94 | |
| >=4 zeros | 3,041 | 74 | 57 | 21 / 53 |
| Majority 0 among columns 1,3,4,5 (>=3 of 4) | 3,321 | 94 | | |

- Majority 0 is the better construct for anything called "mispronunciation". Cost: 43 fewer speakers (-25%), so RQ2 power must be recomputed.
- FRR stays well defined with three classes by the median score: 2 = correct; 0 = error; 1 = **neither**, masked and counted. The middle class is only 541 phones (0.6%; per speaker median 0.5%, max 4.2%), so masking hardly matters. The correct denominator is unchanged (min 160, median 344).
- Consequence: FRR and thresholds are identical under both error definitions. Only recall changes.

### 1.6 Phones lost in alignment [C]
- 6,195 lost (6.6%): 5,497 mismatched, 698 in 39 unaligned utterances (30 speakers).
- They are vowels, mainly dictionary-variant conflicts: lost AA 34%, AH 31%, UH 30%, UW 16%, AO 12%, against consonants mostly at or under 4%. Largest pair AH (corpus) / AA (M2): 1,302.
- Related to error: lost 6.3% of majority-correct, 10.8% of majority-0. Phone-stratified odds ratio 1.7. Speaker-level Spearman .27-.29.
- So the evaluated phone set is not the corpus phone set. Fix: align on the corpus's own canonical sequence (what its authors do [P, sec. 4.2]), or report results by phone class and restrict claims to matched phones.

### 1.7 Population and split
- 104 speakers are aged <=12, 74 <=9, 18 are 13-17, 128 are adults [C]. "Half children" is right; the children are mostly young.
- Mean majority-0 rate: <=12 2.3%, 13-17 0.7%, adults 6.7%; medians are about 1% everywhere [C]. The high-error tail is adult. Age and error level are confounded, and speakers were selected for age and proficiency [P], so this is not a population sample.
- Split random by speaker, 125/125 [P]; children 58/64, mean majority-0 rate 4.9 / 4.0% [C]. Suitable for a clean calibrate-on-train, test-on-test check. Pooling all 250 in leave-one-out departs from the official split and is acceptable only if stated. The repo has already used both halves.
- One L1, scripted reading, phones held in a quiet room. "L2 learners" must read "Mandarin-L1 readers, half of them children".

### 1.8 Terminology that follows
Use: "expert-judged phone correctness", "flags on phones the expert majority left at 2". Avoid: "MDD", "diagnosis", "true errors", "acceptability" for majority 0.

## 2. L2-ARCTIC v5.0
- Rules [P, README]: unchanged forced-alignment label = correct; `CPL,PPL,s`; `CPL,sil,d`; `sil,PPL,a`. `err` = perceived phone "hard to judge"; `*` = "deviation" from standard American English (example `AH,AO*,s`). Both sit on phones the annotator already called errors. **"Correct" is again a default (label left untouched).**
- Annotators [P]: three applied-linguistics PhD students for v1 (10 speakers, 1,499 utterances). v2-v4 annotators are not named; v4 "changed most of the err tags" [P]. Consistency by script plus correction; no agreement figure. Which annotator did which speaker is not released, so speaker and annotator may be confounded [U].
- **New: a human FRR exists.** PEDBench (arXiv 2610.20830, Table 1) reports for its trained re-annotators on 100 random L2-ARCTIC utterances: **FRR 8.38%**, FAR 49.24%, precision 44.63, recall 40.10, F1 42.25 [P]. The Phase 2 notes said no disagreement rate on correct phones was available. That is wrong. A human pass is above the 5% budget on average.
- Counts [C]: 3,599 utterances, 101,633 correct, 12,368 clean substitutions, 3,420 deletions, 1,472 `*`, 258 `err`.

| Rule | Effect |
|---|---|
| all as errors | speaker error 6.8-26.5% |
| `err` masked, `*` wrong (protocol) | nearly the same (6.8-26.5%) |
| both masked | 5.2-25.7%; falls most for SVBI 16.4 to 10.5, ASI 17.9 to 12.4 |
| drop sentence | loses 76% of ERMS, 68% ABA, 67% ASI, 66% SVBI; ERMS keeps 993 correct phones of 4,102 |

Masking or counting as wrong leaves the correct phones, and so **FRR, unchanged**. Only sentence dropping alters FRR. `*` use is speaker-specific (ASI 303, SVBI 318, ERMS 233; eight speakers <=6), which looks like annotator style.
- 100 sentences are common; 50 per speaker are chosen for L1 difficulty [P]. Speakers of different L1s take different tests.
- Prompt overlap by sentence ID (upper bound, before the repo dropped training sentences) [C]: D1 fold 4 2,259 of 2,999 for the 20 non-Vietnamese speakers (25-47 unseen each); D2 1,500 of 1,500 for its 10 eligible speakers, **none unseen**. Repo count after training exclusions: 842/900 [R].

### Is RQ3 construct-valid?
Not as a test of whether "the promise transfers".

| | Source: speechocean762 | Target: L2-ARCTIC |
|---|---|---|
| Label-correct | majority of 5 left the phone at 2 | one annotator left the aligned phone unchanged |
| Reference | canonical voted to fit the production | fixed aligner dictionary |
| Heavy accent | grade 1, mostly outvoted into "correct" | often an error (`*` or substitution) |
| Median error rate | about 1% | about 12% |
| Meaning of FRR | flags the panel would not support | flags one transcriber did not mark |

1. A change in the exceedance count may come only from the label definition.
2. Both detectors were **trained on L2-ARCTIC** speakers, sentences, microphones and annotation style. The target is the detector's home domain and the calibration corpus is the foreign one. A pass could reflect home advantage; it is not evidence of external transfer.
3. L1, age, device, text and recording length also change.
RQ3 can support only: "a threshold set on corpus A gave this count on corpus B". Descriptive, no transfer claim, no cause.

## 3. EpaDB: ineligible now
- Provenance: the local clone's origin is `github.com/donggangj/EpaDB` [R], a third-party upload (last push 2021-09-02), not the authors' repository. `github.com/JazminVidal/epadb` returned 404 today, and so did the Drive link in the authors' code README, without login [P]. That README says "If you are only looking for the EpaDB corpus, you can email" the first author.
- Annotators: 2019 paper: a linguist and an English instructor, one complete, one on 4 phrases per speaker; kappa .07-.57 where estimable [P]. 2021 paper: three annotators, only the first complete and used [P]. Annotation started from a pre-filled canonical tier [P]. Effectively one annotator.
- Official rule: compare with the best-matching of several references, allophonic variants included [P]. `labels` folders are "optional", computed by script [P, readme]. **Repo labels** instead come from annotator-1 TextGrids folded to 39 phones and matched to one dictionary form [R]. They are not EpaDB labels.
- Exclusion: 1,718 of 3,160 utterances (54%), 17-95% per speaker, Spearman with error rate .79 [R, not re-derived]. The manifest shows 1,702 quarantined, 65 lost for other reasons, 1,434 kept [C]. Not missing at random; FRR from this set is invalid.
- Licence, quoted [P unless marked]:
  - corpus readme (in the third-party copy): "The database is released under the CC BY-NC 4.0 license"
  - authors' code README: "The code and the database are available only for research purposes under CC BY-NC-ND 4.0 DEED licence."
  - CONICET dataset record 11336/150678: `openAccess`, rights URI `https://opendatacommons.org/licenses/by/1-0/` (ODC-BY)
  - CONICET article record 11336/161618: CC BY-NC-SA 2.5 AR [S]; this likely covers the article.
  **Three conflicting statements for the data.** Only the authors can settle it.
- Openly obtainable? The mirror's file list includes a `labels` folder and `annotations_2` for 29 speakers [R], so technically yes, from a third party. From an official open source: not confirmed today; the CONICET landing page gave no readable file list [U].
- Also: D2 has only 10 unseen speakers and 351 of 353 test sentences were in its training text [R].

**RQ3 without EpaDB**
- (a) Confirmatory within corpus: threshold locked on speechocean762 train (125), tested on test (125). Same rubric, same score columns, random split.
- (b) Controlled shift: calibrate on 128 adults, test on 122 children, and the reverse. Labels, raters, rubric and devices stay constant; only the population changes. This is the cleanest transfer question the data allow. It must be registered now; the repo has already seen AUC by age.
- (c) L2-ARCTIC, 20 speakers (D1) or 10 (D2): descriptive, matched length, beside the human FRR of 8.38%.
- Claims lost: transfer to a second independent corpus, to Spanish speakers, to home recordings; any "across corpora" plural; the "three datasets" condition.

## 4. GMU
Descriptive only. 11 speakers, 129-179 correct phones each [R]: at 5%, 6-8 flags decide a speaker. Consensus narrow IPA with no error label; the project derives errors from a dictionary. One paragraph, unseen by both detectors [R]. Already inspected in the pilot. Never use as evidence for Vietnamese learners in general.

## 5. HANU (documents only): pending
- **Consent and ethics:** the documents only list them as preconditions. No approval, consent form or publication right is recorded. Blocking [U].
- **Two contradictory rule sets.** The live guide (docs/paper1_annotation_guide.md) pre-fills canonical phones, drops a whole sentence for `*`/`err`, and double-labels 4 of 20 speakers. The new protocol reverses all three but is only a proposal. Annotating under the live guide would lower error counts and FRR artificially.
- The live guide has annotator names written in `list.csv`; the protocol asks for codes.
- **Blinding:** pass 1 still shows the text; only a small audio-only sample is proposed, with no size or decision rule.
- **Reliability:** two raters plus an adjudicator is sound. The kappa < .4 rule is not enough: kappa .6 can coexist with rater-to-rater FRR above 5%. Require that figure, with an interval, before any claim.
- **Alignment bias:** labels attach to the M2 canonical phone and unmatched phones are dropped. On speechocean762 this loses error phones 1.7 times as readily (odds ratio). Fix the canonical sequence before annotation.
- **Text:** the 10 ARCTIC sentences overlap detector training text; the paragraph was not checked [R].
- **Not untouched:** unlabelled model output on these 20 speakers was viewed at least three times [R].
- 20 speakers reject only a gross failure (>=8 above budget). Useful as a replication, not a guarantee.

## 6. Decision table
| Corpus | D1 (`7c19bf8` fold 4) | D2 (Zero-VN 6-spk) | Reason |
|---|---|---|---|
| speechocean762 | **Eligible for primary** (250; recall on 132 at majority 0) | **Eligible for primary**, scores not yet computed | Speakers and text unseen; five scores; detection only |
| speechocean762 adult/child | Secondary only | Secondary only | Same labels, population shift |
| L2-ARCTIC, non-Vietnamese | Descriptive only (20) | Descriptive only (10) | Detector home corpus, seen text, single label, human FRR 8.4% |
| L2-ARCTIC, Vietnamese | Ineligible (3 trained; TLV chose layer 18) | Descriptive only; HQTV and THV ineligible (trained) | Leakage |
| EpaDB, repo labels | Ineligible | Ineligible | 54% non-random loss; labels not the corpus's own |
| EpaDB, official labels | Pending verification (50) | Pending verification (10) | Licence, source, one annotator |
| GMU | Descriptive only (11) | Descriptive only (11) | No error label; too short |
| HANU-Test | Pending verification | Pending verification | No labels, no recorded consent |

## 7. Is an "MDD" claim supportable?
**No for diagnosis. Yes, narrowly, for detection.** The only corpus large enough has no perceived phone. Supportable: "per-learner false-alarm budgets for phone-level mispronunciation *detection*, against expert majority judgement, in Mandarin-L1 read English". Not supportable: "MDD", "L2 learners" in general, "transfer across corpora", or FRR as a rate of truly wrong alarms.

## 8. Corrections to Phase 2 documents
1. Matrix and SAP sec. 6: disagreement on L2-ARCTIC correct phones **is** published (FRR 8.38%).
2. SAP sec. 6: majority "wrong" is 88% majority 0; soften the heavy-accent statement.
3. Matrix: "5 independent experts" needs "after voting on a shared canonical sequence; default score 2".
4. Matrix: the EpaDB local copy is a third-party upload; add the ODC-BY record.
5. Title: "Detection", without "Diagnosis" anywhere.

## 9. Limits of this audit
The human-as-detector figures use a panel of four and the labels' own noise; they bound, not measure, truth. PEDBench is one group's re-annotation of 100 utterances. Licence pages were read on 2026-12-31. EpaDB exclusion by speaker and GMU counts were taken from Phase 2 files, not recounted.
