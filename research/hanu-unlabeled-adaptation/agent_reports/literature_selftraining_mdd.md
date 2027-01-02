# Self-training and MDD literature: verification and extension

Search date: 2027-01-01. Targeted search, not systematic. "Not found" means not found with the queries in section 6.
Numbers below were read in the source text or table on this date unless marked *abstract only* or *not read*. Judgement by this report is tagged **[judgement]**.

Evidence classes: **direct** = unlabelled (or test-time) target-type speech used for pronunciation/MDD; **adjacent** = ASR or accent tasks; **indirect** = other tasks or supervised MDD; **speculative** = no test found.

Abbreviations: FAR = errors accepted as correct (1 - recall). FRR = correct phones flagged. PL = pseudo-label. EMA = exponential moving average.

## 1. Answer to the decision

1. **Do not fund a further teacher-student programme now. Put the main effort into human labels.** Confidence: moderate to high. Small or mixed gains are the published pattern; the evaluation sets cannot resolve effects of the size expected.
2. **The prior notes' claim that only one paper (plus one preprint) tests unlabelled L2 speech for MDD is wrong.** This search adds Geng N. et al. 2026 (L2 Korean, peer reviewed), Kim et al. 2024 (L2 English, peer reviewed, abstract only) and SEA-MDD 2026 (test-time training, peer reviewed).
3. **The new evidence repeats the warning.** Geng N. et al. improved PER on their second corpus from 11.23 to 7.83, while FAR rose from 53.63 to 57.77. PER improved and more errors were missed.
4. **No paper found uses unlabelled Vietnamese-accented English for MDD.**
5. If one unlabelled-data arm is ever run, it should be soft per-phone targets on the supervised head, with a within-phone shuffled-target control and a human-labelled test. It should not be another hard-label run.

## 2. Verification of prior citations

VERIFIED = bibliographic record and every number quoted in the prior notes that is listed here were found in the source. CORRECTED = a stated fact, venue or interpretation needed changing.

### 2.1 Priority list

| Paper | Status | Bibliographic record | Numbers checked | What to change |
|---|---|---|---|---|
| Yang M., Hirschi, Looney, Kang, Hansen 2022 | VERIFIED | Interspeech 2022, 4481-4485, [doi](https://doi.org/10.21437/Interspeech.2022-11039), arXiv 2203.15937 | Table 1 rows for base and base-960h; 2.51 h / 17.73 h; same 18 speakers. Differences of -179 false alarms and -10 misses (base), -145 and **+38 misses** (960h) recomputed from counts | None to the numbers. Code is public. No seeds, intervals or significance tests found in the full text |
| Riaz et al. 2026 | VERIFIED, with additions | arXiv preprint 2608.22273 (23 Aug 2026) | All five PER and recall pairs in Table 1 | (a) The **full text never identifies the unlabelled set**. (b) The loss is a KL match to soft teacher outputs, not hard labels. (c) The paper uses L2 speech as a stand-in for pathological speech. (d) With momentum, recogniser deletions rose 16.85% in one of three architectures and 4.76% in another, and fell 9.72% in the third (Table 2) |
| Lee and Glass 2015 | VERIFIED | Interspeech 2015, 643-647, [doi](https://doi.org/10.21437/Interspeech.2015-232) | More adaptation frames: lower FRR, higher FAR (stated in text); 3.5 points FRR; 49.5% vs 67.2% coverage | Trade-off is shown as curves, no table |
| Luo et al. 2009 | VERIFIED, with addition | Interspeech 2009, 608-611, [doi](https://doi.org/10.21437/Interspeech.2009-218) | r = 0.65 global; worse than none beyond 4 nodes; recall falls above 2 nodes; 4 speakers for detection, 42 for scoring | Notes should add that **regularised adaptation recovered recall while keeping most precision**. Its weight was tuned per learner on those 4 speakers |
| Yang L. et al. 2020 | **CORRECTED** | Interspeech 2020, 3042-3046, [doi](https://doi.org/10.21437/Interspeech.2020-2033) | 40.12 / 34.73 / 44.91 and 35.33 / 33.53 correct | Listed under "unlabelled L2 speech", but pretraining used **150 h of native Mandarin and Japanese**. It is not evidence about unlabelled learner speech |
| Vidal, Riera, Ferrer 2023 | **CORRECTED** | **SLaTE 2023**, 71-75, [doi](https://doi.org/10.21437/SLaTE.2023-15), arXiv 2307.16324 | 1-AUC 0.33 to 0.17 on both sets | Peer reviewed, not a preprint. Against the conventional GOP baseline the start is 0.29. AUC is averaged over phones with at least 50 minority cases. The L2-ARCTIC test holds out the Spanish L1, so it is not a same-L1 test |
| Korzekwa et al. 2021 (weakly supervised) | VERIFIED, with clarification | Interspeech 2021, [doi](https://doi.org/10.21437/Interspeech.2021-38), arXiv 2106.03494 | 52.8 to 68.63; ablations 51.72 and 61.54; precision 51.84 (low agreement) and 91.67 (high) | AUC is under the **precision-recall** curve, word level. Only 5,273 weakly labelled L2 words were used |
| Vidal and Ferrer 2026 | **CORRECTED** (interpretation) | arXiv preprint 2605.23593 | 0.34 / 0.46 / 0.56 / 0.61; 500 within 5% of 2,500 | The 500-utterance result **also needs 2,500 utterance-level human scores** first. Training from scratch on 100 utterances did not reliably beat GOP. Selecting samples by model error was no better than random; balancing by score helped or did no harm |
| L2-GEN, Zhang D. et al. 2022 | VERIFIED | Interspeech 2022, 4317-4321, [doi](https://doi.org/10.21437/Interspeech.2022-209) | F1 0.532 to 0.553; 0.476 to 0.500 | Recall barely moves in-domain (0.541 to 0.548) and more out of domain (0.463 to 0.502). Table 5 gives 0.503 where Table 4 gives 0.500 |
| Cao et al. | **CORRECTED** (status, summary) | **Published**: IEEE TASLPRO 34, 796-807, 2026, [doi](https://doi.org/10.1109/TASLPRO.2026.3654852), arXiv 2507.16838 | 0.824 / 0.909 / 0.914 match the CTC row of Table II | Table I gives 0.905 for the self-aligned score. The notes' "helped in some settings and hurt in others" does not fit the comparison with averaged GOP in Table II: both new scores beat it for every acoustic model. Segmentation-free was not always better than self-aligned |
| Parikh et al. 2025 | VERIFIED | Interspeech 2025, [doi](https://doi.org/10.21437/Interspeech.2025-829), arXiv 2506.02080 | 0.882 / 0.916 / 0.853 / 0.887 | Add: the best alignment-free variant had **lower recall** than forced alignment on speechocean762 (0.556 vs 0.605) |
| PEDBench, Shi et al. 2026 | VERIFIED | arXiv preprint 2610.20830 | P 44.63, R 40.10, F1 42.25 on 100 utterances | On this benchmark the human re-annotators still scored above every tested system (best 34.32). CMU Kids re-annotation reached 66.22 |
| Kahn, Lee, Hannun 2020 | VERIFIED | ICASSP 2020, 7084-7088, [doi](https://doi.org/10.1109/ICASSP40776.2020.9054295) | 5.2%, 22.7% (60% removed), 13.7% | Filter is per sentence. In both settings, filtering beyond the optimum degraded the model |
| CReST, Wei et al. 2021 | **CORRECTED** (attribution) | CVPR 2021, 10852-10861, [doi](https://doi.org/10.1109/CVPR46437.2021.01071) | 8.4% recall, 97.7% precision, 11.8 | 11.8 belongs to **CReST+**, which adds distribution alignment. CReST alone gains up to 9.6 |
| FlexMatch, Zhang B. et al. 2021 | **CORRECTED** (overstated) | NeurIPS 2021, arXiv 2110.08263 | SVHN error 8.19 vs 3.81 at 40 labels | "Failed on an imbalanced set" is true of SVHN only. The authors also call ImageNet imbalanced, and there it helped (43.66 to 41.85) |
| Likhomanenko et al. 2023 | VERIFIED, with addition | PMLR 187, 66-84 (NeurIPS 2022 workshop), arXiv 2211.06007 | Collapse; regularised variants do not beat hard labels | Now read beyond the abstract: a **hybrid** of hard-alignment CTC and soft cross-entropy almost matched hard labels and converged 1.5-2x faster |
| Garg et al. 2022 | VERIFIED | ICLR 2022, arXiv 2201.04234 | 2-4x; impossibility result | Proposition 1 and Corollary 1 support the notes' wording |
| Disney and Le 2024 | VERIFIED | Languages 9(10):327, [doi](https://doi.org/10.3390/languages9100327) | 28.4%, 46.7%, 3,858 tokens, 16 learners | Range across learners 11.5% to 48.8%, so a pooled rate hides large speaker variation |

### 2.2 Other prior citations in scope

| Paper | Status | Note |
|---|---|---|
| Das and Gutierrez-Osuna, TASLP 32, 4420-4433, 2024, [doi](https://doi.org/10.1109/TASLP.2024.3434497) | **CORRECTED** (overstated) | Numbers correct. "Prompts mattered" holds for correctness, accuracy, FRR and DER, but **not for F1 (p = 0.50) or FAR (p = 0.40)**. The text does not say whether the "unseen" test sentences were removed from the baseline's 17,403 unlabelled utterances |
| He and Beigi, ICNLSP 2026 | VERIFIED | 86.20 to 83.00; 42.00 to 38.00; 68.00 to 58.00 |
| Higuchi et al., Interspeech 2021, 726-730 | VERIFIED | TED3 WER 33.2 / 26.0 / 17.6 |
| Arazo et al. | VERIFIED; venue resolved | IJCNN 2020. 52.44 to 8.80 is total effect of several changes, not of soft labels |
| Hu et al., STAR | **CORRECTED** (status) | Published at NeurIPS 2024. 13.5% and 60% found |
| El Kheir et al., L1-aware | VERIFIED; venue resolved | ICASSP 2024, 12752-12756. 28.9, 27.56, 19.6, 23.82 found |
| El Kheir et al., SpeechBlender | VERIFIED; venue resolved | SLaTE 2023, 26-30. Phone PCC 0.58 (baseline) to 0.63 found; two other augmentation baselines score 0.59 |
| Geng H. et al. | **CORRECTED** (status) | Interspeech 2026, 2282-2291. 78.44, 89.27, 28.77, 10.57 and 36.83 found |
| Korzekwa et al. 2021 (uncertainty), ICASSP 2021, 7738-7742 | VERIFIED | Up to 18% relative precision |
| Zhao et al. 2018; Vidal et al. 2019 (EpaDB); Loukina et al. 2015; speechocean762 | VERIFIED | 100 common + 50 L1-specific sentences; kappa 0.07-0.57; 0.49 and 0.30; experts vote on the canonical form |
| Xu et al. 2021 | VERIFIED | Speaker-based split; F1 0.610 |
| Zhu et al. 2023 (alternative PL) | VERIFIED (abstract) | TASLP 31, 3320-3330 |
| "Kappa 0.7 to 0.85", left untraced in the notes | Source traced, figure COULD_NOT_VERIFY | It is Riaz et al. citing Ryu, Kim and Chung 2012. I did not open the 2012 paper. Do not use |
| Phung et al. 2022, FDSE, [doi](https://doi.org/10.1007/978-981-19-8069-5_48) | Record verified; content COULD_NOT_VERIFY | No abstract or open text found. Vietnamese learners, so worth obtaining |
| Rizve 2021 (UPS), Alexandari 2020, Lipton 2018, Zhang 2024 (personalisation), Mao 2018 | COULD_NOT_VERIFY in this pass | Not opened. Not in the priority list and not used below |

**Seven matched comparisons (Yang M. + Riaz):** recomputed and confirmed. PER fell in all seven; recall fell in four. All seven use L2-ARCTIC.

## 3. Shortlisted papers

Fields: task; data; method; baseline; exact result; limits; class; code; sections read.

### Direct

**D1. Yang M. et al. 2022**, momentum pseudo-labelling. Interspeech 2022, peer reviewed. [doi](https://doi.org/10.21437/Interspeech.2022-11039)
- Task and data: L2 English MDD; L2-ARCTIC, 2.51 h labelled, 17.73 h unlabelled, 6 test speakers.
- Method: EMA teacher, greedy CTC hard labels, no confidence filter. Baseline: labelled-only fine-tuning.
- Result: base PER 15.52 to 14.69, F1 54.80 to 56.16, recall 53.93 to 54.16. 960h PER 14.87 to 14.36, F1 55.10 to 55.42, recall 52.09 to 51.20.
- Limits: unlabelled speech from the labelled speakers and corpus; no uncertainty estimate; operating point not controlled.
- Code: [public](https://github.com/Mu-Y/mpl-mdd). Read: full text, with tables.

**D2. Geng N., Na, Won, Kim, Park 2026**, *Mispronunciation Detection and Diagnosis for Non-Native Korean Learners Using Iterative Pseudo-Label Refinement...* Applied Sciences 16(5):2426, peer reviewed. [doi](https://doi.org/10.3390/app16052426). **Missed by the prior notes.**
- Task and data: L2 Korean MDD, Whisper-medium. Two corpora, L2A (1.39 million utterances, 225 scripts) and L2B (485,000 utterances). Vietnamese is among the L1s.
- Method: cross-model agreement filter on sequence difference, then a second filter against the canonical form; repeated rounds; at most four copies of each pseudo-label per L1 group.
- Baseline: **zero-shot** Whisper plus grapheme-to-phoneme conversion, not a labelled-only control.
- Result, L2A (model trained on L2A): PER 9.03 to 4.87, FRR 2.62 to 1.37, FAR 48.20 to 29.33.
- Result, L2B (model trained on L2B): PER 11.23 to 7.83, FRR 4.38 to 2.85, **FAR 53.63 to 57.77**. The paper's text describes consistent improvement on both sets; the FAR column does not support that.
- Filter strictness: tightening the threshold from 3% to 2% gave no significant gain on the learner sets at stage 3, and only 7.90 to 7.83 on L2B at stage 4.
- Repeated scripts: it caps duplicates because repetition biased the model to frequent forms. Capping alone (93k set) did not help on L2B; capping plus noise removal (47k) did. Limiting to one copy was no better than the 47k set.
- Limits: best model per round chosen on the manual **evaluation** set; speaker overlap between training and test not stated; single seed.
- Code: none found. Read: full text, with tables.

**D3. Kim J., Kim S., Chung 2024**, *Developing a Robust Mispronunciation Detection by Data Augmentation Based on Automatic Phone Annotation.* O-COCOSDA 2024, peer reviewed. [doi](https://doi.org/10.1109/O-COCOSDA64382.2024.10800119). **Missed by the prior notes.**
- Method: several self-supervised phone recognisers vote (ROVER) to label ESLTTS, an L2 English corpus without phone labels.
- Result: abstract reports PER and F1 improvement. **No numbers seen; recall unknown.** Code: not checked. Read: **abstract only**.

**D4. Wu and Meng 2026**, *SEA-MDD: Self-adapting MDD Models via Test-Time Training.* Interspeech 2026, 4613-4617, peer reviewed. [doi](https://doi.org/10.21437/Interspeech.2026-856). **Missed by the prior notes, which said no neural test-time adaptation for MDD was found.**
- Data: CU-CHLOE, Cantonese and Mandarin learners, 34.6 h phone-labelled, 43 test speakers.
- Method: small modules in wav2vec 2.0 updated on each test utterance by a self-supervised reconstruction loss.
- Baseline wav2vec2-CTC to best variant: PER 8.53 to 8.03; FRR 4.59 to 4.40; FAR 20.97 to 19.62; F1 80.40 to 81.54.
- Limits: 24 h of labelled L2 training speech; all speakers read the same 86 sentences; the modules add parameters, and I saw no control with the updates switched off; no intervals or seeds seen.
- It does not use an unlabelled pool. Code: no link seen. Read: full text.

**D5. Riaz et al. 2026**, momentum consistency with soft targets. arXiv preprint. [2608.22273](https://arxiv.org/abs/2608.22273)
- Result: PER falls 0.05 to 0.26 points in five pairs; recall falls in three, rises in two.
- Limits: unlabelled data not identified; no seeds or intervals seen. Code: not checked. Read: method, set-up, Tables 1-3, limitations.

**D6. Older adaptation studies:** Lee and Glass 2015 (main sections), Luo et al. 2009 (full text). See section 2.1. GMM-HMM systems; they measure the risk of hiding errors, not its size in neural models.

### Indirect: supervised MDD, labels and scoring

| Paper | Result | Limits | Read |
|---|---|---|---|
| Metzger et al. 2026, *Scaling Human and G2P Supervision...*, Interspeech, 575-580, [doi](https://doi.org/10.21437/Interspeech.2026-3271) | Full human labels 3.4% weighted phone-feature error; same audio with canonical (G2P) labels 5.5%. 10 h steps of human labels significantly lowered error on narrowly transcribed sets. Canonical labels helped only below 20-30 h of human labels | Measures transcription, not error detection. Code public | Full text |
| Geng H. et al. 2026, Interspeech, [doi](https://doi.org/10.21437/Interspeech.2026-711) | Adding the canonical prompt to an LLM-based system: **PER 15.85 to 13.55 while recall fell 59.08 to 28.83**. Consistency loss on labelled data with CTC: F1 57.89 to 58.45, recall 56.45 to 55.78 | Single runs as far as I saw | Method, Tables 3-5 |
| Peng et al. 2022, arXiv [2206.07289](https://arxiv.org/abs/2206.07289) | Margin loss scoring the annotated sequence above the canonical one: about +1.5 F1, best 61.75 | Needs human labels; arXiv comment says it was rejected by Interspeech 2022. A related 2023 journal paper exists (not read) | Method, Table 1 |
| Shahin et al. 2025, phonological features, Speech Communication, [doi](https://doi.org/10.1016/j.specom.2025.103249) (arXiv 2311.07037) | Attribute-level FAR, FRR and DER below phone level; DER below 10% vs 31% on scripted speech | Attribute and phone rates are different tasks. Supervised | Abstract, results in part |
| Arora et al. 2017, phonological features and active learning, Interspeech, 1432-1436, [doi](https://doi.org/10.21437/Interspeech.2017-1350) | EER 28.3 vs 31.8 (classifier) and 39.0 (GOP). Near-threshold sampling beat random sampling | 46 speakers, one corpus; active learning began with 36% labelled; curve only | Method, results |
| Vidal and Ferrer 2026 | See 2.1. Model-error selection was **no better than random** | Different selection rule from Arora, so not a contradiction | Full text |
| Parikh et al. 2025b, logit GOP, Interspeech, [doi](https://doi.org/10.21437/Interspeech.2025-1012) | Logit scores beat posterior scores for classification, depending on the corpus | No unlabelled data | Abstract |
| Phan et al. 2025, Finland Swedish, Interspeech, 2435-2439, [doi](https://doi.org/10.21437/Interspeech.2025-1375) | Entropy regularisation, temperature and top-k: precision 17.6 to 29.8, **recall 77.5 to 43.2** | No tuning data; 33 min test | Abstract, conclusion |
| Mella et al. 2015, SLaTE, 143-147, [doi](https://doi.org/10.21437/SLaTE.2015-25) | Good agreement with an expert on boundaries, insertions and deletions; weaker on the devoicing mark | French and German learners, 18 sentences | Abstract |

### Adjacent or indirect: semi-supervised methods

| Paper | Key point used here | Read |
|---|---|---|
| Tarvainen and Valpola 2017, Mean Teacher, NeurIPS, [1703.01780](https://arxiv.org/abs/1703.01780) | EMA weights as consistency target; images | Abstract |
| Sohn et al. 2020, FixMatch, NeurIPS, [2001.07685](https://arxiv.org/abs/2001.07685) | High-confidence label from weak view, trained on strong view; images | Abstract |
| Park et al. 2020, Noisy Student for ASR, Interspeech, 2817-2821, [doi](https://doi.org/10.21437/Interspeech.2020-1470) | 100 h labelled + 860 h unlabelled: WER 4.2/8.6 from a 5.5/16.9 baseline. Filtering starts strict and is **relaxed**; generated data are balanced by token | Abstract, introduction, algorithm |
| Liang et al. 2021, R-Drop, NeurIPS, [2106.14448](https://arxiv.org/abs/2106.14448) | Symmetric KL between two dropout passes, on **labelled** samples as published | Abstract |
| Higuchi et al. 2021; Likhomanenko et al. 2023 | Section 2 | Main sections |
| Zhu et al. 2022, cross-domain ASR, TASLP, [2206.09783](https://arxiv.org/abs/2206.09783) | Blank frames inflate CTC confidence; filtering with blanks kept made collapse come sooner than no filtering | Abstract, confidence section |
| Ovadia et al. 2019, NeurIPS, [1906.02530](https://arxiv.org/abs/1906.02530) | Temperature scaling fitted on source data degrades as shift grows; ensembles were the most robust overall | Abstract, results in part, conclusions |
| Arazo et al. 2020; CReST; FlexMatch; Garg et al. 2022 | Section 2 | Relevant sections |

## 4. Method-by-method analysis

Data facts that drive every row: 12 fixed texts (about 129 sentences), 158 speakers, no Vietnamese phone labels for training, teachers trained on about 1.2 h of other-L1 speech, and test sets of 4 and 11 Vietnamese speakers.

| Method | Loss | Use of unlabelled audio | Key assumption | Fit here | Verdict |
|---|---|---|---|---|---|
| Hard PL with confidence filter (already run) | Cross-entropy or CTC on teacher labels | Fixed labels on the kept subset | Confident labels are correct and representative | Poor. Only 17.6% kept; the easy cases remain | **Reject** as a repeat |
| Noisy Student | Same, repeated with augmentation, filtering and balancing | New labels each round | Each round's student is better and errors do not compound | Poor. Published gain had 860 h. D2 needed a labelled set to pick each round's model | **Reject** |
| Mean Teacher / momentum PL on CTC | Supervised CTC + CTC on EMA teacher's greedy labels | On-the-fly labels | EMA averages out noise; base model is already adequate | Weak. Best-matched test (D1) gave +1.36 F1 at most and mixed recall | **Defer** |
| FixMatch-style consistency | Cross-entropy of strong view to confident weak-view label | Confident items only | Augmentation preserves the class | Risky. Time masking, speed or strong noise can erase a final stop, which **is** the label | **Reject** as designed; mild channel noise only, if ever |
| R-Drop / consistency on labelled data | Supervised loss + symmetric KL of two passes | None as published | Dropout or augmentation noise is label-free | Acceptable, cheap. CTC evidence: small F1 gain, slightly lower recall | **Defer**; optional regulariser, not an unlabelled-data method |
| Soft-target CTC self-training | KL or soft CTC to teacher distribution | All frames | Framewise outputs are aligned and stable | Poor alone: can collapse. Hybrid with hard alignment is stable but not better | **Reject** alone |
| Soft targets on the per-phone error head | Binary cross-entropy to teacher probability | All aligned phones, weighted | Teacher probability is meaningful on target speech | Avoids CTC collapse and keeps ambiguous phones. Still copies teacher misses. No MDD paper found testing it | **Defer**; the only exploratory arm worth keeping |
| Class-balanced or per-phone thresholds | As PL, with class-wise cut-offs or resampling | More rare-class items | Rare-class predictions are precise (CReST saw 97.7%) | Unproven. The teacher's error precision on Vietnamese speech is unknown, and per-phone error counts are tiny | **Defer** until human labels exist |
| Contrastive, human labels | Annotated sequence scored above canonical by a margin | None | Labels are right | Fits MDD's goal; modest gain | **Defer**; labelled-data option |
| Contrastive, unlabelled | Same-prompt phones pulled together | Shared prompts define positives | Same canonical phone means same sound | **Wrong for MDD**: it pulls errors towards correct tokens. With 129 sentences it also rewards text identity | **Reject** |
| Canonical text as target | CTC on dictionary phones | All audio | Learners read canonically | Lowers PER when human labels are scarce (Metzger), but canonical information can hide errors (Geng H.) | **Reject** for error detection |
| Test-time training (SEA-MDD) | Reconstruction on each utterance | Test utterance only | Reconstruction tracks useful shift | Interesting; needs retraining, and had 24 h of labelled L2 speech | **Defer** |
| Alignment-free GOP | None (scoring only) | None | CTC posteriors carry the evidence | Cheap control; check recall at fixed FRR | **Pursue** as a small scoring ablation, if not already done |
| Human labels | Supervised | Selects what to label | Annotators are consistent | Addresses both training and the evaluation bottleneck | **Pursue** |

### 4.1 Does teacher agreement imply correctness under shift?

No. Agreement measures shared behaviour. It supports correctness only if the teachers' errors are largely independent, and both teachers here share an encoder and labelled speakers.
- He and Beigi: confidence of at least 0.95 with class caps still gave students worse than their teachers.
- STAR: 60% of wrong tokens had high confidence in its analysis.
- D2: models filtered by agreement improved PER on L2B while missing more errors.
- A Vietnamese-specific error that both teachers never saw becomes a confident "correct" label. This is a hypothesis for the present data; only human labels can test it.

### 4.2 Does calibration transfer?

Not by default. Ovadia et al. found that source-fitted temperature scaling is good at small shift and fails as shift grows; in one experiment it was worse than no scaling. Garg et al. show target accuracy is not identifiable without assumptions about the shift. Here L1, recording conditions, prompts and probably error rate all change. Ensembles were more robust in Ovadia et al., but two teachers on one encoder are not such an ensemble **[judgement]**.
Consequence: treat teacher probabilities as ranks, and refit thresholds on human-labelled Vietnamese development speakers.

### 4.3 Is sequence-level confidence better?

It is useful for rejecting bad audio, not for deciding which phones are wrong.
- For ASR, sentence filtering works (Kahn et al.), but its best strictness depended on the data.
- Raw CTC confidence is inflated by blank frames (Zhu et al. 2022).
- For MDD, high sequence confidence tends to select native-like utterances **[judgement]**. D2 acted on this: it dropped utterances that matched the canonical text exactly *and* those that differed too much.
- No MDD study comparing phone-level with sequence-level filtering was found.

Suggested rule if PL is ever used: sequence-level gate for reading errors and failed alignment, then phone-level weights.

### 4.4 Ambiguous phones

1. Fix the list of accepted variants **before** scoring (speechocean762 had experts vote on the canonical form; Korzekwa et al. gained precision by modelling several valid forms).
2. Keep "uncertain" as its own label. Mask it or give it low weight; never turn it into "correct".
3. Report the uncertain rate per phone class. Dropping ambiguous items silently, as agreement filters do, makes the test look easier.
4. Double-annotate a subset and report agreement by phone class. Korzekwa et al. found precision of 51.84 on low-agreement errors against 91.67 on high-agreement ones at about 40% recall.
5. Expect devoicing, unreleased stops and vowel quality to be the hard cases **[judgement, partly from Mella et al.]**.

### 4.5 Can the current test sets detect a gain?

The earlier difference was about +0.004 ROC-AUC with 4 and 11 Vietnamese speakers. Speaker is the unit of generalisation, so these sets support only coarse conclusions. L2-ARCTIC labels are also noisy (re-annotation F1 42.25). The corpus's own lab remarks that its annotations tended to focus on the more severe errors (Das and Gutierrez-Osuna, discussion). A method that finds milder real errors could therefore be scored as raising false alarms. **A better training method cannot be recognised as better until the test set is improved.**

### 4.6 Text and prompt priors

- Geng H. et al. name canonical information leakage and show that better PER can hide a large loss of recall.
- L2-ARCTIC shares 100 sentences across all speakers, so speaker-only splits are not prompt-disjoint. CU-CHLOE in D4 has one common script.
- **No MDD paper found reports a text-only (audio-free) baseline.** Keep the project's own text-only baseline in every table.
- With 12 texts, any pseudo-label scheme can learn "this phone in this word is usually wrong". Shuffling targets within the same phone and word position tests for that.

### 4.7 Vietnamese-accented English

Error studies agree that final consonants and clusters matter, but samples are small.
- Disney and Le 2024: final /s, z/ omitted 28.4% overall, 46.7% after a consonant; presentations by 16 learners.
- Truong 2026 (Zenodo-hosted article, abstract only, review status unknown): 11 readers, 117 errors in 468 classified cluster tokens; deletion 67.5% of errors.
- Pazos Riano 2021 (abstract only): eight Northern Vietnamese speakers; transfer in clusters and voiceless final obstruents.

These justify separate scoring of final-consonant deletion. They do not give an expected error rate for the present recordings.

## 5. Recommendation

1. **Human labels first.** The labels should enlarge the *test and threshold-tuning* speaker sets before the training set.
   - Spread labels over many speakers, with few utterances each, balanced across texts.
   - Choose the evaluation part at random. Use uncertainty-based selection only for a separate training part; evidence for it is mixed (Arora positive, Vidal and Ferrer null).
   - Hold out whole texts as well as speakers.
   - Collect cheap utterance or word judgements widely and phone labels on a subset. Evidence: Vidal and Ferrer; Korzekwa et al. Both are other L1s.
   - Double-annotate part of it and keep an "uncertain" label.
2. **Cheap controls that need no unlabelled audio:** alignment-free scoring and a text-only baseline.
3. **At most one exploratory unlabelled arm, after step 1:** soft targets on the error head. Required controls: labelled-only with equal updates; targets shuffled within phone and word position. Stop if recall at matched FRR falls on human-labelled Vietnamese speech.
4. Do not select any model by PER, pseudo-label loss or teacher agreement.

What would change this view: a peer-reviewed study with target-L1 unlabelled speech from *new* speakers, a labelled-only control, several seeds, and higher recall at fixed FRR. None was found.

## 6. Search log

Sources: arXiv API, Crossref, OpenAlex, ISCA Archive indexes (Interspeech 2025 and 2026, SLaTE 2025, scanned by title), web search, and the 32 works OpenAlex lists as citing Yang M. 2022. Semantic Scholar refused the request (rate limit).

arXiv API queries:
- `abs:mispronunciation AND (abs:unlabeled OR abs:"semi-supervised" OR abs:"pseudo-label" OR abs:"self-training")`: **one result, Yang M. 2022**. (D2-D4 are not on arXiv as far as found, which is why an arXiv-only search misses them.)
- `abs:mispronunciation`, 2025-2026: 32 results.
- `abs:"pronunciation assessment"`, June 2025 to 2026: 26 results.
- `abs:mispronunciation AND (abs:"active learning" OR abs:"annotation budget" OR abs:"inter-annotator")`: none.
- `abs:Vietnamese AND abs:English AND (abs:pronunciation OR abs:accented) AND cat:cs.CL`: none on MDD of Vietnamese-accented English.
- `abs:"goodness of pronunciation"`.

OpenAlex queries: semi-supervised mispronunciation detection unlabeled non-native speech; pseudo-labeling mispronunciation detection diagnosis second language; self-training pronunciation error detection unlabeled learner speech; active learning mispronunciation detection annotation; Vietnamese learners English mispronunciation detection deep learning; inter-annotator agreement phonetic transcription non-native speech mispronunciation; text-only baseline mispronunciation detection canonical prior shortcut; Vietnamese accented English phoneme intelligibility final consonant deletion.

Web queries covered: unlabelled L2 speech and teacher-student MDD 2025-2026; mean teacher, noisy student and consistency for pronunciation; Vietnamese-accented English MDD; per-L1 Vietnamese results; annotation budget and active learning; prompt leakage and text-only baselines; contrastive and phonological-feature MDD; L2-ARCTIC agreement; CTC confidence filtering.

Found nothing for:
- unlabelled Vietnamese-accented English used for MDD;
- FixMatch, R-Drop or Noisy Student applied to unlabelled learner speech for phone-level MDD;
- soft pseudo-labels on a per-phone error head;
- class-balanced pseudo-label thresholds for MDD;
- an audio-free baseline in an MDD benchmark;
- a published inter-annotator agreement figure for the original L2-ARCTIC labels.

## 7. Unresolved questions

1. Kim et al. 2024 (D3): full text needed. Did recall rise, and was there a labelled-only control?
2. Phung et al. 2022: content unknown; directly about Vietnamese learners.
3. Riaz et al.: what was the unlabelled set?
4. SEA-MDD: how much of the gain remains with test-time updates switched off?
5. Geng N. et al.: do training and test speakers overlap?
6. What is the teachers' error precision and recall on Vietnamese speech, by phone class? No paper can answer this.
7. Papers marked "abstract" above need a fuller reading before being cited for anything beyond the stated point. No appendix or code was reviewed.
