# Adversarial novelty review: per-learner false-alarm budgets in phone-level MDD
Date 2026-12-31. Repository was read only. Labels: FULL = body text obtained and the relevant sections read (not necessarily every page); ABS = abstract only; META = metadata only; SNIP = search-result text only (lead, not evidence).

## 0. Verdict
**The gap survives weakly.** No paper found reports the recall cost of a new-learner (alpha, delta) false-alarm rule in L2 phone-level MDD. But every ingredient is published, a 2026 education paper publishes the same design for course offerings (synthetic data only), and speaker verification reported the miss-side price of per-user false-accept thresholds in 2002. What is left is an application/empirical measurement, not a new idea. "Not found" is limited to the searches in section 3.

## 1. The two outstanding papers
Legal full text sought via Crossref, OpenAlex, Unpaywall, Semantic Scholar, CORE, arXiv, institutional pages and web search. OpenAlex and Unpaywall both say closed with no repository copy. CORE returned no usable answer (redirect page, then an empty reply), so CORE is effectively unchecked. **Neither paper was retrieved in full.**

### B16
| Field | Value | Status |
|---|---|---|
| Title / authors | L1 Aware Mispronunciation Detection with Uncertainty Modeling / Namita; Gaurav Indra | verified |
| Venue, year | Proc. Data Analytics and Management (ICDAM 2024), LNNS 1299, 547-555, online 13 Apr 2025; https://doi.org/10.1007/978-981-96-3358-6_40 | verified |
| Access; sections inspected | Paywalled. ABS + 12-item reference list + keywords | verified |
| Problem | Framework combining L1-awareness and uncertainty modelling for mispronunciation detection | verified (abstract) |
| Results | The abstract says no experimental results are included | verified |
| Recall cost, per-speaker rates, cross-corpus results | None can be reported empirically | inferred from that sentence |
| Datasets, speaker counts, error definition | Not in abstract | unknown |
| Speaker thresholds or separate calibration speakers proposed on paper | Not in abstract | unknown |
| Overlap | (1) none empirically; (2) normalisation could be proposed but not tested; (3) none empirically | inferred |

### N10
| Field | Value | Status |
|---|---|---|
| Title / authors | Deep Models for Mispronounce Prediction for Vietnamese Learners of English / Trang Phung, Duc-Quang Vu, Ha Mai-Tan, Le Thi Nhung | verified |
| Venue, year | FDSE 2022, CCIS 1688, 682-689; https://doi.org/10.1007/978-981-19-8069-5_48 | verified |
| Access; inspected | Paywalled. ABS, references, and all four code/README files at https://github.com/vdquang1991/Mispronounce_Prediction | verified |
| Data | L2-ARCTIC, 4 Vietnamese speakers (HQTV, PNV, THV, TLV) | verified in code/README |
| Task | **Word-level 3-class** prediction, not phone-level MDD. Class from the share of phones in the word without an error mark: >=0.7, >=0.4, below | verified in `pre_processing.py` |
| Error definition | A phone counts as wrong if its TextGrid label contains a comma | verified in code |
| Split | Random 90/10 over pooled words (`train_test_split(test_size=0.1)`, no seed, no grouping): the same speakers can be in train and test | verified in `train_model.py` |
| Selection | The 10% test part is also the validation set used for checkpoint choice and early stopping | verified in code |
| Metric | Accuracy; LSTM 6.3% above CNN | verified (abstract, code) |
| Per-speaker rates, speaker thresholds, recall cost, calibration speakers, cross-corpus | Absent from the released code (softmax argmax-style classifier) | verified for code; inferred for paper |
| Overlap | None with the three claims | inferred, high confidence |

The body text could differ from the code. The protocol's stop condition ("B16 or N10 already did RQ2 or RQ3") is **not triggered on available evidence**, but it is not formally closed. Library access or an author request would close it.

## 2. Re-verification
| ID | Read | Finding | Matrix |
|---|---|---|---|
| S01 Duchi et al., Stat. Sci. 40(3):392-416, https://doi.org/10.1214/24-sts973, https://arxiv.org/abs/2403.16336 | FULL | Def. 1.2: covers a 1-alpha fraction of a new environment's examples with probability >= 1-delta. Alg. 2 / Thm 2 give a split rule. Authors already note conservatism and trade set size against both levels. With learner = environment and correct phones as points, this is the planned rule | correct |
| N01 Benway & Preston, https://doi.org/10.21437/Interspeech.2023-1882, arXiv 2305.19090 | FULL | Per-participant false-derhotic rates .30/0/.12/.61/0 (out of box), .24/.14/.24/.08/.05 (personalised), .18/.08/.33/.15/.07 (treatment); n=5, one phone. The same tables print the matching true-positive share, so per-learner false alarm AND recall before/after personalisation exist | numbers correct; the recall side is not noted |
| A01 Witt & Young, https://doi.org/10.1016/S0167-6393(99)00044-8 | FULL (Cambridge PDF) | Table 4 lists the best threshold for each non-native speaker; text says the optimum is speaker dependent, but one value (4.5) is near-optimal for all except two speakers, both labelled by the very strict judge | **omission**: Table 4 and its caveat are missing. The caveat hurts the paper: apparent learner variation partly reflects annotator strictness |
| N03 Kanters et al., https://doi.org/10.21437/SLaTE.2009-13 | FULL | Thresholds first set on native speech with artificial errors, maximising accuracy with **pooled FR < 10%**. Post-hoc phoneme-by-speaker thresholds: recall of errors 75.36% -> 85.19%, FR 8.08% -> 6.15% of all tokens | numbers correct; **omissions**: the FR cap and the recall change. Speaker thresholds maximised accuracy, not an FR target. 8.08/6.15 are shares of all tokens; as FPR they are about 14.0% / 10.6% (derived) |
| L01 Huang et al., https://doi.org/10.21437/Interspeech.2008-658 | FULL (sections 1-4) | Label-free speaker-level score factors; average FAR 44.4% -> 35.1%. The factors are multiplicative and **make flags more likely for weak speakers** (authors' own explanation) | incomplete: it is prior art for label-free speaker normalisation but works in the **opposite direction** to median centring, which removes the speaker's level. Subjects are Chinese speakers with accents, not L2 learners |
| B07 Vidal et al., https://doi.org/10.21437/SLaTE.2023-15, arXiv 2307.16324 | FULL | Per-phone thresholds from 20 non-Spanish L2-ARCTIC speakers applied to 4 held-out Spanish speakers; ActCost within 10% of MinCost for most PR systems, at most 15% for MD | correct (Table 1 values not re-checked). Within-corpus L1 transfer, not cross-corpus |
| C12 Du, https://doi.org/10.1109/ACCESS.2026.3749433 | FULL (open-access PDF) | 15 train / 5 calibration speakers per fold; split conformal 0.812 vs 0.884 for Vietnamese; authors say calibration is clustered in few speakers; +0.062 PCC at 30% rejection; EpaDB transfer is score correlation only. No learner-level false-alarm rate found | correct |
| E10 Traub et al., arXiv 2407.01032 | FULL (parts) | AUGRC; top-3 of 13 changes on 5 of 6 datasets | correct |
| S08 RCPS, https://doi.org/10.1145/3478535, arXiv 2101.02703 | ABS re-read | High-probability control of expected loss from a holdout set | consistent |
| S13 NP umbrella, https://doi.org/10.1126/sciadv.aao1659, arXiv 1608.03109 | ABS re-read | Type I error bound for any scoring classifier | consistent |
| S02 Vovk (PAC / training-conditional), arXiv 1209.2673 | FULL (parts) | Props 2a-2b are PAC-type statements | consistent |
| S05 group-conditional: Gibbs, Cherian, Candes, arXiv 2305.12616 | ABS | Coverage over subgroups / covariate-shift classes; exact universal conditional coverage impossible | consistent |
| N07 Khazem, arXiv 2610.35277 | FULL (parts) | Exchangeable unit is the identity, but the guarantee is **marginal FAR for a trial**, not a per-identity rate | matrix says abstract only and "speaker as calibration unit is taken": too strong as worded |
| L02 Lee et al. 2016, https://people.csail.mit.edu/jrg/2016/AnnLee_ICASSP-16.pdf | FULL (parts) | Label-free, learner-specific template rescoring lowers FRR and FAR; FRR 14% better (relative) at 50% FAR | correct; stronger threat to claim 2 than the documents admit |
| N10 | code + ABS | see section 1 | **error**: listed as MDD; the code is word-level 3-class classification |

### Sources to add
- **Patil et al. 2026, "...Course-Level Conformal Calibration of Early-Warning Alerts"**, Cineforum 66(S9), https://doi.org/10.66669/cineforum.v66is9.2327, FULL (parts). Unit = course offering. Rule = order statistic of per-offering critical thresholds. Compared with pooled calibration: coverage 0.90 vs 0.57. Reports "the price of the guarantee" as alert load 0.67 vs 0.47. Synthetic only; its real-data protocol is not executed. It lists within-offering normalisation as a planned ablation. **Closest structural twin of claims 1 and 2.** It controls misses and pays in alerts, the mirror image. The venue looks unrelated to the field and quality is doubtful, but the idea is on record.
- **Mirghafori & Heck 2002**, https://doi.org/10.21437/ICSLP.2002-199, FULL. Speaker-dependent thresholds set at a target false-accept rate, from a label-free impostor bank, explicitly so the system behaves consistently across users. Table 4: at FA 1.10% in both systems, FR is 25.43% without and 33.70% with speaker thresholds (before adaptation).
- **Barman et al. 2009**, https://doi.org/10.1145/1592681.1592686, FULL (parts). 350 users; one threshold gives wildly different per-user FP and FN; common, grouped and per-user thresholds compared, with the FP/FN trade-off.
- **Kearns, Roth, Sharifi-Malvajerdi 2019, Average Individual Fairness**, https://arxiv.org/abs/1905.10607, FULL (parts). Individual false-positive rates across many decisions, generalising to new individuals with probability 1-beta, with error/unfairness Pareto curves. This is the conceptual ancestor of "five percent for whom".
- **Sancinetti et al., arXiv 2111.00976**, FULL (parts). EpaDB thresholds from 30 speakers applied to 20 unseen: false corrections 10% / 13% with misses 64% / 41%. A pooled operating point near this one is already published. No matrix row found for it by arXiv ID.
- (Already in the matrix as N05) **Nijat et al. 2026**, https://doi.org/10.3390/app16020647, page read through a summarising tool only. Six L1 groups under one global threshold on L2-ARCTIC, with a parity gap of 0.11 in flag rate. No per-speaker false-alarm rate or recall cost reported.
- **Cao et al., arXiv 2507.16838**, FULL (one passage). States that speaker-dependent thresholds may improve accuracy, citing Kanters.
- Segal et al. 2023, https://doi.org/10.3389/fnins.2023.1184990, ABS plus excerpts. Seizure prediction: Learn-then-Test cut false alarms 92% but missed 4 of 9 seizures. The authors used patient-specific splits, so it is not a new-patient guarantee.

## 3. Search log (43 web queries; paraphrased, all generic)
1-2 exact titles of B16, N10. 3 speaker-dependent threshold + FRR per speaker + recall. 4 GOP z-norm by speaker. 5 conformal + mispronunciation. 6 cross-corpus threshold transfer. 7 client thresholds / Doddington zoo / F-norm. 8 seizure per-patient false alarms, risk control. 9 keyword spotting per-speaker false alarms. 10 hierarchical conformal, new subject. 11 subject-level risk control in medicine. 12 wearable seizure, patient vs generic threshold. 13 personalised MDD threshold 2025-26. 14 MDD fairness, FRR disparity. 15 Neyman-Pearson with groups. 16 per-subject FMR percentiles. 17 Z-norm/T-norm equalising false alarms. 18 dysarthric/child per-speaker FPR. 19 host intrusion per-user thresholds. 20 quantile-of-quantiles federated conformal. 21 fraction of subjects over a false-alarm target. 22 new-hospital specificity guarantee. 23 FR constraints in Dutch CAPT. 24 speaker normalisation of posteriors. 25 deepfake/speaker verification conformal. 26 multi-environment conformal applications. 27 L2-ARCTIC per-speaker tables. 28 arrhythmia per-patient specificity. 29 Learn-then-Test with patients as units. 30 threshold generalisation, ActCost. 31 price of per-user FPR fairness. 32 (extended) MDD, 5% FRR, per learner. 33 (extended) EpaDB per-speaker variability. 34 DPAC-Net. 35 (extended) MDD abstention/guarantee 2026. 36 fall/stress detection per-user calibration. 37 speaker-recognition individual FPR. 38 identity-level false-accept control. 39 subject-wise conformal in EEG/ECG/sleep. 40 per-speaker median normalisation MDD. 41 speaker-specific thresholds GOP. 42 course-level conformal. 43 cross-study sleep coverage. Also: the Semantic Scholar list of papers citing S01 (which surfaced Patil et al.) and OpenAlex/Crossref lookups.

Limits: search was US-indexed and mostly English; Chinese, Japanese and Korean CALL literature and theses are under-covered. The original Doddington (1998) and Auckenthaler (2000) papers were not opened.

## 4. Component table
| Research component | Prior work | Already known | Unknown | Defensible as contribution? |
|---|---|---|---|---|
| Measuring per-learner false-alarm variation | N01, A01 Table 4, Barman | Rates differ widely between individuals; printed for 5 learners | Distribution over ~250 L2 learners and many phones | Weak yes, as descriptive data |
| Speaker-level calibration | S01, S08, Dunn (arXiv 1809.07441), Patil | The exact rule and its guarantee | Nothing methodological | No |
| Per-learner score normalisation | L01, L02, Z-norm family, Mirghafori & Heck | Label-free speaker statistics help detection; direction depends on form | Median centring under a learner-level rule in L2 MDD | Yes, narrow; the best of the three |
| Protection versus recall | Mirghafori & Heck, Barman, Patil, N03 | Protection costs misses | Size in L2 MDD on real data | Yes, as an estimate only |
| Cross-corpus transfer | B07, Sancinetti, F03, C12, B11 | Per-phone thresholds transfer to unseen speakers/L1 with modest cost loss; detectors tested zero-shot | Whether learner-level protection holds across corpora | Yes in principle, but confounded by label rules, recording length and target n of 20/50 |
| Different label definitions | F03 (criteria differ between corpora), A01 (judge strictness) | Labels and strictness change measured errors | Effect on a learner-level budget | Yes, under-used; could be the most original part |
| Application to L2 English MDD | none found with this rule | - | The whole combination | Yes, as application |

## 5. Contribution type and venue
Type: **empirical finding plus application**, incremental. Not method, theory, benchmark or replication. It becomes an evaluation framework only if per-learner reporting code and score files are released.
Venue (my judgement, not evidence): SLaTE or BEA-style workshop realistic; Interspeech borderline and only with a clear, non-obvious RQ2 or RQ3 result; COPA possible as an application paper; ICASSP main, Speech Communication, TASLP or a CALL journal unlikely without a learner study or a stronger technical element.

## 6. Direct answers
1. **Same recall-cost analysis published?** In L2 phone-level MDD: not found. In structure: yes (Patil 2026, synthetic; Mirghafori & Heck 2002, real data, different rule).
2. **Known rule on a new dataset?** Claim 1: yes, essentially. Claim 2: a known rule plus a known kind of normalisation, in an untested combination. Claim 3: a robustness check of the known rule.
3. **Predetermined by the rank construction?** The *sign* of claim 1 nearly is. If more than about 20% of learners exceed 5% at the pooled threshold, the learner rule must raise the threshold, and recall cannot rise. The *size* is not fixed by rank, but follows largely from between-learner spread and ROC slope. In a simple Gaussian shift model (`binorm.py`, my illustration, not data) the loss is 2-8 points for d' 1.5-2.5 and learner SD 0.1-0.5, and 35-47% of learners exceed 5% under pooling. In the same model, perfect centring always wins, so a positive RQ2 is also partly built in when learners differ only by a shift. RQ2 is genuinely open only because the median includes errors and spreads differ. The repository's own simulation already shows both signs, plus 99% protection / 28% recall for high-error learners.
   - "Equal protection" in claim 2 means *same rule*, not same achieved protection. It must be reported as achieved protection too.
4. **Important enough?** Plausible: N03, B07 and Sancinetti all prioritise avoiding false corrections. But no source found justifies 5%, or 80% of learners, and N03 used 10% pooled. Without evidence that learners are harmed above 5%, the numbers are arbitrary; show a curve over several budgets.
5. **Reasonable to call it only an application?** Yes. The honest reply is to concede it and defend the measurements.

## 7. What would strengthen it
- Lead with RQ2 failure modes (weak learners' errors hidden) and RQ3, not with the existence of a cost.
- Report the full cost curve over alpha and delta, not one point.
- Add L01's factors and speaker z-norm as baselines; L01 pushes the opposite way.
- Test sensitivity to labeller strictness, which A01 suggests can mimic learner variation.
- Cite and distinguish Patil, Mirghafori & Heck, Barman and Kearns et al. up front.
- Get B16 and N10 through a library before submission.
