# Literature review: unlabelled speech for phone-level error detection

Search date: 2027-01-01. Evidence status: **LITERATURE_SUPPORTED**; readings marked INFERENCE are ours. Targeted search, not a systematic review: "not found" means not found by the logged queries.
Full records, verification tables and search logs: [SSL and domain adaptation](agent_reports/literature_ssl_uda.md), [self-training and MDD](agent_reports/literature_selftraining_mdd.md). Bibliography: [sources.bib](sources.bib).

MDD = mispronunciation detection and diagnosis. PER = phone error rate; WER = word error rate; recall = share of real errors caught.

**Checks.** Two agents re-opened the sources behind the earlier notes and corrected about 20 statements. The lead matched the titles of all bibliography entries with a DOI or arXiv ID, and re-read the key numbers of Yang M. 2022, San 2024 and Prabhu 2024 in the PDFs.

## 1. Answer

1. **No study was found that uses unlabelled Vietnamese-accented English for MDD**, and none that applies continued pretraining, CORAL/MMD or source-free adaptation to unlabelled learner speech and reports phone-level MDD.
2. Where unlabelled learner speech was tried, **PER improves more reliably than error recall**.
3. Evidence on continued pretraining with 10-30 h conflicts, and all of it is speech recognition.
4. Results on human labels are steadier than results on unlabelled speech.

## 2. Direct evidence

| Study | Setting | Result | Main limit |
|---|---|---|---|
| Yang M. et al. 2022, Interspeech, [doi](https://doi.org/10.21437/Interspeech.2022-11039) | 2.51 h labelled + 17.73 h unlabelled L2-ARCTIC; momentum pseudo-labels | F1 +1.36 and +0.32. Recall 53.93→54.16 and **52.09→51.20** | Unlabelled speech came from the labelled speakers |
| Geng N. et al. 2026, Applied Sciences, [doi](https://doi.org/10.3390/app16052426) | L2 Korean, Whisper, repeated pseudo-label filtering | Second corpus: PER 11.23→7.83 but **missed errors 53.63→57.77%** | Baseline is zero-shot; models picked on the evaluation set |
| Riaz et al. 2026, preprint, [arXiv](https://arxiv.org/abs/2608.22273) | Momentum teacher, L2-ARCTIC | PER lower in 5 of 5 pairs; recall lower in 3 | Unlabelled source not stated |
| Wu and Meng 2026, Interspeech, [doi](https://doi.org/10.21437/Interspeech.2026-856) | Test-time training | F1 80.40→81.54; missed errors 20.97→19.62 | 24 h of labelled learner speech; no control with updates off |
| Kim J. et al. 2024, O-COCOSDA, [doi](https://doi.org/10.1109/O-COCOSDA64382.2024.10800119) | Recognisers vote on labels for L2 English | Abstract reports better PER and F1 | Abstract only; recall unknown |
| Luo et al. 2009, [doi](https://doi.org/10.21437/Interspeech.2009-218); Lee and Glass 2015, [doi](https://doi.org/10.21437/Interspeech.2015-232) | Adapting to the learner | **Stronger adaptation hides errors**; adapting only the aligner was safer | Pre-neural systems |

## 3. Adjacent evidence

| Topic | For | Against |
|---|---|---|
| Continued pretraining | San 2024, [doi](https://doi.org/10.18653/v1/2024.sigtyp-1.13): WER 30.8→25.0 with 10 h. Hsu 2021: small gains at 10 h. Bhatia 2023: about 25% relative with 7-31 h per accent | Paraskevopoulos 2024, [doi](https://doi.org/10.1109/taslp.2023.3328280): worse in 6 of 6. DeHaven 2022: mixed |
| Adapters, LoRA | Bhatia 2023: 22.7% with adapters against 25.1% for full update | LoRA inside pretraining shown only with about 1,000 h |
| Adversarial or moment alignment | Duan and Chen 2020, child speech: PER 74.43→67.19 | Prabhu 2024, [arXiv](https://arxiv.org/abs/2407.03734): Vietnamese speakers 33.7→34.1, slightly worse, but Vietnamese was not an adaptation target there; a codebook method in the same table reached 32.7. Zhao H. 2019: alignment can hurt when label rates differ |
| Test-time entropy | Lowers WER on Vietnamese-accented speech (Kim 2023; Liu 2024) | Rewards the intended word, which is the wrong goal for MDD (INFERENCE) |
| Filtering and calibration | Kahn 2020: filtering helps noisy ASR labels | Ovadia 2019: calibration fitted on source data fails as shift grows. Garg 2022: target accuracy cannot be known without assumptions |
| Layers and normalisation | Pasad 2021, 2023: phone information peaks in middle layers. Liu 2023: centring removes speaker at almost no phone cost | Native speech only |
| Variety | Berrebbi 2023: hours matter more than speakers, above about 260 speakers | Below 260, and with few sentences: **no study found** |

## 4. Evidence on labels

- Vidal et al. 2023, SLaTE, [doi](https://doi.org/10.21437/SLaTE.2023-15): training on learner error labels instead of native phones cut 1−AUC from 0.33 to 0.17 with a frozen encoder. This project already trains on such labels for other first languages.
- Vidal and Ferrer 2026, preprint: 500 phone-labelled utterances came within 5% of 2,500, but only after training on 2,500 utterance-level scores.
- PEDBench 2026, preprint: people re-labelling 100 L2-ARCTIC utterances agreed with the original labels at F1 42. **Benchmark labels are themselves noisy**, so double annotation is needed.
- Disney and Le 2024: 16 Vietnamese learners dropped final /s, z/ 28.4% of the time, ranging from 11.5% to 48.8% by person. Speaker variation is large.

## 5. What transfers to HANU

| Assumption in the literature | HANU |
|---|---|
| Unlabelled speech is varied in content | 129 sentences |
| Gain is measured by WER or PER | The goal is to catch errors |
| Teachers are adequate on the target | Trained without Vietnamese speakers; their kept labels mostly restate the text ([audit](PRIOR_EXPERIMENT_FORENSIC_AUDIT.md), section 4) |
| A labelled target set can confirm the gain | 4 and 11 speakers, none from HANU |

## 6. Strongest sources

Direct: Yang M. 2022; Geng N. 2026; Wu and Meng 2026; Riaz 2026; Luo 2009; Lee and Glass 2015. Adjacent: San 2024; Paraskevopoulos 2024; Hsu 2021; Bhatia 2023; Prabhu 2024; Duan and Chen 2020; Pasad 2023. Labels and evaluation: Vidal 2023; Vidal and Ferrer 2026; PEDBench 2026; Ovadia 2019; Garg 2022.

## 7. Limits

Some method papers were read only as abstracts, as marked in the agent reports and `sources.bib`. Phung et al. 2022, on Vietnamese learners, could not be obtained. An earlier claim of "kappa 0.7-0.85" for L2 labels was not traced to its source and must not be used.
