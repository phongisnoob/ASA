# Self-supervised and unsupervised adaptation for L2 phone-level MDD: verified literature

Date: 2027-01-01. Scope: self-supervised learning (SSL), continued pretraining (CPT), adapters, layer choice, distribution alignment, source-free and test-time adaptation (TTA). Literature only; no training was run.

It checks and extends the SSL and UDA notes in `research/hanu_unlabeled_adaptation/` (`LITERATURE_REVIEW.md` sections 2.1 and 3.1-3.2, `agent1_ssl.md`, `agent2_uda.md`). Self-training is covered only where those notes cite it. BibTeX: `ssl_uda.bib`.

**Terms**
- PER: phone error rate. WER: word error rate. FAR: errors accepted as correct. FRR: correct phones flagged.
- **Direct**: unlabelled target speech used, pronunciation or MDD outcome measured. **Direct (partial)**: a pronunciation outcome, but no unlabelled target speech or no phone-level result. **Adjacent**: ASR, phone recognition or representation analysis. **Indirect**: other tasks. **Speculative**: my reasoning.

## 1. Answer

1. **No study was found that applies CPT, CORAL/MMD, source-free adaptation or TTA to unlabelled L2 learner speech and reports phone-level MDD.** This is "not found in this search", not proof of absence (section 6).
2. **The case against small-data CPT is weaker than the prior notes say.** San et al. 2024 adapted XLSR-128 on 10 h of target-only speech: WER 30.8 to 25.0. Hsu et al. 2021 also report small gains at 10 h. Paraskevopoulos et al. found harm in 6 of 6 cases. Results conflict, and the batch recipe differs widely.
3. **Whether any of this helps or harms error detection is unmeasured.** The nearest direct evidence shows PER and F1 can improve while recall falls.
4. **Pursue:** choice of frozen layer, and speaker or utterance centring, as cheap ablations on cached features. **Defer:** CPT with adapters or LoRA on mixed source and target audio. **Reject for now:** target-only full-encoder CPT, adversarial/MMD/CORAL alignment, and entropy TTA in the scorer.
5. With 4 and 11 Vietnamese evaluation speakers, modest effects probably cannot be resolved. A positive result should be called exploratory.

## 2. Verification of the prior notes

Status refers to the citation **and** the numbers quoted in the notes.

### 2.1 Errors and omissions to fix

| Prior statement | Correction | Source location |
|---|---|---|
| `agent1`: Hsu et al. "is not a small-data result" | **Wrong.** Table 6 tests continued pretraining on 10 min to 960 h. At 10 h target-only, WER goes 23.06 to 21.77 and 28.72 to 27.59 (two fine-tuning sets) | Hsu 2021, Table 6 |
| `agent2`: removing a speaker subspace takes ABX 4.11 to 3.80 "but phone error rises slightly (25.18 to 25.37)" | **Two conditions were merged.** ABX 3.80 is Table 3 (subspace from other speakers). Phone error 25.37 is Table 2 (subspace from the same speakers), where ABX is 3.77 | Liu 2023, Tables 2-3 |
| `agent2`: rescaling after centring hurt, so "centering alone is the safer default" | **Weakly supported.** The paper's text says phone error rises, but its Table 2 shows small decreases for two models and no change for the third | Liu 2023, Table 2 |
| `LITERATURE_REVIEW`: DeHaven and Billa used "36-65 h per language" | **Wrong for Tagalog**, whose set is about 150 h. The range holds for the other three languages | DeHaven 2022, data section |
| `agent1`, `LITERATURE_REVIEW`: Vidal et al. is a preprint | **Published:** SLaTE 2023, 71-75 | doi:10.21437/slate.2023-15 |
| `agent2`: El Kheir et al. is a preprint submitted to ICASSP | **Published:** ICASSP 2024, 12752-12756 | doi:10.1109/icassp48485.2024.10448480 |
| `agent1`: Chen and Rudnicky cited as arXiv only | **Published:** ICASSP 2023 | doi:10.1109/icassp49357.2023.10095036 |
| `agent1`: SOA venue not verified | **Published:** ICASSP 2024 Workshops, 560-564 | doi:10.1109/icasspw62465.2024.10625884 |
| `LITERATURE_REVIEW`: REDAT listed among methods that align unlabelled speech | **Framing.** All 23K h were human-labelled. It is supervised multi-accent training, not unsupervised adaptation | Hu 2021, sections 3-5 |
| SOA: only the CNN-encoder result is given | **Omission.** Ordinary target CPT also helped in the same paper: WER 35.07 to 34.20 | SOA, Table 2 |
| ASR-TRA: only SUTA is quoted (32.11 to 32.59) | **Omission.** SGEM in the same table improved to 31.40, so "TTA fails on Whisper-Tiny" is true of SUTA only | Fang 2026, Table 2 |
| `agent2`: "No speech paper applying Deep CORAL was found" | Still true for ASR/MDD here, but CORAL-type adaptation exists for speaker verification (CORAL+, metadata only read) | doi:10.1109/icassp.2019.8682852 |
| Both: no adversarial adaptation study on learner-type speech with a pronunciation outcome | **Missed:** Duan and Chen 2020 and 2021, child speech, utterance-level scores | Section 3.1 |

### 2.2 Full status table

"Num." = the quoted numbers were found in the paper's own table or text.

| Source | Citation | Num. | Status | Publication |
|---|---|---|---|---|
| Bhatia 2023 | ok | ok | **VERIFIED.** The table/text contradiction noted by `agent1` is real | Interspeech, 10.21437/Interspeech.2023-2192 |
| Paraskevopoulos 2024 | ok | ok | **VERIFIED** | TASLP 32:286-299, 10.1109/taslp.2023.3328280 |
| Fan 2022 | ok | ok | **VERIFIED.** Target labels are used later, so this is not unsupervised adaptation | JSTSP 16(6):1242-1252, 10.1109/jstsp.2022.3200910 |
| Balaji Shankar 2024 (SOA) | venue fixed | ok | **CORRECTED** (venue, omission). The 240 h result is 32.81 in Tables 1-2 but 32.90 in Table 3 | ICASSPW |
| DeHaven and Billa 2022 | ok | hours wrong | **CORRECTED** | Preprint, arXiv 2207.00659 |
| Do 2023 | ok | ok | **VERIFIED** | Interspeech, 10.21437/Interspeech.2023-1091 |
| Hsu 2021 (Robust w2v2) | ok | 66-73% ok | **CORRECTED** (small-data claim) | Interspeech, 10.21437/Interspeech.2021-236 |
| Chen and Rudnicky 2023 | venue fixed | ok | **CORRECTED** (venue) | ICASSP |
| Attia 2024 | ok | ok | **VERIFIED.** Follow-up published at ICASSP 2025, 10.1109/icassp49660.2025.10890830 | Preprint, arXiv 2405.13018 |
| Zaiem 2024 | ok | ok | **VERIFIED** | Preprint, arXiv 2407.00756 |
| Vaessen 2024 | ok | partly | **VERIFIED** for the statement used. The 87.5 s batch diverged under one learning-rate schedule | Preprint, arXiv 2402.13723 |
| Yang M. 2022 | ok | ok | **VERIFIED**, including the derived counts (179 fewer false alarms, 10 more errors caught) | Interspeech, 10.21437/interspeech.2022-11039 |
| Riaz 2026 | ok | ok | **VERIFIED.** PER lower in 5/5 pairs; recall lower in 3, higher in 2. The unlabelled corpus is not identified in the parts read | Preprint, arXiv 2608.22273 |
| Vidal 2023 | venue fixed | ok | **CORRECTED** (venue) | SLaTE |
| El Kheir 2024 | venue fixed | F1, FRR and final PER ok | **CORRECTED** (venue). I did not find the baseline PER of 13.70 in the parts read | ICASSP |
| Luo 2009 | ok | ok | **VERIFIED** | Interspeech, 10.21437/Interspeech.2009-218 |
| Luo 2011 | ok | none quoted | **VERIFIED**, metadata only | IEICE, 10.1587/transinf.E94.D.308 |
| Lee and Glass 2015 | ok | curves only | **VERIFIED** | Interspeech, 10.21437/Interspeech.2015-232 |
| Yang L. 2020 | ok | ok | **VERIFIED** | Interspeech, 10.21437/Interspeech.2020-2033 |
| Peabody 2011 | ok | ok | **VERIFIED** (Table 5.7). Cross-validated vowels only | MIT thesis |
| Ghanipour 2026 | ok | ok | **VERIFIED.** No held-out set and no non-adversarial baseline | NLP4CALL workshop |
| Zhao H. 2019 | ok | theory | **VERIFIED** at abstract and theorem-statement level; proof not checked | ICML, PMLR 97:7523-7532 |
| Sun 2018 | ok | ok | **VERIFIED** | ICASSP, 10.1109/ICASSP.2018.8462663 |
| Hu 2021 (REDAT) | ok | ok | **CORRECTED** (framing) | ICASSP, 10.1109/icassp39728.2021.9414291 |
| Hou 2021 (CMatch) | ok | ok | **VERIFIED** | Interspeech, 10.21437/Interspeech.2021-57 |
| Liu 2023 | ok | merged | **CORRECTED** | Interspeech, 10.21437/interspeech.2023-871 |
| van Niekerk 2021 | ok | ok | **VERIFIED** | Interspeech, 10.21437/interspeech.2021-1182 |
| Kim 2023 (SGEM) | ok | ok | **VERIFIED.** One speaker per L1 | Interspeech, 10.21437/interspeech.2023-1282 |
| Liu 2024 (CEA) | ok | ok | **VERIFIED** (Table 29) | EMNLP, 10.18653/v1/2024.emnlp-main.405 |
| Fang 2026 (ASR-TRA) | ok | ok, incomplete | **CORRECTED** (omission) | Preprint, arXiv 2603.05231 |
| Lin 2022 (SUTA) | ok | none quoted | **VERIFIED** | Interspeech, 10.21437/interspeech.2022-600 |
| MFA documentation | page opened | n/a | **Partly verified.** It confirms speaker adaptation that depends on data per speaker. I did not confirm the exact two-pass wording | Software docs, unpinned |

**COULD_NOT_VERIFY:** El Kheir baseline PER 13.70; any peer-reviewed venue for DeHaven, Zaiem, Vaessen or Attia 2024; exact MFA two-pass wording.

## 3. Shortlisted papers

Same fields for each. "Sections read" is literal. "Code" is a link stated in the paper or seen during this search; "none found" means a text search of the paper showed no link to its own code; "not checked" means no search was made.

### 3.1 Direct and partly direct evidence

**Yang M., Hirschi, Looney, Kang, Hansen 2022. Momentum pseudo-labelling for MDD.** Interspeech. Class: **direct**.
- Task and data: MDD on L2-ARCTIC; 2.51 h labelled, 17.73 h treated as unlabelled, same 18 training speakers; 6 test speakers.
- Method and baseline: wav2vec 2.0 fine-tuned with EMA-teacher pseudo-labels, against supervised fine-tuning alone.
- Result: base model PER 15.52 to 14.69, F1 54.80 to 56.16, recall 53.93 to 54.16. ASR-tuned model PER 14.87 to 14.36, F1 55.10 to 55.42, **recall 52.09 to 51.20**.
- Limits: unlabelled speech comes from the labelled speakers; no seeds or intervals seen. Code: github.com/Mu-Y/mpl-mdd (link stated in the paper; not opened). Read: sections 4-6, Table 1.

**Duan and Chen 2020. Adversarial multi-task feature adaptation for children's speech.** Interspeech, 10.21437/Interspeech.2020-1657. Class: **direct (partial)**, new.
- Task and data: child ASR, pronunciation and fluency scoring. 40 h untranscribed speech from 175 children, plus 100 h of LibriSpeech.
- Method and baseline: a feature adapter trained with gradient reversal in front of a frozen adult acoustic model, against no adaptation and fMLLR.
- Result: PER 74.43 to 67.19 (fMLLR 72.55). Pronunciation classification accuracy up about 9.6% relative, to 47.5%.
- Limits: utterance-level score only, no FAR or recall per phone; DNN-HMM; 12 test speakers; child, not adult L2, speech. Code: none found. Read: sections 2-6.
- Follow-up: Duan and Chen, ICASSP 2021, 10.1109/icassp39728.2021.9413738, aligns per senone. Its abstract claims 7.7% relative ASR error reduction and up to 25.2% relative gains on evaluation tasks. Abstract only.

**Yang L., Fu, Zhang, Shinozaki 2020. Language-adversarial predictive pretraining.** Interspeech. Class: **direct (partial)**.
- Task and data: error detection for Japanese learners of Mandarin; SSL on native speech, detector trained on labelled learner speech.
- Result: bi-GRU recall 40.12 without pretraining, 34.73 with plain pretraining, 44.91 with the adversary. F1 46.37, 42.33, 50.68. One uni-GRU adversarial variant lowered recall further (35.33 to 33.53).
- Limits: the SSL audio is not learner speech. Code: not checked. Read: setup and results.

**Luo et al. 2009 and Lee and Glass 2015. Speaker adaptation in CALL.** Interspeech. Class: **direct**.
- Method: MLLR (Luo) or MAP (Lee) adaptation to the learner, against the unadapted model.
- Result: Luo's recall falls beyond 2 regression classes, and scoring beyond 4 classes is worse than no adaptation. One global transform gave the best score correlation, 0.65. Aligning with the adapted model but scoring with the original was best. Lee: more adaptation frames lowered FRR and raised FAR (curves only).
- Limits: GMM-HMM; Luo used 4 speakers for detection. Code: not checked. Read: Luo in full, Lee results.

**Vidal, Riera, Ferrer 2023. Frozen SSL features for MDD.** SLaTE. Class: **direct (partial)**, no unlabelled target speech.
- Data and method: L2-ARCTIC and EpaDB; frozen encoder with a light head.
- Result: for WavLM+, training the head on L2 error labels instead of native phone recognition cut 1-AUC from 0.33 to 0.17 on both sets. Tuning encoder layers was comparable to not tuning.
- Limits: the encoder-tuning remark has no numbers. Code: s3prl recipe at github.com/JazminVidal/ssl-mispron (labelled temporary; not opened). Read: sections 4-5.

**Riaz et al. 2026. Articulatory multi-task model with momentum pseudo-labels.** Preprint. Class: **direct**.
- Result on L2-ARCTIC: in the plain WavLM pair, PER 14.71 to 14.54 and recall 0.508 to 0.483. In the best model, PER 13.52 to 13.47 and recall 0.511 to 0.524.
- Limits: unlabelled source not identified; single split; no intervals seen. Code: none found. Read: method, sections 4-5.1, Tables 1-2.

**Raissi, Phan, Kurimo 2026. Native-reference geometry.** Preprint, arXiv 2609.28060. Class: **direct (partial)**, new.
- Method: distance of L2 phone features to native phone-class averages in frozen SSL models. No pronunciation labels needed.
- Result: Spearman correlation with speaking proficiency up to -0.5. Intermediate layers worked best: 6 of those tested in WavLM Base+, 12 in WavLM Large.
- Limits: holistic proficiency in spontaneous speech, not phone errors. Code: github.com/aalto-speech/native-L2-coordinate-geometry (not opened). Read: abstract, method overview, layer appendix.

**Lin and Wang 2021.** Interspeech, 10.21437/Interspeech.2021-1005. Class: **direct (partial)**, new. Domain-adversarial training against **noise** for word-level scores of Chinese learners: about +3% correlation and +4% accuracy. Word labels are used. Abstract and introduction read.

**Phan et al. 2025. Finland Swedish.** Preprint, arXiv 2506.01156. Class: **direct (partial)**, new. Trains on 89 h of native speech, with entropy regularisation, temperature scaling and top-k normalisation. Recall 77.5% to 43.2%, precision 17.6% to 29.8%. Changing the output distribution moves the operating point sharply. Abstract and discussion read.

### 3.2 Continued pretraining

| Paper (class) | Data | Method | Baseline to result | Main limits | Code; read |
|---|---|---|---|---|---|
| **San et al. 2024**, SIGTYP workshop, 10.18653/v1/2024.sigtyp-1.13 (adjacent, **new**) | Punjabi 10 h or 70 h unlabelled; 1 h labelled | XLSR-128 CPT, 10k updates, 100 min effective batch, 4 x A100 40 GB | WER 30.8 to **25.0** (10 h target only), 22.2 (70 h), 23.5 (10 h + 60 h Hindi). Unrelated donor languages added nothing | New language, not accent; 1 h of target **labels** used; single run for the 10 h arm | github.com/fauxneticien/w2v2-cpt-transfer (not opened); CPT sections, Tables 1-2, appendix A |
| **Paraskevopoulos 2024** (adjacent) | Greek, 12-99 h | XLSR-53, 20k steps, batch of 4 clips, CNN frozen, source labels only | Target-only CPT worse in **6/6** (e.g. 55.9 to 59.68). Mixed SSL plus source CTC better in 5/6. Target-only SSL inside joint training collapsed (WER 80-99) | One recipe, little tuning | None found; sections IV-IX |
| **Hsu 2021** (adjacent) | 10 min to 960 h target | wav2vec 2.0 base | 23.06 to 22.75 (10 min), 22.25 (1 h), 21.77 (10 h), 18.82 (100 h) | Native English domains | fairseq; nearly all |
| **Bhatia 2023** (adjacent) | 6.6-31.4 h per accent | HuBERT-large; full update or adapters (16% of parameters) | Mean relative WER reduction 25.1% full, 22.7% adapters | 150k steps; source-domain loss not reported; no seeds | None found; full |
| **DeHaven 2022** (adjacent) | 36-65 h, Tagalog about 150 h | XLSR-53, 100k updates | Farsi **30.7 to 32.1**; Georgian 18.7 to 18.5; Somali 51.1 to 50.4; Tagalog 34.6 to 33.1 | Best of 3 seeds; target labels used later | None found; full |
| **Fan 2022** (adjacent) | Child, about 50 h and 240 h | Full update (SAFT) or adapters (DRAFT), wav2vec 2.0 | OGI 2.7, SAFT 2.7, DRAFT 2.5. MyST 17.16, SAFT 17.28, DRAFT 16.70 | Target labels used | github.com/Diamondfan/fairseq; sections IV-VI |
| **Balaji Shankar 2024** (adjacent) | Child, 1-240 h, with 100 h LibriSpeech mixed in | Only the CNN encoder updated | 35.07 to 34.72 (1 h), 34.09 (10 h), 33.14 (100 h). LibriSpeech 5.41 to 5.48 | Small gain at 10 h; base model | None found; full |
| **Do 2023** (adjacent, L2 audio) | 27.1 h L2-ARCTIC | Added to 960 h pretraining from scratch | WER 16.1 to 11.2; British accent 14.4 to 15.0 | Random utterance split, so text and speaker overlap is likely | None found; full |
| **Poncelet 2024**, ICASSP, 10.1109/icassp48485.2024.10446344 (adjacent, **new**) | Common Voice accents | HuBERT-large adapters trained on units "corrected" to a standard accent | English test 12.45 (plain adapters) to 11.71 (K=10); Indian 18.04 to 17.97 | **Explicitly maps accented units to standard ones** | None found; abstract, method, Tables 2-4 |
| **Bagat 2026** (BEARD), ICASSP, 10.1109/icassp55912.2026.11462685 (indirect, **new**) | Air-traffic speech, about 5,400 h unlabelled, 2 h 24 min labelled | Whisper encoder, BEST-RQ loss plus distillation from a frozen teacher | Best 17.17 against 19.54 fine-tuning only | Far more audio than available here | None found; abstract, method part, Table 1 |
| **Wang 2026** (Gumbel-BEARD), arXiv 2606.11429, accepted Interspeech 2026 (adjacent, **new**) | Child speech | As above, learned layer selection | Abstract: 8.21% WER on MyST with Whisper-medium; up to 6% relative gain on adult dialect | ASR only | github.com/Zilai-WANG/Gumbel_Beard (not opened); abstract, sections 3.3-4.5 |
| **Lavechin 2026** (BabAR), Interspeech, 10.21437/Interspeech.2026-1132 (adjacent, **new, phone-level**) | Child phone recognition | Encoder pretrained on 13,000 h child-centred audio against general models | PER 46.2 against 52.2 (XLSR), 55.6 (WavLM), 57.5 (wav2vec 2.0) | Different models, so confounded; about 600 times more audio than available here | github.com/MarvinLvn/BabAR (not opened); model comparison sections |

Also seen:
- Attia 2024: CPT on about 5,235 h, XLS-R with LM 29.02 to 19.37.
- Shaik 2023 (arXiv 2312.07338, abstract): XLSR-128 adaptive pretraining helps language identification.
- Medin et al. 2024 (Interspeech, 10.21437/interspeech.2024-1095): French child phones, WavLM base+ PER 39.2 frozen against 26.1 tuned on 13 h of **labels**. No CPT.
- AraS2P (arXiv 2509.23504) and a 2025 VU Amsterdam master's thesis (W. Kuan) use "continual pretraining" for **supervised** training on text or phone labels. Neither is SSL evidence.

### 3.3 Adapters, LoRA, layers and data composition

- **Xu et al. 2024**, Interspeech, 10.21437/interspeech.2024-1716 (indirect, **new**). LoRA inside the **SSL stage** of mHuBERT with 1,000 h of Mandarin, about 2% of parameters. Resynthesis WER 41.01 to 21.94. English got worse without source data or re-clustering (WER 15.50 and 38.17 in the two adapted systems, 7.94-13.84 after preservation). Read: abstract, Tables 1-3. It shows LoRA SSL can work, but not at 21 h.
- **Zaiem 2024** (adjacent). In *supervised* tuning of XLSR-53, LoRA beat full tuning on English (26.78 against 31.10). On Danish, adapters were far worse (18.85 against 10.99) and LoRA was not (10.37). Read: Table 1 and method.
- **Pasad 2021 and 2023**, ASRU, 10.1109/asru51503.2021.9688093; ICASSP, 10.1109/icassp49357.2023.10096149 (adjacent). Phone information in contrastive models peaks in intermediate layers and falls at the top. In the 24-layer wav2vec 2.0 model, layers 11 and 18-19 were about equally strong. One good layer can beat a learned weighted sum. Read: analysis and results. XLSR-53 was studied; **XLS-R 300M and L2 errors were not**.
- **Liu 2023; van Niekerk 2021** (adjacent). Speaker centring raised CPC-big speaker error from 0.45 to 76.07 with phone error 25.18 to 25.19. Utterance standardisation cut linear speaker accuracy 93.4 to 14.8 and raised linear phone accuracy 75.7 to 77.0, but a non-linear probe still found speakers at 89.0. Predictive-coding models on native speech only.
- **Berrebbi 2023**, ICASSP, 10.1109/icassp49357.2023.10096078 (adjacent, **new**). Hours matter much more than speakers for SSL between about 260 and 2,087 speakers. Below 260 was not tested, nor was text diversity.
- **Whetten 2026**, ICASSP, 10.1109/icassp55912.2026.11463465 (adjacent, **new**). Selecting for acoustic, speaker or linguistic diversity gave no clear gain over random selection; choosing long utterances did. The setting is 1,240-25,000 h, so it says little about 129 sentences.

### 3.4 Alignment and TTA

| Paper (class) | Data | Result | Limits |
|---|---|---|---|
| Sun 2018, DANN (adjacent) | 600 h unlabelled accented Mandarin, 360 h labelled | CER 17.28 to 16.61. Transcribed upper bound 10.60 | Gains shrink once transcripts are added |
| Hou 2021, MMD/adversarial/CMatch (adjacent) | 93.77 h per domain; device and noise | Device WER 26.69: MMD 23.59, adversarial 24.10, CMatch 22.85, self-training alone 22.99 | No accent shift; same texts in both domains. Code: github.com/jindongwang/transferlearning |
| Hu 2021, DAT (adjacent) | 23K h labelled | Unseen accent, normalised WER 1.393 to 1.373 | Supervised |
| **Prabhu 2024**, arXiv 2407.03734, accepted Interspeech 2024 (adjacent, **new**) | HuBERT on Common Voice; L2-ARCTIC zero-shot | **Adversarial training did not help:** average 22.6 to 22.9, Vietnamese 33.7 to 34.1. Accent-specific codebooks: 21.7 and 32.7 | Accent labels used; ASR only. Table 3 and setup read. Code: github.com/csalt-research/accented-codebooks-asr (not opened) |
| Kim 2023, SGEM (adjacent) | L2-ARCTIC, one speaker per L1 | 25.7, SUTA 21.4, SGEM 21.0. Vietnamese 18.5, 15.7, 15.4 | Tiny speaker sample. Code: github.com/drumpt/SGEM (not opened) |
| Liu 2024, CEA (adjacent) | Four Vietnamese L2-ARCTIC speakers | 41.6/18.5/38.1/41.1 to 36.3/15.5/32.9/36.8 | WER |
| Fang 2026 (adjacent) | Whisper-Tiny, L2-ARCTIC | 32.11; SUTA 32.59; SGEM 31.40; theirs 28.21 | Rewards semantic plausibility |

## 4. Method-by-method analysis

Notation: target audio means the 21 h, 158-speaker, 129-sentence set. Fit arguments are **speculative** unless a source is named.

### 4.1 What each SSL objective optimises

| Model | Objective on unlabelled audio | Main consequence here |
|---|---|---|
| wav2vec 2.0, XLS-R, MMS | Mask latent frames; pick the true quantised latent among distractors **from the same utterance** (contrastive loss), plus a codebook-diversity loss | Few sentences mean repeated phone contexts. Small batches are risky (Vaessen). The pretraining heads and quantiser must be available in the checkpoint |
| HuBERT | Mask, then predict offline k-means cluster IDs (cross-entropy) | More stable targets. Clusters from native speech may merge deviant phones into standard ones |
| WavLM | HuBERT-style prediction from noisy or overlapped input | Encourages channel robustness |
| data2vec | Regress the latents of an EMA teacher that sees the unmasked input | Needs a second model in memory and carries a collapse risk |
| BEST-RQ | Predict codes from a frozen random projection and codebook | Cheapest targets; changing XLS-R to it is a new objective, not continued training |

XLS-R was trained on 436K h in 128 languages. MMS reports wav2vec 2.0 models covering 1,406 languages. The target set is about 0.005% of XLS-R's pretraining audio.

None of these losses sees the canonical text, so none *explicitly* pushes an error towards the intended phone. With 129 repeated sentences, however, context predicts the usual phone well. Masked prediction could therefore learn "what normally comes here" and weaken rare deviations. No paper tests this.

### 4.2 Verdicts

**Frozen-layer selection: PURSUE**
- Uses unlabelled audio: no. Layer choice needs labelled development data.
- Assumption: some fixed layer keeps realised-phone detail across speakers.
- Fit: strong. It is cheap with cached features, and the encoder cannot erase errors it never sees adapted. Pasad and Raissi favour intermediate layers; no XLS-R/L2-error study was found.
- Guardrail: select with nested, speaker-disjoint folds on the labelled L2 data, never on the Vietnamese sets. Report the whole layer curve.

**Speaker or utterance centring/standardisation: PURSUE as an ablation**
- Objective: none. Subtract the mean per speaker or utterance (optionally scale).
- Assumption: speaker and channel effects are mostly an additive offset. Liu and van Niekerk support this on native speech.
- Fit: moderate. One shared shift has low capacity, which matches Luo's finding that global transforms were the safe ones. Short utterances let sentence content leak into the mean; fixed texts make speaker means comparable, which helps.
- Guardrail: estimate the mean from sentences other than the scored one, or call it transductive. Refit the head under the same transform.

**CPT with adapters or LoRA, mixed source and target audio: DEFER**
- Objective: the encoder's own SSL loss, with only small modules trainable.
- Assumption: the shift is in acoustics and accent, and lower masked-prediction loss improves phone separation.
- For: San, Hsu and Bhatia at about 10-30 h. Against: Paraskevopoulos, and Farsi in DeHaven. San used a 100 min effective batch and Paraskevopoulos 4 clips, so batch size is a plausible but unproven reason for the conflict.
- Against here: new-language gains (San) need not carry over to L2 English, which English SSL already covers; text variety is very low; the outcome is unmeasured for MDD; LoRA SSL evidence uses 1,000 h.
- If one bounded run is made, all of these are needed: (a) the frozen baseline with equal head training; (b) a **source-audio-only** SSL arm; (c) evaluation speakers excluded from SSL audio; (d) held-out sentences; (e) at least 3 seeds; (f) a stop rule on codebook perplexity and source PER.

**CPT, target-only, full encoder: REJECT**
- It removes the two protections with the best support (frozen weights and source audio).
- San shows it *can* work with large batches, so the reason is risk and compute, not proof of failure.

**CNN-encoder-only SSL (SOA): DEFER, low priority**
- Assumption: the mismatch is low-level, such as microphone or room. That suits browser recordings. Gain in the source paper was about 1 WER point at 10 h.

**Adversarial alignment (DANN): REJECT**
- Objective: task loss minus a domain-classifier loss through gradient reversal.
- Assumption: P(phone | feature) is shared and label distributions match. Zhao et al. show a trade-off when they differ. With 12 fixed texts, phone frequencies differ from the source by design.
- If the domains are native and L2, the accent, including errors, is the signal being removed. Yang L. and Duan show invariance can help, but not with unlabelled adult L2 speech and phone-level errors. Prabhu found no ASR benefit on Vietnamese-accented English.
- Possible later exception: channel as the domain, within L2 speech only.

**MMD and CORAL: REJECT**
- Objective: match kernel mean embeddings (MMD) or covariances (CORAL) of source and target features.
- Same label-shift problem. Class-conditional versions (CMatch) pull frames *believed* to be a phone towards the source version of it, which is the move that hides substitutions. Self-training alone matched most of CMatch's gain. No CORAL study for ASR or MDD was found.

**Source-free adaptation and entropy TTA: REJECT in the scorer**
- Objective: minimise output entropy on the test utterance (SUTA adds class-confusion and temperature terms; SGEM uses a sequence-level entropy).
- Assumption: confident means correct. MDD breaks it, because ambiguous frames can be the evidence of an error.
- WER gains on Vietnamese-accented speech are real. They reward recovering the intended word.
- It also changes scores per utterance, which undermines a fixed calibrated threshold, and needs backpropagation at inference.

**Adapting the aligner only: KEEP if already present**
- Luo 2009 is direct support: align with the adapted model, score with the original.

### 4.3 Decision metric

- Primary: error recall (1 - FAR) at a fixed false-rejection rate, with the threshold set on development speakers, and speaker-level bootstrap intervals.
- Also report recall by error type and the change in margin for true errors and correct phones separately.
- Reject any method whose true-error margin moves towards "correct", even if PER, F1 or AUC improves.

## 5. Speakers, hours and prompts

- 158 speakers is below the smallest speaker count Berrebbi tested (about 260), so the "speakers matter little" result is an extrapolation.
- 21 h sits in the range where CPT results conflict.
- **No study was found on SSL with few distinct sentences.** Random masks over 129 sentences give repeated phone contexts, so effective variety is lower than the hours suggest. This is speculative and is the main reason for caution.

## 6. Search log

Sources: web search, arXiv API (newest first), Crossref, ISCA Archive, PMLR, ACL Anthology. Searched on 2027-01-01. Query wording below is condensed.

| Query topic | Outcome |
|---|---|
| CPT + wav2vec2/XLS-R + unlabelled L2 + mispronunciation (2025) | No direct hit |
| SSL continued pretraining + non-native + phone error rate + MDD (2026) | No direct hit |
| UDA + mispronunciation + adversarial/MMD (2024-25) | No direct hit |
| TTA/source-free + pronunciation assessment | No direct hit |
| Speaker diversity against hours in SSL | Berrebbi, Whetten |
| Dysarthric and child phone recognition + CPT | BabAR, Medin; no small-data CPT with phone metrics |
| CPT + L2-ARCTIC + phone error rate + LoRA | No direct hit; Poncelet |
| LoRA + SSL objective + unlabelled target | Xu 2024 only |
| Layer-wise + XLS-R + L2 pronunciation | Raissi 2026; no XLS-R error-level study |
| Vietnamese learners + English + unlabelled/SSL | No direct hit |
| arXiv: mispronunciation x unlabelled/SSL; x domain adaptation/CPT; x TTA/adversarial/LoRA/adapter | 3, 1 (AraS2P) and 10 hits; none direct beyond Yang M. |
| arXiv: pronunciation assessment x adaptation/pretraining/unlabelled | 5 hits, none direct |
| arXiv: non-native x phone recognition x SSL; UDA x speech x phoneme/accent/L2 | 2 and 2 hits, none direct |
| arXiv: CPT x speech; LoRA/adapters x SSL x accent/child/dysarthric | 40 and 22 listed, titles screened |
| arXiv: CPT x phoneme; source-free x accent; domain adaptation x phone recognition x SSL | AraS2P only; 0; 0 |
| arXiv: SSL x L2 x unlabelled | Yang M. 2022 only |
| arXiv: Vietnamese x mispronunciation; CORAL x speech | 0; irrelevant hits |
| arXiv: SSL x lexical diversity of prompts | 0 |

Limits: Google Scholar, IEEE Xplore full text and Semantic Scholar were not searched. The DBLP site returned a bot check, so it was not used. Many 2026 papers were screened by title only. Tables were mostly read from extracted PDF text; the Liu 2023 and Riaz 2026 tables were checked as images.

## 7. Unresolved questions

1. Does small-data CPT change recall on *human-confirmed* L2 errors, in either direction?
2. Does SSL on 129 sentences memorise prompts or recording conditions? A held-out-sentence arm would show this.
3. Does large-batch CPT explain San against Paraskevopoulos? No paper isolates it.
4. Which XLS-R 300M layer best keeps realised-phone detail in L2 speech?
5. Does centring remove any accent evidence that helps detection? El Kheir found L1 information useful (F1 55.81 to 57.40).
6. Does the XLS-R checkpoint in use include the quantiser and projection heads needed for CPT? Not checked.
7. How large an effect can 4 and 11 evaluation speakers resolve? A power simulation should precede any training run.
