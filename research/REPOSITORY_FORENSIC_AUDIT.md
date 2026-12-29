# Forensic audit: repo, số liệu và thí nghiệm HANU

Ngày 2026-12-29. Code được audit: `origin/asa-full` tại `137aebc`. HANU: `origin/feat/hanu-full-finetune` tại `d5c3f02`. Các bảng chi tiết (mục 4–10) viết bằng tiếng Anh, do hai subagent đọc code; lead đã kiểm tra lại những điểm liệt kê ở mục 3.

Trạng thái: **implemented** (có code, đã đọc), **partial**, **missing**, **unverified** (chỉ có tài liệu nói, hoặc artifact nằm ngoài Git), **risky** (không hợp lệ hoặc có rủi ro về khoa học). "Implemented" không có nghĩa là đầu ra chính xác.

Ký hiệu đường dẫn: mục 4–5 và 8 dùng `M2/` = `modules/m2/src/asa_m2/`, `M3/` = `modules/m3/src/asa_m3/`, `S/` = `scripts/multidataset/`, `R/` = `docs/reports/`. Mục 6 tính từ `modules/m4/src/asa_m4/`. Mục 7: `FT/` = `experiments/hanu-full-ft/code/07-hanu-full-ft/`, `AD/` = `experiments/hanu-full-ft/code/07-hanu-adaptation/`.

## 1. Bản đồ tổng quát

| Phần | Implemented | Partial | Missing | Unverified | Risky |
|---|---|---|---|---|---|
| M2 | Chuẩn hóa, G2P, từ điển, QC TextGrid, schema chặt | Provenance (không có hash của acoustic model) | Độ tin cậy căn chỉnh; đánh giá biên âm | Phiên bản MFA của dữ liệu nghiên cứu; Qwen | `success` không phát hiện trôi; biến thể canonical do aligner chọn từ audio người học |
| M3 | Hai mô hình, ghim SHA, xuất posterior, chặn người test | Contract NPZ | Teacher và nhãn giả (chỉ có ở nhánh HANU); kiểm tra trùng văn bản | Mọi số PER | Loại cả câu vì một nhãn không chắc; chọn tầng 18 trên chính 4 người test |
| M4 | Margin, căn chuỗi, thay/bỏ âm, ngưỡng, Platt, isotonic, selective | Thêm âm; gộp mức từ; risk-coverage | Điểm câu và người nói | | `uncertain` gộp bốn nguyên nhân; "forced" thật ra là chấp nhận khi từ chối |
| HANU | Kiểm kê, chia người nói, teacher, năm cấu hình, bootstrap | Tái lập | **Nhãn của người** | | So sánh C − B bị nhiễu; đổi quy tắc chọn epoch sau khi xem test |

**Rủi ro lớn nhất, xếp theo ảnh hưởng tới paper:**

1. HANU không có nhãn âm vị của người. Mọi độ chính xác trên HANU đều chưa biết.
2. Chỉ có 4 người Việt với nhãn lỗi do chuyên gia (L2-ARCTIC) và 11 người mà lỗi do dự án suy ra từ phiên âm (GMU).
3. 449/466 câu test LOSO có cùng văn bản với câu train. Một bảng đếm không nghe audio gần ngang các hệ phát hiện trên câu đã gặp.
4. Tầng 18, LayerNorm và blank bias được chọn trên chính bốn người test.
5. 22,3% câu của người Việt và khoảng 55% mục của EpaDB bị loại, thường là phần khó.
6. Kết quả không tái lập được chỉ từ Git: điểm từng âm, checkpoint và dữ liệu nằm ngoài.

## 2. Branch và lịch sử

| Branch | So với `asa-full` | Quyết định |
|---|---|---|
| `feat/hanu-full-finetune` (`d5c3f02`) | ahead 1, behind 67, gốc chung `c55e62e` | Chỉ đọc, không merge |
| `main` | 3 commit riêng, không có gốc chung | Bản M2 ban đầu, không cần gì thêm |

Commit HANU chỉ thêm 49 file dưới `experiments/hanu-full-ft/`. `modules`, `apps`, `contracts`, `tools`, `tests`, `docker` giống hệt nhau giữa `c55e62e` và `137aebc`, nên code HANU không xung đột API với code hiện tại. Phần đáng lấy về sau: chia theo người nói, kiểm tra leakage, `pseudo_labels`, bootstrap ghép cặp, luật lùi OP2, `ws6_human_iaa.py`. Không lấy: notebook, đường dẫn cứng, đoạn thay hàm M4 lúc chạy.

## 3. Lead đã tự kiểm tra

| Điều kiểm tra | Cách kiểm tra | Kết quả |
|---|---|---|
| Quan hệ branch | `git rev-list` và GitHub compare API | HANU ahead 1, behind 67, gốc chung `c55e62e`, 49 file |
| CI trên GitHub | check-runs API cho `66528b6` | 11/11 job đạt |
| Trùng văn bản LOSO | Tính lại từ `data/splits/vietnamese_loso_folds.json` | 110/113, 120/125, 106/110, 113/118; tổng 449/466 |
| Báo cáo 08/12 bị thay bởi 10/12 | Đọc cả hai báo cáo | Đúng. Bản 10/12 tự nêu rủi ro chọn cấu hình trên tập test |
| Hiệu chuẩn LOSO dùng người đã train M3 | `loso_runner.py`:755 và mục 3 phần giới hạn của báo cáo 10/12 | Đúng |
| "Forced" = từ chối thì chấp nhận | `evaluator.py`:250–258 | Đúng, code có ghi chú |
| Từ chỉ có lỗi thêm âm vẫn có thể là `all_correct` | `word_aggregator.py`:34–57 | Đúng |
| 158 người, 21,4 giờ, 110/24/24, 0 nhãn | Artifact trên nhánh HANU | Đúng. Phần dùng được là 21,06 giờ |
| Đổi quy tắc chọn epoch sau khi xem test | Báo cáo HANU mục 2.4 | Đúng |

Kiểm tra phần mềm ở local (Windows, Python 3.12.10, tại `137aebc`): ruff và mypy đạt; pytest M2 604 đạt/3 bỏ qua, M3 149/8, M4 318/0, `scripts/tests` cùng `tools/tests` 432/2 và 2 xfail. CI dùng MFA giả và không có trọng số thật, nên các kết quả này không nói gì về độ chính xác của mô hình.

## 4. M2: chuẩn hóa, G2P, căn chỉnh

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| Text normalisation | implemented | M2/normalization/text_normalizer.py:29,148-170 | Numbers get one cardinal reading, warning only (:246-269): "1999" may not be what was read |
| Unsupported tokens (URL, acronym, 3D) | implemented | text_normalizer.py:212-215,289-295; removed from `.lab` text :128-130 | Block the sample by default; not guessed |
| G2P: custom lexicon, CMUdict 1.1.3, optional eSpeak | implemented | M2/g2p/engine.py:3-8,185-214; modules/m2/requirements.txt:5; eSpeak off in modules/m2/configs/g2p.yaml:26 | General American canonical only |
| Pronunciation variants | risky | kept unselected: M2/g2p/variants.py:39-59, engine.py:234-251; chosen after MFA as `alignment_match`: M2/alignment/exporter.py:225-240 | The aligner, using learner audio, picks the "canonical" target. An error that equals another listed variant can disappear from the target. Ambiguous matches give only an info flag |
| Stress | implemented | kept in dictionary M2/audio/corpus.py:247-262; stripped for identity M2/phonemes/inventory.py:311-330 | No stress assessment possible downstream |
| Inventory CMU-39 v1.0.0, IDs 1-39, blank 0 | implemented | inventory.py:66-183 | No glottal stop, unreleased stop, aspiration or tone; schwa merged into AH (R/espeak_arpabet_mapping.md, "Information loss") |
| OOV policy | implemented | g2p.yaml:29; corpus.py:314-326,340-352; engine.py:291-306 | Default raises. If switched off, samples go to an `excluded` list: selection effect, but recorded |
| MFA wrapper (legacy, 3.4.x) | implemented | configs/alignment.yaml:9-33; M2/alignment/mfa_adapter.py:142-150,392 | beam/retry_beam null = MFA defaults 10/40 |
| MFA version used for the research data | unverified | 3.4.3 for the 134 added utterances per R/m3_m4_v3_phase1_gate_2026-12-11.md:16 and environment-mfa.yml:6; **3.4.4** for the 466 per modules/m3/docs/m3_vietnamese/reproduction_commands.md:95; "never run" per docs/mfa_setup.md:9,22,39 | Conflicting statements; eval_600 may mix two MFA versions. M2 records are not in Git, so not resolvable here |
| Acoustic model provenance | partial | name only, no version or SHA: M2/pipeline.py:94-99; model null in alignment.yaml | `english_us_arpa` cannot be pinned from a record |
| Alignment repeatability | risky | "MFA dithers its features, so neither `mfa align` nor the worker is exactly repeatable": apps/services/README.md:22-25 | Boundaries, and so M4 frame evidence, vary between runs; no sensitivity result was found in M2/M3 |
| Service vs research alignment | risky | service beam 100/400 + kalpy worker: apps/services/m2_service.yaml:9-15, mfa_worker.py:1-20,72; research CLI uses defaults | Research metrics do not describe the deployed aligner path |
| Worker equals `mfa align` | unverified | claim on 40 recordings: apps/services/README.md:23-25 | No artifact or script located |
| Drift reported as success | risky | m2_service.yaml:2-5 (69 s file drifted up to 7 s "while still reporting success"); admitted in modules/m2/docs/research_limitations.md:11 | Fixed for the service only by a wider beam; QC still has no check for it |
| TextGrid structural QC | implemented | M2/alignment/validator.py:30-103; quality.py:85-123; thresholds alignment.yaml:51-54 | Duration mismatch over 0.05 s and odd durations are warnings |
| Meaning of `status: success` | risky | exporter.py:290-293 | Only "no error-level flag": short phones, label mismatch, `word_without_phones`, missing phone tier can still be success |
| Alignment confidence | missing | only categorical flags/counts: exporter.py:297-316 | No likelihood or score is exported; M4 cannot weight by alignment quality |
| Boundary accuracy | missing | tool exists quality.py:163-201; "No experiment has been run": modules/m2/docs/research_limitations.md:16 | Tool also fails files whose label sequences differ, i.e. those with learner errors |
| `realized_phone` always null | implemented | M2/schemas.py:185-195; modules/m2/docs/data_contract.md:52 | Correct: canonical phones are not presented as truth by M2 |
| `canonical_target_phone` null on mismatch | implemented | exporter.py:263-280 | Warning only; consumers must handle null |
| Output schema 1.0 strict; contract copy | implemented | schemas.py:39-40; contracts/m2/sample_record.schema.json is byte-identical to modules/m2/docs/schema copy (cmp) | Config copies in `configs/` and `resources/` also identical (8/8) |
| Audio canonicalisation 16 kHz mono PCM16, SHA checks | implemented | M2/audio/resampler.py:48-59,85-88; corpus.py:530-543 | |
| Provenance record | partial | M2/provenance.py:17-46 | Version, config fingerprint, inventory, inputs; no git commit, no acoustic-model hash |
| Qwen aligner | unverified | M2/alignment/qwen_adapter.py; limitations.md ("not loaded, not run") | Live test skipped |

**Silent failures in M2:** drift inside a "success" file; variant chosen from learner audio; `success` with a missing phone tier; `include_quality_flags: false` hides flags (exporter.py:325).

## 5. M3: mô hình và nhãn

There are two different models. They must not be described as one.

| | A: frozen (default, `7c19bf8`) | B: fine-tuned "v3" (experimental) |
|---|---|---|
| Encoder | `facebook/wav2vec2-xls-r-300m` rev 1a640f32..., SHA d5e49057... | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` rev 2c733782..., SHA 04366b6c... |
| Pretraining | self-supervised XLS-R | XLSR-53 already fine-tuned for phone recognition on eSpeak labels |
| Representation | layer 18, per-frame LayerNorm, `Linear(1024,40)` | last layer, 40-class head warm-started from IPA rows |
| Trained | 41,000 head parameters | all transformer layers (Zero-VN) or top 6 (VN-Adapted); CNN frozen |
| Pins | M3/artifacts.py:16,26; docs/model.md:5-11 | artifacts.py:21-27; S/colab_finetune_encoder.py:30-41; docs/model.md:34-44 |

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| Model A | implemented | M3/model.py:22-31,58-90; modules/m3/configs/m3_vietnamese.yaml:2-8 | configs/m3_stage1.yaml:3 leaves `revision: null` |
| Model B | implemented | M3/raw_training.py:101-137; runtime load M3/inference.py:88-96 | README.md:41,186-191 describes only A |
| Pins checked at load | implemented | S/colab_finetune_encoder.py:76-78; inference.py:44-71; feature_cache.py:37-46 | |
| Head warm-start map | implemented | raw_training.py:73-98; 51 standard, 20 ambiguous entries in resources/espeak_ipa_to_arpabet.json | |
| Inventory 39 + blank equality across M2/M3/M4 | implemented | M3/inventory.py:33-60 | |
| Frame timing (20 ms step, 25 ms field) | implemented | M3/timing.py:24-62 | Unpadded offset; last centre can move through clipping |
| MFA times in M3 training | implemented | not used: CTC targets are label sequences, raw_training.py:182-207, cached_training.py:267-269 | MFA times enter only in M4 (modules/m4/src/asa_m4/acoustic/frame_mapper.py:78-90), where unmeasured boundary error matters |
| Labels = manual perceived phones | implemented | M3/annotations.py:19-50; guard S/make_training_splits.py:67-68; raw_training.py:241 | Canonical labels are not used as training truth. Phones without a tag are treated as `reviewed_correct` (:26-30) |
| Whole-utterance exclusion (Vietnamese) | risky | M3/dataset.py:83-114; 134/600 = 22.3% dropped for 159 `*` + 3 `err` labels: R/m3_diagnosis_2026-12-08.md:50-63; THV 26.7%, PNV 16.7% | Biased to clear speech. eval_600 later restores all 600 for scoring, training stays filtered |
| EpaDB exclusion | risky | data/splits/multi_dataset/dataset_counts.json: 1,434 kept, 1,767 excluded, 1,702 quarantined; map M3/datasets/phoneme_maps.py:91-120 | About 55% of listed items lost, mostly non-English realisations (O, A, BH, E). "EpaDB test" is the English-like remainder |
| Buckeye exclusion | risky | dataset_counts.json: 3,872 kept, 23,979 candidate segments excluded; 9,320 `tq` counts; phoneme_maps.py:223-241 | Excluding glottalised /t/ is reasoned, but native coda /t/ variation is under-represented |
| Phone merges, inconsistent flap | risky | flap to T in TIMIT/Buckeye (phoneme_maps.py:59-60,217), but quarantines in EpaDB (DX 252) and GMU (:173); AX to AH (:114-115); GMU implosives to B/D, retroflex to D/S (:161-162) | Same sound gets different labels by corpus; Vietnamese-typical implosives become "correct" B/D |
| speechocean762 "verified" rows | risky | M3/datasets/adapters.py:205-222: canonical copied as actual when all experts score 2; 374 of 5,000 | The one place where canonical becomes "actual". Role is calibration/test, never M3 training (datasets/splits.py:57-58) |
| Gold definition changed | risky | R/m3_m4_v3_phase1_gate_2026-12-11.md:42: old and new M4 gold differ on 694/15,484 phones (4.5%) | Results on 466 before and after this are not like-for-like |
| `<UNK>`/`err` in PER reference | risky | S/eval_finetuned_per.py:8-9: `err` phones left out of the eval_600 reference | Any phone the model outputs there is scored as an insertion |
| Teacher models / pseudo-labels | missing | no teacher or distillation code by `git grep` on this branch | Exists only on the HANU branch |

### M3: huấn luyện, LOSO, chọn cấu hình

| Fold | Test | Train and validation speakers | Train / val / test utt. | Test utt. whose prompt is in train | Val utt. whose prompt is in train |
|---|---|---|---|---|---|
| 1 | HQTV | PNV, THV, TLV | 311 / 42 / 113 | 110 | 40 |
| 2 | PNV | HQTV, THV, TLV | 300 / 41 / 125 | 120 | 37 |
| 3 | THV | HQTV, PNV, TLV | 313 / 43 / 110 | 106 | 39 |
| 4 | TLV | HQTV, PNV, THV | 306 / 42 / 118 | 113 | 41 |
| All | | | | **449/466 (96.4%)** | 157/168 (93.5%) |

Computed by this audit from data/splits/vietnamese_loso_folds.json by matching `arctic_xNNNN` IDs.

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| Test speaker excluded | implemented | M3/loso.py:121-136,166-197; S/audit_leakage.py:89-101 | |
| Prompt overlap | risky | table above; no text check in loso.py, datasets/splits.py:82-112 or audit_leakage.py | Speaker-independent, **not** text-independent. A CTC encoder and a text-only prior can both benefit |
| Validation speakers | risky | 12% of the *training* speakers' utterances: loso.py:166-179,215 | Early stopping sees no unseen speaker |
| Epoch selection, model A | implemented | lowest val PER, tie by val loss: M3/cached_training.py:341-343; patience 5, max 100 | Test not read |
| Layer 18 / LayerNorm / blank bias choice | risky | mean validation PER over all 12 runs: R/m3_diagnosis_2026-12-08.md:65-79; admitted "risk of choosing configuration on the test set": R/m3_m4_loso_rerun_2026-12-10.md:86 | Each test speaker is a validation speaker in the other three folds: no outer loop is free of selection |
| Hyperparameters, model A | implemented | AdamW 1e-3, wd 1e-4, batch 1, clip 1.0, seeds 42/52/62: m3_vietnamese.yaml:13-25; cached_training.py:267-269 | |
| Config keys without effect | partial | batch_size, gradient_accumulation_steps, mixed_precision not read in cached_training.py; `reject_uncertain_labels` not read anywhere in Python | Config suggests controls that do not exist (rejection is unconditional) |
| Hyperparameters, model B | implemented | raw_training.py:44-67: 15 epochs, head 2e-4, top 4e-5, decay 0.92, wd 0.01, entropy 0.01, Buckeye 37.5% | `--config-json` accepts unknown keys silently (colab_finetune_encoder.py:80-81) |
| Speaker guard, model B | missing | raw_training.py:232-256 filters by `split` only | Relies on the CSV being right; model A enforces it in code (cached_training.py:102-121) |
| Infeasible CTC targets | risky | model B `zero_infinity=True` (raw_training.py:115,199), no count; model A raises (`validate_target`) | Too-short utterances contribute zero loss silently |
| Two selection protocols for VN-Adapted | risky | PER on VN training speakers gives lambda 0.1, PER 19.50: R/m3_m4_v3_phase2b_gate_2026-12-11.md:47; AUC on EpaDB dev gives lambda 1.0, PER 20.03: R/m3_m4_v3_phase3_gate_2026-12-11.md; retrain 20.10: R/v3_dual_path_retrain_2026-12-15.md | Three numbers for "the same" model. State the protocol with every number |
| EpaDB dev reuse | risky | same 10 speakers choose checkpoint, temperature and fit the `epadb_only` calibration: phase3 gate setup items 1-3 (lines 13-24) | Calibration quality on dev is optimistic; test speakers are separate |
| LOSO checkpoint SHAs pinned | implemented | modules/m4/src/asa_m4/evaluation/loso_runner.py:67-127; R/v3_dual_path_retrain_2026-12-15/selected_checkpoints.json | Hashes in Git, files are not |
| Checkpoint metadata and restricted load | implemented | cached_training.py:347,355; M3/checkpoint_io.py:12-29 | S/train_m3_multidataset.py:146 uses `weights_only=False` (own files) |
| Decoding | implemented | greedy CTC: M3/ctc.py:20-32 | No LM or beam |
| Posterior export v1 | implemented | M3/export.py:16-63; inference.py:288-362 | Labelled uncalibrated. Temperature only recorded when not 1 (:354-356) |
| Export contract | partial | contracts/m3/m3-metadata.schema.json:44 `additionalProperties: true`; NPZ not covered: contracts/m3/README.md:11-13 | |
| PER metric | implemented | M3/metrics.py:25-55 | Seed SD reported over 4 speakers is not a population interval |

M3 PER figures (**unverified** here: reports only, predictions and checkpoints outside Git): model A 24.35% +/- 1.64 over 12 runs on 466 utterances (R/m3_m4_loso_rerun_2026-12-10.md:27). It replaces the 26.82% of 2026-12-08 (layer 18, no LayerNorm); 70.60% was the older last-layer, 30-epoch run.

## 6. M4: bằng chứng, chẩn đoán, hiệu chuẩn

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| GOP-like evidence | implemented | `acoustic/segment_scorer.py`:65-94. `log(mean P(target)+eps) - log(mean P(best competitor)+eps)`; competitor = highest-mean non-target, non-blank phone; eps 1e-8 (`default.yaml`:56); primary score `mean_log_margin` (:57) | Posterior mean includes blank frames. Not a published GOP (docstring line 3) and not a probability; do not call it "GOP" unqualified |
| Peak margin | implemented, doc mismatch | `segment_scorer.py`:95-98 picks its own peak competitor; docstring line 11 says same competitor | Documentation error; secondary feature |
| Temperature | implemented | `acoustic/posterior_processor.py`:113-121 | |
| Alignment-to-frame | implemented | `acoustic/frame_mapper.py`: intervals, overlap-weighted 69-85; centres, unit weight 87-92; margin/offset 45-59 | One frame is enough (`default.yaml`:48). MFA boundary error goes straight into the score |
| Too few frames / no interval | implemented | `detection/phone_scorer.py`:87-105, 111-124 | Becomes `not_evaluated`; see evaluation rows |
| Sequence alignment | implemented | `diagnosis/sequence_aligner.py`:58-105; match 0, sub/del/ins 1 (`default.yaml`:62-65); ties diag > del > ins (:85) | Uniform costs, no phonetic similarity: diagnosis is ambiguous for adjacent errors |
| Substitution / deletion | implemented | `detection/substitution_detector.py`:16-22, `deletion_detector.py`:12-18; final label `diagnosis/error_classifier.py`:178-191 | Deletion can come only from the decoded CTC sequence, never from the acoustic score |
| Insertion | partially implemented | `insertion_detector.py`:22-37, always `uncertain` (`pipeline.py`:379-383); opt-in combiner `insertion_scorer.py`:136-189, needs `combiner_path` (`pipeline.py`:396-400) | Combiner uncalibrated (252-277), confirmed on 38 positive gaps only |
| Uncertain triggers | implemented, risky | `error_classifier.py`: uncalibrated 122-123; score in band 168-169; score correct vs decode error 171-174; score error vs decode match 182-183; type undetermined 192 | One label mixes at least four causes; only the band is statistical uncertainty |
| Decision rule | implemented | `schemas/calibration.py`:45-65; checkpoint scope check `calibration/scope.py`:25-62 | Unscoped artifacts are accepted |
| Thresholding | implemented | `calibration/threshold_optimizer.py`:10-60 (F1, Youden), 63-102 (recall at FRR cap; raises if infeasible) | OP2 is a dev-set cap, not a guarantee on new speakers |
| Calibration methods | implemented | `calibration/calibrator.py`: Platt 91-124, isotonic 127-167, per-phone threshold 179-200 (n>=30, >=5 per class) | |
| Method / band selection | implemented, risky | Speaker-grouped CV 250-304; `auto` 336-385 (simplest within 0.01); band = OOF margin quantile maximising selective F1 with coverage floor 222-247 | Selected by F1/recall, not ECE/NLL/Brier. Final threshold fitted in-sample |
| LOSO calibration set | scientifically risky | `evaluation/loso_runner.py`:755-757: dev = 3 other speakers = the training speakers of the same M3 checkpoint | Dev scores are in-sample for M3, so thresholds are biased. Test speaker stays unseen. Alternative without this flaw: `evaluation/disjoint_calibration.py`:25-71 |
| LOSO settings | implemented | `loso_runner.py`: 466/134 hard-coded 34-35; CV 3, band tuned, coverage >= 4/5, max FRR 5% 680-695 | Differ from `calibration.yaml` defaults (CV 5, no band tuning): cite the LOSO settings |
| Selective prediction | implemented | `evaluation/evaluator.py`:90-112: decided phones only, coverage reported :103 | Always report coverage with it |
| Risk-coverage / AURC | partially implemented, risky | `evaluator.py`:121-134 drops conflict and missing phones; max gold coverage field :159; confidence = distance to threshold | AURC describes a subset, not all phones |
| "Forced" evaluation | implemented, name misleading | `evaluator.py`:245-258: uncertain, not evaluated and missing all count as "correct" | It is accept-on-abstain: FAR inflated, FRR deflated. Not a forced decision |
| FAR/FRR/F1 | implemented | `evaluation/metrics.py`:38-61 (FAR 59, FRR 60) | Same denominators on different phone sets in the two modes |
| AUC / AP | implemented | `evaluator.py`:274-296, `metrics.py`:64-99 | Scorable phones only |
| Diagnosis accuracy / DER | implemented, conditional | `evaluator.py`:299-314 | CD/DE count only gold substitutions predicted as substitution; accuracy over all gold substitutions is a separate field. State which one |
| Word aggregation | partially implemented | `diagnosis/word_aggregator.py`:10-60, rules only | A word with only an insertion can be `all_correct` (34-43, 56) |
| Utterance / speaker score | missing | `pipeline.py`:428 states no aggregate score | No basis for a hierarchical scoring claim |
| Tests | implemented | about 30 files in `modules/m4/tests`; 318 passed when the lead ran them at `137aebc` (section 3) | Software checks only, no evidence of accuracy |

## 7. HANU: code và thí nghiệm

FT = `code/07-hanu-full-ft/`, AD = `code/07-hanu-adaptation/`, on d5c3f02.

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| Inventory | implemented | FT/`inventory_hanu.py`:1-33, reuses AD/`inventory_hanu.py`; exclusions AD/`prepare_hanu.py`:84-90 | 31 recordings lost: QC flag, duplicate audio, no MFA alignment |
| Segmentation | implemented | FT/`prepare_hanu_splits.py`:64-98, cut at pauses >= .3 s | |
| Speaker split | implemented | same :122-158; seed 42, 50,000 draws, balances hours, segments, strata | No labels or model scores used. Not text-disjoint |
| Leakage audit | implemented | same :235-366; training guard FT/`ft_model.py`:154-162 | Cannot detect one person under two IDs, re-encoded audio, or pretraining overlap (356-361) |
| Text overlap | scientifically risky | audit section 5: labelled train text overlaps eval_600 150/153, 6-spk 249/304, EpaDB test 59/61, GMU 0/4 | With the text-only result in (e), text memorisation is a live alternative explanation |
| Teachers | implemented | FT/`ft_teacher.py`:158-207: linear CTC head with M4 margin, and DirectMDHead, both on frozen XLS-R 300M layer 18; trained on non-Vietnamese L2-ARCTIC + EpaDB; 5 speaker folds, 3 seeds | Not the old 7c19bf8 or DirectMD checkpoints. Same features and speakers, so agreement is not independent evidence |
| Teacher calibration | implemented | `ft_teacher.py`:94-117, Platt or isotonic by OOF Brier | |
| Pseudo-labels | implemented, risky | rule `ft_teacher.py`:36-46; seeds combined 262-267; thresholds .05/.50 `fullft_common.py`:13 | Accuracy on Vietnamese speech unmeasured. `labelled_val` picks the CTC-head epoch (149), sets the .50 threshold, and reports precision (270-280) |
| Student | implemented, report title misleading | `ft_model.py`:168-190 loads `zero_vn_6spk` with SHA check. Its base is `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (`docs/reports/paper1_tier2/ws1_l2arctic_6spk/zero_vn_6spk_900_meta.json`:36) | Report and README titles say "fine-tune XLS-R"; only the teacher is XLS-R 300M |
| Loss | implemented | real BCE + real CTC + .25 x pseudo BCE, `ft_model.py`:432-450; HANU never enters CTC :374 | |
| B against C contrast | scientifically risky | pseudo loss is divided by the number of retained labels per step (:435-442), and C drops utterances with none (:415) | Each kept label weighs about 5-6x more in C than in B. C-B mixes filtering, label weight and class balance |
| Configs | implemented | `fullft_common.py`:9-10; `ft_run.py`:243-276. A head only; B all pseudo; C filtered; D filtered, head only; L no HANU | L is the correct control for a HANU claim |
| Seeds | implemented | 42/52/62 (`fullft_common.py`:6); bootstrap 20261215, B 1000 (:18) | Three seeds |
| HANU use per epoch | implemented | `ft_model.py`:334-349: HANU seconds matched to labelled seconds | Report: at most about 6 h heard in 5 epochs. Do not claim training on 21 h |
| Epoch policy | implemented, post hoc | last epoch `ft_model.py`:493; run 1 reuse `ft_run.py`:7-9, 183-188 | Report both runs |
| Evaluation | implemented | `evaluate_full_ft_local.py`:57-60 calibration and bootstrap map; 217-250 decisions; 260-269 metrics; fallback 115-129 | GMU and HANU-Test thresholds use the 4 eval_600 speakers. "No Vietnamese labels" holds for training, not calibration |
| HANU-Test accuracy | missing | flag rates only, FT/`analyze_hanu_test_audit.py`:81-101 | OP1 flag rate .38-.48 is model output, not an error rate |
| Human labels / agreement | missing | AD/`ws6_human_iaa.py` exists; report shows [AWAITING_LABELS] | Needed before any HANU accuracy claim |
| Reproducibility | partially implemented | README: data pack, checkpoints and per-phone scores are not in the repo | Metrics cannot be recomputed from the branch |

## 8. Test, CI, khả năng tái lập

| Item | Status | Evidence | Risk / note |
|---|---|---|---|
| Unit/integration tests | implemented | modules/m2/tests, modules/m3/tests, tests/, scripts/tests | Counts in section 3; not re-run by this auditor |
| MFA tests | partial | modules/m2/tests/fixtures/fake_mfa.py:2-5 makes evenly spaced synthetic phones; live test skips: integration/test_mfa_live.py:43 | CI says nothing about alignment quality |
| M3 tests with real inputs | partial | skipped when data/model absent: test_stage1.py:223-344, test_local_inference.py:182, test_vietnamese_pipeline.py:415 | Tiny or synthetic models only in CI |
| Prompt-overlap test | missing | no match in modules/m3/tests | |
| Coverage gate | missing | no `--cov`, `fail_under` or coveragerc; pytest-cov only in modules/m2/requirements-dev.txt:4 | "95%" (modules/m2/README.md:7,331) is unverified: BUILD_REPORT.md is not in Git |
| Lint | implemented | ci.yml:24; ruff.toml; M3 ignores E501/E701/E702 (modules/m3/pyproject.toml) | Dense one-line M3 code is hard to review |
| Typing | partial | ci.yml:25-29 covers M2, M4, apps, scripts, tools; mypy.ini:5 | **modules/m3 is not type-checked** |
| CI jobs (11) | implemented | .github/workflows/ci.yml:11-184 | Ubuntu, Python 3.12 only |
| CI gaps | missing | ci.yml | No real MFA, real weights, GPU, real audio, M2 to M3 to M4 run, metric reproduction, Docker build or Windows |
| Lock files | partial | direct `==` pins only in requirements*.txt; no transitive or hash lock; environment-mfa.yml has no conda lock | |
| Training environment | risky | model B trained on torch 2.14.1+cu130 (R/m3_m4_v3_encoder_finetune_2026-12-11/phase2/espeak_seed_42_provenance.json); repo pins 2.11.0 | Pinned environment is not the training one |
| Seeds | implemented | cached_training.py:206-208; raw_training.py:361-364 | |
| Deterministic training | missing | no deterministic flags in M3 (only scripts/xai/paper2_*.py); retrain changed selected epochs: R/v3_dual_path_retrain_2026-12-15.md:53-57 | Reported shift 0.08 PER points; bitwise reproduction impossible |
| Artifacts outside Git | risky | README.md:74-84,174-180; private Drive and Git-ignored `.tmp` in the retrain and phase 2b reports | A third party cannot reproduce a table; keep a hashed archive |
| Notebooks | unverified | 4 in notebooks/, all without saved outputs | No evidence of the run inside them |
| Source manifest | risky | SOURCE_COPY_MANIFEST.json: 72 of 237 `current_sha256` differ from the tree | Stale; do not cite as integrity proof |
| SOURCE_PATCHES claim | risky | last lines: "No model architecture ... was changed"; contradicted by 9baf915 (LayerNorm, blank bias), b8f16fa (layers), ed10fbe (model B) | False for the current tree |

## 9. Sổ kiểm tra từng con số

### a) M4 LOSO, 466 utterances

| Claim | Value | Artifact | Commit | Supersedes | Verdict |
|---|---|---|---|---|---|
| Design | 4 speakers x 3 seeds, 466 utts, 15,484 scored phones (11,793 cor / 2,488 sub / 1,203 del) | `docs/reports/m3_m4_loso_rerun_2026-12-10.md`; raw per-run metrics (local, git-ignored) | a1cbf75 | `m4_loso_protocol_2026-12-08.md` (7c19bf8) | confirmed, recomputed |
| "08/12 is superseded by 10/12" | Stated in both report headers | both reports | as above | | confirmed |
| Rerun is the "current" result | Rerun still uses the old gold | `docs/reports/README.md` | e885559 | by the 11/12 gate report (4d4dd39) | superseded |

Changes, mean of 12 runs, method `auto` (recomputed):

| Metric | OP1 old | OP1 new | OP2 old | OP2 new |
|---|---|---|---|---|
| ROC-AUC | .8780 | .8997 | same score | same score |
| AP | .7032 | .7347 | same score | same score |
| Coverage | .7959 | .8020 | .7852 | .7799 |
| Selective F1 | .7701 | .8080 | .7684 | .8124 |
| Forced F1 | .6841 | .6987 | .6666 | .6709 |
| FAR | .3322 | .3543 | .3639 | .4096 |
| FRR | .0869 | .0625 | .0816 | .0509 (runs .029-.094) |
| AURC | .0829 | .0580 | .1103 | .0665 |
| Sub F1 / Del F1 | .5530 / .4867 | .5573 / .5181 | | |

FAR got worse at both points. M3 PER 26.82 to 24.35 is report only.
Cause: 9baf915 (CTC head initialisation and per-frame LayerNorm, new checkpoints). Old checkpoints with the new code reproduce the old values except AURC in the 4th digit, so the AURC fix 8a61050 is negligible here.

### b) eval_600 against the 466 set

| Claim | Value | Artifact | Commit | Verdict |
|---|---|---|---|---|
| eval_600 size | 600 utts, 20,122 phones, 4,905 errors (3,341 sub + 1,564 del), 15,217 correct, 198 insertions | `docs/reports/m3_m4_v3_encoder_finetune_2026-12-11/phase1/gold_summary.json` | 4d4dd39 | confirmed, recomputed |
| Why 466 | 134 utterances containing `*` or `err` labels were excluded whole (an M3 training-label rule) | `loso_runner.py`:232-245 | | confirmed |
| Gold differs too | 694 of 15,484 phones (4.5%) changed: 615 labels, 79 realised phone only | old and new gold CSV | 4d4dd39 | confirmed, recomputed |
| 7c19bf8 on 466, new gold, pooled | PER 24.27, AUC .9013, forced F1 .6987 | `m3_m4_v3_phase1_gate_2026-12-11.md` | 4d4dd39 | report only |

Three things differ, so the sets cannot share a table: utterances, gold rule, and averaging (466 = mean of 12 runs; eval_600 = speakers pooled per seed, then mean of 3 seeds). eval_600 thresholds were still fitted on the 466 utterances with the old gold.
Belongs to 466: AUC .8997, forced F1 .6987/.6709, FRR .0625/.0509. Belongs to eval_600: AUC .891, forced F1 .686/.660, FRR .064/.053.

### c) Headline metrics

Folder: `docs/reports/paper1_tier2/`. sF1 = selective F1, fF1 = "forced" F1.

| Claim | Value | Artifact | Commit | Supersedes | Verdict |
|---|---|---|---|---|---|
| eval_600, 7c19bf8, OP1 | AUC .891 [.885;.897], sF1 .797, fF1 .686, FRR .064, FAR .374, coverage .799 | `ws4_ablation/ablation_eval600.json` | 4be1d01 | 466-set numbers for this use | confirmed, point values recomputed from phones.csv |
| eval_600, 7c19bf8, OP2 | sF1 .802, fF1 .660, FRR .053 (seeds .067/.046/.045), FAR .427, coverage .778 | same | 4be1d01 | | confirmed, recomputed. Mean FRR misses the 5% target |
| eval_600 PER | 7c19bf8 24.71, Dual-Path 20.87 | same | 4be1d01 | | JSON |
| eval_600, DirectMD | AUC .899 [.894;.904], AP .765; OOF OP1 fF1 .701 / FRR .092; OP2 .636 / .038 | same | 4be1d01 | in-sample OP1 .698/.081, OP2 FRR .114 | JSON. OOF+M4 OP2 .498/.019 covers 10 of 12 cells; 12/12 fallback .521/.021 is post hoc |
| L2-ARCTIC 6-spk, 900 utts | 29,543 phones (PER on 667 utts). 7c19bf8 fold 4: AUC .835, PER 26.77, OP2 FRR .079 (.124/.058/.054). Linear 6-spk: .839, 21.83, .035. Zero-VN: .811, 16.70, .029 | `ws1_l2arctic_6spk/l2arctic_6spk_std900.json` | 32304b6 | 662-utt version | JSON |
| L2-ARCTIC 6-spk, 662 utts | 21,642 phones; AUC .840 / .845 / .815 | `ws1_l2arctic_6spk/l2arctic_6spk.json` | 3ef038a | | superseded |
| GMU, sentence protocol | 11 speakers, 2,436 phones, 671 errors. 7c19bf8 PER 33.70, AUC .8157, OP2 FRR .091. Zero-VN 26.67, .817, .060 [.038;.086] | `gmu_sentence/gmu_bootstrap_ci.json` | 32304b6 | paragraph protocol | JSON. Error labels come from a project mapping, not from annotators |
| GMU, paragraph protocol | 7c19bf8 PER 35.91, AUC .8039 | `ws2_external/` | 3ef038a | | superseded |
| EpaDB test | 353 utts, 10 speakers, 5,698 phones. 7c19bf8 fold 4 AUC .770, PER 33.91, OP2 FRR .028; Zero-VN .868, 15.20, .018; DirectMD .914 | `ws4_ablation/ablation_epadb_test.json`, `directmd_oof_epadb_test.json` | 3ef038a, c284ab5 | | JSON. DirectMD was trained on EpaDB dev: not like for like |
| EpaDB 7c19bf8 AUC .781 | 12 checkpoints, VN calibration | `v3_l2arctic_all_and_paper1_2026-12-15.md` | fd103d9 | | not a contradiction of .770: different checkpoint set |

### d) L1 calibration: `m4_l1_calibration_insertion_confirm_2026-12-14.md` (f739827), `l1_calibration_summary.json` (ee0f94e)

| Claim (OP2) | FRR | FAR | Forced F1 | ECE | Verdict |
|---|---|---|---|---|---|
| vn calibration | .078 +/- .023 | .564 | .438 | .115 | confirmed, JSON |
| l1_refit | .040 +/- .003 | .715 | .364 | .013 | confirmed, JSON |
| non_vn_other | .042 +/- .001 | .696 | .379 | .021 | confirmed, JSON |

Lower FRR is paid for by FAR .56 to about .70 and a lower F1: quote both. Scope: 20 non-Vietnamese speakers, 1,940 utts, 12 checkpoints; 3 of 240 l1_refit fits fell back to vn. It says nothing about transfer to new Vietnamese speakers. OP1 vn row recomputed from raw rows and matched.
Insertion confirmation: 38 positive gaps, AUC .887, fF1 .425 (VN-Adapted), .116 (Zero-VN): report only.

### e) XAI and abstention

| Claim | Value | Artifact | Commit | Verdict |
|---|---|---|---|---|
| Phase 5: explanation features do not usefully improve abstention | AUGRC B-C: DirectMD -.0004 (Holm p .070), 7c19bf8 -.0008 (.059). B-C2: -.0001 (.78), -.0006 (.008) | `results/xai_faithfulness_v2/phase_5/risk_coverage.json`; `docs/reports/xai_faithfulness_v2/phase_5_report.md` | a598155; bccfc78 | confirmed as a negative result; pre-set "useful" criterion not met |
| Phase 5: cost at nominal 80% | DirectMD FRR 8.0% to .6-.8%, errors flagged 73% to 22-25% | same | same | JSON/report; actual test coverage about 84% |
| Text-only baseline, same-phone AUC, 21 speakers | table from 10 speakers .741; DirectMD .762; 7c19bf8 .662 | `results/xai_faithfulness_v2_autonomous/fresh/text_and_audio.json`; report in `docs/reports/xai_faithfulness_v2_autonomous/final_report.md` | 8ad6f95; 98d38d6 | confirmed, JSON |
| Plain AUC, same speakers | text table .874, DirectMD .870, 7c19bf8 .750 | `text_and_audio.json` | 8ad6f95 | JSON |
| Audio gain over the table (K1) | +.041 [.031;.051], +.030 [.013;.047] | `fresh/tests.json` | 8ad6f95 | confirmed, JSON |
| Table from 49 speakers | .796 / .795; gain only +.013 / +.017 | `fresh/posthoc_text.json` | 8ad6f95 | confirmed, JSON; post hoc |
| K4: known text improves abstention | AUGRC -.0021 (p .004), -.0053 | `fresh/tests.json`, `fresh/abstention.json` | 8ad6f95 | confirmed, JSON |
| Removal (XAI) features beyond text | +.0005 (slightly worse), -.0003 | same | 8ad6f95 | confirmed, negligible |
| Abstention at nominal 80% | wrong 15.3% to 7.0%, errors flagged 64% to 31% (actual coverage 81.6%) | `fresh/abstention.json` | 8ad6f95 | confirmed, JSON |

Scope: EpaDB, Spanish L1, 30 fresh speakers of whom 21-27 were eligible, sentences already seen. Not evidence about Vietnamese. Important for any paper: a count table with no audio matches the detectors on this data, so a text-only baseline is mandatory.

### f) HANU (branch folder `experiments/hanu-full-ft/`, all d5c3f02)

| Claim | Value | Artifact in `results/07-hanu-full-ft/` | Supersedes | Verdict |
|---|---|---|---|---|
| Inventory | 158 speakers, 1,344 recordings, 21.42 h | `hanu_inventory.json` | another repo report says 1,340 recordings (fd103d9) | confirmed; mismatch with that report unexplained |
| Usable | 1,313 recordings, 21.06 h | same, `splits.json` | | confirmed. This is what the split covers, not 21.4 h |
| Split | 110/24/24 speakers; 892/200/221 recordings; 14.16/3.25/3.64 h; seed 42 | `splits.json` | older 95/28/35 split | confirmed |
| Human phone labels | 0 | `hanu_inventory.json` | | confirmed. 455,175 "phones" are automatic canonical phones |
| Pseudo-label retention | train 17.6% of 308,619; cal 18.4% of 69,188 | `hanu_test_audit.json` | | JSON |
| Pseudo-error share | 18.0% after the filter, 5.4% before | same | | JSON. The filter changes the class balance |
| Pseudo-error precision | .861 on n = 86 | `pseudo_threshold.json` | planned threshold .90, which kept 0 errors | confirmed, but threshold .50 was chosen on the same data, with no Vietnamese speaker |
| Commit c55e62e | ASA code commit used by the run | `fullft_common.py`:5; `evaluation.json` run_meta | | confirmed. Results themselves are d5c3f02 |
| Epoch policy | Run 1: lowest filtered pseudo-label loss. Run 2: last epoch | report section 2.4; `run1_cal_loss/` | run 1 | confirmed: changed after run 1 test results were seen |
| Leakage | 0 violations (speaker, recording, segment, SHA-256) | `leakage_audit_hanu.txt` | | confirmed as reported; text overlap is not counted |

ROC-AUC, mean of 3 seeds (`auc_by_seed.json`, `evaluation.json`; JSON-level):

| Set | A | B | C | D | L | C-L [stratified CI] | C-L [speaker-cluster CI] |
|---|---|---|---|---|---|---|---|
| eval_600 | .835 | .842 | .851 | .846 | .847 | .0042 [.0035;.0050] | [.0030;.0052] |
| GMU | .814 | .818 | .827 | .822 | .824 | .0034 [.0015;.0051] | [.0014;.0052] |
| L2-ARCTIC 6-spk | .825 | .834 | .839 | .835 | .838 | .0011 [.0004;.0018] | [-.0016;.0035] |
| EpaDB test | .905 | .917 | .917 | .916 | .917 | -.0001 [-.0009;.0008] | [-.0012;.0011] |

| Reading | Evidence |
|---|---|
| Most of the C-A gain does not come from HANU | eval_600: C-A .0159, of which L-A (no HANU data) is .0116 |
| The HANU-specific gain is very small | C-L is positive in all 3 seeds on eval_600, GMU and 6-spk; negative in 1 of 3 on EpaDB; PER is .11 points worse on eval_600 |
| Policy change barely affects A, C, D; it creates the B comparison | Run 1 AUC eval_600: A .835, B .835 (= A, epoch 0 chosen in every seed), C .851, D .846 |
| OP2 cap fails on GMU | FRR C 9.5%, D 9.1%, L 9.1% |
| Lower than existing systems on eval_600 | C .851, 7c19bf8 .891, DirectMD .899; those trained on other Vietnamese speakers, HANU configs did not |
| No fallback cells | 0 of 12 on eval_600, 0 of 3 elsewhere |
| No multiplicity correction | 4 sets x 4 contrasts x 2 operating points x 8 metrics |

## 10. Số nào được dùng

| Use | Numbers |
|---|---|
| Safe with stated scope | eval_600 size and 7c19bf8 OP1/OP2 row; 466-set rerun, labelled "old gold, mean of 12 runs"; L1 calibration table with FAR; HANU inventory and split |
| Usable, JSON-level only | 900-utt 6-spk, GMU sentence, EpaDB, DirectMD OOF, XAI/abstention, HANU A/B/C/D/L with both runs and cluster CIs |
| Do not use | 08/12 LOSO; 662-utt 6-spk; GMU paragraph; DirectMD in-sample OPs; OOF+M4 OP2 on 10/12 cells as if complete; 466 and eval_600 in one comparison; HANU-Test flag rates as error rates; 455,175 phones as labels; "trained on 21.4 h"; C-B as the effect of filtering alone |

## 11. Nhãn của người

| Corpus | Người nói | Nhãn | Giới hạn |
|---|---|---|---|
| L2-ARCTIC | 24, trong đó 4 người Việt | Âm thực đọc, thay/bỏ/thêm | Tập 6 người chuẩn chỉ có 1 người Việt (TLV) |
| GMU | 11 người Việt dùng được | Phiên âm IPA; lỗi do dự án **suy ra** khi ánh xạ sang 39 âm | Không phải nhãn lỗi của chuyên gia; 4 câu |
| EpaDB | 50, L1 Tây Ban Nha (Argentina) | Âm thực đọc; bài báo còn có điểm nativeness 1–5 mỗi câu | Chưa kiểm tra bản đang dùng có điểm này không |
| speechocean762 | 250, L1 Quan Thoại | Điểm chuyên gia mức âm, từ, câu | Không đại diện người Việt |
| HANU | 158 người Việt | **Không có** nhãn âm vị, không có điểm | 455.175 âm là canonical từ MFA, không phải nhãn |

Tổng cộng có **15 người Việt** có dữ liệu âm vị do người tạo, thuộc hai loại nhãn khác nhau.

Hai gói gán nhãn HANU (40 và 48 bản thu) có 0 file đã gán. Chưa có nhãn hợp lệ nào. Gói 40 bản thu là đúng 20 người test; gói 48 bản thu gồm 6 người cal và 18 người train.

## 12. HANU-Test: hai cách chia mâu thuẫn

Có hai cách chia mâu thuẫn. Bảng đếm số người nói:

| Cách chia cũ (95/28/35) | Train mới (110) | Cal mới (24) | Test mới (24) |
|---|---|---|---|
| Train | 81 | 11 | 3 |
| Cal | 18 | 9 | 1 |
| Test | **11** | **4** | 20 |

- Test cũ không dùng được cho các cấu hình B, C, D, L.
- 20 người đăng ký trước (P1S01–P1S20) nằm trong test ở cả hai cách.
- Đầu ra mô hình trên HANU-Test (tỷ lệ báo lỗi, không có nhãn) **đã được xem** ít nhất ba lần. Từ nay khóa được, nhưng không được viết "chưa từng thấy".

**Quyết định:** dùng cách chia 110/24/24. Tập test chính là 20 người P1S01–P1S20; 4 người còn lại là phụ.

## 13. Phân tích lại theo người nói

Script: [analysis/speaker_level_and_text_baseline.py](analysis/speaker_level_and_text_baseline.py). Kết quả: [JSON](analysis/speaker_level_and_text_baseline.json). Đây là phân tích thăm dò trên các tập đã được xem trước. Dữ liệu đầu vào là file điểm riêng, không có trong Git.

Hiệu ROC-AUC, trung bình theo người nói [khoảng t 95%], p từ phép đổi dấu chính xác:

| Hiệu | eval_600 (4 người) | GMU (11) | L2-ARCTIC 6 người | EpaDB (10) |
|---|---|---|---|---|
| C − A | +0,016 [0,013; 0,019], p 0,125 | +0,012 [0,009; 0,016], p 0,001 | +0,012 [0,008; 0,017], p 0,031 | +0,012 [0,010; 0,014], p 0,002 |
| C − B (bộ lọc) | +0,008 [0,004; 0,012], p 0,125 | +0,005 [−0,000; 0,010], p 0,061 | +0,002 [−0,002; 0,006], p 0,28 | −0,000 [−0,002; 0,002], p 0,88 |
| C − L (HANU) | +0,004 [0,002; 0,006], p 0,125 | +0,003 [0,000; 0,005], p 0,030 | +0,001 [−0,003; 0,004], p 0,69 | −0,000 [−0,001; 0,001], p 0,95 |

Với 4 người nói, p hai phía nhỏ nhất có thể là 0,125. Các p trên chưa hiệu chỉnh nhiều phép so sánh.

**Điểm phải sửa trước khi dùng lại báo cáo HANU:**

1. **Sai tên backbone.** Student khởi tạo từ `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (`colab_finetune_encoder.py --init espeak`), không phải XLS-R 300M. Chỉ teacher dùng XLS-R 300M đóng băng.
2. **C − B không tách riêng tác dụng của bộ lọc.** Loss nhãn giả chia cho số nhãn còn lại (`ft_model.py`, hàm `step`). C giữ 17,6% âm vị, nên mỗi nhãn của C nặng hơn nhiều so với B; tỷ lệ nhãn lỗi (18,0% so với 5,4%) và tập câu cũng khác. Câu "lọc vùng `uncertain` là cần thiết" chưa có đủ bằng chứng.
3. **C − L không chứng minh thích nghi theo L1.** Chưa có đối chứng nhãn giả xáo trộn và đối chứng giọng không phải người Việt.
4. **Hai teacher không độc lập.** Cả hai dùng chung đặc trưng tầng 18 và chung người nói có nhãn.
5. **Độ chính xác 86% của nhãn lỗi giả** dựa trên 86 âm vị, lấy từ chính tập validation dùng để chọn ngưỡng.
6. Quy tắc chọn epoch đã đổi sau khi xem kết quả test (báo cáo có nêu).

## 14. Lời câu một mình đã đoán được bao nhiêu

Bảng tần suất lỗi theo bộ ba âm, **không nghe audio**. "Cùng âm" chỉ so các cặp có chung âm đích.

| Hệ | eval_600: AUC / cùng âm | GMU: AUC / cùng âm |
|---|---|---|
| Bảng bộ ba âm | 0,854 / 0,778 | 0,752 / 0,605 |
| L | 0,846 / 0,829 | 0,826 / 0,752 |
| C | 0,850 / 0,833 | 0,828 / 0,754 |

Trên eval_600, bảng này có lợi thế: nó học từ 3 người Việt đọc **đúng các câu đó**, còn C không học nhãn của người Việt nào. Khi người nói và văn bản đều mới (GMU), audio hơn, dù bảng ở đó bị thiệt vì nhiều bộ ba âm chưa từng gặp và phải lùi về tần suất của âm. Hai so sánh này chưa có khoảng tin cậy. Kết luận: AUC gộp trên eval_600 không đủ để nói hệ thống "nghe" được lỗi, nên mọi thí nghiệm sau phải có baseline lời câu và AUC cùng âm.

## 15. Kết quả về từ chối trả lời đã có trong repo

- `xai_faithfulness_v2/phase_5_report.md` (EpaDB): thêm bằng chứng XAI không đạt điều kiện đã chốt. Với DirectMD ở mức đặt 80% (độ phủ thật trên test khoảng 84%), báo oan giảm từ 8,0% xuống 0,6–0,8%, nhưng tỷ lệ bắt lỗi giảm từ 73% xuống 22–25%.
- `xai_faithfulness_v2_autonomous/final_report.md`, K4: biết lời câu làm giảm AUGRC, nhưng người mới đọc lại cùng bộ câu.
- `m4_l1_calibration_insertion_confirm_2026-12-14.md`: bộ hiệu chuẩn học trên người Việt, đem dùng cho 20 người L1 khác, có FRR ở OP2 là 0,078 và ECE 0,115. Hiệu chuẩn lại trên **cùng L1** cho 0,040 và 0,013; trên **nhiều L1 khác** cho 0,042 và 0,021. Báo cáo kết luận không cần fit riêng cho từng L1.
- `paper1_tier2/README.md`, WS2: hiệu chuẩn trên EpaDB dev cho FRR 6,0% trên GMU (khoảng tin cậy chứa 5%) và 8,0–10,3% trên speechocean762.

Vậy cả việc từ chối trả lời lẫn việc hiệu chuẩn bị lệch khi đổi tập đều **đã được nghiên cứu trong repo**. Bằng chứng hiện có nghiêng về hướng lệch do tập hiệu chuẩn quá hẹp, không phải do từng L1. Phần chưa làm: chiều ngược lại (từ L1 khác sang người Việt) có đối chứng, từ chối trả lời trên người Việt, và so với lời câu trên văn bản mới.

## 16. Điều kiện dữ liệu

HANU chỉ dùng cho nghiên cứu và không được chia sẻ lại. Trước khi nộp bài cần có trong tay hồ sơ đồng thuận, đạo đức và điều khoản công bố. Không đưa vào repo này audio, transcript, danh sách người nói hoặc bản thu, hay bản đầy đủ của `splits.json`.
