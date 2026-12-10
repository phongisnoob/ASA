# Nâng cấp M3/M4 đa dataset: L2-ARCTIC, EpaDB, speechocean762, GMU

Ngày: 2026-12-10. Nhánh `feat/multi-dataset-m3-m4` (commit `935d416`, `463b5f1`, `0cc07ab`, `f58e133` và commit chứa báo cáo này). Mốc so sánh: commit `7c19bf8` (M3 LayerNorm + blank bias, M4 `auto` calibrate trên 3 speaker tiếng Việt dev).

Kết quả thô nằm trong [m3_m4_multidataset_upgrade_2026-12-10/](m3_m4_multidataset_upgrade_2026-12-10/). Mọi bảng số dưới đây được in ra bởi `scripts/multidataset/report_tables.py` từ chính các file đó; `--check` xác nhận từng dòng bảng khớp tới 4 chữ số thập phân.

## Kết luận

- **M3 học thêm dữ liệu ngoài giảm PER ở mọi nơi.**
  - LOSO tiếng Việt: 24,35 → 22,20 (joint, cả 12/12 run đều tốt hơn).
  - GMU tiếng Việt: 35,91 → 33,49.
  - EpaDB: 32,53 → 19,29.
- **Nhưng M4 trên tiếng Việt kém đi.** ROC-AUC và PR-AUC của LOSO tiếng Việt giảm: Stage-2 0,8907 / 0,7165, joint 0,8767 / 0,6815, so với 0,8997 / 0,7347 của `7c19bf8`. Hai chỉ số này không phụ thuộc calibration, nên phần giảm đến từ M3: log-margin của head mới tách lỗi tiếng Việt kém hơn, dù PER thấp hơn.
- **Ngoài tiếng Việt, joint-full tốt hơn rõ.** ROC-AUC trên EpaDB 0,7805 → 0,8558; trên speechocean762 0,7369 → 0,7444 (`< 2`) và 0,8306 → 0,8428 (`< 1,5`); GMU gần như ngang (0,8039 → 0,8058).
- **Calibration fit trên speaker M3 chưa thấy chuyển ngưỡng kém sang tiếng Việt.** Tập dev có 89% phone từ speechocean762, nên OP2 trên tiếng Việt quá thận trọng: FRR 0,0099 thay vì mục tiêu 0,05, selective F1 0,8124 → 0,6809 với cùng checkpoint `7c19bf8`.
- **Cấu hình mặc định giữ nguyên.**
  - Tiếng Việt: `7c19bf8` với calibration gốc. Profile `CHECKPOINT_SHA256` không đổi.
  - Joint-full và calibration mới là profile thử nghiệm cho người học không phải tiếng Việt; SHA được ghim trong `JOINT_FULL_CHECKPOINT_SHA256`.

## Dữ liệu

### Đầu vào và loại bỏ

| Dataset | Giấy phép | Câu giữ | Speaker | Có phone thực đã xác minh | Câu loại | Lý do loại |
|---|---|---:|---:|---:|---:|---|
| L2-ARCTIC (24 speaker: 4 Việt + 20 L1 khác) | CC BY-NC 4.0 | 2.421 | 24 | 2.421 | 0 | — |
| EpaDB (TextGrid annotator 1) | CC BY-NC 4.0 | 1.434 | 50 | 1.434 | 1.767 | quarantined 1.702; duration_mismatch 24; misplaced_textgrid 17; TextGrid không có audio 24 |
| speechocean762 | CC BY 4.0 | 5.000 | 250 | 374 | 0 | — |
| GMU Speech Accent Archive, Vietnamese 1–40 | CC BY-NC-SA 4.0 | 11 | 11 | 0 | 29 | no_transcription 29 |
| TIMIT | LDC | — | — | — | — | Chưa có quyền truy cập LDC; adapter chỉ được test trên cây thư mục giả |

- **EpaDB quarantine (1.702 câu):** câu có ký hiệu ngoài CMU-39 bị loại nguyên câu, không bỏ phone lẻ. Các ký hiệu phổ biến nhất (số câu chứa nó): `O` 613, `A` 502, `BH` 283, `E` 263, `DX` 252, `uncertain(*)` 142, `X` 123, `OSH` 119. Đầy đủ trong `data/splits/multi_dataset/dataset_counts.json`.
- **speechocean762:** chỉ 374 câu được cả 5 chuyên gia chấm đúng mọi phone mới được coi là có phone thực đã xác minh. Vì vậy speechocean762 không dùng để train M3, chỉ dùng cho M4 (dev và test).
- **GMU:** dùng làm benchmark B. Nhãn lỗi lấy từ phiên âm IPA hẹp ánh xạ sang CMU-39, không có cờ "đã xác minh" như L2-ARCTIC/EpaDB.
- **Manifest hợp nhất:** 9.442 dòng (không commit), SHA-256 `faa0537c1904005d1807b7257c4ecdf729d6140a8cba84a0e28b03b1216de20c`.

### Phân vai speaker

Mọi phân vai theo speaker (`dataset:speaker`), xác định bằng hash, ghi trong `data/splits/multi_dataset/split_assignment.json`.

| Vai | Speaker | Câu | Thành phần |
|---|---:|---:|---|
| `m3_stage1_train` | 50 | 2.691 | 20 speaker L2-ARCTIC không phải tiếng Việt + 30 speaker EpaDB |
| `vn_loso` | 4 | 466 | HQTV, PNV, THV, TLV (LOSO như `7c19bf8`) |
| `m4_calibration_dev` | 135 | 2.843 | 10 speaker EpaDB (343 câu) + 125 speaker speechocean762 train (2.500 câu) |
| `test_epadb` | 10 | 355 | benchmark D |
| `test_speechocean762` | 125 | 2.500 | benchmark C |
| `test_gmu_vietnamese` | 11 | 11 | benchmark B |

- **Validation Stage-1:** 5 speaker được chọn bằng hash `asa-m3-stage1-val-v1`: LXC, YDCK (L2-ARCTIC) và spkr29, spkr32, spkr56 (EpaDB), ghi trong `data/splits/multi_dataset/m3_stage1_validation_speakers.json`.
- **Kiểm tra giao nhau** (`leakage.txt`): speaker train/validation của mọi M3 (stage1, 4 fold joint, joint-full) không trùng dev M4 hay test. Dev không trùng test. Không speaker nào có hơn một vai. `fit_disjoint_calibration` kiểm tra lại điều này mỗi lần fit và báo lỗi `SpeakerLeakageError` nếu vi phạm.

### Căn chỉnh M2 và gold M4

- **Đầu vào M2:** 6.445 câu (EpaDB 1.434, speechocean762 5.000, GMU 11), chạy `asa-m2 prepare-corpus` rồi `align-mfa --mode legacy --acoustic-model english_us_arpa` (MFA 3.4.3), với `g2p.fail_on_unresolved_oov: false`.
- **Kết quả:** 6.387 câu căn chỉnh thành công. 58 câu bị loại có ghi lý do: EpaDB 19 câu và speechocean762 39 câu, do từ ngoài từ điển (ví dụ `HENNY`, `dont`, `sittin`) hoặc ký tự lạ.
- **Sửa text EpaDB:** text Hugging Face của EpaDB giữ nhãn khoảng lặng `sil`/`sp` và nối hai từ bằng `_` (`hot_tea`). Adapter bỏ nhãn khoảng lặng và đổi `_` thành dấu cách. 12 câu đổi text; phân vai không đổi.
- **Gold:**
  - **EpaDB và GMU:** gold là căn chỉnh minimum-edit giữa phone đích của M2 và phone thực, như với L2-ARCTIC.
  - **speechocean762:** phone đích M2 được căn với phone chuẩn của speechocean762; chỉ phone khớp đúng mới được giữ, mang điểm trung bình của 5 chuyên gia. Phone là lỗi khi điểm `< 2` (hoặc `< 1,5`). Các phone không khớp bị bỏ khỏi gold và được đếm (`excluded_*` trong `gold_summary.json`): khoảng 7,6% phone của tập test.

| Gold (phone) | correct | lỗi | substitution | deletion | insertion | bỏ (không khớp) |
|---|---:|---:|---:|---:|---:|---:|
| EpaDB dev | 4.332 | — | 985 | 109 | 58 | — |
| EpaDB test (D) | 4.719 | — | 904 | 75 | 40 | — |
| GMU (B) | 1.765 | — | 529 | 142 | 66 | — |
| speechocean762 dev `< 2` | 35.697 | 8.257 | — | — | — | 3.616 |
| speechocean762 test `< 2` (C) | 36.458 | 7.838 | — | — | — | 3.674 |
| speechocean762 test `< 1,5` (C) | 41.399 | 2.897 | — | — | — | 3.674 |

## Ánh xạ phone sang CMU-39

Module `asa_m3.datasets.phoneme_maps` (`MAP_VERSION = "1.0.0"`). Mỗi ký hiệu nguồn chỉ có một trong ba kết cục: ánh xạ sang CMU-39, bỏ có ghi lý do, hoặc quarantine cả câu. Không bỏ phone nào mà không ghi lại.

| Nguồn | Ánh xạ | Bỏ (có ghi lý do) | Quarantine câu |
|---|---|---|---|
| TIMIT-61 | `ax`/`ax-h`→AH, `axr`→ER, `ix`→IH, `ux`→UW, `el`→L, `em`→M, `en`/`nx`→N, `eng`→NG, `hv`→HH, `dx`→T; closure không release → stop tương ứng | `h#`, `pau`, `epi`, `q`; closure có release theo sau | ký hiệu ngoài bảng |
| EpaDB | bỏ số stress và dấu `` ` ``; `Ph/Th/Kh/Sh`→P/T/K/S; `AX`→AH; `+` tách thành nhiều phone | `sil`, `sp`, rỗng; `0` (phone bị xóa) | `*` (không chắc), `err`, ký hiệu tiếng Tây Ban Nha (`A`, `O`, `E`, `BH`, `DX`, `X`, …) |
| speechocean762 | bỏ số stress | — | ký hiệu ngoài CMU-39 |
| GMU (IPA hẹp) | 11 tổ hợp (`aɪ`→AY, `tʃ`→CH, `ɜɹ`→ER, …) và 52 ký hiệu đơn (`ə`→AH, `ɹ`→R, …) | `ʔ`; dấu phụ độ dài, bật hơi, môi hóa, ngạc hóa, nhấn, ngắt âm tiết | `x`, `ɣ`, `ɸ`, `β`, `ç`, `c`, `ʝ`, `ʁ`, `ɽ`, `ɤ`, `ɾ` |

Bảng đầy đủ nằm trong code và được test trong `modules/m3/tests/test_multidataset.py`.

## Môi trường chạy và provenance

- **Encoder:** XLS-R 300M `facebook/wav2vec2-xls-r-300m`, revision `1a640f32ac3e39899438a2931f9924c02f080a54`, `pytorch_model.bin` SHA-256 `d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0`, lớp 18, đóng băng. Mọi cache feature có cùng `checkpoint_fingerprint` `5e35a61c…`.
- **Trích feature trên Colab:**
  - Máy: Colab T4, `transformers>=4.40,<5`, chạy bằng `scripts/multidataset/colab_extract_features.py` qua Colab CLI.
  - speechocean762 tải trực tiếp từ OpenSLR trên Colab; tarball SHA-256 `876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5`.
  - Kiểm tra parity: 20 câu tiếng Việt trích trên cả Colab và CPU local cho sai số tương đối tối đa 0,00105, cosine nhỏ nhất 0,99985.

| Cache | Câu | Lỗi | Thời gian GPU | SHA-256 `extraction_report.json` |
|---|---:|---:|---:|---|
| `epadb_gmu` | 1.445 | 0 | 113 s | `112ffe50fd11baff7355455e5a6afdffefc9c5447051da7e40610751bc17ad2a` |
| `so762` | 5.000 | 0 | 493 s | `841fff65cade3f2040a2bc2ae41f44cb4b47751361df8d2cfbbeb7f32cd908ce` |
| `vnparity` | 20 | 0 | 4 s | `27cf36c6e0b5468a3ca2cfc50ebd36807d9e7d217b46bfea9f459131c011d2fc` |

- **Train M3:** chỉ train head CTC tuyến tính (41.000 tham số) trên feature đã cache, bằng CPU local (`scripts/multidataset/train_m3_multidataset.py`). Seed 42/52/62; config `modules/m3/configs/m3_vietnamese.yaml`.
  - **Stage-1:** 3 run, 73–107 s mỗi run.
  - **Stage-2:** 12 run, warm-start từ Stage-1, khoảng 13 s mỗi run.
  - **Joint:** 12 run, khoảng 116 s mỗi run.
  - **Joint-full:** 3 run, 103–159 s mỗi run.
- **SHA-256 checkpoint:** Stage-2, joint và joint-full được ghim trong `modules/m4/src/asa_m4/evaluation/loso_runner.py` (`STAGE2_CHECKPOINT_SHA256`, `JOINT_CHECKPOINT_SHA256`, `JOINT_FULL_CHECKPOINT_SHA256`). Script benchmark từ chối chạy nếu hash lệch.

| Head | Seed | SHA-256 | Epoch tốt nhất | Validation PER |
|---|---:|---|---:|---:|
| Stage-1 | 42 | `2897a26cd44fdd7a2f09faa53377519aaa7a96245f6ce3e87e1d5e0a2a4572c6` | 9 | 21,89 |
| Stage-1 | 52 | `279771423b952d8f587146ae58a5478f96455475591a3208b94ce3914a6fe621` | 5 | 21,61 |
| Stage-1 | 62 | `57e178109584b2495c7d1447fbd0f2ac975affdd2aee2d1472a2244f0c564396` | 5 | 21,77 |
| Joint-full | 42 | `5fdca068d8244997cd306fc55938e46b2018867bc3b032dbdf06982f2d08fef7` | 9 | 21,31 |
| Joint-full | 52 | `1bb7c3d816a617909728df268aa106d7b53e3ec342e622941131c7f8b7ae0cfa` | 7 | 21,75 |
| Joint-full | 62 | `fde9e09086c0313a5331dacef8874d5a3e4c381d77827744b4c9147b45fb8338` | 13 | 21,02 |

- **Google Drive:** không dùng. Checkpoint, posterior, feature và output M2 nằm trong `.tmp/multidataset/` trên máy local và không commit.

## M3: PER

Benchmark A dùng LOSO tiếng Việt: mỗi run giữ lại một speaker và chấm trên đúng các câu của speaker đó, như `7c19bf8`.

- **Stage-1 (zero-shot):** chỉ học 50 speaker ngoài, không thấy tiếng Việt.
- **Stage-2:** warm-start từ Stage-1, rồi học tiếp chỉ trên 3 speaker tiếng Việt của fold.
- **Joint:** học cùng lúc 50 speaker ngoài và 3 speaker tiếng Việt của fold.
- **Joint-full:** học 50 speaker ngoài và cả 4 speaker tiếng Việt; chỉ dùng cho B và D.

| M3 | PER (mean ± SD, 12 run) | Micro PER | HQTV | PNV | THV | TLV |
|---|---:|---:|---:|---:|---:|---:|
| `7c19bf8` | 24,35 ± 1,64 | 24,27 | 25,26 | 22,23 | 26,20 | 23,72 |
| Stage-1 (zero-shot) | 23,94 ± 2,02 | 23,84 | 25,24 | 20,90 | 26,08 | 23,55 |
| Stage-2 | 22,96 ± 1,40 | 22,88 | 23,95 | 20,63 | 23,86 | 23,38 |
| Joint | 22,20 ± 1,94 | 22,09 | 23,80 | 19,01 | 23,55 | 22,43 |

| M3 PER | `7c19bf8` (12 checkpoint) | Joint-full (3 seed) |
|---|---:|---:|
| B: GMU Vietnamese | 35,91 ± 0,97 | 33,49 ± 0,83 |
| D: EpaDB test | 32,53 ± 1,26 | 19,29 ± 0,59 |

## M4: calibration trên speaker M3 chưa thấy

- **Dev:** 2.818 câu, 49.380 phone. EpaDB dev chiếm 5.426 phone, gán nhãn bằng phone thực; speechocean762 train chiếm 43.954 phone, lỗi khi điểm `< 2`.
- **Fit:** `fit_disjoint_calibration` fit artifact `auto` cho OP1 (tối đa F1) và OP2 (recall tại FRR ≤ 0,05), dùng cùng cài đặt với giao thức LOSO (`log_margin`, CV 3 fold theo speaker, coverage ≥ 0,8).
- **Một artifact dùng cho mọi benchmark:** mỗi checkpoint chỉ có một bộ OP1/OP2, áp dụng cho cả A, B, C, D. Không tinh chỉnh gì trên speaker test.
- **ECE và Brier:** chỉ có khi `auto` chọn calibrator xác suất (isotonic). Calibration mới gần như luôn chọn ngưỡng (`phone`/`global`), nên ECE và Brier không có trong bảng. Cột Method ghi method được chọn và số run.

## Benchmark A: LOSO tiếng Việt

Mean ± SD (population) qua 12 run (4 speaker × 3 seed). ROC-AUC và PR-AUC không phụ thuộc calibration; các cột còn lại phụ thuộc ngưỡng.

**OP1**

| M3 + calibration | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8`, calibration gốc (VN dev) | 12 | global×11 phone×1 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,8080 ± 0,0409 | 0,0580 ± 0,0059 | 0,8020 ± 0,0424 | 0,0625 ± 0,0086 | 0,3543 ± 0,0431 |
| `7c19bf8`, calibration mới | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7920 ± 0,0451 | 0,0562 ± 0,0071 | 0,8075 ± 0,0098 | 0,0590 ± 0,0062 | 0,3955 ± 0,0606 |
| Stage-2, calibration mới | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7791 ± 0,0482 | 0,0546 ± 0,0040 | 0,8132 ± 0,0116 | 0,0563 ± 0,0065 | 0,4241 ± 0,0691 |
| Joint, calibration mới | 12 | phone×12 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7560 ± 0,0580 | 0,0574 ± 0,0047 | 0,8191 ± 0,0098 | 0,0574 ± 0,0087 | 0,4484 ± 0,0834 |

**OP2**

| M3 + calibration | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8`, calibration gốc (VN dev) | 12 | global×1 iso×10 phone×1 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,8124 ± 0,0434 | 0,0665 ± 0,0330 | 0,7799 ± 0,0770 | 0,0509 ± 0,0180 | 0,4096 ± 0,0823 |
| `7c19bf8`, calibration mới | 12 | global×1 iso×1 phone×10 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,6809 ± 0,0812 | 0,0252 ± 0,0050 | 0,7307 ± 0,0276 | 0,0099 ± 0,0033 | 0,7954 ± 0,0431 |
| Stage-2, calibration mới | 12 | global×5 iso×2 phone×5 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,5745 ± 0,2102 | 0,0268 ± 0,0039 | 0,7365 ± 0,0316 | 0,0068 ± 0,0033 | 0,8374 ± 0,0705 |
| Joint, calibration mới | 12 | global×5 phone×7 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,5705 ± 0,1363 | 0,0327 ± 0,0049 | 0,7554 ± 0,0312 | 0,0081 ± 0,0032 | 0,8343 ± 0,0502 |

- **Hàng đầu tiên tái tạo đúng số của `7c19bf8`** (OP1 0,8997 / 0,7347 / 0,8080 / AURC 0,0580 / FRR 0,0625; OP2 FRR 0,0509). Script mới vì vậy đo giống script cũ.
- **ROC-AUC theo từng run** so với `7c19bf8`: Stage-2 chỉ cao hơn ở 1/12 run (trung bình −0,009), joint ở 0/12 run (−0,023).
- **OP2 với calibration mới** đạt FRR rất thấp nhưng FAR 0,80–0,84: hệ thống bỏ sót phần lớn lỗi. Lý do là ngưỡng học từ speechocean762, nơi tỉ lệ lỗi và định nghĩa lỗi khác tiếng Việt L2-ARCTIC.

## Benchmark B, C, D

- **`7c19bf8`:** 12 checkpoint LOSO, mỗi checkpoint dùng artifact calibration gốc của nó (3 speaker tiếng Việt dev).
- **Joint-full:** 3 seed với calibration mới.
- **Cách so sánh:** ROC-AUC và PR-AUC so được trực tiếp. Các cột phụ thuộc ngưỡng (Sel. F1, AURC, Coverage, FRR, FAR) đổi cả model lẫn calibration cùng lúc.

**OP1**

| Benchmark \| nhóm \| model | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B_gmu \| all \| `7c19bf8` | 12 | global×11 phone×1 | 0,8039 ± 0,0079 | 0,5831 ± 0,0107 | 0,7085 ± 0,0162 | 0,1365 ± 0,0085 | 0,7645 ± 0,0466 | 0,1105 ± 0,0099 | 0,4296 ± 0,0294 |
| B_gmu \| all \| joint-full | 3 | phone×3 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7100 ± 0,0094 | 0,1142 ± 0,0017 | 0,7819 ± 0,0159 | 0,0952 ± 0,0060 | 0,4560 ± 0,0129 |
| C_so762@2.0 \| all \| `7c19bf8` | 12 | global×11 phone×1 | 0,7369 ± 0,0057 | 0,3648 ± 0,0049 | 0,5140 ± 0,0134 | 0,2068 ± 0,0133 | 0,7313 ± 0,0516 | 0,1505 ± 0,0188 | 0,5107 ± 0,0332 |
| C_so762@2.0 \| all \| joint-full | 3 | phone×3 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5790 ± 0,0036 | 0,1210 ± 0,0045 | 0,7456 ± 0,0050 | 0,1094 ± 0,0036 | 0,5149 ± 0,0021 |
| C_so762@2.0 \| adult \| `7c19bf8` | 12 | global×11 phone×1 | 0,7366 ± 0,0046 | 0,3775 ± 0,0044 | 0,5349 ± 0,0126 | 0,2125 ± 0,0127 | 0,7263 ± 0,0502 | 0,1507 ± 0,0181 | 0,5057 ± 0,0319 |
| C_so762@2.0 \| adult \| joint-full | 3 | phone×3 | 0,7458 ± 0,0024 | 0,3869 ± 0,0011 | 0,5976 ± 0,0049 | 0,1272 ± 0,0037 | 0,7454 ± 0,0026 | 0,1070 ± 0,0044 | 0,5125 ± 0,0035 |
| C_so762@2.0 \| child \| `7c19bf8` | 12 | global×11 phone×1 | 0,7355 ± 0,0075 | 0,3466 ± 0,0066 | 0,4865 ± 0,0145 | 0,1994 ± 0,0143 | 0,7372 ± 0,0534 | 0,1503 ± 0,0197 | 0,5177 ± 0,0356 |
| C_so762@2.0 \| child \| joint-full | 3 | phone×3 | 0,7409 ± 0,0021 | 0,3604 ± 0,0024 | 0,5546 ± 0,0026 | 0,1131 ± 0,0053 | 0,7458 ± 0,0082 | 0,1122 ± 0,0027 | 0,5183 ± 0,0004 |
| C_so762@1.5 \| all \| `7c19bf8` | 12 | global×11 phone×1 | 0,8306 ± 0,0016 | 0,2401 ± 0,0038 | 0,3511 ± 0,0191 | 0,2301 ± 0,0168 | 0,7313 ± 0,0516 | 0,1764 ± 0,0207 | 0,3033 ± 0,0285 |
| C_so762@1.5 \| all \| joint-full | 3 | phone×3 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3894 ± 0,0034 | 0,1483 ± 0,0090 | 0,7456 ± 0,0050 | 0,1412 ± 0,0031 | 0,3283 ± 0,0045 |
| C_so762@1.5 \| adult \| `7c19bf8` | 12 | global×11 phone×1 | 0,8282 ± 0,0017 | 0,2637 ± 0,0041 | 0,3971 ± 0,0206 | 0,2349 ± 0,0160 | 0,7263 ± 0,0502 | 0,1749 ± 0,0202 | 0,2971 ± 0,0258 |
| C_so762@1.5 \| adult \| joint-full | 3 | phone×3 | 0,8412 ± 0,0006 | 0,2801 ± 0,0013 | 0,4395 ± 0,0017 | 0,1504 ± 0,0085 | 0,7454 ± 0,0026 | 0,1375 ± 0,0034 | 0,3248 ± 0,0105 |
| C_so762@1.5 \| child \| `7c19bf8` | 12 | global×11 phone×1 | 0,8295 ± 0,0022 | 0,1983 ± 0,0058 | 0,2887 ± 0,0161 | 0,2241 ± 0,0182 | 0,7372 ± 0,0534 | 0,1782 ± 0,0214 | 0,3144 ± 0,0341 |
| C_so762@1.5 \| child \| joint-full | 3 | phone×3 | 0,8403 ± 0,0012 | 0,2294 ± 0,0015 | 0,3216 ± 0,0065 | 0,1458 ± 0,0095 | 0,7458 ± 0,0082 | 0,1456 ± 0,0027 | 0,3346 ± 0,0080 |
| D_epadb \| all \| `7c19bf8` | 12 | global×11 phone×1 | 0,7805 ± 0,0112 | 0,4257 ± 0,0224 | 0,5387 ± 0,0194 | 0,1184 ± 0,0116 | 0,7699 ± 0,0585 | 0,0916 ± 0,0142 | 0,5862 ± 0,0473 |
| D_epadb \| all \| joint-full | 3 | phone×3 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,6733 ± 0,0105 | 0,0519 ± 0,0016 | 0,8368 ± 0,0015 | 0,0364 ± 0,0015 | 0,5519 ± 0,0144 |

**OP2**

| Benchmark \| nhóm \| model | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B_gmu \| all \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8039 ± 0,0079 | 0,5831 ± 0,0107 | 0,7121 ± 0,0284 | 0,1419 ± 0,0487 | 0,7358 ± 0,0832 | 0,0948 ± 0,0265 | 0,4760 ± 0,0613 |
| B_gmu \| all \| joint-full | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,5507 ± 0,0149 | 0,0803 ± 0,0046 | 0,7042 ± 0,0015 | 0,0178 ± 0,0007 | 0,8127 ± 0,0060 |
| C_so762@2.0 \| all \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,7369 ± 0,0057 | 0,3648 ± 0,0049 | 0,5212 ± 0,0225 | 0,1945 ± 0,0921 | 0,7017 ± 0,0786 | 0,1292 ± 0,0285 | 0,5528 ± 0,0484 |
| C_so762@2.0 \| all \| joint-full | 3 | global×1 phone×2 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,4294 ± 0,0029 | 0,0612 ± 0,0024 | 0,7090 ± 0,0044 | 0,0230 ± 0,0009 | 0,8344 ± 0,0032 |
| C_so762@2.0 \| adult \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,7366 ± 0,0046 | 0,3775 ± 0,0044 | 0,5417 ± 0,0216 | 0,1963 ± 0,0888 | 0,6985 ± 0,0766 | 0,1307 ± 0,0270 | 0,5438 ± 0,0452 |
| C_so762@2.0 \| adult \| joint-full | 3 | global×1 phone×2 | 0,7458 ± 0,0024 | 0,3869 ± 0,0011 | 0,4602 ± 0,0017 | 0,0682 ± 0,0009 | 0,7183 ± 0,0020 | 0,0263 ± 0,0009 | 0,8127 ± 0,0018 |
| C_so762@2.0 \| child \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,7355 ± 0,0075 | 0,3466 ± 0,0066 | 0,4936 ± 0,0235 | 0,1925 ± 0,0962 | 0,7055 ± 0,0810 | 0,1273 ± 0,0303 | 0,5655 ± 0,0532 |
| C_so762@2.0 \| child \| joint-full | 3 | global×1 phone×2 | 0,7409 ± 0,0021 | 0,3604 ± 0,0024 | 0,3799 ± 0,0064 | 0,0530 ± 0,0043 | 0,6979 ± 0,0075 | 0,0192 ± 0,0012 | 0,8647 ± 0,0060 |
| C_so762@1.5 \| all \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8306 ± 0,0016 | 0,2401 ± 0,0038 | 0,3716 ± 0,0267 | 0,2015 ± 0,1380 | 0,7017 ± 0,0786 | 0,1526 ± 0,0309 | 0,3448 ± 0,0473 |
| C_so762@1.5 \| all \| joint-full | 3 | global×1 phone×2 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,5312 ± 0,0063 | 0,0105 ± 0,0003 | 0,7090 ± 0,0044 | 0,0294 ± 0,0011 | 0,6827 ± 0,0011 |
| C_so762@1.5 \| adult \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8282 ± 0,0017 | 0,2637 ± 0,0041 | 0,4175 ± 0,0274 | 0,2003 ± 0,1335 | 0,6985 ± 0,0766 | 0,1526 ± 0,0293 | 0,3344 ± 0,0436 |
| C_so762@1.5 \| adult \| joint-full | 3 | global×1 phone×2 | 0,8412 ± 0,0006 | 0,2801 ± 0,0013 | 0,5619 ± 0,0032 | 0,0132 ± 0,0003 | 0,7183 ± 0,0020 | 0,0331 ± 0,0009 | 0,6610 ± 0,0031 |
| C_so762@1.5 \| child \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8295 ± 0,0022 | 0,1983 ± 0,0058 | 0,3073 ± 0,0241 | 0,2035 ± 0,1439 | 0,7055 ± 0,0810 | 0,1524 ± 0,0328 | 0,3639 ± 0,0551 |
| C_so762@1.5 \| child \| joint-full | 3 | global×1 phone×2 | 0,8403 ± 0,0012 | 0,2294 ± 0,0015 | 0,4738 ± 0,0103 | 0,0074 ± 0,0002 | 0,6979 ± 0,0075 | 0,0251 ± 0,0016 | 0,7222 ± 0,0044 |
| D_epadb \| all \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,7805 ± 0,0112 | 0,4257 ± 0,0224 | 0,5319 ± 0,0417 | 0,1284 ± 0,0702 | 0,7378 ± 0,0857 | 0,0752 ± 0,0271 | 0,6447 ± 0,0690 |
| D_epadb \| all \| joint-full | 3 | global×1 phone×2 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,2902 ± 0,0295 | 0,0276 ± 0,0012 | 0,8210 ± 0,0026 | 0,0037 ± 0,0004 | 0,9251 ± 0,0114 |

- **D (EpaDB)** cải thiện nhiều nhất. Joint-full đã học 30 speaker EpaDB khác (cùng L1 tiếng Tây Ban Nha), nên đây là kết quả cùng miền chứ không phải chuyển miền.
- **B (GMU)** gần như không đổi về ROC-AUC dù PER giảm 2,4 điểm. B chỉ có 11 đoạn văn (2.436 phone gold), không cắt thành câu.
- **C (speechocean762):** trẻ em thấp hơn người lớn ở PR-AUC với cả hai model (ví dụ `< 2`: 0,3604 so với 0,3869), cho thấy khoảng cách miền giọng trẻ em.

### Tương quan log-margin với điểm chuyên gia (speechocean762 test)

Tính trên mọi phone gold khớp, giữa log-margin của M4 và điểm trung bình của 5 chuyên gia (0–2).

| Nhóm | n phone | Pearson `7c19bf8` | Pearson joint-full | Spearman `7c19bf8` | Spearman joint-full |
|---|---:|---:|---:|---:|---:|
| all | 44266 | 0,3530 ± 0,0033 | 0,3701 ± 0,0015 | 0,3264 ± 0,0069 | 0,3364 ± 0,0028 |
| adult | 24127 | 0,3648 ± 0,0035 | 0,3809 ± 0,0009 | 0,3362 ± 0,0057 | 0,3487 ± 0,0029 |
| child | 20139 | 0,3284 ± 0,0047 | 0,3474 ± 0,0028 | 0,3114 ± 0,0089 | 0,3185 ± 0,0026 |

Tương quan dương nhưng yếu (khoảng 0,37). Joint-full tăng nhẹ ở cả hai nhóm tuổi; trẻ em thấp hơn người lớn.

## Sai khác so với kế hoạch

| Kế hoạch | Thực tế | Lý do |
|---|---|---|
| Train M3 trên Colab GPU | Chỉ trích feature trên Colab T4; train head trên CPU local từ feature cache | Encoder đóng băng, head chỉ 41.000 tham số; train từ cache cho kết quả tất định và nhanh hơn upload checkpoint |
| Lưu artifact trên Google Drive | Không dùng Drive; artifact ở `.tmp/multidataset/` local | Chạy Colab qua CLI, tải kết quả trực tiếp về |
| Mọi bước Colab chạy từ script trong repo | Script job Colab đã vào repo; các CSV đầu vào Colab được tạo bằng một lệnh một lần từ manifest hợp nhất (chọn cột, đổi đường dẫn, `random.seed(0)` cho 20 câu parity) | Ghi lại tại đây để chạy lại được |
| TIMIT trong Stage-1 | Không có | Chưa có quyền truy cập LDC |
| GMU 40 speaker, cắt đoạn văn thành câu bằng MFA/VAD | 11 speaker có phiên âm; chấm cả đoạn văn | 29 speaker không có phiên âm; feature được trích nguyên đoạn trên GPU nên không bị giới hạn bộ nhớ |
| EpaDB 35 speaker vào Stage-1, 15 cho dev/test M4 | 30 speaker (split train chính thức) vào Stage-1; 20 speaker split test chính thức chia đôi bằng hash: 10 dev, 10 test | Giữ đúng split chính thức của EpaDB; dev và test M4 mỗi bên đủ 10 speaker |
| ECE/Brier cho B | Không có cho joint-full | Artifact `auto` chọn ngưỡng, không có xác suất |
| Ablation đặc trưng M4 (`peak_log_margin`, entropy) và head MLP | Chưa làm | Ưu tiên các benchmark bắt buộc; Benchmark A cho thấy vấn đề nằm ở M3 head và calibration, không phải đặc trưng |
| Nhãn calibration đồng nhất | Trộn phone thực EpaDB với điểm chuyên gia speechocean762 `< 2` | speechocean762 không có phone thực đã xác minh cho phần lớn câu |

## Hạn chế

- **Gold speechocean762** dựa trên điểm chuyên gia, không phải phone thực. Khoảng 7,6% phone bị bỏ do phiên âm M2 và speechocean762 không khớp.
- **GMU** chỉ có 11 đoạn văn: SD giữa seed nhỏ, nhưng sai số lấy mẫu theo speaker lớn. Chấm cả đoạn văn khiến căn chỉnh M2 dài và dễ lệch hơn chấm từng câu.
- **Benchmark B, C, D cho `7c19bf8`** dùng 12 checkpoint LOSO (mỗi checkpoint thấy 3 speaker tiếng Việt), còn joint-full dùng 3 checkpoint. Số run khác nhau.
- **Benchmark A** chỉ có 4 speaker; SD giữa speaker lớn hơn chênh lệch nhiều chỉ số phụ thuộc ngưỡng.
- **Calibration mới** bị chi phối bởi speechocean762. Ngưỡng OP2 không phù hợp với tỉ lệ lỗi của tiếng Việt L2-ARCTIC.

## Kiểm chứng

- **Test:** M3 105 passed, 8 skipped; M4 300 passed. Riêng cho phần này:
  - `modules/m3/tests/test_multidataset.py`: 4 bộ ánh xạ phone, ký hiệu lạ và trường hợp IPA, kiểm tra manifest, bất biến phân vai và rò rỉ, adapter TIMIT trên cây LDC giả.
  - `test_vietnamese_pipeline.py`: warm-start Stage-1 → Stage-2, train đa cache và từ chối rò rỉ.
  - `modules/m4/tests/unit/test_disjoint_calibration.py`: fit OP1/OP2 và từ chối speaker rò rỉ.
- **Lint:** ruff sạch trên `modules/m3`, `modules/m4`, `scripts/multidataset`; mypy sạch trên các module M4 mới.
- **Chạy lại:** benchmark external chạy lần thứ hai cho kết quả trùng tuyệt đối. Script mới tái tạo đúng số A của `7c19bf8`.
- **File commit:** không có audio, checkpoint, posterior, cache `.npz`/`.npy`/`.pt`, dataset thô hay `.env` mới. Các file `.wav`/`.npz` đang được track là ví dụ có từ trước nhánh này. Không có token Hugging Face trong lịch sử nhánh.
- **Đối chiếu số:** `python scripts/multidataset/report_tables.py docs/reports/m3_m4_multidataset_upgrade_2026-12-10 --check docs/reports/m3_m4_multidataset_upgrade_2026-12-10.md`.

## Chạy lại

Các đường dẫn cache, M2 và checkpoint truyền qua tham số; xem `--help` của từng script.

```
python scripts/multidataset/build_manifests.py --vn-folds ... --l2arctic CANONICAL M2_INPUT ...
python scripts/multidataset/make_training_splits.py --l2arctic-cache ... --epadb-cache ... --vn-cache ... --vn-fold-root ...
python scripts/multidataset/train_m3_multidataset.py {stage1|stage2|joint|joint_full} --xlsr ... --out .tmp/multidataset/m3 ...
python scripts/multidataset/train_m3_multidataset.py eval --target {stage1|stage2|joint|baseline_7c19bf8} [--baseline-runs ...] ...
python scripts/multidataset/run_m4_benchmarks.py --benchmarks external,external_baseline_7c19bf8,A_joint,A_stage2,A_baseline_7c19bf8 ...
python scripts/multidataset/report_tables.py docs/reports/m3_m4_multidataset_upgrade_2026-12-10
```

## Bước tiếp theo

1. Fit calibration theo quần thể đích (ví dụ dev tiếng Việt riêng, hoặc cân bằng trọng số giữa các dataset) rồi đo lại OP2 trên A.
2. Tìm vì sao head joint/Stage-2 làm giảm khả năng tách lỗi tiếng Việt dù PER thấp hơn: so log-margin theo phone, thử giảm trọng số dữ liệu ngoài.
3. Cắt đoạn văn GMU thành câu, thêm TIMIT khi có quyền LDC.
4. Ablation đặc trưng M4 (`peak_log_margin`, entropy) theo đúng tiêu chí đã đặt: giữ lại chỉ khi tăng PR-AUC/AURC trên dev mà không làm tăng FRR của OP2.
