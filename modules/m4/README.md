# ASA M4 – Phát hiện và chẩn đoán lỗi phát âm (MDD)

M4 là module **Mispronunciation Detection and Diagnosis** của dự án ASA (Automated Speech Assessment).
M4 so sánh *phát âm kỳ vọng* (từ M2) với *bằng chứng âm học độc lập* (từ M3) để trả lời: người học có
phát âm đúng âm vị mong đợi không, nếu sai thì sai kiểu gì, ở đâu, dựa trên bằng chứng nào, độ tin cậy
bao nhiêu – và khi nào **không đủ bằng chứng** để kết luận.

> ## ⚠️ Trạng thái thực tế (đọc trước khi dùng)
> Bốn mức bằng chứng được tách bạch (chi tiết: [`docs/final_report.md`](docs/final_report.md)):
>
> | Mức | Trạng thái |
> |---|---|
> | **M2 thật** | Đã đọc và ghép 466 JSON căn chỉnh ngoài checkout với M4; file dữ liệu không commit. |
> | M3 Layer 18 | Đầu ra posterior tạo từ 12 checkpoint đã băm và feature cache Layer 18; PER 12 run khớp báo cáo M3. |
> | Nhãn perceived | 466 manifest row được xác minh với archive/audio/manual TextGrid; 134 câu không chắc bị loại. |
> | M4 LOSO | Đã chạy đủ 12 outer run × 5 calibrator × 2 operating point. Đây là nghiên cứu bốn speaker, không phải xác nhận trên người học ASA. |
>
> * Kiểm thử phần mềm đạt **không** có nghĩa M4 đã được kiểm chứng khoa học.
> * Không có ngưỡng nào được "bịa" sẵn: chưa có artifact hiệu chỉnh thì M4 chỉ **chấm điểm thô** (`scored_uncalibrated`) và mọi quyết định là `uncertain`.

---

## 1. M4 làm gì?

| Câu hỏi | M4 trả lời bằng |
|---|---|
| Phone kỳ vọng có được phát âm đúng không? | `decision` (`correct` / `substitution` / `deletion` / `insertion` / `uncertain` / `not_evaluated`) |
| Nếu sai thì kiểu lỗi nào? | `error_type`, `predicted_phone_hypothesis`, `error_candidate` |
| Phone / từ nào bị ảnh hưởng? | `phone_results`, `word_results` |
| Lỗi nằm ở đâu trong audio? | `start_time`, `end_time` (và thời gian của phone bị chèn) |
| Bằng chứng âm học nào? | hậu nghiệm trung bình, log-margin, đối thủ tốt nhất, xác suất blank, entropy … (`evidence`) |
| Độ tin cậy? | `calibrated_confidence` (chỉ khác `null` khi đã hiệu chỉnh bằng phương pháp xác suất) |
| Khi nào không đủ bằng chứng? | `not_evaluated`, `uncertain` + `reason_codes` |

## 2. M4 **không** làm gì

* Không chạy / không tải / không fine-tune mô hình âm học (không nạp XLS-R). M4 chỉ đọc đầu ra M3 → chạy được trên CPU.
* Không sửa M2 (không ghi đè JSON, cấu hình hay schema của M2).
* Không bịa dữ liệu M3: thiếu M3 thì báo lỗi rõ ràng.
* Không tạo "điểm phát âm" tổng hợp tùy ý (chưa có phương pháp đã kiểm chứng).
* Không suy luận **méo âm (distortion)** từ hậu nghiệm phân loại phone (cần bộ phát hiện đặc trưng âm vị học).
* Không dùng LLM để sinh nhận xét. Kết quả là JSON có cấu trúc + báo cáo văn bản xác định.
* Không coi nhãn của bộ căn chỉnh M2 là phát âm thực tế (xem mục 12).

## 3. M2 – M3 – M4 kết nối thế nào?

```
   Văn bản + audio ──► M2 (MFA forced alignment)  ──► phone KỲ VỌNG + mốc thời gian xấp xỉ
                                                              │
   audio ──► M3 (acoustic model, phone posterior [T,40]) ──► BẰNG CHỨNG âm học độc lập
                                                              │
                                                              ▼
                                        M4: so sánh → phát hiện → chẩn đoán → JSON
```

* **M2** = phát âm kỳ vọng + tham chiếu thời gian. `canonical_target_phone` là *mục tiêu*, không phải phát âm của người học.
* **M3** = hậu nghiệm âm vị theo khung `[T, 40]` (ID 0 = CTC blank, ID 1–39 = ARPABET) và (tùy chọn) chuỗi giải mã độc lập.
* **M4** = đọc cả hai, đối chiếu, xuất kết quả mới (file JSON riêng).

## 4. Cài đặt

Yêu cầu: Python 3.12. Phụ thuộc chạy: `numpy`, `PyYAML`. Không cần PyTorch/GPU.

```bash
cd m4
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
asa-m4 --version
```

> Tương thích Windows chưa được kiểm chứng trên máy Windows (mã dùng `pathlib`, UTF-8, xuống dòng `\n`).

## 5. Ví dụ chạy end-to-end (dữ liệu TỔNG HỢP)

Thư mục `examples/m3_output_contract/` chứa `S001.json` (kiểu M2), `S001.m3.json`, `S001.m3.npz`.
**Cả ba đều là dữ liệu tổng hợp** do `examples/make_synthetic_example.py` sinh ra theo hợp đồng dữ liệu
trong đề bài; chúng **không phải** M2 thật và **không phải** đầu ra của mô hình. Khi có M2 và M3 thật,
chỉ cần thay đường dẫn (và thêm `--phone-to-id` trỏ tới `configs/phone_to_id.json` của M2).

```bash
D=examples/m3_output_contract
asa-m4 validate --m2-json $D/S001.json --m3-json $D/S001.m3.json --m3-scores $D/S001.m3.npz
asa-m4 analyze  --m2-json $D/S001.json --m3-json $D/S001.m3.json --m3-scores $D/S001.m3.npz \
                --output outputs/S001_mdd.json
```

Kết quả thực tế của lần chạy trên dữ liệu tổng hợp (chế độ mặc định, **chưa hiệu chỉnh**):

```
ASA M4 - S001  (speaker: SYNTHETIC_SPK)
reference: think sing
analysis_status: scored_uncalibrated   calibration applied: False
phones: 7 total, 7 evaluated, 0 not evaluated
decisions: uncertain=7
error candidates (score/sequence evidence, NOT definitive): 1 phone(s), 0 insertion(s)

idx word       tgt      t0     t1 frm  margin competitor decision      candidate
  0 think      TH     0.10   0.20   5   -9.10 S          uncertain     substitution->S
  1 think      IH     0.20   0.30   5    9.10 AA         uncertain     -
  ...
```

Ý nghĩa: M4 *thấy* ứng viên `TH → S` (bằng chứng âm học nghiêng về S) nhưng **chưa khẳng định** vì chưa có hiệu chỉnh.
Cột `competitor = AA` ở các phone đúng chỉ là một lớp bất kỳ nằm ở "sàn nhiễu" (trường `evidence.competitor_tie_count = 38`
cho biết danh tính đối thủ là tùy ý) – không có ý nghĩa ngữ âm.

Định dạng đầu ra *sau khi có hiệu chỉnh* (chỉ để xem cấu trúc; artifact mẫu là **tự viết tay, vô giá trị khoa học**):

```bash
asa-m4 analyze ... --calibration examples/synthetic_calibration_artifact.json --output outputs/S001_demo.json
```

Các lệnh khác: `audit-m2`, `analyze-dir`, `calibrate`, `evaluate`, `sensitivity`, `make-split` (xem `asa-m4 <lệnh> --help`).

### 5b. Chạy với M2 thật

```bash
# 1) Kiểm toán tương thích (chỉ đọc, không sửa M2). Báo cáo đầy đủ ra JSON.
asa-m4 audit-m2 --m2-root ../m2 --output outputs/m2_audit.json
#    (mặc định quét data/outputs/**/json; hoặc --alignment-dir <thư mục JSON căn chỉnh>)

# 2) Luôn nạp ĐẦY ĐỦ kho phone của M2 và yêu cầu xác minh đầy đủ:
asa-m4 analyze --m2-json <S001.json> --m3-json <S001.m3.json> --output outputs/S001_mdd.json \
    --phone-to-id ../m2/configs/phone_to_id.json --config configs/real_m2.yaml
#    (trong YAML: inventory.require_verified: true)
```

`audit-m2` so sánh **toàn bộ 39 phone** của `phone_to_id.json` / `id_to_phone.json` / `phoneme_inventory.json` với kho của M4, phân tích từng JSON căn chỉnh bằng bộ đọc M4,
và liệt kê **từ vựng cờ chất lượng thực tế** của M2 để bạn điền `alignment_qc.error_flag_codes` / `info_flag_codes`.

Trường `phone_inventory.verification` trong kết quả có đúng bốn giá trị, **không bao giờ coi so sánh một phần là xác minh đầy đủ**:

| `verification` | Ý nghĩa | Chứng minh được gì |
|---|---|---|
| `full_mapping_loaded_from_file_and_observed_ids_match` | đã nạp đủ ánh xạ từ file (`--phone-to-id`) **và** mọi `phone_id` quan sát được trong bản ghi M2 khớp | toàn bộ ánh xạ như trong file; file đó là của M2 là điều *người dùng* đảm bảo (M4 ghi tên file + SHA-256) |
| `full_mapping_loaded_from_file_no_observed_ids` | nạp đủ từ file, nhưng bản ghi không có `phone_id` để đối chiếu | ánh xạ đầy đủ từ file; chưa đối chiếu với M2 |
| `observed_ids_match_partial_only` | dùng kho **mặc định kèm theo** (thứ tự chưa xác nhận); các id quan sát được khớp | **chỉ** các phone đã quan sát (`n_distinct_phones_observed` / `n_phones_in_inventory`), **không** phải toàn kho |
| `unverified` | kho mặc định, không có id nào để kiểm tra | không gì cả |

Kèm theo: `n_observations_checked`, `observed_sources` (`canonical_phones.phone_id`, `phone_alignments.aligned_phone_id`), `inventory_source`, `inventory_source_sha256`
và `fingerprint_sha256` (băm xác định của {id, version, blank, ánh xạ}). Một `phone_id` mâu thuẫn với kho **luôn** dừng chương trình (`InventoryMismatchError`): M4 không tự đổi ID.

## 6. M3 phải cung cấp gì?

Một cặp file cho mỗi mẫu (đây là **hợp đồng đề xuất v1.0**, vì chưa có M3 thật để đối chiếu):

* `S001.m3.json` – siêu dữ liệu: `schema_version`, `kind="asa_m3_phone_posteriors"`, `sample_id`, `speaker_id`,
  `phone_inventory_id/version`, `ctc_blank_id`, `num_classes`, `num_frames`, `scores_type`
  (`logits` | `probabilities` | `log_probabilities`), `scores_file`, `scores_key`, `audio_duration_seconds`,
  `frame_timing_type` (`intervals` | `centers`), `model_name`; tùy chọn `audio_sha256`, `decoding_mode`.
* `S001.m3.npz` – `scores [T,40]`, `frame_start_seconds [T]`, `frame_end_seconds [T]`
  (hoặc mảng tâm khung nếu `frame_timing_type="centers"`), tùy chọn `decoded_phone_ids`, `decoded_start_seconds`, `decoded_end_seconds`.

M4 **từ chối** metadata thời gian mơ hồ (ví dụ chỉ cho "frame shift"); chi tiết ở [`docs/data_contract.md`](docs/data_contract.md).
Đầu ra M3 phải sinh **từ audio**, không được ép trùng chuỗi phone kỳ vọng của M2.

## 7. M4 tính bằng chứng âm học thế nào?

Với mỗi phone mục tiêu (chỉ các bản ghi `label_role = "phone"`; silence bị loại):

1. Lấy các khung M3 chồng lấn với `[start_time, end_time]` của M2, **trọng số theo thời lượng chồng lấn**.
2. Tính hậu nghiệm trung bình `m` trên các khung đó (kể cả blank).
3. `target_posterior_mean = m[target]`; đối thủ tốt nhất = phone **không-blank**, khác target, có `m` lớn nhất.
4. **GOP-like log-margin** = `log(m[target] + ε) − log(m[đối thủ] + ε)`; âm nghĩa là có phone khác được ủng hộ hơn.
5. Lưu thêm: xác suất blank, entropy, giá trị đỉnh (peak) – vì mô hình CTC thường "nhọn" nên trung bình trên cả đoạn có thể thấp ngay cả với phone đúng.

Đây là baseline *lấy cảm hứng từ GOP*, **không** phải bản cài đặt GOP đã công bố. Chi tiết: [`docs/algorithm.md`](docs/algorithm.md).

Phát hiện *xóa* và *chèn* dùng **căn chỉnh chuỗi** (quy hoạch động) giữa chuỗi mục tiêu của M2 và chuỗi giải mã độc lập từ M3.
Điểm hậu nghiệm thấp **một mình không chứng minh xóa**.

## 8. Quyết định được hiệu chỉnh thế nào?

* Mặc định **không** có ngưỡng: `analysis_status = scored_uncalibrated`, `decision = uncertain`, `calibrated_confidence = null`.
* Có nhãn người trên tập **dev**: `asa-m4 calibrate` tìm ngưỡng/mô hình (global, theo từng phone, Platt, isotonic hoặc `auto`
  bằng cross-validation theo người nói), ghi artifact JSON kèm danh sách người nói dev để chống rò rỉ.
* Không bao giờ hiệu chỉnh trên tập test. Chi tiết: [`docs/calibration.md`](docs/calibration.md).

## 9. Đánh giá MDD

`asa-m4 evaluate` tính chỉ số từ nhãn vàng hợp lệ. `asa-m4 evaluate-loso` chạy protocol 4 × 3, nested speaker-grouped
calibration, selective/forced metrics, FAR/FRR, ROC/PR-AUC, AURC, Brier/ECE/NLL, substitution/deletion F1, conflict,
acoustic-only diagnosis, insertion counts, cùng `diagnosis_confusion_matrix.csv`. Xem [`docs/evaluation.md`](docs/evaluation.md) và
[`docs/reports/m4_loso_protocol_2026-12-08.md`](../../docs/reports/m4_loso_protocol_2026-12-08.md).

## 10. Cách đọc kết quả

| Trường | Ý nghĩa | Lưu ý |
|---|---|---|
| `analysis_status` | `scored_uncalibrated` / `scored_calibrated` / `insufficient_alignment_quality` | `success` của M2 không chứng minh phát âm đúng |
| `decision` | quyết định cuối cùng của phone | `uncertain` khi chưa hiệu chỉnh hoặc bằng chứng mâu thuẫn |
| `error_candidate` | *ứng viên* lỗi (từ chuỗi giải mã hoặc từ margin âm) | không phải kết luận |
| `log_margin` | >0 target được ủng hộ hơn; <0 phone khác được ủng hộ hơn | **không** phải xác suất đúng |
| `target_posterior_mean` | hậu nghiệm thô | **không** phải xác suất phát âm đúng |
| `predicted_phone_hypothesis` | giả thuyết phone từ **bằng chứng M3** | không phải sự thật nền; nguồn ở `evidence.hypothesis_source` |
| `calibrated_confidence` | xác suất đã hiệu chỉnh của kết luận đúng/sai (chỉ Platt/isotonic) | `null` nếu dùng ngưỡng hoặc chưa hiệu chỉnh |
| `reason_codes` | lý do có thể đọc bằng máy | bảng đầy đủ trong `docs/algorithm.md` |
| `quality_flags` | cảnh báo (kho phone chỉ xác minh một phần, hash audio không so sánh được, phone mục tiêu thiếu khoảng, …) | đọc trước khi tin kết quả |

## 11. Ví dụ minh họa: thay thế TH → S (từ `think`)

* M2 (kỳ vọng): `TH IH1 NG K`. Bằng chứng M3 (tổng hợp): `S IH NG K`.
* Phone đầu: `target_phone = TH`, `best_competing_phone = S`, `log_margin ≈ −9.1`, chuỗi giải mã thay `TH` bằng `S`.
* Chưa hiệu chỉnh → `decision = uncertain`, `error_candidate = {candidate_type: substitution, hypothesis_phone: S}`.
* Có artifact hiệu chỉnh (ví dụ ngưỡng 0) → `decision = substitution`, `error_type = substitution`,
  `predicted_phone_hypothesis = S`, `reason_codes` gồm `score_below_calibrated_threshold`, `sequence_alignment_substitution`.
* Nếu hiệu chỉnh nói "đúng" nhưng chuỗi giải mã nói "thay thế" (hoặc ngược lại) → `uncertain` + `conflicting_detection_and_sequence_evidence`.

## 12. Vì sao nhãn căn chỉnh M2 **không** phải phát âm thực tế?

Forced alignment được cho **văn bản kỳ vọng** và từ điển phát âm, rồi tìm cách xếp chuỗi đó lên audio. Bộ căn chỉnh *luôn* gán
nhãn kỳ vọng cho một đoạn, kể cả khi người học nói âm khác. Vì vậy `aligned_label` / `aligned_base_phone` chỉ phản ánh
**điều đã được yêu cầu căn chỉnh**, không phải điều đã được phát âm. Đó là lý do trường `realized_phone` của M2 cố ý là `null`
(`not_determined_by_forced_alignment`). M4 **không bao giờ** đọc giá trị này; `predicted_phone_hypothesis` chỉ đến từ M3
(chuỗi giải mã hoặc phone được hậu nghiệm ủng hộ nhất). Có test tự động kiểm tra điều này, và `python tools/mutation_check.py` (kiểm tra đột biến thủ công, không thuộc pytest) xác nhận bộ test thất bại khi cố ý chèn lỗi "sao chép nhãn M2 làm giả thuyết".

## 13. Kiểm thử và chất lượng mã

```bash
python -m pytest                       # unit + integration (dữ liệu tổng hợp)
python -m pytest --cov=asa_m4          # độ phủ
ruff check src tests && mypy src/asa_m4
```

Dữ liệu tổng hợp nằm ở `tests/fixtures/synthetic.py` và được gắn nhãn *SYNTHETIC* ở mọi nơi.

Báo cáo triển khai cuối cùng (trạng thái từng hạng mục, số liệu kiểm thử thật, giới hạn): [`docs/final_report.md`](docs/final_report.md). Báo cáo kiểm thử đã lưu: `outputs/test_reports/`.

## 14. Cấu trúc thư mục

```
m4/
├── configs/            default.yaml, calibration.yaml, evaluation.yaml
├── src/asa_m4/         schemas/ adapters/ validation/ acoustic/ detection/ diagnosis/ calibration/ evaluation/ reporting/
├── tests/              unit/ integration/ fixtures/ (synthetic)
├── examples/           m3_output_contract/ (synthetic), example_outputs/, sample_config.yaml
└── docs/               architecture, algorithm, data_contract, calibration, evaluation, limitations, references
```
