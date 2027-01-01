# Hợp đồng dữ liệu M4

Ba hợp đồng: **(1) M2 → M4** (đọc), **(2) M3 → M4** (đọc, *đề xuất*), **(3) M4 → ngoài** (ghi). Thêm hai hợp đồng phụ: nhãn vàng (CSV) và artifact hiệu chỉnh.

## 1. Đầu vào M2 (schema 1.0)

### 1.0. Mức bằng chứng – đọc trước

Tài liệu này phân biệt rõ ba mức; **không** coi mức A là đã được chính tác giả M4 kiểm chứng trên file thật.

| Mức | Nghĩa | Gồm |
|---|---|---|
| **A. M2 source contract** | The earlier M4 authoring environment used owner-described M2 v1.0 fields and contract fixtures. This monorepo now includes M2 source at `../m2`; the integration workflow prepares and validates a corpus, but has not produced real MFA JSON for a full M4 alignment audit. The fixture (`tests/fixtures/m2_contract.py`) remains synthetic and is **not** a copy of real `S001.json`. | `canonical_phones` (§1.2); audio hash at `provenance.inputs.audio.sha256`; `word_alignments[].label`; `tokens` dictionary; quality flags; `alignment_metadata`; 39 ARPABET IDs 1–39, blank 0, inventory `asa-arpabet-cmu39` v1.0.0; `DH` phone ID 10 |
| **B. Chưa xác minh** | Chưa có nguồn nào xác nhận; bộ đọc khoan dung và ghi cảnh báo thay vì đoán (§1.5) | xem §1.5 |
| **Cách xác minh mức A→thật** | `asa-m4 audit-m2 --m2-root ../m2` | chạy trên máy có file M2 |

### 1.1. Trường M4 đọc

Cấp cao nhất: `schema_version` (bắt buộc, thuộc `schema.m2_schema_versions`), `sample_id` (bắt buộc), `speaker_id`, `reference_text`,
`alignment_metadata.status` (bắt buộc), `alignment_metadata.qc_summary`, `quality_flags`, `word_alignments`, `tokens`, `canonical_phones`, `provenance`, `phone_alignments` (bắt buộc).

Mỗi phần tử `phone_alignments`: `label_role` (bắt buộc), `start_time`, `end_time` (bắt buộc), và với `label_role == "phone"` bắt buộc thêm
`phone_index`, `canonical_target_phone`. Tùy chọn: `interval_index`, `word_index`, `aligned_label`, `aligned_base_phone`, `aligned_phone_id`,
`canonical_phone_index`, `canonical_target_stress`, `source_tier`, `realized_phone_status`.

**Chỉ bản ghi `label_role == "phone"` được chấm điểm. Silence không bao giờ là phoneme.**
`realized_phone` **không được đọc** (M2 đặt `null`, trạng thái `not_determined_by_forced_alignment`); nếu M2 để giá trị khác `null`, M4 bỏ qua và ghi cờ `m2_realized_phone_present_ignored`.

### 1.2. `canonical_phones` (cấu trúc M2 v1.0, mức A)

```json
{"index": 0, "word_index": 0, "token": "there", "variant_id": "cmudict:there:1",
 "base_phone": "DH", "phone_id": 10, "stress": null,
 "ipa_display": "ð", "selection_method": "..."}
```

* Khi một phần tử có khóa `base_phone`, danh sách được đọc theo **chế độ nghiêm ngặt**: `index` (số nguyên ≥ 0, không trùng), `base_phone` (chuỗi, bỏ dấu nhấn nếu có),
  `phone_id` (số nguyên), `word_index` (số nguyên hoặc `null`), `stress` (`null`, 0, 1 hoặc 2; **0 được giữ nguyên**, không bị coi là rỗng),
  `token`/`variant_id`/`ipa_display`/`selection_method` (chuỗi hoặc `null`). Phần tử sai ⇒ `M2SchemaError`. Danh sách trộn nhiều kiểu phần tử bị từ chối,
  **không bao giờ bỏ rơi lặng lẽ** các phone mục tiêu. Thứ tự và `index` được giữ nguyên, không đánh số lại.
* Các dạng cũ (chuỗi `"IH1"`, dictionary có `phone`/`canonical_target_phone`/`label`…) vẫn được chấp nhận qua bộ đọc khoan dung; nếu không nhận ra, M4 ghi `canonical_phones_unparsed`
  **và** cờ `canonical_phones_unavailable_missing_target_check_skipped` (việc phát hiện phone mục tiêu thiếu khoảng bị tắt – nói rõ ra, không im lặng).
* `phone_id` được **đối chiếu với kho phone** (§1.3): sai id, id trùng blank, hoặc phone ngoài kho ⇒ `InventoryMismatchError`.
* Kiểm tra nhất quán giữa `canonical_phones` và `phone_alignments`: mỗi khoảng phone có `canonical_phone_index` phải trỏ tới một phone mục tiêu tồn tại và **cùng nhãn gốc**
  (`canonical_target_phone`); không thì phone đó `not_evaluated` với mã `canonical_target_inconsistent`. Phone mục tiêu **không có khoảng** ⇒ vẫn được liệt kê
  (`missing_phone_interval`, cờ `target_phones_without_interval`). Chỉ số có khoảng trống ⇒ cờ `canonical_phone_indices_not_contiguous`.

### 1.3. `phone_id`, kho phone và mức xác minh

`aligned_phone_id` và `canonical_phones[].phone_id` **không** dùng làm mục tiêu hay giả thuyết; chúng dùng để **kiểm tra chéo** kho phone của M4.
Sai lệch ⇒ dừng (`InventoryMismatchError`): mọi cột hậu nghiệm sẽ bị gán sai. M4 **không bao giờ tự đổi ID**.

So sánh một phần **không** được gọi là xác minh đầy đủ. Bốn trạng thái (`phone_inventory.verification`):

| Trạng thái | Điều kiện |
|---|---|
| `full_mapping_loaded_from_file_and_observed_ids_match` | ánh xạ đầy đủ nạp từ file (`--phone-to-id` / `inventory.path`) **và** ≥ 1 `phone_id` quan sát được, tất cả khớp |
| `full_mapping_loaded_from_file_no_observed_ids` | nạp đủ từ file, bản ghi không có `phone_id` |
| `observed_ids_match_partial_only` | kho mặc định kèm theo; các id quan sát được khớp ⇒ chỉ chứng minh các phone **đã quan sát** |
| `unverified` | kho mặc định, không có id nào |

Khối `phone_inventory` còn ghi: `n_phones_in_inventory`, `n_distinct_phones_observed`, `n_unobserved_phones`, `n_observations_checked`, `observed_sources`,
`full_mapping_loaded_from_file`, `inventory_source` (tên file), `inventory_source_sha256`, `id_version_declared_in_source`, và `fingerprint_sha256`
(SHA-256 xác định của `{id, version, blank, ánh xạ phone→id đã sắp xếp}`; cùng ánh xạ ⇒ cùng vân tay, đổi một ID ⇒ vân tay khác).
M4 **không thể chứng minh** file được nạp *là* file của M2 – nó ghi tên file và SHA-256 để có thể kiểm toán; việc trỏ đúng file là trách nhiệm người chạy.
`inventory.require_verified: true` ⇒ dừng trừ khi trạng thái là một trong hai trạng thái "full_mapping…".

### 1.4. Hash audio (`provenance.inputs.audio.sha256`, mức A)

Vị trí tìm theo thứ tự: `provenance.inputs.audio.sha256`, rồi các khóa phẳng `audio_sha256` / `audio_hash_sha256` / `audio_hash` trong `provenance` và `alignment_metadata`.
Mọi hash tìm thấy được **kiểm tra định dạng** (đúng 64 ký tự hex, chuẩn hóa chữ thường; sai ⇒ `M2SchemaError`); nhiều vị trí mâu thuẫn nhau trong một bản ghi ⇒ `M2SchemaError`.
So với `audio_sha256` của M3 (cũng kiểm tra định dạng, `M3SchemaError`):
* khác nhau ⇒ `InputMismatchError` (không bao giờ coi hai bản ghi âm khác nhau là một);
* một bên thiếu ⇒ theo chính sách `input_checks.require_audio_hash_match`: `false` (mặc định) ⇒ cờ `audio_hash_not_comparable` và `provenance.audio.audio_hash_check = "not_comparable"`;
  `true` ⇒ `InputMismatchError`;
* trùng ⇒ `provenance.audio.audio_hash_check = "matched"`.

### 1.5. Điều VẪN chưa xác minh (mức B)

* Tên khóa **bên trong** từng `tokens[]` (bộ đọc chấp nhận `token` / `text` / `word` / `normalized` / `label`); giá trị thật của `variant_id`, `selection_method`, `ipa_display`.
* Hình dạng chính xác của `alignment_metadata.qc_summary` và các giá trị `alignment_metadata.status` ngoài `success`.
* Từ vựng mã và mức độ của `quality_flags` ngoài `variant_unselected`, và việc có cờ riêng cho "thiếu TextGrid"/"token chưa phân giải". Phát hiện hiện dựa vào trạng thái, mã cờ cấu hình, và việc không có phone.
  Hãy chạy `audit-m2` để liệt kê từ vựng thật rồi điền `alignment_qc.error_flag_codes` / `info_flag_codes` / `word_blocking_flag_codes`.
* Dạng của `canonical_target_phone` trong `phone_alignments` (nhãn gốc hay có số nhấn) – M4 chấp nhận cả hai.
* Hình dạng của `configs/id_to_phone.json` và `configs/phoneme_inventory.json`; `phone_to_id.json` có tự khai báo `inventory_id`/`version` hay không
  (M4 ghi `id_version_declared_in_source` và cờ `inventory_id_version_not_declared_in_file` khi thiếu).
* Việc **toàn bộ** 39 ID trong `phone_to_id.json` thật trùng kho kèm theo: ví dụ chủ sở hữu chỉ xác nhận `DH = 10` và cấu trúc chung. Kho kèm theo sắp theo bảng chữ cái;
  chỉ `audit-m2` (so sánh đủ 39 phone) hoặc `--phone-to-id` mới loại bỏ rủi ro này.

## 2. Đầu vào M3 – hợp đồng đề xuất v1.0 (CHƯA có M3 thật)

> Nếu M3 thật đã có schema riêng, hãy viết một adapter riêng tạo `M3Evidence` thay vì sửa M3.

### 2.1. `S001.m3.json`

```json
{
  "schema_version": "1.0",
  "kind": "asa_m3_phone_posteriors",
  "sample_id": "S001",
  "speaker_id": "SPK_XXXX",
  "phone_inventory_id": "asa-arpabet-cmu39",
  "phone_inventory_version": "1.0.0",
  "ctc_blank_id": 0,
  "num_classes": 40,
  "num_frames": 45,
  "scores_type": "probabilities",
  "scores_file": "S001.m3.npz",
  "scores_sha256": "…(SHA-256 của NPZ, bộ xuất M3 luôn ghi)…",
  "scores_key": "scores",
  "audio_sample_rate_hz": 16000,
  "audio_duration_seconds": 0.9,
  "audio_sha256": "…(tùy chọn nhưng nên có)…",
  "model_name": "ten-mo-hinh",
  "model_revision": "…",
  "frame_timing_type": "intervals",
  "decoding_mode": "ctc_greedy"
}
```

Bắt buộc: `schema_version, kind, sample_id, phone_inventory_id, phone_inventory_version, ctc_blank_id, num_classes, num_frames, scores_type,
scores_file, scores_key, audio_duration_seconds, frame_timing_type, model_name`.
`audio_sha256` (tùy chọn) nếu có phải đúng 64 ký tự hex, sai ⇒ `M3SchemaError`. `decoding_mode` bắt buộc **nếu** NPZ có `decoded_phone_ids`. `phone_to_id` (tùy chọn) nếu có phải **trùng** kho phone.

`scores_sha256` gắn JSON với đúng tệp NPZ: 64 ký tự hex **chữ thường** của nguyên văn byte trong NPZ. M4 đọc NPZ một lần, băm, so sánh rồi nạp mảng từ chính các byte đó.
Khớp ⇒ `provenance.inputs.m3_scores_integrity_verified = true`; sai định dạng (kể cả `null`) hoặc không khớp ⇒ `M3SchemaError`; không có trường này (tệp cũ) ⇒ vẫn đọc được nhưng giá trị là `false`.
Trạng thái này không liên quan đến `calibration.scope.verified`, và không phải chữ ký số. `scores_file` phải là đường dẫn tương đối nằm trong thư mục của JSON; muốn đọc NPZ ở nơi khác thì truyền `--m3-scores`.

Tùy chọn: `phone_to_id` (đối tượng, id là số nguyên) và `class_order` (`<blank>` rồi 39 phone theo thứ tự id). Nếu có thì phải khớp kho phone; sai ⇒ `InventoryMismatchError` (sai kiểu `phone_to_id` ⇒ `M3SchemaError`).

### 2.2. `S001.m3.npz`

| Mảng | Hình dạng | Bắt buộc | Ghi chú |
|---|---|---|---|
| `scores` (tên theo `scores_key`) | `[T, 40]` | có | khai báo `scores_type`; hàng = khung, cột = ID 0..39 (0 = blank) |
| `frame_start_seconds`, `frame_end_seconds` | `[T]` | khi `frame_timing_type="intervals"` | `end > start`, `start` tăng nghiêm ngặt, khung không chồng lấn, nằm trong thời lượng audio (+dung sai) |
| mảng tên `frame_timing_key` | `[T]` | khi `frame_timing_type="centers"` | tâm khung tăng nghiêm ngặt, trong thời lượng audio |
| `decoded_phone_ids` | `[K]` | không | đã gộp CTC, không blank, ID thuộc kho |
| `decoded_phones` | `[K]` | không | nếu có phải khớp `decoded_phone_ids` |
| `decoded_start_seconds`, `decoded_end_seconds` | `[K]` | không (cần cho chèn) | |
| `decoded_confidence` | `[K]` | không | |

### 2.3. Quy tắc từ chối

M4 **từ chối** (không đoán): `frame_timing_type` khác `intervals`/`centers` (ví dụ chỉ có "frame shift"); thiếu mảng thời gian; độ dài thời gian ≠ `num_frames`;
timestamp trùng/không tăng/chồng lấn; thời gian vượt thời lượng audio; `audio_duration_seconds` ≤ 0 hoặc không hữu hạn;
`scores` sai hình dạng so với `(num_frames, num_classes)`; NaN/Inf; xác suất tổng hàng ≠ 1; log-xác suất không chuẩn hóa; kho phone / blank / số lớp không khớp;
chuỗi giải mã thiếu `decoding_mode` hoặc thuộc loại ràng buộc theo mục tiêu; ID giải mã ngoài kho (kể cả blank).

### 2.4. Tính độc lập

Dự đoán M3 phải sinh từ audio, **không** được sao chép/ép trùng chuỗi phone kỳ vọng của M2. M4 không thể tự chứng minh điều này;
nó chỉ ép khai báo `decoding_mode` và từ chối các chế độ bị ràng buộc theo mục tiêu.

## 3. Đầu ra M4 – `asa_m4_mdd_result` (schema 1.0)

Các khóa cấp cao: `schema_version, kind, sample_id, speaker_id, reference_text, m2_source, m3_source, phone_inventory, analysis_status,
phone_results, insertion_candidates, word_results, summary, calibration, quality_flags, provenance`.
`validate_output()` (trong `schemas/m4_output.py`) kiểm tra cấu trúc và các bất biến sau; CLI chạy nó trước khi ghi file:

* `analysis_status ∈ {scored_uncalibrated, scored_calibrated, insufficient_alignment_quality}`.
* `decision ∈ {correct, substitution, deletion, insertion, uncertain, not_evaluated}`; `error_type` bằng `decision` khi là lỗi, `null` ngược lại.
* **Không có quyết định dứt khoát và không có `calibrated_confidence` khi `calibration.applied = false`.**
* Không có NaN/Inf (số không tính được là `null`).

### 3.1. Bản ghi phone

`phone_index, canonical_phone_index, word_index, word, target_phone, target_phone_id, target_stress, start_time, end_time, duration, frames_used,
target_posterior_mean, target_mean_log_posterior, best_competing_phone, best_competing_phone_id, best_competing_posterior_mean, log_margin,
blank_posterior_mean, posterior_entropy, predicted_phone_hypothesis, error_candidate, decision, error_type, calibrated_confidence,
calibrated_error_probability, evidence, reason_codes`. Giá trị không tính được là `null`.

* `calibrated_confidence`: xác suất đã hiệu chỉnh rằng *phán quyết đúng/sai ở mức phone* là chính xác (không bao gồm đúng kiểu lỗi). Chỉ có với Platt/isotonic.
* `calibrated_error_probability`: `P(lỗi | điểm)` đã hiệu chỉnh. Hai trường này **không phải** hậu nghiệm thô.
* Không dùng tên `realized_phone` ở bất kỳ đâu trong đầu ra (có test kiểm tra).

### 3.2. Bản ghi chèn (`insertion_candidates[]`)

`decoded_phone, decoded_phone_id, start_time, end_time, decoded_confidence, after_phone_index, after_canonical_phone_index, before_phone_index,
word_index, word, candidate_type="insertion", decision="uncertain", has_timestamp, error_type=null, calibrated_confidence=null, reason_codes, evidence`.
Danh sách chỉ gồm ứng viên định vị được trong audio (chuỗi giải mã có mốc thời gian).

Các số đếm trong `summary`:

* `n_insertion_candidates` = số bản ghi trong `insertion_candidates[]` (nghĩa schema 1.0, không đổi);
* `n_insertion_candidates_detected` = mọi ứng viên chèn do căn chỉnh chuỗi tìm ra, kể cả ứng viên không được liệt kê
  vì chuỗi giải mã không có mốc thời gian;
* `n_insertion_candidates_with_timestamp + n_insertion_candidates_without_timestamp = n_insertion_candidates_detected`.

`validate_output()` kiểm tra hai bất biến này khi có `n_insertion_candidates_detected`.

### 3.3. Bản ghi từ (`word_results[]`)

`word_index, word, n_expected_phones, n_analyzed_phones, n_correct, n_error_decisions, n_error_candidates, n_uncertain, n_not_evaluated, n_insertion_candidates, status`
với `status ∈ {not_evaluated, scored_uncalibrated, contains_error, uncertain, partially_evaluated, all_correct}`. **Không có điểm phát âm số** (chưa có phương pháp đã kiểm chứng).

### 3.4a. Khối `calibration`

`applied, method, calibration_version, feature, uncertain_band_width, development_speakers, scope`. `scope` là `null` khi
không áp dụng hiệu chỉnh; khi có, gồm `m3_checkpoint_sha256, outer_fold_speaker, outer_seed, m3_hidden_state_layer,
m3_encoder_revision, m3_temperature, development_speakers, verified, status` với `status ∈ {unscoped, verified, verified_in_sample_speaker}`
(quy tắc so khớp ở [`calibration.md`](calibration.md#phạm-vi-m3-của-artifact-scope)).

### 3.4. Khối `phone_inventory` và `provenance.audio`

`phone_inventory`: `id, version, ctc_blank_id, num_classes, id_version_declared_in_source, verification, full_mapping_loaded_from_file, n_phones_in_inventory,
n_distinct_phones_observed, n_unobserved_phones, n_observations_checked, observed_sources, inventory_source, inventory_source_sha256, fingerprint_sha256` (ngữ nghĩa ở §1.3).
`provenance.audio`: `m2_audio_sha256`, `m3_audio_sha256`, `audio_hash_check` (`matched` | `not_comparable`; khác nhau thì không bao giờ tới được đầu ra vì đã dừng) (§1.4).

### 3.5. Tái lập

JSON xác định (khóa theo thứ tự cố định, không NaN, UTF-8, `\n`). Không có dấu thời gian mặc định (`output.include_timestamp: false`) nên hai lần chạy cho file giống hệt từng byte.
`provenance` ghi: phiên bản M4/Python/NumPy, băm và toàn bộ cấu hình, băm SHA-256 của file M2/M3/NPZ, vân tay kho phone, cách xử lý điểm M3, nguồn chuỗi giải mã.

## 4. Nhãn vàng – CSV (`evaluation/gold.py`)

Đây là hợp đồng CSV *trung lập*. Một conversion thực nghiệm đã kiểm toán cho bốn speaker tiếng Việt được mô tả trong
[`evaluation.md`](evaluation.md) và [`m4_loso_protocol_2026-12-08.md`](../../../docs/reports/m4_loso_protocol_2026-12-08.md).
Không dùng trực tiếp canonical/forced labels làm realized phone; nguồn khác vẫn phải qua kiểm toán trước khi chuyển đổi.

| Cột | Bắt buộc | Ghi chú |
|---|---|---|
| `sample_id`, `speaker_id`, `label` | có | `label ∈ {correct, substitution, deletion, insertion}` |
| `phone_index` | với correct/substitution/deletion | `phone_index` của M2 |
| `realized_phone` | với substitution và insertion | |
| `insertion_after_phone_index` | với insertion | `phone_index` M2 của phone đứng trước; trống = đầu câu |
| `target_phone`, `l1` | không | `target_phone` được đối chiếu với dự đoán |
| `split` | không | `train` / `dev` / `test`; `calibrate` chỉ đọc `dev`, `evaluate` chỉ đọc `test` |

## 5. Artifact hiệu chỉnh – `asa_m4_calibration` (schema 1.0)

`schema_version, kind, calibration_version, created_at, method, feature, objective, uncertain_band_width, inventory{id,version,fingerprint_sha256},
development_data{annotation_sha256, predictions_sha256, split_filter, n_phone_instances, n_error, n_correct, n_speakers, speaker_ids, phone_counts, …},
global_model, phone_models, metrics{in_sample, cross_validation}, settings, notes`.
Mô hình: `{"type":"threshold","threshold":t}` (lỗi nếu `score < t`), `{"type":"platt","a","b","threshold_p_error"}`, `{"type":"isotonic","x","y","threshold_p_error"}`.
Khi nạp, kho phone của artifact phải khớp kho M4 (id, version, vân tay), và mọi phone trong `phone_models` phải có trong kho.

### 5.1. Quy tắc khi nạp

Artifact sai cấu trúc bị từ chối bằng `CalibrationError` nêu tên trường (ví dụ `phone_models.AA.threshold`); M4 không tự sửa.
Số phải hữu hạn; `true`/`false`, chuỗi, `NaN`, `Infinity` không được tính là số.

| Nhóm trường | Khi thiếu | Khi có nhưng sai |
|---|---|---|
| `kind`, `schema_version`, `method`, `feature`, `global_model`, `phone_models`, `uncertain_band_width`, `development_data`, `inventory` | từ chối | từ chối |
| `calibration_version`, `created_at`, `objective` (chuỗi); `metrics`, `settings` (object); `notes` (danh sách chuỗi) | `""`, `{}`, `[]` | từ chối |
| `development_data`: `m3_checkpoint_sha256`, `outer_fold_speaker`, `outer_seed`, `m3_hidden_state_layer`, `m3_encoder_revision`, `m3_temperature` | không ghi phạm vi / T (xem [calibration.md](calibration.md), "Phạm vi M3 của artifact") | từ chối |
| `development_data.speaker_ids` | từ chối (các kiểm tra rò rỉ người nói cần trường này) | từ chối |
| `inventory.fingerprint_sha256` | chỉ so `id` và `version` | từ chối |
| Khóa lạ | – | bỏ qua, không làm đổi quyết định |

| Loại mô hình | Điều kiện |
|---|---|
| `threshold` | `threshold` hữu hạn, **không** giới hạn trong [0, 1] vì là điểm thô |
| `platt` | `a < 0` (như bộ khớp yêu cầu), `b` hữu hạn, `threshold_p_error` trong [0, 1] |
| `isotonic` | `x`, `y` cùng độ dài ≥ 2; `x` tăng nghiêm ngặt; `y` là `p_lỗi` trong [0, 1] và **không tăng**; `threshold_p_error` trong [0, 1] |

* Loại mô hình phải khớp `method`. `phone_models` khác rỗng khi và chỉ khi `method = phone_specific_threshold`; khóa là phone ARPABET viết hoa, không có số trọng âm.
* `uncertain_band_width ≥ 0`, theo đơn vị điểm với `threshold` và theo đơn vị `p_lỗi` với `platt`/`isotonic` (độ rộng > 1 khi đó làm mọi quyết định thành `uncertain`).
* `development_data.speaker_ids` phải là danh sách không rỗng các chuỗi không rỗng (phép kiểm tra rò rỉ người nói cần nó).
* Nếu có `m3_hidden_state_layer`, `m3_encoder_revision` hoặc `m3_temperature` thì phải có `m3_checkpoint_sha256`; chỉ có fold/seed (artifact cũ) ⇒ artifact không phạm vi.
* `threshold_p_error` được phép là số liền dưới 0 (≈ −5e-324): bộ khớp tạo ra giá trị này khi gắn cờ mọi phone dev.
* `uncertain_band_width` và `phone_models` là bắt buộc vì mọi phiên bản bộ ghi đều ghi chúng; mặc định ngầm sẽ che lỗi gõ sai tên khóa. `schema_version` vẫn là 1.0.
