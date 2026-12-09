# Thuật toán M4

Tài liệu này mô tả **chính xác** những gì mã thực hiện: công thức, hướng của điểm, cách xử lý blank, giới hạn.
Mọi giá trị số có thể chỉnh nằm trong `configs/default.yaml`. **Không có ngưỡng nào ở đây là ngưỡng đã được kiểm chứng khoa học.**

## 1. Xử lý điểm số M3 (`acoustic/posterior_processor.py`)

M3 phải khai báo `scores_type`. M4 không đoán.

| `scores_type` | Xử lý | Bị từ chối khi |
|---|---|---|
| `logits` | một lần `softmax` ổn định số học | có NaN/Inf |
| `probabilities` | giữ nguyên (không softmax) | ngoài [0,1] (dung sai `probability_range_tolerance`); tổng hàng lệch 1 quá `prob_row_sum_tolerance` |
| `log_probabilities` | giữ nguyên; kiểm tra bằng log-sum-exp | giá trị > 0 (quá `log_prob_upper_tolerance`); `|logsumexp|` > `log_prob_lse_tolerance` |

Dữ liệu sai bị **từ chối**, không tự chuẩn hóa. Tùy chọn `renormalize_invalid_probabilities: true` luôn ghi cảnh báo
`probabilities_renormalized_...`. Ví dụ: logits bị khai báo nhầm là xác suất sẽ vi phạm kiểm tra tổng hàng ⇒ lỗi rõ ràng.

## 2. Ánh xạ khung → phone (`acoustic/frame_mapper.py`)

Thời gian khung do M3 khai báo (`frame_timing_type`), M4 **không đoán** stride, receptive field hay độ lệch.

* **`intervals`** (ưu tiên): khung `[s_t, e_t]` được chọn nếu chồng lấn với phone `[a, b]` **dương** (lớn hơn `numeric_epsilon_seconds`
  để loại nhiễu dấu phẩy động). Trọng số = độ dài chồng lấn (giây).
* **`centers`**: khung được chọn với trọng số 1 nếu `a ≤ tâm < b` (khoảng nửa mở – quy tắc có tài liệu).
* Có `boundary_margin_seconds` (cắt đối xứng hai đầu), `boundary_start_offset_seconds`, `boundary_end_offset_seconds` (nhiễu loạn để phân tích độ nhạy).
  Khoảng thực dùng được ghi vào `evidence.interval_used`. Nếu lề lớn hơn nửa thời lượng, lề **không** được áp dụng (mã `margin_not_applied_interval_too_short`).
* Không có khung nào ⇒ `not_evaluated` + `insufficient_acoustic_evidence`. Số khung tối thiểu: `min_usable_frames` (điều kiện có đủ dữ liệu, không phải ngưỡng phát âm).
* Đoạn ngắn hơn một khung vẫn được xử lý (chồng lấn một phần), kèm mã `interval_shorter_than_frame`.

Lưu ý: với wav2vec2/XLS-R, bộ mã hóa CNN lấy khoảng 25 ms audio mỗi 20 ms, nhưng đầu ra sau mạng Transformer mang ngữ cảnh của cả câu (Peng et al., 2021, xem `references.md`), nên một khung không gắn chặt với một đoạn 20 ms. Vì vậy thời gian khung phải do M3 khai báo, và M4 coi mốc thời gian phone ↔ khung chỉ là xấp xỉ.

## 3. Bằng chứng âm học (`acoustic/segment_scorer.py`)

Với trọng số chuẩn hóa `w_t` (tổng = 1) và vector hậu nghiệm `P_t` (C = 40 lớp, gồm blank):

```
m             = Σ_t w_t · P_t                         (hậu nghiệm trung bình, gồm blank)
target_mean   = m[target]
đối thủ       = argmax_{c ≠ target, c ≠ blank} m[c]   (blank KHÔNG bao giờ là đối thủ)
log_margin    = log(m[target] + ε) − log(m[đối thủ] + ε)           ε = scoring.epsilon
peak_log_margin = log(max_t P_t[target] + ε) − log(max_c max_t P_t[c] + ε),  c như trên
target_mean_log_posterior = Σ_t w_t · log P_t[target]
```

**Hướng của điểm:** càng cao ⇒ càng ủng hộ target. `log_margin < 0` ⇒ có phone khác được ủng hộ hơn.
Đây là baseline *lấy cảm hứng từ GOP*; **không** tuyên bố trùng với một bản GOP đã công bố.

Các giá trị lưu kèm: số khung dùng, tổng trọng số, xác suất blank trung bình, khối lượng không-blank `1 − m[blank]`,
hậu nghiệm chuẩn hóa không-blank (`m[·]/(1−m[blank])`), entropy trung bình theo khung (`posterior_entropy`, nats), entropy của `m`,
đỉnh hậu nghiệm, tỉ lệ khung mà lớp không-blank mạnh nhất là target (`target_frame_fraction`) hoặc là đối thủ, lớp mạnh nhất trung bình (`top_class`),
và `competitor_tie_count` (số đối thủ hòa nhau ở mức cao nhất; >1 nghĩa là *danh tính đối thủ là tùy ý*).

**Vì sao có cả điểm đỉnh?** Mô hình CTC thường phát "gai" nhọn trên một vài khung và đặt phần lớn khung vào blank. Khi đó hậu nghiệm
*trung bình* trên cả đoạn có thể thấp dù phone đúng (`blank_is_top_class`). `log_margin` bất biến khi chia cho khối lượng không-blank,
nên chuẩn hóa không-blank không làm đổi margin; hãy xem `peak_log_margin` và `target_frame_fraction` khi blank chiếm ưu thế.
Điểm nào dùng để gắn *ứng viên lỗi*: `scoring.primary_score` (`mean_log_margin` mặc định hoặc `peak_log_margin`).

Không có giá trị nào ở trên được gọi là "xác suất phát âm đúng".

## 4. Giải mã CTC (`acoustic/ctc_decoder.py`)

1. Gộp các ID **liên tiếp** giống nhau. 2. Bỏ blank. Blank giữa hai ID giống nhau giữ chúng thành hai token.

```
S S _ S IH IH _ NG K K   →   S S IH NG K
```

Mỗi token có khoảng thời gian `[đầu khung đầu, cuối khung cuối]` và độ tin cậy = trung bình xác suất argmax trên các khung của đoạn.

Chuỗi giải mã dùng cho so sánh: (1) chuỗi do **M3** cung cấp (`decoded_phone_ids`, bắt buộc kèm `decoding_mode` thuộc danh sách cho phép;
giải mã bị ràng buộc theo mục tiêu như `forced_alignment` bị từ chối), hoặc (2) nếu M3 không cung cấp và `allow_m4_greedy_decode: true`,
M4 giải mã tham lam **hậu nghiệm M3** (độc lập với M2; ghi cờ `decoded_sequence_from_m4_greedy_decode`). Chuỗi rỗng bị coi là *không có bằng chứng chuỗi*
(không phải "xóa tất cả").

## 5. Căn chỉnh chuỗi (`diagnosis/sequence_aligner.py`)

Khoảng cách chỉnh sửa (quy hoạch động, kiểu Needleman–Wunsch/Levenshtein) giữa chuỗi mục tiêu M2 (mọi phone có ID hợp lệ, đúng thứ tự)
và chuỗi giải mã. Chi phí (cấu hình): `match_cost=0`, `substitution_cost=1`, `deletion_cost=1`, `insertion_cost=1`.
Nhiều căn chỉnh cùng chi phí ⇒ chọn căn chỉnh có **tổng chồng lấn thời gian** lớn nhất giữa phone mục tiêu và token giải mã (`time_tiebreak`);
hòa tiếp ⇒ ưu tiên đường chéo > xóa > chèn. Kết quả xác định (deterministic).

Thao tác: `match`, `substitution`, `deletion` (mục tiêu không có token), `insertion` (token không có mục tiêu).
**Một sai khác ở mức chuỗi là *ứng viên* lỗi**, không phải lỗi đã xác nhận và không phải độ chắc chắn âm học.

* **Thay thế:** cặp khác phone. **Xóa:** mục tiêu không có token giải mã.
* **Chèn:** token giải mã thừa. **Cần thời gian của token giải mã**: nếu không có, ghi `insertion_detection_unavailable_no_decoded_timing`
  và không tuyên bố phát hiện chèn. Ứng viên chèn gồm `after_phone_index`, `before_phone_index`, `word_index`, thời gian, độ tin cậy giải mã.
  Quyết định chèn luôn là `uncertain` (`insertion_not_calibrated`) ở phiên bản này.
* **Méo âm (distortion):** *không* được suy ra. Cần bộ phát hiện đặc trưng âm vị học (Shahin et al.) – kiến trúc để ngỏ, không bịa nhãn.

## 6. Cây quyết định từng phone (`diagnosis/error_classifier.py`)

Điều kiện tiên quyết: phone được đánh giá (`evaluated`). Nếu không ⇒ `not_evaluated` + mã lý do (xem mục 7).

**Chưa có artifact hiệu chỉnh** ⇒ `decision = uncertain`, `error_type = null`, `calibrated_confidence = null`, mã `not_calibrated`.
Vẫn xuất `error_candidate` khi (a) chuỗi giải mã nói thay thế/xóa, hoặc (b) điểm chính < 0 (đối thủ tốt hơn).

**Đã hiệu chỉnh:** lấy điểm `feature` của artifact → phán quyết `correct` / `error` / `uncertain` (xem `calibration.md`), rồi kết hợp với chuỗi:

| Phán quyết hiệu chỉnh | Chuỗi nói | `decision` | Ghi chú |
|---|---|---|---|
| `correct` | match / không có chuỗi | `correct` | |
| `correct` | thay thế / xóa | `uncertain` | `conflicting_detection_and_sequence_evidence` |
| `error` | thay thế | `substitution` | chẩn đoán từ chuỗi |
| `error` | xóa | `deletion` | chẩn đoán từ chuỗi |
| `error` | match | `uncertain` | mâu thuẫn – *điểm thấp một mình không chứng minh xóa* |
| `error` | không có chuỗi, đối thủ tốt hơn | `substitution` | `acoustic_only_diagnosis` |
| `error` | không có chuỗi, đối thủ không tốt hơn | `uncertain` | `error_detected_type_undetermined` |
| `uncertain` (trong dải không chắc) | bất kỳ | `uncertain` | `score_within_uncertain_band` |

`predicted_phone_hypothesis` chỉ đến từ M3: phone giải mã được căn với mục tiêu, hoặc (không có chuỗi) lớp không-blank có hậu nghiệm trung bình cao nhất.
Nguồn ghi ở `evidence.hypothesis_source`. Khi chuỗi nói "xóa" thì giả thuyết là `null`.

## 7. Bảng mã lý do (`Reason`)

| Mã | Ý nghĩa |
|---|---|
| `not_calibrated` | chưa có artifact hiệu chỉnh ⇒ không quyết định dứt khoát |
| `calibration_speaker_in_development_set` | cờ chất lượng: speaker của mẫu nằm trong tập dev của artifact ⇒ quyết định là in-sample |
| `insufficient_alignment_quality` | căn chỉnh M2 không dùng được |
| `insufficient_acoustic_evidence` | không đủ khung M3 cho phone |
| `zero_duration_interval`, `invalid_interval_timestamps`, `interval_outside_audio` | mốc thời gian M2 không hợp lệ |
| `unsupported_target_phone`, `no_canonical_target`, `missing_phone_interval`, `empty_aligned_label` | vấn đề về mục tiêu / khoảng |
| `word_blocked_by_m2_flag` | từ bị chặn bởi cờ M2 cấu hình trong `word_blocking_flag_codes` |
| `canonical_target_inconsistent` | khoảng phone trỏ tới `canonical_phone_index` không tồn tại hoặc khác nhãn gốc so với `canonical_phones` ⇒ không chấm điểm |
| `interval_shorter_than_frame`, `margin_not_applied_interval_too_short`, `blank_is_top_class_in_segment` | thông tin về bằng chứng |
| `aligner_label_differs_from_canonical` | *thông tin*: nhãn bộ căn chỉnh khác mục tiêu (không dùng làm giả thuyết) |
| `competitor_better_supported` / `target_better_supported` | dấu của điểm chính |
| `sequence_alignment_substitution|deletion|match`, `sequence_evidence_unavailable` | kết quả căn chỉnh chuỗi |
| `score_below_calibrated_threshold`, `score_above_calibrated_threshold`, `score_within_uncertain_band` | luật hiệu chỉnh |
| `conflicting_detection_and_sequence_evidence`, `acoustic_only_diagnosis`, `error_detected_type_undetermined` | tổ hợp bằng chứng |
| `insertion_not_calibrated`, `insertion_detection_unavailable_no_decoded_timing` | chèn |

## 8. Xác thực căn chỉnh M2 (`validation/alignment_validator.py`)

M2 `success` chỉ có nghĩa bộ căn chỉnh tạo được căn chỉnh cho văn bản kỳ vọng – **không chứng minh phát âm đúng**, và mốc thời gian chỉ xấp xỉ.

* Toàn bản ghi không dùng được nếu: trạng thái không thuộc `accepted_statuses`; có cờ mức lỗi (`error_severities`, hoặc mã trong `error_flag_codes`);
  không có phone nào; `phone_index` trùng; mọi phone đều không đánh giá được.
* Cờ thông tin (ví dụ `variant_unselected`) **không** gây lỗi. Cờ lạ dạng chuỗi chỉ là cảnh báo trừ khi nằm trong `error_flag_codes`.
* Từng phone: thiếu mục tiêu, phone ngoài kho, thời gian không hợp lệ/âm/đảo ngược, độ dài 0, vượt quá thời lượng audio (+ dung sai), nhãn trống ⇒ `not_evaluated`.
* `canonical_phones` có phone không có khoảng ⇒ phone đó vẫn được liệt kê (`missing_phone_interval`). Khoảng phone nhất quán với `canonical_phones` (cùng `canonical_phone_index` và nhãn gốc); lệch ⇒ `canonical_target_inconsistent`. Nếu không đọc được `canonical_phones`, cờ `canonical_phones_unavailable_missing_target_check_skipped` nói rõ rằng các kiểm tra này bị bỏ qua.
* Khoảng chồng lấn / không theo thứ tự ⇒ cảnh báo.

## 9. Độ nhạy theo ranh giới (`evaluation/sensitivity.py`)

`asa-m4 sensitivity` chạy lại phân tích với các nhiễu loạn (`shift_earlier`, `shift_later`, `shrink`, `expand`) cho mỗi `sensitivity.shift_seconds`
và báo: số phone đổi đối thủ tốt nhất, đổi quyết định, đổi trạng thái đánh giá, trung bình/tối đa `|Δ log_margin|`.
**M4 không độc lập với ranh giới.** Xu et al. (2021) nhận xét các phương pháp dựa trên likelihood nhạy với độ chính xác căn chỉnh
(chúng tôi chưa tái hiện nhận xét đó).
