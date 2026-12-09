# Đánh giá MDD

> Đã chạy một thí nghiệm nghiên cứu 4-fold LOSO trên 466 câu tiếng Việt với M3 Layer 18. Đây không phải
> kiểm định trên người học ASA; kết quả và giới hạn được ghi tại [`m4_loso_protocol_2026-12-08.md`](../../../docs/reports/m4_loso_protocol_2026-12-08.md).
> Fixture tổng hợp chỉ kiểm tra đường ống, không đóng góp vào số liệu thực nghiệm.

## 1. Kiểm toán nhãn L2-ARCTIC đã dùng

Nguồn là `phones` tier trong TextGrid **thủ công** của L2-ARCTIC, qua parser M3 đã dùng cho manifest nhãn phone thực tế.
Các hàng trong manifest 466 câu được đối chiếu lại với audio, annotation TextGrid và archive nguồn; `*`/`err`
không được coi là phone thật. Tập gồm HQTV/PNV/THV/TLV, 466 câu đủ điều kiện và 134 câu bị loại (37/25/40/32 theo speaker;
159 event `*`, 3 event `err`). Forced-alignment tier không làm nhãn perceived.

Nhãn M4 được dựng bằng cách căn chuỗi M2 `canonical_phones` với chuỗi perceived từ manifest bằng minimum-edit
alignment của M4. Tiebreak là diagonal, deletion, insertion; tiebreak thời gian tắt. Nhãn M2 `realized_phone` không
được đọc. Có 15.484 M2 target phones: 11.793 correct, 2.488 substitution, 1.203 deletion; 123 insertion operations
không đưa vào các hàng phone detection. Chuỗi perceived có 14.404 phone, khớp số tham chiếu của M3 Layer 18.
Do M2 G2P và manual canonical tag có thể khác nhau, kết quả được định nghĩa theo target M2 và chuỗi perceived,
không theo tag correctness gốc; mọi chuyển đổi mới cần giữ cùng quy tắc hoặc cung cấp mapping đã adjudicate.

Với dữ liệu khác, không nạp một cột `phoneme` chưa kiểm toán. Xác nhận nó là perceived hay canonical, nguồn là manual
hay forced alignment, inventory/stress/silence rules, hash audio và quy tắc ánh xạ sang `phone_index`. `evaluate` và
`calibrate` dừng khi không có gold hợp lệ.

## 2. Chia dữ liệu theo người nói

* Dùng `asa-m4 make-split` (phân tầng theo L1, xác định theo `--seed`). Mọi câu của một người nói thuộc cùng một tập ⇒ không rò rỉ người nói.
* **Không** chia ngẫu nhiên theo câu. Với bộ dữ liệu mỗi học viên một bản ghi, dùng ID học viên làm `speaker_id`.
* Với L2-ARCTIC nên báo cáo thêm theo nhóm L1. Các bài báo tham khảo cũng giữ người nói test tách khỏi huấn luyện (Xu et al.: 4 người nói test; Peng et al.: 6 người nói test).
* `assert_speaker_disjoint` và các kiểm tra trong `calibrate`/`evaluate` chặn rò rỉ.

## 3. Chỉ số (chỉ tính khi có nhãn vàng; lớp dương = *phát âm sai*)

Định nghĩa, cùng quy ước với Xu et al. (2021) và Peng et al. (2021):

| Chỉ số | Công thức |
|---|---|
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | trung bình điều hòa của precision và recall |
| macro-F1 | trung bình F1 của lớp *sai* và lớp *đúng* |
| FAR (tỉ lệ chấp nhận sai) | FN / (TP + FN) = 1 − recall |
| FRR (tỉ lệ từ chối sai) | FP / (FP + TN) |
| DER (tỉ lệ lỗi chẩn đoán) | DE / (CD + DE) trên các phone *thay thế* được phát hiện đúng; CD: giả thuyết = phone thực tế gán nhãn |
| ROC-AUC, PR-AUC | không cần ngưỡng; dùng `−log_margin` làm "rủi ro" (cũng cho `peak_log_margin`, `target_mean_log_posterior`) |
| Brier, ECE, NLL | chỉ khi có `calibrated_error_probability` (Platt/isotonic); ECE chia khoảng đều `ece_bins` |
| AURC | trung bình selective risk trên n mức coverage (xếp theo confidence của prediction, nhóm hòa tính theo risk cuối nhóm); selective metrics vẫn báo cùng coverage |

Báo cáo (`evaluation.json`, `confusion_matrix.csv`, `summary.txt`) gồm: tổng thể, **theo phone**, **theo loại nhãn vàng**, **theo L1**;
**luôn kèm số mẫu và phân phối lớp**; nhóm nhỏ hơn `min_group_size` chỉ có số đếm (`reason: insufficient_samples`).

Cách xử lý phone không có quyết định dứt khoát:
* Chỉ số "decided" chỉ tính phone có quyết định `correct`/lỗi, kèm `coverage = decided / gold` và số `uncertain`, `not_evaluated`/thiếu dự đoán.
* Khối `detection_all_gold_undecided_as_not_flagged` tính trên *mọi* phone vàng, coi quyết định thiếu là "không gắn cờ" – góc nhìn thận trọng.
* Ma trận nhầm lẫn: hàng = nhãn vàng (`correct`, `substitution`, `deletion`), cột = `correct, substitution, deletion, uncertain, not_evaluated, missing_prediction`.
* Chèn: đo ở mức *ứng viên* (khớp `(sample, after_phone_index, phone)`), vì quyết định chèn chưa được hiệu chỉnh.
* Dự đoán `scored_uncalibrated` không có phone nào "decided" ⇒ báo cảnh báo, chỉ còn AUC không ngưỡng.

Không báo cáo chỉ số không tính được một cách đáng tin cậy: giá trị chia cho 0 là `null`, không phải 0.

## 6. Kết quả LOSO và giới hạn

`asa-m4 evaluate-loso` chạy 4 folds × 3 seeds, 5 calibration methods (`global_threshold`, `phone_specific_threshold`,
`platt`, `isotonic`, `auto`) và OP1/OP2; inner CV là leave-one-dev-speaker-out trên 3 speaker. Mỗi artifact lưu danh sách
speaker dev và runner từ chối mọi overlap với speaker test. Toàn bộ output JSON/CSV/report được mô tả trong báo cáo giao thức.

Một phone không đủ interval khung vẫn nằm trong mẫu số và được tính vào `alignment_exclusion`; ở lần chạy hiện tại
24/15.484 phone target thiếu `min_usable_frames` (0,15%). Tập test từng fold vẫn được báo riêng. Insertion là bảng
candidate-level, không tham gia F1 detection; khi không có gold insertion được adjudicate, precision/recall insertions
để `null`, chỉ báo số candidate và tình trạng timestamp.

Runner xuất `per_run_metrics.csv`, `per_speaker_summary.csv`, `diagnosis_confusion_matrix.csv`,
`top_false_report_groups.csv`, `reliability_diagram.csv`, `evaluation.json` và `report.md`. Ma trận chẩn đoán giữ
các cột `uncertain`/`not_evaluated`; CSV có từng speaker giữ lại qua ba seed và hàng gộp `ALL`.

## 4. Phân tích độ nhạy theo ranh giới

`asa-m4 sensitivity` thử dịch sớm/muộn, thu hẹp, mở rộng ranh giới M2 (δ trong `sensitivity.shift_seconds`) và báo mức thay đổi của đối thủ tốt nhất,
quyết định và `log_margin`. Đây là *thăm dò*, không phải tuyên bố về sai số căn chỉnh thật. Kết quả mẫu trên dữ liệu tổng hợp (đoạn chỉ 5 khung)
(`examples/example_outputs/S001_sensitivity.json`) cho thấy dịch/mở rộng ranh giới 10 ms đổi `|Δ log_margin|` trung bình 5,0–5,9 và 20 ms đổi 5,6–6,6 (thu hẹp nằm gọn trong đoạn đồng nhất thì bằng 0); điều này minh họa **M4 phụ thuộc ranh giới** và không được che giấu.
Để so sánh công bằng khi có dữ liệu thật, hãy chạy trên tập test và báo cáo cả tỉ lệ phone đổi quyết định.

## 5. Quy trình đề xuất khi có dữ liệu thật

1. Kiểm toán chú thích (mục 1) → CSV nhãn vàng có `split`.
2. `make-split` theo người nói; cố định `--seed` và lưu `split.csv`.
3. Chạy M2 → M3 → M4 thô; hiệu chỉnh chỉ trên dev; đóng băng artifact.
4. Chạy M4 có hiệu chỉnh; `evaluate` **một lần** trên test; lưu `evaluation.json`.
5. Báo cáo kèm cảnh báo của evaluator và `quality_flags`; chạy `sensitivity` trên mẫu đại diện.
