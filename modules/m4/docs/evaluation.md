# Đánh giá MDD

> Không có kết quả đánh giá thực nghiệm nào trong kho mã này. Dữ liệu tổng hợp trong test chỉ kiểm tra *đường ống*, và tách biệt hoàn toàn khỏi mọi tuyên bố hiệu năng.

## 1. Kiểm toán chú thích (BẮT BUỘC làm trước khi dùng nhãn)

Khi viết M4 không có `all_l1_phoneme_annotations.csv` hay chú thích L2-ARCTIC nào, nên **chưa kiểm toán được**. Trước khi chuyển sang CSV nhãn vàng, hãy trả lời bằng tài liệu đi kèm bộ dữ liệu:

1. Nhãn là phone **mục tiêu** (canonical) hay phone **thực tế** (realized)? Một cột tên "phoneme" chưa chắc là phát âm thực tế.
2. Thay thế có được chú thích tường minh không (cặp mục tiêu→thực tế)? Xóa và chèn được biểu diễn thế nào?
3. Ranh giới phone do người đánh dấu tay hay tự động sinh? Có được adjudicate (thống nhất giữa nhiều người) không?
4. Kho ký hiệu phone nào? Ánh xạ sang kho CMU39 của ASA (gộp/bỏ ký hiệu như `err`, `sil`, `sp`, biến thể dấu nhấn) ra sao?
5. Mốc thời gian có cùng phiên bản audio (tần số lấy mẫu, cắt/đệm) với audio đã đưa vào M2/M3 không?
6. Chỉ số `phone_index` của M2 ↔ vị trí trong nhãn: có thể ghép 1–1 và ổn định không? (Evaluator báo `n_target_phone_label_mismatches` nếu `target_phone` lệch.)

Nếu không có nhãn MDD vàng hợp lệ: **chưa thể đánh giá có giám sát**. `evaluate`/`calibrate` sẽ dừng với lỗi rõ ràng thay vì in số.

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
| Brier, ECE | chỉ khi có `calibrated_error_probability` (Platt/isotonic); ECE chia khoảng đều `ece_bins` |

Báo cáo (`evaluation.json`, `confusion_matrix.csv`, `summary.txt`) gồm: tổng thể, **theo phone**, **theo loại nhãn vàng**, **theo L1**;
**luôn kèm số mẫu và phân phối lớp**; nhóm nhỏ hơn `min_group_size` chỉ có số đếm (`reason: insufficient_samples`).

Cách xử lý phone không có quyết định dứt khoát:
* Chỉ số "decided" chỉ tính phone có quyết định `correct`/lỗi, kèm `coverage = decided / gold` và số `uncertain`, `not_evaluated`/thiếu dự đoán.
* Khối `detection_all_gold_undecided_as_not_flagged` tính trên *mọi* phone vàng, coi quyết định thiếu là "không gắn cờ" – góc nhìn thận trọng.
* Ma trận nhầm lẫn: hàng = nhãn vàng (`correct`, `substitution`, `deletion`), cột = `correct, substitution, deletion, uncertain, not_evaluated, missing_prediction`.
* Chèn: đo ở mức *ứng viên* (khớp `(sample, after_phone_index, phone)`), vì quyết định chèn chưa được hiệu chỉnh.
* Dự đoán `scored_uncalibrated` không có phone nào "decided" ⇒ báo cảnh báo, chỉ còn AUC không ngưỡng.

Không báo cáo chỉ số không tính được một cách đáng tin cậy: giá trị chia cho 0 là `null`, không phải 0.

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
