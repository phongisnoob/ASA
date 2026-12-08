# Giới hạn và những điều chưa được kiểm chứng

M4 đã được chạy trên 466 câu L2-ARCTIC tiếng Anh giọng Việt qua 4-fold LOSO và 12 checkpoint M3 Layer 18. Kết quả, giao thức và provenance nằm trong [báo cáo LOSO M4 ngày 2026-12-08](../../../docs/reports/m4_loso_protocol_2026-12-08.md). Thí nghiệm này chưa phải kiểm định trên người học ASA và không chứng minh khả năng khái quát hóa sang học viên mới.

## 1. Về mức độ kiểm chứng

| Hạng mục | Trạng thái hiện tại |
|---|---|
| M2/M3 thật | Đã nạp 466 cặp M2/M3; xác minh provenance 12 checkpoint đúng fold/seed, Layer 18, revision XLS-R đã ghim. Manifest annotation được kiểm tra lại với audio, archive và TextGrid thủ công. |
| Nhãn và chuẩn hóa | 15.484 M2 target phones được căn chuỗi với perceived phones thủ công; 11.793 correct, 2.488 substitution, 1.203 deletion. 123 insertion operations không có nhãn adjudicated để chấm precision/recall. Quy tắc và hạn chế ở báo cáo LOSO. |
| Đánh giá | Có kết quả held-out LOSO 4 speaker × 3 seed, nested leave-one-dev-speaker-out calibration. Đây là nghiên cứu trên bốn speaker L2-ARCTIC, không phải validation trên tập người học ASA. |
| Dải OP2 | Ràng buộc FRR ≤ 5% áp dụng trên dev. Test FRR không được bảo đảm; giá trị test tổng hợp qua 12 lượt là 0,0816 ± 0,0266 cho `auto`. |
| Calibration | Brier/ECE/NLL được báo cáo cho Platt/isotonic/auto khi có xác suất. Các artifact được fit trên ba speaker dev; không được chuyển sang mô hình M3, inventory, nhóm L1 hoặc miền dữ liệu khác nếu chưa hiệu chuẩn lại. |
| M2 QC trên dữ liệu khác | Từ vựng quality flag, cấu trúc QC và nguồn inventory cần được audit lại khi đổi phiên bản M2 hoặc dữ liệu. Xem `data_contract.md` §1.5. |
| Chạy Windows | M4 tests, M3 tests, root tests và run LOSO thật đã chạy trong môi trường Windows hiện tại. Môi trường Windows khác vẫn cần kiểm chứng riêng. |
| M2 hiện có | Không sửa module M2. M4 dùng adapter đọc-only; test gốc và test M3 đều đạt trong lần chạy được ghi ở báo cáo giao thức. |

Phần mềm qua được kiểm thử **không** đồng nghĩa M4 đã được kiểm chứng khoa học.

## 2. Giới hạn của phương pháp

1. **Phụ thuộc ranh giới M2.** Điểm phone được tính trên khoảng thời gian của M2 (xấp xỉ). Dịch ranh giới có thể đổi điểm đáng kể
   (xem `S001_sensitivity.json` trên dữ liệu tổng hợp). Có thể giảm bằng lề/nhiễu loạn nhưng không loại bỏ.
2. **Hậu nghiệm CTC "nhọn".** Trung bình hậu nghiệm trên đoạn có thể thấp dù phone đúng vì phần lớn khung thuộc blank. `peak_log_margin`, tỉ lệ khung,
   `blank_is_top_class` giúp nhìn rõ; ngưỡng hiệu chỉnh theo từng `feature` là cách xử lý đúng đắn hơn một ngưỡng tay.
3. **Căn chỉnh chuỗi chỉ là ứng viên.** "Xóa" có thể là M3 bỏ sót phone mà người học thật ra đã nói; "chèn" có thể là nhiễu hoặc âm ngoài lời nói.
   Căn chỉnh theo vị trí không bảo đảm tương ứng thời gian (chỉ được dùng để phá hòa).
4. **Giải mã tham lam** (nếu M3 không cung cấp chuỗi) kém hơn tìm kiếm chùm/LM; được gắn cờ `decoded_sequence_from_m4_greedy_decode`.
5. **Không phát hiện được méo âm** (phát âm lai giữa hai phone). Cần bộ phát hiện đặc trưng âm vị học / thuộc tính lời nói; Shahin et al. nêu rõ hạn chế của mô hình phone phân loại với lỗi không phân loại.
6. **Tính độc lập của M3 không tự kiểm chứng được.** M4 chỉ ép khai báo `decoding_mode`; nếu M3 vô tình dùng văn bản kỳ vọng, M4 không phát hiện.
7. **Hiệu chỉnh phụ thuộc chất lượng nhãn người** (nhãn không nhất quán ⇒ ngưỡng sai). Ngưỡng của một mô hình M3/một nhóm L1 **không** chuyển sang mô hình/nhóm khác;
   đổi M3 phải hiệu chỉnh lại (artifact ghi vân tay kho phone nhưng chưa ghi mô hình M3).
8. **Không có điểm phát âm cấp từ/câu** vì chưa có phương pháp chấm điểm được kiểm chứng; `word_results` chỉ đếm quyết định.
9. **Chèn chưa hiệu chỉnh**; luôn `uncertain`. Chẩn đoán *kiểu lỗi* chưa có độ tin cậy hiệu chỉnh riêng.
10. **Phạm vi ngữ âm.** Kho 39 phone ARPABET; không có dấu nhấn như một lớp, không có thanh điệu, ngữ điệu hay lỗi prosody.
11. **Dữ liệu tổng hợp rất dễ tách.** Chỉ số hoàn hảo trên dữ liệu tổng hợp (ví dụ F1 = 1) chỉ chứng minh việc ghép dữ liệu đúng, không nói gì về hiệu năng thật.
12. **Từ vựng cờ M2 chưa xác minh** (và các phần ở `data_contract.md` §1.5): bộ đọc khoan dung nên có thể bỏ sót tín hiệu chất lượng thật của M2 cho tới khi chạy `audit-m2` và cấu hình `error_flag_codes`. `canonical_phones` dạng M2 v1.0 thì được đọc nghiêm ngặt (sai ⇒ lỗi, không bỏ rơi lặng lẽ).
13. **Không thể chứng minh file kho phone là của M2.** M4 ghi tên file, SHA-256 và vân tay, và so sánh với mọi `phone_id` quan sát được; việc trỏ đúng `configs/phone_to_id.json` là trách nhiệm người chạy.
14. **Hash audio chỉ phát hiện khác bản ghi âm khi cả hai bên có hash.** Mặc định thiếu hash ⇒ cảnh báo `audio_hash_not_comparable`, không dừng; bật `input_checks.require_audio_hash_match` để bắt buộc.

## 3. Việc cần làm trước khi dùng trong sản phẩm

1. Thu thập thêm người học ASA ở nhiều L1, mức năng lực và điều kiện ghi âm; giữ speaker-independent test.
2. Đo độ nhất quán giữa người gán nhãn, adjudicate các trường hợp không đồng thuận và công bố quy tắc target/perceived.
3. Tạo gold insertion riêng nếu cần đo insertion precision/recall; hiện các ứng viên insertion chỉ được đếm theo timestamp.
4. Đánh giá lại OP2 trên nhiều speaker test: giới hạn FRR ở dev không bảo đảm FRR trên speaker mới.
5. Khi thay checkpoint, revision, inventory hoặc nhóm learner, chạy lại hiệu chuẩn LOSO và đánh giá held-out. Calibration artifact hiện chỉ có giá trị trong điều kiện provenance nó được fit.
6. Mở rộng số lượng speaker và báo cáo khoảng tin cậy theo speaker; bốn fold hiện tại không đủ để khẳng định hiệu năng quần thể.
