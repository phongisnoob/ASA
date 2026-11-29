# Giới hạn và những điều chưa được kiểm chứng

Tài liệu này nói thẳng những gì **chưa** đúng/chưa biết. Đọc cùng `data_contract.md` §1.0 và §1.5.

## 1. Về mức độ kiểm chứng

| Hạng mục | Trạng thái |
|---|---|
| Logic phần mềm (đọc/xác thực, ánh xạ khung, điểm GOP-like, căn chỉnh chuỗi, luật quyết định, hiệu chỉnh, đánh giá, CLI) | Đã cài đặt; **kiểm thử với dữ liệu tổng hợp** (xem báo cáo cuối) |
| Cấu trúc M2 v1.0 (`canonical_phones` với `base_phone`/`phone_id`, hash audio lồng nhau, kho phone 39+blank) | Đã cài đặt theo **mô tả của chủ sở hữu M2** và kiểm thử bằng **fixture theo hợp đồng** (không phải file M2 thật). **Chưa được tác giả M4 đối chiếu trực tiếp với file M2 thật** (thư mục M2 không truy cập được). Kiểm chứng: `asa-m4 audit-m2` |
| Các phần M2 vẫn chưa xác minh | `tokens[]` (tên khóa bên trong), `qc_summary`, từ vựng cờ ngoài `variant_unselected`, hình dạng `id_to_phone.json` / `phoneme_inventory.json` – xem `data_contract.md` §1.5 |
| Hợp đồng M3 | **Đề xuất**; chưa có M3 thật. Suy luận đầu-cuối thật **chưa kiểm chứng được** |
| Kho phone (ánh xạ ID) | Bản kèm theo (theo bảng chữ cái) **chưa được xác nhận đủ 39 ID** với M2 thật: chỉ biết `DH = 10` từ mô tả. Nạp đủ bằng `--phone-to-id`; mọi trạng thái `observed_ids_match_partial_only` **không** phải xác minh đầy đủ |
| Nhãn MDD của người | **Chưa có**; chưa kiểm toán chú thích |
| Hiệu năng MDD | **Chưa đánh giá thực nghiệm. Không có số liệu hiệu năng.** |
| Windows | Mã dùng `pathlib`/UTF-8 nhưng **chưa chạy thử trên Windows** |
| Gói M2 hiện có | Không có trong môi trường phát triển nên **không thể xác nhận** M2 không bị ảnh hưởng (M4 không import hay sửa M2) |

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

## 3. Việc cần làm khi có dữ liệu thật

1. Chạy `asa-m4 audit-m2 --m2-root ../m2` (so sánh đủ 39 phone, đọc mọi JSON căn chỉnh thật, liệt kê từ vựng cờ); điền `alignment_qc.*_flag_codes`; chạy với `--phone-to-id` và `configs/real_m2.yaml` (`require_verified: true`). Đọc `../m2/docs/data_contract.md` để xác nhận các mục ở §1.5.
2. Viết adapter M3 nếu M3 thật khác hợp đồng đề xuất (khuyến nghị: M3 xuất đúng hợp đồng này).
3. Kiểm toán chú thích → CSV nhãn vàng → chia người nói → hiệu chỉnh dev → đánh giá test **một lần**.
4. Chạy `sensitivity` trên mẫu đại diện và báo cáo kèm theo.
5. Cân nhắc: bộ phát hiện đặc trưng âm vị học cho méo âm; hiệu chỉnh theo L1; hiệu chỉnh chèn; ghi tên/phiên bản mô hình M3 vào artifact.
