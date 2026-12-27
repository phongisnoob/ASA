# Phase 5: đặc tả chính sách và phản hồi

Viết **trước khi mở kết quả Phase 5**. Code tham chiếu: `scripts/xai_v2/phase5_policy.py`, chỉ dùng ngoại tuyến. M4 không import file này. Có nối vào M4 hay không do kết quả và người dùng quyết định.

## 1. Quy tắc quyết định, xét theo thứ tự

| # | Điều kiện | Trạng thái | Lý do ghi lại |
|---|---|---|---|
| 1 | M2 căn thời gian hỏng | `not_evaluated` | `alignment_failed` |
| 2 | Checkpoint hoặc bộ hiệu chuẩn không khớp với chính sách | `uncertain` | `calibration_does_not_match` |
| 3 | Không tính được rủi ro (lỗi XAI, thiếu số) | giữ phán đoán M4 | `m4_only_no_evidence` |
| 4 | Rủi ro ước lượng cao hơn ngưỡng đặt trên dev | `uncertain` | `risk_too_high` |
| 5 | Còn lại | giữ phán đoán M4 | `accepted` |

- Chính sách chỉ được giữ hoặc giấu phán đoán của M4. **Không bao giờ đổi đúng thành sai hay ngược lại.**
- "Rủi ro" là xác suất phán đoán sai, học từ nhãn dev. Nó không phải điểm chất lượng phát âm.
- Mã chính sách là hash của checkpoint, bộ hiệu chuẩn, ngưỡng và phiên bản. Kết quả lưu dưới mã khác thì không dùng lại.
- Chỉ ghi các trường ở mục 2. Không lưu audio.

## 2. Các trường của một kết quả

| Trường | Loại | Nghĩa |
|---|---|---|
| `policy` | nguồn gốc | mã chính sách |
| `phone` | đầu vào | âm đích trong câu mẫu |
| `m4_flagged` | phán đoán mô hình | M4 có đánh dấu ở ngưỡng đã đóng băng không |
| `estimated_risk` | độ bất định của mô hình | rủi ro ước lượng, có thể trống |
| `state`, `reason` | quyết định | bảng trên |
| `feedback` | gợi ý học tập | một trong bốn câu cố định |

Không có trường "bằng chứng âm học": Phase 2 không xác nhận được dấu hiệu âm học nào, nên hệ thống không có gì để nói về nó.

## 3. Bốn câu phản hồi

| Trạng thái | Câu |
|---|---|
| `error` | Hệ thống nghi âm /TH/ ở đây chưa đúng. Hãy nghe mẫu và đọc lại từ này. |
| `correct` | Hệ thống không thấy dấu hiệu sai ở âm /TH/. |
| `uncertain` | Hệ thống chưa đủ chắc chắn về âm /TH/. Hãy thử thu lại câu này. |
| `not_evaluated` | Hệ thống chưa chấm được âm /TH/. Hãy thu lại cả câu. |

Câu cố định, không sinh bằng mô hình ngôn ngữ, nên không thể thêm chi tiết không có trong dữ liệu.

**Không được nói:** vị trí lưỡi, môi, răng; nguyên nhân ("sai vì..."); âm nào đã được đọc thay; phần trăm chắc chắn; "mô hình nghe thấy..."; nhận định về giọng hay trình độ.

## 4. Test đi kèm
Sai bộ hiệu chuẩn, sai checkpoint, căn thời gian hỏng, thiếu hoặc hỏng số rủi ro, không đổi phán đoán, mã chính sách, từ cấm trong phản hồi: `scripts/tests/test_xai_v2_phase5.py`.
