# Phase 5: đặc tả chính sách và phản hồi

Bản đầu viết **trước khi mở kết quả Phase 5** (`443a850`); bản này (`offline-2`) sửa sau review an toàn. Code tham chiếu: `scripts/xai_v2/phase5_policy.py`, chỉ dùng ngoại tuyến. M4 không import file này. Có nối vào M4 hay không do kết quả và người dùng quyết định.

## 1. Quy tắc quyết định, xét theo thứ tự

| # | Điều kiện | Trạng thái | Lý do ghi lại |
|---|---|---|---|
| 1 | M2 căn thời gian hỏng | `not_evaluated` | `alignment_failed` |
| 2 | M4 tự trả lời "không chắc" hoặc "chưa chấm" | giữ nguyên | `m4_gave_no_verdict` |
| 3 | Checkpoint hoặc bộ hiệu chuẩn không khớp với chính sách | `uncertain` | `calibration_does_not_match` |
| 4 | Không tính được rủi ro (lỗi XAI, không phải số trong [0, 1]) | giữ phán đoán M4 | `m4_only_no_evidence` |
| 5 | Rủi ro ước lượng cao hơn ngưỡng đặt trên dev | `uncertain` | `risk_too_high` |
| 6 | Còn lại | giữ phán đoán M4 | `accepted` |

- Chính sách chỉ được giữ hoặc giấu phán đoán của M4. **Không bao giờ đổi đúng thành sai hay ngược lại, và không biến "không chắc" của M4 thành phán đoán.** Bản đầu mắc lỗi thứ hai: 456 âm test của 7c19bf8 đã có thể bị báo là "không thấy dấu hiệu sai".
- "Rủi ro" là xác suất phán đoán sai, học từ nhãn dev. Nó không phải điểm chất lượng phát âm.
- Mã chính sách là hash của checkpoint, bộ hiệu chuẩn, ngưỡng và phiên bản. Kết quả lưu dưới mã khác thì không dùng lại.
- Chỉ ghi các trường ở mục 2. Không lưu audio.

## 2. Các trường của một kết quả

| Trường | Loại | Nghĩa |
|---|---|---|
| `policy` | nguồn gốc | mã chính sách |
| `phone` | đầu vào | âm đích trong câu mẫu |
| `m4_state` | phán đoán mô hình | câu trả lời của M4 ở ngưỡng đã đóng băng, quy về bốn trạng thái. M4 thật trả `substitution`, `deletion` (lược đồ còn cho phép `insertion`): nơi gọi phải đổi chúng thành `error`. `decide()` từ chối mọi giá trị khác; phần đổi này **chưa viết và chưa có test**, phải làm trước nếu muốn nối vào M4 |
| `estimated_risk` | độ bất định của mô hình | rủi ro ước lượng, có thể trống |
| `state`, `reason` | quyết định | bảng trên |
| `feedback` | gợi ý học tập | một trong bốn câu cố định |

Không có trường "bằng chứng âm học": Phase 2 không xác nhận được dấu hiệu âm học nào, nên hệ thống không có gì để nói về nó.

## 3. Bốn câu phản hồi

| Trạng thái | Câu |
|---|---|
| `error` | Hệ thống nghi âm /TH/ ở đây chưa đúng. Hãy nghe mẫu và đọc lại từ này. |
| `correct` | Hệ thống không thấy dấu hiệu sai ở âm /TH/. |
| `uncertain` | Hệ thống chưa đủ chắc chắn về âm /TH/. |
| `not_evaluated` | Hệ thống chưa chấm được âm /TH/. |

Nếu một câu nói có âm bị giấu, chỉ hiện **một lần** cho cả câu: "Có âm hệ thống chưa kết luận được. Bạn có thể thu lại câu này nếu muốn." Chưa có bằng chứng rằng thu lại giúp hệ chắc chắn hơn, nên đây là gợi ý, không phải yêu cầu.

**Giới hạn phải nói với giáo viên:** "không thấy dấu hiệu sai" không có nghĩa là đúng; hệ bỏ sót 27% số lỗi (DirectMD) và 53% (7c19bf8) trên EpaDB tính theo cờ OP1 (một phần số bỏ sót của 7c19bf8 được M4 báo là "không chắc", không phải "đúng"), và âm bị nuốt hẳn là loại dễ bỏ sót.

Câu cố định, không sinh bằng mô hình ngôn ngữ, nên không thể thêm chi tiết không có trong dữ liệu.

**Không được nói:** vị trí lưỡi, môi, răng; nguyên nhân ("sai vì..."); âm nào đã được đọc thay; phần trăm chắc chắn; "mô hình nghe thấy..."; nhận định về giọng hay trình độ.

## 4. Test đi kèm
Sai bộ hiệu chuẩn, sai checkpoint, căn thời gian hỏng, thiếu hoặc hỏng số rủi ro, không đổi phán đoán, giữ "không chắc" của M4, đầu vào sai, mã chính sách, từ cấm trong phản hồi: `scripts/tests/test_xai_v2_phase5.py`.
