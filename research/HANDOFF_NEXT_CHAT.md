# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung giai đoạn 1: `443c72c74a44bb87cd5d6d6ce6a55a8162f1289b`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Audit repo, dữ liệu, thí nghiệm HANU | Xong |
| Tổng quan tài liệu | Một phần: chưa bài nào được đọc trọn vẹn |
| Phạm vi | Đề xuất, chờ tác giả đồng ý |
| Protocol | Nháp, **chưa khóa** |
| Nhãn HANU | Chưa có |
| Thí nghiệm mới, train | Chưa làm |

## Kết luận chính

1. Nhãn hiện có chỉ hỗ trợ MDD mức âm vị, không hỗ trợ chấm điểm phát âm.
2. Phần cải thiện do HANU khoảng 0,003–0,004 AUC, chưa được xác nhận. Thích nghi là phân tích phụ.
3. Lời câu một mình đã đoán lỗi tốt trên eval_600, nên mọi thí nghiệm phải có baseline này.
4. Từ chối trả lời và lệch hiệu chuẩn đã được nghiên cứu một phần trong chính repo.

## Việc cần con người

- Đồng ý hoặc sửa phạm vi trong [03_scope.md](03_scope.md), và chia nội dung với các bài đang làm.
- Lấy toàn văn DPAC-Net (IEEE Access) và Namita & Indra (Springer).
- Hồ sơ đồng thuận, đạo đức và điều khoản công bố của HANU.
- Người gán nhãn cho HANU-Test, sau khi sửa hướng dẫn.

## Giai đoạn 2 đề xuất

Không cần GPU và không cần nhãn mới:

1. Đọc toàn văn các bài ở điều kiện đi tiếp số 1; dừng nếu trùng.
2. Sửa hướng dẫn và công cụ gán nhãn theo mục 6 của protocol.
3. Viết bộ đánh giá RQ1 và RQ2 kèm test; chạy thăm dò trên eval_600 và GMU; tính công suất cho RQ1.
4. Trình protocol để khóa. Chưa mở nhãn HANU-Test.

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md`, `03_scope.md` và `04_protocol_draft.md`, rồi thực hiện Giai đoạn 2 đúng như mục "Giai đoạn 2 đề xuất". Giữ các quy tắc cũ: không merge nhánh HANU, không mở nhãn HANU-Test, không đưa dữ liệu riêng vào repo. Commit, push branch nghiên cứu, cập nhật handoff rồi dừng.
