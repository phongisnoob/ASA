# Worklog

## 2026-12-29: Giai đoạn 1, bản đầu

Prompt khởi động chỉ có quy tắc chung, không nêu nội dung từng giai đoạn. Giai đoạn này được hiểu là audit, tổng quan tài liệu, phạm vi và protocol nháp. Không sửa code mô hình, không train.

- Tạo branch từ `origin/asa-full` (`137aebc`).
- Sáu workstream song song: tài liệu MDD, rubric và chấm điểm, thích nghi miền, dữ liệu, kiến trúc repo, thống kê. Một reviewer độc lập đọc sau khi có bản nháp.
- Lead tự kiểm tra lại: code nhãn giả và loss của nhánh HANU, độ chồng lấn hai cách chia, các hiệu theo người nói (viết script riêng), baseline lời câu, và các bài gần nhất.
- Thay đổi lớn sau phản biện: bỏ "L1 shift" khỏi vị trí luận điểm chính, vì báo cáo ngày 14/12 đã cho thấy hiệu chuẩn cùng L1 ngang với nhiều L1 khác. Hai endpoint chính được định nghĩa lại để không cần nhãn HANU-Cal.

Bốn tài liệu của bản này (`01`–`04`) đã được gộp vào bộ dưới đây và xóa; xem lại ở commit `443c72c`.

## 2026-12-29: Giai đoạn 1, làm lại theo yêu cầu đầy đủ

Yêu cầu chi tiết của giai đoạn 1 đến sau bản đầu. Chỉ thêm tài liệu và script phân tích; không sửa mô hình, không train.

- **Tám subagent:** năm nhóm tài liệu, hai audit code, một reviewer độc lập.
- **Lead tự kiểm tra:** quan hệ branch và CI qua GitHub API; tính lại trùng văn bản LOSO (449/466); đọc các dòng code quyết định của M4; công thức D, D_full trên bài gốc; đọc phần thân DPAC-Net trên trang nhà xuất bản; đọc bốn bài L01–L04; mọi DOI và mã arXiv trong ma trận.
- **Script mới:** `per_learner_feasibility.py`, `selective_feasibility.py`, `shared_task_metrics.py`.

**Hướng đã đổi hai lần, và lý do:**

1. Bản đầu chọn "từ chối trả lời, audio so với lời câu" cộng "hiệu chuẩn sang người Việt".
2. DPAC-Net đã làm phần lớn vế sau. Dữ liệu của ta cũng cho thấy đổi L1 của nhóm hiệu chuẩn gần như không đổi kết quả trên GMU.
3. Cùng dữ liệu đó cho thấy FRR trung bình đạt 5% nhưng khác nhau nhiều giữa người học. Đây thành hướng chính.

**Reviewer độc lập đã làm đổi các kết luận sau:**

- Bản nháp ghi chuẩn hóa theo người học là "không giúp". Điều đó chỉ đúng khi chia trong cùng corpus; trên GMU nó có vẻ có lợi. Đã sửa.
- Nhiễu lấy mẫu trên GMU bị tính thiếu vì mỗi người chỉ có 4 câu. Sau khi sửa, GMU không còn cho thấy chênh lệch vượt nhiễu.
- "Sang corpus khác thì lời hứa hụt" đổi thành "chưa kết luận được".
- 10/15 người hiệu chuẩn đã từng tham gia chọn epoch của mô hình gốc. Đã ghi rõ; phải loại ở giai đoạn 2.
- Điểm khả thi và chi phí của hướng đã chọn hạ từ 4 xuống 3.

## 2026-12-29: chốt hướng

Người phụ trách đồng ý hướng H5, kiểm soát báo oan cho từng người học. Chưa bắt đầu giai đoạn 2.
