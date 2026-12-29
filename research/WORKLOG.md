# Worklog

## 2026-12-29: Giai đoạn 1, audit và chốt phạm vi

Prompt khởi động chỉ có quy tắc chung, không nêu nội dung từng giai đoạn. Giai đoạn này được hiểu là audit, tổng quan tài liệu, phạm vi và protocol nháp. Không sửa code mô hình, không train.

- Tạo branch từ `origin/asa-full` (`137aebc`).
- Sáu workstream song song: tài liệu MDD, rubric và chấm điểm, thích nghi miền, dữ liệu, kiến trúc repo, thống kê. Một reviewer độc lập đọc sau khi có bản nháp.
- Lead tự kiểm tra lại: code nhãn giả và loss của nhánh HANU, độ chồng lấn hai cách chia, các hiệu theo người nói (viết script riêng), baseline lời câu, và các bài gần nhất.
- Thay đổi lớn sau phản biện: bỏ "L1 shift" khỏi vị trí luận điểm chính, vì báo cáo ngày 14/12 đã cho thấy hiệu chuẩn cùng L1 ngang với nhiều L1 khác. Hai endpoint chính được định nghĩa lại để không cần nhãn HANU-Cal.

Kiểm tra: xem mục 9 của [01_audit.md](01_audit.md).
