# Phase 4: review độc lập

Một agent không viết code hay báo cáo đã soát (chỉ đọc, code tính lại riêng). Đây là máy soát, không phải người.

**Tính lại khớp:** đổi AUC, khoảng tin cậy, p, Holm, báo oan, recall, nhiễu cục bộ. SNR, phạm vi nhiễu, mức tiếng nói, băng điện thoại đúng trên câu thật. Giọng babble không trùng người nói test.

| # | Mức | Phát hiện | Xử lý |
|---|---|---|---|
| 1 | Cao | Bộ mô phỏng vang khuếch đại phần dưới 20 Hz | **Đã sửa và chấm lại cả hai mức vang**; giữ số cũ. Mức giảm AUC mới lớn hơn cũ |
| 2 | Cao | Probe "không thêm gì" là bằng chứng yếu | Thêm phép cấy dấu hiệu; thu hẹp kết luận |
| 3 | Cao | Thiếu so sánh: 7c19bf8 trên EpaDB kém mức chỉ biết âm đích | Thêm bảng, kèm AUC trong cùng một âm |
| 4 | Vừa | Chưa probe dữ liệu huấn luyện encoder M3; lời câu trùng với M3 đến 99% | Ghi vào mục 2 và 5 |
| 5 | Vừa | Tiếng nền phòng EpaDB không đều mức | Báo mức thật; không chấm lại |
| 6 | Vừa | Ba câu sai: mức giảm "ở bốn điều kiện", "không vượt đối chứng", "recall thường tăng" | Đã sửa |
| 7 | Vừa | Chọn số để báo: 23% phương sai, nhiễu gần âm đích, thiếu khoảng tin cậy ở bảng báo oan | Đã bổ sung cả các ô không thuận |
| 8 | Vừa | Test để lọt 19 trong 25 lỗi cấy | Thêm test; chạy lại đúng 25 lỗi đó: bắt 24. Lỗi còn lọt (probe chuẩn hóa thiếu một bước trừ) gần như không đổi kết quả trên dữ liệu giả |
| 9 | Thấp | Loại 36 âm không có điểm là thay đổi sau kế hoạch | Đã ghi |

Bản sửa vang do tôi viết và kiểm bằng test; **chưa có người hay agent khác soát lại riêng phần này** tại thời điểm viết.

## Cổng Phase 4

| Điều kiện | Kết quả |
|---|---|
| Điều kiện nhiễu có định nghĩa, tái lập, nguồn gốc | Đạt (`conditions.json`) |
| Không rò rỉ người nói/câu/thiết bị | **Đạt một phần**: không trùng người nói và audio; lời câu trùng, đã ghi; thiết bị **không kiểm được** vì không có nhãn |
| Tách nhạy, dự đoán được nhãn, học tắt | Đạt |
| Khoảng tin cậy, cỡ mẫu, không chỉnh ngưỡng trên test | Đạt |
| Không nói quá miền đã thử | Đạt sau khi sửa |

**Cổng đạt với một giới hạn đã ghi: thiết bị thu.**
