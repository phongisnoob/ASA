# Phase 5: review độc lập

Một agent không viết code hay báo cáo soát với hai vai: thống kê và an toàn (chỉ đọc, code tính lại riêng). Đây là máy soát, không phải người.

**Tính lại khớp:** AUGRC, AURC từng người nói, bảng chính sách. Không trùng người nói; ngưỡng lấy từ dev; nhãn test chỉ dùng để đo. Định nghĩa AUGRC khớp Traub và cs. theo trí nhớ của agent, không mở lại bài.

**Kết luận của reviewer:** thống kê *duyệt với điều kiện sửa*; an toàn *chưa duyệt cho đến khi sửa mục 1*; đồng ý không nối vào M4.

| # | Mức | Phát hiện | Xử lý |
|---|---|---|---|
| 1 | Cao | Chính sách biến "không chắc" của M4 thành "đúng" | Đã sửa `decide()` và thêm test |
| 2 | Cao | "Khoảng cách tới ngưỡng" mang dấu âm ở 456 âm đó | Ghi vào báo cáo |
| 3 | Vừa | Kết quả 7c19bf8 phụ thuộc cách lập mô hình | Ghi "chưa kết luận được", kèm bốn biến thể |
| 4 | Vừa | "Mất phần lớn cảnh báo đúng" chỉ đúng ở mức 80% trở xuống | Đã sửa |
| 5 | Vừa | Gần như câu nào cũng có âm bị giấu; lời khuyên thu lại lặp quá nhiều | Một gợi ý cho cả câu |
| 6 | Thấp | Chưa kiểm đầu vào | Đã thêm |
| 7 | Vừa | Test để lọt 11 trong 19 lỗi cấy | Thêm test. Chạy lại 18 lỗi (một lỗi không còn áp dụng vì code đã đổi): bắt 17. Lỗi còn lọt là bỏ chốt chặn trùng người nói; hai tập thật không trùng ai |
| 8 | Thấp | Số âm, số cảnh báo làm tròn, chênh lỗi dev/test | Đã sửa |

**Phần B, bản sửa vang của Phase 4:** reviewer tính lại từ dữ liệu thô, số khớp, điểm bản sạch giữa hai lần lệch nhiều nhất 0,011, phần tần số thấp không còn bị khuếch đại. **Duyệt.**

**Xem lại bản đã sửa:** một agent an toàn khác thử 6.336 tổ hợp đầu vào, không có vi phạm nào, và **duyệt như đặc tả tham chiếu ngoại tuyến**. Phê duyệt này không bao gồm việc nối vào M4 hay cho người học dùng. Agent nêu thêm ba điểm về tài liệu (tên trạng thái thật của M4, phạm vi của 456 âm, nghĩa của tỉ lệ bỏ sót); cả ba đã ghi vào đặc tả và báo cáo.

## Cổng Phase 5

| Điều kiện | Kết quả |
|---|---|
| Chỉ im lặng khi bằng chứng không đủ, không tự sửa nhãn | Đạt sau khi sửa |
| So sánh M4, chỉ độ bất định, và có XAI | Đạt |
| Đường rủi ro, độ phủ, recall, báo oan | Đạt |
| Ngưỡng đặt trên dev, test giữ kín | Đạt; test từng dùng ở phase trước để mô tả detector |
| Ngôn ngữ không vượt bằng chứng | Đạt sau khi sửa |
| Reviewer an toàn và thống kê phê duyệt | Đạt cho bản ngoại tuyến: thống kê duyệt với điều kiện sửa mục 2–4 (đã sửa, chưa xem lại); an toàn đã duyệt bản sửa |
| XAI có ích hơn đối chứng | **Không đạt tiêu chuẩn đặt trước** |

**Kết quả: hoàn tất như một nghiên cứu ngoại tuyến có kết quả âm. Không nối vào M4.**
