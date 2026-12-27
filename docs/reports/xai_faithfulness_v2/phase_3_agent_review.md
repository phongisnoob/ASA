# Phase 3: review độc lập

Một agent không viết code hay báo cáo đã soát (chỉ đọc, code tính lại riêng). Đây là máy soát, không phải người.

**Tính lại khớp:** H1, H2, p, Holm, Shapley, tương tác từng cặp, khoảng tin cậy (lệch < 5·10⁻⁶); mọi số biểu diễn theo tầng; nhóm của 48 âm thật rời nhau, phủ hết, phần giữ lại không đổi một mẫu nào. Không có lỗi nghiêm trọng trong code.

| # | Mức | Phát hiện | Xử lý |
|---|---|---|---|
| 1 | Cao | H1 đo trên hiệu điểm nên che tương tác giống nhau ở hai loại âm; không được gọi 7c19bf8 là cộng tính | Thêm tương tác theo loại âm (hậu nghiệm), sửa mục 1, 3, 8 và phần soát công thức |
| 2 | Vừa | "7c19bf8 không có phần này" sai: có, ngược chiều | Đã sửa |
| 3 | Vừa | Giải thích "nhờ biết âm đích là âm gì" chưa có phép kiểm | Thêm phép đoán từ người nói khác; nêu vai trò vị trí và độ dài đoạn |
| 4 | Vừa | Câu "ranh giới âm có ý nghĩa hơn mốc mili giây" không có căn cứ | Đã bỏ, thay bằng so sánh với cửa sổ 100 ms |
| 5 | Vừa | Câu về 7c19bf8 và vùng xa dễ hiểu sai | Tách độ đổi của điểm và mất khoảng cách |
| 6 | Vừa | "Bằng chứng đọc đúng" chỉ là một cách hiểu | Nêu cả hai cách |
| 7 | Vừa | Test bắt 8 trong 24 lỗi cấy | Thêm test cho phần tạo sóng, nền, trạng thái, vòng chấm, thống kê và tầng; nay 28 test |
| 8 | Thấp | Ba đoạn nền cùng một nguồn; câu L2 thiếu khoảng lặng; lần chạy thử; đích × xa không lặp lại trên L2 | Đã ghi vào báo cáo |

Chạy lại đúng 24 lỗi đó bằng script của reviewer sau khi thêm test: bắt cả 24, bản không lỗi vẫn đạt. Agent chỉ đọc, không tạo lại từ audio: phần chọn khung cho phân tích tầng và đường chuẩn hóa tự do.

## Cổng Phase 3

| Điều kiện | Kết quả |
|---|---|
| Nhóm rõ và tái lập được | Đạt |
| Công thức tương tác có test tính tay | Đạt |
| Shapley đủ 16 liên minh, kiểm tổng | Đạt |
| Không lệch tầng khi dùng head | Đạt: head chỉ nhận tầng 18; tầng khác chỉ đo biểu diễn |
| Nhận định giới hạn trong phép can thiệp đã thử | Đạt sau khi sửa |
| Thống kê và review độc lập | Đạt sau khi sửa |

**Cổng đạt.** Kết quả vẫn chỉ đúng cho phép bỏ vùng, hai hệ và hai bộ dữ liệu này.
