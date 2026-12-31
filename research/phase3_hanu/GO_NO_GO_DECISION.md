# Quyết định giai đoạn 3: HANU

Ngày 2026-12-31. Lead (AI) đề xuất sau năm luồng rà soát và một luồng phản biện. **Không phải phản biện của con người. Người phụ trách dự án là người quyết định cuối cùng.**

## A. Quyết định

# NO-GO

**Không gán nhãn HANU, không mở nghiên cứu trên HANU lúc này.** Có thể mở lại nếu đủ điều kiện ở mục J.

| Cổng | Kết quả | Lý do ngắn |
|---|---|---|
| 1. Nguồn gốc | **Không đạt** | README khẳng định có đồng thuận và thỏa thuận, nhưng chưa thấy văn bản nào |
| 2. Đạo đức, đồng thuận | **Không đạt** | Không có phê duyệt hay miễn xét. Chín hồ sơ phải có trước |
| 3. Đo đúng thứ cần đo | Đạt một phần | Phát hiện lỗi: hợp lý. Chẩn đoán âm cuối: yếu |
| 4. Độ tin cậy của nhãn | **Chưa biết** | Chưa có pilot. Ở nghiên cứu khác, kappa đúng/sai thường 0,3–0,6 |
| 5. Thống kê | Đạt cho mọi âm gộp lại; **không đạt** cho âm tắc cuối | 10 câu chỉ có khoảng 23 âm tắc cuối |
| 6. Tính mới | **Không đạt** | Phần còn lại chủ yếu là lặp lại trên người Việt; hai bài gần nhất chưa đọc toàn văn |
| 7. Đánh giá độc lập | Đạt một phần | Không ai trong 158 người là "chưa bị chạm". 24 người test không vào train |

Bản nháp đầu của lead là CONDITIONAL GO. Phản biện F bỏ phiếu NO-GO. Lead đổi ý vì hai cổng bắt buộc đang trượt, và vì nút thắt khoa học (số người gán) không phải thứ HANU giải quyết được.

## B. Lý do mạnh nhất để làm

- Dữ liệu tốt hơn L2-ARCTIC ở số người Việt: 158 so với 4.
- Hướng A có câu trả lời hữu ích cả khi kết quả xấu.
- Quy trình gán nhãn đã được thiết kế khá chặt.

## C. Lý do mạnh nhất để bác

1. Chưa có văn bản nào chứng minh người nói đồng ý cho việc này.
2. Với hai người gán, bài chỉ nói được về hai người đó. Thêm người nói không sửa được.
3. Dữ liệu có thể không được chia sẻ, nên phần đóng góp lớn nhất của một ngữ liệu mất đi.

## D. Hướng nghiên cứu

Không chọn hướng nào trên HANU. Nếu mở lại, hướng A (độ tin cậy của nhãn) là hướng ít yếu nhất. Nghiên cứu nhỏ trên dữ liệu công khai (hướng D) phải xét riêng. Chi tiết: [so sánh](RESEARCH_DIRECTION_COMPARISON.md).

## E. Khả thi về gán nhãn

Con số cho phương án 20 người × 10 câu, **nếu** được mở lại:

| Mục | Ước tính | Độ chắc |
|---|---|---|
| Người nói, bản thu, câu | 20, 20, 200 | Chắc |
| Âm đích | Khoảng 6.600 | Ước tính từ L2-ARCTIC |
| Lỗi | Khoảng 1.600, nếu tỷ lệ lỗi 24% | Giả định |
| Gán đôi | Toàn bộ | Thiết kế |
| Người gán | Hai người, một người phân xử. **Nên từ bốn người trở lên** trên một phần chung | Thiết kế |
| Giờ gán của hai người | 22–38 | Yếu: suy từ tiếng Hà Lan bản ngữ, có thể quá thấp |
| Giờ phân xử | Khoảng 11–19 | Yếu |
| Âm cần phân xử | Khoảng 1.000 (15,6%) | Yếu: suy từ một nghiên cứu khác |

## F. Khả thi về thống kê

- Mọi âm gộp lại: kappa ±0,03 [mô phỏng].
- Phụ âm cuối: khoảng ±0,06. Âm tắc cuối: ±0,10. Âm tắc cuối vô thanh: ±0,14 [tính với giả định].
- Từng người học, từng âm hiếm: **không đủ**.
- Số cũ "200 âm đúng mỗi người" và "4.034 âm": không dùng cho mục tiêu này.

## G. Đạo đức

README của dữ liệu ghi người nói đã đồng ý cho dùng vào nghiên cứu, chỉ theo mục đích đã thỏa thuận, không chia sẻ cho bên thứ ba. Đó là lời khẳng định, **chưa phải bằng chứng**. Luật bảo vệ dữ liệu cá nhân hiện hành đòi sự đồng ý chứng minh được, cho từng mục đích. Chi tiết: [đạo đức](ETHICS_CONSENT_AND_DATA_GOVERNANCE.md).

## H. Tính độc lập khi đánh giá

- P1S01–P1S20: chưa có nhãn, không vào train. Nhưng đầu ra mô hình đã được tạo bốn đợt. **Không gọi là "chưa từng thấy".**
- Mọi người đọc cùng 129 câu, nên HANU không trả lời được gì về câu mới.
- Muốn có nhóm hoàn toàn mới thì phải thu mới.

## I. Đánh giá khả năng công bố

**Yếu ở thời điểm này.** Ngữ liệu 20 người, không chia sẻ được, là chưa đủ. Không có căn cứ để hứa hạng tạp chí nào.

## J. Điều kiện để mở lại

Phải đủ **tất cả**, có văn bản kiểm tra được:

1. Mẫu đồng thuận gốc, có nêu phân tích hoặc phiên âm phát âm; hoặc ý kiến bằng văn bản cho phép dùng lại.
2. Văn bản thỏa thuận với bên cung cấp dữ liệu, nêu ai được dùng và có được công bố nhãn, số tổng hợp hay không.
3. Phê duyệt đạo đức hoặc văn bản miễn xét, **ký trước** khi gán.
4. Đã đọc toàn văn V.E Corpus (2017) và Luong (2026), và câu hỏi vẫn chưa có lời giải.
5. Có ít nhất bốn người gán cho một phần chung, hoặc chấp nhận bằng văn bản rằng kết luận chỉ cho hai người.
6. Đếm được số phụ âm cuối thật trong bộ câu, và sai số cho nhóm chính đạt mức đã viết trước.
7. Pilot trên dữ liệu ngoài HANU-Test đạt tiêu chí đã viết trước.

**Hạn đề xuất: 31/03/2027.** Quá hạn mà thiếu điều kiện 1–3 thì đóng HANU cho mục đích này và chuyển sang thiết kế nhóm mới (hướng E). Ngày này là đề xuất, bạn có thể đổi.

## K. Việc chỉ con người quyết được

1. Hỏi bên cung cấp dữ liệu về hai văn bản ở điều kiện 1 và 2.
2. Hỏi trường: ai xét đạo đức, và ai là bên kiểm soát dữ liệu.
3. Dịch vụ đám mây có nằm trong phạm vi được phép không.
4. Mượn toàn văn hai bài ở điều kiện 4.
5. Có muốn xét riêng nghiên cứu nhỏ trên dữ liệu công khai (hướng D) không.
6. Có cho tải một file của speechocean762 không ([phiếu xin phép](SPEECHOCEAN762_REALIZED_PHONE_AUDIT.md)). Lead khuyến nghị **chưa cần**.
