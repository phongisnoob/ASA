# Quyết định: NO-GO

Ngày 2026-12-31. Quyết định của lead sau năm luồng kiểm tra độc lập. Người phụ trách chưa phản hồi.

**Cập nhật cùng ngày:** H6 ở mục 3–4 đã được kiểm tra và cũng **NO-GO**, xem [H6](../h6/H6_GO_NO_GO.md).

**H5 không được chuyển sang giai đoạn 3.** Không khóa protocol, không chạy suy luận cho H5.

## 1. Vì sao H5 không đứng vững

| | Lý do | Loại bằng chứng |
|---|---|---|
| 1 | **Đóng góp chính đo sai thứ.** "Cái giá của việc bảo vệ từng người học" phần lớn là nhiễu của bản thu ngắn. Người học giống hệt nhau vẫn tốn 2,5–3,2 điểm recall | Tính chính xác, hai người làm độc lập |
| 2 | **So sánh chính không có một câu trả lời.** Cùng dữ liệu cho +0,2 hoặc −4,3 điểm, tùy cách lấy trung bình | Mô phỏng trên số nhãn thật |
| 3 | **Không chứng minh được lời hứa chuyển sang corpus khác.** Cần ít nhất 94 người đích, có 20 và 10. Nhãn hai corpus cũng đo hai khái niệm | Tính chính xác; tài liệu gốc |
| 4 | ~~Ai "bị báo oan quá mức" phụ thuộc vào người chấm~~ **Rút lại**: đọc sai bảng, xem [H6](../h6/H6_GO_NO_GO.md) mục 1. Quyết định không đổi | – |
| 5 | **Phần mới còn lại mỏng.** Quy tắc đã có; cái giá của ngưỡng riêng đã được đo ở lĩnh vực khác từ 2002 | Tài liệu gốc |

**Vì sao không phải CONDITIONAL GO.** Lý do 1 và 2 sửa được bằng endpoint mới, và protocol đã được viết lại theo hướng đó. Nhưng khi đó bài chỉ còn một ước lượng, trên một corpus, một L1, với hai detector yếu. Lý do 3 cần dữ liệu chưa tồn tại. Đặt điều kiện lúc này chỉ là hoãn quyết định.

**Bằng chứng ngược chiều.** Chưa tìm thấy bài nào trả lời câu hỏi này trong MDD, và phần thống kê có code đúng. Với định nghĩa lỗi chặt (điểm 0), cả năm cột điểm đều đạt mức 5%/80%, nên mục tiêu đó không phi lý. H5 thất bại vì thiết kế và dữ liệu, không phải vì câu hỏi vô nghĩa.

## 2. Phần dùng lại được

- `learner_rules.py`: quy tắc, bootstrap có đặt lại ngưỡng, `split_cost`, kèm test và bản kiểm tra độc lập.
- Phép trừ nhiễu "người học giống hệt nhau". Nên áp dụng cho mọi báo cáo theo từng người học.
- Kiểm kê corpus, phép đếm nhãn theo cột điểm, ma trận 144 nguồn.
- Quy trình gán nhãn HANU, nhất là phần đo bất đồng giữa người gán.

## 3. Đánh giá lại H4 và một hướng khác

**H4:** khi nên im lặng, độ tin cậy từ audio có tốt hơn bảng lời câu không?

**H6 (mới):** ai "bị báo oan quá mức" thay đổi bao nhiêu khi chỉ đổi **nhãn tham chiếu**, giữ nguyên bản thu, detector và ngưỡng?

| | H4 | H6 |
|---|---|---|
| **Câu hỏi có mở không?** | Yếu. Kết quả thăm dò khá dễ đoán | Có, theo các nguồn đã tìm |
| **Nhiễu của bản thu** | Vẫn còn | Phần lớn triệt tiêu, vì cùng bản thu và cùng lần báo lỗi |
| **Dữ liệu** | Đã có | Đã có: 250 người, 5 cột điểm |
| **Kết quả âm có ích không?** | Ít | Có: nhãn ổn định thì các báo cáo cũ đáng tin hơn |
| **Rủi ro lớn nhất** | Thêm lời câu gần như không đổi kết quả ở tập nhỏ đã xem | Danh tính cột điểm không có tài liệu |
| **Trùng lặp** | Gần các báo cáo đã có của nhóm | N16 (mức câu), N17 (chưa đọc toàn văn) |

**Điểm yếu của H6, nói thẳng:**

- Vẫn chỉ một corpus, một L1.
- Nhãn đã bị xem, nên phần nhãn là **thăm dò**. Chỉ điểm của detector là chưa xem.
- Một phần kết quả đoán trước được: đổi nhãn thì số đo đổi. Bài chỉ đáng viết nếu độ lớn, hoặc việc **thứ hạng** người học và detector đảo lộn, là điều không hiển nhiên.
- Ý này một phần do lead gợi cho reviewer E, nên chưa được kiểm tra độc lập hoàn toàn.

**Khuyến nghị:** H6 đáng kiểm tra tiếp hơn H4. Đây **không phải GO cho H6**. H4 giữ làm phân tích phụ, không đủ thành bài riêng.

## 4. Kiểm tra H6 trước khi viết protocol

Không cần train hay chạy suy luận:

| | Việc | H6 dừng nếu |
|---|---|---|
| 1 | Đọc toàn văn N17, và B16, N10 | N17 đã báo FPR từng người học theo từng người gán |
| 2 | Hỏi tác giả speechocean762: mỗi cột có là một người cố định không? | Không dừng, nhưng nếu không thì phải bỏ mọi câu về "người chấm" |
| 3 | Tìm tài liệu riêng cho H6 | Đã có bài trả lời ở mức âm |
| 4 | Viết endpoint duy nhất và mô phỏng nó | Không tách được khỏi hiệu ứng tất yếu của việc đổi nhãn |

**Khi nào mở lại H5:** đủ năm điều kiện ở mục 11 của [protocol](../protocol/RESEARCH_PROTOCOL_DRAFT.md).
