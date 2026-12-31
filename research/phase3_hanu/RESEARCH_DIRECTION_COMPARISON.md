# So sánh các hướng nghiên cứu cho HANU

Ngày 2026-12-31. Lead (AI) tổng hợp từ các luồng A–E. **Không phải phản biện của con người.** Các mức "cao/vừa/thấp" là nhận định của lead [A], có dẫn căn cứ.

## 1. Kết luận

**Không khuyến nghị hướng nào trên HANU lúc này.** Quyết định: [NO-GO](GO_NO_GO_DECISION.md).

Bản nháp đầu của lead chọn hướng A: *hai người gán đồng ý đến đâu, nhất là ở phụ âm cuối*. [Phản biện F](ADVERSARIAL_REVIEW.md) đã bác được bản đó, vì ba lý do:

1. 10 câu chỉ có khoảng 23 âm tắc cuối, nên sai số ở đúng chỗ cần nói là ±0,10 đến ±0,14, không phải ±0,03.
2. Nút thắt là số người gán. HANU chỉ thêm người nói.
3. Giấy tờ chưa có, và dữ liệu có thể không được chia sẻ.

**A vẫn là hướng ít yếu nhất** nếu HANU được mở lại. **D là ứng viên duy nhất không cần giấy tờ HANU**, nhưng phải được xét như một đề xuất riêng.

## 2. Năm hướng

| | Câu hỏi |
|---|---|
| **A. Độ tin cậy của nhãn trên HANU** | Hai người gán độc lập đồng ý đến đâu, theo nhóm âm? Kết luận đổi ra sao theo quy tắc âm không nhả? |
| **B. Tập đánh giá MDD có nhãn người** | Hệ thống phát hiện và chẩn đoán đúng đến đâu trên 20 người HANU? |
| **C. Bất đồng của người và của máy** | Máy lệch với người nhiều hơn mức người lệch với nhau không? |
| **D. Điền sẵn đáp án làm lệch nhãn bao nhiêu** | Cùng người gán, cùng bản thu **công khai**: ô trống so với âm chuẩn điền sẵn |
| **E. Thu nhóm mới** | Người mới, câu mới, đồng thuận mới, kế hoạch khóa trước |

## 3. So sánh

| Tiêu chí | A | B | C | D | E |
|---|---|---|---|---|---|
| **Tính mới** | **Thấp** | Thấp | Thấp | Thấp–vừa | Vừa |
| Lý do | V.E Corpus, EpaDB, Ryu 2012 đã gần; phần còn lại là lặp lại trên người Việt | Nhiều tập MDD; 20 người là nhỏ | Nijat 2026 và PEDBench đã làm phần lớn | Thiên lệch do điền sẵn đã biết trong phiên âm nói chung | Tùy quy mô và quyền chia sẻ |
| **Đủ dữ liệu** | Có, 20 người | Có cho số gộp | Đủ người nói, **thiếu người gán** | Có: 4 người Việt của L2-ARCTIC | Chưa có gì |
| **Độ chính xác** [S] | Mọi âm: kappa ±0,03. **Phụ âm cuối ±0,06; âm tắc cuối ±0,10** | FPR ±0,016; recall ±0,034 | ±0,03; khoảng ±0,08 nếu người gán ngẫu nhiên | Khoảng ±3,6 điểm với 600 âm | Tự chọn |
| **Công gán** | 22–38 giờ cho hai người, thêm khoảng 11–19 giờ phân xử; chưa tính tập huấn | Như A | Hơn A: cần từ 3–4 người gán | Tối thiểu khoảng 18 câu mỗi điều kiện; muốn nói về phụ âm cuối thì cần nhiều hơn | Lớn nhất |
| **Chờ giấy tờ** | **Có, đang chặn** | **Có** | **Có** | Không cần giấy tờ HANU; vẫn hỏi trường về việc mời người gán | **Có**, làm được đúng từ đầu |
| **Phụ thuộc mô hình** | Không | Có | Có | Không | Tùy |
| **Người khác lặp lại được** | Thấp nếu không chia sẻ nhãn | Thấp | Thấp | **Cao**: dữ liệu công khai | Cao nếu đồng thuận cho phép |
| **Khi kết quả xấu** | Vẫn có giá trị | Mất ý nghĩa nếu nhãn kém | Khó diễn giải | Vẫn có giá trị | Tùy |
| **Khả năng đăng** [A] | Yếu; có thể là workshop | Yếu nếu đứng riêng | Yếu | Chưa rõ | Tốt nhất, lâu nhất |

Căn cứ: [tài liệu](LITERATURE_AND_NOVELTY_AUDIT.md), [thống kê](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md), [protocol](ANNOTATION_PROTOCOL_V2.md), [nguồn gốc dữ liệu](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md), [đạo đức](ETHICS_CONSENT_AND_DATA_GOVERNANCE.md).

## 4. Các hướng khác

- **B:** mọi con số đều dựa vào nhãn. Nếu nhãn chỉ đạt kappa 0,45, câu "máy sai" không đứng vững. B nên là phần phụ, sau A.
- **C:** đã có Nijat 2026 (ba bộ nhãn riêng, 76.030 âm) và PEDBench 2026. Hai người gán không đủ để nói về "con người" nói chung. C cũng dễ quay lại H6 dưới tên khác.
- **D (để ngỏ):** nghiên cứu tiếng Hà Lan đã cảnh báo rằng bản điền sẵn kéo người gán theo nó, kể cả khi âm thanh nói khác ([Van Bael và cộng sự 2007](https://www.sciencedirect.com/science/article/abs/pii/S0885230807000228), đọc qua trích đoạn; [Gillis và cộng sự, bản nháp 2003](https://www.clips.uantwerpen.be/~gillis/assets/pdfs/Phonetic%20Transcription2.pdf), đọc một phần). Lần tìm này không thấy ai đo riêng cho nhãn lỗi L2, nhưng đó là bằng chứng yếu.
- **E:** tốt nhất về khoa học và pháp lý, nhưng cần tuyển người, nằm ngoài giai đoạn này. **Nếu giấy tờ HANU không đủ, E là đường thay thế.**

## 5. Nếu mở lại hướng A, phải giữ những giới hạn nào

1. Kết luận chỉ cho **hai người gán đó, bản hướng dẫn đó, các câu đó**.
2. Không báo FPR từng người học, không đo lại "đổi nhãn tham chiếu làm đổi kết luận về người học". Đó là H5 và H6, đã đóng.
3. Không viết "đầu tiên". Không viết "đại diện người Việt".
4. Chốt trước một endpoint. Nếu là phụ âm cuối thì phải thêm câu; không so kappa giữa các nhóm âm có tỷ lệ lỗi khác nhau.
5. Mô hình không tham gia phần chính.

## 6. Điều gì sẽ làm đổi lựa chọn

| Nếu | Thì |
|---|---|
| V.E Corpus hoặc Luong 2026 đã báo độ đồng thuận theo loại âm | A mất gần hết phần mới; dừng hoặc chuyển sang E |
| Không được chia sẻ cả nhãn lẫn số tổng hợp | A không còn đáng làm để đăng |
| Bước D cho thấy hai người không phân biệt nổi không nhả và bỏ âm | Báo đúng kết quả đó; không dùng nhãn để đánh giá máy |
| Không có hồ sơ đồng thuận | Bỏ HANU, chọn E |
