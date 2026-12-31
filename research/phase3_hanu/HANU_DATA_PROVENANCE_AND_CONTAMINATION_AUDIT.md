# HANU: nguồn gốc dữ liệu và mức độ nhiễm

Ngày 2026-12-31. Đây là bản soát có AI hỗ trợ, không phải phản biện của người.

Nhãn bằng chứng: **[C]** tính lại trong lần soát này từ metadata riêng; **[R]** tài liệu trong repo; **[V]** đọc trực tiếp code hoặc kiểm tra file; **[A]** giả định; **[?]** chưa rõ. Không mở audio, transcript, TextGrid hay đầu ra theo từng bản thu.

**Lead bổ sung:** luồng D chưa đọc README gốc của bộ dữ liệu. Lead đã đọc các mục phương pháp, điều kiện sử dụng và tên cột (không đọc văn bản đọc hay dòng dữ liệu nào), rồi sửa các chỗ ghi **[README]**. Đó là lời của bên cung cấp dữ liệu, chưa được kiểm chứng.

## 1. Kết luận

1. **Không có người nói nào "chưa bị chạm tới".** Cả 158 người đều đã được ít nhất một mô hình chấm. [C][R]
2. **Chưa có nhãn âm vị của người.** Vì vậy vẫn khóa được kế hoạch trước khi có nhãn. [C]
3. **24 người HANU-Test chưa từng vào quá trình train, chọn epoch hay nhãn giả.** Nhưng đầu ra mô hình trên họ đã được tạo và tổng hợp nhiều lần, và một quyết định thiết kế được đổi sau khi có các kết quả đó. [R][V]
4. **Có lời khẳng định đồng thuận, nhưng không có hồ sơ.** README ghi người nói đã đồng ý cho dùng bản thu vào nghiên cứu, và dữ liệu chỉ được dùng cho mục đích đã thỏa thuận với bên cung cấp, không chia sẻ cho bên thứ ba [README]. Không thấy mẫu đồng thuận, văn bản thỏa thuận hay phê duyệt đạo đức [V]. Phải có các giấy tờ này trước khi gán nhãn.
5. **Mọi người đọc cùng 129 câu.** Không cách chia nào trong HANU trả lời được câu hỏi về văn bản mới. [R]

Hệ quả: 20 người P1S01–P1S20 dùng được cho đánh giá **khóa trước khi có nhãn**, phạm vi hẹp. Không được gọi họ là "chưa từng thấy".

## 2. Kiểm tra lại từng con số cũ

| Con số cũ | Kết quả | Giải thích |
|---|---|---|
| 158 người | Đúng [C] | Hai cách chia có cùng tập người và cùng SHA-256 của metadata |
| 1.344 bản thu | Đúng [C] | 21,42 giờ |
| 1.340 bản thu (báo cáo 15/12) | **Đã giải thích** [C] | 1.344 trừ 4 bản bị cờ chất lượng (3 bị cụt, 1 tốc độ bất thường). Đây là số bản gửi vào MFA |
| 1.313 bản dùng được | Đúng [C] | 1.344 − 4 cờ chất lượng − 10 audio trùng − 17 bản MFA không căn được |
| 21,06 giờ | Đúng [C] | 21,059 giờ, tính trên 1.313 bản |
| Chia 110/24/24 | Đúng [C] | 892/200/221 bản; 14,16/3,25/3,64 giờ |
| 0 nhãn của người | Đúng [C] | Xem mục 4 |
| 455.175 âm vị tự động | Đúng, nhưng là của **1.315** bản [R] | Suy ra từ văn bản, không phải nhãn. Các tập dùng được có 308.619 + 69.188 + 76.656 = 454.463 âm. Chênh 712 âm, khớp với 2 bản đã căn được nhưng bị loại vì trùng audio [C] |
| Cách chia cũ 95/28/35 | Đúng [C] | Cách chia cũ giữ 1.330 bản, vì chưa loại 17 bản lỗi MFA |
| Bảng chồng lấn cũ × mới; 20 + 4 người test; gói 40 và 48 bản | Đúng [C] | Mục 4 và 5 |

**MFA** (công cụ căn âm vị với audio, gọi là forced alignment) lỗi ở 25 bản. Trong đó 8 bản thuộc nhóm audio trùng, nên chỉ còn 17 bản được đếm riêng. [C]

Trong 31 bản bị loại, 30 bản thuộc HANU-Train, 1 bản thuộc HANU-Cal, 0 bản thuộc HANU-Test [C]. Kết quả trên HANU-Test vì vậy có thể lạc quan hơn thực tế. [A]

## 3. Dữ liệu có gì

### 3.1. Bài đọc

Có 12 bài, đều là đọc văn bản có sẵn, không có nói tự do. 133 câu theo bài, 129 câu khác nhau. [R]

| Bài | Loại | Câu | Từ | Bản thu | Bản dùng được | Trung vị (giây) |
|---|---|---|---|---|---|---|
| W1-T1 | Đoạn văn | 7 | 100 | 156 | 152 | 49,6 |
| W1-T2 | Đoạn văn | 6 | 97 | 144 | 142 | 46,5 |
| W1-T3 | Câu CMU ARCTIC | 10 | 106 | 129 | 123 | 58,9 |
| W2-T1, T2, T3 | Câu rời | 12 mỗi bài | 107–113 | 351 | 345 | 55–58 |
| W3-T1, T2, T3 | Câu rời | 12–13 | 118–132 | 291 | 285 | 58–69 |
| W4-T1, T2 | Câu rời | 11–12 | 86–113 | 185 | 180 | 44–56 |
| W4-T3 | Câu rời, 10 câu ARCTIC | 14 | 137 | 88 | 86 | 73,1 |

Nguồn: [C]; loại bài lấy từ tài liệu gói gán nhãn [R]. Nhiều bài tuần 2–3 nhắm vào âm khó, nên tỷ lệ lỗi giữa các bài có thể khác nhau. [R]

Số người giảm từ 156 ở bài đầu xuống 88 ở bài cuối, nên chỉ chọn người đủ bài có thể gây thiên lệch chọn mẫu. [A]

### 3.2. Lượng dữ liệu mỗi người (bản dùng được) [C]

| Nhóm | Người | Phút mỗi người: nhỏ nhất / trung vị / lớn nhất |
|---|---|---|
| Tất cả | 158 | 0,6 / 9,1 / 16,7 |
| HANU-Train | 110 | 0,6 / 8,9 / 16,7 |
| HANU-Cal | 24 | 0,7 / 9,2 / 15,6 |
| HANU-Test | 24 | 2,2 / 10,2 / 16,1 |
| Trong đó P1S01–P1S20 | 20 | 3,9 / 10,6 / 16,1 |

- Số bản mỗi người: trung vị 11, tứ phân vị 4 và 12. 74 người có đủ 12 bản dùng được; 35 người chỉ có 1–3 bản.
- 107 người có từ 5 phút trở lên.
- 20 người đăng ký được chọn từ 127 người có đủ W1-T1 và W1-T3, và lấy M4A nhiều hơn tỷ lệ thật [V]. Họ **không phải mẫu ngẫu nhiên** của 158 người.

### 3.3. Thông tin về người nói

| Trường | Trạng thái |
|---|---|
| Mã người nói ẩn danh | Có [R] |
| Định dạng ghi gốc | Có: WebM 139 người, M4A 19 người [C] |
| Tiếng mẹ đẻ | Không có trường riêng. README gọi chung là sinh viên đại học Việt Nam [README] |
| Trình độ | Có một cột, nhưng luôn là A2: mức **giả định chung**, không phải kết quả đo từng người [README] |
| Vùng miền, tuổi, giới tính | **Không có** [README] |
| Thiết bị, môi trường | Thu ở nhà qua trình duyệt, bằng máy cá nhân, không kiểm soát phòng thu. Không có trường ghi loại máy [README] |

Danh sách cột đã được đối chiếu với metadata gốc. README cũng ghi đây là **mẫu thuận tiện**, không cân bằng theo ngành học hay vùng miền, và 86 người có đủ 12 bài.

Hệ quả: không thể nói kết quả đại diện cho "người Việt học tiếng Anh".

## 4. Hai gói gán nhãn

| | Gói test | Gói cal/train |
|---|---|---|
| Bản thu | 40 | 48 |
| Người | 20, đúng là P1S01–P1S20 | 24: 6 cal + 18 train |
| Bài | W1-T1: 20; W1-T3: 20 | Cal: W1-T2 6, W4-T1 6. Train: 6 bản cho mỗi bài trong sáu bài tuần 2–3 |
| File đã gán hiện có | **0** | **0** |
| Trùng câu với L2-ARCTIC | W1-T3: 10/10 câu; W1-T1: 0 | 0 |

Nguồn: [C]; dòng trùng câu [R]. Hai gói không chung người nào.

**Ba file đã từng tồn tại.** Bản kiểm kê ngày 25/12 ghi 3 file trong thư mục kết quả của gói cal/train. Cả 3 giống hệt bản khởi đầu do máy tạo, và hiện không còn [C][V]. Chúng có thể chỉ là file thử công cụ [A]. Vì vậy "0 nhãn của người" là đúng, và không được đọc các file đó thành "đã nghe, không có lỗi".

## 5. Ma trận nhiễm

### 5.1. Theo nhóm người nói (số người) [C]

| Chia cũ | Chia mới | Đăng ký trước | Gói | Người | Vai trò trong mô hình B, C, D |
|---|---|---|---|---|---|
| Test | Test | Có | Test (40) | **20** | Không train |
| Train | Test | Không | – | 3 | Không train |
| Cal | Test | Không | – | 1 | Không train |
| Cal | Cal | Không | Cal/train (48) | 6 | Nhãn giả; chọn epoch ở lần chạy 1 |
| Cal | Cal | Không | – | 3 | Như trên |
| Train | Cal | Không | – | 11 | Như trên |
| **Test** | Cal | Không | – | **4** | Như trên |
| Train | Train | Không | Cal/train (48) | 18 | Train |
| Train | Train | Không | Đợt 3, chưa dựng | 18 | Train |
| Train | Train | Không | – | 45 | Train |
| Cal | Train | Không | – | 18 | Train |
| **Test** | Train | Không | – | **11** | Train |
| | | | **Tổng** | **158** | |

15 trong 35 người test cũ đã sang cal hoặc train, nên **tập test cũ không dùng được** cho B, C, D.

### 5.2. Mô hình đã chạm vào nhóm nào

| Lần chạy | Train (110) | Cal (24) | P1S01–P1S20 | 4 người test còn lại |
|---|---|---|---|---|
| 15/12: pipeline demo, hai bài W1-T1 và W1-T3 | 107 người, 184 bản | 24 người, 43 bản | 20 người, 40 bản | 4 người, 8 bản |
| 24/12: chấm không train, 2 hệ × 3 seed | – | – | 20 người, 801 đoạn | – |
| 25/12: teacher tạo nhãn giả | Toàn bộ | Toàn bộ | – | – |
| 25/12: lần chạy 1 (A, B, C, D) | B, C, D train | Chọn epoch | Chỉ chấm | Chỉ chấm |
| 25/12: lần chạy 2 (A, B, C, D, L) | B, C, D train | Chỉ theo dõi loss | Chỉ chấm | Chỉ chấm |

Nguồn: số người của lần 15/12 đếm qua tên file, không mở nội dung [C]; các dòng khác [R][V]. "Teacher" là mô hình dùng để tạo **nhãn giả** (nhãn do máy đoán).

- Cấu hình A và L không train trên HANU. B, C, D có. [V]
- B, C, D không nghe hết HANU-Train: 5 epoch dùng nhiều nhất khoảng 6 giờ [R]. Không rõ ai đã được lấy mẫu, nên phải coi cả 110 người là đã bị train.

### 5.3. Nhà nghiên cứu đã xem gì

- Có **bốn đợt** đầu ra trên P1S01–P1S20 (15/12, 24/12 và hai lần 25/12). Ba đợt có số tổng hợp trong báo cáo: 15/12 gộp chung với người khác, hai lần 25/12 riêng cho HANU-Test. Báo cáo đợt 24/12 chỉ nêu trạng thái và lỗi code. [R]
- Quy tắc chọn epoch **được đổi sau khi xem kết quả test của lần chạy 1** [R]. Bảng HANU-Test của lần 1 được tạo cùng đợt [V], nhưng không có bằng chứng nó là lý do đổi.
- Theo giờ sửa file, danh sách 20 người có **trước** đầu ra mô hình đầu tiên khoảng 18 phút. Nhưng commit chứa script chọn mẫu ra đời **sau** khi có kết quả [V]. Vậy "đăng ký trước" không có dấu thời gian độc lập.

### 5.4. Người gán nhãn đã thấy gì

- Người gán sẽ thấy văn bản và chuỗi âm chuẩn điền sẵn, nên dễ bỏ qua lỗi. [R][A]
- Hướng dẫn cấm xem kết quả mô hình [R]. Nhưng không có hồ sơ cho biết người gán có tham gia phát triển mô hình hay không. [?]
- Người thứ hai chỉ được giao 8 bản của 4 người. [R][C]

### 5.5. Trùng văn bản

- 129/129 câu xuất hiện ở cả train, cal và test. [R]
- 20/129 câu trùng nguyên văn với L2-ARCTIC (10 câu W1-T3, 10 câu W4-T3); 0 câu trùng với GMU và EpaDB. [R]
- Nửa gói test là W1-T3. Với mô hình học L2-ARCTIC, đây nhiều khả năng là **văn bản đã gặp**. [A]
- W1-T1 không trùng L2-ARCTIC, nhưng HANU-Train cũng đọc bài này, nên với B, C, D nó **không** phải văn bản mới.

## 6. Loại nhiễm nào quan trọng cho việc nào

| Mục đích | Mô hình đã nghe audio | Nhà nghiên cứu đã xem đầu ra | Người gán đã xem đầu ra hoặc âm điền sẵn |
|---|---|---|---|
| (i) Đo độ tin cậy của việc gán nhãn | Không quan trọng | Ít, miễn là không chọn bản thu theo điểm mô hình | **Quyết định** |
| (ii) Đánh giá mô hình đã train trên HANU (B, C, D) | **Quyết định**: chỉ 24 người test hợp lệ | **Quan trọng**: phải khóa mô hình và ngưỡng trước khi có nhãn | **Quan trọng** |
| (iii) Đánh giá mô hình chưa thấy HANU (A, L và các hệ cũ) | Không cản trở. Phải tách câu ARCTIC | **Quan trọng**, như trên | **Quan trọng** |

Đầu ra không nhãn không cho biết mô hình đúng hay sai. Mức nhiễm này nhẹ hơn việc xem nhãn, nhưng vẫn có thể ảnh hưởng đến cách chọn ngưỡng và giả thuyết.

## 7. Nhóm nào dùng cho việc gì

| Nhóm | Thăm dò, luyện người gán | Đánh giá khóa trước | "Chưa từng bị chạm" |
|---|---|---|---|
| HANU-Train (110) | **Được**, nên dùng cho tập luyện và thử hướng dẫn | Không, với B, C, D. Với mô hình chưa thấy HANU: được, nếu chưa dùng để thăm dò | Không |
| HANU-Cal (24) | Được; fit ngưỡng nếu có nhãn | Không, với B, C, D. Với mô hình chưa thấy HANU: như trên | Không |
| 4 người test còn lại | Không nên: giữ cả 24 người ngoài pilot | Chỉ là phần phụ: quá ít và không đăng ký trước | Không |
| P1S01–P1S20 | **Không** | **Được, có điều kiện** | **Không** |

Điều kiện cho P1S01–P1S20:

1. Có đồng thuận, phê duyệt và quyền sử dụng bằng văn bản.
2. Khóa mô hình, ngưỡng, chỉ số và quy tắc loại dữ liệu, có dấu thời gian độc lập, **trước** nhãn đầu tiên.
3. Người gán không xem đầu ra mô hình và không tham gia chọn mô hình.
4. Báo cáo W1-T1 và W1-T3 riêng.
5. Viết rõ rằng đầu ra không nhãn đã được tạo bốn đợt và đã được xem.

Câu được phép viết: *"đánh giá khóa trước khi có nhãn, trên người nói không có trong tập train, đọc văn bản đã biết"*.

## 8. Khi nào cần thu dữ liệu mới

| Muốn khẳng định | HANU hiện có đủ không? |
|---|---|
| Hai người gán đồng ý với nhau đến mức nào trên loại dữ liệu này | Đủ về mặt dữ liệu, nếu có quyền sử dụng |
| Mô hình cố định đạt mức nào trên 20 người này, với các câu này | Đủ, theo mục 7 |
| Mô hình làm tốt với **câu mới**, hoặc với nói tự do | **Không. Cần thu mới** |
| Kết quả trên người nói không bị chạm bởi mô hình hay nhà nghiên cứu | **Không. Cần thu mới** |
| So sánh theo trình độ, vùng miền, tuổi hoặc giới | **Không**, trừ khi có thêm metadata hợp lệ. Nhiều khả năng phải thu mới |
| Công bố audio hoặc nhãn | Chưa rõ. Nếu đồng thuận cũ không cho phép thì phải xin lại hoặc thu mới |

Đợt thu mới cần người mới, văn bản mới, kế hoạch khóa trước và mẫu đồng thuận nêu rõ cách dùng.

## 9. Nguồn gốc và quyền sử dụng

| Mục | Tài liệu nói gì |
|---|---|
| Đơn vị, người thu | README nói đến một "nhóm cung cấp dữ liệu" nhưng **không nêu tên** [README] |
| Thời gian, cách thu | Cuối tháng 11 đến đầu tháng 12/2026, sinh viên nộp qua web; mỗi người mỗi bài giữ bản hợp lệ cuối [README] |
| Đồng thuận | **Có lời khẳng định, không có mẫu đơn.** Không rõ phạm vi có gồm gán âm vị, train mô hình hay công bố nhãn không [README] |
| Phê duyệt đạo đức | **Không có** |
| Thỏa thuận sử dụng | README nhắc tới một thỏa thuận; **chưa thấy văn bản** [README] |
| Hạn chế đã ghi | "Chỉ dùng cho nghiên cứu", không chia sẻ ra ngoài nhóm gán nhãn, không đưa lên kho mã [R] |
| Hạn chế đó từ đâu ra | Khớp với điều kiện trong README gốc [README] |

Lời ghi trong README **không thay được** mẫu đồng thuận và văn bản thỏa thuận. Các bài đọc có tên và số tuần như bài được giao, nên cần hỏi thêm việc nộp bài có bắt buộc không. [A]

Ba câu phải hỏi người phụ trách dữ liệu:

- Đồng thuận có bao gồm train mô hình, gán nhãn và công bố kết quả không? Có bao gồm dịch vụ đám mây không?
- Người nói rút lại đồng ý bằng cách nào, khi B, C, D đã train trên dữ liệu của họ?
- Mục đích nào đã được thỏa thuận với bên cung cấp? Người gán nhãn thuê ngoài và dịch vụ đám mây có bị coi là "bên thứ ba" không?

## 10. Giới hạn của lần soát

- Trong thư mục dữ liệu gốc chỉ đọc README và tên cột. "Không có" ở mục 9 nghĩa là **không thấy trong nguồn đã soát**.
- Không kiểm tra được một người có dùng hai mã, hoặc có mặt ở cả HANU và corpus khác. Các lần kiểm tra trước chỉ so mã và SHA-256. [R]
- Chưa ai kiểm tra người nói có đọc đúng văn bản không [R]. Hai người từng nộp cùng một audio cho nhiều bài (10 bản, đã loại). [C]

## Nguồn trong repo

- [Hướng dẫn gán nhãn hiện hành](../../docs/paper1_annotation_guide.md)
- [Báo cáo 15/12](../../docs/reports/v3_l2arctic_all_and_paper1_2026-12-15.md)
- [Script chọn 20 người](../../scripts/multidataset/select_paper1_annotation.py), [script chạy demo](../../scripts/multidataset/paper1_robustness.py)
- [Audit repo, mục 7, 11, 12, 16](../REPOSITORY_FORENSIC_AUDIT.md)
- Nhánh `feat/hanu-full-finetune` (commit `d5c3f02`), thư mục `experiments/hanu-full-ft/`
