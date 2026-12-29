# Đề xuất quy trình gán nhãn HANU-Test

**Trạng thái: đề xuất.** Chưa có nhãn nào được tạo hay mở. File [paper1_annotation_guide.md](../../docs/paper1_annotation_guide.md) chưa bị sửa. Danh sách 40 bản thu của P1S01–P1S20 **giữ nguyên**.

## 1. Điều kiện trước khi bắt đầu

1. Có hồ sơ đồng thuận, đạo đức và quyền dùng dữ liệu cho công bố.
2. Protocol đã khóa bằng commit.
3. Audio chỉ ở nơi lưu trữ được phép. **Không** đưa audio, TextGrid, transcript hay thông tin người nói lên repo. Repo chỉ nhận số tổng hợp.

## 2. Vì sao phải sửa hướng dẫn cũ

| Hướng dẫn cũ | Vấn đề | Đề xuất |
|---|---|---|
| TextGrid điền sẵn âm chuẩn | Người gán dễ để nguyên, làm **ít lỗi giả tạo** | Nghe mù ở lượt 1 |
| Câu có `*`/`err` bị bỏ cả câu | Mất dữ liệu nhiều hơn ở người yếu | Che đúng âm đó |
| Không phân biệt "đã nghe, đúng" với "chưa nghe" | Không kiểm tra được | Mỗi âm phải có một quyết định |
| Âm tắc cuối không bật hơi tính là đúng | Hợp lý, nhưng máy hay báo sai ở đây | Thêm nhãn riêng, chấm cả hai cách |
| Chỉ 4 người nói có hai lượt gán | Không ước lượng được sai số giữa người gán | Gán đôi cho **cả 20** người |

## 3. Quy trình cho mỗi câu

1. **Lượt 1, nghe mù.** Chỉ thấy chữ viết và ranh giới từ. Không thấy âm chuẩn, kết quả mô hình hay bản của người khác. Ghi **âm nghe được**.
2. **Lượt 2, đối chiếu.** Phần mềm căn chuỗi nghe được với các dạng chuẩn. Người gán chỉ xác nhận các chỗ khác nhau. **Lưu cả hai lượt**; báo số nhãn đổi giữa hai lượt.
3. Người thứ hai làm lại hai bước, độc lập.

**Người thấy chữ viết vẫn bị ảnh hưởng.** Không thể bỏ hẳn, nhưng nên có một mẫu nhỏ chỉ nghe từng đoạn ngắn không kèm chữ để đo mức ảnh hưởng.

## 4. Nhãn

| Nhãn | Khi nào | Tính vào FRR và recall |
|---|---|---|
| `đúng` | Nghe ra âm chuẩn hoặc một biến thể được chấp nhận | Đúng |
| `thay` + âm nghe được | Nghe ra âm khác trong bộ 39 âm | Sai |
| `lệch` + âm gần nhất | Nằm giữa hai âm hoặc không phải âm tiếng Anh | Sai, báo riêng |
| `bỏ` | Không có âm nào | Sai |
| `thêm` + âm | Có âm thừa | Báo riêng, không vào FRR |
| `không bật` | Âm tắc cuối từ không bật hơi | Chính: đúng. Độ nhạy: sai |
| `không chắc` | Nghe nhiều lần vẫn không quyết được | Che, báo tỷ lệ theo người |
| `không nghe được` | Nhiễu, ho, mất tiếng | Che, báo tỷ lệ theo người |

Thêm một ô **độ chắc chắn** (chắc / không chắc) và cờ **ranh giới mờ**. Cờ này chỉ dùng để tính lại kết quả khi bỏ các âm đó.

**Biến thể được chấp nhận** phải chốt trước thành danh sách: dạng yếu của từ chức năng, âm vỗ, âm tắc cuối không bật hơi, nối âm, các phát âm khác nhau trong từ điển. Tránh lỗi của cách làm EpaDB trong repo, nơi mọi thứ khác dạng từ điển đều thành lỗi.

## 5. Người gán và phân xử

- Hai người gán, cả hai có đào tạo ngữ âm. Ghi mã người gán, không ghi tên.
- **Phân xử:** người thứ ba quyết định chỗ khác nhau, sau khi đã lưu hai bản độc lập. Hai bản gốc không bao giờ bị sửa.
- **Nhãn chính** là bản đã phân xử. Độ nhạy: tính lại với bản của từng người.
- **Tập luyện** trên người HANU-Train không thuộc 20 người test. Sửa hướng dẫn chỉ trong giai đoạn này.
- Hai người chia đều thứ tự ngẫu nhiên. Cùng một người nói không gán liền một mạch, để giảm việc quen giọng.

## 6. Độ đồng thuận

Báo **trước phân xử**: Cohen's kappa cho đúng/sai, tỷ lệ đồng ý riêng cho âm đúng và âm sai, kappa theo từng loại âm có ít nhất 30 trường hợp, và mức chênh giữa hai người theo từng người nói. Khoảng tin cậy lấy mẫu lại theo **người nói**.

Con số quan trọng nhất cho bài này là **bao nhiêu âm người A cho đúng mà người B cho sai**, vì nó đi thẳng vào FRR.

Không đặt ngưỡng kappa để loại dữ liệu sau khi xem. Nếu kappa dưới 0,4 thì RQ4 chỉ báo là mô tả.

## 7. Cần gán bao nhiêu

| Mục tiêu | Số tối thiểu | Căn cứ |
|---|---|---|
| FRR mỗi người đủ ổn định | 200 âm đúng mỗi người | Với 5%, mức tối đa là 10 lần báo oan |
| Kappa 0,5 ± 0,05 | 4.034 âm gán đôi | [POWER_AND_SIMULATION.md](POWER_AND_SIMULATION.md) mục 6 |
| Bác lời hứa 80% | 20 người, bác khi ≥ 8 người vượt | Công suất 87% nếu thật ra chỉ bảo vệ 50% |

**Phương án tối thiểu:** 10 câu ARCTIC của mỗi người (bài W1-T3), gán đôi toàn bộ. Theo mật độ L2-ARCTIC (33 âm mỗi câu) là khoảng 330 âm mỗi người, 6.600 âm tất cả. Nếu 25% sai thì còn khoảng 250 âm đúng mỗi người, đạt cả ba mục tiêu.

**Phương án nên làm:** thêm đoạn văn W1-T1. Câu ARCTIC trùng văn bản với tập train của detector, còn đoạn văn thì chưa kiểm tra. Báo riêng hai phần.

**Nếu thiếu nguồn lực:** giảm số câu của **mọi người như nhau**. Không giảm số người nói, và không chọn người theo điểm mô hình.

**Thời gian gán:** chưa có căn cứ để ước lượng. Đo trên 2 bản thu tập luyện rồi mới lập lịch.

## 8. Phân tầng

20 người đã cố định, nên chỉ phân tầng *câu* khi không gán hết: theo loại bài (câu, đoạn văn) và vị trí trong bản thu (đầu, giữa, cuối), chọn ngẫu nhiên với seed ghi sẵn. **Không** phân tầng theo điểm mô hình hay nhãn giả.

## 9. Mở nhãn

1. Hai bản độc lập và bản phân xử đã xong, có SHA-256.
2. Code đã chạy thử trên nhãn giả ngẫu nhiên.
3. Chạy **một lần**, lưu toàn bộ đầu ra.
4. Ghi rõ trong bài: đầu ra không nhãn của mô hình trên 20 người này đã bị xem ít nhất ba lần trước khi khóa.
