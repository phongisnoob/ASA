# Quy trình làm việc và lược đồ dữ liệu gán nhãn HANU

Ngày 2026-12-31. Lead (AI) viết từ [protocol V2](ANNOTATION_PROTOCOL_V2.md). **Không phải phản biện của con người. Chưa được duyệt, chưa được áp dụng.**

Mọi quy tắc dưới đây là **đề xuất thiết kế [A]**, trừ chỗ có ghi nguồn. Chưa bản thu HANU nào được gán.

## 1. Tóm tắt

Hai người nghe độc lập và ghi âm mình nghe thấy vào ô trống. Máy ghép với danh sách âm đích. Người thứ ba xử lý chỗ khác nhau. **Mọi phiên bản đều được giữ**, và "không chắc" không bao giờ bị ép thành đúng hoặc sai.

Tên cột, mã và điều kiện chuyển bước ở mục 3–5 là phần phải khóa trước khi gán chính thức.

## 2. Bảy bước

| Bước | Ai làm | Đầu vào | Đầu ra | Chỉ sang bước sau khi |
|---|---|---|---|---|
| **0. Điều kiện** | Người phụ trách dữ liệu | Hồ sơ đồng thuận, thỏa thuận, đạo đức | Danh sách bản thu được phép dùng | Đủ các mục "Trước" trong [checklist đạo đức](ETHICS_CONSENT_AND_DATA_GOVERNANCE.md) |
| **1. Tập huấn** | Người gán, chuyên gia ngữ âm | Corpus công khai có giấy phép; nếu cần HANU thì chỉ người **ngoài HANU-Test** | Hướng dẫn bản khóa; số đo của pilot | Đạt tiêu chí đã viết trước pilot |
| **2. Gán độc lập** | Hai người gán | Âm thanh, chữ viết, gợi ý ranh giới từ | T0, T1 của từng người, đã khóa | Không còn ô trống **ở mọi câu trong đợt** |
| **3. Ghép và so** | Máy; từng người kiểm tra cách ghép của mình | T1 đã khóa, danh sách biến thể T2 | T3 của từng người | Mọi ghép mơ hồ đã có cờ |
| **4. Phân xử** | Người thứ ba | Chỗ khác nhau, trộn thêm mẫu chỗ giống nhau | Nhãn phân xử hoặc "không phân giải" | Lý do được ghi cho từng mục |
| **5. Kiểm tra chất lượng** | Người phụ trách thống kê | Cả ba phiên bản | Báo cáo đồng thuận | Báo mọi chỉ số đã định trước, kể cả số xấu |
| **6. Xuất** | Kỹ thuật viên | Các bảng ở mục 4 | Bản dữ liệu nội bộ; bảng tổng hợp | Qua kiểm tra riêng tư |

Các điểm dễ làm sai:

- **Lỗi ghép không phải lỗi phát âm.** Khi máy ghép được nhiều cách ngang nhau, ghi cờ `align_ambiguous`, không tự đếm thành bỏ âm cộng thêm âm.
- **Đồng thuận tính trên nhãn trước phân xử.** Nhãn sau phân xử không dùng để tính độ tin cậy.
- **Người phân xử không phải trọng tài tuyệt đối.** Họ nghe và ghi trước khi thấy hai nhãn kia.

## 3. Kiểm tra chất lượng

| Biện pháp | Quy tắc đề xuất |
|---|---|
| Nghe lại ngẫu nhiên | Khoảng 10% câu của mỗi người gán, không báo trước. Đo đồng thuận **với chính mình** |
| Giữa hai người | Tính trên mọi câu gán đôi, theo [thiết kế thống kê](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md) |
| Phân xử | Báo tỷ lệ mục cần phân xử và tỷ lệ không phân giải được, theo loại lỗi |
| Loại dữ liệu | Chỉ theo lý do đã viết trước. Báo số bị loại theo từng lý do |
| Trôi tiêu chuẩn | So đồng thuận theo thứ tự thời gian. Không sửa quy tắc giữa chừng |
| Phiên bản hướng dẫn | Mỗi nhãn ghi phiên bản. Nếu buộc phải đổi quy tắc, gán lại phần đã làm hoặc báo riêng |
| Tiêu chí dừng | Viết trước pilot, dựa trên đồng ý ở **âm sai** và tỷ lệ `UNC`, cho đúng tỷ lệ lỗi dự kiến. Không dùng một mốc kappa chung cho mọi loại âm. **Không đặt tiêu chí sau khi xem số** |

## 4. Lược đồ dữ liệu

Bốn bảng. Bảng A–C chỉ lưu nội bộ và **không được đưa vào kho mã**. Kho mã chỉ nhận file mô tả lược đồ và số tổng hợp.

### Bảng A: âm nghe được (T1), mỗi dòng một âm

| Cột | Ý nghĩa |
|---|---|
| `item_id` | Mã ngẫu nhiên của câu. Không chứa mã người nói |
| `annotator_id` | Mã giả danh, ví dụ `A1` |
| `pass` | `main` hoặc `repeat` (nghe lại ẩn) |
| `word_index` | Thứ tự từ |
| `word_event` | T0: `normal`, `omitted`, `other_word`, `repeated`, `self_corrected`, `unintelligible` |
| `realized_index`, `realized_phone` | Thứ tự và âm nghe được, theo bộ ký hiệu của V2 |
| `confidence` | `high` hoặc `low` |
| `boundary_flag` | Có hay không |
| `guideline_version`, `locked_at`, `content_sha256` | Để chứng minh nhãn không bị sửa sau khi khóa |

### Bảng B: âm đích (T2), khóa trước, không phụ thuộc bản thu

| Cột | Ý nghĩa |
|---|---|
| `prompt_id`, `word_index`, `target_index` | Vị trí âm đích |
| `target_phone` | Dạng chính theo giọng tham chiếu |
| `accepted_variants` | Danh sách, có thể gồm "bỏ âm được chấp nhận" |
| `variant_source` | Giọng Mỹ, giọng Anh, dạng yếu, nối âm… |
| `variant_list_version` | Phiên bản |

### Bảng C: quan hệ (T3), tính từ A và B

| Cột | Ý nghĩa |
|---|---|
| `item_id`, `annotator_id`, `word_index` | Khóa nối |
| `target_index` | Trống nếu là âm thêm |
| `realized_index` | Trống nếu là âm bị bỏ |
| `relation` | `ACC`, `VAR`, `SUB`, `DEL`, `INS`, `DIS`, `UNC`, `INA` |
| `align_ambiguous` | Có hay không |
| `code_version` | Phiên bản chương trình ghép |

### Bảng D: phân xử

| Cột | Ý nghĩa |
|---|---|
| Khóa nối như bảng C, thay `annotator_id` bằng `adjudicator_id` | |
| `blind_phone` | Âm người phân xử ghi **trước** khi thấy hai nhãn |
| `final_phone`, `final_relation` | Kết luận |
| `status` | `agreed_by_two`, `adjudicated`, `unresolved` |
| `reason_code` | Lý do theo danh sách đóng |
| `sampled_agreement` | Mục này là mẫu kiểm tra chỗ hai người giống nhau |

**Không có cột mức nặng nhẹ.** Prompt của giai đoạn này có nêu, nhưng [protocol V2, mục 11](ANNOTATION_PROTOCOL_V2.md) cho thấy chưa có định nghĩa đáng tin. Nếu sau này cần, thêm một bảng riêng, không suy ra từ `relation`.

### Quy tắc bắt buộc

1. `UNC`, `DIS`, `INA` giữ nguyên trong bản xuất. Việc gộp thành đúng/sai chỉ làm trong phân tích, và phải báo cả hai cách gộp.
2. Nhãn của A, nhãn của B và nhãn phân xử là các dòng riêng. Không ghi đè.
3. Dự đoán của mô hình lưu ở nơi khác. Chỉ nối vào sau khi nhãn đã khóa.
4. Bảng nối `item_id` với người nói do người không gán nhãn giữ.
5. `item_id` không để lộ thứ tự người nói hay tuần thu.

### Ví dụ (giả định, không lấy từ bản thu nào)

| Từ đích | T1 | Dòng trong bảng C |
|---|---|---|
| *think* | `T IH NG K` | `TH`→`T`: `SUB`; ba âm còn lại: `ACC` |
| *cats* | `K AE T_u` | `T`: `VAR`; `S`: `DEL` |
| *bed*, người nghe phân vân | `B ?(EH,AE) D` | nguyên âm: `UNC` |

## 5. Dừng khi

- Chưa đủ hồ sơ ở bước 0.
- Pilot không đạt tiêu chí đã viết trước, sau **một** lần sửa hướng dẫn.
- Người gán đã xem đầu ra mô hình hoặc nhãn của người kia: loại phần liên quan và báo lại.
- Có người rút đồng ý: làm theo quy trình rút lại, rồi báo số còn lại.

## 6. Chưa giải quyết

- Chưa chọn phần mềm gán nhãn có thể chặn ô trống và khóa file. Praat không tự làm được các việc này; có thể cần script phụ [A].
- Chưa có danh sách biến thể đầy đủ. Đây là việc của chuyên gia ngữ âm.
- Chưa có thời gian gán thực tế.
