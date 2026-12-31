# Kiểm tra tính mới

Ngày 2026-12-31. Một reviewer độc lập (43 truy vấn) và lead kiểm tra lại các nguồn quyết định. Mã nguồn trỏ tới [LITERATURE_MATRIX.md](../literature/LITERATURE_MATRIX.md).

**Kết luận: khoảng trống còn, nhưng yếu.** Chưa tìm thấy bài nào báo cái giá về recall của mục tiêu 5%/80% cho người học mới trong MDD mức âm của L2. Mọi thành phần của câu hỏi đều đã được công bố.

## 1. Hai bài còn treo

Toàn văn **không lấy được** hợp pháp: trả phí ở Springer; OpenAlex và Unpaywall ghi là không có bản mở; CORE không trả lời rõ. Ngày 2026-12-31 trang Springer đã mở lại nên đọc được abstract.

| | B16 | N10 |
|---|---|---|
| **Tên** | L1 Aware Mispronunciation Detection with Uncertainty Modeling | Deep Models for Mispronounce Prediction for Vietnamese Learners of English |
| **Tác giả** | Namita; G. Indra | T. Phung, D.-Q. Vu, H. Mai-Tan, L.T. Nhung |
| **Nơi, năm** | ICDAM 2024, LNNS 1299, 547–555, 2025 | FDSE 2022, CCIS 1688, 682–689 |
| **DOI** | [10.1007/978-981-96-3358-6_40](https://doi.org/10.1007/978-981-96-3358-6_40) | [10.1007/978-981-19-8069-5_48](https://doi.org/10.1007/978-981-19-8069-5_48) |
| **Đã đọc** | Abstract, từ khóa, danh mục tham khảo | Abstract, tham khảo, README và [code công khai](https://github.com/vdquang1991/Mispronounce_Prediction) |
| **Bài toán** | Khung kết hợp nhận biết L1 và mô hình hóa độ bất định | Code: phân loại **mức từ**, 3 lớp |
| **Dữ liệu** | Abstract không nêu | L2-ARCTIC, 4 người Việt |
| **Định nghĩa lỗi** | Không rõ | Code: nhãn âm có dấu phẩy là sai; gộp thành tỷ lệ mức từ |
| **Báo oan từng người** | Abstract: **"no experimental results are included in this paper"** | Không có trong code |
| **Ngưỡng theo người nói** | Không rõ có đề xuất trên giấy không | Không có trong code |
| **Cái giá về recall, chuyển corpus** | Không thể có số liệu (suy ra từ abstract) | Không có trong code |
| **Hiệu chuẩn trên người khác** | Không rõ | Không. Chia ngẫu nhiên 90/10 theo từ |
| **Trùng với câu hỏi của ta** | Không trùng về thực nghiệm | Không thấy trùng |

Hai bài không còn chặn quyết định. Vẫn phải đọc toàn văn trước khi nộp bài, vì nội dung N10 có thể khác code.

## 2. Những bài gần nhất mà giai đoạn 2 bỏ sót

| Nguồn | Vì sao đáng ngại |
|---|---|
| **N11** Mirghafori & Heck 2002 | Đã đo cái giá của ngưỡng riêng từng người trong xác minh người nói: ở cùng 1,10% nhận nhầm, bỏ sót tăng từ 25,43% lên 33,70% |
| **N14** (2026) | Cùng thiết kế với đơn vị là khóa học, có cả cụm "the price of the guarantee". Chỉ dùng dữ liệu tổng hợp, nơi đăng đáng ngờ |
| **N12**, **N13** | Báo động giả không đều giữa các cá nhân đã được đo (2009) và có lý thuyết (2019) |
| **N15** | Ngưỡng từ 30 người EpaDB áp cho 20 người mới |
| **N16** Wong & Chen 2025 | Phân tích độ khắt khe của 5 người chấm speechocean762, mức câu |
| **N17** (2026) | Mô hình riêng cho từng người gán nhãn, mức âm, corpus khác |

**Đính chính ma trận:** N10 không phải MDD mức âm. A01 có bảng ngưỡng tối ưu theo người nói, nhưng một ngưỡng gần tối ưu cho tất cả trừ hai người, cả hai do giám khảo khắt khe nhất chấm. L01 điều chỉnh theo hướng *báo lỗi nhiều hơn* cho người yếu, ngược với trừ trung vị. N03 chỉnh ngưỡng để tối đa độ chính xác, không theo mục tiêu cho từng người. F1 42,25 của N08 là F1 **có trọng số chẩn đoán**; FPR giữa hai lần gán là 8,38%.

## 3. So sánh từng thành phần

| Thành phần | Đã có | Đã biết | Chưa biết | Nhận là đóng góp được không? |
|---|---|---|---|---|
| Đo báo oan từng người | N01, N12, A01 | Rất khác nhau giữa người; đã in cho 5 người, một âm | Phân bố trên nhiều người L2, nhiều âm, **sau khi trừ nhiễu** | Yếu, chỉ là số liệu mô tả |
| Hiệu chuẩn theo người nói | S01, N14 | Đúng quy tắc và bảo đảm này | Không còn gì về phương pháp | **Không** |
| Chuẩn hóa điểm theo người học | L01, L02, N11 | Thống kê không nhãn của người nói có ích | Trừ trung vị dưới quy tắc này | Hẹp |
| Bảo vệ so với recall | N11, N14, N03 | Bảo vệ thì tốn recall | Độ lớn trong MDD | Chỉ là một ước lượng |
| Chuyển corpus | B07, N15, C12 | Ngưỡng theo âm chuyển được với chi phí vừa phải | Lời hứa theo người học có giữ không | Về nguyên tắc có; với dữ liệu hiện có thì **không** (xem kiểm tra dữ liệu) |
| Định nghĩa nhãn khác nhau | A01, N16, N17, F03 | Người chấm khắt khe làm đổi số lỗi | Nó đổi báo oan **từng người học** bao nhiêu | Không: ảnh hưởng nhỏ hơn nhiễu, xem [H6](../h6/H6_GO_NO_GO.md) |
| Áp dụng vào MDD tiếng Anh L2 | Chưa thấy | – | Toàn bộ tổ hợp | Là ứng dụng |

## 4. Loại đóng góp

**Phát hiện thực nghiệm kèm ứng dụng, mức tăng dần.** Không phải phương pháp, lý thuyết hay benchmark. Đánh giá của reviewer: workshop như SLaTE là thực tế; Interspeech ở mức ranh giới và cần kết quả không hiển nhiên; tạp chí khó nhận.

## 5. Trả lời thẳng

| Câu hỏi | Trả lời |
|---|---|
| Phân tích cái giá đã được công bố chưa? | Trong MDD của L2: chưa thấy. Về cấu trúc: **rồi** (N11, N14) |
| Chỉ là áp quy tắc có sẵn vào dữ liệu mới? | RQ1: **đúng vậy**. RQ2: tổ hợp mới của các phần đã biết |
| Kết quả chính có bị quyết định trước không? | **Dấu** của RQ1 gần như chắc chắn. **Phần lớn độ lớn** cũng vậy, do bản thu ngắn ([kiểm tra](STATISTICAL_AUDIT.md)) |
| Thí nghiệm chuyển corpus có quá yếu không? | Có, và còn sai về khái niệm |
| speechocean762 có đo đúng MDD không? | Đo *phát hiện* theo đánh giá chuyên gia; **không** đo chẩn đoán |
| Câu hỏi thực tế có đủ quan trọng? | Có lý, vì nhiều bài ưu tiên tránh sửa oan. Nhưng không tìm thấy cơ sở nào cho đúng con số 5% hay 80% |
| Reviewer có thể nói "chỉ là ứng dụng"? | Có, và họ sẽ đúng |

**Giới hạn tìm kiếm:** chủ yếu nguồn tiếng Anh. Tài liệu CALL tiếng Trung, Nhật, Hàn và luận án chưa được bao phủ. N11–N15 do subagent đọc; lead chỉ kiểm tra metadata.
