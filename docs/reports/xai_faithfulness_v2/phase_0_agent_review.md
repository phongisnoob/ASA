# Phase 0: review của các sub-agent

Bốn sub-agent làm việc độc lập, chỉ đọc, không dùng GPU, không thấy báo cáo của nhau và không được gợi ý nghi vấn của điều phối viên. Điều phối viên tự kiểm lại các phát hiện chính; mã rủi ro và mức kiểm chứng `A`/`B` nằm trong `phase_0_risk_register.md`.

| Agent | Phạm vi | Kết luận |
|---|---|---|
| A. Kiến trúc | M2/M3/M4, adapter, cache | Không có lỗi critical. Tầng 18, tâm khung, dấu logit và phép giữ cố định đoạn đều đúng. Hai lỗi high về cache (R01, R02). Tìm ra nguyên nhân 8 quyết định lệch của 7c19bf8 (R06) |
| B. Tái lập | đầu vào, lệnh, cache, metadata, test | Mọi số chính tính lại đều khớp. Một clone sạch **không** tái lập được, vì đầu vào không nằm trong git. Dựng lại được fingerprint của cache |
| C. Phản biện | công thức, metric, phát biểu, lịch sử git | Không có lỗi critical. Số đo đổi khoảng lặng đứng vững. Phát biểu "lời nói xa" sai do nhãn vùng (R04). E3 không phân biệt được model ngẫu nhiên (R03) |
| D. Thống kê | bootstrap, split, mẫu, quy tắc | Khoảng tin cậy chỉ nói về các người nói này (R05). Không thấy rò rỉ người nói; câu văn thì trùng (R07). Nộp bản nháp kế hoạch thống kê cho Phase 1 |

## Bất đồng và cách giải quyết

| Chủ đề | Các ý kiến | Quyết định và căn cứ |
|---|---|---|
| Fingerprint của cache v1 | Điều phối viên kết luận không commit nào khớp. Agent B dựng lại được cả hai fingerprint | **Agent B đúng.** Khi chạy v1, `perturbations.py` dùng CRLF, ba file kia dùng LF. Với kiểu đó, `a0f8b31` cho `b7bb8369…` và `dfc58af` cho `4da3918d…`. Công cụ Phase 0 nay tự kiểm điều này và dừng nếu lệch |
| Đầu vào chỉ có trên một máy | Agent B xếp critical | Ghi là high (R22): chưa làm sai kết quả nào, nhưng cần sao lưu |
| Trung bình của mẫu sâu | Agent D cân lại theo tỉ lệ quần thể, ví dụ Comprehensiveness giảm từ 0,325 còn 0,185 | Không dùng số cân lại làm ước lượng: vài ô chỉ có 3 ca, xác suất chọn mẫu không khôi phục được. Chỉ coi là dấu hiệu cho thấy mẫu sâu không đại diện |
| Độ nhạy của phép dò khoảng lặng | Agent C cho rằng độ nhạy thấp. Agent D ước lượng độ nhạy đủ, nhưng mốc 0,55 quá rộng | Hai ý không loại trừ nhau. Cách viết chung: "không phát hiện tín hiệu lớn ở mức câu" (R14) |

## Bản nháp kế hoạch thống kê cho Phase 1 (agent D)

Kế hoạch này **định trước nhưng không mù**: kết quả v1 trên cùng dữ liệu và model đã được biết. Cần chốt và commit trong `phase_1_plan.md` trước mọi lần chạy.

- **Đơn vị suy luận:** người nói. Âm vị và câu lồng bên trong. EpaDB (10 người) là bộ khẳng định; L2-ARCTIC (4 người) chỉ mô tả.
- **Mẫu mới**, có xác suất chọn được ghi lại, cỡ bằng nhau mỗi người nói, loại các ca sâu của v1.
- **Bốn giả thuyết chính**, đều là hiệu bắt cặp của Spearman trên |attribution|:
  1. IG với hai baseline giống nhau hơn IG của hai âm khác nhau trong cùng câu.
  2. IG ổn định dưới biến đổi giữ nguyên nhãn, so với cùng mốc trên.
  3. Sau khi khởi tạo lại toàn bộ, độ giống bản gốc thấp hơn độ giống giữa các seed huấn luyện độc lập.
  4. Head học nhãn đã đổi khác head học nhãn thật nhiều hơn các seed nhãn thật khác nhau.
- **Đổi nhãn:** hoán vị trong từng người nói × âm vị chuẩn, chỉ ở tập huấn luyện, ít nhất 5 hoán vị và 5 seed nhãn thật. So AUC với mốc chỉ biết âm vị, không so với 0,5. Chỉ áp dụng cho DirectMDHead, vì 7c19bf8 học chuỗi âm chứ không học nhãn đúng/sai.
- **Hiệu chỉnh:** Holm trên các phép kiểm chính của EpaDB. Phần còn lại ghi là thăm dò.
- **Loại ca:** đoạn rỗng thì loại và đếm. Ca Δ gần 0 không loại khỏi phân tích chính mà đánh dấu, báo sai số tuyệt đối, và báo kết quả có và không có chúng.

Bổ sung từ R03: báo lift trong âm đích của model đã học **trừ** model ngẫu nhiên hóa, trên XLS-R thật.

## Phần chưa được review

- Trích dẫn trong `01_literature_review.md`: chỉ 6 nguồn được kiểm nhanh, 4 khớp nội dung và 2 chỉ xác nhận metadata. Phần còn lại chưa kiểm.
- Kết quả của các branch v2, v4 và `sci2027-paper2`.
- Ranh giới alignment so với ranh giới do người gán.
