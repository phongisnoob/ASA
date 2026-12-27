# Phase 1: độ tin cậy của attribution

> **KHUNG BÁO CÁO, CHƯA CÓ KẾT QUẢ.** Viết ngày 2026-12-27, trước khi có số liệu thật. Mọi chỗ ghi `[chờ số liệu]` chỉ được điền từ [phase_1_tables.md](phase_1_tables.md), file do `scripts/xai_v2/phase1_report.py` sinh ra. Câu kết luận phải theo mục 6 của [kế hoạch](phase_1_plan.md).

## 1. Kết luận ngắn

`[chờ số liệu]`

## 2. Đã chạy gì

- Mẫu: 95 câu, 190 âm, 10 người nói EpaDB (kiểm định); 40 câu, 80 âm, 4 người nói L2-ARCTIC (mô tả).
- Thiết bị và số bản đồ dùng được: `[chờ số liệu]`
- Tính lại 5% trong tiến trình khác: `[chờ số liệu]`

## 3. Bảy phép kiểm định

![Bảy phép kiểm định trên EpaDB](figures/phase_1_confirmatory.png)

| Phép | Kết quả | Khi bỏ ca có cờ | Câu được phép viết (kế hoạch, mục 6) |
|---|---|---|---|
| H1, hai hệ | `[chờ số liệu]` | `[chờ số liệu]` | |
| H2, hai hệ | `[chờ số liệu]` | `[chờ số liệu]` | |
| H3, hai hệ | `[chờ số liệu]` | `[chờ số liệu]` | |
| H4, DirectMDHead | `[chờ số liệu]` | `[chờ số liệu]` | |

Đối chứng phải nêu **ngay cạnh** kết quả: H1, H2 của model ngẫu nhiên; H3 với cách khởi tạo khác; H4 với head cùng nhãn nhiễu. `[chờ số liệu]`

## 4. Độ ổn định

![Phân phối độ giống sau ba biến đổi nhỏ](figures/phase_1_stability.png)

`[chờ số liệu]`

## 5. Ảnh hưởng của baseline

![Độ giống giữa các baseline](figures/phase_1_baselines.png)

`[chờ số liệu]`

## 6. Ngẫu nhiên hóa model

![Độ giống sau khi khởi tạo lại từng phần](figures/phase_1_randomisation.png)

`[chờ số liệu]`

## 7. Đổi nhãn huấn luyện

Mức null của AUC, đối chứng, H4: `[chờ số liệu]`

## 8. Comprehensiveness và Sufficiency

`[chờ số liệu]`

## 9. Giới hạn đã biết trước khi có số liệu

- Khoảng tin cậy cho người nói mới dựa trên 10 người (EpaDB); 4 người của L2-ARCTIC không đủ để kiểm định.
- IG tính trên khung CNN, không phải trên waveform.
- **Một bản đồ của lần chạy thử khác nhau giữa hai GPU, chưa rõ nguyên nhân:** `PNV_arctic_b0465/41`, `linear_l18`, baseline im lặng. RTX 3050 dừng ở 144 bước, L4 ở 272 bước, 1 − cosine = 0,0040; cả hai có trạng thái `ok`. 39 bản đồ còn lại lệch dưới 0,001. Thêm nhiễu tương đối 1e-7 đến 1e-4 vào đầu vào trên RTX 3050 vẫn luôn ra 144 bước, nên làm tròn ở đầu vào không giải thích được. Không tính lại trên L4 theo quyết định của người dùng.
- GPU RTX 3050 từng trả sai mã kiểm trọng số (kế hoạch, mục 10). Khi đó bộ nhớ GPU đang ép xung +496 MHz; chưa đo lại sau khi đưa về mặc định.

## 10. Lỗi đã tìm và sửa

Xem [phase_1_agent_review.md](phase_1_agent_review.md) và mục 10 của [kế hoạch](phase_1_plan.md). Lỗi tìm thấy khi đọc kết quả: `[chờ số liệu]`

## 11. Cổng nghiệm thu

| Điều kiện | Trạng thái |
|---|---|
| Completeness ghi cho từng baseline; ca Δ gần 0 xử lý đúng | code và test xong; `[chờ số liệu]` |
| Độ ổn định cùng timeline, có phân phối theo ca | code và test xong; `[chờ số liệu]` |
| Ngẫu nhiên hóa trên bản sao; model gốc không đổi | code và test xong; `[chờ số liệu]` |
| Đổi nhãn có huấn luyện lại, chia theo người nói | head đã huấn luyện; `[chờ số liệu]` |
| Test metric trên model đồ chơi | đạt |
| Kết luận không vượt bằng chứng | chờ báo cáo |
| Review độc lập, không còn lỗi nghiêm trọng | code: đã review; kết quả: chờ |
