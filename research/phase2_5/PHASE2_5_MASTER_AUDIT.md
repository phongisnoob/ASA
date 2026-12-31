# Giai đoạn 2.5: kiểm tra độc lập H5

Ngày 2026-12-31. Điểm xuất phát: commit `a7d2c83`. Không train, không chạy suy luận, không mở nhãn HANU-Test, không sửa mô hình hay checkpoint.

## Quyết định: NO-GO

**H5 (kiểm soát báo oan cho từng người học) không nên sang giai đoạn 3.** Code thống kê đúng, nhưng thứ nó đo không trả lời câu hỏi của bài, và dữ liệu hiện có không đỡ được phần chuyển corpus. Chi tiết: [GO_NO_GO_DECISION.md](GO_NO_GO_DECISION.md).

## Năm phát hiện quyết định

1. **"Cái giá" phần lớn là nhiễu.** Người học giống hệt nhau vẫn có 46% vượt mức, và quy tắc vẫn tốn 2,5–3,2 điểm recall.
2. **Endpoint chính cũ không ổn định.** Dấu đổi theo cách lấy trung bình.
3. **RQ3 không chứng minh được gì theo hướng tích cực.** Quá ít người, và nhãn không tương thích.
4. ~~Nhãn chi phối kết quả~~ **Rút lại.** Con số 2–96% đo độ khắt khe của người báo lỗi, không đo ảnh hưởng của nhãn. Xem [H6](../h6/H6_GO_NO_GO.md).
5. **Tính mới yếu.** Khoảng trống còn, nhưng chỉ là ứng dụng của các phần đã biết.

## Năm luồng kiểm tra

| Luồng | Kết luận của reviewer | Tổng hợp | Báo cáo gốc |
|---|---|---|---|
| A. Tính mới | Còn, yếu | [LITERATURE_NOVELTY_AUDIT](LITERATURE_NOVELTY_AUDIT.md) | [A](reviews/A_literature.md) |
| B. Thống kê | Phép so sánh chính đúng cho một đại lượng hẹp; RQ3 thì không | [STATISTICAL_AUDIT](STATISTICAL_AUDIT.md) | [B](reviews/B_statistics.md) |
| C. Dữ liệu | Chỉ hỗ trợ "phát hiện lỗi", trên một corpus | [DATASET_CONSTRUCT_VALIDITY_AUDIT](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) | [C](reviews/C_datasets.md) |
| D. RQ2 | Hạ xuống phụ | [RQ2_METHOD_AND_POWER_AUDIT](RQ2_METHOD_AND_POWER_AUDIT.md) | [D](reviews/D_rq2.md) |
| E. Phản biện tạp chí | NO-GO như đang viết | [INDEPENDENT_REVIEWER_REPORT](INDEPENDENT_REVIEWER_REPORT.md) | [E](reviews/E_journal_review.md) |

Báo cáo gốc bằng tiếng Anh, giữ nguyên nội dung, chỉ bỏ đường dẫn trên máy. Các reviewer là subagent AI, không phải người.

**Chỗ các reviewer bất đồng, và cách lead xử lý:**

| Bất đồng | Xử lý |
|---|---|
| B coi RQ2 dùng được làm chính, D và E thì không | Theo D. B xét phép kiểm định có đúng không; D xét đại lượng có nghĩa không. Cả hai đều đúng |
| Sai số chuẩn RQ2: B được 1,6–1,9, D được 0,5–0,9 | Khác giả định. Ghi là **chưa biết** |
| D muốn giữ RQ1 làm chính, E muốn dừng | Viết lại endpoint theo D để lưu; quyết định theo E, vì còn các lý do về dữ liệu và tính mới |

## Mức chắc chắn của các kết luận

| Loại | Kết luận |
|---|---|
| **Nguồn gốc** | Quy tắc đã có (S01). B16 không có kết quả thực nghiệm (abstract). FPR 8,38% giữa hai lần gán L2-ARCTIC (N08) |
| **Artifact của repo** | Dữ liệu train của D1, D2; EpaDB bị loại 54% số câu |
| **Tính lại độc lập** | Số đếm nhãn và FPR theo cột điểm; phần nhiễu của cái giá; công suất RQ3; code bootstrap |
| **Chỉ một reviewer** | Trung vị theo tỷ lệ lỗi (0,78–0,81, chỉ 16 người); RQ2 đổi dấu; toàn văn N11–N15 |
| **Giả định** | Hình dạng điểm số trên speechocean762; độ lệch giữa người nói |
| **Chưa rõ** | Toàn văn B16, N10, N17; mỗi cột điểm có là một người không; giấy phép EpaDB; đồng thuận HANU |

## Các file khác

[Nhật ký sửa protocol](PROTOCOL_REVISION_LOG.md) · [Test và mô phỏng](TEST_AND_SIMULATION_REPORT.md) · [Code độc lập](independent/)
