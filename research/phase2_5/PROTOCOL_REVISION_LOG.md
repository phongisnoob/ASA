# Nhật ký sửa protocol

Ngày 2026-12-31. "Endpoint chính" nghĩa là thay đổi có ảnh hưởng tới endpoint chính không.

| | Câu cũ | Vấn đề | Bằng chứng | Câu mới | Endpoint chính? | Cần dữ liệu hoặc nhãn mới? |
|---|---|---|---|---|---|---|
| 1 | Endpoint chính: hiệu recall "chuẩn hóa trừ thô" trên 175 người có ≥ 3 âm sai | Kết luận đổi dấu theo cách lấy trung bình; hiệu ứng dự kiến dưới 1 điểm | [RQ2](RQ2_METHOD_AND_POWER_AUDIT.md) mục 1, 5 | Endpoint chính: phần recall mất **do người học khác nhau**, sau khi trừ nhiễu | **Có, thay hẳn** | Không |
| 2 | RQ1: chi phí của quy tắc so với ngưỡng gộp | Người học giống hệt nhau vẫn có chi phí | [Thống kê](STATISTICAL_AUDIT.md) mục 2 | Báo tổng, phần nhiễu và phần người học | **Có** | Không |
| 3 | RQ2: kiểm định, kèm bốn loại kết luận | "Tương đương" che việc nhóm yếu bị thiệt | [RQ2](RQ2_METHOD_AND_POWER_AUDIT.md) mục 1 | Phụ, chỉ ước lượng, báo theo ba nhóm lỗi | Có | Không |
| 4 | RQ3: kiểm định lời hứa trên L2-ARCTIC và EpaDB | Quá ít người; nhãn khác khái niệm; miền nhà của detector | [Thống kê](STATISTICAL_AUDIT.md) mục 5, [dữ liệu](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) mục 2 | Chỉ mô tả, trên L2-ARCTIC | Không | **Có**: ≥ 94 người đích, nhãn tương thích |
| 5 | Sai = ít nhất 3 chuyên gia cho dưới 2 | Gộp cả "đúng nhưng nặng giọng" | [Dữ liệu](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) mục 1 | Sai = ít nhất 3 cột cho 0; phần giữa bị che | **Có**: 4.543 → 4.002 âm sai | Không |
| 6 | Recall trên người có ≥ 3 âm sai | Loại đúng nhóm hưởng lợi nhất từ chuẩn hóa | [RQ2](RQ2_METHOD_AND_POWER_AUDIT.md) mục 1 | Người có ≥ 1 âm sai: 202 người | **Có** | Không |
| 7 | "FRR", "FAR" | Ngược nghĩa với xác minh người nói | [Phản biện](INDEPENDENT_REVIEWER_REPORT.md) | FPR, FNR; "tỷ lệ bảo vệ" và "độ phủ" định nghĩa một lần | Chỉ tên gọi | Không |
| 8 | "Từng chuyên gia" | Không rõ mỗi cột có là một người cố định | [Dữ liệu](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) mục 1 | "Cột điểm" | Không | Cần tác giả corpus xác nhận |
| 9 | EpaDB là đích của RQ3 | Không có nhãn chính thức; ba giấy phép mâu thuẫn | [Dữ liệu](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) mục 3 | Không dùng | Không | **Có** |
| 10 | Điều kiện "ba dataset": đạt | Chỉ một corpus dùng được để kết luận | Mục 5 cùng file | **Không đạt** | Không | **Có** |
| 11 | Sai số chuẩn 1,0–1,3; phát hiện được 2,8–3,6 điểm | Một seed, chưa chỉnh Holm, phụ thuộc giả định | [Thống kê](STATISTICAL_AUDIT.md) mục 4 | Sai số chuẩn chưa biết, 0,5–1,9 | Có | Không |
| 12 | PAC: 14 người, ngưỡng chặt nhất | Chỉ đúng ở số người tối thiểu | `audit_checks.py` | 108/125 hoặc 211/250 | Không | Không |
| 13 | Bản thu dài hơn có thể che thất bại | Không đúng trong mọi trường hợp | [Reviewer B](reviews/B_statistics.md) mục 8 | Vẫn cắt bằng độ dài, bỏ câu về hướng | Không | Không |
| 14 | Chín phương pháp | Nhiều cách không trả lời câu hỏi nào | [RQ2](RQ2_METHOD_AND_POWER_AUDIT.md) mục 3 | Giữ ba, thêm trừ trung vị làm phụ | Không | Không |
| 15 | `*` của L2-ARCTIC: chỗ che, chỗ tính sai | Mâu thuẫn | [Phản biện](INDEPENDENT_REVIEWER_REPORT.md) | Tính là sai; `err` thì che | Không | Không |
| 16 | "MDD", "L2 learners", "nhiều corpus", "Transfer" trong tên và tuyên bố | Dữ liệu không đỡ được | [Dữ liệu](DATASET_CONSTRUCT_VALIDITY_AUDIT.md) | "Phát hiện", "người Quan Thoại", một corpus | Không | Không |
| 17 | Ma trận tài liệu: mô tả B16, N10, A01, L01, N03, N07, N08 | Sai hoặc thiếu | [Tính mới](LITERATURE_NOVELTY_AUDIT.md) mục 2 | Đã sửa, thêm N11–N17 | Không | Không |
| 18 | "Ai vượt mức phụ thuộc vào người chấm" (2–96%) | Bảng đổi người báo lỗi chứ không đổi nhãn | [H6](../h6/H6_GO_NO_GO.md) mục 1–2 | Rút lại | Không | Không |
| 19 | "speechocean762 không ghi âm thực đọc" | Bản chính thức mới hơn có ghi | [H6](../h6/H6_GO_NO_GO.md) mục 6 | Chỉ đúng với bản đang dùng | Không | Cần tải bản mới |

**Không file nghiên cứu nào bị xóa.** Mục 4 của `POWER_AND_SIMULATION.md` được giữ nguyên và ghi rõ là lỗi thời.
