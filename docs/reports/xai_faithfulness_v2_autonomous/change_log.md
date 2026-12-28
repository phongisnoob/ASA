# Nhật ký thay đổi

Nhánh `feat/xai-faithfulness-v2-autonomous`, tách từ `51f96bf` của `feat/xai-faithfulness-v2`.

## Không đụng tới

- Mọi file của V1, V2, kể cả `results/xai_faithfulness_v2/` và `docs/reports/xai_faithfulness_v2/`.
- `modules/m2`, `m3`, `m4`, `apps/`, cache và checkpoint. M4 không nhận chính sách im lặng mới.

## Thêm

| Nhóm | File trong `scripts/xai_v2_autonomous/` | Việc |
|---|---|---|
| Phase 0 | `provenance.py`, `data.py`, `runner.py`, `publish.py` | Manifest băm mọi đầu vào, niêm phong, chạy tiếp, từ chối ghi đè |
| Chung | `engine.py`, `audio.py`, `population.py`, `pairs.py`, `stats.py` | Chấm theo vùng, nền, nhiễu, kênh, ghép cặp cùng âm, thống kê theo người |
| Phase 1 | `planted.py`, `attribution.py` | Tiếng bíp cài sẵn; IG so với Shapley cùng điểm đầu và cuối |
| Phase 2 | `crossover.py`, `validity.py` | Hoán đổi audio thật cùng âm, cùng người; bảng kiểm chỗ nối |
| Phase 3 | `coalitions.py`, `evidence.py`, `results_population.py` | 16 liên minh, 4 cách điền; mốc lời câu; đầu học lại |
| Phase 4 | `corruption.py` | 37 điều kiện nhiễu và kênh |
| Phase 5 | `results_population.py` | Im lặng, đối thủ biết lời câu |
| Tổng hợp | `results_edits.py`, `confirm.py`, `figures.py` | JSON, Holm cho 8 phép thử, hình và bảng |

Test: năm file `scripts/tests/test_xai_v2a_*.py`.

## Sửa trong lúc làm, trước khi mở nhóm mới

| Lỗi | Phát hiện bởi | Sửa |
|---|---|---|
| Nền donor phần lớn là tiếng ù dưới 80 Hz | Agent H | Lọc 80 Hz, san đều; bỏ lượt chạy dở, chấm lại |
| K2 mất 46% hoán đổi vì lệch độ dài | Chạy thử trên test | Chọn bộ bốn bản thu theo độ dài; còn mất 13% |
| Đầu nhiều seed trên dev đọc cột không tồn tại | Sập khi chạy thử | Sửa chỉ số |
| K2, K3 lẫn với lời câu | Agent D | Thêm ước lượng ở cùng mức lời câu, bắt buộc |
| K1 so hai tập âm hơi khác nhau (2 âm) | Agent D | Dùng cùng tập âm; 7c19bf8 từ +0,0270 thành +0,0263 |
| K4 có thêm một cột so với đối thủ | Agent D | Đối thủ có cùng cột |
| Chưa có Holm chung cho 8 phép; chưa xử lý "ngược chiều", "không tính được" | Agent chính, Agent D | `confirm.py` |
| Code tổng hợp không bị khóa | Agent D | Ghi mã băm; nhóm mới chỉ tổng hợp từ code đã commit |

Các lượt chạy thử bị thay thế (`crossover-test-35736695ed3d`, `planted-test-122b776620f1`, `population-test-44e2b43e0d22`) đã được xóa. Chúng do phiên này tạo ra và chỉ chứa dữ liệu test. File JSON thăm dò trên test được sinh lại sau mỗi lần sửa code tổng hợp.

## Các mốc

| Commit | Nội dung |
|---|---|
| `87c6159`, `d74fca6`, `158b6be`, `63a9e2a` | Hạ tầng, thí nghiệm, tổng quan tài liệu, phân tích lỗ hổng |
| `d5fdfb4` | Khóa protocol |
| `2c92a82` | Chỉ sửa chú thích kiểu. Mọi lượt chạy trên 30 người mới dùng code này |
| sau khi mở | `posthoc_text.py`: kiểm hậu nghiệm mốc lời câu. Không đổi phép thử, protocol hay code chấm điểm |

## Sau lần phản biện thứ hai của Agent H

Không có lỗi code nào làm sai số liệu. Năm chỗ trong báo cáo được viết lại: độ lớn của K1 tùy mốc lời câu; độ nhạy của K3 ở DirectMD; bỏ câu so logit giữa hai hệ; nêu rõ khoảng của K2, K3 chỉ theo người nói; lợi ích của đặc trưng bỏ vùng trên cả 30 người. Agent chính tính lại điểm đầu tiên bằng code riêng và ra kết quả gần trùng (+0,013 và +0,017, so với +0,014 và +0,014).
