# Báo cáo test và mô phỏng

Mọi thứ ở đây là **kiểm tra phần mềm, phép tính chính xác hoặc dữ liệu tổng hợp**. Không phải bằng chứng về người học thật, trừ mục 3 (đếm nhãn công khai).

## 1. Code và test

| File | Làm gì | Loại |
|---|---|---|
| [learner_rules.py](../analysis/learner_rules.py) | Quy tắc, bootstrap; thêm `split_cost` và chặn điểm trống | Sửa |
| [identical_learners.py](../analysis/identical_learners.py) | Cái giá khi người học giống hệt nhau | Tính chính xác |
| [audit_checks.py](../analysis/audit_checks.py) | PAC, số người đích, xác suất từng loại kết luận | Tính chính xác |
| [label_reference_audit.py](../analysis/label_reference_audit.py) | FPR của từng cột điểm so với đa số các cột khác | Đếm nhãn thật |
| [independent/](independent/) | Bản viết độc lập của reviewer B | Mô phỏng |

| Kiểm tra | Kết quả |
|---|---|
| `research/analysis` | 25 test đạt |
| `scripts/tests` | 420 đạt, 2 bỏ qua, 2 lỗi đã biết trước (xfail) |
| `tools/tests` | 12 đạt |
| ruff, mypy, link trong `research/` | Đạt |
| Chạy lại bốn script có JSON lưu sẵn | Trùng từng byte |
| Thay đổi ngoài thư mục `research/` | Không có |

## 2. Mô phỏng độc lập của phép so sánh chính cũ (RQ2)

Reviewer B, 250 người, 4.000 lần cho ba tình huống không có hiệu ứng, 2.000 lần cho các tình huống khác, riêng hai lưới điểm phụ 1.000 lần. Đơn vị: điểm phần trăm.

| Tình huống | Giá trị thật | Lệch | Độ lệch chuẩn / sai số chuẩn trung bình | Chứa giá trị thật | Bác bỏ 0 |
|---|---|---|---|---|---|
| Hai cách như nhau | 0 | 0,00 | 0,76 / 0,81 | 96,7% | 3,4% |
| Không hiệu ứng, lệch độ rộng | 0 | +0,05 | 1,27 / 1,29 | 95,8% | 4,3% |
| Không hiệu ứng, lệch theo trình độ | 0 | −0,01 | 1,60 / 1,64 | 95,3% | 4,9% |
| Chỉ lệch cộng | 5,0 | +0,07 | 1,59 / 1,67 | 95,6% | 86% |
| Lệch cộng gắn với trình độ | 0,8 | −0,04 | 1,59 / 1,65 | 95,8% | 7% |
| Đuôi nặng | 5,0 | +0,05 | 1,71 / 1,74 | 95,8% | 84% |
| Tỷ lệ lỗi gấp ba | 4,0 | −0,04 | 1,46 / 1,51 | 95,3% | 74% |
| Độ dài khác nhau | 4,5 | +0,02 | 1,70 / 1,75 | 95,9% | 74% |
| Số âm đúng rất khác nhau | −1,7 | −0,02 | 1,91 / 1,94 | 94,9% | 14% |
| Âm phụ thuộc theo câu | 5,2 | −0,02 | 1,68 / 1,73 | 95,5% | 87% |
| **Điểm trùng nhau, xấu nhất** | 2,8 | +0,14 | 5,64 / 4,17 | **82,5%** | 29% |
| Thiếu điểm | 5,1 | −0,02 | 1,71 / 1,77 | 95,7% | 83% |

Sai số mô phỏng khoảng 0,3 điểm cho cột "bác bỏ 0" và 0,5 cho cột "chứa giá trị thật". Các "giá trị thật" ở đây là do kịch bản đặt ra, **không dự báo** hiệu ứng trên dữ liệu thật.

**Kiểm tra chéo:** hai bản code khớp tới 5e-17 trên hơn 100.000 phép so sánh có trọng số, kể cả khi điểm trùng nhiều và số âm rất ít.

## 3. Tách cái giá thành hai phần

`split_cost` trên dữ liệu tổng hợp, 60 lần, 250 người:

| Lệch giữa người nói | Tổng | Do nhiễu | Do người học khác nhau |
|---|---|---|---|
| 0 | −3,9 | −3,6 | −0,3 |
| 0,1 | −4,8 | −3,8 | −1,0 |
| 0,2 | −6,0 | −3,8 | −2,3 |
| 0,3 | −7,0 | −4,0 | −3,0 |
| 0,45 | −7,7 | −4,3 | −3,4 |

- Khi không có khác biệt, phần thứ ba gần 0 nhưng **không đúng bằng 0** (−0,3).
- **Chưa có khoảng tin cậy và chưa kiểm chứng.** Bảng này do lead chạy bằng script tạm; script không có trong repo, còn hàm và test thì có.

## 4. Chạy lại

```
python -m pytest research/analysis -q
python research/analysis/audit_checks.py OUT_JSON
python research/analysis/identical_learners.py OUT_JSON
python research/analysis/label_reference_audit.py SPEECHOCEAN762_DIR OUT_JSON
cd research/phase2_5/independent && python check_core.py && python cross.py
```

Mô phỏng lớn trong `independent/`: chạy `truth.py`, rồi `sim.py TÊN SỐ_LẦN`, rồi `ana.py`. Kết quả thô không lưu trong repo. Mô phỏng của reviewer D cần điểm số riêng nên **không có trong repo**; chỉ có [báo cáo](reviews/D_rq2.md).
