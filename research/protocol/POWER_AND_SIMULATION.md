# Công suất và mô phỏng

> Mọi số ở mục 1–4 là **mô phỏng hoặc tính chính xác** theo giả định. Không phải bằng chứng về người học thật. Mục 5 dùng dữ liệu thật đã xem trước, chỉ để lập kế hoạch.

| Thông tin | Giá trị |
|---|---|
| Code | [protocol_simulation.py](../analysis/protocol_simulation.py), [learner_rules.py](../analysis/learner_rules.py), [pilot_variance.py](../analysis/pilot_variance.py) |
| Kết quả | [protocol_simulation.json](../analysis/protocol_simulation.json), [pilot_variance.json](../analysis/pilot_variance.json) |
| Seed | 20261229; mỗi tình huống có luồng ngẫu nhiên riêng |
| Lặp | 200 (phương pháp, công suất), 300 (nhóm), 300–400 (mức sai) |
| Test | 13 test, `python -m pytest research/analysis -q` |

## 1. Giả định của mô phỏng

Điểm của âm đúng = lệch người nói + lệch câu + lệch loại âm + nhiễu N(0, 1). Âm sai cộng thêm 1,6 (và một lệch riêng của người).

| Hằng số | Giá trị |
|---|---|
| Độ lệch giữa người nói | 0,3 (thử 0; 0,2; 0,45; 0,6) |
| Độ lệch khoảng cách đúng–sai giữa người nói | 0,3 |
| Độ lệch câu / loại âm | 0,2 / 0,35 |
| Tỷ lệ lỗi | Beta, trung bình 20% (5% cho kiểu speechocean762) |
| Số loại âm, âm mỗi câu | 40; 25 (19 cho kiểu speechocean762) |

Các hằng số đặt bằng tay cho gần với dữ liệu thăm dò. Phân bố chuẩn là giả định dễ chịu; điểm thật có thể lệch và đuôi dày.

## 2. Cần bao nhiêu người hiệu chuẩn (tính chính xác)

| Bảo vệ | Trung bình | Độ tin 90% | Độ tin 95% |
|---|---|---|---|
| 80% | 4 | 11 | 14 |
| 90% | 9 | 22 | 29 |
| 95% | 19 | 45 | 59 |

Hai cột phải dùng ngưỡng chặt nhất và cần người nói độc lập.

**Một ngưỡng đã khóa thật ra bảo vệ bao nhiêu?** Mục tiêu 80%, khoảng 90% qua các lần chọn nhóm hiệu chuẩn:

| Người hiệu chuẩn | 10 | 20 | 40 | 125 | 250 |
|---|---|---|---|---|---|
| Tỷ lệ bảo vệ thật | 61–96% | 66–93% | 70–90% | 74–86% | 76–84% |

Với 10–20 người, "80%" là một lời hứa rất lỏng.

## 3. Phép kiểm định có đúng mức sai không?

Hai điểm số tốt **ngang nhau**. Tỷ lệ báo "khác biệt" nên là 5%:

| Số người | Đổi dấu theo cặp người nói | Bootstrap có đặt lại ngưỡng |
|---|---|---|
| 14 | 21% | 3% |
| 24 | 26% | 2% |
| 45 | 24% | 4% |
| 70 | 23% | 4% |
| 125, ít lỗi | 16% | 3% |
| 250, ít lỗi | 15% | 2% |

Phép đổi dấu **không dùng được**. Phép thay thế hơi thận trọng. Sai số Monte Carlo khoảng 1 điểm ở cột phải.

## 4. Công suất

**RQ2.** Mô phỏng, trừ trung vị so với thô, kiểm định hai phía 5%:

| Số người | Lệch người nói 0,2 | 0,3 | 0,45 |
|---|---|---|---|
| 14 | 6% | 28% | 50% |
| 24 | 8% | 28% | 57% |
| 45 | 10% | 48% | 76% |
| 70 | 16% | 56% | 88% |
| 125, kiểu speechocean762 | 74% | 98% | – |
| **250, kiểu speechocean762** | **96%** | **100%** | – |

Lợi ích trung bình tương ứng ở 250 người là 2,6 và 4,8 điểm. Các dòng 14–70 dùng tỷ lệ lỗi 20% nên lợi ích hơi khác.

**RQ3.** Tính chính xác. Hiệu chuẩn 125 người, lời hứa 80%, kiểm định một phía 5%:

| Người đích | Thật ra bảo vệ 70% | 60% | 50% | 40% |
|---|---|---|---|---|
| 10 | 15% | 37% | 62% | 83% |
| 20 | 23% | 58% | 87% | 98% |
| 39 | 26% | 75% | 97% | 100% |

RQ3 chỉ phát hiện được **thất bại lớn**. Với 10 người, "không có ý nghĩa" không có nghĩa là lời hứa giữ được. Holm qua 4 phép còn làm công suất thấp hơn bảng.

**RQ4.** 20 người, bác lời hứa khi có **ít nhất 8 người vượt mức** (p = 0,042). Bản giai đoạn 1 dùng nhị thức thường và ghi p = 0,032; cách đó sai vì 20 người dùng chung một ngưỡng.

## 5. Phương sai từ dữ liệu thăm dò

Sai số chuẩn của hiệu "chuẩn hóa − thô", và số người cần để có công suất 80% cho 3 điểm:

| Corpus | Người | Sai số chuẩn (năm cấu hình) | Người cần |
|---|---|---|---|
| L2-ARCTIC | 14 | 2,2 – 2,8 điểm | 59 – 95 |
| EpaDB | 20 | 3,1 – 4,7 điểm | 168 – 378 |

**Kết luận:** L2-ARCTIC (24 người) và EpaDB (50 người) **không đủ** cho RQ2, kể cả khi dùng hết. Đây là lý do RQ2 đặt trên speechocean762.

**Chưa biết:** sai số chuẩn thật trên speechocean762. Tôi cố ý không tính, vì phải nhìn vào chính dữ liệu của endpoint trước khi khóa. Nếu nó giống EpaDB, 250 người cho công suất khoảng 62–93% với 3 điểm.

## 6. Số nhãn để đo độ đồng thuận

Khoảng 95% của Cohen's kappa, tỷ lệ lỗi 20%, hệ số thiết kế 2:

| Kappa | ±0,05 | ±0,10 |
|---|---|---|
| 0,5 | 4.034 âm | 1.009 âm |
| 0,7 | 2.605 âm | 652 âm |
