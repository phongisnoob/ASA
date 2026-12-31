# Công suất và mô phỏng

> **Trạng thái 2026-12-31: NO-GO.** Không khóa và không chạy theo tài liệu này. Nó được sửa cho đúng để lưu lại và để dùng lại từng phần. Lý do: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).

> **Mục 4 (RQ2, RQ3) đã lỗi thời.** Reviewer cho thấy sai số chuẩn của RQ2 phụ thuộc mạnh vào giả định: 0,5–0,9 điểm nếu người nói lệch ít và gộp ba seed, 1,6–1,9 nếu lệch nhiều. Bảng dưới dùng một seed và chưa chỉnh Holm. Số hiện hành: [TEST_AND_SIMULATION_REPORT.md](../phase2_5/TEST_AND_SIMULATION_REPORT.md).

> Mọi số ở mục 1–4 là **mô phỏng hoặc tính chính xác** theo giả định. Không phải bằng chứng về người học thật. Mục 5 dùng dữ liệu thật đã xem trước, chỉ để lập kế hoạch.

| Thông tin | Giá trị |
|---|---|
| Code | [protocol_simulation.py](../analysis/protocol_simulation.py), [learner_rules.py](../analysis/learner_rules.py), [pilot_variance.py](../analysis/pilot_variance.py) |
| Kết quả | [protocol_simulation.json](../analysis/protocol_simulation.json), [pilot_variance.json](../analysis/pilot_variance.json) |
| Seed | 20261229; mỗi tình huống có luồng ngẫu nhiên riêng |
| Lặp | 200 (phương pháp, công suất), 300 (nhóm), 400 (mức sai) |
| Test | Xem `python -m pytest research/analysis -q` |

## 1. Giả định của mô phỏng

Điểm của âm đúng = lệch người nói + lệch câu + lệch loại âm + nhiễu N(0, 1). Âm sai cộng thêm 1,6 (và một lệch riêng của người).

| Hằng số | Giá trị |
|---|---|
| Độ lệch giữa người nói | 0,3 (thử 0; 0,2; 0,45; 0,6) |
| Độ lệch khoảng cách đúng–sai giữa người nói | 0,3 |
| Độ lệch câu / loại âm | 0,2 / 0,35 |
| Tỷ lệ lỗi | Beta, trung bình 20%. Kiểu speechocean762: trung bình 4%, rất lệch (tổng tham số 5) |
| Số loại âm, âm mỗi câu | 40; 25 (18 cho kiểu speechocean762) |

Các hằng số đặt bằng tay cho gần với dữ liệu thăm dò. Phân bố chuẩn là giả định dễ chịu; điểm thật có thể lệch và đuôi dày.

## 2. Cần bao nhiêu người hiệu chuẩn (tính chính xác)

| Bảo vệ | Trung bình | Độ tin 90% | Độ tin 95% |
|---|---|---|---|
| 80% | 4 | 11 | 14 |
| 90% | 9 | 22 | 29 |
| 95% | 19 | 45 | 59 |

Hai cột phải là số người *ít nhất*, khi đó phải dùng ngưỡng chặt nhất. Nhiều người hơn thì hạng nới dần: 108/125, 211/250 cho 80% với độ tin 95%.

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
| 250, kiểu speechocean762, ≥ 3 âm sai | 9% | 4% |
| 250, kiểu speechocean762, ≥ 5 âm sai | 11% | 5% |

Phép đổi dấu **không dùng được**. Sai số Monte Carlo khoảng 1 điểm ở cột phải. Reviewer viết lại mô phỏng độc lập và được 4–5,2% ở 250 người, kể cả khi điểm lệch hoặc đuôi dày.

## 4. Công suất

### RQ2

**Sửa so với bản trước.** Bản đầu ghi công suất 96–100% ở 250 người. Con số đó giả định 248 người có đủ âm sai. Đếm nhãn thật thì chỉ 175 người có từ 3 âm sai và 118 người có từ 5. Mô phỏng mới dùng phân bố lỗi gần với số đếm thật (157 và 115 người).

| Tối thiểu | Lệch người nói | Điểm người yếu lệch cao hơn? | Hiệu trung bình | Độ lệch chuẩn của hiệu | Công suất |
|---|---|---|---|---|---|
| 3 âm sai | 0,2 | Không | +0,8 điểm | 1,0 | 11% |
| 3 âm sai | 0,2 | Có (0,5) | −0,9 | 1,0 | 16% |
| 3 âm sai | 0,3 | Không | +3,0 | 1,2 | 65% |
| 3 âm sai | 0,3 | Có (0,5) | +0,6 | 1,2 | 5% |
| 5 âm sai | 0,2 | Không | −0,2 | 1,0 | 3% |
| 5 âm sai | 0,2 | Có (0,5) | −3,3 | 1,1 | 86% |
| 5 âm sai | 0,3 | Không | +2,0 | 1,3 | 31% |
| 5 âm sai | 0,3 | Có (0,5) | −2,3 | 1,2 | 41% |

**Đọc bảng:**

- **Độ chính xác:** sai số chuẩn 1,0–1,3 điểm. Công suất 80% cho khác biệt khoảng **2,8–3,6 điểm**, sát mốc 3 điểm. Muốn kết luận "tương đương" thì hiệu quan sát phải trong khoảng ±0,4 đến ±1 điểm.
- **Dấu của hiệu không đoán trước được.** Chuẩn hóa bù cho người có điểm lệch cao, nhưng cũng che lỗi của người sai nhiều.
- **Mốc số âm sai tối thiểu đổi cả ước lượng**, vì mốc cao chỉ giữ người yếu. Phải khóa trước. Chọn 3 để giữ nhiều người học hơn; mốc 5 là độ nhạy.

Với tập ít người hơn (20% lỗi, không tương quan):

| Số người | Lệch 0,2 | 0,3 | 0,45 |
|---|---|---|---|
| 14 | 6% | 28% | 50% |
| 24 | 8% | 28% | 57% |
| 45 | 10% | 48% | 76% |
| 70 | 16% | 56% | 88% |

### RQ3

Tính chính xác. Hiệu chuẩn 125 người, lời hứa 80%, một phía. Mỗi ô: mức 5% / mức 1,25% (bước đầu của Holm qua 4 phép).

| Người đích | Thật ra bảo vệ 70% | 60% | 50% | 40% |
|---|---|---|---|---|
| 10 (D2) | 15 / 5% | 37 / 17% | 62 / 38% | 83 / 63% |
| 20 (D1, L2-ARCTIC) | 23 / 5% | 58 / 24% | 87 / 59% | 98 / 87% |
| 43 (D1, EpaDB sau sàn 100 âm đúng) | 29 / 12% | 80 / 58% | 98 / 94% | 100 / 100% |

RQ3 chỉ phát hiện được **thất bại lớn**. Với 10 người, "không có ý nghĩa" không có nghĩa là lời hứa giữ được.

### RQ4

20 người, bác lời hứa khi có **ít nhất 8 người vượt mức** (p = 0,042). Bản giai đoạn 1 dùng nhị thức thường và ghi p = 0,032; cách đó sai vì 20 người dùng chung một ngưỡng.

## 5. Phương sai từ dữ liệu thăm dò

Hiệu "chuẩn hóa − thô", trung bình ba seed, sai số chuẩn dùng chung mẫu người giữa các seed như trong kế hoạch:

| Corpus | Người | Hiệu (năm cấu hình) | Sai số chuẩn | Người cần để có công suất 80% cho 3 điểm |
|---|---|---|---|---|
| L2-ARCTIC | 14 | −3,2 đến −1,0 điểm | 1,9 – 2,7 | 46 – 90 |
| EpaDB | 20 | −2,0 đến +0,9 điểm | 2,7 – 4,6 | 129 – 362 |

**Kết luận:** L2-ARCTIC (24 người) và EpaDB (50 người) **không đủ** cho RQ2, kể cả khi dùng hết. Đây là lý do RQ2 đặt trên speechocean762.

**Chưa biết:** sai số chuẩn thật trên speechocean762. Tôi cố ý không tính, vì phải nhìn vào điểm số của endpoint trước khi khóa. Việc đếm nhãn ở trên không dùng điểm số nào.

## 6. Số nhãn để đo độ đồng thuận

Khoảng 95% của Cohen's kappa, tỷ lệ lỗi 20%, hệ số thiết kế 2:

| Kappa | ±0,05 | ±0,10 |
|---|---|---|
| 0,5 | 4.034 âm | 1.009 âm |
| 0,7 | 2.605 âm | 652 âm |
