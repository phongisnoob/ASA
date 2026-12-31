# Kiểm tra thống kê

Reviewer B viết lại toàn bộ phương pháp từ mô tả bằng lời, trước khi xem code của repo. Lead tính lại các con số quyết định bằng [audit_checks.py](../analysis/audit_checks.py) và [identical_learners.py](../analysis/identical_learners.py). Chỉ có mô phỏng và phép tính chính xác, **không có kết quả thực nghiệm**.

**Kết luận: code đúng, nhưng các đại lượng nó ước lượng không trả lời được câu hỏi của bài.**

## 1. Lỗi, xếp theo mức nặng

| | Lỗi | Bằng chứng | Nguồn |
|---|---|---|---|
| 1 | **Phần lớn "cái giá" là nhiễu của bản thu ngắn** | Người học *giống hệt nhau*, 344 âm đúng mỗi người: 46% vẫn vượt 5%, và quy tắc vẫn tốn 2,5–3,2 điểm recall | Lead, tính chính xác; reviewer D, mô phỏng riêng |
| 2 | **RQ2 đổi dấu theo cách lấy trung bình** | Từ +0,2 đến −4,3 điểm trên cùng dữ liệu | Reviewer D |
| 3 | **RQ3 không có đường tới bằng chứng tích cực** | Với 10 người đích, lời hứa chỉ giữ cho 60% người vẫn "qua" 63% số lần | B; lead tính lại khớp |
| 4 | **Công suất và "tương đương" bị nói quá** | Mục 4 | B; lead tính lại khớp |
| 5 | **Hai detector ra cùng loại kết luận không phải bằng chứng** | Hiệu ứng thật giống nhau vẫn ra khác loại 25–42% số lần | B |
| 6 | **Điểm trùng nhau có thể làm hỏng khoảng tin cậy** | Trường hợp xấu nhất chỉ chứa giá trị thật 82,5% số lần | B |
| 7 | **"80%" chỉ là trung bình** | Một ngưỡng đã khóa thực sự bảo vệ từ 80% dân số chỉ với xác suất khoảng 53% | B; lead tính lại khớp |
| 8 | **Khoảng tin cậy chỉ cho ba checkpoint** | Nếu các lần train dao động 2 điểm, còn chứa 84% | B |
| 9 | Điểm trống (NaN) lặng lẽ nằm lại trong mẫu số | Đã sửa: code báo lỗi, có test | B |

Lỗi 1 là lỗi nặng nhất và giai đoạn 2 **đã bỏ sót**.

## 2. Vì sao người học giống nhau vẫn "tốn" recall

Mỗi người chỉ có khoảng 344 âm đúng. Dù xác suất báo oan thật của ai cũng là 5%, tỷ lệ *đếm được* vẫn dao động quanh 5%. Muốn 80% số người đếm được dưới 5% thì phải hạ xác suất thật xuống 4,2%, tức là siết ngưỡng.

| Âm đúng mỗi người | Recall mất dù người học giống hệt nhau |
|---|---|
| 100 | 3,3–4,3 điểm |
| 344 (gần với speechocean762) | 2,5–3,2 |
| 1.000 | 1,5–1,9 |
| 3.440 | 0,9–1,1 |

Khoảng giá trị ứng với AUC 0,74–0,83. Trong mô phỏng có độ lệch người nói nhỏ, phần nhiễu chiếm khoảng **ba phần tư** tổng chi phí. Tỷ lệ thật trên dữ liệu thật chưa biết.

**Hệ quả cho giai đoạn 1:** câu "chỉ 50–64% người học trong mức" không phải bằng chứng rằng người học khác nhau. Giai đoạn 1 có ghi điều này là hiển nhiên về số học, nhưng chưa trừ nó khỏi cái giá.

## 3. Các câu hỏi về giả định

| Câu hỏi | Trả lời |
|---|---|
| Đơn vị hoán đổi được là gì? | Người nói, tính trên **toàn bộ bản ghi kể cả số âm** |
| Bảo đảm loại nào? | Trung bình (marginal). Không phải PAC, không theo điều kiện, không theo nhóm |
| Muốn PAC 95% thì sao? | Đổi hạng: 108/125 hoặc 211/250 |
| Leave-one-out có kiểm tra được lời hứa không? | Không. Kết quả cố định do cách tính |
| Bỏ mọi bản sao của người đang chấm trong bootstrap có đúng không? | Đúng, nhưng gần như không đổi kết quả với 250 người |
| Beta-binomial có đúng không? | Đúng, kể cả cách đánh chỉ số |
| Giữ nguyên ngưỡng khi bootstrap được không? | Không. Mức sai 6–12% |

## 4. RQ2: công suất và các loại kết luận

Tính cho một detector, khoảng 95%, bước đầu của Holm:

| Sai số chuẩn | Phát hiện được khi thật là 3 điểm | "Đáng kể" khi thật là 3 điểm | "Tương đương" khi thật bằng 0 |
|---|---|---|---|
| 1,0 | 77% | 2% | 70% |
| 1,3 | 52% | 2% | 26% |
| 1,6 | 35% | 2% | 0% |

- Sai số chuẩn thật **chưa ai biết**. Reviewer B được 1,6–1,9 (lệch người nói 0,5), reviewer D được 0,5–0,9 (lệch 0,1–0,3, gộp ba seed).
- "Đáng kể" cần hiệu ứng thật khoảng 6 điểm mới có công suất 80%.
- Kết quả dễ gặp nhất là "chưa kết luận được", hoặc "tương đương" nhưng che khác biệt giữa các nhóm.

## 5. RQ3: cần bao nhiêu người

| Muốn chứng minh tỷ lệ bảo vệ | Thật là 80% | Thật là 85% | Thật là 90% |
|---|---|---|---|
| ≥ 70% | 130 người | 57 | 33 |
| ≥ 80% | Không thể | 398 | 94 |

Hiện có 20 người (D1) và 10 người (D2). Ngay cả khi lời hứa chuyển sang hoàn hảo, khả năng chứng minh được "≥ 70%" chỉ là 12–23%.

## 6. Phần đứng vững

- Bootstrap có đặt lại ngưỡng: mức sai 3,4–4,9% và độ chứa 94,9–96,7% ở mọi tình huống, trừ khi điểm trùng nhau nhiều.
- Hai bản code độc lập khớp tới sai số làm tròn.
- Bootstrap nửa mẫu cho kết quả tương đương. Jackknife theo nhóm cho sai số chuẩn lớn hơn 5–40%.

**Giới hạn:** điểm số mô phỏng do reviewer giả định. Ảnh hưởng chung của văn bản và người chấm không được mô phỏng.
