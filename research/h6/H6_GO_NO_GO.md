# Kiểm tra H6: NO-GO

Ngày 2026-12-31. Quyết định của lead; người phụ trách chưa phản hồi. Không train, không chạy suy luận, không mở nhãn HANU-Test.

**H6 hỏi:** giữ nguyên bản thu, detector và ngưỡng, chỉ đổi **nhãn tham chiếu**, thì ai "bị báo oan quá mức" (FPR trên 5%) thay đổi bao nhiêu?

**Trả lời:** ít. Đổi nhãn tham chiếu làm ít người đổi phía hơn cả việc thu âm lại chính họ. H6 không đủ thành một bài.

## 1. Vì sao từng thấy H6 hấp dẫn: tôi đã đọc sai một bảng

Giai đoạn 2.5 viết "nhãn chi phối kết quả: từ 2% đến 96% số người học vượt mức". Trong bảng đó mỗi cột điểm đóng vai **detector**, còn nhãn tham chiếu gần như không đổi (đa số của bốn cột còn lại). Con số ấy đo người báo lỗi khắt khe đến đâu, **không** đo ảnh hưởng của nhãn.

Tách hai thứ ra, trên cùng dữ liệu nhãn công khai. Mỗi ô là tỷ lệ người học vượt mức:

| Người báo lỗi | Tham chiếu: cột 1 | cột 2 | cột 3 | cột 4 | cột 5 |
|---|---|---|---|---|---|
| Cột 1 | – | 10% | 8% | 9% | 14% |
| Cột 2 | 97% | – | 93% | 98% | 98% |
| Cột 3 | 36% | 22% | – | 35% | 35% |
| Cột 4 | 21% | 17% | 18% | – | 22% |
| Cột 5 | 12% | 8% | 6% | 8% | – |

- **Đi ngang (chỉ đổi nhãn tham chiếu):** chênh 5–15 điểm phần trăm.
- **Đi dọc (chỉ đổi người báo lỗi):** chênh 83–90 điểm ở bốn trong năm cột.

## 2. Phép thử quyết định: so với nhiễu của bản thu

"Thu lại" được mô phỏng bằng cách bốc lại các từ của chính người học đó, giữ nguyên độ dài.

| | Tương quan thứ hạng người học | Người đổi phía quanh mức 5% |
|---|---|---|
| **Nhãn thật, cột điểm làm detector** | | |
| Đổi nhãn tham chiếu | 0,92 (thấp nhất 0,81) | 6% |
| Thu lại | 0,81 | 8% |
| **Nhãn thật, điểm detector tổng hợp** (AUC 0,74–0,90) | | |
| Đổi nhãn tham chiếu | 0,93–0,99 | 4–10% |
| Đổi nhãn tham chiếu và đặt lại ngưỡng | – | 4–10% |
| Thu lại | 0,61–0,86 | 15–28% |

Với detector tổng hợp, thu lại làm **2,7–4,2 lần** nhiều người đổi phía hơn đổi nhãn. Detector càng yếu thì nhãn càng ít quan trọng; detector D1 của repo có AUC 0,74–0,83.

**Vì sao đoán trước được:** đổi nhãn chỉ chuyển một phần nhỏ âm ra hoặc vào nhóm "đúng", nên FPR chỉ đổi theo phần nhỏ đó. Riêng việc đổi định nghĩa âm *sai* (dưới 2 hay bằng 0) **không đổi FPR chút nào**, vì định nghĩa âm đúng giữ nguyên.

## 3. Tài liệu: phần còn lại đã có người làm

| Nguồn | Đã làm gì |
|---|---|
| **N17** (đã đọc toàn văn) | Đánh giá cùng một mô hình theo nhãn của từng người gán, mức âm. Kết quả hệ thống khác nhau rõ, nhưng ROC-AUC không giảm mạnh; tác giả cho rằng người gán khác nhau chủ yếu ở **ngưỡng**. Bất đồng giảm khi trẻ lớn hơn: 5,79% → 2,98% |
| **N18** Adebayo và cộng sự 2023 | Giữ nguyên mô hình, lật nhãn tập test, đo độ lệch của chỉ số theo nhóm. Nhóm nhỏ bị ảnh hưởng nhiều hơn |
| **N19** Choi và cộng sự 2026 | Đổi quy ước phiên âm tham chiếu thì WER đổi gần gấp đôi; đề nghị báo cả khoảng |
| **N20** 2026 | Thứ hạng hệ thống không ổn định khi đổi người gán |

N17 **không** báo FPR từng người học, nên điều kiện dừng số 1 không xảy ra. Nhưng phần chưa ai làm chính là phần mà mục 2 cho thấy là nhỏ.

## 4. Kết quả bốn việc đã đặt ra

| | Việc | Kết quả |
|---|---|---|
| 1 | Đọc N17, B16, N10 | N17 xong. B16, N10 vẫn trả phí, nhưng không còn ảnh hưởng tới quyết định này |
| 2 | Mỗi cột điểm có là một người cố định không? | Bài gốc và README không nói. Không cần hỏi tác giả nữa, vì H6 dừng |
| 3 | Tìm tài liệu cho H6 | Không thấy bài trùng hẳn trong 6 truy vấn. Chưa phải tìm kiếm đầy đủ |
| 4 | Endpoint và mô phỏng | **Bác bỏ H6** (mục 2) |

## 5. Giới hạn

- Điểm detector ở mục 2 là **tổng hợp**. Giả định: âm càng nhiều cột cho là chưa đúng thì điểm càng cao. Một detector học riêng theo người chấm khắt khe có thể cho ảnh hưởng lớn hơn, nhưng đó là câu hỏi của N17.
- Một corpus, một L1. Hai lần gán L2-ARCTIC lệch nhau 8,38% (N08), nên ở corpus gán kém nhất quán, ảnh hưởng có thể lớn hơn.
- Bốc lại từ chỉ giữ biến động trong bản thu đã có; thu lại thật có thể biến động nhiều hơn. Điều đó làm H6 yếu thêm.

## 6. Hệ quả cho giai đoạn 2.5

| Câu cũ | Sửa |
|---|---|
| "Ai vượt mức phụ thuộc vào người chấm" là một lý do bác H5 | **Rút lại.** H5 vẫn NO-GO vì bốn lý do còn lại |
| "speechocean762 không ghi âm người học thực đọc" | **Chỉ đúng với bản trên máy.** Bản chính thức hiện nay có trường `mispronunciations` ghi âm thực đọc cho các âm dưới 0,5 điểm ([README của tác giả](https://github.com/jimbozhang/speechocean762#the-mispronunciations-block)). Chưa tải và chưa kiểm tra |

## 7. Hướng tiếp theo

**Không đề xuất thêm hướng nào dựa trên FPR từng người học với dữ liệu hiện có.** H5 và H6 cùng vướng một chỗ: bản thu mỗi người quá ngắn.

| Lựa chọn | Lợi | Cần gì trước |
|---|---|---|
| **Gán nhãn HANU, mỗi câu hai người** | Dữ liệu người Việt mà chưa corpus nào ở đây có; đo được bất đồng giữa người gán | Đồng thuận, đạo đức, quyền công bố; sửa hướng dẫn gán nhãn |
| Dùng trường âm thực đọc của speechocean762 | Mở lại phần chẩn đoán lỗi trên 250 người | Tải bản mới, kiểm tra chất lượng, tìm tài liệu |
| H4 | Đã có dữ liệu | Không khuyến nghị: kết quả dễ đoán |

Khuyến nghị: ưu tiên HANU, vì đây là thứ duy nhất tạo ra bằng chứng mới. Lựa chọn thứ hai rẻ hơn và làm song song được. Cả hai **chưa được kiểm tra tính mới**.

## 8. Chạy lại

```
python research/analysis/reference_effect.py SPEECHOCEAN762_DIR OUT_JSON
```

Kết quả: [reference_effect.json](../analysis/reference_effect.json), seed 20270101. Test: [test_reference_effect.py](../analysis/test_reference_effect.py).
