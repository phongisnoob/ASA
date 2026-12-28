# Phase 5: bằng chứng XAI có giúp biết khi nào nên không trả lời?

Mọi số lấy từ `results/xai_faithfulness_v2/phase_5/risk_coverage.json`; bảng đủ ở [phase_5_tables.md](phase_5_tables.md). Ngoặc vuông là khoảng t 95% theo người nói. Kế hoạch: commit `e026b0c`, trước khi chấm. Đặc tả chính sách: commit `443a850`, trước khi mở kết quả; đặc tả được sửa sau [review độc lập](phase_5_agent_review.md). Phân tích ghi *hậu nghiệm* nằm ở `exploratory.json`.

## 1. Trả lời ngắn
- **Không đạt điều kiện "có ích" đã chốt.** Điều kiện là chính sách B (thêm bằng chứng XAI) phải tốt hơn có ý nghĩa so với **cả hai** đối chứng C và C2. Không hệ nào đạt.
- **7c19bf8: chưa kết luận được.** B tốt hơn C2 (p Holm 0,008) nhưng so với C thì p Holm 0,059, và kết quả thay đổi theo cách lập mô hình (mục 3). **DirectMD: không thấy bằng chứng có lợi** so với C2 (−0,0001 [−0,0006; 0,0005], p 0,78).
- **Dù có thật, mức lợi rất nhỏ:** diện tích rủi ro của 7c19bf8 giảm từ 0,0328 xuống 0,0320, tức khoảng 2,5%.
- **Im lặng nhiều thì mất phần lớn cảnh báo đúng.** DirectMD ở mức 80%: báo oan giảm từ 8,0% xuống 0,6–0,8%, nhưng tỉ lệ lỗi được báo giảm từ 73% xuống 22–25%. Ở mức 90%, tỉ lệ này còn 52%.
- **Quyết định: không nối vào M4.**

## 2. Cách làm
EpaDB. Học và đặt ngưỡng trên 10 người dev, đo trên 10 người khác: 5.426 và 5.698 âm với DirectMD, 5.425 và 5.696 với 7c19bf8 (loại 1 và 2 âm không có điểm). Có 340 trên 343 câu dev và 353 trên 355 câu test; 5 câu còn lại không có file căn chỉnh M2. OP1 của DirectMD sai 17,0% trên dev nhưng 11,5% trên test, nên độ phủ thật trên test cao hơn mức đặt. Phán đoán OP1 không đổi; chính sách chỉ được giấu nó. Đặc trưng XAI: điểm dao động thế nào khi thêm nhiễu nhẹ, điểm đổi bao nhiêu khi bỏ âm đích và khi bỏ ngữ cảnh. Không dùng đặc trưng counterfactual vì Phase 2 trượt cổng.

| Chính sách | Biết gì |
|---|---|
| A | luôn trả lời theo cờ OP1 |
| C | khoảng cách tới ngưỡng |
| C2 | như C, trung bình qua 5 bản nhiễu nhẹ |
| B | C + mọi đặc trưng XAI |

**Khác với M4 thật:** M4 còn có câu trả lời "không chắc" khi điểm báo sai nhưng chuỗi âm giải mã lại khớp. Nghiên cứu này tính các âm đó là "được chấp nhận": 456 âm test của 7c19bf8, trong đó 197 âm thật sự sai. Khoảng cách tới ngưỡng của chúng mang dấu âm. M4 còn hai trường hợp "không chắc" khác (điểm báo đúng nhưng chuỗi âm báo sai; điểm nằm trong dải không chắc) mà con số 456 **không** tính. Vì vậy hàng A của 7c19bf8 trả lời nhiều hơn M4 thật.

## 3. Phép thử chính
AUGRC, thấp hơn là tốt hơn; Holm trên 4.

| Hệ | So sánh | Đổi AUGRC | p Holm |
|---|---|---|---|
| DirectMD | B − C | −0,0004 [−0,0007; −0,0000] | 0,070 |
| DirectMD | B − C2 | −0,0001 [−0,0006; 0,0005] | 0,78 |
| 7c19bf8 | B − C | −0,0008 [−0,0014; −0,0002] | 0,059 |
| 7c19bf8 | B − C2 | −0,0006 [−0,0009; −0,0003] | 0,008 |

Mức nền AUGRC của C: 0,0231 (DirectMD) và 0,0328 (7c19bf8).

![Đường rủi ro theo độ phủ](figures/phase_5_risk_coverage.png)

Ba đường gần như trùng nhau. **Ablation:** với 7c19bf8, phần có tín hiệu là tác động khi bỏ vùng (−0,0007 [−0,0011; −0,0003] so với C); độ ổn định dưới nhiễu nhẹ không thêm gì rõ rệt (−0,0002 [−0,0005; 0,0002]). Các so sánh ablation chưa hiệu chỉnh nhiều phép so.

**7c19bf8 phụ thuộc cách lập mô hình (hậu nghiệm, p chưa hiệu chỉnh):**

| Biến thể | B − C | p | B − C2 | p |
|---|---|---|---|---|
| Như kế hoạch, khớp mô hình tới hội tụ | −0,0008 | 0,023 | −0,0006 | 0,002 |
| Mọi chính sách biết âm nào M4 "không chắc" | −0,0009 | 0,010 | −0,0006 | 0,002 |
| Mọi chính sách biết tên âm | −0,0008 | 0,004 | −0,0007 | 0,002 |
| Bỏ các âm M4 "không chắc" | −0,0005 | 0,053 | −0,0002 | 0,072 |

"Không chắc" trong bảng chỉ là 456 âm ở mục 2. Vài biến thể thuận lợi, vài biến thể không. Tôi không chọn biến thể nào thay cho phép thử đã chốt. DirectMD không hơn C2 ở biến thể nào.

**Cách phủ quyết (tìm ra ở lần soát cuối, `veto_timing.json`).** OP1 của 7c19bf8 ở đây dùng cách phủ quyết của v1 (so theo tâm khung), không phải của M4 (cả vùng thu nhận). Tính lại theo M4 trên cả năm bản âm thanh: p Holm của B − C từ 0,059 thành 0,065, B − C2 vẫn 0,008, kết luận giữ nguyên. Nếu chỉ sửa bản sạch, p là 0,047, tức **qua** ngưỡng. Phép thử này nằm sát ngưỡng, thêm một lý do để đọc là "chưa kết luận được".

## 4. Người học nhận được gì
Ngưỡng đặt trên dev cho độ phủ 90% và 80%, rồi đóng băng.

| Hệ, chính sách | Độ phủ test | Sai trong số đã trả lời | Lỗi được báo / mọi lỗi | Báo oan / mọi âm đúng | Cảnh báo / 100 âm |
|---|---|---|---|---|---|
| DirectMD, A | 100% | 11,5% | 73,4% | 8,0% | 20,1 |
| DirectMD, C 90% | 92,0% | 8,0% | 52,2% | 3,0% | 12,1 |
| DirectMD, B 90% | 91,9% | 8,0% | 51,7% | 3,0% | 11,9 |
| DirectMD, C 80% | 84,2% | 6,3% | 21,9% | 0,6% | 4,8 |
| DirectMD, B 80% | 84,1% | 6,0% | 25,4% | 0,8% | 5,5 |
| 7c19bf8, A | 100% | 14,9% | 46,8% | 6,3% | 13,7 |
| 7c19bf8, C 90% | 90,9% | 11,2% | 37,1% | 3,3% | 9,5 |
| 7c19bf8, B 90% | 90,9% | 11,1% | 37,8% | 3,6% | 9,8 |
| 7c19bf8, C 80% | 81,6% | 8,6% | 13,0% | 1,1% | 3,2 |
| 7c19bf8, B 80% | 81,3% | 7,9% | 19,0% | 1,2% | 4,4 |

- **Phần bị giấu chủ yếu là cảnh báo.** Âm bị đánh dấu có rủi ro sai cao hơn âm được chấp nhận, nên hệ im lặng trước hết ở chỗ người học cần nghe nhất. Ở mức 80%, DirectMD trả lời 91% âm đúng nhưng chỉ khoảng một nửa số âm sai.
- **Gần như câu nào cũng có âm bị giấu:** 71–75% số câu ở mức 90%, 93–96% ở mức 80% (hậu nghiệm). Nếu mỗi âm kèm một lời khuyên thu lại, người học sẽ bị nhắc liên tục.
- **Im lặng không cứu được âm bị bỏ:** ở mức 80%, 50–59% số ca bỏ âm vẫn được trả lời, và nhiều ca được báo là không có dấu hiệu sai.
- "Tỉ lệ sai giảm" vì vậy dễ gây hiểu lầm nếu báo một mình.
- Một ngưỡng riêng cho âm bị đánh dấu có thể hợp hơn, nhưng **không thử ở đây**: test đã mở, thử thêm trên cùng dữ liệu sẽ không còn là kiểm chứng.

## 5. Chính sách và phản hồi
[phase_5_decision_policy.md](phase_5_decision_policy.md) định nghĩa thứ tự quyết định, mã chính sách và bốn câu phản hồi cố định. Code tham chiếu có test cho: sai bộ hiệu chuẩn hoặc checkpoint, căn thời gian hỏng, thiếu hoặc hỏng số rủi ro (quay về M4), giữ nguyên "không chắc" của M4, không bao giờ đổi phán đoán, từ cấm trong phản hồi. Đây là đặc tả, **chưa có người học hay giáo viên nào thử**.

## 6. Giới hạn
- Chỉ EpaDB: 10 người dev, 10 người test, lời câu trùng nhau. Không thử trên người Việt vì L2-ARCTIC chỉ có 4 người.
- Test đã được dùng ở các phase trước để mô tả detector.
- Bỏ sai số completeness và độ ổn định attribution của Phase 1 vì quá tốn cho mọi âm. Kết quả không nói gì về hai đặc trưng đó.
- Không báo hiệu chuẩn xác suất: DirectMD chưa có bộ hiệu chuẩn.

## 7. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Đặc trưng XAI đã thử không cải thiện đủ để đạt tiêu chuẩn đặt trước | XAI vô ích cho MDD |
| Ở 7c19bf8 kết quả chưa kết luận được và phụ thuộc cách lập mô hình | XAI cải thiện 7c19bf8 |
| Không trả lời làm giảm báo oan, đổi lại mất nhiều cảnh báo đúng | Chính sách làm hệ chính xác hơn |
