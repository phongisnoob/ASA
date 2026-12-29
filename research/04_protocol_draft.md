# 04. Protocol (bản nháp, CHƯA KHÓA)

Các biên số dưới đây là đề xuất. Chỉ có hiệu lực khi được khóa bằng một commit riêng trước khi mở nhãn HANU-Test.

## 1. Dữ liệu

| Vai trò | Dữ liệu |
|---|---|
| Train mô hình | L2-ARCTIC và EpaDB phần train, không có người Việt |
| Fit ngưỡng, xác suất và bảng lời câu | 5 người L2-ARCTIC (EBVS, HKK, NCC, RRBI, SKA) và 10 người EpaDB dev. **Không dùng PNV** (người Việt) và không dùng người đã train mô hình |
| Thăm dò | eval_600, GMU, L2-ARCTIC 6 người, EpaDB test (đều đã xem) |
| Tùy chọn: sửa ngưỡng bằng người Việt | HANU-Cal, khi có nhãn |
| **Xác nhận, mở một lần** | HANU-Test: 20 người P1S01–P1S20, 2 bài mỗi người |

Báo riêng hai bài: một bài có câu trùng L2-ARCTIC, bài còn lại là đoạn văn không trùng.

## 2. Estimand và endpoint

Estimand: trung bình trên người nói của giá trị trong từng người, lấy trung bình qua seed train, trên bộ văn bản cố định.

**Chính (Holm, 2 phép thử, mức 5%):**

1. **RQ1, hiệu AUGRC ghép cặp.** Quyết định đúng/sai cố định từ hệ chính ở OP1; chỉ thay điểm tin cậy: khoảng cách tới ngưỡng so với xác suất sai suy từ bảng lời câu. Cả hai fit trên cùng người nói ở mục 1. AUGRC thấp hơn là tốt hơn.
2. **RQ2, FRR − 5% có dấu** ở OP2 của hệ chính, một giá trị mỗi người nói. Luôn báo kèm tỷ lệ bắt lỗi. Không dùng trị tuyệt đối, vì nó phạt cả trường hợp an toàn và phình lên theo độ lệch giữa người nói.

**Phụ:** RQ3 trong L2-ARCTIC (hiệu chuẩn cùng L1 so với các L1 khác, 6 L1 × 4 người); hiệu C − L; bảng lời câu fit trên HANU-Cal; AUC cùng âm; Brier, log loss và độ dốc hiệu chuẩn; tỷ lệ bắt lỗi ở độ phủ 80% và 90%.

RQ3 trong L2-ARCTIC phải train lại sao cho không người nói nào được dùng cả để train lẫn hiệu chuẩn.

## 3. Đối chứng bắt buộc

- Lời câu: tần suất lỗi theo âm và theo bộ ba âm.
- Độ tin cậy đơn giản: khoảng cách tới ngưỡng.
- Hiệu chuẩn: cùng một mô hình với hai bộ hiệu chuẩn. Không so hai mô hình khác nhau.
- RQ4: L (chỉ nhãn thật), C-perm (xáo nhãn giả trong từng loại âm), C-nonVN (audio L2 không phải người Việt, cùng thời lượng), B-matched (cùng số nhãn, tỷ lệ lỗi và tập câu như C).

## 4. Xử lý `uncertain` và xác suất

- FRR chính tính kiểu forced: `uncertain` là chấp nhận. Luôn báo độ phủ; chỉ so chỉ số selective ở cùng độ phủ.
- Tách nguyên nhân `uncertain`: thiếu hiệu chuẩn, sát ngưỡng, mâu thuẫn CTC, không rõ loại lỗi.
- Dùng một bộ hiệu chuẩn luôn cho xác suất (Platt), không dùng `auto`. ECE chỉ để mô tả.

## 5. Thống kê

- Chính: khoảng t trên giá trị từng người nói, cộng thành phần phương sai của seed; kiểm tra lại bằng phép đổi dấu chính xác. Bootstrap theo người nói phủ thiếu khi có ít người (mô phỏng: khoảng 81% với 4 người, 92–93% với 20).
- Độ nhạy: bootstrap chéo người nói × câu; mô hình hỗn hợp với hiệu ứng ngẫu nhiên của người nói, câu, loại âm.
- Ít nhất 5 seed, train lại cả teacher theo seed.

| Phép thử | Kết luận | Điều kiện đề xuất, xét theo thứ tự |
|---|---|---|
| RQ1 | Audio chọn tốt hơn lời câu | p Holm < 0,05 và hiệu AUGRC < 0 |
| | Còn lại | "Chưa kết luận được" hoặc, nếu p Holm < 0,05 và hiệu > 0, "kém hơn" |
| RQ2 | Giữ được trong biên | Cận trên một phía 95% của FRR ≤ 6,5% |
| | Vượt mục tiêu | Không thỏa dòng trên và p Holm < 0,05 cho FRR > 5% |
| | Còn lại | "Chưa kết luận được" |
| RQ4 (phụ, họ Holm riêng) | C hơn L ở mức có ích | p Holm < 0,05 và hiệu AUC ≥ 0,005 |
| | Tương đương | Khoảng 90% nằm trong ±0,005 |

**Công suất** ([script](analysis/design_simulation.py), [kết quả](analysis/design_simulation.json); hiệu ứng Gauss và các độ lệch chuẩn là giả định): 20 người × 2 bài với 5 seed có công suất 0,78–0,93 cho hiệu AUC 0,005 và 0,37–0,54 cho 0,003. Nửa khoảng tin cậy của FRR là khoảng 1,0 điểm nếu độ lệch chuẩn giữa người nói là 0,02, và 2,4 điểm nếu là 0,05. Cấu hình C trên GMU có độ lệch khoảng 0,05, nên RQ2 có thể không kết luận được. Công suất cho RQ1 **chưa tính** và phải có trước khi khóa.

## 6. Gán nhãn: sửa trước khi bắt đầu

| Vấn đề trong `docs/paper1_annotation_guide.md` | Đề xuất |
|---|---|
| Người gán nhãn thấy sẵn âm canonical, dễ thiên về "đúng" | Một phần ngẫu nhiên gán mù, báo chênh lệch |
| Câu có `*`/`err` bị bỏ cả câu | Chỉ che âm đó, báo tỷ lệ che |
| Không phân biệt "đã nghe, không lỗi" và "chưa nghe" | Đánh dấu đã duyệt từng từ; ghi giờ bắt đầu và kết thúc; loại file làm nhanh hơn thời lượng audio |
| Âm tắc cuối không nhả hơi tính là đúng | Thêm nhãn riêng, chấm theo cả hai cách |
| Chỉ 4 người nói có hai lượt gán | Ít nhất 12 người, tốt nhất cả 20 |

Có nhãn trên cả hai lượt thì mới làm được RQ5.

Thử hướng dẫn mới chỉ trên người của HANU-Train hoặc HANU-Cal, không dùng P1S01–P1S20.

## 7. Trình tự khóa

1. Một commit khóa: hệ chính, checkpoint, bộ hiệu chuẩn, ngưỡng, bảng lời câu, code, SHA-256, quy tắc che nhãn không chắc và cách chấm âm tắc không nhả hơi.
2. Ghi rõ tỷ lệ báo lỗi không nhãn trên HANU-Test đã được xem và công bố trước đó. Không chọn hệ chính dựa trên các tỷ lệ này.
3. Mở nhãn một lần, chạy một lần. Mọi phân tích thêm ghi là hậu nghiệm.
