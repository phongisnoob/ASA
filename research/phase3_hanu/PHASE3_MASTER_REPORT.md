# Giai đoạn 3: có nên xây nhãn chuẩn từ HANU không?

Ngày 2026-12-31. Lead (AI) tổng hợp từ sáu luồng AI làm việc riêng. **Không phải phản biện của con người.**

## 1. Câu trả lời

**Chưa. Quyết định là [NO-GO](GO_NO_GO_DECISION.md).**

Quy trình gán nhãn thiết kế được, và 20 người đủ để đo độ đồng thuận chung. Nhưng ba điều đang chặn:

1. **Giấy tờ.** Có lời khẳng định đồng thuận trong README, chưa có văn bản.
2. **Khoa học.** Với hai người gán, kết luận chỉ đúng cho hai người đó. Ở âm cuối, chỗ đáng quan tâm nhất, 10 câu là quá ít.
3. **Tính mới.** Người Việt nói tiếng Anh đã có dữ liệu gán nhãn từ 2017. Phần còn lại là lặp lại.

## 2. Phát hiện chính

| Phát hiện | Loại bằng chứng | Nguồn |
|---|---|---|
| 158 người, 1.344 bản thu, 1.313 bản dùng được, 21,06 giờ, 0 nhãn của người | Tính lại | [D](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md) |
| Chênh 1.340 và 1.344 là do 4 bản bị cờ chất lượng | Tính lại | [D](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md) |
| Cả 158 người đều đã được ít nhất một mô hình chấm | Tính lại, tài liệu repo | [D](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md) |
| README gốc có ghi đồng thuận và điều kiện sử dụng | Đọc trực tiếp; nội dung chưa kiểm chứng | [D](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md) |
| V.E Corpus 2017: 31 người Việt, 1.550 câu, hai người gán | Chỉ đọc tóm tắt | [A](LITERATURE_AND_NOVELTY_AUDIT.md) |
| Kappa đúng/sai giữa người với người thường 0,3–0,6 | Đã công bố, một phần tính lại | [A](LITERATURE_AND_NOVELTY_AUDIT.md) |
| Kappa ±0,03 cho mọi âm; dao động khoảng ±0,11 nếu coi người gán là ngẫu nhiên | Mô phỏng với giả định | [C](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md) |
| 10 câu có khoảng 65 phụ âm cuối, 23 âm tắc cuối | Tính trên L2-ARCTIC, không phải HANU | [C, mục 5.6](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md) |
| speechocean762 bản mới có âm thực đọc; ít nhất ba bài đã dùng để chẩn đoán | Đọc trực tiếp | [Audit](SPEECHOCEAN762_REALIZED_PHONE_AUDIT.md) |

## 3. Những gì vẫn dùng được

- [Protocol V2](ANNOTATION_PROTOCOL_V2.md) và [quy trình, lược đồ](ANNOTATION_WORKFLOW_AND_SCHEMA.md): dùng lại được cho nhóm mới hoặc dữ liệu công khai. Chưa được duyệt.
- [Thiết kế thống kê](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md) kèm script chạy lại được.
- [Checklist giấy tờ](ETHICS_CONSENT_AND_DATA_GOVERNANCE.md) và 11 câu hỏi cho trường.

Hai bản hướng dẫn cũ ([v1](../../docs/paper1_annotation_guide.md), [đề xuất trước](../protocol/ANNOTATION_PROTOCOL.md)) **không nên dùng để gán**: chúng làm nhãn nghiêng về "đúng". File cũ được giữ nguyên.

## 4. Phản biện đã thay đổi điều gì

Lead ban đầu nghiêng về CONDITIONAL GO với hướng "độ tin cậy ở phụ âm cuối". [Luồng F](ADVERSARIAL_REVIEW.md) nêu chín phê bình; lead chấp nhận cả chín (một phê bình chấp nhận phần chính), và kiểm tra lại phê bình nặng nhất bằng nhãn công khai. Kết quả là đổi sang NO-GO.

**Chưa thống nhất:** F đề xuất tách nghiên cứu nhỏ trên dữ liệu công khai thành đề xuất riêng. Lead đồng ý tách, nhưng chưa khẳng định nó đáng làm.

## 5. Chưa biết

- Hồ sơ thật của HANU; tuổi người nói; ai là bên kiểm soát dữ liệu.
- Toàn văn V.E Corpus và Luong 2026.
- Thời gian gán thật và độ đồng thuận trên HANU.
- Số phụ âm cuối trong 10 câu của HANU. Phải do người có quyền đếm.
- Độ lệch giữa các người gán. Con số trong mô phỏng là giả định.

## 6. Không được viết

"Đầu tiên"; "nhãn đúng" chỉ vì hai người đồng ý; "chưa từng thấy" cho 20 người test; "người Việt nói chung"; "đã có đồng thuận" khi chưa thấy mẫu đơn; ±0,03 cho phụ âm cuối. Danh sách đầy đủ: [phản biện, mục 6](ADVERSARIAL_REVIEW.md).
