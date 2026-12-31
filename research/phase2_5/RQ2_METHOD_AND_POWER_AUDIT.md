# Kiểm tra RQ2: phương pháp, công bằng, công suất

RQ2 so điểm thô với điểm trừ trung vị của từng người học. Reviewer D viết mô phỏng riêng với **số nhãn thật** của 250 người và hình dạng điểm lấy từ 16 người L2-ARCTIC/EpaDB đã xem trước. Không ai đọc điểm của detector trên speechocean762. Mọi hiệu ứng dưới đây là **mô phỏng**.

**Kết luận: không dùng RQ2 làm endpoint chính.** Lỗi nặng nhất không phải công suất mà là đại lượng được ước lượng.

## 1. Kết luận đổi theo cách lấy trung bình

Cùng một dữ liệu mô phỏng, độ lệch người nói 0,1:

| Tính recall trên | Số người | Hiệu "chuẩn hóa − thô" | Sai số chuẩn |
|---|---|---|---|
| Người có từ 1 lỗi | 228 | +0,2 điểm | 0,53 |
| Người có từ 3 lỗi (**kế hoạch cũ**) | 175 | −0,4 | 0,49 |
| Người có từ 5 lỗi | 118 | −1,3 | 0,51 |
| Mỗi *lỗi* nặng như nhau | – | **−4,3** | 0,79 |

56 người có từ 14 lỗi giữ 82% số lỗi nhưng chỉ chiếm 32% trọng số. Kế hoạch cũ rất có thể kết luận **"tương đương"** và che mất việc nhóm yếu nhất bị thiệt khoảng 3,4 điểm. Mốc 3 lỗi cũng bỏ 75 người, đúng nhóm được lợi nhất.

## 2. Trừ trung vị thực sự làm gì

- **Chỉ sửa được lệch cộng.** Trên 16 người đã xem, lệch này chỉ khoảng 0,11–0,12 độ lệch chuẩn. Mô phỏng cũ của tôi giả định 0,2–0,3.
- **Xóa một phần trình độ.** Trung vị mọi âm tương quan hạng 0,78–0,81 với tỷ lệ lỗi. Với cùng ngưỡng, recall giảm từ 25% còn khoảng 15% ở người sai 45%.
- **Chuyển lợi ích từ người yếu sang người giỏi:** người có 3–4 lỗi được thêm 1,5–3,5 điểm, người có từ 14 lỗi mất khoảng 3,4.
- **Không sửa được khác biệt về độ rộng phân bố.**
- **Cần cả bản thu.** Dùng một câu làm mốc thì kém điểm thô 2,8 điểm. Không dùng được để chấm tức thời từng câu.
- Có thể cho điểm lỗi thấp **sai lệch** ở người phát âm kém có hệ thống.

Dùng phân vị dưới làm mốc hợp lý hơn về nguyên tắc, nhưng không cách nào luôn thắng. Chọn cách theo kết quả là chọn lọc sau khi xem dữ liệu.

## 3. Công bằng

Giống nhau: người, audio, checkpoint, cách ghép âm, nhãn, quy tắc, mẫu số, người hiệu chuẩn. **Không giống:** trừ trung vị còn dùng toàn bộ bản thu không nhãn của người được chấm. "Cùng quy tắc bảo vệ" cũng không có nghĩa là cùng mức bảo vệ đạt được; phải báo cả hai.

| Phương pháp | Dữ liệu của người mới | Nhãn từ người khác | Chế độ | Giữ? |
|---|---|---|---|---|
| Ngưỡng gộp | Không | Có | Tức thời | **Giữ** |
| Quy tắc theo người nói | Không | Có | Tức thời | **Giữ** |
| Chỉ lời câu | Không | Có, thêm bảng | Tức thời | **Giữ**, để kiểm tra hợp lý |
| Trừ trung vị | Bản thu không nhãn, trọn bài | Có | Sau khi đọc xong | Giữ, **phụ** |
| Chuẩn hóa kiểu L01 | Bản thu không nhãn | Có | Sau khi đọc xong | Chỉ kèm trừ trung vị |
| Ngưỡng theo âm | Không | Có, thêm bảng | Tức thời | Nhiều nhất một dòng |
| Conformal độ tin cao | Không | Có | Tức thời | Chỉ là một điểm trên đường chi phí |
| Theo nhóm | Biết nhóm | Có | Tức thời | **Bỏ** |
| Từ chối trả lời, audio + lời câu | Không | Có, thêm bảng | Tức thời | **Bỏ**, không trả lời câu hỏi nào |
| 4 câu có nhãn | **Có nhãn** | Có | Sau khi gán nhãn | **Bỏ** |

## 4. Mốc 3 điểm phần trăm

**Không tìm thấy cơ sở trong tài liệu.** Gọi đúng tên: mốc thăm dò chốt trước.

- 3 điểm tương ứng khoảng **134 lỗi** trên 4.462 lỗi của 175 người, tức 0,24 lỗi cho một người học trung vị.
- Ở mức báo oan 5%, recall dự kiến khoảng 25%. Khi đó khoảng 1.150 báo đúng và 3.180 báo oan: **73% số lần báo lỗi là oan**.
- So với con số 73% đó, thay đổi 3 điểm recall gần như không đổi trải nghiệm của người học.

## 5. Công suất

| Câu hỏi | Trả lời |
|---|---|
| Phát hiện được khác biệt 3 điểm (recall trung bình theo người)? | **Có**, chừng nào sai số chuẩn dưới 1,07 điểm (0,97 với Holm) |
| Phát hiện được khác biệt *dự kiến* (dưới 1 điểm)? | **Không**: công suất 5–16% khi độ lệch người nói 0,1–0,3 |
| Đạt loại "đáng kể" của bảng kết luận cũ? | **Không**: cần khác biệt thật 4,4–5,6 điểm |
| Khác biệt nhỏ nhất phát hiện được (80%) | 1,4 điểm (lệch 0,1) đến 2,6 điểm (lệch 0,45) |

Bản giai đoạn 2 ghi sai số chuẩn 1,0–1,3 và khác biệt nhỏ nhất 2,8–3,6. Con số đó dùng một seed và lệch người nói lớn hơn. Cả hai đều là giả định; sai số chuẩn thật chưa ai biết.

## 6. RQ1 có thay được không?

Ước lượng tốt (khoảng 95% chừng ±1,0–1,5 điểm) nhưng **dấu đã biết trước**, và phần lớn độ lớn là nhiễu của bản thu ngắn. Xem [STATISTICAL_AUDIT.md](STATISTICAL_AUDIT.md). Chỉ có nghĩa khi tách riêng phần do người học khác nhau.
