# Phản biện theo kiểu tạp chí

Tóm lược báo cáo của reviewer E, đã được lead kiểm tra. Điểm số theo nơi đăng là **đánh giá của reviewer**, không phải số đo. Lead có gợi ý hướng "người chấm" trong đề bài, nên việc reviewer ủng hộ hướng đó không phải bằng chứng hoàn toàn độc lập.

**Đề nghị: không khóa H5 như đang viết.**

## Trả lời 12 câu hỏi

| | Câu hỏi | Trả lời |
|---|---|---|
| 1 | Quan trọng? | Có. Người học bị sửa oan là vấn đề thật. Con số 5%/80% thì chưa có cơ sở |
| 2 | Khoảng trống? | Còn, yếu |
| 3 | Khác các phương pháp đã có? | Không khác về phương pháp |
| 4 | Dữ liệu phù hợp? | Một corpus, một L1, gần nửa là trẻ em |
| 5 | Nhãn tương thích? | **Không** giữa speechocean762 và L2-ARCTIC |
| 6 | Giả định hợp lý? | Trong corpus: có. Giữa corpus: không |
| 7 | Endpoint có nghĩa? | Không đủ. Dấu và độ lớn đổi theo cách lấy trung bình |
| 8 | Cỡ mẫu? | Đủ để thấy 3 điểm, nhưng khác biệt dự kiến dưới 1 điểm |
| 9 | Thí nghiệm chuyển corpus có ích? | Không |
| 10 | Kết luận có giới hạn đúng? | Khá, trừ "qua nhiều corpus" và tên bài |
| 11 | Lặp lại được? | Phần lớn; checkpoint chưa công khai |
| 12 | Quyết định? | Xem bảng dưới |

| Kết quả | Tạp chí | Interspeech | SLaTE |
|---|---|---|---|
| Chuẩn hóa giúp | Sửa lớn | Ranh giới | Nhận yếu |
| Chuẩn hóa hại | Sửa lớn là tốt nhất | Ranh giới đến từ chối | Nhận yếu, nếu chỉ rõ việc che lỗi |
| Không kết luận được, hoặc tương đương | Từ chối | Từ chối | Ranh giới |
| Chuyển corpus thất bại | Không cứu được bài | Ranh giới | Nhận yếu |
| Chuyển corpus không có ý nghĩa | Từ chối | Từ chối | Ranh giới |

## Điểm mạnh

- Tự bác bỏ các tuyên bố quá mức và ghi lại rõ ràng.
- Nhận ra phép kiểm định theo cặp người nói bị sai.
- Corpus chính không trùng người nói và văn bản với tập train.

## Ba điểm yếu nặng nhất

1. **Coi nhãn là sự thật**, trong khi nhãn cũng có sai số. (Đính chính: ảnh hưởng lên FPR từng người là nhỏ, xem [H6](../h6/H6_GO_NO_GO.md).)
2. **Ba câu hỏi đều nói được ít.** RQ1 biết trước dấu. RQ2 là phép biến đổi đã biết với khác biệt dự kiến nhỏ. RQ3 không tách được nguyên nhân.
3. **Bằng chứng hẹp và detector yếu.** AUC của D1 là 0,74–0,83. Thiếu một baseline công khai. Ở mức báo oan 5%, khoảng 7 trong 10 lần báo lỗi là oan.

## Mâu thuẫn giữa các tài liệu

| Mâu thuẫn | Xử lý |
|---|---|
| `*` của L2-ARCTIC: chỗ che, chỗ tính là sai | Thống nhất: tính là sai |
| Điều kiện dừng về B16/N10 khác nhau giữa hai file | Thống nhất |
| Ghi đạt "ba dataset" trong khi EpaDB chưa hợp lệ | Sửa thành **không đạt** |
| "Trên nhiều corpus" nhưng chỉ một corpus dùng để kết luận | Sửa |
| "Độ phủ" và "bảo vệ" dùng nhiều nghĩa; FRR/FAR ngược với lĩnh vực khác | Đổi sang FPR/FNR, định nghĩa một lần |

Mọi xử lý nằm trong [PROTOCOL_REVISION_LOG.md](PROTOCOL_REVISION_LOG.md).
