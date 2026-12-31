# Rủi ro của protocol

> **Trạng thái 2026-12-31: NO-GO.** Không khóa và không chạy theo tài liệu này. Nó được sửa cho đúng để lưu lại và để dùng lại từng phần. Lý do: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).

## 0. Rủi ro đã thành sự thật

| Rủi ro | Bằng chứng |
|---|---|
| **Cái giá đo được phần lớn là nhiễu** | Người học giống hệt nhau vẫn "tốn" 2,5–3,2 điểm recall |
| **Kết luận RQ2 đổi theo cách lấy trung bình** | +0,2 đến −4,3 điểm trên cùng dữ liệu mô phỏng |
| **RQ3 không thể cho bằng chứng tích cực** | Cần ít nhất 94 người đích; có 20 và 10 |
| ~~Nhãn quyết định ai vượt mức~~ | Rút lại, xem [H6](../h6/H6_GO_NO_GO.md) |
| **Chỉ còn một corpus** | EpaDB không hợp lệ, L2-ARCTIC khác khái niệm |

## 1. Phải xong trước khi khóa

| # | Việc | Ai | Nếu không xong |
|---|---|---|---|
| 1 | Đọc toàn văn B16 và N10 (đã đọc abstract) | Người có quyền truy cập Springer | Không được viết câu nào về "chưa ai làm" |
| 2 | ~~Quyết định có chấp nhận hướng đã thu hẹp~~ | Người phụ trách | **Đã duyệt** 2026-12-29 |
| 3 | Lấy nhãn chính thức từng âm của EpaDB và hỏi giấy phép | Nhóm | **Đã bỏ EpaDB** |
| 4 | Thống nhất quy tắc `*`/`err` của L2-ARCTIC bằng code | Giai đoạn 3 | Không chạy RQ3 |
| 5 | Chia ranh giới với các bài khác của nhóm | Người phụ trách | Rủi ro trùng nội dung |
| 6 | Hồ sơ đồng thuận và quyền công bố HANU | Người phụ trách | Bỏ RQ4, tên và tóm tắt không nhắc người Việt |

## 2. Rủi ro khoa học

| Rủi ro | Mức | Bằng chứng | Xử lý |
|---|---|---|---|
| **Tính mới còn mỏng** | Cao | Đo từng người: N01, N12. Quy tắc: S01. Ngưỡng riêng: A01, N03. Cái giá: N11, N14 | Chỉ nhận phần thực nghiệm. Không đặt tên phương pháp |
| **Kết quả chính dựa vào một corpus** | Cao | Bỏ speechocean762 còn 20 người cho cả hai detector | Giới hạn kết luận: người Quan Thoại, gần nửa là trẻ em, câu ngắn; recall chỉ đại diện 175 người có từ 3 âm sai |
| **Nhãn speechocean762 khác loại** | Cao | Chấm theo cảm nhận, bản đang dùng không ghi âm thực đọc; detector học từ nhãn kiểu khác | Nhãn chính: đa số cho 0; bốn phân tích độ nhạy |
| **Detector yếu trên speechocean762** | Vừa | Repo báo AUC của `7c19bf8` là 0,74 (dưới 2) và 0,83 (dưới 1,5) | Điều kiện dừng ở AUC 0,65. Recall có thể rất thấp; báo thẳng |
| **Trừ trung vị che lỗi người yếu** | Vừa | Mô phỏng: recall 28% so với 34% khi tỷ lệ lỗi gấp đôi; hiệu đổi dấu khi điểm người yếu lệch cao hơn | Bắt buộc báo recall theo nhóm ít, vừa, nhiều lỗi |
| **Chênh lệch do người chấm** | Vừa | N08: FPR 8,38% giữa hai lần gán L2-ARCTIC | Viết "so với nhãn"; độ nhạy theo từng cột điểm |
| **RQ2 không trả lời được hiệu ứng dự kiến** | Cao | Hiệu dự kiến dưới 1 điểm, công suất 5–16% | Hạ xuống phụ, chỉ ước lượng |
| **RQ3 thiếu công suất** | Cao với D2 | 10 người đích: công suất 38–62% ngay cả khi chỉ bảo vệ được 50% | Kết quả không có ý nghĩa phải viết là "chưa kết luận được" |
| **Không tách được nguyên nhân ở RQ3** | Cao | L1, thiết bị, văn bản, nhãn đổi cùng lúc | Chỉ tách được độ dài bản thu |
| **Dữ liệu đã dùng trước** | Vừa | AUC và FPR gộp của phần test đã được báo; nhãn theo cột đã được xem | Gọi là "đăng ký trước trên dữ liệu đã dùng" |
| **Hai encoder giống nhau** | Vừa | Cùng wav2vec 2.0 large | Không nói "độc lập với kiến trúc" |

## 3. Rủi ro khi viết

| Câu **không** được viết | Vì sao | Viết thay |
|---|---|---|
| "Bảo đảm cho mọi người học" | Chỉ là bảo đảm trung bình | "Với một người học mới, xác suất vượt mức không quá 20%, trung bình qua các lần hiệu chuẩn" |
| "Chúng tôi bảo vệ được 80% người học" khi dùng leave-one-out | Đúng do cách tính | Báo số trên người nói của corpus khác |
| "Giảm báo oan so với ngưỡng gộp" | Ngưỡng chặt hơn thì luôn vậy | Báo recall ở cùng quy tắc |
| "Đầu tiên" | N01, N03, A01, S01 | "Chúng tôi không tìm thấy…", kèm phạm vi tìm |
| "Lời hứa đúng với người Việt" | Chỉ 4 + 11 người, nhãn khác loại | Mô tả, không kiểm định |

## 4. Khi nào nên bỏ hướng này

**Đã bỏ ngày 2026-12-31.** Lý do và hướng thay thế: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).
