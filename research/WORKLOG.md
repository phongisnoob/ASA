# Worklog

## 2026-12-29: Giai đoạn 1, bản đầu

Prompt khởi động chỉ có quy tắc chung, không nêu nội dung từng giai đoạn. Giai đoạn này được hiểu là audit, tổng quan tài liệu, phạm vi và protocol nháp. Không sửa code mô hình, không train.

- Tạo branch từ `origin/asa-full` (`137aebc`).
- Sáu workstream song song: tài liệu MDD, rubric và chấm điểm, thích nghi miền, dữ liệu, kiến trúc repo, thống kê. Một reviewer độc lập đọc sau khi có bản nháp.
- Lead tự kiểm tra lại: code nhãn giả và loss của nhánh HANU, độ chồng lấn hai cách chia, các hiệu theo người nói (viết script riêng), baseline lời câu, và các bài gần nhất.
- Thay đổi lớn sau phản biện: bỏ "L1 shift" khỏi vị trí luận điểm chính, vì báo cáo ngày 14/12 đã cho thấy hiệu chuẩn cùng L1 ngang với nhiều L1 khác. Hai endpoint chính được định nghĩa lại để không cần nhãn HANU-Cal.

Bốn tài liệu của bản này (`01`–`04`) đã được gộp vào bộ dưới đây và xóa; xem lại ở commit `443c72c`.

## 2026-12-29: Giai đoạn 1, làm lại theo yêu cầu đầy đủ

Yêu cầu chi tiết của giai đoạn 1 đến sau bản đầu. Chỉ thêm tài liệu và script phân tích; không sửa mô hình, không train.

- **Tám subagent:** năm nhóm tài liệu, hai audit code, một reviewer độc lập.
- **Lead tự kiểm tra:** quan hệ branch và CI qua GitHub API; tính lại trùng văn bản LOSO (449/466); đọc các dòng code quyết định của M4; công thức D, D_full trên bài gốc; đọc phần thân DPAC-Net trên trang nhà xuất bản; đọc bốn bài L01–L04; mọi DOI và mã arXiv trong ma trận.
- **Script mới:** `per_learner_feasibility.py`, `selective_feasibility.py`, `shared_task_metrics.py`.

**Hướng đã đổi hai lần, và lý do:**

1. Bản đầu chọn "từ chối trả lời, audio so với lời câu" cộng "hiệu chuẩn sang người Việt".
2. DPAC-Net đã làm phần lớn vế sau. Dữ liệu của ta cũng cho thấy đổi L1 của nhóm hiệu chuẩn gần như không đổi kết quả trên GMU.
3. Cùng dữ liệu đó cho thấy FRR trung bình đạt 5% nhưng khác nhau nhiều giữa người học. Đây thành hướng chính.

**Reviewer độc lập đã làm đổi các kết luận sau:**

- Bản nháp ghi chuẩn hóa theo người học là "không giúp". Điều đó chỉ đúng khi chia trong cùng corpus; trên GMU nó có vẻ có lợi. Đã sửa.
- Nhiễu lấy mẫu trên GMU bị tính thiếu vì mỗi người chỉ có 4 câu. Sau khi sửa, GMU không còn cho thấy chênh lệch vượt nhiễu.
- "Sang corpus khác thì lời hứa hụt" đổi thành "chưa kết luận được".
- 10/15 người hiệu chuẩn đã từng tham gia chọn epoch của mô hình gốc. Đã ghi rõ; phải loại ở giai đoạn 2.
- Điểm khả thi và chi phí của hướng đã chọn hạ từ 4 xuống 3.

## 2026-12-29: chốt hướng

Người phụ trách đồng ý hướng H5, kiểm soát báo oan cho từng người học. Chưa bắt đầu giai đoạn 2.

## 2026-12-29: Giai đoạn 2, thử bác bỏ và viết protocol

Không train, không đổi checkpoint, không mở dữ liệu hay nhãn HANU-Test.

- **Subagent:** ba luồng (tính mới, thống kê, corpus). Phản biện độc lập làm sau, ở mục dưới.
- **Lead tự kiểm tra:** hai bảng của N01; đoạn ngưỡng của N03; Algorithm 2 và Theorem 2 của S01; đoạn gán lại nhãn của N08; tương quan loại trừ của EpaDB; checkpoint của D2 có trên máy.
- **Chưa làm được:** đọc B16 và N10. Springer trả lỗi 503 cho curl, công cụ đọc web và trình duyệt.

**Điều đã đổi:**

1. "Đo FRR từng người" và "quy tắc theo người nói" không còn là đóng góp.
2. Kiểm định đổi dấu theo cặp người nói bị loại: mô phỏng cho mức sai tới 27% thay vì 5%.
3. RQ2 chuyển sang speechocean762, vì L2-ARCTIC và EpaDB không đủ người.
4. Bảo vệ đo bằng leave-one-out trong một corpus luôn đúng do cách tính. Không dùng làm bằng chứng.
5. Phải cho người hiệu chuẩn và người đích có bản thu dài như nhau.

**Script mới:** `learner_rules.py`, `protocol_simulation.py`, `pilot_variance.py`, `test_learner_rules.py`. Seed 20261229.

## 2026-12-29: Giai đoạn 2, phản biện độc lập và sửa protocol

Người phụ trách duyệt H5 bản thu hẹp. Hai reviewer độc lập (thống kê; dữ liệu và tính mới) soát protocol. Lead đếm lại nhãn và viết lại code trước khi sửa.

| Lỗi tìm thấy | Đã sửa |
|---|---|
| 30% âm "sai" của speechocean762 được đa số chuyên gia cho là đúng | Nhãn chính theo đa số |
| Chưa định nghĩa điểm số và trung vị | Định nghĩa duy nhất ở mục 1 của kế hoạch thống kê |
| Bảng kết luận chồng nhau | Quy tắc hai bước, mỗi detector đúng một loại |
| Phép ghép ba seed và khoảng tin cậy chưa có code | Có code và test |
| Công suất RQ2 96–100% là quá lạc quan | Mô phỏng lại với số lỗi thật; chỉ vừa đủ cho 3 điểm |
| Cắt độ dài sai chiều cho L2-ARCTIC | Cắt phía dài hơn |
| Số đếm chưa trừ âm không ghép được với M2 | Đếm lại bằng đúng hàm ghép của repo |
| Nhiều chỗ mơ hồ trong quy trình gán nhãn | Sửa từng chỗ |

**Kiểm tra bổ sung:** test chung của repo 420 đạt, 2 bỏ qua, 2 xfail; `tools/tests` 12 đạt; CI của commit `3488bbb` đạt 11/11; mô phỏng chạy lại cho đúng JSON cũ trước khi sửa. Springer vẫn trả lỗi 503.

## 2026-12-31: Giai đoạn 2.5, kiểm tra độc lập và NO-GO

Không train, không chạy suy luận, không mở nhãn HANU-Test. Năm subagent làm riêng: tính mới, thống kê, dữ liệu, RQ2, phản biện tạp chí.

- **Quyết định:** H5 bị NO-GO. Lý do ở [GO_NO_GO_DECISION.md](phase2_5/GO_NO_GO_DECISION.md).
- **Lead tự kiểm tra:** abstract của B16 và N10; Bảng 1 của N08; phần speechocean762 của N16; FPR theo cột điểm; phần nhiễu của cái giá; PAC, số người đích và xác suất từng loại kết luận.
- **Lỗi của giai đoạn 2 đã tìm ra:** bỏ sót phần nhiễu của cái giá; endpoint đổi dấu theo cách lấy trung bình; F1 của N08 bị mô tả sai; điều kiện "ba dataset" bị ghi là đạt.
- **Script mới:** `identical_learners.py`, `label_reference_audit.py`, `audit_checks.py`, hàm `split_cost`.
- **Chưa làm được:** đọc toàn văn B16, N10, N17; khoảng tin cậy cho endpoint viết lại.

## 2026-12-31: kiểm tra H6 và NO-GO

Lead làm trực tiếp, không dùng subagent. Không train, không chạy suy luận.

- **Quyết định:** H6 bị NO-GO. Xem [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md).
- **Lỗi của giai đoạn 2.5:** đọc sai bảng "2% đến 96%"; ghi rằng speechocean762 không có âm thực đọc trong khi bản mới hơn có. Đã đính chính ở mọi báo cáo tổng hợp. Báo cáo gốc của reviewer giữ nguyên.
- **Đã đọc:** toàn văn N17; thêm N18, N19, N20.
- **Script mới:** `reference_effect.py` và test.
