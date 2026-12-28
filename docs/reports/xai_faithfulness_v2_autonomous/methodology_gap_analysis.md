# Lỗ hổng phương pháp của V2 và cách xử lý

Ngày 2026-12-28, viết trước khi mở nhóm người nói mới. Đối tượng: nhánh `feat/xai-faithfulness-v2`, commit `51f96bf`. Các số dưới đây lấy từ [agent C](agents/agent_c_mdd_context.md), [agent D](agents/agent_d_statistics.md) và [agent H](agents/agent_h_redteam_v2.md), tính lại từ bản ghi thô của V2.

**V2 không có lỗi số học.** Mọi phép thử chính mà D và H tính lại đều khớp báo cáo. Không thấy rò rỉ giữa người nói. Vấn đề nằm ở câu hỏi mà các con số đó trả lời.

## Năm lỗ hổng được chọn để sửa

Xếp theo mức đe dọa tới kết luận.

### G1. Không có mốc "chỉ biết câu đọc" (nặng nhất)

Người nói của EpaDB đọc cùng một bộ câu. Một bảng đếm tỉ lệ lỗi theo âm đích và hai âm kề, học trên dev và **không nghe gì**, đạt trên test:

| | AUC | AUC trong cùng âm |
|---|---|---|
| Bảng đếm, không âm thanh | 0,916 | 0,803 |
| DirectMD | 0,914 | 0,830 |
| 7c19bf8 | 0,765 | 0,683 |

V2 dùng "AUC trong cùng âm" như thước đo của việc nghe. Điều đó sai: thước đo này loại lợi thế từ tên âm, không loại lợi thế từ câu đọc.

**Sửa:** kết quả chính là phần mà detector **thêm vào** mốc lời câu.

### G2. Cặp so sánh khác âm

Phase 3 của V2 so một âm sai với một âm đúng rút ngẫu nhiên. Chỉ 1 trong 150 cặp EpaDB là cùng âm. Khi xét tên âm, hiệu ứng H1 của DirectMD giảm từ 1,95 xuống 1,52 và khoảng tin cậy chạm 0.

**Sửa:** mọi cặp cùng âm, cùng người nói. Phần điểm do tên âm triệt tiêu trong hiệu số.

### G3. Nền và mức nhiễu bị tiếng ù chi phối

- 93–95% năng lượng của nền donor (9 trong 10 người) nằm dưới 80 Hz, chủ yếu từ một bản thu.
- Phần nền trong dải tiếng nói thấp hơn khoảng lặng của chính câu 13 dB (trung vị).
- "10 dB" nhiễu hồng của Phase 4 thực ra là 13,6 dB trên 80 Hz.

**Sửa:** lọc bỏ dưới 80 Hz, san đều mức, lấy khoảng lặng từ mọi người nói khác, đặt SNR trên dải trên 80 Hz. Bốn cách điền thay vì một.

### G4. Can thiệp âm (Phase 2) không có đường đi hợp lệ khi thiếu người nghe

V2 dùng ASR làm giám khảo và giám khảo trượt. Tài liệu cho thấy ASR nào cũng nghiêng theo ngữ cảnh, nên đổi giám khảo không giúp.

**Sửa:** đổi câu hỏi. Lấy audio thật có nhãn người, hoán đổi giữa bản đọc sai và bản đọc đúng của **cùng âm, cùng người**. So ghép với ghép. Danh tính âm lấy từ nhãn của nguồn. Chỗ nối được so với ranh giới âm tự nhiên, ngưỡng khóa từ dev.

### G5. Không có phép thử nào biết trước đáp án

V2 cho thấy IG đổi theo baseline, nhưng không cho biết phương pháp nào **đúng**.

**Sửa:** cài một tiếng bíp vào vùng biết trước, học một đầu nhận ra nó, rồi hỏi từng phương pháp vùng nào quan trọng. Thêm các hàm đồ chơi với đáp án tính tay.

## Lỗ hổng khác, sửa kèm

| | Vấn đề | Xử lý |
|---|---|---|
| G6 | Khóa cache của Phase 2–5 bỏ sót trọng số, dữ liệu, code tạo nhiễu | Mỗi lượt chạy có manifest băm mọi đầu vào; đổi gì cũng ra mã khác; không đọc cache cũ |
| G7 | Test của EpaDB đã qua ít nhất 29 phép thử | Coi là dữ liệu thăm dò. Kết luận khẳng định chỉ dùng 30 người chưa ai chấm |
| G8 | Khoảng tin cậy bỏ qua việc trùng câu | Thêm bootstrap người × câu |
| G9 | Phase 5 so "có XAI" với đối thủ không biết lời câu | Cho đối thủ biết lời câu và nhiễu nhẹ |
| G10 | Ma trận nhiễu chưa có nhiễu trắng, 15 dB, codec thật, cắt biên, sham | Thêm |

## Biết nhưng không sửa

| | Vì sao |
|---|---|
| M2 chọn biến thể phát âm chuẩn dựa một phần vào audio | Đó là đường production, không được sửa. Báo thêm kết quả chỉ trên câu dùng chuỗi phổ biến nhất |
| Ranh giới âm do MFA đặt, không phải sự thật | Không có ranh giới do người đặt cho EpaDB |
| Chỉ một bộ dữ liệu, tiếng mẹ đẻ Tây Ban Nha | Không có bộ thứ hai đủ người nói. L2-ARCTIC tiếng Việt chỉ 4 người, giữ kết quả mô tả của V2 |
| Chỉ báo V2 cần sửa câu chữ | Không sửa file V2. Danh sách nằm ở [claims_audit.md](claims_audit.md) |
