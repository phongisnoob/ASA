# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung giai đoạn 2.5: `b64ea0e06ae87fb7a9c0f58253b8d6fce6b7b5dc`. Giai đoạn 2: `f7e5918`. Giai đoạn 1: `f1dfbb1`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| H5, báo oan theo từng người học | **NO-GO** ngày 2026-12-31 |
| Protocol | Đã sửa, **không khóa, không chạy** |
| H6, ảnh hưởng của nhãn tham chiếu | Đề xuất, **chưa duyệt, chưa kiểm tra** |
| B16, N10 | Đã đọc abstract, **chưa có toàn văn** |
| Train, suy luận, mở HANU-Test | Chưa làm |

## Vì sao dừng H5

1. Phần lớn "cái giá" là nhiễu của bản thu ngắn, không phải do người học khác nhau.
2. Endpoint chính cũ đổi dấu theo cách lấy trung bình.
3. Dữ liệu hiện có không chứng minh được lời hứa chuyển sang corpus khác.
4. Ai vượt mức phụ thuộc mạnh vào người chấm.
5. Phần mới còn lại mỏng.

Đọc: [PHASE2_5_MASTER_AUDIT.md](phase2_5/PHASE2_5_MASTER_AUDIT.md), rồi [GO_NO_GO_DECISION.md](phase2_5/GO_NO_GO_DECISION.md).

## Việc cần con người

1. **Quyết định:** chấp nhận NO-GO, và có kiểm tra H6 không.
2. Lấy toàn văn B16 (10.1007/978-981-96-3358-6_40), N10 (10.1007/978-981-19-8069-5_48), N17 (10.3390/app16073311).
3. Hỏi tác giả speechocean762: mỗi cột điểm có là một người cố định không?
4. Hỏi tác giả EpaDB về nhãn chính thức và giấy phép, nếu còn muốn dùng.
5. Hồ sơ đồng thuận, đạo đức và quyền công bố HANU, trước mọi nghiên cứu có HANU.

## Bước sau, nếu H6 được duyệt để kiểm tra

Bốn việc ở mục 4 của [GO_NO_GO_DECISION.md](phase2_5/GO_NO_GO_DECISION.md). Không cần train hay chạy suy luận. Dừng và báo GO / NO-GO cho H6 trước khi viết protocol.

## Chạy lại

Xem mục 4 của [TEST_AND_SIMULATION_REPORT.md](phase2_5/TEST_AND_SIMULATION_REPORT.md).

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md` và `research/phase2_5/GO_NO_GO_DECISION.md`. Kiểm tra H6 theo mục 4 của file đó và cố bác bỏ nó trước. Giữ các quy tắc cũ: không merge, không train, không chạy suy luận, không mở nhãn HANU-Test, không đưa dữ liệu riêng vào repo. Kết thúc bằng GO hoặc NO-GO cho H6, commit, push branch nghiên cứu, cập nhật handoff rồi dừng.
