# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung kiểm tra H6: `19b21a453e8e98e5e686be8ad1bf3ddea224d15a`. Giai đoạn 2.5: `b64ea0e`. Giai đoạn 2: `f7e5918`. Giai đoạn 1: `f1dfbb1`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| H5, báo oan theo từng người học | **NO-GO** ngày 2026-12-31 |
| H6, ảnh hưởng của nhãn tham chiếu | **NO-GO** ngày 2026-12-31 |
| Hướng đang được duyệt | **Không có** |
| Protocol | Đã sửa, **không khóa, không chạy** |
| Train, suy luận, mở HANU-Test | Chưa làm |

## Vì sao dừng

- **H5:** phần lớn "cái giá" là nhiễu của bản thu ngắn; endpoint cũ đổi dấu theo cách lấy trung bình; không chứng minh được việc chuyển corpus; phần mới mỏng.
- **H6:** đổi nhãn tham chiếu làm 4–10% người học đổi phía quanh mức 5%; chỉ thu âm lại đã làm 15–28% đổi phía (điểm detector tổng hợp).

Đọc: [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md), rồi [PHASE2_5_MASTER_AUDIT.md](phase2_5/PHASE2_5_MASTER_AUDIT.md).

## Việc cần con người

1. **Chọn hướng** ở mục 7 của [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md).
2. Hồ sơ đồng thuận, đạo đức và quyền công bố HANU, nếu chọn HANU.
3. Cho phép tải bản speechocean762 mới, nếu muốn dùng trường âm thực đọc.
4. Toàn văn B16 và N10: chỉ cần nếu quay lại H5.

## Chạy lại

Mục 8 của [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md) và mục 4 của [TEST_AND_SIMULATION_REPORT.md](phase2_5/TEST_AND_SIMULATION_REPORT.md).

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md` và `research/h6/H6_GO_NO_GO.md`. Tôi chọn hướng: [ghi hướng]. Kiểm tra tính mới và cố bác bỏ nó trước. Giữ các quy tắc cũ: không merge, không train, không chạy suy luận, không mở nhãn HANU-Test, không đưa dữ liệu riêng vào repo. Kết thúc bằng GO hoặc NO-GO, commit, push branch nghiên cứu, cập nhật handoff rồi dừng.
