# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung giai đoạn 2: `b65c99f17f856541329c997a7da298e93636b4ca`. Giai đoạn 1: `f1dfbb1`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Hướng nghiên cứu | H5 **bản thu hẹp**, chờ người phụ trách duyệt |
| Hai bài chặn (B16, N10) | **Chưa đọc được.** Springer trả lỗi 503 ngày 2026-12-29 |
| Protocol | Bản nháp đủ mục, **chưa khóa** |
| Phản biện độc lập cho protocol | **Chưa xong**; phải làm trước khi khóa |
| Mô phỏng và test | Xong, seed 20261229 |
| Kiểm kê corpus | Xong. Giấy phép EpaDB còn mâu thuẫn |
| Hướng dẫn gán nhãn | Có đề xuất, chưa áp dụng |
| Train, đổi checkpoint, mở HANU-Test | Chưa làm |

## Kết luận chính

1. **H5 mất hai đóng góp:** đo FRR từng người (N01 đã làm) và quy tắc đặt ngưỡng theo người nói (S01 đã có). Còn lại là cái giá về recall và khả năng chuyển corpus.
2. **speechocean762 là corpus chính** cho RQ1 và RQ2: 250 người hợp lệ với cả hai detector, không trùng văn bản, 5 chuyên gia chấm. Không có nó thì chỉ còn 20 người.
3. **Không phải train gì.** Cần chạy suy luận cho D2 trên speechocean762.
4. **Kiểm định theo cặp người nói sai 15–27%** vì dùng chung ngưỡng. Phải bootstrap và đặt lại ngưỡng mỗi lần.
5. **Lời hứa 80% chỉ là trung bình**, không phải bảo đảm cho từng người.

Đọc theo thứ tự: [RESEARCH_DIRECTION_DECISION.md](RESEARCH_DIRECTION_DECISION.md) mục 8, [RESEARCH_PROTOCOL_DRAFT.md](protocol/RESEARCH_PROTOCOL_DRAFT.md), [PROTOCOL_RISKS.md](protocol/PROTOCOL_RISKS.md).

## Việc cần con người trước khi khóa

1. Duyệt hoặc bác hướng thu hẹp.
2. Lấy toàn văn B16 (10.1007/978-981-96-3358-6_40) và N10 (10.1007/978-981-19-8069-5_48).
3. Hỏi tác giả EpaDB về giấy phép và nhãn chính thức từng âm.
4. Chia ranh giới với các bài khác của nhóm.
5. Hồ sơ đồng thuận, đạo đức và quyền công bố HANU (chỉ cần cho RQ4).

## Giai đoạn 3 đề xuất

1. Cho một reviewer độc lập soát protocol (giai đoạn 2 dừng trước khi có kết quả), rồi sửa theo góp ý và hai bài còn thiếu.
2. Viết code đánh giá từ `learner_rules.py`, kèm test trên dữ liệu tổng hợp và kiểm tra trùng người nói.
3. Thống nhất quy tắc `*`/`err` của L2-ARCTIC.
4. **Commit khóa** protocol, code, SHA-256 checkpoint và danh sách người nói.
5. Dừng để duyệt. Chỉ chạy suy luận và phân tích sau khi khóa.

## Chạy lại

```
python -m pytest research/analysis -q
python research/analysis/protocol_simulation.py OUT_JSON
```

`pilot_variance.py` cần file điểm riêng, **không có trong repo**.

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md`, `research/RESEARCH_DIRECTION_DECISION.md` mục 8 và toàn bộ `research/protocol/`, rồi thực hiện Giai đoạn 3 đúng như mục "Giai đoạn 3 đề xuất". Giữ các quy tắc cũ: không merge nhánh HANU, không mở nhãn HANU-Test, không train, không đưa dữ liệu riêng vào repo. Commit, push branch nghiên cứu, cập nhật handoff rồi dừng.
