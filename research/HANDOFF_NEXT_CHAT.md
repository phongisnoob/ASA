# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung giai đoạn 1: `f1dfbb1d228d056e93b00cb962f197718c810f3b`. Bản đầu, đã được thay: `443c72c`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Forensic audit | Xong. Số PER và phần lớn metric chỉ đối chiếu với JSON, chưa tính lại từ đầu |
| Ma trận tài liệu | 96 nguồn. "Full text" nghĩa là đọc các mục ghi trong bảng, không phải đọc hết bài |
| So sánh cuộc thi và rubric | Xong, có script kiểm tra công thức |
| Hướng nghiên cứu | Đã chọn một hướng, chờ tác giả xác nhận |
| Protocol | **Chưa có bản khóa** |
| Nhãn HANU | Chưa có |
| Train hoặc sửa mô hình | Chưa làm |

## Kết luận chính

1. **Hướng:** kiểm soát báo oan cho từng người học trong MDD mức âm vị. Xem [RESEARCH_DIRECTION_DECISION.md](RESEARCH_DIRECTION_DECISION.md).
2. **Không dùng** "hierarchical", "assessment" hay "L1 shift" làm luận điểm. DPAC-Net (IEEE Access 2026) đã làm hiệu chuẩn theo L1, có cả fold người Việt.
3. **HANU** không có nhãn của người, nên chỉ là phần xác nhận có điều kiện.
4. **96,4% câu test LOSO** có văn bản trùng tập train. Mọi kết quả phải kèm baseline lời câu.
5. Mọi con số về từng người học hiện có là thăm dò trên tập đã xem.

## Việc cần con người

- Xác nhận hướng và chia ranh giới với các bài khác của nhóm.
- Lấy toàn văn B16 (10.1007/978-981-96-3358-6_40) và bài FDSE 2022 (10.1007/978-981-19-8069-5_48).
- Hồ sơ đồng thuận, đạo đức và quyền công bố của HANU.
- Người gán nhãn cho HANU-Test, sau khi sửa hướng dẫn.
- Quyền dùng GPU để chạy detector trên toàn bộ người nói có nhãn.

## Giai đoạn 2 đề xuất

1. Đọc hai bài còn thiếu. Dừng nếu một bài đã đo báo oan theo người học.
2. Lập danh sách người nói có nhãn âm vị của L2-ARCTIC, EpaDB, GMU và speechocean762, và định nghĩa "âm đúng" cho từng corpus.
3. Loại 10 người EpaDB dev khỏi nhóm hiệu chuẩn. Ước lượng gộp mức bất đồng annotator của EpaDB.
4. Viết bộ đánh giá theo người học kèm test: đường (tỷ lệ người được bảo vệ, tỷ lệ bắt lỗi), nhiễu lấy mẫu, các baseline L01, ngưỡng theo âm, lời câu. Ưu tiên kiểm tra chuẩn hóa theo người học khi đổi corpus, vì đó là tín hiệu đáng theo nhất.
5. Lên kế hoạch chạy hai detector khác backbone, không người nào vừa train vừa kiểm tra.
6. Sửa hướng dẫn gán nhãn, viết protocol để khóa. Chưa mở nhãn HANU-Test.

## Chạy lại các script

`per_learner_feasibility.py`, `selective_feasibility.py` và `speaker_level_and_text_baseline.py` cần file điểm riêng, **không có trong repo**. `shared_task_metrics.py` và `design_simulation.py` chạy được ngay từ GitHub.

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md` và `research/RESEARCH_DIRECTION_DECISION.md`, rồi thực hiện Giai đoạn 2 đúng như mục "Giai đoạn 2 đề xuất". Giữ các quy tắc cũ: không merge nhánh HANU, không mở nhãn HANU-Test, không đưa dữ liệu riêng vào repo. Commit, push branch nghiên cứu, cập nhật handoff rồi dừng.
