# Soát phát biểu

## 1. Câu trong báo cáo V2 cần hiểu lại

File V2 không bị sửa. Khi trích V2, dùng cột bên phải.

| V2 viết | Vấn đề | Nên viết |
|---|---|---|
| v2 "khóa theo trọng số và mọi đầu vào" (`final_handoff.md`, bảng D) | Chỉ gần đúng ở Phase 1. Bảng G của chính file đó cũng nói khác | Phase 1 khóa theo trọng số; Phase 2–5 chỉ khóa theo ba file code |
| "Chỉ so các ca cùng một âm: DirectMD 0,830, 7c19bf8 0,683" | Số đúng. Nhưng một bảng đếm lời câu, không nghe gì, đạt 0,803. Số này không đo riêng việc nghe | Thêm mốc 0,803 ngay bên cạnh |
| P3-H1 của DirectMD: 1,95 [0,74; 3,15] | Hai âm trong cặp thường khác nhau. Khi xét tên âm: 1,52 [−0,02; 3,06] (Agent H). Trên cặp cùng âm: test 0,89 [−0,08; 1,86], nhóm mới 1,15 [0,53; 1,77] (29 người) | Bằng chứng của V2 lẫn tên âm. Tương tác dương được thấy lại trên cặp cùng âm ở nhóm mới, là phân tích phụ |
| "nhiễu 10 dB" | Năng lượng dưới 80 Hz được tính vào. Trên 80 Hz là 13,6 dB | "10 dB toàn băng, khoảng 13,6 dB trên 80 Hz" |
| Nền thay thế "chỉnh về mức khoảng lặng của chính câu" (`phase_3_group_definition.md`) | Trong dải tiếng nói thấp hơn 13 dB (trung vị) | "cùng mức toàn băng, thấp hơn khoảng 13 dB trong dải tiếng nói" |
| Đổi khoảng lặng (`silence_swap`) là biến đổi nhẹ | Khoảng lặng mới chủ yếu là tiếng ù, khác mức | "đổi nền, không chắc là nhẹ" |

Các kết luận chính khác của V2 được Agent H tính lại và khớp.

## 2. Phát biểu mới

| Được viết | Cơ sở | Không được viết |
|---|---|---|
| Điểm của hai hệ có thông tin mà bảng ba âm không có, với người mới đọc câu quen. Mức tăng tùy bảng: 0,041 và 0,030 với 10 người, 0,013 và 0,017 với 49 người | K1; `posthoc_text.json` | "Audio thêm 0,041 AUC" mà không nêu bảng nào; "hệ nghe đúng chỗ"; "đúng với câu mới" |
| Thay audio âm đích bằng bản đọc sai thật làm điểm nghi sai cao hơn so với bản đọc đúng, cả ở cùng mức lời câu | K2 | "Hệ nhận ra mọi lỗi phát âm"; mọi điều về độ dài, mức to, lỗi mất âm |
| Audio xung quanh góp phần tách bản sai khỏi bản đúng | K3 | "Ngữ cảnh gây ra phán đoán"; "hệ dùng ngữ cảnh để nghe lỗi" |
| Với DirectMD, hơn nửa phần góp của ngữ cảnh mất đi khi so ở cùng mức lời câu; phần còn lại nhạy với cách kiểm soát | K3 kèm điều kiện; Agent H | "Ngữ cảnh chỉ là lời câu" |
| Bảng lời câu giúp tìm quyết định sai của hệ, với câu quen | K4 | "XAI giúp MDD đáng tin hơn"; "hệ biết khi nào mình không chắc" |
| Đặc trưng bỏ vùng không có lợi với mô hình rủi ro đã khớp, có thể hơi hại ở DirectMD | ước lượng, 21 và 30 người | "XAI vô ích cho MDD" |
| Phép hoán đổi qua bảng kiểm bốn thước đo vật lý | Phase 2 | "Nghe tự nhiên"; "đã được người kiểm" |
| Kết quả dưới nhiễu và kênh **mô phỏng** | Phase 4 | "Bền trong thực tế" |
| IG và bỏ vùng thường chỉ vào hai vùng khác nhau cho cùng một âm | Phase 1, 60 âm test | "Bỏ vùng đúng, IG sai"; diễn giải bản đồ của một âm riêng lẻ |

## 3. Các cụm bị cấm

Đã tìm trong mọi báo cáo của nhánh này: "IG giải thích vì sao", "chỉ dựa vào âm đích", "ngữ cảnh gây ra phán đoán", "không học tắt", "tự nhiên với người nghe", "bền trong thực tế", "XAI cải thiện độ tin cậy", "đúng cho người Việt nói chung", "căn chỉnh M2 là sự thật". Chúng chỉ xuất hiện ở dạng phủ định hoặc trong cột "không được viết".
