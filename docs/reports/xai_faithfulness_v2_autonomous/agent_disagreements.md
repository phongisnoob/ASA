# Bất đồng giữa các agent và cách xử lý

"Agent" ở đây là agent AI. Agent A, B, C, D và H đã chạy như tiến trình riêng, có báo cáo trong [agents/](agents/). Vai E, F, G (viết code Phase 2, Phase 1 và 3, Phase 4 và 5) **không** chạy riêng: agent chính tự làm tuần tự.

| # | Bất đồng | Bằng chứng | Quyết định |
|---|---|---|---|
| 1 | C viết rằng encoder của 7c19bf8 "đã học trên EpaDB". D viết rằng nó chưa thấy EpaDB | Agent chính đọc `train_sample_ids` trong bốn checkpoint seed 42: 0 câu EpaDB. Encoder đóng băng, đầu CTC học trên L2-ARCTIC | C sai ở điểm này. 7c19bf8 chỉ thấy dev của EpaDB khi chỉnh ngưỡng |
| 2 | C muốn AUC cùng âm có trọng số theo **số lỗi** (đúng với Janes và Pepe). D muốn theo **số cặp** | Đổi trọng số làm DirectMD đi từ 0,830 xuống 0,782 | Số cặp là chính, vì phần âm hiếm ít nhiễu hơn và khớp V2. Bù lại: báo từng âm, và báo kết quả bỏ /AH/ |
| 3 | A muốn "bỏ vùng" là bằng chứng chính. C cảnh báo vector ở khung âm đích không phải bằng chứng cục bộ | Hai ý không mâu thuẫn: bỏ vùng trên **âm thanh** rồi chạy lại encoder | Mọi vùng được bỏ trên sóng âm. Không diễn giải khung sau encoder |
| 4 | B đề xuất đo chỗ nối bằng quỹ đạo WavLM | WavLM không có trên máy; tải model cần người dùng cho phép. Bài gốc dùng nó với tiếng tổng hợp | Dùng bốn thước đo vật lý (mức, phổ, tiếng tách, cao độ). Ghi là giới hạn |
| 5 | D khuyên chỉ giữ phép thử về im lặng (K4 ở protocol) nếu thăm dò cho lý do | Xem kết quả thăm dò trong [experimental_protocol.md](experimental_protocol.md) | Đổi phép thử. K4 nay hỏi lời câu có giúp im lặng không. Đặc trưng bỏ vùng không có lợi trên test nên chỉ được ước lượng |
| 6 | H thấy nền donor phần lớn là tiếng ù, nhưng kết luận của V2 về DirectMD không đổi khi san đều nền | H chấm lại 150 cặp trên CPU | Không sửa kết quả V2. Mọi lượt chạy mới dùng nền đã lọc và san đều |
| 8 | Agent chính coi "cùng âm, cùng người" là đủ cho K2 và K3. D cho thấy bản sai vẫn nằm trong chuỗi âm dễ sai hơn | Chênh lệch điểm lời câu dương ở mọi người mới đủ điều kiện (22/22 và 27/27), tính từ nhãn | D đúng. Khóa thêm ước lượng ở cùng mức lời câu; thiếu nó thì không được nói "vượt ngoài lời câu" |
| 7 | Cặp so sánh: V2 rút âm ngẫu nhiên. A, C và H đều yêu cầu cùng một âm | Chỉ 1 trong 150 cặp EpaDB của V2 là cùng âm | Mọi cặp mới cùng âm, cùng người nói |
| 9 | Agent chính viết audio thêm 0,041 AUC. H cho thấy phần lớn là do bảng lời câu chỉ học từ 10 người | Agent chính tính lại độc lập: +0,013 và +0,017 với bảng 49 người | H đúng. Phán quyết K1 giữ nguyên vì protocol hỏi về bảng dev; số hậu nghiệm được đưa lên phần kết luận |

Các con số của C và D về mốc không âm thanh được tính độc lập bằng hai đoạn code khác nhau và ra cùng kết quả (0,916 và 0,803). Agent chính viết lại lần thứ ba, có test, trong `scripts/xai_v2_autonomous/evidence.py`.
