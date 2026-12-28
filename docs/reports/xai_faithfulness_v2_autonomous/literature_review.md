# Tổng quan tài liệu

Ngày 2026-12-28. Ba agent AI (A: độ trung thực của giải thích, B: can thiệp âm thanh, C: phát hiện lỗi phát âm) đọc tài liệu trước khi thiết kế thí nghiệm. File này chỉ gom những gì **làm đổi một quyết định**. Với từng bài, tác giả, nơi đăng, DOI, giới hạn và phần đã đọc nằm ở [agent A](agents/agent_a_xai_faithfulness.md), [agent B](agents/agent_b_speech_interventions.md), [agent C](agents/agent_c_mdd_context.md).

Đây là tìm kiếm có chủ đích, không phải tổng quan hệ thống. Tôi không khẳng định cách làm nào ở đây là mới.

## Mức tin cậy của việc đọc

| Mức | Bài |
|---|---|
| Chỉ đọc qua bản tóm tắt của công cụ tải trang | Adebayo 2018, Sturmfels 2020, ROAD 2022, F-Fidelity 2025, Janes và Pepe 2009 |
| Chỉ đọc tóm tắt hoặc trích đoạn, toàn văn không mở được | Gessinger 2026, Xie 2026, bản tạp chí của Shahin 2025 |
| Preprint chưa xác nhận bình duyệt | Choi 2026 (arXiv 2603.12642), SpeechBlender (arXiv 2211.00923) |

Không quyết định nào dưới đây chỉ dựa vào các bài trong bảng này. Bản chính thức của Wu, Bell, Rajan là ICASSP 2024 (DOI 10.1109/icassp48485.2024.10445989), không phải 2023.

## Tài liệu nói gì và nó đổi gì

| Câu hỏi | Tài liệu | Quyết định ở đây |
|---|---|---|
| Có IG nào "đúng" không? | Không baseline nào tốt nhất (Sturmfels 2020). Attribution cộng tính không bảo đảm hơn đoán mò cho một số câu hỏi (Bilodeau 2024, PNAS) | Không thêm biến thể IG. IG chỉ là phụ |
| Đổi trọng số ngẫu nhiên chứng minh được gì? | Bản đồ nhiễu cũng đạt điểm tốt (Binder 2023, CVPR); model ngẫu nhiên cũng nhìn đúng chỗ vì kiến trúc (Yona 2021, workshop) | Không xếp hạng phương pháp bằng phép này. Thay bằng **dấu hiệu cài sẵn có đáp án** (Zhou 2022, AAAI) |
| Attribution cho tiếng nói có ổn định không? | Với wav2vec2, phần lớn mức trùng giữa các seed dưới 0,6. Gộp khung sau khi tính không cứu được; che cả đơn vị thì khá hơn (Shen 2025, Interspeech). Bài này không thử mức âm vị | Đơn vị can thiệp là vùng theo ranh giới âm, định trước |
| Bỏ một vùng thì điền gì? | Hai trường phái mâu thuẫn: điền theo phân phối có điều kiện (Covert 2021, JMLR), hoặc nền độc lập khi hỏi về hành vi của hàm (Janzing 2020, AISTATS) | Ta hỏi về hành vi của model, nên dùng nền độc lập. Không dùng mạng sinh. Báo bốn cách điền |
| Bỏ vùng làm mất thông tin, hay làm âm thanh lạ? | Học lại với vùng bị che ngẫu nhiên giúp tách hai điều (F-Fidelity). Hình dạng chỗ khoét tự lộ nhãn (ROAD) | Thêm đầu học lại trên âm thanh đã bỏ vùng |
| Ghép âm có để lại vết không? | Có, kể cả khi nối mềm và không nghe thấy (Negroni 2024). Nối mềm 5 ms của V2 ngắn hơn mọi cửa sổ bài đó thử | So **ghép với ghép**, hai nhánh cùng quy trình. Đo chỗ nối so với ranh giới âm tự nhiên |
| Máy có thay người nghe được không? | Không tìm thấy bài nào cho phép ở mức một âm 40–150 ms. Bộ đoán MOS gần như không theo lỗi âm vị (Kuhlmann 2025; Bamgbose 2026) | Không dùng DNSMOS, UTMOS, PESQ, STOI làm điều kiện đạt. Không dùng chữ "tự nhiên" |
| ASR có xác nhận được âm đã ghép không? | ASR nghiêng theo ngữ cảnh, mạnh nhất với âm lưỡng lự (de Heer Kloots 2024) | Danh tính âm lấy từ nhãn người của bản nguồn |
| Khung của âm đích có phải bằng chứng cục bộ không? | Không. Một khung SSL mang cả âm trước và âm sau (Choi 2026, preprint; Choi 2025, NAACL, trên chính XLS-R) | Muốn hỏi "chỉ âm đích" thì phải bỏ âm thanh xung quanh rồi chạy lại encoder |
| Ngữ cảnh dài bao nhiêu? | Phần có ích tới khoảng 2 giây (Meng 2025, Interspeech) | Đo theo khoảng cách 40/100/200/400 ms, không chỉ "gần 100 ms" |
| AUC có chứng minh hệ nghe được không? | Câu trùng giữa học và kiểm làm điểm cao giả (Arora 2021). Prompt chứa âm chuẩn làm LLM thiên theo lời (Geng 2026). Tỉ lệ lỗi của EpaDB trải 0–85% theo âm (Vidal 2019) | **Mốc không âm thanh là bắt buộc**; kết quả chính là phần audio thêm vào mốc đó |
| So sánh trong cùng âm có cơ sở không? | Có: ROC điều chỉnh theo biến (Janes và Pepe 2009). Nhưng phải chọn trọng số trước | AUC trong cùng âm, trọng số theo cặp, đặt trước |
| Đơn vị thống kê? | Bootstrap theo câu phủ 41% thay vì 95% khi câu trong khối tương quan 0,4 (Liu 2020). Bootstrap theo cụm quá hẹp với 10 cụm (Cameron 2008) | Người nói là đơn vị; khoảng t và đổi dấu; thêm bootstrap người × câu |
| Đo việc im lặng bằng gì? | AURC phạt quá nặng vài lỗi tự tin; AUGRC sửa điều đó (Traub 2024, NeurIPS). Im lặng có thể làm lệch giữa các nhóm (Jones 2021, ICLR) | AUGRC, kèm mức tối thiểu và ngẫu nhiên, báo theo nhãn và theo âm |
| Có bảo đảm được mức rủi ro cho người mới không? | Conformal theo người với n người không xuống dưới 1/(n+1): 9,1% với 10 người (suy từ Angelopoulos 2024 và Lee 2026) | Không hứa bảo đảm nào |

## Không thêm, và vì sao

| Cách làm | Lý do |
|---|---|
| ROAR (học lại cả model) | Tốn, tiếng nói trùng lặp nên model học lại từ phần còn lại |
| Mạng sinh tiếng nói để điền vùng bị bỏ | Đổi câu hỏi, thêm lỗi của mạng sinh, không có người nghe để kiểm |
| Thêm chỉ số tương tác | Đã có đủ 16 liên minh; chỉ số khác nhau có thể khác dấu (Tsai 2023) |
| Ngưỡng riêng cho từng âm, conformal theo âm | Quá ít ca mỗi âm (Ding 2023) |
| Đặc trưng cấu âm "tốt nhất trong 35" | Chọn trên test (Shahin 2024) |
