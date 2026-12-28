# Agent D: thống kê và thiết kế thí nghiệm

Ngày 2026-12-28. Chỉ dùng CPU, đọc code và bản ghi thô của V2. Khoảng tin cậy trong ngoặc vuông là 95%.

## 1. Câu hỏi và trả lời ngắn

**Câu hỏi:** kết luận của V2 có đứng vững về thống kê không, và với dữ liệu hiện có thì còn kiểm chứng được gì?

- **Phép tính của V2 đúng.** Tôi tính lại 25 phép thử chính, mọi p khớp. Không thấy rò rỉ người nói giữa phần huấn luyện và test.
- **AUC trong cùng một âm không phải thước đo sạch cho việc "nghe".** Một bảng tra chỉ biết âm đích và hai âm kề, không nghe gì, đạt AUC 0,916 và AUC trong cùng âm 0,803. DirectMD đạt 0,914 và 0,831.
- **Cả hai hệ vẫn có dùng âm thanh.** Khi so cùng một âm ở cùng vị trí của cùng một câu do người khác nhau đọc, AUC là 0,704 (DirectMD) và 0,654 (7c19bf8).
- **Có 30 người nói EpaDB mà hai hệ đang xét chưa từng học.** Tôi không tìm thấy bản ghi điểm nào của hai hệ trên họ. Đây là cơ hội duy nhất cho một lần kiểm chứng thật, vẫn trong cùng bộ dữ liệu.
- **EpaDB test chỉ còn dùng để thăm dò.** Nếu gộp mọi phase vào một họ Holm, không phép nào còn đạt 0,05.

## 2. Cách làm

- Đọc code trước, rồi mới đối chiếu với báo cáo.
- Tính lại từ `phase5/scores_d900453fea39.jsonl` (dev và test, bản sạch) và các file trong `results/xai_faithfulness_v2/`.
- Với 30 người nói dự trữ, tôi **chỉ đếm số âm và số nhãn**. Tôi không tính hay đọc điểm nào của detector trên họ.
- Các phân tích mới ở mục 4 là hậu nghiệm, trên tập test đã mở. Tôi chọn mức làm trơn của bảng tra một lần, không dò.
- Script: `C:/Users/doans/AppData/Local/Temp/claude/s/876522451058/scratchpad/agent_d/` (`a1.py` đến `a6.py`). Đây là thư mục tạm, cần viết lại thành code có test nếu muốn trích số.

## 3. Kiểm tra từng mục

| Mục | Bằng chứng trong code | Kết quả |
|---|---|---|
| Đơn vị thống kê | `phase1_stats.py:120-145`, `phase4_run.py:231-250` | Đạt: trung bình mỗi người nói, rồi mới kiểm định |
| Khoảng t | `phase1_stats.py:136`, `phase4_run.py:246` | Đúng công thức. Không hiệu chỉnh nhiều phép so, nhưng được in cạnh p Holm |
| Đổi dấu chính xác | `phase1_stats.py:99-104` | Đúng. Với 10 người, p nhỏ nhất là 2/1024 = 0,00195 |
| Holm | `phase1_stats.py:107-117` | Đúng. Phép bị chặn vẫn được tính vào họ |
| Người nói của đầu DirectMD | `phase1_heads.py:118-127`, `phase5_selective.py:62-63` | 10 người dev, không trùng test |
| Dev trong Phase 5 | `phase5_selective.py:80-87` | Đầu chấm chưa thấy người được chấm |
| Người nói của 7c19bf8 | `scripts/xai/run_xai_demo.py:229-231`; danh sách câu trong checkpoint `fold_4/seed_42` | Chỉ học HQTV, PNV, THV; không học người EpaDB nào |
| Ngưỡng của 7c19bf8 | `OP1_auto.json`, trường `speaker_ids` | 10 người dev |
| Trùng lời câu | `split_audit.json` | 97% câu dev có lời xuất hiện trong test; chỉ 3 trên 61 lời câu test không có ở dev |
| AUC trong cùng âm | `phase4_exploratory.py:28-36` | Đúng công thức, nhưng không chặn được ngữ cảnh |

## 4. Phát hiện theo mức nghiêm trọng

### Cao

**C1. Lời câu đoán được nhãn gần bằng DirectMD.** Mốc so sánh của V2 chỉ biết tên âm (`phase4_exploratory.py:39-55`, `phase4_probes.py:105-133`). Tôi thêm hai bảng tỉ lệ lỗi học từ 10 người dev và đo trên 10 người test.

| Điểm | AUC trong từng người | AUC trong cùng âm, từng người |
|---|---|---|
| Tên âm | 0,854 [0,828; 0,879] | 0,500 |
| Tên âm và hai âm kề | 0,916 [0,900; 0,932] | 0,803 [0,782; 0,823] |
| Đúng vị trí trong đúng câu | 0,914 [0,899; 0,930] | 0,802 [0,781; 0,824] |
| DirectMD | 0,914 [0,894; 0,934] | 0,831 [0,803; 0,858] |
| 7c19bf8 | 0,765 [0,754; 0,775] | 0,683 [0,658; 0,708] |

- 0,854 khác 0,851 của V2 vì tôi dùng bảng đếm làm trơn, V2 dùng hồi quy logistic.
- DirectMD trừ bảng ba âm: −0,002 [−0,011; 0,006], p 0,55.
- Câu trong `phase_4_report.md` rằng AUC trong cùng âm "bỏ hẳn lợi thế từ tên âm nên là thước đo sạch hơn cho việc nghe" cần sửa. Nó bỏ được tên âm, không bỏ được ngữ cảnh lời câu.
- Điều này **không** chứng minh DirectMD dùng lời câu. Nó chỉ cho thấy AUC không phân biệt được hai cách giải thích.
- Một khả năng chưa kiểm: một phần "lỗi" là chênh lệch giữa từ điển và cách đọc phổ biến. Riêng /AH/ chiếm 39% số cặp trong AUC cùng âm.

**C2. Âm thanh có thêm thông tin, nhưng ít.** Hồi quy logistic học trên dev, điểm và bảng tra đều tính ngoài phần huấn luyện theo người.

| Mức tăng khi thêm detector vào lời câu | AUC | AUC trong cùng âm |
|---|---|---|
| DirectMD | +0,014 [0,010; 0,019] | +0,048 [0,032; 0,064] |
| 7c19bf8 | +0,014 [0,007; 0,020] | +0,026 [0,008; 0,045] |

So cùng câu, cùng vị trí, khác người (1.949 cặp, bốc lại người nói): DirectMD 0,704 [0,659; 0,755], 7c19bf8 0,654 [0,608; 0,696]. Sau khi chuẩn hóa điểm theo từng người, còn 0,657 và 0,640. Khoảng cách giữa hai hệ co lại nhiều so với 0,914 và 0,765.

**C3. EpaDB test đã được mở nhiều lần.**
- Phase 1 và Phase 2 dùng cùng cỡ mẫu 95 câu. Phase 3 dùng 150 câu, 109 câu đã từng dùng. Phase 4 và 5 dùng cả 353 câu, cùng 10 người.
- Test cũng đã dùng ở bài báo 1, v1 và nhánh tham chiếu. Điểm AUC của hai hệ đã biết trước khi viết kế hoạch V2.
- Holm chỉ chạy trong từng phase (7, 6, 4, 8, 4 phép). Gộp 29 phép thì p nhỏ nhất có thể là 0,057, nên **không phép nào đạt**. Họ Holm lớn nhất còn có thể đạt với 10 người là 25 phép.
- Benjamini–Hochberg trên 29 phép giữ 15 phép. Nó kiểm soát tỉ lệ phát hiện sai, không phải xác suất có ít nhất một phát hiện sai.

### Vừa

**V1. Khoảng tin cậy của Phase 5 bỏ qua việc mô hình rủi ro chỉ học từ 10 người.** Mô hình được khớp một lần (`phase5_selective.py:253`), rồi chỉ test được coi là ngẫu nhiên. Tôi bốc lại cả người dev và người test, 300 lần:

| Hệ, so sánh | V2 | Bốc lại cả hai phía |
|---|---|---|
| 7c19bf8, B − C2 | −0,0006 [−0,0009; −0,0003] | [−0,0008; 0,0002] |
| 7c19bf8, B − C | −0,0008 [−0,0014; −0,0002] | [−0,0012; 0,0000] |
| DirectMD, B − C2 | −0,0001 [−0,0006; 0,0005] | [−0,0005; 0,0010] |

Phép duy nhất "có ý nghĩa" của Phase 5 vì vậy chỉ đúng với đúng mô hình đã khớp. Bốc lại làm mẫu dev có người trùng, có thể bất lợi hơn cho mô hình nhiều đặc trưng, nên đây là phép kiểm độ nhạy.

**V2. Câu trùng giữa các người nói bị bỏ qua.** 10 người đọc chung 61 câu, nên trung bình của họ không hoàn toàn độc lập. Độ lệch chuẩn bootstrap của AUC trong cùng âm:

| Bốc lại | DirectMD | 7c19bf8 |
|---|---|---|
| Người nói | 0,011 | 0,011 |
| Câu | 0,018 | 0,022 |
| Cả hai | 0,023 | 0,028 |

Muốn nói về câu mới, khoảng tin cậy phải rộng khoảng gấp đôi. Khoảng của V2 chỉ nói về người mới trên bộ câu này.

**V3. AUC trong cùng âm dựa trên ít âm.** Trọng số là số cặp, nên /AH/ và /T/ chiếm 58%. Trong 390 ô người × âm, chỉ 201 ô có cả hai nhãn, 84 ô có ít nhất 3 mỗi loại, 47 ô có ít nhất 5. Với DirectMD, đổi cách tính ít ảnh hưởng (0,81–0,83). Với 7c19bf8, kết quả đi từ 0,64 đến 0,77 tùy ngưỡng đếm và cách gộp.

**V4. Dev và test của Phase 5 không cùng phân bố.** Dev được chấm bằng đầu học từ 8 người, test bằng đầu học từ 10 người. DirectMD sai 17,0% trên dev và 11,5% trên test. Ngưỡng OP1 của cả hai hệ cũng được chọn trên chính 10 người dev.

### Thấp

- p bằng 0,00195 chỉ có nghĩa là cả 10 người cùng dấu. Nó không cho biết hiệu ứng lớn cỡ nào.
- Đổi dấu chính xác cần giả định hiệu số đối xứng quanh 0 giữa các người nói. Với 10 người không kiểm được.
- Phép so hậu nghiệm trong `exploratory.json` có p nhưng không hiệu chỉnh. Báo cáo đã ghi nhãn đúng.
- L2-ARCTIC có 4 người, p nhỏ nhất 0,125. V2 đúng khi chỉ mô tả.

## 5. Độ mạnh

Hiệu ứng nhỏ nhất phát hiện được với độ mạnh 80%, tính bằng số lần độ lệch chuẩn giữa người nói (kiểm định t):

| Số người | α = 0,05 | α = 0,05/4 | α = 0,05/8 |
|---|---|---|---|
| 10 | 1,00 | 1,28 | 1,43 |
| 20 | 0,66 | 0,81 | 0,89 |
| 30 | 0,53 | 0,64 | 0,70 |

Mô phỏng phép đổi dấu với 10 người cho độ mạnh thấp hơn ở α nhỏ: hiệu ứng 1,25 lần độ lệch chuẩn đạt 75% ở 0,05/4 và 60% ở 0,05/8.

| Phép của V2 | Độ lệch chuẩn | Nhỏ nhất phát hiện được, 10 người, α = 0,05 |
|---|---|---|
| P1-H1 | 0,120 và 0,105 | 0,120 và 0,104 |
| P3-H2 (logit) | 1,14 và 1,93 | 1,14 và 1,93 |
| P4 nhiễu ở khoảng lặng (AUC) | 0,009 và 0,005 | 0,009 và 0,005 |
| P5 B − C2 (AUGRC) | 0,0007 và 0,0004 | 0,0007 và 0,0004 |

Mỗi ô ghi DirectMD trước, 7c19bf8 sau. Kết quả không có ý nghĩa của P1-H1 và P3-H2 vì vậy không loại trừ được hiệu ứng cỡ vừa.

## 6. Người nói nào được dùng làm phần giữ lại

| Nhóm | Người | Câu có căn chỉnh | Âm | Lỗi | DirectMD | 7c19bf8 fold 4 |
|---|---|---|---|---|---|---|
| Dev | 10 | 340 | 5.426 | 1.094 | **Đã học.** Chỉ dùng được với đầu ngoài phần huấn luyện | Trọng số chưa thấy; ngưỡng đã thấy |
| Test | 10 | 353 | 5.698 | 979 | Chưa thấy, đã mở nhiều lần | Chưa thấy, đã mở nhiều lần |
| Dự trữ (`m3_stage1_train`) | 30 | 722 | 11.428 | 1.745 | **Chưa thấy** | **Chưa thấy** |

Tên vai `m3_stage1_train` dễ gây hiểu lầm: các đầu M3 khác (stage1, joint, zero-VN) đã học 30 người này, còn hai hệ đang xét thì không. **Không được** dùng nhóm dự trữ nếu đổi sang các hệ kia.

**Những gì đã đụng tới nhóm dự trữ:**
- nhãn và âm thanh dùng để kiểm giám khảo ở Phase 2 (`phase2_tokens.py:49-53`);
- giọng babble ở Phase 4 (`phase4_run.py:61-66`);
- số đếm nhãn trong báo cáo này.

Tôi tìm trong `.tmp` của hai thư mục và không thấy điểm nào của hai hệ trên họ. Tìm kiếm chỉ gồm một số kiểu file, nên cần người làm thí nghiệm trước đây xác nhận.

**Giới hạn của nhóm dự trữ:** cùng bộ dữ liệu, cùng tiếng mẹ đẻ, gần như cùng lời câu, nên không phải kiểm tra ngoài. Số câu mỗi người từ 3 đến 52. Đặc trưng tầng 18 đã có sẵn, nên chấm bản sạch chỉ cần CPU; phép bỏ vùng cần chạy lại encoder.

## 7. Giao thức đề nghị

### Bước 1: thăm dò trên 20 người dev và test
- Dev dùng điểm từ đầu ngoài phần huấn luyện, test dùng đầu đã đóng băng.
- Vòng ngoài: bỏ từng người (20 phần). Vòng trong: 5 phần theo người, để chọn mức làm trơn, hệ số phạt và ngưỡng.
- Mọi bước học, gồm chuẩn hóa, bảng tra và ngưỡng, chỉ dùng người ở phần huấn luyện của vòng đó.
- Thêm biến cho biết điểm đến từ nhóm nào, và báo riêng từng nhóm.
- Các mô hình lồng nhau: (a) tên âm; (b) thêm hai âm kề; (c) thêm vị trí trong câu; (d) thêm điểm detector; (e) thêm đặc trưng XAI. Câu hỏi về âm thanh là (d) trừ (b), không phải AUC của detector.
- Mọi kết quả ở bước này là thăm dò, kể cả khi p nhỏ.

### Bước 2: khóa
Commit code, bảng tra, mô hình rủi ro, ngưỡng, quy tắc loại, danh sách phép thử và mã băm, trước khi chấm nhóm dự trữ.

### Bước 3: mở nhóm dự trữ một lần

| Mã | Phép thử khẳng định, mỗi phép cho hai hệ | Đại lượng |
|---|---|---|
| K1 | Detector thêm thông tin ngoài lời câu | AUC trong cùng âm: (d) − (b) |
| K2 | Bằng chứng XAI giúp im lặng | AUGRC: (e) − (d), khi cả hai cùng biết lời câu |

- Holm trên 4 phép. Kiểm định đổi dấu hai phía theo người; với trên 20 người thì lấy mẫu ngẫu nhiên ít nhất 100.000 lần đổi dấu.
- Người đủ điều kiện: ít nhất 10 câu **và** ít nhất 100 cặp cùng âm. Theo số đếm nhãn có **21 người**. Báo thêm kết quả với cả 30 người.
- Độ mạnh: tôi bốc bớt câu của người test cho bằng cỡ của 21 người này. Độ lệch chuẩn của hiệu AUC trong cùng âm giữa hai hệ tăng từ 0,025 lên 0,045. Hiệu ứng nhỏ nhất phát hiện được là khoảng 0,03 ở α = 0,05 và 0,035–0,04 ở 0,05/4.
- Mức tăng thăm dò của K1 là 0,048 và 0,026. DirectMD vì vậy có cơ hội tốt, 7c19bf8 có thể thiếu độ mạnh. Phải ghi trước điều này.
- K2 có thể thiếu độ mạnh. Nếu bước 1 không thấy lợi, nên bỏ K2 và giảm họ còn 2 phép.
- Bốc lại cả người dev và người dự trữ cho khoảng tin cậy của K2.

### Cách tính AUC trong cùng âm
1. Chính: tính trong từng người, trọng số theo số cặp, rồi trung bình người.
2. Phụ: trung bình đều theo âm, chỉ các âm có ít nhất 10 lỗi và 10 đúng khi gộp người (19 âm ở test, 23 ở nhóm dự trữ), và ít nhất 3 mỗi loại trong ô người × âm.
3. Phụ: AUC cùng câu, cùng vị trí, khác người. Đây là số gần nhất với câu hỏi "hệ có nghe không".
4. Khoảng tin cậy: t theo người, và bootstrap chéo người × câu.
5. Luôn in số âm, số ô, số cặp, tỉ trọng âm lớn nhất, và kết quả khi bỏ /AH/.

### Được gọi là gì

| Phát biểu | Mức |
|---|---|
| Mọi kết quả trên EpaDB test, cũ và mới | Thăm dò, hoặc "định trước trên dữ liệu đã mở" |
| K1, K2 trên nhóm dự trữ, nếu khóa trước và mở một lần | Khẳng định, cho **người nói mới trong EpaDB, câu quen** |
| L2-ARCTIC tiếng Việt | Mô tả |
| Câu mới: 100 câu dự trữ của 27 người có lời không có ở dev | Mô tả |
| Bộ dữ liệu khác, tiếng mẹ đẻ khác, phòng hay micro thật | Không kiểm được |

## 8. Khuyến nghị

| # | Việc | Độ chắc |
|---|---|---|
| 1 | Thêm mốc lời câu (hai âm kề, vị trí trong câu) vào mọi bảng AUC | Cao |
| 2 | Sửa câu "thước đo sạch hơn cho việc nghe" ở Phase 4 | Cao |
| 3 | Ngừng gọi kết quả mới trên EpaDB test là khẳng định | Cao |
| 4 | Giữ kín nhóm dự trữ cho tới khi khóa; không agent nào được chấm thử, kể cả pilot | Cao |
| 5 | Dùng nhóm dự trữ cho K1 | Cao về tính hợp lệ, vừa về độ mạnh |
| 6 | Hạ kết luận B − C2 của 7c19bf8 xuống "phụ thuộc mô hình đã khớp" | Vừa |
| 7 | Báo cả khoảng bốc lại câu | Vừa |
| 8 | Kiểm xem lỗi /AH/ có phải chênh lệch từ điển không, chỉ dùng nhãn | Vừa |
| 9 | Chạy K2 | Thấp; chỉ khi bước 1 cho lý do |
