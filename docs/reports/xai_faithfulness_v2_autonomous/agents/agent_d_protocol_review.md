# Agent D: soát protocol trước khi khóa

Ngày 2026-12-28. Chỉ dùng CPU. Không chấm người mới nào; với nhóm mới tôi chỉ đọc nhãn, độ dài âm và lời câu.

## Kết luận: duyệt sau khi sửa

Phép tính K1–K4 đúng, và tôi không thấy rò rỉ người nói. Nhưng chưa nên khóa, vì ba lý do:
- **K2 và K3 lẫn với lời câu.** Bản đọc sai thường nằm trong chuỗi âm vốn dễ sai hơn. Phải khóa thêm phân tích tách phần này và sửa câu được phép nói.
- **Protocol còn chỗ hở.** Phần thăm dò trống, chưa nói gì khi kết quả có ý nghĩa nhưng ngược chiều, và số người của K2 ghi sai.
- **`test/abstention.json` là file cũ**, với "K4" mang nghĩa khác.

## Phải sửa trước khi khóa

### P1. K2 và K3 chưa tách "đọc sai" khỏi "chuỗi âm dễ sai" (nặng nhất)

`pairs.py:54-99` khớp âm và người nói, không khớp hai âm kề. Tôi tính điểm lời câu học từ dev, rồi lấy bản sai trừ bản đúng:

| | Test | Người mới (chỉ từ nhãn) |
|---|---|---|
| Cặp của K3 | +1,40; 10/10 người dương | +0,92; 27/27 người dương |
| Nguồn của K2 | +1,43; 10/10 người dương | +0,99; 22/22 người dương |

Đơn vị là log-odds. Chỉ khoảng 2–3% cặp K3 có cùng ba âm, và không cặp nào cùng câu. Nhãn vì vậy đi kèm chuỗi âm ở mọi người nói. Audio của âm đích mang dấu vết âm kề; audio ngữ cảnh mang chính các âm kề.

Ảnh hưởng ước lượng trên test (logit, trung bình người nói, khoảng 95%):

| | Tất cả | Tại chênh lệch lời câu bằng 0 |
|---|---|---|
| K2 DirectMD | +1,09 [0,70; 1,48] | +0,78 [0,40; 1,16] |
| K2 7c19bf8 | +1,27 [0,78; 1,75] | +0,85 [0,43; 1,27] |
| K3 DirectMD, số thay thế | +1,70 [1,46; 1,94] | +0,73 [0,50; 0,96] |
| K3 7c19bf8, số thay thế | +0,54 [0,19; 0,90] | +0,21 [−0,15; 0,56] |

- "Số thay thế" là Shapley hai người chơi (đích, ngữ cảnh) từ lượt `population`, với khoảng lặng giữ nguyên, trên mọi cặp khả dĩ. Đó **không phải** K3 thật.
- Cột phải dùng một độ dốc chung trong từng người. Khoảng tin cậy coi độ dốc là đã biết. Bốc lại người và tính lại độ dốc thì khoảng của K2 rộng hơn: [0,24; 1,34] và [0,23; 1,54].
- K2 giữ khoảng 70%. K3 mất hơn một nửa, và với 7c19bf8 thì không còn rõ.
- Một dấu hiệu khác trong `test/crossover.json`: khi hai bản có cùng loại âm kề, K2 của 7c19bf8 chỉ còn +0,33 [−0,36; 1,03]. DirectMD vẫn +1,34 [0,89; 1,79]. Tập con này nhỏ hơn nên cũng kém chắc hơn.

**Sửa:**
1. Giữ K1–K4 và 8 phép thử. Khóa thêm một phân tích phụ bắt buộc cho K2 và K3: hiệu ứng tại chênh lệch lời câu bằng 0, in cạnh kết quả chính. Công thức: với mỗi ô (K2) hoặc cặp (K3) lấy hiệu ứng e và chênh lệch lời câu g; độ dốc b tính chung từ e và g đã trừ trung bình của từng người; mỗi người nhận trung bình của e − b·g; khoảng tin cậy bốc lại người và tính lại b mỗi lần.
2. Ghi trước: nếu khoảng của phân tích này chạm 0 thì không được nói hiệu ứng "vượt ngoài lời câu".
3. Đổi câu hỏi K3 thành: "Audio xung quanh có góp phần tách hai bản đọc không, **kể cả phần chỉ cho biết đang ở câu nào**?"

### P2. `test/abstention.json` không khớp code hiện tại

File ghi lúc 11:10, code sửa lúc 11:11. Trong file, `K4` là "thêm đặc trưng bỏ vùng" (+0,0004 và −0,0002), không phải "thêm lời câu". `confirm.py:54` sẽ dừng vì thiếu `removal_beyond_text`; nếu không dừng, dòng 25 sẽ lấy nhầm số này cho K4. `write_once` cũng từ chối ghi đè.

**Sửa:** đưa file cũ sang tên khác, chạy lại, rồi chạy trọn `confirm --part test` trước khi khóa. Đây cũng là lần chạy thử cả chuỗi.

### P3. Quy tắc quyết định còn thiếu trường hợp

- `confirm.py:35` có kết quả "contradicted"; protocol không nhắc tới. **Sửa:** thêm "p sau Holm < 0,05 nhưng ngược chiều: bác bỏ phát biểu".
- Chưa nói gì khi một phép không tính được. `confirm.py:39` đọc `r["p"]` và sẽ sập. **Sửa:** phép đó vẫn được đếm trong 8, ghi "không tính được"; code dùng NaN và `verdict` phải xét NaN trước (hiện `NaN >= 0,05` là sai nên sẽ rơi xuống nhánh "supported" hoặc "contradicted").
- Chưa ghi seed của phép đổi dấu và tên file quyết định. **Sửa:** ghi seed 20270102 (`stats.py:17`) và `fresh/tests.json` là nơi duy nhất ra phán quyết.

### P4. Số người của K2 là 22, không phải 23

23 người có ít nhất 3 ô. Code đòi ít nhất 3 ô **có hoán đổi khả thi với cả hai loại nguồn** (`results_edits.py:215-218`, `292`), và chỉ 22 người đạt. K1/K4 (21) và K3 (27) khớp.

**Sửa:** ghi 22 và ghi đúng quy tắc của code.

### P5. Khóa bằng commit nhưng code phân tích không bị kiểm

- `results_population.py`, `results_edits.py`, `confirm.py` không nằm trong manifest của lượt chạy. File kết quả cũng không ghi commit.
- `confirm.py` và phần sửa của K2, K3, K4 chưa được commit.
- `results_population.py:359-360` không kiểm lượt chạy có đúng phần dữ liệu không; `results_edits.py:369` thì có.

**Sửa:** commit tất cả cùng protocol. Ghi `git_state()` vào mỗi file kết quả. Với `--part fresh`, dừng nếu cây làm việc chưa sạch. Kiểm phần dữ liệu của cả hai lượt.

### P6. Điền mục 3 của protocol

`@@EXPLORE@@` còn trống. Khóa khi mục này trống thì sau này không phân biệt được điều đã biết trước với điều mới thấy. Cần đủ K1–K4 trên test, gồm K3 từ lượt `coalitions`.

## Nên sửa, không chặn việc khóa

- **N1. K1 của 7c19bf8 so hai tập âm hơi khác nhau.** `results_population.py:125-136` bỏ âm không có điểm ở một vế, giữ ở vế kia. Trên test có 2 âm như vậy, cả hai là lỗi: K1 là +0,0270, còn +0,0263 khi dùng cùng tập âm. Nhóm mới có 26 âm ngắn hơn 25 ms nên có thể lệch hơn. Sửa một dòng: chỉ dùng âm mà cả hai điểm đều có.
- **N2. K4 có thêm hai thứ, không phải một.** Mô hình đầy đủ có cả `margin` và lời câu; mô hình so sánh chỉ có `mean_margin`. Trên test cột thừa hầu như không đổi gì (bảng dưới). Nên so với `margin + mean_margin`, hoặc ghi rõ.
- **N3. Khoảng của "không có lợi ích" bỏ qua việc mô hình rủi ro chỉ học từ 10 người dev.** Nên thêm bootstrap bốc lại cả người dev.
- **N4. Ghi trước độ mạnh.** K1 của 7c19bf8: nếu độ lệch chuẩn giữ như test (0,027), độ mạnh ở mức 0,05/8 khoảng 0,9; nếu tăng lên 0,045 vì ít câu hơn thì khoảng 0,4. Đây là ước lượng bằng kiểm định t.
- **N5. p chỉ nói về người mới đọc bộ câu này.** Khi bốc lại cả câu, khoảng K1 của 7c19bf8 trên test đã chạm 0 (−0,002 đến 0,055). Phải in khoảng này cạnh p.

## Trả lời năm câu hỏi

**1. Code có đúng protocol không?** Có, trừ P4 và N1.
- Bảng lời câu trên dev bỏ chính người được chấm. Chuẩn hóa và hồi quy chỉ học từ dev. Nhóm mới không tham gia bước học nào.
- Dấu, cách ghép cặp và cách trung bình của cả bốn đại lượng đúng.
- `crossed_cells` chọn theo độ dài, không theo điểm. Hệ quả: K2 chỉ nói về bản sai và bản đúng dài gần bằng nhau. Mức co giãn của hai loại nguồn gần như nhau (0,19 và 0,18 theo log trên nhóm mới).
- Nền và babble dùng chung giữa các người nói, nên họ không độc lập tuyệt đối. Tôi cho là không đáng kể, chưa đo.

**2. Phép thử có chặt không?** Có, sau P3. Holm trên cả 8 nay nằm trong `confirm.py:38-40`, đọc cả bốn file kết quả. Trước file này chưa có chỗ nào gộp. Đổi dấu cần giả định hiệu số đối xứng quanh 0.

**3. Tính lại K1 và K4 trên test.** Khớp file kết quả tới 5 chữ số; K4 đối chiếu với `changes: base minus mean_margin`.

| | DirectMD | 7c19bf8 |
|---|---|---|
| K1 | +0,0474 [0,0313; 0,0635], p 0,002 | +0,0270 [0,0080; 0,0460], p 0,016 |
| K1 khi mốc biết cả vị trí trong đúng câu | +0,0455 [0,0285; 0,0625] | +0,0253 [0,0061; 0,0446] |
| K4 | −0,0032 [−0,0049; −0,0015], p 0,004 | −0,0091 [−0,0117; −0,0064], p 0,002 |
| K4 khi mốc cũng có `margin` | −0,0032 [−0,0047; −0,0016] | −0,0090 [−0,0117; −0,0064] |
| Riêng cột `margin` thừa | −0,0001 [−0,0005; 0,0003] | −0,0000 [−0,0001; 0,0000] |

K4 vì vậy công bằng về thực chất.

**4. Được nói gì?**

| | Nếu được ủng hộ | Không được nói |
|---|---|---|
| K1 | Điểm của hệ có thông tin mà bảng ba âm không có | "Hệ nghe đúng chỗ"; "đúng với câu mới" |
| K2 | Đổi audio của âm đích làm điểm đổi theo loại bản đọc | "Hệ nhận ra lỗi phát âm", nếu chưa có phân tích P1; mọi điều về độ dài, mức to, lỗi mất âm |
| K3 | Audio xung quanh góp phần tách hai bản đọc | "Hệ dùng ngữ cảnh để nghe lỗi". Có thể nó chỉ nhận ra đang ở câu nào |
| K4 | Bảng lời câu giúp tìm quyết định sai của hệ, với câu quen | "XAI giúp im lặng"; "hệ biết khi nào mình không chắc" |

- Không đạt ý nghĩa nghĩa là chưa kết luận được, cho cả bốn.
- K3 âm nghĩa là ngữ cảnh kéo hai bản đọc lại gần nhau. Nó không có nghĩa là ngữ cảnh vô ích.
- K4 gần như đoán trước được vì người mới đọc cùng bộ câu. Nên coi nó là phép lặp lại, không phải phát hiện.

**5. Mức ±0,001 AUGRC.** Chấp nhận được, vì khóa trước và đòi cả khoảng 95% nằm trong. Cần ghi thêm:
- Mức này chọn sau khi xem test, và cả hai khoảng trên test đã nằm trọn bên trong.
- 0,001 là khoảng 31% lợi ích của lời câu ở DirectMD, 11% ở 7c19bf8.
- Kết luận chỉ cho mô hình rủi ro đã khớp này, từng hệ một, không hiệu chỉnh nhiều phép so.

## Đã kiểm

- Đọc các file code được giao và các hàm V2 mà chúng gọi (Shapley, AUGRC, Holm, thay âm).
- Tính lại K1 và K4 cho cả hai hệ bằng code tự viết. Hai thứ lấy từ repo: đầu DirectMD học lại trên dev và ngưỡng OP1.
- Tính lại K2 trên test từ bản ghi thô (107 ô), khớp `crossover.json` tới 4 chữ số.
- Đếm lại người đủ điều kiện trên nhóm mới.
- Chạy 27 test của ba file `stats`, `design`, `results`: đạt.

## Chưa kiểm

- K3 thật: lượt `coalitions` trên test chưa xong khi tôi soát.
- Khoảng bootstrap người × câu: đọc code, không tính lại.
- `corruption`, `attribution`, `planted`, ngưỡng chỗ nối, và audio nghe ra sao.
- Lời khẳng định "chưa ai chấm 30 người mới": lần này tôi không tìm lại.
- Code đang được sửa trong lúc tôi soát (`data.py`, `publish.py`). Nhận xét áp dụng cho bản lúc khoảng 11:15.
