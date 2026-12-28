# Protocol: khóa trước khi chấm 30 người nói mới

Phiên bản `autonomous-1`, viết ngày 2026-12-28. Commit chứa file này là mốc khóa. Trước mốc đó chưa có người nào trong 30 người mới được hai hệ chấm, kể cả chạy thử; chỉ có số đếm nhãn và kiểm tra file đầu vào. Khóa lần đầu ở `d5fdfb4`; commit ngay sau đó chỉ sửa chú thích kiểu để qua `mypy` của CI, cũng trước khi mở.

## 1. Dữ liệu

| Phần | Người | Câu | Âm | Lỗi (thay / mất) | Vai trò |
|---|---|---|---|---|---|
| dev | 10 | 340 | 5.426 | 985 / 109 | Học mọi thứ: bảng lời câu, đầu học lại, mô hình rủi ro, ngưỡng chỗ nối |
| test | 10 | 353 | 5.698 | 904 / 75 | **Thăm dò.** Đã mở nhiều lần ở V2 và ở đây |
| mới | 30 | 722 | 11.428 | 1.553 / 192 | **Khẳng định, mở một lần** |

- Nhóm mới là vai `m3_stage1_train` trong manifest. Hai hệ đang xét chưa học họ: DirectMD học trên dev, 7c19bf8 học trên L2-ARCTIC. V2 đã dùng audio và nhãn của họ để kiểm giám khảo, chọn dải tần và làm giọng babble.
- 14 câu bị loại vì không có căn chỉnh M2. Không loại thêm câu nào sau khi thấy điểm.
- Người nói là đơn vị thống kê.

## 2. Tám phép thử khẳng định

Bốn câu hỏi, mỗi câu cho hai hệ. Hiệu chỉnh Holm trên cả 8. Ngưỡng 0,05, hai phía, đổi dấu theo người nói với 200.000 lần rút, seed 20270102 (p nhỏ nhất 0,000005). `results/xai_faithfulness_v2_autonomous/fresh/tests.json` là nơi duy nhất ra phán quyết.

| Mã | Câu hỏi | Đại lượng, tính trong từng người rồi lấy trung bình | Người đủ điều kiện |
|---|---|---|---|
| K1 | Audio có thêm thông tin ngoài lời câu không? | AUC trong cùng âm của (lời câu + điểm hệ) trừ của lời câu | ≥ 10 câu và ≥ 100 cặp cùng âm: 21 |
| K2 | Đổi audio của âm đích, giữ nguyên phần còn lại, điểm có đổi theo nhãn của audio đó không? | Logit khi nhận bản đọc sai trừ khi nhận bản đọc đúng, cùng âm, cùng người | ≥ 3 ô người × âm có hoán đổi khả thi với cả hai loại nguồn: 22 |
| K3 | Audio tiếng nói xung quanh có góp phần tách bản đọc sai khỏi bản đọc đúng của cùng âm không, **kể cả phần chỉ cho biết đang ở câu nào**? | Tổng Shapley của hai vùng ngữ cảnh trên hiệu logit (sai trừ đúng), nền `room_a` | ≥ 5 cặp: 27 |
| K4 | Biết lời câu có giúp quyết định khi nào nên im lặng không? | AUGRC của mô hình rủi ro có lời câu trừ của mô hình chỉ có khoảng cách tới ngưỡng (bản sạch và trung bình 5 bản nhiễu nhẹ) | như K1 |

**Cách đọc kết quả**

- "Được ủng hộ": p sau Holm < 0,05, đúng chiều (K1, K2 dương; K4 âm; K3 hai chiều, ghi rõ chiều).
- p sau Holm < 0,05 nhưng ngược chiều (K1, K2, K4): phát biểu bị **bác bỏ**.
- p sau Holm ≥ 0,05: **chưa kết luận được**, không phải "không có hiệu ứng".
- Không tính được: vẫn đếm trong 8, ghi "không tính được".
- Khoảng 95% khi bốc lại cả người lẫn câu được in cạnh p của K1 và K4. p chỉ nói về người mới đọc bộ câu này.
- Kết quả chỉ nói về **người nói mới của EpaDB đọc bộ câu quen**, với hai hệ này.
- K2 là can thiệp lên đầu vào của model. Nó không nói gì về nguyên nhân lỗi phát âm của người học.

**Điều kiện kèm bắt buộc cho K2 và K3: so ở cùng mức lời câu.** Bản đọc sai thường nằm trong chuỗi âm vốn dễ sai hơn (chênh lệch điểm lời câu +0,99 ở K2 và +0,92 ở K3 trên nhóm mới, tính từ nhãn). Vì vậy:

- Mỗi ô hoặc cặp có hiệu ứng e và chênh lệch lời câu g. Độ dốc b tính chung từ e và g đã trừ trung bình của từng người. Mỗi người nhận trung bình của e − b·g.
- Khoảng 95% bốc lại người 5.000 lần và tính lại b mỗi lần.
- Nếu khoảng này chạm 0 thì **không được nói** hiệu ứng "vượt ngoài lời câu", dù phép thử chính đạt.
- Giả định: quan hệ giữa e và g là đường thẳng và giống nhau ở mọi người. Bảng lời câu chỉ biết hai âm kề.

**Độ mạnh ước lượng trước.** K1 của 7c19bf8 có độ mạnh khoảng 0,9 ở mức 0,05/8 nếu độ lệch chuẩn giữ như test, khoảng 0,4 nếu tăng lên 0,045 vì mỗi người đọc ít câu hơn.

**K4 gần như đoán trước được** vì người mới đọc cùng bộ câu với dev. Coi nó là phép lặp lại, không phải phát hiện.

**Vì sao không có phép thử "bằng chứng XAI giúp im lặng".** Trên test, thêm đặc trưng bỏ vùng vào mô hình đã biết lời câu làm AUGRC đổi +0,0004 [−0,0002; 0,0009] ở DirectMD và −0,0002 [−0,0004; 0,0001] ở 7c19bf8. Không có lý do để kỳ vọng lợi ích, nên trên nhóm mới nó chỉ được ước lượng. Đặt trước: nếu khoảng 95% nằm trọn trong ±0,001 thì gọi là "không có lợi ích đáng kể với mô hình rủi ro đã khớp này". Mức này được chọn **sau** khi xem test, nơi cả hai khoảng đã nằm trọn bên trong. Nó bằng khoảng 31% lợi ích của lời câu ở DirectMD và 11% ở 7c19bf8.

## 3. Kết quả thăm dò trên test

10 người test. **Thăm dò**, không phải bằng chứng: các phép thử được chọn một phần nhờ những con số này. Lượt chạy: `population-dev-30d30d0b44f9`, `population-test-a122fc07b1ae`, `crossover-test-4900074aca10`, `coalitions-test-df67a75d856f`.

| | DirectMD | 7c19bf8 |
|---|---|---|
| K1 | +0,047 [0,031; 0,064] | +0,026 [0,008; 0,045] |
| K1, bốc lại cả câu | [0,028; 0,075] | [−0,002; 0,055] |
| K2 (logit) | +1,09 [0,70; 1,48] | +1,27 [0,78; 1,75] |
| K2, cùng mức lời câu | +0,78 [0,25; 1,35] | +0,85 [0,24; 1,55] |
| K3 (logit) | +1,93 [1,11; 2,76] | +0,89 [0,42; 1,35] |
| K3, cùng mức lời câu | +1,16 [0,44; 1,89] | +0,95 [0,11; 1,86] |
| K4 (AUGRC, thấp hơn là tốt hơn) | −0,0032 [−0,0047; −0,0016] | −0,0090 [−0,0117; −0,0064] |

Nhiễu và kênh trên test đang chạy lúc khóa. Phần đó chỉ mô tả, không có phép thử nào phụ thuộc vào nó.

## 4. Định nghĩa

**Mốc lời câu.** Tỉ lệ lỗi theo âm đích, rồi theo (âm trước, âm đích, âm sau), đếm trên dev. Làm trơn: 5 ca giả kéo tỉ lệ âm về tỉ lệ chung, 2 ca giả kéo tỉ lệ theo ngữ cảnh về tỉ lệ của âm. Ghép với điểm hệ bằng hồi quy logistic học trên dev, trong đó điểm lời câu và điểm DirectMD của mỗi người dev đến từ mô hình chưa thấy người đó. Âm chuẩn do M2 cung cấp nên phụ thuộc nhẹ vào audio; báo thêm kết quả trên câu dùng chuỗi phổ biến nhất.

**AUC trong cùng âm.** Tỉ lệ cặp (lỗi, đúng) cùng âm, cùng người, được xếp đúng thứ tự; hòa tính 0,5. Trọng số theo số cặp.

**Cặp và ô.** Chỉ dùng âm được nhãn "đúng" hoặc "thay thế", dài từ 40 ms.
- K3: cặp (sai, đúng) cùng âm, cùng người, khác câu; tối đa 10 cặp mỗi người, các âm thay phiên nhau; không dùng lại âm nào.
- K2: ô là một âm của một người có 2 bản sai và 2 bản đúng từ 4 bản thu. Trong tối đa 8 bản đầu mỗi nhãn, chọn bộ bốn có nhiều phép hoán đổi khả thi nhất theo độ dài. Điểm của hai hệ không tham gia.

**Vùng.** Âm đích; tiếng nói gần (≤ 100 ms); tiếng nói xa; khoảng lặng. Bỏ một vùng = thay bằng nền, nối mềm 5 ms, giữ mean và SD chuẩn hóa của bản gốc, chạy lại encoder.

**Nền.** Khoảng lặng của mọi người khác trong cùng phần, tối đa 3 giây mỗi người, lọc bỏ dưới 80 Hz, san đều theo 100 ms, đưa về mức khoảng lặng của chính bản thu (đo trên 80 Hz). Bốn cách điền: hai đoạn nền, nhiễu hồng, số 0.

**Hoán đổi.** Bản nguồn được co giãn giữ cao độ (tối đa 1,5 lần), về độ dài và RMS của chỗ nhận, nối mềm 5 ms. Vì vậy K2 **không** chứa phần thông tin nằm ở độ dài và mức to.

**Đối chứng của K2.** Audio của chính nó sau khi co giãn hai lần; cùng âm cùng nhãn; âm khác cùng loại; hoán đổi ở chỗ khác trong câu; cắt cứng.

**Bảng kiểm chỗ nối.** Chênh mức, phổ, tiếng tách và cao độ trong 20 ms hai bên. So với 5.086 ranh giới âm tự nhiên của dev. Ngưỡng đã khóa trong `results/xai_faithfulness_v2_autonomous/validity_thresholds.json`, giữ 95% ranh giới tự nhiên. Tỉ lệ bắt mẫu cố ý làm hỏng trên dev: âm to hơn 6 dB 52%, lệch 25 ms 77%, cắt dán từ chỗ khác 85%, câm hẳn 100%; không sửa gì 7%. K2 báo cả trước và sau khi lọc. Đạt bảng kiểm **không** có nghĩa là nghe tự nhiên.

**Mô hình rủi ro.** Hồi quy logistic trên dev như V2. Bản so sánh có khoảng cách tới ngưỡng và trung bình 5 bản nhiễu nhẹ; bản "có lời câu" thêm điểm lời câu theo chiều của quyết định. Quyết định là OP1 của hệ, không đổi. M4 không bị sửa.

## 5. Phân tích phụ, chỉ mô tả

- K1 khi bỏ /AH/, bỏ lỗi mất âm, chỉ câu có lời không có ở dev, đủ 30 người, và so cùng một vị trí trong câu giữa hai người.
- Đầu DirectMD học lại chỉ được nghe: âm đích, ngữ cảnh, nền, tất cả.
- K2 với bốn bộ lọc. K3 với bốn cách điền. Ảnh hưởng theo khoảng cách 40/100/200/400 ms. Nhiễu đặt riêng từng vùng.
- 37 điều kiện nhiễu và kênh trên mọi âm.
- Bootstrap bốc lại cả người và câu cho K1, K4.
- Chỉ chạy trên test, vì là câu hỏi về phương pháp chứ không về người nói: tiếng bíp cài sẵn, và mức khớp giữa IG với Shapley.

## 6. Quy tắc dừng và sửa

- Mỗi lượt chạy có manifest băm code, trọng số, audio, căn chỉnh, nhãn, nền, seed và thư viện. Đổi bất kỳ thứ gì sẽ ra lượt chạy mới với mã mới.
- Lỗi phần cứng (NaN, sập) thì chạy tiếp đúng lượt đó.
- Nếu tìm thấy lỗi code **sau** khi mở nhóm mới: sửa, chạy lại dưới mã mới, giữ kết quả cũ, ghi vào `change_log.md`, và hạ kết quả bị ảnh hưởng xuống "sau khi mở dữ liệu".
- Code tổng hợp cũng bị khóa: mỗi file kết quả ghi mã băm của code, và với nhóm mới code từ chối chạy khi `scripts/` còn thay đổi chưa commit.
- Không thêm phép thử khẳng định. Không đổi điều kiện của người nói.
