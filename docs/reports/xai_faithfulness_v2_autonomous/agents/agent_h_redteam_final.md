# Agent H: phản biện độc lập, lần 2 (sau khi mở nhóm mới)

Ngày 2026-12-28. Tôi là agent AI, không phải người. Chỉ dùng CPU, code tự viết, đọc bản ghi thô đã niêm phong. Mọi phân tích ngoài tám phép thử là **hậu nghiệm**, chỉ để thử phá kết luận.

## Kết luận

- **Tám phán quyết đứng vững.** K1–K4 của cả hai hệ và Holm tính lại đều khớp. Không thấy rò rỉ, không thấy dấu hiệu nhóm mới bị chấm trước khi khóa.
- **Tám trên tám không quá lạ:** cùng tám phép này đã cùng chiều trên test, và K4 được đoán trước.
- **Không có lỗi nghiêm trọng.** Có ba chỗ báo cáo nói mạnh hơn bằng chứng (F1, F2, F3), phải sửa câu chữ.
- **K2 là kết quả chắc nhất.** Kém chắc nhất là độ lớn của K1 và phần "vượt ngoài lời câu" của K3 ở DirectMD.

## Phải sửa

### F1. Mức tăng 0,041 và 0,030 của K1 phần lớn do bảng lời câu chỉ học từ 10 người. Mức: cao

`final_report.md:9-10, 19, 100`; `claims_audit.md:22`; `evidence.py:79`.

Tôi giữ nguyên cách ghép, chỉ thêm người nói khác (test và nhóm mới, luôn bỏ người đang chấm) vào bảng đếm:

| Bảng lời câu | AUC lời câu | DirectMD thêm | 7c19bf8 thêm |
|---|---|---|---|
| Ba âm, 10 người dev (protocol) | 0,741 | +0,041 [0,031; 0,051] | +0,030 [0,013; 0,047] |
| Ba âm, 20 người | 0,769 | +0,023 [0,015; 0,031] | +0,025 [0,010; 0,040] |
| Ba âm, 30 người | 0,784 | +0,017 [0,011; 0,024] | +0,018 [0,004; 0,031] |
| Ba âm, khoảng 50 người | 0,797 | +0,014 [0,006; 0,022] | +0,014 [0,001; 0,027] |
| Thêm vị trí trong đúng câu, khoảng 50 người | 0,801 | +0,010 [0,003; 0,018] | +0,012 [−0,002; 0,025] |

- Mức tăng còn khoảng một phần tư đến một nửa. Với 7c19bf8 ở dòng cuối, khoảng chạm 0.
- Bảng đếm lúc đó đạt 0,80, cao hơn DirectMD một mình (0,762).
- K1 không sai: nó hỏi về bảng học từ dev. Nhưng 0,041 không phải "lượng thông tin từ audio".
- Phát biểu định tính vẫn đúng. Ở **cùng một vị trí của cùng một câu**, nơi lời câu không giúp được, điểm bản sai vẫn cao hơn: +0,86 [0,64; 1,08] và +1,76 [1,48; 1,99] logit (đã trừ mức riêng của người nói và vị trí).

**Sửa:** ở kết luận 2 và K1, thêm: "Mức tăng phụ thuộc bảng đếm học từ bao nhiêu người. Với bảng từ khoảng 50 người (hậu nghiệm) còn +0,014 và +0,014; thêm vị trí trong câu còn +0,010 và +0,012, khoảng của 7c19bf8 chạm 0." Dòng 100 nên đưa số này thay cho "có thể giải thích thêm".

### F2. Phần ngữ cảnh "vượt ngoài lời câu" của DirectMD chưa chắc. Mức: vừa đến cao

`final_report.md:12, 24`; `stats.py:101-119`.

Hiệu chỉnh đường thẳng dùng điểm lời câu ước lượng từ 10 người. Điểm có nhiễu làm độ dốc nhỏ đi, nên có thể trừ chưa đủ.

| K3 ở cùng mức lời câu | DirectMD | 7c19bf8 |
|---|---|---|
| Như protocol | +0,53 [0,23; 0,85] | +0,56 [0,18; 0,93] |
| Biết từ và vị trí trong từ (dev) | +0,40 [0,06; 0,74] | +0,52 [0,14; 0,90] |
| Biết vị trí trong câu, 49 người khác | +0,57 [0,24; 0,88] | +0,53 [0,15; 0,94] |
| Sửa nhiễu bằng biến công cụ, thang dev | +0,46 [0,14; 0,80] | +0,50 [0,12; 0,91] |
| Sửa nhiễu bằng biến công cụ, thang 49 người | +0,22 [−0,22; 0,60] | +0,47 [0,06; 0,90] |
| Chỉ cặp có chênh lệch lời câu ≤ 0 | −0,43 [−0,90; 0,03] | +0,49 [−0,29; 1,26] |
| Cùng vị trí, cùng câu (số thay thế, mọi âm) | +0,22 [−0,02; 0,40] | +0,45 [0,24; 0,62] |

- Dòng cuối là Shapley hai người chơi từ lượt `population`, giữ khoảng lặng. Đó không phải K3 thật, nhưng là cách kiểm soát lời câu chặt nhất. Khi chỉ trừ tên âm và người nói, cùng số này là +1,09 ở DirectMD.
- Dòng "≤ 0" có chênh lệch lời câu trung bình âm, nên giá trị âm vẫn hợp với mô hình đường thẳng.
- Với 7c19bf8, phần còn lại ổn định hơn.

**Sửa:** kết luận 4 nên viết: "Với DirectMD, phần lớn phần này đi kèm việc biết đang ở chuỗi âm nào. Ở cùng mức lời câu còn 0,53 theo cách tính đã khóa; các cách kiểm soát chặt hơn (hậu nghiệm) cho 0,2 đến 0,6 và có cách chạm 0." Quy tắc đã khóa vẫn cho phép câu "vượt ngoài lời câu"; chỉ cần ghi kèm độ nhạy này.

### F3. "DirectMD thua xa" so logit của hai hệ. Mức: vừa

`final_report.md:46` so +4,0 với +1,4 logit rồi kết luận "thua xa". Dòng 104 của chính báo cáo nói logit hai hệ không so trực tiếp được.

Tôi tính lại bằng tỉ lệ bị báo lỗi ở OP1, trên bản nhận đọc đúng (chỉ xét ngưỡng, không xét quyền phủ quyết của M4):

| | Nguyên bản | Nhận bản đọc sai cùng âm | Nhận một âm khác hẳn |
|---|---|---|---|
| DirectMD | 26% | 47% | 44% |
| 7c19bf8 | 32% | 47% | 70% |

**Sửa:** bỏ "thua xa", dùng bảng này. Ý chính vẫn đúng và rõ hơn: DirectMD không báo lỗi âm khác hẳn nhiều hơn bản đọc sai cùng âm.

### F4. K2 và K3 chưa có khoảng bốc lại câu. Mức: vừa

`final_report.md:20, 27`. Chỉ K1 và K4 được in khoảng này. Tôi bốc lại cả người và câu cho K3 (cách thận trọng, vì mỗi cặp dùng hai câu): DirectMD [0,32; 2,20], 7c19bf8 **[−0,29; 1,94]**.

**Sửa:** ghi dưới bảng: "Khoảng của K2 và K3 chỉ tính theo người nói. Khi bốc lại cả câu (hậu nghiệm), K3 của 7c19bf8 chạm 0."

### F5. Lợi ích "không đáng kể" của đặc trưng bỏ vùng không đúng trên cả 30 người. Mức: vừa

`final_report.md:76`. Trong `abstention.json`, `removal_beyond_text_all_speakers` của DirectMD là +0,0009 [0,0004; 0,0014], vượt mức 0,001 theo hướng **tệ hơn**. Kết luận "không có lợi ích" vẫn đúng, "nằm trong ±0,001" thì chỉ đúng cho 21 người.

**Sửa:** thêm số này. Nên nói "không có lợi, có thể hơi hại" ở DirectMD.

## Nên sửa, không bắt buộc

- **`final_report.md:9`**: AUC lời câu là 0,7415. Báo cáo ghi 0,742, `tables_fresh.md` ghi 0,741. Thống nhất thành 0,741.
- **`final_report.md:65`**: 7c19bf8 "dấu dương nhưng độ lớn tùy cách điền". Hai trong bốn khoảng chạm 0 (nền thứ hai và nhiễu hồng). Nên viết "chưa rõ".
- **`claims_audit.md:31-33`**: tiêu đề ghi mười cụm, danh sách có chín.
- **Cờ `dirty: true`** trong manifest của mọi lượt trên nhóm mới chưa được giải thích. Code khớp commit (xem dưới); phần bẩn là file ngoài code. Nên ghi một câu trong `reproducibility.md`.
- **`provenance.py:141`** chỉ chặn khi `scripts/` còn thay đổi; `modules/m3` và `modules/m4` cũng được import. Mã băm vẫn bao gồm chúng, nên thay đổi sẽ bị lộ nhưng không bị chặn. Lần này không ảnh hưởng.

## Lỗi code

Không tìm thấy lỗi code nào làm sai một con số đã báo cáo.

## Nguồn gốc

| Kiểm | Kết quả |
|---|---|
| Khóa lần đầu / sửa kiểu | 11:27:10 / 11:29:06 |
| Lượt đầu tiên trên nhóm mới | 11:32:33, sau cả hai commit |
| Code của bốn lượt trên nhóm mới | 119–122 file, tất cả khớp `2c92a82` |
| `d5fdfb4` → `2c92a82` | Chỉ chú thích kiểu, đổi tên biến, một câu trong protocol. Không đổi phép tính |
| Protocol sau khi mở | Không đổi |
| Mã lượt chạy và niêm phong | Khớp ở cả tám lượt đã xong; chấm lại lệch 0 |
| Mã code tổng hợp trong năm file JSON | Khớp code đã commit |
| Nhóm mới trong dữ liệu học | Checkpoint 7c19bf8: 0 câu EpaDB. Ngưỡng OP1, OP2: chỉ 10 người dev |
| Điểm cũ của nhóm mới | Không thấy. Cache `paper2/population_*.jsonl` có nhắc tên họ, nhưng 0 bản ghi là của họ |

Tôi không thể loại trừ một lượt chạy đã bị xóa trước khi khóa. Nhật ký thay đổi chỉ ghi các lượt test bị xóa.

## Số tính lại

| | Báo cáo | Tôi tính |
|---|---|---|
| K1 DirectMD | +0,0408, p 0,000005 | +0,0408, p 0,000001 |
| K1 7c19bf8 | +0,0300, p 0,0017 | +0,0300, p 0,0016 |
| K2 DirectMD | +1,0634; cùng lời câu 1,008 [0,619; 1,503] | +1,0634; 1,008 [0,620; 1,503] |
| K2 7c19bf8 | +1,2017; 1,056 [0,620; 1,493] | +1,2017; 1,056 [0,629; 1,469] |
| K3 DirectMD | +1,2553; 0,528 [0,237; 0,830] | +1,2553; 0,528 [0,230; 0,849] |
| K3 7c19bf8 | +0,7564; 0,558 [0,178; 0,937] | +0,7564; 0,558 [0,181; 0,933] |
| K4 DirectMD | −0,0021, p 0,0040 | −0,0021, p 0,0041 |
| K4 7c19bf8 | −0,0053, p 0,00001 | −0,0053, p 0,000002 |
| Holm, tám phép | | Khớp |

p của tôi dùng 1.000.000 lần rút và seed khác, nên p nhỏ nhất thấp hơn. Đầu DirectMD học lại trên dev (cần cho K1, K4) và ngưỡng OP1 lấy từ code của repo; phần còn lại tự viết.

## Các cách phá đã thử mà không phá được

| Giả thuyết | Kết quả |
|---|---|
| K2 do chỗ nối hoặc co giãn khác nhau giữa nguồn sai và đúng | Tỉ lệ qua kiểm lệch 0,73–0,82, mức co giãn lệch 0,017 (log). Trừ sáu biến về chỗ nối và co giãn: 0,99 → 0,97 và 1,18 → 1,15 |
| K2 do lời câu | 0,89–1,14 với mọi bảng (câu, từ, năm âm, 49 người, bậc ba) |
| K2 chỉ có ở một loại bản nhận | Có ở cả bản nhận sai (1,11; 0,70) và đúng (0,86; 1,13) |
| Một người nói quyết định | Bỏ từng người: K2 ≥ 0,91 và 1,09; K3 ≥ 1,21 và 0,69; K1 ≥ 0,038 và 0,027 |
| Một âm quyết định | Bỏ từng âm: K2 ≥ 0,85 và 0,94; K3 ≥ 1,14 và 0,66; K1 ≥ 0,035 và 0,027 |
| Do /AH/, /T/, /D/ | Bỏ cả ba: K1 +0,043 và +0,060; K2 +1,19 và +1,26; K3 +1,17 và +0,88. Đều trên 0 |
| Nền dùng chung giữa người nói | K3 với nhiễu hồng và số 0, không dùng nền chung: 1,32–1,38 và 0,72–0,83 |

Với cặp có chênh lệch lời câu gần 0 (dưới 0,5), K2 của 7c19bf8 là +0,52 [−0,20; 1,25]. Tập này chỉ có 52 ô nên không kết luận được.

## Phát biểu bị cấm

Không thấy cụm nào trong chín cụm được dùng ở dạng khẳng định trong `final_report.md`. Các số khác trong `final_report.md` và `claims_audit.md` tôi đối chiếu với JSON đều khớp, trừ các điểm nêu trên.

## Chưa kiểm

- Phase 1 và Phase 4 (đang chạy, còn @@), kể cả lượt `corruption` trên nhóm mới và test.
- Khoảng bốc lại người × câu cho K2; tôi cũng không tính lại khoảng này của K1 và K4.
- Đầu học lại "chỉ nghe một phần" và năm seed: chỉ đối chiếu với JSON.
- Các số V2 trong `claims_audit.md`, trừ những gì tôi đã kiểm ở lần 1.
- Không nghe audio, không chấm lại bằng GPU.
- Chỉ chạy lại 28 test của ba file `stats`, `design`, `results`: đạt.

Script tạm nằm trong `.tmp/redteam2/`.
