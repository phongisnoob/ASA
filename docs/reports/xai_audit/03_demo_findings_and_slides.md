# 03. Kết quả audit XAI và dàn ý 6 slide

**Câu hỏi của thầy:** model chấm đúng, nhưng nó dựa vào đúng thông tin, hay chỉ học đặc trưng của dữ liệu? Ví dụ: chấm âm `/s/` sai vì tiếng ồn xung quanh chứ không phải vì chính đoạn `/s/`.

## Paper 2 Executive Summary (v2)

Ba hệ: `DirectMDHead` và `7c19bf8` trên encoder đóng băng, `Zero-VN` tinh chỉnh toàn bộ encoder. Thiết kế và ngưỡng chốt trước khi chạy ở mục 8 của `02_method_design_on_asa.md`. Bảng đầy đủ: `paper2_tables.tex`. Số trong ngoặc vuông là khoảng tin cậy 95%.

> **Đính chính sau v4** (`04_controls_and_mitigation.md`): với đối chứng cùng encoder, phát hiện 2 **không** phải tác động của việc tinh chỉnh, và con số của nó phụ thuộc mạnh vào cách che. Phát hiện 3 đúng cho babble 10 dB khi so với bản đóng băng cùng encoder, nhưng không đúng cho mọi loại nhiễu. Các số v2 dưới đây được giữ nguyên.

**Năm phát hiện chính**

1. **Nhiễu chồng lên lời nói gây hại nhiều hơn hẳn việc đổi khoảng lặng.** Đổi khoảng lặng làm đảo 1,0% đến 2,0% quyết định; babble 10 dB làm đảo 5,1% đến 13,0%. Phần lớn tác hại đến từ nhiễu nằm trên lời nói, không phải từ nhiễu trong khoảng lặng.
2. **Zero-VN phụ thuộc vào lời nói xa nhiều hơn `7c19bf8`, xét tương đối với âm đích, khi che bằng nhiễu hồng.** Tỉ lệ ca mà lời nói cách âm đích trên 100 ms tác động mạnh hơn chính âm đích là 65,0% ở Zero-VN so với 28,5% ở `7c19bf8` (L2-ARCTIC); hiệu 36,5 điểm phần trăm [28,0; 45,0], EpaDB 29,0 [20,7; 37,1].
3. **Zero-VN mất AUC nhiều hơn `7c19bf8` ở babble 10 dB:** hiệu ΔROC-AUC -0,020 [-0,026; -0,013] trên L2-ARCTIC và -0,047 [-0,062; -0,033] trên EpaDB.
4. **`/s/`: giả thuyết dải tần chỉ đúng một nửa.** Dải 0–1 kHz đẩy điểm về "sai" ở lỗi hữu thanh hóa và xóa âm mạnh hơn ở lỗi thay bằng âm vô thanh, trên cả ba hệ. Nhưng ở lỗi vô thanh, dải quyết định là 2–4 kHz, không phải 4–8 kHz như dự đoán.
5. **`DirectMDHead` giữ AUC tốt nhất dưới nhiễu, nhưng vẫn mất cảnh báo.** Ở babble 10 dB trên EpaDB, 30,1% cảnh báo lỗi biến mất.

**Đổi khoảng lặng và thêm nhiễu (toàn bộ âm, OP2)**

| Chỉ số | L2, DirectMD | L2, 7c19bf8 | L2, Zero-VN | EpaDB, DirectMD | EpaDB, 7c19bf8 | EpaDB, Zero-VN |
|---|---|---|---|---|---|---|
| ROC-AUC, sạch | 0,899 | 0,888 | 0,832 | 0,910 | 0,767 | 0,869 |
| Đảo quyết định, đổi khoảng lặng (%) | 1,5 [1,4; 1,7] | 2,0 [1,8; 2,2] | 1,5 [1,3; 1,7] | 1,4 [1,1; 1,7] | 1,0 [0,7; 1,2] | 1,2 [0,9; 1,5] |
| Mất cảnh báo, đổi khoảng lặng (%) | 4,9 [4,1; 5,9] | 4,2 [3,5; 4,8] | 7,3 [6,1; 8,4] | 10,4 [8,0; 12,8] | 6,9 [4,4; 9,7] | 6,2 [3,7; 8,6] |
| ΔROC-AUC, nhiễu hồng 20 / 15 / 10 dB | -0,002 / -0,005 / -0,014 | -0,007 / -0,016 / -0,034 | -0,014 / -0,027 / -0,054 | -0,001 / -0,004 / -0,008 | -0,003 / -0,005 / -0,018 | -0,009 / -0,018 / -0,035 |
| Đảo quyết định, nhiễu hồng 10 dB (%) | 5,9 [5,6; 6,2] | 9,7 [9,2; 10,2] | 8,2 [7,7; 8,7] | 3,7 [3,2; 4,1] | 4,8 [4,2; 5,4] | 5,9 [5,2; 6,6] |
| Mất cảnh báo, nhiễu hồng 10 dB (%) | 10,0 [8,9; 11,2] | 18,4 [17,3; 19,7] | 31,9 [29,7; 34,1] | 20,9 [17,7; 24,3] | 25,3 [21,0; 29,7] | 24,1 [20,1; 28,2] |
| ΔFRR, nhiễu hồng 10 dB (điểm %) | 2,3 [2,1; 2,6] | 3,8 [3,3; 4,3] | 2,6 [2,2; 3,1] | 0,1 [-0,3; 0,4] | 2,2 [1,6; 2,9] | 2,9 [2,1; 3,6] |
| Kết luận, nhiễu hồng 20 / 15 / 10 dB | bền / bền / chưa rõ | bền / bền / dễ hỏng | bền / dễ hỏng / dễ hỏng | bền / bền / chưa rõ | bền / bền / chưa rõ | bền / chưa rõ / dễ hỏng |
| ΔROC-AUC, babble 20 / 15 / 10 dB | -0,006 / -0,012 / -0,025 | -0,007 / -0,014 / -0,033 | -0,008 / -0,019 / -0,052 | -0,005 / -0,009 / -0,019 | -0,014 / -0,028 / -0,044 | -0,026 / -0,050 / -0,091 |
| Đảo quyết định, babble 10 dB (%) | 6,8 [6,5; 7,2] | 10,2 [9,8; 10,7] | 11,8 [11,1; 12,5] | 5,1 [4,5; 5,7] | 7,9 [7,1; 8,6] | 13,0 [11,9; 14,1] |
| Mất cảnh báo, babble 10 dB (%) | 16,1 [14,8; 17,6] | 17,3 [16,2; 18,5] | 25,3 [23,2; 27,3] | 30,1 [26,2; 34,0] | 28,0 [23,2; 32,6] | 25,1 [21,2; 29,0] |
| ΔFRR, babble 10 dB (điểm %) | 2,3 [2,0; 2,6] | 4,5 [4,1; 5,0] | 6,7 [6,1; 7,3] | 0,3 [-0,1; 0,8] | 5,0 [4,1; 5,9] | 9,6 [8,4; 10,7] |
| Kết luận, babble 20 / 15 / 10 dB | bền / bền / dễ hỏng | bền / bền / dễ hỏng | bền / chưa rõ / dễ hỏng | chưa rõ / chưa rõ / chưa rõ | chưa rõ / chưa rõ / dễ hỏng | dễ hỏng / dễ hỏng / dễ hỏng |
| Đảo, babble 10 dB chỉ trên lời nói / chỉ trong khoảng lặng (%) | 6,7 / 2,3 | 10,4 / 2,8 | 11,1 / 2,3 | 4,7 / 2,3 | 6,8 / 2,0 | 12,5 / 3,1 |

- Nhiễu không chỉ xóa cảnh báo mà còn sinh báo nhầm, nên recall có thể **tăng** dù AUC giảm. Ví dụ ở babble 10 dB, ΔFRR của Zero-VN là +6,7 điểm % trên L2-ARCTIC và +9,6 trên EpaDB. Vì vậy ô "Recall at OP2" của Hình 4 có thể đi lên khi ROC-AUC đi xuống; đừng đọc recall một mình.
- Luật kết luận: "bền" và "dễ hỏng" cần khoảng tin cậy nằm hẳn về một phía của ngưỡng; còn lại là "chưa rõ".

**Độ trung thực và ngữ cảnh (200 âm mỗi bộ, chọn theo tầng)**

| Chỉ số | L2, DirectMD | L2, 7c19bf8 | L2, Zero-VN | EpaDB, DirectMD | EpaDB, 7c19bf8 | EpaDB, Zero-VN |
|---|---|---|---|---|---|---|
| Mass_in ±40 ms (IG), gấp mấy lần ngẫu nhiên | 7,28 [6,83; 7,76] | 6,62 [6,16; 7,06] | 5,15 [4,82; 5,45] | 6,50 [6,14; 6,87] | 5,93 [5,59; 6,28] | 4,75 [4,44; 5,05] |
| Pointing ±40 ms (%) | 93,0 [89,0; 96,2] | 88,0 [83,2; 92,1] | 77,5 [71,4; 83,2] | 93,0 [89,6; 96,2] | 91,0 [87,4; 94,7] | 80,0 [74,5; 85,1] |
| Rò rỉ vào khoảng lặng (IG), gấp mấy lần ngẫu nhiên | 1,16 [1,08; 1,24] | 1,17 [1,09; 1,25] | 0,94 [0,88; 1,01] | 0,52 [0,49; 0,55] | 0,51 [0,49; 0,54] | 0,39 [0,37; 0,41] |
| Comprehensiveness trừ ngẫu nhiên | 0,19 [0,15; 0,23] | 0,15 [0,13; 0,18] | 0,16 [0,13; 0,18] | 0,12 [0,09; 0,16] | 0,12 [0,10; 0,14] | 0,18 [0,15; 0,21] |
| R_TC trung vị: che âm đích chia che toàn bộ phần ngoài (độ lớn Δlogit) | 0,64 [0,52; 0,77] | 0,81 [0,72; 0,94] | 0,42 [0,33; 0,59] | 0,88 [0,73; 1,04] | 1,08 [0,92; 1,19] | 0,28 [0,20; 0,41] |
| Lời nói xa (>100 ms) mạnh hơn âm đích (%) | 41,5 [34,7; 48,5] | 28,5 [23,0; 34,5] | 65,0 [58,8; 71,2] | 35,0 [29,1; 41,1] | 28,5 [22,3; 35,5] | 57,5 [50,7; 63,6] |
| Mọi lời nói ngoài âm đích mạnh hơn (%) | 56,0 [49,0; 62,9] | 55,5 [48,5; 62,5] | 71,5 [65,4; 77,2] | 51,0 [44,8; 57,2] | 53,5 [47,5; 60,5] | 73,0 [66,3; 79,3] |
| ΔMass_in ±40 ms, babble 10 dB | -0,061 [-0,079; -0,043] | -0,098 [-0,123; -0,076] | -0,035 [-0,055; -0,015] | -0,057 [-0,075; -0,038] | -0,052 [-0,074; -0,029] | -0,045 [-0,071; -0,022] |
| ΔPointing, babble 10 dB (điểm %) | -0,5 [-5,2; 4,7] | -4,0 [-11,3; 3,0] | -13,0 [-20,2; -5,0] | -7,5 [-12,6; -2,1] | -5,0 [-10,0; 0,5] | -12,0 [-20,2; -4,0] |
| Khởi tạo lại đến 4 tầng encoder: độ lớn ρ của IG | 0,28 [0,25; 0,31] | 0,29 [0,26; 0,31] | 0,31 [0,27; 0,35] | 0,42 [0,37; 0,47] | 0,38 [0,34; 0,43] | 0,46 [0,42; 0,50] |
| Khởi tạo lại đến 4 tầng encoder: độ lớn ρ của occlusion | 0,29 [0,25; 0,33] | 0,26 [0,22; 0,30] | 0,29 [0,24; 0,34] | 0,30 [0,24; 0,36] | 0,26 [0,23; 0,30] | 0,39 [0,34; 0,44] |

- **Attribution bám vào trọng số đã học:** khi khởi tạo lại (n = 30 mỗi bộ), tương quan rơi khỏi 1 ngay từ lớp phân loại và nằm dưới ngưỡng 0,5 ở mọi hệ. Khởi tạo sâu hơn hầu như không giảm thêm.
- Trên L2-ARCTIC, IG đặt vào khoảng lặng nhiều hơn ngẫu nhiên một chút ở hai hệ đóng băng. Đây là dấu hiệu ngược chiều với kết quả đổi khoảng lặng và là một lý do kết luận chung của hai hệ này chưa rõ.

**Lỗi xóa âm (D) so với thay âm (S)**

| Chỉ số | L2, DirectMD | L2, 7c19bf8 | L2, Zero-VN | EpaDB, DirectMD | EpaDB, 7c19bf8 | EpaDB, Zero-VN |
|---|---|---|---|---|---|---|
| S: đảo quyết định, babble 10 dB (%) | 15,2 [14,1; 16,4] | 16,6 [15,4; 17,9] | 19,3 [17,8; 20,7] | 18,3 [15,7; 20,7] | 12,6 [10,6; 14,7] | 22,9 [20,2; 25,9] |
| S: R_TC trung vị | 0,95 [0,59; 1,65] | 0,90 [0,64; 1,39] | 0,77 [0,45; 1,15] | 1,01 [0,64; 1,28] | 0,85 [0,69; 1,20] | 0,41 [0,27; 0,53] |
| D: đảo quyết định, babble 10 dB (%) | 20,1 [18,1; 22,3] | 17,1 [15,1; 19,1] | 21,7 [19,5; 24,1] | 21,3 [12,7; 31,1] | 22,7 [14,1; 31,3] | 29,3 [18,6; 40,0] |
| D: R_TC trung vị | 0,95 [0,65; 1,78] | 0,76 [0,62; 0,88] | 0,32 [0,20; 0,42] | 0,84 [0,64; 1,11] | 1,16 [0,92; 1,35] | 0,18 [0,14; 0,28] |

**`/s/` trên L2-ARCTIC: Δlogit khi che từng dải tần bên trong đoạn âm** (dương: dải đó đẩy điểm về "sai")

| Hệ | Loại | 0–1 kHz | 1–2 kHz | 2–4 kHz | 4–8 kHz |
|---|---|---|---|---|---|
| DirectMD | Xóa (n = 68) | +1,28 [0,40; 2,26] | +0,42 [0,01; 0,84] | +0,16 [-0,23; 0,57] | +0,20 [-0,37; 0,75] |
| DirectMD | Thay bằng âm hữu thanh (n = 43) | +1,28 [0,76; 1,88] | -0,13 [-0,39; 0,14] | +0,01 [-0,29; 0,31] | -0,26 [-0,62; 0,10] |
| DirectMD | Thay bằng âm vô thanh (n = 39) | +0,28 [-0,06; 0,66] | +0,04 [-0,22; 0,35] | +0,97 [0,35; 1,64] | -0,37 [-0,78; 0,07] |
| DirectMD | Đúng (n = 30) | +0,97 [0,50; 1,41] | +0,01 [-0,19; 0,19] | +0,33 [0,13; 0,54] | -1,41 [-1,83; -0,95] |
| 7c19bf8 | Xóa (n = 68) | +1,79 [1,16; 2,44] | +0,22 [-0,07; 0,54] | +0,23 [-0,14; 0,67] | +1,24 [0,56; 1,99] |
| 7c19bf8 | Thay bằng âm hữu thanh (n = 43) | +2,11 [1,47; 2,74] | -0,56 [-0,83; -0,29] | +0,18 [-0,09; 0,47] | -0,98 [-1,77; -0,23] |
| 7c19bf8 | Thay bằng âm vô thanh (n = 39) | +0,46 [0,09; 0,88] | +0,31 [0,03; 0,58] | +4,51 [3,14; 5,93] | -0,30 [-1,14; 0,48] |
| 7c19bf8 | Đúng (n = 30) | +0,33 [-0,06; 0,68] | -0,26 [-0,49; 0,00] | -0,05 [-0,27; 0,16] | -3,36 [-4,34; -2,38] |
| Zero-VN | Xóa (n = 68) | +0,03 [-0,18; 0,23] | -0,05 [-0,14; 0,04] | -0,13 [-0,28; 0,01] | +0,26 [0,05; 0,47] |
| Zero-VN | Thay bằng âm hữu thanh (n = 43) | +0,84 [0,57; 1,11] | +0,05 [-0,02; 0,13] | +0,00 [-0,13; 0,13] | -0,04 [-0,37; 0,28] |
| Zero-VN | Thay bằng âm vô thanh (n = 39) | +0,04 [-0,12; 0,23] | +0,13 [0,02; 0,24] | +2,38 [1,53; 3,27] | +0,32 [-0,17; 0,77] |
| Zero-VN | Đúng (n = 30) | +0,09 [-0,02; 0,24] | +0,06 [-0,01; 0,16] | +0,06 [-0,02; 0,16] | -1,61 [-2,25; -0,94] |

- **H3a (0–1 kHz: hữu thanh và xóa mạnh hơn vô thanh): được ủng hộ ở cả ba hệ.** Hiệu: DirectMD +1,00 [0,37; 1,64], 7c19bf8 +1,45 [0,81; 2,04], Zero-VN +0,30 [0,04; 0,52]. Với Zero-VN, hiệu này chỉ đến từ lỗi hữu thanh; ở lỗi xóa, dải 0–1 kHz gần như không có tác động.
- **H3b (lỗi vô thanh: 4–8 kHz mạnh hơn 0–1 kHz): không được ủng hộ.** Hiệu: DirectMD -0,66 [-1,09; -0,24], 7c19bf8 -0,76 [-1,74; 0,16], Zero-VN +0,28 [-0,24; 0,75]. DirectMD ngược chiều dự đoán.
- Quan sát ngoài giả thuyết: ở `/s/` đúng, dải 4–8 kHz đẩy điểm về "đúng" trên cả ba hệ, tức là model có nghe phần xì của `/s/`. Vai trò của dải 2–4 kHz ở lỗi vô thanh hợp với năng lượng của âm kiểu `/ʃ/`, nhưng đây là giải thích sau khi thấy số, cần kiểm lại.

**Ổn định theo seed (42, 52, 62), trung bình ± độ lệch chuẩn [nhỏ nhất; lớn nhất]**

| Chỉ số (%) | L2-ARCTIC | EpaDB |
|---|---|---|
| 7c19bf8: đảo, đổi khoảng lặng | 1,9 ± 0,1 [1,8; 2,0] | 1,0 ± 0,1 [1,0; 1,1] |
| 7c19bf8: mất cảnh báo, đổi khoảng lặng | 4,9 ± 0,7 [4,2; 5,5] | 7,6 ± 1,5 [6,5; 9,3] |
| 7c19bf8: đảo, babble 10 dB | 9,4 ± 0,7 [9,0; 10,2] | 7,6 ± 0,2 [7,4; 7,9] |
| 7c19bf8: mất cảnh báo, babble 10 dB | 20,1 ± 2,5 [17,3; 22,3] | 27,3 ± 1,5 [25,5; 28,3] |
| DirectMD: recall, âm thanh sạch | 52,2 ± 4,4 [47,2; 55,2] | 52,3 ± 8,2 [46,4; 61,6] |
| DirectMD: FRR, âm thanh sạch | 3,8 ± 0,9 [2,8; 4,5] | 3,7 ± 1,3 [2,6; 5,2] |
| DirectMD dưới nhiễu, seed 52 và 62 | SKIPPED_NO_LOCAL_CKPT | SKIPPED_NO_LOCAL_CKPT |

Paper 1 chỉ lưu điểm số, không lưu trọng số của `DirectMDHead` seed 52 và 62. Dựng lại chúng là huấn luyện, nên v2 không làm. v4 đã dựng lại và đo chúng (báo cáo 04, mục 3).

**Kết luận theo quy tắc chốt trước**

| Bộ | DirectMD | 7c19bf8 | Zero-VN |
|---|---|---|---|
| L2-ARCTIC | chưa rõ | chưa rõ | dựa vào âm đích, dựa vào ngữ cảnh lời nói, dựa vào lời nói xa |
| EpaDB | chưa rõ | dựa vào âm đích, dựa vào ngữ cảnh lời nói | dựa vào âm đích, dựa vào ngữ cảnh lời nói, dựa vào lời nói xa |

Không hệ nào chạm kết luận "rò rỉ từ nền". "Chưa rõ" nghĩa là tiêu chí nền "sạch" chưa đạt đủ, không phải là đã thấy rò rỉ.

**Zero-VN so với `7c19bf8`** (hai hệ khác nhau nhiều yếu tố; so sánh sạch ở mục 2 của báo cáo 04). So với `7c19bf8`, Zero-VN phụ thuộc **nhiều hơn** vào lời nói xa và mất AUC **nhiều hơn** dưới nhiễu 10 dB trên cả hai bộ. Phần tăng này là tương đối: khi che lời nói xa, logit của Zero-VN đổi ít hơn của `7c19bf8`, nhưng khi che âm đích thì đổi ít hơn hẳn, nên tỉ lệ nghiêng về ngữ cảnh. Mức mất cảnh báo khi đổi khoảng lặng tăng trên L2-ARCTIC (3,1 điểm % [1,7; 4,3]) nhưng chưa rõ trên EpaDB (-0,7 [-4,5; 3,0]). Ngược lại, tỉ lệ IG đặt vào khoảng lặng lại thấp hơn. Trên EpaDB sạch, Zero-VN có AUC cao hơn `7c19bf8`, nên đây là đánh đổi chứ không phải kém toàn diện.

**Giới hạn của v2**

1. Zero-VN và `7c19bf8` còn khác nhau về khởi tạo, độ sâu, dữ liệu huấn luyện và nhiệt độ, nên hiệu trên **không** chứng minh riêng việc tinh chỉnh là nguyên nhân. Chỉ kiểm một seed Zero-VN. Báo cáo 04 bổ sung đối chứng cùng encoder và đủ 3 seed.
2. Ranh giới âm lấy từ âm thanh sạch. Trong thực tế, aligner cũng sai khi có nhiễu, nên tác hại thật có thể lớn hơn.
3. Nhiễu là tổng hợp: nhiễu hồng và 4 giọng trộn, không có tiếng vang hay tiếng ồn lớp học thật.
4. Chỉ 4 người nói tiếng Việt. EpaDB có rất ít lỗi xóa, nên các ô D của EpaDB có khoảng tin cậy rộng; EpaDB cũng quá ít lỗi `/s/` để phân tích dải tần.
5. Không hiệu chỉnh đa so sánh. Che cả vùng lời nói tạo ra âm thanh không tự nhiên.
6. Đối chứng không sửa gì cho 0 quyết định đổi và độ lệch điểm bằng 0 ở cả ba hệ. GPU trả sai 0 + 2 lần trên L2-ARCTIC và 2 + 3 lần trên EpaDB (hai hệ tầng 18 + Zero-VN); các lần đó đều bị phát hiện và tính lại. Lỗi chia lô và chốt chặn được ghi ở mục 8.12 của `02_method_design_on_asa.md`.
7. **Đính chính v1:** vùng v1 gọi là "lời nói cách âm đích trên 100 ms" thực ra là mọi lời nói ngoài âm đích. Phần dưới đã sửa nhãn; vùng xa thật sự chỉ được đo ở v2.

---

# Phần v1: audit hai hệ đóng băng

## 1. Trả lời ngắn

1. **Quyết định hiếm khi phụ thuộc vào nền.** Khi giữ nguyên lời nói và thay mọi khoảng lặng bằng khoảng lặng của người khác, chỉ 1,0% đến 2,0% quyết định bị đảo. Riêng `/s/` trên L2-ARCTIC là 1,0% (`DirectMDHead`) và 1,1% (`7c19bf8`). Không hệ nào chạm ngưỡng "rò rỉ từ nền" đã chốt trước.
2. **Nhưng nền không vô hại.** Tính riêng trên các âm đang bị báo lỗi, 4,2% đến 10,4% cảnh báo biến mất khi đổi nền. Các ca đảo tập trung ở âm nằm sát khoảng lặng.
3. **Model không chỉ nghe đoạn `/s/`.** Attribution tập trung ở âm đích, nhưng che phần lời nói còn lại của câu cũng làm điểm đổi gần bằng, có khi hơn, che chính âm đích. Phụ thuộc ngoài đoạn âm chủ yếu đến từ **ngữ cảnh lời nói**, không phải tiếng ồn.
4. **Trong dữ liệu cũng không thấy shortcut đáng kể từ khoảng lặng.** Bộ đoán chỉ nghe khoảng lặng đạt AUC 0,51 trên L2-ARCTIC và 0,48 trên EpaDB, gần như đoán mò (0,5).

**Mức chắc chắn:** theo quy tắc chốt trước khi xem số, chỉ `7c19bf8` trên EpaDB đạt kết luận "dựa vào đoạn âm đích" (và đồng thời "dựa vào ngữ cảnh lời nói"). Ba trường hợp còn lại là **"chưa kết luận"**: chúng hụt ngưỡng nền "sạch" một khoảng nhỏ, và còn cách xa ngưỡng "rò rỉ" (5% quyết định bị đảo). Chúng tôi không nới ngưỡng sau khi thấy số.

## 2. Cách đo

- **Hai hệ, chung XLS-R 300M đóng băng, đặc trưng tầng 18.** `DirectMDHead` gộp đặc trưng trong đoạn âm vị rồi qua MLP. `7c19bf8` là linear CTC head, sau đó M4 tính log margin.
- **Vì sao vẫn có thể rò rỉ:** tuy chỉ gộp khung trong đoạn `/s/`, mỗi khung đã đi qua 18 tầng self-attention toàn câu. Vì vậy mọi phép đo sửa tín hiệu **trước** Transformer.
- **Phép thử chính:** thay khoảng lặng (`sil`/`sp`), giữ nguyên lời nói, trên **toàn bộ** âm vị của tập test: 20122 âm ở 600 câu L2-ARCTIC (4 người Việt) và 5698 âm ở 353 câu EpaDB.
- **Phân tích sâu:** 60 âm mỗi bộ, gồm occlusion, Integrated Gradients (IG), che vùng, deletion/insertion, và kiểm tra Adebayo. Mẫu này được chọn theo tầng, ưu tiên lỗi `/s/`, nên trung bình của nó mô tả mẫu chứ không mô tả cả bộ dữ liệu.
- Quyết định lấy ở điểm vận hành OP2 (ngưỡng chặt, ít báo nhầm hơn OP1). Số trong ngoặc vuông là khoảng tin cậy 95%, bootstrap theo câu, seed 42.

## 3. Kết quả

### 3.1. Đổi nền có làm đổi quyết định không?

Nền mới là khoảng lặng của người nói khác trong cùng bộ dữ liệu, giữ mức âm lượng thật, trừ hai hàng cuối.

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Quyết định bị đảo, mọi âm | 1,5% [1,4; 1,7] | 2,0% [1,8; 2,2] | 1,4% [1,1; 1,7] | 1,0% [0,7; 1,2] |
| Mean \|Δp\|, mọi âm | 0,020 [0,020; 0,021] | 0,018 [0,017; 0,019] | 0,020 [0,019; 0,021] | 0,015 [0,014; 0,016] |
| Cảnh báo lỗi biến mất, trên số âm đang bị báo lỗi | 4,9% [4,1; 5,9] | 4,2% [3,5; 4,8] | 10,4% [8,0; 12,8] | 6,9% [4,4; 9,7] |
| Thay đổi recall lỗi (điểm %) | 0,4% [-0,2; 1,0] | 0,6% [0,0; 1,2] | -3,4% [-4,8; -2,1] | 0,0% [-0,7; 0,7] |
| Quyết định bị đảo, riêng /s/ | 1,0% [0,2; 1,8] | 1,1% [0,5; 1,8] | 0,4% [0,0; 1,3] | 1,6% [0,4; 3,2] |
| Quyết định bị đảo, âm cách khoảng lặng dưới 100 ms | 3,1% [2,6; 3,6] | 3,6% [3,1; 4,1] | 2,8% [2,0; 3,6] | 1,8% [1,2; 2,4] |
| Quyết định bị đảo, âm cách khoảng lặng 300–1000 ms | 0,9% [0,7; 1,1] | 1,1% [0,9; 1,3] | 1,1% [0,7; 1,5] | 0,5% [0,3; 0,8] |
| Quyết định bị đảo khi nền là nhiễu 10 dB SNR | 1,7% [1,6; 1,9] | 2,4% [2,2; 2,6] | 2,1% [1,7; 2,4] | 1,7% [1,3; 2,0] |
| Đối chứng: chạy lại, không sửa gì | 0,0% [0,0; 0,0] | 0,0% [0,0; 0,0] | 0,0% [0,0; 0,0] | 0,0% [0,0; 0,0] |

- **Khoảng cách tới khoảng lặng quan trọng.** Âm cách khoảng lặng dưới 100 ms bị đảo nhiều hơn hẳn âm cách 300–1000 ms. Một phần có thể do ranh giới alignment: vài khoảng "lặng" chứa đuôi âm hoặc hơi thở, nên đổi nền cũng xóa mất lời nói.
- **Nhóm nhạy nhất trong các nhóm đã xét** trên L2-ARCTIC là `/θ, ð/` (6,4% và 4,7% bị đảo) và `/t, d, k/` cuối từ (5,7% và 5,0%), theo thứ tự DirectMD rồi 7c19bf8. Mức này quanh mốc 5% của "rò rỉ". Quy tắc chốt trước chỉ áp dụng cho toàn bộ âm, nên đây là dấu hiệu cần theo dõi, chưa phải kết luận.
- **DirectMD trên EpaDB mất recall** khi dùng nền cùng bộ, nhưng không mất khi dùng nền từ L2-ARCTIC (0,7 điểm %, CI [-0,9; 2,4]). Hướng thay đổi phụ thuộc loại nền, nên cần kiểm tra thêm trước khi triển khai.
- **Chuẩn hóa toàn câu không phải nguyên nhân chính.** Đóng băng mean/std ở nhiễu 10 dB gần như không đổi tỉ lệ đảo (L2-ARCTIC, DirectMD: 1,8% so với 1,7%).

### 3.2. Lời giải thích trỏ vào đâu, và có đáng tin không?

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Mass trong âm ±40 ms, gấp mấy lần ngẫu nhiên (IG) | 8,43 [7,37; 9,64] | 7,35 [6,38; 8,40] | 6,21 [5,59; 6,85] | 5,32 [4,88; 5,79] |
| Đỉnh attribution nằm trong âm ±40 ms (IG) | 91,7% [85,0; 98,2] | 90,0% [79,0; 98,3] | 86,7% [78,3; 93,7] | 93,3% [87,1; 98,3] |
| Rò rỉ khoảng lặng, gấp mấy lần ngẫu nhiên (IG) | 1,00 [0,90; 1,10] | 1,02 [0,89; 1,17] | 0,49 [0,46; 0,52] | 0,50 [0,47; 0,53] |
| Rò rỉ khoảng lặng, gấp mấy lần ngẫu nhiên (occlusion) | 0,69 [0,60; 0,79] | 0,68 [0,57; 0,81] | 0,53 [0,48; 0,59] | 0,45 [0,41; 0,50] |
| Comprehensiveness trừ đối chứng ngẫu nhiên | 0,33 [0,25; 0,40] | 0,12 [0,07; 0,17] | 0,17 [0,10; 0,24] | 0,07 [0,04; 0,11] |
| Sufficiency (thấp là tốt) | 0,09 [0,04; 0,12] | 0,09 [0,06; 0,13] | 0,09 [0,05; 0,14] | 0,09 [0,07; 0,11] |
| Adebayo drop, 12 ca | 0,75 [0,71; 0,78] | 0,73 [0,69; 0,77] | 0,63 [0,58; 0,68] | 0,60 [0,54; 0,67] |

- **Âm đích nổi bật rõ**, gấp nhiều lần mức ngẫu nhiên ở cả bốn trường hợp.
- **Lời giải thích qua được kiểm tra:** xáo trọng số thì bản đồ thay đổi mạnh, và xóa các khung được xếp cao nhất làm điểm giảm nhiều hơn xóa ngẫu nhiên.
- **Hai phương pháp chưa đồng ý về khoảng lặng trên L2-ARCTIC.** IG cho khoảng lặng phần attribution ngang mức ngẫu nhiên, occlusion cho thấp hơn. Vì vậy không thể nói model "bỏ qua" khoảng lặng trên bộ này.
- Không so độ lớn Comprehensiveness giữa hai hệ, vì xác suất của DirectMD chưa hiệu chuẩn.

### 3.3. Âm đích, lời nói xung quanh, hay khoảng lặng?

Trung bình |Δlogit| khi che từng vùng bằng nhiễu hồng:

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Che âm đích | 4,02 [3,37; 4,69] | 3,80 [3,11; 4,55] | 3,17 [2,57; 3,80] | 3,88 [3,24; 4,58] |
| Che mọi lời nói ngoài âm đích | 3,16 [2,39; 3,91] | 3,63 [2,94; 4,42] | 2,38 [2,01; 2,77] | 3,94 [3,22; 4,65] |
| Che khoảng lặng | 0,70 [0,49; 0,94] | 0,80 [0,55; 1,07] | 0,73 [0,55; 0,94] | 0,84 [0,65; 1,09] |
| Tỉ lệ ca khoảng lặng tác động mạnh hơn âm đích | 6,7% [1,6; 13,6] | 8,3% [1,8; 15,5] | 15,0% [8,2; 22,4] | 6,7% [1,6; 13,3] |
| Tỉ lệ ca lời nói ngoài âm đích tác động mạnh hơn âm đích | 46,7% [33,3; 59,0] | 40,0% [28,8; 52,5] | 45,0% [33,3; 56,9] | 56,7% [45,3; 67,7] |
| R_TC trung vị (logit) | 0,96 | 0,92 | 1,07 | 0,95 |

- **Khoảng lặng yếu hơn hẳn:** tác động trung bình chỉ bằng một phần nhỏ của âm đích. Dù vậy vẫn có một số ít ca khoảng lặng mạnh hơn âm đích.
- **Lời nói ngoài âm đích ngang tầm âm đích.** Vùng này dài hơn âm đích rất nhiều, và ngữ cảnh có thể hữu ích chính đáng (đồng cấu âm, nhịp nói). Đây không phải bằng chứng của shortcut tiếng ồn, nhưng cho thấy điểm của một âm **không** phải là điểm của riêng đoạn âm đó.

### 3.4. Riêng âm /s/

- **Ca minh họa** (Hình 1) là `/s/` bị thay bằng âm khác, cả hai hệ báo lỗi đúng, chọn tự động theo trung vị chứ không chọn ca đẹp nhất: `TLV_arctic_a0128:14`.

| Đại lượng | DirectMD | 7c19bf8 |
|---|---|---|
| p_error (thang hai hệ khác nhau) | 0,978 | 0,345 |
| Mass trong /s/ ±40 ms (IG) | 0,24 | 0,28 |
| Attribution ở khoảng lặng (IG) | 0,14 | 0,12 |
| Tỉ trọng khoảng lặng trong câu (mức ngẫu nhiên) | 0,20 | 0,20 |
| \|Δlogit\| khi che /s/ | 2,08 | 0,65 |
| \|Δlogit\| khi che mọi lời nói ngoài âm đích | 1,06 | 3,42 |
| \|Δlogit\| khi che khoảng lặng | 0,27 | 0,29 |
| \|Δlogit\| khi che **toàn bộ** phần ngoài âm đích (lời nói và khoảng lặng cùng lúc) | 5,28 | 3,84 |
| R_TC = hàng "che /s/" chia hàng ngay trên | 0,39 | 0,17 |
| p gốc trừ p khi khoảng lặng lấy từ người khác | +0,001 | -0,037 |
| p gốc trừ p khi nền là nhiễu 10 dB | +0,012 | -0,019 |

- **Đọc R_TC:** mẫu số ở Hình 1, Hình 4 và Table 3 là một lần che duy nhất toàn bộ phần ngoài âm đích, không phải hàng "mọi lời nói ngoài âm đích". Các tác động không cộng được: với DirectMD, che riêng lời nói chỉ đổi 1,06 và che riêng khoảng lặng đổi 0,27, nhưng che cả hai cùng lúc đổi 5,28. Vì vậy che /s/ mạnh hơn che riêng lời nói còn lại, mà R_TC vẫn nhỏ hơn 1.
- Trong ca này, attribution đạt đỉnh tại hoặc sát `/s/`, và đổi nền không làm đảo quyết định của hệ nào. Nhưng với `7c19bf8`, che lời nói xung quanh tác động mạnh hơn che chính `/s/`.
- **Dải tần (số của v1; Hình 2 nay vẽ mẫu lớn hơn của v2).** Trung bình trên 18 âm `/s/` của L2-ARCTIC, dải 0–1 kHz bên trong đoạn đẩy điểm về "sai" mạnh nhất: 1,96 [0,57; 3,32] ở DirectMD và 1,79 [0,77; 3,05] ở 7c19bf8. Dải 4–8 kHz, nơi có năng lượng xát của `/s/`, có tác động rõ ở 7c19bf8 (1,22 [0,18; 2,15]) nhưng chưa rõ ở DirectMD (0,22 [-0,72; 1,35]).
- **Cách hiểu hợp lý, chưa kiểm chứng:** nửa số `/s/` lỗi được báo đúng trong mẫu là âm bị nuốt. Khi đó đoạn chứa giọng hữu thanh tần số thấp thay cho tiếng xát, và đó là dấu hiệu đúng của lỗi.
- **EpaDB chỉ có 4 lỗi `/s/`** (L2-ARCTIC có 155), nên không kết luận định lượng về `/s/` trên bộ này.

### 3.5. Kết luận theo quy tắc chốt trước

`target` = ủng hộ "dựa vào âm đích"; `background` = ủng hộ "rò rỉ từ nền"; `none` = nằm giữa. Quy tắc ở mục 5.6 của `02_method_design_on_asa.md`.

| Tiêu chí | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| E1, tỉ lệ đảo quyết định | target | none | target | target |
| E2, mean \|Δp\| | none | target | none | target |
| E3, mass trong âm đích | target | target | target | target |
| E4, rò rỉ khoảng lặng (IG) | none | none | none | none |
| E5, R_TC (nhiễu hồng) | none | none | none | none |
| **Kết luận theo quy tắc** | chưa kết luận | chưa kết luận | chưa kết luận | dựa vào đoạn âm đích, **và** vào ngữ cảnh lời nói |

Không ô nào là `background`. Điều kiện để nền "sạch" là cận trên CI dưới 2% (E1) và dưới 0,02 (E2); ba trường hợp đầu chỉ đạt một trong hai.

### 3.6. DirectMDHead so với 7c19bf8

- **Không hệ nào ít nhạy với nền hơn một cách nhất quán.** Hiệu tỉ lệ đảo (DirectMD trừ 7c19bf8, điểm %) là -0,5 [-0,7; -0,2] trên L2-ARCTIC, nhưng 0,5 [0,1; 0,8] trên EpaDB.
- **DirectMD tập trung vào âm đích hơn một chút.** Hiệu mass ±40 ms là 0,035 [0,011; 0,060] và 0,044 [0,023; 0,067]. Occlusion không cho thấy lợi thế này trên EpaDB, nên đây là khác biệt nhỏ, phụ thuộc phương pháp.

### 3.7. Chỉ nghe khoảng lặng, có đoán được nhãn không?

Đây là phép thử bổ sung: huấn luyện một bộ đoán lỗi phát âm **chỉ** từ khoảng lặng, trên chính dữ liệu dùng để huấn luyện và đánh giá `DirectMDHead`. Nếu khoảng lặng không mang thông tin về nhãn thì model không có shortcut nào từ đó để học. Thiết kế và quy tắc ở mục 7 của `02_method_design_on_asa.md`, được commit trước khi có số.

AUC tính trong từng người nói; 0,5 là đoán mò. Hai hàng đầu là phép thử chính, p đã hiệu chỉnh Holm; các hàng sau để tham khảo, p chưa hiệu chỉnh.

| Bộ đoán chỉ được biết | L2-ARCTIC, AUC | p | EpaDB, AUC | p | Kết luận |
|---|---|---|---|---|---|
| Âm thanh của khoảng lặng | 0,511 [0,502; 0,520] | 0,219 | 0,484 [0,466; 0,503] | 0,920 | không đáng kể ở cả hai bộ |
| Độ dài khoảng lặng | 0,506 [0,497; 0,515] | 0,438 | 0,516 [0,493; 0,536] | 0,219 | không đáng kể ở cả hai bộ |
| Khoảng lặng chưa gọt mép | 0,510 [0,500; 0,519] | 0,035 | 0,521 [0,501; 0,540] | 0,020 | — |
| Đối chứng dương: lời nói của câu | 0,555 [0,545; 0,564] | 0,005 | 0,576 [0,555; 0,590] | 0,005 | — |
| Trần, nếu biết trước tỉ lệ lỗi thật của câu | 0,616 | — | 0,669 | — | — |

- **Khoảng lặng gần như không giúp đoán nhãn.** Cả bốn phép thử chính đều "không đáng kể": cận trên CI đều dưới 0,55.
- **Thêm khoảng lặng vào bộ đoán đã biết âm vị cũng không có lợi:** AUC đổi -0,00002 trên L2-ARCTIC và -0,0060 trên EpaDB.
- **Không phải bằng 0 tuyệt đối.** Trên L2-ARCTIC, CI của âm thanh khoảng lặng nằm sát trên 0,5. Khoảng lặng chưa gọt mép cho p nhỏ trên cả hai bộ, nhưng mép đó có thể dính đuôi lời nói. Nếu có tín hiệu thì nó rất nhỏ.
- **Phép thử có độ nhạy vừa phải.** Cùng cách làm đó nhận ra tín hiệu khi được nghe lời nói, nhưng AUC của đối chứng cũng chỉ hơi cao hơn 0,5.

## 4. Giới hạn cần nói với thầy

1. **Phép thử chỉ-khoảng-lặng (mục 3.7) có phạm vi hẹp.** Nó chỉ xét khác biệt giữa các câu của cùng một người, nên không loại trừ việc đoán theo người nói hay thiết bị thu. Nó cũng không thấy được tiếng ồn nằm chồng lên lời nói. 28,8% câu L2-ARCTIC còn quá ít khoảng lặng sau khi lọc và được gán giá trị trung bình.
2. **Chỉ đổi khoảng lặng.** Tiếng ồn chồng lên chính lời nói, như trong lớp học, chỉ được thử ở v2 (xem đầu báo cáo).
3. **Dữ liệu hẹp:** L2-ARCTIC thu sạch và chỉ có 4 người nói tiếng Việt; chỉ dùng một seed. `7c19bf8` trên EpaDB còn là chuyển miền.
4. **Tín hiệu bị che là không tự nhiên.** Một phần thay đổi điểm có thể do model gặp âm thanh lạ, nhất là khi che cả vùng lời nói dài.
5. **Bản dựng lại 7c19bf8 khớp gần hết, không phải tuyệt đối,** với quyết định OP2 đã công bố: 0,9995 trên L2-ARCTIC và 1,0000 trên EpaDB. DirectMD khớp hoàn toàn trên cả hai bộ.
6. **GPU dùng để chạy có lỗi ngẫu nhiên.** Phép thử chính được tính hai lần và phải khớp (2 chỗ lệch đã được sửa). Phân tích sâu chỉ tính một lần; chúng tôi tính lại từ đầu ca minh họa và 6 ca chọn ngẫu nhiên, trên cả hai hệ, và kết quả trùng khớp.
7. **Kiểm tra Adebayo ở v1 hoán vị trọng số.** v2 khởi tạo lại từng tầng như bài gốc.

## 5. Việc nên làm tiếp

1. Thử tiếng ồn lớp học thu thật và aligner chạy trên âm thanh nhiễu.
2. Kiểm tra shortcut theo người nói và thiết bị thu, trên bộ có nhiều người nói hơn.
3. Khi triển khai, gắn cờ các âm sát khoảng lặng, nhất là `/θ, ð/` và `/t, d, k/` cuối từ, để chấm thận trọng hơn.

## 6. Dàn ý 6 slide

### Slide 1. Model đúng vì lý do đúng?
- Câu hỏi: báo `/s/` sai vì nghe `/s/`, hay vì tiếng ồn quanh nó?
- Tiền lệ có thật: độ dài khoảng lặng đoán được nhãn ASVspoof (Müller et al., 2021).
- Hai hệ được kiểm: `DirectMDHead` và `7c19bf8`, trên L2-ARCTIC và EpaDB.
- **Dán:** ô sóng âm và log-mel (hai ô đầu) của `figures/fig1_case_study_s_phoneme.png`.

### Slide 2. Gộp khung trong đoạn /s/ chưa đủ để chặn tiếng ồn
- 18 tầng self-attention trộn cả câu vào từng khung của `/s/`.
- Vì vậy chúng tôi sửa âm thanh trước Transformer rồi xem quyết định có đổi không.
- Ngưỡng kết luận chốt trước khi xem số.
- **Dán:** sơ đồ mục 1.3 của `02_method_design_on_asa.md`.

### Slide 3. Một ca /s/: model nhìn đúng chỗ, nhưng không chỉ nhìn chỗ đó
- Attribution đạt đỉnh tại hoặc sát `/s/` ở cả hai hệ.
- Đổi nền không làm đảo quyết định.
- Với `7c19bf8`, che lời nói xung quanh tác động mạnh hơn che `/s/`.
- **Dán:** `figures/fig1_case_study_s_phoneme.png`; dự phòng `figures/fig2_time_freq_s_heatmap.png`.

### Slide 4. Đổi nền chỉ đảo 1,0–2,0% quyết định
- Riêng `/s/` trên L2-ARCTIC: 1,0% và 1,1%.
- Trên các âm đang bị báo lỗi, 4,2–10,4% cảnh báo biến mất.
- Các ca đảo tập trung ở âm sát khoảng lặng; nhạy nhất là `/θ, ð/` và `/t, d, k/` cuối từ.
- **Dán:** bảng mục 3.1 (bốn hàng đầu và hàng `/s/`).

### Slide 5. Model dựa vào âm đích và cả lời nói xung quanh
- Mass tại âm đích gấp 5,3 đến 8,4 lần ngẫu nhiên.
- Che khoảng lặng tác động yếu hơn hẳn che âm đích.
- Che lời nói xung quanh tác động ngang tầm che âm đích.
- **Dán:** `figures/fig3_aggregate_audit_l2arctic_epadb.png` và ba hàng đầu của bảng mục 3.3.

### Slide 6. Kết luận: chưa thấy shortcut tiếng ồn, nhưng chưa thể loại trừ
- Không hệ nào chạm ngưỡng rò rỉ; một trường hợp đạt "dựa vào âm đích", ba trường hợp chưa kết luận.
- Bộ đoán chỉ nghe khoảng lặng gần như đoán mò: AUC 0,51 và 0,48.
- v2: nhiễu chồng lên lời nói gây hại nhiều hơn hẳn (Hình 4). Chưa kiểm: tiếng ồn lớp học thật, shortcut theo người nói.
- **Dán:** bảng mục 3.5 và hai hàng đầu của bảng mục 3.7.

## 7. Chạy lại và đối chiếu

```powershell
.venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --corpus l2arctic epadb --models directmd linear_l18 --max-samples 60 --seed 42 --device auto
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/silence_probe.py
```

Bản v2, chạy lần lượt với `--system l18` rồi `--system zerovn` cho ba bước `population`, `deep`, `recheck` (khoảng 11 giờ trên GPU 4 GB):

```powershell
.venv-xai/Scripts/python.exe scripts/xai/paper2_audit.py population --system l18
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/paper2_audit.py aggregate
```

Chạy `render_report.py` sau cùng: lệnh v1 ở trên vẽ đè Hình 1–3 bằng bản cũ.

```powershell
.venv-xai/Scripts/python.exe scripts/xai/render_report.py --check
```

File này được sinh từ `03_template.md`, `results/xai_audit_summary.json` và `results/silence_probe.json`. Muốn sửa chữ thì sửa template rồi chạy `render_report.py`; không sửa số bằng tay.
