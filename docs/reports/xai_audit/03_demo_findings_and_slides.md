# 03. Kết quả audit XAI và dàn ý 6 slide

**Câu hỏi của thầy:** model chấm đúng, nhưng nó dựa vào đúng thông tin, hay chỉ học đặc trưng của dữ liệu? Ví dụ: chấm âm `/s/` sai vì tiếng ồn xung quanh chứ không phải vì chính đoạn `/s/`.

## 1. Trả lời ngắn

1. **Quyết định hiếm khi phụ thuộc vào nền.** Khi giữ nguyên lời nói và thay mọi khoảng lặng bằng khoảng lặng của người khác, chỉ 1,0% đến 2,0% quyết định bị đảo. Riêng `/s/` trên L2-ARCTIC là 1,0% (`DirectMDHead`) và 1,1% (`7c19bf8`). Không hệ nào chạm ngưỡng "rò rỉ từ nền" đã chốt trước.
2. **Nhưng nền không vô hại.** Tính riêng trên các âm đang bị báo lỗi, 4,2% đến 10,4% cảnh báo biến mất khi đổi nền. Các ca đảo tập trung ở âm nằm sát khoảng lặng.
3. **Model không chỉ nghe đoạn `/s/`.** Attribution tập trung ở âm đích, nhưng che phần lời nói ở xa cũng làm điểm đổi gần bằng, có khi hơn, che chính âm đích. Phụ thuộc ngoài đoạn âm chủ yếu đến từ **ngữ cảnh lời nói**, không phải tiếng ồn.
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
| Che lời nói cách âm đích trên 100 ms | 3,16 [2,39; 3,91] | 3,63 [2,94; 4,42] | 2,38 [2,01; 2,77] | 3,94 [3,22; 4,65] |
| Che khoảng lặng | 0,70 [0,49; 0,94] | 0,80 [0,55; 1,07] | 0,73 [0,55; 0,94] | 0,84 [0,65; 1,09] |
| Tỉ lệ ca khoảng lặng tác động mạnh hơn âm đích | 6,7% [1,6; 13,6] | 8,3% [1,8; 15,5] | 15,0% [8,2; 22,4] | 6,7% [1,6; 13,3] |
| Tỉ lệ ca lời nói xa tác động mạnh hơn âm đích | 46,7% [33,3; 59,0] | 40,0% [28,8; 52,5] | 45,0% [33,3; 56,9] | 56,7% [45,3; 67,7] |
| R_TC trung vị (logit) | 0,96 | 0,92 | 1,07 | 0,95 |

- **Khoảng lặng yếu hơn hẳn:** tác động trung bình chỉ bằng một phần nhỏ của âm đích. Dù vậy vẫn có một số ít ca khoảng lặng mạnh hơn âm đích.
- **Lời nói xa ngang tầm âm đích.** Vùng này dài hơn âm đích rất nhiều, và ngữ cảnh có thể hữu ích chính đáng (đồng cấu âm, nhịp nói). Đây không phải bằng chứng của shortcut tiếng ồn, nhưng cho thấy điểm của một âm **không** phải là điểm của riêng đoạn âm đó.

### 3.4. Riêng âm /s/

- **Ca minh họa** (Hình 1) là `/s/` bị thay bằng âm khác, cả hai hệ báo lỗi đúng, chọn tự động theo trung vị chứ không chọn ca đẹp nhất: `TLV_arctic_a0128:14`.

| Đại lượng | DirectMD | 7c19bf8 |
|---|---|---|
| p_error (thang hai hệ khác nhau) | 0,978 | 0,345 |
| Mass trong /s/ ±40 ms (IG) | 0,24 | 0,28 |
| Attribution ở khoảng lặng (IG) | 0,14 | 0,12 |
| Tỉ trọng khoảng lặng trong câu (mức ngẫu nhiên) | 0,20 | 0,20 |
| \|Δlogit\| khi che /s/ | 2,08 | 0,65 |
| \|Δlogit\| khi che lời nói xa | 1,06 | 3,42 |
| \|Δlogit\| khi che khoảng lặng | 0,27 | 0,29 |
| p gốc trừ p khi khoảng lặng lấy từ người khác | +0,001 | -0,037 |
| p gốc trừ p khi nền là nhiễu 10 dB | +0,012 | -0,019 |

- Trong ca này, attribution đạt đỉnh tại hoặc sát `/s/`, và đổi nền không làm đảo quyết định của hệ nào. Nhưng với `7c19bf8`, che lời nói xa tác động mạnh hơn che chính `/s/`.
- **Dải tần (Hình 2).** Trung bình trên 18 âm `/s/` của L2-ARCTIC, dải 0–1 kHz bên trong đoạn đẩy điểm về "sai" mạnh nhất: 1,96 [0,57; 3,32] ở DirectMD và 1,79 [0,77; 3,05] ở 7c19bf8. Dải 4–8 kHz, nơi có năng lượng xát của `/s/`, có tác động rõ ở 7c19bf8 (1,22 [0,18; 2,15]) nhưng chưa rõ ở DirectMD (0,22 [-0,72; 1,35]).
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
2. **Chỉ đổi khoảng lặng.** Tiếng ồn chồng lên chính lời nói, như trong lớp học, chưa được thử.
3. **Dữ liệu hẹp:** L2-ARCTIC thu sạch và chỉ có 4 người nói tiếng Việt; chỉ dùng một seed. `7c19bf8` trên EpaDB còn là chuyển miền.
4. **Tín hiệu bị che là không tự nhiên.** Một phần thay đổi điểm có thể do model gặp âm thanh lạ, nhất là khi che cả vùng lời nói dài.
5. **Bản dựng lại 7c19bf8 khớp gần hết, không phải tuyệt đối,** với quyết định OP2 đã công bố: 0,9995 trên L2-ARCTIC và 1,0000 trên EpaDB. DirectMD khớp hoàn toàn trên cả hai bộ.
6. **GPU dùng để chạy có lỗi ngẫu nhiên.** Phép thử chính được tính hai lần và phải khớp (2 chỗ lệch đã được sửa). Phân tích sâu chỉ tính một lần; chúng tôi tính lại từ đầu ca minh họa và 6 ca chọn ngẫu nhiên, trên cả hai hệ, và kết quả trùng khớp.
7. **Kiểm tra Adebayo ở đây hoán vị trọng số** thay vì khởi tạo lại như bài gốc.

## 5. Việc nên làm tiếp

1. Thử nhiễu lớp học chồng lên cả lời nói, ở nhiều mức SNR.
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
- Với `7c19bf8`, che lời nói xa tác động mạnh hơn che `/s/`.
- **Dán:** `figures/fig1_case_study_s_phoneme.png`; dự phòng `figures/fig2_time_freq_s_heatmap.png`.

### Slide 4. Đổi nền chỉ đảo 1,0–2,0% quyết định
- Riêng `/s/` trên L2-ARCTIC: 1,0% và 1,1%.
- Trên các âm đang bị báo lỗi, 4,2–10,4% cảnh báo biến mất.
- Các ca đảo tập trung ở âm sát khoảng lặng; nhạy nhất là `/θ, ð/` và `/t, d, k/` cuối từ.
- **Dán:** bảng mục 3.1 (bốn hàng đầu và hàng `/s/`).

### Slide 5. Model dựa vào âm đích và cả lời nói xung quanh
- Mass tại âm đích gấp 5,3 đến 8,4 lần ngẫu nhiên.
- Che khoảng lặng tác động yếu hơn hẳn che âm đích.
- Che lời nói xa tác động ngang tầm che âm đích.
- **Dán:** `figures/fig3_aggregate_audit_l2arctic_epadb.png` và ba hàng đầu của bảng mục 3.3.

### Slide 6. Kết luận: chưa thấy shortcut tiếng ồn, nhưng chưa thể loại trừ
- Không hệ nào chạm ngưỡng rò rỉ; một trường hợp đạt "dựa vào âm đích", ba trường hợp chưa kết luận.
- Bộ đoán chỉ nghe khoảng lặng gần như đoán mò: AUC 0,51 và 0,48.
- Chưa kiểm, cũng là bước tiếp: nhiễu lớp học chồng lên lời nói, shortcut theo người nói.
- **Dán:** bảng mục 3.5 và hai hàng đầu của bảng mục 3.7.

## 7. Chạy lại và đối chiếu

```powershell
.venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --corpus l2arctic epadb --models directmd linear_l18 --max-samples 60 --seed 42 --device auto
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/silence_probe.py
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/render_report.py --check
```

File này được sinh từ `03_template.md`, `results/xai_audit_summary.json` và `results/silence_probe.json`. Muốn sửa chữ thì sửa template rồi chạy `render_report.py`; không sửa số bằng tay.
