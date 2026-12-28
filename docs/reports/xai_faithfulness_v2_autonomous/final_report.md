# Báo cáo cuối: nâng cấp kiểm định XAI của ASA

Ngày 2026-12-28. Nhánh `feat/xai-faithfulness-v2-autonomous`. Mọi bước đều do máy làm: không có người nghe, người gán nhãn hay người học nào tham gia.

## 1. Kết luận

Kết quả khẳng định trên 30 người nói EpaDB mà hai hệ chưa từng chấm. Protocol được khóa bằng commit trước khi mở. Cả 8 phép thử đạt sau hiệu chỉnh Holm.

1. **Phần lớn khả năng tách lỗi trong cùng một âm có thể đạt được mà không cần nghe.** Một bảng đếm theo âm đích và hai âm kề, học từ 10 người, đạt AUC 0,741. DirectMD đạt 0,762, 7c19bf8 đạt 0,662. Khi bảng học từ 49 người (hậu nghiệm), nó đạt 0,80, cao hơn cả hai hệ.
2. **Hai hệ vẫn có thêm thông tin ngoài bảng đếm đó.** Ghép vào bảng 10 người, DirectMD làm AUC tăng 0,041 và 7c19bf8 tăng 0,030. Ghép vào bảng 49 người chỉ còn +0,013 và +0,017 (hậu nghiệm). Vậy audio có góp thêm, nhưng 0,041 không phải là “lượng thông tin từ audio”.
3. **Audio của âm đích làm đổi điểm theo đúng loại bản đọc.** Giữ nguyên phần còn lại của bản thu, thay âm đích bằng một bản đọc sai thật thì điểm nghi sai cao hơn khoảng 1,1–1,2 logit so với thay bằng bản đọc đúng. Hiệu ứng còn 1,0–1,1 khi so ở cùng mức lời câu.
4. **Tiếng nói xung quanh cũng góp phần tách hai bản đọc**, 0,8–1,3 logit. Với DirectMD, phần lớn đi kèm việc biết đang ở chuỗi âm nào: ở cùng mức lời câu còn 0,53 theo cách tính đã khóa. Các cách kiểm soát chặt hơn của Agent H (hậu nghiệm) cho khoảng 0,2 đến 0,6, có cách chạm 0.
5. **Đặc trưng XAI (bỏ vùng) không giúp hệ biết khi nào nên im lặng** khi mô hình so sánh đã biết lời câu; ở DirectMD có thể hơi hại. Kết quả âm này được giữ nguyên.

## 2. Tám phép thử khẳng định

| Phép | Đại lượng | DirectMD | 7c19bf8 | Người |
|---|---|---|---|---|
| K1 | AUC cùng âm thêm vào lời câu | +0,041 [0,031; 0,051], p 0,00004 | +0,030 [0,013; 0,047], p 0,0035 | 21 |
| | bốc lại cả câu | [0,024; 0,060] | [0,004; 0,059] | |
| K2 | Nguồn sai trừ nguồn đúng, logit | +1,06 [0,68; 1,44], p 0,00004 | +1,20 [0,74; 1,67], p 0,0002 | 22 |
| | cùng mức lời câu | +1,01 [0,62; 1,50] | +1,06 [0,62; 1,49] | |
| K3 | Shapley của ngữ cảnh, logit | +1,26 [0,89; 1,62], p 0,00004 | +0,76 [0,35; 1,16], p 0,0021 | 27 |
| | cùng mức lời câu | +0,53 [0,24; 0,83] | +0,56 [0,18; 0,94] | |
| K4 | AUGRC khi biết lời câu (thấp là tốt) | −0,0021 [−0,0034; −0,0008], p 0,0040 | −0,0053 [−0,0070; −0,0036], p 0,00005 | 21 |

Ngoặc vuông: khoảng 95% theo người nói. p đã hiệu chỉnh Holm trên cả 8. Khoảng của K2 và K3 chỉ tính theo người nói. Khi bốc lại cả câu theo cách thận trọng (Agent H, hậu nghiệm), K3 là [0,32; 2,20] ở DirectMD và [−0,29; 1,94] ở 7c19bf8, tức **chạm 0**; K2 chưa được tính theo cách này. Nguồn: [tests.json](../../../results/xai_faithfulness_v2_autonomous/fresh/tests.json). Bảng đầy đủ: [nhóm mới](tables_fresh.md), [test thăm dò](tables_test.md).

![Lời câu và audio](figures/fresh_text_and_audio.png)

## 3. Chi tiết theo phase

### Phase 1: phương pháp giải thích có tìm đúng nguyên nhân không

Chỉ trên 10 người test, mô tả. Agent H chưa soát phần này.

**IG so với bỏ vùng, cùng giải thích một hiệu số** (60 âm, chênh giữa hai tổng ≤ 0,006 logit):

| Vùng lớn nhất trùng nhau | DirectMD | 7c19bf8 |
|---|---|---|
| IG so với bỏ vùng | 47% | 53% |
| IG với baseline nhiễu so với baseline số 0 | 42% | 42% |
| Bỏ vùng với hai đoạn nền khác nhau | 63% | 70% |

IG và bỏ vùng thường chỉ vào hai vùng khác nhau, dù cùng điểm đầu và điểm cuối. Bỏ vùng cũng không ổn định hoàn toàn cho **từng âm**: chỉ đổi đoạn nền, vùng lớn nhất đã đổi ở 30–37% số âm. Vì vậy báo cáo này chỉ kết luận từ trung bình theo người nói, không từ bản đồ của một âm.

**Tiếng bíp cài sẵn** (40 bản thu, đoán mò đúng 25%). Mỗi đầu được dạy chỉ báo tiếng bíp ở một vùng:

| Vùng có bíp | Đầu học được đến đâu (AUC) | Bỏ vùng, Shapley | IG có dấu | IG trị tuyệt đối, nền nhiễu | IG trị tuyệt đối, nền 0 |
|---|---|---|---|---|---|
| Âm đích | 0,997 | 83% | 85% | 75% | 78% |
| Gần | 0,87 | 33% | 50% | 8% | 8% |
| Xa | 0,71 | 28% | 33% | 78% | 85% |
| Khoảng lặng | 0,73 | 3% | 3% | 13% | 23% |

- Chỉ hàng đầu là phép thử có giá trị. Ở đó mọi phương pháp đều tìm đúng khoảng ba phần tư số ca trở lên, và 40 bản thu không đủ để xếp hạng chúng.
- Ba đầu còn lại học kém, nên không biết đáp án "đúng" thật sự là gì. Tỉ lệ cao của IG tuyệt đối ở vùng xa không phải bằng chứng tốt: với ba đầu này, IG nền nhiễu chỉ vào vùng xa ở 78–83% số ca, dù bíp nằm ở đâu.
- Không có ngưỡng "đầu đã học được" đặt trước. Đó là thiếu sót của thiết kế.
- **Kết luận: chưa đủ để nói phương pháp nào đáng tin hơn.** Qua được phép thử với âm đích cũng chỉ là qua với một nguyên nhân to và đơn giản.

### Phase 2: hoán đổi audio thật

184 ô người × âm, 27 người, 1.902 phép hoán đổi; 306 phép (14%) không làm được vì lệch độ dài quá 1,5 lần.

![Hoán đổi](figures/fresh_crossover.png)

- **Đối chứng sạch.** Trả lại audio của chính nó: +0,10 [0,02; 0,18] và +0,03 [−0,05; 0,10]. Hoán đổi ở chỗ khác trong câu: khoảng 0. DirectMD có một độ lệch nhỏ do thao tác cắt ghép, bằng khoảng 1/10 hiệu ứng.
- **Chỗ nối.** 77% phép hoán đổi qua bảng kiểm, so với 92% của bản thu không sửa và 18% khi cắt cứng. Chỉ giữ các phép qua kiểm: +0,98 và +0,98.
- **Cùng loại âm kề.** DirectMD +1,09 [0,44; 1,73]. 7c19bf8 +0,71 [−0,06; 1,47], chạm 0.
- **DirectMD không báo lỗi một âm khác hẳn nhiều hơn một bản đọc sai cùng âm; 7c19bf8 thì có.** Tỉ lệ bản đọc đúng bị báo lỗi ở ngưỡng OP1 (Agent H tính, hậu nghiệm, không tính quyền phủ quyết của M4):

| | Nguyên bản | Nhận bản đọc sai cùng âm | Nhận một âm khác hẳn |
|---|---|---|---|
| DirectMD | 26% | 47% | 44% |
| 7c19bf8 | 32% | 47% | 70% |

- Audio đích chỉ giải thích một phần. Chênh lệch giữa bản thu gốc sai và đúng là 2,6 logit ở DirectMD. Phần ở bản nhận (ngữ cảnh, độ dài, mức to) là 1,2.

Đạt bảng kiểm không có nghĩa là nghe tự nhiên. Chưa ai nghe các file này.

### Phase 3: âm đích, ngữ cảnh, lời câu

275 cặp cùng âm, cùng người.

![Shapley theo vùng](figures/fresh_coalitions.png)

| Shapley trên logit(sai) − logit(đúng) | DirectMD | 7c19bf8 |
|---|---|---|
| Âm đích | 1,44 [1,01; 1,86] | 1,55 [0,98; 2,12] |
| Tiếng nói gần (≤ 100 ms) | 0,61 [0,38; 0,83] | 0,47 [0,15; 0,80] |
| Tiếng nói xa | 0,69 [0,48; 0,91] | 0,41 [0,17; 0,66] |
| Khoảng lặng | 0,00 [−0,11; 0,11] | 0,05 [−0,06; 0,16] |

- Kết quả cùng chiều với cả bốn cách điền: hai đoạn nền, nhiễu hồng, số 0.
- **Tương tác đích × ngữ cảnh của DirectMD** vẫn dương trên cặp cùng âm: 1,15 [0,53; 1,77]. V2 đo nó trên cặp khác âm nên chưa chắc; nay có bằng chứng tốt hơn, dù là phân tích phụ. Với 7c19bf8 thì chưa rõ: hai trong bốn cách điền cho khoảng chạm 0.
- **Đầu học lại** (DirectMD, học trên dev) chỉ được nghe một phần, AUC cùng âm: nền 0,529; ngữ cảnh 0,636; âm đích 0,656; tất cả 0,763. Ngữ cảnh một mình gần bằng âm đích một mình.
- Khi đã biết lời câu, ngữ cảnh một mình chỉ thêm 0,007 [0,002; 0,011] và âm đích thêm 0,011 [0,004; 0,017]. Nghe cả hai thêm nhiều hơn tổng của chúng.

### Phase 4: nhiễu và kênh

37 điều kiện trên mọi âm, cả 30 người. Mô tả, không có phép thử. Mọi SNR đặt trên dải trên 80 Hz và đo lại đúng mức định đặt.

| Đổi so với bản sạch | AUC, DirectMD | AUC, 7c19bf8 | Báo lỗi nhầm, DirectMD | Báo lỗi nhầm, 7c19bf8 |
|---|---|---|---|---|
| Bản sạch | 0,869 | 0,746 | 10,3% | 6,8% |
| Nhiễu phòng 20 dB | −0,007 | −0,016 | +0,9 | +1,7 |
| Nhiễu phòng 10 dB | −0,016 | −0,050 | +1,6 | +6,6 |
| Giọng nền 10 dB | −0,019 | −0,055 | +1,5 | +8,4 |
| Giọng nền 5 dB | −0,032 | −0,106 | +2,7 | +16,3 |
| Nhiễu phòng 10 dB, chỉ ở khoảng lặng | +0,001 | +0,001 | +0,3 | +0,8 |
| Vang 0,6 giây | −0,029 | −0,061 | +5,2 | +9,2 |
| MP3 / Opus / μ-law 8 kHz | −0,001 / 0,000 / −0,003 | +0,003 / −0,001 / −0,006 | −0,2 / −0,1 / +0,1 | +0,3 / −0,1 / +1,0 |
| Đối chứng (chấm lại, đổi tần số, lọc 80 Hz) và âm lượng ±12 dB | ≤ 0,001 | ≤ 0,001 | ≤ 0,1 | ≤ 0,1 |

- **Nhiễu làm 7c19bf8 báo lỗi nhầm nhiều hơn hẳn**, đồng thời bỏ sót ít lỗi hơn: điểm bị đẩy lên. Ngưỡng cố định vì vậy không còn đúng khi có nhiễu. DirectMD thay đổi ít hơn ở cả hai phía.
- **Nhiễu chỉ gây hại khi chồng lên tiếng nói.** Đặt ở khoảng lặng, AUC đổi không quá 0,008.
- Cùng chiều với test ở các nhiễu mạnh. Đây là biến đổi mô phỏng, không phải phòng hay thiết bị thật.

Khoảng tin cậy và mọi điều kiện: [bảng](tables_fresh.md), [hình](figures/fresh_corruption.png).

### Phase 5: im lặng

- Biết lời câu giúp chọn đúng lúc im lặng, ở cả hai hệ (K4). Điều này gần như đoán trước được vì người mới đọc cùng bộ câu.
- Đặc trưng bỏ vùng thêm vào đó: DirectMD +0,0005 [0,0001; 0,0009], tức hơi **tệ** hơn; 7c19bf8 −0,0003 [−0,0005; −0,0002]. Với 21 người đủ điều kiện, cả hai nằm trong mức ±0,001 đặt trước là không đáng kể. Trên cả 30 người, DirectMD là +0,0009 [0,0004; 0,0014], vượt mức này theo hướng xấu. Kết luận: không có lợi, có thể hơi hại.
- Độ bất đồng giữa 5 seed không giúp gì: +0,0006 và +0,0009, hơi tệ hơn.
- **Cái giá với người học.** Trả lời 80% số âm làm tỉ lệ phán đoán sai giảm từ 15,3% xuống 7,0% (DirectMD). Nhưng tỉ lệ lỗi thật được chỉ ra giảm từ 64% xuống 31%: hệ im lặng nhiều nhất đúng ở chỗ người học đọc sai.
- M4 không đổi. Không đề xuất đưa chính sách này vào sản phẩm.

## 4. Trạng thái

| Phần | Trạng thái |
|---|---|
| Manifest, niêm phong, chống ghi đè | IMPLEMENTED, UNIT-TESTED |
| K1–K4, cả hai hệ | EXPERIMENT-RUN, SUPPORTED (người mới, câu quen) |
| Chiều của K1–K4 trên test rồi trên nhóm mới | REPRODUCED |
| Bỏ vùng giúp im lặng | EXPERIMENT-RUN, NOT-SUPPORTED |
| Bất đồng giữa seed giúp im lặng | EXPERIMENT-RUN, NOT-SUPPORTED |
| IG so với Shapley cùng điểm đầu, cuối | EXPERIMENT-RUN, chỉ mô tả |
| Tiếng bíp cài sẵn | EXPERIMENT-RUN, INCONCLUSIVE: ba trong bốn đầu học kém |
| Nhiễu và kênh mô phỏng | EXPERIMENT-RUN, UNIT-TESTED; chỉ mô tả |
| Mức tăng K1 với bảng lời câu lớn hơn | EXPERIMENT-RUN, hậu nghiệm; nhỏ hơn nhiều |
| Câu mới không có ở dev | INCONCLUSIVE: 434 cặp, K1 +0,10 [−0,01; 0,22] và +0,15 [0,02; 0,29] |
| Phòng thật, thiết bị thật; người nghe đánh giá | BLOCKED: không có dữ liệu, và yêu cầu là không có người |
| Người Việt học tiếng Anh | Không chạy mới. Chỉ còn mô tả 4 người ở V2 |

## 5. Giới hạn

- **Một bộ dữ liệu.** EpaDB, người nói tiếng Tây Ban Nha, đọc bộ câu cố định; 59 trong 73 câu của nhóm mới đã có ở dev. Kết quả không nói gì về người Việt.
- **21–27 trong 30 người** đủ điều kiện, theo quy tắc khóa trước. Trên cả 30 người, K1 là +0,035 và +0,027.
- **Mốc lời câu đã khóa là mốc yếu.** Nó chỉ học từ 10 người và chỉ biết hai âm kề. Bảng từ 49 người làm K1 còn khoảng một phần ba đến hơn một nửa; thêm vị trí trong câu thì khoảng của 7c19bf8 chạm 0 (Agent H). So ở cùng mức lời câu dựa trên một đường thẳng chung và điểm lời câu có nhiễu, nên có thể trừ chưa đủ.
- **Bảng lời câu dùng nhãn lỗi của chính bộ câu này.** Nó là mốc để diễn giải, không phải hệ có thể đem dùng cho câu bất kỳ.
- **Audio đã sửa có thể lệch khỏi tiếng nói tự nhiên** theo cách bảng kiểm không thấy.
- Ranh giới âm do máy căn. Nhãn không cho biết lỗi nằm ở đâu trong âm.
- Hiệu ứng trên logit của hai hệ không so trực tiếp được với nhau vì thang khác nhau.
- 4 bài trong tổng quan tài liệu chỉ đọc qua tóm tắt. WavLM không được dùng vì cần tải model.

## 6. Tài liệu kèm

[Tổng quan](literature_review.md) · [Lỗ hổng](methodology_gap_analysis.md) · [Protocol](experimental_protocol.md) · [Bất đồng giữa agent](agent_disagreements.md) · [Soát phát biểu](claims_audit.md) · [Tái lập](reproducibility.md) · [Thay đổi](change_log.md)
