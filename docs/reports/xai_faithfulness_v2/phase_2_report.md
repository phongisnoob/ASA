# Phase 2: bằng chứng âm học

Ngày 2026-12-27. Số liệu lấy từ `results/xai_faithfulness_v2/phase_2/`, bảng đầy đủ ở [phase_2_tables.md](phase_2_tables.md). Ngưỡng, giả thuyết và cách đọc đã chốt trong [kế hoạch](phase_2_plan.md) trước mỗi bước. Ngoặc vuông là khoảng tin cậy 95% theo người nói.

## 1. Kết luận ngắn

1. **Phần thay âm (P1, P2) bị chặn.** Hai bộ nhận dạng âm định dùng thay người nghe không khớp nhãn người đủ tốt. Không nhóm âm nào đạt ngưỡng đã chốt, nên không tạo counterfactual nào. Một cổng thứ hai, dễ hơn và đặt ra sau khi cổng đầu trượt, **cũng trượt**: giám khảo dựa chủ yếu vào phần ngoài âm bị thay nên không kiểm được âm đã ghép (mục 2b).
2. **P3 ra ngược dự đoán ở cả hai hệ, nhưng không dùng để kết luận về đặc tính âm học.** Khi bỏ đi cùng một lượng năng lượng, dải đối chứng ảnh hưởng nhiều hơn dải đặc trưng. Khi bỏ hết cả hai dải, ước lượng đổi dấu, nhưng chỉ DirectMDHead có khoảng tin cậy không chứa 0. Kết quả tùy vào cách định nghĩa "cùng mức can thiệp".
3. **Phase 2 không chứng minh được hai hệ dùng đúng đặc tính âm học, cũng không chứng minh được điều ngược lại.**

## 2. Giám khảo tự động

16.157 âm tự nhiên có nhãn người, 60 người nói ngoài tập test (40 EpaDB, 20 L2-ARCTIC). Mỗi giám khảo chọn giữa âm chuẩn và âm bị đọc thành.

![Giám khảo so với nhãn người](figures/phase_2_judges.png)

| Nhóm âm | wav2vec2-espeak | Allosaurus | Cần |
|---|---|---|---|
| Nguyên âm | 0,722 [0,707; 0,736] | 0,675 [0,656; 0,693] | cận dưới ≥ 0,75 |
| Âm xát | 0,637 [0,602; 0,677] | 0,599 [0,577; 0,624] | |
| Âm tắc | 0,703 [0,661; 0,741] | 0,687 [0,657; 0,717] | |
| Khác | 0,771 [0,744; 0,793] | 0,748 [0,714; 0,778] | |

- **Nhóm "khác" của wav2vec2 chỉ thiếu chút ít** (0,744). Ngưỡng không được hạ, và giám khảo thứ hai cũng không đạt.
- **Ít khả năng do lỗi code.** So với một âm ngẫu nhiên **khác nhóm**, âm mà người chú giải nghe được thắng ở 99,7% và 98,9% số âm đúng.
- **Cách chấm không phải nguyên nhân rõ ràng.** Hai giám khảo dùng chung ký hiệu cho vài cặp âm, như [ɾ] cho cả /t/ và /d/. Bỏ các cặp đó, còn 78% số âm, vẫn không nhóm nào đạt.

### Thăm dò: giám khảo trên âm đọc đúng

Bài kiểm trên dùng **lỗi thật của người học**, vốn hay nằm giữa hai âm. Nhưng bản đổi âm sẽ dùng **âm đọc đúng** của q. Agent review nêu điểm này, tôi tính lại bằng code riêng: giám khảo phân biệt "p đọc đúng" với "q đọc đúng", ngưỡng lấy từ người nói khác.

| Nhóm âm | wav2vec2-espeak | Allosaurus | Lỗi thuộc các cặp đã tính |
|---|---|---|---|
| Nguyên âm | 0,948 [0,940; 0,955] | 0,871 [0,857; 0,884] | 88% |
| Âm xát | 0,957 [0,920; 0,982] | 0,911 [0,880; 0,940] | 76% |
| Âm tắc | 0,973 [0,962; 0,983] | 0,904 [0,881; 0,923] | 57% |
| Khác | 0,981 [0,970; 0,990] | 0,935 [0,906; 0,957] | 67% |

**Kết quả này không gỡ chặn.** Nó được tính sau khi đã biết giám khảo trượt; chỉ gồm cặp có ≥ 20 âm mỗi bên; p và q nằm ở các từ khác nhau nên ngữ cảnh có thể giúp giám khảo; và cặp kém nhất của Allosaurus chỉ đạt 0,56. Nó cũng không áp dụng cho bản "cùng âm sai" của nhánh B, vì bản đó dùng lỗi thật. Vì vậy cần một cổng mới, đặt ra **sau** khi thấy kết quả này.

- Nhãn người cũng có thể sai, nên không tách được phần sai của giám khảo với phần sai của nhãn.

## 2b. Cổng thứ hai, đặt sau khi cổng đầu trượt

Người dùng chọn lập cổng mới: chỉ chiều đúng → sai, giám khảo kiểm trên âm đọc đúng. Quy tắc và mẫu đã commit (`2c1991a`) trước khi giám khảo nghe bản ghép nào. 350 âm của người nói ngoài tập test, mỗi âm 7 bản. Nguồn: `splice_gate.json`.

| Điều kiện | wav2vec2-espeak | Allosaurus | Cần | Kết quả |
|---|---|---|---|---|
| (a) âm tự nhiên, theo nhóm | 0,96–0,98 | 0,87–0,92 | cận dưới ≥ 0,75 | đạt (đã biết trước) |
| (b) âm **đã ghép**, theo nhóm | 0,55–0,59 | 0,53–0,61 | cận dưới ≥ 0,75 | **trượt ở cả bốn nhóm** |
| (c) loại nhiễu / âm khác nhóm (cả hai giám khảo và J3) | 92% / 88% | | ≥ 90% mỗi loại | **trượt** |
| (d) nhận bản tự ghép | 96% | | ≥ 80% | đạt |

Khi âm p đã bị thay bằng q, tỉ lệ bản được wav2vec2 / Allosaurus nhận là q (đủ cả ngưỡng LLR lẫn GOP) chỉ là 15% / 27%. Bản "đổi âm" qua đủ mọi điều kiện chỉ có 4%. Ở điều kiện (c), phần lớn việc loại bản xấu đến từ phép đo âm học J3, không phải từ giám khảo.

**Vì sao trượt.** Reviewer độc lập dựng lại toàn bộ 2.450 bản và xác nhận phép ghép đúng chỗ, điểm và ngưỡng đúng; đây không phải lỗi code. Theo reviewer, điểm của giám khảo có dịch về phía q ở khoảng 71–72% số bản, nhưng mức dịch trung vị (0,71 và 1,12) nhỏ hơn nhiều so với mức cần để vượt ngưỡng (4,69 và 3,01). (Các số của reviewer trong đoạn này không được lưu thành artifact trong repo, nên không truy lại được từ đây.) Nghĩa là giám khảo **chủ yếu dựa vào phần nằm ngoài đoạn bị thay**, và chỉ phản ứng yếu với chính đoạn đó.

Phân tích thêm bằng wav2vec2 (`splice_context.json`), thay âm đích bằng nhiễu rồi hỏi "p hay q" (đoán mò là 50%):

| Vẫn chọn p | nguyên âm | âm xát | âm tắc | khác |
|---|---|---|---|---|
| Chỉ âm đích thành nhiễu | 83% | 100% | 85% | 98% |
| Rộng thêm 100 ms mỗi bên | 60% | 86% | 47% | 85% |
| Rộng thêm 100 ms, đòi cả GOP | 39% | 56% | 24% | 26% |

Đỉnh bằng chứng nằm trong khoảng M2 ở 92–98% số âm của ba nhóm đầu, nhưng chỉ 66% ở nhóm "khác"; với nhóm này không loại trừ được lỗi ranh giới. Không tách được ba cách giải thích: giám khảo học cấu trúc từ; âm bên cạnh mang dấu vết của âm đích; hoặc riêng đoạn âm (trung vị khoảng 60 ms) vốn đã mơ hồ.

**Kết luận:** P1 vẫn bị chặn. Không ghép âm nào của tập test và hai hệ MDD chưa chấm bản ghép nào. Không lập cổng thứ ba: hai cổng đã trượt vì hai lý do khác nhau, thử tiếp tới khi đạt sẽ làm mất ý nghĩa của cổng. Muốn đi tiếp cần người nghe. Một bộ phân loại chỉ nghe riêng đoạn âm có thể cũng không đủ: bản thử đơn giản của reviewer chỉ đạt 0,77 trên âm tự nhiên (số này cũng không có artifact).

Giới hạn: kết quả này thuộc về hai bộ nhận dạng và một cách chấm; nhóm "khác" của EpaDB chỉ gồm một cặp (/ɹ/ → /ɝ/).

## 3. P3: che dải tần

**Đã chạy:** 95 câu, 190 âm, 10 người nói EpaDB để kiểm định; 40 câu, 80 âm, 4 người nói L2-ARCTIC tiếng Việt, chỉ mô tả. Điểm của âm thanh gốc lệch kết quả đã công bố của 7c19bf8 tối đa 0,0062 logit.

![Che dải tần](figures/phase_2_bands.png)

"Trong âm đích" nghĩa là trong khoảng thời gian do căn chỉnh M2 đặt cho âm chuẩn, không phải ranh giới do người đánh dấu. Nhãn đúng hay sai thì do người chú giải ghi.

Hiệu của |thay đổi logit|, dải đặc trưng trừ dải đối chứng, trên EpaDB. Dự đoán: dương.

| Cách can thiệp | DirectMDHead | 7c19bf8 |
|---|---|---|
| **P3: bỏ cùng năng lượng** | −0,92 [−1,25; −0,60], p = 0,012 | −1,08 [−1,42; −0,73], p = 0,012 |
| Như trên, chỉ âm có hai dải chênh dưới 2 lần (41 âm) | −0,28 [−0,79; 0,24] | −0,84 [−1,61; −0,07] |
| Bỏ hết cả hai dải | 0,70 [0,11; 1,28] | 0,45 [−0,19; 1,09] |
| Bỏ hết cả hai dải, không tính nhóm "khác" | −0,05 [−0,66; 0,55] | −0,24 [−0,84; 0,36] |
| P3, chỉ 33 âm có dải đối chứng mạnh hơn | 0,27 [−0,07; 0,61] | 0,75 [0,06; 1,43] |

p hiệu chỉnh Holm trên 6 phép, tính cả bốn phép bị chặn; 0,0117 là mức nhỏ nhất có thể đạt. Các dòng sau chỉ mô tả; hai dòng cuối được thêm sau review.

**Vì sao không kết luận:** dải đối chứng thường yếu hơn nhiều, trung vị chỉ bằng 0,16 lần năng lượng dải đặc trưng. Muốn bỏ cùng năng lượng thì phải xóa hẳn dải đối chứng, còn dải đặc trưng chỉ giảm nhẹ. Kế hoạch đã nêu điểm yếu này trước khi chạy và chốt rằng nếu hai cách trái dấu thì không kết luận. Dòng cuối của bảng cũng cho thấy điều đó: khi dải đối chứng là dải mạnh hơn, P3 đổi sang dương. Dấu của P3 đi theo dải nào bị xóa hẳn.

**Dải đối chứng không trung tính với nguyên âm.** Dải đặc trưng của nguyên âm là 331–1.196 Hz, chủ yếu là vùng F1, vì quy tắc so nguyên âm với các nhóm khác chứ không so các nguyên âm với nhau. Dải đối chứng của 56/79 nguyên âm EpaDB là 1.196–2.787 Hz, nơi thường có F2. Nguyên âm lại là nhóm kéo P3 xuống mạnh: −1,47 và −2,06.

**Theo nhóm âm (EpaDB, bỏ hết cả hai dải):** chỉ nhóm "khác" (âm mũi, lỏng, lướt, cùng 3 âm /h/, /dʒ/ trong 41) có hiệu dương rõ: 3,69 [2,25; 5,14] và 2,75 [1,56; 3,94]. Hiệu dương chung đến từ nhóm này. Đây **không** phải bằng chứng về đặc tính của âm mũi hay âm lỏng: dải đặc trưng của nhóm là hai dải thấp nhất, còn dải đối chứng có trung vị chỉ bằng 0,03 lần năng lượng. Có thể hai hệ chỉ nhạy với tần số thấp nói chung.

**Theo loại nhãn:** P3 âm ở cả âm đúng và âm bị thay, ở cả hai hệ.

![Ảnh hưởng của từng dải](figures/phase_2_band_profile.png)

- **Tính trung bình mọi âm**, xóa một trong hai dải thấp nhất (dưới khoảng 700 Hz) làm điểm đổi nhiều nhất. Hai dải này thường chứa nhiều năng lượng nhất, nên đây không phải độ nhạy trên cùng một lượng năng lượng. Từng nhóm âm có thể khác: với nguyên âm EpaDB, 7c19bf8 nhạy với dải 1,2–1,9 kHz hơn dải thấp nhất.
- **Che dải ở xa âm đích vẫn đổi điểm nhiều.** Ở dải thấp nhất trên EpaDB: 0,80 so với 1,12 trong âm đích (DirectMDHead), 0,99 so với 1,01 (7c19bf8). Vùng xa dài hơn nhiều nên hai số này không so được từng mili giây, nhưng cho thấy thay đổi điểm không chỉ đến từ âm đích.

## 4. Theo loại lỗi

Số âm trong toàn tập test; P3 chỉ dùng 95 + 95 âm EpaDB và 40 + 40 âm L2-ARCTIC (đúng + bị thay).

| Loại | EpaDB | L2-ARCTIC tiếng Việt | Trạng thái |
|---|---|---|---|
| Đúng | 4.719 | 15.217 | lấy mẫu cho P3 |
| Thay âm | 904 | 3.341 | lấy mẫu cho P3 |
| Mất âm | 75 | 1.564 | không can thiệp: trong khoảng đích không có âm thật |
| Thêm âm, méo âm | – | – | không đánh giá được: hai hệ không có nhãn này |

## 5. Chưa làm

| Việc | Lý do |
|---|---|
| Thay âm, bảng đích × ngữ cảnh, liên hệ giữa đặc tính và điểm | cần bản ghép đạt kiểm, mà chưa có cách kiểm |
| Độ phẳng phổ, rolloff, độ hữu thanh, VOT | chỉ cần cho các việc trên |
| Đánh giá bằng người | người dùng chọn không dùng người nghe; **blocker còn mở** |

Nguồn âm của mẫu test đã chọn và ghi lại xuất xứ trong `splice_donors.csv`, nhưng chưa dùng vì cổng trượt.

## 6. Giới hạn

- **Quyết định OP1/OP2 của 7c19bf8 ở phase này** dùng cách phủ quyết của v1 (so theo tâm khung), không phải cách của M4 (cả vùng thu nhận), như R06 trong sổ rủi ro. P3 chỉ dùng logit nên không bị ảnh hưởng.
- Âm thanh bị che dải tần là dữ liệu lạ với model. P3 chỉ đo độ nhạy, không đo model dùng thông tin gì khi nghe bình thường.
- Căn chỉnh M2 có thể lệch ranh giới, nên một phần âm bên cạnh có thể bị che theo.
- Dải đặc trưng lấy bằng quy tắc thống kê cho cả nhóm, nên thô về ngữ âm. Dải 4–8 kHz hợp với /s, z/ hơn với /v, ð/. Với âm tắc, các dải gần như ngang điểm, nên việc EpaDB và L2-ARCTIC ra hai dải khác nhau không phải phát hiện ngữ âm; khoảng đóng, tiếng bật và VOT bị trộn chung.
- Bảng ký hiệu IPA sang 39 âm bỏ sót vài âm như [x], [ɣ]. Chưa đo ảnh hưởng.
- Cách chọn dải đối chứng đã đổi hai lần vì quá ít âm dùng được, trước khi hai hệ chấm.
- Mỗi câu chỉ có một âm đúng và một âm bị thay.

## 7. Cổng nghiệm thu

| Điều kiện | Trạng thái |
|---|---|
| Test khứ hồi STFT và giữ nguyên ngoài vùng can thiệp | đạt. Có test về nguồn âm và loại bản hỏng |
| Nguồn âm có xuất xứ và nhãn ngữ âm | có (`splice_donors.csv`), chưa dùng |
| Kiểm độ tự nhiên và danh tính âm | **blocker**: giám khảo trượt cả hai cổng, không có người nghe |
| Phân tầng theo loại lỗi | đạt trong phạm vi nhãn có sẵn |
| Không kết luận từ can thiệp không hợp lệ | đạt |
| Review độc lập | ba agent đã review; bản sửa chưa được soát lại ([chi tiết](phase_2_agent_review.md)) |

**Phase 2 chưa qua cổng, và dừng ở đây.** Phần che dải tần đã xong. Phần thay âm là blocker còn mở. Người dùng đã yêu cầu làm tiếp các phase sau; các phase đó không được dựa vào counterfactual ngữ âm.
