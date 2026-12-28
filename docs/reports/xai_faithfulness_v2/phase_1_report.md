# Phase 1: độ tin cậy của attribution

Ngày 2026-12-27. Số liệu lấy từ `results/xai_faithfulness_v2/phase_1/`; phần lớn có trong [phase_1_tables.md](phase_1_tables.md), file sinh tự động. Giả thuyết và cách đọc kết quả đã chốt trong [kế hoạch](phase_1_plan.md) trước khi chạy. Ngoặc vuông là khoảng tin cậy t 95% theo người nói.

## 1. Kết luận ngắn

1. **IG phụ thuộc đáng kể vào baseline.** Đổi baseline từ im lặng sang pink noise, Spearman của \|IG\| chỉ còn 0,29 [0,26; 0,31] với DirectMDHead và 0,31 [0,27; 0,35] với 7c19bf8. Không phát hiện khác biệt so với độ giống giữa hai âm **khác nhau** trong cùng câu, cùng baseline (0,28 và 0,27). Mọi kết luận từ IG phải nêu baseline.
2. **Bản đồ không ổn định trước nhiễu nhẹ.** Thêm nhiễu 30 dB, Spearman còn 0,41 và 0,39; thay khoảng lặng, còn 0,46 và 0,43. Chỉ phép dời 100 ms đạt mốc 0,7.
3. **Trong cửa sổ đã chốt (âm đích ± 40 ms), attribution không tập trung hơn khi model đã học.** DirectMDHead còn phân tán **hơn** chính mạng này khi khởi tạo ngẫu nhiên, ngược dự đoán. Với 7c19bf8, không phát hiện khác biệt. Kết quả này **phụ thuộc độ rộng cửa sổ** (mục 6).
4. **Đổi nhãn huấn luyện làm bản đồ đổi**, nhiều hơn đổi seed. Nhưng nhãn nhiễu cũng gây ra điều đó, nên đây không phải bằng chứng model hiểu lỗi phát âm.
5. **IG vẫn có thông tin**, và tốt hơn hẳn bản đồ dịch ngẫu nhiên khi xóa hoặc giữ khung. Tuy vậy, occlusion đơn giản tốt hơn IG ở Comprehensiveness trên EpaDB.

Khuyến nghị (chưa thử với người học): không dùng một bản đồ IG đơn lẻ để giải thích vì sao một âm bị chấm sai.

## 2. Đã chạy gì

- **Mẫu:** 95 câu, 190 âm, 10 người nói EpaDB để kiểm định; 40 câu, 80 âm, 4 người nói L2-ARCTIC tiếng Việt, chỉ mô tả.
- **Kết quả tính:** 10.800/10.800 bản đồ và 540/540 lượt Comprehensiveness/Sufficiency ở trạng thái `ok`. Trong đó 1.100 bản đồ có cờ `low_delta`, phần lớn là của model bị ngẫu nhiên hóa, và 72 có cờ `not_converged`. 540 bản đồ gradient × input không có hai cờ này.
- **Tính lại 5%** trong tiến trình khác trên cùng loại GPU: 540/540 trùng, cosine nhỏ nhất 0,99999999999985.
- **Thiết bị:** GPU L4 trên Colab. Toàn bộ mã nguồn, trọng số và âm thanh trùng mã nhận dạng `c556375d7b29`.

## 3. Bảy phép kiểm định trên EpaDB

![Bảy phép kiểm định trên EpaDB](figures/phase_1_confirmatory.png)

| Phép | DirectMDHead | 7c19bf8 | Đọc là |
|---|---|---|---|
| **H1** đổi baseline, trừ mức tham chiếu | 0,011 [−0,075; 0,097], p = 0,79 | 0,035 [−0,039; 0,110], p = 0,71 | không phát hiện khác biệt |
| **H2** biến đổi nhỏ, trừ mức tham chiếu | 0,271 [0,170; 0,372], p = 0,014 | 0,247 [0,158; 0,336], p = 0,014 | đúng dự đoán |
| **H3** log₂ mức tập trung, so với model ngẫu nhiên | −0,187 [−0,259; −0,114], p = 0,014 | 0,060 [−0,045; 0,165], p = 0,71 | DirectMDHead **ngược** dự đoán; 7c19bf8 không phát hiện khác biệt |
| **H4** seed trừ hoán vị nhãn | 0,313 [0,265; 0,361], p = 0,014 | không áp dụng | đúng dự đoán |

p đã hiệu chỉnh Holm trên 7 phép. 0,0137 là mức nhỏ nhất có thể đạt với 10 người nói. **Bỏ các ca có cờ không làm đổi kết luận nào**; vẫn đủ 10 người nói. Theo kế hoạch, cờ `low_delta` của model ngẫu nhiên và head học nhãn hoán vị không phải lý do loại.

**Khoảng tin cậy theo câu** (bootstrap, chỉ nói về đúng 10 người này) hẹp hơn: H1 của 7c19bf8 là [0,006; 0,064], không chứa 0. Khoảng theo người nói thì chứa 0, nên không phát biểu được cho người nói mới. Các phép còn lại cho cùng kết luận ở cả hai khoảng.

**Đối chứng phải đọc kèm:**

- **H1, mức tham chiếu khá chặt** (thăm dò): hai bản đồ của mức tham chiếu dùng chung baseline, nên giống nhau một phần vì vậy. So với độ giống khi đổi **cả** âm lẫn baseline (0,13 và 0,15), hai baseline của cùng một âm giống nhau hơn: chênh 0,163 [0,124; 0,201] và 0,162 [0,121; 0,203]. Vậy H1 nói rằng đổi baseline làm bản đồ đổi nhiều **ngang** đổi âm. Nó không nói rằng bản đồ mất hết thông tin riêng của âm đích.
- **H1, model ngẫu nhiên:** trên mẫu phụ, −0,146 [−0,305; 0,013] và −0,055 [−0,180; 0,070]. Cũng không có dấu hiệu dương.
- **H2:** model ngẫu nhiên cho **lớn hơn** model đã học: 0,440 so với 0,248 ở DirectMDHead, 0,451 so với 0,253 ở 7c19bf8 (không kiểm định phần chênh). H2 đạt nghĩa là biến đổi nhỏ làm bản đồ đổi ít hơn đổi sang âm khác. Nó không cho thấy sự giống nhau đến từ việc học.
- **H2 gộp ba biến đổi rất khác nhau** (thăm dò): phần lớn hiệu đến từ phép dời 100 ms (0,49 và 0,47). Riêng nhiễu 30 dB chỉ hơn mức tham chiếu 0,13 [0,01; 0,26] và 0,11 [−0,002; 0,23].
- **H3:** với cách khởi tạo của thư viện `transformers`, kết quả vẫn cùng chiều: −0,364 [−0,485; −0,242] ở DirectMDHead, 0,059 [−0,174; 0,293] ở 7c19bf8. Tính riêng từng seed, seed 1 của DirectMDHead có khoảng tin cậy chạm 0 (−0,107 [−0,215; 0,001]).
- **H4:** hai head học **cùng một bộ nhãn nhiễu** giống nhau 0,681, chỉ kém hai head cùng nhãn thật (0,721) một chút: 0,040 [0,021; 0,058]. Hai head học hai bộ nhãn nhiễu khác nhau chỉ giống 0,415. Vậy H4 cho thấy bản đồ theo bộ nhãn đã học, dù bộ nhãn đó có nghĩa hay không.

**L2-ARCTIC (mô tả, 4 người):** H2 và H4 cùng chiều với EpaDB (0,52 và 0,51; 0,30). H1 dương, 0,13 [0,04; 0,23] và 0,16 [0,08; 0,24], vì mức tham chiếu ở đây thấp (0,10 và 0,09), không phải vì hai baseline giống nhau hơn: Spearman chỉ 0,23 và 0,25. H3 có khoảng rất rộng, chứa 0.

## 4. Độ ổn định

![Phân phối độ giống sau ba biến đổi nhỏ](figures/phase_1_stability.png)

Spearman của \|IG\| trên EpaDB:

| Biến đổi | DirectMDHead | 7c19bf8 | Cận dưới ≥ 0,7 |
|---|---|---|---|
| Nhiễu 30 dB | 0,412 [0,371; 0,453] | 0,386 [0,345; 0,426] | không |
| Thay khoảng lặng | 0,463 [0,419; 0,507] | 0,430 [0,392; 0,468] | không |
| Dời 100 ms | 0,771 [0,742; 0,799] | 0,746 [0,709; 0,783] | có |

- Thay khoảng lặng không đổi lời nói, nhưng vẫn làm bản đồ đổi nhiều, chỉ ít hơn thêm nhiễu một chút.
- Thêm nhiễu còn đẩy một phần attribution sang khoảng lặng: +0,05 [0,02; 0,09] và +0,06 [0,03; 0,10] tổng \|IG\|.
- Bản đồ đổi dù quyết định OP2 hầu như giữ nguyên. Trên các ca quyết định không đổi, Spearman vẫn chỉ 0,41 và 0,39 khi thêm nhiễu.
- **Khung mạnh nhất cũng không ổn định:** sau hai biến đổi đầu, chỉ 51–58% số khung trong nhóm 10% cao nhất còn ở lại nhóm đó (Jaccard 0,36–0,43). Dấu thì ổn định hơn: 84–87% khung giữ nguyên dấu.
- Mốc 0,7 là quy ước tự đặt.

## 5. Ảnh hưởng của baseline

![Độ giống giữa các baseline](figures/phase_1_baselines.png)

- Trong 10 cặp baseline, Spearman trên EpaDB từ 0,25 đến 0,46. Giống nhất là hai bản cùng dùng pink noise, chỉ khác cách chuẩn hóa: chỉ cách chuẩn hóa thôi cũng đủ làm bản đồ khác hẳn.
- Kết quả tương tự trên L2-ARCTIC: 0,17 đến 0,39.
- **Tính cả dấu thì còn lệch hơn:** giữa im lặng và pink noise, cosine chỉ 0,17 [0,07; 0,27] và 0,14 [0,02; 0,26]. Trong nhóm khung mạnh nhất, 60% và 58% giữ nguyên dấu, trong khi đoán bừa là 50%.

## 6. Ngẫu nhiên hóa model

![Độ giống sau khi khởi tạo lại từng phần](figures/phase_1_randomisation.png)

- Bản đồ **có** phản ứng với tham số model. Chỉ khởi tạo lại head, Spearman còn 0,43 và 0,39; khởi tạo lại cả các tầng Transformer, còn 0,20–0,26.
- Mức còn lại không về 0, trong khi dịch bản đồ theo thời gian cho khoảng 0,00. Một phần bản đồ đến từ âm thanh và kiến trúc, không từ những gì đã học.
- Khởi tạo lại thêm CNN làm Spearman tăng lại lên 0,35. Lúc này đầu vào của IG cũng đổi, nên không so trực tiếp với các dòng trên.
- **Mức tập trung (± 40 ms) tùy phần bị khởi tạo lại:** hiệu log₂ từ −0,50 đến +0,29 ở DirectMDHead, từ −0,32 đến +0,55 ở 7c19bf8. Model 7c19bf8 đã học tập trung hơn bản chỉ khởi tạo lại head (0,22 [0,10; 0,34]), head và tầng 15–18 (0,29 [0,15; 0,43]), hay vị trí và phép chiếu (0,55 [0,39; 0,72]).
- **H3 phụ thuộc độ rộng cửa sổ** (thăm dò, EpaDB, log₂ model đã học trừ model ngẫu nhiên):

| Nới mỗi bên | DirectMDHead | 7c19bf8 |
|---|---|---|
| 0 ms | −0,61 [−0,74; −0,47] | −0,35 [−0,47; −0,22] |
| **40 ms (đã chốt)** | −0,19 [−0,26; −0,11] | 0,06 [−0,05; 0,16] |
| 100 ms | −0,03 [−0,09; 0,03] | 0,20 [0,12; 0,29] |
| 200 ms | 0,05 [−0,01; 0,10] | 0,26 [0,20; 0,33] |

So với model ngẫu nhiên, model đã học đặt ít attribution hơn vào **ngay trong** âm đích, và nhiều hơn vào vùng lân cận. Với 7c19bf8, tính rộng ra 100–200 ms thì model đã học tập trung hơn. Kết quả ngược của H3 vì vậy không nên đọc là "model đã học nhìn ra xa âm đích".

## 7. Đổi nhãn huấn luyện

- Trong ô người nói × âm của EpaDB, head học nhãn thật đạt AUC 0,80–0,82; năm head học nhãn hoán vị trung bình 0,488. Trên L2-ARCTIC là 0,85 và 0,480. Mức này gần 0,5 như kỳ vọng nên H4 được tính.
- Hai head cùng nhãn thật chỉ khác seed đã làm Spearman giảm còn khoảng 0,71 trên EpaDB, dù AUC gần như nhau.

## 8. Comprehensiveness và Sufficiency

EpaDB, theo logit:

| | IG | Occlusion | IG dịch ngẫu nhiên | IG trừ occlusion |
|---|---|---|---|---|
| Comprehensiveness (cao là tốt), DirectMDHead | 1,92 | 2,42 | 0,59 | −0,51 [−0,70; −0,32] |
| Comprehensiveness, 7c19bf8 | 3,59 | 4,04 | 0,96 | −0,45 [−0,63; −0,26] |
| Sufficiency (thấp là tốt), DirectMDHead | 1,18 | 1,01 | 2,13 | 0,17 [−0,16; 0,50] |
| Sufficiency, 7c19bf8 | 1,41 | 1,36 | 3,70 | 0,05 [−0,19; 0,29] |

IG hơn bản dịch ngẫu nhiên ở cả bốn dòng, khoảng tin cậy của hiệu không chứa 0. Occlusion có lợi thế sẵn: nó đo chính phép xóa mà Comprehensiveness dùng để chấm. Trên L2-ARCTIC, 7c19bf8 cũng cho occlusion tốt hơn ở cả hai thước đo: −1,04 [−1,46; −0,62] và 0,63 [0,37; 0,89]. Đây là phân tích phụ, không kiểm định.

## 9. Giới hạn

- Khoảng tin cậy cho người nói mới dựa trên 10 người EpaDB. Bốn người L2-ARCTIC không đủ để kiểm định.
- IG tính trên khung CNN, không phải trên waveform. Kết luận không tự động áp dụng cho IG trên waveform.
- Spearman trên mọi khung bị ảnh hưởng bởi nhiều khung có giá trị nhỏ. Với các biến đổi nhỏ, cosine cao hơn (0,68 và 0,62 khi thêm nhiễu) nhưng vẫn cách xa 1. Khi đổi từ im lặng sang pink noise, cosine còn thấp hơn Spearman.
- H3 chỉ nói về cửa sổ ± 40 ms; xem mục 6. Model DirectMDHead ngẫu nhiên có 40–57% bản đồ với \|Δf\| dưới 0,1 logit (7c19bf8: 8–12%). Agent review tính lại H3 khi chỉ giữ các ca trên ngưỡng này và vẫn được kết quả ngược dấu.
- Mẫu EpaDB **không có ca mất âm** và phân tầng theo quyết định đổi chỉ có 8 câu.
- **Khác nhau giữa hai GPU:** so 202 bản đồ IG có sẵn từ RTX 3050 với L4, trung vị của 1 − cosine là 1,6e-6, nhưng 5 ca vượt 0,001, cao nhất 0,039 (Spearman 0,91). Tất cả là model đã học, trên **một** người nói EpaDB. 24 ca dừng ở **số bước IG khác nhau**, gồm cả 5 ca trên; khi cùng số bước, lệch cao nhất 0,0004. Vì sao số bước khác nhau thì chưa rõ. Quy tắc dừng kiểm completeness, tức kiểm tổng, nên không bảo đảm từng khung đã hội tụ. Mức lệch này nhỏ so với các thay đổi ở mục 4 và 5, và mọi bản đồ dùng cho kết luận đều tính trên cùng loại GPU.
- GPU RTX 3050 từng trả sai mã kiểm trọng số (kế hoạch, mục 10). Kết quả ở đây không dùng bản đồ của máy đó.

## 10. Lỗi đã tìm và sửa

Trước khi chạy: xem [phase_1_agent_review.md](phase_1_agent_review.md) và mục 10 của [kế hoạch](phase_1_plan.md). Khi đọc kết quả: ca lệch ở lần chạy thử từng được coi là đơn lẻ; phép so 202 bản đồ cho thấy không phải, và cho biết nó đi cùng số bước dừng.

Hai agent review độc lập kết quả: tính lại thống kê từ bản ghi thô khớp hoàn toàn; tìm ra hai câu nói quá và nhiều chỗ thiếu, đã sửa. Các mục ghi "thăm dò" là phân tích thêm **sau khi** đã xem kết quả, theo góp ý của họ, lưu ở `exploratory.json`; chúng không thay bảy phép kiểm định.

## 11. Cổng nghiệm thu

| Điều kiện | Trạng thái |
|---|---|
| Completeness ghi cho từng baseline; ca Δ gần 0 xử lý đúng | đạt: mọi bản đồ IG có residual và cờ; phân tích độ nhạy không đổi kết luận |
| Độ ổn định cùng timeline, có phân phối theo ca | đạt: hình ở mục 4, giá trị từng âm trong `attribution_stability.json` |
| Ngẫu nhiên hóa trên bản sao; model gốc không đổi | đạt: 21 bản ghi mã kiểm, mã gốc giống nhau ở cả 21; code dừng nếu trọng số đổi trong lúc chạy; có test |
| Đổi nhãn có huấn luyện lại, chia theo người nói | đạt: 5 + 5 head mỗi phần; AUC hoán vị gần 0,5 |
| Test metric trên model đồ chơi | đạt |
| Kết luận không vượt bằng chứng | đạt sau khi sửa theo review; bản sửa do tác giả tự đối chiếu, agent chưa soát lại |
| Review độc lập, không còn lỗi nghiêm trọng | đạt: không còn lỗi mức cao chưa xử lý. Đây là review của agent AI, không thay cho người |

**Kết luận: Phase 1 qua cổng, Phase 2 được phép bắt đầu.**
