# Phase 3: âm đích, ngữ cảnh và khoảng lặng đóng góp gì

Mọi số lấy từ `results/xai_faithfulness_v2/phase_3/`; bảng đầy đủ ở [phase_3_tables.md](phase_3_tables.md). Ngoặc vuông là khoảng t 95% theo người nói. Kế hoạch chốt ở commit `ae7cb40`, trước lần chấm thật; trước đó có một lần chạy thử trên 20 âm của mẫu để kiểm code và đo thời gian. Các phân tích ghi *hậu nghiệm* được thêm sau khi xem kết quả, theo góp ý của [review độc lập](phase_3_agent_review.md), và nằm ở `exploratory.json`.

## 1. Trả lời ngắn

- **Âm đích là vùng quan trọng nhất cho cả hai hệ.** Bỏ nó làm khoảng cách điểm giữa âm sai và âm đúng giảm 3,36 (DirectMD) và 3,22 logit (7c19bf8) trên EpaDB. Một đoạn xa dài bằng âm đích chỉ làm điểm đổi 0,23–0,30, so với 3,27 và 4,44 khi bỏ âm đích.
- **Khoảng cách điểm của DirectMD được lợi từ âm đích nhiều hơn khi còn ngữ cảnh** (H1: +1,95 [0,74; 3,15], p Holm 0,008). Với 7c19bf8 không thấy điều này ở khoảng cách (−0,05 [−0,97; 0,87]), nhưng **điểm của từng âm ở cả hai hệ đều có tương tác trên EpaDB** (mục 3): 7c19bf8 không phải hệ cộng tính.
- **Không kết luận được âm đích quan trọng hơn toàn bộ tiếng nói còn lại** (H2: +0,35 [−0,47; 1,17] và +1,24 [−0,14; 2,63]); H2 còn phụ thuộc cách điền (mục 3).
- **DirectMD giữ 3,11 trong 7,53 logit khoảng cách khi mọi âm thanh đã bị thay bằng tiếng nền.** Gần như toàn bộ phần này đoán được chỉ từ việc âm đích là âm gì (2,96 trong 3,11, hậu nghiệm). Ở 7c19bf8 phần này ngược chiều trên EpaDB (−1,33 [−1,88; −0,78]) và gần 0 trên L2-ARCTIC.
- **Khoảng lặng đóng góp rất ít:** 0,25 [0,10; 0,39] và 0,01 [−0,16; 0,18] logit.

Đây là phản ứng với phép **bỏ vùng**, không phải cơ chế nhân quả, và không nói gì về dấu hiệu âm học cụ thể.

## 2. Mẫu và cách đo
Mỗi câu một âm sai và một âm đúng. EpaDB: 10 người, 150 câu (141 thay âm, 9 bỏ âm); 109 câu từng dùng ở phase trước. L2-ARCTIC: 4 người, 60 câu (40 thay, 20 bỏ), chưa câu nào từng dùng. Bốn nhóm, công thức và cách bỏ: [phase_3_group_definition.md](phase_3_group_definition.md), [phase_3_formula_audit.md](phase_3_formula_audit.md). Điểm trên câu gốc lệch bản đã công bố nhiều nhất 0,017.

## 3. Phép thử chính (EpaDB, Holm trên 4)

| Giả thuyết | Hệ | Trung bình | p Holm | Kết quả |
|---|---|---|---|---|
| H1 tương tác đích × ngữ cảnh | DirectMD | +1,95 [0,74; 3,15] | 0,008 | đúng dự đoán |
| H1 | 7c19bf8 | −0,05 [−0,97; 0,87] | 0,90 | không thấy |
| H2 đích trừ ngữ cảnh | DirectMD | +0,35 [−0,47; 1,17] | 0,70 | không thấy |
| H2 | 7c19bf8 | +1,24 [−0,14; 2,63] | 0,22 | không thấy |

**Có phụ thuộc cách điền không?** H1 của DirectMD dương với cả ba đoạn nền (1,68–2,12; ba vị trí khác nhau trong cùng một băng nền 12–13 giây, không phải ba nguồn độc lập), số 0 (2,41), nhiễu hồng (1,47) và chuẩn hóa tự do (1,76), khoảng tin cậy đều trên 0. Chỉ trên 41 câu chưa từng dùng, giá trị gần như cũ nhưng khoảng rộng hơn và chạm 0: 1,82 [−0,23; 3,87]. Trên L2-ARCTIC cùng dấu nhưng chưa chắc: 1,52 [−0,73; 3,77]. H1 của 7c19bf8 **phụ thuộc** cách điền: nhiễu hồng cho +0,98 [0,19; 1,77], nền thật cho gần 0. **H2 cũng phụ thuộc:** với DirectMD, nhiễu hồng đổi dấu (−0,27 [−0,92; 0,37]); với 7c19bf8, khoảng tin cậy nằm trên 0 khi điền số 0 (1,40 [0,27; 2,53]) hoặc nhiễu hồng (1,30 [0,14; 2,46]). Các khoảng này chưa hiệu chỉnh, nên H2 vẫn là chưa kết luận.

**Tương tác trên điểm của từng âm (hậu nghiệm, EpaDB).** H1 đo trên hiệu điểm (sai − đúng), nên hai tương tác giống nhau sẽ triệt tiêu:

| Tương tác đích × ngữ cảnh | Âm sai | Âm đúng |
|---|---|---|
| DirectMD | −1,23 [−1,98; −0,48] | −3,18 [−3,94; −2,42] |
| 7c19bf8 | −1,34 [−2,12; −0,55] | −1,29 [−2,06; −0,52] |

Số âm nghĩa là có đủ cả âm đích và ngữ cảnh thì điểm nghi sai hạ nhiều hơn tổng hai phần riêng. H1 của DirectMD dương vì hiệu ứng này mạnh hơn ở âm đúng. Ở 7c19bf8 nó bằng nhau ở hai loại âm nên H1 gần 0. Hiệu H1 giữa hai hệ: +2,00 [0,78; 3,22], p = 0,006 trên EpaDB; +0,91 [−0,42; 2,24] trên L2-ARCTIC (hậu nghiệm, chưa hiệu chỉnh). **Trên L2-ARCTIC tương tác của từng âm ở DirectMD không lặp lại:** +1,48 [−0,32; 3,27] ở âm sai và −0,04 [−2,68; 2,59] ở âm đúng.

## 4. Từng nhóm
![Mất khoảng cách khi bỏ từng nhóm](figures/phase_3_groups.png)

- Tiếng nói gần: mất 1,29 và 1,34 trên EpaDB.
- Tiếng nói xa: DirectMD mất 1,53 [1,08; 1,97], 7c19bf8 chỉ 0,29 [−0,05; 0,64]. Trên L2-ARCTIC không còn chênh rõ (0,65 và 1,18).
- **Phần lớn tác động nằm ở âm đúng.** Bỏ âm đích làm điểm nghi sai của âm đúng tăng 3,84 và 5,10; của âm sai cũng tăng, nhưng ít hơn (0,49 và 1,89). Có hai cách hiểu mà phép đo không tách được: âm thanh của âm đích là bằng chứng "đọc đúng", hoặc tiếng nền ở chỗ đó giống một âm bị bỏ và tự nó gây nghi ngờ.
- Bỏ âm đích đổi quyết định OP1 ở 21–33% số âm trên EpaDB; bỏ cả ngữ cảnh đổi 18–31%.

| Chỉ giữ lại (EpaDB) | DirectMD | 7c19bf8 |
|---|---|---|
| tất cả | 7,53 | 3,86 |
| đích + gần | 5,85 | 3,39 |
| đích + xa | 6,05 | 2,47 |
| đích + lặng | 4,53 | 1,89 |
| chỉ đích | 4,51 | 1,75 |
| chỉ ngữ cảnh và lặng | 4,18 | 0,65 |
| không gì cả | 3,11 | −1,33 |

**Dòng cuối là gì?** Khi mọi âm thanh đã bị thay, hai âm của một cặp nghe cùng một tiếng nền; khác nhau chỉ còn tên âm đích và vị trí, độ dài đoạn. Đoán điểm của mỗi âm bằng trung bình của chính âm đó ở **người nói khác** cho 2,96 trong 3,11 (DirectMD) và −1,35 trong −1,33 (7c19bf8) trên EpaDB; 1,89 trong 2,53 (DirectMD) trên L2-ARCTIC. Reviewer đổi thẳng tên âm trong mô hình trên một phần mẫu và cũng thấy phần lớn đến từ tên âm ở DirectMD; ở 7c19bf8 vị trí và độ dài đoạn cũng đóng góp đáng kể. Đây là điều mô hình **được phép** dùng, vì tên âm là đầu vào; nó cho biết một phần điểm là mức nghi ngờ có sẵn theo từng âm.

## 5. Khoảng cách tới âm đích
![Tác động theo khoảng cách](figures/phase_3_distance.png)

Vành 0–40 ms tác động mạnh nhất. Các vành dài ngắn khác nhau và tiếng nói ở mỗi vành cũng khác nhau, nên **không so trực tiếp độ lớn giữa các vành**. Bỏ hai âm liền kề (1,46 và 2,03) tương đương bỏ toàn bộ tiếng nói trong 100 ms (1,38 và 2,15).

## 6. Tương tác và Shapley
![Tương tác từng cặp](figures/phase_3_interactions.png)

DirectMD: âm đích bổ trợ với cả vùng gần (+0,67) và vùng xa (+0,93); các khoảng này chưa hiệu chỉnh nhiều phép so, và trên L2-ARCTIC cặp đích × xa không lặp lại (−0,36 [−1,34; 0,63]). 7c19bf8: không cặp nào khác 0 rõ.

Shapley chính xác trên đủ 16 liên minh (sai số tổng < 10⁻¹⁴) cho cùng thứ tự: đích 2,42, xa 0,96, gần 0,91, lặng 0,13 (DirectMD); đích 3,37, gần 1,49, xa 0,26, lặng 0,08 (7c19bf8). Đây là tóm tắt bổ sung, không phải bằng chứng nhân quả.

## 7. Ngữ cảnh đi vào biểu diễn ở tầng nào
![Biểu diễn của âm đích đổi theo tầng](figures/phase_3_layers.png)

1 = khác như một âm khác. Vùng xa không chạm tới âm đích ở CNN (0,00), nhưng ngay sau tầng 1 đã là 0,47, và cao nhất 0,58 ở tầng 12–16. Bỏ mọi thứ ngoài âm đích, kể cả khoảng lặng: 0,74 ở tầng 1, 0,84 ở tầng 18. Hai bộ dữ liệu cho cùng dạng đường.

- Phần lớn ảnh hưởng xuất hiện ở **khối đầu tiên** (tích chập vị trí và attention tầng 1; phép đo này không tách hai thứ đó).
- Chuẩn hóa tự do làm riêng CNN đã đổi 0,44 khi bỏ vùng xa: đó là đường đi qua trung bình và độ lệch chuẩn của câu, không phải ngữ cảnh.
- Biểu diễn đổi không cho biết khoảng cách điểm đổi. Trên EpaDB, bỏ vùng xa làm điểm của 7c19bf8 đổi gần bằng bỏ vùng gần (1,91 so với 2,15), nhưng khoảng cách sai–đúng mất ít hơn nhiều (0,29 so với 1,34).

## 8. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Với phép bỏ vùng này, cả hai hệ mất khoảng cách nhiều nhất khi mất âm đích | Hệ chỉ nghe âm đích |
| Khoảng cách của DirectMD không cộng tính giữa âm đích và ngữ cảnh | 7c19bf8 cộng tính, không dùng ngữ cảnh |
| Bỏ ngữ cảnh làm điểm của âm đổi ở hai hệ | Ngữ cảnh *gây ra* phán đoán; hệ học tắt qua ngữ cảnh |
| Một phần khoảng cách của DirectMD còn lại khi không có âm thanh | Hệ không cần nghe |
| Khoảng lặng đóng góp rất ít khi thay bằng nền cùng mức | Mọi thay đổi ở nền đều vô hại (xem Phase 4) |

## 9. Giới hạn
- **Quyết định OP1/OP2 của 7c19bf8 ở phase này** dùng cách phủ quyết của v1 (so theo tâm khung), không phải cách của M4 (cả vùng thu nhận), như R06 trong sổ rủi ro. Logit, tương tác và Shapley không bị ảnh hưởng; các tỉ lệ đổi quyết định có thể lệch rất nhẹ, chưa tính lại.
- Câu bị khoét là câu không tự nhiên. Không người nào nghe kiểm.
- M2 căn thời gian; với âm bị bỏ, "âm đích" không chứa âm đó. Chỉ 9 ca bỏ âm ở EpaDB, không kết luận riêng được.
- 28 trong 120 âm L2-ARCTIC nằm trong câu không có khoảng lặng nào ≥ 0,1 giây, nên tiếng nền giữ mức gốc của nguồn thay vì khớp với câu.
- L2-ARCTIC chỉ có 4 người nói. EpaDB đã được nhìn ở các phase trước.
- Không làm: probe từng tầng, attention rollout (tùy chọn), giá trị Owen (không có thứ bậc nhóm có cơ sở).
