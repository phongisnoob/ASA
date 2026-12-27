# Phase 3: âm đích, ngữ cảnh và khoảng lặng đóng góp gì

Mọi số lấy từ `results/xai_faithfulness_v2/phase_3/`; bảng đầy đủ ở [phase_3_tables.md](phase_3_tables.md). Ngoặc vuông là khoảng t 95% theo người nói. Kế hoạch chốt ở commit `ae7cb40`, trước khi chấm.

## 1. Trả lời ngắn

- **Âm đích là vùng quan trọng nhất cho cả hai hệ.** Bỏ nó làm khoảng cách điểm giữa âm sai và âm đúng giảm 3,36 (DirectMD) và 3,22 logit (7c19bf8) trên EpaDB. Một đoạn xa dài bằng âm đích chỉ làm điểm đổi 0,23–0,30, so với 3,27 và 4,44 khi bỏ âm đích.
- **DirectMD dùng âm đích tốt hơn khi còn ngữ cảnh** (H1: +1,95 [0,74; 3,15], p Holm 0,008). Với 7c19bf8 không thấy điều này (−0,05 [−0,97; 0,87]).
- **Không kết luận được âm đích quan trọng hơn toàn bộ tiếng nói còn lại** (H2: +0,35 [−0,47; 1,17] và +1,24 [−0,14; 2,63]).
- **DirectMD giữ 3,11 trong 7,53 logit khoảng cách khi mọi âm thanh đã bị thay bằng tiếng nền.** Phần này đến từ việc biết âm đích là âm gì, không phải từ âm thanh. 7c19bf8 không có phần này (−1,33).
- **Khoảng lặng gần như không đóng góp:** 0,25 và 0,01 logit.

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

**Có phụ thuộc cách điền không?** H1 của DirectMD dương với cả ba nguồn nền (1,68–2,12), số 0 (2,41), nhiễu hồng (1,47) và chuẩn hóa tự do (1,76), khoảng tin cậy đều trên 0. Chỉ trên 41 câu chưa từng dùng, giá trị gần như cũ nhưng khoảng rộng hơn và chạm 0: 1,82 [−0,23; 3,87]. Trên L2-ARCTIC cùng dấu nhưng chưa chắc: 1,52 [−0,73; 3,77]. H1 của 7c19bf8 **phụ thuộc** cách điền: nhiễu hồng cho +0,98 [0,19; 1,77], nền thật cho gần 0.

## 4. Từng nhóm
![Mất khoảng cách khi bỏ từng nhóm](figures/phase_3_groups.png)

- Tiếng nói gần: mất 1,29 và 1,34 trên EpaDB.
- Tiếng nói xa: DirectMD mất 1,53 [1,08; 1,97], 7c19bf8 chỉ 0,29 [−0,05; 0,64]. Trên L2-ARCTIC không còn chênh rõ (0,65 và 1,18).
- **Phần lớn tác động nằm ở âm đúng.** Bỏ âm đích làm điểm nghi sai của âm đúng tăng 3,84 và 5,10; của âm sai cũng tăng, nhưng ít hơn (0,49 và 1,89). Âm thanh của âm đích chủ yếu cung cấp bằng chứng "đọc đúng".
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

## 5. Khoảng cách tới âm đích
![Tác động theo khoảng cách](figures/phase_3_distance.png)

Vành 0–40 ms mạnh nhất tính trên mỗi mili giây. Các vành xa hơn có tác động tương đương nhau dù dài ngắn rất khác, nên **không so trực tiếp độ lớn giữa các vành**. Bỏ đúng hai âm liền kề (1,46 và 2,03) mạnh hơn mọi vành: ranh giới âm có ý nghĩa hơn mốc mili giây.

## 6. Tương tác và Shapley
![Tương tác từng cặp](figures/phase_3_interactions.png)

DirectMD: âm đích bổ trợ với cả vùng gần (+0,67) và vùng xa (+0,93); các khoảng này chưa hiệu chỉnh nhiều phép so. 7c19bf8: không cặp nào khác 0 rõ.

Shapley chính xác trên đủ 16 liên minh (sai số tổng < 10⁻¹⁴) cho cùng thứ tự: đích 2,42, xa 0,96, gần 0,91, lặng 0,13 (DirectMD); đích 3,37, gần 1,49, xa 0,26, lặng 0,08 (7c19bf8). Đây là tóm tắt bổ sung, không phải bằng chứng nhân quả.

## 7. Ngữ cảnh đi vào biểu diễn ở tầng nào
![Biểu diễn của âm đích đổi theo tầng](figures/phase_3_layers.png)

1 = khác như một âm khác. Vùng xa không chạm tới âm đích ở CNN (0,00), nhưng ngay sau tầng 1 đã là 0,47, và cao nhất 0,58 ở tầng 12–16. Bỏ toàn bộ ngữ cảnh: 0,74 ở tầng 1, 0,84 ở tầng 18. Hai bộ dữ liệu cho cùng dạng đường.

- Phần lớn ảnh hưởng xuất hiện ở **khối đầu tiên** (tích chập vị trí và attention tầng 1; phép đo này không tách hai thứ đó).
- Chuẩn hóa tự do làm riêng CNN đã đổi 0,44 khi bỏ vùng xa: đó là đường đi qua trung bình và độ lệch chuẩn của câu, không phải ngữ cảnh.
- Biểu diễn đổi không cho biết điểm đổi. Vùng xa làm biểu diễn đổi ngang vùng gần, nhưng 7c19bf8 mất khoảng cách ít hơn nhiều khi bỏ vùng xa.

## 8. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Với phép bỏ vùng này, cả hai hệ mất khoảng cách nhiều nhất khi mất âm đích | Hệ chỉ nghe âm đích |
| Khoảng cách của DirectMD không cộng tính giữa âm đích và ngữ cảnh | Ngữ cảnh *gây ra* phán đoán; hệ học tắt qua ngữ cảnh |
| Một phần khoảng cách của DirectMD còn lại khi không có âm thanh | Hệ không cần nghe |
| Khoảng lặng đóng góp rất ít khi thay bằng nền cùng mức | Mọi thay đổi ở nền đều vô hại (xem Phase 4) |

## 9. Giới hạn
- Câu bị khoét là câu không tự nhiên. Không người nào nghe kiểm.
- M2 căn thời gian; với âm bị bỏ, "âm đích" không chứa âm đó. Chỉ 9 ca bỏ âm ở EpaDB, không kết luận riêng được.
- L2-ARCTIC chỉ có 4 người nói. EpaDB đã được nhìn ở các phase trước.
- Không làm: probe từng tầng, attention rollout (tùy chọn), giá trị Owen (không có thứ bậc nhóm có cơ sở).
