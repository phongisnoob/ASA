# Phase 3: công thức

Ký hiệu: `f` = logit của detector (cao = nghi đọc sai). `S` = tập nhóm được giữ, N = {đích, gần, xa, lặng}.

**Giá trị của liên minh**, tính trên cặp (âm sai e, âm đúng c) của cùng câu; nhóm được định nghĩa riêng quanh từng âm:

`v(S) = f_e(S) − f_c(S)`: khoảng cách điểm giữa âm sai và âm đúng khi chỉ giữ S. `v(N)` là khoảng cách trên câu gốc. `v(∅)` không bằng 0 vì detector được cho biết âm đích là âm gì. `v` là trung bình trên ba nguồn nền.

| Đại lượng | Công thức |
|---|---|
| Mất mát khi bỏ A | `L(A) = v(N) − v(N∖A)` |
| Tương tác 2×2 | `I(A,B) = [v(N) − v(N∖A)] − [v(N∖B) − v(N∖(A∪B))]`, đối xứng theo A, B |
| Shapley | `φ_i = Σ_{S∌i} |S|!(n−|S|−1)!/n! · [v(S∪i) − v(S)]`, đủ 16 liên minh |
| Chỉ số tương tác Shapley | `Σ_{S∌i,j} |S|!(n−|S|−2)!/(n−1)! · [v(S∪ij) − v(S∪i) − v(S∪j) + v(S)]` |
| Tính hiệu quả | `Σφ_i = v(N) − v(∅)`, kiểm trên mọi cặp |

**Dấu của I.** `I > 0`: đích mất nhiều hơn khi ngữ cảnh còn nguyên, tức hai phần bổ trợ nhau. `I < 0`: thay thế nhau. `I = 0`: cộng tính.

Khác prompt một điểm: prompt định nghĩa tương tác trên `f`; ở đây trên `v`, để âm sai và âm đúng không triệt tiêu dấu của nhau. Kết quả từng loại âm trên `f` vẫn báo riêng. **Bổ sung sau review:** `v` che được tương tác khi nó giống nhau ở hai loại âm (đúng trường hợp 7c19bf8), nên tương tác trên `f` của từng loại âm được thêm vào `exploratory.json` và mục 3 của báo cáo.

**Ví dụ tính tay** (test `test_shapley_and_interaction_by_hand`):

| Mô hình | φ (đích, gần, xa, lặng) | I(đích, gần) |
|---|---|---|
| 3t + 2n − f | 3, 2, −1, 0 | 0 |
| 5t (chỉ đích) | 5, 0, 0, 0 | 0 |
| 4n (chỉ ngữ cảnh) | 0, 4, 0, 0 | 0 |
| t + 2tn | 2, 1, 0, 0 | 2 |
| t + n − tn | 0,5; 0,5; 0; 0 | −1 |

Shapley còn được so với trung bình trên đủ 24 thứ tự. Owen **không tính**: không có thứ bậc nhóm nào được biện minh độc lập.

**Biến đổi ở các tầng.** Vectơ = trung bình các khung của âm đích; mỗi chiều chia cho độ lệch chuẩn của mẫu gốc ở tầng đó. Khoảng cách L2 chia cho khoảng cách trung bình giữa hai âm bất kỳ của mẫu ở cùng tầng, nên 1 = "khác như một âm khác". CKA tuyến tính dùng ước lượng HSIC không chệch, vì số chiều (1.024) lớn hơn số âm.
