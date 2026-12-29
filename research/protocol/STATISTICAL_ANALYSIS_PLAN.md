# Kế hoạch phân tích thống kê (bản nháp, CHƯA KHÓA)

Code: [learner_rules.py](../analysis/learner_rules.py), test: [test_learner_rules.py](../analysis/test_learner_rules.py). Mã S và N trỏ tới [LITERATURE_MATRIX.md](../literature/LITERATURE_MATRIX.md).

## 1. Quy ước

Điểm `s` càng cao thì càng giống lỗi. Âm bị **báo lỗi** khi `s > t`. "Đúng" và "sai" là theo **nhãn của corpus**, không phải sự thật tuyệt đối.

| Thuật ngữ | Định nghĩa |
|---|---|
| **FRR** của người i | Số âm đúng bị báo lỗi / số âm đúng của i. Đây là **báo oan** |
| **Recall** của người i | Số âm sai bị báo lỗi / số âm sai của i |
| **FAR** (bỏ sót) | 1 − Recall |
| **FRR micro** | Gộp mọi âm đúng của mọi người; người đọc nhiều nặng hơn |
| **FRR macro** | Trung bình FRR của từng người; mỗi người nặng như nhau |
| **FDR** | Trong các lần báo lỗi, tỷ lệ báo oan |

**Dễ nhầm:** trong ASA, "false rejection" là *báo oan một âm đúng*, tức là "false alarm" theo nghĩa thông thường. Trong nhận dạng người nói, "false rejection" lại là bỏ sót. Bài chỉ dùng "false alarm (FRR)" và "miss (FAR)". N01 dùng "false positive" cho lỗi *bỏ sót*, nên phải trích ô trong bảng, không trích tên.

**FRR thực nghiệm và FRR tiềm ẩn.** FRR thực nghiệm là tỷ lệ đếm được trên bản thu của người đó. FRR tiềm ẩn là xác suất thật nếu họ đọc mãi. **Endpoint dùng FRR thực nghiệm.** Với 30 âm đúng, người có FRR tiềm ẩn 4% vẫn vượt 5% thực nghiệm 34% số lần (nếu các âm độc lập). Vì thế bản thu ngắn luôn trông tệ hơn.

## 2. Bốn câu nói khác nhau

| | Câu | Có làm được không? |
|---|---|---|
| 1 | **Biên (marginal):** trung bình qua các lần chọn nhóm hiệu chuẩn và người mới, xác suất người mới trong mức ≥ 80% | Được, cần ít nhất 4 người hiệu chuẩn |
| 1b | **PAC:** với độ tin 95%, ngưỡng *đã khóa này* bảo vệ ít nhất 80% dân số | Được, cần ít nhất 14 người và ngưỡng chặt nhất |
| 2 | **Mọi người học** đều trong mức | Không, trừ khi gần như không báo lỗi |
| 3 | **Có điều kiện theo danh tính** của người học | Không thể nếu không có nhãn của chính người đó (S01 mục 7; S02–S04) |
| 4 | **Thực nghiệm:** x trên N người trong mức | Luôn báo được, nhưng không phải bảo đảm |

Bài chỉ hứa câu 1, báo câu 4, và nêu khoảng của câu 1b. Câu 1 cho phép 20% người học vượt mức, **vượt bao nhiêu cũng được**, và họ có thể dồn vào một nhóm. Vì vậy luôn báo người tệ nhất và phân bố theo nhóm.

**Người mới có mặt lúc nào?**

| Tình huống | Dùng được gì |
|---|---|
| Chưa có gì của người mới | Ngưỡng chung |
| Có bản thu, không nhãn | Chuẩn hóa theo người học. Giữ được câu 1 nếu mọi người qua **cùng một** phép biến đổi trên cùng loại bản thu |
| Có vài câu đã gán nhãn | Ngưỡng riêng. Cần ít nhất 19 âm đúng cho kỳ vọng, 59 âm độc lập cho độ tin 95% |

## 3. Quy tắc đặt ngưỡng (S01, Algorithm 2)

1. Với mỗi người hiệu chuẩn, `q_i` là điểm nhỏ nhất mà không quá 5% số âm đúng của họ vượt qua. Dùng hạng nguyên, không nội suy.
2. `t` là giá trị nhỏ thứ `k` trong `n` giá trị `q_i`, với `k = ⌈(n+1) × 0,8⌉`.
3. Nếu `k > n` thì không báo lỗi nào.

**Giả định:** người mới và người hiệu chuẩn hoán đổi được với nhau. Không cần giả định gì về các âm trong cùng một người. Khác corpus, L1, thiết bị hoặc **độ dài bản thu** đều phá giả định này.

## 4. Kiểm định chính (RQ2)

**Đơn vị phân tích là người nói.**

- **Ước lượng:** tính tỷ lệ bắt lỗi mỗi người ở ngưỡng leave-one-out, lấy trung bình theo người, lấy hiệu hai loại điểm, rồi trung bình ba seed.
- **Sai số chuẩn:** bootstrap 2.000 lần theo người nói, **đặt lại ngưỡng trong mỗi lần lấy mẫu**. Ba seed dùng chung mẫu người.
- **p và khoảng 95%:** phân bố t với n − 1 bậc tự do.
- **Nhiều phép so sánh:** Holm qua hai detector.

**Không dùng kiểm định đổi dấu hay bootstrap thông thường theo cặp người nói.** Mọi người dùng chung nhóm hiệu chuẩn, nên khi ngưỡng lệch thì cả nhóm lệch theo. Trong mô phỏng với hai điểm số tốt ngang nhau, phép đổi dấu báo "khác biệt" 15–27% số lần thay vì 5%. Bootstrap có đặt lại ngưỡng báo 2–4%.

**Cách kết luận, chốt trước:**

| Kết quả | Kết luận |
|---|---|
| Cả hai detector có ý nghĩa sau Holm, cùng dấu, và ước lượng ≥ 3 điểm | Chuẩn hóa giúp (hoặc hại) ở mức đáng kể |
| Có ý nghĩa nhưng dưới 3 điểm | Có khác biệt nhỏ, không đáng kể về thực tế |
| Khoảng 95% nằm trọn trong ±3 điểm | Không có khác biệt đáng kể |
| Hai detector trái dấu, hoặc chỉ một detector có ý nghĩa | Phụ thuộc detector; không kết luận chung |
| Còn lại | Chưa kết luận được |

## 5. Chuyển giao (RQ3)

Khóa ngưỡng từ 125 người (`k = 101`). Trên mỗi corpus đích, đếm số người vượt 5%. Nếu người đích hoán đổi được với người hiệu chuẩn, số này theo phân bố **beta-binomial** (S11). Không dùng nhị thức, vì mọi người đích chung một ngưỡng.

- **p một phía:** xác suất có ít nhất chừng đó người vượt.
- **Seed:** ngưỡng và số đếm tính riêng từng seed. Kết luận dùng p **lớn nhất** trong ba seed.
- **Holm** qua 4 phép (hai corpus × hai detector).

**Tách ảnh hưởng của độ dài.** Chạy lại với người hiệu chuẩn bị cắt còn cùng số câu và số âm đúng như người đích, lấy nguyên câu, 200 lần, báo trung bình. Nếu số người vượt mức trở về gần kỳ vọng thì nguyên nhân là độ dài. Kiểm tra thăm dò trên GMU cho thấy điều này quan trọng: cấu hình C từ 4/4/4 người xuống trung bình 3,2/2,7/2,9, kỳ vọng khoảng 2.

**Thất bại ở RQ3 không chỉ ra nguyên nhân.** L1, thiết bị, văn bản và cách gán nhãn đều đổi cùng lúc.

**Không kiểm tra lời hứa bằng leave-one-out trong một corpus.** Khi đó số người được bảo vệ luôn đúng bằng `k`, do cách tính (có test chứng minh). Con số đó không phải bằng chứng.

## 6. Độ tin cậy của nhãn

- **Nhãn chính trên speechocean762:** đúng = cả 5 chuyên gia cho 2; sai = trung bình dưới 1,5; phần giữa **không tính** vào cả hai mẫu số (11,7% số âm) và được báo riêng.
- **Độ nhạy:** (a) sai = trung bình dưới 2; (b) sai = trung bình dưới 1; (c) lặp lại với nhãn của từng chuyên gia riêng lẻ.
- **L2-ARCTIC và EpaDB:** đã có số đo cho thấy nhãn nhiễu. Khi gán lại 100 câu L2-ARCTIC, F1 phát hiện lỗi so với nhãn gốc chỉ 42,25 (N08). Kappa từng âm của EpaDB là 0,07–0,57 (F02). Vì vậy viết "chênh lệch so với nhãn", không viết "lỗi của mô hình".
- **Ba quy tắc cho `*`/`err` trong L2-ARCTIC** của repo phải thống nhất thành một: **che âm đó, giữ cả câu**.

## 7. Dữ liệu thiếu và loại trừ

| Tình huống | Xử lý |
|---|---|
| Người có dưới 100 âm đúng | Không tính FRR, báo số lượng. speechocean762: 0 người bị loại |
| Người có dưới 5 âm sai | Vẫn dùng để đặt ngưỡng, không tính vào recall. speechocean762 còn **211** người |
| Âm có nhãn không chắc | Che âm, giữ câu |
| Câu không căn chỉnh được | Bỏ câu, báo tỷ lệ theo người. Không bỏ người vì điểm số |
| EpaDB | Repo đang bỏ 54% số câu, từ 17% đến 95% tùy người, và tương quan 0,79 với tỷ lệ lỗi của người đó. **Phải lấy nhãn chính thức trước khi dùng EpaDB cho RQ3** |

Loại trừ lệch theo người học làm hỏng chính đại lượng đang đo. Mọi bảng đều kèm tỷ lệ dữ liệu bị bỏ của từng người.

## 8. Phân tích phụ

- **Các phương pháp khác** so với điểm thô: Holm trong họ này, ghi nhãn "phụ".
- **Đường đánh đổi:** tỷ lệ bảo vệ từ 50% đến 95%, vẽ recall.
- **Dao động giữa người học:** độ lệch chuẩn giữa người trừ phần do lấy mẫu câu, kèm khoảng.
- **Nhóm:** trẻ em (122) và người lớn (128); ít, vừa, nhiều lỗi. Chỉ mô tả. Không chọn nhóm sau khi xem kết quả.
- **Danh sách người vượt mức:** nếu nêu tên từng người vượt FRR *tiềm ẩn*, dùng Benjamini–Hochberg (S16) và chỉ với người có ít nhất 200 âm đúng.

## 9. Từ chối trả lời

Âm bị từ chối **không** được báo lỗi và **vẫn nằm trong mẫu số** của FRR và recall. Luôn báo độ phủ cạnh recall. Nhờ vậy không ai "đạt" FRR thấp bằng cách từ chối hầu hết.

## 10. Lệch khỏi kế hoạch

Mọi thay đổi sau commit khóa ghi vào phụ lục có ngày, lý do và ghi rõ đã xem kết quả hay chưa.
