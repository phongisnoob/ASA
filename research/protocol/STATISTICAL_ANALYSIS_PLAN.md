# Kế hoạch phân tích thống kê (bản nháp, CHƯA KHÓA)

Code: [learner_rules.py](../analysis/learner_rules.py), test: [test_learner_rules.py](../analysis/test_learner_rules.py). Mã S và N trỏ tới [LITERATURE_MATRIX.md](../literature/LITERATURE_MATRIX.md).

## 1. Quy ước

Điểm `s` càng cao thì càng giống lỗi. Âm bị **báo lỗi** khi `s > t`.

**Điểm dùng trong bài, định nghĩa duy nhất:**

- **Điểm thô:** `s = −log_margin` của M4. Đổi dấu vì `log_margin` cao nghĩa là *giống âm chuẩn hơn*. Không dùng `peak_log_margin`, không dùng bước hiệu chuẩn xác suất của M4.
- **Nhiệt độ:** giữ đúng giá trị đã lưu của từng detector (D2 là 1,5; D1 phải ghi lại từ artifact trước khi khóa). Nhiệt độ làm đổi thứ hạng nên không được chỉnh lại.
- **Điểm chuẩn hóa:** `s − med_i`. `med_i` là trung vị trên **mọi âm chuẩn có điểm, trong mọi câu căn chỉnh được của người i**, kể cả âm sai và âm nhãn không chắc. Tính riêng từng seed. Không dùng nhãn ở bất kỳ bước nào.
- `med_i` tính trên chính các câu được đánh giá. Đây là tình huống "chấm sau khi người học đọc xong cả bài", không phải chấm tức thời từng câu.
- **Âm không có `log_margin`:** không có điểm với cả hai cách, nên bị bỏ khỏi mọi phép tính. Báo số lượng.

"Đúng" và "sai" là theo **nhãn của corpus**, không phải sự thật tuyệt đối.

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

**Đơn vị phân tích là người nói.** Người được tính recall: có **ít nhất 3 âm sai** theo nhãn chính. Cùng một tập người cho hai loại điểm, hai detector và ba seed.

- **Ước lượng:** tính tỷ lệ bắt lỗi mỗi người ở ngưỡng leave-one-out, lấy trung bình theo người, lấy hiệu hai loại điểm, rồi trung bình ba seed.
- **Sai số chuẩn:** bootstrap 2.000 lần theo người nói, seed 20261229, **đặt lại ngưỡng trong mỗi lần lấy mẫu**. Ba seed dùng chung mẫu người. Code: `recalibrated_bootstrap`.
- **p và khoảng 95%:** ước lượng ± t × sai số chuẩn, n − 1 = 249 bậc tự do.
- **Nhiều phép so sánh:** Holm qua hai detector. Khoảng 95% là của từng detector, không chỉnh.
- **RQ1:** cùng bootstrap. Ngưỡng gộp cũng là leave-one-speaker-out. Chỉ báo ước lượng và khoảng.

**Không dùng kiểm định đổi dấu hay bootstrap thông thường theo cặp người nói.** Mọi người dùng chung nhóm hiệu chuẩn, nên khi ngưỡng lệch thì cả nhóm lệch theo. Trong mô phỏng với hai điểm số tốt ngang nhau, phép đổi dấu báo "khác biệt" 9–27% số lần thay vì 5%. Bootstrap có đặt lại ngưỡng báo 2–5%. Reviewer viết lại mô phỏng độc lập, thêm điểm lệch và đuôi dày: 4–5,2%, và khoảng 95% chứa giá trị kỳ vọng 94–97% số lần.

**Cách kết luận, chốt trước.** Bước 1, xếp **từng detector** vào đúng một loại, theo thứ tự từ trên xuống:

| Loại | Điều kiện |
|---|---|
| **Đáng kể** | p sau Holm ≤ 0,05 và cả khoảng 95% nằm ngoài ±3 điểm |
| **Tương đương** | Cả khoảng 95% nằm trong ±3 điểm |
| **Có khác biệt, chưa rõ độ lớn** | p sau Holm ≤ 0,05 |
| **Chưa kết luận** | Còn lại |

Khoảng 95% nằm trong ±3 là tiêu chuẩn chặt hơn khoảng 90% thường dùng cho kiểm định tương đương.

Bước 2, kết luận chung:

- Hai detector cùng loại, và cùng dấu nếu không phải loại "tương đương": nêu kết luận chung.
- Khác nhau: báo riêng. Chỉ nói "phụ thuộc detector" khi khoảng 95% của **hiệu giữa hai detector** không chứa 0.
- Một detector bị loại theo điều kiện dừng: Holm vẫn chia cho 2, và không có kết luận chung.

**Phân tích độ nhạy không đổi kết luận chính.** Nếu chúng trái chiều thì ghi rõ trong tóm tắt của bài.

## 5. Chuyển giao (RQ3)

Khóa ngưỡng từ 125 người (`k = 101`). Trên mỗi corpus đích, đếm số người vượt 5%. Nếu người đích hoán đổi được với người hiệu chuẩn, số này theo phân bố **beta-binomial** (S11). Không dùng nhị thức, vì mọi người đích chung một ngưỡng.

- **Điểm:** kết luận dựa trên **điểm thô**. Điểm chuẩn hóa là phân tích phụ.
- **p một phía:** xác suất có ít nhất chừng đó người vượt.
- **Seed:** ngưỡng và số đếm tính riêng từng seed. Kết luận dùng p **lớn nhất** trong ba seed.
- **Holm** qua 4 phép (hai corpus × hai detector). Giữ hệ số 4 kể cả khi phải bỏ EpaDB.

**Tách ảnh hưởng của độ dài.** Người L2-ARCTIC có khoảng 4.300 âm đúng, người speechocean762 khoảng 340, nên phải **cắt phía dài hơn**, ở L2-ARCTIC là người đích. Mỗi lần lặp, mỗi người ở phía dài được rút ngẫu nhiên nguyên câu cho tới khi đạt số âm đúng của một người rút ngẫu nhiên ở phía kia. Lặp 200 lần, báo trung bình số người vượt mức cạnh kỳ vọng. Đây là mô tả, không có p.

Hướng sai lệch cần nhớ: người đích có bản thu *ngắn hơn* trông tệ hơn thật, còn bản thu *dài hơn* có thể **che** một lời hứa bị hỏng. Kiểm tra thăm dò trên GMU cho thấy điều này quan trọng: cấu hình C từ 4/4/4 người xuống trung bình 3,0/3,0/3,0, kỳ vọng khoảng 2 (pilot lặp 100 lần).

**Thất bại ở RQ3 không chỉ ra nguyên nhân.** L1, thiết bị, văn bản và cách gán nhãn đều đổi cùng lúc.

**Không kiểm tra lời hứa bằng leave-one-out trong một corpus.** Khi đó số người được bảo vệ luôn đúng bằng `k`, do cách tính (có test chứng minh). Con số đó không phải bằng chứng.

## 6. Độ tin cậy của nhãn

- **Nhãn chính trên speechocean762: theo đa số.** Đúng = ít nhất 3 trong 5 chuyên gia cho 2. Sai = ít nhất 3 người cho dưới 2. Không có vùng bị loại.
- **Khái niệm được đo:** "đa số chuyên gia không coi âm này là đúng hoàn toàn". Mức 1 là "đúng nhưng nặng giọng", nên nhãn này gồm cả giọng nặng, không chỉ đọc sai âm.
- **Vì sao bỏ quy tắc cũ** (đúng = cả 5 người; sai = trung bình dưới 1,5): 2.140 trong 7.230 âm "sai" (30%) lại được đa số chuyên gia cho là đúng. Vùng bị loại nhiều hơn ở người yếu. Và 60% số âm chỉ có một người không đồng ý là do cùng một cột điểm.
- **Độ nhạy:** (a) quy tắc cũ; (b) sai = trung bình dưới 2; (c) sai = ít nhất 3 người cho 0; (d) nhãn của từng **cột điểm**. Phải kiểm tra cột có ứng với một người cố định không trước khi gọi là "từng chuyên gia".
- **L2-ARCTIC và EpaDB:** đã có số đo cho thấy nhãn nhiễu. Khi gán lại 100 câu L2-ARCTIC, F1 phát hiện lỗi so với nhãn gốc chỉ 42,25 (N08). Kappa từng âm của EpaDB là 0,07–0,57 (F02). Vì vậy viết "chênh lệch so với nhãn", không viết "lỗi của mô hình".
- **Ba quy tắc cho `*`/`err` trong L2-ARCTIC** của repo phải thống nhất thành một: **`err` thì che âm; `*` tính là sai**, vì người gán đã nghe ra âm khác, chỉ không gọi được tên. Luôn giữ cả câu. Độ nhạy: che cả hai. Cùng quy tắc này áp dụng cho HANU.

## 7. Dữ liệu thiếu và loại trừ

| Tình huống | Xử lý |
|---|---|
| Người có dưới 100 âm đúng | Không tính FRR, báo số lượng. speechocean762: 0 người bị loại (thấp nhất 160) |
| Người có dưới 3 âm sai | Vẫn dùng để đặt ngưỡng, không tính vào recall. speechocean762 còn **175** người. Độ nhạy: mốc 5 âm sai, còn 118 người |
| Âm có nhãn không chắc (L2-ARCTIC, HANU) | Che âm, giữ câu |
| Âm chuẩn của corpus không khớp âm đích của M2 | Bỏ âm đó, theo đúng `align_sequences` trong `run_m4_benchmarks.py`. speechocean762 còn **88.250/94.445** âm; mất 1–26% tùy người, tương quan 0,28 với tỷ lệ lỗi. Báo theo người |
| Câu không căn chỉnh được (speechocean762: 39 câu) | Bỏ câu, báo tỷ lệ theo người. Không bỏ người vì điểm số |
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
