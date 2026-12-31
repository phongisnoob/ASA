# Kế hoạch phân tích thống kê (bản sửa sau giai đoạn 2.5)

> **Trạng thái 2026-12-31: NO-GO.** Không khóa và không chạy theo tài liệu này. Nó được sửa cho đúng để lưu lại và để dùng lại từng phần. Lý do: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).

Code: [learner_rules.py](../analysis/learner_rules.py), test: [test_learner_rules.py](../analysis/test_learner_rules.py). Mã S và N trỏ tới [LITERATURE_MATRIX.md](../literature/LITERATURE_MATRIX.md).

## 1. Quy ước

Điểm `s` càng cao thì càng giống lỗi. Âm bị **báo lỗi** khi `s > t`.

**Điểm dùng trong bài, định nghĩa duy nhất:**

- **Điểm thô:** `s = −log_margin` của M4. Đổi dấu vì `log_margin` cao nghĩa là *giống âm chuẩn hơn*. Không dùng `peak_log_margin`, không dùng bước hiệu chuẩn xác suất của M4.
- **Nhiệt độ:** giữ đúng giá trị đã lưu của từng detector (D2 là 1,5; D1 phải ghi lại từ artifact trước khi khóa). Nhiệt độ làm đổi thứ hạng nên không được chỉnh lại.
- **Điểm chuẩn hóa:** `s − med_i`. `med_i` là trung vị trên **mọi âm chuẩn có điểm, trong mọi câu căn chỉnh được của người i**, kể cả âm sai và âm nhãn không chắc. Tính riêng từng seed. Không dùng nhãn ở bất kỳ bước nào.
- `med_i` tính trên chính các câu được đánh giá. Đây là tình huống "chấm sau khi người học đọc xong cả bài", không phải chấm tức thời từng câu.
- **Âm không có `log_margin`:** không có điểm với cả hai cách, nên bị bỏ khỏi mọi phép tính, kể cả mẫu số. Báo số lượng. Code từ chối chạy nếu còn điểm trống.
- **Điểm trùng nhau:** trước khi khóa phải đếm số người có mức riêng `q_i` trùng đúng ngưỡng. Nếu nhiều, khoảng tin cậy có thể sai (mô phỏng xấu nhất: chỉ chứa giá trị thật 82,5% số lần).

"Đúng" và "sai" là theo **nhãn của corpus**, không phải sự thật tuyệt đối.

| Thuật ngữ | Định nghĩa |
|---|---|
| **FPR** của người i | Số âm đúng bị báo lỗi / số âm đúng của i. Đây là **báo oan** |
| **Recall** của người i | Số âm sai bị báo lỗi / số âm sai của i |
| **FNR** (bỏ sót) | 1 − Recall |
| **FPR micro** | Gộp mọi âm đúng của mọi người; người đọc nhiều nặng hơn |
| **FPR macro** | Trung bình FPR của từng người; mỗi người nặng như nhau |
| **FDR** | Trong các lần báo lỗi, tỷ lệ báo oan |
| **Trong mức** | Người học có FPR thực nghiệm ≤ 5% |
| **Tỷ lệ bảo vệ** | Tỷ lệ người học trong mức. *Mục tiêu* là 80%; *đạt được* là số đo |
| **Độ phủ** | Tỷ lệ âm mà hệ thống có trả lời. Không dùng từ này cho nghĩa khác |

**Tên gọi khác:** trong MDD, FPR ở đây thường gọi là FRR ("từ chối nhầm" một âm đúng) và FNR là FAR. Xác minh người nói dùng hai tên đó theo nghĩa ngược. Vì vậy tài liệu chỉ dùng **FPR và FNR**. N01 dùng "false positive" cho lỗi *bỏ sót*, nên phải trích ô trong bảng, không trích tên.

**FPR thực nghiệm và FPR tiềm ẩn.** FPR thực nghiệm là tỷ lệ đếm được trên bản thu của người đó. FPR tiềm ẩn là xác suất thật nếu họ đọc mãi. **Quy tắc dùng FPR thực nghiệm.** Với 30 âm đúng, người có FPR tiềm ẩn 4% vẫn vượt 5% thực nghiệm 34% số lần (nếu các âm độc lập). Vì thế bản thu ngắn thường trông tệ hơn.

**Hệ quả lớn nhất:** ngay cả khi mọi người học **giống hệt nhau** với FPR tiềm ẩn đúng 5%, với 344 âm đúng mỗi người vẫn có 46% vượt mức. Để 80% trong mức, ngưỡng phải hạ FPR tiềm ẩn xuống 4,2%, làm mất 2,5–3,2 điểm recall ([identical_learners.json](../analysis/identical_learners.json)). Phần này không liên quan đến công bằng giữa người học.

## 2. Bốn câu nói khác nhau

| | Câu | Có làm được không? |
|---|---|---|
| 1 | **Biên (marginal):** trung bình qua các lần chọn nhóm hiệu chuẩn và người mới, xác suất người mới trong mức ≥ 80% | Được, cần ít nhất 4 người hiệu chuẩn |
| 1b | **PAC:** với độ tin 95%, ngưỡng *đã khóa này* bảo vệ ít nhất 80% dân số | Được nếu đổi hạng: 14/14, 108/125 hoặc 211/250 người. Với hạng của câu 1, xác suất này chỉ khoảng 53% |
| 2 | **Mọi người học** đều trong mức | Không, trừ khi gần như không báo lỗi |
| 3 | **Có điều kiện theo danh tính** của người học | Không thể nếu không có nhãn của chính người đó (S01 mục 7; S02–S04) |
| 4 | **Thực nghiệm:** x trên N người trong mức | Luôn báo được, nhưng không phải bảo đảm |

Bài chỉ hứa câu 1 và báo câu 4. Câu 1 **không** đúng riêng cho một nhóm, kể cả nhóm người được tính recall. Câu 1 cho phép 20% người học vượt mức, **vượt bao nhiêu cũng được**, và họ có thể dồn vào một nhóm. Vì vậy luôn báo người tệ nhất và phân bố theo nhóm.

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

**Giả định:** người mới và người hiệu chuẩn hoán đổi được với nhau. Không cần giả định gì về các âm trong cùng một người. Hoán đổi được phải tính trên **toàn bộ bản ghi của người học, kể cả số âm**. Độ dài khác nhau giữa người học không sao, miễn là người mới và người hiệu chuẩn có cùng phân bố độ dài.

| Quần thể đích | Lời hứa có căn cứ không? |
|---|---|
| Người khác của cùng corpus | Có |
| Người học L2 nói chung | Không: một L1, một kiểu bài đọc |
| Người của corpus khác | Không: khác L1, văn bản, thiết bị và cách gán nhãn |

## 4. Phân tích

**Đơn vị phân tích là người nói.** Không coi các âm hay ba seed là mẫu độc lập.

### RQ1 (chính): tách cái giá

Ba ngưỡng, cùng chấm trên người học thật, recall trung bình theo người có ít nhất 1 âm sai:

| Ngưỡng | Đặt trên |
|---|---|
| `t_gộp` | 5% của mọi âm đúng gộp lại |
| `t_xáo` | Quy tắc 5%/80% trên người học xáo trộn (trộn nguyên câu, 200 lần) |
| `t_thật` | Quy tắc 5%/80% trên người học thật |

- **Phần do nhiễu** = recall(`t_xáo`) − recall(`t_gộp`).
- **Phần do người học khác nhau** = recall(`t_thật`) − recall(`t_xáo`). **Đây là endpoint chính.**
- Tổng của hai phần là chi phí thường được báo.

Mô phỏng: phần nhiễu từ −3,6 đến −4,3 điểm ở mọi tình huống; phần người học từ −0,3 (không khác nhau) đến −3,4 điểm (khác nhau nhiều).

**Khoảng 95%:** bootstrap 2.000 lần theo người nói, đặt lại cả ba ngưỡng, ba seed dùng chung mẫu người. Khi chấm người i thì bỏ mọi bản sao của i. **Chưa có code và chưa kiểm chứng cho đại lượng này.**

### RQ2 (phụ): trừ trung vị

Chỉ ước lượng, không kiểm định, không kết luận "tương đương". Bắt buộc báo **cùng lúc**: recall trung bình theo người (≥ 1 âm sai), recall theo lỗi, và riêng ba nhóm 1–4, 5–13, từ 14 âm sai. Mốc 3 điểm phần trăm chỉ là mốc thăm dò, không có cơ sở trong tài liệu.

Phép bootstrap có đặt lại ngưỡng đã được kiểm chứng độc lập cho hiệu này: mức sai 3,4–4,9%, khoảng 95% chứa giá trị thật 94,9–96,7% số lần, trừ khi điểm trùng nhau nhiều. **Không dùng** kiểm định đổi dấu theo cặp người nói: mức sai lên tới 27%.

### Ba seed

Khoảng tin cậy chỉ cho **ba checkpoint này**. Nếu hiệu ứng dao động giữa các lần train với độ lệch chuẩn 2 điểm, khoảng 95% chỉ chứa giá trị trung bình của các lần train sau này 84% số lần. Ba seed không đủ để ước lượng dao động đó. Báo cả ba số và khoảng biến thiên.

## 5. RQ3: mô tả

Khóa ngưỡng từ 125 người (`k = 101`). Trên L2-ARCTIC báo số người trong mức và **cận dưới chính xác 95%** của tỷ lệ bảo vệ. Không báo p như kết luận.

Nếu cần kiểm tra lời hứa hỏng nặng, số người vượt mức theo phân bố beta-binomial(m, n + 1 − k, k), vì mọi người đích chung một ngưỡng (S11).

- **Không bác bỏ không có nghĩa là chuyển được.** Với 10 người đích, lời hứa thật ra chỉ giữ cho 60% người vẫn "qua" 63% số lần.
- **Chứng minh** tỷ lệ bảo vệ ≥ 80% cần 94 người nếu thật là 90%, 398 người nếu thật là 85%, và không thể nếu thật đúng 80%.
- Không chỉ ra được nguyên nhân: L1, thiết bị, văn bản và cách gán nhãn đổi cùng lúc.
- Độ dài: báo thêm kết quả khi cắt phía dài cho bằng phía ngắn (200 lần). Hướng ảnh hưởng không cố định.

**Không kiểm tra lời hứa bằng leave-one-out trong một corpus.** Số người trong mức khi đó luôn đúng bằng `k`, do cách tính.

## 6. Độ tin cậy của nhãn

- **Nhãn chính trên speechocean762: theo đa số.** Đúng = ít nhất 3 trong 5 cột cho 2. Sai = ít nhất 3 cột cho **0**. Còn lại (541 âm, 0,6%) thì che và báo số lượng.
- **Khái niệm được đo:** "đa số người chấm cho là sai hoặc thiếu âm". Đây là **đánh giá của người nghe**, không phải âm thực đọc. Âm "đúng nhưng nặng giọng" không bị tính là lỗi.
- **Các cột điểm khắt khe khác nhau:** khi cột đóng vai detector, nếu báo lỗi khi điểm dưới 2, một cột vượt mức 5% ở 96% số người học và cột khác ở 31%. Nếu báo lỗi khi điểm bằng 0 thì cao nhất là 15%. Phải báo FPR của detector **cạnh** FPR của từng cột điểm.
- **Vì sao bỏ quy tắc cũ** (đúng = cả 5 người; sai = trung bình dưới 1,5): 2.140 trong 7.230 âm "sai" (30%) lại được đa số chuyên gia cho là đúng. Vùng bị loại nhiều hơn ở người yếu. Và 60% số âm chỉ có một người không đồng ý là do cùng một cột điểm.
- **Độ nhạy:** (a) quy tắc cũ; (b) sai = trung bình dưới 2; (c) sai = ít nhất 3 cột cho dưới 2; (d) nhãn của từng **cột điểm**. Tài liệu của corpus không nói mỗi cột là một người cố định, nên không viết "chuyên gia 2".
- **L2-ARCTIC và EpaDB:** đã có số đo cho thấy nhãn nhiễu. Khi gán lại 100 câu L2-ARCTIC, FPR giữa hai lần gán là **8,38%** và F1 có trọng số chẩn đoán là 42,25 (N08). Kappa từng âm của EpaDB là 0,07–0,57 (F02). Vì vậy viết "chênh lệch so với nhãn", không viết "lỗi của mô hình".
- **Ba quy tắc cho `*`/`err` trong L2-ARCTIC** của repo phải thống nhất thành một: **`err` thì che âm; `*` tính là sai**, vì người gán đã nghe ra âm khác, chỉ không gọi được tên. Luôn giữ cả câu. Độ nhạy: che cả hai. Cùng quy tắc này áp dụng cho HANU.

## 7. Dữ liệu thiếu và loại trừ

| Tình huống | Xử lý |
|---|---|
| Người có dưới 100 âm đúng | Không tính FPR, báo số lượng. speechocean762: 0 người bị loại (thấp nhất 160) |
| Người không có âm sai | Vẫn dùng để đặt ngưỡng, không tính vào recall. Còn **202** người. Không dùng mốc cao hơn: mốc 3 còn 132 người và làm đổi cả ước lượng |
| Âm có nhãn không chắc (L2-ARCTIC, HANU) | Che âm, giữ câu |
| Âm chuẩn của corpus không khớp âm đích của M2 | Bỏ âm đó, theo đúng `align_sequences` trong `run_m4_benchmarks.py`. speechocean762 còn **88.250/94.445** âm; mất 1–26% tùy người. Mất 6,3% âm đúng nhưng 10,8% âm sai, nên bỏ sót **có hệ thống**. Cách sửa: căn theo chuỗi âm chuẩn của corpus. Báo theo người |
| Câu không căn chỉnh được (speechocean762: 39 câu) | Bỏ câu, báo tỷ lệ theo người. Không bỏ người vì điểm số |
| EpaDB | Repo đang bỏ 54% số câu, từ 17% đến 95% tùy người, và tương quan 0,79 với tỷ lệ lỗi của người đó. **Không dùng** |

Loại trừ lệch theo người học làm hỏng chính đại lượng đang đo. Mọi bảng đều kèm tỷ lệ dữ liệu bị bỏ của từng người.

## 8. Phân tích phụ

- **Baseline lời câu:** để kiểm tra hợp lý. Chỉ báo ước lượng.
- **Đường đánh đổi:** tỷ lệ bảo vệ từ 50% đến 95%, vẽ recall.
- **Dao động giữa người học:** độ lệch chuẩn giữa người trừ phần do lấy mẫu câu, kèm khoảng.
- **Nhóm:** trẻ em (122) và người lớn (128). Chỉ mô tả; nhóm nhiều lỗi chủ yếu là người lớn, nên tuổi và mức lỗi lẫn vào nhau. Không chọn nhóm sau khi xem kết quả.
- **Danh sách người vượt mức:** nếu nêu tên từng người vượt FPR *tiềm ẩn*, dùng Benjamini–Hochberg (S16) và chỉ với người có ít nhất 200 âm đúng.

## 9. Từ chối trả lời

Không còn trong H5. Nếu dùng ở hướng khác: âm bị từ chối không được báo lỗi, **vẫn nằm trong mẫu số** của FPR và recall, và luôn báo độ phủ.

## 10. Lệch khỏi kế hoạch

Mọi thay đổi sau commit khóa ghi vào phụ lục có ngày, lý do và ghi rõ đã xem kết quả hay chưa.
