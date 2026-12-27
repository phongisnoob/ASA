# Phase 1: kế hoạch thống kê

Chốt ngày 2026-12-27, trước mọi lần chạy model của Phase 1. Mốc thời gian là commit chứa file này. Mọi thay đổi về sau ghi ở mục 10, kèm lý do và đã xem kết quả hay chưa.

**Hai mốc code.** Baseline đóng băng vẫn là `dfc58af`. Branch tham chiếu để dùng lại code và kết quả là `feat/paper2-xai-v4-controls`, ghim ở `374233d`. Không merge branch đó vào v2: nó sửa code và báo cáo v1, trong khi công cụ Phase 0 yêu cầu các file này giữ nguyên. Khi viết code Phase 1, chỉ lấy các file cần dùng ở đúng commit đã ghim.

**Kế hoạch này định trước nhưng không mù.** Kết quả v1, v2 và v4 trên cùng dữ liệu và model đã được biết. Mục 1 ghi rõ những số đã xem có liên quan tới giả thuyết. Kế hoạch dựa trên bản nháp của agent thống kê ở Phase 0; mục 9 ghi các chỗ đã đổi. Hai agent độc lập đã review kế hoạch và code trước lần chạy đầu tiên: xem `phase_1_agent_review.md`.

Số trong file này lấy từ `results/xai_faithfulness_v2/phase_1/planning.json`, do `scripts/xai_v2/phase1_sample.py` tạo, trừ khi ghi nguồn khác.

## 1. Đã biết gì từ trước

Tương đồng ở đây là Spearman của \|IG\| trên mọi khung, trung bình theo người nói.

| Bộ, hệ | Baseline im lặng so với pink noise (v1) | Hai âm khác nhau trong cùng câu (v1) | Trước và sau khi khởi tạo lại head cùng 4 tầng trên (branch tham chiếu, n = 30) |
|---|---|---|---|
| L2-ARCTIC, DirectMD | 0,24 | 0,12 (6 cặp) | 0,28 |
| L2-ARCTIC, 7c19bf8 | 0,26 | 0,11 (6 cặp) | 0,29 |
| EpaDB, DirectMD | 0,28 | 0,40 (4 cặp) | 0,41 |
| EpaDB, 7c19bf8 | 0,30 | 0,32 (4 cặp) | 0,38 |

Mỗi cột lấy từ mẫu khác nhau, nên chỉ so được ở mức gợi ý. Dù vậy, **đổi baseline làm bản đồ thay đổi ít nhất ngang với việc phá head và 4 tầng trên**. Hai baseline cho hai bản đồ khá khác nhau. Trên EpaDB, chúng không giống nhau hơn bản đồ của hai âm khác nhau, dù chỉ có 4 cặp để so. **H1 vì vậy có khả năng thật sự không đạt**, và kết quả đó phải được báo như mọi kết quả khác.

## 2. Đối tượng

- **Hàm được giải thích:** `f` = logit của âm đích, lớn hơn nghĩa là dễ bị coi là sai hơn. DirectMD dùng logit của head; 7c19bf8 dùng −log_margin. Mọi phép so trong một thí nghiệm dùng cùng `f`.
- **Nơi tính IG:** chuỗi đặc trưng CNN `[T, 512]`, cộng theo 512 chiều thành một số mỗi khung 20 ms. Đây **không** phải attribution trên waveform.
- **Bộ khẳng định:** EpaDB test, 10 người nói. **Bộ mô tả:** L2-ARCTIC, 4 người nói. Với 4 người, p nhỏ nhất của kiểm định đổi dấu hai phía là 0,125, nên L2-ARCTIC không có p-value.
- **Phạm vi:** người nói mới đọc câu có thể đã có trong tập huấn luyện (R07). Không suy ra cho câu mới.

## 3. Mẫu

`draw_sample` trong `phase1_sample.py`, seed 20261227:

1. Lấy các câu có ít nhất một âm sai và một âm đúng chấm được, bỏ mọi câu trong mẫu sâu của v1 và của branch tham chiếu (180 câu L2-ARCTIC, 168 câu EpaDB).
2. Mỗi người nói rút đều 10 câu, không lặp; ai còn ít hơn thì lấy hết. Trên EpaDB có hai người chỉ còn 6 và 9 câu.
3. Mỗi câu rút đều một âm sai và một âm đúng.

| Bộ | Người nói | Câu | Âm đích | Loại lỗi trong mẫu | SHA256 của mẫu |
|---|---|---|---|---|---|
| EpaDB | 10 | 95 | 190 | 95 thay âm, 0 mất âm | `7500ee12…` |
| L2-ARCTIC | 4 | 40 | 80 | 31 thay âm, 9 mất âm | `0096d4de…` |

Runner phải dừng nếu hash mẫu không khớp. Mẫu cố ý cân bằng âm sai và âm đúng, nên trung bình **không** phải ước lượng cho toàn bộ âm vị. Mẫu EpaDB không có lỗi mất âm nào, nên kết luận khẳng định **không** nói gì về loại lỗi này. Phép chỉnh sửa cài sẵn của v4 dùng mẫu khác và có thể trùng câu; phép đó không đo bốn giả thuyết ở đây.

**Mẫu phụ**, cho các phép tốn thời gian: 5 câu rút đầu tiên của mỗi người nói EpaDB, tức 100 âm đích.

**Độ nhạy.** Với 10 người nói, độ mạnh 80% theo kiểm định t, hiệu ứng nhỏ nhất phát hiện được là 1,00 lần độ lệch chuẩn giữa người nói ở α = 0,05, và 1,41 lần ở bước đầu của Holm. Độ lệch chuẩn giữa người nói của tương đồng giữa hai baseline trong v1 khoảng 0,04 trên EpaDB. Độ lệch chuẩn của các hiệu bên dưới chưa biết và có thể lớn hơn.

## 4. Baseline và biến đổi

IG: `A_t = Σ_d (x − x')_{t,d} ∫ ∂f/∂x_{t,d} dα`, dùng nguyên quy tắc tích phân của v1: tối đa 320 bước, dung sai 5%. Mọi baseline tạo ở **waveform**, rồi qua cùng phần chuẩn hóa và CNN.

| Baseline | Định nghĩa | Vai trò |
|---|---|---|
| B1 im lặng số | toàn 0 | chính |
| B2 pink noise | −40 dBFS, như v1 | chính |
| B3 nhiễu khớp | khoảng lặng thật của chính bản ghi: sil/sp từ 0,1 s, cắt 50 ms mỗi đầu, lặp cho đủ độ dài. Dưới 0,2 s thì dùng kho nền cùng bộ của người nói khác, chỉnh về RMS khoảng lặng của câu, và đánh dấu | phụ |
| B4 giữ ngữ cảnh | chỉ thay âm đích bằng B3, chuyển tiếp 5 ms; phần còn lại giữ nguyên | phụ |

- B4 làm `x − x'` gần như bằng 0 ngoài âm đích. Attribution nằm ở âm đích là **do cách xây dựng**, nên không báo mass hay lift cho B4.
- **Chuẩn hóa cố định** (dùng mean/std của câu gốc cho baseline) là quy ước chính, như v1. **Chuẩn hóa tự do** chạy riêng cho B2 và báo riêng, không gộp.

**Biến đổi giữ nguyên nội dung âm** (ba biến đổi chính):

| Mã | Biến đổi | Đưa về cùng trục thời gian |
|---|---|---|
| V1 | cộng pink noise toàn câu, SNR 30 dB đo trên vùng lời nói, bằng `add_noise` của branch tham chiếu | không cần |
| V2 | thay khoảng lặng bằng nền cùng bộ của người nói khác (`same_native` của v1) | không cần |
| V3 | thêm 100 ms nền vào đầu câu, dời mọi mốc thời gian theo | 100 ms đúng bằng 5 khung; bỏ 5 khung đầu |

**Không dùng đổi âm lượng làm phép thử ổn định.** XLS-R nhận waveform đã chuẩn hóa mean/std, nên với baseline im lặng, đổi gain không đổi gì ngoài sai số làm tròn. Phép này chỉ dùng làm kiểm tra số học trong test.

Mọi biến đổi dùng `f` của cùng âm đích, IG baseline B1, chuẩn hóa theo câu đã biến đổi.

## 5. Giả thuyết chính

Ký hiệu: `ρ(A, B)` là Spearman của \|A\| và \|B\| trên các khung chung; `e`, `c` là âm sai và âm đúng của cùng câu; `ref = ρ(A_e, A_c)` với B1, tức mức giống nhau giữa bản đồ của hai âm khác nhau trong cùng câu. `ref` đổi âm đích, nên cửa sổ gộp khung cũng dời theo; nó **không** phải mức của một model chưa học gì.

| Mã | Đại lượng mỗi câu | Hệ | Dự đoán |
|---|---|---|---|
| H1 | trung bình trên `e`, `c` của ρ(B1, B2), **trừ** ref | cả hai | > 0 |
| H2 | trung bình trên `e`, `c` và V1–V3 của ρ(gốc, biến đổi), **trừ** ref | cả hai | > 0 |
| H3 | trung bình trên `e`, `c` của log₂ mass₄₀ của model đã học, **trừ** trung bình 3 seed của log₂ mass₄₀ khi model bị ngẫu nhiên hóa | cả hai | > 0 |
| H4 | trung bình ρ giữa các seed nhãn thật, **trừ** trung bình ρ giữa seed nhãn thật và head học nhãn hoán vị | DirectMD | > 0 |

- **mass₄₀** là phần \|IG\| nằm trong âm đích nới 40 ms mỗi bên. Mức ngẫu nhiên theo độ dài triệt tiêu trong hiệu, nên H3 chính là log₂ của tỉ số hai lift. H3 thay tiêu chí E3 của v1 (R03).
- **Model ngẫu nhiên ở H3:** khởi tạo lại head, phép chiếu đặc trưng, tích chập vị trí và 18 tầng Transformer; **giữ CNN**. Như vậy đầu vào `x` và baseline `x'` của IG không đổi, chỉ hàm được giải thích đổi.
- H4 không áp dụng cho 7c19bf8, vì hệ này học chuỗi âm chứ không học nhãn đúng/sai.

**Kiểm định.** Lấy trung bình trong câu, rồi trong người nói, còn 10 số cho mỗi phép. Kiểm định đổi dấu chính xác trên trung bình, hai phía, đủ 2¹⁰ tổ hợp, p nhỏ nhất 0,00195. Hiệu chỉnh Holm trên **7 phép** của EpaDB (H1–H3 cho hai hệ, H4 cho một hệ), α = 0,05.

**Khoảng tin cậy.** Báo cả hai, không trộn:
- khoảng t theo người nói: dùng cho phát biểu về người nói mới;
- bootstrap theo câu, phân tầng theo người nói, B = 1000: chỉ nói về các người nói này.

## 6. Cách đọc kết quả, chốt trước

| Kết quả | Được viết | Không được viết |
|---|---|---|
| H1 hoặc H2 đạt | đổi baseline (H1) hay biến đổi nhỏ (H2) làm bản đồ thay đổi ít hơn đổi sang âm khác trong câu; nêu kèm H1, H2 của model ngẫu nhiên trên mẫu phụ | "attribution ổn định", trừ khi cận dưới khoảng t của chính ρ ≥ 0,7; "model đã học nên bản đồ mới giống nhau"; "IG không phụ thuộc baseline" |
| Cận trên khoảng t của ρ(B1, B2) < 0,7, bất kể H1 | IG phụ thuộc đáng kể vào baseline; mọi kết luận từ IG phải nêu baseline | "hai baseline tương đương" |
| H3 đạt | attribution tập trung vào âm đích hơn chính mạng này khi khởi tạo ngẫu nhiên (cách của PyTorch, 3 seed). Phần đã học gồm cả **tiền huấn luyện** lẫn head | "nhờ học phát hiện lỗi phát âm"; "model dựa vào âm đích theo quan hệ nhân quả" |
| H3 có ý nghĩa nhưng ngược dấu | model đã học phân tán hơn model ngẫu nhiên | bỏ qua hoặc coi là không đạt |
| H4 đạt | với các head này, đổi nhãn huấn luyện làm bản đồ đổi nhiều hơn đổi seed; nêu kèm đối chứng cùng nhãn nhiễu | "attribution phản ánh kiến thức về lỗi phát âm": H4 cũng đạt khi mọi nhãn đều là nhiễu |
| Không có ý nghĩa | không phát hiện khác biệt, kèm khoảng tin cậy | "không có khác biệt" |

Mốc 0,7 là quy ước tự đặt, không có căn cứ từ tài liệu. Không đặt ngưỡng "phải bằng 0" cho độ giống sau khi ngẫu nhiên hóa.

## 7. Phân tích phụ, chỉ mô tả

Báo ước lượng và khoảng tin cậy, không báo p-value, không dùng để kết luận khẳng định.

- **Độ ổn định đầy đủ:** Spearman có dấu, cosine, Jaccard của 10% khung cao nhất, đồng dấu trên các khung đó, thay đổi mass ở âm đích / lời nói gần (≤ 100 ms) / lời nói xa / khoảng lặng, theo cách chia vùng của branch tham chiếu. Báo phân phối theo câu và từng biến đổi.
- **B3, B4, chuẩn hóa tự do:** ma trận tương đồng giữa các baseline.
- **Ngẫu nhiên hóa lũy tiến**, mẫu phụ, seed 1: head → tầng 15–18 → toàn bộ tầng Transformer cùng tích chập vị trí và phép chiếu → CNN.
- **Ngẫu nhiên hóa từng phần**, mẫu phụ, seed 1: head; tầng 15–18; tầng 1–14; tích chập vị trí và phép chiếu; CNN.
- **Đối chứng của H1, H2:** cùng hai đại lượng trên model ngẫu nhiên seed 1, mẫu phụ.
- **Đối chứng của H3:** model ngẫu nhiên theo cách khởi tạo của `transformers`, mẫu phụ.
- **Đối chứng của H4:** ba head học lại đúng nhãn hoán vị 1–3 với seed khác (101–103), mẫu phụ. So ρ giữa hai head cùng nhãn nhiễu với ρ giữa hai head cùng nhãn thật.
- **Đối chứng khác:** gradient × input, và attribution gốc dịch vòng với 20 độ lệch ngẫu nhiên. Dịch vòng giữ nguyên độ liền khung, nên không mắc lỗi của xếp hạng ngẫu nhiên rời (R10).
- **Phân tầng:** âm sai / đúng; thay âm / mất âm; nguyên âm / phụ âm; quyết định OP2 đổi / không đổi. Lấy trung bình trong câu trước; ô dưới 5 câu chỉ báo số đếm.
- **Comprehensiveness và Sufficiency** cho IG so với occlusion: hiệu bắt cặp, theo logit và theo p; lớp dự đoán lấy từ quyết định OP2 (R09).

### Đổi nhãn (Task 4)

- **Chia dữ liệu như v1:** EpaDB huấn luyện trên dev, chấm trên test; L2-ARCTIC bỏ từng người nói. Không hoán vị qua ranh giới này.
- **Hoán vị trong từng ô người nói × âm chuẩn**, chỉ ở phần huấn luyện. Cách này giữ tỉ lệ lỗi của từng người và từng âm, chỉ phá quan hệ giữa âm thanh và nhãn.
- **Giới hạn:** trên EpaDB dev, 1.008 trên 1.094 lỗi nằm trong ô có cả hai nhãn; 86 lỗi còn lại không thể di chuyển. Kỳ vọng 20,5% số nhãn thực sự đổi giá trị. Trên L2-ARCTIC mọi lỗi đều di chuyển được, và 28–31% số nhãn đổi giá trị.
- **Huấn luyện lại từ đầu** bằng `train_md` nguyên bản, hoặc `train_pooled` của branch tham chiếu (cùng phép cập nhật, nhanh hơn): 8 epoch, không early stopping, cùng optimizer và trọng số lớp. 5 seed nhãn thật (42, 52, 62, 72, 82) và 5 hoán vị (1–5), hoán vị thứ k dùng seed huấn luyện thứ k. Head nhãn thật seed 42, 52, 62 phải trùng điểm với head `clean1` của branch tham chiếu, lệch dưới 0,05 logit.
- **IG cho H4:** seed 42, 52, 62 và hoán vị 1, 2, 3.
- **Kiểm tra hiệu năng:** AUC trong từng ô **người nói × âm**, gộp theo số cặp đúng–sai, trên test. Không dùng AUC thường hay AUC trong từng âm làm mức null: hoán vị giữ tỉ lệ lỗi của từng âm và từng người, nên head vẫn học được âm nào và giọng nào hay sai mà không hề có rò rỉ. AUC trong từng âm vẫn được báo. Null kỳ vọng là 0,5. Nếu trung bình 5 hoán vị lệch khỏi 0,5 quá 0,05, H4 **không được tính** và phải điều tra rò rỉ trước khi đọc attribution.

## 8. Quy tắc loại ca, kiểm soát chất lượng và chi phí

| Trường hợp | Xử lý |
|---|---|
| \|f(x) − f(x')\| < 0,1 | gắn cờ `low_delta`; sai số tương đối ghi là không xác định; báo residual tuyệt đối. **Vẫn giữ** trong phân tích chính |
| Residual ≥ 5% × max(\|f(x) − f(x')\|, 0,1) sau 320 bước | gắn cờ `not_converged`, vẫn giữ. Với ca không phải `low_delta`, đây đúng là sai số completeness ≥ 5% |
| Phân tích độ nhạy | chạy lại H1–H4 khi bỏ mọi ca có cờ. Nếu kết luận đổi, phải nêu ngay cạnh kết quả chính, kèm số người nói còn lại: dưới 9 người thì không phép nào qua được bước đầu của Holm |
| Attribution toàn 0 hoặc có NaN; đoạn không có khung | loại, đếm, báo lý do (R12, R19) |
| Câu thiếu `e` hoặc `c` sau khi loại | loại cả câu khỏi phép so đó |

Mốc 0,1 được chọn vì lớn hơn nhiều so với chênh lệch CPU–GPU lớn nhất đo ở Phase 0 (0,0055 logit). Trong v1 có 2 (L2-ARCTIC) và 3 (EpaDB) trên 240 bản đồ mỗi bộ dưới mốc này.

**Kiểm tra bắt buộc khi chạy:**
- Chỉ dùng `Trunk`, `run_inputs` và `fingerprint` của `scripts/xai_v2/cache.py`, không dùng cache của v1 (R01, R02). `Trunk` tính lại mã kiểm trọng số trước mỗi lần dùng cache; trên CPU mất khoảng 1,6 giây mỗi lần, trên GPU **chưa đo**, sẽ đo ở lần chạy thử.
- Hash toàn bộ trọng số model gốc trước và sau mỗi lần ngẫu nhiên hóa phải trùng nhau.
- Mỗi tầng ngẫu nhiên hóa phải chứng minh **đầu ra của module đã đổi**. Lý do cụ thể: `reset_parameters()` trên tích chập vị trí của XLS-R không có tác dụng, vì trọng số được tham số hóa bằng weight norm. Đã tái hiện trên một `Conv1d` nhỏ. `reinit.py` của branch tham chiếu dùng cách này nhưng chưa bao giờ gọi cho tích chập vị trí, nên kết quả ở đó không bị ảnh hưởng. Phase 1 phải gán trọng số mới qua thuộc tính `weight`.
- Tính lại 5% số bản đồ trong tiến trình khác. Cosine dưới 0,999 thì dừng và điều tra GPU (R17).

**Chi phí GPU ước tính: khoảng 25 giờ** trên RTX 3050, với khoảng 10 giây mỗi bản đồ IG theo log chạy v1.

| Phần | Bản đồ mỗi âm đích | Số bản đồ |
|---|---|---|
| DirectMD: 4 baseline, 1 chuẩn hóa tự do, 3 biến đổi, 3 seed ngẫu nhiên, 6 head | 17 | 270 × 17 = 4.590 |
| 7c19bf8: như trên, không có 6 head | 11 | 270 × 11 = 2.970 |
| Mẫu phụ, ngẫu nhiên hóa thêm, hai hệ | 7 mỗi hệ | 100 × 14 = 1.400 |

Trước lần chạy thật có một lần **chạy thử trên 10 ca sâu của v1**, không nằm trong mẫu, để đo thời gian và bắt lỗi. Nếu vượt ngân sách, cắt theo thứ tự: mẫu phụ, rồi B3 và B4, rồi L2-ARCTIC. **Không** cắt EpaDB hay bốn giả thuyết chính.

## 9. Khác với bản nháp của agent thống kê

| Bản nháp | Kế hoạch này | Lý do |
|---|---|---|
| H3 so độ giống sau khi ngẫu nhiên hóa toàn bộ với độ giống giữa các seed huấn luyện | H3 so lift của model đã học với model ngẫu nhiên | Các seed 42, 52, 62 chỉ khác nhau ở head và dùng chung encoder, còn phép ngẫu nhiên hóa đổi cả encoder: hai vế không so được. Phép so mới trả lời trực tiếp R03 |
| H4 so khoảng cách với các seed nhãn thật | Giữ nguyên | |
| Loại các ca sâu của v1 | Loại cả câu sâu của v1 và của branch tham chiếu | Branch tham chiếu đã đo IG trên các câu đó |
| AUC so với mốc chỉ biết âm vị | AUC trong từng âm, null 0,5 | Cùng mục đích, có mức null rõ ràng |

## 10. Thay đổi sau khi chốt

| Ngày | Thay đổi | Lý do | Đã xem kết quả Phase 1? |
|---|---|---|---|
| 2026-12-27 | Phân tích độ nhạy của H3: cờ `low_delta` của model **ngẫu nhiên** không phải lý do loại; cờ của model đã học và cờ không hội tụ vẫn loại | Model ngẫu nhiên gần như không phản ứng với đầu vào (Δ = 0,03 logit ở ca thử), nên quy tắc cũ sẽ loại gần hết và phân tích độ nhạy của H3 không tính được. Phân tích chính không đổi | Không. Chỉ xem một ca sâu của v1, ngoài mẫu, trên CPU |
| 2026-12-27 | Bổ sung chi phí: Comprehensiveness/Sufficiency cần thêm khoảng 5 giờ GPU, ngoài 25 giờ cho bản đồ | Bảng ở mục 8 chỉ đếm bản đồ IG. Ước tính theo log v1. Khi thiếu thời gian, cắt phần này **trước** mẫu phụ | Không |
| 2026-12-27 | Hoãn viết hình cho tới khi có số liệu | Hình không ảnh hưởng tới kiểm định; tránh thiết kế trên dữ liệu giả | Không |
| 2026-12-27 | Sau review độc lập: thêm đối chứng cho H1, H2, H3, H4 (mục 7), 1.300 bản đồ trên mẫu phụ, khoảng 3,6 giờ | H4 đạt cả khi mọi nhãn là nhiễu; H2 đạt trên mạng chưa học gì; H3 phụ thuộc cách khởi tạo. Đều tái hiện được trên dữ liệu giả | Không |
| 2026-12-27 | Thu hẹp các câu được phép viết ở mục 6; bảy phép kiểm định giữ nguyên | Như trên | Không |
| 2026-12-27 | Cổng của H4 dùng AUC trong từng ô người nói × âm | AUC trong từng âm vượt 0,5 khi người nói có tỉ lệ lỗi khác nhau: 0,65 trên dữ liệu giả không có rò rỉ | Không |
| 2026-12-27 | `not_converged` tính cả cho ca `low_delta`; cờ `low_delta` của head học nhãn hoán vị không phải lý do loại, như model ngẫu nhiên | Trước đó ca Δ nhỏ không bao giờ bị gắn cờ không hội tụ | Không |
| 2026-12-27 | Cố định 6 luồng CPU khi huấn luyện head, như branch tham chiếu | Lần huấn luyện đầu dùng 4 luồng và bị phép so với branch tham chiếu chặn lại: head EpaDB seed 42 lệch trung bình 0,72, tối đa 4,7 logit chỉ vì làm tròn. Ngưỡng 0,05 giữ nguyên | Không. Chỉ xem độ lệch của head nhãn thật |
| 2026-12-27 | Mã kiểm trọng số phải trùng ở hai lần tính liên tiếp, trừ khi lần đầu đã khớp giá trị biết trước | Lần chạy thử đầu dừng ở bản đồ thứ hai vì mã kiểm sai. Kiểm riêng: GPU trả 67 mã sai trên 55.380 lần tính, nhưng không byte trọng số nào đổi. Nguyên nhân phần cứng chưa xác định. Thay đổi trọng số thật vẫn bị phát hiện (có test) | Không |
| 2026-12-27 | Chạy thử 10 ca của v1 xong; thời gian đo thay cho ước tính 35 giờ. Không cắt phần nào | Xem dưới bảng | Chỉ xem trạng thái, cờ, số bước và thời gian; không tính thống kê H1–H4 |
| 2026-12-27 | Lần chạy thật chuyển sang GPU L4 trên Colab, tính lại từ đầu; phần đã chạy trên RTX 3050 không dùng | Nhanh hơn 2,2 lần (40 bản đồ: 212 giây so với 477). Cùng mã nhận dạng `c556375d7b29`. Vì mã trùng nhau, **không được trộn** hai file bản đồ | Chỉ xem độ khớp của 40 bản đồ chạy thử; 39 khớp, 1 lệch 0,004 (báo cáo, mục 9) |
| 2026-12-27 | Viết code hình, bảng (`phase1_report.py`) và khung báo cáo | Chốt cách trình bày trước khi có số liệu. Thử trên bản đồ giả | Không |

**Chi phí theo lần chạy thử: khoảng 22 giờ GPU** cho 10.800 bản đồ. Gồm 16,8 giờ bản đồ, 3,4 giờ Comprehensiveness/Sufficiency, khoảng 0,8 giờ tính lại 5%, và khoảng 4% cho kiểm tra trọng số giữa các bản đồ. Con số giả định thời gian tỉ lệ với độ dài audio; nếu không quy đổi theo độ dài thì riêng phần bản đồ là 25,2 giờ. Chỉ dựa trên 10 ca, chưa tính thời gian khởi động lại sau lỗi GPU.

- 435 trên 435 bản đồ và 20 trên 20 lượt Comprehensiveness/Sufficiency đạt trạng thái `ok`; GPU không gặp lỗi phải khởi động lại.
- Mã kiểm trọng số trên GPU mất 0,21 giây mỗi lần.
- Tính lại 100 bản đồ chọn ngẫu nhiên trong tiến trình khác: cả 100 trùng, 1 − cosine lớn nhất 3,7e-14, cùng số bước. Với 0 lỗi trên 100, tỉ lệ bản đồ sai vẫn có thể tới khoảng 3% (cận trên 95%), nên bước `recheck` của lần chạy thật vẫn bắt buộc.
- Nguồn: `results/xai_faithfulness_v2/phase_1/pilot_cuda.json` và `pilot_recheck_cuda.json`. Khi phải cắt, vẫn theo thứ tự ở mục 8; các đối chứng mới cắt **sau cùng** trong mẫu phụ.

## 11. Code

| Phần | File |
|---|---|
| Baseline, biến đổi, IG, model ngẫu nhiên, Comprehensiveness/Sufficiency | `scripts/xai_v2/phase1_maps.py` |
| Huấn luyện head, hoán vị nhãn | `scripts/xai_v2/phase1_heads.py` |
| Các bước chạy: `heads` → `pilot` → `maps` → `faith` → `recheck` → `aggregate` | `scripts/xai_v2/phase1_run.py` |
| Kiểm định và thống kê | `scripts/xai_v2/phase1_stats.py` |
| Hình, bảng, manifest; chạy sau `aggregate` | `scripts/xai_v2/phase1_report.py` |
| Nhiễu cộng, chép nguyên từ branch tham chiếu | `scripts/xai_v2/additive_noise.py` |

`heads` luôn chạy trên CPU và phải chạy trước. Mọi bước khác chạy tiếp được sau khi bị ngắt và tự khởi động lại sau lỗi GPU. Không chạy hai bước cùng lúc. `aggregate` từ chối chạy khi còn thiếu bản đồ, `recheck` chưa đạt, hoặc `faith` mới xong một phần. Sửa code tính bản đồ làm mất hiệu lực cache; sửa code thống kê thì không.

## Tài liệu phương pháp

- Sundararajan, Taly, Yan. *Axiomatic Attribution for Deep Networks*. ICML 2017. arXiv:1703.01365.
- Adebayo và cộng sự. *Sanity Checks for Saliency Maps*. NeurIPS 2018. arXiv:1810.03292.
- Holm. *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 1979.

Hai bài arXiv đã đối chiếu tên, tác giả và năm với arXiv ngày 2026-12-27; bài của Holm chưa đối chiếu. Việc đọc phương pháp gốc thuộc phần đầu của Phase 1.
