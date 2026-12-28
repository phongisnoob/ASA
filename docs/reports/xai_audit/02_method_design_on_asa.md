# 02. Thiết kế phương pháp: kiểm toán Faithfulness và Shortcut trên kiến trúc ASA

Tài liệu này là đặc tả phương pháp. Nó **không chứa kết quả XAI nào**. Các con số ở đây chỉ thuộc bốn loại: hằng số trong code, số đếm của dữ liệu và nhãn, tham số thí nghiệm, và ngưỡng quy ước chốt trước khi xem kết quả (mục 5.6). Kết quả nằm trong `results/` và `03_demo_findings_and_slides.md`.

Hai hệ được kiểm toán, đều ở seed 42:

| Tên | Cấu trúc | `kind` trong code |
|---|---|---|
| `DirectMDHead` | mean + max pooling đặc trưng tầng 18 trong đoạn âm vị, nối embedding của âm vị chuẩn, qua MLP, ra một logit "phát âm sai" | `directmd` |
| `7c19bf8` | `LayerNorm` không tham số + `Linear` 40 lớp (CTC) trên tầng 18, M4 tính `log_margin` trên đoạn âm vị | `linear_l18` |

Hai hệ đọc **cùng một** vector tầng 18 của cùng một XLS-R 300M đóng băng. Vì vậy lượng thông tin nền lọt vào tầng 18 là như nhau; khác biệt đo được giữa hai hệ chỉ đến từ head, cách gộp khung, dữ liệu huấn luyện head và calibration.

Đường dẫn code viết tắt: `m2/` = `modules/m2/src/asa_m2/`, `m3/` = `modules/m3/src/asa_m3/`, `m4/` = `modules/m4/src/asa_m4/`.

---

## 1. Câu hỏi nghiên cứu và các đường rò rỉ

### 1.1 Câu hỏi

> Khi mô hình chấm âm `/s/` của một người là sai, quyết định đó dựa trên đoạn âm `/s/`, hay dựa trên tiếng ồn và ngữ cảnh xung quanh?

Phát biểu thành đại lượng đo được: với waveform `x`, đoạn đích `[t_start, t_end)` giữ cố định và điểm số `f(x; i)` của âm vị thứ `i`, điểm số thay đổi bao nhiêu khi (a) chỉ sửa bên trong đoạn, (b) chỉ sửa nền im lặng, (c) chỉ sửa phần lời nói còn lại?

### 1.2 Vì sao gộp khung trong đoạn không chặn được rò rỉ

`DirectMDHead.pool` chỉ lấy các khung trong `[start, end)` (`m3/single_encoder.py:136-149`), và `score_segment` chỉ lấy `probs[indices]` (`m4/acoustic/segment_scorer.py:65-69`). Nhưng thứ được gộp là vector **tầng 18**, và mỗi vector đó đã là hàm của toàn bộ câu. Có ba đường toàn cục và một đường cục bộ:

| Đường | Vị trí trong code | Phạm vi | Cơ chế |
|---|---|---|---|
| P1. Chuẩn hóa toàn câu | `m3/audio.py:30-32` | cả câu | `x̃ = (x − mean(x)) / max(std(x), 1e-7)`: đổi nền làm đổi `mean`, `std`, nên đổi biên độ của chính đoạn `/s/` |
| P2. `pos_conv_embed` | `m3/single_encoder.py:61` | kernel 128 khung, khoảng ±1,28 s | tích chập vị trí trộn các khung lân cận trước tầng 1 |
| P3. Self-attention | `m3/single_encoder.py:63-64` | cả câu, 18 tầng | mọi khung có thể đọc mọi khung khác, kể cả khung im lặng |
| P4. Receptive field của CNN (cục bộ) | `m3/timing.py:24-35` | 400 mẫu = 25 ms mỗi khung | khung có tâm sát biên đoạn đọc tối đa 12,5 ms tín hiệu ngoài đoạn |

CNN của checkpoint này dùng `feat_extract_norm = "layer"` (theo `config.json` của XLS-R), tức chuẩn hóa theo kênh trong từng khung. Vì vậy CNN không tạo thêm đường toàn cục nào.

Hệ quả: phép đo phải đặt **trước** Transformer. Nếu che vector tầng 18 ngoài đoạn, điểm số hiển nhiên không đổi, và kết luận "không rò rỉ" khi đó là sai về logic.

### 1.3 Vị trí các hook

```mermaid
flowchart TD
    W["Raw waveform 16 kHz<br/>load_raw_wave"] --> H1{{"HOOK A: sửa waveform<br/>occlusion, time-frequency, silence swap,<br/>deletion / insertion"}}
    H1 --> N["Chuẩn hóa mean/std toàn câu<br/>P1 (norm_stats có thể đóng băng)"]
    N --> C["CNN feature extractor<br/>512-d, bước 20 ms, RF 25 ms (P4)"]
    C --> H2{{"HOOK B: chuỗi khung CNN<br/>Integrated Gradients, Input x Gradient"}}
    H2 --> FP["feature_projection 512 -> 1024"]
    FP --> PC["+ pos_conv_embed (P2)"]
    PC --> T["Transformer layers 1..18<br/>self-attention toàn câu (P3)"]
    T --> H["hidden_states[18]"]
    SEG["Segments M2 [t_start, t_end)<br/>GIỮ CỐ ĐỊNH"] --> D
    SEG --> L
    H --> D["DirectMDHead: pool + MLP<br/>f = logit"]
    H --> L["7c19bf8: LayerNorm + Linear 40<br/>score_segment: f = -log_margin"]
    D --> DD["p_error = sigmoid(logit)<br/>quyết định: ngưỡng logit OOF"]
    L --> LD["p_error = Platt của M4<br/>quyết định: artifact OP1 / OP2"]
    R["Adebayo: hoán vị trọng số<br/>head, rồi layer 18, 17, 16, 15"] -.-> T
    R -.-> D
    R -.-> L
```

### 1.4 Thí nghiệm nào tách được đường nào

| Thí nghiệm | Đường được mở | Tách được | Không tách được |
|---|---|---|---|
| Hook A, chuẩn hóa tự do (mặc định) | P1 + P2 + P3 + P4 | ảnh hưởng **tổng** của một vùng tín hiệu, đúng như khi triển khai | từng đường riêng lẻ |
| Hook A với `norm_stats = (mean, std)` của bản gốc | P2 + P3 + P4 | loại P1; so với hàng trên cho biết vai trò của chuẩn hóa | P2 với P3 |
| Hook B (IG, Input x Gradient) | P2 + P3 | phân bổ điểm số theo khung CNN khi `x̃` đã cố định | P1 (đã xảy ra trước hook); P2 với P3 |
| Adebayo | không phải phép đo rò rỉ | kiểm tra attribution có phụ thuộc trọng số đã học hay không | mọi đường |

Cách tính đóng góp của P1 trên cùng một phép đổi nền:

- `Δ_free = f(x) − f(x_bg)`, trong đó `x_bg` được chuẩn hóa bằng thống kê của chính nó.
- `Δ_frozen = f(x) − f(x_bg | mean(x), std(x))`.
- `Δ_free − Δ_frozen` là phần **gắn với** P1. Mô hình phi tuyến nên đây không phải phân rã cộng tính chính xác; chỉ dùng để nói P1 lớn hay nhỏ so với phần còn lại.

**Attention và `pos_conv_embed` không được tách trong nghiên cứu này.** Do đó báo cáo chỉ được viết "rò rỉ qua phần ngữ cảnh của encoder", không được viết "rò rỉ qua self-attention" như một kết quả đã chứng minh.

---

## 2. Bảng ánh xạ API thật sang phép kiểm toán

| Thành phần ASA | file:line | Hành vi đã đọc trong code | Dùng trong audit |
|---|---|---|---|
| `parse_textgrid`, `ParsedInterval` | `m2/alignment/textgrid_parser.py:328`, `:36-45` | đọc nguyên trạng `start`, `end`, `label`, không sửa (`:9-10`) | nguồn gốc của `[t_start, t_end)` |
| Gán vai trò âm vị | `m2/alignment/exporter.py:183-185`, `:200-207` | `mapper.classify(label)` cho `phone`, `silence`, `oov_marker` hoặc `unknown`; thời gian chép thẳng từ TextGrid | `segments_from_m2`, `silence_intervals_from_m2` |
| Nhãn im lặng | `m2/phonemes/mapping.py:243-244` | nhãn thuộc `silence_labels`, hoặc nhãn rỗng khi `""` có trong tập đó | định nghĩa `B_sil` |
| `preprocess_waveform` | `m3/audio.py:16-32` | `normalize=False` trả về trước bước mean/std (`:29`); từ chối `std < 1e-6` (`:31`) | `load_raw_wave`; adapter tự chuẩn hóa **sau** khi sửa nhiễu |
| `frame_intervals` | `m3/timing.py:49-62` | tâm khung `c_t = 0,0125 + 0,02·t` giây | `frame_centers` |
| `FrozenXLSRCTC.forward` | `m3/model.py:72-83` | lấy `hidden_states[18]`, bọc trong `no_grad` | **không gọi trực tiếp cho IG**; `XLSRTrunk` chạy lại cùng phép tính có gradient |
| `classify_hidden_states` | `m3/model.py:85-91` | `F.layer_norm` rồi `Linear` | gọi nguyên bản cho `7c19bf8` |
| `output_lengths` | `m3/model.py:93-97` | công thức độ dài CNN của HF | mọi nhiễu giữ nguyên số mẫu `N`, nên `T` không đổi |
| `SharedTrunkSplitTop.trunk` | `m3/single_encoder.py:53-65` | CNN, projection, `pos_conv_embed`, tầng `1..split`; đầu ra trước LayerNorm cuối | mẫu tham chiếu để tách `cnn()` và `transformer()` |
| `DirectMDHead.pool`, `forward` | `m3/single_encoder.py:136-149`, `:151-155` | LayerNorm, mean và max trên `[start, end)`; nối embedding âm vị; MLP | `f` của `directmd`; `max` làm gradient chỉ khả vi từng khúc |
| `select_frames` | `m4/acoustic/frame_mapper.py:62-92` | kiểu `centers`: chọn `t` khi `start ≤ c_t < end`, trọng số 1 (`:87-92`) | `frames_of_interval` cho `S` và `B_sil` |
| `score_segment` | `m4/acoustic/segment_scorer.py:55-94` | trung bình posterior, đối thủ mạnh nhất ngoài đích và blank, `log_margin` | `torch_log_margin` |
| `score_phones` | `m4/detection/phone_scorer.py:63-102` | chỉ chấm `label_role == "phone"`; không đủ khung thì không chấm (`:90-91`) | quy tắc `NaN` |
| `_fit_platt` | `m4/calibration/calibrator.py:91-124` | `p = sigmoid(a·score + b)`, bắt buộc `a < 0` | `p_error` của `7c19bf8` |
| `CalibrationArtifact.verdict`, `apply_model` | `m4/schemas/calibration.py:139-141`, `:45-65` | `error`, `correct` hoặc `uncertain` theo ngưỡng ± band | `decision_op1`, `decision_op2` |

### 2.1 DirectMD và M4 không chọn khung giống hệt nhau

`segments()` của DirectMD nằm ở `scripts/multidataset/ablate_single_encoder.py:218-227`:

```text
a = searchsorted(centres, t_start)
b = max(a + 1, searchsorted(centres, t_end))    # luôn có ít nhất 1 khung
đoạn = [a, min(b, T))
```

Với đoạn chứa ít nhất một tâm khung, hai quy tắc cho cùng tập khung. Khác biệt chỉ xuất hiện ở đoạn quá ngắn, **không chứa tâm khung nào**: M4 trả tập rỗng và không chấm (`not_evaluated`), còn DirectMD lấy khung đầu tiên có tâm sau `t_start`, tức một khung có tâm nằm ngoài đoạn. Trong bảng đã công bố có 34 âm vị như vậy trên L2-ARCTIC và 2 trên EpaDB test.

Quy ước của audit:

- Mỗi hệ giữ đúng quy tắc gốc của nó để tái lập được số đã công bố.
- `S` trong mọi chỉ số định vị lấy theo `select_frames`. Nếu `S` rỗng, âm vị bị loại khỏi phép đo và **số bị loại phải được báo cáo**.
- So sánh cặp giữa hai hệ chỉ dùng các âm vị mà cả hai cùng chấm.

---

## 3. Bốn nguyên tắc thực nghiệm

### 3.1 Fixed-Alignment Perturbation

**Lý do.** Nếu chạy lại aligner sau khi thêm nhiễu, ranh giới `/s/` sẽ dịch. Khi đó thay đổi điểm số trộn hai nguyên nhân: aligner đổi và mô hình đổi. Câu hỏi của ta chỉ hỏi về mô hình.

**Công thức.** Với phép nhiễu `π`:

```text
Δ_π(i) = f(x; seg_i) − f(π(x); seg_i),   seg_i = [t_start, t_end) lấy từ M2 trên x gốc
```

`π` giữ nguyên số mẫu, nên `T` và tập khung `S` cũng giữ nguyên.

**Kiểm tra.** Hàm nhiễu không sửa `segments`; đầu ra cùng độ dài đầu vào; mẫu ngoài vùng che trùng từng bit với bản gốc.

**Giới hạn.** Phép này không đo độ nhạy của cả pipeline. Nhiễu ngoài thực tế còn có thể làm hỏng alignment, và phần đó nằm ngoài phạm vi.

### 3.2 Điểm số đích `f(x; i)`

Quy ước dấu chung: **`f` càng cao thì càng có khả năng phát âm sai**.

| | `directmd` | `linear_l18` (`7c19bf8`) |
|---|---|---|
| `f` cho IG và gradient | logit của MLP | `−log_margin` |
| `p_error` cho occlusion, deletion, insertion | `sigmoid(logit)` | `sigmoid(a·log_margin + b)`, Platt của M4 |
| Quyết định | `logit ≥ ngưỡng OOF` của OP1, OP2 | `verdict == "error"` từ artifact OP1, OP2 đóng băng |

`log_margin` của M4, với `w_t` là trọng số khung đã chuẩn hóa và `P_t` là softmax 40 lớp:

```text
m          = Σ_{t∈S} w_t · P_t
log_margin = log(m[target] + ε) − log( max_{c ≠ target, c ≠ blank} m[c] + ε ),   ε = 1e-8
```

**Vì sao cần bản torch.** `score_segment` nhận NumPy, và `FrozenXLSRCTC.forward` chạy encoder trong `no_grad`, nên không lấy được gradient. `torch_log_margin` viết lại đúng công thức trên và phải khớp `score_segment` trong sai số **1e-5** (tiêu chuẩn của unit test). Phép `max` trên đối thủ khả vi từng khúc; tại điểm đổi đối thủ, gradient nhảy bậc.

**Vì sao IG dùng logit chứ không dùng xác suất.** Sigmoid bão hòa làm gradient gần 0 ở những ca mô hình rất chắc chắn, tức đúng những ca cần giải thích.

**Vì sao `p_error` của `7c19bf8` không lấy từ artifact đóng băng.** Phần lớn artifact không định nghĩa xác suất:

- L2-ARCTIC, seed 42: cả 4 fold ở OP1 và fold HQTV ở OP2 là `global_threshold`; ba fold còn lại ở OP2 là `isotonic`.
- EpaDB: cả OP1 và OP2 là `phone_specific_threshold`.
- `p_error_of` trả `None` với kiểu `threshold` (`m4/schemas/calibration.py:35-42`). Isotonic là hàm từng khúc có nhiều đoạn phẳng, nên một thay đổi thật của điểm số có thể cho `Δp = 0`.

Platt cho một thang trơn, đơn điệu và dùng được cho mọi fold. Nó **chỉ** dùng để đo độ lớn thay đổi. Mọi quyết định và Background Flip Rate vẫn lấy từ artifact đóng băng, để kết luận nói về đúng hệ đã công bố.

**Hai cảnh báo khi đọc `p_error`:**

1. `sigmoid(logit)` của DirectMD chưa được calibrate: head được huấn luyện bằng BCE có `pos_weight` (`ablate_single_encoder.py:251-275`). Vì vậy `Δp` của hai hệ **không cùng thang**. So sánh giữa hai hệ nên dựa trên quyết định, trên tỉ số không thứ nguyên (`R_TC`, mass chia cho chance), và luôn kèm số tuyệt đối.
2. Điểm `p = 0,5` không trùng ngưỡng OP1 hay OP2. "Lớp dự đoán" trong các chỉ số `_pred` (mục 4.3) vì vậy có thể khác quyết định của hệ.

**Vùng `uncertain`.** Artifact của `7c19bf8` có band dương ở hầu hết fold. Theo quy ước forced, `uncertain` được tính là chấp nhận, nên chuyển từ `correct` sang `uncertain` không bị đếm là flip. DirectMD không có band. Do đó phải đọc flip rate cùng với `|Δp|`.

### 3.3 Che tín hiệu không tạo artifact

**Lý do.** Cắt đột ngột về 0 tạo một bước nhảy. Bước nhảy có phổ rộng, nghe như tiếng "click", và năng lượng của nó lan lên dải 4–8 kHz. Đó chính là dải mang năng lượng xát của `/s/`. Nếu không xử lý, mô hình có thể phản ứng với tiếng click do ta tạo ra, và phép thử "mô hình có nhìn dải 4–8 kHz không" bị nhiễm.

**Công thức.** Với khoảng che `[u, v)`, nền thay thế `b` và cửa sổ `g` có hai sườn Hann dài 5 ms (80 mẫu ở 16 kHz) nằm **bên trong** khoảng:

```text
x'[n] = (1 − g[n]) · x[n] + g[n] · b[n]
g[n] = 0 ngoài [u, v);   sườn lên g = ½(1 − cos(π·(k + ½)/K)), k = 0..K−1, K = 80;   g = 1 ở phần giữa
```

Sườn nằm bên trong để tín hiệu ngoài vùng che không bị đụng tới. Cái giá là khoảng 5 ms ở mỗi mép chỉ bị che một phần, đáng kể với âm rất ngắn. Ở đầu và cuối file không cần sườn, vì không có tín hiệu liền kề. Khoảng ngắn hơn 10 ms thì sườn co lại còn nửa độ dài khoảng.

**Kiểm tra.** Mẫu ngoài khoảng trùng từng bit; không có bước nhảy lớn ở biên; các khung liền nhau được gộp thành một khoảng trước khi che, để không tạo sườn ở giữa.

### 3.4 Nhiều baseline

**Lý do.** Không có tín hiệu nào thật sự "không chứa thông tin". Im lặng số tuyệt đối gần như không xuất hiện trong bản thu thật nên có thể là đầu vào lạ. Pink noise tự nhiên hơn, nhưng bản thân nó là một loại tiếng ồn.

| Baseline | Định nghĩa | Rủi ro riêng |
|---|---|---|
| `zero` | biên độ 0 | ngoài phân phối; làm giảm `std` toàn câu (P1) |
| `pink_noise` | phổ công suất 1/f, RMS −40 dBFS (biên độ RMS 0,01), seed 42 | có thể **to hơn** nền gốc của bản thu rất sạch |

**Quy tắc.** Kết luận chỉ được coi là chắc khi cùng chiều ở cả hai baseline. Nếu trái chiều, báo cả hai và xếp vào "chưa kết luận". Với IG, baseline tương ứng là đặc trưng CNN của waveform im lặng hoặc của pink noise, không phải vector 0 tùy ý trong không gian 512 chiều.

---

## 4. Công thức các chỉ số

Ký hiệu: `T` số khung; `S` khung của âm đích; `B_sil` khung im lặng; `a_t` attribution của khung `t`; `p(·)` là `p_error`. Mọi chỉ số định vị dùng `|a_t|`.

### 4.1 Attribution

**Temporal sliding occlusion** (cửa sổ 40 ms, bước 20 ms). Với cửa sổ `W_t` có tâm trùng tâm khung `t`:

```text
a_t = f(x) − f(x \ W_t)
```

Tính riêng cho logit (`attr_logit`) và xác suất (`attr_p`). Cửa sổ rộng gấp đôi bước, nên giá trị ở khung sát biên `S` có phần của tín hiệu bên kia biên. `a_t > 0` nghĩa là vùng đó đang **đẩy điểm về phía "sai"**.

**Time–frequency occlusion.** STFT với `n_fft = 512`, `hop = 160`; che ô (dải tần × khoảng thời gian), dựng lại waveform rồi tính `Δ` như trên. Các dải: 0–1, 1–2,5, 2,5–4 và 4–8 kHz; trục thời gian chia 20 ô đều trên cả câu, nên biên ô không trùng `[t_start, t_end)`. Biên ô được làm mềm, và cửa sổ STFT dài 32 ms làm nhòe thêm theo thời gian.

**Integrated Gradients theo khung.** `z` là đặc trưng CNN `[T, 512]`, `z'` là baseline, `(α_m, ω_m)` là nút và trọng số Gauss–Legendre trên `[0, 1]`:

```text
IG_{t,d} = (z_{t,d} − z'_{t,d}) · Σ_m ω_m · ∂f(z' + α_m (z − z')) / ∂z_{t,d}
a_t      = Σ_d IG_{t,d}                                             (có dấu)
completeness_error = | Σ_t a_t − (f(z) − f(z')) | / | f(z) − f(z') |
```

Mẫu số `|f(z) − f(z')|` là định nghĩa của tài liệu này; nếu `attributions.py` chuẩn hóa khác thì phải ghi rõ trong JSON.

Bắt đầu với một quy tắc Gauss-Legendre 40 bước trên cả đường đi. Nếu sai số còn ≥ 5%, đường đi được chia thành nhiều đoạn 8 nút và đoạn có phần dư lớn nhất được chia đôi tiếp, tối đa 320 lần tính gradient. Sai số cuối cùng được ghi đúng như đo được. Khi `f(z) ≈ f(z')`, mẫu số gần 0 và sai số tương đối mất ý nghĩa; các ca này phải được đánh dấu.

**Input x Gradient:** `a_t = Σ_d z_{t,d} · ∂f/∂z_{t,d}`, là đối chứng rẻ cho IG.

### 4.2 Định vị

| Chỉ số | Công thức | Hướng tốt | Mức ngẫu nhiên |
|---|---|---|---|
| In-span mass | `Σ_{t∈S} abs(a_t) / (Σ_t abs(a_t) + 1e-12)` | cao | `abs(S)/T` |
| In-span mass ±40 ms | như trên, `S` nới 2 khung mỗi phía và cắt trong `[0, T)` | cao | `abs(S₄₀)/T` |
| Pointing game | `1[argmax_t abs(a_t) ∈ S]` | cao | `abs(S)/T` |
| Silence leakage | `Σ_{t∈B_sil} abs(a_t) / (Σ_t abs(a_t) + 1e-12)` | thấp | `abs(B_sil)/T` |

**Mức ngẫu nhiên là bắt buộc.** Attribution đều trên mọi khung cho mass đúng bằng `|S|/T`. Một âm vị thường chỉ chiếm phần nhỏ của câu, nên mass thấp về tuyệt đối vẫn có thể cao gấp nhiều lần chance. Ngược lại, câu có nhiều khoảng lặng cho leakage cao ngay cả khi mô hình không ưu tiên khoảng lặng. Vì vậy luôn báo kèm hai tỉ số:

```text
Lift_S   = mass(S) / (|S|/T)
Lift_sil = leakage / (|B_sil|/T)
```

`Lift_S > 1`: tập trung vào âm đích hơn mức đều. `Lift_sil < 1`: ít chú ý khoảng lặng hơn mức đều. Vì dùng `|a|`, mass không phân biệt bằng chứng ủng hộ với bằng chứng phản đối; đường cong có dấu được giữ trong hình.

### 4.3 Faithfulness: deletion và insertion

Xếp khung theo `|a_t|` giảm dần. `K = {0,05; 0,10; 0,15; 0,20; 0,30; 0,50}`. `x\k` là waveform bị che `⌈kT⌉` khung hạng cao nhất; `x|k` là waveform **chỉ giữ** các khung đó.

```text
Comprehensiveness = 1/|K| · Σ_{k∈K} [ p(x) − p(x\k) ]                     cao là tốt
AOPC              = 1/(|K|+1) · Σ_{k∈{0}∪K} [ p(x) − p(x\k) ]             cao là tốt
Deletion AUC      = ∫ p(x\k) dk / 0,5   (hình thang, k từ 0 đến 0,5)       thấp là tốt
Sufficiency       = 1/|K| · Σ_{k∈K} [ p(x) − p(x|k) ]                     gần 0 là tốt
Sufficiency_abs   = 1/|K| · Σ_{k∈K} | p(x) − p(x|k) |                     thấp là tốt
Insertion AUC     = ∫ p(x|k) dk / 0,5   (k = 0 là che toàn bộ)             cao là tốt
```

**Biến thể `_pred`.** Với âm vị được chấm đúng (`p` thấp), xóa bằng chứng không nhất thiết làm `p_error` giảm, nên bản gốc không có hướng đọc rõ ràng. Ta thay `p` bằng xác suất của lớp được dự đoán **trên bản gốc**, và giữ nguyên lớp đó cho mọi bản che:

```text
q(·) = p(·)       nếu p(x) ≥ 0,5
q(·) = 1 − p(·)   nếu p(x) < 0,5
```

Bản gốc là chỉ số chính cho âm bị chấm sai; `_pred` là chỉ số chính khi gộp mọi âm vị.

**Đối chứng bắt buộc.** Chạy lại đúng quy trình với `random_ranking` (hoán vị ngẫu nhiên, seed 42). Che 50% số khung sẽ làm hỏng gần như mọi mô hình. Vì vậy chỉ **hiệu số** giữa attribution và random, bắt cặp trên cùng âm vị, mới là bằng chứng về faithfulness.

### 4.4 Occlusion theo vùng và `R_TC`

`span_region_occlusion` che lần lượt năm vùng. Ba vùng đầu chia kín cả câu:

- `target`: đoạn `[t_start, t_end)`.
- `silence`: các khoảng im lặng.
- `other_speech`: phần còn lại.
- `near100`: mọi thứ trong vòng 100 ms quanh đích, **kể cả khoảng lặng nếu nó kề bên**; chồng lên hai vùng trước.
- `outside`: mọi thứ ngoài đích.

```text
R_TC = |Δ_target| / (|Δ_outside| + 1e-8)
```

- `R_TC > 1`: xóa âm đích tác động mạnh hơn xóa toàn bộ phần còn lại.
- Khi cả hai `|Δ|` dưới `1e-4`, tỉ số là nhiễu số học và được đặt `NaN`; phải báo số ca `NaN`.
- Phân phối lệch phải mạnh, nên báo **trung vị và tỉ lệ ca có `R_TC > 1`**, không chỉ trung bình.
- Tính trên logit là chính (tránh bão hòa), trên `p` là phụ.
- Các vùng có thời lượng rất khác nhau: `outside` thường dài hơn `target` nhiều lần. Phải ghi số giây của từng vùng. `R_TC < 1` tự nó **không** chứng minh shortcut.

### 4.5 Nhạy cảm với nền

`x_bg` là bản đã thay **mọi** khoảng im lặng và giữ nguyên mọi mẫu lời nói. `d(·)` là quyết định nhị phân, forced.

```text
Background Flip Rate (OP) = 1/n · Σ_i 1[ d_OP(x; i) ≠ d_OP(x_bg; i) ]
Mean |Δp|_bg              = 1/n · Σ_i | p(x; i) − p(x_bg; i) |      (kèm phân vị 95)
```

Flip được tách theo hai chiều. `accept → flag` là lời buộc tội sai tiềm tàng do nền; `flag → accept` là lỗi bị nền che mất. Hai chiều có hậu quả khác nhau với người học và có thể triệt tiêu nhau nếu chỉ nhìn tổng số ca bị gắn cờ.

SNR khi trộn nhiễu: `SNR_dB = 20·log10(RMS_lời_nói / RMS_nhiễu)`, với RMS lời nói tính trên các đoạn `phone`.

### 4.6 Kiểm tra Adebayo (model randomisation)

Hoán vị trọng số theo tầng, cộng dồn từ trên xuống: head, rồi `layers[17]`, `[16]`, `[15]`, `[14]` (chỉ số từ 0, tức tầng 18, 17, 16, 15). Ở mỗi bước, tính lại IG và so với IG gốc bằng Spearman trên `|a|`, Spearman có dấu và cosine.

```text
Sanity drop = 1 − ρ_Spearman( |a_gốc| , |a_sau hoán vị| )
```

Nếu attribution gần như không đổi khi trọng số đã bị phá, bản đồ đó phản ánh cấu trúc của tín hiệu đầu vào chứ không phản ánh mô hình, và **không được dùng làm bằng chứng**. Mọi thao tác chạy trên bản sao tạm; trọng số gốc được khôi phục.

### 4.7 Khoảng tin cậy

- Đơn vị lấy mẫu lại là **câu**, vì các âm vị trong một câu dùng chung waveform, chuẩn hóa và nền, nên không độc lập.
- Phân tầng theo **người nói**: mỗi lượt rút lại câu trong từng người nói. `B = 1000`, seed 42, khoảng phân vị 95%.
- Dùng lại `bootstrap_weights(mode="stratified")` và `summarise_draws` của `scripts/multidataset/tier2_metrics.py:144-172`. Seed mặc định của hàm đó là 20261215, nên phải truyền 42 tường minh.
- So sánh hai hệ, hoặc attribution với random, dùng bootstrap **bắt cặp** trên cùng âm vị.
- Phân tầng coi tập người nói là cố định. Khoảng tin cậy vì vậy **không** bao gồm bất định khi sang người nói mới.

---

## 5. Giao thức

### 5.1 Mô hình, checkpoint và calibration

| Corpus | Phần | `directmd` | `7c19bf8` |
|---|---|---|---|
| L2-ARCTIC, 4 người nói tiếng Việt (HQTV, PNV, THV, TLV) | head | LOSO: huấn luyện trên 3 người còn lại | `fold_k/seed_42/best.pt` có người được chấm là held-out |
| | ngưỡng | OOF logit theo người nói, trong 3 người huấn luyện | `heldout_<SPK>/seed_42/OP{1,2}_auto.json` |
| | `p_error` | `sigmoid(logit)` | Platt khớp trên `log_margin` đã công bố của 3 người còn lại |
| EpaDB test (10 người nói) | head | huấn luyện trên EpaDB `m4_calibration_dev` | `fold_4` (held-out TLV) |
| | ngưỡng | OOF logit, 5 fold theo người nói của dev | `cal_s42/OP{1,2}_auto.json` |
| | `p_error` | `sigmoid(logit)` | Platt khớp trên posterior của dev trong `cal_s42/m3_cal` |

**Không rò rỉ người nói.** Người được chấm không có mặt trong dữ liệu huấn luyện head chấm họ, cũng không có trong dữ liệu chọn ngưỡng hay khớp Platt áp dụng cho họ. Ba điểm phải khai báo:

1. Trên L2-ARCTIC, Platt dùng `log_margin` của 3 người khác, mỗi người do head LOSO của chính họ chấm; các head đó có dùng người đang được chấm làm dữ liệu huấn luyện. Đây là ảnh hưởng gián tiếp lên 2 tham số thang đo, không tác động đến quyết định.
2. Artifact L2-ARCTIC của `7c19bf8` được khớp trên chính 3 người nói huấn luyện của fold, nên ngưỡng có thể lạc quan. Audit giữ nguyên vì mục tiêu là kiểm tra hệ đã công bố.
3. Head DirectMD của các ô đã công bố không được lưu, nên phải huấn luyện lại. Trước khi audit, phải đối chiếu logit và quyết định với `phones.csv` đã công bố và ghi mức khớp.

### 5.2 Hai tầng bằng chứng

| | Tầng A: audit sâu từng âm vị | Tầng B: đổi nền trên toàn bộ tập test |
|---|---|---|
| Đơn vị | mẫu phân tầng các âm vị | mọi âm vị được chấm trong mọi câu test |
| Phạm vi | số ca giới hạn, ưu tiên `/s/` | 600 câu L2-ARCTIC và 353 câu EpaDB |
| Phép đo | occlusion, time–frequency, IG, deletion/insertion, `R_TC`, Adebayo | flip rate, `abs(Δp)`, đóng băng `norm_stats` |
| Trả lời | mô hình nhìn vào đâu, với ca cụ thể | nền có đổi quyết định không, thường xuyên đến mức nào |
| Giới hạn | **không** phải ước lượng tỉ lệ trong quần thể | không cho biết mô hình nhìn vào đâu |

Tầng B là bằng chứng chính cho câu hỏi về nền. Nó không phụ thuộc phương pháp attribution và không bị thiên lệch do chọn ca.

### 5.3 Lấy mẫu tầng A

- Phân tầng theo corpus × nhãn (`correct` / lỗi) × quyết định (gắn cờ / chấp nhận), tức TP, FN, FP, TN; rải đều người nói khi có thể; seed 42.
- Hai hệ được đo trên **cùng** danh sách âm vị. Hệ và operating point dùng để định nghĩa tầng phải được ghi trong JSON.
- `/s/` được lấy ưu tiên. Yêu cầu "ít nhất 10 ca TP `/s/`" chỉ khả thi trên L2-ARCTIC (155 lỗi `/s/` được gán nhãn); EpaDB test chỉ có 4 lỗi `/s/`.
- Trong 155 lỗi đó có 82 thay âm và 73 mất âm. Với ca **mất âm**, đoạn M2 gán cho `/s/` có thể không chứa `/s/` nào, nên phải tách khỏi ca thay âm khi diễn giải.
- Tách `/s/` **kề khoảng lặng** với `/s/` nằm giữa lời nói. Chỉ nhóm đầu chịu đường cục bộ P4 khi đổi nền.
- Case study được chọn theo quy tắc viết sẵn trong code, không chọn bằng mắt sau khi xem hình.

### 5.4 Điều kiện nền ở tầng B

Chỉ dùng nhiễu tổng hợp hoặc nhiễu cắt từ khoảng lặng của chính L2-ARCTIC và EpaDB.

| Điều kiện | Nền thay thế | Trả lời |
|---|---|---|
| B0 | zero | cận cực đoan: xóa sạch nền |
| B1 | khoảng lặng thật của corpus kia (`L2-ARCTIC ↔ EpaDB`), giữ mức gốc | đổi "dấu vết corpus/kênh thu" |
| B2 | khoảng lặng thật của người nói khác cùng corpus, giữ mức gốc | đổi "dấu vết phòng thu", đầu vào gần phân phối nhất |
| B3 | cùng donor như B1, chỉnh về SNR 20 dB và 10 dB | quan hệ liều – đáp ứng |
| B-frozen | B3 ở 10 dB, với `norm_stats` của bản gốc | tách đường chuẩn hóa P1 |

Donor chọn ngẫu nhiên với seed 42 và khác người nói với câu đích. B2 là phép thử **công bằng nhất**: nếu nền tự nhiên của người khác đã đủ làm đổi quyết định, không thể đổ lỗi cho nhiễu nhân tạo. Pink noise ở vùng `silence` chỉ được chạy ở tầng A (span occlusion). Danh sách điều kiện thực chạy phải ghi trong JSON; điều kiện không chạy phải nêu là không chạy.

### 5.5 Thứ tự kiểm tra trước khi đọc kết quả

1. Parity: trunk khớp đặc trưng cache; `torch_log_margin` khớp `score_segment` trong 1e-5; điểm gốc khớp `phones.csv` đã công bố.
2. Sai số completeness của IG được ghi cho từng ca.
3. Adebayo: attribution phải thay đổi khi trọng số bị phá.
4. Attribution phải tốt hơn `random_ranking`.
5. Chỉ sau bốn bước trên mới diễn giải mass, leakage và hình vẽ.

### 5.6 Hướng dẫn quyết định, chốt trước khi xem kết quả

Các ngưỡng dưới đây là **quy ước của nhóm, đặt trước khi có kết quả audit**. Chúng không lấy từ bài báo nào và không phải chuẩn của ngành. Không được chỉnh sau khi xem số; nếu buộc phải đổi, ghi rõ là phân tích hậu nghiệm. "CI" là khoảng tin cậy 95% ở mục 4.7. Áp dụng riêng cho từng hệ và từng corpus.

**Cổng hợp lệ của attribution** (áp dụng cho E3 và E4):

- G1: Spearman trên `|a|` sau bước hoán vị cuối < 0,5.
- G2: `comprehensiveness_pred` trừ random, bắt cặp, có cận dưới CI > 0.

Không qua cổng thì E3 và E4 bị bỏ, kết luận chỉ dựa trên E1, E2 và E5.

| Mã | Chỉ số | Ủng hộ "dựa vào âm đích" | Ủng hộ "rò rỉ từ nền" |
|---|---|---|---|
| E1 | Flip Rate tại OP2, điều kiện B2 | cận trên CI < 2% | cận dưới CI > 5% |
| E2 | Mean `abs(Δp)`_bg, điều kiện B2 | cận trên CI < 0,02 | cận dưới CI > 0,05 |
| E3 | `Lift_S` (±40 ms) | cận dưới CI > 2 | cận trên CI < 1,2 |
| E4 | `Lift_sil` | cận trên CI < 0,5 | cận dưới CI > 1 |
| E5 | tỉ lệ ca có `R_TC > 1` (logit) | cận dưới CI > 0,5 | chỉ tính khi `abs(Δ_silence)` cũng lớn hơn `abs(Δ_target)` ở đa số ca |

**Cách gộp:**

- **"Dựa vào đoạn âm đích":** E1 và E2 đều đạt cột 3, ít nhất một trong E3 và E5 đạt cột 3, và không chỉ số nào rơi vào cột 4.
- **"Rò rỉ từ nền":** E1 hoặc E2 đạt cột 4, cùng chiều ở ít nhất hai điều kiện nền trong đó có B2. Attribution (E4) chỉ củng cố, không đủ để tự kết luận.
- **"Dựa vào ngữ cảnh lời nói":** nền đạt cột 3 ở E1 và E2, nhưng `abs(Δ_other_speech)` lớn hơn `abs(Δ_target)` ở đa số ca. Đây **không** phải shortcut tiếng ồn (xem mục 6, điểm 2).
- **"Chưa kết luận":** mọi trường hợp còn lại, gồm CI cắt ngang ngưỡng, hai baseline trái chiều, hoặc cỡ mẫu quá nhỏ.

**Các quy tắc đi kèm:**

- Chỉ B0 hoặc B3 ở SNR thấp gây flip, còn B2 thì không: kết luận là "nhạy với nhiễu mạnh hoặc nhân tạo", không phải "đang dùng shortcut trên dữ liệu này".
- `Δ_frozen` nhỏ hơn hẳn `Δ_free`: phần lớn độ nhạy gắn với chuẩn hóa toàn câu. Đây là lỗi có thể sửa ở tiền xử lý.
- Riêng `/s/`, nếu dải 4–8 kHz trong đoạn đích là vùng có `|Δ|` lớn nhất, đó là bằng chứng hợp với âm học của âm xát. Nếu dải dưới 1 kHz ngoài đoạn đích lớn nhất, đó là dấu hiệu nghi ngờ, cần E1 xác nhận.
- Với `/s/` trên EpaDB không đưa ra kết luận định lượng; chỉ mô tả từng ca.

---

## 6. Các mối đe dọa tới tính hợp lệ

1. **Tín hiệu bị che nằm ngoài phân phối.** Điểm số đổi có thể do đầu vào lạ, không phải do mất thông tin. Giảm nhẹ bằng crossfade, hai baseline, đối chứng random và điều kiện B2; không loại bỏ hoàn toàn được.
2. **Dùng ngữ cảnh có thể là chính đáng.** Do đồng cấu âm, thông tin về `/s/` nằm cả ở đoạn chuyển tiếp của nguyên âm kề. Tác động từ `near100` tự nó không phải bằng chứng shortcut, nhất là khi vùng đó không chứa khoảng lặng. Chỉ tác động từ khoảng lặng mới gần với định nghĩa "nhìn vào nền".
3. **Sai số alignment của M2.** Khoảng gán là im lặng có thể chứa đuôi âm xát, hơi thở hoặc âm chèn; đổi nền khi đó xóa cả lời nói. Ngược lại, đoạn `/s/` có thể chứa khoảng lặng. Phiên bản ±40 ms và việc tách `/s/` kề khoảng lặng chỉ giảm nhẹ vấn đề này.
4. **Bản thu L2-ARCTIC sạch.** Shortcut dựa trên tiếng ồn tự nhiên có thể không lộ ra, vì dữ liệu không có đủ biến thiên về nền. "Không thấy rò rỉ" ở đây không đảm bảo cho bản thu bằng điện thoại trong lớp học.
5. **Perturbation không kiểm tra tương quan giữa nhiễu và nhãn.** Nó cho biết mô hình có **nhạy** với nền không, chứ không cho biết nền có **tương quan với nhãn** trong dữ liệu huấn luyện không. Muốn khẳng định shortcut learning theo nghĩa đầy đủ cần thêm phép thử khác, ví dụ dự đoán nhãn chỉ từ khoảng lặng, hoặc huấn luyện trên dữ liệu có nhiễu cố ý gắn với nhãn. Phép thử thứ nhất được bổ sung ở mục 7.
6. **Rất ít lỗi `/s/` trên EpaDB.** Chỉ 4 lỗi trong tập test, nên mọi tỉ lệ trên nhóm này có khoảng tin cậy quá rộng để dùng.
7. **Một seed.** Chỉ dùng seed 42. Bất định do huấn luyện lại head không được đo; khoảng tin cậy chỉ phản ánh việc lấy mẫu câu.
8. **Độ phân giải của IG.** Mỗi khung CNN có receptive field 25 ms và bước 20 ms, nên attribution ở khung sát biên chứa tín hiệu ngoài đoạn. IG cũng bắt đầu sau chuẩn hóa nên không thấy đường P1. Không diễn giải IG ở mức mịn hơn khoảng một khung.
9. **Phụ thuộc baseline và đường tích phân của IG.** Các điểm trung gian `z' + α(z − z')` không tương ứng với âm thanh thật nào.
10. **Tập người nói hẹp.** L2-ARCTIC ở đây chỉ gồm 4 người nói tiếng Việt. `7c19bf8` trên EpaDB còn là chuyển miền: head học trên người nói tiếng Việt, chấm người nói thuộc EpaDB. Khác biệt giữa hai corpus vì vậy trộn cả độ nhạy với nền lẫn lệch miền.
11. **Thang `p_error` của hai hệ khác nhau.** Xem mục 3.2; không xếp hạng hai hệ chỉ bằng `|Δp|`.
12. **Nhiều phép so sánh.** Hai hệ, hai corpus, nhiều chỉ số và điều kiện làm tăng khả năng gặp khác biệt ngẫu nhiên. Vì vậy E1 tại OP2 với điều kiện B2 được chỉ định trước là phép thử chính; các phép còn lại là phụ.

---

## 7. Bổ sung: đoán nhãn chỉ từ khoảng lặng (chốt trước khi chạy)

Phép này lấp lỗ hổng ở mục 6, điểm 5. Câu hỏi: **trong dữ liệu, khoảng lặng có mang thông tin về nhãn đúng/sai không?** Nếu không, model không có shortcut nào từ khoảng lặng để học. Nếu có, dữ liệu *cho phép* shortcut, nhưng riêng phép này không chứng minh hai hệ đang dùng nó.

**Đầu vào.** Cắt các đoạn `sil`/`sp`, bỏ 30 ms ở mỗi mép, bỏ khung 20 ms có năng lượng cao hơn mức (trung vị năng lượng lời nói − 15 dB), nối lại, rồi mới đưa vào XLS-R. Không dùng đặc trưng tầng 18 của cả câu, vì khung khoảng lặng ở đó đã trộn lời nói. Câu còn dưới 100 ms được gán giá trị trung bình của tập train.

| Nhóm đặc trưng (mỗi câu một vector) | Nội dung |
|---|---|
| `acoustic` (chính) | mức dBFS, mean/std log-mel 40 dải, và mean tầng 18 của XLS-R trên riêng khoảng lặng |
| `duration` (chính) | tổng, đầu câu, cuối câu, dài nhất ở giữa câu, số khoảng ở giữa câu |
| `both` | gộp hai nhóm |
| `acoustic_raw` | như `acoustic` nhưng không gọt mép, không lọc năng lượng |
| `speech` (đối chứng dương) | mean tầng 18 trên các khung lời nói của cả câu |

**Bộ đoán.** Hồi quy logistic có phạt L2, đơn vị là âm vị, mức phạt chọn bằng cross-validation theo người nói trong tập train. Đặc trưng được trừ trung bình theo người nói (không dùng nhãn) và mỗi người có một hệ số chặn riêng, để khác biệt giữa người nói không lấn át tín hiệu trong từng người. L2-ARCTIC: train 3 người, test người còn lại, lặp 4 lần. EpaDB: train tập dev (10 người), test tập test (10 người khác).

**Chỉ số chính:** AUC trong từng người nói, lấy trung bình trên các người nói. Cách này loại việc nhận ra người nói rồi đoán theo tỉ lệ lỗi của họ. Ngẫu nhiên là 0,5. Vì mỗi câu chỉ có một điểm, AUC bị chặn trên; báo cáo kèm mức trần khi biết trước tỉ lệ lỗi thật của từng câu.

**Chỉ số phụ:** mức tăng AUC khi thêm khoảng lặng vào bộ đoán đã biết âm vị chuẩn.

**Kiểm định.** Hoán vị vector khoảng lặng giữa các câu của cùng người nói, ở cả train và test, rồi huấn luyện lại (200 lần). Khoảng tin cậy 95% từ bootstrap theo câu. Bốn phép thử chính (2 nhóm × 2 bộ) được hiệu chỉnh Holm. Seed 42.

**Quy tắc kết luận**, là quy ước của nhóm, cho từng nhóm đặc trưng và từng bộ:

- **Có tín hiệu:** p Holm < 0,05 và AUC ≥ 0,55.
- **Tín hiệu yếu:** p Holm < 0,05 nhưng AUC < 0,55.
- **Không đáng kể:** p Holm ≥ 0,05 và cận trên CI < 0,55.
- **Chưa kết luận:** còn lại.

Nếu đối chứng dương `speech` cũng không vượt ngẫu nhiên thì phép thử không đủ nhạy, và kết quả âm không được dùng làm bằng chứng. Tín hiệu từ `duration` có thể phản ánh độ trôi chảy của người nói, nên không tự động là lỗi thu âm hay tiếng ồn.

---

## 8. Phụ lục v2 cho Paper 2 (chốt trước khi chạy)

Viết và commit ngày 2026-12-25, trước mọi phép đo v2. Chỉ suy luận, không huấn luyện, không dùng dữ liệu HANU. Seed 42 cho mọi phép ngẫu nhiên. Các mục không nhắc lại ở đây giữ như mục 3–5.

### 8.1 Đính chính v1

`other_speech` ở mục 4.4 là **mọi** lời nói ngoài âm đích, gồm cả hai âm liền kề. Báo cáo v1 lại ghi nhãn "lời nói cách âm đích trên 100 ms". Nhãn đó sai, nên v1 **chưa** chứng minh được sự phụ thuộc vào lời nói ở xa. Từ v2, phần ngoài âm đích được chia thành ba vùng rời nhau: `near_speech` (lời nói cách biên âm đích ≤ 100 ms), `far_speech` (> 100 ms) và `silence`.

### 8.2 Mô hình và trọng số có trên máy

| Hệ | Encoder | Trọng số | Ngưỡng OP2 |
|---|---|---|---|
| `DirectMDHead` | XLS-R 300M đóng băng, tầng 18 | chỉ seed 42 | ngưỡng OOF đã công bố |
| `7c19bf8` | như trên | seed 42, 52, 62 | artifact M4 của từng seed |
| `Zero-VN` | fine-tune toàn bộ, 24 tầng, nhiệt độ T = 1,5 | seed 42 epoch 12, khớp SHA-256 đã ghim | L2-ARCTIC: `zero_vn__vn_loso`; EpaDB: `external/zero_vn` |

- **DirectMDHead seed 52 và 62 không có trọng số.** Lần chạy gốc chỉ lưu điểm từng âm. Dựng lại nghĩa là huấn luyện, trái ràng buộc của v2, nên phần nhiễu của hai seed này ghi `SKIPPED_NO_LOCAL_CKPT`. Thay vào đó báo cáo: (a) recall, FRR và mức bất đồng quyết định giữa ba seed trên âm thanh sạch, từ các dòng đã công bố; (b) đủ ba seed của `7c19bf8` dưới đổi nền và nhiễu.
- **So Zero-VN với 7c19bf8 không tách riêng được tác dụng của fine-tune:** hai hệ còn khác trọng số khởi tạo (xlsr-53-espeak so với xls-r-300m), số tầng, dữ liệu huấn luyện và nhiệt độ. Kết luận chỉ được viết là "hệ fine-tune này khác hệ đóng băng này".

### 8.3 Nhiễu cộng chồng lên lời nói

- **Pink:** phổ 1/f, sinh từ nhiễu trắng, seed = SHA-256 của (42, mã câu).
- **Babble:** tổng 4 câu của **4 người nói khác nhau**, khác người nói đích và khác câu đích. Mỗi câu được cắt lặng hai đầu, chuẩn hóa RMS, lặp cho đủ dài từ một điểm bắt đầu ngẫu nhiên. L2-ARCTIC lấy từ các câu của cả 24 người trong corpus, vì tập VN chỉ còn 3 người khác; loại luôn câu cùng nội dung ARCTIC. EpaDB lấy từ 50 người của corpus.
- **SNR** 20, 15, 10 dB, tính bằng RMS của các mẫu nằm trong đoạn âm vị (không tính `sil`/`sp`), cho cả tiếng nói và nhiễu.
- **Phạm vi:** `full` ở cả ba mức. Ở 10 dB thêm `speech_only` và `silence_only`: cùng nhiễu, cùng độ khuếch đại, chỉ khác chỗ được cộng.
- Ranh giới âm vị giữ nguyên như trên âm thanh sạch. Vì vậy phép đo **không** gồm lỗi alignment do nhiễu và là cận dưới của suy giảm khi triển khai.

**Chỉ số**, trên mọi âm có nhãn, CI 95% từ bootstrap theo câu phân tầng theo người nói (B = 1000):

- `Flip Rate`.
- `Alert Disappearance`: tỉ lệ thôi bị báo lỗi, trong các âm bị báo lỗi khi sạch.
- `New False Alert`: tỉ lệ bị báo lỗi mới, trong các âm nhãn đúng và không bị báo lỗi khi sạch.
- Thay đổi ROC-AUC, PR-AUC, recall OP2, FRR OP2.

**Quy tắc** cho từng hệ, bộ, loại nhiễu, mức SNR:

- **Bền:** cận dưới ΔROC-AUC > −0,02, CI của Δrecall nằm trọn trong ±5 điểm %, và cận trên ΔFRR < +2,5 điểm %.
- **Dễ hỏng:** cận trên ΔROC-AUC < −0,02, hoặc CI Δrecall nằm trọn ngoài ±5 điểm %, hoặc cận dưới ΔFRR > +2,5 điểm %.
- **Chưa kết luận:** còn lại.

Che lấp âm vị là nguồn chính của suy giảm nếu Flip Rate của `speech_only` trừ `silence_only` (bắt cặp) có CI > 0; ngược lại nếu CI < 0.

### 8.4 Phân tầng Correct / Substitution / Deletion

Nhãn lấy từ chú thích gốc. Đổi nền, nhiễu và phân tích sâu đều báo cáo theo ba nhóm. Với nhóm C, "phát hiện" là báo nhầm. Với D không có âm nào được phát ra, và đoạn M2 thường rất ngắn (trung vị 40 ms), nên "âm đích" ở đó chỉ là chỗ alignment đặt âm.

### 8.5 Mẫu sâu n = 200 mỗi bộ

- Chọn theo **nhãn và nhóm âm**, không nhìn quyết định của model nào. Ba nhãn C/S/D chia đều (67/67/66). Trong mỗi nhãn chia đều cho `/s/`, `/θ, ð/`, `/t, d, k/` cuối từ, và âm khác; nhóm nào thiếu thì phần dư chuyển sang nhóm còn lại. Tối đa 3 âm mỗi câu. Bỏ âm không có tâm khung nào trong đoạn.
- EpaDB chỉ có 4 lỗi `/s/`, 75 lỗi D: không kết luận riêng cho `/s/` ở EpaDB.
- **Attribution chính:** IG, baseline im lặng, trên khung CNN, như v1. Comprehensiveness (trừ xếp hạng ngẫu nhiên) và Sufficiency trên cả 200 ca.
- **Che vùng:** pink noise −40 dBFS lên `target`, `near_speech`, `far_speech`, `silence`, `outside`. `R_TC` = `|Δlogit|` của `target` chia cho của `outside`, **luôn trên thang logit**, tóm tắt bằng trung vị.
- **Dưới babble 10 dB:** đo lại Mass_in (±40 ms) và Pointing bằng occlusion cửa sổ 40 ms, bước 40 ms, so bắt cặp với cùng phép occlusion trên âm thanh sạch. Dùng occlusion thay IG ở đây vì chi phí.

### 8.6 Adebayo: khởi tạo lại lũy tiến

- n = 30 mỗi bộ: 10 ca mỗi nhãn, rút ngẫu nhiên từ mẫu sâu.
- Khởi tạo lại bằng phân phối mặc định của từng lớp (`reset_parameters`), **không** hoán vị trọng số, từ đầu ra trở xuống, giữ nguyên các lớp đã khởi tạo lại trước đó:
  - `DirectMDHead`: linear cuối → phần còn lại của head → tầng encoder 18 → tầng 17–15.
  - `7c19bf8`: linear CTC → tầng 18 → tầng 17–15.
  - `Zero-VN`: linear CTC → tầng 24 → tầng 23–21.
- Báo cáo Spearman ρ giữa `|attribution|` gốc và sau khởi tạo lại, cho IG và occlusion (bước 40 ms), kèm Δρ = 1 − |ρ|. Đạt nếu trung bình |ρ| của IG ở bước cuối < 0,5 (cổng G1 cũ).
- Bước chỉ khởi tạo lại head được dự đoán là **chưa** đủ làm |ρ| giảm mạnh, vì phần lớn cấu trúc bản đồ do encoder và chỗ gộp khung quyết định. Kết quả đó được báo cáo như vậy, không coi là lỗi.

### 8.7 `/s/` theo dải tần, L2-ARCTIC

- Mọi lỗi `/s/` có nhãn: 82 S, 73 D; đối chứng 30 `/s/` đúng, rút ngẫu nhiên.
- Thay một dải (0–1, 1–2, 2–4, 4–8 kHz) **bên trong đoạn âm đích** bằng pink noise −40 dBFS. STFT 256 mẫu, bước 64. `Δlogit` = gốc − đã che; dương nghĩa là dải đó đẩy điểm về phía "sai".
- S chia tiếp theo âm thực tế: hữu thanh (Z, ZH, D, R, N) và vô thanh (SH, T, K, CH).
- **H3a:** `Δlogit` dải 0–1 kHz ở (S hữu thanh ∪ D) lớn hơn ở S vô thanh. **H3b:** ở S vô thanh, dải 4–8 kHz lớn hơn dải 0–1 kHz. Mỗi giả thuyết được ủng hộ nếu CI 95% của hiệu > 0, bị bác nếu CI < 0, còn lại là chưa kết luận. Xét riêng từng hệ, không hiệu chỉnh đa so sánh.

### 8.8 Zero-VN so với 7c19bf8

Bắt cặp trên cùng 200 âm: log R_TC, tỉ lệ `far_speech` mạnh hơn `target`, silence leakage; trên toàn bộ âm: alert disappearance và ΔROC-AUC. Chỉ nói "tăng" hoặc "giảm" khi CI của hiệu không chứa 0.

### 8.9 Kết luận chung v2

Giữ nguyên bảng E1–E5 và cách gộp ở mục 5.6, với E3–E5 tính trên mẫu mới và G1 theo mục 8.6. Riêng quy tắc "dựa vào ngữ cảnh lời nói" được báo cáo cho hai vùng: mọi lời nói ngoài âm đích (như v1) và riêng `far_speech`.

### 8.10 Tính tất định

- `torch.use_deterministic_algorithms(True, warn_only=False)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, FP32.
- Card đồ họa này đôi khi trả sai một hàng mà không báo lỗi (v1: 4 lần). Phép quần thể tính hai lần độc lập, không dùng cache, và chỉ nhận khi trùng từng bit; số lần phải tính lại được ghi trong JSON.
- **Đối chứng không sửa gì:** sóng gốc được tính thêm lần nữa ở hàng khác trong lô. Yêu cầu flip = 0 và max |Δp| < 1e-6.
- Phân tích sâu: phép che vùng, deletion/insertion và dải tần tính hai lần. Với occlusion, tính lại các cửa sổ có |Δ| lớn nhất. IG phải đạt completeness. Ngoài ra 20 ca ngẫu nhiên được tính lại toàn bộ.

### 8.11 Chi tiết bổ sung khi viết code (vẫn trước khi chạy)

- 5 trong 73 lỗi D của `/s/` có đoạn quá ngắn, không chứa tâm khung nào, nên hệ CTC không chấm. Mẫu mục 8.7 còn 68 D.
- `p_error` của Zero-VN dùng Platt khớp trên margin đã công bố ở L2-ARCTIC (không gồm người nói đang chấm; EpaDB dùng cả 4 người). Nó chỉ phục vụ Comprehensiveness, Sufficiency và E2, không ảnh hưởng quyết định hay AUC.
- Người nói góp giọng babble có thể nằm trong tập huấn luyện của Zero-VN. Giọng nền không được chấm nên không tạo rò rỉ nhãn.

### 8.12 Sửa một lỗi tính tất định trong lúc chạy

- Sau 302 câu của L2-ARCTIC (hai hệ tầng 18), đối chứng không sửa gì có 9 câu lệch, tối đa 0,0033 logit; không quyết định nào đổi. Chưa ai xem số liệu về nhiễu lúc phát hiện.
- Nguyên nhân: câu dài bị chia thành các lô không cùng cỡ (ví dụ 7 + 1 hàng), mà GPU làm tròn khác nhau khi cỡ lô khác nhau. Cả 9 câu bị chia không đều đều lệch; 293 câu còn lại lệch đúng 0.
- Cách sửa: mọi lô của một câu có cùng cỡ. 9 câu đó bị xóa khỏi kết quả và tính lại. Từ đây chương trình dừng ngay nếu bản không sửa gì không trùng từng bit với bản gốc.
- Ở lượt đối chiếu cuối (`recheck`), một lần GPU trả NaN cho một âm của EpaDB (`epadb_spkr83_74`, âm 0). Tính lại 4 lần trên mỗi hệ đều ra đúng giá trị đã lưu. Bước kiểm cũ chỉ tính lại các cửa sổ có tác động lớn nhất nên không bắt được NaN; nay mọi hàng phải hữu hạn, nếu không thì tính lại. Toàn bộ kết quả đã lưu không có giá trị rỗng nào, và lượt đối chiếu được chạy lại từ đầu.

## 9. Phụ lục v4: đối chứng sạch, hệ bên ngoài, cách khắc phục (chốt trước khi chạy)

Viết ngày 2026-12-26, **sau** khi đã biết kết quả v2, để trả lời các phản biện về v2. Vì vậy đây là phép kiểm tra tiếp theo, không phải một phần của kế hoạch v2. Giao thức được commit trước mọi phép đo và mọi lần huấn luyện của v4. Phụ lục v3 (che cùng độ dài, thêm seed) nằm ở một thư mục khác và chạy riêng. Chỉ dùng L2-ARCTIC, EpaDB và phần Buckeye đã có trong gói huấn luyện của Zero-VN; không dùng HANU.

### 9.1 Y1 và Y2: thang ba bậc trên cùng một encoder

Cả ba hệ dùng `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, đủ 24 tầng, đầu CTC 40 lớp khởi tạo từ cùng các hàng IPA, cùng cách tính margin, cùng nhiệt độ T = 1.

| Bậc | Encoder | Đầu CTC | Seed |
|---|---|---|---|
| `public` | bản công khai, nguyên trạng | bản công khai, gộp hàng IPA về 39 âm CMU | không có |
| `headonly` | bản công khai, **đóng băng** | huấn luyện | 42, 52, 62 |
| `fullft` (Zero-VN) | **huấn luyện** (trừ CNN) | huấn luyện | 42, 52, 62 |

- `headonly` chạy đúng trình huấn luyện của Zero-VN (`raw_training.train`) với `trainable_top_layers = 0`. Dữ liệu, danh sách tập, seed, số epoch, tốc độ học của đầu, SpecAugment, cỡ lô đều giữ nguyên. Chọn epoch theo PER trên tập dev.
- Khác biệt còn lại: Zero-VN dùng epoch đã công bố, được chọn trong 5 epoch có PER dev tốt nhất. GPU huấn luyện cũng khác.
- `public` là trọng số do nhóm khác huấn luyện, chưa học dữ liệu phát âm sai nào của ta. Nó là hệ bên ngoài của bài; chỉ cách tính điểm là của ta.
- **H-C1:** `fullft` mất ROC-AUC nhiều hơn `headonly` ở babble 10 dB. **H-C2:** tỉ lệ ca lời nói xa mạnh hơn âm đích ở `fullft` cao hơn `headonly`.
- Mỗi giả thuyết được **ủng hộ** nếu CI 95% của hiệu (trung bình 3 seed, bootstrap theo câu, bắt cặp) nằm hẳn về phía dự đoán trên **cả hai** bộ; **bị bác** nếu nằm hẳn về phía ngược lại trên cả hai bộ; còn lại là **chưa rõ**. Báo kèm khoảng t theo người nói.

### 9.2 Y3: cách khắc phục cho `DirectMDHead`

Chỉ huấn luyện lại phần đầu (0,54 triệu tham số) trên encoder đóng băng, cùng fold, cùng seed 42/52/62, cùng siêu tham số.

| Nhánh | Dữ liệu huấn luyện |
|---|---|
| `clean1` | bản gốc; phải trùng điểm đã công bố |
| `clean3` | bản gốc lặp 3 lần: đối chứng cho số bước huấn luyện |
| `pink` | gốc + 2 bản nhiễu hồng |
| `babble` | gốc + 2 bản babble |
| `multi` | gốc + 1 bản nhiễu hồng + 1 bản babble |

- SNR của mỗi bản nhiễu rút đều trong 5–20 dB. Giọng babble khi huấn luyện lấy từ **bộ dữ liệu kia** (EpaDB cho fold L2-ARCTIC và ngược lại), nên không giọng nào trùng với babble lúc kiểm tra.
- **H-M1:** ở babble 10 dB, ROC-AUC của `multi` cao hơn `clean3`. **H-M2:** trên âm thanh sạch, `multi` không kém `clean3` quá 0,01 (cận dưới CI > −0,01). **H-M3:** lợi ích chuyển được sang loại nhiễu chưa gặp: `pink` cao hơn `clean3` ở babble 10 dB **và** `babble` cao hơn `clean3` ở nhiễu hồng 10 dB. Quy tắc cả hai bộ như 9.1.

### 9.3 Ngưỡng chung

Mọi hệ v4 dùng một luật: ngưỡng là phân vị 95% của điểm âm đúng, trên âm thanh sạch, của **những người nói khác** trong cùng bộ kiểm tra (FRR mục tiêu 5%). Không dùng quy tắc giải mã của M4. Vì vậy tỉ lệ đảo ở v4 không so trực tiếp được với v2. AUC không phụ thuộc ngưỡng và là chỉ số chính.

### 9.4 Y4a: thay vì che bằng nhiễu, thay bằng lời nói thật

Che bằng nhiễu tạo ra âm thanh lạ, nên v2 có thể đo phản ứng với sự lạ. Trên đúng 200 âm mỗi bộ của v2, mỗi vùng được che bằng hai cách:

- `pink`: như v2.
- `natural`: lời nói đã bỏ khoảng lặng của **cùng người nói**, từ câu khác có nội dung khác, cùng mức RMS; 4 lượt rút, lấy trung bình |Δlogit|.

Vùng: `target`; `far_speech`; `outside`; và 4 cửa sổ ngẫu nhiên trong lời nói xa, **dài bằng âm đích** (`matched`). Báo cáo tỉ lệ `far_speech` mạnh hơn `target`, `R_TC`, và tỉ lệ cửa sổ `matched` mạnh hơn `target` (0,5 = âm đích không quan trọng hơn một đoạn xa cùng độ dài).

- **H-N1:** tỉ lệ `matched` mạnh hơn `target` dưới 0,5 với mọi hệ, cả hai cách che, cả hai bộ. **H-N2:** H-C2 giữ nguyên chiều với `natural`.

### 9.5 Y4b: chỉnh sửa cài sẵn, biết trước vị trí

Combei và cộng sự (arXiv:2611.32593) cho thấy điểm faithfulness gần tuyệt đối vẫn có thể đi cùng định vị ngang mức ngẫu nhiên, và khuyên dùng chỉnh sửa có đáp án biết trước. Mẫu: 150 âm nhãn đúng mỗi bộ, tối đa 1 âm mỗi câu, rút seed 42. Mỗi âm có các bản sửa, mỗi loại 2 lượt:

- `same@target`: thay âm đích bằng một lần đọc đúng khác của **cùng âm vị**, cùng người nói (đo tác hại của việc cắt ghép).
- `diff@target`: thay bằng **âm vị khác** cùng loại nguyên âm/phụ âm, cùng người nói (một lỗi phát âm nhân tạo).
- `diff@far`: đặt đúng đoạn ghép đó vào một âm khác cách âm đích trên 100 ms.

Đoạn ghép có độ dài gốc bằng 0,8–1,25 lần chỗ thay, được nội suy cho vừa, chuyển tiếp 5 ms.

- **H-P1:** `diff@target` nâng điểm lỗi nhiều hơn `same@target`; báo ROC-AUC giữa hai loại. **H-P2:** |Δlogit| của `diff@far` nhỏ hơn của `diff@target`.
- **Định vị:** 40 âm đầu mỗi bộ, seed 42 của mỗi hệ. Với mỗi bản sửa, lấy |attribution của bản sửa − của bản gốc| theo khung và tính ROC-AUC so với vùng đã sửa (0,5 = ngẫu nhiên), cho IG và occlusion. Báo riêng `diff@target` và `diff@far`; với `diff@far`, chỉ xét các bản làm điểm đổi ít nhất 0,5 logit, vì nếu điểm không đổi thì không có gì để định vị. **H-P3:** AUC định vị > 0,5 ở cả hai vị trí.

### 9.6 Kiểm soát

Mỗi điểm được tính hai lần từ sóng âm và chỉ nhận khi trùng từng bit, như v2. `clean1` phải trùng điểm đã công bố (lệch < 0,05 logit). Không hiệu chỉnh đa so sánh; mọi giả thuyết ở trên đều được báo cáo, kể cả khi bị bác.
