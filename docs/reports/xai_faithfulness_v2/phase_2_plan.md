# Phase 2: kế hoạch kiểm chứng bằng chứng âm học, không dùng người nghe

Trạng thái: **đã chạy ngày 2026-12-27**; xem mục 8–10 và [báo cáo](phase_2_report.md). Mục 1–7 giữ nguyên như khi viết, lúc chưa có code hay âm thanh nào. Khi đó quy định: chỉ được bắt đầu chạy khi Phase 1 qua cổng nghiệm thu; các ngưỡng dưới đây phải chốt và commit trước lần chạy đầu.

Câu hỏi: khi thay **đúng** đặc tính âm học của âm đích, điểm của hai hệ có đổi đúng chiều không, và đổi nhiều hơn khi chỉ thay bằng một bản khác của cùng âm đó không?

## 1. Quyết định: thay người nghe bằng giám khảo tự động

Người dùng chọn không dùng người nghe. Bộ prompt cho phép, với điều kiện ghi rõ là việc kiểm chứng bằng người **chưa hoàn tất**. Do đó:

- Không tạo "người nghe giả" hay điểm nghe giả. Mọi điểm đều do phần mềm đo và được gọi đúng tên.
- Mẫu đạt được gọi là **"đạt kiểm tự động"**, không gọi là "tự nhiên" hay "hợp lệ về ngữ âm".
- Giám khảo chỉ được dùng sau khi tự nó khớp với **nhãn người có sẵn** của L2-ARCTIC và EpaDB (mục 4). Đây là phần thay cho người nghe: con người vẫn là chuẩn, nhưng qua nhãn đã có.

### Căn cứ từ tài liệu

| Bài | Điều dùng ở đây |
|---|---|
| Hvilshøj và cộng sự 2021 [1] | Nhiều thước đo counterfactual cho điểm cao cả với thay đổi nhỏ kiểu đối kháng. Bài đề xuất chấm bằng model khác (Oracle score). Dùng: giám khảo phải độc lập với hệ được giải thích, và phải có mẫu xấu cố ý |
| Wu, Bell, Rajan 2023 [2] | Dùng nhãn âm vị của chuyên gia trên TIMIT làm chuẩn để chấm lời giải thích, không cần nghe lại. Dùng: lấy nhãn người có sẵn làm mốc |
| Pastor và cộng sự 2023 [3] | Trả lời câu hỏi "nếu sửa âm thanh thế này thì sao" bằng cách sửa trực tiếp tín hiệu |
| Shen và cộng sự 2025 [4] | Attribution thông thường nhìn chung không đáng tin trên tiếng nói; ngoại lệ là can thiệp theo ranh giới từ, trên tác vụ dựa vào từ. Dùng: can thiệp theo ranh giới âm. Việc này có hơn không là giả thuyết, không phải điều bài đã chứng minh |
| El Kheir và cộng sự 2022 [5] | Trộn mềm trong vùng âm cho dữ liệu tăng cường tốt hơn cắt dán. Đánh giá bằng hiệu năng hệ phát hiện, không phải bằng độ tự nhiên |
| Negroni và cộng sự 2024 [6] | Chỉ nhìn vết ghép nối đã phát hiện được tiếng giả với EER 6,16% (PartialSpoof) và 7,36% (HAD). Dùng: mọi so sánh chính đều giữa hai bản **cùng bị ghép** |
| Inceoglu và cộng sự 2022 [7] | Theo phần tóm tắt tìm được, mức khớp giữa ASR và người nghe tùy người nói. Dùng: kiểm giám khảo theo từng người nói, không chỉ gộp chung |
| Cooper và cộng sự 2021 [8]; Huang và cộng sự 2024 [9] | Bộ dự đoán MOS thường kém khi sang bài nghe khác. Dùng: MOS tự động chỉ để mô tả, **không** làm điều kiện đạt |

## 2. Dữ liệu đã kiểm kê

Đếm trên tập test của hai hệ bằng `scripts/xai_v2/phase2_inventory.py`; số nằm trong `results/xai_faithfulness_v2/phase_2/inventory.json`. "Nguồn" là âm **đúng**, cùng người nói, khác câu, độ dài chênh không quá 1,5 lần.

| | EpaDB (10 người) | L2-ARCTIC tiếng Việt (4 người) |
|---|---|---|
| Âm đúng / thay âm / mất âm | 4.719 / 904 / 75 | 15.217 / 3.341 / 1.564 |
| Âm bị thay có ≥ 3 nguồn của âm chuẩn | 516 | 3.137 |
| Âm bị thay có ≥ 3 nguồn của âm thực đọc | 639 | 3.230 |
| Câu chưa bị v1 hay branch tham chiếu dùng | 185 | 420 |
| Nhánh A (đúng → sai): câu mỗi người | 6–31 | 97–115 |
| Nhánh B (sai → đúng): câu mỗi người | 4–20 | 94–110 |

- Nhãn âm thực đọc do người chú giải của từng bộ dữ liệu ghi. Nhãn này không suy từ căn chỉnh M2.
- **Âm xát là điểm yếu của EpaDB:** chỉ 45 trên 211 âm xát bị thay có ≥ 3 nguồn đúng, vì phần lớn lỗi là /z/ → /s/ và người nói hiếm khi đọc đúng /z/. Sau khi lọc chỉ còn 19 ca cho nhánh B, nên không phân tích riêng âm xát ở nhánh này trên EpaDB.
- **Mất âm:** không có âm thật trong khoảng đích, nên không thay thế. Chỉ báo số đếm và lý do.
- **Thêm âm, méo âm:** tập phone của hai hệ không có nhãn này. Ghi "không đánh giá được".
- L2-ARCTIC dùng giấy phép CC BY-NC 4.0. EpaDB: trang CONICET ghi CC BY-NC-SA 2.5 AR, còn GitHub chỉ ghi miễn phí cho nghiên cứu. **Không công bố âm thanh đã ghép** trước khi làm rõ.

## 3. Can thiệp

**Nguồn âm:** cùng người nói, âm đúng, khác câu; chọn 3 nguồn gần nhất về độ dài và mức âm lượng bằng quy tắc cố định. Khác người nói chỉ dùng ở phân tích phụ, tách riêng.

**Ghép:** chỉnh độ dài nguồn cho đúng số mẫu của đích, giới hạn 0,67–1,5 lần; khớp RMS; nối mềm 5 ms **bên trong** khoảng đích. Mẫu ngoài khoảng đích phải giữ nguyên từng bit, nên timeline và căn chỉnh không đổi. Bỏ âm ngắn hơn 40 ms.

| Bản | Âm đúng p (nhánh A) | Âm bị đọc thành q (nhánh B) |
|---|---|---|
| Gốc | p | q |
| **Cùng âm** | p khác của cùng người | q khác của cùng người |
| **Đổi âm** | q: lỗi hay gặp nhất của p trong bộ đó | p đúng của cùng người |
| Tự ghép | chính nó, qua cùng quy trình | chính nó |
| Mẫu xấu cố ý | nhiễu cùng mức; âm khác hẳn nhóm; cắt dán không nối mềm | như trái |

**Bảng 2×2 đích × ngữ cảnh (Task 4):** âm đích gốc/đổi × ngữ cảnh gốc/sửa. Ngữ cảnh sửa bằng cách thay khoảng lặng, như biến đổi V2 của Phase 1. Chỉ mô tả; phân tích tương tác thuộc Phase 3.

**Che theo thời gian – tần số (Task 1):** cửa sổ Hann 25 ms, bước 5 ms, `n_fft` 512, biên mềm. Lưới căn theo âm đích, thêm vùng gần (≤ 100 ms) và xa. Dải tần theo nhóm âm:

| Nhóm | Đặc tính đo | Nguồn |
|---|---|---|
| Âm xát | đỉnh phổ, moment phổ, độ dài, biên độ | Jongman và cộng sự 2000 [10] |
| Nguyên âm | F1–F3, độ dài | Hillenbrand và cộng sự 1995 [11] |
| Âm tắc | khoảng đóng, tiếng bật, VOT | Lisker và Abramson 1964 [12] |
| Mũi, lỏng | chỉ năng lượng và độ dài | không dùng anti-formant: chưa có cách ước lượng đủ tin |

Formant đo bằng Praat qua Parselmouth [13]. Bộ theo dõi formant có thể sai, nên kết quả chỉ giữ khi hai cài đặt trần tần số cho F1, F2 lệch dưới 10%. Dải tần cụ thể lấy từ **âm đúng của người nói dev**, không lấy từ sách và không lấy từ tập test.

## 4. Giám khảo tự động

**Hai bộ nhận dạng âm, độc lập với XLS-R và với nhau:**
- J1: `facebook/wav2vec2-lv-60-espeak-cv-ft` [14]. Trọng số khác XLS-R nhưng **cùng họ kiến trúc**, nên có thể mắc cùng lỗi.
- J2: Allosaurus [15], không thuộc họ wav2vec 2.0. Phép kiểm độ nhạy sẽ chỉ dùng J2.

Giám khảo không phiên âm tự do mà trả lời một câu hẹp: *đoạn này giống p hay q hơn?*, bằng tỉ số log-likelihood trên khoảng đích. Ánh xạ sang 39 âm CMU phải viết ra và có test.

**J3, đo vật lý:** đặc tính của mục 3 phải nằm trong khoảng 5–95% của các âm cùng loại do cùng người nói đọc.

### Bài kiểm đầu vào của giám khảo

Chạy trên **âm tự nhiên chưa sửa**, từ người nói không thuộc tập test: EpaDB dev và các giọng khác của L2-ARCTIC. Đáp án là nhãn người.

| Điều kiện | Ngưỡng (quy ước tự đặt) | Không đạt thì |
|---|---|---|
| Độ chính xác cân bằng p / q, theo nhóm âm | cận dưới khoảng tin cậy ≥ 0,75 | loại nhóm âm đó khỏi kết quả chính |
| Trung vị theo từng người nói | ≥ 0,70 | nêu người nói đó; báo thêm kết quả khi bỏ họ |
| Mẫu xấu cố ý bị loại | ≥ 90% | dừng Phase 2, sửa giám khảo |
| Bản tự ghép được nhận | ≥ 80% | dừng, sửa quy trình ghép |

Nếu không nhóm âm nào đạt, kết luận là **BLOCKED: chưa có cách kiểm thay thế**, không hạ ngưỡng.

### Khi nào một bản ghép "đạt kiểm tự động"

Phải đủ cả bốn: (1) mẫu ngoài đích giữ nguyên, không clipping, năng lượng tại chỗ nối không vượt phân vị 95 của chỗ chuyển âm tự nhiên; (2) J1 và J2 cùng nhận ra âm dự kiến; (3) J3 đạt; (4) tỉ lệ kéo giãn trong giới hạn. Bản không đạt bị loại khỏi kết quả chính và được đếm theo lý do. **Giám khảo chạy xong và khóa kết quả trước khi chấm điểm bằng hai hệ MDD**, để không chọn mẫu theo điểm.

MOS tự động (UTMOS [16]) chỉ báo mô tả, so với bản tự ghép.

## 5. Giả thuyết chính

`f` là logit, cao hơn nghĩa là dễ bị coi là sai hơn. Mỗi giá trị là trung bình của các nguồn, rồi câu, rồi người nói.

| Mã | Đại lượng | Dự đoán |
|---|---|---|
| P1 | Nhánh A: f(đổi âm) − f(cùng âm) | > 0 |
| P2 | Nhánh B: f(cùng âm sai) − f(đổi sang âm đúng) | > 0 |
| P3 | Che dải đặc trưng của nhóm âm, trừ che dải khác **cùng năng lượng** trong âm đích: hiệu \|Δf\| | > 0 |

Ba giả thuyết × hai hệ = **6 phép**. Kiểm định đổi dấu chính xác trên 10 người nói EpaDB, hai phía, Holm, α = 0,05. L2-ARCTIC chỉ mô tả. p nhỏ nhất sau Holm là 0,0117, nên có thể đạt được khi đủ 10 người.

Hai vế của P1 và P2 cùng bị ghép, nên vết ghép không tự tạo ra hiệu có dấu. Vẫn báo f(tự ghép) − f(gốc) để biết vết ghép lớn cỡ nào.

**Mẫu:** từ 185 câu chưa dùng của EpaDB, tối đa 10 câu mỗi người cho mỗi nhánh, bốc bằng seed cố định, khóa bằng mã băm trước khi ghép. Có câu trùng mẫu Phase 1; Phase 1 không đo những đại lượng này. Người nói còn dưới 3 câu đạt kiểm thì bỏ, và nêu số người còn lại; dưới 8 người thì không phép nào qua được bước đầu của Holm (7 người: 2/128 × 6 = 0,094).

**Phân tích phụ, chỉ mô tả:** chỉ dùng J2; độ bất biến \|f(cùng âm) − f(gốc)\|; tỉ lệ đổi quyết định tại OP1/OP2 với ngưỡng đóng băng; liên hệ giữa thay đổi đặc tính và thay đổi điểm; theo nhóm âm và loại lỗi (ô dưới 5 câu chỉ báo số đếm); nguồn khác người nói.

## 6. Cách đọc kết quả, chốt trước

| Kết quả | Được viết | Không được viết |
|---|---|---|
| P1, P2 đạt | trên các bản đạt kiểm tự động, điểm đổi theo chiều dự kiến khi đổi âm, nhiều hơn khi thay cùng âm | "counterfactual hợp lệ về ngữ âm"; "người nghe sẽ đồng ý" |
| P3 đạt | hệ nhạy với dải đặc trưng hơn dải khác cùng năng lượng | "hệ dùng đúng cue như con người" |
| P1 đạt, P2 không (hoặc ngược lại) | nêu cả hai; hệ có thể phát hiện lỗi mà không nhận ra bản sửa | chỉ nêu phép đạt |
| Kết luận đổi khi chỉ dùng J2 | kết quả phụ thuộc giám khảo | bỏ qua |
| Không có ý nghĩa | không phát hiện khác biệt, kèm khoảng tin cậy và số ca bị loại | "hệ không dùng đặc tính này" |

**Giới hạn không gỡ được nếu không có người nghe:** giám khảo máy có thể cùng sai với hệ được giải thích; chưa biết người nghe có thấy bản ghép tự nhiên không; bài kiểm đầu vào dùng âm tự nhiên, còn bản ghép là phân phối khác. Mẫu xấu và bản tự ghép chỉ kiểm được một phần điều này. Cổng nghiệm thu ghi mục "kiểm chứng bằng người" là **blocker còn mở**.

## 7. Thứ tự làm

1. Phase 1 qua cổng.
2. STFT, ghép âm và các test của Task 7, chỉ trên tín hiệu tự tạo.
3. Bài kiểm đầu vào của giám khảo trên âm tự nhiên. **Điểm dừng 1.**
4. Chốt ngưỡng, dải tần và mẫu; commit.
5. Ghép, chấm bằng giám khảo, khóa danh sách đạt. **Điểm dừng 2:** đủ người nói và câu không.
6. Chấm bằng hai hệ, thống kê, hình, báo cáo.
7. Review độc lập về công thức, ngữ âm và test.

Phần nặng chỉ là chạy xuôi model, nên dự kiến chạy được trên RTX 3050; thời gian sẽ đo ở bước 3. Cần cài thêm `praat-parselmouth`, `allosaurus` và tải J1; chưa cài gì, và chưa kiểm chúng có chạy với Python 3.14 không.

## Tài liệu

Tên bài, tác giả và năm của [1]–[6], [8]–[16] đã đối chiếu với arXiv hoặc Crossref ngày 2026-12-27; phần nội dung dựa trên **bản tóm tắt**, chưa đọc toàn văn. [7] mới thấy qua kết quả tìm kiếm.

1. Hvilshøj, Iosifidis, Assent. *On Quantitative Evaluations of Counterfactuals*. 2021. arXiv:2111.00177.
2. Wu, Bell, Rajan. *Can We Trust Explainable AI Methods on ASR? An Evaluation on Phoneme Recognition*. 2023. arXiv:2305.18011.
3. Pastor, Koudounas, Attanasio, Hovy và cộng sự. *Explaining Speech Classification Models via Word-Level Audio Segments and Paralinguistic Features*. 2023. arXiv:2309.07733.
4. Shen, Mohebbi, Bisazza, Alishahi, Chrupała. *On the reliability of feature attribution methods for speech classification*. Interspeech 2025. arXiv:2505.16406.
5. El Kheir, Chowdhury, Ali, Mubarak và cộng sự. *SpeechBlender: Speech Augmentation Framework for Mispronunciation Data Generation*. 2022. arXiv:2211.00923.
6. Negroni, Salvi, Bestagini, Tubaro. *Analyzing the Impact of Splicing Artifacts in Partially Fake Speech Signals*. 2024. arXiv:2408.13784.
7. Inceoglu, Chen, Lim. *Assessment of L2 intelligibility: Comparing L1 listeners and automatic speech recognition*. ReCALL, 2022. doi:10.1017/S0958344022000192.
8. Cooper, Huang, Toda, Yamagishi. *Generalization Ability of MOS Prediction Networks*. 2021. arXiv:2110.02635.
9. Huang, Cooper, Toda. *MOS-Bench: Benchmarking Generalization Abilities of Subjective Speech Quality Assessment Models*. 2024. arXiv:2411.03715.
10. Jongman, Wayland, Wong. *Acoustic characteristics of English fricatives*. JASA, 2000. doi:10.1121/1.1288413.
11. Hillenbrand, Getty, Clark, Wheeler. *Acoustic characteristics of American English vowels*. JASA, 1995. doi:10.1121/1.411872.
12. Lisker, Abramson. *A Cross-Language Study of Voicing in Initial Stops: Acoustical Measurements*. Word, 1964. doi:10.1080/00437956.1964.11659830.
13. Jadoul, Thompson, de Boer. *Introducing Parselmouth: A Python interface to Praat*. Journal of Phonetics, 2018. doi:10.1016/j.wocn.2018.07.001.
14. Xu, Baevski, Auli. *Simple and Effective Zero-shot Cross-lingual Phoneme Recognition*. 2021. arXiv:2109.11680.
15. Li, Dalmia, Li, Lee và cộng sự. *Universal Phone Recognition with a Multilingual Allophone System*. ICASSP 2020. arXiv:2002.11800.
16. Saeki, Xin, Nakata, Koriyama và cộng sự. *UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022*. arXiv:2204.02152.

## 8. Chi tiết và thay đổi sau bản nháp

Mục này ghi trước khi giám khảo chấm bất kỳ âm nào. Cổng Phase 1 đã qua ngày 2026-12-27.

**Cách giám khảo chấm.** Giám khảo tính log-likelihood CTC của **cả chuỗi âm** trong câu, với các âm khác giữ theo nhãn người và âm đích lần lượt là từng âm trong 39 âm. Tính trên cả câu, vì model CTC dồn xác suất vào vài khung nên trung bình trong khoảng đích không đáng tin.
- `LLR(q, p)` = điểm khi âm đích là q trừ điểm khi là p.
- `GOP(p)` = điểm khi âm đích là p trừ điểm cao nhất trong 39 âm.
- **Nhận ra âm dự kiến** = LLR so với âm còn lại vượt ngưỡng, **và** GOP không thấp hơn phân vị 5 của âm đúng tự nhiên cùng nhóm. Điều kiện thứ hai để loại nhiễu và âm lạ; chỉ hỏi "p hay q" thì hai loại đó vẫn đạt khoảng một nửa.
- Ngưỡng LLR hiệu chỉnh theo từng cặp (p, q) khi mỗi bên có ≥ 10 ca, nếu không thì theo nhóm âm. Ở bài kiểm đầu vào, ngưỡng của mỗi người nói tính từ **những người nói khác** (5 phần, chia theo người).

**Dữ liệu cho bài kiểm đầu vào:** mọi người nói EpaDB ngoài tập test (dev và train, 40 người) và 20 giọng L2-ARCTIC không phải tiếng Việt. Mỗi cặp p → q lấy mọi ca thay âm và số ca đúng của p nhiều bằng như vậy. Âm nhầm hay gặp nhất cũng lấy từ dữ liệu này, không từ tập test.

| Thay đổi so với mục 3–5 | Lý do | Đã xem kết quả Phase 2? |
|---|---|---|
| Thêm EpaDB train vào bài kiểm đầu vào | Nhiều người nói hơn; hai giám khảo chưa học tiếng nói nào của dự án | Chưa |
| "Bản tự ghép được nhận ≥ 80%" tính trong số âm mà **bản gốc** được nhận | Điều kiện này để kiểm quy trình ghép, không phải kiểm lại độ nghe của giám khảo | Chưa |
| "Mẫu xấu bị loại ≥ 90%" áp cho **riêng từng loại** nhiễu và âm khác nhóm; bản cắt dán không nối mềm chỉ mô tả | Cắt dán không nối mềm có thể nghe vẫn đúng, nên không chắc là mẫu xấu | Chưa |
| J3 của nguyên âm: F1, F2; âm khác: trọng tâm phổ. Miền 5–95% theo người nói khi có ≥ 8 âm, nếu không thì theo bộ dữ liệu | Ít đặc tính để không loại oan vì kiểm nhiều điều kiện | Chưa |

## 9. Điểm dừng 1: giám khảo không đạt

Ngày 2026-12-27. 16.157 âm tự nhiên có nhãn người, 60 người nói ngoài tập test. Nguồn: `judges_natural.json`, `judges_diagnosis.json`.

Độ chính xác cân bằng khi chọn giữa âm chuẩn và âm bị đọc thành (đoán bừa: 0,50; cần cận dưới ≥ 0,75):

| Nhóm âm | wav2vec2-espeak | Allosaurus |
|---|---|---|
| Nguyên âm | 0,722 [0,707; 0,736] | 0,675 [0,656; 0,693] |
| Âm xát | 0,637 [0,602; 0,677] | 0,599 [0,577; 0,624] |
| Âm tắc | 0,703 [0,661; 0,741] | 0,687 [0,657; 0,717] |
| Khác | 0,771 [0,744; 0,793] | 0,748 [0,714; 0,778] |

**Không nhóm nào đạt, ở cả hai giám khảo.** Theo quy tắc đã chốt ở mục 4, phần thay âm (P1, P2) là **BLOCKED: chưa có cách kiểm thay thế**. Không hạ ngưỡng.

**Không phải lỗi code:** âm người chú giải nghe được thắng một âm ngẫu nhiên khác nhóm ở 99,7% và 98,9% số âm đúng (âm lỗi: 98,1% và 97,4%). Hai giám khảo nghe được âm khác hẳn nhau, nhưng không tách được các lỗi gần nhau của người học.

Chưa âm thanh nào được ghép và hai hệ MDD chưa chấm gì ở Phase 2. P3 (che dải tần) không cần giám khảo nên không bị chặn.

## 10. Chi tiết của P3, chốt trước khi hai hệ chấm

- **Dải tần:** 8 dải rộng bằng nhau trên thang mel, 60–8.000 Hz.
- **Dải đặc trưng** của một nhóm âm là hai dải liền nhau mà mức năng lượng (dB, so với tổng của âm) vượt các nhóm khác nhiều nhất, tính bằng độ chênh chuẩn hóa. Tính từ tối đa 1.000 âm đúng mỗi nhóm của người nói ngoài tập test, riêng từng bộ dữ liệu. Kết quả nằm trong `bands_design.json`.
- **Dải đối chứng** của mỗi âm là hai dải liền nhau khác, không chồng, có năng lượng gần dải đặc trưng nhất trong chính âm đó.
- **Cùng năng lượng** nghĩa là phần tín hiệu bị bỏ đi có năng lượng bằng nhau, và bằng năng lượng của dải yếu hơn. Dải yếu bị bỏ hết, dải mạnh chỉ bị bỏ một phần.
- **Chuẩn hóa đầu vào** giữ trung bình và độ lệch chuẩn của câu gốc.
- **Mẫu:** tối đa 10 câu chưa dùng mỗi người. Mỗi câu một âm bị thay và một âm đúng, dài ≥ 40 ms. Mã băm nằm trong `bands_design.json`.
- **Số phép kiểm vẫn là 6.** P1, P2 bị chặn nhưng vẫn tính trong Holm, nên P3 không được lợi nhờ hai giả thuyết kia bị bỏ.

**Điểm yếu biết trước:** khi dải đặc trưng mạnh hơn nhiều, nó chỉ giảm nhẹ còn dải đối chứng mất hẳn. Model nhạy với khoảng trống trong phổ sẽ cho P3 âm dù vẫn dùng dải đặc trưng. Vì vậy báo thêm, chỉ mô tả: (a) bỏ hết cả hai dải, tức là cùng mức suy giảm nhưng khác năng lượng; (b) riêng các âm mà hai dải chênh dưới 2 lần. Nếu P3 và (a) trái dấu thì không kết luận về đặc tính âm học.

**Hai bản thiết kế đã bỏ**, chỉ vì số âm dùng được, trước khi hai hệ chấm: đối chứng là 1–3 dải liền nhau khớp ≥ 50% (64/190 âm EpaDB dùng được); đối chứng là tập dải bất kỳ khớp ≥ 80% (42/190).

**Mô tả thêm:** bỏ hết từng dải trong âm đích, vùng gần (≤ 100 ms) và phần còn lại của câu.

## 11. Cổng thứ hai, đặt SAU khi cổng đầu trượt

Ngày 2026-12-27. Người dùng chọn hướng này **sau khi** thấy giám khảo trượt cổng ở mục 4, và sau khi thấy phân tích thăm dò cho độ chính xác 0,87–0,98 trên âm đọc đúng. Vì vậy mọi kết quả qua cổng này là **bằng chứng yếu hơn** kế hoạch gốc, và mỗi lần báo cáo phải nói rõ điều đó. Kết quả của cổng đầu giữ nguyên.

**Phạm vi:** chỉ nhánh A, âm đúng p → âm q. Nhánh B (P2) vẫn bị chặn, vì bản "cùng âm sai" phải dùng lỗi thật của người học, đúng thứ mà giám khảo nghe kém.

**Cặp (p, q) được dùng**, chọn chỉ từ người nói ngoài tập test, riêng từng bộ dữ liệu: có ≥ 10 lỗi p → q; mỗi âm có ≥ 20 ca đọc đúng; **cả hai** giám khảo đạt ≥ 0,75 khi phân biệt p đúng với q đúng. Mỗi p lấy q có nhiều lỗi nhất trong các cặp còn lại. Mục 5 trước đây lấy lỗi hay gặp nhất, không xét giám khảo.

**Điều kiện của cổng:**

| Điều kiện | Ngưỡng | Đã biết trước kết quả? |
|---|---|---|
| (a) p đúng / q đúng trên âm **tự nhiên**, theo nhóm âm, mỗi giám khảo | cận dưới ≥ 0,75 | **Có.** Điều kiện này chắc chắn đạt nên không phải bằng chứng mới |
| (b) p / q trên âm **đã ghép**, theo nhóm âm, mỗi giám khảo | cận dưới ≥ 0,75, nếu không thì loại nhóm đó | Chưa |
| (c) Nhiễu và âm khác nhóm bị loại | ≥ 90% mỗi loại, nếu không thì dừng | Chưa |
| (d) Bản tự ghép được nhận, trong số bản gốc được nhận | ≥ 80%, nếu không thì dừng | Chưa |

(b)–(d) đo trên tối đa 100 âm mỗi nhóm, 50 âm mỗi bộ dữ liệu, của người nói **ngoài tập test**. Mỗi âm có bảy bản: gốc, tự ghép, cùng âm, đổi âm, nhiễu, âm khác nhóm, cắt dán không nối mềm (chỉ mô tả). Ngưỡng của mỗi người nói lấy từ những người nói khác.

**Một bản được nhận** khi: cả hai giám khảo nghe ra âm dự kiến chứ không phải âm kia, và GOP không thấp hơn phân vị 5 của âm đúng cùng nhóm; J3 nằm trong 5–95%; mức âm lượng ở chỗ nối không vượt phân vị 95 của chỗ chuyển âm tự nhiên; không clipping. Ngưỡng LLR hiệu chỉnh trên p đúng và q đúng.

**Mẫu:** các câu EpaDB chưa dùng ở v1; tối đa 10 câu mỗi người, mỗi câu một âm đúng dài ≥ 40 ms, có ≥ 3 nguồn cho p và ≥ 3 nguồn cho q. Một số câu đã dùng ở Phase 1 và P3 với phép đo khác. L2-ARCTIC tiếng Việt làm y như vậy, chỉ mô tả.

**Thứ tự:** kiểm cổng → khóa mẫu bằng mã băm → ghép và chấm bằng giám khảo → khóa danh sách đạt, commit → hai hệ MDD mới chấm.

**Đại lượng P1:** với mỗi câu có ≥ 1 bản cùng âm **và** ≥ 1 bản đổi âm được nhận: trung bình f(đổi âm) trừ trung bình f(cùng âm). Bỏ người nói dưới 3 câu. Kiểm định đổi dấu hai phía. Holm vẫn trên 6 phép, gồm cả P3 đã có và P2 bị chặn.

**Mô tả thêm:** |f(cùng âm) − f(gốc)|, f(tự ghép) − f(gốc), tỉ lệ đổi quyết định, theo nhóm âm; kết quả không lọc bằng giám khảo; chỉ lọc bằng Allosaurus.

**Được viết khi đạt:** "trên các bản đạt kiểm tự động, theo cổng đặt sau, điểm lỗi tăng khi thay âm đúng bằng âm khác, nhiều hơn khi thay bằng một bản khác của cùng âm". Không được viết là counterfactual hợp lệ, tự nhiên, hay hai hệ dùng đúng đặc tính âm học.

**Chi tiết:** hai hệ MDD chấm mọi bản với trung bình và độ lệch chuẩn của câu gốc, như P3. Âm khác nhóm: /s/ thay cho nguyên âm và nhóm "khác", /ɑ/ thay cho âm xát, /i/ thay cho âm tắc. Điều kiện (a) ở mức nhóm tính trên các cặp được dùng.

**Sửa sau khi xem danh sách mẫu, trước khi giám khảo nghe bản ghép nào:** (1) p và q phải cùng là nguyên âm hoặc cùng là phụ âm, trừ cặp /ɝ/–/ɹ/; quy tắc cũ chọn /z/ → /ɑ/ ở EpaDB, một lỗi căn chỉnh. (2) Mẫu kiểm cổng chia đều hai bộ dữ liệu; bản đầu có 376/400 âm từ L2-ARCTIC, trong khi phép kiểm định nằm ở EpaDB.
