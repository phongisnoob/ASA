# 01. Tổng quan tài liệu: XAI, faithfulness và shortcut learning cho MDD

**Câu hỏi của thầy:** model chấm đúng, nhưng nó dựa vào đúng bằng chứng hay dựa vào đặc điểm riêng của dữ liệu (shortcut / Clever Hans)? Ví dụ: model báo âm `/s/` của anh A sai vì tiếng ồn nền chứ không phải vì chính âm `/s/`.

**Tài liệu trả lời được gì (3 ý để nói với thầy):**

1. **Hiện tượng thầy nêu là có thật trong lĩnh vực tiếng nói.** Müller et al. (2021) cho thấy chỉ riêng độ dài khoảng lặng đã dự đoán được nhãn ASVspoof. Gauder et al. (2024) cho thấy đặc trưng wav2vec 2.0 / XLSR-53 của *đoạn không có tiếng nói* vẫn dự đoán được nhãn bệnh trên mức ngẫu nhiên.
2. **Nhìn heatmap thôi thì không đủ.** Adebayo et al. (2018) cho thấy một số saliency map trông hợp lý dù model đã bị xáo trộn tham số. Phải có sanity check và phép can thiệp lên đầu vào.
3. **Không có phương pháp nào đủ một mình.** Audit cần kết hợp occlusion, Integrated Gradients và phép thay nền (counterfactual). Kết luận chỉ mạnh khi các phép đo độc lập cùng chỉ về một hướng.

**Phạm vi:** 15 công trình chính (mục 1-4) và 4 công trình bổ trợ (mục 5): nguồn gốc DirectMD, bài gốc về "Clever Hans", nghiên cứu có đáp án biết trước về faithfulness, và bằng chứng gần nhất về rò rỉ nền trong wav2vec 2.0. Mức kiểm chứng của từng bài nằm ở mục 9. Bài này chưa chứa kết quả thực nghiệm nào của audit.

**Bối cảnh hệ thống dùng để đánh giá mức áp dụng:**

- Hai model dùng chung XLS-R 300M đóng băng, lấy đặc trưng tầng 18. `DirectMDHead` gộp mean + max trong đoạn âm vị rồi qua MLP. `7c19bf8` là một linear head, sau đó stage M4 tính log margin, hiệu chuẩn và so ngưỡng.
- Thông tin từ khoảng lặng / nền có **ba đường** đi vào các khung của `/s/`: (1) chuẩn hóa mean/std trên toàn câu, (2) `pos_conv_embed` (khoảng ±1,28 s), (3) self-attention ở tầng 1-18. Vì vậy, chỉ gộp trong đoạn `[t_start, t_end]` không bảo đảm model chỉ "nghe" âm `/s/`.

---

## 1. Nhóm (a): Nền tảng XAI và các tiên đề

### 1.1. Integrated Gradients (IG)
- **Trích dẫn:** Sundararajan, Taly, Yan (2017). *Axiomatic Attribution for Deep Networks*. ICML 2017, PMLR 70:3319-3328. <https://proceedings.mlr.press/v70/sundararajan17a.html> · arXiv:1703.01365
- **Phương pháp:** tích phân gradient dọc đường thẳng từ một baseline tới đầu vào. Các tiên đề chính là Sensitivity và Implementation Invariance. Tính chất Completeness: tổng attribution bằng `F(x) - F(baseline)`. Tác giả cho biết 20-300 bước thường đủ để sai số trong khoảng 5%, và khuyên kiểm tra tổng này rồi tăng số bước nếu lệch.
- **Hai cảnh báo hữu ích cho ta:** (i) đầu vào bị che có thể "không tự nhiên", nên điểm giảm có thể do model chưa từng gặp dạng đó; (ii) attribution rơi ngoài vùng đối tượng chưa chắc là sai, vì ngữ cảnh cũng có thể góp phần hợp lệ.
- **Mức áp dụng: CAO.** Tính được trên chuỗi khung 20 ms sau CNN, trước Transformer, nên thấy được đường (2) và (3). **Giới hạn:** chuẩn hóa toàn câu xảy ra *trước* CNN nên IG ở mức này không thấy đường (1); đường đó phải kiểm bằng can thiệp trên waveform.

### 1.2. LIME
- **Trích dẫn:** Ribeiro, Singh, Guestrin (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD 2016, tr. 1135-1144. DOI: 10.1145/2939672.2939778 · arXiv:1602.04938
- **Phương pháp:** bật/tắt ngẫu nhiên các thành phần đầu vào, rồi khớp một mô hình tuyến tính thưa có trọng số theo độ gần. Bài có ví dụ rất sát câu hỏi của thầy: một classifier husky/sói (cố ý huấn luyện lệch) dựa vào *tuyết ở nền*, và lời giải thích giúp người xem nhận ra điều đó.
- **Mức áp dụng: TRUNG BÌNH.** Không cần gradient nên chạy được qua cả M4. Nhưng mô hình tuyến tính cục bộ có thể không khớp tốt với model phi tuyến mạnh, và kết quả phụ thuộc lấy mẫu.

### 1.3. Grad-CAM
- **Trích dẫn:** Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017, tr. 618-626. DOI: 10.1109/ICCV.2017.74 · arXiv:1610.02391
- **Phương pháp:** gộp trung bình gradient trên feature map của tầng tích chập cuối để làm trọng số, cộng có trọng số rồi qua ReLU. Bản đồ thô, phải nội suy lên. Bài cũng có thí nghiệm phát hiện thiên lệch giới tính trong dữ liệu bác sĩ / y tá.
- **Mức áp dụng: THẤP.** Phương pháp thiết kế cho CNN. Ở XLS-R, phần quyết định trộn ngữ cảnh nằm trong Transformer. ReLU còn bỏ mất phần đóng góp âm.

### 1.4. Sanity Checks for Saliency Maps
- **Trích dẫn:** Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim (2018). *Sanity Checks for Saliency Maps*. NeurIPS 2018 (vol. 31). <https://papers.nips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html> · arXiv:1810.03292
- **Phương pháp:** (i) ngẫu nhiên hóa tham số, kiểu cascading từ tầng trên xuống hoặc từng tầng độc lập; (ii) huấn luyện lại với nhãn bị hoán vị. So bản đồ trước/sau bằng Spearman có và không lấy trị tuyệt đối, SSIM, HOG.
- **Kết quả cần nhớ:** Guided Backprop và Guided Grad-CAM không đạt. Với IG và Input x Gradient, tương quan **theo trị tuyệt đối vẫn cao** sau khi ngẫu nhiên hóa, còn tương quan **có dấu** giảm về gần 0. Lý do là phép nhân với đầu vào giữ lại cấu trúc của chính đầu vào.
- **Mức áp dụng: CAO, bắt buộc.** Audit của ta dùng đúng IG và Input x Gradient, nên phải báo cáo cả hai loại Spearman. Nếu chỉ báo cáo `|attr|` thì có thể hiểu nhầm "sanity check thất bại" hoặc "IG vô nghĩa".

### 1.5. Attention is not Explanation
- **Trích dẫn:** Jain, Wallace (2019). *Attention is not Explanation*. NAACL-HLT 2019, tr. 3543-3556. DOI: 10.18653/v1/N19-1357 · arXiv:1902.10186
- **Phương pháp:** đo tương quan giữa attention và gradient / leave-one-out; hoán vị attention và tìm attention đối kháng mà vẫn giữ nguyên dự đoán.
- **Kết quả:** với encoder BiLSTM, tương quan thường yếu và không nhất quán.
- **Mức áp dụng: TRUNG BÌNH (dùng như lời cảnh báo).** Bài **không** thử Transformer, nên không thể nói nó đã "chứng minh" cho XLS-R. Nó chỉ đủ để ta không dùng attention map làm bằng chứng chính.

---

## 2. Nhóm (b): XAI cho âm thanh, tiếng nói và model SSL

### 2.1. SLIME
- **Trích dẫn:** Mishra, Sturm, Dixon (2017). *Local Interpretable Model-Agnostic Explanations for Music Content Analysis*. ISMIR 2017, tr. 537-543. DOI: 10.5281/zenodo.1417387 · <https://archives.ismir.net/ismir2017/paper/000216.pdf>
- **Phương pháp:** LIME với ba cách chia: thời gian, tần số, thời gian-tần số. Bài toán là phát hiện giọng hát; dùng 1000 mẫu cho giải thích theo thời gian và 2000 mẫu cho thời gian-tần số.
- **Kết quả liên quan:** một model cây quyết định dự đoán đúng nhưng dựa vào đoạn *chỉ có nhạc nền*. Đây chính là dạng lỗi thầy lo ngại. Tác giả cũng ghi nhận lời giải thích thay đổi giữa các lần chạy, và ổn định hơn khi tăng số mẫu.
- **Mức áp dụng: CAO về ý tưởng, TRUNG BÌNH về cách làm.** Chia thời gian-tần số là đúng thứ cần để tách ồn thấp khỏi dải xát của `/s/`. Ta dùng occlusion có hệ thống thay cho lấy mẫu ngẫu nhiên để kết quả tất định.

### 2.2. audioLIME
- **Trích dẫn:** Haunschmid, Manilow, Widmer (2020). *audioLIME: Listenable Explanations Using Source Separation*. 13th International Workshop on Machine Learning and Music, ECML-PKDD 2020. arXiv:2008.00582
- **Phương pháp:** thành phần bật/tắt là các nguồn âm do bộ tách nguồn tạo ra (Spleeter), nhân với các đoạn thời gian, nên lời giải thích nghe được. Hồi quy dùng 2^14 mẫu.
- **Mức áp dụng: THẤP đến TRUNG BÌNH.** Ý tưởng "tách tiếng nói khỏi nền rồi tắt nền" rất hợp câu hỏi. Tuy nhiên, tác giả nêu rõ bộ tách nguồn chỉ hỗ trợ một số loại nguồn và có thể sinh artefact. Với một âm `/s/` ngắn, artefact đó có thể làm hỏng chính bằng chứng cần đo.

### 2.3. Giải thích model phân loại tiếng nói (wav2vec 2.0, XLS-R)
- **Trích dẫn:** Pastor, Koudounas, Attanasio, Hovy, Baralis (2024). *Explaining Speech Classification Models via Word-Level Audio Segments and Paralinguistic Features*. EACL 2024, tr. 2221-2238. DOI: 10.18653/v1/2024.eacl-long.136 · arXiv:2309.07733
- **Phương pháp:** căn thời gian từng từ, rồi che từng từ (leave-one-out) hoặc dùng LIME; thêm phép biến đổi cận ngôn ngữ như cao độ, tốc độ, vang, nhiễu nền trắng. Đánh giá bằng comprehensiveness và sufficiency, so với bộ giải thích ngẫu nhiên. Model gồm wav2vec 2.0 và **XLS-R**.
- **Mức áp dụng: CAO.** Đây là bài gần nhất về họ model và cách đánh giá. **Khoảng trống:** tác giả *bỏ qua* các đoạn không có từ (khoảng ngắt, cuối tín hiệu) vì giả định chúng không ảnh hưởng đến kết quả. Audit của ta kiểm tra đúng giả định đó, ở mức âm vị thay vì mức từ.

### 2.4. Độ tin cậy của XAI trên nhận dạng âm vị
- **Trích dẫn:** Wu, Bell, Rajan (2024). *Can We Trust Explainable AI Methods on ASR? An Evaluation on Phoneme Recognition*. ICASSP 2024, tr. 10296-10300. DOI: 10.1109/ICASSP48485.2024.10445989 · arXiv:2305.18011 (preprint 2023)
- **Phương pháp:** LIME và hai biến thể (LIME-WS có cửa sổ trượt, LIME-TS chia đoạn đều theo thời gian) trên hệ Kaldi / TIMIT, dùng biên âm vị do chuyên gia gán làm ground truth, và so với xếp hạng ngẫu nhiên.
- **Kết quả:** LIME-TS chứa đoạn đúng trong top 3 ở 96% trường hợp. Tác giả lưu ý một phần lợi thế này đến từ cách tính: một đoạn thật có thể chồng lên nhiều đoạn thời gian.
- **Mức áp dụng: CAO.** Cùng mức âm vị, cùng ý tưởng dùng biên âm vị để chấm định vị. Khác biệt: đó là hệ Kaldi, không phải Transformer SSL. Lập luận "âm ở xa ít ảnh hưởng" của họ không tự động đúng với self-attention toàn câu.

---

## 3. Nhóm (c): Shortcut learning / Clever Hans

### 3.1. Shortcut Learning in Deep Neural Networks
- **Trích dẫn:** Geirhos, Jacobsen, Michaelis, Zemel, Brendel, Bethge, Wichmann (2020). *Shortcut learning in deep neural networks*. Nature Machine Intelligence 2(11):665-673. DOI: 10.1038/s42256-020-00257-z · arXiv:2004.07780
- **Đóng góp:** định nghĩa shortcut là quy tắc quyết định hoạt động tốt trên benchmark thông thường nhưng không chuyển sang điều kiện khó hơn. Khuyến nghị kiểm thử o.o.d. và so với baseline cố tình thiếu đặc trưng đúng.
- **Mức áp dụng: CAO về khung lý luận.** Nó giải thích vì sao AUC cao trên L2-ARCTIC hoặc EpaDB chưa trả lời được câu hỏi của thầy: tập kiểm tra cùng phân phối có thể chứa cùng shortcut.

### 3.2. Speech is Silver, Silence is Golden
- **Trích dẫn:** Müller, Dieckmann, Czempin, Canals, Böttinger, Williams (2021). *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?* ASVspoof 2021 Workshop, tr. 55-60. DOI: 10.21437/ASVSPOOF.2021-9 · arXiv:2106.12914
- **Kết quả:** chỉ dùng độ dài khoảng lặng đầu câu đã đạt EER 15,1%. Khi cắt khoảng lặng, EER của một hệ chống giả mạo tăng từ 3,6% lên 15,5%.
- **Mức áp dụng: CAO.** Đây là tiền lệ trực tiếp cho việc đo `Silence Leakage` và cho phép thay nền ở `sil`/`sp`. Khác biệt: nhãn của họ ở mức câu, nhãn của ta ở mức âm vị, nên một shortcut mức câu khó giải thích sự khác nhau giữa các âm vị *trong cùng một câu* (nhận định của nhóm).

---

## 4. Nhóm (d): Thước đo faithfulness và định vị

### 4.1. Energy-based Pointing Game (Score-CAM)
- **Trích dẫn:** Wang et al. (2020). *Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks*. CVPR Workshops 2020, tr. 111-119. DOI: 10.1109/CVPRW50498.2020.00020 · arXiv:1910.01279
- **Thước đo:** tỷ lệ năng lượng saliency nằm trong vùng đối tượng trên tổng năng lượng, thay vì chỉ xét điểm cực đại. Tác giả loại ảnh có đối tượng chiếm quá 50% diện tích, vì khi đó thước đo không còn phân biệt được.
- **Mức áp dụng: CAO cho thước đo, THẤP cho thuật toán.** `Mass_in` là phiên bản một chiều theo thời gian. Lý do loại ảnh ở trên cũng là lý do ta phải kèm mức ngẫu nhiên `|S|/T`: đoạn càng dài thì `Mass_in` càng dễ cao.

### 4.2. ERASER
- **Trích dẫn:** DeYoung, Jain, Rajani, Lehman, Xiong, Socher, Wallace (2020). *ERASER: A Benchmark to Evaluate Rationalized NLP Models*. ACL 2020, tr. 4443-4458. DOI: 10.18653/v1/2020.acl-main.408 · arXiv:1911.03429
- **Thước đo:** `comprehensiveness = m(x) - m(x \ r)` (cao là tốt); `sufficiency = m(x) - m(r)` (thấp là tốt). Với điểm liên tục, tính trung bình trên các mức top 1, 5, 10, 20, 50% và so với xếp hạng ngẫu nhiên.
- **Mức áp dụng: CAO.** Ta dùng lưới 5, 10, 15, 20, 30, 50% nên **không so trực tiếp con số** với bài gốc. `m` là xác suất của lớp được dự đoán, nên với âm được chấm đúng phải dùng `1 - p_error`.

### 4.3. AOPC / region perturbation
- **Trích dẫn:** Samek, Binder, Montavon, Lapuschkin, Müller (2017). *Evaluating the Visualization of What a Deep Neural Network Has Learned*. IEEE TNNLS 28(11):2660-2673. DOI: 10.1109/TNNLS.2016.2599820 · arXiv:1509.06321
- **Thước đo:** xóa dần vùng quan trọng nhất trước (MoRF) và lấy trung bình độ giảm điểm; có baseline thứ tự ngẫu nhiên. LRP cho kết quả tốt nhất trong ba phương pháp được so.
- **Điểm quan trọng:** kết quả phụ thuộc cách thay thế vùng bị xóa. Bài nêu yêu cầu phép thay thế phải xóa được thông tin mà không đưa mẫu đi quá xa khỏi data manifold; làm mờ và thay hằng số xóa thông tin kém hơn thay ngẫu nhiên.
- **Mức áp dụng: CAO.** Là lý do trực tiếp để chạy nhiều kiểu thay thế (`zero` và `pink_noise`).

### 4.4. Insertion / Deletion (RISE)
- **Trích dẫn:** Petsiuk, Das, Saenko (2018). *RISE: Randomized Input Sampling for Explanation of Black-box Models*. BMVC 2018. arXiv:1806.07421
- **Thước đo:** Deletion AUC (thấp là tốt) và Insertion AUC (cao là tốt). Tác giả cảnh báo phép che có thể tạo bằng chứng giả, ví dụ cạnh sắc khi chèn vào nền hằng số, nên họ dùng nền mờ cho insertion.
- **Mức áp dụng: CAO cho thước đo.** "Cạnh sắc" trong âm thanh là tiếng click ở biên đoạn cắt. Vì vậy ta dùng Hann crossfade 5 ms (lựa chọn của nhóm, suy ra từ cảnh báo này).

---

## 5. Công trình bổ trợ

### 5.1. Nguồn gốc của DirectMD
- **Trích dẫn:** Vidal, Riera, Ferrer (2023). *Mispronunciation detection using self-supervised speech representations*. SLaTE 2023, tr. 71-75. DOI: 10.21437/SLaTE.2023-15 · arXiv:2307.16324
- **Xác nhận:** bài có thật, đúng tác giả và hội thảo như ghi trong `modules/m3/src/asa_m3/single_encoder.py`. Bài so phone recognition với huấn luyện trực tiếp cho mispronunciation detection (MD) trên L2-ARCTIC và EpaDB; cách MD tốt hơn.
- **Cần nói chính xác:** `DirectMDHead` lấy *ý tưởng huấn luyện trực tiếp*, **không** tái hiện kiến trúc của bài.

| | Vidal et al. (2023) | `DirectMDHead` |
|---|---|---|
| Upstream | WavLM+, WavLM Large, HuBERT, LightHuBERT, TDNN-F (không có XLS-R) | XLS-R 300M, tầng 18 |
| Downstream | Một linear layer, mỗi âm vị một node | MLP |
| Âm vị đích | Chọn node tương ứng | Embedding âm vị chuẩn |
| Gộp khung | Loss mức khung, trung bình điểm trên đoạn | Mean + max pooling rồi mới phân loại |

### 5.2. Clever Hans
- **Trích dẫn:** Lapuschkin, Wäldchen, Binder, Montavon, Samek, Müller (2019). *Unmasking Clever Hans predictors and assessing what machines really learn*. Nature Communications 10:1096. DOI: 10.1038/s41467-019-08987-4 · arXiv:1902.10178
- **Kết quả:** classifier "ngựa" thực ra dựa vào thẻ ghi nguồn ảnh, phát hiện nhờ heatmap LRP. Tác giả **xác nhận bằng can thiệp**: cắt thẻ thì điểm "ngựa" giảm mạnh, chèn thẻ vào ảnh ô tô thì dự đoán đổi thành "ngựa".
- **Mức áp dụng: CAO về quy trình.** Ta làm theo hai bước đó: attribution để nêu nghi vấn, thay nền để xác nhận.

### 5.3. Đoạn không tiếng nói dự đoán được nhãn
- **Trích dẫn:** Gauder, Riera, Slachevsky, Forno, García, Ferrer (2024). *The Unreliability of Acoustic Systems in Alzheimer's Speech Datasets with Heterogeneous Recording Conditions*. arXiv:2409.12170 (chỉ xác nhận được bản preprint)
- **Kết quả:** chỉ dùng đoạn không tiếng nói, MFCC và wav2vec 2.0 / XLSR-53 vẫn phân biệt được người bệnh với AUC trên mức ngẫu nhiên, do điều kiện thu âm khác nhau.
- **Mức áp dụng: CAO.** Tác giả cố ý trích embedding *riêng từng đoạn*, để ngữ cảnh của đoạn bị loại không rò vào embedding. Hệ của ta chạy trên cả câu nên có đúng nguy cơ rò đó.

### 5.4. Faithfulness cao nhưng chỉ sai chỗ
- **Trích dẫn:** Combei, Oneata, Paissan, Subakan, Cucu, Stan (2026). *Perfect Scores, Misplaced Explanations: A Controlled Study of Explainability in Audio Deepfake Detection*. arXiv:2611.32593 (preprint, 24/11/2026)
- **Cách làm:** wav2vec2 XLS-R 2B (tầng 9) đóng băng + logistic regression; giải thích bằng mặt nạ mềm trên spectrogram. Dữ liệu có đáp án biết trước: chỉ một trong tám dải 1 kHz của câu LJSpeech bị vocoder tạo lại. Phần bị che được điền bằng số 0, giá trị trung bình, âm thanh thật, hoặc nội dung được tối ưu.
- **Kết quả:** ngay cả mặt nạ ngẫu nhiên cũng đạt fidelity 0,993. Khi dải bị sửa cố định, định vị đạt AUC 0,713 (điền 0), 0,811 (tối ưu), 0,897 (âm thật). Khi dải thay đổi theo câu, hai cách đầu rơi về mức ngẫu nhiên (0,498 và 0,505), âm thật còn 0,728.
- **Mức áp dụng: CAO.** Bài này chạm thẳng vào audit v2: (1) comprehensiveness / sufficiency cao **không** chứng minh attribution chỉ đúng chỗ; (2) cách điền quyết định lời giải thích, mà v2 chỉ điền bằng số 0 và nhiễu hồng.
- **Ta làm gì khác:** v4 (mục 9 của `02_method_design_on_asa.md`) che lại bằng lời nói thật của cùng người nói, và cài lỗi phát âm ở vị trí biết trước. Khác biệt: bài toán của ta định vị theo **thời gian** trong một câu, không theo dải tần; điểm chấm gắn với một âm đích; và ta có thêm đối chứng `diff@far`, đặt đúng đoạn ghép đó ra xa âm đích.

---

## 6. Ma trận so sánh thuật toán XAI cho bài toán này

**Ký hiệu nguồn:** [n] = có bài báo hỗ trợ (danh sách ngay dưới bảng); **(KT)** = nhận định kỹ thuật của nhóm, suy từ cấu trúc hệ thống, chưa có bài nào kiểm chứng trên MDD.

**Về M4:** log margin có thể viết lại dạng khả vi. Phần không khả vi là hiệu chuẩn isotonic (hàm bậc thang) và quyết định theo ngưỡng OP1/OP2. "Hỗ trợ M4" nghĩa là giải thích được *quyết định cuối cùng*, không chỉ log margin.

**Về chi phí:** là ước lượng (KT) cho một câu 4 s, từ mức đo khoảng 27 ms mỗi lượt forward trên RTX 3050; chưa phải thời gian đo thực tế.

| Thuật toán | Faithfulness | Hỗ trợ M4 không khả vi | Tách ồn thấp khỏi dải 4-8 kHz của `/s/` | Chi phí | Hạn chế chính |
|---|---|---|---|---|---|
| **Waveform temporal occlusion** (40 ms / bước 20 ms) | Cao: đo trực tiếp tác động khi can thiệp (KT); so tốt hơn ngẫu nhiên ở mức từ [6] | Có (KT) | Không, che mọi tần số cùng lúc (KT) | ~200 forward, ~5 s (KT) | Mẫu bị che có thể o.o.d. [1, 8]; che từng đoạn bỏ sót tương tác giữa các đoạn [6] |
| **Time-frequency occlusion** | Cao theo cùng lý do, nhưng phụ thuộc phép lọc và STFT (KT) | Có (KT) | **Có**, đây là lý do chính để dùng (KT); chia thời gian-tần số đã dùng trong [4] | 4 dải x 20 ô = 80 forward, ~2 s (KT) | Phân giải thô; artefact khi dựng lại tín hiệu (KT) |
| **Integrated Gradients trên khung CNN** | Trung bình đến cao: có Completeness [1]; cần sanity check có dấu [2] | Một phần: tới log margin, không qua isotonic / ngưỡng (KT) | Không, đặc trưng CNN không còn trục tần số (KT) | 40-320 bước forward + backward, vài giây đến vài chục giây (KT) | Phụ thuộc baseline [1]; không thấy đường chuẩn hóa toàn câu (KT) |
| **Input x Gradient** | Thấp đến trung bình: bản đồ có thể chủ yếu phản ánh đầu vào [2]; gradient vi phạm Sensitivity khi hàm bão hòa [1] | Một phần, như IG (KT) | Không (KT) | 1 forward + backward (KT) | Chỉ dùng làm mốc so sánh cho IG (KT) |
| **LIME / SLIME** | Trung bình: chỉ trung thực cục bộ [3]; định vị âm vị tốt trong thử nghiệm Kaldi [5] | Có, model-agnostic [3] | Có nếu chia thời gian-tần số [4] | 1000-2000 mẫu [4], ~27-54 s mỗi âm (KT) | Kết quả đổi giữa các lần chạy [4, 6] |
| **Grad-CAM** | Thấp cho hệ này (KT) | Không, cần gradient (KT) | Không (KT) | Một forward + một backward một phần [9] | Thiết kế cho CNN, bản đồ thô [9]; bỏ đóng góp âm do ReLU |
| **Attention maps** | Thấp: tương quan yếu với độ quan trọng ở BiLSTM [10]; suy rộng sang XLS-R là (KT) | Không, chỉ mô tả encoder (KT) | Không (KT) | 1 forward (KT) | Phải chọn tầng / head và cách gộp; không nói gì về head phân loại (KT) |
| **LRP** | Khá trong thử nghiệm ảnh: AOPC cao nhất trong ba phương pháp [7]; chưa rõ với XLS-R (KT) | Một phần, như IG (KT) | Không nếu dừng ở khung CNN (KT) | ~1 forward + 1 backward (KT) | Cần luật lan truyền riêng cho attention và LayerNorm (KT); vi phạm Implementation Invariance [1] |
| **Counterfactual silence swap** | Cao cho đúng câu hỏi "nền có đổi quyết định không" (KT); cùng logic can thiệp như [11] | **Có**, đo được tỷ lệ lật quyết định (KT) | Không theo dải; tách theo *vị trí* (nền ngoài lời nói) (KT) | 2 forward mỗi donor (KT) | Không thay được ồn *chồng lên* chính âm `/s/`; donor có thể o.o.d. (KT) |

**Nguồn trong bảng:** [1] Sundararajan 2017; [2] Adebayo 2018; [3] Ribeiro 2016; [4] Mishra 2017; [5] Wu 2024; [6] Pastor 2024; [7] Samek 2017; [8] Petsiuk 2018; [9] Selvaraju 2017; [10] Jain & Wallace 2019; [11] Lapuschkin 2019.

**Kết luận từ ma trận (KT):** không cột nào có một phương pháp thắng ở mọi mặt. Bộ tối thiểu hợp lý là **temporal occlusion + time-frequency occlusion + IG + silence swap**. Input x Gradient là mốc so sánh. Grad-CAM và attention map không nên dùng làm bằng chứng chính.

---

## 7. Hàm ý cho audit này

1. **Bắt buộc có sanity check.** Ngẫu nhiên hóa dần từ head xuống tầng 17, 16, 15, 14 và báo cáo Spearman **có dấu lẫn theo trị tuyệt đối** (Adebayo 2018). Ghi rõ khác biệt: ta *hoán vị* trọng số, bài gốc *khởi tạo lại* trọng số.
2. **Luôn đặt số định vị cạnh mức ngẫu nhiên.** `Mass_in` phải đi với `|S|/T`, `Silence Leakage` đi với tỷ lệ khung `sil`/`sp`. Comprehensiveness và sufficiency phải so với xếp hạng ngẫu nhiên (Samek 2017; DeYoung 2020; Wu 2024; Pastor 2024). `Mass_in` = 0,3 là cao nếu đoạn chiếm 3% câu, nhưng là thấp nếu đoạn chiếm 40%.
3. **Dùng ít nhất hai baseline.** Chạy cả `zero` và `pink_noise`. Nếu kết luận đổi theo baseline thì phải nói ra, không chọn kết quả đẹp hơn (Sundararajan 2017; Samek 2017).
4. **Nói rõ vấn đề out-of-distribution.** Điểm giảm khi che có thể do mẫu lạ, không phải do mất bằng chứng. Cách giảm rủi ro: crossfade ở biên, so cùng độ dài với vùng che khác, và đối chiếu với IG là phương pháp không che (Sundararajan 2017; Petsiuk 2018). Rủi ro giảm chứ không hết.
5. **Attribution chỉ nêu nghi vấn, can thiệp mới xác nhận.** Muốn kết luận "model dựa vào nền" cần cả attribution cao ở `sil`/`sp` *và* quyết định thay đổi khi thay nền (theo quy trình của Lapuschkin 2019).
6. **Khối lượng ngoài đoạn chưa phải là shortcut.** Coarticulation khiến âm lân cận mang thông tin hợp lệ về `/s/`. Cần tách ba vùng: âm đích, lời nói khác, và khoảng lặng / nền. Chỉ vùng thứ ba là dấu hiệu shortcut rõ (lập luận của nhóm, phù hợp cảnh báo của Sundararajan 2017).
7. **Giới hạn của audit.** Thay nền ở `sil`/`sp` không kiểm được tiếng ồn *chồng lên* chính âm `/s/`; phần đó chỉ có time-frequency occlusion chạm tới, và dải tần cũng không tách hoàn toàn ồn với tiếng xát. Kết quả trên hai bộ công khai cũng chưa thay được kiểm thử o.o.d. mà Geirhos et al. (2020) khuyến nghị.

**Khoảng trống:** trong phạm vi tìm kiếm này, nhóm chưa thấy bài nào đo faithfulness ở mức âm vị cho MDD dựa trên XLS-R *kèm* kiểm tra rò rỉ từ khoảng lặng. Đây là kết quả tìm kiếm có giới hạn, chưa phải tổng quan hệ thống, nên không nên tuyên bố là "đầu tiên".

---

## 8. BibTeX

Trường nào không xác nhận được thì để trống và ghi ở mục 9.

```bibtex
@inproceedings{sundararajan2017axiomatic,
  title     = {Axiomatic Attribution for Deep Networks},
  author    = {Sundararajan, Mukund and Taly, Ankur and Yan, Qiqi},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70},
  pages     = {3319--3328},
  year      = {2017},
  url       = {https://proceedings.mlr.press/v70/sundararajan17a.html}
}

@inproceedings{ribeiro2016why,
  title     = {"{Why} Should {I} Trust You?": Explaining the Predictions of Any Classifier},
  author    = {Ribeiro, Marco Tulio and Singh, Sameer and Guestrin, Carlos},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {1135--1144},
  year      = {2016},
  doi       = {10.1145/2939672.2939778}
}

@inproceedings{selvaraju2017gradcam,
  title     = {{Grad-CAM}: Visual Explanations from Deep Networks via Gradient-Based Localization},
  author    = {Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  booktitle = {2017 IEEE International Conference on Computer Vision (ICCV)},
  pages     = {618--626},
  year      = {2017},
  doi       = {10.1109/ICCV.2017.74}
}

@inproceedings{adebayo2018sanity,
  title     = {Sanity Checks for Saliency Maps},
  author    = {Adebayo, Julius and Gilmer, Justin and Muelly, Michael and Goodfellow, Ian and Hardt, Moritz and Kim, Been},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {31},
  year      = {2018},
  url       = {https://papers.nips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html}
}

@inproceedings{jain2019attention,
  title     = {Attention is not Explanation},
  author    = {Jain, Sarthak and Wallace, Byron C.},
  booktitle = {Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)},
  pages     = {3543--3556},
  year      = {2019},
  doi       = {10.18653/v1/N19-1357}
}

@inproceedings{mishra2017slime,
  title     = {Local Interpretable Model-Agnostic Explanations for Music Content Analysis},
  author    = {Mishra, Saumitra and Sturm, Bob L. and Dixon, Simon},
  booktitle = {Proceedings of the 18th International Society for Music Information Retrieval Conference},
  pages     = {537--543},
  year      = {2017},
  doi       = {10.5281/zenodo.1417387}
}

@inproceedings{haunschmid2020audiolime,
  title         = {{audioLIME}: Listenable Explanations Using Source Separation},
  author        = {Haunschmid, Verena and Manilow, Ethan and Widmer, Gerhard},
  booktitle     = {13th International Workshop on Machine Learning and Music, ECML-PKDD 2020},
  year          = {2020},
  eprint        = {2008.00582},
  archiveprefix = {arXiv}
}

@inproceedings{pastor2024explaining,
  title     = {Explaining Speech Classification Models via Word-Level Audio Segments and Paralinguistic Features},
  author    = {Pastor, Eliana and Koudounas, Alkis and Attanasio, Giuseppe and Hovy, Dirk and Baralis, Elena},
  booktitle = {Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {2221--2238},
  year      = {2024},
  doi       = {10.18653/v1/2024.eacl-long.136}
}

@inproceedings{wu2024trust,
  title     = {Can We Trust Explainable {AI} Methods on {ASR}? An Evaluation on Phoneme Recognition},
  author    = {Wu, Xiaoliang and Bell, Peter and Rajan, Ajitha},
  booktitle = {ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {10296--10300},
  year      = {2024},
  doi       = {10.1109/ICASSP48485.2024.10445989}
}

@article{geirhos2020shortcut,
  title   = {Shortcut learning in deep neural networks},
  author  = {Geirhos, Robert and Jacobsen, J{\"o}rn-Henrik and Michaelis, Claudio and Zemel, Richard and Brendel, Wieland and Bethge, Matthias and Wichmann, Felix A.},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {11},
  pages   = {665--673},
  year    = {2020},
  doi     = {10.1038/s42256-020-00257-z}
}

@inproceedings{muller2021silence,
  title     = {Speech is Silver, Silence is Golden: What do {ASVspoof}-trained Models Really Learn?},
  author    = {M{\"u}ller, Nicolas and Dieckmann, Franziska and Czempin, Pavel and Canals, Roman and B{\"o}ttinger, Konstantin and Williams, Jennifer},
  booktitle = {2021 Edition of the Automatic Speaker Verification and Spoofing Countermeasures Challenge},
  pages     = {55--60},
  year      = {2021},
  doi       = {10.21437/ASVSPOOF.2021-9}
}

@inproceedings{wang2020scorecam,
  title     = {{Score-CAM}: Score-Weighted Visual Explanations for Convolutional Neural Networks},
  author    = {Wang, Haofan and Wang, Zifan and Du, Mengnan and Yang, Fan and Zhang, Zijian and Ding, Sirui and Mardziel, Piotr and Hu, Xia},
  booktitle = {2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {111--119},
  year      = {2020},
  doi       = {10.1109/CVPRW50498.2020.00020}
}

@inproceedings{deyoung2020eraser,
  title     = {{ERASER}: A Benchmark to Evaluate Rationalized {NLP} Models},
  author    = {DeYoung, Jay and Jain, Sarthak and Rajani, Nazneen Fatema and Lehman, Eric and Xiong, Caiming and Socher, Richard and Wallace, Byron C.},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  pages     = {4443--4458},
  year      = {2020},
  doi       = {10.18653/v1/2020.acl-main.408}
}

@article{samek2017evaluating,
  title   = {Evaluating the Visualization of What a Deep Neural Network Has Learned},
  author  = {Samek, Wojciech and Binder, Alexander and Montavon, Gr{\'e}goire and Lapuschkin, Sebastian and M{\"u}ller, Klaus-Robert},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  volume  = {28},
  number  = {11},
  pages   = {2660--2673},
  year    = {2017},
  doi     = {10.1109/TNNLS.2016.2599820}
}

@inproceedings{petsiuk2018rise,
  title         = {{RISE}: Randomized Input Sampling for Explanation of Black-box Models},
  author        = {Petsiuk, Vitali and Das, Abir and Saenko, Kate},
  booktitle     = {British Machine Vision Conference (BMVC)},
  year          = {2018},
  eprint        = {1806.07421},
  archiveprefix = {arXiv}
}

@inproceedings{vidal2023mispronunciation,
  title     = {Mispronunciation detection using self-supervised speech representations},
  author    = {Vidal, Jazm{\'i}n and Riera, Pablo and Ferrer, Luciana},
  booktitle = {9th Workshop on Speech and Language Technology in Education (SLaTE)},
  pages     = {71--75},
  year      = {2023},
  doi       = {10.21437/SLaTE.2023-15}
}

@article{lapuschkin2019unmasking,
  title   = {Unmasking Clever Hans predictors and assessing what machines really learn},
  author  = {Lapuschkin, Sebastian and W{\"a}ldchen, Stephan and Binder, Alexander and Montavon, Gr{\'e}goire and Samek, Wojciech and M{\"u}ller, Klaus-Robert},
  journal = {Nature Communications},
  volume  = {10},
  number  = {1},
  pages   = {1096},
  year    = {2019},
  doi     = {10.1038/s41467-019-08987-4}
}

@misc{gauder2024unreliability,
  title         = {The Unreliability of Acoustic Systems in {Alzheimer's} Speech Datasets with Heterogeneous Recording Conditions},
  author        = {Gauder, Lara and Riera, Pablo and Slachevsky, Andrea and Forno, Gonzalo and Garcia, Adolfo M. and Ferrer, Luciana},
  year          = {2024},
  eprint        = {2409.12170},
  archiveprefix = {arXiv}
}

@misc{combei2026perfect,
  author        = {Combei, David and Oneata, Dan and Paissan, Francesco and Subakan, Cem and Cucu, Horia and Stan, Adriana},
  title         = {Perfect Scores, Misplaced Explanations: A Controlled Study of Explainability in Audio Deepfake Detection},
  year          = {2026},
  eprint        = {2611.32593},
  archivePrefix = {arXiv}
}
```

---

## 9. Bảng kiểm chứng

**Cách kiểm:** metadata đối chiếu với Crossref, arXiv API hoặc trang của nhà xuất bản. Cột "Nội dung" cho biết phương pháp / kết quả được kiểm tới đâu:

- **Trích đoạn PDF:** đọc các đoạn liên quan trong toàn văn, không đọc hết bài.
- **Tóm tắt HTML:** đọc bản HTML (ar5iv / arXiv) qua công cụ tóm tắt tự động. Nên mở lại bài gốc trước khi trích số vào paper.

| Công trình | Nguồn metadata | Nội dung | Trạng thái |
|---|---|---|---|
| Sundararajan 2017 (IG) | PMLR, arXiv | Trích đoạn PDF | Verified |
| Ribeiro 2016 (LIME) | Crossref, arXiv | Tóm tắt HTML | Verified |
| Selvaraju 2017 (Grad-CAM) | Crossref, arXiv | Tóm tắt HTML | Verified |
| Adebayo 2018 (Sanity Checks) | papers.nips.cc, arXiv | Tóm tắt HTML | Partly verified: trang NeurIPS không hiện số trang |
| Jain & Wallace 2019 | Crossref, arXiv | Tóm tắt HTML | Verified |
| Mishra 2017 (SLIME) | Zenodo (ISMIR) | Trích đoạn PDF | Verified |
| Haunschmid 2020 (audioLIME) | arXiv (tên workshop theo ghi chú của tác giả) | Tóm tắt HTML | Partly verified: không thấy trang proceedings / số trang |
| Pastor 2024 | Crossref (ACL Anthology), arXiv | Trích đoạn PDF | Verified |
| Wu 2024 (phoneme recognition) | Crossref, arXiv | Trích đoạn PDF (bản arXiv 2023) | Verified: chưa so bản arXiv với bản ICASSP |
| Geirhos 2020 | Crossref, arXiv | Tóm tắt HTML | Verified |
| Müller 2021 | Crossref (ISCA), arXiv | Abstract + tóm tắt HTML | Verified |
| Wang 2020 (Score-CAM) | Crossref, arXiv | Trích đoạn PDF | Verified |
| DeYoung 2020 (ERASER) | Crossref (ACL Anthology), arXiv | Trích đoạn PDF | Verified |
| Samek 2017 (AOPC) | Crossref, arXiv | Trích đoạn PDF (bản arXiv 2015) | Verified: bản arXiv ghi tên Sebastian Bach, bản IEEE ghi Sebastian Lapuschkin |
| Petsiuk 2018 (RISE) | arXiv; BMVC 2018 theo kết quả tìm kiếm (researchr, trang dự án) | Trích đoạn PDF | Partly verified: chưa mở được trang BMVC; các nguồn ghi số trang / mã bài khác nhau nên bỏ trống |
| Vidal 2023 (DirectMD) | Crossref (ISCA), arXiv | Trích đoạn PDF | Verified; kiến trúc khác `DirectMDHead` (mục 5.1) |
| Lapuschkin 2019 | Crossref, arXiv | Tóm tắt HTML (phần đầu bài) | Verified |
| Gauder 2024 | arXiv | Tóm tắt HTML | Partly verified: chỉ thấy preprint, chưa xác nhận hội nghị / tạp chí |
| Combei 2026 | arXiv | Tóm tắt HTML | Partly verified: chỉ thấy preprint |
