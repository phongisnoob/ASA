# Agent B: XAI cho tiếng nói và can thiệp âm thanh

Ngày 2026-12-28. Phạm vi: XAI cho ASR/nhận dạng âm vị, và cách kiểm tính hợp lệ của việc thay âm hoặc thay ngữ cảnh **khi không có người nghe**.

## 1. Kết luận ngắn

1. **Không bài nào tìm được cho thấy có thể thay người nghe bằng máy** ở việc xác nhận một âm 40–150 ms đã ghép là "tự nhiên" hay "nghe ra đúng âm". Bảng kiểm tự động chỉ chứng minh được các điều hẹp hơn: đúng nguồn, đúng phép ghép, chỗ nối không lạ hơn chỗ chuyển âm tự nhiên, hai nhánh so sánh cân bằng về vết ghép.
2. **Thất bại của giám khảo V2 khớp với tài liệu.** Biểu diễn của Transformer tại một khung chứa cả âm trước và âm sau (bài 4, 5), và ASR có thể khôi phục âm bị mất (bài 6). Đổi sang một ASR khác không gỡ được vấn đề.
3. **Nên đổi câu hỏi.** Nguồn là âm thật có nhãn người, nên danh tính âm lấy từ **nhãn của nguồn**. Phần cần đo là: phép ghép có làm hỏng nó không, và ngữ cảnh mới có xung khắc không.
4. **Không dùng DNSMOS, UTMOS, NISQA, PESQ, STOI làm điều kiện đạt.**

## 2. Cách đọc và mức tin cậy

- Bản PDF được chuyển sang chữ rồi đọc trực tiếp. Hình không được xem; vài công thức và bảng bị vỡ dòng. Cột "Đã đọc" ghi đúng phần đã đọc.
- "Suy luận" nghĩa là kết luận của tôi cho dự án này, không phải điều bài đã chứng minh.
- DOI ghi "Crossref" là đã đối chiếu với Crossref. Nơi không xác nhận được thì ghi rõ.

## 3. Các bài làm đổi quyết định thiết kế

### Nhóm A. XAI cho ASR và biểu diễn tiếng nói

**1. Can We Trust Explainable AI Methods on ASR? An Evaluation on Phoneme Recognition**
- Wu, Bell, Rajan. ICASSP 2024, tr. 10296–10300. DOI 10.1109/icassp48485.2024.10445989 (Crossref); arXiv 2305.18011. <https://arxiv.org/abs/2305.18011>. Đã bình duyệt; **bản chính thức là ICASSP 2024**, không phải 2023.
- Bài toán, dữ liệu: nhận dạng âm vị bằng Kaldi trên TIMIT; 630 người nói, mỗi người một câu, cùng câu SA1.
- Cách làm: LIME che đoạn bằng cách đặt mẫu về 0. Ba bản: toàn câu, cửa sổ trượt (LIME-WS), đoạn đều 70 ms trong cửa sổ (LIME-TS). Chấm bằng việc đoạn đúng theo nhãn chuyên gia có nằm trong top 1/3/5 không.
- Kết quả: top 1 là 0,40 / 0,49 / 0,86; top 3 là 0,62 / 0,76 / 0,96. Xếp ngẫu nhiên: 0,00–0,16.
- Hạn chế: một câu, một hệ. Tác giả nêu gần 40% đoạn chuẩn phủ nhiều đoạn thời gian và chỉ cần trúng một, nên LIME-TS dễ đạt điểm cao hơn. Thước đo giả định bằng chứng **phải** nằm trong đoạn của âm; với hệ dùng ngữ cảnh, giả định này có thể sai.
- **Đổi quyết định:** chỉ dùng "trúng đoạn âm" như phép kiểm định vị, không gọi là faithfulness. Khi so các cách chia đoạn phải báo mốc ngẫu nhiên riêng của từng cách.
- Đã đọc: bản arXiv, toàn bộ phần chính, trừ danh mục tài liệu. Chưa đọc bản IEEE.

**2. On the reliability of feature attribution methods for speech classification**
- Shen, Mohebbi, Bisazza, Alishahi, Chrupała. Interspeech 2025, tr. 266–270. DOI 10.21437/Interspeech.2025-1911 (theo kết quả tìm từ ISCA); arXiv 2505.16406. <https://arxiv.org/abs/2505.16406>. Đã bình duyệt.
- Bài toán: wav2vec2-base, 9 seed, ba tác vụ (giới tính, người nói, ý định). So Saliency, IG, LIME, Feature Ablation bằng mức trùng top 20% giữa các seed.
- Kết quả: phần lớn dưới 0,6; gộp điểm theo khung hay theo từ **không** cứu được. Chỉ khi **trực tiếp che theo từ**, trên tác vụ dựa vào từ, độ ổn định mới chấp nhận được. Baseline là im lặng.
- Hạn chế: đo độ ổn định, không đo faithfulness; không thử mức âm vị.
- **Đổi quyết định:** đơn vị can thiệp là cả âm, theo ranh giới, đặt trước; không gộp bản đồ mịn rồi coi là bằng chứng mức âm.
- Đã đọc: toàn bộ phần chính; hình không xem.

**3. Quantifying Consonant Contributions to Word Intelligibility via Acoustic Masking**
- Yeo, Choi, Kothadia, Berisha, Liss, Mortensen, Harwath. 2026. arXiv 2609.12122. <https://arxiv.org/abs/2609.12122>. Trang arXiv ghi được nhận tại SLT 2026.
- Cách làm: thay một phụ âm bằng im lặng, nới thêm 25% độ dài mỗi âm bên cạnh để giảm rò rỉ coarticulation; cắt riêng từng từ; ba ASR (MMS, Whisper, Qwen3-ASR); bốn ngôn ngữ, có TIMIT.
- Kết quả: âm hay gặp ít gây lỗi khi bị che hơn (tương quan riêng phần âm); xu hướng giống nhau ở ba ASR, kể cả bản CTC.
- Hạn chế: im lặng xóa hết đặc tính, còn lỗi thật giữ lại một phần, nên tác giả coi kết quả là **chặn trên**. Tác giả nói vẫn cần người nghe để xác nhận thứ hạng.
- **Đổi quyết định:** (a) thay bằng im lặng không đại diện cho lỗi phát âm thật; (b) báo thêm bản nới biên 25% để đo phần rò rỉ; (c) hai âm khác tần suất thì không so trực tiếp mức ảnh hưởng.
- Đã đọc: toàn bộ phần chính; hình không xem.

**4. Human-like Linguistic Biases in Neural Speech Models: Phonetic Categorization and Phonotactic Constraints in Wav2Vec2.0**
- de Heer Kloots, Zuidema. Interspeech 2024, tr. 4593–4597. DOI 10.21437/Interspeech.2024-2490 (Crossref); arXiv 2407.03005. <https://arxiv.org/abs/2407.03005>. Đã bình duyệt.
- Cách làm: dãy 11 bước từ /l/ sang /r/, đặt sau /t/, /s/, /v/; so preference của wav2vec 2.0 qua các tầng.
- Kết quả: cùng một âm lưỡng lự, model nghiêng về âm hợp phonotactics. Hiệu ứng bắt đầu quanh tầng Transformer 4–5, **có cả ở bản chỉ tự giám sát**, mạnh hơn sau khi fine-tune ASR, và lớn nhất với âm lưỡng lự.
- Hạn chế: một cặp âm, tiếng tổng hợp, hai giọng.
- **Đổi quyết định:** giám khảo phải qua phép thử "giữ âm, đổi ngữ cảnh" trước khi dùng. Lỗi L2 hay nằm giữa hai âm, đúng vùng mà ngữ cảnh ảnh hưởng mạnh nhất.
- Đã đọc: toàn bộ phần chính.

**5. Self-Supervised Speech Models Encode Phonetic Context via Position-dependent Orthogonal Subspaces**
- Choi, Yeo, Cho, Mortensen, Harwath. 2026. arXiv 2603.12642. <https://arxiv.org/abs/2603.12642>. **Preprint**; trang arXiv ghi nộp Interspeech 2026, chưa xác nhận được nhận.
- Cách làm: wav2vec 2.0, HuBERT, WavLM bản Large; TIMIT và VoxAngeles.
- Kết quả: một khung mang thông tin của âm trước, âm hiện tại và âm sau, ở các không gian con gần trực giao. MFCC và Mel chỉ mang thông tin ở vị trí hiện tại.
- Hạn chế: tương quan trên biểu diễn, không can thiệp; không thử XLS-R; không phải tiếng L2.
- **Đổi quyết định:** không coi vector SSL "tại khung của âm" là bằng chứng cục bộ. Phép đo danh tính cục bộ phải dùng đặc trưng có cửa sổ hữu hạn (MFCC, Mel, đặc tính âm học).
- Đã đọc: mục 1 đến 4.2, chưa đọc đoạn cuối.

**6. Under the hood: Phonemic Restoration in transformer-based automatic speech recognition**
- Gessinger, Shams, Carson-Berndsen. Computer Speech & Language 96, 2026, 101893. DOI 10.1016/j.csl.2025.101893 (Crossref). <https://doi.org/10.1016/j.csl.2025.101893>. Đã bình duyệt.
- Model: wav2vec 2.0 và Whisper; thêm nhiễu, khoảng trống có nhiễu, hai loại khoảng trống im lặng; dò đặc trưng cấu âm qua các tầng.
- Kết quả theo trích đoạn: wav2vec 2.0 khôi phục đoạn bị phá tốt hơn Whisper. Mã hóa cấu âm bị xáo trộn ít nhất khi thêm nhiễu, nhiều nhất với khoảng trống có nhiễu, im lặng ở giữa.
- **Đổi quyết định:** im lặng và nhiễu không thay nhau được, phải báo cả hai kèm âm thật; và "ASR vẫn nhận ra âm" không chứng minh âm còn đó.
- Đã đọc: **chỉ trích đoạn trong kết quả tìm kiếm và bản tin của ADAPT Centre.** Toàn văn ở TCD và ScienceDirect trả lỗi 403. Không có số liệu để trích; mức chắc chắn thấp hơn các bài khác.

**7. Leveraging Allophony in Self-Supervised Speech Models for Atypical Pronunciation Assessment (MixGoP)**
- Choi, Yeo, Chang, Watanabe, Mortensen. NAACL 2025, tr. 2613–2628. DOI 10.18653/v1/2025.naacl-long.132; arXiv 2502.07029. <https://aclanthology.org/2025.naacl-long.132>. Đã bình duyệt.
- Cách làm: mỗi âm vị một GMM 32 cụm trên đặc trưng đông cứng (XLS-R-300M, WavLM-Large, MFCC, Mel); log-likelihood thấp là lạ. Có so với kNN.
- Kết quả: tốt nhất ở 4/5 bộ. Nhưng trên **L2-ARCTIC**, MixGoP chỉ đạt Kendall τ 0,182 (WavLM) và 0,152 (XLS-R); cao nhất là NN-GoP với XLS-R (0,312). MFCC yếu hơn nhiều: 0,043 với MixGoP, 0,141 với NN-GoP. Đặc trưng SSL chứa nhiều thông tin ngữ cảnh hơn MFCC.
- Hạn chế: tác giả nói chưa kiểm chất lượng căn chỉnh.
- **Đổi quyết định:** điểm OOD bằng SSL chỉ để so phân phối giữa các nhánh, không để xác nhận từng âm L2. Không dùng XLS-R để kiểm hệ xây trên XLS-R. Mốc tham chiếu phải chia theo ngữ cảnh, vì một âm vị có nhiều cụm.
- Đã đọc: mục 1 đến 5.2, kết luận, hạn chế và một phần phụ lục A.

### Nhóm B. Ghép, chỗ nối, đối chứng

**8. Analyzing the Impact of Splicing Artifacts in Partially Fake Speech Signals**
- Negroni, Salvi, Bestagini, Tubaro. 2024. arXiv 2408.13784. <https://arxiv.org/abs/2408.13784>. Trang arXiv ghi được nhận tại ASVspoof 5 Workshop (vệ tinh Interspeech 2024). Không xác nhận được DOI của ISCA.
- Cách làm: đo dải động của dải tần gần như không có tiếng nói (< 60 Hz hoặc > 7.960 Hz), không huấn luyện.
- Kết quả: EER 6,16% (PartialSpoof) và 7,36% (HAD), dù tác giả nói vết ghép thường không nghe thấy. Với nguồn có dải thấp gần như câm, nối mềm từ 256 tới 4.096 mẫu vẫn để lại AUC 98,0% xuống 88–89%. Lọc thông cao 100 Hz đưa AUC về khoảng 56%. Với nguồn giàu phổ (ASVspoof5), AUC trung bình chỉ 57%. Hai detector dựa vào phổ sụp khi lọc: EER 0,6% lên 43,2% và 2% lên 27,2%.
- Hạn chế: ghép thật với giả; phần thử nối mềm chỉ có một điểm nối, đặt ở khoảng lặng.
- **Đổi quyết định:** nối mềm 5 ms của V2 (80 mẫu ở 16 kHz) **ngắn hơn mọi cửa sổ bài đã thử**, nên không được giả định là sạch vết. Đo dải < 60 Hz và sát Nyquist trên chính EpaDB và L2-ARCTIC. Thêm phân tích độ nhạy: lọc thông cao **mọi nhánh**, kể cả bản gốc.
- Đã đọc: toàn bộ phần chính.

**9. TRACE: Training-Free Partial Audio Deepfake Detection via Embedding Trajectory Analysis of Speech Foundation Models**
- Khan, Farooq, Uddin, Malik. 2026. arXiv 2604.01083 (đọc bản v2). <https://arxiv.org/abs/2604.01083>. CVPR Workshops 2026.
- Cách làm: khoảng cách giữa hai khung liên tiếp đã chuẩn hóa của model đông cứng, gộp thành điểm câu. Tốt nhất là WavLM-Large tầng 18.
- Kết quả: EER 8,08% (PartialSpoof), 20,92% (HAD), 33,43% (ADD 2023). Trên LlamaPartialSpoof: ghép có crossfade 16,12%, cắt dán và overlap-add 13,04%. Wav2vec 2.0 kém WavLM và HuBERT.
- Hạn chế: đoạn chèn là tiếng **tổng hợp**, nên không tách được "vết nối" với "tiếng giả"; điểm mức câu; trọng số chọn trên dev.
- **Đổi quyết định:** có thể dùng quỹ đạo WavLM làm điểm OOD **so sánh giữa nhánh**, chỉ tính quanh chỗ nối. Không dùng ngưỡng của bài. Không phát hiện được không có nghĩa là không có vết ghép.
- Đã đọc: toàn bộ phần chính, không đọc phụ lục.

**10. Subjective Evaluation of Join Cost and Smoothing Methods for Unit Selection Speech Synthesis**
- Vepa, King. IEEE TASLP 14(5), 2006, tr. 1763–1771. DOI 10.1109/tsa.2005.858548 (Crossref). <https://www.cstr.ed.ac.uk/downloads/publications/2005/vepa_king_ieee2005.pdf>. Đã bình duyệt.
- Cách làm: 35 người nghe chấm chỗ nối giữa nguyên âm đôi, 10 câu; sau đó 33 người so cặp ba join cost và ba cách làm mượt.
- Kết quả: thước đo tốt nhất chỉ có tương quan mức 1% ở 6–7 trên 10 câu. Làm mượt tuyến tính **không** hơn có ý nghĩa so với không làm mượt.
- Hạn chế: một giọng bản ngữ, chỉ nguyên âm đôi; F0 không được kiểm soát và có thể che hiệu ứng phổ.
- **Đổi quyết định:** đo F0, năng lượng và phổ **riêng**. Không coi nối mềm là cách sửa một nguồn không hợp; chọn nguồn quan trọng hơn (suy luận).
- Đã đọc: **bản nháp nộp tạp chí**, toàn bộ; không phải bản in.

**11. On the Detection of Discontinuities in Concatenative Speech Synthesis**
- Pantazis, Stylianou. Progress in Nonlinear Speech Processing, LNCS (Springer), 2007, tr. 89–100. DOI 10.1007/978-3-540-71505-4_6 (Crossref; năm theo bản ghi 2007). <https://www.csd.uoc.gr/~pantazis/source/papers/ReviewDetection_wnsp05.pdf>. Chương kỷ yếu.
- Cách làm: so nhiều thước đo trên cùng 1.449 kích thích nguyên âm và 5 người nghe; tỉ lệ phát hiện ở báo động giả 5%.
- Kết quả: **không thước đo nào quá 50%**; tốt nhất 49,40% và phải học trọng số. Không cần học: MFCC từ LPC với khoảng cách tuyệt đối 39,33%, Euclid 37,65%. LSF với Mahalanobis, thuộc nhóm tốt nhất của bài 10, ở đây chỉ 6,24%.
- Hạn chế: một giọng, nguyên âm chuẩn hóa 200 ms, đã bỏ phụ âm xung quanh.
- **Đổi quyết định:** join cost chỉ để **loại** bản lạ, không để chứng nhận bản tốt. Dùng MFCC Euclid hoặc tuyệt đối làm thước đo chính, chốt trước. Nói rõ: qua ngưỡng vẫn có thể còn nhiều chỗ nối nghe thấy được.
- Đã đọc: bản tác giả, toàn bộ phần chính.

**12. SpeechBlender: Speech Augmentation Framework for Mispronunciation Data Generation**
- El Kheir, Chowdhury, Ali, Mubarak, Afzal. arXiv 2211.00923 (v3, 2023). <https://arxiv.org/abs/2211.00923>. Không xác nhận được nơi công bố chính thức.
- Cách làm: trộn tuyến tính âm nguồn vào âm đích để tạo dữ liệu huấn luyện bộ phát hiện lỗi.
- Kết quả: SpeechBlender đạt PCC 0,63 so với 0,58. **Nhưng ở Bảng 5, với lớp "đọc sai", trộn mềm chỉ 0,56–0,58, còn cắt dán là 0,58.** Lợi thế PCC nằm ở lớp "có giọng" (0,59–0,62). MSE thì trộn mềm tốt hơn (0,092–0,096 so với 0,104).
- Hạn chế: chấm bằng hiệu năng bộ phát hiện; không kiểm độ tự nhiên hay danh tính âm.
- **Đổi quyết định:** sửa câu trong kế hoạch Phase 2 ("trộn mềm tốt hơn cắt dán"): không đúng theo PCC cho lớp thay âm. Trộn hai âm tạo ra âm lai không có nhãn, nên không dùng cho counterfactual; giữ thay trọn âm thật.
- Đã đọc: toàn bộ phần chính.

**13. Subcategorical mismatches and the time course of lexical access: Evidence for lexical competition**
- Dahan, Magnuson, Tanenhaus, Hogan. Language and Cognitive Processes 16(5/6), 2001, tr. 507–534. DOI 10.1080/01690960143000074 (in trên bài). <https://magnuson.psy.uconn.edu/wp-content/uploads/sites/1140/2015/01/dahan_magnuson_tanenhaus_hogan_LCP2001.pdf>. Đã bình duyệt.
- Cách làm: **mọi** điều kiện đều bị ghép. Đối chứng ghép với một lần đọc khác của **cùng từ**; hai điều kiện kia ghép với phần đầu lấy từ từ khác hoặc từ giả, nên dấu vết coarticulation trong nguyên âm sai.
- Kết quả: thời gian nhìn đúng hình 638 ms (cùng từ), 851 ms (từ khác), 673 ms (từ giả). Ở thí nghiệm 2: 819, 1.110, 1.052 ms.
- Hạn chế: người nghe, tiếng bản ngữ, 15 bộ từ; không đo model.
- **Đổi quyết định:** đối chứng chính là **ghép cùng âm từ lần đọc khác**, không phải bản gốc. Ngữ cảnh của nguồn là một yếu tố riêng: cùng âm nhưng sai ngữ cảnh vẫn mang thông tin sai.
- Đã đọc: tóm tắt, phần đầu mở bài, và các đoạn nói về cách ghép, kết quả, thảo luận; không đọc liền mạch cả bài.

### Nhóm C. Bộ dự đoán chất lượng

**14. Towards Frame-level Quality Predictions of Synthetic Speech**
- Kuhlmann, Seebauer, Wagner, Haeb-Umbach. Interspeech 2025, tr. 2300–2304. DOI 10.21437/interspeech.2025-2190 (Crossref); arXiv 2508.10374. <https://arxiv.org/abs/2508.10374>. Đã bình duyệt.
- Cách làm: chèn nhiễu, lỗi pha, lỗi ngữ điệu dài **400–700 ms** vào câu sạch, xem điểm khung có tìm ra không.
- Kết quả: một lỗi cục bộ làm **dịch điểm của cả phần không bị sửa**. Cách đặt loss theo khung như UTMOS cho điểm khung gần như hằng số. AUC định vị tốt nhất 0,683 (tiêu chí 0,5) và 0,551 (tiêu chí 0,7).
- Hạn chế: lỗi nhân tạo; ngắn nhất là 400 ms, dài hơn nhiều so với một âm.
- **Đổi quyết định:** không dùng MOS cả câu hay MOS theo khung để kiểm chỗ ghép 40–150 ms.
- Đã đọc: toàn bộ phần chính.

**15. Speech Quality-Based Localization of Low-Quality Speech and Text-to-Speech Synthesis Artefacts**
- Kuhlmann, Werning, von Neumann, Haeb-Umbach. 2026. arXiv 2601.21886. <https://arxiv.org/abs/2601.21886>. Trang arXiv ghi được nhận tại ICASSP 2026.
- Kết quả: thêm ràng buộc nhất quán, precision trên PartialSpoof tăng tới 0,62–0,63, nhưng recall chỉ 0,33–0,40; F1 tốt nhất 0,49. Tác giả bỏ mọi phát hiện ngắn hơn 100 ms. Trong đoạn bị chọn của tiếng người thật (LibriTTS), 41% vẫn được chuyên gia coi là tự nhiên.
- Hạn chế: không nhắm vào ghép âm đơn.
- **Đổi quyết định:** ngay cả bản cải tiến cũng bỏ sót hơn nửa số đoạn, nên "điểm chất lượng không giảm" **không** là bằng chứng hợp lệ.
- Đã đọc: toàn bộ phần chính, trừ cuối kết luận.

**16. Beyond Naturalness: Probing Automated Text-To-Speech Evaluators on Linguistically Grounded Dimensions**
- Bamgbose, Shah, Rosen, Brin, Nguyen, Koelzer, Hansen, Bogavelli, Riols. 2026. arXiv 2608.09930. <https://arxiv.org/abs/2608.09930>. Trang arXiv ghi được nhận tại EMNLP 2026 (Main).
- Cách làm: 860 mẫu có lỗi cố ý theo 10 chiều, so với nhãn của ba người. Chiều "độ đúng ngữ âm" dùng thay âm vị.
- Kết quả, Kendall τ với độ đúng ngữ âm: NISQA 0,027; UTMOSv2 0,000; DNSMOS-Pro −0,112 và 0,005. Với lỗi kỹ thuật như glitch: 0,31–0,45. Audiobox-PC cho dấu **ngược** (−0,615).
- Hạn chế: tiếng TTS, không phải ghép âm thật; dùng DNSMOS-**Pro** và UTMOS**v2**, không phải DNSMOS và UTMOS gốc.
- **Đổi quyết định:** bộ dự đoán MOS gần như không thấy lỗi âm vị, nên không thể kiểm danh tính âm; điểm cao chỉ có thể nói về lỗi kỹ thuật thô.
- Đã đọc: mục 4.4, Bảng 4, phần tạo mẫu và hướng dẫn gán nhãn; **không** đọc cả bài.

## 4. Đã đọc nhưng chỉ để bổ trợ

| Bài | Đã đọc | Dùng để |
|---|---|---|
| Fucci và cộng sự, *Echoes of Phonetics*, Interspeech 2025, DOI 10.21437/Interspeech.2025-918 | gần hết phần chính | Một ASR Conformer dựa vào F1–F2 của nguyên âm, phần bật hơn phần đóng của âm tắc, và âm xát sibilant rõ hơn non-sibilant. Vì vậy đo phần bật riêng và báo /f v θ ð/ riêng |
| Huang, Toda, *Attacking UTMOS*, arXiv 2606.31105 (arXiv ghi SLT 2026) | gần hết | Mẫu hỏng nặng vẫn giữ được điểm UTMOS cao **khi bị tối ưu có chủ đích**. Không được chọn nguồn bằng cách tối đa UTMOS. Tác giả không phủ nhận việc dùng UTMOS để mô tả |
| Van Kuyk và cộng sự, *An evaluation of intrusive instrumental intelligibility metrics*, arXiv 1708.06027 | tóm tắt và đoạn mô tả STOI | STOI dùng đoạn 386 ms và cần bản sạch để so |

**Không mở được:** Gessinger toàn văn (403); bài gốc của STOI (lỗi chứng chỉ); một bài cross-splicing trên Springer (503). Stylianou và Syrdal 2001 chỉ thấy qua bài 10 và 11.

**Không tìm thấy** sau vài lượt tìm: nghiên cứu nào đo trực tiếp DNSMOS, UTMOS, NISQA, PESQ hay STOI trên chỗ sửa dài bằng một âm; nghiên cứu nào ghép **âm thật với âm thật, cùng người nói** rồi đo mức phát hiện. Không tìm thấy không có nghĩa là không tồn tại.

## 5. Khuyến nghị (6)

### R1. Lấy danh tính âm từ nhãn của nguồn; giám khảo phải qua phép thử rò rỉ ngữ cảnh

- **Làm:** nguồn là âm có nhãn người, cùng người nói, khác câu. Ghi mã câu, vị trí, âm hai bên. Không dùng ASR cả câu để xác nhận.
- Nếu vẫn dùng một bộ đo danh tính, nó chỉ nhận **đoạn âm** (MFCC/Mel, đặc tính âm học) và phải đạt cả ba, trên người nói ngoài tập test:

| Phép thử | Phải thấy |
|---|---|
| Giữ âm, đổi ngữ cảnh | kết quả gần như không đổi |
| Giữ ngữ cảnh, thay âm bằng nhiễu | về mức đoán mò |
| Âm tự nhiên p / q | cao hơn đoán mò, theo từng nhóm âm |

- **Căn cứ:** bài 4, 5, 6; V2 thấy giám khảo vẫn chọn p ở 83–100% khi âm đích đã thành nhiễu. **Chắc chắn: cao** cho việc bỏ ASR cả câu; **trung bình** cho bộ đo cục bộ, vì bản thử đơn giản của V2 chỉ đạt 0,77 (không có artifact), và MFCC rất yếu trên lỗi L2-ARCTIC (bài 7). Nếu không đạt thì bỏ bộ đo này, chỉ dựa vào nhãn của nguồn.
- Đây không phải cổng thứ ba cho P1 của V2. Kết quả mới phải ghi là câu hỏi mới, bằng chứng yếu hơn.

### R2. Mọi so sánh chính là ghép với ghép, kèm bộ sham đủ

| Bản | Trả lời câu hỏi |
|---|---|
| S0: tự ghép | quy trình có làm đổi điểm không |
| S1: **cùng âm**, lần đọc khác, **cùng lớp ngữ cảnh** | mức nền của việc thay một bản đọc; **đối chứng chính** |
| S2: cùng âm, **khác lớp ngữ cảnh** | phần do coarticulation sai |
| S3: ghép cùng âm ở **một vị trí khác** trong câu | phần do có vết ghép ở đâu đó |
| T: đổi âm, cùng lớp ngữ cảnh | hiệu ứng cần đo = T − S1 |

- "Lớp ngữ cảnh" là nhóm của âm trước và âm sau. Thiếu nguồn thì báo số ca bị loại, không nới lặng lẽ.
- Khi thay **ngữ cảnh**: giữ âm đích, thay bằng âm thật của cùng người; số chỗ nối và tổng thời lượng bị thay phải bằng nhau giữa các nhánh. Báo thêm im lặng và nhiễu như phân tích phụ; kết luận đổi theo cách thay thì ghi là phụ thuộc cách thay.
- **Căn cứ:** bài 13 (đối chứng cùng từ), bài 3 và 6 (im lặng, nhiễu), bài 8. **Chắc chắn: cao** cho S0 và S1; **trung bình** cho S2, S3 (suy luận).

### R3. Đo chỗ nối bằng vài thước đo vật lý, so với chỗ chuyển âm tự nhiên

- **Đo ở từng chỗ nối:** khoảng cách MFCC giữa hai khung sát chỗ nối; chênh F0 (chỉ khi hai bên hữu thanh); chênh năng lượng; bước nhảy mẫu; dải động ở < 60 Hz và sát Nyquist.
- **Phân phối tham chiếu:** ranh giới âm **tự nhiên**, cùng người nói, cùng cặp nhóm âm. Dưới 20 ranh giới thì lùi về cả bộ dữ liệu, có chuẩn hóa theo người nói (con số 20 là quy ước đề xuất).
- **Ngưỡng:** gộp thành **một** điểm lạ, chốt ở phân vị 95 trên người nói ngoài tập test. Nếu năm phép độc lập đều cắt ở 95% thì khoảng 23% chỗ nối tự nhiên bị loại oan.
- **Độ nhạy:** chạy lại với lọc thông cao 80–100 Hz trên mọi nhánh, và với nối mềm 5, 10, 20 ms khi độ dài âm cho phép.
- **Căn cứ:** bài 8, 10, 11. **Chắc chắn: cao** rằng cần đo; **cao** rằng qua ngưỡng không chứng minh chỗ nối không nghe thấy (tốt nhất 49,4% phát hiện ở 5% báo động giả).

### R4. Điều kiện quyết định là hai nhánh cân bằng về vết ghép

- Trước khi hệ MDD chấm, so T với S1 trên: các thước đo R3, tỉ lệ kéo giãn, độ dài, mức âm lượng, và điểm OOD.
- **Điểm OOD:** quỹ đạo khung của **WavLM** (không dùng XLS-R), lấy tại chỗ nối, tính theo phân vị của ranh giới tự nhiên. Thêm mức thay đổi ở phần **không bị sửa** so với bản gốc.
- Đạt khi khoảng tin cậy của chênh lệch, theo người nói, nằm trọn trong biên đã chốt trước. "Không có ý nghĩa thống kê" không phải là cân bằng. Không đạt thì ghép cặp lại theo vết ghép, hoặc chỉ báo mô tả.
- T vốn khác S1 về âm, nên một phần chênh ở chỗ nối là **thật**. Vì vậy báo thêm hiệu ứng trong nhóm con đã khớp vết ghép.
- **Căn cứ:** bài 7, 9. **Chắc chắn: trung bình.** Bằng chứng gốc là tiếng tổng hợp chèn vào tiếng thật, chưa phải thật với thật.

### R5. Không dùng bộ dự đoán chất lượng làm điều kiện đạt

| Thước đo | Vì sao không |
|---|---|
| UTMOS, DNSMOS, NISQA | Điểm cả câu; lỗi cục bộ làm dịch điểm chỗ khác; gần như không tương quan với lỗi âm vị ở các biến thể đã thử (bài 14, 16) |
| MOS theo khung | Thử ở 400–700 ms; bản cải tiến vẫn bỏ sót hơn nửa số đoạn (bài 14, 15) |
| PESQ, STOI | Cần bản gốc làm chuẩn, nên phạt chính thay đổi âm mà ta cố ý tạo ra; đoạn phân tích của STOI là 386 ms, dài hơn một âm (suy luận) |
| ASR cả câu, WER | Khôi phục từ ngữ cảnh (bài 4, 6) |

- Cho phép tối đa một chỗ dùng: báo UTMOS mô tả cho T và S1 để phát hiện hỏng hàng loạt. **Không** lọc, không chọn nguồn theo điểm.
- **Chắc chắn: cao** cho việc không dùng làm cổng; **trung bình** cho từng thước đo riêng, vì không tìm thấy bài đo đúng trường hợp này.

### R6. Khóa bảng kiểm bằng mẫu xấu, rồi mới chấm

- **Mẫu xấu cố ý**, mỗi loại báo riêng: cắt dán không nối mềm; lệch ranh giới 20–30 ms; sai mức âm lượng 6 dB; nguồn khác người nói; nguồn sai ngữ cảnh. Đây là các mức đề xuất. Báo tỉ lệ bắt được **từng loại**; loại nào không bắt được thì ghi là điểm mù.
- **Tỉ lệ nhận:** âm tự nhiên và S0 phải được nhận ở mức chốt trước (đề xuất ≥ 90%). Mọi ngưỡng lấy từ người nói ngoài tập test.
- **Thứ tự:** khóa mẫu, chạy bảng kiểm, khóa danh sách đạt, rồi mới chấm bằng hai hệ. Báo kết quả cả **có lọc và không lọc**; trái dấu thì không kết luận.
- **Căn cứ:** bài 2, 11, 15 và bài học V2 (mẫu xấu bị loại chủ yếu nhờ phép đo âm học). **Chắc chắn: cao** về nguyên tắc; các con số là quy ước.

## 6. Điều vẫn không thể kết luận khi không có người nghe

- Bản ghép nghe **tự nhiên**, hoặc chỗ nối **không nghe thấy được**.
- Người nghe sẽ **nhận ra q** sau khi ghép. Nhãn của nguồn chỉ đúng trong câu gốc của nó; cùng đoạn âm đặt vào ngữ cảnh khác có thể được nghe khác.
- Đây là **counterfactual ngữ âm hợp lệ**, hay điểm của hệ khớp với phán đoán của giáo viên.
- Kết quả không ý nghĩa là do hệ không dùng âm đích, vì bản ghép kém cũng cho kết quả như vậy.

**Câu được viết khi mọi điều kiện đạt:** "Khi thay âm đích bằng một đoạn thật có nhãn q của cùng người nói, điểm lỗi đổi nhiều hơn khi thay bằng một đoạn thật khác có nhãn p; hai nhánh đã cân bằng về các vết ghép đo được. Chưa có người nghe kiểm chứng."
