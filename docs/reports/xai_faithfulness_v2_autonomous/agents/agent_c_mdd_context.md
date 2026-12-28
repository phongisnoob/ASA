# Agent C: MDD, ngữ cảnh trong encoder SSL và cách đánh giá

Ngày 2026-12-28. Phạm vi: chỉ các bài làm đổi một quyết định thiết kế. Không khẳng định điều gì là mới. Không đề xuất việc nào cần người nghe hay người gán nhãn.

## 1. Kết quả cần đọc trước

Tài liệu gợi ra một câu hỏi mà các báo cáo Phase 0–5 chưa trả lời: AUC trong cùng một âm có loại hết phần "biết trước câu đọc" không? Tôi kiểm nhanh trên bản ghi điểm Phase 4 có sẵn (EpaDB test, bản sạch, CPU). **Câu trả lời là không.**

Bộ đoán "không âm thanh" dưới đây chỉ đếm tỉ lệ lỗi trên EpaDB dev, theo âm đích và hai âm kề. Nó không nhận âm thanh, nhưng chuỗi âm chuẩn của nó có thể đã phụ thuộc bản thu (xem giới hạn 2).

| Hệ | AUC trong từng người nói | AUC cùng một âm, trọng số theo cặp | AUC cùng một âm, trọng số theo số lỗi |
|---|---|---|---|
| Chỉ biết âm đích | 0,853 [0,827; 0,879] | 0,500 | 0,500 |
| **Âm đích và hai âm kề, không âm thanh** | **0,916 [0,900; 0,932]** | **0,803 [0,781; 0,825]** | **0,769 [0,745; 0,794]** |
| Vị trí trong câu, không âm thanh | 0,912 [0,897; 0,928] | 0,800 [0,774; 0,825] | 0,767 [0,730; 0,804] |
| DirectMD | 0,914 [0,894; 0,934] | 0,830 [0,803; 0,857] | 0,782 [0,728; 0,835] |
| 7c19bf8, điểm thô (`linear_l18`) | 0,765 [0,754; 0,775] | 0,683 [0,658; 0,708] | 0,659 [0,612; 0,706] |

Hiệu DirectMD trừ "vị trí trong câu": 0,002 [−0,007; 0,010] với AUC; 0,031 [−0,000; 0,061] với cùng một âm theo cặp; 0,014 [−0,040; 0,069] theo số lỗi. Ngoặc vuông là khoảng t 95% theo 10 người nói.

**Phần lớn lợi thế này đến từ câu trùng.** Khi tỉ lệ lỗi chỉ được học từ các câu *khác* trong dev, bộ đoán "âm đích và hai âm kề" tụt còn AUC 0,852 [0,828; 0,876] và 0,568 [0,544; 0,592] trong cùng một âm.

Điều này **có nghĩa**: với cách chia hiện tại, AUC của DirectMD không chứng minh được phần nào do nghe. **Không có nghĩa** DirectMD không nghe: Phase 3 cho thấy bỏ âm đích làm mất 3,36 logit khoảng cách, và hai hệ có AUC bằng nhau vẫn có thể dùng thông tin khác nhau.

Giới hạn của phép kiểm:
1. Hậu nghiệm, trên test đã mở, chưa ai soát lại. Code nằm ngoài repo: `C:/Users/doans/AppData/Local/Temp/claude/s/876522451058/scratchpad/agentc/prior.py`. Cần viết lại, có test, trước khi trích dẫn.
2. Chuỗi âm chuẩn của cùng một câu không cố định: 39 trong 67 câu có hơn một chuỗi, và 28% số bản thu không dùng chuỗi phổ biến nhất. Nếu biến thể được chọn dựa trên âm thanh hay nhãn, bộ đoán không hoàn toàn "không âm thanh". Chỉ trên các bản thu dùng chuỗi phổ biến nhất, kết quả vẫn thế: 0,920 so với DirectMD 0,918. Nguồn gốc biến thể tôi chưa truy.
3. Tái lập được số đã công bố: DirectMD 0,914 và 0,830; 7c19bf8 0,765 và 0,683. Mốc "chỉ biết âm đích" ra 0,853 thay vì 0,851 vì tôi dùng bảng đếm, không dùng hồi quy logistic.

## 2. Các bài đã đọc

"Đọc" = đọc bản PDF đã trích chữ, trừ khi ghi khác. DOI đã đối chiếu với Crossref, trừ khi ghi khác.

### A. Dữ liệu và giao thức

**1. L2-ARCTIC: A Non-Native English Speech Corpus.** Zhao, Sonsaat, Silpachai, Lucic, Chukharev-Hudilainen, Levis, Gutierrez-Osuna. Interspeech 2018, đã xuất bản. DOI 10.21437/Interspeech.2018-1110 (in trên bài). https://www.isca-archive.org/interspeech_2018/zhao18b_interspeech.pdf
- Dữ liệu: bản đầu có 10 người nói, 5 tiếng mẹ đẻ, **chưa có tiếng Việt**; đọc câu CMU ARCTIC. Mỗi người khoảng 150 câu gán nhãn: 100 câu chung và 50 câu chọn theo khó khăn của tiếng mẹ đẻ.
- Kết quả liên quan: ba người gán nhãn; script kiểm nhất quán. Phần đã đọc không báo độ đồng thuận.
- Hạn chế: câu trùng giữa người nói là do thiết kế; 50 câu riêng làm tỉ lệ lỗi phụ thuộc cách chọn câu.
- **Đổi quyết định:** chia theo người nói không đủ để tách lời đọc; phải khai báo trùng câu trên cả L2-ARCTIC.
- Đã đọc: tóm tắt, mục 1–4. Chưa đọc phần thí nghiệm MDD.

**2. EpaDB: a database for development of pronunciation assessment systems.** Vidal, Ferrer, Brambilla. Interspeech 2019, đã xuất bản. DOI 10.21437/Interspeech.2019-1839. https://www.isca-archive.org/interspeech_2019/vidal19_interspeech.pdf
- Dữ liệu: 50 người Argentina, 3.200 bản thu, 64 câu ngắn soạn để nhấn vào âm khó.
- Kết quả: tỉ lệ đọc không bản ngữ trải từ 0% đến 84,9% tùy âm. Kappa giữa hai người gán nhãn, ở các âm đủ dữ liệu, chỉ 0,07–0,57. Nhãn được so với bản chuẩn **khớp nhất** trong nhiều biến thể.
- Hạn chế: kappa tính trên 200 câu; nhiều âm quá ít lỗi để ước lượng.
- **Đổi quyết định:** (a) tên âm dự đoán lỗi mạnh là tính chất của bộ dữ liệu, nên mốc không âm thanh là bắt buộc; (b) không diễn giải chênh lệch nhỏ ở từng âm, vì nhãn có trần nhiễu; (c) phải kiểm việc chọn biến thể chuẩn.
- Đã đọc: tóm tắt, mục 1–3.3.

**3. A Transfer Learning Approach for Pronunciation Scoring.** Sancinetti, Vidal, Bonomi, Ferrer. ICASSP 2022, đã xuất bản. DOI 10.1109/ICASSP43922.2022.9747727; arXiv 2111.00976. https://arxiv.org/abs/2111.00976
- Mô hình: TDNN-F huấn luyện ASR, thay lớp cuối bằng một nút cho mỗi âm; so với GOP.
- Giao thức: EpaDB **30 người dev, 20 người test**; 6-fold theo người trên dev; ngưỡng riêng từng âm chọn trên dev (ActCost) so với chọn trên test (MinCost); **bỏ các âm có dưới 50 ca ở lớp ít hơn**; lấy trung bình theo âm.
- Kết quả: ActCost tốt hơn GOP 20%; với đa số âm, ActCost cách MinCost không quá 10%.
- Hạn chế: bài không bàn việc cùng 64 câu xuất hiện ở cả dev và test.
- **Đổi quyết định:** báo theo từng âm, ngưỡng chọn trên dev, tách sai số do ngưỡng khỏi sai số do điểm.
- Đã đọc: toàn văn, bản arXiv v2.

**4. Mispronunciation detection using self-supervised speech representations.** Vidal, Riera, Ferrer. SLaTE 2023, đã xuất bản. DOI 10.21437/SLaTE.2023-15; arXiv 2307.16324. https://arxiv.org/abs/2307.16324
- Mô hình: WavLM+, WavLM Large, HuBERT, LightHuBERT, TDNN-F; lớp tuyến tính, một nút cho mỗi âm chuẩn. Gần 7c19bf8 và DirectMD nhất trong các bài đã đọc.
- Giao thức: EpaDB 30/20 người; L2-ARCTIC để riêng 4 người tiếng Tây Ban Nha; 1−AUC và cost **trung bình theo âm**, bỏ âm dưới 50 ca lớp ít hơn; **bootstrap theo người nói**.
- Kết quả: học trực tiếp nhiệm vụ tốt hơn học nhận dạng âm (1−AUC trên EpaDB 0,17 so với 0,33 với WavLM+). Các encoder gần như ngang nhau. Tinh chỉnh encoder không hơn rõ.
- Hạn chế: không có mốc không âm thanh; không bàn trùng câu.
- **Đổi quyết định:** trung bình AUC theo âm vốn đã loại lợi thế từ *tên âm*, nên dùng làm thước đo chính cạnh AUC gộp. Không so trực tiếp số của ta với 0,17: khác cách chia, khác tập âm.
- Đã đọc: toàn văn, bản arXiv.

**5. Phone-level pronunciation scoring and assessment for interactive language learning.** Witt, Young. Speech Communication 30, 95–108, 2000, đã xuất bản. DOI 10.1016/S0167-6393(99)00044-8. https://mi.eng.cam.ac.uk/~sjy/papers/wiyo00.pdf
- Mô hình: GOP trên HMM; 10 học viên, sáu người chấm.
- Kết quả: ngưỡng riêng từng âm cho thống kê từ chối gần người chấm hơn; loại ngưỡng tốt nhất đặt theo **tần suất từ chối của người chấm ở từng âm**. Ngưỡng tối ưu cũng khác theo người nói.
- Hạn chế: rất ít người nói; hai người bị loại khỏi kết quả vì người chấm quá khác.
- **Đổi quyết định:** ngưỡng từng âm có thể chỉ mang tần suất lỗi của âm vào quyết định. Lợi ích của ngưỡng từng âm trong M4 không được tính là bằng chứng nghe tốt hơn.
- Đã đọc: mục 2–7; chưa đọc phần đầu mục 1.

### B. MDD ở mức đặc trưng âm vị

**6. Phonological-Level Mispronunciation Detection and Diagnosis.** Shahin, Ahmed. Interspeech 2024, tr. 307–311, đã xuất bản. DOI 10.21437/Interspeech.2024-2217. https://www.isca-archive.org/interspeech_2024/shahin24_interspeech.pdf
- Mô hình: wav2vec2-large-robust tinh chỉnh, 35 đặc trưng, loss SCTC-SB; so chuỗi đoán với chuỗi chuẩn.
- Giao thức: LibriSpeech, TIMIT, L2-ARCTIC; 18 người học, 6 người test (mỗi tiếng mẹ đẻ một người). FAR, FRR, DER.
- Kết quả: với 29 trong 34 cặp âm hay nhầm, có ít nhất một đặc trưng cho FAR thấp hơn mức âm vị.
- Hạn chế: đặc trưng tốt nhất của mỗi cặp dường như được chọn trên chính test; không có khoảng tin cậy; so FAR giữa hai đơn vị khác nhau.
- **Đổi quyết định:** nếu thêm đặc trưng âm vị, chọn đặc trưng **trước**, trên dev; không báo "tốt nhất trong 35".
- Đã đọc: toàn văn.

**7. Phonological level wav2vec2-based Mispronunciation Detection and Diagnosis method.** Shahin, Epps, Ahmed. Speech Communication 173, 103249, 9/2025, đã xuất bản. DOI 10.1016/j.specom.2025.103249; bản trước arXiv 2311.07037. https://arxiv.org/abs/2311.07037
- Khác bài 6: thêm giọng nói tự phát (L2-Suitcase); vẫn 6 người test.
- Kết quả: lời tự phát khó hơn lời đọc theo kịch bản **dù cùng người nói**.
- Hạn chế: khác biệt đó trộn kiểu nói, độ dài câu và lời.
- **Đổi quyết định:** cùng người nói mà lời đổi thì kết quả đổi; kết quả trên câu quen không suy ra được cho lời khác.
- Đã đọc: chỉ các đoạn trích của arXiv 2311.07037 về dữ liệu, so sánh, ngưỡng và kết luận. **Không mở bản tạp chí**, nên không biết nó khác bản arXiv ở đâu.

**8. Using Phonological-Level Wav2Vec2 for Mandarin Automatic Mispronunciation Detection and Diagnosis.** Chen, Shahin, Ahmed. Interspeech 2026, tr. 3765–3769, đã xuất bản 27/9/2026. DOI 10.21437/Interspeech.2026-869; arXiv 2606.22022. https://www.isca-archive.org/interspeech_2026/chen26g_interspeech.html
- Mô hình: XLSR-53 tinh chỉnh; học trên Common Voice, test trên LATIC (**4 người nói**).
- Kết quả so với mô hình âm vị (FAR 9,97%, FRR 24,85%, DER 34,03%): bản Tone-CAT 8,15%, 26,34%, 27,86%; bản Tone-PT 8,79%, 27,34%, 26,05%. FAR và DER giảm nhưng FRR tăng.
- Hạn chế: không có khoảng tin cậy; mỗi cặp nhầm chỉ khoảng 53 ± 20 ca, và chính bài nói vài ca là đủ đổi FAR/FRR nhiều.
- **Đổi quyết định:** luôn báo FAR kèm FRR; bỏ đơn vị quá hiếm theo quy tắc đặt trước, như bài này làm. Không dùng bài này để biện minh cho kết luận từ 4 người nói.
- Đã đọc: tóm tắt đến mục 4, bản arXiv v1; chưa đối chiếu với bản ISCA.

**9. Mispronunciation detection and diagnosis based on large language models.** Xie, Zhong, Lan, Dong. Computer Speech & Language 99, 101942, đã xuất bản. DOI 10.1016/j.csl.2026.101942; OpenAlex ghi 10/1/2026, số in 7/2026. https://doi.org/10.1016/j.csl.2026.101942
- Theo tóm tắt: tinh chỉnh Whisper để phát hiện lỗi; LLM viết phản hồi từ đặc trưng cấu âm; G-Score 0,52 so với 0,54.
- **Đổi quyết định:** không. Chỉ nên trích cho hướng phản hồi bằng LLM, không trích cho giao thức đánh giá.
- Đã đọc: **chỉ tóm tắt, qua bản diễn lại từ OpenAlex.** Toàn văn không mở được (nhà xuất bản và kho Radboud trả 403, bản OpenAlex trả 401). Chưa biết dữ liệu và cách chia.

### C. Âm chuẩn làm đầu vào

**10. Explore Wav2vec 2.0 for Mispronunciation Detection.** Xu, Kang, Cao, Lin, Ma. Interspeech 2021, tr. 4428–4432, đã xuất bản. DOI 10.21437/Interspeech.2021-777. https://www.isca-archive.org/interspeech_2021/xu21k_interspeech.pdf
- Mô hình: wav2vec 2.0 tinh chỉnh; âm chuẩn chọn nút đầu ra; max-pooling trong đoạn căn chỉnh. Cùng kiểu điều kiện hóa với bài 4.
- Giao thức: L2-ARCTIC; 18 học, 2 chọn mô hình, 4 test (NJS, TLV, TNI, ZHAA).
- Kết quả: F1 0,610, so với 0,583 của LPP. Dịch đoạn căn chỉnh 50% hoặc co giãn 0,8–1,2 lần **không đổi kết quả đáng kể**; tác giả gắn điều đó với vùng nhìn rộng của self-attention.
- Hạn chế: không khoảng tin cậy; không có mốc chỉ biết âm chuẩn; phép dịch chỉ mô tả bằng lời.
- **Đổi quyết định:** không coi "đoạn căn chỉnh" là vùng bằng chứng. Phép kiểm khung phải đổi âm thanh đầu vào, không chỉ đổi khung được gộp.
- Đã đọc: tóm tắt, mục 1–4.2, Bảng 2.

**11. Beyond Acoustic Sparsity and Linguistic Bias: A Prompt-Free Paradigm for MDD.** Geng, Yang, Chen, Sun, Saito, Minematsu. Interspeech 2026, tr. 2282–2291, đã xuất bản. DOI 10.21437/Interspeech.2026-711; arXiv 2604.22133. https://arxiv.org/abs/2604.22133
- Mô hình: WavLM Large và bộ giải mã; phân tích riêng với LLaMA được cho thêm âm chuẩn.
- Giao thức: L2-ARCTIC, 6 người test chuẩn, 900 câu; thêm SO762 và ERJ.
- Kết quả: đưa âm chuẩn vào lời nhắc làm F1 giảm từ 56,87% xuống 40,52% và FAR tăng từ 40,92% lên 71,17%. Khi chỉ dùng phần ngôn ngữ để giải mã, F1 còn 36,83%.
- Hạn chế: kết luận cho LLM sinh chuỗi âm, không phải head phân loại như DirectMD; không khoảng tin cậy trong phần đã đọc.
- **Đổi quyết định:** thêm nhánh "chỉ lời, không âm thanh" làm mốc cho mọi hệ được cho biết âm chuẩn. Không suy ra rằng DirectMD cũng bị thiên lệch theo cùng chiều.
- Đã đọc: tóm tắt đến mục 6.5, bản arXiv v1.

### D. Ngữ cảnh và lớp trong encoder SSL

**12. Self-Supervised Speech Models Encode Phonetic Context via Position-dependent Orthogonal Subspaces.** Choi, Yeo, Cho, Mortensen, Harwath. arXiv 2603.12642, 3/2026. **Preprint**, trang arXiv ghi "Submitted to Interspeech 2026"; tôi không tìm thấy bản xuất bản trên Crossref. https://arxiv.org/abs/2603.12642
- Mô hình và dữ liệu: wav2vec 2.0, HuBERT, WavLM bản Large; TIMIT, VoxAngeles; phép cộng trừ vector đặc trưng.
- Kết quả: một khung ở giữa âm chứa thông tin về âm hiện tại và cả âm trước, âm sau, ở các không gian con gần vuông góc; rõ hơn ở lớp sau.
- Hạn chế: không có XLS-R; giọng bản ngữ; wav2vec 2.0 cho kết quả yếu hơn WavLM; không đo trên MDD.
- **Đổi quyết định:** vector gộp trong đoạn âm đích **không** là bằng chứng riêng của âm đích. Head có thể nhận ra âm kề, tức nhận ra vị trí trong câu, chỉ từ đoạn đó.
- Đã đọc: tóm tắt đến mục 4.2.

**13. Effective Context in Neural Speech Models.** Meng, Goldwater, Tang. Interspeech 2025, tr. 246–250, đã xuất bản. DOI 10.21437/Interspeech.2025-1932; arXiv 2505.22487. https://arxiv.org/abs/2505.22487
- Phương pháp: cắt bớt đầu vào, và Jacobian; HuBERT, wav2vec 2.0, WavLM bản base.
- Kết quả: ảnh hưởng giảm nhanh khi xa khung giữa. Với HuBERT, lỗi probe âm vị gần như không đổi khi cửa sổ đạt 2 giây; khoảng cách L2 thì cần 4 giây.
- Hạn chế: không có XLS-R; giọng đọc bản ngữ.
- **Đổi quyết định:** ngưỡng "gần ≤ 100 ms" của Phase 3 ngắn hơn nhiều so với cỡ ngữ cảnh này. Nên thêm phép cắt cửa sổ thật quanh âm đích (ví dụ ±0,1, 0,2, 0,4, 1, 2 giây).
- Đã đọc: tóm tắt đến mục 5.

**14. Leveraging Allophony in Self-Supervised Speech Models for Atypical Pronunciation Assessment.** Choi, Yeo, Chang, Watanabe, Mortensen. NAACL 2025, tr. 2613–2628, đã xuất bản. DOI 10.18653/v1/2025.naacl-long.132; arXiv 2502.07029. https://arxiv.org/abs/2502.07029
- Mô hình: **XLS-R-300M** và WavLM Large đóng băng, từng lớp; GMM theo âm. Có L2-ARCTIC và speechocean762.
- Kết quả: đặc trưng của XLS-R chứa nhiều thông tin về âm xung quanh hơn MFCC và Mel. Trên L2-ARCTIC, tương quan Kendall với nhãn lỗi từng âm thấp: cao nhất là NN-GoP với XLS-R, 0,312; phương pháp của bài đạt 0,152 với XLS-R và 0,182 với WavLM.
- Hạn chế: phần âm xung quanh đo trên giọng bản ngữ (TORGO); báo lớp tốt nhất, dường như chọn trên test.
- **Đổi quyết định:** đây là bằng chứng trực tiếp trên đúng encoder ta dùng rằng đặc trưng mang thông tin âm kề. Lớp phải chọn trên dev, không lấy lớp tốt nhất trên test.
- Đã đọc: tóm tắt đến mục 4.2, vài đoạn phụ lục A–C.

### E. Trùng câu, ít người nói, điều chỉnh theo biến

**15. Rethinking End-to-End Evaluation of Decomposable Tasks: A Case Study on Spoken Language Understanding.** Arora, Ostapenko, Viswanathan, Dalmia, Metze, Watanabe, Black. Interspeech 2021, tr. 1264–1268, đã xuất bản. DOI 10.21437/Interspeech.2021-1537; arXiv 2106.15065. https://arxiv.org/abs/2106.15065
- Dữ liệu: Fluent Speech Commands. Bản chia gốc tách người nói, nhưng **100% lời test đã có khi học** (giống EpaDB của ta).
- Kết quả: hệ tốt nhất đạt 99,1% trên bản gốc, 94,2% khi người nói mới và 88,2% khi lời mới; hệ không pretrain tụt từ 96,8% xuống 78,1%. Các hệ gần như ngang nhau trên bản gốc tách ra tới 10 điểm.
- Hạn chế: nhiệm vụ hiểu ý định, không phải phát âm; mức giảm không chuyển thẳng sang MDD.
- **Đổi quyết định:** cần hai phép đo riêng: người mới và lời mới.
- Đã đọc: tóm tắt đến mục 4.4.

**16. Statistical Testing on ASR Performance via Blockwise Bootstrap.** Liu, Peng. Interspeech 2020, tr. 596–600, đã xuất bản. DOI 10.21437/Interspeech.2020-1338; arXiv 1912.09508. https://arxiv.org/abs/1912.09508
- Kết quả: khi 30 câu trong một khối tương quan 0,4, khoảng 95% của bootstrap theo câu chỉ phủ 41,2%; bootstrap theo khối phủ 95,9%.
- Hạn chế: lý thuyết cần số khối lớn; mô phỏng dùng 100–600 khối, dữ liệu thật 135–235. **Không** chứng minh gì cho 10 người nói. Bài cũng nêu câu giống nhau là một nguồn tương quan.
- **Đổi quyết định:** không dùng bootstrap theo câu để nói về người nói mới.
- Đã đọc: gần toàn văn; không đọc phụ lục.

**17. Bootstrap-Based Improvements for Inference with Clustered Errors.** Cameron, Gelbach, Miller. Review of Economics and Statistics 90(3), 414–427, 2008, đã xuất bản (chi tiết tạp chí lấy từ RePEc). Bản làm việc NBER t0344, DOI 10.3386/t0344. https://www.nber.org/papers/t0344
- Kết quả (mô phỏng, mức danh nghĩa 5%, 10 cụm, Bảng 2): bootstrap cặp theo cụm lấy sai số chuẩn bác bỏ sai 12,2%; bản percentile hiệu chỉnh (BCA) 10,6%; bootstrap-t kiểu wild 6,2%. Với 5 cụm: 15,2%, 16,1%, 5,4%.
- Hạn chế: cho hồi quy trong kinh tế, không phải AUC; bài không xét phép đổi dấu chính xác.
- **Đổi quyết định:** với 10 người nói, bootstrap theo người nói kiểu percentile dễ cho khoảng quá hẹp. Giữ khoảng t và đổi dấu chính xác đang dùng.
- Đã đọc: tóm tắt, Bảng 2–3 và vài đoạn, trong bản làm việc UC Davis 06-21 (2006). Bảng trích ra bị lệch cột, tôi ghép lại hàng theo số thứ tự phương pháp. Chưa đọc bản tạp chí.

**18. Adjusting for covariate effects on classification accuracy using the covariate-adjusted ROC curve.** Janes, Pepe. Biometrika 96(2), 371–382, 2009, đã xuất bản. DOI 10.1093/biomet/asp002 (lấy từ kết quả tìm kiếm, chưa đối chiếu Crossref). https://pmc.ncbi.nlm.nih.gov/articles/PMC3371718
- Kết quả: ROC điều chỉnh theo biến là trung bình các ROC trong từng mức của biến, **trọng số theo phân bố của ca bệnh** (ở đây: ca lỗi). ROC gộp không đo được khả năng phân biệt khi biến đã bằng nhau.
- Hạn chế: ví dụ y sinh; ước lượng kém khi ít mẫu.
- **Đổi quyết định:** AUC cùng một âm là cách làm có cơ sở, nhưng code hiện tại nhân trọng số theo **số cặp** (lỗi × đúng), nên nghiêng về âm phổ biến. Với DirectMD, đổi trọng số làm 0,830 thành 0,782. Phải chọn trọng số trước và báo cả hai.
- Đã đọc: **qua bản tóm tắt do công cụ tải trang tạo ra**, không đọc trực tiếp toàn văn.

## 3. Khuyến nghị

| # | Khuyến nghị | Bằng chứng | Độ chắc |
|---|---|---|---|
| 1 | **Thêm mốc không âm thanh học trên dev: âm đích cùng hai âm kề, và vị trí trong câu.** Mọi phát biểu "hệ nghe được" phải dựa trên phần hơn mốc này, không phải hơn 0,5 hay 0,851. Đồng thời truy nguồn các biến thể chuỗi âm chuẩn. | Mục 1; bài 2, 11, 12, 14 | Cao là cần; vừa về con số chính xác |
| 2 | **Đánh giá lại với câu mới.** Gộp 20 người dev và test, chia chéo sao cho cả người nói lẫn câu của phần test đều vắng khi học head, chọn lớp và chọn ngưỡng. Báo cạnh bản "người mới, câu quen". Vì test đã mở, gọi đây là phân tích thăm dò. Encoder M3 cũng đã học trên EpaDB với gần như cùng bộ câu (99% bản thu test có câu trùng), nên với 7c19bf8 việc chia lại head **không** loại hết trùng câu. | Mục 1 (mốc tụt 0,916 → 0,852 khi câu mới); bài 1, 7, 15; `split_audit.json` | Cao là cần; chưa biết DirectMD giảm bao nhiêu |
| 3 | **Dùng AUC cùng một âm làm thước đo chính, có quy tắc cho âm hiếm.** Báo ba trọng số: theo cặp, theo số lỗi, đều cho mỗi âm. Bản "đều" chỉ tính âm đủ số ca đặt trước; các âm còn lại gộp thành một nhóm, không bỏ im lặng. Trên EpaDB test, số âm có ít nhất 50/20/10 ca ở cả hai lớp là 4/10/19 trong 39, chứa 39%/79%/93% số lỗi. Ngưỡng 50 của Vidal quá chặt cho 10 người; đề nghị 20 làm chính, 10 làm phép kiểm nhạy. | Bài 3, 4, 8, 18; đếm trên bản ghi | Cao cho thước đo; vừa cho mốc 20 (là lựa chọn, không có bài nào chứng minh) |
| 4 | **Thêm so sánh cùng một vị trí trong cùng câu,** giữa người đọc sai và người đọc đúng, làm phép phụ. Có 277 vị trí, 549 lỗi, 1.305 cặp dùng được. Phép này loại hẳn lợi thế từ lời đọc. DirectMD đạt khoảng 0,70. Vì cặp lấy giữa hai người nói, khác biệt mức điểm giữa người nói lẫn vào; cần báo thêm bản đã trừ mức riêng từng người, và tính bất định theo người nói. | Bài 15, 18; tính trên bản ghi | Vừa |
| 5 | **Giữ người nói làm đơn vị thống kê.** Báo điểm từng người, khoảng t và đổi dấu chính xác; không dùng bootstrap theo câu, cũng không dùng percentile bootstrap theo 10 người làm kết quả chính. Với 10 người, p nhỏ nhất của đổi dấu hai phía là 0,002; với 4 người là 0,125, nên L2-ARCTIC tiếng Việt chỉ mô tả. "p lớn" ghi là chưa kết luận được. | Bài 16, 17; tính trực tiếp 2/2^n | Cao |
| 6 | **Không gọi vector gộp trong đoạn âm đích là "bằng chứng tại chỗ".** Tách ba phần: mốc không âm thanh, âm thanh đã cắt cửa sổ quanh âm đích rồi mới đưa vào encoder, và cả câu. Tăng cửa sổ dần đến 2 giây mỗi bên. Âm thanh bị cắt là đầu vào lạ với encoder, nên cần đối chứng cắt ở vị trí khác. | Bài 10, 12, 13, 14; Phase 3 | Vừa: đa số bài không thử XLS-R, không bài nào thử DirectMD |

**Thứ tự nên làm:** 1 và 3 (CPU, dùng bản ghi có sẵn), rồi 2 (học lại head), rồi 4 và 6.

## 4. Chưa làm được

- Không tìm thấy bài nào đo trực tiếp ảnh hưởng của trùng câu lên MDD ở mức âm vị, hoặc báo mốc "chỉ biết âm chuẩn" trên EpaDB hay L2-ARCTIC. Đây là kết quả của vài lượt tìm, **không** phải bằng chứng là chưa ai làm.
- Không tìm thấy hướng dẫn riêng cho đánh giá tiếng nói với dưới 10 người nói; bài 17 là bằng chứng mượn từ kinh tế lượng.
- Bài 9 chưa đọc toàn văn; bài 7 chưa đọc bản tạp chí; bài 18 chỉ đọc qua bản tóm tắt.
