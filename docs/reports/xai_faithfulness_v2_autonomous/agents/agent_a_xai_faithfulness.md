# Agent A: độ trung thực của giải thích và quyền im lặng

Ngày 2026-12-28. Tổng quan tài liệu, không chạy thí nghiệm mới. "Hai hệ" là DirectMDHead (biết âm đích) và 7c19bf8 (head tuyến tính ở tầng 18), cùng dùng XLS-R 300M đóng băng.

## 1. Câu hỏi và trả lời ngắn

**Câu hỏi:** tài liệu về độ trung thực của giải thích và về quyền im lặng yêu cầu đổi gì trong thiết kế hiện tại, khi không có người nghe và mỗi phần chỉ có 10 người nói?

- Kết quả Phase 1 (IG đổi theo baseline, kém ổn định) khớp với tài liệu, kể cả tài liệu về tiếng nói. Thêm biến thể IG khó giải quyết được gốc vấn đề.
- Phép còn thiếu lớn nhất là **bài kiểm có đáp án biết trước**: cài một dấu hiệu vào âm thanh, rồi xem phương pháp có tìm ra không. Phép này không cần người nghe.
- Phép bỏ vùng của Phase 3 là hướng đúng, nhưng cần kiểm xem kết quả đến từ thông tin bị mất hay từ việc âm thanh trở nên lạ.
- AUGRC là lựa chọn đúng. Cần báo thêm phần tối thiểu không thể giảm, và kết quả theo nhóm.
- Với 10 người nói, conformal không thể bảo đảm mức rủi ro dưới khoảng 9,1% cho người nói mới (mục 5, R5).

## 2. Sáu khái niệm không được dùng lẫn

| Khái niệm | Câu hỏi | Trong dự án | Không suy ra được |
|---|---|---|---|
| Explainability | Người dùng có hiểu và dùng được không? | Chưa đo; cần người học | Phương pháp trung thực |
| Faithfulness | Giải thích có khớp với cách model hoạt động không? | Comprehensiveness, Sufficiency, bỏ vùng | Model đúng về ngữ âm |
| Sensitivity | Model hay bản đồ có đổi khi đầu vào, trọng số, nhãn đổi không? | Phase 1: đổi trọng số, đổi nhãn | Trung thực: nhiễu ngẫu nhiên cũng "nhạy" |
| Robustness | Bản đồ có giữ nguyên khi đổi nhỏ không? | Phase 1: nhiễu 30 dB, dời 100 ms | Trung thực: bản đồ hằng số cũng rất bền |
| Localisation | Attribution có rơi vào âm đích không? | H3 của Phase 1 | Trung thực: model có thể thật sự dùng ngữ cảnh |
| Causal inference | Can thiệp lên X làm Y đổi bao nhiêu? | Chỉ ở mức **đầu vào → điểm của model** | Nguyên nhân của lỗi phát âm ngoài đời |

Trong Bilodeau và cs., "sensitivity" còn có nghĩa là độ nhạy của kiểm định thống kê. IG cũng có tiên đề tên "Sensitivity". Cần ghi rõ đang dùng nghĩa nào.

## 3. Cách đọc

Ký hiệu ở cột "đã đọc" của mục 4:

- **[V]**: tôi đọc trực tiếp văn bản trích từ PDF. Phần không liệt kê là phần chưa đọc.
- **[T]**: đọc qua công cụ tải trang, công cụ này trả về **bản tóm tắt** toàn văn chứ không phải nguyên văn. Độ chắc thấp hơn; cần mở lại bản gốc trước khi trích số vào bài báo.

Mọi bài ở 4.1 và 4.2 đều đã đăng ở hội nghị hoặc tạp chí có bình duyệt, trừ A2 là bài workshop. Nơi đăng được đối chiếu với trang nhà xuất bản, Crossref hoặc ghi chú của tác giả trên arXiv; riêng Jones và Ding theo dòng ghi trong chính PDF. Tôi đọc bản arXiv, có thể khác bản đã đăng.

## 4. Các bài

### 4.1. Kiểm tra attribution và độ trung thực

**A1. Sanity Checks for Saliency Maps.** Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim. NeurIPS 2018. arXiv:1810.03292. <https://arxiv.org/abs/1810.03292>

| | |
|---|---|
| Model, dữ liệu | Inception v3 trên ImageNet; CNN, MLP trên MNIST và Fashion-MNIST |
| Cách làm | Khởi tạo lại trọng số từ tầng trên xuống hoặc từng tầng; huấn luyện lại với nhãn hoán vị. Đo bằng Spearman có và không lấy trị tuyệt đối, SSIM, HOG |
| Kết quả | Gradient và GradCAM nhạy với trọng số; Guided Backprop gần như không đổi khi đổi tầng trên. IG trông vẫn giống bằng mắt, nhưng tương quan có dấu mất nhanh |
| Giới hạn | Chỉ hai phép thử, chủ yếu ảnh. Đạt không có nghĩa là trung thực |
| Đổi quyết định | Luôn báo cả bản có dấu và bản trị tuyệt đối khi đổi trọng số hay nhãn |
| Đã đọc | [T] toàn văn, bản ar5iv |

**A2. Revisiting Sanity Checks for Saliency Maps.** Yona, Greenfeld. **Workshop** XAI4Debugging tại NeurIPS 2021. arXiv:2110.14297. <https://arxiv.org/abs/2110.14297>

| | |
|---|---|
| Model, dữ liệu | CNN trên MNIST biến đổi; ResNet18 trên cặp ảnh ghép từ TinyImageNet |
| Cách làm | Coi bài toán là biến gây nhiễu; tạo bài toán mà vùng đúng đã biết, rồi so model đã học với model ngẫu nhiên |
| Kết quả | Trên bài toán tự tạo, cả gradient thường và Guided Backprop đều phân biệt được hai model. Kết luận cũ một phần do bài toán |
| Giới hạn | Chỉ hai phương pháp, minh họa bằng vài hình, không có thống kê lớn |
| Đổi quyết định | H3 của Phase 1 (tập trung hơn model ngẫu nhiên) không đủ để chê hay khen IG: model ngẫu nhiên cũng có thể nhìn vào âm đích vì kiến trúc và vị trí cửa sổ |
| Đã đọc | [V] toàn bộ thân bài, không đọc phụ lục |

**A3. Shortcomings of Top-Down Randomization-Based Sanity Checks for Evaluations of Deep Neural Network Explanations.** Binder, Weber, Lapuschkin, Montavon, Müller, Samek. CVPR 2023. doi:10.1109/CVPR52729.2023.01549, arXiv:2211.12486. <https://arxiv.org/abs/2211.12486>

| | |
|---|---|
| Model, dữ liệu | VGG-16, ResNet, DenseNet, EfficientNet trên ảnh ImageNet |
| Cách làm | So thứ hạng theo phép đổi trọng số với thứ hạng theo phép che vùng; chứng minh lý thuyết |
| Kết quả | Hai thứ hạng mâu thuẫn. Bản đồ nhiễu đạt điểm rất tốt ở phép đổi trọng số. Kết nối tắt giữ lại một phần tín hiệu, nên bản đồ trung thực vẫn giống một phần |
| Giới hạn | Phần lớn về SSIM và mạng ReLU; Transformer cho tiếng nói chưa thử |
| Đổi quyết định | Chỉ dùng phép đổi trọng số như câu hỏi có/không. Không xếp hạng phương pháp hay hai hệ bằng Spearman 0,43 so với 0,39. Phần giống còn lại 0,20–0,26 không tự nó là lỗi, vì Transformer cũng có kết nối tắt |
| Đã đọc | [V] mục 1–4.3 và phần đầu mục 5 |

**A4. Axiomatic Attribution for Deep Networks.** Sundararajan, Taly, Yan. ICML 2017, PMLR 70:3319–3328. arXiv:1703.01365. <https://proceedings.mlr.press/v70/sundararajan17a.html>

| | |
|---|---|
| Model, dữ liệu | Model ảnh, văn bản và hóa học |
| Cách làm | Đặt tiên đề, suy ra IG; đánh giá chủ yếu bằng ví dụ |
| Kết quả | IG là phương pháp đường đi duy nhất giữ đối xứng. Baseline nên có điểm gần 0 và không mang tín hiệu; khoảng 20–300 bước, phải kiểm tổng |
| Giới hạn | Tác giả nói rõ họ chọn hướng tiên đề vì không phép đo thực nghiệm nào họ nghĩ ra tách được lỗi của phép xóa, của model và của phương pháp |
| Đổi quyết định | Kiểm tổng chỉ chứng tỏ tích phân đủ chính xác, không chứng tỏ baseline hợp lý. Phải báo điểm của model tại baseline: ở DirectMD, "im lặng" vẫn mang điểm nghi ngờ theo tên âm |
| Đã đọc | [V] cuối mục 3, mục 4, 5, đầu mục 6 |

**A5. Visualizing the Impact of Feature Attribution Baselines.** Sturmfels, Lundberg, Lee. Distill 2020. doi:10.23915/distill.00022. <https://distill.pub/2020/attribution-baselines/>

| | |
|---|---|
| Model, dữ liệu | Inception V4, 1.000 ảnh ImageNet phân loại đúng |
| Cách làm | So các baseline: hằng số, mờ, nhiễu đều, nhiễu Gauss, mẫu từ dữ liệu huấn luyện (expected gradients); xóa điểm ảnh hàng đầu |
| Kết quả | Không baseline nào tốt nhất. Thứ hạng đổi theo cách xóa; baseline mờ thắng khi phép xóa cũng làm mờ |
| Giới hạn | Tham số nhiễu chọn khá tùy ý; ảnh bị xóa nằm ngoài phân phối |
| Đổi quyết định | Không tìm "baseline đúng". Không chấm một phương pháp chỉ bằng phép xóa giống phép nó dùng: occlusion có lợi thế này ở Phase 1 |
| Đã đọc | [T] toàn văn |

**A6. Explaining by Removing: A Unified Framework for Model Explanation.** Covert, Lundberg, Lee. JMLR 22(209):1–90, 2021. arXiv:2011.14878. <https://www.jmlr.org/papers/v22/20-1316.html>

| | |
|---|---|
| Model, dữ liệu | LightGBM trên dữ liệu thu nhập; MNIST; dữ liệu ung thư vú |
| Cách làm | Mô tả mỗi phương pháp bằng ba lựa chọn: cách bỏ, đầu ra cần giải thích, cách tóm tắt. Thử 80 phương pháp |
| Kết quả | 26 phương pháp có sẵn nằm trong khung này. Điền giá trị mặc định lệch rõ so với các cách gần phân phối điều kiện |
| Giới hạn | Tác giả nghiêng về phân phối điều kiện, ngược với A7; ba bộ dữ liệu không có tiếng nói |
| Đổi quyết định | Mỗi con số bỏ vùng phải ghi đủ ba lựa chọn. Kết luận nào đổi dấu theo cách điền (H2 của Phase 3) là "phụ thuộc cách bỏ", không phải tính chất của model |
| Đã đọc | [V] mục 4.1–4.2, một phần 8.2, đầu mục 10, phần lớn mục 11 |

**A7. Feature relevance quantification in explainable AI: A causal problem.** Janzing, Minorics, Blöbaum. AISTATS 2020, PMLR 108:2907–2916. arXiv:1910.13413. <https://proceedings.mlr.press/v108/janzing20a.html>

| | |
|---|---|
| Model, dữ liệu | Hàm tuyến tính trên dữ liệu Gauss và dữ liệu cảm biến điện thoại |
| Cách làm | Coi đầu vào là nguyên nhân của đầu ra model, rồi so lấy trung bình không điều kiện với có điều kiện |
| Kết quả | Trung bình có điều kiện gán giá trị khác 0 cho đặc trưng model không dùng; trung bình không điều kiện thì không |
| Giới hạn | Chỉ hàm tuyến tính. Bài không nói gì về nhân quả ngoài đời |
| Đổi quyết định | Muốn hỏi "model dùng gì", thay vùng bằng nền lấy mẫu độc lập là hợp lý; không cần mạng sinh tiếng nói để điền. Được viết "can thiệp lên đầu vào model", không được viết "ngữ cảnh gây ra lỗi" |
| Đã đọc | [V] mục 1–4, phần còn lại của kết luận |

A6 và A7 **không đồng ý** với nhau về cách bỏ. Đây là khác biệt về câu hỏi (thông tin trong dữ liệu, hay hành vi của hàm). Dự án đang hỏi câu thứ hai.

**A8. A Consistent and Efficient Evaluation Strategy for Attribution Methods (ROAD).** Rong, Leemann, Borisov, Kasneci G., Kasneci E. ICML 2022, PMLR 162:18770–18795. arXiv:2202.00449. <https://proceedings.mlr.press/v162/rong22a.html>

| | |
|---|---|
| Model, dữ liệu | ResNet-18 trên CIFAR-10; ResNet-50 trên Food-101 |
| Cách làm | So xóa từ quan trọng nhất với xóa từ kém nhất, có và không huấn luyện lại; điền bằng nội suy tuyến tính có nhiễu |
| Kết quả | **Hình dạng vùng bị xóa** tự làm lộ nhãn. Với cách điền cố định, hai thứ tự xóa cho hạng gần như không liên quan (Spearman khoảng 0); điền khó nhận ra hơn thì lên khoảng 0,6 |
| Giới hạn | Chỉ ảnh; trên Food-101 kết quả yếu hơn |
| Đổi quyết định | Kiểm xem chỗ khoét có dễ bị nhận ra không, và luôn báo cả bỏ lẫn giữ. Độ dài âm đích có thể tự mang thông tin nhãn |
| Đã đọc | [T] gần toàn văn, bản ar5iv, thiếu khoảng 2.500 ký tự cuối |

**A9. F-Fidelity: A Robust Framework for Faithfulness Evaluation of Explainable AI.** Zheng, Shirani, Chen, Lin, Cheng, Guo, Luo. ICLR 2025 (theo ghi chú của tác giả trên arXiv). arXiv:2410.02970. <https://arxiv.org/abs/2410.02970>

| | |
|---|---|
| Model, dữ liệu | ResNet, ViT; LSTM, CNN, Transformer; ảnh, chuỗi thời gian, văn bản |
| Cách làm | Tinh chỉnh model một lần với mặt nạ ngẫu nhiên, không phụ thuộc phương pháp giải thích; khi chấm thì giới hạn lượng bị bỏ. Đáp án là chuỗi giải thích bị thêm nhiễu dần |
| Kết quả | Khôi phục thứ hạng đúng tốt hơn Fidelity và ROAR trên ảnh, chuỗi thời gian; với văn bản thì gần như ngang |
| Giới hạn | Phải tinh chỉnh, nên đang chấm một model hơi khác. Chưa thử tiếng nói |
| Đổi quyết định | Thêm bản head được học với vùng bị che ngẫu nhiên để xem thứ hạng vùng ở Phase 3 có giữ nguyên không |
| Đã đọc | [T] 100.000 trên 154.505 ký tự; phần lớn phụ lục chưa đọc |

**A10. Do Feature Attribution Methods Correctly Attribute Features?** Zhou, Booth, Ribeiro, Shah. AAAI 2022, 36(9):9623–9633. doi:10.1609/aaai.v36i9.21196, arXiv:2104.14403. <https://arxiv.org/abs/2104.14403>

| | |
|---|---|
| Model, dữ liệu | ResNet-34 trên ảnh chim; model attention và rationale trên văn bản |
| Cách làm | Gán lại nhãn ngẫu nhiên để đặc trưng cũ mất giá trị, rồi cài dấu hiệu gắn với nhãn mới. Model đạt độ chính xác cao thì bắt buộc phải dùng dấu hiệu |
| Kết quả | Trong năm phương pháp cho ảnh, không cái nào luôn chỉ đúng. SHAP khá nhất: trung bình 69% attribution khi vùng đúng chiếm 40% ảnh. Dấu hiệu **vắng mặt** khó phát hiện hơn |
| Giới hạn | Không thử IG. Dấu hiệu nhân tạo dễ hơn dấu hiệu ngữ âm. Đạt chỉ là điều kiện cần |
| Đổi quyết định | Cơ sở chính của R1. Phải tính **hợp** các vùng có thể chứa dấu hiệu, vì model có thể dựa vào việc không thấy dấu hiệu |
| Đã đọc | [V] mục 1–5.3, một phần 5.4, mục 7–8; không đọc mục 6 (attention) |

**A11. Impossibility Theorems for Feature Attribution.** Bilodeau, Jaques, Koh, Kim. PNAS 121, 2024. doi:10.1073/pnas.2304406120, arXiv:2212.11870. <https://arxiv.org/abs/2212.11870>

| | |
|---|---|
| Model, dữ liệu | Mạng ReLU trên 5 bộ dữ liệu bảng, CNN trên 3 bộ ảnh; 10 seed mỗi bộ |
| Cách làm | Chứng minh, rồi đo ROC cho hai việc: chọn hướng đổi đặc trưng, tìm đặc trưng không ảnh hưởng |
| Kết quả | Với lớp model đủ rộng, phương pháp vừa complete vừa linear (IG, SHAP) không bảo đảm tốt hơn đoán bừa khi suy ra hành vi quanh một điểm. Thực nghiệm gần mức đoán bừa. Hỏi thẳng model nhiều lần thì giải được một số việc |
| Giới hạn | Kết quả trong trường hợp xấu nhất; không nói mọi bản đồ IG đều vô ích. Thực nghiệm ở mức từng đặc trưng |
| Đổi quyết định | Câu hỏi cụ thể ("bỏ vùng này điểm đổi bao nhiêu") thì đo trực tiếp, không suy từ IG. Shapley của Phase 3 cũng thuộc nhóm này: chỉ dùng để tóm tắt |
| Đã đọc | [V] phần lớn mục 1, mục 2–4, đầu mục 5, mục 7, một phần phụ lục D |

**A12. On the reliability of feature attribution methods for speech classification.** Shen, Mohebbi, Bisazza, Alishahi, Chrupała. Interspeech 2025, 266–270. doi:10.21437/Interspeech.2025-1911, arXiv:2505.16406. <https://arxiv.org/abs/2505.16406>

| | |
|---|---|
| Model, dữ liệu | wav2vec2-base, 9 seed; Common Voice (giới tính, người nói), Fluent Speech Commands (ý định) |
| Cách làm | Phần trùng của 20% vị trí hàng đầu giữa các cặp seed; Saliency, IG, LIME, Feature Ablation |
| Kết quả | Đa số dưới 0,6. IG cao nhất trong bốn phương pháp. Gộp điểm theo từ **sau khi tính** không giúp; **che thẳng theo từ** thì đáng tin hơn, chỉ ở bài toán dựa vào từ |
| Giới hạn | Đo độ tin cậy, không đo độ trung thực. Tinh chỉnh cả Transformer, còn dự án chỉ đổi head. Không thử mức âm vị |
| Đổi quyết định | Đơn vị chính là vùng theo ranh giới âm, bị bỏ trực tiếp. Không lấy IG từng khung rồi cộng lại |
| Đã đọc | [V] toàn văn |

**A13. Can We Trust Explainable AI Methods on ASR? An Evaluation on Phoneme Recognition.** Wu, Bell, Rajan. ICASSP 2024, 10296–10300. doi:10.1109/ICASSP48485.2024.10445989, arXiv:2305.18011. <https://arxiv.org/abs/2305.18011>

| | |
|---|---|
| Model, dữ liệu | Kaldi nhận dạng âm vị trên TIMIT; câu SA1 của 630 người |
| Cách làm | Ba biến thể LIME; đếm số lần đoạn do chuyên gia gán nằm trong 1, 3, 5 đoạn hàng đầu |
| Kết quả | Biến thể chia đều thời gian, che trong cửa sổ hẹp: 0,86 ở hạng 1 và 0,96 trong 3 hạng đầu |
| Giới hạn | Coi đoạn chuyên gia gán là "đúng", tức đo **localisation**. Cửa sổ hẹp đã giả định model nhìn gần. Đoạn đều được tính đúng nếu chỉ một phần trùng |
| Đổi quyết định | Không dùng "rơi vào âm đích" làm thước đo trung thực. Phase 3 cho thấy ngữ cảnh cũng làm điểm đổi |
| Đã đọc | [V] từ đầu đến giữa mục 4.2 |

**A14. Faith-Shap: The Faithful Shapley Interaction Index.** Tsai, Yeh, Ravikumar. JMLR 24(94):1–42, 2023. arXiv:2203.00870. <https://www.jmlr.org/papers/v24/22-0202.html>

| | |
|---|---|
| Model, dữ liệu | Trò chơi liên minh minh họa; một bộ dữ liệu văn bản |
| Cách làm | Tìm chỉ số tương tác xấp xỉ tốt nhất hàm giá trị trên mọi tập con |
| Kết quả | Các chỉ số tương tác có thể **khác cả dấu** trên cùng một hàm |
| Giới hạn | "Faithful" ở đây là khớp với hàm giá trị đã chọn, không phải với model hay ngữ âm |
| Đổi quyết định | Có đủ 16 liên minh thì báo trực tiếp hiệu bốn ô và bảng 16 giá trị; nếu báo chỉ số tương tác thì ghi tên chỉ số |
| Đã đọc | [V] mục 1–3, phần đầu mục 4, phần lớn 5.1, đầu mục 10; không đọc phần thí nghiệm |

### 4.2. Quyền im lặng và hiệu chuẩn

**B1. Overcoming Common Flaws in the Evaluation of Selective Classification Systems.** Traub, Bungert, Lüth, Baumgartner, Maier-Hein K., Maier-Hein L., Jäger. NeurIPS 2024. doi:10.52202/079017-0076, arXiv:2407.01032. <https://arxiv.org/abs/2407.01032>

| | |
|---|---|
| Model, dữ liệu | 6 bộ ảnh, 13 cách tính độ tự tin |
| Cách làm | Đặt 5 yêu cầu cho thước đo; so thứ hạng theo AURC và AUGRC bằng bootstrap, Wilcoxon, Holm |
| Kết quả | AURC phạt quá nặng vài lỗi tự tin nhất. Với lỗi 0/1: `AUGRC = (1 − AUROC_f) · acc · (1 − acc) + ½ (1 − acc)²`. Ba phương pháp đầu bảng đổi trên 5 trong 6 bộ |
| Giới hạn | Giả định mẫu độc lập; chỉ ảnh. AUGRC lấy trung bình cả các mức độ phủ không ai dùng |
| Đổi quyết định | Giữ AUGRC, thêm phần tối thiểu `½(1 − acc)²`, AUROC_f và AUGRC từng phần ở vùng độ phủ sẽ dùng |
| Đã đọc | [V] mục 1–3, phần đầu 4.1, mục 5; không đọc phụ lục |

**B2. Selective Classification Can Magnify Disparities Across Groups.** Jones, Sagawa, Koh, Kumar, Liang. ICLR 2021. arXiv:2010.14134. <https://arxiv.org/abs/2010.14134>

| | |
|---|---|
| Model, dữ liệu | ResNet50, DenseNet121, BERT; CelebA, Waterbirds, CheXpert, CivilComments, MultiNLI |
| Cách làm | Đường độ chính xác theo độ phủ cho từng nhóm nhãn × thuộc tính; so với mốc im lặng đều giữa các nhóm |
| Kết quả | Trung bình tốt lên nhưng nhóm yếu nhất được lợi ít hơn, có khi tệ đi |
| Giới hạn | Nhóm chọn vì có tương quan giả; chưa tính chi phí im lặng |
| Đổi quyết định | Báo độ phủ và rủi ro theo nhóm, kèm mốc im lặng đều. Phase 5 đã có dấu hiệu này: im lặng rơi chủ yếu vào âm sai |
| Đã đọc | [V] mục 1–5, đầu mục 6, mục 8; không đọc mục 7 |

**B3. Conformal Risk Control.** Angelopoulos, Bates, Fisch, Lei, Schuster. ICLR 2024. arXiv:2208.02814. <https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html>

| | |
|---|---|
| Model, dữ liệu | Phân đoạn polyp, COCO, ImageNet, Natural Questions; 1.000–30.000 mẫu hiệu chuẩn |
| Cách làm | Chọn ngưỡng nhỏ nhất sao cho `n/(n+1) · rủi ro + B/(n+1) ≤ α` |
| Kết quả | Kiểm soát **kỳ vọng** của một mất mát đơn điệu, bị chặn. Không đơn điệu thì bảo đảm có thể sai tùy ý |
| Giới hạn | Cần tính hoán đổi được. Khi phân phối dịch, cần biết trọng số hoặc chấp nhận một cận theo khoảng cách phân phối |
| Đổi quyết định | Kiểm soát được "trả lời và sai / mọi âm", vì nó đơn điệu theo ngưỡng. "Sai trong số đã trả lời" thì không bảo đảm đơn điệu |
| Đã đọc | [V] mục 1–4.3; không đọc chứng minh |

**B4. Distribution-free inference with hierarchical data.** Lee, Barber, Willett. ACM Journal of Data Science, 2026. doi:10.1145/3786352, arXiv:2306.06342. <https://arxiv.org/abs/2306.06342>

| | |
|---|---|
| Model, dữ liệu | Mô phỏng: 20 nhóm × 2 mẫu, 100 nhóm × 5 mẫu |
| Cách làm | Mỗi nhóm nhận cùng tổng trọng số `1/(K+1)`, chia đều cho các mẫu trong nhóm |
| Kết quả | Bảo đảm độ phủ cho một mẫu từ **nhóm mới**. Conformal thường không có bảo đảm này khi mẫu trong nhóm phụ thuộc nhau |
| Giới hạn | Bảo đảm trung bình, không cho từng nhóm. Độ chặt theo **số nhóm**, không theo số mẫu. Bài nói về độ phủ, không về rủi ro tổng quát |
| Đổi quyết định | Đơn vị hiệu chuẩn là người nói. 5.426 âm dev vẫn chỉ là 10 đơn vị |
| Đã đọc | [V] mục 1–3.4; không đọc dữ liệu thật và thảo luận |

**B5. Class-Conditional Conformal Prediction with Many Classes.** Ding, Angelopoulos, Bates, Jordan, Tibshirani. NeurIPS 2023. arXiv:2306.09335. <https://arxiv.org/abs/2306.09335>

| | |
|---|---|
| Model, dữ liệu | ImageNet, CIFAR-100, Places365, iNaturalist; 10–150 mẫu mỗi lớp |
| Cách làm | So một ngưỡng chung, ngưỡng từng lớp, và ngưỡng theo cụm lớp có phân phối điểm giống nhau |
| Kết quả | Ngưỡng chung có thể rất lệch theo lớp. Dưới khoảng 10 mẫu mỗi lớp: chỉ nên dùng ngưỡng chung; 20–75: theo cụm; ngưỡng từng lớp cần khoảng 100 ở lớp hiếm nhất |
| Giới hạn | Giả định mẫu độc lập; tác giả nói các mốc không phổ quát |
| Đổi quyết định | Không đặt ngưỡng cho từng âm. Báo lệch theo âm trước; nếu cần thì gộp nhóm âm đã định sẵn |
| Đã đọc | [V] mục 1–3.3 (một phần) và mục 4 |

### 4.3. Bài phụ

- **ROAR.** Hooker, Erhan, Kindermans, Kim. *A Benchmark for Interpretability Methods in Deep Neural Networks*. NeurIPS 2019. arXiv:1806.10758. [V] chỉ mục 5 và 6.5; tên bài, tác giả, nơi đăng đã đối chiếu với trang arXiv. Huấn luyện lại sau khi xóa; tác giả nêu giới hạn khi đặc trưng trùng lặp. Tiếng nói rất trùng lặp, nên ROAR không hợp ở đây.
- **Ước lượng AURC.** Zhou H., Van Landeghem, Popordanoska, Blaschko. *A Novel Characterization of the Population AURC and Rates of Finite Sample Estimators*. ICML 2025, PMLR 267:79226–79253. arXiv:2410.15361. [T] 100.000 trên 118.109 ký tự. Lý thuyết giả định mẫu độc lập, nên không cho khoảng tin cậy khi âm nằm trong cùng người nói. Vẫn phải lấy người nói làm đơn vị.

**Chưa đọc:** bài gốc của expected gradients (Erion và cs.), groupShapley (Jullum và cs.), Dunn và cs. về conformal nhiều tầng, và bài về hiệu chuẩn **xác suất** theo lớp. Không có khuyến nghị nào dưới đây dựa vào chúng. Hai bản preprint 2026 về conformal theo nhóm (2607.24562, 2610.35035) chỉ thấy trong kết quả tìm kiếm, nên không dùng.

## 5. Khuyến nghị

Độ chắc chắn nói về việc **nên làm**, không phải về kết quả sẽ ra.

### R1. Kiểm phương pháp giải thích bằng dấu hiệu cài sẵn (chắc chắn: cao)

Bằng chứng: A10, A2, A11.

1. Chọn âm đọc đúng, gán lại nhãn ngẫu nhiên 50/50.
2. Với một nhãn, cài một dấu hiệu nhỏ (ví dụ nhiễu dải hẹp) vào vị trí biết trước. Làm hai bài: trong âm đích, và trong tiếng nói xa.
3. Huấn luyện lại riêng head, chia theo người nói. Chỉ xét khi AUC rất cao với dấu hiệu và gần 0,5 khi không có.
4. Đo phần attribution rơi vào hợp các vùng có thể chứa dấu hiệu, so với bản đồ dịch ngẫu nhiên. So IG, occlusion và bỏ vùng.

Lưu ý: chuẩn hóa theo câu có thể làm lộ dấu hiệu ra ngoài vùng cài, nên phải có bản giữ nguyên chuẩn hóa. **Trượt** thì loại phương pháp. **Đạt** chỉ là điều kiện cần, không chứng minh giải thích đúng cho lỗi thật. Không cần người nghe, vì không phát biểu gì về ngữ âm.

### R2. Lấy phép bỏ vùng theo ranh giới âm làm bằng chứng chính; IG chỉ là phụ (cao)

Bằng chứng: A12 (tiếng nói), A11, A6, kết quả Phase 1. Thêm phép còn thiếu: tính lại hiệu ứng vùng của Phase 3 trên 5 head khác seed đã có, và báo độ giống giữa các seed. Phase 1 mới có con số này cho IG (khoảng 0,71). Bài A12 không thử mức âm vị, nên không được giả định trước là vùng âm sẽ ổn định.

### R3. Tách "mất thông tin" khỏi "âm thanh lạ" ở Phase 3 (vừa)

Bằng chứng: A8, A9, A5; chưa bài nào thử trên tiếng nói.

- Huấn luyện thêm một head với vùng bị thay nền ngẫu nhiên, không phụ thuộc nhãn hay phương pháp giải thích. Xem thứ hạng bốn vùng có giữ nguyên không.
- Thử đoán nhãn chỉ từ vị trí và độ dài chỗ khoét. Nếu đoán được, chỗ khoét tự mang thông tin.
- Kết luận chỉ được giữ khi cùng chiều ở head gốc và head mới. Head mới là một model khác, nên không thay kết quả gốc.

### R4. Ghép cặp âm sai và âm đúng của **cùng một âm đích** (vừa)

Bằng chứng: A4, A7, và kết quả Phase 3; áp dụng vào đây là suy luận của tôi. DirectMD còn 3,11 trong 7,53 logit khi không có âm thanh, gần như do tên âm. Ghép cùng âm làm phần do tên âm triệt tiêu ngay từ thiết kế; vị trí và độ dài đoạn vẫn còn. Cần báo riêng số cặp còn lại và những âm không ghép được. Nếu còn quá ít cặp hoặc thiếu người nói, chỉ mô tả.

### R5. Đặt đơn vị hiệu chuẩn là người nói, và nói rõ giới hạn của 10 người (cao về giới hạn, vừa về lợi ích)

Bằng chứng: B3, B4. Kết hợp hai bài là suy luận của tôi: nếu người nói hoán đổi được, mất mát trung bình của từng người cũng hoán đổi được, nên dùng được công thức của B3 với `n` = số người.

| Số người hiệu chuẩn | Mức thấp nhất có thể bảo đảm, `1/(n+1)` |
|---|---|
| 4 (L2-ARCTIC tiếng Việt) | 20% |
| 10 (EpaDB dev) | 9,1% |
| 20 (dev + test, nhưng test đã mở) | 4,8% |

- Chỉ kiểm soát "trả lời và sai / mọi âm". Dưới các mức trên, công thức chỉ còn cách im lặng hoàn toàn.
- DirectMD sai 17,0% trên dev khi luôn trả lời, nên có thể thử mức như 12%, nhưng đây là bảo đảm **trung bình qua người nói**, không cho từng người.
- Không áp dụng cho người Việt từ dữ liệu EpaDB, cũng không cho câu mới: 97% lời dev trùng test.

### R6. Báo cáo Phase 5 theo nhóm và tách AUGRC (cao)

Bằng chứng: B1, B2, B5.

- Tách AUGRC thành phần tối thiểu và phần do xếp hạng. Ước tính từ số đã công bố (số gộp, nên chỉ gần đúng vì dự án lấy trung bình theo người):

| Hệ, chính sách | AUGRC | Tối thiểu `½(1 − acc)²` | AUROC_f suy ra |
|---|---|---|---|
| DirectMD, C | 0,0231 | 0,0066 | 0,838 |
| 7c19bf8, C | 0,0328 | 0,0111 | 0,829 |
| 7c19bf8, B | 0,0320 | 0,0111 | 0,835 |

Lợi ích của XAI ở 7c19bf8 vì vậy chỉ khoảng 0,006 AUROC_f, củng cố kết luận không nối vào M4.

- Báo độ phủ, rủi ro, tỉ lệ lỗi còn được báo theo: âm sai/đúng, loại lỗi, nhóm âm đã định sẵn; kèm mốc im lặng đều của B2.
- Không đặt ngưỡng riêng cho từng âm. Nhóm có ít ca hoặc ít người nói thì chỉ ghi số lượng.
- Test EpaDB đã mở, nên các phân tích này là mô tả, không phải kiểm định mới.

**Thứ tự đề xuất:** R6 (chỉ tính lại từ bản ghi), R4 và R2, rồi R1, R3. R5 chỉ làm nếu cần một ngưỡng có bảo đảm.

## 6. Không nên thêm

| Phương pháp | Lý do |
|---|---|
| Thêm biến thể IG, hoặc expected gradients làm phương pháp chính | Không có baseline tốt nhất (A5); lấy trung bình không thoát giới hạn của A11. Nếu R1 cho thấy IG đạt thì xét lại |
| Dùng phép đổi trọng số để xếp hạng phương pháp hay hai hệ | Bản đồ nhiễu cũng đạt điểm tốt (A3) |
| Dùng "rơi vào âm đích" làm độ trung thực | Đó là localisation (A13); hai hệ có phản ứng với ngữ cảnh |
| ROAR huấn luyện lại cả model | Tốn kém; tiếng nói trùng lặp nên model học lại từ phần còn lại; mặt nạ làm lộ nhãn (A8) |
| Mạng sinh tiếng nói để điền vùng bị bỏ | Đổi câu hỏi sang phân phối điều kiện (A7), thêm lỗi của mạng sinh, và cần kiểm chất lượng mà dự án không có người nghe |
| Shapley theo khung, hoặc thêm chỉ số tương tác | Đã có đủ 16 liên minh; chỉ số khác nhau có thể khác dấu (A14) |
| AURC hoặc e-AURC làm thước đo chính | Phạt quá nặng vài lỗi tự tin nhất (B1). Chỉ giữ để so với bài cũ |
| Conformal ở mức âm, hay ngưỡng conformal cho từng âm | Âm trong cùng người nói không độc lập (B4); quá ít dữ liệu mỗi âm (B5) |
| Conformal có trọng số để chuyển sang người Việt | Cần tỉ số phân phối đáng tin (B3); 4 người nói không đủ ước lượng |

## 7. Giới hạn của bản tổng quan

- Tìm có chủ đích, không phải tổng quan hệ thống. Có thể sót bài.
- Phần lớn bằng chứng về attribution đến từ ảnh. Chỉ A12 và A13 là tiếng nói; không bài nào ở đây làm về phát hiện lỗi phát âm.
- Bốn bài chính ([T]: A1, A5, A8, A9) đọc qua bản tóm tắt của công cụ.
- Không khuyến nghị nào dựa vào một preprint đơn lẻ. A2 là bài workshop, chỉ dùng để hỗ trợ A3 và A10.
