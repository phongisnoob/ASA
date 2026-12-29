# 02. Tài liệu gần nhất

Tìm đến ngày 2026-12-29. Trạng thái đọc:

- **V**: lead agent tự xác nhận bài tồn tại và ý chính qua trang nguồn hoặc kết quả tìm kiếm.
- **S**: chỉ subagent đọc (toàn văn một phần hoặc abstract), lead chưa kiểm tra lại.
- **Chưa bài nào được đọc trọn vẹn.** Phải đọc bản gốc trước khi trích số vào paper.

## 1. Gần nhất với hướng của dự án

| Bài | Đã làm | Khác với hướng này | Trạng thái |
|---|---|---|---|
| *Phoneme–Prosody Dual-Path Alignment and Cross-Accent Uncertainty Calibration for Hierarchical L2 English Pronunciation Assessment* (DPAC-Net), IEEE Access 2026, 10.1109/access.2026.3749433 | Chấm nhiều cấp, temperature scaling theo giọng, conformal; L2-ARCTIC theo leave-one-L1-out | Dự đoán **điểm**; abstract không nói đến MDD có từ chối, cũng không nói đến người Việt | V, chỉ abstract. **Phải đọc toàn văn trước khi khóa hướng** |
| Korzekwa và cộng sự, *Mispronunciation Detection in Non-native (L2) English with Uncertainty Modeling*, ICASSP 2021, arXiv 2101.06396 | Dùng bất định của bộ nhận dạng âm và nhiều cách đọc đúng; precision tăng tới 18% (tương đối) | Không thấy đầu ra thứ ba hay risk-coverage | V, abstract |
| Namita và Indra, *L1 Aware Mispronunciation Detection with Uncertainty Modeling*, Springer LNNS 1299, 2025, 10.1007/978-981-96-3358-6_40 | Kết hợp L1 và bất định | Chưa rõ | V, chỉ abstract. Cần lấy toàn văn |
| Dudek và cộng sự, *Phoneme-Level Mispronunciation Screening in Polish-Speaking Children…*, Interspeech 2026, arXiv 2606.25181 | wav2vec2-CTC, phản hồi theo mẫu; subagent ghi nhận hệ yêu cầu thu lại khi độ tin cậy thấp | Trẻ em, tiếng Ba Lan, không hiệu chuẩn | V về sự tồn tại; phần độ tin cậy là S |
| Wu, Knill, Gales, Malinin, *Ensemble Approaches for Uncertainty in Spoken Language Assessment*, Interspeech 2020, 10.21437/Interspeech.2020-2238 | Ensemble cho chấm nói, phát hiện mẫu lạ; subagent ghi nhận có phần chuyển bài cho người chấm | Mức thí sinh, không phải âm vị | V về abstract; phần chuyển bài là S |
| El Kheir, Chowdhury, Ali, *L1-aware Multilingual Mispronunciation Detection Framework*, 2023, arXiv 2309.07719 | MDD có điều kiện theo L1; báo PER và FRR, có tập chưa thấy là EpaDB và speechocean762 | Không thấy hiệu chuẩn hay từ chối trong abstract | V, abstract. **Phải đọc toàn văn** |
| *Rubric-Guided Fine-tuning of SpeechLLMs for Multi-Aspect, Multi-Rater L2 Reading-Speech Assessment*, LREC 2026, arXiv 2603.16889 | Conformal cho chấm điểm đọc L2 | Mức điểm, L1 Quan Thoại | V, abstract |
| PLASER, HLT-NAACL 2003 | Hiển thị độ tin cậy từng âm bằng ba màu: tiền lệ của đầu ra ba mức | Chưa đọc | S |

## 2. Nhãn giả và thích nghi miền

| Bài | Ý chính | Trạng thái |
|---|---|---|
| Yang và cộng sự, *…Wav2vec2-based Momentum Pseudo-Labeling…*, Interspeech 2022, 10.21437/Interspeech.2022-11039 | Nhãn giả từ giọng L2 cho MDD; PER giảm 5,35%, F1 tăng 2,48% so với chỉ dùng nhãn thật | V |
| Geng và cộng sự, *MDD for Non-Native Korean Learners Using Iterative Pseudo-Label Refinement…*, Applied Sciences 16(5):2426, 2026, 10.3390/app16052426 | **Lọc nhãn giả bằng sự đồng thuận giữa các mô hình**, cho MDD tiếng Hàn | V |
| Khurana và cộng sự, DUST, ICASSP 2021, 10.1109/ICASSP39728.2021.9414299 | Lọc nhãn giả theo bất định khi đổi miền, cho ASR | V |
| Dawalatabad và cộng sự, ICASSP 2023, 10.1109/ICASSP49357.2023.10096406 | Lọc có thể thất bại khi lệch miền mạnh | S |
| Phan và cộng sự, Finland Swedish, Interspeech 2025, 10.21437/Interspeech.2025-1375 | Phát hiện lỗi không cần dữ liệu L2; subagent ghi nhận có temperature scaling | V về sự tồn tại; phần temperature scaling là S |

## 3. L2-ARCTIC và chấm điểm

- Peng và cộng sự (Interspeech 2021): F1 khoảng 59–60, PER 15,43 trên 6 người chuẩn (S).
- Geng và cộng sự, *Beyond Acoustic Sparsity and Linguistic Bias*, Interspeech 2026, arXiv 2604.22133: bài có thật (V); F1 71,77 trên 6 người chuẩn (S).
- Số liệu giữa các bài **không so trực tiếp được**: khác tập train, khác cách tính lỗi thêm âm, và F1 có thể cao khi PER rất kém. Phải chạy lại baseline với cùng một bộ chấm.
- GOPT, 3M, HiPAMA, HierTFR là chấm điểm nhiều cấp, cần điểm của người như trong speechocean762 (S). Dự án không có nhãn này cho người Việt.

## 4. Bốn loại "điểm" không được trộn

| Loại | Ví dụ | Dùng trong paper |
|---|---|---|
| Rubric thi | IELTS, TOEFL, PTE, CEFR, VSTEP: đánh giá tổng thể, nhấn mạnh mức dễ hiểu | Chỉ nêu ở phần bối cảnh |
| Luật cuộc thi | Iqra'Eval và IQRA 2026: F1 cho MDD; NOCASA: UAR trên điểm 1–5 | Tham khảo định nghĩa FAR, FRR, DER |
| Chỉ số ML | AUC, F1, FRR, PER, risk-coverage, Brier | **Dùng** |
| Điểm cho người học | Azure 0–100, trọng số do sản phẩm đặt | Không dùng |

Trạng thái: S. Lưu ý khi định nghĩa "chẩn đoán đúng": so với âm **người gán nhãn nghe được**, không so với âm canonical.

## 5. Chưa tìm thấy

Subagent và lead đều không tìm thấy bài MDD mức âm vị nào báo cáo đầu ra ba mức đã hiệu chuẩn kèm risk-coverage. ICASSP, ASRU, SLT và tạp chí trả phí chưa được quét có hệ thống. **Không tìm thấy không có nghĩa là không có**, nên không được viết "đầu tiên".
