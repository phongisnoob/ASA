# Tài liệu tham khảo

Ba tài liệu dưới đây được đọc làm nền tảng kỹ thuật trước khi chốt phương pháp. **Không có con số nào của họ được sao chép làm kết quả của ASA**,
và M4 **không** tái hiện phương pháp của họ (họ fine-tune mô hình giám sát; M4 là module so sánh/chẩn đoán nhẹ nhận hậu nghiệm từ M3).

## Tài liệu chính

**[1]** Xu, X., Kang, Y., Cao, S., Lin, B., Ma, L. (2021). *Explore Wav2vec 2.0 for Mispronunciation Detection.*
Proc. Interspeech 2021, Brno, Czechia, tr. 4428–4432. DOI: 10.21437/Interspeech.2021-777.
https://www.isca-archive.org/interspeech_2021/xu21k_interspeech.pdf  *(đã đọc toàn văn)*

**[2]** Peng, L., Fu, K., Lin, B., Ke, D., Zhang, J. (2021). *A Study on Fine-Tuning wav2vec2.0 Model for the Task of Mispronunciation Detection and Diagnosis.*
Proc. Interspeech 2021, Brno, Czechia, tr. 4448–4452. DOI: 10.21437/Interspeech.2021-1344.
https://www.isca-archive.org/interspeech_2021/peng21e_interspeech.pdf  *(đã đọc toàn văn)*

**[3]** Shahin, M. và cộng sự (2025). *Phonological level wav2vec2-based Mispronunciation Detection and Diagnosis method.* Speech Communication.
DOI: 10.1016/j.specom.2025.103249 (https://doi.org/10.1016/j.specom.2025.103249; mã PII S0167639325000640 theo trang chuyển hướng của nhà xuất bản).

> **Giới hạn xác minh của [3]:** toàn văn bản tạp chí nằm sau tường phí của nhà xuất bản nên **không đọc được**. Nội dung dưới đây dựa trên bản
> tiền ấn phẩm arXiv 2311.07037 (Shahin, Epps, Ahmed; gửi 13/11/2023; https://arxiv.org/abs/2311.07037) và phần tóm tắt công khai. Danh sách tác giả đầy đủ,
> tập/số/trang và nội dung chính xác của bản tạp chí **chưa được xác minh**; hãy đối chiếu thủ công trước khi trích dẫn trong ấn phẩm.

## Ba tài liệu ảnh hưởng đến thiết kế M4 như thế nào

| Điểm (diễn giải, không trích nguyên văn) | Ảnh hưởng đến M4 |
|---|---|
| [1] mô hình hóa MD là phân loại nhị phân cho từng phone trong khoảng căn chỉnh; ngưỡng chọn trên tập validation; các phương pháp dựa trên likelihood (kiểu GOP/LPP) bị ảnh hưởng bởi độ chính xác căn chỉnh | Ngưỡng chỉ đến từ dữ liệu dev; có `asa-m4 sensitivity` để đo phụ thuộc ranh giới; M4 không tuyên bố độc lập với ranh giới |
| [1] định nghĩa Precision/Recall/F1, FAR = 1 − recall, FRR | `evaluation/metrics.py` dùng cùng quy ước |
| [1], [2] chia người nói test tách khỏi huấn luyện trên L2-ARCTIC | Chia theo người nói, chống rò rỉ người nói |
| [2] coi MDD như nhận dạng phone CTC rồi so với chuỗi tham chiếu; phân rã TA/FR/FA/TR và chẩn đoán đúng/sai | Căn chỉnh chuỗi M2↔M3; DER = DE/(CD+DE) |
| [2] mô tả bộ mã hóa wav2vec2 lấy ~25 ms mỗi 20 ms với ngữ cảnh toàn câu ở tầng Transformer | M4 không đoán thời gian khung; M3 phải khai báo |
| [3] (qua bản arXiv/tóm tắt) mô hình phone phân loại hạn chế với lỗi không phân loại; đề xuất đặc trưng thuộc tính lời nói/âm vị học cho chẩn đoán chi tiết | M4 **không bịa nhãn méo âm**; kiến trúc để ngỏ cho bộ phát hiện đặc trưng |

## Tài liệu nền được các bài trên trích dẫn (chưa đọc trực tiếp)

* Witt, S. M., Young, S. J. (2000). Phone-level pronunciation scoring and assessment for interactive language learning. *Speech Communication* 30(2–3), 95–108. (nguồn gốc GOP)
* Hu, W., Qian, Y., Soong, F. K., Wang, Y. (2015). Improved mispronunciation detection with deep neural network trained acoustic models and transfer learning based logistic regression classifiers. *Speech Communication* 67, 154–166. (LPP)
* Li, K., Qian, X., Meng, H. (2017). Mispronunciation detection and diagnosis in L2 English speech using multidistribution deep neural networks. *IEEE/ACM Trans. ASLP* 25(1), 193–207. (hệ chỉ số MDD phân cấp)
* Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist temporal classification. *Proc. ICML*, 369–376.
* Zhao, G. và cộng sự (2018). L2-ARCTIC: A non-native English speech corpus. Perception Sensing Instrumentation Lab.

## Điều M4 *không* tuyên bố

* Không tuyên bố tái hiện [1], [2] hoặc [3].
* Không tuyên bố công thức `log_margin` trùng một bản GOP đã công bố.
* Không dùng kết quả báo cáo trong các bài trên làm kỳ vọng hay mục tiêu hiệu năng của ASA (khác bộ dữ liệu, mô hình, chia tập, nhãn).
