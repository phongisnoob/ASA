# 03. Phạm vi khoa học

## 1. Tên gọi

| Thuật ngữ | Kết luận |
|---|---|
| Phone-level MDD | **Dùng.** Nhãn hiện có hỗ trợ |
| Pronunciation assessment | Chỉ là tên lĩnh vực. Không đặt vào tiêu đề hay đóng góp |
| Pronunciation scoring, điểm 0–100 | **Không dùng.** Không có điểm của người cho người Việt |
| Hierarchical | Tránh. Dễ bị hiểu là chấm điểm nhiều cấp. Viết "phát hiện rồi chẩn đoán" |
| Evidence-based | Chỉ dùng khi có định nghĩa đo được. Hiện chưa có |
| Uncertainty-aware | Viết cụ thể là "selective" và chỉ dùng khi có risk-coverage |
| LLM | Không đưa vào |

Tên branch vẫn giữ `asa-unified-pronunciation-assessment` theo yêu cầu; đó không phải tên bài.

**Tên tạm:** *When Should a Mispronunciation Detector Stay Silent? Selective Phone-Level MDD for Vietnamese-Accented Read English.*

## 2. Luận điểm trung tâm

Một hệ MDD chỉ nên báo lỗi khi đủ tin cậy. Bài hỏi hai điều trên người Việt: độ tin cậy lấy từ audio có thêm gì ngoài những gì lời câu đã cho biết, và ngưỡng đặt trên người học khác có còn giữ được mức báo oan đã hứa không.

| Câu hỏi | Bác bỏ khi | Làm được khi chưa có nhãn HANU? |
|---|---|---|
| **RQ1 (chính).** Với cùng các quyết định, độ tin cậy từ audio có chọn đúng chỗ nên im lặng hơn lời câu không? | AUGRC không thấp hơn baseline lời câu | Thăm dò được; xác nhận thì cần nhãn HANU-Test |
| **RQ2 (chính).** Ngưỡng FRR ≤ 5% fit trên người không phải Việt có giữ được trên người Việt không? | FRR trên người Việt nằm trong biên đã chốt | Như trên |
| **RQ3 (phụ).** Nếu lệch, nguyên nhân là L1 hay chỉ là tập hiệu chuẩn hẹp hoặc khác corpus? | Trong L2-ARCTIC, hiệu chuẩn cùng L1 tương đương hiệu chuẩn trên các L1 khác | Có |
| **RQ4 (phụ).** Audio HANU không nhãn có giúp ngoài việc chỉ có thêm dữ liệu không? | C không hơn đối chứng xáo nhãn hoặc đối chứng L1 khác | Có, cần GPU |
| **RQ5 (tùy chọn).** Hệ có từ chối đúng chỗ hai người gán nhãn bất đồng không? | Không có liên hệ sau khi kiểm soát loại âm | Không |

**Kỳ vọng trước cho RQ3 là không có tác dụng riêng của L1**, vì thí nghiệm ngày 14/12 (chiều người Việt sang L1 khác) đã cho kết quả như vậy. Không được viết "L1 shift" như nguyên nhân khi chưa có kết quả RQ3. So sánh với HANU chỉ được gọi là "chuyển sang tập khác", vì HANU khác các corpus kia cả về thu âm, văn bản và người gán nhãn.

Thích nghi miền là phân tích phụ, vì phần do HANU chỉ khoảng 0,003–0,004 AUC.

## 3. Tuyên bố không được dùng

- "Đầu tiên", "SOTA", "uncertainty-aware MDD đầu tiên", "đầu tiên cho người Việt".
- "HANU cải thiện hệ thống" như một kết luận đã xác nhận.
- "Lọc `uncertain` là cần thiết".
- Mọi chỉ số chính xác, F1 hay hiệu chuẩn **trên HANU** khi chưa có nhãn người.
- "Không khác biệt" khi chưa kiểm định tương đương.

## 4. Phản biện mạnh nhất và cách trả lời

| Phản biện | Trả lời hiện tại |
|---|---|
| Chỉ là áp dụng selective prediction có sẵn vào MDD | Đúng về phương pháp. Đóng góp phải nằm ở phép đo có đối chứng lời câu và dữ liệu người Việt mới |
| DPAC-Net đã làm conformal và đổi giọng | Bài đó dự đoán điểm. Chưa đọc toàn văn, nên khác biệt này **chưa chắc** |
| Mô hình chỉ học lời câu | Bắt buộc có baseline lời câu, AUC cùng âm và tập văn bản mới |
| Quá ít người Việt | Đúng. Không có nhãn HANU thì chỉ là nghiên cứu thăm dò |
| Từ chối làm mất phần lớn lỗi thật | Đã thấy trên EpaDB. Phải báo tỷ lệ bắt lỗi cạnh độ phủ |
| Trùng với các bài khác của nhóm | **Rủi ro lớn nhất về tính mới.** Hiệu chuẩn theo L1, FRR ở OP2, DirectMDHead, baseline lời câu và chính sách từ chối trên EpaDB đều đã có trong các báo cáo trước. Tác giả phải phân chia nội dung trước khi viết |

## 5. Điều kiện đi tiếp

1. Đọc toàn văn DPAC-Net, Namita & Indra và El Kheir và cộng sự (2309.07719). Nếu một bài đã làm RQ1 hoặc RQ2 thì đổi hướng.
2. Đủ 20 người HANU-Test được gán nhãn theo hướng dẫn đã sửa. Nếu không, bài chỉ là thăm dò trên 15 người Việt. RQ1 và RQ2 **không cần** nhãn HANU-Cal; muốn đo việc sửa ngưỡng bằng người Việt thì cần thêm nhãn của HANU-Cal (gói hiện tại có 6 người).
3. Có hồ sơ cho phép công bố kết quả từ HANU.
4. Tác giả thống nhất phần nào thuộc bài này, phần nào thuộc các bài đang làm.
