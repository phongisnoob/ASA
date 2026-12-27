# Phase 5: kế hoạch, chốt trước khi chấm

## Điều kiện bắt đầu
| Điều kiện | Tình trạng |
|---|---|
| Phase 1 qua cổng | đạt |
| Phase 2: tính hợp lệ của counterfactual đã được đánh giá | đã đánh giá, **trượt**; vì vậy không dùng đặc trưng counterfactual nào |
| Phase 3: tương tác/ngữ cảnh đã định nghĩa | đạt khi commit kế hoạch này |
| Phase 4: giới hạn người nói, miền dữ liệu | phải có báo cáo trước khi mở kết quả Phase 5 |

Đây là **nghiên cứu ngoại tuyến**. Không tích hợp vào M4, trừ khi phép thử chính cho thấy có ích và người dùng đồng ý.

## Câu hỏi
Biết detector dựa vào đâu có giúp biết khi nào nó sai, **nhiều hơn** chỉ nhìn khoảng cách tới ngưỡng?

## Dữ liệu
EpaDB. Dev: 10 người hiệu chuẩn (340 câu). Test: 10 người khác (353 câu). DirectMD đã học trên dev, nên người dev được chấm bằng đầu **chưa từng thấy họ** (5 phần, đúng cách đã tạo ngưỡng công bố). Ngưỡng của 7c19bf8 được chỉnh trên chính dev, nên lỗi dev của hệ này hơi lạc quan. Test đã được dùng ở các phase trước để mô tả detector; chưa từng dùng để xây chính sách.

## Chính sách
Quyết định OP1 giữ nguyên; chính sách chỉ được **không trả lời**. Mỗi chính sách là hồi quy logistic trên dev dự đoán "quyết định này sai", rồi đặt ngưỡng cho độ phủ 90/80/70% trên dev và đóng băng.

| Chính sách | Đặc trưng | Vai trò |
|---|---|---|
| A | không bỏ câu nào | M4 hiện tại |
| C `margin` | khoảng cách tới ngưỡng | chỉ dùng độ bất định |
| C2 `mean_margin` | khoảng cách trung bình qua năm bản nhiễu nhẹ | cùng chi phí tính với B |
| `stability` | C + độ dao động, tỉ lệ đổi quyết định dưới nhiễu nhẹ | ablation |
| `evidence` | C + tác động khi bỏ âm đích, bỏ ngữ cảnh, tỉ phần | ablation |
| **B `all`** | tất cả ở trên | chính |

Không dùng: sai số completeness và độ ổn định attribution (IG 64–512 bước mỗi âm, không chạy nổi cho mọi âm); dải tần (P3 không cho kết luận); probe nền; nhãn test.

## Phép thử chính
AUGRC (Traub và cs. 2024, thấp hơn là tốt hơn) tính trong từng người nói test, B trừ C và B trừ C2, hai hệ: 4 phép thử, lật dấu chính xác, Holm. **Có ích** chỉ khi B thấp hơn có ý nghĩa so với **cả hai** C và C2.

Báo thêm: AURC, đường risk–coverage, độ phủ thật trên test, recall lỗi, FRR (theo cả hai mẫu số), số cảnh báo người học nhận được, từng người nói, từng loại lỗi. Không dùng cận rủi ro của Geifman & El-Yaniv vì các âm không độc lập.

## Tài liệu
Geifman, El-Yaniv 2017, arXiv:1705.08500 (định nghĩa coverage, selective risk). Traub và cs. 2024, arXiv:2407.01032 (AUGRC). Ye, Durrett 2022, doi:10.18653/v1/2022.acl-long.429 (đặc trưng giải thích giúp hiệu chuẩn trên văn bản; đối chứng bỏ đặc trưng). Mikriukov, Montavon, Höhne 2026, arXiv:2603.29915 (độ ổn định có thể chỉ lặp lại độ bất định). Jones và cs. 2021, arXiv:2010.14134 (không trả lời có thể làm vài nhóm thiệt hơn). Agent không tìm thấy bằng chứng trực tiếp nào cho giọng nói; kết quả "không có ích" là hoàn toàn có thể.
