# Phase 3: kế hoạch, chốt trước khi chấm

**Vì sao bắt đầu khi Phase 2 chưa qua cổng:** người dùng yêu cầu hoàn thiện Phase 2 đến 5. Phase 3 không dùng counterfactual ngữ âm, chỉ dùng phép bỏ vùng.

**Đã biết trước:** Phase 2 cho thấy giảm từng dải tần ở vùng gần và xa đều làm đổi điểm; v1 và nhánh tham chiếu đã che vùng trên khoảng 120 âm. Vì vậy hai giả thuyết dưới đây được chốt trước *phép đo này*, nhưng không phải lần đầu nhìn vào dữ liệu.

## Mẫu
Tập test, câu có cả âm sai và âm đúng mà cả hai hệ chấm được; mỗi câu một cặp; tối đa 15 câu mỗi người, câu chưa dùng ở phase trước được chọn trước. EpaDB: 10 người, 150 câu (109 câu đã từng dùng). L2-ARCTIC tiếng Việt: 4 người, 60 câu, chưa câu nào từng dùng. Hash trong `plan.json`.

## Giả thuyết (EpaDB, Holm trên 4 phép thử = 2 giả thuyết × 2 hệ)
Ngữ cảnh = gần + xa. Đơn vị: người nói; lật dấu chính xác hai phía.
- **H1**: `I(đích, ngữ cảnh) ≠ 0`. Dự đoán > 0: detector dùng âm đích tốt hơn khi có ngữ cảnh.
- **H2**: `L(đích) − L(ngữ cảnh) ≠ 0`. Dự đoán > 0: bỏ âm đích hại nhiều hơn bỏ toàn bộ tiếng nói còn lại, dù ngữ cảnh có năng lượng gấp hàng chục lần.

L2-ARCTIC và mọi thứ khác là mô tả.

## Đo gì
- 16 liên minh × nền của ba nguồn (chính), số 0, nhiễu hồng −40 dBFS, và chuẩn hóa tự do (độ nhạy). Mặc định cố định trung bình/độ lệch chuẩn của câu gốc.
- Shapley chính xác và chỉ số tương tác cặp: chỉ bổ sung cho 2×2.
- **Đối chứng độ dài:** bỏ một đoạn tiếng nói ở vùng xa dài bằng âm đích, vị trí ngẫu nhiên. Không có nó, vùng xa có thể "thắng" chỉ vì dài.
- Vành khoảng cách, hai âm liền kề, tỉ lệ quyết định đổi ở OP1.
- Tầng CNN, 1, 4, 8, 12, 16, 18: biểu diễn của âm đích đổi bao nhiêu khi bỏ gần/xa/lặng/toàn bộ ngữ cảnh. Không đưa tầng nào khác 18 qua head.
- Không làm: probe từng tầng và attention rollout (tùy chọn trong prompt; không trả lời H1, H2).

## Cách đọc
- Kết quả chỉ nói về phép bỏ này. `I ≠ 0` là không cộng tính, không phải cơ chế nhân quả.
- Nếu dấu của H1 hoặc H2 đổi khi dùng nguồn nền khác, số 0 hoặc nhiễu hồng, phải nói kết luận phụ thuộc phép bỏ.
- Phụ thuộc ngữ cảnh không đồng nghĩa với học tắt.
- Biểu diễn đổi không cho biết điểm đổi.

## Tài liệu
Agent tổng quan đọc và ghi mức đã đọc; "toàn văn" = đã trích và đọc các đoạn liên quan.

| Nguồn | Dùng cho | Mức đọc |
|---|---|---|
| Covert, Lundberg, Lee 2021, *Explaining by Removing*, JMLR 22(209), arXiv:2011.14878 | Khai rõ ba lựa chọn: cách bỏ, đầu ra, cách tóm tắt | toàn văn |
| Lundberg, Lee 2017, arXiv:1705.07874 | Shapley; không gọi "SHAP" khi chưa nêu hàm giá trị | toàn văn |
| Janzing, Minorics, Blöbaum 2020, arXiv:1910.13413 | Phép bỏ là can thiệp lên đầu vào model, không phải nhân quả ngoài đời | toàn văn |
| Aas, Jullum, Løland 2021, doi:10.1016/j.artint.2021.103502 | Vì sao không được gọi là "conditional" | một phần |
| Grabisch, Roubens 1999, doi:10.1007/s001820050125 | Chỉ số tương tác cặp | tóm tắt; công thức đọc qua bài dưới |
| Sundararajan, Dhamdhere, Agarwal 2020, arXiv:1902.05622 | Công thức tương tác | toàn văn |
| Kornblith và cs. 2019, arXiv:1905.00414 | CKA | toàn văn |
| Murphy, Zylberberg, Fyshe 2024, arXiv:2405.01012 | CKA không chệch khi số chiều > số mẫu | toàn văn |
| Davari và cs. 2023, arXiv:2210.16156 | CKA nhạy với điểm lạc, nên chỉ là phụ | toàn văn |
| Meng, Goldwater, Tang 2025, doi:10.21437/Interspeech.2025-1932 | Đo ngữ cảnh hiệu dụng theo tầng; tiền lệ gần nhất | toàn văn |

Không tìm thấy nghiên cứu nào đo ảnh hưởng ngữ cảnh theo tầng trên đúng XLS-R 300M.
