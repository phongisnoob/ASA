# Protocol nghiên cứu H5 (bản sửa sau giai đoạn 2.5)

> **Trạng thái 2026-12-31: NO-GO.** Không khóa và không chạy theo tài liệu này. Nó được sửa cho đúng để lưu lại và để dùng lại từng phần. Lý do: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).

Thống kê: [STATISTICAL_ANALYSIS_PLAN.md](STATISTICAL_ANALYSIS_PLAN.md). Phương pháp: [METHOD_COMPARISON.md](METHOD_COMPARISON.md). Dữ liệu: [DATASET_ELIGIBILITY_MATRIX.md](DATASET_ELIGIBILITY_MATRIX.md). Mọi thay đổi: [PROTOCOL_REVISION_LOG.md](../phase2_5/PROTOCOL_REVISION_LOG.md).

**Tên trung thực nếu có ngày chạy:** *How Much Recall Do Learner Differences Cost? Per-Learner False-Alarm Budgets for Phone-Level Mispronunciation Detection in Mandarin Speakers of English*

## 1. Nghiên cứu gì và không nghiên cứu gì

**Nghiên cứu:** khi buộc mức báo oan của từng người học phải dưới 5% (với xác suất trung bình 80% cho người mới), bao nhiêu phần recall mất đi là **do người học khác nhau**, và bao nhiêu chỉ do bản thu ngắn.

**Không nghiên cứu, không tuyên bố:**

- Phương pháp hiệu chuẩn mới. Quy tắc là của S01.
- Đo báo oan từng người lần đầu (N01, N12, A01), hay cái giá của ngưỡng riêng lần đầu (N11, N14).
- Chẩn đoán lỗi. Bản speechocean762 đang dùng không ghi âm thực đọc; bản mới hơn thì có, chưa kiểm tra.
- Bảo đảm cho mọi người học, cho một người cụ thể, hay cho một nhóm.
- Lời hứa chuyển được sang corpus, L1 hay người Việt.

## 2. Câu hỏi

| | Câu hỏi | Vai trò |
|---|---|---|
| **RQ1** (chính) | Recall mất thêm bao nhiêu vì người học khác nhau, sau khi trừ phần do nhiễu? | Ước lượng kèm khoảng 95% |
| **RQ2** (phụ) | Trừ trung vị đổi recall của ai, theo hướng nào? | Ước lượng, báo theo nhóm lỗi |
| **RQ3** (mô tả) | Ngưỡng từ speechocean762 cho bao nhiêu người L2-ARCTIC vượt mức? | Mô tả, không kiểm định |
| **RQ4** | Người Việt (HANU) | Khóa |

## 3. Endpoint chính, chỉ một

| Mục | Định nghĩa |
|---|---|
| **Đơn vị** | Người học |
| **Quần thể** | Người Quan Thoại đọc câu tiếng Anh ngắn, giống người nói của speechocean762 |
| **Điểm** | `s = −log_margin` của M4, cao là giống lỗi |
| **Nhãn** | Đúng: ít nhất 3/5 cột cho 2. Sai: ít nhất 3/5 cột cho 0. Còn lại: che, báo số lượng |
| **Người được tính** | Có ít nhất 1 âm sai: **202** trong 250 người |
| **Quy tắc** | Ngưỡng theo người nói, 5%/80% (kế hoạch thống kê, mục 3) |
| **Đại lượng** | Recall trung bình theo người tại ngưỡng thật, **trừ** recall tại ngưỡng đặt trên "người học xáo trộn" |
| **Người học xáo trộn** | Trộn các câu của mọi người rồi chia lại, cùng số câu mỗi người. Người học khi đó giống nhau, chỉ còn nhiễu |
| **Suy luận** | Khoảng 95% bằng bootstrap theo người nói, đặt lại mọi ngưỡng. Không kiểm định |
| **Diễn giải** | Báo cạnh tổng chi phí và phần nhiễu. Không có mốc "đáng kể" |
| **Nhiều phép so sánh** | Hai detector báo riêng; không có p nên không chỉnh |

**Còn thiếu:** hàm `split_cost` mới cho giá trị điểm. Phần leave-one-out và khoảng tin cậy **chưa được viết hay kiểm chứng**.

**Endpoint phụ:** tổng chi phí; đường chi phí theo mức bảo vệ 50–95% và theo độ dài bản thu; recall theo người *và* theo lỗi; FPR gộp, trung bình và cao nhất; tỷ lệ báo oan trong các lần báo lỗi (FDR); số người vượt mức cạnh số người vượt mức nếu ai cũng giống nhau.

## 4. Corpus

| Corpus | Vai trò | D1 / D2 |
|---|---|---|
| speechocean762 | RQ1, RQ2 | 250 / 250 |
| L2-ARCTIC, trừ người Việt | RQ3, mô tả | 20 / 10 |
| GMU | Mô tả | 11 / 11 |
| EpaDB | **Không dùng** cho đến khi có nhãn chính thức và giấy phép rõ | – |
| HANU-Test | Khóa | – |

Không gộp corpus.

## 5. Detector

| | D1 | D2 |
|---|---|---|
| Tên trong repo | `7c19bf8`, fold 4 | Zero-VN 6-spk |
| Encoder | XLS-R 300M, đóng băng, tầng 18 | XLSR-53 (bản espeak), fine-tune |
| Train | 3 người Việt của L2-ARCTIC | 8 người L2-ARCTIC, 27 EpaDB, 32 Buckeye |
| Chọn epoch | PER trên 12% số câu của chính 3 người train | EpaDB dev |
| Seed | 42, 52, 62 | 42, 52, 62 (epoch 11, 13, 12; T = 1,5) |

- Không train, không chọn lại checkpoint. Không run nào train trên speechocean762.
- Hai encoder cùng kiến trúc wav2vec 2.0 large. Viết "hai encoder".
- Kết luận chỉ cho **ba checkpoint cố định** của mỗi detector, không cho các lần train sau này.

## 6. Chia người nói

- **RQ1, RQ2:** leave-one-speaker-out trên 250 người.
- **Kiểm tra code:** ngưỡng từ 125 người *train* chính thức, áp cho 125 người *test* chính thức.
- **RQ3:** cùng ngưỡng 125 người đó.
- **Bảng lời câu:** học trên phần *train*, so trên phần *test*, không đặt cạnh số 250 người.

## 7. "Chuyển giao" nghĩa là gì

| Câu | Cần gì | Dữ liệu hiện có |
|---|---|---|
| Phát hiện lời hứa bị hỏng | Số người vượt mức nhiều bất thường | Chỉ thấy được khi hỏng nặng |
| Không bác bỏ được | Không chứng minh gì | – |
| **Chứng minh lời hứa giữ được** | Cận dưới của tỷ lệ bảo vệ ≥ 80%. Cần 94 người nếu thật ra là 90%, 398 người nếu là 85% | **Không thể**: có 20 và 10 người |
| Hai quần thể giống nhau | Thiết kế khác hẳn | Không thể |

Ngoài ra nhãn của hai corpus đo hai khái niệm khác nhau, và L2-ARCTIC là miền nhà của cả hai detector.

## 8. Điều kiện tối thiểu

| Điều kiện | Đạt? |
|---|---|
| Ít nhất 70 người nói | Có, chỉ nhờ speechocean762 |
| Hai backbone | Hai encoder, **cùng** kiến trúc |
| Ba dataset | **Không đạt.** Chỉ một corpus dùng được để kết luận |
| Không trùng người nói, văn bản | Có, với speechocean762 |
| Có xét sai số nhãn | Có, theo từng cột điểm. Nhưng mức 5% nằm trong vùng bất đồng của người chấm |

## 9. Mức xác nhận

speechocean762 không phải dữ liệu chưa ai xem. Repo đã báo AUC và FPR gộp trên phần *test*, tách trẻ em và người lớn, và dùng phần *train* để hiệu chuẩn M4. Giai đoạn 2.5 đã xem nhãn theo từng cột và từng người. Điểm của D2, và FPR từng người của cả hai detector, chưa ai xem.

## 10. Kết luận không được bằng chứng hỗ trợ

1. "Bảo vệ từng người học tốn X điểm recall" mà không tách phần nhiễu.
2. "Một nửa người học bị báo oan quá mức" mà không nói rằng nếu mọi người *giống hệt nhau* thì con số đó vẫn khoảng 46%.
3. "Chuẩn hóa không ảnh hưởng" chỉ dựa vào trung bình theo người.
4. "Lời hứa chuyển được sang corpus khác".
5. "Máy báo oan" khi chưa nói so với cột điểm nào.
6. Mọi câu về người Việt, về chẩn đoán lỗi, hay về "người học L2" nói chung.

## 11. Điều kiện để mở lại H5

Đủ cả năm: (a) B16 và N10 đã đọc toàn văn; (b) code cho endpoint chính có khoảng tin cậy và đã kiểm chứng bằng mô phỏng; (c) một corpus thứ hai có nhãn tương thích và giấy phép rõ; (d) lý do thực tế cho mức 5%/80%, hoặc chỉ báo cả đường cong; (e) ít nhất một baseline công khai.
