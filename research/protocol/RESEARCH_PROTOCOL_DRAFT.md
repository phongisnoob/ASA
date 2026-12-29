# Protocol nghiên cứu (bản nháp, CHƯA KHÓA)

Ngày 2026-12-29. Chi tiết thống kê ở [STATISTICAL_ANALYSIS_PLAN.md](STATISTICAL_ANALYSIS_PLAN.md), phương pháp ở [METHOD_COMPARISON.md](METHOD_COMPARISON.md), dữ liệu ở [DATASET_ELIGIBILITY_MATRIX.md](DATASET_ELIGIBILITY_MATRIX.md).

**Tên tạm:** *Five Percent for Whom? The Cost and Transfer of Per-Learner False-Alarm Budgets in Phone-Level Mispronunciation Detection*

## 1. Bài này nói gì và không nói gì

**Bối cảnh.** Hệ phát hiện lỗi phát âm thường được chỉnh để báo oan khoảng 5% số âm đọc đúng, tính gộp mọi người. Một người học cụ thể có thể bị báo oan nhiều hơn hẳn.

**Đại lượng cần hứa:** "với một người học mới, xác suất họ bị báo oan quá 5% không vượt 20%, **trung bình qua các lần hiệu chuẩn**". Quy tắc đặt ngưỡng để đạt lời hứa này **đã có sẵn** (S01: Duchi và cộng sự, 2025).

**Đóng góp còn lại sau khi thử bác bỏ:**

| | Đóng góp | Bằng chứng cần có |
|---|---|---|
| 1 | **Cái giá**: hứa theo từng người học làm mất bao nhiêu lỗi thật, trên nhiều corpus và hai encoder | RQ1 |
| 2 | **So sánh công bằng** các cách làm ở cùng quy tắc bảo vệ, có chuẩn hóa không cần nhãn, lời câu và từ chối trả lời | RQ2 |
| 3 | **Chuyển giao**: lời hứa còn đúng khi sang corpus khác không, tách khỏi ảnh hưởng của bản thu ngắn | RQ3 |
| 4 | Xác nhận trên người Việt (có điều kiện) | RQ4, cần nhãn HANU-Test |

**Không tuyên bố:** đo FRR từng người đầu tiên (N01 đã làm), ngưỡng riêng từng người đầu tiên (A01, N03), phương pháp thống kê mới, bảo đảm cho *mọi* người học, điểm phát âm.

## 2. Câu hỏi nghiên cứu

| | Câu hỏi | Loại |
|---|---|---|
| **RQ1** | So với ngưỡng gộp 5%, quy tắc 5%/80% theo người nói làm giảm tỷ lệ bắt lỗi bao nhiêu? | Ước lượng, không kiểm định (mất mát là tất yếu) |
| **RQ2** (chính) | Ở cùng quy tắc 5%/80%, trừ trung vị điểm của từng người học có làm thay đổi tỷ lệ bắt lỗi so với điểm thô không? | Kiểm định hai phía |
| **RQ3** (phụ quan trọng) | Ngưỡng đặt trên speechocean762 có giữ lời hứa 80% trên L2-ARCTIC và EpaDB không? | Kiểm định một phía |
| **RQ4** (có điều kiện) | RQ3 trên 20 người HANU-Test | Chỉ khi có nhãn và quyền công bố |

Hai phía ở RQ2 vì hướng chưa rõ. Dữ liệu thăm dò cho hiệu từ −3,2 đến +0,9 điểm, âm ở 9/10 trường hợp nhưng phần lớn nhỏ hơn hai lần sai số chuẩn. Trong mô phỏng, dấu của hiệu đổi theo việc điểm của người học yếu có lệch cao hơn hay không.

## 3. Endpoint

**Endpoint chính (một).** Hiệu tỷ lệ bắt lỗi trung bình theo người học, *chuẩn hóa trừ thô*, trên speechocean762, quy tắc 5%/80%, ngưỡng leave-one-speaker-out từ 250 người. Recall tính trên **175 người có ít nhất 3 âm sai**, nhãn theo đa số chuyên gia. Định nghĩa điểm và nhãn: mục 1 và 6 của kế hoạch thống kê. Ngưỡng ý nghĩa thực tế: **3 điểm phần trăm**.

**Endpoint phụ:**
- RQ1: hiệu tỷ lệ bắt lỗi giữa quy tắc theo người nói và ngưỡng gộp.
- RQ3: số người vượt mức trên từng corpus đích.
- Các phương pháp khác so với điểm thô; quy tắc 5%/90%.
- FRR gộp (micro) và trung bình theo người (macro), FRR cao nhất, FDR, độ phủ khi có từ chối.
- Tỷ lệ bắt lỗi theo nhóm người học ít lỗi, vừa, nhiều lỗi. Chuẩn hóa có thể che lỗi của chính người nhiều lỗi.

## 4. Dữ liệu và vai trò

| Corpus | Vai trò | Người nói hợp lệ, D1 / D2 |
|---|---|---|
| speechocean762 | RQ1, RQ2; nguồn hiệu chuẩn cho RQ3 | 250 / 250 |
| L2-ARCTIC | Đích của RQ3; RQ1 mô tả | 20 / 10, không tính người Việt |
| EpaDB | Đích của RQ3; RQ1 mô tả | 50 / 10, trước khi áp sàn 100 âm đúng |
| GMU (người Việt) | Mô tả; bản thu quá ngắn | 11 / 11 |
| HANU-Test | RQ4, đang khóa | 20 |

**Không gộp corpus.** Mỗi nơi định nghĩa "âm đúng" một kiểu.

**Người Việt trong L2-ARCTIC** (4 người) đã giúp chọn tầng 18 của D1, nên chỉ báo riêng, không nằm trong kiểm định.

## 5. Detector

| | D1 | D2 |
|---|---|---|
| Tên trong repo | `7c19bf8`, fold 4 | Zero-VN 6-spk |
| Encoder | XLS-R 300M, đóng băng, tầng 18 | XLSR-53 (bản espeak), fine-tune |
| Train | 3 người Việt của L2-ARCTIC | 8 người L2-ARCTIC, 27 EpaDB, 32 Buckeye |
| Chọn epoch | PER trên 12% số câu của chính 3 người train | EpaDB dev, nên **loại EpaDB dev** khỏi mọi đánh giá D2 |
| Seed | 42, 52, 62 | 42, 52, 62 (epoch 11, 13, 12; T = 1,5) |
| Điểm | `−log_margin` của M4, chưa hiệu chuẩn | Như D1 |

- **Không train, không chọn lại checkpoint.** Cần chạy suy luận: D2 trên speechocean762 (4.961 câu căn chỉnh được trong 5.000), và những phần D1 mới có posterior.
- Hai encoder khác checkpoint và dữ liệu pretrain nhưng **cùng kiến trúc wav2vec 2.0 large**. Viết "hai encoder", không viết "hai kiến trúc".
- Không run nào của D1 hay D2 train trên speechocean762.

## 6. Chia người nói

- **RQ1, RQ2:** leave-one-speaker-out trên 250 người. Khi đánh giá một người, ngưỡng lấy từ 249 người kia.
- **RQ3:** ngưỡng khóa từ 125 người của phần *train* chính thức. Phần *test* chính thức (125 người) dùng để kiểm tra code trong cùng corpus. L2-ARCTIC và EpaDB là đích.
- **Phần học được** (bảng theo âm, bảng lời câu) học trên 125 người phần *train* của speechocean762, rồi so với điểm thô bằng leave-one-out trên 125 người phần *test*. Không học trên dữ liệu train của D2, vì điểm của D2 ở đó bị quá khớp. RQ2 không có phần học nào nên dùng đủ 250 người.

## 7. Thứ tự thực hiện

1. Người phụ trách duyệt protocol. Giải quyết các mục "phải xong trước khi khóa" ở [PROTOCOL_RISKS.md](PROTOCOL_RISKS.md).
2. Viết code đánh giá và test trên dữ liệu tổng hợp. Phép so sánh chính đã có code và test; RQ1, RQ3 và phần đọc dữ liệu thì chưa.
3. **Commit khóa:** protocol, code, SHA-256 của checkpoint, danh sách người nói, seed. Từ đây chỉ được sửa bằng phụ lục có ngày.
4. Chạy suy luận, rồi chạy phân tích **một lần**.
5. Báo mọi kết quả đã đăng ký, kể cả kết quả âm.

**Mức xác nhận.** Người nói speechocean762 *không* phải dữ liệu chưa ai xem: repo đã báo AUC và FRR gộp trên phần test, báo riêng trẻ em và người lớn, và đã dùng phần *train* để hiệu chuẩn ngưỡng của M4. Điểm thô không dùng bước hiệu chuẩn đó. Chưa thấy ai trong repo xem FRR từng người hay so chuẩn hóa ở đây. Gọi đúng tên: **phân tích đăng ký trước trên dữ liệu đã dùng**. Chỉ RQ4 mới có người nói với nhãn hoàn toàn mới.

## 8. Điều kiện tối thiểu

| Điều kiện | Đạt? | Hệ quả |
|---|---|---|
| Ít nhất 70 người nói | **Có, chỉ nhờ speechocean762.** Cả hai detector: 270. Không có corpus này: 20 | RQ2 chỉ kết luận cho speechocean762 |
| Hai detector khác backbone | Có, nhưng cùng kiến trúc | "Hai encoder wav2vec 2.0" |
| Ba dataset | Có: speechocean762, L2-ARCTIC, EpaDB. Giấy phép EpaDB còn mâu thuẫn | Phải hỏi tác giả EpaDB trước khi công bố |
| Không trùng người nói | Có, sau khi loại EpaDB dev khỏi D2 | Kiểm tra bằng code trước khi chạy |
| Trùng văn bản được nêu rõ | speechocean762 và GMU: 0 câu trùng. L2-ARCTIC và EpaDB: gần như trùng hết với D2 | RQ3 phải báo riêng và kèm baseline lời câu |
| Có xét sai số nhãn | speechocean762 có 5 chuyên gia độc lập | Nhãn theo đa số, thêm phân tích độ nhạy theo từng cột điểm |

## 9. Điều kiện dừng

- Một trong hai bài chưa đọc (B16, N10) đã làm RQ2 hoặc RQ3: dừng và xem lại hướng.
- AUC của điểm thô, nhãn chính, trung bình theo người rồi theo ba seed, dưới 0,65 ở một detector: báo detector đó là không dùng được, không diễn giải RQ2 cho nó.
- Kiểm tra trùng người nói thất bại: dừng.
- Không cách nào hơn điểm thô: **vẫn viết**, kết luận là chi phí của lời hứa và không có cách giảm giá.
