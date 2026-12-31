# Quyết định hướng nghiên cứu

Ngày 2026-12-29. Dựa trên [REPOSITORY_FORENSIC_AUDIT.md](REPOSITORY_FORENSIC_AUDIT.md), [LITERATURE_MATRIX.md](literature/LITERATURE_MATRIX.md) (mã bài A01–L04) và [COMPETITION_AND_SCORING_REVIEW.md](literature/COMPETITION_AND_SCORING_REVIEW.md).

Mọi con số trong mục 1 là **thăm dò** trên các tập đã xem trước. Chúng dùng để chọn hướng, không phải kết quả của paper.

**Cập nhật 2026-12-31: H5 bị NO-GO.** Xem mục 9. Phần dưới giữ nguyên để lưu lịch sử.

**Trạng thái trước đó:** người phụ trách đồng ý hướng H5 ngày 2026-12-29. **Giai đoạn 2 đã thu hẹp H5; mục 8 thay thế các mục 2–4, 6 và 7 ở chỗ nào khác nhau.** Người phụ trách **đã duyệt bản thu hẹp** ngày 2026-12-29. Số RQ ở các mục 1–7 là số cũ; số hiện hành ở [protocol](protocol/RESEARCH_PROTOCOL_DRAFT.md).

## Quyết định

**Bài về kiểm soát báo oan cho từng người học trong phát hiện lỗi phát âm mức âm vị (MDD).**

> **Tên tạm:** *Five Percent for Whom? Per-Learner False-Alarm Control in Phone-Level Mispronunciation Detection*

**Giả thuyết trung tâm.** Một ngưỡng đặt để báo oan 5% *tính gộp* không cho từng người học mức 5%. Phần chênh giữa người học vượt quá nhiễu lấy mẫu khi mỗi người có đủ câu. Muốn hứa với một người học mới thì phải hiệu chuẩn theo đơn vị **người nói**, và lời hứa đó có giá đo được bằng số lỗi bị bỏ sót. Đóng góp chính nằm ở **cái giá đó** (RQ2) và ở việc lời hứa có sống sót khi đổi corpus không (RQ3).

Tên này thay cho "uncertainty-aware hierarchical pronunciation assessment". Dữ liệu hiện có không đỡ được chữ "hierarchical" và "assessment".

## 1. Bằng chứng thăm dò dẫn tới quyết định

Script: [per_learner_feasibility.py](analysis/per_learner_feasibility.py), [selective_feasibility.py](analysis/selective_feasibility.py). Hệ dùng: năm cấu hình A, B, C, D, L của thí nghiệm HANU, ba seed. Bảng ghi cấu hình C nếu không nói khác.

**Trung bình 5% che giấu khác biệt giữa người học.** Ngưỡng đặt trên những người khác trong cùng corpus. Khoảng 95% lấy bằng cách bốc lại người nói, và chỉ là gần đúng khi ít người:

| Corpus | Số người | FRR thấp nhất – cao nhất | Người có FRR ≤ 5% | Độ lệch giữa người nói (khoảng 95%) | Nhiễu do lấy mẫu câu |
|---|---|---|---|---|---|
| L2-ARCTIC, sáu L1 | 14 | 1,9 – 7,0% | 50% | 1,6 điểm (1,0 – 2,0) | 0,4 điểm |
| EpaDB | 20 | 0,5 – 18,9% | 60% | 3,8 điểm (1,6 – 5,6) | 1,3 điểm |
| GMU, người Việt | 11 | 1,7 – 15,3% | 64% | 2,9 điểm (**0,0** – 4,6) | 2,9 điểm |

Phần chênh vượt nhiễu lấy mẫu trên L2-ARCTIC và EpaDB ở cả năm cấu hình. **GMU chưa cho thấy điều đó**: mỗi người chỉ có 4 câu.

Việc khoảng một nửa số người vượt mức trung bình là **hiển nhiên về số học**. Vì vậy phép đo này là động cơ của bài, không phải đóng góp chính.

**Đặt ngưỡng theo người nói giữ được lời hứa, nhưng mất nhiều lỗi thật.** Chia ngẫu nhiên 34 người của L2-ARCTIC và EpaDB thành 20 hiệu chuẩn và 14 kiểm tra, 500 lần:

| Quy tắc | Người học có FRR ≤ 5% | Tỷ lệ bắt lỗi |
|---|---|---|
| Ngưỡng gộp thông thường | 43% (40–49% qua năm cấu hình) | 47% |
| Theo người nói, mục tiêu 80% (danh nghĩa 81% với 20 người) | 81% | 38% |
| Theo người nói, mục tiêu 90% (danh nghĩa 90,5%) | 90% | 30% |

Dòng hai và ba đúng như lý thuyết, vì việc chia ngẫu nhiên làm người nói hoán đổi được. Đây là kiểm tra code, **không phải phát hiện mới**. Trộn hai corpus cũng làm con số 43% thấp hơn so với từng corpus riêng.

**Sang corpus khác: chưa kết luận được.** Với 15 người hiệu chuẩn không phải người Việt, quy tắc 80% để số người GMU vượt mức như sau (ba seed, trên 11 người): A 4/5/4, B 1/1/2, C 4/4/4, D 4/3/4, L 2/2/4. Kỳ vọng là khoảng 2. Nếu người nói hoán đổi được thì vẫn có xác suất khoảng 0,18 gặp từ 4 người trở lên.

**Không thấy bằng chứng rằng L1 của nhóm hiệu chuẩn là nguyên nhân.** Ngưỡng gộp đặt trên 4 người Việt cho FRR 8,9% trên GMU; đặt trên 15 người không phải Việt cho 8,7%. So sánh này lẫn cả số người, corpus và điều kiện thu âm.

**Chuẩn hóa theo người học: kết quả trái chiều, đáng theo nhất.** Trừ trung vị điểm của từng người học (không cần nhãn), so ở cùng tỷ lệ người được bảo vệ. Bảng ghi thay đổi về tỷ lệ bắt lỗi, tính bằng điểm phần trăm:

| Corpus | Mức bảo vệ | A | B | C | D | L |
|---|---|---|---|---|---|---|
| L2-ARCTIC | 80% | −1,7 | −3,1 | −1,6 | −1,4 | −2,4 |
| L2-ARCTIC | 90% | −2,8 | −0,9 | −0,9 | −0,9 | −3,3 |
| EpaDB | 80% | −1,4 | −3,1 | −1,0 | −1,7 | −1,0 |
| EpaDB | 90% | +0,2 | −0,6 | +3,3 | +2,7 | +4,4 |
| GMU | 80% | +1,7 | −3,1 | +2,5 | +3,7 | +2,2 |
| GMU | 90% | +2,3 | +2,2 | +6,2 | +5,5 | +2,2 |

Ngưỡng ở bảng này chọn ngay trên tập đích, nên nó so hai loại điểm chứ không phải hai hệ dùng được. Chưa có khoảng tin cậy. Giả thuyết cho RQ2 và RQ3: chuẩn hóa có hại trong corpus sạch và có lợi khi đổi corpus.

**Một điểm yếu của thiết kế thăm dò.** 10 người EpaDB dev dùng để hiệu chuẩn cũng đã được dùng để chọn epoch và nhiệt độ của mô hình khởi đầu (`docs/reports/paper1_tier2/README.md`). Giai đoạn 2 phải loại họ khỏi nhóm hiệu chuẩn.

**So audio với lời câu.** Khi chọn chỗ nên im lặng, độ tin cậy từ audio tốt hơn bảng lời câu ở 4/4 người (eval_600) và 10–11/11 người (GMU). Kết quả khá dễ đoán, nên đây là baseline bắt buộc chứ không phải trung tâm của bài.

## 2. Năm ứng viên

| | Hướng | Câu hỏi |
|---|---|---|
| H1 | Thích nghi bằng HANU | Nhãn giả lọc theo bất định có giúp MDD cho người Việt không? |
| H2 | Chấm điểm phát âm phân cấp có bất định | Có chấm được âm, từ, câu kèm độ tin cậy không? |
| H3 | Hiệu chuẩn khi đổi L1 | Ngưỡng từ L1 khác có dùng được cho người Việt không? |
| H4 | Từ chối: audio so với lời câu | Audio có biết chỗ nên im lặng tốt hơn lời câu không? |
| **H5** | **Báo oan cho từng người học** | **Mức báo oan đã hứa có đúng cho từng người học mới không, và giá là bao nhiêu?** |

Điểm 1–5, cao là tốt (gánh nặng gán nhãn, chi phí tính toán và rủi ro trùng lặp đã đảo chiều). Đây là đánh giá chuyên môn của lead, không phải số đo.

| Tiêu chí | H1 | H2 | H3 | H4 | H5 | Lý do chính |
|---|---|---|---|---|---|---|
| Tính mới | 2 | 1 | 2 | 3 | 3 | H1: D01, D02. H2: C01–C12. H3: C12, B07. H5: các thành phần đã có, phép đo thì chưa thấy |
| Ý nghĩa khoa học | 3 | 4 | 4 | 3 | 5 | H5 hỏi đúng điều một người học cần biết |
| Khả thi với dữ liệu hiện có | 3 | 1 | 3 | 4 | 3 | H2 không có điểm của người Việt. H5 mới có điểm của 45 người, cần ít nhất 70 |
| Tái lập | 2 | 2 | 3 | 3 | 4 | H5 có thể chạy trọn trên corpus xin được; HANU chỉ là phần thêm |
| Gánh nặng gán nhãn | 2 | 1 | 3 | 4 | 4 | H5 chỉ cần nhãn mới cho phần xác nhận trên HANU |
| Chi phí tính toán | 2 | 2 | 4 | 4 | 3 | H1 phải train nhiều đối chứng và seed. H5 cần train chéo hai detector |
| Rủi ro trùng lặp | 3 | 1 | 1 | 2 | 4 | H3 trùng C12 và báo cáo 14/12 của nhóm. H4 gần các báo cáo XAI |
| Hợp thành một bài | 3 | 2 | 3 | 4 | 5 | Một đại lượng, một câu hỏi |
| **Tổng** | **20** | **14** | **23** | **27** | **31** | |

Khoảng cách không lớn: nếu trừ 2 điểm ở cả tính mới lẫn rủi ro trùng lặp thì H5 chỉ bằng H4 (27). Vì vậy việc đọc B16 và bài FDSE 2022 là điều kiện đi tiếp.

**Lý do mạnh nhất để bác H5:** "trung bình đạt 5% thì khoảng nửa số người vượt" là điều ai cũng đoán được. Bài chỉ đáng viết nếu RQ2 hoặc RQ3 cho kết quả rõ.

**Vì sao đổi so với bản đầu ngày 2026-12-29.** Bản đó chọn H4 kết hợp H3. Sau khi đọc được thân bài DPAC-Net (C12), H3 mất phần lớn tính mới: bài đó đã giữ riêng người Việt, đã dùng conformal ở mức âm vị và đã báo độ phủ theo từng L1. H4 được giữ làm baseline.

## 3. Câu hỏi nghiên cứu

| | Câu hỏi | Bị bác bỏ khi |
|---|---|---|
| **RQ1** | Ở mức báo oan gộp 5%, FRR của từng người học dao động bao nhiêu ngoài nhiễu lấy mẫu, và có lặp lại qua nhiều corpus và detector không? | Trên corpus **chưa xem**, khoảng 95% của độ lệch giữa người nói chạm 0 |
| **RQ2** | Ở **cùng tỷ lệ người học được bảo vệ**, cách nào mất ít lỗi thật nhất? So: ngưỡng gộp chặt hơn, ngưỡng theo âm, chuẩn hóa theo người học, và từ chối trả lời | Không cách nào hơn ngưỡng gộp chặt hơn. Khi đó kết luận là "không có bữa trưa miễn phí" |
| **RQ3** | Lời hứa theo người nói có còn đúng khi đổi corpus, và hiệu chuẩn bằng người cùng L1 có đủ sửa không? | Tỷ lệ người được bảo vệ không thấp hơn mức đã hứa |
| **RQ4** (xác nhận, cần nhãn) | Kết luận của RQ1 và RQ3 có đúng trên 20 người Việt mới của HANU-Test không? | Theo ngưỡng khóa trước khi mở nhãn |

**Điểm mấu chốt của RQ2.** Quy tắc theo người nói thực chất chọn một ngưỡng chặt hơn, nên nó *luôn* bớt báo oan. So nó với ngưỡng gộp 5% rồi gọi là cải tiến là so sánh không công bằng. Mọi phương pháp phải được so trên đường (tỷ lệ người được bảo vệ, tỷ lệ bắt lỗi).

## 4. Đóng góp và điều kiện tối thiểu

| | Đóng góp | Được tuyên bố khi | Nếu không đạt |
|---|---|---|---|
| 1 | Phép đo báo oan theo từng người học, tách khỏi nhiễu lấy mẫu | Ít nhất 3 corpus, ít nhất 70 người nói, ít nhất 2 detector khác backbone, không người nào đã dùng để train | Không có bài |
| 2 | Quy trình hiệu chuẩn theo người nói, kèm số người tối thiểu và giá phải trả | Tỷ lệ bảo vệ đạt mức danh nghĩa trên người nói giữ riêng | Chỉ báo là quan sát |
| 3 | So sánh các cách thích nghi theo người học ở cùng mức bảo vệ | Có đủ baseline L01, ngưỡng theo âm, lời câu | Báo kết quả âm |
| 4 | Xác nhận trên người Việt mới | 20 người HANU-Test có nhãn, ít nhất 12 người có hai lượt gán, protocol khóa trước, có quyền công bố | **Bỏ** mục này và bỏ mọi câu về HANU trong phần tóm tắt |

**Không nhận là mới:** lý thuyết conformal cho nhóm (E11, E12, L03), chuẩn hóa theo người nói (L01), hiệu chuẩn GOP (A09), margin trên CTC (A04, A05, A07), MDD theo L1 (B08, C12).

**Bỏ hẳn khỏi bài:** điểm 0–100, band IELTS/TOEFL/CEFR, chấm mức từ và câu, giải thích bằng LLM, "thích nghi L1", "đầu tiên", "SOTA".

**HANU không nhãn** chỉ có thể là phân tích phụ: phần riêng do HANU (C − L) khoảng 0,003–0,004 AUC trên hai tập người Việt. Nếu đưa vào thì phải có đối chứng xáo nhãn và đối chứng giọng không phải Việt.

## 5. Red-team

| Reviewer sẽ nói | Chỗ yếu thật | Cách xử lý |
|---|---|---|
| "Incremental combination" | Thống kê theo nhóm và conformal đều có sẵn | Đóng góp đặt ở phép đo và so sánh công bằng. Không đặt tên phương pháp mới nếu nó không thắng ở RQ2 |
| "Known method reimplementation" | Quy tắc theo người nói là thống kê thứ tự cơ bản | Nói thẳng, dẫn E11, E12, L03 |
| "No human ground truth" | Đúng với HANU | RQ1–RQ3 chỉ dùng corpus có nhãn người. HANU chỉ vào khi có nhãn |
| "Dao động là do người gán nhãn, không phải do mô hình" | **Mạnh nhất.** Bài báo L2-ARCTIC không công bố độ đồng thuận. Theo bài công bố EpaDB năm 2019, một người gán toàn bộ, nên *khác annotator* không giải thích được dao động ở đó, nhưng sai sót của người đó thì có thể (F02) | Phần EpaDB gán hai lượt chỉ có 4 câu mỗi người: đủ cho ước lượng gộp, không đủ cho từng người. Nếu không tách được thì viết "chênh lệch so với nhãn", không viết "báo oan do mô hình" |
| "Data leakage" | 96,4% câu test LOSO và 150/153 câu eval_600 có văn bản trùng tập train | Báo riêng câu đã gặp và chưa gặp, kèm baseline lời câu |
| "Small speaker count" | 4 người Việt trong L2-ARCTIC, 11 trong GMU | Đơn vị phân tích là người nói. Mở rộng sang 24 người L2-ARCTIC, 50 EpaDB và 250 speechocean762 |
| "Metric mismatch" | speechocean762 chấm 0–2, GMU suy lỗi từ IPA | Không gộp corpus; báo từng corpus, định nghĩa "âm đúng" riêng cho mỗi nơi |
| "Người học kém thì FRR tự nhiên cao" | Có thể đúng | Báo quan hệ giữa FRR và tỷ lệ lỗi của người học; đây là một phần của RQ1 |
| "Trùng với bài khác của nhóm" | OP2, DirectMDHead và hiệu chuẩn L1 đã có trong báo cáo cũ | Tác giả phải chốt ranh giới trước khi viết |

## 6. Số người nói và công suất

- Quy tắc theo người nói cần ít nhất 4 người hiệu chuẩn để hứa 80%, 9 người để hứa 90% và 19 người để hứa 95%. Số âm vị không thay thế được số người.
- Lời hứa là *trung bình* qua các lần chọn tập hiệu chuẩn, không phải bảo đảm cho một tập cụ thể.
- HANU-Test có 20 người. Để bác bỏ "ít nhất 80% người học được bảo vệ" cần tối đa 12/20 người đạt (p một phía 0,032). Công suất là 0,94 nếu tỷ lệ thật là 45%, 0,75 nếu là 55%, và chỉ 0,40 nếu là 65%.
- Vậy HANU-Test phát hiện được thất bại lớn. Nó **không** chứng minh được rằng lời hứa giữ đúng.

## 7. Phải xong trước khi khóa protocol

1. Chạy ít nhất hai detector trên toàn bộ người nói có nhãn, theo nếp không người nào vừa train vừa kiểm tra.
2. Ước lượng gộp mức bất đồng giữa hai annotator trên EpaDB (4 câu mỗi người, không đủ để nói về từng người).
3. Đọc B16 và bài FDSE 2022 về người Việt. Nếu một bài đã đo báo oan theo người học thì xem lại quyết định này.
4. Sửa hướng dẫn gán nhãn `docs/paper1_annotation_guide.md`:

| Vấn đề | Đề xuất |
|---|---|
| Người gán thấy sẵn âm canonical | Một phần ngẫu nhiên gán mù, báo chênh lệch |
| Câu có `*` hoặc `err` bị bỏ cả câu | Chỉ che âm đó, báo tỷ lệ che |
| Không phân biệt "đã nghe, không lỗi" với "chưa nghe" | Đánh dấu đã duyệt từng từ, ghi giờ bắt đầu và kết thúc |
| Âm tắc cuối không nhả hơi tính là đúng | Thêm nhãn riêng, chấm theo cả hai cách. C12 cũng thấy đây là chỗ sai chính của người Việt |
| Chỉ 4 người nói có hai lượt gán | Ít nhất 12, tốt nhất cả 20 |

5. Khóa bằng một commit riêng: detector, checkpoint, ngưỡng, quy tắc, code và SHA-256. HANU-Test là 20 người P1S01–P1S20. Ghi rõ đầu ra không nhãn trên tập này đã bị xem ít nhất ba lần. Mở nhãn một lần.
6. Có hồ sơ đồng thuận, đạo đức và quyền công bố của HANU.

## 8. Cập nhật giai đoạn 2: H5 bị thu hẹp

### Phần nào đã bị bác bỏ

| Ý ở giai đoạn 1 | Kết quả kiểm tra | Nguồn |
|---|---|---|
| "Phép đo thì chưa thấy" | **Sai.** FRR từng người đã được in cho 5 người, một âm | N01 |
| Quy trình hiệu chuẩn theo người nói là đóng góp số 2 | **Đã có đúng quy tắc này** | S01, Algorithm 2 |
| Ngưỡng riêng cho từng người | Đã có từ 2000 và 2009 | A01, N03 |
| "Sang GMU, lời hứa có thể hụt" | Phần lớn có thể do bản thu chỉ có 4 câu. Cắt người hiệu chuẩn còn 4 câu thì số người vượt mức ở cấu hình C giảm từ 4 xuống 3 | [pilot_variance.json](analysis/pilot_variance.json) |
| "Chuẩn hóa có hại trong corpus sạch, có lợi khi đổi corpus" | Chưa kết luận được. Sai số chuẩn 1,9–4,6 điểm, hiệu quan sát được từ −3,2 đến +0,9 điểm | như trên |
| Chỉ có điểm cho 45 người | Chỉ đúng với họ cấu hình HANU | [DATASET_ELIGIBILITY_MATRIX.md](protocol/DATASET_ELIGIBILITY_MATRIX.md) |

### Phần nào còn lại

> Chưa tìm thấy bài nào đặt ngưỡng MDD nhiều âm cho người học L2 theo một mục tiêu FRR **cho từng người học mới**, rồi báo cái giá bằng số lỗi bị bỏ sót và kiểm tra khi đổi corpus.

Đây là đóng góp **thực nghiệm**, không phải phương pháp. Câu trên còn phụ thuộc hai bài chưa đọc được (B16, N10).

**Tên tạm mới:** *Five Percent for Whom? The Cost and Transfer of Per-Learner False-Alarm Budgets in Phone-Level Mispronunciation Detection*

### Chấm lại

| Tiêu chí | H3 cũ → mới | H4 cũ → mới | H5 cũ → mới | Lý do |
|---|---|---|---|---|
| Tính mới | 2 → 2 | 3 → 3 | 3 → **2** | N01, S01, N03 |
| Khả thi | 3 → 4 | 4 → 5 | 3 → 4 | speechocean762 có 250 người hợp lệ cho cả hai detector |
| Chi phí tính toán | 4 → 4 | 4 → 4 | 3 → 4 | Không phải train, chỉ chạy suy luận |
| Rủi ro trùng lặp | 1 → 1 | 2 → 2 | 4 → **3** | Đo từng người rất dễ làm; nhóm khác có thể thêm nhanh |
| Các tiêu chí khác | giữ | giữ | giữ | |
| **Tổng** | 23 → **24** | 27 → **28** | 31 → **31** | |

H1 (20) và H2 (14) không có bằng chứng mới. Điểm là đánh giá của lead, không phải số đo. H5 hơn H4 **3 điểm**, ít hơn trước. Cần nói thẳng: hai đóng góp chính ban đầu của H5 đều mất, và tổng giữ được 31 chỉ nhờ tăng điểm khả thi và chi phí tính toán, không phải nhờ ý tưởng mạnh hơn.

**Quyết định: giữ H5 bản thu hẹp, H4 là dự phòng.** Lý do: câu hỏi về cái giá vẫn chưa thấy ai trả lời, kết quả âm vẫn viết được, và H4 dùng lại được cùng dữ liệu và code. Không có hướng thay thế nào mạnh hơn rõ rệt.

### Đính chính số liệu

- Mục 6 ghi HANU-Test bác lời hứa khi tối đa 12/20 người đạt, p = 0,032. Quy tắc giữ nguyên nhưng **p đúng là 0,042**, vì 20 người dùng chung một ngưỡng. Công suất khi thật ra chỉ bảo vệ 50% là 0,87.
- Mục 7, việc 2 (hai annotator của EpaDB) chưa làm được: nhãn người thứ hai không có trên máy.
- Nhãn chính của speechocean762 đổi sang **đa số chuyên gia** sau phản biện độc lập. Xem mục 6 của [kế hoạch thống kê](protocol/STATISTICAL_ANALYSIS_PLAN.md).
- FRR từng người trên EpaDB ở mục 1 bị lệch vì repo bỏ 54% số câu, và bỏ nhiều hơn ở người yếu. Không dùng để kết luận.

## 9. Kết quả giai đoạn 2.5: NO-GO

Mục này thay thế quyết định ở mục 8. Đầy đủ ở [GO_NO_GO_DECISION.md](phase2_5/GO_NO_GO_DECISION.md).

- **Điều bị bỏ sót ở mục 1 và 8:** phần lớn "cái giá" là nhiễu của bản thu ngắn. Con số "38% so với 47%" ở mục 1 vì thế không đo khác biệt giữa người học.
- **Kiểm tra chuyển corpus không khả thi** với dữ liệu hiện có.
- **Bảng điểm 31 so với 28 ở mục 8 không còn dùng được**, vì điểm khả thi của H5 dựa trên thiết kế đã bị bác.
- **H4** không đủ thành một bài riêng.
- **Đáng kiểm tra tiếp:** H6, ảnh hưởng của nhãn tham chiếu lên báo oan từng người học. Chưa phải hướng được duyệt.

**Cập nhật cùng ngày:** H6 đã được kiểm tra và **NO-GO**. Đổi nhãn tham chiếu làm ít người học đổi phía hơn cả việc thu âm lại họ. Xem [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md).
