# Cỡ mẫu và thiết kế thống kê cho việc gán nhãn HANU

Ngày 2026-12-31. Đây là bản rà soát có AI hỗ trợ, **không phải** phản biện của chuyên gia con người.

Nhãn bằng chứng: [V] tự kiểm tra ở nguồn gốc; [R] artifact trong repo; [P] đã xuất bản, kèm mức đọc; [C] tính lại; [S] mô phỏng; [A] giả định; [?] chưa rõ. **Mọi khoảng [S] là kết quả của giả định, không phải bằng chứng về người học thật.**

## 1. Kết luận

1. **Mục tiêu chính tốt nhất về mặt thống kê là (1), độ tin cậy của nhãn.** Với 20 người × 10 câu, kappa **của mọi âm gộp lại** có sai số khoảng ±0,03 [S]. Con số này **không** áp dụng cho phụ âm cuối: xem mục 5.6. Hai mục tiêu kia dùng nhãn này làm chuẩn nên phải đứng sau.
2. **Điểm yếu nhất là số người gán, không phải số người nói.** Nếu coi hai người gán là mẫu ngẫu nhiên, kappa dao động khoảng ±0,11, và **không giảm** khi tăng từ 20 lên 100 người nói [S, độ lệch giữa người gán là A]. Chỉ được kết luận về *hai người này, với bản hướng dẫn này*.
3. **20 người × 10 câu đủ** cho độ đồng thuận gộp và cho FPR/recall gộp. **Không đủ** cho kết luận về từng người học, từng âm hiếm hay âm thêm.
4. **Thêm người nói không thay được thêm câu.** Mọi người đọc cùng văn bản. Với 10 câu cố định, tăng từ 20 lên 150 người chỉ giảm sai số cho *câu mới* từ ±0,032 xuống ±0,020 [S].
5. **Kappa cao chưa có nghĩa là nhãn đúng.** Hai người cùng bị chữ viết hay âm chuẩn dẫn dắt sẽ đồng ý với nhau và cùng sai. Cỡ mẫu không sửa được điều này.

## 2. Đầu vào

| Đại lượng | Giá trị | Nguồn |
|---|---|---|
| Âm mỗi câu ARCTIC | 33,5 (20.122 âm / 600 câu); dùng 33 | [R] [JSON](../analysis/speaker_level_and_text_baseline.json), [C] |
| Tỷ lệ lỗi, 4 người Việt của L2-ARCTIC | 23,8–24,4% | [R] [báo cáo](../../docs/reports/v3_l2arctic_all_and_paper1_2026-12-15.md), cùng JSON trên |
| Tỷ lệ lỗi, 11 người Việt của GMU | 27,5% (671/2.436, thay và bỏ) | [R], [C] |
| Phần thay âm trong các lỗi thay/bỏ | 67% (2.488 / 3.691) | [R] [báo cáo](../../docs/reports/m3_m4_multidataset_v2_buckeye_2026-12-10.md), [C] |
| Âm thêm | 0,9% (L2-ARCTIC, mọi L1; số trong ma trận tài liệu lấy từ trích đoạn tìm kiếm) đến 2,7% (GMU) số âm | [R], [C] |
| HANU | 158 người; 1.313 bản thu, 21,06 giờ dùng được; 0 nhãn người | [R] [forensic audit](../REPOSITORY_FORENSIC_AUDIT.md) |
| Bản thu bài 10 câu ARCTIC đã qua QC và căn chỉnh | 123 | [R] báo cáo 2026-12-15 |

**Mức bất đồng thực tế.** N08 ([arXiv 2610.20830](https://arxiv.org/abs/2610.20830)) gán lại 100 câu L2-ARCTIC: FPR 8,38%, FNR 49,24%, precision 44,63%, recall 40,10%, hai số cuối có trọng số chẩn đoán [P, đọc một phần: mục 3.3, 6.1, Bảng 1, phụ lục về cách đếm]. Bài không báo kappa. Từ bốn số này tôi giải ra bảng 2×2 [C]:

| Suy ra từ N08 | Giá trị |
|---|---|
| Tỷ lệ lỗi theo nhãn gốc | 17,7% |
| Tỷ lệ bất đồng đúng/sai | 15,6% |
| **Kappa** | **0,44** |
| Đồng ý riêng trên âm sai | 0,53 |

Kiểm tra: bảng này cho tỷ lệ sai tổng 17,47%, đúng bằng số N08 công bố. Giới hạn: đây là gán lại so với nhãn cũ, không phải hai người cùng quy trình, và có tính âm thêm. Vì vậy mô phỏng chính dùng **kappa 0,45** [A] và thử 0,30–0,75.

## 3. Ba mục tiêu

| | (1) Độ tin cậy của nhãn | (2) Độ đúng của máy so với nhãn | (3) Người–người so với người–máy |
|---|---|---|---|
| **Estimand** (đại lượng cần ước lượng) | Kappa đúng/sai giữa hai người gán đã nêu, trước phân xử | FPR và recall ở **một** ngưỡng khóa trước, so với nhãn đã phân xử | D = trung bình(κ máy–A, κ máy–B) − κ(A, B) |
| **Đơn vị** | Âm đích, cụm theo người nói và câu | Như bên trái | Như bên trái |
| **Quần thể** | Người học giống nguồn HANU, đọc các câu này | Như bên trái, **chỉ** người mà mô hình chưa học | Như (2) |
| **Lấy mẫu** | Mọi người nói, mọi câu, cả hai người gán đủ | Như (1); 20 người P1S01–P1S20 | Như (2) |
| **Endpoint chính** | Kappa và khoảng 95% | Cặp (FPR, recall) | D và khoảng 95% |
| **Endpoint phụ** | Đồng ý riêng trên âm sai và âm đúng; loại lỗi; khoảng cách chuỗi; tỷ lệ phải phân xử | AUC cùng âm đích; đúng âm đọc được khi đã bắt lỗi; so với baseline chỉ dùng lời câu | D theo loại lỗi; FPR/recall của A khi lấy B làm chuẩn |
| **Mô hình phụ** | Logistic hỗn hợp: người gán cố định; người nói, vị trí âm trong câu, người nói × người gán ngẫu nhiên | Tương tự, thêm biến hệ thống | Tương tự |
| **Nhiều phép so** | Một endpoint chính. Holm cho các nhóm âm đã nêu trước | Holm cho hai endpoint và số hệ thống | Một phép |

**Cấu trúc cụm.** Âm nằm trong từ, từ trong câu, câu trong người nói. Nhưng *câu* còn **bắt chéo** với người nói: cùng một vị trí âm được mọi người đọc. Không bao giờ coi các âm là độc lập. Hiệu ứng thiết kế (DEFF, số lần phương sai tăng do cụm) khác nhau theo đại lượng [S], 20 người × 10 câu:

- Kappa: 1,2 cho cùng câu, 1,7 cho câu mới.
- Tỷ lệ lỗi: nửa khoảng ±0,031 thay vì ±0,010 nếu coi độc lập, tức DEFF gần 10.
- Ở 100 người × 10 câu, DEFF của kappa cho câu mới lên 3,4. Không có một DEFF chung.

**Khoảng tin cậy.** Đo tỷ lệ khoảng 95% chứa giá trị thật [S], 1.000 bộ dữ liệu:

| Cách tính | 20 người: cùng câu / câu mới | 60 người: cùng câu / câu mới |
|---|---|---|
| Coi âm là độc lập | 93% / 89% | 92% / 78% |
| Bootstrap theo người nói | 92% / 87% | 92% / 80% |
| Bootstrap theo người nói và câu | 99,6% / 99% | 99,7% / 99% |

Dùng **bootstrap theo người nói** khi chỉ kết luận cho đúng các câu này; nó hơi hẹp. Dùng **bootstrap hai chiều** khi muốn nói về câu mới; nó quá rộng, tức thận trọng.

**Hai người gán là mẫu cố định gồm 2.**

- Nói được: hai người này đồng ý bao nhiêu, ai chặt hơn, trên loại âm nào.
- Không nói được: "người có đào tạo ngữ âm đồng ý ở mức X". Với một cặp thì không ước lượng được phương sai giữa các cặp.
- Muốn nói về người gán nói chung thì cần nhiều người gán. Cách rẻ hơn là thêm người gán trên một phần câu chung, không thêm người nói.

**Dữ liệu thiếu.** `không chắc` và âm không căn được thường **không** ngẫu nhiên. Bỏ chúng làm kappa đẹp lên [S]:

| Cách bỏ | Kappa |
|---|---|
| Không bỏ | 0,45 |
| Bỏ 10% ngẫu nhiên | 0,45 |
| Bỏ 10% khó phân định nhất | 0,49 |
| Bỏ 20% khó phân định nhất | 0,55 |

Vì vậy phải báo ba kết quả: bỏ; coi là bất đồng; coi `không chắc` là một loại riêng. Báo tỷ lệ bỏ theo người. Không loại cả câu: quy tắc cũ đã bỏ 134/600 câu của người Việt [R].

**Phân tích độ nhạy** khóa trước: từng người gán làm chuẩn; coi âm tắc không nhả là sai; **tính cả** từ đọc nhầm (bảng chính đã loại chúng theo protocol V2); chỉ âm có độ tin cao; bỏ từng người nói một.

## 4. Chọn chỉ số

| Lớp gán nhãn | Dùng | Không dùng |
|---|---|---|
| **Phiên âm tự do** (chuỗi âm nghe được) | Khoảng cách chỉnh sửa chia cho độ dài trung bình của hai chuỗi; tách thay/bỏ/thêm. Báo cả hai chiều vì không ai là chuẩn | Kappa trên các cặp sau căn chỉnh như số chính: cách căn chỉnh đã làm tăng độ đồng ý |
| **Đúng/sai trên âm đích** | Cohen's kappa, **luôn kèm** đồng ý riêng trên âm sai và âm đúng | Tỷ lệ đồng ý chung đứng một mình |
| **Loại lỗi** (đúng, thay, bỏ) | Kappa ba loại; đồng ý riêng từng loại; trong các âm cả hai cho là sai, tỷ lệ ghi cùng một âm | Kappa 39 loại gộp: chủ yếu đo các âm đúng |
| **Âm thêm** | Đồng ý riêng 2a/(2a+b+c), số âm thêm trên 100 âm | Kappa, FPR: không có mẫu số "chỗ không thêm" tự nhiên |
| **Khối lượng phân xử** | Tỷ lệ âm và tỷ lệ câu cần người thứ ba | Dùng tỷ lệ này thay cho kappa |

- **Krippendorff's alpha** chỉ cần khi có nhãn thiếu hoặc hơn hai người gán. Với hai người và đủ nhãn, nó gần bằng Scott's pi.
- **Fleiss' kappa** với hai người chính là Scott's pi và không giữ độ chặt riêng của từng người. Không dùng ở đây.
- Kappa phụ thuộc **tỷ lệ lỗi**. Cùng hai người gán (bắt đúng 75% lỗi, cho đúng 95% âm đúng), chỉ đổi tỷ lệ lỗi thật [C]:

| Tỷ lệ lỗi | Đồng ý chung | Kappa | Đồng ý trên âm sai | Đồng ý trên âm đúng |
|---|---|---|---|---|
| 5% | 0,89 | 0,30 | 0,36 | 0,94 |
| 10% | 0,88 | 0,42 | 0,49 | 0,93 |
| 24% | 0,84 | 0,52 | 0,63 | 0,90 |
| 30% | 0,82 | 0,53 | 0,66 | 0,88 |

Đồng ý chung **giảm** trong khi kappa **tăng**. Không so kappa giữa người học, loại âm hay corpus có tỷ lệ lỗi khác nhau, và không đặt một ngưỡng kappa chung. Muốn so các nhóm âm thì phải dùng mô hình có tỷ lệ lỗi riêng từng nhóm và độ nhạy, độ chặt riêng từng người gán; nếu không, chỉ được mô tả từng nhóm.

## 5. Cỡ mẫu

### 5.1 Số người × số câu

Mỗi ô: nửa khoảng 95% cho **cùng câu / câu mới** [S]. Giả định: tỷ lệ lỗi 24% mỗi người gán, kappa 0,45, 33 âm mỗi câu, độ lệch thang ẩn 0,35 giữa người nói và 1,0 giữa các vị trí âm. Mô phỏng 250 bộ câu nên số cuối có sai số khoảng 5%.

**Kappa (mục tiêu 1)**

| Người nói | 5 câu | 10 câu | 20 câu | 40 câu | 10 câu, bốc xoay vòng từ 40 |
|---|---|---|---|---|---|
| 20 | 0,037 / 0,044 | **0,028 / 0,032** | 0,022 / 0,025 | 0,018 / 0,019 | 0,029 / 0,030 |
| 40 | 0,026 / 0,036 | 0,020 / 0,026 | 0,016 / 0,021 | 0,013 / 0,015 | 0,022 / 0,023 |
| 60 | 0,021 / 0,033 | 0,015 / 0,024 | 0,012 / 0,018 | 0,010 / 0,014 | 0,018 / 0,019 |
| 100 | 0,017 / 0,030 | 0,012 / 0,021 | 0,009 / 0,016 | 0,008 / 0,012 | 0,013 / 0,016 |
| 150 | 0,014 / 0,029 | 0,010 / 0,020 | 0,008 / 0,015 | 0,006 / 0,011 | 0,010 / 0,014 |

Cột cuối tốn công như cột 10 câu nhưng cho kết luận về câu mới tốt hơn. Nếu gán hơn 40 người thì nên bốc câu khác nhau cho từng người.

**Mục tiêu 2 và 3, 10 câu mỗi người**

| Người nói | FPR | Recall | D (máy so với người) |
|---|---|---|---|
| 20 | 0,014 / 0,016 | 0,029 / 0,034 | 0,029 / 0,030 |
| 40 | 0,009 / 0,012 | 0,021 / 0,025 | 0,019 / 0,020 |
| 60 | 0,008 / 0,011 | 0,018 / 0,022 | 0,016 / 0,016 |
| 100 | 0,006 / 0,009 | 0,014 / 0,020 | 0,013 / 0,013 |
| 150 | 0,005 / 0,009 | 0,011 / 0,018 | 0,010 / 0,010 |

Máy trong mô phỏng có FPR 0,16 và recall 0,54 [A]. Với 20 người, D phát hiện được với công suất 80% là khoảng 0,04 (2,8 × sai số chuẩn) [S]. Con số này **chỉ đúng cho hai người gán đã chọn**. Nếu người gán là ngẫu nhiên, D dao động khoảng ±0,08 ở cả 20 và 100 người.

### 5.2 Độ nhạy của kappa, 10 câu mỗi người [S]

| Giả định đổi | 20 người | 100 người |
|---|---|---|
| Gốc (chạy lại) | 0,028 / 0,033 | 0,012 / 0,021 |
| Tỷ lệ lỗi 10% | 0,041 / 0,047 | 0,017 / 0,031 |
| Tỷ lệ lỗi 30% | 0,026 / 0,029 | 0,011 / 0,018 |
| Kappa 0,75 | 0,022 / 0,025 | 0,010 / 0,015 |
| 20 âm mỗi câu | 0,034 / 0,039 | 0,014 / 0,026 |
| Người nói lệch nhiều (0,60; ICC khoảng 0,15) | 0,035 / 0,037 | 0,015 / 0,022 |
| Độ chặt đổi theo người nói (0,40) | 0,037 / 0,040 | 0,017 / 0,024 |
| Vị trí âm lệch nhiều (1,5) | 0,026 / 0,036 | 0,012 / 0,028 |
| 10% không căn được, ngẫu nhiên | 0,028 / 0,035 | 0,014 / 0,022 |
| **Người gán ngẫu nhiên** | 0,029 / **0,108** | 0,012 / **0,106** |

ICC là phần phương sai do người nói; ở kịch bản gốc là 0,06. Kết luận về 20 người chỉ đổ khi người gán là ngẫu nhiên.

### 5.3 Từng người học

330 âm mỗi người, coi âm độc lập nên đây là mức **lạc quan** [C]: tỷ lệ lỗi 24% ± 4,6 điểm; FPR 5% ± 2,7 điểm; recall 50% ± 11 điểm; kappa 0,45 ± 0,11. Chỉ báo phân bố giữa người học. Không xếp hạng và không kết luận về một người.

### 5.4 Từng âm

Tần suất và tỷ lệ lỗi lấy từ 4 người Việt của L2-ARCTIC [R]; kappa 0,45 và DEFF 1,5 [A]. Mười câu HANU có thể có tần suất khác.

| Âm | Số âm / số lỗi, 20 người | Kappa ±, 20 người | Kappa ±, 100 người | Người cần cho ±0,10 |
|---|---|---|---|---|
| IH | 412 / 80 | 0,13 | 0,06 | 35 |
| D | 329 / 137 | 0,12 | 0,05 | 29 |
| R | 271 / 97 | 0,14 | 0,06 | 37 |
| DH | 194 / 134 | 0,17 | 0,07 | 55 |
| V | 149 / 55 | 0,18 | 0,08 | 66 |
| UW | 119 / 10 | 0,35 | 0,15 | 239 |
| JH | 40 / 28 | 0,37 | 0,16 | 267 |
| AW | 56 / 5 | 0,49 | 0,22 | 481 |

Quy tắc "ít nhất 30 trường hợp" trong [quy trình cũ](../protocol/ANNOTATION_PROTOCOL.md) cho kappa ±0,37 [C], tức gần như không có thông tin. Nên gộp thành 5–6 nhóm chốt trước (âm cuối, cụm phụ âm, TH/DH, âm xát, nguyên âm, còn lại).

### 5.5 Chẩn đoán và âm thêm

| Người nói | Thay âm mà máy bắt được | Độ đúng chẩn đoán 80% ± | Số âm thêm | Đồng ý trên âm thêm 50% ± |
|---|---|---|---|---|
| 20 | 534 | 4,8 điểm | 59–178 | 10–18 điểm |
| 60 | 1.601 | 2,8 | 178–535 | 6–10 |
| 100 | 2.669 | 2,2 | 297–891 | 5–8 |

Nhị thức, DEFF 2, recall 50% [A]. Đủ cho chẩn đoán gộp, không đủ cho từng cặp âm.

### 5.6 Phụ âm cuối: phần lead bổ sung sau phản biện F

Phản biện F chỉ ra rằng ±0,03 là của mọi âm. Lead đếm trên nhãn công khai của ba người Việt trong L2-ARCTIC (450 câu, 150 câu khác nhau) [C]:

| Nhóm | Số vị trí trong 10 câu (5–95%) | Tỷ lệ lỗi | Trong đó bị bỏ | Kappa ±, 20 người [A: kappa 0,45; DEFF 1,5] |
|---|---|---|---|---|
| Mọi phụ âm cuối từ | 65 (53–76) | 46% | 23% | 0,06 |
| Âm tắc cuối từ | 23 (16–30) | 47% | 30% | **0,10** |
| Âm tắc cuối vô thanh | 12 (7–18) | 38% | 25% | **0,14** |

"Trong đó bị bỏ" là phần trăm trên số vị trí. Đây là L2-ARCTIC, **không phải** 10 câu HANU; số thật cần người có quyền đếm. Bản dữ liệu trên máy chỉ có ba trong bốn người Việt. Script: [final_consonants.py](analysis/final_consonants.py), kết quả [JSON](analysis/final_consonants.json).

Ước lượng của F (27 và 14 vị trí) nằm trong các khoảng này. Tỷ lệ bỏ âm ở đây cao hơn mức 10,5% mà F dùng, nên số trường hợp bỏ âm có thể nhiều hơn F nghĩ. Kết luận của F vẫn đúng: **10 câu là quá ít để nói chắc về âm tắc cuối.**

## 6. Các con số cũ

| Số cũ | Đánh giá | Lý do |
|---|---|---|
| **4.034 âm** cho kappa 0,5 ± 0,05 | Số học đúng, **đơn vị sai** | Tính lại được 4.034 [C]. Nó dùng công thức phương sai đơn giản; công thức đúng cho 3.601 với cùng DEFF 2. Quan trọng hơn: "số âm" không nói gì về số người, số câu và số người gán. 20 × 10 câu (6.600 âm) đủ nhờ cách trải mẫu |
| **200 âm đúng mỗi người** | Số học đúng, **không liên quan** đến mục tiêu 1 và 3 | 10 lần báo oan trên 200 cho khoảng 2,4–9,0% [C]. Không đủ để kết luận về một người; không cần cho FPR gộp |
| **FPR theo từng người** | **Không dùng** làm endpoint | Hướng đó đã đóng. Trước hết phải biết nhãn tin được đến đâu: ở N08, chính con người có FPR 8,38% |
| **Gán đôi 4 trong 20 người** ([hướng dẫn v1](../../docs/paper1_annotation_guide.md)) | **Sai** cho mục tiêu 1 | Bootstrap theo 4 người nói không đáng tin. Cần gán đôi cả 20 |

## 7. Khối lượng

Một bản thu 10 câu, hai người gán. "Lượt nghe" là một người nghe một câu.

| Người nói | Âm | Phán đoán của 2 người | Lượt nghe câu | Âm cần phân xử (15,6%) | Audio | Giờ cho 2 người |
|---|---|---|---|---|---|---|
| 20 | 6.600 | 13.200 | 400 | 1.029 | 19 phút | 22–38 |
| 40 | 13.200 | 26.400 | 800 | 2.058 | 38 phút | 45–77 |
| 60 | 19.800 | 39.600 | 1.200 | 3.087 | 58 phút | 67–115 |
| 100 | 33.000 | 66.000 | 2.000 | 5.146 | 96 phút | 112–192 |

- **Căn cứ giờ:** phiên âm rộng tiếng Hà Lan tốn 35–60 phút cho một phút tiếng nói ([Goddijn & Binnenpoorte 2003](https://lands.cls.ru.nl/cgn/publs/ICPhS_0788.pdf)) [P, một phần]. Riêng giọng đọc, nghe từ đầu là 37 lần, sửa bản máy là 20 lần (Gillis và cộng sự, [bản nháp 2003](https://www.clips.uantwerpen.be/~gillis/assets/pdfs/Phonetic%20Transcription2.pdf)) [P, một phần].
- Độ dài audio dùng trung bình 57,7 giây mỗi bản thu HANU [C].
- **Có thể quá thấp:** nguồn đo người bản ngữ nói tiếng Hà Lan. Chưa có số cho tiếng Anh của người học. Số giờ chưa gồm luyện tập và lượt đối chiếu. Phân xử thêm khoảng 11–19 giờ cho 20 người, nếu người thứ ba nghe hầu hết các câu.
- **Người phân xử phải nghe gần như mọi câu.** Trong mô phỏng, 99,8% câu có ít nhất một chỗ bất đồng [S]. Vậy lượt nghe thực tế gần 3 lần số câu, không phải 2.
- **Công thức sau pilot:** giờ = người nói × câu × (2 × m₁ + m₂) / 60, với m₁ là phút mỗi câu của một người gán và m₂ của người phân xử.

## 8. HANU có đủ không

| Mục tiêu | (a) 20 người HANU-Test | (b) Thêm người từ 158 | Người mới |
|---|---|---|---|
| (1) Độ tin cậy | **Đủ** cho hai người gán đã nêu | Giúp phân tích theo nhóm âm. Người đã dùng để train vẫn dùng được, vì đây không phải đánh giá máy | Không cần |
| (2) Phát hiện | **Đủ** cho FPR/recall gộp | Người ngoài test không dùng được cho mô hình đã học HANU | Cần nếu muốn hơn 24 người và mô hình đã học HANU |
| (2) Chẩn đoán | Đủ khi gộp, không đủ từng cặp âm | Như trên | Như trên |
| (3) Người so với máy | Đủ về người nói, **không đủ về người gán** | Không giúp phần người gán | Không giúp phần người gán |
| Từng người, từng âm hiếm | **Không** | Không cho từng người; UW, JH, AW cần hơn 158 người | Cần bộ câu nhiều âm hiếm hơn |

**Giới hạn của thiết kế (b):**

- Bài 10 câu ARCTIC chỉ có 123 bản thu qua QC và căn chỉnh [R]. Nếu mỗi người có một bản thì tối đa 123 người. Vì vậy hàng 150 người **chưa chứng minh được là làm được** với bài này [?].
- Các câu ARCTIC trùng với văn bản đã dùng để train detector [R]. Vấn đề này của mục tiêu 2 không giảm khi thêm người.
- Đầu ra của mô hình trên 20 người test đã bị xem ít nhất ba lần [R]. Mục tiêu 1 không bị ảnh hưởng nếu người gán không thấy đầu ra đó; mục tiêu 2 thì phải nêu rõ.
- HANU là mẫu thuận tiện, không đại diện cho mọi người Việt học tiếng Anh.

## 9. Đề xuất

1. Lấy **mục tiêu 1** làm chính, với một endpoint: kappa đúng/sai giữa hai người gán trước phân xử, luôn đi kèm đồng ý trên âm sai.
2. Gán đôi **cả 20 người × 10 câu**. Không tăng số người nói trước khi có kết quả này.
3. Nếu có thêm nguồn lực, thứ tự ưu tiên là: người gán thứ ba và thứ tư trên một phần câu chung; rồi thêm câu; rồi thêm người nói.
4. Pilot trên người không thuộc HANU-Test để đo m₁, m₂, tỷ lệ `không chắc` và mức bất đồng. Không dùng pilot để tính kappa chính.
5. Mục tiêu 2 và 3 là phụ. Nếu đồng ý trên âm sai chỉ khoảng 0,5 như N08, thì chỉ được viết "máy lệch so với nhãn", không viết "máy sai".

## 10. Điều chưa biết và cách chạy lại

- Độ lệch giữa người gán (0,2 cho ngưỡng, 0,2 cho độ nhiễu) là giả định, không có dữ liệu. Con số ±0,11 đổi theo nó, nhưng vẫn không giảm khi thêm người nói.
- Mô phỏng coi nhiễu của hai người gán là độc lập. Nếu cả hai cùng nghiêng về âm chuẩn, kappa thật sẽ cao hơn mà nhãn không đúng hơn.
- Độ lệch giữa người học và mức kappa chỉ là giả định; các hàng độ nhạy khác nằm trong JSON.
- Độ lệch theo vị trí âm: lời câu một mình đạt AUC 0,77 trong mô phỏng, so với 0,75–0,85 trong repo [R].

Script [annotation_design.py](analysis/annotation_design.py), kết quả [JSON](analysis/annotation_design.json), kiểm tra [test](analysis/test_annotation_design.py). Cần numpy và scipy. Seed 20270115, mỗi lần chạy khoảng 50 giây; chạy lại cho đúng từng byte trên cùng môi trường: `python annotation_design.py annotation_design.json`.
