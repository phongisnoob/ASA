# Phase 4: nhiễu, vang, kênh thu và câu hỏi học tắt

Mọi số lấy từ `results/xai_faithfulness_v2/phase_4/`; bảng đủ ở [phase_4_tables.md](phase_4_tables.md). Ngoặc vuông là khoảng t 95% theo người nói. Kế hoạch: [phase_4_plan.md](phase_4_plan.md), commit `e026b0c`, trước khi chấm. **Mọi biến đổi đều là mô phỏng**, không có phòng, điện thoại hay micro thật.

**Sửa sau review:** [review độc lập](phase_4_agent_review.md) phát hiện bộ mô phỏng vang khuếch đại phần dưới 20 Hz thêm 16–28 dB, điều không phòng thật nào có. Bản sửa lọc thông cao 100 Hz cho các tiếng vọng, theo Allen & Berkley 1979; code commit ở `68eb8fc` trước khi chấm lại. Báo cáo dùng số mới. Số cũ giữ ở `robustness_before_reverb_fix.json` và cho cùng kết luận với mức giảm nhỏ hơn.

## 1. Trả lời ngắn
- **Cả hai hệ kém đi khi có nhiễu trên cả câu, vang 0,6 giây và băng điện thoại.** Trên EpaDB, ROC-AUC giảm 0,005–0,026 (DirectMD) và 0,013–0,051 (7c19bf8). Babble 5 dB làm giảm đến 0,036 và 0,083.
- **Hại thực tế lớn nhất là báo sai oan.** Với ngưỡng OP1 giữ nguyên, 7c19bf8 đánh dấu 6,3% âm đúng khi sạch, 13,1% với babble 10 dB và 19,6% với babble 5 dB (EpaDB).
- **Nhiễu chỉ ở khoảng lặng: mức giảm rất nhỏ** (−0,003 và −0,004), không có ý nghĩa sau Holm ở phép thử chính. **Với 7c19bf8, kết luận này phụ thuộc cách chuẩn hóa:** giữ nguyên chuẩn hóa của câu sạch thì mức giảm gần như cũ nhưng có ý nghĩa (mục 3).
- **Không tìm thấy bằng chứng hai hệ học tắt qua nền hay kênh thu**, nhưng probe chỉ bắt được dấu hiệu mạnh, nên chưa loại trừ được (mục 5).
- **Chỉ biết âm đích là âm gì đã đoán lỗi khá tốt:** AUC 0,851 trên EpaDB test, 0,756 trên L2-ARCTIC. **Trên EpaDB, điểm thô của 7c19bf8 (0,765) thấp hơn mức đó**; DirectMD (0,914) cao hơn 0,063.

## 2. Dữ liệu và rò rỉ
EpaDB test: 10 người, 353 câu (của 355; 2 câu không có file căn chỉnh M2), 5.698 âm, 979 lỗi. L2-ARCTIC: 4 người, 600 câu, 20.122 âm, 4.905 lỗi. 7c19bf8 không chấm được 2 và 34 âm (không chứa tâm khung nào) ở mọi điều kiện như nhau; các âm này bị loại khỏi hệ đó. Cách loại này được thêm sau kế hoạch; 25 trong 36 âm là âm sai, nên recall của 7c19bf8 cao hơn thật một chút.

| Kiểm tra (`split_audit.json`) | Kết quả |
|---|---|
| Người nói chung giữa huấn luyện/dev, test và nguồn babble | không |
| File audio trùng | không |
| Lời câu trùng với dữ liệu huấn luyện encoder M3 | 99% câu test EpaDB; 73–83% câu L2-ARCTIC |
| Lời câu trùng giữa dev và test | 97% câu dev EpaDB có lời xuất hiện trong test; L2-ARCTIC: 59–69% giữa hai người nói |
| Nhãn thiết bị, phòng thu | không có trong manifest, nên **không kiểm được** rò rỉ thiết bị |
| Câu L2-ARCTIC không rõ lời trong manifest | 134/600: babble có thể nói cùng câu, bởi người khác |

Lời câu trùng nghĩa là kết quả nói về **người nói mới trên câu quen**, không phải câu mới.

## 3. Phép thử chính (EpaDB, Holm trên 8)

| Đổi ROC-AUC trong từng người nói | DirectMD | p | 7c19bf8 | p |
|---|---|---|---|---|
| Bản sạch (AUC) | 0,914 | | 0,765 | |
| Nhiễu 10 dB chỉ ở khoảng lặng | −0,003 [−0,010; 0,003] | 0,25 | −0,004 [−0,007; 0,000] | 0,10 |
| Nhiễu 10 dB cả câu | −0,013 [−0,021; −0,005] | 0,031 | −0,029 [−0,045; −0,014] | 0,016 |
| Vang 0,6 giây | −0,026 [−0,036; −0,017] | 0,016 | −0,051 [−0,074; −0,028] | 0,016 |
| Điện thoại | −0,005 [−0,009; −0,002] | 0,029 | −0,013 [−0,022; −0,003] | 0,031 |

Trước khi sửa, vang cho −0,018 (p 0,016) và −0,029 (p 0,039).

**Nhiễu ở khoảng lặng, giữ nguyên chuẩn hóa của câu sạch.** Kế hoạch có đối chứng này, bản đầu của báo cáo quên nêu; lần soát cuối phát hiện. DirectMD: −0,003 [−0,009; 0,003], p 0,23. 7c19bf8: −0,0045 [−0,0076; −0,0013], p 0,018; thay vào họ 8 phép thì p Holm là 0,035. Trên L2-ARCTIC cả hai gần 0 (−0,001 và −0,000).

Hai dòng nhiễu lặp lại kết quả đã có ở nhánh tham chiếu; vang và điện thoại là mới. Trên L2-ARCTIC cả bốn điều kiện cùng dấu ở cả hai hệ (vang: −0,042 và −0,044). Năm đầu DirectMD huấn luyện với seed khác nhau cho kết quả gần nhau (vang: −0,019 đến −0,028 trên EpaDB).

![Đổi AUC theo điều kiện](figures/phase_4_auc.png)

**So với chỉ biết âm đích (hậu nghiệm, `exploratory.json`).** Một mô hình chỉ biết âm đích là âm gì, học trên người nói khác:

| ROC-AUC trong từng người nói, bản sạch | EpaDB | L2-ARCTIC |
|---|---|---|
| Chỉ biết âm đích | 0,851 | 0,756 |
| DirectMD | 0,914 | 0,899 |
| 7c19bf8 | **0,765** | 0,888 |
| DirectMD, chỉ so các ca của **cùng một âm** | 0,830 [0,803; 0,858] | 0,849 [0,830; 0,868] |
| 7c19bf8, chỉ so các ca của cùng một âm | 0,683 [0,658; 0,708] | 0,847 [0,820; 0,874] |

AUC của 7c19bf8 tính trên điểm thô, chưa kể ngưỡng riêng từng âm của M4. Hai dòng cuối bỏ hẳn lợi thế từ tên âm nên là thước đo sạch hơn cho việc "nghe": cả hai hệ đều hơn mức ngẫu nhiên 0,5 rõ rệt.

## 4. Điều người học nhận được
![Đổi tỉ lệ báo sai oan](figures/phase_4_false_rejection.png)

Ngưỡng OP1 đóng băng từ dev, bộ EpaDB:

| Điều kiện | DirectMD: báo oan | bắt được lỗi | 7c19bf8: báo oan | bắt được lỗi |
|---|---|---|---|---|
| Sạch | 8,0% [6,5; 9,5] | 73,4% | 6,3% [4,8; 7,9] | 46,8% |
| Babble 10 dB | 9,6% [7,3; 12,0] | 67,2% | 13,1% [8,5; 17,6] | 55,4% |
| Babble 5 dB | 12,0% [9,6; 14,3] | 68,3% | 19,6% [12,7; 26,5] | 60,5% |
| Vang 0,3 giây | 10,6% [8,5; 12,8] | 75,2% | 8,5% [6,2; 10,8] | 50,8% |
| Vang 0,6 giây | 13,5% [11,2; 15,8] | 73,1% | 14,0% [10,8; 17,2] | 57,5% |
| Điện thoại | 10,1% [8,1; 12,1] | 74,5% | 6,9% [4,9; 9,0] | 50,0% |

- Báo oan tăng ở cả hai hệ. Với 7c19bf8 số lỗi bắt được cũng tăng, vì điểm bị đẩy **lên** cho mọi âm; chỉ nhìn recall sẽ tưởng hệ tốt lên. Với DirectMD, nhiễu làm số lỗi bắt được **giảm**.
- **Quyết định OP1/OP2 của 7c19bf8 ở phase này** dùng cách phủ quyết của v1 (so theo tâm khung), không phải cách của M4 (cả vùng thu nhận), như R06 trong sổ rủi ro. Tính lại trên bản sạch EpaDB test (`phase_5/veto_timing.json`): 3 quyết định đổi, báo oan 6,35% → 6,32%, bắt được lỗi 46,7% → 46,9%. AUC không bị ảnh hưởng. Các điều kiện nhiễu chưa được tính lại đầy đủ.
- **Khác nhau nhiều giữa người nói:** với babble 5 dB, 7c19bf8 báo oan từ 10,4% đến 35,1% tùy người.
- Vang 0,6 giây ảnh hưởng âm tắc rõ nhất: tỉ lệ âm tắc bị đánh dấu tăng từ 16,7% lên 30,7% (DirectMD) và 10,9% lên 26,9% (7c19bf8), tính trên cả âm đúng và sai.
- **Nhiễu chỉ ở âm đích** (10 dB, mẫu Phase 3) đổi điểm 1,30 và 1,72 logit; nhiễu chỉ ở 100 ms xung quanh đổi 0,70 và 0,83. Nhiễu ở chính âm đích làm khoảng cách sai–đúng của 7c19bf8 giảm 0,99 [0,33; 1,65] trên EpaDB và của cả hai hệ giảm 1,47 và 1,87 trên L2-ARCTIC; ở DirectMD trên EpaDB không rõ (0,21 [−0,26; 0,69]). Nhiễu quanh âm đích làm khoảng cách sai–đúng của DirectMD giảm 0,44 [0,23; 0,66] trên EpaDB; ở 7c19bf8 và ở L2-ARCTIC cùng dấu nhưng khoảng tin cậy chạm 0.
- Tiếng nền phòng trên EpaDB không đều: ở mức 10 dB danh nghĩa, tỉ số thật trong khoảng lặng trải từ −9 đến 33 dB (5–95%). Kết quả gần 0 của riêng loại nhiễu này vì thế yếu hơn; nhiễu hồng và babble không phụ thuộc điều này.

## 5. Nhạy, dự đoán được nhãn, hay học tắt?
![Probe nền](figures/phase_4_probes.png)

25 đặc trưng về khoảng lặng, thời lượng và phổ **không thêm gì** cho việc đoán lỗi trong từng người nói: mức tăng AUC từ −0,012 đến 0,000. Mức âm là do học quá khớp: gán đặc trưng của câu khác cũng cho mức âm tương tự. Khoảng tin cậy không lần nào nằm trên 0, nên không đạt tiêu chuẩn của kế hoạch. Các đặc trưng này nhận ra người nói ở 97% và 93% số câu, nên chúng không vô dụng.

**Probe này bắt được dấu hiệu mạnh tới đâu?** Cấy một đặc trưng tương quan `r` với tỉ lệ lỗi của câu (hậu nghiệm, 10 lần mỗi mức):

| r | EpaDB: cả 25 / riêng đặc trưng đó | L2-ARCTIC: cả 25 / riêng đặc trưng đó |
|---|---|---|
| 0,3 | 0% / 20% | 0% / 40% |
| 0,5 | 0% / 70% | 10% / 70% |
| 0,8 | 0% / 100% | 100% / 100% |
| 1,0 (một lần) | tìm thấy / tìm thấy | tìm thấy / tìm thấy |

Vì vậy kết quả âm chỉ loại trừ được dấu hiệu **rất mạnh, tuyến tính, ở mức cả câu**. Nó không kiểm khoảng lặng ngay cạnh âm đích, và ngay cả dấu hiệu hoàn hảo cũng chỉ thêm khoảng 0,02 AUC.

| Mức bằng chứng | Kết quả |
|---|---|
| Điểm nhạy với nền/kênh | **Có**, ở cả hai hệ |
| Nền dự đoán được nhãn | **Không thấy** |
| Học tắt qua nền/kênh | **Không có bằng chứng**: thiếu điều kiện "nền dự đoán nhãn khi huấn luyện"; đã kiểm phần huấn luyện head (EpaDB dev, L2-ARCTIC), **chưa** kiểm dữ liệu huấn luyện encoder M3 |
| Vấn đề khi triển khai | **Có**: nhiễu cả câu, vang 0,6 giây, điện thoại |

Trên L2-ARCTIC, đặc trưng nền giải thích 23% phương sai điểm trung bình câu của DirectMD ở người lạ; với 7c19bf8 chỉ 2%, và trên EpaDB không giải thích được gì ở cả hai hệ. Riêng số này chỉ nói điểm đi cùng đặc trưng, vì phổ tiếng nói cũng mang giọng và nội dung câu; chỉ có 4 người nói.

**Điều probe không trả lời được:** nó so sánh trong từng người nói. Nếu kênh thu cố định theo người và người đó có nhiều lỗi hơn, phép đo này không thấy. Với 10 và 4 người, không đủ số người để kiểm.

**Tên âm đích** là chuyện khác. Nó dự đoán nhãn (AUC 0,851) và Phase 3 cho thấy DirectMD dùng nó. Nhưng đó là đầu vào hợp lệ, không phải nhiễu. Hệ quả là một phần AUC của detector không đến từ việc nghe; nên báo kèm AUC trong cùng một âm.

## 6. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Với các biến đổi mô phỏng này, hai hệ mất 0,005–0,051 AUC ở ba điều kiện có ý nghĩa | Hệ bền (hoặc không bền) ở lớp học, điện thoại thật |
| Báo oan tăng khi có nhiễu và vang | Nhiễu giúp bắt được nhiều lỗi hơn |
| Không tìm thấy bằng chứng học tắt qua nền trong từng người nói | Hai hệ không học tắt |
| Nhiễu ở khoảng lặng chỉ làm AUC giảm rất ít (dưới 0,005); với 7c19bf8, có ý nghĩa hay không tùy cách chuẩn hóa | Hai hệ không nghe khoảng lặng |

## 7. Còn chặn
| Việc | Cần gì |
|---|---|
| Phòng, thiết bị thật | ghi âm cùng câu qua nhiều thiết bị, hoặc được phép tải bộ RIR/MUSAN |
| Rò rỉ thiết bị | nhãn thiết bị cho từng câu |
| Câu mới | bộ test có lời không trùng với phần huấn luyện |
| Học tắt giữa các người nói | nhiều người nói hơn, mỗi người nhiều kênh thu |
