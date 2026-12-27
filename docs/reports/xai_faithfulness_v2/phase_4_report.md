# Phase 4: nhiễu, vang, kênh thu và câu hỏi học tắt

Mọi số lấy từ `results/xai_faithfulness_v2/phase_4/`; bảng đủ ở [phase_4_tables.md](phase_4_tables.md). Ngoặc vuông là khoảng t 95% theo người nói. Kế hoạch: [phase_4_plan.md](phase_4_plan.md), commit `e026b0c`, trước khi chấm. **Mọi biến đổi đều là mô phỏng**, không có phòng, điện thoại hay micro thật.

## 1. Trả lời ngắn
- **Cả hai hệ kém đi khi có nhiễu trên cả câu, vang mạnh và băng điện thoại**, mức giảm nhỏ đến vừa: ROC-AUC mất 0,005–0,029 ở bốn điều kiện chính, đến 0,083 với babble 5 dB trên EpaDB.
- **Hại thực tế lớn nhất là báo sai oan.** Với ngưỡng OP1 giữ nguyên, 7c19bf8 đánh dấu 6,3% âm đúng khi sạch, 13,1% với babble 10 dB và 19,6% với babble 5 dB (EpaDB).
- **Nhiễu chỉ ở khoảng lặng không làm AUC giảm có ý nghĩa** (−0,003 và −0,004).
- **Không có bằng chứng hai hệ học tắt qua nền hay kênh thu.** Đặc trưng nền không giúp đoán nhãn, kể cả trong phần huấn luyện. Đây là "không tìm thấy", không phải "đã loại trừ" (mục 5).
- **Chỉ biết âm đích là âm gì đã đoán lỗi khá tốt:** AUC 0,851 trên EpaDB test, 0,756 trên L2-ARCTIC. Cần để số này cạnh mọi AUC của detector.

## 2. Dữ liệu và rò rỉ
EpaDB test: 10 người, 353 câu, 5.698 âm, 979 lỗi. L2-ARCTIC: 4 người, 600 câu, 20.122 âm, 4.905 lỗi. 7c19bf8 không chấm được 2 và 34 âm (không chứa tâm khung nào) ở mọi điều kiện như nhau; các âm này bị loại khỏi hệ đó.

| Kiểm tra (`split_audit.json`) | Kết quả |
|---|---|
| Người nói chung giữa huấn luyện/dev, test và nguồn babble | không |
| File audio trùng | không |
| **Lời câu trùng** | **97% câu dev EpaDB có lời xuất hiện trong test**; L2-ARCTIC: 59–69% giữa hai người nói |
| Nhãn thiết bị, phòng thu | không có trong manifest, nên **không kiểm được** rò rỉ thiết bị |
| Câu L2-ARCTIC không rõ lời trong manifest | 134/600: babble có thể nói cùng câu, bởi người khác |

Lời câu trùng nghĩa là kết quả nói về **người nói mới trên câu quen**, không phải câu mới.

## 3. Phép thử chính (EpaDB, Holm trên 8)

| Đổi ROC-AUC trong từng người nói | DirectMD | p | 7c19bf8 | p |
|---|---|---|---|---|
| Bản sạch (AUC) | 0,914 | | 0,765 | |
| Nhiễu 10 dB chỉ ở khoảng lặng | −0,003 [−0,010; 0,003] | 0,25 | −0,004 [−0,007; 0,000] | 0,10 |
| Nhiễu 10 dB cả câu | −0,013 [−0,021; −0,005] | 0,039 | −0,029 [−0,045; −0,014] | 0,016 |
| Vang 0,6 giây | −0,018 [−0,030; −0,007] | 0,016 | −0,029 [−0,047; −0,011] | 0,039 |
| Điện thoại | −0,005 [−0,009; −0,002] | 0,035 | −0,013 [−0,022; −0,003] | 0,039 |

Hai dòng nhiễu lặp lại kết quả đã có ở nhánh tham chiếu; vang và điện thoại là mới. Trên L2-ARCTIC cả bốn điều kiện cùng dấu ở cả hai hệ (vang: −0,028 và −0,028). Năm đầu DirectMD huấn luyện với seed khác nhau cho kết quả gần nhau (vang: −0,013 đến −0,020 trên EpaDB).

![Đổi AUC theo điều kiện](figures/phase_4_auc.png)

AUC của 7c19bf8 tính trên điểm thô, chưa kể ngưỡng riêng từng âm của M4, nên thấp hơn khả năng thật của hệ.

## 4. Điều người học nhận được
![Đổi tỉ lệ báo sai oan](figures/phase_4_false_rejection.png)

Ngưỡng OP1 đóng băng từ dev, bộ EpaDB:

| Điều kiện | DirectMD: báo oan / bắt được lỗi | 7c19bf8: báo oan / bắt được lỗi |
|---|---|---|
| Sạch | 8,0% / 73,4% | 6,3% / 46,8% |
| Babble 10 dB | 9,6% / 67,2% | 13,1% / 55,4% |
| Babble 5 dB | 12,0% / 68,3% | 19,6% / 60,5% |
| Vang 0,3 giây | 10,2% / 76,4% | 7,8% / 49,8% |
| Vang 0,6 giây | 12,6% / 75,4% | 11,2% / 54,9% |
| Điện thoại | 10,1% / 74,5% | 6,9% / 50,0% |

- Nhiễu và vang thường đẩy điểm **lên**, nên hệ đánh dấu nhiều hơn: báo oan tăng và số lỗi bắt được cũng thường tăng. Chỉ nhìn recall sẽ tưởng hệ tốt lên.
- **Khác nhau nhiều giữa người nói:** với babble 5 dB, 7c19bf8 báo oan từ 10,4% đến 35,1% tùy người.
- Vang 0,6 giây ảnh hưởng âm tắc rõ nhất: tỉ lệ âm tắc bị đánh dấu tăng từ 16,7% lên 27,7% (DirectMD) và 10,9% lên 21,7% (7c19bf8), tính trên cả âm đúng và sai.
- **Nhiễu chỉ ở âm đích** (10 dB, mẫu Phase 3) đổi điểm 1,30 và 1,72 logit; nhiễu chỉ ở 100 ms xung quanh đổi 0,70 và 0,83. Nhiễu quanh âm đích vẫn làm khoảng cách sai–đúng của DirectMD giảm 0,44 [0,23; 0,66].

## 5. Nhạy, dự đoán được nhãn, hay học tắt?
![Probe nền](figures/phase_4_probes.png)

25 đặc trưng về khoảng lặng, thời lượng và phổ **không thêm gì** cho việc đoán lỗi trong từng người nói: mức tăng AUC từ −0,012 đến 0,000, không vượt đối chứng, ở người nói lạ, trong phần huấn luyện và trong cùng người. Chúng **có** nhận ra người nói (97% và 93% số câu), nên đặc trưng không phải là vô dụng.

| Mức bằng chứng | Kết quả |
|---|---|
| Điểm nhạy với nền/kênh | **Có**, ở cả hai hệ |
| Nền dự đoán được nhãn | **Không thấy** |
| Học tắt qua nền/kênh | **Không có bằng chứng**: thiếu điều kiện "nền dự đoán nhãn khi huấn luyện" |
| Vấn đề khi triển khai | **Có**: nhiễu cả câu, vang 0,6 giây, điện thoại |

Trên L2-ARCTIC, đặc trưng nền giải thích 23% phương sai điểm trung bình câu của DirectMD ở người lạ. Riêng số này chỉ nói điểm đi cùng đặc trưng, vì phổ tiếng nói cũng mang giọng và nội dung câu; chỉ có 4 người nói.

**Điều probe không trả lời được:** nó so sánh trong từng người nói. Nếu kênh thu cố định theo người và người đó có nhiều lỗi hơn, phép đo này không thấy. Với 10 và 4 người, không đủ số người để kiểm.

**Tên âm đích** là chuyện khác. Nó dự đoán nhãn (AUC 0,851) và Phase 3 cho thấy DirectMD dùng nó. Nhưng đó là đầu vào hợp lệ, không phải nhiễu. Hệ quả là một phần AUC của detector không đến từ việc nghe.

## 6. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Với các biến đổi mô phỏng này, hai hệ mất 0,005–0,029 AUC | Hệ bền (hoặc không bền) ở lớp học, điện thoại thật |
| Báo oan tăng khi có nhiễu và vang | Nhiễu giúp bắt được nhiều lỗi hơn |
| Không tìm thấy bằng chứng học tắt qua nền trong từng người nói | Hai hệ không học tắt |
| Nhiễu ở khoảng lặng không làm AUC giảm có ý nghĩa | Hai hệ không nghe khoảng lặng |

## 7. Còn chặn
| Việc | Cần gì |
|---|---|
| Phòng, thiết bị thật | ghi âm cùng câu qua nhiều thiết bị, hoặc được phép tải bộ RIR/MUSAN |
| Rò rỉ thiết bị | nhãn thiết bị cho từng câu |
| Câu mới | bộ test có lời không trùng với phần huấn luyện |
| Học tắt giữa các người nói | nhiều người nói hơn, mỗi người nhiều kênh thu |
