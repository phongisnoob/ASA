# Phase 2: bằng chứng âm học

Ngày 2026-12-27. Số liệu lấy từ `results/xai_faithfulness_v2/phase_2/`, bảng đầy đủ ở [phase_2_tables.md](phase_2_tables.md). Ngưỡng, giả thuyết và cách đọc đã chốt trong [kế hoạch](phase_2_plan.md) trước mỗi bước. Ngoặc vuông là khoảng tin cậy 95% theo người nói.

## 1. Kết luận ngắn

1. **Phần thay âm (P1, P2) bị chặn.** Hai bộ nhận dạng âm định dùng thay người nghe không khớp nhãn người đủ tốt. Không nhóm âm nào đạt ngưỡng đã chốt, nên không tạo counterfactual nào.
2. **P3 ra ngược dự đoán ở cả hai hệ, nhưng không dùng để kết luận về đặc tính âm học.** Khi bỏ đi cùng một lượng năng lượng, dải đối chứng ảnh hưởng nhiều hơn dải đặc trưng. Khi bỏ hết cả hai dải, chiều lại đảo. Kết quả tùy vào cách định nghĩa "cùng mức can thiệp".
3. **Phase 2 không chứng minh được hai hệ dùng đúng đặc tính âm học, cũng không chứng minh được điều ngược lại.**

## 2. Giám khảo tự động

16.157 âm tự nhiên có nhãn người, 60 người nói ngoài tập test (40 EpaDB, 20 L2-ARCTIC). Mỗi giám khảo chọn giữa âm chuẩn và âm bị đọc thành.

![Giám khảo so với nhãn người](figures/phase_2_judges.png)

| Nhóm âm | wav2vec2-espeak | Allosaurus | Cần |
|---|---|---|---|
| Nguyên âm | 0,722 [0,707; 0,736] | 0,675 [0,656; 0,693] | cận dưới ≥ 0,75 |
| Âm xát | 0,637 [0,602; 0,677] | 0,599 [0,577; 0,624] | |
| Âm tắc | 0,703 [0,661; 0,741] | 0,687 [0,657; 0,717] | |
| Khác | 0,771 [0,744; 0,793] | 0,748 [0,714; 0,778] | |

- **Nhóm "khác" của wav2vec2 chỉ thiếu chút ít** (0,744). Ngưỡng không được hạ, và giám khảo thứ hai cũng không đạt.
- **Ít khả năng do lỗi code.** So với một âm ngẫu nhiên **khác nhóm**, âm mà người chú giải nghe được thắng ở 99,7% và 98,9% số âm đúng.
- **Phép này khó hơn việc thật sự cần làm.** Lỗi của người học thường nằm giữa hai âm, còn bản ghép sẽ dùng âm đọc đúng. Chưa đo giám khảo trên cặp "âm đúng p và âm đúng q".
- Nhãn người cũng có thể sai, nên không tách được phần sai của giám khảo với phần sai của nhãn.

## 3. P3: che dải tần

**Đã chạy:** 95 câu, 190 âm, 10 người nói EpaDB để kiểm định; 40 câu, 80 âm, 4 người nói L2-ARCTIC tiếng Việt, chỉ mô tả. Điểm của âm thanh gốc lệch kết quả đã công bố của 7c19bf8 tối đa 0,0062 logit.

![Che dải tần](figures/phase_2_bands.png)

Hiệu của |thay đổi logit|, dải đặc trưng trừ dải đối chứng, trên EpaDB. Dự đoán: dương.

| Cách can thiệp | DirectMDHead | 7c19bf8 |
|---|---|---|
| **P3: bỏ cùng năng lượng** | −0,92 [−1,25; −0,60], p = 0,012 | −1,08 [−1,42; −0,73], p = 0,012 |
| Như trên, chỉ âm có hai dải chênh dưới 2 lần (41 âm) | −0,28 [−0,79; 0,24] | −0,84 [−1,61; −0,07] |
| Bỏ hết cả hai dải | 0,70 [0,11; 1,28] | 0,45 [−0,19; 1,09] |

p hiệu chỉnh Holm trên 6 phép, tính cả bốn phép bị chặn; 0,0117 là mức nhỏ nhất có thể đạt. Hai dòng sau chỉ mô tả.

**Vì sao không kết luận:** dải đối chứng thường yếu hơn nhiều, trung vị chỉ bằng 0,16 lần năng lượng dải đặc trưng. Muốn bỏ cùng năng lượng thì phải xóa hẳn dải đối chứng, còn dải đặc trưng chỉ giảm nhẹ. Kế hoạch đã nêu điểm yếu này trước khi chạy và chốt rằng nếu hai cách trái dấu thì không kết luận.

**Theo nhóm âm (EpaDB, bỏ hết cả hai dải):** chỉ nhóm mũi, lỏng và lướt có hiệu dương rõ: 3,69 [2,25; 5,14] và 2,75 [1,56; 3,94]. Nguyên âm, âm xát, âm tắc đều không rõ. Hiệu dương chung ở bảng trên vì vậy chủ yếu đến từ một nhóm.

**Theo loại nhãn:** P3 âm ở cả âm đúng và âm bị thay, ở cả hai hệ.

![Ảnh hưởng của từng dải](figures/phase_2_band_profile.png)

- Cả hai hệ nhạy nhất với hai dải thấp nhất (dưới khoảng 700 Hz).
- **Che dải ở xa âm đích vẫn đổi điểm nhiều.** Ở dải thấp nhất trên EpaDB: 0,80 so với 1,12 trong âm đích (DirectMDHead), 0,99 so với 1,01 (7c19bf8). Vùng xa dài hơn nhiều nên hai số này không so được từng mili giây, nhưng cho thấy thay đổi điểm không chỉ đến từ âm đích.

## 4. Theo loại lỗi

| Loại | EpaDB | L2-ARCTIC tiếng Việt | Trạng thái |
|---|---|---|---|
| Đúng | 4.719 | 15.217 | có trong P3 |
| Thay âm | 904 | 3.341 | có trong P3 |
| Mất âm | 75 | 1.564 | không can thiệp: trong khoảng đích không có âm thật |
| Thêm âm, méo âm | – | – | không đánh giá được: hai hệ không có nhãn này |

## 5. Chưa làm

| Việc | Lý do |
|---|---|
| Thay âm, bảng đích × ngữ cảnh, liên hệ giữa đặc tính và điểm | cần bản ghép đạt kiểm, mà chưa có cách kiểm |
| Kiểm giám khảo bằng mẫu xấu và mẫu tự ghép | giám khảo đã trượt ở bước trước |
| Thư viện nguồn âm có metadata | chưa ghép âm nào |
| Độ phẳng phổ, rolloff, độ hữu thanh, VOT | chỉ cần cho các việc trên |
| Đánh giá bằng người | người dùng chọn không dùng người nghe; **blocker còn mở** |

Code ghép âm (kéo giãn, khớp RMS, nối mềm) và các phép đo trọng tâm phổ, F1, F2 đã có test trên **tín hiệu tự tạo**, chưa chạy trên giọng nói. Đó không phải kết quả về giọng nói.

## 6. Giới hạn

- Âm thanh bị che dải tần là dữ liệu lạ với model. P3 chỉ đo độ nhạy, không đo model dùng thông tin gì khi nghe bình thường.
- Dải đặc trưng lấy bằng quy tắc thống kê cho cả nhóm âm. Nhóm nguyên âm hay âm xát gồm nhiều âm rất khác nhau.
- Cách chọn dải đối chứng đã đổi hai lần vì quá ít âm dùng được, trước khi hai hệ chấm.
- Mỗi câu chỉ có một âm đúng và một âm bị thay.

## 7. Cổng nghiệm thu

| Điều kiện | Trạng thái |
|---|---|
| Test khứ hồi STFT và giữ nguyên ngoài vùng can thiệp | đạt |
| Nguồn âm có xuất xứ và nhãn ngữ âm | **chưa có**: không ghép âm nào |
| Kiểm độ tự nhiên và danh tính âm | **blocker**: giám khảo trượt, không có người nghe |
| Phân tầng theo loại lỗi | đạt trong phạm vi nhãn có sẵn |
| Không kết luận từ can thiệp không hợp lệ | đạt |
| Review độc lập | xem [phase_2_agent_review.md](phase_2_agent_review.md) |

**Phase 2 chưa qua cổng.** Phần che dải tần đã xong; phần thay âm chờ quyết định về cách kiểm.
