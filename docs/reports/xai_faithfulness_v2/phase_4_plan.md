# Phase 4: kế hoạch, chốt trước khi chấm

## Đã biết trước
Nhánh tham chiếu (`374233d6`, `04_controls_and_mitigation.md`) đã đo nhiễu hồng và babble ở 20 và 10 dB trên **cùng tập test, cùng hai hệ**: mất AUC 0,009–0,056, và gần 0 khi nhiễu chỉ ở khoảng lặng. v1 đã đo việc đổi khoảng lặng. Vì vậy phần nhiễu ở đây là **lặp lại** với cách tính khác (AUC trong từng người nói), không phải phát hiện mới. **Chưa từng đo:** vang, băng hẹp, nhiễu chỉ ở âm đích hoặc vùng gần, tiếng nền của phòng, 5 dB, và probe về kênh thu.

## Điều kiện (`phase4_conditions.py`)
| Nhóm | Chi tiết | Nguồn |
|---|---|---|
| Nhiễu cộng 20/10/5 dB | hồng (tự tạo); babble 4 giọng; tiếng nền phòng | babble: người nói tập huấn luyện M3 cùng bộ, khác câu và khác người; nền: khoảng lặng của người nói khác |
| Phạm vi nhiễu | chỉ lặng, chỉ tiếng nói, cả câu; chỉ âm đích và chỉ vùng gần (mẫu Phase 3) | **cùng một mức khuếch đại** cho mọi phạm vi |
| Vang 0,3 và 0,6 giây | nguồn ảnh (Allen & Berkley 1979), 3 phòng hộp, hấp thụ đều; dò hệ số để RT60 **đo được** đúng mức đặt; âm trực tiếp không dịch chỗ | mô phỏng, không phải phòng thật |
| Điện thoại | 300–3400 Hz, 8 kHz, µ-law 8 bit | mô phỏng |
| Lọc thông thấp 4 kHz | Butterworth, không lệch pha | mô phỏng |
| Đối chứng | chạy lại bản sạch một mình; lần bốc nhiễu thứ hai ở 10 dB; giữ nguyên chuẩn hóa khi nhiễu ở khoảng lặng | |

SNR tính trên RMS trong các khoảng âm của M2, không phải mức P.56. Bản gốc vốn đã có nhiễu nên SNR thật thấp hơn. SNR bên trong âm đích được ghi riêng. Mức tiếng nói sau vang và kênh được chỉnh về như cũ.

## Phép thử chính (EpaDB, 10 người nói, lật dấu chính xác, Holm trên 8 = 4 điều kiện × 2 hệ)
Đại lượng: đổi AUC (âm sai so với âm đúng, **trong từng người nói**, rồi trung bình người nói) so với bản sạch.
1. Nhiễu 10 dB chỉ ở khoảng lặng, trung bình ba loại *(lặp lại)*
2. Nhiễu 10 dB cả câu, trung bình ba loại *(lặp lại)*
3. Vang 0,6 giây *(mới)*
4. Điện thoại *(mới)*

L2-ARCTIC (4 người) là mô tả: 4 người không thể đạt p < 0,125. Ngưỡng OP1, OP2 là ngưỡng đã đóng băng từ dev; không chỉnh theo test.

## Mô tả
|Δlogit| trung bình/trung vị/P95; FRR và recall ở OP1, OP2; quyết định đổi theo từng chiều; theo người nói (tệ nhất, tốt nhất), nhóm âm, loại lỗi; năm đầu DirectMD khác seed. Không báo ECE/Brier: xác suất của DirectMD chưa được hiệu chuẩn.

## Probe nền (`phase4_probes.py`)
25 số mỗi câu: âm thanh khoảng lặng, thời lượng lặng, kênh/phổ tiếng nói. Hồi quy logistic thêm vào "biết âm đích là âm gì". Đo **mức tăng AUC trong từng người nói**, không chung người giữa hai phía. Đối chứng: gán đặc trưng của câu khác cùng người. Thêm: tương quan ngay trong phần huấn luyện; phân tích trong cùng người; đặc trưng có nhận ra người nói không; điểm của detector có đi theo đặc trưng không.

## Quy tắc phân loại
| Nhãn | Cần có |
|---|---|
| Chỉ nhạy | điểm đổi khi can thiệp |
| Nền có thông tin về nhãn | probe tăng AUC trên người nói lạ, khoảng tin cậy > 0 và vượt mọi lần đối chứng |
| Bằng chứng học tắt | nền dự đoán nhãn **trong phần huấn luyện**, **và** điểm của detector đi theo nền, **và** AUC giảm khi đổi nền |
| Vấn đề triển khai | AUC giảm có ý nghĩa sau Holm, hoặc FRR tăng ≥ 5 điểm % ở OP1 |

## Thiếu
Không có mã thiết bị thu, không có RIR đo thật hay MUSAN (chưa tải thêm dữ liệu), không có đáp ứng tần số micro.

## Tài liệu
Geirhos và cs. 2020, doi:10.1038/s42256-020-00257-z (học tắt cần bằng chứng vượt quá mức nhạy). Müller và cs. 2021, doi:10.21437/ASVSPOOF.2021-9 (riêng độ dài khoảng lặng có thể đoán nhãn). Schu và cs. 2023, doi:10.1109/ICASSP49357.2023.10095981 (kiểm trên phần không lời). Ko và cs. 2017, doi:10.1109/ICASSP.2017.7953152 (RIR mô phỏng thiếu vang muộn thật). Các bài này agent đã trích toàn văn và đọc đoạn liên quan. Allen, Berkley 1979, doi:10.1121/1.382599 đọc qua bản tóm lược. Hewitt, Liang 2019, arXiv:1909.03368 (đối chứng cho probe) chỉ đọc tóm tắt.
