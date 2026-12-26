# 04. Đối chứng, hệ bên ngoài và cách khắc phục (Paper 2, v4)

Báo cáo này trả lời năm điểm yếu của bản v2. Giao thức ở mục 9 của `02_method_design_on_asa.md` được commit **trước** mọi lần huấn luyện và phép đo v4, nhưng **sau** khi đã biết kết quả v2. Vì vậy đây là phép kiểm tra tiếp theo, không phải một phần của kế hoạch v2. Số trong ngoặc vuông là khoảng tin cậy 95% (bootstrap theo câu). Dữ liệu đánh giá: L2-ARCTIC (4 người nói) và EpaDB (10 người nói); không dùng HANU.

## 1. Trả lời ngắn

- **Tinh chỉnh toàn bộ encoder có được có mất.** So với bản đóng băng cùng encoder, cùng dữ liệu và cùng seed, Zero-VN mất thêm +0,013 [0,009; 0,017] ROC-AUC ở babble 10 dB trên L2-ARCTIC và +0,030 [0,021; 0,039] trên EpaDB. Nhưng AUC tuyệt đối của nó khi có babble không thấp hơn: hiệu +0,003 [-0,001; 0,007] và +0,020 [0,012; 0,029]. Không được viết "tinh chỉnh toàn bộ làm hệ kém hơn".
- **Phát hiện 2 của v2 không đứng vững như một tác động của tinh chỉnh.** Khi che bằng nhiễu hồng, lời nói xa thắng âm đích ở 62,5% số ca L2-ARCTIC với bản công khai chưa huấn luyện gì thêm, ngang 62,5% của Zero-VN.
- **Cách che quyết định kết luận.** Với Zero-VN trên L2-ARCTIC, tỉ lệ trên giảm từ 62,5% xuống 29,0% khi che bằng lời nói thật, và chỉ còn 4,9% khi so đoạn xa dài bằng âm đích.
- **Cách khắc phục chỉ có bằng chứng trên L2-ARCTIC**, và lợi ích nhỏ. Trên EpaDB chưa thấy lợi ích rõ.
- **Attribution chỉ đúng chỗ khi lỗi nằm tại âm đích.** Khi chỗ sửa nằm xa âm đích, số ca đủ điều kiện quá ít để kết luận.

| Giả thuyết | Nội dung | Kết quả |
|---|---|---|
| C1 | Ở babble 10 dB, tinh chỉnh toàn bộ mất ROC-AUC nhiều hơn đóng băng | ủng hộ |
| C2 | Tinh chỉnh toàn bộ làm lời nói xa thắng âm đích thường xuyên hơn (che bằng nhiễu hồng) | chưa rõ |
| M1 | Huấn luyện với hai loại nhiễu tăng ROC-AUC ở babble 10 dB | chưa rõ |
| M2 | Cách đó không làm kém đi trên âm thanh sạch | ủng hộ |
| M3 | Lợi ích chuyển sang loại nhiễu chưa gặp | chưa rõ |
| N2 | C2 vẫn đúng khi che bằng lời nói thật | chưa rõ |

Một giả thuyết chỉ được "ủng hộ" khi khoảng tin cậy nằm hẳn về phía dự đoán trên **cả hai** bộ, và "bị bác" khi nằm hẳn về phía ngược lại trên cả hai. N1, P1, P2 và P3 có một kết luận cho mỗi hệ, xem mục 6. Không hiệu chỉnh đa so sánh.

![Hình 5](figures/fig5_controls.png)

**Hình 5.** (a) Mức mất ROC-AUC ở babble 10 dB của ba bậc cùng encoder. (b) Tỉ lệ cửa sổ xa, dài bằng âm đích, tác động mạnh hơn âm đích. (c) Mức tăng ROC-AUC của `DirectMDHead` huấn luyện với nhiễu, so với đối chứng `clean3`. Vạch ngang là khoảng tin cậy 95%.

## 2. Điểm yếu 1: so sánh bị lẫn nhiều yếu tố

Ba bậc `public`, `headonly`, `fullft` dùng chung kiến trúc 24 tầng, cách tính điểm và nhiệt độ. `headonly` chạy đúng trình huấn luyện của Zero-VN, chỉ khóa encoder. `public` là trọng số do nhóm khác huấn luyện. `7c19bf8` và `DirectMDHead` ở hai hàng cuối là hệ khác, chỉ để tham chiếu.

| Bộ | Hệ | AUC sạch | AUC babble 10 dB | Mất AUC, hồng 10 dB | Mất AUC, babble 10 dB |
|---|---|---|---|---|---|
| L2-ARCTIC | `public` (hệ ngoài) | 0,781 [0,773; 0,789] | 0,744 [0,736; 0,751] | 0,060 [0,054; 0,065] | 0,038 [0,032; 0,044] |
| L2-ARCTIC | `headonly` (đóng băng) | 0,816 [0,809; 0,823] | 0,776 [0,768; 0,783] | 0,049 [0,043; 0,054] | 0,041 [0,034; 0,046] |
| L2-ARCTIC | `fullft` (Zero-VN) | 0,832 [0,825; 0,839] | 0,778 [0,771; 0,786] | 0,055 [0,050; 0,060] | 0,054 [0,048; 0,059] |
| L2-ARCTIC | `7c19bf8` | 0,891 [0,886; 0,897] | 0,858 [0,852; 0,864] | 0,032 [0,028; 0,035] | 0,033 [0,029; 0,037] |
| L2-ARCTIC | `DirectMDHead` | 0,899 [0,894; 0,904] | 0,877 [0,871; 0,883] | 0,012 [0,009; 0,015] | 0,022 [0,019; 0,025] |
| EpaDB | `public` (hệ ngoài) | 0,766 [0,752; 0,780] | 0,723 [0,708; 0,739] | 0,039 [0,029; 0,049] | 0,043 [0,030; 0,056] |
| EpaDB | `headonly` (đóng băng) | 0,816 [0,805; 0,829] | 0,755 [0,741; 0,770] | 0,043 [0,033; 0,053] | 0,061 [0,049; 0,075] |
| EpaDB | `fullft` (Zero-VN) | 0,867 [0,857; 0,878] | 0,775 [0,762; 0,789] | 0,035 [0,028; 0,043] | 0,091 [0,079; 0,103] |
| EpaDB | `7c19bf8` | 0,770 [0,756; 0,786] | 0,714 [0,700; 0,729] | 0,021 [0,013; 0,029] | 0,056 [0,044; 0,067] |
| EpaDB | `DirectMDHead` | 0,914 [0,906; 0,922] | 0,894 [0,885; 0,903] | 0,009 [0,005; 0,013] | 0,020 [0,014; 0,025] |

Hiệu **mức mất** ROC-AUC (dương = hệ đứng trước mất nhiều hơn):

| Bộ | So sánh | Hồng 20 dB | Hồng 10 dB | Babble 20 dB | Babble 10 dB | Babble 10 dB, khoảng t theo người nói |
|---|---|---|---|---|---|---|
| L2-ARCTIC | `fullft` − `headonly` | -0,001 [-0,003; 0,001] | +0,006 [0,002; 0,010] | +0,000 [-0,002; 0,002] | +0,013 [0,009; 0,017] | +0,013 [0,006; 0,020] |
| L2-ARCTIC | `fullft` − `public` | -0,007 [-0,010; -0,005] | -0,005 [-0,009; -0,001] | -0,003 [-0,006; -0,001] | +0,016 [0,012; 0,021] | +0,015 [0,001; 0,030] |
| L2-ARCTIC | `headonly` − `public` | -0,006 [-0,008; -0,005] | -0,011 [-0,013; -0,009] | -0,004 [-0,005; -0,002] | +0,003 [0,001; 0,005] | +0,002 [-0,006; 0,010] |
| L2-ARCTIC | `fullft` − `7c19bf8` | +0,008 [0,005; 0,011] | +0,023 [0,018; 0,028] | +0,001 [-0,002; 0,004] | +0,021 [0,015; 0,027] | +0,020 [-0,008; 0,048] |
| L2-ARCTIC | `fullft` − `DirectMDHead` | +0,013 [0,011; 0,016] | +0,043 [0,037; 0,048] | +0,004 [0,001; 0,007] | +0,032 [0,026; 0,038] | +0,031 [-0,000; 0,063] |
| EpaDB | `fullft` − `headonly` | -0,002 [-0,007; 0,003] | -0,008 [-0,015; 0,000] | +0,013 [0,007; 0,020] | +0,030 [0,021; 0,039] | +0,033 [0,024; 0,042] |
| EpaDB | `fullft` − `public` | -0,003 [-0,008; 0,002] | -0,003 [-0,012; 0,005] | +0,020 [0,013; 0,027] | +0,048 [0,037; 0,058] | +0,050 [0,040; 0,060] |
| EpaDB | `headonly` − `public` | -0,001 [-0,004; 0,002] | +0,004 [-0,000; 0,009] | +0,006 [0,002; 0,010] | +0,018 [0,013; 0,024] | +0,017 [0,013; 0,021] |
| EpaDB | `fullft` − `7c19bf8` | +0,008 [0,001; 0,014] | +0,014 [0,004; 0,024] | +0,006 [-0,001; 0,014] | +0,035 [0,023; 0,049] | +0,030 [-0,000; 0,060] |
| EpaDB | `fullft` − `DirectMDHead` | +0,008 [0,003; 0,012] | +0,026 [0,018; 0,034] | +0,022 [0,015; 0,029] | +0,072 [0,059; 0,084] | +0,068 [0,038; 0,097] |

- **C1: ủng hộ.** Khoảng t theo người nói cũng nằm trên 0 ở cả hai bộ.
- **Tác động phụ thuộc loại nhiễu.** Ở nhiễu hồng 10 dB, hiệu là +0,006 [0,002; 0,010] trên L2-ARCTIC nhưng -0,008 [-0,015; 0,000] trên EpaDB. Không được khái quát C1 thành "kém bền với nhiễu".
- **Trên âm thanh sạch, tinh chỉnh có lợi:** hiệu AUC +0,016 [0,012; 0,020] và +0,050 [0,042; 0,059]. Trên L2-ARCTIC, khoảng t theo 4 người nói là +0,017 [-0,003; 0,037], tức chưa chắc đúng cho người nói khác.
- Hệ có AUC sạch cao hơn cũng có nhiều hơn để mất. Dữ liệu này không tách được lý do đó khỏi việc biểu diễn kém bền hơn.
- **C2: chưa rõ.** Hiệu `fullft` − `headonly` là -0,3 [-7,8; 6,2] và 3,7 [-1,6; 9,3] điểm %. Chênh lệch lớn mà v2 thấy giữa Zero-VN và `7c19bf8` đã có sẵn giữa hai họ encoder, trước khi tinh chỉnh.

Khác biệt còn lại giữa `fullft` và `headonly`: Zero-VN dùng epoch đã công bố, chọn trong 5 epoch có PER dev tốt nhất, còn `headonly` lấy thẳng epoch tốt nhất; GPU huấn luyện cũng khác.

## 3. Điểm yếu 2: chỉ có một seed

Nay có đủ seed 42 / 52 / 62 cho mọi hệ được huấn luyện. Đầu `DirectMDHead` huấn luyện lại (`clean1`) trùng điểm đã công bố ở cả ba seed: lệch lớn nhất 0,013 / 0,011 / 0,012 logit trên L2-ARCTIC và 0,019 / 0,016 / 0,015 trên EpaDB (tiêu chí: dưới 0,05).

| Bộ | Hệ | Mất AUC babble 10 dB, seed 42 / 52 / 62 | Lời nói xa mạnh hơn âm đích (%), nhiễu hồng |
|---|---|---|---|
| L2-ARCTIC | `headonly` (đóng băng) | 0,040 / 0,041 / 0,041 | 62,5 / 63,0 / 63,0 |
| L2-ARCTIC | `fullft` (Zero-VN) | 0,053 / 0,055 / 0,054 | 64,0 / 61,5 / 62,0 |
| L2-ARCTIC | `7c19bf8` | 0,033 / 0,033 / 0,034 | 28,5 / 36,0 / 36,0 |
| L2-ARCTIC | `DirectMDHead` | 0,025 / 0,020 / 0,021 | 41,5 / 38,5 / 44,0 |
| EpaDB | `headonly` (đóng băng) | 0,061 / 0,061 / 0,061 | 56,0 / 56,0 / 56,0 |
| EpaDB | `fullft` (Zero-VN) | 0,092 / 0,091 / 0,091 | 58,0 / 62,0 / 59,0 |
| EpaDB | `7c19bf8` | 0,044 / 0,060 / 0,063 | 28,5 / 36,5 / 33,0 |
| EpaDB | `DirectMDHead` | 0,019 / 0,019 / 0,022 | 35,0 / 31,0 / 31,0 |

Ba seed đo độ dao động khi huấn luyện, không thay được việc có ít người nói.

## 4. Điểm yếu 3: kết luận yếu hoặc hiển nhiên

"Nhiễu trên lời nói hại hơn đổi khoảng lặng" không nên là thông điệp chính. Phần có ích hơn là **mức** tác hại và chỗ nó xảy ra (mức mất ROC-AUC):

| Bộ | Hệ | Babble chỉ trên lời nói | Babble chỉ trong khoảng lặng | Đổi khoảng lặng |
|---|---|---|---|---|
| L2-ARCTIC | `public` (hệ ngoài) | 0,041 [0,035; 0,047] | 0,003 [0,001; 0,005] | 0,002 [0,001; 0,004] |
| L2-ARCTIC | `headonly` (đóng băng) | 0,045 [0,039; 0,051] | 0,001 [-0,001; 0,003] | 0,002 [0,001; 0,004] |
| L2-ARCTIC | `fullft` (Zero-VN) | 0,057 [0,051; 0,063] | 0,002 [0,000; 0,004] | 0,002 [0,001; 0,004] |
| L2-ARCTIC | `7c19bf8` | 0,036 [0,032; 0,040] | 0,000 [-0,001; 0,001] | -0,000 [-0,001; 0,001] |
| L2-ARCTIC | `DirectMDHead` | 0,023 [0,020; 0,026] | 0,002 [0,001; 0,003] | -0,000 [-0,001; 0,001] |
| EpaDB | `public` (hệ ngoài) | 0,057 [0,045; 0,069] | -0,003 [-0,010; 0,003] | 0,005 [0,002; 0,009] |
| EpaDB | `headonly` (đóng băng) | 0,069 [0,057; 0,082] | 0,003 [-0,003; 0,010] | 0,004 [0,000; 0,007] |
| EpaDB | `fullft` (Zero-VN) | 0,083 [0,072; 0,094] | 0,020 [0,015; 0,026] | -0,000 [-0,002; 0,002] |
| EpaDB | `7c19bf8` | 0,059 [0,048; 0,070] | 0,000 [-0,004; 0,004] | 0,001 [-0,002; 0,004] |
| EpaDB | `DirectMDHead` | 0,019 [0,015; 0,024] | 0,003 [0,001; 0,005] | 0,001 [-0,000; 0,002] |

- Đổi khoảng lặng gần như không làm mất AUC ở hệ nào. Đây là bằng chứng ngược lại với giả thuyết model chấm nhờ khoảng lặng, không phải bằng chứng tuyệt đối.
- **Có một ngoại lệ:** Zero-VN trên EpaDB mất 0,020 [0,015; 0,026] khi babble chỉ nằm trong khoảng lặng, còn `headonly` mất 0,003 [-0,003; 0,010]. Tiếng người ở chỗ đáng lẽ im lặng có ảnh hưởng tới bản tinh chỉnh.
- Các kết quả "chưa rõ" vẫn được giữ nguyên. v4 không đổi ngưỡng để biến chúng thành kết luận.

## 5. Điểm yếu 4: chỉ chẩn đoán, cả ba hệ đều của nhóm

**Hệ bên ngoài.** `public` là checkpoint công khai, nguyên trạng, có mặt trong mọi bảng. Nó là bộ nhận dạng âm vị; cách tính điểm phát âm là của ta. Nó chưa phải một hệ chấm phát âm hoàn chỉnh của nhóm khác.

**Cách khắc phục.** Chỉ huấn luyện lại phần đầu của `DirectMDHead` với âm thanh có nhiễu. Giọng babble khi huấn luyện lấy từ bộ dữ liệu kia. ROC-AUC và hiệu so với `clean3` (cùng số bước huấn luyện, không nhiễu):

| Bộ | Nhánh | Sạch | Hồng 20 dB | Hồng 10 dB | Babble 20 dB | Babble 10 dB |
|---|---|---|---|---|---|---|
| L2-ARCTIC | `clean3` (đối chứng), AUC | 0,897 | 0,897 | 0,882 | 0,891 | 0,869 |
| L2-ARCTIC | `pink` − `clean3` | -0,001 [-0,003; 0,001] | -0,001 [-0,003; 0,001] | +0,008 [0,005; 0,010] | +0,002 [-0,000; 0,004] | +0,011 [0,007; 0,014] |
| L2-ARCTIC | `babble` − `clean3` | +0,001 [-0,001; 0,003] | +0,002 [-0,001; 0,004] | +0,010 [0,007; 0,012] | +0,006 [0,003; 0,008] | +0,017 [0,014; 0,021] |
| L2-ARCTIC | `multi` − `clean3` | +0,004 [0,002; 0,006] | +0,004 [0,002; 0,006] | +0,012 [0,009; 0,015] | +0,007 [0,005; 0,009] | +0,018 [0,015; 0,021] |
| L2-ARCTIC | `clean1` (đầu đã công bố) − `clean3` | +0,002 [-0,000; 0,004] | +0,002 [-0,000; 0,004] | +0,005 [0,002; 0,006] | +0,004 [0,001; 0,006] | +0,008 [0,006; 0,011] |
| EpaDB | `clean3` (đối chứng), AUC | 0,910 | 0,906 | 0,899 | 0,903 | 0,889 |
| EpaDB | `pink` − `clean3` | -0,000 [-0,004; 0,004] | -0,001 [-0,005; 0,003] | +0,001 [-0,004; 0,005] | -0,001 [-0,006; 0,003] | +0,001 [-0,003; 0,006] |
| EpaDB | `babble` − `clean3` | +0,000 [-0,004; 0,004] | +0,001 [-0,003; 0,005] | +0,002 [-0,003; 0,006] | -0,000 [-0,005; 0,004] | +0,005 [-0,001; 0,009] |
| EpaDB | `multi` − `clean3` | +0,001 [-0,002; 0,005] | +0,001 [-0,003; 0,005] | +0,004 [-0,000; 0,009] | +0,000 [-0,004; 0,004] | +0,004 [-0,002; 0,009] |
| EpaDB | `clean1` (đầu đã công bố) − `clean3` | +0,004 [0,000; 0,007] | +0,005 [0,002; 0,008] | +0,005 [0,002; 0,009] | +0,004 [0,001; 0,008] | +0,004 [0,001; 0,007] |

Tại ngưỡng chung (FRR mục tiêu 5% trên âm thanh sạch):

| Bộ | Nhánh | FRR sạch (%) | FRR babble 10 dB (%) | Recall sạch (%) | Recall babble 10 dB (%) |
|---|---|---|---|---|---|
| L2-ARCTIC | `clean3` (đối chứng) | 5,0 [4,7; 5,3] | 10,4 [10,0; 10,9] | 57,9 [56,7; 59,1] | 63,5 [62,3; 64,9] |
| L2-ARCTIC | `pink` | 5,1 [4,8; 5,4] | 7,7 [7,3; 8,1] | 57,3 [56,1; 58,5] | 60,3 [59,1; 61,5] |
| L2-ARCTIC | `babble` | 5,1 [4,8; 5,4] | 4,9 [4,6; 5,2] | 58,3 [57,1; 59,7] | 53,5 [52,3; 54,7] |
| L2-ARCTIC | `multi` | 5,1 [4,8; 5,4] | 5,3 [5,0; 5,6] | 58,5 [57,3; 59,7] | 54,5 [53,2; 55,7] |
| L2-ARCTIC | `clean1` (đầu đã công bố) | 5,0 [4,7; 5,4] | 9,0 [8,6; 9,4] | 57,6 [56,4; 58,9] | 62,7 [61,5; 63,9] |
| EpaDB | `clean3` (đối chứng) | 5,1 [4,6; 5,7] | 6,0 [5,4; 6,6] | 58,0 [55,5; 60,7] | 54,7 [52,3; 57,2] |
| EpaDB | `pink` | 5,2 [4,6; 5,7] | 5,0 [4,4; 5,6] | 59,3 [56,9; 62,0] | 49,7 [47,2; 52,3] |
| EpaDB | `babble` | 5,2 [4,6; 5,7] | 6,0 [5,4; 6,6] | 58,8 [56,6; 61,4] | 55,1 [52,6; 57,5] |
| EpaDB | `multi` | 5,1 [4,5; 5,7] | 6,0 [5,4; 6,6] | 60,0 [57,7; 62,4] | 55,6 [53,4; 57,8] |
| EpaDB | `clean1` (đầu đã công bố) | 5,2 [4,6; 5,7] | 6,2 [5,5; 6,8] | 61,5 [59,1; 64,0] | 56,0 [53,7; 58,6] |

- **M1: chưa rõ; M2: ủng hộ; M3: chưa rõ.** Trên L2-ARCTIC, `multi` tăng +0,018 [0,015; 0,021] ở babble 10 dB; trên EpaDB là +0,004 [-0,002; 0,009].
- **Phải đọc kèm đầu đã công bố.** `clean3` là đối chứng đúng cho số bước huấn luyện, nhưng ở babble 10 dB trên L2-ARCTIC nó kém `clean1`. AUC của `multi` so với `clean1` là 0,887 so với 0,877 trên L2-ARCTIC, và 0,893 so với 0,894 trên EpaDB. Lợi ích thực tế so với hệ đang có vì vậy nhỏ hơn, và trên EpaDB là không có.
- Trên L2-ARCTIC, `multi` hạ FRR ở babble 10 dB -5,1 [-5,5; -4,7] điểm %, nhưng recall cũng đổi -9,0 [-10,0; -8,1] điểm %. Một phần tác dụng là hệ thận trọng hơn.

## 6. Điểm yếu 5: che tín hiệu tạo ra âm thanh lạ

[Combei và cộng sự](https://arxiv.org/abs/2611.32593) cho thấy điểm faithfulness gần tuyệt đối vẫn có thể đi cùng lời giải thích chỉ sai chỗ, và cách điền vùng bị che ảnh hưởng tới kết quả (xem mục 5.4 của `01_literature_review.md`). Bài đó xét phát hiện giọng giả theo dải tần; ở đây là lỗi phát âm theo thời gian. Ta làm hai phép kiểm tra.

### 6.1. Che bằng lời nói thật của cùng người nói

| Bộ | Hệ | Lời nói xa > âm đích, hồng (%) | Lời nói xa > âm đích, lời nói thật (%) | Cửa sổ xa cùng độ dài > âm đích, hồng (%) | Cửa sổ xa cùng độ dài > âm đích, lời nói thật (%) |
|---|---|---|---|---|---|
| L2-ARCTIC | `public` (hệ ngoài) | 62,5 [55,6; 69,8] | 28,0 [22,3; 34,3] | 5,1 [3,0; 7,5] | 4,9 [3,2; 6,6] |
| L2-ARCTIC | `headonly` (đóng băng) | 62,8 [56,4; 69,4] | 24,0 [18,7; 29,6] | 5,1 [2,9; 7,3] | 5,3 [3,7; 6,9] |
| L2-ARCTIC | `fullft` (Zero-VN) | 62,5 [56,1; 68,1] | 29,0 [23,1; 34,9] | 5,3 [3,3; 7,5] | 4,9 [3,6; 6,4] |
| L2-ARCTIC | `7c19bf8` | 33,5 [28,2; 39,0] | 10,3 [7,2; 13,9] | 3,6 [2,2; 5,0] | 3,2 [2,4; 4,1] |
| L2-ARCTIC | `DirectMDHead` | 41,3 [36,2; 46,8] | 14,2 [11,0; 17,6] | 3,7 [2,3; 5,3] | 3,9 [3,1; 4,7] |
| L2-ARCTIC | `multi` | 39,3 [34,1; 44,0] | 13,7 [10,7; 17,4] | 4,5 [3,1; 6,2] | 3,9 [3,0; 4,9] |
| EpaDB | `public` (hệ ngoài) | 55,5 [47,5; 62,2] | 25,5 [18,9; 32,1] | 7,9 [5,3; 10,9] | 7,2 [5,2; 9,6] |
| EpaDB | `headonly` (đóng băng) | 56,0 [48,9; 62,9] | 21,3 [15,1; 27,7] | 10,3 [7,1; 14,0] | 6,2 [4,4; 8,2] |
| EpaDB | `fullft` (Zero-VN) | 59,7 [53,7; 65,6] | 28,5 [22,0; 34,4] | 9,3 [6,9; 12,1] | 6,5 [4,8; 8,3] |
| EpaDB | `7c19bf8` | 32,7 [27,3; 38,3] | 13,5 [9,4; 17,9] | 5,5 [3,6; 7,4] | 3,9 [3,0; 4,8] |
| EpaDB | `DirectMDHead` | 32,3 [27,1; 37,4] | 14,8 [11,1; 18,8] | 7,1 [5,1; 9,2] | 6,7 [5,3; 8,4] |
| EpaDB | `multi` | 38,2 [33,2; 43,0] | 18,7 [14,7; 23,0] | 6,8 [5,1; 8,5] | 7,2 [5,8; 8,8] |

| Bộ | So sánh | Lời nói xa, hồng (điểm %) | Lời nói xa, lời nói thật (điểm %) | Cùng độ dài, hồng (điểm %) | Cùng độ dài, lời nói thật (điểm %) |
|---|---|---|---|---|---|
| L2-ARCTIC | `fullft` − `headonly` | -0,3 [-7,8; 6,2] | 5,0 [-0,7; 10,5] | 0,2 [-2,2; 2,4] | -0,4 [-2,4; 1,6] |
| L2-ARCTIC | `fullft` − `public` | -0,0 [-7,6; 6,9] | 1,0 [-5,2; 6,8] | 0,2 [-2,1; 2,4] | 0,0 [-1,8; 1,8] |
| L2-ARCTIC | `fullft` − `DirectMDHead` | 21,2 [13,1; 28,9] | 14,8 [7,7; 21,7] | 1,6 [-1,0; 4,1] | 1,0 [-0,4; 2,5] |
| L2-ARCTIC | `multi` − `clean3` | -2,0 [-7,9; 3,6] | -1,2 [-4,7; 2,6] | 2,0 [0,5; 3,6] | -0,5 [-1,9; 0,6] |
| EpaDB | `fullft` − `headonly` | 3,7 [-1,6; 9,3] | 7,2 [2,5; 11,9] | -1,0 [-4,6; 3,0] | 0,2 [-1,7; 2,2] |
| EpaDB | `fullft` − `public` | 4,2 [-1,7; 10,7] | 3,0 [-3,0; 8,4] | 1,5 [-1,9; 4,9] | -0,8 [-3,0; 1,5] |
| EpaDB | `fullft` − `DirectMDHead` | 27,3 [19,2; 34,5] | 13,7 [7,1; 20,2] | 2,3 [-0,7; 5,5] | -0,2 [-2,6; 2,1] |
| EpaDB | `multi` − `clean3` | 4,7 [-0,9; 10,3] | 3,2 [-0,9; 7,2] | 0,8 [-1,2; 2,8] | 0,1 [-1,4; 1,4] |

- **N1 được ủng hộ ở mọi hệ và cả hai cách che:** một đoạn xa dài bằng âm đích hiếm khi tác động mạnh hơn âm đích.
- Tỉ lệ "toàn bộ lời nói xa thắng âm đích" cao chủ yếu vì vùng xa dài hơn nhiều, và giảm mạnh ở mọi hệ khi đổi cách điền. Không nên dùng con số nhiễu hồng của v2 như thước đo "phụ thuộc ngữ cảnh" đứng một mình.
- **N2: chưa rõ.** Với lời nói thật, hiệu `fullft` − `headonly` là 5,0 [-0,7; 10,5] và 7,2 [2,5; 11,9] điểm %: chỉ rõ trên EpaDB.
- Lời nói ghép vào vẫn có thể gây lỗi ở chỗ nối, nên cách này bớt lạ hơn chứ không hoàn toàn tự nhiên.

### 6.2. Chỉnh sửa cài sẵn, biết trước vị trí

| Bộ | Hệ | Điểm lỗi tăng, ghép cùng âm | Điểm lỗi tăng, ghép âm khác | Hiệu | ROC-AUC tách hai loại | Cỡ đổi: sửa xa − sửa tại âm đích |
|---|---|---|---|---|---|---|
| L2-ARCTIC | `public` (hệ ngoài) | +0,75 | +3,75 | +3,00 [2,48; 3,48] | 0,749 [0,712; 0,784] | -3,99 [-4,43; -3,56] |
| L2-ARCTIC | `headonly` (đóng băng) | +0,82 | +4,25 | +3,43 [2,84; 3,99] | 0,743 [0,705; 0,778] | -4,49 [-4,98; -3,99] |
| L2-ARCTIC | `fullft` (Zero-VN) | +0,90 | +4,10 | +3,21 [2,57; 3,78] | 0,728 [0,688; 0,769] | -4,36 [-4,86; -3,85] |
| L2-ARCTIC | `7c19bf8` | +1,96 | +6,09 | +4,13 [3,69; 4,57] | 0,757 [0,730; 0,789] | -6,30 [-6,90; -5,73] |
| L2-ARCTIC | `DirectMDHead` | +2,06 | +3,82 | +1,77 [1,35; 2,21] | 0,644 [0,611; 0,681] | -4,11 [-4,59; -3,72] |
| L2-ARCTIC | `multi` | +2,62 | +5,43 | +2,81 [2,21; 3,46] | 0,647 [0,616; 0,675] | -6,18 [-6,92; -5,57] |
| EpaDB | `public` (hệ ngoài) | +1,42 | +4,48 | +3,05 [2,56; 3,56] | 0,742 [0,703; 0,779] | -4,41 [-4,85; -3,93] |
| EpaDB | `headonly` (đóng băng) | +1,51 | +4,92 | +3,41 [2,87; 3,97] | 0,741 [0,704; 0,777] | -4,91 [-5,38; -4,37] |
| EpaDB | `fullft` (Zero-VN) | +1,39 | +4,98 | +3,58 [2,99; 4,19] | 0,743 [0,707; 0,780] | -4,94 [-5,53; -4,33] |
| EpaDB | `7c19bf8` | +2,44 | +5,95 | +3,51 [2,95; 4,03] | 0,747 [0,712; 0,783] | -5,87 [-6,42; -5,32] |
| EpaDB | `DirectMDHead` | +1,44 | +2,16 | +0,73 [0,43; 1,02] | 0,573 [0,542; 0,603] | -2,67 [-2,98; -2,36] |
| EpaDB | `multi` | +2,57 | +3,24 | +0,67 [0,19; 1,12] | 0,549 [0,518; 0,578] | -4,04 [-4,56; -3,54] |

- **P1 và P2 được ủng hộ ở mọi hệ:** ghép âm khác vào âm đích nâng điểm lỗi nhiều hơn ghép một lần đọc khác của cùng âm, và cùng đoạn ghép đó đặt ở xa thì tác động nhỏ hơn.
- **Hệ có AUC cao nhất lại tách hai loại ghép kém hơn.** `DirectMDHead` đạt 0,644 [0,611; 0,681] trên L2-ARCTIC và 0,573 [0,542; 0,603] trên EpaDB, thấp hơn `7c19bf8` và ba hệ cùng encoder. Hệ này học từ lỗi thật của người học, còn lỗi ghép có thể khác lỗi thật; dữ liệu này chưa cho biết nguyên nhân.

**Định vị** (ROC-AUC của |attribution đổi| so với khung đã sửa; 0,5 = ngẫu nhiên; 40 âm mỗi bộ, seed 42):

| Bộ | Hệ | IG, sửa tại âm đích | Occlusion, sửa tại âm đích | n sửa xa | IG, sửa xa | Occlusion, sửa xa |
|---|---|---|---|---|---|---|
| L2-ARCTIC | `DirectMDHead` | 0,938 [0,911; 0,962] | 0,926 [0,892; 0,957] | 4 | 0,741 không có CI | 0,910 không có CI |
| L2-ARCTIC | `7c19bf8` | 0,929 [0,908; 0,950] | 0,931 [0,903; 0,955] | 3 | 0,775 không có CI | 0,858 không có CI |
| L2-ARCTIC | `public` (hệ ngoài) | 0,939 [0,918; 0,960] | 0,908 [0,877; 0,938] | 3 | 0,855 không có CI | 0,818 không có CI |
| L2-ARCTIC | `headonly` (đóng băng) | 0,939 [0,916; 0,959] | 0,899 [0,853; 0,937] | 4 | 0,731 không có CI | 0,798 không có CI |
| L2-ARCTIC | `fullft` (Zero-VN) | 0,938 [0,918; 0,957] | 0,917 [0,882; 0,945] | 4 | 0,817 không có CI | 0,913 không có CI |
| EpaDB | `DirectMDHead` | 0,964 [0,945; 0,980] | 0,929 [0,901; 0,957] | 4 | 0,700 không có CI | 0,784 không có CI |
| EpaDB | `7c19bf8` | 0,925 [0,895; 0,951] | 0,925 [0,882; 0,962] | 10 | 0,807 [0,751; 0,865] | 0,790 [0,655; 0,908] |
| EpaDB | `public` (hệ ngoài) | 0,899 [0,863; 0,932] | 0,862 [0,808; 0,908] | 5 | 0,819 [0,628; 0,971] | 0,836 [0,648; 0,977] |
| EpaDB | `headonly` (đóng băng) | 0,915 [0,872; 0,947] | 0,850 [0,800; 0,894] | 5 | 0,870 [0,804; 0,938] | 0,790 [0,643; 0,910] |
| EpaDB | `fullft` (Zero-VN) | 0,950 [0,935; 0,964] | 0,886 [0,856; 0,915] | 4 | 0,856 không có CI | 0,510 không có CI |


- **Sửa tại âm đích: P3 được ủng hộ** cho cả IG và occlusion, ở cả năm hệ. Đây là phép thử dễ, vì điểm chấm vốn gắn với âm đích.
- **Sửa xa âm đích: chưa rõ ở mọi hệ.** Phép thử khó này chỉ xét các ca điểm đổi ít nhất 0,5 logit, và cột "n sửa xa" cho thấy có rất ít ca như vậy. Các khoảng tin cậy có được cũng dựa trên quá ít ca để tin. Vì vậy **không** được nói attribution định vị đúng ở mọi vị trí.

## 7. Được viết gì và không được viết gì

| Được viết | Không được viết |
|---|---|
| Trên cùng encoder, tinh chỉnh toàn bộ mất ROC-AUC nhiều hơn ở babble 10 dB, trên cả hai bộ | Tinh chỉnh toàn bộ làm hệ kém hơn, hoặc kém bền với mọi loại nhiễu |
| Kết luận về ngữ cảnh xa phụ thuộc mạnh vào cách che và độ dài vùng che | Tinh chỉnh làm hệ dựa vào lời nói xa nhiều hơn |
| Huấn luyện phần đầu với nhiễu giúp ở babble 10 dB trên L2-ARCTIC mà không giảm AUC sạch | Đã có cách khắc phục hiệu quả nói chung |
| Attribution chỉ đúng chỗ khi âm đích bị sửa | Attribution đã được chứng minh là đúng |

## 8. Giới hạn

1. v4 được thiết kế sau khi biết kết quả v2, và không hiệu chỉnh đa so sánh.
2. Chỉ có 4 và 10 người nói. Bootstrap theo câu không đo được dao động giữa người nói; khi khoảng t rộng hơn, hãy tin khoảng t.
3. Nhiễu là tổng hợp, ranh giới âm lấy từ âm thanh sạch, và lỗi ghép không phải lỗi thật của người học.
4. Định vị chỉ dùng seed 42 và 40 âm mỗi bộ.
5. Tỉ lệ ở ngưỡng chung không so trực tiếp được với v2, vì v2 dùng quy tắc giải mã của M4.

## 9. Chạy lại

```powershell
.venv-xai/Scripts/python.exe scripts/xai/paper2_controls.py headonly --seed 42
```

Lặp lại với seed 52 và 62, rồi chạy `features`, `heads`. Sau đó chạy `population`, `fills`, `planted` với `--system` lần lượt là `l18`, `espeak`, `fullft42`, `fullft52`, `fullft62`, và `localise` với ba hệ đầu:

```powershell
.venv-xai/Scripts/python.exe scripts/xai/paper2_controls.py population --system l18
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/paper2_controls_aggregate.py
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/render_report.py --check
```

Toàn bộ mất khoảng 12 giờ trên GPU 4 GB. Hình 5: `figures/fig5_controls.png`. File này được sinh từ `04_template.md` và `results/paper2_v4.json`; không sửa số bằng tay.
