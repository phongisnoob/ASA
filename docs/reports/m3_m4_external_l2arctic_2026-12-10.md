# Kiểm chứng ngoài: M3 và M4 trên 20 speaker L2-ARCTIC không phải tiếng Việt

Ngày chạy: 2026-12-10. Báo cáo này đo các checkpoint và artifact calibration của [lần chạy lại LOSO ngày 10/12](m3_m4_loso_rerun_2026-12-10.md) trên những speaker mà chúng chưa từng thấy. Không train lại, không chọn lại cấu hình, không fit lại calibration.

## Thiết lập

- **Dữ liệu:** 20 speaker L2-ARCTIC v5.0 có L1 khác tiếng Việt: Arabic (ABA, SKA, YBAA, ZHAA), Mandarin (BWC, LXC, NCC, TXHC), Hindi (ASI, RRBI, SVBI, TNI), Korean (HJK, HKK, YDCK, YKWK), Spanish (EBVS, ERMS, MBMPS, NJS).
- **Lọc nhãn:** dùng đúng `asa_m3.dataset.prepare_archives` như với tập tiếng Việt.
  - Có 2.999 TextGrid gán tay; 1.044 câu (34,8%) bị loại vì có nhãn không chắc chắn hoặc ngoài inventory. Lý do chính là phone có dấu `*` (1.603) và `err`.
  - Còn lại 1.955 câu cho M3.
  - Thêm 15 câu không vào được M4 vì M2 không có cách phát âm cho một từ (ví dụ "promoter's"), nên M4 có 1.940 câu.
- **Audio và feature:**
  - Audio 16 kHz tạo bằng `prepare_canonical_manifest`, giữ mọi kiểm tra hash và nhãn; chỉ bỏ cổng "chỉ tiếng Việt" của `verify_manifest_row`.
  - Feature lớp 18 trích bằng `asa-m3 extract-features` với cùng encoder: revision `1a640f32…`, cùng `checkpoint_fingerprint` như cache tiếng Việt.
  - SHA-256 của report feature: `1132dbea3b6553df2c0a82fbf0753713c4fa5894d13caa168fcb0dceeb66d433`.
- **M3:** chấm cả 12 checkpoint ngày 10/12 (LayerNorm + bias blank) và 12 checkpoint ngày 08/12 (không LayerNorm), giải mã greedy như khi đánh giá LOSO.
- **M2 và M4:**
  - M2 chạy theo lô: `prepare-corpus`, `validate-corpus`, rồi `align-mfa --mode legacy --acoustic-model english_us_arpa`, với `g2p.fail_on_unresolved_oov: false`. Cả 1.940 câu đều căn chỉnh thành công.
  - Gold M4 được tạo giống tập tiếng Việt: căn chỉnh minimum-edit giữa phone đích của M2 và phone thực phát âm gán tay. Gold SHA-256 là `12b08664c17bb02f6df27092e1bbb527e4dea8cfff5f403a58198ff575109a12`.
  - Mỗi checkpoint dùng đúng artifact `auto` OP1/OP2 đã fit trên 3 speaker tiếng Việt dev của lượt đó. Hash checkpoint được đối chiếu với `CHECKPOINT_SHA256`.

## M3: PER trên speaker mới

Kết quả là mean ± SD qua 12 checkpoint. Mỗi checkpoint chấm cùng 1.955 câu, gồm 62.622 phone tham chiếu.

| | 08/12 (không LayerNorm) | 10/12 (LayerNorm) |
|---|---:|---:|
| **20 speaker ngoài** | 31,85% ± 0,63 | **28,68% ± 0,40** |
| Arabic | 31,20% ± 1,03 | 27,37% ± 0,45 |
| Hindi | 33,65% ± 1,03 | 30,03% ± 0,64 |
| Korean | 29,77% ± 0,79 | 26,51% ± 0,58 |
| Mandarin | 33,49% ± 0,68 | 30,64% ± 0,53 |
| Spanish | 31,79% ± 0,65 | 29,19% ± 0,55 |
| *Tham chiếu: held-out tiếng Việt* | *26,82% ± 1,20* | *24,35% ± 1,64* |

- PER trên speaker ngoài cao hơn tiếng Việt khoảng 4–5 điểm, với cả hai loại checkpoint.
- LayerNorm vẫn giảm PER khoảng 3 điểm trên tất cả 20 speaker; speaker nào cũng giảm. Vì vậy cải thiện của LayerNorm không phải do chọn cấu hình theo 4 speaker tiếng Việt.
- Phân rã lỗi (10/12): substitution 16,9%, deletion 9,2%, insertion 2,7%, tính trên phone tham chiếu. So với 08/12, substitution và insertion giảm, còn deletion tăng nhẹ, giống xu hướng trên tập tiếng Việt.
- Speaker tốt nhất là YDCK (24,93%), kém nhất là EBVS (36,78%). Số theo từng speaker nằm trong `m3_external_per.json` (không commit).

## M4: phát hiện lỗi phát âm với calibration tiếng Việt

Bảng dưới là `auto` OP1, mean qua 12 checkpoint.

| | ROC-AUC | PR-AUC | Tỷ lệ lỗi gốc | PR-AUC / tỷ lệ gốc | Selective F1 | Coverage | FAR | FRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Tiếng Việt (LOSO)* | *0,900* | *0,735* | *0,238* | *3,1×* | *0,808* | *0,802* | *0,354* | *0,063* |
| **20 speaker ngoài** | **0,820** | **0,390** | **0,125** | **3,1×** | **0,537** | **0,776** | **0,502** | **0,094** |
| Arabic | 0,829 | 0,339 | 0,093 | 3,6× | 0,481 | 0,777 | 0,508 | 0,090 |
| Hindi | 0,767 | 0,278 | 0,108 | 2,6× | 0,422 | 0,774 | 0,581 | 0,106 |
| Korean | 0,825 | 0,344 | 0,100 | 3,4× | 0,497 | 0,790 | 0,506 | 0,088 |
| Mandarin | 0,830 | 0,469 | 0,160 | 2,9× | 0,611 | 0,768 | 0,456 | 0,100 |
| Spanish | 0,822 | 0,439 | 0,152 | 2,9× | 0,581 | 0,768 | 0,512 | 0,090 |

SD qua 12 checkpoint là nhỏ: ROC-AUC ±0,005, PR-AUC ±0,007, selective F1 ±0,013. Ở OP2, selective F1 là 0,539 và ECE là 0,115, so với 0,062 trên tập tiếng Việt.

Cách đọc bảng:

1. **Khả năng xếp hạng giảm vừa phải.** ROC-AUC không phụ thuộc ngưỡng, và giảm từ 0,90 xuống 0,82; Hindi kém nhất (0,77).
2. **PR-AUC giảm mạnh chủ yếu vì tỷ lệ lỗi gốc thấp hơn.** Tập ngoài chỉ có 12,5% phone sai, so với 23,8% ở tiếng Việt. Tính theo bội số so với tỷ lệ gốc, PR-AUC vẫn là 3,1×, ngang tiếng Việt.
3. **Ngưỡng và xác suất calibration không chuyển được sang L1 khác.**
   - FAR tăng từ 0,35 lên 0,50: ở OP1, M4 bỏ sót khoảng một nửa số lỗi thật.
   - Selective F1 giảm từ 0,81 xuống 0,54.
   - ECE ở OP2 gần gấp đôi.
   - Đây là kết quả dự kiến, vì artifact được fit trên người Việt với tỷ lệ lỗi gấp đôi.
4. **FRR vẫn thấp (0,09).** M4 hiếm khi báo lỗi oan cho phone đúng, nên trên speaker mới nó thận trọng chứ không ồn.

## Kết luận

- **M3 tổng quát hoá được ở mức vừa.** PER tăng khoảng 4 điểm trên L1 chưa thấy, và thứ tự giữa hai cấu hình được giữ nguyên.
- **Bộ phát hiện M4 vẫn có giá trị xếp hạng trên L1 khác.** Nhưng calibration tiếng Việt không dùng được nguyên trạng: muốn dùng cho L1 khác cần fit lại ngưỡng, hoặc tối thiểu điều chỉnh theo tỷ lệ lỗi gốc.
- Số tiếng Việt trong báo cáo LOSO vẫn chỉ nên trình bày như hiệu năng trên người học tiếng Việt.

## Giới hạn

1. **Tỷ lệ câu bị loại cao và rất khác nhau giữa các speaker.** Ví dụ ASI chỉ giữ 29/150 câu, ERMS 36, SVBI 37, ABA 47, trong khi HJK giữ 148. Mức dùng dấu `*` của người gán nhãn ảnh hưởng mạnh tới tập còn lại, và câu bị loại có thể là câu khó hơn.
2. **Số theo L1 là trung bình theo phone, không theo speaker.** Speaker giữ nhiều câu có trọng số lớn hơn.
3. **Mean ± SD là qua 12 checkpoint trên cùng một tập câu.** Nó đo độ ổn định của mô hình, không phải độ bất định do chọn speaker.
4. **Gold M4 vẫn phụ thuộc G2P của M2 và căn chỉnh minimum-edit**, như ở tập tiếng Việt. Có 15 câu bị loại vì từ ngoài từ điển.
5. **Các script đánh giá nằm trong `.tmp/external_l2arctic/` và không được commit.** Đó là `prepare.py`, `canonical.py`, `eval_m3.py`, `eval_m4.py`. Audio, feature, posterior, checkpoint và kết quả theo câu cũng không được commit. Dữ liệu L2-ARCTIC theo giấy phép CC BY-NC 4.0.
