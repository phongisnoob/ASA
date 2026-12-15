# M4: calibrate lại theo L1 / theo tỉ lệ lỗi gốc, và xác nhận bộ chấm insertion (14/12/2026)

Số liệu tóm tắt nằm trong [m4_l1_calibration_insertion_confirm_2026-12-14/](m4_l1_calibration_insertion_confirm_2026-12-14/).

Script:
- `scripts/multidataset/calibrate_by_l1.py` cho phần 1;
- `scripts/multidataset/confirm_insertions_v3.py` cho phần 2.

Mọi lựa chọn (phương án, tham số, tiêu chí) được ghi trong docstring trước khi chạy. Không có gì được chọn trên speaker test.

## 1. Calibrate lại cho speaker không phải tiếng Việt

### Thiết lập

**Dữ liệu và mô hình.**
- Dữ liệu là 20 speaker L2-ARCTIC không phải tiếng Việt, cùng tập của [báo cáo kiểm chứng ngoài 10/12](m3_m4_external_l2arctic_2026-12-10.md): 5 L1 × 4 speaker, 1.940 câu.
- Mô hình là 12 checkpoint LayerNorm (4 fold × 3 seed).

**Bốn phương án calibrate**, áp cho từng speaker test *t* có L1 là *L*:

| Phương án | Fit trên | Dữ liệu của L được dùng |
|---|---|---|
| `vn` | artifact tiếng Việt có sẵn (mốc 10/12) | không |
| `vn_base_rate` | dữ liệu dev tiếng Việt, lấy mẫu lại cho tỉ lệ lỗi bằng tỉ lệ lỗi gốc của L | chỉ **một con số** (tỉ lệ lỗi), đo trên 3 speaker còn lại của L |
| `l1_refit` | 3 speaker còn lại của L | nhãn của 3 speaker đó |
| `non_vn_other` | 16 speaker thuộc 4 L1 khác | không |

- Mọi lần refit dùng đúng giao thức LOSO: `auto`, CV theo speaker, band bất định chọn trên OOF dev, mục tiêu OP1 (F1) hoặc OP2 (recall với FRR ≤ 5%).
- Speaker *t* không bao giờ nằm trong dữ liệu fit; script có assert kiểm tra điều này.
- **Fallback:** có 3/240 lần refit `l1_refit` ở OP2 không fit được, vì không phương án nào đạt FRR ≤ 5% trên dev. Những speaker đó dùng artifact `vn`, và được ghi trong `fits.csv`.

**Kiểm tra đầu vào.** Phương án `vn` tái tạo đúng các số của báo cáo 10/12: OP1 selective F1 0,537, FAR 0,502, FRR 0,094; OP2 ECE 0,115.

### Kết quả (20 speaker gộp, mean ± SD qua 12 checkpoint)

ROC-AUC (0,820) và PR-AUC (0,390) không đổi giữa các phương án, vì calibrate không đổi thứ hạng điểm.

**OP1 (tối đa F1):**

| Phương án | Selective F1 | Forced F1 | Coverage | FAR | FRR | Số checkpoint có selective F1 tốt hơn `vn` |
|---|---:|---:|---:|---:|---:|---:|
| `vn` | 0,537 ± 0,013 | 0,461 | 0,776 | 0,502 | 0,094 | — |
| `vn_base_rate` | 0,550 ± 0,011 | 0,438 | 0,740 | 0,589 | 0,066 | 9/12 |
| `l1_refit` | 0,574 ± 0,007 | 0,477 | 0,773 | 0,515 | 0,078 | **12/12** |
| `non_vn_other` | **0,577 ± 0,008** | 0,471 | 0,764 | 0,533 | 0,074 | **12/12** |

**OP2 (FRR ≤ 5% trên dev):**

| Phương án | Selective F1 | FRR test | ECE | Số checkpoint có FRR thấp hơn `vn` |
|---|---:|---:|---:|---:|
| `vn` | 0,539 ± 0,024 | 0,078 ± 0,023 | 0,115 | — |
| `vn_base_rate` | 0,539 ± 0,022 | 0,087 ± 0,024 | 0,089 | 6/12 |
| `l1_refit` | 0,504 ± 0,014 | **0,040 ± 0,003** | **0,013** | **12/12** |
| `non_vn_other` | 0,512 ± 0,013 | **0,042 ± 0,001** | 0,021 | **12/12** |

- ECE chỉ có khi calibrator là xác suất (Platt / isotonic).
- Ở OP2, `vn` có 2/12 checkpoint không có ECE, nên phép so ECE theo cặp chỉ trên 10 checkpoint (`l1_refit`) và 9 checkpoint (`non_vn_other`). ECE giảm ở tất cả các cặp đó.

Số theo từng L1 nằm trong `l1_calibration_summary.json`. Xu hướng giống bảng gộp; Hindi vẫn kém nhất (ROC-AUC 0,767).

### Đánh giá

1. **Fit lại trên dữ liệu ngoài tiếng Việt giúp rõ và ổn định.**
   - OP1: selective F1 +0,04, tốt hơn `vn` ở cả 12/12 checkpoint.
   - OP2: lấy lại được cam kết FRR ≤ 5% (0,040–0,042 trên test, so với 0,078), và ECE giảm từ 0,115 xuống 0,013–0,021.
2. **Không cần fit riêng cho từng L1.** `non_vn_other` (không dùng dữ liệu của L) ngang `l1_refit`. Lợi ích đến từ việc calibrate trên người không phải tiếng Việt nói chung, không đến từ L1 cụ thể.
3. **Chỉ chỉnh theo tỉ lệ lỗi gốc là chưa đủ.**
   - `vn_base_rate` giảm FRR ở OP1 nhưng tăng FAR (0,50 → 0,59). Selective F1 chỉ +0,013.
   - Ở OP2, nó gần như không khác `vn`.
   - Giả định label shift (phân bố điểm của từng lớp giống tiếng Việt) không đúng: người gán nhãn L2-ARCTIC đánh dấu lỗi khác nhau giữa các nhóm L1.
4. **FAR vẫn cao (0,50–0,53 ở OP1) với mọi phương án.** Một nửa số lỗi thật vẫn bị bỏ sót. Đây là giới hạn của điểm log-margin, không phải của ngưỡng.

**Đề xuất:**
- Với người học không phải tiếng Việt, dùng artifact fit trên nhiều L1 khác (kiểu `non_vn_other`) thay cho artifact tiếng Việt.
- Không cần dữ liệu gán nhãn của chính L1 đó.

**Giới hạn:**
- Mỗi L1 chỉ có 4 speaker. Số theo L1 là trung bình theo phone.
- Bảng câu bị loại vẫn như báo cáo 10/12. Ví dụ ASI chỉ còn 29/150 câu.

## 2. Xác nhận bộ chấm insertion với cấu hình chọn trước

### Thiết lập

**Cấu hình**, chốt trước trong [báo cáo Phase 4](m3_m4_v3_phase4_gate_2026-12-11.md):
- Zero-VN: `combiner` fit và calibrate trên gap tiếng Việt (`vn_loso`; ở đây dùng cả 4 speaker VN, vì test không phải tiếng Việt).
- VN-Adapted: `combiner` fit và calibrate trên EpaDB dev.

**Tập test:** EpaDB test, gồm 10 speaker, 353 câu, 6.051 gap và 38 gap dương (40 insertion).
- Phase 4 chỉ dùng eval_600 và EpaDB dev.
- Không checkpoint nào train trên speaker EpaDB test.

**Tiêu chí:** đặt từ trước, giống mục tiêu v3 ở mức gap: ROC-AUC ≥ 0,85 và forced F1 ≥ 0,35.

**Cách chạy:**
- Checkpoint, đặc trưng, cách chọn L2, calibrator và cách tính CI giống hệt Phase 4.
- Bootstrap theo câu, phân tầng theo speaker, B = 1000.
- Lấy trung bình qua 3 mô hình Zero-VN và 12 mô hình VN-Adapted.

**Tham chiếu:** `aligned_decode_only` là cờ insertion của chuỗi giải mã đã căn, tức đặc trưng mà combiner cũng dùng. Nó không fit gì, và không phải ứng viên.

### Kết quả (mức gap, [CI 95%])

| Cấu hình | ROC-AUC | PR-AUC | Precision | Recall | Forced F1 | Exact F1 | Đạt tiêu chí? |
|---|---:|---:|---:|---:|---:|---:|---|
| **VN-Adapted, combiner, epadb_dev** | **0,887** [0,817; 0,944] | 0,316 | 0,356 | 0,535 | **0,425** [0,303; 0,528] | 0,304 | **Đạt cả hai** (điểm ước lượng) |
| Zero-VN, combiner, vn_loso | 0,856 [0,773; 0,925] | 0,171 | 0,222 | 0,096 | 0,116 [0,029; 0,210] | 0,095 | AUC đạt, F1 **không đạt** |
| *Tham chiếu: VN-Adapted, cờ giải mã* | 0,803 [0,720; 0,878] | 0,200 | 0,321 | 0,614 | 0,422 | 0,312 | — |
| *Tham chiếu: Zero-VN, cờ giải mã* | 0,824 [0,745; 0,898] | 0,197 | 0,296 | 0,658 | 0,408 | 0,300 | — |

### Đánh giá

1. **VN-Adapted + EpaDB dev được xác nhận ở mức điểm ước lượng.**
   - Trên dữ liệu mới, AUC đạt 0,887 và F1 0,425, cả hai đều vượt tiêu chí.
   - Cận dưới CI của cả hai chỉ tiêu (0,817 và 0,303) vẫn nằm dưới ngưỡng, vì chỉ có 38 gap dương. Vì vậy đây là xác nhận yếu, chưa chắc chắn.
2. **Combiner cải thiện xếp hạng, không cải thiện F1.**
   - So với chỉ dùng cờ giải mã, AUC tăng 0,80 → 0,89 và PR-AUC tăng 0,20 → 0,32.
   - Forced F1 thì gần như bằng nhau (0,425 so với 0,422).
3. **Cấu hình Zero-VN + `vn_loso` không chuyển được sang EpaDB.**
   - Xếp hạng vẫn tốt (AUC 0,856), nhưng ngưỡng fit trên người Việt quá chặt: recall chỉ còn 0,10, F1 chỉ 0,12.
   - Đây là cùng hiện tượng với phần 1: calibration theo tiếng Việt không dùng được cho L1 khác.
4. Hai cấu hình được chốt trước cho hai mô hình khác nhau, nên không thể kết luận mô hình nào tốt hơn. Kết quả chỉ cho thấy calibrate trên dữ liệu cùng miền với tập test thì giữ được.

## Đang làm: train lại Dual-Path

Đã chuẩn bị [notebooks/v3_dual_path_retrain_colab.ipynb](../../notebooks/v3_dual_path_retrain_colab.ipynb).
- Notebook chạy lại 27 run, ghi checkpoint và export lên Drive.
- Nó chạy tiếp được sau khi Colab bị ngắt.

Kết quả sẽ được báo cáo riêng. Lý do không chạy trên máy dev: Fine-tune toàn bộ encoder 300M cần GPU khoảng 15 GB, trong khi máy dev chỉ có RTX 3050 4 GB, và kết nối Colab trong phiên này không hoạt động.

**Khối lượng cần chạy**, theo Phase 2B:
- 3 run Zero-VN, khoảng 53 phút T4 mỗi run;
- 24 run VN-Adapted, khoảng 6,5 phút mỗi run.

Tổng cộng khoảng 5,3 giờ T4.

**Lưu checkpoint:** `colab_finetune_encoder.py` đã có sẵn `--out` để ghi lên Drive. Tuy vậy, giữ mọi epoch top-k (fp16) cần khoảng 55 GB. Kết quả lần train lại: [v3_dual_path_retrain_2026-12-15.md](v3_dual_path_retrain_2026-12-15.md).

**Đối chiếu:** checkpoint mới chắc chắn sẽ có SHA khác với các pin cũ, vì train trên GPU không tất định. Vì vậy chỉ có thể kiểm tra rằng PER của lượt mới nằm trong CI cũ (Δ −4,68 [−5,28; −4,06]).
