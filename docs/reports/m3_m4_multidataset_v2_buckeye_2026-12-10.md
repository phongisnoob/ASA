# M3/M4 đa dataset v2: Buckeye, calibration theo profile, sửa nghịch lý PER–M4

Ngày: 2026-12-10. Nhánh `feat/multi-dataset-v2-buckeye` (tách từ `feat/multi-dataset-m3-m4`). Các commit: `1887cf3` (WS1 + nạp Buckeye), `14e2ff3` (WS3), `07b2642` (WS4) và commit chứa báo cáo này. Mốc so sánh vẫn là `7c19bf8`.

Kết quả thô nằm trong [m3_m4_multidataset_v2_buckeye_2026-12-10/](m3_m4_multidataset_v2_buckeye_2026-12-10/). Mọi bảng số dưới đây được in bởi `python scripts/multidataset/report_tables.py --edition v2 docs/reports/m3_m4_multidataset_v2_buckeye_2026-12-10`. Thêm `--check` để xác nhận từng dòng bảng khớp tới 4 chữ số thập phân.

## Kết luận

- **Cấu hình tiếng Việt mặc định giữ nguyên là `7c19bf8`.**
  - Hai ứng viên v2, chọn theo validation PER, đều giảm PER trên Benchmark A: Stage-2-Anchored 21,39, Joint-weighted 22,20, so với 24,35.
  - Nhưng cả hai đều không vượt `7c19bf8` về ROC-AUC (0,8909 và 0,8816 so với 0,8997) và PR-AUC (0,7140 và 0,6911 so với 0,7347).
  - OP2 FAR cũng vượt 0,50.
  - Nghịch lý "PER tốt hơn nhưng M4 kém hơn" của v1 vẫn còn: thu hẹp so với Joint v1, nhưng chưa được giải.
- **Calibration chỉ trên EpaDB dev (`epadb_only`) sửa được phần lớn lệch regime của v1, nhưng không đạt trọn mục tiêu.**
  - Với `7c19bf8`, OP2 trên A chuyển từ FRR 0,0099 / FAR 0,7954 (`mixed`) sang 0,0275 / 0,6119.
  - Mục tiêu là FRR ~0,04–0,07 và FAR ~0,40–0,45.
  - OP1 đạt FRR 0,0736 / FAR 0,4057.
  - Hai profile `balanced` không tốt hơn, và có lần fit OP2 thất bại (cột Run < 12).
- **Buckeye giúp M3 rõ rệt.**
  - Stage-1-Native (thêm 32 speaker bản ngữ Buckeye, không có dữ liệu tiếng Việt) giảm PER zero-shot trên A từ 23,94 xuống 22,65. Con số này đã thấp hơn `7c19bf8` (24,35), dù `7c19bf8` được train trên tiếng Việt.
  - Trên 4 speaker Buckeye test, PER giảm từ 33,78 xuống 25,18.
- **Chấm GMU theo từng câu tốt hơn theo cả đoạn với cả hai mô hình.**
  - `7c19bf8`: PER 35,91 → 33,70, ROC-AUC 0,8039 → 0,8157.
  - Joint-full: PER 33,49 → 32,34.
- **Không đặc trưng M4 mới nào qua tiêu chí dev nghiêm ngặt.** M4 tiếp tục dùng `log_margin`.
- **Chỉ số slide-parity:**
  - Các ứng viên v2 chẩn đoán substitution đúng hơn: ở OP2, 0,8039 so với 0,7522.
  - Ở OP2 chúng cũng có forced F1 cao hơn, vì FRR ở OP2 cao hơn một chút.
  - Ở OP1 chúng thua `7c19bf8` cả forced F1 lẫn final-consonant F1.
  - Insertion AUC/F1 không tính được: gold Benchmark A không có dòng insertion nào (chi tiết bên dưới).

## Dữ liệu mới: Buckeye

- **Nguồn:** `data/buckeye` cạnh thư mục repo (ngoài git), giấy phép nghiên cứu, không phân phối lại. Script chỉ đọc zip trong bộ nhớ; không file nào trong thư mục nguồn bị sửa. Audio cắt ra và feature nằm dưới `.tmp/multidataset/buckeye` (git-ignored).
- **Ánh xạ sang CMU-39:** `BUCKEYE_FOLDS` trong `modules/m3/src/asa_m3/datasets/phoneme_maps.py`, `MAP_VERSION` 1.1.0.
  - Nguyên âm mũi được gộp về nguyên âm miệng.
  - `el/em/en/nx/eng/hv/h/dx` được gộp về phone CMU tương ứng.
  - Nhãn `tq` (glottal stop) bị quarantine nguyên câu; lựa chọn khác (`--buckeye-tq map_t`) không được dùng.
- **Cắt câu:**
  - Đoạn giới hạn bởi khoảng lặng, nối qua các khoảng lặng ≤ 1,0 s.
  - Dài 2,5–10 s, tối thiểu 4 phone.
  - Bỏ câu có nhãn `<…>` ở tầng từ (ngoài `<SIL>`/`<VOCNOISE>`).
  - Tối đa 125 câu mỗi speaker, chọn bằng hash `asa-buckeye-cap-v1`.
- **Kết quả:** 3.872 câu, 5,88 giờ, 40 speaker.
  - Câu bị loại đều ghi lý do: `segment_past_audio_end` (audio s1901b, s2902b bị cắt cụt), `no_words_tier_text`, `quarantined:{…}`. Số đếm nằm trong `data/splits/multi_dataset/dataset_counts.json`.
- **Chia speaker** (`buckeye_split.txt`):
  - Train: 32 speaker, 3.102 câu.
  - Validation: s04, s09, s21, s25, 368 câu.
  - Test: s11, s17, s34, s40, 402 câu.
  - Hash `asa-buckeye-test-v1` / `asa-m3-stage1-val-v1`; không speaker nào trùng giữa các tập.
- **Feature lớp 18 (XLS-R):** trích trên Colab T4 cho 3.872/3.872 câu, không lỗi. Fingerprint checkpoint `5e35a61c…` và audio SHA đều được kiểm tra lại khi nạp.

## WS1: profile calibration

`fit_disjoint_calibration` nhận thêm tham số `failures`: khi không phương pháp nào đạt ràng buộc FRR trong grouped CV, OP đó được ghi vào `*_calibration_failures.json` thay vì làm dừng cả lượt chạy. Các profile:

- `vn`: calibration gốc của `7c19bf8` (3 speaker tiếng Việt dev).
- `mixed`: dev của v1, gồm 10 speaker EpaDB và 125 speaker speechocean762. 89% phone đến từ speechocean762.
- `epadb_only`: chỉ 10 speaker EpaDB dev.
- `balanced`: EpaDB dev cộng câu speechocean762 train, lấy nguyên câu theo thứ tự hash (`asa-m4-balanced-dev-v1`) cho tới khi bằng số phone của EpaDB.
- `balanced_adult`: như `balanced`, chỉ người lớn.
- `so762_only`: 125 speaker speechocean762 train, dùng cho Benchmark C.

**Lệch so với prompt:** prompt yêu cầu "trọng số nghịch đảo kích thước dataset". Calibrator M4 không nhận trọng số mẫu, nên `balanced` cân bằng bằng cách lấy mẫu nguyên câu cho số phone bằng nhau.

### Benchmark A (LOSO tiếng Việt) theo profile

**OP1**

| Calibration \| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| vn \| `7c19bf8` | 12 | global×11 phone×1 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,8080 ± 0,0409 | 0,0580 ± 0,0059 | 0,8020 ± 0,0424 | 0,0625 ± 0,0086 | 0,3543 ± 0,0431 |
| mixed \| `7c19bf8` | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7920 ± 0,0451 | 0,0562 ± 0,0071 | 0,8075 ± 0,0098 | 0,0590 ± 0,0062 | 0,3955 ± 0,0606 |
| mixed \| Stage-2 v1 | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7791 ± 0,0482 | 0,0546 ± 0,0040 | 0,8132 ± 0,0116 | 0,0563 ± 0,0065 | 0,4241 ± 0,0691 |
| mixed \| Joint v1 | 12 | phone×12 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7560 ± 0,0580 | 0,0574 ± 0,0047 | 0,8191 ± 0,0098 | 0,0574 ± 0,0087 | 0,4484 ± 0,0834 |
| epadb_only \| `7c19bf8` | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7910 ± 0,0368 | 0,0805 ± 0,0082 | 0,7194 ± 0,0130 | 0,0736 ± 0,0079 | 0,4057 ± 0,0681 |
| epadb_only \| Stage-2 v1 | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7946 ± 0,0342 | 0,0681 ± 0,0088 | 0,7405 ± 0,0125 | 0,0654 ± 0,0076 | 0,4209 ± 0,0650 |
| epadb_only \| Joint v1 | 12 | global×3 phone×9 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7810 ± 0,0387 | 0,0664 ± 0,0082 | 0,7476 ± 0,0161 | 0,0598 ± 0,0112 | 0,4597 ± 0,0808 |
| balanced \| `7c19bf8` | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7904 ± 0,0362 | 0,0654 ± 0,0072 | 0,7364 ± 0,0106 | 0,0625 ± 0,0042 | 0,4494 ± 0,0516 |
| balanced \| Stage-2 v1 | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7886 ± 0,0442 | 0,0586 ± 0,0075 | 0,7440 ± 0,0103 | 0,0514 ± 0,0065 | 0,4899 ± 0,0626 |
| balanced \| Joint v1 | 12 | global×2 phone×10 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7714 ± 0,0492 | 0,0559 ± 0,0065 | 0,7568 ± 0,0127 | 0,0446 ± 0,0077 | 0,5253 ± 0,0623 |
| balanced_adult \| `7c19bf8` | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7852 ± 0,0353 | 0,0628 ± 0,0108 | 0,7832 ± 0,0118 | 0,0721 ± 0,0072 | 0,3925 ± 0,0578 |
| balanced_adult \| Stage-2 v1 | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7822 ± 0,0391 | 0,0562 ± 0,0076 | 0,7994 ± 0,0110 | 0,0641 ± 0,0077 | 0,4171 ± 0,0586 |
| balanced_adult \| Joint v1 | 12 | global×6 phone×6 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7597 ± 0,0451 | 0,0545 ± 0,0069 | 0,8367 ± 0,0241 | 0,0613 ± 0,0112 | 0,4263 ± 0,0732 |

**OP2**

| Calibration \| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| vn \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,8124 ± 0,0434 | 0,0665 ± 0,0330 | 0,7799 ± 0,0770 | 0,0509 ± 0,0180 | 0,4096 ± 0,0823 |
| mixed \| `7c19bf8` | 12 | global×1 iso×1 phone×10 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,6809 ± 0,0812 | 0,0252 ± 0,0050 | 0,7307 ± 0,0276 | 0,0099 ± 0,0033 | 0,7954 ± 0,0431 |
| mixed \| Stage-2 v1 | 12 | global×5 iso×2 phone×5 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,5745 ± 0,2102 | 0,0268 ± 0,0039 | 0,7365 ± 0,0316 | 0,0068 ± 0,0033 | 0,8374 ± 0,0705 |
| mixed \| Joint v1 | 12 | global×5 phone×7 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,5705 ± 0,1363 | 0,0327 ± 0,0049 | 0,7554 ± 0,0312 | 0,0081 ± 0,0032 | 0,8343 ± 0,0502 |
| epadb_only \| `7c19bf8` | 12 | global×5 iso×1 phone×6 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7533 ± 0,0725 | 0,0319 ± 0,0062 | 0,7866 ± 0,0127 | 0,0275 ± 0,0093 | 0,6119 ± 0,0962 |
| epadb_only \| Stage-2 v1 | 12 | global×11 iso×1 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7737 ± 0,0470 | 0,0311 ± 0,0042 | 0,8202 ± 0,0277 | 0,0294 ± 0,0080 | 0,5407 ± 0,0731 |
| epadb_only \| Joint v1 | 12 | global×10 iso×2 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7209 ± 0,0699 | 0,0410 ± 0,0074 | 0,8005 ± 0,0507 | 0,0243 ± 0,0112 | 0,6314 ± 0,1047 |
| balanced \| `7c19bf8` | 12 | global×7 iso×1 phone×4 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7194 ± 0,0945 | 0,0268 ± 0,0055 | 0,7478 ± 0,0238 | 0,0127 ± 0,0045 | 0,7322 ± 0,0691 |
| balanced \| Stage-2 v1 | 9 | global×5 iso×2 phone×2 | 0,8906 ± 0,0077 | 0,7196 ± 0,0349 | 0,6746 ± 0,1099 | 0,0281 ± 0,0044 | 0,7559 ± 0,0269 | 0,0099 ± 0,0047 | 0,7647 ± 0,0755 |
| balanced \| Joint v1 | 8 | global×4 phone×4 | 0,8764 ± 0,0107 | 0,6728 ± 0,0411 | 0,6083 ± 0,1227 | 0,0348 ± 0,0065 | 0,7834 ± 0,0288 | 0,0129 ± 0,0057 | 0,7784 ± 0,0693 |
| balanced_adult \| `7c19bf8` | 11 | global×4 iso×3 phone×4 | 0,9005 ± 0,0089 | 0,7342 ± 0,0265 | 0,6968 ± 0,0712 | 0,0246 ± 0,0048 | 0,7334 ± 0,0324 | 0,0091 ± 0,0034 | 0,7847 ± 0,0472 |
| balanced_adult \| Stage-2 v1 | 9 | global×6 iso×2 phone×1 | 0,8913 ± 0,0076 | 0,7170 ± 0,0347 | 0,5697 ± 0,1785 | 0,0271 ± 0,0044 | 0,7378 ± 0,0332 | 0,0065 ± 0,0037 | 0,8372 ± 0,0831 |
| balanced_adult \| Joint v1 | 8 | global×4 phone×4 | 0,8764 ± 0,0094 | 0,6808 ± 0,0353 | 0,5881 ± 0,1213 | 0,0324 ± 0,0057 | 0,7589 ± 0,0316 | 0,0085 ± 0,0037 | 0,8220 ± 0,0500 |

- ROC-AUC và PR-AUC không phụ thuộc calibration, nên giống nhau giữa các profile của cùng một M3. Riêng các dòng có Run < 12 khác đi, vì chỉ lấy trung bình trên những run fit được.
- `epadb_only` là profile duy nhất kéo OP2 của `7c19bf8` ra khỏi vùng quá thận trọng. FRR 0,0275 vẫn dưới mục tiêu ~0,04–0,07, nên FAR 0,6119 vẫn cao.
- Cả hai profile `balanced` đều có lần fit OP2 thất bại: Stage-2 còn 9/12 run và Joint còn 8/12 run ở cả hai profile; `7c19bf8` còn 11/12 run với `balanced_adult`.

### Benchmark B, C, D theo profile (joint-full)

**OP1**

| Benchmark \| calibration (joint-full) | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B_gmu \| mixed | 3 | phone×3 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7100 ± 0,0094 | 0,1142 ± 0,0017 | 0,7819 ± 0,0159 | 0,0952 ± 0,0060 | 0,4560 ± 0,0129 |
| B_gmu \| epadb_only | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7444 ± 0,0090 | 0,1326 ± 0,0052 | 0,7136 ± 0,0204 | 0,0961 ± 0,0101 | 0,4277 ± 0,0222 |
| B_gmu \| balanced | 3 | phone×3 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7382 ± 0,0058 | 0,1134 ± 0,0032 | 0,7154 ± 0,0124 | 0,0791 ± 0,0047 | 0,4834 ± 0,0129 |
| B_gmu \| balanced_adult | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7182 ± 0,0149 | 0,1189 ± 0,0082 | 0,7897 ± 0,0303 | 0,1052 ± 0,0086 | 0,4148 ± 0,0152 |
| B_gmu \| so762_only | 3 | phone×3 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7146 ± 0,0064 | 0,1136 ± 0,0032 | 0,7694 ± 0,0129 | 0,0857 ± 0,0049 | 0,4709 ± 0,0132 |
| C_so762@2.0 \| mixed | 3 | phone×3 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5790 ± 0,0036 | 0,1210 ± 0,0045 | 0,7456 ± 0,0050 | 0,1094 ± 0,0036 | 0,5149 ± 0,0021 |
| C_so762@2.0 \| epadb_only | 3 | global×1 phone×2 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5425 ± 0,0010 | 0,1819 ± 0,0068 | 0,6870 ± 0,0120 | 0,1273 ± 0,0044 | 0,5241 ± 0,0137 |
| C_so762@2.0 \| balanced | 3 | phone×3 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5761 ± 0,0038 | 0,1337 ± 0,0021 | 0,6787 ± 0,0061 | 0,0981 ± 0,0023 | 0,5649 ± 0,0098 |
| C_so762@2.0 \| balanced_adult | 3 | global×1 phone×2 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5392 ± 0,0154 | 0,1491 ± 0,0153 | 0,7575 ± 0,0367 | 0,1363 ± 0,0078 | 0,5014 ± 0,0109 |
| C_so762@2.0 \| so762_only | 3 | phone×3 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5865 ± 0,0031 | 0,1147 ± 0,0066 | 0,7362 ± 0,0054 | 0,1006 ± 0,0032 | 0,5295 ± 0,0095 |
| C_so762@1.5 \| mixed | 3 | phone×3 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3894 ± 0,0034 | 0,1483 ± 0,0090 | 0,7456 ± 0,0050 | 0,1412 ± 0,0031 | 0,3283 ± 0,0045 |
| C_so762@1.5 \| epadb_only | 3 | global×1 phone×2 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3690 ± 0,0036 | 0,1978 ± 0,0110 | 0,6870 ± 0,0120 | 0,1554 ± 0,0046 | 0,3303 ± 0,0264 |
| C_so762@1.5 \| balanced | 3 | phone×3 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3930 ± 0,0023 | 0,1531 ± 0,0012 | 0,6787 ± 0,0061 | 0,1262 ± 0,0031 | 0,3906 ± 0,0086 |
| C_so762@1.5 \| balanced_adult | 3 | global×1 phone×2 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3595 ± 0,0012 | 0,1685 ± 0,0094 | 0,7575 ± 0,0367 | 0,1661 ± 0,0071 | 0,3088 ± 0,0255 |
| C_so762@1.5 \| so762_only | 3 | phone×3 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,3983 ± 0,0028 | 0,1395 ± 0,0129 | 0,7362 ± 0,0054 | 0,1319 ± 0,0036 | 0,3463 ± 0,0091 |
| D_epadb \| mixed | 3 | phone×3 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,6733 ± 0,0105 | 0,0519 ± 0,0016 | 0,8368 ± 0,0015 | 0,0364 ± 0,0015 | 0,5519 ± 0,0144 |
| D_epadb \| epadb_only | 3 | global×1 phone×2 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,7200 ± 0,0250 | 0,0519 ± 0,0041 | 0,7785 ± 0,0097 | 0,0417 ± 0,0006 | 0,5295 ± 0,0238 |
| D_epadb \| balanced | 3 | phone×3 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,7311 ± 0,0098 | 0,0447 ± 0,0007 | 0,7857 ± 0,0083 | 0,0318 ± 0,0003 | 0,5584 ± 0,0150 |
| D_epadb \| balanced_adult | 3 | global×1 phone×2 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,6922 ± 0,0300 | 0,0461 ± 0,0036 | 0,8467 ± 0,0222 | 0,0456 ± 0,0015 | 0,5026 ± 0,0177 |
| D_epadb \| so762_only | 3 | phone×3 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,6481 ± 0,0136 | 0,0538 ± 0,0026 | 0,8264 ± 0,0085 | 0,0323 ± 0,0016 | 0,6003 ± 0,0195 |

**OP2**

| Benchmark \| calibration (joint-full) | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| B_gmu \| mixed | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,5507 ± 0,0149 | 0,0803 ± 0,0046 | 0,7042 ± 0,0015 | 0,0178 ± 0,0007 | 0,8127 ± 0,0060 |
| B_gmu \| epadb_only | 3 | global×2 phone×1 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,6727 ± 0,0253 | 0,1041 ± 0,0092 | 0,7879 ± 0,0270 | 0,0621 ± 0,0148 | 0,5763 ± 0,0652 |
| B_gmu \| balanced | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,6178 ± 0,0076 | 0,0882 ± 0,0026 | 0,7278 ± 0,0036 | 0,0264 ± 0,0023 | 0,7367 ± 0,0035 |
| B_gmu \| balanced_adult | 2 | phone×2 | 0,8039 ± 0,0028 | 0,5953 ± 0,0064 | 0,5555 ± 0,0153 | 0,0823 ± 0,0064 | 0,7020 ± 0,0012 | 0,0142 ± 0,0000 | 0,8137 ± 0,0060 |
| B_gmu \| so762_only | 1 | phone×1 | 0,8067 ± 0,0000 | 0,6017 ± 0,0000 | 0,5333 ± 0,0000 | 0,0742 ± 0,0000 | 0,6942 ± 0,0000 | 0,0153 ± 0,0000 | 0,8331 ± 0,0000 |
| C_so762@2.0 \| mixed | 3 | global×1 phone×2 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,4294 ± 0,0029 | 0,0612 ± 0,0024 | 0,7090 ± 0,0044 | 0,0230 ± 0,0009 | 0,8344 ± 0,0032 |
| C_so762@2.0 \| epadb_only | 3 | global×2 phone×1 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,5150 ± 0,0160 | 0,0987 ± 0,0039 | 0,7771 ± 0,0217 | 0,0843 ± 0,0167 | 0,6264 ± 0,0449 |
| C_so762@2.0 \| balanced | 3 | global×1 phone×2 | 0,7444 ± 0,0023 | 0,3755 ± 0,0016 | 0,4726 ± 0,0054 | 0,0646 ± 0,0032 | 0,7232 ± 0,0034 | 0,0345 ± 0,0029 | 0,7812 ± 0,0121 |
| C_so762@2.0 \| balanced_adult | 2 | phone×2 | 0,7438 ± 0,0026 | 0,3749 ± 0,0017 | 0,4346 ± 0,0012 | 0,0590 ± 0,0018 | 0,7109 ± 0,0026 | 0,0257 ± 0,0014 | 0,8262 ± 0,0027 |
| C_so762@2.0 \| so762_only | 1 | phone×1 | 0,7464 ± 0,0000 | 0,3765 ± 0,0000 | 0,4114 ± 0,0000 | 0,0593 ± 0,0000 | 0,7059 ± 0,0000 | 0,0202 ± 0,0000 | 0,8514 ± 0,0000 |
| C_so762@1.5 \| mixed | 3 | global×1 phone×2 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,5312 ± 0,0063 | 0,0105 ± 0,0003 | 0,7090 ± 0,0044 | 0,0294 ± 0,0011 | 0,6827 ± 0,0011 |
| C_so762@1.5 \| epadb_only | 3 | global×2 phone×1 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,4298 ± 0,0251 | 0,0639 ± 0,0095 | 0,7771 ± 0,0217 | 0,1035 ± 0,0192 | 0,4075 ± 0,0480 |
| C_so762@1.5 \| balanced | 3 | global×1 phone×2 | 0,8428 ± 0,0002 | 0,2614 ± 0,0005 | 0,5162 ± 0,0123 | 0,0152 ± 0,0013 | 0,7232 ± 0,0034 | 0,0436 ± 0,0041 | 0,5972 ± 0,0127 |
| C_so762@1.5 \| balanced_adult | 2 | phone×2 | 0,8427 ± 0,0002 | 0,2615 ± 0,0006 | 0,5223 ± 0,0049 | 0,0106 ± 0,0003 | 0,7109 ± 0,0026 | 0,0324 ± 0,0015 | 0,6702 ± 0,0040 |
| C_so762@1.5 \| so762_only | 1 | phone×1 | 0,8430 ± 0,0000 | 0,2609 ± 0,0000 | 0,5373 ± 0,0000 | 0,0098 ± 0,0000 | 0,7059 ± 0,0000 | 0,0254 ± 0,0000 | 0,7066 ± 0,0000 |
| D_epadb \| mixed | 3 | global×1 phone×2 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,2902 ± 0,0295 | 0,0276 ± 0,0012 | 0,8210 ± 0,0026 | 0,0037 ± 0,0004 | 0,9251 ± 0,0114 |
| D_epadb \| epadb_only | 3 | global×2 phone×1 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,5376 ± 0,0388 | 0,0368 ± 0,0028 | 0,8641 ± 0,0168 | 0,0224 ± 0,0057 | 0,7320 ± 0,0605 |
| D_epadb \| balanced | 3 | global×1 phone×2 | 0,8558 ± 0,0033 | 0,5423 ± 0,0061 | 0,3676 ± 0,0062 | 0,0356 ± 0,0064 | 0,8287 ± 0,0020 | 0,0072 ± 0,0003 | 0,8893 ± 0,0024 |
| D_epadb \| balanced_adult | 2 | phone×2 | 0,8536 ± 0,0014 | 0,5395 ± 0,0056 | 0,3228 ± 0,0062 | 0,0318 ± 0,0009 | 0,8231 ± 0,0028 | 0,0041 ± 0,0003 | 0,9116 ± 0,0015 |
| D_epadb \| so762_only | 1 | phone×1 | 0,8550 ± 0,0000 | 0,5450 ± 0,0000 | 0,2903 ± 0,0000 | 0,0264 ± 0,0000 | 0,8222 ± 0,0000 | 0,0028 ± 0,0000 | 0,9265 ± 0,0000 |

- **C (speechocean762):** `so762_only` cho selective F1 cao nhất ở OP1 cả với ngưỡng `< 2` (0,5865) và `< 1,5` (0,3983). Ở OP2 chỉ 1/3 seed fit được; 2 seed còn lại thất bại ràng buộc FRR.
- **B và D:** `epadb_only` cho FAR OP2 thấp nhất. FRR trên B (0,0621) vượt 0,05.

## WS3: M3 theo trọng số và anchor

### PER

| M3 | PER A (mean ± SD) | Micro PER | HQTV | PNV | THV | TLV |
|---|---:|---:|---:|---:|---:|---:|
| `7c19bf8` | 24,35 ± 1,64 | 24,27 | 25,26 | 22,23 | 26,20 | 23,72 |
| Stage-1 v1 (zero-shot) | 23,94 ± 2,02 | 23,84 | 25,24 | 20,90 | 26,08 | 23,55 |
| Stage-1-Native (zero-shot) | 22,65 ± 2,41 | 22,53 | 24,78 | 18,97 | 24,79 | 22,06 |
| Stage-2 v1 | 22,96 ± 1,40 | 22,88 | 23,95 | 20,63 | 23,86 | 23,38 |
| Joint v1 | 22,20 ± 1,94 | 22,09 | 23,80 | 19,01 | 23,55 | 22,43 |
| Stage-2-Anchored lr 2e-4, λ 0 | 21,39 ± 1,96 | 21,29 | 22,93 | 18,08 | 22,63 | 21,94 |
| Joint-weighted w_vn 3 | 22,20 ± 1,99 | 22,10 | 24,13 | 19,07 | 23,37 | 22,25 |

| Stage-1 | seed 42 | seed 52 | seed 62 | PER Buckeye test (mean ± SD) |
|---|---:|---:|---:|---:|
| Stage-1 v1 (zero-shot) | 34,37 | 33,29 | 33,68 | 33,78 ± 0,45 |
| Stage-1-Native (zero-shot) | 25,38 | 24,74 | 25,42 | 25,18 ± 0,31 |

| Cấu hình WS3 | Validation PER (chọn) | PER A (mean ± SD) |
|---|---:|---:|
| `joint_w3` | 19,85 | 22,20 ± 1,99 |
| `joint_w5` | 20,04 | 22,24 ± 1,78 |
| `joint_w8` | 20,31 | 22,61 ± 1,88 |
| `s2a_lr1e-4_l0` | 19,94 | 21,34 ± 2,06 |
| `s2a_lr1e-4_l1e-2` | 20,06 | 21,44 ± 2,08 |
| `s2a_lr1e-4_l1e-3` | 19,93 | 21,32 ± 2,05 |
| `s2a_lr2e-4_l0` | 19,91 | 21,39 ± 1,96 |
| `s2a_lr2e-4_l1e-2` | 20,02 | 21,38 ± 2,12 |
| `s2a_lr2e-4_l1e-3` | 19,95 | 21,45 ± 2,03 |
| `s2a_lr3e-4_l0` | 19,93 | 21,50 ± 1,96 |
| `s2a_lr3e-4_l1e-2` | 20,16 | 21,49 ± 2,11 |
| `s2a_lr3e-4_l1e-3` | 19,92 | 21,49 ± 2,01 |

- **Cách lấy mẫu:**
  - Trọng số mẫu (`dataset:`/`l1:`) được áp bằng cách lấy mẫu lại mỗi epoch: giữ floor(w) bản sao, cộng thêm một bản với xác suất bằng phần lẻ. Cách nhân trọng số vào loss không có tác dụng, vì clip gradient và AdamW chuẩn hoá lại; các run thử theo cách đó đã bị loại.
  - Stage-1-Native: Buckeye chiếm 40% mẫu mỗi epoch.
- **Chọn cấu hình:** theo validation PER, không dùng test.
  - Stage-2-Anchored chọn `s2a_lr2e-4_l0`; Joint-weighted chọn `joint_w3`.
  - Grid Stage-2 cho PER A trong khoảng 21,32–21,50, chênh lệch nhỏ hơn SD giữa fold (~2), nên thứ tự trong grid không có ý nghĩa thống kê.
  - L2-SP với λ ∈ {10⁻³, 10⁻²} gần như không đổi gì; λ có lẽ quá nhỏ so với độ lớn của loss CTC.
- **Rủi ro so sánh nhiều lần:** 12 cấu hình × 2 họ được đánh giá trên cùng 4 speaker. Ứng viên được chọn theo validation, nhưng 12 PER test vẫn được báo cáo, nên khoảng cách nhỏ giữa các cấu hình không nên coi là thật.
- **Ablation EpaDB `DX → T`** (tuỳ chọn trong prompt): chưa chạy.

### M4 trên Benchmark A với các ứng viên (calibration `epadb_only`)

**OP1** (calibration epadb_only)

| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8` | 12 | phone×12 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7910 ± 0,0368 | 0,0805 ± 0,0082 | 0,7194 ± 0,0130 | 0,0736 ± 0,0079 | 0,4057 ± 0,0681 |
| Stage-2 v1 | 12 | phone×12 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7946 ± 0,0342 | 0,0681 ± 0,0088 | 0,7405 ± 0,0125 | 0,0654 ± 0,0076 | 0,4209 ± 0,0650 |
| Joint v1 | 12 | global×3 phone×9 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7810 ± 0,0387 | 0,0664 ± 0,0082 | 0,7476 ± 0,0161 | 0,0598 ± 0,0112 | 0,4597 ± 0,0808 |
| Stage-2-Anchored lr 2e-4, λ 0 | 12 | phone×12 | 0,8909 ± 0,0057 | 0,7140 ± 0,0199 | 0,7932 ± 0,0378 | 0,0646 ± 0,0085 | 0,7491 ± 0,0109 | 0,0618 ± 0,0094 | 0,4463 ± 0,0670 |
| Joint-weighted w_vn 3 | 12 | global×1 phone×11 | 0,8816 ± 0,0117 | 0,6911 ± 0,0390 | 0,7869 ± 0,0410 | 0,0663 ± 0,0097 | 0,7458 ± 0,0197 | 0,0600 ± 0,0107 | 0,4490 ± 0,0828 |

**OP2** (calibration epadb_only)

| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8` | 12 | global×5 iso×1 phone×6 | 0,8997 ± 0,0088 | 0,7347 ± 0,0255 | 0,7533 ± 0,0725 | 0,0319 ± 0,0062 | 0,7866 ± 0,0127 | 0,0275 ± 0,0093 | 0,6119 ± 0,0962 |
| Stage-2 v1 | 12 | global×11 iso×1 | 0,8907 ± 0,0067 | 0,7165 ± 0,0322 | 0,7737 ± 0,0470 | 0,0311 ± 0,0042 | 0,8202 ± 0,0277 | 0,0294 ± 0,0080 | 0,5407 ± 0,0731 |
| Joint v1 | 12 | global×10 iso×2 | 0,8767 ± 0,0095 | 0,6815 ± 0,0358 | 0,7209 ± 0,0699 | 0,0410 ± 0,0074 | 0,8005 ± 0,0507 | 0,0243 ± 0,0112 | 0,6314 ± 0,1047 |
| Stage-2-Anchored lr 2e-4, λ 0 | 12 | global×8 iso×1 phone×3 | 0,8909 ± 0,0057 | 0,7140 ± 0,0199 | 0,7547 ± 0,0657 | 0,0331 ± 0,0054 | 0,8248 ± 0,0191 | 0,0333 ± 0,0114 | 0,5572 ± 0,1011 |
| Joint-weighted w_vn 3 | 12 | global×9 iso×2 phone×1 | 0,8816 ± 0,0117 | 0,6911 ± 0,0390 | 0,7406 ± 0,0650 | 0,0370 ± 0,0055 | 0,8284 ± 0,0432 | 0,0332 ± 0,0110 | 0,5604 ± 0,1069 |

| Ứng viên | PER A | ROC-AUC | PR-AUC | OP2 FRR | OP2 FAR | Đạt mốc promote |
|---|---:|---:|---:|---:|---:|---|
| Mốc `7c19bf8` | < 24,35 | > 0,8997 | > 0,7347 | ≤ 0,07 | < 0,50 | — |
| Stage-2 v1 | 22,96 | 0,8907 | 0,7165 | 0,0294 | 0,5407 | không |
| Joint v1 | 22,20 | 0,8767 | 0,6815 | 0,0243 | 0,6314 | không |
| Stage-2-Anchored lr 2e-4, λ 0 | 21,39 | 0,8909 | 0,7140 | 0,0333 | 0,5572 | không |
| Joint-weighted w_vn 3 | 22,20 | 0,8816 | 0,6911 | 0,0332 | 0,5604 | không |

Không ứng viên nào đạt mốc promote. PER đạt, nhưng ROC-AUC và PR-AUC đều dưới `7c19bf8`, và FAR ở OP2 > 0,50.

### Chẩn đoán `log_margin`

| M3 | Nhãn gold | n | log_margin | Entropy | Logit norm |
|---|---|---:|---:|---:|---:|
| `7c19bf8` | correct | 35358 | 3,1754 | 0,2565 | 30,21 |
| `7c19bf8` | deletion | 3576 | -4,1470 | 0,2224 | 30,64 |
| `7c19bf8` | substitution | 7446 | -3,5242 | 0,2754 | 30,60 |
| Stage-2 v1 | correct | 35358 | 3,6578 | 0,1947 | 40,74 |
| Stage-2 v1 | deletion | 3576 | -4,2632 | 0,1860 | 41,04 |
| Stage-2 v1 | substitution | 7446 | -3,5517 | 0,2206 | 40,97 |
| Joint v1 | correct | 35358 | 3,5237 | 0,2082 | 39,08 |
| Joint v1 | deletion | 3576 | -3,2301 | 0,2109 | 39,43 |
| Joint v1 | substitution | 7446 | -2,5651 | 0,2459 | 39,42 |

| Phone | n | n lỗi | ROC-AUC `7c19bf8` | ROC-AUC Joint v1 | Δμ `7c19bf8` | Δμ Joint v1 |
|---|---:|---:|---:|---:|---:|---:|
| R | 1902 | 684 | 0,9040 | 0,8004 | 6,91 | 4,78 |
| V | 1050 | 387 | 0,8566 | 0,7976 | 5,24 | 4,35 |
| UW | 834 | 72 | 0,8674 | 0,8088 | 5,74 | 4,80 |
| ER | 1212 | 798 | 0,9003 | 0,8453 | 5,65 | 4,29 |
| JH | 282 | 195 | 0,8474 | 0,8027 | 5,53 | 5,63 |
| DH | 1365 | 939 | 0,7953 | 0,7512 | 3,74 | 2,32 |
| Y | 417 | 45 | 0,8724 | 0,8292 | 6,36 | 6,69 |
| IH | 2895 | 564 | 0,7733 | 0,7372 | 3,45 | 3,01 |
| D | 2310 | 966 | 0,8320 | 0,8048 | 4,50 | 3,95 |
| AW | 396 | 36 | 0,9458 | 0,9202 | 8,95 | 8,32 |

- **Logit norm tăng từ ~30 lên ~40** ở Stage-2 v1 và Joint v1: head mới tự tin hơn ở mọi phone.
- **Joint v1 làm hẹp khoảng cách giữa phone đúng và phone sai.** `log_margin` trung bình của substitution từ −3,52 lên −2,57, trong khi của phone đúng còn tăng nhẹ (3,18 → 3,52).
- **ROC-AUC giảm nhiều nhất ở R, V, UW, ER:** bảng thứ hai, Δμ = chênh lệch `log_margin` trung bình giữa phone đúng và phone lỗi.
- **Cách hiểu:** học thêm dữ liệu L2 khác L1 dạy head chấp nhận các biến thể phát âm này, nên margin của lỗi tiếng Việt nhỏ đi dù PER giảm.

## WS4: GMU theo câu và ablation đặc trưng M4

### GMU: đoạn văn và câu (Benchmark B, 11 speaker)

`scripts/multidataset/segment_gmu_sentences.py` cắt mỗi đoạn "Please call Stella…" thành 4 câu.

- **Điểm cắt:** giữa khoảng lặng giữa hai câu theo căn chỉnh từ của M2, làm tròn theo lưới 20 ms. Vị trí các điểm cắt nằm trong `ws4_gmu_sentence/segmentation.json`.
- **Feature:** lớp 18 được trích riêng cho từng câu, rồi ghép lại theo thời gian gốc. Mỗi đoạn mất đúng 3 frame, mỗi điểm cắt một frame.
- **Giữ nguyên:** căn chỉnh M2 và gold. Khác biệt duy nhất giữa hai mức là ngữ cảnh XLS-R nhìn thấy.

| Mức | M3 | PER B (mean ± SD) |
|---|---|---:|
| paragraph | `7c19bf8` | 35,91 ± 0,97 |
| paragraph | joint-full | 33,49 ± 0,83 |
| sentence | `7c19bf8` | 33,70 ± 0,85 |
| sentence | joint-full | 32,34 ± 1,02 |

**OP1** (calibration epadb_only)

| Mức \| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| paragraph \| `7c19bf8` | 12 | global×11 phone×1 | 0,8039 ± 0,0079 | 0,5831 ± 0,0107 | 0,7085 ± 0,0162 | 0,1365 ± 0,0085 | 0,7645 ± 0,0466 | 0,1105 ± 0,0099 | 0,4296 ± 0,0294 |
| paragraph \| joint-full | 3 | global×1 phone×2 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,7444 ± 0,0090 | 0,1326 ± 0,0052 | 0,7136 ± 0,0204 | 0,0961 ± 0,0101 | 0,4277 ± 0,0222 |
| sentence \| `7c19bf8` | 12 | global×11 phone×1 | 0,8157 ± 0,0071 | 0,5955 ± 0,0101 | 0,7208 ± 0,0158 | 0,1276 ± 0,0072 | 0,7752 ± 0,0450 | 0,1055 ± 0,0099 | 0,4215 ± 0,0307 |
| sentence \| joint-full | 3 | global×1 phone×2 | 0,8117 ± 0,0023 | 0,6012 ± 0,0026 | 0,7471 ± 0,0145 | 0,1281 ± 0,0084 | 0,7233 ± 0,0142 | 0,0918 ± 0,0088 | 0,4218 ± 0,0117 |

**OP2** (calibration epadb_only)

| Mức \| M3 | Run | Method | ROC-AUC | PR-AUC | Sel. F1 | AURC | Coverage | FRR | FAR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| paragraph \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8039 ± 0,0079 | 0,5831 ± 0,0107 | 0,7121 ± 0,0284 | 0,1419 ± 0,0487 | 0,7358 ± 0,0832 | 0,0948 ± 0,0265 | 0,4760 ± 0,0613 |
| paragraph \| joint-full | 3 | global×2 phone×1 | 0,8058 ± 0,0036 | 0,5967 ± 0,0056 | 0,6727 ± 0,0253 | 0,1041 ± 0,0092 | 0,7879 ± 0,0270 | 0,0621 ± 0,0148 | 0,5763 ± 0,0652 |
| sentence \| `7c19bf8` | 12 | global×1 iso×10 phone×1 | 0,8157 ± 0,0071 | 0,5955 ± 0,0101 | 0,7191 ± 0,0310 | 0,1328 ± 0,0455 | 0,7473 ± 0,0783 | 0,0910 ± 0,0226 | 0,4734 ± 0,0629 |
| sentence \| joint-full | 3 | global×2 phone×1 | 0,8117 ± 0,0023 | 0,6012 ± 0,0026 | 0,6716 ± 0,0294 | 0,1015 ± 0,0065 | 0,7916 ± 0,0346 | 0,0602 ± 0,0129 | 0,5768 ± 0,0707 |

- 12/12 checkpoint `7c19bf8` đều có PER thấp hơn ở mức câu.
- B chỉ có 11 speaker, nên các chênh lệch AUC ~0,01 chưa được kiểm định thống kê.
- FRR ở OP2 vẫn trên 0,05 ở cả hai mức.

### Ablation đặc trưng M4

`scripts/multidataset/ablate_m4_features.py`:

- **Dữ liệu:** dev EpaDB (10 speaker) được chấm bởi 12 checkpoint `7c19bf8`; Benchmark A không được đọc.
- **Đánh giá:** hồi quy logistic, CV 5 fold chia theo speaker.
- **Ngưỡng OP2:** chọn trên fold train, áp dụng lên fold held-out.
- **Tiêu chí:** PR-AUC tăng, AURC giảm và FRR OP2 ≤ 0,05.

| Đặc trưng | PR-AUC | ROC-AUC | AURC (OP2) | FRR (OP2) | Recall (OP2) | Qua tiêu chí |
|---|---:|---:|---:|---:|---:|---|
| `log_margin` | 0,4593 | 0,7797 | 0,0905 | 0,0502 | 0,2574 | — |
| `peak_log_margin` | 0,4560 | 0,7748 | 0,0955 | 0,0506 | 0,2601 | không |
| `log_margin+entropy` | 0,4564 | 0,7798 | 0,0908 | 0,0507 | 0,2612 | không |
| `log_margin+duration_interaction` | 0,4674 | 0,7815 | 0,0882 | 0,0502 | 0,2640 | không |
| `all` | 0,4553 | 0,7812 | 0,0873 | 0,0515 | 0,2579 | không |

`log_margin+duration_interaction` (thêm log số frame và tích của nó với `log_margin`) cải thiện PR-AUC và AURC, nhưng FRR ngoài mẫu là 0,0502, vượt mức 0,05 một chút; chính `log_margin` cũng ở mức đó. Mức cải thiện nhỏ và nằm sát ngưỡng, nên M4 không đổi.

## WS5: chỉ số slide-parity

`scripts/multidataset/slide_parity.py` chấm lại các run LOSO A đã lưu, với cùng artifact calibration (`epadb_only`) và cùng posterior M3. Forced F1 tính lại khớp với benchmark gốc (0,6480 / 0,5195 cho `7c19bf8`).

- **Final-consonant F1:** forced F1 trên các phụ âm đứng cuối từ, theo chỉ số từ của M2. Trung bình khoảng 741 phone mỗi speaker; TLV có 735.
- **Substitution diagnosis accuracy:** trong các substitution gold mà M4 gắn nhãn substitution, tỷ lệ phone dự đoán trùng phone người nghe ghi nhận (1 − DER).
- **Insertion AUC/F1: không tính được.**
  - `gold.csv` của Benchmark A (bản cố định mà `7c19bf8` dùng) chỉ có các nhãn correct 11.793, substitution 2.488, deletion 1.203, không có dòng insertion nào.
  - Script vẫn tính các chỉ số này khi gold có insertion, nhưng ở đây trả về rỗng.
  - Muốn có, phải dựng lại gold A kèm insertion từ TextGrid L2-ARCTIC. Việc đó làm đổi benchmark, nên không làm trong v2.

| M3 | Nhóm | OP | Forced F1 | Final-consonant F1 | Substitution diagnosis accuracy |
|---|---|---|---:|---:|---:|
| `7c19bf8` | mean | OP1 | 0,6480 | 0,7237 | 0,7425 |
| `7c19bf8` | TLV | OP1 | 0,6963 | 0,8053 | 0,7611 |
| `7c19bf8` | mean | OP2 | 0,5195 | 0,5214 | 0,7522 |
| `7c19bf8` | TLV | OP2 | 0,5652 | 0,5684 | 0,7872 |
| Stage-2-Anchored lr 2e-4, λ 0 | mean | OP1 | 0,6309 | 0,6778 | 0,7777 |
| Stage-2-Anchored lr 2e-4, λ 0 | TLV | OP1 | 0,6876 | 0,7752 | 0,7676 |
| Stage-2-Anchored lr 2e-4, λ 0 | mean | OP2 | 0,5651 | 0,5630 | 0,8039 |
| Stage-2-Anchored lr 2e-4, λ 0 | TLV | OP2 | 0,6277 | 0,6459 | 0,7895 |
| Joint-weighted w_vn 3 | mean | OP1 | 0,6299 | 0,6881 | 0,7643 |
| Joint-weighted w_vn 3 | TLV | OP1 | 0,6960 | 0,7868 | 0,7658 |
| Joint-weighted w_vn 3 | mean | OP2 | 0,5612 | 0,5743 | 0,7781 |
| Joint-weighted w_vn 3 | TLV | OP2 | 0,6695 | 0,6945 | 0,7824 |

## Kiểm tra

- **Speaker leakage** (`leakage.txt`, `scripts/multidataset/audit_leakage.py`):
  - Đọc `verified_split.csv` của từng checkpoint đã train, 177 run.
  - Không speaker train/validation nào là speaker dev M4, speaker test (kể cả `test_buckeye_native`) hay speaker tiếng Việt held-out của fold đó.
  - Không dòng speechocean762 nào vào M3.
  - Trong manifest, không speaker nào có hơn một vai.
  - Tổng vi phạm: 0.
- **Ghim SHA-256** trong `modules/m4/src/asa_m4/evaluation/loso_runner.py`:
  - `STAGE1_NATIVE_CHECKPOINT_SHA256` (3 seed).
  - `V2_STAGE2_ANCHORED_CHECKPOINT_SHA256` và `V2_JOINT_W3_CHECKPOINT_SHA256` (mỗi cái 12 checkpoint).
  - `run_m4_benchmarks.py` khẳng định SHA khi chạy lại hai ứng viên. 24/24 SHA khớp với SHA trong artifact calibration WS3.
- **Profile mặc định:** `CHECKPOINT_SHA256` không đổi.
- **Test và lint** (trên cây làm việc của commit này):
  - pytest M3: 124 passed, 8 skipped, gồm 9 test Buckeye (mapper, adapter, chia speaker).
  - pytest M4: 301 passed.
  - `ruff check .` sạch; `mypy`: 44 file, không lỗi.
- **Bảng:** `report_tables.py --check` khớp mọi dòng bảng cho cả báo cáo v1 và báo cáo này.

## Chưa làm / hạn chế

- **Ablation EpaDB `DX → T`:** chưa chạy (tuỳ chọn).
- **Insertion AUC/F1:** cần gold A có nhãn insertion.
- **Stage-1-Native zero-shot chưa được chấm M4.** PER của nó tốt hơn `7c19bf8`, nên đây là ứng viên đáng thử tiếp, với các tiêu chí promote như trên.
- **Kích thước mẫu nhỏ:** A có 4 speaker, B có 11. Các chênh lệch AUC < 0,01 không nên coi là chắc chắn.
