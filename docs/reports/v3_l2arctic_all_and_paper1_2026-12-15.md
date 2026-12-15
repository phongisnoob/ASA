# v3: L2-ARCTIC suitcase, paper1 robustness, gói gán nhãn paper1 và mô hình `l2arctic_all` (2026-12-15)

Báo cáo này chỉ chứa số tổng hợp. Không có audio, không có metadata theo từng bản thu paper1, và không có mã người nói paper1. Dữ liệu paper1 chỉ dùng cho nghiên cứu và không được chia sẻ lại.

## 1. Suitcase (L2-ARCTIC v5.0): 4 người VN, lời nói tự do

- **Script:** `scripts/multidataset/textgrid_to_archives.py` cắt bài kể thành đoạn tại các khoảng lặng ≥ 0,3 s, rồi cho qua đúng bộ kiểm tra `audit_archives`/`prepare_archives` của M3. Các tham số `require_verified_actual_phones` và `reject_uncertain_labels` vẫn bật.
- **Số đoạn:** cắt được 76 đoạn, 47 đoạn đạt kiểm tra. 29 đoạn bị loại vì có nhãn `*`/`err` hoặc phone ngoài bộ 39.
- **Gold:** 491 phone, trong đó 20,2 % có nhãn lỗi.
- **Cách chấm:** `scripts/multidataset/eval_vn_textgrid_set.py --mode heldout`. Mỗi người chỉ được chấm bằng 3 checkpoint LOSO không train trên người đó. Kết quả trung bình 12 run, OP1 auto:

| Chỉ số | Suitcase | LOSO đọc kịch bản |
|---|---|---|
| PER | 37,2 ± 7,1 | 24,35 |
| ROC-AUC | 0,840 ± 0,053 | 0,900 |
| Selective F1 | 0,703 ± 0,133 | 0,808 |
| Forced F1 | 0,572 | 0,699 |
| FRR | 0,088 | 0,0625 |
| FAR | 0,482 | 0,354 |

Khi chuyển từ đọc kịch bản sang nói tự do, các chỉ số giảm rõ. Mẫu rất nhỏ (HQTV chỉ có 39 phone), nên khoảng dao động giữa các người nói lớn.

## 2. paper1: độ bền của pipeline demo khi chưa có nhãn

- **Phạm vi chạy:** pipeline demo (checkpoint `fold_1/seed_42`, calibration `cal-449d92dca1ff`) trên 284 bản thu đạt QC (`qc_flag` = ok), thuộc 2 task W1-T1 (đọc đoạn văn) và W1-T3 (câu CMU ARCTIC), của 157 người.
- **Căn chỉnh M2:** M2/MFA căn chỉnh được 275/284 bản thu. 9 bản MFA không tạo ra TextGrid. Tính trên cả 1.340 bản thu paper1 thì có 25 bản lỗi như vậy.
- **Phân tích:** cả 275 bản thu đều được phân tích với trạng thái `scored_calibrated`, phạm vi `verified`.
- **Cách đọc bảng:** paper1 không có nhãn phone, nên tỷ lệ "báo lỗi" là cái mô hình nói, không phải độ chính xác. Đối chiếu: tỷ lệ lỗi thật của 4 người VN trong L2-ARCTIC là 23,8 % số phone.

| Nhóm | n | Phần phone được đánh giá | Tỷ lệ báo lỗi, trung vị [p10; p90] | Tỷ lệ uncertain |
|---|---|---|---|---|
| Tất cả | 275 | 0,997 | 0,284 [0,187; 0,391] | 0,256 |
| m4a | 31 | 1,000 | 0,284 [0,192; 0,357] | 0,256 |
| webm | 244 | 0,997 | 0,283 [0,186; 0,399] | 0,257 |
| W1-T1 đoạn văn | 152 | 0,997 | 0,307 | 0,246 |
| W1-T3 câu ARCTIC | 123 | 0,997 | 0,255 | 0,276 |
| Tốc độ: chậm | 91 | 0,997 | 0,317 | 0,339 |
| Tốc độ: trung bình | 94 | 0,997 | 0,284 | 0,240 |
| Tốc độ: nhanh | 90 | 0,997 | 0,261 | 0,231 |

**Nhận xét:**
- Định dạng ghi âm (m4a hay webm) không làm thay đổi phân bố đầu ra.
- Người nói chậm bị báo lỗi nhiều hơn và có nhiều uncertain hơn. Điều này phù hợp với giả thuyết người nói chậm là người kém hơn, nhưng chưa thể kiểm chứng khi chưa có nhãn.
- **Script:** `scripts/multidataset/paper1_robustness.py`. Tập con của paper1 được chốt trước khi chạy.

## 3. Gói gán nhãn paper1 (20 người × 2 task)

- **Chọn người:** `scripts/multidataset/select_paper1_annotation.py`, seed 20261215, chọn 20 trong 127 người đủ điều kiện. Phân bổ: 4 người m4a và 16 người webm, rải theo 3 nhóm tốc độ. Người nói được đặt mã giả P1S01–P1S20.
- **Tạo gói:** `scripts/multidataset/build_paper1_annotation_package.py` tạo ra:
  - 40 file wav 16 kHz;
  - 40 TextGrid khởi đầu, gồm tầng word và phone lấy từ MFA (không có dấu trọng âm);
  - `list.csv` để theo dõi tiến độ, `ingest_list.csv`, và `HUONG_DAN.md` (bản sao của `docs/paper1_annotation_guide.md`).
- **Vị trí:** gói nằm ở `.tmp/paper1_annot/package` (73 MB), không đưa vào repo.
- **Đã kiểm tra:** đưa thẳng 40 TextGrid chưa sửa qua `textgrid_to_archives.py` thì được 803 đoạn đạt kiểm tra. Vậy đường đi từ gán nhãn đến tập test chạy được từ đầu đến cuối.
- **Trạng thái:** đang chờ người gán nhãn. Người thứ hai kiểm tra lại P1S01–P1S04.

## 4. Mô hình M3 `l2arctic_all`: train trên toàn bộ L2-ARCTIC

- **Dữ liệu train:**
  - mọi câu đọc kịch bản đã được gán nhãn thủ công và đạt kiểm tra của cả 24 người, gồm 4 người VN;
  - 344 đoạn suitcase đạt kiểm tra của 22 người (47 đoạn của người VN).
- **Validation:** LXC và YDCK, giống `joint_full`, nên không dùng người VN nào để chọn mô hình.
- **Split:** `scripts/multidataset/make_l2arctic_all_split.py` tạo 2.765 dòng: 2.428 train, 337 validation. Không dùng EpaDB.
- **Huấn luyện:** head CTC tuyến tính trên đặc trưng XLS-R lớp 18 có LayerNorm, config `m3_vietnamese.yaml`, 3 seed.
- **Validation PER:** 21,84 / 21,60 / 22,22.
- **Đóng băng checkpoint:** SHA của các checkpoint được ghi vào `L2ARCTIC_ALL_CHECKPOINT_SHA256`.

**Benchmark ngoài.** Cả hai mô hình có calibration M4 fit trên EpaDB dev (profile `epadb_only`). Số trong bảng là trung bình 3 seed, OP1:

| Tập | Chỉ số | `l2arctic_all` | `joint_full` | 7c19bf8 (cal VN) |
|---|---|---|---|---|
| B GMU (VN) | PER M3 | 34,3 | 33,5 | 35,9 |
| | ROC-AUC | 0,802 | 0,806 | 0,804 |
| | Selective F1 | 0,754 | 0,744 | 0,709 |
| D EpaDB | PER M3 | 26,6 | 19,3 | 32,5 |
| | ROC-AUC | 0,792 | 0,856 | 0,781 |
| | Selective F1 | 0,695 | 0,720 | 0,539 |
| C speechocean762 | ROC-AUC (cutoff 2,0) | 0,746 | 0,744 | 0,737 |
| | Pearson | 0,375 | 0,370 | 0,353 |

**Nhận xét:**
- **GMU và speechocean762:** `l2arctic_all` ngang `joint_full`.
- **EpaDB:** `l2arctic_all` kém hơn `joint_full`. Điều này dự đoán được, vì `joint_full` đã train trên EpaDB train còn `l2arctic_all` thì không. So sánh trên EpaDB vì vậy không công bằng với `l2arctic_all`.
- **Chưa có số cho người VN mới:** 4 người VN của L2-ARCTIC giờ đã nằm trong tập train, nên benchmark A (LOSO) không còn áp dụng được. Tập test VN của mô hình này là 20 người paper1, chỉ chấm được sau khi gán nhãn xong.
- **Lưu ý về calibration:** M4 hiện fit trên EpaDB dev. Không có người VN nào được dùng để fit.

## Tái lập

```
python scripts/multidataset/make_l2arctic_all_split.py .tmp/suitcase_all
python scripts/multidataset/train_m3_multidataset.py l2arctic_all --xlsr ... --out .tmp/multidataset/m3 ...
python scripts/multidataset/run_m4_benchmarks.py <như v2> --cal-profile epadb_only --benchmarks external_l2arctic_all
python scripts/multidataset/paper1_robustness.py PAPER1_DIR .tmp/paper1_eval --checkpoint ... --calibration ... --xlsr-dir ...
```
