# Hiệu chỉnh quyết định

## 1. Vì sao bắt buộc phải hiệu chỉnh?

Các con số như "hậu nghiệm > 0,7 là đúng" hay "< 0,5 là sai" **không có cơ sở khoa học phổ quát**: thang hậu nghiệm phụ thuộc mô hình M3, ngôn ngữ mẹ đẻ
của người học, từng phone, độ dài đoạn, và hiện tượng "nhọn" của CTC. Vì vậy M4 **không có ngưỡng cứng trong mã**
(có test quét mã nguồn để chắc chắn không ai thêm vào). Ngưỡng chỉ tồn tại *bên trong artifact hiệu chỉnh* được học từ dữ liệu dev có nhãn người.

Bốn khái niệm luôn tách biệt:

| Khái niệm | Ví dụ trường | Là xác suất phát âm đúng? |
|---|---|---|
| Hậu nghiệm âm học | `target_posterior_mean` | **Không** |
| Điểm GOP-like thô | `log_margin`, `peak_log_margin` | **Không** |
| Điểm bộ phân loại / chuỗi | `error_candidate`, `sequence_op` | **Không** |
| Độ tin cậy quyết định đã hiệu chỉnh | `calibrated_confidence` | Chỉ khi dùng Platt/isotonic, và chỉ trong phân phối của tập dev |

## 2. Hành vi mặc định (không có artifact)

`analysis_status = scored_uncalibrated`; mọi phone được đánh giá có `decision = uncertain` (mã `not_calibrated`), `calibrated_confidence = null`.
M4 vẫn xuất điểm thô, đối thủ tốt nhất và `error_candidate`. Đây là hành vi mặc định và được `validate_output()` ép buộc.

## 3. Quy trình hiệu chỉnh

```bash
# 1) chia theo NGƯỜI NÓI, không chia ngẫu nhiên theo câu
asa-m4 make-split --speakers-csv speakers.csv --output split.csv --fractions 0.6,0.2,0.2 --seed 1
# 2) chuyển chú thích người sang CSV nhãn vàng (có cột split)  → data/annotations/all.csv
# 3) chạy M4 ở chế độ thô cho mọi mẫu
asa-m4 analyze-dir --m2-dir m2/json --m3-dir m3 --output-dir outputs/pred_raw --phone-to-id m2/configs/phone_to_id.json
# 4) hiệu chỉnh CHỈ trên dev (đọc hàng split=dev)
asa-m4 calibrate --predictions outputs/pred_raw --annotations data/annotations/all.csv \
    --calibration-config configs/calibration.yaml --forbidden-speakers test_speakers.txt \
    --output outputs/calibration.json
# 5) chạy lại có hiệu chỉnh, rồi đánh giá trên test
asa-m4 analyze-dir ... --calibration outputs/calibration.json
asa-m4 evaluate --predictions outputs/pred_cal --gold data/annotations/all.csv --calibration outputs/calibration.json --output outputs/eval
```

Điều kiện từ chối (`CalibrationError`): ít hơn `min_total_instances` phone có nhãn; ít hơn `min_class_instances` mẫu mỗi lớp (đúng / sai);
điểm không đổi; `method: auto` mà dev có < 2 người nói (không thể CV theo người nói); điểm không có thông tin theo đúng hướng (Platt: độ dốc không âm). Với phương pháp chọn tay, CV theo người nói vẫn được chạy khi dev có ≥ 2 người nói, nếu không thì `cross_validation` là `null`.

## 4. Phương pháp

Hướng điểm: **cao = ủng hộ target**. Mục tiêu (`objective`) gồm F1 của lớp *lỗi*, Youden hoặc
`recall_at_frr` (tối đa recall lỗi trong khi FRR trên dữ liệu dev không vượt `max_frr`).

| `method` | Mô hình | Có xác suất? |
|---|---|---|
| `global_threshold` | lỗi nếu `score < t`; `t` đặt ở giữa hai điểm dev quan sát được, hòa chọn ngưỡng cao nhất (gắn cờ ít hơn) | không |
| `phone_specific_threshold` | ngưỡng riêng cho phone có ≥ `min_phone_instances` mẫu và ≥ `min_phone_class_instances` mỗi lớp; **phone hiếm dùng ngưỡng toàn cục** | không |
| `platt` | `p_lỗi = σ(a·score + b)` (hồi quy logistic Newton, chuẩn hóa điểm, phạt L2 nhẹ) + ngưỡng trên `p_lỗi` | có |
| `isotonic` | `p_lỗi` đơn điệu không tham số (PAV) + ngưỡng; chỉ xét khi n ≥ `min_isotonic_instances` | có |
| `auto` | cross-validation **theo người nói**; chọn phương pháp *đơn giản nhất* có F1 CV trong `cv_selection_tolerance` so với tốt nhất | tùy |

`auto` tránh quá khớp: phương pháp phức tạp hơn phải *thắng rõ rệt* mới được chọn (thứ tự đơn giản → phức tạp: global → platt → isotonic → phone-specific).
Dải không chắc `uncertain_band_width` (mặc định 0) là chính sách của người dùng chứ không phải hằng số khoa học: điểm trong `[t − w, t + w)` ⇒ `uncertain`.

`feature` (đặc trưng điểm): `log_margin` (mặc định), `peak_log_margin`, hoặc `target_mean_log_posterior`.

`tune_uncertain_band` bật chọn độ rộng dải `uncertain` từ dự đoán out-of-fold được nhóm theo người nói;
`min_selective_coverage` đặt sàn coverage. Hai cài đặt này tắt trong cấu hình mặc định. Runner LOSO dùng
`cv_folds=3`, coverage sàn 80% và chọn band trong vòng CV nội bộ, chỉ với ba speaker dev của mỗi fold.

### Hai điểm vận hành của giao thức LOSO

* **OP1:** tối đa F1 lỗi trong CV nhóm theo speaker.
* **OP2:** tối đa recall lỗi với **dev FRR ≤ 5%**. Theo định nghĩa M4, FRR = FP/(FP+TN), tức tỷ lệ
  đúng bị gắn cờ sai; vì thế đây là ràng buộc giảm báo lỗi oan. Đề bài ban đầu gọi nhầm chỉ số này là FAR;
  FAR trong M4 là FN/(TP+FN), tức lỗi bị bỏ sót. Ràng buộc chỉ áp dụng trên dev, không đảm bảo FRR trên test.
* Nếu không có ngưỡng nào gắn cờ được ít nhất một lỗi mà vẫn giữ dev FRR ≤ `max_frr`, `recall_at_frr` báo
  `CalibrationError` thay vì trả về ngưỡng "không gắn cờ gì" (recall 0 luôn thỏa mọi giới hạn FRR nên trước
  đây trông như một điểm vận hành hợp lệ). `phone_specific_threshold` khi đó dùng ngưỡng toàn cục cho phone ấy;
  nếu chính ngưỡng toàn cục không khả thi, phương pháp bị đánh dấu không dùng được trong CV hoặc việc khớp thất bại.

Kết quả thực nghiệm 4-fold nằm trong [`m4_loso_protocol_2026-12-08.md`](../../../docs/reports/m4_loso_protocol_2026-12-08.md).

## 5. Nội dung artifact

Phương pháp đã chọn, ngưỡng/tham số, **băm tệp chú thích dev**, **danh sách người nói dev**, cột/giá trị `split` đã lọc, vân tay kho phone, phiên bản hiệu chỉnh
(`cal-<băm>`), ngày tạo, cấu hình hiệu chỉnh, số đếm lớp và theo phone, chỉ số:
`in_sample` (**lạc quan, không được báo cáo như hiệu năng test**) và `cross_validation` (theo người nói, chỉ trên dev).
Lưu ý: `phone_counts` cho thấy phone nào quá ít dữ liệu.
Artifact sai cấu trúc bị từ chối khi nạp; quy tắc ở [data_contract.md](data_contract.md), mục 5.1.

### Phạm vi M3 của artifact (`scope`)

Artifact do `evaluate-loso` tạo ghi trong `development_data` checkpoint M3 đã sinh điểm dev:
`m3_checkpoint_sha256`, `outer_fold_speaker`, `outer_seed`, `m3_hidden_state_layer`, `m3_encoder_revision`.
Điểm của một checkpoint khác có thang khác, nên khi `analyze` nạp artifact có ghi phạm vi, M4 so từng trường với
`model_provenance` trong metadata M3 (`checkpoint_sha256`, `held_out_speaker`, `checkpoint_seed`,
`hidden_state_layer`, `resolved_model_revision`, và `temperature` ở mục dưới):

* khớp ⇒ áp dụng, `calibration.scope.verified = true`, `status = verified`;
* speaker của mẫu nằm trong `development_data.speaker_ids` ⇒ `status = verified_in_sample_speaker` và cờ chất
  lượng `calibration_speaker_in_development_set` (kết quả in-sample);
* khác bất kỳ trường nào, hoặc M3 thiếu `model_provenance` ⇒ `CalibrationScopeError` (CLI thoát mã 2), không ghi đầu ra;
* `asa-m4 calibrate` lấy scope từ `provenance.m3_model_provenance` của các prediction: tất cả phải cùng một checkpoint/seed/layer/revision/temperature M3, nếu lẫn thì từ chối.
* artifact không ghi checkpoint (prediction cũ không có `m3_model_provenance`) ⇒ vẫn áp dụng, `verified = false`, `status = unscoped`.

**Temperature (`m3_temperature`).** M3 xuất `softmax(logits / T)`; T khác nhau cho thang điểm khác nhau dù cùng checkpoint.
M3 chỉ ghi `model_provenance.temperature` khi T ≠ 1, nên thiếu trường này nghĩa là T = 1.

| Artifact ghi `m3_temperature` | T của đầu vào M3 | Kết quả |
|---|---|---|
| có, bằng T | bất kỳ | áp dụng, `verified = true` |
| có, khác T | bất kỳ | `CalibrationScopeError` |
| không (artifact cũ, hoặc do `evaluate-loso` tạo) | 1 | áp dụng như trước, `scope.m3_temperature = null` |
| không | ≠ 1 | `CalibrationScopeError`: khớp lại trên prediction ở đúng T đó |

* `asa-m4 calibrate` ghi `m3_temperature` cho artifact có scope, kể cả khi bằng 1.
* `evaluate-loso` từ chối đầu vào có T ≠ 1, nên artifact của nó không cần ghi trường này.
* Giá trị không phải số hữu hạn > 0 bị từ chối, không bị coi là 1: phía artifact khi nạp (`null` nghĩa là không ghi),
  phía M3 khi so với artifact có scope.
* Giới hạn: artifact cũ khớp ở T ≠ 1 mà không ghi T (do `calibrate`, hoặc do `score-npz` của
  `scripts/multidataset/eval_l2arctic_6spk.py` trước khi sửa) không để lại dấu vết. M4 không phát hiện được trường hợp này
  khi đầu vào có T = 1; hãy khớp lại các artifact đó.
* `calibration_version` là băm của cả `development_data`, nên chạy lại `calibrate` trên cùng prediction cho mã mới dù mô hình
  giống hệt. Artifact đã lưu giữ nguyên mã. Artifact `unscoped` không được so trường nào, kể cả T.

`asa-m4 inspect-calibration --calibration <file>` kiểm tra artifact (kind, schema, kho phone) và in phạm vi này ra JSON;
m4-api dùng cùng bộ nạp này cho `/health`. `scripts/demo_cli.py` chạy lệnh này trước M2 và M3: artifact sai thì dừng
ngay, không tự chuyển sang chế độ chưa hiệu chuẩn.

## 6. Chống rò rỉ

* `calibrate` chỉ đọc hàng `split = dev` (nếu CSV có cột `split`); nếu không còn hàng nào ⇒ lỗi. Hàng test không bao giờ tới được bộ hiệu chỉnh.
* `--forbidden-speakers` (ví dụ danh sách người nói test) ⇒ `SpeakerLeakageError` nếu giao với người nói dev.
* `evaluate --calibration` so danh sách người nói dev trong artifact với người nói trong nhãn vàng ⇒ `SpeakerLeakageError` nếu giao nhau.
* `evaluate` **không bao giờ** khớp tham số nào.

## 7. Không làm trong phiên bản này

* Hiệu chỉnh quyết định *chèn* (cần nhãn chèn + gióng theo thời gian); chèn luôn là `uncertain`.
* Hiệu chỉnh riêng theo nhóm L1 (có thể thêm khi đủ dữ liệu theo nhóm).
* Hiệu chỉnh độ tin cậy của *kiểu lỗi* (chẩn đoán) – `calibrated_confidence` chỉ bao phủ phán quyết đúng/sai.
