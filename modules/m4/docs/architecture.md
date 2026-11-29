# Kiến trúc M4

## 1. Nguyên tắc thiết kế

1. **Giữ nguyên ranh giới M2 / M3 / M4.** M2 = phát âm kỳ vọng + thời gian tham chiếu; M3 = bằng chứng âm học; M4 = so sánh, phát hiện, chẩn đoán.
2. **M4 là module nhẹ, chạy CPU.** Không nạp XLS-R, không tải mô hình, PyTorch không bắt buộc; lõi chỉ dùng NumPy + PyYAML.
3. **Không sửa M2.** Mọi đầu ra là file JSON mới.
4. **Khoa học trước, "ấn tượng" sau.** Không có ngưỡng cố định; không có hiệu chỉnh ⇒ chế độ chấm điểm thô.
5. **Tách bạch** xác thực đầu vào – suy luận – hiệu chỉnh – đánh giá (các lệnh CLI riêng).
6. **Mọi giả định số nằm trong cấu hình YAML**, không chôn trong mã.

## 2. Luồng dữ liệu

```
M2 JSON ──► m2_adapter ──► M2Record ──┐
                                      ├─► input_validator (cùng sample/speaker/audio?)
M3 JSON+NPZ ► m3_adapter ► M3Evidence ┘     inventory_validator (id phone khớp M2?)
              │ posterior_processor           alignment_validator (M2 có dùng được không?)
              │ (logits/prob/logprob→prob)
              ▼
        frame_mapper ──► segment_scorer ──► phone_scorer        (bằng chứng âm học từng phone)
              │
   decoded sequence (M3, hoặc greedy-CTC từ hậu nghiệm M3)
              ▼
        sequence_aligner ──► substitution / deletion / insertion detectors   (ứng viên lỗi)
              ▼
        error_classifier (+ CalibrationArtifact tùy chọn) ──► quyết định từng phone
              ▼
        word_aggregator ──► pipeline ──► json_exporter / summary
```

## 3. Các gói con (`src/asa_m4/`)

| Gói / file | Trách nhiệm |
|---|---|
| `config.py` | Nạp YAML, từ chối khóa lạ, kiểm tra giá trị, băm cấu hình. |
| `inventory.py` | Kho phone ↔ ID (CMU39 + CTC blank), tách dấu nhấn (`IH1` → `IH`,1). |
| `schemas/` | `m2_input` (dataclass M2), `m3_input` (hợp đồng M3 + dataclass), `m4_output` (hằng số, mã lý do, bộ kiểm tra đầu ra), `calibration` (artifact + luật quyết định). |
| `adapters/` | `m2_adapter`, `m3_adapter`: đọc file → dataclass, xác thực cấu trúc. |
| `validation/` | Khớp bản ghi (sample/speaker/audio hash), khớp kho phone với **mọi** `phone_id` M2 ghi (`canonical_phones` + `aligned_phone_id`; bốn mức xác minh), chất lượng và tính nhất quán căn chỉnh M2, và `m2_audit` (kiểm toán gói M2 thật cho lệnh `audit-m2`). |
| `acoustic/` | `posterior_processor` (softmax đúng một lần), `frame_mapper`, `segment_scorer` (GOP-like), `ctc_decoder`. |
| `detection/` | `phone_scorer`, và ba bộ phát hiện *ứng viên* thay thế/xóa/chèn. |
| `diagnosis/` | `sequence_aligner` (quy hoạch động), `error_classifier`, `word_aggregator`. |
| `calibration/` | `threshold_optimizer`, `calibrator` (global/phone/Platt/isotonic/auto). |
| `evaluation/` | `gold` (hợp đồng nhãn vàng), `splits`, `metrics`, `confusion_matrix`, `evaluator`, `sensitivity`. |
| `reporting/` | `json_exporter` (xác định, không NaN), `summary` (báo cáo văn bản). |
| `pipeline.py` | Ghép các bước cho một mẫu. |
| `hashing.py` | Chuẩn hóa/kiểm tra SHA-256 dùng chung cho adapter M2/M3. |
| `cli.py` | `asa-m4 validate | audit-m2 | analyze | analyze-dir | calibrate | evaluate | sensitivity | make-split`. |

Cấu trúc này bám sát bố cục đề xuất trong đề bài, có thêm `inventory.py`, `ctc_decoder.py`, `gold.py`, `splits.py`, `sensitivity.py` vì chúng là
trách nhiệm riêng biệt thật sự (không thêm lớp trừu tượng chỉ để tăng số file).

## 4. Ranh giới tin cậy dữ liệu

* **Tin được (đã xác thực):** ma trận hậu nghiệm M3 sau khi qua `posterior_processor`; thời gian khung sau `build_frame_timing`.
* **Chỉ tin có điều kiện:** mốc thời gian phone của M2 (xấp xỉ); `canonical_target_phone` (mục tiêu, không phải phát âm thực).
* **Không bao giờ dùng làm bằng chứng:** `aligned_label`, `aligned_base_phone`, `realized_phone` của M2.

## 5. Chế độ chạy

| Chế độ | Điều kiện | Kết quả |
|---|---|---|
| Chấm điểm thô | không có artifact hiệu chỉnh (mặc định) | `scored_uncalibrated`; quyết định `uncertain`; vẫn có điểm thô + ứng viên lỗi |
| Đã hiệu chỉnh | có artifact từ `asa-m4 calibrate` | `scored_calibrated`; quyết định `correct` / lỗi / `uncertain` |
| Căn chỉnh M2 không dùng được | trạng thái không nằm trong danh sách chấp nhận, cờ lỗi, không có phone … | `insufficient_alignment_quality` (hoặc dừng nếu `on_unusable: abort`) |
