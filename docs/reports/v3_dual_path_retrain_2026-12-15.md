# Train lại Dual-Path và lưu checkpoint bền — 2026-12-15

## Kết luận

Train lại cho kết quả gần như lần đầu. Phần **Dual-Path VN-Adapted** giảm PER trên eval_600 **−4,60 điểm [−5,20; −3,97]** (từ 24,71 xuống 20,10). Lần train đầu (Phase 3, 2026-12-11) giảm −4,68 [−5,28; −4,06]. Ước lượng điểm mới nằm trong khoảng tin cậy cũ, và hai khoảng tin cậy gần như trùng nhau.

Lần này toàn bộ checkpoint ứng viên được lưu bền trên Drive, tại `MyDrive/ASA_V3_Finetune/retrain_2026-12-14/`:

- 87 checkpoint fp16: 15 Zero-VN và 72 VN-Adapted.
- Export, log và `checkpoints_sha256.json` của cả 27 run.
- SHA-256 của 15 checkpoint được chọn nằm trong [selected_checkpoints.json](v3_dual_path_retrain_2026-12-15/selected_checkpoints.json).

## Cách làm

**Train.** Dùng [notebooks/v3_dual_path_retrain_colab.ipynb](../../notebooks/v3_dual_path_retrain_colab.ipynb) trên Colab T4, chế độ `candidates`. Cấu hình y hệt Phase 2:
- Zero-VN: 3 seed (42, 52, 62), split stage1, 15 epoch.
- VN-Adapted: 4 fold × 3 seed × λ ∈ {0,1; 1,0}, 20 epoch. Mỗi run warm-start từ epoch Zero-VN có dev PER thấp nhất.

Cả 27 run đều có `RUN_DONE`.

**Chấm.** Dùng [evaluate_dual_path_retrain.sh](../../scripts/multidataset/evaluate_dual_path_retrain.sh), tức giao thức Phase 3 không thay đổi:
- Mỗi đơn vị chọn checkpoint trên EpaDB dev: lấy ROC-AUC cao nhất trong các ứng viên có PER không quá +0,5 điểm so với PER tốt nhất. Nhiệt độ T cũng được chọn trên EpaDB dev.
- Chấm trên eval_600 và ghép với phần phát hiện của 7c19bf8 (đông cứng) thành Dual-Path.
- CI là bootstrap ghép cặp 95% so với `baseline_7c19bf8__vn_loso`.

Trước khi chạy, script đã được kiểm tra trên các run cũ: nó tái tạo đúng `selection.json` và đúng mọi dòng bảng Dual-Path. Không dùng người nói VN nào cho bất kỳ lựa chọn nào.

## Kết quả (eval_600, 4 người nói VN held-out)

| Cấu hình | PER % mới [CI] | Δ PER mới [CI] | Δ PER lần đầu [CI] |
|---|---|---|---|
| `baseline_7c19bf8__vn_loso` | 24,71 [24,12; 25,31] | — | — |
| `dual_vn_adapted__vn_loso` | 20,10 [19,51; 20,71] | **−4,60 [−5,20; −3,97]** | −4,68 [−5,28; −4,06] |
| `dual_zero_vn__vn_loso` | 20,81 [20,22; 21,44] | −3,90 [−4,50; −3,26] | −3,84 [−4,46; −3,20] |

**Phát hiện lỗi.** Dual-Path giữ nguyên phần phát hiện của 7c19bf8, nên các số phát hiện trùng với baseline:

| ROC-AUC | PR-AUC | Sel. F1 OP1 | Coverage OP1 |
|---|---|---|---|
| 0,8912 | 0,7164 | 0,7973 | 0,7994 |

**Các chỉ số khác của `dual_vn_adapted__vn_loso`:**

| Chỉ số | Mới | Lần đầu |
|---|---|---|
| DA_sub_del OP1 | 0,7200 (Δ +0,0145) | 0,7205 |
| Ins. F1 (ứng viên thô) | 0,2685 | 0,2751 |

Bảng đầy đủ, gồm cả tập con eval_466: [tables.md](v3_dual_path_retrain_2026-12-15/tables.md).

## Khác biệt so với lần đầu

- **Không tất định.** GPU không tất định nên các run không trùng bit với lần đầu.
  - Epoch warm-start Zero-VN là 15 / 13 / 15; lần đầu là 15 / 13 / 14.
  - Checkpoint được chọn khác ở nhiều đơn vị.
  - 12/12 đơn vị VN-Adapted chọn λ = 1,0; lần đầu là 11/12.
- **Mức sai lệch.** Độ lệch giữa hai lần train là 0,08 điểm PER, nhỏ hơn nhiều so với độ rộng CI (khoảng 1,2 điểm).
- **Môi trường chấm.** Venv `.tmp/ci_venvs/m3` bị xóa khỏi máy trong phiên làm việc, nguyên nhân chưa rõ. Venv được dựng lại theo `modules/m3/requirements-ci.txt` với torch 2.11.0 bản CPU.
  - Kết quả lần đầu được tái tạo bằng venv cũ.
  - Kết quả mới được chấm bằng venv dựng lại.

## Lưu ý

- Checkpoint và dữ liệu train (L2-ARCTIC / EpaDB: CC BY-NC 4.0; Buckeye: chỉ dùng nghiên cứu) chỉ nằm trên Drive riêng.
- Không commit checkpoint hay export vào repo.
- Thư mục Drive từng được chia sẻ bằng link để tải về máy. Nên tắt chia sẻ link khi không còn cần.
