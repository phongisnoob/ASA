# Paper 1: đối chiếu protocol GMU (B) giữa báo cáo 11/12 và 15/12

Hai báo cáo cho `7c19bf8` (12 checkpoint LOSO, artifact calibration VN của chính nó) trên B GMU:

| Báo cáo | PER M3 % | ROC-AUC OP1 | Selective F1 OP1 |
|---|---|---|---|
| `m3_m4_v3_encoder_finetune_2026-12-11.md` | 33,70 ± 0,85 | 0,8157 | 0,7208 |
| `v3_l2arctic_all_and_paper1_2026-12-15.md` | 35,9 | 0,804 | 0,709 |

**Nguyên nhân: khác ngữ cảnh âm học, không khác checkpoint hay gold.**

- 11/12 chấm GMU **theo câu** (WS4, `segment_gmu_sentences.py`, cờ `run_m4_benchmarks.py --gmu-cache`): mỗi câu được XLS-R trích đặc trưng riêng rồi ghép lại trên trục thời gian của đoạn văn.
- 15/12 chấm GMU **theo đoạn văn** (cache mặc định `epadb_gmu`, cả bản thu 25–50 s qua XLS-R một lần), vì lệnh tái lập ghi "như v2" mà không có `--gmu-cache`.
- Cùng 12 checkpoint (SHA ghim trong `CHECKPOINT_SHA256`), cùng gold (1.765 correct / 529 sub / 142 del / 66 ins ở cả hai chế độ, `gold_summary.json`), cùng M2.

Kiểm chứng từ output trên máy (`.tmp/multidataset/m4_v2/ws4_gmu/{paragraph,sentence}`, `.tmp/multidataset/m4`, `.tmp/multidataset/m4_v3/epadb_only`):

| Mô hình | Protocol | Run | PER % | ROC-AUC OP1 |
|---|---|---|---|---|
| `7c19bf8` | đoạn văn | 12 | 35,91 ± 0,97 | 0,8039 |
| `7c19bf8` | câu (WS4) | 12 | 33,70 ± 0,85 | 0,8157 |
| v2 `joint_full` | đoạn văn | 3 | 33,49 ± 0,83 | 0,8058 |
| v2 `joint_full` | câu (WS4) | 3 | 32,34 ± 1,02 | 0,8117 |
| `l2arctic_all` | đoạn văn | 3 | 34,32 ± 0,85 | 0,8019 |
| `l2arctic_all` | câu (WS4) | 3 | 31,89 ± 0,67 | 0,8097 |
| v3 Zero-VN proxy (1 seed) | câu (WS4, export CPU) | 1 | 26,48 | 0,8178 |

**Quy ước cho Paper 1:** B GMU luôn chấm **theo câu** (WS4) — khớp cách app chấm từng câu — và ghi rõ protocol trong mọi bảng. Bảng 15/12 vẫn đúng trong nội bộ (cả ba cột cùng protocol đoạn văn), nhưng không dùng để so với các bảng theo câu.

**`l2arctic_all` theo câu (chạy lại 2026-12-16):** `run_m4_benchmarks.py <như v3> --cal-profile epadb_only --benchmarks external_l2arctic_all --external-sets B_gmu --gmu-cache .tmp/multidataset/gmu_sentences/stitched`. Cùng 3 checkpoint (SHA `5ba43bfb…`, `37a893b7…`, `e9f28d44…`, như bản đoạn văn), cùng gold GMU (1.765 / 529 / 142 / 66), 0 lỗi calibration.

| `l2arctic_all`, B GMU | Đoạn văn (15/12) | Câu (WS4) |
|---|---|---|
| PER M3 % (TB ± SD quần thể, 3 seed) | 34,32 ± 0,85 | 31,89 ± 0,67 |
| ROC-AUC | 0,8019 ± 0,0056 | 0,8097 ± 0,0046 |
| OP1 selective F1 / forced F1 | 0,7537 / 0,6214 | 0,7606 / 0,6262 |
| OP1 FRR | 0,1005 | 0,0925 |
| OP2 forced F1 / FRR / coverage | 0,5404 / 0,0550 / 0,7898 | 0,5471 / 0,0546 / 0,8001 |
| OP2 ECE | 0,0320 | 0,0397 |

Theo câu, `l2arctic_all` (31,89%) nằm giữa v2 `joint_full` (32,34%) và Zero-VN (26,67%, WS2, 3 seed), và tốt hơn `7c19bf8` (33,70%). Chiều hướng giống hai mô hình kia: chấm theo câu giảm PER 1,2–2,4 điểm và tăng AUC 0,006–0,012.
