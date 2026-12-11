# ASA v3 — Fine-tune toàn bộ encoder và bộ chấm insertion: báo cáo cuối (2026-12-11)

Nhánh `feat/v3-encoder-finetune-and-insertion`. Các commit theo phase: Phase 1 `4d4dd39`, Phase 2 `ed10fbe`, Phase 3 `66ef3d7`, Dual-Path `a1dc2fb`, Phase 4 `cb660ab`; Phase 5 là commit chứa báo cáo này.

Các báo cáo gate chi tiết:
- [Phase 1](m3_m4_v3_phase1_gate_2026-12-11.md)
- [Phase 2A](m3_m4_v3_phase2a_gate_2026-12-11.md)
- [Phase 2B](m3_m4_v3_phase2b_gate_2026-12-11.md)
- [Phase 3 + Dual-Path](m3_m4_v3_phase3_gate_2026-12-11.md)
- [Phase 4](m3_m4_v3_phase4_gate_2026-12-11.md)

Số liệu thô nằm trong [m3_m4_v3_encoder_finetune_2026-12-11/](m3_m4_v3_encoder_finetune_2026-12-11/).

## Kết luận và quyết định promotion

**Quyết định: không promote.** Cấu hình tiếng Việt mặc định vẫn là `7c19bf8` (head CTC trên XLS-R đóng băng, M4 calibrate theo `vn_loso`). Có ba lý do:

1. **Fine-tune toàn bộ encoder cải thiện mạnh nhận dạng âm vị nhưng làm giảm phát hiện lỗi.**
   - PER trên eval_600 giảm 24,71 → 20,03 với VN-Adapted, Δ −4,68 [−5,28; −4,06].
   - ROC-AUC lại giảm 0,891 → 0,834–0,840; Forced F1 OP1 giảm 0,686 → 0,54–0,61.
   - Nguyên nhân đã chẩn đoán ở Phase 3: mô hình fine-tune tự tin vào âm vị *nghe được*. Quy ước gán nhãn L2-ARCTIC tiếng Việt (R, ER, DH…) đánh dấu nhiều trường hợp là lỗi, nhưng mô hình không coi là lỗi, nên log-margin của phone lỗi chỉ quanh −0,4 thay vì −3 đến −4.
2. **Dual-Path tốt hơn nhưng chưa đủ để promote.**
   - Dual-Path giữ nguyên phát hiện của `7c19bf8` và lấy hypothesis của mô hình fine-tune. Kết quả: PER −4,7 điểm, DA_sub+del +0,015 (CI > 0), DA_sub không đổi (CI chứa 0).
   - Đổi lại, nó phải chạy hai encoder, và chưa mục tiêu chính nào đạt (bảng dưới).
3. **Không còn checkpoint được chọn để triển khai.**
   - VM Colab giữ các checkpoint Phase 2 đã bị thu hồi. Trên máy chỉ còn Zero-VN seed 42 epoch 15; checkpoint được chọn của seed này là epoch 12.
   - SHA-256 của mọi checkpoint đã chọn đều được pin, nên nếu train lại sẽ phát hiện ngay checkpoint có khác hay không. Nhưng muốn triển khai Dual-Path thì phải train lại và lưu checkpoint bền (Drive).

**Đề xuất nếu đi tiếp:**
- Giữ `7c19bf8` cho phát hiện lỗi.
- Coi Dual-Path là ứng viên cho chẩn đoán (DA) và PER.
- Bộ chấm insertion theo gap (Phase 4) là phần duy nhất đạt mục tiêu AUC; nó cần thêm một bước xác nhận với cấu hình chọn trước (xem Phase 4).

## Mục tiêu v3 so với kết quả tốt nhất (eval_600_full, LOSO 4 fold)

| Chỉ số | Mục tiêu | `7c19bf8` | Tốt nhất v3 (cấu hình) | Đạt? |
|---|---|---:|---:|---|
| PER | < 17,5% | 24,71 | 20,03 (VN-Adapted / Dual-Path VN-Adapted) | Không |
| ROC-AUC | ≥ 0,900 | 0,891 | 0,891 (Dual-Path, tức `7c19bf8`); fine-tune 0,840 | Không |
| Forced F1 OP1 | ≥ 0,700 | 0,686 | 0,686 (Dual-Path) | Không |
| Selective F1 OP1 (~80% coverage) | ≥ 0,820 | 0,797 | 0,797 (Dual-Path) | Không |
| Final-consonant F1 OP1 | ≥ 0,750 | 0,726 | 0,726 (Dual-Path) | Không |
| DA_sub OP1 | ≥ 0,780 | 0,779 | 0,778 (Dual-Path Zero-VN); trên eval_466: 0,787 | Không (chỉ đạt trên eval_466) |
| Insertion AUC | ≥ 0,850 | 0,678 (mức gap) | 0,871 [0,839; 0,903] (combiner Zero-VN, vn_loso, mức gap) | Đạt theo định nghĩa mức gap |
| Insertion forced F1 | ≥ 0,350 | 0,188 (mức gap) | 0,379 [0,322; 0,435] (ứng viên M4 v1 Dual-Path VN-Adapted, mức gap) | Đạt theo định nghĩa mức gap; mức ứng viên 0,275 |

Hai dòng insertion dùng định nghĩa mức gap của Phase 4. Theo định nghĩa mức ứng viên của Phase 1, insertion AUC của mô hình fine-tune *thấp hơn* `7c19bf8` (0,62 so với 0,74). Ngoài ra, có 12 cấu hình insertion được so sánh, nên con số tốt nhất ở đây lạc quan (rủi ro so sánh nhiều lần).

## Benchmark A — eval_600_full và eval_466_clean

Nguồn: `report_tables.py --edition v3 m3_m4_v3_encoder_finetune_2026-12-11/phase3`; bảng đầy đủ ở `phase3/tables.md`. Mỗi ô là điểm ước lượng [CI 95%]. Δ so với `7c19bf8` (vn_loso) tính bằng paired bootstrap theo câu, phân tầng theo người, B = 1000.

**eval_600_full (OP1):**

| Cấu hình | PER % | ROC-AUC | Forced F1 | Sel. F1 | Coverage | FC F1 | DA_sub | DA_sub+del | Ins. F1 (ứng viên) | Ins. AUC (ứng viên) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8`, vn_loso | 24,71 | 0,8912 | 0,6860 | 0,7973 | 0,7994 | 0,7255 | 0,7790 | 0,7055 | 0,1351 | 0,7362 |
| Zero-VN, vn_loso | 20,87 | 0,8337 | 0,6066 | 0,7720 | 0,7514 | 0,6617 | 0,7656 | 0,7240 | 0,2512 | 0,6287 |
| Zero-VN, epadb_only | 20,87 | 0,8337 | 0,5357 | 0,6989 | 0,7219 | 0,6136 | 0,7406 | 0,7138 | 0,2512 | 0,6287 |
| VN-Adapted, epadb_only | 20,03 | 0,8399 | 0,5421 | 0,7165 | 0,7181 | 0,6214 | 0,7482 | 0,7205 | 0,2751 | 0,6223 |
| Dual-Path Zero-VN | 20,87 | 0,8912 | 0,6860 | 0,7973 | 0,7994 | 0,7255 | 0,7779 | 0,7213 | 0,2512 | 0,6287 |
| Dual-Path VN-Adapted | 20,03 | 0,8912 | 0,6860 | 0,7973 | 0,7994 | 0,7255 | 0,7758 | 0,7205 | 0,2751 | 0,6223 |

Các dòng có CI, dạng `report_tables` (eval_600_full):

| Config | Metric | Value | 95% CI | Δ vs ref | Δ 95% CI |
|---|---|---:|---|---:|---|
| dual_vn_adapted__vn_loso | PER % | 20,03 | [19,43; 20,62] | -4,68 | [-5,28; -4,06] |
| dual_vn_adapted__vn_loso | DA_sub OP1 | 0,7758 | [0,7565; 0,7936] | -0,0033 | [-0,0187; 0,0107] |
| dual_vn_adapted__vn_loso | DA_sub_del OP1 | 0,7205 | [0,7040; 0,7368] | 0,0150 | [0,0041; 0,0263] |
| dual_vn_adapted__vn_loso | Ins. F1 (raw cand.) | 0,2751 | [0,2222; 0,3273] | 0,1399 | [0,0953; 0,1864] |
| dual_vn_adapted__vn_loso | Ins. AUC (raw cand.) | 0,6223 | [0,5521; 0,6883] | -0,1139 | [-0,1847; -0,0399] |
| zero_vn__vn_loso | ROC-AUC | 0,8337 | [0,8263; 0,8409] | -0,0575 | [-0,0635; -0,0516] |
| zero_vn__vn_loso | Forced F1 OP1 | 0,6066 | [0,5926; 0,6205] | -0,0794 | [-0,0917; -0,0653] |
| vn_adapted__epadb_only | ROC-AUC | 0,8399 | [0,8325; 0,8470] | -0,0513 | [-0,0571; -0,0457] |

**eval_466_clean (OP1):**

| Cấu hình | PER % | ROC-AUC | Forced F1 | Sel. F1 | FC F1 | DA_sub | DA_sub+del |
|---|---:|---:|---:|---:|---:|---:|---:|
| `7c19bf8`, vn_loso | 24,27 | 0,9013 | 0,6987 | 0,8089 | 0,7238 | 0,7762 | 0,7040 |
| Zero-VN, vn_loso | 20,28 | 0,8396 | 0,6186 | 0,7781 | 0,6623 | 0,7715 | 0,7228 |
| VN-Adapted, epadb_only | 19,47 | 0,8460 | 0,5543 | 0,7243 | 0,6276 | 0,7534 | 0,7200 |
| Dual-Path Zero-VN | 20,28 | 0,9013 | 0,6987 | 0,8089 | 0,7238 | 0,7869 | 0,7236 |
| Dual-Path VN-Adapted | 19,47 | 0,9013 | 0,6987 | 0,8089 | 0,7238 | 0,7850 | 0,7221 |

Trên eval_466_clean, `7c19bf8` (cũng là phần phát hiện của Dual-Path) đạt ROC-AUC 0,9013. Đây là trường hợp duy nhất chạm mục tiêu 0,900, và nó không do fine-tune mang lại.

## Benchmark B, C, D và Buckeye (ngoài miền)

Nguồn: `score_external_v3.py` và `summarize_phase5.py`, kết quả ở `phase5/tables.md`. Mọi giá trị là OP1, dạng mean ± SD qua các run. M4 của các mô hình v3 được calibrate trên EpaDB dev (`epadb_only`).

So sánh với hai mốc của v1/v2:
- `7c19bf8`: 12 head LOSO, artifact fit trên người VN dev; B tính theo câu (WS4).
- v2 joint-full: calibrate `epadb_only`.

Với các chỉ số không phụ thuộc ngưỡng (ROC-AUC, PR-AUC, PER, PCC), khác biệt về cách calibrate không ảnh hưởng.

**Lưu ý về proxy:** B, C và Buckeye của v3 chỉ có **một checkpoint proxy**: Zero-VN seed 42 epoch 15, chạy suy luận trên CPU.
- Lý do: VM Colab đã bị thu hồi.
- Kiểm tra độ khớp với bản export GPU fp16 của Colab trên 20 câu EpaDB dev: argmax trùng ≥ 98,3% số frame, chênh xác suất lớn nhất 0,127.
- T = 2,0, fit trên EpaDB dev theo đúng quy tắc của Phase 3.
- Trên D, proxy cho kết quả gần như bằng 3 checkpoint được chọn (ROC-AUC 0,8667 so với 0,8675 ± 0,0005). Proxy vì vậy là ước lượng hợp lý cho Zero-VN, nhưng chỉ có 1 seed và không có CI.
- VN-Adapted không có số liệu B/C/Buckeye.

| Benchmark | Model | ROC-AUC | PR-AUC | Forced F1 | Sel. F1 | Coverage |
|---|---|---:|---:|---:|---:|---:|
| B GMU (11 người, theo câu) | `7c19bf8` (12) | 0,8157 ± 0,0071 | 0,5955 | 0,6230 | 0,7208 | 0,7752 |
| | v2 joint-full (3) | 0,8058 ± 0,0036 | 0,5967 | 0,6269 | 0,7444 | 0,7136 |
| | v3 Zero-VN proxy (1) | 0,8178 | 0,5786 | 0,5560 | 0,7095 | 0,7126 |
| C so762 test @2.0 | `7c19bf8` (12) | 0,7369 ± 0,0057 | 0,3648 | 0,4466 | 0,5140 | 0,7313 |
| | v2 joint-full (3) | 0,7444 ± 0,0023 | 0,3755 | 0,4601 | 0,5425 | 0,6870 |
| | v3 Zero-VN proxy (1) | **0,7603** | **0,3928** | 0,4479 | **0,5545** | 0,6753 |
| C so762 test @1.5 | `7c19bf8` (12) | 0,8306 ± 0,0016 | 0,2401 | 0,3313 | 0,3511 | 0,7313 |
| | v2 joint-full (3) | 0,8428 ± 0,0002 | 0,2614 | 0,3442 | 0,3690 | 0,6870 |
| | v3 Zero-VN proxy (1) | **0,8477** | **0,2686** | **0,3689** | **0,4013** | 0,6753 |
| D EpaDB test (10 người) | `7c19bf8` (12) | 0,7805 ± 0,0112 | 0,4257 | 0,4448 | 0,5387 | 0,7699 |
| | v2 joint-full (3) | 0,8558 ± 0,0033 | 0,5423 | 0,5628 | 0,7200 | 0,7785 |
| | v3 Zero-VN (3) | **0,8675 ± 0,0005** | **0,5689** | 0,5796 | 0,7682 | 0,7336 |
| | v3 VN-Adapted (12) | 0,8661 ± 0,0009 | 0,5627 | **0,5875** | **0,7739** | 0,7454 |

| Model | PER B % | PER D % | PER Buckeye % | PCC C (tất cả / người lớn / trẻ em) |
|---|---:|---:|---:|---|
| `7c19bf8` (12) | 33,70 ± 0,85 | 32,53 ± 1,26 | — | 0,353 / 0,365 / 0,328 |
| v2 Stage-1-Native (3) | — | — | 25,18 ± 0,31 | — |
| v3 Zero-VN (3) | — | 15,10 ± 0,05 | — | — |
| v3 VN-Adapted (12) | — | 15,25 ± 0,15 | — | — |
| v3 Zero-VN proxy (1) | **26,48** | **15,05** | **20,15** | **0,385 / 0,400 / 0,357** |

Hàng "v2 Stage-1-Native" lấy từ `m3_m4_multidataset_v2_buckeye_2026-12-10/m3/eval_buckeye_native.json`, theo cùng 402 câu và 4 người.

**Nhận xét ngoài miền:**
- Fine-tune toàn bộ encoder giúp rõ ở mọi benchmark *ngoài tiếng Việt*:
  - EpaDB (D): ROC-AUC 0,868 so với 0,781 của `7c19bf8`, PER 15,1 so với 32,5.
  - speechocean762 (C): ROC-AUC +0,02, PCC +0,03.
  - Buckeye: PER 20,2 so với 25,2 của v2 Stage-1-Native.
- Trên GMU tiếng Việt (B): ROC-AUC ngang `7c19bf8` (0,818 so với 0,816) và PER tốt hơn nhiều (26,5 so với 33,7), nhưng forced F1 thấp hơn.
- Điều này khớp với chẩn đoán ở Phase 3: hạn chế nằm ở quy ước nhãn L2-ARCTIC VN, không phải ở chất lượng âm học.
- **Cảnh báo:** v3 Zero-VN được train trên các người EpaDB *train* (cùng miền với D, nhưng khác người; leakage audit = 0). v2 joint-full cũng vậy. D vì thế không thuần "ngoài miền" đối với hai mô hình này.

## Kiểm tra tự động

| Mục | Kết quả |
|---|---|
| Pin revision và SHA | `loso_runner.py` có thêm `V3_ESPEAK_REVISION`, `V3_ESPEAK_WEIGHTS_SHA256`, `V3_ZERO_VN_CHECKPOINT_SHA256` (3), `V3_VN_ADAPTED_CHECKPOINT_SHA256` (12) và `V3_ZERO_VN_PROXY_CHECKPOINT_SHA256`. `score_external_v3.py` assert từng checkpoint đúng với pin. `docs/model.md` có thêm mục v3. |
| Leakage (`audit_leakage.py` trên 28 split v3, `phase5/leakage.txt`) | **0 vi phạm.** SHA của từng split khớp `split_sha256` trong provenance của run. Zero-VN có 0 dòng tiếng Việt và 0 dòng chưa xác minh; không run nào có speechocean762. |
| pytest M4 | 312 passed (gồm 5 test temperature scaling và 5 test insertion scorer) |
| pytest M3 | 133 passed, 8 skipped (gồm 9 test raw-audio training / LLRD / L2-SP) |
| `ruff check .` | All checks passed |
| mypy | `asa_m4` (53 file) sạch; 9 script v3 sạch; `asa_m3/raw_training.py` sạch. Gói `asa_m3` còn 98 lỗi có sẵn từ trước, trong các file v3 không sửa (`dataset.py`, `evaluation.py`, `metrics.py`…), chạy bằng `.venv-m2` vốn không có torch. |
| `report_tables.py --check` | Phase 1 v3: 124/124. Phase 3 `tables.md`: 428/428. Báo cáo v2: 210/210. |
| `ruff format --check` | 7 file M4 có sẵn từ trước chưa format (`m3_adapter.py`, `calibrator.py`, `cli.py`, `evaluator.py` và 3 file test). Tôi không sửa vì nằm ngoài phạm vi. |

## Provenance và tài nguyên tính toán

- **GPU:** Colab Tesla T4 15 GB, torch 2.14.1+cu130, transformers 4.57.6.
  - Thời gian wall của các run v3 (train + export) cộng lại khoảng 5,7 giờ T4.
  - Zero-VN mất khoảng 47–52 phút mỗi seed (15 epoch); mỗi run VN-Adapted khoảng 5–6 phút.
- **Pretrained:** `facebook/wav2vec2-xlsr-53-espeak-cv-ft@2c733782…` (SHA của weights được assert khi tải). Run ablation `xlsr_seed_42` dùng `facebook/wav2vec2-xls-r-300m@1a640f32…`.
- **Export proxy:** CPU float32, torch 2.11.0+cpu, `phase5/proxy_local_export.json`. Mất 68 giây cho GMU, 30 phút cho speechocean762 test và 6,5 phút cho Buckeye test.
- **Checkpoint:** chỉ còn `espeak_seed_42/epoch_15.pt`, ở `.tmp/v3_finetune/` (git ignore, không commit). Các log-prob đã export của mọi checkpoint được chọn vẫn còn đủ trong `.tmp/v3_finetune/runs/*/export/`, nên mọi số liệu A và D có thể tính lại mà không cần GPU.
- **Dữ liệu và giấy phép:**
  - Không có audio, checkpoint, posterior hay cache nào được commit.
  - Buckeye chỉ được đọc, không phân phối lại; thư mục nguồn không bị sửa.
  - Không train M3 trên speechocean762; `require_verified_actual_phones` và `reject_uncertain_labels` giữ nguyên.
  - Không có ngưỡng hay hyperparameter nào được chọn trên người test.

## Hạn chế

- **B/C/Buckeye cho mô hình fine-tune chỉ có 1 checkpoint proxy**, không phải epoch được chọn và không có CI. VN-Adapted không có số liệu ngoài miền.
- **Mục tiêu PER < 17,5% không đạt.** Mức tốt nhất là 19,47 trên eval_466 và 20,03 trên eval_600. Các run XLS-R init và VN-Adapted với λ cố định đều không vượt qua.
- **Insertion:** mục tiêu chỉ đạt theo định nghĩa mức gap (Phase 4), và cấu hình tốt nhất được chọn sau khi nhìn kết quả test.
- **Chi phí Dual-Path:** cần hai encoder lúc suy luận; độ trễ chưa được đo.

## Tệp của Phase 5

- `scripts/multidataset/export_finetuned_local.py` (mới): export log-prob trên CPU, GMU theo câu ghép lại, kèm kiểm tra so với bản export Colab.
- `scripts/multidataset/score_external_v3.py` (mới): chấm B/C/D/Buckeye với calibrate `epadb_only` và assert SHA đã pin.
- `scripts/multidataset/summarize_phase5.py` (mới): tạo `phase5/tables.md`.
- `scripts/multidataset/score_finetuned_m4.py`: đọc thời điểm bắt đầu của từng frame (`<sid>__start`) cho các tập ghép theo câu.
- `modules/m4/src/asa_m4/evaluation/loso_runner.py`, `docs/model.md`: pin v3.
- `docs/reports/m3_m4_v3_encoder_finetune_2026-12-11/phase5/`: `external_metrics.csv`, `external_summary.json`, `tables.md`, `leakage.txt`, `proxy_local_export.json`.
