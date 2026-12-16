# Paper 1 — Tầng 2: đóng các lỗ hổng thực nghiệm (2026-12-15)

Mọi số dưới đây được chạy thật trên máy local (CPU + RTX 3050) hoặc Colab T4 (ghi rõ), trừ chỗ ghi rõ là **chưa chạy**.

Quy ước ô số liệu: trung bình qua 3 seed (42/52/62) [CI 95% bootstrap B = 1000] ±SD giữa các seed. Bootstrap là paired: các hệ dùng chung một lượt rút mẫu.
- `stratified`: lấy lại câu trong từng người nói.
- `cluster`: lấy lại người nói.

Forced = coi `uncertain` là chấp nhận. Selective = chỉ tính các âm vị được quyết định. PER bỏ `sil`/`sp`.

Thư mục này chỉ chứa số tổng hợp, không có dữ liệu thô paper1 hay đường dẫn cá nhân. Đã kiểm tra bằng `scripts/audit_publication.py`: 0 finding.

## WS1 — Benchmark chuẩn L2-ARCTIC 6 người nói (`ws1_l2arctic_6spk/`)

**Split** `data/splits/l2arctic_6spk_standard.json`:

| Vai trò | Người nói |
|---|---|
| test | NJS, TLV, TNI, TXHC, YKWK, ZHAA |
| M3 train | ABA, ASI, BWC, ERMS, HJK, HQTV, MBMPS, SVBI, THV, YBAA |
| M3 validation | LXC, YDCK |
| M4 calibration | EBVS, HKK, NCC, PNV, RRBI, SKA |

`audit_leakage.py --split-json` xác nhận các vai trò không chồng người nói; test tự động trong `scripts/tests/test_paper1_tier2.py`.

**Rò rỉ phát hiện được:**
- Zero-VN, VN-Adapted, joint, joint_full và l2arctic_all đều đã train trên 5 người nói test không phải VN. Không checkpoint nào trong số đó được báo cáo trên benchmark này; `eval_l2arctic_6spk.py` từ chối chúng.
- Trong các checkpoint hiện có, chỉ 7c19bf8 fold 4 (train trên HQTV, PNV, THV) là sạch.

**Tập test:** 667 câu đã kiểm chứng có sẵn local; 662 câu có alignment M2. Bản chuẩn 900 câu cần chạy lại M2 từ corpus gốc.

| Hệ (662 câu) | OP | PER % | ROC-AUC | Forced F1 | Forced FRR | Sel. F1 | Coverage |
|---|---|---|---|---|---|---|---|
| 7c19bf8 fold 4 (chỉ train VN) | OP1 | 26.73 [26.15; 27.32] | 0.840 [0.831; 0.848] | 0.502 | 0.063 | 0.636 | 0.696 |
| 7c19bf8 fold 4 (chỉ train VN) | OP2 | 26.73 | 0.840 | 0.495 | **0.078** [0.074; 0.082] | 0.595 | 0.787 |
| Linear L18, train theo split 6-spk | OP1 | 21.77 [21.24; 22.35] | 0.845 [0.836; 0.852] | 0.516 | 0.055 | 0.637 | 0.778 |
| Linear L18, train theo split 6-spk | OP2 | 21.77 | 0.845 | 0.455 | **0.034** [0.031; 0.036] | 0.589 | 0.854 |
| Zero-VN, train theo split 6-spk (Colab T4) | OP1 | **16.74** [16.17; 17.35] ±0.11 | 0.815 [0.806; 0.824] | 0.449 | 0.044 | 0.599 | 0.761 |
| Zero-VN, train theo split 6-spk (Colab T4) | OP2 | 16.74 | 0.815 | 0.378 | **0.028** [0.025; 0.030] | 0.459 | 0.916 |

- Linear L18 là cùng kiến trúc 7c19bf8, train lại theo split. Epoch chọn theo PER validation, calibration trên 6 người nói M4.
- Insertion theo gap (22.304 gap, 139 dương):
  - 7c19bf8 fold 4: AUC 0.760 [0.718; 0.800], forced F1 0.154.
  - Linear 6-spk: AUC 0.752 [0.709; 0.793], forced F1 0.153.
- Zero-VN 6-spk: cùng công thức Zero-VN, train trên `stage1_6spk_split.csv` (SHA-256 `f74aa6d8…`, khớp `provenance.json` của cả 3 run; không có người nói test hay M4-calibration). Epoch và T chọn theo đúng quy tắc tiền đăng ký trên EpaDB dev (`select-npz`, gọi chung `score_finetuned_m4.pick_checkpoint`): seed 42 → epoch 11, seed 52 → 13, seed 62 → 12, T = 1.5 cho cả ba (`zero_vn_6spk_selection.json`). Calibration trên 6 người nói M4.
  - Kiểm tra quy tắc: chạy lại `select-npz` trên run Zero-VN gốc seed 42 cho đúng epoch 12, T 1.5 như `selection.json` gốc.
  - Insertion: AUC 0.761 [0.710; 0.808], forced F1 **0.294** [0.240; 0.346], gần gấp đôi hai hệ tuyến tính.
- Bảng theo người nói / L1 nằm trong `l2arctic_6spk.md`. TNI (Hindi) yếu nhất ở cả hai hệ: OP2 F1 lần lượt 0.300 / 0.236.

**Kết luận:**
- Calibration chỉ dùng dữ liệu VN, khi chuyển sang L1 khác, phá vỡ cam kết FRR ≤ 5% của OP2 (7.8%).
- Calibration trên người nói đa L1 không thuộc tập test khôi phục được cam kết đó (3.4%). AUC hầu như không đổi.
- Zero-VN giảm PER mạnh (16.7% so với 21.8%) và tốt hơn ở insertion, nhưng xếp hạng lỗi phát âm kém hơn (AUC 0.815 so với 0.845, CI không chồng nhau). Điều này khớp với thiết kế Dual-Path: phát hiện bằng đầu tuyến tính L18, chẩn đoán bằng Zero-VN.

## WS2 — Chấm ngoài bằng checkpoint đã chọn (`ws2_external/`)

`score_external_v3.py` chỉ dùng 3 checkpoint Zero-VN trong `selection.json`, có kiểm tra SHA-256 với `selected_checkpoints.json`. Proxy chỉ được bật bằng `--allow-proxy`.

Cả 3 checkpoint đã được kiểm SHA-256 khớp với `selected_checkpoints.json`. Export chạy trên máy (RTX 3050, float32); GMU chấm theo câu.

| Tập | Hệ | PER % | ROC-AUC | OP1 forced F1 | OP1 sel. F1 | OP1 FRR | OP2 forced F1 | OP2 FRR | OP2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| B GMU (VN) | Zero-VN (3 seed) | 26.67 ± 0.24 | 0.817 ± 0.000 | 0.595 ± 0.003 | 0.726 | 0.090 | 0.528 ± 0.017 | 0.060 | 0.031 |
| C so762 (nhãn < 2.0) | Zero-VN | — | 0.761 ± 0.001 | 0.472 ± 0.002 | 0.572 | 0.106 | 0.454 ± 0.006 | 0.080 | 0.104 |
| C so762 (nhãn < 1.5) | Zero-VN | — | 0.848 ± 0.000 | 0.363 ± 0.003 | 0.392 | 0.135 | 0.405 | 0.103 | — |
| D EpaDB test | Zero-VN | 15.20 ± 0.01 | 0.868 ± 0.001 | 0.593 ± 0.006 | 0.772 ± 0.007 | 0.035 | 0.443 ± 0.021 | 0.018 | 0.012 ± 0.003 |
| Buckeye (bản ngữ) | Zero-VN | 20.19 ± 0.09 | — | — | — | — | — | — | — |

- Trên GMU theo câu, PER của Zero-VN là 26.67%, so với 33.70% của 7c19bf8 cùng giao thức.
- OP2 FRR vượt 5% trên GMU (6.0%) và so762 (8.0–10.3%). Calibration chỉ fit trên EpaDB dev nên không giữ được cam kết khi chuyển sang tập khác. Đây là kết quả về khả năng chuyển miền, cần nêu rõ trong bài.
- Đối chiếu GMU 33.70% / 0.8157 với 35.9% / 0.804: hai con số khác nhau ở giao thức chấm GMU, theo câu hay theo đoạn. Chi tiết trong `../paper1_protocol_reconciliation.md`.

## WS3 — Kiểm tra thiên lệch tốc độ nói (`ws3_speed_bias/`)

**Thiết lập:**
- 466 câu VN, giãn thời gian giữ nguyên cao độ (ffmpeg `atempo`) ở 0.8× / 1.0× / 1.2×, chạy lại toàn bộ M2 → M3 → M4.
- Mỗi người nói VN được chấm bằng 3 checkpoint 7c19bf8 của fold đã giữ họ ra ngoài.
- Paired trên 90.978 dòng âm vị. Loại 1.818 dòng có gold lệch, vì MFA chọn biến thể phát âm khác giữa các tốc độ.

OP2, Δ = 0.8× trừ 1.0× [CI 95%, * = loại trừ 0]:

| Chỉ số | 1.0× | Δ 0.8× |
|---|---|---|
| Tỉ lệ báo lỗi | 0.177 | +0.000 [−0.002; +0.003] |
| Tỉ lệ uncertain | 0.218 | +0.010 [+0.005; +0.015]* |
| log_margin TB, âm đúng | 3.178 | −0.195 [−0.286; −0.113]* |
| peak log_margin, âm đúng | 2.946 | −0.235 [−0.323; −0.152]* |
| ROC-AUC | 0.901 | −0.010 [−0.015; −0.005]* |
| Forced FRR | 0.051 | +0.002 [−0.001; +0.004] |

**Kết luận:**
- Nói chậm làm giảm độ tự tin trên âm đúng. Phần giảm này được chuyển vào vùng `uncertain` chứ không thành báo lỗi sai; FRR không đổi có ý nghĩa thống kê.
- Peak margin giảm tương đương mean margin, nên đây không phải hiệu ứng trung bình theo frame (`frame_averaging_bias: false`).
- OP2 FRR ở 1.0× đã là 5.1%, sát ngưỡng 5%.

## WS4 — Ablation một encoder (`ws4_ablation/`)

### Chi phí tính toán

XLS-R 300M thật, RTX 3050 Laptop, batch 1, 10 lần sau warm-up. Bảng: `compute.md`.

| Hệ | Tham số | Trainable | VRAM đỉnh | ms/câu 3 s | ms/câu 10 s |
|---|---|---|---|---|---|
| 7c19bf8 (1×, tầng 1–18) | 239.9 M | 0.04 M | 1148 MB | 46 | 125 |
| Dual-Path (2×) | 555.4 M | 311.3 M | 2353 MB | 116 | 324 |
| SharedTrunkSplitTop | 315.5 M | 75.7 M | 1502 MB | 65 | 182 |
| DirectMDHead | 240.5 M | 0.54 M | 1248 MB | 54 | 151 |

Độ trễ đo khi CPU đang bận một job khác, nên chỉ đáng tin về thứ tự tương đối.

Đo lại trên Colab T4 (`compute_t4/compute.md`, cùng script, batch 1, 10 lần sau warm-up):

| Hệ | VRAM đỉnh | ms/câu 3 s | ms/câu 10 s |
|---|---|---|---|
| 7c19bf8 (1×) | 1112 MB | 48 | 95 |
| Dual-Path (2×) | 2317 MB | 81 | 217 |
| SharedTrunkSplitTop | 1434 MB | 43 | 120 |
| DirectMDHead | 1193 MB | 34 | 100 |

Trên T4, Dual-Path tốn gấp khoảng 2× VRAM và 1.7–2.3× độ trễ so với 7c19bf8; SharedTrunk chỉ thêm khoảng 30% VRAM.

### eval_600, LOSO 4 fold VN

Cùng 600 câu cho mọi hệ. Dual-Path dùng phát hiện của 7c19bf8 theo thiết kế, nên MDD giống hệt và chỉ PER khác.

| Hệ | PER % | ROC-AUC | OP1 forced F1 | OP1 FRR | OP2 forced F1 | OP2 FRR |
|---|---|---|---|---|---|---|
| 7c19bf8 | 24.71 | 0.891 [0.885; 0.897] | 0.686 | 0.064 | 0.660 | 0.053 |
| Dual-Path (Zero-VN) | 20.87 | 0.891 | 0.686 | 0.064 | 0.660 | 0.053 |
| DirectMDHead | — | **0.899** [0.894; 0.904] | 0.698 | 0.081 | 0.705 | **0.114** |

### EpaDB test (353 câu)

| Hệ | ROC-AUC | OP1 forced F1 | OP2 FRR |
|---|---|---|---|
| 7c19bf8 fold 4 (calib. EpaDB dev) | 0.770 [0.755; 0.785] | 0.542 | 0.028 |
| DirectMDHead (train trên EpaDB dev) | 0.914 [0.906; 0.921] | 0.678 | 0.116 |

**Diễn giải:**
- DirectMDHead xếp hạng tốt hơn một chút trên eval_600 (+0.008 AUC). Nhưng ngưỡng của nó chọn in-sample trên người nói train, nên OP2 vượt FRR 5% (11.4%). Nó cũng không có vùng uncertain, không có xác suất đã calibrate, và không có chẩn đoán âm (PER).
- Trên EpaDB, DirectMDHead được giám sát trực tiếp bằng nhãn EpaDB dev, còn 7c19bf8 chỉ được calibrate. Vì vậy so sánh này nghiêng về DirectMD, không phải phép so ngang hàng.
- **SharedTrunkSplitTop: lượt Colab (v0) thất bại, không dùng được.**
  - Colab chạy `repo.tgz` cũ, tức trainer v0: không padding mask, LR cố định, không warmup.
  - Cả 3 seed không hội tụ: PER EpaDB dev 97.9–98.6% ở epoch được chọn, dev AUC 0.65–0.73 (`trunk_v0_failed_selection.json`). Đây là run hỏng, không phải kết quả ablation, nên không đưa vào bảng.
  - Trainer đã sửa (mask, fp16, warmup, top-k) cũng chưa thoát pha "toàn blank" khi chạy thử local 4 epoch trên 800 câu (CTC ≈ 3.5, PER dev ≈ 99%), kể cả khi tăng head LR lên 1e-3.
  - Nguyên nhân khả dĩ: đầu chẩn đoán khởi tạo ngẫu nhiên trên tầng 24 của XLS-R thô (không fine-tune CTC), với LR của Zero-VN vốn dành cho đầu warm-start từ espeak. Cần quyết định lại công thức (ví dụ warm-start đầu chẩn đoán, train lâu hơn, hoặc giảm L2-SP) trước khi chạy lại ô 5.

## WS5 — Insertion đa L1 (`ws5_insertion_multil1/`)

**Thiết lập:**
- Posterior của 20 người nói L2-ARCTIC không phải VN và EpaDB lấy từ 7c19bf8 fold 4. Fold này không thấy họ; Zero-VN thì đã train trên họ nên bị loại.
- VN: mỗi người nói lấy từ fold giữ họ ra ngoài.
- Bộ chấm Phase 4 (`combiner` + `auto`), CI theo cụm người nói.
- Không có lần calibration nào thất bại.

| Gộp 20 người nói L2-ARCTIC (64.635 gap, 456 dương) | ROC-AUC | PR-AUC | Forced F1 |
|---|---|---|---|
| aligned decode (không fit) | 0.645 | 0.035 | 0.148 |
| vn_loso | 0.803 [0.775; 0.830] | 0.107 | 0.190 [0.152; 0.236] |
| non_vn_other (bỏ một L1) | 0.798 | 0.100 | 0.184 |
| l1_refit (cùng L1, bỏ một người nói) | 0.799 | 0.113 | 0.190 |
| prevalence_adjusted | 0.798 | 0.101 | 0.182 |

- EpaDB test (38 gap dương): F1 0.008–0.078, AUC 0.68–0.76.
- Theo L1: Arabic tốt nhất (F1 ≈ 0.27–0.29); Hindi và Korean yếu nhất (≈ 0.06–0.12).

**Kết luận:**
- Calibration VN chuyển sang L1 khác không kém các chiến lược dùng dữ liệu cùng L1.
- Nút thắt nằm ở chất lượng điểm gap (PR-AUC ≈ 0.1), không phải ở calibration.
- Kết quả F1 0.116 cũ trên EpaDB không được xác nhận rộng hơn: F1 insertion vẫn thấp ở mọi L1.

## WS6 — IAA và hệ thống trên 40 bản ghi paper1

`eval_paper1_annotations.py` (iaa / system / `--synthetic-smoke-test`) đã sẵn sàng và smoke test qua.

**Chưa chạy trên dữ liệu thật:**
- Gói annotation hiện có 40 TextGrid nhưng `annotated/`, `annotated_first/` và `annotated_second/` đều trống.
- Hướng dẫn kiểm tra chéo đã được cập nhật trong `docs/paper1_annotation_guide.md`.

## Cổng kiểm định (local)

| Kiểm tra | Kết quả |
|---|---|
| `ruff check .` | sạch (đã sửa 2 lỗi có sẵn từ trước: I001 `run_m4_benchmarks.py`, mypy `eval_vn_textgrid_set.py`) |
| `mypy` | sạch, 72 file |
| `pytest scripts/tests tools/tests` (env m3) | 66 passed |
| `pytest modules/m3/tests` (env m3) | passed |
| `pytest tests` (env svc) + `tests/unit/test_m3_colab_helpers.py` (env m3) | 75 + 12 passed |
| `python scripts/audit_publication.py` | 0 finding |

Không đụng tới `contracts/`, `apps/services/` hay `apps/demo/`.

## Checklist (chạy theo thứ tự)

1. **WS2 — GMU / so762 / Buckeye:** đã xong (2026-12-16).
2. **WS1 / WS4 trên Colab** (T4, `notebooks/paper1_tier2_colab.ipynb`).
   1. Trước tiên chạy local:
      ```
      python scripts/multidataset/eval_l2arctic_6spk.py training-split .tmp/v3_finetune/pkg/stage1_split.csv .tmp/v3_finetune/pkg/export_sets.csv .tmp/tier2/ws1/pkg6
      ```
   2. Chép kết quả lên `MyDrive/ASA_V3_Finetune/pkg6/`.
   3. Chạy ô 1 → 6.
3. **WS1 — chấm Zero-VN 6-spk:** đã xong (2026-12-16).
   ```
   python scripts/multidataset/eval_l2arctic_6spk.py select-npz <runs> <out> --run 42=espeak6spk_seed_42 --run 52=espeak6spk_seed_52 --run 62=espeak6spk_seed_62
   python scripts/multidataset/eval_l2arctic_6spk.py score-npz .tmp/tier2/ws1/zero_vn_6spk --run 42=<run>:11:1.5 --run 52=<run>:13:1.5 --run 62=<run>:12:1.5 --train-split .tmp/tier2/ws1/pkg6/stage1_6spk_split.csv
   ```
4. **WS4 — SharedTrunkSplitTop: cần chạy lại** sau khi chốt công thức train (xem WS4). Khi có run mới:
   1. `ASA_V3_RUNS=<runs> python scripts/multidataset/score_finetuned_m4.py select --units trunk --out <out>`, rồi `score`.
   2. `build_dual_path.py` với phát hiện = `baseline_7c19bf8`.
   3. `ablate_single_encoder.py report ... --system SharedTrunk=<rescore>`.
5. **WS6 — IAA.** Khi đã có `annotated_first/` và `annotated_second/`:
   ```
   python scripts/multidataset/eval_paper1_annotations.py iaa <package> <out>
   ```
   Sau đó chạy `system`.
6. **WS1 — bản chuẩn 900 câu (tuỳ chọn).** Chạy M2 cho các câu còn thiếu alignment từ `l2arctic_release_v5.0`.
