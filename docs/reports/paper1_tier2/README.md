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
- `audit_leakage.py --m3-root <asa-m3/outputs> --split-json …` báo 18 chồng lấn giữa các run LOSO VN và vai trò của split 6-spk. Tất cả đều đúng như dự kiến:
  - Fold 1–3 train trên TLV (người nói test), nên bị loại khỏi WS1.
  - Fold 4 train trên PNV. PNV là người nói M4-calibration của split, nhưng 7c19bf8 fold 4 dùng artifact calibration riêng của nó: `development_data.speaker_ids` = HQTV, PNV, THV, `outer_test_speakers` = TLV. Không người nói test nào nằm trong phần train hay calibration của nó.
  - Riêng `audit_leakage.py --m3-root <asa-m3/outputs>` (không có split 6-spk): 0 vi phạm.

**Tập test: đủ 900 câu chuẩn** (2026-12-16; `ws1_l2arctic_6spk/l2arctic_6spk_std900.md`). Chính sách nhãn: **giữ câu, bỏ chấm âm nghi ngờ.**

Trước đây chỉ có 662 câu. 238 câu thiếu không phải do M2 (`l2arctic_6spk_standard_inventory.py`, `standard_900_inventory.csv`):

| Trạng thái trước đây | NJS | TLV | TNI | TXHC | YKWK | ZHAA | Tổng |
|---|---|---|---|---|---|---|---|
| Đã chấm | 127 | 118 | 103 | 96 | 101 | 117 | 662 |
| Bị audit nhãn của M3 loại cả câu | 21 | 32 | 46 | 53 | 48 | 33 | 233 |
| Nhãn hợp lệ nhưng M2 bỏ vì từ OOV | 2 | 0 | 1 | 1 | 1 | 0 | 5 |

Cách hoàn tất (`scripts/multidataset/l2arctic_6spk_masked.py`, `eval_l2arctic_6spk.py score --standard-900`):
- 306 nhãn bị audit từ chối (`err`, `X*`, nhãn không hỗ trợ hoặc sai định dạng) trong 233 câu được thay bằng token `<unk>`, thay vì bỏ cả câu. Mọi nhãn khác parse giống hệt audit cũ (`check-labels`: 0 khác biệt trên 667 câu đã kiểm chứng).
- Bộ căn chuỗi của M4 ghép `<unk>` với âm chính tắc ở vị trí đó (278 trường hợp) hoặc giữ nó là insertion (28). Các dòng MDD đó (278 âm) và 27 gap insertion không được chấm. PER chỉ tính trên 667 câu không có `<unk>`, vì chuỗi âm tham chiếu của 233 câu kia không đầy đủ.
- 5 câu OOV: thêm phát âm CMUdict cho `promoter's` và `tomfoolery` (lexicon riêng); các từ khác không đổi.
- M2 (MFA 3.4.3, `english_us_arpa`, legacy) căn được cả 238/238 câu. Audio chuẩn tái lập trùng hash từng byte với 5 câu đã có, đặc trưng tầng 18 trùng tuyệt đối (sai khác tối đa 0).
- Trên 662 câu cũ, mọi dòng `phones` / `per_counts` / `gaps` của cả hai hệ trùng khớp với lần chấm trước.

| Hệ, 900 câu | OP | PER % (667 câu) | ROC-AUC | Forced F1 | Forced FRR | Sel. F1 | Coverage |
|---|---|---|---|---|---|---|---|
| 7c19bf8 fold 4 (chỉ train VN) | OP1 | 26.77 [26.18; 27.35] | 0.835 [0.829; 0.841] | 0.498 | 0.063 | 0.632 | 0.694 |
| 7c19bf8 fold 4 (chỉ train VN) | OP2 | 26.77 | 0.835 | 0.487 | **0.079** [0.075; 0.082] | 0.587 | 0.785 |
| Linear L18, train theo split 6-spk | OP1 | 21.83 [21.28; 22.39] | 0.839 [0.833; 0.846] | 0.508 | 0.056 | 0.630 | 0.775 |
| Linear L18, train theo split 6-spk | OP2 | 21.83 | 0.839 | 0.445 | **0.035** [0.032; 0.037] | 0.576 | 0.852 |
| Zero-VN 6-spk (float32) | OP1 | **16.70** [16.12; 17.24] | 0.811 [0.803; 0.818] | 0.435 | 0.045 | 0.585 | 0.762 |
| Zero-VN 6-spk (float32) | OP2 | 16.70 | 0.811 | 0.361 | **0.029** [0.026; 0.031] | 0.440 | 0.913 |

- Insertion theo gap, 900 câu (30.694 gap, 197 dương): 7c19bf8 fold 4 AUC 0.761 [0.723; 0.797], forced F1 0.162; Linear 6-spk AUC 0.761 [0.724; 0.798], forced F1 0.162.
- So với 662 câu: AUC thấp hơn khoảng 0.005 ở cả hai hệ, PER gần như không đổi (+0.04 / +0.06), FRR OP2 giữ nguyên (7.9% so với 7.8%; 3.5% so với 3.4%). Kết luận của WS1 không đổi: calibration chỉ trên VN phá cam kết FRR ≤ 5% của OP2, còn calibration trên người nói đa L1 giữ được cam kết đó.
- **Zero-VN 6-spk trên 900 câu** (2026-12-24): log-prob của mọi câu test và câu M4-calibration đều export lại bằng float32 (`scripts/multidataset/paper1_step1/ws1_export_zero_vn_float32.py`; SHA-256 checkpoint ghim trong `zero_vn_6spk_checkpoints_sha256.json`). Audit người nói: 0 vi phạm. PR-AUC 0.428 [0.410; 0.445]. Insertion: AUC 0.764, PR-AUC 0.034, forced F1 0.295. So sánh fp16 / float32 trên 662 câu: `zero_vn_fp16_vs_float32_662.json`.
- FRR OP2 của 7c19bf8 fold 4 dao động mạnh giữa các seed (12.4% / 5.8% / 5.4%, `op2_frr_per_seed.json`); CI ở bảng trên không phản ánh độ dao động này.

Bảng 662 câu dưới đây giữ lại để đối chiếu (Zero-VN ở đây dùng export fp16 trên Colab):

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
- Bootstrap CI (2026-12-24, `ws2_external/external_bootstrap_ci.md`, `gmu_sentence/gmu_bootstrap_ci.md`): trên GMU, OP2 FRR là 0.060 [0.038; 0.086] nên chưa thể nói là vượt 5%; trên so762 thì vượt rõ. GMU chỉ có 1 đoạn mỗi người nói nên dùng bootstrap `cluster`.
- Đối chiếu GMU 33.70% / 0.8157 với 35.9% / 0.804: hai con số khác nhau ở giao thức chấm GMU, theo câu hay theo đoạn. Chi tiết trong `../paper1_protocol_reconciliation.md`.
- **Mọi số GMU trong Paper 1 đều theo câu** (WS4, `--gmu-cache .tmp/multidataset/gmu_sentences/stitched`). Đã chạy lại `l2arctic_all` theo câu (2026-12-16), cùng 3 checkpoint, cùng gold:

| B GMU, theo câu | Run | PER % | ROC-AUC | OP1 sel. F1 | OP2 forced F1 | OP2 FRR |
|---|---|---|---|---|---|---|
| `7c19bf8` (12 LOSO) | 12 | 33.70 ± 0.85 | 0.816 | 0.721 | — | — |
| v2 `joint_full` | 3 | 32.34 ± 1.02 | 0.812 | — | — | — |
| `l2arctic_all` | 3 | 31.89 ± 0.67 | 0.810 ± 0.005 | 0.761 | 0.547 | 0.055 |
| Zero-VN (WS2) | 3 | 26.67 ± 0.24 | 0.817 ± 0.000 | 0.726 | 0.528 ± 0.017 | 0.060 |

  `l2arctic_all` theo đoạn văn (báo cáo 15/12) là 34.32 ± 0.85 / 0.802; bản theo câu thay thế nó trong mọi so sánh. "—": báo cáo gốc không ghi chỉ số này. Ba dòng đầu dùng calibration EpaDB dev hoặc VN của chính mô hình như ghi trong `../paper1_protocol_reconciliation.md`.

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
| SharedTrunkSplitTop v1 (một encoder) | 24.63 [24.06; 25.23] ±0.35 | 0.886 [0.880; 0.892] ±0.001 | 0.683 | 0.071 | 0.503 ±0.058 | 0.028 |
| SharedTrunk + luật Dual-Path (phát hiện 7c19bf8) | 24.63 | 0.891 | 0.686 | 0.064 | 0.660 | 0.053 |
| DirectMDHead (ngưỡng in-sample) | — | **0.899** [0.894; 0.904] | 0.698 | 0.081 | 0.705 | **0.114** |
| DirectMDHead (ngưỡng OOF) | — | 0.899 | 0.701 | 0.092 | 0.636 | 0.038 |
| DirectMDHead (OOF + calibration M4) | — | 0.899 | 0.658 | 0.049 | 0.498 ¹ | 0.019 ¹ |

### EpaDB test (353 câu)

| Hệ | ROC-AUC | OP1 forced F1 | OP2 FRR |
|---|---|---|---|
| 7c19bf8 fold 4 (calib. EpaDB dev) | 0.770 [0.755; 0.785] | 0.542 | 0.028 |
| DirectMDHead (train trên EpaDB dev, ngưỡng in-sample) | 0.914 [0.906; 0.921] | 0.678 | 0.116 |
| DirectMDHead (ngưỡng OOF, 5 fold người nói EpaDB dev) | 0.914 | 0.662 | 0.037 |
| DirectMDHead (OOF + calibration M4) | 0.914 | 0.624 | 0.034 |
| SharedTrunkSplitTop v1 (calib. EpaDB dev) | 0.876 ± 0.002 | 0.607 ± 0.008 | 0.025 |
| Zero-VN (WS2, để đối chiếu) | 0.868 ± 0.001 | 0.593 ± 0.006 | 0.018 |

Hai dòng cuối lấy từ `score_external_v3.py` (đúng checkpoint đã chọn, có pin SHA-256), mean ± SD qua 3 seed; bootstrap CI và hiệu paired ở `ws4_ablation/trunk_zero_vn_epadb_test_ci.md`. PER EpaDB test của SharedTrunk: 20.75 ± 0.16% (Zero-VN: 15.20%).

### DirectMDHead: ngưỡng OOF thay cho in-sample (2026-12-16)

`ablate_single_encoder.py direct-md` giờ chọn điểm làm việc theo 3 cách, đều chỉ dùng người nói train; head được chấm luôn là head train trên toàn bộ người nói train (dòng in-sample tái lập giống hệt từng byte bản cũ):
- **in-sample:** như trước (OP1 = F1 tối ưu, OP2 = FRR ≤ 5% trên chính dữ liệu train của head).
- **OOF:** cùng quy tắc, trên logit out-of-fold theo người nói (leave-one-speaker-out trên 3 người nói train của mỗi fold VN; 5 fold người nói trên EpaDB dev).
- **OOF + calibration M4:** `fit_calibration` `auto` OP1/OP2 của M4 (cùng cấu hình giao thức LOSO: CV theo người nói, dải uncertain được tune) fit trên logit OOF (điểm = −logit). Có dải uncertain, `p_error` và ECE.

Bảng đầy đủ có CI: `ws4_ablation/directmd_oof_eval600.md`, `directmd_oof_epadb_test.md`.

| Tập | DirectMD | OP1 forced F1 | OP1 sel. F1 | OP1 coverage | OP2 forced F1 | OP2 FRR [CI 95%] | OP2 ECE |
|---|---|---|---|---|---|---|---|
| eval_600 | in-sample | 0.698 | 0.698 | 1.000 | 0.705 | 0.114 [0.110; 0.120] | — |
| eval_600 | OOF | 0.701 | 0.701 | 1.000 | 0.636 | **0.038** [0.036; 0.041] | — |
| eval_600 | OOF + M4 cal. | 0.658 | 0.762 | 0.855 | 0.498 ¹ | **0.019** [0.016; 0.021] ¹ | 0.025 ¹ |
| EpaDB test | in-sample | 0.678 | 0.678 | 1.000 | 0.666 | 0.116 [0.107; 0.124] | — |
| EpaDB test | OOF | 0.662 | 0.662 | 1.000 | 0.613 | **0.037** [0.032; 0.041] | — |
| EpaDB test | OOF + M4 cal. | 0.624 | 0.738 | 0.832 | 0.536 | **0.034** [0.029; 0.038] | 0.032 |

¹ Calibration M4 OP2 không fit được ở 2/12 ô fold × seed của eval_600 (HQTV seed 42, PNV seed 62: không phương pháp nào giữ FRR ≤ 5% trong CV theo người nói trên logit OOF; `directmd_oof_calibration_failures.json`). Dòng đó chỉ tính trên 10 ô còn lại, nên không so ngang hàng với các dòng khác. EpaDB: 0 lỗi.

**Bản đủ 12/12 ô (2026-12-24):** hai ô lỗi lùi sang ngưỡng Clopper-Pearson một phía 95% trên logit OOF của người nói train (`scripts/multidataset/paper1_step1/ws4_directmd_fallback.py`, `ws4_ablation/directmd_oof_fallback.md`). OP2 forced F1 0.521 [0.509; 0.534], FRR 0.021 [0.019; 0.023], coverage 0.903. EpaDB không ô nào phải lùi. Luật này là post hoc: được thêm sau khi đã biết 2 ô lỗi. Hai ô đó nhạy với số luồng CPU: train lại với 1 luồng thì M4 hội tụ; số ở đây dùng bản 6 luồng, trùng từng bit với head đã công bố.

**Diễn giải:**
- DirectMDHead xếp hạng tốt hơn một chút trên eval_600 (+0.008 AUC). Với ngưỡng in-sample, OP2 vượt FRR 5% (11.4%); nguyên nhân là chọn ngưỡng in-sample, không phải mô hình: ngưỡng OOF đưa FRR về 3.8% (eval_600) và 3.7% (EpaDB), đổi lại forced F1 OP2 giảm (0.705 → 0.636).
- Ở cùng FRR, DirectMD OOF vẫn kém 7c19bf8 trên eval_600 về OP2 forced F1 (0.636 ở FRR 3.8% so với 0.660 ở FRR 5.3%; hai điểm làm việc khác nhau nên chỉ so được chiều hướng). Calibration M4 cho DirectMD dải uncertain và xác suất (selective F1 OP1 0.762, coverage 0.855; ECE OP2 0.025–0.032). DirectMD vẫn không có chẩn đoán âm (PER).
- Trên EpaDB, DirectMDHead được giám sát trực tiếp bằng nhãn EpaDB dev, còn 7c19bf8 chỉ được calibrate. Vì vậy so sánh này nghiêng về DirectMD, không phải phép so ngang hàng.
- **SharedTrunkSplitTop v1** (Colab T4, `runs_trunk_v1/`, cả 3 run có `top_init: identity`):
  - Hội tụ bình thường: PER validation Stage 1 từ khoảng 37% (đầu warm-start) xuống 23.0–23.6%.
  - Epoch và T chọn theo đúng quy tắc tiền đăng ký trên EpaDB dev (`score_finetuned_m4.py select --units trunk`): seed 42 → epoch 15, 52 → 15, 62 → 14, T = 2.5 (`trunk_v1_selection.json`; pin SHA-256 trong `trunk_v1_selected_checkpoints.json`). Calibration `vn_loso` giống Zero-VN.
  - **Kết quả:** một encoder dùng chung không thay được hai encoder. Trên eval_600, SharedTrunk có PER 24.63%, ngang 7c19bf8 (24.71%) và kém xa Zero-VN (20.87%). AUC của nó (0.886) cũng thấp hơn 7c19bf8 một chút (CI chồng nhau một phần). Khi dùng phát hiện của 7c19bf8 (luật Dual-Path), MDD về lại đúng như 7c19bf8, nhưng PER không cải thiện.
  - Với công thức này (tầng 1–18 đóng băng, 6 tầng trên train được), gộp Dual-Path thành một encoder 315.5 M tham số không giữ được lợi ích PER. Lợi ích PER của Dual-Path đến từ encoder Zero-VN fine-tune toàn bộ (khởi tạo espeak), không đến từ việc có thêm 6 tầng trên train được. Cái giá là khoảng 2× VRAM và độ trễ (bảng T4).
  - Trên EpaDB test, SharedTrunk xếp hạng ngang Zero-VN (AUC 0.876 so với 0.868), nhưng PER kém hơn nhiều (20.75% so với 15.20%).
- Lượt v0 (repo.tgz cũ) không hội tụ, được giữ lại làm hồ sơ (`trunk_v0_failed_selection.json`).
  - Nguyên nhân: probe tuyến tính (800 câu L2-ARCTIC) đạt PER dev 24% trên tầng 18 nhưng 97% trên tầng 24 của XLS-R thô.
  - v1 khắc phục bằng `SharedTrunkSplitTop.identity_top()`: đặt về 0 các phép chiếu đầu ra của tầng 19–24 và reset layer norm cuối, nên nhánh chẩn đoán bắt đầu trên đặc trưng của 7c19bf8. Sau đó warm-start head 3 epoch (không dùng dữ liệu VN), rồi chạy công thức Zero-VN.

## WS5 — Insertion theo gap trên nhiều L1 (`ws5_insertion_multil1/`)

> **Backbone: posterior của `7c19bf8` fold 4 (XLS-R 300M đóng băng, chỉ train trên HQTV, PNV, THV).** Đây là checkpoint duy nhất chưa từng thấy 20 người nói non-VN của L2-ARCTIC; Zero-VN, VN-Adapted, joint và `l2arctic_all` đều đã train trên họ nên `confirm_insertions_multil1.py` từ chối (rò rỉ người nói). Vì thế dòng EpaDB-test của WS5 **thấp hơn** bảng xác nhận 14/12 trên cùng EpaDB-test, vốn dùng posterior Zero-VN / VN-Adapted. Chênh lệch đến từ backbone, không từ chiến lược calibration.

Combiner + calibrator `auto` tiền đăng ký của Phase 4, mức gap, mỗi L1 test được giữ ra ngoài; CI bootstrap theo cụm người nói:

| Tập (backbone) | Chiến lược | Gap (+) | ROC-AUC | Forced F1 |
|---|---|---|---|---|
| 20 người nói non-VN L2-ARCTIC (`7c19bf8` fold 4) | vn_loso | 64.635 (456) | 0.803 [0.775; 0.830] | 0.190 [0.152; 0.236] |
| 20 người nói non-VN L2-ARCTIC (`7c19bf8` fold 4) | l1_refit | 64.635 (456) | 0.799 [0.766; 0.840] | 0.190 [0.150; 0.237] |
| EpaDB-test (`7c19bf8` fold 4) | vn_loso | 6.051 (38) | 0.675 [0.583; 0.759] | 0.032 [0.014; 0.051] |
| EpaDB-test (`7c19bf8` fold 4) | l1_refit (EpaDB dev) | 6.051 (38) | 0.756 [0.681; 0.823] | 0.068 [0.023; 0.109] |
| *EpaDB-test, 14/12 (Zero-VN)* | *vn_loso* | *38 gap +* | *0.856 [0.773; 0.925]* | *0.116 [0.029; 0.210]* |
| *EpaDB-test, 14/12 (VN-Adapted)* | *epadb_dev* | *38 gap +* | *0.887 [0.817; 0.944]* | *0.425 [0.303; 0.528]* |

- Hai dòng in nghiêng lấy từ `../m4_l1_calibration_insertion_confirm_2026-12-14.md` (bootstrap phân tầng theo người nói), chỉ để đối chiếu backbone; không so CI trực tiếp với các dòng trên.
- Với cùng backbone, calibration trên VN (vn_loso) chuyển sang các L1 khác ngang với fit lại theo L1 (0.803 so với 0.799 AUC gộp). Trên EpaDB-test, fit lại trên EpaDB dev giúp (0.756 so với 0.675) nhưng F1 vẫn rất thấp.
- PR-AUC (2026-12-24, `insertion_pr_auc_ci.json`), vn_loso: 0.107 [0.085; 0.144] trên L2-ARCTIC non-VN, 0.017 [0.012; 0.028] trên EpaDB-test.

## Trạng thái các hạng mục (2026-12-16)

| Hạng mục | Trạng thái |
|---|---|
| WS1 — benchmark 6 người nói, 900 câu chuẩn | **Đã chốt** cho 7c19bf8 fold 4 và Linear L18 (giữ câu, bỏ chấm âm nghi ngờ). Zero-VN 6-spk: đủ 900 câu, float32 (2026-12-24) |
| WS2 — GMU / so762 / EpaDB / Buckeye với Zero-VN đã chọn | **Đã chốt** |
| GMU — một giao thức duy nhất (theo câu) cho mọi mô hình | **Đã chốt** (`l2arctic_all` chạy lại theo câu) |
| WS3 — thiên lệch tốc độ nói | **Đã chốt** |
| WS4 — chi phí, SharedTrunk v1, DirectMD (in-sample + OOF + calibration M4) | **Đã chốt** |
| WS5 — insertion nhiều L1 (backbone `7c19bf8` fold 4, có chú thích) | **Đã chốt** |
| WS6 — IAA và chấm hệ trên nhãn người P1S01–P1S20 | **Duy nhất còn chờ:** nhãn của người gán nhãn |

Quy ước số: chỉ số trong [0, 1] ghi 3 chữ số thập phân; PER ghi % với 2 chữ số. Bảng đối chiếu giao thức GMU (`../paper1_protocol_reconciliation.md`) giữ 4 chữ số AUC như báo cáo gốc.

## Cổng kiểm định (local, 2026-12-16)

| Kiểm tra | Kết quả |
|---|---|
| `ruff check .` | sạch |
| `mypy` (gốc; `modules/m4`: `mypy src`) | sạch, 74 file; m4 53 file |
| `pytest scripts/tests tools/tests` (env m3) | 69 passed |
| `pytest modules/m3/tests` (env m3) | 149 passed, 8 skipped |
| `pytest modules/m4/tests` | 318 passed |
| `pytest modules/m2/tests` (env m2) | 604 passed, 3 skipped |
| `pytest tests` (env svc) + `tests/unit/test_m3_colab_helpers.py` (env m3) | 82 passed, 1 skipped + 12 passed |
| `python scripts/audit_publication.py` | 0 finding |

Lượt này có sửa `apps/services/` và `apps/demo/` (commit riêng, phần serving); không đụng `contracts/`, hành vi mặc định không đổi. Test bị skip trong env svc là kiểm tra chéo revision với gói `asa_m3`, gói này không có trong env đó.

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
4. **WS4 — SharedTrunkSplitTop v1:** đã xong (2026-12-16).
   ```
   ASA_V3_RUNS=<runs_trunk_v1> python scripts/multidataset/score_finetuned_m4.py select --units trunk --out <out>   # rồi: score --out <out> --rescore <rescore>
   python scripts/multidataset/build_dual_path.py --detection baseline_7c19bf8__vn_loso --finetuned trunk__vn_loso --name dual_trunk__vn_loso --rescore <rescore>
   python scripts/multidataset/score_external_v3.py --selection <out>/selection.json --pins <out>/selected_checkpoints.json --out <ext> --report <ext>/report
   ```
5. **WS6 — IAA.** Khi đã có `annotated_first/` và `annotated_second/`:
   ```
   python scripts/multidataset/eval_paper1_annotations.py iaa <package> <out>
   ```
   Sau đó chạy `system`.
6. **WS1 — Zero-VN 6-spk trên 900 câu:** đã xong (2026-12-24), script trong `scripts/multidataset/paper1_step1/`.
