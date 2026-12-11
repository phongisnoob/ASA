# ASA v3 — Phase 2 / Step 2B gate: Zero-VN-Train 3 seed và VN-Adapted LOSO (2026-12-11)

## Thiết lập

**Zero-VN-Train, seed 52 và 62:**
- Cấu hình giống hệt run seed 42 ở Step 2A: init espeak (b), split `stage1_native`, 15 epoch.
- Checkpoint được chọn theo PER trên dev không có người Việt.

**VN-Adapted** (`colab_finetune_encoder.py --warm-start`), 4 fold × 3 seed × 2 mức λ, tổng cộng 24 run:
- **Warm-start:** từ checkpoint Zero-VN tốt nhất theo dev của cùng seed (seed 42 → epoch 15, seed 52 → epoch 13, seed 62 → epoch 14). Chính các trọng số này cũng là anchor của L2-SP.
- **Dữ liệu mỗi fold:**
  - Dùng lại split LOSO của v1, giống hệt nhau giữa các seed.
  - Train trên 3 người Việt, khoảng 300–313 câu.
  - Dev gồm 41–43 câu tách ở mức câu, lấy từ chính 3 người đó.
  - Người thứ tư (held-out) không xuất hiện trong train và dev.
  - Chỉ dùng câu "sạch", không có `*` hay `err` (`reject_uncertain_labels`), với nhãn âm vị thực tế đã kiểm tra.
- **Các tham số theo spec:**
  - Chỉ train 6 block Transformer trên cùng cùng với head CTC.
  - LR 2e-5 cho cả head lẫn các block.
  - L2-SP với λ ∈ {0,1; 1,0}.
- **Các lựa chọn của tôi** (spec không quy định):
  - weight decay 0, vì L2-SP đã thay vai trò đó;
  - grad_accum 1 và 20 epoch, tức khoảng 380 bước;
  - không dùng Buckeye;
  - tắt gradient checkpointing, vì khi các block dưới bị đóng băng thì checkpoint kiểu reentrant sẽ làm mất gradient;
  - giữ top 3 checkpoint.
- **Chọn λ và epoch:** theo dev PER của người train trong fold đó. Người held-out chỉ dùng để báo cáo.
- **Cách tính PER LOSO:** cộng dồn S/D/I/N của người held-out qua 4 fold, rồi lấy trung bình ± độ lệch chuẩn qua 3 seed.

**Hạ tầng:** Colab T4. Mỗi run VN mất khoảng 6,5 phút (train khoảng 2 phút, export khoảng 4,5 phút); mỗi run Zero-VN mất khoảng 53 phút. Hàng đợi chạy từ 07:08 đến 11:33, không có run nào lỗi.

## Kết quả (PER %, decode CTC tham lam)

### Zero-VN-Train

| Seed | Epoch | eval_600 | eval_466 | EpaDB dev | EpaDB test |
|---|---:|---:|---:|---:|---:|
| 42 | 15 | 20,78 | 20,11 | 18,12 | 15,11 |
| 52 | 13 | 20,87 | 20,33 | 18,16 | 15,21 |
| 62 | 14 | 20,65 | 20,02 | 18,22 | 15,35 |
| **Trung bình ± sd** | | **20,77 ± 0,09** | **20,15 ± 0,13** | 18,17 ± 0,04 | 15,22 ± 0,10 |

### VN-Adapted (LOSO, mỗi fold đo trên người held-out)

| Cấu hình | eval_600 | eval_466 |
|---|---:|---:|
| **λ chọn theo dev (chính thức)** | **19,50 ± 0,09** | **19,03 ± 0,15** |
| λ = 0,1 cố định | 19,47 ± 0,05 | 18,99 ± 0,10 |
| λ = 1,0 cố định | 20,06 ± 0,09 | 19,48 ± 0,06 |

PER eval_600 theo người held-out, cấu hình chính thức:

| Seed | HQTV | PNV | THV | TLV | Gộp |
|---|---:|---:|---:|---:|---:|
| Zero-VN (trung bình 3 seed) | 22,25 | 17,39 | 22,32 | 21,21 | 20,77 |
| VN-Adapted 42 | 20,47 | 15,66 | 21,55 | 20,23 | 19,45 |
| VN-Adapted 52 | 20,38 | 15,79 | 21,49 | 20,12 | 19,42 |
| VN-Adapted 62 | 20,53 | 16,79 | 21,19 | 20,10 | 19,63 |

### Mốc so sánh (Phase 1, PER LOSO 3 seed)

| Mô hình | eval_600 | eval_466 |
|---|---:|---:|
| `7c19bf8` | 24,71 | 24,27 |
| v2 s2a | 21,73 | 21,29 |

## Gate

- **Ngưỡng PER < 17,5% (stretch < 16,5%): KHÔNG ĐẠT ở cả hai regime.**
  - Zero-VN đạt 20,77; VN-Adapted đạt 19,50 trên eval_600.
- **VN-Adapted tốt hơn Zero-VN 1,27 điểm** (19,50 so với 20,77). Kết quả này nhất quán:
  - mọi người held-out ở mọi seed đều giảm, từ 0,5 đến 1,9 điểm;
  - mọi seed đều giảm;
  - độ lệch giữa các seed rất nhỏ (sd khoảng 0,1).
- **So với các mốc cũ:**
  - tốt hơn `7c19bf8` 5,2 điểm;
  - tốt hơn v2 s2a 2,2 điểm;
  - riêng Zero-VN, dù không dùng dữ liệu tiếng Việt, đã tốt hơn v2 s2a 1 điểm.
- **λ = 0,1 tốt hơn λ = 1,0** khoảng 0,6 điểm. λ = 1,0 giữ mô hình quá sát Zero-VN.
- **Cái giá trên EpaDB test:** PER tăng nhẹ từ 15,22 (Zero-VN) lên 15,2–16,1 (trung bình 12 checkpoint được chọn: 15,6). Mô hình quên đi một chút nhưng không đáng kể.

## Hạn chế và lưu ý

- **Chọn epoch trên dev VN khá nhiễu.** Dev chỉ có khoảng 42 câu của chính người train. Một số fold chọn epoch rất sớm, như THV seed 42 → epoch 1 hay PNV seed 52 → epoch 2. Điều này không gây rò rỉ dữ liệu, nhưng có thể chưa lấy hết mức cải thiện.
- **Khoảng điều chỉnh do spec giới hạn rất hẹp:** LR ≤ 2e-5, 4–6 block, khoảng 300 câu.
  - Penalty L2-SP chỉ đạt khoảng 0,14, so với CTC khoảng 0,75, tức mô hình gần như không rời khỏi Zero-VN.
  - Nếu muốn khoảng cách tới 17,5 thu hẹp đáng kể, nhiều khả năng phải nới các giới hạn này (LR cao hơn, train nhiều block hơn) hoặc thêm dữ liệu VN. Việc đó nằm ngoài spec và cần bạn quyết định.
- **Bất định:** sd ở đây chỉ là sd giữa các seed. Phần bootstrap CI theo câu sẽ được tính ở Phase 3/5 bằng `report_tables --edition v3`.
- **So sánh nhiều lần:** ở 2B tôi chỉ so 2 mức λ, và λ được chọn trên dev.

## Tệp

- `docs/reports/m3_m4_v3_encoder_finetune_2026-12-11/phase2/`:
  - `espeak_seed_{42,52,62}_per.json`, `vn_espeak_s{seed}_f{fold}_l{λ}_per.json` (24 tệp): PER từng epoch, theo từng người, kèm history;
  - `phase2b_summary.json`: các lựa chọn λ/epoch và số tổng hợp, sinh bởi `scripts/multidataset/summarize_phase2b.py`.
- Log-probs export (eval_600, EpaDB dev/test, 3–5 epoch cho mỗi run) và train.log nằm ở `.tmp/v3_finetune/runs/`. Thư mục này bị git ignore, không commit.
- Checkpoint `.pt`:
  - SHA-256 có trong `checkpoints_sha256.json` của từng run.
  - Ở local mới có `espeak_seed_42/epoch_15.pt`; các checkpoint còn lại vẫn đang nằm trên VM Colab.
