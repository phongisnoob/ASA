# ASA v3 — Phase 2 / Step 2A gate: fine-tune encoder trên audio thô, Zero-VN-Train, seed 42 (2026-12-11)

## Thiết lập

**Dữ liệu train.** Dùng đúng split `stage1_native` của v2 (SHA-256 trong provenance), không có câu VN nào và không có speechocean762:

| Nguồn | Train | Dev (validation) |
|---|---:|---:|
| L2-ARCTIC (20 người, không phải VN) | 1.710 | 245 |
| EpaDB | 695 | 41 |
| Buckeye | 3.102 | 368 |

- Dev gồm 9 người nói: LXC, YDCK, spkr29, spkr32, spkr56, s04, s09, s21, s25.
- Mỗi epoch lấy mẫu lại Buckeye để chiếm 37,5% số giờ audio của epoch đó.

**Mô hình** (`modules/m3/src/asa_m3/raw_training.py`, `scripts/multidataset/colab_finetune_encoder.py`):
- Head CTC 40 lớp (blank + CMU-39); CNN feature encoder đóng băng.
- LLRD: head 2e-4, block trên cùng 4e-5, hệ số giảm 0,92 mỗi block xuống dưới.
- AdamW với weight decay 0,01; warmup 10% rồi giảm tuyến tính; clip 1,0; grad_accum 2; batch theo độ dài, tối đa ~70 giây audio có padding.
- FP16, gradient checkpointing; SpecAugment (mask_time_prob 0,05, độ dài 10), layerdrop 0,05.
- Entropy bonus β = 0,01.
- 15 epoch; giữ 5 checkpoint tốt nhất theo PER trên dev không phải VN.

**Khởi tạo:**

| Init | Repo | Revision | SHA-256 trọng số |
|---|---|---|---|
| (b) espeak | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | `2c733782…` | `04366b6c…` |
| (a) XLS-R | `facebook/wav2vec2-xls-r-300m` | `1a640f32…` | `d5e49057…` |

- Init (b): head CMU-39 lấy trung bình các hàng IPA "standard" theo bảng ánh xạ eSpeak IPA→ARPABET của M2; blank lấy từ `<pad>`.
- Init (a): head CMU-39 khởi tạo ngẫu nhiên.

**Hạ tầng:** Colab T4 (15 GB), torch 2.14.1+cu130, transformers 4.57.6. Tốc độ khoảng 95 lần thời gian thực; mỗi run 15 epoch mất khoảng 45 phút.

**Chọn checkpoint:** chỉ dựa trên PER của dev không phải VN. Các số trên VN chỉ để báo cáo, không dùng để chọn.

## Kết quả (PER %, decode CTC tham lam)

| Run | Epoch tốt nhất theo dev | Dev (không phải VN) | eval_600 | eval_466 | EpaDB dev | EpaDB test |
|---|---:|---:|---:|---:|---:|---:|
| espeak seed 42 | 15 | 16,68 | **20,78** | **20,11** | 18,12 | 15,11 |
| xlsr seed 42 | 15 | 20,45 | 22,57 | 22,17 | 23,04 | 20,00 |
| *7c19bf8 (head layer-18, có dữ liệu VN)* | — | — | 24,71 | 24,27 | — | — |
| *v2 s2a (có dữ liệu VN)* | — | — | 21,73 | 21,29 | — | — |

- Các mốc 7c19bf8 và v2 s2a lấy từ Phase 1. Đó là PER LOSO trung bình 3 seed.

Diễn biến huấn luyện:
- **espeak:** dev PER giảm từ 21,9 (epoch 1) xuống 16,68 (epoch 15). Logit norm tăng từ 15,5 lên 18,8, không phình như v2 (30 lên 40).
- **xlsr:** PER ở mức 100% suốt 5 epoch đầu, chỉ bắt đầu học từ epoch 6–8. Đến epoch 15 vẫn đang giảm, nghĩa là chưa hội tụ.

## Gate

- **Go/No-Go (PER < 17,5% trên eval_600 và eval_466): KHÔNG ĐẠT.**
  - espeak seed 42 đạt 20,78 trên eval_600 và 20,11 trên eval_466, còn cách ngưỡng khoảng 3,3 điểm.
  - Dù vậy, đây là Zero-VN-Train: chưa dùng câu VN nào mà đã tốt hơn mọi mô hình trước đó, kể cả các mô hình được huấn luyện có dữ liệu VN.
- **Init espeak (b) thắng XLS-R (a)** trên mọi tập, cách biệt 1,8 điểm trên eval_600.
- Đây mới là 1 seed nên chưa có CI. Các số trên VN chưa được dùng để chọn bất kỳ thứ gì.
- Chưa chấm M4 (AUC/F1) cho các run này; phần đó thuộc Phase 3.
