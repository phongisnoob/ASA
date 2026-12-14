# Chạy lại LOSO M3 và M4 sau commit 8a61050 và 9baf915

Ngày chạy: 2026-12-10. Báo cáo này thay thế các con số của [chẩn đoán M3 ngày 08/12](m3_diagnosis_2026-12-08.md) và [giao thức LOSO M4 ngày 08/12](m4_loso_protocol_2026-12-08.md). Hai báo cáo đó vẫn đúng về giao thức, dữ liệu và cách loại nhãn.

## Thay đổi so với lần chạy 08/12

| Commit | Thay đổi | Ảnh hưởng tới số liệu |
|---|---|---|
| `8a61050` | AURC tính đúng theo trung bình selective risk; insertion precision chỉ chia cho candidate có timestamp; M4 báo lỗi khi file dự đoán hỏng | AURC gần như không đổi (xem bên dưới) |
| `9baf915` | Bias blank khởi tạo bằng 3,0; LayerNorm không tham số trên từng khung trước head CTC | Đổi checkpoint M3, nên đổi toàn bộ số M3 và M4 |

`modules/m3/configs/m3_vietnamese.yaml` giờ ghi đúng cấu hình đã dùng: `hidden_state_layer: 18`, `max_epochs: 100`, `normalize_hidden_states: true`, `blank_bias_init: 3.0`. Trước đó file này để `max_epochs: 30` và không ghi lớp 18, nên không tái tạo được kết quả đã báo cáo.

## Thiết lập

- Dữ liệu, fold và nhãn giữ nguyên: 4 speaker tiếng Việt của L2-ARCTIC (HQTV, PNV, THV, TLV), 466 utterance hợp lệ, 4 fold LOSO × 3 seed (42, 52, 62).
- Encoder: XLS-R 300M đóng băng, revision `1a640f32ac3e39899438a2931f9924c02f080a54`, lớp 18. Feature cache dùng lại, report SHA-256 `0fa2385f0cf959bf7880ee4e08361f5550c2a8bfede86cd2e80f19491310297b`.
- M3 được train qua `asa_m3.cached_training.train_cached` và cổng kiểm tra `_prepare_verified_folds`, với config trên; chỉ các đường dẫn cục bộ được ghi đè.
- Không có lượt nào bị sập; best epoch từ 4 đến 15.
- M4 dùng `asa-m4 evaluate-loso` với `configs/real_m2.yaml`. Posterior M3 được xuất từ feature cache cùng LayerNorm và head của từng checkpoint. Input manifest SHA-256 `c55141752f3e919dbbe52af1f4b25f0dd7ed081542543868e083c8430e9f3174`; gold SHA-256 `7b29dfa77a280ffbe549939b77fbda61f1d9faa6f3bc54ca66dc1158d5735932`.
- Hash 12 checkpoint mới được ghim trong `CHECKPOINT_SHA256` của `modules/m4/src/asa_m4/evaluation/loso_runner.py`.

## M3: held-out PER

| | 08/12 (không LayerNorm) | 10/12 (LayerNorm + bias blank) |
|---|---:|---:|
| Mean qua 12 lượt | 26,82% ± 1,20 | **24,35% ± 1,64** |
| Micro trên 43.212 phone | 26,78% | **24,27%** |
| Substitution / deletion / insertion | 6.782 / 2.609 / 2.182 | 6.183 / 2.796 / 1.509 |

Theo speaker giữ lại (mean ± SD qua ba seed):

| Speaker | 08/12 | 10/12 |
|---|---:|---:|
| HQTV | 27,66% ± 0,57 | 25,26% ± 0,76 |
| PNV | 26,07% ± 0,93 | 22,23% ± 0,78 |
| THV | 27,81% ± 0,99 | 26,20% ± 0,19 |
| TLV | 25,72% ± 0,42 | 23,72% ± 0,60 |

PER giảm ở cả bốn speaker, chủ yếu nhờ ít substitution và insertion hơn; deletion tăng nhẹ.

## M4: phát hiện lỗi phát âm

Để tách tác động của hai commit, M4 được chạy hai lần bằng code hiện tại: một lần trên 12 checkpoint cũ, một lần trên 12 checkpoint mới.

| `auto`, OP1 | 08/12 đã báo cáo | Code mới, checkpoint cũ | Code mới, checkpoint mới |
|---|---:|---:|---:|
| ROC-AUC | 0,8780 ± 0,0140 | 0,8780 ± 0,0140 | **0,8997 ± 0,0088** |
| PR-AUC | 0,7032 ± 0,0313 | 0,7032 ± 0,0313 | **0,7347 ± 0,0255** |
| Coverage | 0,7959 ± 0,0443 | 0,7959 ± 0,0443 | 0,8020 ± 0,0424 |
| Selective F1 | 0,7701 ± 0,0463 | 0,7701 ± 0,0463 | **0,8080 ± 0,0409** |
| Forced F1 | 0,6841 ± 0,0362 | 0,6841 ± 0,0362 | 0,6987 ± 0,0352 |
| AURC | 0,0829 ± 0,0048 | 0,0830 ± 0,0048 | **0,0580 ± 0,0059** |
| FAR | 0,3322 ± 0,0450 | 0,3322 ± 0,0450 | 0,3543 ± 0,0431 |
| FRR | 0,0869 ± 0,0120 | 0,0869 ± 0,0120 | **0,0625 ± 0,0086** |

- Bản sửa AURC của `8a61050` chỉ đổi AURC ở chữ số thứ tư; các chỉ số khác giữ nguyên.
- Toàn bộ phần cải thiện đến từ checkpoint M3 mới.
- FAR tăng khoảng 2 điểm: ở OP1 M4 báo lỗi oan ít hơn (FRR giảm) nhưng bỏ sót nhiều lỗi thật hơn một chút.

Các method và operating point khác (code mới, checkpoint cũ → checkpoint mới):

| | Selective F1 | PR-AUC | AURC | FRR | ECE |
|---|---|---|---|---|---|
| `auto` OP2 | 0,7684 → 0,8124 | 0,7032 → 0,7347 | 0,1095 → 0,0665 | 0,0816 → 0,0509 | 0,0866 → 0,0620 |
| `platt` OP1 | 0,7645 → 0,8047 | 0,7032 → 0,7347 | 0,1476 → 0,1063 | 0,0951 → 0,0683 | 0,0633 → 0,0433 |
| `isotonic` OP1 | 0,7858 → 0,8266 | 0,7032 → 0,7347 | 0,1304 → 0,0886 | 0,0787 → 0,0556 | 0,0856 → 0,0629 |

Theo speaker giữ lại (`auto`, OP1, mean qua ba seed), checkpoint cũ → mới:

| Speaker | Selective F1 | Forced F1 | PR-AUC | FRR |
|---|---|---|---|---|
| HQTV | 0,799 → 0,830 | 0,731 → 0,740 | 0,735 → 0,755 | 0,099 → 0,070 |
| PNV | 0,698 → 0,748 | 0,635 → 0,652 | 0,658 → 0,694 | 0,094 → 0,059 |
| THV | 0,767 → 0,799 | 0,677 → 0,697 | 0,702 → 0,743 | 0,081 → 0,070 |
| TLV | 0,816 → 0,856 | 0,693 → 0,705 | 0,718 → 0,747 | 0,074 → 0,051 |

## Giới hạn

Các con số trên chỉ mô tả 4 speaker và tập câu đã lọc; không nên trình bày chúng như hiệu năng chung của hệ thống.

1. **Chỉ có 4 speaker, cùng một L1.** Mỗi fold chỉ có một speaker test, nên mean ± SD mô tả 12 lượt này chứ không phải khoảng tin cậy cho người học tiếng Việt nói chung. Chưa có kiểm chứng trên speaker, L1, thiết bị hay điều kiện thu âm khác.
2. **22,3% câu bị loại (134/600).** Lý do loại là nhãn không chắc chắn: 159 phone có dấu `*` và 3 marker `err`. Tỷ lệ loại theo speaker: HQTV 24,7%, PNV 16,7%, THV 26,7%, TLV 21,3%. Những câu này có thể là phần khó nhất, nên PER và các chỉ số M4 trên tập còn lại có thể lạc quan hơn hiệu năng trên toàn bộ dữ liệu.
3. **Calibration M4 dùng speaker M3 đã thấy khi train.** Trong mỗi lượt, dữ liệu dev để calibration là các speaker còn lại, vốn cũng là speaker train của checkpoint M3 đó. Ngưỡng và xác suất calibration vì vậy có thể lệch so với speaker hoàn toàn mới.
4. Nhãn chuẩn của M4 phụ thuộc G2P của M2 và căn chỉnh minimum-edit, như đã nêu trong báo cáo ngày 08/12.
5. Cấu hình (LayerNorm, bias blank, lớp 18) được chọn bằng các thí nghiệm trên chính 4 speaker này, nên có rủi ro chọn cấu hình theo tập test. Bias blank được chọn để chặn lượt sập, không phải để giảm PER; LayerNorm được đánh giá trên cùng 12 lượt.

## Chưa làm

- ~~Artifact calibration và checkpoint của demo chưa được thay.~~ Cập nhật 14/12: demo đã dùng cặp LayerNorm (checkpoint `c1d42f62…` = fold HQTV, seed 42, lớp 18; calibration `cal-449d92dca1ff` ghi cùng checkpoint đó trong scope). Lượt chạy demo báo `calibration.scope.status: verified`. Xem [báo cáo độ trễ demo](demo_latency_sentence_split_2026-12-14.md).
- Kiểm chứng ngoài trên 20 speaker L2-ARCTIC không phải tiếng Việt: xem [báo cáo riêng](m3_m4_external_l2arctic_2026-12-10.md).
- Như lần trước, audio, TextGrid, feature cache, checkpoint, posterior và manifest đầu vào không được commit.
