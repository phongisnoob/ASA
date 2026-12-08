# Paper #1: chẩn đoán PER của M3

Ngày chạy: 2026-12-07. Trạng thái: hoàn tất bước 1–4; bước 5 dừng vì thiếu bảng ánh xạ Prompt 4; bước 6 không chạy theo yêu cầu dừng đó.

## Nguồn và phạm vi

Các history, checkpoint metadata, manifest và audio dùng cho thí nghiệm nằm trong thư mục dữ liệu cục bộ bên ngoài monorepo; không có kết nối Drive để đọc trực tiếp. Tôi không thay checkpoint lịch sử trong thư mục đó. Trọng số XLS-R đã ghim revision `1a640f32ac3e39899438a2931f9924c02f080a54`. Mọi đầu ra thí nghiệm mới và cache nằm trong `.tmp/` bị Git bỏ qua. Báo cáo này chỉ lưu số tổng hợp và mã speaker giả danh; không lưu audio, metadata từng utterance hay thông tin sinh viên.

## 1. PER được tính như thế nào

Tham chiếu là chuỗi actual phones đã được xác minh từ chú giải tay L2-ARCTIC (`verified_actual_phones=true`, provenance `l2arctic_manual_annotation`). Đây không phải chuỗi từ điển hay kết quả căn chỉnh cưỡng bức M2. Bộ giải mã lấy argmax theo từng khung, gộp các lớp giống nhau liền kề rồi bỏ blank ID 0. Blank ngắt đoạn lặp: `A, blank, A` giải mã thành `A, A`.

Đếm lỗi bằng Levenshtein trên hai chuỗi phone: thay thế `S`, xóa `D` (phone tham chiếu không có trong dự đoán), chèn `I` (phone dự đoán không có trong tham chiếu). Đồng hạng ưu tiên đường chéo, rồi xóa, rồi chèn. `PER = 100 × (S + D + I) / Nref`.

Ví dụ tính tay: tham chiếu `[A, B, B, C]`, dự đoán `[A, B, D, C]`; có `S=1, D=0, I=0, Nref=4`, nên `PER=25%`.

Kết quả tái tính cho cùng checkpoint fold 1 / seed 42:

| Split | S | D | I | Nref | PER |
|---|---:|---:|---:|---:|---:|
| Train | 450 | 5.453 | 1 | 9.556 | 61,78% |
| Validation | 81 | 767 | 1 | 1.351 | 62,84% |
| Test | 179 | 2.174 | 0 | 3.497 | 67,29% |

PER cao đã xuất hiện trên train, nên nguyên nhân không chỉ là tổng quát hóa kém. Xóa chiếm phần lớn lỗi: 5.453/9.556 phone tham chiếu trên train và 2.174/3.497 trên test bị xóa. Bản chẩn đoán lưu cục bộ cũng cho thấy blank là argmax ở 91,1% khung train và 91,4% khung validation; độ dài giải mã chỉ bằng 39,5% và 38,7% độ dài tham chiếu tương ứng. Điều này phù hợp với hiện tượng đầu CTC phát blank quá nhiều. Tăng epoch giúp nhưng không giải quyết đủ vấn đề ở biểu diễn mặc định; xem bước 2 và bước 4.

## 2. Hội tụ và lượt chạy 100/300 epoch

Bảng dưới lấy `best_epoch`, `max_epochs` và PER tốt nhất từ `history.jsonl` cùng `checkpoint_metadata.json` của 12 lượt lịch sử và các lượt chạy mới. Bảy trong 12 lượt lịch sử đạt giới hạn 30 epoch.

| Speaker giữ lại | Seed | Lịch sử: best/max | 100: best/max, val PER | 300: best/max, val PER |
|---|---:|---:|---:|---:|
| HQTV | 42 | 30/30 | 39/100, 56,03% | 39/300, 56,03% |
| HQTV | 52 | 30/30 | 58/100, 54,40% | 58/300, 54,40% |
| HQTV | 62 | 30/30 | 43/100, 54,92% | 43/300, 54,92% |
| PNV | 42 | 30/30 | 44/100, 53,29% | 44/300, 53,29% |
| PNV | 52 | 30/30 | 46/100, 58,74% | 46/300, 58,74% |
| PNV | 62 | 27/30 | 54/100, 58,74% | 54/300, 58,74% |
| THV | 42 | 26/30 | 26/100, 60,64% | 26/300, 60,64% |
| THV | 52 | 30/30 | 55/100, 61,64% | 55/300, 61,64% |
| THV | 62 | 29/30 | 53/100, 66,69% | 53/300, 66,69% |
| TLV | 42 | 30/30 | 46/100, 50,61% | 46/300, 50,61% |
| TLV | 52 | 28/30 | 39/100, 57,86% | 39/300, 57,86% |
| TLV | 62 | 28/30 | 41/100, 54,60% | 41/300, 54,60% |

Không lượt nào trong nhóm 100/300 chạm giới hạn; early stopping kết thúc sau 31–63 epoch. Với cả 12 cặp seed/fold, đường validation PER theo epoch của cấu hình 100 và 300 trùng nhau; tăng giới hạn lên 300 không cải thiện validation. Chọn cấu hình 100 cho các so sánh tiếp theo chỉ dựa trên validation.

![Đường cong validation PER theo speaker giữ lại, trung bình trên các seed còn chạy ở từng epoch](paper1_m3_baseline_validation_curves.png)

Dữ liệu đường cong tổng hợp theo epoch nằm ở [CSV validation curves](paper1_m3_baseline_validation_curves.csv). Số seed đang chạy được ghi ở từng epoch; đường 100 và 300 có cùng validation PER.

**THV riêng.** Lượt lịch sử seed 42/52/62 có validation PER `60,64/75,96/77,34%`; kết quả test lịch sử người dùng cung cấp là `66,15/80,35/81,29%`. Trên train và validation, chênh lệch seed cũng đã hiện diện, nên không chỉ do test. Khi tăng giới hạn epoch, seed 52 và 62 cải thiện validation xuống `61,64%` và `66,69%` ở epoch 55 và 53; seed 42 vẫn tốt nhất tại epoch 26 với `60,64%`. Như vậy giới hạn 30 epoch góp phần vào chênh lệch cũ, nhưng còn biến thiên theo seed khoảng 6,05 điểm giữa các lượt 100/300. Tôi không mở test cho các lượt 100/300.

## 3. 134 utterance bị loại

Toàn bộ 600 bản chú giải tay cho bốn speaker cho thấy 466 utterance đủ điều kiện và 134 bị loại. Cả 134 được gộp dưới lý do `Uncertain or noncanonical perceived phone`. Trong 134 utterance có 162 annotation event bị từ chối: 159 nhãn phone có dấu `*` và 3 nhãn `err`.

| Speaker giả danh | Giữ lại | Bị loại | Tỷ lệ bị loại |
|---|---:|---:|---:|
| HQTV | 113 | 37 | 24,7% |
| PNV | 125 | 25 | 16,7% |
| THV | 110 | 40 | 26,7% |
| TLV | 118 | 32 | 21,3% |
| **Tổng** | **466** | **134** | **22,3%** |

Config bật `reject_unknown_phones`, `reject_canonical_only_labels` và `reject_uncertain_labels`. Parser hiện tại loại `*` và `err` trực tiếp; trong source tôi không thấy `reject_uncertain_labels` được đọc. Log gộp lý do nên không thể quy 134 utterance thành số riêng cho từng cờ. Danh sách từng utterance với speaker/sample pseudonym và lý do được giữ cục bộ tại [excluded list](../../.tmp/paper1_per_diagnosis_20261207_excluded.local.csv), không đưa vào commit vì quy tắc repo cấm commit metadata.

Việc loại nhãn không chắc chắn có khả năng chọn lọc các trường hợp khó hoặc có lỗi phát âm. Vì vậy PER trên 466 utterance có thể thấp hơn PER nếu có nhãn vàng đáng tin cậy cho toàn bộ 600. Không thể định lượng độ lệch nếu không có actual-phone tham chiếu đã xác minh cho 134 câu bị loại.

## 4. Thử các lớp XLS-R trung gian

Đã thêm tùy chọn `hidden_state_layer` (chỉ số transformer 1-based) để lấy hidden state trung gian với `output_hidden_states=True`. Giá trị mặc định `None` vẫn đi qua `last_hidden_state` như trước. Cache và checkpoint thử nghiệm ghi lớp, nhãn `experimental` và fingerprint riêng; hợp đồng 40 lớp và `contracts/` không đổi. Test mới dùng encoder giả và dữ liệu synthetic, không nạp mô hình thật.

Trước khi trích, 88.834 frame × 1.024 chiều × float32 tương đương 363.864.064 byte, tức 363,86 MB (347,01 MiB) mỗi lớp dạng tensor thô. Cache thực tế sau nén nằm trong khoảng 338,50–342,17 MB/lớp. Cả bảy cache có đủ 466 utterance và không có mục lỗi.

Validation PER dưới đây là trung bình trên 12 fold/seed (4 fold × 3 seed), kèm độ lệch chuẩn quần thể. Cột theo speaker là trung bình trên ba seed và chỉ dùng để mô tả validation.

| Lớp | Val PER, mean ± SD | HQTV | PNV | THV | TLV | Cache thực tế (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 46,94 ± 23,52 | 46,66 | 48,46 | 29,15 | 63,49 | 338,69 |
| 9 | 33,74 ± 19,89 | 42,39 | 26,46 | 23,53 | 42,57 | 339,18 |
| 12 | 29,61 ± 15,54 | 24,70 | 45,34 | 24,86 | 23,53 | 339,30 |
| 15 | 33,51 ± 20,30 | 41,82 | 27,38 | 22,77 | 42,05 | 339,20 |
| **18** | **23,48 ± 1,39** | **24,28** | **25,01** | **22,49** | **22,14** | **339,02** |
| 21 | 27,54 ± 1,77 | 27,66 | 29,60 | 27,77 | 25,13 | 338,50 |
| 24 | 57,35 ± 4,15 | 55,12 | 56,93 | 62,99 | 54,36 | 342,17 |

Chọn lớp 18 chỉ theo validation PER thấp nhất. Cache đặc trưng đã trích xuất trước khi chia fold cho cả 466 utterance bằng encoder đóng băng; bước trích xuất chỉ đọc audio, không đọc nhãn phone. Sau khi khóa lựa chọn, đánh giá test cho 12 checkpoint lớp 18 đúng một lần. Lần chạy lại toàn encoder trên GPU dừng do lỗi CUDA `misaligned address`; lượt CPU đầy đủ được dừng trước khi tạo dự đoán vì chưa sinh đầu ra. Kết quả test hợp lệ dưới đây được tính từ cache hidden-state lớp 18 đã dùng lúc huấn luyện và linear CTC head từng checkpoint. Trước khi tính, runner xác minh fingerprint cache, layer, revision, SHA-256 cache, audio và checkpoint. Greedy decoding và hàm PER là cùng code đã kiểm tra ở bước 1. Không dùng kết quả test để chọn lớp.

| Speaker giữ lại | Seed 42 | Seed 52 | Seed 62 | Test PER, mean ± SD qua seed |
|---|---:|---:|---:|---:|
| HQTV | 27,80% | 26,91% | 28,28% | 27,66 ± 0,57% |
| PNV | 27,04% | 24,82% | 26,35% | 26,07 ± 0,93% |
| THV | 27,18% | 27,06% | 29,21% | 27,81 ± 0,99% |
| TLV | 25,17% | 25,79% | 26,21% | 25,72 ± 0,42% |
| **Trung bình 12 lượt** |  |  |  | **26,82 ± 1,20%** |

PER micro gộp 12 lượt test là 26,78% (`S=6.782, D=2.609, I=2.182, Nref=43.212`).

## 5. Mô hình có sẵn và điều kiện dừng

Không tìm thấy bảng ánh xạ “Prompt 4” trong repo hiện tại. Repo có mapping M2 tổng quát từ eSpeak IPA sang ARPAbet nhưng không thể xác nhận đó là bảng Prompt 4, nên tôi không thay thế bằng mapping tự đoán. Theo yêu cầu, dừng tại bước này: chưa tải/chạy `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, chưa quy đổi dự đoán, và khối lượng âm không ánh xạ được là **chưa đo**. Việc mô hình A từng thấy L2-ARCTIC trong huấn luyện cũng **chưa xác minh**.

### Bước 6 chưa chạy

Chưa lập bảng so sánh A/B, chưa tính 10 cặp nhầm lẫn phổ biến nhất và chưa khuyến nghị chọn A hay B. PER không thay thế tiêu chí F1 đối chiếu chuyên gia; hiện cũng chưa có kết quả so sánh mô hình A theo đúng mapping. Cần cung cấp bảng Prompt 4 để tiếp tục bước 5–6. Khuyến nghị cuối cùng thuộc về nhóm nghiên cứu.

## Lệnh chạy lại và trạng thái kiểm tra

- Huấn luyện/validation các lớp trung gian: `python .tmp\paper1_per_diagnosis_20261207_train_layers_seedfix.py` (dùng dữ liệu và checkpoint cục bộ bên ngoài monorepo; tạo đầu ra dưới `.tmp/`).
- Đánh giá test lớp 18 từ cache đã fingerprint: `python .tmp\paper1_per_diagnosis_20261207_eval_cached.py`.
- Đường cong baseline 30/100/300 được tổng hợp từ history cục bộ vào CSV và PNG liên kết ở trên.
- Test lớp 18 dùng cache đã fingerprint để tránh chạy lại encoder. Các lượt CUDA/CPU toàn encoder không tạo báo cáo test hoàn chỉnh; báo cáo test được tạo từ hidden states cache và head checkpoint.
- Test code sau cùng: `python -m pytest modules/m3/tests -q -rs` — **44 đạt, 7 bỏ qua, 0 lỗi**. Bảy test bỏ qua cần archive/manifest/audio ngoài repo hoặc checkpoint XLS-R thật.
- `python -m compileall -q modules/m3/src/asa_m3 modules/m3/tests` hoàn tất, exit code 0. `git diff --check` hoàn tất, exit code 0; Git chỉ in cảnh báo quy ước LF/CRLF cho một số file.
- Không có file audio, metadata từng utterance, cache hoặc trọng số nào được thêm vào commit.

## Phát hiện ngoài phạm vi, chưa sửa

- README gốc trỏ tới `modules/m3/docs/m3_vietnamese/README.md`, nhưng README M3 hiện có trong nhánh là `modules/m3/docs/m3_stage1/README.md`.
- Cờ `reject_uncertain_labels` đang có trong config nhưng không được tham chiếu trong code nguồn đã kiểm tra; không sửa trong phạm vi nhiệm vụ.
