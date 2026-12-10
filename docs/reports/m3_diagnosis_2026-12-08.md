# Chẩn đoán PER của M3 — 2026-12-08

Nhánh `codex/m3-diagnosis`; mã nguồn đo tại commit `b0146dc`. Dữ liệu L2-ARCTIC, cache, checkpoint M3 và trọng số XLS-R nằm ngoài Git trong thư mục cục bộ; không đưa chúng vào commit. Không đổi `contracts/`, API, hay chọn checkpoint/mô hình cuối.

> Số liệu trong báo cáo này đã được thay bằng [lần chạy lại ngày 10/12](m3_m4_loso_rerun_2026-12-10.md), sau commit `8a61050` và `9baf915`. Giao thức và dữ liệu bên dưới vẫn áp dụng.

## B1. Định nghĩa và tham chiếu PER

PER đang dùng là (100(S+D+I)/N_{ref}), tính bằng khoảng cách Levenshtein trên chuỗi ID phone. Kiểm tra tay trên CMU-39: tham chiếu ([AA, AE, AE, AH]), dự đoán ([AA, AE, AW, AH]) cho (S=1,D=0,I=0,N_{ref}=4), PER (=25%). Test CTC trên đường ([AA,AA,blank,AA,AA,AE,AE]) giải mã thành ([AA,AA,AE]): gộp lặp trước, blank bị bỏ và ngắt lặp. Inventory có 39 phone ID 1–39, blank ID 0; target không được chứa blank hoặc ID ngoài inventory.

**Tham chiếu là phone perceived (nghe thấy), không phải canonical.** Với nhãn tay L2-ARCTIC, parser lấy phone thứ hai trong tag thay thế, phone được chèn trong tag chèn, bỏ tag xóa, và giữ phone của nhãn đúng. Số trọng âm 0/1/2 bị bỏ khi tạo target base-phone. Nhãn có `*`, `err`, hoặc phone không thuộc CMU-39 bị từ chối; không remap âm lạ. Vì vậy PER ở đây đo nhận dạng chuỗi phone perceived trên 466 utterance đủ nhãn.

Trên dự đoán LOSO hiện có: trung bình 12 fold-seed là **70,6047% (SD 5,4276)**; micro theo tổng phone là **70,6216%**; macro lấy trung bình PER của 466 utterance, sau khi trung bình ba seed trong từng utterance, là **70,3870%**. Các phép gộp khác nhau nhẹ.

## B2. Phân bố và mốc tầm thường

Có 466 utterance test duy nhất, mỗi utterance được dự đoán ở ba seed (1.398 dự đoán). PER theo utterance sau khi lấy trung bình ba seed có min/median/max **44,44/70,59/91,92%**; trên 1.398 dự đoán riêng lẻ, min/median/max là **35,71/70,37/100,00%**. Không có dự đoán rỗng (**0/1.398**). Tổng độ dài dự đoán bằng **34,64%** độ dài tham chiếu (median tỷ lệ từng utterance 34,43%).

Trong 43.212 phone tham chiếu có (S=2.266,D=28.247,I=4): deletion chiếm 65,37% số phone tham chiếu, substitution 5,24%, insertion 0,01%. Mô hình thường phát chuỗi ngắn hơn tham chiếu; lỗi không phải do toàn bộ output rỗng.

| Cặp nhầm lẫn substitution | Số lần |
| --- | ---: |
| Z → S | 137 |
| D → T | 76 |
| AH → S | 48 |
| AH → D | 47 |
| M → N | 46 |
| IH → T | 44 |
| IY → IH | 36 |
| AH → F | 35 |
| DH → D | 31 |
| P → B | 27 |

Mốc dự đoán rỗng có PER **100,00%**. Mốc dự đoán phone phổ biến nhất trong tập train (AH, tính riêng trong từng fold) lặp đến độ dài tham chiếu có **89,59% micro PER** (89,63% trung bình bốn fold). Mốc 70,60% tốt hơn hai mốc này trên các utterance đã đo.

## B3. Hội tụ

Các split dùng seed 42, lấy xác định 12% utterance của từng speaker không bị giữ lại làm test cho validation; speaker test không xuất hiện trong train/validation. Split giống hệt giữa cấu hình 30/100/300 epoch theo SHA-256 từng fold. Train dùng seed 42/52/62, tổng cộng 12 fold-seed cho mỗi giới hạn.

| max_epochs | Best validation PER, mean ± SD | best_epoch min / median / max | best_epoch chạm giới hạn | Số epoch thực chạy |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 66,78 ± 5,08% | 26 / 30 / 30 | 7/12 | 30 |
| 100 | 57,35 ± 4,15% | 26 / 45 / 58 | 0/12 | 31–63 |
| 300 | 57,35 ± 4,15% | 26 / 45 / 58 | 0/12 | 31–63 |

Đường validation PER của 100 và 300 epoch bằng nhau ở mọi epoch cho từng fold-seed; chênh lệch loss train tối đa giữa chúng là (4,12\times10^{-7}). Xem [đồ thị loss và PER](m3_diagnosis_2026-12-08_curves.png) và [CSV theo epoch](m3_diagnosis_2026-12-08_curves.csv). Đường là trung bình trên các run còn hoạt động ở epoch đó; CSV ghi số run.

**Không huấn luyện lại trong lượt này:** đủ 12 history/checkpoint cho mỗi mức 30/100/300 đã có tại máy. Lệnh phân tích đã xác minh metadata, số epoch, best_epoch, và SHA-256 split trước khi tổng hợp. Metadata của các run ghi thiết bị `cuda`.

## B4. 134 utterance bị loại

Đã audit 600 TextGrid tay (150 mỗi speaker) cùng audio nguồn. Cả 600 có audio khớp tên, parse thành công; không có interval âm/sai độ dài hoặc vượt thời lượng audio. Phân loại theo lý do loại:

| Lý do | Số utterance |
| --- | ---: |
| Thiếu audio | 0 |
| TextGrid parse/lệch audio/interval không hợp lệ | 0 |
| Phone perceived hợp lệ nhưng ngoài CMU-39 | 0 |
| Quá ngắn/quá dài | 0 lượt bị loại theo tiêu chí thời lượng; cấu hình không đặt min/max duration |
| Không chắc chắn/không canonical (`*`, `err`) | 134 |
| **Tổng loại** | **134** |

162 event nhãn bị từ chối gồm 159 phone có dấu `*` (base phone đều thuộc CMU-39) và 3 marker `err`; một utterance có thể có nhiều event. Theo speaker: HQTV 37/150 (24,7%), PNV 25/150 (16,7%), THV 40/150 (26,7%), TLV 32/150 (21,3%). THV có tỷ lệ loại cao nhất; số này chưa chứng minh nguyên nhân các seed PER test THV cao.

## B5. Quét lớp XLS-R

Mỗi lớp dùng 12 fold-seed, cùng split và CTC head tuyến tính; chọn lớp chỉ theo mean best validation PER. `last_hidden_state` là đường mặc định.

| Biểu diễn | Validation PER mean ± SD |
| --- | ---: |
| Lớp 6 | 46,94 ± 23,52% |
| Lớp 12 | 29,61 ± 15,54% |
| Lớp 15 | 33,51 ± 20,30% |
| **Lớp 18** | **23,48 ± 1,39%** |
| Lớp 21 | 27,54 ± 1,77% |
| Lớp 24 | 57,35 ± 4,15% |
| Mặc định `last_hidden_state` | 57,35 ± 4,15% |

Lớp 18 là lớp có mean validation PER thấp nhất trong sáu lớp đã yêu cầu. Sau khi khóa lựa chọn bằng validation, held-out được tính một lần cho lớp 18 và một lần cho biểu diễn mặc định với cùng giới hạn huấn luyện 100 epoch; kết quả nằm trong bảng B6. Không chọn checkpoint hay mô hình cuối.

## B6. Mô hình eSpeak XLSR-53

Đã chạy suy luận không huấn luyện trên chính 466 utterance test và cùng phone perceived references. Checkpoint `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, revision `2c733782da5604684829819a5eb744c193fe9398`; vocab 392 token, pad/blank ID 0, vocab SHA-256 `d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0`. Mọi phone map được đều dùng đúng CMU-39. `<UNK>` được giữ như một ký hiệu hypothesis không thể khớp với phone tham chiếu; không bỏ hay đoán phone thay thế.

| Mô hình/biểu diễn | HQTV PER | PNV PER | THV PER | TLV PER | Trung bình 4 speaker |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3 mặc định, max 100 (mean 3 seed) | 59,49% | 61,97% | 68,69% | 58,20% | 62,09% |
| M3 lớp 18, max 100 (mean 3 seed) | 27,66% | 26,07% | 27,81% | 25,72% | 26,82% |
| XLSR-53 eSpeak CV fine-tuned | 27,82% | 23,93% | 28,06% | 27,80% | 26,90% |

PER của mỗi speaker là micro trên phone tham chiếu của speaker đó; hai hàng M3 lấy mean trên ba seed. Trung bình 4 speaker là macro giữa speaker. XLSR-53 có 512 token `<UNK>` (HQTV/PNV/THV/TLV: 117/147/106/142) và 0 token điều khiển bị mapping bỏ có chủ ý. Blank bị loại ở bước giải mã CTC. PER micro gộp XLSR-53 là 26,8120% ((S=2.953,D=417,I=492,N_{ref}=14.404)); M3 lớp 18 là 26,7819% và M3 mặc định max 100 là 62,0152%.

## Kết luận định lượng và chưa biết

Trên bốn speaker này, PER 70,60% của M3 chủ yếu đi cùng deletion cao và chuỗi dự đoán chỉ dài 34,64% chuỗi tham chiếu; dự đoán rỗng không xảy ra. Giới hạn 30 epoch góp phần: 7/12 run chọn best_epoch tại biên và validation PER trung bình giảm 9,43 điểm khi cho phép chạy đến 100 epoch. Tuy nhiên mặc định max 100 vẫn có held-out PER 62,09%. Lớp 18 được chọn theo validation cho held-out PER 26,82%; mô hình XLSR-53 đo được macro speaker PER 26,90%. Đây chỉ là kết quả trên bốn speaker và 466 utterance; không chọn mô hình cuối, không tuyên bố độ chính xác tổng quát.

Chưa biết: PER trên 134 utterance không có phone perceived đủ chắc chắn; khả năng trùng lặp dữ liệu của XLSR-53 với L2-ARCTIC; hiệu năng trên speaker/trường ngoài bốn speaker này; và ý nghĩa của các token chưa ánh xạ ngoài 512 `<UNK>` đã quan sát.

## Lệnh, môi trường và kiểm tra

| Lệnh/kiểm tra | Kết quả |
| --- | --- |
| Test tay PER/CTC/inventory/stress bằng `python -c` | Pass: 39 phone, ví dụ PER 25%, blank ngắt lặp; `AA1→AA`, tag perceived lấy phone thứ hai; nhãn lạ/`*` bị từ chối |
| `python -m pytest modules/m3/tests -q -rs` | **44 passed, 7 skipped, 0 failed**. Skip là test tích hợp cần archive/manifest/audio hoặc checkpoint không nằm trong source monorepo |
| `python -c "sys.path.insert(0,'modules/m2/src'); ... pytest.main(...)"` cho test mapping/inventory/G2P | **158 passed, 0 failed**. Lệnh pytest trực tiếp đầu tiên không thu thập test do thiếu `asa_m2` trên sys.path; đã chạy lại với module path |
| Audit bốn archive với `asa_m3.dataset.audit_archive` và so bounds TextGrid/audio | Pass: 600 TextGrid, 466 eligible, 134 excluded; 0 thiếu audio, 0 parse failure, 0 interval lỗi |
| Tổng hợp history/checkpoint 30/100/300 và validation lớp; xuất CSV/PNG | Pass: 36/36 run hội tụ có metadata; 72/72 run của sáu lớp có metadata; split hash khớp |
| `python .tmp/paper1_per_diagnosis_20261207_eval_cached.py` | Pass: 12/12 held-out fold-seed lớp 18 |
| Đánh giá cache CTC mặc định, max 100 | Pass: 12/12 held-out fold-seed; SHA checkpoint/audio/cache được kiểm tra |
| Suy luận Transformers XLSR-53, revision đã ghim | Pass: 466/466 utterance, GPU NVIDIA GeForce RTX 3050 Laptop |
| `git diff --check` | Pass |

Python 3.14.4; PyTorch 2.11.0+cu128; CUDA 12.8; Transformers 4.57.6; NumPy 2.5.2; SciPy 1.18.1; PyYAML 6.0.4; soundfile 0.14.0; pytest 9.1.1; Matplotlib 3.11.2; huggingface_hub 0.36.2; tokenizers 0.22.2. Suy luận và các run cache hiện có ghi `cuda`; không dùng Colab, không cài thêm gói.

## Phê duyệt và phát hiện ngoài phạm vi

Không cần phê duyệt: không sửa schema/API, không khôi phục utterance, không chọn checkpoint/mô hình cuối. Không commit audio, dữ liệu, trọng số hay cache.

Ngoài phạm vi, chưa sửa: cờ `reject_uncertain_labels` có trong YAML nhưng không được đọc trong source; parser hiện từ chối nhãn không chắc chắn vô điều kiện. Hàm phụ `phone_metrics()` dùng `zip(references, hypotheses)` mà không kiểm tra độ dài hai danh sách, nên đầu vào lệch số lượng có thể bị cắt cụt; đường LOSO đang đo không gọi hàm này mà căn chỉnh từng cặp bằng `align_counts`.
