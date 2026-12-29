# 01. Audit repo, dữ liệu và thí nghiệm HANU

Ngày 2026-12-29. Gốc: `origin/asa-full` tại `137aebc`.

## 1. Branch

| Branch | So với `asa-full` | Quyết định |
|---|---|---|
| `feat/hanu-full-finetune` (`d5c3f02`) | ahead 1, behind 67, gốc chung `c55e62e` | Chỉ đọc, không merge |
| `main` | 3 commit riêng, không có gốc chung | Bản M2 ban đầu, không cần gì thêm |

Commit HANU chỉ thêm 49 file dưới `experiments/hanu-full-ft/`. `modules`, `apps`, `contracts`, `tools`, `tests`, `docker` giống hệt nhau giữa `c55e62e` và `137aebc`, nên code HANU không xung đột API với code hiện tại. Phần đáng lấy về sau: chia theo người nói, kiểm tra leakage, `pseudo_labels`, bootstrap ghép cặp, luật lùi OP2, `ws6_human_iaa.py`. Không lấy: notebook, đường dẫn cứng, đoạn thay hàm M4 lúc chạy.

## 2. Hệ thống hiện tại tính cái gì

- Hệ phát hiện và chẩn đoán lỗi (MDD). Không có điểm 0–100, và code chủ động phủ nhận việc đó (`modules/m4/src/asa_m4/pipeline.py:428`).
- `log_margin` là hiệu log posterior giữa âm đích và âm cạnh tranh mạnh nhất. Nó không phải xác suất. Với DirectMDHead, cột cùng tên lại chứa **âm của logit** (`scripts/multidataset/ablate_single_encoder.py:376`), nên không được trộn hai hệ.
- `p_error` chỉ có khi M4 chọn Platt hoặc isotonic. Chế độ `auto` thường chọn ngưỡng, nên phần lớn ô không có xác suất và không tính được ECE.
- `uncertain` đang gộp nhiều nguyên nhân: thiếu calibration, điểm nằm sát ngưỡng, điểm mâu thuẫn với chuỗi CTC, và không xác định được loại lỗi. Paper phải tách các nguyên nhân này.

## 3. Nhãn của người

| Corpus | Người nói | Nhãn | Giới hạn |
|---|---|---|---|
| L2-ARCTIC | 24, trong đó 4 người Việt | Âm thực đọc, thay/bỏ/thêm | Tập 6 người chuẩn chỉ có 1 người Việt (TLV) |
| GMU | 11 người Việt dùng được | Phiên âm IPA; lỗi do dự án **suy ra** khi ánh xạ sang 39 âm | Không phải nhãn lỗi của chuyên gia; 4 câu |
| EpaDB | 50, L1 Tây Ban Nha (Argentina) | Âm thực đọc; bài báo còn có điểm nativeness 1–5 mỗi câu | Chưa kiểm tra bản đang dùng có điểm này không |
| speechocean762 | 250, L1 Quan Thoại | Điểm chuyên gia mức âm, từ, câu | Không đại diện người Việt |
| HANU | 158 người Việt | **Không có** nhãn âm vị, không có điểm | 455.175 âm là canonical từ MFA, không phải nhãn |

Tổng cộng có **15 người Việt** có dữ liệu âm vị do người tạo, thuộc hai loại nhãn khác nhau.

Hai gói gán nhãn HANU (40 và 48 bản thu) có 0 file đã gán. Chưa có nhãn hợp lệ nào. Gói 40 bản thu là đúng 20 người test; gói 48 bản thu gồm 6 người cal và 18 người train.

## 4. HANU-Test

Có hai cách chia mâu thuẫn. Bảng đếm số người nói:

| Cách chia cũ (95/28/35) | Train mới (110) | Cal mới (24) | Test mới (24) |
|---|---|---|---|
| Train | 81 | 11 | 3 |
| Cal | 18 | 9 | 1 |
| Test | **11** | **4** | 20 |

- Test cũ không dùng được cho các cấu hình B, C, D, L.
- 20 người đăng ký trước (P1S01–P1S20) nằm trong test ở cả hai cách.
- Đầu ra mô hình trên HANU-Test (tỷ lệ báo lỗi, không có nhãn) **đã được xem** ít nhất ba lần. Từ nay khóa được, nhưng không được viết "chưa từng thấy".

**Quyết định:** dùng cách chia 110/24/24. Tập test chính là 20 người P1S01–P1S20; 4 người còn lại là phụ.

## 5. Leakage và trùng văn bản

Audit theo ID và SHA-256 báo 0 vi phạm về người nói. Nhưng **văn bản thì trùng nhiều** giữa tập đánh giá và tập train có nhãn:

| Tập | Câu trùng |
|---|---|
| eval_600 | 150/153 |
| L2-ARCTIC 6 người | 249/304 |
| EpaDB test | 59/61 |
| GMU | 0/4 |

TLV có trong cả eval_600 và tập 6 người, nên hai tập này không phải hai lần lặp lại độc lập.

## 6. Thí nghiệm HANU chứng minh được gì

Script: [analysis/speaker_level_and_text_baseline.py](analysis/speaker_level_and_text_baseline.py). Kết quả: [JSON](analysis/speaker_level_and_text_baseline.json). Đây là phân tích thăm dò trên các tập đã được xem trước. Dữ liệu đầu vào là file điểm riêng, không có trong Git.

Hiệu ROC-AUC, trung bình theo người nói [khoảng t 95%], p từ phép đổi dấu chính xác:

| Hiệu | eval_600 (4 người) | GMU (11) | L2-ARCTIC 6 người | EpaDB (10) |
|---|---|---|---|---|
| C − A | +0,016 [0,013; 0,019], p 0,125 | +0,012 [0,009; 0,016], p 0,001 | +0,012 [0,008; 0,017], p 0,031 | +0,012 [0,010; 0,014], p 0,002 |
| C − B (bộ lọc) | +0,008 [0,004; 0,012], p 0,125 | +0,005 [−0,000; 0,010], p 0,061 | +0,002 [−0,002; 0,006], p 0,28 | −0,000 [−0,002; 0,002], p 0,88 |
| C − L (HANU) | +0,004 [0,002; 0,006], p 0,125 | +0,003 [0,000; 0,005], p 0,030 | +0,001 [−0,003; 0,004], p 0,69 | −0,000 [−0,001; 0,001], p 0,95 |

Với 4 người nói, p hai phía nhỏ nhất có thể là 0,125. Các p trên chưa hiệu chỉnh nhiều phép so sánh.

**Điểm phải sửa trước khi dùng lại báo cáo HANU:**

1. **Sai tên backbone.** Student khởi tạo từ `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (`colab_finetune_encoder.py --init espeak`), không phải XLS-R 300M. Chỉ teacher dùng XLS-R 300M đóng băng.
2. **C − B không tách riêng tác dụng của bộ lọc.** Loss nhãn giả chia cho số nhãn còn lại (`ft_model.py`, hàm `step`). C giữ 17,6% âm vị, nên mỗi nhãn của C nặng hơn nhiều so với B; tỷ lệ nhãn lỗi (18,0% so với 5,4%) và tập câu cũng khác. Câu "lọc vùng `uncertain` là cần thiết" chưa có đủ bằng chứng.
3. **C − L không chứng minh thích nghi theo L1.** Chưa có đối chứng nhãn giả xáo trộn và đối chứng giọng không phải người Việt.
4. **Hai teacher không độc lập.** Cả hai dùng chung đặc trưng tầng 18 và chung người nói có nhãn.
5. **Độ chính xác 86% của nhãn lỗi giả** dựa trên 86 âm vị, lấy từ chính tập validation dùng để chọn ngưỡng.
6. Quy tắc chọn epoch đã đổi sau khi xem kết quả test (báo cáo có nêu).

## 7. Lời câu một mình đã đoán được bao nhiêu

Bảng tần suất lỗi theo bộ ba âm, **không nghe audio**. "Cùng âm" chỉ so các cặp có chung âm đích.

| Hệ | eval_600: AUC / cùng âm | GMU: AUC / cùng âm |
|---|---|---|
| Bảng bộ ba âm | 0,854 / 0,778 | 0,752 / 0,605 |
| L | 0,846 / 0,829 | 0,826 / 0,752 |
| C | 0,850 / 0,833 | 0,828 / 0,754 |

Trên eval_600, bảng này có lợi thế: nó học từ 3 người Việt đọc **đúng các câu đó**, còn C không học nhãn của người Việt nào. Khi người nói và văn bản đều mới (GMU), audio hơn, dù bảng ở đó bị thiệt vì nhiều bộ ba âm chưa từng gặp và phải lùi về tần suất của âm. Hai so sánh này chưa có khoảng tin cậy. Kết luận: AUC gộp trên eval_600 không đủ để nói hệ thống "nghe" được lỗi, nên mọi thí nghiệm sau phải có baseline lời câu và AUC cùng âm.

## 8. Kết quả về từ chối trả lời đã có trong repo

- `xai_faithfulness_v2/phase_5_report.md` (EpaDB): thêm bằng chứng XAI không đạt điều kiện đã chốt. Với DirectMD ở mức đặt 80% (độ phủ thật trên test khoảng 84%), báo oan giảm từ 8,0% xuống 0,6–0,8%, nhưng tỷ lệ bắt lỗi giảm từ 73% xuống 22–25%.
- `xai_faithfulness_v2_autonomous/final_report.md`, K4: biết lời câu làm giảm AUGRC, nhưng người mới đọc lại cùng bộ câu.
- `m4_l1_calibration_insertion_confirm_2026-12-14.md`: bộ hiệu chuẩn học trên người Việt, đem dùng cho 20 người L1 khác, có FRR ở OP2 là 0,078 và ECE 0,115. Hiệu chuẩn lại trên **cùng L1** cho 0,040 và 0,013; trên **nhiều L1 khác** cho 0,042 và 0,021. Báo cáo kết luận không cần fit riêng cho từng L1.
- `paper1_tier2/README.md`, WS2: hiệu chuẩn trên EpaDB dev cho FRR 6,0% trên GMU (khoảng tin cậy chứa 5%) và 8,0–10,3% trên speechocean762.

Vậy cả việc từ chối trả lời lẫn việc hiệu chuẩn bị lệch khi đổi tập đều **đã được nghiên cứu trong repo**. Bằng chứng hiện có nghiêng về hướng lệch do tập hiệu chuẩn quá hẹp, không phải do từng L1. Phần chưa làm: chiều ngược lại (từ L1 khác sang người Việt) có đối chứng, từ chối trả lời trên người Việt, và so với lời câu trên văn bản mới.

## 9. Kiểm tra phần mềm

Chạy trên Windows, Python 3.12.10, tại `137aebc`: ruff và mypy đạt; pytest M2 604 đạt/3 bỏ qua, M3 149/8, M4 318/0, `scripts/tests` cùng `tools/tests` 432/2 và 2 xfail, các test còn lại đạt. Chưa chạy: HTTP probe của demo, `docker compose config`, suy luận trên audio thật. Đây là bằng chứng về phần mềm, không phải về hiệu năng mô hình.

## 10. Điều kiện dữ liệu

HANU chỉ dùng cho nghiên cứu và không được chia sẻ lại. Trước khi nộp bài cần có trong tay hồ sơ đồng thuận, đạo đức và điều khoản công bố. Không đưa vào repo này audio, transcript, danh sách người nói hoặc bản thu, hay bản đầy đủ của `splits.json`.
