# Ma trận dữ liệu hợp lệ

> Cập nhật 2026-12-31. Quyết định cho từng corpus và detector: [DATASET_CONSTRUCT_VALIDITY_AUDIT.md](../phase2_5/DATASET_CONSTRUCT_VALIDITY_AUDIT.md) mục 5.

Kiểm kê ngày 2026-12-29 từ file nhãn và metadata có trên máy, cùng trang chính thức của từng corpus. Không mở audio hay dữ liệu HANU. Không đưa danh sách theo từng người vào repo. **[V]** đã kiểm ở nguồn gốc, **[R]** chỉ theo ghi chú của repo, **[S]** chỉ từ đoạn trích tìm kiếm.

## 1. Corpus dùng được

| | speechocean762 | L2-ARCTIC v5.0 | EpaDB | GMU (người Việt) |
|---|---|---|---|---|
| **Người nói** | 250 [V] | 24 [V] | 50 [V] | 11 có phiên âm, trong 40 [V] |
| **Mã người nói** | Số; chia chính thức 125/125 | Mã 3–5 chữ | `spkr…`; chia chính thức 30/20 | `vietnamese1`… |
| **L1** | Quan Thoại; 122 người từ 17 tuổi trở xuống | Ả Rập, Quan Thoại, Hindi, Hàn, Tây Ban Nha, Việt; mỗi L1 4 người | Tây Ban Nha (Argentina) | Việt |
| **Loại nhãn** | Điểm 0–2 mỗi âm | Âm thực đọc: thay, bỏ, thêm | Phiên âm hẹp, nhiều biến thể được chấp nhận | IPA hẹp, **không có nhãn lỗi** |
| **Người chấm** | 5 cột điểm, chấm **độc lập** [V]; chưa rõ mỗi cột có là một người cố định | 3 nghiên cứu sinh (bài 2018) [R]; các bản sau không ghi rõ. **Không** gán đôi độc lập | 1 người gán hết; người thứ hai gán 4 câu mỗi người; bản tải về chỉ có 29/50 người nói [V] | 2–4 người, một bản thống nhất [V] |
| **Đồng thuận** | Fleiss kappa 0,48 cho "2 hay thấp hơn", 0,60 cho "0 hay cao hơn" (tự tính, 94.445 âm) | Không công bố. Gán lại 100 câu: FPR 8,38%, F1 có trọng số chẩn đoán 42,25 so với nhãn gốc (N08) | Kappa từng âm 0,07–0,57 (F02) | "Cao", không có số |
| **"Âm đúng" là** | Ít nhất 3/5 cột cho 2 | Nhãn không bị sửa | Trùng một biến thể được chấp nhận. Repo lại so với **một** dạng từ điển | Repo tự suy ra từ IPA |
| **Tỷ lệ lỗi mỗi người** (thấp / giữa / cao) | Theo đa số: 0 / 1,3 / 45%. Trung bình dưới 1,5: 0 / 3,4 / 54%. Dưới 2: 5 / 15 / 71% | 7 / 13 / 27% (nhãn gốc) | 5 / 19 / 34% (repo) | 19 / 25 / 42% |
| **Âm đúng mỗi người** | 160 / 344 / 454 (đa số, âm chấm được). Cả 5 người: 125 / 314 / 446 | 3.698 / 4.328 / 4.586 (nhãn gốc) | **32** / 375 / 784 (repo) | 129 / 164 / 179 |
| **Audio và nhãn** | Có, tải công khai | Có, qua biểu mẫu | Audio và nhãn người 1 có; **nhãn người 2 và nhãn chính thức từng âm chưa có trên máy** | Có |
| **Giấy phép** | [CC BY 4.0](https://www.openslr.org/101/) [V] | [CC BY-NC 4.0](https://psi.engr.tamu.edu/l2-arctic-corpus/) [V] | **Mâu thuẫn:** BY-NC 4.0 (readme), BY-NC-ND 4.0 (README code của tác giả), ODC-BY 1.0 (hồ sơ CONICET) | [CC BY-NC-SA 4.0](http://accent.gmu.edu/howto/) [V] |
| **Vai trò** | **RQ1, RQ2** | Chỉ mô tả | **Không hợp lệ** hiện nay | Chỉ mô tả |

## 2. Văn bản trùng

Không câu nào trùng giữa hai corpus khác nhau (so khớp chính xác sau chuẩn hóa). Số câu đánh giá có văn bản đã nằm trong tập train của detector:

| Detector | L2-ARCTIC, 6 người | EpaDB test | GMU | speechocean762 |
|---|---|---|---|---|
| D1 (`7c19bf8`, mọi fold) | 688/900 | 0/353 | 0 | **0** |
| D2 (Zero-VN 6-spk) | 842/900 | 351/353 | 0 | **0** |

Chia theo người nói **không** sửa được điều này. speechocean762 có 4.947 văn bản khác nhau trên 5.000 câu, nên lời câu gần như không giúp nhận ra người đọc khác.

## 3. Người nói hợp lệ

"Hợp lệ" = detector không train và không chọn tham số trên người đó.

| | speechocean762 | L2-ARCTIC, trừ người Việt | EpaDB | GMU |
|---|---|---|---|---|
| D1 (`7c19bf8`) | 250 | 20 | 50 | 11 |
| D2 (Zero-VN 6-spk) | 250 | 10 | 10 | 11 |
| Cả hai | **250** | **10** | **10** | **11** |
| Đã có điểm cho cả hai | 0 (*) | 10 | 10 | một phần (**) |

(*) D2 chưa chạy trên speechocean762. Bản Zero-VN gốc đã chạy trên 125 người phần test. D1 có posterior, chưa có điểm từng âm.
(**) Có D1 và các cấu hình phái sinh từ D2.

**Cả hai detector:** 250 người dùng được để kết luận, tất cả từ speechocean762. L2-ARCTIC (10) chỉ mô tả; EpaDB (10) không hợp lệ.

**Nếu train chéo lại** thì L2-ARCTIC, EpaDB và GMU cho tối đa 85 người. Chỉ 63 người có từ 200 âm đúng trở lên. Protocol không chọn đường này vì vẫn không đủ công suất cho RQ2.

## 4. Vấn đề phải xử lý

1. **Loại trừ lệch theo người học ở EpaDB.** Repo bỏ 1.718/3.160 câu (54%), từ 17% đến 95% tùy người. Tương quan hạng với tỷ lệ lỗi của người đó là 0,79. Chỉ 153 câu bị bỏ vì `*`/`err`; phần còn lại vì có ký hiệu ngoài bộ 39 âm. Người yếu mất nhiều dữ liệu nhất, nên FRR từng người hiện tại **không dùng được để kết luận**.
2. **L2-ARCTIC có ba quy tắc `*`/`err`** trong repo: tính là lỗi, che âm, hoặc bỏ cả câu. Protocol chọn: che `err`, tính `*` là sai, giữ cả câu.
3. **Kiểm tra annotator của EpaDB** nêu ở giai đoạn 1 chưa làm được, vì nhãn người thứ hai không có trên máy. Bản gốc có cho 29 người, không ai thuộc phần test.
4. **speechocean762 mất âm khi ghép với M2.** Còn 88.250/94.445 âm, trong đó 83.707 đúng (đa số cho 2), 4.002 sai (đa số cho 0) và 541 bị che. 39 câu không căn chỉnh được. Người có từ 1 âm sai: 202; từ 3: 132; từ 5: 95.
5. **speechocean762 đo mức chấp nhận.** Bản đang dùng không có âm thực đọc; bản chính thức mới hơn có trường `mispronunciations`, chưa kiểm tra. Kết quả của nó là "báo oan so với người chấm điểm".

## 5. Corpus không dùng hoặc chưa rõ

| Corpus | Lý do |
|---|---|
| Buckeye (40 người bản ngữ) | Không có khái niệm "sai". Chỉ làm đối chứng; D2 đã train trên 32 người |
| TIMIT (bản ngữ) | Không có trên máy, giấy phép LDC trả phí [S] |
| ISLE (46 người Đức, Ý) | Hợp loại nhãn. Phải mua qua ELRA; giá và điều khoản chưa rõ |
| voisTUTOR 2.0 (16 người Ấn Độ) | Không tìm thấy cách tải hay giấy phép |
| CMU Kids, PEDBench | Trẻ em, không phải L2 điển hình; quyền tải chưa rõ |
| UME-ERJ, LearnerVoice, AESRC, Speak & Improve | Không thấy nhãn lỗi mức âm |
| L2-KSU | Tiếng Ả Rập, không phải tiếng Anh |
| CU-CHLOE | Không công khai [R] |
| HANU | Không có nhãn người. Không hợp lệ cho đến khi gán |

Không tìm thấy corpus tiếng Anh L2 công khai nào khác có nhãn lỗi mức âm. Đây là giới hạn của lần tìm này, không phải bằng chứng là không có.
