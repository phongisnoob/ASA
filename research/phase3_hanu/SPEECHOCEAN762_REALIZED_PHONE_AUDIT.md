# Kiểm tra trường "âm thực đọc" của speechocean762

Ngày 2026-12-31. Rà soát do lead (AI) thực hiện trên metadata và tài liệu. **Không phải phản biện của con người. Không tải file dữ liệu nào.**

Nhãn: **[V]** tự kiểm tra ở nguồn gốc · **[P]** bài báo · **[C]** tính lại · **[?]** chưa rõ.

## Kết luận

**Trường này có thật và dùng được cho chẩn đoán lỗi, nhưng không mở ra hướng nghiên cứu mới.** Ít nhất ba bài đã dùng đúng trường này để đánh giá phát hiện và chẩn đoán lỗi. Nó chỉ đáng dùng làm **tập đối chiếu phụ** cho một nghiên cứu khác, và hiện chưa nghiên cứu nào cần. **Khuyến nghị: chưa cần tải.**

## 1. Trả lời từng câu hỏi

| | Câu hỏi | Trả lời |
|---|---|---|
| 1 | File nào chứa? | `resource/scores.json`, theo [README](https://github.com/jimbozhang/speechocean762#the-mispronunciations-block) và một ví dụ người dùng dán ở [issue 11](https://github.com/jimbozhang/speechocean762/issues/11) [V]. **Không** nằm ở `scores-detail.json`, file có điểm riêng của năm chuyên gia [V] |
| 2 | Lưu gì? | Với từng âm lỗi: `canonical-phone`, `index`, `pronounced-phone` (âm nghe được, tập âm CMU). `R*` là "gần giống R nhưng không hẳn"; `<unk>` là không nhận ra [V] |
| 3 | Mọi câu đều có? | Không. Chỉ âm có **điểm trung bình dưới 0,5** [V] |
| 4 | Phân biệt được loại lỗi? | Thay âm, bỏ âm, âm lệch (`*`), không nhận ra: có [P]. **Thêm âm: không** [P] |
| 5 | Gắn với năm cột điểm? | **Không.** Mỗi âm chỉ có một nhãn âm thực đọc, không rõ của ai và chốt thế nào [V: README không nói] |
| 6 | Đánh giá chẩn đoán độc lập được không? | Được, nhưng hạn chế: không đo được bất đồng giữa người gán về âm thực đọc |
| 7 | Quyền dùng? | Mâu thuẫn, xem mục 3 |
| 8 | Khác bản trên máy? | Có, xem mục 2 |
| 9 | Có giúp kế hoạch ASA không? | Ít. Người nói là người Quan Thoại, không phải người Việt |

## 2. So phiên bản

So mã băm Git của bản trên máy với bản chính thức, không tải file [C]:

| File | Kết quả |
|---|---|
| `scores-detail.json`, từ điển, danh sách câu và người nói | Trùng từng byte |
| `scores.json` | **Khác**: 9.424.212 byte trên máy, 9.755.534 byte ở bản chính thức |
| `README.md` | Khác |
| Audio | Cùng 5.245 file; chưa so nội dung |

Lịch sử `scores.json` [V]: trường mới thêm ngày 2021-09-08, sửa ký hiệu âm ngày 2024-07-16.

## 3. Độ lớn và giấy phép

**Số lỗi có âm thực đọc:**

| Loại (theo [Yan và cộng sự, Bảng II](https://arxiv.org/abs/2510.04956)) [P] | Train | Test |
|---|---|---|
| Thay âm | 914 | 593 |
| Bỏ âm | 450 | 396 |
| Không thuộc tập âm | 488 | 332 |
| Đúng âm nhưng nặng giọng | 136 | 89 |
| **Tổng** | 1.988 | 1.410 |

Tổng là 3.398. Đếm độc lập trên bản cũ được **3.403** âm dưới 0,5 điểm, từ 162/250 người và 961/5.000 câu; chỉ 63 người có từ 5 lỗi [C]. Hai con số gần khớp.

**Chọn lọc:** cả 3.403 âm này đều bị đa số chuyên gia chấm 0. Nhưng có 4.489 âm bị đa số chấm 0, nên khoảng **24% lỗi theo đa số không có âm thực đọc** [C]. Đó là các lỗi mà chuyên gia ít nhất trí hơn.

**Giấy phép:** [OpenSLR](https://www.openslr.org/101/) ghi CC BY 4.0; [Hugging Face](https://huggingface.co/datasets/mispeech/speechocean762) ghi Apache-2.0; repo GitHub **không có file giấy phép** [V]. Nên theo CC BY 4.0 và ghi nguồn, vì đó là nơi phát hành ban đầu. Trước khi công bố, nên hỏi tác giả.

## 4. Ai đã dùng

| Bài | Dùng thế nào | Đã đọc |
|---|---|---|
| [Chao & Chen, NAACL 2025](https://aclanthology.org/2025.naacl-long.98/) | Phát hiện và chẩn đoán, 46 ký hiệu âm | Phần dữ liệu |
| [JCAPT, 2025](https://arxiv.org/abs/2506.19315) | Phát hiện và chẩn đoán, 39 âm cộng `<del>`, `<unk>` | Phần dữ liệu |
| [MuFFIN, 2025](https://arxiv.org/abs/2510.04956) | Phát hiện và chẩn đoán, thống kê ở mục 3 | Phần dữ liệu |

Các bài trên không nêu ai gán âm thực đọc và độ đồng thuận của nhãn đó, trong những phần đã đọc.

## 5. Phiếu xin phép tải (chỉ dùng nếu bạn quyết định cần)

| Mục | Nội dung |
|---|---|
| File | `resource/scores.json`, **một file** |
| Nguồn | `https://raw.githubusercontent.com/jimbozhang/speechocean762/1312cb5b0034592ebfa7ab0b6f1b1621d499d7c5/resource/scores.json` |
| Dung lượng | 9.755.534 byte (khoảng 9,3 MiB) |
| Kiểm tra | Mã blob Git SHA-1: `140a5d351e9354c78ab4d70d790151e191b4728e` |
| Giấy phép | CC BY 4.0 theo OpenSLR; phải ghi nguồn |
| Vì sao cần | Là file duy nhất có âm thực đọc |
| Phần nhỏ hơn có đủ không? | Không có file nhỏ hơn. Audio, `scores-detail.json` và danh sách người nói **đã có** trên máy, không cần tải lại |
| Lưu ở đâu | Thư mục mới cạnh bản cũ, không ghi đè |

**Chưa tải. Đang chờ bạn đồng ý rõ ràng.** Không tải thì các kết luận của giai đoạn 3 không đổi.
