# Hướng dẫn gán nhãn âm vị cho paper1 (v1)

Gói gán nhãn gồm 40 bản thu của 20 sinh viên. Mỗi người đọc 2 bài:

- **W1-T3:** 10 câu CMU ARCTIC, giống hệt câu của L2-ARCTIC.
- **W1-T1:** một đoạn văn liền mạch.

Danh sách này được chọn trước, chỉ dựa trên metadata (`select_paper1_annotation.py`, seed 20261215), trước khi xem bất kỳ kết quả mô hình nào. **Không đổi, thêm hay bớt bản thu trong danh sách.**

Quy ước gán nhãn giống hệt phần gán nhãn tay của L2-ARCTIC. Nhờ vậy dữ liệu đi qua đúng bước kiểm tra nhãn mà mô hình đã dùng, và kết quả so sánh trực tiếp được với 4 người nói Việt Nam của L2-ARCTIC.

## Dữ liệu và quyền riêng tư

- Đây là dữ liệu chỉ dùng cho nghiên cứu. Không chia sẻ gói ra ngoài nhóm gán nhãn, không đưa lên kho mã.
- Người nói chỉ có mã `P1S01`…`P1S20`. Không tìm cách xác định họ là ai, và không ghi bất kỳ thông tin cá nhân nào vào nhận xét.

## Công cụ và quy trình

1. Mở Praat (https://www.fon.hum.uva.nl/praat/). Chọn **Open → Read from file** và mở cả `audio/<tên>.wav` lẫn `textgrids/<tên>.TextGrid`. Chọn cả hai rồi bấm **View & Edit**.
2. TextGrid có sẵn hai tầng, sinh tự động từ văn bản mẫu bằng MFA:
   - `words`: **không sửa**.
   - `phones`: âm vị chuẩn (ARPAbet, không có số trọng âm). Ranh giới thời gian chỉ là gợi ý.
3. Nghe từng từ và sửa nhãn tầng `phones` theo bảng bên dưới. Kéo ranh giới nếu âm vị lệch rõ, nhưng không cần căn chính xác từng mili giây.
4. Lưu bằng **File → Save as text file**, vào `annotated/<tên>.TextGrid` (giữ nguyên tên file).
5. Ghi tên người gán nhãn vào cột `annotator` trong `list.csv`. Khi xong, đánh `x` ở cột `done`.

## Cách ghi nhãn trên tầng `phones`

| Trường hợp | Ghi | Ví dụ |
|---|---|---|
| Phát âm đúng | Giữ nguyên nhãn | `TH` |
| Thay âm: đọc thành một âm khác trong bộ ARPAbet | `CPL,PPL,s` | `TH,T,s` (đọc *think* thành *tink*) |
| Thay âm nhưng âm nghe được không thuộc tiếng Anh Mỹ, hoặc lệch giữa hai âm | `CPL,PPL*,s` | `AE,EH*,s` |
| Không nghe rõ là âm gì | `CPL,err,s` | `Z,err,s` |
| Bỏ âm | `CPL,sil,d` | `D,sil,d` (bỏ âm cuối của *played*) |
| Thêm âm | Tạo một khoảng mới ở chỗ bị thêm và ghi `sil,PPL,a` | `sil,AH,a` (đọc *stop* thành *sơ-top*) |

**Bộ âm vị** gồm 39 nhãn ARPAbet:

- Nguyên âm: AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW
- Phụ âm: B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH

Danh sách đầy đủ kèm ví dụ nằm trong README của L2-ARCTIC, mục *Phoneme set*.

## Quy tắc cho các tình huống hay gặp

- **Không đoán.** Chỉ dùng `*` hoặc `err` khi thực sự không chắc. Câu nào có nhãn `*` hoặc `err` sẽ bị loại khỏi phần đánh giá, giống như với L2-ARCTIC. Không bao giờ ép một nhãn chắc chắn để giữ câu lại, vì như vậy làm sai kết quả.
- **Âm cuối bị nuốt** (rất hay gặp ở người Việt: /s, z, t, d, k/ cuối từ):
  - Nếu không có âm nào được phát ra, ghi `CPL,sil,d`.
  - Nếu chỉ có tiếng tắc nhẹ không nhả hơi, ghi đúng (giữ nguyên nhãn), như cách L2-ARCTIC xử lý.
- **Từ bị bỏ cả từ:** ghi `CPL,sil,d` cho từng âm vị của từ đó.
- **Đọc lặp hoặc tự sửa:** chấm lần đọc cuối cùng. Phần đọc thừa trước đó để trong khoảng lặng, không gán nhãn.
- **Đọc sai thành một từ khác** (ví dụ *quiet* → *quite*): gán nhãn theo âm vị của từ mẫu, ghi các thay âm, bỏ âm và thêm âm tương ứng.
- **Ậm ừ, ho, tiếng ồn:** để trong khoảng lặng, không gán nhãn.
- **Trọng âm và ngữ điệu:** không gán nhãn ở tầng này.

## Kiểm tra chéo

- Người gán nhãn thứ hai gán nhãn **độc lập** toàn bộ 8 bản thu của **P1S01–P1S04**: mở TextGrid khởi đầu trong `textgrids/` (không mở bản của người thứ nhất), gán nhãn theo đúng hướng dẫn này và lưu vào `annotated_second/<tên>.TextGrid`. Ghi tên vào cột `second_check`.
- Khi cả hai bản đã lưu, chép 8 file của người thứ nhất từ `annotated/` sang `annotated_first/` **trước khi** thảo luận. Sau đó hai người mới so sánh, thảo luận và chốt nhãn cuối trong `annotated/`. Không sửa `annotated_first/` và `annotated_second/`: mức đồng thuận (Cohen's κ) được tính từ hai bản độc lập này bằng `scripts/multidataset/eval_paper1_annotations.py iaa`.
- Không xem kết quả của mô hình trong suốt quá trình gán nhãn.

## Sau khi gán nhãn xong

Gửi lại thư mục `annotated/` và `list.csv`. Các bước tiếp theo đã được viết sẵn và chốt trước:

1. `textgrid_to_archives.py` tách bản thu thành câu và kiểm tra nhãn.
2. M2/MFA căn chỉnh, sau đó trích đặc trưng XLS-R lớp 18.
3. `eval_vn_textgrid_set.py --mode unseen` chấm 12 checkpoint LOSO, mỗi checkpoint dùng đúng artifact calibration của nó.

Không có bước nào chỉnh mô hình theo 20 người nói này.
