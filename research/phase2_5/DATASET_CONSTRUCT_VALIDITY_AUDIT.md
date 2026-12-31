# Kiểm tra dữ liệu và khái niệm được đo

Nhãn bằng chứng: **[P]** nguồn gốc, **[C]** tính lại, **[R]** tài liệu trong repo, **[?]** chưa rõ. Số theo cột điểm tính bằng [label_reference_audit.py](../analysis/label_reference_audit.py). Không mở dữ liệu HANU.

**Kết luận:** dữ liệu hỗ trợ được câu "báo oan theo từng người học khi **phát hiện** lỗi phát âm, **so với đa số chuyên gia**, trên người Quan Thoại đọc tiếng Anh". Không hỗ trợ "MDD" theo nghĩa đầy đủ, không hỗ trợ "người học L2" nói chung, và không hỗ trợ "chuyển corpus".

## 1. speechocean762

**Nhãn thực sự là gì [P]:** 2 = đúng, 1 = đúng nhưng nặng giọng, 0 = sai hoặc thiếu. Bản trên máy **không ghi âm người học thực đọc**, nên không kiểm tra được phần chẩn đoán. **Đính chính:** bản chính thức hiện nay có ghi, xem [H6](../h6/H6_GO_NO_GO.md) mục 6; chưa kiểm tra. Theo reviewer dữ liệu, âm không được đánh dấu sẽ mặc định là 2, và chuyên gia thấy lời câu.

**Có lẫn giọng nặng không? [C]** Có, nhưng ít hơn giai đoạn 2 viết. Trong 5.090 âm bị đa số chấm dưới 2, 4.489 (88%) bị đa số chấm 0. Phần giọng nặng hoặc lẫn lộn chỉ 12%.

**Các cột điểm khắt khe rất khác nhau [C].** (Đính chính: bảng này đổi *người báo lỗi*, không đổi nhãn tham chiếu. Khi chỉ đổi nhãn tham chiếu thì ảnh hưởng nhỏ, xem [H6](../h6/H6_GO_NO_GO.md).) Mỗi cột điểm được coi như một detector, so với đa số của bốn cột còn lại:

| Cột | Báo lỗi khi dưới 2: FPR gộp | Người học vượt 5% | Báo lỗi khi bằng 0: FPR gộp | Người học vượt 5% |
|---|---|---|---|---|
| 1 | 2,0% | 2% | 1,2% | 1% |
| 2 | 9,2% | **96%** | 3,0% | 15% |
| 3 | 3,6% | **31%** | 1,6% | 4% |
| 4 | 2,3% | 16% | 2,2% | 14% |
| 5 | 1,3% | 4% | 1,4% | 4% |

- Với định nghĩa "dưới 2", hai trong năm cột **vỡ** mức 5%/80%. Với định nghĩa "bằng 0", **cả năm đều đạt**.
- Vậy mức 5% không phi lý, nhưng một người học "vượt mức" có thể do cách chấm chứ không do máy.
- Loại 2.115–2.980 âm hòa 2–2 (hoặc 1.597–1.789 với điểm 0), nên các FPR này có thể thấp hơn thực tế.

**Cột có phải là một người cố định không? [?]** Tài liệu không ghi. Mẫu hành vi giống nhau giữa hai phần chia chính thức (tương quan 0,86–0,97 theo reviewer), và cột 2 chiếm khoảng 60% bất đồng đơn lẻ ở cả hai. Chưa đủ để gọi là "chuyên gia 2". Viết **"cột điểm"**.

**Âm bị mất khi ghép [C]:** 6,6% tổng số. Mất 6,3% âm đúng nhưng 10,8% âm điểm 0, chủ yếu ở AA, AH, UH, UW do khác từ điển. Cách sửa: căn theo chuỗi âm chuẩn của chính corpus.

**Dân số [C]:** 122 người từ 17 tuổi trở xuống. Nhóm nhiều lỗi chủ yếu là người lớn, nên tuổi và mức lỗi lẫn vào nhau.

## 2. L2-ARCTIC

- Hai lần gán của con người trên 100 câu lệch nhau **FPR 8,38%** [P, N08 Bảng 1]. Con số này đã vượt mức 5% trước khi có máy.
- "Đúng" ở đây là *một người gán không sửa nhãn có sẵn*; ở speechocean762 là *đa số chuyên gia để điểm 2*. Hai khái niệm khác nhau.
- Cả hai detector đều **train trên người nói của L2-ARCTIC** (người khác). Đây là miền nhà của chúng, không phải miền lạ.
- Gần như mọi câu trùng văn bản với tập train của D2.
- Tính `*`/`err` là sai hay che đi không đổi FPR của âm đúng. Bỏ cả câu thì làm mất 66–76% dữ liệu của bốn người.

**Hệ quả:** RQ3 không kiểm tra được "chuyển giao". Đặt lời hứa ở đó đúng hay sai đều không diễn giải được.

## 3. EpaDB: không hợp lệ hiện nay

- Bản trên máy là bản tải lại của bên thứ ba. Repo và link của tác giả trả lỗi 404 khi reviewer kiểm tra.
- Ba giấy phép mâu thuẫn: CC BY-NC 4.0 (readme), CC BY-NC-ND 4.0 (README code của tác giả), ODC-BY 1.0 (hồ sơ dữ liệu CONICET).
- Nhãn trong repo do repo tự suy ra, không phải nhãn chính thức. Loại 54% số câu, tương quan 0,79 với tỷ lệ lỗi [R].

## 4. GMU và HANU

- **GMU:** 11 người, không có nhãn lỗi gốc, 129–179 âm đúng mỗi người. Chỉ mô tả.
- **HANU:** không tìm thấy trong repo hồ sơ đồng thuận hay phê duyệt đạo đức. Hướng dẫn đang dùng vẫn điền sẵn âm chuẩn và chỉ gán đôi 4/20 người, trái với đề xuất mới. Khóa.

## 5. Quyết định cho từng corpus

| Corpus | D1 (`7c19bf8`) | D2 (Zero-VN 6-spk) | Lý do |
|---|---|---|---|
| speechocean762 | Đủ điều kiện cho phân tích chính | Đủ điều kiện, chưa có điểm | Người nói và văn bản không trùng tập train |
| speechocean762, trẻ em ↔ người lớn | Chỉ phụ | Chỉ phụ | Cùng cách chấm, nhưng tuổi lẫn với mức lỗi |
| L2-ARCTIC, trừ người Việt | Chỉ mô tả (20) | Chỉ mô tả (10) | Khác khái niệm nhãn; miền nhà |
| L2-ARCTIC, người Việt | Không hợp lệ | PNV, TLV chỉ mô tả; HQTV, THV không hợp lệ | Dùng để train hoặc chọn mô hình |
| EpaDB, nhãn của repo | Không hợp lệ | Không hợp lệ | Mục 3 |
| EpaDB, nhãn chính thức | Chờ xác minh | Chờ xác minh | Chưa có file, chưa rõ giấy phép |
| GMU | Chỉ mô tả | Chỉ mô tả | Quá ngắn |
| HANU | Chờ xác minh | Chờ xác minh | Đồng thuận, đạo đức, nhãn |

**Mất gì khi bỏ EpaDB:** mọi tuyên bố "qua nhiều corpus", nhóm tiếng Tây Ban Nha, và điều kiện ba dataset của giai đoạn 2.
