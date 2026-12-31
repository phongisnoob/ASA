# Quy trình gán nhãn âm vị HANU, bản nháp V2

Ngày 2026-12-31. Bản rà soát có AI hỗ trợ, không phải bình duyệt của chuyên gia con người.

> **CHƯA ĐƯỢC DUYỆT. CHƯA ĐƯỢC ÁP DỤNG.** Trước đó cần hồ sơ đồng thuận, đạo đức, và một pilot (gán thử) trên người nói **ngoài cả 24 người HANU-Test**, tốt nhất là trên dữ liệu công khai.

> **Sửa sau phản biện F:** các chỗ ghi [F] là phần lead sửa theo [bản phản biện](ADVERSARIAL_REVIEW.md).

Nhãn bằng chứng: **[V]** tự kiểm ở nguồn gốc, **[R]** tài liệu trong repo, **[P]** đã công bố (kèm mức đọc: toàn văn / một phần / tóm tắt / trích đoạn / thứ cấp), **[C]** tự tính, **[A]** giả định, **[?]** chưa rõ. Quy tắc không ghi nguồn là **lựa chọn thiết kế** [A].

## 1. Kết luận

- **Thiết kế được, chưa biết có tin cậy không.** Chưa có số nào về độ đồng thuận hay thời gian gán trên HANU.
- **Phát hiện lỗi** (đúng/sai) ở mức âm thô là mục tiêu hợp lý. **Chẩn đoán** (đọc thành âm gì) yếu hơn, nhất là ở ba chỗ: hữu thanh hay vô thanh cuối từ, không nhả hay bỏ hẳn, nguyên âm căng hay chùng.
- Nhãn chỉ đo **âm mà người nghe có đào tạo nghe thấy**, so với **một danh sách biến thể do ta chọn**.
- Không dùng nguyên hai bản cũ, lý do ở mục 2.

## 2. Hai bản cũ sai ở đâu

**[Hướng dẫn v1](../../docs/paper1_annotation_guide.md)** [R]

| Vấn đề | Vì sao quan trọng |
|---|---|
| Điền sẵn âm chuẩn, "đúng" nghĩa là không sửa | Không phân biệt "đã nghe, đúng" với "bỏ sót"; nghiêng về ít lỗi |
| `*` và `err` làm mất cả câu | Câu nhiều âm khó bị loại nhiều hơn |
| Một ô cho cả âm nghe được và phán quyết | Đổi quy tắc chấm thì phải gán lại |
| Bỏ cả từ được ghi thành nhiều lỗi bỏ âm | Một lỗi đọc thành 3–8 lỗi phát âm |
| Viết rằng L2-ARCTIC coi âm không nhả là đúng | Trang tài liệu của L2-ARCTIC không nói điều này [V]. Chưa tìm thấy căn cứ [?] |
| Không nêu giọng tham chiếu | "Đúng" không có định nghĩa |

**[Bản đề xuất trước](../protocol/ANNOTATION_PROTOCOL.md)** [R]

| Vấn đề | Vì sao quan trọng |
|---|---|
| Lượt 2 cho sửa nhãn khi đã thấy âm chuẩn: xem 100% chỗ lệch, chỉ 10% chỗ khớp | Vẫn nghiêng về phía âm chuẩn |
| `không nhả` và `đúng` nằm cùng bảng | Trộn cách phát âm với phán quyết |
| `lệch` mặc định là sai | Biến giọng (accent) thành lỗi mà không có lý do |
| Chưa viết danh sách biến thể | Quy tắc quan trọng nhất bị bỏ trống |
| Âm chuẩn lấy từ M2 | M2 có thể chọn biến thể từ điển theo kết quả căn chỉnh của máy [V, [exporter.py](../../modules/m2/src/asa_m2/alignment/exporter.py)], nên đích phụ thuộc vào âm thanh |

**Repo đang xử lý `*`/`err` theo ba cách trái nhau** [V]: hướng dẫn v1 bỏ cả câu; [build_eval600.py](../../scripts/multidataset/build_eval600.py) tính `X,X*` và `err` là lỗi; [l2arctic_6spk_masked.py](../../scripts/multidataset/l2arctic_6spk_masked.py) che đúng âm đó.

## 3. Nguyên tắc: bốn tầng tách rời

| Tầng | Trả lời câu hỏi | Ai tạo |
|---|---|---|
| **T0 Sự kiện** | Từ này có được đọc bình thường không? | Người gán, giai đoạn 1 |
| **T1 Âm nghe được** | Người học **đã phát ra** gì? | Người gán, giai đoạn 1. Khóa sau đó |
| **T2 Đích** | Từ này **yêu cầu** gì, chấp nhận biến thể nào? | Danh sách khóa trước, không phụ thuộc bản thu |
| **T3 Quan hệ** | T1 so với T2 là gì? | Tính tự động. Người chỉ kiểm tra cách ghép |

Đổi giọng tham chiếu hoặc quy tắc thì chỉ **tính lại T3**, không cần nghe lại.

Các giá trị của T3:

| Mã | Nghĩa |
|---|---|
| `ACC` | Đúng dạng chính |
| `VAR` | Khác dạng chính nhưng có trong danh sách biến thể |
| `SUB` | Thay bằng một âm tiếng Anh khác, ngoài danh sách |
| `DEL` | Không nghe thấy âm nào cho đích này |
| `INS` | Âm thừa, không có đích |
| `DIS` | Méo hoặc nằm giữa hai âm, dù nghe rõ |
| `UNC` | Người gán không quyết được |
| `INA` | Không nghe được vì nhiễu, ho, mất tiếng |

Nguyên nhân của `DIS`, `UNC`, `INA` lần lượt nằm ở **người học**, **người nghe** và **bản thu**.

## 4. Bộ ký hiệu cho T1

**Chọn: 39 âm ARPAbet cộng sáu ký hiệu thêm.** Không dùng IPA chi tiết.

| Ký hiệu thêm | Dùng khi |
|---|---|
| `_u`, ví dụ `T_u` | Nghe ra âm tắc và chỗ cấu âm, nhưng không có tiếng nhả |
| `Q` | Chỉ nghe tắc thanh hầu (glottal stop), không nhận ra chỗ cấu âm |
| `DX` | Âm vỗ (flap) |
| `X(A,B)` | Âm nằm giữa A và B, hoặc âm lạ gần A nhất: `X(A)` |
| `?(A,B)` | Người gán không chắc giữa A và B |
| `#` | Không nghe được |

**Vì sao không chi tiết hơn.** Chi tiết tăng thì đồng thuận giảm. Một nguồn dẫn lại mức đồng thuận chỉ 33% cho dấu phụ [P, thứ cấp: S1 dẫn Shriberg và Lof]. Kho ngữ liệu Hà Lan CGN chọn phiên âm thô cũng vì lý do này [P, S1 toàn văn].

**Âm kiểu Việt Nam không có ký hiệu riêng:**

| Cách phát âm | Ghi | Lý do |
|---|---|---|
| /t̪ʰ/ thay cho /θ/ | `T` | Tách âm răng và âm lợi có lẽ không đáng tin [A] |
| /ɓ, ɗ/ (hút vào hoặc tiền thanh hầu) ở đầu từ | `B`, `D` | Cùng một loại âm; là giọng, không phải lỗi |
| Âm quặt lưỡi, âm ngạc kiểu Việt | Âm Anh gần nhất, hoặc `X(...)` nếu không xếp được | Ghi IPA vào ô nhận xét, **không** dùng để phân tích |

**Mất gì:** không nghiên cứu được chi tiết giọng Việt. Schwa bị gộp vào `AH` [R].

**Quy tắc gộp, định trước:** nếu pilot cho thấy `_u` và `Q` không phân biệt được, gộp chúng.

## 5. Người gán được thấy gì, và khi nào

### Bằng chứng về thiên lệch

| Nguồn thiên lệch | Bằng chứng | Hệ quả |
|---|---|---|
| Biết nghĩa hoặc chữ | Người phiên âm ghi cả đặc điểm không có trong tín hiệu. **Nhưng** biết nghĩa thường lại giúp chính xác hơn [P, S2 tóm tắt] | Giấu chữ chưa chắc tốt hơn. Phải **đo** |
| Tự nghe bù (phonemic restoration) | Tiếng ho thay một âm: người nghe vẫn "nghe" âm đó. Thay bằng **khoảng lặng** thì họ nhận ra [P, S3 một phần] | Rủi ro ở chỗ có nhiễu; không suy ra cho mọi âm bị bỏ |
| Điền sẵn phiên âm | CGN sửa từ bản tự động, và **phải giữ ký hiệu có sẵn khi phân vân**. Tác giả thừa nhận nguy cơ thiên lệch, nhưng thấy chấp nhận được vì 10,5–22,5% ký hiệu đã bị sửa [P, S1] | Đồng thuận 94–96% ở lời đọc có thể một phần do cùng điểm xuất phát [A] |
| Kỳ vọng về giọng | Người phiên âm có đào tạo vẫn ghi theo giọng địa phương họ chờ đợi [P, S4 trích đoạn] | Không cho biết quê hay trình độ người học |
| Forced alignment (máy ghép chuỗi âm cho trước vào âm thanh) | Máy đặt đủ các âm chuẩn, kể cả âm không có [A] | Số ô có sẵn đã gợi ý đáp án |

### Ma trận hiển thị

G0 = chuẩn bị (do kỹ thuật viên). G1 = nghe, ghi T0 và T1. G2 = kiểm tra cách ghép. G3 = phân xử.

| Thông tin | G0 | G1 | G2 | G3 bước a | G3 bước b |
|---|---|---|---|---|---|
| Âm thanh, sóng âm, phổ | Có | Có | Có | Có | Có |
| Chữ viết | Có | **Có** | Có | Có | Có |
| Ranh giới **từ** (gợi ý, nghe được cả bên ngoài; do người đánh dấu hoặc chỉnh tay, không lấy thẳng từ MFA [F]) | Có | Có | Có | Có | Có |
| Âm chuẩn và danh sách biến thể | Có | **Không** | Có | **Không** | **Không** |
| Ranh giới âm, TextGrid có sẵn, căn chỉnh MFA | Có | **Không** | **Không** | **Không** | **Không** |
| T1 của chính mình | – | Có | Có, **đã khóa** | – | – |
| Nhãn của người khác | Không | Không | Không | Không | Có, ẩn danh, thứ tự ngẫu nhiên |
| Dự đoán của mô hình, điểm, nhãn giả | Không | Không | Không | Không | Không |
| Thông tin về người nói | Mã | Không | Không | Không | Không |

**Vì sao vẫn hiện chữ ở G1.** 20 người đọc cùng một bộ câu, nên người gán sẽ sớm thuộc lời [A]. Giấu chữ chỉ tạo cảm giác "mù" và làm khó việc ghép. Phải viết rõ trong bài: **T1 không thấy âm chuẩn, nhưng không thoát khỏi kỳ vọng**, vì người gán biết tiếng Anh.

### Các bước

1. **G1.** Mở từng từ với ô T1 **trống**. Phần mềm chặn lưu nếu còn ô trống. Phổ âm chỉ để kiểm tra có khép, nhả, hay khoảng lặng; nhãn vẫn theo tai nghe. Khóa T1 bằng SHA-256.
2. **G2.** Chỉ mở khi người gán đã khóa T1 của **mọi** câu trong đợt, vì 20 người đọc cùng các câu [F]. Máy ghép T1 với T2. Người gán chỉ sửa **cách ghép**. Lỗi gõ ở T1 ghi vào sổ riêng; bản chính **không** đổi. Độ nhạy: áp dụng sổ này.
3. **G3a.** Người thứ ba nghe chỗ bất đồng và tự ghi T1 trước. Trộn thêm một mẫu ngẫu nhiên các chỗ hai người **đồng ý**, không báo trước.
4. **G3b.** Người đó thấy hai nhãn ẩn danh rồi quyết. Được phép kết luận **"không phân giải được"** (`UNC`).

Mỗi người gán có thứ tự ngẫu nhiên riêng. Trải **cùng một câu** ra nhiều phiên, để không so sánh người học với nhau.

## 6. Tập nhỏ để đo thiên lệch

Làm trên **người nói ngoài HANU-Test**, có được phép sử dụng. Câu dùng ở điều kiện C và D không được trùng câu sẽ gán chính thức: 10 câu ARCTIC của HANU đều có trong L2-ARCTIC [F].

Bắt buộc: A và C. Tùy nguồn lực: B và D [F].

| Điều kiện | Người gán thấy | Đo gì |
|---|---|---|
| A | Như G1 | Mốc |
| B | Đoạn 1–3 từ cắt rời, **không có chữ** | Ảnh hưởng của chữ và ngữ cảnh |
| C | Âm chuẩn điền sẵn, như hướng dẫn v1 | Ảnh hưởng của điền sẵn |
| D, số ít | Chữ **cố ý sai** một âm (ví dụ giả định: hiện *sink* cho bản thu *think*) | Mức nhãn bị chữ kéo theo |

- Mỗi người gán gặp mỗi mục ở mọi điều kiện, thứ tự đảo cân bằng, cách nhau ít nhất hai tuần [A]. Báo trước rằng một số chữ có thể sai.
- Kết quả chính: chênh lệch tỷ lệ `SUB`+`DEL` theo cặp, B với A và C với A.
- **Cỡ mẫu** [C]: 600 âm (khoảng 18 câu) **mỗi điều kiện, mọi loại âm gộp lại**, 10% âm đổi nhãn, phương sai gấp đôi do âm cùng người nói giống nhau [A]: khoảng tin cậy 95% là khoảng ±3,6 điểm phần trăm. Đủ để thấy thiên lệch lớn, không đủ để chứng minh là không có.
- **Giới hạn:** B bỏ cả chữ lẫn ngữ cảnh âm học, nên không tách được hai thứ. Không dùng kết quả để "hiệu chỉnh" nhãn.

## 7. Giọng khác lỗi ở đâu

### Giọng tham chiếu

**Dạng chính: General American (GA)**, vì từ điển CMU trong M2 và L2-ARCTIC đều theo giọng Mỹ. **Cũng chấp nhận: giọng Anh chuẩn miền Nam (SSBE)**, vì tài liệu dạy phát âm cho người Việt có dùng giọng Anh làm mẫu [P, S9 một phần]. Chưa rõ giáo trình thực tế của HANU theo giọng nào [?].

Chấp nhận theo từng âm, kể cả khi một người trộn hai giọng. Độ nhạy bắt buộc: **chỉ GA**. Ở L2-ARCTIC, bỏ `R` là một trong ba lỗi bỏ âm nhiều nhất [P, S5 một phần], nên chấp nhận bỏ `R` cuối âm tiết thì không so trực tiếp được với corpus đó.

### Đường ranh

1. **Giọng:** nghe hơi khác nhưng người gán vẫn xếp vào **cùng một âm đích**. T1 ghi âm đó, tính là đúng.
2. **Lỗi:** xếp vào **âm tiếng Anh khác**, hoặc không có âm, và **không** có trong danh sách.
3. **Ở giữa:** `DIS`.

**Đường ranh này tùy ý, và không thể tránh.** Ba lý do:

- Lời nói L2 thường lệch khỏi *mọi* giọng bản ngữ cụ thể [P, S6 một phần].
- Vài thứ ta gọi là lỗi lại có trong một số giọng bản ngữ, như /θ/ thành /t/ hoặc /f/ [A].
- Cùng một hiện tượng, hai nghiên cứu về người Việt phân loại khác nhau: âm cuối không nhả là **lỗi** ở S8, là **biến thể** ở S7.

Trong bài phải viết "khác với danh sách tham chiếu GA+SSBE".

## 8. Chính sách chốt trước

**Tập chính** gồm `ACC`, `VAR` (đúng) và `SUB`, `DEL` (sai). `DIS` và `UNC` bị che, nhưng **bảng chính luôn kèm hai cận**: tính tất cả là đúng, và tính tất cả là sai. Riêng khi tính đồng thuận giữa hai người, `UNC` còn được tính thêm như một loại riêng [F]. Chỉ báo kết quả đã che sẽ làm hệ thống trông tốt hơn. `INA` bị che và báo tỷ lệ theo người nói.

"Chẩn đoán" chỉ tính trên `SUB` và `DEL`: đúng loại lỗi, đúng âm thay. Hệ thống 39 âm không thể xuất `Q` hay `_u`, nên với các ca đó chỉ chấm loại lỗi.

| Tình huống | Quy tắc và cách ghi | Phát hiện | Chẩn đoán | Độ nhạy |
|---|---|---|---|---|
| Biến thể âm (allophone) | Bật hơi, l tối…: ghi âm chính | Đúng | – | Không cần |
| Dạng yếu | Từ chức năng có danh sách đóng (*to, of, and…*). Dạng mạnh **và** yếu đều đúng | Đúng | – | Loại từ chức năng |
| Giản lược | Nguyên âm không nhấn thành `AH`/`IH`: `VAR`. Nguyên âm **nhấn** thành `AH`: `SUB` | Theo mã | Âm thay | Loại âm tiết không nhấn |
| Nối âm, đồng hóa | Chỉ dạng có trong danh sách, ví dụ *did you* → `JH`; hai phụ âm giống nhau đọc thành một: đủ cả hai đích | Đúng | – | Loại âm ở ranh giới từ |
| Âm vỗ | `DX` cho /t, d/ giữa hai nguyên âm, âm tiết sau không nhấn: `VAR`. Nơi khác: `SUB` | Theo mã | Âm thay | Tính `T`→`D` ở vị trí này là đúng |
| Âm tắc cuối không nhả | `_u`, **đúng chỗ cấu âm**: `VAR`. Sai chỗ: `SUB` | Theo mã | Chỗ cấu âm | (a) `_u` là sai; (b) che `_u` |
| Chỉ có tắc thanh hầu | `Q` cho /t/ cuối âm tiết: `VAR`. Cho /p, k/ và âm khác: `SUB` | Theo mã | Chỉ loại lỗi | Chấp nhận mọi `Q` cuối |
| Hữu thanh cuối từ | /z, d, v…/ giảm thanh một phần: ghi âm hữu thanh. Chỉ ghi vô thanh khi cả từ nghe như cặp kia (*bad* → *bat*) | Theo mã | Âm thay | **Gộp các cặp hữu/vô thanh cuối từ** |
| Phương ngữ tiếng Anh | Trong GA hoặc SSBE: `VAR`. Ngoài hai giọng: theo âm nghe được | Theo mã | Âm thay | Chỉ GA |
| Do giọng Việt | Cùng âm: đúng. Sang âm khác, kể cả `N`/`L`: `SUB`. Không suy ra quê | Theo mã | Âm thay | Bảng riêng theo từng cặp âm |
| Bỏ âm | Không nghe và phổ không có dấu vết: `DEL`. /t, d/ giữa hai phụ âm **qua ranh giới từ** (*last month*): `VAR` | Theo mã | Bỏ | Tính mọi chỗ bỏ là sai |
| Thêm âm | `INS` + âm, gắn vào từ. Tiếng nhả mạnh không phải `INS` | Ngoài FPR và recall; báo số lần trên 100 từ | Bảng riêng | Tính từ có `INS` là từ sai |
| Bỏ cả từ | T0 = bỏ từ. Không tạo `DEL` cho từng âm | Loại; báo tỷ lệ | Loại | Tính thành `DEL` từng âm |
| Đọc thành từ khác | T0 = từ khác, vẫn ghi T1. Phải là **từ có thật** và lệch từ hai âm trở lên | Loại; báo tỷ lệ | Loại | Tính theo âm của từ mẫu |
| Tự sửa; lặp | Gán **lần đọc trọn vẹn cuối cùng**; phần trước chỉ ghi mã riêng ở T0. Hệ thống phải chấm cùng đoạn âm thanh đó | Lần cuối | Lần cuối | Loại các từ này |
| Âm mơ hồ | Âm nằm giữa: `X(A,B)` → `DIS`. Người nghe phân vân: `?(A,B)` → `UNC`. **Cấm** chọn âm chuẩn "cho an toàn" | Che, kèm hai cận | Loại | Tính đúng nếu đích nằm trong {A, B} |
| Không nghe được | `#` → `INA`; cả từ thì ghi ở T0 | Che; báo tỷ lệ | Loại | Loại người nói nhiều `INA`; ngưỡng chốt sau pilot |
| Ranh giới mờ | Không chấm ranh giới âm. Cờ `B?` khi không rõ âm thuộc từ nào | Vẫn tính | Vẫn tính | Loại âm có cờ |

"Bỏ từ" và "đọc sai từ" bị loại khỏi bảng chính vì đó là lỗi đọc, chưa chắc là lỗi phát âm. Ngưỡng "hai âm" là tùy ý, nên có độ nhạy.

### Căn cứ cho các điểm riêng của người Việt

| Điểm | Bằng chứng | Mức chắc chắn |
|---|---|---|
| Âm tắc cuối không nhả hoặc thanh hầu hóa rất phổ biến | 49,3% số /p, t, k/ cuối; bỏ hẳn 10,5%. Bản ngữ Anh cũng có các dạng này [P, S7 một phần] | 22 người, chỉ 3 người miền Bắc |
| Bỏ /s, z/ cuối | 28,4% ở 16 người Hà Nội trình độ từ C1; 46,7% khi đứng sau phụ âm. **Một người mã hóa chính** [P, S10 một phần] | Khá. Không xếp vào biến thể |
| Rút gọn cụm phụ âm, mất hữu thanh | Có ở cả hai nhóm trình độ [P, S8 một phần] | 10 người, miền Nam |
| /θ/ → /tʰ/, /ð/ → /z/ | Lỗi hay gặp nhất [P, S11 tóm tắt] | 10 người, vùng miền chưa rõ |
| Nguyên âm căng/chùng (/iː/–/ɪ/) | **Hai nguồn lệch nhau:** S9 cho là độ dài; S12 thấy chủ yếu ở độ cao và trước–sau của lưỡi [P, S12 tóm tắt] | Chưa rõ. **Không** chỉ dựa vào độ dài |
| Lẫn `N`/`L` ở một phần miền Bắc; gộp một số âm cuối ở miền Nam | Nguồn bách khoa [P, thứ cấp]. Ảnh hưởng sang tiếng Anh là suy đoán [A] | Yếu |

**Vì sao tách riêng hữu/vô thanh:** ở CGN, 43% các chỗ thay âm giữa người phiên âm và bản tham chiếu là do hữu/vô thanh [P, S1]. Ở L2-ARCTIC, `Z`→`S` thuộc nhóm thay âm nhiều nhất [P, S5]. **Lỗi hay gặp cũng là chỗ người gán dễ lệch nhau.**

## 9. Ví dụ khó

**Tất cả là GIẢ ĐỊNH do người viết đặt ra. Không ví dụ nào lấy từ bản thu.**

| Từ | Nghe như | T1 | T3 | Ghi chú |
|---|---|---|---|---|
| *think* | "tink", /t/ bật hơi | `T IH NG K` | `SUB` (TH→T) | Âm răng hay âm lợi không quan trọng |
| *book* | Khép ở vòm mềm, không nhả | `B UH K_u` | `VAR` | |
| *book* | Ngắt ở họng, không rõ chỗ khép | `B UH Q` | `SUB` (K→Q) | Độ nhạy: chấp nhận |
| *cats* | "cat" không nhả | `K AE T_u` | `VAR` cho T, `DEL` cho S | |
| *bed* | Nguyên âm giữa *bed* và *bad* | `B X(EH,AE) D` | `DIS` | Người nghe chắc là âm nằm giữa |
| *bed* | Lúc nghe *bed*, lúc nghe *bad* | `B ?(EH,AE) D` | `UNC` | Người nghe không chắc |
| *car* | Không có /r/ | `K AA` | `VAR` | Chỉ GA: `DEL` |

Nếu pilot cho thấy hai dòng *bed* không tách được, gộp `DIS` và `UNC`.

## 10. Nhãn dùng được cho việc gì

| Hợp lệ (nếu pilot đạt) | Không hợp lệ |
|---|---|
| Âm **nghe được** bởi người có đào tạo, với lời đọc | Sự thật về cấu âm |
| Khác hay không khác danh sách GA+SSBE | "Phát âm sai" theo nghĩa tuyệt đối |
| So các hệ thống trên cùng nhãn, cùng quy tắc | Độ dễ hiểu, trình độ, điểm số |
| Mô tả nhóm người học đã thu | Người Việt nói chung; lời nói tự nhiên |

**Mức trần.** Kappa (κ) là mức đồng ý sau khi trừ phần ngẫu nhiên. Với tiếng Anh L2 nói tự do, hai chuyên gia chỉ đạt κ = 0,49 khi đánh dấu **từ** sai; cùng bài dẫn mức đồng ý 67% khi định vị lỗi mức **âm** ở nghiên cứu khác [P, S6 một phần]. Với lời nói tự nhiên ở Buckeye, hai người ghi cùng một âm 76% số lần [P, S13 tóm tắt].

**Hai người đồng ý vẫn có thể cùng sai**, vì chung chữ viết và kỳ vọng. Kappa không phát hiện được.

## 11. Không thu mức độ nặng nhẹ (severity)

**Khuyến nghị: không thu.** Lý do:

- "Nặng" là khó hiểu, xa bản ngữ, hay khó sửa? Người có đào tạo và đã thấy chữ **không** đo được độ khó hiểu.
- Các lỗi không cản trở giao tiếp như nhau [P, S6 một phần], nên không suy được mức nặng từ loại lỗi.

**Độ tin** (cao/thấp) của người nghe vẫn thu cho mỗi âm, nhưng **không** dùng thay cho mức nặng. Nếu cần độ dễ hiểu, làm nghiên cứu riêng với người nghe chưa biết câu.

## 12. Chỉ pilot mới trả lời được

Dùng người nói ngoài HANU-Test. Quy tắc chỉ được sửa trong pilot, rồi khóa bằng commit.

1. **Bao nhiêu phút mỗi câu, mỗi người?** CGN cần 35–60 phút cho một phút lời nói, phiên âm thô [P, S1]. Với câu dài 3,7 giây như trung bình L2-ARCTIC [P, S5], đó là khoảng 2,2–3,7 phút [C]. HANU có thể lâu hơn vì ô T1 để trống và thêm G2, G3.
2. κ cho đúng/sai, và mức đồng ý **riêng** cho âm sai, trước phân xử?
3. `_u`, `Q` và `DEL` có phân biệt được không, với chất lượng thu của HANU?
4. `DIS` và `UNC` có tách được không? Tỷ lệ có lớn đến mức hai cận quá rộng không?
5. Hữu/vô thanh cuối từ có đủ tin cậy không, hay phải gộp từ đầu?
6. Chữ và âm chuẩn điền sẵn làm đổi bao nhiêu nhãn (mục 6)?
7. Bao nhiêu `SUB` là do danh sách biến thể còn thiếu?
8. Người gán Việt và người gán bản ngữ Anh có lệch nhau có hệ thống không? Một người gán lại có giống lần đầu không?

**Dừng nếu:** hai người gán bất đồng chủ yếu ở chính các loại lỗi mà bài muốn kết luận, hoặc hai cận ở mục 8 cho kết luận trái nhau. Ngưỡng số phải viết **trước** pilot, cùng người phụ trách thống kê.

**Con người phải quyết:** giọng tham chiếu; danh sách biến thể đầy đủ (chuyên gia ngữ âm phải duyệt); ai gán; có được dùng bản thu ngoài tập test cho pilot không.

## 13. Nguồn

| Mã | Nguồn | Đã đọc |
|---|---|---|
| S1 | Goddijn và Binnenpoorte 2003, [phiên âm sửa tay trong CGN](https://lands.cls.ru.nl/cgn/publs/ICPhS_0788.pdf) | Toàn văn |
| S2 | Oller và Eilers 1975, [Phonetic expectation and transcription validity](https://doi.org/10.1159/000259675) | Tóm tắt |
| S3 | Warren 1970, [Perceptual Restoration of Missing Speech Sounds](https://doi.org/10.1126/science.167.3917.392) | Một phần |
| S4 | [Accent-induced coder bias](https://benjamins.com/catalog/rcl.13.1.03slo), Review of Cognitive Linguistics 13(1) | Chỉ trích đoạn tóm tắt; chưa xác minh tác giả |
| S5 | Zhao và cộng sự 2018, [L2-ARCTIC](https://www.isca-archive.org/interspeech_2018/zhao18b_interspeech.pdf), và [trang tài liệu](https://psi.engr.tamu.edu/l2-arctic-corpus-docs) | Một phần |
| S6 | Loukina và cộng sự 2015, [Expert and crowdsourced annotation](https://www.isca-archive.org/interspeech_2015/loukina15b_interspeech.pdf) | Một phần |
| S7 | Pham 2025, [Coda voiceless stop variants](https://doi.org/10.69706/PP.2025.3.1.9) | Một phần |
| S8 | Nguyen H. D. 2019, [Word-final consonant errors](https://hs.kku.ac.th/ichuso/2019/034-ICHUSO-2019.pdf) | Một phần |
| S9 | Do 2021, [Intelligible pronunciation](https://js.vnu.edu.vn/FS/article/view/4666/4209). Bài gợi ý giảng dạy | Một phần |
| S10 | Disney và Le 2024, [Word-final /s/-/z/ omission](https://mdpi.com/2226-471X/9/10/327) | Một phần |
| S11 | Bui 2016, [/ð/ và /θ/](https://ejournal.upi.edu/index.php/IJAL/article/view/2744) | Tóm tắt, qua trang chỉ mục |
| S12 | Diep 2021, [luận văn về nguyên âm căng/chùng](https://keep.hcmiu.edu.vn/handle/123456789/5477) | Tóm tắt |
| S13 | Raymond và cộng sự 2002, [Buckeye transcription consistency](https://www.isca-archive.org/icslp_2002/raymond02_icslp.html) | Tóm tắt |

Âm cuối miền Nam và lẫn `N`/`L`: chỉ đọc [trang bách khoa](https://en.wikipedia.org/wiki/Vietnamese_phonology), chưa đọc nguồn gốc mà trang này dẫn.
