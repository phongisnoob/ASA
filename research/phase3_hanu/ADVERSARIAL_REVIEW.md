# Phản biện đối kháng: hướng A (độ tin cậy của nhãn âm vị HANU)

Ngày 2026-12-31

**Đây là bản phản biện có AI hỗ trợ, KHÔNG phải bình duyệt của con người (NOT human peer review).**

> **Ghi chú của lead:** số dòng "Lxx" trỏ tới các bản **trước** khi sửa. Phần của F giữ nguyên; lead chỉ điền các dòng "Lead trả lời" và thêm mục 7.

Nhãn: [V] tôi đọc nguồn gốc · [R] tài liệu repo · [C] tôi tính lại · [S] mô phỏng · [A] giả định. "Lxx" là số dòng. **SS** = [So sánh hướng](RESEARCH_DIRECTION_COMPARISON.md), **TK** = [Thống kê](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md), **V2** = [Protocol V2](ANNOTATION_PROTOCOL_V2.md), **QT** = [Quy trình](ANNOTATION_WORKFLOW_AND_SCHEMA.md), **NG** = [Nguồn gốc](HANU_DATA_PROVENANCE_AND_CONTAMINATION_AUDIT.md), **ĐĐ** = [Đạo đức](ETHICS_CONSENT_AND_DATA_GOVERNANCE.md), **TL** = [Tài liệu](LITERATURE_AND_NOVELTY_AUDIT.md).

## 1. Khuyến nghị và phiếu

**Khuyến nghị: từ chối (reject). Phiếu của tôi: NO-GO cho hướng A trên HANU.**

1. Độ chính xác ±0,03 là của **mọi âm gộp lại**, không phải của phụ âm cuối. Tôi tính ra khoảng ±0,09 cho âm tắc cuối và ±0,12 đến ±0,18 cho âm tắc cuối vô thanh [S].
2. Nút thắt là **số người gán**. HANU chỉ thêm người nói.
3. HANU mang rủi ro pháp lý và không chia sẻ được. Dữ liệu công khai trả lời được phần lớn câu hỏi này.

Bước D nên thành **đề xuất riêng**, với 4–6 người gán và quyết định riêng. D không phải lý do giữ A.

## 2. Các phê bình, xếp theo mức nặng

### P1. Cỡ mẫu được tính cho câu hỏi khác

- **Phê bình:** SS L7 và L52 lấy phụ âm cuối làm trọng tâm. "Kappa ±0,03" ở SS L30 lại là của 6.600 âm mọi loại. Không tài liệu nào đếm âm cuối trong 10 câu.
- **Bằng chứng:**
  - Tôi đếm trên 40 câu ARCTIC công khai bằng từ điển CMU [C]. Câu gõ theo trí nhớ, chưa đối chiếu bản chính thức; 34,1 âm mỗi câu, repo là 33,5. Không mở văn bản HANU.
  - Quy về 106 từ của bài W1-T3 (NG L48): khoảng **27 âm tắc cuối từ**, trong đó khoảng **14** vô thanh. Bốc ngẫu nhiên 10 câu: 17–30 và 8–18 (khoảng 5–95%).
  - Nhân 20 người: khoảng 540 và 290 lượt. Nhưng chỉ có khoảng 27 và 14 **vị trí khác nhau**, một phần ba nằm ở từ chức năng (*and, that*).
  - Chạy lại mô hình của TK cho riêng nhóm này [S], cùng câu / câu mới, tỷ lệ lỗi 24%: âm tắc cuối ±0,09 / ±0,11; vô thanh ±0,12 / ±0,15. Nếu tỷ lệ lỗi chỉ 10,5%: ±0,18 / ±0,21.
  - Theo tỷ lệ bỏ âm 10,5% mà V2 L204 dẫn, chỉ có khoảng **30 lượt bỏ hẳn** /p, t, k/ [C, A]. TK L175 tự viết rằng 30 trường hợp là "gần như không có thông tin".
- **Chí mạng:** rất cao cho "không nhả hay bỏ âm"; vừa cho mọi phụ âm cuối (khoảng 70 vị trí).
- **Cần:** đếm vị trí thật trong 10 câu; tính lại độ chính xác cho nhóm chính.

**Lead trả lời:** **chấp nhận.** Đếm lại trên nhãn công khai của L2-ARCTIC: 10 câu có khoảng 65 phụ âm cuối, 23 âm tắc cuối, 12 vô thanh. Sai số kappa ước tính là ±0,06, ±0,10 và ±0,14 ([thống kê, mục 5.6](SAMPLE_SIZE_AND_STATISTICAL_DESIGN.md)). Có một điểm khác F: tỷ lệ bỏ âm tắc cuối vô thanh ở đó là 25%, không phải 10,5%, nên số ca bỏ âm có thể nhiều hơn 30. Điều này không cứu được thiết kế 10 câu.

### P2. HANU không giải quyết được nút thắt là hai người gán

- **Phê bình:** với hai người gán, bài chỉ nói về hai người đó. TK L152 cho ±0,108 với 20 người nói và ±0,106 với 100 người nói. Thêm người nói gần như vô ích.
- **Bằng chứng** [S, dùng giả định của TK về độ lệch giữa người gán]:

| Thiết kế | Kappa trung bình các cặp, 95% |
|---|---|
| 2 người gán, 20 người nói × 10 câu (hướng A) | ±0,10 |
| 2 người gán, 4 người nói × 50 câu (L2-ARCTIC) | ±0,10 |
| **6 người gán, 4 người nói × 50 câu** | **±0,06** |

- **Chí mạng:** rất cao. Dữ liệu công khai với sáu người gán tốt hơn HANU với hai người gán ở câu hỏi này. Đổi lại: chỉ bốn người nói, tốn giờ hơn.
- **Cần:** nêu một kết luận chỉ HANU mới cho được.

**Lead trả lời:** **chấp nhận phần chính.** Không nêu được kết luận nào về *người gán* mà chỉ HANU cho được. HANU chỉ hơn ở số người nói và ở chất lượng thu thực tế. Con số ±0,10 và ±0,06 là của F; lead không chạy lại, và chúng dựa trên độ lệch giả định.

### P3. Câu hỏi chính vi phạm quy tắc thống kê của chính dự án

- **Phê bình:** SS L17 hỏi đồng ý "theo nhóm âm". TK L107 lại viết: **"Không so kappa giữa người học, loại âm hay corpus có tỷ lệ lỗi khác nhau."**
- **Bằng chứng:** phụ âm cuối được chọn vì hay sai, nên tỷ lệ lỗi chắc chắn khác các nhóm còn lại. Cùng hai người gán, tỷ lệ lỗi từ 5% lên 24% làm kappa đi từ 0,30 lên 0,52 (TK, bảng mục 4).
- **Chí mạng:** cao. "Phụ âm cuối kém tin cậy hơn" có thể chỉ là hệ quả số học.
- **Cần:** chốt trước một cách so có tính đến tỷ lệ lỗi, ví dụ mô hình có tham số người gán.

**Lead trả lời:** **chấp nhận.** Đã sửa: chỉ mô tả từng nhóm, hoặc dùng mô hình có tỷ lệ lỗi riêng. Chưa ai kiểm tra mô hình đó có ước lượng được với hai người gán không, nên đây vẫn là điểm mở.

### P4. Kết quả chính đã được biết phần lớn, và bản kiểm tra tài liệu bỏ sót

- **Phê bình:** TL đánh dấu đã đọc Ryu 2012 [V] nhưng chỉ ghi tỷ lệ đồng ý chung. Bài đó **có** kết quả theo loại âm và **có** nói về vị trí cuối từ.
- **Bằng chứng:**
  - [Ryu và cộng sự 2012](https://www.isca-archive.org/interspeech_2012/ryu12_interspeech.pdf), mục 3.2.2 [V]: âm xát 79,82%, âm tắc 89,97%, âm mũi 98,88%; âm lợi 85,64%. Tác giả giải thích âm lợi thấp do bất đồng giữa D/T và **bỏ âm ở cuối từ**, cùng với Z/S.
  - [Buckeye 2002](https://www.isca-archive.org/icslp_2002/raymond02_icslp.pdf) [V, một phần]: 18 trong 43 bất đồng về việc có âm hay không là về **bỏ âm cuối**. V2 chỉ dẫn con số 76%.
  - [EpaDB 2019](https://www.isca-archive.org/interspeech_2019/vidal19_interspeech.pdf) [V]: có kappa đúng/sai từng âm.
- **Chí mạng:** cao. Còn lại chủ yếu là lặp lại cho người Việt.
- **Còn mới:** tôi không thấy bài đo riêng *không nhả so với bỏ âm* cho người Việt. Tôi tìm ngắn: bằng chứng yếu.
- **Cần:** sửa TL; đọc toàn văn V.E Corpus và Luong 2026 **trước** quyết định. SS L59 tự nói hai bài này có thể xóa gần hết phần mới.

**Lead trả lời:** **chấp nhận.** Lead đã mở lại hai bài và sửa bản kiểm tra tài liệu. Phần mới còn lại là lặp lại trên người Việt, cộng câu hỏi không nhả so với bỏ âm. V.E Corpus và Luong 2026 vẫn chưa đọc được toàn văn.

### P5. "Conditional GO" là NO-GO chưa chịu gọi tên

- **Phê bình:** ĐĐ L105–119 có chín hồ sơ vừa chặn việc gán nhãn vừa phải có trước khi duyệt: số 1, 2, 3, 5, 7, 8, 11, 12, 15. Tôi chưa thấy hồ sơ nào. ĐĐ L125 đòi hạn chót, chưa có ngày.
- **Bằng chứng khác:** chỉ có lời khẳng định đồng thuận (NG L211–213).
- **Chí mạng:** chặn hoàn toàn đối với HANU.
- **Cần:** ghi "NO-GO hôm nay", kèm ngày hết hạn và quy tắc quá hạn thì sang E.

**Lead trả lời:** **chấp nhận.** Đây là lý do chính lead đổi từ CONDITIONAL GO sang **NO-GO** trong [quyết định](GO_NO_GO_DECISION.md). Điều kiện mở lại được ghi riêng.

### P6. Protocol để lộ đáp án ngay trong quá trình gán

- **Phê bình:** ở G2, người gán thấy âm chuẩn và danh sách biến thể (V2 L115). Hai mươi người đọc **cùng mười câu**. V2 không yêu cầu xong toàn bộ G1 rồi mới mở G2. Vậy từ người nói thứ hai, G1 có thể không còn mù với âm chuẩn.
- **Bằng chứng khác:**
  - Cả 10 câu W1-T3 trùng L2-ARCTIC (NG L95). Nếu bước D dùng các câu đó với bản điền sẵn, người gán học trước đáp án của HANU.
  - V2 L114 cho hiện ranh giới từ nhưng không nói nguồn. Nếu lấy từ MFA thì vẫn có thông tin từ chuỗi âm chuẩn [A].
  - Hai người cùng thấy chữ nên có thể cùng sai; kappa không phát hiện được (V2 L240).
- **Chí mạng:** vừa; sửa được.
- **Cần:** khóa mọi T1 trước khi mở bất kỳ G2 nào; D dùng câu khác hoặc người gán khác; nêu nguồn ranh giới từ.

**Lead trả lời:** **chấp nhận, đã sửa** protocol V2: khóa T1 của cả đợt trước khi mở G2; câu thử không trùng câu chính thức; ranh giới từ không lấy thẳng từ MFA. Việc hai người cùng nhìn chữ và cùng sai thì **không sửa được**, chỉ đo được một phần.

### P7. Tiếng mẹ đẻ của người gán bị bỏ trống

- **Phê bình:** V2 L262 và L266 để ngỏ ai gán. Âm tắc cuối tiếng Việt vốn không nhả, nên người gán Việt và người gán bản ngữ Anh có thể nghe khác nhau.
- **Bằng chứng:** có các nghiên cứu so người nghe Quảng Đông, Nhật, Hàn và Việt về [âm tắc cuối](https://researchers.mq.edu.au/en/publications/cross-language-perception-of-word-final-stops-comparison-of-canto/) (tôi chỉ thấy tên bài). Ryu 2012 thấy hai nhóm người gán gần nhau, nhưng với người Hàn và có điền sẵn.
- **Chí mạng:** cao khi chỉ có hai người. Một Việt, một Anh: không tách được cá nhân khỏi tiếng mẹ đẻ. Hai người Việt: có thể cùng sai một kiểu.
- **Cần:** ít nhất hai đến ba người mỗi nhóm, hoặc bỏ mọi giải thích theo tiếng mẹ đẻ.

**Lead trả lời:** **chấp nhận.** Chưa giải quyết. Một thiết kế sau này cần ít nhất hai đến ba người mỗi nhóm tiếng mẹ đẻ, hoặc không giải thích theo tiếng mẹ đẻ.

### P8. Nửa sau của câu hỏi gần như là phép cộng, và giống H6

- **Phê bình:** "Tỷ lệ lỗi đổi bao nhiêu theo cách coi âm không nhả" bằng số nhãn `_u` chia cho số âm. T3 được tính tự động (V2 L48–50), nên đây là hệ quả của quy ước.
- **Bằng chứng:** H6 cũng đổi quy ước rồi xem con số đổi. V2 L163 thừa nhận đường ranh giọng/lỗi là tùy ý.
- **Chí mạng:** vừa.
- **Cần:** hạ phần này xuống bảng độ nhạy, không đưa vào câu hỏi nghiên cứu.

**Lead trả lời:** **chấp nhận.** Phần này chuyển xuống bảng độ nhạy. Nó không còn là câu hỏi nghiên cứu.

### P9. Mẫu thuận tiện, không chia sẻ được, và nơi đăng chỉ là phỏng đoán

- **Phê bình:** thu ở nhà, máy cá nhân, không có trình độ đo được, vùng miền hay giới tính (NG L78–83). Tiếng nhả nhỏ dễ mất vì micro hoặc nén âm thanh, nên "không nhả" có thể là đặc điểm bản thu [A].
- **Bằng chứng:** TL L123 tự viết ngữ liệu 20 người không công bố được là "chưa đủ". NG L14 ghi không chia sẻ cho bên thứ ba.
- **Chí mạng:** cao cho việc đăng bài.
- **Cần:** văn bản cho phép công bố nhãn và số tổng hợp; kiểm tra chất lượng thu ở cuối từ.

**Lead trả lời:** **chấp nhận.** Khả năng đăng là phỏng đoán. Không có quyền chia sẻ thì hướng này không đủ để đăng.

## 3. Mâu thuẫn giữa các tài liệu

| # | Chỗ này | Chỗ kia |
|---|---|---|
| 1 | SS L17, L52: so theo nhóm âm | TK L107: không so kappa giữa loại âm |
| 2 | SS L52: phụ âm cuối là nhóm chính | TK L232: một endpoint, kappa chung |
| 3 | QT L18, L114: đạt hay dừng theo ngưỡng đồng thuận | TK L107: không đặt một ngưỡng kappa chung |
| 4 | TK L235: pilot trên người **không thuộc HANU-Test** (loại 24 người) | NG L179: 4 người test còn lại được dùng để thăm dò; V2 L253: chỉ cấm P1S01–P1S20 |
| 5 | SS L31: D cần khoảng 100 câu, **hai** điều kiện | V2 L137–146: **bốn** điều kiện, 600 âm, tức khoảng 18 câu |
| 6 | V2 L173: `UNC` bị che, kèm hai cận đúng/sai | TK L82: bỏ; coi là bất đồng; coi là loại riêng |
| 7 | V2 L192: từ đọc nhầm bị loại khỏi bảng chính | TK L84: bỏ từ đọc nhầm là phân tích **độ nhạy** |
| 8 | SS L31: 22–38 giờ, chưa tính phân xử | TK L210: người phân xử nghe gần mọi câu, tức thêm khoảng 11–19 giờ [C] |
| 9 | NG L91–93, L185: gói test gồm W1-T1 và W1-T3 | Hướng A chỉ tính 10 câu mỗi người; không nói W1-T1 đi đâu |

## 4. Lỗi về sự kiện

1. **TL L52 và L68** tóm tắt thiếu Ryu 2012: bỏ kết quả theo loại âm và nhận xét về bỏ âm cuối từ (P4).
2. **SS L30** gán ±0,03 cho hướng A mà không nói đó là mọi âm gộp lại.
3. **SS L9** viết "mọi hướng khác đều cần nó trước", nhưng SS L11 đặt D **trước** A.
4. **SS L9** dẫn tới `GO_NO_GO_DECISION.md`; lúc tôi đọc, file chưa tồn tại.

## 5. Tôi đã thử bác nhưng không được

- **Mô phỏng:** chạy lại `annotation_design.py`, kết quả **trùng từng byte** với JSON [C].
- **Kappa 0,39 của Nijat:** tính lại từ bốn số đếm trong TL ra 0,39 [C]. Tôi không mở bài gốc.
- **Bài trùng hẳn:** không thấy. Pham 2025 đo âm tắc cuối của 22 người Việt; tôi không thấy độ đồng thuận, và bài gộp "không nhả" với "thanh hầu hóa" [V, một phần]. Disney và Le 2024 dùng một người mã hóa [V].
- **"A chỉ là H6 đổi tên":** chỉ đúng nửa sau.
- **Tách T1, T2, T3**, không điền sẵn: thiết kế tốt.

**Giới hạn của tôi:** chưa đọc V.E Corpus, Luong 2026; chưa kiểm tra lại các văn bản luật; mô phỏng dùng giả định của TK; số âm tắc cuối là ước lượng.

## 6. Những câu không bao giờ được viết

1. "Đầu tiên", "chưa ai làm", kể cả "đầu tiên đo độ đồng thuận theo loại âm".
2. "Người nghe có đào tạo đồng ý ở mức X". Chỉ viết "hai người gán này".
3. "Kappa ±0,03" khi nói về phụ âm cuối.
4. "Phụ âm cuối kém tin cậy hơn" chỉ dựa trên kappa thấp hơn.
5. "Gán nhãn mù" hoặc "không thiên lệch".
6. "Nhãn đúng" hoặc "sự thật" (ground truth) chỉ vì hai người đồng ý.
7. "Người Việt học tiếng Anh", "trình độ A2", so sánh vùng miền.
8. "Đã có đồng thuận" khi chỉ có lời ghi trong README.
9. "Người học phát âm sai X%". Chỉ viết "khác danh sách tham chiếu GA+SSBE".
10. "Đăng ký trước" cho danh sách 20 người: không có dấu thời gian độc lập (NG L148).

## 7. Lead: tình trạng các mâu thuẫn ở mục 3

| # | Tình trạng |
|---|---|
| 1, 3 | Đã sửa: không so kappa giữa nhóm âm, không dùng một mốc kappa chung |
| 2 | Hết hiệu lực: hướng A không được chọn. Nếu mở lại, phải chốt một endpoint |
| 4 | Đã sửa: giữ cả 24 người HANU-Test ngoài pilot |
| 5 | Đã sửa trong V2: bắt buộc A và C, còn B và D tùy nguồn lực. 600 âm là khoảng 18 câu mỗi điều kiện |
| 6, 7 | Đã sửa cho thống nhất |
| 8 | Đã thêm giờ phân xử |
| 9 | Chưa giải quyết: chưa có kế hoạch cho bài W1-T1 |

**Bất đồng còn lại:** F muốn tách bước D thành đề xuất riêng với 4–6 người gán. Lead đồng ý tách, nhưng **chưa** khẳng định nó đáng làm: dữ liệu công khai chỉ có bốn người Việt, và tính mới chưa kiểm tra xong.
