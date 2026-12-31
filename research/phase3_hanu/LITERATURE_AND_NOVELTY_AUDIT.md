# Kiểm tra tài liệu và tính mới: nhãn âm vị cho người Việt nói tiếng Anh

Ngày 2026-12-31.

Đây là bản rà soát có AI hỗ trợ, **không phải** bình duyệt của con người.

## 1. Kết luận

1. **Không được viết "bộ ngữ liệu đầu tiên của người Việt học tiếng Anh có nhãn âm vị do người gán".** Ở nghĩa rộng, câu này **sai**. Năm 2017 đã có V.E Corpus: 31 sinh viên Việt Nam, 1.550 câu, hai người gán đã qua đào tạo [P, tóm tắt]. L2-ARCTIC có 4 người Việt được gán nhãn từ 2019 [V].
2. Ở nghĩa hẹp, câu này **chưa chứng minh được**. Nghĩa hẹp là: mọi âm đều có nhãn, hai người gán độc lập, có công bố độ đồng thuận, và người khác dùng được dữ liệu. Tôi không thấy bộ nào đủ cả bốn điều, nhưng tìm kiếm còn nhiều lỗ hổng (mục 7).
3. **Bài gần nhất về dữ liệu** là V.E Corpus và L2-ARCTIC. **Bài gần nhất về câu hỏi nhiều người gán** là Nijat và cộng sự 2026.
4. **Chỉ có ngữ liệu thì tính mới yếu.** Cỡ 20 người không còn nổi bật. Phần có thể đóng góp là *đo độ tin cậy của nhãn trên đúng các chỗ khó của người Việt*, với quy trình không điền sẵn đáp án.
5. **Đồng thuận giữa người với người thường chỉ vừa phải** khi hỏi "âm này đúng hay sai". Đây là rủi ro lớn nhất cho HANU, lớn hơn rủi ro bị trùng ý tưởng.

**Ký hiệu.** [V] tôi đọc trực tiếp nguồn gốc; [P] đã công bố, kèm mức đọc; [R] tài liệu trong repo; [C] tôi tính lại; [A] giả định; [?] chưa rõ.

**Thuật ngữ.** *Phone*: một âm cụ thể. *MDD*: phát hiện và chẩn đoán lỗi phát âm. *Kappa*: độ đồng ý sau khi trừ phần trùng do may rủi; 1 là hoàn hảo, 0 là như đoán. *Forced alignment*: máy ghép âm chuẩn vào bản thu.

## 2. Tiếng Anh của người Việt: đã có gì

| Nguồn | Người Việt | Nhãn | Người gán, độ đồng thuận | Khác gì so với HANU |
|---|---|---|---|---|
| **V.E Corpus**, Dang và Dang Thi 2017 [P, tóm tắt] | 31 sinh viên, 50 câu mỗi người | Lỗi thay âm có hệ thống; câu chọn theo các âm hay sai | 2 người Việt đã đào tạo; tóm tắt không nêu độ đồng thuận | **Trùng nhiều nhất.** Chưa rõ có gán mọi âm không, dữ liệu có công khai không [?] |
| **L2-ARCTIC** v3.0 trở đi [V] | 4 (2 nam, 2 nữ), khoảng 150 câu mỗi người | Mọi âm: thay, bỏ, thêm | Bài 2018: 3 nghiên cứu sinh ngôn ngữ, sửa nhãn máy điền sẵn; không báo độ đồng thuận | Trùng cách gán và câu đọc. HANU nhiều người nói hơn |
| **Nguyen và Ingram 2004** [V, toàn văn] | 11 (10 người trình độ cao, 1 lớn lên ở Úc) | Hiện tượng ngữ âm lệch chuẩn Úc, ký hiệu IPA | Không báo độ đồng thuận | Có nhãn mức đoạn âm từ 2004 |
| **VietSpeech**: Margetson 2022, McLeod 2023 [P, tóm tắt] | 69 trẻ em và 85 người lớn, sống ở Úc | Phiên âm bài kiểm tra từ tiếng Anh | Nhóm 4 người; 3 người đồng ý **88,69%** phụ âm (12 người lớn), 92,62% (10 trẻ) | Có đo độ đồng thuận. Khác: từ rời, người sống ở Úc |
| **BULATS**, trong Kyriakopoulos 2020 [V, toàn văn] | Một trong 6 L1 của 226 người; không nêu số người Việt | Từ sai kèm phiên âm sửa, ARPAbet | Không thấy số đồng thuận | Nói tự nhiên, không công khai [?] |
| **Luong 2026** [P, tóm tắt] | 60 sinh viên năm nhất | Lỗi đoạn âm và ngữ điệu, nghe và Praat | **Kappa 0,82**; tóm tắt không nói tính trên đơn vị nào | Cùng dân số. Là nghiên cứu lỗi, không giới thiệu là ngữ liệu |
| **Disney và Le 2024** [P, một phần; R] | 16 người lớn, 3.858 từ | Chỉ /s/, /z/ cuối có hay mất | 1 người mã hóa | Bỏ âm 28,4% |
| **Tran và Nguyen 2022** (Cần Thơ) [P, một phần] | 36 trong phần phương pháp, tóm tắt ghi 39 | 1.080 lượt cụm phụ âm đầu | Chưa kiểm tra | Chỉ cụm phụ âm |
| **Slowik và Dung 2022** [P, một phần] | 100 (sơ bộ), 8 (Praat) | 17 vấn đề phát âm chọn trước | 2 người chấm | Không gán mọi âm |
| **Tạp chí ĐH Hồng Đức 2025** [V, toàn văn] | 75 sinh viên, 1.500 câu | Điểm tay 0–10 cho từng tiêu chí | Không nêu số người chấm | Không thấy mô tả nhãn từng âm |
| **GMU Speech Accent Archive** [V trang danh sách; R] | 40 mục | Phiên âm một đoạn văn, không có nhãn lỗi | 2–4 người nghe; không có con số | Mỗi người một đoạn |

**Các nguồn dễ nhầm:**

- **Tu và cộng sự 2023** (Interspeech) công bố bộ MDD "đầu tiên của tiếng Việt": 84 trẻ em bản ngữ **nói tiếng Việt**, 20 người gán [V]. Không phải tiếng Anh L2.
- **Phung và cộng sự 2022** dùng 4 người Việt của L2-ARCTIC, không thu dữ liệu mới [R].
- **DPAC-Net** (Du 2026) cũng dùng L2-ARCTIC. Người Việt là nhóm L1 khó nhất ở phần giữ riêng [R].
- **IViE** là ngữ liệu phương ngữ tiếng Anh ở Anh và Ireland, **không** phải người Việt.
- **CSLU Foreign Accented English** có người Việt, có điểm mức nặng giọng. Một nguồn thứ cấp nói không có phiên âm; chưa kiểm tra [?].

## 3. Các nguồn chính về nhãn và người gán

| Nguồn | Dữ liệu, đơn vị | Người gán và cách làm | Giới hạn | Trùng với HANU |
|---|---|---|---|---|
| **Nijat, Wei, Hamdulla.** "Perception Norm for Mispronunciation Detection". *Applied Sciences* 16(7):3311, 29/3/2026. [10.3390/app16073311](https://doi.org/10.3390/app16073311) [V, trang nhà xuất bản] | 106 trẻ Duy Ngô Nhĩ nói tiếng Quan Thoại; 76.030 âm; đúng/sai từng âm | 3 người độc lập, cộng một bản tập thể (2 người, người thứ ba phân xử) | Trẻ em, từ ngắn; không phải tiếng Anh; bỏ qua lỗi thêm âm | **Rất cao về ý tưởng**: nhãn riêng từng người, bỏ phiếu, mô hình theo từng người. Dữ liệu đã lên Zenodo 9/12/2026, truy cập hạn chế |
| **Wong, Chen.** "Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing". ASRU, 6/12/2025; arXiv 24/12/2026. [10.1109/ASRU65441.2025.11434646](https://doi.org/10.1109/ASRU65441.2025.11434646), [2612.40484](https://arxiv.org/abs/2612.40484) [V, các đoạn liên quan] | speechocean762, điểm **mức câu**; MSP-Podcast | Mô hình Rasch: tách độ khắt khe của người chấm khỏi năng lực người nói | Không làm mức âm | Phương pháp dùng lại được; "đo độ khắt khe" không còn mới |
| **Zhao và cộng sự.** "L2-ARCTIC: A Non-native English Speech Corpus". Interspeech, 2/9/2018. [10.21437/Interspeech.2018-1110](https://doi.org/10.21437/Interspeech.2018-1110) và [trang chính thức](https://psi.engr.tamu.edu/l2-arctic-corpus/) [V] | 24 người, 6 L1; khoảng 150 câu gán tay mỗi người | 3 nghiên cứu sinh; script kiểm tra nhất quán. v4.0 xem lại một phần nhãn, đổi phần lớn `err` | Không có độ đồng thuận; điền sẵn âm chuẩn | Cao |
| **Shi và cộng sự.** "PEDBench: Can Speech Models Detect Phonetic Errors?" arXiv 14/10/2026. [2610.20830](https://arxiv.org/abs/2610.20830) [V, các phần liên quan] | L2-ARCTIC, CMU Kids, dữ liệu mới | Gán lại 100 câu mỗi bộ, so với nhãn gốc | Mẫu nhỏ; hai lần gán có thể khác quy ước | **Cao**: đã nêu vấn đề nhãn L2-ARCTIC kém nhất quán. Chỉ giữ mẫu giọng trẻ em khi hai người gán trùng hẳn |
| **Vidal, Ferrer, Brambilla.** "EpaDB". Interspeech, 15/9/2019. [10.21437/Interspeech.2019-1839](https://doi.org/10.21437/Interspeech.2019-1839) [V] | 50 người Argentina, 3.200 câu ngắn; nhiều dạng chuẩn được chấp nhận | 1 người gán hết, 1 người gán 200 câu | 11/46 âm không có trong mẫu gán đôi | **Cao**: gần như bản mẫu của một bài HANU |
| **Ryu, Kim, Chung.** Interspeech, 9/9/2012. [10.21437/Interspeech.2012-620](https://doi.org/10.21437/Interspeech.2012-620) [V] | 608 câu người Hàn nói tiếng Anh, 12.288 âm | 10 người Hàn, 3 người Bắc Mỹ, sửa nhãn máy điền sẵn | Chỉ có tỷ lệ đồng ý | Cho thấy người gán cùng L1 không kém người bản ngữ |
| **Kyriakopoulos, Knill, Gales.** Interspeech, 25/10/2020. [10.21437/Interspeech.2020-2881](https://doi.org/10.21437/Interspeech.2020-2881) [V] | BULATS, SELL, LeaP | Hai bộ *đánh dấu lỗi*, một bộ *phiên âm mọi âm* | Không có kappa | Khi chỉ đánh dấu lỗi, số lỗi được ghi ít hơn nhiều so với số mô hình ước tính. Ủng hộ việc bắt buộc phiên âm mọi âm |
| **Bharati và cộng sự.** *Discover Computing* 29:71, 2/2/2026. [10.1007/s10791-026-09959-1](https://doi.org/10.1007/s10791-026-09959-1) [V, các phần liên quan] | 24 trẻ Bengal nói tiếng Anh, 6.604 câu, 113.518 âm | 2 người có nền ngữ âm; gán đôi khoảng 12% | Dữ liệu chỉ cấp khi yêu cầu | Cùng khuôn "ngữ liệu một L1 kèm mô hình" |
| **MRPL2.** Tweddle, Donati. Zenodo, 24/5/2026 [V, trang mô tả] | 23 người, 14 L1, 4.500 câu tiếng Anh; nhãn âm vị | Không nêu số người gán hay độ đồng thuận | Truy cập hạn chế | Bộ MDD tiếng Anh mới cùng cỡ. Không nêu L1 nào [?] |

**GOP và MDD gần đây.** GOP là điểm "phát âm tốt đến đâu" do mô hình tính. Các bài 2025–2026 trong [ma trận tài liệu](../literature/LITERATURE_MATRIX.md) (Parikh 2025, Tu 2026, DPAC-Net) cải tiến mô hình trên các bộ cũ. Hai bài mới tôi xem một phần đi theo hướng **giảm nhu cầu nhãn âm vị**: học từ điểm mức câu ([2605.23593](https://arxiv.org/abs/2605.23593)) và chuyển sang ngôn ngữ chưa có nhãn ([2610.23079](https://arxiv.org/abs/2610.23079)). Vì vậy giá trị của HANU nằm ở **tập kiểm tra đáng tin**, không phải ở dữ liệu train.

**Hàn, Nhật, Trung (tìm ngắn).** Bộ tiếng Hàn L2 bảy ngôn ngữ (LREC 2024) có 400 giờ tiếng Anh. Nhãn lỗi âm do **máy** gắn; người chỉ chấm điểm, Krippendorff's alpha khoảng 0,65 [V]. SELL-CORPUS có 389 người Trung, lỗi gán tay [P, qua Kyriakopoulos]. J-AESOP có nhưng chưa đọc.

## 4. Bảng số liệu đồng thuận

**Ba loại số dưới đây không so trực tiếp được với nhau.** Kappa trên *tên âm* (39–48 loại) thường cao, vì phần lớn âm được đọc đúng và ai cũng nhận ra. Kappa trên *đúng/sai* khó hơn nhiều, vì lỗi hiếm.

| Loại | Nguồn | Giá trị |
|---|---|---|
| **A. Tên âm** | CU-CHLOE, Li 2017 (4 người, 108 câu, người Quảng Đông) [V] | Kappa 0,75–0,81 (48 âm); 0,79–0,83 (39 âm) |
| | Ryu 2012 [V] | Đồng ý 88,35% / 88,76% / 87,83% (người Hàn / bản ngữ / chéo) |
| | Ryu 2012, theo loại âm [V, bổ sung sau phản biện F] | Âm xát 79,82%; âm tắc 89,97%; âm mũi 98,88%. Bài nêu bất đồng giữa D/T và **bỏ âm ở cuối từ** |
| | Buckeye 2002, người bản ngữ [V, một phần; bổ sung sau F] | 18 trong 43 bất đồng về việc có âm hay không là về bỏ âm cuối |
| | VietSpeech, phụ âm tiếng Anh [P, tóm tắt] | Đồng ý 88,69% (người lớn), 92,62% (trẻ) |
| **B. Đúng/sai từng âm** | EpaDB, từng âm có đủ dữ liệu [V] | Kappa **0,07–0,57**; /z/ 0,45, /v/ 0,18 |
| | Nijat 2026, từng cặp người [V; kappa: C] | Đồng ý 95,9–97,4%, tương quan 0,42–0,53; kappa **0,32–0,52** |
| | Nijat 2026, cả ba người [C] | Fleiss' kappa **0,39** |
| | Bengal 2026 [V] | Kappa 0,79 |
| | L2-ARCTIC gán lại, PEDBench [V] | 8,38% âm đúng bị lần hai cho là sai; 49,24% âm sai bị lần hai cho là đúng |
| | CMU Kids gán lại, PEDBench [V] | 5,25% và 20,92% |
| **C. Vị trí lỗi, khác** | ISLE 2000 [V] | Trùng cả vị trí và loại lỗi: tốt nhất khoảng 55%; chỉ vị trí: khoảng 70% |
| | Loukina 2015, mức **từ**, chuyên gia [V] | Kappa 0,49 |
| | Loukina 2015, mức từ, đám đông [V] | Fleiss' kappa 0,30 |
| | Luong 2026, sinh viên Việt [P, tóm tắt] | Kappa 0,82, đơn vị không rõ |

**Cách tôi tính lại số của Nijat:** Fleiss' kappa từ bảng đếm bốn kiểu đồng ý (71.425 / 2.937 / 1.101 / 567). Kappa từng cặp từ tỷ lệ lỗi (3,09%, 1,06%, 4,85%) và tương quan đã công bố; tỷ lệ đồng ý suy ra khớp với bài trong khoảng 0,3 điểm phần trăm.

**Đọc bảng này thế nào:**

- **Đồng ý 96% vẫn có thể chỉ là kappa 0,4.** Không được chỉ báo tỷ lệ đồng ý.
- **Khoảng dùng để lập kế hoạch cho HANU [A]:** kappa đúng/sai 0,3–0,6, trường hợp chính 0,45. Không nên giả định 0,8. Hai số 0,79 và 0,82 là ngoại lệ, và cả hai đến từ bài ít chi tiết về cách đo.
- **Điền sẵn âm chuẩn làm đồng thuận trông cao hơn thật [A].** Ryu, EpaDB, ISLE và L2-ARCTIC đều điền sẵn. HANU gán theo kiểu nghe mù có thể ra số **thấp hơn**, không phải cao hơn.
- **Cảnh báo trích dẫn.** Một bài arXiv 2026 ([2608.22273](https://arxiv.org/abs/2608.22273)) viết rằng Ryu 2012 báo kappa 0,7–0,85. Bài gốc **chỉ có tỷ lệ đồng ý**, không có kappa [V]. Đừng chép lại con số đó.

## 5. Còn gì chưa ai làm

| Ý tưởng | Tình trạng | Căn cứ |
|---|---|---|
| Người Việt nói tiếng Anh có nhãn âm vị | **Đã có** | V.E Corpus, L2-ARCTIC |
| Nhiều người gán độc lập, giữ nhãn riêng từng người | **Đã có** (tiếng Quan Thoại L2; điểm của năm người ở speechocean762) | Nijat 2026 |
| Đo độ khắt khe của người chấm | **Đã có** ở mức câu | Wong và Chen 2025 |
| So máy với trần đồng thuận của người | **Đã có** một phần | PEDBench 2026 |
| Chấp nhận nhiều dạng phát âm đúng | **Đã có** | EpaDB 2019 |
| Kappa đúng/sai **theo từng loại âm** cho người Việt trưởng thành, gồm phụ âm cuối | **Không thấy**, nhưng kết quả tương tự **đã có** cho người Hàn (Ryu 2012) và người Argentina (EpaDB) | Phần mới chỉ là lặp lại trên người Việt |
| Âm tắc cuối **không nhả**: người gán có phân biệt được với bỏ âm không | **Không thấy** cho người Việt | Âm tắc cuối không nhả là đặc điểm chuyển từ tiếng Việt (Nguyen và Ingram 2004) và gây nhiều lỗi bỏ sót cho DPAC-Net [R] |
| Điền sẵn âm chuẩn so với nghe mù làm nhãn lệch bao nhiêu, trên người L2 | **Không thấy**, nhưng chưa tìm riêng chủ đề này | [?] |

Hướng đứng vững nhất là hai dòng áp chót: *người nghe có đáng tin ở phụ âm cuối của người Việt không, và tỷ lệ lỗi đổi bao nhiêu theo cách coi âm không nhả*. Câu hỏi này vẫn có giá trị khi kappa thấp.

**Lưu ý:** không được mở rộng nó thành FPR từng người học hay độ nhạy theo nhãn tham chiếu. Hai hướng đó đã đóng ([H6](../h6/H6_GO_NO_GO.md)).

## 6. Chỉ có ngữ liệu thì đã đủ chưa, và đăng ở đâu

| Bài | Nơi đăng | Ngoài dữ liệu còn có gì |
|---|---|---|
| L2-ARCTIC 2018 | Interspeech | Nhiều người nói, mở, mô hình cơ sở |
| EpaDB 2019 | Interspeech | Kappa từng âm |
| speechocean762 2021 | Interspeech | 250 người, 5 chuyên gia, dữ liệu mở |
| UY/CH-CHILD 2024 | Interspeech | 106 trẻ, phân tích lỗi theo giai đoạn học |
| Tiếng Hàn L2, 2024 | LREC-COLING | 1.200 giờ |
| Tu 2023 (tiếng Việt) | Interspeech | Mô hình mới, dữ liệu mở |
| Bengal 2026 | *Discover Computing* | Mô hình mới, kappa |
| Nijat 2026 | *Applied Sciences* | Khung khái niệm và thí nghiệm |
| MRP 2026 (người bản ngữ) | *Electronics* | Bài mô tả ngữ liệu, có thí nghiệm |

- Bài về ngữ liệu **có** nơi đăng. Nhưng các ví dụ trên thường có thêm **quy mô, dữ liệu dùng được, hoặc một câu hỏi/mô hình** [A, suy từ 9 bài đã được đăng; không thấy các bài bị từ chối].
- HANU với 20 người **thua về quy mô**. Nếu không chia sẻ được dữ liệu thì mất nốt lý do chính. Quyền chia sẻ vì thế ảnh hưởng thẳng đến khả năng đăng.
- **Trả lời thẳng:** chỉ có ngữ liệu 20 người, không công bố được, thì **chưa đủ**. Có gán đôi toàn bộ, kappa theo loại âm và câu hỏi về phụ âm cuối thì **có thể đủ** cho workshop hoặc bài hội nghị ngắn [A]. Không hứa hạng tạp chí.

**Câu viết an toàn:** "Theo tìm kiếm của chúng tôi, chưa thấy ngữ liệu công khai nào của người Việt trưởng thành nói tiếng Anh có hai bản phiên âm độc lập cho mọi âm và báo độ đồng thuận theo loại âm. V.E Corpus (31 người) và L2-ARCTIC (4 người) là các nguồn gần nhất." Chỉ dùng **sau khi** đã đọc toàn văn V.E Corpus.

## 7. Nhật ký tìm kiếm và giới hạn

Tất cả thực hiện ngày 2026-12-31. Truy vấn được rút gọn.

| Công cụ | Truy vấn |
|---|---|
| Tìm kiếm web, tiếng Anh | Vietnamese learners phone-level annotation MDD dataset; Vietnamese-accented English corpus kappa 2025 2026; university students phoneme expert annotation Interspeech/SLaTE/O-COCOSDA; DPAC-Net; IViE; CSLU/ALLSSTAR; ELSA dataset; Speech Accent Archive Vietnamese; Nguyen Ingram; VietSpeech reliability; V.E Corpus; HUST/VNU/FPT/PTIT; Vietnamese final consonants transcriber agreement; Std-6 và ngữ liệu mới 2026; MRPL2; BULATS Vietnamese; O-COCOSDA/AESOP Vietnam; Hugging Face/Kaggle/Mendeley 2026; L2 phone kappa 2026; Rasch; Perception Norm; ngữ liệu Hàn/Nhật/Trung |
| Tìm kiếm web, tiếng Việt | ngữ liệu tiếng Anh người Việt gán nhãn âm vị; lỗi phụ âm cuối phiên âm kappa; luận án ngữ liệu ghi âm người chấm; luận văn hệ thống phát hiện lỗi; nhận dạng lỗi phát âm học sâu; VJOL lỗi phát âm Praat |
| OpenAlex | 15 truy vấn (13 tiếng Anh, 2 tiếng Việt), xem 12–15 kết quả đầu; ba truy vấn bị ngắt giữa chừng do lỗi hiển thị |
| arXiv API | 6 truy vấn về Vietnamese, mispronunciation, annotators |
| Zenodo, DataCite, Hugging Face | 3 truy vấn mỗi nơi; Hugging Face không trả kết quả nào |
| Crossref, PubMed | Kiểm tra DOI, ngày và tóm tắt |

**Chưa làm được:**

- **Toàn văn V.E Corpus (4 trang, IEEE).** Đây là chỗ thiếu quan trọng nhất. Cần biết: gán mọi âm hay chỉ một số âm, có đo đồng thuận không, xin được dữ liệu không.
- Toàn văn Luong 2026 (kappa 0,82) và phần độ tin cậy trong VietSpeech.
- Chưa tìm trực tiếp trong Google Scholar, IEEE Xplore, ProQuest, kho luận án Thư viện Quốc gia, kho luận văn HANU/ULIS/HUST, hay mục lục O-COCOSDA. Ngữ liệu nội bộ của công ty không kiểm tra được.
- Công cụ tìm web nghiêng về nguồn tiếng Anh và Mỹ. V.E Corpus chỉ hiện ra ở OpenAlex, **không** hiện ở các truy vấn web về ngữ liệu người Việt trước đó. Vì vậy việc không tìm thấy là bằng chứng yếu.
- Các số ghi [R] lấy từ [ma trận tài liệu](../literature/LITERATURE_MATRIX.md), không đọc lại lần này.

## 8. Việc cần con người

1. Mượn toàn văn V.E Corpus và Luong 2026 qua thư viện trường.
2. Tìm trong kho luận văn, luận án của trường và Thư viện Quốc gia.
3. Quyết định dữ liệu HANU có được chia sẻ không, ít nhất là nhãn. Điều này quyết định bài có phần đóng góp về tài nguyên hay không.
