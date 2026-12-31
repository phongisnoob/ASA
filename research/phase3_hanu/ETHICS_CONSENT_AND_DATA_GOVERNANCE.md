# Đạo đức, đồng thuận và quản trị dữ liệu HANU

Ngày 2026-12-31. Rà soát có AI hỗ trợ, không phải phản biện của người. **Không phải tư vấn pháp lý.**

Nhãn: **[V]** đọc trực tiếp văn bản gốc · **[R]** tài liệu trong repo · **[P]** công bố khoa học · **[A]** giả định, cách hiểu · **[?]** chưa rõ. "Thứ cấp" = không đọc được bản gốc.

**Lead bổ sung [README]:** sau khi luồng E xong, lead đọc README gốc của bộ dữ liệu, thứ luồng E không có. Các chỗ ghi [README] là phần sửa theo đó.

## 1. Kết luận

**Chưa đủ điều kiện để bắt đầu gán nhãn.** Lý do là thiếu bằng chứng, không phải đã có bằng chứng sai phạm.

1. README gốc **khẳng định** người nói đã đồng ý cho dùng bản thu vào nghiên cứu, và giới hạn việc dùng theo thỏa thuận với bên cung cấp, không chia sẻ cho bên thứ ba [README]. Nhưng chưa thấy mẫu đồng thuận, văn bản thỏa thuận, phê duyệt đạo đức hay quyền công bố [R].
2. Luật không có miễn trừ chung cho nghiên cứu trong danh sách "không cần đồng ý" [V, mục 3].
3. Quy định về đạo đức nghiên cứu đòi đồng ý tự nguyện bằng văn bản hoặc hình thức tương tự khi nghiên cứu trên người [V].
4. Phải làm rõ dịch vụ đám mây và người gán thuê ngoài có nằm trong phạm vi đã thỏa thuận không, trước khi xử lý thêm.

Không tìm thấy hồ sơ không có nghĩa là hồ sơ không tồn tại, cũng **không** phải là cho phép.

## 2. Repo nói gì

| Tài liệu | Nội dung |
|---|---|
| [Hướng dẫn gán nhãn v1](../../docs/paper1_annotation_guide.md) | Chỉ dùng cho nghiên cứu; không chia sẻ ra ngoài nhóm gán nhãn. Yêu cầu ghi **tên** người gán nhãn |
| [Runbook Colab](../../docs/m3_colab_runbook_vi.md) | "**Không** đưa audio sinh viên trong dự án nghiên cứu lên Google Colab hoặc Google Drive" |
| [Audit repo, mục 16](../REPOSITORY_FORENSIC_AUDIT.md) | Không được chia sẻ lại; cần hồ sơ và điều khoản công bố trước khi nộp bài |
| [Đề xuất gán nhãn](../protocol/ANNOTATION_PROTOCOL.md) và [audit dữ liệu](../phase2_5/DATASET_CONSTRUCT_VALIDITY_AUDIT.md) | Hồ sơ là điều kiện đầu tiên; chưa tìm thấy |
| Báo cáo thí nghiệm trên nhánh `feat/hanu-full-finetune` | Có dùng dịch vụ đám mây để train và suy luận |

Tất cả là [R]. Giới hạn "chỉ dùng cho nghiên cứu" khớp với README gốc; văn bản thỏa thuận đứng sau nó thì chưa thấy.

**Về đám mây.** Hai tài liệu nội bộ chưa thống nhất: runbook nói không đưa audio sinh viên lên đám mây, còn báo cáo thí nghiệm ghi có dùng. Có thể đã có cho phép riêng, hoặc runbook chỉ nói về một notebook khác [?]. Người phụ trách dữ liệu cần trả lời: việc này có được cho phép không, và có cần hồ sơ chuyển dữ liệu không?

## 3. Luật hiện hành về dữ liệu cá nhân

**Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15** có hiệu lực từ 01/01/2026 (Điều 38) [V1]. **Nghị định 356/2025/NĐ-CP** hướng dẫn Luật và có hiệu lực cùng ngày. **Nghị định 13/2023/NĐ-CP hết hiệu lực** từ ngày đó (Điều 42 NĐ 356) [V2]. **Nghị định 330/2026/NĐ-CP** quy định xử phạt, hiệu lực từ 19/8/2026 (Điều 80) [V3].

| Chủ đề | Quy định [V] | Ý nghĩa với HANU |
|---|---|---|
| Đồng ý | Tự nguyện, biết rõ loại dữ liệu, mục đích, bên kiểm soát, quyền; đồng ý "đối với từng mục đích"; im lặng không phải đồng ý (Luật, Đ.9) | "Đồng ý ghi âm để học" chưa chắc bao gồm phiên âm, train mô hình hay công bố |
| Bằng chứng | Bên kiểm soát phải lưu và chứng minh sự đồng ý (NĐ 356, Đ.6) | Cần bản gốc, không chỉ lời kể |
| Không cần đồng ý | Đ.19: trường hợp cấp bách, khẩn cấp, hoạt động của cơ quan nhà nước, thực hiện thỏa thuận, trường hợp khác do luật định | **Không nêu nghiên cứu khoa học.** |
| Đồng ý cũ | Đồng ý hợp lệ theo NĐ 13 trước 01/01/2026 được tiếp tục (Đ.39) | **Nhiều khả năng không áp dụng**: HANU được thu cuối năm 2026, sau khi Luật có hiệu lực [README] |
| Dữ liệu nhạy cảm | Gồm dữ liệu sinh trắc học (NĐ 356, Đ.4); phải báo cho người tham gia biết dữ liệu là nhạy cảm (Đ.6) | Xem mục 5.1 |
| Train AI | Được phép nếu tuân thủ quy định; phải thông báo và cho quyền không tham gia (NĐ 356, Đ.10) | Không phải miễn trừ |
| Đánh giá tác động xử lý | Lập hồ sơ, gửi cơ quan chuyên trách trong 60 ngày từ ngày đầu xử lý (Luật, Đ.21) | Chỉ miễn cho "cơ quan nhà nước có thẩm quyền". Trường công lập có thuộc nhóm này không: [?]. HANU mới thu nên cần hỏi sớm: hồ sơ của trường đã bao gồm việc này chưa |
| Chuyển xuyên biên giới | Gồm việc lưu trên đám mây "của nhà cung cấp dịch vụ ở nước ngoài" (NĐ 356, Đ.17); hồ sơ gửi trong 60 ngày từ ngày chuyển đầu tiên (Luật, Đ.20) | Colab, Drive nhiều khả năng thuộc diện này [A]. Ngoại lệ không nêu nghiên cứu |
| Hậu quả | Xử lý khi chưa có đồng ý: phạt tiền và có thể bị buộc xóa tới mức không thể khôi phục (NĐ 330, Đ.43) | Có thể mất cả dữ liệu lẫn nhãn đã làm |

## 4. Đạo đức nghiên cứu

### 4.1. Quy định Việt Nam

- **Luật 93/2025/QH15, Điều 8:** tổ chức, cá nhân phải tuân thủ liêm chính và đạo đức; tổ chức khoa học phải ban hành quy tắc [V4].
- **Nghị định 262/2025/NĐ-CP:** phải bảo vệ phẩm giá, quyền riêng tư của đối tượng nghiên cứu (Đ.5). Thiếu "sự đồng ý tự nguyện bằng văn bản hoặc các hình thức khác tương tự" khi nghiên cứu trên người là vi phạm (Đ.6) [V5]. Câu chữ **không giới hạn ở y sinh**.
- **Nghị định 125/2026/NĐ-CP, Điều 15:** trường đại học ban hành quy định nội bộ về liêm chính và đạo đức nghiên cứu; giảng viên và **người học** phải tuân thủ [V6].
- **Quyết định 2557/QĐ-BKHCN** (25/5/2026) ban hành hướng dẫn khung kèm quy tắc mẫu. Mẫu yêu cầu lưu hồ sơ đồng thuận (Đ.18) và không đưa dữ liệu mật, chưa công bố lên nền tảng AI trái quy định (Đ.16) [V7].

### 4.2. Có bắt buộc qua hội đồng đạo đức không?

| Loại nghiên cứu | Điều đã xác minh |
|---|---|
| Y sinh trên người | Có hệ thống hội đồng theo Thông tư 43/2024/TT-BYT (thứ cấp: bản dịch tiếng Anh) [8]. Tình trạng hiệu lực cuối 2026: [?] |
| Giáo dục, ngôn ngữ, giọng nói | **Không thấy điều khoản buộc có hội đồng** trong các văn bản đã đọc. Đây không phải kết luận rằng không cần |

Đo phát âm có vẻ không phải y sinh [A]; trường phải xác nhận.

**HANU:** website có tin về Quyết định 1288/QĐ-ĐHHN (hoạt động khoa học), không đọc được toàn văn. Tôi không tìm thấy quy định hay hội đồng đạo đức công khai [?].

### 4.3. Nơi công bố

| Nơi | Yêu cầu |
|---|---|
| ISCA/Interspeech (trang 2025) | Có thể yêu cầu bằng chứng phê duyệt đạo đức và/hoặc đồng ý của người tham gia [V9]. Trang 2026: chưa đọc được |
| IEEE | Bài phải nêu tên hội đồng đã xét, hoặc giải thích vì sao không xét; tương tự với đồng ý [V10] |
| ACL Rolling Review | Khai cách xin đồng ý (D3), xét đạo đức (D4), xử lý thông tin nhận dạng (B4) [V11] |
| MDPI | Phê duyệt **trước khi** nghiên cứu; nếu không cần thì phải có miễn trừ của hội đồng hoặc dẫn luật [V12] |

Vì vậy nên có **văn bản phê duyệt hoặc miễn xét, ký trước khi gán nhãn**.

## 5. Các điểm khó

**5.1. Giọng nói khó ẩn danh.** Dữ liệu chỉ được coi là đã khử nhận dạng khi "không thể xác định" một người (Luật, Đ.2). Mã `P1S01` chỉ là **giả danh**: thay tên bằng mã, giọng vẫn giữ nguyên. Vì vậy audio nên được coi là dữ liệu cá nhân [A]. Biến đổi giọng cũng chưa đủ: trong một cuộc thi, hệ tấn công tốt nhất có tỷ lệ lỗi nhận dạng thấp hơn hệ cơ sở 25–44%, tức dễ nhận ra người nói hơn [P, abstract, 13].

Giọng có phải "sinh trắc học" không? Luật định nghĩa đây là đặc điểm cá biệt, ổn định "để xác định người đó" (Đ.31). Mục đích ở đây là phát âm, nên chưa rõ [?]. Tạm thời **quản lý như dữ liệu nhạy cảm**.

**5.2. Phiên âm.** Nhãn lỗi là đánh giá năng lực của từng người, không mặc nhiên nằm trong đồng ý ghi âm [A].

**5.3. Người ngoài và công cụ.** Bên xử lý chỉ được nhận dữ liệu sau khi có thỏa thuận (Luật, Đ.37) nêu mục đích, thời hạn, cách xóa, trách nhiệm (NĐ 356, Đ.7) [V]. Ưu tiên công cụ chạy nội bộ [A].

**5.4. Đám mây và AI.** Dữ liệu trên đám mây phải mã hóa khi lưu và truyền, phân quyền chặt (NĐ 356, Đ.12) [V]. Trợ lý AI đọc được ổ đĩa cũng có thể gửi nội dung ra ngoài: không để nó chạm tới audio, transcript hay bảng nối mã khi chưa được duyệt [A].

**5.5. Rút lại và xóa.** Phản hồi trong 2 ngày làm việc; ngừng xử lý trong 15 ngày; xóa trong 20 ngày; dài hơn nếu qua bên thứ ba hoặc gia hạn (NĐ 356, Đ.5) [V]. Rút lại không áp dụng cho xử lý trước đó (Luật, Đ.10) [V]. Cần định trước cách xử lý nhãn, bản sao lưu và mô hình đã train. Luật yêu cầu xóa khi xong mục đích (Đ.14), quy tắc mẫu yêu cầu lưu hồ sơ: trường phải chốt thời hạn.

**5.6. Dưới 18 tuổi.** Chưa rõ có ai không [?]; sinh viên năm nhất có thể chưa đủ 18. Với trẻ em, người đại diện thực hiện quyền thay (Luật, Đ.24) [V]. Tuổi được tự đồng ý: hỏi pháp chế [?].

**5.7. Quan hệ thầy trò.** Quy tắc mẫu xếp quan hệ này vào nhóm xung đột lợi ích (Đ.20) [V7]. Người xin đồng ý không nên là người chấm điểm, và giảng viên không được biết ai từ chối.

## 6. Danh sách việc cần làm

G = gán nhãn, P = phân tích, T = tuyển mới, C = công bố, S = chia sẻ. Cột cuối: trước hay sau khi duyệt protocol.

| # | Hồ sơ | Vai trò phụ trách | Bằng chứng | Chặn | Khi nào |
|---|---|---|---|---|---|
| 1 | Mẫu đồng thuận và bản ký | Người thu dữ liệu | Đủ người, mục đích, ngày | G P C S | Trước |
| 2 | Quyền sử dụng của nhóm | Đơn vị giữ dữ liệu | Văn bản nêu mục đích, người dùng, thời hạn | G P C S | Trước |
| 3 | Phê duyệt đạo đức hoặc miễn xét | Đơn vị quản lý khoa học / hội đồng | Số, ngày, có phiên âm và dùng lại | G P T C | Trước |
| 4 | Làm rõ việc đã dùng đám mây | Chủ nhiệm | Ngày chuyển đầu tiên, ai truy cập, bản sao còn lại | P C, tải lên mới | Trước, làm ngay |
| 5 | Đánh giá tác động xử lý | Bên kiểm soát dữ liệu | Hồ sơ đã nộp, hoặc lý do không phải lập | G P T | Trước |
| 6 | Hồ sơ chuyển xuyên biên giới | Bên chuyển dữ liệu | Hồ sơ và thỏa thuận, hoặc cam kết chỉ xử lý nội bộ | Đám mây, S ra nước ngoài | Sau, trước khi chuyển |
| 7 | Kế hoạch quản lý dữ liệu | Chủ nhiệm | Nơi lưu, phân quyền, nhật ký, thời hạn, cách xóa | G P T | Trước |
| 8 | Bảng nối mã tách riêng | Người phụ trách dữ liệu | Người gán nhãn không truy cập được | G | Trước |
| 9 | Bảo mật và đồng ý của người gán nhãn | Chủ nhiệm | Bản ký; dùng mã thay tên | G | Sau, trước buổi đầu |
| 10 | Thỏa thuận với bên ngoài | Người có quyền ký | Đủ nội dung Điều 7 NĐ 356 | G S | Sau, trước khi chuyển |
| 11 | Quy trình rút lại | Người phụ trách dữ liệu | Địa chỉ liên hệ, thời hạn | G T | Trước |
| 12 | Kiểm tra tuổi | Người thu dữ liệu | Số người dưới 18 lúc ghi âm | G P C | Trước |
| 13 | Mẫu đồng thuận mới | Chủ nhiệm | Mẫu đã duyệt | T | Trước |
| 14 | Quyền công bố | Đơn vị giữ dữ liệu | Phạm vi: số tổng hợp, ví dụ, audio, mô hình | C S | Trước |
| 15 | Quy tắc dùng AI | Chủ nhiệm | Công cụ và dữ liệu bị cấm | G P C | Trước |

## 7. Cây quyết định

```text
Có bản đồng thuận gốc, kiểm chứng được, cho từng người?
├─ KHÔNG RÕ -> Dừng, tìm bản gốc, đặt hạn chót. Hết hạn: coi như KHÔNG.
├─ KHÔNG  -> Không gán nhãn. Hỏi hội đồng và pháp chế, rồi chọn:
│            (a) xin đồng ý mới, chỉ dùng người đã đồng ý
│            (b) loại dữ liệu, tuyển nhóm mới
└─ CÓ -> Có bao gồm phiên âm / phân tích phát âm cho nghiên cứu?
   ├─ CÓ -> Có phê duyệt hoặc miễn xét, và đúng nhóm người dùng?
   │        ├─ CÓ    -> Làm nốt mục 5, 7–9, 11, 12, 15 rồi mới gán nhãn nội bộ.
   │        └─ KHÔNG -> Xin trước.
   ├─ KHÔNG -> Xin đồng ý mới, hoặc loại.
   └─ MƠ HỒ ("dùng cho nghiên cứu") -> Hỏi ý kiến bằng văn bản về dùng thứ cấp.
             Ý kiến đồng ý -> như nhánh CÓ. Không đồng ý -> xin mới hoặc loại.
Xét RIÊNG từng việc: đám mây, train AI, người ngoài, công bố ví dụ, chia sẻ audio.
Việc nào không được bao gồm thì không làm.
```

- Ý kiến của hội đồng đạo đức **không tự thay thế** sự đồng ý theo luật dữ liệu [A]; cần hỏi cả pháp chế.
- Xin đồng ý lại có thể làm mất người và gây lệch mẫu. Phải báo số người mất.

## 8. Nội dung mẫu đồng thuận mới

Danh sách nội dung, không phải văn bản pháp lý.

1. Tên nghiên cứu, bên kiểm soát dữ liệu, người liên hệ.
2. Loại dữ liệu; nói rõ được quản lý như dữ liệu nhạy cảm.
3. Việc sẽ làm: nghe, phiên âm, đánh dấu lỗi; ai làm.
4. **Ô chọn riêng, không đánh sẵn**, cho: phiên âm; train mô hình; dùng lại sau này; người ngoài trường; đám mây hoặc chuyển ra nước ngoài; phát audio ví dụ; chia sẻ dữ liệu.
5. Rủi ro: giọng có thể bị nhận ra dù đã bỏ tên.
6. Tự nguyện; từ chối không ảnh hưởng tới điểm hay học bổng.
7. Cách rút lại, thời hạn, phần không thể thu hồi.
8. Nơi lưu, ai truy cập, thời hạn xóa.
9. Các quyền và nơi khiếu nại độc lập với giảng viên.
10. Xử lý tự động, công cụ AI, quyền không tham gia.
11. Lợi ích, thù lao, kết quả cá nhân.
12. Phần cho người đại diện nếu chưa đủ tuổi.
13. Ngày, phiên bản, xác nhận kiểm chứng được; mỗi bên giữ một bản.

## 9. Câu hỏi chỉ người ở trường trả lời được

1. Ai thu dữ liệu, để làm gì? Có phải bài tập bắt buộc không?
2. Bản đồng thuận ở đâu, viết gì về phiên âm, AI, đám mây, công bố?
3. Ai là bên kiểm soát dữ liệu: trường, khoa hay cá nhân?
4. Ai đặt giới hạn "chỉ dùng cho nghiên cứu", bằng văn bản nào?
5. Trường có quy định đạo đức và nơi xét hồ sơ không phải y sinh không?
6. Dịch vụ đám mây có nằm trong phạm vi được cho phép không? Nếu đã dùng, bắt đầu từ ngày nào?
7. Trường đã nộp hồ sơ đánh giá tác động nào bao gồm việc này chưa?
8. Có ai dưới 18 tuổi lúc ghi âm không?
9. Ai vừa dạy vừa nghiên cứu? Người gán nhãn có quen người nói không?
10. Còn liên hệ được với người tham gia không?
11. Ai được ký thỏa thuận và chấp thuận công bố?

Câu 3, 5, 7: hỏi pháp chế và đơn vị quản lý khoa học.

## 10. Chưa xác minh

Hồ sơ thật của HANU (không liên hệ ai); Luật Trẻ em, Bộ luật Dân sự, Luật Dữ liệu; mọi sửa đổi trong năm 2026.

## Nguồn

1. [Luật 91/2025/QH15, Công báo](https://congbaocdn.chinhphu.vn/CongBaoCP/VanBan/2025/6/45578/57730-1-2025971-97291-2025-qh15.pdf)
2. [Nghị định 356/2025/NĐ-CP, Công báo](https://congbaocdn.chinhphu.vn/180507251028987904/2026/1/17/356signed-1768638052103952849513.pdf)
3. [Nghị định 330/2026/NĐ-CP, Công báo](https://congbaocdn.chinhphu.vn/180507251028987904/2026/9/4/470339-1787824085_v1_1788483945_signed.pdf)
4. [Luật 93/2025/QH15, Công báo 973+974](https://congbaocdn.chinhphu.vn/CongBaoCP/CongBao/2025/7/45585/57756-1-973-974.pdf)
5. [Nghị định 262/2025/NĐ-CP, Công báo](https://congbaocdn.chinhphu.vn/CongBaoCP/VanBan/2025/10/46405/59379-1-20251505-1506262-2025-nd-cp.pdf)
6. [Nghị định 125/2026/NĐ-CP, Công báo 237](https://congbao.chinhphu.vn/cong-bao/cong-bao-so-237-ngay-21-04-2026-47155.htm)
7. [Quyết định 2557/QĐ-BKHCN](https://mst.gov.vn/van-ban-phap-luat/25415.htm)
8. [Thông tư 43/2024/TT-BYT, bản dịch (thứ cấp)](https://anlawvietnam.com/wp-content/uploads/2025/02/No.-43-2024-TT-BYT.pdf)
9. [Interspeech 2025, Code of Ethics for Authors](https://www.interspeech2025.org/authors-code-of-ethics)
10. [IEEE Author Center](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/)
11. [ARR Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
12. [MDPI Research and Publication Ethics](https://www.mdpi.com/ethics)
13. [Tomashenko và cộng sự, The First VoicePrivacy Attacker Challenge](https://arxiv.org/abs/2504.14183)
