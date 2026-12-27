# Phase 2: review độc lập

Ngày 2026-12-27, trên commit `6efdff9`. Ba agent AI làm việc riêng, chỉ đọc repo, không dùng GPU. Đây **không** thay cho review của người hay của chuyên gia ngữ âm. Bản sửa chưa được agent nào soát lại.

**Kết luận chung:** số liệu khớp; không tìm thấy lỗi code nào gây ra việc giám khảo trượt; Phase 2 chưa qua cổng.

## Công thức và thống kê

Đã tính lại bằng code riêng: P3, các phép phụ, khoảng tin cậy, p, Holm và độ chính xác của hai giám khảo đều trùng. Thuật toán CTC tự viết trùng PyTorch tới 3e-14 trên 24 âm. Căn chỉ số âm đúng 100%.

| # | Mức | Phát hiện | Kiểm lại | Xử lý |
|---|---|---|---|---|
| 1 | cao | Bài kiểm dùng lỗi người học, khó hơn việc phân biệt hai âm đọc đúng mà bản ghép cần | Tự tính lại, trùng số | Ghi vào báo cáo; **không** gỡ chặn |
| 2 | cao | Dải đối chứng của nguyên âm phần lớn là vùng F2 | Tự tính lại: 56/79 | Ghi vào báo cáo |
| 3 | vừa | Dấu của P3 đi theo dải bị xóa hẳn | Tự tính lại | Thêm dòng vào bảng |
| 4 | vừa | "Chiều lại đảo" nói quá | Đọc lại số | Sửa câu |
| 5 | thấp | Gộp hai giám khảo bằng model học thêm thì nguyên âm và nhóm "khác" qua 0,75 | **Chưa tính lại** | Không dùng: làm sau khi biết kết quả và không còn hai giám khảo độc lập |
| 6 | thấp | Vài ký hiệu IPA dùng chung cho hai âm | Tự tính lại khi bỏ các cặp đó: vẫn trượt | Ghi vào báo cáo |

## Ngữ âm và phát biểu

Đã đối chiếu các con số chính trong báo cáo với file kết quả: khớp. Một số mục chỉ đọc, chưa tính lại.

| # | Mức | Phát hiện | Xử lý |
|---|---|---|---|
| 1 | cao | Hiệu dương khi bỏ hết hai dải chỉ do nhóm "khác" | Tự tính lại; thêm dòng vào bảng |
| 2 | cao | Hiệu dương đó có thể chỉ là độ nhạy với tần số thấp | Thêm vào báo cáo |
| 3 | cao | Không nói ranh giới âm lấy từ M2 | Thêm vào báo cáo |
| 4 | vừa | Dải đặc trưng của âm tắc, âm xát, nguyên âm thô về ngữ âm | Nêu cụ thể ở phần giới hạn |
| 5 | vừa | "Phép này khó hơn" viết như đã chứng minh | Thay bằng kết quả thăm dò, có số |
| 6 | vừa | "Nhạy nhất với hai dải thấp" chỉ đúng khi lấy trung bình | Sửa câu |
| 7 | thấp | Số ở mục 4 là của cả tập test; nhãn trục hình; tiêu đề kế hoạch; commit trong manifest | Đã sửa |

## Code và test

Chạy lại từ dữ liệu thô: bốn file kết quả trùng từng byte. Agent cài 49 lỗi nhỏ vào bản sao; test cũ bắt được 18.

| # | Mức | Phát hiện | Xử lý |
|---|---|---|---|
| 1 | cao | Phần chấm giám khảo không có test | Thêm test cho ngưỡng, chia người nói, bootstrap, cổng |
| 2 | cao | Phần tổng hợp P3 không có test | Thêm test từ bản ghi tới Holm |
| 3 | vừa | `aggregate` nhận file thiếu hoặc lặp dòng | Từ chối nếu không đúng mẫu đã chốt |
| 4 | vừa | `load` gộp cả file cũ, bỏ qua giá trị vô hạn | Từ chối cả hai |
| 5 | thấp | Chưa có test về nguồn âm | Đã viết cùng cổng thứ hai |

Sau khi thêm test, tôi cài lại đúng 49 lỗi đó: bắt được 39. **Mười lỗi còn lọt:** hai lỗi bảng ký hiệu và mức sàn; hai lỗi đọc nhãn; chuẩn hóa theo câu gốc; bỏ câu đã dùng; nối mềm khi che dải; và ba chi tiết chọn dải. Các chỗ này mới chỉ được đọc lại.

Các chốt kiểm mới không làm đổi kết quả đã báo cáo.

## Review cổng thứ hai (một agent, độc lập)

Kết luận: cổng trượt là thật, không có lỗi code nào giải thích được. Reviewer tự viết lại phép chấm CTC, ngưỡng và cách chia nhóm, và ra cùng số (lệch nhiều nhất 0,01 ở một ô).

| Mức | Phát hiện | Xử lý |
|---|---|---|
| trung bình | Nói "giám khảo nghe ngữ cảnh" là quá mạnh; họ có phản ứng yếu với đoạn bị thay | Đã viết lại mục 2b, thêm mức dịch và mức cần. Tiêu đề commit `e11234e` vẫn giữ cách nói cũ |
| trung bình | Bằng chứng nhiễu bị chọn lọc, thiếu âm tắc và nhóm "khác" | Đã báo đủ bốn nhóm, thêm mốc 50% và bản có GOP |
| trung bình | "Không phải do ranh giới M2" quá rộng | Đã giới hạn ở ba nhóm |
| thấp | (c) đạt cao nhờ J3; 15%/27% có tính GOP; "khác" của EpaDB chỉ một cặp; câu cuối khái quát quá | Đã sửa cả bốn |

Không tính lại: khoảng tin cậy, J3 và `splice_context.json`.
