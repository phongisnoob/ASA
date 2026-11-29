# Tóm tắt thí nghiệm ASA M3 Giai đoạn 1

Đã cài đặt khung nhận dạng phone âm học dùng XLS-R 300M với encoder đóng băng và đầu CTC tuyến tính có thể huấn luyện. Thứ tự 40 lớp được nạp từ inventory M2 và đối chiếu với inventory M4. Bộ tạo nhãn chỉ dùng TextGrid `/annotation` được con người kiểm tra: nhãn thay thế/chèn lấy phone người nghe nhận thấy, nhãn xóa không thêm phone, còn `err`, biến thể có dấu `*` và câu có đoạn nhãn không hỗ trợ bị loại toàn bộ khỏi tập đích. ID thống nhất theo mẫu `SPEAKER_recording`, ví dụ `HQTV_arctic_a0005`; bản manifest ID cũ được sao lưu và có CSV ghi lại từng phép đổi.

Kho dữ liệu hiện có gồm 1.132 WAV nhưng chỉ thuộc người nói HQTV; có 150 TextGrid chú giải thủ công và 5.818 khoảng phone. Bộ kiểm toán đếm 4.590 nhãn phone phân tích được trên toàn bộ chú giải; 113 câu đủ điều kiện chứa 3.497 phone thực. Có 37 câu bị loại, kéo theo 1.093 phone phân tích được bị loại cùng câu. Không thể tạo train/validation/test độc lập theo người nói từ một người nói. Vì vậy lệnh tạo split đã dừng có chủ đích; chưa tải checkpoint XLS-R, huấn luyện, suy luận âm thanh bằng model hoặc đánh giá PER. Không có kết quả thực nghiệm nào được suy diễn từ kiểm thử tổng hợp.

Đường audio M3 được buộc dùng chính WAV mono 16 kHz PCM16 đã chuẩn hóa bởi M2. M3 so SHA-256 với corpus manifest M2 và xuất hash của đúng file đó để M4 so với M2.
