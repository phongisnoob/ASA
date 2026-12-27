# Phase 1: review độc lập trước khi chạy

Ngày 2026-12-27, trên commit `fd0a8cb`, trước mọi lần chạy Phase 1. Hai agent làm việc riêng, chỉ đọc repo, không dùng GPU và không tính bốn giả thuyết trên mẫu đã chốt. Đây là review của agent AI, **không** thay cho review của người. Bản sửa chưa được agent nào soát lại.

Số trong bảng là kết quả trên **dữ liệu và mạng giả** của agent, không phải kết quả trên giọng nói.

## Công thức và thống kê

| # | Mức | Phát hiện | Kiểm lại | Xử lý |
|---|---|---|---|---|
| 1 | cao | H4 đạt cả khi nhãn chỉ là nhiễu: ba head "thật" chung một bộ nhãn, ba head hoán vị mỗi head một bộ. H4 = 0,31–0,36, p = 0,002 | Chạy lại 2 lần: 0,35 và 0,33 | Giữ phép kiểm định, thu hẹp kết luận, thêm đối chứng cùng nhãn nhiễu |
| 2 | cao | H2 đạt trên mạng chưa học gì; dấu của H1 ở đó đổi theo cách khởi tạo | Chạy lại, cùng chiều | Thu hẹp kết luận, thêm H1, H2 của model ngẫu nhiên |
| 3 | cao | Cổng AUC của H4 có mức null sai: AUC 0,65 dù không rò rỉ | Chạy lại, trùng số | Ghép cặp trong từng ô người nói × âm |
| 4 | cao | H3 gồm cả tiền huấn luyện, và phụ thuộc cách khởi tạo | Chạy lại, cùng chiều | Thu hẹp kết luận, thêm cách khởi tạo của `transformers` |
| 5 | vừa | Kế hoạch cho viết "IG phụ thuộc baseline" từ một phép không có ý nghĩa | Đọc kế hoạch | Chuyển sang khoảng tin cậy của chính ρ |
| 6 | vừa | H4 vẫn được ghi ra khi cổng không đạt | Đọc code | Không tính H4 nữa |
| 7 | vừa | Thiếu phép so head với branch tham chiếu | Đọc code | Thêm vào bước `heads` |
| 8 | vừa | Phép kiểm "đầu ra đã đổi" bỏ sót khi chỉ một nửa phần được khởi tạo lại | Chạy lại | Kiểm từng module |
| 9 | thấp–vừa | Phân tầng đếm âm thay vì đếm câu | Chạy lại | Lấy trung bình trong câu trước |
| 10 | thấp–vừa | Phân tích độ nhạy có thể đổi kết luận chỉ vì mất người nói | Chạy lại | Báo số người nói cạnh mỗi thay đổi |
| 11 | thấp | H3, H4 chỉ nói về đúng các seed và head này | Suy luận | Ghi vào kế hoạch |
| 12 | thấp | Ca Δ nhỏ không bao giờ bị gắn cờ không hội tụ | Đọc code | Tính cờ theo residual tuyệt đối |
| 13 | thấp | `aggregate` không đòi `recheck` | Đọc code | Bắt buộc, và phải cùng bộ bản đồ |

## Code và test

| # | Mức | Phát hiện | Kiểm lại | Xử lý |
|---|---|---|---|---|
| 1 | cao | Kiểm tra trọng số chạy sau khi đã lưu, chạy lại là lách qua được | Đọc code, có test | Kiểm trước khi lưu từng bản đồ |
| 2 | cao | NaN ở đặc trưng, logit và bước `faith` không bị chặn | Đọc code, có test | Tính lại một lần, không giữ trong cache, đánh dấu |
| 3 | cao | `recheck` hỏng khi gặp NaN | Đọc code, có test | So trạng thái trước, rồi mới so cosine |
| 4 | cao | `recheck` mất tiến độ khi bị ngắt | Đọc code, có test | Lưu từng ca |
| 5 | cao | `pilot` hỏng khi chạy tiếp | Đọc code, có test | Lưu thời gian trong từng bản ghi |
| 6 | vừa | Hết bộ nhớ GPU và lỗi GPU không tự khởi động lại | Đọc code, có test | Tiến trình giám sát như v1 |
| 7 | vừa | `aggregate` nhận dữ liệu chưa đủ | Đọc code, có test | Từ chối |
| 8 | vừa | Ước tính của `pilot` cao hơn thực tế | Đọc code, có test | Quy theo giây âm thanh, từng bộ; đo cả `faith` |
| 9 | vừa | Trùng phát hiện 7 ở trên | | |
| 10 | thấp | Mất một bản ghi sau dòng ghi dở | Đọc code | Thêm xuống dòng khi mở |
| 11 | thấp | Hai tiến trình cùng ghi một file | Đọc code | **Không sửa:** dòng hỏng bị bỏ và được tính lại. Đã ghi "không chạy hai bước cùng lúc" |
| 12 | thấp | Một test phụ thuộc số luồng CPU | Đọc code | Sửa test |
| 13 | thấp | Thiếu head hoán vị 4, 5 chỉ lộ ra ở cuối | Đọc code | Kiểm khi mở cache |

Ngoài ra, sửa code của các bước sau (`recheck`, `pilot`, `aggregate`) không còn làm mất hiệu lực các bản đồ đã tính.

**Kiểm tra bằng đột biến.** Agent cài 50 lỗi nhỏ vào bản sao của code; test cũ chỉ bắt được 11. Sau khi thêm test, tôi cài lại 31 lỗi quan trọng nhất, và test bắt được cả 31.

## Chưa kiểm

- Hành vi sau một lỗi GPU thật: lần chạy thử không gặp lỗi nào phải khởi động lại. Bộ nhớ và thời gian đã đo, xem mục 10 của kế hoạch.
- Độ lớn thật của các phát hiện 1–4 trên XLS-R và giọng nói.
- Cosine giữa hai lần tính có thể dưới 0,999 nếu sai số làm tròn đổi số bước tích phân ở gần mốc 5%. Nếu gặp, `recheck` sẽ dừng.

# Review kết quả, sau khi chạy

Ngày 2026-12-27. Hai agent mới, làm việc riêng, chỉ đọc repo.

**Agent thống kê** tính lại từ bản ghi thô, không dùng `phase1_stats.py`: bảy phép kiểm định, phân tích độ nhạy, độ ổn định, đối chứng, Comprehensiveness/Sufficiency đều trùng (lệch tối đa 3e-12).

**Agent kiểm phát biểu** đối chiếu mọi con số trong báo cáo, xem bốn hình và chạy lại test.

| Mức | Phát hiện | Kiểm lại | Xử lý |
|---|---|---|---|
| cao | "Khung mạnh nhất ổn định hơn" là sai: chỉ dấu ổn định, còn 51–58% số khung ở lại nhóm cao nhất | Tính lại, trùng | Sửa câu, thêm số |
| cao | "Không có bằng chứng tập trung nhờ học" quá rộng | Đọc `sanity_randomization.json` | Giới hạn vào H3, thêm số của 7c19bf8 |
| vừa | H3 đổi dấu theo độ rộng cửa sổ | Tính lại, trùng | Thêm bảng thăm dò |
| vừa | Mức tham chiếu của H1 chung baseline nên khá chặt | Tính lại, trùng | Thêm giải thích và số |
| vừa | Câu về \|Δf\| < 0,1 chỉ đúng với DirectMDHead | Đọc bảng | Sửa |
| vừa | Cosine khi đổi baseline thấp hơn Spearman, chưa nêu | Đọc CSV | Thêm |
| vừa | H2 gộp ba biến đổi rất khác nhau, chưa nêu | Tính lại, trùng | Thêm |
| vừa | Thiếu khoảng tin cậy theo câu | Đọc JSON | Thêm |
| vừa | Phép so hai GPU chỉ có một người nói, lẫn 25 bản đồ không phải IG | Chạy lại | Bỏ 25 bản đồ, nêu phạm vi |
| thấp | Vài câu làm tròn hoặc diễn đạt rộng quá | Đọc | Sửa |

**Chưa ai kiểm:** bản thân phép tính IG trên GPU ngoài bước tính lại 5%; AUC từ file head; phần tầng chia theo loại âm.
