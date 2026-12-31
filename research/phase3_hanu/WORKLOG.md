# Nhật ký giai đoạn 3

Ngày 2026-12-31. Branch `research/asa-unified-pronunciation-assessment`. Commit xuất phát: `3e84f20`.

## Đã làm

| Bước | Ai | Kết quả |
|---|---|---|
| Kiểm tra trạng thái repo và CI | Lead | Sạch, CI 11/11 ở `3e84f20` |
| A: tài liệu | Agent AI | V.E Corpus 2017 làm sai câu "đầu tiên" |
| B: protocol | Agent AI | Protocol V2, bản nháp |
| C: thống kê | Agent AI | Mô phỏng có seed, chạy lại trùng từng byte |
| D: nguồn gốc dữ liệu | Agent AI | Giải thích được mọi chênh lệch số đếm |
| E: đạo đức | Agent AI | Checklist 15 mục, đọc văn bản luật gốc |
| speechocean762 | Lead | Chỉ xem metadata và tài liệu |
| F: phản biện | Agent AI | Bỏ phiếu NO-GO, chín phê bình |
| Tổng hợp | Lead | Đổi từ CONDITIONAL GO sang NO-GO |

Các luồng A–E không đọc báo cáo của nhau. F đọc tất cả.

## Lead đã sửa gì trong báo cáo của các luồng

- **D, E:** hai luồng không đọc README gốc của dữ liệu. Lead đọc phần phương pháp, điều kiện sử dụng và tên cột, rồi sửa kết luận: *có* lời khẳng định đồng thuận, *chưa có* văn bản.
- **A:** thêm kết quả theo loại âm của Ryu 2012 và Buckeye 2002 sau phản biện F. Bỏ một dòng về một bài đang được bình duyệt kín.
- **B, C, D và quy trình:** sửa các mâu thuẫn F nêu.
- **C:** thêm mục 5.6 và script đếm phụ âm cuối trên nhãn công khai; sửa kiểu dữ liệu và định dạng script, kết quả không đổi.

## Không làm

Không train, không suy luận, không sửa checkpoint, ASA Core hay code mô hình. Không nghe audio. Không mở nhãn hay văn bản đọc của HANU-Test. Không gán nhãn. Không tuyển hay liên hệ ai. Không nộp hồ sơ đạo đức. Không tải dữ liệu. Không gửi audio hay văn bản riêng ra ngoài. Không merge.

## Kiểm tra

- `pytest research/phase3_hanu/analysis`: 11 test đạt.
- Hai script chạy lại cho kết quả trùng từng byte.
- SHA commit cuối và CI: xem [bàn giao](../HANDOFF_NEXT_CHAT.md).

## Đang chặn

Văn bản đồng thuận và thỏa thuận HANU; phê duyệt đạo đức; toàn văn V.E Corpus và Luong 2026; đồng ý tải `scores.json` nếu cần.
