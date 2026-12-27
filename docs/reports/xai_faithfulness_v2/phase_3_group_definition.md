# Phase 3: định nghĩa nhóm

Code: `scripts/xai_v2/phase3_groups.py`. Bốn nhóm **không chồng nhau và phủ kín** câu (có test đếm từng mẫu âm thanh).

| Nhóm | Định nghĩa | Lưu ý |
|---|---|---|
| `target` | Khoảng M2 của âm đích | Với âm bị bỏ (deletion), vùng này không chứa âm đích thật |
| `near` | Tiếng nói cách mép âm đích ≤ 100 ms | Chứa chuyển tiếp ngữ âm hợp lệ; đây **không** phải "nền" |
| `far` | Phần tiếng nói còn lại | Cũng là ngữ cảnh ngôn ngữ hợp lệ |
| `silence` | sil/sp của M2 và mọi chỗ không âm nào phủ | Có thể chứa hơi thở hoặc đuôi âm do căn lệch |

- Quy tắc ưu tiên: đích > khoảng lặng > tiếng nói. Mốc 100 ms là mốc của nhánh cũ, giữ nguyên.
- G5 (nhiễu chồng tiếng nói) **không dùng**: dữ liệu không có nhãn này. Nhiễu thêm vào thuộc Phase 4.
- Phân tích song song: vành khoảng cách 0–40, 40–100, 100–200, 200–400, > 400 ms; và đúng hai âm liền kề, bất kể dài ngắn.
- Thời lượng và năng lượng từng nhóm: `results/xai_faithfulness_v2/phase_3/plan.json`. Không nhóm nào rỗng trong mẫu.

## Bỏ một nhóm nghĩa là gì

Thay nhóm đó bằng tiếng nền lấy từ khoảng lặng thật của **người nói khác** cùng bộ dữ liệu, chỉnh về mức khoảng lặng của chính câu, nối mềm 5 ms bên trong nhóm. Phần giữ lại không đổi một mẫu nào.

Đây là phép **bỏ** (removal, kiểu interventional): không phải thay âm, không phải phân phối có điều kiện. Câu bị khoét thành nền là câu không tự nhiên, nên kết quả chỉ nói về phản ứng với phép bỏ này. Không dùng counterfactual ngữ âm của Phase 2 vì cổng đã trượt.
