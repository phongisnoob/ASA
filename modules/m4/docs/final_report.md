# Báo cáo triển khai cuối cùng – ASA M4 (cập nhật tích hợp M2 v1.0)

> **Bản chụp lịch sử:** báo cáo này ghi trạng thái trước khi truy cập được M2/M3 và nhãn L2-ARCTIC thật. Các khẳng định bên dưới rằng không có dữ liệu hoặc kết quả thực nghiệm đã được thay thế bởi [báo cáo giao thức LOSO M4 ngày 2026-12-08](../../../docs/reports/m4_loso_protocol_2026-12-08.md). Nội dung về các sửa đổi tích hợp M2 ban đầu vẫn là lịch sử triển khai, không phải trạng thái kiểm chứng hiện tại.

> **Điều quan trọng nhất cần đọc:** yêu cầu cập nhật này nói gói M2 thật và các JSON căn chỉnh thật có sẵn ở `../m2/`.
> **Trong môi trường thực thi của M4, thư mục này không tồn tại** (đã tìm toàn bộ hệ thống tệp; thư mục tải lên trống; không có
> `phone_to_id.json`, `id_to_phone.json`, `phoneme_inventory.json`, `docs/data_contract.md` của M2, hay `S001/S002/S003.json` thật).
> Vì vậy **không có hạng mục nào trong báo cáo này được xác minh bằng cách mở file M2 thật**. Phần sửa lỗi dựa trên các thông tin cấu trúc **do chủ sở hữu M2 nêu trong yêu cầu**
> (xem mức A bên dưới) và được kiểm thử bằng **fixture theo hợp đồng** – không phải bản sao file M2 thật. Để thực hiện đúng việc kiểm toán trên file thật, M4 nay có lệnh
> `asa-m4 audit-m2 --m2-root ../m2` (chỉ đọc).
>
> Không có kết quả đánh giá thực nghiệm nào; không có số liệu hiệu năng MDD. Test phần mềm qua **không** có nghĩa M4 đã được kiểm chứng khoa học.

## 1. Bốn mức bằng chứng (tách bạch)

### 1.1. Đã xác minh với schema M2 thật
**Không có hạng mục nào được tác giả M4 xác minh trực tiếp trên file M2 thật** (file không truy cập được).
Các điều sau được cài đặt theo mô tả của chủ sở hữu M2 (mức A) và *chưa* được đối chiếu với file thật:

| Mô tả từ chủ sở hữu M2 | Trạng thái trong M4 |
|---|---|
| `canonical_phones[]`: `index, word_index, token, variant_id, base_phone, phone_id, stress` (+ `ipa_display`, `selection_method`) | đọc nghiêm ngặt, giữ nguyên `index`/`word_index`/`stress` (kể cả 0), kiểm tra `phone_id` với kho |
| hash audio ở `provenance.inputs.audio.sha256` | đọc, kiểm tra định dạng 64-hex, so với M3 |
| `tokens` là dictionary; `word_alignments[].label`; cờ chất lượng thông tin; `alignment_metadata` | đọc khoan dung; `label` và token-dictionary được dùng để lấy chữ của từ |
| kho phone: 39 ARPABET, ID 1–39, blank 0, `asa-arpabet-cmu39` `1.0.0`; `DH` = 10 | nạp đầy đủ qua `--phone-to-id`; chỉ `DH = 10` là giá trị thật được biết |

### 1.2. Đã xác minh với hợp đồng M3 tổng hợp
Toàn bộ đường ống M2+M3→M4 chạy trên (a) dữ liệu tổng hợp từ các bản đầu và (b) **fixture M2 theo hợp đồng + M3 tổng hợp** (`tests/fixtures/m2_contract.py`,
`m2_v1_contract_style_S001.json`, `synthetic.m3_from_m2`). Hợp đồng M3 vẫn là **đề xuất v1.0**; `audio_sha256` của M3 nay được kiểm tra định dạng.

### 1.3. Chưa xác minh với suy luận M3 thật
Chưa có đầu ra M3 thật: thời gian khung, `scores_type`, `decoding_mode`, thang hậu nghiệm thực tế, tính độc lập của chuỗi giải mã đều chưa kiểm chứng.

### 1.4. Chưa đánh giá với nhãn MDD của người
Không có nhãn; không có số liệu Precision/Recall/F1/FAR/FRR/DER thực nghiệm. Các chỉ số F1 = 1 trong test tổng hợp chỉ chứng minh việc ghép dữ liệu đúng.

## 2. Lỗi tích hợp đã tái hiện và sửa

Mỗi lỗi được **tái hiện trước khi sửa** bằng fixture theo hợp đồng ("red"), rồi sửa ("green"):

| # | Lỗi (trên fixture theo hợp đồng) | Trước khi sửa | Sau khi sửa |
|---|---|---|---|
| FIX 1 | Bộ đọc `canonical_phones` không biết khóa `base_phone` | `canonical_phones = None` (kỳ vọng 13 phone), cảnh báo `canonical_phones_unparsed`; **phát hiện phone mục tiêu thiếu khoảng bị tắt lặng lẽ** | 13/13 phone, đủ trường; kiểm tra `phone_id` với kho; phát hiện thiếu khoảng hoạt động; phần tử sai ⇒ `M2SchemaError`; danh sách không đọc được ⇒ cờ nói rõ việc kiểm tra bị bỏ qua |
| FIX 2 | `_find_audio_hash()` không đọc `provenance.inputs.audio.sha256` | `audio_sha256 = None` ⇒ không phát hiện được hai bản ghi âm khác nhau | đọc đường dẫn lồng nhau; kiểm tra 64-hex (M2 và M3); mâu thuẫn trong một bản ghi ⇒ lỗi; khác nhau giữa M2/M3 ⇒ `InputMismatchError`; thiếu ⇒ theo `require_audio_hash_match` |
| FIX 3 | Trạng thái `verified_against_m2_phone_ids` bật lên khi **chỉ một** id mẫu khớp | so sánh một phần bị gọi là "đã xác minh" | bốn trạng thái; ghi số phone đã quan sát / chưa quan sát, nguồn, SHA-256 của file, vân tay; `require_verified` đòi ánh xạ đầy đủ từ file |

Các thay đổi đi kèm: kiểm tra nhất quán `canonical_phones` ↔ `phone_alignments` (mã mới `canonical_target_inconsistent`; cờ chỉ số không liên tục);
lấy chữ của từ thêm từ token-dictionary và `canonical_phones[].token` (cảnh báo khi các nguồn bất đồng); lệnh `asa-m4 audit-m2`; `configs/real_m2.yaml`.
Ngữ nghĩa của `inventory.require_verified` đã đổi (nay đòi ánh xạ đầy đủ từ file), kèm cập nhật chú thích cấu hình.

**Các safeguard được giữ nguyên:** `realized_phone`/`aligned_label` không bao giờ là bằng chứng; chưa hiệu chỉnh ⇒ không có quyết định dứt khoát; chống rò rỉ người nói;
CTC blank = 0; sai id không bao giờ bị tự đổi; khớp `sample_id`/`speaker_id`/hash audio; ánh xạ thời gian khung. Toàn bộ 199 test cũ vẫn tồn tại và đạt.
**Chỉ 4 test cũ được đổi**, đều theo hướng chặt hơn (không test nào bị xóa hay nới lỏng): ba test kỳ vọng trạng thái "đã xác minh" nay kỳ vọng `observed_ids_match_partial_only` kèm số đếm chính xác;
một test dùng chuỗi `"ABCDEF"` làm "hash" nay dùng hash 64-hex thật (và có thêm test từ chối hash sai định dạng).

## 3. Kết quả kiểm thử thật (lần chạy cuối; báo cáo gốc ở `outputs/test_reports/`)

| Hạng mục | Kết quả |
|---|---|
| Kiểm thử đơn vị | **253 passed** |
| Kiểm thử tích hợp | **14 passed** |
| Tổng | **267 passed** (trước cập nhật: 199). Trong đó **67** là test mới cho hợp đồng M2 + `audit-m2` (`real_m2_contract_tests.txt`) |
| Độ phủ dòng | **96%** (3050 câu lệnh, 132 chưa phủ) |
| `ruff check src tests tools` | All checks passed |
| `mypy src/asa_m4` | Success: no issues found in 47 source files |
| Kiểm tra đột biến (`tools/mutation_check.py`) | **16/16** lỗi cố ý chèn đều làm test thất bại (8 cũ + 8 cho các sửa FIX 1–4) |
| `python tools/final_audit.py` | **19 đạt, 0 lỗi, 5 không thể xác minh ở đây** |
| Cài từ wheel mới build trong venv sạch (chạy ngoài kho mã) | Thành công: `asa-m4 audit-m2` chạy được từ gói đã cài trên package stand-in theo hợp đồng; tài nguyên kho phone kèm theo nạp được; chỉ cần NumPy + PyYAML |

Python 3.12.3, Linux. **Chưa kiểm chứng:** Windows; gói M2 hiện có không bị ảnh hưởng (M4 không import/ghi M2).
Năm mục "không thể xác minh ở đây" của `final_audit.py`: (1) đối chiếu với **file M2 thật**; (2) suy luận với M3 thật; (3) nhãn người/hiệu năng; (4) Windows; (5) gói M2 hiện có.

## 4. Danh sách file thay đổi so với bản trước

**Thêm mới (8):**

* `configs/real_m2.yaml`
* `outputs/test_reports/real_m2_contract_tests.txt`
* `src/asa_m4/hashing.py`
* `src/asa_m4/validation/m2_audit.py`
* `tests/fixtures/m2_contract.py`
* `tests/fixtures/m2_v1_contract_style_S001.json`
* `tests/unit/test_m2_audit.py`
* `tests/unit/test_real_m2_contract.py`

**Sửa đổi (35):**

* `README.md`
* `configs/default.yaml`
* `docs/algorithm.md`
* `docs/architecture.md`
* `docs/data_contract.md`
* `docs/limitations.md`
* `docs/final_report.md`
* `examples/example_outputs/S001_mdd.synthetic_calibrated_FORMAT_DEMO.json`
* `examples/example_outputs/S001_mdd.uncalibrated.json`
* `examples/sample_config.yaml`
* `outputs/test_reports/coverage.txt`
* `outputs/test_reports/coverage.xml`
* `outputs/test_reports/final_audit.txt`
* `outputs/test_reports/integration_tests.txt`
* `outputs/test_reports/mutation_check.txt`
* `outputs/test_reports/mypy.txt`
* `outputs/test_reports/unit_tests.txt`
* `src/asa_m4/adapters/m2_adapter.py`
* `src/asa_m4/adapters/m3_adapter.py`
* `src/asa_m4/cli.py`
* `src/asa_m4/config.py`
* `src/asa_m4/inventory.py`
* `src/asa_m4/pipeline.py`
* `src/asa_m4/schemas/m2_input.py`
* `src/asa_m4/schemas/m4_output.py`
* `src/asa_m4/validation/alignment_validator.py`
* `src/asa_m4/validation/input_validator.py`
* `src/asa_m4/validation/inventory_validator.py`
* `tests/fixtures/synthetic.py`
* `tests/integration/test_cli_and_pipeline.py`
* `tests/unit/test_acoustic_scoring.py`
* `tests/unit/test_input_validation.py`
* `tests/unit/test_m2_tolerant_parsing.py`
* `tools/final_audit.py`
* `tools/mutation_check.py`

**Không xóa file nào.**  File mã nguồn mới: `src/asa_m4/hashing.py`, `src/asa_m4/validation/m2_audit.py`. File thay đổi hành vi: `m2_adapter.py`, `m2_input.py`, `inventory.py`, `inventory_validator.py`, `alignment_validator.py`, `input_validator.py`, `m3_adapter.py`, `pipeline.py`, `cli.py`, `m4_output.py` (mã lý do mới).

## 5. Việc cần làm tiếp (theo thứ tự)

1. **Chạy kiểm toán thật:** `asa-m4 audit-m2 --m2-root ../m2 --output outputs/m2_audit.json` (thêm `--alignment-dir` nếu JSON căn chỉnh ở nơi khác). Đọc kỹ `findings`/`errors`:
   khác biệt kho phone so với bản kèm theo, `id_to_phone.json`/`phoneme_inventory.json` nhất quán không, mọi JSON có parse được không, hash audio có mặt không, **từ vựng cờ chất lượng thật**.
2. Điền `alignment_qc.error_flag_codes` / `info_flag_codes` / `word_blocking_flag_codes` theo từ vựng thật; chạy với `--phone-to-id <M2>/configs/phone_to_id.json --config configs/real_m2.yaml`
   (`require_verified: true`) và xác nhận `phone_inventory.verification` là `full_mapping_loaded_from_file_and_observed_ids_match`.
3. Nếu `audit-m2` báo hình dạng M2 khác mô tả (ví dụ tên khóa trong `tokens[]`, dạng `canonical_target_phone`), gửi lại kết quả để chỉnh bộ đọc – các phần đó vẫn ở mức B (`data_contract.md` §1.5).
4. Sau đó mới tích hợp M3 thật, kiểm toán chú thích, chia người nói, hiệu chỉnh dev, đánh giá test một lần (xem `docs/limitations.md` §3).

---

## Phụ lục: báo cáo triển khai ban đầu (tóm tắt, vẫn còn hiệu lực trừ chỗ đã nêu ở trên)

* **Đã cài đặt:** bộ đọc M2/M3 + xác thực; kho phone; xử lý điểm (logits/xác suất/log-xác suất, softmax đúng một lần); ánh xạ khung↔phone; điểm GOP-like + bằng chứng;
  giải mã CTC; căn chỉnh chuỗi; ứng viên thay thế/xóa/chèn; bộ phân loại quyết định; gộp theo từ; hiệu chỉnh (ngưỡng toàn cục/theo phone, Platt, isotonic, auto CV theo người nói);
  bộ đánh giá; chia theo người nói + chặn rò rỉ; độ nhạy ranh giới; JSON xác định; CLI; cấu hình YAML nghiêm ngặt; tài liệu tiếng Việt.
* **Không có ngưỡng cố định** trong mã (có test quét mã nguồn); chưa hiệu chỉnh ⇒ `scored_uncalibrated` và quyết định `uncertain`.
* **Phát hiện và sửa trong quá trình làm ban đầu:** nhiễu dấu phẩy động khi chọn khung; `auto` chọn phone-specific do chênh lệch F1 ≈ 0,007 trên dữ liệu nhiễu (thêm `cv_selection_tolerance`);
  danh tính "đối thủ tốt nhất" vô nghĩa khi hòa ở sàn nhiễu (thêm `competitor_tie_count`); bộ phân loại dùng `**dict` không kiểu (tái cấu trúc để mypy kiểm tra được).
* **Tài liệu tham khảo [3] (Shahin et al.)** nằm sau tường phí: chỉ đọc được bản arXiv/tóm tắt; đã ghi rõ ở `references.md`.
