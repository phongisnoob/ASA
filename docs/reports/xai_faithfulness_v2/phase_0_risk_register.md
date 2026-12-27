# Phase 0: sổ rủi ro

**Kiểm chứng:** `A` = điều phối viên tự chạy lại hoặc đọc lại code và xác nhận; `B` = một sub-agent báo cáo kèm bằng chứng, chưa kiểm lại độc lập.
Không có rủi ro mức critical. Code v1 **chưa được sửa**: đây là baseline đóng băng.

## Mức high

| Mã | Rủi ro | Bằng chứng | Hệ quả | Cách xử lý |
|---|---|---|---|---|
| R01 `A` | `XLSRTrunk.hidden` lưu cache theo waveform, bỏ qua trọng số (`adapters.py:162`) | `test_hidden_follows_a_weight_change`, xfail strict | Kết quả v1 không bị ảnh hưởng, vì Adebayo đi đường không cache. Nhưng ngẫu nhiên hóa encoder rồi gọi `predict_*` hay occlusion sẽ nhận điểm của model **cũ** | Phase 1: xóa cache mỗi khi đổi hoặc khôi phục trọng số, hoặc thêm phiên bản trọng số vào khóa. `reinit.py` ở branch paper2 đã xóa cache. **Đã sửa trong v2 (2026-12-27):** `Trunk` ở `scripts/xai_v2/cache.py`. Code v1 giữ nguyên lỗi, vì đã đóng băng |
| R02 `A` | Fingerprint của cache trên đĩa bỏ sót nhiều đầu vào (`run_xai_demo.py`, `make_context`) | Thiếu encoder, checkpoint 7c19bf8, artifact OP1/OP2, alignment M2, audio đích, thiết bị, code M3/M4 và chính `run_xai_demo.py`. Băm byte thô, nên cùng một commit cho fingerprint khác nhau khi kiểu xuống dòng khác | Đổi checkpoint có thể dùng lại số cũ mà không báo; ngược lại, một checkout mới bỏ phí toàn bộ cache | v2 dùng khóa mới: hash checkpoint, waveform, cấu hình, code đã chuẩn hóa xuống dòng. Riêng cache v1 đã được xác minh, xem `phase_0_reproducibility.md`, mục 3–4. **Đã sửa trong v2 (2026-12-27):** `run_inputs` và `fingerprint` ở `scripts/xai_v2/cache.py` |
| R03 `A` | Tiêu chí E3 (mass trong âm đích > 2 lần ngẫu nhiên) **không phân biệt được model đã học với model ngẫu nhiên** | `test_an_untrained_model_passes_criterion_e3`. Thử rộng hơn: 24/24 model nhỏ ngẫu nhiên có lift 3,0–6,6 | "Attribution tập trung ở âm đích" đúng về mô tả, nhưng không chứng minh model **học được** cách dựa vào âm đích. E3 là tiêu chí duy nhất tạo ra kết luận tích cực của v1. Model thử rất nhỏ, chưa kiểm trên XLS-R | Phase 1: báo lift của model đã học **trừ** lift của model ngẫu nhiên hóa, trên XLS-R thật |
| R04 `A` | Vùng "lời nói xa trên 100 ms" thật ra là mọi lời nói ngoài âm đích, và dài hơn âm đích rất nhiều | `perturbations.py:133`, `test_v1_other_speech_starts_at_the_target_boundary`. Che riêng ±100 ms đã cho \|Δlogit\| trung bình 1,90–2,64, so với 2,38–3,94 của cả vùng | v1 **chưa đo** lời nói xa. Ý 3 của phần trả lời ngắn, mục 3.3, 3.4, slide 3 và 5 không được dùng nguyên văn. Độ dài bị che cũng chưa được tách | Dùng `near_speech`/`far_speech` và phép che cùng độ dài đã có ở các branch sau. Phụ lục 8.1 của branch paper2 đã đính chính nhãn này |
| R05 `A` | Khoảng tin cậy coi người nói là cố định | Tỉ lệ đảo OP2 khi đổi nền, DirectMD trên L2-ARCTIC: 1,52% [1,36; 1,69] theo câu, nhưng [0,49; 2,55] theo 4 người nói | Không được suy ra cho người nói mới. Với 4 người, kiểm định đổi dấu một phía có p nhỏ nhất là 1/16, nên L2-ARCTIC không thể là phép kiểm khẳng định | Báo thêm khoảng theo người nói. Phép kiểm khẳng định đặt trên EpaDB (10 người) |
| R22 `B` | Đầu vào, head, checkpoint và cache của v1 chỉ có trên một máy, không nằm trong git. Artifact OP1/OP2 của L2-ARCTIC còn ở ngoài repo, đường dẫn viết cứng (`run_xai_demo.py:51`) | Bảng đầu vào ở `phase_0_reproducibility.md`, mục 2. Chưa tìm bản sao ở ổ khác hoặc trên cloud | Hỏng ổ D là mất khả năng tái lập v1 | Sao lưu ít nhất cache, head, checkpoint LOSO, `7c19bf8_loso` và các bảng đã công bố |
| R23 `A` | Lệnh mặc định ghi đè kết quả cũ | `run_xai_demo.py --out` mặc định là `docs/reports/xai_audit`; `silence_probe.py` và `render_report.py` viết cứng thư mục đó; `--stage heads` luôn huấn luyện lại và ghi đè head | Có thể mất bản v1 chỉ vì chạy lại | Trên branch v2 không gọi trực tiếp các lệnh này; code v2 chỉ ghi vào `results/xai_faithfulness_v2/` |

### Tỉ lệ đảo quyết định OP2 khi thay khoảng lặng cùng bộ (R05)

| Bộ, hệ | Đã công bố, theo câu | Khoảng t theo người nói | Số người |
|---|---|---|---|
| L2-ARCTIC, DirectMD | 1,52 [1,36; 1,69] | [0,49; 2,55] | 4 |
| L2-ARCTIC, 7c19bf8 | 2,02 [1,81; 2,20] | [0,99; 3,05] | 4 |
| EpaDB, DirectMD | 1,44 [1,14; 1,74] | [1,02; 1,85] | 10 |
| EpaDB, 7c19bf8 | 0,98 [0,74; 1,24] | [0,60; 1,34] | 10 |

## Mức medium

| Mã | Rủi ro | Bằng chứng | Cách xử lý |
|---|---|---|---|
| R06 `A` | Phủ quyết bằng greedy decode của XAI khác M4 production: dùng tâm khung thay vì cả receptive field (`adapters.py`, `_matched`) | `phase_0/veto_timing.json`: 58 phủ quyết đổi; 8/20.122 quyết định lệch với bản công bố, về **0** khi dùng receptive field. Đây là nguyên nhân đầy đủ của độ khớp 0,9995 mà v1 chưa giải thích được | Sửa trong adapter v2. Ảnh hưởng lên tỉ lệ đảo chưa đo |
| R07 `A` | Câu văn không mới với model: 4 người L2-ARCTIC đọc cùng 150 câu | Đếm trực tiếp từ mã câu | Chỉ nói "người nói mới", không nói "câu mới". `B`: trên EpaDB hầu hết câu test cũng có ở tập dev |
| R08 `A` | Kết luận tích cực duy nhất (EpaDB, 7c19bf8) rất mong manh | Vế "dựa vào ngữ cảnh" dùng ước lượng điểm 0,567, trong khi CI [0,453; 0,677] chứa 0,5. Vế "dựa vào âm đích" phụ thuộc E3 (R03) | Coi cả bốn trường hợp là chưa kết luận |
| R09 `A` | Lớp dự đoán trong Comprehensiveness/Sufficiency lấy theo p ≥ 0,5, không theo quyết định OP2 | Khác nhau ở 13, 8, 4 và 3 trên 60 ca. `B`: tính lại theo OP2 thì cổng G2 vẫn đạt | v2 dùng quyết định OP2 |
| R10 `B` | Đối chứng xếp hạng ngẫu nhiên che ít tín hiệu hơn IG, vì đường chuyển 5 ms ăn vào từng đoạn rời | `A` cho cơ chế: 10 khung liền che 195 ms, 10 khung rời che 150 ms. `B` cho dữ liệu thật: khoảng 85% so với 76% ở k = 5% | Đối chứng bằng attribution dịch vòng, nhiều seed |
| R11 `B` | XAI không gọi bước kiểm phạm vi calibration của M4 | Hiện khớp cả 20 file, nhưng sai đường dẫn sẽ không bị phát hiện | Gọi bước kiểm đó trong v2 |
| R13 `A` | Adebayo chỉ hoán vị trọng số, một seed, 12 ca, không có mức tham chiếu, không đổi nhãn | `attributions.py`, `_shuffled_copy`. `B`: 3–9 trên 12 ca mỗi bước có sai số IG trên 5% | Phase 1 task 3 và 4 |
| R14 `B` | Phép dò khoảng lặng chỉ loại trừ tín hiệu lớn ở mức cả câu | Mốc "không đáng kể" 0,55 gần bằng đối chứng dương (0,555 và 0,576). Riêng tỉ lệ lỗi theo câu văn đã đoán tốt hơn đối chứng (0,564 và 0,602) | Viết "không phát hiện tín hiệu lớn ở mức câu". Thêm phép dò khoảng lặng sát từng âm |
| R15 `B` | Hai vế E1, E2 phụ thuộc cách trộn lớp và thang xác suất | Âm đúng không bị báo lỗi chiếm 71–81% và hiếm khi đảo. Theo logit, 7c19bf8 đổi **nhiều** hơn DirectMD, ngược với \|Δp\| | Chỉ số chính theo logit; "cảnh báo biến mất" là đồng chỉ số chính |
| R16 `B` | Độ bất định do nền thay thế chưa tính | Mỗi người nói chỉ có một kho nền khoảng 12 s | Lặp với nhiều lần rút nền |
| R17 `A` | Phân tích sâu chỉ tính một lần trên GPU từng trả sai số mà không báo | `run_xai_demo.py`, ghi chú trong `meta` | Tính hai lần hoặc đối chiếu CPU |

## Mức low

| Mã | Rủi ro |
|---|---|
| R12 `A` | Đoạn nằm sau khung cuối làm DirectMD gộp 0 khung. Xfail strict trong test; không có ca nào trong dữ liệu |
| R18 `A` | Ca Δ gần 0 không được đánh dấu. 1/240 ca mỗi baseline vượt 5%, ảnh hưởng tới trung bình không đáng kể (`B`) |
| R19 `A` | Attribution toàn 0 hoặc có NaN vẫn có thể được tính là "trúng" pointing |
| R20 `A` | Metadata v1 ghi commit `32304b6`, có trước code audit, và không ghi trạng thái chưa commit |
| R24 `B` | Không có test cho phần điều phối: chọn mẫu, nền thay thế, cache, aggregate, `decision_guide`. CI không cài Captum nên không bao giờ so IG với Captum |
| R21 `A` | Môi trường `.venv-xai` dùng cả gói của hệ thống (`include-system-site-packages = true`), không có lock file cho XAI |

## Phát biểu của v1: dùng được và không dùng được

**Còn đứng vững, trong phạm vi các người nói này:**
- Đổi khoảng lặng cùng bộ làm đảo 1,0–2,0% quyết định OP2.
- 4,2–10,4% cảnh báo biến mất khi đổi khoảng lặng.
- Che khoảng lặng tác động yếu hơn hẳn che âm đích.
- Đóng băng chuẩn hóa gần như không đổi kết quả.

**Không dùng nguyên văn:**
- "Lời nói xa tác động ngang âm đích" (R04).
- "7c19bf8 trên EpaDB dựa vào đoạn âm đích" (R03, R08).
- "Trong dữ liệu không có shortcut từ khoảng lặng" (R14).
- "Ngưỡng chốt trước khi xem số", trừ phép dò khoảng lặng.
