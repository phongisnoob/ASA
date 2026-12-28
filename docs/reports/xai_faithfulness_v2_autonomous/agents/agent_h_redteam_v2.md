# Agent H: phản biện độc lập V2 hiện có, lần 1

Ngày 2026-12-28. Tôi đọc code và bản ghi thô, tính lại bằng script riêng, chỉ dùng CPU. Đây là agent AI, không phải người.

## Kết luận

- **Không có lỗi mức nghiêm trọng (critical).** Mọi con số chính tôi tính lại đều khớp. Bản ghi hiện có khớp với code và trọng số hiện tại ở các mẫu tôi chấm lại.
- **Rủi ro lớn nhất cho việc làm tiếp là cache của Phase 2–5** (H1, H2): đổi model, dữ liệu hay code tạo nhiễu mà bản ghi cũ vẫn được dùng, không báo lỗi.
- **Tiếng nền "donor" trên EpaDB không như báo cáo mô tả** (H3): năng lượng phần lớn là tiếng ù dưới 20 Hz từ rất ít bản thu. Kết quả H1 và H2 của Phase 3 gần như không đổi khi tôi thay bằng nền đều hơn, nên đây là lỗi mô tả và lỗi thiết kế, chưa làm hỏng kết luận.
- **Hai phát biểu mạnh hơn bằng chứng:** H1 của DirectMD (H4) và "khóa theo trọng số và mọi đầu vào" (H1).

"Tái hiện" nghĩa là tôi đã chạy và thấy. "Đọc code" nghĩa là chỉ suy ra từ code. Các đường dẫn ngắn nằm trong `scripts/xai_v2/`.

## Phát hiện

### H1. Tên bản ghi Phase 4 và 5 bỏ sót gần hết đầu vào. Mức: cao. Tái hiện một phần.

`phase4_run.py:75-79` chỉ băm `phase4_conditions.py`, `additive_noise.py`, `phase3_groups.py`.

- **Tình huống hỏng:** thay `HEADS/epadb.pt`, rồi chạy lại `score`. Tên file không đổi, `finished()` (`phase4_run.py:82-89`) thấy đủ câu và bỏ qua tất cả. `aggregate` chỉ so danh sách câu (dòng 399), nên báo cáo số của model cũ dưới tên model mới.
- **Đã tái hiện:** đổi cách hoạt động của `baseline_wave` (hàm trong `scripts/xai/perturbations.py`) làm nhiễu hồng khác đi, mã vẫn là `d900453fea39`. Vậy docstring "Changes with the conditions, the noise and the groups" cũng sai: phần tạo nhiễu và mặt nạ nằm ở file không được băm.
- **Phát biểu sai:** bảng D của `final_handoff.md` ghi v2 "khóa theo trọng số và mọi đầu vào". Điều này chỉ gần đúng với Phase 1, và mâu thuẫn với bảng G của chính file đó.

Danh sách đầy đủ ở mục "Khóa cache bỏ sót gì".

### H2. Phase 2 và 3 không có khóa nào. Mức: cao. Đọc code.

- `phase3_run.py:154` ghi `scores.jsonl`; `aggregate` (dòng 352-364) chỉ kiểm hash của mẫu, không kiểm model, code, audio.
- `states.npz` chỉ ghi ở cuối (`phase3_run.py:198`) và `layers_of` (dòng 310) không so khóa với `scores.jsonl`. **Tình huống hỏng:** chấm lại, sập ở câu cuối, chạy bù `scores.jsonl` bằng cách khác: hình theo tầng dùng model cũ, bảng H1 dùng model mới. Hiện tại hai file khớp khóa (đã kiểm).
- `phase2_bands.py:146` và `259-269`: tương tự, chỉ kiểm mẫu. Đổi `characteristic_bands` trong `bands_design.json` sau khi chấm thì không bị phát hiện.
- `phase2_entrance.py:50-62`: điểm giám khảo chỉ gắn với số thứ tự token, không gắn với danh sách token, trọng số hay code.

### H3. Nền donor EpaDB là tiếng ù tần số thấp, mức không đều. Mức: vừa. Tái hiện.

Nguồn: `scripts/xai/run_xai_demo.py:390-425` (`make_donors`, `donor_pool`) nối khoảng lặng thô, không cân mức từng đoạn, không bỏ DC hay tần số thấp. `phase3_groups.py:70-79` rồi chỉnh **một** hệ số cho cả câu theo RMS toàn băng.

| Đo trên EpaDB | Kết quả |
|---|---|
| Kho nền Phase 4/5: phần năng lượng dưới 80 Hz / dưới 20 Hz | 93–95% / 91–93% ở 9 trong 10 người (người thứ 10, `spkr51`: 3%) |
| Nguồn chính của phần đó | một câu, `epadb_spkr51_12` (DC 0,002; lặng −36 dBFS, các câu khác −54 đến −63) |
| Mức theo đoạn 200 ms trong kho nền | −94 đến −30 dBFS |
| Kho nền Phase 3: năng lượng dưới 80 Hz | 54–64% ở 9 người, 1% ở `spkr51` |
| Phase 3: nền điền vào âm đích trừ mức lặng của chính câu, phần trên 80 Hz | trung vị **−13 dB**, 5–95%: −33 đến +11 dB |
| Chênh giữa ba donor tại cùng âm đích | trung vị 20 dB |

- **Vấn đề kèm theo:** mỗi kho chỉ 12–13 giây từ 9–14 câu, và các người nói dùng chung phần lớn số câu đó. Ba donor của Phase 3 là ba vị trí trong một băng (báo cáo đã nói); báo cáo chưa nói rằng mười người nói gần như chung một băng, nên khoảng tin cậy theo người nói không chứa phương sai do chọn nền.
- **Phát biểu sai:** `phase_3_group_definition.md` ghi "chỉnh về mức khoảng lặng của chính câu". Chỉ đúng cho trung bình cả câu và toàn băng. Một phần độ lệch là tự nhiên, vì trung vị của nền không đều luôn thấp hơn RMS.
- **Có làm hỏng kết luận không?** Tôi chấm lại cả 150 câu EpaDB trên CPU, với nền donor0 đã lọc trên 80 Hz, san đều theo 100 ms và khớp mức trên 80 Hz:

| | Donor0 trong bản ghi | Nền đã san đều |
|---|---|---|
| H1 DirectMD | 2,05 [0,59; 3,51] | 1,99 [0,74; 3,24] |
| H2 DirectMD | 0,33 [−0,53; 1,18] | 0,49 [−0,45; 1,43] |
| H1 7c19bf8 | 0,01 [−1,35; 1,36] | 0,38 [−1,19; 1,95] |
| H2 7c19bf8 | 1,51 [−0,01; 3,03] | 1,17 [0,17; 2,17] |

Kết luận về DirectMD giữ nguyên. H2 của 7c19bf8 chuyển từ chạm 0 sang trên 0 (p chưa hiệu chỉnh 0,006), nên "không kết luận được" ở đây phụ thuộc nền. Đây là phân tích hậu nghiệm.

**Phase 1 cũng bị:** phép `silence_swap` dùng donor không chỉnh mức (`phase1_maps.py:105-109`). Trên mẫu EpaDB, mức khoảng lặng đổi từ −21 đến +22 dB (5–95%). Nên không gọi nó là "biến đổi nhỏ" hay "nhiễu nhẹ" trên EpaDB.

### H4. H1 của Phase 3 so hai âm khác nhau, nên lẫn với tên âm. Mức: vừa. Tái hiện.

`phase3_run.py:40-59` rút ngẫu nhiên một âm sai và một âm đúng. Ở EpaDB chỉ **1 trong 150** cặp là cùng một âm. H1 vì vậy là "tương tác của âm X đọc sai trừ tương tác của âm Y đọc đúng".

Tôi hồi quy tương tác của 300 âm theo nhãn sai/đúng và người nói, rồi thêm tên âm (jackknife theo người nói):

| DirectMD, EpaDB | Hiệu sai − đúng |
|---|---|
| Không xét tên âm | 1,95 |
| Có xét tên âm | 1,52, khoảng 95% khoảng [−0,02; 3,06] |

Hiệu ứng còn khoảng 3/4 nhưng khoảng tin cậy chạm 0. Phép này yếu: chỉ 21 trong 37 âm có cả hai nhãn. Vẫn nên viết "chưa tách khỏi khác biệt giữa các âm" cạnh p = 0,008. H2 và "3,11 trong 7,53" có cùng thiết kế; với số thứ hai báo cáo đã nói rõ vai trò của tên âm.

### H5. "10 dB" không phải 10 dB trong băng tiếng nói. Mức: vừa. Tái hiện.

`additive_noise.py:79-92` đặt SNR bằng RMS toàn băng, gồm cả dưới 80 Hz. `perturbations.py:54-64` tạo nhiễu hồng từ tần số gần 0, nên khoảng 55% năng lượng nằm dưới 80 Hz.

| SNR thật trên 80 Hz khi danh nghĩa 10 dB (trung vị; 5–95%) | EpaDB | L2-ARCTIC |
|---|---|---|
| hồng | 13,6; 12,7–14,6 | 13,7; 12,9–14,5 |
| babble | 10,0; 9,9–10,2 | 10,1; 10,0–10,3 |
| phòng | 11,1; 9,9–**28,6** | 12,0; 10,8–19,5 |

**Hậu quả:** ba loại nhiễu được lấy trung bình như thể cùng mức (`phase4_run.py:37-44`), nên mức giảm AUC ở "10 dB" bị báo nhẹ đi. Riêng khoảng lặng, 7c19bf8 với nhiễu hồng là −0,0069 [−0,0123; −0,0016] (p thô 0,02, hậu nghiệm), còn tiếng phòng −0,0010. Trung bình −0,0035 che mất chênh lệch này. Báo cáo đã nói mức tiếng phòng không đều theo thời gian, chưa nói về tần số.

### H6. Khóa Phase 1 không phân biệt loại GPU. Mức: vừa. Tái hiện.

`cache.py:131` chỉ lưu chuỗi `"cuda"`. 228 bản ghi trong `maps_rtx3050_partial.jsonl.old` có cùng mã `c556375d7b29` với bản ghi L4 đang dùng. Báo cáo Phase 1 lại cho biết 5 trong 202 bản đồ IG lệch 1 − cosine trên 0,001 giữa hai GPU. **Tình huống hỏng:** chạy tiếp trên máy khác sẽ trộn hai loại GPU mà không báo. Hiện chỉ tránh được vì file cũ đã được đổi tên bằng tay.

### H7. Khóa của nhiễu cục bộ không chứa vị trí âm. Mức: vừa. Đọc code.

Khóa là `corpus/sid` (`phase4_run.py:150,159`), nhưng âm được chọn đến từ `phase3_run.sample_of`. Đổi `SEED` hoặc `PER_SPEAKER` ở Phase 3 thì câu trùng tên bị bỏ qua dù cần chấm âm khác. `aggregate` chỉ đếm số dòng (dòng 401). Hiện tại mẫu khớp (đã kiểm).

### H8. File chạy thử của Phase 5 chạy tiếp không cần khóa. Mức: thấp. Đọc code.

`phase5_selective.py:110-111` ghi `pilot.jsonl` không kèm mã nhưng vẫn gọi `finished()`. Lần thử sau khi sửa code sẽ "xong" ngay với số cũ. Không vào báo cáo cuối.

### H9. Điểm nhỏ. Mức: thấp.

- `np.roll` (`phase3_run.py:107`, `phase4_conditions.py:109`) và `np.resize` trong babble (`additive_noise.py:74`) nối đầu với cuối không làm mềm, có thể tạo tiếng "tách". Đọc code; chưa đo tác động.
- Nhiễu 5 dB làm biên độ một số câu EpaDB vượt 1,0 (cao nhất 1,31) mà không cắt. Bản thu 16 bit thật sẽ bị cắt. Tái hiện.
- µ-law chuẩn hóa theo đỉnh từng câu (`phase4_conditions.py:89-92`), nên là trường hợp thuận lợi: không có mức thu quá nhỏ hay quá tải.
- Phase 5: ngưỡng của 7c19bf8 được hiệu chuẩn trên chính những người dev dùng để học mô hình rủi ro, còn DirectMD dùng head chưa gặp người đó. Hai hệ không được xử lý như nhau. Tỉ lệ sai dev 16,1%, test 14,4%: không thấy dấu hiệu lạc quan, nhưng nên ghi vào giới hạn.

## Khóa cache bỏ sót gì

| Phase | Khóa hiện có | Bỏ sót |
|---|---|---|
| 1 | `phase1_run.py:150-190`, `cache.py:110-138`: encoder, head, điểm vận hành, căn thời gian, audio, donor, code v1/M3/M4, ba file v2, tám hàm của runner, phiên bản torch/transformers/numpy/scipy | loại GPU, driver và CUDA; phiên bản Python và soundfile; `phase0_baseline.py` (`frozen_runner`); các hàm khác của `phase1_run.py` như `jobs`, `run_maps` |
| 2, dải tần | không có; chỉ hash mẫu (`phase2_bands.py:259-269`) | mọi thứ khác: trọng số, audio, căn thời gian, code, dải đặc trưng đã dùng, thư viện |
| 2, giám khảo | không có (`phase2_entrance.py:50`); bản ghép âm chỉ có hash kế hoạch (`phase2_splice.py:311-327`) | trọng số giám khảo, danh sách token (bản tự nhiên), audio, `phase2_judges.py`, `phase2_audio.py` |
| 3 | không có; chỉ hash mẫu (`phase3_run.py:352-364`) | như trên, thêm `phase3_groups.py`, `phase3_run.py` (`SEED`, `FILLS`), kho donor; `states.npz` không kiểm gì |
| 4 | ba file code (`phase4_run.py:75-79`) | xem dưới |
| 4, vang | `phase4_reverb.py` + mã Phase 4 (`phase4_reverb.py:56-58`) | như Phase 4 |
| 5 | mã Phase 4 (`phase5_selective.py:110, 292`) | như Phase 4, thêm chính `phase5_selective.py` (`BENIGN` dòng 27, seed dòng 119, cách bỏ vùng), `phase1_heads.py` và dữ liệu dev dùng để học head dev |

**Phase 4 bỏ sót cụ thể:**

- **Code v2:** `phase4_run.py` (seed nhiễu thứ hai, `FROZEN`, `HEAD_SEEDS`, `predict`, `pack`), `phase3_run.py` (mẫu cục bộ), `phase1_run.py`, `phase0_baseline.py`.
- **Code v1:** `scripts/xai/perturbations.py`, `adapters.py`, `run_xai_demo.py` (kho donor, `Utt`).
- **Code M3 và M4.**
- **Trọng số:** XLS-R, `HEADS/*.pt`, năm head `true_s*`, checkpoint 7c19bf8, file OP1/OP2.
- **Dữ liệu:** audio test, audio babble, căn thời gian M2, manifest, bảng nhãn đã công bố.
- **Môi trường:** thư viện, thiết bị, loại GPU.

`.gitattributes` chỉ cố định ký tự xuống dòng, không sửa điều nào ở trên. **Đề xuất:** dùng lại `cache.run_inputs` cho mọi phase, thêm tên GPU, và để `aggregate` từ chối bản ghi có mã khác.

## Đã kiểm và thấy đúng

**Tính lại bằng code riêng, khớp với báo cáo:**

- Phase 1: H1, H2, H4 trên EpaDB. 10.800 bản đồ đều `ok`, cùng một mã.
- Phase 2: P3 của cả hai hệ.
- Phase 3: H1, H2, khoảng cách đủ và khi không còn âm thanh, ở cả hai bộ dữ liệu.
- Phase 4: AUC sạch, cả bốn phép thử chính, bản giữ nguyên chuẩn hóa, bản vang cũ; AUC cùng một âm (0,830 và 0,683); AUC chỉ biết âm đích 0,852 (báo cáo 0,851, cách tính khác).
- Phase 5: cả bốn hiệu AUGRC và p thô.

**Bản ghi không cũ và không thiếu:**

- Đủ 953 câu Phase 4 và vang, 210 câu cục bộ, 420 âm Phase 3, 693 câu Phase 5; không có dòng trùng.
- Chấm đủ 5.698 và 20.122 âm có trong bảng đã công bố. Vị trí, tên âm và nhãn khớp với dữ liệu hiện tại ở mọi câu.
- Âm không có điểm (2 và 34) giống nhau ở cả 41 cột điều kiện, nên không có việc loại âm theo điều kiện.
- Điểm sạch của DirectMD lệch bản công bố nhiều nhất 0,019; giữa các lần chấm Phase 4, vang và Phase 5 nhiều nhất 0,013.
- Chấm lại trên CPU 2 câu Phase 4 (6 điều kiện) và 4 âm Phase 3 (7 bản): lệch nhiều nhất 0,0085 logit.

**Vang (bản đã sửa) và điện thoại:**

| Kiểm | Kết quả |
|---|---|
| DC | 0,0 dB (bản cũ +27 đến +44 dB) |
| Dưới 20 Hz | +0,3 đến +0,8 dB (bản cũ +20 đến +34 dB) |
| Thời gian vang đo được | 0,300 và 0,600 giây ở cả ba phòng |
| Âm trực tiếp | đỉnh ở mẫu 0, không dịch căn thời gian |
| Tỉ lệ trực tiếp/vang | −3 dB (0,3 giây) và −6,5 dB (0,6 giây), hợp lý với khoảng cách khoảng 1 m |
| Điện thoại, lọc 4 kHz | trễ 0 mẫu; dưới 100 Hz và trên 4 kHz thấp hơn băng thoại khoảng 38 dB |

**Rò rỉ:** kho donor không chứa chính người nói đích; Phase 5 có kiểm dev và test không chung người; head dev không gặp người được chấm. Lời câu trùng nhau đã được báo cáo nói rõ. "Khoảng lặng" theo cách lấy phần bù trùng khớp nhãn lặng của M2 trên mẫu tôi đo, nên không có tiếng nói bị bỏ sót lọt vào.

## Chưa kiểm

- H3 của Phase 1, Shapley, tương tác từng cặp, CKA và phân tích theo tầng.
- Điểm giám khảo và cổng thay âm ở Phase 2.
- Probe nền của Phase 4: chỉ đọc code, không thấy lỗi, không chạy lại.
- Không chạy gì trên GPU, không nghe audio.

Script: `C:/Users/doans/AppData/Local/Temp/claude/s/876522451058/scratchpad/agent_h/` (`rec.py`, `p3.py`, `keys.py`, `audio.py`, `reverb.py`, `snr.py`, `misc.py`, `check.py`, `swap.py`, `refill.py`). Thư mục này là tạm.
