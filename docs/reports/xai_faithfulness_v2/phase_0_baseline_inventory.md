# Phase 0: kiểm kê baseline

Baseline là `feat/xai-faithfulness-audit` tại `dfc58af`. Tài liệu này mô tả code **thật** ở commit đó, không phải mô tả trong docs. Mã `R..` trỏ tới `phase_0_risk_register.md`.

## 1. Branch và phạm vi

| Mục | Giá trị |
|---|---|
| Branch audit gốc | `feat/xai-faithfulness-audit`, `dfc58af` (local và remote trùng nhau) |
| Branch phát triển | `feat/xai-faithfulness-v2`, tạo từ `dfc58af`, worktree riêng `D:/Project/ASA-xai-faithfulness-v2` |
| Phần audit thêm vào | `32304b6..dfc58af`, 4 commit: `scripts/xai/`, hai file test, `docs/reports/xai_audit/` |
| `main` | không có tổ tiên chung với branch audit, nên không so diff với `main` được |

### Công việc đã có sau baseline

Branch audit **không** phải bản XAI mới nhất. Khi mở Phase 1–4 cần dùng lại các phần sau thay vì làm lại:

| Nơi | Nội dung | Trùng với |
|---|---|---|
| `feat/paper2-xai-v2` (`4770179`, đã push) | tách `near_speech` và `far_speech`; khởi tạo lại trọng số lũy tiến (`reinit.py`); nhiễu cộng 20/15/10 dB; mẫu sâu 200 âm mỗi bộ; phân tầng C/S/D | Phase 1 task 3; Phase 2 task 1, 6; Phase 3 task 2; Phase 4 task 1 |
| `feat/paper2-xai-v4-controls` (`0bbd06d`, chỉ local) | thay bằng lời nói thật, chỉnh sửa cài sẵn có đáp án, head huấn luyện với nhiễu, encoder đóng băng đối chứng | Phase 2 task 3–4; Phase 4 task 5 |
| `D:/Project/sci2027-paper2` (repo local riêng) | che đoạn dài bằng âm đích, ba seed, khoảng t theo người nói | Phase 3 task 2, 7; Phase 4 task 5 |

Phase 0 chỉ đọc các phần này để lập bản đồ, **không** kiểm toán kết quả của chúng. Khi Phase 0 chạy, một job của v4 (`paper2_controls.py localise`) đang dùng GPU.

Phần Phase 1 **chưa** nơi nào có: đổi nhãn rồi huấn luyện lại head, độ ổn định của attribution, bộ baseline IG đầy đủ, và lift của model đã ngẫu nhiên hóa.

## 2. Luồng dữ liệu

```text
file âm thanh -> trung bình kênh -> resample 16 kHz            m3/audio.py:16-32
  -> [HOOK A: sửa waveform]                                    scripts/xai/perturbations.py
  -> (x - mean) / std của cả câu                               adapters.py:105-114
  -> CNN 7 tầng, bước 320 mẫu, receptive field 400, 512 chiều  adapters.py:142
  -> [HOOK B: IG, Input x Gradient]                            attributions.py
  -> LayerNorm + Linear 1024 -> + pos_conv_embed (kernel 128)
  -> Transformer 1..18 = hidden_states[18], trước LayerNorm cuối   adapters.py:145-156
        |- DirectMDHead: mean + max trong đoạn, embedding âm vị, MLP -> logit -> ngưỡng OOF
        `- 7c19bf8: LayerNorm, Linear 40, softmax, trung bình khung -> log_margin
             -> verdict của artifact VÀ phủ quyết bằng greedy decode; Platt chỉ dùng cho p_error
M2: khoảng thời gian [t_start, t_end) giữ cố định ở mọi phép sửa
```

| Câu hỏi | Trả lời từ code |
|---|---|
| Chuẩn hóa | mean/std **toàn câu**. `norm_stats=(mean, std)` thay thống kê đó cho mọi hàng của lô, tức "đóng băng chuẩn hóa" |
| Khung | bước 20 ms, receptive field 25 ms, tâm `0,0125 + 0,02t` giây. M3, adapter và phép che dùng cùng quy ước |
| "Tầng 18" | `hidden_states[18]`, tức đầu ra của `layers[17]` khi đếm từ 0, trước LayerNorm cuối của encoder |
| Đường ngữ cảnh toàn cục | chuẩn hóa toàn câu, positional convolution (khoảng ±1,28 s), 18 tầng self-attention. CNN chuẩn hóa theo kênh trong từng khung nên không thêm đường toàn cục |
| M2 | âm vị **chuẩn** và khoảng thời gian ước lượng. Âm bị nuốt vẫn có khoảng thời gian; "deletion" chỉ tồn tại trong nhãn gold hoặc trong greedy decode |
| Khoảng lặng | nhãn `sil`/`sp` của aligner. Có thể lẫn đuôi âm và hơi thở |

## 3. Hợp đồng giao diện

Chiều dấu chung: **logit cao = dễ bị coi là sai**. `log_margin = -logit` ở cả hai hệ.

| Hàm | Vào -> ra | Khi hỏng |
|---|---|---|
| `normalise` | `[B, N]`, tùy chọn (mean, std) -> `[B, N]` | nhận cả sóng hằng; bản production thì báo lỗi |
| `XLSRTrunk.hidden` | waveform thô -> `[B, T, 1024]`, có cache, không gradient | **trả giá trị cũ khi trọng số đổi (R01)** |
| `XLSRTrunk.cnn`, `.transformer` | có gradient, không cache | |
| `predict_all`, `predict_batch` | waveform + **mọi** đoạn của câu -> logit, p_error, quyết định OP1/OP2 | đoạn rỗng: 7c19bf8 cho NaN và quyết định False; DirectMD mượn khung kế tiếp |
| `forward_from_cnn_features` | `[B, T, 512]` -> logit `[B]` | 7c19bf8 báo `ValueError` với đoạn rỗng |
| `integrated_gradients_frames` | waveform -> attribution `[T]`, sai số completeness | sai số trên 5% vẫn được trả về, không báo lỗi |

Số âm vị có đoạn rỗng: 34 trên L2-ARCTIC, 2 trên EpaDB test.

## 4. Mười câu hỏi rủi ro của Phase 0

| Câu hỏi | Trả lời |
|---|---|
| IG giải thích gì? | Khung CNN `[T, 512]` đã chuẩn hóa, cộng theo 512 chiều. **Không** phải waveform |
| Completeness đo trên gì? | `f` = logit của âm đích, baseline sóng im lặng hoặc nhiễu hồng −40 dBFS, trên mean/std của câu gốc. Mẫu số là `\|Δ\| + 1e-8`, không có xử lý khi Δ gần 0. Thực tế 1/240 ca với mỗi baseline có sai số trên 5% (lớn nhất 1,20 và 1,09) và vẫn nằm trong trung bình |
| Adebayo dùng gì? | **Hoán vị** trọng số, một seed, head và 4 trong 18 tầng trên cùng, 12 ca mỗi bộ. Không có đổi nhãn rồi huấn luyện lại |
| Mass và pointing có so với ngẫu nhiên không? | Mass và leakage có. Pointing không có mức ngẫu nhiên. Mass cao đã có sẵn ở model **chưa huấn luyện** (R03) |
| Deletion/insertion đo gì? | Cả `p_error` và, với hậu tố `_pred`, xác suất của lớp dự đoán theo mốc p ≥ 0,5. Chiều đúng. Lớp theo mốc 0,5 khác quyết định OP2 ở 3–13 trên 60 ca (R09) |
| Nền thay thế có tạo OOD không? | Có khả năng. Nhiễu hồng cố định −40 dBFS không khớp mức nền từng bộ, 89% năng lượng nằm dưới 1 kHz (R10) |
| Khoảng lặng có lẫn lời nói không? | Có, baseline đã thừa nhận. Vì vậy tỉ lệ đảo khi đổi nền là cận trên của tác động nền thật |
| Mẫu sâu có bị đọc thành quần thể không? | Báo cáo có ghi là mẫu phân tầng, nhưng quy tắc E3–E5 vẫn dùng nó cho kết luận chung. Lỗi chiếm 63% mẫu |
| Bootstrap coi người nói là gì? | **Cố định**. Khoảng tin cậy chỉ nói về đúng 4 và 10 người này (R05) |
| Calibration có khớp checkpoint không? | Khớp: 20/20 file trùng SHA256 đã công bố. Nhưng code XAI không tự kiểm tra, khác với M4 production (R11) |

## 5. Tài liệu lệch với code

1. `03_demo_findings_and_slides.md` gọi `other_speech` là "lời nói cách âm đích trên 100 ms". Code đo **mọi** lời nói ngoài âm đích, kể cả âm liền kề (R04).
2. `02_method_design_on_asa.md` ghi quyết định của 7c19bf8 là `verdict == "error"`. Code còn phủ quyết khi greedy decode khớp âm đích.
3. `02` ghi Input x Gradient là `z · grad`; code dùng `(z − z') · grad`.
4. `02` ghi mức giảm Adebayo là `1 − ρ`; code dùng `1 − |ρ|`.
5. `02` nói đoạn của DirectMD luôn có ít nhất một khung. Sai khi đoạn nằm sau khung cuối (R12); không ca nào trong dữ liệu gặp phải.
6. Báo cáo nói ngưỡng E1–E5 được chốt trước khi xem số. Git không xác nhận được: thiết kế, code và kết quả vào cùng commit `a0f8b31`. Riêng phép dò khoảng lặng thì xác nhận được (`2ed5cb5` trước `615e8f4`).

Các file cũ **không bị sửa**. Nếu cần đính chính thì viết vào tài liệu mới.
