# 03. Kết quả audit XAI và dàn ý 6 slide

**Câu hỏi của thầy:** model chấm đúng, nhưng nó dựa vào đúng thông tin, hay chỉ học đặc trưng của dữ liệu? Ví dụ: chấm âm `/s/` sai vì tiếng ồn xung quanh chứ không phải vì chính đoạn `/s/`.

## 1. Trả lời ngắn

1. **Quyết định hiếm khi phụ thuộc vào nền.** Khi giữ nguyên lời nói và thay mọi khoảng lặng bằng khoảng lặng của người khác, chỉ {{~epadb.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}% đến {{~l2arctic.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}% quyết định bị đảo. Riêng `/s/` trên L2-ARCTIC là {{~l2arctic.directmd.population_silence_swap.same_native.s.flip_rate_op2:pct}}% (`DirectMDHead`) và {{~l2arctic.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pct}}% (`7c19bf8`). Không hệ nào chạm ngưỡng "rò rỉ từ nền" đã chốt trước.
2. **Nhưng nền không vô hại.** Tính riêng trên các âm đang bị báo lỗi, {{~l2arctic.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% đến {{~epadb.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% cảnh báo biến mất khi đổi nền. Các ca đảo tập trung ở âm nằm sát khoảng lặng.
3. **Model không chỉ nghe đoạn `/s/`.** Attribution tập trung ở âm đích, nhưng che phần lời nói còn lại của câu cũng làm điểm đổi gần bằng, có khi hơn, che chính âm đích. Phụ thuộc ngoài đoạn âm chủ yếu đến từ **ngữ cảnh lời nói**, không phải tiếng ồn.
4. **Trong dữ liệu cũng không thấy shortcut đáng kể từ khoảng lặng.** Bộ đoán chỉ nghe khoảng lặng đạt AUC {{probe.corpora.l2arctic.acoustic.auc:.2f}} trên L2-ARCTIC và {{probe.corpora.epadb.acoustic.auc:.2f}} trên EpaDB, gần như đoán mò (0,5).

**Mức chắc chắn:** theo quy tắc chốt trước khi xem số, chỉ `7c19bf8` trên EpaDB đạt kết luận "dựa vào đoạn âm đích" (và đồng thời "dựa vào ngữ cảnh lời nói"). Ba trường hợp còn lại là **"chưa kết luận"**: chúng hụt ngưỡng nền "sạch" một khoảng nhỏ, và còn cách xa ngưỡng "rò rỉ" (5% quyết định bị đảo). Chúng tôi không nới ngưỡng sau khi thấy số.

## 2. Cách đo

- **Hai hệ, chung XLS-R 300M đóng băng, đặc trưng tầng 18.** `DirectMDHead` gộp đặc trưng trong đoạn âm vị rồi qua MLP. `7c19bf8` là linear CTC head, sau đó M4 tính log margin.
- **Vì sao vẫn có thể rò rỉ:** tuy chỉ gộp khung trong đoạn `/s/`, mỗi khung đã đi qua 18 tầng self-attention toàn câu. Vì vậy mọi phép đo sửa tín hiệu **trước** Transformer.
- **Phép thử chính:** thay khoảng lặng (`sil`/`sp`), giữ nguyên lời nói, trên **toàn bộ** âm vị của tập test: {{~l2arctic.directmd.population_silence_swap.same_native.all.flip_rate_op2.n}} âm ở {{meta.population_utterances.l2arctic}} câu L2-ARCTIC (4 người Việt) và {{~epadb.directmd.population_silence_swap.same_native.all.flip_rate_op2.n}} âm ở {{meta.population_utterances.epadb}} câu EpaDB.
- **Phân tích sâu:** {{meta.max_samples}} âm mỗi bộ, gồm occlusion, Integrated Gradients (IG), che vùng, deletion/insertion, và kiểm tra Adebayo. Mẫu này được chọn theo tầng, ưu tiên lỗi `/s/`, nên trung bình của nó mô tả mẫu chứ không mô tả cả bộ dữ liệu.
- Quyết định lấy ở điểm vận hành OP2 (ngưỡng chặt, ít báo nhầm hơn OP1). Số trong ngoặc vuông là khoảng tin cậy 95%, bootstrap theo câu, seed 42.

## 3. Kết quả

### 3.1. Đổi nền có làm đổi quyết định không?

Nền mới là khoảng lặng của người nói khác trong cùng bộ dữ liệu, giữ mức âm lượng thật, trừ hai hàng cuối.

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Quyết định bị đảo, mọi âm | {{~l2arctic.directmd.population_silence_swap.same_native.all.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.all.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.all.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.same_native.all.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pctci}} |
| Mean \|Δp\|, mọi âm | {{~l2arctic.directmd.population_silence_swap.same_native.all.mean_abs_delta_p:.3f}} {{~l2arctic.directmd.population_silence_swap.same_native.all.mean_abs_delta_p:ci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.all.mean_abs_delta_p:.3f}} {{~l2arctic.linear_l18.population_silence_swap.same_native.all.mean_abs_delta_p:ci}} | {{~epadb.directmd.population_silence_swap.same_native.all.mean_abs_delta_p:.3f}} {{~epadb.directmd.population_silence_swap.same_native.all.mean_abs_delta_p:ci}} | {{~epadb.linear_l18.population_silence_swap.same_native.all.mean_abs_delta_p:.3f}} {{~epadb.linear_l18.population_silence_swap.same_native.all.mean_abs_delta_p:ci}} |
| Cảnh báo lỗi biến mất, trên số âm đang bị báo lỗi | {{~l2arctic.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% {{~epadb.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pctci}} |
| Thay đổi recall lỗi (điểm %) | {{~l2arctic.directmd.population_silence_swap.same_native.all.recall_op2_change:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.all.recall_op2_change:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.all.recall_op2_change:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.all.recall_op2_change:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.all.recall_op2_change:pct}}% {{~epadb.directmd.population_silence_swap.same_native.all.recall_op2_change:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.all.recall_op2_change:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.all.recall_op2_change:pctci}} |
| Quyết định bị đảo, riêng /s/ | {{~l2arctic.directmd.population_silence_swap.same_native.s.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.s.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.s.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.same_native.s.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pctci}} |
| Quyết định bị đảo, âm cách khoảng lặng dưới 100 ms | {{~l2arctic.directmd.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.dist_0-100ms.flip_rate_op2:pctci}} |
| Quyết định bị đảo, âm cách khoảng lặng 300–1000 ms | {{~l2arctic.directmd.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.same_native.dist_300-1000ms.flip_rate_op2:pctci}} |
| Quyết định bị đảo khi nền là nhiễu 10 dB SNR | {{~l2arctic.directmd.population_silence_swap.cross_10db.all.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.cross_10db.all.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.cross_10db.all.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.cross_10db.all.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.cross_10db.all.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.cross_10db.all.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.cross_10db.all.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.cross_10db.all.flip_rate_op2:pctci}} |
| Đối chứng: chạy lại, không sửa gì | {{~l2arctic.directmd.population_silence_swap.rerun.all.flip_rate_op2:pct}}% {{~l2arctic.directmd.population_silence_swap.rerun.all.flip_rate_op2:pctci}} | {{~l2arctic.linear_l18.population_silence_swap.rerun.all.flip_rate_op2:pct}}% {{~l2arctic.linear_l18.population_silence_swap.rerun.all.flip_rate_op2:pctci}} | {{~epadb.directmd.population_silence_swap.rerun.all.flip_rate_op2:pct}}% {{~epadb.directmd.population_silence_swap.rerun.all.flip_rate_op2:pctci}} | {{~epadb.linear_l18.population_silence_swap.rerun.all.flip_rate_op2:pct}}% {{~epadb.linear_l18.population_silence_swap.rerun.all.flip_rate_op2:pctci}} |

- **Khoảng cách tới khoảng lặng quan trọng.** Âm cách khoảng lặng dưới 100 ms bị đảo nhiều hơn hẳn âm cách 300–1000 ms. Một phần có thể do ranh giới alignment: vài khoảng "lặng" chứa đuôi âm hoặc hơi thở, nên đổi nền cũng xóa mất lời nói.
- **Nhóm nhạy nhất trong các nhóm đã xét** trên L2-ARCTIC là `/θ, ð/` ({{~l2arctic.directmd.population_silence_swap.same_native.th_dh.flip_rate_op2:pct}}% và {{~l2arctic.linear_l18.population_silence_swap.same_native.th_dh.flip_rate_op2:pct}}% bị đảo) và `/t, d, k/` cuối từ ({{~l2arctic.directmd.population_silence_swap.same_native.final_tdk.flip_rate_op2:pct}}% và {{~l2arctic.linear_l18.population_silence_swap.same_native.final_tdk.flip_rate_op2:pct}}%), theo thứ tự DirectMD rồi 7c19bf8. Mức này quanh mốc 5% của "rò rỉ". Quy tắc chốt trước chỉ áp dụng cho toàn bộ âm, nên đây là dấu hiệu cần theo dõi, chưa phải kết luận.
- **DirectMD trên EpaDB mất recall** khi dùng nền cùng bộ, nhưng không mất khi dùng nền từ L2-ARCTIC ({{~epadb.directmd.population_silence_swap.cross_native.all.recall_op2_change:pct}} điểm %, CI {{~epadb.directmd.population_silence_swap.cross_native.all.recall_op2_change:pctci}}). Hướng thay đổi phụ thuộc loại nền, nên cần kiểm tra thêm trước khi triển khai.
- **Chuẩn hóa toàn câu không phải nguyên nhân chính.** Đóng băng mean/std ở nhiễu 10 dB gần như không đổi tỉ lệ đảo (L2-ARCTIC, DirectMD: {{~l2arctic.directmd.population_silence_swap.cross_10db_frozen_norm.all.flip_rate_op2:pct}}% so với {{~l2arctic.directmd.population_silence_swap.cross_10db.all.flip_rate_op2:pct}}%).

### 3.2. Lời giải thích trỏ vào đâu, và có đáng tin không?

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Mass trong âm ±40 ms, gấp mấy lần ngẫu nhiên (IG) | {{~l2arctic.directmd.metrics.mass_coart40_lift__ig_zero:.2f}} {{~l2arctic.directmd.metrics.mass_coart40_lift__ig_zero:ci2}} | {{~l2arctic.linear_l18.metrics.mass_coart40_lift__ig_zero:.2f}} {{~l2arctic.linear_l18.metrics.mass_coart40_lift__ig_zero:ci2}} | {{~epadb.directmd.metrics.mass_coart40_lift__ig_zero:.2f}} {{~epadb.directmd.metrics.mass_coart40_lift__ig_zero:ci2}} | {{~epadb.linear_l18.metrics.mass_coart40_lift__ig_zero:.2f}} {{~epadb.linear_l18.metrics.mass_coart40_lift__ig_zero:ci2}} |
| Đỉnh attribution nằm trong âm ±40 ms (IG) | {{~l2arctic.directmd.metrics.pointing_coart40__ig_zero:pct}}% {{~l2arctic.directmd.metrics.pointing_coart40__ig_zero:pctci}} | {{~l2arctic.linear_l18.metrics.pointing_coart40__ig_zero:pct}}% {{~l2arctic.linear_l18.metrics.pointing_coart40__ig_zero:pctci}} | {{~epadb.directmd.metrics.pointing_coart40__ig_zero:pct}}% {{~epadb.directmd.metrics.pointing_coart40__ig_zero:pctci}} | {{~epadb.linear_l18.metrics.pointing_coart40__ig_zero:pct}}% {{~epadb.linear_l18.metrics.pointing_coart40__ig_zero:pctci}} |
| Rò rỉ khoảng lặng, gấp mấy lần ngẫu nhiên (IG) | {{~l2arctic.directmd.metrics.leakage_lift__ig_zero:.2f}} {{~l2arctic.directmd.metrics.leakage_lift__ig_zero:ci2}} | {{~l2arctic.linear_l18.metrics.leakage_lift__ig_zero:.2f}} {{~l2arctic.linear_l18.metrics.leakage_lift__ig_zero:ci2}} | {{~epadb.directmd.metrics.leakage_lift__ig_zero:.2f}} {{~epadb.directmd.metrics.leakage_lift__ig_zero:ci2}} | {{~epadb.linear_l18.metrics.leakage_lift__ig_zero:.2f}} {{~epadb.linear_l18.metrics.leakage_lift__ig_zero:ci2}} |
| Rò rỉ khoảng lặng, gấp mấy lần ngẫu nhiên (occlusion) | {{~l2arctic.directmd.metrics.leakage_lift__occl_pink:.2f}} {{~l2arctic.directmd.metrics.leakage_lift__occl_pink:ci2}} | {{~l2arctic.linear_l18.metrics.leakage_lift__occl_pink:.2f}} {{~l2arctic.linear_l18.metrics.leakage_lift__occl_pink:ci2}} | {{~epadb.directmd.metrics.leakage_lift__occl_pink:.2f}} {{~epadb.directmd.metrics.leakage_lift__occl_pink:ci2}} | {{~epadb.linear_l18.metrics.leakage_lift__occl_pink:.2f}} {{~epadb.linear_l18.metrics.leakage_lift__occl_pink:ci2}} |
| Comprehensiveness trừ đối chứng ngẫu nhiên | {{~l2arctic.directmd.metrics.comprehensiveness_pred_minus_random__ig_zero:.2f}} {{~l2arctic.directmd.metrics.comprehensiveness_pred_minus_random__ig_zero:ci2}} | {{~l2arctic.linear_l18.metrics.comprehensiveness_pred_minus_random__ig_zero:.2f}} {{~l2arctic.linear_l18.metrics.comprehensiveness_pred_minus_random__ig_zero:ci2}} | {{~epadb.directmd.metrics.comprehensiveness_pred_minus_random__ig_zero:.2f}} {{~epadb.directmd.metrics.comprehensiveness_pred_minus_random__ig_zero:ci2}} | {{~epadb.linear_l18.metrics.comprehensiveness_pred_minus_random__ig_zero:.2f}} {{~epadb.linear_l18.metrics.comprehensiveness_pred_minus_random__ig_zero:ci2}} |
| Sufficiency (thấp là tốt) | {{~l2arctic.directmd.metrics.sufficiency_pred__ig_zero:.2f}} {{~l2arctic.directmd.metrics.sufficiency_pred__ig_zero:ci2}} | {{~l2arctic.linear_l18.metrics.sufficiency_pred__ig_zero:.2f}} {{~l2arctic.linear_l18.metrics.sufficiency_pred__ig_zero:ci2}} | {{~epadb.directmd.metrics.sufficiency_pred__ig_zero:.2f}} {{~epadb.directmd.metrics.sufficiency_pred__ig_zero:ci2}} | {{~epadb.linear_l18.metrics.sufficiency_pred__ig_zero:.2f}} {{~epadb.linear_l18.metrics.sufficiency_pred__ig_zero:ci2}} |
| Adebayo drop, 12 ca | {{~l2arctic.directmd.metrics.adebayo_drop:.2f}} {{~l2arctic.directmd.metrics.adebayo_drop:ci2}} | {{~l2arctic.linear_l18.metrics.adebayo_drop:.2f}} {{~l2arctic.linear_l18.metrics.adebayo_drop:ci2}} | {{~epadb.directmd.metrics.adebayo_drop:.2f}} {{~epadb.directmd.metrics.adebayo_drop:ci2}} | {{~epadb.linear_l18.metrics.adebayo_drop:.2f}} {{~epadb.linear_l18.metrics.adebayo_drop:ci2}} |

- **Âm đích nổi bật rõ**, gấp nhiều lần mức ngẫu nhiên ở cả bốn trường hợp.
- **Lời giải thích qua được kiểm tra:** xáo trọng số thì bản đồ thay đổi mạnh, và xóa các khung được xếp cao nhất làm điểm giảm nhiều hơn xóa ngẫu nhiên.
- **Hai phương pháp chưa đồng ý về khoảng lặng trên L2-ARCTIC.** IG cho khoảng lặng phần attribution ngang mức ngẫu nhiên, occlusion cho thấp hơn. Vì vậy không thể nói model "bỏ qua" khoảng lặng trên bộ này.
- Không so độ lớn Comprehensiveness giữa hai hệ, vì xác suất của DirectMD chưa hiệu chuẩn.

### 3.3. Âm đích, lời nói xung quanh, hay khoảng lặng?

Trung bình |Δlogit| khi che từng vùng bằng nhiễu hồng:

| Chỉ số | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| Che âm đích | {{~l2arctic.directmd.metrics.target_abs_d_logit__pink_noise:.2f}} {{~l2arctic.directmd.metrics.target_abs_d_logit__pink_noise:ci2}} | {{~l2arctic.linear_l18.metrics.target_abs_d_logit__pink_noise:.2f}} {{~l2arctic.linear_l18.metrics.target_abs_d_logit__pink_noise:ci2}} | {{~epadb.directmd.metrics.target_abs_d_logit__pink_noise:.2f}} {{~epadb.directmd.metrics.target_abs_d_logit__pink_noise:ci2}} | {{~epadb.linear_l18.metrics.target_abs_d_logit__pink_noise:.2f}} {{~epadb.linear_l18.metrics.target_abs_d_logit__pink_noise:ci2}} |
| Che mọi lời nói ngoài âm đích | {{~l2arctic.directmd.metrics.other_speech_abs_d_logit__pink_noise:.2f}} {{~l2arctic.directmd.metrics.other_speech_abs_d_logit__pink_noise:ci2}} | {{~l2arctic.linear_l18.metrics.other_speech_abs_d_logit__pink_noise:.2f}} {{~l2arctic.linear_l18.metrics.other_speech_abs_d_logit__pink_noise:ci2}} | {{~epadb.directmd.metrics.other_speech_abs_d_logit__pink_noise:.2f}} {{~epadb.directmd.metrics.other_speech_abs_d_logit__pink_noise:ci2}} | {{~epadb.linear_l18.metrics.other_speech_abs_d_logit__pink_noise:.2f}} {{~epadb.linear_l18.metrics.other_speech_abs_d_logit__pink_noise:ci2}} |
| Che khoảng lặng | {{~l2arctic.directmd.metrics.silence_abs_d_logit__pink_noise:.2f}} {{~l2arctic.directmd.metrics.silence_abs_d_logit__pink_noise:ci2}} | {{~l2arctic.linear_l18.metrics.silence_abs_d_logit__pink_noise:.2f}} {{~l2arctic.linear_l18.metrics.silence_abs_d_logit__pink_noise:ci2}} | {{~epadb.directmd.metrics.silence_abs_d_logit__pink_noise:.2f}} {{~epadb.directmd.metrics.silence_abs_d_logit__pink_noise:ci2}} | {{~epadb.linear_l18.metrics.silence_abs_d_logit__pink_noise:.2f}} {{~epadb.linear_l18.metrics.silence_abs_d_logit__pink_noise:ci2}} |
| Tỉ lệ ca khoảng lặng tác động mạnh hơn âm đích | {{~l2arctic.directmd.metrics.silence_exceeds_target__pink_noise:pct}}% {{~l2arctic.directmd.metrics.silence_exceeds_target__pink_noise:pctci}} | {{~l2arctic.linear_l18.metrics.silence_exceeds_target__pink_noise:pct}}% {{~l2arctic.linear_l18.metrics.silence_exceeds_target__pink_noise:pctci}} | {{~epadb.directmd.metrics.silence_exceeds_target__pink_noise:pct}}% {{~epadb.directmd.metrics.silence_exceeds_target__pink_noise:pctci}} | {{~epadb.linear_l18.metrics.silence_exceeds_target__pink_noise:pct}}% {{~epadb.linear_l18.metrics.silence_exceeds_target__pink_noise:pctci}} |
| Tỉ lệ ca lời nói ngoài âm đích tác động mạnh hơn âm đích | {{~l2arctic.directmd.metrics.other_speech_exceeds_target__pink_noise:pct}}% {{~l2arctic.directmd.metrics.other_speech_exceeds_target__pink_noise:pctci}} | {{~l2arctic.linear_l18.metrics.other_speech_exceeds_target__pink_noise:pct}}% {{~l2arctic.linear_l18.metrics.other_speech_exceeds_target__pink_noise:pctci}} | {{~epadb.directmd.metrics.other_speech_exceeds_target__pink_noise:pct}}% {{~epadb.directmd.metrics.other_speech_exceeds_target__pink_noise:pctci}} | {{~epadb.linear_l18.metrics.other_speech_exceeds_target__pink_noise:pct}}% {{~epadb.linear_l18.metrics.other_speech_exceeds_target__pink_noise:pctci}} |
| R_TC trung vị (logit) | {{~l2arctic.directmd.metrics.r_tc_logit__pink_noise.median:.2f}} | {{~l2arctic.linear_l18.metrics.r_tc_logit__pink_noise.median:.2f}} | {{~epadb.directmd.metrics.r_tc_logit__pink_noise.median:.2f}} | {{~epadb.linear_l18.metrics.r_tc_logit__pink_noise.median:.2f}} |

- **Khoảng lặng yếu hơn hẳn:** tác động trung bình chỉ bằng một phần nhỏ của âm đích. Dù vậy vẫn có một số ít ca khoảng lặng mạnh hơn âm đích.
- **Lời nói ngoài âm đích ngang tầm âm đích.** Vùng này dài hơn âm đích rất nhiều, và ngữ cảnh có thể hữu ích chính đáng (đồng cấu âm, nhịp nói). Đây không phải bằng chứng của shortcut tiếng ồn, nhưng cho thấy điểm của một âm **không** phải là điểm của riêng đoạn âm đó.

### 3.4. Riêng âm /s/

- **Ca minh họa** (Hình 1) là `/s/` bị thay bằng âm khác, cả hai hệ báo lỗi đúng, chọn tự động theo trung vị chứ không chọn ca đẹp nhất: `{{case_study.target}}`.

| Đại lượng | DirectMD | 7c19bf8 |
|---|---|---|
| p_error (thang hai hệ khác nhau) | {{case_study.models.directmd.p_error:.3f}} | {{case_study.models.linear_l18.p_error:.3f}} |
| Mass trong /s/ ±40 ms (IG) | {{case_study.models.directmd.mass_coart40__ig_zero:.2f}} | {{case_study.models.linear_l18.mass_coart40__ig_zero:.2f}} |
| Attribution ở khoảng lặng (IG) | {{case_study.models.directmd.leakage__ig_zero:.2f}} | {{case_study.models.linear_l18.leakage__ig_zero:.2f}} |
| Tỉ trọng khoảng lặng trong câu (mức ngẫu nhiên) | {{case_study.models.directmd.chance_silence:.2f}} | {{case_study.models.linear_l18.chance_silence:.2f}} |
| \|Δlogit\| khi che /s/ | {{case_study.models.directmd.target_abs_d_logit__pink_noise:.2f}} | {{case_study.models.linear_l18.target_abs_d_logit__pink_noise:.2f}} |
| \|Δlogit\| khi che mọi lời nói ngoài âm đích | {{case_study.models.directmd.other_speech_abs_d_logit__pink_noise:.2f}} | {{case_study.models.linear_l18.other_speech_abs_d_logit__pink_noise:.2f}} |
| \|Δlogit\| khi che khoảng lặng | {{case_study.models.directmd.silence_abs_d_logit__pink_noise:.2f}} | {{case_study.models.linear_l18.silence_abs_d_logit__pink_noise:.2f}} |
| p gốc trừ p khi khoảng lặng lấy từ người khác | {{case_study.models.directmd.swap_d_p__same_native:+.3f}} | {{case_study.models.linear_l18.swap_d_p__same_native:+.3f}} |
| p gốc trừ p khi nền là nhiễu 10 dB | {{case_study.models.directmd.swap_d_p__cross_10db:+.3f}} | {{case_study.models.linear_l18.swap_d_p__cross_10db:+.3f}} |

- Trong ca này, attribution đạt đỉnh tại hoặc sát `/s/`, và đổi nền không làm đảo quyết định của hệ nào. Nhưng với `7c19bf8`, che lời nói xung quanh tác động mạnh hơn che chính `/s/`.
- **Dải tần (Hình 2).** Trung bình trên {{~l2arctic.directmd.by_phone_group.s.tf_in_segment_d_logit__band0.n}} âm `/s/` của L2-ARCTIC, dải 0–1 kHz bên trong đoạn đẩy điểm về "sai" mạnh nhất: {{~l2arctic.directmd.by_phone_group.s.tf_in_segment_d_logit__band0:.2f}} {{~l2arctic.directmd.by_phone_group.s.tf_in_segment_d_logit__band0:ci2}} ở DirectMD và {{~l2arctic.linear_l18.by_phone_group.s.tf_in_segment_d_logit__band0:.2f}} {{~l2arctic.linear_l18.by_phone_group.s.tf_in_segment_d_logit__band0:ci2}} ở 7c19bf8. Dải 4–8 kHz, nơi có năng lượng xát của `/s/`, có tác động rõ ở 7c19bf8 ({{~l2arctic.linear_l18.by_phone_group.s.tf_in_segment_d_logit__band3:.2f}} {{~l2arctic.linear_l18.by_phone_group.s.tf_in_segment_d_logit__band3:ci2}}) nhưng chưa rõ ở DirectMD ({{~l2arctic.directmd.by_phone_group.s.tf_in_segment_d_logit__band3:.2f}} {{~l2arctic.directmd.by_phone_group.s.tf_in_segment_d_logit__band3:ci2}}).
- **Cách hiểu hợp lý, chưa kiểm chứng:** nửa số `/s/` lỗi được báo đúng trong mẫu là âm bị nuốt. Khi đó đoạn chứa giọng hữu thanh tần số thấp thay cho tiếng xát, và đó là dấu hiệu đúng của lỗi.
- **EpaDB chỉ có {{meta.s_errors_annotated.epadb}} lỗi `/s/`** (L2-ARCTIC có {{meta.s_errors_annotated.l2arctic}}), nên không kết luận định lượng về `/s/` trên bộ này.

### 3.5. Kết luận theo quy tắc chốt trước

`target` = ủng hộ "dựa vào âm đích"; `background` = ủng hộ "rò rỉ từ nền"; `none` = nằm giữa. Quy tắc ở mục 5.6 của `02_method_design_on_asa.md`.

| Tiêu chí | L2-ARCTIC, DirectMD | L2-ARCTIC, 7c19bf8 | EpaDB, DirectMD | EpaDB, 7c19bf8 |
|---|---|---|---|---|
| E1, tỉ lệ đảo quyết định | {{~l2arctic.directmd.decision_guide.E1.same_native}} | {{~l2arctic.linear_l18.decision_guide.E1.same_native}} | {{~epadb.directmd.decision_guide.E1.same_native}} | {{~epadb.linear_l18.decision_guide.E1.same_native}} |
| E2, mean \|Δp\| | {{~l2arctic.directmd.decision_guide.E2.same_native}} | {{~l2arctic.linear_l18.decision_guide.E2.same_native}} | {{~epadb.directmd.decision_guide.E2.same_native}} | {{~epadb.linear_l18.decision_guide.E2.same_native}} |
| E3, mass trong âm đích | {{~l2arctic.directmd.decision_guide.E3}} | {{~l2arctic.linear_l18.decision_guide.E3}} | {{~epadb.directmd.decision_guide.E3}} | {{~epadb.linear_l18.decision_guide.E3}} |
| E4, rò rỉ khoảng lặng (IG) | {{~l2arctic.directmd.decision_guide.E4}} | {{~l2arctic.linear_l18.decision_guide.E4}} | {{~epadb.directmd.decision_guide.E4}} | {{~epadb.linear_l18.decision_guide.E4}} |
| E5, R_TC (nhiễu hồng) | {{~l2arctic.directmd.decision_guide.E5.pink_noise}} | {{~l2arctic.linear_l18.decision_guide.E5.pink_noise}} | {{~epadb.directmd.decision_guide.E5.pink_noise}} | {{~epadb.linear_l18.decision_guide.E5.pink_noise}} |
| **Kết luận theo quy tắc** | chưa kết luận | chưa kết luận | chưa kết luận | dựa vào đoạn âm đích, **và** vào ngữ cảnh lời nói |

Không ô nào là `background`. Điều kiện để nền "sạch" là cận trên CI dưới 2% (E1) và dưới 0,02 (E2); ba trường hợp đầu chỉ đạt một trong hai.

### 3.6. DirectMDHead so với 7c19bf8

- **Không hệ nào ít nhạy với nền hơn một cách nhất quán.** Hiệu tỉ lệ đảo (DirectMD trừ 7c19bf8, điểm %) là {{paired_directmd_minus_linear_l18.l2arctic.population_silence_swap.same_native.all.flip_rate_op2:pct}} {{paired_directmd_minus_linear_l18.l2arctic.population_silence_swap.same_native.all.flip_rate_op2:pctci}} trên L2-ARCTIC, nhưng {{paired_directmd_minus_linear_l18.epadb.population_silence_swap.same_native.all.flip_rate_op2:pct}} {{paired_directmd_minus_linear_l18.epadb.population_silence_swap.same_native.all.flip_rate_op2:pctci}} trên EpaDB.
- **DirectMD tập trung vào âm đích hơn một chút.** Hiệu mass ±40 ms là {{paired_directmd_minus_linear_l18.l2arctic.deep.mass_coart40__ig_zero:.3f}} {{paired_directmd_minus_linear_l18.l2arctic.deep.mass_coart40__ig_zero:ci}} và {{paired_directmd_minus_linear_l18.epadb.deep.mass_coart40__ig_zero:.3f}} {{paired_directmd_minus_linear_l18.epadb.deep.mass_coart40__ig_zero:ci}}. Occlusion không cho thấy lợi thế này trên EpaDB, nên đây là khác biệt nhỏ, phụ thuộc phương pháp.

### 3.7. Chỉ nghe khoảng lặng, có đoán được nhãn không?

Đây là phép thử bổ sung: huấn luyện một bộ đoán lỗi phát âm **chỉ** từ khoảng lặng, trên chính dữ liệu dùng để huấn luyện và đánh giá `DirectMDHead`. Nếu khoảng lặng không mang thông tin về nhãn thì model không có shortcut nào từ đó để học. Thiết kế và quy tắc ở mục 7 của `02_method_design_on_asa.md`, được commit trước khi có số.

AUC tính trong từng người nói; 0,5 là đoán mò. Hai hàng đầu là phép thử chính, p đã hiệu chỉnh Holm; các hàng sau để tham khảo, p chưa hiệu chỉnh.

| Bộ đoán chỉ được biết | L2-ARCTIC, AUC | p | EpaDB, AUC | p | Kết luận |
|---|---|---|---|---|---|
| Âm thanh của khoảng lặng | {{probe.corpora.l2arctic.acoustic.auc:.3f}} {{probe.corpora.l2arctic.acoustic.auc:ci}} | {{probe.corpora.l2arctic.acoustic.p_holm:.3f}} | {{probe.corpora.epadb.acoustic.auc:.3f}} {{probe.corpora.epadb.acoustic.auc:ci}} | {{probe.corpora.epadb.acoustic.p_holm:.3f}} | không đáng kể ở cả hai bộ |
| Độ dài khoảng lặng | {{probe.corpora.l2arctic.duration.auc:.3f}} {{probe.corpora.l2arctic.duration.auc:ci}} | {{probe.corpora.l2arctic.duration.p_holm:.3f}} | {{probe.corpora.epadb.duration.auc:.3f}} {{probe.corpora.epadb.duration.auc:ci}} | {{probe.corpora.epadb.duration.p_holm:.3f}} | không đáng kể ở cả hai bộ |
| Khoảng lặng chưa gọt mép | {{probe.corpora.l2arctic.acoustic_raw.auc:.3f}} {{probe.corpora.l2arctic.acoustic_raw.auc:ci}} | {{probe.corpora.l2arctic.acoustic_raw.p_perm:.3f}} | {{probe.corpora.epadb.acoustic_raw.auc:.3f}} {{probe.corpora.epadb.acoustic_raw.auc:ci}} | {{probe.corpora.epadb.acoustic_raw.p_perm:.3f}} | — |
| Đối chứng dương: lời nói của câu | {{probe.corpora.l2arctic.speech.auc:.3f}} {{probe.corpora.l2arctic.speech.auc:ci}} | {{probe.corpora.l2arctic.speech.p_perm:.3f}} | {{probe.corpora.epadb.speech.auc:.3f}} {{probe.corpora.epadb.speech.auc:ci}} | {{probe.corpora.epadb.speech.p_perm:.3f}} | — |
| Trần, nếu biết trước tỉ lệ lỗi thật của câu | {{probe.corpora.l2arctic.acoustic.auc_ceiling_utterance_score:.3f}} | — | {{probe.corpora.epadb.acoustic.auc_ceiling_utterance_score:.3f}} | — | — |

- **Khoảng lặng gần như không giúp đoán nhãn.** Cả bốn phép thử chính đều "không đáng kể": cận trên CI đều dưới 0,55.
- **Thêm khoảng lặng vào bộ đoán đã biết âm vị cũng không có lợi:** AUC đổi {{probe.corpora.l2arctic.acoustic.gain_over_phone:+.5f}} trên L2-ARCTIC và {{probe.corpora.epadb.acoustic.gain_over_phone:+.4f}} trên EpaDB.
- **Không phải bằng 0 tuyệt đối.** Trên L2-ARCTIC, CI của âm thanh khoảng lặng nằm sát trên 0,5. Khoảng lặng chưa gọt mép cho p nhỏ trên cả hai bộ, nhưng mép đó có thể dính đuôi lời nói. Nếu có tín hiệu thì nó rất nhỏ.
- **Phép thử có độ nhạy vừa phải.** Cùng cách làm đó nhận ra tín hiệu khi được nghe lời nói, nhưng AUC của đối chứng cũng chỉ hơi cao hơn 0,5.

## 4. Giới hạn cần nói với thầy

1. **Phép thử chỉ-khoảng-lặng (mục 3.7) có phạm vi hẹp.** Nó chỉ xét khác biệt giữa các câu của cùng một người, nên không loại trừ việc đoán theo người nói hay thiết bị thu. Nó cũng không thấy được tiếng ồn nằm chồng lên lời nói. {{probe.corpora.l2arctic.acoustic.missing_share:pct}}% câu L2-ARCTIC còn quá ít khoảng lặng sau khi lọc và được gán giá trị trung bình.
2. **Chỉ đổi khoảng lặng.** Tiếng ồn chồng lên chính lời nói, như trong lớp học, chưa được thử.
3. **Dữ liệu hẹp:** L2-ARCTIC thu sạch và chỉ có 4 người nói tiếng Việt; chỉ dùng một seed. `7c19bf8` trên EpaDB còn là chuyển miền.
4. **Tín hiệu bị che là không tự nhiên.** Một phần thay đổi điểm có thể do model gặp âm thanh lạ, nhất là khi che cả vùng lời nói dài.
5. **Bản dựng lại 7c19bf8 khớp gần hết, không phải tuyệt đối,** với quyết định OP2 đã công bố: {{self_check.population.l2arctic.linear_l18.decision_agreement_op2:.4f}} trên L2-ARCTIC và {{self_check.population.epadb.linear_l18.decision_agreement_op2:.4f}} trên EpaDB. DirectMD khớp hoàn toàn trên cả hai bộ.
6. **GPU dùng để chạy có lỗi ngẫu nhiên.** Phép thử chính được tính hai lần và phải khớp ({{self_check.population.l2arctic.gpu_mismatches_repaired}} chỗ lệch đã được sửa). Phân tích sâu chỉ tính một lần; chúng tôi tính lại từ đầu ca minh họa và 6 ca chọn ngẫu nhiên, trên cả hai hệ, và kết quả trùng khớp.
7. **Kiểm tra Adebayo ở đây hoán vị trọng số** thay vì khởi tạo lại như bài gốc.

## 5. Việc nên làm tiếp

1. Thử nhiễu lớp học chồng lên cả lời nói, ở nhiều mức SNR.
2. Kiểm tra shortcut theo người nói và thiết bị thu, trên bộ có nhiều người nói hơn.
3. Khi triển khai, gắn cờ các âm sát khoảng lặng, nhất là `/θ, ð/` và `/t, d, k/` cuối từ, để chấm thận trọng hơn.

## 6. Dàn ý 6 slide

### Slide 1. Model đúng vì lý do đúng?
- Câu hỏi: báo `/s/` sai vì nghe `/s/`, hay vì tiếng ồn quanh nó?
- Tiền lệ có thật: độ dài khoảng lặng đoán được nhãn ASVspoof (Müller et al., 2021).
- Hai hệ được kiểm: `DirectMDHead` và `7c19bf8`, trên L2-ARCTIC và EpaDB.
- **Dán:** ô sóng âm và log-mel (hai ô đầu) của `figures/fig1_case_study_s_phoneme.png`.

### Slide 2. Gộp khung trong đoạn /s/ chưa đủ để chặn tiếng ồn
- 18 tầng self-attention trộn cả câu vào từng khung của `/s/`.
- Vì vậy chúng tôi sửa âm thanh trước Transformer rồi xem quyết định có đổi không.
- Ngưỡng kết luận chốt trước khi xem số.
- **Dán:** sơ đồ mục 1.3 của `02_method_design_on_asa.md`.

### Slide 3. Một ca /s/: model nhìn đúng chỗ, nhưng không chỉ nhìn chỗ đó
- Attribution đạt đỉnh tại hoặc sát `/s/` ở cả hai hệ.
- Đổi nền không làm đảo quyết định.
- Với `7c19bf8`, che lời nói xung quanh tác động mạnh hơn che `/s/`.
- **Dán:** `figures/fig1_case_study_s_phoneme.png`; dự phòng `figures/fig2_time_freq_s_heatmap.png`.

### Slide 4. Đổi nền chỉ đảo {{~epadb.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}–{{~l2arctic.linear_l18.population_silence_swap.same_native.all.flip_rate_op2:pct}}% quyết định
- Riêng `/s/` trên L2-ARCTIC: {{~l2arctic.directmd.population_silence_swap.same_native.s.flip_rate_op2:pct}}% và {{~l2arctic.linear_l18.population_silence_swap.same_native.s.flip_rate_op2:pct}}%.
- Trên các âm đang bị báo lỗi, {{~l2arctic.linear_l18.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}–{{~epadb.directmd.population_silence_swap.same_native.all.newly_accepted_among_flagged_op2:pct}}% cảnh báo biến mất.
- Các ca đảo tập trung ở âm sát khoảng lặng; nhạy nhất là `/θ, ð/` và `/t, d, k/` cuối từ.
- **Dán:** bảng mục 3.1 (bốn hàng đầu và hàng `/s/`).

### Slide 5. Model dựa vào âm đích và cả lời nói xung quanh
- Mass tại âm đích gấp {{~epadb.linear_l18.metrics.mass_coart40_lift__ig_zero:.1f}} đến {{~l2arctic.directmd.metrics.mass_coart40_lift__ig_zero:.1f}} lần ngẫu nhiên.
- Che khoảng lặng tác động yếu hơn hẳn che âm đích.
- Che lời nói xung quanh tác động ngang tầm che âm đích.
- **Dán:** `figures/fig3_aggregate_audit_l2arctic_epadb.png` và ba hàng đầu của bảng mục 3.3.

### Slide 6. Kết luận: chưa thấy shortcut tiếng ồn, nhưng chưa thể loại trừ
- Không hệ nào chạm ngưỡng rò rỉ; một trường hợp đạt "dựa vào âm đích", ba trường hợp chưa kết luận.
- Bộ đoán chỉ nghe khoảng lặng gần như đoán mò: AUC {{probe.corpora.l2arctic.acoustic.auc:.2f}} và {{probe.corpora.epadb.acoustic.auc:.2f}}.
- Chưa kiểm, cũng là bước tiếp: nhiễu lớp học chồng lên lời nói, shortcut theo người nói.
- **Dán:** bảng mục 3.5 và hai hàng đầu của bảng mục 3.7.

## 7. Chạy lại và đối chiếu

```powershell
.venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --corpus l2arctic epadb --models directmd linear_l18 --max-samples 60 --seed 42 --device auto
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/silence_probe.py
```

```powershell
.venv-xai/Scripts/python.exe scripts/xai/render_report.py --check
```

File này được sinh từ `03_template.md`, `results/xai_audit_summary.json` và `results/silence_probe.json`. Muốn sửa chữ thì sửa template rồi chạy `render_report.py`; không sửa số bằng tay.
