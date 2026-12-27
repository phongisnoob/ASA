# Phase 2: bảng số

Sinh bằng `python -m scripts.xai_v2.phase2_report`.

## Giám khảo so với nhãn người

| Giám khảo | Bộ / nhóm | Âm đúng | Âm lỗi | Độ chính xác cân bằng | Trung vị người nói | Kết quả |
| --- | --- | --- | --- | --- | --- | --- |
| wav2vec2-espeak | all/all | 7891 | 8266 | 0.698 [0.686; 0.709] | 0.704 | không |
| wav2vec2-espeak | all/vowel | 3879 | 3917 | 0.722 [0.707; 0.736] | 0.708 | không |
| wav2vec2-espeak | all/fricative | 2445 | 2782 | 0.637 [0.602; 0.677] | 0.612 | không |
| wav2vec2-espeak | all/stop | 758 | 758 | 0.703 [0.661; 0.741] | 0.713 | không |
| wav2vec2-espeak | all/other | 809 | 809 | 0.771 [0.744; 0.793] | 0.763 | không |
| wav2vec2-espeak | epadb/all | 2066 | 2304 | 0.719 [0.703; 0.736] | 0.709 | không |
| wav2vec2-espeak | epadb/vowel | 1281 | 1319 | 0.716 [0.696; 0.736] | 0.708 | không |
| wav2vec2-espeak | epadb/fricative | 306 | 506 | 0.712 [0.665; 0.752] | 0.646 | không |
| wav2vec2-espeak | epadb/stop | 312 | 312 | 0.715 [0.677; 0.754] | 0.679 | không |
| wav2vec2-espeak | epadb/other | 167 | 167 | 0.749 [0.704; 0.793] | – | không |
| wav2vec2-espeak | l2arctic/all | 5825 | 5962 | 0.688 [0.675; 0.702] | 0.680 | không |
| wav2vec2-espeak | l2arctic/vowel | 2598 | 2598 | 0.725 [0.708; 0.741] | 0.706 | không |
| wav2vec2-espeak | l2arctic/fricative | 2139 | 2276 | 0.619 [0.578; 0.658] | 0.609 | không |
| wav2vec2-espeak | l2arctic/stop | 446 | 446 | 0.694 [0.634; 0.762] | 0.773 | không |
| wav2vec2-espeak | l2arctic/other | 642 | 642 | 0.777 [0.740; 0.803] | 0.763 | không |
| Allosaurus | all/all | 7891 | 8266 | 0.660 [0.645; 0.674] | 0.650 | không |
| Allosaurus | all/vowel | 3879 | 3917 | 0.675 [0.656; 0.693] | 0.661 | không |
| Allosaurus | all/fricative | 2445 | 2782 | 0.599 [0.577; 0.624] | 0.589 | không |
| Allosaurus | all/stop | 758 | 758 | 0.687 [0.657; 0.717] | 0.706 | không |
| Allosaurus | all/other | 809 | 809 | 0.748 [0.714; 0.778] | 0.788 | không |
| Allosaurus | epadb/all | 2066 | 2304 | 0.650 [0.629; 0.669] | 0.641 | không |
| Allosaurus | epadb/vowel | 1281 | 1319 | 0.646 [0.621; 0.669] | 0.657 | không |
| Allosaurus | epadb/fricative | 306 | 506 | 0.655 [0.611; 0.706] | 0.586 | không |
| Allosaurus | epadb/stop | 312 | 312 | 0.641 [0.604; 0.672] | 0.636 | không |
| Allosaurus | epadb/other | 167 | 167 | 0.692 [0.634; 0.754] | – | không |
| Allosaurus | l2arctic/all | 5825 | 5962 | 0.662 [0.645; 0.681] | 0.652 | không |
| Allosaurus | l2arctic/vowel | 2598 | 2598 | 0.689 [0.668; 0.711] | 0.684 | không |
| Allosaurus | l2arctic/fricative | 2139 | 2276 | 0.589 [0.564; 0.615] | 0.590 | không |
| Allosaurus | l2arctic/stop | 446 | 446 | 0.720 [0.680; 0.764] | 0.746 | không |
| Allosaurus | l2arctic/other | 642 | 642 | 0.763 [0.729; 0.796] | 0.788 | không |


## P3: thay đổi logit, dải đặc trưng trừ dải đối chứng

| Bộ | Hệ | Đại lượng | Câu | Trung bình [KTC 95%] |
| --- | --- | --- | --- | --- |
| EpaDB | DirectMDHead | P3 | 95 | -0.925 [-1.247; -0.602] |
| EpaDB | DirectMDHead | Bỏ hết cả hai dải | 95 | 0.697 [0.114; 1.281] |
| EpaDB | DirectMDHead | P3, chỉ âm có hai dải chênh dưới 2 lần | 36 | -0.277 [-0.792; 0.238] |
| EpaDB | DirectMDHead | P3: vowel | 66 | -1.475 [-2.014; -0.935] |
| EpaDB | DirectMDHead | P3: fricative | 35 | -0.031 [-0.680; 0.618] |
| EpaDB | DirectMDHead | P3: stop | 32 | -0.198 [-0.592; 0.196] |
| EpaDB | DirectMDHead | P3: other | 38 | -0.901 [-1.625; -0.178] |
| EpaDB | DirectMDHead | Bỏ hết: vowel | 66 | -0.078 [-0.802; 0.647] |
| EpaDB | DirectMDHead | Bỏ hết: fricative | 35 | 0.271 [-0.601; 1.143] |
| EpaDB | DirectMDHead | Bỏ hết: stop | 32 | -0.380 [-0.899; 0.140] |
| EpaDB | DirectMDHead | Bỏ hết: other | 38 | 3.692 [2.247; 5.137] |
| EpaDB | DirectMDHead | P3: correct | 95 | -0.734 [-1.057; -0.411] |
| EpaDB | DirectMDHead | P3: substitution | 95 | -1.115 [-1.476; -0.755] |
| EpaDB | 7c19bf8 | P3 | 95 | -1.077 [-1.420; -0.734] |
| EpaDB | 7c19bf8 | Bỏ hết cả hai dải | 95 | 0.450 [-0.187; 1.087] |
| EpaDB | 7c19bf8 | P3, chỉ âm có hai dải chênh dưới 2 lần | 36 | -0.840 [-1.607; -0.074] |
| EpaDB | 7c19bf8 | P3: vowel | 66 | -2.062 [-2.836; -1.287] |
| EpaDB | 7c19bf8 | P3: fricative | 35 | 0.163 [-1.218; 1.544] |
| EpaDB | 7c19bf8 | P3: stop | 32 | -0.422 [-1.165; 0.321] |
| EpaDB | 7c19bf8 | P3: other | 38 | -0.995 [-1.420; -0.570] |
| EpaDB | 7c19bf8 | Bỏ hết: vowel | 66 | -0.372 [-1.883; 1.138] |
| EpaDB | 7c19bf8 | Bỏ hết: fricative | 35 | 0.128 [-1.124; 1.379] |
| EpaDB | 7c19bf8 | Bỏ hết: stop | 32 | -0.465 [-1.431; 0.502] |
| EpaDB | 7c19bf8 | Bỏ hết: other | 38 | 2.750 [1.561; 3.939] |
| EpaDB | 7c19bf8 | P3: correct | 95 | -1.194 [-1.762; -0.627] |
| EpaDB | 7c19bf8 | P3: substitution | 95 | -0.960 [-1.257; -0.663] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3 | 40 | -0.838 [-1.818; 0.141] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Bỏ hết cả hai dải | 40 | 0.302 [-0.180; 0.784] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3, chỉ âm có hai dải chênh dưới 2 lần | 14 | -0.575 [-1.319; 0.168] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: vowel | 34 | -1.002 [-2.192; 0.188] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: fricative | 11 | -0.496 [-1.931; 0.940] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: stop | 11 | 0.097 [-0.826; 1.019] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: other | 12 | -0.660 [-2.222; 0.902] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Bỏ hết: vowel | 34 | 0.016 [-0.905; 0.936] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Bỏ hết: fricative | 11 | 0.013 [-2.518; 2.545] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Bỏ hết: stop | 11 | 0.143 [-0.135; 0.422] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Bỏ hết: other | 12 | 2.662 [-1.282; 6.607] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: correct | 40 | -1.271 [-2.589; 0.047] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | P3: substitution | 40 | -0.406 [-1.760; 0.948] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3 | 40 | -1.593 [-2.360; -0.825] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Bỏ hết cả hai dải | 40 | 0.172 [-0.084; 0.428] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3, chỉ âm có hai dải chênh dưới 2 lần | 14 | -0.450 [-2.219; 1.318] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: vowel | 34 | -1.979 [-2.968; -0.989] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: fricative | 11 | -0.819 [-2.959; 1.322] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: stop | 11 | -0.646 [-2.399; 1.107] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: other | 12 | -1.473 [-5.341; 2.394] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Bỏ hết: vowel | 34 | -0.757 [-1.912; 0.398] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Bỏ hết: fricative | 11 | -0.320 [-1.788; 1.148] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Bỏ hết: stop | 11 | -0.246 [-2.419; 1.927] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Bỏ hết: other | 12 | 4.326 [-0.042; 8.695] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: correct | 40 | -2.050 [-3.447; -0.652] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | P3: substitution | 40 | -1.135 [-1.732; -0.539] |

