# Bảng số liệu, nhóm `test`

Sinh tự động bởi `scripts/xai_v2_autonomous/figures.py`, không sửa tay. Ngoặc vuông: khoảng t 95% theo người nói.

## Tám phép thử (thăm dò)

| Phép thử | Giá trị | Người | p | p sau Holm | Kết luận | Ở cùng mức lời câu |
| --- | --- | --- | --- | --- | --- | --- |
| K1/directmd | 0.0474 [0.0312; 0.0635] | 10 | 0.002 | 0.016 | supported | - |
| K2/directmd | 1.0905 [0.6998; 1.4812] | 10 | 0.002 | 0.016 | supported | 0.780 [0.248; 1.354] |
| K3/directmd | 1.9333 [1.1059; 2.7606] | 10 | 0.002 | 0.016 | supported, context helps | 1.161 [0.442; 1.893] |
| K4/directmd | -0.0032 [-0.0047; -0.0016] | 10 | 0.0039 | 0.016 | supported | - |
| K1/linear_l18 | 0.0263 [0.0078; 0.0449] | 10 | 0.016 | 0.016 | supported | - |
| K2/linear_l18 | 1.2657 [0.7770; 1.7544] | 10 | 0.002 | 0.016 | supported | 0.851 [0.242; 1.553] |
| K3/linear_l18 | 0.8870 [0.4193; 1.3547] | 10 | 0.0039 | 0.016 | supported, context helps | 0.948 [0.108; 1.857] |
| K4/linear_l18 | -0.0090 [-0.0117; -0.0064] | 10 | 0.002 | 0.016 | supported | - |

## Lời câu và âm thanh

| Điểm | AUC | AUC trong cùng âm |
| --- | --- | --- |
| phone | 0.854 [0.828; 0.879] | 0.500 [0.500; 0.500] |
| text | 0.916 [0.900; 0.932] | 0.802 [0.782; 0.823] |
| directmd | 0.914 [0.894; 0.934] | 0.831 [0.803; 0.858] |
| directmd/no_target | 0.837 [0.812; 0.862] | 0.630 [0.585; 0.676] |
| directmd/no_context | 0.839 [0.808; 0.871] | 0.683 [0.645; 0.721] |
| directmd/silence | 0.767 [0.752; 0.782] | 0.509 [0.476; 0.541] |
| directmd/nothing | 0.763 [0.746; 0.780] | 0.493 [0.467; 0.520] |
| linear_l18 | 0.765 [0.754; 0.775] | 0.683 [0.658; 0.708] |
| linear_l18/no_target | 0.597 [0.574; 0.619] | 0.587 [0.554; 0.620] |
| linear_l18/no_context | 0.651 [0.622; 0.680] | 0.684 [0.642; 0.726] |
| linear_l18/silence | 0.395 [0.380; 0.410] | 0.470 [0.433; 0.507] |
| linear_l18/nothing | 0.407 [0.387; 0.427] | 0.477 [0.441; 0.513] |
| retrained/everything | 0.918 [0.896; 0.941] | 0.835 [0.805; 0.866] |
| retrained/target_audio | 0.886 [0.863; 0.908] | 0.729 [0.703; 0.755] |
| retrained/context_audio | 0.867 [0.842; 0.892] | 0.637 [0.590; 0.683] |
| retrained/background | 0.840 [0.816; 0.863] | 0.553 [0.522; 0.583] |
| retrained/everything, phone hidden | 0.869 [0.842; 0.895] | 0.781 [0.746; 0.816] |
| trained_with_gaps/clean | 0.916 [0.895; 0.936] | 0.819 [0.790; 0.848] |
| trained_with_gaps/no_target | 0.871 [0.847; 0.895] | 0.663 [0.603; 0.722] |
| trained_with_gaps/no_context | 0.888 [0.862; 0.913] | 0.746 [0.717; 0.775] |
| trained_with_gaps/nothing | 0.809 [0.792; 0.826] | 0.517 [0.484; 0.550] |
| text+place | 0.917 [0.901; 0.933] | 0.807 [0.788; 0.825] |
| text+duration | 0.917 [0.901; 0.933] | 0.806 [0.787; 0.826] |
| text+directmd | 0.930 [0.915; 0.945] | 0.850 [0.827; 0.872] |
| text+linear_l18 | 0.929 [0.917; 0.942] | 0.829 [0.801; 0.858] |
| text+both | 0.937 [0.924; 0.950] | 0.855 [0.829; 0.882] |
| text+retrained/everything | 0.931 [0.915; 0.948] | 0.851 [0.828; 0.875] |
| text+retrained/target_audio | 0.921 [0.905; 0.937] | 0.820 [0.800; 0.841] |
| text+retrained/context_audio | 0.918 [0.902; 0.934] | 0.808 [0.787; 0.829] |
| text+retrained/background | 0.916 [0.900; 0.933] | 0.802 [0.781; 0.824] |

| Hiệu AUC trong cùng âm | Giá trị |
| --- | --- |
| text minus phone | 0.302 [0.282; 0.323] |
| text+place minus text | 0.004 [-0.001; 0.010] |
| text+duration minus text | 0.004 [-0.000; 0.008] |
| text+both minus text+directmd | 0.005 [-0.005; 0.016] |
| directmd minus text | 0.028 [0.001; 0.055] |
| linear_l18 minus text | -0.120 [-0.152; -0.089] |
| retrained/everything minus retrained/target_audio | 0.106 [0.087; 0.126] |
| retrained/target_audio minus retrained/background | 0.176 [0.136; 0.217] |
| retrained/context_audio minus retrained/background | 0.084 [0.039; 0.130] |
| retrained/background minus phone | 0.053 [0.022; 0.083] |
| text+retrained/everything minus text+retrained/target_audio | 0.031 [0.020; 0.043] |
| text+retrained/target_audio minus text | 0.018 [0.010; 0.026] |
| text+retrained/context_audio minus text | 0.006 [0.001; 0.011] |
| directmd minus directmd/no_context | 0.147 [0.114; 0.181] |
| directmd minus directmd/no_target | 0.200 [0.158; 0.243] |
| linear_l18 minus linear_l18/no_context | -0.001 [-0.035; 0.033] |
| linear_l18 minus linear_l18/no_target | 0.095 [0.049; 0.142] |

| DirectMD: thêm vào lời câu | Mức tăng | Người | Âm |
| --- | --- | --- | --- |
| all | 0.047 [0.031; 0.064] | 10 | 5698 |
| without_AH | 0.059 [0.044; 0.073] | 10 | 5225 |
| usual_canonical_sequence | 0.043 [0.019; 0.067] | 10 | 4304 |
| sentences_not_in_dev | - | 0 | 41 |
| no_deletions | 0.041 [0.025; 0.057] | 10 | 5623 |
| all_speakers | 0.047 [0.031; 0.064] | 10 | - |

| 7c19bf8: thêm vào lời câu | Mức tăng | Người | Âm |
| --- | --- | --- | --- |
| all | 0.026 [0.008; 0.045] | 10 | 5698 |
| without_AH | 0.039 [0.021; 0.058] | 10 | 5225 |
| usual_canonical_sequence | 0.030 [0.003; 0.058] | 10 | 4304 |
| sentences_not_in_dev | - | 0 | 41 |
| no_deletions | 0.021 [0.001; 0.041] | 10 | 5623 |
| all_speakers | 0.026 [0.008; 0.045] | 10 | - |

## Bỏ vùng (100 cặp, 10 người)

| DirectMD | room_a | room_b | pink | zero |
| --- | --- | --- | --- | --- |
| đủ âm thanh | 3.41 [2.32; 4.51] | 3.41 [2.32; 4.51] | 3.41 [2.32; 4.51] | 3.41 [2.32; 4.51] |
| không còn gì | -0.41 [-1.39; 0.57] | -0.01 [-0.74; 0.71] | -0.04 [-0.24; 0.16] | -0.17 [-0.37; 0.04] |
| Shapley: target | 1.81 [1.20; 2.41] | 1.64 [0.87; 2.42] | 1.71 [1.04; 2.39] | 1.66 [1.06; 2.26] |
| Shapley: near | 1.07 [0.48; 1.66] | 0.91 [0.43; 1.39] | 0.87 [0.39; 1.36] | 0.94 [0.38; 1.49] |
| Shapley: far | 0.86 [0.47; 1.25] | 0.73 [0.51; 0.94] | 0.83 [0.49; 1.16] | 0.98 [0.64; 1.33] |
| Shapley: silence | 0.08 [-0.17; 0.32] | 0.15 [-0.03; 0.33] | 0.04 [-0.12; 0.20] | 0.00 [-0.27; 0.28] |
| target_alone | 1.00 [0.53; 1.47] | 1.06 [0.48; 1.63] | 1.04 [0.39; 1.69] | 0.81 [0.31; 1.30] |
| context_alone | 1.15 [0.56; 1.73] | 1.36 [0.54; 2.18] | 1.30 [0.65; 1.95] | 1.27 [0.84; 1.71] |
| lost_without_target | 2.28 [1.38; 3.19] | 2.20 [1.39; 3.00] | 2.45 [1.55; 3.35] | 2.25 [1.53; 2.97] |
| lost_without_context | 2.22 [1.32; 3.12] | 2.10 [1.43; 2.77] | 2.12 [1.33; 2.91] | 2.34 [1.59; 3.09] |
| interaction_target_context | 0.89 [-0.08; 1.86] | 1.17 [0.60; 1.74] | 1.31 [0.39; 2.23] | 0.82 [-0.13; 1.77] |

| 7c19bf8 | room_a | room_b | pink | zero |
| --- | --- | --- | --- | --- |
| đủ âm thanh | 3.01 [1.63; 4.38] | 3.01 [1.63; 4.38] | 3.01 [1.63; 4.38] | 3.01 [1.63; 4.38] |
| không còn gì | -0.01 [-0.60; 0.59] | -0.03 [-0.81; 0.76] | -0.14 [-0.44; 0.15] | -0.00 [-0.20; 0.20] |
| Shapley: target | 2.19 [0.98; 3.40] | 2.13 [1.10; 3.17] | 2.03 [0.96; 3.09] | 2.06 [1.09; 3.03] |
| Shapley: near | 0.71 [0.35; 1.07] | 0.72 [0.43; 1.00] | 0.81 [0.38; 1.25] | 0.85 [0.47; 1.24] |
| Shapley: far | 0.18 [-0.24; 0.59] | 0.15 [-0.25; 0.55] | 0.16 [-0.26; 0.59] | 0.11 [-0.21; 0.43] |
| Shapley: silence | -0.06 [-0.23; 0.11] | 0.03 [-0.13; 0.19] | 0.15 [0.00; 0.29] | -0.02 [-0.18; 0.15] |
| target_alone | 1.99 [1.00; 2.99] | 2.13 [1.16; 3.10] | 1.58 [0.66; 2.51] | 1.68 [0.89; 2.46] |
| context_alone | 1.05 [0.54; 1.57] | 1.09 [0.49; 1.69] | 1.10 [0.39; 1.82] | 1.22 [0.82; 1.61] |
| lost_without_target | 2.12 [0.60; 3.64] | 2.00 [0.53; 3.47] | 2.25 [0.88; 3.61] | 2.09 [0.76; 3.43] |
| lost_without_context | 1.15 [0.26; 2.03] | 1.02 [0.23; 1.81] | 1.22 [0.18; 2.26] | 0.95 [-0.07; 1.97] |
| interaction_target_context | 0.22 [-1.08; 1.52] | 0.05 [-1.24; 1.33] | 0.63 [-0.44; 1.70] | -0.01 [-1.11; 1.09] |

## Im lặng

| DirectMD: AUGRC | Giá trị |
| --- | --- |
| margin | 0.0230 [0.0166; 0.0294] |
| mean_margin | 0.0227 [0.0162; 0.0292] |
| text | 0.0195 [0.0141; 0.0249] |
| seeds | 0.0231 [0.0168; 0.0294] |
| stability | 0.0229 [0.0166; 0.0293] |
| base | 0.0195 [0.0141; 0.0249] |
| margins | 0.0226 [0.0163; 0.0290] |
| removal_only | 0.0230 [0.0167; 0.0294] |
| base+removal | 0.0199 [0.0146; 0.0251] |
| all | 0.0204 [0.0153; 0.0255] |
| augrc_of_a_perfect_ranking | 0.0067 [0.0052; 0.0083] |
| augrc_of_a_random_ranking | 0.0574 [0.0507; 0.0640] |
| mean_margin minus margin | -0.0003 [-0.0009; 0.0003] |
| text minus margin | -0.0035 [-0.0051; -0.0018] |
| seeds minus margin | 0.0001 [-0.0004; 0.0005] |
| stability minus margin | -0.0001 [-0.0002; 0.0001] |
| removal_only minus margin | 0.0001 [-0.0001; 0.0002] |
| all minus mean_margin | -0.0023 [-0.0047; 0.0000] |
| all minus base | 0.0009 [-0.0001; 0.0019] |

| 7c19bf8: AUGRC | Giá trị |
| --- | --- |
| margin | 0.0327 [0.0251; 0.0403] |
| mean_margin | 0.0325 [0.0251; 0.0399] |
| text | 0.0234 [0.0181; 0.0288] |
| seeds | 0.0332 [0.0258; 0.0405] |
| stability | 0.0326 [0.0249; 0.0402] |
| base | 0.0234 [0.0181; 0.0288] |
| margins | 0.0325 [0.0251; 0.0399] |
| removal_only | 0.0321 [0.0248; 0.0393] |
| base+removal | 0.0233 [0.0178; 0.0287] |
| all | 0.0236 [0.0183; 0.0288] |
| augrc_of_a_perfect_ranking | 0.0113 [0.0088; 0.0138] |
| augrc_of_a_random_ranking | 0.0742 [0.0650; 0.0834] |
| mean_margin minus margin | -0.0002 [-0.0008; 0.0003] |
| text minus margin | -0.0092 [-0.0121; -0.0064] |
| seeds minus margin | 0.0005 [-0.0003; 0.0013] |
| stability minus margin | -0.0001 [-0.0005; 0.0002] |
| removal_only minus margin | -0.0006 [-0.0010; -0.0003] |
| all minus mean_margin | -0.0089 [-0.0118; -0.0060] |
| all minus base | 0.0001 [-0.0006; 0.0009] |
