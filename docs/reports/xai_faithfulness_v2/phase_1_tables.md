# Phase 1: bảng số liệu

Sinh tự động bởi `scripts/xai_v2/phase1_report.py`, không sửa tay. Ngoặc vuông là khoảng t 95% theo người nói.

## EpaDB: H1–H4 (confirmatory)

| Phép | Ca | Trung bình | p Holm | Kết quả | Câu | Người nói | Bỏ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1/directmd | mọi bản đồ | 0.011 [-0.075; 0.097] | 0.7891 | not_detected | 95 | 10 | 0 |
| H2/directmd | mọi bản đồ | 0.271 [0.170; 0.372] | 0.0137 | as_predicted | 95 | 10 | 0 |
| H3/directmd | mọi bản đồ | -0.187 [-0.259; -0.114] | 0.0137 | opposite | 95 | 10 | 0 |
| H1/linear_l18 | mọi bản đồ | 0.035 [-0.039; 0.110] | 0.7148 | not_detected | 95 | 10 | 0 |
| H2/linear_l18 | mọi bản đồ | 0.247 [0.158; 0.336] | 0.0137 | as_predicted | 95 | 10 | 0 |
| H3/linear_l18 | mọi bản đồ | 0.060 [-0.045; 0.165] | 0.7148 | not_detected | 95 | 10 | 0 |
| H4/directmd | mọi bản đồ | 0.313 [0.265; 0.361] | 0.0137 | as_predicted | 95 | 10 | 0 |
| H1/directmd | bỏ ca có cờ | 0.008 [-0.082; 0.098] | 0.8672 | not_detected | 86 | 10 | 9 |
| H2/directmd | bỏ ca có cờ | 0.257 [0.140; 0.373] | 0.0137 | as_predicted | 82 | 10 | 13 |
| H3/directmd | bỏ ca có cờ | -0.192 [-0.264; -0.121] | 0.0137 | opposite | 90 | 10 | 5 |
| H1/linear_l18 | bỏ ca có cờ | 0.039 [-0.035; 0.113] | 0.5684 | not_detected | 86 | 10 | 9 |
| H2/linear_l18 | bỏ ca có cờ | 0.262 [0.173; 0.352] | 0.0137 | as_predicted | 84 | 10 | 11 |
| H3/linear_l18 | bỏ ca có cờ | 0.075 [-0.045; 0.196] | 0.5684 | not_detected | 90 | 10 | 5 |
| H4/directmd | bỏ ca có cờ | 0.311 [0.260; 0.362] | 0.0137 | as_predicted | 79 | 10 | 16 |

## EpaDB: head học nhãn thật và nhãn hoán vị

| Head | AUC trong ô người nói × âm | AUC trong từng âm |
| --- | --- | --- |
| true_s42 | 0.822 | 0.826 |
| true_s52 | 0.816 | 0.816 |
| true_s62 | 0.816 | 0.815 |
| true_s72 | 0.812 | 0.802 |
| true_s82 | 0.798 | 0.801 |
| perm_1 | 0.506 | 0.513 |
| perm_2 | 0.513 | 0.536 |
| perm_3 | 0.445 | 0.467 |
| perm_4 | 0.481 | 0.506 |
| perm_5 | 0.493 | 0.534 |

Trung bình các hoán vị: 0.488; đạt mức null: True.

| Đối chứng của H4 | Spearman |
| --- | --- |
| same_true_labels | 0.721 [0.696; 0.746] |
| same_permuted_labels | 0.681 [0.643; 0.720] |
| different_permuted_labels | 0.415 [0.342; 0.487] |
| same_true_minus_same_permuted | 0.040 [0.021; 0.058] |

### DirectMDHead: H1, H2 trên mẫu phụ, model đã học và model ngẫu nhiên

| Phép / model | Trung bình |
| --- | --- |
| H1/trained | -0.009 [-0.114; 0.097] |
| H1/random_s1 | -0.146 [-0.305; 0.013] |
| H2/trained | 0.248 [0.129; 0.368] |
| H2/random_s1 | 0.440 [0.324; 0.556] |

### DirectMDHead: chất lượng bản đồ

| Bản đồ | Số | ok | low_delta | not_converged |
| --- | --- | --- | --- | --- |
| trained/zero | 190 | 190 | 5 | 1 |
| trained/pink | 190 | 190 | 5 | 4 |
| trained/noise_30db | 190 | 190 | 4 | 5 |
| trained/silence_swap | 190 | 190 | 5 | 2 |
| trained/shift_100ms | 190 | 190 | 4 | 5 |
| trained/pink_free | 190 | 190 | 6 | 3 |
| trained/matched | 190 | 190 | 3 | 1 |
| trained/context | 190 | 190 | 4 | 5 |
| trained/input_x_gradient | 190 | 190 | 0 | 0 |
| random_s1/zero | 190 | 190 | 106 | 0 |
| random_s1/pink | 100 | 100 | 19 | 0 |
| random_s1/noise_30db | 100 | 100 | 50 | 0 |
| random_s1/silence_swap | 100 | 100 | 59 | 0 |
| random_s1/shift_100ms | 100 | 100 | 57 | 0 |
| random_s2/zero | 190 | 190 | 76 | 0 |
| random_s3/zero | 190 | 190 | 109 | 0 |
| true_s42/zero | 190 | 190 | 5 | 1 |
| true_s52/zero | 190 | 190 | 3 | 1 |
| true_s62/zero | 190 | 190 | 1 | 1 |
| perm_1/zero | 190 | 190 | 4 | 2 |
| perm_2/zero | 190 | 190 | 3 | 1 |
| perm_3/zero | 190 | 190 | 6 | 3 |
| again_1/zero | 100 | 100 | 3 | 3 |
| again_2/zero | 100 | 100 | 1 | 0 |
| again_3/zero | 100 | 100 | 3 | 2 |
| random_hf/zero | 100 | 100 | 3 | 0 |
| cascade_head/zero | 100 | 100 | 44 | 0 |
| cascade_top/zero | 100 | 100 | 60 | 1 |
| cascade_cnn/zero | 100 | 100 | 68 | 0 |
| only_top/zero | 100 | 100 | 2 | 1 |
| only_low/zero | 100 | 100 | 2 | 0 |
| only_position/zero | 100 | 100 | 1 | 2 |
| only_cnn/zero | 100 | 100 | 1 | 0 |

### DirectMDHead: Comprehensiveness (cao hơn là tốt), Sufficiency (thấp hơn là tốt)

| Metric | ig | occlusion | shifted | ig_minus_occlusion | ig_minus_shifted |
| --- | --- | --- | --- | --- | --- |
| comprehensiveness_logit | 1.916 [1.354; 2.477] | 2.423 [1.821; 3.024] | 0.586 [0.402; 0.770] | -0.507 [-0.696; -0.318] | 1.330 [0.915; 1.745] |
| comprehensiveness_p | 0.141 [0.102; 0.180] | 0.200 [0.151; 0.248] | 0.035 [0.019; 0.051] | -0.059 [-0.081; -0.036] | 0.106 [0.078; 0.134] |
| sufficiency_logit | 1.175 [0.856; 1.495] | 1.009 [0.666; 1.352] | 2.133 [1.737; 2.529] | 0.167 [-0.164; 0.497] | -0.957 [-1.423; -0.491] |
| sufficiency_p | 0.071 [0.033; 0.108] | 0.062 [0.036; 0.088] | 0.133 [0.097; 0.170] | 0.009 [-0.029; 0.047] | -0.063 [-0.108; -0.017] |

### 7c19bf8: H1, H2 trên mẫu phụ, model đã học và model ngẫu nhiên

| Phép / model | Trung bình |
| --- | --- |
| H1/trained | 0.033 [-0.049; 0.115] |
| H1/random_s1 | -0.055 [-0.180; 0.070] |
| H2/trained | 0.253 [0.152; 0.353] |
| H2/random_s1 | 0.451 [0.304; 0.597] |

### 7c19bf8: chất lượng bản đồ

| Bản đồ | Số | ok | low_delta | not_converged |
| --- | --- | --- | --- | --- |
| trained/zero | 190 | 190 | 4 | 1 |
| trained/pink | 190 | 190 | 3 | 5 |
| trained/noise_30db | 190 | 190 | 2 | 1 |
| trained/silence_swap | 190 | 190 | 2 | 0 |
| trained/shift_100ms | 190 | 190 | 5 | 4 |
| trained/pink_free | 190 | 190 | 4 | 1 |
| trained/matched | 190 | 190 | 2 | 2 |
| trained/context | 190 | 190 | 7 | 0 |
| trained/input_x_gradient | 190 | 190 | 0 | 0 |
| random_s1/zero | 190 | 190 | 21 | 0 |
| random_s1/pink | 100 | 100 | 15 | 0 |
| random_s1/noise_30db | 100 | 100 | 9 | 0 |
| random_s1/silence_swap | 100 | 100 | 8 | 0 |
| random_s1/shift_100ms | 100 | 100 | 6 | 0 |
| random_s2/zero | 190 | 190 | 16 | 0 |
| random_s3/zero | 190 | 190 | 22 | 0 |
| random_hf/zero | 100 | 100 | 12 | 0 |
| cascade_head/zero | 100 | 100 | 14 | 0 |
| cascade_top/zero | 100 | 100 | 10 | 1 |
| cascade_cnn/zero | 100 | 100 | 37 | 0 |
| only_top/zero | 100 | 100 | 2 | 0 |
| only_low/zero | 100 | 100 | 0 | 0 |
| only_position/zero | 100 | 100 | 3 | 0 |
| only_cnn/zero | 100 | 100 | 2 | 0 |

### 7c19bf8: Comprehensiveness (cao hơn là tốt), Sufficiency (thấp hơn là tốt)

| Metric | ig | occlusion | shifted | ig_minus_occlusion | ig_minus_shifted |
| --- | --- | --- | --- | --- | --- |
| comprehensiveness_logit | 3.590 [2.746; 4.435] | 4.036 [3.305; 4.767] | 0.956 [0.754; 1.158] | -0.445 [-0.631; -0.259] | 2.634 [1.948; 3.321] |
| comprehensiveness_p | 0.150 [0.115; 0.184] | 0.170 [0.141; 0.199] | 0.036 [0.029; 0.042] | -0.020 [-0.030; -0.011] | 0.114 [0.083; 0.144] |
| sufficiency_logit | 1.412 [0.970; 1.853] | 1.361 [0.987; 1.735] | 3.701 [3.211; 4.191] | 0.051 [-0.187; 0.289] | -2.290 [-2.726; -1.853] |
| sufficiency_p | 0.052 [0.033; 0.070] | 0.053 [0.036; 0.069] | 0.157 [0.142; 0.171] | -0.001 [-0.010; 0.008] | -0.105 [-0.123; -0.087] |

## L2-ARCTIC (Vietnamese): H1–H4 (descriptive)

| Phép | Ca | Trung bình | p Holm | Kết quả | Câu | Người nói | Bỏ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1/directmd | mọi bản đồ | 0.133 [0.041; 0.225] | - | - | 40 | 4 | 0 |
| H2/directmd | mọi bản đồ | 0.521 [0.457; 0.585] | - | - | 40 | 4 | 0 |
| H3/directmd | mọi bản đồ | -0.080 [-0.473; 0.313] | - | - | 40 | 4 | 0 |
| H1/linear_l18 | mọi bản đồ | 0.163 [0.082; 0.244] | - | - | 40 | 4 | 0 |
| H2/linear_l18 | mọi bản đồ | 0.506 [0.425; 0.587] | - | - | 40 | 4 | 0 |
| H3/linear_l18 | mọi bản đồ | -0.006 [-0.285; 0.274] | - | - | 40 | 4 | 0 |
| H4/directmd | mọi bản đồ | 0.297 [0.262; 0.332] | - | - | 40 | 4 | 0 |
| H1/directmd | bỏ ca có cờ | 0.131 [0.037; 0.226] | - | - | 39 | 4 | 1 |
| H2/directmd | bỏ ca có cờ | 0.519 [0.454; 0.583] | - | - | 39 | 4 | 1 |
| H3/directmd | bỏ ca có cờ | -0.080 [-0.473; 0.313] | - | - | 40 | 4 | 0 |
| H1/linear_l18 | bỏ ca có cờ | 0.155 [0.072; 0.238] | - | - | 35 | 4 | 5 |
| H2/linear_l18 | bỏ ca có cờ | 0.500 [0.420; 0.581] | - | - | 32 | 4 | 8 |
| H3/linear_l18 | bỏ ca có cờ | 0.020 [-0.245; 0.285] | - | - | 35 | 4 | 5 |
| H4/directmd | bỏ ca có cờ | 0.300 [0.267; 0.334] | - | - | 36 | 4 | 4 |

## L2-ARCTIC (Vietnamese): head học nhãn thật và nhãn hoán vị

| Head | AUC trong ô người nói × âm | AUC trong từng âm |
| --- | --- | --- |
| true_s42 | 0.848 | 0.848 |
| true_s52 | 0.849 | 0.849 |
| true_s62 | 0.852 | 0.852 |
| true_s72 | 0.845 | 0.845 |
| true_s82 | 0.845 | 0.845 |
| perm_1 | 0.475 | 0.475 |
| perm_2 | 0.483 | 0.483 |
| perm_3 | 0.471 | 0.471 |
| perm_4 | 0.486 | 0.486 |
| perm_5 | 0.482 | 0.482 |

Trung bình các hoán vị: 0.480; đạt mức null: True.

### DirectMDHead: chất lượng bản đồ

| Bản đồ | Số | ok | low_delta | not_converged |
| --- | --- | --- | --- | --- |
| trained/zero | 80 | 80 | 0 | 0 |
| trained/pink | 80 | 80 | 1 | 1 |
| trained/noise_30db | 80 | 80 | 0 | 1 |
| trained/silence_swap | 80 | 80 | 0 | 0 |
| trained/shift_100ms | 80 | 80 | 0 | 0 |
| trained/pink_free | 80 | 80 | 0 | 0 |
| trained/matched | 80 | 80 | 0 | 0 |
| trained/context | 80 | 80 | 0 | 1 |
| trained/input_x_gradient | 80 | 80 | 0 | 0 |
| random_s1/zero | 80 | 80 | 37 | 0 |
| random_s2/zero | 80 | 80 | 51 | 0 |
| random_s3/zero | 80 | 80 | 43 | 0 |
| true_s42/zero | 80 | 80 | 0 | 0 |
| true_s52/zero | 80 | 80 | 1 | 1 |
| true_s62/zero | 80 | 80 | 1 | 1 |
| perm_1/zero | 80 | 80 | 0 | 0 |
| perm_2/zero | 80 | 80 | 5 | 3 |
| perm_3/zero | 80 | 80 | 0 | 0 |

### DirectMDHead: Comprehensiveness (cao hơn là tốt), Sufficiency (thấp hơn là tốt)

| Metric | ig | occlusion | shifted | ig_minus_occlusion | ig_minus_shifted |
| --- | --- | --- | --- | --- | --- |
| comprehensiveness_logit | 2.112 [1.593; 2.632] | 2.476 [1.434; 3.517] | 0.452 [0.395; 0.509] | -0.363 [-0.963; 0.237] | 1.660 [1.085; 2.235] |
| comprehensiveness_p | 0.161 [0.078; 0.243] | 0.203 [0.067; 0.339] | 0.034 [0.017; 0.052] | -0.042 [-0.106; 0.022] | 0.126 [0.053; 0.199] |
| sufficiency_logit | 0.938 [0.583; 1.292] | 0.715 [0.021; 1.410] | 2.343 [1.986; 2.700] | 0.223 [-0.226; 0.672] | -1.405 [-2.001; -0.809] |
| sufficiency_p | 0.089 [0.068; 0.110] | 0.075 [0.065; 0.086] | 0.164 [0.119; 0.208] | 0.014 [-0.017; 0.044] | -0.074 [-0.138; -0.010] |

### 7c19bf8: chất lượng bản đồ

| Bản đồ | Số | ok | low_delta | not_converged |
| --- | --- | --- | --- | --- |
| trained/zero | 80 | 80 | 5 | 1 |
| trained/pink | 80 | 80 | 2 | 0 |
| trained/noise_30db | 80 | 80 | 2 | 1 |
| trained/silence_swap | 80 | 80 | 1 | 1 |
| trained/shift_100ms | 80 | 80 | 1 | 0 |
| trained/pink_free | 80 | 80 | 0 | 1 |
| trained/matched | 80 | 80 | 0 | 1 |
| trained/context | 80 | 80 | 1 | 0 |
| trained/input_x_gradient | 80 | 80 | 0 | 0 |
| random_s1/zero | 80 | 80 | 7 | 0 |
| random_s2/zero | 80 | 80 | 8 | 0 |
| random_s3/zero | 80 | 80 | 6 | 0 |

### 7c19bf8: Comprehensiveness (cao hơn là tốt), Sufficiency (thấp hơn là tốt)

| Metric | ig | occlusion | shifted | ig_minus_occlusion | ig_minus_shifted |
| --- | --- | --- | --- | --- | --- |
| comprehensiveness_logit | 3.579 [1.606; 5.553] | 4.620 [2.565; 6.674] | 0.949 [0.594; 1.304] | -1.040 [-1.460; -0.620] | 2.630 [0.957; 4.303] |
| comprehensiveness_p | 0.201 [0.108; 0.294] | 0.273 [0.170; 0.376] | 0.045 [0.032; 0.059] | -0.072 [-0.108; -0.036] | 0.156 [0.072; 0.239] |
| sufficiency_logit | 1.966 [1.094; 2.838] | 1.339 [0.674; 2.005] | 4.397 [3.296; 5.498] | 0.626 [0.366; 0.886] | -2.431 [-3.287; -1.575] |
| sufficiency_p | 0.097 [0.036; 0.158] | 0.060 [0.013; 0.107] | 0.267 [0.221; 0.313] | 0.037 [0.021; 0.053] | -0.170 [-0.208; -0.132] |
