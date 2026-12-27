# Phase 3: bảng số

Sinh bằng `python -m scripts.xai_v2.phase345_report 3`.

## Khoảng cách điểm giữa âm sai và âm đúng

| Bộ | Hệ | Đại lượng | Câu | Trung bình [KTC 95%] |
| --- | --- | --- | --- | --- |
| EpaDB | DirectMDHead | H1 | 150 | 1.949 [0.744; 3.155] |
| EpaDB | DirectMDHead | H2 | 150 | 0.351 [-0.466; 1.168] |
| EpaDB | DirectMDHead | Khoảng cách trên câu gốc | 150 | 7.534 [6.678; 8.389] |
| EpaDB | DirectMDHead | Mất khi bỏ target | 150 | 3.355 [2.462; 4.249] |
| EpaDB | DirectMDHead | Mất khi bỏ near | 150 | 1.285 [0.865; 1.706] |
| EpaDB | DirectMDHead | Mất khi bỏ far | 150 | 1.527 [1.085; 1.970] |
| EpaDB | DirectMDHead | Mất khi bỏ silence | 150 | 0.248 [0.101; 0.394] |
| EpaDB | DirectMDHead | Mất khi bỏ near+far | 150 | 3.004 [2.001; 4.007] |
| EpaDB | DirectMDHead | Shapley target | 150 | 2.421 [1.767; 3.075] |
| EpaDB | DirectMDHead | Shapley near | 150 | 0.908 [0.674; 1.141] |
| EpaDB | DirectMDHead | Shapley far | 150 | 0.962 [0.609; 1.315] |
| EpaDB | DirectMDHead | Shapley silence | 150 | 0.129 [0.001; 0.257] |
| EpaDB | DirectMDHead | Chỉ giữ target_only | 150 | 4.513 [3.769; 5.256] |
| EpaDB | DirectMDHead | Chỉ giữ context_only | 150 | 4.178 [3.375; 4.982] |
| EpaDB | DirectMDHead | Chỉ giữ target_near | 150 | 5.853 [4.922; 6.784] |
| EpaDB | DirectMDHead | Chỉ giữ target_far | 150 | 6.053 [5.466; 6.641] |
| EpaDB | DirectMDHead | Chỉ giữ target_silence | 150 | 4.530 [3.731; 5.328] |
| EpaDB | DirectMDHead | Chỉ giữ nothing | 150 | 3.114 [2.218; 4.010] |
| EpaDB | DirectMDHead | Chỉ giữ all | 150 | 7.534 [6.678; 8.389] |
| EpaDB | DirectMDHead | H1, thay bằng donor0 | 150 | 2.049 [0.592; 3.506] |
| EpaDB | DirectMDHead | H2, thay bằng donor0 | 150 | 0.325 [-0.525; 1.175] |
| EpaDB | DirectMDHead | H1, thay bằng donor1 | 150 | 2.117 [0.812; 3.422] |
| EpaDB | DirectMDHead | H2, thay bằng donor1 | 150 | 0.369 [-0.516; 1.254] |
| EpaDB | DirectMDHead | H1, thay bằng donor2 | 150 | 1.681 [0.547; 2.815] |
| EpaDB | DirectMDHead | H2, thay bằng donor2 | 150 | 0.359 [-0.491; 1.209] |
| EpaDB | DirectMDHead | H1, thay bằng zero | 150 | 2.409 [1.037; 3.781] |
| EpaDB | DirectMDHead | H2, thay bằng zero | 150 | 0.107 [-0.658; 0.872] |
| EpaDB | DirectMDHead | H1, thay bằng pink | 150 | 1.473 [0.264; 2.681] |
| EpaDB | DirectMDHead | H2, thay bằng pink | 150 | -0.273 [-0.915; 0.370] |
| EpaDB | DirectMDHead | H1, thay bằng free_norm | 150 | 1.762 [0.782; 2.742] |
| EpaDB | DirectMDHead | H2, thay bằng free_norm | 150 | 0.714 [-0.195; 1.623] |
| EpaDB | DirectMDHead | H1, lỗi deletion | 9 | 3.039 [-5.873; 11.951] |
| EpaDB | DirectMDHead | H2, lỗi deletion | 9 | -0.387 [-2.691; 1.917] |
| EpaDB | DirectMDHead | H1, lỗi substitution | 141 | 1.914 [0.711; 3.117] |
| EpaDB | DirectMDHead | H2, lỗi substitution | 141 | 0.454 [-0.460; 1.368] |
| EpaDB | DirectMDHead | H1, chỉ câu chưa từng dùng | 41 | 1.822 [-0.230; 3.874] |
| EpaDB | DirectMDHead | H2, chỉ câu chưa từng dùng | 41 | 0.324 [-1.112; 1.760] |
| EpaDB | 7c19bf8 | H1 | 150 | -0.048 [-0.966; 0.870] |
| EpaDB | 7c19bf8 | H2 | 150 | 1.243 [-0.140; 2.626] |
| EpaDB | 7c19bf8 | Khoảng cách trên câu gốc | 150 | 3.862 [2.655; 5.068] |
| EpaDB | 7c19bf8 | Mất khi bỏ target | 150 | 3.216 [2.085; 4.346] |
| EpaDB | 7c19bf8 | Mất khi bỏ near | 150 | 1.340 [0.464; 2.215] |
| EpaDB | 7c19bf8 | Mất khi bỏ far | 150 | 0.294 [-0.047; 0.636] |
| EpaDB | 7c19bf8 | Mất khi bỏ silence | 150 | 0.012 [-0.160; 0.185] |
| EpaDB | 7c19bf8 | Mất khi bỏ near+far | 150 | 1.972 [0.601; 3.344] |
| EpaDB | 7c19bf8 | Shapley target | 150 | 3.366 [2.492; 4.240] |
| EpaDB | 7c19bf8 | Shapley near | 150 | 1.487 [0.696; 2.277] |
| EpaDB | 7c19bf8 | Shapley far | 150 | 0.262 [-0.072; 0.595] |
| EpaDB | 7c19bf8 | Shapley silence | 150 | 0.076 [-0.149; 0.301] |
| EpaDB | 7c19bf8 | Chỉ giữ target_only | 150 | 1.749 [0.818; 2.679] |
| EpaDB | 7c19bf8 | Chỉ giữ context_only | 150 | 0.646 [-0.486; 1.778] |
| EpaDB | 7c19bf8 | Chỉ giữ target_near | 150 | 3.386 [2.163; 4.608] |
| EpaDB | 7c19bf8 | Chỉ giữ target_far | 150 | 2.468 [1.452; 3.485] |
| EpaDB | 7c19bf8 | Chỉ giữ target_silence | 150 | 1.889 [1.074; 2.704] |
| EpaDB | 7c19bf8 | Chỉ giữ nothing | 150 | -1.329 [-1.881; -0.778] |
| EpaDB | 7c19bf8 | Chỉ giữ all | 150 | 3.862 [2.655; 5.068] |
| EpaDB | 7c19bf8 | H1, thay bằng donor0 | 150 | 0.008 [-1.347; 1.364] |
| EpaDB | 7c19bf8 | H2, thay bằng donor0 | 150 | 1.511 [-0.005; 3.027] |
| EpaDB | 7c19bf8 | H1, thay bằng donor1 | 150 | -0.180 [-1.085; 0.726] |
| EpaDB | 7c19bf8 | H2, thay bằng donor1 | 150 | 0.978 [-0.300; 2.256] |
| EpaDB | 7c19bf8 | H1, thay bằng donor2 | 150 | 0.028 [-0.861; 0.916] |
| EpaDB | 7c19bf8 | H2, thay bằng donor2 | 150 | 1.241 [-0.280; 2.762] |
| EpaDB | 7c19bf8 | H1, thay bằng zero | 150 | -0.159 [-1.320; 1.002] |
| EpaDB | 7c19bf8 | H2, thay bằng zero | 150 | 1.398 [0.266; 2.529] |
| EpaDB | 7c19bf8 | H1, thay bằng pink | 150 | 0.981 [0.188; 1.774] |
| EpaDB | 7c19bf8 | H2, thay bằng pink | 150 | 1.300 [0.144; 2.456] |
| EpaDB | 7c19bf8 | H1, thay bằng free_norm | 150 | 0.627 [-0.628; 1.882] |
| EpaDB | 7c19bf8 | H2, thay bằng free_norm | 150 | 1.130 [-0.325; 2.586] |
| EpaDB | 7c19bf8 | H1, lỗi deletion | 9 | -2.636 [-8.262; 2.990] |
| EpaDB | 7c19bf8 | H2, lỗi deletion | 9 | 0.644 [-2.634; 3.921] |
| EpaDB | 7c19bf8 | H1, lỗi substitution | 141 | 0.073 [-0.791; 0.936] |
| EpaDB | 7c19bf8 | H2, lỗi substitution | 141 | 1.374 [-0.124; 2.872] |
| EpaDB | 7c19bf8 | H1, chỉ câu chưa từng dùng | 41 | 1.523 [-1.528; 4.574] |
| EpaDB | 7c19bf8 | H2, chỉ câu chưa từng dùng | 41 | 2.035 [0.737; 3.333] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1 | 60 | 1.523 [-0.725; 3.771] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2 | 60 | 1.102 [-1.155; 3.359] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Khoảng cách trên câu gốc | 60 | 7.763 [6.614; 8.912] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Mất khi bỏ target | 60 | 4.026 [0.922; 7.130] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Mất khi bỏ near | 60 | 1.653 [0.421; 2.886] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Mất khi bỏ far | 60 | 0.654 [0.028; 1.280] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Mất khi bỏ silence | 60 | 0.002 [-0.295; 0.298] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Mất khi bỏ near+far | 60 | 2.924 [1.844; 4.005] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Shapley target | 60 | 3.299 [0.967; 5.632] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Shapley near | 60 | 1.205 [0.571; 1.838] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Shapley far | 60 | 0.785 [0.526; 1.043] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Shapley silence | 60 | -0.052 [-0.251; 0.147] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ target_only | 60 | 4.557 [3.766; 5.348] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ context_only | 60 | 3.737 [1.388; 6.086] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ target_near | 60 | 7.055 [5.548; 8.562] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ target_far | 60 | 6.098 [4.423; 7.772] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ target_silence | 60 | 4.839 [4.454; 5.223] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ nothing | 60 | 2.526 [1.325; 3.727] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | Chỉ giữ all | 60 | 7.763 [6.614; 8.912] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng donor0 | 60 | 1.472 [-1.633; 4.577] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng donor0 | 60 | 1.009 [-1.243; 3.260] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng donor1 | 60 | 1.272 [-0.259; 2.804] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng donor1 | 60 | 0.949 [-1.309; 3.206] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng donor2 | 60 | 1.825 [-1.275; 4.926] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng donor2 | 60 | 1.348 [-1.099; 3.795] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng zero | 60 | 0.873 [-3.411; 5.158] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng zero | 60 | 0.310 [-3.083; 3.703] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng pink | 60 | 0.729 [-1.247; 2.706] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng pink | 60 | 0.601 [-1.731; 2.934] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, thay bằng free_norm | 60 | 1.777 [-2.780; 6.334] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, thay bằng free_norm | 60 | 0.813 [-1.006; 2.633] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, lỗi deletion | 20 | 1.565 [-0.613; 3.744] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, lỗi deletion | 20 | 1.746 [-2.085; 5.577] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, lỗi substitution | 40 | 1.679 [-0.899; 4.257] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, lỗi substitution | 40 | 0.784 [-1.530; 3.098] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H1, chỉ câu chưa từng dùng | 60 | 1.523 [-0.725; 3.771] |
| L2-ARCTIC (Vietnamese) | DirectMDHead | H2, chỉ câu chưa từng dùng | 60 | 1.102 [-1.155; 3.359] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1 | 60 | 0.615 [-0.670; 1.899] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2 | 60 | 0.716 [-0.417; 1.849] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Khoảng cách trên câu gốc | 60 | 7.577 [5.888; 9.266] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Mất khi bỏ target | 60 | 4.151 [2.486; 5.817] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Mất khi bỏ near | 60 | 1.597 [-0.306; 3.500] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Mất khi bỏ far | 60 | 1.185 [0.270; 2.099] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Mất khi bỏ silence | 60 | 0.052 [-0.328; 0.431] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Mất khi bỏ near+far | 60 | 3.435 [2.856; 4.015] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Shapley target | 60 | 4.191 [2.683; 5.700] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Shapley near | 60 | 2.064 [1.115; 3.013] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Shapley far | 60 | 1.071 [0.412; 1.730] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Shapley silence | 60 | 0.217 [0.058; 0.376] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ target_only | 60 | 3.973 [2.345; 5.601] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ context_only | 60 | 3.426 [2.675; 4.177] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ target_near | 60 | 6.179 [5.024; 7.334] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ target_far | 60 | 6.096 [3.519; 8.672] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ target_silence | 60 | 4.142 [3.017; 5.267] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ nothing | 60 | 0.034 [-0.563; 0.631] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | Chỉ giữ all | 60 | 7.577 [5.888; 9.266] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng donor0 | 60 | 0.877 [-1.182; 2.936] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng donor0 | 60 | 0.537 [-0.371; 1.444] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng donor1 | 60 | 0.556 [-0.019; 1.132] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng donor1 | 60 | 1.197 [0.171; 2.223] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng donor2 | 60 | 0.411 [-1.005; 1.827] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng donor2 | 60 | 0.414 [-1.497; 2.325] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng zero | 60 | 0.683 [-1.962; 3.328] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng zero | 60 | 0.954 [-0.897; 2.806] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng pink | 60 | 0.830 [-0.716; 2.376] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng pink | 60 | 0.456 [-0.592; 1.503] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, thay bằng free_norm | 60 | 0.877 [-1.001; 2.756] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, thay bằng free_norm | 60 | 0.724 [0.165; 1.283] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, lỗi deletion | 20 | -1.175 [-2.677; 0.326] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, lỗi deletion | 20 | 0.813 [0.135; 1.491] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, lỗi substitution | 40 | 1.476 [-0.669; 3.621] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, lỗi substitution | 40 | 0.748 [-0.731; 2.227] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H1, chỉ câu chưa từng dùng | 60 | 0.615 [-0.670; 1.899] |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | H2, chỉ câu chưa từng dùng | 60 | 0.716 [-0.417; 1.849] |


## Từng loại âm

Mất mát = điểm gốc trừ điểm sau khi bỏ; điểm cao = nghi sai.

| Bộ | Hệ | Âm | Bỏ | Mất mát | abs(Shapley) | Quyết định đổi (%) |
| --- | --- | --- | --- | --- | --- | --- |
| EpaDB | DirectMDHead | mispronounced | target | -0.485 [-0.919; -0.052] | 1.973 [1.719; 2.227] | 24.4 |
| EpaDB | DirectMDHead | mispronounced | near | 0.114 [-0.125; 0.353] | 1.073 [0.951; 1.195] | 12.0 |
| EpaDB | DirectMDHead | mispronounced | far | 0.108 [-0.427; 0.643] | 1.217 [1.021; 1.413] | 17.1 |
| EpaDB | DirectMDHead | mispronounced | silence | 0.175 [0.044; 0.306] | 0.456 [0.358; 0.553] | 5.6 |
| EpaDB | DirectMDHead | correct | target | -3.840 [-4.624; -3.057] | 2.633 [2.085; 3.181] | 29.3 |
| EpaDB | DirectMDHead | correct | near | -1.172 [-1.479; -0.864] | 1.199 [1.066; 1.332] | 4.0 |
| EpaDB | DirectMDHead | correct | far | -1.419 [-1.761; -1.078] | 0.900 [0.759; 1.041] | 8.4 |
| EpaDB | DirectMDHead | correct | silence | -0.073 [-0.143; -0.002] | 0.379 [0.303; 0.455] | 1.3 |
| EpaDB | 7c19bf8 | mispronounced | target | -1.887 [-2.812; -0.961] | 2.163 [1.735; 2.591] | 32.9 |
| EpaDB | 7c19bf8 | mispronounced | near | -0.659 [-1.053; -0.264] | 1.257 [1.007; 1.507] | 18.2 |
| EpaDB | 7c19bf8 | mispronounced | far | -0.967 [-1.363; -0.571] | 1.079 [0.783; 1.375] | 18.7 |
| EpaDB | 7c19bf8 | mispronounced | silence | -0.081 [-0.181; 0.020] | 0.414 [0.304; 0.524] | 2.9 |
| EpaDB | 7c19bf8 | correct | target | -5.102 [-5.989; -4.215] | 4.951 [4.285; 5.616] | 21.1 |
| EpaDB | 7c19bf8 | correct | near | -1.998 [-2.580; -1.416] | 2.358 [2.005; 2.711] | 9.3 |
| EpaDB | 7c19bf8 | correct | far | -1.261 [-1.636; -0.886] | 1.185 [0.974; 1.397] | 11.1 |
| EpaDB | 7c19bf8 | correct | silence | -0.093 [-0.217; 0.031] | 0.388 [0.284; 0.492] | 1.3 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | mispronounced | target | 0.609 [-1.783; 3.001] | 1.897 [1.242; 2.552] | 20.6 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | mispronounced | near | 0.779 [-0.038; 1.596] | 1.418 [0.730; 2.105] | 16.1 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | mispronounced | far | 0.157 [-1.454; 1.768] | 1.061 [0.930; 1.192] | 21.7 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | mispronounced | silence | -0.055 [-0.284; 0.174] | 0.358 [0.052; 0.664] | 5.6 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | correct | target | -3.417 [-5.091; -1.743] | 3.776 [3.300; 4.253] | 17.2 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | correct | near | -0.874 [-2.193; 0.444] | 1.582 [0.955; 2.210] | 5.0 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | correct | far | -0.497 [-1.644; 0.650] | 1.102 [0.682; 1.523] | 4.4 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | correct | silence | -0.057 [-0.288; 0.175] | 0.214 [0.075; 0.353] | 1.1 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | mispronounced | target | -0.274 [-0.876; 0.327] | 2.144 [1.841; 2.447] | 32.2 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | mispronounced | near | -0.818 [-2.146; 0.509] | 1.362 [1.178; 1.545] | 18.9 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | mispronounced | far | -0.326 [-1.020; 0.369] | 1.026 [0.397; 1.654] | 19.4 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | mispronounced | silence | 0.003 [-0.102; 0.108] | 0.291 [0.201; 0.381] | 7.2 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | correct | target | -4.426 [-5.848; -3.003] | 4.229 [3.312; 5.147] | 17.2 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | correct | near | -2.415 [-3.505; -1.326] | 2.746 [2.051; 3.442] | 10.6 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | correct | far | -1.510 [-1.915; -1.106] | 1.476 [0.959; 1.993] | 3.9 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | correct | silence | -0.048 [-0.358; 0.261] | 0.335 [0.140; 0.529] | 1.7 |

