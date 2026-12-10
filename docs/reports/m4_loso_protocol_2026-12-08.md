# Giao thức hiệu chuẩn và đánh giá M4: 4-fold LOSO

> Ngày chạy: 2026-12-08. Đây là kết quả nghiên cứu trên L2-ARCTIC (bốn speaker tiếng Việt), không phải kiểm định sản phẩm trên người học ASA. Báo cáo chỉ chứa số liệu tổng hợp và provenance; input thật, checkpoint, posterior, cache và dự đoán từng câu được giữ ngoài Git.

> Số liệu trong báo cáo này đã được thay bằng [lần chạy lại ngày 10/12](m3_m4_loso_rerun_2026-12-10.md), sau commit `8a61050` và `9baf915`. Giao thức và dữ liệu bên dưới vẫn áp dụng.

## Tóm tắt

- Đã chạy **12 lượt** (4 speaker giữ lại × 3 seed) và **120/120** evaluation (5 phương pháp × 2 operating point); mọi trạng thái đều `ok`.
- Dùng 466 utterance đủ điều kiện từ 600 câu gốc; loại 134 utterance chứa nhãn `*`/`err` không xác định (159 `*`, 3 `err`).
- Nhãn gold trên 15.484 M2 target phones: 11.793 correct, 2.488 substitution, 1.203 deletion; có 123 insertion operations không đưa vào phone-level detection.
- `auto` OP1: selective F1 0.7701 ± 0.0463 (n=12); forced error F1 0.6841 ± 0.0362 (n=12); coverage 0.7959 ± 0.0443 (n=12); PR-AUC 0.7032 ± 0.0313 (n=12); ROC-AUC 0.8780 ± 0.0140 (n=12); AURC 0.0829 ± 0.0048 (n=12).
- `auto` OP2: selective F1 0.7684 ± 0.0366 (n=12); forced error F1 0.6666 ± 0.0505 (n=12); coverage 0.7852 ± 0.0469 (n=12); FRR 0.0816 ± 0.0266 (n=12).
- OP2 tối đa recall với **dev FRR ≤ 5%** để giảm báo oan. FRR test của `auto` là 8,16% ± 2,66%; ràng buộc dev không bảo đảm giới hạn trên test.
- `auto` chọn global threshold 11/12 lượt ở OP1 và phone-specific 1/12; ở OP2 chọn isotonic 9/12, phone-specific 2/12, global 1/12. Calibration metrics của OP2 `auto` có n=9 vì các lượt threshold không có xác suất hiệu chuẩn.

## Nguồn dữ liệu và chuẩn hóa nhãn

1. Mỗi hàng trong manifest phone perceived của M3 được đối chiếu với audio nguồn, archive, TextGrid thủ công tier `/annotation` và chuỗi phone parser tạo ra; không dùng forced-alignment tier làm perceived labels. Manifest kiểm chứng SHA-256: `d1c3277add9e4f188d4adc59c8cf963cd124e8d8035eef60c6abde8db2c8d6a3`.
2. M2 canonical target sequence được đọc từ 466 M2 JSON. Perceived sequence từ annotation thủ công được căn bằng `asa_m4.diagnosis.sequence_aligner.align_sequences`; chi phí minimum-edit mặc định, tie order diagonal → deletion → insertion, tắt temporal tie-break khi chuyển nhãn. Không đọc `realized_phone` từ M2.
3. Match → `correct`, substitution → `substitution`, target-only → `deletion`; decoded-only insertion không ánh xạ sang target phone và không vào Detection. Nhãn được định nghĩa theo M2 target sequence và perceived phones đã kiểm tra. G2P canonical của M2 có thể khác canonical tag trong TextGrid, do đó đây không phải phép đo đồng nhất với nhãn correctness thủ công gốc.
4. Số loại trừ M3/M4 được giữ trong mẫu số và báo theo nguyên nhân. Có **24/15.484 (0,155%)** target phones bị loại vì `min_usable_frames`; không có target phone nào bị loại do `insufficient_alignment_quality` trong tập chạy này. Theo speaker: HQTV 7/3794, PNV 3/4134, THV 6/3664, TLV 8/3892.

## M3 và nguồn provenance

- Model: `facebook/wav2vec2-xls-r-300m`, revision `1a640f32ac3e39899438a2931f9924c02f080a54`, hidden state Layer 18, head CMU-39 + CTC blank ID 0.
- Checkpoint từng fold/seed phải khớp SHA trong registry, metadata sidecar (`fold_id`, `seed`, speaker giữ lại, layer, revision, `complete/status`) và model provenance của từng output M3. Checkpoint được dùng đúng cặp held-out speaker × seed; không dùng checkpoint của fold khác.
- SHA-256 manifest phone perceived đã xác minh: `d1c3277add9e4f188d4adc59c8cf963cd124e8d8035eef60c6abde8db2c8d6a3`; Layer 18 feature-cache report: `0fa2385f0cf959bf7880ee4e08361f5550c2a8bfede86cd2e80f19491310297b`.
- Reproduction audit M3: checkpoint posterior export khớp archived per-run M3 PER với sai số tuyệt đối tối đa 0; mean PER **26,8172% ± 1,2033%**, micro PER **26,7819%**, 43.212 phone references qua 12 runs. Xem [báo cáo M3](m3_diagnosis_2026-12-08.md).
- Phone map được nạp từ M2 `phone_to_id.json`, qua `configs/real_m2.yaml` (`require_verified: true`); file SHA-256: `19604890ef0f3c21cb3ee27cbcf3b016c2e4ad503389ea2a7541cfd88ed87ff9`. Không dùng bundled mapping không xác minh.

### SHA-256 của 12 checkpoint Layer 18

| Held-out speaker | Seed | Checkpoint SHA-256 |
|---|---:|---|
| HQTV | 42 | `66ccdf09e3659c81a5a58b761d38bd03aa99d6e63e97982bc1f8845c5cfe2491` |
| HQTV | 52 | `11867c4cec388f846ecf91c13f976cc6e7f170aa73beecb0b01ee2942bfad777` |
| HQTV | 62 | `2dc10f03207d7914dbe4c5390c548dbeb334e055e7baca4611137c312492a884` |
| PNV | 42 | `6d761bdcf46284f43b64b1dcd817a6b5064ac08023bc6f61fa48cac9a1df66d4` |
| PNV | 52 | `c5255367d02c295f6160d25cd98bf53edfd6745f038d04c3233a31be92b6f282` |
| PNV | 62 | `8edf4dc453be6777292b20f9080092932c2b00f6258cba6cb11fdf7cf661bb57` |
| THV | 42 | `68b44c33b069cea40958f54501d4d4c40e704df8cb89070f85c870ced399d715` |
| THV | 52 | `9e8165cf285172b6186969116ef0311b235eb596c9f25efaad5af4f3c7da2df6` |
| THV | 62 | `1d277211f7965ba23e7f0c96c7f712737717c8ae4c4846157cc08d72f00eb461` |
| TLV | 42 | `0f4fe41312287ab8a4185cf65b50c1bb8175ff5b35d490a1b68a44a85d528acb` |
| TLV | 52 | `207dbe43a2934fc0a9951184161f618537bf9c3a4afd9eeb0d4db5bd53b44d19` |
| TLV | 62 | `2462357fe80a5e57cd89380288c6408c215ca92df108ea901ca677644a8cd8f5` |

### Input/output fingerprints

| Artifact | SHA-256 |
|---|---|
| M4 input manifest | `e33fb4daf0b45229178934bf3c92ae1e93c5adef00e89ea98d118c8cb93d0b47` |
| Gold CSV | `7b29dfa77a280ffbe549939b77fbda61f1d9faa6f3bc54ca66dc1158d5735932` |
| Verified phone annotation manifest | `d1c3277add9e4f188d4adc59c8cf963cd124e8d8035eef60c6abde8db2c8d6a3` |
| Layer 18 cache report | `0fa2385f0cf959bf7880ee4e08361f5550c2a8bfede86cd2e80f19491310297b` |
| M2 phone map | `19604890ef0f3c21cb3ee27cbcf3b016c2e4ad503389ea2a7541cfd88ed87ff9` |

## Giao thức zero-leakage

- Outer folds lần lượt giữ HQTV, PNV, THV, TLV làm test. Với mỗi fold và seed 42/52/62, dùng checkpoint tương ứng; các score của ba speaker còn lại là development data.
- Fit calibration theo nested 3-fold leave-one-dev-speaker-out. Calibration method và uncertain band được chọn/tune chỉ bằng out-of-fold predictions của ba speaker dev. `assert_speaker_disjoint` kiểm tra dev/test; artifact lưu dev speaker IDs và runner từ chối overlap.
- So sánh `global_threshold`, `phone_specific_threshold`, `platt`, `isotonic`, `auto`. Phone-specific threshold chỉ tạo cho phone đạt ngưỡng cỡ mẫu dev; phone thiếu dữ liệu rơi về global. OP1 tối đa error F1; OP2 tối đa error recall với dev FRR ≤ 5%.
- Positive class là substitution hoặc deletion. Selective metrics giữ `uncertain`; coverage = quyết định dứt khoát / gold phones, conflict được giữ là uncertain. Forced evaluation ánh xạ `uncertain`, `not_evaluated`, và `missing_prediction` sang “không gắn cờ/correct” theo quy tắc cố định.
- Theo quy ước metric M4, FAR = FN/(TP+FN), lỗi phát âm bị bỏ sót; FRR = FP/(FP+TN), phone đúng bị báo lỗi. Đề bài gọi nhầm FRR là FAR ở điều kiện OP2; runner áp dụng ràng buộc trên FRR để phù hợp mục tiêu giảm false accusation.
- PR-AUC/ROC-AUC tính theo `-log_margin` không ngưỡng; AURC là diện tích risk–coverage. ECE dùng 10 bins đều; Brier/NLL/ECE chỉ tính khi có xác suất Platt/isotonic. SD là population SD (`ddof=0`).

## Kết quả calibration và artifact demo

- Platt: OP1 ECE 0.0633 ± 0.0100 (n=12), Brier 0.1161 ± 0.0079 (n=12), NLL 0.4092 ± 0.0285 (n=12); OP2 dùng cùng xác suất nên cùng chất lượng calibration.
- Isotonic: OP1 ECE 0.0856 ± 0.0086 (n=12), Brier 0.1241 ± 0.0060 (n=12), NLL 0.5814 ± 0.1839 (n=12); OP2 dùng cùng xác suất.
- Artifact đại diện đã tạo tại `local-models/m4_loso_demo_calibration.json` (bị `.gitignore` loại khỏi commit), chọn HQTV/seed 42/OP2/auto; resolved method là `phone_specific_threshold`, objective `recall_at_frr`, dev speakers `PNV, THV, TLV`; checkpoint SHA `66ccdf09e3659c81a5a58b761d38bd03aa99d6e63e97982bc1f8845c5cfe2491`.
- Điều kiện chấp nhận cho demo nghiên cứu: phone map đầy đủ đã nạp; checkpoint/layer/revision/hash khớp registry; đủ ba dev speakers; dev/test disjoint; nested CV fit thành công; evaluation hoàn tất. Artifact SHA-256: `a38fc6431843ec35a73191edfbf1886b689950139ecca4fa50a3cab5a23e6ed9`.
- Phạm vi artifact chỉ là HQTV fold/seed 42 và inventory/M3 provenance được ghi. Nó không được xác nhận cho speaker khác, seed/checkpoint khác, nhóm L1 khác hoặc học viên ASA; cần fit/đánh giá lại trước mọi suy rộng. OP2 cũng không đảm bảo FRR ≤ 5% trên test.

## Lệnh chạy lại

Cài M4 theo `modules/m4/pyproject.toml`, chuẩn bị các M2 JSON, M3 JSON+NPZ và checkpoint của đúng 12 fold/seed, rồi lập input manifest schema 1.0. Mỗi run gồm `fold_speaker`, `seed`, `checkpoint`, `checkpoint_sha256`, `samples[]`; mỗi sample cần `sample_id`, `speaker_id`, `m2_json`, `m3_json`, `m3_scores`. Manifest `dataset` phải ghi 466 eligible/134 excluded, breakdown speaker/event, Layer 18 và revision. Runner kiểm tra chính xác các giá trị đó, hash checkpoint, metadata và sample IDs.

```powershell
asa-m4 evaluate-loso `
  --config modules/m4/configs/real_m2.yaml `
  --phone-to-id <M2>/configs/phone_to_id.json `
  --manifest <local-inputs>/manifest.json `
  --gold <local-inputs>/gold.csv `
  --output-dir <local-output>/m4_loso `
  --demo-artifact-speaker HQTV --demo-artifact-seed 42 --demo-artifact-op OP2 `
  --demo-artifact-output local-models/m4_loso_demo_calibration.json
```

Synthetic end-to-end mode: `asa-m4 evaluate-loso --smoke-test --output-dir <temp-dir>`. It exercises runner/report generation only and is not experimental evidence.

## Giới hạn

- Chỉ có bốn speaker test độc lập; mean ± SD mô tả các run này, không phải khoảng tin cậy đại diện người học.
- 22,3% câu (134/600) bị loại vì nhãn không chắc chắn (159 `*`, 3 `err`); các câu này có thể là phần khó nhất, nên số liệu trên tập còn lại có thể lạc quan.
- Nhãn transfer phụ thuộc M2 G2P và minimum-edit sequence alignment; cần adjudication nếu canonical khác nhau đáng kể.
- Không có insertion gold nên chỉ báo candidate/timestamp, không có insertion precision/recall.
- Không kiểm định trên người học ASA hoặc nhiều L1, thiết bị, mức năng lực và điều kiện thu âm; xem thêm [giới hạn M4](../../modules/m4/docs/limitations.md).
- Nguyên liệu riêng tư/nặng không commit: audio, TextGrid, archive, M2/M3 per-sample JSON/NPZ, feature cache, checkpoints, input/gold manifests và raw `evaluation.json`.

## Bảng tổng hợp đầu ra của runner

# ASA M4: kết quả đánh giá 4-fold LOSO

- Loại dữ liệu: real_l2_arctic_evaluation
- Số lượt: 12 (4 folds × 3 seeds)
- Sample hợp lệ: 466
- Số kết quả method × operating point: 120
- Mean ± SD dùng SD quần thể (`ddof=0`); giá trị không tính được giữ `null`.

## Tổng hợp theo phương pháp

| OP | Method | Coverage | Selective P | Selective R | Selective F1 | Selective macro F1 | Forced P | Forced R | Forced F1 | Forced macro F1 | PR-AUC | ROC-AUC | AURC | FAR | FRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OP1 | auto | 0.7959 ± 0.0443 | 0.7049 ± 0.0545 | 0.8508 ± 0.0475 | 0.7701 ± 0.0463 | 0.8453 ± 0.0253 | 0.7049 ± 0.0545 | 0.6678 ± 0.0450 | 0.6841 ± 0.0362 | 0.7945 ± 0.0176 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.0829 ± 0.0048 | 0.3322 ± 0.0450 | 0.0869 ± 0.0120 |
| OP1 | global_threshold | 0.7970 ± 0.0448 | 0.7023 ± 0.0596 | 0.8513 ± 0.0470 | 0.7685 ± 0.0491 | 0.8439 ± 0.0278 | 0.7023 ± 0.0596 | 0.6719 ± 0.0439 | 0.6845 ± 0.0355 | 0.7944 ± 0.0177 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.0847 ± 0.0060 | 0.3281 ± 0.0439 | 0.0887 ± 0.0142 |
| OP1 | isotonic | 0.7023 ± 0.1536 | 0.7192 ± 0.0516 | 0.8711 ± 0.0649 | 0.7858 ± 0.0415 | 0.8521 ± 0.0205 | 0.7192 ± 0.0516 | 0.6445 ± 0.0676 | 0.6764 ± 0.0404 | 0.7911 ± 0.0206 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.1333 ± 0.0231 | 0.3555 ± 0.0676 | 0.0787 ± 0.0153 |
| OP1 | phone_specific_threshold | 0.7960 ± 0.0408 | 0.7175 ± 0.0572 | 0.8528 ± 0.0429 | 0.7782 ± 0.0456 | 0.8517 ± 0.0251 | 0.7175 ± 0.0572 | 0.6635 ± 0.0425 | 0.6876 ± 0.0357 | 0.7975 ± 0.0173 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.0751 ± 0.0051 | 0.3365 ± 0.0425 | 0.0811 ± 0.0118 |
| OP1 | platt | 0.7989 ± 0.0420 | 0.6920 ± 0.0572 | 0.8568 ± 0.0479 | 0.7645 ± 0.0477 | 0.8397 ± 0.0261 | 0.6920 ± 0.0572 | 0.6878 ± 0.0430 | 0.6880 ± 0.0374 | 0.7956 ± 0.0186 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.1476 ± 0.0152 | 0.3122 ± 0.0430 | 0.0951 ± 0.0122 |
| OP2 | auto | 0.7852 ± 0.0469 | 0.7160 ± 0.0489 | 0.8368 ± 0.0771 | 0.7684 ± 0.0366 | 0.8451 ± 0.0169 | 0.7160 ± 0.0489 | 0.6361 ± 0.1011 | 0.6666 ± 0.0505 | 0.7851 ± 0.0241 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.1103 ± 0.0545 | 0.3639 ± 0.1011 | 0.0816 ± 0.0266 |
| OP2 | global_threshold | 0.7974 ± 0.0432 | 0.7049 ± 0.0516 | 0.8468 ± 0.0523 | 0.7684 ± 0.0453 | 0.8445 ± 0.0238 | 0.7049 ± 0.0516 | 0.6640 ± 0.0436 | 0.6823 ± 0.0356 | 0.7935 ± 0.0176 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.0831 ± 0.0055 | 0.3360 ± 0.0436 | 0.0863 ± 0.0097 |
| OP2 | isotonic | 0.7954 ± 0.0500 | 0.7228 ± 0.0584 | 0.8314 ± 0.0752 | 0.7696 ± 0.0384 | 0.8467 ± 0.0203 | 0.7228 ± 0.0584 | 0.6324 ± 0.1090 | 0.6654 ± 0.0523 | 0.7848 ± 0.0249 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.1129 ± 0.0587 | 0.3676 ± 0.1090 | 0.0794 ± 0.0298 |
| OP2 | phone_specific_threshold | 0.7695 ± 0.0375 | 0.7315 ± 0.0325 | 0.8104 ± 0.0508 | 0.7681 ± 0.0336 | 0.8505 ± 0.0163 | 0.7315 ± 0.0325 | 0.5607 ± 0.0483 | 0.6335 ± 0.0339 | 0.7678 ± 0.0175 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.0753 ± 0.0104 | 0.4393 ± 0.0483 | 0.0642 ± 0.0080 |
| OP2 | platt | 0.8024 ± 0.0403 | 0.6962 ± 0.0507 | 0.8512 ± 0.0532 | 0.7648 ± 0.0439 | 0.8407 ± 0.0223 | 0.6962 ± 0.0507 | 0.6815 ± 0.0447 | 0.6874 ± 0.0370 | 0.7957 ± 0.0180 | 0.7032 ± 0.0313 | 0.8780 ± 0.0140 | 0.1446 ± 0.0127 | 0.3185 ± 0.0447 | 0.0923 ± 0.0095 |

## Chất lượng calibration

ECE dùng 10 equal-width bins. `—` nghĩa là phương pháp không xuất xác suất lỗi đã hiệu chuẩn.

| OP | Method | ECE | Brier | NLL |
|---|---|---:|---:|---:|
| OP1 | auto | — | — | — |
| OP1 | global_threshold | — | — | — |
| OP1 | isotonic | 0.0856 ± 0.0086 | 0.1241 ± 0.0060 | 0.5814 ± 0.1839 |
| OP1 | phone_specific_threshold | — | — | — |
| OP1 | platt | 0.0633 ± 0.0100 | 0.1161 ± 0.0079 | 0.4092 ± 0.0285 |
| OP2 | auto | 0.0866 ± 0.0085 | 0.1234 ± 0.0065 | 0.5502 ± 0.1445 |
| OP2 | global_threshold | — | — | — |
| OP2 | isotonic | 0.0856 ± 0.0086 | 0.1241 ± 0.0060 | 0.5814 ± 0.1839 |
| OP2 | phone_specific_threshold | — | — | — |
| OP2 | platt | 0.0633 ± 0.0100 | 0.1161 ± 0.0079 | 0.4092 ± 0.0285 |

## Chẩn đoán, căn chỉnh và insertion

| OP | Method | Substitution F1 | Deletion F1 | Conflict rate | Acoustic-only diagnosis rate | Alignment exclusion | Insertion candidates | With timestamp | Without timestamp | Timestamp fraction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OP1 | auto | 0.5530 ± 0.0253 | 0.4867 ± 0.0362 | 0.0412 ± 0.0083 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP1 | global_threshold | 0.5530 ± 0.0253 | 0.4874 ± 0.0351 | 0.0403 ± 0.0090 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP1 | isotonic | 0.5491 ± 0.0306 | 0.4788 ± 0.0344 | 0.0332 ± 0.0118 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP1 | phone_specific_threshold | 0.5537 ± 0.0235 | 0.4882 ± 0.0387 | 0.0451 ± 0.0112 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP1 | platt | 0.5545 ± 0.0254 | 0.4898 ± 0.0363 | 0.0400 ± 0.0088 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP2 | auto | 0.5355 ± 0.0382 | 0.4731 ± 0.0449 | 0.0478 ± 0.0209 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP2 | global_threshold | 0.5519 ± 0.0273 | 0.4854 ± 0.0362 | 0.0404 ± 0.0089 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP2 | isotonic | 0.5372 ± 0.0355 | 0.4707 ± 0.0447 | 0.0419 ± 0.0095 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP2 | phone_specific_threshold | 0.5125 ± 0.0311 | 0.4478 ± 0.0435 | 0.0727 ± 0.0158 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| OP2 | platt | 0.5538 ± 0.0258 | 0.4901 ± 0.0339 | 0.0408 ± 0.0092 | 0.0000 ± 0.0000 | 0.0016 ± 0.0005 | 160.8333 ± 35.0995 | 160.8333 ± 35.0995 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |

Insertion precision/recall are null unless a separately adjudicated insertion gold set is supplied. Counts above are candidate-level and do not enter phone detection metrics.

## Ngưỡng phone-specific và fallback global

| OP | Requested method | Phone models | Test phones using global fallback | Fallback rate |
|---|---|---:|---:|---:|
| OP1 | auto | 3.0833 ± 10.2263 (n=12) | 11.0000 ± 0.0000 (n=1) | 0.0027 ± 0.0000 (n=1) |
| OP1 | phone_specific_threshold | 36.5000 ± 0.8660 (n=12) | 51.5000 ± 69.5719 (n=12) | 0.0135 ± 0.0184 (n=12) |
| OP2 | auto | 6.0000 ± 13.4226 (n=12) | 92.0000 ± 80.0000 (n=2) | 0.0243 ± 0.0210 (n=2) |
| OP2 | phone_specific_threshold | 36.5000 ± 0.8660 (n=12) | 51.5000 ± 69.5719 (n=12) | 0.0135 ± 0.0184 (n=12) |

## Theo speaker giữ lại (auto, mean ± SD qua ba seed)

| Held-out speaker | OP | Coverage | Selective F1 | Forced F1 | PR-AUC | AURC | FRR | Substitution F1 | Deletion F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HQTV | OP1 | 0.8223 ± 0.0049 | 0.7994 ± 0.0030 | 0.7315 ± 0.0049 | 0.7346 ± 0.0054 | 0.0846 ± 0.0013 | 0.0990 ± 0.0055 | 0.5876 ± 0.0117 | 0.5334 ± 0.0108 |
| HQTV | OP2 | 0.7942 ± 0.0102 | 0.8004 ± 0.0133 | 0.6995 ± 0.0354 | 0.7346 ± 0.0054 | 0.0948 ± 0.0384 | 0.0838 ± 0.0140 | 0.5497 ± 0.0575 | 0.5170 ± 0.0265 |
| PNV | OP1 | 0.8162 ± 0.0121 | 0.6979 ± 0.0150 | 0.6351 ± 0.0129 | 0.6581 ± 0.0185 | 0.0843 ± 0.0074 | 0.0942 ± 0.0103 | 0.5555 ± 0.0107 | 0.4477 ± 0.0136 |
| PNV | OP2 | 0.8389 ± 0.0166 | 0.7102 ± 0.0105 | 0.6138 ± 0.0319 | 0.6581 ± 0.0185 | 0.0919 ± 0.0619 | 0.0662 ± 0.0240 | 0.5391 ± 0.0191 | 0.4320 ± 0.0342 |
| THV | OP1 | 0.8248 ± 0.0052 | 0.7674 ± 0.0094 | 0.6772 ± 0.0120 | 0.7017 ± 0.0103 | 0.0797 ± 0.0018 | 0.0805 ± 0.0034 | 0.5231 ± 0.0102 | 0.5017 ± 0.0059 |
| THV | OP2 | 0.7652 ± 0.0557 | 0.7722 ± 0.0083 | 0.6381 ± 0.0266 | 0.7017 ± 0.0103 | 0.1014 ± 0.0478 | 0.0666 ± 0.0226 | 0.5014 ± 0.0230 | 0.4549 ± 0.0303 |
| TLV | OP1 | 0.7204 ± 0.0032 | 0.8156 ± 0.0101 | 0.6925 ± 0.0118 | 0.7183 ± 0.0140 | 0.0831 ± 0.0042 | 0.0739 ± 0.0044 | 0.5458 ± 0.0069 | 0.4638 ± 0.0216 |
| TLV | OP2 | 0.7425 ± 0.0109 | 0.7908 ± 0.0074 | 0.7149 ± 0.0136 | 0.7183 ± 0.0140 | 0.1534 ± 0.0422 | 0.1099 ± 0.0165 | 0.5519 ± 0.0013 | 0.4887 ± 0.0328 |

## Năm nhóm phone báo lỗi oan nhiều nhất (auto, gộp các fold và seed)

| OP | Rank | Target phone | False reports | Gold-correct phones | False-report rate |
|---|---:|---|---:|---:|---:|
| OP1 | 1 | JH | 43 | 87 | 0.4943 |
| OP1 | 2 | DH | 187 | 426 | 0.4390 |
| OP1 | 3 | UH | 73 | 222 | 0.3288 |
| OP1 | 4 | AA | 124 | 387 | 0.3204 |
| OP1 | 5 | Z | 206 | 711 | 0.2897 |
| OP2 | 1 | JH | 42 | 87 | 0.4828 |
| OP2 | 2 | DH | 158 | 426 | 0.3709 |
| OP2 | 3 | AA | 125 | 387 | 0.3230 |
| OP2 | 4 | UH | 58 | 222 | 0.2613 |
| OP2 | 5 | Z | 162 | 711 | 0.2278 |

## Ma trận nhầm lẫn chẩn đoán (auto, gộp 12 lượt)

`uncertain` và `not_evaluated` là các cột riêng; insertion không nằm trong ma trận phone target.

| OP | Gold | Correct | Substitution | Deletion | Uncertain | Not evaluated | Missing |
|---|---|---:|---:|---:|---:|---:|---:|
| OP1 | correct | 25186 | 2343 | 742 | 7087 | 21 | 0 |
| OP1 | substitution | 1059 | 4055 | 866 | 1466 | 18 | 0 |
| OP1 | deletion | 223 | 787 | 1698 | 868 | 33 | 0 |
| OP2 | correct | 25275 | 2182 | 695 | 7206 | 21 | 0 |
| OP2 | substitution | 1058 | 3831 | 846 | 1711 | 18 | 0 |
| OP2 | deletion | 235 | 772 | 1631 | 938 | 33 | 0 |

## Tệp đầu ra

- `evaluation.json`: chi tiết theo fold, seed, method, confusion matrix và metric.
- `per_run_metrics.csv`: 12 lượt × method × operating point, gồm AURC, chẩn đoán, insertion và loại trừ.
- `per_speaker_summary.csv`: mean ± SD qua ba seed cho từng speaker giữ lại và method.
- `diagnosis_confusion_matrix.csv`: phone-level confusion rows by held-out speaker and aggregated.
- `top_false_report_groups.csv`: năm nhóm phone có false-report rate cao nhất cho từng method/OP.
- `reliability_diagram.csv`: bins reliability của Platt/isotonic; ECE dùng 10 bins đều.
