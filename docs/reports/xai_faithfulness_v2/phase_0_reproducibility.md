# Phase 0: khả năng tái lập

**Kết luận.** Trên máy này, kết quả v1 tái lập được từ cache, và phép kiểm mẫu trên CPU cho lại đúng các quyết định. Một clone sạch thì **không** chạy lại được, vì dữ liệu và trọng số không nằm trong git. **Chưa** chạy lại toàn bộ audit trên GPU.

Số trong file này lấy từ `results/xai_faithfulness_v2/phase_0/*.json` và `phase_0_manifest.json`.

## 1. Trạng thái

| Hạng mục | Trạng thái | Căn cứ |
|---|---|---|
| Checkpoint và operating point khớp SHA256 đã công bố | VERIFIED, 20/20 | manifest, `checkpoints` |
| Fingerprint cache khớp code đã commit, head và nền thay thế | VERIFIED | `aggregate_check.json`, `cache` |
| Tính lại summary và CSV từ cache | VERIFIED | mục 3 |
| Số trong báo cáo khớp JSON | VERIFIED, 293/293 | `render_report.py --check` |
| Inference và IG từ audio thật | PARTIALLY VERIFIED, mẫu nhỏ trên CPU | mục 4 |
| Chạy lại toàn bộ deep và population trên GPU | CHƯA CHẠY | GPU đang bận với job v4; mục 6 |
| Huấn luyện lại head, dựng lại đặc trưng phép dò | CHƯA CHẠY | chỉ có `reproduction.json` của v1 |

## 2. Đầu vào

Mọi đường dẫn tính từ `D:/Project/ASA-platform`. Tất cả đều tồn tại và **không** nằm trong git.

| Đầu vào | Dùng cho |
|---|---|
| `local-models/m3/models/xls-r-300m` | encoder |
| `.tmp/v3/vn600/m2_json600`, `.tmp/v3/vn600/canonical` | alignment và audio L2-ARCTIC |
| `.tmp/multidataset/m2/json_merged`, `data/manifests/multi_dataset/unified_manifest.csv`, `data/external` | alignment, manifest và audio EpaDB |
| `.tmp/m3_loso_layernorm_20261210/runs` | checkpoint 7c19bf8 |
| `.tmp/tier2` | các bảng đã công bố, operating point của EpaDB |
| `D:/Project/icisn2027-asa-drive/.../7c19bf8_loso` | operating point L2-ARCTIC, **ngoài repo** |
| `.tmp/xai/directmd`, `.tmp/xai/cache/c4c9a9fc91` | head DirectMD, Platt, cache của v1 |

Môi trường: Python 3.14.4, torch 2.11.0+cu128, transformers 4.57.6, captum 0.9.0. Trùng với phiên bản v1 đã ghi. `.venv-xai` không có lock file.

## 3. Tính lại kết quả đã công bố từ cache

Chạy code aggregate ở `dfc58af` trên 240 bản ghi sâu và 953 bản ghi quần thể.

| File | Kết quả |
|---|---|
| `per_phoneme_audit.csv` | trùng hoàn toàn, 241 dòng |
| `population_silence_swap.csv` | 6 ô lệch, chỉ ở chữ số thập phân cuối |
| `xai_audit_summary.json` | 8 số lệch, lớn nhất 1,1 × 10⁻¹⁶; ngoài ra chỉ khác tên branch và commit |

Agent B còn tính lại các số chính trực tiếp từ bản ghi thô, không qua code aggregate, và không thấy sai lệch.

## 4. Kiểm chéo từ audio thật trên CPU

Phép kiểm này không phụ thuộc cache: đọc audio, chạy XLS-R trên CPU bằng code ở `dfc58af`, rồi so với giá trị GPU đã lưu.

| Phép so | Mẫu | Kết quả |
|---|---|---|
| Điểm gốc và điểm sau khi đổi khoảng lặng, cả hai hệ | 12 câu, 297 âm vị (6 câu mỗi bộ, rải đều); 7c19bf8 không chấm được 1 âm của EpaDB | Quyết định OP1 và OP2 khớp 100%. Lệch logit lớn nhất 0,0055 |
| IG, baseline im lặng, cả hai hệ | 4 âm, 8 bản đồ (câu ngắn nhất của mẫu sâu) | Cosine từ 0,99995 trở lên, lệch tối đa 0,95% giá trị đỉnh. Số bước tích phân trùng nhau |

Mẫu được chọn cố định, không ngẫu nhiên, và nhỏ. Nó cho thấy code đã commit tạo lại được các giá trị trong cache, **không** chứng minh mọi bản ghi GPU đều đúng.

## 5. Test

Chạy trên CPU, Windows.

| Suite | Đạt | Lỗi | Bỏ qua | Ghi chú |
|---|---|---|---|---|
| XAI v1 | 29 | 0 | 0 | có cả phép so với Captum |
| Phase 0 mới | 4 | 0 | 0 | thêm 2 xfail strict cho lỗi đã biết R01, R12 |
| `scripts/tests` và `tools/tests` | 102 | 0 | 0 | gồm 29 test XAI ở trên |
| M3 | 149 | 0 | 8 | cần model hoặc manifest theo người nói |
| M4 | 318 | 0 | 0 | |
| M2 | 597 | 7 | 3 | lỗi do môi trường: chạy bằng `.venv-xai` thiếu `praatio` |
| M2, ba file có lỗi, chạy lại bằng `.venv-m2` | 106 | 0 | 0 | cả 7 test đạt |

Không có test nào cần GPU hoặc dữ liệu thật; phần đó do mục 3 và 4 thay. Ba test M2 bị bỏ qua cần eSpeak, MFA và Qwen cài sẵn.

## 6. Lệnh chạy lại

Từ `D:/Project/ASA-xai-faithfulness-v2`:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

```powershell
D:/Project/ASA-platform/.venv-xai/Scripts/python.exe scripts/xai_v2/phase0_baseline.py aggregate --data-root D:/Project/ASA-platform
```

```powershell
D:/Project/ASA-platform/.venv-xai/Scripts/python.exe scripts/xai_v2/phase0_baseline.py cpu --utterances 6 --ig-targets 2 --data-root D:/Project/ASA-platform
```

```powershell
D:/Project/ASA-platform/.venv-xai/Scripts/python.exe scripts/xai_v2/phase0_baseline.py veto --data-root D:/Project/ASA-platform
```

```powershell
D:/Project/ASA-platform/.venv-xai/Scripts/python.exe -m pytest scripts/tests/test_xai.py scripts/tests/test_silence_probe.py scripts/tests/test_xai_v2_phase0.py
```

Chạy lại toàn bộ v1 trên GPU, khi GPU rảnh. **Phải có `--out` riêng**, nếu không lệnh sẽ ghi đè kết quả đã công bố (R23). Lệnh này chạy từ `D:/Project/ASA-platform` khi checkout đó ở `dfc58af`; chưa được thử trong Phase 0:

```powershell
.venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --max-samples 60 --out .tmp/xai/rerun_v1
```

## 7. Bản chụp kết quả cũ

`docs/reports/xai_audit/` không bị sửa so với `dfc58af`. Hash git của từng file code và kết quả v1 nằm trong manifest, `v1_snapshot`.

## 8. Gate của Phase 0

| Điều kiện | Kết quả |
|---|---|
| Có branch mới, branch audit không đổi | Đạt. `feat/xai-faithfulness-v2` tách từ `dfc58af`; branch audit local và remote vẫn ở `dfc58af` |
| Ghi SHA, checkpoint, dữ liệu, môi trường | Đạt. Riêng audio EpaDB trong `data/external` chỉ được ghi đường dẫn, chưa hash |
| Truy entrypoint và cách chấm điểm về mã nguồn | Đạt. `phase_0_baseline_inventory.md` |
| Trạng thái test | Đạt. Mục 5 |
| Không có số bịa | Đạt. Số lấy từ JSON hoặc junit; số do agent tính được đánh dấu trong sổ rủi ro |
| Reviewer độc lập đồng ý hoặc nêu blocker | Đạt. Bốn agent, không có lỗi critical; các lỗi high nằm trong sổ rủi ro |

**Phase 1 có thể mở, với điều kiện:**

1. Khóa cache trong code v2 phải gồm trọng số model và mọi đầu vào (R01, R02), trước mọi phép ngẫu nhiên hóa.
2. Commit kế hoạch thống kê trước lần chạy đầu tiên. EpaDB là bộ khẳng định, L2-ARCTIC chỉ mô tả (R05).
3. Thay tiêu chí E3 bằng lift của model đã học trừ lift của model ngẫu nhiên, đo trên XLS-R thật (R03).
4. Dùng lại `reinit.py` và cách tách lời nói gần, xa từ branch `feat/paper2-xai-v2`, không viết lại (R04). Cập nhật 2026-12-27: branch tham chiếu nay là `feat/paper2-xai-v4-controls` (`374233d`), có chứa cả hai phần này.
5. GPU rảnh.
6. Nên sao lưu các đầu vào không nằm trong git trước đó (R22).
