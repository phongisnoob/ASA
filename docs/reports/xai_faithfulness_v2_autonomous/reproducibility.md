# Tái lập

Mọi lệnh chạy ở gốc worktree, nhánh `feat/xai-faithfulness-v2-autonomous`. Không lệnh nào ghi vào `results/xai_faithfulness_v2/` hay vào thư mục dữ liệu.

## Cần có

| | Đường dẫn dùng ở đây |
|---|---|
| Dữ liệu, encoder, căn chỉnh M2, checkpoint 7c19bf8, đầu DirectMD (chỉ đọc) | `D:/Project/ASA-platform` |
| Năm đầu DirectMD khác seed của V2 (chỉ đọc) | `D:/Project/ASA-xai-faithfulness-v2/.tmp/xai_v2` |
| Python | `D:/Project/ASA-platform/.venv-xai`, Python 3.14.4, torch 2.11.0+cu128 |
| GPU | RTX 3050 Laptop 4 GB; đỉnh bộ nhớ dưới 2,7 GB |

Thư viện đầy đủ và mã băm của mọi file đầu vào nằm trong manifest của từng lượt chạy. Bản sao manifest ở `results/xai_faithfulness_v2_autonomous/manifests/`. Audio, trọng số và đặc trưng không được commit.

## Chấm điểm (GPU)

```bash
PY=D:/Project/ASA-platform/.venv-xai/Scripts/python.exe
IN="--data-root D:/Project/ASA-platform --v2-work D:/Project/ASA-xai-faithfulness-v2/.tmp/xai_v2"
$PY -m scripts.xai_v2_autonomous.validity --data-root D:/Project/ASA-platform   # CPU, ngưỡng chỗ nối
for p in dev test fresh; do $PY -u -m scripts.xai_v2_autonomous.population --part $p $IN --new-run; done
for k in crossover coalitions corruption; do
  for p in test fresh; do $PY -u -m scripts.xai_v2_autonomous.$k --part $p $IN --new-run; done
done
for k in planted attribution; do $PY -u -m scripts.xai_v2_autonomous.$k --part test $IN --new-run; done
```

- `--validate-inputs` chỉ kiểm file. `--dry-run` in mã lượt chạy và số bản ghi, không ghi gì.
- Bị ngắt giữa chừng: thay `--new-run` bằng `--resume`. Nếu code, trọng số, audio, nhãn hay thư viện đã đổi thì mã sẽ khác và lệnh từ chối.
- Cứ 40 bản ghi có một bản được chấm lại. Chênh lệch lớn nhất nằm trong phần niêm phong của lượt chạy.

## Tổng hợp (CPU)

```bash
P=fresh   # hoặc test
$PY -m scripts.xai_v2_autonomous.results_population --only text_and_audio --part $P --dev <mã dev> --run <mã population> $IN
$PY -m scripts.xai_v2_autonomous.results_population --only abstention     --part $P --dev <mã dev> --run <mã population> $IN
$PY -m scripts.xai_v2_autonomous.results_edits --part $P --runs <mã crossover> <mã coalitions> <mã corruption> --population <mã dev> <mã population> --data-root D:/Project/ASA-platform
$PY -m scripts.xai_v2_autonomous.confirm --part $P
$PY -m scripts.xai_v2_autonomous.figures --part $P
```

Mã của các lượt đã dùng nằm ở đầu mỗi file JSON (`run`, `runs`). File kết quả đã tồn tại với nội dung khác thì lệnh dừng, không ghi đè.

Kiểm hậu nghiệm với bảng lời câu lớn hơn:

```bash
$PY -m scripts.xai_v2_autonomous.posthoc_text --runs <mã dev> <mã test> <mã fresh> --data-root D:/Project/ASA-platform
```

Manifest của các lượt trên nhóm mới ghi `dirty: true` vì lúc đó có báo cáo và kết quả chưa commit. Agent H đối chiếu từng file code trong manifest: tất cả khớp `2c92a82`.

## Kiểm thử

```bash
$PY -m pytest scripts/tests/test_xai_v2a_*.py -q
ruff check scripts
```

Kết quả lần cuối (máy này, chia bốn phần chạy song song): 404 đạt, 1 hỏng, 2 `xfail` có chủ ý. Test hỏng là `test_demo_cli.py::test_asa_m3_predict_uses_saved_layer_18_with_fake_encoder`. Nó hỏng y như vậy trên `51f96bf` chưa sửa, vì encoder giả nằm ở CPU khi máy có GPU. Đặt `CUDA_VISIBLE_DEVICES=-1` thì cả file đạt (33/33). Không sửa ở nhánh này.

`mypy` với torch và matplotlib bị bỏ qua (gần giống môi trường CI): package mới không có lỗi; còn 4 lỗi có sẵn trong `scripts/xai/run_xai_demo.py`. CI trên GitHub (Linux) ở commit `98d38d6`: 11/11 job đạt, [lần chạy 52241876020](https://github.com/phongisnoob/ASA/actions/runs/52241876020).

## Điều không tái lập được tới bit

- Điểm trên GPU khác loại có thể lệch ở chữ số thập phân thứ ba (đã thấy ở V2 giữa RTX 3050 và L4).
- Đầu DirectMD học lại chạy trên CPU với 4 luồng. Đổi số luồng làm đổi cách làm tròn, và việc học khuếch đại nó.
