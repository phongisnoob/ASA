# Runbook huấn luyện CTC Head của ASA M3 trên Google Colab

Tài liệu hướng dẫn chạy notebook [`notebooks/m3_finetune_colab.ipynb`](../notebooks/m3_finetune_colab.ipynb) để fine-tune đầu CTC 40 lớp của M3 trên **Google Colab** với bộ mã hóa XLS-R 300M đóng băng (`facebook/wav2vec2-xls-r-300m`, revision `1a640f32ac3e39899438a2931f9924c02f080a54`).

> **Nguyên tắc an toàn dữ liệu & bảo mật**
> - **Không** đưa audio sinh viên trong dự án nghiên cứu lên Google Colab hoặc Google Drive.
> - **Không** commit file `.zip` L2-ARCTIC, audio, trọng số `.pt`/`.bin`/`.safetensors`, hay token lên GitHub.
> - **Không** in `HF_TOKEN` ra stdout hoặc file log.

---

## 1. Mở notebook trên Google Colab

Ô 1 clone nhánh `REPO_BRANCH`, mặc định `demo` (nhánh tích hợp chứa notebook này cùng mã M2/M3/M4 mà nó chạy). Nếu mở notebook từ nhánh khác, đặt `REPO_BRANCH = "<tên nhánh>"` trong Ô 3 và chạy Ô 3 trước Ô 1, để mã được clone khớp với notebook đang mở.

Khi `MODE = "smoke"` và `PINNED_COMMIT` để trống, notebook lấy commit HEAD hiện tại của nhánh, in hash và ghi vào `logs/session_log.jsonl`. Hãy dán hash đó vào `PINNED_COMMIT` nếu muốn dùng lại đúng commit trong phiên sau. `MODE = "full"` bắt buộc có commit hash tường minh; notebook dừng trước khi clone/fetch nếu thiếu. Khi chạy full, hãy cấu hình và chạy Ô 3 trước Ô 1 để Ô 1 kiểm tra đúng mode.

Có 2 cách:
1. **Mở trực tiếp từ GitHub:** Truy cập <https://colab.research.google.com/> → chọn tab **GitHub** → nhập `https://github.com/phongisnoob/ASA`, chọn nhánh `demo` → mở `notebooks/m3_finetune_colab.ipynb`.
2. **Tải lên Google Drive:** Tải file `notebooks/m3_finetune_colab.ipynb` từ máy lên Drive rồi nhấp đúp để mở bằng **Google Colaboratory**.

## 2. Chọn GPU phù hợp

Trong Colab: **Runtime → Change runtime type**:
- **Hardware accelerator:** chọn **GPU**.
  - **Gói Colab Free:** phiên có thể bị ngắt. Chia nhỏ `FOLDS_TO_RUN` / `SEEDS_TO_RUN` và dùng các thời lượng đã đo trong `logs/session_log.jsonl` để lập kế hoạch cho các phiên tiếp theo.
  - Loại GPU và giới hạn phiên phụ thuộc runtime/tài khoản; khả năng xử lý trên từng loại GPU trong dự án này: **chưa đo**.
- Tốc độ và khả năng xử lý trên từng loại GPU: **chưa đo**. Dựa kế hoạch chia phiên trên thời lượng thực tế ghi trong `session_log.jsonl`.

## 3. Đặt Colab Secrets (nếu dùng token Hugging Face)

`facebook/wav2vec2-xls-r-300m` là model công khai, nhưng nếu bạn muốn tăng hạn mức tải từ Hugging Face Hub:
1. Ở thanh bên trái Colab, chọn biểu tượng **Key (Secrets)**.
2. Thêm secret tên **`HF_TOKEN`**, dán token Hugging Face của bạn và bật **Notebook access**.
3. Ô 5 của notebook đọc `userdata.get("HF_TOKEN")` vào biến môi trường và **không bao giờ in giá trị token** ra màn hình hoặc file log.

## 4. Cấu trúc thư mục trên Google Drive

Trước khi chạy, bạn tự tải bộ **L2-ARCTIC** từ kênh chính thức của bộ dữ liệu và đặt các file nén speaker vào Drive:

```text
/content/drive/MyDrive/
├── l2arctic/                        # Bạn tự tải và đặt ở đây (khai báo ở Ô 3)
│   ├── HQTV.zip
│   ├── PNV.zip
│   ├── THV.zip
│   └── TLV.zip
└── asa-m3/                          # Notebook tự tạo và ghi toàn bộ trạng thái
    ├── configs/effective_m3_vietnamese.yaml
    ├── models/xls-r-300m/           # Snapshot XLS-R 300M + model_manifest.json
    ├── data/                        # actual_phone_manifest.csv, audio/, annotations/
    ├── canonical_audio/             # WAV chuẩn hóa 16 kHz mono PCM16
    ├── feature_cache/               # <sample_id>.npz, <sample_id>.json, extraction_report.json
    ├── splits/                      # vietnamese_loso_folds.json, vietnamese_loso_summary.md
    ├── checkpoints/                 # fold_<1..4>/seed_<42,52,62>/{last.pt,best.pt,history.jsonl,checkpoint_metadata.json,fold_result.json}
    ├── predictions/                 # Dự đoán held-out do evaluate-loso sinh ra
    ├── reports/                     # dataset_audit.json, evaluation_report.{json,md}, evaluation_provenance.json
    ├── logs/                        # session_log.jsonl
    ├── smoke_test/                  # Tách riêng cho Bước 3 (không trộn với bản full)
    └── packaged_checkpoint/         # checkpoint_package_metadata.json, MODEL_CARD_DRAFT.md
```

## 5. Xử lý khi Python của Colab không đạt `>= 3.12`

`modules/m3/pyproject.toml` yêu cầu `requires-python = ">=3.12"`. Nếu Ô 0 báo Python của Colab là 3.10 hoặc 3.11:
- **Không** tự hạ yêu cầu trong `pyproject.toml`.
- Cài `uv` và tạo môi trường Python 3.12 riêng trong `/content`:
  ```bash
  !pip install -q uv
  !uv venv --python 3.12 /content/venv-m3
  ```
- Đặt `ASA_PYTHON_BIN = "/content/venv-m3/bin/python"` ở đầu Ô 0, rồi chạy lại Ô 0 và Ô 2.
- **Rủi ro cần lưu ý:** Thư mục `/content/venv-m3` nằm trên đĩa tạm của Colab nên sẽ mất khi phiên bị ngắt (cần chạy lại Ô 0 và Ô 2 khi mở phiên mới); đồng thời phải cài đúng `torch` khớp phiên bản CUDA của runtime.

## 6. Chạy thử nhỏ (Smoke Test) trước khi chạy bản đầy đủ

1. Ở Ô 3, giữ mặc định `MODE = "smoke"` và kiểm tra lại `L2ARCTIC_DRIVE_DIR`.
2. Chạy tuần tự Ô 0 → Ô 9:
   - Ô 5 tải và kiểm tra SHA-256 của XLS-R 300M.
   - Ô 6 kiểm tra công thức ước lượng dung lượng cache (`số giờ × 3600 × 50 × 1024 × 4` byte + biên an toàn 1.2×) so với dung lượng trống trên Drive.
   - Ô 7 chạy preset `modules/m3/configs/m3_vietnamese_smoke_colab.yaml` (tối đa 2 người nói, 20 câu, 2 epochs), xuất `smoke_test/reports/smoke_test_report.json` với thời lượng đo thực tế; không ngoại suy cho các lượt chưa chạy.
3. Dùng thời lượng thực đo trong `logs/session_log.jsonl` để lập kế hoạch chia phiên. Các bước chưa chạy được ghi là `chưa đo`; không dùng thời gian dự kiến để chọn số lượt cho mỗi phiên.

## 7. Tiếp tục sau khi phiên Colab bị ngắt (`--resume`)

Mọi dữ liệu chuẩn hóa, cache đặc trưng, checkpoint `last.pt` (gồm trọng số head, trạng thái AdamW, scheduler, RNG), `best.pt`, `history.jsonl`, và `fold_result.json` đều lưu **ngay trên Drive** sau mỗi epoch/fold.

Khi phiên Colab bị ngắt hoặc hết giờ:
1. Mở lại notebook, chạy **Ô 0** để mount Drive; cấu hình và chạy **Ô 3** với `MODE = "full"`, đúng `PINNED_COMMIT` và cùng `DRIVE_WORK_DIR`; sau đó chạy **Ô 1** để checkout commit đã ghim và **Ô 2** để cài phụ thuộc trong runtime mới.
2. Nếu bị ngắt giữa bước `prepare-data` / `prepare-canonical-audio` (Ô 4) hoặc `extract-features` (Ô 6), chạy lại ô tương ứng — cả hai đều tự bỏ qua các file/speaker đã xong và khớp SHA-256.
3. Chạy lại **Ô 7**:
   - Các cặp `(fold, seed)` đã có `checkpoint_metadata.json` (`complete: true`) và khớp `ctc_head_sha256` sẽ được **tự động bỏ qua**.
   - Các cặp đang chạy dở sẽ được gọi lại với `asa-m3 train-fold ... --resume` để tiếp tục từ `last.pt`.
4. **Chia phiên:** Có thể chạy theo nhóm fold/seed, ví dụ:
   - Phiên 1: `SEEDS_TO_RUN = [42]`, `FOLDS_TO_RUN = [1, 2, 3, 4]`
   - Phiên 2: `SEEDS_TO_RUN = [52]`, `FOLDS_TO_RUN = [1, 2, 3, 4]`
   - Phiên 3: `SEEDS_TO_RUN = [62]`, `FOLDS_TO_RUN = [1, 2, 3, 4]`
   - Sau mỗi phiên, đọc thời lượng fold/seed đã ghi trong `session_log.jsonl` rồi mới quyết định nhóm tiếp theo. Sau khi đủ 12 lượt, chạy **Ô 8** (`evaluate-loso`) và **Ô 9** (đóng gói).

## 8. Tải checkpoint về máy & kiểm tra checksum

1. Sau khi Ô 8 và Ô 9 hoàn tất trên Drive, tải các file sau về thư mục ngoài Git trên máy cục bộ (ví dụ `local-models/asa-m3/`):
   - `checkpoints/fold_<SELECTED_FOLD>/seed_<SELECTED_SEED>/best.pt`
   - `checkpoints/fold_<SELECTED_FOLD>/seed_<SELECTED_SEED>/checkpoint_metadata.json`
   - `packaged_checkpoint/checkpoint_package_metadata.json`
   - `packaged_checkpoint/MODEL_CARD_DRAFT.md`
   - `reports/evaluation_report.json` và `reports/evaluation_provenance.json`
2. Trên PowerShell cục bộ, đối chiếu lại SHA-256 của `best.pt` với `checkpoint_sha256` trong `checkpoint_package_metadata.json`:
   ```powershell
   (Get-FileHash .\best.pt -Algorithm SHA256).Hash.ToLower()
   ```
3. Chỉ sau khi kiểm tra khớp checksum và có đánh giá đầy đủ, cập nhật thông tin artifact vào `docs/model.md` và đặt biến môi trường `ASA_M3_CTC_CHECKPOINT` trỏ tới file `best.pt` cục bộ ngoài Git.
