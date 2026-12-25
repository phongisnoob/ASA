# Full fine-tune XLS-R bằng nhãn giả đã lọc `uncertain` trên HANU

Thí nghiệm dùng code của repo này ở commit `c55e62e` (`feat/v3-encoder-finetune-and-insertion`). Mọi file
của thí nghiệm nằm trong thư mục này; phần còn lại của repo không đổi.

**Kết quả ngắn gọn** (ROC-AUC, trung bình 3 seed):

| Tập | A gốc | B nhãn giả chưa lọc | C nhãn giả đã lọc | D chỉ train head | L không dùng HANU |
|---|---|---|---|---|---|
| eval_600 (người Việt) | 0,835 | 0,842 | 0,851 | 0,846 | 0,847 |
| GMU (người Việt) | 0,814 | 0,818 | 0,827 | 0,822 | 0,823 |
| L2-ARCTIC 6-spk | 0,825 | 0,834 | 0,839 | 0,835 | 0,838 |
| EpaDB test | 0,905 | 0,917 | 0,917 | 0,916 | 0,917 |

Lọc `uncertain` có ích trên người Việt; phần do HANU là có nhưng nhỏ (C − L từ 0,003 đến 0,004).
HANU-Test chưa có nhãn người. Đọc đầy đủ, kể cả hạn chế: [report/07-hanu-full-ft.md](report/07-hanu-full-ft.md).

## Nội dung

- `code/07-hanu-full-ft/`: chia tập, đóng gói, notebook Colab (`colab_hanu_full_finetune.ipynb`), hậu xử lý.
- `code/07-hanu-adaptation/`: các module dùng chung mà thí nghiệm gọi tới.
- `code/verify_results.py`: đối chiếu báo cáo với `results/`.
- `results/07-hanu-full-ft/`: lần chạy 2 (epoch cuối); `run1_cal_loss/`: lần chạy 1 (chọn epoch bằng nhãn giả).

## Chạy

```bash
export ASA_DIR=$(pwd)   # gốc repo ASA
python experiments/hanu-full-ft/code/verify_results.py
python experiments/hanu-full-ft/code/07-hanu-full-ft/run_post_colab.py --zip hanu_finetuned_outputs_last_epoch.zip
```

**Không có trong repo:** audio và transcript HANU (chỉ dùng cho nghiên cứu), gói dữ liệu, checkpoint, điểm
từng âm vị. `splits.json` và `hanu_inventory.json` là bản rút gọn, chỉ có số tổng hợp, nên chưa đủ để dựng
lại gói dữ liệu.
