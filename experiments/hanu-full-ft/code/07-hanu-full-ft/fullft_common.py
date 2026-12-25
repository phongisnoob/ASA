"""Hằng số và tên cột dùng chung của thí nghiệm 07-hanu-full-ft (local và Colab). Chỉ dùng thư viện chuẩn."""

from __future__ import annotations

ASA_COMMIT = "c55e62edf6b75b54e6296fca9676131a233d8b03"
SEEDS = (42, 52, 62)
# A: gốc, chưa dùng HANU. B: full fine-tune, giữ mọi nhãn giả. C: full fine-tune, bỏ vùng uncertain.
# D: dữ liệu của C, chỉ train DirectMDHead. L: như C nhưng lambda_u = 0 (chỉ nhãn thật), tùy chọn.
CONFIGS = {"A": "Baseline", "B": "Naive Full-FT", "C": "Uncertain-Filtered Full-FT",
           "D": "Uncertain-Filtered Head-Only", "L": "Labelled-only Full-FT"}  # fmt: skip
# Đề bài đặt P_ERROR = 0,90, nhưng p_error đã calibrate của Dual-Path không vượt 0,59 nên không âm vị nào
# được giữ làm lỗi. 0,50 chọn trên labelled_val (nhãn người): results/07-hanu-full-ft/pseudo_threshold.json.
P_CORRECT, P_ERROR, LAMBDA_U = 0.05, 0.50, 0.25
MDD_LAYER = 18
EVAL_SETS = ("eval_600", "gmu", "l2arctic_6spk", "epadb_test")
VN = ("HQTV", "PNV", "THV", "TLV")
HANU_SPLITS = ("train", "cal", "test")
BOOT_SEED, N_BOOT = 20261215, 1000

# utterances.csv của gói; `set` là một trong các giá trị SETS. `wav` là đường dẫn tương đối.
SETS = ("labelled_train", "labelled_val", "eval_600", "gmu", "l2arctic_6spk", "l2arctic_6spk_cal",
        "epadb_dev", "epadb_test", "hanu_train", "hanu_cal", "hanu_test")  # fmt: skip
UTT_FIELDS = ("sample_id", "set", "corpus", "speaker_id", "l1", "recording", "task_id", "wav",
              "duration_s", "wav_sha256", "text")  # fmt: skip
# phones.csv: một hàng cho mỗi âm vị canonical. label: correct | substitution | deletion | "" (không
# có nhãn hoặc không chấm). HANU luôn để label trống trong gói.
PHONE_FIELDS = ("sample_id", "phone_index", "phone", "word_index", "word", "start_s", "end_s", "label")
# refs.json: sample_id -> chuỗi âm vị nghe được (ARPAbet), chỉ các tập có nhãn thật.

TEACHER_FIELDS = ("sample_id", "set", "speaker_id", "phone_index", "phone", "p_dual", "p_directmd",
                  "dual_uncertain", "directmd_uncertain", "heard", "pseudo_naive", "pseudo_filtered")  # fmt: skip
SCORE_FIELDS = ("config", "seed", "set", "sample_id", "speaker_id", "phone_index", "phone", "logit")
DECODE_FIELDS = ("config", "seed", "set", "sample_id", "speaker_id", "phones")
CURVE_FIELDS = ("config", "seed", "epoch", "train_loss", "loss_bce_real", "loss_ctc_real",
                "loss_bce_pseudo", "cal_pseudo_loss", "val_real_roc_auc", "val_real_per", "picked",
                "wall_s", "peak_vram_mb")  # fmt: skip
COMPUTE_FIELDS = ("config", "gpu", "params_m", "trainable_m", "ms_3s", "ms_10s", "infer_vram_mb",
                  "train_vram_mb", "train_wall_s")  # fmt: skip
