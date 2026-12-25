"""Hằng số, tên cột và luật dùng chung của thí nghiệm 07 (chỉ cần numpy).

Mọi script và notebook của 07 import từ đây, để cách chia tập, điều kiện bật từng nấc, luật
fallback OP2 và định dạng kết quả chỉ được định nghĩa một lần.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 52, 62)
OPS = ("OP1", "OP2")
MAX_FRR = 0.05
ASA_COMMIT = "c55e62edf6b75b54e6296fca9676131a233d8b03"
XLSR_REPO = "facebook/wav2vec2-xls-r-300m"
XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
XLSR_BIN_SHA256 = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"

# Zero-VN đã chọn ở Bước 1 (v3_retrain/m4ft/selection.json): seed -> (epoch, temperature).
ZERO_VN = {42: (12, 1.5), 52: (13, 1.5), 62: (15, 2.0)}

# Nhãn chỉ có ba nguồn. Số liệu chỉ được coi là kết quả khi mọi hàng là "human".
HUMAN, NONE, SYNTHETIC = "human", "none", "synthetic_smoke"

# Luật quy mô của đề bài.
MIN_SPEAKERS_FT, MIN_UTTERANCES_FT, MIN_CAL_SPEAKERS = 15, 1000, 3

PREDICTION_FIELDS = (
    "stage", "system", "seed", "op", "speaker_id", "sample_id", "phone_index", "target_phone",
    "realized_phone", "label", "label_source", "log_margin", "p_error", "decision",
    "predicted_phone",
)  # fmt: skip
PER_FIELDS = ("stage", "system", "seed", "speaker_id", "sample_id", "S", "D", "I", "N")
GOLD_FIELDS = (
    "sample_id", "speaker_id", "label", "phone_index", "target_phone", "realized_phone",
    "insertion_after_phone_index", "l1", "split", "label_source",
)  # fmt: skip
UTTERANCE_FIELDS = (
    "sample_id", "speaker_id", "split", "task_id", "format", "audio_path", "audio_sha256",
    "duration_s", "m2_json", "label_source",
)  # fmt: skip


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def stage_gate(utterances: list[dict], allow_synthetic: bool = False) -> dict[str, dict]:
    """Nấc nào chạy được, tính từ nhãn thực có trong utterances.csv.

    {"stage1_metrics" | "stage2" | "stage3": {"enabled": bool, "reason": str}}.
    Suy luận của Nấc 1 không cần nhãn nên luôn chạy; chỉ phần chỉ số cần nhãn trên Test.
    `allow_synthetic` chỉ dành cho smoke test và bỏ ngưỡng quy mô.
    """
    ok = {HUMAN, SYNTHETIC} if allow_synthetic else {HUMAN}
    lab = [u for u in utterances if u["label_source"] in ok]
    spk = {s: {u["speaker_id"] for u in lab if u["split"] == s} for s in ("train", "cal", "test")}
    n_spk = len(set().union(*spk.values()))
    has_test = bool(spk["test"])
    cal_ok = len(spk["cal"]) >= (2 if allow_synthetic else MIN_CAL_SPEAKERS)
    big = allow_synthetic or (n_spk >= MIN_SPEAKERS_FT and len(lab) >= MIN_UTTERANCES_FT)
    size = f"{n_spk} người nói, {len(lab)} câu có nhãn"

    def gate(ok_: bool, why: str) -> dict:
        return {"enabled": ok_, "reason": "đủ điều kiện" if ok_ else why}

    no_test = "HANU-Test chưa có nhãn người"
    return {
        "stage1_metrics": gate(has_test, no_test),
        "stage2": gate(has_test and cal_ok, no_test if not has_test else
                       f"HANU-Cal có {len(spk['cal'])} người nói có nhãn, cần {MIN_CAL_SPEAKERS}"),
        "stage3": gate(has_test and cal_ok and big and bool(spk["train"]),
                       f"mới có {size}; cần >= {MIN_SPEAKERS_FT} người nói và >= "
                       f"{MIN_UTTERANCES_FT} câu, có nhãn ở cả Train, Cal và Test"),
    }  # fmt: skip


def fallback_threshold(scores: np.ndarray, is_error: np.ndarray,
                       max_frr: float = MAX_FRR) -> tuple[float, str]:  # fmt: skip
    """Luật fallback tất định cho OP2, dùng khi M4 báo CalibrationError ở OP2.

    Cùng luật với Bước 1 (`code/step1/ws4_directmd_fallback.py`, hàm `op2_rule`), viết cho điểm mà
    cao = phát âm đúng (log_margin = -logit). Trả về (ngưỡng t, nhánh); cờ lỗi là `score < t`.
      * "oof_clopper_pearson": t lớn nhất mà cận trên Clopper-Pearson một phía 95% của FRR trên
        tập calibration <= max_frr;
      * "oof_plain": quá ít âm vị đúng cho nhánh trên -> phân vị 5% của âm vị đúng.
    Ngưỡng không có dải uncertain; với hệ CTC, M4 vẫn trả `uncertain` khi điểm mâu thuẫn với chuỗi
    decode, nên chỉ DirectMD có coverage = 1. Không dùng số ngẫu nhiên và không nhìn Test. Không
    nhánh nào bảo đảm FRR <= max_frr trên người nói mới.
    """
    from scipy.stats import beta

    ok = np.sort(np.asarray(scores, float)[~np.asarray(is_error, bool)])
    n = len(ok)
    if not n:
        raise ValueError("fallback OP2 cần ít nhất một âm vị đúng")
    k = np.arange(n)  # số âm vị đúng bị báo lỗi
    allowed = int((beta.ppf(0.95, k + 1, n - k) <= max_frr).sum()) - 1  # cận trên tăng theo k
    if allowed >= 0:
        return float(ok[allowed]), "oof_clopper_pearson"
    return float(np.nextafter(np.quantile(ok, max_frr), np.inf)), "oof_plain"
