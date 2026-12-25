"""Tạo `hanu_finetuned_outputs.zip` giả để thử pipeline. Số trong đó là ngẫu nhiên, KHÔNG phải kết quả.

    python make_mock_outputs.py OUT.zip [--configs ABCD] [--scale 1.0]

Không ghi vào repo. `run_meta.json` luôn có synthetic = true, nên `run_post_colab.py` từ chối nó nếu
không có `--allow-synthetic` và `--out` nằm ngoài repo.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

import fullft_common as fc

REPO = Path(__file__).resolve().parents[3]
PHONES = ("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z "
          "ZH").split()  # fmt: skip
VOWELS = set(PHONES[:15])
L2 = [f"L{i}" for i in range(1, 7)]
# tập: (người nói, số câu mỗi người, tỷ lệ lỗi)
SHAPE = {
    "eval_600": (list(fc.VN), 150, 0.2), "gmu": ([f"vietnamese{i}" for i in range(1, 12)], 4, 0.25),
    "l2arctic_6spk": (L2, 150, 0.15), "l2arctic_6spk_cal": ([f"C{i}" for i in range(1, 7)], 60, 0.15),
    "epadb_dev": ([f"D{i}" for i in range(1, 6)], 45, 0.12), "epadb_test": ([f"E{i}" for i in range(1, 11)], 35, 0.12),
    "hanu_train": ([f"H{i:03d}" for i in range(1, 41)], 60, None), "hanu_cal": ([f"H{i:03d}" for i in range(101, 121)], 60, None),
    "hanu_test": ([f"P1S{i:02d}" for i in range(1, 21)], 100, None),
}  # fmt: skip


def table(rows: list[dict], fields) -> str:
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def make(out: Path, configs: str = "ABCD", scale: float = 1.0, seed: int = 0) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if REPO in Path(out).resolve().parents:
        raise SystemExit("không ghi dữ liệu giả vào repo")
    rng = np.random.default_rng(seed)
    utts, phones, refs, scores, decodes, teacher = [], [], {}, [], [], []
    for name, (speakers, n_utt, rate) in SHAPE.items():
        ids, spk, idx, ph, err = [], [], [], [], []
        for s in speakers:
            next_index = {1: 0, 3: 0}  # HANU: phone_index đếm theo bản thu
            for k in range(max(2, round(n_utt * scale))):
                task = 1 + 2 * (k % 2)
                rec = f"{s}_W1-T{task}" if rate is None else f"{s}_{name}_{k:04d}"
                sid = f"{rec}_{k:04d}" if rate is None else rec
                n = int(rng.integers(15, 45))
                seq = rng.choice(PHONES, n)
                utts.append({"sample_id": sid, "set": name, "corpus": "mock", "speaker_id": s, "l1": "Vietnamese",
                             "recording": rec, "task_id": "", "wav": "",
                             "duration_s": n * 0.08, "wav_sha256": "", "text": ""})  # fmt: skip
                start = next_index[task] if rate is None else 0
                next_index[task] += n
                kind = np.where(rng.random(n) < (rate or 0), rng.choice(["substitution", "deletion"], n), "correct")
                word = np.cumsum(rng.random(n) < 0.3)
                phones += [{"sample_id": sid, "phone_index": start + j, "phone": p, "word_index": int(word[j]),
                            "word": "w", "start_s": round(j * 0.08, 3), "end_s": round(j * 0.08 + 0.08, 3),
                            "label": "" if rate is None or rng.random() < 0.01 else kind[j]}
                           for j, p in enumerate(seq)]  # fmt: skip
                if rate is not None:
                    refs[sid] = [str(rng.choice(PHONES)) if t == "substitution" else str(p)
                                 for p, t in zip(seq, kind) if t != "deletion"]  # fmt: skip
                ids += [sid] * n
                spk += [s] * n
                idx += range(start, start + n)
                ph += seq.tolist()
                err += (kind != "correct").tolist() if rate is not None else (rng.random(n) < 0.2).tolist()
                base = refs.get(sid, seq.tolist())
                if name not in ("hanu_train", "hanu_cal"):
                    for c in configs:
                        for sd in fc.SEEDS:
                            hyp = [str(rng.choice(PHONES)) if rng.random() < 0.15 else str(p) for p in base]
                            decodes.append({"config": c, "seed": sd, "set": name, "sample_id": sid, "speaker_id": s,
                                            "phones": " ".join(hyp)})  # fmt: skip
        err = np.array(err)
        n = len(err)
        latent = 1.6 * err + rng.normal(0, 1, n)
        base = {"sample_id": ids, "speaker_id": spk, "phone_index": idx, "phone": ph}
        if name in ("hanu_train", "hanu_cal"):
            p1, p2 = (1 / (1 + np.exp(-(3 * latent - 4 + rng.normal(0, 1, n)))) for _ in range(2))
            un1, un2 = ((np.abs(p - 0.4) < 0.15).astype(int) for p in (p1, p2))
            sure = np.where((p1 <= fc.P_CORRECT) & (p2 <= fc.P_CORRECT), 0,
                            np.where((p1 >= fc.P_ERROR) & (p2 >= fc.P_ERROR), 1, -1))  # fmt: skip
            sure[(un1 | un2) == 1] = -1
            teacher.append(pa.table({**base, "set": [name] * n, "p_dual": p1, "p_directmd": p2, "dual_uncertain": un1,
                                     "directmd_uncertain": un2, "heard": ph,
                                     "pseudo_naive": ((p1 + p2) / 2 >= 0.5).astype(int),
                                     "pseudo_filtered": pa.array(sure, mask=sure < 0)}).select(fc.TEACHER_FIELDS))  # fmt: skip
            continue
        for c in configs:
            for sd in fc.SEEDS:
                logit = 2 * latent - 3 + rng.normal(0, 1, n)
                scores.append(pa.table({**base, "config": [c] * n, "seed": [sd] * n, "set": [name] * n,
                                        "logit": logit.astype(np.float32)}).select(fc.SCORE_FIELDS))  # fmt: skip
    meta = {"configs": list(configs), "seeds": list(fc.SEEDS), "gpu": "mock", "dtype": "float32", "versions": {},
            "asa_commit": fc.ASA_COMMIT, "pack_sha256": "", "synthetic": True, "created": "mock"}  # fmt: skip
    trained = [c for c in configs if c != "A"]
    curves = [{**dict.fromkeys(fc.CURVE_FIELDS, 0.1), "config": c, "seed": s, "epoch": e, "picked": int(e == 2)}
              for c in trained for s in fc.SEEDS for e in range(4)]  # fmt: skip
    compute = [{"config": c, "gpu": "mock", "params_m": 317, "trainable_m": 0.54 if c in "AD" else 313,
                "ms_3s": 40, "ms_10s": 100, "infer_vram_mb": 1300, "train_vram_mb": 9000, "train_wall_s": 5000}
               for c in configs]  # fmt: skip
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name: str, x) -> None:
            z.writestr(name, x if isinstance(x, str) else json.dumps(x))

        put("run_meta.json", meta)
        for name, t in (("scores.parquet", pa.concat_tables(scores)), ("decodes.parquet", pa.Table.from_pylist(decodes)),
                        ("hanu_teacher_scores.parquet", pa.concat_tables(teacher))):  # fmt: skip
            buf = io.BytesIO()
            pq.write_table(t, buf)
            z.writestr(name, buf.getvalue())
        put("teacher_calibration.json", {})
        put("training_curves.csv", table(curves, fc.CURVE_FIELDS))
        put("compute_colab.csv", table(compute, fc.COMPUTE_FIELDS))
        put("best_checkpoints.json", [{"config": c, "seed": s, "epoch": 2, "path": "mock", "bytes": 0, "sha256": ""}
                                      for c in configs for s in fc.SEEDS])  # fmt: skip
        put("utterances.csv", table(utts, fc.UTT_FIELDS))
        put("phones.csv", table(phones, fc.PHONE_FIELDS))
        put("refs.json", refs)
        put("splits.json", {})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--configs", default="ABCD")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    make(a.out, a.configs, a.scale)
    print(f"đã ghi {a.out} (synthetic)")
