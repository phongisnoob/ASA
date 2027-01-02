"""Aggregate profile of the local HANU recordings. Opens the audio, listens to nothing, writes no per-recording value.

    python profile_dataset.py DATASET_ROOT OUT_DIR

Needs numpy, pandas, soundfile and ffprobe. Writes dataset_profile.json.
"""
import hashlib
import json
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf


def one(a):
    root, wav, orig, sha = a
    x, sr = sf.read(root + wav, dtype="int16", always_2d=True)
    ch, x = x.shape[1], x[:, 0]
    mag = np.abs(x.astype(np.int32))
    n = len(x) // 400  # 25 ms at 16 kHz
    db = 10 * np.log10(((x[: n * 400].reshape(n, 400) / 32768.0) ** 2).mean(1) + 1e-10)
    p10, p95 = np.percentile(db, [10, 95])
    e = np.clip(db[: n // 4 * 4].reshape(-1, 4).mean(1), p95 - 35, None)[:1250]
    raw = open(root + orig, "rb").read()
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name,sample_rate,channels",
                            "-of", "csv=p=0", root + orig], capture_output=True, text=True)
    return {"sr": sr, "channels": ch, "dur": len(x) / sr, "full_scale_share": (mag >= 32760).mean(), "level_p95_dbfs": p95,
            "level_range_db": p95 - p10, "low_level_share": (db <= p95 - 30).mean(), "digital_zero_share": (mag == 0).mean(),
            "orig_codec": probe.stdout.strip(), "decode_error": bool(probe.stderr.strip()), "sha_ok": hashlib.sha256(raw).hexdigest() == sha,
            "audio": hashlib.sha256(x.tobytes()).hexdigest(), "env": e.astype(np.float32)}


def dist(s):
    return {k: round(float(v), 4) for k, v in s.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.9, 0.95]).items()}


def icc(d, c):
    d = d[d.groupby("speaker_id")[c].transform("size") > 1]
    g = d.groupby("speaker_id")[c]
    n, k = g.size(), g.ngroups
    msb = (n * (g.mean() - d[c].mean()) ** 2).sum() / (k - 1)
    msw = ((d[c] - g.transform("mean")) ** 2).sum() / (len(d) - k)
    n0 = (n.sum() - (n**2).sum() / n.sum()) / (k - 1)
    return round(float((msb - msw) / (msb + (n0 - 1) * msw)), 3)


def envelope_matches(env, limit=0.9, size=2600):
    m = np.zeros((len(env), size), np.float32)
    for i, e in enumerate(env):
        m[i, : len(e)] = (e - e.mean()) / np.linalg.norm(e - e.mean())
    f = np.fft.rfft(m, axis=1).astype(np.complex64)
    return [(i, i + 1 + j) for i in range(len(m) - 1)
            for j in np.flatnonzero(np.fft.irfft(f[i + 1 :] * np.conj(f[i]), size, axis=1).max(1) > limit)]


if __name__ == "__main__":
    root, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"
    d = pd.read_csv(root + "metadata.csv")
    with Pool(6) as pool:
        d = d.join(pd.DataFrame(pool.map(one, [(root, *r) for r in zip(d.audio_16k_path, d.audio_orig_path, d.orig_sha256)], chunksize=8)))
    dup = d.duplicated("audio", keep=False)
    near = [(i, j) for i, j in envelope_matches(d.env) if d.audio[i] != d.audio[j]]
    spk = d.groupby("speaker_id")
    minutes = spk.dur.sum() / 60
    texts = d.groupby("task_id").transcript.first()
    lines = [" ".join(x.lower().split()) for t in texts for x in t.splitlines() if x.strip()]
    p = {"recordings": len(d), "speakers": spk.ngroups, "hours": round(d.dur.sum() / 3600, 3), "hours_qc_ok": round(d[d.qc_flag == "ok"].dur.sum() / 3600, 3),
         "qc_flag": d.qc_flag.value_counts().to_dict(), "source_hash_matches": int(d.sha_ok.sum()), "decode_errors": int(d.decode_error.sum()),
         "duplicate_ids": int(d.attempt_id.duplicated().sum()), "duplicate_speaker_task": int(d.duplicated(["speaker_id", "task_id"]).sum()),
         "max_abs_duration_difference_s": float((d.dur - d.duration_s).abs().max()),
         "exact_duplicate_audio": {"files": int(dup.sum()), "groups": int(d[dup].audio.nunique()), "hours": round(d[dup].dur.sum() / 3600, 3)},
         "near_duplicate_pairs_not_exact": len(near), "wav_format": {f"{a}Hz_{b}ch": int(n) for (a, b), n in d.groupby(["sr", "channels"]).size().items()},
         "original_codec": d.orig_codec.value_counts().to_dict(), "duration_s": dist(d.dur), "words_per_sec": dist(d.words_per_sec),
         "recordings_per_speaker": dist(spk.size()), "minutes_per_speaker": dist(minutes), "effective_speakers_by_minutes": round(float(minutes.sum() ** 2 / (minutes**2).sum()), 1),
         "speakers_with_all_12": int((spk.size() == 12).sum()), "recordings_per_task": {k: int(v) for k, v in d.groupby("task_id").size().items()},
         "texts": len(texts), "text_versions_per_task_max": int(d.groupby("task_id").transcript.nunique().max()), "text_lines": len(lines), "distinct_text_lines": len(set(lines)),
         "quality": {c: dist(d[c]) for c in ("full_scale_share", "level_p95_dbfs", "level_range_db", "low_level_share", "digital_zero_share")},
         "recordings_reaching_full_scale": int((d.full_scale_share > 0).sum()), "recordings_level_range_below_20db": int((d.level_range_db < 20).sum()),
         "speaker_icc": {c: icc(d, c) for c in ("level_p95_dbfs", "level_range_db", "low_level_share")},
         "median_by_source_format": d.groupby("orig_format")[["level_p95_dbfs", "level_range_db"]].median().round(2).to_dict("index")}
    with open(out + "dataset_profile.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(p, fh, indent=1)
