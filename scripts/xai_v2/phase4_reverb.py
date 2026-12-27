"""Phase 4, correction after the review: reverberation without the low-frequency artefact.

All echoes of the image-source model are positive, so below some 50 Hz they add up to a gain that no
room has. Allen & Berkley (1979) remove it with a high-pass filter at 100 Hz; phase4_conditions.py
did not. Here the echoes are filtered, the direct sound is not. The first records stay as they are.

python -m scripts.xai_v2.phase4_reverb --data-root D:/Project/ASA-platform [--limit 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2 import phase4_run as p4

HIGH_PASS = 100.0
NAMES = [f"reverb/{t}" for t in pc.REVERB]


@cache
def impulse_response(room: int, seconds: float) -> np.ndarray:
    """Direct sound (height 1) at sample 0, then filtered echoes; reverberation time as asked."""
    delay, height, hits = pc._images(room, 1.2 * seconds)
    sos = butter(2, HIGH_PASS, "highpass", fs=SR, output="sos")
    low, high = 0.3, 0.999
    for _ in range(25):
        reflect = (low + high) / 2
        out = np.bincount(delay, height * reflect**hits, round(1.2 * seconds * SR))
        echoes = out.copy()
        echoes[0] = 0
        out = sosfilt(sos, echoes)
        out[0] += 1
        if pc.reverberation_time(out) < seconds:
            low = reflect
        else:
            high = reflect
    return out


def reverberant(wav: np.ndarray, segments, seconds: float, sid: str) -> np.ndarray:
    """The room of an utterance is the same as in the first run."""
    h = impulse_response(pc.an.seed_of(pc.SEED, sid, "room") % len(pc.ROOMS), seconds)
    return pc._same_speech_level(fftconvolve(wav, h)[: len(wav)], wav, segments)


def records() -> Path:
    code = Path(__file__).read_bytes() + p4.fingerprint().encode()
    return p4.WORK / f"reverb_{hashlib.sha256(code).hexdigest()[:12]}.jsonl"


def main() -> None:
    import torch

    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--limit", type=int, help="pilot: utterances per corpus")
    o = a.parse_args()
    s = p4.run.Session(o.data_root, "cuda")
    loaded = s.rd.load_models(list(p4.CORPORA), list(p4.KINDS), "cuda")
    path = records().with_suffix(".pilot") if o.limit else records()
    done, start, n = p4.finished(path), time.time(), 0
    for c in p4.CORPORA:
        heads: dict = {}
        for u in s.ctx["utts"][c][: o.limit]:
            if f"{c}/{u.sid}" in done:
                continue
            fold = s.rd.fold_of(c, u.speaker)
            if fold not in heads:
                heads = {fold: p4.heads_of(s, loaded, fold)}
            wav = u.wave()
            waves = [wav, *(reverberant(wav, u.segments, t, u.sid) for t in pc.REVERB)]
            got = p4.predict(heads[fold], np.stack(waves), u, sorted(u.phones))
            row = {"key": f"{c}/{u.sid}",
                   "scores": p4.pack(got, ["clean", *NAMES])}  # fmt: skip
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            if n % 50 == 0:
                print(c, n, f"utterances, {(time.time() - start) / n:.2f} s each", flush=True)
                torch.cuda.empty_cache()
    print("done", path.name, f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
