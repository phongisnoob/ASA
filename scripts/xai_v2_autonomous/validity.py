"""Phase 2: is a joint in an edited recording unusual among natural phone boundaries? No listeners,
no detector score, no naturalness claim: a joint can pass and still sound wrong.

python -m scripts.xai_v2_autonomous.validity --data-root D:/Project/ASA-platform

Fits the thresholds on natural boundaries of the 10 dev speakers and measures on dev how often each
kind of deliberately bad joint is caught. Writes results/.../validity_thresholds.json once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase2_audio as pa
from scripts.xai_v2_autonomous import audio as au

MEASURES = ("level", "spectrum", "click", "pitch")
SIDE = round(0.02 * SR)  # 20 ms on either side of a boundary
PASS = 0.95  # share of natural boundaries that pass
SEED = 20270105


def _bands(x: np.ndarray) -> np.ndarray:
    """Log energy in 12 mel bands without the overall level."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1024)) ** 2
    f = np.linspace(0, SR / 2, len(power))
    edges = pa.band_edges(12, 80)
    e = np.array([power[(f >= a) & (f < b)].sum() for a, b in zip(edges, edges[1:], strict=False)])
    db = 10 * np.log10(e / max(e.sum(), 1e-20) + 1e-5)
    return db - db.mean()


def pitch(wav: np.ndarray):
    """f(t) -> Hz or None."""
    import parselmouth

    track = parselmouth.Sound(np.asarray(wav, float), SR).to_pitch(0.005, 75, 500)

    def at(a: float, b: float) -> float | None:
        v = [track.get_value_at_time(t) for t in np.linspace(a, b, 5)]
        v = [x for x in v if np.isfinite(x)]
        return float(np.median(v)) if len(v) >= 3 else None

    return at


def boundary(wav: np.ndarray, t: float, f0) -> dict[str, float | None] | None:
    """How different the 20 ms before and after time t are; None at the edges of the recording."""
    k = round(t * SR)
    if k < SIDE or k + SIDE > len(wav):
        return None
    a, b = (np.asarray(x, np.float64) for x in (wav[k - SIDE : k], wav[k : k + SIDE]))
    level = [20 * np.log10(au.rms(x) + 1e-5) for x in (a, b)]
    bend = np.abs(np.diff(wav[k - SIDE : k + SIDE].astype(np.float64), 2))
    middle = bend[SIDE - 12 : SIDE + 10].max()  # within 0.7 ms of the joint
    hz = f0(t - 0.03, t - 0.005), f0(t + 0.005, t + 0.03)
    return {
        "level": abs(level[1] - level[0]), "spectrum": float(np.linalg.norm(_bands(a) - _bands(b))),
        "click": float(middle / (np.sqrt(np.mean(bend**2)) + 1e-7)),
        "pitch": abs(12 * float(np.log2(hz[1] / hz[0]))) if hz[0] and hz[1] else None,
    }  # fmt: skip


def joints(wav: np.ndarray, target: tuple[float, float]) -> list[dict]:
    f0 = pitch(wav)
    return [b for t in target if (b := boundary(wav, t, f0)) is not None]


def oddness(b: dict, natural: dict[str, list[float]]) -> float:
    """The largest share of natural boundaries that one of the measures exceeds. A measure that
    does not exist (no pitch) says nothing."""
    ranks = [np.searchsorted(natural[m], b[m]) / len(natural[m])
             for m in MEASURES if b[m] is not None]  # fmt: skip
    return float(max(ranks))


def passes(js: list[dict], rule: dict) -> bool:
    return all(oddness(b, rule["natural"]) <= rule["threshold"] for b in js)


def fit(boundaries: list[dict]) -> dict:
    """Sorted natural values (201 quantiles) and the oddness that PASS of the boundaries keep."""
    q = np.linspace(0, 1, 201)
    natural = {m: [round(float(x), 5) for x in
                   np.quantile([b[m] for b in boundaries if b[m] is not None], q)]
               for m in MEASURES}  # fmt: skip
    odd = [oddness(b, natural) for b in boundaries]
    return {"natural": natural, "threshold": float(np.quantile(odd, PASS)),
            "boundaries": len(boundaries)}  # fmt: skip


def bad_joints(wav: np.ndarray, u, i: int, other: np.ndarray) -> dict[str, np.ndarray]:
    """Edits of phone i that a listener would be expected to notice. Same length everywhere."""
    s = u.segments[i]
    a, b = pa.samples(s.t_start, s.t_end, len(wav))
    out = {}
    louder = wav.copy()
    louder[a:b] *= 2
    out["6 dB louder"] = louder
    late = np.roll(wav, round(0.025 * SR))
    out["content 25 ms late"] = np.concatenate([wav[:a], late[a:b], wav[b:]])
    piece = np.resize(other, b - a)
    out["cut, other place of the sentence"] = np.concatenate([wav[:a], piece, wav[b:]])
    flat = wav.copy()
    flat[a:b] = 0
    out["digital silence"] = flat
    return out


def main() -> None:
    from scripts.xai_v2_autonomous import data as dt
    from scripts.xai_v2_autonomous import provenance as pv

    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    o = p.parse_args()
    d = dt.Data(o.data_root, ("dev",))
    rng, natural, edited = np.random.default_rng(SEED), [], []
    for u in d.utts["dev"]:
        wav = u.wave()
        f0, times = pitch(wav), sorted({s.t_start for s in u.segments[1:]})
        found = [boundary(wav, t, f0) for t in times]
        natural += [b for b in found if b]
        i, j = rng.choice(len(u.segments), 2, replace=False)
        a, b = pa.samples(u.segments[j].t_start, u.segments[j].t_end, len(wav))
        target = (u.segments[i].t_start, u.segments[i].t_end)
        edited.append({k: joints(w, target) for k, w in
                       (bad_joints(wav, u, int(i), wav[a:b]) | {"none": wav}).items()})
    rule = fit(natural)
    caught = {k: float(np.mean([not passes(e[k], rule) for e in edited])) for k in edited[0]}
    pv.write_once(pv.RESULTS / "validity_thresholds.json", rule | {
        "speakers": "the 10 dev speakers", "share_of_natural_boundaries_that_pass": PASS,
        "edited_phones": len(edited), "share_caught": caught})  # fmt: skip
    print(rule["boundaries"], rule["threshold"], caught)


if __name__ == "__main__":
    main()
