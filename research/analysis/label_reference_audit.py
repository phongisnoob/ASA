"""How far do the five score columns of speechocean762 agree, learner by learner? Labels only.

Each column is judged as if it were a detector: an alarm is a score below the cut, and the reference
is the vote of the other four columns (at least 3 of 4; two-two ties are left out and counted).
No model output is used. The files do not say that a column is one fixed person: write "column".

    python research/analysis/label_reference_audit.py SPEECHOCEAN762_DIR OUT_JSON
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

BUDGET, SEED, DRAWS = 0.05, 20261231, 2000
PHONE = re.compile(r"[{(]?[A-Z]+\d?[})]?")


def scores_of(phones: str) -> list[int]:
    """`{X}` = 1 (heavy accent), `(X)` = 0 (wrong or missed), plain = 2; `[X]` = inserted."""
    found = PHONE.findall(re.sub(r"\[[^\]]*\]", "", phones))
    return [1 if "{" in p else 0 if "(" in p else 2 for p in found]


def load(root: Path, words: bool = False) -> tuple[np.ndarray, ...]:
    """Scores (phones x columns) and speaker index; with `words`, also a word index."""
    detail = json.loads((root / "resource/scores-detail.json").read_text("utf-8"))
    mean = json.loads((root / "resource/scores.json").read_text("utf-8"))
    pairs = [x.split() for s in ("train", "test")
             for x in (root / s / "utt2spk").read_text("utf-8").splitlines()]  # fmt: skip
    speaker = dict(pairs)
    rows, who, sizes = [], [], []
    for u, item in detail.items():
        for word, released in zip(item["words"], mean[u]["words"], strict=True):
            columns = np.array([scores_of(p) for p in word["phones"]]).T
            assert np.allclose(columns.mean(1), released["phones-accuracy"], atol=0.01), u
            rows.append(columns)
            sizes.append(len(columns))
            who += [speaker[u]] * len(columns)
    out = np.concatenate(rows), np.unique(who, return_inverse=True)[1]
    return (*out, np.repeat(np.arange(len(sizes)), sizes)) if words else out


def column_against_others(flag: np.ndarray, who: np.ndarray, column: int) -> dict:
    n = int(who.max()) + 1
    votes = np.delete(flag, column, axis=1).sum(1)
    good, bad, mine = votes <= 1, votes >= 3, flag[:, column]
    total = np.bincount(who, good, n)
    fpr = np.bincount(who, good & mine, n) / total
    over = fpr > BUDGET + 1e-12
    draw = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    low, high = np.percentile(over[draw].mean(1), [2.5, 97.5])
    return {
        "pooled_fpr": float(mine[good].mean()),
        "pooled_recall": float(mine[bad].mean()),
        "learners_over_budget": int(over.sum()),
        "share_over_budget": float(over.mean()),
        "share_95ci_speaker_bootstrap": [float(low), float(high)],
        "ties_left_out": int((votes == 2).sum()),
    }


def audit(score: np.ndarray, who: np.ndarray) -> dict:
    low = (score < 2).sum(1)
    zero = (score == 0).sum(1)
    out: dict = {
        "status": "labels only; the columns were inspected before any protocol lock",
        "seed": SEED, "budget": BUDGET, "learners": int(who.max()) + 1, "phones": len(score),
        "majority_below_2": int((low >= 3).sum()),
        "of_which_majority_0": int((zero >= 3).sum()),
        "majority_2_with_a_dissenter": int(((low > 0) & (low <= 2)).sum()),
        "alarm_below_2": [], "alarm_score_0": [],
    }  # fmt: skip
    for c in range(score.shape[1]):
        out["alarm_below_2"].append(column_against_others(score < 2, who, c))
        out["alarm_score_0"].append(column_against_others(score == 0, who, c))
    return out


if __name__ == "__main__":
    text = json.dumps(audit(*load(Path(sys.argv[1]))))
    rounded = json.loads(text, parse_float=lambda x: round(float(x), 4))
    Path(sys.argv[2]).write_text(json.dumps(rounded, indent=1) + "\n", "utf-8")
