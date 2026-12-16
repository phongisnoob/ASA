"""Inter-phone insertion scoring from M3 frame posteriors (v3 Phase 4).

A *gap* is the stretch between two consecutive aligned canonical phones, read from the centre of
the left phone to the centre of the right one (the utterance-initial gap starts at 0, the final one
ends at the last frame), so an extra phone squeezed in by a forced alignment is still covered. Gap
``i`` follows the phone with index ``i``; the initial gap is ``-1``.

Per gap, the insertion evidence ignores blank and both neighbouring canonical phones (boundary
smear of the neighbours is not an insertion):

* ``peak_nonblank``      max over frames of 1 - P(blank) (neighbours included)
* ``peak_insert``        max over frames of the best non-neighbour, non-blank posterior
* ``sustained_frames``   longest run of frames whose non-neighbour, non-blank mass exceeds one half
* ``log_odds``           log P(p_ins) - log max(P(blank), P(left), P(right)) at the frame of
                         ``peak_insert`` (against blank alone, a neighbour's own spike frame,
                         where blank is low, would read as insertion evidence)
* ``word_final``         the left phone ends its word (epenthetic schwa, extra codas)
* ``utterance_edge``     the gap is utterance-initial or utterance-final
* ``window_seconds``     duration of the gap window

The predicted inserted class is that of ``peak_insert``. :class:`LogisticCombiner` is an L2-
regularised logistic regression on standardised features; :func:`grouped_l2` picks its penalty by
speaker-grouped cross-validation, so no speaker is scored by a model fitted on itself.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation.metrics import roc_auc
from ..exceptions import ConfigError

SUSTAIN_MASS = 1 / 2  # non-neighbour, non-blank mass of a "sustained" frame
FEATURES = (
    "peak_nonblank",
    "peak_insert",
    "sustained_frames",
    "log_odds",
    "word_final",
    "utterance_edge",
    "window_seconds",
)


@dataclass(frozen=True)
class AlignedPhone:
    phone_index: int
    phone_id: int | None
    start: float
    end: float
    word_index: int | None


@dataclass(frozen=True)
class Gap:
    after_phone_index: int  # -1 = before the first phone
    left_id: int | None
    right_id: int | None
    start: float
    end: float
    word_final: bool
    utterance_edge: bool


def gaps_of(phones: list[AlignedPhone], duration: float) -> list[Gap]:
    """Every gap of an utterance, in order: initial, between each pair, final."""
    ph = sorted(phones, key=lambda p: p.phone_index)
    if not ph:
        return []
    mid = [(p.start + p.end) / 2 for p in ph]
    gaps = [Gap(-1, None, ph[0].phone_id, 0.0, mid[0], False, True)]
    for k, p in enumerate(ph):
        last = k == len(ph) - 1
        nxt = None if last else ph[k + 1]
        word_final = last or nxt is None or nxt.word_index != p.word_index
        gaps.append(
            Gap(
                p.phone_index,
                p.phone_id,
                None if nxt is None else nxt.phone_id,
                mid[k],
                max(duration, mid[k]) if last else mid[k + 1],
                word_final,
                last,
            )
        )
    return gaps


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def gap_features(
    probs: np.ndarray, centres: np.ndarray, gap: Gap, blank_id: int, eps: float = 1e-8
) -> tuple[np.ndarray, int | None]:
    """Feature vector (order of FEATURES) and the predicted inserted class of one gap."""
    sel = (centres >= gap.start) & (centres <= gap.end)
    flags = [float(gap.word_final), float(gap.utterance_edge), gap.end - gap.start]
    if not sel.any():
        return np.array([0.0, 0.0, 0.0, np.log(eps), *flags]), None
    p = probs[sel]
    keep = np.ones(p.shape[1], dtype=bool)
    for c in (blank_id, gap.left_id, gap.right_id):
        if c is not None:
            keep[c] = False
    ids = np.flatnonzero(keep)
    other = p[:, ids]
    best = other.max(axis=1)
    t = int(np.argmax(best))
    cls = int(ids[int(np.argmax(other[t]))])
    feats = [
        float((1.0 - p[:, blank_id]).max()),
        float(best[t]),
        float(_longest_run(other.sum(axis=1) > SUSTAIN_MASS)),
        float(np.log(p[t, cls] + eps) - np.log(p[t, ~keep].max() + eps)),
        *flags,
    ]
    return np.array(feats), cls


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


@dataclass
class LogisticCombiner:
    """L2-regularised logistic regression (Newton steps) on standardised features."""

    l2: float = 1.0
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticCombiner:
        self.mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale = np.where(sd > 0, sd, 1.0)
        Z = np.column_stack([(X - self.mean) / self.scale, np.ones(len(X))])
        w = np.zeros(Z.shape[1])
        reg = np.diag([self.l2] * (Z.shape[1] - 1) + [0.0])
        for _ in range(100):
            q = _sigmoid(Z @ w)
            grad = Z.T @ (q - y) + reg @ w
            hess = (Z.T * (q * (1 - q))) @ Z + reg + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.weights = w
        return self

    def logit(self, X: np.ndarray) -> np.ndarray:
        assert self.weights is not None and self.mean is not None and self.scale is not None
        return np.column_stack([(X - self.mean) / self.scale, np.ones(len(X))]) @ self.weights


def grouped_l2(
    X: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
    folds: int = 5,
    seed: int = 0,
) -> tuple[float, dict[float, float]]:
    """Penalty with the best out-of-fold ROC-AUC, folds made of whole groups (speakers)."""
    uniq = sorted(set(groups))
    np.random.default_rng(seed).shuffle(uniq)
    parts = [set(c) for c in np.array_split(np.array(uniq, dtype=object), min(folds, len(uniq)))]
    g = np.array(groups, dtype=object)
    scores: dict[float, float] = {}
    for l2 in grid:
        oof = np.zeros(len(y))
        for held in parts:
            val = np.isin(g, list(held))
            oof[val] = LogisticCombiner(l2).fit(X[~val], y[~val]).logit(X[val])
        scores[l2] = float(roc_auc(y.astype(int), oof) or 0.0)
    best = max(grid, key=lambda v: (scores[v], v))  # ties: the stronger penalty
    return best, scores


# ---- serving: a fitted combiner applied to one utterance (opt-in, M4Config.insertion_scoring) ----

COMBINER_KIND = "asa_m4_insertion_combiner"
# The Phase 4 combiner may add one more feature: the gap holds an insertion of M4's own
# target/decoded alignment (``find_insertion_candidates``).
ALIGNED_INSERTION = "aligned_insertion"


def load_combiner(path: str | Path) -> tuple[LogisticCombiner, tuple[str, ...]]:
    """Read a fitted combiner JSON: ``{kind, features, mean, scale, weights}``."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read insertion combiner {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("kind") != COMBINER_KIND:
        raise ConfigError(f"{path} is not an {COMBINER_KIND} artifact")
    features = tuple(data.get("features") or ())
    if features not in (FEATURES, (*FEATURES, ALIGNED_INSERTION)):
        raise ConfigError(f"Insertion combiner features must be {FEATURES} (+ {ALIGNED_INSERTION})")
    try:
        mean, scale, weights = (
            np.asarray(data[k], dtype=np.float64) for k in ("mean", "scale", "weights")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Insertion combiner {path} has no numeric mean/scale/weights") from exc
    n = len(features)
    if mean.shape != (n,) or scale.shape != (n,) or weights.shape != (n + 1,):
        raise ConfigError(
            "Insertion combiner mean/scale must have one value per feature, weights one more"
        )
    if not (np.isfinite(mean).all() and np.isfinite(weights).all() and (scale > 0).all()):
        raise ConfigError("Insertion combiner values must be finite with positive scales")
    return LogisticCombiner(float(data.get("l2", 1.0)), mean, scale, weights), features


_COMBINER_LOCK = threading.Lock()
_COMBINER_CACHE: dict[str, tuple[tuple[int, int], tuple[LogisticCombiner, tuple[str, ...]]]] = {}


def cached_combiner(path: str | Path) -> tuple[LogisticCombiner, tuple[str, ...]]:
    """:func:`load_combiner` read once per file version (resolved path, mtime, size).

    The analysis scores every utterance with the same combiner; a changed file is read again.
    Read errors are not cached.
    """
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
    except OSError:
        return load_combiner(path)  # raises the usual ConfigError
    version = (stat.st_mtime_ns, stat.st_size)
    with _COMBINER_LOCK:
        cached = _COMBINER_CACHE.get(str(resolved))
        if cached is not None and cached[0] == version:
            return cached[1]
        loaded = load_combiner(resolved)
        _COMBINER_CACHE[str(resolved)] = (version, loaded)
        return loaded


def score_gaps(
    probs: np.ndarray,
    centres: np.ndarray,
    phones: list[AlignedPhone],
    duration: float,
    blank_id: int,
    combiner: LogisticCombiner,
    features: tuple[str, ...],
    aligned_insertion_gaps: set[int],
) -> list[dict[str, Any]]:
    """Combiner probability of an insertion in every gap of one utterance (uncalibrated)."""
    rows = []
    for gap in gaps_of(phones, duration):
        x, cls = gap_features(probs, centres, gap, blank_id)
        if ALIGNED_INSERTION in features:
            x = np.append(x, float(gap.after_phone_index in aligned_insertion_gaps))
        rows.append(
            {
                "after_phone_index": gap.after_phone_index,
                "start_time": gap.start,
                "end_time": gap.end,
                "insertion_score": float(_sigmoid(combiner.logit(x[None, :]))[0]),
                "predicted_phone_id": cls,
            }
        )
    return rows
