import numpy as np

from asa_m4.detection.insertion_scorer import (
    FEATURES,
    AlignedPhone,
    LogisticCombiner,
    gap_features,
    gaps_of,
    grouped_l2,
)

BLANK = 0


def _phones():
    # word 0: phones 0, 1; word 1: phone 2
    return [
        AlignedPhone(0, 5, 0.10, 0.30, 0),
        AlignedPhone(1, 6, 0.30, 0.50, 0),
        AlignedPhone(2, 7, 0.60, 0.80, 1),
    ]


def _posteriors(n=50, spike=None):
    """Blank everywhere, neighbour spikes at the phone centres, optional extra class spike."""
    p = np.full((n, 10), 1e-4)
    p[:, BLANK] = 1.0
    for t, c in ((10, 5), (20, 6), (35, 7)):
        p[t] = 1e-4
        p[t, c] = 1.0
    if spike is not None:
        t, c = spike
        p[t] = 1e-4
        p[t, c] = 1.0
    p /= p.sum(axis=1, keepdims=True)
    centres = 0.02 * np.arange(n) + 0.0125
    return p, centres


def test_gaps_cover_initial_between_and_final_with_word_flags():
    gaps = gaps_of(_phones(), duration=1.0)
    assert [g.after_phone_index for g in gaps] == [-1, 0, 1, 2]
    assert gaps[0].start == 0.0 and gaps[0].utterance_edge
    assert (gaps[1].left_id, gaps[1].right_id) == (5, 6) and not gaps[1].word_final
    assert gaps[2].word_final and not gaps[2].utterance_edge  # word boundary
    assert gaps[3].utterance_edge and gaps[3].end == 1.0 and gaps[3].right_id is None
    assert abs(gaps[1].start - 0.20) < 1e-9 and abs(gaps[1].end - 0.40) < 1e-9


def test_neighbour_spikes_are_not_insertion_evidence():
    p, c = _posteriors()
    gap = gaps_of(_phones(), 1.0)[1]
    f, _ = gap_features(p, c, gap, BLANK)
    feats = dict(zip(FEATURES, f, strict=True))
    assert feats["peak_nonblank"] > 0.99  # the neighbours themselves
    assert feats["peak_insert"] < 0.01
    assert feats["sustained_frames"] == 0
    assert feats["log_odds"] < -5


def test_extra_phone_between_neighbours_is_found():
    p, c = _posteriors(spike=(15, 3))  # 0.3125 s, inside gap 0 -> 1
    gap = gaps_of(_phones(), 1.0)[1]
    f, cls = gap_features(p, c, gap, BLANK)
    feats = dict(zip(FEATURES, f, strict=True))
    assert cls == 3
    assert feats["peak_insert"] > 0.99 and feats["sustained_frames"] == 1
    assert feats["log_odds"] > 5


def test_empty_window_gives_neutral_features():
    p, c = _posteriors()
    gap = gaps_of([AlignedPhone(0, 5, 0.0, 0.0, 0)], 0.0)[0]
    f, cls = gap_features(p, c, gap, BLANK)
    assert cls is None and f[1] == 0.0


def test_logistic_combiner_separates_and_grouped_l2_is_deterministic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.normal(size=400) > 0).astype(float)
    groups = [f"s{i % 8}" for i in range(400)]
    z = LogisticCombiner(1.0).fit(X, y).logit(X)
    assert ((z > 0) == (y == 1)).mean() > 0.9
    a = grouped_l2(X, y, groups)
    b = grouped_l2(X, y, groups)
    assert a == b and a[1][a[0]] > 0.9
