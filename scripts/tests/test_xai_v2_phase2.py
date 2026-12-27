"""Phase 2 code on invented emissions and signals. No speech and no trained weights."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.xai_v2 import phase2_judges as ju  # noqa: E402


def _emission(symbols: list[str], strong: float = 0.9) -> torch.Tensor:
    """One frame of every symbol set, a blank between them."""
    n = 1 + len(ju.NAMES)
    e = torch.full((2 * len(symbols) + 1, n), (1 - strong) / (n - 1), dtype=torch.double)
    for t in range(len(e)):
        e[t, 0 if t % 2 == 0 else 1 + ju.NAMES.index(symbols[t // 2])] = strong
    return e.log()


def test_every_phone_has_symbols_and_the_cmu_set_is_complete():
    from scripts.xai.adapters import PHONE_TO_ID  # the inventory of the detectors

    assert set(ju.PHONES) == {p for p in PHONE_TO_ID if p.isalpha() and p.isupper()}
    for says in ju.SAYS.values():
        assert all(n in ju.SETS for s in says for n in s.split())


def test_scores_equal_a_sum_over_all_paths():
    e = _emission(["s", "ih"], 0.6)
    got = ju.sequence_scores(e, ["S", "IH"], 0)[ju.PHONES.index("Z")]
    z, i = 1 + ju.NAMES.index("z"), 1 + ju.NAMES.index("ih")
    total = 0.0
    for path in itertools.product((0, z, i), repeat=len(e)):
        squeezed = [k for n, k in enumerate(path) if k and (n == 0 or k != path[n - 1])]
        if squeezed == [z, i]:
            total += float(np.exp(sum(e[t, k].item() for t, k in enumerate(path))))
    assert got == pytest.approx(np.log(total), abs=1e-9)


def test_the_judge_hears_the_phone_that_is_there():
    e = _emission(["th", "ih", "s"])
    s = ju.sequence_scores(e, ["S", "IH", "S"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "TH"
    assert ju.PHONES[int(np.argmax(ju.sequence_scores(e, ["TH", "IH", "Z"], 2)))] == "S"
    # a diphthong heard as two symbols
    s = ju.sequence_scores(_emission(["a", "ih", "t"]), ["AA", "T"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "AY"


def test_symbols_are_summed_and_missing_ones_get_the_floor():
    p = torch.tensor([[0.5, 0.2, 0.3]]).log()
    e = ju.group_symbols(p, {"_": 0, "s": 1, "sː": 2}, 0)
    assert e[0, 0].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("s")].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("z")].item() == ju.FLOOR


def test_best_threshold():
    assert 1 < ju.best_threshold(np.array([2.0, 3, 4]), np.array([-1.0, 0, 1])) < 2
