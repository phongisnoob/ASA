"""The Phase 1 sample is part of the committed plan: these tests pin how it is drawn."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("scipy")

from scripts.xai_v2.phase1_sample import (  # noqa: E402
    PER_SPEAKER,
    detectable_effect,
    draw_sample,
    movable,
)


def _phone(label, margin=0.0):
    return {"label": label, "linear_l18": {"log_margin": margin}}


def _utts():
    good = {0: _phone("correct"), 1: _phone("deletion"), 2: _phone("deletion", float("nan"))}
    utts = [SimpleNamespace(sid=f"{s}{i:02}", speaker=s, phones=good)
            for s in "ab" for i in range(20)]  # fmt: skip
    only_correct = {0: _phone("correct"), 2: _phone("substitution", float("nan"))}
    return [*utts, *(SimpleNamespace(sid=f"a9{i}", speaker="a", phones=only_correct)
                     for i in range(50))]  # fmt: skip


def test_sample_is_balanced_and_skips_unusable_or_seen_utterances():
    seen = {"a00", "b07"}
    sample = draw_sample(_utts(), seen)
    assert [r[0] for r in sample] == ["a"] * PER_SPEAKER + ["b"] * PER_SPEAKER
    sids = {r[1] for r in sample}
    assert len(sids) == 2 * PER_SPEAKER
    assert not sids & seen and not any(s.startswith("a9") for s in sids)
    assert {r[2:] for r in sample} == {(1, 0)}  # the NaN phone is never drawn


def test_sample_does_not_depend_on_input_order():
    assert draw_sample(_utts()[::-1], set()) == draw_sample(_utts(), set())


def test_movable_labels_by_hand():
    rows = [("a", "S", True), ("a", "S", False), ("a", "T", True), ("b", "S", False)]
    m = movable(rows)
    assert (m["cells"], m["phones_in_mixed_cells"], m["errors_in_mixed_cells"]) == (3, 2, 1)
    assert m["expected_share_of_labels_changed"] == pytest.approx(1 / 4)  # 2 cells of 1, p = 1/2


def test_detectable_effect_matches_a_published_table_value():
    assert detectable_effect(34, 0.05) == pytest.approx(0.5, abs=0.01)  # d = 0.5 needs n = 34


def test_speaker_with_few_utterances_gives_all_of_them():
    seen = {f"a{i:02}" for i in range(17)}
    assert sorted(r[1] for r in draw_sample(_utts(), seen) if r[0] == "a") == ["a17", "a18", "a19"]
