"""Donor counting on hand-made tokens."""

import pytest

pytest.importorskip("torch")

from scripts.xai_v2.phase2_inventory import inventory  # noqa: E402


def test_donor_rules():
    good = [("a", f"d{k}", p, "correct", p, 0.1) for k in range(3) for p in ("Z", "S")]
    wrong = [
        ("a", "u1", "Z", "substitution", "S", 0.1),  # usable
        ("a", "u2", "Z", "substitution", "S", 0.2),  # donors too short
        ("a", "d0", "Z", "substitution", "S", 0.1),  # one donor is in its own utterance
        ("b", "u3", "Z", "substitution", "S", 0.1),  # donors are of another speaker
        ("a", "old", "Z", "substitution", "S", 0.1),  # donors exist, utterance seen before
    ]
    r = inventory(good + wrong, {"old"}, {"AA"})
    assert r["labels"] == {"correct": 6, "substitution": 5}
    assert r["with_canonical_donors"] == r["with_realised_donors"] == 2
    b = r["arms"]["b_error_to_correct"]
    assert b["tokens_by_group"] == {"fricative": 1} and b["speakers"] == 1
    assert r["utterances_not_seen_before"] == 6
