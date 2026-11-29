"""Inventory handling, CTC collapse/greedy decoding, sequence alignment (synthetic inputs)."""

import numpy as np
import pytest

from asa_m4.acoustic.ctc_decoder import ctc_collapse, ctc_collapse_with_spans, greedy_decode
from asa_m4.config import SequenceConfig
from asa_m4.diagnosis.sequence_aligner import (
    DecodedToken,
    TargetToken,
    align_sequences,
    edit_cost,
)
from asa_m4.exceptions import InventoryMismatchError
from asa_m4.inventory import PhoneInventory, load_inventory, split_stress
from asa_m4.schemas.m3_input import FrameTiming
from fixtures.synthetic import BLANK, INV

pytestmark = pytest.mark.synthetic


def test_bundled_inventory_shape_and_unverified_marker():
    assert INV.num_classes == 40 and INV.blank_id == 0
    assert sorted(INV.phone_to_id.values()) == list(range(1, 40))
    assert INV.source == "bundled_default_unverified"


@pytest.mark.parametrize(
    "label,expected",
    [("IH1", ("IH", 1)), ("TH", ("TH", None)), ("ah0", ("AH", 0)), ("NG", ("NG", None))],
)
def test_split_stress(label, expected):
    assert split_stress(label) == expected


def test_split_stress_rejects_garbage():
    with pytest.raises(ValueError):
        split_stress("IH11x")


def test_inventory_rejects_duplicate_and_noncontiguous_ids():
    with pytest.raises(InventoryMismatchError):
        PhoneInventory("x", "1", 0, {"AA": 1, "AE": 1})
    with pytest.raises(InventoryMismatchError):
        PhoneInventory("x", "1", 0, {"AA": 1, "AE": 3})
    with pytest.raises(InventoryMismatchError):
        PhoneInventory("x", "1", 0, {"AA": 0, "AE": 1})  # phone collides with blank


def test_load_inventory_accepts_flat_map_with_blank_symbol(tmp_path):
    p = tmp_path / "phone_to_id.json"
    p.write_text('{"<blank>": 0, "AA": 1, "AE": 2}', encoding="utf-8")
    inv = load_inventory(p)
    assert (
        inv.phone_to_id == {"AA": 1, "AE": 2}
        and inv.num_classes == 3
        and inv.source == "phone_to_id.json"
    )


def test_ctc_collapse_prompt_example_keeps_blank_separated_repeats():
    S, IH, NG, K = (INV.phone_id(x) for x in ("S", "IH", "NG", "K"))
    raw = [S, S, BLANK, S, IH, IH, BLANK, NG, K, K]
    assert ctc_collapse(raw, BLANK) == [S, S, IH, NG, K]  # two S tokens, NOT merged


def test_ctc_collapse_merges_adjacent_repeats_and_drops_blank():
    assert ctc_collapse([0, 5, 5, 5, 0, 0, 7, 7], 0) == [5, 7]
    assert ctc_collapse([0, 0, 0], 0) == []


def test_ctc_spans_report_frame_ranges():
    assert ctc_collapse_with_spans([0, 5, 5, 0, 5, 7], 0) == [(5, 1, 2), (5, 4, 4), (7, 5, 5)]


def test_greedy_decode_timestamps_use_frame_intervals():
    # 6 frames of 20 ms: blank, A, A, blank, A, B   (ids 1,1 separated by blank -> two tokens)
    probs = np.full((6, 4), 0.01)
    for t, c in enumerate([0, 1, 1, 0, 1, 2]):
        probs[t, c] = 0.97
    starts = np.arange(6) * 0.02
    timing = FrameTiming("intervals", starts, starts + 0.02, starts + 0.01)
    dec = greedy_decode(probs, timing, 0)
    assert dec.phone_ids.tolist() == [1, 1, 2]
    assert dec.starts.tolist() == pytest.approx([0.02, 0.08, 0.10])
    assert dec.ends.tolist() == pytest.approx([0.06, 0.10, 0.12])
    assert dec.source == "m4_greedy_from_m3_posteriors"


def _targets(phones, step=0.1):
    return [
        TargetToken(i, INV.phone_id(p), p, i, i, 0, i * step, i * step + step)
        for i, p in enumerate(phones)
    ]


def _decoded(phones, step=0.1, offset=0.0):
    return [
        DecodedToken(i, INV.phone_id(p), p, offset + i * step, offset + i * step + step, 0.9)
        for i, p in enumerate(phones)
    ]


def test_alignment_substitution_match_pattern():
    ops = align_sequences(
        _targets(["TH", "IH", "NG", "K"]), _decoded(["S", "IH", "NG", "K"]), SequenceConfig()
    )
    assert [o.op for o in ops] == ["substitution", "match", "match", "match"]
    assert (ops[0].target.phone, ops[0].decoded.phone) == ("TH", "S")


def test_alignment_repeated_phones_deletion_and_insertion():
    cfg = SequenceConfig()
    ops = align_sequences(_targets(["S", "S", "IH"]), _decoded(["S", "IH"]), cfg)
    assert sorted(o.op for o in ops) == ["deletion", "match", "match"]
    ops = align_sequences(_targets(["S", "IH"]), _decoded(["S", "S", "IH"]), cfg)
    assert sorted(o.op for o in ops) == ["insertion", "match", "match"]
    assert edit_cost(ops, cfg) == 1.0


def test_alignment_time_tiebreak_picks_the_temporally_consistent_repeat():
    # target S(0-0.1) S(0.2-0.3); decoded has only ONE S, located at 0.2-0.3 -> first S is deleted
    t = [
        TargetToken(0, INV.phone_id("S"), "S", 0, 0, 0, 0.0, 0.1),
        TargetToken(1, INV.phone_id("S"), "S", 1, 1, 0, 0.2, 0.3),
    ]
    d = [DecodedToken(0, INV.phone_id("S"), "S", 0.2, 0.3, 0.9)]
    ops = align_sequences(t, d, SequenceConfig(time_tiebreak=True))
    dele = [o for o in ops if o.op == "deletion"]
    assert len(dele) == 1 and dele[0].target.seq_index == 0
    # and the mirror case
    d2 = [DecodedToken(0, INV.phone_id("S"), "S", 0.0, 0.1, 0.9)]
    ops2 = align_sequences(t, d2, SequenceConfig(time_tiebreak=True))
    assert [o.target.seq_index for o in ops2 if o.op == "deletion"] == [1]


def test_alignment_empty_sides():
    cfg = SequenceConfig()
    assert [o.op for o in align_sequences(_targets(["K"]), [], cfg)] == ["deletion"]
    assert [o.op for o in align_sequences([], _decoded(["K"]), cfg)] == ["insertion"]
