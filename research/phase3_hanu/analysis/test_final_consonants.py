"""Hand-made labels only; no corpus file is read."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import final_consonants as fc

WORDS = [(0.0, 1.0, "cats"), (1.0, 1.2, ""), (1.2, 2.0, "go"), (2.0, 3.0, "book")]
PHONES = [
    (0.0, 0.2, "K"),
    (0.2, 0.5, "AE1"),
    (0.5, 0.7, "T"),
    (0.7, 1.0, "S,sil,D"),
    (1.0, 1.2, "sil"),
    (1.2, 1.5, "G"),
    (1.5, 2.0, "OW1"),
    (2.0, 2.2, "B"),
    (2.2, 2.6, "UH1"),
    (2.6, 2.8, "K"),
    (2.8, 3.0, "sil,AH,A"),
]


def test_last_target_phone_skips_insertions_and_silence():
    assert fc.final_phones(WORDS, PHONES) == [("S", "D"), ("OW", ""), ("K", "")]


def test_groups_count_consonants_stops_and_deletions():
    c = fc.count(fc.final_phones(WORDS, PHONES))
    assert (c["final_consonants"], c["final_stops"], c["final_voiceless_stops"]) == (2, 1, 1)
    assert (c["final_consonants_deleted"], c["final_stops_deleted"]) == (1, 0)


def test_textgrid_reader():
    grid = 'item [1]:\n name = "Phones"\n intervals [1]:\n xmin = 0\n xmax = 0.5\n text = "K,G,S"\n'
    assert fc.tiers(grid) == {"phones": [(0.0, 0.5, "K,G,S")]}
