from __future__ import annotations

from pathlib import Path

from tools.paper1_text.common import (
    frequency_zipf_values,
    load_cmudict_backend,
    load_config,
    load_passages,
    load_yaml,
    load_spelling_lists,
    phone_base,
    spelling_word_sets,
)
from tools.paper1_text.match_controls import (
    SPECIFIC_REVIEW_REASONS,
    analyze_controls,
    build_candidate_index,
    find_control_candidates,
)
from tools.paper1_text.phonology import group_codes, group_evidence_for_word, labels_for_word

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "paper1_text"
FIXTURES = TOOL_DIR / "tests" / "fixtures"


def context():
    config, config_dir = load_config(TOOL_DIR / "config.yaml")
    spelling_lists = load_spelling_lists(config, config_dir)
    frequencies, source = frequency_zipf_values(FIXTURES / "subtlex.synthetic.csv")
    return load_cmudict_backend(), spelling_lists, frequencies, source


def groups(word, lookup, spelling_lists):
    pronunciations = lookup.lookup(word)
    return set(labels_for_word(word, pronunciations, spelling_lists, lookup))


def test_match_controls_tags_every_requested_group_using_cmudict_and_spelling_lists():
    lookup, spelling_lists, _, _ = context()
    assert "C1" in groups("buzz", lookup, spelling_lists)
    assert "C2_final_stop" in groups("wanted", lookup, spelling_lists)
    assert "C2_ed" in groups("wanted", lookup, spelling_lists)
    for word in ("walked", "played", "lived", "tied", "tried", "stopped"):
        assert "C2_ed" in groups(word, lookup, spelling_lists)
    for word in ("need", "bed", "red", "hundred", "speed"):
        assert "C2_ed" not in groups(word, lookup, spelling_lists)
    assert "C3_final_cluster" in groups("friend", lookup, spelling_lists)
    assert "K1_p_b" in groups("bus", lookup, spelling_lists)
    assert "K1_onset_cluster" in groups("stop", lookup, spelling_lists)
    assert "K1_onset_cluster" in groups("pray", lookup, spelling_lists)
    assert "K1_onset_cluster" in groups("street", lookup, spelling_lists)
    assert "K1_p_b" not in groups("about", lookup, spelling_lists)
    assert "K1_p_b" not in groups("apple", lookup, spelling_lists)
    assert "K2_l_n_lr_r_z" in groups("train", lookup, spelling_lists)
    assert "K3_v_w_s_sh_z_zh" in groups("shine", lookup, spelling_lists)
    assert "K4_th_dh" in groups("thin", lookup, spelling_lists)
    assert "V1_i_ih_u_uh" in groups("sit", lookup, spelling_lists)
    assert "V2_ae_eh_ey_ah_aa" in groups("cat", lookup, spelling_lists)
    assert "V2_ae_eh_ey_ah_aa" in labels_for_word("sample", [["AH1"]], spelling_lists, lookup)
    assert "V2_ae_eh_ey_ah_aa" in labels_for_word("sample", [["AH2"]], spelling_lists, lookup)
    assert "V2_ae_eh_ey_ah_aa" not in labels_for_word("sample", [["AH0"]], spelling_lists, lookup)
    assert "V2_ae_eh_ey_ah_aa" not in groups("the", lookup, spelling_lists)
    assert "V2_ae_eh_ey_ah_aa" not in groups("a", lookup, spelling_lists)
    assert "C4_schwa" in groups("bag", lookup, spelling_lists)
    assert "C4_s" in groups("my", lookup, spelling_lists)
    assert "O1" in groups("knife", lookup, spelling_lists)
    assert "P1_stress" in groups("teacher", lookup, spelling_lists)
    assert "P1_schwa" in groups("about", lookup, spelling_lists)
    assert group_codes(["C4_s"]) == []


def test_c2_ed_excludes_lexical_ed_words_and_keeps_regular_endings():
    lookup, spelling_lists, _, _ = context()
    exceptions = set(load_yaml(TOOL_DIR / "rules.yaml")["lexical_exceptions"]["C2_ed"])
    assert {"shed", "wicked", "ragged", "crooked"} <= exceptions
    for word in exceptions:
        assert "C2_ed" not in groups(word, lookup, spelling_lists)

    expected_endings = {
        "walked": ("T",),
        "stopped": ("T",),
        "tried": ("D",),
        "hoped": ("T",),
        "wanted": ("IH0", "D"),
    }
    for word, ending in expected_endings.items():
        pronunciations = lookup.lookup(word)
        assert "C2_ed" in groups(word, lookup, spelling_lists)
        assert any(
            tuple(phone.upper() for phone in variant[-len(ending) :]) == ending
            for variant in pronunciations
        )
    assert group_codes(["C4_schwa"]) == ["C4"]
    assert group_codes(groups("friend", lookup, spelling_lists)) == [
        "C2",
        "C3",
        "C4",
        "K1",
        "K2",
        "O1",
        "V2",
    ]


def test_group_evidence_reports_positions_and_occurrence_counts_for_target_words():
    lookup, spelling_lists, _, _ = context()
    pray = group_evidence_for_word("pray", lookup.lookup("pray"), spelling_lists, lookup)
    k1 = next(item for item in pray if item["group"] == "K1")
    assert k1["positions"] == {"initial": 1}
    assert k1["occurrence_count"] == 1

    train = group_evidence_for_word("train", lookup.lookup("train"), spelling_lists, lookup)
    k2 = next(item for item in train if item["group"] == "K2")
    assert k2["positions"] == {"medial": 1, "final": 1}
    assert k2["occurrence_count"] == 2


def test_researcher_spelling_lists_and_pending_additions_are_loaded_as_provided():
    _, spelling_lists, _, _ = context()
    silent, hard, proposed = spelling_word_sets(spelling_lists)
    assert {"know", "knife", "wrong", "yacht", "aisle"} <= silent
    assert {"one", "through", "friend", "could", "choir"} <= hard
    assert {"night", "daughter", "wednesday", "cough"} <= proposed
    assert spelling_lists["PROPOSED_EXPANSIONS"]["status"] == "đề xuất, chờ duyệt"


def test_controls_prefer_homophones_and_enforce_zipf_lnr_and_dental_constraints():
    lookup, _, frequencies, _ = context()
    exact, rhyme = build_candidate_index(frequencies, lookup=lookup)
    sign_candidates = find_control_candidates(
        "sign", lookup.lookup("sign"), frequencies, exact, rhyme
    )
    assert sign_candidates
    assert sign_candidates[0]["match_type"] == "homophone"
    assert any(item["candidate_word"] == "sine" for item in sign_candidates)
    assert all(item["zipf"] >= 4.0 for item in sign_candidates)
    assert all(
        item["spelling_ease"] == "not_assessed_no_consistency_metric" for item in sign_candidates
    )
    assert all(item["candidate_word"] != "life" for item in sign_candidates)

    through_candidates = find_control_candidates(
        "through", lookup.lookup("through"), frequencies, exact, rhyme
    )
    for candidate in through_candidates:
        candidate_phones = [
            phone_base(phone)
            for pronunciation in lookup.lookup(candidate["candidate_word"])
            for phone in pronunciation
        ]
        assert not ({"TH", "DH"} & set(candidate_phones))


def test_match_controls_summarizes_d1_budget_and_does_not_select_a_control():
    lookup, spelling_lists, frequencies, source = context()
    rows = load_passages(FIXTURES / "passages.synthetic.csv")
    report = analyze_controls(
        rows,
        frequencies,
        frequency_source=source,
        lookup=lookup,
        spelling_lists=spelling_lists,
        data_label="synthetic",
    )
    assert report["data_label"] == "synthetic"
    assert 63 <= report["summary"]["d1_word_token_count"] <= 195
    assert report["summary"]["d1_word_budget"]["status"] == "in_range"
    assert report["summary"]["outside_8_10_cells"] > 0
    assert "No control word is selected automatically" in report["control_selection_policy"]
    assert "await instructor confirmation" in report["provisional_group_definition_note"]
    sign_row = next(item for item in report["candidate_table"] if item["d1_word"] == "sign")
    assert {"d1_word", "candidate_word", "reviewer_decision"} <= set(sign_row)
    assert sign_row["group_evidence"]
    assert all(
        "positions" in item and "occurrence_count" in item for item in sign_row["group_evidence"]
    )
    assert all(
        "selected" not in candidate and "approved" not in candidate
        for candidate in report["candidate_table"]
    )


def test_special_d1_review_reasons_are_reported():
    assert "weak form" in SPECIFIC_REVIEW_REASONS["could"]
    assert "K4" in SPECIFIC_REVIEW_REASONS["through"]
    assert "C3" in SPECIFIC_REVIEW_REASONS["friend"]
    assert "Zipf" in SPECIFIC_REVIEW_REASONS["queue"]
