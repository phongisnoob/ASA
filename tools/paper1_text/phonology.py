"""Paper #1's provisional pronunciation-based error-group tagging."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tools.paper1_text.common import phone_base, spelling_word_sets

STOP_PHONES = {"P", "B", "T", "D", "K", "G"}
VOWEL_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
}
LNRZ_PHONES = {"L", "N", "R", "Z"}
K3_PHONES = {"V", "W", "S", "SH", "Z", "ZH"}
TH_PHONES = {"TH", "DH"}
V1_PHONES = {"IY", "IH", "UW", "UH"}
V2_PHONES = {"AE", "EH", "EY", "AH", "AA"}

PROVISIONAL_DEFINITION_NOTE = (
    "C4_schwa, C4_s, O1, P1_stress, and P1_schwa use the researcher's temporary definitions "
    "and await instructor confirmation."
)


def base_sequence(pronunciation: Iterable[str]) -> list[str]:
    return [phone_base(phone) for phone in pronunciation]


def labels_for_word(
    word: str,
    pronunciations: list[list[str]],
    spelling_lists: dict[str, Any],
) -> list[str]:
    """Return every target group evidenced by spelling or a CMUdict pronunciation."""
    silent_words, hard_words, _proposed_words = spelling_word_sets(spelling_lists)
    labels: set[str] = set()
    variants = [base_sequence(variant) for variant in pronunciations]

    if word.casefold() in silent_words | hard_words:
        labels.add("O1")

    for phones in variants:
        if not phones:
            continue
        if phones[-1] in {"S", "Z"}:
            labels.add("C1")
        if phones[-1] in STOP_PHONES:
            labels.add("C2_final_stop")
        if word.casefold().endswith("ed"):
            labels.add("C2_ed")

        last_vowel = max((i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), default=-1)
        if sum(phone not in VOWEL_PHONES for phone in phones[last_vowel + 1 :]) >= 2:
            labels.add("C3_final_cluster")

        first_vowel = next((i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), len(phones))
        if set(phones) & {"P", "B"}:
            labels.add("K1_p_b")
        if sum(phone not in VOWEL_PHONES for phone in phones[:first_vowel]) >= 2:
            labels.add("K1_onset_cluster")

        if set(phones) & LNRZ_PHONES:
            labels.add("K2_l_n_lr_r_z")
        if set(phones) & K3_PHONES:
            labels.add("K3_v_w_s_sh_z_zh")
        if set(phones) & TH_PHONES:
            labels.add("K4_th_dh")
        if set(phones) & V1_PHONES:
            labels.add("V1_i_ih_u_uh")
        if set(phones) & V2_PHONES:
            labels.add("V2_ae_eh_ey_ah_aa")

        if phones[-1] in STOP_PHONES:
            labels.add("C4_schwa")
        if phones[-1] not in {"S", "Z"}:
            labels.add("C4_s")
        if sum(phone in VOWEL_PHONES for phone in phones) >= 2:
            labels.add("P1_stress")
        if any(phone in {"AH0", "ER0"} for phone in variants_with_stress(pronunciations)):
            labels.add("P1_schwa")

    return sorted(labels)


def variants_with_stress(pronunciations: list[list[str]]) -> list[str]:
    return [phone.upper() for variant in pronunciations for phone in variant]


def group_codes(labels: Iterable[str]) -> list[str]:
    """Collapse implementation sublabels to the study's broad group names."""
    groups: set[str] = set()
    for label in labels:
        if label.startswith("C1"):
            groups.add("C1")
        elif label.startswith("C2"):
            groups.add("C2")
        elif label.startswith("C3"):
            groups.add("C3")
        elif label.startswith("C4"):
            groups.add("C4")
        elif label.startswith("K1"):
            groups.add("K1")
        elif label.startswith("K2"):
            groups.add("K2")
        elif label.startswith("K3"):
            groups.add("K3")
        elif label.startswith("K4"):
            groups.add("K4")
        elif label.startswith("V1"):
            groups.add("V1")
        elif label.startswith("V2"):
            groups.add("V2")
        elif label == "O1":
            groups.add("O1")
        elif label.startswith("P1"):
            groups.add("P1")
    return sorted(groups)


def sentence_groups(
    text: str,
    lookup: Any,
    spelling_lists: dict[str, Any],
    tokenize: Any,
) -> set[str]:
    groups: set[str] = set()
    for word in tokenize(text):
        pronunciations = lookup(word)
        groups.update(group_codes(labels_for_word(word, pronunciations, spelling_lists)))
    return groups
