"""Paper #1's provisional pronunciation-based error-group tagging."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from tools.paper1_text.common import (
    load_cmudict_backend,
    lookup_pronunciations,
    phone_base,
    regular_past_exceptions,
    spelling_word_sets,
)

STOP_PHONES = {"P", "B", "T", "D", "K", "G"}
VOWEL_PHONES = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}
LNRZ_PHONES = {"L", "N", "R", "Z"}
K3_PHONES = {"V", "W", "S", "SH", "Z", "ZH"}
TH_PHONES = {"TH", "DH"}
V1_PHONES = {"IY", "IH", "UW", "UH"}
V2_PHONES = {"AE", "EH", "EY", "AA"}
V2_STRESSED_AH = {"AH1", "AH2"}
V2_WEAK_FUNCTION_WORDS = {"a", "the"}
POSITIONS = ("initial", "medial", "final")

PROVISIONAL_DEFINITION_NOTE = (
    "C4_schwa, C4_s, O1, P1_stress, and P1_schwa use the researcher's temporary definitions "
    "and await instructor confirmation."
)


def base_sequence(pronunciation: Iterable[str]) -> list[str]:
    return [phone_base(phone) for phone in pronunciation]


def _regular_past_stems(word: str) -> set[str]:
    """Return regular past/participle spelling candidates, including common spelling changes."""
    normalized = word.casefold()
    stems: set[str] = set()
    if normalized.endswith("ied") and len(normalized) > 4:
        stems.add(normalized[:-3] + "y")
    if normalized.endswith("ed"):
        stem = normalized[:-2]
        if len(stem) >= 3:
            stems.add(stem)
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
                stems.add(stem[:-1])
    if normalized.endswith("d"):
        stem = normalized[:-1]
        # A final-e base normally takes just -d (live -> lived). The short "nee"
        # spelling is excluded so the lexical base "need" is not mistaken for an inflection.
        plausible_final_e = (
            stem.endswith("e") and len(stem) >= 3 and not (stem.endswith("ee") and len(stem) < 4)
        )
        if plausible_final_e:
            stems.add(stem)
    return stems


def _has_regular_past_ending(pronunciation: Iterable[str]) -> bool:
    phones = [str(phone).upper() for phone in pronunciation]
    return bool(phones) and (
        phones[-1] in {"T", "D"} or (len(phones) >= 2 and phones[-2:] == ["IH0", "D"])
    )


def _is_regular_past_or_participle(
    word: str,
    pronunciations: list[list[str]],
    lookup: Any,
) -> bool:
    if word.casefold() in regular_past_exceptions():
        return False
    if not any(_has_regular_past_ending(variant) for variant in pronunciations):
        return False
    return any(lookup_pronunciations(stem, lookup) for stem in _regular_past_stems(word))


def labels_for_word(
    word: str,
    pronunciations: list[list[str]],
    spelling_lists: dict[str, Any],
    lookup: Any | None = None,
) -> list[str]:
    """Return every target group evidenced by spelling or a CMUdict pronunciation."""
    silent_words, hard_words, _proposed_words = spelling_word_sets(spelling_lists)
    labels: set[str] = set()
    variants = [base_sequence(variant) for variant in pronunciations]

    if word.casefold() in silent_words | hard_words:
        labels.add("O1")
    if pronunciations and _is_regular_past_or_participle(
        word, pronunciations, lookup or load_cmudict_backend()
    ):
        labels.add("C2_ed")

    for raw_phones, phones in zip(pronunciations, variants, strict=True):
        if not phones:
            continue
        if phones[-1] in {"S", "Z"}:
            labels.add("C1")
        if phones[-1] in STOP_PHONES:
            labels.add("C2_final_stop")

        last_vowel = max((i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), default=-1)
        if sum(phone not in VOWEL_PHONES for phone in phones[last_vowel + 1 :]) >= 2:
            labels.add("C3_final_cluster")

        first_vowel = next(
            (i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), len(phones)
        )
        if phones[0] in {"P", "B"}:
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
        if word.casefold() not in V2_WEAK_FUNCTION_WORDS and any(
            phone_base(phone) in V2_PHONES or str(phone).upper() in V2_STRESSED_AH
            for phone in raw_phones
        ):
            labels.add("V2_ae_eh_ey_ah_aa")

        if phones[-1] in STOP_PHONES:
            labels.add("C4_schwa")
        if phones[-1] not in {"S", "Z"}:
            labels.add("C4_s")
        if sum(phone in VOWEL_PHONES for phone in phones) >= 2:
            labels.add("P1_stress")
        if any(str(phone).upper() in {"AH0", "ER0"} for phone in raw_phones):
            labels.add("P1_schwa")

    return sorted(labels)


def variants_with_stress(pronunciations: list[list[str]]) -> list[str]:
    return [phone.upper() for variant in pronunciations for phone in variant]


def group_codes(labels: Iterable[str]) -> list[str]:
    """Collapse implementation sublabels; C4_s is deliberately excluded from coverage."""
    groups: set[str] = set()
    for label in labels:
        if label.startswith("C1"):
            groups.add("C1")
        elif label.startswith("C2"):
            groups.add("C2")
        elif label.startswith("C3"):
            groups.add("C3")
        elif label == "C4_schwa":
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


def _position(index: int, length: int) -> str:
    if index == 0:
        return "initial"
    if index == length - 1:
        return "final"
    return "medial"


def group_evidence_for_word(
    word: str,
    pronunciations: list[list[str]],
    spelling_lists: dict[str, Any],
    lookup: Any | None = None,
) -> list[dict[str, Any]]:
    """Group positions and counts for one word token; variants are unioned, not double-counted."""
    backend = lookup or load_cmudict_backend()
    labels = labels_for_word(word, pronunciations, spelling_lists, backend)
    if not labels:
        return []

    per_group: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    regular_past = "C2_ed" in labels
    for raw_variant in pronunciations:
        phones = base_sequence(raw_variant)
        if not phones:
            continue
        first_vowel = next(
            (i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), len(phones)
        )
        last_vowel = max((i for i, phone in enumerate(phones) if phone in VOWEL_PHONES), default=-1)
        trailing = [i for i in range(last_vowel + 1, len(phones)) if phones[i] not in VOWEL_PHONES]

        if phones[-1] in {"S", "Z"}:
            per_group["C1"]["final"] = max(per_group["C1"]["final"], 1)
        if phones[-1] in STOP_PHONES:
            per_group["C2"]["final"] = max(per_group["C2"]["final"], 1)
            per_group["C4"]["final"] = max(per_group["C4"]["final"], 1)
        if regular_past:
            per_group["C2"]["final"] = max(per_group["C2"]["final"], 1)
        if len(trailing) >= 2:
            per_group["C3"]["final"] = max(per_group["C3"]["final"], len(trailing))

        onset_cluster = first_vowel >= 2
        if phones[0] in {"P", "B"} or onset_cluster:
            per_group["K1"]["initial"] = max(per_group["K1"]["initial"], 1)

        for index, phone in enumerate(phones):
            position = _position(index, len(phones))
            if phone in LNRZ_PHONES:
                per_group["K2"][position] += 1
            if phone in K3_PHONES:
                per_group["K3"][position] += 1
            if phone in TH_PHONES:
                per_group["K4"][position] += 1
            if phone in V1_PHONES:
                per_group["V1"][position] += 1
            raw_phone = str(raw_variant[index]).upper()
            if word.casefold() not in V2_WEAK_FUNCTION_WORDS and (
                phone in V2_PHONES or raw_phone in V2_STRESSED_AH
            ):
                per_group["V2"][position] += 1
            if phone in VOWEL_PHONES and raw_phone[-1:] in {"1", "2"}:
                per_group["P1"][position] += 1
            if raw_phone in {"AH0", "ER0"}:
                per_group["P1"][position] += 1

    if "O1" in labels:
        per_group["O1"]["whole_word"] = 1

    output: list[dict[str, Any]] = []
    label_groups: dict[str, list[str]] = {group: [] for group in group_codes(labels)}
    for label in labels:
        for group in label_groups:
            if (group == "C4" and label == "C4_schwa") or (
                group != "C4" and label.startswith(group)
            ):
                label_groups[group].append(label)
    for group in group_codes(labels):
        positions = {
            name: per_group[group][name]
            for name in (*POSITIONS, "whole_word")
            if per_group[group][name]
        }
        output.append(
            {
                "group": group,
                "labels": sorted(label_groups.get(group, [])),
                "positions": positions,
                "occurrence_count": sum(positions.values()),
            }
        )
    return output


def sentence_groups(
    text: str,
    lookup: Any,
    spelling_lists: dict[str, Any],
    tokenize: Any,
) -> set[str]:
    groups: set[str] = set()
    for word in tokenize(text):
        pronunciations = lookup_pronunciations(word, lookup)
        groups.update(group_codes(labels_for_word(word, pronunciations, spelling_lists, lookup)))
    return groups
