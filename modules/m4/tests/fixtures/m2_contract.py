"""M2 v1.0 CONTRACT-STYLE fixture.

What this is
------------
A small M2-shaped record built from the structural facts about the real ASA M2 v1.0 output that
were supplied with the M4 integration-fix task:

* ``canonical_phones`` items: ``index, word_index, token, variant_id, base_phone, phone_id,
  stress`` (+ optional ``ipa_display``, ``selection_method``);
* ``tokens`` are dictionaries; ``word_alignments`` items carry ``label``;
* ``phone_alignments`` items: the fields listed in the M2 data contract (phone + silence roles);
* informational quality flags, ``alignment_metadata`` and the audio hash nested at
  ``provenance.inputs.audio.sha256``;
* the one concrete real value given: ``DH`` has ``phone_id`` 10 and the blank id is 0.

What this is NOT
----------------
* NOT a copy of a real ``S001.json`` (the real M2 files were not accessible when this was written);
* NOT an M3 prediction and NOT an MDD evaluation.  The companion M3 evidence used by tests is a
  separate, clearly SYNTHETIC object (``fixtures.synthetic.m3_from_m2``).

Everything that is a guess is listed in ``PLACEHOLDERS`` so nothing here can be mistaken for
verified M2 behaviour.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

from asa_m4.inventory import load_inventory

FIXTURE_NOTE = (
    "M2 v1.0 CONTRACT-STYLE FIXTURE built from the task description; not a real M2 output, "
    "not an M3 prediction, not an MDD evaluation."
)
PLACEHOLDERS = (
    "variant_id and selection_method VALUES are placeholders (only the key names were given)",
    "key names INSIDE tokens[] dictionaries are not given by the task: 'index'/'token' are used",
    "canonical_target_phone in phone_alignments is the base label with a separate stress field",
    "interval times, the audio hash value and the ipa_display strings are invented here",
)
#: the single concrete phone id given in the task text for the real M2 inventory
REAL_M2_ANCHOR = {"DH": 10}

_INV = load_inventory(None)
SAMPLE_ID = "S001"
SPEAKER_ID = "SPK_HQTV"
REFERENCE_TEXT = "There was a change now"
AUDIO_SHA256 = hashlib.sha256(b"contract-style-fixture-audio-S001").hexdigest()

# (token, [(base_phone, stress)], word-level ipa strings)
WORDS: list[tuple[str, list[tuple[str, int | None]]]] = [
    ("there", [("DH", None), ("EH", 1), ("R", None)]),
    ("was", [("W", None), ("AA", 1), ("Z", None)]),
    ("a", [("AH", 0)]),
    ("change", [("CH", None), ("EY", 1), ("N", None), ("JH", None)]),
    ("now", [("N", None), ("AW", 1)]),
]
_IPA = {"DH": "ð", "EH": "ɛ", "R": "ɹ", "W": "w", "AA": "ɑ", "Z": "z", "AH": "ə",
        "CH": "tʃ", "EY": "eɪ", "N": "n", "JH": "dʒ", "AW": "aʊ"}  # fmt: skip
PHONE_DUR = 0.09
N_PHONES = sum(len(p) for _, p in WORDS)  # 13


def _silence(interval_index: int, start: float, end: float, label: str) -> dict[str, Any]:
    return {
        "phone_index": None, "interval_index": interval_index, "word_index": None,
        "aligned_label": label, "label_role": "silence", "aligned_base_phone": None,
        "aligned_phone_id": None, "canonical_phone_index": None,
        "canonical_target_phone": None, "canonical_target_stress": None,
        "start_time": round(start, 6), "end_time": round(end, 6), "source_tier": "phones",
        "realized_phone": None, "realized_phone_status": "not_determined_by_forced_alignment",
    }  # fmt: skip


def build_m2_contract_record() -> dict[str, Any]:
    canonical: list[dict[str, Any]] = []
    tokens: list[dict[str, Any]] = []
    word_alignments: list[dict[str, Any]] = []
    phone_alignments: list[dict[str, Any]] = []

    t, interval_i, phone_i, canon_i = 0.0, 0, 0, 0
    phone_alignments.append(_silence(interval_i, t, t + 0.10, ""))
    interval_i += 1
    t += 0.10
    for w_i, (token, phones) in enumerate(WORDS):
        tokens.append({"index": w_i, "token": token})
        w_start = t
        for base, stress in phones:
            pid = _INV.phone_to_id[base]
            canonical.append({
                "index": canon_i, "word_index": w_i, "token": token,
                "variant_id": f"cmudict:{token}:1", "base_phone": base, "phone_id": pid,
                "stress": stress, "ipa_display": _IPA[base], "selection_method": "single_variant",
            })  # fmt: skip
            label = f"{base}{stress}" if stress is not None else base
            phone_alignments.append({
                "phone_index": phone_i, "interval_index": interval_i, "word_index": w_i,
                "aligned_label": label, "label_role": "phone", "aligned_base_phone": base,
                "aligned_phone_id": pid, "canonical_phone_index": canon_i,
                "canonical_target_phone": base, "canonical_target_stress": stress,
                "start_time": round(t, 6), "end_time": round(t + PHONE_DUR, 6),
                "source_tier": "phones", "realized_phone": None,
                "realized_phone_status": "not_determined_by_forced_alignment",
            })  # fmt: skip
            t += PHONE_DUR
            interval_i += 1
            phone_i += 1
            canon_i += 1
        word_alignments.append(
            {
                "word_index": w_i,
                "label": token,
                "start_time": round(w_start, 6),
                "end_time": round(t, 6),
            }
        )
        if token == "was":  # an interior short pause between words 2 and 3
            phone_alignments.append(_silence(interval_i, t, t + 0.06, "sp"))
            interval_i += 1
            t += 0.06
    phone_alignments.append(_silence(interval_i, t, t + 0.10, ""))

    return {
        "schema_version": "1.0",
        "sample_id": SAMPLE_ID,
        "speaker_id": SPEAKER_ID,
        "reference_text": REFERENCE_TEXT,
        "human_verbatim": None,
        "g2p_input_field": "reference_text",
        "normalization": {},
        "tokens": tokens,
        "canonical_phones": canonical,
        "word_alignments": word_alignments,
        "phone_alignments": phone_alignments,
        "alignment_metadata": {"status": "success", "qc_summary": {"n_words": len(WORDS)}},
        "quality_flags": [
            {
                "code": "variant_unselected",
                "severity": "info",
                "message": "informational: more than one pronunciation variant existed",
            }
        ],  # fmt: skip
        "provenance": {
            "inputs": {"audio": {"sha256": AUDIO_SHA256}},
            "fixture_note": FIXTURE_NOTE,
        },
    }


def fresh() -> dict[str, Any]:
    return copy.deepcopy(build_m2_contract_record())
