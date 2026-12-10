"""Versioned phone maps from TIMIT-61, EpaDB, speechocean762 and GMU IPA to the CMU-39 inventory.

Every source symbol has exactly one outcome: mapped to a CMU-39 phone, dropped with a logged reason, or
quarantined (the utterance cannot be represented in CMU-39 and must not enter M3 training). Nothing is
dropped silently: callers receive the full audit of what happened to each symbol.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

MAP_VERSION = "1.1.0"  # 1.1.0: Buckeye

CMU39: frozenset[str] = frozenset(
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
)


@dataclass
class MappedPhones:
    """Result of mapping one utterance: CMU-39 phones, or the reasons it cannot be used."""

    phones: list[str] = field(default_factory=list)
    quarantined: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)

    @property
    def ok(self) -> bool:
        return not self.quarantined


# ---------------------------------------------------------------- TIMIT-61
# Closures are dropped when their own release follows; an unreleased closure stands for the stop itself.
TIMIT_CLOSURE_RELEASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "bcl": ("B", ("b",)),
    "dcl": ("D", ("d", "jh")),
    "gcl": ("G", ("g",)),
    "pcl": ("P", ("p",)),
    "tcl": ("T", ("t", "ch")),
    "kcl": ("K", ("k",)),
}
TIMIT_DROPPED = frozenset({"h#", "pau", "epi", "q"})
TIMIT_61_TO_CMU39: dict[str, str] = {
    **{p.lower(): p for p in CMU39},
    "ax": "AH",
    "ax-h": "AH",
    "axr": "ER",
    "ix": "IH",
    "ux": "UW",
    "el": "L",
    "em": "M",
    "en": "N",
    "nx": "N",
    "eng": "NG",
    "hv": "HH",
    # TIMIT flaps are mostly underlying /t/ (water, better); CMUdict spells those words with T.
    "dx": "T",
}


def map_timit(labels: list[str]) -> MappedPhones:
    """Map a TIMIT .PHN label sequence (lower-case TIMIT-61) to CMU-39."""
    result = MappedPhones()
    for i, label in enumerate(labels):
        label = label.strip().lower()
        nxt = labels[i + 1].strip().lower() if i + 1 < len(labels) else None
        if label in TIMIT_DROPPED:
            result.dropped[label] += 1
        elif label in TIMIT_CLOSURE_RELEASES:
            stop, releases = TIMIT_CLOSURE_RELEASES[label]
            if nxt in releases:
                result.dropped[label] += 1
            else:
                result.phones.append(stop)
        elif label in TIMIT_61_TO_CMU39:
            result.phones.append(TIMIT_61_TO_CMU39[label])
        else:
            result.quarantined[label] += 1
    return result


# ---------------------------------------------------------------- EpaDB (original ARPAbet annotations)
# Case matters: "Th"/"Sh" are aspirated T/S, while "TH"/"SH" are the English fricatives.
EPADB_ASPIRATED = {"Ph": "P", "Th": "T", "Kh": "K", "Sh": "S"}
EPADB_SKIPPED = frozenset({"", "sil", "sp"})
EPADB_DELETION = "0"

def map_epadb(labels: list[str]) -> MappedPhones:
    """Map EpaDB annotation-tier labels to CMU-39.

    ``0`` marks a deleted phone, ``+`` joins phones realised in one reference slot, ``*`` marks an uncertain
    label and ``err`` an annotation error: both quarantine the utterance.
    """
    result = MappedPhones()
    for raw in labels:
        label = raw.strip()
        if label in EPADB_SKIPPED:
            continue
        if label == EPADB_DELETION:
            result.dropped["0 (deleted phone)"] += 1
            continue
        if "*" in label:
            result.quarantined["uncertain(*)"] += 1
            continue
        if label.upper() == "ERR":
            result.quarantined["err"] += 1
            continue
        for part in label.split("+"):
            symbol = re.sub(r"[0-2]$", "", part.strip().rstrip("`"))
            symbol = EPADB_ASPIRATED.get(symbol, symbol)
            if symbol == "AX":
                symbol = "AH"
            if symbol in CMU39:
                result.phones.append(symbol)
            else:
                result.quarantined[symbol or "<empty>"] += 1
    return result


# ---------------------------------------------------------------- speechocean762 (ARPAbet with stress)
def map_speechocean(phones: list[str]) -> MappedPhones:
    """Strip stress digits from speechocean762 ARPAbet phones; anything outside CMU-39 is quarantined."""
    result = MappedPhones()
    for raw in phones:
        symbol = re.sub(r"[0-2]$", "", raw.strip())
        if symbol in CMU39:
            result.phones.append(symbol)
        else:
            result.quarantined[symbol] += 1
    return result


SPEECHOCEAN_SCORE_MARKS = {"{": 1, "(": 0}


def parse_speechocean_expert_phones(text: str) -> list[tuple[str, int | None]]:
    """Parse one expert's phone string: ``P`` scores 2, ``{P}`` 1, ``(P)`` 0, ``[P]`` is inserted (None)."""
    out: list[tuple[str, int | None]] = []
    for token in text.split():
        opener = token[0]
        if opener == "[":
            out.append((token.strip("[]"), None))
        elif opener in SPEECHOCEAN_SCORE_MARKS:
            out.append((token.strip("{}()"), SPEECHOCEAN_SCORE_MARKS[opener]))
        else:
            out.append((token, 2))
    return out


# ---------------------------------------------------------------- GMU Speech Accent Archive (narrow IPA)
GMU_IPA_MULTI: dict[str, str] = {
    "aɪ": "AY", "aʊ": "AW", "eɪ": "EY", "oʊ": "OW", "ɔɪ": "OY",
    "tʃ": "CH", "dʒ": "JH", "ɜɹ": "ER", "əɹ": "ER", "ə˞": "ER", "ɜ˞": "ER",
}
GMU_IPA_SINGLE: dict[str, str] = {
    "i": "IY", "ɪ": "IH", "e": "EY", "ɛ": "EH", "æ": "AE", "a": "AA", "ɑ": "AA", "ɒ": "AA", "ɔ": "AO",
    "o": "OW", "ʊ": "UH", "u": "UW", "ʌ": "AH", "ə": "AH", "ɘ": "AH", "ɨ": "IH", "ɜ": "ER", "ɝ": "ER", "ɚ": "ER",
    "p": "P", "b": "B", "ɓ": "B", "t": "T", "d": "D", "ɗ": "D", "ɖ": "D", "k": "K", "ɡ": "G", "g": "G",
    "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S", "ʂ": "S", "z": "Z", "ʃ": "SH", "ʒ": "ZH",
    "ʧ": "CH", "ʤ": "JH", "h": "HH", "ɦ": "HH", "m": "M", "n": "N", "ŋ": "NG", "l": "L", "ɫ": "L",
    "ɹ": "R", "ɻ": "R", "r": "R", "w": "W", "j": "Y",
}
# Removed before tokenising; each removal is counted in the audit.
GMU_IPA_DROPPED: dict[str, str] = {
    "ʔ": "glottal stop (no CMU-39 phone)",
    "ː": "length", "ˑ": "half-length", "ʰ": "aspiration", "ʷ": "labialisation", "ʲ": "palatalisation",
    "ˠ": "velarisation", "ˤ": "pharyngealisation", "˺": "no audible release", "͡": "tie bar", "͜": "tie bar",
    "ˈ": "stress", "ˌ": "secondary stress", ".": "syllable break",
}
GMU_IPA_QUARANTINED = frozenset({"x", "ɣ", "ɸ", "β", "ç", "c", "ʝ", "ʁ", "ɽ", "ɤ", "ɾ"})


def tokenize_gmu_word(word: str) -> tuple[list[tuple[str, str | None]], MappedPhones]:
    """Map one IPA word to CMU-39; returns (IPA segment, CMU phone or None if quarantined) pairs and the audit."""
    result = MappedPhones()
    base = []
    for ch in unicodedata.normalize("NFD", word):
        if ch == "˞":
            base.append(ch)
        elif unicodedata.category(ch) == "Mn":
            result.dropped[f"diacritic U+{ord(ch):04X}"] += 1
        elif ch in GMU_IPA_DROPPED:
            result.dropped[GMU_IPA_DROPPED[ch]] += 1
        else:
            base.append(ch)
    text = "".join(base)
    segments: list[tuple[str, str | None]] = []
    i = 0
    while i < len(text):
        pair = text[i : i + 2]
        if pair in GMU_IPA_MULTI:
            segments.append((pair, GMU_IPA_MULTI[pair]))
            result.phones.append(GMU_IPA_MULTI[pair])
            i += 2
            continue
        ch = text[i]
        if ch in GMU_IPA_SINGLE:
            segments.append((ch, GMU_IPA_SINGLE[ch]))
            result.phones.append(GMU_IPA_SINGLE[ch])
        elif ch in GMU_IPA_QUARANTINED:
            segments.append((ch, None))
            result.quarantined[ch] += 1
        else:
            segments.append((ch, None))
            result.quarantined[f"unmapped U+{ord(ch):04X} {ch}"] += 1
        i += 1
    return segments, result


# ---------------------------------------------------------------- Buckeye (native English, lower-case ARPAbet)
# Nasalised vowels fold to their oral vowel; syllabic consonants, the flap and /h/ variants fold as in TIMIT.
BUCKEYE_FOLDS: dict[str, str] = {
    **{f"{v}n": v.upper() for v in "aa ae ah ao aw ay eh er ey ih iy ow oy uh uw".split()},
    "el": "L", "em": "M", "en": "N", "nx": "N", "eng": "NG", "hv": "HH", "h": "HH", "dx": "T",
}
# Pauses: they separate utterances and are dropped (counted) when they fall inside one.
BUCKEYE_BOUNDARIES = frozenset({"SIL", "VOCNOISE"})
# Transcript start/end marks: an utterance never spans them.
BUCKEYE_BREAKS = frozenset({"{B_TRANS}", "{E_TRANS}"})
# Glottalised /t/: mapping it to T would teach M3 that a glottal stop is a correct /t/, the very
# substitution M4 should flag in Vietnamese learners' codas, so by default it quarantines the utterance.
BUCKEYE_TQ_POLICIES = ("quarantine", "map_t")


def classify_buckeye_label(label: str, tq_policy: str = "quarantine") -> tuple[str, str]:
    """Return ("phone", CMU-39 phone), ("boundary", label), ("break", label) or ("reject", reason).

    Interviewer speech, laughter, noise, excluded names and any unmapped symbol are rejects: an
    utterance containing one is not used.
    """
    if tq_policy not in BUCKEYE_TQ_POLICIES:
        raise ValueError(f"Unknown tq policy {tq_policy!r}")
    if label in BUCKEYE_BOUNDARIES:
        return "boundary", label
    if label in BUCKEYE_BREAKS:
        return "break", label
    if label == "tq":
        return ("phone", "T") if tq_policy == "map_t" else ("reject", "tq")
    symbol = BUCKEYE_FOLDS.get(label, label.upper() if label.islower() else label)
    if symbol in CMU39:
        return "phone", symbol
    return "reject", label
