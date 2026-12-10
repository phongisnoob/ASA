"""One-utterance PER wiring check beside an L2-ARCTIC manual annotation (not evaluation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.module_roots import make_importable

from .core import (
    M2_SRC,
    M4_ROOT,
)


def l2arctic_per_check(audio_path: Path, decoded_phones: list[str]) -> dict[str, Any]:
    """Compute a one-utterance wiring PER only beside an L2-ARCTIC manual tier."""
    audio_path = audio_path.resolve()
    if audio_path.parent.name.casefold() != "wav":
        return {
            "status": "not_applicable",
            "reason": (
                "input is not under a speaker/wav directory with a sibling annotation directory"
            ),
            "synthetic": False,
        }
    speaker_root = audio_path.parent.parent
    annotation_path = speaker_root / "annotation" / f"{audio_path.stem}.TextGrid"
    if not annotation_path.is_file():
        return {
            "status": "not_applicable",
            "reason": f"matching manual TextGrid not found: {annotation_path}",
            "synthetic": False,
        }

    synthetic = speaker_root.name.upper().startswith(
        "SYNTHETIC"
    ) or annotation_path.name.upper().startswith("SYNTHETIC")
    make_importable("m3")
    try:
        from asa_m3.annotations import parse_manual_phone_label
        from asa_m3.inventory import PhoneInventory
        from asa_m3.metrics import align_counts
        from asa_m3.textgrid import parse_textgrid

        inventory = PhoneInventory.load(
            M2_SRC / "asa_m2" / "resources" / "phone_to_id.json",
            M2_SRC / "asa_m2" / "resources" / "id_to_phone.json",
            M2_SRC / "asa_m2" / "resources" / "phoneme_inventory.json",
            M4_ROOT / "src" / "asa_m4" / "resources" / "default_phone_inventory.json",
        )
        tiers = parse_textgrid(annotation_path.read_text(encoding="utf-8-sig"))
        if "phones" not in tiers:
            return {
                "status": "skipped",
                "reason": "manual TextGrid has no phones tier",
                "synthetic": synthetic,
            }
        known_phones = set(inventory.phone_to_id)
        reference: list[str] = []
        for interval in tiers["phones"]:
            label_text = interval.text.strip()
            if not label_text or label_text.casefold() in {"sil", "sp"}:
                continue
            label = parse_manual_phone_label(label_text, known_phones)
            if label.phone is not None:
                reference.append(label.phone)
        hypothesis = [str(phone).upper().rstrip("012") for phone in decoded_phones]
        unknown = sorted(set(hypothesis) - known_phones)
        if unknown:
            return {
                "status": "skipped",
                "reason": f"decoded sequence has phones outside CMU-39: {unknown}",
                "synthetic": synthetic,
            }
        if not reference:
            return {
                "status": "skipped",
                "reason": "manual TextGrid yielded no verified perceived phones",
                "synthetic": synthetic,
            }
        substitutions, deletions, insertions = align_counts(
            [inventory.phone_to_id[phone] for phone in reference],
            [inventory.phone_to_id[phone] for phone in hypothesis],
        )
        return {
            "status": "computed",
            "purpose": "one-utterance wiring check only; not an evaluation",
            "speaker_id": speaker_root.name,
            "manual_textgrid": str(annotation_path),
            "reference_phones": len(reference),
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "per_percent": 100.0 * (substitutions + deletions + insertions) / len(reference),
            "synthetic": synthetic,
        }
    except (OSError, UnicodeError, ValueError, KeyError) as exc:
        return {
            "status": "skipped",
            "reason": f"manual-reference PER could not be computed: {type(exc).__name__}: {exc}",
            "synthetic": synthetic,
        }
