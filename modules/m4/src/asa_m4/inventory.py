"""Phone inventory handling.

The inventory defines which phone label maps to which CTC class id.  M4 never
assumes that two ids mean the same phone: ids are only comparable when the
inventory *id*, *version*, blank id and (optionally) the full phone->id map
agree between M2, M3 and M4.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from .exceptions import InventoryMismatchError

CMU39_PHONES: tuple[str, ...] = (
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
)

_STRESS_RE = re.compile(r"^([A-Za-z]+?)([012])?$")
BUNDLED_SOURCE = "bundled_default_unverified"


def split_stress(label: str) -> tuple[str, int | None]:
    """Split an ARPABET label such as ``IH1`` into (``IH``, 1).

    Labels without a stress digit return ``(LABEL, None)``.
    """
    m = _STRESS_RE.match(label.strip())
    if not m:
        raise ValueError(f"Not an ARPABET label: {label!r}")
    base, stress = m.group(1).upper(), m.group(2)
    return base, (int(stress) if stress is not None else None)


@dataclass(frozen=True)
class PhoneInventory:
    inventory_id: str
    version: str
    blank_id: int
    phone_to_id: dict[str, int]
    source: str = BUNDLED_SOURCE
    # Provenance: lets M4 distinguish "full mapping loaded from a file" from "bundled default".
    source_sha256: str | None = None
    loaded_from_file: bool = False
    id_version_declared: bool = True  # did the source itself declare an inventory id + version?
    id_to_phone: dict[int, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ids = list(self.phone_to_id.values())
        if len(set(ids)) != len(ids):
            raise InventoryMismatchError("Duplicate phone ids in inventory.")
        if self.blank_id in ids:
            raise InventoryMismatchError(f"Blank id {self.blank_id} is also used by a phone.")
        expected = set(range(len(ids) + 1))
        if set(ids) | {self.blank_id} != expected:
            raise InventoryMismatchError(
                "Inventory ids (phones + blank) must be contiguous 0..N; got "
                f"{sorted(set(ids) | {self.blank_id})}."
            )
        object.__setattr__(self, "id_to_phone", {v: k for k, v in self.phone_to_id.items()})

    @property
    def num_classes(self) -> int:
        return len(self.phone_to_id) + 1

    @property
    def nonblank_ids(self) -> list[int]:
        return sorted(self.id_to_phone)

    def has_phone(self, label: str) -> bool:
        try:
            base, _ = split_stress(label)
        except ValueError:
            return False
        return base in self.phone_to_id

    def phone_id(self, label: str) -> int:
        base, _ = split_stress(label)
        try:
            return self.phone_to_id[base]
        except KeyError as exc:
            raise InventoryMismatchError(f"Phone {label!r} not in inventory.") from exc

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "id": self.inventory_id,
                "version": self.version,
                "blank": self.blank_id,
                "map": sorted(self.phone_to_id.items()),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.inventory_id,
            "version": self.version,
            "ctc_blank_id": self.blank_id,
            "num_classes": self.num_classes,
            "n_phones": len(self.phone_to_id),
            "fingerprint_sha256": self.fingerprint(),
            "source": self.source,
            "source_sha256": self.source_sha256,
            "loaded_from_file": self.loaded_from_file,
            "id_version_declared_in_source": self.id_version_declared,
        }


def _parse_inventory_dict(
    data: dict[str, Any],
    *,
    inventory_id: str,
    version: str,
    blank_id: int,
    source: str,
    source_sha256: str | None = None,
    loaded_from_file: bool = False,
) -> PhoneInventory:
    mapping = data.get("phone_to_id", data)
    if not isinstance(mapping, dict):
        raise InventoryMismatchError("phone_to_id must be a JSON object.")
    declared = "inventory_id" in data and ("version" in data or "inventory_version" in data)
    inv_id = str(data.get("inventory_id", inventory_id))
    ver = str(data.get("version", data.get("inventory_version", version)))
    blank = int(data.get("ctc_blank_id", blank_id))
    clean: dict[str, int] = {}
    meta_keys = {
        "inventory_id",
        "version",
        "inventory_version",
        "ctc_blank_id",
        "verified_against_m2",
    }
    for key, value in mapping.items():
        if key.startswith("_") or key in meta_keys:
            continue
        if not isinstance(value, int) or isinstance(value, bool):
            raise InventoryMismatchError(f"Inventory value for {key!r} must be an integer id.")
        if value == blank:
            continue  # blank symbol under whatever name M2 uses
        try:
            base, _ = split_stress(key)
        except ValueError as exc:
            raise InventoryMismatchError(f"Unrecognised inventory key {key!r}.") from exc
        if base in clean:
            raise InventoryMismatchError(f"Duplicate phone {base!r} after normalisation.")
        clean[base] = int(value)
    return PhoneInventory(
        inv_id,
        ver,
        blank,
        clean,
        source=source,
        source_sha256=source_sha256,
        loaded_from_file=loaded_from_file,
        id_version_declared=declared,
    )


def load_inventory(
    path: str | Path | None,
    *,
    inventory_id: str = "asa-arpabet-cmu39",
    version: str = "1.0.0",
    blank_id: int = 0,
) -> PhoneInventory:
    """Load an inventory from ``path`` or fall back to the bundled default.

    The bundled default is explicitly marked *unverified*: its id order is not
    guaranteed to equal M2's ``configs/phone_to_id.json``.
    """
    if path is None:
        text = (
            resources.files("asa_m4.resources")
            .joinpath("default_phone_inventory.json")
            .read_text(encoding="utf-8")
        )
        return _parse_inventory_dict(
            json.loads(text),
            inventory_id=inventory_id,
            version=version,
            blank_id=blank_id,
            source=BUNDLED_SOURCE,
        )
    p = Path(path)
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise InventoryMismatchError(f"{p} must contain a JSON object.")
    return _parse_inventory_dict(
        data,
        inventory_id=inventory_id,
        version=version,
        blank_id=blank_id,
        source=str(p.name),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        loaded_from_file=True,
    )
