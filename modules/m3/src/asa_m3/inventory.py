"""Strictly load the shared M2/M4 phone inventory."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PhoneInventory:
    inventory_id: str
    version: str
    blank_id: int
    phone_to_id: dict[str, int]
    id_to_phone: dict[int, str]

    @property
    def num_classes(self) -> int:
        return len(self.phone_to_id) + 1

    @property
    def class_order(self) -> list[str]:
        return ["<blank>"]+[self.id_to_phone[i] for i in range(1,self.num_classes)]

    def fingerprint(self) -> str:
        payload={"inventory_id":self.inventory_id,"version":self.version,"blank_id":self.blank_id,"phone_to_id":self.phone_to_id,"class_order":self.class_order}
        canonical=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def load(cls, phone_to_id_path: Path, id_to_phone_path: Path, inventory_path: Path, m4_inventory_path: Path | None = None) -> "PhoneInventory":
        p2i, i2p, inv = (json.loads(p.read_text(encoding="utf-8")) for p in (phone_to_id_path, id_to_phone_path, inventory_path))
        metadata = (p2i.get("inventory_id"), p2i.get("inventory_version"))
        if metadata != ("asa-arpabet-cmu39", "1.0.0"):
            raise ValueError(f"Unexpected M2 inventory metadata: {metadata}")
        if (i2p.get("inventory_id"), i2p.get("inventory_version")) != metadata:
            raise ValueError("Forward/reverse inventory metadata disagree")
        if (inv.get("inventory_id"), inv.get("inventory_version")) != metadata:
            raise ValueError("Inventory definition metadata disagree")
        forward, reverse = p2i.get("phone_to_id"), i2p.get("id_to_phone")
        if not isinstance(forward, dict) or not isinstance(reverse, dict):
            raise ValueError("M2 mapping files are missing their mapping objects")
        forward = {str(k): int(v) for k, v in forward.items()}
        reverse = {int(k): str(v) for k, v in reverse.items()}
        if len(forward) != 39 or len(set(forward.values())) != 39 or set(forward) != {p["arpabet"] for p in inv.get("phones", [])}:
            raise ValueError("M2 inventory must contain exactly 39 unique declared ARPABET phones")
        if reverse != {v: k for k, v in forward.items()}:
            raise ValueError("M2 forward and reverse mappings are inconsistent")
        specials = inv.get("special_symbols", [])
        if set(forward.values()) != set(range(1, 40)) or len(specials) != 1 or specials[0].get("id") != 0 or specials[0].get("role") != "ctc_blank":
            raise ValueError("M2 mapping must use unique contiguous IDs 1..39 and blank ID 0")
        if m4_inventory_path is not None:
            m4 = json.loads(m4_inventory_path.read_text(encoding="utf-8"))
            if (m4.get("inventory_id"), m4.get("version"), m4.get("ctc_blank_id")) != (metadata[0], metadata[1], 0):
                raise ValueError("M4 inventory ID, version, or blank ID differs from M2")
            if m4.get("phone_to_id") != forward:
                raise ValueError("M4 phone-to-ID mapping differs from M2")
        return cls(metadata[0], metadata[1], 0, forward, reverse)
