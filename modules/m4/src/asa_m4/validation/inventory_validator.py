"""Check that the inventory M4 uses agrees with the phone ids M2 itself wrote.

Honest semantics - a *partial* comparison is never reported as full verification:

``full_mapping_loaded_from_file_and_observed_ids_match``
    The complete 39-phone map was loaded from a file (``--phone-to-id`` / ``inventory.path``,
    intended to be M2's ``configs/phone_to_id.json``) AND every phone id observed in this M2
    record agrees with it.
``full_mapping_loaded_from_file_no_observed_ids``
    Full map loaded from a file, but this record carried no phone ids to cross-check.
``observed_ids_match_partial_only``
    The inventory is the bundled default (its id order has NOT been confirmed against M2) and
    the phone ids observed in this record happen to match it.  This proves only the phones
    that were observed - NOT the full inventory.
``unverified``
    Bundled default and no observable phone ids.

M4 cannot prove that a given file *is* M2's; it records the file name and SHA-256 so the
provenance is auditable.  A contradiction between an observed id and the inventory always
aborts (``InventoryMismatchError``), whatever the status.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..exceptions import InventoryMismatchError
from ..inventory import PhoneInventory, split_stress
from ..schemas.m2_input import M2Record

FULL_AND_OBSERVED = "full_mapping_loaded_from_file_and_observed_ids_match"
FULL_NO_OBSERVED = "full_mapping_loaded_from_file_no_observed_ids"
PARTIAL_ONLY = "observed_ids_match_partial_only"
UNVERIFIED = "unverified"
FULL_STATUSES = (FULL_AND_OBSERVED, FULL_NO_OBSERVED)

SRC_CANONICAL = "canonical_phones.phone_id"
SRC_ALIGNED = "phone_alignments.aligned_phone_id"


@dataclass(frozen=True)
class InventoryVerification:
    status: str
    full_mapping_loaded_from_file: bool
    n_phones_in_inventory: int
    n_distinct_phones_observed: int
    n_observations_checked: int
    n_unobserved_phones: int
    observed_sources: tuple[str, ...]
    inventory_source: str
    inventory_source_sha256: str | None
    fingerprint_sha256: str

    @property
    def is_full(self) -> bool:
        return self.status in FULL_STATUSES

    def to_dict(self) -> dict[str, object]:
        return {
            "verification": self.status,
            "full_mapping_loaded_from_file": self.full_mapping_loaded_from_file,
            "n_phones_in_inventory": self.n_phones_in_inventory,
            "n_distinct_phones_observed": self.n_distinct_phones_observed,
            "n_unobserved_phones": self.n_unobserved_phones,
            "n_observations_checked": self.n_observations_checked,
            "observed_sources": list(self.observed_sources),
            "inventory_source": self.inventory_source,
            "inventory_source_sha256": self.inventory_source_sha256,
            "fingerprint_sha256": self.fingerprint_sha256,
        }


def _mismatch(
    where: str, base: str, observed: int, inventory: PhoneInventory
) -> InventoryMismatchError:
    return InventoryMismatchError(
        f"{where}: M2 says phone {base!r} has id {observed} but the M4 inventory "
        f"({inventory.source}) says {inventory.phone_to_id.get(base)}. Every posterior column "
        "lookup would be wrong. Point inventory.path / --phone-to-id at M2's "
        "configs/phone_to_id.json."
    )


def cross_check_inventory(m2: M2Record, inventory: PhoneInventory) -> InventoryVerification:
    """Compare every phone id M2 wrote with ``inventory``; raise on any contradiction."""
    observed: dict[str, set[int]] = {}
    sources: list[str] = []
    n_obs = 0

    # 1) canonical_phones: the full TARGET sequence with ids (strongest signal)
    for cp in m2.canonical_phones or []:
        if cp.phone_id is None:
            continue
        where = f"canonical_phones[index={cp.index}]"
        if cp.phone not in inventory.phone_to_id:
            raise InventoryMismatchError(
                f"{where}: M2 target phone {cp.phone!r} (phone_id {cp.phone_id}) is not in the "
                f"M4 inventory ({inventory.source}); the inventories differ."
            )
        if cp.phone_id == inventory.blank_id or inventory.phone_to_id[cp.phone] != cp.phone_id:
            raise _mismatch(where, cp.phone, cp.phone_id, inventory)
        observed.setdefault(cp.phone, set()).add(cp.phone_id)
        n_obs += 1
        if SRC_CANONICAL not in sources:
            sources.append(SRC_CANONICAL)

    # 2) aligned ids of phone intervals (labels outside the inventory are skipped, not trusted)
    for iv in m2.phone_intervals:
        if iv.aligned_phone_id is None or not iv.aligned_base_phone:
            continue
        try:
            base, _ = split_stress(iv.aligned_base_phone)
        except ValueError:
            continue
        if base not in inventory.phone_to_id:
            continue
        if inventory.phone_to_id[base] != iv.aligned_phone_id:
            raise _mismatch(
                f"phone_alignments[{iv.list_position}]", base, iv.aligned_phone_id, inventory
            )
        observed.setdefault(base, set()).add(iv.aligned_phone_id)
        n_obs += 1
        if SRC_ALIGNED not in sources:
            sources.append(SRC_ALIGNED)

    full = inventory.loaded_from_file
    if full and n_obs:
        status = FULL_AND_OBSERVED
    elif full:
        status = FULL_NO_OBSERVED
    elif n_obs:
        status = PARTIAL_ONLY
    else:
        status = UNVERIFIED
    return InventoryVerification(
        status=status,
        full_mapping_loaded_from_file=full,
        n_phones_in_inventory=len(inventory.phone_to_id),
        n_distinct_phones_observed=len(observed),
        n_observations_checked=n_obs,
        n_unobserved_phones=len(inventory.phone_to_id) - len(observed),
        observed_sources=tuple(sources),
        inventory_source=inventory.source,
        inventory_source_sha256=inventory.source_sha256,
        fingerprint_sha256=inventory.fingerprint(),
    )
