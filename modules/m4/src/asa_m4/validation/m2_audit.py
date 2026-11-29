"""Compatibility audit of a REAL M2 package against M4 (``asa-m4 audit-m2``).

Why this exists: M4's M2 adapter was written against the M2 v1.0 structure as described by
the M2 owner; the author could not open the real files.  This audit is the repeatable way to
verify the assumptions on the machine that has them.  It reads, never writes.

It checks, in order:
1. the M2 inventory files (``configs/phone_to_id.json``, ``id_to_phone.json``,
   ``phoneme_inventory.json``) - FULL comparison of all phones, not a sample;
2. every alignment JSON found (or given): parse with M4's adapter, cross-check phone ids,
   assess alignment usability, collect the real quality-flag vocabulary.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..adapters.m2_adapter import load_m2
from ..config import M4Config, load_config
from ..exceptions import ConfigError, M4Error
from ..inventory import PhoneInventory, load_inventory
from .alignment_validator import assess_alignment
from .inventory_validator import cross_check_inventory

INVENTORY_FILES = ("phone_to_id.json", "id_to_phone.json", "phoneme_inventory.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _compare_with_bundled(inv: PhoneInventory, bundled: PhoneInventory) -> dict[str, Any]:
    diffs = [
        {
            "phone": ph,
            "m2_id": inv.phone_to_id.get(ph),
            "m4_bundled_id": bundled.phone_to_id.get(ph),
        }
        for ph in sorted(set(inv.phone_to_id) | set(bundled.phone_to_id))
        if inv.phone_to_id.get(ph) != bundled.phone_to_id.get(ph)
    ]
    return {
        "identical_to_bundled_default": not diffs and inv.blank_id == bundled.blank_id,
        "n_phones_m2": len(inv.phone_to_id),
        "n_phones_bundled": len(bundled.phone_to_id),
        "blank_id_m2": inv.blank_id,
        "blank_id_bundled": bundled.blank_id,
        "differences": diffs,
        "fingerprint_m2_file": inv.fingerprint(),
        "fingerprint_bundled": bundled.fingerprint(),
    }


def _audit_id_to_phone(data: Any, inv: PhoneInventory) -> dict[str, Any]:
    mapping = data.get("id_to_phone", data) if isinstance(data, dict) else None
    if not isinstance(mapping, dict):
        return {"status": "shape_not_recognised"}
    parsed: dict[int, str] = {}
    for k, v in mapping.items():
        try:
            parsed[int(k)] = str(v)
        except (TypeError, ValueError):
            continue  # metadata key
    problems = [
        f"id {i}: id_to_phone says {ph!r}, phone_to_id says {inv.id_to_phone.get(i)!r}"
        for i, ph in sorted(parsed.items())
        if i != inv.blank_id and inv.id_to_phone.get(i) != ph.upper()
    ]
    missing = sorted(set(inv.id_to_phone) - set(parsed))
    return {
        "status": "consistent" if not problems and not missing else "inconsistent",
        "n_entries": len(parsed),
        "problems": problems[:20],
        "ids_missing_from_id_to_phone": missing,
    }


def _audit_phoneme_inventory(data: Any, inv: PhoneInventory, cfg: M4Config) -> dict[str, Any]:
    phones: list[str] | None = None
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        phones = data
    elif isinstance(data, dict):
        for key in ("phones", "phonemes", "inventory", "base_phones"):
            if isinstance(data.get(key), list) and all(isinstance(x, str) for x in data[key]):
                phones = data[key]
                break
    declared = {
        k: data[k]
        for k in ("inventory_id", "id", "version", "inventory_version", "ctc_blank_id")
        if isinstance(data, dict) and k in data
    }
    out: dict[str, Any] = {"declared_metadata": declared}
    if phones is None:
        out["status"] = "shape_not_recognised"
        out["top_level_keys"] = sorted(data) if isinstance(data, dict) else type(data).__name__
        return out
    got = {p.upper() for p in phones}
    want = set(inv.phone_to_id)
    out["status"] = "consistent" if got == want else "inconsistent"
    out["only_in_phoneme_inventory"] = sorted(got - want)
    out["only_in_phone_to_id"] = sorted(want - got)
    ids = {str(declared.get(k)) for k in ("inventory_id", "id") if k in declared}
    out["declared_id_matches_expected"] = (cfg.inventory.expected_id in ids) if ids else None
    return out


def _discover_alignments(root: Path) -> list[Path]:
    base = root / "data" / "outputs"
    return sorted(p for p in base.glob("**/json/*.json") if p.is_file()) if base.is_dir() else []


def audit_m2_package(
    m2_root: str | Path,
    *,
    alignment_dir: str | Path | None = None,
    cfg: M4Config | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config(None)
    root = Path(m2_root)
    if not root.is_dir():
        raise ConfigError(f"M2 root not found: {root}")
    findings: list[str] = []
    errors: list[str] = []

    # ------------------------------------------------------------------ 1. inventory files
    files: dict[str, Any] = {}
    for name in INVENTORY_FILES:
        p = root / "configs" / name
        files[name] = {"found": p.is_file(), "sha256": _sha(p) if p.is_file() else None}
    contract = root / "docs" / "data_contract.md"
    files["docs/data_contract.md"] = {
        "found": contract.is_file(),
        "sha256": _sha(contract) if contract.is_file() else None,
        "note": "read it manually; M4 does not parse prose",
    }
    bundled = load_inventory(None)
    m2_inv: PhoneInventory | None = None
    inventory_report: dict[str, Any] = {}
    p2i = root / "configs" / "phone_to_id.json"
    if p2i.is_file():
        try:
            m2_inv = load_inventory(
                p2i,
                inventory_id=cfg.inventory.expected_id,
                version=cfg.inventory.expected_version,
                blank_id=cfg.inventory.ctc_blank_id,
            )
            inventory_report["phone_to_id"] = {
                "loaded": True,
                "id_version_declared_in_file": m2_inv.id_version_declared,
                "inventory_id": m2_inv.inventory_id,
                "version": m2_inv.version,
                **_compare_with_bundled(m2_inv, bundled),
            }
            if not inventory_report["phone_to_id"]["identical_to_bundled_default"]:
                findings.append(
                    "M2 phone_to_id.json DIFFERS from M4's bundled default; "
                    "always pass it with --phone-to-id"
                )
            if m2_inv.num_classes != 40:
                findings.append(
                    f"M2 inventory has num_classes={m2_inv.num_classes}, M4/M3 contract assumes 40"
                )
        except (M4Error, ValueError, json.JSONDecodeError) as exc:
            inventory_report["phone_to_id"] = {"loaded": False, "error": str(exc)}
            errors.append(f"phone_to_id.json could not be loaded: {exc}")
    else:
        errors.append("configs/phone_to_id.json not found")
    for name, fn in (("id_to_phone", _audit_id_to_phone), ("phoneme_inventory", None)):
        p = root / "configs" / f"{name}.json"
        if m2_inv is None or not p.is_file():
            continue
        try:
            data = _read_json(p)
            inventory_report[name] = (
                fn(data, m2_inv) if fn else _audit_phoneme_inventory(data, m2_inv, cfg)
            )
        except (OSError, json.JSONDecodeError) as exc:
            inventory_report[name] = {"status": "unreadable", "error": str(exc)}
        if inventory_report[name].get("status") in ("inconsistent", "unreadable"):
            errors.append(f"{name}.json is {inventory_report[name]['status']}")
        if inventory_report[name].get("status") == "shape_not_recognised":
            findings.append(
                f"{name}.json has a shape M4's audit does not recognise (inspect manually)"
            )

    # ------------------------------------------------------------------ 2. alignment JSONs
    paths = (
        sorted(Path(alignment_dir).glob("*.json"))
        if alignment_dir is not None
        else _discover_alignments(root)
    )
    if not paths:
        findings.append(
            "no alignment JSON found (looked in data/outputs/**/json); pass --alignment-dir "
            "to audit the real S001/S002/S003"
        )
    inv_for_samples = m2_inv or bundled
    samples: list[dict[str, Any]] = []
    flag_vocab: Counter[tuple[str, str]] = Counter()
    for path in paths:
        entry: dict[str, Any] = {"file": path.name}
        try:
            rec = load_m2(path)
            ver = cross_check_inventory(rec, inv_for_samples)
            assess = assess_alignment(rec, inv_for_samples, cfg.alignment_qc)
            for f in rec.flags:
                flag_vocab[(f.code, f.severity or "none")] += 1
            entry.update(
                sample_id=rec.sample_id,
                schema_version=rec.schema_version,
                alignment_status=rec.alignment_status,
                n_intervals=len(rec.intervals),
                n_phone_intervals=len(rec.phone_intervals),
                label_roles=dict(Counter(iv.label_role for iv in rec.intervals)),
                n_canonical_phones=None
                if rec.canonical_phones is None
                else len(rec.canonical_phones),
                canonical_phones_parsed=rec.canonical_phones is not None,
                canonical_phone_ids_present=bool(rec.canonical_phones)
                and all(c.phone_id is not None for c in rec.canonical_phones or []),
                n_missing_targets=len(assess.missing_targets),
                audio_sha256_found=rec.audio_sha256 is not None,
                n_word_texts=len(rec.word_texts),
                parse_warnings=rec.parse_warnings,
                inventory_verification=ver.to_dict(),
                alignment_usable_for_diagnosis=assess.usable,
                alignment_fatal_reasons=assess.fatal_reasons,
                realized_phone_nonnull=any(
                    iv.realized_phone_nonnull_ignored for iv in rec.intervals
                ),
            )
            if rec.canonical_phones is None:
                errors.append(f"{path.name}: canonical_phones could not be parsed")
            if rec.audio_sha256 is None:
                findings.append(
                    f"{path.name}: no audio SHA-256 found (hash check will be 'not_comparable')"
                )
            if rec.parse_warnings:
                findings.append(f"{path.name}: parse warnings {rec.parse_warnings}")
            if m2_inv is None:
                findings.append(
                    "inventory checks used the BUNDLED default (phone_to_id.json not loaded)"
                )
        except M4Error as exc:
            entry.update(error_type=type(exc).__name__, error=str(exc))
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
        samples.append(entry)

    known = set(cfg.alignment_qc.info_flag_codes) | set(cfg.alignment_qc.error_flag_codes)
    unknown_codes = sorted({c for (c, _), _n in flag_vocab.items() if c not in known})
    if unknown_codes:
        findings.append(
            f"quality-flag codes not classified in alignment_qc: {unknown_codes}; add them to "
            "info_flag_codes / error_flag_codes / word_blocking_flag_codes as appropriate"
        )
    return {
        "kind": "asa_m4_m2_audit",
        "m2_root": str(root),
        "files": files,
        "inventory": inventory_report,
        "n_alignment_files": len(paths),
        "alignment_files": samples,
        "quality_flag_vocabulary": [
            {"code": c, "severity": s, "count": n} for (c, s), n in sorted(flag_vocab.items())
        ],
        "findings": findings,
        "errors": errors,
        "ok": not errors,
    }
