"""``asa-m4 audit-m2``: the tool a user runs against the REAL M2 package.

The M2 "package" built here is a CONTRACT-STYLE stand-in (configs derived from M4's own bundled
inventory + the contract-style alignment fixture).  It is NOT real M2 output; these tests prove
that the audit detects the problems it claims to detect, not that any real M2 file is correct.
The shapes of ``id_to_phone.json`` / ``phoneme_inventory.json`` are ASSUMED (unknown to M4).
"""

import json

import pytest

from asa_m4.cli import main
from asa_m4.exceptions import ConfigError
from asa_m4.validation.m2_audit import audit_m2_package
from fixtures import m2_contract as C
from fixtures.synthetic import INV

pytestmark = pytest.mark.synthetic


def make_root(tmp_path, *, phone_to_id=None, id_to_phone=None, phoneme_inventory=None,
              records=None, with_alignments=True):  # fmt: skip
    root = tmp_path / "ASA_M2_STANDIN"
    (root / "configs").mkdir(parents=True)
    (root / "docs").mkdir()
    p2i = dict(INV.phone_to_id) if phone_to_id is None else phone_to_id
    (root / "configs" / "phone_to_id.json").write_text(
        json.dumps({"inventory_id": INV.inventory_id, "version": INV.version, "ctc_blank_id": 0,
                    "phone_to_id": {"<blank>": 0, **p2i}}), encoding="utf-8")  # fmt: skip
    i2p = {"0": "<blank>", **{str(v): k for k, v in INV.phone_to_id.items()}}
    (root / "configs" / "id_to_phone.json").write_text(
        json.dumps(i2p if id_to_phone is None else id_to_phone), encoding="utf-8"
    )
    (root / "configs" / "phoneme_inventory.json").write_text(
        json.dumps({"inventory_id": INV.inventory_id, "version": INV.version,
                    "phones": sorted(INV.phone_to_id)} if phoneme_inventory is None
                   else phoneme_inventory), encoding="utf-8")  # fmt: skip
    (root / "docs" / "data_contract.md").write_text("# stand-in\n", encoding="utf-8")
    if with_alignments:
        j = root / "data" / "outputs" / "demo" / "json"
        j.mkdir(parents=True)
        for name, rec in (records or {"S001": C.fresh()}).items():
            (j / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")
    return root


def test_clean_package_passes_and_reports_the_full_comparison(tmp_path):
    rep = audit_m2_package(make_root(tmp_path))
    assert rep["ok"] and rep["errors"] == [] and rep["n_alignment_files"] == 1
    inv = rep["inventory"]["phone_to_id"]
    assert inv["loaded"] and inv["identical_to_bundled_default"] and inv["differences"] == []
    assert inv["n_phones_m2"] == inv["n_phones_bundled"] == 39 and inv["blank_id_m2"] == 0
    assert inv["id_version_declared_in_file"] is True
    assert rep["inventory"]["id_to_phone"]["status"] == "consistent"
    assert rep["inventory"]["phoneme_inventory"]["status"] == "consistent"
    s = rep["alignment_files"][0]
    assert (s["n_phone_intervals"], s["n_canonical_phones"], s["audio_sha256_found"]) == (
        13,
        13,
        True,
    )
    assert (
        s["canonical_phones_parsed"]
        and s["canonical_phone_ids_present"]
        and s["n_missing_targets"] == 0
    )
    assert (
        s["inventory_verification"]["verification"]
        == "full_mapping_loaded_from_file_and_observed_ids_match"
    )
    assert s["label_roles"] == {"phone": 13, "silence": 3} and s["alignment_usable_for_diagnosis"]
    assert {"code": "variant_unselected", "severity": "info", "count": 1} in rep[
        "quality_flag_vocabulary"
    ]
    assert all(
        rep["files"][n]["found"] and rep["files"][n]["sha256"]
        for n in (
            "phone_to_id.json",
            "id_to_phone.json",
            "phoneme_inventory.json",
            "docs/data_contract.md",
        )
    )


def test_m2_inventory_that_differs_from_the_bundled_default_is_called_out(tmp_path):
    other = dict(INV.phone_to_id)
    other["AA"], other["ZH"] = other["ZH"], other["AA"]
    rep = audit_m2_package(make_root(tmp_path, phone_to_id=other, with_alignments=False))
    inv = rep["inventory"]["phone_to_id"]
    assert not inv["identical_to_bundled_default"]
    assert {d["phone"] for d in inv["differences"]} == {"AA", "ZH"}
    assert inv["fingerprint_m2_file"] != inv["fingerprint_bundled"]
    assert any("DIFFERS" in f for f in rep["findings"])
    # id_to_phone.json was left as the original => it contradicts the (swapped) phone_to_id
    assert rep["inventory"]["id_to_phone"]["status"] == "inconsistent" and not rep["ok"]


def test_alignment_ids_that_contradict_the_m2_inventory_are_reported_as_errors(tmp_path):
    other = dict(INV.phone_to_id)
    other["DH"], other["EH"] = other["EH"], other["DH"]
    i2p = {"0": "<blank>", **{str(v): k for k, v in other.items()}}
    rep = audit_m2_package(make_root(tmp_path, phone_to_id=other, id_to_phone=i2p))
    assert rep["inventory"]["id_to_phone"]["status"] == "consistent"
    assert not rep["ok"]
    sample = rep["alignment_files"][0]
    assert sample["error_type"] == "InventoryMismatchError" and "DH" in sample["error"]


def test_inconsistent_id_to_phone_and_phoneme_inventory_are_detected(tmp_path):
    bad_i2p = {"0": "<blank>", **{str(v): k for k, v in INV.phone_to_id.items()}}
    bad_i2p["10"] = "ZZ"
    rep = audit_m2_package(make_root(tmp_path, id_to_phone=bad_i2p, with_alignments=False))
    assert rep["inventory"]["id_to_phone"]["status"] == "inconsistent"
    assert any("id 10" in p for p in rep["inventory"]["id_to_phone"]["problems"])
    phones = sorted(INV.phone_to_id)[:-1] + ["XX"]
    rep = audit_m2_package(
        make_root(tmp_path / "b", phoneme_inventory={"phones": phones}, with_alignments=False)
    )
    pi = rep["inventory"]["phoneme_inventory"]
    assert pi["status"] == "inconsistent" and pi["only_in_phoneme_inventory"] == ["XX"]
    assert pi["only_in_phone_to_id"] == ["ZH"] and not rep["ok"]


def test_unrecognised_inventory_file_shapes_are_findings_not_guesses(tmp_path):
    rep = audit_m2_package(
        make_root(tmp_path, phoneme_inventory={"something": {"else": 1}}, with_alignments=False)
    )
    pi = rep["inventory"]["phoneme_inventory"]
    assert pi["status"] == "shape_not_recognised" and pi["top_level_keys"] == ["something"]
    assert any("shape" in f for f in rep["findings"]) and rep["ok"]
    rep = audit_m2_package(make_root(tmp_path / "b", id_to_phone=[1, 2], with_alignments=False))
    assert rep["inventory"]["id_to_phone"]["status"] == "shape_not_recognised"


def test_alignment_problems_are_collected_per_file(tmp_path):
    no_hash = C.fresh()
    del no_hash["provenance"]["inputs"]
    legacy_bad = C.fresh()
    legacy_bad["canonical_phones"] = [{"nothing": 1}]
    broken = C.fresh()
    broken["canonical_phones"][0].pop("phone_id")
    new_flag = C.fresh()
    new_flag["quality_flags"].append({"code": "brand_new_flag", "severity": "warning"})
    root = make_root(
        tmp_path, records={"S1": no_hash, "S2": legacy_bad, "S3": broken, "S4": new_flag}
    )
    rep = audit_m2_package(root)
    by = {e["file"]: e for e in rep["alignment_files"]}
    assert by["S1.json"]["audio_sha256_found"] is False
    assert by["S2.json"]["canonical_phones_parsed"] is False
    assert by["S3.json"]["error_type"] == "M2SchemaError"
    assert not rep["ok"] and any("S2.json" in e and "canonical_phones" in e for e in rep["errors"])
    assert any("S1.json" in f and "SHA-256" in f for f in rep["findings"])
    assert any(
        "brand_new_flag" in f for f in rep["findings"]
    )  # vocabulary hint for error_flag_codes
    assert {"code": "brand_new_flag", "severity": "warning", "count": 1} in rep[
        "quality_flag_vocabulary"
    ]


def test_explicit_alignment_dir_and_missing_alignments(tmp_path):
    root = make_root(tmp_path, with_alignments=False)
    rep = audit_m2_package(root)
    assert rep["n_alignment_files"] == 0 and rep["ok"]
    assert any("no alignment JSON" in f for f in rep["findings"])
    extra = tmp_path / "elsewhere"
    extra.mkdir()
    (extra / "S001.json").write_text(json.dumps(C.fresh()), encoding="utf-8")
    assert audit_m2_package(root, alignment_dir=extra)["n_alignment_files"] == 1


def test_missing_root_and_missing_phone_to_id(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        audit_m2_package(tmp_path / "nope")
    root = make_root(tmp_path, with_alignments=False)
    (root / "configs" / "phone_to_id.json").unlink()
    rep = audit_m2_package(root)
    assert not rep["ok"] and "configs/phone_to_id.json not found" in rep["errors"]


def test_cli_audit_m2_exit_codes_and_report_file(tmp_path, capsys):
    root = make_root(tmp_path)
    out = tmp_path / "audit.json"
    assert main(["audit-m2", "--m2-root", str(root), "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "RESULT: OK" in text and "variant_unselected[info]x1" in text and "S001.json" in text
    assert json.loads(out.read_text())["kind"] == "asa_m4_m2_audit"
    bad = make_root(tmp_path / "bad", id_to_phone={"0": "<blank>"}, with_alignments=False)
    assert (
        main(["audit-m2", "--m2-root", str(bad)]) == 1
    )  # ids missing from id_to_phone => problems
    out_bad = capsys.readouterr().out
    assert "RESULT: PROBLEMS FOUND" in out_bad and "id_to_phone.json: inconsistent" in out_bad
    assert main(["audit-m2", "--m2-root", str(tmp_path / "missing")]) == 2
    assert "ConfigError" in capsys.readouterr().err
