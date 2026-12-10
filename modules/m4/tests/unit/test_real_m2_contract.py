"""M2 v1.0 CONTRACT-STYLE tests (FIX 1-4 of the real-M2 integration task).

The M2 record comes from ``fixtures/m2_contract.py``: it follows the structure DESCRIBED by the
M2 owner (canonical_phones with base_phone/phone_id, tokens as dicts, word_alignments with
label, nested provenance.inputs.audio.sha256, ...).  It is NOT a copy of a real S001.json, NOT
an M3 prediction and NOT an MDD evaluation.  Where a pipeline run needs acoustic evidence the
M3 side is a separate SYNTHETIC object (fixtures.synthetic.m3_from_m2).
"""

import dataclasses
import hashlib
import json

import pytest

from asa_m4.adapters.m2_adapter import load_m2, parse_m2
from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.config import load_config
from asa_m4.exceptions import (
    InputMismatchError,
    InventoryMismatchError,
    M2SchemaError,
    M3SchemaError,
)
from asa_m4.inventory import load_inventory
from asa_m4.pipeline import analyze_loaded
from asa_m4.schemas.m4_output import Reason, validate_output
from asa_m4.validation.alignment_validator import assess_alignment
from asa_m4.validation.input_validator import validate_pair
from asa_m4.validation.inventory_validator import (
    FULL_AND_OBSERVED,
    FULL_NO_OBSERVED,
    PARTIAL_ONLY,
    UNVERIFIED,
    cross_check_inventory,
)
from fixtures import m2_contract as C
from fixtures.synthetic import INV, m3_from_m2

pytestmark = pytest.mark.synthetic  # contract-style M2 + SYNTHETIC M3; never experimental evidence


def _run(m2: dict, cfg=None, inv=None, substitutions=None, m3_hash=None, tmp_path=None):
    cfg = cfg or load_config(None)
    inv = inv or INV
    smp = m3_from_m2(m2, substitutions=substitutions, audio_sha256=m3_hash)
    _, m3j, m3z = smp.write(tmp_path)
    return analyze_loaded(parse_m2(m2), load_m3(m3j, m3z, cfg, inv), cfg, inv)


def _write_inventory(path, mapping=None, *, declared=True, wrapper=True):
    mapping = dict(INV.phone_to_id) if mapping is None else mapping
    body = {"<blank>": 0, **mapping}
    if declared:
        body = {"inventory_id": INV.inventory_id, "version": INV.version, "ctc_blank_id": 0,
                "phone_to_id": body}  # fmt: skip
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


# =============================================================== FIX 1: canonical_phones
def test_fixture_is_honestly_labelled():
    rec = C.fresh()
    assert "not a real M2 output" in rec["provenance"]["fixture_note"]
    assert "not an M3 prediction" in rec["provenance"]["fixture_note"]
    assert C.PLACEHOLDERS  # every guess is enumerated


def test_all_canonical_phones_are_parsed_with_every_real_field():
    rec = parse_m2(C.fresh())
    assert rec.parse_warnings == [] and rec.canonical_phones is not None
    assert len(rec.canonical_phones) == C.N_PHONES == 13
    first = rec.canonical_phones[0]
    assert dataclasses.asdict(first) == {
        "index": 0, "phone": "DH", "stress": None, "word_index": 0, "phone_id": 10,
        "token": "there", "variant_id": "cmudict:there:1", "ipa_display": "ð",
        "selection_method": "single_variant",
    }  # fmt: skip
    assert [c.phone for c in rec.canonical_phones] == [
        "DH", "EH", "R", "W", "AA", "Z", "AH", "CH", "EY", "N", "JH", "N", "AW"
    ]  # fmt: skip


def test_canonical_indices_and_word_indices_are_preserved():
    rec = parse_m2(C.fresh())
    assert [c.index for c in rec.canonical_phones] == list(range(13))
    assert [c.word_index for c in rec.canonical_phones] == [0, 0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4]
    d = C.fresh()  # indices are taken from the data, never renumbered
    for c in d["canonical_phones"]:
        c["index"] += 100
    assert [c.index for c in parse_m2(d).canonical_phones] == list(range(100, 113))


def test_stress_is_preserved_including_zero():
    rec = {c.phone + str(c.index): c.stress for c in parse_m2(C.fresh()).canonical_phones}
    assert rec["AH6"] == 0  # unstressed vowel: 0 must not collapse to None
    assert rec["EH1"] == 1 and rec["AA4"] == 1 and rec["EY8"] == 1 and rec["AW12"] == 1
    assert rec["DH0"] is None and rec["Z5"] is None  # consonants carry no stress


def test_real_m2_anchor_value_DH_is_phone_id_10():
    """The one concrete id given with the task: DH == 10 (and blank == 0)."""
    assert INV.phone_to_id["DH"] == C.REAL_M2_ANCHOR["DH"] == 10 and INV.blank_id == 0
    assert parse_m2(C.fresh()).canonical_phones[0].phone_id == 10


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda c: c.pop("phone_id"), "phone_id"),
        (lambda c: c.update(phone_id="10"), "phone_id"),
        (lambda c: c.update(phone_id=True), "phone_id"),
        (lambda c: c.pop("index"), "index"),
        (lambda c: c.update(index=-1), "index"),
        (lambda c: c.update(base_phone=""), "base_phone"),
        (lambda c: c.update(base_phone=7), "base_phone"),
        (lambda c: c.update(base_phone="EH1", stress=2), "contradicts"),
        (lambda c: c.update(stress=3), "stress"),
        (lambda c: c.update(stress="1"), "stress"),
        (lambda c: c.update(word_index="0"), "word_index"),
        (lambda c: c.update(token=5), "token"),
        (lambda c: c.update(variant_id=5), "variant_id"),
    ],
)
def test_real_format_items_are_validated_strictly(mutate, needle):
    d = C.fresh()
    mutate(d["canonical_phones"][1])
    with pytest.raises(M2SchemaError, match=needle):
        parse_m2(d)


def test_duplicate_canonical_index_and_mixed_shapes_are_rejected_not_dropped():
    d = C.fresh()
    d["canonical_phones"][3]["index"] = 2
    with pytest.raises(M2SchemaError, match="duplicate canonical phone index"):
        parse_m2(d)
    d = C.fresh()
    d["canonical_phones"][4] = "AA1"  # a different shape in the same list
    with pytest.raises(M2SchemaError, match="mixes"):
        parse_m2(d)


def test_base_phone_carrying_a_stress_digit_is_tolerated_when_consistent():
    d = C.fresh()
    d["canonical_phones"][1].update(base_phone="EH1", stress=None)
    cp = parse_m2(d).canonical_phones[1]
    assert (cp.phone, cp.stress) == ("EH", 1)


def test_older_accepted_canonical_formats_still_parse():
    for legacy in (["TH", "IH1"], [{"phone": "AH0", "index": 5, "word_index": 2}],
                   [{"canonical_phone_index": 3, "canonical_target_phone": "NG"}]):  # fmt: skip
        d = C.fresh()
        d["canonical_phones"] = legacy
        rec = parse_m2(d)
        assert rec.canonical_phones is not None and len(rec.canonical_phones) == len(legacy)


def test_unparseable_legacy_canonical_phones_are_loud_not_silent(tmp_path):
    d = C.fresh()
    d["canonical_phones"] = [{"nothing_useful": 1}]
    out = _run(d, tmp_path=tmp_path)
    codes = {f["code"] for f in out["quality_flags"]}
    assert "canonical_phones_unparsed" in codes
    assert "canonical_phones_unavailable_missing_target_check_skipped" in codes


# =============================================================== FIX 1/3: inventory agreement
def test_canonical_phone_ids_agree_with_the_inventory():
    ver = cross_check_inventory(parse_m2(C.fresh()), INV)
    assert ver.n_observations_checked == 26  # 13 canonical + 13 aligned ids
    assert set(ver.observed_sources) == {
        "canonical_phones.phone_id", "phone_alignments.aligned_phone_id"
    }  # fmt: skip


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda c: c.update(phone_id=11), "says 10|says 32|id 11"),  # wrong id for DH
        (lambda c: c.update(phone_id=0), "id 0"),  # the blank id is never a phone id
        (lambda c: c.update(base_phone="QQ", phone_id=50), "not in the M4 inventory"),
    ],
)
def test_canonical_phone_id_contradicting_inventory_aborts(mutate, needle):
    d = C.fresh()
    mutate(d["canonical_phones"][0])
    with pytest.raises(InventoryMismatchError, match=needle):
        cross_check_inventory(parse_m2(d), INV)


# =============================================================== FIX 2: audio hash
def test_nested_audio_hash_is_extracted():
    assert parse_m2(C.fresh()).audio_sha256 == C.AUDIO_SHA256
    d = C.fresh()
    d["provenance"]["inputs"]["audio"]["sha256"] = C.AUDIO_SHA256.upper()
    assert parse_m2(d).audio_sha256 == C.AUDIO_SHA256  # normalised


def test_nested_hash_has_priority_and_flat_hashes_still_work():
    d = C.fresh()
    d["provenance"]["audio_sha256"] = C.AUDIO_SHA256  # same value elsewhere: fine
    assert parse_m2(d).audio_sha256 == C.AUDIO_SHA256
    d = C.fresh()
    d["provenance"] = {"audio_sha256": "ab" * 32}  # legacy flat location only
    assert parse_m2(d).audio_sha256 == "ab" * 32
    d = C.fresh()
    del d["provenance"]["inputs"]
    assert parse_m2(d).audio_sha256 is None


@pytest.mark.parametrize("bad", ["", "abc", "z" * 64, "ab" * 31, "ab" * 33, 12345, ["ab" * 32]])
def test_malformed_m2_hash_is_rejected(bad):
    d = C.fresh()
    d["provenance"]["inputs"]["audio"]["sha256"] = bad
    with pytest.raises(M2SchemaError, match="sha256|SHA-256"):
        parse_m2(d)


def test_conflicting_hashes_inside_one_m2_record_are_rejected():
    d = C.fresh()
    d["alignment_metadata"]["audio_sha256"] = "cd" * 32
    with pytest.raises(M2SchemaError, match="conflicting audio hashes"):
        parse_m2(d)


def test_matching_m2_m3_hash_is_accepted_and_recorded(tmp_path):
    out = _run(C.fresh(), m3_hash=C.AUDIO_SHA256, tmp_path=tmp_path)
    assert out["provenance"]["audio"] == {
        "m2_audio_sha256": C.AUDIO_SHA256, "m3_audio_sha256": C.AUDIO_SHA256,
        "audio_hash_check": "matched",
    }  # fmt: skip
    assert not any(f["code"] == "audio_hash_not_comparable" for f in out["quality_flags"])


def test_different_m2_m3_hash_is_an_input_mismatch(tmp_path):
    other = hashlib.sha256(b"a different recording").hexdigest()
    with pytest.raises(InputMismatchError, match="audio_sha256 differs"):
        _run(C.fresh(), m3_hash=other, tmp_path=tmp_path)


def test_malformed_m3_hash_is_rejected(tmp_path):
    smp = m3_from_m2(C.fresh())
    smp.meta["audio_sha256"] = "not-a-hash"
    _, m3j, m3z = smp.write(tmp_path)
    with pytest.raises(M3SchemaError, match="audio_sha256"):
        load_m3(m3j, m3z, load_config(None), INV)


@pytest.mark.parametrize("side", ["m3_missing", "m2_missing"])
def test_missing_hash_follows_the_configured_policy(tmp_path, side):
    m2 = C.fresh()
    m3_hash = C.AUDIO_SHA256
    if side == "m3_missing":
        m3_hash = None
    else:
        del m2["provenance"]["inputs"]
    # default policy: not comparable -> warning, never "matched"
    out = _run(m2, m3_hash=m3_hash, tmp_path=tmp_path)
    assert out["provenance"]["audio"]["audio_hash_check"] == "not_comparable"
    assert any(f["code"] == "audio_hash_not_comparable" for f in out["quality_flags"])
    # strict policy: refuse to proceed without a comparable hash
    base = load_config(None)
    strict = dataclasses.replace(
        base, input_checks=dataclasses.replace(base.input_checks, require_audio_hash_match=True)
    )
    d2 = tmp_path / "strict"
    d2.mkdir()
    smp = m3_from_m2(m2, audio_sha256=m3_hash)
    _, m3j, m3z = smp.write(d2)
    with pytest.raises(InputMismatchError, match="audio hash"):
        validate_pair(parse_m2(m2), load_m3(m3j, m3z, strict, INV), strict)


# ======================================================== FIX 3: inventory verification
def test_bundled_inventory_with_observed_ids_is_partial_not_verified(tmp_path):
    out = _run(C.fresh(), tmp_path=tmp_path)
    block = out["phone_inventory"]
    assert block["verification"] == PARTIAL_ONLY == "observed_ids_match_partial_only"
    assert block["full_mapping_loaded_from_file"] is False
    assert block["n_phones_in_inventory"] == 39
    assert block["n_distinct_phones_observed"] == 12  # DH EH R W AA Z AH CH EY N JH AW
    assert block["n_unobserved_phones"] == 27
    assert block["n_observations_checked"] == 26 and block["inventory_source_sha256"] is None
    flag = next(
        f for f in out["quality_flags"] if f["code"].startswith("phone_inventory_not_verified")
    )
    assert flag["severity"] == "warning" and "27" in flag["message"]


def test_full_mapping_loaded_from_file_is_reported_with_provenance(tmp_path):
    f = _write_inventory(tmp_path / "phone_to_id.json")
    inv = load_inventory(f)
    assert inv.loaded_from_file and inv.source == "phone_to_id.json" and inv.id_version_declared
    assert inv.source_sha256 == hashlib.sha256(f.read_bytes()).hexdigest()
    assert inv.fingerprint() == INV.fingerprint()  # same map => same deterministic fingerprint
    d = tmp_path / "run"
    d.mkdir()
    out = _run(C.fresh(), inv=inv, tmp_path=d)
    b = out["phone_inventory"]
    assert b["verification"] == FULL_AND_OBSERVED
    assert (
        b["full_mapping_loaded_from_file"] is True and b["inventory_source"] == "phone_to_id.json"
    )
    assert (
        b["inventory_source_sha256"] == inv.source_sha256
        and b["fingerprint_sha256"] == inv.fingerprint()
    )
    assert not any(
        f["code"].startswith("phone_inventory_not_verified") for f in out["quality_flags"]
    )
    assert validate_output(out) == []


def test_full_mapping_without_observed_ids_is_not_called_observed(tmp_path):
    inv = load_inventory(_write_inventory(tmp_path / "phone_to_id.json"))
    legacy = C.fresh()  # strip every phone id so there is nothing to cross-check
    legacy["canonical_phones"] = [c["base_phone"] for c in legacy["canonical_phones"]]
    for iv in legacy["phone_alignments"]:
        iv["aligned_phone_id"] = None
    ver = cross_check_inventory(parse_m2(legacy), inv)
    assert ver.status == FULL_NO_OBSERVED and ver.n_observations_checked == 0
    assert ver.is_full and ver.n_unobserved_phones == 39


def test_unverified_when_default_inventory_and_nothing_observable():
    legacy = C.fresh()
    legacy["canonical_phones"] = [c["base_phone"] for c in legacy["canonical_phones"]]
    for iv in legacy["phone_alignments"]:
        iv["aligned_phone_id"] = None
    assert cross_check_inventory(parse_m2(legacy), INV).status == UNVERIFIED


def test_a_file_whose_ids_differ_from_m2_is_rejected_never_silently_remapped(tmp_path):
    swapped = dict(INV.phone_to_id)
    swapped["DH"], swapped["EH"] = swapped["EH"], swapped["DH"]
    inv = load_inventory(_write_inventory(tmp_path / "phone_to_id.json", swapped))
    assert inv.phone_to_id["DH"] != 10  # the file really differs
    with pytest.raises(InventoryMismatchError, match="DH"):
        cross_check_inventory(parse_m2(C.fresh()), inv)


def test_file_without_declared_id_version_is_flagged(tmp_path):
    inv = load_inventory(_write_inventory(tmp_path / "phone_to_id.json", declared=False))
    assert inv.loaded_from_file and inv.id_version_declared is False
    d = tmp_path / "run"
    d.mkdir()
    out = _run(C.fresh(), inv=inv, tmp_path=d)
    assert any(
        f["code"] == "inventory_id_version_not_declared_in_file" for f in out["quality_flags"]
    )
    assert out["phone_inventory"]["id_version_declared_in_source"] is False


def test_require_verified_demands_the_full_map(tmp_path):
    base = load_config(None)
    cfg = dataclasses.replace(
        base, inventory=dataclasses.replace(base.inventory, require_verified=True)
    )
    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    with pytest.raises(InventoryMismatchError, match="require_verified"):
        _run(C.fresh(), cfg=cfg, tmp_path=d1)  # bundled default: partial evidence is not enough
    inv = load_inventory(_write_inventory(tmp_path / "phone_to_id.json"))
    out = _run(C.fresh(), cfg=cfg, inv=inv, tmp_path=d2)
    assert out["phone_inventory"]["verification"] == FULL_AND_OBSERVED


def test_inventory_fingerprint_is_deterministic_and_sensitive():
    assert INV.fingerprint() == load_inventory(None).fingerprint()
    changed = dict(INV.phone_to_id)
    changed["DH"], changed["EH"] = changed["EH"], changed["DH"]
    other = dataclasses.replace(INV, phone_to_id=changed)
    assert other.fingerprint() != INV.fingerprint()


# =============================================================== FIX 4: whole contract-style record
def test_word_text_is_taken_from_word_alignment_labels():
    assert parse_m2(C.fresh()).word_texts == {0: "there", 1: "was", 2: "a", 3: "change", 4: "now"}


def test_word_text_reads_m2_token_records_over_aligner_labels():
    d = C.fresh()
    d["tokens"] = [
        {
            "word_index": t["index"],
            "original_token": t["token"].upper(),
            "normalized_token": t["token"],
        }
        for t in d["tokens"]
    ]  # the TokenRecord shape asa_m2 writes
    d["word_alignments"][0]["label"] = "<unk>"  # MFA's out-of-vocabulary label
    rec = parse_m2(d)
    assert rec.word_texts[0] == "there"
    assert "word_text_sources_disagree:word_index=0" in rec.parse_warnings


def test_word_text_fallbacks_and_disagreement_are_reported():
    d = C.fresh()
    for w in d["word_alignments"]:
        del w["label"]
    rec = parse_m2(d)  # falls back to token dictionaries
    assert rec.word_texts[3] == "change" and rec.parse_warnings == []
    d = C.fresh()
    d["tokens"] = [
        {"index": i, "text": t["token"]} for i, t in enumerate(d["tokens"])
    ]  # other key name
    assert parse_m2(d).word_texts[0] == "there"
    d = C.fresh()
    d["word_alignments"][2]["label"] = "an"  # disagrees with tokens / canonical_phones
    rec = parse_m2(d)
    assert (
        rec.word_texts[2] == "a"  # the transcript token wins over the aligner's label
        and "word_text_sources_disagree:word_index=2" in rec.parse_warnings
    )
    d = C.fresh()
    d["word_alignments"][0]["label"] = "THERE"  # case differences alone are not disagreements
    assert parse_m2(d).parse_warnings == []


def test_silence_intervals_are_excluded_from_phone_scoring(tmp_path):
    rec = parse_m2(C.fresh())
    assert len(rec.intervals) == 16 and len(rec.phone_intervals) == 13
    assert {iv.label_role for iv in rec.intervals} == {"phone", "silence"}
    out = _run(C.fresh(), tmp_path=tmp_path)
    assert len(out["phone_results"]) == 13 and out["summary"]["n_phones_evaluated"] == 13
    silence = [(iv.start_time, iv.end_time) for iv in rec.intervals if iv.label_role == "silence"]
    for p in out["phone_results"]:
        assert (p["start_time"], p["end_time"]) not in silence


def test_contract_record_end_to_end_with_synthetic_m3(tmp_path):
    out = _run(
        C.fresh(), substitutions={0: "D"}, m3_hash=C.AUDIO_SHA256, tmp_path=tmp_path
    )  # SYNTHETIC DH->D
    assert validate_output(out) == [] and out["analysis_status"] == "scored_uncalibrated"
    assert out["sample_id"] == "S001" and out["speaker_id"] == "SPK_HQTV"
    assert [w["word"] for w in out["word_results"]] == ["there", "was", "a", "change", "now"]
    assert [w["n_expected_phones"] for w in out["word_results"]] == [3, 3, 1, 4, 2]
    p0 = out["phone_results"][0]
    assert (p0["target_phone"], p0["target_phone_id"], p0["canonical_phone_index"]) == ("DH", 10, 0)
    assert p0["error_candidate"]["hypothesis_phone"] == "D" and p0["decision"] == "uncertain"
    assert (
        out["phone_results"][6]["target_phone"] == "AH"
        and out["phone_results"][6]["target_stress"] == 0
    )
    info = [f for f in out["quality_flags"] if f["code"] == "variant_unselected"]
    assert info and info[0]["severity"] == "info"  # informational flag never fatal
    assert out["m2_source"]["alignment_usable_for_diagnosis"] is True
    assert "realized_phone" not in json.dumps(out)[: json.dumps(out).find('"provenance"')]


def test_missing_canonical_phone_interval_is_detected(tmp_path):
    d = C.fresh()
    victim = next(
        i for i in d["phone_alignments"] if i.get("canonical_phone_index") == 5
    )  # 'Z' of "was"
    d["phone_alignments"].remove(victim)
    rec = parse_m2(d)
    a = assess_alignment(rec, INV, load_config(None).alignment_qc)
    assert [cp.index for cp in a.missing_targets] == [5] and a.usable
    out = _run(d, tmp_path=tmp_path)
    missing = [
        p for p in out["phone_results"] if Reason.MISSING_PHONE_INTERVAL in p["reason_codes"]
    ]
    assert len(missing) == 1
    m = missing[0]
    assert (m["target_phone"], m["word"], m["canonical_phone_index"], m["decision"]) == (
        "Z",
        "was",
        5,
        "not_evaluated",
    )
    assert m["start_time"] is None and m["target_phone_id"] == INV.phone_to_id["Z"]
    assert any(f["code"] == "target_phones_without_interval" for f in out["quality_flags"])
    assert out["summary"]["n_phones_evaluated"] == 12 and len(out["phone_results"]) == 13


def test_interval_pointing_at_the_wrong_canonical_target_is_not_scored(tmp_path):
    d = C.fresh()
    iv = next(i for i in d["phone_alignments"] if i.get("canonical_phone_index") == 7)  # CH
    iv["canonical_target_phone"] = "JH"  # M2-internal inconsistency
    out = _run(d, tmp_path=tmp_path)
    p = out["phone_results"][7]
    assert p["decision"] == "not_evaluated" and Reason.CANONICAL_INCONSISTENT in p["reason_codes"]
    assert any(
        f["code"] == "interval_target_inconsistent_with_canonical_phones"
        for f in out["quality_flags"]
    )
    assert out["summary"]["n_phones_evaluated"] == 12


def test_removed_canonical_entry_makes_its_interval_inconsistent_and_flags_the_gap(tmp_path):
    d = C.fresh()
    d["canonical_phones"] = [c for c in d["canonical_phones"] if c["index"] != 3]  # drop 'W'
    out = _run(d, tmp_path=tmp_path)
    codes = {f["code"] for f in out["quality_flags"]}
    assert "canonical_phone_indices_not_contiguous" in codes
    w = next(p for p in out["phone_results"] if p["canonical_phone_index"] == 3)
    assert w["decision"] == "not_evaluated" and Reason.CANONICAL_INCONSISTENT in w["reason_codes"]


def test_load_m2_from_disk_roundtrip_keeps_hashes(tmp_path):
    p = tmp_path / "S001.json"
    p.write_text(json.dumps(C.fresh()), encoding="utf-8")
    rec = load_m2(p)
    assert rec.source_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert rec.audio_sha256 == C.AUDIO_SHA256 and len(rec.canonical_phones) == 13


def test_static_json_copy_of_the_fixture_cannot_drift_from_the_builder():
    from pathlib import Path

    static = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "m2_v1_contract_style_S001.json").read_text(
            encoding="utf-8"
        )
    )
    assert static == C.build_m2_contract_record()
    assert "not a real M2 output" in static["provenance"]["fixture_note"]
