"""M3 metadata must belong to the NPZ it is loaded with. All samples are SYNTHETIC."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from asa_m4.adapters import m3_adapter
from asa_m4.adapters.m2_adapter import load_m2
from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.exceptions import (
    InventoryMismatchError,
    M3InputMissingError,
    M3SchemaError,
    M4Error,
)
from asa_m4.pipeline import analyze_loaded
from conftest import DELETE, edit_json
from fixtures.synthetic import INV, build_sample

pytestmark = pytest.mark.synthetic


@pytest.fixture
def pair(tmp_path):
    """M2 JSON, M3 JSON and NPZ of one sample, with the digest a current exporter records."""
    m2, m3, npz = build_sample(decoded_in_npz=True).write(tmp_path)
    edit_json(m3, scores_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    return m2, m3, npz


def _resign(m3: Path, npz: Path) -> None:
    edit_json(m3, scores_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())


# ------------------------------------------------------------------------------ digest
def test_matching_digest_is_verified_and_reported(pair, cfg):
    m2, m3, npz = pair
    evidence = load_m3(m3, None, cfg, INV)
    assert evidence.scores_integrity_verified is True
    inputs = analyze_loaded(load_m2(m2), evidence, cfg, INV)["provenance"]["inputs"]
    assert inputs["m3_scores_integrity_verified"] is True
    assert inputs["m3_scores_sha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()


def test_legacy_metadata_without_digest_loads_but_is_not_called_verified(pair, cfg):
    m2, m3, _ = pair
    edit_json(m3, scores_sha256=DELETE)
    evidence = load_m3(m3, None, cfg, INV)
    assert evidence.scores_integrity_verified is False
    result = analyze_loaded(load_m2(m2), evidence, cfg, INV)
    assert result["provenance"]["inputs"]["m3_scores_integrity_verified"] is False


def test_one_changed_byte_is_refused(pair, cfg):
    _, m3, npz = pair
    data = bytearray(npz.read_bytes())
    data[len(data) // 2] ^= 1
    npz.write_bytes(data)
    with pytest.raises(M3SchemaError, match="scores_sha256"):
        load_m3(m3, None, cfg, INV)


@pytest.mark.parametrize("explicit_path", [False, True])
def test_valid_npz_of_another_utterance_is_refused(tmp_path, pair, cfg, explicit_path):
    _, m3, npz = pair
    _, _, other = build_sample(substitutions={0: "S"}, decoded_in_npz=True).write(tmp_path / "b")
    if not explicit_path:
        shutil.copyfile(other, npz)
    with pytest.raises(M3SchemaError, match="does not match"):
        load_m3(m3, other if explicit_path else None, cfg, INV)


@pytest.mark.parametrize(
    "bad", [None, "", "abc", "g" * 64, "a" * 63, "a" * 65, 1, True, ["a" * 64]]
)
def test_malformed_digest_is_refused_not_treated_as_legacy(pair, cfg, bad):
    edit_json(pair[1], scores_sha256=bad)
    with pytest.raises(M3SchemaError, match="scores_sha256.*lower-case hexadecimal"):
        load_m3(pair[1], None, cfg, INV)


def test_digest_is_canonical_lower_case(pair, cfg):
    _, m3, npz = pair
    edit_json(m3, scores_sha256=hashlib.sha256(npz.read_bytes()).hexdigest().upper())
    with pytest.raises(M3SchemaError, match="lower-case"):
        load_m3(m3, None, cfg, INV)


def test_arrays_come_from_the_bytes_that_were_hashed(pair, cfg, monkeypatch):
    _, m3, npz = pair
    expected = load_m3(m3, None, cfg, INV).probs
    real_load = np.load

    def replace_file_then_load(source, **kwargs):
        npz.write_bytes(b"replaced after the digest check")
        return real_load(source, **kwargs)

    monkeypatch.setattr(m3_adapter.np, "load", replace_file_then_load)
    np.testing.assert_array_equal(load_m3(m3, None, cfg, INV).probs, expected)


# ------------------------------------------------------------------------------ path
def test_missing_npz_is_refused(pair, cfg):
    pair[2].unlink()
    with pytest.raises(M3InputMissingError, match="not found"):
        load_m3(pair[1], None, cfg, INV)


def test_nested_relative_path_is_supported_from_any_working_directory(pair, cfg, monkeypatch):
    _, m3, npz = pair
    (m3.parent / "scores").mkdir()
    shutil.move(npz, m3.parent / "scores" / npz.name)
    edit_json(m3, scores_file=f"scores/{npz.name}")
    monkeypatch.chdir(Path(__file__).parent)
    assert load_m3(m3, None, cfg, INV).scores_integrity_verified


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize(
    "template",
    [
        "../{name}",
        "sub/../../{name}",
        "..\\{name}",
        "{absolute}",
        "C:{name}",
        "\\\\host\\share\\x.npz",
    ],
)
def test_scores_file_cannot_point_outside_the_metadata_directory(
    tmp_path, pair, cfg, template, signed
):
    _, m3, npz = pair
    inner = tmp_path / "inner"
    (inner / "sub").mkdir(parents=True)
    moved = Path(shutil.copy(m3, inner))
    edit_json(moved, scores_file=template.format(name=npz.name, absolute=npz.resolve()))
    if not signed:
        edit_json(moved, scores_sha256=DELETE)
    with pytest.raises(M3SchemaError, match="scores_file"):
        load_m3(moved, None, cfg, INV)


@pytest.mark.parametrize("bad", [None, "", 3, ["S001.m3.npz"]])
def test_scores_file_must_be_a_name(pair, cfg, bad):
    edit_json(pair[1], scores_file=bad)
    with pytest.raises(M3SchemaError, match="scores_file"):
        load_m3(pair[1], None, cfg, INV)


def test_path_given_by_the_caller_may_be_anywhere(tmp_path, pair, cfg):
    _, m3, npz = pair
    elsewhere = tmp_path / "elsewhere" / "renamed.npz"
    elsewhere.parent.mkdir()
    shutil.move(npz, elsewhere)
    assert load_m3(m3, elsewhere, cfg, INV).scores_integrity_verified


def test_symlinked_npz_is_followed_and_still_verified(tmp_path, pair, cfg):
    _, m3, npz = pair
    target = tmp_path / "store" / "blob"
    target.parent.mkdir()
    shutil.move(npz, target)
    try:
        os.symlink(target, npz)
    except OSError as exc:
        pytest.skip(f"this account cannot create symbolic links: {exc}")
    assert load_m3(m3, None, cfg, INV).scores_integrity_verified
    target.write_bytes(b"other")
    with pytest.raises(M3SchemaError, match="does not match"):
        load_m3(m3, None, cfg, INV)


# ------------------------------------------------------------------------------ content
def _npy() -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((2, 40)))
    return buffer.getvalue()


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("content", [b"", b"not a zip", b"PK\x03\x04broken", "truncated", "npy"])
def test_unreadable_npz_is_a_schema_error(pair, cfg, content, signed):
    _, m3, npz = pair
    full = npz.read_bytes()
    npz.write_bytes({"truncated": full[:-100], "npy": _npy()}.get(content, content))
    edit_json(m3, scores_sha256=DELETE)
    if signed:
        _resign(m3, npz)
    with pytest.raises(M3SchemaError, match="Cannot read NPZ"):
        load_m3(m3, None, cfg, INV)


def test_damaged_member_of_a_legacy_npz_is_a_schema_error(pair, cfg):
    _, m3, npz = pair
    edit_json(m3, scores_sha256=DELETE)
    data = bytearray(npz.read_bytes())
    data[300] ^= 0xFF  # inside the first stored array, so its CRC fails on read
    npz.write_bytes(data)
    with pytest.raises(M3SchemaError, match="Cannot read"):
        load_m3(m3, None, cfg, INV)


class _Payload:
    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (Path(self.marker),)


@pytest.mark.parametrize("key", ["scores", "decoded_phones"])
def test_pickled_arrays_are_never_executed(tmp_path, pair, cfg, key):
    _, m3, npz = pair
    marker = tmp_path / "executed"
    with np.load(npz) as source:
        arrays = {name: source[name] for name in source.files}
    arrays[key] = np.array([_Payload(str(marker))], dtype=object)
    np.savez(npz, **arrays)
    _resign(m3, npz)
    with pytest.raises(M3SchemaError, match="Cannot read"):
        load_m3(m3, None, cfg, INV)
    assert not marker.exists()


def test_metadata_that_is_not_an_object_is_refused(pair, cfg):
    pair[1].write_text(json.dumps([1]), encoding="utf-8")
    with pytest.raises(M3SchemaError, match="object"):
        load_m3(pair[1], None, cfg, INV)


# ------------------------------------------------------------------------------ damaged files
def _npz_with_header(path: Path, header: bytes) -> None:
    """An archive whose ``scores`` member has a valid NPY prefix and the given header text."""
    member = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scores.npy", member)


@pytest.mark.parametrize(
    "header",
    [
        b"{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000000, 40), }\n",
        b"{'descr': '<f4', 'fortran_order': False, 'shape': (10**30, 40), }\n",
        b"{[]: 1}\n",
        b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 40, }\n",
    ],
)
def test_damaged_array_header_is_a_schema_error(pair, cfg, header):
    _, m3, npz = pair
    _npz_with_header(npz, header)
    edit_json(m3, scores_sha256=DELETE)
    with pytest.raises(M3SchemaError, match="Cannot read NPZ"):
        load_m3(m3, None, cfg, INV)


def test_every_header_bit_flip_in_a_legacy_npz_is_a_domain_error_or_loads(pair, cfg):
    _, m3, npz = pair
    edit_json(m3, scores_sha256=DELETE)
    intact = npz.read_bytes()
    start = intact.index(b"\x93NUMPY")
    for position in range(start, start + 128):
        data = bytearray(intact)
        data[position] ^= 1 << (position % 8)
        npz.write_bytes(data)
        try:
            load_m3(m3, None, cfg, INV)
        except M4Error:
            pass


@pytest.mark.parametrize(
    "key", ["decoded_phone_ids", "decoded_start_seconds", "decoded_end_seconds"]
)
@pytest.mark.parametrize("dtype", ["U4", "S4", "c16", "?"])
def test_decoded_arrays_must_be_numeric(pair, cfg, key, dtype):
    _, m3, npz = pair
    with np.load(npz) as archive:
        arrays = dict(archive)
    arrays[key] = arrays[key].astype(dtype)
    np.savez(npz, **arrays)
    _resign(m3, npz)
    with pytest.raises(M3SchemaError, match=key):
        load_m3(m3, None, cfg, INV)


def test_decoded_labels_must_be_a_list(pair, cfg):
    _, m3, npz = pair
    with np.load(npz) as archive:
        np.savez(npz, **{**archive, "decoded_phones": np.array("TH")})
    _resign(m3, npz)
    with pytest.raises(M3SchemaError, match="decoded_phones"):
        load_m3(m3, None, cfg, INV)


# ------------------------------------------------------------------------------ malformed JSON
CLASS_ORDER = ["<blank>"] + [INV.id_to_phone[i] for i in range(1, INV.num_classes)]


@pytest.mark.parametrize("bad", [[], "x", 3, {"AA": "1"}, {**INV.phone_to_id, "AA": True}])
def test_malformed_phone_map_is_refused(pair, cfg, bad):
    edit_json(pair[1], phone_to_id=bad)
    with pytest.raises(M4Error, match="phone_to_id"):
        load_m3(pair[1], None, cfg, INV)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "x",
        CLASS_ORDER[:-1],
        ["AA", *CLASS_ORDER[1:]],
        ["<blank>", CLASS_ORDER[2], CLASS_ORDER[1], *CLASS_ORDER[3:]],
        [*CLASS_ORDER[1:], "<blank>"],
    ],
)
def test_class_order_other_than_the_inventory_is_refused(pair, cfg, bad):
    edit_json(pair[1], class_order=bad)
    with pytest.raises(InventoryMismatchError, match="class_order"):
        load_m3(pair[1], None, cfg, INV)


def test_class_order_is_optional_and_accepted_when_it_matches(pair, cfg):
    assert load_m3(pair[1], None, cfg, INV).meta.num_classes == 40
    edit_json(pair[1], class_order=CLASS_ORDER)
    assert load_m3(pair[1], None, cfg, INV).meta.num_classes == 40


@pytest.mark.parametrize(
    "text",
    [
        "[" * 200_000,
        '{"num_frames": ' + "1" * 5000 + "}",
    ],
)
def test_undecodable_json_is_a_schema_error(pair, cfg, text):
    pair[1].write_text(text, encoding="utf-8")
    with pytest.raises(M3SchemaError, match="not valid JSON"):
        load_m3(pair[1], None, cfg, INV)


def test_number_too_large_for_a_float_is_a_schema_error(pair, cfg):
    edit_json(pair[1], audio_duration_seconds=10**400)
    with pytest.raises(M3SchemaError, match="audio_duration_seconds"):
        load_m3(pair[1], None, cfg, INV)
