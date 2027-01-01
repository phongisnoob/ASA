"""The exported metadata JSON identifies the exact NPZ it was written with. SYNTHETIC inputs only."""

from __future__ import annotations

import hashlib
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from asa_m3.export import export_m4
from asa_m3.inventory import PhoneInventory

RESOURCES = Path(__file__).resolve().parents[2] / "m2" / "src" / "asa_m2" / "resources"


@pytest.fixture
def inventory() -> PhoneInventory:
    names = ("phone_to_id.json", "id_to_phone.json", "phoneme_inventory.json")
    return PhoneInventory.load(*(RESOURCES / name for name in names))


@pytest.fixture
def export(tmp_path, inventory):
    """Export a synthetic utterance whose frames all favour class ``phone_id``."""
    audio = tmp_path / "s.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * 16000)

    def run(phone_id: int = 1) -> tuple[Path, Path]:
        probabilities = np.full((5, 40), 1e-4, dtype=np.float32)
        probabilities[:, phone_id] = 0.9961
        starts = np.arange(5) * 0.02
        return export_m4(
            "s", "SPK", audio, 16000, probabilities, starts, starts + 0.02, inventory,
            tmp_path / "out", "synthetic",
        )  # fmt: skip

    return run


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recorded(path: Path) -> str:
    return json.loads(path.read_text(encoding="utf-8"))["scores_sha256"]


def test_metadata_records_the_sha256_of_the_exact_npz_bytes(export):
    json_path, npz_path = export()
    assert _recorded(json_path) == _sha256(npz_path)


def test_reexport_replaces_both_files_and_leaves_no_temporary_file(export):
    first = _recorded(export(1)[0])
    json_path, npz_path = export(2)
    assert _recorded(json_path) == _sha256(npz_path) != first
    assert sorted(p.name for p in json_path.parent.iterdir()) == ["s.m3.json", "s.m3.npz"]


def test_failure_to_write_new_files_keeps_the_previous_export(export, monkeypatch):
    json_path, npz_path = export(1)
    before = json_path.read_bytes(), npz_path.read_bytes()
    real_write = Path.write_bytes

    def write_bytes(path, data):
        if b'"scores_sha256"' in data:  # the second of the two new files
            raise OSError("disk full")
        return real_write(path, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    with pytest.raises(OSError, match="disk full"):
        export(2)
    assert (json_path.read_bytes(), npz_path.read_bytes()) == before
    assert len(list(json_path.parent.iterdir())) == 2


def test_two_exports_in_one_process_never_share_a_temporary_file(export, monkeypatch):
    sources = []
    real_replace = os.replace
    monkeypatch.setattr(os, "replace", lambda s, t: (sources.append(s), real_replace(s, t)))
    export(1)
    export(2)
    assert len(set(sources)) == 4


@pytest.mark.parametrize("failing_target", ["s.m3.npz", "s.m3.json"])
def test_interrupted_reexport_never_leaves_metadata_for_other_scores(
    export, monkeypatch, failing_target
):
    json_path, npz_path = export(1)
    # As written before the digest existed: nothing in it could reveal a wrong NPZ.
    legacy = json.loads(json_path.read_text(encoding="utf-8"))
    del legacy["scores_sha256"]
    json_path.write_text(json.dumps(legacy), encoding="utf-8")
    real_replace = os.replace

    def replace(source, target):
        if Path(target).name == failing_target:
            raise OSError("disk full")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="disk full"):
        export(2)
    assert not json_path.exists()
    assert [p.name for p in json_path.parent.iterdir()] == ["s.m3.npz"]
