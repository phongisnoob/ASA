"""Every reader of an M3 JSON+NPZ pair applies the same integrity policy.

The pair comes from M3's real exporter on hand-made posteriors. Four production readers open it:
the M3 service, the demo's configured example, the demo CLI and M4's adapter. Runs in the demo's
environment plus the three modules; a missing dependency is an import error, not a skip.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from synthetic_artifacts import PHONE_TO_ID, ROOT, edit_json, export_posteriors, write_tone

sys.path.insert(0, str(ROOT))

from apps import m3_scores  # noqa: E402
from apps.demo import app as demo_app  # noqa: E402
from apps.services import m3_api  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.config import load_config  # noqa: E402
from asa_m4.exceptions import M4Error  # noqa: E402
from asa_m4.inventory import load_inventory  # noqa: E402
from scripts.demo_pipeline.probes import _read_decoded_phones  # noqa: E402

SAMPLE = "SYN001"


class Refused(Exception):
    """A reader refused the pair; carries the message its user sees."""


@pytest.fixture
def pair(tmp_path, monkeypatch) -> SimpleNamespace:
    """A bundle directory with a fresh export and the other files a demo bundle needs."""
    folder = tmp_path / "bundle"
    audio = write_tone(folder / "sample.wav")
    metadata, scores = export_posteriors(audio, folder, lambda t: "AA" if t < 0.5 else "S")
    (folder / "m2.json").write_text(json.dumps({"sample_id": SAMPLE}), encoding="utf-8")
    (folder / "m4.json").write_text(
        json.dumps({"sample_id": SAMPLE, "kind": "asa_m4_mdd_result"}), encoding="utf-8"
    )
    bundle = {
        "permission_status": "cleared",
        "permission_reference": "synthetic",
        "audio_file": "sample.wav",
        "m2_json": "m2.json",
        "m3_json": metadata.name,
        "m3_scores": scores.name,
        "m4_json": "m4.json",
    }
    (folder / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(demo_app, "EXAMPLE_BUNDLE", str(folder / "bundle.json"))
    return SimpleNamespace(folder=folder, json=metadata, npz=scores)


# ---- the readers: each returns what it shows, or raises Refused ----------------------------


def read_service(pair) -> dict:
    try:
        reply = m3_api._prediction("a" * 32, SAMPLE, pair.folder)
    except HTTPException as exc:
        assert exc.status_code == 422
        raise Refused(str(exc.detail)) from exc
    return {
        "verified": reply["scores_integrity_verified"],
        "decoded": reply["decoded_phones"],
        "frames": reply["frame_max_posteriors"],
    }


def read_demo(pair) -> dict:
    outputs = demo_app.load_configured_example()
    details = outputs[-1]
    if outputs[0] is None:
        assert outputs[3] == [] and outputs[6] is None  # no phone rows, nothing to download
        raise Refused(details["message"])
    package = json.loads(Path(outputs[6]).read_text(encoding="utf-8"))
    verified = details["provenance"]["m3_scores_integrity_verified"]
    assert package["provenance"]["m3_scores_integrity_verified"] is verified
    return {
        "verified": verified,
        "decoded": package["m3_decoded_phones"],
        "frames": package["m3_frame_max_posteriors"],
    }


def read_cli(pair) -> dict:
    try:
        return {"decoded": _read_decoded_phones(pair.npz, sys.executable, subprocess.run)}
    except RuntimeError as exc:
        raise Refused(str(exc)) from exc


def read_m4(pair) -> dict:
    try:
        evidence = load_m3(pair.json, pair.npz, load_config(None), load_inventory(PHONE_TO_ID))
    except M4Error as exc:
        raise Refused(str(exc)) from exc
    return {"verified": evidence.scores_integrity_verified, "probs": evidence.probs}


APP_READERS = [read_service, read_demo, read_cli]
ALL_READERS = [*APP_READERS, read_m4]
every_reader = pytest.mark.parametrize("read", ALL_READERS, ids=lambda f: f.__name__[5:])
app_reader = pytest.mark.parametrize("read", APP_READERS, ids=lambda f: f.__name__[5:])


# ---- accepted pairs ------------------------------------------------------------------------


def test_all_readers_agree_on_a_valid_pair(pair) -> None:
    service, demo, cli, m4 = (read(pair) for read in ALL_READERS)
    assert service["verified"] is demo["verified"] is m4["verified"] is True
    assert service["decoded"] == demo["decoded"] == cli["decoded"] == ["AA", "S"]
    assert service["frames"] == demo["frames"] and len(demo["frames"]) == len(m4["probs"])
    assert [f["confidence"] for f in demo["frames"]] == [
        round(float(row.max()), 6) for row in m4["probs"]
    ]


@every_reader
def test_legacy_pair_is_read_but_never_called_verified(pair, read: Callable) -> None:
    _drop(pair.json, "scores_sha256")
    assert read(pair).get("verified", False) is False


# ---- refused pairs -------------------------------------------------------------------------


def _drop(path: Path, field: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[field]
    path.write_text(json.dumps(data), encoding="utf-8")


def _rebind(pair) -> None:
    """Record the digest of the current NPZ, so that only its content is wrong."""
    edit_json(pair.json, scores_sha256=hashlib.sha256(pair.npz.read_bytes()).hexdigest())


def _flip_one_byte(pair) -> None:
    data = bytearray(pair.npz.read_bytes())
    data[len(data) // 2] ^= 0xFF
    pair.npz.write_bytes(data)


def _append_one_byte(pair) -> None:
    """NumPy still reads this archive, so only the digest can reveal the change."""
    pair.npz.write_bytes(pair.npz.read_bytes() + b"\0")


def _other_valid_export(pair) -> None:
    _, other = export_posteriors(
        pair.folder / "sample.wav", pair.folder / "other", lambda t: "IY", sample_id=SAMPLE
    )
    shutil.copyfile(other, pair.npz)


@every_reader
@pytest.mark.parametrize("damage", [_flip_one_byte, _append_one_byte, _other_valid_export])
def test_scores_that_differ_from_the_digest_are_refused(pair, read, damage) -> None:
    damage(pair)
    with pytest.raises(Refused, match="scores_sha256"):
        read(pair)


@every_reader
@pytest.mark.parametrize(
    "digest", [None, "", "abc", "G" * 64, "A" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n", 7, ["a"]]
)
def test_malformed_digest_is_refused_and_not_read_as_legacy(pair, read, digest) -> None:
    edit_json(pair.json, scores_sha256=digest)
    with pytest.raises(Refused, match="scores_sha256"):
        read(pair)


def _change_npz(pair, drop: str | None = None, **arrays) -> None:
    with np.load(pair.npz) as archive:
        data = {**archive, **arrays}
    if drop:
        del data[drop]
    np.savez(pair.npz, **data)
    _rebind(pair)


def _not_a_zip(pair) -> None:
    pair.npz.write_bytes(b"this is not an archive")
    _rebind(pair)


def _single_array(pair) -> None:
    with pair.npz.open("wb") as stream:
        np.save(stream, np.zeros((3, 40)))
    _rebind(pair)


def _pickled_scores(pair) -> None:
    _change_npz(pair, scores=np.array([{"not": "numbers"}], dtype=object))


@every_reader
@pytest.mark.parametrize(
    ("damage", "mentions"),
    [
        (_not_a_zip, "Cannot read NPZ"),
        (_single_array, "Cannot read NPZ"),
        (_pickled_scores, "Cannot read NPZ array 'scores'"),
        (lambda p: _change_npz(p, drop="scores"), "missing array 'scores'"),
        (lambda p: _change_npz(p, drop="frame_centers_seconds"), "frame_centers_seconds"),
        (lambda p: _change_npz(p, scores=np.full((50, 39), 1 / 39)), "shape"),
        (lambda p: _change_npz(p, scores=np.full((49, 40), 1 / 40)), "shape"),
        (lambda p: _change_npz(p, frame_centers_seconds=np.arange(3.0)), "shape"),
        (lambda p: edit_json(p.json, num_frames=49), "shape"),
        (lambda p: edit_json(p.json, class_order=["<blank>"]), "class_order"),
        (lambda p: p.json.write_text("{", encoding="utf-8"), "not valid JSON"),
        (lambda p: p.json.write_bytes(b"\xff\xfe"), "not valid JSON"),
        (lambda p: p.json.write_text("[]", encoding="utf-8"), "object"),
        (lambda p: _drop(p.json, "num_frames"), "num_frames"),
        (lambda p: _drop(p.json, "scores_file"), "scores_file"),
        (lambda p: edit_json(p.json, kind="something_else"), "kind"),
    ],
)
def test_damaged_pair_is_refused_with_a_clear_message(pair, read, damage, mentions) -> None:
    damage(pair)
    with pytest.raises(Refused, match=re.escape(mentions)) as refused:
        read(pair)
    assert "Traceback" not in str(refused.value)


@app_reader
def test_missing_decoded_phones_are_refused(pair, read) -> None:
    _change_npz(pair, drop="decoded_phones")  # optional for M4, shown by the other readers
    with pytest.raises(Refused, match="decoded_phones"):
        read(pair)


@app_reader
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_scores_are_refused(pair, read, value) -> None:
    scores = np.full((50, 40), 1 / 40)
    scores[3, 3] = value
    _change_npz(pair, scores=scores)
    with pytest.raises(Refused, match="finite"):
        read(pair)


def _swap_classes(pair) -> None:
    order = json.loads(pair.json.read_text(encoding="utf-8"))["class_order"]
    edit_json(pair.json, class_order=[order[0], order[2], order[1], *order[3:]])


@every_reader
@pytest.mark.parametrize(
    ("damage", "mentions"),
    [
        (_swap_classes, "class_order"),
        (lambda p: _change_npz(p, frame_centers_seconds=np.linspace(1, 0, 50)), "increasing"),
        (  # differences of unsigned integers would wrap around to positive numbers
            lambda p: _change_npz(p, frame_centers_seconds=np.arange(50, 0, -1, dtype=np.uint64)),
            "increasing|audio",
        ),
    ],
)
def test_contradicting_metadata_or_timing_is_refused(pair, read, damage, mentions) -> None:
    damage(pair)
    with pytest.raises(Refused, match=mentions):
        read(pair)


@app_reader
@pytest.mark.parametrize(
    ("damage", "mentions"),
    [
        (lambda p: _change_npz(p, scores=np.full((50, 40), 1e300)), "'scores'"),  # inf as float32
        (lambda p: _change_npz(p, scores=np.full((50, 40), -5.0)), "probabilities"),
        (lambda p: _change_npz(p, decoded_phones=np.array([b"\xff"])), "decoded_phones"),
        (lambda p: _change_npz(p, decoded_phones=np.array(["\ud800"])), "decoded_phones"),
        (lambda p: _change_npz(p, decoded_phones=np.array(["ZZ"])), "decoded_phones"),
        (lambda p: edit_json(p.json, audio_duration_seconds=float("nan")), "not valid JSON"),
        (lambda p: edit_json(p.json, speaker_id="\ud800"), "not valid JSON"),
    ],
)
def test_content_that_cannot_be_shown_is_refused(pair, read, damage, mentions) -> None:
    """Each of these passed the digest and then broke the reply, or was shown as confidence."""
    damage(pair)
    with pytest.raises(Refused, match=mentions) as refused:
        read(pair)
    assert "Traceback" not in str(refused.value) and "codec" not in str(refused.value)


@app_reader
@pytest.mark.parametrize(
    "declared", ["OTHER.m3.npz", "../SYN001.m3.npz", "C:\\x\\SYN001.m3.npz", "", None, 3]
)
def test_scores_file_must_name_the_file_that_was_opened(pair, read, declared) -> None:
    edit_json(pair.json, scores_file=declared)
    with pytest.raises(Refused, match="scores_file"):
        read(pair)


def test_service_refuses_metadata_of_another_sample(pair) -> None:
    edit_json(pair.json, sample_id="OTHER")
    with pytest.raises(Refused, match="OTHER"):
        read_service(pair)


def test_demo_bundle_scores_may_not_leave_the_bundle(pair, tmp_path) -> None:
    shutil.copyfile(pair.npz, tmp_path / pair.npz.name)
    edit_json(pair.folder / "bundle.json", m3_scores=f"../{pair.npz.name}")
    with pytest.raises(Refused, match="inside the configured bundle"):
        read_demo(pair)


def test_scores_are_parsed_from_the_bytes_that_were_hashed(pair, monkeypatch) -> None:
    """A file replaced after it was read changes nothing: it is opened exactly once."""
    original, reads = Path.read_bytes, []

    def read_then_replace(path: Path) -> bytes:
        data = original(path)
        if path == pair.npz:
            reads.append(path)
            path.write_bytes(b"replaced after the read")
        return data

    monkeypatch.setattr(Path, "read_bytes", read_then_replace)
    loaded = m3_scores.read_m3_pair(pair.json, pair.npz)
    assert reads == [pair.npz] and loaded.integrity_verified is True
    assert loaded.decoded_phones == ["AA", "S"]


# ---- the images hold what the readers import -------------------------------------------------


@pytest.mark.parametrize(
    ("image", "absent", "statement"),
    [
        ("m3", ["asa_m4"], "import apps.services.m3_api"),
        (
            "demo",
            ["asa_m2", "asa_m3", "asa_m4", "torch"],
            "import runpy; runpy.run_path('apps/demo/app.py', run_name='image_check')",
        ),
    ],
)
def test_image_contains_the_shared_reader(tmp_path, image, absent, statement) -> None:
    """Copy only what the Dockerfile copies from apps/, then import the program from there."""
    text = (ROOT / f"docker/{image}.Dockerfile").read_text(encoding="utf-8")
    for source, target in re.findall(r"^COPY (apps\S*) /app/(\S+)$", text, re.MULTILINE):
        copy = shutil.copytree if (ROOT / source).is_dir() else shutil.copyfile
        (tmp_path / target).parent.mkdir(parents=True, exist_ok=True)
        options = {"dirs_exist_ok": True} if (ROOT / source).is_dir() else {}
        copy(ROOT / source, tmp_path / target, **options)
    # None makes an import fail, as in the image, even if this environment has the package.
    code = (
        "import sys; sys.path.insert(0, '.'); "
        f"sys.modules.update(dict.fromkeys({absent!r})); {statement}"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
