"""M2 -> M3 exporter -> M4, with every file written and read by production code.

The fake parts are the aligner (M2's fake ``mfa``) and the posteriors, which are built by hand.
Nothing here measures recognition, alignment or assessment quality. Settings parity between the
M2 CLI, service and demo is in test_m2_config_parity.py; field-by-field checks of the M3 contract
are in test_m3_export_contract.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from synthetic_artifacts import (
    MODEL_PROVENANCE,
    PHONE_TO_ID,
    ROOT,
    edit_json,
    export_posteriors,
    install_fake_mfa,
    m2_command,
    write_tone,
)

from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration
from asa_m4.cli import main as m4_main
from asa_m4.config import CalibrationSettings
from asa_m4.inventory import load_inventory
from asa_m4.schemas.calibration import CalibrationArtifact

SAMPLE = "SYN001"
TEXT = "hello world"
TARGETS = ["HH", "AH", "L", "OW", "W", "ER", "L", "D"]
SUBSTITUTED = 4  # the synthetic posteriors favour V where the target is W


def validate(contract: str, data: dict) -> None:
    schema = json.loads((ROOT / "contracts" / contract).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(data)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fit_synthetic_calibration(path: Path, **scope) -> Path:
    """A real fit on made-up scores: log margins above 0 are correct, below are errors."""
    error = np.tile([0, 1], 100)
    examples = CalibrationExamples(
        [f"DEV{i % 4}" for i in range(200)], ["AA"] * 200, np.where(error == 1, -2.0, 2.0), error
    )
    fit_calibration(
        examples,
        CalibrationSettings(method="global_threshold"),
        inventory_info=load_inventory(PHONE_TO_ID).describe(),
        dev_info=scope,
    ).save(path)
    return path


SCOPE = {
    "m3_checkpoint_sha256": MODEL_PROVENANCE["checkpoint_sha256"],
    "m3_hidden_state_layer": MODEL_PROVENANCE["hidden_state_layer"],
    "m3_encoder_revision": MODEL_PROVENANCE["resolved_model_revision"],
    "m3_temperature": 1.0,
}


@pytest.fixture(scope="module")
def produced(tmp_path_factory) -> Path:
    """The files of one synthetic utterance, as M2 and M3 write them. Tests get copies."""
    root = tmp_path_factory.mktemp("produced")
    audio = write_tone(root / "input.wav", 2)
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "audio_path", "reference_text", "speaker_id"))
        writer.writerow((SAMPLE, audio, TEXT, "SPK"))
    path = f"{install_fake_mfa(root / 'bin').parent}{os.pathsep}{os.environ['PATH']}"
    env = {**os.environ, "PATH": path}
    env.pop("ASA_M2_CONFIG", None)
    for args in (
        ["prepare-corpus", "--manifest", str(root / "manifest.csv"),
         "--output", str(root / "corpus")],
        ["align-mfa", "--corpus", str(root / "corpus"), "--output", str(root / "aligned"),
         "--acoustic-model", "synthetic_model"],
    ):  # fmt: skip
        result = subprocess.run(m2_command(args), cwd=ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    files = root / "files"
    files.mkdir()
    shutil.copyfile(root / f"aligned/json/{SAMPLE}.json", files / "m2.json")
    (sample,) = read(root / "corpus/corpus_manifest.json")["samples"]
    phones = [p for p in read(files / "m2.json")["phone_alignments"] if p["label_role"] == "phone"]

    def phone_at(time: float) -> str | None:
        for index, phone in enumerate(phones):
            if phone["start_time"] <= time < phone["end_time"]:
                return "V" if index == SUBSTITUTED else phone["canonical_target_phone"]
        return None

    export_posteriors(root / "corpus" / sample["audio"]["output_wav"], files, phone_at,
                      sample_id=SAMPLE)  # fmt: skip
    fit_synthetic_calibration(files / "calibration.json", **SCOPE)
    return files


@pytest.fixture
def sample(produced, tmp_path, capsys):
    """Private copies of the produced files and the real ``asa-m4 analyze`` on them."""
    files = Path(shutil.copytree(produced, tmp_path / "files"))
    output = tmp_path / "result.json"

    def analyze(*extra: str) -> tuple[int, str]:
        code = m4_main(
            ["analyze", "--phone-to-id", str(PHONE_TO_ID), "--m2-json", str(files / "m2.json"),
             "--m3-json", str(files / f"{SAMPLE}.m3.json"), "--output", str(output), "--quiet",
             *extra]
        )  # fmt: skip
        return code, capsys.readouterr().err

    return SimpleNamespace(
        m2=files / "m2.json",
        m3=files / f"{SAMPLE}.m3.json",
        npz=files / f"{SAMPLE}.m3.npz",
        calibration=files / "calibration.json",
        output=output,
        analyze=analyze,
        calibrated=("--calibration", str(files / "calibration.json")),
    )


# ------------------------------------------------------------------------------ whole path
def test_calibrated_analysis_of_files_from_the_real_producers(sample):
    code, error = sample.analyze(*sample.calibrated)
    assert code == 0, error
    result, m2, m3 = read(sample.output), read(sample.m2), read(sample.m3)
    validate("m2/sample_record.schema.json", m2)
    validate("m3/m3-metadata.schema.json", m3)
    validate("m4/m4-output.schema.json", result)

    # M3 -> M4: the scores belong to the metadata, and both modules saw the same M2 audio.
    digest = hashlib.sha256(sample.npz.read_bytes()).hexdigest()
    assert m3["scores_sha256"] == result["provenance"]["inputs"]["m3_scores_sha256"] == digest
    assert result["provenance"]["inputs"]["m3_scores_integrity_verified"] is True
    assert result["provenance"]["audio"]["audio_hash_check"] == "matched"
    assert result["phone_inventory"]["verification"].startswith("full_mapping_loaded")

    # M2 -> M4: every target once, in order, at M2's times.
    aligned = [p for p in m2["phone_alignments"] if p["label_role"] == "phone"]
    phones = result["phone_results"]
    assert [p["target_phone"] for p in phones] == TARGETS
    assert [(p["phone_index"], p["start_time"], p["end_time"]) for p in phones] == [
        (p["phone_index"], p["start_time"], p["end_time"]) for p in aligned
    ]

    # Calibration: fitted, saved, loaded and matched to this M3 output by production code.
    assert result["analysis_status"] == "scored_calibrated"
    assert result["calibration"]["scope"]["verified"] is True
    decisions = [p["decision"] for p in phones]
    assert decisions.pop(SUBSTITUTED) == "substitution"
    assert set(decisions) == {"correct"}


def test_same_files_give_the_same_result(sample):
    results = []
    for _ in range(2):
        assert sample.analyze(*sample.calibrated)[0] == 0
        result = read(sample.output)
        results.append({k: v for k, v in result.items() if k != "provenance"})
    assert results[0] == results[1]


# ------------------------------------------------------------------------------ legacy files
def test_legacy_files_are_accepted_but_not_called_verified(sample):
    metadata = read(sample.m3)
    del metadata["scores_sha256"]
    sample.m3.write_text(json.dumps(metadata), encoding="utf-8")
    # Older calibrations recorded the fold and seed, but no M3 checkpoint.
    fit_synthetic_calibration(sample.calibration, outer_fold_speaker="X", outer_seed=42)
    assert not CalibrationArtifact.load(sample.calibration).scope.is_scoped

    code, error = sample.analyze(*sample.calibrated)
    assert code == 0, error
    result = read(sample.output)
    assert result["provenance"]["inputs"]["m3_scores_integrity_verified"] is False
    assert result["calibration"]["scope"]["verified"] is False


# ------------------------------------------------------------------------------ failures
def _change_npz(sample, **arrays) -> None:
    """Rewrite the NPZ and its digest, so that only the content is wrong."""
    with np.load(sample.npz) as archive:
        np.savez(sample.npz, **{**archive, **arrays})
    edit_json(sample.m3, scores_sha256=hashlib.sha256(sample.npz.read_bytes()).hexdigest())


def _flip_one_bit(sample) -> None:
    data = bytearray(sample.npz.read_bytes())
    data[len(data) // 2] ^= 1
    sample.npz.write_bytes(data)


def _swap_class_order(sample) -> None:
    order = read(sample.m3)["class_order"]
    edit_json(sample.m3, class_order=["<blank>", order[2], order[1], *order[3:]])


def _use_scores_of_another_export(sample) -> None:
    other = sample.npz.parent / "other"
    audio = write_tone(other / "other.wav", 2)
    _, npz = export_posteriors(audio, other, lambda time: "AA", sample_id=SAMPLE)
    shutil.copyfile(npz, sample.npz)


def _drop(path: Path, field: str) -> None:
    data = read(path)
    del data[field]
    path.write_text(json.dumps(data), encoding="utf-8")


def _phone_time(sample, **changes) -> None:
    record = read(sample.m2)
    next(p for p in record["phone_alignments"] if p["label_role"] == "phone").update(changes)
    sample.m2.write_text(json.dumps(record), encoding="utf-8")


def _scores(sample) -> np.ndarray:
    with np.load(sample.npz) as archive:
        return archive["scores"]


@pytest.mark.parametrize(
    ("damage", "error", "mentions"),
    [
        (_flip_one_bit, "M3SchemaError", "scores_sha256"),
        (_use_scores_of_another_export, "M3SchemaError", "scores_sha256"),
        (lambda s: s.npz.unlink(), "M3InputMissingError", "scores file not found"),
        (_swap_class_order, "InventoryMismatchError", "class_order"),
        (lambda s: _change_npz(s, scores=_scores(s)[:, :39]), "M3SchemaError", "shape"),
        (lambda s: _change_npz(s, scores=_scores(s)[:-1]), "M3SchemaError", "shape"),
        (lambda s: _drop(s.m3, "num_frames"), "M3SchemaError", "num_frames"),
        (lambda s: edit_json(s.m3, schema_version="2.0"), "M3SchemaError", "schema_version"),
        (lambda s: edit_json(s.m3, sample_id="OTHER"), "InputMismatchError", "OTHER"),
        (lambda s: edit_json(s.m3, audio_sha256="0" * 64), "InputMismatchError", "audio"),
        (lambda s: _drop(s.calibration, "global_model"), "CalibrationError", "global_model"),
        (lambda s: s.calibration.write_text("{"), "CalibrationError", "Cannot read"),
        (
            lambda s: fit_synthetic_calibration(
                s.calibration, **{**SCOPE, "m3_checkpoint_sha256": "d" * 64}
            ),
            "CalibrationScopeError",
            "checkpoint_sha256",
        ),
        (lambda s: _drop(s.m2, "phone_alignments"), "M2SchemaError", "phone_alignments"),
        (lambda s: _phone_time(s, start_time="0.1"), "M2SchemaError", "start_time"),
        (lambda s: _phone_time(s, end_time=float("nan")), "M2SchemaError", "non-finite"),
        (lambda s: _phone_time(s, end_time=10**400), "M2SchemaError", "end_time"),
        (lambda s: edit_json(s.m2, reference_text="\ud800"), "M2SchemaError", "not valid JSON"),
        (lambda s: edit_json(s.m3, model_name="\ud800"), "M3SchemaError", "not valid JSON"),
        (lambda s: s.m2.write_text("[" * 200_000), "M2SchemaError", "not valid JSON"),
    ],
)
def test_damaged_input_stops_the_analysis_with_a_named_error(sample, damage, error, mentions):
    damage(sample)
    code, stderr = sample.analyze(*sample.calibrated)
    assert code == 2
    assert f"ERROR [{error}]" in stderr and mentions in stderr
    assert not sample.output.exists()


@pytest.mark.parametrize("change", [{"end_time": 0.0}, {"start_time": None}, {"end_time": 99.0}])
def test_impossible_phone_timing_is_never_scored(sample, change):
    """Well-typed but impossible times affect one phone, which M4 reports as not evaluated."""
    _phone_time(sample, **change)
    code, error = sample.analyze(*sample.calibrated)
    assert code == 0, error
    first, *others = read(sample.output)["phone_results"]
    assert first["decision"] == "not_evaluated" and first["reason_codes"]
    assert [p["target_phone"] for p in others] == TARGETS[1:]


@pytest.mark.parametrize(
    ("text", "mentions"),
    [("alignment:\n  mfa:\n    beam: 0\n", "beam"), ("alignment:\n  mfa:\n    beem: 1\n", "beem")],
)
def test_invalid_m2_configuration_stops_before_anything_is_written(tmp_path, text, mentions):
    (tmp_path / "bad.yaml").write_text(text, encoding="utf-8")
    command = m2_command(
        ["align-mfa", "--config", str(tmp_path / "bad.yaml"), "--corpus", str(tmp_path),
         "--output", str(tmp_path / "out")]
    )  # fmt: skip
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 3  # asa-m2's exit code for configuration errors
    assert "invalid configuration" in result.stderr and mentions in result.stderr
    assert "Traceback" not in result.stderr and not (tmp_path / "out").exists()
