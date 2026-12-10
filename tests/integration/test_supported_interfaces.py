from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M2 = ROOT / "modules/m2"
M3 = ROOT / "modules/m3"
M4 = ROOT / "modules/m4"


def _env(module: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(module / "src")
    if module == M3:
        env["ASA_M2_ROOT"] = str(M2)
        env["ASA_M4_ROOT"] = str(M4)
    return env


def test_m2_prepare_and_validate_use_supported_cli(tmp_path: Path) -> None:
    fixture_audio = M2 / "examples/audio/ex_001.wav"
    assert fixture_audio.is_file()
    input_manifest = tmp_path / "manifest.csv"
    with input_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("sample_id", "audio_path", "reference_text", "speaker_id")
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "SYNTHETIC_M2",
                "audio_path": str(fixture_audio),
                "reference_text": "hello world",
                "speaker_id": "SYNTHETIC",
            }
        )

    corpus = tmp_path / "prepared"
    prepare = subprocess.run(
        [
            sys.executable,
            "-m",
            "asa_m2.cli",
            "prepare-corpus",
            "--manifest",
            str(input_manifest),
            "--output",
            str(corpus),
            "--text-field",
            "reference_text",
            "--target-sample-rate",
            "16000",
        ],
        cwd=ROOT,
        env=_env(M2),
        text=True,
        capture_output=True,
        check=False,
    )
    assert prepare.returncode == 0, prepare.stderr
    data = json.loads((corpus / "corpus_manifest.json").read_text(encoding="utf-8"))
    assert data["kind"] == "asa_m2_corpus_manifest"
    assert len(data["samples"]) == 1
    assert data["samples"][0]["audio"]["output_sample_rate"] == 16000

    validate = subprocess.run(
        [sys.executable, "-m", "asa_m2.cli", "validate-corpus", "--corpus", str(corpus), "--json"],
        cwd=ROOT,
        env=_env(M2),
        text=True,
        capture_output=True,
        check=False,
    )
    assert validate.returncode == 0, validate.stderr
    assert json.loads(validate.stdout)["ok"] is True


def test_m3_cli_help_resolves_monorepo_modules() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "asa_m3.cli", "--help"],
        cwd=ROOT,
        env=_env(M3),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "predict" in result.stdout


def test_m4_analyze_cli_validates_synthetic_contract_fixture(tmp_path: Path) -> None:
    fixture = M4 / "examples/m3_output_contract"
    output = tmp_path / "synthetic-result.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "asa_m4.cli",
            "analyze",
            "--phone-to-id",
            str(M2 / "src/asa_m2/resources/phone_to_id.json"),
            "--m2-json",
            str(fixture / "S001.json"),
            "--m3-json",
            str(fixture / "S001.m3.json"),
            "--m3-scores",
            str(fixture / "S001.m3.npz"),
            "--output",
            str(output),
            "--quiet",
        ],
        cwd=ROOT,
        env=_env(M4),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["kind"] == "asa_m4_mdd_result"
    assert data["sample_id"] == "S001"
    assert data["analysis_status"] == "scored_uncalibrated"
    assert data["m3_source"]["model_name"] == "SYNTHETIC-NOT-A-MODEL"
