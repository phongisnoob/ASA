from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import demo_cli
from scripts.checks import CheckStatus
from scripts.demo_pipeline import stages
from tools.module_roots import pythonpath_with

REPO = Path(__file__).resolve().parents[2]
M3_SRC = REPO / "modules" / "m3" / "src"
if str(M3_SRC) not in sys.path:
    sys.path.insert(0, str(M3_SRC))


def _audio_info(sample_rate: int = 16000, channels: int = 1, duration: float = 1.0):
    return SimpleNamespace(
        format="WAV",
        sample_rate=sample_rate,
        channels=channels,
        duration_s=duration,
    )


def _valid_state(xlsr_dir: Path, layer: int | None = 18) -> dict:
    class_order = ["<blank>"] + [f"PHONE{i}" for i in range(1, 40)]
    return {
        "num_classes": 40,
        "class_order": class_order,
        "resolved_model_revision": demo_cli.PINNED_REVISION,
        "hidden_state_layer": layer,
        "experiment_label": "experimental" if layer is not None else None,
        "fold_id": 2,
        "seed": 52,
        "held_out_speaker": "HQTV",
        "config": {
            "model": {
                "checkpoint": str(xlsr_dir.resolve()),
                "revision": demo_cli.PINNED_REVISION,
                "hidden_state_layer": layer,
            }
        },
    }


def _make_inputs(tmp_path: Path, *, layer: int | None = 18):
    audio = tmp_path / "synthetic_audio.wav"
    audio.write_bytes(b"synthetic test placeholder; audio probe is mocked")
    checkpoint = tmp_path / "synthetic_checkpoint.pt"
    checkpoint.write_bytes(b"synthetic checkpoint placeholder; reader is mocked")
    xlsr = tmp_path / "synthetic_xlsr"
    xlsr.mkdir()
    (xlsr / "model_manifest.json").write_text(
        json.dumps(
            {
                "repo_id": "facebook/wav2vec2-xls-r-300m",
                "resolved_revision": demo_cli.PINNED_REVISION,
                "checkpoint_file": "synthetic_weights.bin",
            }
        ),
        encoding="utf-8",
    )
    (xlsr / "synthetic_weights.bin").write_bytes(b"synthetic test placeholder")
    args = demo_cli.build_parser().parse_args(
        [
            "--audio",
            str(audio),
            "--script",
            "hello synthetic test",
            "--checkpoint",
            str(checkpoint),
            "--xlsr-dir",
            str(xlsr),
            "--mfa-acoustic-model",
            "english_us_arpa",
            "--expect-layer",
            "18",
            "--output",
            str(tmp_path / "synthetic_result.json"),
        ]
    )
    state = _valid_state(xlsr, layer)
    deps = demo_cli.Dependencies(
        which=lambda name: f"/synthetic/bin/{name}",
        runner=lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "english_us_arpa\n", ""),
        audio_probe=lambda path: _audio_info(),
        checkpoint_reader=lambda path, interpreter: state,
        device_probe=lambda interpreter: "cpu",
    )
    return args, deps, state, audio, checkpoint, xlsr


def _check(report: demo_cli.Preflight, name: str) -> demo_cli.Check:
    return next(item for item in report.checks if item.name == name)


@pytest.mark.parametrize(
    ("field", "check_name", "detail"),
    [
        ("audio", "WAV", "pass --audio file.wav"),
        ("script", "Kịch bản", "pass --script TEXT or --script-file PATH"),
        ("checkpoint", "M3 checkpoint", "pass --checkpoint file.pt"),
        ("xlsr_dir", "XLS-R", "pass --xlsr-dir DIRECTORY"),
        (
            "mfa_acoustic_model",
            "MFA acoustic model",
            "pass --mfa-acoustic-model NAME_OR_PATH",
        ),
    ],
)
def test_preflight_reports_each_missing_required_argument_with_exit_code(
    tmp_path, field, check_name, detail
):
    args, deps, _, _, _, _ = _make_inputs(tmp_path)
    if field == "audio":
        args.audio = None
    elif field == "script":
        args.script = None
    else:
        setattr(args, field, None)
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    assert _check(report, check_name).status == CheckStatus.MISSING
    assert _check(report, check_name).detail == detail


@pytest.mark.parametrize("command", ["asa-m2", "asa-m3", "asa-m4", "mfa"])
def test_preflight_reports_each_missing_cli_in_path(tmp_path, command):
    args, deps, *_ = _make_inputs(tmp_path)
    deps = demo_cli.Dependencies(
        which=lambda name: None if name == command else f"/synthetic/bin/{name}",
        runner=deps.runner,
        audio_probe=deps.audio_probe,
        checkpoint_reader=deps.checkpoint_reader,
        device_probe=deps.device_probe,
    )
    report = demo_cli.preflight(args, deps)
    label = {
        "asa-m2": "asa-m2 CLI",
        "asa-m3": "asa-m3 CLI",
        "asa-m4": "asa-m4 CLI",
        "mfa": "MFA CLI",
    }[command]
    assert report.exit_code == 2
    assert _check(report, label) == demo_cli.Check(
        label, CheckStatus.MISSING, f"{command} is missing from PATH"
    )


def test_preflight_reports_missing_calibration_file(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    args.calibration = tmp_path / "missing_synthetic_calibration.json"
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    assert _check(report, "M4 calibration").status == CheckStatus.MISSING
    assert (
        _check(report, "M4 calibration").detail == f"calibration file not found: {args.calibration}"
    )


def test_preflight_rejects_empty_script(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    args.script = " \t\n"
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    assert _check(report, "Kịch bản") == demo_cli.Check(
        "Kịch bản", CheckStatus.ERROR, "script must contain non-whitespace text"
    )


def test_preflight_reports_missing_mfa_acoustic_model(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    deps = demo_cli.Dependencies(
        which=deps.which,
        runner=lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, "other_model\n", ""
        ),
        audio_probe=deps.audio_probe,
        checkpoint_reader=deps.checkpoint_reader,
        device_probe=deps.device_probe,
    )
    report = demo_cli.preflight(args, deps)
    model_check = _check(report, "MFA acoustic model")
    assert report.exit_code == 2
    assert model_check.status == CheckStatus.MISSING
    assert model_check.detail == (
        "'english_us_arpa' is not installed; pass an installed model path or install it with "
        "`mfa model download acoustic english_us_arpa`"
    )


def test_preflight_resolves_relative_local_mfa_model_path(tmp_path, monkeypatch):
    args, deps, *_ = _make_inputs(tmp_path)
    model_dir = tmp_path / "synthetic_mfa_model"
    model_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    args.mfa_acoustic_model = model_dir.name
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 0
    assert report.mfa_acoustic_model == str(model_dir.resolve())


def test_run_demo_stops_at_preflight_and_returns_nonzero_for_missing_inputs(tmp_path, capsys):
    args = demo_cli.build_parser().parse_args([])
    args.output = tmp_path / "synthetic_preflight_result.json"
    deps = demo_cli.Dependencies(
        which=lambda name: None,
        runner=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("preflight must not run model or pipeline commands")
        ),
        audio_probe=lambda path: _audio_info(),
        checkpoint_reader=lambda path, interpreter: {},
        device_probe=lambda interpreter: "cpu",
    )
    assert demo_cli.run_demo(args, deps) == 2
    assert (
        capsys.readouterr().out.splitlines()[0]
        == f"analysis_status=not_run | {demo_cli.UNCALIBRATED_NOTE}"
    )


def test_preflight_reports_missing_xlsr_weight_file(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    (args.xlsr_dir / "synthetic_weights.bin").unlink()
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    check = _check(report, "XLS-R")
    assert check.status == CheckStatus.MISSING
    assert "encoder weight file not found" in check.detail


def test_preflight_reports_missing_xlsr_manifest(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    (args.xlsr_dir / "model_manifest.json").unlink()
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    assert _check(report, "XLS-R").status == CheckStatus.MISSING
    assert _check(report, "XLS-R").detail.endswith("model_manifest.json")


def test_preflight_reports_unreadable_checkpoint(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    deps = demo_cli.Dependencies(
        which=deps.which,
        runner=deps.runner,
        audio_probe=deps.audio_probe,
        checkpoint_reader=lambda path, interpreter: (_ for _ in ()).throw(
            ValueError("synthetic unreadable checkpoint")
        ),
        device_probe=deps.device_probe,
    )
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    assert _check(report, "M3 checkpoint").status == CheckStatus.ERROR
    assert (
        _check(report, "M3 checkpoint").detail
        == "checkpoint could not be read: ValueError: synthetic unreadable checkpoint"
    )


def test_preflight_reports_wrong_xlsr_revision(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    manifest_path = args.xlsr_dir / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["resolved_revision"] = "wrong-synthetic-revision"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = demo_cli.preflight(args, deps)
    assert report.exit_code == 2
    check = _check(report, "XLS-R")
    assert check.status == CheckStatus.ERROR
    assert "expected 1a640f32ac3e39899438a2931f9924c02f080a54" in check.detail


def test_expect_layer_18_fails_when_checkpoint_does_not_record_a_layer(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path, layer=None)
    report = demo_cli.preflight(args, deps)
    check = _check(report, "M3 checkpoint")
    assert report.exit_code == 2
    assert check.status == CheckStatus.ERROR
    assert "hidden_state_layer=None; experiment_label=None; num_classes=40;" in check.detail
    assert check.detail.endswith(
        "checkpoint does not record hidden_state_layer; --expect-layer 18 requires a layer-18 "
        "checkpoint"
    )


@pytest.mark.parametrize(
    ("sample_rate", "channels", "duration", "expected"),
    [
        (8000, 1, 1.0, "sample rate is 8000 Hz, expected 16000 Hz"),
        (16000, 2, 1.0, "audio has 2 channels, expected mono"),
        (16000, 1, 31.0, "duration is 31s, expected >0 and <= 30s"),
    ],
)
def test_preflight_rejects_audio_m2_would_otherwise_normalize(
    tmp_path, sample_rate, channels, duration, expected
):
    args, deps, *_ = _make_inputs(tmp_path)
    deps = demo_cli.Dependencies(
        which=deps.which,
        runner=deps.runner,
        audio_probe=lambda path: _audio_info(sample_rate, channels, duration),
        checkpoint_reader=deps.checkpoint_reader,
        device_probe=deps.device_probe,
    )
    report = demo_cli.preflight(args, deps)
    check = _check(report, "WAV")
    assert report.exit_code == 2
    assert check.status == CheckStatus.ERROR
    assert expected in check.detail


def test_m4_synthetic_fixture_renders_one_row_per_canonical_phone(tmp_path):
    fixture_source = (
        REPO / "modules" / "m4" / "examples" / "example_outputs" / "S001_mdd.uncalibrated.json"
    )
    fixture = tmp_path / f"synthetic_{fixture_source.name}"
    fixture.write_bytes(fixture_source.read_bytes())
    result = json.loads(fixture.read_text(encoding="utf-8"))
    m2_source = REPO / "modules" / "m4" / "examples" / "m3_output_contract" / "S001.json"
    m2_fixture = tmp_path / "synthetic_S001_m2.json"
    m2_fixture.write_bytes(m2_source.read_bytes())
    m2_record = json.loads(m2_fixture.read_text(encoding="utf-8"))
    assert "synthetic" in fixture.name and "synthetic" in m2_fixture.name
    table = demo_cli.render_evidence_table(result, m2_record=m2_record, synthetic_fixture=True)
    rows = table.splitlines()
    assert rows[0].startswith("| fixture | Từ | Âm chuẩn |")
    assert len(rows) == len(result["phone_results"]) + 2
    assert "SYNTHETIC_FIXTURE_TEST_ONLY" in rows[2]
    assert "think" in rows[2] and "TH" in rows[2] and "substitution:S" in rows[2]
    assert "-9.152499" in rows[2] and "-9.104886" in rows[2]

    assert demo_cli.canonical_phone_sequence(m2_record) == [
        "TH",
        "IH",
        "NG",
        "K",
        "S",
        "IH",
        "NG",
    ]


def test_calibration_changes_first_analysis_line_and_names_speakers():
    uncalibrated = demo_cli.analysis_header("scored_uncalibrated", None)
    calibrated = demo_cli.analysis_header(
        "scored_calibrated",
        {"id": "cal-SYNTHETIC-DEMO-ONLY", "development_speakers": ["SYNTHETIC_DEV"]},
    )
    assert uncalibrated == f"analysis_status=scored_uncalibrated | {demo_cli.UNCALIBRATED_NOTE}"
    assert calibrated == (
        "analysis_status=scored_calibrated | calibration_id=cal-SYNTHETIC-DEMO-ONLY | "
        "calibrated_on_speakers=SYNTHETIC_DEV"
    )


def test_synthetic_l2arctic_manual_reference_per_is_a_wiring_check(tmp_path):
    speaker = tmp_path / "SYNTHETIC_SPK"
    audio = speaker / "wav" / "SYNTHETIC_SAMPLE.wav"
    annotation = speaker / "annotation" / "SYNTHETIC_SAMPLE.TextGrid"
    audio.parent.mkdir(parents=True)
    annotation.parent.mkdir(parents=True)
    audio.write_bytes(b"synthetic placeholder; no audio is read")
    annotation.write_text(
        """File type = "ooTextFile"
Object class = "TextGrid"

item [1]:
    class = "IntervalTier"
    name = "phones"
    intervals: size = 4
    intervals [1]:
        xmin = 0
        xmax = 0.1
        text = "AA"
    intervals [2]:
        xmin = 0.1
        xmax = 0.2
        text = "TH,S,s"
    intervals [3]:
        xmin = 0.2
        xmax = 0.3
        text = "IH,sil,d"
    intervals [4]:
        xmin = 0.3
        xmax = 0.4
        text = "sil,AE,a"
""",
        encoding="utf-8",
    )

    result = demo_cli.l2arctic_per_check(audio, ["AA", "TH", "AE"])

    assert result["status"] == "computed"
    assert result["synthetic"] is True
    assert result["reference_phones"] == 3
    assert result["substitutions"] == 1
    assert result["deletions"] == 0
    assert result["insertions"] == 0
    assert result["per_percent"] == pytest.approx(100 / 3)
    assert "not an evaluation" in result["purpose"]


def test_insertion_candidate_and_missing_canonical_phone_are_visible():
    result = {
        "phone_results": [
            {
                "canonical_phone_index": 0,
                "word": "synthetic",
                "target_phone": "S",
                "start_time": 0.0,
                "end_time": 0.1,
                "predicted_phone_hypothesis": "S",
                "target_mean_log_posterior": -0.2,
                "log_margin": 0.1,
                "decision": "uncertain",
                "error_candidate": None,
            }
        ],
        "insertion_candidates": [
            {
                "word": "synthetic",
                "decoded_phone": "T",
                "start_time": 0.15,
                "end_time": 0.2,
                "decoded_confidence": 0.8,
                "candidate_type": "insertion",
            }
        ],
    }
    m2_record = {
        "canonical_phones": [
            {"index": 0, "word_index": 0, "base_phone": "S"},
            {"index": 1, "word_index": 0, "base_phone": "IH"},
        ],
        "tokens": ["synthetic"],
    }
    table = demo_cli.render_evidence_table(result, m2_record=m2_record, synthetic_fixture=True)
    rows = table.splitlines()
    assert len(rows) == 5
    assert "SYNTHETIC_FIXTURE_TEST_ONLY" in rows[2]
    assert "IH" in rows[3] and "not_evaluated" in rows[3]
    assert "∅ (chèn)" in rows[4] and "insertion:T" in rows[4]


def _layer_encoder():
    """A fake XLS-R: layer 18 is all ones and every other layer all minus ones.

    Like the real encoder it answers on the device and in the dtype of its input.
    """
    import torch

    class LayerEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=1024,
                num_hidden_layers=18,
                _commit_hash=demo_cli.PINNED_REVISION,
            )
            self.input_devices = []

        def forward(self, input_values, attention_mask=None, output_hidden_states=False):
            self.input_devices.append(input_values.device.type)
            ones = input_values.new_ones((1, 2, 1024))
            hidden_layers = [-ones] * 17 + [ones]
            return SimpleNamespace(
                last_hidden_state=hidden_layers[-1],
                hidden_states=(ones * 0, *hidden_layers) if output_hidden_states else None,
            )

        def _get_feat_extract_output_lengths(self, lengths):
            return torch.tensor([2], device=lengths.device)

    return LayerEncoder()


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_fake_encoder_answers_on_the_device_and_dtype_of_its_input(dtype):
    """PyTorch's "meta" device stands for any device but the CPU, so this needs no GPU."""
    import torch

    audio = torch.empty((1, 16000), device="meta", dtype=getattr(torch, dtype))
    output = _layer_encoder()(audio, output_hidden_states=True)
    for tensor in (output.last_hidden_state, *output.hidden_states):
        assert (tensor.device, tensor.dtype) == (audio.device, audio.dtype)


@pytest.mark.parametrize("device", ["cpu", "cuda", None])
def test_asa_m3_predict_uses_saved_layer_18_with_fake_encoder(monkeypatch, tmp_path, device):
    """``None`` is what asa-m3 uses: CUDA where there is one, else the CPU."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("this machine has no CUDA device")
    expected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    from asa_m3 import inference
    from asa_m3.model import FrozenXLSRCTC

    class FakeInventory:
        num_classes = 40
        blank_id = 0
        class_order = ["<blank>"] + [f"PHONE{i}" for i in range(1, 40)]

    states = {}
    for layer in (18, 17):
        weights = torch.zeros((40, 1024))
        weights[1, 0] = 1.0
        weights[2, 0] = -1.0
        states[layer] = {
            "config": {
                "model": {
                    "checkpoint": "synthetic-encoder",
                    "revision": demo_cli.PINNED_REVISION,
                    "encoder_frozen": True,
                    "num_classes": 40,
                    "blank_id": 0,
                    "hidden_state_layer": layer,
                },
                "audio": {
                    "sample_rate": 16000,
                    "mono": True,
                    "max_duration_seconds": None,
                },
            },
            "hidden_state_layer": layer,
            "experiment_label": "experimental",
            "num_classes": 40,
            "ctc_blank_id": 0,
            "hidden_size": 1024,
            "class_order": FakeInventory.class_order,
            "requested_model_revision": demo_cli.PINNED_REVISION,
            "resolved_model_revision": demo_cli.PINNED_REVISION,
            "model_id": "SYNTHETIC-ENCODER",
            "head": {"weight": weights, "bias": torch.zeros(40)},
        }

    active_state = {"value": states[18]}
    captured = []
    constructed_layers = []
    encoders = []
    xlsr_dir = tmp_path / "synthetic-xlsr"

    monkeypatch.setattr(
        inference,
        "verify_checkpoint_metadata",
        lambda *args, **kwargs: {
            "fold": 1,
            "seed": 42,
            "sha256": "0" * 64,
            "metadata": {"fold_id": 1, "seed": 42},
        },
    )
    monkeypatch.setattr(
        inference,
        "load_checkpoint_safely",
        lambda *args, **kwargs: active_state["value"],
    )
    monkeypatch.setattr(
        inference,
        "verify_local_xlsr_snapshot",
        lambda *args, **kwargs: {"resolved_revision": demo_cli.PINNED_REVISION},
    )
    monkeypatch.setattr(inference, "validate_checkpoint_provenance", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        inference,
        "verify_m2_audio",
        lambda *args, **kwargs: (
            tmp_path / "synthetic_canonical.wav",
            "synthetic-audio-hash",
            "synthetic-manifest-hash",
            "SYNTHETIC_SPK",
        ),
    )
    monkeypatch.setattr(
        inference,
        "load_canonical_audio",
        lambda *args, **kwargs: (np.zeros(16000, dtype=np.float32), 16000),
    )
    monkeypatch.setattr(
        inference,
        "frame_intervals",
        lambda *args, **kwargs: (
            np.array([0.0, 0.5]),
            np.array([0.5, 1.0]),
            np.array([0.25, 0.75]),
        ),
    )

    def fake_model(checkpoint, revision, num_classes, hidden_state_layer=None):
        constructed_layers.append(hidden_state_layer)
        encoders.append(_layer_encoder())
        return FrozenXLSRCTC(
            checkpoint=checkpoint,
            revision=revision,
            num_classes=num_classes,
            encoder=encoders[-1],
            hidden_state_layer=hidden_state_layer,
        )

    monkeypatch.setattr(inference, "FrozenXLSRCTC", fake_model)

    def fake_export(
        sample_id,
        speaker_id,
        audio_path,
        sample_rate,
        probabilities,
        starts,
        ends,
        inventory,
        output_dir_arg,
        model_name,
        revision,
        provenance,
        model_provenance=None,
    ):
        captured.append(probabilities.copy())
        output_dir = tmp_path / f"synthetic_export_layer_{len(captured)}"
        output_dir.mkdir()
        json_path = output_dir / f"{sample_id}.m3.json"
        scores_path = output_dir / f"{sample_id}.m3.npz"
        json_path.write_text(
            json.dumps(
                {
                    "audio_sha256": provenance["canonical_audio_sha256"],
                    "synthetic": True,
                }
            ),
            encoding="utf-8",
        )
        np.savez(scores_path, scores=probabilities)
        return json_path, scores_path

    monkeypatch.setattr(inference, "export_m4", fake_export)
    for layer in (18, 17):
        active_state["value"] = states[layer]
        inference.predict(
            tmp_path / "synthetic_input.wav",
            "SYNTHETIC_SAMPLE",
            "SYNTHETIC_SPK",
            tmp_path / "synthetic_checkpoint.pt",
            FakeInventory(),
            tmp_path / f"synthetic_predictions_{layer}",
            "SYNTHETIC-ENCODER",
            tmp_path / "synthetic_manifest.csv",
            xlsr_dir=xlsr_dir,
            device=device,
        )

    assert constructed_layers == [18, 17]
    assert [encoder.input_devices for encoder in encoders] == [[expected_device]] * 2
    assert [scores.shape for scores in captured] == [(2, 40), (2, 40)]
    assert not np.array_equal(captured[0], captured[1])
    assert captured[0].argmax(axis=-1).tolist() == [1, 1]
    assert captured[1].argmax(axis=-1).tolist() == [2, 2]


@pytest.mark.parametrize("keep", [False, True])
def test_pipeline_runs_the_service_cli_chain_and_writes_a_synthetic_report(
    monkeypatch, tmp_path, capsys, keep
):
    args, deps, _, _, checkpoint, _ = _make_inputs(tmp_path)
    calibration = REPO / "modules" / "m4" / "examples" / "synthetic_calibration_artifact.json"
    args.calibration = calibration
    args.output = tmp_path / f"synthetic_demo_result_keep_{keep}.json"
    args.keep = keep
    # The workspace settings are looked up by the stage runner, so patch them there.
    monkeypatch.setattr(stages, "REPO_ROOT", tmp_path / "synthetic_repo")
    monkeypatch.setattr(stages, "SAMPLE_ID_PREFIX", "SYNTHETIC_DEMO_")
    monkeypatch.setattr(stages, "MANIFEST_FILENAME", "synthetic_input_manifest.csv")
    m2_record = {
        "sample_id": "",
        "canonical_phones": [{"index": 0, "word_index": 0, "word": "hello", "base_phone": "HH"}],
        "alignment_metadata": {"status": "success"},
        "provenance": {"synthetic": True},
    }
    m4_result = {
        "kind": "asa_m4_mdd_result",
        "sample_id": "",
        "speaker_id": "SYNTHETIC_SPK",
        "analysis_status": "scored_calibrated",
        "synthetic": True,
        "phone_results": [
            {
                "word": "hello",
                "target_phone": "HH",
                "start_time": 0.0,
                "end_time": 0.1,
                "predicted_phone_hypothesis": "HH",
                "target_mean_log_posterior": -0.2,
                "log_margin": 0.3,
                "decision": "uncertain",
                "error_candidate": None,
            }
        ],
    }
    seen_commands = []

    def fake_runner(command, **kwargs):
        seen_commands.append((command, kwargs))
        if command[0].endswith("mfa") and command[1:] == ["model", "list", "acoustic"]:
            return subprocess.CompletedProcess(command, 0, "english_us_arpa\n", "")
        if command[0].endswith("asa-m2") and command[1] == "prepare-corpus":
            manifest_path = Path(command[command.index("--manifest") + 1])
            corpus_dir = Path(command[command.index("--output") + 1])
            assert "synthetic" in manifest_path.name
            csv_module = __import__("csv")
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                reader = csv_module.DictReader(stream)
                fields = list(reader.fieldnames or [])
                rows = list(reader)
            if "synthetic" not in fields:
                fields.append("synthetic")
                for item in rows:
                    item["synthetic"] = "true"
                with manifest_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv_module.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            row = rows[0]
            assert row["synthetic"] == "true"
            sample_id = row["sample_id"]
            canonical_rel = "audio/synthetic_canonical.wav"
            canonical_path = corpus_dir / canonical_rel
            canonical_path.parent.mkdir(parents=True, exist_ok=True)
            canonical_path.write_bytes(b"synthetic canonical audio placeholder")
            corpus_dir.mkdir(parents=True, exist_ok=True)
            (corpus_dir / "corpus_manifest.json").write_text(
                json.dumps(
                    {
                        "synthetic": True,
                        "samples": [
                            {
                                "sample_id": sample_id,
                                "audio": {"output_wav": canonical_rel},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0].endswith("asa-m2") and command[1] == "validate-corpus":
            return subprocess.CompletedProcess(command, 0, '{"ok": true, "issues": []}', "")
        if command[0].endswith("asa-m2") and command[1] == "align-mfa":
            corpus_dir = Path(command[command.index("--corpus") + 1])
            align_dir = Path(command[command.index("--output") + 1])
            sample_id = json.loads(
                (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
            )["samples"][0]["sample_id"]
            m2_record["sample_id"] = sample_id
            output = align_dir / "json" / f"{sample_id}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(m2_record), encoding="utf-8")
            assert command[command.index("--mode") + 1] == "legacy"
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0].endswith("asa-m3") and command[1] == "predict":
            sample_id = command[command.index("--sample-id") + 1]
            m3_dir = Path(command[command.index("--output") + 1])
            m3_dir.mkdir(parents=True, exist_ok=True)
            (m3_dir / f"{sample_id}.m3.json").write_text(
                json.dumps({"sample_id": sample_id, "synthetic": True}),
                encoding="utf-8",
            )
            np.savez(
                m3_dir / f"{sample_id}.m3.npz",
                decoded_phones=np.array(["HH", "AH"], dtype="U8"),
            )
            assert command[command.index("--checkpoint") + 1] == str(checkpoint.resolve())
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0].endswith("asa-m4") and command[1] == "inspect-calibration":
            return _real_m4_inspection(command, **kwargs)
        if command[0].endswith("asa-m4") and command[1] == "analyze":
            sample_id = json.loads(
                Path(command[command.index("--m2-json") + 1]).read_text(encoding="utf-8")
            )["sample_id"]
            m4_result["sample_id"] = sample_id
            output = Path(command[command.index("--output") + 1])
            output.write_text(json.dumps(m4_result), encoding="utf-8")
            assert "--calibration" in command and command[
                command.index("--calibration") + 1
            ] == str(calibration.resolve())
            assert "--phone-to-id" in command and "--m3-scores" in command and "--quiet" in command
            return subprocess.CompletedProcess(command, 0, "", "")
        raise AssertionError(f"unexpected synthetic command: {command}")

    deps = demo_cli.Dependencies(
        which=deps.which,
        runner=fake_runner,
        audio_probe=deps.audio_probe,
        checkpoint_reader=deps.checkpoint_reader,
        device_probe=deps.device_probe,
        decoded_reader=lambda path, interpreter: ["HH", "AH"],
    )
    assert demo_cli.run_demo(args, deps) == 0
    console = capsys.readouterr().out
    assert console.splitlines()[0] == (
        "analysis_status=scored_calibrated | calibration_id=cal-SYNTHETIC-DEMO-ONLY | "
        "calibrated_on_speakers=SYNTHETIC_DEV"
    )
    assert "SYNTHETIC_FIXTURE_TEST_ONLY" in console
    assert "Chuỗi giải mã tự do: HH AH" in console
    assert "Chuỗi âm chuẩn:      HH" in console
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    assert payload["synthetic"] is True
    assert payload["checkpoint"]["hidden_state_layer"] == 18
    assert payload["canonical_phone_sequence"] == ["HH"]
    assert payload["free_decoded_phone_sequence"] == ["HH", "AH"]
    assert payload["per_check"]["status"] == "not_applicable"
    assert set(payload["timings_seconds"]) == {
        "prepare-corpus",
        "validate-corpus",
        "align-mfa",
        "asa-m3 predict",
        "PER wiring check",
        "asa-m4 analyze",
        "total",
    }
    assert [command[0][1] for command in seen_commands if command[0][0].endswith("asa-m2")] == [
        "prepare-corpus",
        "validate-corpus",
        "align-mfa",
    ]
    workspaces = list((tmp_path / "synthetic_repo" / ".tmp").glob("demo-cli-*"))
    if keep:
        assert len(workspaces) == 1 and workspaces[0].is_dir()
        assert payload["retained_workspace"] == str(workspaces[0])
    else:
        assert not workspaces


# ---------------------------------------------------------------------------- failure paths
def _failing_alignment_deps(deps):
    """M2 corpus preparation succeeds; MFA alignment exits non-zero."""

    def runner(command, **kwargs):
        if command[0].endswith("mfa"):
            return subprocess.CompletedProcess(command, 0, "english_us_arpa\n", "")
        if command[1] == "align-mfa":
            return subprocess.CompletedProcess(command, 3, "", "synthetic MFA failure")
        if command[1] == "validate-corpus":
            return subprocess.CompletedProcess(command, 0, '{"ok": true}', "")
        return subprocess.CompletedProcess(command, 0, "", "")

    return dataclasses.replace(deps, runner=runner)


@pytest.mark.parametrize("keep", [False, True])
def test_failed_stage_reports_timings_and_handles_workspace(monkeypatch, tmp_path, capsys, keep):
    args, deps, *_ = _make_inputs(tmp_path)
    args.keep = keep
    monkeypatch.setattr(stages, "REPO_ROOT", tmp_path / "synthetic_repo")
    report = demo_cli.preflight(args, deps)
    assert report.ok

    with pytest.raises(demo_cli.StageFailure) as failure:
        stages._run_pipeline(args, report, _failing_alignment_deps(deps))

    error = failure.value
    assert (error.stage, error.returncode) == ("align-mfa", 3)
    assert {"prepare-corpus", "validate-corpus", "align-mfa", "total"} <= set(error.timings)
    assert error.workspace is not None
    assert Path(error.workspace).exists() is keep
    assert not args.output.exists()


def test_run_demo_prints_the_failed_stage(monkeypatch, tmp_path, capsys):
    args, deps, *_ = _make_inputs(tmp_path)
    monkeypatch.setattr(stages, "REPO_ROOT", tmp_path / "synthetic_repo")
    assert demo_cli.run_demo(args, _failing_alignment_deps(deps)) == 1
    out = capsys.readouterr().out
    assert "align-mfa" in out and "synthetic MFA failure" in out and "Mã thoát: 3" in out


def test_ready_inputs_refuses_a_preflight_without_a_device(tmp_path):
    args, deps, *_ = _make_inputs(tmp_path)
    report = demo_cli.preflight(args, deps)
    report.m3_device = None
    with pytest.raises(demo_cli.StageFailure, match="M3 runtime device"):
        report.ready_inputs()


# ------------------------------------------------------------- calibration preflight
CALIBRATION = REPO / "modules" / "m4" / "examples" / "synthetic_calibration_artifact.json"


def _real_m4_inspection(command, **kwargs):
    """Run the real M4 command; only the console script's location is replaced."""
    return subprocess.run(
        [sys.executable, "-m", "asa_m4.cli", *command[1:]],
        env=pythonpath_with("m4", kwargs.pop("env", None)),
        **kwargs,
    )


def _calibration_case(tmp_path, *, inspect=_real_m4_inspection, edit=None, raw=None):
    """Demo inputs with a calibration file, and the list of commands that were started."""
    args, deps, *_ = _make_inputs(tmp_path)
    args.calibration = tmp_path / "calibration.json"
    data = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if edit is not None:
        edit(data)
    args.calibration.write_text(json.dumps(data) if raw is None else raw, encoding="utf-8")
    started = []

    def runner(command, **kwargs):
        started.append([Path(command[0]).name, *command[1:]])
        if command[1] == "inspect-calibration":
            return inspect(command, **kwargs)
        if command[0].endswith("mfa"):
            return subprocess.CompletedProcess(command, 0, "english_us_arpa\n", "")
        raise AssertionError(f"started before the preflight passed: {command}")

    return args, dataclasses.replace(deps, runner=runner), started


def test_preflight_accepts_the_calibration_that_m4_loads(tmp_path):
    args, deps, started = _calibration_case(tmp_path)
    report = demo_cli.preflight(args, deps)
    assert report.ok
    assert _check(report, "M4 calibration").detail == (
        "id=cal-SYNTHETIC-DEMO-ONLY; calibrated on speakers=SYNTHETIC_DEV"
    )
    assert report.calibration == {
        "id": "cal-SYNTHETIC-DEMO-ONLY",
        "development_speakers": ["SYNTHETIC_DEV"],
        "path": str(args.calibration.resolve()),
    }
    # The same inventory and file that `asa-m4 analyze` will get.
    (inspection,) = [command for command in started if command[1] == "inspect-calibration"]
    assert inspection[0] == "asa-m4"
    assert inspection[inspection.index("--calibration") + 1] == str(args.calibration.resolve())
    assert inspection[inspection.index("--phone-to-id") + 1] == str(stages.M2_PHONE_TO_ID)


def test_preflight_shows_names_outside_the_windows_code_page(tmp_path):
    args, deps, _ = _calibration_case(
        tmp_path, edit=lambda d: d["development_data"].update(speaker_ids=["Đoàn", "José"])
    )
    report = demo_cli.preflight(args, deps)
    assert report.calibration is not None, _check(report, "M4 calibration").detail
    assert report.calibration["development_speakers"] == ["Đoàn", "José"]


def test_preflight_without_calibration_stays_uncalibrated_and_asks_m4_nothing(tmp_path):
    args, deps, started = _calibration_case(tmp_path)
    args.calibration = None
    report = demo_cli.preflight(args, deps)
    assert report.ok and report.calibration is None
    assert "uncalibrated" in _check(report, "M4 calibration").detail
    assert all(command[0] == "mfa" for command in started)


@pytest.mark.parametrize(
    ("edit", "raw", "reason"),
    [
        (None, "{not json", "Cannot read calibration artifact"),
        (None, "[]", "must be an object"),
        (lambda d: d.update(kind="asa_m4_mdd_result"), None, "Not an M4 calibration artifact"),
        (lambda d: d.update(schema_version="9.9"), None, "Unsupported calibration schema_version"),
        (lambda d: d.pop("global_model"), None, "missing 'global_model'"),
        (lambda d: d["global_model"].update(threshold="0"), None, "global_model.threshold"),
        (lambda d: d.update(uncertain_band_width=-1), None, "uncertain_band_width"),
        (lambda d: d["inventory"].update(version="0.0.1"), None, "but M4 uses"),
        (
            lambda d: d["inventory"].update(fingerprint_sha256="0" * 64),
            None,
            "fingerprint differs",
        ),
        (
            lambda d: d["development_data"].update(m3_hidden_state_layer=18),
            None,
            "m3_checkpoint_sha256",
        ),
        (lambda d: d["development_data"].update(speaker_ids=[]), None, "speaker_ids"),
    ],
)
def test_a_calibration_that_m4_refuses_stops_the_run_before_m2_and_m3(
    tmp_path, capsys, edit, raw, reason
):
    args, deps, started = _calibration_case(tmp_path, edit=edit, raw=raw)
    assert demo_cli.run_demo(args, deps) == 2
    out = capsys.readouterr().out
    assert "Preflight: FAIL" in out and reason in out and "Traceback" not in out
    assert {command[1] for command in started} == {"model", "inspect-calibration"}
    assert not args.output.exists()


def _raises(error):
    def inspect(command, **kwargs):
        raise error

    return inspect


def _prints(returncode, stdout="", stderr=""):
    return lambda command, **kwargs: subprocess.CompletedProcess(
        command, returncode, stdout, stderr
    )


@pytest.mark.parametrize(
    ("inspect", "reason"),
    [
        (_raises(FileNotFoundError("asa-m4")), "could not be run"),
        (_raises(subprocess.TimeoutExpired("asa-m4", 1)), "could not be run"),
        (
            _prints(1, stderr="Traceback (most recent call last):\nImportError: no numpy"),
            "ImportError: no numpy",
        ),
        (_prints(3), "exit code 3"),
        (_prints(0, stdout="not json"), "unexpected output"),
        (_prints(0, stdout="[]"), "unexpected output"),
    ],
)
def test_a_calibration_that_could_not_be_validated_is_never_used(tmp_path, inspect, reason):
    args, deps, _ = _calibration_case(tmp_path, inspect=inspect)
    report = demo_cli.preflight(args, deps)
    check = _check(report, "M4 calibration")
    assert check.status == CheckStatus.ERROR and report.exit_code == 2
    assert reason in check.detail and "Traceback" not in check.detail
    assert report.calibration is None


def test_a_calibration_cannot_be_validated_without_asa_m4(tmp_path):
    args, deps, started = _calibration_case(tmp_path)
    deps = dataclasses.replace(
        deps, which=lambda name: None if name == "asa-m4" else f"/synthetic/bin/{name}"
    )
    check = _check(demo_cli.preflight(args, deps), "M4 calibration")
    assert check.status == CheckStatus.ERROR and "asa-m4" in check.detail
    assert all(command[0] == "mfa" for command in started)
