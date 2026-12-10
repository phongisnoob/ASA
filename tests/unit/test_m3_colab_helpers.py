from __future__ import annotations

import ast
import csv
import io
import json
import re
import sys
import time
import wave
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "modules/m3/src") not in sys.path:
    sys.path.insert(0, str(ROOT / "modules/m3/src"))

from scripts.colab.m3_colab_helpers import (  # noqa: E402
    assert_active_commit_matches_pin,
    assert_sufficient_cache_space,
    estimate_feature_cache_bytes,
    evaluate_torch_compatibility,
    inspect_environment,
    inspect_l2arctic_drive,
    is_fold_seed_complete,
    package_checkpoint_artifacts,
    prepare_effective_colab_config,
    run_colab_smoke_test,
    sha256_file,
    write_evaluation_provenance,
    write_fold_result_json,
)


def _synthetic_wav_bytes(duration_s: float = 0.2, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / sample_rate
    samples = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _synthetic_textgrid(phone: str = "AA", duration_s: float = 0.2) -> bytes:
    text = (
        'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
        'item [1]:\n    class = "IntervalTier"\n    name = "phones"\n'
        f"    intervals [1]:\n        xmin = 0\n        xmax = {duration_s}\n        text = "
        f'"{phone}"\n'
    )
    return text.encode("utf-8")


def _make_synthetic_speaker_zip(dest_dir: Path, speaker: str, count: int = 12) -> Path:
    archive_path = dest_dir / f"{speaker}.zip"
    wav_data = _synthetic_wav_bytes(0.25, 16000)
    tg_data = _synthetic_textgrid("AA", 0.25)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(count):
            stem = f"synthetic_{idx:03d}"
            zf.writestr(f"{speaker}/wav/{stem}.wav", wav_data)
            zf.writestr(f"{speaker}/annotation/{stem}.TextGrid", tg_data)
            zf.writestr(f"{speaker}/transcript/{stem}.txt", "synthetic utterance")
    return archive_path


class _SyntheticConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "hidden_size": 8,
                "conv_kernel": [4],
                "conv_stride": [2],
                "_commit_hash": "synthetic-rev",
            },
        )()
        self.proj = nn.Linear(4, 8, bias=False)

    def _get_feat_extract_output_lengths(self, lengths):
        return torch.div(lengths - 4, 2, rounding_mode="floor") + 1

    def forward(self, input_values, attention_mask=None):
        frames = input_values.unfold(1, 4, 2).mean(-1).unsqueeze(-1)
        feats = torch.cat([frames, frames.square(), torch.sin(frames), torch.cos(frames)], dim=-1)
        return type("Output", (), {"last_hidden_state": self.proj(feats)})()


class _SyntheticTinyCTC(nn.Module):
    def __init__(self, checkpoint, revision, num_classes, normalize_hidden_states=False):
        super().__init__()
        self.normalize_hidden_states = normalize_hidden_states
        self.encoder = _SyntheticConvEncoder()
        self.head = nn.Linear(8, num_classes)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def forward(self, input_values, attention_mask=None):
        with torch.no_grad():
            enc = self.encoder(input_values, attention_mask=attention_mask).last_hidden_state
        return self.classify_hidden_states(enc)

    def classify_hidden_states(self, hidden_states):
        if self.normalize_hidden_states:
            hidden_states = nn.functional.layer_norm(hidden_states, hidden_states.shape[-1:])
        return self.head(hidden_states)


def test_inspect_environment_reports_python_requirement(tmp_path):
    env = inspect_environment(
        min_python=(99, 0), work_dir=tmp_path, drive_dir=tmp_path / "missing_drive"
    )
    assert env["python_meets_m3_requirement"] is False
    assert env["drive_mounted"] is False
    assert "uv" in env["recommendation"]


def test_evaluate_torch_compatibility_keeps_cuda_torch_and_flags_cpu_only():
    req = ROOT / "modules/m3/requirements-ci.txt"
    keep = evaluate_torch_compatibility(
        req, installed_torch="2.5.1+cu124", installed_cuda="12.4", cuda_available=True
    )
    assert keep["action"] == "keep_colab_torch"
    assert keep["torch_install_spec"] is None
    assert all(not r.startswith("torch") for r in keep["non_torch_requirements"])

    reinstall = evaluate_torch_compatibility(
        req, installed_torch="2.5.1", installed_cuda=None, cuda_available=False
    )
    assert reinstall["action"] == "install_cuda_torch"
    assert reinstall["torch_install_spec"] == "torch==2.11.0"


def test_inspect_l2arctic_drive_counts_and_verifies_checksums(tmp_path):
    z1 = _make_synthetic_speaker_zip(tmp_path, "HQTV", count=3)
    z2 = _make_synthetic_speaker_zip(tmp_path, "PNV", count=2)
    sha_file = tmp_path / "checksums.txt"
    sha_file.write_text(
        f"{sha256_file(z1)}  HQTV.zip\n{sha256_file(z2)}  PNV.zip\n", encoding="utf-8"
    )

    report = inspect_l2arctic_drive(tmp_path, sha256_manifest=sha_file)
    assert report["speaker_count"] == 2
    assert report["total_wavs"] == 5
    assert report["total_manual_annotations"] == 5
    assert report["missing_required_speakers"] == ["THV", "TLV"]
    assert report["checksum_failures"] == []
    assert report["total_duration_seconds"] == pytest.approx(1.25, abs=0.01)

    sha_file.write_text(f"{'0' * 64}  HQTV.zip\n", encoding="utf-8")
    bad = inspect_l2arctic_drive(tmp_path, sha256_manifest=sha_file)
    assert bad["checksum_failures"] == ["HQTV.zip"]


def test_estimate_feature_cache_bytes_formula_and_insufficient_disk_stop(tmp_path):
    manifest = tmp_path / "canonical.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "duration_seconds"])
        writer.writeheader()
        # 1 hour total = 3600 seconds -> 3600 * 50 * 1024 * 4 = 737,280,000 bytes
        writer.writerow({"sample_id": "synthetic_1", "duration_seconds": "1800"})
        writer.writerow({"sample_id": "synthetic_2", "duration_seconds": "1800"})

    est = estimate_feature_cache_bytes(
        manifest, tmp_path / "cache", free_bytes_override=1_000_000_000
    )
    assert est["estimated_raw_cache_bytes"] == 3600 * 50 * 1024 * 4
    assert est["sufficient"] is True

    with pytest.raises(RuntimeError, match="Khong du dung luong"):
        assert_sufficient_cache_space(manifest, tmp_path / "cache", free_bytes_override=100_000)


def test_prepare_effective_colab_config_writes_drive_paths(tmp_path):
    out = prepare_effective_colab_config(
        ROOT / "modules/m3/configs/m3_vietnamese.yaml",
        tmp_path / "effective.yaml",
        checkpoint_dir=tmp_path / "models/xlsr",
        manifest_path=tmp_path / "manifest.csv",
        split_manifest_path=tmp_path / "folds.json",
        cache_dir=tmp_path / "cache",
        checkpoint_out_dir=tmp_path / "ckpts",
        reports_dir=tmp_path / "reports",
        predictions_dir=tmp_path / "preds",
    )
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path / "models/xlsr") in text
    assert str(tmp_path / "cache") in text


def test_fold_completion_and_packaging_helpers(tmp_path):
    fold_root = tmp_path / "ckpts"
    run_dir = fold_root / "fold_1" / "seed_42"
    run_dir.mkdir(parents=True)
    best_pt = run_dir / "best.pt"
    best_pt.write_bytes(b"synthetic-checkpoint-bytes")
    meta = {
        "complete": True,
        "status": "complete",
        "held_out_speaker": "HQTV",
        "best_epoch": 3,
        "best_validation_per": 15.0,
        "best_validation_ctc_loss": 1.2,
        "completed_epochs": 5,
        "duration_seconds": 10.5,
        "ctc_head_sha256": sha256_file(best_pt),
    }
    (run_dir / "checkpoint_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "history.jsonl").write_text('{"epoch": 1}\n', encoding="utf-8")

    assert is_fold_seed_complete(fold_root, 1, 42) is True
    assert is_fold_seed_complete(fold_root, 2, 42) is False
    fold_json = write_fold_result_json(fold_root, 1, 42)
    assert json.loads(fold_json.read_text(encoding="utf-8"))["held_out_speaker"] == "HQTV"

    enc_dir = tmp_path / "xlsr"
    enc_dir.mkdir()
    (enc_dir / "model_manifest.json").write_text(
        json.dumps(
            {
                "repo_id": "facebook/wav2vec2-xls-r-300m",
                "resolved_revision": "rev123",
                "checkpoint_file": "pytorch_model.bin",
                "checkpoint_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )
    cfg_path = ROOT / "modules/m3/configs/m3_vietnamese_smoke_colab.yaml"
    eval_path = tmp_path / "evaluation_report.json"
    eval_path.write_text(
        json.dumps(
            {
                "seeds": [42],
                "speaker_variability": {"per_speaker": []},
                "all_12_fold_seed_runs": {
                    "completed": 1,
                    "required": 12,
                    "corpus_micro_per": 50.0,
                    "mean_fold_seed_per": 50.0,
                },
            }
        ),
        encoding="utf-8",
    )
    prov = write_evaluation_provenance(eval_path, cfg_path, "deadbeef" * 5, tmp_path / "prov.json")
    assert json.loads(prov.read_text(encoding="utf-8"))["git_commit_hash"] == "deadbeef" * 5

    packaged = package_checkpoint_artifacts(
        best_pt,
        enc_dir,
        eval_path,
        tmp_path / "pkg",
        commit_hash="deadbeef" * 5,
        config_path=cfg_path,
    )
    pkg_meta = json.loads(packaged["metadata_json"].read_text(encoding="utf-8"))
    assert pkg_meta["checkpoint_sha256"] == sha256_file(best_pt)
    assert "MODEL_CARD_DRAFT" in packaged["model_card"].name


def test_smoke_test_two_speakers_end_to_end_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("ASA_M2_ROOT", str((ROOT / "modules/m2").resolve()))
    monkeypatch.setenv("ASA_M4_ROOT", str((ROOT / "modules/m4").resolve()))

    z1 = (
        _make_synthetic_speaker_zip(tmp_path / "raw", "HQTV", count=12)
        if (tmp_path / "raw").mkdir() or True
        else None
    )
    z2 = _make_synthetic_speaker_zip(tmp_path / "raw", "PNV", count=12)
    xlsr_dir = tmp_path / "xlsr"
    xlsr_dir.mkdir()
    (xlsr_dir / "fake.bin").write_bytes(b"synthetic-weights")

    report = run_colab_smoke_test(
        archives=[z1, z2],
        work_dir=tmp_path / "smoke_work",
        xlsr_dir=xlsr_dir,
        preset_config_path=ROOT / "modules/m3/configs/m3_vietnamese_smoke_colab.yaml",
        revision="synthetic-rev",
        max_speakers=2,
        max_utterances=20,
        utterances_per_speaker=10,
        max_epochs=2,
        model_factory=_SyntheticTinyCTC,
        encoder_model=_SyntheticConvEncoder().eval(),
        skip_model_validation=True,
    )
    assert report["smoke_test_only"] is True
    assert report["utterance_count"] == 20
    assert report["speakers"] == ["HQTV", "PNV"]
    assert report["evaluation"]["mode"] == "two_speaker_smoke_loso"
    assert "step_timings_seconds" in report
    assert "full_run_extrapolation" not in report
    assert (tmp_path / "smoke_work/reports/smoke_test_report.json").is_file()


def _notebook_cells():
    nb_path = ROOT / "notebooks/m3_finetune_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return nb, [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_colab_notebook_structure_and_cells_valid():
    nb, code_cells = _notebook_cells()
    assert nb["nbformat"] == 4
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert len(code_cells) == 10  # Cells 0 through 9
    assert len(md_cells) >= 11  # Intro + 10 per-cell Vietnamese descriptions
    for idx, cell in enumerate(code_cells):
        compile("".join(cell["source"]), f"<notebook-code-cell-{idx}>", "exec")
    markdown = "\n".join("".join(c["source"]) for c in md_cells)
    joined = json.dumps(nb, ensure_ascii=False)
    assert "Ô làm gì:" in joined
    assert "Mất khoảng bao lâu:" not in markdown
    assert (
        re.search(
            r"(?:~\s*)?\d+\s*(?:[-–]\s*\d+\s*)?(?:giây|phút|giờ|seconds?|minutes?|hours?)\b",
            markdown,
            re.IGNORECASE,
        )
        is None
    )
    assert "Ghi gì lên Drive:" in joined
    assert "Thời lượng" in markdown and "session_log.jsonl" in markdown
    assert ("m3_finetune_colab_" + "cuda_fixed.ipynb") not in joined
    assert 'MODE = str(globals().get("MODE", "smoke"))' in "".join(code_cells[3]["source"])
    assert 'PINNED_COMMIT = str(globals().get("PINNED_COMMIT", ""))' in "".join(
        code_cells[3]["source"]
    )
    assert "session_log.jsonl" in joined
    assert "1a640f32ac3e39899438a2931f9924c02f080a54" in joined
    assert re.search(r"\bhf_[A-Za-z0-9]{25,}\b", joined) is None


def test_colab_checkout_ref_rejects_unpinned_full_mode():
    _, code_cells = _notebook_cells()
    tree = ast.parse("".join(code_cells[1]["source"]))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_colab_checkout_ref"
    )
    namespace = {"re": re}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "<checkout-cell>", "exec"), namespace
    )
    resolve = namespace["_resolve_colab_checkout_ref"]

    with pytest.raises(RuntimeError, match="PINNED_COMMIT"):
        resolve("full", "")
    assert resolve("smoke", "", "a" * 40) == "a" * 40
    assert resolve("full", "b" * 40) == "b" * 40
    with pytest.raises(ValueError, match="40 ky tu"):
        resolve("smoke", "bad-pin")


def test_active_commit_guard_requires_full_mode_to_match_pin():
    with pytest.raises(RuntimeError, match="PINNED_COMMIT"):
        assert_active_commit_matches_pin("full", "a" * 40, "")
    with pytest.raises(RuntimeError, match="ACTIVE_COMMIT"):
        assert_active_commit_matches_pin("full", "a" * 40, "b" * 40)
    assert assert_active_commit_matches_pin("full", "a" * 40, "a" * 40) is None
    assert assert_active_commit_matches_pin("smoke", "a" * 40, "bad-pin") is None


def test_colab_config_cell_checks_active_commit_before_data_work():
    nb, code_cells = _notebook_cells()
    checkout_cell = "".join(code_cells[1]["source"])
    config_cell = "".join(code_cells[3]["source"])
    guard = "assert_active_commit_matches_pin(MODE, ACTIVE_COMMIT, PINNED_COMMIT)"
    assert 'globals().get("MODE", "smoke")' in checkout_cell
    assert 'globals().get("PINNED_COMMIT", "")' in checkout_cell
    assert 'globals().get("MODE", "smoke")' in config_cell
    assert 'globals().get("PINNED_COMMIT", "")' in config_cell
    assert config_cell.index("MODE = ") < config_cell.index(guard)
    assert config_cell.index("PINNED_COMMIT = ") < config_cell.index(guard)
    assert config_cell.index(guard) < config_cell.index("FOLDS_TO_RUN =")
    markdown = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "markdown"
    )
    assert "Chạy các ô theo thứ tự trong notebook" in markdown
    assert "Ô 3 trước Ô 1" not in markdown


def test_colab_session_logger_records_measured_duration_to_drive(tmp_path):
    _, code_cells = _notebook_cells()
    tree = ast.parse("".join(code_cells[0]["source"]))
    names = {"append_session_log", "start_step_timer", "finish_step_timer"}
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    log_dir = tmp_path / "logs"
    namespace = {
        "Path": Path,
        "json": json,
        "time": time,
        "datetime": datetime,
        "timezone": timezone,
        "DRIVE_ROOT": tmp_path,
        "LOGS_DIR": log_dir,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<timing-cell>", "exec"), namespace)
    started = namespace["start_step_timer"]()
    elapsed = namespace["finish_step_timer"]("synthetic_test_step", started, status="completed")

    assert elapsed >= 0
    records = [
        json.loads(line)
        for line in (log_dir / "session_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["event"] == "step_timing"
    assert records[0]["step"] == "synthetic_test_step"
    assert records[0]["duration_seconds"] >= 0
    assert records[0]["status"] == "completed"
