from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from asa_m3 import model_validation
from asa_m3.inference import (
    _validate_inference_config,
    load_checkpoint_safely,
    load_ctc_head,
)
from asa_m3.inventory import PhoneInventory
from asa_m3.model import FrozenXLSRCTC
from asa_m3.module_paths import M2_ROOT, M4_ROOT
from asa_m3.training import checkpoint_provenance, validate_checkpoint_provenance


@pytest.fixture
def inventory():
    return PhoneInventory.load(
        M2_ROOT / "src/asa_m2/resources/phone_to_id.json",
        M2_ROOT / "src/asa_m2/resources/id_to_phone.json",
        M2_ROOT / "src/asa_m2/resources/phoneme_inventory.json",
        M4_ROOT / "src/asa_m4/resources/default_phone_inventory.json",
    )


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024)
        self.projection = nn.Linear(1, 1024)

    def forward(self, input_values, attention_mask=None):
        hidden = self.projection(input_values.unsqueeze(-1))
        return SimpleNamespace(last_hidden_state=hidden)

    def _get_feat_extract_output_lengths(self, lengths):
        return lengths


def test_local_xlsr_manifest_checks_revision_files_and_weight_hash(tmp_path: Path, monkeypatch):
    snapshot = tmp_path / "xls-r-300m"
    snapshot.mkdir()
    files = {
        "config.json": json.dumps({"model_type": "wav2vec2", "hidden_size": 1024}).encode(),
        "preprocessor_config.json": json.dumps({"sampling_rate": 16000}).encode(),
        "pytorch_model.bin": b"verified-local-weights",
    }
    expected_weight_hash = hashlib.sha256(files["pytorch_model.bin"]).hexdigest()
    monkeypatch.setattr(model_validation, "XLSR_WEIGHT_SHA256", expected_weight_hash)
    manifest_files = []
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
        manifest_files.append(
            {"path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    (snapshot / "model_manifest.json").write_text(
        json.dumps(
            {
                "repo_id": model_validation.XLSR_MODEL_ID,
                "resolved_revision": model_validation.XLSR_REVISION,
                "checkpoint_file": "pytorch_model.bin",
                "checkpoint_sha256": expected_weight_hash,
                "expected_lfs_sha256": expected_weight_hash,
                "files": manifest_files,
            }
        ),
        encoding="utf-8",
    )

    result = model_validation.verify_local_xlsr_snapshot(snapshot)

    assert result["hidden_size"] == 1024
    assert result["checkpoint_sha256"] == expected_weight_hash
    (snapshot / "pytorch_model.bin").write_bytes(b"modified-weights")
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        model_validation.verify_local_xlsr_snapshot(snapshot)


def test_checkpoint_provenance_keeps_training_config_and_uses_runtime_manifest(tmp_path: Path, inventory):
    config = {
        "model": {
            "checkpoint": "/content/drive/MyDrive/asa-m3/models/xls-r-300m",
            "revision": model_validation.XLSR_REVISION,
        }
    }
    model = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder())
    state = checkpoint_provenance(model, inventory, config)
    state["resolved_model_revision"] = model_validation.XLSR_REVISION
    (tmp_path / "model_manifest.json").write_text(
        json.dumps({"resolved_revision": model_validation.XLSR_REVISION}), encoding="utf-8"
    )

    validate_checkpoint_provenance(state, inventory, config, model, encoder_path=tmp_path)

    assert config["model"]["checkpoint"].startswith("/content/drive/")
    (tmp_path / "model_manifest.json").write_text(json.dumps({"resolved_revision": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from checkpoint revision"):
        validate_checkpoint_provenance(state, inventory, config, model, encoder_path=tmp_path)


def test_inference_config_enforces_phoneme_inventory_and_preprocessing(inventory):
    config = {
        "model": {
            "checkpoint": "/content/xls-r-300m",
            "revision": model_validation.XLSR_REVISION,
            "encoder_frozen": True,
            "num_classes": 40,
            "blank_id": 0,
        },
        "audio": {"sample_rate": 16000, "mono": True, "max_duration_seconds": None},
    }
    state = {
        "class_order": inventory.class_order,
        "num_classes": 40,
        "ctc_blank_id": 0,
        "hidden_size": 1024,
        "requested_model_revision": model_validation.XLSR_REVISION,
        "resolved_model_revision": model_validation.XLSR_REVISION,
    }

    _validate_inference_config(state, inventory, config, model_validation.XLSR_REVISION)

    config["model"]["blank_id"] = 1
    with pytest.raises(ValueError, match="blank ID 0"):
        _validate_inference_config(state, inventory, config, model_validation.XLSR_REVISION)


def test_local_ctc_head_loads_only_with_active_m2_class_order(inventory):
    source = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder())
    target = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder())
    state = {
        "head": source.head.state_dict(),
        "class_order": inventory.class_order,
        "num_classes": 40,
        "ctc_blank_id": 0,
    }

    load_ctc_head(state, target, inventory)

    assert torch.equal(target.head.weight, source.head.weight)
    assert target.head.weight.shape == (40, 1024)
    state["class_order"] = list(reversed(inventory.class_order))
    with pytest.raises(ValueError, match="class order"):
        load_ctc_head(state, target, inventory)


def test_checkpoint_safe_loader_allows_tensor_and_known_rng_data_types(tmp_path: Path):
    checkpoint = tmp_path / "safe.pt"
    torch.save(
        {"version": torch.__version__, "rng": np.random.get_state(), "tensor": torch.ones(2)},
        checkpoint,
    )

    state = load_checkpoint_safely(checkpoint)

    assert tuple(state["tensor"].shape) == (2,)
    assert state["rng"][0] == "MT19937"


_INTEGRATION_ENV = (
    "ASA_M3_INTEGRATION_CHECKPOINT",
    "ASA_M3_INTEGRATION_XLSR_DIR",
    "ASA_M3_INTEGRATION_AUDIO",
    "ASA_M3_INTEGRATION_M2_MANIFEST",
    "ASA_M3_INTEGRATION_SAMPLE_ID",
)
_HAS_LOCAL_INTEGRATION_INPUTS = all(os.environ.get(key) for key in _INTEGRATION_ENV)


@pytest.mark.integration
@pytest.mark.skipif(not _HAS_LOCAL_INTEGRATION_INPUTS, reason="local model and canonical M2 sample paths are not configured")
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_local_inference_exports_m4_readable_output(tmp_path: Path, inventory, device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    from asa_m3.inference import predict

    sample_id = os.environ["ASA_M3_INTEGRATION_SAMPLE_ID"]
    checkpoint = Path(os.environ["ASA_M3_INTEGRATION_CHECKPOINT"])
    audio = Path(os.environ["ASA_M3_INTEGRATION_AUDIO"])
    corpus_manifest = Path(os.environ["ASA_M3_INTEGRATION_M2_MANIFEST"])
    paths = predict(
        audio,
        sample_id,
        None,
        checkpoint,
        inventory,
        tmp_path,
        "facebook/wav2vec2-xls-r-300m",
        corpus_manifest,
        xlsr_dir=Path(os.environ["ASA_M3_INTEGRATION_XLSR_DIR"]),
        device=device,
    )
    metadata = json.loads(paths[0].read_text(encoding="utf-8"))
    checkpoint_metadata = json.loads(
        (checkpoint.parent / "checkpoint_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["model_provenance"]["checkpoint_sha256"] == checkpoint_metadata["ctc_head_sha256"]
    assert metadata["model_provenance"]["checkpoint_seed"] == checkpoint_metadata["seed"]
    assert metadata["model_provenance"]["held_out_speaker"] == checkpoint_metadata["held_out_speaker"]
    with np.load(paths[1], allow_pickle=False) as arrays:
        scores = arrays[metadata["scores_key"]]
        centers = arrays["frame_centers_seconds"]
    assert scores.shape == (metadata["num_frames"], 40)
    assert centers.shape == (metadata["num_frames"],)
    assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1, atol=1e-5)

    sys.path.insert(0, str(M4_ROOT / "src"))
    from asa_m4.adapters.m3_adapter import load_m3
    from asa_m4.config import load_config
    from asa_m4.inventory import load_inventory as load_m4_inventory

    m4_inventory = load_m4_inventory(str(M2_ROOT / "src/asa_m2/resources/phone_to_id.json"))
    evidence = load_m3(paths[0], paths[1], load_config(), m4_inventory)
    assert evidence.probs.shape == scores.shape
    assert evidence.timing.n_frames == metadata["num_frames"]
    assert evidence.meta.audio_sha256 == metadata["audio_sha256"]
