"""In-process predictor (loaded once, one forward pass at a time) and v3 checkpoint support:
fine-tuned encoder configs, temperature scaling and float16 on CUDA."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from asa_m3 import inference
from asa_m3.artifacts import (
    V3_ESPEAK_MODEL_ID,
    V3_ESPEAK_REVISION,
    XLSR_REVISION,
    sha256_file,
    verify_checkpoint_metadata,
)
from asa_m3.inference import (
    M3Predictor,
    _validate_inference_config,
    is_finetuned_config,
    load_finetuned_encoder,
    resolve_dtype,
    resolve_temperature,
)
from asa_m3.inventory import PhoneInventory
from asa_m3.model import FrozenXLSRCTC
from asa_m3.module_paths import M2_ROOT, M4_ROOT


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
        return SimpleNamespace(last_hidden_state=self.projection(input_values.unsqueeze(-1)))

    def _get_feat_extract_output_lengths(self, lengths):
        return lengths


def _config(revision: str, **model: object) -> dict:
    return {
        "model": {"revision": revision, "num_classes": 40, "blank_id": 0, **model},
        "audio": {"sample_rate": 16000, "mono": True, "max_duration_seconds": None},
    }


def _state(inventory, revision: str, **extra: object) -> dict:
    return {
        "class_order": inventory.class_order,
        "num_classes": 40,
        "ctc_blank_id": 0,
        "hidden_size": 1024,
        "requested_model_revision": revision,
        "resolved_model_revision": revision,
        **extra,
    }


# ---- v3 configs ---------------------------------------------------------------------------


def test_finetuned_checkpoint_config_is_accepted_on_its_pinned_base(inventory):
    config = _config(
        V3_ESPEAK_REVISION, encoder_frozen=False, model_name_or_path="xlsr-53-espeak-cv-ft"
    )
    state = _state(inventory, V3_ESPEAK_REVISION, encoder={})

    _validate_inference_config(state, inventory, config, V3_ESPEAK_REVISION)

    with pytest.raises(ValueError, match="encoder state dictionary"):
        _validate_inference_config(
            _state(inventory, V3_ESPEAK_REVISION), inventory, config, V3_ESPEAK_REVISION
        )
    config["model"]["model_name_or_path"] = "some-other-model"
    with pytest.raises(ValueError, match="not the pinned encoder"):
        _validate_inference_config(state, inventory, config, V3_ESPEAK_REVISION)


def test_finetuned_checkpoint_on_the_xlsr_base_and_with_top_layers(inventory):
    config = _config(XLSR_REVISION, encoder_frozen=True, trainable_top_layers=4)
    assert is_finetuned_config(config["model"])
    _validate_inference_config(
        _state(inventory, XLSR_REVISION, encoder={}), inventory, config, XLSR_REVISION
    )
    assert not is_finetuned_config({"encoder_frozen": True, "trainable_top_layers": None})
    assert not is_finetuned_config({"encoder_frozen": True, "trainable_top_layers": True})


def test_frozen_checkpoints_still_need_the_pinned_xlsr_revision(inventory):
    frozen = _config(V3_ESPEAK_REVISION, encoder_frozen=True)
    with pytest.raises(ValueError, match="pinned XLS-R revision"):
        _validate_inference_config(
            _state(inventory, V3_ESPEAK_REVISION), inventory, frozen, V3_ESPEAK_REVISION
        )
    unpinned = _config("0" * 40, encoder_frozen=False)
    with pytest.raises(ValueError, match="pinned XLS-R revision"):
        _validate_inference_config(
            _state(inventory, "0" * 40, encoder={}), inventory, unpinned, "0" * 40
        )
    missing_flag = _config(XLSR_REVISION)  # neither frozen nor fine-tuned: refused as before
    with pytest.raises(ValueError, match="frozen 40-class CTC head"):
        _validate_inference_config(
            _state(inventory, XLSR_REVISION), inventory, missing_flag, XLSR_REVISION
        )


def test_finetuned_encoder_weights_load_strictly_from_float16():
    source = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder())
    target = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder())
    state = {"encoder": {k: v.half() for k, v in source.encoder.state_dict().items()}}

    load_finetuned_encoder(state, target)

    assert target.encoder.projection.weight.dtype == torch.float32
    assert torch.equal(
        target.encoder.projection.weight, source.encoder.projection.weight.half().float()
    )
    state["encoder"]["unexpected"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        load_finetuned_encoder(state, target)


def _metadata_checkpoint(tmp_path: Path, **metadata: object) -> Path:
    checkpoint = tmp_path / "checkpoints/fold_2/seed_52/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fine-tuned model")
    values = {
        "fold_id": 2,
        "seed": 52,
        "status": "complete",
        "complete": True,
        "inventory_fingerprint": "d2571bc2d7523a20dfbb684a4648c5dfde854789859cc1ee46d14524c6852b7f",
        "ctc_head_sha256": sha256_file(checkpoint),
        **metadata,
    }
    (checkpoint.parent / "checkpoint_metadata.json").write_text(json.dumps(values), "utf-8")
    return checkpoint


def test_finetuned_checkpoint_metadata_needs_a_pinned_encoder(tmp_path: Path):
    checkpoint = _metadata_checkpoint(
        tmp_path,
        encoder_frozen=False,
        resolved_model_revision=V3_ESPEAK_REVISION,
        trainable_parameter_count=315_000_000,
    )
    assert verify_checkpoint_metadata(checkpoint)["fold"] == 2

    other = _metadata_checkpoint(
        tmp_path / "x", encoder_frozen=False, resolved_model_revision="0" * 40
    )
    with pytest.raises(ValueError, match="not a pinned encoder revision"):
        verify_checkpoint_metadata(other)
    frozen = _metadata_checkpoint(
        tmp_path / "y",
        encoder_frozen=True,
        resolved_model_revision=XLSR_REVISION,
        trainable_parameter_count=315_000_000,
    )
    with pytest.raises(ValueError, match="trainable_parameter_count"):
        verify_checkpoint_metadata(frozen)
    assert V3_ESPEAK_MODEL_ID.endswith("xlsr-53-espeak-cv-ft")


# ---- temperature and dtype ----------------------------------------------------------------


def test_temperature_comes_from_argument_then_environment_then_checkpoint(monkeypatch):
    monkeypatch.delenv("ASA_M3_TEMPERATURE", raising=False)
    config = _config(XLSR_REVISION, temperature=2.0)
    assert resolve_temperature(_config(XLSR_REVISION)) == 1.0
    assert resolve_temperature(config) == 2.0
    monkeypatch.setenv("ASA_M3_TEMPERATURE", "1.5")
    assert resolve_temperature(config) == 1.5
    assert resolve_temperature(config, 3.0) == 3.0
    for bad in (0.0, -1.0, float("inf"), True):
        with pytest.raises(ValueError, match="Temperature"):
            resolve_temperature(config, bad)


def test_float16_is_used_only_on_cuda(monkeypatch):
    monkeypatch.delenv("ASA_M3_DTYPE", raising=False)
    assert resolve_dtype("cpu") == torch.float32
    assert resolve_dtype("cuda", "fp16") == torch.float16
    monkeypatch.setenv("ASA_M3_DTYPE", "fp16")
    assert resolve_dtype("cpu") == torch.float32  # falls back, with a warning
    assert resolve_dtype("cuda") == torch.float16
    with pytest.raises(ValueError, match="fp32"):
        resolve_dtype("cpu", "bf16")


def _run_predict_one(monkeypatch, tmp_path: Path, model, temperature: float):
    audio = np.linspace(-1, 1, 50, dtype=np.float32)
    captured: dict = {}
    monkeypatch.setattr(inference, "load_canonical_audio", lambda path, rate: (audio, 16000))
    starts = np.arange(50) * 0.02
    monkeypatch.setattr(
        inference, "frame_intervals", lambda n, *a: (starts, starts + 0.025, starts + 0.0125)
    )

    def export(sample_id, speaker, path, rate, probabilities, *args):
        captured["probabilities"] = probabilities
        captured["model_provenance"] = args[-1]
        out = tmp_path / f"{sample_id}.m3.json"
        out.write_text(json.dumps({"audio_sha256": "hash"}), encoding="utf-8")
        return out, tmp_path / f"{sample_id}.m3.npz"

    monkeypatch.setattr(inference, "export_m4", export)
    state = {"resolved_model_revision": XLSR_REVISION}
    inference._predict_one(
        model,
        torch.device("cpu"),
        {"audio": {"sample_rate": 16000}, "model": {}},
        state,
        {},
        {"sha256": "s", "fold": 1, "seed": 42},
        None,
        tmp_path,
        "m",
        "x",
        tmp_path / "a.wav",
        "hash",
        "manifest",
        "spk",
        temperature=temperature,
    )
    with torch.inference_mode():
        logits = model(torch.from_numpy(audio).unsqueeze(0))[0]
    return captured, logits


def test_temperature_scaling_softens_the_exported_posteriors(monkeypatch, tmp_path: Path):
    torch.manual_seed(0)
    model = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder()).eval()
    plain, logits = _run_predict_one(monkeypatch, tmp_path, model, 1.0)
    scaled, _ = _run_predict_one(monkeypatch, tmp_path, model, 2.0)

    np.testing.assert_allclose(plain["probabilities"], torch.softmax(logits, -1).numpy(), atol=1e-6)
    np.testing.assert_allclose(
        scaled["probabilities"], torch.softmax(logits / 2.0, -1).numpy(), atol=1e-6
    )
    assert (plain["probabilities"].argmax(1) == scaled["probabilities"].argmax(1)).all()
    assert "temperature" not in plain["model_provenance"]  # default export unchanged
    assert scaled["model_provenance"]["temperature"] == 2.0


# ---- the predictor: one model, one forward pass at a time ---------------------------------


def _bare_predictor() -> M3Predictor:
    """A predictor around a tiny model, without the checkpoint/snapshot checks of __init__."""
    predictor = M3Predictor.__new__(M3Predictor)
    predictor.model = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder()).eval()
    predictor.device = torch.device("cpu")
    predictor.dtype = torch.float32
    predictor.config = predictor.state = predictor.metadata = predictor.verified_checkpoint = {}
    predictor.inventory = None
    predictor.model_name = "m"
    predictor.temperature = 1.0
    predictor.finetuned = False
    predictor._lock = threading.Lock()
    return predictor


def test_predictor_runs_one_forward_pass_at_a_time(monkeypatch, tmp_path: Path):
    predictor = _bare_predictor()
    predictor.warm_up(0.01)
    monkeypatch.setattr(
        inference, "verify_m2_audio", lambda manifest, sid, path, spk: (path, "h", "m", "spk")
    )
    active, peak, done = [0], [0], []

    def slow_predict_one(*args, **kwargs):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        time.sleep(0.02)
        active[0] -= 1
        done.append(args[9])
        return (tmp_path / "a.json", tmp_path / "a.npz")

    monkeypatch.setattr(inference, "_predict_one", slow_predict_one)
    threads = [
        threading.Thread(
            target=predictor.predict_many,
            args=([(tmp_path / "a.wav", f"s{k}")], None, tmp_path, tmp_path / "m.json"),
        )
        for k in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert peak == [1] and sorted(done) == ["s0", "s1", "s2", "s3"]
    with pytest.raises(ValueError, match="at least one"):
        predictor.predict_many([], None, tmp_path, tmp_path / "m.json")
