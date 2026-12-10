from __future__ import annotations

from pathlib import Path

import pytest

from asa_m3.evaluation import resolve_training_encoder
from asa_m3.feature_cache import encoder_checkpoint_fingerprint


def _encoder(root: Path, weights: bytes) -> Path:
    root.mkdir(parents=True)
    (root / "pytorch_model.bin").write_bytes(weights)
    return root


def test_recorded_encoder_path_is_used_when_its_weights_match(tmp_path: Path) -> None:
    encoder = _encoder(tmp_path / "xlsr", b"trained-with")
    state = {"encoder_checkpoint_fingerprint": encoder_checkpoint_fingerprint(encoder)}
    assert resolve_training_encoder({"checkpoint": str(encoder)}, state) == encoder


def test_missing_training_path_falls_back_to_configured_local_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = _encoder(tmp_path / "local", b"trained-with")
    monkeypatch.setenv("ASA_M3_XLSR_DIR", str(local))
    state = {"encoder_checkpoint_fingerprint": encoder_checkpoint_fingerprint(local)}
    resolved = resolve_training_encoder({"checkpoint": "/content/drive/xls-r-300m"}, state)
    assert resolved == local.resolve()


def test_encoder_with_other_weights_is_refused(tmp_path: Path) -> None:
    trained = _encoder(tmp_path / "trained", b"trained-with")
    other = _encoder(tmp_path / "other", b"different")
    state = {"encoder_checkpoint_fingerprint": encoder_checkpoint_fingerprint(trained)}
    with pytest.raises(ValueError, match="encoder weights differ"):
        resolve_training_encoder({"checkpoint": str(other)}, state)
