from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

from asa_m3.model_download import download_xlsr


def test_download_xlsr_writes_checkpoint_manifest_fields(tmp_path, monkeypatch):
    config_bytes = b'{"hidden_size": 1024}'
    weight_bytes = b"synthetic-xlsr-weights"
    expected_hashes = {
        "config.json": hashlib.sha256(config_bytes).hexdigest(),
        "pytorch_model.bin": hashlib.sha256(weight_bytes).hexdigest(),
    }
    revision = "1a640f32ac3e39899438a2931f9924c02f080a54"

    class FakeSibling:
        def __init__(self, rfilename: str, sha256: str | None):
            self.rfilename = rfilename
            self.lfs = types.SimpleNamespace(sha256=sha256) if sha256 else None

    class FakeHfApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            return types.SimpleNamespace(
                sha="1a640f32ac3e39899438a2931f9924c02f080a54",
                siblings=[
                    FakeSibling("config.json", None),
                    FakeSibling("pytorch_model.bin", expected_hashes["pytorch_model.bin"]),
                ],
            )

    def fake_snapshot_download(repo_id, revision, local_dir):
        dest = Path(local_dir)
        (dest / "config.json").write_bytes(config_bytes)
        (dest / "pytorch_model.bin").write_bytes(weight_bytes)

    fake_hub = types.SimpleNamespace(HfApi=FakeHfApi, snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    destination = tmp_path / "xlsr"
    manifest = download_xlsr(destination, revision)

    assert manifest["checkpoint_file"] == "pytorch_model.bin"
    assert manifest["checkpoint_sha256"] == expected_hashes["pytorch_model.bin"]
    assert manifest["expected_lfs_sha256"] == expected_hashes["pytorch_model.bin"]
    written = json.loads((destination / "model_manifest.json").read_text(encoding="utf-8"))
    assert written["checkpoint_file"] == "pytorch_model.bin"
    assert written["checkpoint_sha256"] == expected_hashes["pytorch_model.bin"]
