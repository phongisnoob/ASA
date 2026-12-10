from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from asa_m3 import loso_runner
from asa_m3.audio import (
    AUDIO_PREPROCESSING_FINGERPRINT,
    load_audio,
    load_canonical_audio,
    preprocess_waveform,
)
from asa_m3.cached_training import _load_cached, train_cached
from asa_m3.evaluation import _write_per_speaker_results, aggregate_loso_counts
from asa_m3.feature_cache import extract_frozen_features
from asa_m3.inventory import PhoneInventory
from asa_m3.loso import make_vietnamese_loso, materialize_loso_folds, validate_loso_fold_rows
from asa_m3.module_paths import M2_ROOT as M2
from asa_m3.module_paths import M4_ROOT as M4
from asa_m3.timing import convolution_geometry, convolution_output_length, frame_intervals

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inventory():
    return PhoneInventory.load(
        M2 / "src/asa_m2/resources/phone_to_id.json",
        M2 / "src/asa_m2/resources/id_to_phone.json",
        M2 / "src/asa_m2/resources/phoneme_inventory.json",
        M4 / "src/asa_m4/resources/default_phone_inventory.json",
    )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": 4, "conv_kernel": [4], "conv_stride": [2], "_commit_hash": "tiny-revision"})()
        self.proj = nn.Linear(4, 4, bias=False)

    def _get_feat_extract_output_lengths(self, lengths):
        return torch.div(lengths - 4, 2, rounding_mode="floor") + 1

    def forward(self, input_values, attention_mask=None):
        frames = input_values.unfold(1, 4, 2).mean(-1).unsqueeze(-1)
        values = torch.cat([frames, frames.square(), torch.sin(frames), torch.cos(frames)], dim=-1)
        return type("Output", (), {"last_hidden_state": self.proj(values)})()


class LayerConvEncoder(ConvEncoder):
    def __init__(self):
        super().__init__()
        self.config.num_hidden_layers = 3

    def forward(self, input_values, attention_mask=None, output_hidden_states=False):
        frames = input_values.unfold(1, 4, 2).mean(-1).unsqueeze(-1)
        values = torch.cat([frames, frames.square(), torch.sin(frames), torch.cos(frames)], dim=-1)
        last = self.proj(values)
        hidden_states = (values, last + 1, last + 2, last)
        output = {"last_hidden_state": last}
        if output_hidden_states:
            output["hidden_states"] = hidden_states
        return type("Output", (), output)()


class TinyCTC(nn.Module):
    def __init__(self, checkpoint, revision, num_classes, hidden_state_layer=None):
        super().__init__()
        self.encoder = ConvEncoder()
        self.hidden_state_layer = hidden_state_layer
        self.head = nn.Linear(4, num_classes)
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.encoder.eval()

    def classify_hidden_states(self, hidden_states):
        assert hidden_states.ndim == 3 and hidden_states.shape[-1] == 4
        return self.head(hidden_states)


def create_verified_fixture(tmp_path: Path, inventory: PhoneInventory):
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    target_id = inventory.phone_to_id["AA"]
    for speaker_number, speaker in enumerate(("HQTV", "PNV", "THV", "TLV")):
        archive_path = tmp_path / f"{speaker}.zip"
        entries = {}
        for index in range(4):
            recording_stem=f"arctic_{speaker.lower()}_{index:02d}"
            sample_id = f"{speaker}_{recording_stem}"
            audio_path = data / f"{sample_id}.wav"
            seconds = np.arange(1600, dtype=np.float32) / 16000
            signal = (0.15 + (0.15 + index * 0.01) * np.sin(2 * np.pi * (190 + index * 19 + speaker_number * 41) * seconds + index * 0.23 + speaker_number * 0.17)).astype(np.float32)
            sf.write(audio_path, signal, 16000, subtype="PCM_16")
            audio_bytes = audio_path.read_bytes()
            annotation_text = '''File type = "ooTextFile"\nObject class = "TextGrid"\n\nitem [1]:\n    class = "IntervalTier"\n    name = "phones"\n    intervals [1]:\n        xmin = 0\n        xmax = 0.1\n        text = "AA"\n'''
            annotation_bytes = annotation_text.encode("utf-8")
            annotation_path = data / f"{sample_id}.TextGrid"
            annotation_path.write_bytes(annotation_bytes)
            audio_member = f"{speaker}/wav/{recording_stem}.wav"
            annotation_member = f"{speaker}/annotation/{recording_stem}.TextGrid"
            entries[audio_member] = audio_bytes
            entries[annotation_member] = annotation_bytes
            rows.append({
                "sample_id": sample_id, "speaker_id": speaker, "l1": "Vietnamese",
                "audio_path": str(audio_path.resolve()), "source_audio_path": str(audio_path.resolve()),
                "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(), "source_audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                "annotation_path": str(annotation_path.resolve()), "annotation_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
                "phone_ids": json.dumps([target_id]), "phone_labels": json.dumps(["AA"]), "reference_text": "aa",
                "label_provenance": "l2arctic_manual_annotation", "verified_actual_phones": "true",
                "source_archive_path": str(archive_path.resolve()), "source_archive_sha256": "",
                "source_audio_member": audio_member, "source_annotation_member": annotation_member,
                "annotation_source": "L2-ARCTIC-manual-annotation-tier", "sample_rate": "16000", "duration_seconds": "0.1",
            })
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, content in entries.items():
                archive.writestr(member, content)
        archive_hash = digest(archive_path)
        for row in rows[-4:]:
            row["source_archive_sha256"] = archive_hash

    manifest = tmp_path / "canonical_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest, rows


def write_feature_cache(manifest: Path, rows: list[dict], cache_dir: Path, hidden_state_layer: int | None = None):
    cache_dir.mkdir()
    encoder = (LayerConvEncoder() if hidden_state_layer is not None else ConvEncoder()).eval()
    checkpoint_fingerprint = "a" * 64
    for row in rows:
        audio, rate = load_audio(Path(row["audio_path"]), 16000)
        with torch.inference_mode():
            if hidden_state_layer is None:
                features = encoder(torch.from_numpy(audio).unsqueeze(0)).last_hidden_state[0].numpy().astype(np.float32)
            else:
                features = encoder(torch.from_numpy(audio).unsqueeze(0), output_hidden_states=True).hidden_states[hidden_state_layer][0].numpy().astype(np.float32)
        starts, ends, centers = frame_intervals(len(features), len(audio), rate, encoder.config)
        cache_path = cache_dir / f"{row['sample_id']}.npz"
        np.savez_compressed(cache_path, features=features, frame_start_seconds=starts, frame_end_seconds=ends)
        metadata = {
            "cache_version": 2, "sample_id": row["sample_id"], "speaker_id": row["speaker_id"],
            "audio_sha256": row["audio_sha256"], "model_revision": "tiny-revision",
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "audio_preprocessing_fingerprint": AUDIO_PREPROCESSING_FINGERPRINT,
            "selected_hidden_state_layer": hidden_state_layer,
            "hidden_dimension": 4, "feature_shape_convention": "[frames, hidden_size]",
            "frame_timing_type": "receptive_field_intervals_with_center", "feature_shape": list(features.shape),
            "output_frame_count": len(features), "frame_centers_seconds": centers.tolist(),
            "cache_file_sha256": digest(cache_path),
        }
        (cache_dir / f"{row['sample_id']}.json").write_text(json.dumps(metadata), encoding="utf-8")
    report = {
        "status": "complete", "checkpoint_fingerprint": checkpoint_fingerprint,
        "model_revision": "tiny-revision", "audio_preprocessing_fingerprint": AUDIO_PREPROCESSING_FINGERPRINT,
        "selected_hidden_state_layer": hidden_state_layer,
        "experiment_label": "experimental" if hidden_state_layer is not None else "baseline",
        "feature_representation_fingerprint": hashlib.sha256((f"synthetic-layer-{hidden_state_layer}" if hidden_state_layer is not None else "synthetic-last-hidden-state").encode()).hexdigest(),
        "canonical_manifest_sha256": digest(manifest),
    }
    (cache_dir / "extraction_report.json").write_text(json.dumps(report), encoding="utf-8")


def test_loso_manifest_join_and_valid_fold_training_dry_run(tmp_path, inventory):
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    assignments = tmp_path / "folds.json"
    make_vietnamese_loso(manifest, assignments, tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, assignments, tmp_path / "folds", inventory.fingerprint())
    assert len(fold_csvs) == 4
    with fold_csvs[0].open(encoding="utf-8-sig", newline="") as stream:
        fold_rows = list(csv.DictReader(stream))
    assert set(rows[0]) <= set(fold_rows[0])
    assert all(r["audio_path"] and r["annotation_path"] and r["audio_sha256"] and r["annotation_sha256"] and r["phone_ids"] for r in fold_rows)
    train_speakers = {r["speaker_id"] for r in fold_rows if r["split"] == "train"}
    validation_speakers = {r["speaker_id"] for r in fold_rows if r["split"] == "validation"}
    assert train_speakers & validation_speakers
    assert not ({r["sample_id"] for r in fold_rows if r["split"] == "train"} & {r["sample_id"] for r in fold_rows if r["split"] == "validation"})
    validate_loso_fold_rows(fold_rows, "HQTV")
    write_feature_cache(manifest, rows, tmp_path / "features")
    config = {
        "model": {"checkpoint": "tiny-local", "revision": "tiny-revision", "encoder_frozen": True, "num_classes": inventory.num_classes, "blank_id": inventory.blank_id},
        "audio": {"sample_rate": 16000},
        "training": {"seed": 11, "learning_rate": 0.001, "weight_decay": 0.0, "max_epochs": 2, "early_stopping_patience": 5, "gradient_clip_norm": 1.0},
    }
    run_dir=tmp_path / "checkpoints" / "fold_1"
    checkpoint = train_cached(config, fold_csvs[0], run_dir, inventory, tmp_path / "features", split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV", model_factory=TinyCTC,fold_id=1,max_epochs_this_invocation=1)
    assert checkpoint.is_file()
    assert (checkpoint.parent / "last.pt").is_file()
    assert (checkpoint.parent / "history.jsonl").is_file()
    assert json.loads((checkpoint.parent/"checkpoint_metadata.json").read_text())["status"]=="paused"
    checkpoint=train_cached(config,fold_csvs[0],run_dir,inventory,tmp_path/"features",split_policy="loso_with_utterance_level_validation",held_out_speaker="HQTV",model_factory=TinyCTC,fold_id=1,resume_from=run_dir/"last.pt")
    state = torch.load(run_dir/"last.pt", map_location="cpu", weights_only=False)
    assert state["split_policy"] == "loso_with_utterance_level_validation"
    assert state["held_out_speaker"] == "HQTV" and state["best_epoch"] >= 1
    assert "scheduler" in state and state["epoch"]==2 and state["global_step"]>0
    continuous=train_cached(config,fold_csvs[0],tmp_path/"continuous",inventory,tmp_path/"features",split_policy="loso_with_utterance_level_validation",held_out_speaker="HQTV",model_factory=TinyCTC,fold_id=1)
    continuous_state=torch.load(continuous.parent/"last.pt",map_location="cpu",weights_only=False)
    for key,value in state["head"].items():assert torch.equal(value,continuous_state["head"][key])
    assert state["optimizer"]["param_groups"]==continuous_state["optimizer"]["param_groups"]
    for parameter_id,values in state["optimizer"]["state"].items():
        for name,value in values.items():
            other=continuous_state["optimizer"]["state"][parameter_id][name]
            assert torch.equal(value,other) if isinstance(value,torch.Tensor) else value==other
    invalid_rows = [dict(row) for row in fold_rows]
    train_row = next(row for row in invalid_rows if row["split"] == "train")
    train_row["speaker_id"] = "HQTV"
    invalid_split = tmp_path / "invalid_split.csv"
    with invalid_split.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(invalid_rows[0]))
        writer.writeheader(); writer.writerows(invalid_rows)
    with pytest.raises(ValueError, match="Held-out test speaker"):
        train_cached(config, invalid_split, tmp_path / "rejected", inventory, tmp_path / "features", split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV", model_factory=TinyCTC)


def test_intermediate_layer_training_persists_experimental_checkpoint_metadata(tmp_path, inventory):
    """All audio, annotations, and encoder features in this test are synthetic."""
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    assignments = tmp_path / "folds.json"
    make_vietnamese_loso(manifest, assignments, tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, assignments, tmp_path / "folds", inventory.fingerprint())
    cache = tmp_path / "synthetic_layer_2_features"
    write_feature_cache(manifest, rows, cache, hidden_state_layer=2)
    config = {
        "model": {"checkpoint": "tiny-local", "revision": "tiny-revision", "encoder_frozen": True,
                  "num_classes": inventory.num_classes, "blank_id": inventory.blank_id, "hidden_state_layer": 2},
        "audio": {"sample_rate": 16000},
        "training": {"seed": 11, "learning_rate": 0.001, "weight_decay": 0.0, "max_epochs": 1,
                     "early_stopping_patience": 5, "gradient_clip_norm": 1.0},
    }
    run_dir = tmp_path / "experimental_layer_2_run"
    checkpoint = train_cached(config, fold_csvs[0], run_dir, inventory, cache,
                              split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV",
                              model_factory=TinyCTC, fold_id=1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = json.loads((run_dir / "checkpoint_metadata.json").read_text(encoding="utf-8"))
    assert state["hidden_state_layer"] == metadata["hidden_state_layer"] == 2
    assert state["experiment_label"] == metadata["experiment_label"] == "experimental"
    assert len(state["experiment_fingerprint"]) == 64
    assert state["experiment_fingerprint"] == metadata["experiment_fingerprint"]
    assert state["effective_config"]["hidden_state_layer"] == 2


def test_loso_replaces_only_blocked_placeholders_after_valid_manifest(tmp_path, inventory):
    manifest, _ = create_verified_fixture(tmp_path, inventory)
    folds_path = tmp_path / "vietnamese_loso_folds.json"
    summary_path = tmp_path / "vietnamese_loso_summary.md"
    blocked = {
        "status": "blocked_missing_authorized_speakers",
        "protocol": "four-fold leave-one-Vietnamese-speaker-out",
        "seed": 42,
        "required_speakers": ["HQTV", "PNV", "THV", "TLV"],
        "verified_local_speakers": ["HQTV"],
        "missing_speakers": ["PNV", "THV", "TLV"],
        "folds": [],
        "experiment_started": False,
        "reason": "pending authorized archives",
    }
    folds_path.write_text(json.dumps(blocked, indent=2), encoding="utf-8")
    summary_path.write_text(
        "# Vietnamese LOSO split status\n\n"
        "Blocked pending authorized PNV, THV, TLV archives. HQTV only is verified locally. "
        "No fold assignment was created or experiment started.\n",
        encoding="utf-8",
    )

    result = make_vietnamese_loso(manifest, folds_path, summary_path, seed=42)
    assert len(result["folds"]) == 4
    assert json.loads(folds_path.read_text(encoding="utf-8"))["folds"]
    assert "Fold 4:" in summary_path.read_text(encoding="utf-8")
    valid_json = folds_path.read_bytes()
    valid_summary = summary_path.read_bytes()

    with pytest.raises(FileExistsError, match="Refusing to overwrite existing split artifact"):
        make_vietnamese_loso(manifest, folds_path, summary_path, seed=43)
    assert folds_path.read_bytes() == valid_json
    assert summary_path.read_bytes() == valid_summary


def test_loso_runner_schedules_all_folds_for_all_seeds(tmp_path,inventory,monkeypatch):
    manifest,rows=create_verified_fixture(tmp_path,inventory)
    folds_json=tmp_path/"folds.json";make_vietnamese_loso(manifest,folds_json,tmp_path/"summary.md")
    ready={"ready":True,"sample_count":len(rows),"canonical_manifest_sha256":digest(manifest),"inventory_fingerprint":inventory.fingerprint(),"encoder_revision":"tiny-revision","encoder_fingerprint":"a"*64,"feature_cache_fingerprint":"b"*64}
    monkeypatch.setattr(loso_runner,"training_readiness",lambda *args:ready)
    scheduled=[]
    def fake_train(config,split_csv,run_dir,inventory,cache,**kwargs):
        fold_id=int(kwargs["fold_id"]);seed=config["training"]["seed"]
        scheduled.append((seed,fold_id))
        checkpoint=run_dir/"best.pt";checkpoint.parent.mkdir(parents=True,exist_ok=True);checkpoint.write_bytes(f"{seed}-{fold_id}".encode())
        (run_dir/"checkpoint_metadata.json").write_text(json.dumps({"complete":True,"status":"complete","ctc_head_sha256":digest(checkpoint),"best_validation_per":12.0,"best_epoch":2}),encoding="utf-8")
        return checkpoint
    monkeypatch.setattr(loso_runner,"train_cached",fake_train)
    config={"model":{"checkpoint":"unused"},"training":{"seed":42,"seeds":[42,52,62]}}
    result=loso_runner.train_all_loso_folds(config,manifest,folds_json,tmp_path/"experiment",tmp_path/"features",inventory)
    assert result["status"]=="complete" and result["completed_run_count"]==12
    assert scheduled==[(seed,fold) for seed in (42,52,62) for fold in range(1,5)]


def test_loso_rejects_held_out_speaker_leakage():
    rows = [
        {"sample_id": "tr", "speaker_id": "PNV", "split": "train", "verified_actual_phones": "true", "label_provenance": "l2arctic_manual_annotation"},
        {"sample_id": "va", "speaker_id": "THV", "split": "validation", "verified_actual_phones": "true", "label_provenance": "l2arctic_manual_annotation"},
        {"sample_id": "te", "speaker_id": "HQTV", "split": "test", "verified_actual_phones": "true", "label_provenance": "l2arctic_manual_annotation"},
    ]
    validate_loso_fold_rows(rows, "HQTV")
    rows[0]["speaker_id"] = "HQTV"
    with pytest.raises(ValueError, match="Held-out test speaker"):
        validate_loso_fold_rows(rows, "HQTV")


def test_cached_features_reject_corrupt_cache_hash(tmp_path, inventory):
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    cache = tmp_path / "features"
    write_feature_cache(manifest, rows, cache)
    with pytest.raises(ValueError, match="report fingerprint/model/preprocessing"):
        _load_cached(rows[0], cache, revision="tiny-revision", checkpoint_fingerprint="b" * 64, hidden_size=4, model_config=ConvEncoder().config)
    path = cache / f"{rows[0]['sample_id']}.npz"
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        _load_cached(rows[0], cache, revision="tiny-revision", checkpoint_fingerprint="a" * 64, hidden_size=4, model_config=ConvEncoder().config)


def test_feature_cache_uses_shared_normalization_and_reuses_identical_timing(tmp_path):
    audio_path = tmp_path / "tone.wav"
    signal = (0.3 + 0.15 * np.sin(2 * np.pi * 330 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(audio_path, signal, 16000, subtype="PCM_16")
    manifest = tmp_path / "manifest.csv"
    row = {"sample_id": "tone", "speaker_id": "HQTV", "audio_path": str(audio_path), "audio_sha256": digest(audio_path)}
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    checkpoint = tmp_path / "checkpoint"; checkpoint.mkdir(); (checkpoint / "fake.bin").write_bytes(b"fake frozen weights")
    encoder = ConvEncoder().eval()
    cache_dir = tmp_path / "cache"
    first = extract_frozen_features(manifest, checkpoint, "tiny-revision", cache_dir, AUDIO_PREPROCESSING_FINGERPRINT, "cpu", encoder_model=encoder)
    audio, _ = load_audio(audio_path, 16000)
    with torch.inference_mode():
        direct = encoder(torch.from_numpy(audio).unsqueeze(0)).last_hidden_state[0].numpy()
    with np.load(cache_dir / "tone.npz", allow_pickle=False) as stored:
        cached = stored["features"]
        starts, ends = stored["frame_start_seconds"], stored["frame_end_seconds"]
    assert np.allclose(cached, direct, rtol=0, atol=1e-7)
    expected = frame_intervals(len(cached), len(audio), 16000, encoder.config)
    assert np.array_equal(starts, expected[0]) and np.array_equal(ends, expected[1])
    second = extract_frozen_features(manifest, checkpoint, "tiny-revision", cache_dir, AUDIO_PREPROCESSING_FINGERPRINT, "cpu", encoder_model=encoder)
    assert first["extracted"] == 1 and second["reused"] == 1


def test_intermediate_layer_feature_cache_is_distinct_and_needs_no_real_model(tmp_path):
    """The generated tone, cache values, and fake checkpoint are synthetic fixtures."""
    audio_path = tmp_path / "layered.wav"
    signal = (0.25 + 0.1 * np.sin(2 * np.pi * 250 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(audio_path, signal, 16000, subtype="PCM_16")
    manifest = tmp_path / "layered_manifest.csv"
    row = {"sample_id": "layered", "speaker_id": "HQTV", "audio_path": str(audio_path), "audio_sha256": digest(audio_path)}
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    checkpoint = tmp_path / "checkpoint"; checkpoint.mkdir(); (checkpoint / "fake.bin").write_bytes(b"synthetic frozen weights")
    encoder = LayerConvEncoder().eval()
    base_cache, layer_cache = tmp_path / "base-cache", tmp_path / "layer-2-cache"
    base_report = extract_frozen_features(manifest, checkpoint, "tiny-revision", base_cache, AUDIO_PREPROCESSING_FINGERPRINT, "cpu", encoder_model=encoder)
    layer_report = extract_frozen_features(manifest, checkpoint, "tiny-revision", layer_cache, AUDIO_PREPROCESSING_FINGERPRINT, "cpu", hidden_state_layer=2, encoder_model=encoder)
    audio, _ = load_audio(audio_path, 16000)
    with torch.inference_mode():
        expected = encoder(input_values=torch.from_numpy(audio).unsqueeze(0), output_hidden_states=True).hidden_states[2][0].numpy()
    with np.load(layer_cache / "layered.npz", allow_pickle=False) as stored:
        cached = stored["features"]
    metadata = json.loads((layer_cache / "layered.json").read_text(encoding="utf-8"))
    assert np.allclose(cached, expected, rtol=0, atol=1e-7)
    assert base_report["selected_hidden_state_layer"] is None
    assert layer_report["selected_hidden_state_layer"] == 2
    assert layer_report["experiment_label"] == "experimental"
    assert base_report["feature_representation_fingerprint"] != layer_report["feature_representation_fingerprint"]
    assert metadata["selected_hidden_state_layer"] == 2
    with pytest.raises(ValueError, match="between 1 and 3"):
        extract_frozen_features(manifest, checkpoint, "tiny-revision", tmp_path / "bad-layer", AUDIO_PREPROCESSING_FINGERPRINT, "cpu", hidden_state_layer=4, encoder_model=encoder)


def test_shared_waveform_preprocessing_preserves_m2_canonical_bytes(tmp_path):
    import sys
    sys.path.insert(0,str(M2/"src"))
    from asa_m2.audio.loader import load_audio as m2_load_audio
    from asa_m2.audio.resampler import prepare_audio, write_wav
    from asa_m2.config import AudioConfig
    source=tmp_path/"stereo_44k.wav";seconds=np.arange(4410,dtype=np.float64)/44100
    signal=np.stack([0.2*np.sin(2*np.pi*260*seconds),0.1*np.sin(2*np.pi*390*seconds)],axis=1)
    sf.write(source,signal,44100,subtype="PCM_16")
    decoded=m2_load_audio(source);m2_wave=prepare_audio(decoded,AudioConfig()).samples
    shared=preprocess_waveform(decoded.samples,decoded.info.sample_rate,16000,normalize=False,output_dtype=np.float64,clip=True)
    assert np.array_equal(m2_wave,shared)
    m2_path=tmp_path/"m2.wav";shared_path=tmp_path/"shared.wav"
    write_wav(m2_path,m2_wave,16000,AudioConfig().subtype)
    sf.write(shared_path,shared,16000,subtype=AudioConfig().subtype,format="WAV")
    assert m2_path.read_bytes()==shared_path.read_bytes()
    normalized,rate=load_canonical_audio(shared_path)
    assert rate==16000 and normalized.ndim==1 and normalized.std()==pytest.approx(1.0,abs=1e-5)


@pytest.mark.integration
@pytest.mark.skipif(not (PROJECT / "models/pretrained/xls-r-300m/config.json").is_file(), reason="pretrained XLS-R model files are external and are not copied into the source monorepo")
def test_timing_matches_pinned_xlsr_and_synthetic_configuration():
    config_path = PROJECT / "models/pretrained/xls-r-300m/config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    geometry = convolution_geometry(config)
    assert geometry.stride_samples == 320 and geometry.receptive_field_samples == 400
    assert geometry.step_seconds_at_16k == pytest.approx(0.02)
    assert geometry.receptive_seconds_at_16k == pytest.approx(0.025)
    synthetic = {"conv_kernel": [3, 3], "conv_stride": [2, 1]}
    assert convolution_geometry(synthetic).stride_samples == 2
    assert convolution_geometry(synthetic).receptive_field_samples == 7
    assert convolution_output_length(20, synthetic) == 7
    starts, ends, centers = frame_intervals(7, 20, 16000, synthetic)
    assert starts[0] == 0 and ends[0] == pytest.approx(7 / 16000)
    assert centers[0] == pytest.approx(3.5 / 16000)


def test_loso_aggregate_keeps_speaker_weighting_separate(inventory):
    speaker_rows = [
        {"held_out_speaker": "HQTV", "substitutions": 1, "deletions": 0, "insertions": 0, "reference_phones": 10, "per_percent": 10.0},
        {"held_out_speaker": "PNV", "substitutions": 0, "deletions": 1, "insertions": 0, "reference_phones": 10, "per_percent": 10.0},
        {"held_out_speaker": "THV", "substitutions": 0, "deletions": 0, "insertions": 3, "reference_phones": 10, "per_percent": 30.0},
        {"held_out_speaker": "TLV", "substitutions": 1, "deletions": 1, "insertions": 0, "reference_phones": 10, "per_percent": 20.0},
    ]
    report = aggregate_loso_counts(speaker_rows, [(1, 1)] * 10, inventory, 40)
    assert report["corpus_micro"]["per_percent"] == pytest.approx(17.5)
    assert report["speaker_level_per_percent"]["mean"] == pytest.approx(17.5)
    assert report["speaker_level_per_percent"]["median"] == pytest.approx(15.0)
    assert report["speaker_level_per_percent"]["standard_deviation_population"] > 0


def test_per_speaker_evaluation_csv_includes_completion_status(tmp_path):
    path = tmp_path / "per_speaker_results.csv"
    _write_per_speaker_results(path, [{
        "held_out_speaker": "HQTV",
        "seed_count": 3,
        "evaluation_status": "complete",
        "mean_per_percent": 61.0,
        "standard_deviation_across_seeds": 1.0,
        "median_per_percent": 61.0,
        "results_by_seed": {"42": 60.0, "52": 61.0, "62": 62.0},
    }])

    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["evaluation_status"] == "complete"
    assert json.loads(rows[0]["results_by_seed"]) == {"42": 60.0, "52": 61.0, "62": 62.0}


def test_cached_training_starts_the_head_with_the_configured_blank_bias(tmp_path, inventory):
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    assignments = tmp_path / "folds.json"
    make_vietnamese_loso(manifest, assignments, tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, assignments, tmp_path / "folds", inventory.fingerprint())
    write_feature_cache(manifest, rows, tmp_path / "features")
    config = {
        "model": {"checkpoint": "tiny-local", "revision": "tiny-revision", "encoder_frozen": True, "num_classes": inventory.num_classes, "blank_id": inventory.blank_id},
        "audio": {"sample_rate": 16000},
        # A zero learning rate leaves the head exactly as it was initialized.
        "training": {"seed": 11, "learning_rate": 0.0, "weight_decay": 0.0, "max_epochs": 1, "early_stopping_patience": 5, "gradient_clip_norm": 1.0, "blank_bias_init": 3.0},
    }
    checkpoint = train_cached(config, fold_csvs[0], tmp_path / "run", inventory, tmp_path / "features", split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV", model_factory=TinyCTC, fold_id=1)
    bias = torch.load(checkpoint, map_location="cpu", weights_only=False)["head"]["bias"]
    assert float(bias[inventory.blank_id]) == 3.0
    assert all(abs(float(b)) < 1.0 for i, b in enumerate(bias) if i != inventory.blank_id)


def _tiny_config(inventory, **training):
    return {
        "model": {"checkpoint": "tiny-local", "revision": "tiny-revision", "encoder_frozen": True, "num_classes": inventory.num_classes, "blank_id": inventory.blank_id},
        "audio": {"sample_rate": 16000},
        "training": {"seed": 11, "learning_rate": 0.001, "weight_decay": 0.0, "max_epochs": 1, "early_stopping_patience": 5, "gradient_clip_norm": 1.0, "blank_bias_init": 3.0, **training},
    }


def test_cached_training_warm_starts_the_head_from_a_stage1_checkpoint(tmp_path, inventory):
    from asa_m3.cached_training import _load_init_head
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    make_vietnamese_loso(manifest, tmp_path / "folds.json", tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, tmp_path / "folds.json", tmp_path / "folds", inventory.fingerprint())
    write_feature_cache(manifest, rows, tmp_path / "features")
    kwargs = dict(split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV", model_factory=TinyCTC, fold_id=1)
    stage1 = train_cached(_tiny_config(inventory), fold_csvs[0], tmp_path / "stage1", inventory, tmp_path / "features", **kwargs)
    template = str(tmp_path / "stage1" / "best.pt")
    warm = train_cached(_tiny_config(inventory, learning_rate=0.0, init_head_from=template), fold_csvs[0], tmp_path / "stage2", inventory, tmp_path / "features", **kwargs)
    source = torch.load(stage1, map_location="cpu", weights_only=False)
    target = torch.load(warm, map_location="cpu", weights_only=False)
    for key, value in source["head"].items():
        assert torch.equal(value, target["head"][key])
    assert target["effective_config"]["init_head_sha256"] == digest(stage1)
    other = _tiny_config(inventory)
    other["model"]["hidden_state_layer"] = 18
    with pytest.raises(ValueError, match="hidden_state_layer"):
        _load_init_head(stage1, inventory, other, source["encoder_checkpoint_fingerprint"])
    with pytest.raises(ValueError, match="encoder"):
        _load_init_head(stage1, inventory, _tiny_config(inventory), "another-encoder")


def test_multidataset_policies_train_across_caches_and_reject_leaks(tmp_path, inventory):
    import shutil

    from asa_m3.cached_training import validate_multidataset_rows
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    make_vietnamese_loso(manifest, tmp_path / "folds.json", tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, tmp_path / "folds.json", tmp_path / "folds", inventory.fingerprint())
    write_feature_cache(manifest, rows, tmp_path / "features")
    shutil.copytree(tmp_path / "features", tmp_path / "features_b")
    with fold_csvs[0].open(encoding="utf-8-sig", newline="") as stream:
        fold_rows = list(csv.DictReader(stream))
    for i, row in enumerate(fold_rows):
        row["dataset"] = "l2arctic"
        row["feature_cache_dir"] = str(tmp_path / ("features_b" if i % 2 else "features"))
    stage1 = [{**r, "split": "validation" if r["speaker_id"] == "TLV" else "train"} for r in fold_rows if r["speaker_id"] != "HQTV"]
    split = tmp_path / "stage1.csv"
    with split.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stage1[0]))
        writer.writeheader()
        writer.writerows(stage1)
    checkpoint = train_cached(_tiny_config(inventory), split, tmp_path / "run", inventory, tmp_path / "unused", split_policy="multidataset_speaker_disjoint", model_factory=TinyCTC)
    assert torch.load(checkpoint, map_location="cpu", weights_only=False)["split_policy"] == "multidataset_speaker_disjoint"

    validate_multidataset_rows(fold_rows, "joint_multidataset_loso", "HQTV")
    first_tlv = next(r["sample_id"] for r in stage1 if r["speaker_id"] == "TLV")
    leaked = [{**r, "split": "train"} if r["sample_id"] == first_tlv else r for r in stage1]
    with pytest.raises(ValueError, match="speaker-disjoint"):
        validate_multidataset_rows(leaked, "multidataset_speaker_disjoint", None)
    with pytest.raises(ValueError, match="exclusive"):
        validate_multidataset_rows(fold_rows, "joint_multidataset_loso", "PNV")
    unverified = [{**r, "label_provenance": "speechocean762_expert_scores"} if r["split"] == "train" else r for r in fold_rows]
    with pytest.raises(ValueError, match="Unverified"):
        validate_multidataset_rows(unverified, "joint_multidataset_loso", "HQTV")


def test_cached_training_sample_weights_and_l2sp_anchor_the_stage1_head(tmp_path, inventory):
    import random

    from asa_m3.cached_training import sample_weight, weighted_epoch
    random.seed(0)
    rows = [{"sample_id": str(i), "dataset": "buckeye" if i % 2 else "epadb", "l1": "x"} for i in range(2000)]
    epoch = weighted_epoch(rows, {"dataset:buckeye": 0.5, "dataset:epadb": 2.0})
    assert sum(r["dataset"] == "epadb" for r in epoch) == 2000
    assert 400 < sum(r["dataset"] == "buckeye" for r in epoch) < 600
    assert weighted_epoch(rows, None) == rows
    assert sample_weight({"dataset": "l2arctic", "l1": "Vietnamese"}, None) == 1.0
    assert sample_weight({"dataset": "l2arctic", "l1": "Vietnamese"}, {"dataset:l2arctic": 2, "l1:Vietnamese": 3}) == 6.0
    manifest, rows = create_verified_fixture(tmp_path, inventory)
    make_vietnamese_loso(manifest, tmp_path / "folds.json", tmp_path / "summary.md", seed=4)
    fold_csvs = materialize_loso_folds(manifest, tmp_path / "folds.json", tmp_path / "folds", inventory.fingerprint())
    write_feature_cache(manifest, rows, tmp_path / "features")
    kwargs = dict(split_policy="loso_with_utterance_level_validation", held_out_speaker="HQTV", model_factory=TinyCTC, fold_id=1)
    stage1 = train_cached(_tiny_config(inventory), fold_csvs[0], tmp_path / "stage1", inventory, tmp_path / "features", **kwargs)
    init = torch.load(stage1, map_location="cpu", weights_only=False)["head"]

    def distance(run: str, **training) -> float:
        ckpt = train_cached(_tiny_config(inventory, learning_rate=0.05, init_head_from=str(stage1), **training), fold_csvs[0],
                            tmp_path / run, inventory, tmp_path / "features", **kwargs)
        head = torch.load(ckpt, map_location="cpu", weights_only=False)["head"]
        return float(sum(((head[k] - init[k]) ** 2).sum() for k in init))

    assert distance("zero_weight", sample_weights={"l1:Vietnamese": 0.0}) == 0.0
    free, anchored = distance("free"), distance("anchored", l2sp_lambda=100.0)
    assert anchored < free
    with pytest.raises(ValueError, match="l2sp_lambda"):
        train_cached(_tiny_config(inventory, l2sp_lambda=1.0, blank_bias_init=None), fold_csvs[0], tmp_path / "bad", inventory, tmp_path / "features", **kwargs)
