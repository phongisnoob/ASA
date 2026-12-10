from __future__ import annotations

import csv
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from asa_m3.annotations import parse_manual_phone_label
from asa_m3.audio import AUDIO_PREPROCESSING_FINGERPRINT, preprocess_waveform
from asa_m3.audio_dataset import verify_manifest_row
from asa_m3.ctc import greedy_decode, minimum_ctc_frames, validate_target
from asa_m3.dataset import audit_archive, prepare_archive
from asa_m3.export import export_m4
from asa_m3.inventory import PhoneInventory
from asa_m3.m2_audio import verify_m2_audio
from asa_m3.metrics import align_counts, align_sequence, phone_level_metrics
from asa_m3.model import FrozenXLSRCTC, model_options
from asa_m3.module_paths import M2_ROOT as M2
from asa_m3.module_paths import M4_ROOT as M4
from asa_m3.training import (
    checkpoint_provenance,
    make_speaker_split,
    restore_training_state,
    rng_state,
    validate_checkpoint_provenance,
)

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inventory():
    return PhoneInventory.load(M2/"src/asa_m2/resources/phone_to_id.json", M2/"src/asa_m2/resources/id_to_phone.json", M2/"src/asa_m2/resources/phoneme_inventory.json", M4/"src/asa_m4/resources/default_phone_inventory.json")


def test_shared_inventory_is_complete_and_consistent(inventory):
    assert inventory.inventory_id == "asa-arpabet-cmu39"
    assert inventory.version == "1.0.0"
    assert len(inventory.phone_to_id) == 39
    assert inventory.blank_id == 0 and inventory.num_classes == 40
    assert inventory.id_to_phone[inventory.phone_to_id["TH"]] == "TH"


@pytest.mark.parametrize(("source", "phone", "status"), [
    ("TH", "TH", "reviewed_correct"),
    ("TH,S,s", "S", "verified_substitution"),
    ("sil,P,a", "P", "verified_insertion"),
    ("TH,sil,d", None, "verified_deletion"),
])
def test_actual_phone_annotation_semantics(source, phone, status, inventory):
    got = parse_manual_phone_label(source, set(inventory.phone_to_id))
    assert (got.phone, got.status) == (phone, status)


@pytest.mark.parametrize("label", ["TH,err,s", "TH,S*,s", "garbage", "TH,sil,x"])
def test_uncertain_or_unknown_annotation_is_rejected(label, inventory):
    with pytest.raises(ValueError):
        parse_manual_phone_label(label, set(inventory.phone_to_id))


def test_ctc_repeats_require_blank_frame():
    assert minimum_ctc_frames([4, 4]) == 3
    with pytest.raises(ValueError, match="at least 3"):
        validate_target([4, 4], blank_id=0, num_classes=40, input_frames=2)


def test_ctc_targets_reject_blank_and_out_of_range():
    for target in ([0], [40]):
        with pytest.raises(ValueError): validate_target(target, blank_id=0, num_classes=40, input_frames=4)


def test_ctc_loss_is_finite_on_valid_repeated_target():
    logits=torch.randn(5,1,40).log_softmax(-1)
    loss=torch.nn.CTCLoss(blank=0)(logits,torch.tensor([4,4]),torch.tensor([5]),torch.tensor([2]))
    assert torch.isfinite(loss)


def test_greedy_decode_blank_and_repeat_rules():
    ids, frames = greedy_decode(np.eye(4, dtype=np.float32)[[1,1,0,1,2,2,0]])
    assert ids == [1,1,2]
    assert frames == [0,3,4]


def test_sequence_alignment_counts_sub_delete_insert():
    assert align_counts([1,2,3], [1,4,3,5]) == (1,0,1)
    assert align_counts([1,2], [1]) == (0,1,0)
    assert align_sequence([1,2],[1,3]) == [(1,1),(2,3)]
    metrics=phone_level_metrics([(1,1),(2,3),(None,3)],{1:"AA",2:"AE",3:"AH"})
    assert metrics["per_phone"]["AA"]["precision"]==1
    assert metrics["per_phone"]["AE"]["recall"]==0


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.config = type("Cfg", (), {"hidden_size": 8})(); self.proj = nn.Linear(1, 8)
    def forward(self, input_values, attention_mask=None):
        x = self.proj(input_values.unsqueeze(-1)); return type("Output", (), {"last_hidden_state": x})()
    def _get_feat_extract_output_lengths(self, lengths): return lengths


class LayeredEncoder(TinyEncoder):
    def __init__(self):
        super().__init__()
        self.config.num_hidden_layers = 3

    def forward(self, input_values, attention_mask=None, output_hidden_states=False):
        x = self.proj(input_values.unsqueeze(-1))
        hidden_states = (x, x + 1, x + 2, x + 3)
        if output_hidden_states:
            return type("Output", (), {"last_hidden_state": hidden_states[-1], "hidden_states": hidden_states})()
        return type("Output", (), {"last_hidden_state": hidden_states[-1]})()


def test_encoder_is_frozen_and_head_updates():
    torch.manual_seed(9); model = FrozenXLSRCTC(num_classes=40, encoder=TinyEncoder()); model.train()
    before = [p.detach().clone() for p in model.encoder.parameters()]
    head_before = model.head.weight.detach().clone()
    logits = model(torch.randn(1, 5)); loss = logits.sum(); loss.backward()
    torch.optim.SGD(model.head.parameters(), lr=.01).step()
    assert all(p.grad is None and torch.equal(p, old) for p, old in zip(model.encoder.parameters(), before, strict=True))
    assert not torch.equal(head_before, model.head.weight)
    assert model(torch.randn(1, 5)).shape == (1,5,40)
    assert not model.encoder.training


def test_intermediate_layer_is_optional_and_experimental_provenance_is_bound(inventory):
    """All inputs and encoder outputs are synthetic fixtures; no model weights are loaded."""
    encoder = LayeredEncoder()
    model = FrozenXLSRCTC(num_classes=40, encoder=encoder, hidden_state_layer=2)
    values = torch.randn(1, 5)
    expected = model.head(encoder(values, output_hidden_states=True).hidden_states[2])
    assert torch.allclose(model(values), expected)
    assert model.hidden_state_layer == 2

    config = {"model": {"checkpoint": "tiny-local", "revision": "tiny", "hidden_state_layer": 2}, "training": {"seed": 42}}
    provenance = checkpoint_provenance(model, inventory, config)
    assert provenance["experiment_label"] == "experimental"
    assert provenance["hidden_state_layer"] == 2
    assert len(provenance["experiment_fingerprint"]) == 64
    validate_checkpoint_provenance(provenance, inventory, config, model)
    seed_config = {"model": dict(config["model"]), "training": {"seed": 52}}
    layer_config = {"model": {**config["model"], "hidden_state_layer": 3}, "training": dict(config["training"])}
    layer_model = FrozenXLSRCTC(num_classes=40, encoder=LayeredEncoder(), hidden_state_layer=3)
    assert checkpoint_provenance(model, inventory, seed_config)["experiment_fingerprint"] != provenance["experiment_fingerprint"]
    assert checkpoint_provenance(layer_model, inventory, layer_config)["experiment_fingerprint"] != provenance["experiment_fingerprint"]
    corrupted = {**provenance, "hidden_state_layer": 3}
    with pytest.raises(ValueError, match="Experimental hidden-layer checkpoint provenance"):
        validate_checkpoint_provenance(corrupted, inventory, config, model)
    with pytest.raises(ValueError, match="between 1 and 3"):
        FrozenXLSRCTC(num_classes=40, encoder=LayeredEncoder(), hidden_state_layer=4)


def test_checkpoint_mapping_fingerprint_and_training_state_restore(inventory):
    config={"model":{"checkpoint":"facebook/wav2vec2-xls-r-300m","revision":None}}
    model=FrozenXLSRCTC(num_classes=40,encoder=TinyEncoder());provenance=checkpoint_provenance(model,inventory,config)
    optimizer=torch.optim.AdamW(model.head.parameters())
    state={**provenance,"head":model.head.state_dict(),"optimizer":optimizer.state_dict(),"epoch":4,"best_metric":50.0,"best_validation_ctc_loss":5.2,"patience_counter":1,"rng_state":rng_state(),"split_manifest_sha256":"abc"}
    validate_checkpoint_provenance(state,inventory,config,model)
    corrupted=dict(state);corrupted["phone_to_id"]={**inventory.phone_to_id,"AA":39}
    with pytest.raises(ValueError,match="phone_to_id"):
        validate_checkpoint_provenance(corrupted,inventory,config,model)
    resumed=restore_training_state(state,model,optimizer,inventory,config,"abc")
    assert resumed[:4]==(4,50.0,5.2,1)
    with pytest.raises(ValueError,match="split manifest"):
        restore_training_state(state,model,optimizer,inventory,config,"different")


def test_speaker_split_rejects_single_speaker_without_leakage(tmp_path):
    manifest=tmp_path/"samples.csv"
    rows=[split_record("a","spk1"),split_record("b","spk1")]
    with manifest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError, match="at least 3 speakers"):
        make_speaker_split(manifest, tmp_path/"split.csv")


def split_record(sample_id,speaker_id,l1="Vietnamese"):
    return {"sample_id":sample_id,"speaker_id":speaker_id,"l1":l1,"audio_path":"audio.wav","source_audio_path":"source.wav","source_audio_sha256":"a"*64,"annotation_path":"labels.TextGrid","annotation_sha256":"b"*64,"phone_ids":"[1]","phone_labels":"[\"AA\"]","label_provenance":"l2arctic_manual_annotation","verified_actual_phones":"true","source_archive_path":"HQTV.zip","source_archive_sha256":"c"*64,"source_audio_member":"HQTV/wav/audio.wav","source_annotation_member":"HQTV/annotation/labels.TextGrid","annotation_source":"L2-ARCTIC-manual-annotation-tier"}


def test_split_keeps_speakers_disjoint(tmp_path):
    manifest=tmp_path/"samples.csv";rows=[split_record(f"{s}_{i}",s) for s in "abcdef" for i in range(2)]
    with manifest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=make_speaker_split(manifest,tmp_path/"out/split.csv")
    sets=[set(result["speaker_split"][name]) for name in ("train","validation","test")]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])


def test_split_reports_stratified_l1_coverage(tmp_path):
    manifest=tmp_path/"samples.csv";rows=[]
    for l1 in ("Hindi","Vietnamese"):
        for ix in range(4):rows.append(split_record(f"{l1}_{ix}",f"{l1}_{ix}",l1))
    with manifest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=make_speaker_split(manifest,tmp_path/"split.csv",seed=42)
    assert all(not result["l1_coverage"][s]["absent"] for s in ("train","validation","test"))
    assert result==make_speaker_split(manifest,tmp_path/"split2.csv",seed=42)


def test_failed_make_split_preserves_existing_csv_and_writes_status(tmp_path,monkeypatch):
    from asa_m3 import cli
    manifest=tmp_path/"samples.csv";rows=[split_record("a","only"),split_record("b","only")]
    with manifest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    output=tmp_path/"split.csv";original=b"previous-valid-split\r\nkeep-me\r\n";output.write_bytes(original)
    monkeypatch.setattr(cli,"inventory",lambda: object())
    assert cli.main(["make-split","--manifest",str(manifest),"--output",str(output)])==2
    assert output.read_bytes()==original
    status=json.loads((tmp_path/"split_status.json").read_text(encoding="utf-8"))
    assert status["status"]=="blocked" and status["existing_split_preserved"] is True
    assert "at least 3 speakers" in status["reason"]


@pytest.mark.integration
@pytest.mark.skipif(not (M2 / "downloads/l2arctic/HQTV.zip").is_file(), reason="HQTV archive is intentionally excluded from the source monorepo")
def test_sample_ids_match_audit_preparation_and_file_names(tmp_path,inventory):
    archive=M2/"downloads/l2arctic/HQTV.zip";report=audit_archive(archive,inventory)
    assert report["verified_training_samples"]==113
    assert report["parsed_phone_labels_all_manual_annotations"]==4590
    assert report["verified_actual_phone_labels_eligible_utterances"]==3497
    assert report["excluded_utterance_count"]==37
    assert report["excluded_partial_phone_count"]==1093
    prepare_archive(archive,tmp_path,inventory)
    with (tmp_path/"actual_phone_manifest.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    audited={s["sample_id"]:s for s in report["verified_samples"]}
    assert {r["sample_id"] for r in rows}==set(audited)
    for row in rows:
        assert Path(row["audio_path"]).name==row["sample_id"]+".wav"
        assert Path(row["annotation_path"]).name==row["sample_id"]+".TextGrid"


@pytest.mark.integration
@pytest.mark.skipif(not (PROJECT / "data/actual_phone_manifest.csv").is_file(), reason="participant-level manifest is intentionally excluded from the source monorepo")
def test_packaged_manifest_revalidates_actual_textgrid_and_audio_hash(inventory):
    manifest=PROJECT/"data/actual_phone_manifest.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as f:row=next(csv.DictReader(f))
    verify_manifest_row(row,PROJECT/"data",inventory)


@pytest.mark.integration
@pytest.mark.skipif(not (PROJECT / "data/actual_phone_manifest.csv").is_file(), reason="participant-level manifest is intentionally excluded from the source monorepo")
def test_manifest_rejects_modified_manual_annotation(tmp_path,inventory):
    manifest=PROJECT/"data/actual_phone_manifest.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as f:row=next(csv.DictReader(f))
    for field in ("audio_path","annotation_path"):
        source=PROJECT/"data"/row[field];target=tmp_path/row[field];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    row["annotation_sha256"]="0"*64
    with pytest.raises(ValueError,match="Annotation hash mismatch"):
        verify_manifest_row(row,tmp_path,inventory)


@pytest.mark.integration
@pytest.mark.skipif(not (M2 / "data/processed/l2arctic_demo/corpus_manifest.json").is_file(), reason="M2 demo processing artifacts are not copied into this source monorepo")
def test_m2_canonical_hash_accepts_exact_wav_and_rejects_another():
    corpus=M2/"data/processed/l2arctic_demo/corpus_manifest.json"
    data=json.loads(corpus.read_text(encoding="utf-8"));root=corpus.parent
    first=next(s for s in data["samples"] if s["sample_id"]=="S001");second=next(s for s in data["samples"] if s["sample_id"]=="S002")
    canonical=root/first["audio"]["output_wav"]
    verified=verify_m2_audio(corpus,"S001",canonical)
    assert verified[1]==first["audio"]["output_sha256"]
    assert verified[3]==first["speaker_id"]
    with pytest.raises(ValueError,match="differs from M2 manifest speaker_id"):
        verify_m2_audio(corpus,"S001",canonical,"incorrect-speaker")
    with pytest.raises(ValueError,match="exact canonical M2 WAV"):
        verify_m2_audio(corpus,"S001",root/second["audio"]["output_wav"])


@pytest.mark.integration
@pytest.mark.skipif(not (PROJECT / "data/actual_phone_manifest.csv").is_file(), reason="participant-level manifest is intentionally excluded from the source monorepo")
def test_manifest_cannot_point_at_forced_alignment_textgrid(tmp_path,inventory):
    manifest=PROJECT/"data/actual_phone_manifest.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as f:row=next(csv.DictReader(f))
    forced=tmp_path/"audio"/(row["sample_id"]+".wav");forced.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/"data"/row["audio_path"],forced)
    source_archive=(PROJECT/"data"/row["source_archive_path"]).resolve()
    from zipfile import ZipFile
    with ZipFile(source_archive) as zf:
        forced_tg=next(n for n in zf.namelist() if "/textgrid/" in n.lower() and Path(n).stem=="arctic_a0005")
        annotation_bytes=zf.read(forced_tg)
    tg=tmp_path/"annotations"/(row["sample_id"]+".TextGrid");tg.parent.mkdir(parents=True,exist_ok=True);tg.write_bytes(annotation_bytes)
    altered={**row,"audio_path":str(forced.relative_to(tmp_path)),"annotation_path":str(tg.relative_to(tmp_path)),"annotation_sha256":__import__("hashlib").sha256(annotation_bytes).hexdigest(),"source_annotation_member":forced_tg,"source_audio_member":row["source_audio_member"]}
    with pytest.raises(ValueError,match="manual annotation tier"):
        verify_manifest_row(altered,tmp_path,inventory)


def test_scipy_resampling_is_mono_and_returns_16khz_length():
    rate=44100;t=np.arange(rate,dtype=np.float32)/rate;signal=np.sin(2*np.pi*440*t)
    output=preprocess_waveform(np.stack([signal,signal*.5],axis=1),rate,16000)
    assert output.ndim==1 and len(output)==16000
    assert np.isclose(output.mean(),0,atol=1e-5) and np.isclose(output.std(),1,atol=1e-4)
    assert AUDIO_PREPROCESSING_FINGERPRINT


def test_exporter_writes_m4_metadata_npz_and_hash(tmp_path, inventory):
    wav_path=tmp_path/"s.wav"
    with wave.open(str(wav_path),"wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(b"\0\0"*16000)
    probs=np.full((5,40),1e-4,dtype=np.float32); probs[:,1]=.9961
    starts=np.arange(5,dtype=np.float64)*.02; ends=starts+.025
    model_provenance={"checkpoint_sha256":"a"*64,"checkpoint_fold":1,"checkpoint_seed":42,"held_out_speaker":"HQTV","hidden_state_layer":18,"resolved_model_revision":"synthetic-revision"}
    jp,npz=export_m4("s","speaker",wav_path,16000,probs,starts,ends,inventory,tmp_path/"out","synthetic-test",model_provenance=model_provenance)
    meta=json.loads(jp.read_text(encoding="utf-8"))
    with np.load(npz,allow_pickle=False) as arrays:
        assert arrays["scores"].shape==(5,40)
        assert arrays["frame_start_seconds"].shape==(5,)
        assert arrays["decoded_phone_ids"].tolist()==[1]
    assert meta["kind"]=="asa_m3_phone_posteriors" and meta["audio_sha256"]
    assert meta["phone_inventory_id"]==inventory.inventory_id and meta["decoding_mode"]=="ctc_greedy"
    assert meta["audio_hash_semantics"].startswith("sha256_of_supplied_wav")
    assert meta["model_provenance"]==model_provenance


@pytest.mark.parametrize("bad",[np.empty((0,40),dtype=np.float32),np.full((2,40),np.nan,dtype=np.float32),np.full((2,39),1/39,dtype=np.float32)])
def test_exporter_rejects_invalid_scores_without_creating_output(tmp_path,inventory,bad):
    wav=tmp_path/"a.wav"
    with wave.open(str(wav),"wb") as wf:
        wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(16000);wf.writeframes(b"\0\0"*16000)
    with pytest.raises(ValueError):export_m4("bad",None,wav,16000,bad,np.array([0.]),np.array([.01]),inventory,tmp_path/"out","synthetic")
    assert not (tmp_path/"out").exists()


@pytest.mark.integration
@pytest.mark.skipif(
    not (M2 / "data/processed/l2arctic_demo/corpus_manifest.json").is_file()
    or not (M2 / "data/outputs/l2arctic_demo_alignment/json/S001.json").is_file(),
    reason="M2 demo alignment artifacts are not copied into this source monorepo",
)
def test_actual_m2_canonical_wav_passes_m4_and_different_wav_is_rejected(tmp_path,inventory):
    corpus=M2/"data/processed/l2arctic_demo/corpus_manifest.json";m2dir=M2/"data/outputs/l2arctic_demo_alignment/json"
    manifest=json.loads(corpus.read_text(encoding="utf-8"));sample=next(s for s in manifest["samples"] if s["sample_id"]=="S001");other=next(s for s in manifest["samples"] if s["sample_id"]=="S002")
    audio=corpus.parent/sample["audio"]["output_wav"];wrong_audio=corpus.parent/other["audio"]["output_wav"]
    probs=np.full((40,40),1e-4,dtype=np.float32);probs[:,inventory.phone_to_id["AA"]]=.9961
    starts=np.arange(40)*.02;ends=starts+.025
    export_m4("S001",sample["speaker_id"],audio,16000,probs,starts,ends,inventory,tmp_path,"synthetic-integration-posterior",audio_provenance={"canonical_audio_sha256":sample["audio"]["output_sha256"],"m2_sample_id":"S001"})
    wrong_dir=tmp_path/"wrong";export_m4("S001",sample["speaker_id"],wrong_audio,16000,probs,starts,ends,inventory,wrong_dir,"synthetic-integration-posterior")
    m4_python=M4/".venv/Scripts/python.exe"
    if not m4_python.exists():pytest.skip("M4 integration Python environment unavailable")
    common="from pathlib import Path;from asa_m4.config import load_config;from asa_m4.inventory import load_inventory;from asa_m4.adapters.m2_adapter import load_m2;from asa_m4.adapters.m3_adapter import load_m3;from asa_m4.validation.input_validator import validate_pair;from asa_m4.exceptions import InputMismatchError;"
    code=(common+f"p=Path({str(tmp_path)!r});m2=load_m2({str(m2dir/'S001.json')!r});inv=load_inventory({str(M2/'src/asa_m2/resources/phone_to_id.json')!r});cfg=load_config();m3=load_m3(p/'S001.m3.json',p/'S001.m3.npz',cfg,inv);validate_pair(m2,m3,cfg);print(m3.meta.audio_sha256==m2.audio_sha256,m3.probs.shape,m3.timing.n_frames);")
    good=subprocess.run([str(m4_python),"-c",code],cwd=M4,text=True,capture_output=True,check=True)
    assert "True (40, 40) 40" in good.stdout
    bad_code=(common+f"p=Path({str(wrong_dir)!r});m2=load_m2({str(m2dir/'S001.json')!r});inv=load_inventory({str(M2/'src/asa_m2/resources/phone_to_id.json')!r});cfg=load_config();m3=load_m3(p/'S001.m3.json',p/'S001.m3.npz',cfg,inv);validate_pair(m2,m3,cfg)")
    bad=subprocess.run([str(m4_python),"-c",bad_code],cwd=M4,text=True,capture_output=True)
    assert bad.returncode!=0 and "audio_sha256 differs" in bad.stderr


def test_normalized_head_ignores_each_frames_feature_scale():
    model = FrozenXLSRCTC(encoder=TinyEncoder(), num_classes=5, normalize_hidden_states=True)
    hidden = torch.randn(1, 6, 8)
    scaled = hidden * torch.linspace(1.0, 50.0, 6).view(1, 6, 1) + 7.0
    assert torch.allclose(model.classify_hidden_states(hidden), model.classify_hidden_states(scaled), atol=1e-3)
    plain = FrozenXLSRCTC(encoder=TinyEncoder(), num_classes=5)
    plain.head.load_state_dict(model.head.state_dict())
    assert not torch.allclose(plain.classify_hidden_states(hidden), plain.classify_hidden_states(scaled), atol=1e-4)


def test_model_options_keep_old_configs_on_the_historical_model():
    assert model_options({"checkpoint": "x"}) == {}
    assert model_options({"hidden_state_layer": 18, "normalize_hidden_states": True}) == {"hidden_state_layer": 18, "normalize_hidden_states": True}
    assert model_options({"normalize_hidden_states": False}) == {}
