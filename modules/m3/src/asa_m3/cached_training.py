"""CTC-head training from verified, normalized frozen XLS-R feature caches."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .audio import AUDIO_PREPROCESSING_FINGERPRINT
from .audio_dataset import sha256_file, verify_manifest_row
from .checkpoint_io import load_checkpoint_safely
from .ctc import greedy_decode, validate_target
from .feature_cache import encoder_checkpoint_fingerprint
from .loso import validate_loso_fold_rows
from .metrics import align_counts
from .model import FrozenXLSRCTC, initialize_blank_bias, model_options
from .timing import convolution_output_length, frame_intervals
from .training import (
    checkpoint_provenance,
    restore_rng_state,
    rng_state,
    validate_checkpoint_provenance,
)


def _atomic_torch_save(value, destination: Path) -> None:
    destination.parent.mkdir(parents=True,exist_ok=True)
    fd,temp_name=tempfile.mkstemp(prefix=f".{destination.name}.",suffix=".tmp",dir=destination.parent)
    os.close(fd)
    temp_path=Path(temp_name)
    try:
        torch.save(value,temp_path)
        os.replace(temp_path,destination)
    finally:
        if temp_path.exists():temp_path.unlink()


def _load_cached(row: dict[str, str], cache_dir: Path, *, revision: str, checkpoint_fingerprint: str, hidden_size: int, model_config, hidden_state_layer: int | None = None) -> tuple[torch.Tensor, list[int]]:
    sample_id = row["sample_id"]
    audio_path = Path(row["audio_path"])
    if not audio_path.is_file() or sha256_file(audio_path) != row.get("audio_sha256"):
        raise ValueError(f"Canonical audio SHA-256 mismatch for {sample_id}")
    cache = cache_dir / f"{sample_id}.npz"
    meta_path = cache_dir / f"{sample_id}.json"
    report = json.loads((cache_dir / "extraction_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete" or report.get("checkpoint_fingerprint") != checkpoint_fingerprint or report.get("model_revision") != revision or report.get("audio_preprocessing_fingerprint") != AUDIO_PREPROCESSING_FINGERPRINT or report.get("selected_hidden_state_layer") != hidden_state_layer:
        raise ValueError("Feature extraction report fingerprint/model/preprocessing mismatch")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {"cache_version": 2, "sample_id": sample_id, "speaker_id": row["speaker_id"], "audio_sha256": row["audio_sha256"], "model_revision": revision, "checkpoint_fingerprint": checkpoint_fingerprint, "audio_preprocessing_fingerprint": AUDIO_PREPROCESSING_FINGERPRINT, "selected_hidden_state_layer": hidden_state_layer, "hidden_dimension": hidden_size, "feature_shape_convention": "[frames, hidden_size]", "frame_timing_type": "receptive_field_intervals_with_center"}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Feature metadata fingerprint mismatch for {sample_id}")
    if metadata.get("cache_file_sha256") != sha256_file(cache):
        raise ValueError(f"Feature cache file checksum mismatch for {sample_id}")
    with np.load(cache, allow_pickle=False) as values:
        features = values["features"]
        starts, ends = values["frame_start_seconds"], values["frame_end_seconds"]
    if features.ndim != 2 or features.shape[1] != hidden_size or features.shape != tuple(metadata.get("feature_shape", [])):
        raise ValueError(f"Invalid feature shape for {sample_id}: {features.shape}")
    audio_info=sf.info(audio_path)
    if audio_info.format!="WAV" or audio_info.channels!=1 or audio_info.samplerate!=config_sample_rate(row):
        raise ValueError(f"Canonical audio format/sample rate mismatch for {sample_id}")
    audio_samples=int(audio_info.frames)
    expected_frames=convolution_output_length(audio_samples,model_config)
    expected_starts,expected_ends,expected_centers=frame_intervals(expected_frames,audio_samples,int(config_sample_rate(row)),model_config)
    if len(features) != metadata.get("output_frame_count") or len(features)!=expected_frames or starts.shape != (len(features),) or ends.shape != starts.shape:
        raise ValueError(f"Invalid cached frame timing dimensions for {sample_id}")
    centers = metadata.get("frame_centers_seconds", [])
    if len(centers) != len(features) or not np.allclose((starts + ends) / 2, centers, rtol=0, atol=1e-9) or not np.allclose(starts,expected_starts,rtol=0,atol=1e-9) or not np.allclose(ends,expected_ends,rtol=0,atol=1e-9) or not np.allclose(centers,expected_centers,rtol=0,atol=1e-9) or np.any(ends <= starts) or (np.diff(centers) <= 0).any():
        raise ValueError(f"Invalid cached frame timing metadata for {sample_id}")
    target = [int(i) for i in json.loads(row["phone_ids"])]
    if not target:
        raise ValueError(f"Empty actual-phone target for {sample_id}")
    return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)), target


def config_sample_rate(row: dict[str,str]) -> int:
    return int(row.get("sample_rate") or 16000)


# Manual actual-phone sources accepted by the multi-dataset policies. Their rows come from the unified
# manifest, which validate_manifest() checked (CMU-39 labels, 16 kHz audio, SHA-256); the audio hash is
# checked again for every row when its cached features are loaded.
MULTIDATASET_LABEL_PROVENANCE = frozenset({"l2arctic_manual_annotation", "epadb_annotator1_textgrid", "buckeye_hand_corrected_phones"})
MULTIDATASET_POLICIES = ("multidataset_speaker_disjoint", "joint_multidataset_loso")


def _speaker_key(row: dict[str, str]) -> str:
    return f"{row.get('dataset', 'l2arctic')}:{row['speaker_id']}"


def validate_multidataset_rows(rows: list[dict[str, str]], split_policy: str, held_out_speaker: str | None) -> None:
    splits = {name: [r for r in rows if r.get("split") == name] for name in ("train", "validation", "test")}
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Multi-dataset training requires non-empty train and validation splits")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Multi-dataset split has duplicate sample IDs")
    if any(r.get("split") not in splits for r in rows):
        raise ValueError("Multi-dataset split has rows outside train/validation/test")
    speakers = {name: {_speaker_key(r) for r in rs} for name, rs in splits.items()}
    if split_policy == "multidataset_speaker_disjoint":
        if splits["test"] or speakers["train"] & speakers["validation"]:
            raise ValueError("Stage-1 training needs speaker-disjoint train/validation and no test rows")
    else:
        if not held_out_speaker or speakers["test"] != {f"l2arctic:{held_out_speaker}"} or f"l2arctic:{held_out_speaker}" in speakers["train"] | speakers["validation"]:
            raise ValueError("Held-out test speaker must be exclusive to the test split")
        if any(r.get("label_provenance") != "l2arctic_manual_annotation" for r in splits["test"]):
            raise ValueError("Joint LOSO test rows must be the Vietnamese L2-ARCTIC fold")
    for row in rows:
        if row.get("verified_actual_phones") != "true" or row.get("label_provenance") not in MULTIDATASET_LABEL_PROVENANCE:
            raise ValueError(f"Unverified or unsupported actual-phone row: {row.get('sample_id')}")


def sample_weight(row: dict[str, str], weights: dict[str, float] | None) -> float:
    """Weight of a training row: product of its ``dataset:<name>`` and ``l1:<L1>`` entries (default 1)."""
    if not weights:
        return 1.0
    return float(weights.get(f"dataset:{row.get('dataset', '')}", 1.0)) * float(weights.get(f"l1:{row.get('l1', '')}", 1.0))


def weighted_epoch(rows: list[dict[str, str]], weights: dict[str, float] | None) -> list[dict[str, str]]:
    """One epoch's rows: each appears floor(w) times plus once more with probability frac(w).

    Weights act through sampling, not by scaling the loss: with one utterance per step, gradient
    clipping and Adam both undo a constant loss factor, so a scaled loss barely changes training.
    """
    if not weights:
        return list(rows)
    out = []
    for row in rows:
        w = sample_weight(row, weights)
        if w < 0:
            raise ValueError(f"Negative sample weight for {row.get('sample_id')}")
        out += [row] * int(w) + ([row] if random.random() < w - int(w) else [])
    return out


def _load_init_head(path: Path, inventory, config: dict, checkpoint_fingerprint: str) -> dict:
    """Read a Stage-1 head for warm start after checking it describes the same representation."""
    state = load_checkpoint_safely(path)
    source_model = state.get("config", {}).get("model", {})
    if state.get("inventory_fingerprint") != inventory.fingerprint() or state.get("encoder_checkpoint_fingerprint") != checkpoint_fingerprint:
        raise ValueError("Warm-start head was trained with another inventory or encoder")
    for key in ("hidden_state_layer", "normalize_hidden_states", "num_classes", "blank_id", "revision"):
        if source_model.get(key) != config["model"].get(key):
            raise ValueError(f"Warm-start head differs in model.{key}")
    return state["head"]


def train_cached(config: dict, split_manifest: Path, run_dir: Path, inventory, feature_cache_dir: Path, *, split_policy: str = "speaker_disjoint", held_out_speaker: str | None = None, verified_receipt_path: Path | None = None, model_factory=None, fold_id: int | str | None = None, resume_from: Path | None = None, max_epochs_this_invocation: int | None = None) -> Path:
    """Train a fresh CTC head; frozen XLS-R is used only to initialize provenance."""
    with split_manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Training split is empty")
    if split_policy == "loso_with_utterance_level_validation":
        if not held_out_speaker:
            raise ValueError("LOSO training requires an explicit held-out speaker")
        validate_loso_fold_rows(rows, held_out_speaker)
    elif split_policy == "speaker_disjoint":
        speaker_sets = {name: {r["speaker_id"] for r in rows if r.get("split") == name} for name in ("train", "validation", "test")}
        if any(not speaker_sets[n] for n in speaker_sets) or any(speaker_sets[a] & speaker_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
            raise ValueError("Generic training requires pairwise speaker-disjoint train/validation/test splits")
    elif split_policy in MULTIDATASET_POLICIES:
        validate_multidataset_rows(rows, split_policy, held_out_speaker)
    else:
        raise ValueError(f"Unknown split policy: {split_policy}")
    if config["model"].get("encoder_frozen") is not True or config["model"].get("num_classes") != inventory.num_classes or config["model"].get("blank_id") != inventory.blank_id:
        raise ValueError("Training config must use the frozen encoder and exact shared 40-class inventory")
    if split_policy not in MULTIDATASET_POLICIES and not all(r.get("verified_actual_phones") == "true" and r.get("label_provenance") == "l2arctic_manual_annotation" for r in rows):
        raise ValueError("Every split row must have verified manual actual-phone provenance")

    run_dir.mkdir(parents=True, exist_ok=True)
    verified_path = run_dir / "verified_split.csv"
    if verified_path.exists():
        if sha256_file(verified_path)!=sha256_file(split_manifest):
            raise ValueError("Existing run directory is bound to a different split manifest")
    else:
        shutil.copy2(split_manifest, verified_path)
    split_sha = sha256_file(verified_path)
    # Full provenance is checked once by the LOSO readiness gate. Direct calls
    # without its hash-bound receipt still verify all rows here.
    if verified_receipt_path is not None:
        receipt=json.loads(verified_receipt_path.read_text(encoding="utf-8"))
        fold_metadata=json.loads((split_manifest.parent/"fold_manifest.json").read_text(encoding="utf-8"))
        split_hashes=receipt.get("fold_split_sha256",{})
        if not receipt.get("verified") or receipt.get("inventory_fingerprint")!=inventory.fingerprint() or receipt.get("canonical_manifest_sha256")!=fold_metadata.get("canonical_manifest_sha256") or split_hashes.get(split_manifest.parent.name)!=split_sha:
            raise ValueError("Verified source-provenance receipt does not match this LOSO fold")
    elif split_policy not in MULTIDATASET_POLICIES:
        for row in rows:
            verify_manifest_row(row, split_manifest.parent, inventory)
    if sha256_file(verified_path) != split_sha:
        raise ValueError("Verified split manifest changed during provenance validation")

    training_config = config["training"]
    seed = int(training_config.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    hidden_state_layer=config["model"].get("hidden_state_layer")
    model_class=model_factory or FrozenXLSRCTC
    model=model_class(config["model"]["checkpoint"],config["model"].get("revision"),inventory.num_classes,**model_options(config["model"]))
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError("XLS-R encoder parameters must remain frozen")
    if any(not p.requires_grad for p in model.head.parameters()):
        raise RuntimeError("Fresh CTC head must be trainable")
    head_params = sum(p.numel() for p in model.head.parameters())
    init_head_from = training_config.get("init_head_from")
    if training_config.get("blank_bias_init") is not None and not init_head_from:
        initialize_blank_bias(model.head, inventory.blank_id, float(training_config["blank_bias_init"]))
    if model.head.out_features != inventory.num_classes:
        raise RuntimeError("CTC head output dimension differs from inventory")
    # Rows may name their own cache (one per dataset); every cache must describe the same representation.
    row_cache = {r["sample_id"]: Path(r["feature_cache_dir"]) if r.get("feature_cache_dir") else feature_cache_dir for r in rows}
    cache_dirs = sorted(set(row_cache.values()), key=str)
    report_bytes = {d: (d / "extraction_report.json").read_bytes() for d in cache_dirs}
    reports = {d: json.loads(b) for d, b in report_bytes.items()}
    for report in reports.values():
        if report.get("selected_hidden_state_layer") != hidden_state_layer:
            raise ValueError("Feature cache hidden layer differs from model config")
        if hidden_state_layer is not None and report.get("experiment_label") != "experimental":
            raise ValueError("Intermediate-layer feature cache must be labeled experimental")
    encoder_fingerprints = {r.get("checkpoint_fingerprint", "") for r in reports.values()}
    if len(encoder_fingerprints) != 1:
        raise ValueError("Feature caches were extracted with different encoder weights")
    checkpoint_fingerprint = encoder_fingerprints.pop()
    report = reports[cache_dirs[0]]
    revision = str(config["model"].get("revision") or "")
    checkpoint_path = Path(config["model"]["checkpoint"])
    if checkpoint_path.is_dir() and encoder_checkpoint_fingerprint(checkpoint_path) != checkpoint_fingerprint:
        raise ValueError("Feature cache encoder fingerprint differs from the current local checkpoint weights")
    if len(cache_dirs) == 1:
        cache_fingerprint = hashlib.sha256(report_bytes[cache_dirs[0]]).hexdigest()
    else:
        cache_fingerprint = hashlib.sha256(json.dumps(sorted(hashlib.sha256(b).hexdigest() for b in report_bytes.values())).encode()).hexdigest()
    init_head_path = Path(str(init_head_from).format(seed=seed)) if init_head_from else None
    if init_head_path is not None:
        model.head.load_state_dict(_load_init_head(init_head_path, inventory, config, checkpoint_fingerprint))
    # L2-SP (Li et al., 2018): lambda * ||theta - theta_init||^2 keeps the head near its initial head.
    l2sp_lambda = float(training_config.get("l2sp_lambda", 0.0))
    if l2sp_lambda and init_head_path is None:
        raise ValueError("training.l2sp_lambda needs training.init_head_from as its anchor")
    anchor = {name: value.detach().clone() for name, value in model.head.named_parameters()} if l2sp_lambda else {}
    weights = training_config.get("sample_weights")
    if split_policy == "loso_with_utterance_level_validation":
        fold_metadata=json.loads((split_manifest.parent/"fold_manifest.json").read_text(encoding="utf-8"))
        if fold_metadata.get("canonical_manifest_sha256")!=report.get("canonical_manifest_sha256") or fold_metadata.get("inventory_fingerprint")!=inventory.fingerprint():
            raise ValueError("Fold, cache and inventory fingerprints do not identify the same experiment")
    cached = {}
    for row in rows:
        features, target = _load_cached(row, row_cache[row["sample_id"]], revision=revision, checkpoint_fingerprint=checkpoint_fingerprint, hidden_size=int(model.encoder.config.hidden_size),model_config=model.encoder.config,hidden_state_layer=hidden_state_layer)
        validate_target(target,blank_id=inventory.blank_id,num_classes=inventory.num_classes,input_frames=len(features))
        cached[row["sample_id"]] = (features,target)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.encoder.to("cpu").eval()
    model.head.to(device)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=training_config["learning_rate"], weight_decay=training_config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=float(training_config.get("scheduler_factor",0.5)),patience=int(training_config.get("scheduler_patience",2)),threshold=float(training_config.get("scheduler_threshold",0.0)))
    loss_fn = torch.nn.CTCLoss(blank=inventory.blank_id, zero_infinity=False)
    by_split = {name: [r for r in rows if r.get("split") == name] for name in ("train", "validation", "test")}
    effective = {"config": config, "split_policy": split_policy, "held_out_speaker": held_out_speaker, "split_sha256": split_sha, "feature_cache_fingerprint": cache_fingerprint, "encoder_fingerprint": checkpoint_fingerprint, "inventory_fingerprint": inventory.fingerprint(), "resolved_model_revision": revision, "seed": seed, "device": str(device), "torch_version": torch.__version__, "feature_cached": True, "encoder_executions_during_epochs": 0, "trainable_parameter_names": ["head.weight", "head.bias"], "trainable_parameter_count": head_params}
    if hidden_state_layer is not None:
        effective.update({"experiment_label":"experimental","hidden_state_layer":hidden_state_layer,"feature_representation_fingerprint":report.get("feature_representation_fingerprint")})
    effective["fold_id"]=fold_id
    if init_head_path is not None:
        effective.update({"init_head_from":str(init_head_path),"init_head_sha256":sha256_file(init_head_path)})
    history_path = run_dir / "history.jsonl"
    effective_path=run_dir/"effective_config.json"
    if resume_from is None and (history_path.exists() or (run_dir/"last.pt").exists() or (run_dir/"best.pt").exists()):
        raise FileExistsError(f"Run already exists; pass resume_from for a partial run: {run_dir}")
    if effective_path.exists():
        old_effective=json.loads(effective_path.read_text(encoding="utf-8"))
        if old_effective!=effective:raise ValueError("Resume configuration differs from the recorded run configuration")
    else:
        effective_path.write_text(json.dumps(effective, indent=2), encoding="utf-8")
    start_epoch=0;global_step=0;best_per=float("inf");best_val_loss=float("inf");patience=0;best_epoch=0
    if resume_from is None:
        pass
    else:
        resume_from=Path(resume_from)
        state=load_checkpoint_safely(resume_from)
        validate_checkpoint_provenance(state,inventory,config,model)
        if state.get("split_manifest_sha256")!=split_sha or state.get("seed")!=seed or state.get("fold_id")!=fold_id:
            raise ValueError("Resume checkpoint split, seed, or fold identity mismatch")
        if state.get("feature_cache_fingerprint")!=cache_fingerprint or state.get("inventory_fingerprint")!=inventory.fingerprint():
            raise ValueError("Resume checkpoint cache or inventory fingerprint mismatch")
        model.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" not in state:raise ValueError("Resume checkpoint is missing scheduler state")
        scheduler.load_state_dict(state["scheduler"])
        start_epoch=int(state["epoch"]);global_step=int(state["global_step"]);best_per=float(state["best_metric"]);best_val_loss=float(state["best_validation_ctc_loss"]);patience=int(state["patience_counter"]);best_epoch=int(state["best_epoch"])
        if not history_path.exists():raise ValueError("Resume checkpoint has no matching training history")
        history=[json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        epochs=[int(entry["epoch"]) for entry in history]
        if epochs not in (list(range(1,start_epoch+1)),list(range(1,start_epoch))):
            raise ValueError("Training history epochs do not match resume checkpoint")
        if len(epochs)<start_epoch:
            missing_entry=state.get("last_history_entry")
            if not missing_entry or int(missing_entry.get("epoch",-1))!=start_epoch:
                raise ValueError("Resume checkpoint cannot repair its last missing history entry")
            with history_path.open("a",encoding="utf-8") as stream:stream.write(json.dumps(missing_entry)+"\n")
        restore_rng_state(state["rng_state"])
    if start_epoch>int(training_config["max_epochs"]):
        raise ValueError("Resume checkpoint epoch is beyond the configured maximum")
    if max_epochs_this_invocation is not None and max_epochs_this_invocation<1:
        raise ValueError("max_epochs_this_invocation must be at least one")
    start = time.perf_counter()
    completed_this_call=0;stopped_early=False;last_history_entry=None
    epoch_limit=min(int(training_config["max_epochs"]),start_epoch+max_epochs_this_invocation if max_epochs_this_invocation is not None else int(training_config["max_epochs"]))
    for epoch in range(start_epoch,epoch_limit):
        model.head.train(); train_losses=[]
        order=weighted_epoch(by_split["train"],weights); random.shuffle(order)
        for row in order:
            features,target=cached[row["sample_id"]]
            validate_target(target,blank_id=inventory.blank_id,num_classes=inventory.num_classes,input_frames=len(features))
            hidden=features.unsqueeze(0).to(device)
            logits=model.classify_hidden_states(hidden)
            loss=loss_fn(F.log_softmax(logits,dim=-1).transpose(0,1),torch.tensor(target,dtype=torch.long,device=device),torch.tensor([len(features)],device=device),torch.tensor([len(target)],device=device))
            if not torch.isfinite(loss): raise ValueError(f"Non-finite cached CTC loss for {row['sample_id']}")
            ctc_value=float(loss.detach())
            if l2sp_lambda:
                loss=loss+l2sp_lambda*sum(((value-anchor[name].to(value.device))**2).sum() for name,value in model.head.named_parameters())
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),training_config["gradient_clip_norm"]);optimizer.step();train_losses.append(ctc_value);global_step+=1
        model.head.eval();val_losses=[];subs=dels=ins=refs=0
        with torch.no_grad():
            for row in by_split["validation"]:
                features,target=cached[row["sample_id"]];logits=model.classify_hidden_states(features.unsqueeze(0).to(device))
                loss=loss_fn(F.log_softmax(logits,dim=-1).transpose(0,1),torch.tensor(target,dtype=torch.long,device=device),torch.tensor([len(features)],device=device),torch.tensor([len(target)],device=device))
                if not torch.isfinite(loss): raise ValueError(f"Non-finite validation CTC loss for {row['sample_id']}")
                val_losses.append(float(loss));hyp,_=greedy_decode(logits[0].float().cpu().numpy(),inventory.blank_id);s,d,i=align_counts(target,hyp);subs+=s;dels+=d;ins+=i;refs+=len(target)
        val_loss=float(np.mean(val_losses));val_per=100*(subs+dels+ins)/max(1,refs);improved=(val_per<best_per) or (val_per==best_per and val_loss<best_val_loss)
        if improved: best_per,best_val_loss,patience,best_epoch=val_per,val_loss,0,epoch+1
        else: patience+=1
        scheduler.step(val_per)
        provenance=checkpoint_provenance(model,inventory,config)
        last_history_entry={"epoch":epoch+1,"global_step":global_step,"train_ctc_loss":float(np.mean(train_losses)),"validation_ctc_loss":val_loss,"validation_per_percent":val_per,"learning_rate":optimizer.param_groups[0]["lr"],"best":improved}
        state={**provenance,"head":model.head.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"epoch":epoch+1,"global_step":global_step,"best_epoch":best_epoch,"best_metric":best_per,"best_validation_ctc_loss":best_val_loss,"patience_counter":patience,"validation_per_percent":val_per,"validation_ctc_loss":val_loss,"config":config,"split_manifest_sha256":split_sha,"split_policy":split_policy,"held_out_speaker":held_out_speaker,"fold_id":fold_id,"feature_cache_fingerprint":cache_fingerprint,"encoder_checkpoint_fingerprint":checkpoint_fingerprint,"inventory_fingerprint":inventory.fingerprint(),"seed":seed,"effective_config":effective,"rng_state":rng_state(),"last_history_entry":last_history_entry,"train_sample_ids":[r["sample_id"] for r in by_split["train"]],"validation_sample_ids":[r["sample_id"] for r in by_split["validation"]],"test_sample_ids":[r["sample_id"] for r in by_split["test"]]}
        _atomic_torch_save(state,run_dir/"last.pt")
        if improved: _atomic_torch_save(state,run_dir/"best.pt")
        with history_path.open("a",encoding="utf-8") as stream: stream.write(json.dumps(last_history_entry)+"\n")
        completed_this_call+=1
        if patience>=int(training_config["early_stopping_patience"]):stopped_early=True;break
    completed_epochs= start_epoch+completed_this_call
    complete=(completed_epochs>=int(training_config["max_epochs"])) or stopped_early
    metadata={"fold_id":fold_id,"held_out_speaker":held_out_speaker,"best_epoch":best_epoch,"best_validation_per":best_per,"best_validation_ctc_loss":best_val_loss,"duration_seconds":time.perf_counter()-start,"seed":seed,"split_policy":split_policy,"split_manifest_sha256":split_sha,"feature_cache_fingerprint":cache_fingerprint,"encoder_checkpoint_fingerprint":checkpoint_fingerprint,"inventory_fingerprint":inventory.fingerprint(),"resolved_model_revision":revision,"ctc_head_sha256":sha256_file(run_dir/"best.pt"),"encoder_frozen":True,"trainable_parameter_count":head_params,"global_step":global_step,"completed_epochs":completed_epochs,"max_epochs":int(training_config["max_epochs"]),"complete":complete,"status":"complete" if complete else "paused"}
    if hidden_state_layer is not None:
        experiment_state=checkpoint_provenance(model,inventory,config)
        metadata.update({key:experiment_state[key] for key in ("experiment_label","hidden_state_layer","experiment_fingerprint")})
    if sha256_file(verified_path)!=split_sha or hashlib.sha256(split_manifest.read_bytes()).hexdigest()!=hashlib.sha256(verified_path.read_bytes()).hexdigest():
        raise ValueError("Verified split manifest changed during training; refusing to accept checkpoint")
    (run_dir/"checkpoint_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return run_dir/"best.pt"
