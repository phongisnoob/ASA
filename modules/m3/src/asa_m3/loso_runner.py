"""Readiness-gated execution of independent Vietnamese LOSO CTC-head folds."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .cached_training import train_cached
from .loso import SPEAKERS, materialize_loso_folds
from .audio_dataset import verify_manifest_row
from .feature_cache import encoder_checkpoint_fingerprint
from .cached_training import _load_cached
from transformers import AutoConfig
from .audio import AUDIO_PREPROCESSING_FINGERPRINT


def _prepare_verified_folds(config: dict,manifest: Path,folds_json: Path,fold_root: Path,feature_cache_dir: Path,inventory) -> tuple[dict,list[Path],Path]:
    ready=training_readiness(manifest,Path(config["model"]["checkpoint"]),feature_cache_dir,inventory,str(config["model"].get("revision") or ""),config["model"].get("hidden_state_layer"))
    fold_root.mkdir(parents=True,exist_ok=True)
    (fold_root/"training_readiness.json").write_text(json.dumps(ready,indent=2),encoding="utf-8")
    if not ready["ready"]:raise RuntimeError("Vietnamese LOSO training gate blocked: "+ready["reason"])
    fold_csvs=materialize_loso_folds(manifest,folds_json,fold_root/"folds",inventory.fingerprint())
    receipt={**ready,"verified":True,"verified_row_count":ready["sample_count"],"fold_split_sha256":{p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fold_csvs}}
    receipt_path=fold_root/"verified_manifest_receipt.json"
    receipt_path.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    return ready,fold_csvs,receipt_path


def training_readiness(manifest: Path, checkpoint: Path, cache_dir: Path, inventory, expected_revision: str = "1a640f32ac3e39899438a2931f9924c02f080a54", hidden_state_layer: int | None = None) -> dict:
    if not manifest.is_file():
        return {"ready": False, "reason": f"Canonical manifest is missing: {manifest}"}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    speakers = sorted({r.get("speaker_id", "") for r in rows})
    missing = sorted(set(SPEAKERS) - set(speakers))
    if missing:
        return {"ready": False, "reason": f"Missing required verified Vietnamese speakers: {', '.join(missing)}", "speakers_found": speakers, "missing_speakers": missing}
    if set(speakers) != set(SPEAKERS):
        return {"ready": False, "reason": "Canonical manifest contains unexpected speakers", "speakers_found": speakers}
    identity_errors=[]
    for row in rows:
        archive=Path(row.get("source_archive_path", ""))
        if not archive.is_absolute(): archive=(manifest.parent/archive).resolve()
        if archive.stem.upper()!=row.get("speaker_id") or not archive.is_file():
            identity_errors.append(row.get("sample_id"))
    if identity_errors:
        return {"ready": False, "reason":"Speaker IDs do not match their present source archives", "invalid_sample_ids":identity_errors[:25], "invalid_count":len(identity_errors)}
    invalid = [r.get("sample_id") for r in rows if r.get("l1") != "Vietnamese" or r.get("verified_actual_phones") != "true" or r.get("label_provenance") != "l2arctic_manual_annotation" or not r.get("audio_sha256") or not r.get("annotation_sha256") or not r.get("source_archive_sha256")]
    if invalid:
        return {"ready": False, "reason": "Rows missing Vietnamese identity, verified labels, or audio/annotation/archive provenance", "invalid_sample_ids": invalid[:25], "invalid_count": len(invalid)}
    if inventory.num_classes != 40 or inventory.blank_id != 0 or len(inventory.phone_to_id) != 39:
        return {"ready": False, "reason": "M2/M4 inventory is not the expected 39-phone plus blank mapping"}
    if not checkpoint.is_dir() or not any(checkpoint.glob("*.bin")) and not any(checkpoint.glob("*.safetensors")):
        return {"ready": False, "reason": "Pinned XLS-R checkpoint weights are missing"}
    model_manifest_path=checkpoint/"model_manifest.json"
    if not model_manifest_path.is_file() or json.loads(model_manifest_path.read_text(encoding="utf-8")).get("resolved_revision")!=expected_revision:
        return {"ready":False,"reason":"Local XLS-R model manifest revision does not match the requested pinned revision"}
    if not (cache_dir / "extraction_report.json").is_file():
        return {"ready": False, "reason": "Feature cache extraction report is missing"}
    cache = json.loads((cache_dir / "extraction_report.json").read_text(encoding="utf-8"))
    if cache.get("canonical_manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        return {"ready": False, "reason": "Feature cache was extracted from a different canonical manifest"}
    ids = {r["sample_id"] for r in rows}
    if cache.get("status") != "complete" or cache.get("model_revision") != expected_revision or not cache.get("checkpoint_fingerprint") or cache.get("audio_preprocessing_fingerprint") != AUDIO_PREPROCESSING_FINGERPRINT or cache.get("selected_hidden_state_layer") != hidden_state_layer:
        return {"ready": False, "reason": "Feature cache is incomplete or has a different encoder revision/fingerprint"}
    if hidden_state_layer is not None and cache.get("experiment_label") != "experimental":
        return {"ready": False, "reason": "Intermediate-layer feature cache is not labeled experimental"}
    try:
        if encoder_checkpoint_fingerprint(checkpoint) != cache["checkpoint_fingerprint"]:
            return {"ready": False, "reason": "Feature cache encoder fingerprint differs from current local checkpoint weights"}
        model_config=AutoConfig.from_pretrained(checkpoint,local_files_only=True)
        for row in rows:
            _load_cached(row,cache_dir,revision=cache["model_revision"],checkpoint_fingerprint=cache["checkpoint_fingerprint"],hidden_size=int(model_config.hidden_size),model_config=model_config,hidden_state_layer=hidden_state_layer)
    except Exception as exc:
        return {"ready": False, "reason": f"Feature cache validation failed: {type(exc).__name__}: {exc}"}
    missing_cache = sorted(s for s in ids if not (cache_dir / f"{s}.npz").is_file() or not (cache_dir / f"{s}.json").is_file())
    if missing_cache:
        return {"ready": False, "reason": "Feature cache does not cover the complete Vietnamese manifest", "missing_cache_sample_ids": missing_cache[:25], "missing_cache_count": len(missing_cache)}
    # Verify every original source WAV, canonical WAV, annotation, archive and parsed target once before any fold starts.
    for row in rows: verify_manifest_row(row, manifest.parent, inventory)
    return {"ready": True, "speakers_found": speakers, "sample_count": len(rows), "canonical_manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(), "inventory_fingerprint": inventory.fingerprint(), "encoder_revision": cache["model_revision"], "encoder_fingerprint": cache["checkpoint_fingerprint"], "feature_cache_fingerprint": hashlib.sha256((cache_dir / "extraction_report.json").read_bytes()).hexdigest()}


def train_all_loso_folds(config: dict, manifest: Path, folds_json: Path, fold_root: Path, feature_cache_dir: Path, inventory, *, resume: bool = False) -> dict:
    ready,fold_csvs,receipt_path=_prepare_verified_folds(config,manifest,folds_json,fold_root,feature_cache_dir,inventory)
    seeds=[int(s) for s in config.get("training",{}).get("seeds",[config.get("training",{}).get("seed",42)])]
    if len(seeds)!=3 or len(set(seeds))!=3 or any(s<0 for s in seeds):
        raise ValueError("The primary Vietnamese run requires three distinct non-negative training seeds")
    by_seed=[];split_by_fold={int(p.parent.name.split("_")[-1]):p for p in fold_csvs}
    for seed in seeds:
        for fold_number in range(1,5):
            split_csv=split_by_fold[fold_number]
            fold=json.loads((split_csv.parent/"fold_manifest.json").read_text(encoding="utf-8"))
            run_dir=fold_root/f"fold_{fold_number}"/f"seed_{seed}"
            run_dir.mkdir(parents=True,exist_ok=True)
            run_meta_path=run_dir/"checkpoint_metadata.json"
            checkpoint=run_dir/"best.pt"
            if run_meta_path.is_file() and checkpoint.is_file():
                run_meta=json.loads(run_meta_path.read_text(encoding="utf-8"))
                if run_meta.get("complete") and run_meta.get("ctc_head_sha256")==hashlib.sha256(checkpoint.read_bytes()).hexdigest():
                    by_seed.append({"fold":fold_number,"seed":seed,"held_out_speaker":fold["test_speaker"],"status":"already_complete","checkpoint":str(checkpoint)})
                    continue
            last_checkpoint=run_dir/"last.pt"
            resume_from=last_checkpoint if resume and last_checkpoint.is_file() else None
            run_config=json.loads(json.dumps(config));run_config["training"]["seed"]=seed
            try:
                best=train_cached(run_config,split_csv,run_dir,inventory,feature_cache_dir,split_policy="loso_with_utterance_level_validation",held_out_speaker=fold["test_speaker"],verified_receipt_path=receipt_path,fold_id=fold_number,resume_from=resume_from)
                run_meta=json.loads(run_meta_path.read_text(encoding="utf-8"))
                by_seed.append({"fold":fold_number,"seed":seed,"held_out_speaker":fold["test_speaker"],"status":run_meta["status"],"complete":run_meta["complete"],"best_validation_per":run_meta["best_validation_per"],"best_epoch":run_meta["best_epoch"],"checkpoint":str(best)})
                (run_dir/"run_failure.json").unlink(missing_ok=True)
            except Exception as exc:
                failure={"fold":fold_number,"seed":seed,"held_out_speaker":fold["test_speaker"],"status":"failed","error_type":type(exc).__name__,"reason":str(exc)}
                (run_dir/"run_failure.json").write_text(json.dumps(failure,indent=2),encoding="utf-8")
                by_seed.append(failure)
    complete=sum(bool(row.get("complete")) or row.get("status")=="already_complete" for row in by_seed)
    result={"status":"complete" if complete==12 else "partial","completed_run_count":complete,"required_run_count":12,"seed_order":seeds,"runs":by_seed}
    (fold_root/"experiment_runs.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def train_one_loso_run(config: dict,manifest: Path,folds_json: Path,fold_root: Path,feature_cache_dir: Path,inventory,fold_number: int,seed: int,*,resume: bool=False) -> dict:
    seeds=[int(s) for s in config.get("training",{}).get("seeds",[config.get("training",{}).get("seed",42)])]
    if fold_number not in range(1,5) or seed not in seeds:raise ValueError("Requested fold or seed is not in the configured four-fold/three-seed experiment")
    _ready,fold_csvs,receipt_path=_prepare_verified_folds(config,manifest,folds_json,fold_root,feature_cache_dir,inventory)
    split_csv=next(path for path in fold_csvs if path.parent.name==f"fold_{fold_number}")
    fold=json.loads((split_csv.parent/"fold_manifest.json").read_text(encoding="utf-8"))
    run_dir=fold_root/f"fold_{fold_number}"/f"seed_{seed}";run_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=run_dir/"best.pt";metadata_path=run_dir/"checkpoint_metadata.json"
    if metadata_path.is_file() and checkpoint.is_file():
        metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("complete") and metadata.get("ctc_head_sha256")==hashlib.sha256(checkpoint.read_bytes()).hexdigest():
            return {"status":"already_complete","fold":fold_number,"seed":seed,"checkpoint":str(checkpoint)}
    run_config=json.loads(json.dumps(config));run_config["training"]["seed"]=seed
    last=run_dir/"last.pt";resume_from=last if resume and last.is_file() else None
    best=train_cached(run_config,split_csv,run_dir,inventory,feature_cache_dir,split_policy="loso_with_utterance_level_validation",held_out_speaker=fold["test_speaker"],verified_receipt_path=receipt_path,fold_id=fold_number,resume_from=resume_from)
    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    result={"status":metadata["status"],"fold":fold_number,"seed":seed,"held_out_speaker":fold["test_speaker"],"complete":metadata["complete"],"best_validation_per":metadata["best_validation_per"],"best_epoch":metadata["best_epoch"],"checkpoint":str(best)}
    (fold_root/"single_run_status.json").write_text(json.dumps({**result,"primary_experiment_required_runs":12},indent=2),encoding="utf-8")
    return result
