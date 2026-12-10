"""Speaker-independent CTC head training with frozen XLS-R encoder."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .audio import AUDIO_PREPROCESSING_FINGERPRINT, AUDIO_PREPROCESSING_SPEC
from .checkpoint_io import load_checkpoint_safely
from .ctc import greedy_decode, validate_target
from .metrics import align_counts
from .model import FrozenXLSRCTC, initialize_blank_bias, model_options

SPLIT_REQUIRED_FIELDS = (
    "sample_id", "speaker_id", "l1", "audio_path", "source_audio_path",
    "source_audio_sha256", "annotation_path", "annotation_sha256", "phone_ids",
    "phone_labels", "label_provenance", "verified_actual_phones",
    "source_archive_path", "source_archive_sha256", "source_audio_member",
    "source_annotation_member", "annotation_source",
)


def _atomic_write(path: Path, write_callback) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temp_path = Path(handle.name)
    try:
        with handle:
            write_callback(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    _atomic_write(path, lambda stream: json.dump(payload, stream, ensure_ascii=False, indent=2))


def _sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")).hexdigest()


def make_speaker_split(manifest: Path, destination: Path, seed: int = 42) -> dict[str, object]:
    with manifest.open(encoding="utf-8-sig", newline="") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Speaker split requires a non-empty manifest")
    missing_fields = sorted(set(SPLIT_REQUIRED_FIELDS) - set(rows[0]))
    if missing_fields:
        raise ValueError(f"Manifest is missing required split fields: {', '.join(missing_fields)}")
    for row in rows:
        missing_values=[field for field in SPLIT_REQUIRED_FIELDS if not row.get(field)]
        if missing_values:
            raise ValueError(f"Sample {row.get('sample_id') or '<unknown>'} has empty required split fields: {', '.join(missing_values)}")
        if row.get("verified_actual_phones") != "true" or row.get("label_provenance") != "l2arctic_manual_annotation":
            raise ValueError(f"Sample {row.get('sample_id')} lacks verified manual actual-phone labels")
    groups: dict[str,list[str]]=defaultdict(list)
    for row in rows:
        if not row.get("speaker_id"):raise ValueError(f"Missing speaker_id for sample {row.get('sample_id')}")
        groups[row.get("l1") or "unknown"].append(row["speaker_id"])
    speakers=sorted({s for group in groups.values() for s in group})
    if len(speakers)<3:raise ValueError(f"Speaker-independent train/validation/test requires at least 3 speakers; manifest has {len(speakers)}")
    assignments={name:set() for name in ("train","validation","test")}
    for l1,unique in sorted(groups.items()):
        ordered=sorted(set(unique));random.Random(f"{seed}:{l1}").shuffle(ordered);n=len(ordered)
        if n>=3:
            n_test=max(1,round(n*.15));n_val=max(1,round(n*.15))
            if n_test+n_val>=n:n_test,n_val=1,1
            assignments["test"].update(ordered[:n_test]);assignments["validation"].update(ordered[n_test:n_test+n_val]);assignments["train"].update(ordered[n_test+n_val:])
        elif n==2:
            assignments["train"].add(ordered[0]);assignments["test"].add(ordered[1])
        else:assignments["train"].add(ordered[0])
    for missing in ("validation","test"):
        if not assignments[missing]:
            donors=sorted((x for x in assignments if len(assignments[x])>1),key=lambda x:(-len(assignments[x]),x))
            if not donors:raise ValueError("Cannot populate all three speaker splits without leakage")
            donor=donors[0];candidate=sorted(assignments[donor])[0];assignments[donor].remove(candidate);assignments[missing].add(candidate)
    if not assignments["train"]:raise ValueError("Cannot produce a non-empty train split")
    for row in rows:row["split"]=next(name for name,ids in assignments.items() if row["speaker_id"] in ids)
    def write_split(stream):
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    _atomic_write(destination, write_split)
    present={split:sorted({r.get("l1") or "unknown" for r in rows if r["split"]==split}) for split in assignments}
    all_l1=sorted(groups)
    coverage={split:{"present":present[split],"absent":[g for g in all_l1 if g not in present[split]]} for split in assignments}
    return {"seed":seed,"speaker_split":{k:sorted(v) for k,v in assignments.items()},"l1_coverage":coverage}


def checkpoint_provenance(model: FrozenXLSRCTC, inventory, config: dict) -> dict[str, object]:
    resolved=getattr(model.encoder.config,"_commit_hash",None)
    checkpoint_path=Path(config["model"]["checkpoint"])
    if not resolved and checkpoint_path.is_dir() and (checkpoint_path/"model_manifest.json").is_file():
        resolved=json.loads((checkpoint_path/"model_manifest.json").read_text(encoding="utf-8")).get("resolved_revision")
    class_order=["<blank>"]+[inventory.id_to_phone[i] for i in range(1,inventory.num_classes)]
    if model.head.out_features!=inventory.num_classes or len(class_order)!=40:raise ValueError("Model output classes do not match the verified 40-class inventory")
    provenance={"inventory_id":inventory.inventory_id,"inventory_version":inventory.version,"phone_to_id":dict(inventory.phone_to_id),"ctc_blank_id":inventory.blank_id,"num_classes":inventory.num_classes,"class_order":class_order,"inventory_fingerprint":inventory.fingerprint(),"model_id":config["model"].get("model_id",config["model"]["checkpoint"]),"requested_model_revision":config["model"].get("revision"),"resolved_model_revision":resolved,"hidden_size":int(model.encoder.config.hidden_size),"audio_preprocessing":AUDIO_PREPROCESSING_SPEC,"audio_preprocessing_fingerprint":AUDIO_PREPROCESSING_FINGERPRINT,"training_config_fingerprint":_sha256_json(config)}
    hidden_state_layer=config["model"].get("hidden_state_layer")
    if hidden_state_layer is not None:
        if getattr(model,"hidden_state_layer",None)!=hidden_state_layer:
            raise ValueError("Configured intermediate layer differs from the model representation")
        provenance.update({"experiment_label":"experimental","hidden_state_layer":hidden_state_layer,"experiment_fingerprint":_sha256_json({"experiment_label":"experimental","hidden_state_layer":hidden_state_layer,"training_config_fingerprint":provenance["training_config_fingerprint"]})})
    return provenance


def validate_checkpoint_provenance(state: dict, inventory, config: dict, model: FrozenXLSRCTC | None=None, encoder_path: Path | None=None) -> None:
    expected=["<blank>"]+[inventory.id_to_phone[i] for i in range(1,inventory.num_classes)]
    checks={"inventory_id":inventory.inventory_id,"inventory_version":inventory.version,"phone_to_id":inventory.phone_to_id,"ctc_blank_id":inventory.blank_id,"num_classes":inventory.num_classes,"class_order":expected,"inventory_fingerprint":inventory.fingerprint(),"model_id":config["model"].get("model_id",config["model"]["checkpoint"]),"audio_preprocessing_fingerprint":AUDIO_PREPROCESSING_FINGERPRINT}
    for key,value in checks.items():
        if state.get(key)!=value:raise ValueError(f"Checkpoint provenance mismatch for {key}; refusing to reinterpret model outputs")
    if state.get("training_config_fingerprint")!=_sha256_json(config):raise ValueError("Training configuration fingerprint differs from checkpoint")
    hidden_state_layer=config["model"].get("hidden_state_layer")
    if hidden_state_layer is None:
        if state.get("hidden_state_layer") is not None:raise ValueError("Checkpoint uses an intermediate hidden layer but config requests the default representation")
    else:
        expected_fingerprint=_sha256_json({"experiment_label":"experimental","hidden_state_layer":hidden_state_layer,"training_config_fingerprint":_sha256_json(config)})
        if state.get("experiment_label")!="experimental" or state.get("hidden_state_layer")!=hidden_state_layer or state.get("experiment_fingerprint")!=expected_fingerprint:
            raise ValueError("Experimental hidden-layer checkpoint provenance mismatch")
    if model is not None:
        if getattr(model,"hidden_state_layer",None)!=hidden_state_layer:raise ValueError("Loaded model hidden layer differs from checkpoint config")
        if bool(getattr(model,"normalize_hidden_states",False))!=bool(config["model"].get("normalize_hidden_states")):raise ValueError("Loaded model hidden-state normalization differs from checkpoint config")
        if int(model.encoder.config.hidden_size)!=state.get("hidden_size"):raise ValueError("Checkpoint hidden size differs from loaded XLS-R encoder")
        resolved=getattr(model.encoder.config,"_commit_hash",None)
        checkpoint_path=Path(encoder_path or config["model"]["checkpoint"])
        manifest_path=checkpoint_path/"model_manifest.json"
        if manifest_path.is_file():
            manifest_revision=json.loads(manifest_path.read_text(encoding="utf-8")).get("resolved_revision")
            if resolved and resolved!=manifest_revision:raise ValueError("Loaded XLS-R config revision differs from its local model manifest")
            resolved=manifest_revision
        if state.get("resolved_model_revision") and resolved!=state["resolved_model_revision"]:raise ValueError("Loaded XLS-R commit differs from checkpoint revision")
        if model.head.out_features!=state.get("num_classes"):raise ValueError("Checkpoint class dimension differs from model head")


def rng_state() -> dict[str,object]:
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state: dict[str,object]) -> None:
    random.setstate(state["python"]);np.random.set_state(state["numpy"]);torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:torch.cuda.set_rng_state_all(state["cuda"])


def restore_training_state(state: dict, model: FrozenXLSRCTC, optimizer: torch.optim.Optimizer, inventory, config: dict, split_sha256: str) -> tuple[int,float,float,int,dict[str,object]]:
    validate_checkpoint_provenance(state,inventory,config,model)
    if state.get("split_manifest_sha256")!=split_sha256:raise ValueError("Resume split manifest differs from checkpoint")
    model.head.load_state_dict(state["head"]);optimizer.load_state_dict(state["optimizer"])
    return int(state["epoch"]),float(state["best_metric"]),float(state["best_validation_ctc_loss"]),int(state["patience_counter"]),state["rng_state"]


def train(config: dict, split_manifest: Path, run_dir: Path, inventory, resume: Path | None = None) -> Path:
    from .audio_dataset import ActualPhoneDataset
    with split_manifest.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    split_manifest_sha256=hashlib.sha256(split_manifest.read_bytes()).hexdigest()
    tcfg=config["training"]
    if config["model"].get("encoder_frozen") is not True or config["model"].get("num_classes")!=inventory.num_classes or config["model"].get("blank_id")!=inventory.blank_id:raise ValueError("Config must declare frozen encoder and the exact inventory dimensions")
    if not all(config["data"].get(k) is True for k in ("require_verified_actual_phones","reject_unknown_phones","reject_canonical_only_labels")):raise ValueError("Training safeguards cannot be disabled")
    if config["audio"].get("max_duration_seconds") is not None:raise ValueError("Duration truncation can invalidate CTC targets and is unsupported")
    if tcfg.get("batch_size")!=1 or tcfg.get("gradient_accumulation_steps")!=1 or tcfg.get("num_workers")!=0 or tcfg.get("mixed_precision"):raise ValueError("Only batch_size=1, accumulation=1, workers=0 and mixed_precision=false are supported")
    if not rows or not all(r.get("verified_actual_phones")=="true" and r.get("label_provenance")=="l2arctic_manual_annotation" for r in rows):raise ValueError("Training requires verified manual actual-phone rows")
    splits={name:[r for r in rows if r.get("split")==name] for name in ("train","validation","test")}
    if not all(splits.values()):raise ValueError("Train, validation and held-out test speakers must all be non-empty")
    speaker_sets={n:{r["speaker_id"] for r in rs} for n,rs in splits.items()}
    if any(speaker_sets[a]&speaker_sets[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):raise ValueError("Speaker leakage detected")
    random.seed(tcfg["seed"]);np.random.seed(tcfg["seed"]);torch.manual_seed(tcfg["seed"])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(tcfg["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=FrozenXLSRCTC(config["model"]["checkpoint"],config["model"].get("revision"),inventory.num_classes,**model_options(config["model"])).to(device)
    if any(p.requires_grad for p in model.encoder.parameters()):raise RuntimeError("XLS-R encoder is not frozen")
    if any(not p.requires_grad for p in model.head.parameters()):raise RuntimeError("CTC head contains frozen parameters")
    if tcfg.get("blank_bias_init") is not None:
        initialize_blank_bias(model.head, inventory.blank_id, float(tcfg["blank_bias_init"]))
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=tcfg["learning_rate"],weight_decay=tcfg["weight_decay"])
    start_epoch=0;best_per=float("inf");best_val_loss=float("inf");patience=0;resume_rng=None
    if resume:
        state=load_checkpoint_safely(resume,map_location=device)
        start_epoch,best_per,best_val_loss,patience,resume_rng=restore_training_state(state,model,optimizer,inventory,config,hashlib.sha256(split_manifest.read_bytes()).hexdigest())
    run_dir.mkdir(parents=True,exist_ok=True)
    effective={"config":config,"training_config_fingerprint":_sha256_json(config),"split_manifest":str(split_manifest),"split_manifest_sha256":hashlib.sha256(split_manifest.read_bytes()).hexdigest(),"device":str(device),"python_version":platform.python_version(),"torch_version":torch.__version__,"speaker_counts":{n:len(speaker_sets[n]) for n in splits}}
    (run_dir/"effective_config.json").write_text(json.dumps(effective,indent=2),encoding="utf-8")
    datasets={n:ActualPhoneDataset(split_manifest,rs,inventory,config["audio"]["sample_rate"]) for n,rs in splits.items() if n!="test"}
    def keep_one(batch):return batch[0]
    train_loader=DataLoader(datasets["train"],batch_size=1,shuffle=True,num_workers=0,collate_fn=keep_one)
    val_loader=DataLoader(datasets["validation"],batch_size=1,shuffle=False,num_workers=0,collate_fn=keep_one)
    if resume_rng is not None:restore_rng_state(resume_rng)
    invalid={};loss_fn=torch.nn.CTCLoss(blank=inventory.blank_id,zero_infinity=False);start_epoch=min(start_epoch,tcfg["max_epochs"])
    for epoch in range(start_epoch,tcfg["max_epochs"]):
        model.train();train_losses=[]
        for batch in train_loader:
            target=batch["phone_ids"];values=batch["audio"].unsqueeze(0).to(device);lengths=torch.tensor([values.shape[1]],device=device);logits=model(values);out_len=model.output_lengths(lengths)
            try:validate_target(target,blank_id=inventory.blank_id,num_classes=inventory.num_classes,input_frames=int(out_len[0]))
            except ValueError as exc:invalid[batch["sample_id"]]={"split":"train","epoch":epoch+1,"reason":str(exc)};continue
            loss=loss_fn(F.log_softmax(logits,dim=-1).transpose(0,1),torch.tensor(target,dtype=torch.long,device=device),out_len,torch.tensor([len(target)],device=device))
            if not torch.isfinite(loss):invalid[batch["sample_id"]]={"split":"train","epoch":epoch+1,"reason":"non-finite CTC loss"};continue
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),tcfg["gradient_clip_norm"]);optimizer.step();train_losses.append(float(loss))
        if not train_losses:
            (run_dir/"invalid_samples.json").write_text(json.dumps(list(invalid.values()),indent=2),encoding="utf-8")
            raise ValueError("No CTC-valid training sample in this epoch; invalid sample IDs/reasons were written to invalid_samples.json")
        model.eval();val_losses=[];subs=dels=ins=ref_count=0
        with torch.no_grad():
            for batch in val_loader:
                target=batch["phone_ids"];values=batch["audio"].unsqueeze(0).to(device);lengths=torch.tensor([values.shape[1]],device=device);logits=model(values);out_len=model.output_lengths(lengths)
                try:validate_target(target,blank_id=inventory.blank_id,num_classes=inventory.num_classes,input_frames=int(out_len[0]))
                except ValueError as exc:invalid[batch["sample_id"]]={"split":"validation","epoch":epoch+1,"reason":str(exc)};continue
                val_loss=loss_fn(F.log_softmax(logits,dim=-1).transpose(0,1),torch.tensor(target,dtype=torch.long,device=device),out_len,torch.tensor([len(target)],device=device))
                if not torch.isfinite(val_loss):invalid[batch["sample_id"]]={"split":"validation","epoch":epoch+1,"reason":"non-finite CTC loss"};continue
                val_losses.append(float(val_loss));hyp,_=greedy_decode(logits[0].float().cpu().numpy(),inventory.blank_id);s,d,i=align_counts(target,hyp);subs+=s;dels+=d;ins+=i;ref_count+=len(target)
        if not val_losses:
            (run_dir/"invalid_samples.json").write_text(json.dumps(list(invalid.values()),indent=2),encoding="utf-8")
            raise ValueError("No CTC-valid validation sample; invalid sample IDs/reasons were written to invalid_samples.json; test speakers are never used for selection")
        val_loss=float(np.mean(val_losses));val_per=100*(subs+dels+ins)/max(1,ref_count);improved=(val_per<best_per) or (val_per==best_per and val_loss<best_val_loss)
        if improved:best_per,best_val_loss,patience=val_per,val_loss,0
        else:patience+=1
        provenance=checkpoint_provenance(model,inventory,config)
        state={**provenance,"head":model.head.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch+1,"best_metric":best_per,"best_validation_ctc_loss":best_val_loss,"patience_counter":patience,"validation_per_percent":val_per,"validation_ctc_loss":val_loss,"config":config,"split_manifest_sha256":hashlib.sha256(split_manifest.read_bytes()).hexdigest(),"rng_state":rng_state()}
        torch.save(state,run_dir/"last.pt")
        if improved:torch.save(state,run_dir/"best.pt")
        (run_dir/"invalid_samples.json").write_text(json.dumps(list(invalid.values()),indent=2),encoding="utf-8")
        with (run_dir/"history.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps({"epoch":epoch+1,"train_ctc_loss":float(np.mean(train_losses)),"validation_per_percent":val_per,"validation_ctc_loss":val_loss,"invalid_ctc_sample_count":len(invalid)})+"\n")
        if patience>=tcfg["early_stopping_patience"]:break
    if hashlib.sha256(split_manifest.read_bytes()).hexdigest()!=split_manifest_sha256:
        raise ValueError("Split manifest changed during training; refusing to accept the run")
    return run_dir/"best.pt"
