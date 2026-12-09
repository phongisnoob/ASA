"""Evaluation against verified actual-phone targets from a held-out speaker split."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np
import torch

from .audio import load_audio
from .audio_dataset import sha256_file
from .checkpoint_io import load_checkpoint_safely
from .ctc import greedy_decode
from .feature_cache import encoder_checkpoint_fingerprint
from .metrics import align_counts, align_sequence, phone_level_metrics
from .model import FrozenXLSRCTC
from .module_paths import configured_xlsr_dir
from .timing import frame_intervals
from .training import validate_checkpoint_provenance


def aggregate_loso_counts(per_speaker: list[dict], alignments: list[tuple[int | None,int | None]], inventory, unique_test_utterances: int) -> dict[str,object]:
    counts=[sum(int(r[k]) for r in per_speaker) for k in ("substitutions","deletions","insertions","reference_phones")]
    pers=[float(r["per_percent"]) for r in per_speaker]
    return {"protocol":"four-fold leave-one-Vietnamese-speaker-out","split_policy":"loso_with_utterance_level_validation","held_out_speakers":[r["held_out_speaker"] for r in per_speaker],"corpus_micro":{"substitutions":counts[0],"deletions":counts[1],"insertions":counts[2],"reference_phones":counts[3],"per_percent":100*(counts[0]+counts[1]+counts[2])/max(1,counts[3])},"speaker_level_per_percent":{"mean":mean(pers),"standard_deviation_population":pstdev(pers),"median":median(pers)},"per_speaker":per_speaker,"pooled_phone_metrics":phone_level_metrics(alignments,inventory.id_to_phone),"test_utterance_count":unique_test_utterances,"inventory_fingerprint":inventory.fingerprint()}


def _write_per_speaker_results(path: Path, per_speaker: list[dict]) -> None:
    """Write speaker summaries with all declared fields, including completion status."""
    fields = [
        "held_out_speaker",
        "seed_count",
        "evaluation_status",
        "mean_per_percent",
        "standard_deviation_across_seeds",
        "median_per_percent",
        "results_by_seed",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in per_speaker:
            writer.writerow({**row, "results_by_seed": json.dumps(row["results_by_seed"], sort_keys=True)})


def evaluate(prediction_dir: Path, split_manifest: Path, inventory) -> dict[str, object]:
    with split_manifest.open(encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
    test = [r for r in rows if r.get("split") == "test"]
    if not test: raise ValueError("No independent test speakers are present in split manifest")
    if not all(r.get("verified_actual_phones") == "true" and r.get("label_provenance") == "l2arctic_manual_annotation" for r in test):
        raise ValueError("Evaluation requires verified actual-phone test annotations")
    groups = defaultdict(lambda: [0,0,0,0]); all_alignment=[]
    for row in test:
        path = prediction_dir/f"{row['sample_id']}.m3.npz"
        if not path.is_file(): raise FileNotFoundError(f"Missing prediction for independent test sample {row['sample_id']}: {path}")
        with np.load(path, allow_pickle=False) as data: hyp = [int(i) for i in data["decoded_phone_ids"]]
        ref = [int(i) for i in json.loads(row["phone_ids"])]
        allowed=set(inventory.id_to_phone)
        if set(ref)-allowed or set(hyp)-allowed:
            raise ValueError(f"Invalid phone IDs for sample {row['sample_id']}; refusing to remap IDs")
        s,d,i = align_counts(ref,hyp)
        all_alignment.extend(align_sequence(ref,hyp))
        for key in (row["speaker_id"], "overall", "L1:"+row["l1"]): groups[key][0]+=s;groups[key][1]+=d;groups[key][2]+=i;groups[key][3]+=len(ref)
    return {"metric":"sequence_phone_error_rate_percent", "test_speakers":sorted({r['speaker_id'] for r in test}), "test_utterances":len(test), "by_speaker_and_l1":{"|".join(k) if isinstance(k,tuple) else k:{"substitutions":v[0],"deletions":v[1],"insertions":v[2],"reference_phones":v[3],"per_percent":100*(v[0]+v[1]+v[2])/max(1,v[3])} for k,v in groups.items()}, "phone_metrics":phone_level_metrics(all_alignment,inventory.id_to_phone)}


def resolve_training_encoder(model_config: dict, state: dict) -> Path:
    """Local XLS-R directory whose weights match the ones the CTC head was trained on.

    The recorded training path is used when it exists here (a Colab path usually does not);
    otherwise the configured local encoder. Its weight fingerprint must equal the one the
    checkpoint recorded, so test PER is never computed with a different encoder.
    """
    recorded = Path(str(model_config["checkpoint"])).expanduser()
    encoder = recorded if recorded.is_dir() else configured_xlsr_dir()
    expected = state.get("encoder_checkpoint_fingerprint")
    if expected is None:
        from .model_validation import verify_local_xlsr_snapshot

        verify_local_xlsr_snapshot(encoder, state.get("resolved_model_revision") or model_config.get("revision"))
        return encoder
    if encoder_checkpoint_fingerprint(encoder) != expected:
        raise ValueError(f"XLS-R encoder weights differ from the ones this checkpoint was trained on: {encoder}")
    return encoder


def evaluate_loso(fold_root: Path, inventory, report_dir: Path | None = None) -> dict[str, object]:
    """Evaluate each completed fold/seed checkpoint, keeping both variability sources separate."""
    all_alignments=[]; fold_seed_results=[]; fold_reports=[]; all_test_ids=set(); speaker_seed_counts=defaultdict(lambda:[0,0,0,0]); seed_counts=defaultdict(lambda:[0,0,0,0]); seed_alignments=defaultdict(list); all_counts=[0,0,0,0]
    report_dir=report_dir or fold_root
    report_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_splits={}; fold_metadata={}; seeds_by_fold={}; incomplete_runs=[]
    for fold_number in range(1,5):
        fold_dir=fold_root/"folds"/f"fold_{fold_number}"
        split_path=fold_dir/"split.csv"; fold_meta_path=fold_dir/"fold_manifest.json"
        if not split_path.is_file() or not fold_meta_path.is_file():
            raise FileNotFoundError(f"LOSO fold {fold_number} is incomplete; expected split and metadata")
        fold_meta=json.loads(fold_meta_path.read_text(encoding="utf-8"))
        with split_path.open(encoding="utf-8-sig",newline="") as stream: rows=list(csv.DictReader(stream))
        test=[r for r in rows if r.get("split")=="test"]
        heldout=fold_meta["test_speaker"]
        if not test or {r["speaker_id"] for r in test}!={heldout} or heldout in {r["speaker_id"] for r in rows if r["split"] in {"train","validation"}}:
            raise ValueError(f"Fold {fold_number} violates held-out-speaker isolation")
        if not all(r.get("verified_actual_phones")=="true" and r.get("label_provenance")=="l2arctic_manual_annotation" for r in test):
            raise ValueError(f"Fold {fold_number} test targets are not verified manual actual-phone labels")
        if sorted(r["sample_id"] for r in test)!=sorted(fold_meta.get("test_sample_ids", [])):
            raise ValueError(f"Fold {fold_number} held-out sample list differs from its split metadata")
        fold_splits[fold_number]=(split_path,rows,test)
        fold_metadata[fold_number]=fold_meta
        seed_dirs=sorted(p for p in (fold_root/f"fold_{fold_number}").glob("seed_*") if p.is_dir())
        seeds_by_fold[fold_number]={int(p.name.split("_")[-1]) for p in seed_dirs}
    seed_set=set().union(*seeds_by_fold.values())
    if not seed_set:
        raise ValueError("No fold/seed training run directories were found")
    for fold_number in range(1,5):
        split_path,rows,test=fold_splits[fold_number];heldout=fold_metadata[fold_number]["test_speaker"]
        for seed in sorted(seed_set):
            if seed not in seeds_by_fold[fold_number]:
                incomplete_runs.append({"fold":fold_number,"seed":seed,"held_out_speaker":heldout,"status":"missing_run_directory"})
                continue
            run_dir=fold_root/f"fold_{fold_number}"/f"seed_{seed}"
            checkpoint=run_dir/"best.pt";checkpoint_meta=run_dir/"checkpoint_metadata.json"
            if not checkpoint.is_file() or not checkpoint_meta.is_file():
                incomplete_runs.append({"fold":fold_number,"seed":seed,"held_out_speaker":heldout,"status":"missing_selected_checkpoint_or_metadata"})
                continue
            metadata=json.loads(checkpoint_meta.read_text(encoding="utf-8"))
            if not metadata.get("complete") or metadata.get("ctc_head_sha256")!=sha256_file(checkpoint):
                incomplete_runs.append({"fold":fold_number,"seed":seed,"held_out_speaker":heldout,"status":"training_incomplete_or_checkpoint_checksum_invalid"})
                continue
            state=load_checkpoint_safely(checkpoint);config=state.get("config")
            if state.get("split_policy")!="loso_with_utterance_level_validation" or state.get("held_out_speaker")!=heldout or state.get("seed")!=seed or state.get("fold_id")!=fold_number or not isinstance(config,dict):
                raise ValueError(f"Fold {fold_number}, seed {seed} checkpoint provenance does not match its split")
            if state.get("split_manifest_sha256")!=sha256_file(split_path):raise ValueError(f"Fold {fold_number}, seed {seed} checkpoint was trained against another split")
            validate_checkpoint_provenance(state,inventory,config)
            layer=config["model"].get("hidden_state_layer");encoder_dir=str(resolve_training_encoder(config["model"],state))
            model=(FrozenXLSRCTC(encoder_dir,state.get("resolved_model_revision"),inventory.num_classes,hidden_state_layer=layer) if layer is not None else FrozenXLSRCTC(encoder_dir,state.get("resolved_model_revision"),inventory.num_classes))
            validate_checkpoint_provenance(state,inventory,config,model);model.head.load_state_dict(state["head"]);model.to(device).eval()
            counts=[0,0,0,0];alignment=[];sample_rows=[]
            pred_dir=fold_root/"predictions"/f"fold_{fold_number}"/f"seed_{seed}";pred_dir.mkdir(parents=True,exist_ok=True)
            with torch.inference_mode():
                for row in test:
                    audio_path=Path(row["audio_path"]);expected_hash=row.get("audio_sha256")
                    if not expected_hash or sha256_file(audio_path)!=expected_hash:raise ValueError(f"Held-out canonical audio hash mismatch for {row['sample_id']}")
                    audio,sr=load_audio(audio_path,int(config["audio"]["sample_rate"]))
                    logits=model(torch.from_numpy(audio).unsqueeze(0).to(device))[0]
                    expected_frames=int(model.output_lengths(torch.tensor([len(audio)],device=device))[0])
                    if len(logits)!=expected_frames:raise ValueError(f"Frame count mismatch in held-out sample {row['sample_id']}")
                    probs=torch.softmax(logits.float(),dim=-1).cpu().numpy();hyp,_=greedy_decode(probs,inventory.blank_id)
                    ref=[int(i) for i in json.loads(row["phone_ids"])]
                    if set(ref)-set(inventory.id_to_phone) or set(hyp)-set(inventory.id_to_phone):raise ValueError(f"Out-of-inventory test phones in {row['sample_id']}")
                    starts,ends,centers=frame_intervals(len(probs),len(audio),sr,model.encoder.config)
                    np.savez_compressed(pred_dir/f"{row['sample_id']}.npz",decoded_phone_ids=np.asarray(hyp,dtype=np.int64),scores=probs.astype(np.float32),frame_start_seconds=starts,frame_end_seconds=ends,frame_centers_seconds=centers)
                    (pred_dir/f"{row['sample_id']}.meta.json").write_text(json.dumps({"sample_id":row["sample_id"],"speaker_id":heldout,"seed":seed,"fold":fold_number,"audio_sha256":expected_hash,"model_revision":state.get("resolved_model_revision"),"inventory_fingerprint":inventory.fingerprint(),"num_frames":len(probs)},indent=2),encoding="utf-8")
                    s,d,i=align_counts(ref,hyp);counts[0]+=s;counts[1]+=d;counts[2]+=i;counts[3]+=len(ref);alignment.extend(align_sequence(ref,hyp))
                    sample_rows.append({"sample_id":row["sample_id"],"speaker_id":heldout,"seed":seed,"fold":fold_number,"reference_phones":len(ref),"predicted_phones":len(hyp),"substitutions":s,"deletions":d,"insertions":i,"audio_duration_seconds":len(audio)/sr,"audio_sha256":expected_hash})
            for i,value in enumerate(counts):speaker_seed_counts[(heldout,seed)][i]+=value;seed_counts[seed][i]+=value;all_counts[i]+=value
            all_alignments.extend(alignment);seed_alignments[seed].extend(alignment)
            all_test_ids.update((seed,r["sample_id"]) for r in test)
            result={"fold":fold_number,"held_out_speaker":heldout,"seed":seed,"test_utterances":len(test),"reference_phones":counts[3],"predicted_phones":sum(r["predicted_phones"] for r in sample_rows),"substitutions":counts[0],"deletions":counts[1],"insertions":counts[2],"per_percent":100*sum(counts[:3])/max(1,counts[3]),"best_validation_per_percent":state["best_metric"],"best_epoch":state["best_epoch"],"test_duration_seconds":sum(r["audio_duration_seconds"] for r in sample_rows)}
            fold_seed_results.append(result);fold_reports.append({**result,"per_phone_metrics":phone_level_metrics(alignment,inventory.id_to_phone)})
            (pred_dir/"evaluation.json").write_text(json.dumps(fold_reports[-1],indent=2),encoding="utf-8")
            with (pred_dir/"sample_metrics.csv").open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(sample_rows[0]) if sample_rows else ["sample_id"]);writer.writeheader();writer.writerows(sample_rows)

    if not fold_seed_results:
        raise ValueError(f"No complete fold/seed checkpoints are available for evaluation; {len(incomplete_runs)} run(s) are incomplete")
    per_seed=[]
    for seed in sorted(seed_set):
        rows_for_seed=[r for r in fold_seed_results if r["seed"]==seed]
        if not rows_for_seed:
            per_seed.append({"seed":seed,"status":"not_completed","fold_seed_runs":0,"corpus_micro_per_percent":None})
            continue
        counts=seed_counts[seed];per_seed.append({"seed":seed,"status":"partial" if len(rows_for_seed)<4 else "complete","fold_seed_runs":len(rows_for_seed),"test_utterances_per_seed":sum(r["test_utterances"] for r in rows_for_seed),"substitutions":counts[0],"deletions":counts[1],"insertions":counts[2],"reference_phones":counts[3],"corpus_micro_per_percent":100*sum(counts[:3])/max(1,counts[3]),"speaker_mean_per_percent":mean(r["per_percent"] for r in rows_for_seed),"speaker_sd_per_percent":pstdev(r["per_percent"] for r in rows_for_seed),"pooled_phone_metrics":phone_level_metrics(seed_alignments[seed],inventory.id_to_phone)})
    per_speaker=[]
    for speaker in sorted(fold_metadata[n]["test_speaker"] for n in fold_metadata):
        rows=[r for r in fold_seed_results if r["held_out_speaker"]==speaker]
        values=[r["per_percent"] for r in rows]
        per_speaker.append({"held_out_speaker":speaker,"seed_count":len(values),"evaluation_status":"complete" if len(values)==len(seed_set) else ("partial" if values else "not_evaluated"),"mean_per_percent":mean(values) if values else None,"standard_deviation_across_seeds":pstdev(values) if values else None,"median_per_percent":median(values) if values else None,"results_by_seed":{str(r["seed"]):r["per_percent"] for r in rows}})
    overall_phone_metrics=phone_level_metrics(all_alignments,inventory.id_to_phone)
    all_phone_rows=overall_phone_metrics["per_phone"].values();tp=sum(v["tp"] for v in all_phone_rows);fp=sum(v["fp"] for v in all_phone_rows);fn=sum(v["fn"] for v in all_phone_rows)
    speaker_values=[r["mean_per_percent"] for r in per_speaker if r["mean_per_percent"] is not None]
    seed_values=[r["corpus_micro_per_percent"] for r in per_seed if r.get("corpus_micro_per_percent") is not None]
    overall={"protocol":"4-fold Vietnamese LOSO x 3 random seeds","split_policy":"loso_with_utterance_level_validation","seeds":sorted(seed_set),"speaker_variability":{"speakers_evaluated":len(speaker_values),"mean_of_speaker_mean_per":mean(speaker_values) if speaker_values else None,"standard_deviation_across_speaker_means":pstdev(speaker_values) if speaker_values else None,"per_speaker":per_speaker},"seed_variability":{"seeds_evaluated":len(seed_values),"mean_seed_micro_per":mean(seed_values) if seed_values else None,"standard_deviation_across_seed_micro_per":pstdev(seed_values) if seed_values else None,"per_seed":per_seed},"all_12_fold_seed_runs":{"completed":len(fold_seed_results),"required":12,"incomplete_runs":incomplete_runs,"mean_fold_seed_per":mean(r["per_percent"] for r in fold_seed_results),"standard_deviation_fold_seed_per":pstdev(r["per_percent"] for r in fold_seed_results),"corpus_micro_per":100*sum(all_counts[:3])/max(1,all_counts[3]),"substitutions":all_counts[0],"deletions":all_counts[1],"insertions":all_counts[2],"reference_phones":all_counts[3],"test_utterance_predictions":sum(r["test_utterances"] for r in fold_seed_results),"unique_sample_seed_pairs":len(all_test_ids),"micro_precision":tp/max(1,tp+fp),"micro_recall":tp/max(1,tp+fn),"macro_f1":overall_phone_metrics["macro_f1_observed_reference_phones"]},"fold_seed_results":fold_seed_results,"fold_reports":fold_reports,"per_phone_metrics":overall_phone_metrics,"inventory_fingerprint":inventory.fingerprint(),"variability_note":"Speaker variability is computed across each speaker's mean PER over completed seeds. Seed variability is computed across each seed's corpus-micro PER across completed folds. The fold/seed mean and SD use completed run percentages; corpus-micro PER is token-weighted."}
    (report_dir/"evaluation_report.json").write_text(json.dumps(overall,indent=2),encoding="utf-8")
    (report_dir/"evaluation_metrics.json").write_text(json.dumps(overall,indent=2),encoding="utf-8")
    with (report_dir/"per_fold_seed_results.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(fold_seed_results[0]));writer.writeheader();writer.writerows(fold_seed_results)
    _write_per_speaker_results(report_dir / "per_speaker_results.csv", per_speaker)
    with (report_dir/"per_phone_results.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["phone","precision","recall","f1","support","tp","fp","fn"]);writer.writeheader()
        for phone,values in overall_phone_metrics["per_phone"].items():writer.writerow({"phone":phone,**values})
    with (report_dir/"confusion_matrix.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["reference_phone","hypothesis_phone","count"])
        for ref,hypotheses in overall_phone_metrics["confusion_matrix"].items():
            for hyp,count in hypotheses.items():writer.writerow([ref,hyp,count])
    markdown=["# Vietnamese 4-fold LOSO evaluation","","This report includes one row per held-out speaker and random seed. See `evaluation_report.json` for the distinct speaker and seed variability summaries.","","## Per-speaker results","","| Held-out speaker | Mean PER across seeds | SD across seeds | Seed PERs |","|---|---:|---:|---|"]
    def shown(value,suffix=""):
        return f"{value:.2f}{suffix}" if value is not None else "—"
    markdown.extend(f"| {r['held_out_speaker']} | {shown(r['mean_per_percent'],'%')} | {shown(r['standard_deviation_across_seeds'])} | {r['results_by_seed']} |" for r in per_speaker)
    markdown.extend(["","## Seed results","","| Seed | Corpus-micro PER | Speaker mean PER | Speaker SD |","|---:|---:|---:|---:|"])
    markdown.extend(f"| {r['seed']} | {shown(r.get('corpus_micro_per_percent'),'%')} | {shown(r.get('speaker_mean_per_percent'),'%')} | {shown(r.get('speaker_sd_per_percent'))} |" for r in per_seed)
    markdown.extend(["","## Overall","",f"- Runs evaluated: {len(fold_seed_results)} of 12.",f"- Corpus-micro PER across all fold/seed predictions: {overall['all_12_fold_seed_runs']['corpus_micro_per']:.2f}%.",f"- Mean fold-seed PER: {overall['all_12_fold_seed_runs']['mean_fold_seed_per']:.2f}% (SD {overall['all_12_fold_seed_runs']['standard_deviation_fold_seed_per']:.2f}).",f"- Micro precision: {overall['all_12_fold_seed_runs']['micro_precision']:.4f}; micro recall: {overall['all_12_fold_seed_runs']['micro_recall']:.4f}; macro-F1: {overall['all_12_fold_seed_runs']['macro_f1']:.4f}.","",overall["variability_note"]])
    (report_dir/"evaluation_report.md").write_text("\n".join(markdown)+"\n",encoding="utf-8")
    return overall
