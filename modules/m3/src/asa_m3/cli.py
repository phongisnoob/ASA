"""ASA M3 Stage 1 command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .dataset import audit_archive, audit_archives, build_annotation_audit_summary, prepare_archives
from .inventory import PhoneInventory
from .module_paths import M2_ROOT as M2
from .module_paths import M3_ROOT as ROOT
from .module_paths import M4_ROOT as M4


def inventory() -> PhoneInventory:
    return PhoneInventory.load(M2/"src/asa_m2/resources/phone_to_id.json", M2/"src/asa_m2/resources/id_to_phone.json", M2/"src/asa_m2/resources/phoneme_inventory.json", M4/"src/asa_m4/resources/default_phone_inventory.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asa-m3", description="ASA Stage 1 frozen XLS-R CTC acoustic phone recognition")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit-data", "prepare-data"):
        p = sub.add_parser(name); p.add_argument("--archive", type=Path, nargs="+", default=[M2/"downloads/l2arctic/HQTV.zip"]); p.add_argument("--output", type=Path, default=ROOT/"data"); p.add_argument("--reports", type=Path, default=ROOT/"reports/m3_stage1")
    p = sub.add_parser("generate-annotation-audit", help="Rebuild a complete annotation audit from speaker archives and the canonical manifest")
    p.add_argument("--archive", type=Path, nargs="+", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--excluded-csv", type=Path, required=True)
    p.add_argument("--rejected-events-csv", type=Path, required=True)
    p = sub.add_parser("make-split"); p.add_argument("--manifest", type=Path, default=ROOT/"data/actual_phone_manifest.csv"); p.add_argument("--output", type=Path, default=ROOT/"data/splits/m3_stage1_split.csv"); p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("train"); p.add_argument("--config", type=Path, default=ROOT/"configs/m3_stage1.yaml"); p.add_argument("--split", type=Path, default=ROOT/"data/splits/m3_stage1_split.csv"); p.add_argument("--output", type=Path, default=ROOT/"outputs/m3_stage1/checkpoints"); p.add_argument("--resume", type=Path)
    p = sub.add_parser("migrate-sample-ids"); p.add_argument("--archive",type=Path,default=M2/"downloads/l2arctic/HQTV.zip"); p.add_argument("--manifest",type=Path,default=ROOT/"data/actual_phone_manifest.csv"); p.add_argument("--report",type=Path,default=ROOT/"reports/m3_stage1/sample_id_migration.csv")
    p = sub.add_parser("migrate-annotation-provenance"); p.add_argument("--archive",type=Path,default=M2/"downloads/l2arctic/HQTV.zip"); p.add_argument("--manifest",type=Path,default=ROOT/"data/actual_phone_manifest.csv"); p.add_argument("--report",type=Path,default=ROOT/"reports/m3_stage1/manifest_provenance_migration.json")
    p = sub.add_parser("predict"); p.add_argument("--audio", type=Path, action="append", required=True, help="repeat with --sample-id to predict several samples with one model load"); p.add_argument("--m2-corpus-manifest",type=Path,required=True); p.add_argument("--sample-id", action="append", required=True); p.add_argument("--speaker-id"); p.add_argument("--checkpoint", type=Path, default=Path(os.environ["ASA_M3_CTC_CHECKPOINT"]) if os.environ.get("ASA_M3_CTC_CHECKPOINT") else None); p.add_argument("--xlsr-dir", type=Path); p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto"); p.add_argument("--output", type=Path, default=ROOT/"outputs/m3_stage1/predictions")
    p = sub.add_parser("evaluate"); p.add_argument("--predictions", type=Path, default=ROOT/"outputs/m3_stage1/predictions"); p.add_argument("--split", type=Path, default=ROOT/"data/splits/m3_stage1_split.csv"); p.add_argument("--output", type=Path, default=ROOT/"reports/m3_stage1/evaluation_report.json")
    p = sub.add_parser("download-model", help="Resolve, download, and checksum-pin XLS-R 300M")
    p.add_argument("--output", type=Path, default=ROOT/"models/pretrained/xls-r-300m"); p.add_argument("--revision", default="main")
    p = sub.add_parser("validate-model",help="Verify the locally pinned XLS-R checkpoint and run a no-download forward smoke test")
    p.add_argument("--checkpoint",type=Path,default=ROOT/"models/pretrained/xls-r-300m");p.add_argument("--revision",default="1a640f32ac3e39899438a2931f9924c02f080a54");p.add_argument("--audio",type=Path);p.add_argument("--report",type=Path,default=ROOT/"reports/m3_vietnamese/model_validation_report.json")
    p = sub.add_parser("inspect-package", help="List and validate paths in a packaged M3 checkpoint ZIP")
    p.add_argument("--archive", type=Path, required=True); p.add_argument("--verify-crc", action="store_true"); p.add_argument("--inventory-output", type=Path, help="write every archive member name and size to JSON")
    p = sub.add_parser("extract-package", help="Safely extract only M3 inference artifacts into a new staging directory")
    p.add_argument("--archive", type=Path, required=True); p.add_argument("--destination", type=Path, required=True)
    p = sub.add_parser("prepare-canonical-audio", help="Create M2-equivalent canonical WAVs without overwriting source audio")
    p.add_argument("--manifest", type=Path, default=ROOT/"data/actual_phone_manifest.csv"); p.add_argument("--output-dir", type=Path, default=ROOT/"outputs/m3_vietnamese/canonical_audio"); p.add_argument("--output-manifest", type=Path, default=ROOT/"reports/m3_vietnamese/canonical_audio_manifest.csv")
    p = sub.add_parser("make-loso-splits", help="Build four verified Vietnamese leave-one-speaker-out folds")
    p.add_argument("--manifest", type=Path, default=ROOT/"reports/m3_vietnamese/canonical_audio_manifest.csv"); p.add_argument("--output", type=Path, default=ROOT/"data/splits/vietnamese_loso_folds.json"); p.add_argument("--summary", type=Path, default=ROOT/"data/splits/vietnamese_loso_summary.md"); p.add_argument("--seed", type=int, default=42); p.add_argument("--validation-fraction", type=float, default=0.12)
    p = sub.add_parser("extract-features", help="Extract hash-verified frozen XLS-R representations to disk")
    p.add_argument("--manifest", type=Path, default=ROOT/"reports/m3_vietnamese/canonical_audio_manifest.csv"); p.add_argument("--checkpoint", type=Path, default=ROOT/"models/pretrained/xls-r-300m"); p.add_argument("--revision", default="1a640f32ac3e39899438a2931f9924c02f080a54"); p.add_argument("--cache", type=Path, default=ROOT/"outputs/m3_vietnamese/features"); p.add_argument("--device", choices=("cuda", "cpu")); p.add_argument("--hidden-state-layer",type=int,help="Optional 1-based XLS-R transformer layer; use a separate --cache directory (experimental)")
    p = sub.add_parser("train-all-folds", help="Run the guarded four-speaker by three-seed Vietnamese LOSO experiment from frozen cached features")
    p.add_argument("--config", type=Path, default=ROOT/"configs/m3_vietnamese.yaml"); p.add_argument("--manifest", type=Path); p.add_argument("--folds", type=Path); p.add_argument("--cache",type=Path);p.add_argument("--output", type=Path, default=ROOT/"outputs/m3_vietnamese"); p.add_argument("--resume",action="store_true",help="Resume incomplete fold/seed runs from last.pt")
    p = sub.add_parser("train-fold",help="Run one explicitly selected fold/seed after the full Vietnamese readiness gate")
    p.add_argument("--config",type=Path,default=ROOT/"configs/m3_vietnamese.yaml");p.add_argument("--manifest",type=Path);p.add_argument("--folds",type=Path);p.add_argument("--cache",type=Path);p.add_argument("--fold",type=int,choices=range(1,5),required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--output",type=Path,default=ROOT/"outputs/m3_vietnamese");p.add_argument("--resume",action="store_true")
    p = sub.add_parser("evaluate-loso", help="Run held-out inference and aggregate the four selected LOSO checkpoints")
    p.add_argument("--fold-root", type=Path, default=ROOT/"outputs/m3_vietnamese"); p.add_argument("--reports-dir",type=Path,default=ROOT/"reports/m3_vietnamese")
    args = parser.parse_args(argv)
    try:
        inv = inventory()
        if args.command in {"audit-data", "prepare-data"}:
            report = audit_archives(args.archive, inv); args.reports.mkdir(parents=True, exist_ok=True)
            (args.reports/"dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            md = ["# L2-ARCTIC dataset audit", "", f"- Archives: {', '.join(str(p) for p in args.archive)}", f"- Recordings: {report['total_audio_recordings_in_archives']}", f"- Speakers: {report['speakers_represented']} ({', '.join(report['speaker_ids'])})", f"- Manual annotations: {report['manual_annotation_textgrids']}", f"- Parsed phone labels across all manual annotations: {report['parsed_phone_labels_all_manual_annotations']}", f"- Eligible utterances: {report['verified_training_samples']}", f"- Verified actual-phone labels in eligible utterances: {report['verified_actual_phone_labels_eligible_utterances']}", f"- Excluded utterances: {report['excluded_utterance_count']}", f"- Parsed partial phone labels excluded with those utterances: {report['excluded_partial_phone_count']}", f"- Gate: {report['training_gate']}", "", f"Sample ID policy: `{report['sample_id_policy']}`", "Only manually annotated TextGrid phone tiers were considered."]
            (args.reports/"dataset_audit.md").write_text("\n".join(md)+"\n", encoding="utf-8")
            (args.reports/"label_validation.md").write_text("# Label validation\n\nOfficial manual L2-ARCTIC `/annotation` labels are treated as actual-phone evidence. Correct labels are kept; `CPL,PPL,s` maps to perceived `PPL`; `CPL,sil,d` contributes no target phone; `sil,PPL,a` maps to perceived `PPL`. Ambiguous `err`, starred deviation and malformed labels reject the entire utterance from training. Forced-alignment `/textgrid` and M2 fields are not training targets.\n", encoding="utf-8")
            (args.reports/"inventory_mapping.md").write_text(f"# Inventory validation\n\nLoaded directly from M2 resource files. Inventory `{inv.inventory_id}` version `{inv.version}` has {len(inv.phone_to_id)} phones, blank ID {inv.blank_id}, and {inv.num_classes} classes. Forward and reverse mappings match. M4 declares the same inventory ID/version and 40 classes.\n", encoding="utf-8")
            if args.command == "prepare-data": print(f"Prepared {prepare_archives(args.archive, args.output, inv)} verified actual-phone utterances; inspect reports for exclusions.")
            else: print(f"Audited {report['manual_annotation_textgrids']} manual annotations; {report['verified_training_samples']} eligible utterances.")
            if args.command == "audit-data" and report["verified_training_samples"] == 0: return 1
            return 0
        if args.command == "generate-annotation-audit":
            required={"HQTV","PNV","THV","TLV"}
            reports=[audit_archive(path,inv) for path in args.archive]
            report=build_annotation_audit_summary(reports,required, args.manifest)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            temp=args.output.with_suffix(args.output.suffix+".tmp")
            temp.write_text(json.dumps(report,indent=2),encoding="utf-8")
            os.replace(temp,args.output)
            for path, rows, fields in (
                (args.excluded_csv,report["excluded_manual_sample_records"], ["sample_id","speaker_id","original_sample_id","source_archive_sha256","source_annotation_member","exclusion_reasons"]),
                (args.rejected_events_csv,report["rejected_annotation_events"], ["speaker_id","sample_id","original_sample_id","source_textgrid","phone_tier_interval_index","original_label_text","start","end","reason","event_type"]),
            ):
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("w",encoding="utf-8",newline="") as stream:
                    writer=__import__("csv").DictWriter(stream,fieldnames=fields,extrasaction="ignore")
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({**row,"exclusion_reasons":"; ".join(row.get("exclusion_reasons",[]))})
            print(json.dumps({"status":"complete","speakers":report["speaker_ids"],"eligible":report["combined_eligible_utterances"],"excluded":report["combined_excluded_utterances"],"actual_phone_labels":report["combined_actual_phone_labels"],"rejected_annotation_rows":report["combined_rejected_annotation_rows"],"output":str(args.output)},indent=2))
            return 0
        if args.command == "make-split":
            import hashlib

            from .training import atomic_write_json, make_speaker_split
            status_path=args.output.parent/"split_status.json"
            try:
                result=make_speaker_split(args.manifest,args.output,args.seed);result["status"]="ready"
                result["output_csv_sha256"]=hashlib.sha256(args.output.read_bytes()).hexdigest()
                atomic_write_json(status_path,result)
                print(json.dumps(result,indent=2));return 0
            except Exception as exc:
                previous_hash=hashlib.sha256(args.output.read_bytes()).hexdigest() if args.output.is_file() else None
                atomic_write_json(status_path,{"status":"blocked","error_type":type(exc).__name__,"reason":str(exc),"speaker_independent":True,"existing_split_preserved":args.output.is_file(),"existing_split_sha256":previous_hash})
                raise
        if args.command=="migrate-sample-ids":
            from .migration import migrate_legacy_sample_ids
            count=migrate_legacy_sample_ids(args.archive,args.manifest,inv,args.report);print(f"Migrated {count} sample IDs; legacy manifest preserved beside the active manifest.");return 0
        if args.command=="migrate-annotation-provenance":
            from .migration import upgrade_manifest_annotation_provenance
            count=upgrade_manifest_annotation_provenance(args.archive,args.manifest,inv,args.report);print(f"Bound {count} manifest rows to their source manual TextGrid and archive hashes.");return 0
        if args.command == "train":
            import yaml

            from .training import train
            cfg=yaml.safe_load(args.config.read_text(encoding="utf-8")); best=train(cfg,args.split,args.output,inv,args.resume); print(f"Training completed; best checkpoint: {best}"); return 0
        if args.command == "predict":
            from .inference import predict_many
            if args.checkpoint is None:
                raise ValueError("Select an LOSO best.pt with --checkpoint or set ASA_M3_CTC_CHECKPOINT")
            if len(args.audio)!=len(args.sample_id):
                raise ValueError("Give one --audio for each --sample-id")
            exported=predict_many(list(zip(args.audio,args.sample_id,strict=True)),args.speaker_id,args.checkpoint,inv,args.output,"facebook/wav2vec2-xls-r-300m",args.m2_corpus_manifest,revision=os.environ.get("ASA_M3_MODEL_REVISION"),xlsr_dir=args.xlsr_dir,device=None if args.device=="auto" else args.device)
            for paths in exported:
                print(f"M4 contract exported: {paths[0]} and {paths[1]}")
            return 0
        if args.command == "evaluate":
            from .evaluation import evaluate
            result=evaluate(args.predictions,args.split,inv); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2),encoding="utf-8"); print(json.dumps(result,indent=2)); return 0
        if args.command == "download-model":
            from .model_download import download_xlsr
            result=download_xlsr(args.output,args.revision); print(json.dumps(result,indent=2)); return 0
        if args.command=="validate-model":
            from .model_validation import validate_local_xlsr
            result=validate_local_xlsr(args.checkpoint,args.revision,inv,audio_path=args.audio,report_path=args.report);print(json.dumps(result,indent=2));return 0
        if args.command == "inspect-package":
            from .artifacts import inspect_checkpoint_zip, list_zip_members
            result=inspect_checkpoint_zip(args.archive,verify_crc=args.verify_crc)
            if args.inventory_output:
                args.inventory_output.parent.mkdir(parents=True,exist_ok=True)
                inventory_data={"archive":args.archive.name,"member_count":result["member_count"],"expanded_size_bytes":result["expanded_size_bytes"],"crc_check":result["crc_check"],"members":list_zip_members(args.archive)}
                args.inventory_output.write_text(json.dumps(inventory_data,indent=2)+"\n",encoding="utf-8")
                result["inventory_output"]=str(args.inventory_output)
            print(json.dumps(result,indent=2));return 0
        if args.command == "extract-package":
            from .artifacts import extract_m3_deployment_bundle
            result=extract_m3_deployment_bundle(args.archive,args.destination);print(json.dumps({"status":"verified","destination":str(args.destination.resolve()),"imported_file_count":result["imported_file_count"],"source_archive_sha256":result["source_archive_sha256"],"checkpoint_count":len(result["checkpoints"]),"xlsr_revision":result["xlsr"]["revision"],"xlsr_weight_sha256":result["xlsr"]["weight_sha256"]},indent=2));return 0
        if args.command == "prepare-canonical-audio":
            from .canonical_audio import prepare_canonical_manifest
            count=prepare_canonical_manifest(args.manifest,args.output_dir,args.output_manifest); print(f"Prepared {count} M2-equivalent canonical audio files; manifest: {args.output_manifest}"); return 0
        if args.command == "make-loso-splits":
            from .loso import make_vietnamese_loso
            result=make_vietnamese_loso(args.manifest,args.output,args.summary,args.seed,args.validation_fraction); print(json.dumps({k:v for k,v in result.items() if k!="folds"},indent=2)); return 0
        if args.command == "extract-features":
            from .audio import AUDIO_PREPROCESSING_FINGERPRINT
            from .feature_cache import extract_frozen_features
            result=extract_frozen_features(args.manifest,args.checkpoint,args.revision,args.cache,AUDIO_PREPROCESSING_FINGERPRINT,args.device,hidden_state_layer=args.hidden_state_layer); print(json.dumps(result,indent=2)); return 0
        if args.command == "train-all-folds":
            import yaml
            config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
            def configured_path(value):
                path=Path(value)
                return path if path.is_absolute() else ROOT/path
            config["model"]["checkpoint"]=str(configured_path(config["model"]["checkpoint"]))
            manifest=args.manifest or configured_path(config["data"]["manifest"])
            folds=args.folds or configured_path(config["data"]["split_manifest"])
            cache=args.cache or configured_path(config["paths"]["cache_dir"])
            from .loso_runner import train_all_loso_folds
            result=train_all_loso_folds(config,manifest,folds,args.output,cache,inv,resume=args.resume)
            print(json.dumps(result,indent=2));return 0 if result["status"]=="complete" else 1
        if args.command=="train-fold":
            import yaml
            config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
            def configured_path(value):
                path=Path(value)
                return path if path.is_absolute() else ROOT/path
            config["model"]["checkpoint"]=str(configured_path(config["model"]["checkpoint"]))
            manifest=args.manifest or configured_path(config["data"]["manifest"]);folds=args.folds or configured_path(config["data"]["split_manifest"]);cache=args.cache or configured_path(config["paths"]["cache_dir"])
            from .loso_runner import train_one_loso_run
            result=train_one_loso_run(config,manifest,folds,args.output,cache,inv,args.fold,args.seed,resume=args.resume)
            print(json.dumps(result,indent=2));return 0 if result["status"] in {"complete","already_complete"} else 1
        if args.command == "evaluate-loso":
            from .evaluation import evaluate_loso
            result=evaluate_loso(args.fold_root,inv,args.reports_dir);print(json.dumps(result,indent=2));return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 2
    return 2


if __name__ == "__main__": raise SystemExit(main())
